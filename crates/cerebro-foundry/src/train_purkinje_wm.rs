//! `Slice M2` (`CHARTER.md` `D25`, `RFC-KLM-03` §4, `MSG-049` §§1 & 4) — 100% Pure-Rust
//! `Purkinje-WM` Parallel Action-Prefix Spinor World Model Trainer:
//! - Trains on matched counterfactual `(failing vs. stabilized recovery)` action branches from
//!   identical pre-fault `(Pulvinar 8x384 + 4 Somatic Body-Chains + 384d Goal)` states (`MSG-049` §1),
//! - Full 4-step taped autograd (`3` `think` + `1` `commit` = `8` effective `(S^2)^{128}` TRM layers)
//!   jointly optimizing 4-dim somatic risk `head_risk` (`[p_fall, pred_tilt_rad, p_stall, goal_progress]`),
//!   multi-horizon future Glial Tension `head_glial` (`[z_4, z_8, z_16]`), and future `384d` Platonic Hub
//!   state `w_hub_proj`,
//! - Strict `MSG-047` §2 `Muon`/`AdamW` routing + final-40% `round_ties_even()` `W8A8` STE QAT +
//!   live `[128, 384]` single-pass `PurkinjeWorldModel` parity & counterfactual veto verification!

use std::{
    collections::BTreeMap,
    fs::File,
    path::{Path, PathBuf},
    time::Instant,
};

use cerebro_infer::{
    extract_action_prefixes_3x32, factor_somatic_body_chains_4x16, MmapWeights, PurkinjeConfig,
    PurkinjeWorldModel, CEREBELLUM_ACT_DIM, CEREBELLUM_DOF, CEREBELLUM_HORIZON,
    PURKINJE_ACT_PREFIXES, PURKINJE_CHAIN_FEAT_DIM, PURKINJE_DIM, PURKINJE_FF_DIM,
    PURKINJE_GATE_UP_DIM, PURKINJE_K_BRANCHES, PURKINJE_LAYERS, PURKINJE_LIFT_EPS_SQ,
    PURKINJE_PREFIX_FEAT_DIM, PURKINJE_RISK_DIM, PURKINJE_SLOTS, PURKINJE_SLOT_MIX_DIM,
    PURKINJE_SOMA_CHAINS, PURKINJE_SPINS, PURKINJE_THINK_TICKS, PURKINJE_YZ_DIM,
};
use safetensors::{Dtype, SafeTensors};
use serde::Serialize;

use crate::{
    backend::FoundryBackend,
    block::TrainableBlock,
    export::{export_q8_safetensors_file, ExportTensor},
    ops::{
        LinearBlock, LinearCache, LinearQatMode, RmsNormBlock, RmsNormCache, S2TripletNormBlock,
        S2TripletNormCache, SwiGluBlock, SwiGluCache,
    },
    optim::{
        AdamWConfig, CosineLrSchedule, HybridOptimizer, HybridParamSpec, MuonConfig, MuonScaleMode,
    },
    tensor::{FoundryRng, ParamGradSlice, TensorMut, TensorView},
};

const CANVAS_FLOATS: usize = PURKINJE_SLOTS * PURKINJE_DIM; // 6144
const PULVINAR_FLOATS: usize = 8 * PURKINJE_DIM; // 3072

#[derive(Debug, Clone)]
pub struct PurkinjeTrainConfig {
    /// Optional `.safetensors` counterfactual shard (`pulvinar_8x384`, `kin_32`, `live_z_glial`, `goal_384`, `action_128`, `target_risk_4`, `target_z_glial_3`, `target_hub_384`).
    pub dataset_path: Option<PathBuf>,
    /// Output `.q8.safetensors` path.
    pub out_q8_path: PathBuf,
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PurkinjeTrainReport {
    pub out_q8_path: String,
    pub q8_bytes: usize,
    pub train_rows: usize,
    pub eval_rows: usize,
    pub steps: usize,
    pub batch_size: usize,
    pub initial_counterfactual_veto_acc: f32,
    pub final_counterfactual_veto_acc: f32,
    pub final_fault_cls_acc: f32,
    pub final_z_glial_mae: f32,
    pub final_hub_cosine: f32,
    pub qat_vs_serve_score_max_err: f32,
    pub infer_k8_128row_latency_us: f64,
    pub muon_params: Vec<String>,
    pub adamw_params: Vec<String>,
    pub runtime_smoke_passed: bool,
    pub elapsed_sec: f64,
}

#[derive(Clone, Debug)]
pub struct PurkinjeCounterfactualRow {
    pub pulvinar_8x384: [f32; PULVINAR_FLOATS],
    pub kin_32: [f32; 32],
    pub live_z_glial: f32,
    pub goal_384: [f32; PURKINJE_DIM],
    pub action_128: [f32; CEREBELLUM_ACT_DIM],
    /// `[target_fall (0/1), target_tilt_rad (>=0), target_stall (0/1), target_goal_progress (-1..1)]`.
    pub target_risk_4: [f32; PURKINJE_RISK_DIM],
    /// `[z_4, z_8, z_16]` future Glial Tension z-scores (`>= 0`).
    pub target_z_glial_3: [f32; PURKINJE_ACT_PREFIXES],
    /// Future `384d` unit-L2 Platonic Hub state.
    pub target_hub_384: [f32; PURKINJE_DIM],
}

#[derive(Clone)]
pub struct TrainablePurkinjeLayer {
    pub slot_gate: Vec<f32>,    // [32, 16] -> Muon
    pub slot_up: Vec<f32>,      // [32, 16] -> Muon
    pub slot_down: Vec<f32>,    // [16, 32] -> Muon
    pub w_gate_up: LinearBlock, // [1024, 384] -> Muon
    pub w_down: LinearBlock,    // [384, 512] -> Muon
}

impl TrainablePurkinjeLayer {
    pub fn new(rng: &mut FoundryRng) -> Self {
        let mut slot_gate = vec![0.0f32; PURKINJE_SLOT_MIX_DIM * PURKINJE_SLOTS];
        let mut slot_up = vec![0.0f32; PURKINJE_SLOT_MIX_DIM * PURKINJE_SLOTS];
        let mut slot_down = vec![0.0f32; PURKINJE_SLOTS * PURKINJE_SLOT_MIX_DIM];
        rng.fill_normal(&mut slot_gate, 0.06);
        rng.fill_normal(&mut slot_up, 0.06);
        rng.fill_normal(&mut slot_down, 0.05);

        let mut w_gate_up =
            LinearBlock::new_kaiming(PURKINJE_DIM, PURKINJE_GATE_UP_DIM, false, rng);
        for v in &mut w_gate_up.weight {
            *v *= 0.5;
        }
        let mut w_down = LinearBlock::new_kaiming(PURKINJE_FF_DIM, PURKINJE_DIM, false, rng);
        for v in &mut w_down.weight {
            *v *= 0.35;
        }
        Self {
            slot_gate,
            slot_up,
            slot_down,
            w_gate_up,
            w_down,
        }
    }

    pub fn set_qat(&mut self, qat: bool) {
        self.w_gate_up.qat_mode = if qat {
            LinearQatMode::S2Fixed127Q8
        } else {
            LinearQatMode::None
        };
        self.w_down.qat_mode = if qat {
            LinearQatMode::Block32Q8
        } else {
            LinearQatMode::None
        };
    }
}

#[derive(Clone)]
pub struct TrainablePurkinjeWm {
    pub w_soma_chain: Vec<f32>,   // [1536, 16] F32 -> Muon (`min = 16 >= 16`)
    pub b_soma_chain: Vec<f32>,   // [1536] -> AdamW
    pub w_act_prefix: Vec<f32>,   // [1152, 32] F32 -> Muon (`min = 32 >= 16`)
    pub b_act_prefix: Vec<f32>,   // [1152] -> AdamW
    pub w_goal_lift: LinearBlock, // [384, 384] + b_goal_lift -> Muon + AdamW
    pub slot_role_emb: Vec<f32>,  // [16 * 384] -> AdamW
    pub y_init: Vec<f32>,         // [16 * 384] -> AdamW
    pub z_init: Vec<f32>,         // [16 * 384] -> AdamW
    pub w_x: LinearBlock,         // [384, 384] -> Muon
    pub w_yz_think: LinearBlock,  // [384, 768] + b_think -> Muon + AdamW
    pub w_yz_commit: LinearBlock, // [384, 768] + b_commit -> Muon + AdamW
    pub alpha_carry: [f32; 2],    // [2] -> AdamW
    pub layers: [TrainablePurkinjeLayer; PURKINJE_LAYERS],
    pub head_risk: Vec<f32>, // [4 * 384] -> AdamW (`min = 4 < 16` + readout!)
    pub b_risk: [f32; PURKINJE_RISK_DIM],
    pub head_glial: Vec<f32>, // [3 * 384] -> AdamW (`min = 3 < 16` + readout!)
    pub b_glial: [f32; PURKINJE_ACT_PREFIXES],
    pub w_hub_proj: LinearBlock, // [384, 384] + b_hub_proj -> AdamW (readout head!)
}

impl TrainablePurkinjeWm {
    pub fn new(rng: &mut FoundryRng) -> Self {
        let mut w_soma_chain =
            vec![0.0f32; PURKINJE_SOMA_CHAINS * PURKINJE_DIM * PURKINJE_CHAIN_FEAT_DIM];
        rng.fill_normal(
            &mut w_soma_chain,
            (1.0 / (PURKINJE_CHAIN_FEAT_DIM as f32)).sqrt(),
        );
        let b_soma_chain = vec![0.0f32; PURKINJE_SOMA_CHAINS * PURKINJE_DIM];

        let mut w_act_prefix =
            vec![0.0f32; PURKINJE_ACT_PREFIXES * PURKINJE_DIM * PURKINJE_PREFIX_FEAT_DIM];
        rng.fill_normal(
            &mut w_act_prefix,
            (1.0 / (PURKINJE_PREFIX_FEAT_DIM as f32)).sqrt(),
        );
        let b_act_prefix = vec![0.0f32; PURKINJE_ACT_PREFIXES * PURKINJE_DIM];

        let w_goal_lift = LinearBlock::new_kaiming(PURKINJE_DIM, PURKINJE_DIM, true, rng);
        let mut slot_role_emb = vec![0.0f32; CANVAS_FLOATS];
        let mut y_init = vec![0.0f32; CANVAS_FLOATS];
        let mut z_init = vec![0.0f32; CANVAS_FLOATS];
        rng.fill_normal(&mut slot_role_emb, 0.05);
        rng.fill_normal(&mut y_init, 0.30);
        rng.fill_normal(&mut z_init, 0.30);

        let w_x = LinearBlock::new_kaiming(PURKINJE_DIM, PURKINJE_DIM, false, rng);
        let w_yz_think = LinearBlock::new_kaiming(PURKINJE_YZ_DIM, PURKINJE_DIM, true, rng);
        let w_yz_commit = LinearBlock::new_kaiming(PURKINJE_YZ_DIM, PURKINJE_DIM, true, rng);
        let layers = [TrainablePurkinjeLayer::new(rng)];

        let mut head_risk = vec![0.0f32; PURKINJE_RISK_DIM * PURKINJE_DIM];
        let mut head_glial = vec![0.0f32; PURKINJE_ACT_PREFIXES * PURKINJE_DIM];
        rng.fill_normal(&mut head_risk, 1.0 / (PURKINJE_DIM as f32).sqrt());
        rng.fill_normal(&mut head_glial, 1.0 / (PURKINJE_DIM as f32).sqrt());
        let w_hub_proj = LinearBlock::new_kaiming(PURKINJE_DIM, PURKINJE_DIM, true, rng);

        Self {
            w_soma_chain,
            b_soma_chain,
            w_act_prefix,
            b_act_prefix,
            w_goal_lift,
            slot_role_emb,
            y_init,
            z_init,
            w_x,
            w_yz_think,
            w_yz_commit,
            alpha_carry: [0.35, 0.35],
            layers,
            head_risk,
            b_risk: [-1.0, 0.0, -1.0, 0.0],
            head_glial,
            b_glial: [0.5; PURKINJE_ACT_PREFIXES],
            w_hub_proj,
        }
    }

    pub fn set_qat(&mut self, qat: bool) {
        self.w_goal_lift.qat_mode = if qat {
            LinearQatMode::Block32Q8
        } else {
            LinearQatMode::None
        };
        self.w_x.qat_mode = if qat {
            LinearQatMode::S2Fixed127Q8
        } else {
            LinearQatMode::None
        };
        self.w_yz_think.qat_mode = if qat {
            LinearQatMode::S2Fixed127Q8
        } else {
            LinearQatMode::None
        };
        self.w_yz_commit.qat_mode = if qat {
            LinearQatMode::S2Fixed127Q8
        } else {
            LinearQatMode::None
        };
        for l in &mut self.layers {
            l.set_qat(qat);
        }
        self.w_hub_proj.qat_mode = if qat {
            LinearQatMode::S2Fixed127Q8
        } else {
            LinearQatMode::None
        };
    }

    pub fn export_tensors(&self) -> Vec<ExportTensor> {
        let mut out = vec![
            ExportTensor::new(
                "w_soma_chain",
                vec![PURKINJE_SOMA_CHAINS * PURKINJE_DIM, PURKINJE_CHAIN_FEAT_DIM],
                self.w_soma_chain.clone(),
            ),
            ExportTensor::new(
                "b_soma_chain",
                vec![PURKINJE_SOMA_CHAINS * PURKINJE_DIM],
                self.b_soma_chain.clone(),
            ),
            ExportTensor::new(
                "w_act_prefix",
                vec![
                    PURKINJE_ACT_PREFIXES * PURKINJE_DIM,
                    PURKINJE_PREFIX_FEAT_DIM,
                ],
                self.w_act_prefix.clone(),
            ),
            ExportTensor::new(
                "b_act_prefix",
                vec![PURKINJE_ACT_PREFIXES * PURKINJE_DIM],
                self.b_act_prefix.clone(),
            ),
            ExportTensor::new(
                "w_goal_lift",
                vec![PURKINJE_DIM, PURKINJE_DIM],
                self.w_goal_lift.weight.clone(),
            ),
            ExportTensor::new(
                "b_goal_lift",
                vec![PURKINJE_DIM],
                self.w_goal_lift.bias.clone().unwrap(),
            ),
            ExportTensor::new(
                "slot_role_emb",
                vec![PURKINJE_SLOTS, PURKINJE_DIM],
                self.slot_role_emb.clone(),
            ),
            ExportTensor::new(
                "y_init",
                vec![PURKINJE_SLOTS, PURKINJE_DIM],
                self.y_init.clone(),
            ),
            ExportTensor::new(
                "z_init",
                vec![PURKINJE_SLOTS, PURKINJE_DIM],
                self.z_init.clone(),
            ),
            ExportTensor::new(
                "w_x",
                vec![PURKINJE_DIM, PURKINJE_DIM],
                self.w_x.weight.clone(),
            ),
            ExportTensor::new(
                "w_yz_think",
                vec![PURKINJE_DIM, PURKINJE_YZ_DIM],
                self.w_yz_think.weight.clone(),
            ),
            ExportTensor::new(
                "b_think",
                vec![PURKINJE_DIM],
                self.w_yz_think.bias.clone().unwrap(),
            ),
            ExportTensor::new(
                "w_yz_commit",
                vec![PURKINJE_DIM, PURKINJE_YZ_DIM],
                self.w_yz_commit.weight.clone(),
            ),
            ExportTensor::new(
                "b_commit",
                vec![PURKINJE_DIM],
                self.w_yz_commit.bias.clone().unwrap(),
            ),
            ExportTensor::new("alpha_carry", vec![2], self.alpha_carry.to_vec()),
        ];
        for (l, layer) in self.layers.iter().enumerate() {
            out.push(ExportTensor::new(
                format!("layers.{l}.slot_gate"),
                vec![PURKINJE_SLOT_MIX_DIM, PURKINJE_SLOTS],
                layer.slot_gate.clone(),
            ));
            out.push(ExportTensor::new(
                format!("layers.{l}.slot_up"),
                vec![PURKINJE_SLOT_MIX_DIM, PURKINJE_SLOTS],
                layer.slot_up.clone(),
            ));
            out.push(ExportTensor::new(
                format!("layers.{l}.slot_down"),
                vec![PURKINJE_SLOTS, PURKINJE_SLOT_MIX_DIM],
                layer.slot_down.clone(),
            ));
            out.push(ExportTensor::new(
                format!("layers.{l}.w_gate_up"),
                vec![PURKINJE_GATE_UP_DIM, PURKINJE_DIM],
                layer.w_gate_up.weight.clone(),
            ));
            out.push(ExportTensor::new(
                format!("layers.{l}.w_down"),
                vec![PURKINJE_DIM, PURKINJE_FF_DIM],
                layer.w_down.weight.clone(),
            ));
        }
        out.push(ExportTensor::new(
            "head_risk",
            vec![PURKINJE_RISK_DIM, PURKINJE_DIM],
            self.head_risk.clone(),
        ));
        out.push(ExportTensor::new(
            "b_risk",
            vec![PURKINJE_RISK_DIM],
            self.b_risk.to_vec(),
        ));
        out.push(ExportTensor::new(
            "head_glial",
            vec![PURKINJE_ACT_PREFIXES, PURKINJE_DIM],
            self.head_glial.clone(),
        ));
        out.push(ExportTensor::new(
            "b_glial",
            vec![PURKINJE_ACT_PREFIXES],
            self.b_glial.to_vec(),
        ));
        out.push(ExportTensor::new(
            "w_hub_proj",
            vec![PURKINJE_DIM, PURKINJE_DIM],
            self.w_hub_proj.weight.clone(),
        ));
        out.push(ExportTensor::new(
            "b_hub_proj",
            vec![PURKINJE_DIM],
            self.w_hub_proj.bias.clone().unwrap(),
        ));
        out
    }
}

#[derive(Default)]
pub struct PurkinjeLayerGrads {
    pub slot_gate: Vec<f32>,
    pub slot_up: Vec<f32>,
    pub slot_down: Vec<f32>,
    pub w_gate_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

pub struct PurkinjeGrads {
    pub w_soma_chain: Vec<f32>,
    pub b_soma_chain: Vec<f32>,
    pub w_act_prefix: Vec<f32>,
    pub b_act_prefix: Vec<f32>,
    pub w_goal_lift: Vec<f32>,
    pub slot_role_emb: Vec<f32>,
    pub y_init: Vec<f32>,
    pub z_init: Vec<f32>,
    pub w_x: Vec<f32>,
    pub w_yz_think: Vec<f32>,
    pub w_yz_commit: Vec<f32>,
    pub alpha_carry: [f32; 2],
    pub layers: [PurkinjeLayerGrads; PURKINJE_LAYERS],
    pub head_risk: Vec<f32>,
    pub b_risk: [f32; PURKINJE_RISK_DIM],
    pub head_glial: Vec<f32>,
    pub b_glial: [f32; PURKINJE_ACT_PREFIXES],
    pub w_hub_proj: Vec<f32>,
}

impl PurkinjeGrads {
    pub fn new(m: &TrainablePurkinjeWm) -> Self {
        let mk = |l: &TrainablePurkinjeLayer| PurkinjeLayerGrads {
            slot_gate: vec![0.0; l.slot_gate.len()],
            slot_up: vec![0.0; l.slot_up.len()],
            slot_down: vec![0.0; l.slot_down.len()],
            w_gate_up: vec![0.0; l.w_gate_up.param_count()],
            w_down: vec![0.0; l.w_down.param_count()],
        };
        Self {
            w_soma_chain: vec![0.0; m.w_soma_chain.len()],
            b_soma_chain: vec![0.0; m.b_soma_chain.len()],
            w_act_prefix: vec![0.0; m.w_act_prefix.len()],
            b_act_prefix: vec![0.0; m.b_act_prefix.len()],
            w_goal_lift: vec![0.0; m.w_goal_lift.param_count()],
            slot_role_emb: vec![0.0; CANVAS_FLOATS],
            y_init: vec![0.0; CANVAS_FLOATS],
            z_init: vec![0.0; CANVAS_FLOATS],
            w_x: vec![0.0; m.w_x.param_count()],
            w_yz_think: vec![0.0; m.w_yz_think.param_count()],
            w_yz_commit: vec![0.0; m.w_yz_commit.param_count()],
            alpha_carry: [0.0; 2],
            layers: [mk(&m.layers[0])],
            head_risk: vec![0.0; m.head_risk.len()],
            b_risk: [0.0; PURKINJE_RISK_DIM],
            head_glial: vec![0.0; m.head_glial.len()],
            b_glial: [0.0; PURKINJE_ACT_PREFIXES],
            w_hub_proj: vec![0.0; m.w_hub_proj.param_count()],
        }
    }

    pub fn zero(&mut self) {
        self.w_soma_chain.fill(0.0);
        self.b_soma_chain.fill(0.0);
        self.w_act_prefix.fill(0.0);
        self.b_act_prefix.fill(0.0);
        self.w_goal_lift.fill(0.0);
        self.slot_role_emb.fill(0.0);
        self.y_init.fill(0.0);
        self.z_init.fill(0.0);
        self.w_x.fill(0.0);
        self.w_yz_think.fill(0.0);
        self.w_yz_commit.fill(0.0);
        self.alpha_carry.fill(0.0);
        for l in &mut self.layers {
            l.slot_gate.fill(0.0);
            l.slot_up.fill(0.0);
            l.slot_down.fill(0.0);
            l.w_gate_up.fill(0.0);
            l.w_down.fill(0.0);
        }
        self.head_risk.fill(0.0);
        self.b_risk.fill(0.0);
        self.head_glial.fill(0.0);
        self.b_glial.fill(0.0);
        self.w_hub_proj.fill(0.0);
    }
}

struct LayerCallTape {
    rms_cache: RmsNormCache,
    h_norm: Vec<f32>,
    g_slot: Vec<f32>,
    u_slot: Vec<f32>,
    mid_slot: Vec<f32>,
    s2_cache: S2TripletNormCache,
    gu_cache: LinearCache,
    sw_cache: SwiGluCache,
    dn_cache: LinearCache,
}

impl LayerCallTape {
    fn new(
        max_b: usize,
        l: &TrainablePurkinjeLayer,
        rms: &RmsNormBlock,
        s2: &S2TripletNormBlock,
        sw: &SwiGluBlock,
    ) -> Self {
        let rows = max_b * PURKINJE_SLOTS;
        Self {
            rms_cache: rms.new_cache(rows),
            h_norm: Vec::with_capacity(rows * PURKINJE_DIM),
            g_slot: Vec::with_capacity(max_b * PURKINJE_SLOT_MIX_DIM * PURKINJE_DIM),
            u_slot: Vec::with_capacity(max_b * PURKINJE_SLOT_MIX_DIM * PURKINJE_DIM),
            mid_slot: Vec::with_capacity(max_b * PURKINJE_SLOT_MIX_DIM * PURKINJE_DIM),
            s2_cache: s2.new_cache(rows),
            gu_cache: l.w_gate_up.new_cache(rows),
            sw_cache: sw.new_cache(rows),
            dn_cache: l.w_down.new_cache(rows),
        }
    }
}

struct StepTape {
    is_think: bool,
    prev_carry: Vec<f32>,
    yz_cache: LinearCache,
    layer_tapes: [LayerCallTape; PURKINJE_LAYERS],
    carry_s2_cache: S2TripletNormCache,
}

impl StepTape {
    fn new(
        max_b: usize,
        is_think: bool,
        m: &TrainablePurkinjeWm,
        rms: &RmsNormBlock,
        s2: &S2TripletNormBlock,
        sw: &SwiGluBlock,
    ) -> Self {
        let rows = max_b * PURKINJE_SLOTS;
        let yz_cache = if is_think {
            m.w_yz_think.new_cache(rows)
        } else {
            m.w_yz_commit.new_cache(rows)
        };
        Self {
            is_think,
            prev_carry: Vec::with_capacity(rows * PURKINJE_DIM),
            yz_cache,
            layer_tapes: [LayerCallTape::new(max_b, &m.layers[0], rms, s2, sw)],
            carry_s2_cache: s2.new_cache(rows),
        }
    }
}

pub struct PurkinjeRolloutTape {
    chains_4x16: Vec<[[f32; PURKINJE_CHAIN_FEAT_DIM]; PURKINJE_SOMA_CHAINS]>,
    prefixes_3x32: Vec<[[f32; PURKINJE_PREFIX_FEAT_DIM]; PURKINJE_ACT_PREFIXES]>,
    goal_lift_cache: LinearCache,
    x_lift_s2_cache: S2TripletNormCache,
    wx_cache: LinearCache,
    y_init_s2_cache: S2TripletNormCache,
    z_init_s2_cache: S2TripletNormCache,
    think_tapes: Vec<StepTape>,
    commit_tape: StepTape,
    y_final: Vec<f32>,
    hub_cache: LinearCache,
    hub_raw_norms: Vec<f32>,
}

impl PurkinjeRolloutTape {
    pub fn new(max_b: usize, m: &TrainablePurkinjeWm) -> Self {
        let rms = RmsNormBlock::new(PURKINJE_DIM, 1e-6);
        let s2_lift = S2TripletNormBlock::new(PURKINJE_SPINS, PURKINJE_LIFT_EPS_SQ);
        let s2 = S2TripletNormBlock::new(PURKINJE_SPINS, 1e-8);
        let sw = SwiGluBlock::new(PURKINJE_FF_DIM);
        Self {
            chains_4x16: vec![[[0.0; PURKINJE_CHAIN_FEAT_DIM]; PURKINJE_SOMA_CHAINS]; max_b],
            prefixes_3x32: vec![[[0.0; PURKINJE_PREFIX_FEAT_DIM]; PURKINJE_ACT_PREFIXES]; max_b],
            goal_lift_cache: m.w_goal_lift.new_cache(max_b),
            x_lift_s2_cache: s2_lift.new_cache(max_b * PURKINJE_SLOTS),
            wx_cache: m.w_x.new_cache(max_b * PURKINJE_SLOTS),
            y_init_s2_cache: s2.new_cache(PURKINJE_SLOTS),
            z_init_s2_cache: s2.new_cache(PURKINJE_SLOTS),
            think_tapes: (0..PURKINJE_THINK_TICKS)
                .map(|_| StepTape::new(max_b, true, m, &rms, &s2, &sw))
                .collect(),
            commit_tape: StepTape::new(max_b, false, m, &rms, &s2, &sw),
            y_final: vec![0.0; max_b * CANVAS_FLOATS],
            hub_cache: m.w_hub_proj.new_cache(max_b),
            hub_raw_norms: vec![1.0; max_b],
        }
    }
}

#[inline]
fn silu_and_deriv(g: f32) -> (f32, f32) {
    let gf = g as f64;
    let sig = 1.0 / (1.0 + (-gf).exp());
    ((gf * sig) as f32, (sig * (1.0 + gf * (1.0 - sig))) as f32)
}

#[inline]
fn softplus_and_deriv(x: f32) -> (f32, f32) {
    let xf = x as f64;
    let sp = if xf > 20.0 {
        xf
    } else if xf < -20.0 {
        xf.exp()
    } else {
        (1.0 + xf.exp()).ln()
    };
    let sig = 1.0 / (1.0 + (-xf.clamp(-30.0, 30.0)).exp());
    (sp as f32, sig as f32)
}

#[allow(clippy::too_many_arguments)]
fn forward_step(
    backend: &FoundryBackend,
    model: &TrainablePurkinjeWm,
    rms_blk: &RmsNormBlock,
    s2_blk: &S2TripletNormBlock,
    sw_blk: &SwiGluBlock,
    b: usize,
    x_proj: Option<&[f32]>,
    y_cur: &[f32],
    z_cur: &[f32],
    tape: &mut StepTape,
    out_state: &mut [f32],
) {
    let rows = b * PURKINJE_SLOTS;
    let mut yz_cat = vec![0.0f32; rows * PURKINJE_YZ_DIM];
    for r in 0..rows {
        let dst = &mut yz_cat[r * PURKINJE_YZ_DIM..(r + 1) * PURKINJE_YZ_DIM];
        dst[..PURKINJE_DIM].copy_from_slice(&y_cur[r * PURKINJE_DIM..(r + 1) * PURKINJE_DIM]);
        dst[PURKINJE_DIM..].copy_from_slice(&z_cur[r * PURKINJE_DIM..(r + 1) * PURKINJE_DIM]);
    }

    let mut h = vec![0.0f32; rows * PURKINJE_DIM];
    let (prev, alpha) = if let Some(xp) = x_proj {
        model.w_yz_think.forward(
            backend,
            &TensorView::new(&yz_cat, rows, PURKINJE_YZ_DIM),
            &mut TensorMut::new(&mut h, rows, PURKINJE_DIM),
            &mut tape.yz_cache,
        );
        for i in 0..h.len() {
            h[i] += xp[i];
        }
        (z_cur, model.alpha_carry[0])
    } else {
        model.w_yz_commit.forward(
            backend,
            &TensorView::new(&yz_cat, rows, PURKINJE_YZ_DIM),
            &mut TensorMut::new(&mut h, rows, PURKINJE_DIM),
            &mut tape.yz_cache,
        );
        (y_cur, model.alpha_carry[1])
    };
    tape.prev_carry.resize(prev.len(), 0.0);
    tape.prev_carry.copy_from_slice(prev);

    let mix_floats = PURKINJE_SLOT_MIX_DIM * PURKINJE_DIM;
    let mut h_s2 = vec![0.0f32; rows * PURKINJE_DIM];
    let mut gu = vec![0.0f32; rows * PURKINJE_GATE_UP_DIM];
    let mut ff = vec![0.0f32; rows * PURKINJE_FF_DIM];
    let mut dn = vec![0.0f32; rows * PURKINJE_DIM];

    for (l, layer) in model.layers.iter().enumerate() {
        let lt = &mut tape.layer_tapes[l];
        lt.h_norm.resize(rows * PURKINJE_DIM, 0.0);
        rms_blk.forward(
            backend,
            &TensorView::new(&h, rows, PURKINJE_DIM),
            &mut TensorMut::new(&mut lt.h_norm, rows, PURKINJE_DIM),
            &mut lt.rms_cache,
        );

        lt.g_slot.resize(b * mix_floats, 0.0);
        lt.u_slot.resize(b * mix_floats, 0.0);
        lt.mid_slot.resize(b * mix_floats, 0.0);
        for bi in 0..b {
            let hn_b = &lt.h_norm[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            let gs_b = &mut lt.g_slot[bi * mix_floats..(bi + 1) * mix_floats];
            let us_b = &mut lt.u_slot[bi * mix_floats..(bi + 1) * mix_floats];
            let ms_b = &mut lt.mid_slot[bi * mix_floats..(bi + 1) * mix_floats];

            backend.gemm_nn(
                &layer.slot_gate,
                hn_b,
                PURKINJE_SLOT_MIX_DIM,
                PURKINJE_SLOTS,
                PURKINJE_DIM,
                0.0,
                gs_b,
            );
            backend.gemm_nn(
                &layer.slot_up,
                hn_b,
                PURKINJE_SLOT_MIX_DIM,
                PURKINJE_SLOTS,
                PURKINJE_DIM,
                0.0,
                us_b,
            );
            for i in 0..mix_floats {
                ms_b[i] = silu_and_deriv(gs_b[i]).0 * us_b[i];
            }
            let h_b = &mut h[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            backend.gemm_nn(
                &layer.slot_down,
                ms_b,
                PURKINJE_SLOTS,
                PURKINJE_SLOT_MIX_DIM,
                PURKINJE_DIM,
                1.0,
                h_b,
            );
        }

        s2_blk.forward(
            backend,
            &TensorView::new(&h, rows, PURKINJE_DIM),
            &mut TensorMut::new(&mut h_s2, rows, PURKINJE_DIM),
            &mut lt.s2_cache,
        );
        layer.w_gate_up.forward(
            backend,
            &TensorView::new(&h_s2, rows, PURKINJE_DIM),
            &mut TensorMut::new(&mut gu, rows, PURKINJE_GATE_UP_DIM),
            &mut lt.gu_cache,
        );
        sw_blk.forward(
            backend,
            &TensorView::new(&gu, rows, PURKINJE_GATE_UP_DIM),
            &mut TensorMut::new(&mut ff, rows, PURKINJE_FF_DIM),
            &mut lt.sw_cache,
        );
        layer.w_down.forward(
            backend,
            &TensorView::new(&ff, rows, PURKINJE_FF_DIM),
            &mut TensorMut::new(&mut dn, rows, PURKINJE_DIM),
            &mut lt.dn_cache,
        );
        for i in 0..h.len() {
            h[i] += dn[i];
        }
    }

    for i in 0..h.len() {
        h[i] += alpha * prev[i];
    }
    s2_blk.forward(
        backend,
        &TensorView::new(&h, rows, PURKINJE_DIM),
        &mut TensorMut::new(out_state, rows, PURKINJE_DIM),
        &mut tape.carry_s2_cache,
    );
}

#[allow(clippy::too_many_arguments)]
fn backward_step(
    backend: &FoundryBackend,
    model: &TrainablePurkinjeWm,
    rms_blk: &RmsNormBlock,
    s2_blk: &S2TripletNormBlock,
    sw_blk: &SwiGluBlock,
    b: usize,
    d_out_state: &[f32],
    tape: &StepTape,
    grads: &mut PurkinjeGrads,
    dx_proj_acc: &mut [f32],
    dy_acc: &mut [f32],
    dz_acc: &mut [f32],
) {
    let rows = b * PURKINJE_SLOTS;
    let mut dh = vec![0.0f32; rows * PURKINJE_DIM];
    s2_blk.backward(
        backend,
        &TensorView::new(d_out_state, rows, PURKINJE_DIM),
        &tape.carry_s2_cache,
        &mut ParamGradSlice::empty(),
        &mut TensorMut::new(&mut dh, rows, PURKINJE_DIM),
    );

    let alpha_idx = if tape.is_think { 0 } else { 1 };
    let alpha = model.alpha_carry[alpha_idx];
    let mut d_alpha = 0.0f64;
    for i in 0..dh.len() {
        d_alpha += (dh[i] as f64) * (tape.prev_carry[i] as f64);
        if tape.is_think {
            dz_acc[i] += alpha * dh[i];
        } else {
            dy_acc[i] += alpha * dh[i];
        }
    }
    grads.alpha_carry[alpha_idx] += d_alpha as f32;

    let mix_floats = PURKINJE_SLOT_MIX_DIM * PURKINJE_DIM;
    let mut d_ff = vec![0.0f32; rows * PURKINJE_FF_DIM];
    let mut d_gu = vec![0.0f32; rows * PURKINJE_GATE_UP_DIM];
    let mut dh_s2 = vec![0.0f32; rows * PURKINJE_DIM];
    let mut dh_from_s2 = vec![0.0f32; rows * PURKINJE_DIM];
    let mut d_mid = vec![0.0f32; mix_floats];
    let mut dg_s = vec![0.0f32; mix_floats];
    let mut du_s = vec![0.0f32; mix_floats];
    let mut dh_norm = vec![0.0f32; rows * PURKINJE_DIM];
    let mut dh_from_rms = vec![0.0f32; rows * PURKINJE_DIM];
    let mut dummy_rms = [0.0f32; PURKINJE_DIM];

    for l in (0..PURKINJE_LAYERS).rev() {
        let lt = &tape.layer_tapes[l];
        let layer = &model.layers[l];
        let lg = &mut grads.layers[l];

        layer.w_down.backward(
            backend,
            &TensorView::new(&dh, rows, PURKINJE_DIM),
            &lt.dn_cache,
            &mut ParamGradSlice::new(&mut lg.w_down),
            &mut TensorMut::new(&mut d_ff, rows, PURKINJE_FF_DIM),
        );
        sw_blk.backward(
            backend,
            &TensorView::new(&d_ff, rows, PURKINJE_FF_DIM),
            &lt.sw_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut d_gu, rows, PURKINJE_GATE_UP_DIM),
        );
        layer.w_gate_up.backward(
            backend,
            &TensorView::new(&d_gu, rows, PURKINJE_GATE_UP_DIM),
            &lt.gu_cache,
            &mut ParamGradSlice::new(&mut lg.w_gate_up),
            &mut TensorMut::new(&mut dh_s2, rows, PURKINJE_DIM),
        );
        s2_blk.backward(
            backend,
            &TensorView::new(&dh_s2, rows, PURKINJE_DIM),
            &lt.s2_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut dh_from_s2, rows, PURKINJE_DIM),
        );
        for i in 0..dh.len() {
            dh[i] += dh_from_s2[i];
        }

        for bi in 0..b {
            let dh_b = &dh[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            let hn_b = &lt.h_norm[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            let gs_b = &lt.g_slot[bi * mix_floats..(bi + 1) * mix_floats];
            let us_b = &lt.u_slot[bi * mix_floats..(bi + 1) * mix_floats];
            let ms_b = &lt.mid_slot[bi * mix_floats..(bi + 1) * mix_floats];

            backend.gemm_nt(
                dh_b,
                ms_b,
                PURKINJE_SLOTS,
                PURKINJE_SLOT_MIX_DIM,
                PURKINJE_DIM,
                1.0,
                &mut lg.slot_down,
            );
            backend.gemm_tn(
                &layer.slot_down,
                dh_b,
                PURKINJE_SLOTS,
                PURKINJE_SLOT_MIX_DIM,
                PURKINJE_DIM,
                0.0,
                &mut d_mid,
            );
            for i in 0..mix_floats {
                let (silu, dsilu) = silu_and_deriv(gs_b[i]);
                dg_s[i] = d_mid[i] * us_b[i] * dsilu;
                du_s[i] = d_mid[i] * silu;
            }
            backend.gemm_nt(
                &dg_s,
                hn_b,
                PURKINJE_SLOT_MIX_DIM,
                PURKINJE_SLOTS,
                PURKINJE_DIM,
                1.0,
                &mut lg.slot_gate,
            );
            backend.gemm_nt(
                &du_s,
                hn_b,
                PURKINJE_SLOT_MIX_DIM,
                PURKINJE_SLOTS,
                PURKINJE_DIM,
                1.0,
                &mut lg.slot_up,
            );
            let dhn_b = &mut dh_norm[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            backend.gemm_tn(
                &layer.slot_gate,
                &dg_s,
                PURKINJE_SLOT_MIX_DIM,
                PURKINJE_SLOTS,
                PURKINJE_DIM,
                0.0,
                dhn_b,
            );
            backend.gemm_tn(
                &layer.slot_up,
                &du_s,
                PURKINJE_SLOT_MIX_DIM,
                PURKINJE_SLOTS,
                PURKINJE_DIM,
                1.0,
                dhn_b,
            );
        }

        dummy_rms.fill(0.0);
        rms_blk.backward(
            backend,
            &TensorView::new(&dh_norm, rows, PURKINJE_DIM),
            &lt.rms_cache,
            &mut ParamGradSlice::new(&mut dummy_rms),
            &mut TensorMut::new(&mut dh_from_rms, rows, PURKINJE_DIM),
        );
        for i in 0..dh.len() {
            dh[i] += dh_from_rms[i];
        }
    }

    let mut dyz = vec![0.0f32; rows * PURKINJE_YZ_DIM];
    if tape.is_think {
        for i in 0..dh.len() {
            dx_proj_acc[i] += dh[i];
        }
        model.w_yz_think.backward(
            backend,
            &TensorView::new(&dh, rows, PURKINJE_DIM),
            &tape.yz_cache,
            &mut ParamGradSlice::new(&mut grads.w_yz_think),
            &mut TensorMut::new(&mut dyz, rows, PURKINJE_YZ_DIM),
        );
    } else {
        model.w_yz_commit.backward(
            backend,
            &TensorView::new(&dh, rows, PURKINJE_DIM),
            &tape.yz_cache,
            &mut ParamGradSlice::new(&mut grads.w_yz_commit),
            &mut TensorMut::new(&mut dyz, rows, PURKINJE_YZ_DIM),
        );
    }
    for r in 0..rows {
        let src = &dyz[r * PURKINJE_YZ_DIM..(r + 1) * PURKINJE_YZ_DIM];
        for d in 0..PURKINJE_DIM {
            dy_acc[r * PURKINJE_DIM + d] += src[d];
            dz_acc[r * PURKINJE_DIM + d] += src[PURKINJE_DIM + d];
        }
    }
}

/// Full differentiable forward pass of `TrainablePurkinjeWm` returning `(risk_raw_4, glial_raw_3, pred_hub_384)`.
pub fn forward_purkinje_rollout(
    backend: &FoundryBackend,
    model: &TrainablePurkinjeWm,
    batch: &[PurkinjeCounterfactualRow],
    tape: &mut PurkinjeRolloutTape,
    out_risk_raw_4: &mut [f32],
    out_glial_raw_3: &mut [f32],
    out_hub_unit_384: &mut [f32],
) {
    let b = batch.len();
    let rows = b * PURKINJE_SLOTS;
    let rms = RmsNormBlock::new(PURKINJE_DIM, 1e-6);
    let s2_lift = S2TripletNormBlock::new(PURKINJE_SPINS, PURKINJE_LIFT_EPS_SQ);
    let s2 = S2TripletNormBlock::new(PURKINJE_SPINS, 1e-8);
    let sw = SwiGluBlock::new(PURKINJE_FF_DIM);

    // 1. Assemble raw `[B, 16, 384]` pre-lift canvas
    let mut goals_flat = vec![0.0f32; b * PURKINJE_DIM];
    for (bi, row) in batch.iter().enumerate() {
        goals_flat[bi * PURKINJE_DIM..(bi + 1) * PURKINJE_DIM].copy_from_slice(&row.goal_384);
    }
    let mut goals_lifted = vec![0.0f32; b * PURKINJE_DIM];
    model.w_goal_lift.forward(
        backend,
        &TensorView::new(&goals_flat, b, PURKINJE_DIM),
        &mut TensorMut::new(&mut goals_lifted, b, PURKINJE_DIM),
        &mut tape.goal_lift_cache,
    );

    tape.chains_4x16
        .resize(b, [[0.0; PURKINJE_CHAIN_FEAT_DIM]; PURKINJE_SOMA_CHAINS]);
    tape.prefixes_3x32
        .resize(b, [[0.0; PURKINJE_PREFIX_FEAT_DIM]; PURKINJE_ACT_PREFIXES]);

    let mut x_raw = vec![0.0f32; b * CANVAS_FLOATS];
    for (bi, row) in batch.iter().enumerate() {
        let xb = &mut x_raw[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
        // Slots 0..8: Pulvinar + role
        for i in 0..PULVINAR_FLOATS {
            xb[i] = row.pulvinar_8x384[i] + model.slot_role_emb[i];
        }
        // Slots 8..12: 4 Somatic body-chains
        factor_somatic_body_chains_4x16(&row.kin_32, row.live_z_glial, &mut tape.chains_4x16[bi]);
        for (c_idx, feat) in tape.chains_4x16[bi].iter().enumerate() {
            let slot = 8 + c_idx;
            let dst = &mut xb[slot * PURKINJE_DIM..(slot + 1) * PURKINJE_DIM];
            let role = &model.slot_role_emb[slot * PURKINJE_DIM..(slot + 1) * PURKINJE_DIM];
            let w_base = c_idx * PURKINJE_DIM * PURKINJE_CHAIN_FEAT_DIM;
            let b_base = c_idx * PURKINJE_DIM;
            for d in 0..PURKINJE_DIM {
                let wr = &model.w_soma_chain[w_base + d * PURKINJE_CHAIN_FEAT_DIM
                    ..w_base + (d + 1) * PURKINJE_CHAIN_FEAT_DIM];
                let mut acc = model.b_soma_chain[b_base + d] + role[d];
                for f in 0..PURKINJE_CHAIN_FEAT_DIM {
                    acc += wr[f] * feat[f];
                }
                dst[d] = acc;
            }
        }
        // Slots 12..15: 3 Multi-horizon action prefixes
        extract_action_prefixes_3x32(&row.action_128, &mut tape.prefixes_3x32[bi]);
        for (p_idx, feat) in tape.prefixes_3x32[bi].iter().enumerate() {
            let slot = 12 + p_idx;
            let dst = &mut xb[slot * PURKINJE_DIM..(slot + 1) * PURKINJE_DIM];
            let role = &model.slot_role_emb[slot * PURKINJE_DIM..(slot + 1) * PURKINJE_DIM];
            let w_base = p_idx * PURKINJE_DIM * PURKINJE_PREFIX_FEAT_DIM;
            let b_base = p_idx * PURKINJE_DIM;
            for d in 0..PURKINJE_DIM {
                let wr = &model.w_act_prefix[w_base + d * PURKINJE_PREFIX_FEAT_DIM
                    ..w_base + (d + 1) * PURKINJE_PREFIX_FEAT_DIM];
                let mut acc = model.b_act_prefix[b_base + d] + role[d];
                for f in 0..PURKINJE_PREFIX_FEAT_DIM {
                    acc += wr[f] * feat[f];
                }
                dst[d] = acc;
            }
        }
        // Slot 15: Lifted Goal + role[15]
        let dst15 = &mut xb[15 * PURKINJE_DIM..16 * PURKINJE_DIM];
        let role15 = &model.slot_role_emb[15 * PURKINJE_DIM..16 * PURKINJE_DIM];
        let gl = &goals_lifted[bi * PURKINJE_DIM..(bi + 1) * PURKINJE_DIM];
        for d in 0..PURKINJE_DIM {
            dst15[d] = gl[d] + role15[d];
        }
    }

    let mut x_s2 = vec![0.0f32; rows * PURKINJE_DIM];
    s2_lift.forward(
        backend,
        &TensorView::new(&x_raw, rows, PURKINJE_DIM),
        &mut TensorMut::new(&mut x_s2, rows, PURKINJE_DIM),
        &mut tape.x_lift_s2_cache,
    );
    let mut x_proj = vec![0.0f32; rows * PURKINJE_DIM];
    model.w_x.forward(
        backend,
        &TensorView::new(&x_s2, rows, PURKINJE_DIM),
        &mut TensorMut::new(&mut x_proj, rows, PURKINJE_DIM),
        &mut tape.wx_cache,
    );

    // 2. Initialize `(y0, z0)` on `(S^2)^128`
    let mut y0_s2 = vec![0.0f32; CANVAS_FLOATS];
    let mut z0_s2 = vec![0.0f32; CANVAS_FLOATS];
    s2.forward(
        backend,
        &TensorView::new(&model.y_init, PURKINJE_SLOTS, PURKINJE_DIM),
        &mut TensorMut::new(&mut y0_s2, PURKINJE_SLOTS, PURKINJE_DIM),
        &mut tape.y_init_s2_cache,
    );
    s2.forward(
        backend,
        &TensorView::new(&model.z_init, PURKINJE_SLOTS, PURKINJE_DIM),
        &mut TensorMut::new(&mut z0_s2, PURKINJE_SLOTS, PURKINJE_DIM),
        &mut tape.z_init_s2_cache,
    );

    let mut y_in = vec![0.0f32; b * CANVAS_FLOATS];
    let mut z_states: Vec<Vec<f32>> = (0..=PURKINJE_THINK_TICKS)
        .map(|_| vec![0.0f32; b * CANVAS_FLOATS])
        .collect();
    for bi in 0..b {
        y_in[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS].copy_from_slice(&y0_s2);
        z_states[0][bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS].copy_from_slice(&z0_s2);
    }

    // 3. `PURKINJE_THINK_TICKS` (`3`) `think` steps + `1` `commit` step!
    for k in 0..PURKINJE_THINK_TICKS {
        let (left, right) = z_states.split_at_mut(k + 1);
        forward_step(
            backend,
            model,
            &rms,
            &s2,
            &sw,
            b,
            Some(&x_proj),
            &y_in,
            &left[k],
            &mut tape.think_tapes[k],
            &mut right[0],
        );
    }
    tape.y_final.resize(b * CANVAS_FLOATS, 0.0);
    forward_step(
        backend,
        model,
        &rms,
        &s2,
        &sw,
        b,
        None,
        &y_in,
        &z_states[PURKINJE_THINK_TICKS],
        &mut tape.commit_tape,
        &mut tape.y_final,
    );

    // 4. Readouts: `head_risk` (from `Slots 8..12`), `head_glial` (from `Slots 12..15`), `w_hub_proj` (from `Slot 14`)
    let mut s14_batch = vec![0.0f32; b * PURKINJE_DIM];
    for bi in 0..b {
        let yb = &tape.y_final[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
        let mut soma_pool = [0.0f32; PURKINJE_DIM];
        for s in 8..12 {
            let sl = &yb[s * PURKINJE_DIM..(s + 1) * PURKINJE_DIM];
            for d in 0..PURKINJE_DIM {
                soma_pool[d] += 0.25 * sl[d];
            }
        }
        for ri in 0..PURKINJE_RISK_DIM {
            let wr = &model.head_risk[ri * PURKINJE_DIM..(ri + 1) * PURKINJE_DIM];
            let mut acc = model.b_risk[ri];
            for d in 0..PURKINJE_DIM {
                acc += wr[d] * soma_pool[d];
            }
            out_risk_raw_4[bi * PURKINJE_RISK_DIM + ri] = acc;
        }
        for hi in 0..PURKINJE_ACT_PREFIXES {
            let sl = &yb[(12 + hi) * PURKINJE_DIM..(13 + hi) * PURKINJE_DIM];
            let wr = &model.head_glial[hi * PURKINJE_DIM..(hi + 1) * PURKINJE_DIM];
            let mut acc = model.b_glial[hi];
            for d in 0..PURKINJE_DIM {
                acc += wr[d] * sl[d];
            }
            out_glial_raw_3[bi * PURKINJE_ACT_PREFIXES + hi] = acc;
        }
        s14_batch[bi * PURKINJE_DIM..(bi + 1) * PURKINJE_DIM]
            .copy_from_slice(&yb[14 * PURKINJE_DIM..15 * PURKINJE_DIM]);
    }

    let mut hub_raw = vec![0.0f32; b * PURKINJE_DIM];
    model.w_hub_proj.forward(
        backend,
        &TensorView::new(&s14_batch, b, PURKINJE_DIM),
        &mut TensorMut::new(&mut hub_raw, b, PURKINJE_DIM),
        &mut tape.hub_cache,
    );
    tape.hub_raw_norms.resize(b, 1.0);
    for bi in 0..b {
        let hr = &hub_raw[bi * PURKINJE_DIM..(bi + 1) * PURKINJE_DIM];
        let norm = (hr.iter().map(|&v| v * v).sum::<f32>() + 1e-12).sqrt();
        tape.hub_raw_norms[bi] = norm;
        let dst = &mut out_hub_unit_384[bi * PURKINJE_DIM..(bi + 1) * PURKINJE_DIM];
        for d in 0..PURKINJE_DIM {
            dst[d] = hr[d] / norm;
        }
    }
}

/// Exact reverse-mode VJP (`backward`) across all 4 recursive calls + readout heads + sensory/prefix lifts!
#[allow(clippy::too_many_arguments)]
pub fn backward_purkinje_rollout(
    backend: &FoundryBackend,
    model: &TrainablePurkinjeWm,
    b: usize,
    out_hub_unit_384: &[f32],
    d_risk_raw_4: &[f32],
    d_glial_raw_3: &[f32],
    d_hub_unit_384: &[f32],
    tape: &PurkinjeRolloutTape,
    grads: &mut PurkinjeGrads,
) {
    let rows = b * PURKINJE_SLOTS;
    let rms = RmsNormBlock::new(PURKINJE_DIM, 1e-6);
    let s2_lift = S2TripletNormBlock::new(PURKINJE_SPINS, PURKINJE_LIFT_EPS_SQ);
    let s2 = S2TripletNormBlock::new(PURKINJE_SPINS, 1e-8);
    let sw = SwiGluBlock::new(PURKINJE_FF_DIM);

    let mut dy_final = vec![0.0f32; b * CANVAS_FLOATS];

    // 1. Backprop `w_hub_proj` (`L2Norm -> Linear -> Slot 14`)
    let mut d_hub_raw = vec![0.0f32; b * PURKINJE_DIM];
    for bi in 0..b {
        let u = &out_hub_unit_384[bi * PURKINJE_DIM..(bi + 1) * PURKINJE_DIM];
        let du = &d_hub_unit_384[bi * PURKINJE_DIM..(bi + 1) * PURKINJE_DIM];
        let inv_n = 1.0 / tape.hub_raw_norms[bi];
        let mut dot_u = 0.0f32;
        for d in 0..PURKINJE_DIM {
            dot_u += du[d] * u[d];
        }
        let dst = &mut d_hub_raw[bi * PURKINJE_DIM..(bi + 1) * PURKINJE_DIM];
        for d in 0..PURKINJE_DIM {
            dst[d] = (du[d] - dot_u * u[d]) * inv_n;
        }
    }
    let mut d_s14 = vec![0.0f32; b * PURKINJE_DIM];
    model.w_hub_proj.backward(
        backend,
        &TensorView::new(&d_hub_raw, b, PURKINJE_DIM),
        &tape.hub_cache,
        &mut ParamGradSlice::new(&mut grads.w_hub_proj),
        &mut TensorMut::new(&mut d_s14, b, PURKINJE_DIM),
    );

    // 2. Backprop `head_risk` (`Slots 8..12`) & `head_glial` (`Slots 12..15`) + accumulate `d_s14`
    for bi in 0..b {
        let yb = &tape.y_final[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
        let dyb = &mut dy_final[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];

        let mut soma_pool = [0.0f32; PURKINJE_DIM];
        for s in 8..12 {
            let sl = &yb[s * PURKINJE_DIM..(s + 1) * PURKINJE_DIM];
            for d in 0..PURKINJE_DIM {
                soma_pool[d] += 0.25 * sl[d];
            }
        }
        let mut d_soma_pool = [0.0f32; PURKINJE_DIM];
        for ri in 0..PURKINJE_RISK_DIM {
            let g = d_risk_raw_4[bi * PURKINJE_RISK_DIM + ri];
            grads.b_risk[ri] += g;
            let wr = &model.head_risk[ri * PURKINJE_DIM..(ri + 1) * PURKINJE_DIM];
            let gwr = &mut grads.head_risk[ri * PURKINJE_DIM..(ri + 1) * PURKINJE_DIM];
            for d in 0..PURKINJE_DIM {
                gwr[d] += g * soma_pool[d];
                d_soma_pool[d] += g * wr[d];
            }
        }
        for s in 8..12 {
            let dst = &mut dyb[s * PURKINJE_DIM..(s + 1) * PURKINJE_DIM];
            for d in 0..PURKINJE_DIM {
                dst[d] += 0.25 * d_soma_pool[d];
            }
        }

        for hi in 0..PURKINJE_ACT_PREFIXES {
            let g = d_glial_raw_3[bi * PURKINJE_ACT_PREFIXES + hi];
            grads.b_glial[hi] += g;
            let sl = &yb[(12 + hi) * PURKINJE_DIM..(13 + hi) * PURKINJE_DIM];
            let wr = &model.head_glial[hi * PURKINJE_DIM..(hi + 1) * PURKINJE_DIM];
            let gwr = &mut grads.head_glial[hi * PURKINJE_DIM..(hi + 1) * PURKINJE_DIM];
            let dst = &mut dyb[(12 + hi) * PURKINJE_DIM..(13 + hi) * PURKINJE_DIM];
            for d in 0..PURKINJE_DIM {
                gwr[d] += g * sl[d];
                dst[d] += g * wr[d];
            }
        }

        let dst14 = &mut dyb[14 * PURKINJE_DIM..15 * PURKINJE_DIM];
        let src14 = &d_s14[bi * PURKINJE_DIM..(bi + 1) * PURKINJE_DIM];
        for d in 0..PURKINJE_DIM {
            dst14[d] += src14[d];
        }
    }

    // 3. Backprop `commit` + `3` `think` steps
    let mut dx_proj = vec![0.0f32; b * CANVAS_FLOATS];
    let mut dy_in = vec![0.0f32; b * CANVAS_FLOATS];
    let mut dz_cur = vec![0.0f32; b * CANVAS_FLOATS];
    backward_step(
        backend,
        model,
        &rms,
        &s2,
        &sw,
        b,
        &dy_final,
        &tape.commit_tape,
        grads,
        &mut dx_proj,
        &mut dy_in,
        &mut dz_cur,
    );
    for k in (0..PURKINJE_THINK_TICKS).rev() {
        let mut dz_prev = vec![0.0f32; b * CANVAS_FLOATS];
        backward_step(
            backend,
            model,
            &rms,
            &s2,
            &sw,
            b,
            &dz_cur,
            &tape.think_tapes[k],
            grads,
            &mut dx_proj,
            &mut dy_in,
            &mut dz_prev,
        );
        dz_cur = dz_prev;
    }

    // 4. Backprop `(y_init, z_init)`
    let mut dy0_s2 = vec![0.0f32; CANVAS_FLOATS];
    let mut dz0_s2 = vec![0.0f32; CANVAS_FLOATS];
    for bi in 0..b {
        for i in 0..CANVAS_FLOATS {
            dy0_s2[i] += dy_in[bi * CANVAS_FLOATS + i];
            dz0_s2[i] += dz_cur[bi * CANVAS_FLOATS + i];
        }
    }
    let mut dy0_raw = vec![0.0f32; CANVAS_FLOATS];
    let mut dz0_raw = vec![0.0f32; CANVAS_FLOATS];
    s2.backward(
        backend,
        &TensorView::new(&dy0_s2, PURKINJE_SLOTS, PURKINJE_DIM),
        &tape.y_init_s2_cache,
        &mut ParamGradSlice::empty(),
        &mut TensorMut::new(&mut dy0_raw, PURKINJE_SLOTS, PURKINJE_DIM),
    );
    s2.backward(
        backend,
        &TensorView::new(&dz0_s2, PURKINJE_SLOTS, PURKINJE_DIM),
        &tape.z_init_s2_cache,
        &mut ParamGradSlice::empty(),
        &mut TensorMut::new(&mut dz0_raw, PURKINJE_SLOTS, PURKINJE_DIM),
    );
    for i in 0..CANVAS_FLOATS {
        grads.y_init[i] += dy0_raw[i];
        grads.z_init[i] += dz0_raw[i];
    }

    // 5. Backprop `x_proj -> w_x -> S2_lift -> slot_role_emb + w_soma_chain + w_act_prefix + w_goal_lift`
    let mut dx_s2 = vec![0.0f32; rows * PURKINJE_DIM];
    model.w_x.backward(
        backend,
        &TensorView::new(&dx_proj, rows, PURKINJE_DIM),
        &tape.wx_cache,
        &mut ParamGradSlice::new(&mut grads.w_x),
        &mut TensorMut::new(&mut dx_s2, rows, PURKINJE_DIM),
    );
    let mut dx_raw = vec![0.0f32; rows * PURKINJE_DIM];
    s2_lift.backward(
        backend,
        &TensorView::new(&dx_s2, rows, PURKINJE_DIM),
        &tape.x_lift_s2_cache,
        &mut ParamGradSlice::empty(),
        &mut TensorMut::new(&mut dx_raw, rows, PURKINJE_DIM),
    );

    let mut d_goals_lifted = vec![0.0f32; b * PURKINJE_DIM];
    for bi in 0..b {
        let dxb = &dx_raw[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
        for i in 0..CANVAS_FLOATS {
            grads.slot_role_emb[i] += dxb[i];
        }
        for (c_idx, feat) in tape.chains_4x16[bi].iter().enumerate() {
            let slot = 8 + c_idx;
            let gs = &dxb[slot * PURKINJE_DIM..(slot + 1) * PURKINJE_DIM];
            let w_base = c_idx * PURKINJE_DIM * PURKINJE_CHAIN_FEAT_DIM;
            let b_base = c_idx * PURKINJE_DIM;
            for d in 0..PURKINJE_DIM {
                let g = gs[d];
                grads.b_soma_chain[b_base + d] += g;
                let gwr = &mut grads.w_soma_chain[w_base + d * PURKINJE_CHAIN_FEAT_DIM
                    ..w_base + (d + 1) * PURKINJE_CHAIN_FEAT_DIM];
                for f in 0..PURKINJE_CHAIN_FEAT_DIM {
                    gwr[f] += g * feat[f];
                }
            }
        }
        for (p_idx, feat) in tape.prefixes_3x32[bi].iter().enumerate() {
            let slot = 12 + p_idx;
            let gs = &dxb[slot * PURKINJE_DIM..(slot + 1) * PURKINJE_DIM];
            let w_base = p_idx * PURKINJE_DIM * PURKINJE_PREFIX_FEAT_DIM;
            let b_base = p_idx * PURKINJE_DIM;
            for d in 0..PURKINJE_DIM {
                let g = gs[d];
                grads.b_act_prefix[b_base + d] += g;
                let gwr = &mut grads.w_act_prefix[w_base + d * PURKINJE_PREFIX_FEAT_DIM
                    ..w_base + (d + 1) * PURKINJE_PREFIX_FEAT_DIM];
                for f in 0..PURKINJE_PREFIX_FEAT_DIM {
                    gwr[f] += g * feat[f];
                }
            }
        }
        d_goals_lifted[bi * PURKINJE_DIM..(bi + 1) * PURKINJE_DIM]
            .copy_from_slice(&dxb[15 * PURKINJE_DIM..16 * PURKINJE_DIM]);
    }
    let mut d_goals_unused = vec![0.0f32; b * PURKINJE_DIM];
    model.w_goal_lift.backward(
        backend,
        &TensorView::new(&d_goals_lifted, b, PURKINJE_DIM),
        &tape.goal_lift_cache,
        &mut ParamGradSlice::new(&mut grads.w_goal_lift),
        &mut TensorMut::new(&mut d_goals_unused, b, PURKINJE_DIM),
    );
}

fn build_purkinje_hybrid_optimizer() -> HybridOptimizer {
    let specs = vec![
        HybridParamSpec::internal_2d(
            "w_soma_chain",
            PURKINJE_SOMA_CHAINS * PURKINJE_DIM,
            PURKINJE_CHAIN_FEAT_DIM,
        ),
        HybridParamSpec::vector_or_tap("b_soma_chain", PURKINJE_SOMA_CHAINS * PURKINJE_DIM, false),
        HybridParamSpec::internal_2d(
            "w_act_prefix",
            PURKINJE_ACT_PREFIXES * PURKINJE_DIM,
            PURKINJE_PREFIX_FEAT_DIM,
        ),
        HybridParamSpec::vector_or_tap("b_act_prefix", PURKINJE_ACT_PREFIXES * PURKINJE_DIM, false),
        HybridParamSpec::internal_2d("w_goal_lift", PURKINJE_DIM, PURKINJE_DIM),
        HybridParamSpec::vector_or_tap("b_goal_lift", PURKINJE_DIM, false),
        HybridParamSpec::readout_or_embed("slot_role_emb", CANVAS_FLOATS, false),
        HybridParamSpec::readout_or_embed("y_init", CANVAS_FLOATS, false),
        HybridParamSpec::readout_or_embed("z_init", CANVAS_FLOATS, false),
        HybridParamSpec::internal_2d("w_x", PURKINJE_DIM, PURKINJE_DIM),
        HybridParamSpec::internal_2d("w_yz_think", PURKINJE_DIM, PURKINJE_YZ_DIM),
        HybridParamSpec::vector_or_tap("b_think", PURKINJE_DIM, false),
        HybridParamSpec::internal_2d("w_yz_commit", PURKINJE_DIM, PURKINJE_YZ_DIM),
        HybridParamSpec::vector_or_tap("b_commit", PURKINJE_DIM, false),
        HybridParamSpec::vector_or_tap("alpha_carry", 2, false),
        HybridParamSpec::internal_2d("layers.0.slot_gate", PURKINJE_SLOT_MIX_DIM, PURKINJE_SLOTS),
        HybridParamSpec::internal_2d("layers.0.slot_up", PURKINJE_SLOT_MIX_DIM, PURKINJE_SLOTS),
        HybridParamSpec::internal_2d("layers.0.slot_down", PURKINJE_SLOTS, PURKINJE_SLOT_MIX_DIM),
        HybridParamSpec::internal_2d("layers.0.w_gate_up", PURKINJE_GATE_UP_DIM, PURKINJE_DIM),
        HybridParamSpec::internal_2d("layers.0.w_down", PURKINJE_DIM, PURKINJE_FF_DIM),
        HybridParamSpec::vector_or_tap("head_risk", PURKINJE_RISK_DIM * PURKINJE_DIM, true),
        HybridParamSpec::vector_or_tap("b_risk", PURKINJE_RISK_DIM, false),
        HybridParamSpec::vector_or_tap("head_glial", PURKINJE_ACT_PREFIXES * PURKINJE_DIM, true),
        HybridParamSpec::vector_or_tap("b_glial", PURKINJE_ACT_PREFIXES, false),
        HybridParamSpec::readout_or_embed("w_hub_proj", PURKINJE_DIM * PURKINJE_DIM, true),
        HybridParamSpec::vector_or_tap("b_hub_proj", PURKINJE_DIM, false),
    ];
    let muon_cfg = MuonConfig {
        momentum: 0.95,
        weight_decay: 0.04,
        ns_steps: 5,
        scale_mode: MuonScaleMode::RmsMatched,
    };
    let adamw_cfg = AdamWConfig {
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.04,
    };
    HybridOptimizer::new(specs, muon_cfg, adamw_cfg, 1.0)
}

/// Evaluate counterfactual recovery preference accuracy (`score(recovery) > score(failing)` on matched
/// pre-fault pairs), fault classification accuracy, Glial MAE, and future Hub cosine.
fn evaluate_purkinje_counterfactuals(
    backend: &FoundryBackend,
    model: &mut TrainablePurkinjeWm,
    eval_rows: &[PurkinjeCounterfactualRow],
    qat: bool,
) -> (f32, f32, f32, f32) {
    if eval_rows.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    model.set_qat(qat);
    let b = eval_rows.len();
    let mut tape = PurkinjeRolloutTape::new(b, model);
    let mut risk_raw = vec![0.0f32; b * PURKINJE_RISK_DIM];
    let mut glial_raw = vec![0.0f32; b * PURKINJE_ACT_PREFIXES];
    let mut hub_unit = vec![0.0f32; b * PURKINJE_DIM];
    forward_purkinje_rollout(
        backend,
        model,
        eval_rows,
        &mut tape,
        &mut risk_raw,
        &mut glial_raw,
        &mut hub_unit,
    );

    let cfg = PurkinjeConfig::default();
    let mut scores = vec![0.0f32; b];
    let mut cls_ok = 0usize;
    let mut glial_err = 0.0f64;
    let mut hub_cos_sum = 0.0f64;

    for (bi, row) in eval_rows.iter().enumerate() {
        let rr = &risk_raw[bi * PURKINJE_RISK_DIM..(bi + 1) * PURKINJE_RISK_DIM];
        let gr = &glial_raw[bi * PURKINJE_ACT_PREFIXES..(bi + 1) * PURKINJE_ACT_PREFIXES];
        let hu = &hub_unit[bi * PURKINJE_DIM..(bi + 1) * PURKINJE_DIM];

        let p_fall = 1.0 / (1.0 + (-rr[0]).exp());
        let pred_tilt = 0.25 * softplus_and_deriv(rr[1]).0;
        let p_stall = 1.0 / (1.0 + (-rr[2]).exp());
        let g_prog = rr[3].tanh();

        let z0 = softplus_and_deriv(gr[0]).0;
        let z1 = softplus_and_deriv(gr[1]).0;
        let z2 = softplus_and_deriv(gr[2]).0;
        glial_err += ((z0 - row.target_z_glial_3[0]).abs()
            + (z1 - row.target_z_glial_3[1]).abs()
            + (z2 - row.target_z_glial_3[2]).abs()) as f64
            / 3.0;

        let fall_match = (p_fall >= 0.5) == (row.target_risk_4[0] >= 0.5);
        let stall_match = (p_stall >= 0.5) == (row.target_risk_4[2] >= 0.5);
        if fall_match && stall_match {
            cls_ok += 1;
        }

        let mut g_unit = row.goal_384;
        let gn = g_unit.iter().map(|&v| v * v).sum::<f32>().sqrt() + 1e-12;
        for v in &mut g_unit {
            *v /= gn;
        }
        let goal_cos: f32 = hu.iter().zip(g_unit.iter()).map(|(a, b)| a * b).sum();
        let tgt_cos: f64 = hu
            .iter()
            .zip(row.target_hub_384.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        hub_cos_sum += tgt_cos;

        let g_max = z0.max(z1).max(z2);
        scores[bi] = cfg.w_goal * (0.5 * goal_cos + 0.5 * g_prog)
            - cfg.w_fall * p_fall
            - cfg.w_tilt * pred_tilt
            - cfg.w_stall * p_stall
            - cfg.lambda_glial * (g_max - 2.2).max(0.0);
    }

    // Consecutive pairs `(2*p = failing, 2*p+1 = recovery)` test counterfactual branch selection!
    let mut pair_tot = 0usize;
    let mut pair_ok = 0usize;
    for p in 0..(b / 2) {
        let r_fail = &eval_rows[2 * p];
        let r_rec = &eval_rows[2 * p + 1];
        let fail_bad = r_fail.target_risk_4[0] > 0.5 || r_fail.target_risk_4[2] > 0.5;
        let rec_good = r_rec.target_risk_4[0] < 0.5 && r_rec.target_risk_4[2] < 0.5;
        if fail_bad && rec_good {
            pair_tot += 1;
            if scores[2 * p + 1] > scores[2 * p] {
                pair_ok += 1;
            }
        }
    }
    let veto_acc = if pair_tot > 0 {
        (pair_ok as f32) / (pair_tot as f32)
    } else {
        (cls_ok as f32) / (b as f32)
    };

    (
        veto_acc,
        (cls_ok as f32) / (b as f32),
        (glial_err / (b as f64)) as f32,
        (hub_cos_sum / (b as f64)) as f32,
    )
}

/// Run the full pure-Rust `Purkinje-WM` counterfactual trainer (`MSG-049` §§1 & 4).
pub fn run_train_purkinje_wm(cfg: &PurkinjeTrainConfig) -> Result<PurkinjeTrainReport, String> {
    let t0 = Instant::now();
    let backend = FoundryBackend::auto_detect();
    let (train_rows, eval_rows) = load_purkinje_datasets(cfg)?;
    let b = cfg.batch_size.max(4).min(train_rows.len());
    let total_steps = cfg.steps.max(1);
    let qat_start = (total_steps * 25) / 100;

    println!(
        "[cerebro-foundry train-purkinje-wm] device={:?} simd={:?} | train={} eval={} steps={} B={b}",
        backend.device(),
        backend.simd(),
        train_rows.len(),
        eval_rows.len(),
        total_steps
    );

    let mut rng = FoundryRng::new(cfg.seed);
    let mut model = TrainablePurkinjeWm::new(&mut rng);
    let mut grads = PurkinjeGrads::new(&model);
    let mut opt = build_purkinje_hybrid_optimizer();

    let muon_params: Vec<String> = opt
        .muon_param_names()
        .into_iter()
        .map(String::from)
        .collect();
    let adamw_params: Vec<String> = opt
        .adamw_param_names()
        .into_iter()
        .map(String::from)
        .collect();

    let (initial_counterfactual_veto_acc, _, _, _) =
        evaluate_purkinje_counterfactuals(&backend, &mut model, &eval_rows, false);

    let sched = CosineLrSchedule::new(cfg.lr, 0.10, (total_steps / 12).clamp(1, 100), total_steps);
    let mut perm: Vec<usize> = (0..train_rows.len()).collect();
    shuffle_usize(&mut perm, &mut rng);
    let mut cursor = 0usize;
    let mut tape = PurkinjeRolloutTape::new(b, &model);

    let inv_b = 1.0 / (b as f64);
    for step in 0..total_steps {
        let qat = step >= qat_start;
        model.set_qat(qat);
        grads.zero();

        let mut batch = Vec::with_capacity(b);
        for _ in 0..b {
            if cursor >= perm.len() {
                shuffle_usize(&mut perm, &mut rng);
                cursor = 0;
            }
            batch.push(train_rows[perm[cursor]].clone());
            cursor += 1;
        }

        let mut risk_raw = vec![0.0f32; b * PURKINJE_RISK_DIM];
        let mut glial_raw = vec![0.0f32; b * PURKINJE_ACT_PREFIXES];
        let mut hub_unit = vec![0.0f32; b * PURKINJE_DIM];
        forward_purkinje_rollout(
            &backend,
            &model,
            &batch,
            &mut tape,
            &mut risk_raw,
            &mut glial_raw,
            &mut hub_unit,
        );

        let mut d_risk = vec![0.0f32; b * PURKINJE_RISK_DIM];
        let mut d_glial = vec![0.0f32; b * PURKINJE_ACT_PREFIXES];
        let mut d_hub = vec![0.0f32; b * PURKINJE_DIM];
        let mut loss_val = 0.0f64;

        for (bi, row) in batch.iter().enumerate() {
            let rr = &risk_raw[bi * PURKINJE_RISK_DIM..(bi + 1) * PURKINJE_RISK_DIM];
            let dr = &mut d_risk[bi * PURKINJE_RISK_DIM..(bi + 1) * PURKINJE_RISK_DIM];

            // 1a. `p_fall` BCE (`rr[0]`)
            let l_fall = rr[0] as f64;
            let t_fall = row.target_risk_4[0].clamp(0.0, 1.0) as f64;
            loss_val +=
                (l_fall.max(0.0) - l_fall * t_fall + (1.0 + (-l_fall.abs()).exp()).ln()) * inv_b;
            dr[0] = ((1.0 / (1.0 + (-l_fall).exp()) - t_fall) * inv_b) as f32;

            // 1b. `pred_tilt_rad = 0.25 * softplus(rr[1])` Smooth Huber (`delta = 0.20`)
            let (sp1, dsp1) = softplus_and_deriv(rr[1]);
            let pred_tilt = 0.25 * sp1;
            let (lt, gt) = smooth_huber_1d(pred_tilt, row.target_risk_4[1], 0.20);
            loss_val += lt * inv_b;
            dr[1] = (gt * 0.25 * (dsp1 as f64) * inv_b) as f32;

            // 1c. `p_stall_overload` BCE (`rr[2]`)
            let l_st = rr[2] as f64;
            let t_st = row.target_risk_4[2].clamp(0.0, 1.0) as f64;
            loss_val += (l_st.max(0.0) - l_st * t_st + (1.0 + (-l_st.abs()).exp()).ln()) * inv_b;
            dr[2] = ((1.0 / (1.0 + (-l_st).exp()) - t_st) * inv_b) as f32;

            // 1d. `goal_progress = tanh(rr[3])` Smooth Huber (`delta = 0.25`)
            let th = rr[3].tanh();
            let dth = (1.0 - th * th) as f64;
            let (lp, gp) = smooth_huber_1d(th, row.target_risk_4[3], 0.25);
            loss_val += lp * inv_b;
            dr[3] = (gp * dth * inv_b) as f32;

            // 2. Multi-horizon `z_glial` (`[z_4, z_8, z_16]`, Smooth Huber `delta = 0.50`)
            let gr = &glial_raw[bi * PURKINJE_ACT_PREFIXES..(bi + 1) * PURKINJE_ACT_PREFIXES];
            let dg = &mut d_glial[bi * PURKINJE_ACT_PREFIXES..(bi + 1) * PURKINJE_ACT_PREFIXES];
            for hi in 0..PURKINJE_ACT_PREFIXES {
                let (sp, dsp) = softplus_and_deriv(gr[hi]);
                let (lz, gz) = smooth_huber_1d(sp, row.target_z_glial_3[hi], 0.50);
                loss_val += (lz / 3.0) * inv_b;
                dg[hi] = ((gz / 3.0) * (dsp as f64) * inv_b) as f32;
            }

            // 3. Future `384d` Hub cosine loss (`0.5 * (1 - cos)`)
            let hu = &hub_unit[bi * PURKINJE_DIM..(bi + 1) * PURKINJE_DIM];
            let dhu = &mut d_hub[bi * PURKINJE_DIM..(bi + 1) * PURKINJE_DIM];
            let cos: f64 = hu
                .iter()
                .zip(row.target_hub_384.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            loss_val += 0.5 * (1.0 - cos) * inv_b;
            let hc = (-0.5 * inv_b) as f32;
            for d in 0..PURKINJE_DIM {
                dhu[d] = hc * row.target_hub_384[d];
            }
        }

        backward_purkinje_rollout(
            &backend, &model, b, &hub_unit, &d_risk, &d_glial, &d_hub, &tape, &mut grads,
        );

        let lr = sched.lr_at(step);
        step_purkinje_optimizer(&backend, &mut opt, lr, &mut model, &mut grads);

        let log_every = (total_steps / 5).max(1);
        if (step + 1) % log_every == 0 || step + 1 == total_steps {
            println!(
                "  [Step {:04}/{} {}] wm_loss={loss_val:.4} lr={lr:.5} ({:.1}s)",
                step + 1,
                total_steps,
                if qat { "QAT " } else { "FP32" },
                t0.elapsed().as_secs_f64()
            );
        }
    }

    let (final_counterfactual_veto_acc, final_fault_cls_acc, final_z_glial_mae, final_hub_cosine) =
        evaluate_purkinje_counterfactuals(&backend, &mut model, &eval_rows, true);

    let mut meta = BTreeMap::new();
    meta.insert("cerebro_arch".into(), "purkinje_wm_v1".into());
    meta.insert("version".into(), "1.4.0-rust-foundry".into());
    meta.insert("n_think_ticks".into(), PURKINJE_THINK_TICKS.to_string());

    export_q8_safetensors_file(&model.export_tensors(), &meta, &cfg.out_q8_path)
        .map_err(|e| format!("failed to export purkinje-wm .q8.safetensors: {e}"))?;
    let q8_bytes = std::fs::metadata(&cfg.out_q8_path)
        .map(|m| m.len() as usize)
        .unwrap_or(0);

    // Live `[128, 384]` single-pass verification & latency benchmark inside `PurkinjeWorldModel`!
    let mmap_out = MmapWeights::open(&cfg.out_q8_path)
        .map_err(|e| format!("PurkinjeWorldModel mmap open failed: {e}"))?;
    let p_cfg = PurkinjeConfig::from_weights_metadata(&mmap_out).unwrap_or_default();
    let wm = PurkinjeWorldModel::new(mmap_out, p_cfg)
        .map_err(|e| format!("PurkinjeWorldModel::new failed: {e}"))?;

    // Construct an 8-candidate counterfactual test bank from matched pre-fault `eval_rows[0]` (failing) & `eval_rows[1]` (recovery)!
    let probe = &eval_rows[0];
    let mut cands_8 = [probe.action_128; PURKINJE_K_BRANCHES];
    if eval_rows.len() >= 2 {
        cands_8[1] = eval_rows[1].action_128;
    }
    let dec = wm.evaluate_candidates_and_arbitrate(
        &probe.pulvinar_8x384,
        &probe.kin_32,
        probe.live_z_glial,
        &probe.goal_384,
        &cands_8,
        None,
        |_| 0.0,
    );

    // Verify QAT vs Serve parity on `branch 0` `p_fall` & `pred_z_glial_3`
    model.set_qat(true);
    let mut one_tape = PurkinjeRolloutTape::new(1, &model);
    let mut rr1 = [0.0f32; PURKINJE_RISK_DIM];
    let mut gr1 = [0.0f32; PURKINJE_ACT_PREFIXES];
    let mut hu1 = [0.0f32; PURKINJE_DIM];
    forward_purkinje_rollout(
        &backend,
        &model,
        std::slice::from_ref(probe),
        &mut one_tape,
        &mut rr1,
        &mut gr1,
        &mut hu1,
    );
    let qat_p_fall = 1.0 / (1.0 + (-rr1[0]).exp());
    let qat_z0 = softplus_and_deriv(gr1[0]).0;
    let serve_z0 = dec.branches[0].pred_z_glial_3[0];
    let z0_rel_err = (qat_z0 - serve_z0).abs() / serve_z0.abs().max(1.0);
    let qat_vs_serve_score_max_err = (qat_p_fall - dec.branches[0].p_fall).abs().max(z0_rel_err);

    // Warmup + timed `[128, 384]` single-pass latency measurement
    let _ = wm.evaluate_candidates_and_arbitrate(
        &probe.pulvinar_8x384,
        &probe.kin_32,
        probe.live_z_glial,
        &probe.goal_384,
        &cands_8,
        None,
        |_| 0.0,
    );
    let t_bench = Instant::now();
    let iters = 32usize;
    for _ in 0..iters {
        let d = wm.evaluate_candidates_and_arbitrate(
            &probe.pulvinar_8x384,
            &probe.kin_32,
            probe.live_z_glial,
            &probe.goal_384,
            &cands_8,
            None,
            |_| 0.0,
        );
        std::hint::black_box(&d);
    }
    let infer_k8_128row_latency_us = (t_bench.elapsed().as_secs_f64() * 1e6) / (iters as f64);

    let runtime_smoke_passed =
        qat_vs_serve_score_max_err < 2e-2 && dec.branches.iter().all(|b| b.score.is_finite());

    Ok(PurkinjeTrainReport {
        out_q8_path: cfg.out_q8_path.display().to_string(),
        q8_bytes,
        train_rows: train_rows.len(),
        eval_rows: eval_rows.len(),
        steps: total_steps,
        batch_size: b,
        initial_counterfactual_veto_acc,
        final_counterfactual_veto_acc,
        final_fault_cls_acc,
        final_z_glial_mae,
        final_hub_cosine,
        qat_vs_serve_score_max_err,
        infer_k8_128row_latency_us,
        muon_params,
        adamw_params,
        runtime_smoke_passed,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    })
}

#[inline]
fn smooth_huber_1d(pred: f32, target: f32, delta: f64) -> (f64, f64) {
    let diff = (pred - target) as f64;
    let rad = (delta * delta + diff * diff).sqrt();
    let loss = delta * (rad - delta);
    let grad = delta * (diff / rad);
    (loss, grad)
}

fn step_purkinje_optimizer(
    backend: &FoundryBackend,
    opt: &mut HybridOptimizer,
    lr: f32,
    m: &mut TrainablePurkinjeWm,
    g: &mut PurkinjeGrads,
) {
    let (gw_gl, gb_gl) = g.w_goal_lift.split_at_mut(PURKINJE_DIM * PURKINJE_DIM);
    let (gw_th, gb_th) = g.w_yz_think.split_at_mut(PURKINJE_DIM * PURKINJE_YZ_DIM);
    let (gw_cm, gb_cm) = g.w_yz_commit.split_at_mut(PURKINJE_DIM * PURKINJE_YZ_DIM);
    let (gw_hb, gb_hb) = g.w_hub_proj.split_at_mut(PURKINJE_DIM * PURKINJE_DIM);

    let b_gl = m.w_goal_lift.bias.as_mut().unwrap();
    let b_th = m.w_yz_think.bias.as_mut().unwrap();
    let b_cm = m.w_yz_commit.bias.as_mut().unwrap();
    let b_hb = m.w_hub_proj.bias.as_mut().unwrap();
    let [ref mut l0] = m.layers;
    let [ref mut gl0] = g.layers;

    opt.step(
        backend,
        lr,
        &mut [
            &mut m.w_soma_chain,
            &mut m.b_soma_chain,
            &mut m.w_act_prefix,
            &mut m.b_act_prefix,
            &mut m.w_goal_lift.weight,
            b_gl,
            &mut m.slot_role_emb,
            &mut m.y_init,
            &mut m.z_init,
            &mut m.w_x.weight,
            &mut m.w_yz_think.weight,
            b_th,
            &mut m.w_yz_commit.weight,
            b_cm,
            &mut m.alpha_carry,
            &mut l0.slot_gate,
            &mut l0.slot_up,
            &mut l0.slot_down,
            &mut l0.w_gate_up.weight,
            &mut l0.w_down.weight,
            &mut m.head_risk,
            &mut m.b_risk,
            &mut m.head_glial,
            &mut m.b_glial,
            &mut m.w_hub_proj.weight,
            b_hb,
        ],
        &mut [
            &mut g.w_soma_chain,
            &mut g.b_soma_chain,
            &mut g.w_act_prefix,
            &mut g.b_act_prefix,
            gw_gl,
            gb_gl,
            &mut g.slot_role_emb,
            &mut g.y_init,
            &mut g.z_init,
            &mut g.w_x,
            gw_th,
            gb_th,
            gw_cm,
            gb_cm,
            &mut g.alpha_carry,
            &mut gl0.slot_gate,
            &mut gl0.slot_up,
            &mut gl0.slot_down,
            &mut gl0.w_gate_up,
            &mut gl0.w_down,
            &mut g.head_risk,
            &mut g.b_risk,
            &mut g.head_glial,
            &mut g.b_glial,
            gw_hb,
            gb_hb,
        ],
    );
}

fn load_purkinje_datasets(
    cfg: &PurkinjeTrainConfig,
) -> Result<
    (
        Vec<PurkinjeCounterfactualRow>,
        Vec<PurkinjeCounterfactualRow>,
    ),
    String,
> {
    if let Some(ref p) = cfg.dataset_path {
        if p.is_file() {
            let all = load_purkinje_safetensors(p)?;
            // Preserve even pair boundaries (`2*k`, `2*k+1`)
            let mut split = ((all.len() * 84) / 100) & !1;
            if split == 0 {
                split = all.len().min(2);
            }
            let train = all[..split].to_vec();
            let eval = if split < all.len() {
                all[split..].to_vec()
            } else {
                all.clone()
            };
            return Ok((train, eval));
        }
    }
    let all = build_synthetic_purkinje_counterfactuals(120, cfg.seed);
    Ok((all[..96].to_vec(), all[96..].to_vec()))
}

fn load_purkinje_safetensors(path: &Path) -> Result<Vec<PurkinjeCounterfactualRow>, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    // SAFETY: read-only `.safetensors` dataset shard.
    let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
    let st = SafeTensors::deserialize(&mmap).map_err(|e| e.to_string())?;

    let pv = st.tensor("pulvinar_8x384").map_err(|e| e.to_string())?;
    let kt = st.tensor("kin_32").map_err(|e| e.to_string())?;
    let zt = st.tensor("live_z_glial").map_err(|e| e.to_string())?;
    let gt = st.tensor("goal_384").map_err(|e| e.to_string())?;
    let at = st.tensor("action_128").map_err(|e| e.to_string())?;
    let rt = st.tensor("target_risk_4").map_err(|e| e.to_string())?;
    let gzt = st.tensor("target_z_glial_3").map_err(|e| e.to_string())?;
    let ht = st.tensor("target_hub_384").map_err(|e| e.to_string())?;

    for t in [&pv, &kt, &zt, &gt, &at, &rt, &gzt, &ht] {
        if t.dtype() != Dtype::F32 {
            return Err("purkinje shard tensors must have dtype F32".into());
        }
    }
    let n = pv.shape()[0];
    let read_f32_row = |raw: &[u8], row: usize, dim: usize, dst: &mut [f32]| {
        for (d, ch) in raw[row * dim * 4..(row + 1) * dim * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            dst[d] = f32::from_le_bytes(*ch);
        }
    };

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut pulvinar_8x384 = [0.0f32; PULVINAR_FLOATS];
        let mut kin_32 = [0.0f32; 32];
        let mut z_arr = [0.0f32; 1];
        let mut goal_384 = [0.0f32; PURKINJE_DIM];
        let mut action_128 = [0.0f32; CEREBELLUM_ACT_DIM];
        let mut target_risk_4 = [0.0f32; PURKINJE_RISK_DIM];
        let mut target_z_glial_3 = [0.0f32; PURKINJE_ACT_PREFIXES];
        let mut target_hub_384 = [0.0f32; PURKINJE_DIM];

        read_f32_row(pv.data(), i, PULVINAR_FLOATS, &mut pulvinar_8x384);
        read_f32_row(kt.data(), i, 32, &mut kin_32);
        read_f32_row(zt.data(), i, 1, &mut z_arr);
        read_f32_row(gt.data(), i, PURKINJE_DIM, &mut goal_384);
        read_f32_row(at.data(), i, CEREBELLUM_ACT_DIM, &mut action_128);
        read_f32_row(rt.data(), i, PURKINJE_RISK_DIM, &mut target_risk_4);
        read_f32_row(gzt.data(), i, PURKINJE_ACT_PREFIXES, &mut target_z_glial_3);
        read_f32_row(ht.data(), i, PURKINJE_DIM, &mut target_hub_384);

        out.push(PurkinjeCounterfactualRow {
            pulvinar_8x384,
            kin_32,
            live_z_glial: z_arr[0],
            goal_384,
            action_128,
            target_risk_4,
            target_z_glial_3,
            target_hub_384,
        });
    }
    Ok(out)
}

/// Generate matched counterfactual `(failing, recovery)` pairs (`MSG-049` §1):
/// For each pre-fault state (`asymmetric_shove`, `knee_stall`, `sustained_overload`), emits:
/// - Row `2*p`: failing open-loop stride (`p_fall = 1` or `p_stall = 1`, `z_glial_16 = 6.2`),
/// - Row `2*p + 1`: **identical sensory state** + stabilized recovery action chunk (`p_fall = 0`, `z_glial_16 = 1.1`)!
pub fn build_synthetic_purkinje_counterfactuals(
    n_even: usize,
    seed: u64,
) -> Vec<PurkinjeCounterfactualRow> {
    let pairs = (n_even.max(2)) / 2;
    let mut rng = FoundryRng::new(seed ^ 0x902C_2026);

    let mut pulm_protos = [[0.0f32; PULVINAR_FLOATS]; 3];
    let mut goal_protos = [[0.0f32; PURKINJE_DIM]; 3];
    let mut hub_safe_protos = [[0.0f32; PURKINJE_DIM]; 3];
    let mut hub_fail_protos = [[0.0f32; PURKINJE_DIM]; 3];
    for m in 0..3 {
        rng.fill_normal(&mut pulm_protos[m], 0.55);
        cerebro_infer::normalize_s2_flat_in_place(&mut pulm_protos[m], 1e-8);
        rng.fill_normal(&mut goal_protos[m], 0.08);
        let gn = goal_protos[m].iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut goal_protos[m] {
            *v /= gn;
        }
        hub_safe_protos[m] = goal_protos[m];
        rng.fill_normal(&mut hub_fail_protos[m], 0.08);
        let fnm = hub_fail_protos[m].iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in &mut hub_fail_protos[m] {
            *v /= fnm;
        }
    }

    let mut out = Vec::with_capacity(pairs * 2);
    for p in 0..pairs {
        let regime = p % 3; // 0 = asymmetric_shove, 1 = knee_stall, 2 = sustained_overload
        let mut pulvinar_8x384 = pulm_protos[regime];
        for v in &mut pulvinar_8x384 {
            *v += rng.uniform_f32(-0.03, 0.03);
        }
        cerebro_infer::normalize_s2_flat_in_place(&mut pulvinar_8x384, 1e-8);

        let mut kin_32 = [0.0f32; 32];
        let live_z_glial = match regime {
            0 => {
                kin_32[18] = 0.75; // IMU lateral acc
                kin_32[21] = 1.30; // IMU gyro roll
                kin_32[30] = 0.35; // tilt
                3.4
            }
            1 => {
                kin_32[6] = -0.35; // right knee locked
                kin_32[14] = 0.0;
                kin_32[28] = 2.1; // thermal spike
                3.9
            }
            _ => {
                kin_32[20] = -1.2; // heavy downward load
                kin_32[16] = 1.0;
                kin_32[17] = 1.0;
                3.2
            }
        };
        let goal_384 = goal_protos[regime];

        // Failing open-loop waddle vs counterfactual recovery action chunk!
        let mut act_fail = [0.0f32; CEREBELLUM_ACT_DIM];
        let mut act_rec = [0.0f32; CEREBELLUM_ACT_DIM];
        for h in 0..CEREBELLUM_HORIZON {
            let tau = (h as f32) / ((CEREBELLUM_HORIZON - 1) as f32);
            let wave = (tau * std::f32::consts::PI * 2.0).sin();
            let onset = (tau * std::f32::consts::PI).sin();
            let ramp = 1.0 - (-3.0 * (tau + 0.1)).exp();

            act_fail[h * CEREBELLUM_DOF..(h + 1) * CEREBELLUM_DOF].copy_from_slice(&[
                0.0,
                0.0,
                0.24 * wave,
                -0.18 * wave,
                0.10 * wave,
                -0.24 * wave,
                -0.30, // keeps driving into stalled/unbalanced knee!
                -0.10 * wave,
            ]);

            let rec_step = match regime {
                0 => [
                    0.05 * onset,
                    0.04 * onset,
                    0.38 * onset,
                    -0.24 * onset,
                    -0.30 * onset,
                    -0.34 * onset,
                    0.20 * onset,
                    0.32 * onset,
                ],
                1 => [
                    0.04 * ramp,
                    0.30 * ramp,
                    0.15 * onset,
                    -0.12 * onset,
                    0.10 * onset,
                    -0.22 * ramp,
                    0.40 * ramp, // immediate right-knee unload!
                    -0.18 * ramp,
                ],
                _ => [
                    -0.08 * ramp,
                    0.0,
                    0.32 * ramp,
                    -0.40 * ramp,
                    0.30 * ramp,
                    0.32 * ramp,
                    -0.40 * ramp,
                    0.30 * ramp,
                ],
            };
            act_rec[h * CEREBELLUM_DOF..(h + 1) * CEREBELLUM_DOF].copy_from_slice(&rec_step);
        }

        let fail_risk = match regime {
            0 => [1.0, 0.95, 0.0, -0.60],
            1 => [0.0, 0.30, 1.0, -0.45],
            _ => [1.0, 0.80, 1.0, -0.55],
        };
        out.push(PurkinjeCounterfactualRow {
            pulvinar_8x384,
            kin_32,
            live_z_glial,
            goal_384,
            action_128: act_fail,
            target_risk_4: fail_risk,
            target_z_glial_3: [3.8, 5.1, 6.4],
            target_hub_384: hub_fail_protos[regime],
        });
        out.push(PurkinjeCounterfactualRow {
            pulvinar_8x384,
            kin_32,
            live_z_glial,
            goal_384,
            action_128: act_rec,
            target_risk_4: [0.0, 0.08, 0.0, 0.80],
            target_z_glial_3: [1.5, 1.2, 0.9],
            target_hub_384: hub_safe_protos[regime],
        });
    }
    out
}

fn shuffle_usize(indices: &mut [usize], rng: &mut FoundryRng) {
    for i in (1..indices.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        indices.swap(i, j);
    }
}
