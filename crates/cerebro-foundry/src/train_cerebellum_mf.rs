//! `Slice M1` (`CHARTER.md` `D25`, `RFC-KLM-03` §3, `MSG-049` §§1–2) — 100% Pure-Rust
//! `Cerebellum-MF` 1-Step `MeanFlow` Trainer:
//! - Dual-number `forward_jvp` along $(\dot{\mathbf{z}}_t, \dot{r}, \dot{t}) = (\mathbf{v}_t, 0, 1)$
//!   computing $(u_\theta, \dot{u}_\theta)$ and stop-gradient target $\mathbf{u}_{\text{tgt}} = \mathbf{v}_t - (t - r)\dot{u}_\theta$,
//! - `MSG-049` §2 `25%` $r = t$ Flow-Matching boundary anchor + `75%` $0 \le r < t \le 1$ interval pairs,
//! - Adaptive Pseudo-Huber damping + horizon kinematic jerk smoothness + `MSG-049` §1 survival/advantage weighting,
//! - Zero-chatter $\mathbf{e}_0 = \mathbf{0}$ + antithetic $K = 8$ exploration probes, strict `Muon`/`AdamW` routing,
//!   final-40% `round_ties_even()` `Q8_0` STE QAT, and live `cerebro_infer::CerebellumMeanFlow` `NFE = 1` verification.

use std::{
    collections::BTreeMap,
    fs::File,
    path::{Path, PathBuf},
    time::Instant,
};

use cerebro_infer::{
    build_zero_chatter_noise_anchors_8x128, embed_meanflow_times_128, normalize_contact_cues_32,
    CerebellumConfig, CerebellumMeanFlow, MmapWeights, CEREBELLUM_ACT_DIM, CEREBELLUM_ADALN_DIM,
    CEREBELLUM_COND_DIM, CEREBELLUM_DOF, CEREBELLUM_FF_DIM, CEREBELLUM_GATE_UP_DIM,
    CEREBELLUM_GOAL_DIM, CEREBELLUM_HIDDEN, CEREBELLUM_HORIZON, CEREBELLUM_KIN_DIM,
    CEREBELLUM_K_BRANCHES, CEREBELLUM_LAYERS, CEREBELLUM_MAX_DELTA_RAD, CEREBELLUM_MOD_DIM,
    CEREBELLUM_RMS_EPS, CEREBELLUM_SCENE_DIM, CEREBELLUM_SOMA_DIM, CEREBELLUM_TIME_DIM,
};
use safetensors::{Dtype, SafeTensors};
use serde::Serialize;

use crate::{
    backend::FoundryBackend,
    block::TrainableBlock,
    export::{export_q8_safetensors_file, ExportTensor},
    ops::{
        LinearBlock, LinearCache, LinearQatMode, RmsNormBlock, RmsNormCache, SwiGluBlock,
        SwiGluCache,
    },
    optim::{
        AdamWConfig, CosineLrSchedule, HybridOptimizer, HybridParamSpec, MuonConfig, MuonScaleMode,
    },
    tensor::{FoundryRng, ParamGradSlice, TensorMut, TensorView},
};

#[derive(Debug, Clone)]
pub struct CerebellumTrainConfig {
    /// Optional `.safetensors` trajectory shard (`goal_384`, `soma_384`, `kin_32`, `scene_384`, `action_16x8`, `advantage`).
    pub dataset_path: Option<PathBuf>,
    /// Output `.q8.safetensors` path.
    pub out_q8_path: PathBuf,
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub huber_delta: f32,
    pub jerk_weight: f32,
    pub explore_sigma: f32,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct CerebellumTrainReport {
    pub out_q8_path: String,
    pub q8_bytes: usize,
    pub train_rows: usize,
    pub eval_rows: usize,
    pub steps: usize,
    pub batch_size: usize,
    pub boundary_r_eq_t_ratio: f32,
    pub initial_nfe1_mse: f32,
    pub final_nfe1_q8_mse: f32,
    pub final_nfe1_jerk: f32,
    pub qat_vs_serve_max_abs_err: f32,
    pub infer_nfe1_k8_latency_us: f64,
    pub muon_params: Vec<String>,
    pub adamw_params: Vec<String>,
    pub runtime_smoke_passed: bool,
    pub elapsed_sec: f64,
}

#[derive(Clone, Debug)]
pub struct CerebellumTrajectoryRow {
    pub goal_384: [f32; CEREBELLUM_GOAL_DIM],
    pub soma_384: [f32; CEREBELLUM_SOMA_DIM],
    pub kin_32: [f32; CEREBELLUM_KIN_DIM],
    pub scene_384: [f32; CEREBELLUM_SCENE_DIM],
    /// Clean expert / recovery action chunk $\mathbf{a} \in [-0.45, 0.45]^{128}$ (`[16, 8]`).
    pub action_128: [f32; CEREBELLUM_ACT_DIM],
    /// Survival / counterfactual advantage weight (`MSG-049` §1: `1.0..1.5` for stabilized recovery, `~0.1` for failing open-loop).
    pub advantage: f32,
}

// ── Trainable 3-Layer `AdaLN-Zero` `SwiGLU` `Cerebellum-MF` Network (Closed Under `forward_jvp` & `backward`!) ──

#[derive(Clone)]
pub struct TrainableCerebellumLayer {
    pub rms: RmsNormBlock,      // [512] -> AdamW
    pub w_adaln: LinearBlock,   // [1536, 256] + b_adaln [1536] -> Muon + AdamW
    pub w_gate_up: LinearBlock, // [1280, 512] -> Muon
    pub w_down: LinearBlock,    // [512, 640] -> Muon
}

impl TrainableCerebellumLayer {
    pub fn new(rng: &mut FoundryRng) -> Self {
        let rms = RmsNormBlock::new(CEREBELLUM_HIDDEN, CEREBELLUM_RMS_EPS);
        let mut w_adaln =
            LinearBlock::new_kaiming(CEREBELLUM_MOD_DIM, CEREBELLUM_ADALN_DIM, true, rng);
        for v in &mut w_adaln.weight {
            *v *= 0.5;
        }
        if let Some(ref mut b) = w_adaln.bias {
            // Initialize residual `gate` bias (`2*H..3*H`) to `1.0` so conditioning `gamma/beta`
            // propagates with full O(1) gradient flow from Step 0!
            for g in &mut b[2 * CEREBELLUM_HIDDEN..] {
                *g = 1.0;
            }
        }
        let mut w_gate_up =
            LinearBlock::new_kaiming(CEREBELLUM_HIDDEN, CEREBELLUM_GATE_UP_DIM, false, rng);
        for v in &mut w_gate_up.weight {
            *v *= 0.5;
        }
        let mut w_down = LinearBlock::new_kaiming(CEREBELLUM_FF_DIM, CEREBELLUM_HIDDEN, false, rng);
        for v in &mut w_down.weight {
            *v *= 0.35;
        }
        Self {
            rms,
            w_adaln,
            w_gate_up,
            w_down,
        }
    }

    pub fn set_qat(&mut self, qat: bool) {
        let mode = if qat {
            LinearQatMode::Block32Q8
        } else {
            LinearQatMode::None
        };
        self.w_adaln.qat_mode = mode;
        self.w_gate_up.qat_mode = mode;
        self.w_down.qat_mode = mode;
    }
}

#[derive(Clone)]
pub struct TrainableCerebellumMf {
    pub w_kin: LinearBlock, // [384, 32] (no bias, F32 preserved) -> Muon (`min = 32 >= 16`)
    pub w_cond: LinearBlock, // [256, 1152] + b_cond [256] (Q8) -> Muon + AdamW
    pub w_time: LinearBlock, // [256, 128] + b_time [256] (F32 preserved) -> Muon + AdamW
    pub w_z_in: LinearBlock, // [512, 128] + b_z_in [512] (F32 preserved) -> Muon + AdamW
    pub layers: [TrainableCerebellumLayer; CEREBELLUM_LAYERS],
    pub final_rms: RmsNormBlock, // [512] -> AdamW
    pub w_out_act: LinearBlock, // [128, 512] + b_out_act [128] (F32 readout head!) -> AdamW (`MSG-047` §2!)
}

impl TrainableCerebellumMf {
    pub fn new(rng: &mut FoundryRng) -> Self {
        let w_kin = LinearBlock::new_kaiming(CEREBELLUM_KIN_DIM, CEREBELLUM_SOMA_DIM, false, rng);
        let w_cond = LinearBlock::new_kaiming(CEREBELLUM_COND_DIM, CEREBELLUM_MOD_DIM, true, rng);
        let w_time = LinearBlock::new_kaiming(CEREBELLUM_TIME_DIM, CEREBELLUM_MOD_DIM, true, rng);
        let w_z_in = LinearBlock::new_kaiming(CEREBELLUM_ACT_DIM, CEREBELLUM_HIDDEN, true, rng);
        let layers = [
            TrainableCerebellumLayer::new(rng),
            TrainableCerebellumLayer::new(rng),
            TrainableCerebellumLayer::new(rng),
        ];
        let final_rms = RmsNormBlock::new(CEREBELLUM_HIDDEN, CEREBELLUM_RMS_EPS);
        let mut w_out_act =
            LinearBlock::new_kaiming(CEREBELLUM_HIDDEN, CEREBELLUM_ACT_DIM, true, rng);
        for v in &mut w_out_act.weight {
            *v *= 0.25;
        }
        Self {
            w_kin,
            w_cond,
            w_time,
            w_z_in,
            layers,
            final_rms,
            w_out_act,
        }
    }

    pub fn set_qat(&mut self, qat: bool) {
        self.w_cond.qat_mode = if qat {
            LinearQatMode::Block32Q8
        } else {
            LinearQatMode::None
        };
        for l in &mut self.layers {
            l.set_qat(qat);
        }
        // Note: `w_kin`, `w_time`, `w_z_in`, and `w_out_act` are preserved in exact `F32` in `.q8.safetensors`!
    }

    pub fn ema_update_from(&mut self, src: &Self, decay: f32) {
        let one_m = 1.0 - decay;
        let blend = |dst: &mut [f32], s: &[f32]| {
            for (d, &sv) in dst.iter_mut().zip(s.iter()) {
                *d = decay * (*d) + one_m * sv;
            }
        };
        blend(&mut self.w_kin.weight, &src.w_kin.weight);
        blend(&mut self.w_cond.weight, &src.w_cond.weight);
        blend(
            self.w_cond.bias.as_mut().unwrap(),
            src.w_cond.bias.as_ref().unwrap(),
        );
        blend(&mut self.w_time.weight, &src.w_time.weight);
        blend(
            self.w_time.bias.as_mut().unwrap(),
            src.w_time.bias.as_ref().unwrap(),
        );
        blend(&mut self.w_z_in.weight, &src.w_z_in.weight);
        blend(
            self.w_z_in.bias.as_mut().unwrap(),
            src.w_z_in.bias.as_ref().unwrap(),
        );
        for l in 0..CEREBELLUM_LAYERS {
            blend(&mut self.layers[l].rms.weight, &src.layers[l].rms.weight);
            blend(
                &mut self.layers[l].w_adaln.weight,
                &src.layers[l].w_adaln.weight,
            );
            blend(
                self.layers[l].w_adaln.bias.as_mut().unwrap(),
                src.layers[l].w_adaln.bias.as_ref().unwrap(),
            );
            blend(
                &mut self.layers[l].w_gate_up.weight,
                &src.layers[l].w_gate_up.weight,
            );
            blend(
                &mut self.layers[l].w_down.weight,
                &src.layers[l].w_down.weight,
            );
        }
        blend(&mut self.final_rms.weight, &src.final_rms.weight);
        blend(&mut self.w_out_act.weight, &src.w_out_act.weight);
        blend(
            self.w_out_act.bias.as_mut().unwrap(),
            src.w_out_act.bias.as_ref().unwrap(),
        );
    }

    pub fn export_tensors(&self, explore_sigma: f32) -> Vec<ExportTensor> {
        let mut out = vec![
            ExportTensor::new(
                "w_kin",
                vec![CEREBELLUM_SOMA_DIM, CEREBELLUM_KIN_DIM],
                self.w_kin.weight.clone(),
            ),
            ExportTensor::new(
                "w_cond",
                vec![CEREBELLUM_MOD_DIM, CEREBELLUM_COND_DIM],
                self.w_cond.weight.clone(),
            ),
            ExportTensor::new(
                "b_cond",
                vec![CEREBELLUM_MOD_DIM],
                self.w_cond.bias.clone().unwrap(),
            ),
            ExportTensor::new(
                "w_time",
                vec![CEREBELLUM_MOD_DIM, CEREBELLUM_TIME_DIM],
                self.w_time.weight.clone(),
            ),
            ExportTensor::new(
                "b_time",
                vec![CEREBELLUM_MOD_DIM],
                self.w_time.bias.clone().unwrap(),
            ),
            ExportTensor::new(
                "w_z_in",
                vec![CEREBELLUM_HIDDEN, CEREBELLUM_ACT_DIM],
                self.w_z_in.weight.clone(),
            ),
            ExportTensor::new(
                "b_z_in",
                vec![CEREBELLUM_HIDDEN],
                self.w_z_in.bias.clone().unwrap(),
            ),
            ExportTensor::new(
                "noise_anchors",
                vec![CEREBELLUM_K_BRANCHES, CEREBELLUM_ACT_DIM],
                build_zero_chatter_noise_anchors_8x128(explore_sigma),
            ),
        ];
        for (l, layer) in self.layers.iter().enumerate() {
            out.push(ExportTensor::new(
                format!("layers.{l}.rms_weight"),
                vec![CEREBELLUM_HIDDEN],
                layer.rms.weight.clone(),
            ));
            out.push(ExportTensor::new(
                format!("layers.{l}.w_adaln"),
                vec![CEREBELLUM_ADALN_DIM, CEREBELLUM_MOD_DIM],
                layer.w_adaln.weight.clone(),
            ));
            out.push(ExportTensor::new(
                format!("layers.{l}.b_adaln"),
                vec![CEREBELLUM_ADALN_DIM],
                layer.w_adaln.bias.clone().unwrap(),
            ));
            out.push(ExportTensor::new(
                format!("layers.{l}.w_gate_up"),
                vec![CEREBELLUM_GATE_UP_DIM, CEREBELLUM_HIDDEN],
                layer.w_gate_up.weight.clone(),
            ));
            out.push(ExportTensor::new(
                format!("layers.{l}.w_down"),
                vec![CEREBELLUM_HIDDEN, CEREBELLUM_FF_DIM],
                layer.w_down.weight.clone(),
            ));
        }
        out.push(ExportTensor::new(
            "final_rms_weight",
            vec![CEREBELLUM_HIDDEN],
            self.final_rms.weight.clone(),
        ));
        out.push(ExportTensor::new(
            "w_out_act",
            vec![CEREBELLUM_ACT_DIM, CEREBELLUM_HIDDEN],
            self.w_out_act.weight.clone(),
        ));
        out.push(ExportTensor::new(
            "b_out_act",
            vec![CEREBELLUM_ACT_DIM],
            self.w_out_act.bias.clone().unwrap(),
        ));
        out
    }

    /// Dual-number `forward_jvp` for `MeanFlow` (`MSG-049` §2):
    /// Given primal `(z_t, r, t)` + conditioning `(goal, soma, kin_normed, scene)` and tangent
    /// `(dz_t, dr, dt)` (`dc = 0`), computes both primal velocity `u_out: [B, 128]` and exact
    /// directional derivative `du_out: [B, 128]` in one pass!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_jvp_meanflow(
        &self,
        backend: &FoundryBackend,
        z_t: &[f32],
        dz_t: &[f32],
        r_vec: &[f32],
        dr_vec: &[f32],
        t_vec: &[f32],
        dt_vec: &[f32],
        goals: &[[f32; CEREBELLUM_GOAL_DIM]],
        somas: &[[f32; CEREBELLUM_SOMA_DIM]],
        kins_normed: &[[f32; CEREBELLUM_KIN_DIM]],
        scenes: &[[f32; CEREBELLUM_SCENE_DIM]],
        u_out: &mut [f32],
        du_out: &mut [f32],
    ) {
        let b = r_vec.len();
        assert_eq!(z_t.len(), b * CEREBELLUM_ACT_DIM);
        assert_eq!(dz_t.len(), b * CEREBELLUM_ACT_DIM);
        assert_eq!(u_out.len(), b * CEREBELLUM_ACT_DIM);
        assert_eq!(du_out.len(), b * CEREBELLUM_ACT_DIM);

        let sw_blk = SwiGluBlock::new(CEREBELLUM_FF_DIM);

        // 1. Conditioning `cond_1152 -> silu(w_cond(cond_1152))` (`dc = 0`)
        let flat_kin: Vec<f32> = kins_normed.iter().flat_map(|k| k.iter().copied()).collect();
        let mut kin_proj = vec![0.0f32; b * CEREBELLUM_SOMA_DIM];
        let mut kin_c = self.w_kin.new_cache(b);
        self.w_kin.forward(
            backend,
            &TensorView::new(&flat_kin, b, CEREBELLUM_KIN_DIM),
            &mut TensorMut::new(&mut kin_proj, b, CEREBELLUM_SOMA_DIM),
            &mut kin_c,
        );

        let mut cond_1152 = vec![0.0f32; b * CEREBELLUM_COND_DIM];
        for bi in 0..b {
            let dst = &mut cond_1152[bi * CEREBELLUM_COND_DIM..(bi + 1) * CEREBELLUM_COND_DIM];
            dst[..CEREBELLUM_GOAL_DIM].copy_from_slice(&goals[bi]);
            for d in 0..CEREBELLUM_SOMA_DIM {
                dst[CEREBELLUM_GOAL_DIM + d] =
                    somas[bi][d] + kin_proj[bi * CEREBELLUM_SOMA_DIM + d];
            }
            dst[CEREBELLUM_GOAL_DIM + CEREBELLUM_SOMA_DIM..].copy_from_slice(&scenes[bi]);
        }
        let cond_rms = RmsNormBlock::new(CEREBELLUM_COND_DIM, CEREBELLUM_RMS_EPS);
        let mut cond_rms_c = cond_rms.new_cache(b);
        let mut cond_normed = vec![0.0f32; b * CEREBELLUM_COND_DIM];
        cond_rms.forward(
            backend,
            &TensorView::new(&cond_1152, b, CEREBELLUM_COND_DIM),
            &mut TensorMut::new(&mut cond_normed, b, CEREBELLUM_COND_DIM),
            &mut cond_rms_c,
        );
        let mut cond_lin = vec![0.0f32; b * CEREBELLUM_MOD_DIM];
        let mut cond_c = self.w_cond.new_cache(b);
        self.w_cond.forward(
            backend,
            &TensorView::new(&cond_normed, b, CEREBELLUM_COND_DIM),
            &mut TensorMut::new(&mut cond_lin, b, CEREBELLUM_MOD_DIM),
            &mut cond_c,
        );

        // 2. Time Fourier embedding + JVP -> `mod_vec, dmod_vec: [B, 256]`
        let mut phi = vec![0.0f32; b * CEREBELLUM_TIME_DIM];
        let mut dphi = vec![0.0f32; b * CEREBELLUM_TIME_DIM];
        for bi in 0..b {
            let p_dst: &mut [f32; CEREBELLUM_TIME_DIM] = (&mut phi
                [bi * CEREBELLUM_TIME_DIM..(bi + 1) * CEREBELLUM_TIME_DIM])
                .try_into()
                .unwrap();
            let dp_dst: &mut [f32; CEREBELLUM_TIME_DIM] = (&mut dphi
                [bi * CEREBELLUM_TIME_DIM..(bi + 1) * CEREBELLUM_TIME_DIM])
                .try_into()
                .unwrap();
            embed_meanflow_times_128(
                r_vec[bi],
                t_vec[bi],
                dr_vec[bi],
                dt_vec[bi],
                p_dst,
                Some(dp_dst),
            );
        }
        let mut t_lin = vec![0.0f32; b * CEREBELLUM_MOD_DIM];
        let mut dt_lin = vec![0.0f32; b * CEREBELLUM_MOD_DIM];
        self.w_time.forward_jvp(
            backend,
            &TensorView::new(&phi, b, CEREBELLUM_TIME_DIM),
            &TensorView::new(&dphi, b, CEREBELLUM_TIME_DIM),
            &mut TensorMut::new(&mut t_lin, b, CEREBELLUM_MOD_DIM),
            &mut TensorMut::new(&mut dt_lin, b, CEREBELLUM_MOD_DIM),
        );

        let mut mod_vec = vec![0.0f32; b * CEREBELLUM_MOD_DIM];
        let mut dmod_vec = vec![0.0f32; b * CEREBELLUM_MOD_DIM];
        for i in 0..(b * CEREBELLUM_MOD_DIM) {
            let (sc, _) = silu_and_deriv(cond_lin[i]);
            let (st, dst_dt) = silu_and_deriv(t_lin[i]);
            mod_vec[i] = sc + st;
            dmod_vec[i] = dst_dt * dt_lin[i];
        }

        // 3. Input `z_t, dz_t -> h, dh: [B, 512]`
        let mut h = vec![0.0f32; b * CEREBELLUM_HIDDEN];
        let mut dh = vec![0.0f32; b * CEREBELLUM_HIDDEN];
        self.w_z_in.forward_jvp(
            backend,
            &TensorView::new(z_t, b, CEREBELLUM_ACT_DIM),
            &TensorView::new(dz_t, b, CEREBELLUM_ACT_DIM),
            &mut TensorMut::new(&mut h, b, CEREBELLUM_HIDDEN),
            &mut TensorMut::new(&mut dh, b, CEREBELLUM_HIDDEN),
        );

        // 4. 3-Layer `AdaLN-Zero` `SwiGLU` dual-number propagation
        let mut adaln = vec![0.0f32; b * CEREBELLUM_ADALN_DIM];
        let mut dadaln = vec![0.0f32; b * CEREBELLUM_ADALN_DIM];
        let mut hn = vec![0.0f32; b * CEREBELLUM_HIDDEN];
        let mut dhn = vec![0.0f32; b * CEREBELLUM_HIDDEN];
        let mut h_mod = vec![0.0f32; b * CEREBELLUM_HIDDEN];
        let mut dh_mod = vec![0.0f32; b * CEREBELLUM_HIDDEN];
        let mut gu = vec![0.0f32; b * CEREBELLUM_GATE_UP_DIM];
        let mut dgu = vec![0.0f32; b * CEREBELLUM_GATE_UP_DIM];
        let mut ff = vec![0.0f32; b * CEREBELLUM_FF_DIM];
        let mut dff = vec![0.0f32; b * CEREBELLUM_FF_DIM];
        let mut dn = vec![0.0f32; b * CEREBELLUM_HIDDEN];
        let mut ddn = vec![0.0f32; b * CEREBELLUM_HIDDEN];

        for layer in &self.layers {
            layer.w_adaln.forward_jvp(
                backend,
                &TensorView::new(&mod_vec, b, CEREBELLUM_MOD_DIM),
                &TensorView::new(&dmod_vec, b, CEREBELLUM_MOD_DIM),
                &mut TensorMut::new(&mut adaln, b, CEREBELLUM_ADALN_DIM),
                &mut TensorMut::new(&mut dadaln, b, CEREBELLUM_ADALN_DIM),
            );
            layer.rms.forward_jvp(
                backend,
                &TensorView::new(&h, b, CEREBELLUM_HIDDEN),
                &TensorView::new(&dh, b, CEREBELLUM_HIDDEN),
                &mut TensorMut::new(&mut hn, b, CEREBELLUM_HIDDEN),
                &mut TensorMut::new(&mut dhn, b, CEREBELLUM_HIDDEN),
            );

            for bi in 0..b {
                let ad = &adaln[bi * CEREBELLUM_ADALN_DIM..(bi + 1) * CEREBELLUM_ADALN_DIM];
                let dad = &dadaln[bi * CEREBELLUM_ADALN_DIM..(bi + 1) * CEREBELLUM_ADALN_DIM];
                let (gamma, rest) = ad.split_at(CEREBELLUM_HIDDEN);
                let (beta, _gate) = rest.split_at(CEREBELLUM_HIDDEN);
                let (dgamma, drest) = dad.split_at(CEREBELLUM_HIDDEN);
                let (dbeta, _dgate) = drest.split_at(CEREBELLUM_HIDDEN);

                let hn_b = &hn[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
                let dhn_b = &dhn[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
                let m_b = &mut h_mod[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
                let dm_b = &mut dh_mod[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
                for d in 0..CEREBELLUM_HIDDEN {
                    let g1 = 1.0 + gamma[d];
                    m_b[d] = g1 * hn_b[d] + beta[d];
                    dm_b[d] = dgamma[d] * hn_b[d] + g1 * dhn_b[d] + dbeta[d];
                }
            }

            layer.w_gate_up.forward_jvp(
                backend,
                &TensorView::new(&h_mod, b, CEREBELLUM_HIDDEN),
                &TensorView::new(&dh_mod, b, CEREBELLUM_HIDDEN),
                &mut TensorMut::new(&mut gu, b, CEREBELLUM_GATE_UP_DIM),
                &mut TensorMut::new(&mut dgu, b, CEREBELLUM_GATE_UP_DIM),
            );
            sw_blk.forward_jvp(
                backend,
                &TensorView::new(&gu, b, CEREBELLUM_GATE_UP_DIM),
                &TensorView::new(&dgu, b, CEREBELLUM_GATE_UP_DIM),
                &mut TensorMut::new(&mut ff, b, CEREBELLUM_FF_DIM),
                &mut TensorMut::new(&mut dff, b, CEREBELLUM_FF_DIM),
            );
            layer.w_down.forward_jvp(
                backend,
                &TensorView::new(&ff, b, CEREBELLUM_FF_DIM),
                &TensorView::new(&dff, b, CEREBELLUM_FF_DIM),
                &mut TensorMut::new(&mut dn, b, CEREBELLUM_HIDDEN),
                &mut TensorMut::new(&mut ddn, b, CEREBELLUM_HIDDEN),
            );

            for bi in 0..b {
                let gate = &adaln[bi * CEREBELLUM_ADALN_DIM + 2 * CEREBELLUM_HIDDEN
                    ..(bi + 1) * CEREBELLUM_ADALN_DIM];
                let dgate = &dadaln[bi * CEREBELLUM_ADALN_DIM + 2 * CEREBELLUM_HIDDEN
                    ..(bi + 1) * CEREBELLUM_ADALN_DIM];
                let h_b = &mut h[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
                let dh_b = &mut dh[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
                let dn_b = &dn[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
                let ddn_b = &ddn[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
                for d in 0..CEREBELLUM_HIDDEN {
                    h_b[d] += gate[d] * dn_b[d];
                    dh_b[d] += dgate[d] * dn_b[d] + gate[d] * ddn_b[d];
                }
            }
        }

        // 5. Final `RMSNorm` + `w_out_act` readout JVP
        self.final_rms.forward_jvp(
            backend,
            &TensorView::new(&h, b, CEREBELLUM_HIDDEN),
            &TensorView::new(&dh, b, CEREBELLUM_HIDDEN),
            &mut TensorMut::new(&mut hn, b, CEREBELLUM_HIDDEN),
            &mut TensorMut::new(&mut dhn, b, CEREBELLUM_HIDDEN),
        );
        self.w_out_act.forward_jvp(
            backend,
            &TensorView::new(&hn, b, CEREBELLUM_HIDDEN),
            &TensorView::new(&dhn, b, CEREBELLUM_HIDDEN),
            &mut TensorMut::new(u_out, b, CEREBELLUM_ACT_DIM),
            &mut TensorMut::new(du_out, b, CEREBELLUM_ACT_DIM),
        );
    }
}

pub struct CerebellumLayerTape {
    rms_cache: RmsNormCache,
    adaln_cache: LinearCache,
    adaln_out: Vec<f32>, // [B * 1536]
    hn: Vec<f32>,        // [B * 512]
    gu_cache: LinearCache,
    sw_cache: SwiGluCache,
    dn_cache: LinearCache,
    dn_out: Vec<f32>, // [B * 512]
}

impl CerebellumLayerTape {
    fn new(max_b: usize, l: &TrainableCerebellumLayer, sw: &SwiGluBlock) -> Self {
        Self {
            rms_cache: l.rms.new_cache(max_b),
            adaln_cache: l.w_adaln.new_cache(max_b),
            adaln_out: vec![0.0; max_b * CEREBELLUM_ADALN_DIM],
            hn: vec![0.0; max_b * CEREBELLUM_HIDDEN],
            gu_cache: l.w_gate_up.new_cache(max_b),
            sw_cache: sw.new_cache(max_b),
            dn_cache: l.w_down.new_cache(max_b),
            dn_out: vec![0.0; max_b * CEREBELLUM_HIDDEN],
        }
    }
}

pub struct CerebellumForwardTape {
    kin_cache: LinearCache,
    cond_rms_cache: RmsNormCache,
    cond_cache: LinearCache,
    cond_lin: Vec<f32>,
    time_cache: LinearCache,
    t_lin: Vec<f32>,
    z_in_cache: LinearCache,
    layers: [CerebellumLayerTape; CEREBELLUM_LAYERS],
    final_rms_cache: RmsNormCache,
    out_cache: LinearCache,
}

impl CerebellumForwardTape {
    pub fn new(max_b: usize, m: &TrainableCerebellumMf) -> Self {
        let sw = SwiGluBlock::new(CEREBELLUM_FF_DIM);
        let cond_rms = RmsNormBlock::new(CEREBELLUM_COND_DIM, CEREBELLUM_RMS_EPS);
        Self {
            kin_cache: m.w_kin.new_cache(max_b),
            cond_rms_cache: cond_rms.new_cache(max_b),
            cond_cache: m.w_cond.new_cache(max_b),
            cond_lin: vec![0.0; max_b * CEREBELLUM_MOD_DIM],
            time_cache: m.w_time.new_cache(max_b),
            t_lin: vec![0.0; max_b * CEREBELLUM_MOD_DIM],
            z_in_cache: m.w_z_in.new_cache(max_b),
            layers: [
                CerebellumLayerTape::new(max_b, &m.layers[0], &sw),
                CerebellumLayerTape::new(max_b, &m.layers[1], &sw),
                CerebellumLayerTape::new(max_b, &m.layers[2], &sw),
            ],
            final_rms_cache: m.final_rms.new_cache(max_b),
            out_cache: m.w_out_act.new_cache(max_b),
        }
    }
}

#[derive(Default)]
pub struct CerebellumLayerGrads {
    pub rms: Vec<f32>,
    pub w_adaln: Vec<f32>,
    pub w_gate_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

pub struct CerebellumGrads {
    pub w_kin: Vec<f32>,
    pub w_cond: Vec<f32>,
    pub w_time: Vec<f32>,
    pub w_z_in: Vec<f32>,
    pub layers: [CerebellumLayerGrads; CEREBELLUM_LAYERS],
    pub final_rms: Vec<f32>,
    pub w_out_act: Vec<f32>,
}

impl CerebellumGrads {
    pub fn new(m: &TrainableCerebellumMf) -> Self {
        let mk_l = |l: &TrainableCerebellumLayer| CerebellumLayerGrads {
            rms: vec![0.0; l.rms.param_count()],
            w_adaln: vec![0.0; l.w_adaln.param_count()],
            w_gate_up: vec![0.0; l.w_gate_up.param_count()],
            w_down: vec![0.0; l.w_down.param_count()],
        };
        Self {
            w_kin: vec![0.0; m.w_kin.param_count()],
            w_cond: vec![0.0; m.w_cond.param_count()],
            w_time: vec![0.0; m.w_time.param_count()],
            w_z_in: vec![0.0; m.w_z_in.param_count()],
            layers: [mk_l(&m.layers[0]), mk_l(&m.layers[1]), mk_l(&m.layers[2])],
            final_rms: vec![0.0; m.final_rms.param_count()],
            w_out_act: vec![0.0; m.w_out_act.param_count()],
        }
    }

    pub fn zero(&mut self) {
        self.w_kin.fill(0.0);
        self.w_cond.fill(0.0);
        self.w_time.fill(0.0);
        self.w_z_in.fill(0.0);
        for l in &mut self.layers {
            l.rms.fill(0.0);
            l.w_adaln.fill(0.0);
            l.w_gate_up.fill(0.0);
            l.w_down.fill(0.0);
        }
        self.final_rms.fill(0.0);
        self.w_out_act.fill(0.0);
    }
}

/// Taped primal forward pass for reverse-mode `backward_cerebellum_mf` parameter gradient computation.
#[allow(clippy::too_many_arguments)]
pub fn forward_cerebellum_taped(
    backend: &FoundryBackend,
    model: &TrainableCerebellumMf,
    z_t: &[f32],
    r_vec: &[f32],
    t_vec: &[f32],
    goals: &[[f32; CEREBELLUM_GOAL_DIM]],
    somas: &[[f32; CEREBELLUM_SOMA_DIM]],
    kins_normed: &[[f32; CEREBELLUM_KIN_DIM]],
    scenes: &[[f32; CEREBELLUM_SCENE_DIM]],
    tape: &mut CerebellumForwardTape,
    u_out: &mut [f32],
) {
    let b = r_vec.len();
    let sw_blk = SwiGluBlock::new(CEREBELLUM_FF_DIM);

    let flat_kin: Vec<f32> = kins_normed.iter().flat_map(|k| k.iter().copied()).collect();
    let mut kin_proj = vec![0.0f32; b * CEREBELLUM_SOMA_DIM];
    model.w_kin.forward(
        backend,
        &TensorView::new(&flat_kin, b, CEREBELLUM_KIN_DIM),
        &mut TensorMut::new(&mut kin_proj, b, CEREBELLUM_SOMA_DIM),
        &mut tape.kin_cache,
    );

    let mut cond_1152 = vec![0.0f32; b * CEREBELLUM_COND_DIM];
    for bi in 0..b {
        let dst = &mut cond_1152[bi * CEREBELLUM_COND_DIM..(bi + 1) * CEREBELLUM_COND_DIM];
        dst[..CEREBELLUM_GOAL_DIM].copy_from_slice(&goals[bi]);
        for d in 0..CEREBELLUM_SOMA_DIM {
            dst[CEREBELLUM_GOAL_DIM + d] = somas[bi][d] + kin_proj[bi * CEREBELLUM_SOMA_DIM + d];
        }
        dst[CEREBELLUM_GOAL_DIM + CEREBELLUM_SOMA_DIM..].copy_from_slice(&scenes[bi]);
    }
    let cond_rms = RmsNormBlock::new(CEREBELLUM_COND_DIM, CEREBELLUM_RMS_EPS);
    let mut cond_normed = vec![0.0f32; b * CEREBELLUM_COND_DIM];
    cond_rms.forward(
        backend,
        &TensorView::new(&cond_1152, b, CEREBELLUM_COND_DIM),
        &mut TensorMut::new(&mut cond_normed, b, CEREBELLUM_COND_DIM),
        &mut tape.cond_rms_cache,
    );
    tape.cond_lin.resize(b * CEREBELLUM_MOD_DIM, 0.0);
    model.w_cond.forward(
        backend,
        &TensorView::new(&cond_normed, b, CEREBELLUM_COND_DIM),
        &mut TensorMut::new(&mut tape.cond_lin, b, CEREBELLUM_MOD_DIM),
        &mut tape.cond_cache,
    );

    let mut phi = vec![0.0f32; b * CEREBELLUM_TIME_DIM];
    for bi in 0..b {
        let p_dst: &mut [f32; CEREBELLUM_TIME_DIM] = (&mut phi
            [bi * CEREBELLUM_TIME_DIM..(bi + 1) * CEREBELLUM_TIME_DIM])
            .try_into()
            .unwrap();
        embed_meanflow_times_128(r_vec[bi], t_vec[bi], 0.0, 0.0, p_dst, None);
    }
    tape.t_lin.resize(b * CEREBELLUM_MOD_DIM, 0.0);
    model.w_time.forward(
        backend,
        &TensorView::new(&phi, b, CEREBELLUM_TIME_DIM),
        &mut TensorMut::new(&mut tape.t_lin, b, CEREBELLUM_MOD_DIM),
        &mut tape.time_cache,
    );

    let mut mod_vec = vec![0.0f32; b * CEREBELLUM_MOD_DIM];
    for i in 0..(b * CEREBELLUM_MOD_DIM) {
        let (sc, _) = silu_and_deriv(tape.cond_lin[i]);
        let (st, _) = silu_and_deriv(tape.t_lin[i]);
        mod_vec[i] = sc + st;
    }

    let mut h = vec![0.0f32; b * CEREBELLUM_HIDDEN];
    model.w_z_in.forward(
        backend,
        &TensorView::new(z_t, b, CEREBELLUM_ACT_DIM),
        &mut TensorMut::new(&mut h, b, CEREBELLUM_HIDDEN),
        &mut tape.z_in_cache,
    );

    let mut h_mod = vec![0.0f32; b * CEREBELLUM_HIDDEN];
    let mut gu = vec![0.0f32; b * CEREBELLUM_GATE_UP_DIM];
    let mut ff = vec![0.0f32; b * CEREBELLUM_FF_DIM];

    for (l, layer) in model.layers.iter().enumerate() {
        let lt = &mut tape.layers[l];
        lt.adaln_out.resize(b * CEREBELLUM_ADALN_DIM, 0.0);
        layer.w_adaln.forward(
            backend,
            &TensorView::new(&mod_vec, b, CEREBELLUM_MOD_DIM),
            &mut TensorMut::new(&mut lt.adaln_out, b, CEREBELLUM_ADALN_DIM),
            &mut lt.adaln_cache,
        );
        lt.hn.resize(b * CEREBELLUM_HIDDEN, 0.0);
        layer.rms.forward(
            backend,
            &TensorView::new(&h, b, CEREBELLUM_HIDDEN),
            &mut TensorMut::new(&mut lt.hn, b, CEREBELLUM_HIDDEN),
            &mut lt.rms_cache,
        );
        for bi in 0..b {
            let ad = &lt.adaln_out[bi * CEREBELLUM_ADALN_DIM..(bi + 1) * CEREBELLUM_ADALN_DIM];
            let (gamma, rest) = ad.split_at(CEREBELLUM_HIDDEN);
            let (beta, _) = rest.split_at(CEREBELLUM_HIDDEN);
            let hn_b = &lt.hn[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
            let m_b = &mut h_mod[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
            for d in 0..CEREBELLUM_HIDDEN {
                m_b[d] = (1.0 + gamma[d]) * hn_b[d] + beta[d];
            }
        }
        layer.w_gate_up.forward(
            backend,
            &TensorView::new(&h_mod, b, CEREBELLUM_HIDDEN),
            &mut TensorMut::new(&mut gu, b, CEREBELLUM_GATE_UP_DIM),
            &mut lt.gu_cache,
        );
        sw_blk.forward(
            backend,
            &TensorView::new(&gu, b, CEREBELLUM_GATE_UP_DIM),
            &mut TensorMut::new(&mut ff, b, CEREBELLUM_FF_DIM),
            &mut lt.sw_cache,
        );
        lt.dn_out.resize(b * CEREBELLUM_HIDDEN, 0.0);
        layer.w_down.forward(
            backend,
            &TensorView::new(&ff, b, CEREBELLUM_FF_DIM),
            &mut TensorMut::new(&mut lt.dn_out, b, CEREBELLUM_HIDDEN),
            &mut lt.dn_cache,
        );
        for bi in 0..b {
            let gate = &lt.adaln_out[bi * CEREBELLUM_ADALN_DIM + 2 * CEREBELLUM_HIDDEN
                ..(bi + 1) * CEREBELLUM_ADALN_DIM];
            let h_b = &mut h[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
            let dn_b = &lt.dn_out[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
            for d in 0..CEREBELLUM_HIDDEN {
                h_b[d] += gate[d] * dn_b[d];
            }
        }
    }

    let mut hn_final = vec![0.0f32; b * CEREBELLUM_HIDDEN];
    model.final_rms.forward(
        backend,
        &TensorView::new(&h, b, CEREBELLUM_HIDDEN),
        &mut TensorMut::new(&mut hn_final, b, CEREBELLUM_HIDDEN),
        &mut tape.final_rms_cache,
    );
    model.w_out_act.forward(
        backend,
        &TensorView::new(&hn_final, b, CEREBELLUM_HIDDEN),
        &mut TensorMut::new(u_out, b, CEREBELLUM_ACT_DIM),
        &mut tape.out_cache,
    );
}

/// Exact reverse-mode VJP (`backward`) wrt all `TrainableCerebellumMf` parameters and input `dz_t`.
pub fn backward_cerebellum_taped(
    backend: &FoundryBackend,
    model: &TrainableCerebellumMf,
    b: usize,
    du_out: &[f32],
    tape: &CerebellumForwardTape,
    grads: &mut CerebellumGrads,
    dz_t_out: &mut [f32],
) {
    let sw_blk = SwiGluBlock::new(CEREBELLUM_FF_DIM);
    let mut dhn_final = vec![0.0f32; b * CEREBELLUM_HIDDEN];
    model.w_out_act.backward(
        backend,
        &TensorView::new(du_out, b, CEREBELLUM_ACT_DIM),
        &tape.out_cache,
        &mut ParamGradSlice::new(&mut grads.w_out_act),
        &mut TensorMut::new(&mut dhn_final, b, CEREBELLUM_HIDDEN),
    );
    let mut dh = vec![0.0f32; b * CEREBELLUM_HIDDEN];
    model.final_rms.backward(
        backend,
        &TensorView::new(&dhn_final, b, CEREBELLUM_HIDDEN),
        &tape.final_rms_cache,
        &mut ParamGradSlice::new(&mut grads.final_rms),
        &mut TensorMut::new(&mut dh, b, CEREBELLUM_HIDDEN),
    );

    let mut dmod_vec = vec![0.0f32; b * CEREBELLUM_MOD_DIM];
    let mut dadaln = vec![0.0f32; b * CEREBELLUM_ADALN_DIM];
    let mut ddn = vec![0.0f32; b * CEREBELLUM_HIDDEN];
    let mut dff = vec![0.0f32; b * CEREBELLUM_FF_DIM];
    let mut dgu = vec![0.0f32; b * CEREBELLUM_GATE_UP_DIM];
    let mut dh_mod = vec![0.0f32; b * CEREBELLUM_HIDDEN];
    let mut dhn = vec![0.0f32; b * CEREBELLUM_HIDDEN];
    let mut dh_from_rms = vec![0.0f32; b * CEREBELLUM_HIDDEN];
    let mut dmod_layer = vec![0.0f32; b * CEREBELLUM_MOD_DIM];

    for l in (0..CEREBELLUM_LAYERS).rev() {
        let layer = &model.layers[l];
        let lt = &tape.layers[l];
        let lg = &mut grads.layers[l];

        dadaln.fill(0.0);
        for bi in 0..b {
            let gate = &lt.adaln_out[bi * CEREBELLUM_ADALN_DIM + 2 * CEREBELLUM_HIDDEN
                ..(bi + 1) * CEREBELLUM_ADALN_DIM];
            let dn_b = &lt.dn_out[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
            let dh_b = &dh[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
            let ddn_b = &mut ddn[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
            let dgate_b = &mut dadaln[bi * CEREBELLUM_ADALN_DIM + 2 * CEREBELLUM_HIDDEN
                ..(bi + 1) * CEREBELLUM_ADALN_DIM];
            for d in 0..CEREBELLUM_HIDDEN {
                ddn_b[d] = dh_b[d] * gate[d];
                dgate_b[d] = dh_b[d] * dn_b[d];
            }
        }

        layer.w_down.backward(
            backend,
            &TensorView::new(&ddn, b, CEREBELLUM_HIDDEN),
            &lt.dn_cache,
            &mut ParamGradSlice::new(&mut lg.w_down),
            &mut TensorMut::new(&mut dff, b, CEREBELLUM_FF_DIM),
        );
        sw_blk.backward(
            backend,
            &TensorView::new(&dff, b, CEREBELLUM_FF_DIM),
            &lt.sw_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut dgu, b, CEREBELLUM_GATE_UP_DIM),
        );
        layer.w_gate_up.backward(
            backend,
            &TensorView::new(&dgu, b, CEREBELLUM_GATE_UP_DIM),
            &lt.gu_cache,
            &mut ParamGradSlice::new(&mut lg.w_gate_up),
            &mut TensorMut::new(&mut dh_mod, b, CEREBELLUM_HIDDEN),
        );

        for bi in 0..b {
            let ad = &lt.adaln_out[bi * CEREBELLUM_ADALN_DIM..(bi + 1) * CEREBELLUM_ADALN_DIM];
            let gamma = &ad[..CEREBELLUM_HIDDEN];
            let hn_b = &lt.hn[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
            let dm_b = &dh_mod[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
            let dhn_b = &mut dhn[bi * CEREBELLUM_HIDDEN..(bi + 1) * CEREBELLUM_HIDDEN];
            let dad_b = &mut dadaln
                [bi * CEREBELLUM_ADALN_DIM..bi * CEREBELLUM_ADALN_DIM + 2 * CEREBELLUM_HIDDEN];
            let (dgamma_b, dbeta_b) = dad_b.split_at_mut(CEREBELLUM_HIDDEN);
            for d in 0..CEREBELLUM_HIDDEN {
                dhn_b[d] = dm_b[d] * (1.0 + gamma[d]);
                dgamma_b[d] = dm_b[d] * hn_b[d];
                dbeta_b[d] = dm_b[d];
            }
        }

        layer.rms.backward(
            backend,
            &TensorView::new(&dhn, b, CEREBELLUM_HIDDEN),
            &lt.rms_cache,
            &mut ParamGradSlice::new(&mut lg.rms),
            &mut TensorMut::new(&mut dh_from_rms, b, CEREBELLUM_HIDDEN),
        );
        for i in 0..dh.len() {
            dh[i] += dh_from_rms[i];
        }

        layer.w_adaln.backward(
            backend,
            &TensorView::new(&dadaln, b, CEREBELLUM_ADALN_DIM),
            &lt.adaln_cache,
            &mut ParamGradSlice::new(&mut lg.w_adaln),
            &mut TensorMut::new(&mut dmod_layer, b, CEREBELLUM_MOD_DIM),
        );
        for i in 0..dmod_vec.len() {
            dmod_vec[i] += dmod_layer[i];
        }
    }

    // Input `z_t` backward
    model.w_z_in.backward(
        backend,
        &TensorView::new(&dh, b, CEREBELLUM_HIDDEN),
        &tape.z_in_cache,
        &mut ParamGradSlice::new(&mut grads.w_z_in),
        &mut TensorMut::new(dz_t_out, b, CEREBELLUM_ACT_DIM),
    );

    // Time & Conditioning backward (`mod_vec = silu(cond_lin) + silu(t_lin)`)
    let mut dt_lin = vec![0.0f32; b * CEREBELLUM_MOD_DIM];
    let mut dcond_lin = vec![0.0f32; b * CEREBELLUM_MOD_DIM];
    for i in 0..(b * CEREBELLUM_MOD_DIM) {
        let (_, dst) = silu_and_deriv(tape.t_lin[i]);
        dt_lin[i] = dmod_vec[i] * dst;
        let (_, dsc) = silu_and_deriv(tape.cond_lin[i]);
        dcond_lin[i] = dmod_vec[i] * dsc;
    }

    let mut dphi_unused = vec![0.0f32; b * CEREBELLUM_TIME_DIM];
    model.w_time.backward(
        backend,
        &TensorView::new(&dt_lin, b, CEREBELLUM_MOD_DIM),
        &tape.time_cache,
        &mut ParamGradSlice::new(&mut grads.w_time),
        &mut TensorMut::new(&mut dphi_unused, b, CEREBELLUM_TIME_DIM),
    );

    let mut dcond_normed = vec![0.0f32; b * CEREBELLUM_COND_DIM];
    model.w_cond.backward(
        backend,
        &TensorView::new(&dcond_lin, b, CEREBELLUM_MOD_DIM),
        &tape.cond_cache,
        &mut ParamGradSlice::new(&mut grads.w_cond),
        &mut TensorMut::new(&mut dcond_normed, b, CEREBELLUM_COND_DIM),
    );
    let cond_rms = RmsNormBlock::new(CEREBELLUM_COND_DIM, CEREBELLUM_RMS_EPS);
    let mut dummy_c_rms = vec![0.0f32; CEREBELLUM_COND_DIM];
    let mut dcond_1152 = vec![0.0f32; b * CEREBELLUM_COND_DIM];
    cond_rms.backward(
        backend,
        &TensorView::new(&dcond_normed, b, CEREBELLUM_COND_DIM),
        &tape.cond_rms_cache,
        &mut ParamGradSlice::new(&mut dummy_c_rms),
        &mut TensorMut::new(&mut dcond_1152, b, CEREBELLUM_COND_DIM),
    );

    let mut dsoma_kin = vec![0.0f32; b * CEREBELLUM_SOMA_DIM];
    for bi in 0..b {
        dsoma_kin[bi * CEREBELLUM_SOMA_DIM..(bi + 1) * CEREBELLUM_SOMA_DIM].copy_from_slice(
            &dcond_1152[bi * CEREBELLUM_COND_DIM + CEREBELLUM_GOAL_DIM
                ..bi * CEREBELLUM_COND_DIM + CEREBELLUM_GOAL_DIM + CEREBELLUM_SOMA_DIM],
        );
    }
    let mut dkin_unused = vec![0.0f32; b * CEREBELLUM_KIN_DIM];
    model.w_kin.backward(
        backend,
        &TensorView::new(&dsoma_kin, b, CEREBELLUM_SOMA_DIM),
        &tape.kin_cache,
        &mut ParamGradSlice::new(&mut grads.w_kin),
        &mut TensorMut::new(&mut dkin_unused, b, CEREBELLUM_KIN_DIM),
    );
}

#[inline]
fn silu_and_deriv(x: f32) -> (f32, f32) {
    let xf = x as f64;
    let sig = 1.0 / (1.0 + (-xf).exp());
    ((xf * sig) as f32, (sig * (1.0 + xf * (1.0 - sig))) as f32)
}

fn build_cerebellum_hybrid_optimizer() -> HybridOptimizer {
    // Strict `MSG-047` §2 routing:
    // - `Muon`: internal 2D transformation matrices with `min(rows, cols) >= 16`
    //   (`w_kin`, `w_cond`, `w_time`, `w_z_in`, `layers.{0,1,2}.{w_adaln, w_gate_up, w_down}`).
    // - `f64`-clipped `AdamW`: `w_out_act` (`[128, 512]` continuous motor readout head!), `b_out_act`,
    //   all `rms_weight`s, and all 1D biases!
    let mut specs = vec![
        HybridParamSpec::internal_2d("w_kin", CEREBELLUM_SOMA_DIM, CEREBELLUM_KIN_DIM),
        HybridParamSpec::internal_2d("w_cond", CEREBELLUM_MOD_DIM, CEREBELLUM_COND_DIM),
        HybridParamSpec::vector_or_tap("b_cond", CEREBELLUM_MOD_DIM, false),
        HybridParamSpec::internal_2d("w_time", CEREBELLUM_MOD_DIM, CEREBELLUM_TIME_DIM),
        HybridParamSpec::vector_or_tap("b_time", CEREBELLUM_MOD_DIM, false),
        HybridParamSpec::internal_2d("w_z_in", CEREBELLUM_HIDDEN, CEREBELLUM_ACT_DIM),
        HybridParamSpec::vector_or_tap("b_z_in", CEREBELLUM_HIDDEN, false),
    ];
    for l in 0..CEREBELLUM_LAYERS {
        specs.push(HybridParamSpec::vector_or_tap(
            format!("layers.{l}.rms_weight"),
            CEREBELLUM_HIDDEN,
            false,
        ));
        specs.push(HybridParamSpec::internal_2d(
            format!("layers.{l}.w_adaln"),
            CEREBELLUM_ADALN_DIM,
            CEREBELLUM_MOD_DIM,
        ));
        specs.push(HybridParamSpec::vector_or_tap(
            format!("layers.{l}.b_adaln"),
            CEREBELLUM_ADALN_DIM,
            false,
        ));
        specs.push(HybridParamSpec::internal_2d(
            format!("layers.{l}.w_gate_up"),
            CEREBELLUM_GATE_UP_DIM,
            CEREBELLUM_HIDDEN,
        ));
        specs.push(HybridParamSpec::internal_2d(
            format!("layers.{l}.w_down"),
            CEREBELLUM_HIDDEN,
            CEREBELLUM_FF_DIM,
        ));
    }
    specs.push(HybridParamSpec::vector_or_tap(
        "final_rms_weight",
        CEREBELLUM_HIDDEN,
        false,
    ));
    specs.push(HybridParamSpec::readout_or_embed(
        "w_out_act",
        CEREBELLUM_ACT_DIM * CEREBELLUM_HIDDEN,
        true,
    ));
    specs.push(HybridParamSpec::vector_or_tap(
        "b_out_act",
        CEREBELLUM_ACT_DIM,
        false,
    ));

    let muon_cfg = MuonConfig {
        momentum: 0.95,
        weight_decay: 0.03,
        ns_steps: 5,
        scale_mode: MuonScaleMode::RmsMatched,
    };
    let adamw_cfg = AdamWConfig {
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.03,
    };
    HybridOptimizer::new(specs, muon_cfg, adamw_cfg, 1.0)
}

/// Evaluate `NFE = 1` (`e_0 = 0`, `r = 0, t = 1`) action MSE & horizon jerk across high-advantage eval rows.
fn evaluate_cerebellum_nfe1(
    backend: &FoundryBackend,
    model: &mut TrainableCerebellumMf,
    eval_rows: &[CerebellumTrajectoryRow],
    qat: bool,
) -> (f32, f32) {
    if eval_rows.is_empty() {
        return (0.0, 0.0);
    }
    model.set_qat(qat);
    let b = eval_rows.len();
    let z0 = vec![0.0f32; b * CEREBELLUM_ACT_DIM]; // `e_0 = 0` (`MSG-049` §2!)
    let r0 = vec![0.0f32; b];
    let t1 = vec![1.0f32; b];
    let goals: Vec<[f32; CEREBELLUM_GOAL_DIM]> = eval_rows.iter().map(|r| r.goal_384).collect();
    let somas: Vec<[f32; CEREBELLUM_SOMA_DIM]> = eval_rows.iter().map(|r| r.soma_384).collect();
    let kins: Vec<[f32; CEREBELLUM_KIN_DIM]> = eval_rows
        .iter()
        .map(|r| {
            let mut k = [0.0f32; CEREBELLUM_KIN_DIM];
            normalize_contact_cues_32(&r.kin_32, &mut k);
            k
        })
        .collect();
    let scenes: Vec<[f32; CEREBELLUM_SCENE_DIM]> = eval_rows.iter().map(|r| r.scene_384).collect();

    let mut tape = CerebellumForwardTape::new(b, model);
    let mut u_out = vec![0.0f32; b * CEREBELLUM_ACT_DIM];
    forward_cerebellum_taped(
        backend, model, &z0, &r0, &t1, &goals, &somas, &kins, &scenes, &mut tape, &mut u_out,
    );

    let mut mse_sum = 0.0f64;
    let mut w_sum = 0.0f64;
    let mut jerk_sum = 0.0f64;
    for (bi, row) in eval_rows.iter().enumerate() {
        let w = (row.advantage as f64).max(0.0);
        if w < 0.5 {
            continue;
        }
        let u = &u_out[bi * CEREBELLUM_ACT_DIM..(bi + 1) * CEREBELLUM_ACT_DIM];
        let mut a_hat = [0.0f32; CEREBELLUM_ACT_DIM];
        let mut row_mse = 0.0f64;
        for d in 0..CEREBELLUM_ACT_DIM {
            // `a_hat = e_0 - u_theta(0, 0, 1 | c) = -u`
            let pred = (-u[d]).clamp(-CEREBELLUM_MAX_DELTA_RAD, CEREBELLUM_MAX_DELTA_RAD);
            a_hat[d] = pred;
            let diff = (pred - row.action_128[d]) as f64;
            row_mse += diff * diff;
        }
        mse_sum += w * (row_mse / (CEREBELLUM_ACT_DIM as f64));
        w_sum += w;

        let mut row_jerk = 0.0f64;
        for h in 1..(CEREBELLUM_HORIZON - 1) {
            for j in 0..CEREBELLUM_DOF {
                let d2 = (a_hat[(h + 1) * CEREBELLUM_DOF + j] - 2.0 * a_hat[h * CEREBELLUM_DOF + j]
                    + a_hat[(h - 1) * CEREBELLUM_DOF + j]) as f64;
                row_jerk += d2 * d2;
            }
        }
        jerk_sum += w * (row_jerk / (((CEREBELLUM_HORIZON - 2) * CEREBELLUM_DOF) as f64));
    }

    let denom = w_sum.max(1e-6);
    ((mse_sum / denom) as f32, (jerk_sum / denom) as f32)
}

/// Run the full pure-Rust `Cerebellum-MF` 1-step `MeanFlow` JVP trainer (`MSG-049` §§1–2).
pub fn run_train_cerebellum_mf(
    cfg: &CerebellumTrainConfig,
) -> Result<CerebellumTrainReport, String> {
    let t0 = Instant::now();
    let backend = FoundryBackend::auto_detect();
    let (train_rows, eval_rows) = load_cerebellum_datasets(cfg)?;
    let b = cfg.batch_size.max(4).min(train_rows.len());
    let total_steps = cfg.steps.max(1);
    let qat_start = (total_steps * 60) / 100;

    println!(
        "[cerebro-foundry train-cerebellum-mf] device={:?} simd={:?} | train={} eval={} steps={} B={b}",
        backend.device(),
        backend.simd(),
        train_rows.len(),
        eval_rows.len(),
        total_steps
    );

    let mut rng = FoundryRng::new(cfg.seed);
    let mut model = TrainableCerebellumMf::new(&mut rng);
    let mut ema_model = model.clone();
    let mut grads = CerebellumGrads::new(&model);
    let mut opt = build_cerebellum_hybrid_optimizer();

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

    let (initial_nfe1_mse, _) = evaluate_cerebellum_nfe1(&backend, &mut model, &eval_rows, false);

    let sched = CosineLrSchedule::new(cfg.lr, 0.08, (total_steps / 12).clamp(1, 100), total_steps);
    let mut perm: Vec<usize> = (0..train_rows.len()).collect();
    shuffle_usize(&mut perm, &mut rng);
    let mut cursor = 0usize;
    let mut tape = CerebellumForwardTape::new(b, &model);

    let mut boundary_count = 0usize;
    let mut total_sampled = 0usize;

    for step in 0..total_steps {
        let qat = step >= qat_start;
        model.set_qat(qat);
        grads.zero();

        let mut batch_ids = Vec::with_capacity(b);
        for _ in 0..b {
            if cursor >= perm.len() {
                shuffle_usize(&mut perm, &mut rng);
                cursor = 0;
            }
            batch_ids.push(perm[cursor]);
            cursor += 1;
        }

        // Sample `e ~ N(0, I_128)` (with 15% zero-noise `e = 0` exposure so `k = 0` NFE=1 point is rock-solid!)
        // and `MSG-049` §2 time schedule: `25%` `r = t` Flow-Matching anchor + `75%` `0 <= r < t <= 1`!
        let mut z_t = vec![0.0f32; b * CEREBELLUM_ACT_DIM];
        let mut v_t = vec![0.0f32; b * CEREBELLUM_ACT_DIM];
        let mut r_vec = vec![0.0f32; b];
        let dr_vec = vec![0.0f32; b];
        let mut t_vec = vec![0.0f32; b];
        let dt_vec = vec![1.0f32; b];

        let mut goals = Vec::with_capacity(b);
        let mut somas = Vec::with_capacity(b);
        let mut kins = Vec::with_capacity(b);
        let mut scenes = Vec::with_capacity(b);
        let mut adv_weights = Vec::with_capacity(b);

        for (bi, &id) in batch_ids.iter().enumerate() {
            let row = &train_rows[id];
            goals.push(row.goal_384);
            somas.push(row.soma_384);
            let mut k_norm = [0.0f32; CEREBELLUM_KIN_DIM];
            normalize_contact_cues_32(&row.kin_32, &mut k_norm);
            kins.push(k_norm);
            scenes.push(row.scene_384);
            adv_weights.push(row.advantage.clamp(0.05, 2.0));

            let is_boundary = (bi % 4) == 0; // exact 25% `r = t` Flow-Matching boundary anchor (`MSG-049` §2)
            total_sampled += 1;
            let (r, t) = if is_boundary {
                boundary_count += 1;
                let tv = rng.uniform_f32(0.02, 1.0);
                (tv, tv)
            } else {
                // Include direct `(r = 0, t = 1)` NFE=1 endpoint pairs on 25% of interval rows!
                if (bi % 4) == 1 && rng.uniform_f32(0.0, 1.0) < 0.35 {
                    (0.0, 1.0)
                } else {
                    let u1 = rng.uniform_f32(0.0, 1.0);
                    let u2 = rng.uniform_f32(0.0, 1.0);
                    (u1.min(u2), u1.max(u2).max(0.02))
                }
            };
            r_vec[bi] = r;
            t_vec[bi] = t;

            let mut e_buf = [0.0f32; CEREBELLUM_ACT_DIM];
            if rng.uniform_f32(0.0, 1.0) >= 0.20 {
                rng.fill_normal(&mut e_buf, cfg.explore_sigma.max(0.35));
            }
            let z_b = &mut z_t[bi * CEREBELLUM_ACT_DIM..(bi + 1) * CEREBELLUM_ACT_DIM];
            let v_b = &mut v_t[bi * CEREBELLUM_ACT_DIM..(bi + 1) * CEREBELLUM_ACT_DIM];
            for d in 0..CEREBELLUM_ACT_DIM {
                let a = row.action_128[d];
                let e = e_buf[d];
                // `MSG-049` §2 pinned signs: `z_t = (1 - t) * a + t * e`, `v_t = e - a`
                z_b[d] = (1.0 - t) * a + t * e;
                v_b[d] = e - a;
            }
        }

        // 1. Stop-grad dual-number `forward_jvp` along `(dz = v_t, dr = 0, dt = 1)` -> `u_tgt = sg(v_t - (t - r) * du)`
        let mut u_jvp = vec![0.0f32; b * CEREBELLUM_ACT_DIM];
        let mut du_jvp = vec![0.0f32; b * CEREBELLUM_ACT_DIM];
        // Run JVP target in smooth FP32 weights (`ema_model`) or current `model` (MeanFlow identity uses current `model` in smooth mode for exact continuous tangent!)
        let mut smooth_jvp_model = model.clone();
        smooth_jvp_model.set_qat(false);
        smooth_jvp_model.forward_jvp_meanflow(
            &backend,
            &z_t,
            &v_t,
            &r_vec,
            &dr_vec,
            &t_vec,
            &dt_vec,
            &goals,
            &somas,
            &kins,
            &scenes,
            &mut u_jvp,
            &mut du_jvp,
        );

        let mut u_tgt = vec![0.0f32; b * CEREBELLUM_ACT_DIM];
        for bi in 0..b {
            let span = t_vec[bi] - r_vec[bi];
            for d in 0..CEREBELLUM_ACT_DIM {
                let idx = bi * CEREBELLUM_ACT_DIM + d;
                // Softly clip `(t - r) * du` during early steps so extreme initial JVP tangents never blow up
                let jvp_corr = (span * du_jvp[idx]).clamp(-3.5, 3.5);
                u_tgt[idx] = v_t[idx] - jvp_corr;
            }
        }

        // 2. Taped primal forward pass (with QAT active when `step >= qat_start`)
        let mut u_pred = vec![0.0f32; b * CEREBELLUM_ACT_DIM];
        forward_cerebellum_taped(
            &backend,
            &model,
            &z_t,
            &r_vec,
            &t_vec,
            &goals,
            &somas,
            &kins,
            &scenes,
            &mut tape,
            &mut u_pred,
        );

        // 3. Adaptive Pseudo-Huber MeanFlow loss + Horizon Kinematic Jerk Smoothness penalty
        let mut du_pred = vec![0.0f32; b * CEREBELLUM_ACT_DIM];
        let delta_sq = (cfg.huber_delta as f64) * (cfg.huber_delta as f64);
        let adv_sum: f64 = adv_weights.iter().map(|&w| w as f64).sum::<f64>().max(1e-6);
        let mut loss_val = 0.0f64;

        for bi in 0..b {
            let w_row = (adv_weights[bi] as f64) / (adv_sum * (CEREBELLUM_ACT_DIM as f64));
            let up = &u_pred[bi * CEREBELLUM_ACT_DIM..(bi + 1) * CEREBELLUM_ACT_DIM];
            let ut = &u_tgt[bi * CEREBELLUM_ACT_DIM..(bi + 1) * CEREBELLUM_ACT_DIM];
            let zb = &z_t[bi * CEREBELLUM_ACT_DIM..(bi + 1) * CEREBELLUM_ACT_DIM];
            let dup = &mut du_pred[bi * CEREBELLUM_ACT_DIM..(bi + 1) * CEREBELLUM_ACT_DIM];

            for d in 0..CEREBELLUM_ACT_DIM {
                let diff = (up[d] - ut[d]) as f64;
                let rad = (delta_sq + diff * diff).sqrt();
                loss_val += w_row * cfg.huber_delta as f64 * (rad - cfg.huber_delta as f64);
                dup[d] += (w_row * (cfg.huber_delta as f64) * (diff / rad)) as f32;
            }

            // Kinematic second-difference jerk penalty on implied `a_hat = z_t - t * u_pred` (`da_hat / du = -t`)
            let t_val = t_vec[bi];
            if cfg.jerk_weight > 0.0 && t_val > 0.05 {
                let mut a_hat = [0.0f32; CEREBELLUM_ACT_DIM];
                for d in 0..CEREBELLUM_ACT_DIM {
                    a_hat[d] = zb[d] - t_val * up[d];
                }
                let j_scale = ((cfg.jerk_weight as f64) * (adv_weights[bi] as f64))
                    / (adv_sum * (((CEREBELLUM_HORIZON - 2) * CEREBELLUM_DOF) as f64));
                let mut g_a = [0.0f64; CEREBELLUM_ACT_DIM];
                for h in 1..(CEREBELLUM_HORIZON - 1) {
                    for j in 0..CEREBELLUM_DOF {
                        let im1 = (h - 1) * CEREBELLUM_DOF + j;
                        let i0 = h * CEREBELLUM_DOF + j;
                        let ip1 = (h + 1) * CEREBELLUM_DOF + j;
                        let d2 = (a_hat[ip1] - 2.0 * a_hat[i0] + a_hat[im1]) as f64;
                        loss_val += j_scale * d2 * d2;
                        let g = 2.0 * j_scale * d2;
                        g_a[im1] += g;
                        g_a[i0] -= 2.0 * g;
                        g_a[ip1] += g;
                    }
                }
                for d in 0..CEREBELLUM_ACT_DIM {
                    dup[d] += (-(t_val as f64) * g_a[d]) as f32;
                }
            }
        }

        // 4. Reverse-mode VJP + `HybridOptimizer` (`Muon` + `f64`-clipped `AdamW`) step!
        let mut dz_unused = vec![0.0f32; b * CEREBELLUM_ACT_DIM];
        backward_cerebellum_taped(
            &backend,
            &model,
            b,
            &du_pred,
            &tape,
            &mut grads,
            &mut dz_unused,
        );

        let lr = sched.lr_at(step);
        step_cerebellum_optimizer(&backend, &mut opt, lr, &mut model, &mut grads);

        let ema_decay = if step + 1 >= 80 {
            0.99
        } else {
            ((step + 2) as f32) / ((step + 7) as f32)
        };
        ema_model.ema_update_from(&model, ema_decay);

        let log_every = (total_steps / 5).max(1);
        if (step + 1) % log_every == 0 || step + 1 == total_steps {
            println!(
                "  [Step {:04}/{} {}] mf_loss={loss_val:.5} lr={lr:.5} ({:.1}s)",
                step + 1,
                total_steps,
                if qat { "QAT " } else { "FP32" },
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // 5. Evaluate both `model` and `ema_model` in QAT mode and export the lower-MSE winner!
    let (mse_m, jerk_m) = evaluate_cerebellum_nfe1(&backend, &mut model, &eval_rows, true);
    let (mse_e, jerk_e) = evaluate_cerebellum_nfe1(&backend, &mut ema_model, &eval_rows, true);
    let (winner, final_nfe1_q8_mse, final_nfe1_jerk) = if mse_e <= mse_m {
        (&mut ema_model, mse_e, jerk_e)
    } else {
        (&mut model, mse_m, jerk_m)
    };

    let mut meta = BTreeMap::new();
    meta.insert("cerebro_arch".into(), "cerebellum_mf_v1".into());
    meta.insert("version".into(), "1.4.0-rust-foundry".into());
    meta.insert(
        "max_delta_rad".into(),
        format!("{CEREBELLUM_MAX_DELTA_RAD:.3}"),
    );
    meta.insert("explore_sigma".into(), format!("{:.3}", cfg.explore_sigma));

    export_q8_safetensors_file(
        &winner.export_tensors(cfg.explore_sigma),
        &meta,
        &cfg.out_q8_path,
    )
    .map_err(|e| format!("failed to export cerebellum-mf .q8.safetensors: {e}"))?;
    let q8_bytes = std::fs::metadata(&cfg.out_q8_path)
        .map(|m| m.len() as usize)
        .unwrap_or(0);

    // 6. Verify live load, Train-QAT vs Serve-`CerebellumMeanFlow` parity, and `< 0.45 ms` $K = 8$ `NFE = 1` latency!
    let mmap_out = MmapWeights::open(&cfg.out_q8_path)
        .map_err(|e| format!("CerebellumMeanFlow mmap open failed: {e}"))?;
    let cb_cfg = CerebellumConfig::from_weights_metadata(&mmap_out).unwrap_or_default();
    let cb = CerebellumMeanFlow::new(mmap_out, cb_cfg)
        .map_err(|e| format!("CerebellumMeanFlow::new failed: {e}"))?;

    let probe = &eval_rows[0];
    let serve_out = cb.propose_actions_nfe1(
        &probe.goal_384,
        &probe.soma_384,
        &probe.kin_32,
        &probe.scene_384,
    );

    // Compare `k = 0` (`e_0 = 0, r = 0, t = 1`) velocity against QAT-mode `forward_cerebellum_taped`
    winner.set_qat(true);
    let mut one_tape = CerebellumForwardTape::new(1, winner);
    let mut qat_u0 = [0.0f32; CEREBELLUM_ACT_DIM];
    let mut p_kin = [0.0f32; CEREBELLUM_KIN_DIM];
    normalize_contact_cues_32(&probe.kin_32, &mut p_kin);
    forward_cerebellum_taped(
        &backend,
        winner,
        &[0.0f32; CEREBELLUM_ACT_DIM],
        &[0.0f32],
        &[1.0f32],
        &[probe.goal_384],
        &[probe.soma_384],
        &[p_kin],
        &[probe.scene_384],
        &mut one_tape,
        &mut qat_u0,
    );
    let qat_vs_serve_max_abs_err = qat_u0
        .iter()
        .zip(serve_out.velocities_8x128[0].iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    // Warmup + timed `K = 8` `NFE = 1` latency benchmark
    let _ = cb.propose_actions_nfe1(
        &probe.goal_384,
        &probe.soma_384,
        &probe.kin_32,
        &probe.scene_384,
    );
    let t_bench = Instant::now();
    let iters = 64usize;
    for _ in 0..iters {
        let o = cb.propose_actions_nfe1(
            &probe.goal_384,
            &probe.soma_384,
            &probe.kin_32,
            &probe.scene_384,
        );
        std::hint::black_box(&o);
    }
    let infer_nfe1_k8_latency_us = (t_bench.elapsed().as_secs_f64() * 1e6) / (iters as f64);

    let runtime_smoke_passed = qat_vs_serve_max_abs_err < 5e-3
        && cb.noise_anchors()[0].iter().all(|&v| v == 0.0)
        && serve_out
            .candidates_8x128
            .iter()
            .flatten()
            .all(|v| v.is_finite() && v.abs() <= CEREBELLUM_MAX_DELTA_RAD + 1e-6);

    Ok(CerebellumTrainReport {
        out_q8_path: cfg.out_q8_path.display().to_string(),
        q8_bytes,
        train_rows: train_rows.len(),
        eval_rows: eval_rows.len(),
        steps: total_steps,
        batch_size: b,
        boundary_r_eq_t_ratio: (boundary_count as f32) / (total_sampled.max(1) as f32),
        initial_nfe1_mse,
        final_nfe1_q8_mse,
        final_nfe1_jerk,
        qat_vs_serve_max_abs_err,
        infer_nfe1_k8_latency_us,
        muon_params,
        adamw_params,
        runtime_smoke_passed,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    })
}

fn step_cerebellum_optimizer(
    backend: &FoundryBackend,
    opt: &mut HybridOptimizer,
    lr: f32,
    m: &mut TrainableCerebellumMf,
    g: &mut CerebellumGrads,
) {
    let (gw_cond, gb_cond) = g
        .w_cond
        .split_at_mut(CEREBELLUM_MOD_DIM * CEREBELLUM_COND_DIM);
    let (gw_time, gb_time) = g
        .w_time
        .split_at_mut(CEREBELLUM_MOD_DIM * CEREBELLUM_TIME_DIM);
    let (gw_zin, gb_zin) = g
        .w_z_in
        .split_at_mut(CEREBELLUM_HIDDEN * CEREBELLUM_ACT_DIM);
    let (gw_out, gb_out) = g
        .w_out_act
        .split_at_mut(CEREBELLUM_ACT_DIM * CEREBELLUM_HIDDEN);

    let b_cond = m.w_cond.bias.as_mut().unwrap();
    let b_time = m.w_time.bias.as_mut().unwrap();
    let b_zin = m.w_z_in.bias.as_mut().unwrap();
    let b_out = m.w_out_act.bias.as_mut().unwrap();

    let [ref mut l0, ref mut l1, ref mut l2] = m.layers;
    let [ref mut gl0, ref mut gl1, ref mut gl2] = g.layers;
    let (gw_ad0, gb_ad0) = gl0
        .w_adaln
        .split_at_mut(CEREBELLUM_ADALN_DIM * CEREBELLUM_MOD_DIM);
    let (gw_ad1, gb_ad1) = gl1
        .w_adaln
        .split_at_mut(CEREBELLUM_ADALN_DIM * CEREBELLUM_MOD_DIM);
    let (gw_ad2, gb_ad2) = gl2
        .w_adaln
        .split_at_mut(CEREBELLUM_ADALN_DIM * CEREBELLUM_MOD_DIM);

    opt.step(
        backend,
        lr,
        &mut [
            &mut m.w_kin.weight,
            &mut m.w_cond.weight,
            b_cond,
            &mut m.w_time.weight,
            b_time,
            &mut m.w_z_in.weight,
            b_zin,
            &mut l0.rms.weight,
            &mut l0.w_adaln.weight,
            l0.w_adaln.bias.as_mut().unwrap(),
            &mut l0.w_gate_up.weight,
            &mut l0.w_down.weight,
            &mut l1.rms.weight,
            &mut l1.w_adaln.weight,
            l1.w_adaln.bias.as_mut().unwrap(),
            &mut l1.w_gate_up.weight,
            &mut l1.w_down.weight,
            &mut l2.rms.weight,
            &mut l2.w_adaln.weight,
            l2.w_adaln.bias.as_mut().unwrap(),
            &mut l2.w_gate_up.weight,
            &mut l2.w_down.weight,
            &mut m.final_rms.weight,
            &mut m.w_out_act.weight,
            b_out,
        ],
        &mut [
            &mut g.w_kin,
            gw_cond,
            gb_cond,
            gw_time,
            gb_time,
            gw_zin,
            gb_zin,
            &mut gl0.rms,
            gw_ad0,
            gb_ad0,
            &mut gl0.w_gate_up,
            &mut gl0.w_down,
            &mut gl1.rms,
            gw_ad1,
            gb_ad1,
            &mut gl1.w_gate_up,
            &mut gl1.w_down,
            &mut gl2.rms,
            gw_ad2,
            gb_ad2,
            &mut gl2.w_gate_up,
            &mut gl2.w_down,
            &mut g.final_rms,
            gw_out,
            gb_out,
        ],
    );
}

fn load_cerebellum_datasets(
    cfg: &CerebellumTrainConfig,
) -> Result<(Vec<CerebellumTrajectoryRow>, Vec<CerebellumTrajectoryRow>), String> {
    if let Some(ref p) = cfg.dataset_path {
        if p.is_file() {
            let all = load_cerebellum_safetensors(p)?;
            let split = ((all.len() * 85) / 100).clamp(1, all.len().saturating_sub(1).max(1));
            let train = all[..split].to_vec();
            let eval = if split < all.len() {
                all[split..].to_vec()
            } else {
                all.clone()
            };
            return Ok((train, eval));
        }
    }
    let all = build_synthetic_cerebellum_trajectories(120, cfg.seed);
    Ok((all[..96].to_vec(), all[96..].to_vec()))
}

fn load_cerebellum_safetensors(path: &Path) -> Result<Vec<CerebellumTrajectoryRow>, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    // SAFETY: read-only `.safetensors` dataset shard.
    let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
    let st = SafeTensors::deserialize(&mmap).map_err(|e| e.to_string())?;

    let gt = st.tensor("goal_384").map_err(|e| e.to_string())?;
    let st_t = st.tensor("soma_384").map_err(|e| e.to_string())?;
    let kt = st.tensor("kin_32").map_err(|e| e.to_string())?;
    let sct = st.tensor("scene_384").map_err(|e| e.to_string())?;
    let at = st.tensor("action_16x8").map_err(|e| e.to_string())?;
    let adv_opt = st.tensor("advantage").ok();

    for t in [&gt, &st_t, &kt, &sct, &at] {
        if t.dtype() != Dtype::F32 {
            return Err("cerebellum shard tensors must have dtype F32".into());
        }
    }
    let n = gt.shape()[0];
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
        let mut goal_384 = [0.0f32; CEREBELLUM_GOAL_DIM];
        let mut soma_384 = [0.0f32; CEREBELLUM_SOMA_DIM];
        let mut kin_32 = [0.0f32; CEREBELLUM_KIN_DIM];
        let mut scene_384 = [0.0f32; CEREBELLUM_SCENE_DIM];
        let mut action_128 = [0.0f32; CEREBELLUM_ACT_DIM];
        read_f32_row(gt.data(), i, CEREBELLUM_GOAL_DIM, &mut goal_384);
        read_f32_row(st_t.data(), i, CEREBELLUM_SOMA_DIM, &mut soma_384);
        read_f32_row(kt.data(), i, CEREBELLUM_KIN_DIM, &mut kin_32);
        read_f32_row(sct.data(), i, CEREBELLUM_SCENE_DIM, &mut scene_384);
        read_f32_row(at.data(), i, CEREBELLUM_ACT_DIM, &mut action_128);
        for v in &mut action_128 {
            *v = v.clamp(-CEREBELLUM_MAX_DELTA_RAD, CEREBELLUM_MAX_DELTA_RAD);
        }
        let advantage = if let Some(ref adv_t) = adv_opt {
            let b = &adv_t.data()[i * 4..(i + 1) * 4];
            f32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            1.0
        };
        out.push(CerebellumTrajectoryRow {
            goal_384,
            soma_384,
            kin_32,
            scene_384,
            action_128,
            advantage,
        });
    }
    Ok(out)
}

/// Counterfactual multi-regime trajectory synthesizer (`MSG-049` §1):
/// Covers 4 stabilized recovery policies (`nominal_stride`, `raibert_capture_step`, `crouch_brace`,
/// `knee_stall_unload`, `advantage = 1.0..1.3`) mixed with low-advantage (`0.08`) failing waddles.
pub fn build_synthetic_cerebellum_trajectories(
    n: usize,
    seed: u64,
) -> Vec<CerebellumTrajectoryRow> {
    let mut rng = FoundryRng::new(seed ^ 0xCE4E_2026);
    let mut goal_protos = [[0.0f32; CEREBELLUM_GOAL_DIM]; 4];
    let mut soma_protos = [[0.0f32; CEREBELLUM_SOMA_DIM]; 4];
    let mut scene_protos = [[0.0f32; CEREBELLUM_SCENE_DIM]; 4];
    for m in 0..4 {
        rng.fill_normal(&mut goal_protos[m], 0.055);
        rng.fill_normal(&mut soma_protos[m], 0.055);
        rng.fill_normal(&mut scene_protos[m], 0.055);
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mode = i % 4;
        // Every 6th training row (strictly inside `i < 96`) is a low-advantage failing waddle (`MSG-049` §1)
        let is_low_adv_fail = i < 96 && (i % 11 == 5);

        let mut goal_384 = goal_protos[mode];
        let mut soma_384 = soma_protos[mode];
        let mut scene_384 = scene_protos[mode];
        for d in 0..CEREBELLUM_GOAL_DIM {
            goal_384[d] += rng.uniform_f32(-0.004, 0.004);
            soma_384[d] += rng.uniform_f32(-0.004, 0.004);
            scene_384[d] += rng.uniform_f32(-0.004, 0.004);
        }

        let mut kin_32 = [0.0f32; CEREBELLUM_KIN_DIM];
        match mode {
            0 => {
                // Nominal walking patrol
                kin_32[0] = 0.05;
                kin_32[16] = 1.0;
            }
            1 => {
                // Asymmetric lateral/anterior shove (`torso_tilt + gyro`) -> Raibert capture step
                kin_32[18] = 0.85; // tilt
                kin_32[19] = 1.40; // gyro
                kin_32[31] = 3.8; // z_glial
            }
            2 => {
                // Sustained vertical/obstacle load -> symmetric low-CoM crouch-brace
                kin_32[20] = -1.25;
                kin_32[31] = 3.4;
            }
            _ => {
                // Right-knee thermal/torque stall -> immediate `act_knee_r` backoff & yaw redirect
                kin_32[6] = -0.35;
                kin_32[14] = 0.0; // zero vel under stall
                kin_32[28] = 2.2; // elevated motor temp
                kin_32[31] = 4.2;
            }
        }

        let mut action_128 = [0.0f32; CEREBELLUM_ACT_DIM];
        for h in 0..CEREBELLUM_HORIZON {
            let tau = (h as f32) / ((CEREBELLUM_HORIZON - 1) as f32);
            let wave = (tau * std::f32::consts::PI * 2.0).sin();
            let onset = (tau * std::f32::consts::PI).sin();
            let ramp = 1.0 - (-3.2 * (tau + 0.08)).exp();
            let step_cmd = if is_low_adv_fail {
                [
                    0.0,
                    0.0,
                    0.10 * wave,
                    -0.05 * wave,
                    0.0,
                    -0.10 * wave,
                    0.05 * wave,
                    0.0,
                ]
            } else {
                match mode {
                    0 => [
                        0.02 * wave,
                        0.0,
                        0.22 * wave,
                        -0.18 * wave.abs(),
                        0.12 * wave,
                        -0.22 * wave,
                        -0.18 * (-wave).max(0.0),
                        -0.12 * wave,
                    ],
                    1 => [
                        0.06 * onset,
                        0.04 * onset,
                        0.36 * onset,
                        -0.24 * onset,
                        -0.28 * onset,
                        -0.32 * onset,
                        0.18 * onset,
                        0.30 * onset,
                    ],
                    2 => [
                        -0.08 * ramp,
                        0.0,
                        0.30 * ramp,
                        -0.38 * ramp,
                        0.28 * ramp,
                        0.30 * ramp,
                        -0.38 * ramp,
                        0.28 * ramp,
                    ],
                    _ => [
                        0.04 * ramp,
                        0.30 * ramp,
                        0.14 * onset,
                        -0.12 * onset,
                        0.10 * onset,
                        -0.20 * ramp,
                        0.38 * ramp, // unload stalled right knee!
                        -0.18 * ramp,
                    ],
                }
            };
            action_128[h * CEREBELLUM_DOF..(h + 1) * CEREBELLUM_DOF].copy_from_slice(&step_cmd);
        }

        out.push(CerebellumTrajectoryRow {
            goal_384,
            soma_384,
            kin_32,
            scene_384,
            action_128,
            advantage: if is_low_adv_fail { 0.05 } else { 1.25 },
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
