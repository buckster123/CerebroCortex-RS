//! `Slice L3` (`CHARTER.md` `D24`, `RFC-KLM-02` §4 #2, `MSG-047` §2 & §4) — 100% Pure-Rust
//! `striatum-trm` Trainer (`M_max = 3` Deep Supervision + Mode-A/Mode-B + `round_ties_even()`
//! `W8A8` STE QAT + Strict `Muon`/`AdamW` Routing + Live `cerebro_infer::StriatumTrm` Verification).

use std::{
    collections::BTreeMap,
    fs::File,
    path::{Path, PathBuf},
    time::Instant,
};

use cerebro_infer::{
    ActiveRegisterMask, BrocaVerbProfile, MmapWeights, StriatumConfig, StriatumFidOutcome,
    StriatumPlanOutcome, StriatumTrm, STRIATUM_ACTIVE_SOURCES, STRIATUM_ARG_HEAD_ROWS,
    STRIATUM_ARG_SRC_STRIDE, STRIATUM_DIM, STRIATUM_FF_DIM, STRIATUM_GATE_UP_DIM, STRIATUM_LAYERS,
    STRIATUM_LIFT_EPS_SQ, STRIATUM_OPCODE_HEAD_ROWS, STRIATUM_OPCODE_NOP, STRIATUM_SLOTS,
    STRIATUM_SLOT_MIX_DIM, STRIATUM_SPINS, STRIATUM_YZ_DIM,
};
use half::f16;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

use crate::{
    backend::FoundryBackend,
    block::TrainableBlock,
    export::{export_q8_safetensors_file, ExportTensor},
    ops::{
        fake_quantize_s2_127_in_place, LinearBlock, LinearCache, LinearQatMode, RmsNormBlock,
        RmsNormCache, S2TripletNormBlock, S2TripletNormCache, SwiGluBlock, SwiGluCache,
    },
    optim::{
        AdamWConfig, CosineLrSchedule, HybridOptimizer, HybridParamSpec, MuonConfig, MuonScaleMode,
    },
    tensor::{FoundryRng, ParamGradSlice, TensorMut, TensorView},
};

const CANVAS_FLOATS: usize = STRIATUM_SLOTS * STRIATUM_DIM; // 6144
const M_MAX_SEGMENTS: usize = 3;

#[derive(Debug, Clone)]
pub struct StriatumTrainConfig {
    /// Path to pre-baked `.safetensors` shard (`x_canvas_fp16`, `target_opcodes`, ...) or `.jsonl` dataset.
    pub dataset_path: Option<PathBuf>,
    /// Optional separate evaluation `.safetensors` shard.
    pub eval_shard_path: Option<PathBuf>,
    /// Optional `tool_grammar.json` path (auto-discovered beside `dataset_path` when present).
    pub grammar_json_path: Option<PathBuf>,
    /// Output `.q8.safetensors` path.
    pub out_q8_path: PathBuf,
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub eval_limit: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct StriatumTrainReport {
    pub out_q8_path: String,
    pub q8_bytes: usize,
    pub train_rows: usize,
    pub eval_rows: usize,
    pub steps: usize,
    pub batch_size: usize,
    pub max_sup_segments: usize,
    pub initial_eval_exact_acc: f32,
    pub final_eval_q8_exact_acc: f32,
    pub final_mode_a_exact_acc: f32,
    pub final_mode_b_exact_acc: f32,
    pub glial_mu: f32,
    pub glial_sigma: f32,
    pub muon_params: Vec<String>,
    pub adamw_params: Vec<String>,
    pub runtime_smoke_passed: bool,
    pub elapsed_sec: f64,
}

#[derive(Clone, Debug)]
struct StriatumRow {
    x_canvas: Vec<f32>, // [16 * 384]
    mode_id: u8,        // 0 = Mode A, 1 = Mode B
    verb_id: u8,        // 0..=2
    reg_mask: u16,
    span_cite_mask: u8,
    target_opcodes: [u8; 4],
    target_arg_srcs: [[u8; 4]; 4],
    target_fid: [u8; 9],
}

#[derive(Clone, Debug)]
struct StriatumGrammarTable {
    loaded: bool,
    tool_min_verb: [u8; 68],
    tool_prod_mem: [bool; 68],
    tool_prod_ep: [bool; 68],
    tool_reg_eff: [u8; 68],
    tool_pos_active: [[bool; 4]; 68],
    tool_pos_req: [[bool; 4]; 68],
    tool_pos_kind: [[u8; 4]; 68],
    tool_pos_fb0: [[bool; 4]; 68],
}

impl Default for StriatumGrammarTable {
    fn default() -> Self {
        Self {
            loaded: false,
            tool_min_verb: [0; 68],
            tool_prod_mem: [false; 68],
            tool_prod_ep: [false; 68],
            tool_reg_eff: [0; 68],
            tool_pos_active: [[false; 4]; 68],
            tool_pos_req: [[false; 4]; 68],
            tool_pos_kind: [[0; 4]; 68],
            tool_pos_fb0: [[false; 4]; 68],
        }
    }
}

#[derive(Deserialize)]
struct GrammarJsonRoot {
    tools: Vec<GrammarJsonTool>,
}

#[derive(Deserialize)]
struct GrammarJsonTool {
    op_idx: usize,
    min_verb: u8,
    produces_mem_id: bool,
    produces_ep_id: bool,
    reg_effect: String,
    positions: Vec<GrammarJsonPos>,
}

#[derive(Deserialize)]
struct GrammarJsonPos {
    required: bool,
    kind: String,
    fallback_span0: bool,
}

#[derive(Deserialize)]
struct JsonlStriatumRow {
    mode_id: u8,
    #[serde(default)]
    verb_id: u8,
    #[serde(default)]
    reg_mask: u16,
    #[serde(default)]
    span_cite_mask: u8,
    #[serde(default)]
    x_canvas: Vec<f32>,
    #[serde(default)]
    target_opcodes: Vec<u8>,
    #[serde(default)]
    target_arg_srcs: Vec<Vec<u8>>,
    #[serde(default)]
    target_fid: Vec<u8>,
}

impl StriatumGrammarTable {
    fn try_load(path: &Path) -> Option<Self> {
        let txt = std::fs::read_to_string(path).ok()?;
        let root: GrammarJsonRoot = serde_json::from_str(&txt).ok()?;
        let mut g = Self {
            loaded: true,
            ..Self::default()
        };
        for t in root.tools {
            if t.op_idx >= 68 {
                continue;
            }
            g.tool_min_verb[t.op_idx] = t.min_verb;
            g.tool_prod_mem[t.op_idx] = t.produces_mem_id;
            g.tool_prod_ep[t.op_idx] = t.produces_ep_id;
            g.tool_reg_eff[t.op_idx] = match t.reg_effect.as_str() {
                "save" => 1,
                "save_and_intent0" => 2,
                "recall0" => 3,
                "ep_start" => 4,
                "ep_end" => 5,
                "intent0" => 6,
                _ => 0,
            };
            for (p, pos) in t.positions.iter().take(4).enumerate() {
                g.tool_pos_active[t.op_idx][p] = true;
                g.tool_pos_req[t.op_idx][p] = pos.required;
                g.tool_pos_fb0[t.op_idx][p] = pos.fallback_span0;
                g.tool_pos_kind[t.op_idx][p] = match pos.kind.as_str() {
                    "mem_type" => 1,
                    "link_type" => 2,
                    "visibility" => 3,
                    "bool" => 4,
                    "text" => 5,
                    "entity_ref" => 6,
                    "episode_ref" => 7,
                    _ => 0,
                };
            }
        }
        Some(g)
    }

    #[inline]
    fn advance_reg_mask(&self, reg_m: u16, op_id: u8) -> u16 {
        if !self.loaded || (op_id as usize) >= 68 {
            return reg_m;
        }
        match self.tool_reg_eff[op_id as usize] {
            1 => reg_m | 1,
            2 => reg_m | 1 | (1 << 10),
            3 => reg_m | (1 << 2),
            4 => reg_m | 2,
            5 => reg_m & !2,
            6 => reg_m | (1 << 10),
            _ => reg_m,
        }
    }

    fn build_arg_allow_mask(
        &self,
        op_id: u8,
        reg_m: u16,
        span_m: u8,
        prior_mem: [bool; 3],
        prior_ep: [bool; 3],
    ) -> [[bool; STRIATUM_ACTIVE_SOURCES]; 4] {
        let mut allow = [[!self.loaded; STRIATUM_ACTIVE_SOURCES]; 4];
        if !self.loaded {
            return allow;
        }
        let oid = (op_id as usize).min(67);
        let any_span = (span_m & 0x0F) != 0;
        for p in 0..4 {
            let act = self.tool_pos_active[oid][p];
            let req = self.tool_pos_req[oid][p];
            let knd = self.tool_pos_kind[oid][p];
            let fb0 = self.tool_pos_fb0[oid][p];
            let row = &mut allow[p];
            row.fill(false);

            if !act {
                row[38] = true;
                continue;
            }
            if !req {
                row[38] = true;
            }
            match knd {
                1 => row[18..24].fill(true),
                2 => row[24..33].fill(true),
                3 => row[33..36].fill(true),
                4 => row[36..38].fill(true),
                5 => {
                    // KIND_TEXT
                    for (sp_k, allow_sp) in row.iter_mut().enumerate().take(4) {
                        if ((span_m >> sp_k) & 1) != 0 || (sp_k == 0 && !any_span && fb0) {
                            *allow_sp = true;
                        }
                    }
                    row[42] = true;
                }
                6 => {
                    // KIND_ENTITY_REF
                    row[42] = true;
                    if (reg_m & 1) != 0 {
                        row[4] = true;
                    }
                    for r in 0..8 {
                        if ((reg_m >> (2 + r)) & 1) != 0 {
                            row[5 + r] = true;
                        }
                    }
                    for ik in 0..4 {
                        if ((reg_m >> (10 + ik)) & 1) != 0 {
                            row[14 + ik] = true;
                        }
                    }
                    for j in 0..3 {
                        if prior_mem[j] {
                            row[39 + j] = true;
                        }
                    }
                }
                7 => {
                    // KIND_EPISODE_REF
                    row[42] = true;
                    if (reg_m & 2) != 0 {
                        row[13] = true;
                    }
                    for j in 0..3 {
                        if prior_ep[j] {
                            row[39 + j] = true;
                        }
                    }
                }
                _ => row[38] = true,
            }
            if !row.iter().any(|&b| b) {
                row[38] = true;
            }
        }
        allow
    }
}

fn load_striatum_datasets(
    cfg: &StriatumTrainConfig,
) -> Result<(Vec<StriatumRow>, Vec<StriatumRow>, StriatumGrammarTable), String> {
    let grammar_path = cfg.grammar_json_path.clone().or_else(|| {
        cfg.dataset_path
            .as_ref()
            .and_then(|p| p.parent().map(|d| d.join("tool_grammar.json")))
            .filter(|p| p.is_file())
    });
    let grammar = grammar_path
        .as_deref()
        .and_then(StriatumGrammarTable::try_load)
        .unwrap_or_default();

    let max_train_load = (cfg.steps * cfg.batch_size * 2).max(2048);
    if let Some(ref p) = cfg.dataset_path {
        if p.is_file() {
            let train_rows = if p.to_string_lossy().ends_with(".jsonl") {
                load_jsonl_rows(p, max_train_load)?
            } else {
                load_safetensors_rows(p, max_train_load, cfg.seed)?
            };
            let eval_rows = if let Some(ref ep) = cfg.eval_shard_path {
                if ep.is_file() {
                    load_safetensors_rows(ep, cfg.eval_limit.max(64), cfg.seed ^ 0xEEEE)?
                } else {
                    sample_eval_slice(&train_rows, cfg.eval_limit.max(32))
                }
            } else {
                sample_eval_slice(&train_rows, cfg.eval_limit.max(32))
            };
            return Ok((train_rows, eval_rows, grammar));
        }
    }

    // Deterministic synthetic Mode-A + Mode-B dataset (`$0` offline CI & unit tests)
    let all = build_synthetic_striatum_rows(48, cfg.seed);
    let train_rows = all[..36].to_vec();
    let eval_rows = all[36..].to_vec();
    Ok((train_rows, eval_rows, grammar))
}

fn sample_eval_slice(rows: &[StriatumRow], cap: usize) -> Vec<StriatumRow> {
    let n = rows.len().min(cap);
    if n == 0 || n == rows.len() {
        return rows.to_vec();
    }
    // Evenly strided slice across `rows` so ordered shards evaluate both Mode A and Mode B!
    (0..n).map(|i| rows[(i * rows.len()) / n].clone()).collect()
}

fn load_jsonl_rows(path: &Path, max_rows: usize) -> Result<Vec<StriatumRow>, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for line in txt.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let j: JsonlStriatumRow = serde_json::from_str(line).map_err(|e| e.to_string())?;
        let mut x_canvas = vec![0.0f32; CANVAS_FLOATS];
        let copy_n = j.x_canvas.len().min(CANVAS_FLOATS);
        x_canvas[..copy_n].copy_from_slice(&j.x_canvas[..copy_n]);
        let mut target_opcodes = [STRIATUM_OPCODE_NOP as u8; 4];
        for (i, &op) in j.target_opcodes.iter().take(4).enumerate() {
            target_opcodes[i] = op;
        }
        let mut target_arg_srcs = [[255u8; 4]; 4];
        for (s, step_args) in j.target_arg_srcs.iter().take(4).enumerate() {
            for (p, &a) in step_args.iter().take(4).enumerate() {
                target_arg_srcs[s][p] = a;
            }
        }
        let mut target_fid = [255u8; 9];
        target_fid[0] = 0;
        for (i, &f) in j.target_fid.iter().take(9).enumerate() {
            target_fid[i] = f;
        }
        out.push(StriatumRow {
            x_canvas,
            mode_id: j.mode_id.min(1),
            verb_id: j.verb_id.min(2),
            reg_mask: j.reg_mask,
            span_cite_mask: j.span_cite_mask,
            target_opcodes,
            target_arg_srcs,
            target_fid,
        });
        if out.len() >= max_rows {
            break;
        }
    }
    if out.is_empty() {
        return Err(format!("no rows found in {}", path.display()));
    }
    Ok(out)
}

fn load_safetensors_rows(
    path: &Path,
    max_rows: usize,
    seed: u64,
) -> Result<Vec<StriatumRow>, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    // SAFETY: read-only pre-baked `.safetensors` dataset shard (`0` 1GB heap copy!).
    let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
    let st = SafeTensors::deserialize(&mmap).map_err(|e| e.to_string())?;

    let x_t = st.tensor("x_canvas_fp16").map_err(|e| e.to_string())?;
    let total_rows = x_t.shape()[0];
    assert_eq!(x_t.shape()[1], STRIATUM_SLOTS);
    assert_eq!(x_t.shape()[2], STRIATUM_DIM);

    let mode_b = st.tensor("mode_ids").map_err(|e| e.to_string())?.data();
    let verb_b = st.tensor("verb_ids").map_err(|e| e.to_string())?.data();
    let reg_v = st.tensor("reg_masks").map_err(|e| e.to_string())?;
    let sc_b = st
        .tensor("span_cite_mask")
        .map_err(|e| e.to_string())?
        .data();
    let ops_b = st
        .tensor("target_opcodes")
        .map_err(|e| e.to_string())?
        .data();
    let args_b = st
        .tensor("target_arg_srcs")
        .map_err(|e| e.to_string())?
        .data();
    let fid_b = st.tensor("target_fid").map_err(|e| e.to_string())?.data();

    let take_n = total_rows.min(max_rows);
    let mut indices: Vec<usize> = if take_n == total_rows {
        (0..total_rows).collect()
    } else {
        // Stratified stride across the full shard so both Mode A and Mode B rows are sampled!
        let mut rng = FoundryRng::new(seed);
        let step = total_rows / take_n.max(1);
        (0..take_n)
            .map(|i| ((i * step) + (rng.next_u64() as usize % step.max(1))) % total_rows)
            .collect()
    };
    indices.truncate(take_n);

    let x_raw = x_t.data();
    let reg_raw = reg_v.data();
    let reg_is_u16 = reg_v.dtype() == Dtype::U16 || reg_v.dtype() == Dtype::I16;

    let mut rows = Vec::with_capacity(indices.len());
    for &idx in &indices {
        let mut x_canvas = vec![0.0f32; CANVAS_FLOATS];
        match x_t.dtype() {
            Dtype::F16 => {
                let sl = &x_raw[idx * CANVAS_FLOATS * 2..(idx + 1) * CANVAS_FLOATS * 2];
                for (d, chunk) in sl.as_chunks::<2>().0.iter().enumerate() {
                    let v = f16::from_le_bytes(*chunk).to_f32();
                    x_canvas[d] = if v.is_finite() { v } else { 0.0 };
                }
            }
            Dtype::F32 => {
                let sl = &x_raw[idx * CANVAS_FLOATS * 4..(idx + 1) * CANVAS_FLOATS * 4];
                for (d, chunk) in sl.as_chunks::<4>().0.iter().enumerate() {
                    let v = f32::from_le_bytes(*chunk);
                    x_canvas[d] = if v.is_finite() { v } else { 0.0 };
                }
            }
            other => return Err(format!("unsupported x_canvas dtype {other:?}")),
        }

        let reg_mask = if reg_is_u16 {
            u16::from_le_bytes([reg_raw[idx * 2], reg_raw[idx * 2 + 1]])
        } else {
            u32::from_le_bytes([
                reg_raw[idx * 4],
                reg_raw[idx * 4 + 1],
                reg_raw[idx * 4 + 2],
                reg_raw[idx * 4 + 3],
            ]) as u16
        };

        let mut target_opcodes = [0u8; 4];
        target_opcodes.copy_from_slice(&ops_b[idx * 4..(idx + 1) * 4]);
        let mut target_arg_srcs = [[255u8; 4]; 4];
        for s in 0..4 {
            target_arg_srcs[s].copy_from_slice(&args_b[idx * 16 + s * 4..idx * 16 + (s + 1) * 4]);
        }
        let mut target_fid = [255u8; 9];
        target_fid.copy_from_slice(&fid_b[idx * 9..(idx + 1) * 9]);

        rows.push(StriatumRow {
            x_canvas,
            mode_id: mode_b[idx].min(1),
            verb_id: verb_b[idx].min(2),
            reg_mask,
            span_cite_mask: sc_b[idx],
            target_opcodes,
            target_arg_srcs,
            target_fid,
        });
    }
    Ok(rows)
}

fn build_synthetic_striatum_rows(n: usize, seed: u64) -> Vec<StriatumRow> {
    let mut rng = FoundryRng::new(seed);
    // Build 4 distinct Mode-A archetypes + 2 distinct Mode-B archetypes so the model learns
    // genuine multi-step opcode/arg mappings and grounded FiD abstain/citation decisions!
    let mut prototypes = [[0.0f32; CANVAS_FLOATS]; 6];
    for p in &mut prototypes {
        rng.fill_normal(p, 0.65);
    }

    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let kind = i % 6;
        let mut x_canvas = prototypes[kind].to_vec();
        for v in &mut x_canvas {
            *v += rng.uniform_f32(-0.04, 0.04);
        }
        if kind < 4 {
            // Mode A (`Plan`)
            let (ops, args) = match kind {
                0 => (
                    [
                        0,
                        STRIATUM_OPCODE_NOP as u8,
                        STRIATUM_OPCODE_NOP as u8,
                        STRIATUM_OPCODE_NOP as u8,
                    ],
                    [[0, 38, 38, 38], [255; 4], [255; 4], [255; 4]],
                ),
                1 => (
                    [0, 5, STRIATUM_OPCODE_NOP as u8, STRIATUM_OPCODE_NOP as u8],
                    [[0, 38, 38, 38], [39, 4, 25, 38], [255; 4], [255; 4]],
                ),
                2 => (
                    [
                        1,
                        STRIATUM_OPCODE_NOP as u8,
                        STRIATUM_OPCODE_NOP as u8,
                        STRIATUM_OPCODE_NOP as u8,
                    ],
                    [[1, 38, 38, 38], [255; 4], [255; 4], [255; 4]],
                ),
                _ => (
                    [0, 0, 5, STRIATUM_OPCODE_NOP as u8],
                    [[0, 38, 38, 38], [1, 38, 38, 38], [39, 40, 25, 38], [255; 4]],
                ),
            };
            rows.push(StriatumRow {
                x_canvas,
                mode_id: 0,
                verb_id: 2,
                reg_mask: 0x0005,
                span_cite_mask: 0x03,
                target_opcodes: ops,
                target_arg_srcs: args,
                target_fid: [255; 9],
            });
        } else {
            // Mode B (`FidGate`)
            let fid = if kind == 4 {
                [1, 0, 0, 0, 0, 255, 255, 255, 255] // Abstain
            } else {
                [0, 1, 0, 1, 0, 255, 255, 255, 255] // Cite 0 & Cite 2 supported
            };
            rows.push(StriatumRow {
                x_canvas,
                mode_id: 1,
                verb_id: 0,
                reg_mask: 0,
                span_cite_mask: 0x0F,
                target_opcodes: [STRIATUM_OPCODE_NOP as u8; 4],
                target_arg_srcs: [[255; 4]; 4],
                target_fid: fid,
            });
        }
    }
    rows
}

// ── Trainable 2-Layer Weight-Shared `Striatum-TRM` (`(S^2)^128` Glial Sub-Cortex) ──

#[derive(Clone)]
struct TrainableStriatumLayer {
    slot_gate: Vec<f32>,    // [32, 16] (`min = 16 >= 16` -> Muon!)
    slot_up: Vec<f32>,      // [32, 16] -> Muon!
    slot_down: Vec<f32>,    // [16, 32] -> Muon!
    w_gate_up: LinearBlock, // [1024, 384] -> Muon!
    w_down: LinearBlock,    // [384, 512] -> Muon!
}

impl TrainableStriatumLayer {
    fn new(rng: &mut FoundryRng) -> Self {
        let mut slot_gate = vec![0.0f32; STRIATUM_SLOT_MIX_DIM * STRIATUM_SLOTS];
        let mut slot_up = vec![0.0f32; STRIATUM_SLOT_MIX_DIM * STRIATUM_SLOTS];
        let mut slot_down = vec![0.0f32; STRIATUM_SLOTS * STRIATUM_SLOT_MIX_DIM];
        rng.fill_normal(&mut slot_gate, 0.05);
        rng.fill_normal(&mut slot_up, 0.05);
        rng.fill_normal(&mut slot_down, 0.04);

        let mut w_gate_up =
            LinearBlock::new_kaiming(STRIATUM_DIM, STRIATUM_GATE_UP_DIM, false, rng);
        for v in &mut w_gate_up.weight {
            *v *= 0.5;
        }
        let mut w_down = LinearBlock::new_kaiming(STRIATUM_FF_DIM, STRIATUM_DIM, false, rng);
        for v in &mut w_down.weight {
            *v *= 0.3;
        }
        Self {
            slot_gate,
            slot_up,
            slot_down,
            w_gate_up,
            w_down,
        }
    }

    fn set_qat(&mut self, qat: bool) {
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
struct TrainableStriatumTrm {
    w_in_lift: LinearBlock,   // [384, 384] -> Muon
    w_x: LinearBlock,         // [384, 384] -> Muon
    w_yz_think: LinearBlock,  // [384, 768] + b_think [384] -> Muon + AdamW
    w_yz_commit: LinearBlock, // [384, 768] + b_commit [384] -> Muon + AdamW
    layers: [TrainableStriatumLayer; STRIATUM_LAYERS],
    alpha_carry: [f32; 2],     // [2] -> AdamW
    slot_role_emb: Vec<f32>,   // [2 * 16 * 384] -> AdamW (role table!)
    y_init: Vec<f32>,          // [2 * 16 * 384] -> AdamW
    z_init: Vec<f32>,          // [2 * 16 * 384] -> AdamW
    null_span: Vec<f32>,       // [384] -> AdamW
    head_opcode: LinearBlock,  // [96, 384] -> AdamW (classification readout head!)
    head_arg_src: LinearBlock, // [256, 384] -> AdamW (classification readout head!)
    head_fid: Vec<f32>,        // [4 * 384] -> AdamW (`min = 4 < 16` + readout!)
    head_fid_bias: [f32; 4],   // [4] -> AdamW
    head_q_halt: Vec<f32>,     // [385] -> AdamW (`1D`!)
}

impl TrainableStriatumTrm {
    fn new(rng: &mut FoundryRng) -> Self {
        let w_in_lift = LinearBlock::new_kaiming(STRIATUM_DIM, STRIATUM_DIM, false, rng);
        let w_x = LinearBlock::new_kaiming(STRIATUM_DIM, STRIATUM_DIM, false, rng);
        let w_yz_think = LinearBlock::new_kaiming(STRIATUM_YZ_DIM, STRIATUM_DIM, true, rng);
        let w_yz_commit = LinearBlock::new_kaiming(STRIATUM_YZ_DIM, STRIATUM_DIM, true, rng);
        let layers = [
            TrainableStriatumLayer::new(rng),
            TrainableStriatumLayer::new(rng),
        ];

        let mut slot_role_emb = vec![0.0f32; 2 * CANVAS_FLOATS];
        let mut y_init = vec![0.0f32; 2 * CANVAS_FLOATS];
        let mut z_init = vec![0.0f32; 2 * CANVAS_FLOATS];
        rng.fill_normal(&mut slot_role_emb, 0.05);
        rng.fill_normal(&mut y_init, 0.30);
        rng.fill_normal(&mut z_init, 0.30);

        let head_opcode =
            LinearBlock::new_kaiming(STRIATUM_DIM, STRIATUM_OPCODE_HEAD_ROWS, false, rng);
        let head_arg_src =
            LinearBlock::new_kaiming(STRIATUM_DIM, STRIATUM_ARG_HEAD_ROWS, false, rng);
        let mut head_fid = vec![0.0f32; 4 * STRIATUM_DIM];
        rng.fill_normal(&mut head_fid, 1.0 / (STRIATUM_DIM as f32).sqrt());

        Self {
            w_in_lift,
            w_x,
            w_yz_think,
            w_yz_commit,
            layers,
            alpha_carry: [0.35, 0.35],
            slot_role_emb,
            y_init,
            z_init,
            null_span: vec![0.0f32; STRIATUM_DIM],
            head_opcode,
            head_arg_src,
            head_fid,
            head_fid_bias: [0.0; 4],
            head_q_halt: vec![0.0f32; STRIATUM_DIM + 1],
        }
    }

    fn set_qat(&mut self, qat: bool) {
        self.w_in_lift.qat_mode = if qat {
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
        self.head_opcode.qat_mode = if qat {
            LinearQatMode::S2Fixed127Q8
        } else {
            LinearQatMode::None
        };
        self.head_arg_src.qat_mode = if qat {
            LinearQatMode::S2Fixed127Q8
        } else {
            LinearQatMode::None
        };
    }

    fn init_carry_for_mode(&self, backend: &FoundryBackend, mode_id: u8) -> (Vec<f32>, Vec<f32>) {
        let m = (mode_id as usize).min(1);
        let s2 = S2TripletNormBlock::new(STRIATUM_SPINS, 1e-8);
        let mut cache = s2.new_cache(STRIATUM_SLOTS);
        let mut y = vec![0.0f32; CANVAS_FLOATS];
        let mut z = vec![0.0f32; CANVAS_FLOATS];
        s2.forward(
            backend,
            &TensorView::new(
                &self.y_init[m * CANVAS_FLOATS..(m + 1) * CANVAS_FLOATS],
                STRIATUM_SLOTS,
                STRIATUM_DIM,
            ),
            &mut TensorMut::new(&mut y, STRIATUM_SLOTS, STRIATUM_DIM),
            &mut cache,
        );
        s2.forward(
            backend,
            &TensorView::new(
                &self.z_init[m * CANVAS_FLOATS..(m + 1) * CANVAS_FLOATS],
                STRIATUM_SLOTS,
                STRIATUM_DIM,
            ),
            &mut TensorMut::new(&mut z, STRIATUM_SLOTS, STRIATUM_DIM),
            &mut cache,
        );
        (y, z)
    }

    fn ema_update_from(&mut self, src: &Self, decay: f32) {
        let blend = |dst: &mut [f32], s: &[f32]| {
            let one_m = 1.0 - decay;
            for (d, &sv) in dst.iter_mut().zip(s.iter()) {
                *d = decay * (*d) + one_m * sv;
            }
        };
        blend(&mut self.w_in_lift.weight, &src.w_in_lift.weight);
        blend(&mut self.w_x.weight, &src.w_x.weight);
        blend(&mut self.w_yz_think.weight, &src.w_yz_think.weight);
        blend(
            self.w_yz_think.bias.as_mut().unwrap(),
            src.w_yz_think.bias.as_ref().unwrap(),
        );
        blend(&mut self.w_yz_commit.weight, &src.w_yz_commit.weight);
        blend(
            self.w_yz_commit.bias.as_mut().unwrap(),
            src.w_yz_commit.bias.as_ref().unwrap(),
        );
        for l in 0..STRIATUM_LAYERS {
            blend(&mut self.layers[l].slot_gate, &src.layers[l].slot_gate);
            blend(&mut self.layers[l].slot_up, &src.layers[l].slot_up);
            blend(&mut self.layers[l].slot_down, &src.layers[l].slot_down);
            blend(
                &mut self.layers[l].w_gate_up.weight,
                &src.layers[l].w_gate_up.weight,
            );
            blend(
                &mut self.layers[l].w_down.weight,
                &src.layers[l].w_down.weight,
            );
        }
        blend(&mut self.alpha_carry, &src.alpha_carry);
        blend(&mut self.slot_role_emb, &src.slot_role_emb);
        blend(&mut self.y_init, &src.y_init);
        blend(&mut self.z_init, &src.z_init);
        blend(&mut self.null_span, &src.null_span);
        blend(&mut self.head_opcode.weight, &src.head_opcode.weight);
        blend(&mut self.head_arg_src.weight, &src.head_arg_src.weight);
        blend(&mut self.head_fid, &src.head_fid);
        blend(&mut self.head_fid_bias, &src.head_fid_bias);
        blend(&mut self.head_q_halt, &src.head_q_halt);
    }

    fn export_tensors(&self, glial_mu: f32, glial_sigma: f32) -> Vec<ExportTensor> {
        let mut out = vec![
            ExportTensor::new(
                "w_in_lift",
                vec![STRIATUM_DIM, STRIATUM_DIM],
                self.w_in_lift.weight.clone(),
            ),
            ExportTensor::new(
                "w_x",
                vec![STRIATUM_DIM, STRIATUM_DIM],
                self.w_x.weight.clone(),
            ),
            ExportTensor::new(
                "w_yz_think",
                vec![STRIATUM_DIM, STRIATUM_YZ_DIM],
                self.w_yz_think.weight.clone(),
            ),
            ExportTensor::new(
                "b_think",
                vec![STRIATUM_DIM],
                self.w_yz_think.bias.clone().unwrap(),
            ),
            ExportTensor::new(
                "w_yz_commit",
                vec![STRIATUM_DIM, STRIATUM_YZ_DIM],
                self.w_yz_commit.weight.clone(),
            ),
            ExportTensor::new(
                "b_commit",
                vec![STRIATUM_DIM],
                self.w_yz_commit.bias.clone().unwrap(),
            ),
            ExportTensor::new("alpha_carry", vec![2], self.alpha_carry.to_vec()),
            ExportTensor::new(
                "slot_role_emb",
                vec![2, STRIATUM_SLOTS, STRIATUM_DIM],
                self.slot_role_emb.clone(),
            ),
            ExportTensor::new(
                "y_init",
                vec![2, STRIATUM_SLOTS, STRIATUM_DIM],
                self.y_init.clone(),
            ),
            ExportTensor::new(
                "z_init",
                vec![2, STRIATUM_SLOTS, STRIATUM_DIM],
                self.z_init.clone(),
            ),
            ExportTensor::new("null_span", vec![STRIATUM_DIM], self.null_span.clone()),
        ];
        for (l, layer) in self.layers.iter().enumerate() {
            out.push(ExportTensor::new(
                format!("layers.{l}.slot_gate"),
                vec![STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS],
                layer.slot_gate.clone(),
            ));
            out.push(ExportTensor::new(
                format!("layers.{l}.slot_up"),
                vec![STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS],
                layer.slot_up.clone(),
            ));
            out.push(ExportTensor::new(
                format!("layers.{l}.slot_down"),
                vec![STRIATUM_SLOTS, STRIATUM_SLOT_MIX_DIM],
                layer.slot_down.clone(),
            ));
            out.push(ExportTensor::new(
                format!("layers.{l}.w_gate_up"),
                vec![STRIATUM_GATE_UP_DIM, STRIATUM_DIM],
                layer.w_gate_up.weight.clone(),
            ));
            out.push(ExportTensor::new(
                format!("layers.{l}.w_down"),
                vec![STRIATUM_DIM, STRIATUM_FF_DIM],
                layer.w_down.weight.clone(),
            ));
        }
        out.push(ExportTensor::new(
            "head_opcode",
            vec![STRIATUM_OPCODE_HEAD_ROWS, STRIATUM_DIM],
            self.head_opcode.weight.clone(),
        ));
        out.push(ExportTensor::new(
            "head_arg_src",
            vec![STRIATUM_ARG_HEAD_ROWS, STRIATUM_DIM],
            self.head_arg_src.weight.clone(),
        ));
        out.push(ExportTensor::new(
            "head_fid",
            vec![4, STRIATUM_DIM],
            self.head_fid.clone(),
        ));
        out.push(ExportTensor::new(
            "head_fid_bias",
            vec![4],
            self.head_fid_bias.to_vec(),
        ));
        out.push(ExportTensor::new(
            "head_q_halt",
            vec![STRIATUM_DIM + 1],
            self.head_q_halt.clone(),
        ));
        out.push(ExportTensor::new(
            "glial_calib",
            vec![2],
            vec![glial_mu, glial_sigma.max(1e-4)],
        ));
        out
    }
}

fn build_striatum_hybrid_optimizer() -> HybridOptimizer {
    // Strict `MSG-047` §2 routing:
    // - `Muon`: internal 2D transformation matrices with `min(rows, cols) >= 16` (`w_in_lift`, `w_x`,
    //   `w_yz_think`, `w_yz_commit`, `layers.{0,1}.{slot_gate,slot_up,slot_down,w_gate_up,w_down}`).
    // - `f64`-clipped `AdamW`: `head_opcode`, `head_arg_src`, `head_fid`, `head_fid_bias`, `head_q_halt`,
    //   `slot_role_emb`, `y_init`, `z_init`, `null_span`, `b_think`, `b_commit`, `alpha_carry`!
    let specs = vec![
        HybridParamSpec::internal_2d("w_in_lift", STRIATUM_DIM, STRIATUM_DIM),
        HybridParamSpec::internal_2d("w_x", STRIATUM_DIM, STRIATUM_DIM),
        HybridParamSpec::internal_2d("w_yz_think", STRIATUM_DIM, STRIATUM_YZ_DIM),
        HybridParamSpec::vector_or_tap("b_think", STRIATUM_DIM, false),
        HybridParamSpec::internal_2d("w_yz_commit", STRIATUM_DIM, STRIATUM_YZ_DIM),
        HybridParamSpec::vector_or_tap("b_commit", STRIATUM_DIM, false),
        HybridParamSpec::internal_2d("layers.0.slot_gate", STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS),
        HybridParamSpec::internal_2d("layers.0.slot_up", STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS),
        HybridParamSpec::internal_2d("layers.0.slot_down", STRIATUM_SLOTS, STRIATUM_SLOT_MIX_DIM),
        HybridParamSpec::internal_2d("layers.0.w_gate_up", STRIATUM_GATE_UP_DIM, STRIATUM_DIM),
        HybridParamSpec::internal_2d("layers.0.w_down", STRIATUM_DIM, STRIATUM_FF_DIM),
        HybridParamSpec::internal_2d("layers.1.slot_gate", STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS),
        HybridParamSpec::internal_2d("layers.1.slot_up", STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS),
        HybridParamSpec::internal_2d("layers.1.slot_down", STRIATUM_SLOTS, STRIATUM_SLOT_MIX_DIM),
        HybridParamSpec::internal_2d("layers.1.w_gate_up", STRIATUM_GATE_UP_DIM, STRIATUM_DIM),
        HybridParamSpec::internal_2d("layers.1.w_down", STRIATUM_DIM, STRIATUM_FF_DIM),
        HybridParamSpec::vector_or_tap("alpha_carry", 2, false),
        HybridParamSpec::readout_or_embed("slot_role_emb", 2 * CANVAS_FLOATS, false),
        HybridParamSpec::readout_or_embed("y_init", 2 * CANVAS_FLOATS, false),
        HybridParamSpec::readout_or_embed("z_init", 2 * CANVAS_FLOATS, false),
        HybridParamSpec::vector_or_tap("null_span", STRIATUM_DIM, false),
        HybridParamSpec::readout_or_embed(
            "head_opcode",
            STRIATUM_OPCODE_HEAD_ROWS * STRIATUM_DIM,
            true,
        ),
        HybridParamSpec::readout_or_embed(
            "head_arg_src",
            STRIATUM_ARG_HEAD_ROWS * STRIATUM_DIM,
            true,
        ),
        HybridParamSpec::vector_or_tap("head_fid", 4 * STRIATUM_DIM, true),
        HybridParamSpec::vector_or_tap("head_fid_bias", 4, false),
        HybridParamSpec::vector_or_tap("head_q_halt", STRIATUM_DIM + 1, false),
    ];
    let muon_cfg = MuonConfig {
        momentum: 0.95,
        weight_decay: 0.05,
        ns_steps: 5,
        scale_mode: MuonScaleMode::RmsMatched,
    };
    let adamw_cfg = AdamWConfig {
        beta1: 0.9,
        beta2: 0.95,
        eps: 1e-8,
        weight_decay: 0.05,
    };
    HybridOptimizer::new(specs, muon_cfg, adamw_cfg, 1.0)
}

#[derive(Default)]
struct LayerGrads {
    slot_gate: Vec<f32>,
    slot_up: Vec<f32>,
    slot_down: Vec<f32>,
    w_gate_up: Vec<f32>,
    w_down: Vec<f32>,
}

struct StriatumGrads {
    w_in_lift: Vec<f32>,
    w_x: Vec<f32>,
    w_yz_think: Vec<f32>,  // weight + b_think
    w_yz_commit: Vec<f32>, // weight + b_commit
    layers: [LayerGrads; STRIATUM_LAYERS],
    alpha_carry: [f32; 2],
    slot_role_emb: Vec<f32>,
    y_init: Vec<f32>,
    z_init: Vec<f32>,
    null_span: Vec<f32>,
    head_opcode: Vec<f32>,
    head_arg_src: Vec<f32>,
    head_fid: Vec<f32>,
    head_fid_bias: [f32; 4],
    head_q_halt: Vec<f32>,
}

impl StriatumGrads {
    fn new(m: &TrainableStriatumTrm) -> Self {
        let mk_layer = |l: &TrainableStriatumLayer| LayerGrads {
            slot_gate: vec![0.0; l.slot_gate.len()],
            slot_up: vec![0.0; l.slot_up.len()],
            slot_down: vec![0.0; l.slot_down.len()],
            w_gate_up: vec![0.0; l.w_gate_up.param_count()],
            w_down: vec![0.0; l.w_down.param_count()],
        };
        Self {
            w_in_lift: vec![0.0; m.w_in_lift.param_count()],
            w_x: vec![0.0; m.w_x.param_count()],
            w_yz_think: vec![0.0; m.w_yz_think.param_count()],
            w_yz_commit: vec![0.0; m.w_yz_commit.param_count()],
            layers: [mk_layer(&m.layers[0]), mk_layer(&m.layers[1])],
            alpha_carry: [0.0; 2],
            slot_role_emb: vec![0.0; 2 * CANVAS_FLOATS],
            y_init: vec![0.0; 2 * CANVAS_FLOATS],
            z_init: vec![0.0; 2 * CANVAS_FLOATS],
            null_span: vec![0.0; STRIATUM_DIM],
            head_opcode: vec![0.0; m.head_opcode.param_count()],
            head_arg_src: vec![0.0; m.head_arg_src.param_count()],
            head_fid: vec![0.0; 4 * STRIATUM_DIM],
            head_fid_bias: [0.0; 4],
            head_q_halt: vec![0.0; STRIATUM_DIM + 1],
        }
    }

    fn zero(&mut self) {
        self.w_in_lift.fill(0.0);
        self.w_x.fill(0.0);
        self.w_yz_think.fill(0.0);
        self.w_yz_commit.fill(0.0);
        for l in &mut self.layers {
            l.slot_gate.fill(0.0);
            l.slot_up.fill(0.0);
            l.slot_down.fill(0.0);
            l.w_gate_up.fill(0.0);
            l.w_down.fill(0.0);
        }
        self.alpha_carry.fill(0.0);
        self.slot_role_emb.fill(0.0);
        self.y_init.fill(0.0);
        self.z_init.fill(0.0);
        self.null_span.fill(0.0);
        self.head_opcode.fill(0.0);
        self.head_arg_src.fill(0.0);
        self.head_fid.fill(0.0);
        self.head_fid_bias.fill(0.0);
        self.head_q_halt.fill(0.0);
    }
}

struct LayerCallTape {
    rms_cache: RmsNormCache,
    h_norm: Vec<f32>,
    g_slot: Vec<f32>,   // [B * 32 * 384]
    u_slot: Vec<f32>,   // [B * 32 * 384]
    mid_slot: Vec<f32>, // [B * 32 * 384]
    s2_cache: S2TripletNormCache,
    gu_cache: LinearCache,
    swiglu_cache: SwiGluCache,
    dn_cache: LinearCache,
}

impl LayerCallTape {
    fn new(
        max_b: usize,
        l: &TrainableStriatumLayer,
        rms: &RmsNormBlock,
        s2: &S2TripletNormBlock,
        sw: &SwiGluBlock,
    ) -> Self {
        let rows = max_b * STRIATUM_SLOTS;
        Self {
            rms_cache: rms.new_cache(rows),
            h_norm: Vec::with_capacity(rows * STRIATUM_DIM),
            g_slot: Vec::with_capacity(max_b * STRIATUM_SLOT_MIX_DIM * STRIATUM_DIM),
            u_slot: Vec::with_capacity(max_b * STRIATUM_SLOT_MIX_DIM * STRIATUM_DIM),
            mid_slot: Vec::with_capacity(max_b * STRIATUM_SLOT_MIX_DIM * STRIATUM_DIM),
            s2_cache: s2.new_cache(rows),
            gu_cache: l.w_gate_up.new_cache(rows),
            swiglu_cache: sw.new_cache(rows),
            dn_cache: l.w_down.new_cache(rows),
        }
    }
}

struct RecursiveStepTape {
    is_think: bool,
    prev_carry: Vec<f32>,
    yz_cache: LinearCache,
    layer_tapes: [LayerCallTape; STRIATUM_LAYERS],
    carry_s2_cache: S2TripletNormCache,
}

impl RecursiveStepTape {
    fn new(
        max_b: usize,
        is_think: bool,
        m: &TrainableStriatumTrm,
        rms: &RmsNormBlock,
        s2: &S2TripletNormBlock,
        sw: &SwiGluBlock,
    ) -> Self {
        let rows = max_b * STRIATUM_SLOTS;
        let yz_cache = if is_think {
            m.w_yz_think.new_cache(rows)
        } else {
            m.w_yz_commit.new_cache(rows)
        };
        Self {
            is_think,
            prev_carry: Vec::with_capacity(rows * STRIATUM_DIM),
            yz_cache,
            layer_tapes: [
                LayerCallTape::new(max_b, &m.layers[0], rms, s2, sw),
                LayerCallTape::new(max_b, &m.layers[1], rms, s2, sw),
            ],
            carry_s2_cache: s2.new_cache(rows),
        }
    }
}

#[inline]
fn silu_f32(g: f32) -> (f32, f32) {
    let gf = g as f64;
    let sig = 1.0 / (1.0 + (-gf).exp());
    ((gf * sig) as f32, (sig * (1.0 + gf * (1.0 - sig))) as f32)
}

fn fill_null_spans(
    raw_x: &[f32],
    mode_id: u8,
    span_cite_mask: u8,
    null_span: &[f32],
    dst: &mut [f32],
    empty_slot_flags: &mut [bool; STRIATUM_SLOTS],
) {
    dst.copy_from_slice(raw_x);
    empty_slot_flags.fill(false);
    if mode_id == 0 {
        for sp_k in 0..4 {
            if ((span_cite_mask >> sp_k) & 1) == 0 {
                let s = 1 + sp_k;
                empty_slot_flags[s] = true;
                dst[s * STRIATUM_DIM..(s + 1) * STRIATUM_DIM].copy_from_slice(null_span);
            }
        }
    } else {
        for c_k in 0..8 {
            if ((span_cite_mask >> c_k) & 1) == 0 {
                let s = 1 + c_k;
                empty_slot_flags[s] = true;
                dst[s * STRIATUM_DIM..(s + 1) * STRIATUM_DIM].copy_from_slice(null_span);
            }
        }
    }
}

/// Forward one `net_think` (`x_proj = Some(...)`) or `net_commit` (`x_proj = None`) recursive step.
#[allow(clippy::too_many_arguments)]
fn forward_recursive_step(
    backend: &FoundryBackend,
    model: &TrainableStriatumTrm,
    rms_blk: &RmsNormBlock,
    s2_blk: &S2TripletNormBlock,
    swiglu_blk: &SwiGluBlock,
    b: usize,
    x_proj: Option<&[f32]>,
    y_cur: &[f32],
    z_cur: &[f32],
    tape: &mut RecursiveStepTape,
    out_state: &mut [f32],
    out_glial: &mut [f32],
) {
    let rows = b * STRIATUM_SLOTS;
    let mut yz_cat = vec![0.0f32; rows * STRIATUM_YZ_DIM];
    for r in 0..rows {
        let dst = &mut yz_cat[r * STRIATUM_YZ_DIM..(r + 1) * STRIATUM_YZ_DIM];
        dst[..STRIATUM_DIM].copy_from_slice(&y_cur[r * STRIATUM_DIM..(r + 1) * STRIATUM_DIM]);
        dst[STRIATUM_DIM..].copy_from_slice(&z_cur[r * STRIATUM_DIM..(r + 1) * STRIATUM_DIM]);
    }

    let mut h = vec![0.0f32; rows * STRIATUM_DIM];
    let (prev, alpha) = if let Some(xp) = x_proj {
        model.w_yz_think.forward(
            backend,
            &TensorView::new(&yz_cat, rows, STRIATUM_YZ_DIM),
            &mut TensorMut::new(&mut h, rows, STRIATUM_DIM),
            &mut tape.yz_cache,
        );
        for i in 0..h.len() {
            h[i] += xp[i];
        }
        (z_cur, model.alpha_carry[0])
    } else {
        model.w_yz_commit.forward(
            backend,
            &TensorView::new(&yz_cat, rows, STRIATUM_YZ_DIM),
            &mut TensorMut::new(&mut h, rows, STRIATUM_DIM),
            &mut tape.yz_cache,
        );
        (y_cur, model.alpha_carry[1])
    };
    tape.prev_carry.resize(prev.len(), 0.0);
    tape.prev_carry.copy_from_slice(prev);

    let slot_mix_floats = STRIATUM_SLOT_MIX_DIM * STRIATUM_DIM;
    let mut h_s2 = vec![0.0f32; rows * STRIATUM_DIM];
    let mut gu = vec![0.0f32; rows * STRIATUM_GATE_UP_DIM];
    let mut ff_mid = vec![0.0f32; rows * STRIATUM_FF_DIM];
    let mut ff_out = vec![0.0f32; rows * STRIATUM_DIM];

    for l in 0..STRIATUM_LAYERS {
        let lt = &mut tape.layer_tapes[l];
        let layer = &model.layers[l];

        lt.h_norm.resize(rows * STRIATUM_DIM, 0.0);
        rms_blk.forward(
            backend,
            &TensorView::new(&h, rows, STRIATUM_DIM),
            &mut TensorMut::new(&mut lt.h_norm, rows, STRIATUM_DIM),
            &mut lt.rms_cache,
        );

        lt.g_slot.resize(b * slot_mix_floats, 0.0);
        lt.u_slot.resize(b * slot_mix_floats, 0.0);
        lt.mid_slot.resize(b * slot_mix_floats, 0.0);
        for bi in 0..b {
            let hn_b = &lt.h_norm[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            let gs_b = &mut lt.g_slot[bi * slot_mix_floats..(bi + 1) * slot_mix_floats];
            let us_b = &mut lt.u_slot[bi * slot_mix_floats..(bi + 1) * slot_mix_floats];
            let ms_b = &mut lt.mid_slot[bi * slot_mix_floats..(bi + 1) * slot_mix_floats];

            backend.gemm_nn(
                &layer.slot_gate,
                hn_b,
                STRIATUM_SLOT_MIX_DIM,
                STRIATUM_SLOTS,
                STRIATUM_DIM,
                0.0,
                gs_b,
            );
            backend.gemm_nn(
                &layer.slot_up,
                hn_b,
                STRIATUM_SLOT_MIX_DIM,
                STRIATUM_SLOTS,
                STRIATUM_DIM,
                0.0,
                us_b,
            );
            for i in 0..slot_mix_floats {
                let (silu, _) = silu_f32(gs_b[i]);
                ms_b[i] = silu * us_b[i];
            }
            let h_b = &mut h[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            backend.gemm_nn(
                &layer.slot_down,
                ms_b,
                STRIATUM_SLOTS,
                STRIATUM_SLOT_MIX_DIM,
                STRIATUM_DIM,
                1.0,
                h_b,
            );
        }

        s2_blk.forward(
            backend,
            &TensorView::new(&h, rows, STRIATUM_DIM),
            &mut TensorMut::new(&mut h_s2, rows, STRIATUM_DIM),
            &mut lt.s2_cache,
        );
        layer.w_gate_up.forward(
            backend,
            &TensorView::new(&h_s2, rows, STRIATUM_DIM),
            &mut TensorMut::new(&mut gu, rows, STRIATUM_GATE_UP_DIM),
            &mut lt.gu_cache,
        );
        swiglu_blk.forward(
            backend,
            &TensorView::new(&gu, rows, STRIATUM_GATE_UP_DIM),
            &mut TensorMut::new(&mut ff_mid, rows, STRIATUM_FF_DIM),
            &mut lt.swiglu_cache,
        );
        layer.w_down.forward(
            backend,
            &TensorView::new(&ff_mid, rows, STRIATUM_FF_DIM),
            &mut TensorMut::new(&mut ff_out, rows, STRIATUM_DIM),
            &mut lt.dn_cache,
        );
        for i in 0..h.len() {
            h[i] += ff_out[i];
        }
    }

    for i in 0..h.len() {
        h[i] += alpha * prev[i];
    }
    for (bi, g_slot) in out_glial.iter_mut().enumerate().take(b) {
        let canvas = &h[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
        let mut t_sum = 0.0f32;
        for tri in canvas.as_chunks::<3>().0.iter() {
            t_sum += (tri[0] * tri[0] + tri[1] * tri[1] + tri[2] * tri[2]).sqrt();
        }
        *g_slot = t_sum / ((STRIATUM_SLOTS * STRIATUM_SPINS) as f32);
    }

    s2_blk.forward(
        backend,
        &TensorView::new(&h, rows, STRIATUM_DIM),
        &mut TensorMut::new(out_state, rows, STRIATUM_DIM),
        &mut tape.carry_s2_cache,
    );
}

/// Backward one `net_think` or `net_commit` recursive step.
#[allow(clippy::too_many_arguments)]
fn backward_recursive_step(
    backend: &FoundryBackend,
    model: &TrainableStriatumTrm,
    rms_blk: &RmsNormBlock,
    s2_blk: &S2TripletNormBlock,
    swiglu_blk: &SwiGluBlock,
    b: usize,
    d_out_state: &[f32],
    tape: &RecursiveStepTape,
    grads: &mut StriatumGrads,
    dx_proj_accum: &mut [f32],
    dy_accum: &mut [f32],
    dz_accum: &mut [f32],
) {
    let rows = b * STRIATUM_SLOTS;
    let mut dh = vec![0.0f32; rows * STRIATUM_DIM];
    s2_blk.backward(
        backend,
        &TensorView::new(d_out_state, rows, STRIATUM_DIM),
        &tape.carry_s2_cache,
        &mut ParamGradSlice::empty(),
        &mut TensorMut::new(&mut dh, rows, STRIATUM_DIM),
    );

    let alpha_idx = if tape.is_think { 0 } else { 1 };
    let alpha = model.alpha_carry[alpha_idx];
    let mut d_alpha = 0.0f64;
    for i in 0..dh.len() {
        d_alpha += (dh[i] as f64) * (tape.prev_carry[i] as f64);
        if tape.is_think {
            dz_accum[i] += alpha * dh[i];
        } else {
            dy_accum[i] += alpha * dh[i];
        }
    }
    grads.alpha_carry[alpha_idx] += d_alpha as f32;

    let slot_mix_floats = STRIATUM_SLOT_MIX_DIM * STRIATUM_DIM;
    let mut d_ff_mid = vec![0.0f32; rows * STRIATUM_FF_DIM];
    let mut d_gu = vec![0.0f32; rows * STRIATUM_GATE_UP_DIM];
    let mut dh_s2 = vec![0.0f32; rows * STRIATUM_DIM];
    let mut dh_from_s2 = vec![0.0f32; rows * STRIATUM_DIM];
    let mut d_mid_slot = vec![0.0f32; slot_mix_floats];
    let mut dg_slot = vec![0.0f32; slot_mix_floats];
    let mut du_slot = vec![0.0f32; slot_mix_floats];
    let mut dh_norm = vec![0.0f32; rows * STRIATUM_DIM];
    let mut dh_from_rms = vec![0.0f32; rows * STRIATUM_DIM];
    let mut dummy_rms_w = [0.0f32; STRIATUM_DIM];

    for l in (0..STRIATUM_LAYERS).rev() {
        let lt = &tape.layer_tapes[l];
        let layer = &model.layers[l];
        let lg = &mut grads.layers[l];

        // Channel SwiGLU FFN backward
        layer.w_down.backward(
            backend,
            &TensorView::new(&dh, rows, STRIATUM_DIM),
            &lt.dn_cache,
            &mut ParamGradSlice::new(&mut lg.w_down),
            &mut TensorMut::new(&mut d_ff_mid, rows, STRIATUM_FF_DIM),
        );
        swiglu_blk.backward(
            backend,
            &TensorView::new(&d_ff_mid, rows, STRIATUM_FF_DIM),
            &lt.swiglu_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut d_gu, rows, STRIATUM_GATE_UP_DIM),
        );
        layer.w_gate_up.backward(
            backend,
            &TensorView::new(&d_gu, rows, STRIATUM_GATE_UP_DIM),
            &lt.gu_cache,
            &mut ParamGradSlice::new(&mut lg.w_gate_up),
            &mut TensorMut::new(&mut dh_s2, rows, STRIATUM_DIM),
        );
        s2_blk.backward(
            backend,
            &TensorView::new(&dh_s2, rows, STRIATUM_DIM),
            &lt.s2_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut dh_from_s2, rows, STRIATUM_DIM),
        );
        for i in 0..dh.len() {
            dh[i] += dh_from_s2[i];
        }

        // 16-Slot SwiGLU mixer backward
        for bi in 0..b {
            let dh_b = &dh[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            let hn_b = &lt.h_norm[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            let gs_b = &lt.g_slot[bi * slot_mix_floats..(bi + 1) * slot_mix_floats];
            let us_b = &lt.u_slot[bi * slot_mix_floats..(bi + 1) * slot_mix_floats];
            let ms_b = &lt.mid_slot[bi * slot_mix_floats..(bi + 1) * slot_mix_floats];

            backend.gemm_nt(
                dh_b,
                ms_b,
                STRIATUM_SLOTS,
                STRIATUM_SLOT_MIX_DIM,
                STRIATUM_DIM,
                1.0,
                &mut lg.slot_down,
            );
            backend.gemm_tn(
                &layer.slot_down,
                dh_b,
                STRIATUM_SLOTS,
                STRIATUM_SLOT_MIX_DIM,
                STRIATUM_DIM,
                0.0,
                &mut d_mid_slot,
            );
            for i in 0..slot_mix_floats {
                let (silu, dsilu) = silu_f32(gs_b[i]);
                dg_slot[i] = d_mid_slot[i] * us_b[i] * dsilu;
                du_slot[i] = d_mid_slot[i] * silu;
            }
            backend.gemm_nt(
                &dg_slot,
                hn_b,
                STRIATUM_SLOT_MIX_DIM,
                STRIATUM_SLOTS,
                STRIATUM_DIM,
                1.0,
                &mut lg.slot_gate,
            );
            backend.gemm_nt(
                &du_slot,
                hn_b,
                STRIATUM_SLOT_MIX_DIM,
                STRIATUM_SLOTS,
                STRIATUM_DIM,
                1.0,
                &mut lg.slot_up,
            );

            let dhn_b = &mut dh_norm[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            backend.gemm_tn(
                &layer.slot_gate,
                &dg_slot,
                STRIATUM_SLOT_MIX_DIM,
                STRIATUM_SLOTS,
                STRIATUM_DIM,
                0.0,
                dhn_b,
            );
            backend.gemm_tn(
                &layer.slot_up,
                &du_slot,
                STRIATUM_SLOT_MIX_DIM,
                STRIATUM_SLOTS,
                STRIATUM_DIM,
                1.0,
                dhn_b,
            );
        }

        dummy_rms_w.fill(0.0);
        rms_blk.backward(
            backend,
            &TensorView::new(&dh_norm, rows, STRIATUM_DIM),
            &lt.rms_cache,
            &mut ParamGradSlice::new(&mut dummy_rms_w),
            &mut TensorMut::new(&mut dh_from_rms, rows, STRIATUM_DIM),
        );
        for i in 0..dh.len() {
            dh[i] += dh_from_rms[i];
        }
    }

    let mut dyz = vec![0.0f32; rows * STRIATUM_YZ_DIM];
    if tape.is_think {
        for i in 0..dh.len() {
            dx_proj_accum[i] += dh[i];
        }
        model.w_yz_think.backward(
            backend,
            &TensorView::new(&dh, rows, STRIATUM_DIM),
            &tape.yz_cache,
            &mut ParamGradSlice::new(&mut grads.w_yz_think),
            &mut TensorMut::new(&mut dyz, rows, STRIATUM_YZ_DIM),
        );
    } else {
        model.w_yz_commit.backward(
            backend,
            &TensorView::new(&dh, rows, STRIATUM_DIM),
            &tape.yz_cache,
            &mut ParamGradSlice::new(&mut grads.w_yz_commit),
            &mut TensorMut::new(&mut dyz, rows, STRIATUM_YZ_DIM),
        );
    }

    for r in 0..rows {
        let src = &dyz[r * STRIATUM_YZ_DIM..(r + 1) * STRIATUM_YZ_DIM];
        for d in 0..STRIATUM_DIM {
            dy_accum[r * STRIATUM_DIM + d] += src[d];
            dz_accum[r * STRIATUM_DIM + d] += src[STRIATUM_DIM + d];
        }
    }
}

/// Evaluate exact Mode-A & Mode-B accuracy across `eval_rows` (`M_max = 3` segments with ACT halting)
/// and collect nominal Glial Tension samples for `glial_calib` (`Guard 3`).
fn evaluate_striatum_model(
    backend: &FoundryBackend,
    model: &mut TrainableStriatumTrm,
    grammar: &StriatumGrammarTable,
    eval_rows: &[StriatumRow],
    qat: bool,
) -> (f32, f32, f32, Vec<f32>) {
    if eval_rows.is_empty() {
        return (0.0, 0.0, 0.0, Vec::new());
    }
    model.set_qat(qat);
    let rms_blk = RmsNormBlock::new(STRIATUM_DIM, 1e-6);
    let s2_lift_blk = S2TripletNormBlock::new(STRIATUM_SPINS, STRIATUM_LIFT_EPS_SQ);
    let s2_blk = S2TripletNormBlock::new(STRIATUM_SPINS, 1e-8);
    let swiglu_blk = SwiGluBlock::new(STRIATUM_FF_DIM);

    let b = eval_rows.len();
    let rows = b * STRIATUM_SLOTS;

    let mut x_filled = vec![0.0f32; b * CANVAS_FLOATS];
    let mut empty_flags = [false; STRIATUM_SLOTS];
    for (bi, row) in eval_rows.iter().enumerate() {
        fill_null_spans(
            &row.x_canvas,
            row.mode_id,
            row.span_cite_mask,
            &model.null_span,
            &mut x_filled[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS],
            &mut empty_flags,
        );
    }

    let mut lift_cache = model.w_in_lift.new_cache(rows);
    let mut lifted = vec![0.0f32; b * CANVAS_FLOATS];
    model.w_in_lift.forward(
        backend,
        &TensorView::new(&x_filled, rows, STRIATUM_DIM),
        &mut TensorMut::new(&mut lifted, rows, STRIATUM_DIM),
        &mut lift_cache,
    );
    for (bi, row) in eval_rows.iter().enumerate() {
        let m = (row.mode_id as usize).min(1);
        let role = &model.slot_role_emb[m * CANVAS_FLOATS..(m + 1) * CANVAS_FLOATS];
        let dst = &mut lifted[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
        for i in 0..CANVAS_FLOATS {
            dst[i] += role[i];
        }
    }
    let mut s2_lift_cache = s2_lift_blk.new_cache(rows);
    let mut x_s2 = vec![0.0f32; b * CANVAS_FLOATS];
    s2_lift_blk.forward(
        backend,
        &TensorView::new(&lifted, rows, STRIATUM_DIM),
        &mut TensorMut::new(&mut x_s2, rows, STRIATUM_DIM),
        &mut s2_lift_cache,
    );
    let mut wx_cache = model.w_x.new_cache(rows);
    let mut x_proj = vec![0.0f32; b * CANVAS_FLOATS];
    model.w_x.forward(
        backend,
        &TensorView::new(&x_s2, rows, STRIATUM_DIM),
        &mut TensorMut::new(&mut x_proj, rows, STRIATUM_DIM),
        &mut wx_cache,
    );

    let (y0_a, z0_a) = model.init_carry_for_mode(backend, 0);
    let (y0_b, z0_b) = model.init_carry_for_mode(backend, 1);
    let mut y = vec![0.0f32; b * CANVAS_FLOATS];
    let mut z = vec![0.0f32; b * CANVAS_FLOATS];
    for (bi, row) in eval_rows.iter().enumerate() {
        let (sy, sz) = if row.mode_id == 0 {
            (&y0_a, &z0_a)
        } else {
            (&y0_b, &z0_b)
        };
        y[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS].copy_from_slice(sy);
        z[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS].copy_from_slice(sz);
    }

    let mut think_tape = RecursiveStepTape::new(b, true, model, &rms_blk, &s2_blk, &swiglu_blk);
    let mut commit_tape = RecursiveStepTape::new(b, false, model, &rms_blk, &s2_blk, &swiglu_blk);
    let mut next_buf = vec![0.0f32; b * CANVAS_FLOATS];
    let mut glial_buf = vec![0.0f32; b];
    let mut glial_samples = Vec::with_capacity(b * M_MAX_SEGMENTS);
    let mut halted = vec![false; b];
    let mut final_y = y.clone();

    for seg in 0..M_MAX_SEGMENTS {
        for _ in 0..4 {
            forward_recursive_step(
                backend,
                model,
                &rms_blk,
                &s2_blk,
                &swiglu_blk,
                b,
                Some(&x_proj),
                &y,
                &z,
                &mut think_tape,
                &mut next_buf,
                &mut glial_buf,
            );
            z.copy_from_slice(&next_buf);
        }
        forward_recursive_step(
            backend,
            model,
            &rms_blk,
            &s2_blk,
            &swiglu_blk,
            b,
            None,
            &y,
            &z,
            &mut commit_tape,
            &mut next_buf,
            &mut glial_buf,
        );
        y.copy_from_slice(&next_buf);

        for bi in 0..b {
            if !halted[bi] {
                final_y[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS]
                    .copy_from_slice(&y[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS]);
                glial_samples.push(glial_buf[bi]);
                let q_logit = compute_q_halt_logit(
                    &model.head_q_halt,
                    &y[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS],
                    &z[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS],
                );
                let q_prob = 1.0 / (1.0 + (-q_logit).exp());
                if q_prob >= 0.88 || seg + 1 == M_MAX_SEGMENTS {
                    halted[bi] = true;
                }
            }
        }
    }

    // Score exact Mode-A & Mode-B predictions on `final_y`
    let mut step_slots = vec![0.0f32; b * 4 * STRIATUM_DIM];
    for bi in 0..b {
        step_slots[bi * 4 * STRIATUM_DIM..(bi + 1) * 4 * STRIATUM_DIM].copy_from_slice(
            &final_y
                [bi * CANVAS_FLOATS + 12 * STRIATUM_DIM..bi * CANVAS_FLOATS + 16 * STRIATUM_DIM],
        );
    }
    let mut op_cache = model.head_opcode.new_cache(b * 4);
    let mut arg_cache = model.head_arg_src.new_cache(b * 4);
    let mut op_logits = vec![0.0f32; b * 4 * STRIATUM_OPCODE_HEAD_ROWS];
    let mut arg_logits = vec![0.0f32; b * 4 * STRIATUM_ARG_HEAD_ROWS];
    model.head_opcode.forward(
        backend,
        &TensorView::new(&step_slots, b * 4, STRIATUM_DIM),
        &mut TensorMut::new(&mut op_logits, b * 4, STRIATUM_OPCODE_HEAD_ROWS),
        &mut op_cache,
    );
    model.head_arg_src.forward(
        backend,
        &TensorView::new(&step_slots, b * 4, STRIATUM_DIM),
        &mut TensorMut::new(&mut arg_logits, b * 4, STRIATUM_ARG_HEAD_ROWS),
        &mut arg_cache,
    );

    let (mut exact_tot, mut a_tot, mut a_ok, mut b_tot, mut b_ok) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    for (bi, row) in eval_rows.iter().enumerate() {
        let is_ok = is_row_prediction_exact(
            row,
            grammar,
            &final_y[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS],
            &op_logits
                [bi * 4 * STRIATUM_OPCODE_HEAD_ROWS..(bi + 1) * 4 * STRIATUM_OPCODE_HEAD_ROWS],
            &arg_logits[bi * 4 * STRIATUM_ARG_HEAD_ROWS..(bi + 1) * 4 * STRIATUM_ARG_HEAD_ROWS],
            &model.head_fid,
            &model.head_fid_bias,
        );
        if is_ok {
            exact_tot += 1;
        }
        if row.mode_id == 0 {
            a_tot += 1;
            if is_ok {
                a_ok += 1;
            }
        } else {
            b_tot += 1;
            if is_ok {
                b_ok += 1;
            }
        }
    }

    let overall = (exact_tot as f32) / (b as f32);
    let acc_a = if a_tot > 0 {
        (a_ok as f32) / (a_tot as f32)
    } else {
        overall
    };
    let acc_b = if b_tot > 0 {
        (b_ok as f32) / (b_tot as f32)
    } else {
        overall
    };
    (overall, acc_a, acc_b, glial_samples)
}

fn compute_q_halt_logit(head_q_halt: &[f32], y_canvas: &[f32], z_canvas: &[f32]) -> f32 {
    let mut logit = head_q_halt[STRIATUM_DIM] as f64;
    for d in 0..STRIATUM_DIM {
        let mut s = 0.0f32;
        for slot in 12..16 {
            s += y_canvas[slot * STRIATUM_DIM + d] + z_canvas[slot * STRIATUM_DIM + d];
        }
        logit += (head_q_halt[d] as f64) * ((0.125 * s) as f64);
    }
    logit as f32
}

fn is_row_prediction_exact(
    row: &StriatumRow,
    grammar: &StriatumGrammarTable,
    y_canvas: &[f32],
    op_logits_4x96: &[f32],
    arg_logits_4x256: &[f32],
    head_fid: &[f32],
    head_fid_bias: &[f32; 4],
) -> bool {
    if row.mode_id == 0 {
        let mut pred_ops = [STRIATUM_OPCODE_NOP as u8; 4];
        let mut plan_halted = false;
        for s in 0..4 {
            if plan_halted {
                pred_ops[s] = STRIATUM_OPCODE_NOP as u8;
                continue;
            }
            let l_row =
                &op_logits_4x96[s * STRIATUM_OPCODE_HEAD_ROWS..(s + 1) * STRIATUM_OPCODE_HEAD_ROWS];
            let mut best_op = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for op in 0..68 {
                if s == 0 && op == STRIATUM_OPCODE_NOP {
                    continue;
                }
                if grammar.loaded && op < 67 && grammar.tool_min_verb[op] > row.verb_id {
                    continue;
                }
                if l_row[op] > best_v {
                    best_v = l_row[op];
                    best_op = op;
                }
            }
            pred_ops[s] = best_op as u8;
            if best_op == STRIATUM_OPCODE_NOP {
                plan_halted = true;
            }
        }
        if pred_ops != row.target_opcodes {
            return false;
        }

        let mut sim_reg = row.reg_mask;
        let mut prior_mem = [false; 3];
        let mut prior_ep = [false; 3];
        for s in 0..4 {
            let allow = grammar.build_arg_allow_mask(
                pred_ops[s],
                sim_reg,
                row.span_cite_mask,
                prior_mem,
                prior_ep,
            );
            let a_step =
                &arg_logits_4x256[s * STRIATUM_ARG_HEAD_ROWS..(s + 1) * STRIATUM_ARG_HEAD_ROWS];
            for p in 0..4 {
                let tgt = row.target_arg_srcs[s][p];
                if tgt == 255 {
                    continue;
                }
                let p_row = &a_step[p * STRIATUM_ARG_SRC_STRIDE
                    ..p * STRIATUM_ARG_SRC_STRIDE + STRIATUM_ACTIVE_SOURCES];
                let mut best_a = 38usize;
                let mut best_v = f32::NEG_INFINITY;
                for (a_idx, &allowed) in allow[p].iter().enumerate() {
                    if allowed && p_row[a_idx] > best_v {
                        best_v = p_row[a_idx];
                        best_a = a_idx;
                    }
                }
                if best_a as u8 != tgt {
                    return false;
                }
            }
            if s < 3 && grammar.loaded {
                let oid = (pred_ops[s] as usize).min(67);
                prior_mem[s] = grammar.tool_prod_mem[oid];
                prior_ep[s] = grammar.tool_prod_ep[oid];
                sim_reg = grammar.advance_reg_mask(sim_reg, pred_ops[s]);
            }
        }
        true
    } else {
        // Mode B (`FidGate`)
        let s12 = &y_canvas[12 * STRIATUM_DIM..13 * STRIATUM_DIM];
        let mut abs_logit = head_fid_bias[0];
        for d in 0..STRIATUM_DIM {
            abs_logit += head_fid[d] * s12[d];
        }
        let pred_abs = abs_logit >= 0.0;
        let tgt_abs = row.target_fid[0] == 1;
        if pred_abs != tgt_abs {
            return false;
        }
        if tgt_abs {
            return true;
        }

        let mut cite_logits = [f32::NEG_INFINITY; 8];
        let mut pred_sup = [false; 8];
        let mut any_valid = false;
        let mut any_pos = false;
        for c in 0..8 {
            if row.target_fid[1 + c] != 255 {
                any_valid = true;
                let sc = &y_canvas[(1 + c) * STRIATUM_DIM..(2 + c) * STRIATUM_DIM];
                let mut lg = head_fid_bias[1];
                for d in 0..STRIATUM_DIM {
                    lg += head_fid[STRIATUM_DIM + d] * sc[d];
                }
                cite_logits[c] = lg;
                if lg >= 0.0 {
                    pred_sup[c] = true;
                    any_pos = true;
                }
            }
        }
        if !any_pos && any_valid {
            let mut top_c = 0usize;
            let mut top_v = f32::NEG_INFINITY;
            for (c, &lg) in cite_logits.iter().enumerate() {
                if lg > top_v {
                    top_v = lg;
                    top_c = c;
                }
            }
            pred_sup[top_c] = true;
        }
        for c in 0..8 {
            if row.target_fid[1 + c] != 255 && pred_sup[c] != (row.target_fid[1 + c] == 1) {
                return false;
            }
        }
        true
    }
}

/// Run the full pure-Rust `striatum-trm` `M_max = 3` Deep-Supervision training + `W8A8` QAT + export + live `StriatumTrm` verification.
pub fn run_train_striatum_trm(cfg: &StriatumTrainConfig) -> Result<StriatumTrainReport, String> {
    let t0 = Instant::now();
    let backend = FoundryBackend::auto_detect();
    let (train_rows, eval_rows, grammar) = load_striatum_datasets(cfg)?;
    assert!(!train_rows.is_empty());

    let b = cfg.batch_size.max(1).min(train_rows.len());
    let total_steps = cfg.steps.max(1);
    let qat_start = (total_steps * 60) / 100;

    println!(
        "[cerebro-foundry train-striatum-trm] device={:?} simd={:?} | train={} eval={} grammar={} steps={} B={b}",
        backend.device(),
        backend.simd(),
        train_rows.len(),
        eval_rows.len(),
        grammar.loaded,
        total_steps
    );

    let mut rng = FoundryRng::new(cfg.seed);
    let mut model = TrainableStriatumTrm::new(&mut rng);
    let mut ema_model = model.clone();
    let mut grads = StriatumGrads::new(&model);
    let mut opt = build_striatum_hybrid_optimizer();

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

    let (initial_eval_exact_acc, _, _, _) =
        evaluate_striatum_model(&backend, &mut model, &grammar, &eval_rows, false);

    let rms_blk = RmsNormBlock::new(STRIATUM_DIM, 1e-6);
    let s2_lift_blk = S2TripletNormBlock::new(STRIATUM_SPINS, STRIATUM_LIFT_EPS_SQ);
    let s2_blk = S2TripletNormBlock::new(STRIATUM_SPINS, 1e-8);
    let swiglu_blk = SwiGluBlock::new(STRIATUM_FF_DIM);
    let sched = CosineLrSchedule::new(cfg.lr, 0.10, (total_steps / 15).clamp(1, 200), total_steps);

    // Initialize rolling asynchronous `M_max = 3` deep-supervision carry pool (`B` active trajectories)
    let mut cursor_perm: Vec<usize> = (0..train_rows.len()).collect();
    shuffle_usize(&mut cursor_perm, &mut rng);
    let mut cursor_pos = 0usize;
    let next_row_idx = |perm: &mut Vec<usize>, pos: &mut usize, r: &mut FoundryRng| -> usize {
        if *pos >= perm.len() {
            shuffle_usize(perm, r);
            *pos = 0;
        }
        let id = perm[*pos];
        *pos += 1;
        id
    };

    let (init_y_a, init_z_a) = model.init_carry_for_mode(&backend, 0);
    let (init_y_b, init_z_b) = model.init_carry_for_mode(&backend, 1);
    let mut pool_row_ids: Vec<usize> = (0..b)
        .map(|_| next_row_idx(&mut cursor_perm, &mut cursor_pos, &mut rng))
        .collect();
    let mut seg_idx = vec![0usize; b];
    let mut settle_rem = vec![0usize; b];
    let mut settled_armed = vec![false; b];
    let mut y_pool = vec![0.0f32; b * CANVAS_FLOATS];
    let mut z_pool = vec![0.0f32; b * CANVAS_FLOATS];
    for bi in 0..b {
        let m = train_rows[pool_row_ids[bi]].mode_id;
        let (sy, sz) = if m == 0 {
            (&init_y_a, &init_z_a)
        } else {
            (&init_y_b, &init_z_b)
        };
        y_pool[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS].copy_from_slice(sy);
        z_pool[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS].copy_from_slice(sz);
    }

    let rows = b * STRIATUM_SLOTS;
    let mut ng_think_tape = RecursiveStepTape::new(b, true, &model, &rms_blk, &s2_blk, &swiglu_blk);
    let mut ng_commit_tape =
        RecursiveStepTape::new(b, false, &model, &rms_blk, &s2_blk, &swiglu_blk);
    let mut think_tapes: Vec<RecursiveStepTape> = (0..4)
        .map(|_| RecursiveStepTape::new(b, true, &model, &rms_blk, &s2_blk, &swiglu_blk))
        .collect();
    let mut commit_tape = RecursiveStepTape::new(b, false, &model, &rms_blk, &s2_blk, &swiglu_blk);

    let mut lift_cache = model.w_in_lift.new_cache(rows);
    let mut s2_lift_cache = s2_lift_blk.new_cache(rows);
    let mut wx_cache = model.w_x.new_cache(rows);
    let mut op_cache = model.head_opcode.new_cache(b * 4);
    let mut arg_cache = model.head_arg_src.new_cache(b * 4);

    let mut x_filled = vec![0.0f32; b * CANVAS_FLOATS];
    let mut empty_flags = vec![[false; STRIATUM_SLOTS]; b];
    let mut lifted = vec![0.0f32; b * CANVAS_FLOATS];
    let mut x_s2 = vec![0.0f32; b * CANVAS_FLOATS];
    let mut x_proj = vec![0.0f32; b * CANVAS_FLOATS];
    let mut y_cur = vec![0.0f32; b * CANVAS_FLOATS];
    let mut z_cur = vec![0.0f32; b * CANVAS_FLOATS];
    let mut z_states: Vec<Vec<f32>> = (0..5).map(|_| vec![0.0f32; b * CANVAS_FLOATS]).collect();
    let mut next_buf = vec![0.0f32; b * CANVAS_FLOATS];
    let mut glial_buf = vec![0.0f32; b];

    for step in 0..total_steps {
        let qat = step >= qat_start;
        model.set_qat(qat);
        grads.zero();

        // 1. Project input canvas `raw_x -> w_in_lift + slot_role_emb -> S2(0.05^2) -> w_x`
        for bi in 0..b {
            let row = &train_rows[pool_row_ids[bi]];
            fill_null_spans(
                &row.x_canvas,
                row.mode_id,
                row.span_cite_mask,
                &model.null_span,
                &mut x_filled[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS],
                &mut empty_flags[bi],
            );
        }
        model.w_in_lift.forward(
            &backend,
            &TensorView::new(&x_filled, rows, STRIATUM_DIM),
            &mut TensorMut::new(&mut lifted, rows, STRIATUM_DIM),
            &mut lift_cache,
        );
        for bi in 0..b {
            let m = (train_rows[pool_row_ids[bi]].mode_id as usize).min(1);
            let role = &model.slot_role_emb[m * CANVAS_FLOATS..(m + 1) * CANVAS_FLOATS];
            let dst = &mut lifted[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            for i in 0..CANVAS_FLOATS {
                dst[i] += role[i];
            }
        }
        s2_lift_blk.forward(
            &backend,
            &TensorView::new(&lifted, rows, STRIATUM_DIM),
            &mut TensorMut::new(&mut x_s2, rows, STRIATUM_DIM),
            &mut s2_lift_cache,
        );
        model.w_x.forward(
            &backend,
            &TensorView::new(&x_s2, rows, STRIATUM_DIM),
            &mut TensorMut::new(&mut x_proj, rows, STRIATUM_DIM),
            &mut wx_cache,
        );

        // 2. `T - 1 = 2` no-grad recursive warmup cycles (+ 15% draft corruption on `seg_idx == 1`)
        y_cur.copy_from_slice(&y_pool);
        z_cur.copy_from_slice(&z_pool);
        for bi in 0..b {
            if seg_idx[bi] == 1 && rng.uniform_f32(0.0, 1.0) < 0.15 {
                let mut noise = vec![0.0f32; CANVAS_FLOATS];
                rng.fill_normal(&mut noise, 1.0);
                let mut nc = s2_blk.new_cache(STRIATUM_SLOTS);
                s2_blk.forward(
                    &backend,
                    &TensorView::new(&noise, STRIATUM_SLOTS, STRIATUM_DIM),
                    &mut TensorMut::new(
                        &mut y_cur[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS],
                        STRIATUM_SLOTS,
                        STRIATUM_DIM,
                    ),
                    &mut nc,
                );
            }
        }
        for _cycle in 0..2 {
            for _k in 0..4 {
                forward_recursive_step(
                    &backend,
                    &model,
                    &rms_blk,
                    &s2_blk,
                    &swiglu_blk,
                    b,
                    Some(&x_proj),
                    &y_cur,
                    &z_cur,
                    &mut ng_think_tape,
                    &mut next_buf,
                    &mut glial_buf,
                );
                z_cur.copy_from_slice(&next_buf);
            }
            forward_recursive_step(
                &backend,
                &model,
                &rms_blk,
                &s2_blk,
                &swiglu_blk,
                b,
                None,
                &y_cur,
                &z_cur,
                &mut ng_commit_tape,
                &mut next_buf,
                &mut glial_buf,
            );
            y_cur.copy_from_slice(&next_buf);
        }

        // 3. Final cycle WITH full autograd through `4` `net_think` + `1` `net_commit` (10 effective layers!)
        let y_in = y_cur.clone();
        z_states[0].copy_from_slice(&z_cur);
        for k in 0..4 {
            let (left, right) = z_states.split_at_mut(k + 1);
            let z_prev = &left[k];
            let z_next = &mut right[0];
            forward_recursive_step(
                &backend,
                &model,
                &rms_blk,
                &s2_blk,
                &swiglu_blk,
                b,
                Some(&x_proj),
                &y_in,
                z_prev,
                &mut think_tapes[k],
                z_next,
                &mut glial_buf,
            );
        }
        let mut y_out = vec![0.0f32; b * CANVAS_FLOATS];
        forward_recursive_step(
            &backend,
            &model,
            &rms_blk,
            &s2_blk,
            &swiglu_blk,
            b,
            None,
            &y_in,
            &z_states[4],
            &mut commit_tape,
            &mut y_out,
            &mut glial_buf,
        );

        // 4. Readout heads & Mode-A / Mode-B / ACT-halt / FP-contraction losses + gradients
        let mut step_slots = vec![0.0f32; b * 4 * STRIATUM_DIM];
        for bi in 0..b {
            step_slots[bi * 4 * STRIATUM_DIM..(bi + 1) * 4 * STRIATUM_DIM].copy_from_slice(
                &y_out[bi * CANVAS_FLOATS + 12 * STRIATUM_DIM
                    ..bi * CANVAS_FLOATS + 16 * STRIATUM_DIM],
            );
        }
        let mut op_logits = vec![0.0f32; b * 4 * STRIATUM_OPCODE_HEAD_ROWS];
        let mut arg_logits = vec![0.0f32; b * 4 * STRIATUM_ARG_HEAD_ROWS];
        model.head_opcode.forward(
            &backend,
            &TensorView::new(&step_slots, b * 4, STRIATUM_DIM),
            &mut TensorMut::new(&mut op_logits, b * 4, STRIATUM_OPCODE_HEAD_ROWS),
            &mut op_cache,
        );
        model.head_arg_src.forward(
            &backend,
            &TensorView::new(&step_slots, b * 4, STRIATUM_DIM),
            &mut TensorMut::new(&mut arg_logits, b * 4, STRIATUM_ARG_HEAD_ROWS),
            &mut arg_cache,
        );

        let mut dy_out = vec![0.0f32; b * CANVAS_FLOATS];
        let mut dz_out = vec![0.0f32; b * CANVAS_FLOATS];
        let mut d_op_logits = vec![0.0f32; b * 4 * STRIATUM_OPCODE_HEAD_ROWS];
        let mut d_arg_logits = vec![0.0f32; b * 4 * STRIATUM_ARG_HEAD_ROWS];
        let mut is_exact_batch = vec![false; b];

        let n_mode_a = pool_row_ids
            .iter()
            .filter(|&&id| train_rows[id].mode_id == 0)
            .count();
        let n_mode_b = b - n_mode_a;
        let mut total_active_args = 0usize;
        let mut total_valid_cites = 0usize;
        for &id in &pool_row_ids {
            let r = &train_rows[id];
            if r.mode_id == 0 {
                for step_args in &r.target_arg_srcs {
                    for &arg_src in step_args {
                        if arg_src != 255 {
                            total_active_args += 1;
                        }
                    }
                }
            } else if r.target_fid[0] == 0 {
                for c in 0..8 {
                    if r.target_fid[1 + c] != 255 {
                        total_valid_cites += 1;
                    }
                }
            }
        }

        let mut loss_val = 0.0f64;
        for bi in 0..b {
            let row = &train_rows[pool_row_ids[bi]];
            let y_b = &y_out[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            let z_b = &z_states[4][bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            let op_b = &op_logits
                [bi * 4 * STRIATUM_OPCODE_HEAD_ROWS..(bi + 1) * 4 * STRIATUM_OPCODE_HEAD_ROWS];
            let arg_b =
                &arg_logits[bi * 4 * STRIATUM_ARG_HEAD_ROWS..(bi + 1) * 4 * STRIATUM_ARG_HEAD_ROWS];

            is_exact_batch[bi] = is_row_prediction_exact(
                row,
                &grammar,
                y_b,
                op_b,
                arg_b,
                &model.head_fid,
                &model.head_fid_bias,
            );

            if row.mode_id == 0 && n_mode_a > 0 {
                let op_scale = 1.0 / ((n_mode_a * 4) as f64);
                for s in 0..4 {
                    let tgt_op = (row.target_opcodes[s] as usize).min(67);
                    let l_sl =
                        &op_b[s * STRIATUM_OPCODE_HEAD_ROWS..s * STRIATUM_OPCODE_HEAD_ROWS + 68];
                    let g_sl = &mut d_op_logits[(bi * 4 + s) * STRIATUM_OPCODE_HEAD_ROWS
                        ..(bi * 4 + s) * STRIATUM_OPCODE_HEAD_ROWS + 68];
                    let mut allow = [true; 68];
                    if s == 0 {
                        allow[STRIATUM_OPCODE_NOP] = false;
                    }
                    if grammar.loaded {
                        for op in 0..67 {
                            allow[op] = grammar.tool_min_verb[op] <= row.verb_id;
                        }
                    }
                    allow[tgt_op] = true;
                    loss_val += masked_ce_grad(l_sl, &allow, tgt_op, op_scale, g_sl);
                }

                if total_active_args > 0 {
                    let arg_scale = 1.0 / (total_active_args as f64);
                    let mut tf_reg = row.reg_mask;
                    let mut tf_mem = [false; 3];
                    let mut tf_ep = [false; 3];
                    for s in 0..4 {
                        let s_op = row.target_opcodes[s];
                        let allow_p = grammar.build_arg_allow_mask(
                            s_op,
                            tf_reg,
                            row.span_cite_mask,
                            tf_mem,
                            tf_ep,
                        );
                        for p in 0..4 {
                            let tgt_a = row.target_arg_srcs[s][p];
                            if tgt_a == 255 {
                                continue;
                            }
                            let ta = (tgt_a as usize).min(STRIATUM_ACTIVE_SOURCES - 1);
                            let mut al = allow_p[p];
                            al[ta] = true;
                            let base =
                                (bi * 4 + s) * STRIATUM_ARG_HEAD_ROWS + p * STRIATUM_ARG_SRC_STRIDE;
                            loss_val += masked_ce_grad(
                                &arg_logits[base..base + STRIATUM_ACTIVE_SOURCES],
                                &al,
                                ta,
                                arg_scale,
                                &mut d_arg_logits[base..base + STRIATUM_ACTIVE_SOURCES],
                            );
                        }
                        if s < 3 && grammar.loaded {
                            let oid = (s_op as usize).min(67);
                            tf_mem[s] = grammar.tool_prod_mem[oid];
                            tf_ep[s] = grammar.tool_prod_ep[oid];
                            tf_reg = grammar.advance_reg_mask(tf_reg, s_op);
                        }
                    }
                }
            } else if row.mode_id == 1 && n_mode_b > 0 {
                // Mode-B `fid_abstain` (`Slot 12`) + `fid_cites` (`Slots 1..=8`)
                let mut s12_q = [0.0f32; STRIATUM_DIM];
                s12_q.copy_from_slice(&y_b[12 * STRIATUM_DIM..13 * STRIATUM_DIM]);
                if qat {
                    fake_quantize_s2_127_in_place(&mut s12_q);
                }
                let mut abs_l = model.head_fid_bias[0] as f64;
                for d in 0..STRIATUM_DIM {
                    abs_l += (model.head_fid[d] as f64) * (s12_q[d] as f64);
                }
                let t_abs = if row.target_fid[0] == 1 { 1.0 } else { 0.0 };
                let inv_mb = 1.0 / (n_mode_b as f64);
                loss_val +=
                    (abs_l.max(0.0) - abs_l * t_abs + (1.0 + (-abs_l.abs()).exp()).ln()) * inv_mb;
                let d_abs = ((1.0 / (1.0 + (-abs_l).exp()) - t_abs) * inv_mb) as f32;
                grads.head_fid_bias[0] += d_abs;
                for d in 0..STRIATUM_DIM {
                    grads.head_fid[d] += d_abs * s12_q[d];
                    dy_out[bi * CANVAS_FLOATS + 12 * STRIATUM_DIM + d] += d_abs * model.head_fid[d];
                }

                if row.target_fid[0] == 0 && total_valid_cites > 0 {
                    let inv_vc = 1.0 / (total_valid_cites as f64);
                    for c in 0..8 {
                        let tc = row.target_fid[1 + c];
                        if tc == 255 {
                            continue;
                        }
                        let mut sc_q = [0.0f32; STRIATUM_DIM];
                        sc_q.copy_from_slice(&y_b[(1 + c) * STRIATUM_DIM..(2 + c) * STRIATUM_DIM]);
                        if qat {
                            fake_quantize_s2_127_in_place(&mut sc_q);
                        }
                        let mut cl = model.head_fid_bias[1] as f64;
                        for d in 0..STRIATUM_DIM {
                            cl += (model.head_fid[STRIATUM_DIM + d] as f64) * (sc_q[d] as f64);
                        }
                        let ty = if tc == 1 { 1.0 } else { 0.0 };
                        loss_val +=
                            (cl.max(0.0) - cl * ty + (1.0 + (-cl.abs()).exp()).ln()) * inv_vc;
                        let dc = ((1.0 / (1.0 + (-cl).exp()) - ty) * inv_vc) as f32;
                        grads.head_fid_bias[1] += dc;
                        for d in 0..STRIATUM_DIM {
                            grads.head_fid[STRIATUM_DIM + d] += dc * sc_q[d];
                            dy_out[bi * CANVAS_FLOATS + (1 + c) * STRIATUM_DIM + d] +=
                                dc * model.head_fid[STRIATUM_DIM + d];
                        }
                    }
                }
            }

            // `0.5 * halt_loss` (`head_q_halt` on `0.125 * sum_{12..16}(y_out + z_out)`)
            let mut pooled = [0.0f32; STRIATUM_DIM];
            let mut q_l = model.head_q_halt[STRIATUM_DIM] as f64;
            for d in 0..STRIATUM_DIM {
                let mut s = 0.0f32;
                for slot in 12..16 {
                    s += y_b[slot * STRIATUM_DIM + d] + z_b[slot * STRIATUM_DIM + d];
                }
                pooled[d] = 0.125 * s;
                q_l += (model.head_q_halt[d] as f64) * (pooled[d] as f64);
            }
            let t_halt = if is_exact_batch[bi] { 1.0 } else { 0.0 };
            let halt_w = 0.5 / (b as f64);
            loss_val += (q_l.max(0.0) - q_l * t_halt + (1.0 + (-q_l.abs()).exp()).ln()) * halt_w;
            let dq = ((1.0 / (1.0 + (-q_l).exp()) - t_halt) * halt_w) as f32;
            grads.head_q_halt[STRIATUM_DIM] += dq;
            for d in 0..STRIATUM_DIM {
                grads.head_q_halt[d] += dq * pooled[d];
                let d_slot = 0.125 * dq * model.head_q_halt[d];
                for slot in 12..16 {
                    dy_out[bi * CANVAS_FLOATS + slot * STRIATUM_DIM + d] += d_slot;
                    dz_out[bi * CANVAS_FLOATS + slot * STRIATUM_DIM + d] += d_slot;
                }
            }

            // `0.05 * mean((y_out - y_in)^2)` fixed-point contraction
            let fp_coeff = (2.0 * 0.05) / ((b * CANVAS_FLOATS) as f32);
            let yin_b = &y_in[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            for i in 0..CANVAS_FLOATS {
                dy_out[bi * CANVAS_FLOATS + i] += fp_coeff * (y_b[i] - yin_b[i]);
            }
        }

        // Backprop `head_opcode` & `head_arg_src` into `Slots 12..16` of `dy_out`
        let mut d_step_op = vec![0.0f32; b * 4 * STRIATUM_DIM];
        let mut d_step_arg = vec![0.0f32; b * 4 * STRIATUM_DIM];
        model.head_opcode.backward(
            &backend,
            &TensorView::new(&d_op_logits, b * 4, STRIATUM_OPCODE_HEAD_ROWS),
            &op_cache,
            &mut ParamGradSlice::new(&mut grads.head_opcode),
            &mut TensorMut::new(&mut d_step_op, b * 4, STRIATUM_DIM),
        );
        model.head_arg_src.backward(
            &backend,
            &TensorView::new(&d_arg_logits, b * 4, STRIATUM_ARG_HEAD_ROWS),
            &arg_cache,
            &mut ParamGradSlice::new(&mut grads.head_arg_src),
            &mut TensorMut::new(&mut d_step_arg, b * 4, STRIATUM_DIM),
        );
        for bi in 0..b {
            let dst = &mut dy_out
                [bi * CANVAS_FLOATS + 12 * STRIATUM_DIM..bi * CANVAS_FLOATS + 16 * STRIATUM_DIM];
            let so = &d_step_op[bi * 4 * STRIATUM_DIM..(bi + 1) * 4 * STRIATUM_DIM];
            let sa = &d_step_arg[bi * 4 * STRIATUM_DIM..(bi + 1) * 4 * STRIATUM_DIM];
            for i in 0..(4 * STRIATUM_DIM) {
                dst[i] += so[i] + sa[i];
            }
        }

        // 5. Backprop through `net_commit` + `4` `net_think` recursive calls + input lift!
        let mut dx_proj = vec![0.0f32; b * CANVAS_FLOATS];
        let mut dy_in_acc = vec![0.0f32; b * CANVAS_FLOATS];
        backward_recursive_step(
            &backend,
            &model,
            &rms_blk,
            &s2_blk,
            &swiglu_blk,
            b,
            &dy_out,
            &commit_tape,
            &mut grads,
            &mut dx_proj,
            &mut dy_in_acc,
            &mut dz_out,
        );

        let mut dz_cur = dz_out;
        for k in (0..4).rev() {
            let mut dz_prev = vec![0.0f32; b * CANVAS_FLOATS];
            backward_recursive_step(
                &backend,
                &model,
                &rms_blk,
                &s2_blk,
                &swiglu_blk,
                b,
                &dz_cur,
                &think_tapes[k],
                &mut grads,
                &mut dx_proj,
                &mut dy_in_acc,
                &mut dz_prev,
            );
            dz_cur = dz_prev;
        }

        // Input lift backward (`x_proj -> w_x -> S2(0.05^2) -> w_in_lift + slot_role_emb -> null_span`)
        let mut dx_s2 = vec![0.0f32; b * CANVAS_FLOATS];
        model.w_x.backward(
            &backend,
            &TensorView::new(&dx_proj, rows, STRIATUM_DIM),
            &wx_cache,
            &mut ParamGradSlice::new(&mut grads.w_x),
            &mut TensorMut::new(&mut dx_s2, rows, STRIATUM_DIM),
        );
        let mut dlifted = vec![0.0f32; b * CANVAS_FLOATS];
        s2_lift_blk.backward(
            &backend,
            &TensorView::new(&dx_s2, rows, STRIATUM_DIM),
            &s2_lift_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut dlifted, rows, STRIATUM_DIM),
        );
        for bi in 0..b {
            let m = (train_rows[pool_row_ids[bi]].mode_id as usize).min(1);
            let role_g = &mut grads.slot_role_emb[m * CANVAS_FLOATS..(m + 1) * CANVAS_FLOATS];
            let dl_b = &dlifted[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS];
            for i in 0..CANVAS_FLOATS {
                role_g[i] += dl_b[i];
            }
        }
        let mut dx_filled = vec![0.0f32; b * CANVAS_FLOATS];
        model.w_in_lift.backward(
            &backend,
            &TensorView::new(&dlifted, rows, STRIATUM_DIM),
            &lift_cache,
            &mut ParamGradSlice::new(&mut grads.w_in_lift),
            &mut TensorMut::new(&mut dx_filled, rows, STRIATUM_DIM),
        );
        for bi in 0..b {
            for s in 0..STRIATUM_SLOTS {
                if empty_flags[bi][s] {
                    let src = &dx_filled[bi * CANVAS_FLOATS + s * STRIATUM_DIM
                        ..bi * CANVAS_FLOATS + (s + 1) * STRIATUM_DIM];
                    for d in 0..STRIATUM_DIM {
                        grads.null_span[d] += src[d];
                    }
                }
            }
            // Note: when `seg_idx[bi] == 0`, `(y_pool, z_pool)` originated from `(y_init, z_init)`
            // before the 2 no-grad warmup cycles; give `y_init` / `z_init` a mild alignment anchor if desired.
            if seg_idx[bi] == 0 {
                let m = (train_rows[pool_row_ids[bi]].mode_id as usize).min(1);
                let yi_g = &mut grads.y_init[m * CANVAS_FLOATS..(m + 1) * CANVAS_FLOATS];
                let zi_g = &mut grads.z_init[m * CANVAS_FLOATS..(m + 1) * CANVAS_FLOATS];
                for i in 0..CANVAS_FLOATS {
                    yi_g[i] += 0.05 * dy_in_acc[bi * CANVAS_FLOATS + i];
                    zi_g[i] += 0.05 * dz_cur[bi * CANVAS_FLOATS + i];
                }
            }
        }

        // 6. Step `HybridOptimizer` (`Muon` + `f64`-clipped `AdamW`)!
        let lr = sched.lr_at(step);
        step_striatum_optimizer(&backend, &mut opt, lr, &mut model, &mut grads);

        let ema_decay = if step + 1 >= 100 {
            0.995
        } else {
            ((step + 1) as f32) / ((step + 8) as f32)
        };
        ema_model.ema_update_from(&model, ema_decay);

        // 7. Advance rolling `M_max = 3` Deep-Supervision carry pool (`Guard 1`: never evict wrong drafts early!)
        let (fresh_y_a, fresh_z_a) = model.init_carry_for_mode(&backend, 0);
        let (fresh_y_b, fresh_z_b) = model.init_carry_for_mode(&backend, 1);
        for bi in 0..b {
            let exact = is_exact_batch[bi];
            if exact && !settled_armed[bi] {
                settled_armed[bi] = true;
                if rng.uniform_f32(0.0, 1.0) < 0.20 {
                    settle_rem[bi] = 1;
                }
            } else if exact && settle_rem[bi] > 0 {
                settle_rem[bi] -= 1;
            }
            let should_evict =
                (exact && settle_rem[bi] == 0) || (seg_idx[bi] + 1 >= M_MAX_SEGMENTS);
            if should_evict {
                let new_id = next_row_idx(&mut cursor_perm, &mut cursor_pos, &mut rng);
                pool_row_ids[bi] = new_id;
                seg_idx[bi] = 0;
                settle_rem[bi] = 0;
                settled_armed[bi] = false;
                let (sy, sz) = if train_rows[new_id].mode_id == 0 {
                    (&fresh_y_a, &fresh_z_a)
                } else {
                    (&fresh_y_b, &fresh_z_b)
                };
                y_pool[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS].copy_from_slice(sy);
                z_pool[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS].copy_from_slice(sz);
            } else {
                seg_idx[bi] += 1;
                y_pool[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS]
                    .copy_from_slice(&y_out[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS]);
                z_pool[bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS]
                    .copy_from_slice(&z_states[4][bi * CANVAS_FLOATS..(bi + 1) * CANVAS_FLOATS]);
            }
        }

        let log_every = (total_steps / 6).max(1);
        if (step + 1) % log_every == 0 || step + 1 == total_steps {
            let batch_acc = (is_exact_batch.iter().filter(|&&x| x).count() as f32) / (b as f32);
            println!(
                "  [Step {:04}/{} {}] loss={loss_val:.4} batch_exact={:.1}% lr={lr:.5} ({:.1}s)",
                step + 1,
                total_steps,
                if qat { "QAT " } else { "FP32" },
                batch_acc * 100.0,
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // 8. Post-QAT Evaluation & Glial Calibration (`Guard 3`)
    // Evaluate both `model` (QAT-settled) and `ema_model` (QAT-settled), exporting whichever has higher Q8 exact match!
    let (acc_m, acc_ma, acc_mb, glial_m) =
        evaluate_striatum_model(&backend, &mut model, &grammar, &eval_rows, true);
    let (acc_e, acc_ea, acc_eb, glial_e) =
        evaluate_striatum_model(&backend, &mut ema_model, &grammar, &eval_rows, true);
    let (winner, final_acc, final_a, final_b, glial_samples) = if acc_e >= acc_m {
        (&ema_model, acc_e, acc_ea, acc_eb, glial_e)
    } else {
        (&model, acc_m, acc_ma, acc_mb, glial_m)
    };

    let glial_mu = if glial_samples.is_empty() {
        0.90
    } else {
        glial_samples.iter().sum::<f32>() / (glial_samples.len() as f32)
    };
    let glial_sigma = if glial_samples.len() <= 1 {
        0.35
    } else {
        let var = glial_samples
            .iter()
            .map(|&g| (g - glial_mu).powi(2))
            .sum::<f32>()
            / ((glial_samples.len() - 1) as f32);
        var.sqrt().max(1e-4)
    };

    let mut meta = BTreeMap::new();
    meta.insert("cerebro_arch".into(), "striatum_trm_v1".into());
    meta.insert("version".into(), "1.2.0-rust-foundry".into());
    meta.insert("n_latent_ticks".into(), "4".into());
    meta.insert("max_sup_segments".into(), M_MAX_SEGMENTS.to_string());

    export_q8_safetensors_file(
        &winner.export_tensors(glial_mu, glial_sigma),
        &meta,
        &cfg.out_q8_path,
    )
    .map_err(|e| format!("failed to export striatum .q8.safetensors: {e}"))?;
    let q8_bytes = std::fs::metadata(&cfg.out_q8_path)
        .map(|m| m.len() as usize)
        .unwrap_or(0);

    // 9. Verify live load & inference inside `cerebro_infer::StriatumTrm`!
    let mmap_out = MmapWeights::open(&cfg.out_q8_path)
        .map_err(|e| format!("StriatumTrm mmap open failed: {e}"))?;
    let st_cfg = StriatumConfig::from_weights_metadata(&mmap_out).unwrap_or_default();
    let trm = StriatumTrm::new(mmap_out, st_cfg)
        .map_err(|e| format!("StriatumTrm::new verification failed: {e}"))?;

    let sample_canvas = &eval_rows[0].x_canvas;
    let plan_out = trm.plan_mode_a(
        sample_canvas,
        BrocaVerbProfile::ActAll,
        ActiveRegisterMask {
            has_last_saved: true,
            recall_mask: 1,
            has_active_episode: false,
            intent_mask: 0,
        },
        &[Some("test span"), None, None, None],
        "test query",
    );
    let fid_out = trm.fid_gate_mode_b(sample_canvas, 4);
    let runtime_smoke_passed = matches!(
        plan_out,
        StriatumPlanOutcome::DirectPlan { .. }
            | StriatumPlanOutcome::PartialSkeleton { .. }
            | StriatumPlanOutcome::EscalateFullBroca { .. }
    ) && matches!(
        fid_out,
        StriatumFidOutcome::Abstain { .. }
            | StriatumFidOutcome::SupportFilter { .. }
            | StriatumFidOutcome::EscalateFullBroca { .. }
    );

    Ok(StriatumTrainReport {
        out_q8_path: cfg.out_q8_path.display().to_string(),
        q8_bytes,
        train_rows: train_rows.len(),
        eval_rows: eval_rows.len(),
        steps: total_steps,
        batch_size: b,
        max_sup_segments: M_MAX_SEGMENTS,
        initial_eval_exact_acc,
        final_eval_q8_exact_acc: final_acc,
        final_mode_a_exact_acc: final_a,
        final_mode_b_exact_acc: final_b,
        glial_mu,
        glial_sigma,
        muon_params,
        adamw_params,
        runtime_smoke_passed,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    })
}

fn masked_ce_grad(
    logits: &[f32],
    allow: &[bool],
    target: usize,
    scale: f64,
    grad_out: &mut [f32],
) -> f64 {
    let mut max_l = f64::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if allow[i] {
            let vf = v as f64;
            if vf > max_l {
                max_l = vf;
            }
        }
    }
    let mut sum_exp = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        if allow[i] {
            sum_exp += ((v as f64) - max_l).exp();
        }
    }
    let log_z = max_l + sum_exp.ln();
    let inv_sum = 1.0 / sum_exp;
    for (i, &v) in logits.iter().enumerate() {
        if allow[i] {
            let p = ((v as f64) - max_l).exp() * inv_sum;
            let ind = if i == target { 1.0 } else { 0.0 };
            grad_out[i] += ((p - ind) * scale) as f32;
        }
    }
    (log_z - (logits[target] as f64)) * scale
}

fn step_striatum_optimizer(
    backend: &FoundryBackend,
    opt: &mut HybridOptimizer,
    lr: f32,
    m: &mut TrainableStriatumTrm,
    g: &mut StriatumGrads,
) {
    let (gw_think, gb_think) = g.w_yz_think.split_at_mut(STRIATUM_DIM * STRIATUM_YZ_DIM);
    let (gw_commit, gb_commit) = g.w_yz_commit.split_at_mut(STRIATUM_DIM * STRIATUM_YZ_DIM);

    let b_think_mut = m.w_yz_think.bias.as_mut().unwrap();
    let b_commit_mut = m.w_yz_commit.bias.as_mut().unwrap();
    let [ref mut l0, ref mut l1] = m.layers;
    let [ref mut gl0, ref mut gl1] = g.layers;

    opt.step(
        backend,
        lr,
        &mut [
            &mut m.w_in_lift.weight,
            &mut m.w_x.weight,
            &mut m.w_yz_think.weight,
            b_think_mut,
            &mut m.w_yz_commit.weight,
            b_commit_mut,
            &mut l0.slot_gate,
            &mut l0.slot_up,
            &mut l0.slot_down,
            &mut l0.w_gate_up.weight,
            &mut l0.w_down.weight,
            &mut l1.slot_gate,
            &mut l1.slot_up,
            &mut l1.slot_down,
            &mut l1.w_gate_up.weight,
            &mut l1.w_down.weight,
            &mut m.alpha_carry,
            &mut m.slot_role_emb,
            &mut m.y_init,
            &mut m.z_init,
            &mut m.null_span,
            &mut m.head_opcode.weight,
            &mut m.head_arg_src.weight,
            &mut m.head_fid,
            &mut m.head_fid_bias,
            &mut m.head_q_halt,
        ],
        &mut [
            &mut g.w_in_lift,
            &mut g.w_x,
            gw_think,
            gb_think,
            gw_commit,
            gb_commit,
            &mut gl0.slot_gate,
            &mut gl0.slot_up,
            &mut gl0.slot_down,
            &mut gl0.w_gate_up,
            &mut gl0.w_down,
            &mut gl1.slot_gate,
            &mut gl1.slot_up,
            &mut gl1.slot_down,
            &mut gl1.w_gate_up,
            &mut gl1.w_down,
            &mut g.alpha_carry,
            &mut g.slot_role_emb,
            &mut g.y_init,
            &mut g.z_init,
            &mut g.null_span,
            &mut g.head_opcode,
            &mut g.head_arg_src,
            &mut g.head_fid,
            &mut g.head_fid_bias,
            &mut g.head_q_halt,
        ],
    );
}

fn shuffle_usize(indices: &mut [usize], rng: &mut FoundryRng) {
    for i in (1..indices.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        indices.swap(i, j);
    }
}
