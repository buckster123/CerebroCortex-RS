//! Stage 1 Onboard Language Center — `WernickeRouter` (`~1.5M–3.3M` Params, `Separated Q8_0`,
//! `< 1 ms` incremental CPU, `Slice B1`, `CHARTER.md` `D20`, `RFC-BROCA-01` §2).
//!
//! Pure feed-forward + bilinear UTF-8 token-span pointer network tapping `EncodedTextSequence`
//! from `BAAI/bge-small-en-v1.5` plus cognitive trajectory & Micro-JEPA state vectors:
//! - **Context Trunk (`64`-aligned):** `[cls_norm(384) ; s_ctx(384) ; s_pred_next(384) ; session_flags(16) ; pad(48)]`
//!   (`1216 = 19 * 64`) $\to$ `in_proj` $\to$ `RMSNorm` $\to$ `SwiGLU` + residual $\to$ `RMSNorm` $\to$ `h_ctx`.
//! - **Hierarchical Intent & Escalation Heads:** `family` (`8`), `opcode` (`72` = 67 tools + 5 control states),
//!   `escalate` (`2` = `DirectFastPath | NeedsBrocaPlan`).
//! - **Bilinear UTF-8 Span Pointer Heads (`4` roles):** `PrimaryText`, `SecondaryTarget`, `TagList`, `FilePath`
//!   over `U = token_states @ tok_proj^T` (`(0, 0)` `[CLS]` sentinel = slot unused; `1 <= i <= j < L-1` = exact
//!   raw `&input[byte_spans[i].0 .. byte_spans[j].1]` slice).
//! - **Typed Enum & Register Heads:** `mem_type` (`6`), `link_type` (`9`), `src_reg` (`16`), `dst_reg` (`16`), `salience` (`1`).

use std::{path::Path, sync::Arc};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    arena::QuantizedInput,
    kernels::{linear_forward, rms_norm, swiglu},
    models::bert::EncodedTextSequence,
    pack::{MmapWeights, Q8_BLOCK_SIZE},
    InferError, Result,
};

pub const WERNICKE_TRUNK_IN_DIM: usize = 1216; // 19 * 64
pub const WERNICKE_NUM_FAMILIES: usize = 8;
pub const WERNICKE_NUM_OPCODES: usize = 72; // 67 tools + 5 control states
pub const WERNICKE_NUM_PTR_SLOTS: usize = 4;
pub const WERNICKE_NUM_MEM_TYPES: usize = 6;
pub const WERNICKE_NUM_LINK_TYPES: usize = 9;
pub const WERNICKE_NUM_REG_CODES: usize = 16;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WernickeConfig {
    pub enc_dim: usize,
    pub trunk_in_dim: usize,
    pub hidden_dim: usize,
    pub mlp_dim: usize,
    pub ptr_dim: usize,
    pub rms_eps: f32,
}

impl Default for WernickeConfig {
    fn default() -> Self {
        Self {
            enc_dim: 384,
            trunk_in_dim: WERNICKE_TRUNK_IN_DIM,
            hidden_dim: 512,
            mlp_dim: 1024,
            ptr_dim: 256,
            rms_eps: 1e-6,
        }
    }
}

impl WernickeConfig {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let v: Value = serde_json::from_slice(bytes)?;
        let def = Self::default();
        Ok(Self {
            enc_dim: v["enc_dim"].as_u64().unwrap_or(def.enc_dim as u64) as usize,
            trunk_in_dim: v["trunk_in_dim"]
                .as_u64()
                .unwrap_or(def.trunk_in_dim as u64) as usize,
            hidden_dim: v["hidden_dim"].as_u64().unwrap_or(def.hidden_dim as u64) as usize,
            mlp_dim: v["mlp_dim"].as_u64().unwrap_or(def.mlp_dim as u64) as usize,
            ptr_dim: v["ptr_dim"].as_u64().unwrap_or(def.ptr_dim as u64) as usize,
            rms_eps: v["rms_eps"].as_f64().unwrap_or(def.rms_eps as f64) as f32,
        })
    }

    pub fn from_weights_metadata(weights: &MmapWeights) -> Option<Self> {
        let meta = weights.metadata();
        if meta.get("cerebro_arch").map(String::as_str) != Some("wernicke_router")
            && !meta.contains_key("ptr_dim")
        {
            return None;
        }
        let def = Self::default();
        let parse_u = |k: &str, d: usize| -> usize {
            meta.get(k).and_then(|s| s.trim().parse().ok()).unwrap_or(d)
        };
        Some(Self {
            enc_dim: parse_u("enc_dim", def.enc_dim),
            trunk_in_dim: parse_u("trunk_in_dim", def.trunk_in_dim),
            hidden_dim: parse_u("hidden_dim", def.hidden_dim),
            mlp_dim: parse_u("mlp_dim", def.mlp_dim),
            ptr_dim: parse_u("ptr_dim", def.ptr_dim),
            rms_eps: meta
                .get("rms_eps")
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(def.rms_eps),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum WernickeFamily {
    Recall = 0,
    Store = 1,
    GraphLink = 2,
    Episode = 3,
    Intention = 4,
    Ingest = 5,
    DreamMaint = 6,
    TelemetryHealth = 7,
}

impl WernickeFamily {
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Recall,
            1 => Self::Store,
            2 => Self::GraphLink,
            3 => Self::Episode,
            4 => Self::Intention,
            5 => Self::Ingest,
            6 => Self::DreamMaint,
            _ => Self::TelemetryHealth,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WernickeOpcode {
    /// Index `0..67` into `ALL_67_TOOL_NAMES`.
    Tool(u8),
    NoopChat,
    Clarify,
    ConfirmPending,
    CancelPending,
    CompoundChain,
}

impl WernickeOpcode {
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0..=66 => Self::Tool(idx as u8),
            67 => Self::NoopChat,
            68 => Self::Clarify,
            69 => Self::ConfirmPending,
            70 => Self::CancelPending,
            _ => Self::CompoundChain,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum WernickeSlotRole {
    PrimaryText = 0,
    SecondaryTarget = 1,
    TagList = 2,
    FilePath = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WernickeRegCode {
    None,
    LastSaved,
    Recall(u8),
    ActiveEpisode,
    Intent(u8),
    LiteralSpan,
}

impl WernickeRegCode {
    pub fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::None,
            1 => Self::LastSaved,
            2..=9 => Self::Recall((idx - 2) as u8),
            10 => Self::ActiveEpisode,
            11..=14 => Self::Intent((idx - 11) as u8),
            _ => Self::LiteralSpan,
        }
    }

    pub fn symbolic_placeholder(self) -> Option<&'static str> {
        match self {
            Self::None | Self::LiteralSpan => None,
            Self::LastSaved => Some("$LAST_SAVED"),
            Self::Recall(0) => Some("$RECALL_0"),
            Self::Recall(1) => Some("$RECALL_1"),
            Self::Recall(2) => Some("$RECALL_2"),
            Self::Recall(3) => Some("$RECALL_3"),
            Self::Recall(4) => Some("$RECALL_4"),
            Self::Recall(5) => Some("$RECALL_5"),
            Self::Recall(6) => Some("$RECALL_6"),
            Self::Recall(_) => Some("$RECALL_7"),
            Self::ActiveEpisode => Some("$ACTIVE_EPISODE"),
            Self::Intent(0) => Some("$INTENT_0"),
            Self::Intent(1) => Some("$INTENT_1"),
            Self::Intent(2) => Some("$INTENT_2"),
            Self::Intent(_) => Some("$INTENT_3"),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct WernickeSpan {
    pub token_range: (usize, usize),
    pub byte_range: (usize, usize),
    pub text: String,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct WernickePrediction {
    pub family: WernickeFamily,
    pub opcode: WernickeOpcode,
    pub opcode_logits: Vec<f32>,
    pub opcode_confidence: f32,
    pub needs_broca_plan: bool,
    pub spans: [Option<WernickeSpan>; WERNICKE_NUM_PTR_SLOTS],
    pub mem_type_idx: usize,
    pub link_type_idx: usize,
    pub src_reg: WernickeRegCode,
    pub dst_reg: WernickeRegCode,
    pub salience: f32,
}

struct WernickeInner {
    cfg: WernickeConfig,
    weights: MmapWeights,
    norm1_w: Vec<f32>,
    norm2_w: Vec<f32>,
    family_b: Option<Vec<f32>>,
    opcode_b: Option<Vec<f32>>,
    escalate_b: Option<Vec<f32>>,
    mem_type_b: Option<Vec<f32>>,
    link_type_b: Option<Vec<f32>>,
    src_reg_b: Option<Vec<f32>>,
    dst_reg_b: Option<Vec<f32>>,
    salience_b: Option<Vec<f32>>,
}

#[derive(Clone)]
pub struct WernickeRouter {
    inner: Arc<WernickeInner>,
}

impl WernickeRouter {
    pub fn new(weights: MmapWeights, cfg: WernickeConfig) -> Result<Self> {
        if !cfg.enc_dim.is_multiple_of(Q8_BLOCK_SIZE)
            || !cfg.trunk_in_dim.is_multiple_of(Q8_BLOCK_SIZE)
            || !cfg.hidden_dim.is_multiple_of(Q8_BLOCK_SIZE)
            || !cfg.mlp_dim.is_multiple_of(Q8_BLOCK_SIZE)
            || !cfg.ptr_dim.is_multiple_of(Q8_BLOCK_SIZE)
        {
            return Err(InferError::InvalidConfig(
                "WernickeConfig dimensions must be multiples of 32".into(),
            ));
        }
        if cfg.trunk_in_dim < cfg.enc_dim * 3 + 16 {
            return Err(InferError::InvalidConfig(format!(
                "WernickeConfig trunk_in_dim {} < 3*enc_dim + 16",
                cfg.trunk_in_dim
            )));
        }

        let check_w = |key: &str, want_out: usize, want_in: usize| -> Result<()> {
            let v = weights.linear_weight(&[key])?;
            let (o, i) = v.dims();
            if (o, i) != (want_out, want_in) {
                return Err(InferError::ShapeMismatch(format!(
                    "{key}: expected [{want_out}, {want_in}], got [{o}, {i}]"
                )));
            }
            Ok(())
        };

        check_w("trunk.in_proj.weight", cfg.hidden_dim, cfg.trunk_in_dim)?;
        check_w("trunk.gate_proj.weight", cfg.mlp_dim, cfg.hidden_dim)?;
        check_w("trunk.up_proj.weight", cfg.mlp_dim, cfg.hidden_dim)?;
        check_w("trunk.down_proj.weight", cfg.hidden_dim, cfg.mlp_dim)?;
        check_w("pointer.tok_proj.weight", cfg.ptr_dim, cfg.enc_dim)?;
        check_w(
            "pointer.query_proj.weight",
            WERNICKE_NUM_PTR_SLOTS * 2 * cfg.ptr_dim,
            cfg.hidden_dim,
        )?;
        check_w("heads.family.weight", WERNICKE_NUM_FAMILIES, cfg.hidden_dim)?;
        check_w("heads.opcode.weight", WERNICKE_NUM_OPCODES, cfg.hidden_dim)?;
        check_w("heads.escalate.weight", 2, cfg.hidden_dim)?;
        check_w(
            "heads.mem_type.weight",
            WERNICKE_NUM_MEM_TYPES,
            cfg.hidden_dim,
        )?;
        check_w(
            "heads.link_type.weight",
            WERNICKE_NUM_LINK_TYPES,
            cfg.hidden_dim,
        )?;
        check_w(
            "heads.src_reg.weight",
            WERNICKE_NUM_REG_CODES,
            cfg.hidden_dim,
        )?;
        check_w(
            "heads.dst_reg.weight",
            WERNICKE_NUM_REG_CODES,
            cfg.hidden_dim,
        )?;
        check_w("heads.salience.weight", 1, cfg.hidden_dim)?;

        let load_norm = |key: &str| -> Result<Vec<f32>> {
            let s = weights.load_f32_vec(&[key])?;
            if s.len() != cfg.hidden_dim {
                return Err(InferError::ShapeMismatch(format!(
                    "{key}: expected [{}], got [{}]",
                    cfg.hidden_dim,
                    s.len()
                )));
            }
            Ok(s)
        };
        let load_opt_bias = |key: &str, len: usize| -> Result<Option<Vec<f32>>> {
            if let Ok(s) = weights.load_f32_vec(&[key]) {
                if s.len() != len {
                    return Err(InferError::ShapeMismatch(format!(
                        "{key}: expected [{len}], got [{}]",
                        s.len()
                    )));
                }
                Ok(Some(s))
            } else {
                Ok(None)
            }
        };

        let norm1_w = load_norm("trunk.norm1.weight")?;
        let norm2_w = load_norm("trunk.norm2.weight")?;

        Ok(Self {
            inner: Arc::new(WernickeInner {
                family_b: load_opt_bias("heads.family.bias", WERNICKE_NUM_FAMILIES)?,
                opcode_b: load_opt_bias("heads.opcode.bias", WERNICKE_NUM_OPCODES)?,
                escalate_b: load_opt_bias("heads.escalate.bias", 2)?,
                mem_type_b: load_opt_bias("heads.mem_type.bias", WERNICKE_NUM_MEM_TYPES)?,
                link_type_b: load_opt_bias("heads.link_type.bias", WERNICKE_NUM_LINK_TYPES)?,
                src_reg_b: load_opt_bias("heads.src_reg.bias", WERNICKE_NUM_REG_CODES)?,
                dst_reg_b: load_opt_bias("heads.dst_reg.bias", WERNICKE_NUM_REG_CODES)?,
                salience_b: load_opt_bias("heads.salience.bias", 1)?,
                cfg,
                weights,
                norm1_w,
                norm2_w,
            }),
        })
    }

    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let d = dir.as_ref();
        let weights_path = if d.join("model.q8.safetensors").is_file() {
            d.join("model.q8.safetensors")
        } else {
            d.join("model.safetensors")
        };
        let weights = MmapWeights::open(weights_path)?;
        let cfg = if d.join("config.json").is_file() {
            WernickeConfig::from_json_bytes(&std::fs::read(d.join("config.json"))?)?
        } else if d.join("foundry_meta.json").is_file() {
            WernickeConfig::from_json_bytes(&std::fs::read(d.join("foundry_meta.json"))?)?
        } else {
            WernickeConfig::from_weights_metadata(&weights).unwrap_or_default()
        };
        Self::new(weights, cfg)
    }

    #[inline]
    pub fn config(&self) -> &WernickeConfig {
        &self.inner.cfg
    }

    /// Execute the non-autoregressive Stage-1 `WernickeRouter` reflex pass (`< 1 ms` CPU).
    pub fn route(
        &self,
        raw_text: &str,
        encoded: &EncodedTextSequence,
        s_ctx: Option<&[f32]>,
        s_pred_next: Option<&[f32]>,
        session_flags: &[f32; 16],
    ) -> Result<WernickePrediction> {
        let inner = &*self.inner;
        let cfg = &inner.cfg;
        let ed = cfg.enc_dim;
        if encoded.hidden_size != ed || encoded.cls_norm.len() < ed {
            return Err(InferError::ShapeMismatch(format!(
                "WernickeRouter expects enc_dim={ed}, got hidden_size={} cls_len={}",
                encoded.hidden_size,
                encoded.cls_norm.len()
            )));
        }
        let seq_len = encoded.tokens.ids.len();
        if seq_len < 2 || encoded.token_states.len() != seq_len * ed {
            return Err(InferError::ShapeMismatch(format!(
                "WernickeRouter token_states len {} != seq_len({}) * enc_dim({})",
                encoded.token_states.len(),
                seq_len,
                ed
            )));
        }

        // 1. Assemble 64-byte-padded `[cls_norm ; s_ctx ; s_pred_next ; session_flags ; 0..]` (`1216d`).
        let mut trunk_in = vec![0.0f32; cfg.trunk_in_dim];
        trunk_in[..ed].copy_from_slice(&encoded.cls_norm[..ed]);
        if let Some(ctx) = s_ctx {
            let n = ctx.len().min(ed);
            trunk_in[ed..ed + n].copy_from_slice(&ctx[..n]);
        }
        if let Some(pred) = s_pred_next {
            let n = pred.len().min(ed);
            trunk_in[2 * ed..2 * ed + n].copy_from_slice(&pred[..n]);
        }
        trunk_in[3 * ed..3 * ed + 16].copy_from_slice(session_flags);

        // 2. Trunk: `in_proj` -> `RMSNorm` -> `SwiGLU` + residual -> `RMSNorm` -> `h_ctx`.
        let h = cfg.hidden_dim;
        let m = cfg.mlp_dim;
        let mut q_scratch = QuantizedInput::default();
        let mut h_raw = vec![0.0f32; h];
        let mut h_norm = vec![0.0f32; h];
        let mut gate_buf = vec![0.0f32; m];
        let mut up_buf = vec![0.0f32; m];
        let mut swi_buf = vec![0.0f32; m];
        let mut down_buf = vec![0.0f32; h];
        let mut h_ctx = vec![0.0f32; h];

        linear_forward(
            &trunk_in,
            1,
            cfg.trunk_in_dim,
            inner.weights.linear_weight(&["trunk.in_proj.weight"])?,
            None,
            &mut q_scratch,
            &mut h_raw,
        );
        rms_norm(&h_raw, h, &inner.norm1_w, cfg.rms_eps, &mut h_norm);

        linear_forward(
            &h_norm,
            1,
            h,
            inner.weights.linear_weight(&["trunk.gate_proj.weight"])?,
            None,
            &mut q_scratch,
            &mut gate_buf,
        );
        linear_forward(
            &h_norm,
            1,
            h,
            inner.weights.linear_weight(&["trunk.up_proj.weight"])?,
            None,
            &mut q_scratch,
            &mut up_buf,
        );
        swiglu(&gate_buf, &up_buf, &mut swi_buf);
        linear_forward(
            &swi_buf,
            1,
            m,
            inner.weights.linear_weight(&["trunk.down_proj.weight"])?,
            None,
            &mut q_scratch,
            &mut down_buf,
        );
        for i in 0..h {
            h_raw[i] += down_buf[i];
        }
        rms_norm(&h_raw, h, &inner.norm2_w, cfg.rms_eps, &mut h_ctx);

        // 3. Classification & scalar heads:
        let run_head = |key: &str,
                        bias: Option<&[f32]>,
                        out_len: usize,
                        q_s: &mut QuantizedInput|
         -> Result<Vec<f32>> {
            let mut out = vec![0.0f32; out_len];
            linear_forward(
                &h_ctx,
                1,
                h,
                inner.weights.linear_weight(&[key])?,
                bias,
                q_s,
                &mut out,
            );
            Ok(out)
        };

        let fam_logits = run_head(
            "heads.family.weight",
            inner.family_b.as_deref(),
            WERNICKE_NUM_FAMILIES,
            &mut q_scratch,
        )?;
        let opcode_logits = run_head(
            "heads.opcode.weight",
            inner.opcode_b.as_deref(),
            WERNICKE_NUM_OPCODES,
            &mut q_scratch,
        )?;
        let esc_logits = run_head(
            "heads.escalate.weight",
            inner.escalate_b.as_deref(),
            2,
            &mut q_scratch,
        )?;
        let mem_logits = run_head(
            "heads.mem_type.weight",
            inner.mem_type_b.as_deref(),
            WERNICKE_NUM_MEM_TYPES,
            &mut q_scratch,
        )?;
        let link_logits = run_head(
            "heads.link_type.weight",
            inner.link_type_b.as_deref(),
            WERNICKE_NUM_LINK_TYPES,
            &mut q_scratch,
        )?;
        let src_logits = run_head(
            "heads.src_reg.weight",
            inner.src_reg_b.as_deref(),
            WERNICKE_NUM_REG_CODES,
            &mut q_scratch,
        )?;
        let dst_logits = run_head(
            "heads.dst_reg.weight",
            inner.dst_reg_b.as_deref(),
            WERNICKE_NUM_REG_CODES,
            &mut q_scratch,
        )?;
        let sal_logit = run_head(
            "heads.salience.weight",
            inner.salience_b.as_deref(),
            1,
            &mut q_scratch,
        )?[0];

        let (fam_idx, _) = argmax_and_prob(&fam_logits);
        let (op_idx, opcode_confidence) = argmax_and_prob(&opcode_logits);
        let needs_broca_plan = should_escalate_wernicke_to_broca(
            [esc_logits[0], esc_logits[1]],
            op_idx,
            opcode_confidence,
        );
        let (mem_type_idx, _) = argmax_and_prob(&mem_logits);
        let (link_type_idx, _) = argmax_and_prob(&link_logits);
        let (src_idx, _) = argmax_and_prob(&src_logits);
        let (dst_idx, _) = argmax_and_prob(&dst_logits);
        let salience = if sal_logit.is_finite() {
            let sig = 1.0 / (1.0 + (-sal_logit).exp());
            (0.1 + 0.9 * sig).clamp(0.1, 1.0)
        } else {
            0.5
        };

        // 4. Bilinear UTF-8 Span Pointer Heads (`U = token_states @ tok_proj^T`, `Q = h_ctx @ query_proj^T`):
        let pd = cfg.ptr_dim;
        let mut u_tok = vec![0.0f32; seq_len * pd];
        linear_forward(
            &encoded.token_states,
            seq_len,
            ed,
            inner.weights.linear_weight(&["pointer.tok_proj.weight"])?,
            None,
            &mut q_scratch,
            &mut u_tok,
        );
        let mut ptr_q = vec![0.0f32; WERNICKE_NUM_PTR_SLOTS * 2 * pd];
        linear_forward(
            &h_ctx,
            1,
            h,
            inner
                .weights
                .linear_weight(&["pointer.query_proj.weight"])?,
            None,
            &mut q_scratch,
            &mut ptr_q,
        );

        let scale = 1.0 / (pd as f32).sqrt();
        // Exclude trailing `[SEP]` (`seq_len - 1`); `[CLS]` (`0`) is the unused-slot sentinel `(0, 0)`.
        let active_toks = seq_len.saturating_sub(1).max(1);
        let spans = std::array::from_fn(|slot| {
            let q_start = &ptr_q[(slot * 2) * pd..(slot * 2 + 1) * pd];
            let q_end = &ptr_q[(slot * 2 + 1) * pd..(slot * 2 + 2) * pd];

            let mut start_scores = vec![0.0f32; active_toks];
            let mut end_scores = vec![0.0f32; active_toks];
            for t in 0..active_toks {
                let u_row = &u_tok[t * pd..(t + 1) * pd];
                start_scores[t] = dot(u_row, q_start) * scale;
                end_scores[t] = dot(u_row, q_end) * scale;
            }

            let cls_unused_score = start_scores[0] + end_scores[0];
            let mut best_pair: Option<(usize, usize)> = None;
            let mut best_score = cls_unused_score;

            // `O(L)` suffix-max scan for best `1 <= i <= j < active_toks`:
            if active_toks > 1 {
                let mut best_j = active_toks - 1;
                let mut best_end_val = f32::NEG_INFINITY;
                for i in (1..active_toks).rev() {
                    if end_scores[i] >= best_end_val {
                        best_end_val = end_scores[i];
                        best_j = i;
                    }
                    let pair_score = start_scores[i] + best_end_val;
                    if pair_score > best_score {
                        best_score = pair_score;
                        best_pair = Some((i, best_j));
                    }
                }
            }

            let (ti, tj) = best_pair?;
            let b_start = encoded.tokens.byte_spans[ti].0 as usize;
            let b_end = encoded.tokens.byte_spans[tj].1 as usize;
            if b_start >= b_end
                || b_end > raw_text.len()
                || !raw_text.is_char_boundary(b_start)
                || !raw_text.is_char_boundary(b_end)
            {
                return None;
            }
            let slice = raw_text[b_start..b_end].trim();
            if slice.is_empty() {
                return None;
            }
            Some(WernickeSpan {
                token_range: (ti, tj),
                byte_range: (b_start, b_end),
                text: slice.to_string(),
                score: best_score,
            })
        });

        Ok(WernickePrediction {
            family: WernickeFamily::from_index(fam_idx),
            opcode: WernickeOpcode::from_index(op_idx),
            opcode_logits,
            opcode_confidence,
            needs_broca_plan,
            spans,
            mem_type_idx,
            link_type_idx,
            src_reg: WernickeRegCode::from_index(src_idx),
            dst_reg: WernickeRegCode::from_index(dst_idx),
            salience,
        })
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Pure fail-closed escalation gate from `Wernicke-1.5M` to `Broca-32M` (`Wave 1.0` `NaN` hygiene).
#[inline]
pub fn should_escalate_wernicke_to_broca(
    esc_logits: [f32; 2],
    op_idx: usize,
    opcode_confidence: f32,
) -> bool {
    !esc_logits[0].is_finite()
        || !esc_logits[1].is_finite()
        || !opcode_confidence.is_finite()
        || opcode_confidence <= 0.0
        || esc_logits[1] > esc_logits[0]
        || matches!(
            WernickeOpcode::from_index(op_idx),
            WernickeOpcode::CompoundChain
        )
}

fn argmax_and_prob(logits: &[f32]) -> (usize, f32) {
    if logits.is_empty() || logits.iter().any(|v| !v.is_finite()) {
        return (0, 0.0);
    }
    let mut best_idx = 0usize;
    let mut max_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_v {
            max_v = v;
            best_idx = i;
        }
    }
    if !max_v.is_finite() {
        return (0, 0.0);
    }
    let sum_exp: f32 = logits.iter().map(|&v| (v - max_v).exp()).sum();
    let prob = if sum_exp.is_finite() && sum_exp > 0.0 {
        1.0 / sum_exp
    } else {
        0.0
    };
    (best_idx, prob)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wernicke_escalation_gate_fails_closed_on_non_finite_logits() {
        assert!(!should_escalate_wernicke_to_broca([2.0, -1.0], 1, 0.92));
        assert!(should_escalate_wernicke_to_broca([-1.0, 2.0], 1, 0.92));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(should_escalate_wernicke_to_broca([bad, -1.0], 1, 0.92));
            assert!(should_escalate_wernicke_to_broca([2.0, bad], 1, 0.92));
            assert!(should_escalate_wernicke_to_broca([2.0, -1.0], 1, bad));
            let (_, p) = argmax_and_prob(&[1.0, bad, 0.5]);
            assert_eq!(p, 0.0);
        }
    }
}
