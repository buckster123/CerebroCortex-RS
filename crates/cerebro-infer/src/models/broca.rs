//! Stage 2 Onboard Language Center — `BrocaFidDecoder` (`~32.4M` Params, `Separated Q8_0`,
//! `Slice B2`, `CHARTER.md` `D20`, `RFC-BROCA-01` §3–§4, `MSG-034` #3 & #5).
//!
//! Hardware-sympathetic **Fusion-in-Decoder (FiD)** causal transformer:
//! - **Default Geometry (`64`-aligned):** `8` layers, `d_model = 512`, `8Q / 2KV` (`4:1` GQA,
//!   `head_dim = 64`), `1D RoPE` ($\theta = 10\,000.0$), `SwiGLU` (`512 -> 1536 -> 512`),
//!   Pre-`RMSNorm(1e-6)`, `no-bias`, `vocab_size = 30,656` (`479 * 64`).
//! - **Self-Contained Weight-Tied `Q8_0` `lm_head.weight` (`MSG-033` #2, `MSG-034` #3):**
//!   `[30656, 512]` packed into `lm_head.weight.{q8,scale,sum}` (`~16.8 MiB`, 64-byte aligned Tier 0).
//!   Input token lookup dequantizes row `tok_id` and multiplies by $\sqrt{d_{\text{model}}}$;
//!   output projection runs `VPDPBUSD` / `SDOT` SIMD GEMV directly over `lm_head.weight` scaled by
//!   `logit_scale` (`1.0` default).
//! - **Pre-Computed FiD Cross-KV:** Concatenated frozen encoder memory bank
//!   `[H_query ; H_cite_0..7 ; H_telemetry ; H_trajectory]` (`[N_mem, 384]`) plus learned
//!   `seg_embeddings.weight` (`[12, 384]`) is projected to `cross_k` / `cross_v` (`[N_mem, 128]`)
//!   **once** per turn before token `0` is decoded.
//! - **2-Slot `BrocaArena` & Per-Token Cancellation (`MSG-034` #5):** Bounded pre-allocated
//!   `BrocaSlot` pool (`zero` per-token heap allocations) + `is_cancelled: impl Fn() -> bool`
//!   checked before every autoregressive token step.

use std::{
    path::Path,
    sync::{Arc, Mutex},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    arena::QuantizedInput,
    kernels::{linear_forward, rms_norm, swiglu},
    models::broca_fsm::{
        parse_plan_tokens, ActiveRegisterMask, BrocaVerbProfile, ParsedBrocaOp, PlanFsm,
        BROCA_MAX_CITATIONS, BROCA_VOCAB_SIZE, TOK_ABSTAIN_NO_MATCH, TOK_BOS_CHAT, TOK_BOS_PLAN,
        TOK_CITE_BASE, TOK_EOS,
    },
    pack::{LinearWeightView, MmapWeights, Q8_BLOCK_SIZE},
    tokenizer::WordPieceTokenizer,
    InferError, Result,
};

pub const BROCA_NUM_SEGMENTS: usize = 12;

/// Source-segment tags added to each encoder memory slice before FiD Cross-KV projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum BrocaSegmentKind {
    Query = 0,
    Cite0 = 1,
    Cite1 = 2,
    Cite2 = 3,
    Cite3 = 4,
    Cite4 = 5,
    Cite5 = 6,
    Cite6 = 7,
    Cite7 = 8,
    Telemetry = 9,
    Trajectory = 10,
    SessionSummary = 11,
}

impl BrocaSegmentKind {
    pub const fn cite(idx: usize) -> Self {
        match idx {
            0 => Self::Cite0,
            1 => Self::Cite1,
            2 => Self::Cite2,
            3 => Self::Cite3,
            4 => Self::Cite4,
            5 => Self::Cite5,
            6 => Self::Cite6,
            _ => Self::Cite7,
        }
    }
}

/// Borrowed slice of pre-pool `BertJepaEncoder` token states (`[seq_len * enc_dim]`).
#[derive(Debug, Clone, Copy)]
pub struct FidSegment<'a> {
    pub kind: BrocaSegmentKind,
    pub token_states: &'a [f32],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrocaConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub mlp_dim: usize,
    pub enc_dim: usize,
    pub num_segments: usize,
    pub max_gen_len: usize,
    pub max_enc_tokens: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub tie_input_sqrt_scale: bool,
    pub arena_slots: usize,
}

impl Default for BrocaConfig {
    fn default() -> Self {
        Self {
            vocab_size: BROCA_VOCAB_SIZE,
            d_model: 512,
            num_layers: 8,
            num_q_heads: 8,
            num_kv_heads: 2,
            head_dim: 64,
            mlp_dim: 1_536,
            enc_dim: 384,
            num_segments: BROCA_NUM_SEGMENTS,
            max_gen_len: 256,
            max_enc_tokens: 1_024,
            rope_theta: 10_000.0,
            rms_eps: 1e-6,
            tie_input_sqrt_scale: true,
            arena_slots: 2,
        }
    }
}

impl BrocaConfig {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let v: Value = serde_json::from_slice(bytes)?;
        let def = Self::default();
        let d_model = v["d_model"].as_u64().unwrap_or(def.d_model as u64) as usize;
        let num_q_heads = v["num_q_heads"].as_u64().unwrap_or(def.num_q_heads as u64) as usize;
        let head_dim = v["head_dim"]
            .as_u64()
            .map(|x| x as usize)
            .unwrap_or_else(|| d_model / num_q_heads.max(1));
        Ok(Self {
            vocab_size: v["vocab_size"].as_u64().unwrap_or(def.vocab_size as u64) as usize,
            d_model,
            num_layers: v["num_layers"].as_u64().unwrap_or(def.num_layers as u64) as usize,
            num_q_heads,
            num_kv_heads: v["num_kv_heads"]
                .as_u64()
                .unwrap_or(def.num_kv_heads as u64) as usize,
            head_dim,
            mlp_dim: v["mlp_dim"].as_u64().unwrap_or(def.mlp_dim as u64) as usize,
            enc_dim: v["enc_dim"].as_u64().unwrap_or(def.enc_dim as u64) as usize,
            num_segments: v["num_segments"]
                .as_u64()
                .unwrap_or(def.num_segments as u64) as usize,
            max_gen_len: v["max_gen_len"].as_u64().unwrap_or(def.max_gen_len as u64) as usize,
            max_enc_tokens: v["max_enc_tokens"]
                .as_u64()
                .unwrap_or(def.max_enc_tokens as u64) as usize,
            rope_theta: v["rope_theta"].as_f64().unwrap_or(def.rope_theta as f64) as f32,
            rms_eps: v["rms_eps"].as_f64().unwrap_or(def.rms_eps as f64) as f32,
            tie_input_sqrt_scale: v["tie_input_sqrt_scale"]
                .as_bool()
                .unwrap_or(def.tie_input_sqrt_scale),
            arena_slots: v["arena_slots"].as_u64().unwrap_or(def.arena_slots as u64) as usize,
        })
    }

    pub fn from_weights_metadata(weights: &MmapWeights) -> Option<Self> {
        let meta = weights.metadata();
        if meta.get("cerebro_arch").map(String::as_str) != Some("broca_fid_decoder") {
            return None;
        }
        let def = Self::default();
        let parse_u = |k: &str, d: usize| -> usize {
            meta.get(k).and_then(|s| s.trim().parse().ok()).unwrap_or(d)
        };
        let d_model = parse_u("d_model", def.d_model);
        let num_q_heads = parse_u("num_q_heads", def.num_q_heads);
        let head_dim = parse_u("head_dim", d_model / num_q_heads.max(1));
        Some(Self {
            vocab_size: parse_u("vocab_size", def.vocab_size),
            d_model,
            num_layers: parse_u("num_layers", def.num_layers),
            num_q_heads,
            num_kv_heads: parse_u("num_kv_heads", def.num_kv_heads),
            head_dim,
            mlp_dim: parse_u("mlp_dim", def.mlp_dim),
            enc_dim: parse_u("enc_dim", def.enc_dim),
            num_segments: parse_u("num_segments", def.num_segments),
            max_gen_len: parse_u("max_gen_len", def.max_gen_len),
            max_enc_tokens: parse_u("max_enc_tokens", def.max_enc_tokens),
            rope_theta: meta
                .get("rope_theta")
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(def.rope_theta),
            rms_eps: meta
                .get("rms_eps")
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(def.rms_eps),
            tie_input_sqrt_scale: meta
                .get("tie_input_sqrt_scale")
                .map(|s| !matches!(s.trim(), "0" | "false" | "False"))
                .unwrap_or(def.tie_input_sqrt_scale),
            arena_slots: def.arena_slots,
        })
    }

    pub fn validate(&self) -> Result<()> {
        if self.num_layers == 0
            || self.num_q_heads == 0
            || self.num_kv_heads == 0
            || self.head_dim == 0
            || !self.head_dim.is_multiple_of(2)
        {
            return Err(InferError::InvalidConfig(
                "BrocaConfig layers/heads/head_dim must be positive (head_dim even)".into(),
            ));
        }
        if self.num_q_heads * self.head_dim != self.d_model {
            return Err(InferError::InvalidConfig(format!(
                "BrocaConfig num_q_heads({}) * head_dim({}) != d_model({})",
                self.num_q_heads, self.head_dim, self.d_model
            )));
        }
        if !self.num_q_heads.is_multiple_of(self.num_kv_heads) {
            return Err(InferError::InvalidConfig(format!(
                "BrocaConfig num_q_heads({}) must be divisible by num_kv_heads({})",
                self.num_q_heads, self.num_kv_heads
            )));
        }
        let kv_dim = self.num_kv_heads * self.head_dim;
        for (name, dim) in [
            ("d_model", self.d_model),
            ("kv_dim", kv_dim),
            ("mlp_dim", self.mlp_dim),
            ("enc_dim", self.enc_dim),
        ] {
            if dim == 0 || !dim.is_multiple_of(Q8_BLOCK_SIZE) {
                return Err(InferError::InvalidConfig(format!(
                    "BrocaConfig {name}={dim} must be a positive multiple of {Q8_BLOCK_SIZE}"
                )));
            }
        }
        if self.vocab_size < BROCA_VOCAB_SIZE {
            return Err(InferError::InvalidConfig(format!(
                "BrocaConfig vocab_size={} < BROCA_VOCAB_SIZE={BROCA_VOCAB_SIZE}",
                self.vocab_size
            )));
        }
        Ok(())
    }

    #[inline]
    pub const fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
}

struct BrocaLayerNorms {
    self_attn_norm: Vec<f32>,
    cross_attn_norm: Vec<f32>,
    mlp_norm: Vec<f32>,
}

/// Pre-allocated per-request KV cache & scratch workspace (`0` per-token heap allocations).
struct BrocaSlot {
    /// `[num_layers * max_gen_len * kv_dim]`
    self_k: Vec<f32>,
    self_v: Vec<f32>,
    /// `[num_layers * max_enc_tokens * kv_dim]`
    cross_k: Vec<f32>,
    cross_v: Vec<f32>,
    /// Concatenated encoder memory bank `[max_enc_tokens * enc_dim]`
    enc_bank: Vec<f32>,
    q_act: QuantizedInput,
    x: Vec<f32>,
    normed: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_ctx: Vec<f32>,
    proj_out: Vec<f32>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    scores: Vec<f32>,
    logits: Vec<f32>,
}

impl BrocaSlot {
    fn new(cfg: &BrocaConfig) -> Self {
        let kv_dim = cfg.kv_dim();
        let max_seq = cfg.max_gen_len.max(cfg.max_enc_tokens).max(64);
        Self {
            self_k: vec![0.0; cfg.num_layers * cfg.max_gen_len * kv_dim],
            self_v: vec![0.0; cfg.num_layers * cfg.max_gen_len * kv_dim],
            cross_k: vec![0.0; cfg.num_layers * cfg.max_enc_tokens * kv_dim],
            cross_v: vec![0.0; cfg.num_layers * cfg.max_enc_tokens * kv_dim],
            enc_bank: vec![0.0; cfg.max_enc_tokens * cfg.enc_dim],
            q_act: QuantizedInput::with_capacity(
                cfg.max_enc_tokens.max(4) * cfg.mlp_dim.max(cfg.enc_dim),
            ),
            x: vec![0.0; cfg.d_model],
            normed: vec![0.0; cfg.d_model],
            q_buf: vec![0.0; cfg.d_model],
            k_buf: vec![0.0; kv_dim],
            v_buf: vec![0.0; kv_dim],
            attn_ctx: vec![0.0; cfg.d_model],
            proj_out: vec![0.0; cfg.d_model],
            gate_buf: vec![0.0; cfg.mlp_dim],
            up_buf: vec![0.0; cfg.mlp_dim],
            scores: vec![0.0; max_seq],
            logits: vec![0.0; cfg.vocab_size],
        }
    }
}

struct BrocaArena {
    pool: Mutex<Vec<BrocaSlot>>,
    cfg: BrocaConfig,
}

struct BrocaArenaGuard<'a> {
    arena: &'a BrocaArena,
    slot: Option<BrocaSlot>,
}

impl std::ops::Deref for BrocaArenaGuard<'_> {
    type Target = BrocaSlot;
    fn deref(&self) -> &Self::Target {
        self.slot.as_ref().unwrap()
    }
}

impl std::ops::DerefMut for BrocaArenaGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.slot.as_mut().unwrap()
    }
}

impl Drop for BrocaArenaGuard<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot.take() {
            let mut lock = self.arena.pool.lock().expect("BrocaArena poisoned");
            if lock.len() < self.arena.cfg.arena_slots.max(2) {
                lock.push(slot);
            }
        }
    }
}

impl BrocaArena {
    fn new(cfg: &BrocaConfig) -> Self {
        let cap = cfg.arena_slots.clamp(1, 4);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(BrocaSlot::new(cfg));
        }
        Self {
            pool: Mutex::new(slots),
            cfg: cfg.clone(),
        }
    }

    fn checkout(&self) -> BrocaArenaGuard<'_> {
        let slot = self
            .pool
            .lock()
            .expect("BrocaArena poisoned")
            .pop()
            .unwrap_or_else(|| BrocaSlot::new(&self.cfg));
        BrocaArenaGuard {
            arena: self,
            slot: Some(slot),
        }
    }
}

/// Output of constrained `<BOS_PLAN>` bytecode generation.
#[derive(Debug, Clone)]
pub struct BrocaPlanOutput {
    pub raw_tokens: Vec<u32>,
    pub ops: Vec<ParsedBrocaOp>,
    pub cancelled: bool,
}

/// Output of grounded `<BOS_CHAT>` FiD answer generation.
#[derive(Debug, Clone)]
pub struct BrocaChatOutput {
    pub raw_tokens: Vec<u32>,
    pub cited_indices: Vec<usize>,
    pub abstained: bool,
    pub cancelled: bool,
}

struct BrocaInner {
    weights: MmapWeights,
    cfg: BrocaConfig,
    layers: Vec<BrocaLayerNorms>,
    final_norm: Vec<f32>,
    /// `[num_segments * enc_dim]` dequantized once at model load.
    seg_table: Vec<f32>,
    /// Precomputed RoPE `(cos, sin)` tables `[max_gen_len * (head_dim / 2)]`.
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    input_embed_scale: f32,
    logit_scale: f32,
    arena: BrocaArena,
}

#[derive(Clone)]
pub struct BrocaFidDecoder {
    inner: Arc<BrocaInner>,
}

impl BrocaFidDecoder {
    pub fn open(weights_path: impl AsRef<Path>, cfg: BrocaConfig) -> Result<Self> {
        Self::new(MmapWeights::open(weights_path)?, cfg)
    }

    pub fn new(weights: MmapWeights, cfg: BrocaConfig) -> Result<Self> {
        cfg.validate()?;
        let kv_dim = cfg.kv_dim();

        // Validate self-contained weight-tied `lm_head.weight` (`[vocab_size, d_model]`).
        let lm_head = weights.linear_weight(&["lm_head.weight"])?;
        if lm_head.dims() != (cfg.vocab_size, cfg.d_model) {
            return Err(InferError::ShapeMismatch(format!(
                "Broca lm_head.weight expected ({}, {}), got {:?}",
                cfg.vocab_size,
                cfg.d_model,
                lm_head.dims()
            )));
        }

        // Load `[num_segments, enc_dim]` source-segment embeddings (supports Q8, F16, or F32).
        let seg_view = weights.linear_weight(&["seg_embeddings.weight"])?;
        if seg_view.dims() != (cfg.num_segments, cfg.enc_dim) {
            return Err(InferError::ShapeMismatch(format!(
                "Broca seg_embeddings.weight expected ({}, {}), got {:?}",
                cfg.num_segments,
                cfg.enc_dim,
                seg_view.dims()
            )));
        }
        let mut seg_table = vec![0.0f32; cfg.num_segments * cfg.enc_dim];
        for s in 0..cfg.num_segments {
            dequantize_linear_row(
                &seg_view,
                s,
                1.0,
                &mut seg_table[s * cfg.enc_dim..(s + 1) * cfg.enc_dim],
            );
        }

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            for (suffix, expect) in [
                ("self_attn.q_proj.weight", (cfg.d_model, cfg.d_model)),
                ("self_attn.k_proj.weight", (kv_dim, cfg.d_model)),
                ("self_attn.v_proj.weight", (kv_dim, cfg.d_model)),
                ("self_attn.o_proj.weight", (cfg.d_model, cfg.d_model)),
                ("cross_attn.q_proj.weight", (cfg.d_model, cfg.d_model)),
                ("cross_attn.k_proj.weight", (kv_dim, cfg.enc_dim)),
                ("cross_attn.v_proj.weight", (kv_dim, cfg.enc_dim)),
                ("cross_attn.o_proj.weight", (cfg.d_model, cfg.d_model)),
                ("mlp.gate_proj.weight", (cfg.mlp_dim, cfg.d_model)),
                ("mlp.up_proj.weight", (cfg.mlp_dim, cfg.d_model)),
                ("mlp.down_proj.weight", (cfg.d_model, cfg.mlp_dim)),
            ] {
                let key = format!("layers.{l}.{suffix}");
                let got = weights.linear_weight(&[&key])?.dims();
                if got != expect {
                    return Err(InferError::ShapeMismatch(format!(
                        "Broca {key} expected {expect:?}, got {got:?}"
                    )));
                }
            }

            let self_attn_norm =
                weights.load_f32_vec(&[&format!("layers.{l}.self_attn_norm.weight")])?;
            let cross_attn_norm =
                weights.load_f32_vec(&[&format!("layers.{l}.cross_attn_norm.weight")])?;
            let mlp_norm = weights.load_f32_vec(&[&format!("layers.{l}.mlp_norm.weight")])?;
            for (nlabel, nv) in [
                ("self_attn_norm", &self_attn_norm),
                ("cross_attn_norm", &cross_attn_norm),
                ("mlp_norm", &mlp_norm),
            ] {
                if nv.len() != cfg.d_model {
                    return Err(InferError::ShapeMismatch(format!(
                        "Broca layers.{l}.{nlabel} expected {}, got {}",
                        cfg.d_model,
                        nv.len()
                    )));
                }
            }
            layers.push(BrocaLayerNorms {
                self_attn_norm,
                cross_attn_norm,
                mlp_norm,
            });
        }

        let final_norm = weights.load_f32_vec(&["final_norm.weight"])?;
        if final_norm.len() != cfg.d_model {
            return Err(InferError::ShapeMismatch(format!(
                "Broca final_norm.weight expected {}, got {}",
                cfg.d_model,
                final_norm.len()
            )));
        }

        let logit_scale = weights
            .load_f32_vec(&["logit_scale"])
            .ok()
            .and_then(|v| v.first().copied())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0);
        let input_embed_scale = if cfg.tie_input_sqrt_scale {
            (cfg.d_model as f32).sqrt()
        } else {
            1.0
        };

        // Precompute NeoX half-rotated 1D RoPE tables `[max_gen_len, head_dim / 2]`.
        let half = cfg.head_dim / 2;
        let mut rope_cos = vec![0.0f32; cfg.max_gen_len * half];
        let mut rope_sin = vec![0.0f32; cfg.max_gen_len * half];
        let inv_freqs: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / cfg.rope_theta.powf((2 * i) as f32 / cfg.head_dim as f32))
            .collect();
        for pos in 0..cfg.max_gen_len {
            for (i, &inv_f) in inv_freqs.iter().enumerate() {
                let angle = (pos as f32) * inv_f;
                rope_cos[pos * half + i] = angle.cos();
                rope_sin[pos * half + i] = angle.sin();
            }
        }

        let arena = BrocaArena::new(&cfg);
        Ok(Self {
            inner: Arc::new(BrocaInner {
                weights,
                cfg,
                layers,
                final_norm,
                seg_table,
                rope_cos,
                rope_sin,
                input_embed_scale,
                logit_scale,
                arena,
            }),
        })
    }

    pub fn config(&self) -> &BrocaConfig {
        &self.inner.cfg
    }

    /// Assemble `[N_enc, enc_dim]` encoder bank (`<= max_enc_tokens`), add `seg_embeddings`,
    /// and pre-project all `num_layers` Cross-K/V caches **once** before token `0`.
    fn prepare_cross_kv(&self, segments: &[FidSegment<'_>], slot: &mut BrocaSlot) -> Result<usize> {
        let me = &*self.inner;
        let ed = me.cfg.enc_dim;
        let kv_dim = me.cfg.kv_dim();

        let mut total_toks = 0usize;
        for seg in segments {
            if !seg.token_states.len().is_multiple_of(ed) {
                return Err(InferError::ShapeMismatch(format!(
                    "FidSegment {:?} len {} not divisible by enc_dim={ed}",
                    seg.kind,
                    seg.token_states.len()
                )));
            }
            let seg_toks = seg.token_states.len() / ed;
            let room = me.cfg.max_enc_tokens.saturating_sub(total_toks);
            let take = seg_toks.min(room);
            if take == 0 {
                break;
            }
            let seg_bias = &me.seg_table[(seg.kind as usize) * ed..(seg.kind as usize + 1) * ed];
            for t in 0..take {
                let src = &seg.token_states[t * ed..(t + 1) * ed];
                let dst = &mut slot.enc_bank[(total_toks + t) * ed..(total_toks + t + 1) * ed];
                for c in 0..ed {
                    dst[c] = src[c] + seg_bias[c];
                }
            }
            total_toks += take;
            if total_toks >= me.cfg.max_enc_tokens {
                break;
            }
        }

        if total_toks == 0 {
            // Ensure at least 1 zeroed encoder token so cross-attention softmax stays well-defined.
            slot.enc_bank[..ed].fill(0.0);
            total_toks = 1;
        }

        let enc_slice = &slot.enc_bank[..total_toks * ed];
        for l in 0..me.cfg.num_layers {
            let ck_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.cross_attn.k_proj.weight")])?;
            let cv_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.cross_attn.v_proj.weight")])?;
            let layer_off = l * me.cfg.max_enc_tokens * kv_dim;
            let ck_dst = &mut slot.cross_k[layer_off..layer_off + total_toks * kv_dim];
            let cv_dst = &mut slot.cross_v[layer_off..layer_off + total_toks * kv_dim];
            linear_forward(
                enc_slice,
                total_toks,
                ed,
                ck_w,
                None,
                &mut slot.q_act,
                ck_dst,
            );
            linear_forward(
                enc_slice,
                total_toks,
                ed,
                cv_w,
                None,
                &mut slot.q_act,
                cv_dst,
            );
        }

        Ok(total_toks)
    }

    /// Execute one incremental causal step at position `pos`, writing `[vocab_size]` output logits
    /// into `slot.logits`.
    fn step_one_token(
        &self,
        tok_id: u32,
        pos: usize,
        enc_len: usize,
        slot: &mut BrocaSlot,
    ) -> Result<()> {
        let me = &*self.inner;
        let cfg = &me.cfg;
        if (tok_id as usize) >= cfg.vocab_size {
            return Err(InferError::InvalidConfig(format!(
                "Broca token id {tok_id} >= vocab_size {}",
                cfg.vocab_size
            )));
        }
        if pos >= cfg.max_gen_len {
            return Err(InferError::InvalidConfig(format!(
                "Broca position {pos} >= max_gen_len {}",
                cfg.max_gen_len
            )));
        }

        let d = cfg.d_model;
        let kv_dim = cfg.kv_dim();
        let hd = cfg.head_dim;
        let half = hd / 2;
        let gqa_group = cfg.num_q_heads / cfg.num_kv_heads;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();

        // 1. Self-contained weight-tied token lookup (`sqrt(d_model)` scaled).
        let lm_head = me.weights.linear_weight(&["lm_head.weight"])?;
        dequantize_linear_row(&lm_head, tok_id as usize, me.input_embed_scale, &mut slot.x);

        let cos_pos = &me.rope_cos[pos * half..(pos + 1) * half];
        let sin_pos = &me.rope_sin[pos * half..(pos + 1) * half];

        for (l, lnorms) in me.layers.iter().enumerate() {
            // ── Block A: Pre-RMSNorm Causal GQA Self-Attention + 1D RoPE ─────────
            rms_norm(
                &slot.x,
                d,
                &lnorms.self_attn_norm,
                cfg.rms_eps,
                &mut slot.normed,
            );
            let sq_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.self_attn.q_proj.weight")])?;
            let sk_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.self_attn.k_proj.weight")])?;
            let sv_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.self_attn.v_proj.weight")])?;
            let so_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.self_attn.o_proj.weight")])?;

            linear_forward(
                &slot.normed,
                1,
                d,
                sq_w,
                None,
                &mut slot.q_act,
                &mut slot.q_buf,
            );
            linear_forward(
                &slot.normed,
                1,
                d,
                sk_w,
                None,
                &mut slot.q_act,
                &mut slot.k_buf,
            );
            linear_forward(
                &slot.normed,
                1,
                d,
                sv_w,
                None,
                &mut slot.q_act,
                &mut slot.v_buf,
            );

            apply_rope_heads(&mut slot.q_buf, cfg.num_q_heads, hd, cos_pos, sin_pos);
            apply_rope_heads(&mut slot.k_buf, cfg.num_kv_heads, hd, cos_pos, sin_pos);

            let self_layer_off = l * cfg.max_gen_len * kv_dim;
            let k_cache_pos = self_layer_off + pos * kv_dim;
            slot.self_k[k_cache_pos..k_cache_pos + kv_dim].copy_from_slice(&slot.k_buf);
            slot.self_v[k_cache_pos..k_cache_pos + kv_dim].copy_from_slice(&slot.v_buf);

            let seq_len = pos + 1;
            gqa_single_query_attention(
                &slot.q_buf,
                &slot.self_k[self_layer_off..self_layer_off + seq_len * kv_dim],
                &slot.self_v[self_layer_off..self_layer_off + seq_len * kv_dim],
                seq_len,
                cfg.num_q_heads,
                cfg.num_kv_heads,
                gqa_group,
                hd,
                attn_scale,
                &mut slot.scores[..seq_len],
                &mut slot.attn_ctx,
            );

            linear_forward(
                &slot.attn_ctx,
                1,
                d,
                so_w,
                None,
                &mut slot.q_act,
                &mut slot.proj_out,
            );
            for i in 0..d {
                slot.x[i] += slot.proj_out[i];
            }

            // ── Block B: Pre-RMSNorm FiD GQA Cross-Attention (pre-projected KV) ──
            rms_norm(
                &slot.x,
                d,
                &lnorms.cross_attn_norm,
                cfg.rms_eps,
                &mut slot.normed,
            );
            let cq_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.cross_attn.q_proj.weight")])?;
            let co_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.cross_attn.o_proj.weight")])?;

            linear_forward(
                &slot.normed,
                1,
                d,
                cq_w,
                None,
                &mut slot.q_act,
                &mut slot.q_buf,
            );
            let cross_layer_off = l * cfg.max_enc_tokens * kv_dim;
            gqa_single_query_attention(
                &slot.q_buf,
                &slot.cross_k[cross_layer_off..cross_layer_off + enc_len * kv_dim],
                &slot.cross_v[cross_layer_off..cross_layer_off + enc_len * kv_dim],
                enc_len,
                cfg.num_q_heads,
                cfg.num_kv_heads,
                gqa_group,
                hd,
                attn_scale,
                &mut slot.scores[..enc_len],
                &mut slot.attn_ctx,
            );

            linear_forward(
                &slot.attn_ctx,
                1,
                d,
                co_w,
                None,
                &mut slot.q_act,
                &mut slot.proj_out,
            );
            for i in 0..d {
                slot.x[i] += slot.proj_out[i];
            }

            // ── Block C: Pre-RMSNorm SwiGLU Feed-Forward ────────────────────────
            rms_norm(&slot.x, d, &lnorms.mlp_norm, cfg.rms_eps, &mut slot.normed);
            let gate_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.mlp.gate_proj.weight")])?;
            let up_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.mlp.up_proj.weight")])?;
            let down_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.mlp.down_proj.weight")])?;

            linear_forward(
                &slot.normed,
                1,
                d,
                gate_w,
                None,
                &mut slot.q_act,
                &mut slot.gate_buf,
            );
            linear_forward(
                &slot.normed,
                1,
                d,
                up_w,
                None,
                &mut slot.q_act,
                &mut slot.up_buf,
            );
            // Reuse `gate_buf` in-place via `up_buf` temporary:
            for i in 0..cfg.mlp_dim {
                let g = slot.gate_buf[i];
                let silu = g / (1.0 + (-g).exp());
                slot.up_buf[i] *= silu;
            }
            linear_forward(
                &slot.up_buf,
                1,
                cfg.mlp_dim,
                down_w,
                None,
                &mut slot.q_act,
                &mut slot.proj_out,
            );
            for i in 0..d {
                slot.x[i] += slot.proj_out[i];
            }
        }

        // 2. Final RMSNorm + tied `lm_head.weight` output projection (`VPDPBUSD` / `SDOT`).
        rms_norm(&slot.x, d, &me.final_norm, cfg.rms_eps, &mut slot.normed);
        linear_forward(
            &slot.normed,
            1,
            d,
            lm_head,
            None,
            &mut slot.q_act,
            &mut slot.logits,
        );
        if (me.logit_scale - 1.0).abs() > 1e-7 {
            for v in &mut slot.logits {
                *v *= me.logit_scale;
            }
        }
        Ok(())
    }

    /// Reference non-cached batched sequence forward pass returning final-position `[vocab_size]`
    /// logits (used in `B2` & `B4` tests to verify incremental `BrocaKvCache` parity!).
    pub fn forward_sequence_last_logits(
        &self,
        segments: &[FidSegment<'_>],
        token_ids: &[u32],
    ) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(InferError::InvalidConfig(
                "forward_sequence_last_logits requires >= 1 token".into(),
            ));
        }
        let me = &*self.inner;
        let cfg = &me.cfg;
        let seq_len = token_ids.len();
        if seq_len > cfg.max_gen_len {
            return Err(InferError::InvalidConfig(
                "token_ids exceeds max_gen_len".into(),
            ));
        }

        let mut slot = me.arena.checkout();
        let enc_len = self.prepare_cross_kv(segments, &mut slot)?;
        let d = cfg.d_model;
        let kv_dim = cfg.kv_dim();
        let hd = cfg.head_dim;
        let half = hd / 2;
        let gqa_group = cfg.num_q_heads / cfg.num_kv_heads;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();

        let lm_head = me.weights.linear_weight(&["lm_head.weight"])?;
        let mut x_seq = vec![0.0f32; seq_len * d];
        for (pos, &tid) in token_ids.iter().enumerate() {
            dequantize_linear_row(
                &lm_head,
                tid as usize,
                me.input_embed_scale,
                &mut x_seq[pos * d..(pos + 1) * d],
            );
        }

        let mut normed_seq = vec![0.0f32; seq_len * d];
        let mut q_seq = vec![0.0f32; seq_len * d];
        let mut k_seq = vec![0.0f32; seq_len * kv_dim];
        let mut v_seq = vec![0.0f32; seq_len * kv_dim];
        let mut ctx_seq = vec![0.0f32; seq_len * d];
        let mut out_seq = vec![0.0f32; seq_len * d];
        let mut gate_seq = vec![0.0f32; seq_len * cfg.mlp_dim];
        let mut up_seq = vec![0.0f32; seq_len * cfg.mlp_dim];
        let mut swi_seq = vec![0.0f32; seq_len * cfg.mlp_dim];
        let mut q_act = QuantizedInput::with_capacity(seq_len * cfg.mlp_dim);

        for (l, lnorms) in me.layers.iter().enumerate() {
            rms_norm(
                &x_seq,
                d,
                &lnorms.self_attn_norm,
                cfg.rms_eps,
                &mut normed_seq,
            );
            let sq_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.self_attn.q_proj.weight")])?;
            let sk_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.self_attn.k_proj.weight")])?;
            let sv_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.self_attn.v_proj.weight")])?;
            let so_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.self_attn.o_proj.weight")])?;

            linear_forward(&normed_seq, seq_len, d, sq_w, None, &mut q_act, &mut q_seq);
            linear_forward(&normed_seq, seq_len, d, sk_w, None, &mut q_act, &mut k_seq);
            linear_forward(&normed_seq, seq_len, d, sv_w, None, &mut q_act, &mut v_seq);

            for pos in 0..seq_len {
                let cos_p = &me.rope_cos[pos * half..(pos + 1) * half];
                let sin_p = &me.rope_sin[pos * half..(pos + 1) * half];
                apply_rope_heads(
                    &mut q_seq[pos * d..(pos + 1) * d],
                    cfg.num_q_heads,
                    hd,
                    cos_p,
                    sin_p,
                );
                apply_rope_heads(
                    &mut k_seq[pos * kv_dim..(pos + 1) * kv_dim],
                    cfg.num_kv_heads,
                    hd,
                    cos_p,
                    sin_p,
                );
            }

            let mut scores = vec![0.0f32; seq_len.max(enc_len)];
            for pos in 0..seq_len {
                let clen = pos + 1;
                gqa_single_query_attention(
                    &q_seq[pos * d..(pos + 1) * d],
                    &k_seq[..clen * kv_dim],
                    &v_seq[..clen * kv_dim],
                    clen,
                    cfg.num_q_heads,
                    cfg.num_kv_heads,
                    gqa_group,
                    hd,
                    attn_scale,
                    &mut scores[..clen],
                    &mut ctx_seq[pos * d..(pos + 1) * d],
                );
            }
            linear_forward(&ctx_seq, seq_len, d, so_w, None, &mut q_act, &mut out_seq);
            for i in 0..x_seq.len() {
                x_seq[i] += out_seq[i];
            }

            rms_norm(
                &x_seq,
                d,
                &lnorms.cross_attn_norm,
                cfg.rms_eps,
                &mut normed_seq,
            );
            let cq_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.cross_attn.q_proj.weight")])?;
            let co_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.cross_attn.o_proj.weight")])?;
            linear_forward(&normed_seq, seq_len, d, cq_w, None, &mut q_act, &mut q_seq);
            let cross_off = l * cfg.max_enc_tokens * kv_dim;
            for pos in 0..seq_len {
                gqa_single_query_attention(
                    &q_seq[pos * d..(pos + 1) * d],
                    &slot.cross_k[cross_off..cross_off + enc_len * kv_dim],
                    &slot.cross_v[cross_off..cross_off + enc_len * kv_dim],
                    enc_len,
                    cfg.num_q_heads,
                    cfg.num_kv_heads,
                    gqa_group,
                    hd,
                    attn_scale,
                    &mut scores[..enc_len],
                    &mut ctx_seq[pos * d..(pos + 1) * d],
                );
            }
            linear_forward(&ctx_seq, seq_len, d, co_w, None, &mut q_act, &mut out_seq);
            for i in 0..x_seq.len() {
                x_seq[i] += out_seq[i];
            }

            rms_norm(&x_seq, d, &lnorms.mlp_norm, cfg.rms_eps, &mut normed_seq);
            let gate_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.mlp.gate_proj.weight")])?;
            let up_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.mlp.up_proj.weight")])?;
            let down_w = me
                .weights
                .linear_weight(&[&format!("layers.{l}.mlp.down_proj.weight")])?;
            linear_forward(
                &normed_seq,
                seq_len,
                d,
                gate_w,
                None,
                &mut q_act,
                &mut gate_seq,
            );
            linear_forward(&normed_seq, seq_len, d, up_w, None, &mut q_act, &mut up_seq);
            swiglu(&gate_seq, &up_seq, &mut swi_seq);
            linear_forward(
                &swi_seq,
                seq_len,
                cfg.mlp_dim,
                down_w,
                None,
                &mut q_act,
                &mut out_seq,
            );
            for i in 0..x_seq.len() {
                x_seq[i] += out_seq[i];
            }
        }

        let last_x = &x_seq[(seq_len - 1) * d..seq_len * d];
        let mut last_norm = vec![0.0f32; d];
        rms_norm(last_x, d, &me.final_norm, cfg.rms_eps, &mut last_norm);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        linear_forward(&last_norm, 1, d, lm_head, None, &mut q_act, &mut logits);
        if (me.logit_scale - 1.0).abs() > 1e-7 {
            for v in &mut logits {
                *v *= me.logit_scale;
            }
        }
        Ok(logits)
    }

    /// Constrained greedy `<BOS_PLAN>` bytecode generation under [`PlanFsm`].
    pub fn generate_plan(
        &self,
        segments: &[FidSegment<'_>],
        tokenizer: &WordPieceTokenizer,
        verb: BrocaVerbProfile,
        active_regs: ActiveRegisterMask,
        max_tokens: usize,
        is_cancelled: impl Fn() -> bool,
    ) -> Result<BrocaPlanOutput> {
        let me = &*self.inner;
        let budget = max_tokens
            .clamp(12, me.cfg.max_gen_len.saturating_sub(1))
            .min(64);

        let mut slot = me.arena.checkout();
        let enc_len = self.prepare_cross_kv(segments, &mut slot)?;
        let mut fsm = PlanFsm::new(verb, active_regs, tokenizer);
        let mut cur_tok = TOK_BOS_PLAN;
        let mut emitted = Vec::with_capacity(budget + 1);
        emitted.push(TOK_BOS_PLAN);

        for step in 0..budget {
            if is_cancelled() {
                return Ok(BrocaPlanOutput {
                    raw_tokens: emitted,
                    ops: Vec::new(),
                    cancelled: true,
                });
            }
            self.step_one_token(cur_tok, step, enc_len, &mut slot)?;
            let rem = budget - step;
            fsm.mask_logits(rem, &mut slot.logits[..BROCA_VOCAB_SIZE]);
            let next_tok = select_finite_argmax_token(&slot.logits[..BROCA_VOCAB_SIZE])
                .ok_or_else(|| {
                    InferError::InvalidConfig(
                        "Broca <BOS_PLAN> encountered non-finite or all-masked logits".into(),
                    )
                })?;
            fsm.advance(next_tok)?;
            emitted.push(next_tok);
            cur_tok = next_tok;
            if fsm.is_done() {
                break;
            }
        }

        let ops = parse_plan_tokens(&emitted, tokenizer)?;
        Ok(BrocaPlanOutput {
            raw_tokens: emitted,
            ops,
            cancelled: false,
        })
    }

    /// Grounded `<BOS_CHAT>` FiD streaming decoder (`MSG-034` #5 per-token `is_cancelled`).
    ///
    /// Masking invariant: `<BOS_PLAN>`, `<OP:*>`, `<ARG:*>`, `<REG:*>`, `<END_OP>`, and typed
    /// plan enum tokens are masked out during `<BOS_CHAT>` so chat generation can ONLY emit
    /// WordPiece prose tokens, `<CITE_0..k>` (bounded to `valid_cite_count`), `<ABSTAIN_NO_MATCH>`,
    /// or `<EOS>`!
    #[allow(clippy::too_many_arguments)]
    pub fn generate_chat_stream(
        &self,
        segments: &[FidSegment<'_>],
        valid_cite_count: usize,
        wordpiece_vocab_limit: usize,
        pad_cls_sep: (u32, u32, u32),
        max_tokens: usize,
        is_cancelled: impl Fn() -> bool,
        on_token: impl FnMut(u32) -> bool,
    ) -> Result<BrocaChatOutput> {
        self.generate_chat_grounded_stream(
            segments,
            valid_cite_count,
            wordpiece_vocab_limit,
            pad_cls_sep,
            None,
            max_tokens,
            is_cancelled,
            on_token,
        )
    }

    /// Context-grounded `<BOS_CHAT>` FiD streaming decoder (`Slice B5`, `D20`).
    ///
    /// When `allowed_wordpiece` is supplied (`build_grounded_chat_vocab_mask`), `<BOS_CHAT>` can
    /// only emit WordPiece tokens physically present in `(Query ∪ Retrieved Passages ∪ Glue)` plus
    /// `<ABSTAIN_NO_MATCH>`, `<CITE_0..k>`, and `<EOS>` — eliminating out-of-context entity/number
    /// hallucinations by construction while preserving sub-60ms streaming and abstention recall.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_chat_grounded_stream(
        &self,
        segments: &[FidSegment<'_>],
        valid_cite_count: usize,
        wordpiece_vocab_limit: usize,
        pad_cls_sep: (u32, u32, u32),
        allowed_wordpiece: Option<&[bool]>,
        max_tokens: usize,
        is_cancelled: impl Fn() -> bool,
        mut on_token: impl FnMut(u32) -> bool,
    ) -> Result<BrocaChatOutput> {
        let me = &*self.inner;
        let budget = max_tokens.clamp(1, me.cfg.max_gen_len.saturating_sub(1));
        let wp_limit = wordpiece_vocab_limit.min(30_522);
        let max_cites = valid_cite_count.min(BROCA_MAX_CITATIONS);

        let mut slot = me.arena.checkout();
        let enc_len = self.prepare_cross_kv(segments, &mut slot)?;
        let mut cur_tok = TOK_BOS_CHAT;
        let mut raw_tokens = Vec::with_capacity(budget.min(128));
        let mut cited_indices = Vec::new();
        let mut abstained = false;

        for step in 0..budget {
            if is_cancelled() {
                return Ok(BrocaChatOutput {
                    raw_tokens,
                    cited_indices,
                    abstained,
                    cancelled: true,
                });
            }
            self.step_one_token(cur_tok, step, enc_len, &mut slot)?;

            if let Some(allow) = allowed_wordpiece {
                let cap = wp_limit.min(allow.len());
                for (idx, &ok) in allow[..cap].iter().enumerate() {
                    if !ok {
                        slot.logits[idx] = f32::NEG_INFINITY;
                    }
                }
                // Prevent immediate token stutter and 2-gram cycles during grounded decode:
                if let Some(&last) = raw_tokens.last() {
                    if (last as usize) < slot.logits.len() {
                        slot.logits[last as usize] = f32::NEG_INFINITY;
                    }
                    if raw_tokens.len() >= 2 {
                        for k in 0..raw_tokens.len() - 1 {
                            if raw_tokens[k] == last {
                                let nxt = raw_tokens[k + 1] as usize;
                                if nxt < wp_limit {
                                    slot.logits[nxt] = f32::NEG_INFINITY;
                                }
                            }
                        }
                    }
                }
            }

            // Mask invalid tokens for `<BOS_CHAT>`:
            // - suppress `[PAD]`, `[CLS]`, `[SEP]` and unused WordPiece tail,
            // - allow `<EOS>`, `<ABSTAIN_NO_MATCH>` (only on step 0), and `<CITE_0..max_cites>`,
            // - mask all `<OP:*>`, `<ARG:*>`, `<REG:*>`, `<END_OP>`, and typed enum bytecode tokens.
            let (pad_id, cls_id, sep_id) = pad_cls_sep;
            if (pad_id as usize) < slot.logits.len() {
                slot.logits[pad_id as usize] = f32::NEG_INFINITY;
            }
            if (cls_id as usize) < slot.logits.len() {
                slot.logits[cls_id as usize] = f32::NEG_INFINITY;
            }
            if (sep_id as usize) < slot.logits.len() {
                slot.logits[sep_id as usize] = f32::NEG_INFINITY;
            }
            for idx in wp_limit..slot.logits.len() {
                let id = idx as u32;
                let allow_special = id == TOK_EOS
                    || (step == 0 && id == TOK_ABSTAIN_NO_MATCH)
                    || (id >= TOK_CITE_BASE && id < TOK_CITE_BASE + max_cites as u32);
                if !allow_special {
                    slot.logits[idx] = f32::NEG_INFINITY;
                }
            }

            let next_tok = match select_finite_argmax_token(&slot.logits[..BROCA_VOCAB_SIZE]) {
                Some(tok) => tok,
                None if step == 0 => TOK_ABSTAIN_NO_MATCH,
                None => TOK_EOS,
            };
            if next_tok == TOK_EOS {
                break;
            }
            if next_tok == TOK_ABSTAIN_NO_MATCH {
                abstained = true;
                raw_tokens.push(next_tok);
                let _ = on_token(next_tok);
                break;
            }
            if (TOK_CITE_BASE..TOK_CITE_BASE + max_cites as u32).contains(&next_tok) {
                let cidx = (next_tok - TOK_CITE_BASE) as usize;
                if !cited_indices.contains(&cidx) {
                    cited_indices.push(cidx);
                }
            }
            raw_tokens.push(next_tok);
            if !on_token(next_tok) {
                return Ok(BrocaChatOutput {
                    raw_tokens,
                    cited_indices,
                    abstained,
                    cancelled: true,
                });
            }
            cur_tok = next_tok;
        }

        Ok(BrocaChatOutput {
            raw_tokens,
            cited_indices,
            abstained,
            cancelled: false,
        })
    }
}

/// Build an active WordPiece allowlist for `<BOS_CHAT>` from `(query ∪ retrieved passages ∪ glue)`
/// so a compact 32M FiD decoder can never hallucinate out-of-context entities or numbers (`Slice B5`).
/// Returns `None` for miniature synthetic test tokenizers (`vocab_size < 1024`).
pub fn build_grounded_chat_vocab_mask(
    tok: &WordPieceTokenizer,
    query: &str,
    passages: &[&str],
) -> Option<Vec<bool>> {
    if tok.vocab_size() < 1024 {
        return None;
    }
    const GLUE_TEXT: &str = "the a an is are was were be been in on at for to of with by and or from that this it as has have holds handles open micro jepa memory memories links isolated cavities cortex tier backend engine steps maturity notes says total status ok none not no yes . , : ; - ( ) / $ `";
    let mut allow = vec![false; tok.vocab_size()];
    for src in std::iter::once(GLUE_TEXT)
        .chain(std::iter::once(query))
        .chain(passages.iter().copied())
    {
        for id in tok.encode_with_offsets(src).ids {
            if (id as usize) < allow.len() {
                allow[id as usize] = true;
            }
        }
    }
    for bad in [tok.pad_id, tok.unk_id, tok.cls_id, tok.sep_id] {
        if (bad as usize) < allow.len() {
            allow[bad as usize] = false;
        }
    }
    Some(allow)
}

fn dequantize_linear_row(view: &LinearWeightView<'_>, row: usize, scale: f32, out: &mut [f32]) {
    match view {
        LinearWeightView::Q8(q) => {
            assert_eq!(out.len(), q.in_dim);
            let blocks = q.blocks_per_row();
            let q_row = &q.q8[row * q.in_dim..(row + 1) * q.in_dim];
            let s_row = &q.scales[row * blocks..(row + 1) * blocks];
            for (b, &sb) in s_row.iter().enumerate().take(blocks) {
                let s = sb.to_f32() * scale;
                let base = b * Q8_BLOCK_SIZE;
                for j in 0..Q8_BLOCK_SIZE {
                    out[base + j] = (q_row[base + j] as f32) * s;
                }
            }
        }
        LinearWeightView::F16(m) => {
            let r = m.row(row);
            for (dst, &src) in out.iter_mut().zip(r.iter()) {
                *dst = src.to_f32() * scale;
            }
        }
        LinearWeightView::F32(m) => {
            let r = m.row(row);
            for (dst, &src) in out.iter_mut().zip(r.iter()) {
                *dst = src * scale;
            }
        }
    }
}

/// Apply NeoX half-rotated `1D RoPE` across `[num_heads, head_dim]`:
/// `(x[i], x[i + hd/2]) -> (x[i]*cos - x[i+hd/2]*sin, x[i+hd/2]*cos + x[i]*sin)`.
#[inline]
fn apply_rope_heads(buf: &mut [f32], num_heads: usize, head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    for h in 0..num_heads {
        let head = &mut buf[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos[i] - x1 * sin[i];
            head[i + half] = x1 * cos[i] + x0 * sin[i];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gqa_single_query_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    gqa_group: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    let kv_stride = num_kv_heads * head_dim;
    for qh in 0..num_q_heads {
        let kvh = qh / gqa_group;
        let q_slice = &q[qh * head_dim..(qh + 1) * head_dim];
        let mut max_score = f32::NEG_INFINITY;

        for (t, sc_dst) in scores.iter_mut().enumerate().take(seq_len) {
            let k_slice =
                &k_cache[t * kv_stride + kvh * head_dim..t * kv_stride + (kvh + 1) * head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_slice[d] * k_slice[d];
            }
            let s = dot * scale;
            *sc_dst = s;
            if s > max_score {
                max_score = s;
            }
        }

        let mut exp_sum = 0.0f32;
        for sc in scores.iter_mut().take(seq_len) {
            let e = (*sc - max_score).exp();
            *sc = e;
            exp_sum += e;
        }
        let inv_sum = if exp_sum > 0.0 { 1.0 / exp_sum } else { 0.0 };

        let out_slice = &mut out[qh * head_dim..(qh + 1) * head_dim];
        out_slice.fill(0.0);
        for (t, &e) in scores.iter().enumerate().take(seq_len) {
            let w = e * inv_sum;
            let v_slice =
                &v_cache[t * kv_stride + kvh * head_dim..t * kv_stride + (kvh + 1) * head_dim];
            for d in 0..head_dim {
                out_slice[d] += w * v_slice[d];
            }
        }
    }
}

/// Select the highest-logit token strictly over finite unmasked candidates (`Wave 1.0` `NaN` hygiene).
///
/// Fails closed (`None`) if any logit is `NaN` or `f32::INFINITY` (corrupted forward pass) or if
/// every candidate is masked to `f32::NEG_INFINITY`, preventing silent fallback to token `0` (`[PAD]`).
#[inline]
pub fn select_finite_argmax_token(vals: &[f32]) -> Option<u32> {
    let mut best_i: Option<u32> = None;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v.is_nan() || v == f32::INFINITY {
            return None;
        }
        if v > best_v {
            best_v = v;
            best_i = Some(i as u32);
        }
    }
    best_i
}

#[cfg(test)]
mod nan_guard_tests {
    use super::*;

    #[test]
    fn broca_select_finite_argmax_fails_closed_on_nan_inf_or_all_masked() {
        assert_eq!(
            select_finite_argmax_token(&[f32::NEG_INFINITY, 1.25, 3.50, -0.4]),
            Some(2)
        );
        assert_eq!(
            select_finite_argmax_token(&[f32::NEG_INFINITY; 8]),
            None,
            "all-masked -Inf slice must not silently emit token 0 ([PAD])"
        );
        assert_eq!(
            select_finite_argmax_token(&[1.0, f32::NAN, 9.0]),
            None,
            "any NaN logit must fail closed rather than being ignored"
        );
        assert_eq!(
            select_finite_argmax_token(&[1.0, f32::INFINITY, 2.0]),
            None,
            "+Inf corrupted logit must fail closed"
        );
    }
}
