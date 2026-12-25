//! Pure-Rust Multi-Width `BertJepaEncoder` / `BgeSmallEncoder` Text Encoder (`Slice I1`, `Slice P1`, `D18`, `D19`).
//!
//! ### Exact Parity & Multi-Tier Contract (`MSG-017` §1, `RFC-PLATONIC-02` §2.1)
//! - **Tier-1 `BAAI/bge-small-en-v1.5` (`33M`):** `hidden_size = 384, 12L, 12H (head_dim = 32)`,
//!   `intermediate_size = 1536`, Post-`LayerNorm(eps = 1e-12)`, exact `erf` `GELU`, `has_bias = true`,
//!   `Pooling::Cls` + L2 norm (`v / (norm + 1e-12)`).
//! - **Tier-2/3 Platonic Good-View `BertJepaEncoder` (`33M` / `109M`):** `.safetensors` `__metadata__`
//!   or `config.json`-driven widths (`192 | 384 | 768`, `head_dim = 32 | 64`), `LayerNorm | RmsNorm`,
//!   `ErfGelu | SwiGlu`, Post-Norm or Pre-Norm, optional bias-free projections, and Matryoshka
//!   spectral prefix readout (`truncate_dim = Some(384)` or `embed_one_matryoshka(&text, 384)`).

use std::{path::Path, sync::Arc};

use serde::{Deserialize, Serialize};

use crate::{
    arena::ArenaPool,
    kernels::{
        add_and_layer_norm_inplace, flash_attention_cpu, gelu_erf_inplace, l2_normalize_inplace,
        layer_norm, linear_forward, matmul_q8, quantize_activations_q8, rms_norm, swiglu,
    },
    pack::{LinearWeightView, MmapWeights},
    tokenizer::{BatchEncoding, TokenizedSequence, WordPieceTokenizer},
    InferError, Result,
};

/// Single-pass pre-pool token hidden matrix + `[CLS]` embedding (`Slice B1`, `RFC-BROCA-01` §1.2).
#[derive(Debug, Clone)]
pub struct EncodedTextSequence {
    /// L2-normalized `[output_dim]` `[CLS]` vector (`1.000000` bit-exact parity with `embed_one`).
    pub cls_norm: Vec<f32>,
    /// Final normalized pre-pool hidden states `[tokens.ids.len() * hidden_size]`.
    pub token_states: Vec<f32>,
    pub hidden_size: usize,
    pub tokens: TokenizedSequence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BertNormKind {
    #[default]
    #[serde(alias = "layernorm", alias = "LayerNorm")]
    LayerNorm,
    #[serde(alias = "rmsnorm", alias = "RMSNorm", alias = "rms_norm")]
    RmsNorm,
}

impl BertNormKind {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "rmsnorm" | "rms_norm" | "rms" => Self::RmsNorm,
            _ => Self::LayerNorm,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BertActKind {
    #[default]
    #[serde(alias = "gelu", alias = "erf_gelu", alias = "ErfGelu")]
    ErfGelu,
    #[serde(alias = "swiglu", alias = "SwiGlu", alias = "silu")]
    SwiGlu,
}

impl BertActKind {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "swiglu" | "swi_glu" | "silu" => Self::SwiGlu,
            _ => Self::ErfGelu,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BertConfig {
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_num_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_ln_eps")]
    pub layer_norm_eps: f32,
    #[serde(default)]
    pub norm_kind: BertNormKind,
    #[serde(default)]
    pub act_kind: BertActKind,
    #[serde(default = "default_true")]
    pub has_bias: bool,
    #[serde(default)]
    pub pre_norm: bool,
    #[serde(default)]
    pub truncate_dim: Option<usize>,
}

fn default_vocab_size() -> usize {
    30_522
}
fn default_hidden_size() -> usize {
    384
}
fn default_num_layers() -> usize {
    12
}
fn default_num_heads() -> usize {
    12
}
fn default_intermediate_size() -> usize {
    1_536
}
fn default_max_pos() -> usize {
    512
}
fn default_ln_eps() -> f32 {
    1e-12
}
const fn default_true() -> bool {
    true
}

impl Default for BertConfig {
    fn default() -> Self {
        Self::bge_small_en_v1_5()
    }
}

impl BertConfig {
    pub fn bge_small_en_v1_5() -> Self {
        Self {
            vocab_size: 30_522,
            hidden_size: 384,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            intermediate_size: 1_536,
            max_position_embeddings: 512,
            layer_norm_eps: 1e-12,
            norm_kind: BertNormKind::LayerNorm,
            act_kind: BertActKind::ErfGelu,
            has_bias: true,
            pre_norm: false,
            truncate_dim: None,
        }
    }

    /// `109M` Tier-2/3 Good-View Text-JEPA (`768d, 12L, 12H x head_dim=64`, Pre-`RMSNorm`,
    /// bias-free `SwiGLU`, optional Matryoshka top-`384d` spectral slice).
    pub fn platonic_text_109m(truncate_dim: Option<usize>) -> Self {
        Self {
            vocab_size: 30_522,
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            intermediate_size: 2_048,
            max_position_embeddings: 512,
            layer_norm_eps: 1e-6,
            norm_kind: BertNormKind::RmsNorm,
            act_kind: BertActKind::SwiGlu,
            has_bias: false,
            pre_norm: true,
            truncate_dim,
        }
    }

    /// Parse encoder architecture directly from `.safetensors` `"__metadata__"` when present
    /// (`RFC-PLATONIC-02` §2.1). Preserved automatically across `.q8.safetensors` packing!
    pub fn from_weights_metadata(weights: &MmapWeights) -> Option<Self> {
        let meta = weights.metadata();
        if !meta.contains_key("hidden_size") && !meta.contains_key("cerebro_arch") {
            return None;
        }
        let parse_usize = |k: &str, def: usize| -> usize {
            meta.get(k)
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(def)
        };
        let parse_bool = |k: &str, def: bool| -> bool {
            match meta
                .get(k)
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("true" | "1" | "yes") => true,
                Some("false" | "0" | "no") => false,
                _ => def,
            }
        };
        let hidden_size = parse_usize("hidden_size", 384);
        let default_heads = if hidden_size >= 768 {
            hidden_size / 64
        } else {
            (hidden_size / 32).max(1)
        };
        let norm_kind = meta
            .get("norm_kind")
            .map(|s| BertNormKind::parse(s))
            .unwrap_or(BertNormKind::LayerNorm);
        let act_kind = meta
            .get("act_kind")
            .map(|s| BertActKind::parse(s))
            .unwrap_or(BertActKind::ErfGelu);
        let default_inter = if act_kind == BertActKind::SwiGlu {
            ((hidden_size * 8 / 3).div_ceil(64)) * 64
        } else {
            hidden_size * 4
        };
        let truncate_dim = meta
            .get("truncate_dim")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&d| d > 0);

        Some(Self {
            vocab_size: parse_usize("vocab_size", 30_522),
            hidden_size,
            num_hidden_layers: parse_usize("num_hidden_layers", 12),
            num_attention_heads: parse_usize("num_attention_heads", default_heads),
            intermediate_size: parse_usize("intermediate_size", default_inter),
            max_position_embeddings: parse_usize("max_position_embeddings", 512),
            layer_norm_eps: meta
                .get("layer_norm_eps")
                .and_then(|v| v.trim().parse::<f32>().ok())
                .unwrap_or(if norm_kind == BertNormKind::RmsNorm {
                    1e-6
                } else {
                    1e-12
                }),
            norm_kind,
            act_kind,
            has_bias: parse_bool("has_bias", norm_kind == BertNormKind::LayerNorm),
            pre_norm: parse_bool("pre_norm", norm_kind == BertNormKind::RmsNorm),
            truncate_dim,
        })
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice(bytes)?)
    }

    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())?;
        Self::from_json_bytes(&bytes)
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads.max(1)
    }

    #[inline]
    pub fn output_dim(&self) -> usize {
        match self.truncate_dim {
            Some(d) if d > 0 && d < self.hidden_size => d,
            _ => self.hidden_size,
        }
    }
}

struct BertLayerMeta {
    q_key: String,
    k_key: String,
    v_key: String,
    attn_out_key: String,
    gate_key: Option<String>,
    inter_key: String,
    ffn_out_key: String,

    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    attn_out_bias: Option<Vec<f32>>,
    attn_norm_w: Vec<f32>,
    attn_norm_b: Vec<f32>,
    gate_bias: Option<Vec<f32>>,
    inter_bias: Option<Vec<f32>>,
    ffn_out_bias: Option<Vec<f32>>,
    out_norm_w: Vec<f32>,
    out_norm_b: Vec<f32>,
}

/// Thread-safe, zero-allocation pure-Rust BERT / `BGE-small` / multi-width `BertJepaEncoder` (`Clone` via `Arc`).
#[derive(Clone)]
pub struct BgeSmallEncoder {
    inner: Arc<BgeSmallInner>,
}

/// Dynamic config-driven multi-width Platonic Text-JEPA encoder alias (`192d | 384d | 768d`, `Slice P1`).
pub type BertJepaEncoder = BgeSmallEncoder;

struct BgeSmallInner {
    cfg: BertConfig,
    tokenizer: WordPieceTokenizer,
    weights: MmapWeights,
    arenas: ArenaPool,
    word_emb_key: String,
    pos_emb_key: String,
    token_type_0: Vec<f32>,
    emb_norm_w: Option<Vec<f32>>,
    emb_norm_b: Vec<f32>,
    final_norm_w: Option<Vec<f32>>,
    final_norm_b: Vec<f32>,
    out_proj_key: Option<String>,
    out_proj_bias: Option<Vec<f32>>,
    layers: Vec<BertLayerMeta>,
}

impl BgeSmallEncoder {
    /// Construct from pre-opened `MmapWeights`, `WordPieceTokenizer`, and `BertConfig`.
    pub fn new(
        weights: MmapWeights,
        tokenizer: WordPieceTokenizer,
        cfg: BertConfig,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        if h == 0 || cfg.num_attention_heads == 0 || !h.is_multiple_of(cfg.num_attention_heads) {
            return Err(InferError::InvalidConfig(format!(
                "hidden_size {h} not divisible by num_attention_heads {}",
                cfg.num_attention_heads
            )));
        }
        let hd = cfg.head_dim();
        if hd != 32 && hd != 64 {
            return Err(InferError::InvalidConfig(format!(
                "unsupported BERT head_dim {hd} (expected 32 or 64)"
            )));
        }

        // Detect bare (`embeddings.*`) vs `"bert."`-prefixed (`bert.embeddings.*`) naming (`MSG-019` #1).
        let prefix = if weights.contains("embeddings.word_embeddings.weight") {
            ""
        } else if weights.contains("bert.embeddings.word_embeddings.weight") {
            "bert."
        } else {
            return Err(InferError::MissingTensor(
                "embeddings.word_embeddings.weight".into(),
            ));
        };

        let word_emb_key = format!("{prefix}embeddings.word_embeddings.weight");
        let pos_emb_key = format!("{prefix}embeddings.position_embeddings.weight");
        let tt_emb_key = format!("{prefix}embeddings.token_type_embeddings.weight");

        let mut token_type_0 = vec![0.0f32; h];
        if weights.contains(&tt_emb_key) {
            weights.copy_embedding_row(&tt_emb_key, 0, &mut token_type_0)?;
        }

        let emb_norm_base = format!("{prefix}embeddings.LayerNorm");
        let (emb_norm_w, emb_norm_b) =
            load_optional_norm_params(&weights, &emb_norm_base, cfg.norm_kind, h, !cfg.pre_norm)?;

        let final_norm_base = format!("{prefix}encoder.final_norm");
        let (final_norm_w, final_norm_b) =
            load_optional_norm_params(&weights, &final_norm_base, cfg.norm_kind, h, false)?;

        let candidate_out_proj = format!("{prefix}encoder.out_proj.weight");
        let out_proj_key = if weights.contains(&candidate_out_proj)
            || weights.contains(&format!("{candidate_out_proj}.q8"))
        {
            let dims = weights
                .linear_weight(&[candidate_out_proj.as_str()])?
                .dims();
            if dims != (h, h) {
                return Err(InferError::ShapeMismatch(format!(
                    "{candidate_out_proj}: expected ({h}, {h}), got {dims:?}"
                )));
            }
            Some(candidate_out_proj)
        } else {
            None
        };
        let out_proj_bias = load_optional_bias(
            &weights,
            &format!("{prefix}encoder.out_proj.bias"),
            h,
            false,
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("{prefix}encoder.layer.{i}");
            let q_key = format!("{lp}.attention.self.query.weight");
            let k_key = format!("{lp}.attention.self.key.weight");
            let v_key = format!("{lp}.attention.self.value.weight");
            let attn_out_key = format!("{lp}.attention.output.dense.weight");
            let inter_key = format!("{lp}.intermediate.dense.weight");
            let ffn_out_key = format!("{lp}.output.dense.weight");

            let gate_key = if cfg.act_kind == BertActKind::SwiGlu {
                let gk = format!("{lp}.intermediate.gate.weight");
                let dims = weights.linear_weight(&[gk.as_str()])?.dims();
                if dims != (cfg.intermediate_size, h) {
                    return Err(InferError::ShapeMismatch(format!(
                        "{gk}: expected ({}, {h}), got {dims:?}",
                        cfg.intermediate_size
                    )));
                }
                Some(gk)
            } else {
                None
            };

            for (k_name, exp) in [
                (&q_key, (h, h)),
                (&k_key, (h, h)),
                (&v_key, (h, h)),
                (&attn_out_key, (h, h)),
                (&inter_key, (cfg.intermediate_size, h)),
                (&ffn_out_key, (h, cfg.intermediate_size)),
            ] {
                let dims = weights.linear_weight(&[k_name.as_str()])?.dims();
                if dims != exp {
                    return Err(InferError::ShapeMismatch(format!(
                        "{k_name}: expected {exp:?}, got {dims:?}"
                    )));
                }
            }

            let q_bias = load_optional_bias(
                &weights,
                &format!("{lp}.attention.self.query.bias"),
                h,
                cfg.has_bias,
            )?;
            let k_bias = load_optional_bias(
                &weights,
                &format!("{lp}.attention.self.key.bias"),
                h,
                cfg.has_bias,
            )?;
            let v_bias = load_optional_bias(
                &weights,
                &format!("{lp}.attention.self.value.bias"),
                h,
                cfg.has_bias,
            )?;
            let attn_out_bias = load_optional_bias(
                &weights,
                &format!("{lp}.attention.output.dense.bias"),
                h,
                cfg.has_bias,
            )?;

            let (attn_norm_w, attn_norm_b) = load_norm_params(
                &weights,
                &format!("{lp}.attention.output.LayerNorm"),
                cfg.norm_kind,
                h,
            )?;

            let gate_bias = if cfg.act_kind == BertActKind::SwiGlu {
                load_optional_bias(
                    &weights,
                    &format!("{lp}.intermediate.gate.bias"),
                    cfg.intermediate_size,
                    false,
                )?
            } else {
                None
            };
            let inter_bias = load_optional_bias(
                &weights,
                &format!("{lp}.intermediate.dense.bias"),
                cfg.intermediate_size,
                cfg.has_bias,
            )?;
            let ffn_out_bias = load_optional_bias(
                &weights,
                &format!("{lp}.output.dense.bias"),
                h,
                cfg.has_bias,
            )?;
            let (out_norm_w, out_norm_b) = load_norm_params(
                &weights,
                &format!("{lp}.output.LayerNorm"),
                cfg.norm_kind,
                h,
            )?;

            layers.push(BertLayerMeta {
                q_key,
                k_key,
                v_key,
                attn_out_key,
                gate_key,
                inter_key,
                ffn_out_key,
                q_bias,
                k_bias,
                v_bias,
                attn_out_bias,
                attn_norm_w,
                attn_norm_b,
                gate_bias,
                inter_bias,
                ffn_out_bias,
                out_norm_w,
                out_norm_b,
            });
        }

        Ok(Self {
            inner: Arc::new(BgeSmallInner {
                cfg,
                tokenizer,
                weights,
                arenas: ArenaPool::new(),
                word_emb_key,
                pos_emb_key,
                token_type_0,
                emb_norm_w,
                emb_norm_b,
                final_norm_w,
                final_norm_b,
                out_proj_key,
                out_proj_bias,
                layers,
            }),
        })
    }

    /// Construct using `.safetensors` `"__metadata__"` header architecture fields (falling back
    /// to `BertConfig::bge_small_en_v1_5()` when no architecture metadata is embedded).
    pub fn from_weights_and_tokenizer(
        weights: MmapWeights,
        tokenizer: WordPieceTokenizer,
        truncate_dim_override: Option<usize>,
    ) -> Result<Self> {
        let mut cfg = BertConfig::from_weights_metadata(&weights)
            .unwrap_or_else(BertConfig::bge_small_en_v1_5);
        if truncate_dim_override.is_some() {
            cfg.truncate_dim = truncate_dim_override;
        }
        Self::new(weights, tokenizer, cfg)
    }

    /// Load from a model directory containing (`model.q8.safetensors` or `model.safetensors`),
    /// (`tokenizer.json` or `vocab.txt`), and optional `config.json` (or embedded `__metadata__`).
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_dir_with_matryoshka(dir, None)
    }

    pub fn from_dir_with_matryoshka(
        dir: impl AsRef<Path>,
        truncate_dim_override: Option<usize>,
    ) -> Result<Self> {
        let d = dir.as_ref();
        let weights_path = if d.join("model.q8.safetensors").is_file() {
            d.join("model.q8.safetensors")
        } else {
            d.join("model.safetensors")
        };
        let weights = MmapWeights::open(weights_path)?;
        let mut cfg = if d.join("config.json").is_file() {
            BertConfig::from_json_file(d.join("config.json"))?
        } else {
            BertConfig::from_weights_metadata(&weights).unwrap_or_default()
        };
        if truncate_dim_override.is_some() {
            cfg.truncate_dim = truncate_dim_override;
        }
        let max_len = cfg.max_position_embeddings.min(512);
        let tokenizer = if d.join("tokenizer.json").is_file() {
            WordPieceTokenizer::from_tokenizer_json_file(d.join("tokenizer.json"), max_len)?
        } else {
            WordPieceTokenizer::from_vocab_txt_file(d.join("vocab.txt"), max_len)?
        };
        Self::new(weights, tokenizer, cfg)
    }

    #[inline]
    pub fn config(&self) -> &BertConfig {
        &self.inner.cfg
    }

    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.inner.cfg.hidden_size
    }

    #[inline]
    pub fn output_dim(&self) -> usize {
        self.inner.cfg.output_dim()
    }

    #[inline]
    pub fn tokenizer(&self) -> &WordPieceTokenizer {
        &self.inner.tokenizer
    }

    /// True when this encoder has standard unrotated `BAAI/bge-small-en-v1.5` `[L, 384]`
    /// token geometry (`hidden_size == 384`, Post-LayerNorm, no folded `out_proj` rotation),
    /// safe to feed directly into `Wernicke` / `Broca` cross-attention (`MSG-033` #3).
    #[inline]
    pub fn is_standard_bge_small_backbone(&self) -> bool {
        self.inner.cfg.hidden_size == 384
            && !self.inner.cfg.pre_norm
            && self.inner.out_proj_key.is_none()
    }

    /// Single-pass encoding returning both L2-normalized `[CLS]` (`cls_norm`, identical to
    /// `embed_one`) and pre-pool `[L, hidden_size]` `token_states` + raw UTF-8 `byte_spans`
    /// (`Slice B1`, `RFC-BROCA-01` §1).
    pub fn encode_tokens_and_cls(&self, text: &str) -> Result<EncodedTextSequence> {
        let tokens = self.inner.tokenizer.encode_with_offsets(text);
        let (cls_norm, tok_opt) = self.encode_token_ids_full(
            &tokens.ids,
            tokens.ids.len(),
            self.inner.cfg.truncate_dim,
            true,
            true,
        )?;
        Ok(EncodedTextSequence {
            cls_norm,
            token_states: tok_opt.unwrap_or_default(),
            hidden_size: self.inner.cfg.hidden_size,
            tokens,
        })
    }

    /// Embed a single raw text string into an L2-normalized `[output_dim]` `[CLS]` vector.
    pub fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let ids = self.inner.tokenizer.encode_one(text);
        self.encode_token_ids(&ids, ids.len())
    }

    /// Embed a single raw text string and read out a Matryoshka spectral prefix `0..dim`
    /// (`dim <= hidden_size`), re-normalized to unit L2 length (`RFC-PLATONIC-00` §2.2).
    pub fn embed_one_matryoshka(&self, text: &str, dim: usize) -> Result<Vec<f32>> {
        let ids = self.inner.tokenizer.encode_one(text);
        self.encode_token_ids_with_dim(&ids, ids.len(), Some(dim))
    }

    /// Embed a single raw text string and return the pre-L2-normalized `[CLS]` vector
    /// (after `final_norm` + optional `encoder.out_proj.{weight,bias}` + optional `0..dim` slice).
    /// Used when folding affine cone-mean Stiefel rotations (`W_new = alpha * R * W_old`,
    /// `b_new = mu_out - alpha * R * mu_in`) across heterogeneous colony mesh tiers (`MSG-029` §1).
    pub fn embed_one_unnormalized(
        &self,
        text: &str,
        truncate_dim: Option<usize>,
    ) -> Result<Vec<f32>> {
        let ids = self.inner.tokenizer.encode_one(text);
        self.encode_token_ids_inner(&ids, ids.len(), truncate_dim, false)
    }

    /// Embed a batch of raw text strings.
    ///
    /// Evaluates each sequence at its true unpadded token count so mixed-length batches
    /// waste zero FLOPs on `[PAD]` tokens and guarantee bit-exact batch invariance
    /// (`embed_batch(&[a, b])[0] == embed_one(a)`).
    pub fn embed_batch<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for t in texts {
            out.push(self.embed_one(t.as_ref())?);
        }
        Ok(out)
    }

    /// Encode a pre-tokenized padded `BatchEncoding` (respecting per-row `attention_mask`).
    pub fn encode_padded_batch(&self, batch: &BatchEncoding) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(batch.batch_size);
        for b in 0..batch.batch_size {
            let off = b * batch.seq_len;
            let row_ids = &batch.ids[off..off + batch.seq_len];
            let valid_len = batch.attention_mask[off..off + batch.seq_len]
                .iter()
                .take_while(|&&m| m != 0)
                .count()
                .max(1);
            out.push(self.encode_token_ids(row_ids, valid_len)?);
        }
        Ok(out)
    }

    /// Execute the transformer encoder forward pass on `token_ids[0..seq_len]` (`valid_len <= seq_len`).
    pub fn encode_token_ids(&self, token_ids: &[u32], valid_len: usize) -> Result<Vec<f32>> {
        self.encode_token_ids_with_dim(token_ids, valid_len, self.inner.cfg.truncate_dim)
    }

    pub fn encode_token_ids_with_dim(
        &self,
        token_ids: &[u32],
        valid_len: usize,
        truncate_dim: Option<usize>,
    ) -> Result<Vec<f32>> {
        self.encode_token_ids_inner(token_ids, valid_len, truncate_dim, true)
    }

    fn encode_token_ids_inner(
        &self,
        token_ids: &[u32],
        valid_len: usize,
        truncate_dim: Option<usize>,
        normalize_l2: bool,
    ) -> Result<Vec<f32>> {
        let (cls, _) =
            self.encode_token_ids_full(token_ids, valid_len, truncate_dim, normalize_l2, false)?;
        Ok(cls)
    }

    fn encode_token_ids_full(
        &self,
        token_ids: &[u32],
        valid_len: usize,
        truncate_dim: Option<usize>,
        normalize_l2: bool,
        capture_token_states: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let inner = &*self.inner;
        let cfg = &inner.cfg;
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let heads = cfg.num_attention_heads;
        let hd = cfg.head_dim();
        let eps = cfg.layer_norm_eps;

        let seq_len = token_ids.len().min(cfg.max_position_embeddings);
        if seq_len == 0 {
            return Err(InferError::InvalidConfig("empty token_ids".into()));
        }
        let active_len = valid_len.min(seq_len);

        let mut arena = inner.arenas.acquire();
        let sh = seq_len * h;
        let si = seq_len * inter;
        let mlp_needed = if cfg.act_kind == BertActKind::SwiGlu {
            si * 2
        } else {
            si
        };

        arena.hidden_a.resize(sh, 0.0);
        arena.hidden_b.resize(sh, 0.0);
        arena.qkv_buf.resize(sh * 3, 0.0);
        arena.attn_out.resize(sh, 0.0);
        arena.mlp_buf.resize(mlp_needed, 0.0);
        arena.norm_buf.resize(h, 0.0);

        let ScratchArenaSlices {
            hidden_a,
            hidden_b,
            qkv_buf,
            attn_out,
            mlp_buf,
            norm_buf,
            q_in,
        } = split_arena(&mut arena, sh, mlp_needed, h);

        // 1. Embeddings: `word_emb[id] + pos_emb[pos] + token_type_0` -> optional embedding norm.
        for (pos, &tok_id) in token_ids[..seq_len].iter().enumerate() {
            let dst = &mut hidden_a[pos * h..(pos + 1) * h];
            inner
                .weights
                .copy_embedding_row(&inner.word_emb_key, tok_id as usize, dst)?;
            inner
                .weights
                .copy_embedding_row(&inner.pos_emb_key, pos, norm_buf)?;
            for d in 0..h {
                dst[d] += norm_buf[d] + inner.token_type_0[d];
            }
        }

        if let Some(ref emb_w) = inner.emb_norm_w {
            apply_norm(
                cfg.norm_kind,
                hidden_a,
                h,
                emb_w,
                &inner.emb_norm_b,
                eps,
                hidden_b,
            );
            hidden_a.copy_from_slice(hidden_b);
        }

        // 2. Encoder stack (`Post-Norm` classic BERT/BGE or `Pre-Norm` modern Text-JEPA).
        for layer in &inner.layers {
            if cfg.pre_norm {
                apply_norm(
                    cfg.norm_kind,
                    hidden_a,
                    h,
                    &layer.attn_norm_w,
                    &layer.attn_norm_b,
                    eps,
                    hidden_b,
                );
            }
            let attn_in: &[f32] = if cfg.pre_norm { hidden_b } else { hidden_a };

            let q_w = inner.weights.linear_weight(&[layer.q_key.as_str()])?;
            let k_w = inner.weights.linear_weight(&[layer.k_key.as_str()])?;
            let v_w = inner.weights.linear_weight(&[layer.v_key.as_str()])?;

            let (q_slice, kv_rest) = qkv_buf.split_at_mut(sh);
            let (k_slice, v_slice) = kv_rest.split_at_mut(sh);

            if let (LinearWeightView::Q8(qw), LinearWeightView::Q8(kw), LinearWeightView::Q8(vw)) =
                (q_w, k_w, v_w)
            {
                quantize_activations_q8(attn_in, seq_len, h, q_in);
                matmul_q8(q_in, &qw, layer.q_bias.as_deref(), q_slice);
                matmul_q8(q_in, &kw, layer.k_bias.as_deref(), k_slice);
                matmul_q8(q_in, &vw, layer.v_bias.as_deref(), v_slice);
            } else {
                linear_forward(
                    attn_in,
                    seq_len,
                    h,
                    q_w,
                    layer.q_bias.as_deref(),
                    q_in,
                    q_slice,
                );
                linear_forward(
                    attn_in,
                    seq_len,
                    h,
                    k_w,
                    layer.k_bias.as_deref(),
                    q_in,
                    k_slice,
                );
                linear_forward(
                    attn_in,
                    seq_len,
                    h,
                    v_w,
                    layer.v_bias.as_deref(),
                    q_in,
                    v_slice,
                );
            }

            if hd == 32 {
                flash_attention_cpu::<32>(
                    q_slice, k_slice, v_slice, seq_len, heads, active_len, false, attn_out,
                );
            } else {
                flash_attention_cpu::<64>(
                    q_slice, k_slice, v_slice, seq_len, heads, active_len, false, attn_out,
                );
            }

            let ao_w = inner
                .weights
                .linear_weight(&[layer.attn_out_key.as_str()])?;
            linear_forward(
                attn_out,
                seq_len,
                h,
                ao_w,
                layer.attn_out_bias.as_deref(),
                q_in,
                hidden_b,
            );

            if cfg.pre_norm {
                for i in 0..sh {
                    hidden_a[i] += hidden_b[i];
                }
                apply_norm(
                    cfg.norm_kind,
                    hidden_a,
                    h,
                    &layer.out_norm_w,
                    &layer.out_norm_b,
                    eps,
                    hidden_b,
                );
            } else {
                add_and_norm_inplace(
                    cfg.norm_kind,
                    hidden_a,
                    hidden_b,
                    h,
                    &layer.attn_norm_w,
                    &layer.attn_norm_b,
                    eps,
                );
            }

            let ffn_in: &[f32] = if cfg.pre_norm { hidden_b } else { hidden_a };
            let inter_w = inner.weights.linear_weight(&[layer.inter_key.as_str()])?;

            let ffn_act: &[f32] = match cfg.act_kind {
                BertActKind::ErfGelu => {
                    let act_buf = &mut mlp_buf[..si];
                    linear_forward(
                        ffn_in,
                        seq_len,
                        h,
                        inter_w,
                        layer.inter_bias.as_deref(),
                        q_in,
                        act_buf,
                    );
                    gelu_erf_inplace(act_buf);
                    &mlp_buf[..si]
                }
                BertActKind::SwiGlu => {
                    let gk = layer
                        .gate_key
                        .as_deref()
                        .expect("gate_key validated in BertJepaEncoder::new");
                    let gate_w = inner.weights.linear_weight(&[gk])?;
                    let (gate_buf, up_buf) = mlp_buf.split_at_mut(si);
                    if let (LinearWeightView::Q8(gw), LinearWeightView::Q8(uw)) = (gate_w, inter_w)
                    {
                        quantize_activations_q8(ffn_in, seq_len, h, q_in);
                        matmul_q8(q_in, &gw, layer.gate_bias.as_deref(), gate_buf);
                        matmul_q8(q_in, &uw, layer.inter_bias.as_deref(), up_buf);
                    } else {
                        linear_forward(
                            ffn_in,
                            seq_len,
                            h,
                            gate_w,
                            layer.gate_bias.as_deref(),
                            q_in,
                            gate_buf,
                        );
                        linear_forward(
                            ffn_in,
                            seq_len,
                            h,
                            inter_w,
                            layer.inter_bias.as_deref(),
                            q_in,
                            up_buf,
                        );
                    }
                    // Reuse `qkv_buf[..si]` or in-place SwiGLU on `gate_buf` (`gate = silu(gate) * up`).
                    swiglu_inplace(gate_buf, up_buf);
                    &mlp_buf[..si]
                }
            };

            let out_w = inner.weights.linear_weight(&[layer.ffn_out_key.as_str()])?;
            linear_forward(
                ffn_act,
                seq_len,
                inter,
                out_w,
                layer.ffn_out_bias.as_deref(),
                q_in,
                hidden_b,
            );

            if cfg.pre_norm {
                for i in 0..sh {
                    hidden_a[i] += hidden_b[i];
                }
            } else {
                add_and_norm_inplace(
                    cfg.norm_kind,
                    hidden_a,
                    hidden_b,
                    h,
                    &layer.out_norm_w,
                    &layer.out_norm_b,
                    eps,
                );
            }
        }

        if let Some(ref fn_w) = inner.final_norm_w {
            if capture_token_states {
                apply_norm(
                    cfg.norm_kind,
                    &hidden_a[..sh],
                    h,
                    fn_w,
                    &inner.final_norm_b,
                    eps,
                    &mut hidden_b[..sh],
                );
                hidden_a[..sh].copy_from_slice(&hidden_b[..sh]);
            } else {
                apply_norm(
                    cfg.norm_kind,
                    &hidden_a[..h],
                    h,
                    fn_w,
                    &inner.final_norm_b,
                    eps,
                    norm_buf,
                );
                hidden_a[..h].copy_from_slice(norm_buf);
            }
        }

        let token_states_opt = capture_token_states.then(|| hidden_a[..sh].to_vec());

        // Optional orthogonal Matryoshka spectral PCA basis rotation (`encoder.out_proj.weight` +
        // optional `encoder.out_proj.bias` cone-mean alignment, `RFC-PLATONIC-02` §3 Step 2 & `MSG-029` §1).
        // When `out_proj_bias` is present, pre-normalizing `[CLS]` onto the unit sphere eliminates
        // sequence-length radial norm jitter so `(Q * W_old) * L2Norm(cls) + (mu_out - Q * mu_in)`
        // reproduces `StiefelBridge::project_to_hub` (`Q * (z - mu_in) + mu_out`) identically!
        if let Some(ref op_key) = inner.out_proj_key {
            if inner.out_proj_bias.is_some() {
                l2_normalize_inplace(&mut hidden_a[..h]);
            }
            let op_w = inner.weights.linear_weight(&[op_key.as_str()])?;
            linear_forward(
                &hidden_a[..h],
                1,
                h,
                op_w,
                inner.out_proj_bias.as_deref(),
                q_in,
                norm_buf,
            );
            hidden_a[..h].copy_from_slice(norm_buf);
        }

        // 3. `Pooling::Cls` (`position 0`, skipping `pooler.dense`) + optional Matryoshka slice + L2 norm.
        let out_d = match truncate_dim {
            Some(d) if d > 0 && d < h => d,
            _ => h,
        };
        let mut cls_out = hidden_a[..out_d].to_vec();
        if normalize_l2 {
            l2_normalize_inplace(&mut cls_out);
        }
        Ok((cls_out, token_states_opt))
    }
}

#[inline]
fn apply_norm(
    kind: BertNormKind,
    x: &[f32],
    dim: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
    out: &mut [f32],
) {
    match kind {
        BertNormKind::LayerNorm => layer_norm(x, dim, weight, bias, eps, out),
        BertNormKind::RmsNorm => rms_norm(x, dim, weight, eps, out),
    }
}

#[inline]
fn add_and_norm_inplace(
    kind: BertNormKind,
    x: &mut [f32],
    residual: &[f32],
    dim: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) {
    match kind {
        BertNormKind::LayerNorm => add_and_layer_norm_inplace(x, residual, dim, weight, bias, eps),
        BertNormKind::RmsNorm => {
            for (dst, &r) in x.iter_mut().zip(residual.iter()) {
                *dst += r;
            }
            let tmp = x.to_vec();
            let _ = swiglu; // keep import clean when inspected
            rms_norm(&tmp, dim, weight, eps, x);
        }
    }
}

#[inline]
fn swiglu_inplace(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let gv = *g;
        *g = (gv / (1.0 + (-gv).exp())) * u;
    }
}

struct ScratchArenaSlices<'a> {
    hidden_a: &'a mut [f32],
    hidden_b: &'a mut [f32],
    qkv_buf: &'a mut [f32],
    attn_out: &'a mut [f32],
    mlp_buf: &'a mut [f32],
    norm_buf: &'a mut [f32],
    q_in: &'a mut crate::arena::QuantizedInput,
}

fn split_arena(
    arena: &mut crate::arena::ScratchArena,
    sh: usize,
    mlp_len: usize,
    h: usize,
) -> ScratchArenaSlices<'_> {
    ScratchArenaSlices {
        hidden_a: &mut arena.hidden_a[..sh],
        hidden_b: &mut arena.hidden_b[..sh],
        qkv_buf: &mut arena.qkv_buf[..sh * 3],
        attn_out: &mut arena.attn_out[..sh],
        mlp_buf: &mut arena.mlp_buf[..mlp_len],
        norm_buf: &mut arena.norm_buf[..h],
        q_in: &mut arena.q_in,
    }
}

fn load_optional_bias(
    weights: &MmapWeights,
    key: &str,
    expected_len: usize,
    required: bool,
) -> Result<Option<Vec<f32>>> {
    if weights.contains(key) {
        let v = weights.load_f32_vec(&[key])?;
        if v.len() != expected_len {
            return Err(InferError::ShapeMismatch(format!(
                "{key}: expected len {expected_len}, got {}",
                v.len()
            )));
        }
        Ok(Some(v))
    } else if required {
        Err(InferError::MissingTensor(key.to_string()))
    } else {
        Ok(None)
    }
}

fn load_norm_params(
    weights: &MmapWeights,
    base: &str,
    kind: BertNormKind,
    expected_len: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let w_a = format!("{base}.weight");
    let w_b = format!("{base}.gamma");
    let w = weights.load_f32_vec(&[w_a.as_str(), w_b.as_str()])?;
    if w.len() != expected_len {
        return Err(InferError::ShapeMismatch(format!(
            "{w_a}: expected len {expected_len}, got {}",
            w.len()
        )));
    }
    let b = match kind {
        BertNormKind::LayerNorm => {
            let b_a = format!("{base}.bias");
            let b_b = format!("{base}.beta");
            let bv = weights.load_f32_vec(&[b_a.as_str(), b_b.as_str()])?;
            if bv.len() != expected_len {
                return Err(InferError::ShapeMismatch(format!(
                    "{b_a}: expected len {expected_len}, got {}",
                    bv.len()
                )));
            }
            bv
        }
        BertNormKind::RmsNorm => vec![0.0f32; expected_len],
    };
    Ok((w, b))
}

fn load_optional_norm_params(
    weights: &MmapWeights,
    base: &str,
    kind: BertNormKind,
    expected_len: usize,
    required: bool,
) -> Result<(Option<Vec<f32>>, Vec<f32>)> {
    let w_a = format!("{base}.weight");
    let w_b = format!("{base}.gamma");
    if weights.contains(&w_a) || weights.contains(&w_b) {
        let (w, b) = load_norm_params(weights, base, kind, expected_len)?;
        Ok((Some(w), b))
    } else if required {
        Err(InferError::MissingTensor(w_a))
    } else {
        Ok((None, vec![0.0f32; expected_len]))
    }
}
