//! Pure-Rust `BAAI/bge-small-en-v1.5` (`BertModel`) Text Encoder (`Slice I1`, `D18`).
//!
//! ### Exact Parity Contract (`MSG-017` §1, `MSG-018` `I1`)
//! - **Zero query/passage prefix:** raw text goes straight into `WordPieceTokenizer` (`max_length = 512`).
//! - **Embeddings:** `word_embeddings[id] + position_embeddings[pos] + token_type_embeddings[0]`
//!   followed by `embeddings.LayerNorm(eps = 1e-12)`.
//! - **12 Post-LN Encoder Blocks:** `12` heads × `head_dim = 32` (`hidden_size = 384`),
//!   `intermediate_size = 1536` with exact `erf` `GELU`, `LayerNorm(eps = 1e-12)`.
//! - **Pooling & Norm:** `Pooling::Cls` (`hidden[0, 0..384]`, skipping `pooler.dense.*`) followed
//!   by L2 normalization `v / (norm + 1e-12)`.

use std::{path::Path, sync::Arc};

use serde::Deserialize;

use crate::{
    arena::ArenaPool,
    kernels::{
        add_and_layer_norm_inplace, flash_attention_cpu, gelu_erf_inplace, l2_normalize_inplace,
        layer_norm, linear_forward, matmul_q8, quantize_activations_q8,
    },
    pack::{LinearWeightView, MmapWeights},
    tokenizer::{BatchEncoding, WordPieceTokenizer},
    InferError, Result,
};

#[derive(Debug, Clone, Deserialize)]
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
        }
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
        self.hidden_size / self.num_attention_heads
    }
}

struct BertLayerMeta {
    q_key: String,
    k_key: String,
    v_key: String,
    attn_out_key: String,
    inter_key: String,
    ffn_out_key: String,

    q_bias: Vec<f32>,
    k_bias: Vec<f32>,
    v_bias: Vec<f32>,
    attn_out_bias: Vec<f32>,
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    inter_bias: Vec<f32>,
    ffn_out_bias: Vec<f32>,
    out_ln_w: Vec<f32>,
    out_ln_b: Vec<f32>,
}

/// Thread-safe, zero-allocation pure-Rust BERT / `BGE-small-en-v1.5` encoder (`Clone` via `Arc`).
#[derive(Clone)]
pub struct BgeSmallEncoder {
    inner: Arc<BgeSmallInner>,
}

struct BgeSmallInner {
    cfg: BertConfig,
    tokenizer: WordPieceTokenizer,
    weights: MmapWeights,
    arenas: ArenaPool,
    word_emb_key: String,
    pos_emb_key: String,
    token_type_0: Vec<f32>,
    emb_ln_w: Vec<f32>,
    emb_ln_b: Vec<f32>,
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
        if h == 0 || !h.is_multiple_of(cfg.num_attention_heads) {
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

        let emb_ln_w = load_ln_param(&weights, &format!("{prefix}embeddings.LayerNorm"), true, h)?;
        let emb_ln_b = load_ln_param(&weights, &format!("{prefix}embeddings.LayerNorm"), false, h)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let lp = format!("{prefix}encoder.layer.{i}");
            let q_key = format!("{lp}.attention.self.query.weight");
            let k_key = format!("{lp}.attention.self.key.weight");
            let v_key = format!("{lp}.attention.self.value.weight");
            let attn_out_key = format!("{lp}.attention.output.dense.weight");
            let inter_key = format!("{lp}.intermediate.dense.weight");
            let ffn_out_key = format!("{lp}.output.dense.weight");

            // Validate linear weights exist and match configured shapes at startup!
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

            let q_bias = load_vec_checked(&weights, &format!("{lp}.attention.self.query.bias"), h)?;
            let k_bias = load_vec_checked(&weights, &format!("{lp}.attention.self.key.bias"), h)?;
            let v_bias = load_vec_checked(&weights, &format!("{lp}.attention.self.value.bias"), h)?;
            let attn_out_bias =
                load_vec_checked(&weights, &format!("{lp}.attention.output.dense.bias"), h)?;
            let attn_ln_w = load_ln_param(
                &weights,
                &format!("{lp}.attention.output.LayerNorm"),
                true,
                h,
            )?;
            let attn_ln_b = load_ln_param(
                &weights,
                &format!("{lp}.attention.output.LayerNorm"),
                false,
                h,
            )?;
            let inter_bias = load_vec_checked(
                &weights,
                &format!("{lp}.intermediate.dense.bias"),
                cfg.intermediate_size,
            )?;
            let ffn_out_bias = load_vec_checked(&weights, &format!("{lp}.output.dense.bias"), h)?;
            let out_ln_w = load_ln_param(&weights, &format!("{lp}.output.LayerNorm"), true, h)?;
            let out_ln_b = load_ln_param(&weights, &format!("{lp}.output.LayerNorm"), false, h)?;

            layers.push(BertLayerMeta {
                q_key,
                k_key,
                v_key,
                attn_out_key,
                inter_key,
                ffn_out_key,
                q_bias,
                k_bias,
                v_bias,
                attn_out_bias,
                attn_ln_w,
                attn_ln_b,
                inter_bias,
                ffn_out_bias,
                out_ln_w,
                out_ln_b,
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
                emb_ln_w,
                emb_ln_b,
                layers,
            }),
        })
    }

    /// Load from a model directory containing (`model.q8.safetensors` or `model.safetensors`),
    /// (`tokenizer.json` or `vocab.txt`), and optional `config.json`.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let d = dir.as_ref();
        let cfg = if d.join("config.json").is_file() {
            BertConfig::from_json_file(d.join("config.json"))?
        } else {
            BertConfig::bge_small_en_v1_5()
        };
        let max_len = cfg.max_position_embeddings.min(512);
        let tokenizer = if d.join("tokenizer.json").is_file() {
            WordPieceTokenizer::from_tokenizer_json_file(d.join("tokenizer.json"), max_len)?
        } else {
            WordPieceTokenizer::from_vocab_txt_file(d.join("vocab.txt"), max_len)?
        };
        let weights_path = if d.join("model.q8.safetensors").is_file() {
            d.join("model.q8.safetensors")
        } else {
            d.join("model.safetensors")
        };
        let weights = MmapWeights::open(weights_path)?;
        Self::new(weights, tokenizer, cfg)
    }

    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.inner.cfg.hidden_size
    }

    #[inline]
    pub fn tokenizer(&self) -> &WordPieceTokenizer {
        &self.inner.tokenizer
    }

    /// Embed a single raw text string into an L2-normalized `384d` `[CLS]` vector.
    pub fn embed_one(&self, text: &str) -> Result<Vec<f32>> {
        let ids = self.inner.tokenizer.encode_one(text);
        self.encode_token_ids(&ids, ids.len())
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

    /// Execute the 12-layer Post-LN BERT forward pass on `token_ids[0..seq_len]` (`valid_len <= seq_len`).
    pub fn encode_token_ids(&self, token_ids: &[u32], valid_len: usize) -> Result<Vec<f32>> {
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

        arena.hidden_a.resize(sh, 0.0);
        arena.hidden_b.resize(sh, 0.0);
        arena.qkv_buf.resize(sh * 3, 0.0);
        arena.attn_out.resize(sh, 0.0);
        arena.mlp_buf.resize(si, 0.0);
        arena.norm_buf.resize(h, 0.0);

        let ScratchArenaSlices {
            hidden_a,
            hidden_b,
            qkv_buf,
            attn_out,
            mlp_buf,
            norm_buf,
            q_in,
        } = split_arena(&mut arena, sh, si, h);

        // 1. Embeddings: `word_emb[id] + pos_emb[pos] + token_type_0` -> `LayerNorm(eps)`.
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

        layer_norm(hidden_a, h, &inner.emb_ln_w, &inner.emb_ln_b, eps, hidden_b);
        hidden_a.copy_from_slice(hidden_b);

        // 2. Encoder stack (`12` Post-LN blocks).
        for layer in &inner.layers {
            let q_w = inner.weights.linear_weight(&[layer.q_key.as_str()])?;
            let k_w = inner.weights.linear_weight(&[layer.k_key.as_str()])?;
            let v_w = inner.weights.linear_weight(&[layer.v_key.as_str()])?;

            let (q_slice, kv_rest) = qkv_buf.split_at_mut(sh);
            let (k_slice, v_slice) = kv_rest.split_at_mut(sh);

            // Share a single dynamic activation quantization across `Q`, `K`, and `V` when `Q8_0`!
            if let (LinearWeightView::Q8(qw), LinearWeightView::Q8(kw), LinearWeightView::Q8(vw)) =
                (q_w, k_w, v_w)
            {
                quantize_activations_q8(hidden_a, seq_len, h, q_in);
                matmul_q8(q_in, &qw, Some(&layer.q_bias), q_slice);
                matmul_q8(q_in, &kw, Some(&layer.k_bias), k_slice);
                matmul_q8(q_in, &vw, Some(&layer.v_bias), v_slice);
            } else {
                linear_forward(
                    hidden_a,
                    seq_len,
                    h,
                    q_w,
                    Some(&layer.q_bias),
                    q_in,
                    q_slice,
                );
                linear_forward(
                    hidden_a,
                    seq_len,
                    h,
                    k_w,
                    Some(&layer.k_bias),
                    q_in,
                    k_slice,
                );
                linear_forward(
                    hidden_a,
                    seq_len,
                    h,
                    v_w,
                    Some(&layer.v_bias),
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
                Some(&layer.attn_out_bias),
                q_in,
                hidden_b,
            );
            add_and_layer_norm_inplace(
                hidden_a,
                hidden_b,
                h,
                &layer.attn_ln_w,
                &layer.attn_ln_b,
                eps,
            );

            let inter_w = inner.weights.linear_weight(&[layer.inter_key.as_str()])?;
            linear_forward(
                hidden_a,
                seq_len,
                h,
                inter_w,
                Some(&layer.inter_bias),
                q_in,
                mlp_buf,
            );
            gelu_erf_inplace(mlp_buf);

            let out_w = inner.weights.linear_weight(&[layer.ffn_out_key.as_str()])?;
            linear_forward(
                mlp_buf,
                seq_len,
                inter,
                out_w,
                Some(&layer.ffn_out_bias),
                q_in,
                hidden_b,
            );
            add_and_layer_norm_inplace(
                hidden_a,
                hidden_b,
                h,
                &layer.out_ln_w,
                &layer.out_ln_b,
                eps,
            );
        }

        // 3. `Pooling::Cls` (`position 0`, skipping `pooler.dense`) + L2 norm (`norm + 1e-12`).
        let mut cls_out = hidden_a[..h].to_vec();
        l2_normalize_inplace(&mut cls_out);
        Ok(cls_out)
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
    si: usize,
    h: usize,
) -> ScratchArenaSlices<'_> {
    ScratchArenaSlices {
        hidden_a: &mut arena.hidden_a[..sh],
        hidden_b: &mut arena.hidden_b[..sh],
        qkv_buf: &mut arena.qkv_buf[..sh * 3],
        attn_out: &mut arena.attn_out[..sh],
        mlp_buf: &mut arena.mlp_buf[..si],
        norm_buf: &mut arena.norm_buf[..h],
        q_in: &mut arena.q_in,
    }
}

fn load_vec_checked(weights: &MmapWeights, key: &str, expected_len: usize) -> Result<Vec<f32>> {
    let v = weights.load_f32_vec(&[key])?;
    if v.len() != expected_len {
        return Err(InferError::ShapeMismatch(format!(
            "{key}: expected len {expected_len}, got {}",
            v.len()
        )));
    }
    Ok(v)
}

fn load_ln_param(
    weights: &MmapWeights,
    base: &str,
    is_weight: bool,
    expected_len: usize,
) -> Result<Vec<f32>> {
    let (a, b) = if is_weight {
        (format!("{base}.weight"), format!("{base}.gamma"))
    } else {
        (format!("{base}.bias"), format!("{base}.beta"))
    };
    let v = weights.load_f32_vec(&[a.as_str(), b.as_str()])?;
    if v.len() != expected_len {
        return Err(InferError::ShapeMismatch(format!(
            "{a}: expected len {expected_len}, got {}",
            v.len()
        )));
    }
    Ok(v)
}
