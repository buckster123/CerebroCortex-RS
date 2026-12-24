//! Pure-Rust `ClipVitB32Encoder` (`openai/clip-vit-base-patch32`, Slice `I2`).
//!
//! Unifies BOTH towers of OpenAI CLIP ViT-B/32 inside a single `mmap` `.q8.safetensors` handle:
//! - **Vision tower (`768d, 12L, 12H, head_dim=64, mlp=3072, Pre-LN eps=1e-5, QuickGELU`):**
//!   - Pure-Rust RGB decode (`image`), shortest-edge `224` bicubic (`CatmullRom`) resize,
//!     `224x224` center crop, CLIP RGB mean/std normalization, and direct `[49, 3072]` patch gather
//!     feeding `AVX512_VNNI` `matmul_q8` (`patch_embedding.weight` flattened from `[768, 3, 32, 32]`).
//!   - Exposes both `encode_image` (`512d` L2-normalized CLIP image vector) and
//!     `encode_image_with_patches` (`512d` vector + `[50 * 768]` pre-pool spatial tokens for `I4` `VL-JEPA`).
//! - **Text tower (`512d, 12L, 8H, head_dim=64, mlp=2048, causal Pre-LN eps=1e-5, QuickGELU`):**
//!   - `ClipBpeTokenizer` (`<= 77` tokens), causal `flash_attention_cpu::<64>`, `<|endoftext|>` (`eos_idx`)
//!     pooling, `text_model.final_layer_norm`, `[512, 512]` `text_projection.weight` (`x @ W^T`, `MSG-020` #3),
//!     and L2 normalization (`v / (norm + 1e-12)`).

use std::sync::Arc;

use image::imageops::FilterType;
use serde::Deserialize;

use crate::{
    arena::{ArenaPool, QuantizedInput, ScratchArena},
    gpu::WorkloadKind,
    kernels::{
        flash_attention_cpu, l2_normalize_inplace, layer_norm, linear_forward, linear_forward_for,
        matmul_q8_for, quantize_activations_q8, quick_gelu_inplace,
    },
    pack::{LinearWeightView, MmapWeights},
    tokenizer::ClipBpeTokenizer,
    InferError, Result,
};

const CLIP_IMAGE_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_IMAGE_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// Maximum evenly-spaced frames pooled by default in `ClipVitB32Encoder::encode_frame_burst`
/// (`arXiv:2610.39302` Theorem 3 & Table 11).
pub const DEFAULT_FRAME_BURST_MAX: usize = 8;

/// Multi-view visual representation bundle emitted by `ClipVitB32Encoder` (`Slice P1`, `D19`).
#[derive(Debug, Clone)]
pub struct PlatonicVisionFeatures {
    /// Backward-compatible L2-normalized `512d` OpenAI CLIP `[CLS]` projection.
    pub proj_512: Vec<f32>,
    /// Platonic `2 * hidden_size` (`1536d` for ViT-B/32) representation:
    /// independent unit-RMS `post_layernorm(cls_768)` concatenated with independent unit-RMS
    /// `mean(patches[1..50])`, then L2-normalized (`arXiv:2610.39302` Table 12 & `MSG-026` §4).
    pub cls_plus_mean_1536: Vec<f32>,
    /// Pre-pool `[50 * 768]` ViT `last_hidden_state` tokens (`[CLS, patch_1..patch_49]`).
    pub patches_50x768: Vec<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ClipVisionConfig {
    #[serde(default = "default_vis_hidden")]
    pub hidden_size: usize,
    #[serde(default = "default_layers_12")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_vis_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_vis_inter")]
    pub intermediate_size: usize,
    #[serde(default = "default_image_size")]
    pub image_size: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_clip_ln_eps")]
    pub layer_norm_eps: f32,
}

impl Default for ClipVisionConfig {
    fn default() -> Self {
        Self {
            hidden_size: 768,
            num_hidden_layers: 12,
            num_attention_heads: 12,
            intermediate_size: 3_072,
            image_size: 224,
            patch_size: 32,
            layer_norm_eps: 1e-5,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ClipTextConfig {
    #[serde(default = "default_txt_hidden")]
    pub hidden_size: usize,
    #[serde(default = "default_layers_12")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_txt_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_txt_inter")]
    pub intermediate_size: usize,
    #[serde(default = "default_txt_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_txt_vocab")]
    pub vocab_size: usize,
    #[serde(default = "default_clip_ln_eps")]
    pub layer_norm_eps: f32,
}

impl Default for ClipTextConfig {
    fn default() -> Self {
        Self {
            hidden_size: 512,
            num_hidden_layers: 12,
            num_attention_heads: 8,
            intermediate_size: 2_048,
            max_position_embeddings: 77,
            vocab_size: 49_408,
            layer_norm_eps: 1e-5,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ClipConfig {
    #[serde(default = "default_proj_dim")]
    pub projection_dim: usize,
    #[serde(default)]
    pub vision_config: ClipVisionConfig,
    #[serde(default)]
    pub text_config: ClipTextConfig,
}

const fn default_proj_dim() -> usize {
    512
}
const fn default_vis_hidden() -> usize {
    768
}
const fn default_layers_12() -> usize {
    12
}
const fn default_vis_heads() -> usize {
    12
}
const fn default_vis_inter() -> usize {
    3_072
}
const fn default_image_size() -> usize {
    224
}
const fn default_patch_size() -> usize {
    32
}
const fn default_txt_hidden() -> usize {
    512
}
const fn default_txt_heads() -> usize {
    8
}
const fn default_txt_inter() -> usize {
    2_048
}
const fn default_txt_max_pos() -> usize {
    77
}
const fn default_txt_vocab() -> usize {
    49_408
}
const fn default_clip_ln_eps() -> f32 {
    1e-5
}

impl ClipConfig {
    pub fn vit_b32_default() -> Self {
        Self {
            projection_dim: 512,
            vision_config: ClipVisionConfig::default(),
            text_config: ClipTextConfig::default(),
        }
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice(bytes)?)
    }

    pub fn validate(&self) -> Result<()> {
        let v = &self.vision_config;
        let t = &self.text_config;
        if self.projection_dim == 0 {
            return Err(InferError::InvalidConfig(
                "projection_dim must be > 0".into(),
            ));
        }
        if v.patch_size == 0 || !v.image_size.is_multiple_of(v.patch_size) {
            return Err(InferError::InvalidConfig(format!(
                "image_size {} must be divisible by patch_size {}",
                v.image_size, v.patch_size
            )));
        }
        let v_hd = v.hidden_size / v.num_attention_heads.max(1);
        if !v.hidden_size.is_multiple_of(v.num_attention_heads.max(1)) || (v_hd != 64 && v_hd != 32)
        {
            return Err(InferError::InvalidConfig(format!(
                "CLIP vision head_dim must be 32 or 64 (hidden={}, heads={})",
                v.hidden_size, v.num_attention_heads
            )));
        }
        let t_hd = t.hidden_size / t.num_attention_heads.max(1);
        if !t.hidden_size.is_multiple_of(t.num_attention_heads.max(1)) || (t_hd != 64 && t_hd != 32)
        {
            return Err(InferError::InvalidConfig(format!(
                "CLIP text head_dim must be 32 or 64 (hidden={}, heads={})",
                t.hidden_size, t.num_attention_heads
            )));
        }
        Ok(())
    }
}

struct ImageForwardOutput {
    proj_512: Vec<f32>,
    platonic_1536: Option<Vec<f32>>,
    patches: Option<Vec<f32>>,
}

struct PreLnBlockKeys {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    q_key: String,
    q_bias: Vec<f32>,
    k_key: String,
    k_bias: Vec<f32>,
    v_key: String,
    v_bias: Vec<f32>,
    out_key: String,
    out_bias: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1_key: String,
    fc1_bias: Vec<f32>,
    fc2_key: String,
    fc2_bias: Vec<f32>,
}

struct ClipInner {
    cfg: ClipConfig,
    weights: MmapWeights,
    tokenizer: ClipBpeTokenizer,
    arenas: ArenaPool,
    // Vision parameters
    vis_class_emb: Vec<f32>,
    vis_patch_key: String,
    vis_pos_key: String,
    vis_pre_ln_w: Vec<f32>,
    vis_pre_ln_b: Vec<f32>,
    vis_layers: Vec<PreLnBlockKeys>,
    vis_post_ln_w: Vec<f32>,
    vis_post_ln_b: Vec<f32>,
    vis_proj_key: String,
    // Text parameters
    txt_tok_key: String,
    txt_pos_key: String,
    txt_layers: Vec<PreLnBlockKeys>,
    txt_final_ln_w: Vec<f32>,
    txt_final_ln_b: Vec<f32>,
    txt_proj_key: String,
}

/// Thread-safe, `Clone`-cheap pure-Rust OpenAI `CLIP ViT-B/32` dual-tower encoder.
#[derive(Clone)]
pub struct ClipVitB32Encoder {
    inner: Arc<ClipInner>,
}

impl ClipVitB32Encoder {
    pub fn new(weights: MmapWeights, tokenizer: ClipBpeTokenizer, cfg: ClipConfig) -> Result<Self> {
        cfg.validate()?;
        let v = &cfg.vision_config;
        let t = &cfg.text_config;

        let vis_class_emb = load_vec_checked(
            &weights,
            &["vision_model.embeddings.class_embedding"],
            v.hidden_size,
        )?;
        let vis_patch_key = "vision_model.embeddings.patch_embedding.weight".to_string();
        let patch_in_dim = 3 * v.patch_size * v.patch_size;
        check_linear(&weights, &vis_patch_key, v.hidden_size, patch_in_dim)?;

        let vis_pos_key = "vision_model.embeddings.position_embedding.weight".to_string();
        let grid = v.image_size / v.patch_size;
        let vis_seq_len = grid * grid + 1;
        let (vp_rows, vp_cols) = weights.embedding_shape(&vis_pos_key)?;
        if vp_rows < vis_seq_len || vp_cols != v.hidden_size {
            return Err(InferError::ShapeMismatch(format!(
                "{vis_pos_key}: expected >=[{vis_seq_len}, {}], got [{vp_rows}, {vp_cols}]",
                v.hidden_size
            )));
        }

        // OpenAI/HF CLIP spells this `pre_layrnorm` (missing `'e'`); accept `pre_layernorm` too.
        let vis_pre_ln_w = load_vec_checked(
            &weights,
            &[
                "vision_model.pre_layrnorm.weight",
                "vision_model.pre_layernorm.weight",
            ],
            v.hidden_size,
        )?;
        let vis_pre_ln_b = load_vec_checked(
            &weights,
            &[
                "vision_model.pre_layrnorm.bias",
                "vision_model.pre_layernorm.bias",
            ],
            v.hidden_size,
        )?;

        let mut vis_layers = Vec::with_capacity(v.num_hidden_layers);
        for l in 0..v.num_hidden_layers {
            vis_layers.push(load_pre_ln_block(
                &weights,
                &format!("vision_model.encoder.layers.{l}"),
                v.hidden_size,
                v.intermediate_size,
            )?);
        }

        let vis_post_ln_w = load_vec_checked(
            &weights,
            &["vision_model.post_layernorm.weight"],
            v.hidden_size,
        )?;
        let vis_post_ln_b = load_vec_checked(
            &weights,
            &["vision_model.post_layernorm.bias"],
            v.hidden_size,
        )?;
        let vis_proj_key = "visual_projection.weight".to_string();
        check_linear(&weights, &vis_proj_key, cfg.projection_dim, v.hidden_size)?;

        let txt_tok_key = "text_model.embeddings.token_embedding.weight".to_string();
        let (_, tt_cols) = weights.embedding_shape(&txt_tok_key)?;
        if tt_cols != t.hidden_size {
            return Err(InferError::ShapeMismatch(format!(
                "{txt_tok_key}: expected cols {}, got {tt_cols}",
                t.hidden_size
            )));
        }
        let txt_pos_key = "text_model.embeddings.position_embedding.weight".to_string();
        let (tp_rows, tp_cols) = weights.embedding_shape(&txt_pos_key)?;
        if tp_rows < t.max_position_embeddings || tp_cols != t.hidden_size {
            return Err(InferError::ShapeMismatch(format!(
                "{txt_pos_key}: expected >=[{}, {}], got [{tp_rows}, {tp_cols}]",
                t.max_position_embeddings, t.hidden_size
            )));
        }

        let mut txt_layers = Vec::with_capacity(t.num_hidden_layers);
        for l in 0..t.num_hidden_layers {
            txt_layers.push(load_pre_ln_block(
                &weights,
                &format!("text_model.encoder.layers.{l}"),
                t.hidden_size,
                t.intermediate_size,
            )?);
        }

        let txt_final_ln_w = load_vec_checked(
            &weights,
            &["text_model.final_layer_norm.weight"],
            t.hidden_size,
        )?;
        let txt_final_ln_b = load_vec_checked(
            &weights,
            &["text_model.final_layer_norm.bias"],
            t.hidden_size,
        )?;
        let txt_proj_key = "text_projection.weight".to_string();
        check_linear(&weights, &txt_proj_key, cfg.projection_dim, t.hidden_size)?;

        let arenas = ArenaPool::new();

        Ok(Self {
            inner: Arc::new(ClipInner {
                cfg,
                weights,
                tokenizer,
                arenas,
                vis_class_emb,
                vis_patch_key,
                vis_pos_key,
                vis_pre_ln_w,
                vis_pre_ln_b,
                vis_layers,
                vis_post_ln_w,
                vis_post_ln_b,
                vis_proj_key,
                txt_tok_key,
                txt_pos_key,
                txt_layers,
                txt_final_ln_w,
                txt_final_ln_b,
                txt_proj_key,
            }),
        })
    }

    pub fn config(&self) -> &ClipConfig {
        &self.inner.cfg
    }

    pub fn vision_seq_len(&self) -> usize {
        let v = &self.inner.cfg.vision_config;
        let g = v.image_size / v.patch_size;
        g * g + 1
    }

    /// Encode raw image bytes (`PNG`/`JPEG`/`WebP`/`GIF`) into an L2-normalized `512d` CLIP vector.
    pub fn encode_image(&self, image_bytes: &[u8]) -> Result<Vec<f32>> {
        Ok(self
            .encode_image_internal(image_bytes, false, false)?
            .proj_512)
    }

    /// Encode raw image bytes into BOTH the `512d` CLIP vector AND the `[50 * 768]` pre-pool
    /// ViT `last_hidden_state` spatial tokens (`[CLS, patch_1..patch_49]`) for `I4` `VL-JEPA`.
    pub fn encode_image_with_patches(&self, image_bytes: &[u8]) -> Result<(Vec<f32>, Vec<f32>)> {
        let out = self.encode_image_internal(image_bytes, false, true)?;
        Ok((out.proj_512, out.patches.unwrap_or_default()))
    }

    /// Encode raw image bytes into the full `PlatonicVisionFeatures` bundle (`512d` projection,
    /// independent unit-RMS `[CLS ; mean_patch]` `1536d`, and `[50 * 768]` spatial patches).
    pub fn encode_image_platonic_features(
        &self,
        image_bytes: &[u8],
    ) -> Result<PlatonicVisionFeatures> {
        let out = self.encode_image_internal(image_bytes, true, true)?;
        Ok(PlatonicVisionFeatures {
            proj_512: out.proj_512,
            cls_plus_mean_1536: out.platonic_1536.unwrap_or_default(),
            patches_50x768: out.patches.unwrap_or_default(),
        })
    }

    /// Encode a video/screen burst of up to `DEFAULT_FRAME_BURST_MAX` (`8`) evenly-spaced frames,
    /// averaging per-frame unit representations to cancel viewpoint/motion nuisance with zero
    /// video training (`arXiv:2610.39302` Theorem 3 & Table 11, `Slice P1`).
    pub fn encode_frame_burst(&self, frames: &[&[u8]]) -> Result<PlatonicVisionFeatures> {
        self.encode_frame_burst_with_max(frames, DEFAULT_FRAME_BURST_MAX)
    }

    pub fn encode_frame_burst_with_max(
        &self,
        frames: &[&[u8]],
        max_frames: usize,
    ) -> Result<PlatonicVisionFeatures> {
        if frames.is_empty() {
            return Err(InferError::InvalidConfig(
                "encode_frame_burst requires at least 1 frame".into(),
            ));
        }
        let cap = max_frames.max(1);
        let selected_indices: Vec<usize> = if frames.len() <= cap {
            (0..frames.len()).collect()
        } else if cap == 1 {
            vec![frames.len() / 2]
        } else {
            (0..cap)
                .map(|k| (k * (frames.len() - 1)) / (cap - 1))
                .collect()
        };

        if selected_indices.len() == 1 {
            return self.encode_image_platonic_features(frames[selected_indices[0]]);
        }

        let first = self.encode_image_platonic_features(frames[selected_indices[0]])?;
        let mut sum_512 = first.proj_512;
        let mut sum_1536 = first.cls_plus_mean_1536;
        let mut sum_patches = first.patches_50x768;

        for &idx in &selected_indices[1..] {
            let feat = self.encode_image_platonic_features(frames[idx])?;
            for (dst, &src) in sum_512.iter_mut().zip(feat.proj_512.iter()) {
                *dst += src;
            }
            for (dst, &src) in sum_1536.iter_mut().zip(feat.cls_plus_mean_1536.iter()) {
                *dst += src;
            }
            for (dst, &src) in sum_patches.iter_mut().zip(feat.patches_50x768.iter()) {
                *dst += src;
            }
        }

        let inv_f = 1.0f32 / (selected_indices.len() as f32);
        for v in &mut sum_patches {
            *v *= inv_f;
        }
        l2_normalize_inplace(&mut sum_512);
        l2_normalize_inplace(&mut sum_1536);

        Ok(PlatonicVisionFeatures {
            proj_512: sum_512,
            cls_plus_mean_1536: sum_1536,
            patches_50x768: sum_patches,
        })
    }

    fn encode_image_internal(
        &self,
        image_bytes: &[u8],
        export_platonic_1536: bool,
        export_patches: bool,
    ) -> Result<ImageForwardOutput> {
        let inner = &*self.inner;
        let v = &inner.cfg.vision_config;
        let proj_dim = inner.cfg.projection_dim;
        let grid = v.image_size / v.patch_size;
        let num_patches = grid * grid;
        let seq_len = num_patches + 1;
        let patch_in_dim = 3 * v.patch_size * v.patch_size;
        let h = v.hidden_size;
        let inter = v.intermediate_size;

        // 1. Decode + aspect-preserving shortest-side resize + center crop + RGB patch gather `[49, 3072]`.
        let patch_cols = preprocess_clip_patches(image_bytes, v.image_size, v.patch_size)?;

        let mut arena = inner.arenas.acquire();
        let sh = seq_len * h;
        let si = seq_len * inter;
        arena.hidden_a.resize(sh, 0.0);
        arena.hidden_b.resize(sh.max(num_patches * h), 0.0);
        arena.qkv_buf.resize(sh * 3, 0.0);
        arena.attn_out.resize(sh, 0.0);
        arena.mlp_buf.resize(si, 0.0);
        arena.norm_buf.resize(h.max(proj_dim), 0.0);

        let ClipArenaSlices {
            hidden_a,
            hidden_b,
            qkv_buf,
            attn_out,
            mlp_buf,
            norm_buf,
            q_in,
        } = split_clip_arena(&mut arena, sh, sh.max(num_patches * h), si, h.max(proj_dim));

        // 2. Patch linear stem: `[49, 3072] @ patch_embedding.weight^T [768, 3072]` -> `hidden_b[0..49*768]`.
        let patch_w = inner
            .weights
            .linear_weight(&[inner.vis_patch_key.as_str()])?;
        linear_forward_for(
            WorkloadKind::VisionViT,
            &patch_cols,
            num_patches,
            patch_in_dim,
            patch_w,
            None,
            q_in,
            &mut hidden_b[..num_patches * h],
        );

        // 3. Prepend `class_embedding` and add `position_embedding [50, 768]`.
        inner
            .weights
            .copy_embedding_row(&inner.vis_pos_key, 0, &mut norm_buf[..h])?;
        for d in 0..h {
            hidden_a[d] = inner.vis_class_emb[d] + norm_buf[d];
        }
        for p_idx in 0..num_patches {
            let seq_pos = p_idx + 1;
            inner
                .weights
                .copy_embedding_row(&inner.vis_pos_key, seq_pos, &mut norm_buf[..h])?;
            let src = &hidden_b[p_idx * h..(p_idx + 1) * h];
            let dst = &mut hidden_a[seq_pos * h..(seq_pos + 1) * h];
            for d in 0..h {
                dst[d] = src[d] + norm_buf[d];
            }
        }

        // 4. `vision_model.pre_layrnorm(1e-5)`.
        layer_norm(
            hidden_a,
            h,
            &inner.vis_pre_ln_w,
            &inner.vis_pre_ln_b,
            v.layer_norm_eps,
            &mut hidden_b[..sh],
        );
        hidden_a.copy_from_slice(&hidden_b[..sh]);

        // 5. `12` non-causal Pre-LN QuickGELU ViT blocks.
        run_pre_ln_stack(
            WorkloadKind::VisionViT,
            &inner.weights,
            &inner.vis_layers,
            seq_len,
            h,
            v.num_attention_heads,
            inter,
            v.layer_norm_eps,
            false,
            hidden_a,
            &mut hidden_b[..sh],
            qkv_buf,
            attn_out,
            mlp_buf,
            q_in,
        )?;

        let exported_patches = if export_patches {
            Some(hidden_a.to_vec())
        } else {
            None
        };

        // 6. Pool `[CLS]` (`pos 0`) -> `post_layernorm` -> `visual_projection` -> L2 norm.
        layer_norm(
            &hidden_a[..h],
            h,
            &inner.vis_post_ln_w,
            &inner.vis_post_ln_b,
            v.layer_norm_eps,
            &mut norm_buf[..h],
        );

        // Optional `1536d` (`2 * h`) Platonic `[unit_rms(post_ln_cls) ; unit_rms(mean_patch)]` tap
        // (`arXiv:2610.39302` Table 12 & `MSG-026` §4 independent unit-RMS scaling).
        let platonic_1536 = if export_platonic_1536 {
            Some(build_unit_rms_cls_plus_mean_patch(
                &norm_buf[..h],
                &hidden_a[h..seq_len * h],
                num_patches,
                h,
            ))
        } else {
            None
        };

        let vis_proj_w = inner
            .weights
            .linear_weight(&[inner.vis_proj_key.as_str()])?;
        let mut out = vec![0.0f32; proj_dim];
        linear_forward(&norm_buf[..h], 1, h, vis_proj_w, None, q_in, &mut out);
        l2_normalize_inplace(&mut out);

        Ok(ImageForwardOutput {
            proj_512: out,
            platonic_1536,
            patches: exported_patches,
        })
    }

    /// Encode a text query into the shared `512d` CLIP embedding space.
    pub fn encode_text(&self, text: &str) -> Result<Vec<f32>> {
        let ids = self.inner.tokenizer.encode_one(text);
        let eos_idx = ids.len().saturating_sub(1);
        self.encode_text_ids(&ids, eos_idx)
    }

    /// Encode a batch of texts into `512d` CLIP embeddings.
    pub fn encode_text_batch<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for t in texts {
            out.push(self.encode_text(t.as_ref())?);
        }
        Ok(out)
    }

    pub fn encode_text_ids(&self, token_ids: &[u32], eos_idx: usize) -> Result<Vec<f32>> {
        let inner = &*self.inner;
        let t = &inner.cfg.text_config;
        let proj_dim = inner.cfg.projection_dim;
        if token_ids.is_empty() {
            return Err(InferError::InvalidConfig("empty CLIP token_ids".into()));
        }
        let seq_len = token_ids.len().min(t.max_position_embeddings);
        let pooled_idx = eos_idx.min(seq_len - 1);
        let h = t.hidden_size;
        let inter = t.intermediate_size;

        let mut arena = inner.arenas.acquire();
        let sh = seq_len * h;
        let si = seq_len * inter;
        arena.hidden_a.resize(sh, 0.0);
        arena.hidden_b.resize(sh, 0.0);
        arena.qkv_buf.resize(sh * 3, 0.0);
        arena.attn_out.resize(sh, 0.0);
        arena.mlp_buf.resize(si, 0.0);
        arena.norm_buf.resize(h.max(proj_dim), 0.0);

        let ClipArenaSlices {
            hidden_a,
            hidden_b,
            qkv_buf,
            attn_out,
            mlp_buf,
            norm_buf,
            q_in,
        } = split_clip_arena(&mut arena, sh, sh, si, h.max(proj_dim));

        // 1. `token_embedding[id] + position_embedding[pos]`.
        for (pos, &tok_id) in token_ids[..seq_len].iter().enumerate() {
            let dst = &mut hidden_a[pos * h..(pos + 1) * h];
            inner
                .weights
                .copy_embedding_row(&inner.txt_tok_key, tok_id as usize, dst)?;
            inner
                .weights
                .copy_embedding_row(&inner.txt_pos_key, pos, &mut norm_buf[..h])?;
            for d in 0..h {
                dst[d] += norm_buf[d];
            }
        }

        // 2. `12` causal Pre-LN QuickGELU blocks (`causal = true`).
        run_pre_ln_stack(
            WorkloadKind::TextEmbed,
            &inner.weights,
            &inner.txt_layers,
            seq_len,
            h,
            t.num_attention_heads,
            inter,
            t.layer_norm_eps,
            true,
            hidden_a,
            hidden_b,
            qkv_buf,
            attn_out,
            mlp_buf,
            q_in,
        )?;

        // 3. Pool `<|endoftext|>` at `pooled_idx` -> `final_layer_norm` -> `text_projection` -> L2 norm.
        let eos_hidden = &hidden_a[pooled_idx * h..(pooled_idx + 1) * h];
        layer_norm(
            eos_hidden,
            h,
            &inner.txt_final_ln_w,
            &inner.txt_final_ln_b,
            t.layer_norm_eps,
            &mut norm_buf[..h],
        );
        let txt_proj_w = inner
            .weights
            .linear_weight(&[inner.txt_proj_key.as_str()])?;
        let mut out = vec![0.0f32; proj_dim];
        linear_forward(&norm_buf[..h], 1, h, txt_proj_w, None, q_in, &mut out);
        l2_normalize_inplace(&mut out);

        Ok(out)
    }
}

/// Rescale `cls_post_ln [h]` and `mean(spatial_patches) [h]` independently to unit RMS
/// (`v / sqrt(mean(v^2) + 1e-6)`), concatenate into `[2 * h]`, and L2-normalize (`MSG-026` §4).
pub fn build_unit_rms_cls_plus_mean_patch(
    cls_post_ln: &[f32],
    spatial_patches: &[f32],
    num_patches: usize,
    h: usize,
) -> Vec<f32> {
    assert_eq!(cls_post_ln.len(), h);
    assert_eq!(spatial_patches.len(), num_patches * h);

    let mut mean_patch = vec![0.0f32; h];
    if num_patches > 0 {
        let inv_p = 1.0f32 / (num_patches as f32);
        for p in 0..num_patches {
            let tok = &spatial_patches[p * h..(p + 1) * h];
            for d in 0..h {
                mean_patch[d] += tok[d] * inv_p;
            }
        }
    }

    let inv_h = 1.0f32 / (h.max(1) as f32);
    let cls_rms = (cls_post_ln.iter().map(|&x| x * x).sum::<f32>() * inv_h + 1e-6).sqrt();
    let patch_rms = (mean_patch.iter().map(|&x| x * x).sum::<f32>() * inv_h + 1e-6).sqrt();

    let mut concat = Vec::with_capacity(2 * h);
    let inv_cls = 1.0 / cls_rms;
    let inv_patch = 1.0 / patch_rms;
    for &c in cls_post_ln {
        concat.push(c * inv_cls);
    }
    for &p in &mean_patch {
        concat.push(p * inv_patch);
    }
    l2_normalize_inplace(&mut concat);
    concat
}

/// Decode `image_bytes`, resize shortest edge to `image_size` (`CatmullRom`), center-crop
/// `image_size x image_size`, normalize with OpenAI CLIP RGB mean/std, and gather patches
/// in `[num_patches, 3 * patch_size * patch_size]` NCHW-patch order.
pub fn preprocess_clip_patches(
    image_bytes: &[u8],
    image_size: usize,
    patch_size: usize,
) -> Result<Vec<f32>> {
    let img = image::load_from_memory(image_bytes)
        .map_err(|e| InferError::Image(format!("failed to decode image: {e}")))?;
    let (w, h) = (img.width(), img.height());
    if w == 0 || h == 0 {
        return Err(InferError::Image("zero-dimension image".into()));
    }
    let target = image_size as u32;
    let (new_w, new_h) = if w <= h {
        let scaled_h = ((h as f64 * target as f64) / (w as f64)).round() as u32;
        (target, scaled_h.max(target))
    } else {
        let scaled_w = ((w as f64 * target as f64) / (h as f64)).round() as u32;
        (scaled_w.max(target), target)
    };

    let resized = if w == new_w && h == new_h {
        img
    } else {
        img.resize_exact(new_w, new_h, FilterType::CatmullRom)
    };
    let left = (resized.width() - target) / 2;
    let top = (resized.height() - target) / 2;
    let rgb = resized.crop_imm(left, top, target, target).to_rgb8();

    let grid = image_size / patch_size;
    let num_patches = grid * grid;
    let patch_area = patch_size * patch_size;
    let patch_dim = 3 * patch_area;
    let mut out = vec![0.0f32; num_patches * patch_dim];

    for py in 0..grid {
        for px in 0..grid {
            let patch_idx = py * grid + px;
            let dst_patch = &mut out[patch_idx * patch_dim..(patch_idx + 1) * patch_dim];
            for dy in 0..patch_size {
                let y = (py * patch_size + dy) as u32;
                for dx in 0..patch_size {
                    let x = (px * patch_size + dx) as u32;
                    let pixel = rgb.get_pixel(x, y).0;
                    let spatial_off = dy * patch_size + dx;
                    for c in 0..3 {
                        let norm_val = ((pixel[c] as f32) * (1.0 / 255.0) - CLIP_IMAGE_MEAN[c])
                            / CLIP_IMAGE_STD[c];
                        dst_patch[c * patch_area + spatial_off] = norm_val;
                    }
                }
            }
        }
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_pre_ln_stack(
    workload: WorkloadKind,
    weights: &MmapWeights,
    layers: &[PreLnBlockKeys],
    seq_len: usize,
    h: usize,
    heads: usize,
    inter: usize,
    eps: f32,
    causal: bool,
    hidden_a: &mut [f32],
    hidden_b: &mut [f32],
    qkv_buf: &mut [f32],
    attn_out: &mut [f32],
    mlp_buf: &mut [f32],
    q_in: &mut QuantizedInput,
) -> Result<()> {
    let sh = seq_len * h;
    let head_dim = h / heads;

    for layer in layers {
        layer_norm(hidden_a, h, &layer.ln1_w, &layer.ln1_b, eps, hidden_b);

        let q_w = weights.linear_weight(&[layer.q_key.as_str()])?;
        let k_w = weights.linear_weight(&[layer.k_key.as_str()])?;
        let v_w = weights.linear_weight(&[layer.v_key.as_str()])?;
        let (q_slice, kv_rest) = qkv_buf.split_at_mut(sh);
        let (k_slice, v_slice) = kv_rest.split_at_mut(sh);

        if let (LinearWeightView::Q8(qw), LinearWeightView::Q8(kw), LinearWeightView::Q8(vw)) =
            (q_w, k_w, v_w)
        {
            quantize_activations_q8(hidden_b, seq_len, h, q_in);
            matmul_q8_for(workload, q_in, &qw, Some(&layer.q_bias), q_slice);
            matmul_q8_for(workload, q_in, &kw, Some(&layer.k_bias), k_slice);
            matmul_q8_for(workload, q_in, &vw, Some(&layer.v_bias), v_slice);
        } else {
            linear_forward_for(
                workload,
                hidden_b,
                seq_len,
                h,
                q_w,
                Some(&layer.q_bias),
                q_in,
                q_slice,
            );
            linear_forward_for(
                workload,
                hidden_b,
                seq_len,
                h,
                k_w,
                Some(&layer.k_bias),
                q_in,
                k_slice,
            );
            linear_forward_for(
                workload,
                hidden_b,
                seq_len,
                h,
                v_w,
                Some(&layer.v_bias),
                q_in,
                v_slice,
            );
        }

        if head_dim == 64 {
            flash_attention_cpu::<64>(
                q_slice, k_slice, v_slice, seq_len, heads, seq_len, causal, attn_out,
            );
        } else {
            flash_attention_cpu::<32>(
                q_slice, k_slice, v_slice, seq_len, heads, seq_len, causal, attn_out,
            );
        }

        let out_w = weights.linear_weight(&[layer.out_key.as_str()])?;
        linear_forward_for(
            workload,
            attn_out,
            seq_len,
            h,
            out_w,
            Some(&layer.out_bias),
            q_in,
            hidden_b,
        );
        for i in 0..sh {
            hidden_a[i] += hidden_b[i];
        }

        layer_norm(hidden_a, h, &layer.ln2_w, &layer.ln2_b, eps, hidden_b);
        let fc1_w = weights.linear_weight(&[layer.fc1_key.as_str()])?;
        linear_forward_for(
            workload,
            hidden_b,
            seq_len,
            h,
            fc1_w,
            Some(&layer.fc1_bias),
            q_in,
            mlp_buf,
        );
        quick_gelu_inplace(mlp_buf);

        let fc2_w = weights.linear_weight(&[layer.fc2_key.as_str()])?;
        linear_forward_for(
            workload,
            mlp_buf,
            seq_len,
            inter,
            fc2_w,
            Some(&layer.fc2_bias),
            q_in,
            hidden_b,
        );
        for i in 0..sh {
            hidden_a[i] += hidden_b[i];
        }
    }
    Ok(())
}

struct ClipArenaSlices<'a> {
    hidden_a: &'a mut [f32],
    hidden_b: &'a mut [f32],
    qkv_buf: &'a mut [f32],
    attn_out: &'a mut [f32],
    mlp_buf: &'a mut [f32],
    norm_buf: &'a mut [f32],
    q_in: &'a mut QuantizedInput,
}

fn split_clip_arena(
    arena: &mut ScratchArena,
    sh_a: usize,
    sh_b: usize,
    si: usize,
    norm_len: usize,
) -> ClipArenaSlices<'_> {
    ClipArenaSlices {
        hidden_a: &mut arena.hidden_a[..sh_a],
        hidden_b: &mut arena.hidden_b[..sh_b],
        qkv_buf: &mut arena.qkv_buf[..sh_a * 3],
        attn_out: &mut arena.attn_out[..sh_a],
        mlp_buf: &mut arena.mlp_buf[..si],
        norm_buf: &mut arena.norm_buf[..norm_len],
        q_in: &mut arena.q_in,
    }
}

fn load_pre_ln_block(
    weights: &MmapWeights,
    prefix: &str,
    h: usize,
    inter: usize,
) -> Result<PreLnBlockKeys> {
    let ln1_w_key = format!("{prefix}.layer_norm1.weight");
    let ln1_b_key = format!("{prefix}.layer_norm1.bias");
    let q_key = format!("{prefix}.self_attn.q_proj.weight");
    let q_b_key = format!("{prefix}.self_attn.q_proj.bias");
    let k_key = format!("{prefix}.self_attn.k_proj.weight");
    let k_b_key = format!("{prefix}.self_attn.k_proj.bias");
    let v_key = format!("{prefix}.self_attn.v_proj.weight");
    let v_b_key = format!("{prefix}.self_attn.v_proj.bias");
    let out_key = format!("{prefix}.self_attn.out_proj.weight");
    let out_b_key = format!("{prefix}.self_attn.out_proj.bias");
    let ln2_w_key = format!("{prefix}.layer_norm2.weight");
    let ln2_b_key = format!("{prefix}.layer_norm2.bias");
    let fc1_key = format!("{prefix}.mlp.fc1.weight");
    let fc1_b_key = format!("{prefix}.mlp.fc1.bias");
    let fc2_key = format!("{prefix}.mlp.fc2.weight");
    let fc2_b_key = format!("{prefix}.mlp.fc2.bias");

    check_linear(weights, &q_key, h, h)?;
    check_linear(weights, &k_key, h, h)?;
    check_linear(weights, &v_key, h, h)?;
    check_linear(weights, &out_key, h, h)?;
    check_linear(weights, &fc1_key, inter, h)?;
    check_linear(weights, &fc2_key, h, inter)?;

    Ok(PreLnBlockKeys {
        ln1_w: load_vec_checked(weights, &[ln1_w_key.as_str()], h)?,
        ln1_b: load_vec_checked(weights, &[ln1_b_key.as_str()], h)?,
        q_key,
        q_bias: load_vec_checked(weights, &[q_b_key.as_str()], h)?,
        k_key,
        k_bias: load_vec_checked(weights, &[k_b_key.as_str()], h)?,
        v_key,
        v_bias: load_vec_checked(weights, &[v_b_key.as_str()], h)?,
        out_key,
        out_bias: load_vec_checked(weights, &[out_b_key.as_str()], h)?,
        ln2_w: load_vec_checked(weights, &[ln2_w_key.as_str()], h)?,
        ln2_b: load_vec_checked(weights, &[ln2_b_key.as_str()], h)?,
        fc1_key,
        fc1_bias: load_vec_checked(weights, &[fc1_b_key.as_str()], inter)?,
        fc2_key,
        fc2_bias: load_vec_checked(weights, &[fc2_b_key.as_str()], h)?,
    })
}

fn check_linear(weights: &MmapWeights, key: &str, out_dim: usize, in_dim: usize) -> Result<()> {
    let (got_out, got_in) = weights.linear_weight(&[key])?.dims();
    if got_out != out_dim || got_in != in_dim {
        return Err(InferError::ShapeMismatch(format!(
            "{key}: expected [{out_dim}, {in_dim}], got [{got_out}, {got_in}]"
        )));
    }
    Ok(())
}

fn load_vec_checked(
    weights: &MmapWeights,
    candidates: &[&str],
    expected_len: usize,
) -> Result<Vec<f32>> {
    let v = weights.load_f32_vec(candidates)?;
    if v.len() != expected_len {
        return Err(InferError::ShapeMismatch(format!(
            "{}: expected len {expected_len}, got {}",
            candidates.first().copied().unwrap_or("<unknown>"),
            v.len()
        )));
    }
    Ok(v)
}
