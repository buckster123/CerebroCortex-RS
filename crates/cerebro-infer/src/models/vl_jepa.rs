//! Bespoke `64`-aligned `VlJepaPredictor` (`50x768` ViT spatial patches + `384d` query conditioning
//! $\rightarrow$ `384d` BGE target space, `CHARTER.md` `D18`, Slice `I4`).
//!
//! Hardware-sympathetic design (`MSG-018` `I4`):
//! - Every projection dimension (`768`, `512`, `1536`, `384`, `head_dim = 64`) is an exact multiple
//!   of `64` bytes (`2` `Q8_0` blocks) for zero-tail `AVX512_VNNI` `VPDPBUSD` and `CubeCL` Vulkan UMA.
//! - Uses Pre-`RMSNorm(1e-6)`, `SwiGLU`, and **zero linear biases**:
//!   1. `patch_in.weight [512, 768]`: projects `[50, 768]` frozen CLIP ViT-B/32 pre-pool tokens to `[50, 512]`.
//!   2. `query_in.weight [512, 384]` (when `query_384` is provided) or learned `uncond_query [512]`
//!      ($q_0$, used at standalone image ingestion) forms slot `0` of the `[51, 512]` sequence.
//!   3. Adds `pos_embed [51, 512]` (`F16`/`F32` lookup table).
//!   4. `4` bidirectional Pre-`RMSNorm` transformer blocks (`dim = 512, heads = 8, head_dim = 64, mlp = 1536, SwiGLU`).
//!   5. `final_norm` on slot `0` $\rightarrow$ `out_proj.weight [384, 512]` producing both pre-norm
//!      $\tilde{s}_y \in \mathbb{R}^{384}$ (for `SIGReg` / MSE energy) and L2-normalized
//!      $\hat{s}_y \in \mathbb{S}^{383}$ (for `sqlite-vec` `vec0` & `384d` `vision_embeddings`).

use std::sync::Arc;

use serde::Deserialize;

use crate::{
    arena::{ArenaPool, QuantizedInput, ScratchArena},
    gpu::WorkloadKind,
    kernels::{
        flash_attention_cpu, l2_normalize_inplace, linear_forward_for, matmul_q8_for,
        quantize_activations_q8, rms_norm, swiglu,
    },
    models::ClipVitB32Encoder,
    pack::{LinearWeightView, MmapWeights},
    InferError, Result,
};

#[derive(Debug, Clone, Deserialize)]
pub struct VlJepaConfig {
    #[serde(default = "default_num_patches")]
    pub num_patches: usize,
    #[serde(default = "default_patch_dim")]
    pub patch_dim: usize,
    #[serde(default = "default_query_dim")]
    pub query_dim: usize,
    #[serde(default = "default_hidden_dim")]
    pub hidden_dim: usize,
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    #[serde(default = "default_num_heads")]
    pub num_heads: usize,
    #[serde(default = "default_mlp_dim")]
    pub mlp_dim: usize,
    #[serde(default = "default_target_dim")]
    pub target_dim: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
}

const fn default_num_patches() -> usize {
    50
}
const fn default_patch_dim() -> usize {
    768
}
const fn default_query_dim() -> usize {
    384
}
const fn default_hidden_dim() -> usize {
    512
}
const fn default_num_layers() -> usize {
    4
}
const fn default_num_heads() -> usize {
    8
}
const fn default_mlp_dim() -> usize {
    1_536
}
const fn default_target_dim() -> usize {
    384
}
const fn default_rms_eps() -> f32 {
    1e-6
}

impl Default for VlJepaConfig {
    fn default() -> Self {
        Self::bge384_v1()
    }
}

impl VlJepaConfig {
    pub fn bge384_v1() -> Self {
        Self {
            num_patches: 50,
            patch_dim: 768,
            query_dim: 384,
            hidden_dim: 512,
            num_layers: 4,
            num_heads: 8,
            mlp_dim: 1_536,
            target_dim: 384,
            rms_norm_eps: 1e-6,
        }
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice(bytes)?)
    }

    pub fn validate(&self) -> Result<()> {
        if self.num_patches == 0 || self.num_layers == 0 || self.num_heads == 0 {
            return Err(InferError::InvalidConfig(
                "VlJepaConfig counts must be > 0".into(),
            ));
        }
        let hd = self.hidden_dim / self.num_heads;
        if !self.hidden_dim.is_multiple_of(self.num_heads) || (hd != 64 && hd != 32) {
            return Err(InferError::InvalidConfig(format!(
                "VL-JEPA head_dim must be 32 or 64 (hidden={}, heads={})",
                self.hidden_dim, self.num_heads
            )));
        }
        for (label, dim) in [
            ("patch_dim", self.patch_dim),
            ("query_dim", self.query_dim),
            ("hidden_dim", self.hidden_dim),
            ("mlp_dim", self.mlp_dim),
            ("target_dim", self.target_dim),
        ] {
            if dim == 0 || !dim.is_multiple_of(32) {
                return Err(InferError::InvalidConfig(format!(
                    "VL-JEPA {label}={dim} must be a positive multiple of 32"
                )));
            }
        }
        Ok(())
    }
}

/// Output of a `VlJepaPredictor` forward pass.
#[derive(Debug, Clone)]
pub struct VlJepaOutput {
    /// Unnormalized `384d` pre-norm latent $\tilde{s}_y$ (used for `SIGReg` / MSE energy).
    pub pre_norm_latent: Vec<f32>,
    /// L2-normalized `384d` BGE target embedding $\hat{s}_y$ (`v / (norm + 1e-12)`).
    pub embedding: Vec<f32>,
}

struct VlJepaBlockMeta {
    attn_norm_w: Vec<f32>,
    q_key: String,
    k_key: String,
    v_key: String,
    o_key: String,
    mlp_norm_w: Vec<f32>,
    gate_key: String,
    up_key: String,
    down_key: String,
}

struct VlJepaInner {
    cfg: VlJepaConfig,
    weights: MmapWeights,
    arenas: ArenaPool,
    uncond_query: Vec<f32>,
    pos_key: String,
    patch_in_key: String,
    query_in_key: String,
    blocks: Vec<VlJepaBlockMeta>,
    final_norm_w: Vec<f32>,
    out_proj_key: String,
}

/// Thread-safe, `Clone`-cheap `64`-aligned `VL-JEPA` predictor mapping ViT spatial tokens into `384d` BGE space.
#[derive(Clone)]
pub struct VlJepaPredictor {
    inner: Arc<VlJepaInner>,
}

impl VlJepaPredictor {
    pub fn new(weights: MmapWeights, cfg: VlJepaConfig) -> Result<Self> {
        cfg.validate()?;
        let h = cfg.hidden_dim;
        let inter = cfg.mlp_dim;
        let seq_len = cfg.num_patches + 1;

        let uncond_query = load_vec_checked(&weights, "uncond_query", h)?;
        let pos_key = "pos_embed".to_string();
        let (pos_rows, pos_cols) = weights.embedding_shape(&pos_key)?;
        if pos_rows < seq_len || pos_cols != h {
            return Err(InferError::ShapeMismatch(format!(
                "pos_embed: expected >=[{seq_len}, {h}], got [{pos_rows}, {pos_cols}]"
            )));
        }

        let patch_in_key = "patch_in.weight".to_string();
        check_linear(&weights, &patch_in_key, h, cfg.patch_dim)?;

        let query_in_key = "query_in.weight".to_string();
        check_linear(&weights, &query_in_key, h, cfg.query_dim)?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("blocks.{l}");
            let attn_norm_w = load_vec_checked(&weights, &format!("{p}.attn_norm.weight"), h)?;
            let q_key = format!("{p}.attn.q_proj.weight");
            let k_key = format!("{p}.attn.k_proj.weight");
            let v_key = format!("{p}.attn.v_proj.weight");
            let o_key = format!("{p}.attn.o_proj.weight");
            check_linear(&weights, &q_key, h, h)?;
            check_linear(&weights, &k_key, h, h)?;
            check_linear(&weights, &v_key, h, h)?;
            check_linear(&weights, &o_key, h, h)?;

            let mlp_norm_w = load_vec_checked(&weights, &format!("{p}.mlp_norm.weight"), h)?;
            let gate_key = format!("{p}.mlp.gate_proj.weight");
            let up_key = format!("{p}.mlp.up_proj.weight");
            let down_key = format!("{p}.mlp.down_proj.weight");
            check_linear(&weights, &gate_key, inter, h)?;
            check_linear(&weights, &up_key, inter, h)?;
            check_linear(&weights, &down_key, h, inter)?;

            blocks.push(VlJepaBlockMeta {
                attn_norm_w,
                q_key,
                k_key,
                v_key,
                o_key,
                mlp_norm_w,
                gate_key,
                up_key,
                down_key,
            });
        }

        let final_norm_w = load_vec_checked(&weights, "final_norm.weight", h)?;
        let out_proj_key = "out_proj.weight".to_string();
        check_linear(&weights, &out_proj_key, cfg.target_dim, h)?;

        Ok(Self {
            inner: Arc::new(VlJepaInner {
                cfg,
                weights,
                arenas: ArenaPool::new(),
                uncond_query,
                pos_key,
                patch_in_key,
                query_in_key,
                blocks,
                final_norm_w,
                out_proj_key,
            }),
        })
    }

    pub fn config(&self) -> &VlJepaConfig {
        &self.inner.cfg
    }

    /// Encode raw image bytes end-to-end (`ClipVitB32Encoder` spatial patches -> `VlJepaPredictor` `384d` BGE vector).
    pub fn encode_image_to_bge384(
        &self,
        clip: &ClipVitB32Encoder,
        image_bytes: &[u8],
        query_384: Option<&[f32]>,
    ) -> Result<VlJepaOutput> {
        let (_, patches) = clip.encode_image_with_patches(image_bytes)?;
        self.predict_from_patches(&patches, query_384)
    }

    /// Predict `384d` BGE latent + normalized vector from `[num_patches * patch_dim]` ViT pre-pool tokens
    /// and an optional `384d` conditioning query vector (`None` uses learned `uncond_query`).
    pub fn predict_from_patches(
        &self,
        vit_patches: &[f32],
        query_384: Option<&[f32]>,
    ) -> Result<VlJepaOutput> {
        let inner = &*self.inner;
        let cfg = &inner.cfg;
        let np = cfg.num_patches;
        let p_dim = cfg.patch_dim;
        let h = cfg.hidden_dim;
        let inter = cfg.mlp_dim;
        let seq_len = np + 1;
        let head_dim = h / cfg.num_heads;
        let eps = cfg.rms_norm_eps;

        if vit_patches.len() != np * p_dim {
            return Err(InferError::ShapeMismatch(format!(
                "VL-JEPA vit_patches expected {} floats ({np}x{p_dim}), got {}",
                np * p_dim,
                vit_patches.len()
            )));
        }
        if let Some(q) = query_384 {
            if q.len() != cfg.query_dim {
                return Err(InferError::ShapeMismatch(format!(
                    "VL-JEPA query_384 expected len {}, got {}",
                    cfg.query_dim,
                    q.len()
                )));
            }
        }

        let mut arena = inner.arenas.acquire();
        let sh = seq_len * h;
        let si = seq_len * inter;
        arena.hidden_a.resize(sh, 0.0);
        arena.hidden_b.resize(sh, 0.0);
        arena.qkv_buf.resize(sh * 3, 0.0);
        arena.attn_out.resize(sh, 0.0);
        // `mlp_buf` holds `[gate (si) | up (si) | swiglu_out (si)]` = `3 * si` floats!
        arena.mlp_buf.resize(si * 3, 0.0);
        arena.norm_buf.resize(h, 0.0);

        let VlArenaSlices {
            hidden_a,
            hidden_b,
            qkv_buf,
            attn_out,
            mlp_buf,
            norm_buf,
            q_in,
        } = split_vl_arena(&mut arena, sh, si, h);

        // 1. Slot 0: conditioned query (`query_in(s_q)`) or learned unconditional query `q_0`.
        if let Some(sq) = query_384 {
            let qw = inner
                .weights
                .linear_weight(&[inner.query_in_key.as_str()])?;
            linear_forward_for(
                WorkloadKind::VlJepa,
                sq,
                1,
                cfg.query_dim,
                qw,
                None,
                q_in,
                &mut hidden_a[..h],
            );
        } else {
            hidden_a[..h].copy_from_slice(&inner.uncond_query);
        }

        // 2. Slots `1..=np`: project `[np, patch_dim]` ViT tokens -> `[np, h]`.
        let pw = inner
            .weights
            .linear_weight(&[inner.patch_in_key.as_str()])?;
        linear_forward_for(
            WorkloadKind::VlJepa,
            vit_patches,
            np,
            p_dim,
            pw,
            None,
            q_in,
            &mut hidden_a[h..sh],
        );

        // 3. Add `pos_embed [seq_len, h]`.
        for pos in 0..seq_len {
            inner
                .weights
                .copy_embedding_row(&inner.pos_key, pos, norm_buf)?;
            let dst = &mut hidden_a[pos * h..(pos + 1) * h];
            for d in 0..h {
                dst[d] += norm_buf[d];
            }
        }

        // 4. `4` bidirectional Pre-RMSNorm SwiGLU no-bias transformer blocks.
        for blk in &inner.blocks {
            rms_norm(hidden_a, h, &blk.attn_norm_w, eps, hidden_b);

            let q_w = inner.weights.linear_weight(&[blk.q_key.as_str()])?;
            let k_w = inner.weights.linear_weight(&[blk.k_key.as_str()])?;
            let v_w = inner.weights.linear_weight(&[blk.v_key.as_str()])?;
            let (q_slice, kv_rest) = qkv_buf.split_at_mut(sh);
            let (k_slice, v_slice) = kv_rest.split_at_mut(sh);

            if let (LinearWeightView::Q8(qw), LinearWeightView::Q8(kw), LinearWeightView::Q8(vw)) =
                (q_w, k_w, v_w)
            {
                quantize_activations_q8(hidden_b, seq_len, h, q_in);
                matmul_q8_for(WorkloadKind::VlJepa, q_in, &qw, None, q_slice);
                matmul_q8_for(WorkloadKind::VlJepa, q_in, &kw, None, k_slice);
                matmul_q8_for(WorkloadKind::VlJepa, q_in, &vw, None, v_slice);
            } else {
                linear_forward_for(
                    WorkloadKind::VlJepa,
                    hidden_b,
                    seq_len,
                    h,
                    q_w,
                    None,
                    q_in,
                    q_slice,
                );
                linear_forward_for(
                    WorkloadKind::VlJepa,
                    hidden_b,
                    seq_len,
                    h,
                    k_w,
                    None,
                    q_in,
                    k_slice,
                );
                linear_forward_for(
                    WorkloadKind::VlJepa,
                    hidden_b,
                    seq_len,
                    h,
                    v_w,
                    None,
                    q_in,
                    v_slice,
                );
            }

            if head_dim == 64 {
                flash_attention_cpu::<64>(
                    q_slice,
                    k_slice,
                    v_slice,
                    seq_len,
                    cfg.num_heads,
                    seq_len,
                    false,
                    attn_out,
                );
            } else {
                flash_attention_cpu::<32>(
                    q_slice,
                    k_slice,
                    v_slice,
                    seq_len,
                    cfg.num_heads,
                    seq_len,
                    false,
                    attn_out,
                );
            }

            let o_w = inner.weights.linear_weight(&[blk.o_key.as_str()])?;
            linear_forward_for(
                WorkloadKind::VlJepa,
                attn_out,
                seq_len,
                h,
                o_w,
                None,
                q_in,
                hidden_b,
            );
            for i in 0..sh {
                hidden_a[i] += hidden_b[i];
            }

            // Pre-RMSNorm SwiGLU MLP (`down_proj(silu(gate_proj(x)) * up_proj(x))`).
            rms_norm(hidden_a, h, &blk.mlp_norm_w, eps, hidden_b);
            let gate_w = inner.weights.linear_weight(&[blk.gate_key.as_str()])?;
            let up_w = inner.weights.linear_weight(&[blk.up_key.as_str()])?;
            let down_w = inner.weights.linear_weight(&[blk.down_key.as_str()])?;

            let (gate_buf, rest_mlp) = mlp_buf.split_at_mut(si);
            let (up_buf, swiglu_buf) = rest_mlp.split_at_mut(si);

            if let (LinearWeightView::Q8(gw), LinearWeightView::Q8(uw)) = (gate_w, up_w) {
                quantize_activations_q8(hidden_b, seq_len, h, q_in);
                matmul_q8_for(WorkloadKind::VlJepa, q_in, &gw, None, gate_buf);
                matmul_q8_for(WorkloadKind::VlJepa, q_in, &uw, None, up_buf);
            } else {
                linear_forward_for(
                    WorkloadKind::VlJepa,
                    hidden_b,
                    seq_len,
                    h,
                    gate_w,
                    None,
                    q_in,
                    gate_buf,
                );
                linear_forward_for(
                    WorkloadKind::VlJepa,
                    hidden_b,
                    seq_len,
                    h,
                    up_w,
                    None,
                    q_in,
                    up_buf,
                );
            }

            swiglu(gate_buf, up_buf, swiglu_buf);
            linear_forward_for(
                WorkloadKind::VlJepa,
                swiglu_buf,
                seq_len,
                inter,
                down_w,
                None,
                q_in,
                hidden_b,
            );
            for i in 0..sh {
                hidden_a[i] += hidden_b[i];
            }
        }

        // 5. Readout conditioned query slot (`pos 0`) -> `final_norm` -> `out_proj` (`512 -> 384`).
        rms_norm(&hidden_a[..h], h, &inner.final_norm_w, eps, norm_buf);
        let out_w = inner
            .weights
            .linear_weight(&[inner.out_proj_key.as_str()])?;
        let mut pre_norm_latent = vec![0.0f32; cfg.target_dim];
        linear_forward_for(
            WorkloadKind::VlJepa,
            norm_buf,
            1,
            h,
            out_w,
            None,
            q_in,
            &mut pre_norm_latent,
        );

        let mut embedding = pre_norm_latent.clone();
        l2_normalize_inplace(&mut embedding);

        Ok(VlJepaOutput {
            pre_norm_latent,
            embedding,
        })
    }
}

struct VlArenaSlices<'a> {
    hidden_a: &'a mut [f32],
    hidden_b: &'a mut [f32],
    qkv_buf: &'a mut [f32],
    attn_out: &'a mut [f32],
    mlp_buf: &'a mut [f32],
    norm_buf: &'a mut [f32],
    q_in: &'a mut QuantizedInput,
}

fn split_vl_arena(arena: &mut ScratchArena, sh: usize, si: usize, h: usize) -> VlArenaSlices<'_> {
    VlArenaSlices {
        hidden_a: &mut arena.hidden_a[..sh],
        hidden_b: &mut arena.hidden_b[..sh],
        qkv_buf: &mut arena.qkv_buf[..sh * 3],
        attn_out: &mut arena.attn_out[..sh],
        mlp_buf: &mut arena.mlp_buf[..si * 3],
        norm_buf: &mut arena.norm_buf[..h],
        q_in: &mut arena.q_in,
    }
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
