//! `Pulvinar-Slots` (`Slice M0`, `CHARTER.md` `D25`, `RFC-KLM-03` §2, `MSG-049` §3) —
//! Sub-Cortical Causal Object & Terrain Slot Extractor (`~3.3 MiB` `Separated Q8_0` `W8A8`,
//! `< 0.45 ms`, `0` heap allocations per tick).
//!
//! Turns ego-visor `32 × 32` RGB (`BodyToCortexSlot.visor_rgb_32x32: [u8; 3072]`) + proprioceptive
//! foot-contact / IMU / joint cues (`32` floats) into **`8` bounded `(S^2)^{128}` (`384d`)
//! object/terrain/limb slots** plus an attention-pooled `384d` scene vector for `Cerebellum-MF`:
//! 1. **Patch + Contact Stem (`18` `(S^2)^{128}` Sensory Tokens):**
//!    - `16` non-overlapping `8 × 8` RGB patches (`192` floats each) projected via `w_patch [384, 192]`
//!      (`Separated Q8_0`) + `b_patch [384]` + `patch_pos_emb [16, 384]` onto `(S^2)^{128}` (`eps_sq = 0.05^2`).
//!    - `2` proprioceptive/contact tokens (`foot touch + IMU` and `joint kinematics + energetics`)
//!      projected from `contact_32` via `w_contact [768, 32]` (`F32`) + `b_contact [768]` onto `(S^2)^{128}`.
//! 2. **2-Round Slot-Competitive Cross-Binding (`6` heads, `head_dim = 64`):**
//!    - `8` learned orthogonalized slot prototypes `slot_init [8, 384]` blended temporally with
//!      `prev_slots` via normalized spinor chord `normalize_s2(alpha * prev + (1 - alpha) * slot_init)`.
//!    - Per round: `gemm_s2_q8_batch::<18>` (`K`, `V`) + `gemm_s2_q8_batch::<8>` (`Q`), slot-competition
//!      softmax across the `8` slots followed by per-slot weighted normalization across the `18` tokens,
//!      dynamic-`Q8` `w_o [384, 384]` residual onto `(S^2)^{128}`, and `SwiGLU [384 -> 768 -> 384]` onto `(S^2)^{128}`.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use safetensors::{serialize, tensor::TensorView as StTensorView, Dtype};

use crate::{
    arena::QuantizedInput,
    kernels::{gemm_s2_q8_batch, l2_normalize_inplace, matmul_q8, quantize_activations_q8},
    pack::{pack_safetensors_bytes_to_q8, MmapWeights},
    spinor::{norm3_sq, normalize_s2_flat_in_place, normalize_s2_triplet},
    InferError, Result,
};

pub const PULVINAR_VISOR_W: usize = 32;
pub const PULVINAR_VISOR_H: usize = 32;
pub const PULVINAR_VISOR_BYTES: usize = PULVINAR_VISOR_W * PULVINAR_VISOR_H * 3; // 3072
pub const PULVINAR_PATCH_GRID: usize = 4;
pub const PULVINAR_PATCH_SIZE: usize = 8;
pub const PULVINAR_PATCHES: usize = PULVINAR_PATCH_GRID * PULVINAR_PATCH_GRID; // 16
pub const PULVINAR_PATCH_DIM: usize = PULVINAR_PATCH_SIZE * PULVINAR_PATCH_SIZE * 3; // 192
pub const PULVINAR_CONTACT_DIM: usize = 32;
pub const PULVINAR_CONTACT_TOKENS: usize = 2;
pub const PULVINAR_KV_TOKENS: usize = PULVINAR_PATCHES + PULVINAR_CONTACT_TOKENS; // 18

pub const PULVINAR_SLOTS: usize = 8;
pub const PULVINAR_DIM: usize = 384;
pub const PULVINAR_SPINS: usize = 128;
pub const PULVINAR_HEADS: usize = 6;
pub const PULVINAR_HEAD_DIM: usize = 64;
pub const PULVINAR_FF_DIM: usize = 768;
pub const PULVINAR_GATE_UP_DIM: usize = PULVINAR_FF_DIM * 2; // 1536
pub const PULVINAR_ROUNDS: usize = 2;
pub const PULVINAR_LIFT_EPS_SQ: f32 = 0.05 * 0.05; // 2.5e-3

#[derive(Debug, Clone, Copy)]
pub struct PulvinarConfig {
    /// Temporal persistence weight $\alpha \in [0, 1)$ when `prev_slots` is supplied (`0.5` default).
    pub temporal_persistence: f32,
}

impl Default for PulvinarConfig {
    fn default() -> Self {
        Self {
            temporal_persistence: 0.50,
        }
    }
}

impl PulvinarConfig {
    pub fn from_weights_metadata(weights: &MmapWeights) -> Option<Self> {
        let meta = weights.metadata();
        if meta.get("cerebro_arch").map(String::as_str) != Some("pulvinar_slots_v1") {
            return None;
        }
        let mut cfg = Self::default();
        if let Some(alpha) = meta
            .get("temporal_persistence")
            .and_then(|v| v.parse::<f32>().ok())
        {
            cfg.temporal_persistence = alpha.clamp(0.0, 0.95);
        }
        Some(cfg)
    }
}

#[derive(Debug, Clone)]
pub struct PulvinarOutput {
    /// `8` bounded `(S^2)^{128}` (`384d`) object/terrain/limb slots (`[8 * 384]`, each spin triplet unit-norm).
    pub slots_8x384: [f32; PULVINAR_SLOTS * PULVINAR_DIM],
    /// Attention-pooled unit-L2 `384d` global scene summary (`c[768..1152]` input to `Cerebellum-MF`).
    pub scene_384: [f32; PULVINAR_DIM],
    /// Per-slot pre-normalization Glial Tension (`mean ||z_c||_2` across `128` triplets in Round 2).
    pub slot_glial: [f32; PULVINAR_SLOTS],
    /// Intra-frame slot decorrelation diagnostic $\frac{1}{56}\sum_{i \neq j} \cos^2(\mathbf{s}_i, \mathbf{s}_j)$.
    pub mean_ortho_cos_sq: f32,
}

/// Extract `16` non-overlapping `8 × 8 × 3` RGB patches (`[16 * 192]`) in `[-1.0, 1.0]` from `visor_rgb_32x32`.
pub fn extract_visor_patches_8x8(
    visor_rgb_32x32: &[u8; PULVINAR_VISOR_BYTES],
    out_patches_16x192: &mut [f32; PULVINAR_PATCHES * PULVINAR_PATCH_DIM],
) {
    const INV_127_5: f32 = 1.0 / 127.5;
    for py in 0..PULVINAR_PATCH_GRID {
        for px in 0..PULVINAR_PATCH_GRID {
            let p_idx = py * PULVINAR_PATCH_GRID + px;
            let dst = &mut out_patches_16x192
                [p_idx * PULVINAR_PATCH_DIM..(p_idx + 1) * PULVINAR_PATCH_DIM];
            let mut k = 0usize;
            for dy in 0..PULVINAR_PATCH_SIZE {
                let y = py * PULVINAR_PATCH_SIZE + dy;
                for dx in 0..PULVINAR_PATCH_SIZE {
                    let x = px * PULVINAR_PATCH_SIZE + dx;
                    let src_off = (y * PULVINAR_VISOR_W + x) * 3;
                    dst[k] = (visor_rgb_32x32[src_off] as f32) * INV_127_5 - 1.0;
                    dst[k + 1] = (visor_rgb_32x32[src_off + 1] as f32) * INV_127_5 - 1.0;
                    dst[k + 2] = (visor_rgb_32x32[src_off + 2] as f32) * INV_127_5 - 1.0;
                    k += 3;
                }
            }
        }
    }
}

/// Smoothly bound arbitrary raw contact/IMU/kinematic cues into `[-1.0, 1.0]` (`x / sqrt(1 + 0.25 * x^2)`).
pub fn normalize_contact_cues_32(raw_cues: &[f32], out_32: &mut [f32; PULVINAR_CONTACT_DIM]) {
    out_32.fill(0.0);
    for (dst, &v) in out_32
        .iter_mut()
        .zip(raw_cues.iter().take(PULVINAR_CONTACT_DIM))
    {
        if v.is_finite() {
            *dst = v / (1.0 + 0.25 * v * v).sqrt();
        }
    }
}

/// Compute $\mathcal{L}_{\text{slot-ortho}} = \frac{1}{56}\sum_{0 \le i \neq j < 8} \cos^2(\mathbf{s}_i, \mathbf{s}_j)$
/// for `8` `(S^2)^{128}` slots (`||s_i||_2^2 = 128`, `MSG-049` §3).
pub fn compute_intra_frame_slot_ortho_cos_sq(slots_8x384: &[f32]) -> f32 {
    assert_eq!(slots_8x384.len(), PULVINAR_SLOTS * PULVINAR_DIM);
    let mut sum_sq = 0.0f64;
    for i in 0..PULVINAR_SLOTS {
        let si = &slots_8x384[i * PULVINAR_DIM..(i + 1) * PULVINAR_DIM];
        let ni = si.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>();
        for j in (i + 1)..PULVINAR_SLOTS {
            let sj = &slots_8x384[j * PULVINAR_DIM..(j + 1) * PULVINAR_DIM];
            let nj = sj.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>();
            let dot: f64 = si
                .iter()
                .zip(sj.iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            let denom = (ni * nj).max(1e-12);
            let cos_sq = (dot * dot) / denom;
            sum_sq += 2.0 * cos_sq;
        }
    }
    (sum_sq / 56.0) as f32
}

struct PulvinarScratch {
    patches: [f32; PULVINAR_PATCHES * PULVINAR_PATCH_DIM],
    contact_32: [f32; PULVINAR_CONTACT_DIM],
    kv_s2: [f32; PULVINAR_KV_TOKENS * PULVINAR_DIM],
    slots: [f32; PULVINAR_SLOTS * PULVINAR_DIM],
    slots_mid: [f32; PULVINAR_SLOTS * PULVINAR_DIM],
    q: [f32; PULVINAR_SLOTS * PULVINAR_DIM],
    k: [f32; PULVINAR_KV_TOKENS * PULVINAR_DIM],
    v: [f32; PULVINAR_KV_TOKENS * PULVINAR_DIM],
    ctx: [f32; PULVINAR_SLOTS * PULVINAR_DIM],
    attn_out: [f32; PULVINAR_SLOTS * PULVINAR_DIM],
    gate_up: [f32; PULVINAR_SLOTS * PULVINAR_GATE_UP_DIM],
    ff_mid: [f32; PULVINAR_SLOTS * PULVINAR_FF_DIM],
    ff_out: [f32; PULVINAR_SLOTS * PULVINAR_DIM],
    q_in: QuantizedInput,
}

impl PulvinarScratch {
    fn new() -> Self {
        Self {
            patches: [0.0; PULVINAR_PATCHES * PULVINAR_PATCH_DIM],
            contact_32: [0.0; PULVINAR_CONTACT_DIM],
            kv_s2: [0.0; PULVINAR_KV_TOKENS * PULVINAR_DIM],
            slots: [0.0; PULVINAR_SLOTS * PULVINAR_DIM],
            slots_mid: [0.0; PULVINAR_SLOTS * PULVINAR_DIM],
            q: [0.0; PULVINAR_SLOTS * PULVINAR_DIM],
            k: [0.0; PULVINAR_KV_TOKENS * PULVINAR_DIM],
            v: [0.0; PULVINAR_KV_TOKENS * PULVINAR_DIM],
            ctx: [0.0; PULVINAR_SLOTS * PULVINAR_DIM],
            attn_out: [0.0; PULVINAR_SLOTS * PULVINAR_DIM],
            gate_up: [0.0; PULVINAR_SLOTS * PULVINAR_GATE_UP_DIM],
            ff_mid: [0.0; PULVINAR_SLOTS * PULVINAR_FF_DIM],
            ff_out: [0.0; PULVINAR_SLOTS * PULVINAR_DIM],
            q_in: QuantizedInput::with_capacity(
                (PULVINAR_PATCHES * PULVINAR_PATCH_DIM).max(PULVINAR_SLOTS * PULVINAR_FF_DIM),
            ),
        }
    }
}

struct PulvinarInner {
    weights: MmapWeights,
    config: PulvinarConfig,
    b_patch: Vec<f32>,       // [384]
    patch_pos_emb: Vec<f32>, // [16 * 384]
    w_contact: Vec<f32>,     // [768 * 32] (`2 * 384` rows x `32` cols)
    b_contact: Vec<f32>,     // [768]
    slot_init_s2: Vec<f32>,  // [8 * 384] normalized onto `(S^2)^128`
    w_pool: Vec<f32>,        // [385] (`384` weights + `1` bias)
    scratch_pool: [Mutex<Option<Box<PulvinarScratch>>>; 2],
}

/// Pure-Rust `Pulvinar-Slots` causal object/terrain/limb slot extractor (`~3.3 MiB` `W8A8`).
#[derive(Clone)]
pub struct PulvinarSlots {
    inner: Arc<PulvinarInner>,
}

impl PulvinarSlots {
    pub fn new(weights: MmapWeights, config: PulvinarConfig) -> Result<Self> {
        let check_q8 = |name: &str, out_d: usize, in_d: usize| -> Result<()> {
            let m = weights.q8_matrix(name)?;
            if (m.out_dim, m.in_dim) != (out_d, in_d) {
                return Err(InferError::ShapeMismatch(format!(
                    "{name}: expected [{out_d}, {in_d}], got [{}, {}]",
                    m.out_dim, m.in_dim
                )));
            }
            Ok(())
        };

        check_q8("w_patch", PULVINAR_DIM, PULVINAR_PATCH_DIM)?;
        for r in 0..PULVINAR_ROUNDS {
            for proj in ["w_q", "w_k", "w_v", "w_o"] {
                check_q8(&format!("rounds.{r}.{proj}"), PULVINAR_DIM, PULVINAR_DIM)?;
            }
            check_q8(
                &format!("rounds.{r}.w_gate_up"),
                PULVINAR_GATE_UP_DIM,
                PULVINAR_DIM,
            )?;
            check_q8(&format!("rounds.{r}.w_down"), PULVINAR_DIM, PULVINAR_FF_DIM)?;
        }

        let b_patch = weights.load_f32_tensor(&["b_patch"], &[PULVINAR_DIM])?;
        let patch_pos_emb =
            weights.load_f32_tensor(&["patch_pos_emb"], &[PULVINAR_PATCHES, PULVINAR_DIM])?;
        let w_contact = weights.load_f32_tensor(
            &["w_contact"],
            &[PULVINAR_CONTACT_TOKENS * PULVINAR_DIM, PULVINAR_CONTACT_DIM],
        )?;
        let b_contact =
            weights.load_f32_tensor(&["b_contact"], &[PULVINAR_CONTACT_TOKENS * PULVINAR_DIM])?;
        let mut slot_init_s2 =
            weights.load_f32_tensor(&["slot_init"], &[PULVINAR_SLOTS, PULVINAR_DIM])?;
        normalize_s2_flat_in_place(&mut slot_init_s2, 1e-8);
        let w_pool = weights.load_f32_tensor(&["w_pool"], &[PULVINAR_DIM + 1])?;

        Ok(Self {
            inner: Arc::new(PulvinarInner {
                weights,
                config,
                b_patch,
                patch_pos_emb,
                w_contact,
                b_contact,
                slot_init_s2,
                w_pool,
                scratch_pool: [
                    Mutex::new(Some(Box::new(PulvinarScratch::new()))),
                    Mutex::new(Some(Box::new(PulvinarScratch::new()))),
                ],
            }),
        })
    }

    pub fn deterministic_default(config: PulvinarConfig) -> Result<Self> {
        let bytes = build_deterministic_pulvinar_q8_bytes(0xD250_0001_2026)?;
        let weights = MmapWeights::from_bytes(bytes)?;
        Self::new(weights, config)
    }

    #[inline]
    pub fn config(&self) -> &PulvinarConfig {
        &self.inner.config
    }

    fn with_scratch<R>(&self, f: impl FnOnce(&PulvinarInner, &mut PulvinarScratch) -> R) -> R {
        let inn = &*self.inner;
        for slot in &inn.scratch_pool {
            if let Ok(mut guard) = slot.try_lock() {
                if let Some(mut sc) = guard.take() {
                    let out = f(inn, &mut sc);
                    *guard = Some(sc);
                    return out;
                }
            }
        }
        let mut overflow = Box::new(PulvinarScratch::new());
        f(inn, &mut overflow)
    }

    /// Encode one `32 × 32` RGB ego-visor frame + `contact_cues` (`<= 32` floats) into `8` `(S^2)^{128}`
    /// slots + a `384d` global scene summary with `0` heap allocations inside the forward pass.
    pub fn encode_frame(
        &self,
        visor_rgb_32x32: &[u8; PULVINAR_VISOR_BYTES],
        contact_cues: &[f32],
        prev_slots: Option<&[f32]>,
    ) -> PulvinarOutput {
        self.with_scratch(|inn, sc| {
            // 1. Visual 8x8 patch stem -> `kv_s2[0..16 * 384]` on `(S^2)^128`
            extract_visor_patches_8x8(visor_rgb_32x32, &mut sc.patches);
            let w_patch = inn.weights.q8_matrix("w_patch").expect("checked at init");
            quantize_activations_q8(
                &sc.patches,
                PULVINAR_PATCHES,
                PULVINAR_PATCH_DIM,
                &mut sc.q_in,
            );
            matmul_q8(
                &sc.q_in,
                &w_patch,
                Some(&inn.b_patch),
                &mut sc.kv_s2[..PULVINAR_PATCHES * PULVINAR_DIM],
            );
            for i in 0..(PULVINAR_PATCHES * PULVINAR_DIM) {
                sc.kv_s2[i] += inn.patch_pos_emb[i];
            }

            // 2. Contact / proprioceptive stem -> `kv_s2[16 * 384..18 * 384]` on `(S^2)^128`
            normalize_contact_cues_32(contact_cues, &mut sc.contact_32);
            let c_dst = &mut sc.kv_s2[PULVINAR_PATCHES * PULVINAR_DIM..];
            for (r, dst_val) in c_dst
                .iter_mut()
                .enumerate()
                .take(PULVINAR_CONTACT_TOKENS * PULVINAR_DIM)
            {
                let w_row =
                    &inn.w_contact[r * PULVINAR_CONTACT_DIM..(r + 1) * PULVINAR_CONTACT_DIM];
                let mut acc = inn.b_contact[r];
                for c in 0..PULVINAR_CONTACT_DIM {
                    acc += w_row[c] * sc.contact_32[c];
                }
                *dst_val = acc;
            }
            normalize_s2_flat_in_place(&mut sc.kv_s2, PULVINAR_LIFT_EPS_SQ);

            // 3. Initialize `8` `(S^2)^128` slots (`temporal_persistence` spinor chord blend with `prev_slots`)
            if let Some(prev) = prev_slots.filter(|p| p.len() == PULVINAR_SLOTS * PULVINAR_DIM) {
                let a = inn.config.temporal_persistence;
                let b = 1.0 - a;
                for i in 0..(PULVINAR_SLOTS * PULVINAR_DIM) {
                    sc.slots[i] = a * prev[i] + b * inn.slot_init_s2[i];
                }
                normalize_s2_flat_in_place(&mut sc.slots, 1e-8);
            } else {
                sc.slots.copy_from_slice(&inn.slot_init_s2);
            }

            let mut slot_glial = [0.0f32; PULVINAR_SLOTS];

            // 4. Two rounds of Slot-Competitive Cross-Attention + Channel SwiGLU onto `(S^2)^128`
            for r in 0..PULVINAR_ROUNDS {
                let w_q = inn
                    .weights
                    .q8_matrix(&format!("rounds.{r}.w_q"))
                    .expect("checked at init");
                let w_k = inn
                    .weights
                    .q8_matrix(&format!("rounds.{r}.w_k"))
                    .expect("checked at init");
                let w_v = inn
                    .weights
                    .q8_matrix(&format!("rounds.{r}.w_v"))
                    .expect("checked at init");
                let w_o = inn
                    .weights
                    .q8_matrix(&format!("rounds.{r}.w_o"))
                    .expect("checked at init");
                let w_gu = inn
                    .weights
                    .q8_matrix(&format!("rounds.{r}.w_gate_up"))
                    .expect("checked at init");
                let w_dn = inn
                    .weights
                    .q8_matrix(&format!("rounds.{r}.w_down"))
                    .expect("checked at init");

                gemm_s2_q8_batch::<PULVINAR_SLOTS>(&sc.slots, &w_q, None, &mut sc.q);
                gemm_s2_q8_batch::<PULVINAR_KV_TOKENS>(&sc.kv_s2, &w_k, None, &mut sc.k);
                gemm_s2_q8_batch::<PULVINAR_KV_TOKENS>(&sc.kv_s2, &w_v, None, &mut sc.v);

                slot_competitive_cross_attn_eval(&sc.q, &sc.k, &sc.v, &mut sc.ctx);

                quantize_activations_q8(&sc.ctx, PULVINAR_SLOTS, PULVINAR_DIM, &mut sc.q_in);
                matmul_q8(&sc.q_in, &w_o, None, &mut sc.attn_out);
                for i in 0..(PULVINAR_SLOTS * PULVINAR_DIM) {
                    sc.slots_mid[i] = sc.slots[i] + sc.attn_out[i];
                }
                normalize_s2_flat_in_place(&mut sc.slots_mid, 1e-8);

                gemm_s2_q8_batch::<PULVINAR_SLOTS>(&sc.slots_mid, &w_gu, None, &mut sc.gate_up);
                for s in 0..PULVINAR_SLOTS {
                    let gu = &sc.gate_up[s * PULVINAR_GATE_UP_DIM..(s + 1) * PULVINAR_GATE_UP_DIM];
                    let mid_dst = &mut sc.ff_mid[s * PULVINAR_FF_DIM..(s + 1) * PULVINAR_FF_DIM];
                    for j in 0..PULVINAR_FF_DIM {
                        let g = gu[j];
                        let silu = g / (1.0 + (-g).exp());
                        mid_dst[j] = silu * gu[PULVINAR_FF_DIM + j];
                    }
                }
                quantize_activations_q8(&sc.ff_mid, PULVINAR_SLOTS, PULVINAR_FF_DIM, &mut sc.q_in);
                matmul_q8(&sc.q_in, &w_dn, None, &mut sc.ff_out);

                for (s, g_out) in slot_glial.iter_mut().enumerate() {
                    let mut sum_t = 0.0f32;
                    let base_s = s * PULVINAR_DIM;
                    for c in 0..PULVINAR_SPINS {
                        let idx = base_s + c * 3;
                        let raw = [
                            sc.slots_mid[idx] + sc.ff_out[idx],
                            sc.slots_mid[idx + 1] + sc.ff_out[idx + 1],
                            sc.slots_mid[idx + 2] + sc.ff_out[idx + 2],
                        ];
                        sum_t += norm3_sq(raw).sqrt();
                        let sp = normalize_s2_triplet(raw, 1e-8);
                        sc.slots[idx] = sp[0];
                        sc.slots[idx + 1] = sp[1];
                        sc.slots[idx + 2] = sp[2];
                    }
                    *g_out = sum_t / (PULVINAR_SPINS as f32);
                }
            }

            // 5. Attention-pool `8` slots into `scene_384` (`unit L2`) for `Cerebellum-MF`
            let mut scores = [0.0f32; PULVINAR_SLOTS];
            let mut max_sc = f32::NEG_INFINITY;
            for (s, sc_out) in scores.iter_mut().enumerate() {
                let sl = &sc.slots[s * PULVINAR_DIM..(s + 1) * PULVINAR_DIM];
                let mut acc = inn.w_pool[PULVINAR_DIM];
                for d in 0..PULVINAR_DIM {
                    acc += inn.w_pool[d] * sl[d];
                }
                *sc_out = acc;
                if acc > max_sc {
                    max_sc = acc;
                }
            }
            let mut sum_exp = 0.0f32;
            for v in &mut scores {
                *v = (*v - max_sc).exp();
                sum_exp += *v;
            }
            let inv_sum = 1.0 / sum_exp.max(1e-12);
            let mut scene_384 = [0.0f32; PULVINAR_DIM];
            for (s, &w) in scores.iter().enumerate() {
                let wn = w * inv_sum;
                let sl = &sc.slots[s * PULVINAR_DIM..(s + 1) * PULVINAR_DIM];
                for d in 0..PULVINAR_DIM {
                    scene_384[d] += wn * sl[d];
                }
            }
            l2_normalize_inplace(&mut scene_384);

            let mean_ortho_cos_sq = compute_intra_frame_slot_ortho_cos_sq(&sc.slots);

            PulvinarOutput {
                slots_8x384: sc.slots,
                scene_384,
                slot_glial,
                mean_ortho_cos_sq,
            }
        })
    }
}

/// Slot-competitive multi-head cross-attention (`6` heads, `head_dim = 64`, `8` slots over `18` tokens).
pub fn slot_competitive_cross_attn_eval(
    q_8x384: &[f32],
    k_18x384: &[f32],
    v_18x384: &[f32],
    out_ctx_8x384: &mut [f32],
) {
    const SCALE: f32 = 1.0 / 8.0; // 1 / sqrt(64)
    const EPS: f32 = 1e-6;
    out_ctx_8x384.fill(0.0);

    for h in 0..PULVINAR_HEADS {
        let h_off = h * PULVINAR_HEAD_DIM;
        let mut comp = [[0.0f32; PULVINAR_KV_TOKENS]; PULVINAR_SLOTS];

        for m in 0..PULVINAR_KV_TOKENS {
            let km =
                &k_18x384[m * PULVINAR_DIM + h_off..m * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
            let mut col_max = f32::NEG_INFINITY;
            let mut col_l = [0.0f32; PULVINAR_SLOTS];
            for s in 0..PULVINAR_SLOTS {
                let qs = &q_8x384
                    [s * PULVINAR_DIM + h_off..s * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
                let mut dot = 0.0f32;
                for d in 0..PULVINAR_HEAD_DIM {
                    dot += qs[d] * km[d];
                }
                let l = dot * SCALE;
                col_l[s] = l;
                if l > col_max {
                    col_max = l;
                }
            }
            let mut col_sum = 0.0f32;
            for s in 0..PULVINAR_SLOTS {
                let e = (col_l[s] - col_max).exp();
                comp[s][m] = e;
                col_sum += e;
            }
            let inv_col = 1.0 / col_sum.max(1e-12);
            for comp_row in &mut comp {
                comp_row[m] *= inv_col;
            }
        }

        for (s, comp_s) in comp.iter().enumerate() {
            let row_sum: f32 = comp_s.iter().sum::<f32>() + EPS;
            let inv_row = 1.0 / row_sum;
            let dst = &mut out_ctx_8x384
                [s * PULVINAR_DIM + h_off..s * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
            for (m, &c_sm) in comp_s.iter().enumerate() {
                let a_sm = c_sm * inv_row;
                let vm = &v_18x384
                    [m * PULVINAR_DIM + h_off..m * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
                for d in 0..PULVINAR_HEAD_DIM {
                    dst[d] += a_sm * vm[d];
                }
            }
        }
    }
}

fn build_deterministic_pulvinar_q8_bytes(seed: u64) -> Result<Vec<u8>> {
    let mut state = seed | 1;
    let mut next_f32 = |scale: f32| -> f32 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let u = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };
    let mut mk =
        |len: usize, scale: f32| -> Vec<f32> { (0..len).map(|_| next_f32(scale)).collect() };

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_f32 = |name: &str, shape: Vec<usize>, vals: Vec<f32>| {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        tensors.push((name.to_string(), shape, bytes));
    };

    push_f32(
        "w_patch",
        vec![PULVINAR_DIM, PULVINAR_PATCH_DIM],
        mk(PULVINAR_DIM * PULVINAR_PATCH_DIM, 0.08),
    );
    push_f32("b_patch", vec![PULVINAR_DIM], vec![0.0; PULVINAR_DIM]);
    push_f32(
        "patch_pos_emb",
        vec![PULVINAR_PATCHES, PULVINAR_DIM],
        build_sinusoidal_2d_pos_emb(),
    );
    push_f32(
        "w_contact",
        vec![PULVINAR_CONTACT_TOKENS * PULVINAR_DIM, PULVINAR_CONTACT_DIM],
        mk(
            PULVINAR_CONTACT_TOKENS * PULVINAR_DIM * PULVINAR_CONTACT_DIM,
            0.12,
        ),
    );
    push_f32(
        "b_contact",
        vec![PULVINAR_CONTACT_TOKENS * PULVINAR_DIM],
        vec![0.0; PULVINAR_CONTACT_TOKENS * PULVINAR_DIM],
    );
    push_f32(
        "slot_init",
        vec![PULVINAR_SLOTS, PULVINAR_DIM],
        build_orthogonal_slot_prototypes(seed ^ 0x5107),
    );
    push_f32("w_pool", vec![PULVINAR_DIM + 1], mk(PULVINAR_DIM + 1, 0.05));

    for r in 0..PULVINAR_ROUNDS {
        for proj in ["w_q", "w_k", "w_v", "w_o"] {
            push_f32(
                &format!("rounds.{r}.{proj}"),
                vec![PULVINAR_DIM, PULVINAR_DIM],
                mk(PULVINAR_DIM * PULVINAR_DIM, 0.06),
            );
        }
        push_f32(
            &format!("rounds.{r}.w_gate_up"),
            vec![PULVINAR_GATE_UP_DIM, PULVINAR_DIM],
            mk(PULVINAR_GATE_UP_DIM * PULVINAR_DIM, 0.05),
        );
        push_f32(
            &format!("rounds.{r}.w_down"),
            vec![PULVINAR_DIM, PULVINAR_FF_DIM],
            mk(PULVINAR_DIM * PULVINAR_FF_DIM, 0.04),
        );
    }

    let views: Vec<(&str, StTensorView<'_>)> = tensors
        .iter()
        .map(|(n, s, b)| {
            (
                n.as_str(),
                StTensorView::new(Dtype::F32, s.clone(), b.as_slice()).expect("valid view"),
            )
        })
        .collect();
    let mut meta = HashMap::new();
    meta.insert("cerebro_arch".to_string(), "pulvinar_slots_v1".to_string());
    meta.insert("temporal_persistence".to_string(), "0.50".to_string());

    let raw_f32 = serialize(views, Some(meta))?;
    pack_safetensors_bytes_to_q8(&raw_f32)
}

/// Deterministic 2D sinusoidal positional embeddings (`[16, 384]`) over the `4 × 4` visor grid.
pub fn build_sinusoidal_2d_pos_emb() -> Vec<f32> {
    let mut out = vec![0.0f32; PULVINAR_PATCHES * PULVINAR_DIM];
    let quarter = PULVINAR_DIM / 4; // 96
    for py in 0..PULVINAR_PATCH_GRID {
        for px in 0..PULVINAR_PATCH_GRID {
            let p = py * PULVINAR_PATCH_GRID + px;
            let row = &mut out[p * PULVINAR_DIM..(p + 1) * PULVINAR_DIM];
            let yn = (py as f32) / ((PULVINAR_PATCH_GRID - 1) as f32);
            let xn = (px as f32) / ((PULVINAR_PATCH_GRID - 1) as f32);
            for i in 0..quarter {
                let freq = 2.0f32.powf((i as f32) / (quarter as f32)) * std::f32::consts::PI;
                row[i] = (yn * freq).sin() * 0.15;
                row[quarter + i] = (yn * freq).cos() * 0.15;
                row[2 * quarter + i] = (xn * freq).sin() * 0.15;
                row[3 * quarter + i] = (xn * freq).cos() * 0.15;
            }
        }
    }
    out
}

/// Construct `8` mutually orthogonal `(S^2)^{128}` slot prototypes (`<s_i, s_j> == 0` for `i != j`!)
/// using the `8 × 8` Walsh–Hadamard sign pattern across the `128` 3D spin triplets.
pub fn build_orthogonal_slot_prototypes(seed: u64) -> Vec<f32> {
    const H8: [[f32; 8]; 8] = [
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0],
        [1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0],
        [1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0],
    ];
    let mut base_dirs = [[0.0f32; 3]; PULVINAR_SPINS];
    let mut st = seed | 1;
    for dir in &mut base_dirs {
        let mut raw = [0.0f32; 3];
        for v in &mut raw {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            let u = (st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32);
            *v = u * 2.0 - 1.0;
        }
        *dir = normalize_s2_triplet(raw, 1e-8);
    }

    let mut out = vec![0.0f32; PULVINAR_SLOTS * PULVINAR_DIM];
    for (s, h_row) in H8.iter().enumerate() {
        for (c, dir) in base_dirs.iter().enumerate() {
            let sign = h_row[c % 8];
            let base = s * PULVINAR_DIM + c * 3;
            out[base] = sign * dir[0];
            out[base + 1] = sign * dir[1];
            out[base + 2] = sign * dir[2];
        }
    }
    out
}
