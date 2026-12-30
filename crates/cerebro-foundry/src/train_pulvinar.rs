//! `Slice M0` (`CHARTER.md` `D25`, `RFC-KLM-03` §2, `MSG-049` §3) — 100% Pure-Rust
//! `Pulvinar-Slots` Trainer (`C-JEPA` Masked-Slot Causal Intervention + `SIGReg` +
//! Intra-Frame Slot Decorrelation $\mathcal{L}_{\text{slot-ortho}}$ + `Muon`/`AdamW` +
//! `round_ties_even()` `W8A8` STE QAT + Live `cerebro_infer::PulvinarSlots` Parity Gate).

use std::{
    collections::BTreeMap,
    fs::File,
    path::{Path, PathBuf},
    time::Instant,
};

use cerebro_infer::{
    build_orthogonal_slot_prototypes, build_sinusoidal_2d_pos_emb, extract_visor_patches_8x8,
    normalize_contact_cues_32, MmapWeights, PulvinarConfig, PulvinarSlots, PULVINAR_CONTACT_DIM,
    PULVINAR_CONTACT_TOKENS, PULVINAR_DIM, PULVINAR_FF_DIM, PULVINAR_GATE_UP_DIM, PULVINAR_HEADS,
    PULVINAR_HEAD_DIM, PULVINAR_KV_TOKENS, PULVINAR_LIFT_EPS_SQ, PULVINAR_PATCHES,
    PULVINAR_PATCH_DIM, PULVINAR_ROUNDS, PULVINAR_SLOTS, PULVINAR_SPINS, PULVINAR_VISOR_BYTES,
    PULVINAR_VISOR_H, PULVINAR_VISOR_W,
};
use safetensors::{Dtype, SafeTensors};
use serde::Serialize;

use crate::{
    backend::FoundryBackend,
    block::TrainableBlock,
    export::{export_q8_safetensors_file, ExportTensor},
    ops::{
        sigreg_epps_pulley_loss_and_grad, LinearBlock, LinearCache, LinearQatMode,
        S2TripletNormBlock, S2TripletNormCache, SwiGluBlock, SwiGluCache,
    },
    optim::{
        AdamWConfig, CosineLrSchedule, HybridOptimizer, HybridParamSpec, MuonConfig, MuonScaleMode,
    },
    tensor::{FoundryRng, ParamGradSlice, TensorMut, TensorView},
};

pub const PULVINAR_ACTION_DIM: usize = 8;
const SLOT_CANVAS_FLOATS: usize = PULVINAR_SLOTS * PULVINAR_DIM; // 3072
const KV_CANVAS_FLOATS: usize = PULVINAR_KV_TOKENS * PULVINAR_DIM; // 6912

#[derive(Debug, Clone)]
pub struct PulvinarTrainConfig {
    /// Optional `.safetensors` transition shard (`visor_rgb_t`, `contact_t`, `action_t`, `visor_rgb_next`, `contact_next`).
    pub dataset_path: Option<PathBuf>,
    /// Output `.q8.safetensors` path.
    pub out_q8_path: PathBuf,
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub ortho_weight: f32,
    pub sigreg_weight: f32,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PulvinarTrainReport {
    pub out_q8_path: String,
    pub q8_bytes: usize,
    pub train_rows: usize,
    pub eval_rows: usize,
    pub steps: usize,
    pub batch_size: usize,
    pub initial_masked_slot_cos: f32,
    pub final_masked_slot_cos: f32,
    pub initial_intra_frame_cos_sq: f32,
    pub final_intra_frame_cos_sq: f32,
    pub qat_vs_serve_slot_cosine: f32,
    pub infer_latency_us: f64,
    pub muon_params: Vec<String>,
    pub adamw_params: Vec<String>,
    pub runtime_smoke_passed: bool,
    pub elapsed_sec: f64,
}

#[derive(Clone, Debug)]
pub struct PulvinarTransitionRow {
    pub visor_t: [u8; PULVINAR_VISOR_BYTES],
    pub contact_t: [f32; PULVINAR_CONTACT_DIM],
    pub action_t: [f32; PULVINAR_ACTION_DIM],
    pub visor_next: [u8; PULVINAR_VISOR_BYTES],
    pub contact_next: [f32; PULVINAR_CONTACT_DIM],
    pub prev_visor: Option<[u8; PULVINAR_VISOR_BYTES]>,
    pub prev_contact: Option<[f32; PULVINAR_CONTACT_DIM]>,
}

/// Exact analytical loss & gradient (`f64` accumulator) for the `MSG-049` §3 intra-frame slot
/// decorrelation penalty:
/// $$\mathcal{L}_{\text{slot-ortho}} = \frac{1}{B \cdot 56}\sum_{b=0}^{B-1}\sum_{0 \le i \neq j < 8} \left(\frac{\langle \mathbf{s}_{b,i}, \mathbf{s}_{b,j}\rangle}{128}\right)^2$$
///
/// On `(S^2)^{128}`, $\|\mathbf{s}_{b,i}\|_2^2 = 128$, so $\langle \mathbf{s}_{b,i}, \mathbf{s}_{b,j}\rangle / 128 = \cos(\mathbf{s}_{b,i}, \mathbf{s}_{b,j})$
/// identically without square-root poles.
pub fn intra_frame_slot_ortho_loss_and_grad_f64(
    slots_b_8x384: &TensorView<'_>,
    grad_out: &mut TensorMut<'_>,
) -> f64 {
    let b = slots_b_8x384.rows;
    assert_eq!(slots_b_8x384.cols, SLOT_CANVAS_FLOATS);
    assert_eq!(grad_out.rows, b);
    assert_eq!(grad_out.cols, SLOT_CANVAS_FLOATS);
    grad_out.data.fill(0.0);
    if b == 0 {
        return 0.0;
    }

    const INV_128_SQ: f64 = 1.0 / (128.0 * 128.0);
    let pair_norm = 1.0 / ((b as f64) * 56.0);
    let grad_coeff = 4.0 * INV_128_SQ * pair_norm;
    let loss_coeff = 2.0 * INV_128_SQ * pair_norm;

    let mut total_loss = 0.0f64;
    for bi in 0..b {
        let frame = slots_b_8x384.row(bi);
        let g_frame = grad_out.row_mut(bi);
        for i in 0..PULVINAR_SLOTS {
            let si = &frame[i * PULVINAR_DIM..(i + 1) * PULVINAR_DIM];
            for j in (i + 1)..PULVINAR_SLOTS {
                let sj = &frame[j * PULVINAR_DIM..(j + 1) * PULVINAR_DIM];
                let mut dot = 0.0f64;
                for d in 0..PULVINAR_DIM {
                    dot += (si[d] as f64) * (sj[d] as f64);
                }
                total_loss += loss_coeff * dot * dot;
                let c = grad_coeff * dot;
                for d in 0..PULVINAR_DIM {
                    let sjd = sj[d] as f64;
                    let sid = si[d] as f64;
                    g_frame[i * PULVINAR_DIM + d] += (c * sjd) as f32;
                    g_frame[j * PULVINAR_DIM + d] += (c * sid) as f32;
                }
            }
        }
    }
    total_loss
}

/// Cache for differentiable batched Slot-Competitive Multi-Head Cross-Attention (`6` heads, `8` slots, `18` KV tokens).
#[derive(Clone, Default)]
pub struct SlotCompetitiveCrossAttnCache {
    pub batch: usize,
    pub q: Vec<f32>,     // [B * 8 * 384]
    pub k: Vec<f32>,     // [B * 18 * 384]
    pub v: Vec<f32>,     // [B * 18 * 384]
    pub comp: Vec<f32>,  // [B * 6 * 8 * 18]
    pub attn: Vec<f32>,  // [B * 6 * 8 * 18]
    pub row_z: Vec<f32>, // [B * 6 * 8]
}

/// Differentiable forward pass for batched Slot-Competitive Multi-Head Cross-Attention
/// (`Q: [B, 8, 384]`, `K: [B, 18, 384]`, `V: [B, 18, 384] -> Out: [B, 8, 384]`).
pub fn slot_competitive_cross_attn_forward(
    b: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cache: &mut SlotCompetitiveCrossAttnCache,
    out_ctx: &mut [f32],
) {
    const SCALE: f64 = 1.0 / 8.0; // 1 / sqrt(64)
    const EPS: f64 = 1e-6;
    assert_eq!(q.len(), b * SLOT_CANVAS_FLOATS);
    assert_eq!(k.len(), b * KV_CANVAS_FLOATS);
    assert_eq!(v.len(), b * KV_CANVAS_FLOATS);
    assert_eq!(out_ctx.len(), b * SLOT_CANVAS_FLOATS);

    cache.batch = b;
    cache.q.resize(q.len(), 0.0);
    cache.q.copy_from_slice(q);
    cache.k.resize(k.len(), 0.0);
    cache.k.copy_from_slice(k);
    cache.v.resize(v.len(), 0.0);
    cache.v.copy_from_slice(v);

    let mat_stride = PULVINAR_SLOTS * PULVINAR_KV_TOKENS; // 144
    cache.comp.resize(b * PULVINAR_HEADS * mat_stride, 0.0);
    cache.attn.resize(b * PULVINAR_HEADS * mat_stride, 0.0);
    cache.row_z.resize(b * PULVINAR_HEADS * PULVINAR_SLOTS, 0.0);
    out_ctx.fill(0.0);

    for bi in 0..b {
        let qb = &q[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS];
        let kb = &k[bi * KV_CANVAS_FLOATS..(bi + 1) * KV_CANVAS_FLOATS];
        let vb = &v[bi * KV_CANVAS_FLOATS..(bi + 1) * KV_CANVAS_FLOATS];
        let ob = &mut out_ctx[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS];

        for h in 0..PULVINAR_HEADS {
            let h_off = h * PULVINAR_HEAD_DIM;
            let bh = bi * PULVINAR_HEADS + h;
            let comp_bh = &mut cache.comp[bh * mat_stride..(bh + 1) * mat_stride];
            let attn_bh = &mut cache.attn[bh * mat_stride..(bh + 1) * mat_stride];
            let z_bh = &mut cache.row_z[bh * PULVINAR_SLOTS..(bh + 1) * PULVINAR_SLOTS];

            for m in 0..PULVINAR_KV_TOKENS {
                let km =
                    &kb[m * PULVINAR_DIM + h_off..m * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
                let mut col_max = f64::NEG_INFINITY;
                let mut col_l = [0.0f64; PULVINAR_SLOTS];
                for s in 0..PULVINAR_SLOTS {
                    let qs =
                        &qb[s * PULVINAR_DIM + h_off..s * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
                    let mut dot = 0.0f64;
                    for d in 0..PULVINAR_HEAD_DIM {
                        dot += (qs[d] as f64) * (km[d] as f64);
                    }
                    let l = dot * SCALE;
                    col_l[s] = l;
                    if l > col_max {
                        col_max = l;
                    }
                }
                let mut col_sum = 0.0f64;
                let mut col_e = [0.0f64; PULVINAR_SLOTS];
                for s in 0..PULVINAR_SLOTS {
                    let e = (col_l[s] - col_max).exp();
                    col_e[s] = e;
                    col_sum += e;
                }
                let inv_col = 1.0 / col_sum;
                for s in 0..PULVINAR_SLOTS {
                    comp_bh[s * PULVINAR_KV_TOKENS + m] = (col_e[s] * inv_col) as f32;
                }
            }

            for s in 0..PULVINAR_SLOTS {
                let c_row = &comp_bh[s * PULVINAR_KV_TOKENS..(s + 1) * PULVINAR_KV_TOKENS];
                let z: f64 = c_row.iter().map(|&c| c as f64).sum::<f64>() + EPS;
                z_bh[s] = z as f32;
                let inv_z = 1.0 / z;
                let a_row = &mut attn_bh[s * PULVINAR_KV_TOKENS..(s + 1) * PULVINAR_KV_TOKENS];
                let dst =
                    &mut ob[s * PULVINAR_DIM + h_off..s * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
                for m in 0..PULVINAR_KV_TOKENS {
                    let a = (c_row[m] as f64) * inv_z;
                    a_row[m] = a as f32;
                    let vm =
                        &vb[m * PULVINAR_DIM + h_off..m * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
                    for d in 0..PULVINAR_HEAD_DIM {
                        dst[d] += (a * (vm[d] as f64)) as f32;
                    }
                }
            }
        }
    }
}

/// Exact analytical VJP (`backward`) for batched Slot-Competitive Multi-Head Cross-Attention.
pub fn slot_competitive_cross_attn_backward(
    d_out_ctx: &[f32],
    cache: &SlotCompetitiveCrossAttnCache,
    dq_out: &mut [f32],
    dk_out: &mut [f32],
    dv_out: &mut [f32],
) {
    const SCALE: f64 = 1.0 / 8.0;
    let b = cache.batch;
    assert_eq!(d_out_ctx.len(), b * SLOT_CANVAS_FLOATS);
    assert_eq!(dq_out.len(), b * SLOT_CANVAS_FLOATS);
    assert_eq!(dk_out.len(), b * KV_CANVAS_FLOATS);
    assert_eq!(dv_out.len(), b * KV_CANVAS_FLOATS);

    dq_out.fill(0.0);
    dk_out.fill(0.0);
    dv_out.fill(0.0);
    let mat_stride = PULVINAR_SLOTS * PULVINAR_KV_TOKENS;

    for bi in 0..b {
        let qb = &cache.q[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS];
        let kb = &cache.k[bi * KV_CANVAS_FLOATS..(bi + 1) * KV_CANVAS_FLOATS];
        let vb = &cache.v[bi * KV_CANVAS_FLOATS..(bi + 1) * KV_CANVAS_FLOATS];
        let dob = &d_out_ctx[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS];

        let dqb = &mut dq_out[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS];
        let dkb = &mut dk_out[bi * KV_CANVAS_FLOATS..(bi + 1) * KV_CANVAS_FLOATS];
        let dvb = &mut dv_out[bi * KV_CANVAS_FLOATS..(bi + 1) * KV_CANVAS_FLOATS];

        for h in 0..PULVINAR_HEADS {
            let h_off = h * PULVINAR_HEAD_DIM;
            let bh = bi * PULVINAR_HEADS + h;
            let comp_bh = &cache.comp[bh * mat_stride..(bh + 1) * mat_stride];
            let attn_bh = &cache.attn[bh * mat_stride..(bh + 1) * mat_stride];
            let z_bh = &cache.row_z[bh * PULVINAR_SLOTS..(bh + 1) * PULVINAR_SLOTS];

            // 1. `O[s, d] = sum_m A[s, m] * V[m, d]` -> `dV` and `dA`
            let mut da = [[0.0f64; PULVINAR_KV_TOKENS]; PULVINAR_SLOTS];
            for s in 0..PULVINAR_SLOTS {
                let do_s =
                    &dob[s * PULVINAR_DIM + h_off..s * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
                for m in 0..PULVINAR_KV_TOKENS {
                    let a_sm = attn_bh[s * PULVINAR_KV_TOKENS + m] as f64;
                    let vm =
                        &vb[m * PULVINAR_DIM + h_off..m * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
                    let dvm = &mut dvb
                        [m * PULVINAR_DIM + h_off..m * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
                    let mut dot_ov = 0.0f64;
                    for d in 0..PULVINAR_HEAD_DIM {
                        let dod = do_s[d] as f64;
                        dvm[d] += (a_sm * dod) as f32;
                        dot_ov += dod * (vm[d] as f64);
                    }
                    da[s][m] = dot_ov;
                }
            }

            // 2. `A[s, m] = C[s, m] / Z[s]` -> `dC[s, m] = (dA[s, m] - sum_{m'} dA[s, m'] * A[s, m']) / Z[s]`
            let mut dc = [[0.0f64; PULVINAR_KV_TOKENS]; PULVINAR_SLOTS];
            for s in 0..PULVINAR_SLOTS {
                let inv_z = 1.0 / (z_bh[s] as f64);
                let mut row_dot = 0.0f64;
                for m in 0..PULVINAR_KV_TOKENS {
                    row_dot += da[s][m] * (attn_bh[s * PULVINAR_KV_TOKENS + m] as f64);
                }
                for m in 0..PULVINAR_KV_TOKENS {
                    dc[s][m] = (da[s][m] - row_dot) * inv_z;
                }
            }

            // 3. Column-wise softmax `C[s, m] = softmax_{s'}(L[s', m])` -> `dL[s, m]`
            let mut dl = [[0.0f64; PULVINAR_KV_TOKENS]; PULVINAR_SLOTS];
            for m in 0..PULVINAR_KV_TOKENS {
                let mut col_dot = 0.0f64;
                for s in 0..PULVINAR_SLOTS {
                    col_dot += dc[s][m] * (comp_bh[s * PULVINAR_KV_TOKENS + m] as f64);
                }
                for s in 0..PULVINAR_SLOTS {
                    let c_sm = comp_bh[s * PULVINAR_KV_TOKENS + m] as f64;
                    dl[s][m] = c_sm * (dc[s][m] - col_dot);
                }
            }

            // 4. `L[s, m] = SCALE * dot(Q[s], K[m])` -> `dQ` and `dK`
            for s in 0..PULVINAR_SLOTS {
                let qs =
                    &qb[s * PULVINAR_DIM + h_off..s * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
                let dqs = &mut dqb
                    [s * PULVINAR_DIM + h_off..s * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
                for m in 0..PULVINAR_KV_TOKENS {
                    let dl_scaled = SCALE * dl[s][m];
                    let km =
                        &kb[m * PULVINAR_DIM + h_off..m * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
                    let dkm = &mut dkb
                        [m * PULVINAR_DIM + h_off..m * PULVINAR_DIM + h_off + PULVINAR_HEAD_DIM];
                    for d in 0..PULVINAR_HEAD_DIM {
                        dqs[d] += (dl_scaled * (km[d] as f64)) as f32;
                        dkm[d] += (dl_scaled * (qs[d] as f64)) as f32;
                    }
                }
            }
        }
    }
}

// ── Trainable `Pulvinar-Slots` Encoder + Action-Conditioned `C-JEPA` Predictor ──

#[derive(Clone)]
struct TrainablePulvinarRound {
    w_q: LinearBlock,       // [384, 384] -> Muon
    w_k: LinearBlock,       // [384, 384] -> Muon
    w_v: LinearBlock,       // [384, 384] -> Muon
    w_o: LinearBlock,       // [384, 384] -> Muon
    w_gate_up: LinearBlock, // [1536, 384] -> Muon
    w_down: LinearBlock,    // [384, 768] -> Muon
}

impl TrainablePulvinarRound {
    fn new(rng: &mut FoundryRng) -> Self {
        let w_q = LinearBlock::new_kaiming(PULVINAR_DIM, PULVINAR_DIM, false, rng);
        let w_k = LinearBlock::new_kaiming(PULVINAR_DIM, PULVINAR_DIM, false, rng);
        let w_v = LinearBlock::new_kaiming(PULVINAR_DIM, PULVINAR_DIM, false, rng);
        let mut w_o = LinearBlock::new_kaiming(PULVINAR_DIM, PULVINAR_DIM, false, rng);
        for v in &mut w_o.weight {
            *v *= 0.4;
        }
        let mut w_gate_up =
            LinearBlock::new_kaiming(PULVINAR_DIM, PULVINAR_GATE_UP_DIM, false, rng);
        for v in &mut w_gate_up.weight {
            *v *= 0.5;
        }
        let mut w_down = LinearBlock::new_kaiming(PULVINAR_FF_DIM, PULVINAR_DIM, false, rng);
        for v in &mut w_down.weight {
            *v *= 0.35;
        }
        Self {
            w_q,
            w_k,
            w_v,
            w_o,
            w_gate_up,
            w_down,
        }
    }

    fn set_qat(&mut self, qat: bool) {
        let s2_m = if qat {
            LinearQatMode::S2Fixed127Q8
        } else {
            LinearQatMode::None
        };
        let b32_m = if qat {
            LinearQatMode::Block32Q8
        } else {
            LinearQatMode::None
        };
        self.w_q.qat_mode = s2_m;
        self.w_k.qat_mode = s2_m;
        self.w_v.qat_mode = s2_m;
        self.w_o.qat_mode = b32_m;
        self.w_gate_up.qat_mode = s2_m;
        self.w_down.qat_mode = b32_m;
    }
}

#[derive(Clone)]
struct TrainablePulvinarModel {
    w_patch: LinearBlock, // [384, 192] + b_patch [384] -> Muon (weight) + AdamW (bias)
    patch_pos_emb: Vec<f32>, // [16 * 384] -> AdamW
    w_contact: Vec<f32>,  // [768 * 32] -> Muon (`min = 32 >= 16`!)
    b_contact: Vec<f32>,  // [768] -> AdamW
    slot_init: Vec<f32>,  // [8 * 384] -> AdamW (orthogonal prototypes!)
    rounds: [TrainablePulvinarRound; PULVINAR_ROUNDS],
    w_pool: Vec<f32>, // [385] -> AdamW

    // Training-only `C-JEPA` masked-slot action-conditioned predictor (`0` runtime export overhead!)
    mask_slot_token: Vec<f32>, // [384] -> AdamW
    pred_w_in: LinearBlock,    // [384, 384] -> Muon
    pred_w_act: Vec<f32>,      // [384 * 8] -> AdamW (`min = 8 < 16`!)
    pred_b_act: Vec<f32>,      // [384] -> AdamW
    pred_slot_mix: Vec<f32>,   // [8 * 8] -> AdamW (`min = 8 < 16`!)
    pred_w_out: LinearBlock,   // [384, 384] -> Muon
}

impl TrainablePulvinarModel {
    fn new(rng: &mut FoundryRng) -> Self {
        let w_patch = LinearBlock::new_kaiming(PULVINAR_PATCH_DIM, PULVINAR_DIM, true, rng);
        let patch_pos_emb = build_sinusoidal_2d_pos_emb();
        let mut w_contact =
            vec![0.0f32; PULVINAR_CONTACT_TOKENS * PULVINAR_DIM * PULVINAR_CONTACT_DIM];
        rng.fill_normal(&mut w_contact, (1.0 / (PULVINAR_CONTACT_DIM as f32)).sqrt());
        let b_contact = vec![0.0f32; PULVINAR_CONTACT_TOKENS * PULVINAR_DIM];
        let slot_init = build_orthogonal_slot_prototypes(rng.next_u64());
        let rounds = [
            TrainablePulvinarRound::new(rng),
            TrainablePulvinarRound::new(rng),
        ];
        let mut w_pool = vec![0.0f32; PULVINAR_DIM + 1];
        rng.fill_normal(&mut w_pool[..PULVINAR_DIM], 0.05);

        let mut mask_slot_token = vec![0.0f32; PULVINAR_DIM];
        rng.fill_normal(&mut mask_slot_token, 0.35);
        let pred_w_in = LinearBlock::new_kaiming(PULVINAR_DIM, PULVINAR_DIM, false, rng);
        let mut pred_w_act = vec![0.0f32; PULVINAR_DIM * PULVINAR_ACTION_DIM];
        rng.fill_normal(&mut pred_w_act, 0.15);
        let pred_b_act = vec![0.0f32; PULVINAR_DIM];
        let mut pred_slot_mix = vec![0.0f32; PULVINAR_SLOTS * PULVINAR_SLOTS];
        for i in 0..PULVINAR_SLOTS {
            for j in 0..PULVINAR_SLOTS {
                pred_slot_mix[i * PULVINAR_SLOTS + j] = if i == j { 0.5 } else { 0.15 };
            }
        }
        let mut pred_w_out = LinearBlock::new_kaiming(PULVINAR_DIM, PULVINAR_DIM, false, rng);
        for v in &mut pred_w_out.weight {
            *v *= 0.4;
        }

        Self {
            w_patch,
            patch_pos_emb,
            w_contact,
            b_contact,
            slot_init,
            rounds,
            w_pool,
            mask_slot_token,
            pred_w_in,
            pred_w_act,
            pred_b_act,
            pred_slot_mix,
            pred_w_out,
        }
    }

    fn set_qat(&mut self, qat: bool) {
        self.w_patch.qat_mode = if qat {
            LinearQatMode::Block32Q8
        } else {
            LinearQatMode::None
        };
        for r in &mut self.rounds {
            r.set_qat(qat);
        }
    }

    fn ema_update_encoder_from(&mut self, src: &Self, decay: f32) {
        let one_m = 1.0 - decay;
        let blend = |dst: &mut [f32], s: &[f32]| {
            for (d, &sv) in dst.iter_mut().zip(s.iter()) {
                *d = decay * (*d) + one_m * sv;
            }
        };
        blend(&mut self.w_patch.weight, &src.w_patch.weight);
        blend(
            self.w_patch.bias.as_mut().unwrap(),
            src.w_patch.bias.as_ref().unwrap(),
        );
        blend(&mut self.patch_pos_emb, &src.patch_pos_emb);
        blend(&mut self.w_contact, &src.w_contact);
        blend(&mut self.b_contact, &src.b_contact);
        blend(&mut self.slot_init, &src.slot_init);
        for r in 0..PULVINAR_ROUNDS {
            blend(&mut self.rounds[r].w_q.weight, &src.rounds[r].w_q.weight);
            blend(&mut self.rounds[r].w_k.weight, &src.rounds[r].w_k.weight);
            blend(&mut self.rounds[r].w_v.weight, &src.rounds[r].w_v.weight);
            blend(&mut self.rounds[r].w_o.weight, &src.rounds[r].w_o.weight);
            blend(
                &mut self.rounds[r].w_gate_up.weight,
                &src.rounds[r].w_gate_up.weight,
            );
            blend(
                &mut self.rounds[r].w_down.weight,
                &src.rounds[r].w_down.weight,
            );
        }
        blend(&mut self.w_pool, &src.w_pool);
    }

    fn export_tensors(&self) -> Vec<ExportTensor> {
        let mut out = vec![
            ExportTensor::new(
                "w_patch",
                vec![PULVINAR_DIM, PULVINAR_PATCH_DIM],
                self.w_patch.weight.clone(),
            ),
            ExportTensor::new(
                "b_patch",
                vec![PULVINAR_DIM],
                self.w_patch.bias.clone().unwrap(),
            ),
            ExportTensor::new(
                "patch_pos_emb",
                vec![PULVINAR_PATCHES, PULVINAR_DIM],
                self.patch_pos_emb.clone(),
            ),
            ExportTensor::new(
                "w_contact",
                vec![PULVINAR_CONTACT_TOKENS * PULVINAR_DIM, PULVINAR_CONTACT_DIM],
                self.w_contact.clone(),
            ),
            ExportTensor::new(
                "b_contact",
                vec![PULVINAR_CONTACT_TOKENS * PULVINAR_DIM],
                self.b_contact.clone(),
            ),
            ExportTensor::new(
                "slot_init",
                vec![PULVINAR_SLOTS, PULVINAR_DIM],
                self.slot_init.clone(),
            ),
            ExportTensor::new("w_pool", vec![PULVINAR_DIM + 1], self.w_pool.clone()),
        ];
        for (r, round) in self.rounds.iter().enumerate() {
            out.push(ExportTensor::new(
                format!("rounds.{r}.w_q"),
                vec![PULVINAR_DIM, PULVINAR_DIM],
                round.w_q.weight.clone(),
            ));
            out.push(ExportTensor::new(
                format!("rounds.{r}.w_k"),
                vec![PULVINAR_DIM, PULVINAR_DIM],
                round.w_k.weight.clone(),
            ));
            out.push(ExportTensor::new(
                format!("rounds.{r}.w_v"),
                vec![PULVINAR_DIM, PULVINAR_DIM],
                round.w_v.weight.clone(),
            ));
            out.push(ExportTensor::new(
                format!("rounds.{r}.w_o"),
                vec![PULVINAR_DIM, PULVINAR_DIM],
                round.w_o.weight.clone(),
            ));
            out.push(ExportTensor::new(
                format!("rounds.{r}.w_gate_up"),
                vec![PULVINAR_GATE_UP_DIM, PULVINAR_DIM],
                round.w_gate_up.weight.clone(),
            ));
            out.push(ExportTensor::new(
                format!("rounds.{r}.w_down"),
                vec![PULVINAR_DIM, PULVINAR_FF_DIM],
                round.w_down.weight.clone(),
            ));
        }
        out
    }
}

fn build_pulvinar_hybrid_optimizer() -> HybridOptimizer {
    let specs = vec![
        HybridParamSpec::internal_2d("w_patch", PULVINAR_DIM, PULVINAR_PATCH_DIM),
        HybridParamSpec::vector_or_tap("b_patch", PULVINAR_DIM, false),
        HybridParamSpec::readout_or_embed("patch_pos_emb", PULVINAR_PATCHES * PULVINAR_DIM, false),
        HybridParamSpec::internal_2d(
            "w_contact",
            PULVINAR_CONTACT_TOKENS * PULVINAR_DIM,
            PULVINAR_CONTACT_DIM,
        ),
        HybridParamSpec::vector_or_tap("b_contact", PULVINAR_CONTACT_TOKENS * PULVINAR_DIM, false),
        HybridParamSpec::readout_or_embed("slot_init", SLOT_CANVAS_FLOATS, false),
        HybridParamSpec::internal_2d("rounds.0.w_q", PULVINAR_DIM, PULVINAR_DIM),
        HybridParamSpec::internal_2d("rounds.0.w_k", PULVINAR_DIM, PULVINAR_DIM),
        HybridParamSpec::internal_2d("rounds.0.w_v", PULVINAR_DIM, PULVINAR_DIM),
        HybridParamSpec::internal_2d("rounds.0.w_o", PULVINAR_DIM, PULVINAR_DIM),
        HybridParamSpec::internal_2d("rounds.0.w_gate_up", PULVINAR_GATE_UP_DIM, PULVINAR_DIM),
        HybridParamSpec::internal_2d("rounds.0.w_down", PULVINAR_DIM, PULVINAR_FF_DIM),
        HybridParamSpec::internal_2d("rounds.1.w_q", PULVINAR_DIM, PULVINAR_DIM),
        HybridParamSpec::internal_2d("rounds.1.w_k", PULVINAR_DIM, PULVINAR_DIM),
        HybridParamSpec::internal_2d("rounds.1.w_v", PULVINAR_DIM, PULVINAR_DIM),
        HybridParamSpec::internal_2d("rounds.1.w_o", PULVINAR_DIM, PULVINAR_DIM),
        HybridParamSpec::internal_2d("rounds.1.w_gate_up", PULVINAR_GATE_UP_DIM, PULVINAR_DIM),
        HybridParamSpec::internal_2d("rounds.1.w_down", PULVINAR_DIM, PULVINAR_FF_DIM),
        HybridParamSpec::vector_or_tap("w_pool", PULVINAR_DIM + 1, false),
        HybridParamSpec::readout_or_embed("mask_slot_token", PULVINAR_DIM, false),
        HybridParamSpec::internal_2d("pred_w_in", PULVINAR_DIM, PULVINAR_DIM),
        HybridParamSpec::vector_or_tap("pred_w_act", PULVINAR_DIM * PULVINAR_ACTION_DIM, true),
        HybridParamSpec::vector_or_tap("pred_b_act", PULVINAR_DIM, false),
        HybridParamSpec::vector_or_tap("pred_slot_mix", PULVINAR_SLOTS * PULVINAR_SLOTS, false),
        HybridParamSpec::internal_2d("pred_w_out", PULVINAR_DIM, PULVINAR_DIM),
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

#[derive(Default)]
struct RoundGrads {
    w_q: Vec<f32>,
    w_k: Vec<f32>,
    w_v: Vec<f32>,
    w_o: Vec<f32>,
    w_gate_up: Vec<f32>,
    w_down: Vec<f32>,
}

struct PulvinarGrads {
    w_patch: Vec<f32>, // weight + bias
    patch_pos_emb: Vec<f32>,
    w_contact: Vec<f32>,
    b_contact: Vec<f32>,
    slot_init: Vec<f32>,
    rounds: [RoundGrads; PULVINAR_ROUNDS],
    w_pool: Vec<f32>,
    mask_slot_token: Vec<f32>,
    pred_w_in: Vec<f32>,
    pred_w_act: Vec<f32>,
    pred_b_act: Vec<f32>,
    pred_slot_mix: Vec<f32>,
    pred_w_out: Vec<f32>,
}

impl PulvinarGrads {
    fn new(m: &TrainablePulvinarModel) -> Self {
        let mk_r = |r: &TrainablePulvinarRound| RoundGrads {
            w_q: vec![0.0; r.w_q.param_count()],
            w_k: vec![0.0; r.w_k.param_count()],
            w_v: vec![0.0; r.w_v.param_count()],
            w_o: vec![0.0; r.w_o.param_count()],
            w_gate_up: vec![0.0; r.w_gate_up.param_count()],
            w_down: vec![0.0; r.w_down.param_count()],
        };
        Self {
            w_patch: vec![0.0; m.w_patch.param_count()],
            patch_pos_emb: vec![0.0; m.patch_pos_emb.len()],
            w_contact: vec![0.0; m.w_contact.len()],
            b_contact: vec![0.0; m.b_contact.len()],
            slot_init: vec![0.0; m.slot_init.len()],
            rounds: [mk_r(&m.rounds[0]), mk_r(&m.rounds[1])],
            w_pool: vec![0.0; m.w_pool.len()],
            mask_slot_token: vec![0.0; m.mask_slot_token.len()],
            pred_w_in: vec![0.0; m.pred_w_in.param_count()],
            pred_w_act: vec![0.0; m.pred_w_act.len()],
            pred_b_act: vec![0.0; m.pred_b_act.len()],
            pred_slot_mix: vec![0.0; m.pred_slot_mix.len()],
            pred_w_out: vec![0.0; m.pred_w_out.param_count()],
        }
    }

    fn zero(&mut self) {
        self.w_patch.fill(0.0);
        self.patch_pos_emb.fill(0.0);
        self.w_contact.fill(0.0);
        self.b_contact.fill(0.0);
        self.slot_init.fill(0.0);
        for r in &mut self.rounds {
            r.w_q.fill(0.0);
            r.w_k.fill(0.0);
            r.w_v.fill(0.0);
            r.w_o.fill(0.0);
            r.w_gate_up.fill(0.0);
            r.w_down.fill(0.0);
        }
        self.w_pool.fill(0.0);
        self.mask_slot_token.fill(0.0);
        self.pred_w_in.fill(0.0);
        self.pred_w_act.fill(0.0);
        self.pred_b_act.fill(0.0);
        self.pred_slot_mix.fill(0.0);
        self.pred_w_out.fill(0.0);
    }
}

struct RoundTape {
    q_cache: LinearCache,
    k_cache: LinearCache,
    v_cache: LinearCache,
    attn_cache: SlotCompetitiveCrossAttnCache,
    o_cache: LinearCache,
    mid_s2_cache: S2TripletNormCache,
    gu_cache: LinearCache,
    sw_cache: SwiGluCache,
    dn_cache: LinearCache,
    out_s2_cache: S2TripletNormCache,
}

impl RoundTape {
    fn new(
        max_b: usize,
        r: &TrainablePulvinarRound,
        s2: &S2TripletNormBlock,
        sw: &SwiGluBlock,
    ) -> Self {
        let s_rows = max_b * PULVINAR_SLOTS;
        let kv_rows = max_b * PULVINAR_KV_TOKENS;
        Self {
            q_cache: r.w_q.new_cache(s_rows),
            k_cache: r.w_k.new_cache(kv_rows),
            v_cache: r.w_v.new_cache(kv_rows),
            attn_cache: SlotCompetitiveCrossAttnCache::default(),
            o_cache: r.w_o.new_cache(s_rows),
            mid_s2_cache: s2.new_cache(s_rows),
            gu_cache: r.w_gate_up.new_cache(s_rows),
            sw_cache: sw.new_cache(s_rows),
            dn_cache: r.w_down.new_cache(s_rows),
            out_s2_cache: s2.new_cache(s_rows),
        }
    }
}

struct EncoderTape {
    contact_normed: Vec<f32>, // [B * 32]
    patch_cache: LinearCache,
    kv_lift_s2_cache: S2TripletNormCache,
    slot_init_s2_cache: S2TripletNormCache,
    has_prev: Vec<bool>,
    slot_blend_s2_cache: S2TripletNormCache,
    rounds: [RoundTape; PULVINAR_ROUNDS],
    pool_weights: Vec<f32>, // [B * 8]
    scene_raw: Vec<f32>,    // [B * 384]
    scene_norms: Vec<f32>,  // [B]
}

impl EncoderTape {
    fn new(
        max_b: usize,
        m: &TrainablePulvinarModel,
        s2_lift: &S2TripletNormBlock,
        s2: &S2TripletNormBlock,
        sw: &SwiGluBlock,
    ) -> Self {
        Self {
            contact_normed: vec![0.0; max_b * PULVINAR_CONTACT_DIM],
            patch_cache: m.w_patch.new_cache(max_b * PULVINAR_PATCHES),
            kv_lift_s2_cache: s2_lift.new_cache(max_b * PULVINAR_KV_TOKENS),
            slot_init_s2_cache: s2.new_cache(PULVINAR_SLOTS),
            has_prev: vec![false; max_b],
            slot_blend_s2_cache: s2.new_cache(max_b * PULVINAR_SLOTS),
            rounds: [
                RoundTape::new(max_b, &m.rounds[0], s2, sw),
                RoundTape::new(max_b, &m.rounds[1], s2, sw),
            ],
            pool_weights: vec![0.0; max_b * PULVINAR_SLOTS],
            scene_raw: vec![0.0; max_b * PULVINAR_DIM],
            scene_norms: vec![1.0; max_b],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_pulvinar_encoder(
    backend: &FoundryBackend,
    model: &TrainablePulvinarModel,
    s2_lift_blk: &S2TripletNormBlock,
    s2_blk: &S2TripletNormBlock,
    sw_blk: &SwiGluBlock,
    vis_batch: &[[u8; PULVINAR_VISOR_BYTES]],
    contact_batch: &[[f32; PULVINAR_CONTACT_DIM]],
    prev_slots_opt: &[Option<[f32; SLOT_CANVAS_FLOATS]>],
    temporal_alpha: f32,
    tape: &mut EncoderTape,
    out_slots: &mut [f32],
    out_scene: &mut [f32],
) {
    let b = vis_batch.len();
    let p_rows = b * PULVINAR_PATCHES;
    let kv_rows = b * PULVINAR_KV_TOKENS;
    let s_rows = b * PULVINAR_SLOTS;

    // 1. Extract visual patches & project `[B * 16, 192] -> [B * 16, 384]`
    let mut patches_all = vec![0.0f32; p_rows * PULVINAR_PATCH_DIM];
    for (bi, vis) in vis_batch.iter().enumerate() {
        let dst: &mut [f32; PULVINAR_PATCHES * PULVINAR_PATCH_DIM] =
            (&mut patches_all[bi * PULVINAR_PATCHES * PULVINAR_PATCH_DIM
                ..(bi + 1) * PULVINAR_PATCHES * PULVINAR_PATCH_DIM])
                .try_into()
                .unwrap();
        extract_visor_patches_8x8(vis, dst);
    }
    let mut patch_proj = vec![0.0f32; p_rows * PULVINAR_DIM];
    model.w_patch.forward(
        backend,
        &TensorView::new(&patches_all, p_rows, PULVINAR_PATCH_DIM),
        &mut TensorMut::new(&mut patch_proj, p_rows, PULVINAR_DIM),
        &mut tape.patch_cache,
    );

    // 2. Assemble `[B, 18, 384]` raw sensory canvas (`16` visual + `2` contact tokens) -> `(S^2)^128`
    tape.contact_normed.resize(b * PULVINAR_CONTACT_DIM, 0.0);
    let mut kv_raw = vec![0.0f32; kv_rows * PULVINAR_DIM];
    for (bi, raw_c) in contact_batch.iter().enumerate() {
        let mut c32 = [0.0f32; PULVINAR_CONTACT_DIM];
        normalize_contact_cues_32(raw_c, &mut c32);
        tape.contact_normed[bi * PULVINAR_CONTACT_DIM..(bi + 1) * PULVINAR_CONTACT_DIM]
            .copy_from_slice(&c32);

        let dst_vis = &mut kv_raw
            [bi * KV_CANVAS_FLOATS..bi * KV_CANVAS_FLOATS + PULVINAR_PATCHES * PULVINAR_DIM];
        let src_vis = &patch_proj
            [bi * PULVINAR_PATCHES * PULVINAR_DIM..(bi + 1) * PULVINAR_PATCHES * PULVINAR_DIM];
        for i in 0..(PULVINAR_PATCHES * PULVINAR_DIM) {
            dst_vis[i] = src_vis[i] + model.patch_pos_emb[i];
        }

        let dst_con = &mut kv_raw
            [bi * KV_CANVAS_FLOATS + PULVINAR_PATCHES * PULVINAR_DIM..(bi + 1) * KV_CANVAS_FLOATS];
        for (r, d_val) in dst_con
            .iter_mut()
            .enumerate()
            .take(PULVINAR_CONTACT_TOKENS * PULVINAR_DIM)
        {
            let w_row = &model.w_contact[r * PULVINAR_CONTACT_DIM..(r + 1) * PULVINAR_CONTACT_DIM];
            let mut acc = model.b_contact[r];
            for c in 0..PULVINAR_CONTACT_DIM {
                acc += w_row[c] * c32[c];
            }
            *d_val = acc;
        }
    }
    let mut kv_s2 = vec![0.0f32; kv_rows * PULVINAR_DIM];
    s2_lift_blk.forward(
        backend,
        &TensorView::new(&kv_raw, kv_rows, PULVINAR_DIM),
        &mut TensorMut::new(&mut kv_s2, kv_rows, PULVINAR_DIM),
        &mut tape.kv_lift_s2_cache,
    );

    // 3. Slot prototype normalization + temporal persistence blend
    let mut slot_init_s2 = vec![0.0f32; SLOT_CANVAS_FLOATS];
    s2_blk.forward(
        backend,
        &TensorView::new(&model.slot_init, PULVINAR_SLOTS, PULVINAR_DIM),
        &mut TensorMut::new(&mut slot_init_s2, PULVINAR_SLOTS, PULVINAR_DIM),
        &mut tape.slot_init_s2_cache,
    );
    tape.has_prev.resize(b, false);
    let mut blend_raw = vec![0.0f32; s_rows * PULVINAR_DIM];
    for (bi, p_opt) in prev_slots_opt.iter().enumerate() {
        let dst = &mut blend_raw[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS];
        if let Some(prev) = p_opt {
            tape.has_prev[bi] = true;
            let one_m = 1.0 - temporal_alpha;
            for i in 0..SLOT_CANVAS_FLOATS {
                dst[i] = temporal_alpha * prev[i] + one_m * slot_init_s2[i];
            }
        } else {
            tape.has_prev[bi] = false;
            dst.copy_from_slice(&slot_init_s2);
        }
    }
    let mut slots = vec![0.0f32; s_rows * PULVINAR_DIM];
    s2_blk.forward(
        backend,
        &TensorView::new(&blend_raw, s_rows, PULVINAR_DIM),
        &mut TensorMut::new(&mut slots, s_rows, PULVINAR_DIM),
        &mut tape.slot_blend_s2_cache,
    );

    // 4. Two rounds of Slot-Competitive Cross-Binding + Channel SwiGLU onto `(S^2)^128`
    let mut q = vec![0.0f32; s_rows * PULVINAR_DIM];
    let mut k = vec![0.0f32; kv_rows * PULVINAR_DIM];
    let mut v = vec![0.0f32; kv_rows * PULVINAR_DIM];
    let mut ctx = vec![0.0f32; s_rows * PULVINAR_DIM];
    let mut attn_out = vec![0.0f32; s_rows * PULVINAR_DIM];
    let mut mid_raw = vec![0.0f32; s_rows * PULVINAR_DIM];
    let mut slots_mid = vec![0.0f32; s_rows * PULVINAR_DIM];
    let mut gu = vec![0.0f32; s_rows * PULVINAR_GATE_UP_DIM];
    let mut ff_mid = vec![0.0f32; s_rows * PULVINAR_FF_DIM];
    let mut ff_out = vec![0.0f32; s_rows * PULVINAR_DIM];
    let mut out_raw = vec![0.0f32; s_rows * PULVINAR_DIM];

    for (r, round) in model.rounds.iter().enumerate() {
        let rt = &mut tape.rounds[r];
        round.w_q.forward(
            backend,
            &TensorView::new(&slots, s_rows, PULVINAR_DIM),
            &mut TensorMut::new(&mut q, s_rows, PULVINAR_DIM),
            &mut rt.q_cache,
        );
        round.w_k.forward(
            backend,
            &TensorView::new(&kv_s2, kv_rows, PULVINAR_DIM),
            &mut TensorMut::new(&mut k, kv_rows, PULVINAR_DIM),
            &mut rt.k_cache,
        );
        round.w_v.forward(
            backend,
            &TensorView::new(&kv_s2, kv_rows, PULVINAR_DIM),
            &mut TensorMut::new(&mut v, kv_rows, PULVINAR_DIM),
            &mut rt.v_cache,
        );
        slot_competitive_cross_attn_forward(b, &q, &k, &v, &mut rt.attn_cache, &mut ctx);
        round.w_o.forward(
            backend,
            &TensorView::new(&ctx, s_rows, PULVINAR_DIM),
            &mut TensorMut::new(&mut attn_out, s_rows, PULVINAR_DIM),
            &mut rt.o_cache,
        );
        for i in 0..mid_raw.len() {
            mid_raw[i] = slots[i] + attn_out[i];
        }
        s2_blk.forward(
            backend,
            &TensorView::new(&mid_raw, s_rows, PULVINAR_DIM),
            &mut TensorMut::new(&mut slots_mid, s_rows, PULVINAR_DIM),
            &mut rt.mid_s2_cache,
        );
        round.w_gate_up.forward(
            backend,
            &TensorView::new(&slots_mid, s_rows, PULVINAR_DIM),
            &mut TensorMut::new(&mut gu, s_rows, PULVINAR_GATE_UP_DIM),
            &mut rt.gu_cache,
        );
        sw_blk.forward(
            backend,
            &TensorView::new(&gu, s_rows, PULVINAR_GATE_UP_DIM),
            &mut TensorMut::new(&mut ff_mid, s_rows, PULVINAR_FF_DIM),
            &mut rt.sw_cache,
        );
        round.w_down.forward(
            backend,
            &TensorView::new(&ff_mid, s_rows, PULVINAR_FF_DIM),
            &mut TensorMut::new(&mut ff_out, s_rows, PULVINAR_DIM),
            &mut rt.dn_cache,
        );
        for i in 0..out_raw.len() {
            out_raw[i] = slots_mid[i] + ff_out[i];
        }
        s2_blk.forward(
            backend,
            &TensorView::new(&out_raw, s_rows, PULVINAR_DIM),
            &mut TensorMut::new(&mut slots, s_rows, PULVINAR_DIM),
            &mut rt.out_s2_cache,
        );
    }
    out_slots.copy_from_slice(&slots);

    // 5. Attention-pool `8` slots into `out_scene: [B, 384]`
    tape.pool_weights.resize(b * PULVINAR_SLOTS, 0.0);
    tape.scene_raw.resize(b * PULVINAR_DIM, 0.0);
    tape.scene_norms.resize(b, 1.0);
    for bi in 0..b {
        let sb = &out_slots[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS];
        let mut sc = [0.0f32; PULVINAR_SLOTS];
        let mut mx = f32::NEG_INFINITY;
        for (s, sc_out) in sc.iter_mut().enumerate() {
            let sl = &sb[s * PULVINAR_DIM..(s + 1) * PULVINAR_DIM];
            let mut acc = model.w_pool[PULVINAR_DIM];
            for d in 0..PULVINAR_DIM {
                acc += model.w_pool[d] * sl[d];
            }
            *sc_out = acc;
            if acc > mx {
                mx = acc;
            }
        }
        let mut sum_e = 0.0f32;
        for v in &mut sc {
            *v = (*v - mx).exp();
            sum_e += *v;
        }
        let inv_e = 1.0 / sum_e.max(1e-12);
        let pw = &mut tape.pool_weights[bi * PULVINAR_SLOTS..(bi + 1) * PULVINAR_SLOTS];
        let raw_dst = &mut tape.scene_raw[bi * PULVINAR_DIM..(bi + 1) * PULVINAR_DIM];
        raw_dst.fill(0.0);
        for (s, &ev) in sc.iter().enumerate() {
            let w = ev * inv_e;
            pw[s] = w;
            let sl = &sb[s * PULVINAR_DIM..(s + 1) * PULVINAR_DIM];
            for d in 0..PULVINAR_DIM {
                raw_dst[d] += w * sl[d];
            }
        }
        let norm = raw_dst.iter().map(|&x| x * x).sum::<f32>().sqrt() + 1e-6;
        tape.scene_norms[bi] = norm;
        let out_dst = &mut out_scene[bi * PULVINAR_DIM..(bi + 1) * PULVINAR_DIM];
        for d in 0..PULVINAR_DIM {
            out_dst[d] = raw_dst[d] / norm;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn backward_pulvinar_encoder(
    backend: &FoundryBackend,
    model: &TrainablePulvinarModel,
    s2_lift_blk: &S2TripletNormBlock,
    s2_blk: &S2TripletNormBlock,
    sw_blk: &SwiGluBlock,
    b: usize,
    temporal_alpha: f32,
    out_slots: &[f32],
    out_scene: &[f32],
    d_out_slots: &[f32],
    d_out_scene: &[f32],
    tape: &EncoderTape,
    grads: &mut PulvinarGrads,
) {
    let p_rows = b * PULVINAR_PATCHES;
    let kv_rows = b * PULVINAR_KV_TOKENS;
    let s_rows = b * PULVINAR_SLOTS;

    let mut d_slots = d_out_slots.to_vec();

    // 1. Backprop `scene_384` pooling into `d_slots` and `grads.w_pool`
    for bi in 0..b {
        let sb = &out_slots[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS];
        let pw = &tape.pool_weights[bi * PULVINAR_SLOTS..(bi + 1) * PULVINAR_SLOTS];
        let sc_unit = &out_scene[bi * PULVINAR_DIM..(bi + 1) * PULVINAR_DIM];
        let d_sc = &d_out_scene[bi * PULVINAR_DIM..(bi + 1) * PULVINAR_DIM];
        let inv_norm = 1.0 / tape.scene_norms[bi];

        let mut dot_u = 0.0f32;
        for d in 0..PULVINAR_DIM {
            dot_u += d_sc[d] * sc_unit[d];
        }
        let mut d_raw = [0.0f32; PULVINAR_DIM];
        for d in 0..PULVINAR_DIM {
            d_raw[d] = (d_sc[d] - dot_u * sc_unit[d]) * inv_norm;
        }

        let mut dw = [0.0f32; PULVINAR_SLOTS];
        let d_sb = &mut d_slots[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS];
        for s in 0..PULVINAR_SLOTS {
            let sl = &sb[s * PULVINAR_DIM..(s + 1) * PULVINAR_DIM];
            let mut dot_rs = 0.0f32;
            for d in 0..PULVINAR_DIM {
                d_sb[s * PULVINAR_DIM + d] += pw[s] * d_raw[d];
                dot_rs += d_raw[d] * sl[d];
            }
            dw[s] = dot_rs;
        }
        let mut w_dot = 0.0f32;
        for s in 0..PULVINAR_SLOTS {
            w_dot += dw[s] * pw[s];
        }
        for s in 0..PULVINAR_SLOTS {
            let dscore = pw[s] * (dw[s] - w_dot);
            grads.w_pool[PULVINAR_DIM] += dscore;
            let sl = &sb[s * PULVINAR_DIM..(s + 1) * PULVINAR_DIM];
            for d in 0..PULVINAR_DIM {
                grads.w_pool[d] += dscore * sl[d];
                d_sb[s * PULVINAR_DIM + d] += dscore * model.w_pool[d];
            }
        }
    }

    // 2. Backprop 2 rounds in reverse order
    let mut d_kv_s2 = vec![0.0f32; kv_rows * PULVINAR_DIM];
    let mut d_out_raw = vec![0.0f32; s_rows * PULVINAR_DIM];
    let mut d_ff_mid = vec![0.0f32; s_rows * PULVINAR_FF_DIM];
    let mut d_gu = vec![0.0f32; s_rows * PULVINAR_GATE_UP_DIM];
    let mut d_mid_from_ff = vec![0.0f32; s_rows * PULVINAR_DIM];
    let mut d_mid_raw = vec![0.0f32; s_rows * PULVINAR_DIM];
    let mut d_ctx = vec![0.0f32; s_rows * PULVINAR_DIM];
    let mut dq = vec![0.0f32; s_rows * PULVINAR_DIM];
    let mut dk = vec![0.0f32; kv_rows * PULVINAR_DIM];
    let mut dv = vec![0.0f32; kv_rows * PULVINAR_DIM];
    let mut d_slots_from_q = vec![0.0f32; s_rows * PULVINAR_DIM];
    let mut d_kv_from_k = vec![0.0f32; kv_rows * PULVINAR_DIM];
    let mut d_kv_from_v = vec![0.0f32; kv_rows * PULVINAR_DIM];

    for r in (0..PULVINAR_ROUNDS).rev() {
        let round = &model.rounds[r];
        let rt = &tape.rounds[r];
        let rg = &mut grads.rounds[r];

        s2_blk.backward(
            backend,
            &TensorView::new(&d_slots, s_rows, PULVINAR_DIM),
            &rt.out_s2_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut d_out_raw, s_rows, PULVINAR_DIM),
        );
        round.w_down.backward(
            backend,
            &TensorView::new(&d_out_raw, s_rows, PULVINAR_DIM),
            &rt.dn_cache,
            &mut ParamGradSlice::new(&mut rg.w_down),
            &mut TensorMut::new(&mut d_ff_mid, s_rows, PULVINAR_FF_DIM),
        );
        sw_blk.backward(
            backend,
            &TensorView::new(&d_ff_mid, s_rows, PULVINAR_FF_DIM),
            &rt.sw_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut d_gu, s_rows, PULVINAR_GATE_UP_DIM),
        );
        round.w_gate_up.backward(
            backend,
            &TensorView::new(&d_gu, s_rows, PULVINAR_GATE_UP_DIM),
            &rt.gu_cache,
            &mut ParamGradSlice::new(&mut rg.w_gate_up),
            &mut TensorMut::new(&mut d_mid_from_ff, s_rows, PULVINAR_DIM),
        );
        for i in 0..d_out_raw.len() {
            d_out_raw[i] += d_mid_from_ff[i];
        }
        s2_blk.backward(
            backend,
            &TensorView::new(&d_out_raw, s_rows, PULVINAR_DIM),
            &rt.mid_s2_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut d_mid_raw, s_rows, PULVINAR_DIM),
        );

        round.w_o.backward(
            backend,
            &TensorView::new(&d_mid_raw, s_rows, PULVINAR_DIM),
            &rt.o_cache,
            &mut ParamGradSlice::new(&mut rg.w_o),
            &mut TensorMut::new(&mut d_ctx, s_rows, PULVINAR_DIM),
        );
        slot_competitive_cross_attn_backward(&d_ctx, &rt.attn_cache, &mut dq, &mut dk, &mut dv);

        round.w_q.backward(
            backend,
            &TensorView::new(&dq, s_rows, PULVINAR_DIM),
            &rt.q_cache,
            &mut ParamGradSlice::new(&mut rg.w_q),
            &mut TensorMut::new(&mut d_slots_from_q, s_rows, PULVINAR_DIM),
        );
        round.w_k.backward(
            backend,
            &TensorView::new(&dk, kv_rows, PULVINAR_DIM),
            &rt.k_cache,
            &mut ParamGradSlice::new(&mut rg.w_k),
            &mut TensorMut::new(&mut d_kv_from_k, kv_rows, PULVINAR_DIM),
        );
        round.w_v.backward(
            backend,
            &TensorView::new(&dv, kv_rows, PULVINAR_DIM),
            &rt.v_cache,
            &mut ParamGradSlice::new(&mut rg.w_v),
            &mut TensorMut::new(&mut d_kv_from_v, kv_rows, PULVINAR_DIM),
        );
        for i in 0..d_kv_s2.len() {
            d_kv_s2[i] += d_kv_from_k[i] + d_kv_from_v[i];
        }
        for i in 0..d_slots.len() {
            d_slots[i] = d_mid_raw[i] + d_slots_from_q[i];
        }
    }

    // 3. Backprop slot blend & `slot_init`
    let mut d_blend_raw = vec![0.0f32; s_rows * PULVINAR_DIM];
    s2_blk.backward(
        backend,
        &TensorView::new(&d_slots, s_rows, PULVINAR_DIM),
        &tape.slot_blend_s2_cache,
        &mut ParamGradSlice::empty(),
        &mut TensorMut::new(&mut d_blend_raw, s_rows, PULVINAR_DIM),
    );
    let mut d_slot_init_s2 = vec![0.0f32; SLOT_CANVAS_FLOATS];
    for bi in 0..b {
        let scale = if tape.has_prev[bi] {
            1.0 - temporal_alpha
        } else {
            1.0
        };
        let src = &d_blend_raw[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS];
        for i in 0..SLOT_CANVAS_FLOATS {
            d_slot_init_s2[i] += scale * src[i];
        }
    }
    let mut d_slot_init = vec![0.0f32; SLOT_CANVAS_FLOATS];
    s2_blk.backward(
        backend,
        &TensorView::new(&d_slot_init_s2, PULVINAR_SLOTS, PULVINAR_DIM),
        &tape.slot_init_s2_cache,
        &mut ParamGradSlice::empty(),
        &mut TensorMut::new(&mut d_slot_init, PULVINAR_SLOTS, PULVINAR_DIM),
    );
    for i in 0..SLOT_CANVAS_FLOATS {
        grads.slot_init[i] += d_slot_init[i];
    }

    // 4. Backprop `kv_s2 -> w_patch + b_patch + patch_pos_emb + w_contact + b_contact`
    let mut d_kv_raw = vec![0.0f32; kv_rows * PULVINAR_DIM];
    s2_lift_blk.backward(
        backend,
        &TensorView::new(&d_kv_s2, kv_rows, PULVINAR_DIM),
        &tape.kv_lift_s2_cache,
        &mut ParamGradSlice::empty(),
        &mut TensorMut::new(&mut d_kv_raw, kv_rows, PULVINAR_DIM),
    );

    let mut d_patch_proj = vec![0.0f32; p_rows * PULVINAR_DIM];
    for bi in 0..b {
        let src_vis = &d_kv_raw
            [bi * KV_CANVAS_FLOATS..bi * KV_CANVAS_FLOATS + PULVINAR_PATCHES * PULVINAR_DIM];
        let dst_vis = &mut d_patch_proj
            [bi * PULVINAR_PATCHES * PULVINAR_DIM..(bi + 1) * PULVINAR_PATCHES * PULVINAR_DIM];
        dst_vis.copy_from_slice(src_vis);
        for i in 0..(PULVINAR_PATCHES * PULVINAR_DIM) {
            grads.patch_pos_emb[i] += src_vis[i];
        }

        let src_con = &d_kv_raw
            [bi * KV_CANVAS_FLOATS + PULVINAR_PATCHES * PULVINAR_DIM..(bi + 1) * KV_CANVAS_FLOATS];
        let c32 = &tape.contact_normed[bi * PULVINAR_CONTACT_DIM..(bi + 1) * PULVINAR_CONTACT_DIM];
        for (r, &g_r) in src_con
            .iter()
            .enumerate()
            .take(PULVINAR_CONTACT_TOKENS * PULVINAR_DIM)
        {
            grads.b_contact[r] += g_r;
            let gw_row =
                &mut grads.w_contact[r * PULVINAR_CONTACT_DIM..(r + 1) * PULVINAR_CONTACT_DIM];
            for c in 0..PULVINAR_CONTACT_DIM {
                gw_row[c] += g_r * c32[c];
            }
        }
    }
    let mut d_patches_unused = vec![0.0f32; p_rows * PULVINAR_PATCH_DIM];
    model.w_patch.backward(
        backend,
        &TensorView::new(&d_patch_proj, p_rows, PULVINAR_DIM),
        &tape.patch_cache,
        &mut ParamGradSlice::new(&mut grads.w_patch),
        &mut TensorMut::new(&mut d_patches_unused, p_rows, PULVINAR_PATCH_DIM),
    );
}

#[inline]
fn silu_f32(x: f32) -> (f32, f32) {
    let xf = x as f64;
    let sig = 1.0 / (1.0 + (-xf).exp());
    ((xf * sig) as f32, (sig * (1.0 + xf * (1.0 - sig))) as f32)
}

/// Evaluate masked-slot `C-JEPA` prediction cosine & intra-frame slot decorrelation on `eval_rows`.
fn evaluate_pulvinar_model(
    backend: &FoundryBackend,
    model: &mut TrainablePulvinarModel,
    ema_teacher: &mut TrainablePulvinarModel,
    eval_rows: &[PulvinarTransitionRow],
    qat: bool,
) -> (f32, f32) {
    if eval_rows.is_empty() {
        return (0.0, 0.0);
    }
    model.set_qat(qat);
    ema_teacher.set_qat(false);

    let b = eval_rows.len();
    let s2_lift = S2TripletNormBlock::new(PULVINAR_SPINS, PULVINAR_LIFT_EPS_SQ);
    let s2 = S2TripletNormBlock::new(PULVINAR_SPINS, 1e-8);
    let sw = SwiGluBlock::new(PULVINAR_FF_DIM);
    let mut tape = EncoderTape::new(b, model, &s2_lift, &s2, &sw);

    let vis_t: Vec<[u8; PULVINAR_VISOR_BYTES]> = eval_rows.iter().map(|r| r.visor_t).collect();
    let con_t: Vec<[f32; PULVINAR_CONTACT_DIM]> = eval_rows.iter().map(|r| r.contact_t).collect();
    let no_prev: Vec<Option<[f32; SLOT_CANVAS_FLOATS]>> = vec![None; b];

    let mut slots_t = vec![0.0f32; b * SLOT_CANVAS_FLOATS];
    let mut scene_t = vec![0.0f32; b * PULVINAR_DIM];
    forward_pulvinar_encoder(
        backend,
        model,
        &s2_lift,
        &s2,
        &sw,
        &vis_t,
        &con_t,
        &no_prev,
        0.50,
        &mut tape,
        &mut slots_t,
        &mut scene_t,
    );

    let mut ortho_acc = 0.0f64;
    let mut prev_for_next = Vec::with_capacity(b);
    for bi in 0..b {
        let sl = &slots_t[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS];
        ortho_acc += cerebro_infer::compute_intra_frame_slot_ortho_cos_sq(sl) as f64;
        let arr: [f32; SLOT_CANVAS_FLOATS] = sl.try_into().unwrap();
        prev_for_next.push(Some(arr));
    }

    let vis_n: Vec<[u8; PULVINAR_VISOR_BYTES]> = eval_rows.iter().map(|r| r.visor_next).collect();
    let con_n: Vec<[f32; PULVINAR_CONTACT_DIM]> =
        eval_rows.iter().map(|r| r.contact_next).collect();
    let mut slots_next_tgt = vec![0.0f32; b * SLOT_CANVAS_FLOATS];
    let mut scene_next = vec![0.0f32; b * PULVINAR_DIM];
    forward_pulvinar_encoder(
        backend,
        ema_teacher,
        &s2_lift,
        &s2,
        &sw,
        &vis_n,
        &con_n,
        &prev_for_next,
        0.50,
        &mut tape,
        &mut slots_next_tgt,
        &mut scene_next,
    );

    // Mask 2 deterministic slots per eval row (`(bi) % 8` and `(bi + 3) % 8`) and run C-JEPA predictor
    let mut mask_s2 = [0.0f32; PULVINAR_DIM];
    let mut mask_c = s2.new_cache(1);
    s2.forward(
        backend,
        &TensorView::new(&model.mask_slot_token, 1, PULVINAR_DIM),
        &mut TensorMut::new(&mut mask_s2, 1, PULVINAR_DIM),
        &mut mask_c,
    );

    let s_rows = b * PULVINAR_SLOTS;
    let mut s_masked = slots_t.clone();
    let mut is_masked = vec![[false; PULVINAR_SLOTS]; b];
    for (bi, mask_flags) in is_masked.iter_mut().enumerate() {
        let m0 = bi % PULVINAR_SLOTS;
        let m1 = (bi + 3) % PULVINAR_SLOTS;
        mask_flags[m0] = true;
        mask_flags[m1] = true;
        for m in [m0, m1] {
            s_masked[bi * SLOT_CANVAS_FLOATS + m * PULVINAR_DIM
                ..bi * SLOT_CANVAS_FLOATS + (m + 1) * PULVINAR_DIM]
                .copy_from_slice(&mask_s2);
        }
    }

    let mut c_in = model.pred_w_in.new_cache(s_rows);
    let mut h0 = vec![0.0f32; s_rows * PULVINAR_DIM];
    model.pred_w_in.forward(
        backend,
        &TensorView::new(&s_masked, s_rows, PULVINAR_DIM),
        &mut TensorMut::new(&mut h0, s_rows, PULVINAR_DIM),
        &mut c_in,
    );
    for (bi, row) in eval_rows.iter().enumerate() {
        let mut act_emb = model.pred_b_act.clone();
        for d in 0..PULVINAR_DIM {
            for a in 0..PULVINAR_ACTION_DIM {
                act_emb[d] += model.pred_w_act[d * PULVINAR_ACTION_DIM + a] * row.action_t[a];
            }
        }
        for s in 0..PULVINAR_SLOTS {
            let dst = &mut h0[(bi * PULVINAR_SLOTS + s) * PULVINAR_DIM
                ..(bi * PULVINAR_SLOTS + s + 1) * PULVINAR_DIM];
            for d in 0..PULVINAR_DIM {
                dst[d] += act_emb[d];
            }
        }
    }
    let mut h_act = vec![0.0f32; s_rows * PULVINAR_DIM];
    for i in 0..h0.len() {
        h_act[i] = silu_f32(h0[i]).0;
    }
    let mut h1 = h0.clone();
    for bi in 0..b {
        backend.gemm_nn(
            &model.pred_slot_mix,
            &h_act[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS],
            PULVINAR_SLOTS,
            PULVINAR_SLOTS,
            PULVINAR_DIM,
            1.0,
            &mut h1[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS],
        );
    }
    let mut c_s2_mid = s2.new_cache(s_rows);
    let mut h2 = vec![0.0f32; s_rows * PULVINAR_DIM];
    s2.forward(
        backend,
        &TensorView::new(&h1, s_rows, PULVINAR_DIM),
        &mut TensorMut::new(&mut h2, s_rows, PULVINAR_DIM),
        &mut c_s2_mid,
    );
    let mut c_out = model.pred_w_out.new_cache(s_rows);
    let mut pred_raw = vec![0.0f32; s_rows * PULVINAR_DIM];
    model.pred_w_out.forward(
        backend,
        &TensorView::new(&h2, s_rows, PULVINAR_DIM),
        &mut TensorMut::new(&mut pred_raw, s_rows, PULVINAR_DIM),
        &mut c_out,
    );
    for i in 0..pred_raw.len() {
        pred_raw[i] += s_masked[i];
    }
    let mut c_s2_out = s2.new_cache(s_rows);
    let mut s_pred = vec![0.0f32; s_rows * PULVINAR_DIM];
    s2.forward(
        backend,
        &TensorView::new(&pred_raw, s_rows, PULVINAR_DIM),
        &mut TensorMut::new(&mut s_pred, s_rows, PULVINAR_DIM),
        &mut c_s2_out,
    );

    let mut cos_sum = 0.0f64;
    let mut cos_cnt = 0usize;
    for (bi, mask_flags) in is_masked.iter().enumerate() {
        for (s, &m_flag) in mask_flags.iter().enumerate() {
            if m_flag {
                let p = &s_pred[(bi * PULVINAR_SLOTS + s) * PULVINAR_DIM
                    ..(bi * PULVINAR_SLOTS + s + 1) * PULVINAR_DIM];
                let t = &slots_next_tgt[(bi * PULVINAR_SLOTS + s) * PULVINAR_DIM
                    ..(bi * PULVINAR_SLOTS + s + 1) * PULVINAR_DIM];
                let dot: f64 = p
                    .iter()
                    .zip(t.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                cos_sum += dot / 128.0;
                cos_cnt += 1;
            }
        }
    }

    (
        (cos_sum / (cos_cnt.max(1) as f64)) as f32,
        (ortho_acc / (b as f64)) as f32,
    )
}

/// Run the full pure-Rust `Pulvinar-Slots` `C-JEPA` + `SIGReg` + `MSG-049` §3 Slot-Ortho trainer.
pub fn run_train_pulvinar(cfg: &PulvinarTrainConfig) -> Result<PulvinarTrainReport, String> {
    let t0 = Instant::now();
    let backend = FoundryBackend::auto_detect();
    let (train_rows, eval_rows) = load_pulvinar_datasets(cfg)?;
    let b = cfg.batch_size.max(2).min(train_rows.len());
    let total_steps = cfg.steps.max(1);
    let qat_start = (total_steps * 60) / 100;

    println!(
        "[cerebro-foundry train-pulvinar] device={:?} simd={:?} | train={} eval={} steps={} B={b}",
        backend.device(),
        backend.simd(),
        train_rows.len(),
        eval_rows.len(),
        total_steps
    );

    let mut rng = FoundryRng::new(cfg.seed);
    let mut model = TrainablePulvinarModel::new(&mut rng);
    let mut ema_teacher = model.clone();
    let mut grads = PulvinarGrads::new(&model);
    let mut opt = build_pulvinar_hybrid_optimizer();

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

    let (initial_masked_slot_cos, initial_intra_frame_cos_sq) =
        evaluate_pulvinar_model(&backend, &mut model, &mut ema_teacher, &eval_rows, false);

    let s2_lift = S2TripletNormBlock::new(PULVINAR_SPINS, PULVINAR_LIFT_EPS_SQ);
    let s2 = S2TripletNormBlock::new(PULVINAR_SPINS, 1e-8);
    let sw = SwiGluBlock::new(PULVINAR_FF_DIM);
    let sched = CosineLrSchedule::new(cfg.lr, 0.10, (total_steps / 12).clamp(1, 100), total_steps);

    let mut perm: Vec<usize> = (0..train_rows.len()).collect();
    shuffle_usize(&mut perm, &mut rng);
    let mut cursor = 0usize;

    let mut student_tape = EncoderTape::new(b, &model, &s2_lift, &s2, &sw);
    let mut teacher_tape = EncoderTape::new(b, &model, &s2_lift, &s2, &sw);

    let s_rows = b * PULVINAR_SLOTS;
    for step in 0..total_steps {
        let qat = step >= qat_start;
        model.set_qat(qat);
        ema_teacher.set_qat(false);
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

        // Optional previous-frame warmup (`0` grad) so `temporal_persistence` is exercised during training!
        let mut prev_slots_t: Vec<Option<[f32; SLOT_CANVAS_FLOATS]>> = vec![None; b];
        let mut prev_vis = Vec::new();
        let mut prev_con = Vec::new();
        let mut prev_map = Vec::new();
        for (bi, &id) in batch_ids.iter().enumerate() {
            if let (Some(pv), Some(pc)) = (train_rows[id].prev_visor, train_rows[id].prev_contact) {
                prev_vis.push(pv);
                prev_con.push(pc);
                prev_map.push(bi);
            }
        }
        if !prev_vis.is_empty() {
            let np = prev_vis.len();
            let mut p_slots = vec![0.0f32; np * SLOT_CANVAS_FLOATS];
            let mut p_scene = vec![0.0f32; np * PULVINAR_DIM];
            let none_p = vec![None; np];
            forward_pulvinar_encoder(
                &backend,
                &ema_teacher,
                &s2_lift,
                &s2,
                &sw,
                &prev_vis,
                &prev_con,
                &none_p,
                0.50,
                &mut teacher_tape,
                &mut p_slots,
                &mut p_scene,
            );
            for (k, &bi) in prev_map.iter().enumerate() {
                let arr: [f32; SLOT_CANVAS_FLOATS] = p_slots
                    [k * SLOT_CANVAS_FLOATS..(k + 1) * SLOT_CANVAS_FLOATS]
                    .try_into()
                    .unwrap();
                prev_slots_t[bi] = Some(arr);
            }
        }

        // 1. Forward student on frame `t`
        let vis_t: Vec<[u8; PULVINAR_VISOR_BYTES]> =
            batch_ids.iter().map(|&id| train_rows[id].visor_t).collect();
        let con_t: Vec<[f32; PULVINAR_CONTACT_DIM]> = batch_ids
            .iter()
            .map(|&id| train_rows[id].contact_t)
            .collect();
        let mut slots_t = vec![0.0f32; b * SLOT_CANVAS_FLOATS];
        let mut scene_t = vec![0.0f32; b * PULVINAR_DIM];
        forward_pulvinar_encoder(
            &backend,
            &model,
            &s2_lift,
            &s2,
            &sw,
            &vis_t,
            &con_t,
            &prev_slots_t,
            0.50,
            &mut student_tape,
            &mut slots_t,
            &mut scene_t,
        );

        // 2. Stop-grad EMA teacher on frame `t + Δ` anchored to `Some(slots_t)`
        let prev_for_next: Vec<Option<[f32; SLOT_CANVAS_FLOATS]>> = (0..b)
            .map(|bi| {
                Some(
                    slots_t[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS]
                        .try_into()
                        .unwrap(),
                )
            })
            .collect();
        let vis_n: Vec<[u8; PULVINAR_VISOR_BYTES]> = batch_ids
            .iter()
            .map(|&id| train_rows[id].visor_next)
            .collect();
        let con_n: Vec<[f32; PULVINAR_CONTACT_DIM]> = batch_ids
            .iter()
            .map(|&id| train_rows[id].contact_next)
            .collect();
        let mut slots_next_tgt = vec![0.0f32; b * SLOT_CANVAS_FLOATS];
        let mut scene_next_unused = vec![0.0f32; b * PULVINAR_DIM];
        forward_pulvinar_encoder(
            &backend,
            &ema_teacher,
            &s2_lift,
            &s2,
            &sw,
            &vis_n,
            &con_n,
            &prev_for_next,
            0.50,
            &mut teacher_tape,
            &mut slots_next_tgt,
            &mut scene_next_unused,
        );

        // 3. `C-JEPA` whole-slot masking (`2..=3` of `8` slots masked per frame) + action intervention
        let mut mask_s2 = [0.0f32; PULVINAR_DIM];
        let mut mask_s2_cache = s2.new_cache(1);
        s2.forward(
            &backend,
            &TensorView::new(&model.mask_slot_token, 1, PULVINAR_DIM),
            &mut TensorMut::new(&mut mask_s2, 1, PULVINAR_DIM),
            &mut mask_s2_cache,
        );

        let mut s_masked = slots_t.clone();
        let mut is_masked = vec![[false; PULVINAR_SLOTS]; b];
        let mut slot_perm = [0usize, 1, 2, 3, 4, 5, 6, 7];
        for (bi, mask_flags) in is_masked.iter_mut().enumerate() {
            shuffle_usize(&mut slot_perm, &mut rng);
            let n_mask = if (rng.next_u64() & 1) == 0 { 2 } else { 3 };
            for &m_idx in slot_perm.iter().take(n_mask) {
                mask_flags[m_idx] = true;
                s_masked[bi * SLOT_CANVAS_FLOATS + m_idx * PULVINAR_DIM
                    ..bi * SLOT_CANVAS_FLOATS + (m_idx + 1) * PULVINAR_DIM]
                    .copy_from_slice(&mask_s2);
            }
        }

        let mut pred_in_cache = model.pred_w_in.new_cache(s_rows);
        let mut h0 = vec![0.0f32; s_rows * PULVINAR_DIM];
        model.pred_w_in.forward(
            &backend,
            &TensorView::new(&s_masked, s_rows, PULVINAR_DIM),
            &mut TensorMut::new(&mut h0, s_rows, PULVINAR_DIM),
            &mut pred_in_cache,
        );
        for (bi, &id) in batch_ids.iter().enumerate() {
            let act = &train_rows[id].action_t;
            let mut act_emb = model.pred_b_act.clone();
            for d in 0..PULVINAR_DIM {
                for a in 0..PULVINAR_ACTION_DIM {
                    act_emb[d] += model.pred_w_act[d * PULVINAR_ACTION_DIM + a] * act[a];
                }
            }
            for s in 0..PULVINAR_SLOTS {
                let dst = &mut h0[(bi * PULVINAR_SLOTS + s) * PULVINAR_DIM
                    ..(bi * PULVINAR_SLOTS + s + 1) * PULVINAR_DIM];
                for d in 0..PULVINAR_DIM {
                    dst[d] += act_emb[d];
                }
            }
        }

        let mut h_act = vec![0.0f32; s_rows * PULVINAR_DIM];
        let mut h_dsilu = vec![0.0f32; s_rows * PULVINAR_DIM];
        for i in 0..h0.len() {
            let (si, dsi) = silu_f32(h0[i]);
            h_act[i] = si;
            h_dsilu[i] = dsi;
        }
        let mut h1 = h0.clone();
        for bi in 0..b {
            backend.gemm_nn(
                &model.pred_slot_mix,
                &h_act[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS],
                PULVINAR_SLOTS,
                PULVINAR_SLOTS,
                PULVINAR_DIM,
                1.0,
                &mut h1[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS],
            );
        }
        let mut pred_mid_s2_cache = s2.new_cache(s_rows);
        let mut h2 = vec![0.0f32; s_rows * PULVINAR_DIM];
        s2.forward(
            &backend,
            &TensorView::new(&h1, s_rows, PULVINAR_DIM),
            &mut TensorMut::new(&mut h2, s_rows, PULVINAR_DIM),
            &mut pred_mid_s2_cache,
        );
        let mut pred_out_cache = model.pred_w_out.new_cache(s_rows);
        let mut pred_raw = vec![0.0f32; s_rows * PULVINAR_DIM];
        model.pred_w_out.forward(
            &backend,
            &TensorView::new(&h2, s_rows, PULVINAR_DIM),
            &mut TensorMut::new(&mut pred_raw, s_rows, PULVINAR_DIM),
            &mut pred_out_cache,
        );
        for i in 0..pred_raw.len() {
            pred_raw[i] += s_masked[i];
        }
        let mut pred_out_s2_cache = s2.new_cache(s_rows);
        let mut s_pred = vec![0.0f32; s_rows * PULVINAR_DIM];
        s2.forward(
            &backend,
            &TensorView::new(&pred_raw, s_rows, PULVINAR_DIM),
            &mut TensorMut::new(&mut s_pred, s_rows, PULVINAR_DIM),
            &mut pred_out_s2_cache,
        );

        // 4. Compute 3 losses: `C-JEPA` masked-slot cosine + `MSG-049` §3 Slot-Ortho + `SIGReg`
        let mut weight_sum = 0.0f64;
        for mask_flags in &is_masked {
            for &m_flag in mask_flags {
                weight_sum += if m_flag { 1.0 } else { 0.25 };
            }
        }
        let mut d_s_pred = vec![0.0f32; s_rows * PULVINAR_DIM];
        let mut loss_cjepa = 0.0f64;
        for (bi, mask_flags) in is_masked.iter().enumerate() {
            for (s, &m_flag) in mask_flags.iter().enumerate() {
                let w = (if m_flag { 1.0 } else { 0.25 }) / weight_sum.max(1.0);
                let base = (bi * PULVINAR_SLOTS + s) * PULVINAR_DIM;
                let p = &s_pred[base..base + PULVINAR_DIM];
                let t = &slots_next_tgt[base..base + PULVINAR_DIM];
                let dot: f64 = p
                    .iter()
                    .zip(t.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
                let cos = dot / 128.0;
                loss_cjepa += w * (1.0 - cos);
                let g_scale = (-w / 128.0) as f32;
                for d in 0..PULVINAR_DIM {
                    d_s_pred[base + d] = g_scale * t[d];
                }
            }
        }

        let mut d_slots_ortho = vec![0.0f32; b * SLOT_CANVAS_FLOATS];
        let loss_ortho = intra_frame_slot_ortho_loss_and_grad_f64(
            &TensorView::new(&slots_t, b, SLOT_CANVAS_FLOATS),
            &mut TensorMut::new(&mut d_slots_ortho, b, SLOT_CANVAS_FLOATS),
        );

        let mut d_slots_sigreg = vec![0.0f32; s_rows * PULVINAR_DIM];
        let loss_sig_slots = sigreg_epps_pulley_loss_and_grad(
            &TensorView::new(&slots_t, s_rows, PULVINAR_DIM),
            32,
            cfg.seed.wrapping_add(step as u64 * 17),
            &mut TensorMut::new(&mut d_slots_sigreg, s_rows, PULVINAR_DIM),
        ) as f64;

        let mut d_scene_sigreg = vec![0.0f32; b * PULVINAR_DIM];
        let loss_sig_scene = sigreg_epps_pulley_loss_and_grad(
            &TensorView::new(&scene_t, b, PULVINAR_DIM),
            32,
            cfg.seed.wrapping_add(step as u64 * 31 + 7),
            &mut TensorMut::new(&mut d_scene_sigreg, b, PULVINAR_DIM),
        ) as f64;
        for v in &mut d_scene_sigreg {
            *v *= 0.5 * cfg.sigreg_weight;
        }

        // 5. Backprop `C-JEPA` predictor into `s_masked -> slots_t` & `mask_slot_token`
        let mut d_pred_raw = vec![0.0f32; s_rows * PULVINAR_DIM];
        s2.backward(
            &backend,
            &TensorView::new(&d_s_pred, s_rows, PULVINAR_DIM),
            &pred_out_s2_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut d_pred_raw, s_rows, PULVINAR_DIM),
        );
        let mut d_s_masked = d_pred_raw.clone();
        let mut dh2 = vec![0.0f32; s_rows * PULVINAR_DIM];
        model.pred_w_out.backward(
            &backend,
            &TensorView::new(&d_pred_raw, s_rows, PULVINAR_DIM),
            &pred_out_cache,
            &mut ParamGradSlice::new(&mut grads.pred_w_out),
            &mut TensorMut::new(&mut dh2, s_rows, PULVINAR_DIM),
        );
        let mut dh1 = vec![0.0f32; s_rows * PULVINAR_DIM];
        s2.backward(
            &backend,
            &TensorView::new(&dh2, s_rows, PULVINAR_DIM),
            &pred_mid_s2_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut dh1, s_rows, PULVINAR_DIM),
        );
        let mut dh0 = dh1.clone();
        let mut dh_act = vec![0.0f32; SLOT_CANVAS_FLOATS];
        for bi in 0..b {
            let dh1_b = &dh1[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS];
            let ha_b = &h_act[bi * SLOT_CANVAS_FLOATS..(bi + 1) * SLOT_CANVAS_FLOATS];
            backend.gemm_nt(
                dh1_b,
                ha_b,
                PULVINAR_SLOTS,
                PULVINAR_SLOTS,
                PULVINAR_DIM,
                1.0,
                &mut grads.pred_slot_mix,
            );
            backend.gemm_tn(
                &model.pred_slot_mix,
                dh1_b,
                PULVINAR_SLOTS,
                PULVINAR_SLOTS,
                PULVINAR_DIM,
                0.0,
                &mut dh_act,
            );
            for i in 0..SLOT_CANVAS_FLOATS {
                dh0[bi * SLOT_CANVAS_FLOATS + i] +=
                    dh_act[i] * h_dsilu[bi * SLOT_CANVAS_FLOATS + i];
            }
        }
        for (bi, &id) in batch_ids.iter().enumerate() {
            let act = &train_rows[id].action_t;
            for s in 0..PULVINAR_SLOTS {
                let g_slot = &dh0[(bi * PULVINAR_SLOTS + s) * PULVINAR_DIM
                    ..(bi * PULVINAR_SLOTS + s + 1) * PULVINAR_DIM];
                for d in 0..PULVINAR_DIM {
                    grads.pred_b_act[d] += g_slot[d];
                    for a in 0..PULVINAR_ACTION_DIM {
                        grads.pred_w_act[d * PULVINAR_ACTION_DIM + a] += g_slot[d] * act[a];
                    }
                }
            }
        }
        let mut d_from_in = vec![0.0f32; s_rows * PULVINAR_DIM];
        model.pred_w_in.backward(
            &backend,
            &TensorView::new(&dh0, s_rows, PULVINAR_DIM),
            &pred_in_cache,
            &mut ParamGradSlice::new(&mut grads.pred_w_in),
            &mut TensorMut::new(&mut d_from_in, s_rows, PULVINAR_DIM),
        );
        for i in 0..d_s_masked.len() {
            d_s_masked[i] += d_from_in[i];
        }

        let mut d_slots_total = vec![0.0f32; b * SLOT_CANVAS_FLOATS];
        let mut d_mask_s2 = [0.0f32; PULVINAR_DIM];
        for (bi, mask_flags) in is_masked.iter().enumerate() {
            for (s, &m_flag) in mask_flags.iter().enumerate() {
                let base = bi * SLOT_CANVAS_FLOATS + s * PULVINAR_DIM;
                if m_flag {
                    for d in 0..PULVINAR_DIM {
                        d_mask_s2[d] += d_s_masked[base + d];
                    }
                } else {
                    for d in 0..PULVINAR_DIM {
                        d_slots_total[base + d] += d_s_masked[base + d];
                    }
                }
            }
        }
        let mut d_mask_raw = [0.0f32; PULVINAR_DIM];
        s2.backward(
            &backend,
            &TensorView::new(&d_mask_s2, 1, PULVINAR_DIM),
            &mask_s2_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut d_mask_raw, 1, PULVINAR_DIM),
        );
        for d in 0..PULVINAR_DIM {
            grads.mask_slot_token[d] += d_mask_raw[d];
        }

        for i in 0..d_slots_total.len() {
            d_slots_total[i] +=
                cfg.ortho_weight * d_slots_ortho[i] + cfg.sigreg_weight * d_slots_sigreg[i];
        }

        // 6. Backprop through `Pulvinar` student encoder & step `HybridOptimizer`!
        backward_pulvinar_encoder(
            &backend,
            &model,
            &s2_lift,
            &s2,
            &sw,
            b,
            0.50,
            &slots_t,
            &scene_t,
            &d_slots_total,
            &d_scene_sigreg,
            &student_tape,
            &mut grads,
        );

        let lr = sched.lr_at(step);
        step_pulvinar_optimizer(&backend, &mut opt, lr, &mut model, &mut grads);

        let ema_decay = if step + 1 >= 80 {
            0.99
        } else {
            ((step + 2) as f32) / ((step + 6) as f32)
        };
        ema_teacher.ema_update_encoder_from(&model, ema_decay);

        let log_every = (total_steps / 5).max(1);
        if (step + 1) % log_every == 0 || step + 1 == total_steps {
            let total_l = loss_cjepa
                + (cfg.ortho_weight as f64) * loss_ortho
                + (cfg.sigreg_weight as f64) * (loss_sig_slots + 0.5 * loss_sig_scene);
            println!(
                "  [Step {:04}/{} {}] loss={total_l:.4} (cjepa={loss_cjepa:.4} ortho={loss_ortho:.4}) lr={lr:.5} ({:.1}s)",
                step + 1,
                total_steps,
                if qat { "QAT " } else { "FP32" },
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // 7. Post-QAT evaluation & 64B-aligned `.q8.safetensors` export
    let (final_masked_slot_cos, final_intra_frame_cos_sq) =
        evaluate_pulvinar_model(&backend, &mut model, &mut ema_teacher, &eval_rows, true);

    let mut meta = BTreeMap::new();
    meta.insert("cerebro_arch".into(), "pulvinar_slots_v1".into());
    meta.insert("version".into(), "1.4.0-rust-foundry".into());
    meta.insert("temporal_persistence".into(), "0.50".into());

    export_q8_safetensors_file(&model.export_tensors(), &meta, &cfg.out_q8_path)
        .map_err(|e| format!("failed to export pulvinar .q8.safetensors: {e}"))?;
    let q8_bytes = std::fs::metadata(&cfg.out_q8_path)
        .map(|m| m.len() as usize)
        .unwrap_or(0);

    // 8. Verify live load, Train-QAT vs Serve-`PulvinarSlots` cosine parity, and `< 1 ms` latency!
    let mmap_out = MmapWeights::open(&cfg.out_q8_path)
        .map_err(|e| format!("PulvinarSlots mmap open failed: {e}"))?;
    let p_cfg = PulvinarConfig::from_weights_metadata(&mmap_out).unwrap_or_default();
    let pulvinar = PulvinarSlots::new(mmap_out, p_cfg)
        .map_err(|e| format!("PulvinarSlots::new failed: {e}"))?;

    let probe = &eval_rows[0];
    let serve_out = pulvinar.encode_frame(&probe.visor_t, &probe.contact_t, None);

    // Compare against QAT-mode `forward_pulvinar_encoder` on `eval_rows[0]`
    model.set_qat(true);
    let mut one_tape = EncoderTape::new(1, &model, &s2_lift, &s2, &sw);
    let mut qat_slots = vec![0.0f32; SLOT_CANVAS_FLOATS];
    let mut qat_scene = vec![0.0f32; PULVINAR_DIM];
    forward_pulvinar_encoder(
        &backend,
        &model,
        &s2_lift,
        &s2,
        &sw,
        &[probe.visor_t],
        &[probe.contact_t],
        &[None],
        0.50,
        &mut one_tape,
        &mut qat_slots,
        &mut qat_scene,
    );
    let dot_parity: f64 = qat_slots
        .iter()
        .zip(serve_out.slots_8x384.iter())
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let qat_vs_serve_slot_cosine = (dot_parity / ((PULVINAR_SLOTS * 128) as f64)) as f32;

    // Warmup + timed latency measurement
    let _ = pulvinar.encode_frame(
        &probe.visor_t,
        &probe.contact_t,
        Some(&serve_out.slots_8x384),
    );
    let t_bench = Instant::now();
    let iters = 32usize;
    let mut prev = serve_out.slots_8x384;
    for _ in 0..iters {
        let o = pulvinar.encode_frame(&probe.visor_t, &probe.contact_t, Some(&prev));
        prev = o.slots_8x384;
    }
    let infer_latency_us = (t_bench.elapsed().as_secs_f64() * 1e6) / (iters as f64);

    let runtime_smoke_passed = qat_vs_serve_slot_cosine >= 0.995
        && serve_out.mean_ortho_cos_sq.is_finite()
        && serve_out.scene_384.iter().all(|v| v.is_finite());

    Ok(PulvinarTrainReport {
        out_q8_path: cfg.out_q8_path.display().to_string(),
        q8_bytes,
        train_rows: train_rows.len(),
        eval_rows: eval_rows.len(),
        steps: total_steps,
        batch_size: b,
        initial_masked_slot_cos,
        final_masked_slot_cos,
        initial_intra_frame_cos_sq,
        final_intra_frame_cos_sq,
        qat_vs_serve_slot_cosine,
        infer_latency_us,
        muon_params,
        adamw_params,
        runtime_smoke_passed,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    })
}

fn step_pulvinar_optimizer(
    backend: &FoundryBackend,
    opt: &mut HybridOptimizer,
    lr: f32,
    m: &mut TrainablePulvinarModel,
    g: &mut PulvinarGrads,
) {
    let (gw_patch, gb_patch) = g.w_patch.split_at_mut(PULVINAR_DIM * PULVINAR_PATCH_DIM);
    let b_patch_mut = m.w_patch.bias.as_mut().unwrap();
    let [ref mut r0, ref mut r1] = m.rounds;
    let [ref mut gr0, ref mut gr1] = g.rounds;

    opt.step(
        backend,
        lr,
        &mut [
            &mut m.w_patch.weight,
            b_patch_mut,
            &mut m.patch_pos_emb,
            &mut m.w_contact,
            &mut m.b_contact,
            &mut m.slot_init,
            &mut r0.w_q.weight,
            &mut r0.w_k.weight,
            &mut r0.w_v.weight,
            &mut r0.w_o.weight,
            &mut r0.w_gate_up.weight,
            &mut r0.w_down.weight,
            &mut r1.w_q.weight,
            &mut r1.w_k.weight,
            &mut r1.w_v.weight,
            &mut r1.w_o.weight,
            &mut r1.w_gate_up.weight,
            &mut r1.w_down.weight,
            &mut m.w_pool,
            &mut m.mask_slot_token,
            &mut m.pred_w_in.weight,
            &mut m.pred_w_act,
            &mut m.pred_b_act,
            &mut m.pred_slot_mix,
            &mut m.pred_w_out.weight,
        ],
        &mut [
            gw_patch,
            gb_patch,
            &mut g.patch_pos_emb,
            &mut g.w_contact,
            &mut g.b_contact,
            &mut g.slot_init,
            &mut gr0.w_q,
            &mut gr0.w_k,
            &mut gr0.w_v,
            &mut gr0.w_o,
            &mut gr0.w_gate_up,
            &mut gr0.w_down,
            &mut gr1.w_q,
            &mut gr1.w_k,
            &mut gr1.w_v,
            &mut gr1.w_o,
            &mut gr1.w_gate_up,
            &mut gr1.w_down,
            &mut g.w_pool,
            &mut g.mask_slot_token,
            &mut g.pred_w_in,
            &mut g.pred_w_act,
            &mut g.pred_b_act,
            &mut g.pred_slot_mix,
            &mut g.pred_w_out,
        ],
    );
}

fn load_pulvinar_datasets(
    cfg: &PulvinarTrainConfig,
) -> Result<(Vec<PulvinarTransitionRow>, Vec<PulvinarTransitionRow>), String> {
    if let Some(ref p) = cfg.dataset_path {
        if p.is_file() {
            let all = load_pulvinar_safetensors(p)?;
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
    let all = build_synthetic_pulvinar_transitions(96, cfg.seed);
    Ok((all[..80].to_vec(), all[80..].to_vec()))
}

fn load_pulvinar_safetensors(path: &Path) -> Result<Vec<PulvinarTransitionRow>, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    // SAFETY: read-only `.safetensors` dataset shard.
    let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
    let st = SafeTensors::deserialize(&mmap).map_err(|e| e.to_string())?;

    let vt = st.tensor("visor_rgb_t").map_err(|e| e.to_string())?;
    let ct = st.tensor("contact_t").map_err(|e| e.to_string())?;
    let at = st.tensor("action_t").map_err(|e| e.to_string())?;
    let vn = st.tensor("visor_rgb_next").map_err(|e| e.to_string())?;
    let cn = st.tensor("contact_next").map_err(|e| e.to_string())?;

    let n = vt.shape()[0];
    if vt.dtype() != Dtype::U8 || vn.dtype() != Dtype::U8 {
        return Err("visor_rgb_{t,next} must have dtype U8".into());
    }
    if ct.dtype() != Dtype::F32 || at.dtype() != Dtype::F32 || cn.dtype() != Dtype::F32 {
        return Err("contact_{t,next} and action_t must have dtype F32".into());
    }

    let vt_b = vt.data();
    let vn_b = vn.data();
    let ct_b = ct.data();
    let cn_b = cn.data();
    let at_b = at.data();

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut visor_t = [0u8; PULVINAR_VISOR_BYTES];
        visor_t.copy_from_slice(&vt_b[i * PULVINAR_VISOR_BYTES..(i + 1) * PULVINAR_VISOR_BYTES]);
        let mut visor_next = [0u8; PULVINAR_VISOR_BYTES];
        visor_next.copy_from_slice(&vn_b[i * PULVINAR_VISOR_BYTES..(i + 1) * PULVINAR_VISOR_BYTES]);

        let mut contact_t = [0.0f32; PULVINAR_CONTACT_DIM];
        for (d, ch) in ct_b[i * PULVINAR_CONTACT_DIM * 4..(i + 1) * PULVINAR_CONTACT_DIM * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            contact_t[d] = f32::from_le_bytes(*ch);
        }
        let mut contact_next = [0.0f32; PULVINAR_CONTACT_DIM];
        for (d, ch) in cn_b[i * PULVINAR_CONTACT_DIM * 4..(i + 1) * PULVINAR_CONTACT_DIM * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            contact_next[d] = f32::from_le_bytes(*ch);
        }
        let mut action_t = [0.0f32; PULVINAR_ACTION_DIM];
        for (d, ch) in at_b[i * PULVINAR_ACTION_DIM * 4..(i + 1) * PULVINAR_ACTION_DIM * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            action_t[d] = f32::from_le_bytes(*ch);
        }

        let (prev_visor, prev_contact) = if i > 0 {
            let prev: &PulvinarTransitionRow = &out[i - 1];
            (Some(prev.visor_t), Some(prev.contact_t))
        } else {
            (None, None)
        };
        out.push(PulvinarTransitionRow {
            visor_t,
            contact_t,
            action_t,
            visor_next,
            contact_next,
            prev_visor,
            prev_contact,
        });
    }
    Ok(out)
}

/// Deterministic multi-object `32 × 32` ego-visor + 2-leg contact causal transition synthesizer
/// (obstacle block + floor hazard patch + target beacon + oscillating gait kinematics).
pub fn build_synthetic_pulvinar_transitions(n: usize, seed: u64) -> Vec<PulvinarTransitionRow> {
    let mut rng = FoundryRng::new(seed ^ 0x9017_2026);
    let mut out = Vec::with_capacity(n);

    for i in 0..n {
        let phase = (i as f32) * 0.35;
        let obs_x = rng.uniform_f32(5.0, 26.0);
        let obs_y = rng.uniform_f32(10.0, 22.0);
        let haz_x = rng.uniform_f32(4.0, 27.0);
        let haz_y = rng.uniform_f32(18.0, 28.0);
        let bcn_x = rng.uniform_f32(6.0, 25.0);
        let bcn_y = rng.uniform_f32(6.0, 14.0);

        let mut action_t = [0.0f32; PULVINAR_ACTION_DIM];
        for a in &mut action_t {
            *a = rng.uniform_f32(-0.45, 0.45);
        }

        let render_scene = |ox: f32,
                            oy: f32,
                            hx: f32,
                            hy: f32,
                            bx: f32,
                            by: f32,
                            ph: f32|
         -> ([u8; PULVINAR_VISOR_BYTES], [f32; PULVINAR_CONTACT_DIM]) {
            let mut rgb = [0u8; PULVINAR_VISOR_BYTES];
            for y in 0..PULVINAR_VISOR_H {
                for x in 0..PULVINAR_VISOR_W {
                    let idx = (y * PULVINAR_VISOR_W + x) * 3;
                    if y < 11 {
                        rgb[idx] = 24;
                        rgb[idx + 1] = 34;
                        rgb[idx + 2] = 56;
                    } else {
                        let checker = (((x / 4) + (y / 4)) & 1) as u8 * 14;
                        rgb[idx] = 44 + checker;
                        rgb[idx + 1] = 48 + checker;
                        rgb[idx + 2] = 52 + checker;
                    }
                    let fx = x as f32;
                    let fy = y as f32;
                    if (fx - hx).abs() <= 3.5 && (fy - hy).abs() <= 2.5 {
                        // Crimson floor hazard patch
                        rgb[idx] = 230;
                        rgb[idx + 1] = 36;
                        rgb[idx + 2] = 48;
                    }
                    if (fx - ox).abs() <= 3.0 && (fy - oy).abs() <= 4.0 {
                        // Amber obstacle column
                        rgb[idx] = 245;
                        rgb[idx + 1] = 176;
                        rgb[idx + 2] = 28;
                    }
                    if (fx - bx).abs() <= 2.5 && (fy - by).abs() <= 2.5 {
                        // Emerald goal beacon
                        rgb[idx] = 32;
                        rgb[idx + 1] = 228;
                        rgb[idx + 2] = 124;
                    }
                }
            }
            let mut c = [0.0f32; PULVINAR_CONTACT_DIM];
            c[0] = if ph.sin() >= 0.0 { 1.0 } else { 0.0 }; // touch_l
            c[1] = if ph.sin() < 0.0 { 1.0 } else { 0.0 }; // touch_r
            c[2] = 0.15 * ph.cos();
            c[3] = 0.20 * ph.sin();
            c[4] = 1.0;
            c[5] = (ox - 16.0) * 0.05;
            c[6] = (hy - 20.0) * 0.08;
            c[7] = (bx - 16.0) * 0.05;
            for j in 0..8 {
                c[16 + j] = 0.35 * (ph + (j as f32) * 0.4).sin();
                c[24 + j] = 0.25 * (ph + (j as f32) * 0.4).cos();
            }
            (rgb, c)
        };

        let dx = -action_t[1] * 4.5;
        let dy = action_t[0].abs() * 3.0 + 0.6;
        let (prev_v, prev_c) = render_scene(
            (obs_x - dx).clamp(3.0, 28.0),
            (obs_y - dy).clamp(8.0, 28.0),
            (haz_x - dx).clamp(3.0, 28.0),
            (haz_y - dy).clamp(14.0, 29.0),
            (bcn_x - dx * 0.6).clamp(3.0, 28.0),
            bcn_y,
            phase - 0.35,
        );
        let (visor_t, contact_t) = render_scene(obs_x, obs_y, haz_x, haz_y, bcn_x, bcn_y, phase);
        let (visor_next, mut contact_next) = render_scene(
            (obs_x + dx).clamp(3.0, 28.0),
            (obs_y + dy).clamp(8.0, 28.0),
            (haz_x + dx).clamp(3.0, 28.0),
            (haz_y + dy).clamp(14.0, 29.0),
            (bcn_x + dx * 0.6).clamp(3.0, 28.0),
            bcn_y,
            phase + 0.35,
        );
        for j in 0..8 {
            contact_next[16 + j] += 0.5 * action_t[j];
        }

        out.push(PulvinarTransitionRow {
            visor_t,
            contact_t,
            action_t,
            visor_next,
            contact_next,
            prev_visor: Some(prev_v),
            prev_contact: Some(prev_c),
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
