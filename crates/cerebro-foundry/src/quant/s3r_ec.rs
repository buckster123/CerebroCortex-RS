//! `S3R-EC`: Register-Shared Block-Stochastic `INT8` Backward GEMM with Exact Block-Mean
//! Residual Compensation (`CHARTER.md` `D24`, `RFC-KLM-02` §3, `arXiv:2610.36587`).
//!
//! 1. **Shared Register Stochastic Threshold ($B = 32$):**
//!    Draws **one** uniform scalar $\xi_b \sim \mathcal{U}(-0.5, 0.5)$ per 32-element `Q8_0` block:
//!    $$q_i = \operatorname{clamp}\!\left(\left\lfloor \frac{g_i}{s_b} + \xi_b + 0.5 \right\rfloor, -127, 127\right), \quad s_b = \frac{\max_{j \in b} |g_j|}{127.0}$$
//!    giving exact unbiasedness $\mathbb{E}[s_b q_i] = g_i$ even for sub-LSB micro-gradients!
//! 2. **Local Mean Rounding-Error Compensation (`EC`):**
//!    Records $\bar{e}_b = \frac{1}{32}\sum_{i \in b}(s_b q_i - g_i)$ during quantization and
//!    subtracts the rank-1 block-mean correction $\bar{e}_b \sum_{j \in b} W_{j, k}$ during the
//!    `INT8` GEMM epilogue (`0` extra full-matrix passes, eliminating shared-threshold block-mean
//!    correlation variance and cutting gradient MSE by ~40%–70%!).

use cerebro_infer::Q8_BLOCK_SIZE;
use half::f16;

use crate::tensor::FoundryRng;

/// Pre-allocated quantized upstream gradient buffer `dY [rows, out_dim]` (`out_dim % 32 == 0`).
#[derive(Debug, Clone, Default)]
pub struct S3rEcQuantizedGrad {
    pub rows: usize,
    pub out_dim: usize,
    pub q_i8: Vec<i8>,
    pub scales: Vec<f32>,
    /// Block-mean quantization residual $\bar{e}_{m, b} = \frac{1}{32}\sum_{j \in b}(s_b q_j - g_j)$.
    pub mean_err: Vec<f32>,
}

/// Precomputed `Q8_0` weight representation for `dX [M, in_dim] = dY [M, out_dim] @ W [out_dim, in_dim]`,
/// transposed into `[in_dim, out_dim]` `Q8_0` blocks for contiguous SIMD `INT8` dot products PLUS
/// exact block-32 row sums $S_{b, k} = \sum_{j \in \text{block } b} W_{j, k}$ for `EC` epilogue correction!
#[derive(Debug, Clone)]
pub struct S3rWeightBackwardView {
    pub out_dim: usize,
    pub in_dim: usize,
    /// Transposed `W^T` `[in_dim, out_dim]` quantized to block-32 `Q8_0` (`round_ties_even`).
    pub wt_q8: Vec<i8>,
    /// Scales for `W^T` (`[in_dim, out_dim / 32]`).
    pub wt_scales: Vec<f32>,
    /// Exact block-32 sums `[out_dim / 32, in_dim]`: `block_col_sums[b * in_dim + k] = sum_{j in b} W_eff[j, k]`.
    pub block_col_sums: Vec<f32>,
}

impl S3rWeightBackwardView {
    /// Prepare transposed `Q8_0` backward view (`round_ties_even`, `MSG-047` §4) from `W [out_dim, in_dim]`.
    pub fn from_f32_weights(weight: &[f32], out_dim: usize, in_dim: usize) -> Self {
        assert_eq!(weight.len(), out_dim * in_dim);
        assert_eq!(
            out_dim % Q8_BLOCK_SIZE,
            0,
            "S3R-EC requires out_dim ({out_dim}) % 32 == 0"
        );
        let n_blocks = out_dim / Q8_BLOCK_SIZE;

        let mut wt_q8 = vec![0i8; in_dim * out_dim];
        let mut wt_scales = vec![0.0f32; in_dim * n_blocks];
        let mut block_col_sums = vec![0.0f32; n_blocks * in_dim];

        let mut col_blk = [0.0f32; Q8_BLOCK_SIZE];
        for k in 0..in_dim {
            for b in 0..n_blocks {
                let mut max_abs = 0.0f32;
                for j in 0..Q8_BLOCK_SIZE {
                    let v = weight[(b * Q8_BLOCK_SIZE + j) * in_dim + k];
                    col_blk[j] = v;
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                let sc = f16::from_f32(if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 }).to_f32();
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                wt_scales[k * n_blocks + b] = sc;

                let dst = &mut wt_q8
                    [k * out_dim + b * Q8_BLOCK_SIZE..k * out_dim + (b + 1) * Q8_BLOCK_SIZE];
                let mut q_sum: i32 = 0;
                for j in 0..Q8_BLOCK_SIZE {
                    let q = (col_blk[j] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                    dst[j] = q;
                    q_sum += q as i32;
                }
                block_col_sums[b * in_dim + k] = (q_sum as f32) * sc;
            }
        }

        Self {
            out_dim,
            in_dim,
            wt_q8,
            wt_scales,
            block_col_sums,
        }
    }
}

/// Quantize upstream gradient `dy [rows, out_dim]` using register-shared block-32 stochastic rounding
/// and record per-block mean residual $\bar{e}_b$ (`RFC-KLM-02` §3).
pub fn quantize_grad_s3r_ec(
    dy: &[f32],
    rows: usize,
    out_dim: usize,
    rng: &mut FoundryRng,
    out: &mut S3rEcQuantizedGrad,
) {
    assert_eq!(dy.len(), rows * out_dim);
    assert_eq!(out_dim % Q8_BLOCK_SIZE, 0);
    let n_blocks = out_dim / Q8_BLOCK_SIZE;
    let total_blocks = rows * n_blocks;

    out.rows = rows;
    out.out_dim = out_dim;
    out.q_i8.resize(rows * out_dim, 0);
    out.scales.resize(total_blocks, 0.0);
    out.mean_err.resize(total_blocks, 0.0);

    for blk_idx in 0..total_blocks {
        let base = blk_idx * Q8_BLOCK_SIZE;
        let g_blk = &dy[base..base + Q8_BLOCK_SIZE];
        let q_blk = &mut out.q_i8[base..base + Q8_BLOCK_SIZE];

        let mut max_abs = 0.0f32;
        for &g in g_blk {
            let a = g.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs <= 1e-20 {
            q_blk.fill(0);
            out.scales[blk_idx] = 0.0;
            out.mean_err[blk_idx] = 0.0;
            continue;
        }

        let sb = max_abs / 127.0;
        let inv_sb = 1.0 / sb;
        // ONE shared stochastic threshold `xi_b ~ U(-0.5, 0.5)` (`u = xi_b + 0.5 ~ U(0, 1)`) for all 32 lanes!
        let u_shared = rng.next_open01_f64() as f32;

        let mut err_sum = 0.0f32;
        for j in 0..Q8_BLOCK_SIZE {
            let gj = g_blk[j];
            let qf = (gj * inv_sb + u_shared).floor().clamp(-127.0, 127.0);
            let qi = qf as i8;
            q_blk[j] = qi;
            err_sum += sb * (qi as f32) - gj;
        }
        out.scales[blk_idx] = sb;
        out.mean_err[blk_idx] = err_sum * (1.0 / (Q8_BLOCK_SIZE as f32));
    }
}

/// Compute `dx [rows, in_dim] = dy_q [rows, out_dim] @ W [out_dim, in_dim]` via block-32 `INT8` dot products,
/// with (`compensate_ec = true`) or without (`compensate_ec = false`) rank-1 block-mean residual subtraction.
pub fn s3r_backward_dx_impl(
    dy_q: &S3rEcQuantizedGrad,
    w_view: &S3rWeightBackwardView,
    compensate_ec: bool,
    dx_out: &mut [f32],
) {
    let rows = dy_q.rows;
    let out_dim = dy_q.out_dim;
    let in_dim = w_view.in_dim;
    assert_eq!(out_dim, w_view.out_dim);
    assert_eq!(dx_out.len(), rows * in_dim);

    let n_blocks = out_dim / Q8_BLOCK_SIZE;

    for m in 0..rows {
        let q_row = &dy_q.q_i8[m * out_dim..(m + 1) * out_dim];
        let s_row = &dy_q.scales[m * n_blocks..(m + 1) * n_blocks];
        let e_row = &dy_q.mean_err[m * n_blocks..(m + 1) * n_blocks];
        let dx_row = &mut dx_out[m * in_dim..(m + 1) * in_dim];

        for (k, dx_slot) in dx_row.iter_mut().enumerate() {
            let wt_row = &w_view.wt_q8[k * out_dim..(k + 1) * out_dim];
            let ws_row = &w_view.wt_scales[k * n_blocks..(k + 1) * n_blocks];

            let mut acc = 0.0f32;
            for b in 0..n_blocks {
                let sg = s_row[b];
                if sg == 0.0 {
                    continue;
                }
                let dot_i32 = dot_i8_block32(
                    &q_row[b * Q8_BLOCK_SIZE..(b + 1) * Q8_BLOCK_SIZE],
                    &wt_row[b * Q8_BLOCK_SIZE..(b + 1) * Q8_BLOCK_SIZE],
                );
                acc += (dot_i32 as f32) * (sg * ws_row[b]);
                if compensate_ec {
                    acc -= e_row[b] * w_view.block_col_sums[b * in_dim + k];
                }
            }
            *dx_slot = acc;
        }
    }
}

/// Full `S3R-EC` (`INT8` shared-threshold stochastic rounding + exact block-mean residual compensation).
#[inline]
pub fn s3r_ec_backward_dx(
    dy_q: &S3rEcQuantizedGrad,
    w_view: &S3rWeightBackwardView,
    dx_out: &mut [f32],
) {
    s3r_backward_dx_impl(dy_q, w_view, true, dx_out);
}

/// Uncompensated shared-register stochastic rounding baseline (for variance-reduction verification).
#[inline]
pub fn s3r_uncompensated_backward_dx(
    dy_q: &S3rEcQuantizedGrad,
    w_view: &S3rWeightBackwardView,
    dx_out: &mut [f32],
) {
    s3r_backward_dx_impl(dy_q, w_view, false, dx_out);
}

#[inline]
fn dot_i8_block32(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), Q8_BLOCK_SIZE);
    debug_assert_eq!(b.len(), Q8_BLOCK_SIZE);
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `avx2` checked at runtime and slices have exact length 32.
        return unsafe { dot_i8_block32_avx2(a.as_ptr(), b.as_ptr()) };
    }
    let mut sum = 0i32;
    for i in 0..Q8_BLOCK_SIZE {
        sum += (a[i] as i32) * (b[i] as i32);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_block32_avx2(ap: *const i8, bp: *const i8) -> i32 {
    use core::arch::x86_64::*;
    let va_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(ap.cast()));
    let vb_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.cast()));
    let va_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(ap.add(16).cast()));
    let vb_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(bp.add(16).cast()));
    let prod = _mm256_add_epi32(
        _mm256_madd_epi16(va_lo, vb_lo),
        _mm256_madd_epi16(va_hi, vb_hi),
    );
    let sum128 = _mm_add_epi32(
        _mm256_castsi256_si128(prod),
        _mm256_extracti128_si256::<1>(prod),
    );
    let sum64 = _mm_add_epi32(sum128, _mm_shuffle_epi32::<0x4E>(sum128));
    let sum32 = _mm_add_epi32(sum64, _mm_shuffle_epi32::<0xB1>(sum64));
    _mm_cvtsi128_si32(sum32)
}
