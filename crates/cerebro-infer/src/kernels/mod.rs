//! Runtime-dispatched CPU SIMD & online-softmax attention kernels (`I0.4`).
//!
//! Dispatches dynamically across:
//! - `SimdBackend::Avx512Vnni` (`Zen 5` `VPDPBUSD` `1x4` register-blocked with Lo/Hi 256-bit block split),
//! - `SimdBackend::Avx2Fma` (`_mm256_sign_epi8` + `_mm256_maddubs_epi16` overflow-free `1x4` GEMM),
//! - `SimdBackend::ArmNeonDot` (`aarch64` `NEON` `vdotq_s32` / widening `vmull_s8`),
//! - `SimdBackend::Scalar` (portable reference fallback, also used for bit-accuracy parity tests).

pub mod arm_neon;
pub mod scalar;
pub mod x86_avx2;
pub mod x86_avx512;

use std::sync::OnceLock;

use crate::{
    arena::QuantizedInput,
    gpu::{try_gpu_matmul_f32, try_gpu_matmul_q8, WorkloadKind},
    pack::{F16MatrixView, F32MatrixView, LinearWeightView, Q8MatrixView, Q8_BLOCK_SIZE},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdBackend {
    Avx512Vnni,
    Avx2Fma,
    ArmNeonDot,
    Scalar,
}

pub fn active_simd_backend() -> SimdBackend {
    static BACKEND: OnceLock<SimdBackend> = OnceLock::new();
    *BACKEND.get_or_init(|| {
        if let Ok(forced) = std::env::var("CEREBRO_INFER_SIMD") {
            match forced.trim().to_ascii_lowercase().as_str() {
                "scalar" => return SimdBackend::Scalar,
                "avx2" if x86_avx2::is_supported() => return SimdBackend::Avx2Fma,
                "avx512" | "avx512vnni" if x86_avx512::is_supported() => {
                    return SimdBackend::Avx512Vnni;
                }
                _ => {}
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if x86_avx512::is_supported() {
                return SimdBackend::Avx512Vnni;
            }
            if x86_avx2::is_supported() {
                return SimdBackend::Avx2Fma;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if arm_neon::is_supported() {
                return SimdBackend::ArmNeonDot;
            }
        }
        SimdBackend::Scalar
    })
}

/// Dynamically quantize `[rows, cols]` `f32` activations per 32-element block (`sx[b]`, `MSG-019` #2)
/// and populate both signed `x_i8` and `+128`-biased `x_u8 = (x_i8 as u8) ^ 0x80` (`MSG-020` #2).
pub fn quantize_activations_q8(x: &[f32], rows: usize, cols: usize, out: &mut QuantizedInput) {
    assert_eq!(x.len(), rows * cols);
    assert_eq!(cols % Q8_BLOCK_SIZE, 0);
    out.resize(rows, cols);

    #[cfg(target_arch = "x86_64")]
    if x86_avx2::is_supported() {
        // SAFETY: `x86_avx2::is_supported()` verified `avx2` + `fma` (which implies `sse4.1` `VROUNDPS`).
        unsafe { quantize_activations_q8_avx2(x, out) };
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if arm_neon::is_supported() {
        // SAFETY: NEON (`vcvtnq_s32_f32`) is mandatory baseline on all `aarch64` targets.
        unsafe { arm_neon::quantize_activations_q8_neon(x, out) };
        return;
    }

    quantize_activations_q8_scalar(x, out);
}

fn quantize_activations_q8_scalar(x: &[f32], out: &mut QuantizedInput) {
    for (blk_idx, blk) in x.as_chunks::<Q8_BLOCK_SIZE>().0.iter().enumerate() {
        let mut max_abs = 0.0f32;
        for &v in blk {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        out.scales[blk_idx] = scale;

        let base = blk_idx * Q8_BLOCK_SIZE;
        let dst_i8 = &mut out.x_i8[base..base + Q8_BLOCK_SIZE];
        let dst_u8 = &mut out.x_u8[base..base + Q8_BLOCK_SIZE];
        for j in 0..Q8_BLOCK_SIZE {
            let q = (blk[j] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            dst_i8[j] = q;
            dst_u8[j] = (q as u8) ^ 0x80;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_activations_q8_avx2(x: &[f32], out: &mut QuantizedInput) {
    use core::arch::x86_64::*;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let min_v = _mm256_set1_ps(-127.0);
    let max_v = _mm256_set1_ps(127.0);
    let xor_bias = _mm256_set1_epi8(-128);

    for (blk_idx, blk) in x.as_chunks::<Q8_BLOCK_SIZE>().0.iter().enumerate() {
        let p = blk.as_ptr();
        let v0 = _mm256_loadu_ps(p);
        let v1 = _mm256_loadu_ps(p.add(8));
        let v2 = _mm256_loadu_ps(p.add(16));
        let v3 = _mm256_loadu_ps(p.add(24));

        let m01 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        let m23 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
        let m = _mm256_max_ps(m01, m23);
        let m128 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps::<1>(m));
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps::<0x55>(m64, m64));
        let max_abs = _mm_cvtss_f32(m32);

        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        *out.scales.get_unchecked_mut(blk_idx) = scale;

        let inv_v = _mm256_set1_ps(inv);
        let q0 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(v0, inv_v), min_v),
            max_v,
        ));
        let q1 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(v1, inv_v), min_v),
            max_v,
        ));
        let q2 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(v2, inv_v), min_v),
            max_v,
        ));
        let q3 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(v3, inv_v), min_v),
            max_v,
        ));

        // Note: `_mm256_packs_epi32` interleaves 128-bit lanes, so permute `i16`/`i8` back into linear `0..31` order!
        let p01 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(q0, q1));
        let p23 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(q2, q3));
        let packed_i8 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi16(p01, p23));
        let packed_u8 = _mm256_xor_si256(packed_i8, xor_bias);

        let base = blk_idx * Q8_BLOCK_SIZE;
        _mm256_storeu_si256(out.x_i8.as_mut_ptr().add(base) as *mut __m256i, packed_i8);
        _mm256_storeu_si256(out.x_u8.as_mut_ptr().add(base) as *mut __m256i, packed_u8);
    }
}

/// Execute `out [M, N] = q_in [M, K] @ weight [N, K]^T + bias` on a specific `SimdBackend`.
pub fn matmul_q8_with_backend(
    backend: SimdBackend,
    q_in: &QuantizedInput,
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    assert_eq!(q_in.cols, weight.in_dim);
    assert_eq!(out.len(), q_in.rows * weight.out_dim);
    if let Some(b) = bias {
        assert_eq!(b.len(), weight.out_dim);
    }

    match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512Vnni if x86_avx512::is_supported() => unsafe {
            x86_avx512::matmul_q8_avx512_vnni(q_in, weight, bias, out);
        },
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma if x86_avx2::is_supported() => unsafe {
            x86_avx2::matmul_q8_avx2(q_in, weight, bias, out);
        },
        #[cfg(target_arch = "aarch64")]
        SimdBackend::ArmNeonDot if arm_neon::is_supported() => unsafe {
            arm_neon::matmul_q8_neon(q_in, weight, bias, out);
        },
        _ => scalar::matmul_q8_scalar(q_in, weight, bias, out),
    }
}

/// Execute `out [M, N] = q_in [M, K] @ weight [N, K]^T + bias` using the active runtime SIMD/Vulkan policy.
#[inline]
pub fn matmul_q8(
    q_in: &QuantizedInput,
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    matmul_q8_for(WorkloadKind::TextEmbed, q_in, weight, bias, out);
}

/// Workload-tagged `Separated Q8_0` GEMM consulting `DispatchPolicy` (`VulkanUma` vs `CpuSimd`).
#[inline]
pub fn matmul_q8_for(
    workload: WorkloadKind,
    q_in: &QuantizedInput,
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    if try_gpu_matmul_q8(workload, q_in, weight, bias, out) {
        return;
    }
    matmul_q8_with_backend(active_simd_backend(), q_in, weight, bias, out);
}

/// Unified linear projection helper supporting `Q8_0`, `F16`, and `F32` weights transparently.
#[inline]
pub fn linear_forward(
    x: &[f32],
    rows: usize,
    in_dim: usize,
    weight: LinearWeightView<'_>,
    bias: Option<&[f32]>,
    q_scratch: &mut QuantizedInput,
    out: &mut [f32],
) {
    linear_forward_for(
        WorkloadKind::TextEmbed,
        x,
        rows,
        in_dim,
        weight,
        bias,
        q_scratch,
        out,
    );
}

/// Workload-tagged linear projection consulting `DispatchPolicy` (`VulkanUma` vs `CpuSimd`).
#[allow(clippy::too_many_arguments)]
pub fn linear_forward_for(
    workload: WorkloadKind,
    x: &[f32],
    rows: usize,
    in_dim: usize,
    weight: LinearWeightView<'_>,
    bias: Option<&[f32]>,
    q_scratch: &mut QuantizedInput,
    out: &mut [f32],
) {
    match weight {
        LinearWeightView::Q8(w) => {
            quantize_activations_q8(x, rows, in_dim, q_scratch);
            matmul_q8_for(workload, q_scratch, &w, bias, out);
        }
        LinearWeightView::F16(w) => matmul_f16(x, rows, &w, bias, out),
        LinearWeightView::F32(w) => {
            if try_gpu_matmul_f32(workload, x, rows, &w, bias, out) {
                return;
            }
            matmul_f32(x, rows, &w, bias, out);
        }
    }
}

pub fn matmul_f16(
    x: &[f32],
    rows: usize,
    weight: &F16MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let (out_dim, in_dim) = (weight.rows, weight.cols);
    assert_eq!(x.len(), rows * in_dim);
    assert_eq!(out.len(), rows * out_dim);
    for m in 0..rows {
        let x_row = &x[m * in_dim..(m + 1) * in_dim];
        let o_row = &mut out[m * out_dim..(m + 1) * out_dim];
        for r in 0..out_dim {
            let w_row = weight.row(r);
            let mut acc = bias.map(|b| b[r]).unwrap_or(0.0);
            for k in 0..in_dim {
                acc += x_row[k] * w_row[k].to_f32();
            }
            o_row[r] = acc;
        }
    }
}

pub fn matmul_f32(
    x: &[f32],
    rows: usize,
    weight: &F32MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let (out_dim, in_dim) = (weight.rows, weight.cols);
    assert_eq!(x.len(), rows * in_dim);
    assert_eq!(out.len(), rows * out_dim);
    #[cfg(target_arch = "x86_64")]
    if x86_avx2::is_supported() {
        unsafe {
            x86_avx2::matmul_f32_avx2(x, rows, weight, bias, out);
        }
        return;
    }
    scalar::matmul_f32_scalar(x, rows, weight, bias, out);
}

/// Const-generic single-pass online-softmax multi-head attention (`I0.4`),
/// instantiated for `HEAD_DIM = 32` (`BGE`) and `HEAD_DIM = 64` (`CLIP` & `VL-JEPA`).
///
/// Layout: `q`, `k`, `v`, and `out` are `[seq_len, num_heads * HEAD_DIM]`.
/// Zero `[seq_len, seq_len]` score matrix allocation!
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_cpu<const HEAD_DIM: usize>(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    valid_len: usize,
    causal: bool,
    out: &mut [f32],
) {
    let hidden = num_heads * HEAD_DIM;
    assert_eq!(q.len(), seq_len * hidden);
    assert_eq!(k.len(), seq_len * hidden);
    assert_eq!(v.len(), seq_len * hidden);
    assert_eq!(out.len(), seq_len * hidden);
    let active_len = valid_len.min(seq_len);
    if active_len == 0 {
        out.fill(0.0);
        return;
    }

    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();

    #[cfg(target_arch = "x86_64")]
    if x86_avx2::is_supported() {
        unsafe {
            flash_attention_cpu_inner_avx2::<HEAD_DIM>(
                q, k, v, seq_len, num_heads, active_len, causal, scale, out,
            );
        }
        return;
    }

    flash_attention_cpu_inner::<HEAD_DIM>(
        q, k, v, seq_len, num_heads, active_len, causal, scale, out,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn flash_attention_cpu_inner_avx2<const HEAD_DIM: usize>(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    active_len: usize,
    causal: bool,
    scale: f32,
    out: &mut [f32],
) {
    flash_attention_cpu_inner::<HEAD_DIM>(
        q, k, v, seq_len, num_heads, active_len, causal, scale, out,
    );
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn flash_attention_cpu_inner<const HEAD_DIM: usize>(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    active_len: usize,
    causal: bool,
    scale: f32,
    out: &mut [f32],
) {
    let hidden = num_heads * HEAD_DIM;
    for i in 0..active_len {
        let j_limit = if causal { i + 1 } else { active_len };
        let q_tok = &q[i * hidden..(i + 1) * hidden];
        let o_tok = &mut out[i * hidden..(i + 1) * hidden];

        for h in 0..num_heads {
            let h_off = h * HEAD_DIM;
            let q_h = &q_tok[h_off..h_off + HEAD_DIM];
            let mut acc = [0.0f32; HEAD_DIM];
            let mut m_i = f32::NEG_INFINITY;
            let mut l_i = 0.0f32;

            for j in 0..j_limit {
                let k_h = &k[j * hidden + h_off..j * hidden + h_off + HEAD_DIM];
                let v_h = &v[j * hidden + h_off..j * hidden + h_off + HEAD_DIM];

                let mut dot = 0.0f32;
                for d in 0..HEAD_DIM {
                    dot += q_h[d] * k_h[d];
                }
                let score = dot * scale;

                if score > m_i {
                    let alpha = (m_i - score).exp();
                    l_i = l_i * alpha + 1.0;
                    for d in 0..HEAD_DIM {
                        acc[d] = acc[d] * alpha + v_h[d];
                    }
                    m_i = score;
                } else {
                    let beta = (score - m_i).exp();
                    l_i += beta;
                    for d in 0..HEAD_DIM {
                        acc[d] += beta * v_h[d];
                    }
                }
            }

            let inv_l = if l_i > 0.0 { 1.0 / l_i } else { 0.0 };
            let o_h = &mut o_tok[h_off..h_off + HEAD_DIM];
            for d in 0..HEAD_DIM {
                o_h[d] = acc[d] * inv_l;
            }
        }
    }

    if active_len < seq_len {
        out[active_len * hidden..].fill(0.0);
    }
}

/// Row-wise LayerNorm (`y = (x - mean) / sqrt(var + eps) * weight + bias`).
pub fn layer_norm(x: &[f32], dim: usize, weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    assert_eq!(weight.len(), dim);
    assert_eq!(bias.len(), dim);
    assert_eq!(x.len(), out.len());
    assert_eq!(x.len() % dim, 0);
    let inv_dim = 1.0 / (dim as f32);

    for (row_in, row_out) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mut sum = 0.0f32;
        for &v in row_in {
            sum += v;
        }
        let mean = sum * inv_dim;

        let mut var_sum = 0.0f32;
        for &v in row_in {
            let d = v - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0 / (var_sum * inv_dim + eps).sqrt();

        for i in 0..dim {
            row_out[i] = (row_in[i] - mean) * inv_std * weight[i] + bias[i];
        }
    }
}

/// In-place residual + LayerNorm (`x = LayerNorm(x + residual)`).
pub fn add_and_layer_norm_inplace(
    x: &mut [f32],
    residual: &[f32],
    dim: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) {
    assert_eq!(x.len(), residual.len());
    assert_eq!(weight.len(), dim);
    assert_eq!(bias.len(), dim);
    let inv_dim = 1.0 / (dim as f32);

    for (row_x, row_r) in x.chunks_exact_mut(dim).zip(residual.chunks_exact(dim)) {
        let mut sum = 0.0f32;
        for i in 0..dim {
            let v = row_x[i] + row_r[i];
            row_x[i] = v;
            sum += v;
        }
        let mean = sum * inv_dim;
        let mut var_sum = 0.0f32;
        for &v in row_x.iter() {
            let d = v - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0 / (var_sum * inv_dim + eps).sqrt();
        for i in 0..dim {
            row_x[i] = (row_x[i] - mean) * inv_std * weight[i] + bias[i];
        }
    }
}

/// Row-wise RMSNorm (`y = x / sqrt(mean(x^2) + eps) * weight`, `I4` `VL-JEPA`).
pub fn rms_norm(x: &[f32], dim: usize, weight: &[f32], eps: f32, out: &mut [f32]) {
    assert_eq!(weight.len(), dim);
    assert_eq!(x.len(), out.len());
    assert_eq!(x.len() % dim, 0);
    let inv_dim = 1.0 / (dim as f32);

    for (row_in, row_out) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mut sq_sum = 0.0f32;
        for &v in row_in {
            sq_sum += v * v;
        }
        let inv_rms = 1.0 / (sq_sum * inv_dim + eps).sqrt();
        for i in 0..dim {
            row_out[i] = row_in[i] * inv_rms * weight[i];
        }
    }
}

/// High-precision `erf`-based exact `GELU` (`0.5 * x * (1 + erf(x / sqrt(2)))`, `< 1.5e-7` error).
/// Matches PyTorch / ONNX `Gelu` on `BAAI/bge-small-en-v1.5`.
#[inline]
pub fn gelu_erf_scalar(x: f32) -> f32 {
    const FRAC_1_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + erf_approx_f32(x * FRAC_1_SQRT_2))
}

#[inline]
fn erf_approx_f32(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 rational polynomial (`max |err| <= 1.5e-7`).
    let sign = x.signum();
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    sign * (1.0 - poly * (-a * a).exp())
}

pub fn gelu_erf_inplace(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        *v = gelu_erf_scalar(*v);
    }
}

/// OpenAI CLIP `QuickGELU` (`x * sigmoid(1.702 * x)`).
#[inline]
pub fn quick_gelu_scalar(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

pub fn quick_gelu_inplace(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        *v = quick_gelu_scalar(*v);
    }
}

/// Fused `SwiGLU` (`silu(gate) * up`, `I4` `VL-JEPA`).
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    assert_eq!(gate.len(), up.len());
    assert_eq!(gate.len(), out.len());
    for i in 0..gate.len() {
        let g = gate[i];
        let silu = g / (1.0 + (-g).exp());
        out[i] = silu * up[i];
    }
}

/// L2-normalize `v` in place using `fastembed`'s exact `v / (norm + 1e-12)` denominator (`MSG-017` §1).
pub fn l2_normalize_inplace(v: &mut [f32]) {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    let denom = norm + 1e-12;
    for x in v.iter_mut() {
        *x /= denom;
    }
}

// ---------------------------------------------------------------------------
// Zero-Reduction Constant-Scale (`127.0` / `1/127`) `(S^2)^C` W8A8 Kernels (`SP3`, `D21`)
// ---------------------------------------------------------------------------

/// Pack unit-sphere $(S^2)^C$ activations (`s_k in [-1, 1]`, `len % 32 == 0`) with compile-time
/// constant scale `127.0` (`0` horizontal `absmax` reductions, `0` divisions).
pub fn quantize_s2_q8(s_f32: &[f32], dst_i8: &mut [i8], dst_u8: &mut [u8]) {
    assert_eq!(s_f32.len() % Q8_BLOCK_SIZE, 0);
    assert_eq!(s_f32.len(), dst_i8.len());
    assert_eq!(s_f32.len(), dst_u8.len());

    #[cfg(target_arch = "x86_64")]
    if x86_avx2::is_supported() {
        unsafe { x86_avx2::quantize_s2_q8_avx2(s_f32, dst_i8, dst_u8) };
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if arm_neon::is_supported() {
        unsafe { arm_neon::quantize_s2_q8_neon(s_f32, dst_i8, dst_u8) };
        return;
    }

    scalar::quantize_s2_q8_scalar(s_f32, dst_i8, dst_u8);
}

/// Compute raw 32-element `i32` block dot products `[rows * out_dim * (in_dim / 32)]` on a
/// specific `SimdBackend` for `0 ULP` integer accumulator parity testing (`SP3`).
pub fn block_dots_s2_q8_i32_with_backend(
    backend: SimdBackend,
    rows: usize,
    act_s2: &[f32],
    weight: &Q8MatrixView<'_>,
    out_dots: &mut [i32],
) {
    assert_eq!(act_s2.len(), rows * weight.in_dim);
    let mut x_i8 = vec![0i8; act_s2.len()];
    let mut x_u8 = vec![128u8; act_s2.len()];
    scalar::quantize_s2_q8_scalar(act_s2, &mut x_i8, &mut x_u8);

    match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512Vnni if x86_avx512::is_supported() => unsafe {
            x86_avx512::block_dots_s2_q8_i32_avx512_vnni(rows, &x_u8, weight, out_dots);
        },
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma if x86_avx2::is_supported() => unsafe {
            x86_avx2::block_dots_s2_q8_i32_avx2(rows, &x_i8, weight, out_dots);
        },
        #[cfg(target_arch = "aarch64")]
        SimdBackend::ArmNeonDot if arm_neon::is_supported() => unsafe {
            arm_neon::block_dots_s2_q8_i32_neon(rows, &x_i8, weight, out_dots);
        },
        _ => scalar::block_dots_s2_q8_i32_scalar(rows, &x_i8, weight, out_dots),
    }
}

/// Dispatch pre-packed $(S^2)^C$ `W8A8` GEMV/GEMM (`rows x in_dim` against `[out_dim, in_dim]`)
/// with hoisted `1.0 / 127.0` scale on a specific `SimdBackend`.
pub fn matmul_s2_q8_packed_with_backend(
    backend: SimdBackend,
    rows: usize,
    x_i8: &[i8],
    x_u8: &[u8],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    assert_eq!(x_i8.len(), rows * weight.in_dim);
    assert_eq!(x_u8.len(), rows * weight.in_dim);
    assert_eq!(out.len(), rows * weight.out_dim);
    if let Some(b) = bias {
        assert_eq!(b.len(), weight.out_dim);
    }

    match backend {
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx512Vnni if x86_avx512::is_supported() => unsafe {
            x86_avx512::matmul_s2_q8_avx512_vnni(rows, x_u8, weight, bias, out);
        },
        #[cfg(target_arch = "x86_64")]
        SimdBackend::Avx2Fma if x86_avx2::is_supported() => unsafe {
            x86_avx2::matmul_s2_q8_avx2(rows, x_i8, weight, bias, out);
        },
        #[cfg(target_arch = "aarch64")]
        SimdBackend::ArmNeonDot if arm_neon::is_supported() => unsafe {
            arm_neon::matmul_s2_q8_neon(rows, x_i8, weight, bias, out);
        },
        _ => scalar::matmul_s2_q8_scalar(rows, x_i8, weight, bias, out),
    }
}

#[repr(align(64))]
struct AlignedI8Buf<const N: usize>([i8; N]);

#[repr(align(64))]
struct AlignedU8Buf<const N: usize>([u8; N]);

/// Zero-allocation single-row $(S^2)^C$ `W8A8` GEMV (`act_s2 [K] @ weight [N, K]^T + bias`) on a chosen `SimdBackend`.
pub fn gemv_s2_q8_with_backend(
    backend: SimdBackend,
    act_s2: &[f32],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    const MAX_STACK_K: usize = 1024;
    let k = weight.in_dim;
    assert_eq!(act_s2.len(), k);
    assert_eq!(k % Q8_BLOCK_SIZE, 0);

    if k <= MAX_STACK_K {
        let mut i8_buf = AlignedI8Buf([0i8; MAX_STACK_K]);
        let mut u8_buf = AlignedU8Buf([128u8; MAX_STACK_K]);
        quantize_s2_q8(act_s2, &mut i8_buf.0[..k], &mut u8_buf.0[..k]);
        matmul_s2_q8_packed_with_backend(
            backend,
            1,
            &i8_buf.0[..k],
            &u8_buf.0[..k],
            weight,
            bias,
            out,
        );
    } else {
        let mut i8_vec = vec![0i8; k];
        let mut u8_vec = vec![128u8; k];
        quantize_s2_q8(act_s2, &mut i8_vec, &mut u8_vec);
        matmul_s2_q8_packed_with_backend(backend, 1, &i8_vec, &u8_vec, weight, bias, out);
    }
}

/// Zero-allocation single-row $(S^2)^C$ `W8A8` GEMV using the active runtime SIMD backend.
#[inline]
pub fn gemv_s2_q8(
    act_s2: &[f32],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    gemv_s2_q8_with_backend(active_simd_backend(), act_s2, weight, bias, out);
}

/// Zero-allocation const-generic `L`-slot micro-batched $(S^2)^C$ `W8A8` GEMM
/// (`act_s2 [L, K] @ weight [N, K]^T + bias`, `RFC-KLM-03` `M0`–`M2`) reusing L1D-tiled `1x4`
/// weight rows across `L` slots (`L = 8`, `L = 16`, `L = 18`, etc.).
pub fn gemm_s2_q8_batch_with_backend<const L: usize>(
    backend: SimdBackend,
    act_s2: &[f32],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    const MAX_STACK_ELEMS: usize = 18 * 1024; // covers L <= 18, K <= 1024 with 0 heap allocs
    let k = weight.in_dim;
    let total = L * k;
    assert_eq!(act_s2.len(), total);
    assert_eq!(k % Q8_BLOCK_SIZE, 0);

    if total <= MAX_STACK_ELEMS {
        let mut i8_buf = AlignedI8Buf([0i8; MAX_STACK_ELEMS]);
        let mut u8_buf = AlignedU8Buf([128u8; MAX_STACK_ELEMS]);
        quantize_s2_q8(act_s2, &mut i8_buf.0[..total], &mut u8_buf.0[..total]);
        matmul_s2_q8_packed_with_backend(
            backend,
            L,
            &i8_buf.0[..total],
            &u8_buf.0[..total],
            weight,
            bias,
            out,
        );
    } else {
        let mut i8_vec = vec![0i8; total];
        let mut u8_vec = vec![128u8; total];
        quantize_s2_q8(act_s2, &mut i8_vec, &mut u8_vec);
        matmul_s2_q8_packed_with_backend(backend, L, &i8_vec, &u8_vec, weight, bias, out);
    }
}

/// Zero-allocation const-generic `L`-slot micro-batched $(S^2)^C$ `W8A8` GEMM using active runtime SIMD.
#[inline]
pub fn gemm_s2_q8_batch<const L: usize>(
    act_s2: &[f32],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    gemm_s2_q8_batch_with_backend::<L>(active_simd_backend(), act_s2, weight, bias, out);
}

/// Zero-allocation arbitrary-`rows` $(S^2)^C$ `W8A8` GEMM using caller-owned `i8`/`u8` scratch buffers
/// (e.g. `rows = 128` single-pass $K = 8 \times 16$-slot `Purkinje-WM` rollout, `MSG-049` §4).
#[allow(clippy::too_many_arguments)]
pub fn gemm_s2_q8_rows_with_backend(
    backend: SimdBackend,
    rows: usize,
    act_s2: &[f32],
    i8_scratch: &mut [i8],
    u8_scratch: &mut [u8],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let k = weight.in_dim;
    let total = rows * k;
    assert_eq!(act_s2.len(), total);
    assert_eq!(k % Q8_BLOCK_SIZE, 0);
    assert!(i8_scratch.len() >= total && u8_scratch.len() >= total);
    let i8_sl = &mut i8_scratch[..total];
    let u8_sl = &mut u8_scratch[..total];
    quantize_s2_q8(act_s2, i8_sl, u8_sl);
    matmul_s2_q8_packed_with_backend(backend, rows, i8_sl, u8_sl, weight, bias, out);
}

/// Zero-allocation arbitrary-`rows` $(S^2)^C$ `W8A8` GEMM on the active runtime SIMD backend.
#[inline]
pub fn gemm_s2_q8_rows(
    rows: usize,
    act_s2: &[f32],
    i8_scratch: &mut [i8],
    u8_scratch: &mut [u8],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    gemm_s2_q8_rows_with_backend(
        active_simd_backend(),
        rows,
        act_s2,
        i8_scratch,
        u8_scratch,
        weight,
        bias,
        out,
    );
}

/// Zero-allocation 16-slot micro-batched $(S^2)^C$ `W8A8` GEMM (`act_s2 [16, K] @ weight [N, K]^T + bias`,
/// `Spec 04a` §2) reusing L1D-tiled `1x4` weight rows across all 16 TRM canvas slots.
#[inline]
pub fn gemm_s2_q8_l16_with_backend(
    backend: SimdBackend,
    act_s2: &[f32],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    gemm_s2_q8_batch_with_backend::<16>(backend, act_s2, weight, bias, out);
}

/// Zero-allocation 16-slot micro-batched $(S^2)^C$ `W8A8` GEMM using the active runtime SIMD backend.
#[inline]
pub fn gemm_s2_q8_l16(
    act_s2: &[f32],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    gemm_s2_q8_batch::<16>(act_s2, weight, bias, out);
}
