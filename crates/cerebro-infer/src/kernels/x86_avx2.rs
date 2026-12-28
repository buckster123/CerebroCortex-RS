//! Overflow-free `AVX2 + FMA` `Q8_0` and `F32` GEMM fallback kernels (`I0.4`).
//!
//! Uses `_mm256_sign_epi8(x, x)` + `_mm256_sign_epi8(w, x)` so adjacent pairwise products in
//! `_mm256_maddubs_epi16` never exceed `2 * 127 * 127 = 32,258 < i16::MAX (32,767)`, guaranteeing
//! bit-exact integer dot-product agreement with `AVX512_VNNI` `VPDPBUSD` and `Scalar`.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use crate::{
    arena::QuantizedInput,
    pack::{F32MatrixView, Q8MatrixView, Q8_BLOCK_SIZE},
};

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn is_supported() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub fn is_supported() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot32_i8_avx2(ax: __m256i, x_raw: __m256i, w_ptr: *const i8, ones16: __m256i) -> __m256i {
    let w = _mm256_loadu_si256(w_ptr as *const __m256i);
    let sw = _mm256_sign_epi8(w, x_raw);
    let prod16 = _mm256_maddubs_epi16(ax, sw);
    _mm256_madd_epi16(prod16, ones16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matmul_q8_avx2(
    q_in: &QuantizedInput,
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let m_rows = q_in.rows;
    let n_cols = weight.out_dim;
    let k_dim = weight.in_dim;
    let blocks = k_dim / Q8_BLOCK_SIZE;
    let ones16 = _mm256_set1_epi16(1);

    for m in 0..m_rows {
        let x_row = &q_in.x_i8[m * k_dim..(m + 1) * k_dim];
        let sx_row = &q_in.scales[m * blocks..(m + 1) * blocks];
        let out_row = &mut out[m * n_cols..(m + 1) * n_cols];

        let mut r = 0usize;
        while r + 4 <= n_cols {
            let w0 = weight.q8.as_ptr().add(r * k_dim);
            let w1 = weight.q8.as_ptr().add((r + 1) * k_dim);
            let w2 = weight.q8.as_ptr().add((r + 2) * k_dim);
            let w3 = weight.q8.as_ptr().add((r + 3) * k_dim);

            let sw0 = &weight.scales[r * blocks..(r + 1) * blocks];
            let sw1 = &weight.scales[(r + 1) * blocks..(r + 2) * blocks];
            let sw2 = &weight.scales[(r + 2) * blocks..(r + 3) * blocks];
            let sw3 = &weight.scales[(r + 3) * blocks..(r + 4) * blocks];

            let mut acc4 = match bias {
                Some(b_slice) => _mm_loadu_ps(b_slice.as_ptr().add(r)),
                None => _mm_setzero_ps(),
            };

            for b in 0..blocks {
                let off = b * Q8_BLOCK_SIZE;
                let x_raw = _mm256_loadu_si256(x_row.as_ptr().add(off) as *const __m256i);
                let ax = _mm256_sign_epi8(x_raw, x_raw);

                let d0 = dot32_i8_avx2(ax, x_raw, w0.add(off), ones16);
                let d1 = dot32_i8_avx2(ax, x_raw, w1.add(off), ones16);
                let d2 = dot32_i8_avx2(ax, x_raw, w2.add(off), ones16);
                let d3 = dot32_i8_avx2(ax, x_raw, w3.add(off), ones16);

                // Fold each 8-lane `__m256i` to 4 lanes (`lo128 + hi128`), then 4x4 `hadd` to 4 `i32`s!
                let f0 = _mm_add_epi32(
                    _mm256_castsi256_si128(d0),
                    _mm256_extracti128_si256::<1>(d0),
                );
                let f1 = _mm_add_epi32(
                    _mm256_castsi256_si128(d1),
                    _mm256_extracti128_si256::<1>(d1),
                );
                let f2 = _mm_add_epi32(
                    _mm256_castsi256_si128(d2),
                    _mm256_extracti128_si256::<1>(d2),
                );
                let f3 = _mm_add_epi32(
                    _mm256_castsi256_si128(d3),
                    _mm256_extracti128_si256::<1>(d3),
                );

                let h01 = _mm_hadd_epi32(f0, f1);
                let h23 = _mm_hadd_epi32(f2, f3);
                let dots4 = _mm_hadd_epi32(h01, h23);

                let sx = sx_row[b];
                let sc4 = _mm_setr_ps(
                    sx * sw0[b].to_f32(),
                    sx * sw1[b].to_f32(),
                    sx * sw2[b].to_f32(),
                    sx * sw3[b].to_f32(),
                );
                acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), sc4, acc4);
            }

            _mm_storeu_ps(out_row.as_mut_ptr().add(r), acc4);
            r += 4;
        }

        while r < n_cols {
            let w_ptr = weight.q8.as_ptr().add(r * k_dim);
            let sw_row = &weight.scales[r * blocks..(r + 1) * blocks];
            let mut acc = bias.map(|b| b[r]).unwrap_or(0.0);

            for b in 0..blocks {
                let off = b * Q8_BLOCK_SIZE;
                let x_raw = _mm256_loadu_si256(x_row.as_ptr().add(off) as *const __m256i);
                let ax = _mm256_sign_epi8(x_raw, x_raw);
                let d = dot32_i8_avx2(ax, x_raw, w_ptr.add(off), ones16);
                let fold =
                    _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256::<1>(d));
                let s = _mm_add_epi32(fold, _mm_shuffle_epi32::<0b01_00_11_10>(fold));
                let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
                let dot = _mm_cvtsi128_si32(s);
                acc += (dot as f32) * (sx_row[b] * sw_row[b].to_f32());
            }
            out_row[r] = acc;
            r += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matmul_f32_avx2(
    x: &[f32],
    rows: usize,
    weight: &F32MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let (out_dim, in_dim) = (weight.rows, weight.cols);
    let chunks8 = in_dim / 8;

    for m in 0..rows {
        let x_row = &x[m * in_dim..(m + 1) * in_dim];
        let o_row = &mut out[m * out_dim..(m + 1) * out_dim];

        for r in 0..out_dim {
            let w_row = weight.row(r);
            let mut acc8 = _mm256_setzero_ps();
            for c in 0..chunks8 {
                let off = c * 8;
                let xv = _mm256_loadu_ps(x_row.as_ptr().add(off));
                let wv = _mm256_loadu_ps(w_row.as_ptr().add(off));
                acc8 = _mm256_fmadd_ps(xv, wv, acc8);
            }
            let lo = _mm256_castps256_ps128(acc8);
            let hi = _mm256_extractf128_ps::<1>(acc8);
            let s4 = _mm_add_ps(lo, hi);
            let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
            let s1 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
            let mut sum = _mm_cvtss_f32(s1);
            for k in (chunks8 * 8)..in_dim {
                sum += x_row[k] * w_row[k];
            }
            if let Some(b) = bias {
                sum += b[r];
            }
            o_row[r] = sum;
        }
    }
}

/// Zero-reduction constant-scale (`127.0`) `AVX2` activation packer for $(S^2)^C$ spinors (`SP3`, `D21`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn quantize_s2_q8_avx2(s_f32: &[f32], dst_i8: &mut [i8], dst_u8: &mut [u8]) {
    let scale_v = _mm256_set1_ps(127.0);
    let min_v = _mm256_set1_ps(-127.0);
    let max_v = _mm256_set1_ps(127.0);
    let xor_bias = _mm256_set1_epi8(-128);

    for (blk_idx, blk) in s_f32.as_chunks::<Q8_BLOCK_SIZE>().0.iter().enumerate() {
        let p = blk.as_ptr();
        let v0 = _mm256_loadu_ps(p);
        let v1 = _mm256_loadu_ps(p.add(8));
        let v2 = _mm256_loadu_ps(p.add(16));
        let v3 = _mm256_loadu_ps(p.add(24));

        let q0 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(v0, scale_v), min_v),
            max_v,
        ));
        let q1 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(v1, scale_v), min_v),
            max_v,
        ));
        let q2 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(v2, scale_v), min_v),
            max_v,
        ));
        let q3 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(_mm256_mul_ps(v3, scale_v), min_v),
            max_v,
        ));

        let p01 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(q0, q1));
        let p23 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(q2, q3));
        let packed_i8 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi16(p01, p23));
        let packed_u8 = _mm256_xor_si256(packed_i8, xor_bias);

        let base = blk_idx * Q8_BLOCK_SIZE;
        _mm256_storeu_si256(dst_i8.as_mut_ptr().add(base) as *mut __m256i, packed_i8);
        _mm256_storeu_si256(dst_u8.as_mut_ptr().add(base) as *mut __m256i, packed_u8);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn block_dots_s2_q8_i32_avx2(
    rows: usize,
    x_i8: &[i8],
    weight: &Q8MatrixView<'_>,
    out_dots: &mut [i32],
) {
    let n_cols = weight.out_dim;
    let k_dim = weight.in_dim;
    let blocks = k_dim / Q8_BLOCK_SIZE;
    let ones16 = _mm256_set1_epi16(1);

    for m in 0..rows {
        let x_row = &x_i8[m * k_dim..(m + 1) * k_dim];
        for r in 0..n_cols {
            let w_ptr = weight.q8.as_ptr().add(r * k_dim);
            let dst_base = (m * n_cols + r) * blocks;
            for b in 0..blocks {
                let off = b * Q8_BLOCK_SIZE;
                let x_raw = _mm256_loadu_si256(x_row.as_ptr().add(off) as *const __m256i);
                let ax = _mm256_sign_epi8(x_raw, x_raw);
                let d = dot32_i8_avx2(ax, x_raw, w_ptr.add(off), ones16);
                let fold =
                    _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256::<1>(d));
                let s = _mm_add_epi32(fold, _mm_shuffle_epi32::<0b01_00_11_10>(fold));
                let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
                out_dots[dst_base + b] = _mm_cvtsi128_si32(s);
            }
        }
    }
}

/// Saturation-safe outer-`r` `1x4` L1D-tiled `AVX2+FMA` $(S^2)^C$ `W8A8` GEMV/GEMM (`SP3`, `MSG-002` `PF-05`).
///
/// Uses unshifted signed `x_i8` with `_mm256_sign_epi8(x, x)` + `_mm256_sign_epi8(w, x)` so pairwise
/// products in `_mm256_maddubs_epi16` never exceed `2 * 127 * 127 = 32,258 <= i16::MAX` (never `+128`
/// `u8`, which would saturate `i16` at `-32,768`), and hoists `1.0 / 127.0` outside the block loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matmul_s2_q8_avx2(
    rows: usize,
    x_i8: &[i8],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    const MAX_STACK_BLOCKS: usize = 128;
    let n_cols = weight.out_dim;
    let k_dim = weight.in_dim;
    let blocks = k_dim / Q8_BLOCK_SIZE;
    let ones16 = _mm256_set1_epi16(1);
    let inv127_v = _mm_set1_ps(1.0 / 127.0);

    let mut sw_stack = [_mm_setzero_ps(); MAX_STACK_BLOCKS];
    let mut sw_heap = if blocks > MAX_STACK_BLOCKS {
        vec![_mm_setzero_ps(); blocks]
    } else {
        Vec::new()
    };
    let sw_buf: &mut [__m128] = if blocks > MAX_STACK_BLOCKS {
        &mut sw_heap[..blocks]
    } else {
        &mut sw_stack[..blocks]
    };

    let mut r = 0usize;
    while r + 4 <= n_cols {
        let w0 = weight.q8.as_ptr().add(r * k_dim);
        let w1 = weight.q8.as_ptr().add((r + 1) * k_dim);
        let w2 = weight.q8.as_ptr().add((r + 2) * k_dim);
        let w3 = weight.q8.as_ptr().add((r + 3) * k_dim);

        let sw0 = &weight.scales[r * blocks..(r + 1) * blocks];
        let sw1 = &weight.scales[(r + 1) * blocks..(r + 2) * blocks];
        let sw2 = &weight.scales[(r + 2) * blocks..(r + 3) * blocks];
        let sw3 = &weight.scales[(r + 3) * blocks..(r + 4) * blocks];
        for b in 0..blocks {
            sw_buf[b] = _mm_setr_ps(
                sw0[b].to_f32(),
                sw1[b].to_f32(),
                sw2[b].to_f32(),
                sw3[b].to_f32(),
            );
        }

        let bias_vec = match bias {
            Some(b_slice) => _mm_loadu_ps(b_slice.as_ptr().add(r)),
            None => _mm_setzero_ps(),
        };

        for m in 0..rows {
            let x_ptr = x_i8.as_ptr().add(m * k_dim);
            let mut acc4 = _mm_setzero_ps();

            for b in 0..blocks {
                let off = b * Q8_BLOCK_SIZE;
                let x_raw = _mm256_loadu_si256(x_ptr.add(off) as *const __m256i);
                let ax = _mm256_sign_epi8(x_raw, x_raw);

                let d0 = dot32_i8_avx2(ax, x_raw, w0.add(off), ones16);
                let d1 = dot32_i8_avx2(ax, x_raw, w1.add(off), ones16);
                let d2 = dot32_i8_avx2(ax, x_raw, w2.add(off), ones16);
                let d3 = dot32_i8_avx2(ax, x_raw, w3.add(off), ones16);

                let f0 = _mm_add_epi32(
                    _mm256_castsi256_si128(d0),
                    _mm256_extracti128_si256::<1>(d0),
                );
                let f1 = _mm_add_epi32(
                    _mm256_castsi256_si128(d1),
                    _mm256_extracti128_si256::<1>(d1),
                );
                let f2 = _mm_add_epi32(
                    _mm256_castsi256_si128(d2),
                    _mm256_extracti128_si256::<1>(d2),
                );
                let f3 = _mm_add_epi32(
                    _mm256_castsi256_si128(d3),
                    _mm256_extracti128_si256::<1>(d3),
                );

                let h01 = _mm_hadd_epi32(f0, f1);
                let h23 = _mm_hadd_epi32(f2, f3);
                let dots4 = _mm_hadd_epi32(h01, h23);

                acc4 = _mm_fmadd_ps(_mm_cvtepi32_ps(dots4), *sw_buf.get_unchecked(b), acc4);
            }

            let res4 = _mm_fmadd_ps(acc4, inv127_v, bias_vec);
            _mm_storeu_ps(out.as_mut_ptr().add(m * n_cols + r), res4);
        }
        r += 4;
    }

    while r < n_cols {
        let w_ptr = weight.q8.as_ptr().add(r * k_dim);
        let sw_row = &weight.scales[r * blocks..(r + 1) * blocks];
        let bias_r = bias.map(|b| b[r]).unwrap_or(0.0);

        for m in 0..rows {
            let x_ptr = x_i8.as_ptr().add(m * k_dim);
            let mut acc = 0.0f32;
            for (b, &sw_b) in sw_row.iter().enumerate() {
                let off = b * Q8_BLOCK_SIZE;
                let x_raw = _mm256_loadu_si256(x_ptr.add(off) as *const __m256i);
                let ax = _mm256_sign_epi8(x_raw, x_raw);
                let d = dot32_i8_avx2(ax, x_raw, w_ptr.add(off), ones16);
                let fold =
                    _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256::<1>(d));
                let s = _mm_add_epi32(fold, _mm_shuffle_epi32::<0b01_00_11_10>(fold));
                let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
                let dot = _mm_cvtsi128_si32(s);
                acc += (dot as f32) * sw_b.to_f32();
            }
            out[m * n_cols + r] = acc * (1.0 / 127.0) + bias_r;
        }
        r += 1;
    }
}
