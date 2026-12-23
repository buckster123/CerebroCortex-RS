//! Zen 5 `AVX512F + AVX512BW + AVX512VL + AVX512_VNNI + FMA` `VPDPBUSD` kernel (`I0.4`, `MSG-020` #2).
//!
//! Register-blocked `1x4` output-row tile processing `64` bytes (`2` `Q8_0` blocks) per iteration,
//! keeping lower (`block 2b`) and upper (`block 2b + 1`) 256-bit halves separate until per-block
//! scales `sx[b] * sw[r, b]` and `-128 * sum_w[r, b]` bias corrections are applied in 8-wide SIMD.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::{
    arena::QuantizedInput,
    pack::{Q8MatrixView, Q8_BLOCK_SIZE},
};

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn is_supported() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vnni")
        && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub fn is_supported() -> bool {
    false
}

/// Collapse a 16-lane `__m512i` `VPDPBUSD` result into `[Q0 + Q1 | Q2 + Q3]` (`__m256i`),
/// where lower 128 bits hold 4 `i32` partial sums for `block 2b` and upper 128 bits hold
/// 4 `i32` partial sums for `block 2b + 1`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
#[inline]
unsafe fn fold_zmm_halves(acc: __m512i) -> __m256i {
    let q0 = _mm512_extracti32x4_epi32::<0>(acc);
    let q1 = _mm512_extracti32x4_epi32::<1>(acc);
    let q2 = _mm512_extracti32x4_epi32::<2>(acc);
    let q3 = _mm512_extracti32x4_epi32::<3>(acc);
    let even = _mm256_set_m128i(q2, q0);
    let odd = _mm256_set_m128i(q3, q1);
    _mm256_add_epi32(even, odd)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
pub(crate) unsafe fn matmul_q8_avx512_vnni(
    q_in: &QuantizedInput,
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let m_rows = q_in.rows;
    let n_cols = weight.out_dim;
    let k_dim = weight.in_dim;
    let blocks = k_dim / Q8_BLOCK_SIZE;
    let pairs = blocks / 2;
    let has_tail_block = (blocks % 2) == 1;
    let zero512 = _mm512_setzero_si512();

    for m in 0..m_rows {
        let u_row = &q_in.x_u8[m * k_dim..(m + 1) * k_dim];
        let sx_row = &q_in.scales[m * blocks..(m + 1) * blocks];
        let out_row = &mut out[m * n_cols..(m + 1) * n_cols];

        let mut r = 0usize;
        // 1x4 register-blocked output-row loop.
        while r + 4 <= n_cols {
            let r0 = r;
            let r1 = r + 1;
            let r2 = r + 2;
            let r3 = r + 3;

            let w0 = weight.q8.as_ptr().add(r0 * k_dim);
            let w1 = weight.q8.as_ptr().add(r1 * k_dim);
            let w2 = weight.q8.as_ptr().add(r2 * k_dim);
            let w3 = weight.q8.as_ptr().add(r3 * k_dim);

            let sw0 = &weight.scales[r0 * blocks..(r0 + 1) * blocks];
            let sw1 = &weight.scales[r1 * blocks..(r1 + 1) * blocks];
            let sw2 = &weight.scales[r2 * blocks..(r2 + 1) * blocks];
            let sw3 = &weight.scales[r3 * blocks..(r3 + 1) * blocks];

            let sm0 = &weight.sums[r0 * blocks..(r0 + 1) * blocks];
            let sm1 = &weight.sums[r1 * blocks..(r1 + 1) * blocks];
            let sm2 = &weight.sums[r2 * blocks..(r2 + 1) * blocks];
            let sm3 = &weight.sums[r3 * blocks..(r3 + 1) * blocks];

            // Lanes 0..3 accumulate even blocks (`2b`), lanes 4..7 accumulate odd blocks (`2b + 1`).
            let mut acc_f32 = _mm256_setzero_ps();

            for p in 0..pairs {
                let b0 = p * 2;
                let b1 = b0 + 1;
                let byte_off = p * 64;

                let u_vec = _mm512_loadu_si512(u_row.as_ptr().add(byte_off) as *const __m512i);
                let d0 = _mm512_dpbusd_epi32(
                    zero512,
                    u_vec,
                    _mm512_loadu_si512(w0.add(byte_off) as *const __m512i),
                );
                let d1 = _mm512_dpbusd_epi32(
                    zero512,
                    u_vec,
                    _mm512_loadu_si512(w1.add(byte_off) as *const __m512i),
                );
                let d2 = _mm512_dpbusd_epi32(
                    zero512,
                    u_vec,
                    _mm512_loadu_si512(w2.add(byte_off) as *const __m512i),
                );
                let d3 = _mm512_dpbusd_epi32(
                    zero512,
                    u_vec,
                    _mm512_loadu_si512(w3.add(byte_off) as *const __m512i),
                );

                let s0 = fold_zmm_halves(d0);
                let s1 = fold_zmm_halves(d1);
                let s2 = fold_zmm_halves(d2);
                let s3 = fold_zmm_halves(d3);

                let h01 = _mm256_hadd_epi32(s0, s1);
                let h23 = _mm256_hadd_epi32(s2, s3);
                // `[dot(r0,b0), dot(r1,b0), dot(r2,b0), dot(r3,b0) | dot(r0,b1), dot(r1,b1), dot(r2,b1), dot(r3,b1)]`
                let dots_8 = _mm256_hadd_epi32(h01, h23);

                let sums_8 = _mm256_setr_epi32(
                    sm0[b0] as i32,
                    sm1[b0] as i32,
                    sm2[b0] as i32,
                    sm3[b0] as i32,
                    sm0[b1] as i32,
                    sm1[b1] as i32,
                    sm2[b1] as i32,
                    sm3[b1] as i32,
                );
                let signed_dots_8 = _mm256_sub_epi32(dots_8, _mm256_slli_epi32::<7>(sums_8));

                let sx0 = sx_row[b0];
                let sx1 = sx_row[b1];
                let scales_8 = _mm256_setr_ps(
                    sx0 * sw0[b0].to_f32(),
                    sx0 * sw1[b0].to_f32(),
                    sx0 * sw2[b0].to_f32(),
                    sx0 * sw3[b0].to_f32(),
                    sx1 * sw0[b1].to_f32(),
                    sx1 * sw1[b1].to_f32(),
                    sx1 * sw2[b1].to_f32(),
                    sx1 * sw3[b1].to_f32(),
                );

                acc_f32 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(signed_dots_8), scales_8, acc_f32);
            }

            let lo = _mm256_castps256_ps128(acc_f32);
            let hi = _mm256_extractf128_ps::<1>(acc_f32);
            let mut sum4 = _mm_add_ps(lo, hi);

            if let Some(b_slice) = bias {
                let b_vec = _mm_loadu_ps(b_slice.as_ptr().add(r));
                sum4 = _mm_add_ps(sum4, b_vec);
            }

            let mut tmp = [0.0f32; 4];
            _mm_storeu_ps(tmp.as_mut_ptr(), sum4);

            // Odd trailing 32-byte block fallback (for synthetic `in_dim % 64 == 32` tests).
            if has_tail_block {
                let bt = blocks - 1;
                let off = bt * Q8_BLOCK_SIZE;
                let u_256 = _mm256_loadu_si256(u_row.as_ptr().add(off) as *const __m256i);
                let u_z = _mm512_zextsi256_si512(u_256);
                let sx_t = sx_row[bt];
                for (lane, (&w_ptr, (sw, sm))) in [w0, w1, w2, w3]
                    .iter()
                    .zip([(sw0, sm0), (sw1, sm1), (sw2, sm2), (sw3, sm3)])
                    .enumerate()
                {
                    let w_256 = _mm256_loadu_si256(w_ptr.add(off) as *const __m256i);
                    let d = _mm512_dpbusd_epi32(zero512, u_z, _mm512_zextsi256_si512(w_256));
                    let lo8 = _mm512_castsi512_si256(d);
                    let u_dot = hsum_epi32_avx2(lo8);
                    let signed_dot = u_dot - ((sm[bt] as i32) << 7);
                    tmp[lane] += (signed_dot as f32) * (sx_t * sw[bt].to_f32());
                }
            }

            out_row[r..r + 4].copy_from_slice(&tmp);
            r += 4;
        }

        // Remaining `0..3` output rows when `n_cols % 4 != 0`.
        while r < n_cols {
            let w_ptr = weight.q8.as_ptr().add(r * k_dim);
            let sw_row = &weight.scales[r * blocks..(r + 1) * blocks];
            let sm_row = &weight.sums[r * blocks..(r + 1) * blocks];
            let mut acc = bias.map(|b| b[r]).unwrap_or(0.0);

            for p in 0..pairs {
                let b0 = p * 2;
                let b1 = b0 + 1;
                let byte_off = p * 64;
                let u_vec = _mm512_loadu_si512(u_row.as_ptr().add(byte_off) as *const __m512i);
                let w_vec = _mm512_loadu_si512(w_ptr.add(byte_off) as *const __m512i);
                let d = _mm512_dpbusd_epi32(zero512, u_vec, w_vec);
                let lo8 = _mm512_castsi512_si256(d);
                let hi8 = _mm512_extracti32x8_epi32::<1>(d);
                let dot0 = hsum_epi32_avx2(lo8) - ((sm_row[b0] as i32) << 7);
                let dot1 = hsum_epi32_avx2(hi8) - ((sm_row[b1] as i32) << 7);
                acc += (dot0 as f32) * (sx_row[b0] * sw_row[b0].to_f32());
                acc += (dot1 as f32) * (sx_row[b1] * sw_row[b1].to_f32());
            }
            if has_tail_block {
                let bt = blocks - 1;
                let off = bt * Q8_BLOCK_SIZE;
                let u_z = _mm512_zextsi256_si512(_mm256_loadu_si256(
                    u_row.as_ptr().add(off) as *const __m256i
                ));
                let w_z =
                    _mm512_zextsi256_si512(_mm256_loadu_si256(w_ptr.add(off) as *const __m256i));
                let d = _mm512_dpbusd_epi32(zero512, u_z, w_z);
                let dot = hsum_epi32_avx2(_mm512_castsi512_si256(d)) - ((sm_row[bt] as i32) << 7);
                acc += (dot as f32) * (sx_row[bt] * sw_row[bt].to_f32());
            }
            out_row[r] = acc;
            r += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_epi32_avx2(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
    _mm_cvtsi128_si32(s)
}
