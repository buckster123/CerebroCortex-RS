//! Zen 5 `AVX512F + AVX512BW + AVX512VL + AVX512_VNNI + FMA` `VPDPBUSD` kernel (`I0.4`, `MSG-020` #2).
//!
//! Register-blocked `1x4` output-row tile processing `64` bytes (`2` `Q8_0` blocks) per iteration,
//! keeping lower (`block 2b`) and upper (`block 2b + 1`) 256-bit halves separate until per-block
//! scales `sx[b] * sw[r, b]` and `-128 * sum_w[r, b]` bias corrections are applied in 8-wide SIMD.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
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
        && std::arch::is_x86_feature_detected!("f16c")
        && std::arch::is_x86_feature_detected!("fma")
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub fn is_supported() -> bool {
    false
}

/// Fast 4x4 in-lane horizontal reduction of four `__m512i` `VPDPBUSD` outputs into
/// `[dot(r0,b0), dot(r1,b0), dot(r2,b0), dot(r3,b0) | dot(r0,b1), dot(r1,b1), dot(r2,b1), dot(r3,b1)]`
/// without slow cross-lane `_mm256_hadd_epi32`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
#[inline]
unsafe fn reduce_4x_zmm_block_pairs(d0: __m512i, d1: __m512i, d2: __m512i, d3: __m512i) -> __m256i {
    let s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(d0, d1), _mm512_unpackhi_epi32(d0, d1));
    let s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(d2, d3), _mm512_unpackhi_epi32(d2, d3));
    let lane_sums = _mm512_add_epi32(
        _mm512_unpacklo_epi64(s01, s23),
        _mm512_unpackhi_epi64(s01, s23),
    );
    let even = _mm256_set_m128i(
        _mm512_extracti32x4_epi32::<2>(lane_sums),
        _mm512_castsi512_si128(lane_sums),
    );
    let odd = _mm256_set_m128i(
        _mm512_extracti32x4_epi32::<3>(lane_sums),
        _mm512_extracti32x4_epi32::<1>(lane_sums),
    );
    _mm256_add_epi32(even, odd)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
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

    // Stack-cached pre-decoded weight scales (`VCVTPH2PS`) and `-128 * sum_w` bias vectors
    // for up to `in_dim = 4096` (`64` 64-byte block pairs); falls back to heap only for >4096.
    const STACK_PAIRS: usize = 64;
    let mut stack_sw = [_mm256_setzero_ps(); STACK_PAIRS];
    let mut stack_bias = [_mm256_setzero_si256(); STACK_PAIRS];
    let mut heap_sw = Vec::new();
    let mut heap_bias = Vec::new();
    if pairs > STACK_PAIRS {
        heap_sw.resize(pairs, _mm256_setzero_ps());
        heap_bias.resize(pairs, _mm256_setzero_si256());
    }

    // Outer M-tile (`M_TILE = 32` -> `32 * 768 = 24 KB <= 48 KB` Zen 5 L1D!) prevents
    // `m_rows >= 64` (e.g. `rows = 128` in `Purkinje-WM`) from evicting L1D on every `r` tile,
    // while preserving 0-ULP bit-identical outputs!
    const M_TILE: usize = 32;
    for m_base in (0..m_rows).step_by(M_TILE) {
        let m_end = (m_base + M_TILE).min(m_rows);
        let mut r = 0usize;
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

            let (w_sw_buf, w_bias_buf): (&mut [__m256], &mut [__m256i]) = if pairs <= STACK_PAIRS {
                (&mut stack_sw[..pairs], &mut stack_bias[..pairs])
            } else {
                (&mut heap_sw[..pairs], &mut heap_bias[..pairs])
            };

            for p in 0..pairs {
                let b0 = p * 2;
                let b1 = b0 + 1;
                let half_bits = _mm_setr_epi16(
                    sw0[b0].to_bits() as i16,
                    sw1[b0].to_bits() as i16,
                    sw2[b0].to_bits() as i16,
                    sw3[b0].to_bits() as i16,
                    sw0[b1].to_bits() as i16,
                    sw1[b1].to_bits() as i16,
                    sw2[b1].to_bits() as i16,
                    sw3[b1].to_bits() as i16,
                );
                w_sw_buf[p] = _mm256_cvtph_ps(half_bits);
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
                w_bias_buf[p] = _mm256_slli_epi32::<7>(sums_8);
            }

            let bias_vec = match bias {
                Some(b_slice) => _mm_loadu_ps(b_slice.as_ptr().add(r)),
                None => _mm_setzero_ps(),
            };

            let tail_meta = if has_tail_block {
                let bt = blocks - 1;
                Some((
                    bt,
                    [
                        sw0[bt].to_f32(),
                        sw1[bt].to_f32(),
                        sw2[bt].to_f32(),
                        sw3[bt].to_f32(),
                    ],
                    [
                        (sm0[bt] as i32) << 7,
                        (sm1[bt] as i32) << 7,
                        (sm2[bt] as i32) << 7,
                        (sm3[bt] as i32) << 7,
                    ],
                ))
            } else {
                None
            };

            for m in m_base..m_end {
                let u_ptr = q_in.x_u8.as_ptr().add(m * k_dim);
                let sx_row = &q_in.scales[m * blocks..(m + 1) * blocks];

                let mut acc_f32 = _mm256_setzero_ps();
                for p in 0..pairs {
                    let b0 = p * 2;
                    let byte_off = p * 64;

                    let u_vec = _mm512_loadu_si512(u_ptr.add(byte_off) as *const __m512i);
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

                    let dots_8 = reduce_4x_zmm_block_pairs(d0, d1, d2, d3);
                    let signed_dots_8 = _mm256_sub_epi32(dots_8, *w_bias_buf.get_unchecked(p));

                    let sx0 = *sx_row.get_unchecked(b0);
                    let sx1 = *sx_row.get_unchecked(b0 + 1);
                    let sx_8 = _mm256_set_m128(_mm_set1_ps(sx1), _mm_set1_ps(sx0));
                    let scales_8 = _mm256_mul_ps(sx_8, *w_sw_buf.get_unchecked(p));

                    acc_f32 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(signed_dots_8), scales_8, acc_f32);
                }

                let lo = _mm256_castps256_ps128(acc_f32);
                let hi = _mm256_extractf128_ps::<1>(acc_f32);
                let sum4 = _mm_add_ps(_mm_add_ps(lo, hi), bias_vec);

                let out_ptr = out.as_mut_ptr().add(m * n_cols + r);
                if let Some((bt, tail_sw, tail_bias)) = tail_meta {
                    let mut tmp = [0.0f32; 4];
                    _mm_storeu_ps(tmp.as_mut_ptr(), sum4);
                    let off = bt * Q8_BLOCK_SIZE;
                    let u_z = _mm512_zextsi256_si512(_mm256_loadu_si256(
                        u_ptr.add(off) as *const __m256i
                    ));
                    let sx_t = sx_row[bt];
                    for (lane, &w_ptr) in [w0, w1, w2, w3].iter().enumerate() {
                        let w_z = _mm512_zextsi256_si512(_mm256_loadu_si256(
                            w_ptr.add(off) as *const __m256i
                        ));
                        let d = _mm512_dpbusd_epi32(zero512, u_z, w_z);
                        let signed_dot =
                            hsum_epi32_avx2(_mm512_castsi512_si256(d)) - tail_bias[lane];
                        tmp[lane] += (signed_dot as f32) * (sx_t * tail_sw[lane]);
                    }
                    std::ptr::copy_nonoverlapping(tmp.as_ptr(), out_ptr, 4);
                } else {
                    _mm_storeu_ps(out_ptr, sum4);
                }
            }

            r += 4;
        }
    }

    // Remaining `0..3` output rows when `n_cols % 4 != 0`.
    let mut r = n_cols & !3;
    while r < n_cols {
        let w_ptr = weight.q8.as_ptr().add(r * k_dim);
        let sw_row = &weight.scales[r * blocks..(r + 1) * blocks];
        let sm_row = &weight.sums[r * blocks..(r + 1) * blocks];
        let bias_r = bias.map(|b| b[r]).unwrap_or(0.0);

        for m in 0..m_rows {
            let u_row = &q_in.x_u8[m * k_dim..(m + 1) * k_dim];
            let sx_row = &q_in.scales[m * blocks..(m + 1) * blocks];
            let mut acc = bias_r;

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
            out[m * n_cols + r] = acc;
        }
        r += 1;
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
pub(crate) unsafe fn block_dots_s2_q8_i32_avx512_vnni(
    rows: usize,
    x_u8: &[u8],
    weight: &Q8MatrixView<'_>,
    out_dots: &mut [i32],
) {
    let n_cols = weight.out_dim;
    let k_dim = weight.in_dim;
    let blocks = k_dim / Q8_BLOCK_SIZE;
    let zero512 = _mm512_setzero_si512();

    for m in 0..rows {
        let u_row = &x_u8[m * k_dim..(m + 1) * k_dim];
        for r in 0..n_cols {
            let w_ptr = weight.q8.as_ptr().add(r * k_dim);
            let sm_row = &weight.sums[r * blocks..(r + 1) * blocks];
            let dst_base = (m * n_cols + r) * blocks;
            for b in 0..blocks {
                let off = b * Q8_BLOCK_SIZE;
                let u_z = _mm512_zextsi256_si512(_mm256_loadu_si256(
                    u_row.as_ptr().add(off) as *const __m256i
                ));
                let w_z =
                    _mm512_zextsi256_si512(_mm256_loadu_si256(w_ptr.add(off) as *const __m256i));
                let d = _mm512_dpbusd_epi32(zero512, u_z, w_z);
                out_dots[dst_base + b] =
                    hsum_epi32_avx2(_mm512_castsi512_si256(d)) - ((sm_row[b] as i32) << 7);
            }
        }
    }
}

/// Zero-reduction constant-scale (`1.0 / 127.0` hoisted outside block loop) `AVX512_VNNI`
/// `VPDPBUSD` `1x4` L1D-tiled $(S^2)^C$ `W8A8` GEMV/GEMM (`SP3`, `D21`, `Spec 04` §2.1 & `Spec 04a` §2).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c,fma")]
pub(crate) unsafe fn matmul_s2_q8_avx512_vnni(
    rows: usize,
    x_u8: &[u8],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let n_cols = weight.out_dim;
    let k_dim = weight.in_dim;
    let blocks = k_dim / Q8_BLOCK_SIZE;
    let pairs = blocks / 2;
    let has_tail_block = (blocks % 2) == 1;
    let zero512 = _mm512_setzero_si512();
    let inv127_v = _mm_set1_ps(1.0 / 127.0);

    const STACK_PAIRS: usize = 64;
    let mut stack_sw = [_mm256_setzero_ps(); STACK_PAIRS];
    let mut stack_bias = [_mm256_setzero_si256(); STACK_PAIRS];
    let mut heap_sw = Vec::new();
    let mut heap_bias = Vec::new();
    if pairs > STACK_PAIRS {
        heap_sw.resize(pairs, _mm256_setzero_ps());
        heap_bias.resize(pairs, _mm256_setzero_si256());
    }

    const M_TILE: usize = 32;
    for m_base in (0..rows).step_by(M_TILE) {
        let m_end = (m_base + M_TILE).min(rows);
        let mut r = 0usize;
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

            let (w_sw_buf, w_bias_buf): (&mut [__m256], &mut [__m256i]) = if pairs <= STACK_PAIRS {
                (&mut stack_sw[..pairs], &mut stack_bias[..pairs])
            } else {
                (&mut heap_sw[..pairs], &mut heap_bias[..pairs])
            };

            for p in 0..pairs {
                let b0 = p * 2;
                let b1 = b0 + 1;
                let half_bits = _mm_setr_epi16(
                    sw0[b0].to_bits() as i16,
                    sw1[b0].to_bits() as i16,
                    sw2[b0].to_bits() as i16,
                    sw3[b0].to_bits() as i16,
                    sw0[b1].to_bits() as i16,
                    sw1[b1].to_bits() as i16,
                    sw2[b1].to_bits() as i16,
                    sw3[b1].to_bits() as i16,
                );
                w_sw_buf[p] = _mm256_cvtph_ps(half_bits);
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
                w_bias_buf[p] = _mm256_slli_epi32::<7>(sums_8);
            }

            let bias_vec = match bias {
                Some(b_slice) => _mm_loadu_ps(b_slice.as_ptr().add(r)),
                None => _mm_setzero_ps(),
            };

            let tail_meta = if has_tail_block {
                let bt = blocks - 1;
                Some((
                    bt,
                    [
                        sw0[bt].to_f32(),
                        sw1[bt].to_f32(),
                        sw2[bt].to_f32(),
                        sw3[bt].to_f32(),
                    ],
                    [
                        (sm0[bt] as i32) << 7,
                        (sm1[bt] as i32) << 7,
                        (sm2[bt] as i32) << 7,
                        (sm3[bt] as i32) << 7,
                    ],
                ))
            } else {
                None
            };

            for m in m_base..m_end {
                let u_ptr = x_u8.as_ptr().add(m * k_dim);
                let mut acc_f32 = _mm256_setzero_ps();

                for p in 0..pairs {
                    let byte_off = p * 64;
                    let u_vec = _mm512_loadu_si512(u_ptr.add(byte_off) as *const __m512i);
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

                    let dots_8 = reduce_4x_zmm_block_pairs(d0, d1, d2, d3);
                    let signed_dots_8 = _mm256_sub_epi32(dots_8, *w_bias_buf.get_unchecked(p));
                    acc_f32 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(signed_dots_8),
                        *w_sw_buf.get_unchecked(p),
                        acc_f32,
                    );
                }

                let lo = _mm256_castps256_ps128(acc_f32);
                let hi = _mm256_extractf128_ps::<1>(acc_f32);
                let mut unscaled4 = _mm_add_ps(lo, hi);

                if let Some((bt, tail_sw, tail_bias)) = tail_meta {
                    let mut tmp = [0.0f32; 4];
                    _mm_storeu_ps(tmp.as_mut_ptr(), unscaled4);
                    let off = bt * Q8_BLOCK_SIZE;
                    let u_z = _mm512_zextsi256_si512(_mm256_loadu_si256(
                        u_ptr.add(off) as *const __m256i
                    ));
                    for (lane, &w_ptr) in [w0, w1, w2, w3].iter().enumerate() {
                        let w_z = _mm512_zextsi256_si512(_mm256_loadu_si256(
                            w_ptr.add(off) as *const __m256i
                        ));
                        let d = _mm512_dpbusd_epi32(zero512, u_z, w_z);
                        let signed_dot =
                            hsum_epi32_avx2(_mm512_castsi512_si256(d)) - tail_bias[lane];
                        tmp[lane] += (signed_dot as f32) * tail_sw[lane];
                    }
                    unscaled4 = _mm_loadu_ps(tmp.as_ptr());
                }

                let res4 = _mm_fmadd_ps(unscaled4, inv127_v, bias_vec);
                _mm_storeu_ps(out.as_mut_ptr().add(m * n_cols + r), res4);
            }

            r += 4;
        }
    }

    let mut r = n_cols & !3;

    while r < n_cols {
        let w_ptr = weight.q8.as_ptr().add(r * k_dim);
        let sw_row = &weight.scales[r * blocks..(r + 1) * blocks];
        let sm_row = &weight.sums[r * blocks..(r + 1) * blocks];
        let bias_r = bias.map(|b| b[r]).unwrap_or(0.0);

        for m in 0..rows {
            let u_row = &x_u8[m * k_dim..(m + 1) * k_dim];
            let mut acc_unscaled = 0.0f32;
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
                acc_unscaled += (dot0 as f32) * sw_row[b0].to_f32();
                acc_unscaled += (dot1 as f32) * sw_row[b1].to_f32();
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
                acc_unscaled += (dot as f32) * sw_row[bt].to_f32();
            }
            out[m * n_cols + r] = acc_unscaled * (1.0 / 127.0) + bias_r;
        }
        r += 1;
    }
}
