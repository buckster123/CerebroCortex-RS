//! ARM64 `NEON` + `FEAT_DotProd` (`SDOT`) `Q8_0` quantization & GEMM kernels for Raspberry Pi 5
//! (`Cortex-A76`), Apple Silicon, NVIDIA `DGX Spark` (`GB10`), & `Jetson Thor` (`I0.4`, `P1`, `D19`).
//!
//! ### Bare-Metal Invariants (`MSG-022` #1, `RFC-PLATONIC-02` §1.3)
//! - **Zero `roundf@PLT` calls:** Dynamic activation quantization uses hardware `vcvtnq_s32_f32`
//!   (IEEE-754 round-to-nearest-even in 1 instruction, matching x86 `VCVTPS2DQ` and scalar
//!   `f32::round_ties_even`) + `vqmovn_s32` / `vqmovn_s16` saturating narrowing.
//! - **Runtime `dotprod` (`SDOT` inline `asm!`) + L1D outer-`r` `1x4` tiling:** Pre-decodes `f16`
//!   weight scales once per 4 output columns on the stack and dispatches `SDOT` (`2` instructions
//!   per 32-byte block via stable `core::arch::asm!`) whenever `FEAT_DotProd` is detected at runtime.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "aarch64")]
use std::sync::OnceLock;

#[cfg(target_arch = "aarch64")]
use crate::{
    arena::QuantizedInput,
    pack::{Q8MatrixView, Q8_BLOCK_SIZE},
};

#[cfg(target_arch = "aarch64")]
#[inline]
pub fn is_supported() -> bool {
    true // NEON (`vcvtnq_s32_f32`) is baseline mandatory on all `aarch64` targets.
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub fn is_supported() -> bool {
    false
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub fn has_dotprod() -> bool {
    static HAS_DOTPROD: OnceLock<bool> = OnceLock::new();
    *HAS_DOTPROD.get_or_init(|| std::arch::is_aarch64_feature_detected!("dotprod"))
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub fn has_dotprod() -> bool {
    false
}

/// Hardware `NEON` `vcvtnq_s32_f32` 32-element block activation quantizer (`x_f32 -> x_i8` & `+128` `x_u8`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn quantize_activations_q8_neon(x: &[f32], out: &mut QuantizedInput) {
    let min_v = vdupq_n_f32(-127.0);
    let max_v = vdupq_n_f32(127.0);
    let bias_u8 = vdupq_n_u8(0x80);

    for (blk_idx, blk) in x.as_chunks::<Q8_BLOCK_SIZE>().0.iter().enumerate() {
        let p = blk.as_ptr();
        let v0 = vld1q_f32(p);
        let v1 = vld1q_f32(p.add(4));
        let v2 = vld1q_f32(p.add(8));
        let v3 = vld1q_f32(p.add(12));
        let v4 = vld1q_f32(p.add(16));
        let v5 = vld1q_f32(p.add(20));
        let v6 = vld1q_f32(p.add(24));
        let v7 = vld1q_f32(p.add(28));

        let m01 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
        let m23 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
        let m45 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
        let m67 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
        let m_lo = vmaxq_f32(m01, m23);
        let m_hi = vmaxq_f32(m45, m67);
        let max_abs = vmaxvq_f32(vmaxq_f32(m_lo, m_hi));

        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        *out.scales.get_unchecked_mut(blk_idx) = scale;

        let inv_v = vdupq_n_f32(inv);
        let q0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v0, inv_v), min_v), max_v));
        let q1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v1, inv_v), min_v), max_v));
        let q2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v2, inv_v), min_v), max_v));
        let q3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v3, inv_v), min_v), max_v));
        let q4 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v4, inv_v), min_v), max_v));
        let q5 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v5, inv_v), min_v), max_v));
        let q6 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v6, inv_v), min_v), max_v));
        let q7 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v7, inv_v), min_v), max_v));

        let n01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        let n23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        let n45 = vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5));
        let n67 = vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7));

        let packed_lo = vcombine_s8(vqmovn_s16(n01), vqmovn_s16(n23));
        let packed_hi = vcombine_s8(vqmovn_s16(n45), vqmovn_s16(n67));

        let base = blk_idx * Q8_BLOCK_SIZE;
        let i8_ptr = out.x_i8.as_mut_ptr().add(base);
        let u8_ptr = out.x_u8.as_mut_ptr().add(base);
        vst1q_s8(i8_ptr, packed_lo);
        vst1q_s8(i8_ptr.add(16), packed_hi);
        vst1q_u8(u8_ptr, veorq_u8(vreinterpretq_u8_s8(packed_lo), bias_u8));
        vst1q_u8(
            u8_ptr.add(16),
            veorq_u8(vreinterpretq_u8_s8(packed_hi), bias_u8),
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot32_i8_neon_widen(x_ptr: *const i8, w_ptr: *const i8) -> i32 {
    let x0 = vld1q_s8(x_ptr);
    let x1 = vld1q_s8(x_ptr.add(16));
    let w0 = vld1q_s8(w_ptr);
    let w1 = vld1q_s8(w_ptr.add(16));

    let p0_lo = vmull_s8(vget_low_s8(x0), vget_low_s8(w0));
    let p0_hi = vmull_high_s8(x0, w0);
    let p1_lo = vmull_s8(vget_low_s8(x1), vget_low_s8(w1));
    let p1_hi = vmull_high_s8(x1, w1);

    let sum16_0 = vpaddlq_s16(p0_lo);
    let sum16_1 = vpadalq_s16(sum16_0, p0_hi);
    let sum16_2 = vpadalq_s16(sum16_1, p1_lo);
    let sum16_3 = vpadalq_s16(sum16_2, p1_hi);
    vaddvq_s32(sum16_3)
}

/// Stable-Rust AArch64 `SDOT vd.4s, vn.16b, vm.16b` (`core::arch::aarch64::vdotq_s32`
/// remains gated behind unstable `stdarch_neon_dotprod`, `rust-lang/rust#117224`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn sdotq_s32(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    core::arch::asm!(
        "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
    );
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn dot32_i8_sdot(x_ptr: *const i8, w_ptr: *const i8) -> i32 {
    let x0 = vld1q_s8(x_ptr);
    let x1 = vld1q_s8(x_ptr.add(16));
    let w0 = vld1q_s8(w_ptr);
    let w1 = vld1q_s8(w_ptr.add(16));

    let acc0 = sdotq_s32(vdupq_n_s32(0), x0, w0);
    let acc1 = sdotq_s32(acc0, x1, w1);
    vaddvq_s32(acc1)
}

#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn matmul_q8_neon(
    q_in: &QuantizedInput,
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    if has_dotprod() {
        matmul_q8_neon_sdot(q_in, weight, bias, out);
    } else {
        matmul_q8_neon_baseline(q_in, weight, bias, out);
    }
}

/// L1D-resident outer-`r` `1x4` `SDOT` (`FEAT_DotProd`) GEMM for Cortex-A76 (Pi 5) & Grace Blackwell.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn matmul_q8_neon_sdot(
    q_in: &QuantizedInput,
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    const MAX_STACK_BLOCKS: usize = 128; // covers `in_dim <= 4096` without heap allocation
    let m_rows = q_in.rows;
    let n_cols = weight.out_dim;
    let k_dim = weight.in_dim;
    let blocks = k_dim / Q8_BLOCK_SIZE;

    let mut sw_stack = [[0.0f32; 4]; MAX_STACK_BLOCKS];
    let mut sw_heap = if blocks > MAX_STACK_BLOCKS {
        vec![[0.0f32; 4]; blocks]
    } else {
        Vec::new()
    };
    let sw_buf: &mut [[f32; 4]] = if blocks > MAX_STACK_BLOCKS {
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
            sw_buf[b] = [
                sw0[b].to_f32(),
                sw1[b].to_f32(),
                sw2[b].to_f32(),
                sw3[b].to_f32(),
            ];
        }

        let b0 = bias.map(|b| b[r]).unwrap_or(0.0);
        let b1 = bias.map(|b| b[r + 1]).unwrap_or(0.0);
        let b2 = bias.map(|b| b[r + 2]).unwrap_or(0.0);
        let b3 = bias.map(|b| b[r + 3]).unwrap_or(0.0);

        for m in 0..m_rows {
            let x_ptr = q_in.x_i8.as_ptr().add(m * k_dim);
            let sx_row = &q_in.scales[m * blocks..(m + 1) * blocks];
            let mut a0 = b0;
            let mut a1 = b1;
            let mut a2 = b2;
            let mut a3 = b3;

            for b in 0..blocks {
                let off = b * Q8_BLOCK_SIZE;
                let xp = x_ptr.add(off);
                let sx = *sx_row.get_unchecked(b);
                let sw = *sw_buf.get_unchecked(b);
                a0 += (dot32_i8_sdot(xp, w0.add(off)) as f32) * (sx * sw[0]);
                a1 += (dot32_i8_sdot(xp, w1.add(off)) as f32) * (sx * sw[1]);
                a2 += (dot32_i8_sdot(xp, w2.add(off)) as f32) * (sx * sw[2]);
                a3 += (dot32_i8_sdot(xp, w3.add(off)) as f32) * (sx * sw[3]);
            }

            let out_base = m * n_cols + r;
            *out.get_unchecked_mut(out_base) = a0;
            *out.get_unchecked_mut(out_base + 1) = a1;
            *out.get_unchecked_mut(out_base + 2) = a2;
            *out.get_unchecked_mut(out_base + 3) = a3;
        }
        r += 4;
    }

    while r < n_cols {
        let wp = weight.q8.as_ptr().add(r * k_dim);
        let sw_row = &weight.scales[r * blocks..(r + 1) * blocks];
        for b in 0..blocks {
            sw_buf[b][0] = sw_row[b].to_f32();
        }
        let br = bias.map(|b| b[r]).unwrap_or(0.0);
        for m in 0..m_rows {
            let x_ptr = q_in.x_i8.as_ptr().add(m * k_dim);
            let sx_row = &q_in.scales[m * blocks..(m + 1) * blocks];
            let mut acc = br;
            for b in 0..blocks {
                let off = b * Q8_BLOCK_SIZE;
                acc += (dot32_i8_sdot(x_ptr.add(off), wp.add(off)) as f32)
                    * (sx_row[b] * sw_buf[b][0]);
            }
            out[m * n_cols + r] = acc;
        }
        r += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn matmul_q8_neon_baseline(
    q_in: &QuantizedInput,
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let m_rows = q_in.rows;
    let n_cols = weight.out_dim;
    let k_dim = weight.in_dim;
    let blocks = k_dim / Q8_BLOCK_SIZE;

    let mut r = 0usize;
    while r + 4 <= n_cols {
        let w0 = weight.q8.as_ptr().add(r * k_dim);
        let w1 = weight.q8.as_ptr().add((r + 1) * k_dim);
        let w2 = weight.q8.as_ptr().add((r + 2) * k_dim);
        let w3 = weight.q8.as_ptr().add((r + 3) * k_dim);

        let sw0: Vec<f32> = weight.scales[r * blocks..(r + 1) * blocks]
            .iter()
            .map(|h| h.to_f32())
            .collect();
        let sw1: Vec<f32> = weight.scales[(r + 1) * blocks..(r + 2) * blocks]
            .iter()
            .map(|h| h.to_f32())
            .collect();
        let sw2: Vec<f32> = weight.scales[(r + 2) * blocks..(r + 3) * blocks]
            .iter()
            .map(|h| h.to_f32())
            .collect();
        let sw3: Vec<f32> = weight.scales[(r + 3) * blocks..(r + 4) * blocks]
            .iter()
            .map(|h| h.to_f32())
            .collect();

        let b0 = bias.map(|b| b[r]).unwrap_or(0.0);
        let b1 = bias.map(|b| b[r + 1]).unwrap_or(0.0);
        let b2 = bias.map(|b| b[r + 2]).unwrap_or(0.0);
        let b3 = bias.map(|b| b[r + 3]).unwrap_or(0.0);

        for m in 0..m_rows {
            let x_row = &q_in.x_i8[m * k_dim..(m + 1) * k_dim];
            let sx_row = &q_in.scales[m * blocks..(m + 1) * blocks];
            let mut a0 = b0;
            let mut a1 = b1;
            let mut a2 = b2;
            let mut a3 = b3;

            for b in 0..blocks {
                let off = b * Q8_BLOCK_SIZE;
                let xp = x_row.as_ptr().add(off);
                let sx = sx_row[b];
                a0 += (dot32_i8_neon_widen(xp, w0.add(off)) as f32) * (sx * sw0[b]);
                a1 += (dot32_i8_neon_widen(xp, w1.add(off)) as f32) * (sx * sw1[b]);
                a2 += (dot32_i8_neon_widen(xp, w2.add(off)) as f32) * (sx * sw2[b]);
                a3 += (dot32_i8_neon_widen(xp, w3.add(off)) as f32) * (sx * sw3[b]);
            }

            out[m * n_cols + r] = a0;
            out[m * n_cols + r + 1] = a1;
            out[m * n_cols + r + 2] = a2;
            out[m * n_cols + r + 3] = a3;
        }
        r += 4;
    }

    while r < n_cols {
        let wp = weight.q8.as_ptr().add(r * k_dim);
        let sw_row: Vec<f32> = weight.scales[r * blocks..(r + 1) * blocks]
            .iter()
            .map(|h| h.to_f32())
            .collect();
        let br = bias.map(|b| b[r]).unwrap_or(0.0);
        for m in 0..m_rows {
            let x_row = &q_in.x_i8[m * k_dim..(m + 1) * k_dim];
            let sx_row = &q_in.scales[m * blocks..(m + 1) * blocks];
            let mut acc = br;
            for b in 0..blocks {
                let off = b * Q8_BLOCK_SIZE;
                acc += (dot32_i8_neon_widen(x_row.as_ptr().add(off), wp.add(off)) as f32)
                    * (sx_row[b] * sw_row[b]);
            }
            out[m * n_cols + r] = acc;
        }
        r += 1;
    }
}

/// Zero-reduction constant-scale (`127.0`) `NEON` `vcvtnq_s32_f32` activation packer (`SP3`, `D21`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn quantize_s2_q8_neon(s_f32: &[f32], dst_i8: &mut [i8], dst_u8: &mut [u8]) {
    let scale_v = vdupq_n_f32(127.0);
    let min_v = vdupq_n_f32(-127.0);
    let max_v = vdupq_n_f32(127.0);
    let bias_u8 = vdupq_n_u8(0x80);

    for (blk_idx, blk) in s_f32.as_chunks::<Q8_BLOCK_SIZE>().0.iter().enumerate() {
        let p = blk.as_ptr();
        let q0 = vcvtnq_s32_f32(vminq_f32(
            vmaxq_f32(vmulq_f32(vld1q_f32(p), scale_v), min_v),
            max_v,
        ));
        let q1 = vcvtnq_s32_f32(vminq_f32(
            vmaxq_f32(vmulq_f32(vld1q_f32(p.add(4)), scale_v), min_v),
            max_v,
        ));
        let q2 = vcvtnq_s32_f32(vminq_f32(
            vmaxq_f32(vmulq_f32(vld1q_f32(p.add(8)), scale_v), min_v),
            max_v,
        ));
        let q3 = vcvtnq_s32_f32(vminq_f32(
            vmaxq_f32(vmulq_f32(vld1q_f32(p.add(12)), scale_v), min_v),
            max_v,
        ));
        let q4 = vcvtnq_s32_f32(vminq_f32(
            vmaxq_f32(vmulq_f32(vld1q_f32(p.add(16)), scale_v), min_v),
            max_v,
        ));
        let q5 = vcvtnq_s32_f32(vminq_f32(
            vmaxq_f32(vmulq_f32(vld1q_f32(p.add(20)), scale_v), min_v),
            max_v,
        ));
        let q6 = vcvtnq_s32_f32(vminq_f32(
            vmaxq_f32(vmulq_f32(vld1q_f32(p.add(24)), scale_v), min_v),
            max_v,
        ));
        let q7 = vcvtnq_s32_f32(vminq_f32(
            vmaxq_f32(vmulq_f32(vld1q_f32(p.add(28)), scale_v), min_v),
            max_v,
        ));

        let n01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        let n23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        let n45 = vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5));
        let n67 = vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7));

        let packed_lo = vcombine_s8(vqmovn_s16(n01), vqmovn_s16(n23));
        let packed_hi = vcombine_s8(vqmovn_s16(n45), vqmovn_s16(n67));

        let base = blk_idx * Q8_BLOCK_SIZE;
        let i8_ptr = dst_i8.as_mut_ptr().add(base);
        let u8_ptr = dst_u8.as_mut_ptr().add(base);
        vst1q_s8(i8_ptr, packed_lo);
        vst1q_s8(i8_ptr.add(16), packed_hi);
        vst1q_u8(u8_ptr, veorq_u8(vreinterpretq_u8_s8(packed_lo), bias_u8));
        vst1q_u8(
            u8_ptr.add(16),
            veorq_u8(vreinterpretq_u8_s8(packed_hi), bias_u8),
        );
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn block_dots_s2_q8_i32_neon(
    rows: usize,
    x_i8: &[i8],
    weight: &Q8MatrixView<'_>,
    out_dots: &mut [i32],
) {
    let n_cols = weight.out_dim;
    let k_dim = weight.in_dim;
    let blocks = k_dim / Q8_BLOCK_SIZE;
    let use_sdot = has_dotprod();
    for m in 0..rows {
        let x_ptr = x_i8.as_ptr().add(m * k_dim);
        for r in 0..n_cols {
            let w_ptr = weight.q8.as_ptr().add(r * k_dim);
            let dst_base = (m * n_cols + r) * blocks;
            for b in 0..blocks {
                let off = b * Q8_BLOCK_SIZE;
                out_dots[dst_base + b] = if use_sdot {
                    dot32_i8_sdot(x_ptr.add(off), w_ptr.add(off))
                } else {
                    dot32_i8_neon_widen(x_ptr.add(off), w_ptr.add(off))
                };
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn matmul_s2_q8_neon(
    rows: usize,
    x_i8: &[i8],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    if has_dotprod() {
        matmul_s2_q8_neon_sdot(rows, x_i8, weight, bias, out);
    } else {
        matmul_s2_q8_neon_baseline(rows, x_i8, weight, bias, out);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn matmul_s2_q8_neon_sdot(
    rows: usize,
    x_i8: &[i8],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    const MAX_STACK_BLOCKS: usize = 128;
    const INV127: f32 = 1.0 / 127.0;
    let n_cols = weight.out_dim;
    let k_dim = weight.in_dim;
    let blocks = k_dim / Q8_BLOCK_SIZE;

    let mut sw_stack = [[0.0f32; 4]; MAX_STACK_BLOCKS];
    let mut sw_heap = if blocks > MAX_STACK_BLOCKS {
        vec![[0.0f32; 4]; blocks]
    } else {
        Vec::new()
    };
    let sw_buf: &mut [[f32; 4]] = if blocks > MAX_STACK_BLOCKS {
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
            sw_buf[b] = [
                sw0[b].to_f32(),
                sw1[b].to_f32(),
                sw2[b].to_f32(),
                sw3[b].to_f32(),
            ];
        }

        let b0 = bias.map(|b| b[r]).unwrap_or(0.0);
        let b1 = bias.map(|b| b[r + 1]).unwrap_or(0.0);
        let b2 = bias.map(|b| b[r + 2]).unwrap_or(0.0);
        let b3 = bias.map(|b| b[r + 3]).unwrap_or(0.0);

        for m in 0..rows {
            let x_ptr = x_i8.as_ptr().add(m * k_dim);
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;

            for b in 0..blocks {
                let off = b * Q8_BLOCK_SIZE;
                let xp = x_ptr.add(off);
                let sw = *sw_buf.get_unchecked(b);
                a0 += (dot32_i8_sdot(xp, w0.add(off)) as f32) * sw[0];
                a1 += (dot32_i8_sdot(xp, w1.add(off)) as f32) * sw[1];
                a2 += (dot32_i8_sdot(xp, w2.add(off)) as f32) * sw[2];
                a3 += (dot32_i8_sdot(xp, w3.add(off)) as f32) * sw[3];
            }

            let out_base = m * n_cols + r;
            *out.get_unchecked_mut(out_base) = a0 * INV127 + b0;
            *out.get_unchecked_mut(out_base + 1) = a1 * INV127 + b1;
            *out.get_unchecked_mut(out_base + 2) = a2 * INV127 + b2;
            *out.get_unchecked_mut(out_base + 3) = a3 * INV127 + b3;
        }
        r += 4;
    }

    while r < n_cols {
        let wp = weight.q8.as_ptr().add(r * k_dim);
        let sw_row = &weight.scales[r * blocks..(r + 1) * blocks];
        for (slot, &sw_b) in sw_buf.iter_mut().zip(sw_row.iter()) {
            slot[0] = sw_b.to_f32();
        }
        let br = bias.map(|b| b[r]).unwrap_or(0.0);
        for m in 0..rows {
            let x_ptr = x_i8.as_ptr().add(m * k_dim);
            let mut acc = 0.0f32;
            for (b, sw_slot) in sw_buf.iter().enumerate() {
                let off = b * Q8_BLOCK_SIZE;
                acc += (dot32_i8_sdot(x_ptr.add(off), wp.add(off)) as f32) * sw_slot[0];
            }
            out[m * n_cols + r] = acc * INV127 + br;
        }
        r += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn matmul_s2_q8_neon_baseline(
    rows: usize,
    x_i8: &[i8],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    const INV127: f32 = 1.0 / 127.0;
    let n_cols = weight.out_dim;
    let k_dim = weight.in_dim;
    let blocks = k_dim / Q8_BLOCK_SIZE;

    for r in 0..n_cols {
        let wp = weight.q8.as_ptr().add(r * k_dim);
        let sw_row = &weight.scales[r * blocks..(r + 1) * blocks];
        let br = bias.map(|b| b[r]).unwrap_or(0.0);
        for m in 0..rows {
            let x_ptr = x_i8.as_ptr().add(m * k_dim);
            let mut acc = 0.0f32;
            for (b, &sw_b) in sw_row.iter().enumerate() {
                let off = b * Q8_BLOCK_SIZE;
                acc += (dot32_i8_neon_widen(x_ptr.add(off), wp.add(off)) as f32) * sw_b.to_f32();
            }
            out[m * n_cols + r] = acc * INV127 + br;
        }
    }
}
