//! ARM64 `NEON` `Q8_0` GEMM kernel for Raspberry Pi 5 (`Cortex-A76`) & Apple Silicon (`I0.4`).

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
use crate::{
    arena::QuantizedInput,
    pack::{Q8MatrixView, Q8_BLOCK_SIZE},
};

#[cfg(target_arch = "aarch64")]
#[inline]
pub fn is_supported() -> bool {
    true // NEON is baseline mandatory on all `aarch64` targets.
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub fn is_supported() -> bool {
    false
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot32_i8_neon(x_ptr: *const i8, w_ptr: *const i8) -> i32 {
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

#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn matmul_q8_neon(
    q_in: &QuantizedInput,
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let m_rows = q_in.rows;
    let n_cols = weight.out_dim;
    let k_dim = weight.in_dim;
    let blocks = k_dim / Q8_BLOCK_SIZE;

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

            let mut a0 = bias.map(|b| b[r]).unwrap_or(0.0);
            let mut a1 = bias.map(|b| b[r + 1]).unwrap_or(0.0);
            let mut a2 = bias.map(|b| b[r + 2]).unwrap_or(0.0);
            let mut a3 = bias.map(|b| b[r + 3]).unwrap_or(0.0);

            for b in 0..blocks {
                let off = b * Q8_BLOCK_SIZE;
                let xp = x_row.as_ptr().add(off);
                let sx = sx_row[b];
                a0 += (dot32_i8_neon(xp, w0.add(off)) as f32) * (sx * sw0[b].to_f32());
                a1 += (dot32_i8_neon(xp, w1.add(off)) as f32) * (sx * sw1[b].to_f32());
                a2 += (dot32_i8_neon(xp, w2.add(off)) as f32) * (sx * sw2[b].to_f32());
                a3 += (dot32_i8_neon(xp, w3.add(off)) as f32) * (sx * sw3[b].to_f32());
            }

            out_row[r] = a0;
            out_row[r + 1] = a1;
            out_row[r + 2] = a2;
            out_row[r + 3] = a3;
            r += 4;
        }

        while r < n_cols {
            let wp = weight.q8.as_ptr().add(r * k_dim);
            let sw_row = &weight.scales[r * blocks..(r + 1) * blocks];
            let mut acc = bias.map(|b| b[r]).unwrap_or(0.0);
            for b in 0..blocks {
                let off = b * Q8_BLOCK_SIZE;
                acc += (dot32_i8_neon(x_row.as_ptr().add(off), wp.add(off)) as f32)
                    * (sx_row[b] * sw_row[b].to_f32());
            }
            out_row[r] = acc;
            r += 1;
        }
    }
}
