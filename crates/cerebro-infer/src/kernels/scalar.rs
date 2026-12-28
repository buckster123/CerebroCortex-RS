//! Portable scalar reference kernels (`I0.4`).

use crate::{
    arena::QuantizedInput,
    pack::{F32MatrixView, Q8MatrixView, Q8_BLOCK_SIZE},
};

pub fn matmul_q8_scalar(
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

        for r in 0..n_cols {
            let w_row = &weight.q8[r * k_dim..(r + 1) * k_dim];
            let sw_row = &weight.scales[r * blocks..(r + 1) * blocks];
            let mut acc = bias.map(|b| b[r]).unwrap_or(0.0);

            for b in 0..blocks {
                let xb = &x_row[b * Q8_BLOCK_SIZE..(b + 1) * Q8_BLOCK_SIZE];
                let wb = &w_row[b * Q8_BLOCK_SIZE..(b + 1) * Q8_BLOCK_SIZE];
                let mut dot: i32 = 0;
                for j in 0..Q8_BLOCK_SIZE {
                    dot += (xb[j] as i32) * (wb[j] as i32);
                }
                acc += (dot as f32) * (sx_row[b] * sw_row[b].to_f32());
            }
            out_row[r] = acc;
        }
    }
}

pub fn matmul_f32_scalar(
    x: &[f32],
    rows: usize,
    weight: &F32MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let (out_dim, in_dim) = (weight.rows, weight.cols);
    for m in 0..rows {
        let x_row = &x[m * in_dim..(m + 1) * in_dim];
        let o_row = &mut out[m * out_dim..(m + 1) * out_dim];
        for r in 0..out_dim {
            let w_row = weight.row(r);
            let mut acc = bias.map(|b| b[r]).unwrap_or(0.0);
            for k in 0..in_dim {
                acc += x_row[k] * w_row[k];
            }
            o_row[r] = acc;
        }
    }
}

/// Constant activation inverse scale `1.0 / 127.0` for unit-sphere $(S^2)^C$ `W8A8` (`SP3`, `D21`).
pub const S2_Q8_ACT_SCALE: f32 = 127.0;
pub const S2_Q8_INV_SCALE: f32 = 1.0 / 127.0;

pub fn quantize_s2_q8_scalar(s_f32: &[f32], dst_i8: &mut [i8], dst_u8: &mut [u8]) {
    assert_eq!(s_f32.len(), dst_i8.len());
    assert_eq!(s_f32.len(), dst_u8.len());
    for i in 0..s_f32.len() {
        let q = (s_f32[i] * S2_Q8_ACT_SCALE)
            .round_ties_even()
            .clamp(-127.0, 127.0) as i8;
        dst_i8[i] = q;
        dst_u8[i] = (q as u8) ^ 0x80;
    }
}

/// Compute raw 32-element `i32` block dot products `[rows * out_dim * blocks]` for `0 ULP` parity checks.
pub fn block_dots_s2_q8_i32_scalar(
    rows: usize,
    x_i8: &[i8],
    weight: &Q8MatrixView<'_>,
    out_dots: &mut [i32],
) {
    let n_cols = weight.out_dim;
    let k_dim = weight.in_dim;
    let blocks = k_dim / Q8_BLOCK_SIZE;
    assert_eq!(x_i8.len(), rows * k_dim);
    assert_eq!(out_dots.len(), rows * n_cols * blocks);

    for m in 0..rows {
        let x_row = &x_i8[m * k_dim..(m + 1) * k_dim];
        for r in 0..n_cols {
            let w_row = &weight.q8[r * k_dim..(r + 1) * k_dim];
            let dst_base = (m * n_cols + r) * blocks;
            for b in 0..blocks {
                let xb = &x_row[b * Q8_BLOCK_SIZE..(b + 1) * Q8_BLOCK_SIZE];
                let wb = &w_row[b * Q8_BLOCK_SIZE..(b + 1) * Q8_BLOCK_SIZE];
                let mut dot: i32 = 0;
                for j in 0..Q8_BLOCK_SIZE {
                    dot += (xb[j] as i32) * (wb[j] as i32);
                }
                out_dots[dst_base + b] = dot;
            }
        }
    }
}

/// Portable scalar reference for fixed-scale $(S^2)^C$ `W8A8` GEMV/GEMM (`1.0 / 127.0` hoisted outside block loop).
pub fn matmul_s2_q8_scalar(
    rows: usize,
    x_i8: &[i8],
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let n_cols = weight.out_dim;
    let k_dim = weight.in_dim;
    let blocks = k_dim / Q8_BLOCK_SIZE;
    assert_eq!(x_i8.len(), rows * k_dim);
    assert_eq!(out.len(), rows * n_cols);

    for m in 0..rows {
        let x_row = &x_i8[m * k_dim..(m + 1) * k_dim];
        let out_row = &mut out[m * n_cols..(m + 1) * n_cols];
        for r in 0..n_cols {
            let w_row = &weight.q8[r * k_dim..(r + 1) * k_dim];
            let sw_row = &weight.scales[r * blocks..(r + 1) * blocks];
            let mut acc_unscaled = 0.0f32;
            for b in 0..blocks {
                let xb = &x_row[b * Q8_BLOCK_SIZE..(b + 1) * Q8_BLOCK_SIZE];
                let wb = &w_row[b * Q8_BLOCK_SIZE..(b + 1) * Q8_BLOCK_SIZE];
                let mut dot: i32 = 0;
                for j in 0..Q8_BLOCK_SIZE {
                    dot += (xb[j] as i32) * (wb[j] as i32);
                }
                acc_unscaled += (dot as f32) * sw_row[b].to_f32();
            }
            let bias_r = bias.map(|b| b[r]).unwrap_or(0.0);
            out_row[r] = acc_unscaled * S2_Q8_INV_SCALE + bias_r;
        }
    }
}
