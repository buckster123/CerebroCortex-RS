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
