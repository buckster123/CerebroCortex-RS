//! Differentiable `LinearBlock` ($Y = X W^\top + b$) with optional hardware-matched
//! `round_ties_even` straight-through fake-quantization (`CHARTER.md` `D24`, `RFC-KLM-02` §1.1 #1, `MSG-047` §4).

use cerebro_infer::Q8_BLOCK_SIZE;
use half::f16;

use crate::{
    backend::FoundryBackend,
    block::TrainableBlock,
    tensor::{FoundryRng, ParamGradSlice, TensorMut, TensorView},
};

/// Straight-through estimator (STE) quantization-aware training mode (`MSG-047` §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LinearQatMode {
    /// Full `f32` linear pass (`Y = X W^T + b`).
    #[default]
    None,
    /// Block-32 `Separated Q8_0` fake-quantization on both activations and weights (`round_ties_even`).
    Block32Q8,
    /// `(S^2)^C` constant-scale (`127.0` / `1/127`) activation + block-32 `Q8_0` weight STE (`round_ties_even`).
    S2Fixed127Q8,
}

#[derive(Clone, Debug)]
pub struct LinearCache {
    pub x_eff: Vec<f32>,
    pub w_eff: Vec<f32>,
    pub rows: usize,
}

#[derive(Clone, Debug)]
pub struct LinearBlock {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Row-major `[out_dim, in_dim]`.
    pub weight: Vec<f32>,
    /// Optional `[out_dim]`.
    pub bias: Option<Vec<f32>>,
    pub qat_mode: LinearQatMode,
}

impl LinearBlock {
    pub fn new_kaiming(
        in_dim: usize,
        out_dim: usize,
        has_bias: bool,
        rng: &mut FoundryRng,
    ) -> Self {
        let std_dev = (1.0 / (in_dim.max(1) as f32)).sqrt();
        let mut weight = vec![0.0f32; out_dim * in_dim];
        rng.fill_normal(&mut weight, std_dev);
        let bias = has_bias.then(|| vec![0.0f32; out_dim]);
        Self {
            in_dim,
            out_dim,
            weight,
            bias,
            qat_mode: LinearQatMode::None,
        }
    }

    pub fn with_qat_mode(mut self, qat_mode: LinearQatMode) -> Self {
        self.qat_mode = qat_mode;
        self
    }

    /// True iff this weight matrix satisfies `MSG-047` §2's `Muon` routing criterion (`min(rows, cols) >= 16`).
    #[inline]
    pub fn is_muon_eligible(&self) -> bool {
        self.out_dim.min(self.in_dim) >= 16
    }

    fn effective_weights_into(&self, dst: &mut Vec<f32>) {
        dst.resize(self.weight.len(), 0.0);
        dst.copy_from_slice(&self.weight);
        if self.qat_mode != LinearQatMode::None {
            fake_quantize_q8_weight_block32_in_place(dst, self.in_dim);
        }
    }

    fn effective_input_into(&self, x: &[f32], dst: &mut Vec<f32>) {
        dst.resize(x.len(), 0.0);
        dst.copy_from_slice(x);
        match self.qat_mode {
            LinearQatMode::None => {}
            LinearQatMode::Block32Q8 => fake_quantize_q8_block32_in_place(dst, self.in_dim),
            LinearQatMode::S2Fixed127Q8 => fake_quantize_s2_127_in_place(dst),
        }
    }
}

/// Hardware-exact `round_ties_even()` block-32 `Q8_0` weight STE with `F16` scale snapping
/// so QAT forward matches exported `.q8.safetensors` bit-for-bit (`MSG-047` §4).
pub fn fake_quantize_q8_weight_block32_in_place(buf: &mut [f32], row_width: usize) {
    for row in buf.chunks_exact_mut(row_width) {
        for blk in row.chunks_mut(Q8_BLOCK_SIZE) {
            let mut max_abs = 0.0f32;
            for &v in blk.iter() {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let scale = f16::from_f32(if max_abs > 1e-12 {
                max_abs / 127.0
            } else {
                0.0
            })
            .to_f32();
            if scale > 0.0 && scale.is_finite() {
                let inv = 1.0 / scale;
                for v in blk.iter_mut() {
                    let q = (*v * inv).round_ties_even().clamp(-127.0, 127.0);
                    *v = q * scale;
                }
            } else {
                blk.fill(0.0);
            }
        }
    }
}

/// Hardware-exact `VCVTPS2DQ` / `vcvtnq_s32_f32` `round_ties_even()` block-32 `Q8_0` activation STE (`MSG-047` §4).
pub fn fake_quantize_q8_block32_in_place(buf: &mut [f32], row_width: usize) {
    for row in buf.chunks_exact_mut(row_width) {
        for blk in row.chunks_mut(Q8_BLOCK_SIZE) {
            let mut max_abs = 0.0f32;
            for &v in blk.iter() {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs > 1e-12 {
                let scale = max_abs / 127.0;
                let inv = 1.0 / scale;
                for v in blk.iter_mut() {
                    let q = (*v * inv).round_ties_even().clamp(-127.0, 127.0);
                    *v = q * scale;
                }
            } else {
                blk.fill(0.0);
            }
        }
    }
}

/// Hardware-exact `round_ties_even()` fixed-`127.0` `(S^2)^C` activation STE (`MSG-047` §4).
pub fn fake_quantize_s2_127_in_place(buf: &mut [f32]) {
    const INV_127: f32 = 1.0 / 127.0;
    for v in buf.iter_mut() {
        let q = (*v * 127.0).round_ties_even().clamp(-127.0, 127.0);
        *v = q * INV_127;
    }
}

impl TrainableBlock for LinearBlock {
    type Cache = LinearCache;

    fn param_count(&self) -> usize {
        self.weight.len() + self.bias.as_ref().map_or(0, Vec::len)
    }

    fn read_params(&self, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.param_count());
        let wn = self.weight.len();
        dst[..wn].copy_from_slice(&self.weight);
        if let Some(ref b) = self.bias {
            dst[wn..].copy_from_slice(b);
        }
    }

    fn write_params(&mut self, src: &[f32]) {
        assert_eq!(src.len(), self.param_count());
        let wn = self.weight.len();
        self.weight.copy_from_slice(&src[..wn]);
        if let Some(ref mut b) = self.bias {
            b.copy_from_slice(&src[wn..]);
        }
    }

    fn new_cache(&self, max_rows: usize) -> Self::Cache {
        LinearCache {
            x_eff: Vec::with_capacity(max_rows * self.in_dim),
            w_eff: Vec::with_capacity(self.out_dim * self.in_dim),
            rows: 0,
        }
    }

    fn forward(
        &self,
        backend: &FoundryBackend,
        x: &TensorView<'_>,
        y: &mut TensorMut<'_>,
        cache: &mut Self::Cache,
    ) {
        assert_eq!(x.cols, self.in_dim);
        assert_eq!(y.rows, x.rows);
        assert_eq!(y.cols, self.out_dim);

        cache.rows = x.rows;
        self.effective_input_into(x.data, &mut cache.x_eff);
        self.effective_weights_into(&mut cache.w_eff);

        backend.gemm_nt(
            &cache.x_eff,
            &cache.w_eff,
            x.rows,
            self.out_dim,
            self.in_dim,
            0.0,
            y.data,
        );
        if let Some(ref b) = self.bias {
            for r in 0..y.rows {
                let row = y.row_mut(r);
                for j in 0..self.out_dim {
                    row[j] += b[j];
                }
            }
        }
    }

    fn forward_jvp(
        &self,
        backend: &FoundryBackend,
        x: &TensorView<'_>,
        dx: &TensorView<'_>,
        y: &mut TensorMut<'_>,
        dy: &mut TensorMut<'_>,
    ) {
        assert_eq!(x.cols, self.in_dim);
        assert_eq!(dx.rows, x.rows);
        assert_eq!(dx.cols, self.in_dim);
        assert_eq!(y.rows, x.rows);
        assert_eq!(y.cols, self.out_dim);
        assert_eq!(dy.rows, x.rows);
        assert_eq!(dy.cols, self.out_dim);

        let mut w_eff = Vec::new();
        self.effective_weights_into(&mut w_eff);
        let mut x_eff = Vec::new();
        self.effective_input_into(x.data, &mut x_eff);

        backend.gemm_nt(
            &x_eff,
            &w_eff,
            x.rows,
            self.out_dim,
            self.in_dim,
            0.0,
            y.data,
        );
        if let Some(ref b) = self.bias {
            for r in 0..y.rows {
                let row = y.row_mut(r);
                for j in 0..self.out_dim {
                    row[j] += b[j];
                }
            }
        }
        // Straight-through JVP (`dW = 0, db = 0`): `dY = dX @ W_eff^T`
        backend.gemm_nt(
            dx.data,
            &w_eff,
            x.rows,
            self.out_dim,
            self.in_dim,
            0.0,
            dy.data,
        );
    }

    fn backward(
        &self,
        backend: &FoundryBackend,
        dy: &TensorView<'_>,
        cache: &Self::Cache,
        grads: &mut ParamGradSlice<'_>,
        dx: &mut TensorMut<'_>,
    ) {
        assert_eq!(dy.rows, cache.rows);
        assert_eq!(dy.cols, self.out_dim);
        assert_eq!(dx.rows, cache.rows);
        assert_eq!(dx.cols, self.in_dim);
        assert_eq!(grads.len(), self.param_count());

        let wn = self.weight.len();
        // `dX = dY @ W_eff`
        backend.gemm_nn(
            dy.data,
            &cache.w_eff,
            cache.rows,
            self.out_dim,
            self.in_dim,
            0.0,
            dx.data,
        );
        // `dW += dY^T @ X_eff`
        backend.gemm_tn(
            dy.data,
            &cache.x_eff,
            cache.rows,
            self.out_dim,
            self.in_dim,
            1.0,
            &mut grads.grads[..wn],
        );
        if self.bias.is_some() {
            let db = &mut grads.grads[wn..wn + self.out_dim];
            for r in 0..dy.rows {
                let dy_row = dy.row(r);
                for j in 0..self.out_dim {
                    db[j] += dy_row[j];
                }
            }
        }
    }
}
