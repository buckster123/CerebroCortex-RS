//! Differentiable `SwiGluBlock` (`y = silu(gate) * up`, `CHARTER.md` `D24`, `RFC-KLM-02` §1.1 #4).

use crate::{
    backend::FoundryBackend,
    block::TrainableBlock,
    tensor::{ParamGradSlice, TensorMut, TensorView},
};

#[derive(Clone, Debug)]
pub struct SwiGluCache {
    pub x_gate_up: Vec<f32>,
    pub rows: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct SwiGluBlock {
    pub ff_dim: usize,
}

impl SwiGluBlock {
    pub fn new(ff_dim: usize) -> Self {
        assert!(ff_dim > 0);
        Self { ff_dim }
    }
}

#[inline]
fn silu_and_deriv(g: f32) -> (f32, f32) {
    let gf = g as f64;
    let sig = 1.0 / (1.0 + (-gf).exp());
    let silu = gf * sig;
    let dsilu = sig * (1.0 + gf * (1.0 - sig));
    (silu as f32, dsilu as f32)
}

impl TrainableBlock for SwiGluBlock {
    type Cache = SwiGluCache;

    fn new_cache(&self, max_rows: usize) -> Self::Cache {
        SwiGluCache {
            x_gate_up: Vec::with_capacity(max_rows * 2 * self.ff_dim),
            rows: 0,
        }
    }

    fn forward(
        &self,
        _backend: &FoundryBackend,
        x: &TensorView<'_>,
        y: &mut TensorMut<'_>,
        cache: &mut Self::Cache,
    ) {
        assert_eq!(x.cols, 2 * self.ff_dim);
        assert_eq!(y.rows, x.rows);
        assert_eq!(y.cols, self.ff_dim);

        cache.rows = x.rows;
        cache.x_gate_up.resize(x.data.len(), 0.0);
        cache.x_gate_up.copy_from_slice(x.data);

        for r in 0..x.rows {
            let xr = x.row(r);
            let yr = y.row_mut(r);
            let (gate, up) = xr.split_at(self.ff_dim);
            for j in 0..self.ff_dim {
                let (silu, _) = silu_and_deriv(gate[j]);
                yr[j] = silu * up[j];
            }
        }
    }

    fn forward_jvp(
        &self,
        _backend: &FoundryBackend,
        x: &TensorView<'_>,
        dx: &TensorView<'_>,
        y: &mut TensorMut<'_>,
        dy: &mut TensorMut<'_>,
    ) {
        assert_eq!(x.cols, 2 * self.ff_dim);
        assert_eq!(dx.rows, x.rows);
        assert_eq!(dx.cols, 2 * self.ff_dim);
        assert_eq!(y.rows, x.rows);
        assert_eq!(dy.rows, x.rows);

        for r in 0..x.rows {
            let (gate, up) = x.row(r).split_at(self.ff_dim);
            let (dgate, dup) = dx.row(r).split_at(self.ff_dim);
            let yr = y.row_mut(r);
            let dyr = dy.row_mut(r);
            for j in 0..self.ff_dim {
                let (silu, dsilu) = silu_and_deriv(gate[j]);
                yr[j] = silu * up[j];
                dyr[j] = dsilu * up[j] * dgate[j] + silu * dup[j];
            }
        }
    }

    fn backward(
        &self,
        _backend: &FoundryBackend,
        dy: &TensorView<'_>,
        cache: &Self::Cache,
        grads: &mut ParamGradSlice<'_>,
        dx: &mut TensorMut<'_>,
    ) {
        assert_eq!(dy.rows, cache.rows);
        assert_eq!(dy.cols, self.ff_dim);
        assert_eq!(dx.rows, cache.rows);
        assert_eq!(dx.cols, 2 * self.ff_dim);
        assert!(grads.is_empty());

        for r in 0..cache.rows {
            let xr = &cache.x_gate_up[r * 2 * self.ff_dim..(r + 1) * 2 * self.ff_dim];
            let (gate, up) = xr.split_at(self.ff_dim);
            let dyr = dy.row(r);
            let (dgate, dup) = dx.row_mut(r).split_at_mut(self.ff_dim);
            for j in 0..self.ff_dim {
                let (silu, dsilu) = silu_and_deriv(gate[j]);
                dgate[j] = dyr[j] * up[j] * dsilu;
                dup[j] = dyr[j] * silu;
            }
        }
    }
}
