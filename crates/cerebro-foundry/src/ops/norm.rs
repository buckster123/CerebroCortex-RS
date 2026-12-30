//! Differentiable `RmsNormBlock` & smooth-$\epsilon^2$ `S2TripletNormBlock` (`(S^2)^C` product sphere,
//! `CHARTER.md` `D24`, `RFC-KLM-02` §1.1 #2, `MSG-047` §1).

use crate::{
    backend::FoundryBackend,
    block::TrainableBlock,
    tensor::{ParamGradSlice, TensorMut, TensorView},
};

#[derive(Clone, Debug)]
pub struct RmsNormCache {
    pub x_hat: Vec<f32>,
    pub inv_rms: Vec<f32>,
    pub rows: usize,
}

#[derive(Clone, Debug)]
pub struct RmsNormBlock {
    pub dim: usize,
    pub eps: f32,
    pub weight: Vec<f32>,
}

impl RmsNormBlock {
    pub fn new(dim: usize, eps: f32) -> Self {
        Self {
            dim,
            eps,
            weight: vec![1.0f32; dim],
        }
    }
}

impl TrainableBlock for RmsNormBlock {
    type Cache = RmsNormCache;

    fn param_count(&self) -> usize {
        self.dim
    }

    fn read_params(&self, dst: &mut [f32]) {
        dst.copy_from_slice(&self.weight);
    }

    fn write_params(&mut self, src: &[f32]) {
        self.weight.copy_from_slice(src);
    }

    fn new_cache(&self, max_rows: usize) -> Self::Cache {
        RmsNormCache {
            x_hat: Vec::with_capacity(max_rows * self.dim),
            inv_rms: Vec::with_capacity(max_rows),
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
        assert_eq!(x.cols, self.dim);
        assert_eq!(y.rows, x.rows);
        assert_eq!(y.cols, self.dim);

        cache.rows = x.rows;
        cache.x_hat.resize(x.rows * self.dim, 0.0);
        cache.inv_rms.resize(x.rows, 0.0);

        let inv_d = 1.0 / (self.dim as f64);
        for r in 0..x.rows {
            let xr = x.row(r);
            let yr = y.row_mut(r);
            let xh = &mut cache.x_hat[r * self.dim..(r + 1) * self.dim];
            let mut sq = 0.0f64;
            for &v in xr {
                let vf = v as f64;
                sq += vf * vf;
            }
            let rho = (1.0 / (sq * inv_d + (self.eps as f64)).sqrt()) as f32;
            cache.inv_rms[r] = rho;
            for i in 0..self.dim {
                let h = xr[i] * rho;
                xh[i] = h;
                yr[i] = h * self.weight[i];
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
        assert_eq!(x.cols, self.dim);
        assert_eq!(dx.rows, x.rows);
        assert_eq!(dx.cols, self.dim);
        assert_eq!(y.rows, x.rows);
        assert_eq!(dy.rows, x.rows);

        let inv_d = 1.0 / (self.dim as f64);
        for r in 0..x.rows {
            let xr = x.row(r);
            let dxr = dx.row(r);
            let yr = y.row_mut(r);
            let dyr = dy.row_mut(r);

            let mut sq = 0.0f64;
            for &v in xr {
                let vf = v as f64;
                sq += vf * vf;
            }
            let rho = 1.0 / (sq * inv_d + (self.eps as f64)).sqrt();
            let mut xhat_dot_dx = 0.0f64;
            for i in 0..self.dim {
                let xh = (xr[i] as f64) * rho;
                xhat_dot_dx += xh * (dxr[i] as f64);
                yr[i] = (xh as f32) * self.weight[i];
            }
            let proj_scale = xhat_dot_dx * inv_d;
            for i in 0..self.dim {
                let xh = (xr[i] as f64) * rho;
                let dxh = rho * ((dxr[i] as f64) - xh * proj_scale);
                dyr[i] = (dxh as f32) * self.weight[i];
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
        assert_eq!(dy.cols, self.dim);
        assert_eq!(dx.rows, cache.rows);
        assert_eq!(dx.cols, self.dim);
        assert_eq!(grads.len(), self.dim);

        let inv_d = 1.0 / (self.dim as f64);
        let dw = &mut grads.grads[..self.dim];

        for r in 0..cache.rows {
            let dyr = dy.row(r);
            let dxr = dx.row_mut(r);
            let xh = &cache.x_hat[r * self.dim..(r + 1) * self.dim];
            let rho = cache.inv_rms[r] as f64;

            let mut g_dot_xhat = 0.0f64;
            for i in 0..self.dim {
                dw[i] += dyr[i] * xh[i];
                let gi = (dyr[i] as f64) * (self.weight[i] as f64);
                g_dot_xhat += gi * (xh[i] as f64);
            }
            let proj_scale = g_dot_xhat * inv_d;
            for i in 0..self.dim {
                let gi = (dyr[i] as f64) * (self.weight[i] as f64);
                dxr[i] = (rho * (gi - (xh[i] as f64) * proj_scale)) as f32;
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct S2TripletNormCache {
    pub s_out: Vec<f32>,
    pub inv_r: Vec<f32>,
    pub rows: usize,
}

/// Product-sphere $(S^2)^C$ triplet normalization $\mathbf{s} = \mathbf{z} / \sqrt{\|\mathbf{z}\|^2 + \epsilon^2}$
/// (`MSG-047` §1: smooth `eps_sq` avoids constant jump near zero and makes self-adjoint
/// $d\mathbf{s} = \frac{1}{r}(d\mathbf{z} - \langle \mathbf{s}, d\mathbf{z}\rangle \mathbf{s})$ exact everywhere!).
#[derive(Clone, Copy, Debug)]
pub struct S2TripletNormBlock {
    pub spins: usize,
    pub eps_sq: f32,
}

impl S2TripletNormBlock {
    pub fn new(spins: usize, eps_sq: f32) -> Self {
        assert!(spins > 0);
        Self {
            spins,
            eps_sq: eps_sq.max(1e-12),
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        3 * self.spins
    }
}

impl TrainableBlock for S2TripletNormBlock {
    type Cache = S2TripletNormCache;

    fn new_cache(&self, max_rows: usize) -> Self::Cache {
        S2TripletNormCache {
            s_out: Vec::with_capacity(max_rows * self.dim()),
            inv_r: Vec::with_capacity(max_rows * self.spins),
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
        let d = self.dim();
        assert_eq!(x.cols, d);
        assert_eq!(y.rows, x.rows);
        assert_eq!(y.cols, d);

        cache.rows = x.rows;
        cache.s_out.resize(x.rows * d, 0.0);
        cache.inv_r.resize(x.rows * self.spins, 0.0);

        let eps2 = self.eps_sq as f64;
        for r in 0..x.rows {
            let xr = x.row(r);
            let yr = y.row_mut(r);
            for c in 0..self.spins {
                let b = 3 * c;
                let (z0, z1, z2) = (xr[b] as f64, xr[b + 1] as f64, xr[b + 2] as f64);
                let inv = (1.0 / (z0 * z0 + z1 * z1 + z2 * z2 + eps2).sqrt()) as f32;
                let (s0, s1, s2) = (xr[b] * inv, xr[b + 1] * inv, xr[b + 2] * inv);
                yr[b] = s0;
                yr[b + 1] = s1;
                yr[b + 2] = s2;
                cache.s_out[r * d + b] = s0;
                cache.s_out[r * d + b + 1] = s1;
                cache.s_out[r * d + b + 2] = s2;
                cache.inv_r[r * self.spins + c] = inv;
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
        let d = self.dim();
        assert_eq!(x.cols, d);
        assert_eq!(dx.cols, d);
        assert_eq!(dx.rows, x.rows);

        let eps2 = self.eps_sq as f64;
        for r in 0..x.rows {
            let xr = x.row(r);
            let dxr = dx.row(r);
            let yr = y.row_mut(r);
            let dyr = dy.row_mut(r);
            for c in 0..self.spins {
                let b = 3 * c;
                let (z0, z1, z2) = (xr[b] as f64, xr[b + 1] as f64, xr[b + 2] as f64);
                let inv = 1.0 / (z0 * z0 + z1 * z1 + z2 * z2 + eps2).sqrt();
                let (s0, s1, s2) = (z0 * inv, z1 * inv, z2 * inv);
                yr[b] = s0 as f32;
                yr[b + 1] = s1 as f32;
                yr[b + 2] = s2 as f32;

                let (dz0, dz1, dz2) = (dxr[b] as f64, dxr[b + 1] as f64, dxr[b + 2] as f64);
                let dot = s0 * dz0 + s1 * dz1 + s2 * dz2;
                dyr[b] = (inv * (dz0 - dot * s0)) as f32;
                dyr[b + 1] = (inv * (dz1 - dot * s1)) as f32;
                dyr[b + 2] = (inv * (dz2 - dot * s2)) as f32;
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
        let d = self.dim();
        assert_eq!(dy.rows, cache.rows);
        assert_eq!(dy.cols, d);
        assert_eq!(dx.rows, cache.rows);
        assert_eq!(dx.cols, d);
        assert!(grads.is_empty());

        for r in 0..cache.rows {
            let dyr = dy.row(r);
            let dxr = dx.row_mut(r);
            let sr = &cache.s_out[r * d..(r + 1) * d];
            for c in 0..self.spins {
                let b = 3 * c;
                let inv = cache.inv_r[r * self.spins + c] as f64;
                let (s0, s1, s2) = (sr[b] as f64, sr[b + 1] as f64, sr[b + 2] as f64);
                let (ds0, ds1, ds2) = (dyr[b] as f64, dyr[b + 1] as f64, dyr[b + 2] as f64);
                let dot = s0 * ds0 + s1 * ds1 + s2 * ds2;
                dxr[b] = (inv * (ds0 - dot * s0)) as f32;
                dxr[b + 1] = (inv * (ds1 - dot * s1)) as f32;
                dxr[b + 2] = (inv * (ds2 - dot * s2)) as f32;
            }
        }
    }
}
