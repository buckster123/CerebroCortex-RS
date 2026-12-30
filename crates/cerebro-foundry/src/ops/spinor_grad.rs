//! Analytical Spinor-Cybernetics VJP & dual-number `forward_jvp` operators (`CHARTER.md` `D24`,
//! `RFC-KLM-02` §1.1 #3, `MSG-047` §1):
//! 1. **4-Line Implicit Cayley Rotation** (`cayley_resolvent3`, `cayley_forward3`, `cayley_jvp3`,
//!    `cayley_vjp3`, [`ImplicitCayleyBlock`]) caching only `12 B/spin` ($\mathbf{w} = \mathcal{R}(\mathbf{u}, \mathbf{s})$).
//! 2. **Glial Open-Unit-Ball Squash** ([`GlialBallSquashBlock`]) differentiating both $\mathbf{h}_{\text{eff}}$
//!    and Glial Tension $g = \sqrt{\|\mathbf{h}\|^2 + \epsilon_g^2}$.
//! 3. **Full 5-Substep 3D Riemannian `BAOAB` Integrator** ([`CayleyBaoabBlock`]).

use cerebro_infer::{cross3, dot3};

use crate::{
    backend::FoundryBackend,
    block::TrainableBlock,
    tensor::{ParamGradSlice, TensorMut, TensorView},
};

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3(s: f32, a: [f32; 3]) -> [f32; 3] {
    [s * a[0], s * a[1], s * a[2]]
}

#[inline]
fn neg3(a: [f32; 3]) -> [f32; 3] {
    [-a[0], -a[1], -a[2]]
}

/// Linear 3D Cayley resolvent $\mathcal{R}(\mathbf{u}, \mathbf{a}) := (I - [\mathbf{u}]_\times)^{-1}\mathbf{a}$
/// $= \frac{\mathbf{a} + \mathbf{u}\times\mathbf{a} + \langle \mathbf{u}, \mathbf{a}\rangle \mathbf{u}}{1 + \|\mathbf{u}\|^2}$ (`MSG-047` §1).
#[inline]
pub fn cayley_resolvent3(u: [f32; 3], a: [f32; 3]) -> [f32; 3] {
    let inv = 1.0 / (1.0 + dot3(u, u));
    let uxa = cross3(u, a);
    let ua = dot3(u, a);
    [
        (a[0] + uxa[0] + ua * u[0]) * inv,
        (a[1] + uxa[1] + ua * u[1]) * inv,
        (a[2] + uxa[2] + ua * u[2]) * inv,
    ]
}

/// Implicit Cayley forward: returns `(s_next, w)` where $\mathbf{w} = \mathcal{R}(\mathbf{u}, \mathbf{s})$
/// and $\mathbf{s}' = 2\mathbf{w} - \mathbf{s}$ (`MSG-047` §1).
#[inline]
pub fn cayley_forward3(u: [f32; 3], s: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let w = cayley_resolvent3(u, s);
    let s_next = [2.0 * w[0] - s[0], 2.0 * w[1] - s[1], 2.0 * w[2] - s[2]];
    (s_next, w)
}

/// Implicit Cayley JVP (`MSG-047` §1):
/// $d\mathbf{w} = \mathcal{R}(\mathbf{u},\, d\mathbf{s} + d\mathbf{u}\times\mathbf{w})$,
/// $d\mathbf{s}' = 2\,d\mathbf{w} - d\mathbf{s}$.
#[inline]
pub fn cayley_jvp3(u: [f32; 3], du: [f32; 3], s: [f32; 3], ds: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let (s_next, w) = cayley_forward3(u, s);
    let rhs = add3(ds, cross3(du, w));
    let dw = cayley_resolvent3(u, rhs);
    let ds_next = [
        2.0 * dw[0] - ds[0],
        2.0 * dw[1] - ds[1],
        2.0 * dw[2] - ds[2],
    ];
    (s_next, ds_next)
}

/// Implicit Cayley VJP (`MSG-047` §1):
/// $\mathbf{q} = 2\,\mathcal{R}(-\mathbf{u}, \bar{\mathbf{s}}')$,
/// $\bar{\mathbf{s}} = \mathbf{q} - \bar{\mathbf{s}}'$, $\bar{\mathbf{u}} = \mathbf{w}\times\mathbf{q}$.
#[inline]
pub fn cayley_vjp3(u: [f32; 3], w: [f32; 3], ds_next: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let q = scale3(2.0, cayley_resolvent3(neg3(u), ds_next));
    let ds = sub3(q, ds_next);
    let du = cross3(w, q);
    (du, ds)
}

// ── 1. ImplicitCayleyBlock (`[rows, 6*C]` `(u | s)` -> `[rows, 3*C]` `s'`) ──

#[derive(Clone, Debug)]
pub struct ImplicitCayleyCache {
    pub u_cached: Vec<f32>,
    pub w_cached: Vec<f32>, // 12 B/spin
    pub rows: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct ImplicitCayleyBlock {
    pub spins: usize,
}

impl ImplicitCayleyBlock {
    pub fn new(spins: usize) -> Self {
        assert!(spins > 0);
        Self { spins }
    }
}

impl TrainableBlock for ImplicitCayleyBlock {
    type Cache = ImplicitCayleyCache;

    fn new_cache(&self, max_rows: usize) -> Self::Cache {
        let d3 = 3 * self.spins;
        ImplicitCayleyCache {
            u_cached: Vec::with_capacity(max_rows * d3),
            w_cached: Vec::with_capacity(max_rows * d3),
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
        let d3 = 3 * self.spins;
        assert_eq!(x.cols, 2 * d3);
        assert_eq!(y.rows, x.rows);
        assert_eq!(y.cols, d3);

        cache.rows = x.rows;
        cache.u_cached.resize(x.rows * d3, 0.0);
        cache.w_cached.resize(x.rows * d3, 0.0);

        for r in 0..x.rows {
            let (u_sl, s_sl) = x.row(r).split_at(d3);
            let yr = y.row_mut(r);
            cache.u_cached[r * d3..(r + 1) * d3].copy_from_slice(u_sl);
            let wc = &mut cache.w_cached[r * d3..(r + 1) * d3];
            for c in 0..self.spins {
                let b = 3 * c;
                let u = [u_sl[b], u_sl[b + 1], u_sl[b + 2]];
                let s = [s_sl[b], s_sl[b + 1], s_sl[b + 2]];
                let (sn, w) = cayley_forward3(u, s);
                yr[b..b + 3].copy_from_slice(&sn);
                wc[b..b + 3].copy_from_slice(&w);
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
        let d3 = 3 * self.spins;
        assert_eq!(x.cols, 2 * d3);
        assert_eq!(dx.cols, 2 * d3);

        for r in 0..x.rows {
            let (u_sl, s_sl) = x.row(r).split_at(d3);
            let (du_sl, ds_sl) = dx.row(r).split_at(d3);
            let yr = y.row_mut(r);
            let dyr = dy.row_mut(r);
            for c in 0..self.spins {
                let b = 3 * c;
                let (sn, dsn) = cayley_jvp3(
                    [u_sl[b], u_sl[b + 1], u_sl[b + 2]],
                    [du_sl[b], du_sl[b + 1], du_sl[b + 2]],
                    [s_sl[b], s_sl[b + 1], s_sl[b + 2]],
                    [ds_sl[b], ds_sl[b + 1], ds_sl[b + 2]],
                );
                yr[b..b + 3].copy_from_slice(&sn);
                dyr[b..b + 3].copy_from_slice(&dsn);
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
        let d3 = 3 * self.spins;
        assert_eq!(dy.rows, cache.rows);
        assert_eq!(dy.cols, d3);
        assert_eq!(dx.cols, 2 * d3);
        assert!(grads.is_empty());

        for r in 0..cache.rows {
            let u_sl = &cache.u_cached[r * d3..(r + 1) * d3];
            let w_sl = &cache.w_cached[r * d3..(r + 1) * d3];
            let dyr = dy.row(r);
            let (du_out, ds_out) = dx.row_mut(r).split_at_mut(d3);
            for c in 0..self.spins {
                let b = 3 * c;
                let (du, ds) = cayley_vjp3(
                    [u_sl[b], u_sl[b + 1], u_sl[b + 2]],
                    [w_sl[b], w_sl[b + 1], w_sl[b + 2]],
                    [dyr[b], dyr[b + 1], dyr[b + 2]],
                );
                du_out[b..b + 3].copy_from_slice(&du);
                ds_out[b..b + 3].copy_from_slice(&ds);
            }
        }
    }
}

// ── 2. GlialBallSquashBlock (`[rows, 3*C]` `h_raw` -> `[rows, 4*C]` `[h_eff | g]`) ──

#[derive(Clone, Debug)]
pub struct GlialBallSquashCache {
    pub h_raw: Vec<f32>,
    pub rho: Vec<f32>,
    pub g_norm: Vec<f32>,
    pub rows: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct GlialBallSquashBlock {
    pub spins: usize,
    pub eps_sq: f32,
}

impl GlialBallSquashBlock {
    pub fn new(spins: usize, eps_sq: f32) -> Self {
        assert!(spins > 0);
        Self {
            spins,
            eps_sq: eps_sq.max(1e-10),
        }
    }
}

impl TrainableBlock for GlialBallSquashBlock {
    type Cache = GlialBallSquashCache;

    fn new_cache(&self, max_rows: usize) -> Self::Cache {
        GlialBallSquashCache {
            h_raw: Vec::with_capacity(max_rows * 3 * self.spins),
            rho: Vec::with_capacity(max_rows * self.spins),
            g_norm: Vec::with_capacity(max_rows * self.spins),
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
        let d3 = 3 * self.spins;
        assert_eq!(x.cols, d3);
        assert_eq!(y.rows, x.rows);
        assert_eq!(y.cols, 4 * self.spins);

        cache.rows = x.rows;
        cache.h_raw.resize(x.data.len(), 0.0);
        cache.h_raw.copy_from_slice(x.data);
        cache.rho.resize(x.rows * self.spins, 0.0);
        cache.g_norm.resize(x.rows * self.spins, 0.0);

        for r in 0..x.rows {
            let xr = x.row(r);
            let (y_heff, y_g) = y.row_mut(r).split_at_mut(d3);
            for c in 0..self.spins {
                let b = 3 * c;
                let h = [xr[b], xr[b + 1], xr[b + 2]];
                let h2 = dot3(h, h);
                let rho = 1.0 / (1.0 + h2).sqrt();
                let g = (h2 + self.eps_sq).sqrt();
                y_heff[b] = rho * h[0];
                y_heff[b + 1] = rho * h[1];
                y_heff[b + 2] = rho * h[2];
                y_g[c] = g;
                cache.rho[r * self.spins + c] = rho;
                cache.g_norm[r * self.spins + c] = g;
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
        let d3 = 3 * self.spins;
        assert_eq!(x.cols, d3);
        assert_eq!(dx.cols, d3);
        assert_eq!(y.cols, 4 * self.spins);
        assert_eq!(dy.cols, 4 * self.spins);

        for r in 0..x.rows {
            let xr = x.row(r);
            let dxr = dx.row(r);
            let (y_heff, y_g) = y.row_mut(r).split_at_mut(d3);
            let (dy_heff, dy_g) = dy.row_mut(r).split_at_mut(d3);
            for c in 0..self.spins {
                let b = 3 * c;
                let h = [xr[b], xr[b + 1], xr[b + 2]];
                let dh = [dxr[b], dxr[b + 1], dxr[b + 2]];
                let h2 = dot3(h, h);
                let rho = 1.0 / (1.0 + h2).sqrt();
                let rho2 = rho * rho;
                let g = (h2 + self.eps_sq).sqrt();
                let h_dot_dh = dot3(h, dh);

                y_heff[b..b + 3].copy_from_slice(&scale3(rho, h));
                y_g[c] = g;

                let dheff = scale3(rho, sub3(dh, scale3(rho2 * h_dot_dh, h)));
                dy_heff[b..b + 3].copy_from_slice(&dheff);
                dy_g[c] = h_dot_dh / g;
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
        let d3 = 3 * self.spins;
        assert_eq!(dy.rows, cache.rows);
        assert_eq!(dy.cols, 4 * self.spins);
        assert_eq!(dx.cols, d3);
        assert!(grads.is_empty());

        for r in 0..cache.rows {
            let hr = &cache.h_raw[r * d3..(r + 1) * d3];
            let (dy_heff, dy_g) = dy.row(r).split_at(d3);
            let dxr = dx.row_mut(r);
            for c in 0..self.spins {
                let b = 3 * c;
                let h = [hr[b], hr[b + 1], hr[b + 2]];
                let dheff = [dy_heff[b], dy_heff[b + 1], dy_heff[b + 2]];
                let dg = dy_g[c];
                let rho = cache.rho[r * self.spins + c];
                let rho2 = rho * rho;
                let g = cache.g_norm[r * self.spins + c];
                let h_dot = dot3(h, dheff);

                let term_ball = scale3(rho, sub3(dheff, scale3(rho2 * h_dot, h)));
                let term_g = scale3(dg / g, h);
                dxr[b..b + 3].copy_from_slice(&add3(term_ball, term_g));
            }
        }
    }
}

// ── 3. CayleyBaoabBlock (`[rows, 9*C]` `[s | v | h_eff]` -> `[rows, 6*C]` `[s_next | v_next]`) ──

#[inline]
fn to_f64_3(a: [f32; 3]) -> [f64; 3] {
    [a[0] as f64, a[1] as f64, a[2] as f64]
}

#[inline]
fn to_f32_3(a: [f64; 3]) -> [f32; 3] {
    [a[0] as f32, a[1] as f32, a[2] as f32]
}

#[inline]
fn dot3_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn add3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn sub3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn scale3_f64(s: f64, a: [f64; 3]) -> [f64; 3] {
    [s * a[0], s * a[1], s * a[2]]
}

#[inline]
fn neg3_f64(a: [f64; 3]) -> [f64; 3] {
    [-a[0], -a[1], -a[2]]
}

#[inline]
fn cayley_resolvent3_f64(u: [f64; 3], a: [f64; 3]) -> [f64; 3] {
    let inv = 1.0 / (1.0 + dot3_f64(u, u));
    let uxa = cross3_f64(u, a);
    let ua = dot3_f64(u, a);
    [
        (a[0] + uxa[0] + ua * u[0]) * inv,
        (a[1] + uxa[1] + ua * u[1]) * inv,
        (a[2] + uxa[2] + ua * u[2]) * inv,
    ]
}

#[inline]
fn cayley_forward3_f64(u: [f64; 3], s: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let w = cayley_resolvent3_f64(u, s);
    let s_next = [2.0 * w[0] - s[0], 2.0 * w[1] - s[1], 2.0 * w[2] - s[2]];
    (s_next, w)
}

#[inline]
fn cayley_jvp3_f64(u: [f64; 3], du: [f64; 3], s: [f64; 3], ds: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let (s_next, w) = cayley_forward3_f64(u, s);
    let dw = cayley_resolvent3_f64(u, add3_f64(ds, cross3_f64(du, w)));
    (
        s_next,
        [
            2.0 * dw[0] - ds[0],
            2.0 * dw[1] - ds[1],
            2.0 * dw[2] - ds[2],
        ],
    )
}

#[inline]
fn cayley_vjp3_f64(u: [f64; 3], w: [f64; 3], ds_next: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let q = scale3_f64(2.0, cayley_resolvent3_f64(neg3_f64(u), ds_next));
    (cross3_f64(w, q), sub3_f64(q, ds_next))
}

#[derive(Clone, Copy, Debug, Default)]
struct BaoabSpinTape {
    s: [f64; 3],
    v: [f64; 3],
    h_eff: [f64; 3],
    v1: [f64; 3],
    u1: [f64; 3],
    w1: [f64; 3],
    s_mid: [f64; 3],
    v1_mid: [f64; 3],
    sin_t: f64,
    cos_t: f64,
    v2: [f64; 3],
    u2: [f64; 3],
    w2: [f64; 3],
    s_next: [f64; 3],
    a2: [f64; 3],
}

#[derive(Clone, Debug)]
pub struct CayleyBaoabCache {
    tapes: Vec<BaoabSpinTape>,
    rows: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct CayleyBaoabBlock {
    pub spins: usize,
    pub dt: f32,
    pub mu: f32,
    pub alpha_c: f32,
    pub gamma_c: f32,
}

impl CayleyBaoabBlock {
    pub fn new(spins: usize, dt: f32, mu: f32, alpha_c: f32, gamma_c: f32) -> Self {
        assert!(spins > 0);
        Self {
            spins,
            dt,
            mu,
            alpha_c,
            gamma_c,
        }
    }
}

#[inline]
fn project_tangent_fwd_jvp(
    s: [f64; 3],
    ds: [f64; 3],
    v: [f64; 3],
    dv: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let sv = dot3_f64(s, v);
    let dsv = dot3_f64(ds, v) + dot3_f64(s, dv);
    let out = sub3_f64(v, scale3_f64(sv, s));
    let dout = sub3_f64(dv, add3_f64(scale3_f64(dsv, s), scale3_f64(sv, ds)));
    (out, dout)
}

#[inline]
fn project_tangent_vjp(s: [f64; 3], v: [f64; 3], dout: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let s_dot_dout = dot3_f64(s, dout);
    let sv = dot3_f64(s, v);
    let dv = sub3_f64(dout, scale3_f64(s_dot_dout, s));
    let ds = neg3_f64(add3_f64(scale3_f64(s_dot_dout, v), scale3_f64(sv, dout)));
    (ds, dv)
}

#[inline]
fn cross_jvp(a: [f64; 3], da: [f64; 3], b: [f64; 3], db: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    (
        cross3_f64(a, b),
        add3_f64(cross3_f64(da, b), cross3_f64(a, db)),
    )
}

#[inline]
fn cross_vjp(a: [f64; 3], b: [f64; 3], dc: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    (cross3_f64(b, dc), cross3_f64(dc, a))
}

#[inline]
fn parallel_transport_fwd(s_old: [f64; 3], s_new: [f64; 3], w: [f64; 3]) -> [f64; 3] {
    // `0.5 * ||s_old + s_new||^2 == 1 + <s_old, s_new>` on `S^2`, while remaining strictly
    // positive and `C^\infty` smooth everywhere on `R^3` without a `.max()` kink or `-1` pole.
    let p = add3_f64(s_old, s_new);
    let denom = 0.5 * dot3_f64(p, p) + 1e-6;
    let coeff = dot3_f64(p, w) / denom;
    sub3_f64(w, scale3_f64(coeff, p))
}

#[inline]
fn parallel_transport_jvp(
    s_old: [f64; 3],
    ds_old: [f64; 3],
    s_new: [f64; 3],
    ds_new: [f64; 3],
    w: [f64; 3],
    dw: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let p = add3_f64(s_old, s_new);
    let dp = add3_f64(ds_old, ds_new);
    let denom = 0.5 * dot3_f64(p, p) + 1e-6;
    let d_denom = dot3_f64(p, dp);
    let num = dot3_f64(p, w);
    let d_num = dot3_f64(dp, w) + dot3_f64(p, dw);
    let coeff = num / denom;
    let d_coeff = (d_num * denom - num * d_denom) / (denom * denom);
    let y = sub3_f64(w, scale3_f64(coeff, p));
    let dy = sub3_f64(dw, add3_f64(scale3_f64(d_coeff, p), scale3_f64(coeff, dp)));
    (y, dy)
}

#[inline]
fn parallel_transport_vjp(
    s_old: [f64; 3],
    s_new: [f64; 3],
    w: [f64; 3],
    dy: [f64; 3],
) -> ([f64; 3], [f64; 3], [f64; 3]) {
    let p = add3_f64(s_old, s_new);
    let denom = 0.5 * dot3_f64(p, p) + 1e-6;
    let coeff = dot3_f64(p, w) / denom;
    let d_coeff = -dot3_f64(p, dy);
    let dw = add3_f64(dy, scale3_f64(d_coeff / denom, p));
    let d_denom = -(d_coeff * coeff) / denom;
    let dp = add3_f64(
        add3_f64(scale3_f64(-coeff, dy), scale3_f64(d_coeff / denom, w)),
        scale3_f64(d_denom, p),
    );
    (dp, dp, dw)
}

impl CayleyBaoabBlock {
    fn forward_spin(
        &self,
        s_in: [f32; 3],
        v_in: [f32; 3],
        h_in: [f32; 3],
    ) -> ([f32; 3], [f32; 3], BaoabSpinTape) {
        let s = to_f64_3(s_in);
        let v = to_f64_3(v_in);
        let h_eff = to_f64_3(h_in);
        let dt = self.dt as f64;
        let mu = self.mu as f64;
        let alpha_c = self.alpha_c as f64;
        let gamma_c = self.gamma_c as f64;

        let half_dt_mu = 0.5 * dt * mu;
        let q_dt = 0.25 * dt;
        let damp = (-(2.0 * alpha_c + 0.5) * dt).exp();

        let v0 = sub3_f64(v, scale3_f64(dot3_f64(s, v), s));
        let v1 = add3_f64(v0, scale3_f64(half_dt_mu, cross3_f64(s, h_eff)));

        let u1 = scale3_f64(q_dt, v1);
        let (s_mid, w1) = cayley_forward3_f64(u1, s);
        let v1_mid = parallel_transport_fwd(s, s_mid, v1);

        let theta = dt * gamma_c * dot3_f64(s_mid, h_eff);
        let (sin_t, cos_t) = theta.sin_cos();
        let sxv = cross3_f64(s_mid, v1_mid);
        let v2 = scale3_f64(
            damp,
            add3_f64(scale3_f64(cos_t, v1_mid), scale3_f64(sin_t, sxv)),
        );

        let u2 = scale3_f64(q_dt, v2);
        let (s_next, w2) = cayley_forward3_f64(u2, s_mid);
        let v2_next = parallel_transport_fwd(s_mid, s_next, v2);

        let a2 = add3_f64(v2_next, scale3_f64(half_dt_mu, cross3_f64(s_next, h_eff)));
        let v_next = sub3_f64(a2, scale3_f64(dot3_f64(s_next, a2), s_next));

        (
            to_f32_3(s_next),
            to_f32_3(v_next),
            BaoabSpinTape {
                s,
                v,
                h_eff,
                v1,
                u1,
                w1,
                s_mid,
                v1_mid,
                sin_t,
                cos_t,
                v2,
                u2,
                w2,
                s_next,
                a2,
            },
        )
    }

    fn jvp_spin(
        &self,
        s_in: [f32; 3],
        ds_in: [f32; 3],
        v_in: [f32; 3],
        dv_in: [f32; 3],
        h_in: [f32; 3],
        dh_in: [f32; 3],
    ) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 3]) {
        let s = to_f64_3(s_in);
        let ds = to_f64_3(ds_in);
        let v = to_f64_3(v_in);
        let dv = to_f64_3(dv_in);
        let h_eff = to_f64_3(h_in);
        let dh_eff = to_f64_3(dh_in);
        let dt = self.dt as f64;
        let mu = self.mu as f64;
        let alpha_c = self.alpha_c as f64;
        let gamma_c = self.gamma_c as f64;

        let half_dt_mu = 0.5 * dt * mu;
        let q_dt = 0.25 * dt;
        let damp = (-(2.0 * alpha_c + 0.5) * dt).exp();

        // B1
        let (v0, dv0) = project_tangent_fwd_jvp(s, ds, v, dv);
        let (trq0, dtrq0) = cross_jvp(s, ds, h_eff, dh_eff);
        let v1 = add3_f64(v0, scale3_f64(half_dt_mu, trq0));
        let dv1 = add3_f64(dv0, scale3_f64(half_dt_mu, dtrq0));

        // A1
        let u1 = scale3_f64(q_dt, v1);
        let du1 = scale3_f64(q_dt, dv1);
        let (s_mid, ds_mid) = cayley_jvp3_f64(u1, du1, s, ds);
        let (v1_mid, dv1_mid) = parallel_transport_jvp(s, ds, s_mid, ds_mid, v1, dv1);

        // O
        let theta = dt * gamma_c * dot3_f64(s_mid, h_eff);
        let dtheta = dt * gamma_c * (dot3_f64(ds_mid, h_eff) + dot3_f64(s_mid, dh_eff));
        let (sin_t, cos_t) = theta.sin_cos();
        let dsin_t = cos_t * dtheta;
        let dcos_t = -sin_t * dtheta;
        let (sxv, dsxv) = cross_jvp(s_mid, ds_mid, v1_mid, dv1_mid);
        let mix = add3_f64(scale3_f64(cos_t, v1_mid), scale3_f64(sin_t, sxv));
        let dmix = add3_f64(
            add3_f64(scale3_f64(dcos_t, v1_mid), scale3_f64(cos_t, dv1_mid)),
            add3_f64(scale3_f64(dsin_t, sxv), scale3_f64(sin_t, dsxv)),
        );
        let v2 = scale3_f64(damp, mix);
        let dv2 = scale3_f64(damp, dmix);

        // A2
        let u2 = scale3_f64(q_dt, v2);
        let du2 = scale3_f64(q_dt, dv2);
        let (s_next, ds_next) = cayley_jvp3_f64(u2, du2, s_mid, ds_mid);
        let (v2_next, dv2_next) = parallel_transport_jvp(s_mid, ds_mid, s_next, ds_next, v2, dv2);

        // B2
        let (trq1, dtrq1) = cross_jvp(s_next, ds_next, h_eff, dh_eff);
        let a2 = add3_f64(v2_next, scale3_f64(half_dt_mu, trq1));
        let da2 = add3_f64(dv2_next, scale3_f64(half_dt_mu, dtrq1));
        let (v_next, dv_next) = project_tangent_fwd_jvp(s_next, ds_next, a2, da2);

        (
            to_f32_3(s_next),
            to_f32_3(v_next),
            to_f32_3(ds_next),
            to_f32_3(dv_next),
        )
    }

    fn vjp_spin(
        &self,
        t: &BaoabSpinTape,
        ds_next_in: [f32; 3],
        dv_next_in: [f32; 3],
    ) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let mut ds_next = to_f64_3(ds_next_in);
        let dv_next = to_f64_3(dv_next_in);
        let dt = self.dt as f64;
        let mu = self.mu as f64;
        let alpha_c = self.alpha_c as f64;
        let gamma_c = self.gamma_c as f64;

        let half_dt_mu = 0.5 * dt * mu;
        let q_dt = 0.25 * dt;
        let damp = (-(2.0 * alpha_c + 0.5) * dt).exp();

        // Reverse B2
        let (ds_b2_proj, da2) = project_tangent_vjp(t.s_next, t.a2, dv_next);
        ds_next = add3_f64(ds_next, ds_b2_proj);
        let dv2_next = da2;
        let dtrq1 = scale3_f64(half_dt_mu, da2);
        let (ds_trq1, mut dh_eff) = cross_vjp(t.s_next, t.h_eff, dtrq1);
        ds_next = add3_f64(ds_next, ds_trq1);

        // Reverse A2
        let (mut ds_mid, ds_next_pt, mut dv2) =
            parallel_transport_vjp(t.s_mid, t.s_next, t.v2, dv2_next);
        ds_next = add3_f64(ds_next, ds_next_pt);
        let (du2, ds_mid_cay) = cayley_vjp3_f64(t.u2, t.w2, ds_next);
        ds_mid = add3_f64(ds_mid, ds_mid_cay);
        dv2 = add3_f64(dv2, scale3_f64(q_dt, du2));

        // Reverse O
        let dm = scale3_f64(damp, dv2);
        let sxv = cross3_f64(t.s_mid, t.v1_mid);
        let d_sxv = scale3_f64(t.sin_t, dm);
        let (ds_mid_cr, dv1_mid_cr) = cross_vjp(t.s_mid, t.v1_mid, d_sxv);
        let dv1_mid = add3_f64(scale3_f64(t.cos_t, dm), dv1_mid_cr);
        ds_mid = add3_f64(ds_mid, ds_mid_cr);
        let dtheta = -t.sin_t * dot3_f64(dm, t.v1_mid) + t.cos_t * dot3_f64(dm, sxv);
        let th_scale = dt * gamma_c * dtheta;
        ds_mid = add3_f64(ds_mid, scale3_f64(th_scale, t.h_eff));
        dh_eff = add3_f64(dh_eff, scale3_f64(th_scale, t.s_mid));

        // Reverse A1
        let (mut ds, ds_mid_pt, mut dv1) = parallel_transport_vjp(t.s, t.s_mid, t.v1, dv1_mid);
        ds_mid = add3_f64(ds_mid, ds_mid_pt);
        let (du1, ds_cay1) = cayley_vjp3_f64(t.u1, t.w1, ds_mid);
        ds = add3_f64(ds, ds_cay1);
        dv1 = add3_f64(dv1, scale3_f64(q_dt, du1));

        // Reverse B1
        let dtrq0 = scale3_f64(half_dt_mu, dv1);
        let (ds_trq0, dh_trq0) = cross_vjp(t.s, t.h_eff, dtrq0);
        ds = add3_f64(ds, ds_trq0);
        dh_eff = add3_f64(dh_eff, dh_trq0);
        let (ds_b1_proj, dv) = project_tangent_vjp(t.s, t.v, dv1);
        ds = add3_f64(ds, ds_b1_proj);

        (to_f32_3(ds), to_f32_3(dv), to_f32_3(dh_eff))
    }
}

impl TrainableBlock for CayleyBaoabBlock {
    type Cache = CayleyBaoabCache;

    fn new_cache(&self, max_rows: usize) -> Self::Cache {
        CayleyBaoabCache {
            tapes: Vec::with_capacity(max_rows * self.spins),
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
        let d3 = 3 * self.spins;
        assert_eq!(x.cols, 3 * d3);
        assert_eq!(y.rows, x.rows);
        assert_eq!(y.cols, 2 * d3);

        cache.rows = x.rows;
        cache
            .tapes
            .resize(x.rows * self.spins, BaoabSpinTape::default());

        for r in 0..x.rows {
            let xr = x.row(r);
            let s_sl = &xr[..d3];
            let v_sl = &xr[d3..2 * d3];
            let h_sl = &xr[2 * d3..3 * d3];
            let (ys, yv) = y.row_mut(r).split_at_mut(d3);
            for c in 0..self.spins {
                let b = 3 * c;
                let (sn, vn, tape) = self.forward_spin(
                    [s_sl[b], s_sl[b + 1], s_sl[b + 2]],
                    [v_sl[b], v_sl[b + 1], v_sl[b + 2]],
                    [h_sl[b], h_sl[b + 1], h_sl[b + 2]],
                );
                ys[b..b + 3].copy_from_slice(&sn);
                yv[b..b + 3].copy_from_slice(&vn);
                cache.tapes[r * self.spins + c] = tape;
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
        let d3 = 3 * self.spins;
        assert_eq!(x.cols, 3 * d3);
        assert_eq!(dx.cols, 3 * d3);
        assert_eq!(y.cols, 2 * d3);
        assert_eq!(dy.cols, 2 * d3);

        for r in 0..x.rows {
            let xr = x.row(r);
            let dxr = dx.row(r);
            let (ys, yv) = y.row_mut(r).split_at_mut(d3);
            let (dys, dyv) = dy.row_mut(r).split_at_mut(d3);
            for c in 0..self.spins {
                let b = 3 * c;
                let (sn, vn, dsn, dvn) = self.jvp_spin(
                    [xr[b], xr[b + 1], xr[b + 2]],
                    [dxr[b], dxr[b + 1], dxr[b + 2]],
                    [xr[d3 + b], xr[d3 + b + 1], xr[d3 + b + 2]],
                    [dxr[d3 + b], dxr[d3 + b + 1], dxr[d3 + b + 2]],
                    [xr[2 * d3 + b], xr[2 * d3 + b + 1], xr[2 * d3 + b + 2]],
                    [dxr[2 * d3 + b], dxr[2 * d3 + b + 1], dxr[2 * d3 + b + 2]],
                );
                ys[b..b + 3].copy_from_slice(&sn);
                yv[b..b + 3].copy_from_slice(&vn);
                dys[b..b + 3].copy_from_slice(&dsn);
                dyv[b..b + 3].copy_from_slice(&dvn);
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
        let d3 = 3 * self.spins;
        assert_eq!(dy.rows, cache.rows);
        assert_eq!(dy.cols, 2 * d3);
        assert_eq!(dx.cols, 3 * d3);
        assert!(grads.is_empty());

        for r in 0..cache.rows {
            let (dys, dyv) = dy.row(r).split_at(d3);
            let dxr = dx.row_mut(r);
            for c in 0..self.spins {
                let b = 3 * c;
                let tape = &cache.tapes[r * self.spins + c];
                let (ds, dv, dh) = self.vjp_spin(
                    tape,
                    [dys[b], dys[b + 1], dys[b + 2]],
                    [dyv[b], dyv[b + 1], dyv[b + 2]],
                );
                dxr[b..b + 3].copy_from_slice(&ds);
                dxr[d3 + b..d3 + b + 3].copy_from_slice(&dv);
                dxr[2 * d3 + b..2 * d3 + b + 3].copy_from_slice(&dh);
            }
        }
    }
}
