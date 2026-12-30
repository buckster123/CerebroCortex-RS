//! Differentiable 6-head Householder-Ewald associative delta memory operator (`CHARTER.md` `D24`,
//! `RFC-KLM-02` §1.1, `MSG-047` `L0`), matching `cerebro_infer::MtsSpinorEncoder` bit-for-bit:
//! - Smooth L2 normalization $\hat{q}_h = q_h / \sqrt{\|q_h\|^2 + \epsilon^2}$,
//!   $\hat{k}_h = k_h / \sqrt{\|k_h\|^2 + \epsilon^2}$.
//! - Write gate $\beta_h = 2\,\sigma(\text{gate}_h)$ and per-head trainable retention $\gamma_h \in \mathbb{R}^H$.
//! - State update:
//!   $$m_h = M_{\text{prev}}^{(h)} \hat{k}_h, \quad u_h = \beta_h (v_h - \gamma_h m_h), \quad M_{\text{next}}^{(h)} = \gamma_h M_{\text{prev}}^{(h)} + u_h \hat{k}_h^\top$$
//! - Preview readout (algebraically identical to `MtsSpinorEncoder`'s inner-tick preview):
//!   $$y_h = M_{\text{next}}^{(h)} \hat{q}_h$$

use crate::{
    backend::FoundryBackend,
    block::TrainableBlock,
    tensor::{ParamGradSlice, TensorMut, TensorView},
};

#[derive(Clone, Debug)]
struct HeadStepTape {
    m_prev: Vec<f32>,
    m_next: Vec<f32>,
    q_hat: Vec<f32>,
    k_hat: Vec<f32>,
    inv_rq: f32,
    inv_rk: f32,
    m_vec: Vec<f32>,
    p_vec: Vec<f32>,
    u_vec: Vec<f32>,
    sig_g: f32,
    beta: f32,
}

impl HeadStepTape {
    fn new(hd: usize) -> Self {
        Self {
            m_prev: vec![0.0; hd * hd],
            m_next: vec![0.0; hd * hd],
            q_hat: vec![0.0; hd],
            k_hat: vec![0.0; hd],
            inv_rq: 1.0,
            inv_rk: 1.0,
            m_vec: vec![0.0; hd],
            p_vec: vec![0.0; hd],
            u_vec: vec![0.0; hd],
            sig_g: 0.5,
            beta: 1.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct HouseholderEwaldDeltaCache {
    tapes: Vec<HeadStepTape>,
    rows: usize,
}

/// Differentiable multi-head Householder-Ewald associative delta step (`H` heads, `head_dim` per head).
///
/// Row packing:
/// - Input `x`: `[rows, H*D*D + 3*H*D + H]` = `[M_prev (H*D*D) | q (H*D) | k (H*D) | v (H*D) | gate (H)]`
/// - Output `y`: `[rows, H*D + H*D*D]` = `[y_preview (H*D) | M_next (H*D*D)]`
/// - Trainable parameters: `head_decay` (`[H]`).
#[derive(Clone, Debug)]
pub struct HouseholderEwaldDeltaBlock {
    pub num_heads: usize,
    pub head_dim: usize,
    pub eps_sq: f32,
    pub head_decay: Vec<f32>,
}

impl HouseholderEwaldDeltaBlock {
    pub fn new(num_heads: usize, head_dim: usize, eps_sq: f32) -> Self {
        assert!(num_heads > 0 && head_dim > 0);
        let head_decay = (0..num_heads)
            .map(|h| 0.90 + 0.08 * ((h as f32) / (num_heads.max(1) as f32)))
            .collect();
        Self {
            num_heads,
            head_dim,
            eps_sq: eps_sq.max(1e-12),
            head_decay,
        }
    }

    #[inline]
    pub fn mem_floats(&self) -> usize {
        self.num_heads * self.head_dim * self.head_dim
    }

    #[inline]
    pub fn vec_floats(&self) -> usize {
        self.num_heads * self.head_dim
    }

    #[inline]
    pub fn input_cols(&self) -> usize {
        self.mem_floats() + 3 * self.vec_floats() + self.num_heads
    }

    #[inline]
    pub fn output_cols(&self) -> usize {
        self.vec_floats() + self.mem_floats()
    }
}

#[inline]
fn smooth_l2_norm(src: &[f32], eps_sq: f32, dst: &mut [f32]) -> f32 {
    let mut sq = eps_sq as f64;
    for &v in src {
        let vf = v as f64;
        sq += vf * vf;
    }
    let inv = (1.0 / sq.sqrt()) as f32;
    for (o, &v) in dst.iter_mut().zip(src.iter()) {
        *o = v * inv;
    }
    inv
}

#[inline]
fn smooth_l2_jvp_vjp(u_hat: &[f32], inv_r: f32, du_in: &[f32], du_out: &mut [f32]) {
    let mut dot = 0.0f64;
    for (&uh, &du) in u_hat.iter().zip(du_in.iter()) {
        dot += (uh as f64) * (du as f64);
    }
    let inv = inv_r as f64;
    for ((o, &uh), &du) in du_out.iter_mut().zip(u_hat.iter()).zip(du_in.iter()) {
        *o = (inv * ((du as f64) - dot * (uh as f64))) as f32;
    }
}

impl TrainableBlock for HouseholderEwaldDeltaBlock {
    type Cache = HouseholderEwaldDeltaCache;

    fn param_count(&self) -> usize {
        self.num_heads
    }

    fn read_params(&self, dst: &mut [f32]) {
        dst.copy_from_slice(&self.head_decay);
    }

    fn write_params(&mut self, src: &[f32]) {
        self.head_decay.copy_from_slice(src);
    }

    fn new_cache(&self, max_rows: usize) -> Self::Cache {
        let total = max_rows * self.num_heads;
        HouseholderEwaldDeltaCache {
            tapes: (0..total)
                .map(|_| HeadStepTape::new(self.head_dim))
                .collect(),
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
        assert_eq!(x.cols, self.input_cols());
        assert_eq!(y.rows, x.rows);
        assert_eq!(y.cols, self.output_cols());

        let hd = self.head_dim;
        let hd2 = hd * hd;
        let mem_len = self.mem_floats();
        let vec_len = self.vec_floats();

        cache.rows = x.rows;
        let needed = x.rows * self.num_heads;
        if cache.tapes.len() < needed {
            cache.tapes.resize_with(needed, || HeadStepTape::new(hd));
        }

        for r in 0..x.rows {
            let xr = x.row(r);
            let m_all = &xr[..mem_len];
            let q_all = &xr[mem_len..mem_len + vec_len];
            let k_all = &xr[mem_len + vec_len..mem_len + 2 * vec_len];
            let v_all = &xr[mem_len + 2 * vec_len..mem_len + 3 * vec_len];
            let g_all = &xr[mem_len + 3 * vec_len..];

            let (y_prev_all, m_next_all) = y.row_mut(r).split_at_mut(vec_len);

            for h in 0..self.num_heads {
                let tape = &mut cache.tapes[r * self.num_heads + h];
                let m_prev = &m_all[h * hd2..(h + 1) * hd2];
                let q_h = &q_all[h * hd..(h + 1) * hd];
                let k_h = &k_all[h * hd..(h + 1) * hd];
                let v_h = &v_all[h * hd..(h + 1) * hd];
                let g_h = g_all[h];
                let gamma = self.head_decay[h];

                tape.m_prev.copy_from_slice(m_prev);
                tape.inv_rq = smooth_l2_norm(q_h, self.eps_sq, &mut tape.q_hat);
                tape.inv_rk = smooth_l2_norm(k_h, self.eps_sq, &mut tape.k_hat);

                let sig_g = (1.0 / (1.0 + (-(g_h as f64)).exp())) as f32;
                let beta = 2.0 * sig_g;
                tape.sig_g = sig_g;
                tape.beta = beta;

                for i in 0..hd {
                    let row = &m_prev[i * hd..(i + 1) * hd];
                    let mut acc = 0.0f32;
                    for j in 0..hd {
                        acc += row[j] * tape.k_hat[j];
                    }
                    tape.m_vec[i] = acc;
                    tape.p_vec[i] = v_h[i] - gamma * acc;
                    tape.u_vec[i] = beta * tape.p_vec[i];
                }

                let m_next_dst = &mut m_next_all[h * hd2..(h + 1) * hd2];
                let y_dst = &mut y_prev_all[h * hd..(h + 1) * hd];
                for i in 0..hd {
                    let ui = tape.u_vec[i];
                    let mut y_acc = 0.0f32;
                    for j in 0..hd {
                        let mn = gamma * m_prev[i * hd + j] + ui * tape.k_hat[j];
                        m_next_dst[i * hd + j] = mn;
                        tape.m_next[i * hd + j] = mn;
                        y_acc += mn * tape.q_hat[j];
                    }
                    y_dst[i] = y_acc;
                }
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
        assert_eq!(x.cols, self.input_cols());
        assert_eq!(dx.cols, self.input_cols());
        assert_eq!(dx.rows, x.rows);
        assert_eq!(y.cols, self.output_cols());
        assert_eq!(dy.cols, self.output_cols());

        let hd = self.head_dim;
        let hd2 = hd * hd;
        let mem_len = self.mem_floats();
        let vec_len = self.vec_floats();

        let mut q_hat = vec![0.0f32; hd];
        let mut dq_hat = vec![0.0f32; hd];
        let mut k_hat = vec![0.0f32; hd];
        let mut dk_hat = vec![0.0f32; hd];
        let mut m_vec = vec![0.0f32; hd];
        let mut dm_vec = vec![0.0f32; hd];
        let mut p_vec = vec![0.0f32; hd];
        let mut u_vec = vec![0.0f32; hd];
        let mut du_vec = vec![0.0f32; hd];

        for r in 0..x.rows {
            let xr = x.row(r);
            let dxr = dx.row(r);

            let m_all = &xr[..mem_len];
            let q_all = &xr[mem_len..mem_len + vec_len];
            let k_all = &xr[mem_len + vec_len..mem_len + 2 * vec_len];
            let v_all = &xr[mem_len + 2 * vec_len..mem_len + 3 * vec_len];
            let g_all = &xr[mem_len + 3 * vec_len..];

            let dm_all = &dxr[..mem_len];
            let dq_all = &dxr[mem_len..mem_len + vec_len];
            let dk_all = &dxr[mem_len + vec_len..mem_len + 2 * vec_len];
            let dv_all = &dxr[mem_len + 2 * vec_len..mem_len + 3 * vec_len];
            let dg_all = &dxr[mem_len + 3 * vec_len..];

            let (y_prev_all, m_next_all) = y.row_mut(r).split_at_mut(vec_len);
            let (dy_prev_all, dm_next_all) = dy.row_mut(r).split_at_mut(vec_len);

            for h in 0..self.num_heads {
                let m_prev = &m_all[h * hd2..(h + 1) * hd2];
                let dm_prev = &dm_all[h * hd2..(h + 1) * hd2];
                let q_h = &q_all[h * hd..(h + 1) * hd];
                let dq_h = &dq_all[h * hd..(h + 1) * hd];
                let k_h = &k_all[h * hd..(h + 1) * hd];
                let dk_h = &dk_all[h * hd..(h + 1) * hd];
                let v_h = &v_all[h * hd..(h + 1) * hd];
                let dv_h = &dv_all[h * hd..(h + 1) * hd];
                let g_h = g_all[h];
                let dg_h = dg_all[h];
                let gamma = self.head_decay[h];

                let inv_rq = smooth_l2_norm(q_h, self.eps_sq, &mut q_hat);
                smooth_l2_jvp_vjp(&q_hat, inv_rq, dq_h, &mut dq_hat);
                let inv_rk = smooth_l2_norm(k_h, self.eps_sq, &mut k_hat);
                smooth_l2_jvp_vjp(&k_hat, inv_rk, dk_h, &mut dk_hat);

                let sig_g = (1.0 / (1.0 + (-(g_h as f64)).exp())) as f32;
                let beta = 2.0 * sig_g;
                let dbeta = 2.0 * sig_g * (1.0 - sig_g) * dg_h;

                for i in 0..hd {
                    let row = &m_prev[i * hd..(i + 1) * hd];
                    let drow = &dm_prev[i * hd..(i + 1) * hd];
                    let mut m_acc = 0.0f32;
                    let mut dm_acc = 0.0f32;
                    for j in 0..hd {
                        m_acc += row[j] * k_hat[j];
                        dm_acc += drow[j] * k_hat[j] + row[j] * dk_hat[j];
                    }
                    m_vec[i] = m_acc;
                    dm_vec[i] = dm_acc;
                    p_vec[i] = v_h[i] - gamma * m_acc;
                    let dp_i = dv_h[i] - gamma * dm_acc;
                    u_vec[i] = beta * p_vec[i];
                    du_vec[i] = dbeta * p_vec[i] + beta * dp_i;
                }

                let m_next_dst = &mut m_next_all[h * hd2..(h + 1) * hd2];
                let dm_next_dst = &mut dm_next_all[h * hd2..(h + 1) * hd2];
                let y_dst = &mut y_prev_all[h * hd..(h + 1) * hd];
                let dy_dst = &mut dy_prev_all[h * hd..(h + 1) * hd];

                for i in 0..hd {
                    let ui = u_vec[i];
                    let dui = du_vec[i];
                    let mut y_acc = 0.0f32;
                    let mut dy_acc = 0.0f32;
                    for j in 0..hd {
                        let mn = gamma * m_prev[i * hd + j] + ui * k_hat[j];
                        let dmn = gamma * dm_prev[i * hd + j] + dui * k_hat[j] + ui * dk_hat[j];
                        m_next_dst[i * hd + j] = mn;
                        dm_next_dst[i * hd + j] = dmn;
                        y_acc += mn * q_hat[j];
                        dy_acc += dmn * q_hat[j] + mn * dq_hat[j];
                    }
                    y_dst[i] = y_acc;
                    dy_dst[i] = dy_acc;
                }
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
        assert_eq!(dy.cols, self.output_cols());
        assert_eq!(dx.rows, cache.rows);
        assert_eq!(dx.cols, self.input_cols());
        assert_eq!(grads.len(), self.num_heads);

        let hd = self.head_dim;
        let hd2 = hd * hd;
        let mem_len = self.mem_floats();
        let vec_len = self.vec_floats();

        let mut dq_hat = vec![0.0f32; hd];
        let mut dk_hat = vec![0.0f32; hd];
        let mut m_tilde = vec![0.0f32; hd2];
        let mut du = vec![0.0f32; hd];
        let mut dm_vec = vec![0.0f32; hd];

        for r in 0..cache.rows {
            let (dy_prev_all, dm_next_all) = dy.row(r).split_at(vec_len);
            let dxr = dx.row_mut(r);
            let (dm_prev_all, rest) = dxr.split_at_mut(mem_len);
            let (dq_all, rest) = rest.split_at_mut(vec_len);
            let (dk_all, rest) = rest.split_at_mut(vec_len);
            let (dv_all, dg_all) = rest.split_at_mut(vec_len);

            for h in 0..self.num_heads {
                let tape = &cache.tapes[r * self.num_heads + h];
                let gamma = self.head_decay[h];
                let dy_h = &dy_prev_all[h * hd..(h + 1) * hd];
                let dm_next_h = &dm_next_all[h * hd2..(h + 1) * hd2];

                let dm_prev_h = &mut dm_prev_all[h * hd2..(h + 1) * hd2];
                let dq_h = &mut dq_all[h * hd..(h + 1) * hd];
                let dk_h = &mut dk_all[h * hd..(h + 1) * hd];
                let dv_h = &mut dv_all[h * hd..(h + 1) * hd];

                // 1. `y = M_next @ q_hat` -> `dq_hat = M_next^T @ dy_h`, `m_tilde = dM_next + dy_h * q_hat^T`
                dq_hat.fill(0.0);
                for (i, &dyi) in dy_h.iter().enumerate().take(hd) {
                    for j in 0..hd {
                        let idx = i * hd + j;
                        dq_hat[j] += tape.m_next[idx] * dyi;
                        m_tilde[idx] = dm_next_h[idx] + dyi * tape.q_hat[j];
                    }
                }

                // 2. `M_next = gamma * M_prev + u * k_hat^T`
                let mut dgamma = 0.0f64;
                dk_hat.fill(0.0);
                for i in 0..hd {
                    let mut du_acc = 0.0f32;
                    let ui = tape.u_vec[i];
                    for j in 0..hd {
                        let idx = i * hd + j;
                        let mt = m_tilde[idx];
                        dgamma += (mt as f64) * (tape.m_prev[idx] as f64);
                        dm_prev_h[idx] = gamma * mt;
                        du_acc += mt * tape.k_hat[j];
                        dk_hat[j] += mt * ui;
                    }
                    du[i] = du_acc;
                }

                // 3. `u = beta * p`, `p = v - gamma * m`
                let mut dbeta = 0.0f64;
                for i in 0..hd {
                    dbeta += (du[i] as f64) * (tape.p_vec[i] as f64);
                    let dp_i = tape.beta * du[i];
                    dv_h[i] = dp_i;
                    dgamma -= (dp_i as f64) * (tape.m_vec[i] as f64);
                    dm_vec[i] = -gamma * dp_i;
                }

                // 4. `m = M_prev @ k_hat`
                for (i, &dmi) in dm_vec.iter().enumerate().take(hd) {
                    for j in 0..hd {
                        let idx = i * hd + j;
                        dm_prev_h[idx] += dmi * tape.k_hat[j];
                        dk_hat[j] += tape.m_prev[idx] * dmi;
                    }
                }

                // 5. `beta = 2 * sigmoid(gate)` & smooth L2 normalizations on `q`, `k`
                dg_all[h] =
                    (2.0 * (tape.sig_g as f64) * (1.0 - (tape.sig_g as f64)) * dbeta) as f32;
                smooth_l2_jvp_vjp(&tape.q_hat, tape.inv_rq, &dq_hat, dq_h);
                smooth_l2_jvp_vjp(&tape.k_hat, tape.inv_rk, &dk_hat, dk_h);

                grads.grads[h] += dgamma as f32;
            }
        }
    }
}
