use anyhow::{ensure, Result};
use rand::{rngs::StdRng, Rng, SeedableRng};

use super::{
    codec::{decode_cjep, encode_cjep},
    TransitionCondition, COND_DIM, DEFAULT_HIDDEN_DIM, DEFAULT_NUM_HEADS, NUM_CONDITIONS,
};
use crate::config::EMBEDDING_DIM;

pub const ARCH_VERSION_ASSOCIATIVE: u32 = 1;
const LN_EPS: f32 = 1e-5;
const L2_MIN_NORM: f32 = 1e-6;
const INITIAL_SKIP_ALPHA: f32 = 0.25;

#[derive(Debug, Clone, Copy)]
struct ParamLayout {
    ec_off: usize,
    ec_len: usize,
    w1_off: usize,
    w1_len: usize,
    b1_off: usize,
    g1_off: usize,
    bt1_off: usize,
    w2_off: usize,
    w2_len: usize,
    b2_off: usize,
    g2_off: usize,
    bt2_off: usize,
    w3_off: usize,
    w3_len: usize,
    heads_off: usize,
    head_stride: usize,
    total_params: usize,
}

impl ParamLayout {
    fn compute(embed_dim: usize, cond_dim: usize, hidden_dim: usize, num_heads: usize) -> Self {
        let in_dim = embed_dim + cond_dim;
        let mut cur = 0usize;
        let mut alloc = |n: usize| -> usize {
            let off = cur;
            cur += n;
            off
        };

        let ec_len = NUM_CONDITIONS * cond_dim;
        let ec_off = alloc(ec_len);

        let w1_len = hidden_dim * in_dim;
        let w1_off = alloc(w1_len);
        let b1_off = alloc(hidden_dim);
        let g1_off = alloc(hidden_dim);
        let bt1_off = alloc(hidden_dim);

        let w2_len = hidden_dim * hidden_dim;
        let w2_off = alloc(w2_len);
        let b2_off = alloc(hidden_dim);
        let g2_off = alloc(hidden_dim);
        let bt2_off = alloc(hidden_dim);

        let w3_len = hidden_dim * hidden_dim;
        let w3_off = alloc(w3_len);

        let head_stride = embed_dim * hidden_dim + embed_dim + 1;
        let heads_off = alloc(num_heads * head_stride);

        Self {
            ec_off,
            ec_len,
            w1_off,
            w1_len,
            b1_off,
            g1_off,
            bt1_off,
            w2_off,
            w2_len,
            b2_off,
            g2_off,
            bt2_off,
            w3_off,
            w3_len,
            heads_off,
            head_stride,
            total_params: cur,
        }
    }

    fn head_offsets(&self, k: usize, embed_dim: usize, hidden_dim: usize) -> (usize, usize, usize) {
        let base = self.heads_off + k * self.head_stride;
        let w_len = embed_dim * hidden_dim;
        (base, base + w_len, base + w_len + embed_dim)
    }

    /// True only for 2D linear projection matrices (`W1`, `W2`, `W3`, `W_out`),
    /// excluding biases, LayerNorm scales/shifts, condition embeddings, and skip gates.
    fn apply_weight_decay(&self, idx: usize, embed_dim: usize, hidden_dim: usize) -> bool {
        if (self.w1_off..self.w1_off + self.w1_len).contains(&idx)
            || (self.w2_off..self.w2_off + self.w2_len).contains(&idx)
            || (self.w3_off..self.w3_off + self.w3_len).contains(&idx)
        {
            return true;
        }
        if idx >= self.heads_off {
            let rel = (idx - self.heads_off) % self.head_stride;
            return rel < embed_dim * hidden_dim;
        }
        false
    }
}

/// Cached intermediate activations for exact analytical backpropagation.
pub struct ForwardCache {
    pub cond: TransitionCondition,
    pub u0: Vec<f32>,
    pub z1_hat: Vec<f32>,
    pub inv_std1: f32,
    pub n1: Vec<f32>,
    pub h1: Vec<f32>,
    pub z2_hat: Vec<f32>,
    pub inv_std2: f32,
    pub n2: Vec<f32>,
    pub a2: Vec<f32>,
    pub h2: Vec<f32>,
    pub v_heads: Vec<Vec<f32>>,
    pub y_norms: Vec<f32>,
    pub y_hats: Vec<Vec<f32>>,
}

/// Pure-Rust conditioned multi-head latent predictor (`RFC-JEPA-01`).
#[derive(Debug, Clone)]
pub struct MicroJepaPredictor {
    pub embed_dim: usize,
    pub cond_dim: usize,
    pub hidden_dim: usize,
    pub num_heads: usize,
    layout: ParamLayout,
    pub params: Vec<f32>,
}

impl MicroJepaPredictor {
    /// Default 384-dim BGE predictor (`1,331,587` `f32` parameters).
    pub fn new_default(seed: u64) -> Self {
        Self::new(
            EMBEDDING_DIM,
            COND_DIM,
            DEFAULT_HIDDEN_DIM,
            DEFAULT_NUM_HEADS,
            seed,
        )
    }

    pub fn new(
        embed_dim: usize,
        cond_dim: usize,
        hidden_dim: usize,
        num_heads: usize,
        seed: u64,
    ) -> Self {
        assert!(embed_dim > 0 && cond_dim > 0 && hidden_dim > 0 && num_heads > 0);
        let layout = ParamLayout::compute(embed_dim, cond_dim, hidden_dim, num_heads);
        let mut params = vec![0.0f32; layout.total_params];
        let mut rng = StdRng::seed_from_u64(seed);

        let in_dim = embed_dim + cond_dim;
        init_uniform(
            &mut rng,
            &mut params[layout.ec_off..layout.ec_off + layout.ec_len],
            0.15,
        );
        init_kaiming(
            &mut rng,
            &mut params[layout.w1_off..layout.w1_off + layout.w1_len],
            in_dim,
        );
        params[layout.g1_off..layout.g1_off + hidden_dim].fill(1.0);

        init_kaiming(
            &mut rng,
            &mut params[layout.w2_off..layout.w2_off + layout.w2_len],
            hidden_dim,
        );
        params[layout.g2_off..layout.g2_off + hidden_dim].fill(1.0);

        // Residual bottleneck projection scaled gently so h2 starts near h1.
        init_uniform(
            &mut rng,
            &mut params[layout.w3_off..layout.w3_off + layout.w3_len],
            (1.0 / (hidden_dim as f32).sqrt()) * 0.5,
        );

        for k in 0..num_heads {
            let (w_off, _b_off, a_off) = layout.head_offsets(k, embed_dim, hidden_dim);
            // Distinct initial head directions so leaky WTA breaks symmetry immediately.
            init_kaiming(
                &mut rng,
                &mut params[w_off..w_off + embed_dim * hidden_dim],
                hidden_dim,
            );
            params[a_off] = INITIAL_SKIP_ALPHA;
        }

        Self {
            embed_dim,
            cond_dim,
            hidden_dim,
            num_heads,
            layout,
            params,
        }
    }

    pub fn param_count(&self) -> usize {
        self.params.len()
    }

    pub fn weight_decay_mask(&self) -> Vec<bool> {
        (0..self.params.len())
            .map(|i| {
                self.layout
                    .apply_weight_decay(i, self.embed_dim, self.hidden_dim)
            })
            .collect()
    }

    /// Fast inference-only forward pass returning $K$ unit-normalized hypotheses.
    pub fn predict(&self, sx: &[f32], cond: TransitionCondition) -> Vec<Vec<f32>> {
        self.forward_with_cache(sx, cond).0
    }

    /// Forward pass retaining intermediate activations for analytical backprop.
    pub fn forward_with_cache(
        &self,
        sx: &[f32],
        cond: TransitionCondition,
    ) -> (Vec<Vec<f32>>, ForwardCache) {
        assert_eq!(sx.len(), self.embed_dim, "sx dimension mismatch");
        let d = self.embed_dim;
        let dc = self.cond_dim;
        let h = self.hidden_dim;
        let in_dim = d + dc;
        let l = &self.layout;
        let p = &self.params;

        // 1. u0 = [sx ; E_c[cond]]
        let mut u0 = Vec::with_capacity(in_dim);
        u0.extend_from_slice(sx);
        let c_idx = cond as usize;
        let ec_start = l.ec_off + c_idx * dc;
        u0.extend_from_slice(&p[ec_start..ec_start + dc]);

        // 2. z1 = W1 * u0 + b1 -> Centered LayerNorm 1 -> Clamped SiLU 1
        let z1 = linear_forward(
            &p[l.w1_off..l.w1_off + l.w1_len],
            &p[l.b1_off..l.b1_off + h],
            &u0,
            h,
            in_dim,
        );
        let (n1, z1_hat, inv_std1) = layernorm_forward(
            &z1,
            &p[l.g1_off..l.g1_off + h],
            &p[l.bt1_off..l.bt1_off + h],
        );
        let h1: Vec<f32> = n1.iter().copied().map(silu).collect();

        // 3. Residual block: h2 = h1 + W3 * SiLU(LN2(W2 * h1 + b2))
        let z2 = linear_forward(
            &p[l.w2_off..l.w2_off + l.w2_len],
            &p[l.b2_off..l.b2_off + h],
            &h1,
            h,
            h,
        );
        let (n2, z2_hat, inv_std2) = layernorm_forward(
            &z2,
            &p[l.g2_off..l.g2_off + h],
            &p[l.bt2_off..l.bt2_off + h],
        );
        let a2: Vec<f32> = n2.iter().copied().map(silu).collect();
        let mut h2 = h1.clone();
        matvec_add(&p[l.w3_off..l.w3_off + l.w3_len], &a2, &mut h2, h, h);

        // 4. Multi-head skip-gated output + L2 projection (`J-M3`).
        let mut v_heads = Vec::with_capacity(self.num_heads);
        let mut y_norms = Vec::with_capacity(self.num_heads);
        let mut y_hats = Vec::with_capacity(self.num_heads);

        for k in 0..self.num_heads {
            let (w_off, b_off, a_off) = l.head_offsets(k, d, h);
            let alpha = p[a_off];
            let v = linear_forward(&p[w_off..w_off + d * h], &p[b_off..b_off + d], &h2, d, h);
            let mut y_tilde = vec![0.0f32; d];
            let mut sq_sum = 0.0f32;
            for i in 0..d {
                let val = sx[i] + alpha * v[i];
                y_tilde[i] = val;
                sq_sum += val * val;
            }
            let r = sq_sum.sqrt();
            let y_hat = if r > L2_MIN_NORM {
                let inv_r = 1.0 / r;
                y_tilde.into_iter().map(|x| x * inv_r).collect()
            } else {
                vec![0.0f32; d]
            };
            v_heads.push(v);
            y_norms.push(r);
            y_hats.push(y_hat);
        }

        let out = y_hats.clone();
        let cache = ForwardCache {
            cond,
            u0,
            z1_hat,
            inv_std1,
            n1,
            h1,
            z2_hat,
            inv_std2,
            n2,
            a2,
            h2,
            v_heads,
            y_norms,
            y_hats,
        };
        (out, cache)
    }

    /// Accumulate analytical parameter gradients for one cached sample given `dL / d(y_hat[k])`.
    pub fn backward(&self, cache: &ForwardCache, d_y_hats: &[Vec<f32>], grads: &mut [f32]) {
        assert_eq!(grads.len(), self.params.len());
        assert_eq!(d_y_hats.len(), self.num_heads);

        let d = self.embed_dim;
        let dc = self.cond_dim;
        let h = self.hidden_dim;
        let in_dim = d + dc;
        let l = &self.layout;
        let p = &self.params;

        let mut dh2 = vec![0.0f32; h];

        // 4. Heads backward + Clamped L2-projection Jacobian (`J-M3`).
        for (k, g) in d_y_hats.iter().enumerate().take(self.num_heads) {
            let r = cache.y_norms[k];
            if r <= L2_MIN_NORM {
                // J-M3: emit exact zero gradient when ||y_tilde||_2 <= 1e-6.
                continue;
            }
            let y_hat = &cache.y_hats[k];
            let dot_yg: f32 = y_hat.iter().zip(g).map(|(y, gi)| y * gi).sum();
            let inv_r = 1.0 / r;

            let (w_off, b_off, a_off) = l.head_offsets(k, d, h);
            let alpha = p[a_off];
            let v = &cache.v_heads[k];

            let mut d_alpha = 0.0f32;
            for i in 0..d {
                let dy_tilde = (g[i] - y_hat[i] * dot_yg) * inv_r;
                if dy_tilde == 0.0 {
                    continue;
                }
                d_alpha += dy_tilde * v[i];
                let dv = alpha * dy_tilde;
                grads[b_off + i] += dv;

                let w_row_off = w_off + i * h;
                let w_row = &p[w_row_off..w_row_off + h];
                let gw_row = &mut grads[w_row_off..w_row_off + h];
                for j in 0..h {
                    gw_row[j] += dv * cache.h2[j];
                    dh2[j] += w_row[j] * dv;
                }
            }
            grads[a_off] += d_alpha;
        }

        // 3. Residual bottleneck backward (`h2 = h1 + W3 * a2`).
        let mut dh1 = dh2.clone();
        let mut da2 = vec![0.0f32; h];
        for (i, &dh2_i) in dh2.iter().enumerate().take(h) {
            if dh2_i == 0.0 {
                continue;
            }
            let w3_row_off = l.w3_off + i * h;
            let w3_row = &p[w3_row_off..w3_row_off + h];
            let gw3_row = &mut grads[w3_row_off..w3_row_off + h];
            for j in 0..h {
                gw3_row[j] += dh2_i * cache.a2[j];
                da2[j] += w3_row[j] * dh2_i;
            }
        }

        let dn2: Vec<f32> = da2
            .iter()
            .zip(&cache.n2)
            .map(|(&da, &n)| da * silu_grad(n))
            .collect();
        let (dg2, dbt2) = grads[l.g2_off..l.g2_off + 2 * h].split_at_mut(h);
        let dz2 = layernorm_backward(
            &dn2,
            &cache.z2_hat,
            cache.inv_std2,
            &p[l.g2_off..l.g2_off + h],
            dg2,
            dbt2,
        );

        for i in 0..h {
            let dz = dz2[i];
            if dz == 0.0 {
                continue;
            }
            grads[l.b2_off + i] += dz;
            let w2_row_off = l.w2_off + i * h;
            let w2_row = &p[w2_row_off..w2_row_off + h];
            let gw2_row = &mut grads[w2_row_off..w2_row_off + h];
            for j in 0..h {
                gw2_row[j] += dz * cache.h1[j];
                dh1[j] += w2_row[j] * dz;
            }
        }

        // 2. First block backward (`h1 = SiLU(LN1(W1 * u0 + b1))`).
        let dn1: Vec<f32> = dh1
            .iter()
            .zip(&cache.n1)
            .map(|(&dh, &n)| dh * silu_grad(n))
            .collect();
        let (dg1, dbt1) = grads[l.g1_off..l.g1_off + 2 * h].split_at_mut(h);
        let dz1 = layernorm_backward(
            &dn1,
            &cache.z1_hat,
            cache.inv_std1,
            &p[l.g1_off..l.g1_off + h],
            dg1,
            dbt1,
        );

        let c_idx = cache.cond as usize;
        let ec_grad_start = l.ec_off + c_idx * dc;
        for i in 0..h {
            let dz = dz1[i];
            if dz == 0.0 {
                continue;
            }
            grads[l.b1_off + i] += dz;
            let w1_row_off = l.w1_off + i * in_dim;
            let w1_row_cond: Vec<f32> = p[w1_row_off + d..w1_row_off + in_dim].to_vec();
            {
                let gw1_row = &mut grads[w1_row_off..w1_row_off + in_dim];
                for (gw, &u0_m) in gw1_row.iter_mut().zip(&cache.u0[..in_dim]) {
                    *gw += dz * u0_m;
                }
            }
            for c_dim in 0..dc {
                grads[ec_grad_start + c_dim] += w1_row_cond[c_dim] * dz;
            }
        }
    }

    pub fn to_cjep_bytes(&self) -> Vec<u8> {
        encode_cjep(
            ARCH_VERSION_ASSOCIATIVE,
            self.embed_dim as u32,
            self.hidden_dim as u32,
            self.num_heads as u32,
            self.cond_dim as u32,
            &self.params,
        )
    }

    pub fn from_cjep_bytes(bytes: &[u8]) -> Result<Self> {
        let decoded = decode_cjep(bytes)?;
        ensure!(
            decoded.arch_version == ARCH_VERSION_ASSOCIATIVE,
            "unsupported MicroJepaPredictor arch_version {} (expected {})",
            decoded.arch_version,
            ARCH_VERSION_ASSOCIATIVE
        );
        let embed_dim = decoded.embed_dim as usize;
        let hidden_dim = decoded.hidden_dim as usize;
        let num_heads = decoded.num_heads as usize;
        let cond_dim = decoded.cond_dim as usize;
        ensure!(
            embed_dim > 0 && hidden_dim > 0 && num_heads > 0 && cond_dim > 0,
            "invalid zero dimension in CJEP header"
        );
        let layout = ParamLayout::compute(embed_dim, cond_dim, hidden_dim, num_heads);
        ensure!(
            decoded.params.len() == layout.total_params,
            "CJEP param count {} does not match architecture layout {}",
            decoded.params.len(),
            layout.total_params
        );
        Ok(Self {
            embed_dim,
            cond_dim,
            hidden_dim,
            num_heads,
            layout,
            params: decoded.params,
        })
    }
}

/// Transient AdamW optimizer allocated only during Dream training bursts (`RFC-JEPA-01` §2.2).
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    step: u32,
    m: Vec<f32>,
    v: Vec<f32>,
    decay_mask: Vec<bool>,
}

impl AdamW {
    pub fn new(param_count: usize, decay_mask: Vec<bool>, lr: f32, weight_decay: f32) -> Self {
        assert_eq!(param_count, decay_mask.len());
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay,
            max_grad_norm: 1.0,
            step: 0,
            m: vec![0.0f32; param_count],
            v: vec![0.0f32; param_count],
            decay_mask,
        }
    }

    pub fn step(&mut self, params: &mut [f32], grads: &mut [f32]) {
        assert_eq!(params.len(), self.m.len());
        assert_eq!(grads.len(), self.m.len());

        // Global L2 gradient clipping (`max_grad_norm = 1.0`, `f64` norm guard `MSG-026` §3).
        let grad_norm = clip_grad_norm_in_place(grads, self.max_grad_norm);
        if !grad_norm.is_finite() {
            return;
        }

        self.step = self.step.saturating_add(1);
        let t = self.step as i32;
        let b1_corr = 1.0 - self.beta1.powi(t);
        let b2_corr = 1.0 - self.beta2.powi(t);

        for i in 0..params.len() {
            let g = grads[i];
            if self.decay_mask[i] && self.weight_decay > 0.0 {
                params[i] *= 1.0 - self.lr * self.weight_decay;
            }
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g);
            let m_hat = self.m[i] / b1_corr;
            let v_hat = self.v[i] / b2_corr;
            params[i] -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
        }
    }
}

// ---------------------------------------------------------------------------
// Pure numerical primitives (`J-M4`)
// ---------------------------------------------------------------------------

#[inline]
pub fn silu(x: f32) -> f32 {
    let xc = x.clamp(-80.0, 80.0);
    let sig = 1.0 / (1.0 + (-xc).exp());
    x * sig
}

#[inline]
pub fn silu_grad(x: f32) -> f32 {
    let xc = x.clamp(-80.0, 80.0);
    let sig = 1.0 / (1.0 + (-xc).exp());
    sig * (1.0 + x * (1.0 - sig))
}

fn linear_forward(w: &[f32], b: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = b.to_vec();
    matvec_add(w, x, &mut out, out_dim, in_dim);
    out
}

fn matvec_add(w: &[f32], x: &[f32], out: &mut [f32], out_dim: usize, in_dim: usize) {
    for (i, out_i) in out.iter_mut().enumerate().take(out_dim) {
        let row = &w[i * in_dim..(i + 1) * in_dim];
        let mut acc = 0.0f32;
        for j in 0..in_dim {
            acc += row[j] * x[j];
        }
        *out_i += acc;
    }
}

/// Centered two-pass LayerNorm (`J-M4`): never uses `E[x^2] - mu^2`.
fn layernorm_forward(z: &[f32], gamma: &[f32], beta: &[f32]) -> (Vec<f32>, Vec<f32>, f32) {
    let h = z.len() as f32;
    let mean = z.iter().sum::<f32>() / h;
    let var = z
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / h;
    let inv_std = 1.0 / (var + LN_EPS).sqrt();
    let mut z_hat = Vec::with_capacity(z.len());
    let mut out = Vec::with_capacity(z.len());
    for i in 0..z.len() {
        let zh = (z[i] - mean) * inv_std;
        z_hat.push(zh);
        out.push(gamma[i] * zh + beta[i]);
    }
    (out, z_hat, inv_std)
}

/// Exact 3-term analytical LayerNorm backward pass (`J-M4`).
fn layernorm_backward(
    dn: &[f32],
    z_hat: &[f32],
    inv_std: f32,
    gamma: &[f32],
    d_gamma: &mut [f32],
    d_beta: &mut [f32],
) -> Vec<f32> {
    let n = dn.len();
    let nf = n as f32;
    let mut dz_hat = Vec::with_capacity(n);
    let mut sum_dzh = 0.0f32;
    let mut sum_dzh_zh = 0.0f32;

    for i in 0..n {
        d_gamma[i] += dn[i] * z_hat[i];
        d_beta[i] += dn[i];
        let dzh = dn[i] * gamma[i];
        sum_dzh += dzh;
        sum_dzh_zh += dzh * z_hat[i];
        dz_hat.push(dzh);
    }

    let mean_dzh = sum_dzh / nf;
    let mean_dzh_zh = sum_dzh_zh / nf;
    let mut dz = Vec::with_capacity(n);
    for i in 0..n {
        dz.push(inv_std * (dz_hat[i] - mean_dzh - z_hat[i] * mean_dzh_zh));
    }
    dz
}

fn init_kaiming(rng: &mut StdRng, slice: &mut [f32], fan_in: usize) {
    let bound = (3.0f32 / (fan_in as f32)).sqrt();
    for x in slice.iter_mut() {
        *x = rng.gen_range(-bound..bound);
    }
}

fn init_uniform(rng: &mut StdRng, slice: &mut [f32], bound: f32) {
    for x in slice.iter_mut() {
        *x = rng.gen_range(-bound..bound);
    }
}

/// Global L2 gradient norm clipper with `f64` squared-norm accumulation and `NaN`/`Inf`
/// zeroing circuit breaker (`arXiv:2610.39302` Table 8, `RFC-PLATONIC-01` §1.2, `MSG-026` §3).
pub fn clip_grad_norm_in_place(grads: &mut [f32], max_norm: f32) -> f32 {
    let sq_sum: f64 = grads.iter().map(|&g| (g as f64) * (g as f64)).sum();
    if !sq_sum.is_finite() {
        grads.fill(0.0);
        return f32::NAN;
    }
    let norm_f64 = sq_sum.sqrt();
    if !norm_f64.is_finite() {
        grads.fill(0.0);
        return f32::NAN;
    }
    let max_f64 = max_norm as f64;
    if norm_f64 > max_f64 && norm_f64 > 0.0 && max_f64 >= 0.0 {
        let scale_f64 = max_f64 / (norm_f64 + 1e-12);
        for g in grads.iter_mut() {
            *g = ((*g as f64) * scale_f64) as f32;
        }
    }
    norm_f64.min(f32::MAX as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_grad_norm_handles_extreme_f32_spikes_and_nan_breaker() {
        // `2e20^2 = 4e40 > f32::MAX (3.4e38)`: f32 squared sum would overflow to +Inf,
        // whereas f64 accumulation + f64 scale multiply rescales cleanly to unit norm!
        let mut spike = vec![3.0e20_f32, -4.0e20_f32];
        let raw_norm = clip_grad_norm_in_place(&mut spike, 1.0);
        assert!(raw_norm.is_finite());
        assert!((spike[0] - 0.6).abs() < 1e-5, "spike[0]={}", spike[0]);
        assert!((spike[1] + 0.8).abs() < 1e-5, "spike[1]={}", spike[1]);

        // NaN/Inf circuit breaker zeroes grads and prevents AdamW from corrupting params.
        let mut params = vec![1.25_f32, -0.75_f32];
        let mut bad_grads = vec![0.5_f32, f32::NAN];
        let mut opt = AdamW::new(2, vec![true, true], 1e-2, 1e-2);
        opt.step(&mut params, &mut bad_grads);
        assert_eq!(bad_grads, vec![0.0, 0.0]);
        assert_eq!(params, vec![1.25_f32, -0.75_f32]);
    }
}
