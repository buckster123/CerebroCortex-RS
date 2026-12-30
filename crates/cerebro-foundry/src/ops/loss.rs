//! Differentiable loss functions & exact analytical gradients (`CHARTER.md` `D24`, `RFC-KLM-02` §1.1 #4):
//! 1. 17-point trapezoidal Epps–Pulley `SIGReg` (`sigreg_epps_pulley_loss_and_grad`)
//! 2. Smooth cosine-distance JEPA loss (`cosine_distance_loss_and_grad`)
//! 3. Log-sum-exp stable Cross-Entropy (`cross_entropy_loss_and_grad`)
//! 4. Binary Cross-Entropy with Logits (`bce_with_logits_loss_and_grad`)
//! 5. Smooth Huber / L1-L2 velocity loss (`huber_loss_and_grad`)

use crate::tensor::{FoundryRng, TensorMut, TensorView};

pub const DEFAULT_SIGREG_SLICES: usize = 128;
const EP_NUM_NODES: usize = 17;
const EP_T_MAX: f64 = 3.0;

/// 17-point trapezoidal Epps–Pulley `SIGReg` empirical characteristic-function distance against
/// $\mathcal{N}(0, I_D)$ using deterministic zero-crate [`FoundryRng`] (`RFC-KLM-02` §1.1 #4).
pub fn sigreg_epps_pulley_loss_and_grad(
    latents: &TensorView<'_>,
    num_slices: usize,
    seed: u64,
    grad_out: &mut TensorMut<'_>,
) -> f32 {
    sigreg_epps_pulley_loss_and_grad_f64(latents, num_slices, seed, grad_out) as f32
}

pub fn sigreg_epps_pulley_loss_and_grad_f64(
    latents: &TensorView<'_>,
    num_slices: usize,
    seed: u64,
    grad_out: &mut TensorMut<'_>,
) -> f64 {
    assert_eq!(grad_out.rows, latents.rows);
    assert_eq!(grad_out.cols, latents.cols);
    grad_out.fill(0.0);

    let b_len = latents.rows;
    let dim = latents.cols;
    if b_len == 0 || dim == 0 || num_slices == 0 {
        return 0.0;
    }

    let dt = (2.0 * EP_T_MAX) / ((EP_NUM_NODES - 1) as f64);
    let mut nodes_t = [0.0f64; EP_NUM_NODES];
    let mut phi_target = [0.0f64; EP_NUM_NODES];
    let mut alpha_w = [0.0f64; EP_NUM_NODES];
    for k in 0..EP_NUM_NODES {
        let t = -EP_T_MAX + (k as f64) * dt;
        let trap = if k == 0 || k + 1 == EP_NUM_NODES {
            0.5
        } else {
            1.0
        };
        nodes_t[k] = t;
        phi_target[k] = (-0.5 * t * t).exp();
        alpha_w[k] = dt * trap * (-t * t).exp();
    }

    let mut rng = FoundryRng::new(seed);
    let inv_b = 1.0 / (b_len as f64);
    let inv_m = 1.0 / (num_slices as f64);
    let grad_prefactor = 2.0 * inv_m * inv_b;

    let mut total_loss = 0.0f64;
    let mut u_dir = vec![0.0f64; dim];
    let mut cos_table = vec![[0.0f64; EP_NUM_NODES]; b_len];
    let mut sin_table = vec![[0.0f64; EP_NUM_NODES]; b_len];
    let mut grad_acc = vec![0.0f64; b_len * dim];

    for _ in 0..num_slices {
        sample_unit_direction(&mut rng, &mut u_dir);

        let mut c_mean = [0.0f64; EP_NUM_NODES];
        let mut s_mean = [0.0f64; EP_NUM_NODES];

        for b in 0..b_len {
            let zb = latents.row(b);
            let mut dot = 0.0f64;
            for d in 0..dim {
                dot += (zb[d] as f64) * u_dir[d];
            }
            for k in 0..EP_NUM_NODES {
                let (s, c) = (nodes_t[k] * dot).sin_cos();
                cos_table[b][k] = c;
                sin_table[b][k] = s;
                c_mean[k] += c * inv_b;
                s_mean[k] += s * inv_b;
            }
        }

        let mut slice_loss = 0.0f64;
        let mut dc = [0.0f64; EP_NUM_NODES];
        for k in 0..EP_NUM_NODES {
            let diff_c = c_mean[k] - phi_target[k];
            dc[k] = diff_c;
            slice_loss += alpha_w[k] * (diff_c * diff_c + s_mean[k] * s_mean[k]);
        }
        total_loss += slice_loss * inv_m;

        for b in 0..b_len {
            let mut g_proj = 0.0f64;
            for k in 0..EP_NUM_NODES {
                let term = -dc[k] * sin_table[b][k] + s_mean[k] * cos_table[b][k];
                g_proj += alpha_w[k] * nodes_t[k] * term;
            }
            let scale = grad_prefactor * g_proj;
            let gb = &mut grad_acc[b * dim..(b + 1) * dim];
            for d in 0..dim {
                gb[d] += scale * u_dir[d];
            }
        }
    }

    for (dst, &g) in grad_out.data.iter_mut().zip(grad_acc.iter()) {
        *dst = g as f32;
    }
    total_loss
}

fn sample_unit_direction(rng: &mut FoundryRng, out: &mut [f64]) {
    let mut sq = 0.0f64;
    let mut i = 0;
    while i < out.len() {
        let (a, b) = rng.normal_pair_f32();
        let af = a as f64;
        out[i] = af;
        sq += af * af;
        if i + 1 < out.len() {
            let bf = b as f64;
            out[i + 1] = bf;
            sq += bf * bf;
        }
        i += 2;
    }
    let inv = if sq > 1e-24 {
        1.0 / sq.sqrt()
    } else {
        out[0] = 1.0;
        1.0
    };
    for v in out.iter_mut() {
        *v *= inv;
    }
}

/// Mean smooth cosine-distance JEPA loss $\frac{1}{B}\sum_b \left(1 - \frac{\langle p_b, t_b\rangle}{\sqrt{\|p_b\|^2+\epsilon^2}\sqrt{\|t_b\|^2+\epsilon^2}}\right)$
/// and analytical gradient w.r.t. prediction `pred`.
pub fn cosine_distance_loss_and_grad(
    pred: &TensorView<'_>,
    target: &TensorView<'_>,
    eps_sq: f32,
    grad_pred: &mut TensorMut<'_>,
) -> f32 {
    cosine_distance_loss_and_grad_f64(pred, target, eps_sq, grad_pred) as f32
}

pub fn cosine_distance_loss_and_grad_f64(
    pred: &TensorView<'_>,
    target: &TensorView<'_>,
    eps_sq: f32,
    grad_pred: &mut TensorMut<'_>,
) -> f64 {
    assert_eq!(pred.rows, target.rows);
    assert_eq!(pred.cols, target.cols);
    assert_eq!(grad_pred.rows, pred.rows);
    assert_eq!(grad_pred.cols, pred.cols);

    if pred.rows == 0 || pred.cols == 0 {
        grad_pred.fill(0.0);
        return 0.0;
    }

    let inv_b = 1.0 / (pred.rows as f64);
    let eps2 = (eps_sq.max(1e-12)) as f64;
    let mut loss_sum = 0.0f64;

    for r in 0..pred.rows {
        let pr = pred.row(r);
        let tr = target.row(r);
        let gr = grad_pred.row_mut(r);

        let mut p2 = eps2;
        let mut t2 = eps2;
        let mut dot = 0.0f64;
        for d in 0..pred.cols {
            let pv = pr[d] as f64;
            let tv = tr[d] as f64;
            p2 += pv * pv;
            t2 += tv * tv;
            dot += pv * tv;
        }
        let inv_rp = 1.0 / p2.sqrt();
        let inv_rt = 1.0 / t2.sqrt();
        let cos = dot * inv_rp * inv_rt;
        loss_sum += 1.0 - cos;

        for d in 0..pred.cols {
            let p_hat = (pr[d] as f64) * inv_rp;
            let t_hat = (tr[d] as f64) * inv_rt;
            gr[d] = (-inv_b * inv_rp * (t_hat - cos * p_hat)) as f32;
        }
    }

    loss_sum * inv_b
}

/// Mean log-sum-exp stable categorical cross-entropy loss over `[rows, vocab]` logits and `targets` class indices.
pub fn cross_entropy_loss_and_grad(
    logits: &TensorView<'_>,
    targets: &[usize],
    grad_logits: &mut TensorMut<'_>,
) -> f32 {
    cross_entropy_loss_and_grad_f64(logits, targets, grad_logits) as f32
}

pub fn cross_entropy_loss_and_grad_f64(
    logits: &TensorView<'_>,
    targets: &[usize],
    grad_logits: &mut TensorMut<'_>,
) -> f64 {
    assert_eq!(logits.rows, targets.len());
    assert_eq!(grad_logits.rows, logits.rows);
    assert_eq!(grad_logits.cols, logits.cols);

    if logits.rows == 0 || logits.cols == 0 {
        grad_logits.fill(0.0);
        return 0.0;
    }

    let inv_b = 1.0 / (logits.rows as f64);
    let mut loss_sum = 0.0f64;

    for (r, &tgt) in targets.iter().enumerate() {
        assert!(tgt < logits.cols, "target class {tgt} >= {}", logits.cols);
        let lr = logits.row(r);
        let gr = grad_logits.row_mut(r);

        let mut max_l = f64::NEG_INFINITY;
        for &v in lr {
            let vf = v as f64;
            if vf > max_l {
                max_l = vf;
            }
        }
        let mut sum_exp = 0.0f64;
        for &v in lr {
            sum_exp += ((v as f64) - max_l).exp();
        }
        let log_z = max_l + sum_exp.ln();
        loss_sum += log_z - (lr[tgt] as f64);

        let inv_sum = 1.0 / sum_exp;
        for j in 0..logits.cols {
            let p = ((lr[j] as f64) - max_l).exp() * inv_sum;
            let indicator = if j == tgt { 1.0 } else { 0.0 };
            gr[j] = ((p - indicator) * inv_b) as f32;
        }
    }

    loss_sum * inv_b
}

/// Mean numerically-stable binary cross-entropy with logits over `[rows, cols]`.
pub fn bce_with_logits_loss_and_grad(
    logits: &TensorView<'_>,
    targets: &TensorView<'_>,
    grad_logits: &mut TensorMut<'_>,
) -> f32 {
    bce_with_logits_loss_and_grad_f64(logits, targets, grad_logits) as f32
}

pub fn bce_with_logits_loss_and_grad_f64(
    logits: &TensorView<'_>,
    targets: &TensorView<'_>,
    grad_logits: &mut TensorMut<'_>,
) -> f64 {
    assert_eq!(logits.rows, targets.rows);
    assert_eq!(logits.cols, targets.cols);
    assert_eq!(grad_logits.rows, logits.rows);
    assert_eq!(grad_logits.cols, logits.cols);

    let n = logits.len();
    if n == 0 {
        return 0.0;
    }
    let inv_n = 1.0 / (n as f64);
    let mut loss_sum = 0.0f64;

    for i in 0..n {
        let x = logits.data[i] as f64;
        let y = targets.data[i] as f64;
        // `max(x, 0) - x*y + ln(1 + exp(-|x|))`
        let loss_i = x.max(0.0) - x * y + (1.0 + (-x.abs()).exp()).ln();
        loss_sum += loss_i;
        let sig = 1.0 / (1.0 + (-x).exp());
        grad_logits.data[i] = ((sig - y) * inv_n) as f32;
    }

    loss_sum * inv_n
}

/// Mean smooth Pseudo-Huber loss $\frac{1}{N}\sum_i \delta^2\left(\sqrt{1 + ((p_i - t_i)/\delta)^2} - 1\right)$
/// ($C^\infty$ smooth everywhere for exact second-order/finite-difference parity & `MeanFlow` velocity matching).
pub fn huber_loss_and_grad(
    pred: &TensorView<'_>,
    target: &TensorView<'_>,
    delta: f32,
    grad_pred: &mut TensorMut<'_>,
) -> f32 {
    huber_loss_and_grad_f64(pred, target, delta, grad_pred) as f32
}

pub fn huber_loss_and_grad_f64(
    pred: &TensorView<'_>,
    target: &TensorView<'_>,
    delta: f32,
    grad_pred: &mut TensorMut<'_>,
) -> f64 {
    assert_eq!(pred.rows, target.rows);
    assert_eq!(pred.cols, target.cols);
    assert_eq!(grad_pred.rows, pred.rows);
    assert_eq!(grad_pred.cols, pred.cols);

    let n = pred.len();
    if n == 0 {
        return 0.0;
    }
    let d = (delta.max(1e-6)) as f64;
    let d2 = d * d;
    let inv_n = 1.0 / (n as f64);
    let mut loss_sum = 0.0f64;

    for i in 0..n {
        let r = (pred.data[i] as f64) - (target.data[i] as f64);
        let u = r / d;
        let root = (1.0 + u * u).sqrt();
        loss_sum += d2 * (root - 1.0);
        grad_pred.data[i] = ((r / root) * inv_n) as f32;
    }

    loss_sum * inv_n
}
