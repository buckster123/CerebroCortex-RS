//! Pure-Rust Sketched Isotropic Gaussian Regularization (`SIGReg`, Epps–Pulley characteristic
//! function test, Balestriero & LeCun `LeJEPA`, `CHARTER.md` `D18`, Slice `I4`).
//!
//! Prevents representation collapse in self-supervised / small-batch JEPA & cross-modal bridge
//! training **without** an EMA teacher, stop-gradient heuristics, or $O(D^3)$ covariance inversion:
//! 1. Projects a batch of pre-norm latents $Z \in \mathbb{R}^{B \times D}$ onto $M$ random unit
//!    directions $u_m \in \mathbb{S}^{D-1}$: $p_{b, m} = \langle z_b, u_m \rangle$.
//! 2. Evaluates the 17-point trapezoidal Epps–Pulley empirical characteristic function (ECF)
//!    distance on $t_k \in [-3.0, 3.0]$ with Gaussian weight $w(t) = e^{-t^2}$ against $\mathcal{N}(0, 1)$
//!    ($\phi_0(t) = e^{-t^2 / 2}$):
//!    $$\mathcal{L}_{\text{SIGReg}}(Z) = \frac{1}{M} \sum_{m=0}^{M-1} \sum_{k=0}^{16} \alpha_k \left[ (C_{m,k} - e^{-t_k^2/2})^2 + S_{m,k}^2 \right]$$
//! 3. Emits exact analytical gradients $\nabla_{z_b} \mathcal{L}_{\text{SIGReg}} \in \mathbb{R}^D$
//!    ($C^\infty$ smooth everywhere, zero division-by-norm singularities).

use rand::{rngs::StdRng, Rng, SeedableRng};

pub const DEFAULT_SIGREG_SLICES: usize = 128;
pub const DEFAULT_SIGREG_LAMBDA: f32 = 0.15;
const EP_NUM_NODES: usize = 17;
const EP_T_MAX: f32 = 3.0;

/// Compute the 17-point Epps–Pulley `SIGReg` loss and exact analytical gradients $\partial \mathcal{L} / \partial z_b$
/// for a mini-batch of $B$ $D$-dimensional pre-norm latent vectors.
pub fn sigreg_epps_pulley_loss(
    latents: &[Vec<f32>],
    num_slices: usize,
    seed: u64,
) -> (f32, Vec<Vec<f32>>) {
    let b_len = latents.len();
    if b_len == 0 {
        return (0.0, Vec::new());
    }
    let dim = latents[0].len();
    let mut grads = vec![vec![0.0f32; dim]; b_len];
    if dim == 0 || num_slices == 0 || latents.iter().any(|z| z.len() != dim) {
        return (0.0, grads);
    }

    // Precompute the 17 symmetric quadrature nodes `t_k in [-3.0, 3.0]`, target CF `exp(-t_k^2 / 2)`,
    // and trapezoidal Gaussian quadrature weights `alpha_k = dt * trap_k * exp(-t_k^2)`.
    let dt = (2.0 * EP_T_MAX) / ((EP_NUM_NODES - 1) as f32);
    let mut nodes_t = [0.0f32; EP_NUM_NODES];
    let mut phi_target = [0.0f32; EP_NUM_NODES];
    let mut alpha_w = [0.0f32; EP_NUM_NODES];
    for k in 0..EP_NUM_NODES {
        let t = -EP_T_MAX + (k as f32) * dt;
        let trap = if k == 0 || k + 1 == EP_NUM_NODES {
            0.5
        } else {
            1.0
        };
        nodes_t[k] = t;
        phi_target[k] = (-0.5 * t * t).exp();
        alpha_w[k] = dt * trap * (-t * t).exp();
    }

    // Sample `M` unit directions on `S^{D-1}` via Marsaglia / Box-Muller Gaussian draws + L2 norm.
    let mut rng = StdRng::seed_from_u64(seed);
    let inv_b = 1.0 / (b_len as f32);
    let inv_m = 1.0 / (num_slices as f32);
    let grad_prefactor = 2.0 * inv_m * inv_b;

    let mut total_loss = 0.0f32;
    let mut u_dir = vec![0.0f32; dim];
    let mut proj = vec![0.0f32; b_len];
    let mut cos_table = vec![[0.0f32; EP_NUM_NODES]; b_len];
    let mut sin_table = vec![[0.0f32; EP_NUM_NODES]; b_len];

    for _ in 0..num_slices {
        sample_unit_direction(&mut rng, &mut u_dir);

        let mut c_mean = [0.0f32; EP_NUM_NODES];
        let mut s_mean = [0.0f32; EP_NUM_NODES];

        for b in 0..b_len {
            let zb = &latents[b];
            let mut dot = 0.0f32;
            for d in 0..dim {
                dot += zb[d] * u_dir[d];
            }
            proj[b] = dot;
            for k in 0..EP_NUM_NODES {
                let angle = nodes_t[k] * dot;
                let (s, c) = angle.sin_cos();
                cos_table[b][k] = c;
                sin_table[b][k] = s;
                c_mean[k] += c * inv_b;
                s_mean[k] += s * inv_b;
            }
        }

        let mut slice_loss = 0.0f32;
        let mut dc = [0.0f32; EP_NUM_NODES];
        for k in 0..EP_NUM_NODES {
            let diff_c = c_mean[k] - phi_target[k];
            dc[k] = diff_c;
            slice_loss += alpha_w[k] * (diff_c * diff_c + s_mean[k] * s_mean[k]);
        }
        total_loss += slice_loss * inv_m;

        for b in 0..b_len {
            let mut g_proj = 0.0f32;
            for k in 0..EP_NUM_NODES {
                let term = -dc[k] * sin_table[b][k] + s_mean[k] * cos_table[b][k];
                g_proj += alpha_w[k] * nodes_t[k] * term;
            }
            let scale = grad_prefactor * g_proj;
            let gb = &mut grads[b];
            for d in 0..dim {
                gb[d] += scale * u_dir[d];
            }
        }
    }

    (total_loss, grads)
}

fn sample_unit_direction(rng: &mut StdRng, out: &mut [f32]) {
    let mut sq_norm = 0.0f32;
    let mut i = 0usize;
    while i < out.len() {
        // Box-Muller pair of standard normal draws.
        let u1 = rng.gen_range(1e-7f32..1.0f32);
        let u2 = rng.gen_range(0.0f32..std::f32::consts::TAU);
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = u2.sin_cos();
        out[i] = r * c;
        sq_norm += out[i] * out[i];
        if i + 1 < out.len() {
            out[i + 1] = r * s;
            sq_norm += out[i + 1] * out[i + 1];
        }
        i += 2;
    }
    let inv = if sq_norm > 1e-12 {
        1.0 / sq_norm.sqrt()
    } else {
        out[0] = 1.0;
        1.0
    };
    for v in out.iter_mut() {
        *v *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigreg_analytical_gradients_match_central_finite_differences() {
        let mut rng = StdRng::seed_from_u64(42);
        let b = 6usize;
        let d = 5usize;
        let mut latents: Vec<Vec<f32>> = (0..b)
            .map(|_| (0..d).map(|_| rng.gen_range(-1.8..1.8)).collect())
            .collect();

        let (loss0, grads) = sigreg_epps_pulley_loss(&latents, 64, 2026);
        assert!(loss0 > 0.0 && loss0.is_finite());

        let eps = 1e-3f32;
        for bi in 0..b {
            for di in 0..d {
                let orig = latents[bi][di];
                latents[bi][di] = orig + eps;
                let (lp, _) = sigreg_epps_pulley_loss(&latents, 64, 2026);
                latents[bi][di] = orig - eps;
                let (lm, _) = sigreg_epps_pulley_loss(&latents, 64, 2026);
                latents[bi][di] = orig;

                let num = (lp - lm) / (2.0 * eps);
                let ana = grads[bi][di];
                let err = (ana - num).abs();
                assert!(
                    err < 1.5e-3,
                    "SIGReg grad mismatch at [{bi},{di}]: analytical={ana} numerical={num} err={err}"
                );
            }
        }
    }

    #[test]
    fn sigreg_penalizes_collapsed_cloud_and_drives_toward_isotropic_gaussian() {
        use crate::jepa::AdamW;

        let b = 32usize;
        let d = 6usize;
        let mut rng = StdRng::seed_from_u64(99);

        // Start from a badly collapsed, off-center point cloud (`var ~ 0.0003`, `mean ~ 0.6`).
        let mut flat_params = Vec::with_capacity(b * d);
        for _ in 0..b {
            for di in 0..d {
                let center = if di % 2 == 0 { 0.65 } else { -0.55 };
                flat_params.push(center + rng.gen_range(-0.03..0.03));
            }
        }

        let to_cloud =
            |p: &[f32]| -> Vec<Vec<f32>> { p.chunks(d).map(|row| row.to_vec()).collect() };

        let (initial_loss, _) = sigreg_epps_pulley_loss(&to_cloud(&flat_params), 128, 777);
        let mut opt = AdamW::new(b * d, vec![false; b * d], 0.08, 0.0);
        let mut flat_grads = vec![0.0f32; b * d];

        for step in 0..160u64 {
            let cloud = to_cloud(&flat_params);
            let (_, grads) = sigreg_epps_pulley_loss(&cloud, 64, 1000 + step);
            for (bi, row) in grads.iter().enumerate() {
                flat_grads[bi * d..(bi + 1) * d].copy_from_slice(row);
            }
            opt.step(&mut flat_params, &mut flat_grads);
        }

        let final_cloud = to_cloud(&flat_params);
        let (final_loss, _) = sigreg_epps_pulley_loss(&final_cloud, 128, 777);

        assert!(
            final_loss < initial_loss * 0.15,
            "SIGReg must dramatically reduce collapse loss: initial={initial_loss} -> final={final_loss}"
        );

        // Verify empirical mean ~ 0 and average coordinate variance expanded from ~0.0003 to ~1.0!
        let mut mean_abs = 0.0f32;
        let mut avg_var = 0.0f32;
        for di in 0..d {
            let mu = final_cloud.iter().map(|z| z[di]).sum::<f32>() / (b as f32);
            let var = final_cloud
                .iter()
                .map(|z| {
                    let diff = z[di] - mu;
                    diff * diff
                })
                .sum::<f32>()
                / (b as f32);
            mean_abs += mu.abs() / (d as f32);
            avg_var += var / (d as f32);
        }
        assert!(mean_abs < 0.20, "mean_abs={mean_abs} should approach 0");
        assert!(
            (0.65..1.45).contains(&avg_var),
            "avg_var={avg_var} should approach unit variance"
        );
    }

    #[test]
    fn sigreg_scale_invariant_across_batch_sizes() {
        // `arXiv:2610.39302` Table 14 guard (`RFC-PLATONIC-01` §1.1):
        // Scaling batch size 16x (`B = 32` -> `B = 512`) on shifted non-isotropic N(0.4, 0.25 I_16)
        // must NOT inflate SIGReg loss by 16x, and per-sample gradient RMS must scale as ~1/B.
        let d = 16usize;
        let sample_cloud = |b: usize, seed: u64| -> Vec<Vec<f32>> {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut out = Vec::with_capacity(b);
            for _ in 0..b {
                let mut row = vec![0.0f32; d];
                let mut i = 0usize;
                while i < d {
                    let u1 = rng.gen_range(1e-7f32..1.0f32);
                    let u2 = rng.gen_range(0.0f32..std::f32::consts::TAU);
                    let r = (-2.0 * u1.ln()).sqrt();
                    let (s, c) = u2.sin_cos();
                    row[i] = 0.4 + 0.5 * r * c;
                    if i + 1 < d {
                        row[i + 1] = 0.4 + 0.5 * r * s;
                    }
                    i += 2;
                }
                out.push(row);
            }
            out
        };

        let cloud_32 = sample_cloud(32, 2026);
        let cloud_512 = sample_cloud(512, 2027);
        let (loss_32, grads_32) = sigreg_epps_pulley_loss(&cloud_32, 128, 777);
        let (loss_512, grads_512) = sigreg_epps_pulley_loss(&cloud_512, 128, 777);

        let loss_ratio = loss_512 / loss_32;
        assert!(
            (0.65..1.35).contains(&loss_ratio),
            "SIGReg loss must remain O(1) across 16x batch scaling (got B=32: {loss_32:.4}, B=512: {loss_512:.4}, ratio={loss_ratio:.3})"
        );

        let rms = |g: &[Vec<f32>]| -> f32 {
            let n = (g.len() * d) as f32;
            let sq: f32 = g.iter().flat_map(|r| r.iter()).map(|x| x * x).sum();
            (sq / n).sqrt()
        };
        let grad_ratio = rms(&grads_32) / rms(&grads_512);
        assert!(
            (11.0..21.0).contains(&grad_ratio),
            "Per-sample SIGReg gradient RMS must scale as ~1/B (~16x across 32 vs 512, got {grad_ratio:.2}x)"
        );
    }
}
