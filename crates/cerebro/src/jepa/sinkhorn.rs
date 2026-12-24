//! Log-Domain Stabilized Sinkhorn Optimal Transport + Stiefel Procrustes Unpaired Refinement
//! (`CHARTER.md` `D19`, `RFC-PLATONIC-01` §3, `Slice P0`).
//!
//! When a personal `CerebroCortex-RS` brain has $8 \le N_{\text{paired}} < \min(d_{\text{out}}, d_{\text{in}})$
//! paired anchors alongside larger clouds of unpaired text and visual/somatic memories,
//! pure paired Procrustes is underdetermined on the remaining orthogonal complement.
//! Alternating 25-step log-domain Sinkhorn entropic Optimal Transport ($\varepsilon = 0.08$)
//! with closed-form Stiefel Procrustes ($\omega_{\text{unpaired}} = 0.25$) aligns the full
//! ambient geometry while enforcing a strict out-of-sample monotonicity guard (`arXiv:2610.39302`
//! Table 9 & Figure 13).

use anyhow::Result;

use super::procrustes::{
    build_mean_cross_covariance, center_and_unit_norm, compute_modality_mean,
    evaluate_bridge_cosine, fit_stiefel_procrustes_paired, solve_stiefel_from_covariance,
    StiefelBridge, DEFAULT_PROCRUSTES_RIDGE, STIEFEL_FLAG_CENTERED, STIEFEL_FLAG_SINKHORN_REFINED,
};

pub const DEFAULT_SINKHORN_EPS: f32 = 0.08;
pub const DEFAULT_SINKHORN_ITERS: usize = 25;
pub const DEFAULT_SINKHORN_ROUNDS: usize = 5;
pub const DEFAULT_UNPAIRED_WEIGHT: f64 = 0.25;
pub const MAX_UNPAIRED_SINKHORN_CLOUD: usize = 512;

/// Summary of a closed-form Stiefel + optional Sinkhorn OT fit.
#[derive(Debug, Clone)]
pub struct StiefelFitSummary {
    pub bridge: StiefelBridge,
    pub paired_count: usize,
    pub sweeps_run: usize,
    pub sinkhorn_rounds: usize,
    pub sinkhorn_accepted: bool,
    pub heldout_cosine: f32,
}

/// 25-step log-domain stabilized Sinkhorn solver over similarity matrix `sim_matrix` (`[m_rows, n_cols]`).
///
/// Returns a doubly-stochastic transport plan $P \in \mathbb{R}^{m_{\text{rows}} \times n_{\text{cols}}}$
/// with uniform marginals $\sum_j P_{ij} = 1 / m_{\text{rows}}$, $\sum_i P_{ij} = 1 / n_{\text{cols}}$,
/// and total mass $\sum_{i, j} P_{ij} = 1.0$. Never overflows or underflows to `NaN`/`Inf`.
pub fn sinkhorn_log_stabilized(
    sim_matrix: &[f32],
    m_rows: usize,
    n_cols: usize,
    eps: f32,
    iters: usize,
) -> Vec<f64> {
    assert!(m_rows > 0 && n_cols > 0);
    assert_eq!(sim_matrix.len(), m_rows * n_cols);

    let inv_eps = 1.0 / (eps.max(1e-4) as f64);
    let log_a = -(m_rows as f64).ln();
    let log_b = -(n_cols as f64).ln();

    let k_log: Vec<f64> = sim_matrix.iter().map(|&s| (s as f64) * inv_eps).collect();
    let mut f = vec![0.0f64; m_rows];
    let mut g = vec![0.0f64; n_cols];

    for _ in 0..iters.max(1) {
        // Row normalization in log domain.
        for i in 0..m_rows {
            let k_row = &k_log[i * n_cols..(i + 1) * n_cols];
            let mut max_v = f64::NEG_INFINITY;
            for j in 0..n_cols {
                let v = k_row[j] + g[j];
                if v > max_v {
                    max_v = v;
                }
            }
            let sum_exp: f64 = (0..n_cols).map(|j| (k_row[j] + g[j] - max_v).exp()).sum();
            f[i] = log_a - (max_v + sum_exp.max(1e-300).ln());
        }

        // Column normalization in log domain.
        for j in 0..n_cols {
            let mut max_v = f64::NEG_INFINITY;
            for i in 0..m_rows {
                let v = k_log[i * n_cols + j] + f[i];
                if v > max_v {
                    max_v = v;
                }
            }
            let sum_exp: f64 = (0..m_rows)
                .map(|i| (k_log[i * n_cols + j] + f[i] - max_v).exp())
                .sum();
            g[j] = log_b - (max_v + sum_exp.max(1e-300).ln());
        }
    }

    let mut plan = vec![0.0f64; m_rows * n_cols];
    for i in 0..m_rows {
        let fi = f[i];
        let k_row = &k_log[i * n_cols..(i + 1) * n_cols];
        let p_row = &mut plan[i * n_cols..(i + 1) * n_cols];
        for j in 0..n_cols {
            p_row[j] = (fi + k_row[j] + g[j]).exp();
        }
    }
    plan
}

/// Fit `StiefelBridge` on paired anchors and, when $8 \le N_{\text{paired}} < \min(d_{\text{out}}, d_{\text{in}})$
/// with $\ge 8$ unpaired cloud vectors on each side, run 5 outer rounds of log-domain Sinkhorn OT
/// refinement subject to a strict out-of-sample monotonicity guard.
pub fn fit_stiefel_with_sinkhorn_refinement(
    pairs_hub_mod: &[(Vec<f32>, Vec<f32>)],
    unpaired_hub: &[Vec<f32>],
    unpaired_mod: &[Vec<f32>],
    out_dim: usize,
    in_dim: usize,
    centered: bool,
) -> Result<StiefelFitSummary> {
    let valid_hub_cloud: Vec<Vec<f32>> = unpaired_hub
        .iter()
        .filter(|v| v.len() == out_dim && v.iter().all(|x| x.is_finite()))
        .take(MAX_UNPAIRED_SINKHORN_CLOUD)
        .cloned()
        .collect();
    let valid_mod_cloud: Vec<Vec<f32>> = unpaired_mod
        .iter()
        .filter(|v| v.len() == in_dim && v.iter().all(|x| x.is_finite()))
        .take(MAX_UNPAIRED_SINKHORN_CLOUD)
        .cloned()
        .collect();

    let (base_bridge, mut total_sweeps) = fit_stiefel_procrustes_paired(
        pairs_hub_mod,
        out_dim,
        in_dim,
        centered,
        if valid_hub_cloud.is_empty() {
            None
        } else {
            Some(&valid_hub_cloud)
        },
        if valid_mod_cloud.is_empty() {
            None
        } else {
            Some(&valid_mod_cloud)
        },
    )?;

    let valid_pairs: Vec<(Vec<f32>, Vec<f32>)> = pairs_hub_mod
        .iter()
        .filter(|(y, x)| {
            y.len() == out_dim
                && x.len() == in_dim
                && y.iter().all(|v| v.is_finite())
                && x.iter().all(|v| v.is_finite())
        })
        .cloned()
        .collect();
    let n_paired = valid_pairs.len();
    let r_min = out_dim.min(in_dim);

    if n_paired < 8 || n_paired >= r_min || valid_hub_cloud.len() < 8 || valid_mod_cloud.len() < 8 {
        let cos = base_bridge.heldout_cosine;
        return Ok(StiefelFitSummary {
            bridge: base_bridge,
            paired_count: n_paired,
            sweeps_run: total_sweeps,
            sinkhorn_rounds: 0,
            sinkhorn_accepted: false,
            heldout_cosine: cos,
        });
    }

    let mean_out = if centered {
        compute_modality_mean(&valid_hub_cloud, out_dim)
    } else {
        vec![0.0f32; out_dim]
    };
    let mean_in = if centered {
        compute_modality_mean(&valid_mod_cloud, in_dim)
    } else {
        vec![0.0f32; in_dim]
    };
    let zero_out = vec![0.0f32; out_dim];
    let zero_in = vec![0.0f32; in_dim];
    let mo_ref = if centered { &mean_out } else { &zero_out };
    let mi_ref = if centered { &mean_in } else { &zero_in };

    let y_u_tilde: Vec<Vec<f32>> = valid_hub_cloud
        .iter()
        .map(|y| center_and_unit_norm(y, mo_ref))
        .collect();
    let x_u_tilde: Vec<Vec<f32>> = valid_mod_cloud
        .iter()
        .map(|x| center_and_unit_norm(x, mi_ref))
        .collect();

    // Monotonicity check on held-out fold (`20%` when `N >= 16`, `25%` when `8 <= N < 16`).
    let stride = if n_paired >= 16 { 5usize } else { 4usize };
    let mut train_pairs = Vec::with_capacity(n_paired);
    let mut val_pairs = Vec::new();
    for (idx, p) in valid_pairs.iter().enumerate() {
        if idx % stride == 0 {
            val_pairs.push(p.clone());
        } else {
            train_pairs.push(p.clone());
        }
    }

    let flags_base = if centered { STIEFEL_FLAG_CENTERED } else { 0 };
    let sigma_train =
        build_mean_cross_covariance(&train_pairs, out_dim, in_dim, &mean_out, &mean_in, centered);
    let (q_train_0, sw0) =
        solve_stiefel_from_covariance(out_dim, in_dim, &sigma_train, DEFAULT_PROCRUSTES_RIDGE);
    total_sweeps += sw0;

    let probe_0 = StiefelBridge {
        out_dim,
        in_dim,
        flags: flags_base,
        heldout_cosine: 0.0,
        q_matrix: q_train_0.clone(),
        mean_in: mean_in.clone(),
        mean_out: mean_out.clone(),
    };
    let val_cos_0 = evaluate_bridge_cosine(&probe_0, &val_pairs);
    let train_cos_0 = evaluate_bridge_cosine(&probe_0, &train_pairs);

    let (q_train_refined, ot_gain_train, sw_ref_val) = run_sinkhorn_procrustes_rounds(
        &q_train_0,
        &sigma_train,
        &y_u_tilde,
        &x_u_tilde,
        out_dim,
        in_dim,
    );
    total_sweeps += sw_ref_val;

    let probe_refined = StiefelBridge {
        out_dim,
        in_dim,
        flags: flags_base | STIEFEL_FLAG_SINKHORN_REFINED,
        heldout_cosine: 0.0,
        q_matrix: q_train_refined,
        mean_in: mean_in.clone(),
        mean_out: mean_out.clone(),
    };
    let val_cos_refined = evaluate_bridge_cosine(&probe_refined, &val_pairs);
    let train_cos_refined = evaluate_bridge_cosine(&probe_refined, &train_pairs);

    let improves_val = val_cos_refined > val_cos_0 + 1e-4;
    let safe_tie_with_ot_gain = val_cos_refined + 1e-4 >= val_cos_0
        && train_cos_refined + 2e-3 >= train_cos_0
        && ot_gain_train > 1e-4;

    if !(improves_val || safe_tie_with_ot_gain) {
        let cos = base_bridge.heldout_cosine;
        return Ok(StiefelFitSummary {
            bridge: base_bridge,
            paired_count: n_paired,
            sweeps_run: total_sweeps,
            sinkhorn_rounds: DEFAULT_SINKHORN_ROUNDS,
            sinkhorn_accepted: false,
            heldout_cosine: cos,
        });
    }

    // Refit final Sinkhorn-polished Stiefel bridge using 100% of paired anchors + unpaired clouds.
    let sigma_all =
        build_mean_cross_covariance(&valid_pairs, out_dim, in_dim, &mean_out, &mean_in, centered);
    let (q_final, _, sw_final) = run_sinkhorn_procrustes_rounds(
        &base_bridge.q_matrix,
        &sigma_all,
        &y_u_tilde,
        &x_u_tilde,
        out_dim,
        in_dim,
    );
    total_sweeps += sw_final;

    let heldout_cosine = val_cos_refined.max(base_bridge.heldout_cosine);
    let refined_bridge = StiefelBridge {
        out_dim,
        in_dim,
        flags: flags_base | STIEFEL_FLAG_SINKHORN_REFINED,
        heldout_cosine,
        q_matrix: q_final,
        mean_in,
        mean_out,
    };

    Ok(StiefelFitSummary {
        bridge: refined_bridge,
        paired_count: n_paired,
        sweeps_run: total_sweeps,
        sinkhorn_rounds: DEFAULT_SINKHORN_ROUNDS,
        sinkhorn_accepted: true,
        heldout_cosine,
    })
}

fn run_sinkhorn_procrustes_rounds(
    q_init: &[f32],
    sigma_paired: &[f64],
    y_u_tilde: &[Vec<f32>],
    x_u_tilde: &[Vec<f32>],
    out_dim: usize,
    in_dim: usize,
) -> (Vec<f32>, f64, usize) {
    let m_y = y_u_tilde.len();
    let m_x = x_u_tilde.len();
    let mut q_curr = q_init.to_vec();
    let mut sweeps_acc = 0usize;
    let mut ot_score_first = None;
    let mut ot_score_last = 0.0f64;

    let mut y_hat_u = vec![vec![0.0f32; out_dim]; m_x];
    let mut sim_mat = vec![0.0f32; m_y * m_x];
    let mut px_mat = vec![0.0f64; m_y * in_dim];
    let mut sigma_comb = vec![0.0f64; out_dim * in_dim];

    for _round in 0..DEFAULT_SINKHORN_ROUNDS {
        // 1. Project unpaired modality cloud `X_U` into hub space via `Q^(r-1)`.
        for (j, xj) in x_u_tilde.iter().enumerate() {
            let dst = &mut y_hat_u[j];
            for o in 0..out_dim {
                let row = &q_curr[o * in_dim..(o + 1) * in_dim];
                let mut sum = 0.0f32;
                for (&qv, &xv) in row.iter().zip(xj.iter()) {
                    sum += qv * xv;
                }
                dst[o] = sum;
            }
            let norm = dst.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm > 1e-6 {
                let inv = 1.0 / norm;
                for v in dst.iter_mut() {
                    *v *= inv;
                }
            }
        }

        // 2. Build cosine similarity matrix `sim[i, j] = dot(y_u[i], y_hat_u[j])`.
        for (i, yi) in y_u_tilde.iter().enumerate() {
            let row = &mut sim_mat[i * m_x..(i + 1) * m_x];
            for (j, yhj) in y_hat_u.iter().enumerate() {
                let mut dot = 0.0f32;
                for o in 0..out_dim {
                    dot += yi[o] * yhj[o];
                }
                row[j] = dot;
            }
        }

        // 3. Log-domain Sinkhorn coupling `P [m_y, m_x]`.
        let plan = sinkhorn_log_stabilized(
            &sim_mat,
            m_y,
            m_x,
            DEFAULT_SINKHORN_EPS,
            DEFAULT_SINKHORN_ITERS,
        );
        let ot_score: f64 = plan
            .iter()
            .zip(sim_mat.iter())
            .map(|(&p, &s)| p * (s as f64))
            .sum();
        if ot_score_first.is_none() {
            ot_score_first = Some(ot_score);
        }
        ot_score_last = ot_score;

        // 4. Compute `Sigma_OT = Y_U^T * (P * X_U)` in two `[m_y, m_x] x [m_x, in_dim]` GEMMs.
        px_mat.fill(0.0);
        for i in 0..m_y {
            let p_row = &plan[i * m_x..(i + 1) * m_x];
            let px_row = &mut px_mat[i * in_dim..(i + 1) * in_dim];
            for (j, xj) in x_u_tilde.iter().enumerate() {
                let pij = p_row[j];
                if pij <= 1e-15 {
                    continue;
                }
                for c in 0..in_dim {
                    px_row[c] += pij * (xj[c] as f64);
                }
            }
        }

        sigma_comb.copy_from_slice(sigma_paired);
        for (i, yi) in y_u_tilde.iter().enumerate() {
            let px_row = &px_mat[i * in_dim..(i + 1) * in_dim];
            for o in 0..out_dim {
                let w_yo = DEFAULT_UNPAIRED_WEIGHT * (yi[o] as f64);
                let sig_row = &mut sigma_comb[o * in_dim..(o + 1) * in_dim];
                for c in 0..in_dim {
                    sig_row[c] += w_yo * px_row[c];
                }
            }
        }

        let (q_next, sw) =
            solve_stiefel_from_covariance(out_dim, in_dim, &sigma_comb, DEFAULT_PROCRUSTES_RIDGE);
        q_curr = q_next;
        sweeps_acc += sw;
    }

    let gain = ot_score_last - ot_score_first.unwrap_or(ot_score_last);
    (q_curr, gain, sweeps_acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jepa::procrustes::l2_normalize_in_place;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    #[test]
    fn log_sinkhorn_marginals_are_doubly_stochastic_and_nan_free_at_sharp_temperature() {
        let mut rng = StdRng::seed_from_u64(42);
        let m = 29usize;
        let n = 37usize;
        let sim: Vec<f32> = (0..m * n).map(|_| rng.gen_range(-1.0..1.0)).collect();

        // 1. Default temperature `eps = 0.08` with 25 iterations converges to tight marginals.
        let plan_default =
            sinkhorn_log_stabilized(&sim, m, n, DEFAULT_SINKHORN_EPS, DEFAULT_SINKHORN_ITERS);
        assert!(plan_default.iter().all(|p| p.is_finite() && *p >= 0.0));

        let target_row = 1.0 / (m as f64);
        let target_col = 1.0 / (n as f64);
        for i in 0..m {
            let r_sum: f64 = plan_default[i * n..(i + 1) * n].iter().sum();
            assert!(
                (r_sum - target_row).abs() < 1e-4,
                "row {i} marginal {r_sum} != {target_row}"
            );
        }
        for j in 0..n {
            let c_sum: f64 = (0..m).map(|i| plan_default[i * n + j]).sum();
            assert!(
                (c_sum - target_col).abs() < 1e-4,
                "col {j} marginal {c_sum} != {target_col}"
            );
        }

        // 2. Ultra-sharp `eps = 0.01` (`s / eps in [-100, 100]`, where naive `exp` overflows `f32`)
        // stays 100% finite and converges cleanly over 200 Bregman projections.
        let plan_sharp = sinkhorn_log_stabilized(&sim, m, n, 0.01, 200);
        assert!(plan_sharp.iter().all(|p| p.is_finite() && *p >= 0.0));
        for i in 0..m {
            let r_sum: f64 = plan_sharp[i * n..(i + 1) * n].iter().sum();
            assert!(
                (r_sum - target_row).abs() < 1e-4,
                "sharp row {i} marginal {r_sum} != {target_row}"
            );
        }
    }

    #[test]
    fn sinkhorn_unpaired_refinement_recovers_full_rotation_from_few_pairs() {
        // Platonic multi-cluster setup (`arXiv:2610.39302` Table 9 & Fig. 13):
        // Ambient dim `D = 16` (`8` paired anchors -> rank <= 8, leaving an 8D unanchored nullspace!),
        // with `K = 24` semantic topic clusters spanning all 16 dimensions.
        // Anchors cover only clusters `0..8`, while shuffled unpaired clouds cover all `24` clusters.
        // Partial overlap with the 8D anchored subspace lets Sinkhorn OT couple novel clusters `8..24`,
        // pulling the entire 16D orthogonal matrix `R in O(16)` into alignment!
        let d = 16usize;
        let num_clusters = 24usize;
        let mut rng = StdRng::seed_from_u64(1337);

        let rand_mat: Vec<f64> = (0..d * d).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let (r_mat, _) = solve_stiefel_from_covariance(d, d, &rand_mat, 0.0);
        let rotate = |y: &[f32]| -> Vec<f32> {
            let mut x = vec![0.0f32; d];
            for o in 0..d {
                for c in 0..d {
                    x[c] += r_mat[o * d + c] * y[o];
                }
            }
            l2_normalize_in_place(&mut x);
            x
        };

        let centroids: Vec<Vec<f32>> = (0..num_clusters)
            .map(|_| {
                let mut c: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
                l2_normalize_in_place(&mut c);
                c
            })
            .collect();

        // Only `N_paired = 8` supervised pairs (from clusters `0..8`, rank <= 8 < D = 16).
        let mut pairs = Vec::new();
        for c_vec in centroids.iter().take(8) {
            let mut y: Vec<f32> = c_vec
                .iter()
                .map(|&v| v + rng.gen_range(-0.04..0.04))
                .collect();
            l2_normalize_in_place(&mut y);
            let x = rotate(&y);
            pairs.push((y, x));
        }

        // Unpaired text & vision clouds covering all 24 semantic clusters in different orders!
        let mut unpaired_y = Vec::new();
        let mut unpaired_x = Vec::new();
        for rep in 0..5usize {
            for k in 0..num_clusters {
                let cy = &centroids[k];
                let mut y: Vec<f32> = cy.iter().map(|&v| v + rng.gen_range(-0.05..0.05)).collect();
                l2_normalize_in_place(&mut y);
                unpaired_y.push(y);

                // Shuffled cluster index so row `j` in `unpaired_x` is NOT paired with row `j` in `unpaired_y`!
                let kx = (k * 7 + rep * 5 + 3) % num_clusters;
                let cx = &centroids[kx];
                let mut y_for_x: Vec<f32> =
                    cx.iter().map(|&v| v + rng.gen_range(-0.05..0.05)).collect();
                l2_normalize_in_place(&mut y_for_x);
                unpaired_x.push(rotate(&y_for_x));
            }
        }

        // Held-out evaluation set drawn from the UNANCHORED clusters `8..24`!
        let mut heldout_novel = Vec::new();
        for c_vec in centroids.iter().skip(8) {
            for _ in 0..3 {
                let mut y: Vec<f32> = c_vec
                    .iter()
                    .map(|&v| v + rng.gen_range(-0.04..0.04))
                    .collect();
                l2_normalize_in_place(&mut y);
                let x = rotate(&y);
                heldout_novel.push((y, x));
            }
        }

        let (paired_only, _) =
            fit_stiefel_procrustes_paired(&pairs, d, d, false, None, None).unwrap();
        let cos_paired_only = evaluate_bridge_cosine(&paired_only, &heldout_novel);

        let refined =
            fit_stiefel_with_sinkhorn_refinement(&pairs, &unpaired_y, &unpaired_x, d, d, false)
                .unwrap();
        let cos_refined = evaluate_bridge_cosine(&refined.bridge, &heldout_novel);

        assert!(refined.sinkhorn_accepted);
        assert!(refined.bridge.is_sinkhorn_refined());
        assert!(
            refined.bridge.orthogonality_frobenius_error() < 1e-5,
            "refined Stiefel bridge must remain orthonormal"
        );
        assert!(
            cos_refined > cos_paired_only + 0.15 && cos_refined > 0.85,
            "Sinkhorn unpaired OT must align novel unanchored concepts: paired_only={cos_paired_only:.4} -> refined={cos_refined:.4}"
        );
    }
}
