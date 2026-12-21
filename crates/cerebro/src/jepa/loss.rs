use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};

use super::{
    l2_normalize_checked,
    mlp::{AdamW, MicroJepaPredictor},
    TransitionCondition,
};

#[derive(Debug, Clone)]
pub struct TrainSample {
    pub sx: Vec<f32>,
    pub cond: TransitionCondition,
    pub sy: Vec<f32>,
    pub weight: f32,
}

impl TrainSample {
    /// Construct a sanitized unit-norm training sample (`J-M1`).
    /// Returns `None` if either vector is non-finite, empty, mismatched, or near-zero (`< 1e-6`).
    pub fn sanitized(
        sx_raw: &[f32],
        cond: TransitionCondition,
        sy_raw: &[f32],
        weight: f32,
        expected_dim: usize,
    ) -> Option<Self> {
        if sx_raw.len() != expected_dim || sy_raw.len() != expected_dim || !weight.is_finite() {
            return None;
        }
        let sx = l2_normalize_checked(sx_raw)?;
        let sy = l2_normalize_checked(sy_raw)?;
        Some(Self {
            sx,
            cond,
            sy,
            weight: weight.clamp(0.1, 2.0),
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LossConfig {
    /// InfoNCE temperature ($\tau = 0.07$).
    pub tau: f32,
    /// Total weight distributed across non-winner heads (`0.10` -> `0.90 / 0.05 / 0.05`, `J-M2`).
    pub wta_leak: f32,
    /// Cosine threshold above which inter-head repulsion activates (`0.85`, `J-M2`).
    pub div_margin: f32,
    /// Weight of inter-head diversity repulsion (`0.20`).
    pub div_weight: f32,
    /// Target-to-target cosine above which batch negatives are masked as false negatives (`0.98`).
    pub dup_mask_cos: f32,
    /// Detach winner head inside $\mathcal{L}_{\text{div}}$ during SGD (`J-M2`).
    pub stop_grad_winner: bool,
    /// Exploration probability during winner selection (`0.05` in training, `0.0` in grad check).
    pub explore_prob: f32,
}

impl Default for LossConfig {
    fn default() -> Self {
        Self {
            tau: 0.07,
            wta_leak: 0.10,
            div_margin: 0.85,
            div_weight: 0.20,
            dup_mask_cos: 0.98,
            stop_grad_winner: true,
            explore_prob: 0.05,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TrainBurstSummary {
    pub steps_run: u64,
    pub final_loss: f32,
    pub eff_batch_size: usize,
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Evaluate Leaky-WTA Masked Log-Sum-Exp InfoNCE + Inter-Head Diversity loss (`J-M1`, `J-M2`),
/// optionally accumulating exact analytical parameter gradients into `grads`.
///
/// `forced_winners` (when `Some`) pins $k_i^*$ across perturbations for exact central-difference
/// gradient verification.
pub fn compute_batch_loss_and_grads(
    predictor: &MicroJepaPredictor,
    batch: &[TrainSample],
    cfg: &LossConfig,
    forced_winners: Option<&[usize]>,
    rng: Option<&mut StdRng>,
    mut grads: Option<&mut [f32]>,
) -> f32 {
    let b = batch.len();
    if b == 0 {
        return 0.0;
    }
    let k_heads = predictor.num_heads;
    let d = predictor.embed_dim;
    let inv_tau = 1.0 / cfg.tau.max(1e-4);

    if let Some(ref mut g) = grads {
        g.fill(0.0);
    }

    let mut caches = Vec::with_capacity(b);
    let mut all_preds = Vec::with_capacity(b);
    for sample in batch {
        let (preds, cache) = predictor.forward_with_cache(&sample.sx, sample.cond);
        all_preds.push(preds);
        caches.push(cache);
    }

    // False-negative mask M_ij: true when j == i or dot(sy_i, sy_j) <= dup_mask_cos.
    let mut mask = vec![true; b * b];
    for i in 0..b {
        for j in 0..b {
            if i != j && dot(&batch[i].sy, &batch[j].sy) > cfg.dup_mask_cos {
                mask[i * b + j] = false;
            }
        }
    }

    let weight_sum = batch.iter().map(|s| s.weight).sum::<f32>().max(1e-8);

    let leak_other = if k_heads > 1 {
        cfg.wta_leak / ((k_heads - 1) as f32)
    } else {
        0.0
    };
    let winner_share = if k_heads > 1 { 1.0 - cfg.wta_leak } else { 1.0 };

    let pair_count = (k_heads * k_heads.saturating_sub(1)) / 2;
    let div_norm = if pair_count > 0 {
        cfg.div_weight / ((b * pair_count) as f32)
    } else {
        0.0
    };

    let mut total_infonce = 0.0f32;
    let mut total_div = 0.0f32;
    let mut head_wins = vec![0usize; k_heads];
    let mut rng_opt = rng;

    for i in 0..b {
        let preds_i = &all_preds[i];
        let mut head_weights = vec![0.0f32; k_heads];
        let winner = if let Some(fw) = forced_winners {
            let w = fw[i].min(k_heads - 1);
            for (k, hw) in head_weights.iter_mut().enumerate() {
                *hw = if k == w { winner_share } else { leak_other };
            }
            w
        } else if k_heads == 1 {
            head_weights[0] = 1.0;
            0
        } else {
            // J-M2: Boltzmann Soft-WTA (`tau_wta = 0.08`) with gentle batch load-balance
            // tie-breaking (`0.12 * win_share`) prevents Day-0 single-head monopoly when all
            // heads sit near `sx + 0.25 * v`, while never overriding a trained >0.20 cosine lead.
            const TAU_WTA: f32 = 0.08;
            let mut scores = vec![0.0f32; k_heads];
            let mut max_s = f32::NEG_INFINITY;
            let mut best_k = 0usize;
            let denom_i = (i + 1) as f32;
            for (k, pred_k) in preds_i.iter().enumerate() {
                let win_share = (head_wins[k] as f32) / denom_i;
                let mut s = (dot(pred_k, &batch[i].sy) - 0.12 * win_share) / TAU_WTA;
                if let Some(r) = rng_opt.as_deref_mut() {
                    if cfg.explore_prob > 0.0 {
                        s += r.gen_range(0.0..cfg.explore_prob);
                    }
                }
                scores[k] = s;
                if s > max_s {
                    max_s = s;
                    best_k = k;
                }
            }
            head_wins[best_k] += 1;
            let mut sum_w = 0.0f32;
            for k in 0..k_heads {
                let e = (scores[k] - max_s).exp();
                head_weights[k] = e;
                sum_w += e;
            }
            let inv_w = 1.0 / sum_w.max(1e-12);
            for hw in &mut head_weights {
                *hw *= inv_w;
            }
            best_k
        };

        let mut d_heads = vec![vec![0.0f32; d]; k_heads];
        let wi_norm = batch[i].weight / weight_sum;

        // 1. Masked Log-Sum-Exp InfoNCE across heads weighted by Soft-WTA (`J-M1`, `J-M2`).
        for (k, &pi_k) in head_weights.iter().enumerate().take(k_heads) {
            if pi_k <= 1e-7 {
                continue;
            }

            let mut logits = vec![f32::NEG_INFINITY; b];
            let mut max_logit = f32::NEG_INFINITY;
            for j in 0..b {
                if mask[i * b + j] {
                    let z = dot(&preds_i[k], &batch[j].sy) * inv_tau;
                    logits[j] = z;
                    if z > max_logit {
                        max_logit = z;
                    }
                }
            }

            let mut sum_exp = 0.0f32;
            let mut exp_vals = vec![0.0f32; b];
            for j in 0..b {
                if mask[i * b + j] {
                    let e = (logits[j] - max_logit).exp();
                    exp_vals[j] = e;
                    sum_exp += e;
                }
            }
            let sum_exp = sum_exp.max(1e-12);
            let loss_ik = -(logits[i] - max_logit) + sum_exp.ln();
            total_infonce += wi_norm * pi_k * loss_ik;

            if grads.is_some() {
                let coeff = wi_norm * pi_k * inv_tau;
                let inv_sum = 1.0 / sum_exp;
                let dh = &mut d_heads[k];
                for j in 0..b {
                    if !mask[i * b + j] {
                        continue;
                    }
                    let p_ij = exp_vals[j] * inv_sum;
                    let factor = if j == i { p_ij - 1.0 } else { p_ij };
                    let scaled = coeff * factor;
                    let sy_j = &batch[j].sy;
                    for dim in 0..d {
                        dh[dim] += scaled * sy_j[dim];
                    }
                }
            }
        }

        // 2. Inter-head diversity hinge penalty (`J-M2`).
        if pair_count > 0 && div_norm > 0.0 {
            for a in 0..k_heads {
                for b_head in (a + 1)..k_heads {
                    let cos_ab = dot(&preds_i[a], &preds_i[b_head]);
                    if cos_ab > cfg.div_margin {
                        let diff = cos_ab - cfg.div_margin;
                        total_div += div_norm * diff * diff;
                        if grads.is_some() {
                            let g_scale = 2.0 * div_norm * diff;
                            let grad_a = !(cfg.stop_grad_winner && a == winner);
                            let grad_b = !(cfg.stop_grad_winner && b_head == winner);
                            if grad_a {
                                for dim in 0..d {
                                    d_heads[a][dim] += g_scale * preds_i[b_head][dim];
                                }
                            }
                            if grad_b {
                                for dim in 0..d {
                                    d_heads[b_head][dim] += g_scale * preds_i[a][dim];
                                }
                            }
                        }
                    }
                }
            }
        }

        if let Some(ref mut g_buf) = grads {
            predictor.backward(&caches[i], &d_heads, g_buf);
        }
    }

    total_infonce + total_div
}

/// Run mini-batch AdamW updates over sanitized transition samples (`J-M1`).
///
/// Merges tail shards (`< 16` samples) into the previous batch when possible and
/// drops degenerate tiny remainders (`< 8` samples) so InfoNCE always has valid negatives.
pub fn train_epochs(
    predictor: &mut MicroJepaPredictor,
    samples: &[TrainSample],
    epochs: usize,
    batch_size: usize,
    lr: f32,
    weight_decay: f32,
    seed: u64,
) -> Option<TrainBurstSummary> {
    const MIN_BATCH: usize = 8;
    if samples.len() < MIN_BATCH || epochs == 0 {
        return None;
    }

    let batch_size = batch_size.max(MIN_BATCH);
    let mut opt = AdamW::new(
        predictor.param_count(),
        predictor.weight_decay_mask(),
        lr,
        weight_decay,
    );
    let cfg = LossConfig::default();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut indices: Vec<usize> = (0..samples.len()).collect();
    let mut grads = vec![0.0f32; predictor.param_count()];

    let mut steps_run = 0u64;
    let mut final_loss = 0.0f32;
    let mut last_eff_batch = samples.len().min(batch_size);

    for _epoch in 0..epochs {
        indices.shuffle(&mut rng);
        let ranges = build_batch_ranges(indices.len(), batch_size, MIN_BATCH);
        for (start, end) in ranges {
            let batch: Vec<TrainSample> = indices[start..end]
                .iter()
                .map(|&idx| samples[idx].clone())
                .collect();
            let loss = compute_batch_loss_and_grads(
                predictor,
                &batch,
                &cfg,
                None,
                Some(&mut rng),
                Some(&mut grads),
            );
            if loss.is_finite() {
                opt.step(&mut predictor.params, &mut grads);
                steps_run += 1;
                final_loss = loss;
                last_eff_batch = batch.len();
            }
        }
    }

    (steps_run > 0).then_some(TrainBurstSummary {
        steps_run,
        final_loss,
        eff_batch_size: last_eff_batch,
    })
}

fn build_batch_ranges(total: usize, batch_size: usize, min_batch: usize) -> Vec<(usize, usize)> {
    if total < min_batch {
        return Vec::new();
    }
    if total <= batch_size {
        return vec![(0, total)];
    }
    let mut ranges = Vec::new();
    let mut pos = 0usize;
    while pos < total {
        let end = (pos + batch_size).min(total);
        let rem = total - end;
        if rem > 0 && rem < 16 {
            // Merge small tail (< 16) into the final batch (`J-M1`).
            ranges.push((pos, total));
            break;
        }
        if end - pos >= min_batch {
            ranges.push((pos, end));
        }
        pos = end;
    }
    ranges
}
