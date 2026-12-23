//! Action-conditioned `CerebellumPredictor` (`cerebellum_v1`, `ARCH_VERSION_CEREBELLUM = 2`, `J-M6`)
//! and cross-modal `VisionBridgePredictor` (`vision_bridge_v1`, `ARCH_VERSION_VISION_BRIDGE = 3`, `PF-09`).

use anyhow::{bail, ensure, Result};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};

use super::{
    codec::{decode_cjep, encode_cjep},
    l2_normalize_checked,
    mlp::AdamW,
};
use crate::config::EMBEDDING_DIM;

pub const ARCH_VERSION_CEREBELLUM: u32 = 2;
pub const ARCH_VERSION_VISION_BRIDGE: u32 = 3;
pub const DEFAULT_CEREBELLUM_HIDDEN: usize = 128;
pub const CLIP_EMBEDDING_DIM: usize = 512;

#[inline]
fn sigmoid_clamped(x: f32) -> f32 {
    let xc = x.clamp(-80.0, 80.0);
    1.0 / (1.0 + (-xc).exp())
}

#[inline]
fn silu_and_grad(x: f32) -> (f32, f32) {
    let xc = x.clamp(-80.0, 80.0);
    let sig = 1.0 / (1.0 + (-xc).exp());
    let val = xc * sig;
    let grad = sig * (1.0 + xc * (1.0 - sig));
    (val, grad)
}

/// Numerically stable Binary Cross-Entropy with raw logits (`J-M6`):
/// `loss = max(z, 0) - z * y + ln(1 + exp(-|z|))`, `d_loss/d_z = sigmoid(z) - y`.
#[inline]
pub fn stable_bce_with_logits(logit: f32, target: f32) -> (f32, f32) {
    let y = target.clamp(0.0, 1.0);
    let loss = logit.max(0.0) - logit * y + (-logit.abs()).exp().ln_1p();
    let grad = sigmoid_clamped(logit) - y;
    (loss, grad)
}

/// Sanitized supervision sample `(s_ctx, s_proc, success)` from `procedure_outcomes` (`J-S4`).
#[derive(Debug, Clone)]
pub struct CerebellumSample {
    pub s_ctx: Vec<f32>,
    pub s_proc: Vec<f32>,
    pub success: bool,
}

impl CerebellumSample {
    pub fn sanitized(
        raw_ctx: &[f32],
        raw_proc: &[f32],
        success: bool,
        expected_dim: usize,
    ) -> Option<Self> {
        if raw_ctx.len() != expected_dim || raw_proc.len() != expected_dim {
            return None;
        }
        let s_ctx = l2_normalize_checked(raw_ctx)?;
        let s_proc = l2_normalize_checked(raw_proc)?;
        Some(Self {
            s_ctx,
            s_proc,
            success,
        })
    }
}

/// Compact 2-layer action-conditioned outcome predictor (`[s_ctx ; s_proc] -> hidden -> logit`).
#[derive(Debug, Clone)]
pub struct CerebellumPredictor {
    pub embed_dim: usize,
    pub hidden_dim: usize,
    /// Layout: `W1 [hidden_dim x (2 * embed_dim)]`, `b1 [hidden_dim]`, `w2 [hidden_dim]`, `b2 [1]`.
    pub params: Vec<f32>,
}

impl CerebellumPredictor {
    pub fn new_default(seed: u64) -> Self {
        Self::new(EMBEDDING_DIM, DEFAULT_CEREBELLUM_HIDDEN, seed)
    }

    pub fn new(embed_dim: usize, hidden_dim: usize, seed: u64) -> Self {
        assert!(embed_dim > 0 && hidden_dim > 0);
        let in_dim = 2 * embed_dim;
        let w1_len = hidden_dim * in_dim;
        let total = w1_len + hidden_dim + hidden_dim + 1;
        let mut params = vec![0.0f32; total];
        let mut rng = StdRng::seed_from_u64(seed);

        let std1 = (2.0 / ((in_dim + hidden_dim) as f32)).sqrt();
        for p in &mut params[0..w1_len] {
            *p = rng.gen_range(-std1..std1);
        }
        let w2_off = w1_len + hidden_dim;
        let std2 = (1.0 / (hidden_dim as f32)).sqrt();
        for p in &mut params[w2_off..w2_off + hidden_dim] {
            *p = rng.gen_range(-std2..std2);
        }
        Self {
            embed_dim,
            hidden_dim,
            params,
        }
    }

    pub fn param_count(&self) -> usize {
        self.params.len()
    }

    fn offsets(&self) -> (usize, usize, usize, usize) {
        let in_dim = 2 * self.embed_dim;
        let w1_len = self.hidden_dim * in_dim;
        let b1_off = w1_len;
        let w2_off = b1_off + self.hidden_dim;
        let b2_off = w2_off + self.hidden_dim;
        (in_dim, b1_off, w2_off, b2_off)
    }

    /// Raw pre-sigmoid logit $z_{\text{win}} \in \mathbb{R}$.
    pub fn predict_logit(&self, s_ctx: &[f32], s_proc: &[f32]) -> f32 {
        assert_eq!(s_ctx.len(), self.embed_dim);
        assert_eq!(s_proc.len(), self.embed_dim);
        let (in_dim, b1_off, w2_off, b2_off) = self.offsets();
        let w1 = &self.params[0..b1_off];
        let b1 = &self.params[b1_off..w2_off];
        let w2 = &self.params[w2_off..b2_off];
        let b2 = self.params[b2_off];

        let mut logit = b2;
        for h in 0..self.hidden_dim {
            let row = &w1[h * in_dim..(h + 1) * in_dim];
            let mut z = b1[h];
            for (w, &x) in row[0..self.embed_dim].iter().zip(s_ctx.iter()) {
                z += w * x;
            }
            for (w, &x) in row[self.embed_dim..in_dim].iter().zip(s_proc.iter()) {
                z += w * x;
            }
            let (act, _) = silu_and_grad(z);
            logit += w2[h] * act;
        }
        logit
    }

    /// Predicted context-conditioned success probability $\hat{p}_{\text{win}} \in (0, 1)$.
    pub fn predict_win_prob(&self, s_ctx: &[f32], s_proc: &[f32]) -> f32 {
        sigmoid_clamped(self.predict_logit(s_ctx, s_proc))
    }

    /// Compute mean BCE-with-logits batch loss and optional analytical gradients (`J-M6`).
    pub fn loss_and_grads(&self, batch: &[CerebellumSample], mut grads: Option<&mut [f32]>) -> f32 {
        if batch.is_empty() {
            return 0.0;
        }
        if let Some(ref mut g) = grads {
            g.fill(0.0);
        }

        let (in_dim, b1_off, w2_off, b2_off) = self.offsets();
        let inv_b = 1.0 / (batch.len() as f32);
        let mut total_loss = 0.0f32;

        let mut h_acts = vec![0.0f32; self.hidden_dim];
        let mut h_dacts = vec![0.0f32; self.hidden_dim];

        for sample in batch {
            let w1 = &self.params[0..b1_off];
            let b1 = &self.params[b1_off..w2_off];
            let w2 = &self.params[w2_off..b2_off];
            let mut logit = self.params[b2_off];

            for h in 0..self.hidden_dim {
                let row = &w1[h * in_dim..(h + 1) * in_dim];
                let mut z = b1[h];
                for (w, &x) in row[0..self.embed_dim].iter().zip(sample.s_ctx.iter()) {
                    z += w * x;
                }
                for (w, &x) in row[self.embed_dim..in_dim].iter().zip(sample.s_proc.iter()) {
                    z += w * x;
                }
                let (act, dact) = silu_and_grad(z);
                h_acts[h] = act;
                h_dacts[h] = dact;
                logit += w2[h] * act;
            }

            let y = if sample.success { 1.0 } else { 0.0 };
            let (loss, d_logit) = stable_bce_with_logits(logit, y);
            total_loss += loss * inv_b;

            if let Some(ref mut g) = grads {
                let dz = d_logit * inv_b;
                g[b2_off] += dz;
                for h in 0..self.hidden_dim {
                    g[w2_off + h] += dz * h_acts[h];
                    let dh = dz * self.params[w2_off + h] * h_dacts[h];
                    g[b1_off + h] += dh;
                    let g_row = &mut g[h * in_dim..(h + 1) * in_dim];
                    for (gw, &x) in g_row[0..self.embed_dim].iter_mut().zip(sample.s_ctx.iter()) {
                        *gw += dh * x;
                    }
                    for (gw, &x) in g_row[self.embed_dim..in_dim]
                        .iter_mut()
                        .zip(sample.s_proc.iter())
                    {
                        *gw += dh * x;
                    }
                }
            }
        }

        total_loss
    }

    pub fn to_cjep_bytes(&self) -> Vec<u8> {
        encode_cjep(
            ARCH_VERSION_CEREBELLUM,
            self.embed_dim as u32,
            self.hidden_dim as u32,
            1,
            0,
            &self.params,
        )
    }

    pub fn from_cjep_bytes(bytes: &[u8]) -> Result<Self> {
        let p = decode_cjep(bytes)?;
        if p.arch_version != ARCH_VERSION_CEREBELLUM {
            bail!(
                "unsupported CerebellumPredictor arch_version {} (expected {})",
                p.arch_version,
                ARCH_VERSION_CEREBELLUM
            );
        }
        let embed_dim = p.embed_dim as usize;
        let hidden_dim = p.hidden_dim as usize;
        ensure!(embed_dim > 0 && hidden_dim > 0, "zero cerebellum dims");
        let expected = hidden_dim * (2 * embed_dim) + hidden_dim + hidden_dim + 1;
        ensure!(
            p.params.len() == expected,
            "cerebellum CJEP param count {} != expected {}",
            p.params.len(),
            expected
        );
        Ok(Self {
            embed_dim,
            hidden_dim,
            params: p.params,
        })
    }
}

/// Train `CerebellumPredictor` with AdamW + global L2 gradient clipping (`1.0`).
pub fn train_cerebellum_epochs(
    predictor: &mut CerebellumPredictor,
    samples: &[CerebellumSample],
    epochs: usize,
    batch_size: usize,
    lr: f32,
    weight_decay: f32,
    seed: u64,
) -> Option<(u64, f32)> {
    if samples.len() < 4 || epochs == 0 {
        return None;
    }
    let eff_bs = batch_size.max(4).min(samples.len());
    let (_, b1_off, w2_off, b2_off) = predictor.offsets();
    let decay_mask: Vec<bool> = (0..predictor.param_count())
        .map(|idx| idx < b1_off || (w2_off..b2_off).contains(&idx))
        .collect();
    let mut opt = AdamW::new(predictor.param_count(), decay_mask, lr, weight_decay);
    let mut grads = vec![0.0f32; predictor.param_count()];
    let mut indices: Vec<usize> = (0..samples.len()).collect();
    let mut rng = StdRng::seed_from_u64(seed);

    let mut steps = 0u64;
    let mut last_loss = 0.0f32;

    for _ in 0..epochs {
        indices.shuffle(&mut rng);
        for chunk in indices.chunks(eff_bs) {
            if chunk.len() < 4 {
                continue;
            }
            let batch: Vec<CerebellumSample> = chunk.iter().map(|&i| samples[i].clone()).collect();
            let loss = predictor.loss_and_grads(&batch, Some(&mut grads));
            if !loss.is_finite() || !grads.iter().all(|g| g.is_finite()) {
                continue;
            }
            opt.step(&mut predictor.params, &mut grads);
            steps += 1;
            last_loss = loss;
        }
    }

    if steps == 0 {
        None
    } else {
        Some((steps, last_loss))
    }
}

/// Lightweight cross-modal text-to-CLIP projection bridge (`384 -> 512`, `PF-09`).
#[derive(Debug, Clone)]
pub struct VisionBridgePredictor {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Layout: `W [out_dim x in_dim]`, `b [out_dim]`.
    pub params: Vec<f32>,
}

impl VisionBridgePredictor {
    pub fn new_default(seed: u64) -> Self {
        Self::new(EMBEDDING_DIM, CLIP_EMBEDDING_DIM, seed)
    }

    pub fn new(in_dim: usize, out_dim: usize, seed: u64) -> Self {
        assert!(in_dim > 0 && out_dim > 0);
        let w_len = out_dim * in_dim;
        let mut params = vec![0.0f32; w_len + out_dim];
        let mut rng = StdRng::seed_from_u64(seed);
        let std = (2.0 / ((in_dim + out_dim) as f32)).sqrt();
        for p in &mut params[0..w_len] {
            *p = rng.gen_range(-std..std);
        }
        Self {
            in_dim,
            out_dim,
            params,
        }
    }

    pub fn param_count(&self) -> usize {
        self.params.len()
    }

    /// Project a text vector `s_text` onto the L2-normalized CLIP hypersphere $\mathbb{S}^{\text{out\_dim}-1}$.
    pub fn project(&self, s_text: &[f32]) -> Vec<f32> {
        assert_eq!(s_text.len(), self.in_dim);
        let w_len = self.out_dim * self.in_dim;
        let w = &self.params[0..w_len];
        let b = &self.params[w_len..w_len + self.out_dim];

        let mut raw = vec![0.0f32; self.out_dim];
        for o in 0..self.out_dim {
            let row = &w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut sum = b[o];
            for (&wv, &xv) in row.iter().zip(s_text.iter()) {
                sum += wv * xv;
            }
            raw[o] = sum;
        }
        let norm = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
        let denom = norm.max(1e-6);
        for x in &mut raw {
            *x /= denom;
        }
        raw
    }

    /// Mean cosine distance `1 - cos(project(s_text), s_clip)` + optional collapse-free
    /// Epps–Pulley `SIGReg` regularizer on pre-norm latents (`Slice I4`, `D18`).
    pub fn loss_and_grads(&self, batch: &[(Vec<f32>, Vec<f32>)], grads: Option<&mut [f32]>) -> f32 {
        self.loss_and_grads_with_sigreg(batch, 0.0, 0, 0, grads)
    }

    pub fn loss_and_grads_with_sigreg(
        &self,
        batch: &[(Vec<f32>, Vec<f32>)],
        sigreg_lambda: f32,
        sigreg_slices: usize,
        sigreg_seed: u64,
        mut grads: Option<&mut [f32]>,
    ) -> f32 {
        if batch.is_empty() {
            return 0.0;
        }
        if let Some(ref mut g) = grads {
            g.fill(0.0);
        }

        let w_len = self.out_dim * self.in_dim;
        let inv_b = 1.0 / (batch.len() as f32);
        let mut total_loss = 0.0f32;
        let mut raw_batch: Vec<Vec<f32>> = Vec::with_capacity(batch.len());
        let mut yhat = vec![0.0f32; self.out_dim];

        for (sx, sy) in batch {
            let w = &self.params[0..w_len];
            let b = &self.params[w_len..w_len + self.out_dim];
            let mut raw = vec![0.0f32; self.out_dim];
            for o in 0..self.out_dim {
                let row = &w[o * self.in_dim..(o + 1) * self.in_dim];
                let mut sum = b[o];
                for (&wv, &xv) in row.iter().zip(sx.iter()) {
                    sum += wv * xv;
                }
                raw[o] = sum;
            }
            let norm = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
            let inv_norm = 1.0 / norm.max(1e-6);
            let mut dot_sy = 0.0f32;
            for o in 0..self.out_dim {
                yhat[o] = raw[o] * inv_norm;
                dot_sy += yhat[o] * sy[o];
            }
            total_loss += (1.0 - dot_sy) * inv_b;

            // J-M3: emit exact zero cosine gradient when ||raw||_2 <= 1e-6.
            if norm > 1e-6 {
                if let Some(ref mut g) = grads {
                    let scale = -inv_b / norm;
                    for o in 0..self.out_dim {
                        let d_raw = scale * (sy[o] - yhat[o] * dot_sy);
                        g[w_len + o] += d_raw;
                        let g_row = &mut g[o * self.in_dim..(o + 1) * self.in_dim];
                        for (gw, &xv) in g_row.iter_mut().zip(sx.iter()) {
                            *gw += d_raw * xv;
                        }
                    }
                }
            }
            raw_batch.push(raw);
        }

        if sigreg_lambda > 0.0 && sigreg_slices > 0 {
            let (sig_loss, sig_grads) = crate::jepa::sigreg::sigreg_epps_pulley_loss(
                &raw_batch,
                sigreg_slices,
                sigreg_seed,
            );
            total_loss += sigreg_lambda * sig_loss;
            if let Some(ref mut g) = grads {
                for ((sx, _), d_sig) in batch.iter().zip(sig_grads.iter()) {
                    for o in 0..self.out_dim {
                        let d_raw = sigreg_lambda * d_sig[o];
                        g[w_len + o] += d_raw;
                        let g_row = &mut g[o * self.in_dim..(o + 1) * self.in_dim];
                        for (gw, &xv) in g_row.iter_mut().zip(sx.iter()) {
                            *gw += d_raw * xv;
                        }
                    }
                }
            }
        }

        total_loss
    }

    pub fn to_cjep_bytes(&self) -> Vec<u8> {
        encode_cjep(
            ARCH_VERSION_VISION_BRIDGE,
            self.in_dim as u32,
            0,
            self.out_dim as u32,
            0,
            &self.params,
        )
    }

    pub fn from_cjep_bytes(bytes: &[u8]) -> Result<Self> {
        let p = decode_cjep(bytes)?;
        if p.arch_version != ARCH_VERSION_VISION_BRIDGE {
            bail!(
                "unsupported VisionBridgePredictor arch_version {} (expected {})",
                p.arch_version,
                ARCH_VERSION_VISION_BRIDGE
            );
        }
        let in_dim = p.embed_dim as usize;
        let out_dim = p.num_heads as usize;
        ensure!(in_dim > 0 && out_dim > 0, "zero vision bridge dims");
        let expected = out_dim * in_dim + out_dim;
        ensure!(
            p.params.len() == expected,
            "vision bridge CJEP param count {} != expected {}",
            p.params.len(),
            expected
        );
        Ok(Self {
            in_dim,
            out_dim,
            params: p.params,
        })
    }
}

pub fn train_vision_bridge_epochs(
    bridge: &mut VisionBridgePredictor,
    pairs: &[(Vec<f32>, Vec<f32>)],
    epochs: usize,
    batch_size: usize,
    lr: f32,
    weight_decay: f32,
    seed: u64,
) -> Option<(u64, f32)> {
    if pairs.len() < 4 || epochs == 0 {
        return None;
    }
    let eff_bs = batch_size.max(4).min(pairs.len());
    let w_len = bridge.out_dim * bridge.in_dim;
    let decay_mask: Vec<bool> = (0..bridge.param_count()).map(|idx| idx < w_len).collect();
    let mut opt = AdamW::new(bridge.param_count(), decay_mask, lr, weight_decay);
    let mut grads = vec![0.0f32; bridge.param_count()];
    let mut indices: Vec<usize> = (0..pairs.len()).collect();
    let mut rng = StdRng::seed_from_u64(seed);

    let mut steps = 0u64;
    let mut last_loss = 0.0f32;
    for ep in 0..epochs {
        indices.shuffle(&mut rng);
        for (ci, chunk) in indices.chunks(eff_bs).enumerate() {
            if chunk.len() < 4 {
                continue;
            }
            let batch: Vec<(Vec<f32>, Vec<f32>)> =
                chunk.iter().map(|&i| pairs[i].clone()).collect();
            let step_seed = seed.wrapping_add((ep as u64) * 131).wrapping_add(ci as u64);
            let loss = bridge.loss_and_grads_with_sigreg(
                &batch,
                crate::jepa::sigreg::DEFAULT_SIGREG_LAMBDA,
                crate::jepa::sigreg::DEFAULT_SIGREG_SLICES,
                step_seed,
                Some(&mut grads),
            );
            if !loss.is_finite() || !grads.iter().all(|g| g.is_finite()) {
                continue;
            }
            opt.step(&mut bridge.params, &mut grads);
            steps += 1;
            last_loss = loss;
        }
    }
    if steps == 0 {
        None
    } else {
        Some((steps, last_loss))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cerebellum_bce_grad_check_and_extreme_logit_stability() {
        // J-M6: extreme logits must never overflow to Inf or NaN.
        let (l_pos, g_pos) = stable_bce_with_logits(500.0, 1.0);
        let (l_neg, g_neg) = stable_bce_with_logits(-500.0, 0.0);
        assert!(l_pos.is_finite() && l_pos.abs() < 1e-5 && g_pos.abs() < 1e-5);
        assert!(l_neg.is_finite() && l_neg.abs() < 1e-5 && g_neg.abs() < 1e-5);

        let d = 6usize;
        let h = 8usize;
        let mut model = CerebellumPredictor::new(d, h, 42);
        let mut rng = StdRng::seed_from_u64(77);
        let mut batch = Vec::new();
        for i in 0..6 {
            let rc: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let rp: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
            batch.push(CerebellumSample::sanitized(&rc, &rp, i % 2 == 0, d).unwrap());
        }

        let mut grads = vec![0.0f32; model.param_count()];
        model.loss_and_grads(&batch, Some(&mut grads));

        let eps = 1e-3f32;
        for (idx, &ag) in grads.iter().enumerate() {
            let orig = model.params[idx];
            model.params[idx] = orig + eps;
            let lp = model.loss_and_grads(&batch, None);
            model.params[idx] = orig - eps;
            let lm = model.loss_and_grads(&batch, None);
            model.params[idx] = orig;
            let num = (lp - lm) / (2.0 * eps);
            let err = (ag - num).abs();
            assert!(
                err < 1.5e-3,
                "cerebellum grad mismatch at {idx}: analytical={ag} numerical={num} err={err}"
            );
        }

        let blob = model.to_cjep_bytes();
        let restored = CerebellumPredictor::from_cjep_bytes(&blob).unwrap();
        assert_eq!(restored.params, model.params);
    }

    #[test]
    fn cerebellum_learns_context_conditioned_procedure_winner() {
        let d = 16usize;
        let mut model = CerebellumPredictor::new(d, 24, 2026);
        let axis = |i: usize| -> Vec<f32> {
            let mut v = vec![0.0f32; d];
            v[i] = 1.0;
            v
        };
        let ctx1 = axis(0);
        let ctx2 = axis(1);
        let proc_a = axis(2);
        let proc_b = axis(3);

        let mut samples = Vec::new();
        for _ in 0..4 {
            samples.push(CerebellumSample::sanitized(&ctx1, &proc_a, true, d).unwrap());
            samples.push(CerebellumSample::sanitized(&ctx1, &proc_b, false, d).unwrap());
            samples.push(CerebellumSample::sanitized(&ctx2, &proc_a, false, d).unwrap());
            samples.push(CerebellumSample::sanitized(&ctx2, &proc_b, true, d).unwrap());
        }
        train_cerebellum_epochs(&mut model, &samples, 80, 8, 1.5e-2, 1e-4, 9).unwrap();

        assert!(model.predict_win_prob(&ctx1, &proc_a) > 0.85);
        assert!(model.predict_win_prob(&ctx1, &proc_b) < 0.15);
        assert!(model.predict_win_prob(&ctx2, &proc_b) > 0.85);
        assert!(model.predict_win_prob(&ctx2, &proc_a) < 0.15);
    }

    #[test]
    fn vision_bridge_grad_check_and_codec_roundtrip() {
        let mut bridge = VisionBridgePredictor::new(5, 7, 123);
        let mut rng = StdRng::seed_from_u64(55);
        let mut batch = Vec::new();
        for _ in 0..4 {
            let rx: Vec<f32> = (0..5).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let ry: Vec<f32> = (0..7).map(|_| rng.gen_range(-1.0..1.0)).collect();
            batch.push((
                l2_normalize_checked(&rx).unwrap(),
                l2_normalize_checked(&ry).unwrap(),
            ));
        }

        let mut grads = vec![0.0f32; bridge.param_count()];
        bridge.loss_and_grads(&batch, Some(&mut grads));

        let eps = 1e-3f32;
        for (idx, &ag) in grads.iter().enumerate() {
            let orig = bridge.params[idx];
            bridge.params[idx] = orig + eps;
            let lp = bridge.loss_and_grads(&batch, None);
            bridge.params[idx] = orig - eps;
            let lm = bridge.loss_and_grads(&batch, None);
            bridge.params[idx] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!((ag - num).abs() < 1.5e-3);
        }

        let blob = bridge.to_cjep_bytes();
        let restored = VisionBridgePredictor::from_cjep_bytes(&blob).unwrap();
        assert_eq!(restored.params, bridge.params);

        // Also verify finite-difference gradients with `SIGReg` enabled (`I4`)!
        let mut sig_grads = vec![0.0f32; bridge.param_count()];
        bridge.loss_and_grads_with_sigreg(&batch, 0.25, 32, 9001, Some(&mut sig_grads));
        for (idx, &ag) in sig_grads.iter().enumerate() {
            let orig = bridge.params[idx];
            bridge.params[idx] = orig + eps;
            let lp = bridge.loss_and_grads_with_sigreg(&batch, 0.25, 32, 9001, None);
            bridge.params[idx] = orig - eps;
            let lm = bridge.loss_and_grads_with_sigreg(&batch, 0.25, 32, 9001, None);
            bridge.params[idx] = orig;
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (ag - num).abs() < 2e-3,
                "vision_bridge+SIGReg grad mismatch at {idx}: ana={ag} num={num}"
            );
        }
    }
}
