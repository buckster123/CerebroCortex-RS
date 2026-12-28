pub mod cerebellum_mlp;
pub mod codec;
pub mod loss;
pub mod mlp;
pub mod precession;
pub mod procrustes;
pub mod sigreg;
pub mod sinkhorn;
pub mod trajectory;

use std::sync::Arc;

pub use cerebellum_mlp::{
    stable_bce_with_logits, train_cerebellum_epochs, train_vision_bridge_epochs,
    CerebellumPredictor, CerebellumSample, VisionBridgePredictor, ARCH_VERSION_CEREBELLUM,
    ARCH_VERSION_VISION_BRIDGE, CLIP_EMBEDDING_DIM, DEFAULT_CEREBELLUM_HIDDEN,
};
pub use codec::{decode_cjep, encode_cjep, CjepPayload, CJEP_HEADER_BYTES, CJEP_MAGIC};
pub use loss::{
    compute_batch_loss_and_grads, train_epochs, LossConfig, TrainBurstSummary, TrainSample,
};
pub use mlp::{
    clip_grad_norm_in_place, AdamW, ForwardCache, MicroJepaPredictor, ARCH_VERSION_ASSOCIATIVE,
};
pub use precession::{
    bundle_episode, precess, precess_tail_in_place, probe_at_step, quat_left_mul,
    relative_order_score, PRECESSION_BLOCKS, PRECESSION_DIM, STATIC_SUBSPACE_DIM,
    TAIL_SUBSPACE_DIM,
};
pub use procrustes::{
    center_and_unit_norm, compute_modality_mean, evaluate_bridge_cosine,
    fit_stiefel_procrustes_paired, jacobi_thin_svd_tall, solve_stiefel_from_covariance,
    StiefelBridge, ThinSvdResult, ARCH_VERSION_STIEFEL_BRIDGE, STIEFEL_FLAG_CENTERED,
    STIEFEL_FLAG_SINKHORN_REFINED,
};
pub use sigreg::{sigreg_epps_pulley_loss, DEFAULT_SIGREG_LAMBDA, DEFAULT_SIGREG_SLICES};
pub use sinkhorn::{
    fit_stiefel_with_sinkhorn_refinement, sinkhorn_log_stabilized, StiefelFitSummary,
    DEFAULT_SINKHORN_EPS, DEFAULT_SINKHORN_ITERS, DEFAULT_SINKHORN_ROUNDS, DEFAULT_UNPAIRED_WEIGHT,
};
pub use trajectory::{
    compute_surprise_z, TrajectoryBuffer, SURPRISE_VAR_FLOOR, TRAJECTORY_MAX_AGE_SECS,
    TRAJECTORY_MIN_CTX_NORM, TRAJECTORY_TAU_SECS, TRAJECTORY_WINDOW,
};

pub const MODEL_KEY_ASSOCIATIVE: &str = "associative_v1";
pub const MODEL_KEY_CEREBELLUM: &str = "cerebellum_v1";
pub const MODEL_KEY_VISION_BRIDGE: &str = "vision_bridge_v1";
pub const MODEL_KEY_AUDIO_BRIDGE: &str = "audio_bridge_v1";
pub const MODEL_KEY_SOMA_BRIDGE: &str = "soma_bridge_v1";
pub const MODEL_KEY_TIER_BRIDGE_384_768: &str = "tier_bridge_384_768_v1";

pub const META_KEY_AUDIO_EMBEDDING: &str = "audio_embedding_b64";
pub const META_KEY_SOMA_EMBEDDING: &str = "soma_embedding_b64";

pub const NUM_CONDITIONS: usize = 8;
pub const COND_DIM: usize = 32;
pub const DEFAULT_HIDDEN_DIM: usize = 512;
pub const DEFAULT_NUM_HEADS: usize = 3;

/// 8-slot transition conditioning token (`PF-04`, `docs/jepa/GROUNDING_MAP.md` §2.1).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransitionCondition {
    TemporalNext = 0,
    CausalLink = 1,
    CoActivated = 2,
    ProceduralEffect = 3,
    SchemaAbstraction = 4,
    AnalogicalBridge = 5,
    Reserved6 = 6,
    Reserved7 = 7,
}

impl TransitionCondition {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::TemporalNext,
            1 => Self::CausalLink,
            2 => Self::CoActivated,
            3 => Self::ProceduralEffect,
            4 => Self::SchemaAbstraction,
            5 => Self::AnalogicalBridge,
            6 => Self::Reserved6,
            _ => Self::Reserved7,
        }
    }
}

/// Raw SQLite row from `jepa_models`.
#[derive(Debug, Clone)]
pub struct JepaModelRecord {
    pub model_key: String,
    pub embed_model_id: String,
    pub embed_dim: usize,
    pub arch_version: u32,
    pub step_count: u64,
    pub ema_loss: f32,
    pub ema_surprise: f32,
    pub var_surprise: f32,
    pub weights_blob: Vec<u8>,
    pub updated_at: String,
}

/// Live in-memory `associative_v1` predictor snapshot.
#[derive(Debug, Clone)]
pub struct AssociativeJepaState {
    pub predictor: MicroJepaPredictor,
    pub embed_model_id: String,
    pub step_count: u64,
    pub ema_loss: f32,
    pub ema_surprise: f32,
    pub var_surprise: f32,
    pub eff_batch_size: usize,
    pub updated_at: Option<String>,
}

impl AssociativeJepaState {
    pub fn maturity_gamma(&self) -> f32 {
        maturity_gamma(self.step_count, self.ema_loss, self.eff_batch_size)
    }

    pub fn is_ready(&self, min_steps: u64) -> bool {
        self.step_count >= min_steps.max(1)
    }

    pub fn from_record(rec: &JepaModelRecord) -> anyhow::Result<Self> {
        let predictor = MicroJepaPredictor::from_cjep_bytes(&rec.weights_blob)?;
        anyhow::ensure!(
            predictor.embed_dim == rec.embed_dim,
            "jepa_models.embed_dim ({}) != CJEP header embed_dim ({})",
            rec.embed_dim,
            predictor.embed_dim
        );
        Ok(Self {
            predictor,
            embed_model_id: rec.embed_model_id.clone(),
            step_count: rec.step_count,
            ema_loss: rec.ema_loss,
            ema_surprise: rec.ema_surprise,
            var_surprise: rec.var_surprise,
            eff_batch_size: 64,
            updated_at: Some(rec.updated_at.clone()),
        })
    }
}

/// Live in-memory `cerebellum_v1` action-conditioned outcome predictor snapshot (`J4`).
#[derive(Debug, Clone)]
pub struct CerebellumJepaState {
    pub predictor: CerebellumPredictor,
    pub embed_model_id: String,
    pub step_count: u64,
    pub ema_loss: f32,
    pub updated_at: Option<String>,
}

impl CerebellumJepaState {
    pub fn is_ready(&self, min_steps: u64) -> bool {
        self.step_count >= min_steps.max(1)
    }

    /// Context-conditioned blending factor $\beta_{\text{sim}} \in [0.0, 0.35]$ (`RFC-JEPA-03` §3.1).
    pub fn sim_beta(&self) -> f32 {
        if self.step_count == 0 {
            return 0.0;
        }
        (0.35 * (1.0 - (-(self.step_count as f32) / 40.0).exp())).clamp(0.0, 0.35)
    }

    pub fn from_record(rec: &JepaModelRecord) -> anyhow::Result<Self> {
        let predictor = CerebellumPredictor::from_cjep_bytes(&rec.weights_blob)?;
        anyhow::ensure!(
            predictor.embed_dim == rec.embed_dim,
            "jepa_models.embed_dim ({}) != cerebellum CJEP embed_dim ({})",
            rec.embed_dim,
            predictor.embed_dim
        );
        Ok(Self {
            predictor,
            embed_model_id: rec.embed_model_id.clone(),
            step_count: rec.step_count,
            ema_loss: rec.ema_loss,
            updated_at: Some(rec.updated_at.clone()),
        })
    }
}

/// Cross-modal vision bridge payload (`arch_version = 4` closed-form `StiefelBridge`
/// with seamless backward-compatible load of `arch_version = 3` `VisionBridgePredictor`).
#[derive(Debug, Clone)]
pub enum VisionBridgeModel {
    Stiefel(StiefelBridge),
    LegacyLinear(VisionBridgePredictor),
}

impl VisionBridgeModel {
    /// Dimension of the semantic text hub (e.g. `384`).
    pub fn hub_dim(&self) -> usize {
        match self {
            Self::Stiefel(b) => b.out_dim,
            Self::LegacyLinear(p) => p.in_dim,
        }
    }

    /// Dimension of the visual modality representation (e.g. `512` CLIP or `1536` `[CLS ; mean_patch]`).
    pub fn modality_dim(&self) -> usize {
        match self {
            Self::Stiefel(b) => b.in_dim,
            Self::LegacyLinear(p) => p.out_dim,
        }
    }

    pub fn arch_version(&self) -> u32 {
        match self {
            Self::Stiefel(_) => ARCH_VERSION_STIEFEL_BRIDGE,
            Self::LegacyLinear(_) => ARCH_VERSION_VISION_BRIDGE,
        }
    }

    /// Project a hub text vector (`384d`) into visual modality space (`512d` / `1536d`).
    pub fn project_from_hub(&self, y_hub: &[f32]) -> Vec<f32> {
        match self {
            Self::Stiefel(b) => b.project_from_hub(y_hub),
            Self::LegacyLinear(p) => p.project(y_hub),
        }
    }

    /// Project a visual vector (`512d` / `1536d`) into the semantic text hub (`384d`).
    /// Available whenever the bridge has been fit as an orthonormal `StiefelBridge` (`v4`).
    pub fn project_to_hub(&self, x_mod: &[f32]) -> Option<Vec<f32>> {
        match self {
            Self::Stiefel(b) => Some(b.project_to_hub(x_mod)),
            Self::LegacyLinear(_) => None,
        }
    }

    pub fn heldout_cosine(&self) -> Option<f32> {
        match self {
            Self::Stiefel(b) => Some(b.heldout_cosine),
            Self::LegacyLinear(_) => None,
        }
    }

    pub fn matched_decoder_sigma(&self) -> Option<f32> {
        match self {
            Self::Stiefel(b) => Some(b.matched_decoder_sigma()),
            Self::LegacyLinear(_) => None,
        }
    }

    pub fn to_cjep_bytes(&self) -> Vec<u8> {
        match self {
            Self::Stiefel(b) => b.to_cjep_bytes(),
            Self::LegacyLinear(p) => p.to_cjep_bytes(),
        }
    }

    pub fn from_cjep_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        anyhow::ensure!(
            bytes.len() >= CJEP_HEADER_BYTES && bytes[0..4] == CJEP_MAGIC,
            "invalid CJEP header in vision_bridge_v1"
        );
        let arch = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        match arch {
            ARCH_VERSION_STIEFEL_BRIDGE => {
                Ok(Self::Stiefel(StiefelBridge::from_cjep_bytes(bytes)?))
            }
            ARCH_VERSION_VISION_BRIDGE => Ok(Self::LegacyLinear(
                VisionBridgePredictor::from_cjep_bytes(bytes)?,
            )),
            other => anyhow::bail!(
                "unsupported vision_bridge_v1 CJEP arch_version {other} (expected 4 or 3)"
            ),
        }
    }
}

/// Live in-memory `vision_bridge_v1` cross-modal text<->vision bridge snapshot (`J4`, `P0`, `D19`).
#[derive(Debug, Clone)]
pub struct VisionBridgeJepaState {
    pub model: VisionBridgeModel,
    pub embed_model_id: String,
    pub step_count: u64,
    pub ema_loss: f32,
    pub updated_at: Option<String>,
}

impl VisionBridgeJepaState {
    pub fn is_ready(&self, min_steps: u64) -> bool {
        match self.model {
            // Closed-form Stiefel SVD reaches the global optimum in a single fit.
            VisionBridgeModel::Stiefel(_) => self.step_count >= 1,
            VisionBridgeModel::LegacyLinear(_) => self.step_count >= min_steps.max(1),
        }
    }

    pub fn from_record(rec: &JepaModelRecord) -> anyhow::Result<Self> {
        let model = VisionBridgeModel::from_cjep_bytes(&rec.weights_blob)?;
        anyhow::ensure!(
            model.hub_dim() == rec.embed_dim,
            "jepa_models.embed_dim ({}) != vision_bridge hub_dim ({})",
            rec.embed_dim,
            model.hub_dim()
        );
        Ok(Self {
            model,
            embed_model_id: rec.embed_model_id.clone(),
            step_count: rec.step_count,
            ema_loss: rec.ema_loss,
            updated_at: Some(rec.updated_at.clone()),
        })
    }
}

/// Live in-memory orthonormal `StiefelBridge` snapshot for acoustic (`audio_bridge_v1`),
/// somatic (`soma_bridge_v1`), or inter-tier (`tier_bridge_384_768_v1`) docking (`Slice P3`, `D19`).
#[derive(Debug, Clone)]
pub struct StiefelBridgeJepaState {
    pub bridge: StiefelBridge,
    pub embed_model_id: String,
    pub step_count: u64,
    pub ema_loss: f32,
    pub updated_at: Option<String>,
}

impl StiefelBridgeJepaState {
    #[inline]
    pub fn is_ready(&self) -> bool {
        self.step_count >= 1
    }

    pub fn from_record(rec: &JepaModelRecord) -> anyhow::Result<Self> {
        let bridge = StiefelBridge::from_cjep_bytes(&rec.weights_blob)?;
        anyhow::ensure!(
            bridge.out_dim == rec.embed_dim,
            "jepa_models.embed_dim ({}) != StiefelBridge out_dim ({})",
            rec.embed_dim,
            bridge.out_dim
        );
        Ok(Self {
            bridge,
            embed_model_id: rec.embed_model_id.clone(),
            step_count: rec.step_count,
            ema_loss: rec.ema_loss,
            updated_at: Some(rec.updated_at.clone()),
        })
    }
}

/// Lock-free snapshot of loaded Micro-JEPA & Platonic Stiefel bridge models (`PF-07`, `D19`).
///
/// Wrapped in `std::sync::RwLock<Arc<JepaRegistry>>` inside `CerebroCortex` so
/// forward passes clone an `Arc` in nanoseconds without ever touching `storage: tokio::sync::RwLock`.
#[derive(Debug, Clone, Default)]
pub struct JepaRegistry {
    pub enabled: bool,
    pub associative: Option<Arc<AssociativeJepaState>>,
    pub cerebellum: Option<Arc<CerebellumJepaState>>,
    pub vision_bridge: Option<Arc<VisionBridgeJepaState>>,
    pub audio_bridge: Option<Arc<StiefelBridgeJepaState>>,
    pub soma_bridge: Option<Arc<StiefelBridgeJepaState>>,
}

impl JepaRegistry {
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            associative: None,
            cerebellum: None,
            vision_bridge: None,
            audio_bridge: None,
            soma_bridge: None,
        }
    }

    pub fn ready_associative(&self, min_steps: u64) -> Option<Arc<AssociativeJepaState>> {
        if !self.enabled {
            return None;
        }
        self.associative
            .as_ref()
            .filter(|st| st.is_ready(min_steps))
            .cloned()
    }

    pub fn ready_cerebellum(&self, min_steps: u64) -> Option<Arc<CerebellumJepaState>> {
        if !self.enabled {
            return None;
        }
        self.cerebellum
            .as_ref()
            .filter(|st| st.is_ready(min_steps))
            .cloned()
    }

    pub fn ready_vision_bridge(&self, min_steps: u64) -> Option<Arc<VisionBridgeJepaState>> {
        if !self.enabled {
            return None;
        }
        self.vision_bridge
            .as_ref()
            .filter(|st| st.is_ready(min_steps))
            .cloned()
    }

    pub fn ready_audio_bridge(&self) -> Option<Arc<StiefelBridgeJepaState>> {
        if !self.enabled {
            return None;
        }
        self.audio_bridge
            .as_ref()
            .filter(|st| st.is_ready())
            .cloned()
    }

    pub fn ready_soma_bridge(&self) -> Option<Arc<StiefelBridgeJepaState>> {
        if !self.enabled {
            return None;
        }
        self.soma_bridge
            .as_ref()
            .filter(|st| st.is_ready())
            .cloned()
    }
}

/// Validate finiteness and L2-normalize `v` (`J-M1`: rejects vectors with `||v||_2 < 1e-6`).
pub fn l2_normalize_checked(v: &[f32]) -> Option<Vec<f32>> {
    if v.is_empty() || !v.iter().all(|x| x.is_finite()) {
        return None;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if !norm.is_finite() || norm < 1e-6 {
        return None;
    }
    let inv = 1.0 / norm;
    Some(v.iter().map(|x| x * inv).collect())
}

/// Confidence-discount maturity factor $\gamma_{\text{mat}} \in [0.0, 0.85]$ (`RFC-JEPA-02` §1 + `J-S3`).
pub fn maturity_gamma(step_count: u64, ema_loss: f32, eff_batch_size: usize) -> f32 {
    if step_count == 0 {
        return 0.0;
    }
    let step_term = 1.0 - (-(step_count as f32) / 250.0).exp();
    let denom = (eff_batch_size.max(8) as f32).ln().max(1.0);
    let loss_clean = if ema_loss.is_finite() {
        ema_loss.max(0.0)
    } else {
        denom
    };
    let loss_term = (1.0 - loss_clean / denom).clamp(0.2, 1.0);
    (0.85 * step_term * loss_term).clamp(0.0, 0.85)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::vector::cosine;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    #[test]
    fn jepa_param_count_and_cjep_codec_roundtrip() {
        let model = MicroJepaPredictor::new_default(42);
        // Exact parameter count pinned in docs/jepa/GROUNDING_MAP.md §2.2: 1,331,587 f32s.
        assert_eq!(model.param_count(), 1_331_587);

        let blob = model.to_cjep_bytes();
        assert_eq!(blob.len(), 32 + 1_331_587 * 4);

        let restored = MicroJepaPredictor::from_cjep_bytes(&blob).unwrap();
        assert_eq!(restored.params, model.params);

        // Corrupting a payload byte trips FNV-1a checksum verification.
        let mut corrupted = blob.clone();
        corrupted[40] ^= 0xFF;
        assert!(MicroJepaPredictor::from_cjep_bytes(&corrupted).is_err());
    }

    #[test]
    fn jepa_l2_jacobian_emits_zero_at_origin() {
        // J-M3: when sx == 0 and alpha == 0, ||y_tilde||_2 == 0 <= 1e-6 -> exact zero gradient.
        let mut model = MicroJepaPredictor::new(8, 4, 12, 2, 7);
        model.params.fill(0.0);
        let sx = vec![0.0f32; 8];
        let (_preds, cache) = model.forward_with_cache(&sx, TransitionCondition::CausalLink);
        let upstream = vec![vec![1.0f32; 8], vec![-1.0f32; 8]];
        let mut grads = vec![0.0f32; model.param_count()];
        model.backward(&cache, &upstream, &mut grads);
        assert!(
            grads.iter().all(|&g| g == 0.0),
            "J-M3: backward Jacobian must emit exact 0 at ||y_tilde||_2 <= 1e-6"
        );
    }

    #[test]
    fn jepa_grad_check() {
        // Gate J1: central finite-difference vs analytical backprop across ALL parameter groups
        // (E_c, W1, b1, LN1 gamma/beta, W2, b2, LN2 gamma/beta, W3, W_out, b_out, alpha_k).
        let d = 8usize;
        let dc = 4usize;
        let h = 10usize;
        let k = 3usize;
        let mut model = MicroJepaPredictor::new(d, dc, h, k, 12345);
        // Set alpha_k slightly higher so inter-head diversity margin also exercises non-zero hinge grads.
        let mut rng = StdRng::seed_from_u64(99);
        let mut batch = Vec::new();
        let conds = [
            TransitionCondition::TemporalNext,
            TransitionCondition::CausalLink,
            TransitionCondition::SchemaAbstraction,
            TransitionCondition::AnalogicalBridge,
        ];
        for i in 0..8 {
            let raw_x: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let raw_y: Vec<f32> = (0..d).map(|_| rng.gen_range(-1.0..1.0)).collect();
            batch.push(
                TrainSample::sanitized(
                    &raw_x,
                    conds[i % conds.len()],
                    &raw_y,
                    0.5 + 0.1 * i as f32,
                    d,
                )
                .unwrap(),
            );
        }

        // Pin winner heads and set stop_grad_winner = false so L(theta) is a smooth scalar potential.
        let forced_winners = vec![0, 1, 2, 0, 1, 2, 0, 1];
        let cfg = LossConfig {
            tau: 0.25, // smooth temperature for f32 central-difference stability
            wta_leak: 0.10,
            div_margin: 0.50, // active repulsion so diversity backward is verified too
            div_weight: 0.25,
            dup_mask_cos: 0.98,
            stop_grad_winner: false,
            explore_prob: 0.0,
        };

        let mut analytical = vec![0.0f32; model.param_count()];
        let base_loss = compute_batch_loss_and_grads(
            &model,
            &batch,
            &cfg,
            Some(&forced_winners),
            None,
            Some(&mut analytical),
        );
        assert!(base_loss.is_finite());

        let eps = 5e-4_f32;
        let mut max_err = 0.0f32;
        for (idx, &ana) in analytical.iter().enumerate() {
            let orig = model.params[idx];
            model.params[idx] = orig + eps;
            let loss_plus = compute_batch_loss_and_grads(
                &model,
                &batch,
                &cfg,
                Some(&forced_winners),
                None,
                None,
            );
            model.params[idx] = orig - eps;
            let loss_minus = compute_batch_loss_and_grads(
                &model,
                &batch,
                &cfg,
                Some(&forced_winners),
                None,
                None,
            );
            model.params[idx] = orig;

            let numeric = (loss_plus - loss_minus) / (2.0 * eps);
            let denom = numeric.abs().max(ana.abs()).max(1.0);
            let err = (ana - numeric).abs() / denom;
            if err > max_err {
                max_err = err;
            }
            assert!(
                err < 1e-2 && (ana - numeric).abs() < 1.5e-3 || err < 1e-3,
                "grad mismatch at param {idx}: analytical={ana:.6}, numeric={numeric:.6}, rel_err={err:.6}"
            );
        }
        assert!(
            max_err < 2e-3,
            "overall max relative grad error {max_err} exceeded f32 central-diff bound"
        );
    }

    #[test]
    fn jepa_multihead_branching() {
        // Gate J1: synthetic branching A -> B and A -> C where B ⊥ C (dot(B, C) == 0).
        // A single-head MSE model collapses to (B + C) / sqrt(2) (cos ≈ 0.707 with each).
        // Multi-head WTA MicroJepaPredictor must specialize two distinct heads to > 0.90 cosine!
        let d = 32usize;
        let mut predictor = MicroJepaPredictor::new(d, 8, 64, 3, 2026);
        let mut rng = StdRng::seed_from_u64(77);

        let mut a = vec![0.0f32; d];
        a[0] = 1.0;
        let mut b = vec![0.0f32; d];
        b[1] = 1.0; // orthogonal to a and c
        let mut c = vec![0.0f32; d];
        c[2] = 1.0; // orthogonal to a and b

        let mut dataset = Vec::new();
        // Add B and C transitions from A, plus diverse background distractors for InfoNCE negatives.
        for _ in 0..16 {
            dataset.push(
                TrainSample::sanitized(&a, TransitionCondition::CausalLink, &b, 1.5, d).unwrap(),
            );
            dataset.push(
                TrainSample::sanitized(&a, TransitionCondition::CausalLink, &c, 1.5, d).unwrap(),
            );
        }
        for _ in 0..32 {
            let rx: Vec<f32> = (0..d)
                .map(|i| if i < 3 { 0.0 } else { rng.gen_range(-1.0..1.0) })
                .collect();
            let ry: Vec<f32> = (0..d)
                .map(|i| if i < 3 { 0.0 } else { rng.gen_range(-1.0..1.0) })
                .collect();
            dataset.push(
                TrainSample::sanitized(&rx, TransitionCondition::TemporalNext, &ry, 0.8, d)
                    .unwrap(),
            );
        }

        let summary = train_epochs(&mut predictor, &dataset, 90, 32, 5e-3, 1e-4, 9001).unwrap();
        assert!(summary.steps_run > 0 && summary.final_loss.is_finite());

        let heads = predictor.predict(&a, TransitionCondition::CausalLink);
        let mut best_b = (0usize, f32::NEG_INFINITY);
        let mut best_c = (0usize, f32::NEG_INFINITY);
        for (k_idx, h_vec) in heads.iter().enumerate() {
            let cb = cosine(h_vec, &b);
            let cc = cosine(h_vec, &c);
            if cb > best_b.1 {
                best_b = (k_idx, cb);
            }
            if cc > best_c.1 {
                best_c = (k_idx, cc);
            }
        }

        assert_ne!(
            best_b.0, best_c.0,
            "two distinct heads must specialize on orthogonal targets B and C"
        );
        assert!(
            best_b.1 > 0.90,
            "winner head for B must exceed 0.90 cosine, got {:.4}",
            best_b.1
        );
        assert!(
            best_c.1 > 0.90,
            "winner head for C must exceed 0.90 cosine, got {:.4}",
            best_c.1
        );
    }
}
