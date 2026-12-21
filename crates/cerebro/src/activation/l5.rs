//! Layer-5 (L5) pyramidal two-compartment coincidence detection math (`L0`, `D16`).
//!
//! Models Larkum/Phillips apical dendritic amplification: top-down expectations
//! ($A_m \in [0, 1]$ from working-trajectory lookahead and active prospective goals)
//! amplify a candidate memory *only* when bottom-up basal query evidence ($B_m \in [0, 1]$)
//! clears `basal_floor` ($\theta_B$), preventing top-down context from hallucinating
//! query-irrelevant memories into waking recall.

use crate::storage::vector::cosine;

/// Clamped positive cosine similarity $\cos_+(a, b) = \max(0, \cos(a, b)) \in [0.0, 1.0]$.
#[inline]
pub fn positive_cosine(a: &[f32], b: &[f32]) -> f32 {
    let c = cosine(a, b);
    if c.is_finite() {
        c.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Two-point L5 pyramidal coincidence burst multiplier (`L0`):
///
/// $$g_{\text{L5}}(B_m, A_m) = 1.0 + \gamma_{\text{apical}} \cdot \operatorname{clamp}\!\left(\frac{B_m - \theta_B}{1.0 - \theta_B},\, 0.0,\, 1.0\right) \cdot \operatorname{clamp}(A_m,\, 0.0,\, 1.0)$$
///
/// Returns exact `1.0` whenever bottom-up evidence `basal <= basal_floor`, `apical <= 0.0`,
/// `apical_gain <= 0.0`, or any input is non-finite.
#[inline]
pub fn apical_burst_multiplier(basal: f32, apical: f32, apical_gain: f32, basal_floor: f32) -> f32 {
    if !basal.is_finite()
        || !apical.is_finite()
        || !apical_gain.is_finite()
        || !basal_floor.is_finite()
    {
        return 1.0;
    }
    let gain = apical_gain.clamp(0.0, 1.0);
    let apical_clamped = apical.clamp(0.0, 1.0);
    if gain <= 0.0 || apical_clamped <= 0.0 {
        return 1.0;
    }
    let floor = basal_floor.clamp(0.0, 0.99);
    if basal <= floor {
        return 1.0;
    }
    let basal_gate = ((basal - floor) / (1.0 - floor)).clamp(0.0, 1.0);
    1.0 + gain * basal_gate * apical_clamped
}

/// Top-down Layer-5 apical tuft context bundle assembled once per waking recall (`L1`, `D16`).
#[derive(Debug, Clone, Default)]
pub struct ApicalTuftContext {
    /// Agent's recency-weighted working-memory context $\bar{s}_{\text{ctx}}$ (scoped calls only).
    pub traj_ctx: Option<Vec<f32>>,
    /// 1-step `TemporalNext` JEPA predictions $\{\hat{s}_{\text{traj}, k}\}$ when `associative_v1` is mature.
    pub traj_pred_heads: Vec<Vec<f32>>,
    /// Micro-JEPA maturity factor $\gamma_{\text{mat}} \in [0.0, 0.85]$.
    pub gamma_mat: f32,
    /// Unit-norm embeddings of up to 4 active unresolved `Prospective` intentions in `scope`.
    pub goal_vecs: Vec<Vec<f32>>,
}

impl ApicalTuftContext {
    pub fn is_active(&self) -> bool {
        self.traj_ctx.is_some() || !self.goal_vecs.is_empty()
    }

    /// Combined top-down apical expectation $A_m = \max(0.85 \cdot A_{\text{traj}}(m), A_{\text{goal}}(m)) \in [0, 1]$.
    pub fn apical_signal(&self, s_m: &[f32]) -> f32 {
        let a_traj = match self.traj_ctx {
            Some(ref ctx) if ctx.len() == s_m.len() => {
                let direct = positive_cosine(ctx, s_m);
                let g = self.gamma_mat.clamp(0.0, 1.0);
                if g > 0.0 && !self.traj_pred_heads.is_empty() {
                    let pred_best = self
                        .traj_pred_heads
                        .iter()
                        .filter(|h| h.len() == s_m.len())
                        .map(|h| positive_cosine(h, s_m))
                        .fold(0.0f32, f32::max);
                    (1.0 - g) * direct + g * pred_best
                } else {
                    direct
                }
            }
            _ => 0.0,
        };

        let a_goal = self
            .goal_vecs
            .iter()
            .filter(|gv| gv.len() == s_m.len())
            .map(|gv| positive_cosine(gv, s_m))
            .fold(0.0f32, f32::max);

        (0.85 * a_traj).max(a_goal).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apical_burst_is_exact_unity_below_or_at_basal_floor() {
        // Anti-hallucination invariant: maximal top-down expectation (`apical = 1.0`)
        // cannot boost a memory whose bottom-up query evidence fails `basal_floor`.
        assert_eq!(apical_burst_multiplier(0.0, 1.0, 0.30, 0.22), 1.0);
        assert_eq!(apical_burst_multiplier(0.15, 1.0, 0.30, 0.22), 1.0);
        assert_eq!(apical_burst_multiplier(0.22, 1.0, 0.30, 0.22), 1.0);
    }

    #[test]
    fn apical_burst_is_exact_unity_on_zero_apical_or_non_finite() {
        assert_eq!(apical_burst_multiplier(0.95, 0.0, 0.30, 0.22), 1.0);
        assert_eq!(apical_burst_multiplier(0.95, -0.4, 0.30, 0.22), 1.0);
        assert_eq!(apical_burst_multiplier(0.95, 0.9, 0.0, 0.22), 1.0);
        assert_eq!(apical_burst_multiplier(f32::NAN, 0.9, 0.30, 0.22), 1.0);
        assert_eq!(apical_burst_multiplier(0.9, f32::INFINITY, 0.30, 0.22), 1.0);
    }

    #[test]
    fn apical_burst_ramps_monotonically_above_basal_floor() {
        let mid = apical_burst_multiplier(0.61, 0.80, 0.30, 0.22); // basal_gate = 0.5 -> 1 + 0.30 * 0.5 * 0.8 = 1.12
        let full = apical_burst_multiplier(1.0, 1.0, 0.30, 0.22); // 1.30
        assert!((mid - 1.12).abs() < 1e-5, "got {mid}");
        assert!((full - 1.30).abs() < 1e-5, "got {full}");
        assert!(full > mid && mid > 1.0);
    }

    #[test]
    fn positive_cosine_clamps_antipodal_to_zero() {
        let a = [1.0f32, 0.0];
        let b = [-1.0f32, 0.0];
        assert_eq!(positive_cosine(&a, &b), 0.0);
        assert!((positive_cosine(&a, &a) - 1.0).abs() < 1e-6);
    }
}
