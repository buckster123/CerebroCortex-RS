use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::types::{LinkType, MemoryId};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssociativeLink {
    pub source_id: MemoryId,
    pub target_id: MemoryId,
    pub link_type: LinkType,
    /// Base weight [0, 1] — Hebbian strengthening writes here; decay is computed on-the-fly.
    pub weight: f32,
    pub created_at: DateTime<Utc>,
    pub last_traversed: Option<DateTime<Utc>>,
    pub traversal_count: u32,
}

impl AssociativeLink {
    /// Maximum stored weight of a zero-DDL speculative nascent REM spine (`L2`, `D16`).
    pub const NASCENT_SPINE_MAX_WEIGHT: f32 = 0.35;

    pub fn new(source_id: MemoryId, target_id: MemoryId, link_type: LinkType, weight: f32) -> Self {
        Self {
            source_id,
            target_id,
            link_type,
            weight: weight.clamp(0.0, 1.0),
            created_at: Utc::now(),
            last_traversed: None,
            traversal_count: 0,
        }
    }

    /// Effective weight accounting for link age — FSRS-style power-law decay:
    ///   w_eff = w × (1 + age_days / (9 × H))^{-1}
    ///
    /// Same formula as Python `effective_link_weight()` in `activation/spreading.py`.
    /// H = halflife_days (default 30). At 9H days without traversal, effective weight = 0.5 × stored.
    /// If `last_traversed` is None, uses `created_at` as the reference point.
    pub fn effective_weight(&self, now: DateTime<Utc>, halflife_days: f32) -> f32 {
        let reference = self.last_traversed.unwrap_or(self.created_at);
        let age_days = (now - reference).num_seconds().max(0) as f32 / 86400.0;
        if age_days <= 0.0 || halflife_days <= 0.0 {
            return self.weight;
        }
        let decay = (1.0 + age_days / (9.0 * halflife_days)).powi(-1);
        self.weight * decay
    }

    /// Zero-DDL discriminator for speculative Dream REM nascent dendritic spines (`L2`, `D16`):
    /// normal Hebbian/auto links start with `last_traversed == None`, and re-assertions or
    /// waking walks bump `traversal_count >= 1`, whereas fresh REM bridges carry
    /// `traversal_count == 0 && last_traversed.is_some() && weight <= 0.35`.
    pub fn is_nascent_spine(&self) -> bool {
        self.traversal_count == 0
            && self.last_traversed.is_some()
            && self.weight <= Self::NASCENT_SPINE_MAX_WEIGHT
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{LinkType, MemoryId};
    use chrono::Duration;

    fn make_link() -> AssociativeLink {
        AssociativeLink::new(
            MemoryId("a".into()),
            MemoryId("b".into()),
            LinkType::Semantic,
            1.0,
        )
    }

    #[test]
    fn brand_new_link_full_weight() {
        let now = Utc::now();
        let mut link = make_link();
        link.created_at = now;
        let eff = link.effective_weight(now, 30.0);
        assert!((eff - 1.0).abs() < 1e-6, "got {eff}");
    }

    #[test]
    fn at_nine_halflives_is_half() {
        // age = 9 × H → decay = (1 + 1)^{-1} = 0.5
        let now = Utc::now();
        let mut link = make_link();
        link.created_at = now - Duration::days(270); // 9 × 30 days
        let eff = link.effective_weight(now, 30.0);
        assert!((eff - 0.5).abs() < 1e-5, "got {eff}");
    }

    #[test]
    fn at_one_halflife_is_ninety_pct() {
        // age = 30, H = 30 → decay = (1 + 30/270)^{-1} = (10/9)^{-1} = 0.9
        let now = Utc::now();
        let mut link = make_link();
        link.created_at = now - Duration::days(30);
        let eff = link.effective_weight(now, 30.0);
        assert!((eff - 0.9).abs() < 1e-5, "got {eff}");
    }

    #[test]
    fn uses_last_traversed_not_created_at() {
        let now = Utc::now();
        let mut link = make_link();
        link.created_at = now - Duration::days(270); // very old
        link.last_traversed = Some(now); // but just traversed
        let eff = link.effective_weight(now, 30.0);
        assert!(
            (eff - 1.0).abs() < 1e-6,
            "just traversed should be ~1.0, got {eff}"
        );
    }

    #[test]
    fn nascent_spine_fingerprint_distinguishes_rem_bridges() {
        let now = Utc::now();
        let normal = make_link();
        assert!(!normal.is_nascent_spine());

        let rem_nascent = AssociativeLink {
            source_id: MemoryId("a".into()),
            target_id: MemoryId("b".into()),
            link_type: LinkType::Semantic,
            weight: 0.28,
            created_at: now,
            last_traversed: Some(now),
            traversal_count: 0,
        };
        assert!(rem_nascent.is_nascent_spine());

        let mut graduated = rem_nascent.clone();
        graduated.weight = 0.50;
        graduated.traversal_count = 1;
        assert!(!graduated.is_nascent_spine());
    }
}
