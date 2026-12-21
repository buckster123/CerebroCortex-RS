//! Per-agent working trajectory ring buffer and predictive-coding surprise math
//! (`RFC-JEPA-03` §1, `PF-06`, `J-M5`).

use std::collections::{HashMap, VecDeque};

use chrono::{DateTime, Utc};

use crate::{
    jepa::{l2_normalize_checked, AssociativeJepaState, TransitionCondition},
    storage::vector::cosine,
    types::AgentId,
};

/// Maximum number of recent `remember()` embeddings retained per agent (`RFC-JEPA-03` §1.1).
pub const TRAJECTORY_WINDOW: usize = 4;

/// Exponential recency half-life scale in seconds ($\tau_w = 300\text{ s}$).
pub const TRAJECTORY_TAU_SECS: f32 = 300.0;

/// Maximum entry age before eviction (`30 min = 1800 s`, `J-M5` prevents overnight underflow).
pub const TRAJECTORY_MAX_AGE_SECS: i64 = 1800;

/// Minimum pre-normalization context vector norm required to evaluate surprise (`J-M5`).
pub const TRAJECTORY_MIN_CTX_NORM: f32 = 1e-4;

/// Variance floor added inside $\sqrt{\sigma_e^2 + 0.0025}$ so $\sigma_e \ge 0.05$ (`J-M5`).
pub const SURPRISE_VAR_FLOOR: f32 = 0.0025;

type TrajectoryEntry = (DateTime<Utc>, Vec<f32>);

/// Bounded per-agent working-memory embedding trajectory ring buffer.
#[derive(Debug, Default)]
pub struct TrajectoryBuffer {
    by_agent: HashMap<Option<AgentId>, VecDeque<TrajectoryEntry>>,
    last_surprise_z: Option<f32>,
}

impl TrajectoryBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Evict entries older than `TRAJECTORY_MAX_AGE_SECS` (`1800s`) and compute the
    /// recency-weighted L2-normalized context vector $\bar{s}_{\text{ctx}}$ (`J-M5`).
    pub fn context_vector(
        &mut self,
        agent: &Option<AgentId>,
        now: DateTime<Utc>,
        expected_dim: usize,
    ) -> Option<Vec<f32>> {
        if expected_dim == 0 {
            return None;
        }
        let q = self.by_agent.get_mut(agent)?;
        evict_expired(q, now);
        compute_weighted_context(q, now, expected_dim)
    }

    /// Side-effect-free read of `agent`'s live working-trajectory context vector
    /// $\bar{s}_{\text{ctx}}$ (`L0` — filters `<= 1800s` with $\tau = 300\text{s}$ exponential
    /// decay without mutating the `VecDeque`).
    pub fn peek_context_vector(
        &self,
        agent: &Option<AgentId>,
        now: DateTime<Utc>,
        expected_dim: usize,
    ) -> Option<Vec<f32>> {
        if expected_dim == 0 {
            return None;
        }
        let q = self.by_agent.get(agent)?;
        compute_weighted_context(q, now, expected_dim)
    }

    /// Push a sanitized unit-norm embedding into `agent`'s $W=4$ ring buffer,
    /// returning the normalized vector if valid.
    pub fn push(
        &mut self,
        agent: Option<AgentId>,
        now: DateTime<Utc>,
        raw_emb: &[f32],
    ) -> Option<Vec<f32>> {
        let unit = l2_normalize_checked(raw_emb)?;
        let q = self.by_agent.entry(agent).or_default();
        evict_expired(q, now);
        while q.len() >= TRAJECTORY_WINDOW {
            q.pop_front();
        }
        q.push_back((now, unit.clone()));
        Some(unit)
    }

    /// Number of active (non-expired) entries currently buffered for `agent`.
    pub fn active_len(&mut self, agent: &Option<AgentId>, now: DateTime<Utc>) -> usize {
        let Some(q) = self.by_agent.get_mut(agent) else {
            return 0;
        };
        evict_expired(q, now);
        q.len()
    }

    pub fn note_surprise(&mut self, z: f32) {
        if z.is_finite() {
            self.last_surprise_z = Some(z);
        }
    }

    pub fn last_surprise_z(&self) -> Option<f32> {
        self.last_surprise_z
    }
}

fn evict_expired(q: &mut VecDeque<TrajectoryEntry>, now: DateTime<Utc>) {
    q.retain(|(ts, _)| (now - *ts).num_seconds() <= TRAJECTORY_MAX_AGE_SECS);
}

fn compute_weighted_context(
    q: &VecDeque<TrajectoryEntry>,
    now: DateTime<Utc>,
    expected_dim: usize,
) -> Option<Vec<f32>> {
    if q.is_empty() {
        return None;
    }
    let mut acc = vec![0.0f32; expected_dim];
    let mut any = false;
    for (ts, vec) in q.iter() {
        if vec.len() != expected_dim {
            continue;
        }
        let age = (now - *ts).num_seconds();
        if age > TRAJECTORY_MAX_AGE_SECS {
            continue;
        }
        let dt = age.max(0) as f32;
        let w = (-dt / TRAJECTORY_TAU_SECS).exp();
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        for (dst, &src) in acc.iter_mut().zip(vec.iter()) {
            *dst += w * src;
        }
        any = true;
    }
    if !any {
        return None;
    }

    let norm = acc.iter().map(|x| x * x).sum::<f32>().sqrt();
    if !norm.is_finite() || norm < TRAJECTORY_MIN_CTX_NORM {
        return None;
    }
    let inv = 1.0 / norm;
    for x in &mut acc {
        *x *= inv;
    }
    Some(acc)
}

/// Evaluate 1-step `TemporalNext` prediction error $e_t \in [0, 2]$ and standardized
/// surprise $z_{\text{surprise}} \in [-2.0, +3.0]$ (`RFC-JEPA-03` §1.1, `J-M5`).
pub fn compute_surprise_z(
    state: &AssociativeJepaState,
    s_ctx: &[f32],
    s_t: &[f32],
) -> Option<(f32, f32)> {
    let d = state.predictor.embed_dim;
    if s_ctx.len() != d || s_t.len() != d {
        return None;
    }
    let heads = state
        .predictor
        .predict(s_ctx, TransitionCondition::TemporalNext);
    if heads.is_empty() {
        return None;
    }
    let best_cos = heads
        .iter()
        .map(|h| cosine(h, s_t))
        .fold(f32::NEG_INFINITY, f32::max);
    if !best_cos.is_finite() {
        return None;
    }
    let err = (1.0 - best_cos).clamp(0.0, 2.0);
    let mu = if state.ema_surprise.is_finite() {
        state.ema_surprise
    } else {
        0.35
    };
    let var = if state.var_surprise.is_finite() {
        state.var_surprise.max(0.0)
    } else {
        0.04
    };
    // J-M5: floor sigma_e >= 0.05 via sqrt(var + 0.0025).
    let sigma = (var + SURPRISE_VAR_FLOOR).sqrt();
    let z = ((err - mu) / sigma).clamp(-2.0, 3.0);
    Some((err, z))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    fn axis(dim: usize, idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; dim];
        v[idx] = 1.0;
        v
    }

    #[test]
    fn trajectory_evicts_entries_older_than_1800s_and_caps_at_4() {
        let mut buf = TrajectoryBuffer::new();
        let agent = Some(AgentId("FORGE".into()));
        let t0 = Utc::now();

        buf.push(agent.clone(), t0 - Duration::seconds(1805), &axis(8, 0));
        assert_eq!(buf.active_len(&agent, t0), 0);
        assert!(buf.context_vector(&agent, t0, 8).is_none());

        for i in 0..6 {
            buf.push(
                agent.clone(),
                t0 + Duration::seconds(i * 10),
                &axis(8, i as usize),
            );
        }
        let t_end = t0 + Duration::seconds(60);
        assert_eq!(buf.active_len(&agent, t_end), TRAJECTORY_WINDOW);
        let ctx = buf.context_vector(&agent, t_end, 8).unwrap();
        let norm: f32 = ctx.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        // Most recent entry (axis 5) carries larger recency weight than oldest surviving (axis 2).
        assert!(ctx[5] > ctx[2]);
        assert_eq!(ctx[0], 0.0);
        assert_eq!(ctx[1], 0.0);
    }

    #[test]
    fn trajectory_skips_near_zero_cancelling_context() {
        let mut buf = TrajectoryBuffer::new();
        let agent = Some(AgentId("FORGE".into()));
        let now = Utc::now();
        let pos = axis(8, 0);
        let mut neg = vec![0.0f32; 8];
        neg[0] = -1.0;

        buf.push(agent.clone(), now, &pos);
        buf.push(agent.clone(), now, &neg);
        // Exact equal-timestamp antipodal vectors cancel below TRAJECTORY_MIN_CTX_NORM (`J-M5`).
        assert!(buf.context_vector(&agent, now, 8).is_none());
    }

    #[test]
    fn peek_context_vector_matches_context_vector_without_mutating_deque() {
        let mut buf = TrajectoryBuffer::new();
        let agent = Some(AgentId("FORGE".into()));
        let t0 = Utc::now();

        // Insert 2 entries at t0, then query at t0 + 1900s after adding a fresh entry manually:
        buf.push(agent.clone(), t0, &axis(8, 0));
        let fresh_ts = t0 + Duration::seconds(1000);
        buf.push(agent.clone(), fresh_ts, &axis(8, 1));

        // At t0 + 1900s, the first entry is 1900s old (> 1800s) and the second is 900s old (<= 1800s).
        let query_now = t0 + Duration::seconds(1900);
        let raw_len_before = buf.by_agent.get(&agent).unwrap().len();
        assert_eq!(raw_len_before, 2);

        let peeked = buf.peek_context_vector(&agent, query_now, 8).unwrap();
        // Deque is strictly un-mutated by `peek_context_vector`.
        assert_eq!(buf.by_agent.get(&agent).unwrap().len(), 2);
        // Expired axis 0 was ignored; only axis 1 contributes.
        assert_eq!(peeked[0], 0.0);
        assert!((peeked[1] - 1.0).abs() < 1e-5);

        let mutated = buf.context_vector(&agent, query_now, 8).unwrap();
        assert_eq!(peeked, mutated);
        assert_eq!(buf.by_agent.get(&agent).unwrap().len(), 1);
    }
}
