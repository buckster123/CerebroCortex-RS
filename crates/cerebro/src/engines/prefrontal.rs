//! `ExecutiveEngine` — prefrontal cortex (`PF-01`, `M-09`, `L-04`).
//!
//! Ranks recall candidates using blended vector/ACT-R/FSRS/salience scoring and
//! manages prospective memories (intentions: store, list unresolved, resolve with
//! write-ownership enforcement).

use std::collections::HashMap;

use anyhow::Result;
use chrono::Utc;

use crate::{
    activation::{actr_activation, recall_score, retrievability},
    config::EMBEDDING_DIM,
    cortex::CerebroCortex,
    jepa::{l2_normalize_checked, TransitionCondition},
    models::MemoryNode,
    storage::{vector::cosine, ListFilter},
    types::{MemoryId, MemoryType, VisibilityScope},
};

pub const DEFAULT_ANTICIPATORY_THRESHOLD: f32 = 0.80;

pub struct ExecutiveEngine;

impl Default for ExecutiveEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ExecutiveEngine {
    pub fn new() -> Self {
        Self
    }

    /// Rank a set of memory nodes by combined recall score (highest → lowest).
    pub fn rank_results(
        &self,
        nodes: &[MemoryNode],
        vector_sims: Option<&HashMap<MemoryId, f32>>,
        assoc_scores: Option<&HashMap<MemoryId, f32>>,
    ) -> Vec<(MemoryId, f32)> {
        let now = Utc::now();
        let mut scored: Vec<(MemoryId, f32)> = nodes
            .iter()
            .map(|node| {
                let vector_sim = vector_sims
                    .and_then(|m| m.get(&node.id))
                    .copied()
                    .unwrap_or(0.0);
                let assoc = assoc_scores
                    .and_then(|m| m.get(&node.id))
                    .copied()
                    .unwrap_or(0.0);

                let base_level = actr_activation(&node.access_times, now);

                // M-09 / R-21: fall back to `created_at` before the first review so
                // never-recalled memories decay along their initial stability curve.
                let anchor = node.strength.last_review.unwrap_or(node.created_at);
                let elapsed_days = (now - anchor).num_seconds().max(0) as f32 / 86_400.0;
                let fsrs = retrievability(elapsed_days, node.strength.stability);

                let score = recall_score(vector_sim, base_level, assoc, fsrs, node.salience);
                (node.id.clone(), score)
            })
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
    }

    /// Store a prospective intention (`MemoryType::Prospective`) tagged `"intention"`.
    pub async fn store_intention(
        &self,
        cortex: &CerebroCortex,
        content: impl Into<String>,
        extra_tags: Vec<String>,
        salience: f32,
        scope: VisibilityScope,
    ) -> Result<MemoryNode> {
        let mut tags = vec!["intention".to_string()];
        for t in extra_tags {
            if !tags.contains(&t) {
                tags.push(t);
            }
        }
        cortex
            .remember(
                content,
                Some(MemoryType::Prospective),
                Some(tags),
                Some(salience),
                scope,
            )
            .await
    }

    /// List active (unresolved) intentions in `scope` with `salience >= min_salience` (`L-04`).
    pub async fn list_intentions(
        &self,
        cortex: &CerebroCortex,
        min_salience: f32,
        limit: usize,
        scope: &VisibilityScope,
    ) -> Result<Vec<MemoryNode>> {
        let nodes = cortex
            .storage
            .read()
            .await
            .sqlite
            .list_memories_scoped(
                scope,
                &ListFilter {
                    memory_type: Some(MemoryType::Prospective),
                    limit: limit.saturating_mul(2).max(50),
                    ..Default::default()
                },
            )
            .await?;
        Ok(nodes
            .into_iter()
            .filter(|n| {
                n.salience >= min_salience && !n.tags.iter().any(|t| t == "status:resolved")
            })
            .take(limit)
            .collect())
    }

    /// Mark an owned prospective intention as resolved (`status:resolved`, `salience = 0.1`).
    pub async fn resolve_intention(
        &self,
        cortex: &CerebroCortex,
        memory_id: &str,
        scope: &VisibilityScope,
    ) -> Result<MemoryNode> {
        let mid = MemoryId(memory_id.to_string());
        let storage = cortex.storage.read().await;
        let mut node = storage
            .sqlite
            .get_memory(&mid, scope)
            .await?
            .ok_or_else(|| anyhow::anyhow!("intention not found: {memory_id}"))?;
        if node.memory_type != MemoryType::Prospective {
            anyhow::bail!("memory {memory_id} is not a prospective intention");
        }
        if !scope.can_write(node.agent_id.as_ref()) {
            anyhow::bail!(
                "resolve_intention refused: intention {memory_id} is not owned by caller"
            );
        }
        node.salience = 0.1;
        node.tags.retain(|t| !t.starts_with("status:"));
        node.tags.push("status:resolved".to_string());
        storage.sqlite.update_memory(&node).await?;
        Ok(node)
    }

    /// 1-step anticipatory prospective lookahead (`RFC-JEPA-03` §2):
    /// evaluates active unresolved `MemoryType::Prospective` intentions in `scope` against
    /// both current context (`current_vec` / working trajectory $\bar{s}_{\text{ctx}}$) and
    /// 1-step `TemporalNext` Micro-JEPA predictions $\{\hat{s}_{t+1}^{(k)}\}$, surfacing
    /// preconditions whose cosine match meets `threshold` (`>= 0.80` default).
    pub async fn find_anticipatory_intentions(
        &self,
        cortex: &CerebroCortex,
        current_vec: Option<&[f32]>,
        threshold: f32,
        limit: usize,
        scope: &VisibilityScope,
    ) -> Result<Vec<(MemoryNode, f32)>> {
        if limit == 0 || !cortex.jepa_config.enabled {
            return Ok(Vec::new());
        }

        let now = Utc::now();
        let traj_ctx = cortex
            .trajectory
            .lock()
            .expect("trajectory mutex poisoned")
            .peek_context_vector(&scope.agent_id, now, EMBEDDING_DIM);

        let cur_norm = current_vec.and_then(|v| {
            if v.len() == EMBEDDING_DIM {
                l2_normalize_checked(v)
            } else {
                None
            }
        });

        let jepa_state = cortex
            .jepa_snapshot()
            .ready_associative(cortex.jepa_config.min_steps);

        let mut probes: Vec<Vec<f32>> = Vec::new();
        if let Some(ref c) = cur_norm {
            probes.push(c.clone());
            if let Some(ref st) = jepa_state {
                probes.extend(st.predictor.predict(c, TransitionCondition::TemporalNext));
            }
        }
        if let Some(ref ctx) = traj_ctx {
            probes.push(ctx.clone());
            if let Some(ref st) = jepa_state {
                probes.extend(st.predictor.predict(ctx, TransitionCondition::TemporalNext));
            }
        }
        if probes.is_empty() {
            return Ok(Vec::new());
        }

        let candidates = self.list_intentions(cortex, 0.0, 100, scope).await?;
        let active: Vec<MemoryNode> = candidates
            .into_iter()
            .filter(|n| !n.tags.iter().any(|t| t == "undo_snapshot"))
            .collect();
        if active.is_empty() {
            return Ok(Vec::new());
        }

        let ids: Vec<MemoryId> = active.iter().map(|n| n.id.clone()).collect();
        let embs = cortex
            .storage
            .read()
            .await
            .sqlite
            .get_embeddings_by_ids(&ids, EMBEDDING_DIM)
            .await?;

        let mut matched: Vec<(MemoryNode, f32)> = Vec::new();
        for node in active {
            let Some(raw_emb) = embs.get(&node.id) else {
                continue;
            };
            let Some(s_intent) = l2_normalize_checked(raw_emb) else {
                continue;
            };
            let best_sim = probes
                .iter()
                .map(|p| cosine(p, &s_intent))
                .fold(f32::NEG_INFINITY, f32::max);
            if best_sim.is_finite() && best_sim >= threshold {
                matched.push((node, best_sim));
            }
        }

        matched.sort_by(|a, b| b.1.total_cmp(&a.1));
        matched.truncate(limit);
        Ok(matched)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> ExecutiveEngine {
        ExecutiveEngine::new()
    }

    #[test]
    fn rank_results_empty() {
        let ranked = engine().rank_results(&[], None, None);
        assert!(ranked.is_empty());
    }

    #[test]
    fn rank_results_higher_salience_wins_when_equal_activation() {
        let mut high = MemoryNode::new("important critical finding", MemoryType::Semantic);
        let mut low = MemoryNode::new("background trivia note", MemoryType::Semantic);
        high.salience = 0.9;
        low.salience = 0.2;

        let ranked = engine().rank_results(&[low, high.clone()], None, None);
        assert_eq!(ranked[0].0, high.id);
    }

    #[test]
    fn rank_results_all_scores_in_range() {
        let nodes: Vec<MemoryNode> = (0..5)
            .map(|i| {
                let mut n = MemoryNode::new(format!("memory {i}"), MemoryType::Semantic);
                n.salience = i as f32 * 0.2;
                n
            })
            .collect();
        for (_, score) in engine().rank_results(&nodes, None, None) {
            assert!((0.0..=1.0).contains(&score), "score out of range: {score}");
        }
    }

    #[test]
    fn rank_results_vector_sim_boosts_rank() {
        let a = MemoryNode::new("semantic memory", MemoryType::Semantic);
        let b = MemoryNode::new("unrelated content", MemoryType::Semantic);
        let a_id = a.id.clone();
        let b_id = b.id.clone();

        let mut sims = HashMap::new();
        sims.insert(a_id.clone(), 0.95_f32);
        sims.insert(b_id, 0.05_f32);

        let ranked = engine().rank_results(&[a, b], Some(&sims), None);
        assert_eq!(ranked[0].0, a_id);
    }

    #[test]
    fn rank_results_decays_never_reviewed_old_memories() {
        let fresh = MemoryNode::new("fresh memory", MemoryType::Semantic);
        let mut stale = MemoryNode::new("stale unreviewed memory", MemoryType::Semantic);
        stale.created_at = Utc::now() - chrono::Duration::days(60);
        stale.access_times = fresh.access_times.clone();

        let ranked = engine().rank_results(&[stale, fresh.clone()], None, None);
        assert_eq!(ranked[0].0, fresh.id);
    }
}
