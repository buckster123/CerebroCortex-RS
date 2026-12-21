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
    cortex::CerebroCortex,
    models::MemoryNode,
    storage::ListFilter,
    types::{MemoryId, MemoryType, VisibilityScope},
};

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
