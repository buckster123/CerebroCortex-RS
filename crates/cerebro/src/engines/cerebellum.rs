//! `ProceduralEngine` — cerebellum (`PF-01` / `M-01`).
//!
//! Owns procedural memory storage, champion-aware retrieval, and outcome grading
//! (`metadata.outcomes = {successes, failures}`, asymmetric salience/difficulty
//! selection pressure, and `prune_candidate` retirement flagging) so MCP, REST,
//! CLI, and Micro-JEPA share one canonical implementation.

use anyhow::Result;
use chrono::Utc;
use serde_json::{json, Value};

use crate::{
    activation::{retrievability, update_stability_on_lapse, update_stability_on_recall},
    config::{EMBEDDING_DIM, FSRS_MAX_STABILITY, FSRS_MIN_STABILITY, PRUNE_CANDIDATE_SALIENCE},
    cortex::CerebroCortex,
    engines::dream::{is_skill_champion, retrieval_rank},
    jepa::l2_normalize_checked,
    models::{AssociativeLink, MemoryNode},
    storage::ListFilter,
    types::{LinkType, MemoryId, MemoryLayer, MemoryType, VisibilityScope},
};

pub struct ProceduralEngine;

#[derive(Debug, Clone)]
pub struct ProcedureMatchReport {
    pub procedures: Vec<MemoryNode>,
    pub exact_hits: usize,
    pub semantic_hits: usize,
    pub procedures_in_scope: usize,
    pub note: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ProcedureOutcomeReport {
    pub procedure_id: String,
    pub success: bool,
    pub new_salience: f32,
    pub new_difficulty: f32,
    pub prune_candidate: bool,
    pub outcomes: Value,
}

impl Default for ProceduralEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ProceduralEngine {
    pub fn new() -> Self {
        Self
    }

    /// Canonical lookup-side tag normalization (`colony C6`): lowercase with
    /// `-`, `_`, and whitespace folded to `-`.
    pub fn norm_tag(t: &str) -> String {
        t.trim().to_lowercase().replace(['_', ' '], "-")
    }

    /// Append one graded outcome to `node.metadata.outcomes` (`{successes, failures}`).
    pub fn record_outcome_ledger(node: &mut MemoryNode, success: bool) {
        if !node.metadata.is_object() {
            node.metadata = json!({});
        }
        let map = node
            .metadata
            .as_object_mut()
            .expect("metadata is an object");
        let outcomes = map
            .entry("outcomes")
            .or_insert_with(|| json!({ "successes": 0, "failures": 0 }));
        if !outcomes.is_object() {
            *outcomes = json!({ "successes": 0, "failures": 0 });
        }
        let outcomes = outcomes.as_object_mut().expect("outcomes is an object");
        let key = if success { "successes" } else { "failures" };
        let cur = outcomes.get(key).and_then(Value::as_u64).unwrap_or(0);
        outcomes.insert(key.to_string(), json!(cur + 1));
    }

    /// Store a procedural workflow/how-to memory, persisting `derived_from`
    /// provenance in `metadata` and linking real `LinkType::DerivedFrom` edges
    /// for any source IDs that exist in the store (`CB-025`, `M-12`).
    pub async fn store_procedure(
        &self,
        cortex: &CerebroCortex,
        content: impl Into<String>,
        extra_tags: Vec<String>,
        salience: f32,
        derived_from: Vec<String>,
        scope: VisibilityScope,
    ) -> Result<MemoryNode> {
        let mut tags = vec!["procedure".to_string()];
        for t in extra_tags {
            if !tags.contains(&t) {
                tags.push(t);
            }
        }
        let mut node = cortex
            .remember(
                content,
                Some(MemoryType::Procedural),
                Some(tags),
                Some(salience),
                scope,
            )
            .await?;

        if !derived_from.is_empty() {
            if let Value::Object(ref mut map) = node.metadata {
                map.insert("derived_from".to_string(), json!(derived_from));
            } else {
                node.metadata = json!({ "derived_from": derived_from });
            }
            cortex
                .storage
                .read()
                .await
                .sqlite
                .update_memory(&node)
                .await?;
            for src in derived_from {
                let src_id = MemoryId(src);
                if src_id != node.id {
                    let link = AssociativeLink::new(
                        node.id.clone(),
                        src_id.clone(),
                        LinkType::DerivedFrom,
                        0.7,
                    );
                    let _ = cortex.associate(node.id.clone(), src_id, link).await;
                }
            }
        }
        Ok(node)
    }

    /// List procedural memories in `scope` above `min_salience`, excluding `undo_snapshot` artifacts.
    pub async fn list_procedures(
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
                    memory_type: Some(MemoryType::Procedural),
                    limit,
                    ..Default::default()
                },
            )
            .await?;
        Ok(nodes
            .into_iter()
            .filter(|n| n.salience >= min_salience && !n.tags.iter().any(|t| t == "undo_snapshot"))
            .collect())
    }

    /// Two-stage procedure matcher: normalized tag/concept match + read-only
    /// semantic recall widening (`M-11`: reinforces ONLY surviving returned procedures),
    /// ordered by champion-aware `retrieval_rank` blended with context-conditioned
    /// Micro-JEPA `cerebellum_v1` outcome predictions (`RFC-JEPA-03` §3, `J4`).
    pub async fn find_relevant_procedures(
        &self,
        cortex: &CerebroCortex,
        tags: &[String],
        concepts: &[String],
        query: &str,
        max_results: usize,
        scope: VisibilityScope,
    ) -> Result<ProcedureMatchReport> {
        self.find_relevant_procedures_with_context(
            cortex,
            tags,
            concepts,
            query,
            max_results,
            scope,
            None,
        )
        .await
    }

    /// `find_relevant_procedures` with an optional pre-computed context vector `context_vec`
    /// (falls back to `embed_lockfree(query)` and then the agent's working trajectory $\bar{s}_{\text{ctx}}$).
    #[allow(clippy::too_many_arguments)]
    pub async fn find_relevant_procedures_with_context(
        &self,
        cortex: &CerebroCortex,
        tags: &[String],
        concepts: &[String],
        query: &str,
        max_results: usize,
        scope: VisibilityScope,
        context_vec: Option<&[f32]>,
    ) -> Result<ProcedureMatchReport> {
        let query = query.trim();
        if tags.is_empty() && concepts.is_empty() && query.is_empty() {
            return Ok(ProcedureMatchReport {
                procedures: vec![],
                exact_hits: 0,
                semantic_hits: 0,
                procedures_in_scope: 0,
                note: Some(
                    "nothing to match — pass tags/concepts for exact lookup \
                     and/or query for semantic matching"
                        .to_string(),
                ),
            });
        }

        let max_results = max_results.clamp(1, 100);
        let nodes = self.list_procedures(cortex, 0.0, 200, &scope).await?;
        let in_scope = nodes.len();

        let norm_tags: Vec<String> = tags.iter().map(|t| Self::norm_tag(t)).collect();
        let lower_concepts: Vec<String> = concepts.iter().map(|c| c.to_lowercase()).collect();

        let mut matched: Vec<MemoryNode> = nodes
            .into_iter()
            .filter(|n| {
                let tag_hit = norm_tags
                    .iter()
                    .any(|nt| n.tags.iter().any(|cand| Self::norm_tag(cand) == *nt));
                let meta_lc = n.metadata.to_string().to_lowercase();
                let content_lc = n.content.to_lowercase();
                let concept_hit = lower_concepts
                    .iter()
                    .any(|c| meta_lc.contains(c.as_str()) || content_lc.contains(c.as_str()));
                tag_hit || concept_hit
            })
            .collect();
        let exact_hits = matched.len();

        let mut semantic_hits = 0usize;
        let mut semantic_ids: Vec<MemoryId> = Vec::new();
        if matched.len() < max_results {
            let qtext = if query.is_empty() {
                tags.iter()
                    .chain(concepts.iter())
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                query.to_string()
            };
            if let Ok(results) = cortex
                .recall_readonly(&qtext, max_results.saturating_mul(4), scope.clone())
                .await
            {
                for (node, _score, _sim) in results {
                    if node.memory_type != MemoryType::Procedural
                        || node.tags.iter().any(|t| t == "undo_snapshot")
                        || matched.iter().any(|m| m.id == node.id)
                    {
                        continue;
                    }
                    semantic_ids.push(node.id.clone());
                    matched.push(node);
                    semantic_hits += 1;
                }
            }
        }

        // J4 (`RFC-JEPA-03` §3.1) + L4 (`D16`): when `cerebellum_v1` is trained and a
        // query/trajectory context vector exists, blend global Wilson fitness with
        // context-conditioned p_win, transparently peeking the caller's live working
        // trajectory (`peek_context_vector`) when `context_vec` is omitted (`D3`).
        let cereb_state = if cortex.jepa_config.enabled {
            cortex.jepa_snapshot().ready_cerebellum(4)
        } else {
            None
        };
        let has_rpe_alert = |n: &MemoryNode| -> bool {
            cortex.l5_config.enabled
                && n.metadata.get("l5_rpe_alert").and_then(Value::as_bool) == Some(true)
        };

        let mut custom_scores: Option<std::collections::HashMap<MemoryId, f32>> = None;
        if let Some(ref st) = cereb_state {
            let dim = st.predictor.embed_dim;
            let resolved_ctx = if let Some(cv) = context_vec {
                if cv.len() == dim {
                    l2_normalize_checked(cv)
                } else {
                    None
                }
            } else {
                let traj_ctx = if (cortex.l5_config.enabled || cortex.jepa_config.enabled)
                    && scope.agent_id.is_some()
                {
                    cortex
                        .trajectory
                        .lock()
                        .expect("trajectory mutex poisoned")
                        .peek_context_vector(&scope.agent_id, Utc::now(), dim)
                } else {
                    None
                };

                if !query.is_empty() {
                    let from_q = cortex
                        .embed_lockfree(query)
                        .await
                        .and_then(|v| l2_normalize_checked(&v));
                    match (from_q, traj_ctx) {
                        (Some(q), Some(t)) if cortex.l5_config.enabled && q.len() == t.len() => {
                            let blended: Vec<f32> = q
                                .iter()
                                .zip(t.iter())
                                .map(|(qi, ti)| 0.6 * qi + 0.4 * ti)
                                .collect();
                            l2_normalize_checked(&blended).or(Some(q))
                        }
                        (Some(q), _) => Some(q),
                        (None, t) => t,
                    }
                } else if cortex.l5_config.enabled && traj_ctx.is_some() {
                    // Tag/concept lookup with no explicit query string: prefer the agent's
                    // live working trajectory over embedding static tag tokens.
                    traj_ctx
                } else if !tags.is_empty() || !concepts.is_empty() {
                    let tag_text = tags
                        .iter()
                        .chain(concepts.iter())
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(" ");
                    cortex
                        .embed_lockfree(&tag_text)
                        .await
                        .and_then(|v| l2_normalize_checked(&v))
                        .or(traj_ctx)
                } else {
                    traj_ctx
                }
            };

            if let Some(s_ctx) = resolved_ctx {
                let cand_ids: Vec<MemoryId> = matched.iter().map(|n| n.id.clone()).collect();
                let proc_embs = cortex
                    .storage
                    .read()
                    .await
                    .sqlite
                    .get_embeddings_by_ids(&cand_ids, dim)
                    .await?;
                let beta = st.sim_beta();
                let mut map = std::collections::HashMap::with_capacity(matched.len());
                for node in &matched {
                    let rpe_penalty = if has_rpe_alert(node) { 0.12 } else { 0.0 };
                    let rank = if let Some(raw_p) = proc_embs.get(&node.id) {
                        if let Some(s_proc) = l2_normalize_checked(raw_p) {
                            let p_win = st.predictor.predict_win_prob(&s_ctx, &s_proc);
                            let champ = is_skill_champion(node);
                            let base = if champ {
                                (retrieval_rank(node) - 1.0).clamp(0.0, 1.0)
                            } else {
                                retrieval_rank(node).clamp(0.0, 1.0)
                            };
                            let champ_tiebreak = if champ { 0.08 } else { 0.0 };
                            (1.0 - beta) * base + beta * p_win + champ_tiebreak - rpe_penalty
                        } else {
                            retrieval_rank(node) - rpe_penalty
                        }
                    } else {
                        retrieval_rank(node) - rpe_penalty
                    };
                    map.insert(node.id.clone(), rank);
                }
                custom_scores = Some(map);
            }
        }

        matched.sort_by(|a, b| {
            let fallback = |n: &MemoryNode| {
                let penalty = if has_rpe_alert(n) { 1.15 } else { 0.0 };
                retrieval_rank(n) - penalty
            };
            let ra = custom_scores
                .as_ref()
                .and_then(|m| m.get(&a.id).copied())
                .unwrap_or_else(|| fallback(a));
            let rb = custom_scores
                .as_ref()
                .and_then(|m| m.get(&b.id).copied())
                .unwrap_or_else(|| fallback(b));
            rb.partial_cmp(&ra).unwrap_or(std::cmp::Ordering::Equal)
        });
        matched.truncate(max_results);

        // M-11: reinforce ONLY the semantic-widened procedures actually returned to the caller!
        if !semantic_ids.is_empty() {
            let mut to_reinforce: Vec<&mut MemoryNode> = matched
                .iter_mut()
                .filter(|n| semantic_ids.contains(&n.id))
                .collect();
            cortex.reinforce_nodes_mut(&mut to_reinforce).await?;
        }

        let note = if matched.is_empty() && in_scope > 0 {
            Some(format!(
                "no match, but {in_scope} procedural memories exist in scope — an \
                 empty result can mean the matcher missed, not that nothing exists. \
                 Cross-check with recall or list_procedures; if the procedure you \
                 expected is there, re-tag it to match how you look it up."
            ))
        } else {
            None
        };

        Ok(ProcedureMatchReport {
            procedures: matched,
            exact_hits,
            semantic_hits,
            procedures_in_scope: in_scope,
            note,
        })
    }

    /// Record a graded execution outcome (`success: bool`) on a procedural memory (`M-01`, `M-14`, `J-S4`).
    pub async fn record_outcome(
        &self,
        cortex: &CerebroCortex,
        procedure_id: &str,
        success: bool,
        scope: &VisibilityScope,
    ) -> Result<ProcedureOutcomeReport> {
        self.record_outcome_with_context(cortex, procedure_id, success, scope, None)
            .await
    }

    /// Record a graded execution outcome with an optional pre-computed task context embedding
    /// (falls back to the caller's active working trajectory $\bar{s}_{\text{ctx}}$ in `cortex.trajectory`).
    pub async fn record_outcome_with_context(
        &self,
        cortex: &CerebroCortex,
        procedure_id: &str,
        success: bool,
        scope: &VisibilityScope,
        context_vec: Option<&[f32]>,
    ) -> Result<ProcedureOutcomeReport> {
        let mid = MemoryId(procedure_id.to_string());
        let storage = cortex.storage.read().await;
        let mut node = storage
            .sqlite
            .get_memory(&mid, scope)
            .await?
            .ok_or_else(|| anyhow::anyhow!("procedure not found: {procedure_id}"))?;
        if node.memory_type != MemoryType::Procedural {
            anyhow::bail!("memory {procedure_id} is not a procedural memory");
        }

        if success {
            node.salience = (node.salience + 0.1).min(1.0);
            node.strength.difficulty = (node.strength.difficulty - 0.3).max(1.0);
            node.tags.retain(|t| t != "prune_candidate");
        } else {
            node.salience = (node.salience - 0.15).max(0.0);
            node.strength.difficulty = (node.strength.difficulty + 0.5).min(10.0);
            if node.salience <= PRUNE_CANDIDATE_SALIENCE
                && !node.tags.iter().any(|t| t == "prune_candidate")
            {
                node.tags.push("prune_candidate".to_string());
            }
        }

        Self::record_outcome_ledger(&mut node, success);

        // Resolve working-trajectory task context (`L0`/`L3` multi-agent guarded peek).
        let now = Utc::now();
        let ctx_to_store = match context_vec {
            Some(cv) if cv.len() == EMBEDDING_DIM => l2_normalize_checked(cv),
            _ if scope.agent_id.is_some() => cortex
                .trajectory
                .lock()
                .expect("trajectory mutex poisoned")
                .peek_context_vector(&scope.agent_id, now, EMBEDDING_DIM),
            _ => None,
        };

        // L3 (`D16`): Procedural Reward Prediction Error (RPE) against `cerebellum_v1`.
        // - Surprising breakthrough (`rpe >= 0.65`): promote to `LongTerm` + boost FSRS stability.
        // - Surprising failure (`rpe <= -0.65`): FSRS lapse + stamp `metadata.l5_rpe_alert = true`
        //   so incumbent `skill_champion` failures surface immediately.
        if cortex.l5_config.enabled && cortex.jepa_config.enabled {
            if let (Some(cereb_st), Some(ref s_ctx)) =
                (cortex.jepa_snapshot().ready_cerebellum(4), &ctx_to_store)
            {
                if s_ctx.len() == cereb_st.predictor.embed_dim {
                    let proc_embs = storage
                        .sqlite
                        .get_embeddings_by_ids(
                            std::slice::from_ref(&mid),
                            cereb_st.predictor.embed_dim,
                        )
                        .await?;
                    if let Some(s_proc) = proc_embs
                        .get(&mid)
                        .and_then(|raw| l2_normalize_checked(raw))
                    {
                        let p_win = cereb_st.predictor.predict_win_prob(s_ctx, &s_proc);
                        let actual = if success { 1.0f32 } else { 0.0f32 };
                        let rpe = actual - p_win;
                        let rpe_round = (rpe * 1000.0).round() / 1000.0;

                        if !node.metadata.is_object() {
                            node.metadata = json!({});
                        }
                        if let Value::Object(ref mut map) = node.metadata {
                            map.insert("last_rpe".to_string(), json!(rpe_round));
                            if rpe >= 0.65 {
                                map.remove("l5_rpe_alert");
                            } else if rpe <= -0.65 {
                                map.insert("l5_rpe_alert".to_string(), json!(true));
                            }
                        }

                        if rpe >= 0.65 {
                            if matches!(node.layer, MemoryLayer::Sensory | MemoryLayer::Working) {
                                node.layer = MemoryLayer::LongTerm;
                            }
                            let anchor = node.strength.last_review.unwrap_or(node.created_at);
                            let elapsed_days =
                                ((now - anchor).num_seconds().max(0) as f32) / 86_400.0;
                            let r = retrievability(elapsed_days, node.strength.stability);
                            let recalled_s = update_stability_on_recall(
                                node.strength.stability,
                                node.strength.difficulty,
                                r,
                            );
                            node.strength.stability =
                                (recalled_s * 1.5).clamp(FSRS_MIN_STABILITY, FSRS_MAX_STABILITY);
                            node.strength.last_review = Some(now);
                        } else if rpe <= -0.65 {
                            node.strength.stability = update_stability_on_lapse(
                                node.strength.stability,
                                node.strength.difficulty,
                            );
                            node.strength.last_review = Some(now);
                        }
                    }
                }
            }
        }

        storage.sqlite.update_memory(&node).await?;
        let outcomes = node.metadata.get("outcomes").cloned().unwrap_or(json!({}));

        // J4 (`J-S4`): persist supervision sample `(procedure_id, agent_id, context_vec, success)`
        // into `procedure_outcomes` for Dream `skill_competition` `cerebellum_v1` training.
        if let Err(e) = storage
            .sqlite
            .record_procedure_outcome_sample(
                procedure_id,
                scope.agent_id.as_ref().map(|a| a.0.as_str()),
                ctx_to_store.as_deref(),
                success,
            )
            .await
        {
            tracing::warn!("procedure_outcomes sample log failed (non-fatal): {e}");
        }

        Ok(ProcedureOutcomeReport {
            procedure_id: procedure_id.to_string(),
            success,
            new_salience: node.salience,
            new_difficulty: node.strength.difficulty,
            prune_candidate: node.tags.iter().any(|t| t == "prune_candidate"),
            outcomes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_constructs() {
        let _ = ProceduralEngine::new();
    }

    #[test]
    fn norm_tag_folds_case_and_separators() {
        assert_eq!(
            ProceduralEngine::norm_tag("Mesh_Recall"),
            ProceduralEngine::norm_tag("mesh-recall")
        );
        assert_eq!(
            ProceduralEngine::norm_tag(" mesh recall "),
            ProceduralEngine::norm_tag("MESH-RECALL")
        );
        assert_ne!(
            ProceduralEngine::norm_tag("mesh"),
            ProceduralEngine::norm_tag("mesh-recall")
        );
    }
}
