//! `ProceduralEngine` — cerebellum (`PF-01` / `M-01`).
//!
//! Owns procedural memory storage, champion-aware retrieval, and outcome grading
//! (`metadata.outcomes = {successes, failures}`, asymmetric salience/difficulty
//! selection pressure, and `prune_candidate` retirement flagging) so MCP, REST,
//! CLI, and Micro-JEPA share one canonical implementation.

use anyhow::Result;
use serde_json::{json, Value};

use crate::{
    config::PRUNE_CANDIDATE_SALIENCE,
    cortex::CerebroCortex,
    engines::dream::retrieval_rank,
    models::{AssociativeLink, MemoryNode},
    storage::ListFilter,
    types::{LinkType, MemoryId, MemoryType, VisibilityScope},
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
    /// ordered by champion-aware `retrieval_rank`.
    pub async fn find_relevant_procedures(
        &self,
        cortex: &CerebroCortex,
        tags: &[String],
        concepts: &[String],
        query: &str,
        max_results: usize,
        scope: VisibilityScope,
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

        matched.sort_by(|a, b| {
            retrieval_rank(b)
                .partial_cmp(&retrieval_rank(a))
                .unwrap_or(std::cmp::Ordering::Equal)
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

    /// Record a graded execution outcome (`success: bool`) on a procedural memory (`M-01`, `M-14`).
    pub async fn record_outcome(
        &self,
        cortex: &CerebroCortex,
        procedure_id: &str,
        success: bool,
        scope: &VisibilityScope,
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
        storage.sqlite.update_memory(&node).await?;
        let outcomes = node.metadata.get("outcomes").cloned().unwrap_or(json!({}));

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
