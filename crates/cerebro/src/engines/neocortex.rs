//! `SchemaEngine` — neocortex (`PF-01` / `M-01`).
//!
//! Manages schematic memories (abstract principles and distilled skills), recording
//! `metadata.derived_from` provenance and `LinkType::DerivedFrom` graph edges.

use anyhow::Result;
use serde_json::{json, Value};

use crate::{
    cortex::CerebroCortex,
    engines::ProceduralEngine,
    models::{AssociativeLink, MemoryNode},
    storage::ListFilter,
    types::{LinkType, MemoryId, MemoryType, VisibilityScope},
};

pub struct SchemaEngine;

impl Default for SchemaEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl SchemaEngine {
    pub fn new() -> Self {
        Self
    }

    /// Extract integer from a `"prefix:N"` tag. Returns `default` if not found.
    pub fn get_tag_int(tags: &[String], prefix: &str, default: i64) -> i64 {
        let key = format!("{prefix}:");
        for tag in tags {
            if let Some(rest) = tag.strip_prefix(&key) {
                if let Ok(n) = rest.parse::<i64>() {
                    return n;
                }
            }
        }
        default
    }

    /// Set a `"prefix:N"` tag, replacing any existing one with the same prefix.
    pub fn set_tag_int(tags: &[String], prefix: &str, value: i64) -> Vec<String> {
        let key = format!("{prefix}:");
        let mut new_tags: Vec<String> = tags
            .iter()
            .filter(|t| !t.starts_with(&key))
            .cloned()
            .collect();
        new_tags.push(format!("{prefix}:{value}"));
        new_tags
    }

    /// Create a schematic memory, recording `metadata.derived_from` and creating
    /// `LinkType::DerivedFrom` edges to any existing `source_ids`.
    pub async fn create_schema(
        &self,
        cortex: &CerebroCortex,
        content: impl Into<String>,
        source_ids: Vec<String>,
        extra_tags: Vec<String>,
        salience: f32,
        scope: VisibilityScope,
    ) -> Result<MemoryNode> {
        let mut tags = vec![
            "schema".to_string(),
            format!("support_count:{}", source_ids.len()),
        ];
        for t in extra_tags {
            if !tags.contains(&t) {
                tags.push(t);
            }
        }
        let mut node = cortex
            .remember(
                content,
                Some(MemoryType::Schematic),
                Some(tags),
                Some(salience),
                scope,
            )
            .await?;

        if !source_ids.is_empty() {
            if let Value::Object(ref mut map) = node.metadata {
                map.insert("derived_from".to_string(), json!(source_ids));
            } else {
                node.metadata = json!({ "derived_from": source_ids });
            }
            cortex
                .storage
                .read()
                .await
                .sqlite
                .update_memory(&node)
                .await?;
            for src in source_ids {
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

    pub async fn list_schemas(
        &self,
        cortex: &CerebroCortex,
        limit: usize,
        scope: &VisibilityScope,
    ) -> Result<Vec<MemoryNode>> {
        cortex
            .storage
            .read()
            .await
            .sqlite
            .list_memories_scoped(
                scope,
                &ListFilter {
                    memory_type: Some(MemoryType::Schematic),
                    limit,
                    ..Default::default()
                },
            )
            .await
    }

    pub async fn find_matching_schemas(
        &self,
        cortex: &CerebroCortex,
        tags: &[String],
        concepts: &[String],
        max_results: usize,
        scope: &VisibilityScope,
    ) -> Result<Vec<MemoryNode>> {
        if tags.is_empty() && concepts.is_empty() {
            return Ok(vec![]);
        }
        let nodes = self.list_schemas(cortex, 200, scope).await?;
        let norm_tags: Vec<String> = tags.iter().map(|t| ProceduralEngine::norm_tag(t)).collect();
        let lower_concepts: Vec<String> = concepts.iter().map(|c| c.to_lowercase()).collect();

        Ok(nodes
            .into_iter()
            .filter(|n| {
                let tag_hit = norm_tags.iter().any(|nt| {
                    n.tags
                        .iter()
                        .any(|cand| ProceduralEngine::norm_tag(cand) == *nt)
                });
                let meta_lc = n.metadata.to_string().to_lowercase();
                let content_lc = n.content.to_lowercase();
                let concept_hit = lower_concepts
                    .iter()
                    .any(|c| meta_lc.contains(c.as_str()) || content_lc.contains(c.as_str()));
                tag_hit || concept_hit
            })
            .take(max_results)
            .collect())
    }

    pub async fn get_schema_sources(
        &self,
        cortex: &CerebroCortex,
        schema_id: &str,
        scope: &VisibilityScope,
    ) -> Result<Vec<String>> {
        let mid = MemoryId(schema_id.to_string());
        let node = cortex
            .storage
            .read()
            .await
            .sqlite
            .get_memory(&mid, scope)
            .await?
            .ok_or_else(|| anyhow::anyhow!("schema not found: {schema_id}"))?;
        Ok(node.metadata["derived_from"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_tag_int_present() {
        let tags = vec!["support_count:3".to_string(), "other:tag".to_string()];
        assert_eq!(SchemaEngine::get_tag_int(&tags, "support_count", 0), 3);
    }

    #[test]
    fn get_tag_int_missing_returns_default() {
        let tags = vec!["other:tag".to_string()];
        assert_eq!(SchemaEngine::get_tag_int(&tags, "support_count", 7), 7);
    }

    #[test]
    fn get_tag_int_empty_tags() {
        assert_eq!(SchemaEngine::get_tag_int(&[], "support_count", 0), 0);
    }

    #[test]
    fn set_tag_int_adds_new() {
        let tags: Vec<String> = vec!["existing:tag".to_string()];
        let result = SchemaEngine::set_tag_int(&tags, "support_count", 5);
        assert!(result.contains(&"support_count:5".to_string()));
        assert!(result.contains(&"existing:tag".to_string()));
    }

    #[test]
    fn set_tag_int_replaces_existing() {
        let tags = vec!["support_count:2".to_string(), "other:x".to_string()];
        let result = SchemaEngine::set_tag_int(&tags, "support_count", 9);
        assert!(result.contains(&"support_count:9".to_string()));
        assert!(!result.contains(&"support_count:2".to_string()));
        assert_eq!(
            result
                .iter()
                .filter(|t| t.starts_with("support_count:"))
                .count(),
            1
        );
    }
}
