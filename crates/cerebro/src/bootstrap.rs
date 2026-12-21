//! Read-only, ownership-prioritized CCBS (`cognitive_bootstrap`) priming assembler (`H-13`, `PF-01`).
//!
//! Closes the `HADRON` `2026-12-19` field findings:
//! 1. **Zero boot-time reinforcement (`H-13`):** Uses `CerebroCortex::recall_readonly`
//!    so booting sessions never create a rich-get-richer ACT-R/FSRS feedback loop.
//! 2. **Intention ownership & age decay (`HADRON` #1):** Scoped boots prioritize the
//!    caller's own open intentions (with 30-day hyperbolic age decay); foreign `Shared`
//!    intentions surface only when explicitly tagged `to:{caller}` (capped at 1 item).
//! 3. **Foreign cosine floor (`>= 0.62`, `HADRON` #2) & deduplication:** When embeddings
//!    are active, foreign cross-agent memories below `0.62` raw vector similarity are
//!    dropped so generic BGE neighbors from unrelated repos don't bleed into priming;
//!    `undo_snapshot` artifacts and already-listed intention IDs are never repeated.
//! 4. **Item-by-item token packing (`H-13`):** Packs individual bullets up to the
//!    mode's token budget instead of cliff-dropping entire sections.

use std::collections::HashSet;

use anyhow::Result;
use chrono::Utc;
use serde_json::{json, Value};

use crate::{
    cortex::CerebroCortex,
    engines::dream::is_skill_champion,
    models::MemoryNode,
    storage::ListFilter,
    types::{MemoryId, MemoryType, VisibilityScope},
};

/// Minimum raw vector cosine similarity required for a foreign agent's `Shared`
/// memory to enter a scoped `cognitive_bootstrap` block when embeddings are active (`HADRON` #2).
pub const FOREIGN_BOOTSTRAP_COSINE_FLOOR: f32 = 0.62;

fn truncate_block(s: &str, max_chars: usize) -> String {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => format!("{}…", &s[..idx]),
        None => s.to_string(),
    }
}

fn is_skill(n: &MemoryNode) -> bool {
    n.memory_type == MemoryType::Schematic && n.tags.iter().any(|t| t == "skill")
}

fn is_undo_snapshot(n: &MemoryNode) -> bool {
    n.tags.iter().any(|t| t == "undo_snapshot")
}

fn est_tokens(s: &str) -> usize {
    s.len().div_ceil(4)
}

struct SectionPacker {
    budget: usize,
    spent: usize,
    sections: Vec<String>,
    blocks: Vec<String>,
}

impl SectionPacker {
    fn new(budget: usize) -> Self {
        Self {
            budget,
            spent: 0,
            sections: Vec::new(),
            blocks: Vec::new(),
        }
    }

    /// Pack formatted bullet items under `heading` one item at a time up to `budget - spent`.
    /// Appends the section to `blocks` + `sections` only when at least 1 item fits.
    fn pack(
        &mut self,
        section_key: &str,
        heading_prefix: &str,
        include_count_in_heading: bool,
        candidates: &[String],
    ) {
        if candidates.is_empty() || self.spent >= self.budget {
            return;
        }

        let mut chosen: Vec<&str> = Vec::new();
        for item in candidates {
            let next_count = chosen.len() + 1;
            let heading = if include_count_in_heading {
                format!("{heading_prefix} ({next_count})")
            } else {
                heading_prefix.to_string()
            };
            let mut trial = heading;
            for prev in &chosen {
                trial.push('\n');
                trial.push_str(prev);
            }
            trial.push('\n');
            trial.push_str(item);

            if self.spent + est_tokens(&trial) <= self.budget {
                chosen.push(item.as_str());
            } else {
                break;
            }
        }

        if !chosen.is_empty() {
            let heading = if include_count_in_heading {
                format!("{heading_prefix} ({})", chosen.len())
            } else {
                heading_prefix.to_string()
            };
            let block = format!("{heading}\n{}", chosen.join("\n"));
            self.spent += est_tokens(&block);
            self.sections
                .push(format!("{section_key}({})", chosen.len()));
            self.blocks.push(block);
        }
    }
}

pub async fn assemble_bootstrap(
    cortex: &CerebroCortex,
    query: &str,
    mode: &str,
    max_tokens: usize,
    scope: VisibilityScope,
) -> Result<Value> {
    let mode_cap = match mode {
        "minimal" => 1000,
        "full" => 4500,
        _ => 2000,
    };
    let budget = max_tokens.min(mode_cap);
    let mut packer = SectionPacker::new(budget);
    let mut emitted_ids: HashSet<MemoryId> = HashSet::new();

    let now = Utc::now();
    let caller_id = scope.agent_id.as_ref();

    // 1. Open intentions — ownership-prioritized + 30-day age decay (`HADRON` #1).
    {
        let mut nodes = {
            let storage = cortex.storage.read().await;
            storage
                .sqlite
                .list_memories_scoped(
                    &scope,
                    &ListFilter {
                        memory_type: Some(MemoryType::Prospective),
                        limit: 80,
                        ..Default::default()
                    },
                )
                .await?
        };

        let to_caller_tag = caller_id.map(|c| format!("to:{}", c.0));
        nodes.retain(|n| {
            if n.salience < 0.5
                || is_undo_snapshot(n)
                || n.tags.iter().any(|t| t == "status:resolved")
            {
                return false;
            }
            match caller_id {
                None => true,
                Some(caller) => {
                    n.agent_id.as_ref() == Some(caller)
                        || to_caller_tag
                            .as_ref()
                            .is_some_and(|tag| n.tags.iter().any(|t| t == tag))
                }
            }
        });

        let intention_priority = |n: &MemoryNode| -> f32 {
            let age_days = ((now - n.created_at).num_seconds().max(0) as f32) / 86_400.0;
            let decay = 1.0 / (1.0 + age_days / 30.0);
            let owner_boost = match caller_id {
                Some(caller) if n.agent_id.as_ref() == Some(caller) => 1.0,
                Some(_) => 0.65,
                None => 1.0,
            };
            n.salience * decay * owner_boost
        };

        nodes.sort_by(|a, b| {
            intention_priority(b)
                .total_cmp(&intention_priority(a))
                .then_with(|| b.created_at.cmp(&a.created_at))
        });

        let mut foreign_used = 0usize;
        let mut items: Vec<String> = Vec::new();
        for n in nodes {
            if items.len() >= 8 {
                break;
            }
            if let Some(caller) = caller_id {
                if n.agent_id.as_ref() != Some(caller) {
                    if foreign_used >= 1 {
                        continue;
                    }
                    foreign_used += 1;
                }
            }
            emitted_ids.insert(n.id.clone());
            items.push(format!(
                "- (salience {:.2}) {}",
                n.salience,
                truncate_block(&n.content, 240)
            ));
        }

        // J3 (`RFC-JEPA-03` §2): append up to 2 anticipatory intentions matched via
        // 1-step JEPA trajectory lookahead if not already listed above.
        if cortex.jepa_config.enabled {
            if let Ok(anticipated) = cortex
                .prefrontal
                .find_anticipatory_intentions(
                    cortex,
                    None,
                    crate::engines::prefrontal::DEFAULT_ANTICIPATORY_THRESHOLD,
                    2,
                    &scope,
                )
                .await
            {
                for (n, sim) in anticipated {
                    if emitted_ids.insert(n.id.clone()) {
                        items.push(format!(
                            "- (anticipated {:.2}, salience {:.2}) {}",
                            sim,
                            n.salience,
                            truncate_block(&n.content, 240)
                        ));
                    }
                }
            }
        }

        packer.pack("intentions", "## Open intentions", true, &items);
    }

    // 2. Query-dependent sections via READ-ONLY recall (`H-13`).
    let trimmed_query = query.trim();
    if !trimmed_query.is_empty() {
        let embeddings_active = {
            let storage = cortex.storage.read().await;
            storage.vector.is_vec_available() && storage.vector.is_embedder_loaded()
        };

        let raw_hits = cortex
            .recall_readonly(trimmed_query, 32, scope.clone())
            .await?;

        // Filter out `undo_snapshot`, already-packed intention IDs, and low-cosine
        // foreign neighbors when vector embeddings are active (`HADRON` #2).
        let hits: Vec<&MemoryNode> = raw_hits
            .iter()
            .filter(|(n, _score, raw_sim)| {
                if is_undo_snapshot(n) || emitted_ids.contains(&n.id) {
                    return false;
                }
                if embeddings_active {
                    if let Some(caller) = caller_id {
                        if n.agent_id.as_ref() != Some(caller)
                            && *raw_sim < FOREIGN_BOOTSTRAP_COSINE_FLOOR
                        {
                            return false;
                        }
                    }
                }
                true
            })
            .map(|(n, _, _)| n)
            .collect();

        let mut sessions: Vec<&MemoryNode> = hits
            .iter()
            .copied()
            .filter(|n| n.tags.iter().any(|t| t == "session_note"))
            .collect();
        if let Some(caller) = caller_id {
            sessions.sort_by_key(|n| n.agent_id.as_ref() != Some(caller));
        }

        let skills: Vec<&MemoryNode> = hits.iter().copied().filter(|n| is_skill(n)).collect();

        let mut procedures: Vec<&MemoryNode> = hits
            .iter()
            .copied()
            .filter(|n| n.memory_type == MemoryType::Procedural)
            .collect();
        procedures.sort_by_key(|n| !is_skill_champion(n));

        let others: Vec<&MemoryNode> = hits
            .iter()
            .copied()
            .filter(|n| {
                n.memory_type != MemoryType::Procedural
                    && n.memory_type != MemoryType::Prospective
                    && !n.tags.iter().any(|t| t == "session_note")
                    && !is_skill(n)
            })
            .collect();

        let session_items: Vec<String> = sessions
            .into_iter()
            .take(3)
            .map(|n| format!("- {}", truncate_block(&n.content, 400)))
            .collect();
        packer.pack("sessions", "## Where you left off", false, &session_items);

        let skill_items: Vec<String> = skills
            .into_iter()
            .take(3)
            .map(|n| format!("- {}", truncate_block(&n.content, 300)))
            .collect();
        packer.pack(
            "skills",
            "## Skills (distilled competence)",
            false,
            &skill_items,
        );

        let proc_items: Vec<String> = procedures
            .into_iter()
            .take(3)
            .map(|n| format!("- {}", truncate_block(&n.content, 300)))
            .collect();
        packer.pack("procedures", "## Relevant procedures", false, &proc_items);

        let mem_items: Vec<String> = others
            .into_iter()
            .take(5)
            .map(|n| format!("- {}", truncate_block(&n.content, 240)))
            .collect();
        packer.pack("memories", "## Relevant memories", false, &mem_items);
    }

    let header = format!(
        "# Cognitive Bootstrap — mode: {} | ~{}/{} tokens | sections: {}",
        mode,
        packer.spent,
        budget,
        if packer.sections.is_empty() {
            "none".into()
        } else {
            packer.sections.join(", ")
        },
    );
    let assembled_block = if packer.blocks.is_empty() {
        format!(
            "{header}\n\n(No dynamic priming yet — empty brain or no query match. \
             Static soul kernel still applies.)"
        )
    } else {
        format!("{header}\n\n{}", packer.blocks.join("\n\n"))
    };

    Ok(json!({
        "mode": mode,
        "max_tokens": budget,
        "total_tokens": packer.spent,
        "sections_loaded": packer.sections,
        "query": query,
        "assembled_block": assembled_block,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::Config, types::AgentId};
    use tempfile::TempDir;

    #[tokio::test]
    async fn bootstrap_is_readonly_blocks_foreign_intentions_and_packs_item_by_item() {
        let dir = TempDir::new().unwrap();
        let cortex = CerebroCortex::new(Config {
            db_path: dir.path().join("boot.db"),
            anthropic_key: None,
            embed_model: "".into(),
        })
        .await
        .unwrap();

        let forge = VisibilityScope::for_agent(AgentId("FORGE".into()));
        let hadron = VisibilityScope::for_agent(AgentId("HADRON".into()));

        // Foreign open intention fromFORGE must NOT bleed into HADRON's bootstrap (`HADRON` #1).
        cortex
            .prefrontal
            .store_intention(
                &cortex,
                "FORGE internal TODO: tune Lucida star shader uniforms",
                vec!["lucida".into()],
                0.85,
                forge.clone(),
            )
            .await
            .unwrap();
        let own_intent = cortex
            .prefrontal
            .store_intention(
                &cortex,
                "HADRON TODO: verify S3 AST betrayal detector on syn macros",
                vec!["hadron".into()],
                0.8,
                hadron.clone(),
            )
            .await
            .unwrap();

        let sem = cortex
            .remember(
                "syn AST macro expansion audit invariant for hadron collider",
                None,
                Some(vec!["hadron".into()]),
                Some(0.75),
                hadron.clone(),
            )
            .await
            .unwrap();
        assert_eq!(sem.access_count, 0);

        let report = assemble_bootstrap(&cortex, "syn AST macro", "standard", 2000, hadron.clone())
            .await
            .unwrap();
        let block = report["assembled_block"].as_str().unwrap();

        assert!(
            block.contains(&own_intent.content[..25]),
            "own intention must appear: {block}"
        );
        assert!(
            !block.contains("Lucida star shader"),
            "foreign intention must not bleed into scoped bootstrap: {block}"
        );
        assert!(block.contains("syn AST macro expansion"));

        // Read-only invariant (`H-13`): `access_count` must remain 0 after boot priming!
        let reloaded = cortex
            .storage
            .read()
            .await
            .sqlite
            .get_memory(&sem.id, &hadron)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            reloaded.access_count, 0,
            "cognitive_bootstrap must not reinforce recalled memories"
        );
    }
}
