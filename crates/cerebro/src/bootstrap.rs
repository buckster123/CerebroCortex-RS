//! Read-only, ownership-prioritized CCBS (`cognitive_bootstrap`) priming assembler (`H-13`, `PF-01`, `L4`).
//!
//! Closes the `HADRON` `2026-12-19` field findings and Layer-5 IT/PT dual-projection routing (`D16`):
//! 1. **Zero boot-time reinforcement (`H-13`):** Uses `CerebroCortex::recall_readonly`
//!    so booting sessions never create a rich-get-richer ACT-R/FSRS feedback loop.
//! 2. **Intention ownership & age decay (`HADRON` #1):** Scoped boots prioritize the
//!    caller's own open intentions (with 30-day hyperbolic age decay); foreign `Shared`
//!    intentions surface only when explicitly tagged `to:{caller}` (capped at 1 item).
//! 3. **Foreign cosine floor (`>= 0.62`, `HADRON` #2) & deduplication:** When embeddings
//!    are active, foreign cross-agent memories below `0.62` raw vector similarity are
//!    dropped across both PT directives and IT context so generic BGE neighbors from
//!    unrelated repos don't bleed into priming; `undo_snapshot` artifacts and
//!    already-listed IDs are never repeated.
//! 4. **Item-by-item token packing & Layer-5 IT/PT Dual-Projection Routing (`H-13`, `L4`):**
//!    Separates **PT Action Directives** (`intentions`, `alerts` for `btsp_plateau` /
//!    `l5_rpe_alert` flashbulb hazards, and context-ranked `procedures`) from **IT World
//!    Context** (`sessions`, `skills`, `memories`), reserving PT budget first so verbose
//!    IT notes cannot starve action directives under tight token budgets.

use std::collections::{HashMap, HashSet};

use anyhow::Result;
use chrono::Utc;
use serde_json::{json, Value};

use crate::{
    config::EMBEDDING_DIM,
    cortex::CerebroCortex,
    engines::dream::is_skill_champion,
    jepa::l2_normalize_checked,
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

fn is_btsp_plateau(n: &MemoryNode) -> bool {
    n.metadata.get("l5_plasticity").and_then(Value::as_str) == Some("btsp_plateau")
}

fn has_l5_rpe_alert(n: &MemoryNode) -> bool {
    n.metadata.get("l5_rpe_alert").and_then(Value::as_bool) == Some(true)
}

fn est_tokens(s: &str) -> usize {
    s.len().div_ceil(4)
}

struct PackedSection {
    section_tag: String,
    block: String,
    tokens: usize,
    ids: Vec<String>,
}

/// Minimum tokens required to emit the section heading plus its first bullet.
fn first_item_tokens(
    heading_prefix: &str,
    include_count_in_heading: bool,
    candidates: &[(MemoryId, String)],
) -> usize {
    let Some((_, first)) = candidates.first() else {
        return 0;
    };
    let heading = if include_count_in_heading {
        format!("{heading_prefix} (1)")
    } else {
        heading_prefix.to_string()
    };
    est_tokens(&format!("{heading}\n{first}"))
}

/// Pack `(MemoryId, formatted_bullet)` candidates under `heading_prefix` one item
/// at a time up to `avail_budget`. Returns `None` if nothing fits.
fn pack_candidates(
    section_key: &str,
    heading_prefix: &str,
    include_count_in_heading: bool,
    candidates: &[(MemoryId, String)],
    avail_budget: usize,
) -> Option<PackedSection> {
    if candidates.is_empty() || avail_budget == 0 {
        return None;
    }

    let mut chosen_bullets: Vec<&str> = Vec::new();
    let mut chosen_ids: Vec<String> = Vec::new();

    for (id, item) in candidates {
        let next_count = chosen_bullets.len() + 1;
        let heading = if include_count_in_heading {
            format!("{heading_prefix} ({next_count})")
        } else {
            heading_prefix.to_string()
        };
        let mut trial = heading;
        for prev in &chosen_bullets {
            trial.push('\n');
            trial.push_str(prev);
        }
        trial.push('\n');
        trial.push_str(item);

        if est_tokens(&trial) <= avail_budget {
            chosen_bullets.push(item.as_str());
            chosen_ids.push(id.0.clone());
        } else {
            break;
        }
    }

    if chosen_bullets.is_empty() {
        return None;
    }

    let heading = if include_count_in_heading {
        format!("{heading_prefix} ({})", chosen_bullets.len())
    } else {
        heading_prefix.to_string()
    };
    let block = format!("{heading}\n{}", chosen_bullets.join("\n"));
    let tokens = est_tokens(&block);
    Some(PackedSection {
        section_tag: format!("{section_key}({})", chosen_bullets.len()),
        block,
        tokens,
        ids: chosen_ids,
    })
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
    let mut emitted_ids: HashSet<MemoryId> = HashSet::new();

    let now = Utc::now();
    let caller_id = scope.agent_id.as_ref();
    let l5_enabled = cortex.l5_config.enabled;

    let traj_ctx = if l5_enabled && caller_id.is_some() {
        cortex
            .trajectory
            .lock()
            .expect("trajectory mutex poisoned")
            .peek_context_vector(&scope.agent_id, now, EMBEDDING_DIM)
    } else {
        None
    };

    // 1. Open intentions — ownership-prioritized + 30-day age decay (`HADRON` #1).
    let mut intent_cands: Vec<(MemoryId, String)> = Vec::new();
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
        for n in nodes {
            if intent_cands.len() >= 8 {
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
            let bullet = format!(
                "- (salience {:.2}) {}",
                n.salience,
                truncate_block(&n.content, 240)
            );
            intent_cands.push((n.id, bullet));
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
                        let bullet = format!(
                            "- (anticipated {:.2}, salience {:.2}) {}",
                            sim,
                            n.salience,
                            truncate_block(&n.content, 240)
                        );
                        intent_cands.push((n.id, bullet));
                    }
                }
            }
        }
    }

    let apical_active = l5_enabled && (traj_ctx.is_some() || !intent_cands.is_empty());

    // 2. Query-dependent candidates via READ-ONLY recall (`H-13`).
    let mut alert_cands: Vec<(MemoryId, String)> = Vec::new();
    let mut session_cands: Vec<(MemoryId, String)> = Vec::new();
    let mut skill_cands: Vec<(MemoryId, String)> = Vec::new();
    let mut proc_cands: Vec<(MemoryId, String)> = Vec::new();
    let mut mem_cands: Vec<(MemoryId, String)> = Vec::new();

    let trimmed_query = query.trim();
    if !trimmed_query.is_empty() {
        let embeddings_active = {
            let storage = cortex.storage.read().await;
            storage.vector.is_vec_available() && storage.vector.is_embedder_loaded()
        };

        let raw_hits = cortex
            .recall_readonly(trimmed_query, 32, scope.clone())
            .await?;

        // Filter out `undo_snapshot`, already-listed intention IDs, and low-cosine
        // foreign neighbors when vector embeddings are active (`HADRON` #2, `MSG-004` #4).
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

        // L4 (`D16`): PT flashbulb / RPE hazard alerts (`btsp_plateau` or `l5_rpe_alert`).
        if l5_enabled {
            let mut alerts: Vec<&MemoryNode> = hits
                .iter()
                .copied()
                .filter(|n| is_btsp_plateau(n) || has_l5_rpe_alert(n))
                .collect();
            if let Some(caller) = caller_id {
                alerts.sort_by_key(|n| n.agent_id.as_ref() != Some(caller));
            }
            for n in alerts.into_iter().take(2) {
                let badge = if has_l5_rpe_alert(n) {
                    "[RPE alert]"
                } else {
                    "[BTSP]"
                };
                alert_cands.push((
                    n.id.clone(),
                    format!("- {badge} {}", truncate_block(&n.content, 220)),
                ));
            }
        }

        let mut sessions: Vec<&MemoryNode> = hits
            .iter()
            .copied()
            .filter(|n| n.tags.iter().any(|t| t == "session_note"))
            .collect();
        if let Some(caller) = caller_id {
            sessions.sort_by_key(|n| n.agent_id.as_ref() != Some(caller));
        }
        session_cands = sessions
            .into_iter()
            .take(3)
            .map(|n| {
                (
                    n.id.clone(),
                    format!("- {}", truncate_block(&n.content, 400)),
                )
            })
            .collect();

        skill_cands = hits
            .iter()
            .copied()
            .filter(|n| is_skill(n))
            .take(3)
            .map(|n| {
                (
                    n.id.clone(),
                    format!("- {}", truncate_block(&n.content, 300)),
                )
            })
            .collect();

        let mut procedures: Vec<&MemoryNode> = hits
            .iter()
            .copied()
            .filter(|n| n.memory_type == MemoryType::Procedural)
            .collect();

        // Rank procedures using `cerebellum_v1` + working trajectory when available (`L4`),
        // prioritizing caller-owned procedures (`MSG-004` #4) and demoting `l5_rpe_alert`.
        let mut proc_scores: HashMap<MemoryId, f32> = HashMap::new();
        if l5_enabled && cortex.jepa_config.enabled && !procedures.is_empty() {
            if let Some(st) = cortex.jepa_snapshot().ready_cerebellum(4) {
                let dim = st.predictor.embed_dim;
                let from_q = cortex
                    .embed_lockfree(trimmed_query)
                    .await
                    .and_then(|v| l2_normalize_checked(&v));
                let s_ctx = match (from_q, traj_ctx.as_ref()) {
                    (Some(q), Some(t)) if q.len() == dim && t.len() == dim => {
                        let blended: Vec<f32> = q
                            .iter()
                            .zip(t.iter())
                            .map(|(qi, ti)| 0.6 * qi + 0.4 * ti)
                            .collect();
                        l2_normalize_checked(&blended).or(Some(q))
                    }
                    (Some(q), _) if q.len() == dim => Some(q),
                    (_, Some(t)) if t.len() == dim => Some(t.clone()),
                    _ => None,
                };
                if let Some(ctx_v) = s_ctx {
                    let cand_ids: Vec<MemoryId> = procedures.iter().map(|n| n.id.clone()).collect();
                    let proc_embs = cortex
                        .storage
                        .read()
                        .await
                        .sqlite
                        .get_embeddings_by_ids(&cand_ids, dim)
                        .await?;
                    for n in &procedures {
                        if let Some(s_proc) = proc_embs
                            .get(&n.id)
                            .and_then(|raw| l2_normalize_checked(raw))
                        {
                            let p_win = st.predictor.predict_win_prob(&ctx_v, &s_proc);
                            let champ = if is_skill_champion(n) { 0.08 } else { 0.0 };
                            let penalty = if has_l5_rpe_alert(n) { 0.12 } else { 0.0 };
                            proc_scores.insert(n.id.clone(), p_win + champ - penalty);
                        }
                    }
                }
            }
        }

        procedures.sort_by(|a, b| {
            if l5_enabled {
                if let Some(caller) = caller_id {
                    let a_foreign = a.agent_id.as_ref() != Some(caller);
                    let b_foreign = b.agent_id.as_ref() != Some(caller);
                    if a_foreign != b_foreign {
                        return a_foreign.cmp(&b_foreign);
                    }
                }
            }
            let fallback = |n: &MemoryNode| -> f32 {
                let champ = if is_skill_champion(n) { 1.0 } else { 0.0 };
                let penalty = if l5_enabled && has_l5_rpe_alert(n) {
                    1.15
                } else {
                    0.0
                };
                champ - penalty
            };
            let sa = proc_scores
                .get(&a.id)
                .copied()
                .unwrap_or_else(|| fallback(a));
            let sb = proc_scores
                .get(&b.id)
                .copied()
                .unwrap_or_else(|| fallback(b));
            sb.total_cmp(&sa)
        });
        proc_cands = procedures
            .into_iter()
            .take(3)
            .map(|n| {
                (
                    n.id.clone(),
                    format!("- {}", truncate_block(&n.content, 300)),
                )
            })
            .collect();

        mem_cands = hits
            .iter()
            .copied()
            .filter(|n| {
                n.memory_type != MemoryType::Procedural
                    && n.memory_type != MemoryType::Prospective
                    && !n.tags.iter().any(|t| t == "session_note")
                    && !is_skill(n)
            })
            .take(5)
            .map(|n| {
                (
                    n.id.clone(),
                    format!("- {}", truncate_block(&n.content, 240)),
                )
            })
            .collect();
    }

    // 3. Token-budget packing:
    //    - When `l5_enabled`: pack PT Action Directives (`intentions`, `alerts`, `procedures`)
    //      FIRST into reserved PT budget so verbose IT World Context (`sessions`, `skills`,
    //      `memories`) cannot starve actionable directives under tight token caps (`L4`).
    //    - When `!l5_enabled`: preserve legacy sequential packing order (`D16` kill-switch).
    let (
        packed_intentions,
        packed_alerts,
        packed_sessions,
        packed_skills,
        packed_procedures,
        packed_memories,
    ) = if l5_enabled {
        let has_query_pt = !alert_cands.is_empty() || !proc_cands.is_empty();
        let has_it = !session_cands.is_empty() || !skill_cands.is_empty() || !mem_cands.is_empty();

        // Reserve at least 30% and up to 80% of budget for PT directives when IT items exist
        // (100% when IT is empty); remaining unused PT tokens flow directly to IT!
        let pt_cap = if has_it {
            budget
                .saturating_sub(budget * 20 / 100)
                .max(budget * 30 / 100)
        } else {
            budget
        };

        let intent_cap = if has_query_pt {
            let min_one = first_item_tokens("## Open intentions", true, &intent_cands).min(pt_cap);
            (pt_cap * 55 / 100).max(min_one)
        } else {
            pt_cap
        };

        let p_intent = pack_candidates(
            "intentions",
            "## Open intentions",
            true,
            &intent_cands,
            intent_cap,
        );
        let mut pt_used = p_intent.as_ref().map_or(0, |s| s.tokens);

        let p_alerts = pack_candidates(
            "alerts",
            "## Critical alerts (BTSP / RPE)",
            false,
            &alert_cands,
            pt_cap.saturating_sub(pt_used),
        );
        pt_used += p_alerts.as_ref().map_or(0, |s| s.tokens);

        // Deduplicate any item already surfaced as a critical alert out of `procedures` and `memories`.
        if let Some(ref al) = p_alerts {
            let alert_set: HashSet<&str> = al.ids.iter().map(String::as_str).collect();
            proc_cands.retain(|(id, _)| !alert_set.contains(id.0.as_str()));
            mem_cands.retain(|(id, _)| !alert_set.contains(id.0.as_str()));
        }

        let p_procs = pack_candidates(
            "procedures",
            "## Relevant procedures",
            false,
            &proc_cands,
            pt_cap.saturating_sub(pt_used),
        );
        pt_used += p_procs.as_ref().map_or(0, |s| s.tokens);

        let mut it_rem = budget.saturating_sub(pt_used);
        let p_sess = pack_candidates(
            "sessions",
            "## Where you left off",
            false,
            &session_cands,
            it_rem,
        );
        it_rem = it_rem.saturating_sub(p_sess.as_ref().map_or(0, |s| s.tokens));

        let p_skills = pack_candidates(
            "skills",
            "## Skills (distilled competence)",
            false,
            &skill_cands,
            it_rem,
        );
        it_rem = it_rem.saturating_sub(p_skills.as_ref().map_or(0, |s| s.tokens));

        let p_mems = pack_candidates(
            "memories",
            "## Relevant memories",
            false,
            &mem_cands,
            it_rem,
        );

        (p_intent, p_alerts, p_sess, p_skills, p_procs, p_mems)
    } else {
        let mut rem = budget;
        let p_intent =
            pack_candidates("intentions", "## Open intentions", true, &intent_cands, rem);
        rem = rem.saturating_sub(p_intent.as_ref().map_or(0, |s| s.tokens));

        let p_sess = pack_candidates(
            "sessions",
            "## Where you left off",
            false,
            &session_cands,
            rem,
        );
        rem = rem.saturating_sub(p_sess.as_ref().map_or(0, |s| s.tokens));

        let p_skills = pack_candidates(
            "skills",
            "## Skills (distilled competence)",
            false,
            &skill_cands,
            rem,
        );
        rem = rem.saturating_sub(p_skills.as_ref().map_or(0, |s| s.tokens));

        let p_procs = pack_candidates(
            "procedures",
            "## Relevant procedures",
            false,
            &proc_cands,
            rem,
        );
        rem = rem.saturating_sub(p_procs.as_ref().map_or(0, |s| s.tokens));

        let p_mems = pack_candidates("memories", "## Relevant memories", false, &mem_cands, rem);

        (p_intent, None, p_sess, p_skills, p_procs, p_mems)
    };

    let mut pt_directives: Vec<String> = Vec::new();
    let mut pt_tokens = 0usize;
    for sec in [&packed_intentions, &packed_alerts, &packed_procedures]
        .into_iter()
        .flatten()
    {
        pt_tokens += sec.tokens;
        pt_directives.extend(sec.ids.iter().cloned());
    }

    let mut it_context: Vec<String> = Vec::new();
    let mut it_tokens = 0usize;
    for sec in [&packed_sessions, &packed_skills, &packed_memories]
        .into_iter()
        .flatten()
    {
        it_tokens += sec.tokens;
        it_context.extend(sec.ids.iter().cloned());
    }

    // Assemble sections in canonical reading order.
    let mut sections_loaded: Vec<String> = Vec::new();
    let mut blocks: Vec<String> = Vec::new();
    for sec in [
        packed_intentions,
        packed_alerts,
        packed_sessions,
        packed_skills,
        packed_procedures,
        packed_memories,
    ]
    .into_iter()
    .flatten()
    {
        sections_loaded.push(sec.section_tag);
        blocks.push(sec.block);
    }
    let spent = pt_tokens + it_tokens;

    let header = format!(
        "# Cognitive Bootstrap — mode: {} | ~{}/{} tokens | sections: {}",
        mode,
        spent,
        budget,
        if sections_loaded.is_empty() {
            "none".into()
        } else {
            sections_loaded.join(", ")
        },
    );
    let assembled_block = if blocks.is_empty() {
        format!(
            "{header}\n\n(No dynamic priming yet — empty brain or no query match. \
             Static soul kernel still applies.)"
        )
    } else {
        format!("{header}\n\n{}", blocks.join("\n\n"))
    };

    Ok(json!({
        "mode": mode,
        "max_tokens": budget,
        "total_tokens": spent,
        "sections_loaded": sections_loaded,
        "query": query,
        "assembled_block": assembled_block,
        "l5_routing": {
            "enabled": l5_enabled,
            "apical_active": apical_active,
            "pt_directives": pt_directives,
            "it_context": it_context,
            "pt_tokens": pt_tokens,
            "it_tokens": it_tokens,
        },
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
