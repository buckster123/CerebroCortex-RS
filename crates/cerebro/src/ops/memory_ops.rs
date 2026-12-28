use std::{collections::HashSet, sync::Arc};

use serde_json::{json, Value};
use uuid::Uuid;

use crate::{
    models::{AssociativeLink, MemoryNode},
    storage::{vector::cosine, ListFilter},
    types::{AgentId, MemoryId, MemoryType, Visibility, VisibilityScope},
    CerebroCortex,
};

use super::{
    agent_scope, coerce_str_list, normalize_priority, parse_link_type, parse_memory_type_opt,
    parse_salience_opt, parse_visibility, round3, wire_node, wire_nodes, wire_summaries, ExecMode,
};

/// Compose a rich episodic session note from `content` / `session_summary` plus
/// optional `key_discoveries`, `unfinished_business`, and `if_disoriented` fields (`R-16` / `M-14`).
fn format_session_note_body(args: &Value) -> anyhow::Result<String> {
    let base = args["content"]
        .as_str()
        .or_else(|| args["session_summary"].as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("content (or session_summary) is required"))?;

    let mut out = base.to_string();
    for (field, heading) in [
        ("key_discoveries", "Key Discoveries"),
        ("unfinished_business", "Unfinished Business"),
        ("if_disoriented", "If Disoriented"),
    ] {
        let items = coerce_str_list(&args[field]);
        let non_empty: Vec<&str> = items
            .iter()
            .map(String::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if !non_empty.is_empty() {
            out.push_str(&format!("\n\n### {heading}\n"));
            for item in non_empty {
                out.push_str("- ");
                out.push_str(item);
                out.push('\n');
            }
            if out.ends_with('\n') {
                out.pop();
            }
        }
    }
    Ok(out)
}

pub(super) async fn try_route(
    name: &str,
    args: &Value,
    brain: &Arc<CerebroCortex>,
    mode: ExecMode,
) -> Option<anyhow::Result<Value>> {
    let res = match name {
        "remember" | "memory_store" => async {
            let content = args["content"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("content is required"))?
                .to_string();
            let memory_type = parse_memory_type_opt(args)?;
            let tag_vec = coerce_str_list(&args["tags"]);
            let tags = if tag_vec.is_empty() {
                None
            } else {
                Some(tag_vec)
            };
            let salience = parse_salience_opt(args)?;
            let scope = agent_scope(args);
            let visibility = parse_visibility(args)?;
            let node = brain
                .remember_with_visibility(content, memory_type, tags, salience, scope, visibility)
                .await?;
            Ok(wire_node(&node))
        }
        .await,

        "recall" | "memory_search" => async {
            let query = args["query"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("query is required"))?;
            let k = (args["top_k"].as_u64().unwrap_or(10) as usize).clamp(1, 200);
            let scope = if name == "recall" && args["visibility"].as_str() == Some("shared") {
                VisibilityScope::shared_only()
            } else {
                agent_scope(args)
            };
            if mode == ExecMode::RelayReadOnly {
                let results = brain.recall_readonly(query, k, scope).await?;
                let out: Vec<Value> = results
                    .into_iter()
                    .map(|(node, score, _)| {
                        json!({ "memory": wire_node(&node), "score": round3(score) })
                    })
                    .collect();
                Ok(json!(out))
            } else {
                let results = brain.recall(query, k, scope).await?;
                let out: Vec<Value> = results
                    .into_iter()
                    .map(|(node, score)| {
                        json!({ "memory": wire_node(&node), "score": round3(score) })
                    })
                    .collect();
                Ok(json!(out))
            }
        }
        .await,

        "associate" => async {
            let src = args["source_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("source_id is required"))?
                .to_string();
            let tgt = args["target_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("target_id is required"))?
                .to_string();
            let link_type = parse_link_type(args)?;
            let weight = (args["weight"].as_f64().unwrap_or(0.5) as f32).clamp(0.0, 1.0);

            // M-14: verify both endpoints are visible to the caller's scope before linking.
            let scope = agent_scope(args);
            if scope.agent_id.is_some() {
                let storage = brain.storage.read().await;
                if storage
                    .sqlite
                    .get_memory(&MemoryId(src.clone()), &scope)
                    .await?
                    .is_none()
                {
                    anyhow::bail!("associate: source memory not found in scope: {src}");
                }
                if storage
                    .sqlite
                    .get_memory(&MemoryId(tgt.clone()), &scope)
                    .await?
                    .is_none()
                {
                    anyhow::bail!("associate: target memory not found in scope: {tgt}");
                }
            }

            let link = AssociativeLink::new(
                MemoryId(src.clone()),
                MemoryId(tgt.clone()),
                link_type,
                weight,
            );
            brain.associate(MemoryId(src), MemoryId(tgt), link).await?;
            Ok(json!({ "status": "ok" }))
        }
        .await,

        "get_memory" => async {
            let id = args["memory_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("memory_id is required"))?;
            let scope = agent_scope(args);
            let node = brain
                .storage
                .read()
                .await
                .sqlite
                .get_memory(&MemoryId(id.to_string()), &scope)
                .await?;
            match node {
                Some(n) => Ok(wire_node(&n)),
                None => Err(anyhow::anyhow!("memory not found: {id}")),
            }
        }
        .await,

        "delete_memory" => async {
            let id = args["memory_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("memory_id is required"))?;
            let scope = agent_scope(args);
            let deleted = brain
                .storage
                .write()
                .await
                .delete_memory(&MemoryId(id.to_string()), &scope)
                .await?;
            Ok(json!({ "deleted": deleted }))
        }
        .await,

        "update_memory" => async {
            let id = args["memory_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("memory_id is required"))?;
            let scope = agent_scope(args);
            let mut node = {
                let storage = brain.storage.read().await;
                storage
                    .sqlite
                    .get_memory(&MemoryId(id.to_string()), &scope)
                    .await?
                    .ok_or_else(|| anyhow::anyhow!("memory not found: {id}"))?
            };

            let set_agent_arg = args["set_agent_id"]
                .as_str()
                .map(str::trim)
                .filter(|a| !a.is_empty());

            if let Some(target_owner) = set_agent_arg {
                let Some(ref caller) = scope.agent_id else {
                    anyhow::bail!(
                        "update_memory refused: set_agent_id requires a caller agent_id; identity reassignment is admin-only"
                    );
                };
                if target_owner != caller.0 {
                    anyhow::bail!(
                        "update_memory refused: scoped agent {} cannot assign ownership to {}",
                        caller.0,
                        target_owner
                    );
                }
                if node.agent_id.is_some() {
                    anyhow::bail!(
                        "update_memory refused: set_agent_id is only for owner-less memories — transfer an owned memory with share_memory"
                    );
                }
            }

            if let Some(ref caller) = scope.agent_id {
                let claiming_orphan =
                    node.agent_id.is_none() && set_agent_arg == Some(caller.0.as_str());
                if !scope.can_write(node.agent_id.as_ref()) && !claiming_orphan {
                    anyhow::bail!(
                        "update_memory refused: memory {id} is not owned by {}",
                        caller.0
                    );
                }
            }

            let content_changed = args["content"].as_str().is_some();
            if let Some(c) = args["content"].as_str() {
                if c.trim().len() < 10 || c.len() > 64 * 1024 {
                    anyhow::bail!(
                        "content rejected: must be between 10 chars and 64 KiB (required)"
                    );
                }
                node.content = c.to_string();
            }
            if let Some(s) = parse_salience_opt(args)? {
                node.salience = s;
            }
            if !args["tags"].is_null() {
                node.tags = coerce_str_list(&args["tags"]);
            }
            if let Some(a) = set_agent_arg {
                node.agent_id = Some(AgentId(a.to_string()));
            }
            if let Some(v) = args["visibility"].as_str() {
                let vis = match v.to_lowercase().as_str() {
                    "private" => Visibility::Private,
                    "shared" => Visibility::Shared,
                    "thread" => Visibility::Thread,
                    other => anyhow::bail!("unknown visibility '{other}' (private|shared|thread)"),
                };
                if vis == Visibility::Private && node.agent_id.is_none() {
                    anyhow::bail!(
                        "refusing to privatize an owner-less memory (it would be visible to no one) — \
                         pass set_agent_id to attribute it first"
                    );
                }
                node.visibility = vis;
            }

            // M-02: compute new embedding lock-free when content changed.
            let new_vec = if content_changed {
                let emb = brain.storage.read().await.vector.embedder_handle();
                if let Some(embedder) = emb {
                    embedder.embed_one(node.content.clone()).await.ok()
                } else {
                    None
                }
            } else {
                None
            };

            let storage = brain.storage.read().await;
            storage
                .sqlite
                .update_memory_noted(&node, scope.agent_id.as_ref().map(|a| a.0.as_str()), None)
                .await?;
            if let Some(vec) = new_vec {
                storage.vector.store_raw_embedding(&node.id, &vec).await?;
            }
            Ok(wire_node(&node))
        }
        .await,

        "memory_neighbors" => async {
            let id = args["memory_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("memory_id is required"))?;
            let scope = agent_scope(args);
            brain.refresh_graph_if_stale().await?;
            let storage = brain.storage.read().await;
            let neighbor_ids: Vec<MemoryId> = storage
                .graph
                .neighbors(&MemoryId(id.to_string()))
                .into_iter()
                .cloned()
                .collect();
            let nodes = storage
                .sqlite
                .get_memories_by_ids(&neighbor_ids, &scope)
                .await?;
            Ok(wire_nodes(&nodes))
        }
        .await,

        "find_path" => async {
            let src = args["source_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("source_id is required"))?
                .to_string();
            let tgt = args["target_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("target_id is required"))?
                .to_string();
            let scope = agent_scope(args);
            brain.refresh_graph_if_stale().await?;
            let storage = brain.storage.read().await;
            let path = brain.association.find_path(
                &storage.graph,
                &MemoryId(src.to_string()),
                &MemoryId(tgt.to_string()),
            );
            match path {
                Some(ids) => {
                    if scope.agent_id.is_some() || scope.shared_only {
                        let visible = storage.sqlite.get_memories_by_ids(&ids, &scope).await?;
                        if visible.len() != ids.len() {
                            return Ok(json!({ "found": false, "path": [] }));
                        }
                    }
                    Ok(json!({ "found": true, "path": ids }))
                }
                None => Ok(json!({ "found": false, "path": [] })),
            }
        }
        .await,

        "common_neighbors" => async {
            let a = args["memory_id_a"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("memory_id_a is required"))?;
            let b = args["memory_id_b"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("memory_id_b is required"))?;
            let scope = agent_scope(args);
            brain.refresh_graph_if_stale().await?;
            let storage = brain.storage.read().await;
            let ids = brain.association.get_common_neighbors(
                &storage.graph,
                &MemoryId(a.to_string()),
                &MemoryId(b.to_string()),
            );
            let nodes = storage.sqlite.get_memories_by_ids(&ids, &scope).await?;
            Ok(wire_nodes(&nodes))
        }
        .await,

        "cortex_stats" => {
            let scope = agent_scope(args);
            brain.stats_with_telemetry(&scope).await
        }

        "memory_graph_stats" => async {
            brain.refresh_graph_if_stale().await?;
            let storage = brain.storage.read().await;
            Ok(json!({
                "node_count": storage.graph.graph.node_count(),
                "edge_count": storage.graph.graph.edge_count(),
            }))
        }
        .await,

        "session_save" => async {
            let content = format_session_note_body(args)?;
            let priority = normalize_priority(args["priority"].as_str().unwrap_or("MEDIUM"));
            let session_type = args["session_type"].as_str().unwrap_or("general");
            let scope = agent_scope(args);
            let mut tags = vec![
                "session_note".to_string(),
                format!("priority:{priority}"),
                format!("session_type:{session_type}"),
            ];
            if let Some(aid) = args["agent_id"].as_str().filter(|s| !s.is_empty()) {
                tags.push(format!("agent:{aid}"));
            }
            let node = brain
                .remember(
                    content,
                    Some(MemoryType::Episodic),
                    Some(tags),
                    parse_salience_opt(args)?,
                    scope,
                )
                .await?;
            Ok(wire_node(&node))
        }
        .await,

        "session_recall" => async {
            let query = args["query"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("query is required"))?;
            let k = (args["top_k"].as_u64().unwrap_or(10) as usize).clamp(1, 200);
            let priority_filter = args["priority"].as_str();
            let type_filter = args["session_type"].as_str();
            let scope = agent_scope(args);

            // M-11: read-only over-fetch; skip reinforcement in `RelayReadOnly` (`MSG-034` #2)!
            let results = brain
                .recall_readonly(query, k.saturating_mul(5), scope)
                .await?;
            let mut matched: Vec<(MemoryNode, f32)> = results
                .into_iter()
                .filter(|(n, _, _)| n.tags.iter().any(|t| t == "session_note"))
                .filter(|(n, _, _)| {
                    priority_filter.is_none_or(|p| {
                        let want = format!("priority:{}", normalize_priority(p));
                        n.tags.iter().any(|t| t == &want)
                    })
                })
                .filter(|(n, _, _)| {
                    type_filter
                        .is_none_or(|st| n.tags.iter().any(|t| t == &format!("session_type:{st}")))
                })
                .take(k)
                .map(|(n, score, _)| (n, score))
                .collect();

            if mode != ExecMode::RelayReadOnly && !matched.is_empty() {
                let mut refs: Vec<&mut MemoryNode> =
                    matched.iter_mut().map(|(n, _)| n).collect();
                brain.reinforce_nodes_mut(&mut refs).await?;
            }

            let out: Vec<Value> = matched
                .into_iter()
                .map(|(node, score)| json!({ "memory": wire_node(&node), "score": round3(score) }))
                .collect();
            Ok(json!(out))
        }
        .await,

        "list_deleted" => async {
            let scope = agent_scope(args);
            let limit = args["limit"].as_u64().unwrap_or(50) as usize;
            let nodes = brain
                .storage
                .read()
                .await
                .sqlite
                .list_deleted_memories(&scope, limit)
                .await?;
            Ok(wire_nodes(&nodes))
        }
        .await,

        "restore_memory" => async {
            let id = args["memory_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("memory_id is required"))?;
            let scope = agent_scope(args);
            let restored = brain
                .storage
                .write()
                .await
                .restore_memory(&MemoryId(id.to_string()), &scope)
                .await?;
            Ok(json!({ "restored": restored }))
        }
        .await,

        "purge_memory" => async {
            let id = args["memory_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("memory_id is required"))?;
            let scope = agent_scope(args);
            let purged = brain
                .storage
                .write()
                .await
                .purge_memory(&MemoryId(id.to_string()), &scope)
                .await?;
            Ok(json!({ "purged": purged }))
        }
        .await,

        "purge_all_deleted" => async {
            let scope = agent_scope(args);
            let older_than_days = args["older_than_days"].as_u64().map(|d| d as u32);
            let count = brain
                .storage
                .read()
                .await
                .sqlite
                .purge_deleted_older_than(&scope, older_than_days)
                .await?;
            Ok(json!({ "purged_count": count }))
        }
        .await,

        "bulk_delete" => async {
            let ids: Vec<MemoryId> = args["memory_ids"]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("memory_ids (array) is required"))?
                .iter()
                .filter_map(|v| v.as_str().map(|s| MemoryId(s.to_string())))
                .collect();
            let scope = agent_scope(args);
            let count = brain
                .storage
                .write()
                .await
                .bulk_delete(&ids, &scope)
                .await?;
            Ok(json!({ "deleted_count": count }))
        }
        .await,

        "export_memories" => async {
            let scope = agent_scope(args);
            let memory_type = parse_memory_type_opt(args)?;
            let limit = args["limit"].as_u64().unwrap_or(1000) as usize;
            let since = match args["since"].as_str().map(str::trim).filter(|s| !s.is_empty()) {
                Some(raw) => Some(
                    chrono::DateTime::parse_from_rfc3339(raw)
                        .map_err(|e| {
                            anyhow::anyhow!(
                                "invalid RFC3339 `since` timestamp '{raw}': {e} (required)"
                            )
                        })?
                        .with_timezone(&chrono::Utc),
                ),
                None => None,
            };
            let nodes = brain
                .storage
                .read()
                .await
                .sqlite
                .list_memories_scoped(
                    &scope,
                    &ListFilter {
                        memory_type,
                        limit,
                        since,
                        ..Default::default()
                    },
                )
                .await?;
            Ok(serde_json::to_value(&nodes)?)
        }
        .await,

        "register_agent" => async {
            let id = args["agent_id"]
                .as_str()
                .map(|s| s.to_string())
                .unwrap_or_else(|| Uuid::new_v4().to_string());
            let name = args["name"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("name is required"))?;
            let description = args["description"].as_str();
            let metadata = if args["metadata"].is_null() {
                json!(null)
            } else {
                args["metadata"].clone()
            };
            brain
                .storage
                .read()
                .await
                .sqlite
                .register_agent(&id, name, description, &metadata)
                .await?;
            Ok(json!({ "agent_id": id, "status": "registered" }))
        }
        .await,

        "list_agents" => async {
            let agents = brain.storage.read().await.sqlite.list_agents().await?;
            Ok(json!(agents))
        }
        .await,

        "share_memory" => async {
            let id = args["memory_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("memory_id is required"))?;
            let target = args["target_agent_id"].as_str();
            let scope = agent_scope(args);
            let updated = brain
                .storage
                .read()
                .await
                .sqlite
                .share_memory(&MemoryId(id.to_string()), target, &scope)
                .await?;
            Ok(json!({ "updated": updated }))
        }
        .await,

        "send_message" => async {
            let content = args["content"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("content is required"))?
                .to_string();
            let to_agent = args["to_agent_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("to_agent_id is required"))?;
            // SA-5: sender is derived strictly from the stamped caller (`agent_id`).
            let from_agent = args["agent_id"]
                .as_str()
                .map(str::trim)
                .filter(|a| !a.is_empty())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "send_message requires a caller agent_id (from_agent_id is not honored)"
                    )
                })?;
            let thread_id = args["thread_id"].as_str().map(str::to_string);
            let scope = agent_scope(args);
            let tags = vec![
                "message".to_string(),
                format!("to:{to_agent}"),
                format!("from:{from_agent}"),
            ];
            let mut node = brain
                .remember(
                    content,
                    Some(MemoryType::Affective),
                    Some(tags),
                    None,
                    scope,
                )
                .await?;
            if let Some(tid) = thread_id {
                node.thread_id = Some(tid);
                brain
                    .storage
                    .read()
                    .await
                    .sqlite
                    .update_memory(&node)
                    .await?;
            }
            Ok(wire_node(&node))
        }
        .await,

        "check_inbox" => async {
            let agent_id = args["agent_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("agent_id is required"))?;
            let limit = args["limit"].as_u64().unwrap_or(20) as usize;
            let scope = VisibilityScope::for_agent(AgentId(agent_id.to_string()));
            let nodes = brain
                .storage
                .read()
                .await
                .sqlite
                .check_inbox(agent_id, &scope, limit)
                .await?;
            Ok(wire_nodes(&nodes))
        }
        .await,

        "list_threads" => async {
            let scope = agent_scope(args);
            let threads = brain
                .storage
                .read()
                .await
                .sqlite
                .list_threads(&scope)
                .await?;
            Ok(json!(threads))
        }
        .await,

        "get_thread_memories" => async {
            let thread_id = args["thread_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("thread_id is required"))?;
            let scope = agent_scope(args);
            let nodes = brain
                .storage
                .read()
                .await
                .sqlite
                .get_thread_memories(thread_id, &scope)
                .await?;
            Ok(wire_nodes(&nodes))
        }
        .await,

        "prune_thread" => async {
            let thread_id = args["thread_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("thread_id is required"))?;
            let scope = agent_scope(args);
            let count = brain
                .storage
                .write()
                .await
                .prune_thread(thread_id, &scope)
                .await?;
            Ok(json!({ "pruned_count": count }))
        }
        .await,

        "list_tags" => async {
            let scope = agent_scope(args);
            let tags = brain.storage.read().await.sqlite.list_tags(&scope).await?;
            Ok(json!(tags))
        }
        .await,

        "find_by_tags" => async {
            let tags = coerce_str_list(&args["tags"]);
            if tags.is_empty() {
                return Err(anyhow::anyhow!("tags (non-empty) required"));
            }
            let limit = args["limit"].as_u64().unwrap_or(20).clamp(1, 200) as usize;
            let scope = agent_scope(args);
            let nodes = brain
                .storage
                .read()
                .await
                .sqlite
                .find_by_tags(&scope, &tags, limit)
                .await?;
            Ok(wire_summaries(&nodes))
        }
        .await,

        "delete_tag" => async {
            let tag = args["tag"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("tag is required"))?;
            let scope = agent_scope(args);
            let count = brain
                .storage
                .read()
                .await
                .sqlite
                .delete_tag_everywhere(tag, &scope)
                .await?;
            Ok(json!({ "updated_memories": count }))
        }
        .await,

        "rename_tag" => async {
            let old_tag = args["old_tag"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("old_tag is required"))?;
            let new_tag = args["new_tag"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("new_tag is required"))?;
            let scope = agent_scope(args);
            let count = brain
                .storage
                .read()
                .await
                .sqlite
                .rename_tag_everywhere(old_tag, new_tag, &scope)
                .await?;
            Ok(json!({ "updated_memories": count }))
        }
        .await,

        "merge_tags" => async {
            let source_tag = args["source_tag"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("source_tag is required"))?;
            let target_tag = args["target_tag"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("target_tag is required"))?;
            let scope = agent_scope(args);
            let count = brain
                .storage
                .read()
                .await
                .sqlite
                .rename_tag_everywhere(source_tag, target_tag, &scope)
                .await?;
            Ok(json!({ "merged_memories": count, "merged_into": target_tag }))
        }
        .await,

        "emotional_summary" => async {
            let scope = agent_scope(args);
            brain
                .storage
                .read()
                .await
                .sqlite
                .emotional_summary(&scope)
                .await
        }
        .await,

        "activation_at_risk" => async {
            let threshold = args["threshold"].as_f64().unwrap_or(0.7) as f32;
            let limit = args["limit"].as_u64().unwrap_or(20) as usize;
            let scope = agent_scope(args);
            let at_risk = brain
                .storage
                .read()
                .await
                .sqlite
                .activation_at_risk(&scope, threshold, limit)
                .await?;
            Ok(json!(at_risk))
        }
        .await,

        "memory_health" => async {
            let scope = agent_scope(args);
            brain
                .storage
                .read()
                .await
                .sqlite
                .memory_health(&scope)
                .await
        }
        .await,

        "activation_curve" => async {
            let id = args["memory_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("memory_id is required"))?;
            let scope = agent_scope(args);
            let node = brain
                .storage
                .read()
                .await
                .sqlite
                .get_memory(&MemoryId(id.to_string()), &scope)
                .await?
                .ok_or_else(|| anyhow::anyhow!("memory not found: {id}"))?;
            Ok(json!({
                "memory_id":        id,
                "access_count":     node.access_count,
                "access_times":     node.access_times,
                "fsrs_stability":   node.strength.stability,
                "fsrs_difficulty":  node.strength.difficulty,
                "fsrs_last_review": node.strength.last_review,
            }))
        }
        .await,

        "activation_heatmap" => async {
            let scope = agent_scope(args);
            brain
                .storage
                .read()
                .await
                .sqlite
                .activation_heatmap(&scope)
                .await
        }
        .await,

        "check_near_duplicates" => async {
            let threshold = (args["threshold"].as_f64().unwrap_or(0.9) as f32).clamp(0.0, 1.0);
            let limit = (args["limit"].as_u64().unwrap_or(50) as usize).clamp(1, 500);
            let scope = agent_scope(args);

            let (cand_ids, emb_map) = {
                let storage = brain.storage.read().await;
                let candidates = storage
                    .sqlite
                    .list_memories_scoped(
                        &scope,
                        &ListFilter {
                            limit,
                            ..Default::default()
                        },
                    )
                    .await?;
                let ids: Vec<MemoryId> = candidates.into_iter().map(|n| n.id).collect();
                let map = storage
                    .sqlite
                    .get_embeddings_by_ids(&ids, crate::config::EMBEDDING_DIM)
                    .await?;
                (ids, map)
            };

            if emb_map.len() < 2 {
                return Ok(json!({
                    "duplicates": [],
                    "threshold": threshold,
                    "embedded_scanned": emb_map.len(),
                    "note": "fewer than 2 stored embeddings in scope — near-duplicate scan requires vector embeddings"
                }));
            }

            let embedded_list: Vec<(String, Vec<f32>)> = cand_ids
                .into_iter()
                .filter_map(|id| {
                    let s = id.0.clone();
                    emb_map.get(&id).map(|v| (s, v.clone()))
                })
                .collect();

            let mut pairs: Vec<Value> = Vec::new();
            let mut seen: HashSet<String> = HashSet::new();
            for i in 0..embedded_list.len() {
                for j in (i + 1)..embedded_list.len() {
                    let sim = cosine(&embedded_list[i].1, &embedded_list[j].1);
                    if sim >= threshold {
                        let (a, b) = if embedded_list[i].0 < embedded_list[j].0 {
                            (&embedded_list[i].0, &embedded_list[j].0)
                        } else {
                            (&embedded_list[j].0, &embedded_list[i].0)
                        };
                        if seen.insert(format!("{a}:{b}")) {
                            pairs.push(json!({
                                "memory_id_a": a,
                                "memory_id_b": b,
                                "similarity": round3(sim),
                            }));
                        }
                    }
                }
            }
            Ok(json!({
                "duplicates": pairs,
                "threshold": threshold,
                "embedded_scanned": embedded_list.len(),
            }))
        }
        .await,

        "episode_start" => async {
            let ep_id = format!("ep_{}", Uuid::new_v4().simple());
            let title = args["title"].as_str();
            let agent_id = args["agent_id"].as_str();
            let thread_id = args["thread_id"].as_str();
            brain
                .storage
                .read()
                .await
                .sqlite
                .create_episode(&ep_id, title, agent_id, thread_id)
                .await?;
            Ok(json!({ "episode_id": ep_id, "status": "started" }))
        }
        .await,

        "episode_add_step" => async {
            let episode_id = args["episode_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("episode_id is required"))?;
            let requested_idx = args["step_index"].as_i64();
            let description = args["description"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("description is required"))?;
            let memory_id = args["memory_id"].as_str();
            let step_index = brain
                .storage
                .read()
                .await
                .sqlite
                .add_episode_step(episode_id, requested_idx, description, memory_id)
                .await?;
            Ok(json!({ "status": "ok", "episode_id": episode_id, "step_index": step_index }))
        }
        .await,

        "episode_end" => async {
            let episode_id = args["episode_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("episode_id is required"))?;
            let summary = args["summary"].as_str();
            let ended = brain
                .storage
                .read()
                .await
                .sqlite
                .end_episode(episode_id, summary)
                .await?;
            if ended && brain.spinor_config.precession {
                let scope = agent_scope(args);
                let _ = brain
                    .bundle_and_persist_episode_precession(episode_id, &scope)
                    .await;
            }
            Ok(json!({ "ended": ended, "episode_id": episode_id }))
        }
        .await,

        "get_episode" => async {
            let episode_id = args["episode_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("episode_id is required"))?;
            let ep = brain
                .storage
                .read()
                .await
                .sqlite
                .get_episode_raw(episode_id)
                .await?;
            match ep {
                Some(v) => Ok(v),
                None => Err(anyhow::anyhow!("episode not found: {episode_id}")),
            }
        }
        .await,

        "list_episodes" => async {
            let agent_id = args["agent_id"].as_str();
            let limit = args["limit"].as_u64().unwrap_or(20) as usize;
            let episodes = brain
                .storage
                .read()
                .await
                .sqlite
                .list_episodes(agent_id, limit)
                .await?;
            Ok(json!(episodes))
        }
        .await,

        "get_episode_memories" => async {
            let episode_id = args["episode_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("episode_id is required"))?;
            let scope = agent_scope(args);
            let storage = brain.storage.read().await;
            let ids = storage.sqlite.get_episode_memory_ids(episode_id).await?;
            let nodes = storage.sqlite.get_memories_by_ids(&ids, &scope).await?;
            Ok(wire_nodes(&nodes))
        }
        .await,

        "audit_summary" => brain.storage.read().await.sqlite.audit_summary().await,

        "query_audit" => async {
            let limit = args["limit"].as_u64().unwrap_or(50) as usize;
            let agent_id_filt = args["agent_id"].as_str();
            let action_filt = args["action"].as_str().filter(|s| !s.is_empty());
            let since = args["since"].as_str().filter(|s| !s.is_empty());
            let entries = brain
                .storage
                .read()
                .await
                .sqlite
                .query_audit(limit, agent_id_filt, action_filt, since)
                .await?;
            Ok(json!(entries))
        }
        .await,

        "get_memory_versions" => async {
            let memory_id = args["memory_id"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("memory_id required"))?;
            let limit = args["limit"].as_u64().unwrap_or(10) as usize;
            let scope = agent_scope(args);
            let storage = brain.storage.read().await;
            storage
                .sqlite
                .get_memory(&MemoryId(memory_id.to_string()), &scope)
                .await?
                .ok_or_else(|| anyhow::anyhow!("memory not found: {memory_id}"))?;
            let versions = storage
                .sqlite
                .get_memory_versions_raw(memory_id, limit)
                .await?;
            Ok(json!(versions))
        }
        .await,

        "restore_version" => async {
            let version_id = args["version_id"]
                .as_i64()
                .ok_or_else(|| anyhow::anyhow!("version_id (integer) required"))?;
            let scope = agent_scope(args);
            let (node, memory_id_str, content_changed) = {
                let storage = brain.storage.read().await;
                let ver = storage
                    .sqlite
                    .get_version_raw(version_id)
                    .await?
                    .ok_or_else(|| anyhow::anyhow!("version {version_id} not found"))?;
                let memory_id_str = ver["memory_id"].as_str().unwrap_or("").to_string();
                let mid = MemoryId(memory_id_str.clone());
                let mut node = storage
                    .sqlite
                    .get_memory(&mid, &scope)
                    .await?
                    .ok_or_else(|| anyhow::anyhow!("memory {memory_id_str} not found"))?;
                if !scope.can_write(node.agent_id.as_ref()) {
                    anyhow::bail!(
                        "restore_version refused: memory {memory_id_str} is not owned by caller"
                    );
                }
                let restored_content = ver["content"].as_str().unwrap_or("").to_string();
                let content_changed = node.content != restored_content;
                node.content = restored_content;
                node.tags = serde_json::from_str(ver["tags_json"].as_str().unwrap_or("[]"))
                    .unwrap_or_default();
                node.salience = (ver["salience"].as_f64().unwrap_or(0.5) as f32).clamp(0.0, 1.0);
                if let Some(vis_str) = ver["visibility"].as_str() {
                    let restored_vis = match vis_str {
                        "private" => Visibility::Private,
                        "thread" => Visibility::Thread,
                        _ => Visibility::Shared,
                    };
                    if !(restored_vis == Visibility::Private && node.agent_id.is_none()) {
                        node.visibility = restored_vis;
                    }
                }
                (node, memory_id_str, content_changed)
            };

            let new_vec = if content_changed {
                let emb = brain.storage.read().await.vector.embedder_handle();
                if let Some(embedder) = emb {
                    embedder.embed_one(node.content.clone()).await.ok()
                } else {
                    None
                }
            } else {
                None
            };

            let storage = brain.storage.read().await;
            storage
                .sqlite
                .update_memory_noted(
                    &node,
                    args["agent_id"].as_str(),
                    Some("auto-snapshot before restore"),
                )
                .await?;
            if let Some(vec) = new_vec {
                storage.vector.store_raw_embedding(&node.id, &vec).await?;
            }
            Ok(json!({
                "status":       "ok",
                "restored_to":  version_id,
                "memory_id":    memory_id_str,
            }))
        }
        .await,

        _ => return None,
    };
    Some(res)
}
