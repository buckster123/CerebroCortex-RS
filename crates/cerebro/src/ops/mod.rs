//! Unified 67-tool cognitive operation dispatcher & 3-tier Blast-Radius Firewall (`Slice B0`, `CHARTER.md` `D20`).
//!
//! Lifted out of `cerebro-mcp` (`MSG-033` #1, `MSG-034` #2) so `--profile=full` MCP,
//! `--profile=slm` 3-verb relay (`cerebro_ask`, `cerebro_save`, `cerebro_act`), and
//! `cerebro-api` (`/api/relay`, `/api/chat`) share one audited, scope-enforced execution kernel.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    models::MemoryNode,
    types::{AgentId, LinkType, MemoryType, Visibility, VisibilityScope},
    vision::{VisionBackend, VisionConfig},
    CerebroCortex,
};

mod cognitive_ops;
mod memory_ops;

/// Static + argument-aware blast-radius safety classification across all 67 tools (`38 + 17 + 12 = 67`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolSafetyTier {
    /// Zero-mutation read operations (`38` tools; `recall`/`session_recall` run non-rehearsing in `RelayReadOnly`).
    Read,
    /// Additive or single-node auto-versioned mutations with `$0` external API spend (`17` tools + conditional `$0` ops).
    Write,
    /// Destructive, bulk, scope-crossing, arbitrary host-filesystem, or paid cloud API operations (`12` tools; requires `confirm: true` bound to `PendingGuardedPlan`).
    Guarded,
}

/// Kernel execution mode enforced directly inside [`execute_tool`] (`MSG-034` #2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecMode {
    /// Canonical 67-tool MCP (`--profile=full`, `CHARTER.md` `D3`).
    FullMcp,
    /// Strict zero-write read firewall (`cerebro_ask` & Lucida `Ask (Read-Only)`).
    RelayReadOnly,
    /// Mutating relay execution (`cerebro_save` & `cerebro_act` / Lucida `Command`).
    RelayMutate { allow_guarded: bool },
}

/// Canonical 67 MCP tool names (`CHARTER.md` `D3`).
pub const ALL_67_TOOL_NAMES: [&str; 67] = [
    "remember",
    "recall",
    "get_memory",
    "update_memory",
    "delete_memory",
    "associate",
    "memory_search",
    "memory_store",
    "memory_neighbors",
    "common_neighbors",
    "find_path",
    "check_near_duplicates",
    "session_save",
    "session_recall",
    "get_thread_memories",
    "prune_thread",
    "episode_start",
    "episode_add_step",
    "episode_end",
    "get_episode",
    "get_episode_memories",
    "list_episodes",
    "dream_run",
    "dream_status",
    "store_intention",
    "list_intentions",
    "resolve_intention",
    "store_procedure",
    "list_procedures",
    "find_relevant_procedures",
    "record_procedure_outcome",
    "emotional_summary",
    "activation_curve",
    "activation_heatmap",
    "activation_at_risk",
    "memory_health",
    "cortex_stats",
    "memory_graph_stats",
    "audit_summary",
    "query_audit",
    "list_tags",
    "find_by_tags",
    "delete_tag",
    "rename_tag",
    "merge_tags",
    "create_schema",
    "list_schemas",
    "find_matching_schemas",
    "get_schema_sources",
    "register_agent",
    "list_agents",
    "share_memory",
    "send_message",
    "check_inbox",
    "list_threads",
    "cognitive_bootstrap",
    "ingest_file",
    "describe_image",
    "search_vision",
    "export_memories",
    "list_deleted",
    "restore_memory",
    "purge_memory",
    "bulk_delete",
    "purge_all_deleted",
    "get_memory_versions",
    "restore_version",
];

/// Canonicalize both `CEREBRO_RELAY_ALLOW_INGEST_ROOTS` (`:`-separated) and `raw_path`
/// before prefix comparison so symlink escapes cannot bypass the host-path guard (`MSG-034` #2).
pub fn is_path_in_allowed_ingest_roots(raw_path: &str) -> bool {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return false;
    }
    let Some(roots_raw) = std::env::var("CEREBRO_RELAY_ALLOW_INGEST_ROOTS").ok() else {
        return false;
    };
    let Ok(canon_target) = std::fs::canonicalize(trimmed) else {
        return false;
    };
    roots_raw
        .split(':')
        .map(str::trim)
        .filter(|r| !r.is_empty())
        .filter_map(|r| std::fs::canonicalize(r).ok())
        .any(|canon_root| canon_target.starts_with(&canon_root))
}

/// Classify any of the 67 canonical tools into `ToolSafetyTier::{Read, Write, Guarded}`.
pub fn classify_tool_safety(name: &str, args: &Value) -> anyhow::Result<ToolSafetyTier> {
    match name {
        // ── 38 Read Tools ──────────────────────────────────────────────────
        "recall"
        | "memory_search"
        | "get_memory"
        | "export_memories"
        | "memory_neighbors"
        | "common_neighbors"
        | "find_path"
        | "check_near_duplicates"
        | "session_recall"
        | "get_thread_memories"
        | "list_threads"
        | "get_episode"
        | "get_episode_memories"
        | "list_episodes"
        | "dream_status"
        | "list_intentions"
        | "list_procedures"
        | "find_relevant_procedures"
        | "list_schemas"
        | "find_matching_schemas"
        | "get_schema_sources"
        | "emotional_summary"
        | "activation_curve"
        | "activation_heatmap"
        | "activation_at_risk"
        | "memory_health"
        | "cortex_stats"
        | "memory_graph_stats"
        | "audit_summary"
        | "query_audit"
        | "find_by_tags"
        | "list_tags"
        | "list_agents"
        | "check_inbox"
        | "cognitive_bootstrap"
        | "search_vision"
        | "list_deleted"
        | "get_memory_versions" => Ok(ToolSafetyTier::Read),

        // ── 16 Unconditional Write Tools + 1 Conditional `update_memory` ───
        "remember"
        | "memory_store"
        | "associate"
        | "session_save"
        | "episode_start"
        | "episode_add_step"
        | "episode_end"
        | "store_intention"
        | "resolve_intention"
        | "store_procedure"
        | "record_procedure_outcome"
        | "create_schema"
        | "register_agent"
        | "send_message"
        | "restore_memory"
        | "restore_version" => Ok(ToolSafetyTier::Write),

        "update_memory" => {
            let changes_vis = args
                .get("visibility")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            let changes_owner = args
                .get("set_agent_id")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.trim().is_empty());
            if changes_vis || changes_owner {
                Ok(ToolSafetyTier::Guarded)
            } else {
                Ok(ToolSafetyTier::Write)
            }
        }

        // ── 9 Unconditional Guarded Tools (Destructive / Bulk / Scope) ─────
        "delete_memory" | "bulk_delete" | "purge_memory" | "purge_all_deleted" | "prune_thread"
        | "delete_tag" | "rename_tag" | "merge_tags" | "share_memory" => {
            Ok(ToolSafetyTier::Guarded)
        }

        // ── 3 Spend / Host-Filesystem Conditional Guarded Tools ────────────
        "dream_run" => {
            let max_llm_calls = args
                .get("max_llm_calls")
                .and_then(Value::as_u64)
                .unwrap_or(20);
            if max_llm_calls == 0 {
                Ok(ToolSafetyTier::Write)
            } else {
                Ok(ToolSafetyTier::Guarded)
            }
        }

        "ingest_file" => {
            let allowed = args
                .get("file_path")
                .and_then(Value::as_str)
                .is_some_and(is_path_in_allowed_ingest_roots);
            if allowed {
                Ok(ToolSafetyTier::Write)
            } else {
                Ok(ToolSafetyTier::Guarded)
            }
        }

        "describe_image" => {
            let cfg = VisionConfig::from_env();
            let is_local_free_vlm = cfg.backend == VisionBackend::Ollama
                || (cfg.backend == VisionBackend::Auto
                    && cfg.gemini_key.is_none()
                    && cfg.openai_base_url.is_none()
                    && cfg.openai_key.is_none()
                    && cfg.anthropic_key.is_none());
            let path_ok = match args
                .get("path")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                Some(p) => is_path_in_allowed_ingest_roots(p),
                None => args
                    .get("b64")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty()),
            };
            if is_local_free_vlm && path_ok {
                Ok(ToolSafetyTier::Write)
            } else {
                Ok(ToolSafetyTier::Guarded)
            }
        }

        _ => Err(anyhow::anyhow!("tool not implemented: {name}")),
    }
}

/// Execute one of the 67 canonical tools under `mode`, enforcing the blast-radius firewall
/// and recording append-only `audit_log` entries on mutating modes.
pub async fn execute_tool(
    brain: &Arc<CerebroCortex>,
    name: &str,
    args: &Value,
    mode: ExecMode,
) -> anyhow::Result<Value> {
    if mode != ExecMode::FullMcp {
        let tier = classify_tool_safety(name, args)?;
        match mode {
            ExecMode::RelayReadOnly if tier != ToolSafetyTier::Read => {
                anyhow::bail!(
                    "blast-radius firewall: tool '{name}' ({tier:?}) is blocked in read-only mode"
                );
            }
            ExecMode::RelayMutate {
                allow_guarded: false,
            } if tier == ToolSafetyTier::Guarded => {
                anyhow::bail!(
                    "blast-radius firewall: guarded tool '{name}' requires explicit confirmation"
                );
            }
            _ => {}
        }
    }

    let result = route(name, args, brain, mode).await;

    if mode != ExecMode::RelayReadOnly {
        if let (Ok(v), Some(action)) = (&result, audit_action(name, args)) {
            let agent = args["agent_id"].as_str().filter(|s| !s.is_empty());
            let mid = audit_memory_id(args, v);
            let details = audit_details(args);
            if let Err(e) = brain
                .storage
                .read()
                .await
                .sqlite
                .log_audit_event(agent, action, mid.as_deref(), details.as_deref())
                .await
            {
                tracing::warn!("audit write failed for {name}: {e}");
            }
        }
    }

    result
}

async fn route(
    name: &str,
    args: &Value,
    brain: &Arc<CerebroCortex>,
    mode: ExecMode,
) -> anyhow::Result<Value> {
    if let Some(res) = memory_ops::try_route(name, args, brain, mode).await {
        return res;
    }
    if let Some(res) = cognitive_ops::try_route(name, args, brain, mode).await {
        return res;
    }
    Err(anyhow::anyhow!("tool not implemented: {name}"))
}

pub fn audit_action(name: &str, args: &Value) -> Option<&'static str> {
    const MUTATING: &[&str] = &[
        "remember",
        "memory_store",
        "store_procedure",
        "store_intention",
        "resolve_intention",
        "session_save",
        "update_memory",
        "delete_memory",
        "restore_memory",
        "restore_version",
        "purge_memory",
        "purge_all_deleted",
        "bulk_delete",
        "share_memory",
        "associate",
        "create_schema",
        "episode_start",
        "episode_add_step",
        "episode_end",
        "record_procedure_outcome",
        "merge_tags",
        "rename_tag",
        "delete_tag",
        "prune_thread",
        "ingest_file",
        "register_agent",
        "send_message",
        "dream_run",
    ];
    if name == "describe_image" {
        return args["remember"]
            .as_bool()
            .unwrap_or(false)
            .then_some("describe_image");
    }
    MUTATING.iter().find(|m| **m == name).copied()
}

pub fn audit_memory_id(args: &Value, result: &Value) -> Option<String> {
    for key in ["memory_id", "procedure_id", "episode_id", "schema_id"] {
        if let Some(s) = args[key].as_str() {
            return Some(s.to_string());
        }
    }
    for key in ["memory_id", "procedure_id", "episode_id", "schema_id", "id"] {
        if let Some(s) = result[key].as_str() {
            return Some(s.to_string());
        }
    }
    None
}

pub fn audit_details(args: &Value) -> Option<String> {
    let src = args["content"]
        .as_str()
        .or_else(|| args["session_summary"].as_str())
        .or_else(|| args["description"].as_str())?;
    if args["visibility"]
        .as_str()
        .is_some_and(|v| v.eq_ignore_ascii_case("private"))
    {
        return Some("[private]".to_string());
    }
    let mut s: String = src.chars().take(120).collect();
    if src.chars().count() > 120 {
        s.push('…');
    }
    Some(s)
}

pub fn parse_salience_opt(args: &Value) -> anyhow::Result<Option<f32>> {
    if args["salience"].is_null() {
        return Ok(None);
    }
    let Some(raw) = args["salience"].as_f64() else {
        anyhow::bail!("invalid salience: number in [0.0, 1.0] required");
    };
    let s = raw as f32;
    if !s.is_finite() || !(0.0..=1.0).contains(&s) {
        anyhow::bail!("invalid salience {raw}: must be in [0.0, 1.0]");
    }
    Ok(Some(s))
}

pub fn parse_memory_type_opt(args: &Value) -> anyhow::Result<Option<MemoryType>> {
    if args["memory_type"].is_null() {
        return Ok(None);
    }
    let Some(s) = args["memory_type"].as_str() else {
        anyhow::bail!("invalid memory_type: string required");
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    serde_json::from_value::<MemoryType>(Value::String(trimmed.to_ascii_lowercase()))
        .map(Some)
        .map_err(|_| {
            anyhow::anyhow!(
                "invalid memory_type '{trimmed}' (expected episodic|semantic|procedural|affective|prospective|schematic)"
            )
        })
}

pub fn parse_link_type(args: &Value) -> anyhow::Result<LinkType> {
    if args["link_type"].is_null() {
        return Ok(LinkType::Semantic);
    }
    let Some(s) = args["link_type"].as_str() else {
        anyhow::bail!("invalid link_type: string required");
    };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(LinkType::Semantic);
    }
    serde_json::from_value::<LinkType>(Value::String(trimmed.to_ascii_lowercase())).map_err(|_| {
        anyhow::anyhow!(
            "invalid link_type '{trimmed}' (expected temporal|causal|semantic|affective|contextual|contradicts|supports|derived_from|part_of)"
        )
    })
}

pub fn wire_node(n: &MemoryNode) -> Value {
    let mut v = json!({
        "id":           n.id,
        "content":      n.content,
        "memory_type":  n.memory_type,
        "layer":        n.layer,
        "salience":     round2(n.salience),
        "tags":         n.tags,
        "agent_id":     n.agent_id,
        "visibility":   n.visibility,
        "created_at":   wire_time(&n.created_at),
        "updated_at":   wire_time(&n.updated_at),
        "access_count": n.access_count,
    });
    if let Some(t) = &n.thread_id {
        v["thread_id"] = json!(t);
    }
    if let Some(ev) = &n.emotional_valence {
        v["emotional_valence"] = json!(ev);
        v["emotional_intensity"] = json!(round2(n.emotional_intensity));
    }
    if !n.metadata.is_null() {
        v["metadata"] = n.metadata.clone();
    }
    v
}

pub fn wire_nodes(nodes: &[MemoryNode]) -> Value {
    Value::Array(nodes.iter().map(wire_node).collect())
}

const SUMMARY_HEAD_CHARS: usize = 200;

pub fn wire_summary(n: &MemoryNode) -> Value {
    json!({
        "id":            n.id,
        "content_head":  n.content.chars().take(SUMMARY_HEAD_CHARS).collect::<String>(),
        "content_chars": n.content.chars().count(),
        "memory_type":   n.memory_type,
        "tags":          n.tags,
        "salience":      round2(n.salience),
        "agent_id":      n.agent_id,
        "created_at":    wire_time(&n.created_at),
    })
}

pub fn wire_summaries(nodes: &[MemoryNode]) -> Value {
    Value::Array(nodes.iter().map(wire_summary).collect())
}

pub fn round2(x: f32) -> f64 {
    (f64::from(x) * 100.0).round() / 100.0
}

pub fn round3(x: f32) -> f64 {
    (f64::from(x) * 1000.0).round() / 1000.0
}

fn wire_time(t: &chrono::DateTime<chrono::Utc>) -> String {
    t.format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

pub fn coerce_str_list(v: &Value) -> Vec<String> {
    if let Some(arr) = v.as_array() {
        arr.iter()
            .filter_map(|e| e.as_str().map(String::from))
            .collect()
    } else if let Some(s) = v.as_str() {
        vec![s.to_string()]
    } else {
        Vec::new()
    }
}

pub fn agent_scope(args: &Value) -> VisibilityScope {
    match args["agent_id"].as_str() {
        Some(id) if !id.is_empty() => VisibilityScope::for_agent(AgentId(id.to_string())),
        _ => VisibilityScope::global(),
    }
}

pub fn parse_visibility(args: &Value) -> anyhow::Result<Option<Visibility>> {
    match args["visibility"].as_str() {
        None => Ok(None),
        Some(v) => match v.to_lowercase().as_str() {
            "private" => Ok(Some(Visibility::Private)),
            "shared" => Ok(Some(Visibility::Shared)),
            "thread" => Ok(Some(Visibility::Thread)),
            other => anyhow::bail!("unknown visibility '{other}' (private|shared|thread)"),
        },
    }
}

pub fn normalize_priority(p: &str) -> String {
    p.to_uppercase()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use std::collections::HashSet;
    use tempfile::TempDir;

    #[test]
    fn all_67_tools_partition_into_38_read_17_write_12_guarded_and_conditional_edges() {
        let unique: HashSet<&str> = ALL_67_TOOL_NAMES.iter().copied().collect();
        assert_eq!(unique.len(), 67);

        let mut read_cnt = 0usize;
        let mut write_cnt = 0usize;
        let mut guarded_cnt = 0usize;

        for &tool in &ALL_67_TOOL_NAMES {
            let tier = classify_tool_safety(tool, &json!({})).expect("known tool");
            match tier {
                ToolSafetyTier::Read => read_cnt += 1,
                ToolSafetyTier::Write => write_cnt += 1,
                ToolSafetyTier::Guarded => guarded_cnt += 1,
            }
        }
        assert_eq!((read_cnt, write_cnt, guarded_cnt), (38, 17, 12));

        // Conditional rules:
        assert_eq!(
            classify_tool_safety("dream_run", &json!({"max_llm_calls": 0})).unwrap(),
            ToolSafetyTier::Write
        );
        assert_eq!(
            classify_tool_safety("dream_run", &json!({"max_llm_calls": 5})).unwrap(),
            ToolSafetyTier::Guarded
        );
        assert_eq!(
            classify_tool_safety("update_memory", &json!({"content": "updated text body"}))
                .unwrap(),
            ToolSafetyTier::Write
        );
        assert_eq!(
            classify_tool_safety("update_memory", &json!({"visibility": "shared"})).unwrap(),
            ToolSafetyTier::Guarded
        );
        assert_eq!(
            classify_tool_safety("update_memory", &json!({"set_agent_id": "FORGE"})).unwrap(),
            ToolSafetyTier::Guarded
        );
    }

    #[cfg(unix)]
    #[test]
    fn canonicalized_ingest_roots_allow_inside_and_block_symlink_escape() {
        let outer = TempDir::new().unwrap();
        let allowed = outer.path().join("allowed");
        let secret_dir = outer.path().join("secret");
        std::fs::create_dir_all(&allowed).unwrap();
        std::fs::create_dir_all(&secret_dir).unwrap();

        let legit_file = allowed.join("notes.md");
        std::fs::write(&legit_file, "hello world").unwrap();
        let secret_file = secret_dir.join("keys.txt");
        std::fs::write(&secret_file, "top secret").unwrap();
        let escape_link = allowed.join("escape.txt");
        std::os::unix::fs::symlink(&secret_file, &escape_link).unwrap();

        std::env::set_var("CEREBRO_RELAY_ALLOW_INGEST_ROOTS", &allowed);
        assert!(is_path_in_allowed_ingest_roots(
            legit_file.to_str().unwrap()
        ));
        assert!(
            !is_path_in_allowed_ingest_roots(escape_link.to_str().unwrap()),
            "symlink escaping allowed root must be blocked after canonicalize"
        );
        std::env::remove_var("CEREBRO_RELAY_ALLOW_INGEST_ROOTS");
    }

    #[tokio::test]
    async fn relay_readonly_exec_mode_blocks_mutations_and_performs_zero_db_writes() {
        let dir = TempDir::new().unwrap();
        let brain = Arc::new(
            CerebroCortex::new(Config {
                db_path: dir.path().join("ops_fw.db"),
                anthropic_key: None,
                embed_model: "".into(),
            })
            .await
            .unwrap(),
        );

        let stored = execute_tool(
            &brain,
            "remember",
            &json!({"content": "Rust SIMD VPDPBUSD kernel details for B0 firewall test", "agent_id": "FORGE"}),
            ExecMode::FullMcp,
        )
        .await
        .unwrap();
        let mem_id = stored["id"].as_str().unwrap().to_string();
        let audit_before = brain
            .storage
            .read()
            .await
            .sqlite
            .max_audit_id()
            .await
            .unwrap();

        // Non-Read tools rejected at kernel boundary:
        assert!(execute_tool(
            &brain,
            "remember",
            &json!({"content": "blocked write attempt"}),
            ExecMode::RelayReadOnly
        )
        .await
        .is_err());
        assert!(execute_tool(
            &brain,
            "delete_memory",
            &json!({"memory_id": mem_id}),
            ExecMode::RelayReadOnly
        )
        .await
        .is_err());

        // Read-only recall succeeds without incrementing `access_count` or writing `audit_log`:
        let hits = execute_tool(
            &brain,
            "recall",
            &json!({"query": "VPDPBUSD kernel", "agent_id": "FORGE"}),
            ExecMode::RelayReadOnly,
        )
        .await
        .unwrap();
        assert_eq!(hits.as_array().unwrap().len(), 1);

        let fetched = execute_tool(
            &brain,
            "get_memory",
            &json!({"memory_id": mem_id, "agent_id": "FORGE"}),
            ExecMode::RelayReadOnly,
        )
        .await
        .unwrap();
        assert_eq!(fetched["access_count"].as_u64(), Some(0));

        let audit_after = brain
            .storage
            .read()
            .await
            .sqlite
            .max_audit_id()
            .await
            .unwrap();
        assert_eq!(audit_before, audit_after);
    }
}
