use std::sync::Arc;

use cerebro::{
    models::MemoryNode,
    types::{AgentId, LinkType, MemoryType, Visibility, VisibilityScope},
    CerebroCortex,
};
use serde_json::{json, Value};

use crate::tools;

mod cognitive_ops;
mod memory_ops;

#[cfg(test)]
mod tests;

pub fn handle_initialize(req: &Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req["id"],
        "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": { "tools": {} },
            "serverInfo": {
                "name": "cerebro-mcp",
                "version": env!("CARGO_PKG_VERSION")
            }
        }
    })
}

pub fn handle_ping(req: &Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req["id"],
        "result": {}
    })
}

pub fn invalid_request(id: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": -32600, "message": "Invalid Request" }
    })
}

/// Route one parsed JSON-RPC frame through the MCP session state machine.
pub async fn handle_frame(
    initialized: &mut bool,
    msg: Value,
    brain: Arc<CerebroCortex>,
) -> Option<Value> {
    let Some(obj) = msg.as_object() else {
        return Some(invalid_request(Value::Null));
    };

    let has_id = obj.contains_key("id");
    let method_opt = obj.get("method").and_then(Value::as_str);

    if !has_id || method_opt.is_some_and(|m| m.starts_with("notifications/")) {
        return None;
    }

    let Some(method) = method_opt else {
        return Some(invalid_request(
            obj.get("id").cloned().unwrap_or(Value::Null),
        ));
    };

    let resp = match method {
        "initialize" => {
            *initialized = true;
            handle_initialize(&msg)
        }
        "ping" => handle_ping(&msg),
        _ if !*initialized => {
            tracing::warn!("pre-initialize request rejected: {:?}", method);
            method_not_found(&msg)
        }
        "tools/list" => tools_list(&msg),
        "tools/call" => dispatch_tool(msg, brain).await,
        _ => method_not_found(&msg),
    };
    Some(resp)
}

pub fn tools_list(req: &Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req["id"],
        "result": { "tools": tools::all_tool_schemas() }
    })
}

pub async fn dispatch_tool(msg: Value, brain: Arc<CerebroCortex>) -> Value {
    let id = msg["id"].clone();

    // C-RS-002: per-call panic isolation on a dedicated Tokio task.
    let handle = tokio::spawn(async move {
        let params = &msg["params"];
        let name = params["name"].as_str().unwrap_or("").to_string();
        let args = params["arguments"].clone();
        let result = route(&name, &args, Arc::clone(&brain)).await;
        if let (Ok(v), Some(action)) = (&result, audit_action(&name, &args)) {
            let agent = args["agent_id"].as_str().filter(|s| !s.is_empty());
            let mid = audit_memory_id(&args, v);
            let details = audit_details(&args);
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
        result
    });

    match handle.await {
        Ok(Ok(v)) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "content": [{ "type": "text", "text": v.to_string() }] }
        }),
        Ok(Err(e)) => {
            let msg = e.to_string();
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": error_code(&msg), "message": msg }
            })
        }
        Err(join_err) => {
            tracing::error!("tool handler panicked: {join_err}");
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32603, "message": "internal error: tool handler panicked" }
            })
        }
    }
}

pub(super) fn audit_action(name: &str, args: &Value) -> Option<&'static str> {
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

pub(super) fn audit_memory_id(args: &Value, result: &Value) -> Option<String> {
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

pub(super) fn audit_details(args: &Value) -> Option<String> {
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

pub(super) fn parse_salience_opt(args: &Value) -> anyhow::Result<Option<f32>> {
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

/// Strictly validate an optional `memory_type` string (`M-14`).
pub(super) fn parse_memory_type_opt(args: &Value) -> anyhow::Result<Option<MemoryType>> {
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
    serde_json::from_value::<MemoryType>(Value::String(trimmed.to_ascii_lowercase())).map(Some).map_err(|_| {
        anyhow::anyhow!(
            "invalid memory_type '{trimmed}' (expected episodic|semantic|procedural|affective|prospective|schematic)"
        )
    })
}

/// Strictly validate an optional `link_type` string (`M-14`).
pub(super) fn parse_link_type(args: &Value) -> anyhow::Result<LinkType> {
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

pub(super) fn error_code(message: &str) -> i64 {
    let m = message.to_ascii_lowercase();
    if m.contains("not implemented") {
        -32601
    } else if m.contains("required")
        || m.contains("invalid salience")
        || m.contains("invalid memory_type")
        || m.contains("invalid link_type")
        || m.contains("unknown visibility")
    {
        -32602
    } else {
        -32603
    }
}

pub fn method_not_found(req: &Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req["id"],
        "error": { "code": -32601, "message": "method not found" }
    })
}

pub fn parse_error() -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": Value::Null,
        "error": { "code": -32700, "message": "Parse error" }
    })
}

// ---------------------------------------------------------------------------
// Wire view — compact agent-facing render of a `MemoryNode`
// ---------------------------------------------------------------------------

pub(super) fn wire_node(n: &MemoryNode) -> Value {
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

pub(super) fn wire_nodes(nodes: &[MemoryNode]) -> Value {
    Value::Array(nodes.iter().map(wire_node).collect())
}

const SUMMARY_HEAD_CHARS: usize = 200;

pub(super) fn wire_summary(n: &MemoryNode) -> Value {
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

pub(super) fn wire_summaries(nodes: &[MemoryNode]) -> Value {
    Value::Array(nodes.iter().map(wire_summary).collect())
}

pub(super) fn round2(x: f32) -> f64 {
    (f64::from(x) * 100.0).round() / 100.0
}

pub(super) fn round3(x: f32) -> f64 {
    (f64::from(x) * 1000.0).round() / 1000.0
}

fn wire_time(t: &chrono::DateTime<chrono::Utc>) -> String {
    t.format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

pub(super) fn coerce_str_list(v: &Value) -> Vec<String> {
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

pub(super) fn agent_scope(args: &Value) -> VisibilityScope {
    match args["agent_id"].as_str() {
        Some(id) if !id.is_empty() => VisibilityScope::for_agent(AgentId(id.to_string())),
        _ => VisibilityScope::global(),
    }
}

pub(super) fn parse_visibility(args: &Value) -> anyhow::Result<Option<Visibility>> {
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

pub(super) fn normalize_priority(p: &str) -> String {
    p.to_uppercase()
}

#[cfg(test)]
fn norm_tag(t: &str) -> String {
    cerebro::engines::ProceduralEngine::norm_tag(t)
}

async fn route(name: &str, args: &Value, brain: Arc<CerebroCortex>) -> anyhow::Result<Value> {
    if let Some(res) = memory_ops::try_route(name, args, &brain).await {
        return res;
    }
    if let Some(res) = cognitive_ops::try_route(name, args, &brain).await {
        return res;
    }
    #[cfg(test)]
    if name == "__panic_test__" {
        panic!("intentional test panic");
    }
    Err(anyhow::anyhow!("tool not implemented: {name}"))
}
