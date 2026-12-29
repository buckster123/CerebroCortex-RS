use std::sync::Arc;

use cerebro::{
    ops::{self, ExecMode},
    relay::{execute_relay, RelayRequest, SlmVerb},
    CerebroCortex,
};
#[cfg(test)]
use cerebro::{
    ops::{audit_action, audit_details, audit_memory_id, coerce_str_list, normalize_priority},
    types::{AgentId, MemoryId, Visibility, VisibilityScope},
};
use serde_json::{json, Value};

use crate::tools;

#[cfg(test)]
mod tests;

/// Exposed MCP tool surface profile (`CHARTER.md` `D3` & `D20`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum McpProfile {
    /// Default canonical 67-tool MCP surface (`D3`).
    #[default]
    Full,
    /// Compact 3-verb SLM relay (`cerebro_ask`, `cerebro_save`, `cerebro_act`, `~210` schema tokens).
    Slm,
}

impl McpProfile {
    pub fn parse(raw: &str) -> anyhow::Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "full" | "default" | "67" => Ok(Self::Full),
            "slm" | "relay" | "lite" | "3" => Ok(Self::Slm),
            other => anyhow::bail!("invalid MCP profile '{other}' (expected full|slm)"),
        }
    }
}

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

/// Route one parsed JSON-RPC frame under default `McpProfile::Full`.
#[cfg(test)]
pub async fn handle_frame(
    initialized: &mut bool,
    msg: Value,
    brain: Arc<CerebroCortex>,
) -> Option<Value> {
    handle_frame_with_profile(initialized, msg, brain, McpProfile::Full).await
}

/// Route one parsed JSON-RPC frame through the MCP session state machine for `profile`.
pub async fn handle_frame_with_profile(
    initialized: &mut bool,
    msg: Value,
    brain: Arc<CerebroCortex>,
    profile: McpProfile,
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
        "tools/list" => tools_list_with_profile(&msg, profile),
        "tools/call" => dispatch_tool_with_profile(msg, brain, profile).await,
        _ => method_not_found(&msg),
    };
    Some(resp)
}

#[cfg(test)]
pub fn tools_list(req: &Value) -> Value {
    tools_list_with_profile(req, McpProfile::Full)
}

pub fn tools_list_with_profile(req: &Value, profile: McpProfile) -> Value {
    let schemas = match profile {
        McpProfile::Full => tools::all_tool_schemas(),
        McpProfile::Slm => tools::slm_tool_schemas(),
    };
    json!({
        "jsonrpc": "2.0",
        "id": req["id"],
        "result": { "tools": schemas }
    })
}

#[cfg(test)]
pub async fn dispatch_tool(msg: Value, brain: Arc<CerebroCortex>) -> Value {
    dispatch_tool_with_profile(msg, brain, McpProfile::Full).await
}

pub async fn dispatch_tool_with_profile(
    msg: Value,
    brain: Arc<CerebroCortex>,
    profile: McpProfile,
) -> Value {
    let id = msg["id"].clone();

    // C-RS-002: per-call panic isolation on a dedicated Tokio task.
    let handle = tokio::spawn(async move {
        let params = &msg["params"];
        let name = params["name"].as_str().unwrap_or("").to_string();
        let args = params["arguments"].clone();

        #[cfg(test)]
        if name == "__panic_test__" {
            panic!("intentional test panic");
        }

        match profile {
            McpProfile::Full => ops::execute_tool(&brain, &name, &args, ExecMode::FullMcp).await,
            McpProfile::Slm => dispatch_slm_verb(&name, &args, &brain).await,
        }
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

async fn dispatch_slm_verb(
    name: &str,
    args: &Value,
    brain: &Arc<CerebroCortex>,
) -> anyhow::Result<Value> {
    let req = match name {
        "cerebro_ask" => RelayRequest {
            verb: SlmVerb::Ask,
            input: args["question"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("question is required"))?
                .to_string(),
            steps: None,
            hint: None,
            detail: args["detail"].as_str().map(str::to_string),
            session_id: args["session_id"].as_str().map(str::to_string),
            agent_id: args["agent_id"].as_str().map(str::to_string),
            confirm: false,
            confirm_id: None,
        },
        "cerebro_save" => RelayRequest {
            verb: SlmVerb::Save,
            input: args["note"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("note is required"))?
                .to_string(),
            steps: None,
            hint: args["hint"].as_str().map(str::to_string),
            detail: None,
            session_id: args["session_id"].as_str().map(str::to_string),
            agent_id: args["agent_id"].as_str().map(str::to_string),
            confirm: false,
            confirm_id: None,
        },
        "cerebro_act" => {
            let steps_opt: Option<Vec<String>> = args
                .get("steps")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                })
                .filter(|v| !v.is_empty());
            let mut instr = args["instruction"]
                .as_str()
                .unwrap_or("")
                .trim()
                .to_string();
            if instr.is_empty() {
                if let Some(ref st) = steps_opt {
                    instr = st.join("; then ");
                }
            }
            RelayRequest {
                verb: SlmVerb::Act,
                input: instr,
                steps: steps_opt,
                hint: None,
                detail: None,
                session_id: args["session_id"].as_str().map(str::to_string),
                agent_id: args["agent_id"].as_str().map(str::to_string),
                confirm: args["confirm"].as_bool().unwrap_or(false),
                confirm_id: args["confirm_id"].as_str().map(str::to_string),
            }
        }
        other => {
            anyhow::bail!("tool not implemented in --profile=slm: {other} (available: cerebro_ask, cerebro_save, cerebro_act)")
        }
    };

    let resp = execute_relay(brain, req).await?;
    Ok(serde_json::to_value(&resp)?)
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

#[cfg(test)]
fn norm_tag(t: &str) -> String {
    cerebro::engines::ProceduralEngine::norm_tag(t)
}

#[cfg(test)]
#[allow(dead_code)]
fn parse_visibility(args: &Value) -> anyhow::Result<Option<Visibility>> {
    ops::parse_visibility(args)
}

#[cfg(test)]
mod slm_profile_tests {
    use super::*;
    use cerebro::config::Config;
    use tempfile::TempDir;

    async fn make_test_brain() -> (Arc<CerebroCortex>, TempDir) {
        let dir = TempDir::new().unwrap();
        let brain = Arc::new(
            CerebroCortex::new(Config {
                db_path: dir.path().join("slm_test.db"),
                anthropic_key: None,
                embed_model: "".into(),
            })
            .await
            .unwrap(),
        );
        (brain, dir)
    }

    #[test]
    fn canonical_tool_names_align_and_slm_catalog_is_compact() {
        assert_eq!(tools::TOOL_NAMES, &cerebro::ops::ALL_67_TOOL_NAMES);
        let full = tools::all_tool_schemas();
        let slm = tools::slm_tool_schemas();
        assert_eq!(full.len(), 67);
        assert_eq!(slm.len(), 3);
        let names: Vec<&str> = slm.iter().filter_map(|v| v["name"].as_str()).collect();
        assert_eq!(names, vec!["cerebro_ask", "cerebro_save", "cerebro_act"]);

        let full_bytes = serde_json::to_string(&full).unwrap().len();
        let slm_bytes = serde_json::to_string(&slm).unwrap().len();
        assert!(
            slm_bytes * 10 < full_bytes,
            "expected >90% schema reduction: slm={slm_bytes}B vs full={full_bytes}B"
        );
    }

    #[tokio::test]
    async fn slm_profile_coreference_scope_isolation_and_tamper_proof_confirm_binding() {
        let (brain, _dir) = make_test_brain().await;

        let call_slm = |name: &str, args: Value| {
            let b = Arc::clone(&brain);
            let req = json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": { "name": name, "arguments": args }
            });
            async move { dispatch_tool_with_profile(req, b, McpProfile::Slm).await }
        };
        let parse_ok = |resp: &Value| -> Value {
            serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
        };

        // 0. Raw 67-tool names are rejected under `--profile=slm`:
        let raw_call = call_slm("remember", json!({"content": "should fail in slm"})).await;
        assert_eq!(raw_call["error"]["code"].as_i64(), Some(-32601));

        // 1. Seed a target memory, recall it (`$RECALL_0`), then save a second note (`$LAST_SAVED`):
        let seed1 = parse_ok(
            &call_slm(
                "cerebro_save",
                json!({
                    "note": "CubeCL CUDA requires pinning llvm-sys to 231.0.1 in Cargo.lock",
                    "session_id": "s1",
                    "agent_id": "FORGE"
                }),
            )
            .await,
        );
        let id1 = seed1["citations"][0]["id"].as_str().unwrap().to_string();

        let ask_resp = parse_ok(
            &call_slm(
                "cerebro_ask",
                json!({
                    "question": "llvm-sys Cargo.lock CubeCL CUDA",
                    "session_id": "s1",
                    "agent_id": "FORGE"
                }),
            )
            .await,
        );
        assert_eq!(ask_resp["status"].as_str(), Some("ok"));
        assert_eq!(ask_resp["citations"][0]["id"].as_str(), Some(id1.as_str()));

        let seed2 = parse_ok(
            &call_slm(
                "cerebro_save",
                json!({
                    "note": "Blackwell RTX 5090 sm_120 CUDA PTX parity verified at 0.999997 cosine",
                    "session_id": "s1",
                    "agent_id": "FORGE"
                }),
            )
            .await,
        );
        let id2 = seed2["citations"][0]["id"].as_str().unwrap().to_string();

        // 2. Cross-agent isolation: `CASTOR` sharing `session_id = "s1"` cannot read `FORGE`'s `$LAST_SAVED`!
        let castor_leak = call_slm(
            "cerebro_act",
            json!({
                "instruction": "delete what I just saved",
                "session_id": "s1",
                "agent_id": "CASTOR"
            }),
        )
        .await;
        assert!(
            castor_leak.get("error").is_some(),
            "CASTOR must not see FORGE's $LAST_SAVED register: {castor_leak}"
        );

        // 3. `FORGE` links `$RECALL_0` -> `$LAST_SAVED` as Causal via natural language:
        let link_resp = parse_ok(
            &call_slm(
                "cerebro_act",
                json!({
                    "instruction": "link the first result as causal to what I just saved",
                    "session_id": "s1",
                    "agent_id": "FORGE"
                }),
            )
            .await,
        );
        assert_eq!(link_resp["status"].as_str(), Some("ok"));
        assert_eq!(
            link_resp["ops_executed"][0]["tool"].as_str(),
            Some("associate")
        );

        // 4. Tamper-proof `PendingGuardedPlan`: unpreviewed `confirm=true` MUST fail closed!
        let unpreviewed_confirm = call_slm(
            "cerebro_act",
            json!({
                "instruction": "purge all deleted memories",
                "confirm": true,
                "session_id": "s1",
                "agent_id": "FORGE"
            }),
        )
        .await;
        assert!(
            unpreviewed_confirm.get("error").is_some(),
            "blanket confirm=true without prior PendingGuardedPlan must be rejected"
        );

        // 5. Preview guarded `delete_memory` (`confirm=false`), verify memory stays alive:
        let preview = parse_ok(
            &call_slm(
                "cerebro_act",
                json!({
                    "instruction": "delete what I just saved",
                    "confirm": false,
                    "session_id": "s1",
                    "agent_id": "FORGE"
                }),
            )
            .await,
        );
        assert_eq!(preview["status"].as_str(), Some("confirm_required"));
        let confirm_id = preview["pending_confirmation"]["confirm_id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(confirm_id.len(), 6);

        // Wrong `confirm_id` fails closed and preserves `pending_guarded`:
        let wrong_id = call_slm(
            "cerebro_act",
            json!({
                "instruction": "confirm",
                "confirm": true,
                "confirm_id": "000000",
                "session_id": "s1",
                "agent_id": "FORGE"
            }),
        )
        .await;
        assert!(wrong_id.get("error").is_some());

        // Even if turn-2 text drifts ("purge all deleted"), `confirm=true` with `confirm_id`
        // executes ONLY the previewed `delete_memory(id2)` plan!
        let confirmed = parse_ok(
            &call_slm(
                "cerebro_act",
                json!({
                    "instruction": "purge all deleted",
                    "confirm": true,
                    "confirm_id": confirm_id,
                    "session_id": "s1",
                    "agent_id": "FORGE"
                }),
            )
            .await,
        );
        assert_eq!(confirmed["status"].as_str(), Some("ok"));
        assert_eq!(
            confirmed["ops_executed"][0]["tool"].as_str(),
            Some("delete_memory")
        );

        // Verify `id2` is now soft-deleted while `id1` remains intact:
        let scope = VisibilityScope::for_agent(AgentId("FORGE".into()));
        let s = brain.storage.read().await;
        assert!(s
            .sqlite
            .get_memory(&MemoryId(id2), &scope)
            .await
            .unwrap()
            .is_none());
        assert!(s
            .sqlite
            .get_memory(&MemoryId(id1.clone()), &scope)
            .await
            .unwrap()
            .is_some());
        drop(s);

        // 4. D22 Slice E3: Multi-op `cerebro_act` `steps` array enforces Two-Phase Atomic
        //    `Compile-All -> Guard-Check-All -> Execute-All` (Step 0 must NOT write on preview
        //    when Step 1 touches `delete_memory`!):
        let filt = cerebro::storage::sqlite::ListFilter {
            memory_type: None,
            limit: 100,
            offset: 0,
            include_deleted: false,
            since: None,
        };
        let count_pre = brain
            .storage
            .read()
            .await
            .sqlite
            .list_memories_scoped(&scope, &filt)
            .await
            .unwrap()
            .len();
        let multi_preview = parse_ok(
            &call_slm(
                "cerebro_act",
                json!({
                    "steps": [
                        "Store a procedural rule that CubeCL LLVM stays pinned to 231.0.1",
                        "Delete memory $RECALL_0"
                    ],
                    "session_id": "s1",
                    "agent_id": "FORGE"
                }),
            )
            .await,
        );
        assert_eq!(multi_preview["status"].as_str(), Some("confirm_required"));
        let count_post_preview = brain
            .storage
            .read()
            .await
            .sqlite
            .list_memories_scoped(&scope, &filt)
            .await
            .unwrap()
            .len();
        assert_eq!(
            count_pre, count_post_preview,
            "Step 0 must not execute when Step 1 requires confirmation"
        );
    }
}
