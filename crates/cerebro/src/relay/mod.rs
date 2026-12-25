//! Onboard SLM Relay Engine (`cerebro_ask`, `cerebro_save`, `cerebro_act`, `Slice B0`, `CHARTER.md` `D20`).
//!
//! Coordinates:
//! 1. Intent & slot planning (`RuleLite` baseline in `B0` / Nano tier, upgraded in `B1` with
//!    `WernickeRouter` `1.5M` and in `B2` with `BrocaFidDecoder` `32M` FiD + `PlanFsmState`).
//! 2. Symbolic coreference register resolution (`$LAST_SAVED`, `$RECALL_0..7`, `$ACTIVE_EPISODE`, `$INTENT_0..3`)
//!    isolated per `(VisibilityScope, session_id)`.
//! 3. 3-tier Blast-Radius Firewall (`Read | Write | Guarded`) + tamper-proof `PendingGuardedPlan`
//!    `confirm_id` binding (`MSG-034` #1 & #2).
//! 4. Concise MMR extractive / telemetry synthesis (`extractive.rs`).

pub mod bytecode;
pub mod extractive;
pub mod session;

use std::{sync::Arc, time::Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{
    ops::{classify_tool_safety, execute_tool, ExecMode, ToolSafetyTier},
    types::{AgentId, MemoryId, VisibilityScope},
    CerebroCortex,
};

pub use bytecode::{BytecodePlan, PlannedOp, SlmVerb};
pub use extractive::{synthesize_mmr_from_recall_array, CitationChip};
pub use session::{PendingConfirmationView, PendingGuardedPlan, RelaySession, RelaySessionStore};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelayRequest {
    pub verb: SlmVerb,
    pub input: String,
    pub hint: Option<String>,
    pub detail: Option<String>,
    pub session_id: Option<String>,
    pub agent_id: Option<String>,
    #[serde(default)]
    pub confirm: bool,
    pub confirm_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpExecutionTrace {
    pub tool: String,
    pub tier: ToolSafetyTier,
    pub duration_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelayResponse {
    pub status: String,
    pub engine: String,
    pub answer: String,
    pub citations: Vec<CitationChip>,
    pub ops_executed: Vec<OpExecutionTrace>,
    pub pending_confirmation: Option<PendingConfirmationView>,
    pub latency_ms: f64,
}

fn scope_for_agent(agent_id: Option<&str>) -> VisibilityScope {
    match agent_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(id) => VisibilityScope::for_agent(AgentId(id.to_string())),
        None => VisibilityScope::global(),
    }
}

fn stamp_agent_id(args: &mut Value, agent_id: Option<&str>) {
    if let Some(aid) = agent_id.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(obj) = args.as_object_mut() {
            obj.entry("agent_id".to_string())
                .or_insert_with(|| Value::String(aid.to_string()));
        }
    }
}

/// Execute a high-level `cerebro_ask`, `cerebro_save`, or `cerebro_act` request against `brain`.
pub async fn execute_relay(
    brain: &Arc<CerebroCortex>,
    req: RelayRequest,
) -> anyhow::Result<RelayResponse> {
    let t0 = Instant::now();
    let trimmed_input = req.input.trim();
    let scope = scope_for_agent(req.agent_id.as_deref());
    let sid = req.session_id.as_deref();

    // 1. Handle explicit cancellation or tamper-proof `confirm: true` on `SlmVerb::Act` (`MSG-034` #1).
    if req.verb == SlmVerb::Act {
        let low = trimmed_input.to_ascii_lowercase();
        if !req.confirm
            && matches!(
                low.as_str(),
                "cancel" | "abort" | "cancel pending" | "nevermind"
            )
        {
            let cancelled = brain.relay_sessions.with_session_mut(&scope, sid, |s| {
                s.pending_guarded.take().map(|p| p.confirm_id)
            });
            let msg = match cancelled {
                Some(cid) => format!("Cancelled pending guarded operation ({cid})."),
                None => "No pending guarded operation to cancel.".to_string(),
            };
            return Ok(RelayResponse {
                status: "ok".to_string(),
                engine: "rule_lite".to_string(),
                answer: msg,
                citations: Vec::new(),
                ops_executed: Vec::new(),
                pending_confirmation: None,
                latency_ms: elapsed_ms(t0),
            });
        }

        if req.confirm {
            let pending = brain.relay_sessions.with_session_mut(&scope, sid, |s| {
                let Some(ref p) = s.pending_guarded else {
                    return Err(anyhow::anyhow!(
                        "confirm=true rejected: no pending guarded operation was previewed in session '{}' (preview with confirm=false first)",
                        s.session_id
                    ));
                };
                if let Some(ref want_id) = req.confirm_id.as_deref().map(str::trim).filter(|x| !x.is_empty()) {
                    if !p.confirm_id.eq_ignore_ascii_case(want_id) {
                        return Err(anyhow::anyhow!(
                            "confirm_id mismatch: expected '{}', got '{want_id}'",
                            p.confirm_id
                        ));
                    }
                }
                Ok(s.pending_guarded.take().expect("checked above"))
            })?;

            return run_resolved_plan(
                brain,
                &scope,
                sid,
                req.agent_id.as_deref(),
                SlmVerb::Act,
                req.detail.as_deref(),
                trimmed_input,
                pending.plan,
                ExecMode::RelayMutate {
                    allow_guarded: true,
                },
                t0,
            )
            .await;
        }
    }

    if trimmed_input.is_empty() {
        anyhow::bail!("relay input must not be empty");
    }

    // 2. Snapshot current session registers & compile plan.
    let session_snap = brain.relay_sessions.snapshot(&scope, sid);
    let raw_plan = plan_rule_lite(
        req.verb,
        trimmed_input,
        req.hint.as_deref(),
        req.agent_id.as_deref(),
        &session_snap,
    )?;
    let mut resolved_plan = raw_plan.resolve_registers(&session_snap)?;
    for op in &mut resolved_plan.ops {
        stamp_agent_id(&mut op.args, req.agent_id.as_deref());
    }

    // 3. Enforce verb-level firewall & check for `Guarded` dry-run preview wall.
    match req.verb {
        SlmVerb::Ask => {
            for op in &resolved_plan.ops {
                let tier = classify_tool_safety(&op.tool, &op.args)?;
                if tier != ToolSafetyTier::Read {
                    anyhow::bail!(
                        "cerebro_ask firewall: planned tool '{}' ({tier:?}) is not read-only",
                        op.tool
                    );
                }
            }
            run_resolved_plan(
                brain,
                &scope,
                sid,
                req.agent_id.as_deref(),
                SlmVerb::Ask,
                req.detail.as_deref(),
                trimmed_input,
                resolved_plan,
                ExecMode::RelayReadOnly,
                t0,
            )
            .await
        }
        SlmVerb::Save => {
            for op in &resolved_plan.ops {
                let tier = classify_tool_safety(&op.tool, &op.args)?;
                if tier == ToolSafetyTier::Guarded {
                    anyhow::bail!(
                        "cerebro_save firewall: guarded operation '{}' must be invoked via cerebro_act with confirmation",
                        op.tool
                    );
                }
            }
            run_resolved_plan(
                brain,
                &scope,
                sid,
                req.agent_id.as_deref(),
                SlmVerb::Save,
                req.detail.as_deref(),
                trimmed_input,
                resolved_plan,
                ExecMode::RelayMutate {
                    allow_guarded: false,
                },
                t0,
            )
            .await
        }
        SlmVerb::Act => {
            let mut guarded_descriptions = Vec::new();
            for op in &resolved_plan.ops {
                if classify_tool_safety(&op.tool, &op.args)? == ToolSafetyTier::Guarded {
                    guarded_descriptions.push(format!("{}({})", op.tool, op.args));
                }
            }

            if !guarded_descriptions.is_empty() {
                let preview_summary = format!(
                    "Guarded operation requires confirmation: {}",
                    guarded_descriptions.join(" -> ")
                );
                let pending =
                    PendingGuardedPlan::new(resolved_plan.clone(), preview_summary.clone());
                let wire = pending.to_wire();
                brain.relay_sessions.with_session_mut(&scope, sid, |s| {
                    s.pending_guarded = Some(pending);
                });
                return Ok(RelayResponse {
                    status: "confirm_required".to_string(),
                    engine: resolved_plan.engine,
                    answer: format!(
                        "{preview_summary} — re-call cerebro_act with confirm=true (confirm_id={}) to execute.",
                        wire.confirm_id
                    ),
                    citations: Vec::new(),
                    ops_executed: Vec::new(),
                    pending_confirmation: Some(wire),
                    latency_ms: elapsed_ms(t0),
                });
            }

            run_resolved_plan(
                brain,
                &scope,
                sid,
                req.agent_id.as_deref(),
                SlmVerb::Act,
                req.detail.as_deref(),
                trimmed_input,
                resolved_plan,
                ExecMode::RelayMutate {
                    allow_guarded: false,
                },
                t0,
            )
            .await
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_resolved_plan(
    brain: &Arc<CerebroCortex>,
    scope: &VisibilityScope,
    session_id: Option<&str>,
    _agent_id: Option<&str>,
    verb: SlmVerb,
    _detail: Option<&str>,
    raw_input: &str,
    plan: BytecodePlan,
    mode: ExecMode,
    t0: Instant,
) -> anyhow::Result<RelayResponse> {
    let mut traces = Vec::with_capacity(plan.ops.len());
    let mut last_output = Value::Null;
    let mut citations = Vec::new();
    let mut answer_parts = Vec::new();

    let mut new_recalled: Vec<MemoryId> = Vec::new();
    let mut new_saved: Option<MemoryId> = None;
    let mut new_active_ep: Option<Option<String>> = None;
    let mut new_intentions: Vec<MemoryId> = Vec::new();

    for op in &plan.ops {
        let tier = classify_tool_safety(&op.tool, &op.args)?;
        let op_t0 = Instant::now();
        let out = execute_tool(brain, &op.tool, &op.args, mode).await?;
        let dur = elapsed_ms(op_t0);
        traces.push(OpExecutionTrace {
            tool: op.tool.clone(),
            tier,
            duration_ms: dur,
        });

        // Harvest coreference registers & format output per operation:
        match op.tool.as_str() {
            "recall" | "memory_search" | "session_recall" => {
                let items = out.as_array().map(Vec::as_slice).unwrap_or(&[]);
                for item in items {
                    if let Some(id) = item["memory"]["id"].as_str() {
                        new_recalled.push(MemoryId(id.to_string()));
                    }
                }
                let (digest, cites) = synthesize_mmr_from_recall_array(raw_input, items, 4, 0.70);
                citations = cites;
                answer_parts.push(digest);
            }
            "remember" | "memory_store" | "session_save" => {
                if let Some(id) = out["id"].as_str() {
                    new_saved = Some(MemoryId(id.to_string()));
                    let mtype = out["memory_type"].as_str().unwrap_or("episodic");
                    let layer = out["layer"].as_str().unwrap_or("working");
                    let sal = out["salience"].as_f64().unwrap_or(0.5);
                    let preview = out["content"]
                        .as_str()
                        .unwrap_or("")
                        .chars()
                        .take(100)
                        .collect();
                    citations.push(CitationChip {
                        id: id.to_string(),
                        memory_type: mtype.to_string(),
                        layer: layer.to_string(),
                        score: sal,
                        preview,
                    });
                    answer_parts.push(format!(
                        "Saved {mtype} memory `[#{}]` (layer={layer}, salience={sal:.2}).",
                        &id[..id.len().min(8)]
                    ));
                }
            }
            "store_intention" | "store_procedure" | "create_schema" => {
                if let Some(id) = out["id"].as_str() {
                    let mid = MemoryId(id.to_string());
                    new_saved = Some(mid.clone());
                    if op.tool == "store_intention" {
                        new_intentions.push(mid);
                    }
                    answer_parts.push(format!(
                        "{} succeeded (`[#{}]`).",
                        op.tool,
                        &id[..id.len().min(8)]
                    ));
                }
            }
            "list_intentions" => {
                if let Some(arr) = out.as_array() {
                    for item in arr {
                        if let Some(id) = item["id"].as_str() {
                            new_intentions.push(MemoryId(id.to_string()));
                        }
                    }
                }
                answer_parts.push(extractive::summarize_tool_output(&op.tool, &out));
            }
            "episode_start" => {
                if let Some(ep) = out["episode_id"].as_str() {
                    new_active_ep = Some(Some(ep.to_string()));
                    answer_parts.push(format!("Started episode `{ep}`."));
                }
            }
            "episode_end" => {
                let ep = out["episode_id"].as_str().unwrap_or("");
                new_active_ep = Some(None);
                answer_parts.push(format!("Ended episode `{ep}`."));
            }
            "associate" => {
                answer_parts.push("Linked memories in associative graph.".to_string());
            }
            "delete_memory" => {
                let del = out["deleted"].as_bool().unwrap_or(false);
                answer_parts.push(format!("Soft-deleted memory (deleted={del})."));
            }
            _ => {
                answer_parts.push(extractive::summarize_tool_output(&op.tool, &out));
            }
        }
        last_output = out;
    }

    let status = if verb == SlmVerb::Ask
        && citations.is_empty()
        && last_output.as_array().is_some_and(Vec::is_empty)
    {
        "abstain"
    } else {
        "ok"
    };
    let answer = answer_parts.join("\n");

    brain
        .relay_sessions
        .with_session_mut(scope, session_id, |s| {
            if !new_recalled.is_empty() {
                s.record_recalled(new_recalled);
            }
            if let Some(saved) = new_saved {
                s.record_saved(saved);
            }
            if let Some(ep_state) = new_active_ep {
                s.active_episode = ep_state;
            }
            if !new_intentions.is_empty() {
                s.record_intentions(new_intentions);
            }
            s.push_turn_summary(&answer);
        });

    Ok(RelayResponse {
        status: status.to_string(),
        engine: plan.engine,
        answer,
        citations,
        ops_executed: traces,
        pending_confirmation: None,
        latency_ms: elapsed_ms(t0),
    })
}

fn elapsed_ms(t0: Instant) -> f64 {
    ((t0.elapsed().as_secs_f64() * 1000.0) * 100.0).round() / 100.0
}

// ---------------------------------------------------------------------------
// Deterministic Rule-Lite / Nano-Tier Reflex Planner (`D4` & `D20` §5)
// ---------------------------------------------------------------------------

fn plan_rule_lite(
    verb: SlmVerb,
    input: &str,
    hint: Option<&str>,
    agent_id: Option<&str>,
    session: &RelaySession,
) -> anyhow::Result<BytecodePlan> {
    let low = input.to_ascii_lowercase();
    match verb {
        SlmVerb::Ask => plan_ask_rule_lite(input, &low, agent_id, session),
        SlmVerb::Save => plan_save_rule_lite(input, &low, hint, agent_id),
        SlmVerb::Act => plan_act_rule_lite(input, &low, agent_id, session),
    }
}

fn plan_ask_rule_lite(
    input: &str,
    low: &str,
    agent_id: Option<&str>,
    session: &RelaySession,
) -> anyhow::Result<BytecodePlan> {
    // Reject obvious disguised destructive/mutating commands on `cerebro_ask` or answer purely via Read:
    if contains_any(
        low,
        &[
            "cortex stats",
            "brain stats",
            "how many memories",
            "total memories",
            "topology stats",
            "platonic stats",
        ],
    ) {
        let mut args = json!({});
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "cortex_stats", args));
    }
    if contains_any(
        low,
        &[
            "memory health",
            "graph health",
            "isolated memories",
            "health check",
        ],
    ) {
        let mut args = json!({});
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "memory_health", args));
    }
    if contains_any(low, &["dream status", "last dream", "dream report"]) {
        return Ok(BytecodePlan::single("rule_lite", "dream_status", json!({})));
    }
    if contains_any(
        low,
        &[
            "open intentions",
            "list intentions",
            "pending goals",
            "my intentions",
            "what are my goals",
        ],
    ) {
        let mut args = json!({ "limit": 10 });
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "list_intentions", args));
    }
    if contains_any(low, &["list episodes", "recent episodes"]) {
        let mut args = json!({ "limit": 10 });
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "list_episodes", args));
    }
    if contains_any(low, &["neighbors of", "connected to", "linked to"]) {
        if let Some(target) = infer_single_entity_ref(input, low, session) {
            let mut args = json!({ "memory_id": target });
            stamp_agent_id(&mut args, agent_id);
            return Ok(BytecodePlan::single("rule_lite", "memory_neighbors", args));
        }
    }

    let mut args = json!({
        "query": input,
        "top_k": 5
    });
    stamp_agent_id(&mut args, agent_id);
    Ok(BytecodePlan::single("rule_lite", "recall", args))
}

fn plan_save_rule_lite(
    input: &str,
    low: &str,
    hint: Option<&str>,
    agent_id: Option<&str>,
) -> anyhow::Result<BytecodePlan> {
    let hint_low = hint.unwrap_or("").to_ascii_lowercase();
    let is_intention = hint_low.contains("intention")
        || hint_low.contains("goal")
        || hint_low.contains("todo")
        || low.starts_with("todo:")
        || low.starts_with("intention:")
        || low.starts_with("goal:")
        || low.starts_with("remind me to ");

    if is_intention {
        let clean = strip_leading_prefix(input, &["todo:", "intention:", "goal:", "remind me to "]);
        let mut args = json!({
            "content": ensure_min_content_len(clean),
        });
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "store_intention", args));
    }

    let is_procedure = hint_low.contains("procedure")
        || hint_low.contains("how-to")
        || hint_low.contains("skill")
        || low.starts_with("procedure:")
        || low.starts_with("how to ");
    if is_procedure {
        let clean = strip_leading_prefix(input, &["procedure:"]);
        let mut args = json!({
            "content": ensure_min_content_len(clean),
        });
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "store_procedure", args));
    }

    let inferred_type = if hint_low.contains("semantic") || low.starts_with("fact:") {
        Some("semantic")
    } else if hint_low.contains("affective") {
        Some("affective")
    } else if hint_low.contains("episodic") {
        Some("episodic")
    } else {
        None
    };

    let mut tags = Vec::new();
    for word in input.split_whitespace() {
        if let Some(tag) = word.strip_prefix('#') {
            let clean_tag = tag
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-' && c != ':');
            if !clean_tag.is_empty() {
                tags.push(clean_tag.to_string());
            }
        }
    }

    let mut args = json!({
        "content": ensure_min_content_len(input),
    });
    if let Some(mt) = inferred_type {
        args["memory_type"] = json!(mt);
    }
    if !tags.is_empty() {
        args["tags"] = json!(tags);
    }
    if hint_low.contains("private") {
        args["visibility"] = json!("private");
    }
    stamp_agent_id(&mut args, agent_id);
    Ok(BytecodePlan::single("rule_lite", "remember", args))
}

fn plan_act_rule_lite(
    input: &str,
    low: &str,
    agent_id: Option<&str>,
    session: &RelaySession,
) -> anyhow::Result<BytecodePlan> {
    // 1. Destructive / Guarded operations:
    if contains_any(low, &["purge all", "empty trash", "purge deleted"]) {
        let mut args = json!({});
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "purge_all_deleted", args));
    }
    if let Some(rest) = strip_command_head(input, low, &["delete tag ", "remove tag "]) {
        let tag = rest.trim().trim_matches(['"', '\'', '#']);
        let mut args = json!({ "tag": tag });
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "delete_tag", args));
    }
    if contains_any(low, &["delete ", "forget ", "remove memory", "trash "]) {
        let target = infer_single_entity_ref(input, low, session)
            .unwrap_or_else(|| "$LAST_SAVED".to_string());
        if low.starts_with("purge ") {
            let mut args = json!({ "memory_id": target });
            stamp_agent_id(&mut args, agent_id);
            return Ok(BytecodePlan::single("rule_lite", "purge_memory", args));
        }
        let mut args = json!({ "memory_id": target });
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "delete_memory", args));
    }

    // 2. Dream consolidation ($0 local vs paid LLM):
    if low.contains("dream") {
        let paid = contains_any(low, &["with llm", "full llm", "cloud dream", "paid"]);
        let max_llm = if paid { 20 } else { 0 };
        let mut args = json!({ "max_llm_calls": max_llm });
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "dream_run", args));
    }

    // 3. File ingestion:
    if let Some(rest) = strip_command_head(input, low, &["ingest file ", "ingest "]) {
        let file_path = rest
            .split_whitespace()
            .next()
            .unwrap_or("")
            .trim_matches(['"', '\'']);
        let mut args = json!({ "file_path": file_path });
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "ingest_file", args));
    }

    // 4. Episode lifecycle:
    if let Some(rest) = strip_command_head(input, low, &["start episode ", "begin episode "]) {
        let mut args = json!({ "title": rest.trim() });
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "episode_start", args));
    }
    if contains_any(low, &["end episode", "close episode", "finish episode"]) {
        let mut args = json!({ "episode_id": "$ACTIVE_EPISODE" });
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "episode_end", args));
    }
    if let Some(rest) = strip_command_head(input, low, &["add step ", "episode step "]) {
        let mut args = json!({
            "episode_id": "$ACTIVE_EPISODE",
            "description": rest.trim(),
        });
        if session.last_saved.is_some()
            && contains_any(low, &["last saved", "what i just saved", "$last_saved"])
        {
            args["memory_id"] = json!("$LAST_SAVED");
        }
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "episode_add_step", args));
    }

    // 5. Intention resolution:
    if contains_any(
        low,
        &[
            "resolve intention",
            "complete intention",
            "mark intention done",
            "finish intention",
        ],
    ) {
        let target =
            infer_single_entity_ref(input, low, session).unwrap_or_else(|| "$INTENT_0".to_string());
        let mut args = json!({ "memory_id": target });
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "resolve_intention", args));
    }

    // 6. Associative linking (`link X to Y` / coreference registers):
    if contains_any(low, &["link ", "associate ", "connect "]) {
        let (src, dst) = infer_pair_entity_refs(input, low, session)?;
        let link_type = infer_link_type(low);
        let mut args = json!({
            "source_id": src,
            "target_id": dst,
            "link_type": link_type,
            "weight": 0.75,
        });
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "associate", args));
    }

    // 7. Fallback to additive save if prefixed with `remember`/`save`, else read-only recall:
    if contains_any(low, &["remember ", "save ", "store "]) {
        let body = strip_leading_prefix(
            input,
            &[
                "remember that ",
                "remember ",
                "save note ",
                "save ",
                "store ",
            ],
        );
        return plan_save_rule_lite(body, &body.to_ascii_lowercase(), None, agent_id);
    }

    plan_ask_rule_lite(input, low, agent_id, session)
}

fn contains_any(hay: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| hay.contains(n))
}

fn strip_leading_prefix<'a>(input: &'a str, prefixes: &[&str]) -> &'a str {
    let low = input.to_ascii_lowercase();
    for p in prefixes {
        if low.starts_with(p) {
            return input[p.len()..].trim();
        }
    }
    input.trim()
}

fn strip_command_head<'a>(input: &'a str, low: &str, heads: &[&str]) -> Option<&'a str> {
    for h in heads {
        if low.starts_with(h) {
            return Some(input[h.len()..].trim());
        }
    }
    None
}

fn ensure_min_content_len(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 10 {
        t.to_string()
    } else {
        format!("Note: {t} (recorded)")
    }
}

fn infer_link_type(low: &str) -> &'static str {
    if low.contains("causal") || low.contains("caused") {
        "causal"
    } else if low.contains("temporal") || low.contains("before") || low.contains("after") {
        "temporal"
    } else if low.contains("contradict") {
        "contradicts"
    } else if low.contains("support") {
        "supports"
    } else if low.contains("derived") {
        "derived_from"
    } else if low.contains("part of") {
        "part_of"
    } else {
        "semantic"
    }
}

fn extract_explicit_ids(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in input
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '"' | '\'' | '`'))
    {
        let tok = raw.trim_start_matches('#');
        if tok.starts_with('$') {
            out.push(tok.to_string());
            continue;
        }
        // Standard UUID (`36` chars with 4 hyphens) or `mem_...` / hex memory IDs (`>= 8` hex chars).
        let is_uuid = tok.len() == 36
            && tok.chars().filter(|&c| c == '-').count() == 4
            && tok.chars().all(|c| c.is_ascii_hexdigit() || c == '-');
        let is_mem_prefixed = tok.starts_with("mem_") && tok.len() >= 8;
        if is_uuid || is_mem_prefixed {
            out.push(tok.to_string());
        }
    }
    out
}

fn infer_single_entity_ref(input: &str, low: &str, _session: &RelaySession) -> Option<String> {
    if let Some(id) = extract_explicit_ids(input).into_iter().next() {
        return Some(id);
    }
    if contains_any(
        low,
        &[
            "what i just saved",
            "last saved",
            "just saved",
            "that note",
            "it",
        ],
    ) && !contains_any(
        low,
        &["first result", "first hit", "second result", "second hit"],
    ) {
        return Some("$LAST_SAVED".to_string());
    }
    if contains_any(low, &["second result", "second hit", "result 2", "#2"]) {
        return Some("$RECALL_1".to_string());
    }
    if contains_any(low, &["third result", "third hit", "result 3", "#3"]) {
        return Some("$RECALL_2".to_string());
    }
    if contains_any(
        low,
        &[
            "first result",
            "first hit",
            "top result",
            "top hit",
            "result 1",
        ],
    ) {
        return Some("$RECALL_0".to_string());
    }
    None
}

fn infer_pair_entity_refs(
    input: &str,
    low: &str,
    _session: &RelaySession,
) -> anyhow::Result<(String, String)> {
    let explicit = extract_explicit_ids(input);
    if explicit.len() >= 2 {
        return Ok((explicit[0].clone(), explicit[1].clone()));
    }

    let mut refs = Vec::new();
    // Preserve left-to-right mention order across common coreference phrases:
    let patterns: &[(&[&str], &str)] = &[
        (
            &["first result", "first hit", "top result", "top hit"],
            "$RECALL_0",
        ),
        (&["second result", "second hit"], "$RECALL_1"),
        (&["third result", "third hit"], "$RECALL_2"),
        (
            &["what i just saved", "last saved", "just saved"],
            "$LAST_SAVED",
        ),
    ];
    let mut positioned: Vec<(usize, &str)> = Vec::new();
    for (phrases, reg) in patterns {
        if let Some(pos) = phrases.iter().filter_map(|p| low.find(p)).min() {
            positioned.push((pos, reg));
        }
    }
    positioned.sort_by_key(|&(pos, _)| pos);
    for (_, r) in positioned {
        refs.push(r.to_string());
    }
    for e in explicit {
        if !refs.contains(&e) {
            refs.push(e);
        }
    }

    if refs.len() >= 2 {
        return Ok((refs[0].clone(), refs[1].clone()));
    }
    if refs.len() == 1 {
        let fallback = if refs[0] == "$LAST_SAVED" {
            "$RECALL_0".to_string()
        } else {
            "$LAST_SAVED".to_string()
        };
        return Ok((refs[0].clone(), fallback));
    }
    Ok(("$RECALL_0".to_string(), "$LAST_SAVED".to_string()))
}
