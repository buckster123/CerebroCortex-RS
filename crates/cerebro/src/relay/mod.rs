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
pub mod temporal;

use std::{sync::Arc, time::Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[cfg(feature = "embeddings")]
use crate::ops::ALL_67_TOOL_NAMES;
use crate::{
    ops::{classify_tool_safety, execute_tool, round3, wire_node, ExecMode, ToolSafetyTier},
    types::{AgentId, MemoryId, VisibilityScope},
    CerebroCortex,
};

pub use bytecode::{BytecodePlan, PlannedOp, SlmVerb};
pub use extractive::{synthesize_mmr_from_recall_array, CitationChip};
pub use session::{PendingConfirmationView, PendingGuardedPlan, RelaySession, RelaySessionStore};
pub use temporal::{classify_temporal_recency_intent, recency_rerank_score, TemporalRecencyIntent};

/// Lazy / test-injectable onboard `Wernicke-1.5M` + `Striatum-TRM` + `Broca-32M` runtime handle (`Slices B1–B2, SP5`, `D20`/`D21`).
pub struct LanguageCenterHandle {
    decode_semaphore: Arc<tokio::sync::Semaphore>,
    decode_permits: usize,
    #[cfg(feature = "embeddings")]
    wernicke_cell: tokio::sync::OnceCell<Option<cerebro_infer::WernickeRouter>>,
    #[cfg(feature = "embeddings")]
    wernicke_override: std::sync::RwLock<Option<cerebro_infer::WernickeRouter>>,
    #[cfg(feature = "embeddings")]
    striatum_cell: tokio::sync::OnceCell<Option<cerebro_infer::StriatumTrm>>,
    #[cfg(feature = "embeddings")]
    striatum_override: std::sync::RwLock<Option<cerebro_infer::StriatumTrm>>,
    #[cfg(feature = "embeddings")]
    broca_cell: tokio::sync::OnceCell<Option<cerebro_infer::BrocaFidDecoder>>,
    #[cfg(feature = "embeddings")]
    broca_override: std::sync::RwLock<Option<cerebro_infer::BrocaFidDecoder>>,
    #[cfg(feature = "embeddings")]
    dedicated_bge_cell: tokio::sync::OnceCell<Option<cerebro_infer::BgeSmallEncoder>>,
    #[cfg(feature = "embeddings")]
    dedicated_bge_override: std::sync::RwLock<Option<cerebro_infer::BgeSmallEncoder>>,
}

impl Default for LanguageCenterHandle {
    fn default() -> Self {
        Self::for_tier(crate::config::BrainTier::Workstation)
    }
}

impl LanguageCenterHandle {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn for_tier(tier: crate::config::BrainTier) -> Self {
        let permits = tier.broca_decode_permits().max(1);
        Self {
            decode_semaphore: Arc::new(tokio::sync::Semaphore::new(permits)),
            decode_permits: permits,
            #[cfg(feature = "embeddings")]
            wernicke_cell: tokio::sync::OnceCell::new(),
            #[cfg(feature = "embeddings")]
            wernicke_override: std::sync::RwLock::new(None),
            #[cfg(feature = "embeddings")]
            striatum_cell: tokio::sync::OnceCell::new(),
            #[cfg(feature = "embeddings")]
            striatum_override: std::sync::RwLock::new(None),
            #[cfg(feature = "embeddings")]
            broca_cell: tokio::sync::OnceCell::new(),
            #[cfg(feature = "embeddings")]
            broca_override: std::sync::RwLock::new(None),
            #[cfg(feature = "embeddings")]
            dedicated_bge_cell: tokio::sync::OnceCell::new(),
            #[cfg(feature = "embeddings")]
            dedicated_bge_override: std::sync::RwLock::new(None),
        }
    }

    #[inline]
    pub fn decode_semaphore(&self) -> &Arc<tokio::sync::Semaphore> {
        &self.decode_semaphore
    }

    #[inline]
    pub fn decode_permits(&self) -> usize {
        self.decode_permits
    }

    /// Non-blocking snapshot `(wernicke_loaded, broca_loaded, decode_permits)` for `/stats.language_center`.
    pub fn loaded_flags(&self) -> (bool, bool, usize) {
        #[cfg(feature = "embeddings")]
        {
            let w_loaded = self
                .wernicke_override
                .read()
                .ok()
                .is_some_and(|g| g.is_some())
                || self.wernicke_cell.get().is_some_and(Option::is_some);
            let b_loaded = self.broca_override.read().ok().is_some_and(|g| g.is_some())
                || self.broca_cell.get().is_some_and(Option::is_some);
            (w_loaded, b_loaded, self.decode_permits)
        }
        #[cfg(not(feature = "embeddings"))]
        {
            (false, false, self.decode_permits)
        }
    }

    #[cfg(feature = "embeddings")]
    pub fn has_explicit_overrides(&self) -> bool {
        self.wernicke_override
            .read()
            .ok()
            .is_some_and(|g| g.is_some())
            || self
                .striatum_override
                .read()
                .ok()
                .is_some_and(|g| g.is_some())
            || self.broca_override.read().ok().is_some_and(|g| g.is_some())
            || self
                .dedicated_bge_override
                .read()
                .ok()
                .is_some_and(|g| g.is_some())
    }

    #[cfg(feature = "embeddings")]
    pub fn disable_wernicke(&self) {
        *self
            .wernicke_override
            .write()
            .expect("wernicke_override poisoned") = None;
        let _ = self.wernicke_cell.set(None);
    }

    #[cfg(feature = "embeddings")]
    pub fn install_wernicke(&self, router: cerebro_infer::WernickeRouter) {
        *self
            .wernicke_override
            .write()
            .expect("wernicke_override poisoned") = Some(router);
    }

    #[cfg(feature = "embeddings")]
    pub fn install_striatum(&self, trm: cerebro_infer::StriatumTrm) {
        *self
            .striatum_override
            .write()
            .expect("striatum_override poisoned") = Some(trm);
    }

    #[cfg(feature = "embeddings")]
    pub fn install_broca(&self, decoder: cerebro_infer::BrocaFidDecoder) {
        *self
            .broca_override
            .write()
            .expect("broca_override poisoned") = Some(decoder);
    }

    #[cfg(feature = "embeddings")]
    pub fn install_dedicated_bge(&self, enc: cerebro_infer::BgeSmallEncoder) {
        *self
            .dedicated_bge_override
            .write()
            .expect("dedicated_bge_override poisoned") = Some(enc);
    }

    #[cfg(feature = "embeddings")]
    pub async fn wernicke(&self) -> Option<cerebro_infer::WernickeRouter> {
        if let Some(ov) = self
            .wernicke_override
            .read()
            .expect("wernicke_override poisoned")
            .clone()
        {
            return Some(ov);
        }
        self.wernicke_cell
            .get_or_init(|| async {
                match crate::infer_hub::load_optional_wernicke_router().await {
                    Ok(r) => r,
                    Err(e) => {
                        tracing::warn!(
                            "WernickeRouter load failed ({e}) — falling back to rule_lite"
                        );
                        None
                    }
                }
            })
            .await
            .clone()
    }

    #[cfg(feature = "embeddings")]
    pub async fn striatum(&self) -> Option<cerebro_infer::StriatumTrm> {
        if let Some(ov) = self
            .striatum_override
            .read()
            .expect("striatum_override poisoned")
            .clone()
        {
            return Some(ov);
        }
        self.striatum_cell
            .get_or_init(|| async {
                match crate::infer_hub::load_optional_striatum_trm().await {
                    Ok(s) => s,
                    Err(e) => {
                        tracing::warn!(
                            "StriatumTrm load failed ({e}) — escalating directly to Broca-32M"
                        );
                        None
                    }
                }
            })
            .await
            .clone()
    }

    #[cfg(feature = "embeddings")]
    pub async fn broca(&self) -> Option<cerebro_infer::BrocaFidDecoder> {
        if let Some(ov) = self
            .broca_override
            .read()
            .expect("broca_override poisoned")
            .clone()
        {
            return Some(ov);
        }
        self.broca_cell
            .get_or_init(|| async {
                match crate::infer_hub::load_optional_broca_decoder().await {
                    Ok(b) => b,
                    Err(e) => {
                        tracing::warn!(
                            "BrocaFidDecoder load failed ({e}) — falling back to extractive MMR"
                        );
                        None
                    }
                }
            })
            .await
            .clone()
    }

    /// Lazily resolve a dedicated unrotated `384d` `BAAI/bge-small-en-v1.5` encoder ONLY when
    /// `Wernicke`/`Broca` is installed and the active `CEREBRO_EMBED_MODEL` is not standard `BGE-small`
    /// (`MSG-033` Check #3 width/basis guard).
    #[cfg(feature = "embeddings")]
    pub async fn dedicated_bge_small(&self) -> Option<cerebro_infer::BgeSmallEncoder> {
        if let Some(ov) = self
            .dedicated_bge_override
            .read()
            .expect("dedicated_bge_override poisoned")
            .clone()
        {
            return Some(ov);
        }
        self.dedicated_bge_cell
            .get_or_init(|| async {
                match crate::infer_hub::load_bge_small_encoder("BAAI/bge-small-en-v1.5").await {
                    Ok(enc) => Some(enc),
                    Err(e) => {
                        tracing::warn!(
                            "dedicated BGE-small load for LanguageCenter failed ({e}) — degrading to rule_lite"
                        );
                        None
                    }
                }
            })
            .await
            .clone()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelayRequest {
    pub verb: SlmVerb,
    pub input: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<Vec<String>>,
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

/// Incremental SSE event frames emitted by [`execute_relay_streaming`] (`Slices B2–B3`, `D20`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RelayStreamEvent {
    Plan {
        engine: String,
        ops: Vec<PlannedOp>,
    },
    Token {
        text: String,
    },
    Citation {
        chip: CitationChip,
    },
    ConfirmRequired {
        pending: PendingConfirmationView,
        answer: String,
    },
    Done {
        response: RelayResponse,
    },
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

#[derive(Default)]
struct NeuralTurnCache {
    precomputed_hub_cls: Option<Vec<f32>>,
    #[cfg(feature = "embeddings")]
    bge_encoder: Option<cerebro_infer::BgeSmallEncoder>,
    #[cfg(feature = "embeddings")]
    query_token_states: Option<Vec<f32>>,
}

/// Execute a high-level `cerebro_ask`, `cerebro_save`, or `cerebro_act` request against `brain`.
pub async fn execute_relay(
    brain: &Arc<CerebroCortex>,
    req: RelayRequest,
) -> anyhow::Result<RelayResponse> {
    execute_relay_streaming(brain, req, Arc::new(|| false), |_| {}).await
}

/// Streaming variant of [`execute_relay`] emitting `plan`, `token`, `citation`,
/// `confirm_required`, and `done` events with per-token cancellation (`Slices B2–B3`, `MSG-034` #5).
pub async fn execute_relay_streaming<F>(
    brain: &Arc<CerebroCortex>,
    req: RelayRequest,
    is_cancelled: Arc<dyn Fn() -> bool + Send + Sync>,
    mut on_event: F,
) -> anyhow::Result<RelayResponse>
where
    F: FnMut(RelayStreamEvent) + Send,
{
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
            on_event(RelayStreamEvent::Token { text: msg.clone() });
            let resp = RelayResponse {
                status: "ok".to_string(),
                engine: "rule_lite".to_string(),
                answer: msg,
                citations: Vec::new(),
                ops_executed: Vec::new(),
                pending_confirmation: None,
                latency_ms: elapsed_ms(t0),
            };
            on_event(RelayStreamEvent::Done {
                response: resp.clone(),
            });
            return Ok(resp);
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

            on_event(RelayStreamEvent::Plan {
                engine: pending.plan.engine.clone(),
                ops: pending.plan.ops.clone(),
            });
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
                NeuralTurnCache::default(),
                is_cancelled,
                &mut on_event,
                t0,
            )
            .await;
        }
    }

    let explicit_steps: Vec<String> = req
        .steps
        .as_ref()
        .map(|v| {
            v.iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .take(4)
                .collect()
        })
        .unwrap_or_default();

    if trimmed_input.is_empty() && explicit_steps.is_empty() {
        anyhow::bail!("relay input must not be empty");
    }

    let effective_input_owned;
    let effective_input: &str = if trimmed_input.is_empty() {
        effective_input_owned = explicit_steps.join("; then ");
        effective_input_owned.as_str()
    } else {
        trimmed_input
    };

    // 2. Snapshot current session registers & compile plan:
    //    - On `SlmVerb::Act`, if explicit `steps` (>= 2) were provided OR `split_compound_act_clauses`
    //      detects 2..=4 coordinate action clauses outside quotes/parens (`D22` Slice `E3`), run
    //      Phase 1 (`Compile-All`) across a simulated `RelaySession` with virtual `$STEP_OUT_0..3`
    //      propagation BEFORE touching SQLite so Phase 2 (`Guard-Check-All`) is 100% atomic!
    let mut session_snap = brain.relay_sessions.snapshot(&scope, sid);
    if req.verb == SlmVerb::Act {
        hydrate_missing_act_registers_from_sqlite(
            brain,
            &scope,
            req.agent_id.as_deref(),
            &mut session_snap,
        )
        .await;
    }
    let candidate_multisteps: Option<Vec<String>> = if req.verb == SlmVerb::Act {
        if explicit_steps.len() >= 2 {
            Some(explicit_steps.clone())
        } else if explicit_steps.len() == 1 {
            split_compound_act_clauses(&explicit_steps[0])
        } else {
            split_compound_act_clauses(effective_input)
        }
    } else {
        None
    };

    let (raw_plan, turn_cache) = if let Some(ref micro_steps) = candidate_multisteps {
        let plan = compile_multistep_act_plan(
            brain,
            &scope,
            micro_steps,
            req.hint.as_deref(),
            req.agent_id.as_deref(),
            &session_snap,
            &is_cancelled,
        )
        .await?;
        (plan, NeuralTurnCache::default())
    } else {
        let single_in = explicit_steps
            .first()
            .map(String::as_str)
            .unwrap_or(effective_input);
        try_plan_neural(
            brain,
            &scope,
            req.verb,
            single_in,
            req.hint.as_deref(),
            req.agent_id.as_deref(),
            &session_snap,
            &is_cancelled,
        )
        .await
        .unwrap_or_else(|e| {
            tracing::warn!("Neural planning fallback ({e}) — using rule_lite");
            (
                plan_rule_lite(
                    req.verb,
                    single_in,
                    req.hint.as_deref(),
                    req.agent_id.as_deref(),
                    &session_snap,
                )
                .unwrap_or_else(|_| {
                    BytecodePlan::single(
                        "rule_lite",
                        "recall",
                        json!({"query": single_in, "top_k": 5}),
                    )
                }),
                NeuralTurnCache::default(),
            )
        })
    };
    let mut resolved_plan = raw_plan.resolve_registers(&session_snap)?;
    for op in &mut resolved_plan.ops {
        stamp_agent_id(&mut op.args, req.agent_id.as_deref());
    }

    on_event(RelayStreamEvent::Plan {
        engine: resolved_plan.engine.clone(),
        ops: resolved_plan.ops.clone(),
    });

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
                effective_input,
                resolved_plan,
                ExecMode::RelayReadOnly,
                turn_cache,
                is_cancelled,
                &mut on_event,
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
                effective_input,
                resolved_plan,
                ExecMode::RelayMutate {
                    allow_guarded: false,
                },
                turn_cache,
                is_cancelled,
                &mut on_event,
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
                let ans = format!(
                    "{preview_summary} — re-call cerebro_act with confirm=true (confirm_id={}) to execute.",
                    wire.confirm_id
                );
                on_event(RelayStreamEvent::ConfirmRequired {
                    pending: wire.clone(),
                    answer: ans.clone(),
                });
                let resp = RelayResponse {
                    status: "confirm_required".to_string(),
                    engine: resolved_plan.engine,
                    answer: ans,
                    citations: Vec::new(),
                    ops_executed: Vec::new(),
                    pending_confirmation: Some(wire),
                    latency_ms: elapsed_ms(t0),
                };
                on_event(RelayStreamEvent::Done {
                    response: resp.clone(),
                });
                return Ok(resp);
            }

            run_resolved_plan(
                brain,
                &scope,
                sid,
                req.agent_id.as_deref(),
                SlmVerb::Act,
                req.detail.as_deref(),
                effective_input,
                resolved_plan,
                ExecMode::RelayMutate {
                    allow_guarded: false,
                },
                turn_cache,
                is_cancelled,
                &mut on_event,
                t0,
            )
            .await
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_resolved_plan<F>(
    brain: &Arc<CerebroCortex>,
    scope: &VisibilityScope,
    session_id: Option<&str>,
    _agent_id: Option<&str>,
    verb: SlmVerb,
    detail: Option<&str>,
    raw_input: &str,
    plan: BytecodePlan,
    mode: ExecMode,
    mut turn_cache: NeuralTurnCache,
    is_cancelled: Arc<dyn Fn() -> bool + Send + Sync>,
    on_event: &mut F,
    t0: Instant,
) -> anyhow::Result<RelayResponse>
where
    F: FnMut(RelayStreamEvent) + Send,
{
    let mut traces = Vec::with_capacity(plan.ops.len());
    let mut last_output = Value::Null;
    let mut citations = Vec::new();
    let mut answer_parts = Vec::new();
    #[cfg(feature = "embeddings")]
    let mut recall_items_for_fid: Vec<Value> = Vec::new();

    let mut new_recalled: Vec<MemoryId> = Vec::new();
    let mut new_saved: Option<MemoryId> = None;
    let mut new_active_ep: Option<Option<String>> = None;
    let mut new_intentions: Vec<MemoryId> = Vec::new();
    let mut live_session = brain.relay_sessions.snapshot(scope, session_id);
    let mut step_outputs: [Option<String>; 8] = Default::default();

    for (step_idx, op) in plan.ops.iter().enumerate() {
        let mut live_args = op.args.clone();
        bytecode::resolve_runtime_step_args(&mut live_args, &live_session, &step_outputs)?;
        let tier = classify_tool_safety(&op.tool, &live_args)?;
        let op_t0 = Instant::now();
        // Zero-duplicate-pass + Hippocampal Temporal-Recency fast path (`RFC-BROCA-01` §1.2):
        let out = if mode == ExecMode::RelayReadOnly
            && matches!(
                op.tool.as_str(),
                "recall" | "memory_search" | "session_recall"
            ) {
            let k = (live_args["top_k"].as_u64().unwrap_or(5) as usize).clamp(1, 200);
            let q_scope =
                if op.tool == "recall" && live_args["visibility"].as_str() == Some("shared") {
                    VisibilityScope::shared_only()
                } else {
                    scope.clone()
                };
            let query_str = live_args["query"].as_str().unwrap_or(raw_input);
            execute_readonly_recall_with_temporal_gate(
                brain,
                raw_input,
                query_str,
                &op.tool,
                &live_args,
                k,
                q_scope,
                &mut turn_cache,
            )
            .await?
        } else {
            execute_tool(brain, &op.tool, &live_args, mode).await?
        };
        let dur = elapsed_ms(op_t0);
        traces.push(OpExecutionTrace {
            tool: op.tool.clone(),
            tier,
            duration_ms: dur,
        });

        // Harvest coreference registers & `$STEP_OUT_0..2` DAG wires per operation:
        match op.tool.as_str() {
            "recall" | "memory_search" | "session_recall" => {
                let items = out.as_array().map(Vec::as_slice).unwrap_or(&[]);
                let mut step_recalled = Vec::new();
                for item in items {
                    if let Some(id) = item["memory"]["id"].as_str() {
                        new_recalled.push(MemoryId(id.to_string()));
                        step_recalled.push(MemoryId(id.to_string()));
                    }
                }
                if step_idx < step_outputs.len() {
                    step_outputs[step_idx] = step_recalled.first().map(|m| m.0.clone());
                }
                if !step_recalled.is_empty() {
                    live_session.record_recalled(step_recalled);
                }
                #[cfg(feature = "embeddings")]
                {
                    recall_items_for_fid = items.iter().take(5).cloned().collect();
                }
                let (digest, cites) = synthesize_mmr_from_recall_array(raw_input, items, 4, 0.70);
                citations = cites;
                answer_parts.push(digest);
            }
            "remember" | "memory_store" | "session_save" => {
                if let Some(id) = out["id"].as_str() {
                    let mid = MemoryId(id.to_string());
                    new_saved = Some(mid.clone());
                    live_session.record_saved(mid);
                    if step_idx < step_outputs.len() {
                        step_outputs[step_idx] = Some(id.to_string());
                    }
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
                    live_session.record_saved(mid.clone());
                    if step_idx < step_outputs.len() {
                        step_outputs[step_idx] = Some(id.to_string());
                    }
                    if op.tool == "store_intention" {
                        new_intentions.push(mid.clone());
                        live_session.record_intentions(vec![mid]);
                    }
                    answer_parts.push(format!(
                        "{} succeeded (`[#{}]`).",
                        op.tool,
                        &id[..id.len().min(8)]
                    ));
                }
            }
            "list_intentions" => {
                let mut step_intents = Vec::new();
                if let Some(arr) = out.as_array() {
                    for item in arr {
                        if let Some(id) = item["id"].as_str() {
                            new_intentions.push(MemoryId(id.to_string()));
                            step_intents.push(MemoryId(id.to_string()));
                        }
                    }
                }
                if step_idx < step_outputs.len() {
                    step_outputs[step_idx] = step_intents.first().map(|m| m.0.clone());
                }
                if !step_intents.is_empty() {
                    live_session.record_intentions(step_intents);
                }
                answer_parts.push(extractive::summarize_tool_output(&op.tool, &out));
            }
            "episode_start" => {
                if let Some(ep) = out["episode_id"].as_str() {
                    new_active_ep = Some(Some(ep.to_string()));
                    live_session.active_episode = Some(ep.to_string());
                    if step_idx < 4 {
                        step_outputs[step_idx] = Some(ep.to_string());
                    }
                    answer_parts.push(format!("Started episode `{ep}`."));
                }
            }
            "episode_end" => {
                let ep = out["episode_id"].as_str().unwrap_or("");
                new_active_ep = Some(None);
                live_session.active_episode = None;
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

    #[allow(unused_mut)]
    let mut final_engine = plan.engine.clone();
    #[allow(unused_mut)]
    let mut final_answer = answer_parts.join("\n");
    #[allow(unused_mut)]
    let mut streamed_tokens = false;
    #[allow(unused_mut)]
    let mut broca_abstained = false;

    // Stage 2 `<BOS_CHAT>` Grounded FiD Synthesis (`Slice B2`, `RFC-BROCA-01` §4):
    #[cfg(feature = "embeddings")]
    if verb == SlmVerb::Ask
        && detail != Some("extractive")
        && !recall_items_for_fid.is_empty()
        && !is_cancelled()
    {
        if let Some((chat_text, chat_abstained, used_cites)) = try_synthesize_with_broca(
            brain,
            raw_input,
            &recall_items_for_fid,
            &citations,
            &turn_cache,
            &is_cancelled,
            on_event,
        )
        .await
        .unwrap_or_else(|e| {
            tracing::warn!("Broca <BOS_CHAT> synthesis fallback ({e}) — using extractive MMR");
            None
        }) {
            final_engine = "broca_32m".to_string();
            streamed_tokens = true;
            if chat_abstained {
                broca_abstained = true;
                final_answer =
                    "No matching grounded memory supports answering that question.".to_string();
                citations.clear();
            } else if !chat_text.trim().is_empty() {
                final_answer = chat_text;
                if !used_cites.is_empty() {
                    citations = used_cites;
                }
            }
        }
    }
    #[cfg(not(feature = "embeddings"))]
    let _ = (&detail, &is_cancelled);

    if !streamed_tokens && !final_answer.is_empty() {
        on_event(RelayStreamEvent::Token {
            text: final_answer.clone(),
        });
    }
    for chip in &citations {
        on_event(RelayStreamEvent::Citation { chip: chip.clone() });
    }

    let status = if broca_abstained
        || (verb == SlmVerb::Ask
            && citations.is_empty()
            && last_output.as_array().is_some_and(Vec::is_empty))
    {
        "abstain"
    } else {
        "ok"
    };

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
            s.push_turn_summary(&final_answer);
        });

    let resp = RelayResponse {
        status: status.to_string(),
        engine: final_engine,
        answer: final_answer,
        citations,
        ops_executed: traces,
        pending_confirmation: None,
        latency_ms: elapsed_ms(t0),
    };
    on_event(RelayStreamEvent::Done {
        response: resp.clone(),
    });
    Ok(resp)
}

fn elapsed_ms(t0: Instant) -> f64 {
    ((t0.elapsed().as_secs_f64() * 1000.0) * 100.0).round() / 100.0
}

#[allow(clippy::too_many_arguments)]
async fn execute_readonly_recall_with_temporal_gate(
    brain: &Arc<CerebroCortex>,
    raw_input: &str,
    query_str: &str,
    tool_name: &str,
    raw_args: &Value,
    k: usize,
    q_scope: VisibilityScope,
    turn_cache: &mut NeuralTurnCache,
) -> anyhow::Result<Value> {
    use crate::{storage::sqlite::ListFilter, MemoryType};

    let intent = temporal::classify_temporal_recency_intent(raw_input);
    let now = chrono::Utc::now();

    match intent {
        TemporalRecencyIntent::None => {
            if tool_name == "session_recall" {
                return execute_tool(brain, tool_name, raw_args, ExecMode::RelayReadOnly).await;
            }
            let pre_emb = if query_str == raw_input {
                turn_cache.precomputed_hub_cls.take()
            } else {
                None
            };
            let results = brain
                .recall_readonly_with_embedding(pre_emb, query_str, k, q_scope)
                .await?;
            let arr: Vec<Value> = results
                .into_iter()
                .map(|(node, score, _)| json!({ "memory": wire_node(&node), "score": round3(score) }))
                .collect();
            Ok(json!(arr))
        }
        TemporalRecencyIntent::PureChronological { lookback_hours } => {
            let mut recent_nodes = Vec::new();
            for hrs in [lookback_hours, 24 * 30, 24 * 3650] {
                let filter = ListFilter {
                    memory_type: None,
                    limit: (k * 3).max(15),
                    offset: 0,
                    include_deleted: false,
                    since: Some(now - chrono::Duration::hours(hrs)),
                };
                let fetched = {
                    let guard = brain.storage.read().await;
                    guard.sqlite.list_memories_scoped(&q_scope, &filter).await?
                };
                if !fetched.is_empty() || hrs >= 24 * 3650 {
                    recent_nodes = fetched;
                    break;
                }
            }

            let substantive: Vec<_> = recent_nodes
                .iter()
                .filter(|n| !(n.memory_type == MemoryType::Prospective && n.salience <= 0.15))
                .cloned()
                .collect();
            let chosen = if substantive.len() >= 2 {
                substantive
            } else {
                recent_nodes
            };

            let arr: Vec<Value> = chosen
                .into_iter()
                .take(k)
                .enumerate()
                .map(|(idx, node)| {
                    let sc = (0.97f32 - 0.03 * (idx as f32)).max(0.50);
                    json!({ "memory": wire_node(&node), "score": round3(sc) })
                })
                .collect();
            Ok(json!(arr))
        }
        TemporalRecencyIntent::TopicWithRecency {
            lookback_hours,
            topic_terms,
        } => {
            let k_over = k.clamp(30, 100);
            let pre_emb = if query_str == raw_input {
                turn_cache.precomputed_hub_cls.take()
            } else {
                None
            };
            let sem_results = brain
                .recall_readonly_with_embedding(pre_emb, query_str, k_over, q_scope.clone())
                .await?;

            let mut seen_ids = std::collections::HashSet::with_capacity(sem_results.len() + 16);
            let mut pool: Vec<(crate::models::MemoryNode, f32, bool)> =
                Vec::with_capacity(sem_results.len() + 16);
            for (node, base_sc, _) in sem_results {
                seen_ids.insert(node.id.0.clone());
                let thit = temporal::node_matches_topic_terms(&node, &topic_terms);
                pool.push((node, base_sc, thit));
            }

            // Supplement recent scoped memories (`<= max(lookback, 45d)`) matching `topic_terms`
            // so fresh `access_count = 0` notes never lose out to high-rehearsal veterans:
            let supp_filter = ListFilter {
                memory_type: None,
                limit: 60,
                offset: 0,
                include_deleted: false,
                since: Some(now - chrono::Duration::hours(lookback_hours.max(24 * 45))),
            };
            let recent_supp = {
                let guard = brain.storage.read().await;
                guard
                    .sqlite
                    .list_memories_scoped(&q_scope, &supp_filter)
                    .await?
            };
            for node in recent_supp {
                if !seen_ids.contains(&node.id.0)
                    && temporal::node_matches_topic_terms(&node, &topic_terms)
                {
                    seen_ids.insert(node.id.0.clone());
                    pool.push((node, 0.62, true));
                }
            }

            let any_topic_hit = pool.iter().any(|(_, _, thit)| *thit);
            let mut scored: Vec<(crate::models::MemoryNode, f32)> = pool
                .into_iter()
                .filter(|(_, base_sc, thit)| !any_topic_hit || *thit || *base_sc >= 0.72)
                .map(|(node, base_sc, thit)| {
                    let s = temporal::recency_rerank_score(base_sc, node.created_at, now, thit);
                    (node, s)
                })
                .collect();

            scored.sort_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| b.0.created_at.cmp(&a.0.created_at))
            });

            let arr: Vec<Value> = scored
                .into_iter()
                .take(k)
                .map(|(node, score)| json!({ "memory": wire_node(&node), "score": round3(score) }))
                .collect();
            Ok(json!(arr))
        }
    }
}

// ---------------------------------------------------------------------------
// Stage 1 -> Stage 2 Neural Cascade (`Wernicke-1.5M` -> `Broca-32M`, `Slices B1–B2`, `D20`)
// ---------------------------------------------------------------------------

#[cfg(not(feature = "embeddings"))]
#[allow(clippy::too_many_arguments)]
async fn try_plan_neural(
    _brain: &Arc<CerebroCortex>,
    _scope: &VisibilityScope,
    verb: SlmVerb,
    input: &str,
    hint: Option<&str>,
    agent_id: Option<&str>,
    session: &RelaySession,
    _is_cancelled: &Arc<dyn Fn() -> bool + Send + Sync>,
) -> anyhow::Result<(BytecodePlan, NeuralTurnCache)> {
    Ok((
        plan_rule_lite(verb, input, hint, agent_id, session)?,
        NeuralTurnCache::default(),
    ))
}

#[cfg(feature = "embeddings")]
fn active_register_mask_for_session(session: &RelaySession) -> cerebro_infer::ActiveRegisterMask {
    let mut recall_mask = 0u8;
    for k in 0..session.last_recalled.len().min(8) {
        recall_mask |= 1u8 << k;
    }
    let mut intent_mask = 0u8;
    for k in 0..session.last_intentions.len().min(4) {
        intent_mask |= 1u8 << k;
    }
    cerebro_infer::ActiveRegisterMask {
        has_last_saved: session.last_saved.is_some(),
        recall_mask,
        has_active_episode: session.active_episode.is_some(),
        intent_mask,
    }
}

#[cfg(feature = "embeddings")]
#[allow(clippy::too_many_arguments)]
async fn try_plan_neural(
    brain: &Arc<CerebroCortex>,
    scope: &VisibilityScope,
    verb: SlmVerb,
    input: &str,
    hint: Option<&str>,
    agent_id: Option<&str>,
    session: &RelaySession,
    is_cancelled: &Arc<dyn Fn() -> bool + Send + Sync>,
) -> anyhow::Result<(BytecodePlan, NeuralTurnCache)> {
    // `CHARTER.md` `D4` Nano Tier (`CEREBRO_EMBED_MODEL=""`): when the brain is explicitly running
    // without a vector embedder (and no test overrides were injected), stay strictly in ~23 MB
    // FTS5 + `rule_lite` mode without loading `bge-small` / `wernicke` / `broca` from disk!
    let hub_embedder = brain.storage.read().await.vector.embedder_handle();
    if hub_embedder.is_none() && !brain.language_center.has_explicit_overrides() {
        return Ok((
            plan_rule_lite(verb, input, hint, agent_id, session)?,
            NeuralTurnCache::default(),
        ));
    }

    let wernicke_opt = brain.language_center.wernicke().await;
    let striatum_opt = if brain.spinor_config.striatum_trm {
        brain.language_center.striatum().await
    } else {
        None
    };
    let broca_opt = brain.language_center.broca().await;
    if wernicke_opt.is_none() && striatum_opt.is_none() && broca_opt.is_none() {
        return Ok((
            plan_rule_lite(verb, input, hint, agent_id, session)?,
            NeuralTurnCache::default(),
        ));
    }

    // Resolve an unrotated `384d` `BAAI/bge-small-en-v1.5` encoder once per turn (`0` duplicate passes!):
    let (bge_enc, encoded, can_reuse_cls_for_hub) = match hub_embedder {
        Some(eh) if eh.is_standard_bge_small() => {
            let enc = eh.bge_encoder().clone();
            let seq = eh.encode_tokens_and_cls(input.to_string()).await?;
            (enc, seq, true)
        }
        _ => {
            let Some(ded_bge) = brain.language_center.dedicated_bge_small().await else {
                return Ok((
                    plan_rule_lite(verb, input, hint, agent_id, session)?,
                    NeuralTurnCache::default(),
                ));
            };
            let txt = input.to_string();
            let enc_cl = ded_bge.clone();
            let seq =
                tokio::task::spawn_blocking(move || enc_cl.encode_tokens_and_cls(&txt)).await??;
            (ded_bge, seq, false)
        }
    };

    let reusable_cls = can_reuse_cls_for_hub.then(|| encoded.cls_norm.clone());
    let mut cache = NeuralTurnCache {
        precomputed_hub_cls: None,
        bge_encoder: Some(bge_enc.clone()),
        query_token_states: Some(encoded.token_states.clone()),
    };

    // Stage 1 (`Wernicke-1.5M`): sub-millisecond reflex routing unless `needs_broca_plan` escalates.
    let mut escalate_to_broca = wernicke_opt.is_none();
    let mut wernicke_pred_opt: Option<cerebro_infer::WernickePrediction> = None;
    if let Some(wernicke) = wernicke_opt {
        let enc_dim = wernicke.config().enc_dim;
        let now = chrono::Utc::now();
        let s_ctx = brain
            .trajectory
            .lock()
            .expect("trajectory mutex poisoned")
            .peek_context_vector(&scope.agent_id, now, enc_dim);
        let s_pred_next = s_ctx.as_deref().and_then(|ctx| {
            let st = brain
                .jepa_snapshot()
                .ready_associative(brain.jepa_config.min_steps)?;
            if st.predictor.embed_dim != enc_dim {
                return None;
            }
            let heads = st
                .predictor
                .predict(ctx, crate::jepa::TransitionCondition::TemporalNext);
            heads.into_iter().next()
        });
        let session_flags = session.feature_flags(verb.code());

        let raw_owned = input.to_string();
        let enc_clone = encoded.clone();
        let pred = tokio::task::spawn_blocking(move || {
            wernicke.route(
                &raw_owned,
                &enc_clone,
                s_ctx.as_deref(),
                s_pred_next.as_deref(),
                &session_flags,
            )
        })
        .await??;

        if pred.needs_broca_plan || pred.opcode == cerebro_infer::WernickeOpcode::CompoundChain {
            escalate_to_broca = true;
            wernicke_pred_opt = Some(pred);
        } else {
            let plan = compile_wernicke_prediction(&pred, verb, input, hint, agent_id, session)?;
            let query_unchanged = plan
                .ops
                .first()
                .and_then(|op| op.args.get("query"))
                .and_then(Value::as_str)
                == Some(input);
            if query_unchanged {
                cache.precomputed_hub_cls = reusable_cls;
            }
            return Ok((plan, cache));
        }
    }

    // Stage 1.5 (`striatum-trm-v1` `[16, 384]` Mode A Action-Slot & 43-Source Register/DAG Planner, `SP5`, `D21`):
    if escalate_to_broca {
        if let Some(striatum) = striatum_opt {
            let mut reg_ids: Vec<MemoryId> = Vec::with_capacity(12);
            if let Some(ref ls) = session.last_saved {
                reg_ids.push(ls.clone());
            }
            for r in session.last_recalled.iter().take(6) {
                if !reg_ids.contains(r) {
                    reg_ids.push(r.clone());
                }
            }
            for it in session.last_intentions.iter().take(4) {
                if !reg_ids.contains(it) {
                    reg_ids.push(it.clone());
                }
            }
            let reg_embs = if reg_ids.is_empty() {
                std::collections::HashMap::new()
            } else {
                brain
                    .storage
                    .read()
                    .await
                    .sqlite
                    .get_embeddings_by_ids(&reg_ids, cerebro_infer::STRIATUM_DIM)
                    .await
                    .unwrap_or_default()
            };

            let mut canvas =
                vec![0.0f32; cerebro_infer::STRIATUM_SLOTS * cerebro_infer::STRIATUM_DIM];
            // Slot 0: H_query
            if encoded.cls_norm.len() == cerebro_infer::STRIATUM_DIM {
                canvas[..cerebro_infer::STRIATUM_DIM].copy_from_slice(&encoded.cls_norm);
            }
            // Slots 1..=4: Boundary-reinforced mean span pooling (`MSG-002` §B.3 #3)
            let mut span_texts: [Option<String>; 4] = Default::default();
            for s_idx in 0..4 {
                let dst = &mut canvas[(1 + s_idx) * cerebro_infer::STRIATUM_DIM
                    ..(2 + s_idx) * cerebro_infer::STRIATUM_DIM];
                if let Some(sp) = wernicke_pred_opt
                    .as_ref()
                    .and_then(|p| p.spans[s_idx].as_ref())
                    .filter(|s| !s.text.trim().is_empty())
                {
                    cerebro_infer::pool_span_boundary_reinforced(
                        &encoded.token_states,
                        cerebro_infer::STRIATUM_DIM,
                        sp.token_range.0,
                        sp.token_range.1,
                        dst,
                    );
                    span_texts[s_idx] = Some(sp.text.clone());
                } else {
                    dst.copy_from_slice(striatum.null_span());
                }
            }
            // Slot 5: `$LAST_SAVED` + `$ACTIVE_EPISODE` packed state
            {
                let slot5 =
                    &mut canvas[5 * cerebro_infer::STRIATUM_DIM..6 * cerebro_infer::STRIATUM_DIM];
                if let Some(v) = session.last_saved.as_ref().and_then(|id| reg_embs.get(id)) {
                    slot5.copy_from_slice(v);
                }
                slot5[0] += if session.last_saved.is_some() {
                    0.5
                } else {
                    -0.5
                };
                slot5[1] += if session.active_episode.is_some() {
                    0.5
                } else {
                    -0.5
                };
            }
            // Slots 6..=10: `$RECALL_0..4`; Slot 11: `$RECALL_5` or `$INTENT_0`
            for r_idx in 0..5 {
                if let Some(v) = session
                    .last_recalled
                    .get(r_idx)
                    .and_then(|id| reg_embs.get(id))
                {
                    canvas[(6 + r_idx) * cerebro_infer::STRIATUM_DIM
                        ..(7 + r_idx) * cerebro_infer::STRIATUM_DIM]
                        .copy_from_slice(v);
                }
            }
            if let Some(v) = session
                .last_intentions
                .first()
                .or_else(|| session.last_recalled.get(5))
                .and_then(|id| reg_embs.get(id))
            {
                canvas[11 * cerebro_infer::STRIATUM_DIM..12 * cerebro_infer::STRIATUM_DIM]
                    .copy_from_slice(v);
            }
            // Slots 12..=15: Wernicke coarse 72-op logits + session feature flags + step prior
            let s_flags = session.feature_flags(verb.code());
            for step in 0..4 {
                let dst = &mut canvas[(12 + step) * cerebro_infer::STRIATUM_DIM
                    ..(13 + step) * cerebro_infer::STRIATUM_DIM];
                if let Some(ref wp) = wernicke_pred_opt {
                    let n_copy = wp.opcode_logits.len().min(72);
                    dst[..n_copy].copy_from_slice(&wp.opcode_logits[..n_copy]);
                }
                dst[72..88].copy_from_slice(&s_flags);
                dst[88 + step] = 1.0;
            }

            let verb_prof = match verb {
                SlmVerb::Ask => cerebro_infer::BrocaVerbProfile::AskReadOnly,
                SlmVerb::Save => cerebro_infer::BrocaVerbProfile::SaveReadWrite,
                SlmVerb::Act => cerebro_infer::BrocaVerbProfile::ActAll,
            };
            let active_regs = active_register_mask_for_session(session);
            let raw_fallback = input.to_string();
            let trm_out = tokio::task::spawn_blocking(move || {
                let span_refs: [Option<&str>; 4] = [
                    span_texts[0].as_deref(),
                    span_texts[1].as_deref(),
                    span_texts[2].as_deref(),
                    span_texts[3].as_deref(),
                ];
                striatum.plan_mode_a(&canvas, verb_prof, active_regs, &span_refs, &raw_fallback)
            })
            .await?;

            if let cerebro_infer::StriatumPlanOutcome::DirectPlan {
                ops: parsed_ops, ..
            } = trm_out
            {
                let mut ops = Vec::with_capacity(parsed_ops.len());
                for mut pop in parsed_ops {
                    if matches!(
                        pop.tool,
                        "remember"
                            | "memory_store"
                            | "session_save"
                            | "store_intention"
                            | "store_procedure"
                            | "create_schema"
                    ) {
                        if let Some(c) = pop.args.get("content").and_then(Value::as_str) {
                            let padded = ensure_min_content_len(c);
                            pop.args["content"] = json!(padded);
                        }
                    }
                    stamp_agent_id(&mut pop.args, agent_id);
                    ops.push(PlannedOp {
                        tool: pop.tool.to_string(),
                        args: pop.args,
                    });
                }
                let query_unchanged = ops
                    .first()
                    .and_then(|op| op.args.get("query"))
                    .and_then(Value::as_str)
                    == Some(input);
                if query_unchanged {
                    cache.precomputed_hub_cls = reusable_cls;
                }
                return Ok((
                    BytecodePlan {
                        engine: "striatum_trm".to_string(),
                        ops,
                    },
                    cache,
                ));
            }
        }
    }

    // Stage 2 (`Broca-32M` `<BOS_PLAN>`): constrained multi-step FSM bytecode generation!
    if escalate_to_broca {
        if let Some(broca) = broca_opt {
            let _permit = brain
                .language_center
                .decode_semaphore()
                .acquire()
                .await
                .map_err(|_| anyhow::anyhow!("Broca decode semaphore closed"))?;
            let verb_prof = match verb {
                SlmVerb::Ask => cerebro_infer::BrocaVerbProfile::AskReadOnly,
                SlmVerb::Save => cerebro_infer::BrocaVerbProfile::SaveReadWrite,
                SlmVerb::Act => cerebro_infer::BrocaVerbProfile::ActAll,
            };
            let active_regs = active_register_mask_for_session(session);
            let q_states = encoded.token_states;
            let cancel_cl = Arc::clone(is_cancelled);
            let bge_cl = bge_enc.clone();
            let plan_out = tokio::task::spawn_blocking(move || {
                let segs = [cerebro_infer::FidSegment {
                    kind: cerebro_infer::BrocaSegmentKind::Query,
                    token_states: &q_states,
                }];
                broca.generate_plan(
                    &segs,
                    bge_cl.tokenizer(),
                    verb_prof,
                    active_regs,
                    48,
                    || cancel_cl(),
                )
            })
            .await??;

            if !plan_out.cancelled && !plan_out.ops.is_empty() {
                let mut ops = Vec::with_capacity(plan_out.ops.len());
                for mut pop in plan_out.ops {
                    if matches!(
                        pop.tool,
                        "remember"
                            | "memory_store"
                            | "session_save"
                            | "store_intention"
                            | "store_procedure"
                            | "create_schema"
                    ) {
                        if let Some(c) = pop.args.get("content").and_then(Value::as_str) {
                            let padded = ensure_min_content_len(c);
                            pop.args["content"] = json!(padded);
                        }
                    }
                    stamp_agent_id(&mut pop.args, agent_id);
                    ops.push(PlannedOp {
                        tool: pop.tool.to_string(),
                        args: pop.args,
                    });
                }
                let query_unchanged = ops
                    .first()
                    .and_then(|op| op.args.get("query"))
                    .and_then(Value::as_str)
                    == Some(input);
                if query_unchanged {
                    cache.precomputed_hub_cls = reusable_cls;
                }
                return Ok((
                    BytecodePlan {
                        engine: "broca_32m".to_string(),
                        ops,
                    },
                    cache,
                ));
            }
        }
    }

    let mut fallback = plan_rule_lite(verb, input, hint, agent_id, session)?;
    if brain.language_center.loaded_flags().0 {
        fallback.engine = "wernicke_1.5m".to_string();
    }
    cache.precomputed_hub_cls = reusable_cls;
    Ok((fallback, cache))
}

#[cfg(feature = "embeddings")]
async fn try_synthesize_with_broca<F>(
    brain: &Arc<CerebroCortex>,
    raw_input: &str,
    recall_items: &[Value],
    all_citations: &[CitationChip],
    turn_cache: &NeuralTurnCache,
    is_cancelled: &Arc<dyn Fn() -> bool + Send + Sync>,
    on_event: &mut F,
) -> anyhow::Result<Option<(String, bool, Vec<CitationChip>)>>
where
    F: FnMut(RelayStreamEvent) + Send,
{
    let hub_embedder = brain.storage.read().await.vector.embedder_handle();
    if turn_cache.bge_encoder.is_none()
        && hub_embedder.is_none()
        && !brain.language_center.has_explicit_overrides()
    {
        return Ok(None);
    }
    let Some(broca) = brain.language_center.broca().await else {
        return Ok(None);
    };
    let bge = match turn_cache.bge_encoder.clone() {
        Some(e) => e,
        None => match hub_embedder {
            Some(eh) if eh.is_standard_bge_small() => eh.bge_encoder().clone(),
            _ => match brain.language_center.dedicated_bge_small().await {
                Some(e) => e,
                None => return Ok(None),
            },
        },
    };

    let _permit = brain
        .language_center
        .decode_semaphore()
        .acquire()
        .await
        .map_err(|_| anyhow::anyhow!("Broca decode semaphore closed"))?;

    let cite_count = recall_items
        .len()
        .min(cerebro_infer::BROCA_MAX_CITATIONS)
        .min(5);
    let mut raw_bodies = Vec::with_capacity(cite_count);
    let mut snippets = Vec::with_capacity(cite_count);
    let mut short_ids = Vec::with_capacity(cite_count);
    let mut cite_chips = Vec::with_capacity(cite_count);
    for (idx, item) in recall_items.iter().take(cite_count).enumerate() {
        let id = item["memory"]["id"].as_str().unwrap_or("");
        let mtype = item["memory"]["memory_type"].as_str().unwrap_or("episodic");
        let layer = item["memory"]["layer"].as_str().unwrap_or("working");
        let score = item["score"].as_f64().unwrap_or(0.0);
        let body: String = item["memory"]["content"]
            .as_str()
            .unwrap_or("")
            .chars()
            .take(320)
            .collect();
        snippets.push(format!("[CITE_{idx} {mtype} {layer}] {body}"));
        raw_bodies.push(body.clone());
        short_ids.push(id[..id.len().min(8)].to_string());
        cite_chips.push(CitationChip {
            id: id.to_string(),
            memory_type: mtype.to_string(),
            layer: layer.to_string(),
            score,
            preview: body.chars().take(120).collect(),
        });
    }

    let striatum_opt = if brain.spinor_config.striatum_trm {
        brain.language_center.striatum().await
    } else {
        None
    };

    let q_states_opt = turn_cache.query_token_states.clone();
    let raw_owned = raw_input.to_string();
    let cancel_cl = Arc::clone(is_cancelled);
    let short_ids_cl = short_ids.clone();

    let (full_text, pieces, out, is_real_wp) = tokio::task::spawn_blocking(
        move || -> anyhow::Result<(String, Vec<String>, cerebro_infer::BrocaChatOutput, bool)> {
            let q_states = match q_states_opt {
                Some(q) => q,
                None => bge.encode_tokens_and_cls(&raw_owned)?.token_states,
            };
            let mut cite_states = Vec::with_capacity(snippets.len());
            for s in &snippets {
                cite_states.push(bge.encode_tokens_and_cls(s)?.token_states);
            }

            // Stage 1.5 Mode B (`striatum-trm-v1` FiD Multi-Hop Citation Filter & Hard-Negative Gate, `SP5`):
            let mut support_mask = [true; 8];
            if let Some(ref striatum) = striatum_opt {
                if q_states.len() >= cerebro_infer::STRIATUM_DIM {
                    let mut canvas =
                        vec![0.0f32; cerebro_infer::STRIATUM_SLOTS * cerebro_infer::STRIATUM_DIM];
                    cerebro_infer::pool_span_boundary_reinforced(
                        &q_states,
                        cerebro_infer::STRIATUM_DIM,
                        0,
                        0,
                        &mut canvas[..cerebro_infer::STRIATUM_DIM],
                    );
                    for c_idx in 0..8 {
                        let dst = &mut canvas[(1 + c_idx) * cerebro_infer::STRIATUM_DIM
                            ..(2 + c_idx) * cerebro_infer::STRIATUM_DIM];
                        if let Some(cs) = cite_states.get(c_idx) {
                            cerebro_infer::pool_span_boundary_reinforced(
                                cs,
                                cerebro_infer::STRIATUM_DIM,
                                0,
                                0,
                                dst,
                            );
                        } else {
                            dst.copy_from_slice(striatum.null_span());
                        }
                    }
                    match striatum.fid_gate_mode_b(&canvas, cite_states.len()) {
                        cerebro_infer::StriatumFidOutcome::Abstain { .. } => {
                            return Ok((
                                String::new(),
                                Vec::new(),
                                cerebro_infer::BrocaChatOutput {
                                    raw_tokens: vec![cerebro_infer::TOK_ABSTAIN_NO_MATCH],
                                    cited_indices: Vec::new(),
                                    abstained: true,
                                    cancelled: false,
                                },
                                bge.tokenizer().vocab_size() >= 1024,
                            ));
                        }
                        cerebro_infer::StriatumFidOutcome::SupportFilter {
                            support_mask: sm,
                            ..
                        } => {
                            support_mask = sm;
                        }
                        cerebro_infer::StriatumFidOutcome::EscalateFullBroca { .. } => {}
                    }
                }
            }

            let mut segs = Vec::with_capacity(1 + cite_states.len());
            segs.push(cerebro_infer::FidSegment {
                kind: cerebro_infer::BrocaSegmentKind::Query,
                token_states: &q_states,
            });
            for (idx, cs) in cite_states.iter().enumerate() {
                if support_mask.get(idx).copied().unwrap_or(true) {
                    segs.push(cerebro_infer::FidSegment {
                        kind: cerebro_infer::BrocaSegmentKind::cite(idx),
                        token_states: cs,
                    });
                }
            }

            let tok = bge.tokenizer();
            let is_real_wp = tok.vocab_size() >= 1024;
            let mut full_text = String::new();
            let mut pieces = Vec::new();
            let mut no_space_next = true;
            let out = broca.generate_chat_stream(
                &segs,
                cite_count,
                tok.vocab_size(),
                (tok.pad_id, tok.cls_id, tok.sep_id),
                96,
                || cancel_cl(),
                |tok_id| {
                    if tok_id == cerebro_infer::TOK_ABSTAIN_NO_MATCH {
                        return false;
                    }
                    let piece = if (tok_id as usize) < cerebro_infer::BGE_WORDPIECE_VOCAB_SIZE {
                        tok.decode_prose_step(&mut no_space_next, tok_id)
                    } else if tok_id >= cerebro_infer::TOK_CITE_BASE
                        && tok_id < cerebro_infer::TOK_CITE_BASE + cite_count as u32
                    {
                        let cidx = (tok_id - cerebro_infer::TOK_CITE_BASE) as usize;
                        no_space_next = false;
                        Some(format!(" `[#{}]`", short_ids_cl[cidx]))
                    } else {
                        None
                    };
                    if let Some(p) = piece {
                        full_text.push_str(&p);
                        pieces.push(p);
                    }
                    !cancel_cl()
                },
            )?;
            Ok((full_text, pieces, out, is_real_wp))
        },
    )
    .await??;

    if out.abstained {
        return Ok(Some((String::new(), true, Vec::new())));
    }

    let mut used = Vec::new();
    for &cidx in &out.cited_indices {
        if let Some(ch) = cite_chips.get(cidx) {
            used.push(ch.clone());
        }
    }
    if used.is_empty() {
        used = all_citations.to_vec();
    }

    // Grounding Faithfulness Gate (`Slice B5`, `D20`): verify every emitted number and >= 75% of
    // content words appear in `(raw_input ∪ retrieved passages)`. When a compact 32M scratch
    // decoder drifts into ungrounded surface priors on unseen numbers/identifiers, anchor onto
    // Broca's selected `<CITE_k>` indices and stream exact extractive MMR spans!
    if is_real_wp && !is_broca_chat_faithful(&full_text, raw_input, &raw_bodies) {
        if !query_overlaps_passages(raw_input, &raw_bodies) {
            return Ok(Some((String::new(), true, Vec::new())));
        }
        let selected_items: Vec<Value> = if !out.cited_indices.is_empty() {
            out.cited_indices
                .iter()
                .filter_map(|&i| recall_items.get(i).cloned())
                .collect()
        } else {
            recall_items.iter().take(cite_count).cloned().collect()
        };
        let (mmr_text, mmr_cites) =
            synthesize_mmr_from_recall_array(raw_input, &selected_items, 2, 0.72);
        for (wi, word) in mmr_text.split_whitespace().enumerate() {
            let chunk = if wi == 0 {
                word.to_string()
            } else {
                format!(" {word}")
            };
            on_event(RelayStreamEvent::Token { text: chunk });
        }
        let final_cites = if mmr_cites.is_empty() {
            used
        } else {
            mmr_cites
        };
        return Ok(Some((mmr_text, false, final_cites)));
    }

    for p in pieces {
        on_event(RelayStreamEvent::Token { text: p });
    }
    Ok(Some((full_text, false, used)))
}

#[cfg(feature = "embeddings")]
fn is_broca_chat_faithful(answer: &str, query: &str, passages: &[String]) -> bool {
    let mut evidence = query.to_ascii_lowercase();
    for p in passages {
        evidence.push(' ');
        evidence.push_str(&p.to_ascii_lowercase());
    }

    // Strip `[#1234abcd]` citation badges before checking factual tokens:
    let mut cleaned = String::with_capacity(answer.len());
    let mut skip_bracket = false;
    for ch in answer.chars() {
        if ch == '[' {
            skip_bracket = true;
            continue;
        }
        if skip_bracket {
            if ch == ']' {
                skip_bracket = false;
            }
            continue;
        }
        cleaned.push(ch.to_ascii_lowercase());
    }

    const STOP: &[&str] = &[
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "been", "have",
        "has", "holds", "handles", "memory", "memories", "note", "notes", "says", "cortex",
        "status", "total", "into", "over", "under", "when", "where", "which", "while", "about",
    ];

    let mut content_total = 0usize;
    let mut content_grounded = 0usize;
    for raw_tok in cleaned.split(|c: char| !c.is_ascii_alphanumeric()) {
        if raw_tok.is_empty() {
            continue;
        }
        if raw_tok.chars().any(|c| c.is_ascii_digit()) {
            // Every single numeric token must appear verbatim in query or retrieved passages!
            if !evidence.contains(raw_tok) {
                return false;
            }
            content_total += 1;
            content_grounded += 1;
        } else if raw_tok.len() >= 4 && !STOP.contains(&raw_tok) {
            content_total += 1;
            if evidence.contains(raw_tok) {
                content_grounded += 1;
            }
        }
    }
    content_total > 0 && (content_grounded * 4 >= content_total * 3)
}

#[cfg(feature = "embeddings")]
fn query_overlaps_passages(query: &str, passages: &[String]) -> bool {
    if matches!(
        temporal::classify_temporal_recency_intent(query),
        TemporalRecencyIntent::PureChronological { .. }
    ) {
        return true;
    }
    const Q_STOP: &[&str] = &[
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "does",
        "did",
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "are",
        "was",
        "were",
        "been",
        "have",
        "has",
        "into",
        "over",
        "under",
        "about",
        "tell",
        "give",
        "show",
        "much",
        "many",
        "point",
        "recently",
        "recent",
        "lately",
        "latest",
        "newest",
        "tonight",
        "today",
        "yesterday",
        "work",
        "worked",
        "working",
    ];
    let mut corpus = String::new();
    for p in passages {
        corpus.push(' ');
        corpus.push_str(&p.to_ascii_lowercase());
    }
    let q_low = query.to_ascii_lowercase();
    let mut has_query_terms = false;
    for tok in q_low.split(|c: char| !c.is_ascii_alphanumeric()) {
        if tok.is_empty() {
            continue;
        }
        let is_num = tok.chars().any(|c| c.is_ascii_digit());
        if is_num || (tok.len() >= 3 && !Q_STOP.contains(&tok)) {
            has_query_terms = true;
            if corpus.contains(tok) {
                return true;
            }
        }
    }
    !has_query_terms
}

#[cfg(feature = "embeddings")]
fn extract_full_save_body<'a>(raw_input: &'a str, primary_span: Option<&'a str>) -> &'a str {
    let trimmed = raw_input.trim();
    let low = trimmed.to_ascii_lowercase();
    let stripped = [
        "remember that ",
        "remember: ",
        "remember ",
        "save note: ",
        "save that ",
        "note: ",
        "store: ",
        "husk at ",
    ]
    .iter()
    .find_map(|pfx| low.strip_prefix(pfx).map(|_| &trimmed[pfx.len()..]))
    .unwrap_or(trimmed)
    .trim();

    match primary_span {
        Some(sp) if sp.len() * 5 >= stripped.len() * 4 => sp,
        _ => stripped,
    }
}

#[cfg(feature = "embeddings")]
fn compile_wernicke_prediction(
    pred: &cerebro_infer::WernickePrediction,
    verb: SlmVerb,
    raw_input: &str,
    hint: Option<&str>,
    agent_id: Option<&str>,
    session: &RelaySession,
) -> anyhow::Result<BytecodePlan> {
    use cerebro_infer::{WernickeOpcode, WernickeSlotRole};

    const MEM_TYPES: [&str; 6] = [
        "episodic",
        "semantic",
        "procedural",
        "affective",
        "prospective",
        "schematic",
    ];
    const LINK_TYPES: [&str; 9] = [
        "temporal",
        "causal",
        "semantic",
        "affective",
        "contextual",
        "contradicts",
        "supports",
        "derived_from",
        "part_of",
    ];

    let primary_span = pred.spans[WernickeSlotRole::PrimaryText as usize]
        .as_ref()
        .map(|s| s.text.as_str())
        .filter(|s| !s.is_empty());
    let secondary_span = pred.spans[WernickeSlotRole::SecondaryTarget as usize]
        .as_ref()
        .map(|s| s.text.as_str())
        .filter(|s| !s.is_empty());
    let tag_span = pred.spans[WernickeSlotRole::TagList as usize]
        .as_ref()
        .map(|s| s.text.as_str())
        .filter(|s| !s.is_empty());
    let path_span = pred.spans[WernickeSlotRole::FilePath as usize]
        .as_ref()
        .map(|s| s.text.as_str())
        .filter(|s| !s.is_empty());

    let low_input = raw_input.to_ascii_lowercase();

    // Select the highest-scoring opcode permissible under `verb`:
    let chosen_tool: &str = match verb {
        SlmVerb::Ask => {
            // Pick highest-logit `Read` tool (`0..67`) while gating specialist non-recall tools
            // (`cognitive_bootstrap`, `search_vision`, `find_matching_schemas`, `session_recall`)
            // so general factual questions route cleanly to `recall` + `Broca-32M` FiD synthesis!
            let mut best_tool = "recall";
            let mut best_logit = f32::NEG_INFINITY;
            for (idx, &tname) in ALL_67_TOOL_NAMES.iter().enumerate() {
                if classify_tool_safety(tname, &json!({})).ok() != Some(ToolSafetyTier::Read) {
                    continue;
                }
                let specialist_allowed = match tname {
                    "cognitive_bootstrap" => contains_any(
                        &low_input,
                        &[
                            "bootstrap",
                            "orient",
                            "context block",
                            "boot block",
                            "session boot",
                        ],
                    ),
                    "search_vision" => contains_any(
                        &low_input,
                        &[
                            "image",
                            "images",
                            "photo",
                            "photos",
                            "screenshot",
                            "picture",
                            "visual search",
                            "search vision",
                        ],
                    ),
                    "find_matching_schemas" => contains_any(
                        &low_input,
                        &["schema", "schemas", "principle", "principles"],
                    ),
                    "session_recall" => contains_any(
                        &low_input,
                        &[
                            "session",
                            "handover",
                            "yesterday",
                            "last time",
                            "where was i",
                        ],
                    ),
                    "cortex_stats" | "memory_graph_stats" => contains_any(
                        &low_input,
                        &[
                            "stat", "status", "how many", "total", "count", "overview", "topology",
                            "platonic", "jepa", "graph",
                        ],
                    ),
                    "memory_health" | "activation_at_risk" => contains_any(
                        &low_input,
                        &["health", "isolated", "risk", "decay", "forget", "stale"],
                    ),
                    "dream_status" => low_input.contains("dream"),
                    "emotional_summary" => contains_any(
                        &low_input,
                        &["emotion", "valence", "arousal", "affect", "mood"],
                    ),
                    "activation_heatmap" => {
                        contains_any(&low_input, &["heatmap", "layer distribution", "activation"])
                    }
                    "audit_summary" | "query_audit" => low_input.contains("audit"),
                    "list_agents" => low_input.contains("agent"),
                    "list_tags" | "find_by_tags" => contains_any(&low_input, &["tag", "#"]),
                    "list_threads" | "get_thread_memories" => low_input.contains("thread"),
                    "list_intentions" => {
                        contains_any(&low_input, &["intention", "goal", "todo", "pending"])
                    }
                    "list_procedures" | "find_relevant_procedures" => {
                        contains_any(&low_input, &["procedure", "skill", "workflow", "how to"])
                    }
                    "list_episodes" | "get_episode" | "get_episode_memories" => {
                        low_input.contains("episode")
                    }
                    "list_deleted" => contains_any(&low_input, &["deleted", "trash"]),
                    "check_inbox" => contains_any(&low_input, &["inbox", "message"]),
                    "check_near_duplicates" => low_input.contains("duplicate"),
                    "export_memories" => low_input.contains("export"),
                    "get_memory" => {
                        raw_input.contains('$')
                            || contains_any(&low_input, &["get memory", "inspect ", "memory #"])
                    }
                    "memory_neighbors" | "common_neighbors" => contains_any(
                        &low_input,
                        &["neighbor", "connected", "linked", "shared link"],
                    ),
                    "find_path" => contains_any(&low_input, &["path", "route between"]),
                    "activation_curve" => contains_any(&low_input, &["curve", "forgetting curve"]),
                    "get_memory_versions" => contains_any(&low_input, &["version", "history"]),
                    "get_schema_sources" => {
                        contains_any(&low_input, &["schema source", "sources of schema"])
                    }
                    _ => true,
                };
                if !specialist_allowed {
                    continue;
                }
                let l = pred
                    .opcode_logits
                    .get(idx)
                    .copied()
                    .unwrap_or(f32::NEG_INFINITY);
                if l > best_logit {
                    best_logit = l;
                    best_tool = tname;
                }
            }
            best_tool
        }
        SlmVerb::Save => match pred.opcode {
            WernickeOpcode::Tool(idx) => {
                let cand = ALL_67_TOOL_NAMES
                    .get(idx as usize)
                    .copied()
                    .unwrap_or("remember");
                let low = raw_input.to_ascii_lowercase();
                let hint_low = hint.unwrap_or("").to_ascii_lowercase();
                if cand == "session_save"
                    && !contains_any(
                        &low,
                        &["session", "handover", "checkpoint", "wrap-up", "wrap up"],
                    )
                    && !hint_low.contains("session")
                {
                    "remember"
                } else if matches!(
                    cand,
                    "remember"
                        | "memory_store"
                        | "store_intention"
                        | "store_procedure"
                        | "session_save"
                        | "create_schema"
                ) {
                    cand
                } else {
                    "remember"
                }
            }
            _ => "remember",
        },
        SlmVerb::Act => {
            // Check unambiguous clause-head action patterns first so multi-step clauses
            // ("Store a procedural fix...", "link that new note...", "resolve my open... intention",
            //  "close the active... episode") never misroute to single-slot `remember`/`recall`:
            let is_resolve_intent = low_input.starts_with("resolve_intention")
                || ((low_input.contains("resolve ")
                    || low_input.contains("complete ")
                    || (low_input.contains("mark ") && low_input.contains("resolved")))
                    && low_input.contains("intention"));
            let is_end_ep = low_input.starts_with("episode_end")
                || ((low_input.contains("close ")
                    || low_input.contains("end ")
                    || low_input.contains("finish "))
                    && low_input.contains("episode")
                    && !low_input.starts_with("start ")
                    && !low_input.starts_with("begin "));
            let is_assoc = low_input.starts_with("link ")
                || low_input.starts_with("connect ")
                || low_input.starts_with("associate ")
                || low_input.starts_with("associate:");
            let is_store_proc = low_input.starts_with("store_procedure")
                || ((low_input.starts_with("store ")
                    || low_input.starts_with("save ")
                    || low_input.starts_with("log ")
                    || low_input.starts_with("record "))
                    && contains_any(&low_input, &["procedural ", "procedure ", "how-to "]));
            let is_log_note = low_input.starts_with("remember:")
                || ((low_input.starts_with("log a ")
                    || low_input.starts_with("record a ")
                    || low_input.starts_with("save a ")
                    || low_input.starts_with("store a "))
                    && !is_store_proc);

            if is_resolve_intent || is_end_ep || is_assoc || is_store_proc || is_log_note {
                let mut fb = plan_rule_lite(verb, raw_input, hint, agent_id, session)?;
                fb.engine = "wernicke_1.5m".to_string();
                return Ok(fb);
            }

            match pred.opcode {
                WernickeOpcode::Tool(idx) => {
                    let cand = ALL_67_TOOL_NAMES
                        .get(idx as usize)
                        .copied()
                        .unwrap_or("recall");
                    let explicit_act_cmd = contains_any(
                        &low_input,
                        &[
                            "delete ",
                            "purge ",
                            "forget ",
                            "remove ",
                            "trash ",
                            "empty trash",
                            "rename tag",
                            "merge tag",
                            "restore ",
                            "dream",
                            "ingest ",
                            "prune ",
                        ],
                    );
                    if explicit_act_cmd
                        && matches!(
                            cand,
                            "remember"
                                | "memory_store"
                                | "session_save"
                                | "store_intention"
                                | "store_procedure"
                                | "create_schema"
                                | "recall"
                                | "memory_search"
                        )
                    {
                        let mut fb = plan_rule_lite(verb, raw_input, hint, agent_id, session)?;
                        fb.engine = "wernicke_1.5m".to_string();
                        return Ok(fb);
                    }
                    cand
                }
                _ => {
                    let mut fb = plan_rule_lite(verb, raw_input, hint, agent_id, session)?;
                    fb.engine = "wernicke_1.5m".to_string();
                    return Ok(fb);
                }
            }
        }
    };

    let tags_vec: Vec<String> = tag_span
        .map(|ts| {
            ts.split(|c: char| c.is_whitespace() || c == ',')
                .map(|w| w.trim().trim_start_matches('#'))
                .filter(|w| !w.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let session_has_reg = |sym: &str| -> bool {
        match sym {
            "$LAST_SAVED" => session.last_saved.is_some(),
            "$ACTIVE_EPISODE" => session.active_episode.is_some(),
            _ => {
                if let Some(r) = sym.strip_prefix("$RECALL_") {
                    r.parse::<usize>()
                        .ok()
                        .is_some_and(|k| k < session.last_recalled.len())
                } else if let Some(r) = sym.strip_prefix("$INTENT_") {
                    r.parse::<usize>()
                        .ok()
                        .is_some_and(|k| k < session.last_intentions.len())
                } else {
                    false
                }
            }
        }
    };

    let looks_like_entity_id = |s: &str| -> bool {
        let t = s.trim().trim_start_matches('#');
        t.len() >= 6
            && !t.contains(char::is_whitespace)
            && t.chars().all(|c| c.is_ascii_hexdigit() || c == '-')
    };

    let explicit_regs: Vec<&'static str> = {
        const KNOWN_REGS: &[&str] = &[
            "$LAST_SAVED",
            "$ACTIVE_EPISODE",
            "$RECALL_0",
            "$RECALL_1",
            "$RECALL_2",
            "$RECALL_3",
            "$RECALL_4",
            "$RECALL_5",
            "$RECALL_6",
            "$RECALL_7",
            "$INTENT_0",
            "$INTENT_1",
            "$INTENT_2",
            "$INTENT_3",
        ];
        let up = raw_input.to_ascii_uppercase();
        let mut hits: Vec<(usize, &'static str)> = Vec::new();
        for &kr in KNOWN_REGS {
            for (pos, _) in up.match_indices(kr) {
                let after = up[pos + kr.len()..].chars().next();
                if !after.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
                    hits.push((pos, kr));
                }
            }
        }
        hits.sort_by_key(|&(pos, _)| pos);
        hits.into_iter().map(|(_, kr)| kr).collect()
    };

    let resolve_entity_with_explicit = |explicit_opt: Option<&str>,
                                        reg: cerebro_infer::WernickeRegCode,
                                        span_opt: Option<&str>,
                                        default_reg: &str|
     -> Option<String> {
        if let Some(exp) = explicit_opt {
            if session_has_reg(exp) {
                return Some(exp.to_string());
            }
        }
        if let Some(sym) = reg.symbolic_placeholder() {
            if session_has_reg(sym) {
                return Some(sym.to_string());
            }
        }
        if let Some(sp) = span_opt {
            if looks_like_entity_id(sp) {
                return Some(sp.trim().trim_start_matches('#').to_string());
            }
        }
        if session_has_reg(default_reg) {
            return Some(default_reg.to_string());
        }
        if default_reg != "$ACTIVE_EPISODE" {
            if session.last_saved.is_some() {
                return Some("$LAST_SAVED".to_string());
            }
            if !session.last_recalled.is_empty() {
                return Some("$RECALL_0".to_string());
            }
        }
        None
    };

    let resolve_entity = |reg: cerebro_infer::WernickeRegCode,
                          span_opt: Option<&str>,
                          default_reg: &str|
     -> Option<String> {
        resolve_entity_with_explicit(explicit_regs.first().copied(), reg, span_opt, default_reg)
    };

    let resolve_distinct_pair =
        |span_a: Option<&str>, span_b: Option<&str>| -> Option<(String, String)> {
            let a = resolve_entity_with_explicit(
                explicit_regs.first().copied(),
                pred.src_reg,
                span_a,
                "$RECALL_0",
            )?;
            let mut b = resolve_entity_with_explicit(
                explicit_regs.get(1).copied(),
                pred.dst_reg,
                span_b,
                "$LAST_SAVED",
            )?;
            let resolve_val = |tok: &str| -> Option<&str> {
                match tok {
                    "$LAST_SAVED" => session.last_saved.as_ref().map(|m| m.0.as_str()),
                    _ => tok
                        .strip_prefix("$RECALL_")
                        .and_then(|r| r.parse::<usize>().ok())
                        .and_then(|k| session.last_recalled.get(k).map(|m| m.0.as_str())),
                }
            };
            let same_target = a == b
                || match (resolve_val(&a), resolve_val(&b)) {
                    (Some(va), Some(vb)) => va == vb,
                    _ => false,
                };
            if same_target {
                let va = resolve_val(&a).unwrap_or(a.as_str());
                for cand in ["$LAST_SAVED", "$RECALL_0", "$RECALL_1", "$RECALL_2"] {
                    if session_has_reg(cand) && resolve_val(cand).is_some_and(|vc| vc != va) {
                        b = cand.to_string();
                        break;
                    }
                }
            }
            let still_same = a == b
                || match (resolve_val(&a), resolve_val(&b)) {
                    (Some(va), Some(vb)) => va == vb,
                    _ => false,
                };
            (!still_same).then_some((a, b))
        };

    let fallback_for_missing_entity = || -> anyhow::Result<BytecodePlan> {
        if verb == SlmVerb::Ask {
            let mut args = json!({ "query": raw_input, "top_k": 5 });
            stamp_agent_id(&mut args, agent_id);
            Ok(BytecodePlan {
                engine: "wernicke_1.5m".to_string(),
                ops: vec![PlannedOp {
                    tool: "recall".to_string(),
                    args,
                }],
            })
        } else {
            let mut fb = plan_rule_lite(verb, raw_input, hint, agent_id, session)?;
            fb.engine = "wernicke_1.5m".to_string();
            Ok(fb)
        }
    };

    let mut args = match chosen_tool {
        "recall" | "memory_search" | "session_recall" => json!({
            "query": primary_span.unwrap_or(raw_input),
            "top_k": 5,
        }),
        "search_vision" => json!({
            "query": primary_span.unwrap_or(raw_input),
            "k": 5,
        }),
        "cortex_stats" | "memory_health" | "memory_graph_stats" | "dream_status"
        | "emotional_summary" | "activation_heatmap" | "audit_summary" | "list_agents"
        | "list_tags" | "list_threads" | "purge_all_deleted" => json!({}),
        "list_intentions"
        | "list_procedures"
        | "list_schemas"
        | "list_episodes"
        | "list_deleted"
        | "export_memories"
        | "query_audit"
        | "check_inbox"
        | "activation_at_risk"
        | "check_near_duplicates" => json!({ "limit": 10 }),
        "find_by_tags" => {
            let t = if !tags_vec.is_empty() {
                tags_vec
            } else {
                vec![primary_span.unwrap_or(raw_input).to_string()]
            };
            json!({ "tags": t, "limit": 10 })
        }
        "find_relevant_procedures" => json!({
            "query": primary_span.unwrap_or(raw_input),
            "tags": tags_vec,
            "limit": 5,
        }),
        "find_matching_schemas" => json!({
            "tags": tags_vec,
            "concepts": [primary_span.unwrap_or(raw_input)],
            "limit": 5,
        }),
        "cognitive_bootstrap" => json!({
            "query": primary_span.unwrap_or(raw_input),
            "mode": "standard",
        }),
        "resolve_intention" => {
            let target = if let Some(exp) = explicit_regs
                .first()
                .copied()
                .filter(|r| session_has_reg(r))
            {
                Some(exp.to_string())
            } else if let Some(sym) = pred
                .src_reg
                .symbolic_placeholder()
                .filter(|s| s.starts_with("$INTENT_") && session_has_reg(s))
            {
                Some(sym.to_string())
            } else if let Some(sp) = primary_span.filter(|s| looks_like_entity_id(s)) {
                Some(sp.trim().trim_start_matches('#').to_string())
            } else if !session.last_intentions.is_empty() {
                Some("$INTENT_0".to_string())
            } else {
                resolve_entity(pred.src_reg, primary_span, "$INTENT_0")
            };
            let Some(target) = target else {
                return fallback_for_missing_entity();
            };
            json!({ "memory_id": target })
        }
        "get_memory"
        | "memory_neighbors"
        | "activation_curve"
        | "get_memory_versions"
        | "delete_memory"
        | "restore_memory"
        | "purge_memory"
        | "share_memory" => {
            let Some(target) = resolve_entity(pred.src_reg, primary_span, "$LAST_SAVED") else {
                return fallback_for_missing_entity();
            };
            json!({ "memory_id": target })
        }
        "get_schema_sources" => {
            let Some(target) = resolve_entity(pred.src_reg, primary_span, "$LAST_SAVED") else {
                return fallback_for_missing_entity();
            };
            json!({ "schema_id": target })
        }
        "common_neighbors" => {
            let Some((a, b)) = resolve_distinct_pair(primary_span, secondary_span) else {
                return fallback_for_missing_entity();
            };
            json!({ "memory_id_a": a, "memory_id_b": b })
        }
        "find_path" => {
            let Some((a, b)) = resolve_distinct_pair(primary_span, secondary_span) else {
                return fallback_for_missing_entity();
            };
            json!({ "source_id": a, "target_id": b })
        }
        "associate" => {
            let Some((src, dst)) = resolve_distinct_pair(primary_span, secondary_span) else {
                return fallback_for_missing_entity();
            };
            let lt = LINK_TYPES
                .get(pred.link_type_idx)
                .copied()
                .unwrap_or("semantic");
            json!({
                "source_id": src,
                "target_id": dst,
                "link_type": lt,
                "weight": (pred.salience as f64).clamp(0.2, 1.0),
            })
        }
        "remember" | "memory_store" => {
            let src_body = if verb == SlmVerb::Save {
                extract_full_save_body(raw_input, primary_span)
            } else {
                primary_span.unwrap_or(raw_input)
            };
            let body = ensure_min_content_len(src_body);
            let mt = MEM_TYPES
                .get(pred.mem_type_idx)
                .copied()
                .unwrap_or("episodic");
            let mut obj = json!({
                "content": body,
                "memory_type": mt,
                "salience": (pred.salience as f64).clamp(0.1, 1.0),
            });
            if !tags_vec.is_empty() {
                obj["tags"] = json!(tags_vec);
            }
            if hint.is_some_and(|h| h.to_ascii_lowercase().contains("private")) {
                obj["visibility"] = json!("private");
            }
            obj
        }
        "session_save" => {
            let src_body = if verb == SlmVerb::Save {
                extract_full_save_body(raw_input, primary_span)
            } else {
                primary_span.unwrap_or(raw_input)
            };
            let body = ensure_min_content_len(src_body);
            json!({
                "session_summary": body,
                "priority": "MEDIUM",
            })
        }
        "store_intention" | "store_procedure" | "create_schema" => {
            let src_body = if verb == SlmVerb::Save {
                extract_full_save_body(raw_input, primary_span)
            } else {
                primary_span.unwrap_or(raw_input)
            };
            let body = ensure_min_content_len(src_body);
            let mut obj = json!({
                "content": body,
                "salience": (pred.salience as f64).clamp(0.1, 1.0),
            });
            if !tags_vec.is_empty() {
                obj["tags"] = json!(tags_vec);
            }
            obj
        }
        "update_memory" => {
            let Some(target) = resolve_entity(pred.src_reg, secondary_span, "$LAST_SAVED") else {
                return fallback_for_missing_entity();
            };
            let mut obj = json!({ "memory_id": target });
            if let Some(body) = primary_span {
                obj["content"] = json!(ensure_min_content_len(body));
            }
            if !tags_vec.is_empty() {
                obj["tags"] = json!(tags_vec);
            }
            obj
        }
        "episode_start" => json!({ "title": primary_span.unwrap_or(raw_input) }),
        "episode_add_step" => {
            let Some(ep) = resolve_entity(pred.src_reg, secondary_span, "$ACTIVE_EPISODE") else {
                return fallback_for_missing_entity();
            };
            json!({
                "episode_id": ep,
                "description": primary_span.unwrap_or(raw_input),
            })
        }
        "episode_end" | "get_episode" | "get_episode_memories" => {
            let Some(ep) = resolve_entity(pred.src_reg, primary_span, "$ACTIVE_EPISODE") else {
                return fallback_for_missing_entity();
            };
            json!({ "episode_id": ep })
        }
        "ingest_file" => json!({
            "file_path": path_span.or(primary_span).unwrap_or(raw_input),
            "tags": tags_vec,
        }),
        "dream_run" => {
            let low = raw_input.to_ascii_lowercase();
            let paid = contains_any(&low, &["with llm", "full llm", "cloud dream", "paid"]);
            json!({ "max_llm_calls": if paid { 20 } else { 0 } })
        }
        "delete_tag" => json!({
            "tag": tag_span.or(primary_span).unwrap_or(raw_input).trim_start_matches('#'),
        }),
        _ => {
            let mut fb = plan_rule_lite(verb, raw_input, hint, agent_id, session)?;
            fb.engine = "wernicke_1.5m".to_string();
            return Ok(fb);
        }
    };

    stamp_agent_id(&mut args, agent_id);
    Ok(BytecodePlan::single("wernicke_1.5m", chosen_tool, args))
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
        || low.starts_with("store_procedure")
        || low.starts_with("how to ")
        || low.starts_with("a procedural ")
        || low.starts_with("procedural ")
        || contains_any(
            low,
            &[
                "store a procedural ",
                "save a procedural ",
                "log a procedural ",
                "record a procedural ",
            ],
        );
    if is_procedure {
        let clean = strip_leading_prefix(
            input,
            &[
                "store_procedure:",
                "store_procedure ",
                "procedure:",
                "store a procedural fix that ",
                "save a procedural rule to ",
                "store a procedural safeguard to ",
                "save a procedural ",
                "store a procedural ",
                "a procedural fix that ",
                "a procedural rule to ",
                "a procedural safeguard to ",
                "a procedural ",
                "procedural ",
            ],
        );
        let mut args = json!({
            "content": ensure_min_content_len(clean),
        });
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "store_procedure", args));
    }

    let inferred_type = if hint_low.contains("semantic")
        || low.starts_with("fact:")
        || low.starts_with("a semantic ")
        || low.starts_with("semantic ")
    {
        Some("semantic")
    } else if hint_low.contains("affective") {
        Some("affective")
    } else if hint_low.contains("episodic") {
        Some("episodic")
    } else {
        None
    };

    let clean_note_body = strip_leading_prefix(
        input,
        &[
            "a semantic note that ",
            "a semantic finding that ",
            "a semantic fact that ",
            "a semantic ",
            "a note that ",
            "note that ",
        ],
    );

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
        "content": ensure_min_content_len(clean_note_body),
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
    if low.starts_with("episode_end")
        || contains_any(low, &["end episode", "close episode", "finish episode"])
        || ((low.contains("end ") || low.contains("close ") || low.contains("finish "))
            && low.contains("episode"))
    {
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
    if low.starts_with("resolve_intention")
        || contains_any(
            low,
            &[
                "resolve intention",
                "complete intention",
                "mark intention done",
                "finish intention",
            ],
        )
        || ((low.contains("resolve ")
            || low.contains("complete ")
            || (low.contains("mark ") && low.contains("resolved")))
            && low.contains("intention"))
    {
        let explicit_intent = extract_explicit_ids(input)
            .into_iter()
            .find(|id| !id.eq_ignore_ascii_case("$LAST_SAVED"));
        let target = explicit_intent.unwrap_or_else(|| "$INTENT_0".to_string());
        let mut args = json!({ "memory_id": target });
        stamp_agent_id(&mut args, agent_id);
        return Ok(BytecodePlan::single("rule_lite", "resolve_intention", args));
    }

    // 6. Associative linking (`link X to Y` / coreference registers):
    if contains_any(low, &["link ", "associate ", "associate:", "connect "]) {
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

    // 7. Fallback to additive save if prefixed with `remember`/`save`/`store`/`log`/`record`, else read-only recall:
    if contains_any(
        low,
        &[
            "remember:",
            "remember ",
            "store_procedure",
            "save ",
            "store ",
            "log a ",
            "log ",
            "record a ",
            "record ",
        ],
    ) {
        if low.starts_with("store_procedure") {
            return plan_save_rule_lite(input, low, Some("procedure"), agent_id);
        }
        let body = strip_leading_prefix(
            input,
            &[
                "remember:",
                "remember that ",
                "remember ",
                "save note ",
                "save ",
                "store ",
                "log ",
                "record ",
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
            &[
                "first result",
                "first hit",
                "top result",
                "top hit",
                "first recalled",
                "our recalled",
                "the recalled",
                "recalled ",
            ],
            "$RECALL_0",
        ),
        (
            &["second result", "second hit", "second recalled"],
            "$RECALL_1",
        ),
        (
            &["third result", "third hit", "third recalled"],
            "$RECALL_2",
        ),
        (
            &[
                "what i just saved",
                "last saved",
                "just saved",
                "that new note",
                "that new ",
                "new note",
                "link it ",
                "connect it ",
                "associate it ",
            ],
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

/// Quote/backtick/paren-depth-safe coordinate action clause decomposer for `SlmVerb::Act` (`D22` Slice `E3`).
///
/// Splits a single multi-clause compound command into `2..=4` atomic action strings **iff**
/// top-level clause delimiters (`, and `, `, then `, `; `, `, `) are followed immediately by an
/// unambiguous action verb phrase (`link `, `connect `, `resolve `, `close `, `delete `, etc.).
/// Never splits inside `"..."`, `` `...` ``, or `(...)`, and never splits ordinary technical
/// comma lists (`"fastembed, ort, and sqlite-vec"`).
pub fn split_compound_act_clauses(input: &str) -> Option<Vec<String>> {
    const ACTION_CLAUSE_HEADS: &[&str] = &[
        "link ",
        "connect ",
        "associate ",
        "resolve ",
        "complete ",
        "mark ",
        "close ",
        "end ",
        "finish ",
        "delete ",
        "purge ",
        "forget ",
        "remove ",
        "prune ",
        "rename tag ",
        "merge tag ",
        "share ",
        "start episode ",
        "begin episode ",
        "add step ",
        "run dream",
        "dream ",
        "store a ",
        "save a ",
        "remember ",
        "log a ",
        "record a ",
    ];
    const DELIMS: &[&str] = &[
        ", and then ",
        "; and then ",
        ", then ",
        "; then ",
        "; and ",
        ", and ",
        "; ",
        ", ",
    ];

    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    let low = trimmed.to_ascii_lowercase();
    let bytes = trimmed.as_bytes();
    let mut in_dquote = false;
    let mut in_backtick = false;
    let mut paren_depth = 0usize;
    let mut parts: Vec<String> = Vec::new();
    let mut seg_start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i = (i + 2).min(bytes.len());
            continue;
        }
        if b == b'"' && !in_backtick {
            in_dquote = !in_dquote;
            i += 1;
            continue;
        }
        if b == b'`' && !in_dquote {
            in_backtick = !in_backtick;
            i += 1;
            continue;
        }
        if !in_dquote && !in_backtick {
            if b == b'(' || b == b'[' || b == b'{' {
                paren_depth += 1;
                i += 1;
                continue;
            }
            if b == b')' || b == b']' || b == b'}' {
                paren_depth = paren_depth.saturating_sub(1);
                i += 1;
                continue;
            }
            if paren_depth == 0 && parts.len() < 3 {
                let rem_low = &low[i..];
                if let Some(&delim) = DELIMS.iter().find(|&&d| rem_low.starts_with(d)) {
                    let rhs_start = i + delim.len();
                    let rhs_low = low[rhs_start..].trim_start();
                    if ACTION_CLAUSE_HEADS.iter().any(|&h| rhs_low.starts_with(h)) {
                        let lhs = trimmed[seg_start..i].trim();
                        if lhs.len() >= 6 {
                            parts.push(lhs.to_string());
                            seg_start = rhs_start;
                            i = rhs_start;
                            continue;
                        }
                    }
                }
            }
        }
        i += 1;
    }

    if parts.is_empty() {
        return None;
    }
    let tail = trimmed[seg_start..].trim();
    if !tail.is_empty() {
        parts.push(tail.to_string());
    }
    (parts.len() >= 2).then_some(parts)
}

fn rewrite_intra_plan_register_in_value(val: &mut Value, from_reg: &str, to_step_wire: &str) {
    match val {
        Value::String(s) => {
            if s.trim().eq_ignore_ascii_case(from_reg) {
                *s = to_step_wire.to_string();
            }
        }
        Value::Array(arr) => {
            for item in arr {
                rewrite_intra_plan_register_in_value(item, from_reg, to_step_wire);
            }
        }
        Value::Object(map) => {
            for (_, v) in map.iter_mut() {
                rewrite_intra_plan_register_in_value(v, from_reg, to_step_wire);
            }
        }
        _ => {}
    }
}

/// Hydrate empty `$ACTIVE_EPISODE` and `$INTENT_0..3` registers from SQLite when an agent resumes
/// or enters `cerebro_act` in a fresh `RelaySession` while open episodes / intentions already exist in SQLite.
async fn hydrate_missing_act_registers_from_sqlite(
    brain: &Arc<CerebroCortex>,
    scope: &VisibilityScope,
    agent_id: Option<&str>,
    session_snap: &mut RelaySession,
) {
    if session_snap.active_episode.is_none() {
        if let Ok(eps) = brain
            .storage
            .read()
            .await
            .sqlite
            .list_episodes(agent_id, 8)
            .await
        {
            if let Some(open_id) = eps.iter().find_map(|ep| {
                let ended = ep.get("ended_at").is_some_and(|v| !v.is_null());
                if !ended {
                    ep.get("id").and_then(Value::as_str).map(str::to_string)
                } else {
                    None
                }
            }) {
                session_snap.active_episode = Some(open_id);
            }
        }
    }
    if session_snap.last_intentions.is_empty() {
        if let Ok(nodes) = brain.prefrontal.list_intentions(brain, 0.0, 4, scope).await {
            if !nodes.is_empty() {
                session_snap.record_intentions(nodes.into_iter().map(|n| n.id).collect());
            }
        }
    }
}

/// Phase 1 of Two-Phase Atomic Multi-Step `cerebro_act` Compilation (`D22` Slice `E3`, `PAPER-MSG-010` §3 Lock #1):
///
/// Compiles `2..=4` micro-steps sequentially against a simulated [`RelaySession`] (`0` SQLite writes!),
/// binding intra-batch `$LAST_SAVED` / `$ACTIVE_EPISODE` references directly to `$STEP_OUT_0..3`
/// so Phase 2 (`Guard-Check-All`) inspects every compiled opcode before Step 0 executes.
async fn compile_multistep_act_plan(
    brain: &Arc<CerebroCortex>,
    scope: &VisibilityScope,
    steps: &[String],
    hint: Option<&str>,
    agent_id: Option<&str>,
    initial_session: &RelaySession,
    is_cancelled: &Arc<dyn Fn() -> bool + Send + Sync>,
) -> anyhow::Result<BytecodePlan> {
    let mut sim_session = initial_session.clone();
    let mut combined_ops: Vec<PlannedOp> = Vec::with_capacity(steps.len().min(4));
    let mut latest_mem_step: Option<usize> = None;
    let mut latest_ep_step: Option<usize> = None;
    let mut dominant_engine = "rule_lite".to_string();

    for step_raw in steps.iter().take(4) {
        let step_txt = step_raw.trim();
        if step_txt.is_empty() || combined_ops.len() >= 4 {
            continue;
        }
        let (sub_plan, _) = try_plan_neural(
            brain,
            scope,
            SlmVerb::Act,
            step_txt,
            hint,
            agent_id,
            &sim_session,
            is_cancelled,
        )
        .await
        .unwrap_or_else(|_| {
            (
                plan_rule_lite(SlmVerb::Act, step_txt, hint, agent_id, &sim_session)
                    .unwrap_or_else(|_| {
                        BytecodePlan::single(
                            "rule_lite",
                            "recall",
                            json!({"query": step_txt, "top_k": 5}),
                        )
                    }),
                NeuralTurnCache::default(),
            )
        });

        if sub_plan.engine == "striatum_trm"
            || (sub_plan.engine == "broca_32m" && dominant_engine != "striatum_trm")
            || (sub_plan.engine == "wernicke_1.5m" && dominant_engine == "rule_lite")
        {
            dominant_engine = sub_plan.engine.clone();
        }

        for mut op in sub_plan.ops {
            if combined_ops.len() >= 4 {
                break;
            }
            if let Some(prev_m) = latest_mem_step {
                let wire = format!("$STEP_OUT_{prev_m}");
                rewrite_intra_plan_register_in_value(&mut op.args, "$LAST_SAVED", &wire);
            }
            if let Some(prev_ep) = latest_ep_step {
                let wire = format!("$STEP_OUT_{prev_ep}");
                rewrite_intra_plan_register_in_value(&mut op.args, "$ACTIVE_EPISODE", &wire);
            }

            let cur_idx = combined_ops.len();
            match op.tool.as_str() {
                "remember" | "memory_store" | "session_save" | "store_intention"
                | "store_procedure" | "create_schema" => {
                    latest_mem_step = Some(cur_idx);
                    sim_session.last_saved = Some(MemoryId(format!("$STEP_OUT_{cur_idx}")));
                    if op.tool == "store_intention" && sim_session.last_intentions.is_empty() {
                        sim_session
                            .last_intentions
                            .push(MemoryId(format!("$STEP_OUT_{cur_idx}")));
                    }
                }
                "episode_start" => {
                    latest_ep_step = Some(cur_idx);
                    sim_session.active_episode = Some(format!("$STEP_OUT_{cur_idx}"));
                }
                "episode_end" => {
                    latest_ep_step = None;
                    sim_session.active_episode = None;
                }
                _ => {}
            }
            combined_ops.push(op);
        }
    }

    if combined_ops.is_empty() {
        anyhow::bail!("multi-step cerebro_act produced zero executable operations");
    }

    Ok(BytecodePlan {
        engine: dominant_engine,
        ops: combined_ops,
    })
}

#[cfg(all(test, feature = "embeddings"))]
mod b1_wernicke_relay_tests {
    use super::*;
    use crate::config::Config;
    use cerebro_infer::{
        pack_safetensors_bytes_to_q8, BertActKind, BertConfig, BertJepaEncoder, BertNormKind,
        MmapWeights, WernickeConfig, WernickeRouter, WordPieceTokenizer, WERNICKE_NUM_FAMILIES,
        WERNICKE_NUM_LINK_TYPES, WERNICKE_NUM_MEM_TYPES, WERNICKE_NUM_OPCODES,
        WERNICKE_NUM_PTR_SLOTS, WERNICKE_NUM_REG_CODES,
    };
    use std::collections::HashMap;
    use tempfile::TempDir;

    fn st_bytes(tensors: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut off = 0usize;
        let mut body = Vec::new();
        for &(name, shape, data) in tensors {
            let end = off + data.len() * 4;
            for &v in data {
                body.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                name.to_string(),
                json!({"dtype": "F32", "shape": shape, "data_offsets": [off, end]}),
            );
            off = end;
        }
        let hb = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + hb.len() + body.len());
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(&hb);
        out.extend_from_slice(&body);
        out
    }

    fn make_synthetic_bge_and_wernicke() -> (BertJepaEncoder, WernickeRouter) {
        let mut vmap = HashMap::new();
        for (i, &t) in ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "stats", "cortex", "now"]
            .iter()
            .enumerate()
        {
            vmap.insert(t.to_string(), i as u32);
        }
        let tok = WordPieceTokenizer::from_vocab_map(vmap, 64, true).unwrap();
        let h = 384usize;
        let inter = 768usize;
        let cfg = BertConfig {
            vocab_size: 16,
            hidden_size: h,
            num_hidden_layers: 1,
            num_attention_heads: 12,
            intermediate_size: inter,
            max_position_embeddings: 64,
            layer_norm_eps: 1e-6,
            norm_kind: BertNormKind::LayerNorm,
            act_kind: BertActKind::ErfGelu,
            has_bias: true,
            pre_norm: false,
            truncate_dim: None,
        };
        let ones_h = vec![1.0f32; h];
        let zeros_h = vec![0.0f32; h];
        let zeros_i = vec![0.0f32; inter];
        let mut w_emb = vec![0.05f32; 16 * h];
        w_emb[0] = 1.0;
        let p_emb = vec![0.01f32; 64 * h];
        let tt_emb = vec![0.0f32; 2 * h];
        let z_hh = vec![0.0f32; h * h];
        let z_ih = vec![0.0f32; inter * h];
        let z_hi = vec![0.0f32; h * inter];

        let bge_q8 = pack_safetensors_bytes_to_q8(&st_bytes(&[
            ("embeddings.word_embeddings.weight", &[16, h], &w_emb),
            ("embeddings.position_embeddings.weight", &[64, h], &p_emb),
            ("embeddings.token_type_embeddings.weight", &[2, h], &tt_emb),
            ("embeddings.LayerNorm.weight", &[h], &ones_h),
            ("embeddings.LayerNorm.bias", &[h], &zeros_h),
            (
                "encoder.layer.0.attention.self.query.weight",
                &[h, h],
                &z_hh,
            ),
            ("encoder.layer.0.attention.self.query.bias", &[h], &zeros_h),
            ("encoder.layer.0.attention.self.key.weight", &[h, h], &z_hh),
            ("encoder.layer.0.attention.self.key.bias", &[h], &zeros_h),
            (
                "encoder.layer.0.attention.self.value.weight",
                &[h, h],
                &z_hh,
            ),
            ("encoder.layer.0.attention.self.value.bias", &[h], &zeros_h),
            (
                "encoder.layer.0.attention.output.dense.weight",
                &[h, h],
                &z_hh,
            ),
            (
                "encoder.layer.0.attention.output.dense.bias",
                &[h],
                &zeros_h,
            ),
            (
                "encoder.layer.0.attention.output.LayerNorm.weight",
                &[h],
                &ones_h,
            ),
            (
                "encoder.layer.0.attention.output.LayerNorm.bias",
                &[h],
                &zeros_h,
            ),
            (
                "encoder.layer.0.intermediate.dense.weight",
                &[inter, h],
                &z_ih,
            ),
            (
                "encoder.layer.0.intermediate.dense.bias",
                &[inter],
                &zeros_i,
            ),
            ("encoder.layer.0.output.dense.weight", &[h, inter], &z_hi),
            ("encoder.layer.0.output.dense.bias", &[h], &zeros_h),
            ("encoder.layer.0.output.LayerNorm.weight", &[h], &ones_h),
            ("encoder.layer.0.output.LayerNorm.bias", &[h], &zeros_h),
        ]))
        .unwrap();
        let bge = BertJepaEncoder::new(MmapWeights::from_bytes(bge_q8).unwrap(), tok, cfg).unwrap();

        let wc = WernickeConfig {
            enc_dim: 384,
            trunk_in_dim: 1216,
            hidden_dim: 128,
            mlp_dim: 256,
            ptr_dim: 64,
            rms_eps: 1e-6,
        };
        let wh = wc.hidden_dim;
        let wm = wc.mlp_dim;
        let wp = wc.ptr_dim;
        let stats_idx = ALL_67_TOOL_NAMES
            .iter()
            .position(|&n| n == "cortex_stats")
            .unwrap();
        let mut op_b = vec![0.0f32; WERNICKE_NUM_OPCODES];
        op_b[stats_idx] = 8.0;
        let esc_b = vec![3.0f32, -3.0];

        let w_q8 = pack_safetensors_bytes_to_q8(&st_bytes(&[
            (
                "trunk.in_proj.weight",
                &[wh, wc.trunk_in_dim],
                &vec![0.0f32; wh * wc.trunk_in_dim],
            ),
            ("trunk.norm1.weight", &[wh], &vec![1.0f32; wh]),
            ("trunk.gate_proj.weight", &[wm, wh], &vec![0.0f32; wm * wh]),
            ("trunk.up_proj.weight", &[wm, wh], &vec![0.0f32; wm * wh]),
            ("trunk.down_proj.weight", &[wh, wm], &vec![0.0f32; wh * wm]),
            ("trunk.norm2.weight", &[wh], &vec![1.0f32; wh]),
            (
                "pointer.tok_proj.weight",
                &[wp, 384],
                &vec![0.0f32; wp * 384],
            ),
            (
                "pointer.query_proj.weight",
                &[WERNICKE_NUM_PTR_SLOTS * 2 * wp, wh],
                &vec![0.0f32; WERNICKE_NUM_PTR_SLOTS * 2 * wp * wh],
            ),
            (
                "heads.family.weight",
                &[WERNICKE_NUM_FAMILIES, wh],
                &vec![0.0f32; WERNICKE_NUM_FAMILIES * wh],
            ),
            (
                "heads.opcode.weight",
                &[WERNICKE_NUM_OPCODES, wh],
                &vec![0.0f32; WERNICKE_NUM_OPCODES * wh],
            ),
            ("heads.opcode.bias", &[WERNICKE_NUM_OPCODES], &op_b),
            ("heads.escalate.weight", &[2, wh], &vec![0.0f32; 2 * wh]),
            ("heads.escalate.bias", &[2], &esc_b),
            (
                "heads.mem_type.weight",
                &[WERNICKE_NUM_MEM_TYPES, wh],
                &vec![0.0f32; WERNICKE_NUM_MEM_TYPES * wh],
            ),
            (
                "heads.link_type.weight",
                &[WERNICKE_NUM_LINK_TYPES, wh],
                &vec![0.0f32; WERNICKE_NUM_LINK_TYPES * wh],
            ),
            (
                "heads.src_reg.weight",
                &[WERNICKE_NUM_REG_CODES, wh],
                &vec![0.0f32; WERNICKE_NUM_REG_CODES * wh],
            ),
            (
                "heads.dst_reg.weight",
                &[WERNICKE_NUM_REG_CODES, wh],
                &vec![0.0f32; WERNICKE_NUM_REG_CODES * wh],
            ),
            ("heads.salience.weight", &[1, wh], &vec![0.0f32; wh]),
        ]))
        .unwrap();
        let router = WernickeRouter::new(MmapWeights::from_bytes(w_q8).unwrap(), wc).unwrap();
        (bge, router)
    }

    #[tokio::test]
    async fn execute_relay_routes_through_wernicke_and_dedicated_bge_fallback() {
        let dir = TempDir::new().unwrap();
        let brain = Arc::new(
            CerebroCortex::new(Config {
                db_path: dir.path().join("b1_relay.db"),
                anthropic_key: None,
                embed_model: "".into(), // active hub has no embedder -> exercises `dedicated_bge_small` guard!
            })
            .await
            .unwrap(),
        );
        let (bge, router) = make_synthetic_bge_and_wernicke();
        brain.language_center.install_dedicated_bge(bge);
        brain.language_center.install_wernicke(router);

        // Input intentionally lacks `"cortex stats"` keywords so `rule_lite` would route to `recall`,
        // proving `wernicke_1.5m` neural opcode head drove execution to `cortex_stats`!
        let resp = execute_relay(
            &brain,
            RelayRequest {
                verb: SlmVerb::Ask,
                input: "status overview please".into(),
                steps: None,
                hint: None,
                detail: None,
                session_id: Some("w1".into()),
                agent_id: Some("FORGE".into()),
                confirm: false,
                confirm_id: None,
            },
        )
        .await
        .unwrap();

        assert_eq!(resp.engine, "wernicke_1.5m");
        assert_eq!(resp.status, "ok");
        assert_eq!(resp.ops_executed.len(), 1);
        assert_eq!(resp.ops_executed[0].tool, "cortex_stats");
        assert!(resp.answer.contains("memories"));
    }

    fn make_synthetic_broca_for_relay(
        prefer_abstain_on_chat: bool,
    ) -> cerebro_infer::BrocaFidDecoder {
        use cerebro_infer::{
            BrocaConfig, BrocaFidDecoder, BROCA_NUM_SEGMENTS, BROCA_VOCAB_SIZE,
            TOK_ABSTAIN_NO_MATCH, TOK_BOS_CHAT, TOK_BOS_PLAN, TOK_CITE_BASE, TOK_END_OP, TOK_EOS,
            TOK_OP_BASE,
        };
        let cfg = BrocaConfig {
            vocab_size: BROCA_VOCAB_SIZE,
            d_model: 64,
            num_layers: 1,
            num_q_heads: 2,
            num_kv_heads: 1,
            head_dim: 32,
            mlp_dim: 128,
            enc_dim: 384,
            num_segments: BROCA_NUM_SEGMENTS,
            max_gen_len: 48,
            max_enc_tokens: 128,
            rope_theta: 10_000.0,
            rms_eps: 1e-6,
            tie_input_sqrt_scale: true,
            arena_slots: 2,
        };
        let d = cfg.d_model;
        let kv = cfg.kv_dim();
        let m = cfg.mlp_dim;
        let ed = cfg.enc_dim;

        // Zero residual projections so `x_t = sqrt(d) * lm_head[cur_tok]`:
        // - In `<BOS_PLAN>`: `TOK_BOS_PLAN -> <OP:recall>(1) -> ...` OR `<OP:cortex_stats>(36) -> <END_OP> -> <EOS>`!
        //   Wait: let's test BOTH `<BOS_PLAN>` (`<OP:cortex_stats>` -> `<END_OP>` -> `<EOS>`) AND
        //   `<BOS_CHAT>` (`word("status") -> <CITE_0> -> <EOS>`) via orthogonal basis vectors!
        let mut lm = vec![0.0f32; cfg.vocab_size * d];
        let set_basis = |lm: &mut [f32], tok: u32, pairs: &[(usize, f32)]| {
            for &(coord, val) in pairs {
                lm[(tok as usize) * d + coord] = val;
            }
        };
        // Plan chain: `<BOS_PLAN>`(coord 0) -> `<OP:cortex_stats>`(36, coords 0 & 1) -> `<END_OP>`(coords 1 & 2) -> `<EOS>`(coord 2 & 5)
        set_basis(&mut lm, TOK_BOS_PLAN, &[(0, 1.0)]);
        set_basis(&mut lm, TOK_OP_BASE + 36, &[(0, 1.0), (1, 0.9)]);
        set_basis(&mut lm, TOK_END_OP, &[(1, 1.0), (2, 0.9)]);
        set_basis(&mut lm, TOK_EOS, &[(2, 1.0), (5, 1.0)]);

        if prefer_abstain_on_chat {
            set_basis(&mut lm, TOK_BOS_CHAT, &[(10, 1.0)]);
            set_basis(&mut lm, TOK_ABSTAIN_NO_MATCH, &[(10, 1.0)]);
        } else {
            // Chat chain: `<BOS_CHAT>`(e_3) -> `tok 4 ("stats")`(e_3 + e_4) -> `<CITE_0>`(-e_3 + 4*e_4 + e_5) -> `<EOS>`(-2*e_3 - 2*e_4 + 30*e_5)
            set_basis(&mut lm, TOK_BOS_CHAT, &[(3, 1.0)]);
            set_basis(&mut lm, 4, &[(3, 1.0), (4, 1.0)]);
            set_basis(&mut lm, TOK_CITE_BASE, &[(3, -1.0), (4, 4.0), (5, 1.0)]);
            set_basis(
                &mut lm,
                TOK_EOS,
                &[(2, 1.0), (3, -2.0), (4, -2.0), (5, 30.0)],
            );
        }

        let seg = vec![0.0f32; cfg.num_segments * ed];
        let ones = vec![1.0f32; d];
        let z_dd = vec![0.0f32; d * d];
        let z_kvd = vec![0.0f32; kv * d];
        let z_kved = vec![0.0f32; kv * ed];
        let z_md = vec![0.0f32; m * d];

        let q8 = pack_safetensors_bytes_to_q8(&st_bytes(&[
            ("lm_head.weight", &[cfg.vocab_size, d], &lm),
            ("seg_embeddings.weight", &[cfg.num_segments, ed], &seg),
            ("final_norm.weight", &[d], &ones),
            ("layers.0.self_attn_norm.weight", &[d], &ones),
            ("layers.0.self_attn.q_proj.weight", &[d, d], &z_dd),
            ("layers.0.self_attn.k_proj.weight", &[kv, d], &z_kvd),
            ("layers.0.self_attn.v_proj.weight", &[kv, d], &z_kvd),
            ("layers.0.self_attn.o_proj.weight", &[d, d], &z_dd),
            ("layers.0.cross_attn_norm.weight", &[d], &ones),
            ("layers.0.cross_attn.q_proj.weight", &[d, d], &z_dd),
            ("layers.0.cross_attn.k_proj.weight", &[kv, ed], &z_kved),
            ("layers.0.cross_attn.v_proj.weight", &[kv, ed], &z_kved),
            ("layers.0.cross_attn.o_proj.weight", &[d, d], &z_dd),
            ("layers.0.mlp_norm.weight", &[d], &ones),
            ("layers.0.mlp.gate_proj.weight", &[m, d], &z_md),
            ("layers.0.mlp.up_proj.weight", &[m, d], &z_md),
            ("layers.0.mlp.down_proj.weight", &[d, m], &z_md),
        ]))
        .unwrap();
        BrocaFidDecoder::new(MmapWeights::from_bytes(q8).unwrap(), cfg).unwrap()
    }

    #[tokio::test]
    async fn execute_relay_streaming_runs_broca_plan_fid_chat_and_abstention() {
        assert_eq!(
            cerebro_infer::BROCA_TOOL_NAMES.as_slice(),
            ALL_67_TOOL_NAMES.as_slice(),
            "Broca 67-tool table must match canonical ALL_67_TOOL_NAMES 1-for-1"
        );

        let dir = TempDir::new().unwrap();
        let brain = Arc::new(
            CerebroCortex::new(Config {
                db_path: dir.path().join("b2_relay.db"),
                anthropic_key: None,
                embed_model: "".into(),
            })
            .await
            .unwrap(),
        );
        let (bge, _) = make_synthetic_bge_and_wernicke();
        brain.language_center.disable_wernicke();
        brain.language_center.install_dedicated_bge(bge);
        brain
            .language_center
            .install_broca(make_synthetic_broca_for_relay(false));

        // 1. `<BOS_PLAN>` standalone routing (`wernicke` absent -> `broca_32m` plans `<OP:cortex_stats>`!):
        let plan_resp = execute_relay(
            &brain,
            RelayRequest {
                verb: SlmVerb::Ask,
                input: "please summarize status".into(),
                steps: None,
                hint: None,
                detail: None,
                session_id: Some("b2_s1".into()),
                agent_id: Some("FORGE".into()),
                confirm: false,
                confirm_id: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(plan_resp.engine, "broca_32m");
        assert_eq!(plan_resp.ops_executed[0].tool, "cortex_stats");

        // 2. Seed a memory & install a `WernickeRouter` that routes to `recall` (or let `rule_lite` + `Broca` `<BOS_CHAT>` stream!):
        let saved = brain
            .remember(
                "Vagsbygd edge cluster status note for Broca FiD synthesis verification",
                None,
                Some(vec!["ops".into()]),
                Some(0.8),
                VisibilityScope::for_agent(AgentId("FORGE".into())),
            )
            .await
            .unwrap();

        // Install a Wernicke router biased to `recall` (opcode 1) so Stage 1 recalls `saved` and Stage 2 `Broca` runs `<BOS_CHAT>`!
        let wc = WernickeConfig {
            enc_dim: 384,
            trunk_in_dim: 1216,
            hidden_dim: 64,
            mlp_dim: 128,
            ptr_dim: 64,
            rms_eps: 1e-6,
        };
        let wh = wc.hidden_dim;
        let mut op_b = vec![0.0f32; WERNICKE_NUM_OPCODES];
        op_b[1] = 10.0; // `recall`!
        let w_q8 = pack_safetensors_bytes_to_q8(&st_bytes(&[
            (
                "trunk.in_proj.weight",
                &[wh, 1216],
                &vec![0.0f32; wh * 1216],
            ),
            ("trunk.norm1.weight", &[wh], &vec![1.0f32; wh]),
            (
                "trunk.gate_proj.weight",
                &[128, wh],
                &vec![0.0f32; 128 * wh],
            ),
            ("trunk.up_proj.weight", &[128, wh], &vec![0.0f32; 128 * wh]),
            (
                "trunk.down_proj.weight",
                &[wh, 128],
                &vec![0.0f32; wh * 128],
            ),
            ("trunk.norm2.weight", &[wh], &vec![1.0f32; wh]),
            (
                "pointer.tok_proj.weight",
                &[64, 384],
                &vec![0.0f32; 64 * 384],
            ),
            (
                "pointer.query_proj.weight",
                &[WERNICKE_NUM_PTR_SLOTS * 2 * 64, wh],
                &vec![0.0f32; WERNICKE_NUM_PTR_SLOTS * 2 * 64 * wh],
            ),
            (
                "heads.family.weight",
                &[WERNICKE_NUM_FAMILIES, wh],
                &vec![0.0f32; WERNICKE_NUM_FAMILIES * wh],
            ),
            ("heads.family.bias", &[WERNICKE_NUM_FAMILIES], &[0.0f32; 8]),
            (
                "heads.opcode.weight",
                &[WERNICKE_NUM_OPCODES, wh],
                &vec![0.0f32; WERNICKE_NUM_OPCODES * wh],
            ),
            ("heads.opcode.bias", &[WERNICKE_NUM_OPCODES], &op_b),
            ("heads.escalate.weight", &[2, wh], &vec![0.0f32; 2 * wh]),
            ("heads.escalate.bias", &[2], &[5.0, -5.0]),
            (
                "heads.mem_type.weight",
                &[WERNICKE_NUM_MEM_TYPES, wh],
                &vec![0.0f32; WERNICKE_NUM_MEM_TYPES * wh],
            ),
            (
                "heads.link_type.weight",
                &[WERNICKE_NUM_LINK_TYPES, wh],
                &vec![0.0f32; WERNICKE_NUM_LINK_TYPES * wh],
            ),
            (
                "heads.src_reg.weight",
                &[WERNICKE_NUM_REG_CODES, wh],
                &vec![0.0f32; WERNICKE_NUM_REG_CODES * wh],
            ),
            (
                "heads.dst_reg.weight",
                &[WERNICKE_NUM_REG_CODES, wh],
                &vec![0.0f32; WERNICKE_NUM_REG_CODES * wh],
            ),
            ("heads.salience.weight", &[1, wh], &vec![0.0f32; wh]),
        ]))
        .unwrap();
        brain.language_center.install_wernicke(
            WernickeRouter::new(MmapWeights::from_bytes(w_q8).unwrap(), wc).unwrap(),
        );

        let mut events = Vec::new();
        let chat_resp = execute_relay_streaming(
            &brain,
            RelayRequest {
                verb: SlmVerb::Ask,
                input: "Vagsbygd cluster status".into(),
                steps: None,
                hint: None,
                detail: None,
                session_id: Some("b2_s1".into()),
                agent_id: Some("FORGE".into()),
                confirm: false,
                confirm_id: None,
            },
            Arc::new(|| false),
            |ev| events.push(ev),
        )
        .await
        .unwrap();

        assert_eq!(chat_resp.engine, "broca_32m");
        assert_eq!(chat_resp.status, "ok");
        assert!(
            chat_resp.answer.contains(&saved.id.0[..8]),
            "expected grounded [#short_id] citation in '{}'",
            chat_resp.answer
        );
        assert!(events
            .iter()
            .any(|e| matches!(e, RelayStreamEvent::Plan { .. })));
        assert!(
            events
                .iter()
                .filter(|e| matches!(e, RelayStreamEvent::Token { .. }))
                .count()
                >= 2,
            "expected incremental token streaming events, got {events:?}"
        );
        assert!(events
            .iter()
            .any(|e| matches!(e, RelayStreamEvent::Citation { .. })));
        assert!(events
            .iter()
            .any(|e| matches!(e, RelayStreamEvent::Done { .. })));

        // 3. `<ABSTAIN_NO_MATCH>` in `<BOS_CHAT>` cleanly sets `status = "abstain"`:
        brain
            .language_center
            .install_broca(make_synthetic_broca_for_relay(true));
        let abs_resp = execute_relay(
            &brain,
            RelayRequest {
                verb: SlmVerb::Ask,
                input: "Vagsbygd cluster status".into(),
                steps: None,
                hint: None,
                detail: None,
                session_id: Some("b2_s1".into()),
                agent_id: Some("FORGE".into()),
                confirm: false,
                confirm_id: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(abs_resp.engine, "broca_32m");
        assert_eq!(abs_resp.status, "abstain");
        assert!(abs_resp.citations.is_empty());
    }

    #[tokio::test]
    async fn temporal_recency_gate_handles_tonight_checkins_and_fresh_vs_veteran_topic_rerank() {
        let dir = TempDir::new().unwrap();
        let brain = Arc::new(
            CerebroCortex::new(Config {
                db_path: dir.path().join("temporal_relay.db"),
                anthropic_key: None,
                embed_model: "".into(),
            })
            .await
            .unwrap(),
        );
        let scope = VisibilityScope::for_agent(AgentId("FORGE".into()));

        // 1. Seed a July "veteran" Imaginarium memory and backdate it 150 days with 15 accesses:
        let veteran = brain
            .remember(
                "SESSION SUMMARY: Imaginarium-RS July initial security audit and bootstrap arc",
                None,
                Some(vec!["imaginarium".into()]),
                Some(1.0),
                scope.clone(),
            )
            .await
            .unwrap();
        {
            let mut old_node = veteran.clone();
            let july_dt = chrono::Utc::now() - chrono::Duration::days(150);
            old_node.created_at = july_dt;
            old_node.updated_at = july_dt;
            old_node.access_count = 15;
            let guard = brain.storage.write().await;
            guard.sqlite.insert_memory(&old_node).await.unwrap();
        }

        // 2. Seed a brand-new `access_count = 0` Imaginarium Mk2 memory + a tonight Broca memory:
        let fresh_img = brain
            .remember(
                "Enabled local-first Imaginarium-RS Mk2 Audio Forge and Visual Forge shaders on Pi 5",
                None,
                Some(vec!["imaginarium".into()]),
                Some(0.9),
                scope.clone(),
            )
            .await
            .unwrap();
        let tonight_broca = brain
            .remember(
                "Shipped Phase H Wernicke-1.5M and Broca-32M Language Center on Norway dual RTX 5090",
                None,
                Some(vec!["broca".into()]),
                Some(0.92),
                scope.clone(),
            )
            .await
            .unwrap();

        // A. Topic + recency query ("What have we worked on recently in Imaginarium?") promotes
        //    `fresh_img` (#1) ahead of the 15-access 150d `veteran`, and excludes off-topic `tonight_broca`:
        let topic_rec = execute_relay(
            &brain,
            RelayRequest {
                verb: SlmVerb::Ask,
                input: "What have we worked on recently in Imaginarium?".into(),
                steps: None,
                hint: None,
                detail: None,
                session_id: Some("temp_s1".into()),
                agent_id: Some("FORGE".into()),
                confirm: false,
                confirm_id: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(topic_rec.status, "ok");
        assert_eq!(
            topic_rec.citations.first().map(|c| c.id.as_str()),
            Some(fresh_img.id.0.as_str()),
            "fresh Imaginarium Mk2 memory must rank #1 ahead of 150d veteran: {:?}",
            topic_rec.citations
        );

        // B. Pure chronological check-in ("What did we work on tonight?") pulls newest memories
        //    (`tonight_broca` & `fresh_img`) even though the word "tonight" never appears in text:
        let tonight_rec = execute_relay(
            &brain,
            RelayRequest {
                verb: SlmVerb::Ask,
                input: "What did we work on tonight?".into(),
                steps: None,
                hint: None,
                detail: None,
                session_id: Some("temp_s1".into()),
                agent_id: Some("FORGE".into()),
                confirm: false,
                confirm_id: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(tonight_rec.status, "ok");
        let cited_ids: Vec<&str> = tonight_rec
            .citations
            .iter()
            .map(|c| c.id.as_str())
            .collect();
        assert!(
            cited_ids.contains(&tonight_broca.id.0.as_str()),
            "tonight check-in must surface tonight's memory: {cited_ids:?}"
        );
        assert!(
            cited_ids.contains(&fresh_img.id.0.as_str()),
            "tonight check-in must surface fresh memory: {cited_ids:?}"
        );
        assert!(
            !cited_ids.contains(&veteran.id.0.as_str()),
            "tonight check-in must not pull 150-day-old July memory when >= 2 recent rows exist"
        );
    }

    #[tokio::test]
    async fn sp5_runtime_step_out_dag_and_shadowed_register_execution() {
        let dir = TempDir::new().unwrap();
        let brain = Arc::new(
            CerebroCortex::new(Config {
                db_path: dir.path().join("sp5_dag.db"),
                anthropic_key: None,
                embed_model: "".into(),
            })
            .await
            .unwrap(),
        );
        let scope = VisibilityScope::for_agent(AgentId("FORGE".into()));
        let empty_snap = RelaySession::new("sp5_s1");

        // 3-step DAG plan when `$LAST_SAVED` is initially empty:
        // Step 0 (`remember`) -> Step 1 (`remember`) -> Step 2 (`associate($STEP_OUT_0 -> $STEP_OUT_1)`)
        let raw_plan = BytecodePlan {
            engine: "striatum_trm".into(),
            ops: vec![
                PlannedOp {
                    tool: "remember".into(),
                    args: json!({
                        "content": "SP5 premise alpha: zero-reduction S2 W8A8 SIMD kernels",
                        "agent_id": "FORGE",
                    }),
                },
                PlannedOp {
                    tool: "remember".into(),
                    args: json!({
                        "content": "SP5 consequence beta: sub-millisecond Striatum-TRM planner",
                        "agent_id": "FORGE",
                    }),
                },
                PlannedOp {
                    tool: "associate".into(),
                    args: json!({
                        "source_id": "$STEP_OUT_0",
                        "target_id": "$STEP_OUT_1",
                        "link_type": "causal",
                        "agent_id": "FORGE",
                    }),
                },
            ],
        };

        let resolved = raw_plan.resolve_registers(&empty_snap).unwrap();
        let resp = run_resolved_plan(
            &brain,
            &scope,
            Some("sp5_s1"),
            Some("FORGE"),
            SlmVerb::Save,
            None,
            "remember alpha and beta and link causally",
            resolved,
            ExecMode::RelayMutate {
                allow_guarded: false,
            },
            NeuralTurnCache::default(),
            Arc::new(|| false),
            &mut |_| {},
            Instant::now(),
        )
        .await
        .unwrap();

        assert_eq!(resp.status, "ok");
        assert_eq!(resp.engine, "striatum_trm");
        assert_eq!(resp.ops_executed.len(), 3);
        assert_eq!(resp.citations.len(), 2);

        let id0 = MemoryId(resp.citations[0].id.clone());
        let id1 = MemoryId(resp.citations[1].id.clone());
        let storage = brain.storage.read().await;
        assert!(
            storage.sqlite.has_any_live_link(&id0).await.unwrap()
                && storage.sqlite.has_any_live_link(&id1).await.unwrap(),
            "expected causal link between $STEP_OUT_0 and $STEP_OUT_1 in SQLite"
        );
    }

    #[tokio::test]
    async fn d22_e3_two_phase_atomic_multistep_act_prevents_partial_mutation_and_splits_clauses() {
        // 1. Quote/comma safety on `split_compound_act_clauses`:
        assert!(
            split_compound_act_clauses(
                "Save a note that fastembed, ort, and sqlite-vec are omitted on Nano nodes"
            )
            .is_none(),
            "technical prose comma lists must never split into multi-step plans"
        );
        assert!(
            split_compound_act_clauses(
                "Remember \"if broken, delete old cache, and close socket\" verbatim"
            )
            .is_none(),
            "quoted payloads containing action verbs must never split"
        );
        let parts = split_compound_act_clauses(
            "Store a procedural fix that lowering ssl_buffer_size to 4k prevents the cgroup spike, link that new note as contradicting the first recalled nginx memory, and resolve my open nginx audit intention.",
        )
        .expect("3-clause compound DAG must decompose cleanly");
        assert_eq!(parts.len(), 3);

        // 2. Two-Phase Atomic Guard-Check-All:
        //    Step 0 (`store_procedure`) + Step 1 (`associate`) + Step 2 (`delete_memory`, Guarded!).
        //    Preview (`confirm=false`) MUST halt before Step 0 mutates SQLite (`0` new rows!),
        //    and `confirm=true` with `confirm_id` executes all 3 steps atomically once!
        let dir = TempDir::new().unwrap();
        let brain = Arc::new(
            CerebroCortex::new(Config {
                db_path: dir.path().join("d22_e3_atomic.db"),
                anthropic_key: None,
                embed_model: "".into(),
            })
            .await
            .unwrap(),
        );
        let scope = VisibilityScope::for_agent(AgentId("AXON".into()));
        let rec_mem = brain
            .remember(
                "Legacy nginx ssl_buffer_size 16k setting triggered cgroup memory spike",
                Some(crate::MemoryType::Episodic),
                Some(vec!["nginx".into()]),
                Some(0.75),
                scope.clone(),
            )
            .await
            .unwrap();
        let intent_mem = brain
            .remember(
                "Audit nginx ssl_buffer_size memory overhead across edge nodes",
                Some(crate::MemoryType::Prospective),
                Some(vec!["intention".into(), "status:pending".into()]),
                Some(0.80),
                scope.clone(),
            )
            .await
            .unwrap();
        let victim_mem = brain
            .remember(
                "Obsolete temporary debug scratchpad row slated for removal",
                Some(crate::MemoryType::Episodic),
                None,
                Some(0.30),
                scope.clone(),
            )
            .await
            .unwrap();

        brain
            .relay_sessions
            .with_session_mut(&scope, Some("e3_sess"), |s| {
                s.record_recalled(vec![rec_mem.id.clone(), victim_mem.id.clone()]);
                s.record_intentions(vec![intent_mem.id.clone()]);
            });

        let count_live = |b: Arc<CerebroCortex>, sc: VisibilityScope| async move {
            let filt = crate::storage::sqlite::ListFilter {
                memory_type: None,
                limit: 100,
                offset: 0,
                include_deleted: false,
                since: None,
            };
            b.storage
                .read()
                .await
                .sqlite
                .list_memories_scoped(&sc, &filt)
                .await
                .unwrap()
                .len()
        };

        let count_before = count_live(Arc::clone(&brain), scope.clone()).await;
        assert_eq!(count_before, 3);

        // A. Benign 3-step compound DAG via single-string coordinate-clause decomposition:
        let dag_resp = execute_relay(
            &brain,
            RelayRequest {
                verb: SlmVerb::Act,
                input: "Store a procedural fix that lowering ssl_buffer_size to 4k prevents the cgroup spike, link that new note as contradicting the first recalled nginx memory, and resolve my open nginx audit intention.".into(),
                steps: None,
                hint: None,
                detail: None,
                session_id: Some("e3_sess".into()),
                agent_id: Some("AXON".into()),
                confirm: false,
                confirm_id: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(dag_resp.status, "ok");
        let executed_tools: Vec<&str> = dag_resp
            .ops_executed
            .iter()
            .map(|o| o.tool.as_str())
            .collect();
        assert_eq!(
            executed_tools,
            vec!["store_procedure", "associate", "resolve_intention"]
        );

        let count_after_dag = count_live(Arc::clone(&brain), scope.clone()).await;
        assert_eq!(count_after_dag, 4);

        // B. Mixed Write + Guarded batch (`steps: [remember, associate, delete_memory]`):
        //    MUST NOT insert Step 0 during unconfirmed preview!
        let guarded_preview = execute_relay(
            &brain,
            RelayRequest {
                verb: SlmVerb::Act,
                input: String::new(),
                steps: Some(vec![
                    "Save a semantic note that temporary scratchpad cleanup was requested".into(),
                    "Link $STEP_OUT_0 as supporting $RECALL_0".into(),
                    "Delete memory $RECALL_1".into(),
                ]),
                hint: None,
                detail: None,
                session_id: Some("e3_sess".into()),
                agent_id: Some("AXON".into()),
                confirm: false,
                confirm_id: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(guarded_preview.status, "confirm_required");
        assert!(guarded_preview.ops_executed.is_empty());

        let count_after_preview = count_live(Arc::clone(&brain), scope.clone()).await;
        assert_eq!(
            count_after_preview, 4,
            "Two-Phase Atomic Guard-Check-All must prevent Step 0 from mutating SQLite before confirmation!"
        );

        let cid = guarded_preview
            .pending_confirmation
            .as_ref()
            .unwrap()
            .confirm_id
            .clone();
        let confirmed = execute_relay(
            &brain,
            RelayRequest {
                verb: SlmVerb::Act,
                input: "confirm".into(),
                steps: None,
                hint: None,
                detail: None,
                session_id: Some("e3_sess".into()),
                agent_id: Some("AXON".into()),
                confirm: true,
                confirm_id: Some(cid),
            },
        )
        .await
        .unwrap();
        assert_eq!(confirmed.status, "ok");
        let conf_tools: Vec<&str> = confirmed
            .ops_executed
            .iter()
            .map(|o| o.tool.as_str())
            .collect();
        assert_eq!(conf_tools, vec!["remember", "associate", "delete_memory"]);
        // +1 remembered (`5`), -1 soft-deleted (`victim_mem`) -> `4` live memories, `victim_mem` gone!
        let s = brain.storage.read().await;
        assert!(s
            .sqlite
            .get_memory(&victim_mem.id, &scope)
            .await
            .unwrap()
            .is_none());
    }
}
