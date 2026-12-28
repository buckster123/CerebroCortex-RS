//! Relay bytecode AST, 3-verb SLM profile enum, and symbolic register resolver (`Slice B0`, `D20`).

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::session::RelaySession;

/// The 3 high-level verbs exposed by `cerebro-mcp --profile=slm` and `/api/relay`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlmVerb {
    /// Strict read-only question answering & introspection (`cerebro_ask`).
    Ask,
    /// Additive memory/intention storage (`cerebro_save`).
    Save,
    /// Multi-step operational & guarded actions (`cerebro_act`).
    Act,
}

impl SlmVerb {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ask" | "cerebro_ask" | "query" | "read" => Ok(Self::Ask),
            "save" | "cerebro_save" | "remember" | "store" => Ok(Self::Save),
            "act" | "cerebro_act" | "command" | "do" => Ok(Self::Act),
            other => anyhow::bail!("unknown relay verb '{other}' (expected ask|save|act)"),
        }
    }

    #[inline]
    pub fn code(self) -> u8 {
        match self {
            Self::Ask => 0,
            Self::Save => 1,
            Self::Act => 2,
        }
    }
}

/// One compiled internal 67-tool call inside a [`BytecodePlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedOp {
    pub tool: String,
    pub args: Value,
}

/// Compiled sequence of 1..=4 internal operations produced by `RuleLite`, `Wernicke`, or `Broca`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BytecodePlan {
    pub engine: String,
    pub ops: Vec<PlannedOp>,
}

impl BytecodePlan {
    pub fn single(engine: impl Into<String>, tool: impl Into<String>, args: Value) -> Self {
        Self {
            engine: engine.into(),
            ops: vec![PlannedOp {
                tool: tool.into(),
                args,
            }],
        }
    }

    /// Deterministic 64-bit FNV-1a digest of the compiled operations for `PendingGuardedPlan` binding.
    pub fn fnv1a_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for op in &self.ops {
            for &b in op.tool.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            let canonical = op.args.to_string();
            for &b in canonical.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    }

    /// Resolve all `$LAST_SAVED`, `$RECALL_k`, `$ACTIVE_EPISODE`, and `$INTENT_k` placeholders
    /// across every operation's JSON arguments against `session`, deferring registers produced
    /// by earlier steps within the same compound plan (plus `$STEP_OUT_0..2`) to runtime execution.
    pub fn resolve_registers(&self, session: &RelaySession) -> anyhow::Result<Self> {
        let mut resolved_ops = Vec::with_capacity(self.ops.len());
        let mut shadowed = ShadowedRegisters::default();
        for op in &self.ops {
            let mut args = op.args.clone();
            resolve_value_in_place(&mut args, session, shadowed)?;
            resolved_ops.push(PlannedOp {
                tool: op.tool.clone(),
                args,
            });
            shadowed.observe_tool(&op.tool);
        }
        Ok(Self {
            engine: self.engine.clone(),
            ops: resolved_ops,
        })
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct ShadowedRegisters {
    last_saved: bool,
    active_episode: bool,
    recall_any: bool,
    intent_any: bool,
}

impl ShadowedRegisters {
    fn observe_tool(&mut self, tool: &str) {
        match tool {
            "remember" | "memory_store" | "session_save" | "store_intention"
            | "store_procedure" | "create_schema" => {
                self.last_saved = true;
                if tool == "store_intention" {
                    self.intent_any = true;
                }
            }
            "recall" | "memory_search" | "session_recall" => {
                self.recall_any = true;
            }
            "episode_start" | "episode_end" => {
                self.active_episode = true;
            }
            "list_intentions" => {
                self.intent_any = true;
            }
            _ => {}
        }
    }

    fn is_shadowed(self, tok: &str) -> bool {
        let up = tok.to_ascii_uppercase();
        (up == "$LAST_SAVED" && self.last_saved)
            || (up == "$ACTIVE_EPISODE" && self.active_episode)
            || (up.starts_with("$RECALL_") && self.recall_any)
            || (up.starts_with("$INTENT_") && self.intent_any)
    }
}

/// Bind runtime `$STEP_OUT_0..2` DAG wires and intra-plan registers on a single step's JSON args.
pub fn resolve_runtime_step_args(
    val: &mut Value,
    live_session: &RelaySession,
    step_outputs: &[Option<String>; 4],
) -> anyhow::Result<()> {
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if let Some(idx_str) = trimmed
                .strip_prefix("$STEP_OUT_")
                .or_else(|| trimmed.strip_prefix("$step_out_"))
            {
                let j: usize = idx_str
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid DAG register '{trimmed}'"))?;
                let out_id = step_outputs
                    .get(j)
                    .and_then(|o| o.as_ref())
                    .ok_or_else(|| anyhow::anyhow!("DAG register $STEP_OUT_{j} has no output"))?;
                *s = out_id.clone();
            } else if trimmed.starts_with('$') && is_register_token(trimmed) {
                *s = live_session.resolve_register(trimmed)?;
            }
        }
        Value::Array(arr) => {
            for item in arr {
                resolve_runtime_step_args(item, live_session, step_outputs)?;
            }
        }
        Value::Object(map) => {
            for (_, v) in map.iter_mut() {
                resolve_runtime_step_args(v, live_session, step_outputs)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn resolve_value_in_place(
    val: &mut Value,
    session: &RelaySession,
    shadowed: ShadowedRegisters,
) -> anyhow::Result<()> {
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.starts_with('$')
                && is_register_token(trimmed)
                && !shadowed.is_shadowed(trimmed)
            {
                *s = session.resolve_register(trimmed)?;
            }
        }
        Value::Array(arr) => {
            for item in arr {
                resolve_value_in_place(item, session, shadowed)?;
            }
        }
        Value::Object(map) => {
            for (_, v) in map.iter_mut() {
                resolve_value_in_place(v, session, shadowed)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn is_register_token(s: &str) -> bool {
    let up = s.to_ascii_uppercase();
    up == "$LAST_SAVED"
        || up == "$ACTIVE_EPISODE"
        || up.starts_with("$RECALL_")
        || up.starts_with("$INTENT_")
}
