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
    /// across every operation's JSON arguments against `session`.
    pub fn resolve_registers(&self, session: &RelaySession) -> anyhow::Result<Self> {
        let mut resolved_ops = Vec::with_capacity(self.ops.len());
        for op in &self.ops {
            let mut args = op.args.clone();
            resolve_value_in_place(&mut args, session)?;
            resolved_ops.push(PlannedOp {
                tool: op.tool.clone(),
                args,
            });
        }
        Ok(Self {
            engine: self.engine.clone(),
            ops: resolved_ops,
        })
    }
}

fn resolve_value_in_place(val: &mut Value, session: &RelaySession) -> anyhow::Result<()> {
    match val {
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.starts_with('$') && is_register_token(trimmed) {
                *s = session.resolve_register(trimmed)?;
            }
        }
        Value::Array(arr) => {
            for item in arr {
                resolve_value_in_place(item, session)?;
            }
        }
        Value::Object(map) => {
            for (_, v) in map.iter_mut() {
                resolve_value_in_place(v, session)?;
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
