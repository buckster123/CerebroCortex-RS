//! Multi-agent-isolated `RelaySession` register table & tamper-proof `PendingGuardedPlan`
//! confirmation binding (`Slice B0`, `CHARTER.md` `D20`, `MSG-034` #1).

use std::{
    collections::{HashMap, VecDeque},
    sync::Mutex,
    time::{Duration, Instant},
};

use serde::{Deserialize, Serialize};

use crate::types::{MemoryId, VisibilityScope};

use super::bytecode::BytecodePlan;

pub const MAX_RELAY_SESSIONS: usize = 64;
pub const MAX_RECALL_REGISTERS: usize = 8;
pub const MAX_INTENT_REGISTERS: usize = 4;
pub const MAX_TURN_SUMMARIES: usize = 3;
pub const SESSION_TTL: Duration = Duration::from_secs(2 * 60 * 60);
pub const PENDING_GUARDED_TTL: Duration = Duration::from_secs(5 * 60);

/// Previewed `Guarded` plan awaiting explicit `confirm: true` bound to this exact plan (`MSG-034` #1).
#[derive(Debug, Clone)]
pub struct PendingGuardedPlan {
    pub confirm_id: String,
    pub plan_hash: u64,
    pub plan: BytecodePlan,
    pub preview_summary: String,
    pub created_at: Instant,
    pub ttl: Duration,
}

impl PendingGuardedPlan {
    pub fn new(plan: BytecodePlan, preview_summary: String) -> Self {
        let plan_hash = plan.fnv1a_hash();
        let salt = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos() as u64)
            .unwrap_or(0);
        let mixed = plan_hash ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let confirm_id = format!("{:06x}", mixed & 0x00FF_FFFF);
        Self {
            confirm_id,
            plan_hash,
            plan,
            preview_summary,
            created_at: Instant::now(),
            ttl: PENDING_GUARDED_TTL,
        }
    }

    #[inline]
    pub fn is_expired(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.created_at) > self.ttl
    }

    pub fn to_wire(&self) -> PendingConfirmationView {
        PendingConfirmationView {
            confirm_id: self.confirm_id.clone(),
            plan_hash: format!("{:016x}", self.plan_hash),
            summary: self.preview_summary.clone(),
            ttl_seconds: self.ttl.as_secs(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingConfirmationView {
    pub confirm_id: String,
    pub plan_hash: String,
    pub summary: String,
    pub ttl_seconds: u64,
}

/// Per-`(VisibilityScope, session_id)` symbolic coreference register state.
#[derive(Debug, Clone)]
pub struct RelaySession {
    pub session_id: String,
    pub last_recalled: Vec<MemoryId>,
    pub last_saved: Option<MemoryId>,
    pub active_episode: Option<String>,
    pub last_intentions: Vec<MemoryId>,
    pub pending_guarded: Option<PendingGuardedPlan>,
    pub turn_summaries: VecDeque<String>,
    pub updated_at: Instant,
}

impl RelaySession {
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            last_recalled: Vec::new(),
            last_saved: None,
            active_episode: None,
            last_intentions: Vec::new(),
            pending_guarded: None,
            turn_summaries: VecDeque::with_capacity(MAX_TURN_SUMMARIES),
            updated_at: Instant::now(),
        }
    }

    pub fn record_recalled(&mut self, ids: Vec<MemoryId>) {
        if !ids.is_empty() {
            self.last_recalled = ids.into_iter().take(MAX_RECALL_REGISTERS).collect();
        }
        self.updated_at = Instant::now();
    }

    pub fn record_saved(&mut self, id: MemoryId) {
        self.last_saved = Some(id);
        self.updated_at = Instant::now();
    }

    pub fn record_intentions(&mut self, ids: Vec<MemoryId>) {
        if !ids.is_empty() {
            self.last_intentions = ids.into_iter().take(MAX_INTENT_REGISTERS).collect();
        }
        self.updated_at = Instant::now();
    }

    pub fn push_turn_summary(&mut self, summary: impl Into<String>) {
        let mut s = summary.into();
        if s.chars().count() > 160 {
            s = s.chars().take(160).collect();
            s.push('…');
        }
        if self.turn_summaries.len() >= MAX_TURN_SUMMARIES {
            self.turn_summaries.pop_front();
        }
        self.turn_summaries.push_back(s);
        self.updated_at = Instant::now();
    }

    /// Resolve a symbolic register token (`$LAST_SAVED`, `$RECALL_0..7`, `$ACTIVE_EPISODE`, `$INTENT_0..3`).
    pub fn resolve_register(&self, token: &str) -> anyhow::Result<String> {
        let t = token.trim();
        if t.eq_ignore_ascii_case("$LAST_SAVED") {
            return self
                .last_saved
                .as_ref()
                .map(|m| m.0.clone())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "register $LAST_SAVED is empty in session '{}'",
                        self.session_id
                    )
                });
        }
        if t.eq_ignore_ascii_case("$ACTIVE_EPISODE") {
            return self.active_episode.clone().ok_or_else(|| {
                anyhow::anyhow!(
                    "register $ACTIVE_EPISODE is empty in session '{}'",
                    self.session_id
                )
            });
        }
        if let Some(idx_str) = t
            .strip_prefix("$RECALL_")
            .or_else(|| t.strip_prefix("$recall_"))
        {
            let idx: usize = idx_str
                .parse()
                .map_err(|_| anyhow::anyhow!("invalid recall register '{t}'"))?;
            return self
                .last_recalled
                .get(idx)
                .map(|m| m.0.clone())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "register $RECALL_{idx} is empty (have {} recalled hits)",
                        self.last_recalled.len()
                    )
                });
        }
        if let Some(idx_str) = t
            .strip_prefix("$INTENT_")
            .or_else(|| t.strip_prefix("$intent_"))
        {
            let idx: usize = idx_str
                .parse()
                .map_err(|_| anyhow::anyhow!("invalid intention register '{t}'"))?;
            return self
                .last_intentions
                .get(idx)
                .map(|m| m.0.clone())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "register $INTENT_{idx} is empty (have {} intentions)",
                        self.last_intentions.len()
                    )
                });
        }
        anyhow::bail!("unknown session register '{t}'")
    }

    /// 16-slot normalized session indicator vector (`[0.0, 1.0]`) for `WernickeRouter` (`B1`).
    pub fn feature_flags(&self, verb_code: u8) -> [f32; 16] {
        let now = Instant::now();
        let has_pending = self
            .pending_guarded
            .as_ref()
            .is_some_and(|p| !p.is_expired(now));
        let mut f = [0.0f32; 16];
        f[0] = if self.last_saved.is_some() { 1.0 } else { 0.0 };
        f[1] = (self.last_recalled.len() as f32 / MAX_RECALL_REGISTERS as f32).clamp(0.0, 1.0);
        f[2] = if !self.last_recalled.is_empty() {
            1.0
        } else {
            0.0
        };
        f[3] = if self.last_recalled.len() >= 2 {
            1.0
        } else {
            0.0
        };
        f[4] = if self.active_episode.is_some() {
            1.0
        } else {
            0.0
        };
        f[5] = (self.last_intentions.len() as f32 / MAX_INTENT_REGISTERS as f32).clamp(0.0, 1.0);
        f[6] = if has_pending { 1.0 } else { 0.0 };
        f[7] = if verb_code == 0 { 1.0 } else { 0.0 }; // ask
        f[8] = if verb_code == 1 { 1.0 } else { 0.0 }; // save
        f[9] = if verb_code == 2 { 1.0 } else { 0.0 }; // act
        f[10] = (self.turn_summaries.len() as f32 / MAX_TURN_SUMMARIES as f32).clamp(0.0, 1.0);
        f
    }
}

/// Thread-safe LRU-bounded store of `RelaySession`s isolated by `(VisibilityScope, session_id)`.
#[derive(Debug, Default)]
pub struct RelaySessionStore {
    inner: Mutex<HashMap<(String, String), RelaySession>>,
}

impl RelaySessionStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn active_count(&self) -> usize {
        let now = Instant::now();
        let mut map = self.inner.lock().expect("relay session store poisoned");
        map.retain(|_, s| now.saturating_duration_since(s.updated_at) <= SESSION_TTL);
        map.len()
    }

    fn scope_key(scope: &VisibilityScope) -> String {
        if scope.shared_only {
            "shared_only".to_string()
        } else if let Some(ref a) = scope.agent_id {
            format!("agent:{}", a.0)
        } else {
            "global".to_string()
        }
    }

    fn normalize_session_id(session_id: Option<&str>) -> String {
        session_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default")
            .to_string()
    }

    /// Snapshot an existing session (or return a fresh empty snapshot if not yet touched).
    pub fn snapshot(&self, scope: &VisibilityScope, session_id: Option<&str>) -> RelaySession {
        let sid = Self::normalize_session_id(session_id);
        let key = (Self::scope_key(scope), sid.clone());
        let now = Instant::now();
        let mut map = self.inner.lock().expect("relay session store poisoned");
        map.retain(|_, s| now.saturating_duration_since(s.updated_at) <= SESSION_TTL);
        if let Some(s) = map.get_mut(&key) {
            if s.pending_guarded
                .as_ref()
                .is_some_and(|p| p.is_expired(now))
            {
                s.pending_guarded = None;
            }
            return s.clone();
        }
        RelaySession::new(sid)
    }

    /// Mutate (or insert) a session under `(scope, session_id)` with LRU eviction at `MAX_RELAY_SESSIONS`.
    pub fn with_session_mut<R>(
        &self,
        scope: &VisibilityScope,
        session_id: Option<&str>,
        f: impl FnOnce(&mut RelaySession) -> R,
    ) -> R {
        let sid = Self::normalize_session_id(session_id);
        let key = (Self::scope_key(scope), sid.clone());
        let now = Instant::now();
        let mut map = self.inner.lock().expect("relay session store poisoned");
        map.retain(|_, s| now.saturating_duration_since(s.updated_at) <= SESSION_TTL);

        if !map.contains_key(&key) && map.len() >= MAX_RELAY_SESSIONS {
            if let Some(oldest_key) = map
                .iter()
                .min_by_key(|(_, s)| s.updated_at)
                .map(|(k, _)| k.clone())
            {
                map.remove(&oldest_key);
            }
        }

        let entry = map
            .entry(key)
            .or_insert_with(|| RelaySession::new(sid.clone()));
        if entry
            .pending_guarded
            .as_ref()
            .is_some_and(|p| p.is_expired(now))
        {
            entry.pending_guarded = None;
        }
        entry.updated_at = now;
        f(entry)
    }
}
