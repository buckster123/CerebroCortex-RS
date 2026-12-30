use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use anyhow::Result;
use chrono::Utc;
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{
    config::{FSRS_INITIAL_DIFFICULTY, PRUNE_CANDIDATE_SALIENCE},
    cortex::CerebroCortex,
    llm::{LlmClient, LlmProvider},
    models::{AssociativeLink, MemoryNode},
    storage::ListFilter,
    types::{LinkType, MemoryId, MemoryLayer, MemoryType, VisibilityScope},
};

// Mirror Python config.py DREAM_* constants
const MAX_LLM_CALLS: usize = 20;
const LLM_BUDGET_PATTERN: usize = 12;
const LLM_BUDGET_SCHEMA: usize = 4;
const LLM_BUDGET_REM: usize = 4;
const CLUSTER_MIN_SIZE: usize = 3;
const PRUNING_MIN_AGE_HOURS: i64 = 48;
const PRUNING_MAX_SALIENCE: f32 = 0.3;
const REM_SAMPLE_SIZE: usize = 20;
const REM_PAIR_CHECKS: usize = 10;
const REM_MIN_CONN_STRENGTH: f32 = 0.4;
// Evolutionary layer, build slice #1 (docs/evolutionary-layer.md): skill
// distillation inside phase 3. A topical tag shared by at least this many
// SUCCESSFUL procedures is a skill cluster worth abstracting. Lower than
// CLUSTER_MIN_SIZE (3) — two graded-successful procedures already justify
// "how this is done in general", and skills must be able to form on a young
// brain that has only used a handful of procedures.
const SKILL_CLUSTER_MIN_SIZE: usize = 2;
// A procedure must score at least this on `procedure_fitness` to count as a
// successful skill source. 0.8 = the store-default salience with zero recorded
// failures; any failure (FSRS difficulty above the 5.0 baseline) drops a
// procedure below the bar.
const SKILL_MIN_FITNESS: f32 = 0.8;
const EPISODE_AUTO_CLOSE_HOURS: i64 = 24; // Python config.py EPISODE_AUTO_CLOSE_HOURS

/// Retention caps for the pre-phase sweep (CB-021): the three lifecycle tables
/// that otherwise grow forever on a never-reset brain. Defaults are generous —
/// ~10 full-content snapshots per edited memory, ~3 months of nightly dream
/// reports, and >1 year of self-history at typical mutation rates (the audit
/// log is the agent's own timeline; bounding it is a window, not an erasure —
/// and the sweep writes an audit row naming what it pruned). Env knobs
/// `CEREBRO_RETAIN_VERSIONS` / `_DREAM_REPORTS` / `_AUDIT_ROWS`; 0 = keep
/// that table forever.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetentionCaps {
    pub versions_per_memory: usize,
    pub dream_reports: usize,
    pub audit_rows: usize,
}

impl RetentionCaps {
    pub const DEFAULT: RetentionCaps = RetentionCaps {
        versions_per_memory: 10,
        dream_reports: 90,
        audit_rows: 20_000,
    };

    /// Pure parse — unit-tested. Unset/garbage → the default; an explicit
    /// numeric (including 0 = keep forever) wins.
    pub fn from_env() -> Self {
        let knob = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(default)
        };
        RetentionCaps {
            versions_per_memory: knob("CEREBRO_RETAIN_VERSIONS", Self::DEFAULT.versions_per_memory),
            dream_reports: knob("CEREBRO_RETAIN_DREAM_REPORTS", Self::DEFAULT.dream_reports),
            audit_rows: knob("CEREBRO_RETAIN_AUDIT_ROWS", Self::DEFAULT.audit_rows),
        }
    }
}
// Exo-evolution E2 (variation): LLM budget for the mutation phase that refines
// struggling procedures into fresh variants. Shares the overall MAX_LLM_CALLS
// cap with the other phases (gated on `calls_used`), so on a small brain the
// hungrier pattern/schema passes are served first and variation uses the slack.
const LLM_BUDGET_VARIATION: usize = 4;

// Exo-evolution: niche competition (docs/evolutionary-layer.md). Procedures that
// address the same task — share a topical tag — are rivals competing for one
// niche. The `skill_competition` phase marks the fittest the niche CHAMPION and
// makes clearly-dominated rivals decay toward the prune floor, so a subtly-worse
// procedure can no longer survive indefinitely just because it is never *failed*:
// relative inferiority now demotes, not only absolute failure.
//
// A niche needs at least this many ELIGIBLE contenders to hold a contest.
const COMPETITION_MIN_NICHE: usize = 2;
// A procedure must have at least this many GRADED outcomes (ledger
// successes+failures) to win or lose a contest. Below it the procedure is exempt
// — it cannot be killed for losing a competition it has barely entered. This
// protects novelty: a fresh procedure gets exercised before selection can retire
// it (variation is the raw material the loop selects over).
const COMPETITION_MIN_GRADED_USES: u32 = 2;
// The champion's confidence-aware fitness (Wilson lower bound) must lead a rival
// by more than this for the rival to count as dominated. A near-tie is not a
// loss — only a clear fitness gap demotes.
const COMPETITION_MARGIN: f32 = 0.15;
// Bounded salience decay applied to a dominated rival per losing cycle. Gradual
// by design (not a one-shot kill): a 0.8-salience loser needs several losing
// dreams to reach the 0.25 prune floor, leaving room to recover if its win/loss
// record improves before then.
const COMPETITION_PENALTY: f32 = 0.1;

// Exo-evolution E2 (variation/mutation, docs/evolutionary-layer.md). The dream
// engine refines genuinely-underperforming procedures into fresh variants so
// competition (E1) has new alternatives to select among, rather than only what
// the agent happened to store. A procedure is a refinement candidate only if it
// has actually FAILED (≥1 recorded failure) and its Wilson fitness is below this
// ceiling — i.e. it underperforms in practice, not merely unproven. The variant
// inherits the parent's niche tags and starts un-graded, so E1 treats it as
// novelty (exempt) until it has been tried, then it competes on its own record.
const REFINE_FITNESS_CEILING: f32 = 0.5;

// E2b (merge/recombination): both parents of a merge must be genuinely PROVEN —
// confidence-aware (Wilson) fitness at or above this floor — so the engine
// recombines two strong-but-different approaches to a task, not a champion with a
// weak straggler (that's refinement's job). ~3 clean successes clears it.
const MERGE_FITNESS_FLOOR: f32 = 0.4;

/// Per-item prompt character budget for ≤10-item Dream clusters (`pattern_extraction`,
/// `schema_formation` episodes/skills/cavities) so full multi-sentence memories & procedures
/// are never clipped mid-sentence on modern 128K–1M context models.
const DREAM_CLUSTER_ITEM_MAX_CHARS: usize = 1_600;
/// Per-item prompt character budget for 1- to 2-item Dream prompts (`refine`, `merge`, `rem`).
const DREAM_PAIR_ITEM_MAX_CHARS: usize = 3_200;

const SYSTEM_DREAM: &str =
    "You are the Dream Engine of CerebroCortex, a brain-analogous AI memory system. \
     You process memories during consolidation, extracting patterns, creating schemas, \
     and finding unexpected connections. Respond in structured JSON only.";

const PROMPT_EXTRACT_PATTERNS: &str =
    "Analyze these memories and extract reusable patterns or procedures.\n\
\nMemories:\n{memories}\n\
\nReturn a JSON array of extracted patterns. Each pattern should have:\n\
- \"content\": A clear, actionable procedure or pattern (1-3 sentences)\n\
- \"source_indices\": Which memory indices (0-based) this pattern comes from\n\
- \"tags\": Relevant tags for the pattern\n\
\nReturn ONLY valid JSON array. Example:\n\
[{\"content\": \"When debugging async code, check the event loop first, then verify awaits\", \
\"source_indices\": [0, 2], \"tags\": [\"debugging\", \"async\"]}]";

const PROMPT_FORM_SCHEMA: &str = "Analyze these related memories and form an abstract schema (general principle).\n\
\nMemories:\n{memories}\n\
\nWhat general principle, pattern, or lesson connects these memories?\n\
\nReturn JSON with:\n\
- \"content\": The abstract principle (1-2 sentences, general enough to apply beyond these specific cases)\n\
- \"tags\": Relevant categorization tags\n\
\nReturn ONLY valid JSON object. Example:\n\
{\"content\": \"Iterative refinement with user feedback produces better results than upfront design\", \
\"tags\": [\"methodology\", \"development\"]}";

const PROMPT_FORM_CAVITY_SCHEMA: &str = "These memories form the boundary of an unclosed conceptual cavity \
(parallel experiences or concepts sharing common anchors without an explicit unifying principle).\n\
\nBoundary memories:\n{memories}\n\
\nSynthesize ONE abstract schematic principle (1-2 sentences) that unifies these boundary memories.\n\
\nReturn JSON with:\n\
- \"content\": The unifying principle (1-2 sentences, general enough to apply beyond these specific cases)\n\
- \"tags\": Relevant categorization tags\n\
\nReturn ONLY valid JSON object.";

const PROMPT_DISTILL_SKILL: &str = "These are concrete procedures the agent has used SUCCESSFULLY on real tasks. \
Distil them into ONE abstract, reusable skill — the general way this kind of task is done.\n\
\nSuccessful procedures:\n{procedures}\n\
\nReturn JSON with:\n\
- \"content\": The abstract skill (1-3 sentences, general enough to apply to new instances of this task, written as actionable guidance — not a summary of these specific runs)\n\
- \"tags\": Relevant skill tags\n\
\nReturn ONLY valid JSON object. Example:\n\
{\"content\": \"To debug async Rust, first confirm the runtime is multi-threaded, then trace each .await for a held lock or missing poll before suspecting the logic itself\", \
\"tags\": [\"debugging\", \"async\", \"rust\"]}";

const PROMPT_REFINE_PROCEDURE: &str = "This is a procedure the agent has tried on real tasks, \
but it has been UNDERPERFORMING — it fails or underdelivers more often than it should.\n\
\nProcedure:\n{procedure}\n\
\nPropose ONE improved variant of it: keep what works, fix the most likely cause of failure, \
and make it more reliable. It must be a concrete, actionable procedure for the SAME kind of \
task — an improved how-to, not a critique of the original.\n\
\nReturn JSON with:\n\
- \"content\": The improved procedure (1-4 sentences, actionable guidance)\n\
- \"tags\": Relevant topical tags (the task domain)\n\
\nReturn ONLY valid JSON object. Example:\n\
{\"content\": \"To restart a wedged service, first capture its last 50 log lines, stop it, \
verify the port is released, then start and confirm readiness before declaring success\", \
\"tags\": [\"ops\", \"service-restart\"]}";

const PROMPT_MERGE_PROCEDURES: &str = "These are TWO procedures the agent uses for the SAME \
kind of task. Each has a solid track record, but they take different approaches.\n\
\nProcedure A:\n{procedure_a}\n\nProcedure B:\n{procedure_b}\n\
\nSynthesise ONE hybrid procedure that combines the strengths of both — the most reliable \
way to do this task, drawing the best steps from each. It must be a concrete, actionable \
procedure, not a comparison of the two.\n\
\nReturn JSON with:\n\
- \"content\": The combined procedure (1-4 sentences, actionable guidance)\n\
- \"tags\": Relevant topical tags (the task domain)\n\
\nReturn ONLY valid JSON object.";

const PROMPT_REM_CONNECT: &str = "You are looking at two seemingly unrelated memories. \
Find an unexpected but meaningful connection.\n\
\nMemory A: {memory_a}\nMemory B: {memory_b}\n\
\nIs there a meaningful connection between these? If yes, describe it.\n\
\nReturn JSON with:\n\
- \"connected\": true/false\n\
- \"link_type\": One of: semantic, causal, supports, contradicts\n\
- \"reason\": Brief explanation of the connection (1 sentence)\n\
- \"weight\": Connection strength 0.0-1.0\n\
\nReturn ONLY valid JSON object.";

// ---------------------------------------------------------------------------
// DreamEngine — Default Mode Network for CerebroCortex
// 6 biologically-inspired consolidation phases:
//   1. SWS Replay      — algorithmic: Hebbian link strengthening
//   2. Pattern Extract — LLM: cluster → procedural memories
//   3. Schema Formation— LLM: episodes → principles + successful procedure
//                              clusters → abstract skills (evolutionary layer)
//   4. Emotional Reproc— algorithmic: re-apply amygdala scores
//   5. Pruning         — algorithmic: delete isolated stale sensory memories
//   6. REM Recombine   — LLM: random pair sampling → new semantic links
// ---------------------------------------------------------------------------
/// Update a `MemoryNode` in SQLite and **explicitly drop** the `RwLockReadGuard`
/// before returning — preventing Rust 2021 `if`/`match` scrutinee temporary
/// lifetime extension from holding `storage.read()` across `cortex.associate()`'s
/// `storage.write()` acquisition.
async fn persist_node_unlocked(cortex: &CerebroCortex, node: &MemoryNode) -> Result<()> {
    let storage = cortex.storage.read().await;
    storage.sqlite.update_memory(node).await
}

pub struct DreamEngine {
    llm: LlmClient,
    /// Single-flight guard (`H-07`) so overlapping MCP / REST `dream_run` calls
    /// cannot double-ratchet link weights or double-spend LLM budget.
    run_lock: tokio::sync::Mutex<()>,
}

impl DreamEngine {
    /// Construct a `DreamEngine` explicitly scoped to an optional Anthropic key
    /// (does not inspect environment variables).
    pub fn new(anthropic_key: Option<String>) -> Self {
        let provider = match anthropic_key
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
        {
            Some(api_key) => LlmProvider::Anthropic {
                api_key,
                model: "claude-haiku-4-5-20251001".to_string(),
            },
            None => LlmProvider::Disabled,
        };
        Self {
            llm: LlmClient::new(provider),
            run_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Construct a `DreamEngine` with an explicit `LlmProvider` (used by tests and custom hosts).
    pub fn with_provider(provider: LlmProvider) -> Self {
        Self {
            llm: LlmClient::new(provider),
            run_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Construct a multi-provider `DreamEngine` from environment variables
    /// (`GEMINI_API_KEY` / `ApexRouter` / `Ollama` / `ANTHROPIC_API_KEY`, `D6`).
    pub fn from_env_with_anthropic(anthropic_fallback: Option<String>) -> Self {
        Self {
            llm: LlmClient::from_env_with_anthropic(anthropic_fallback),
            run_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Run a full 8-phase dream consolidation cycle.
    /// `max_llm_calls` caps total LLM API calls (capped at `MAX_LLM_CALLS = 20`).
    pub async fn run_cycle(
        &self,
        scope: VisibilityScope,
        cortex: Arc<CerebroCortex>,
        max_llm_calls: usize,
    ) -> Result<DreamReport> {
        let Ok(_flight_guard) = self.run_lock.try_lock() else {
            anyhow::bail!("dream consolidation cycle already in progress");
        };

        let cycle_start = std::time::Instant::now();
        let mut calls_used = 0usize;
        let effective_budget = max_llm_calls.min(MAX_LLM_CALLS);

        // Pre-phase cleanup (C-RS-004): auto-close stale open episodes so they
        // become eligible for consolidation after 24h without touching fresh active ones.
        match cortex
            .storage
            .read()
            .await
            .sqlite
            .close_stale_episodes(EPISODE_AUTO_CLOSE_HOURS)
            .await
        {
            Ok(n) if n > 0 => tracing::info!("dream pre-phase: auto-closed {n} stale episodes"),
            Ok(_) => {}
            Err(e) => tracing::warn!("dream pre-phase: close_stale_episodes failed: {e}"),
        }

        // Pre-phase retention (CB-021): bound the three forever-growing tables.
        let caps = RetentionCaps::from_env();
        match cortex.storage.read().await.sqlite
            .retention_sweep(caps.versions_per_memory, caps.dream_reports, caps.audit_rows).await {
            Ok((0, 0, 0)) => {}
            Ok((v, r, a)) => tracing::info!(
                "dream pre-phase: retention pruned {v} version(s), {r} dream report(s), {a} audit row(s)"),
            Err(e) => tracing::warn!("dream pre-phase: retention_sweep failed: {e}"),
        }

        // H-08 / R-03: fetch closed, unconsolidated episodes ONCE for Phases 1, 3a, and 5,
        // then advance `episodes.consolidated = 1` at the end of the cycle.
        let agent_id_str = scope.agent_id.as_ref().map(|a| a.0.as_str());
        let episodes = cortex
            .storage
            .read()
            .await
            .sqlite
            .list_unconsolidated_episodes(agent_id_str, 100)
            .await?;

        let p1 = self.sws_replay(&scope, &episodes, &cortex).await;
        let p2 = self
            .pattern_extraction(
                &scope,
                &cortex,
                &mut calls_used,
                effective_budget.min(LLM_BUDGET_PATTERN),
                effective_budget,
            )
            .await;
        let p3 = self
            .schema_formation(
                &scope,
                &episodes,
                &cortex,
                &mut calls_used,
                effective_budget.min(LLM_BUDGET_SCHEMA),
                effective_budget,
            )
            .await;
        let pv = self
            .variation(
                &scope,
                &cortex,
                &mut calls_used,
                effective_budget.min(LLM_BUDGET_VARIATION),
                effective_budget,
            )
            .await;
        let p4 = self
            .emotional_reprocessing(&scope, &episodes, &cortex)
            .await;
        let pc = self.skill_competition(&scope, &cortex).await;
        let p5 = self.pruning(&scope, &cortex).await;
        let p6 = self
            .rem_recombination(
                &scope,
                &cortex,
                &mut calls_used,
                effective_budget.min(LLM_BUDGET_REM),
                effective_budget,
            )
            .await;

        let p1_ok = p1.is_ok();
        let phases: Vec<PhaseResult> = [
            ("sws_replay", p1),
            ("pattern_extraction", p2),
            ("schema_formation", p3),
            ("variation", pv),
            ("emotional_reprocessing", p4),
            ("skill_competition", pc),
            ("pruning", p5),
            ("rem_recombination", p6),
        ]
        .into_iter()
        .map(|(name, r)| r.unwrap_or_else(|e| PhaseResult::failed(name, &e.to_string())))
        .collect();

        if p1_ok && !episodes.is_empty() {
            let ep_ids: Vec<String> = episodes
                .iter()
                .filter_map(|ep| ep["id"].as_str().map(String::from))
                .collect();
            if let Err(e) = cortex
                .storage
                .read()
                .await
                .sqlite
                .mark_episodes_consolidated(&ep_ids)
                .await
            {
                tracing::warn!("dream: mark_episodes_consolidated failed: {e}");
            }
        }

        // Refresh L2-resident `HotHazardSlab` after `skill_competition` & `pruning` (`D23`).
        {
            let st = cortex.storage.read().await;
            let _ = cortex.spinal.refresh_hot_slab(&st.sqlite, "").await;
        }

        // Episodes consolidated = those replayed in phase 1 (SWS) — no longer
        // hardcoded 0 (C-RS-004).
        let episodes_consolidated = phases.first().map(|p| p.episodes_consolidated).unwrap_or(0);

        let report = DreamReport {
            agent_id: scope.agent_id.as_ref().map(|a| a.0.clone()),
            episodes_consolidated,
            total_llm_calls: calls_used,
            total_duration_secs: cycle_start.elapsed().as_secs_f64(),
            success: phases.iter().all(|p| p.success),
            phases,
        };

        // Persist to dream_reports table
        let report_id = format!("dream_{}", uuid::Uuid::new_v4().simple());
        // CB-024: surface a failed report persist instead of silently dropping it.
        if let Err(e) = cortex
            .storage
            .read()
            .await
            .sqlite
            .save_dream_report(
                &report_id,
                scope.agent_id.as_ref().map(|a| a.0.as_str()),
                &report,
            )
            .await
        {
            tracing::warn!("dream report persist failed ({report_id}): {e}");
        }

        Ok(report)
    }

    // -------------------------------------------------------------------------
    // Phase 1: SWS Replay — algorithmic + Micro-JEPA `associative_v1` training
    // Strengthen temporal links between co-episode memories (Hebbian learning)
    // -------------------------------------------------------------------------
    async fn sws_replay(
        &self,
        scope: &VisibilityScope,
        episodes: &[serde_json::Value],
        cortex: &Arc<CerebroCortex>,
    ) -> Result<PhaseResult> {
        let start = std::time::Instant::now();
        let mut result = PhaseResult::new("sws_replay");
        let mut ep_ids_for_jepa: Vec<String> = Vec::new();

        for ep in episodes {
            let ep_id = ep["id"].as_str().unwrap_or("");
            if !ep_id.is_empty() {
                ep_ids_for_jepa.push(ep_id.to_string());
            }
            let mem_ids = cortex
                .storage
                .read()
                .await
                .sqlite
                .get_episode_memory_ids(ep_id)
                .await?;

            if mem_ids.len() < 2 {
                continue;
            }
            result.episodes_consolidated += 1;
            result.memories_processed += mem_ids.len();

            if cortex.spinor_config.precession && !ep_id.is_empty() {
                let _ = cortex
                    .bundle_and_persist_episode_precession(ep_id, scope)
                    .await;
            }

            for window in mem_ids.windows(2) {
                let (src, tgt) = (window[0].clone(), window[1].clone());
                if src == tgt {
                    continue;
                }
                // M-12(3) / R-30: boost existing link weight in place without
                // overwriting `last_traversed` backwards or bumping `traversal_count`.
                let boosted = cortex
                    .storage
                    .write()
                    .await
                    .strengthen_link_between(&src, &tgt, 0.08)
                    .await?;
                if boosted {
                    result.links_strengthened += 1;
                } else {
                    let link = AssociativeLink {
                        source_id: src.clone(),
                        target_id: tgt.clone(),
                        link_type: LinkType::Temporal,
                        weight: 0.1,
                        created_at: Utc::now(),
                        last_traversed: None,
                        traversal_count: 0,
                    };
                    if cortex.associate(src, tgt, link).await.is_ok() {
                        result.links_created += 1;
                    }
                }
            }
        }

        // Micro-JEPA `associative_v1` replay consolidation (`RFC-JEPA-02` §2, `PF-02`, `J-M5`).
        let mut jepa_note = String::new();
        if cortex.jepa_config.enabled {
            match train_associative_jepa(scope, &ep_ids_for_jepa, cortex).await {
                Ok(Some((pairs_trained, steps_run, loss))) => {
                    result.jepa_pairs_trained = pairs_trained;
                    result.jepa_steps = steps_run;
                    result.jepa_loss = Some(loss);
                    jepa_note = format!(
                        "; JEPA associative_v1 trained {steps_run} steps on {pairs_trained} pairs (loss {loss:.3})"
                    );
                }
                Ok(None) => {}
                Err(e) => tracing::warn!("dream phase 1 JEPA training skipped: {e}"),
            }
            match train_vision_bridge_jepa(scope, cortex).await {
                Ok(Some((vb_pairs, vb_steps, vb_loss))) => {
                    result.jepa_steps = result.jepa_steps.saturating_add(vb_steps);
                    jepa_note.push_str(&format!(
                        "; vision_bridge_v1 trained {vb_steps} steps on {vb_pairs} pairs (loss {vb_loss:.3})"
                    ));
                }
                Ok(None) => {}
                Err(e) => tracing::warn!("dream phase 1 vision_bridge_v1 skipped: {e}"),
            }
            for (model_key, meta_key) in [
                (
                    crate::jepa::MODEL_KEY_AUDIO_BRIDGE,
                    crate::jepa::META_KEY_AUDIO_EMBEDDING,
                ),
                (
                    crate::jepa::MODEL_KEY_SOMA_BRIDGE,
                    crate::jepa::META_KEY_SOMA_EMBEDDING,
                ),
            ] {
                match train_metadata_stiefel_bridge(scope, cortex, model_key, meta_key).await {
                    Ok(Some((m_pairs, m_steps, m_loss))) => {
                        result.jepa_steps = result.jepa_steps.saturating_add(m_steps);
                        jepa_note.push_str(&format!(
                            "; {model_key} trained {m_steps} steps on {m_pairs} pairs (loss {m_loss:.3})"
                        ));
                    }
                    Ok(None) => {}
                    Err(e) => tracing::warn!("dream phase 1 {model_key} skipped: {e}"),
                }
            }
        }

        if cortex.spinor_config.dream_tension {
            match audit_sws_spin_glass_frustration(scope, cortex).await {
                Ok(Some((frust_cnt, mean_t, shielded))) => {
                    result.frustrated_pairs = frust_cnt;
                    result.mean_glial_tension = Some(mean_t);
                    jepa_note.push_str(&format!(
                        "; spin-glass tension: {frust_cnt} frustrated bonds (glial_T {mean_t:.3}, {shielded} conflicts shielded)"
                    ));
                }
                Ok(None) => {}
                Err(e) => tracing::warn!("dream phase 1 spin-glass tension skipped: {e}"),
            }
        }

        result.notes = format!(
            "Replayed {} episodes, {} links strengthened, {} created{}",
            episodes.len(),
            result.links_strengthened,
            result.links_created,
            jepa_note,
        );
        result.duration_secs = start.elapsed().as_secs_f64();
        Ok(result)
    }

    // -------------------------------------------------------------------------
    // Phase 2: Pattern Extraction — LLM-assisted
    // Cluster memories by tag, ask LLM to extract reusable procedures
    // -------------------------------------------------------------------------
    async fn pattern_extraction(
        &self,
        scope: &VisibilityScope,
        cortex: &Arc<CerebroCortex>,
        calls_used: &mut usize,
        budget: usize,
        overall_budget: usize,
    ) -> Result<PhaseResult> {
        /// Cosine-similarity floor above which a dream-extracted candidate counts as a
        /// RE-DISCOVERY of an existing procedure rather than a novel one. bge-small
        /// paraphrases of the same lesson land ~0.85–0.95; topically-adjacent-but-
        /// different procedures land ~0.6–0.8 — 0.86 keeps genuine variants novel.
        const REDISCOVERY_SIMILARITY: f32 = 0.86;

        /// Recurring evidence is stronger evidence — but boundedly: small bump,
        /// hard cap below champion territory.
        fn reinforced_salience(current: f32) -> f32 {
            (current + 0.05).min(0.95)
        }

        /// If `content` is a semantic near-duplicate of an existing PROCEDURAL memory,
        /// reinforce that memory (salience bump + a rediscovery ledger in metadata)
        /// and return true. Embeddings-only: on FTS5 nodes (no vec0/embedder) this is
        /// always false and the caller's prefix dedup remains the only gate.
        async fn reinforce_if_rediscovery(
            cortex: &Arc<CerebroCortex>,
            content: &str,
            candidate_source_ids: &[String],
            scope: &VisibilityScope,
        ) -> bool {
            let storage = cortex.storage.read().await;
            if !storage.vector.is_vec_available() || !storage.vector.is_embedder_loaded() {
                return false;
            }
            let (scope_sql, scope_params) = scope.sql_filter();
            let Ok(hits) = storage
                .vector
                .search(content, 3, scope_sql, &scope_params)
                .await
            else {
                return false;
            };
            let near_ids: Vec<crate::types::MemoryId> = hits
                .into_iter()
                .filter(|(_, score)| *score >= REDISCOVERY_SIMILARITY)
                .map(|(id, _)| id)
                .collect();
            if near_ids.is_empty() {
                return false;
            }
            let Ok(nodes) = storage.sqlite.get_memories_by_ids(&near_ids, scope).await else {
                return false;
            };
            let Some(mut existing) = nodes
                .into_iter()
                .find(|n| n.memory_type == MemoryType::Procedural)
            else {
                return false;
            };

            // SP2 (`D21`): When $SO(4)$ precession is active and both procedures carry ordered
            // `derived_from` steps, block false merges of causally reversed step chains (`AB` vs `BA`).
            if cortex.spinor_config.precession && candidate_source_ids.len() >= 2 {
                if let Some(exist_arr) = existing
                    .metadata
                    .get("derived_from")
                    .and_then(|v| v.as_array())
                {
                    let exist_ids: Vec<MemoryId> = exist_arr
                        .iter()
                        .filter_map(|v| v.as_str().map(|s| MemoryId(s.to_string())))
                        .collect();
                    if exist_ids.len() >= 2 {
                        let cand_ids: Vec<MemoryId> = candidate_source_ids
                            .iter()
                            .map(|s| MemoryId(s.clone()))
                            .collect();
                        let mut union_ids = cand_ids.clone();
                        for id in &exist_ids {
                            if !union_ids.contains(id) {
                                union_ids.push(id.clone());
                            }
                        }
                        if let Ok(embs) = storage
                            .sqlite
                            .get_embeddings_by_ids(&union_ids, crate::config::EMBEDDING_DIM)
                            .await
                        {
                            let cand_steps: Vec<(&[f32], f32)> = cand_ids
                                .iter()
                                .filter_map(|id| embs.get(id).map(|e| (e.as_slice(), 1.0)))
                                .collect();
                            let exist_steps: Vec<(&[f32], f32)> = exist_ids
                                .iter()
                                .filter_map(|id| embs.get(id).map(|e| (e.as_slice(), 1.0)))
                                .collect();
                            if cand_steps.len() >= 2 && exist_steps.len() >= 2 {
                                let cone = cortex.calibrated_hub_cone_mean_384();
                                if let (Some(zc), Some(ze)) = (
                                    crate::jepa::bundle_episode(&cand_steps, cone.as_deref()),
                                    crate::jepa::bundle_episode(&exist_steps, cone.as_deref()),
                                ) {
                                    let order_cos = crate::storage::vector::cosine(&zc, &ze);
                                    if order_cos < REDISCOVERY_SIMILARITY {
                                        return false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            existing.salience = reinforced_salience(existing.salience);
            if let serde_json::Value::Object(ref mut map) = existing.metadata {
                let n = map
                    .get("rediscovered_count")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                map.insert("rediscovered_count".to_string(), json!(n + 1));
                map.insert(
                    "last_rediscovered".to_string(),
                    json!(Utc::now().to_rfc3339()),
                );
            }
            if storage.sqlite.update_memory(&existing).await.is_err() {
                return false; // couldn't reinforce — let the candidate store normally
            }
            tracing::info!(
                id = %existing.id.0,
                salience = existing.salience,
                "dream re-discovery reinforced existing procedure"
            );
            true
        }
        let start = std::time::Instant::now();
        let mut result = PhaseResult::new("pattern_extraction");

        if budget == 0 || *calls_used >= overall_budget {
            result.notes = "skipped: LLM budget is 0".into();
            result.duration_secs = start.elapsed().as_secs_f64();
            return Ok(result);
        }
        if !self.llm.is_configured() {
            result.notes = "skipped: no LLM provider configured".into();
            result.duration_secs = start.elapsed().as_secs_f64();
            return Ok(result);
        }

        let memories = cortex
            .storage
            .read()
            .await
            .sqlite
            .list_memories_scoped(
                scope,
                &ListFilter {
                    limit: 500,
                    ..Default::default()
                },
            )
            .await?;

        // tag → indices into `memories` (topical tags only)
        let tag_map = topical_tag_map(&memories);

        let clusters_total = tag_map
            .values()
            .filter(|v| v.len() >= CLUSTER_MIN_SIZE)
            .count();
        let mut budget_remaining = budget;
        let mut total_procedures = 0usize;
        let mut total_rediscovered = 0usize;

        for (tag, indices) in &tag_map {
            if indices.len() < CLUSTER_MIN_SIZE {
                continue;
            }
            if budget_remaining == 0 || *calls_used >= overall_budget {
                break;
            }

            let mem_text: String = indices
                .iter()
                .take(10)
                .enumerate()
                .map(|(i, &idx)| {
                    let content = &memories[idx].content;
                    format!(
                        "[{}] {}",
                        i,
                        truncate_chars(content, DREAM_CLUSTER_ITEM_MAX_CHARS)
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");

            let prompt = PROMPT_EXTRACT_PATTERNS.replace("{memories}", &mem_text);
            match self.llm.complete(SYSTEM_DREAM, &prompt).await {
                Ok(resp) => {
                    *calls_used += 1;
                    result.llm_calls += 1;
                    budget_remaining -= 1;
                    result.memories_processed += indices.len().min(10);

                    if let Some(patterns) = parse_json_array(&resp) {
                        for pattern in patterns {
                            let content = pattern["content"].as_str().unwrap_or("").trim();
                            if content.len() < 10 {
                                continue;
                            }

                            let tags: Vec<String> = pattern["tags"]
                                .as_array()
                                .map(|a| {
                                    a.iter()
                                        .filter_map(|v| v.as_str().map(String::from))
                                        .collect()
                                })
                                .unwrap_or_else(|| vec![tag.clone()]);

                            // Semantic re-discovery gate (colony C2): the old 40-char
                            // prefix check let the LLM re-mint the same lesson nightly
                            // in different words — apex2 found five near-identical
                            // procedures across five nights, never merged, each too
                            // weak to trust. With embeddings available, check the
                            // candidate against the WHOLE store: a procedural hit at
                            // ≥ REDISCOVERY_SIMILARITY means the dream re-discovered
                            // something known → REINFORCE the existing memory (small
                            // capped salience bump — recurring evidence IS stronger
                            // evidence — plus a rediscovery ledger in metadata)
                            // instead of storing a fragment, counted honestly in the
                            // report so the journal can say novel vs re-discovered.
                            let shown_len = indices.len().min(10);
                            let mut source_ids: Vec<String> = Vec::new();
                            if let Some(arr) = pattern["source_indices"].as_array() {
                                for v in arr {
                                    if let Some(si) = v.as_u64().map(|n| n as usize) {
                                        if si < shown_len {
                                            let mid_s = memories[indices[si]].id.0.clone();
                                            if !source_ids.contains(&mid_s) {
                                                source_ids.push(mid_s);
                                            }
                                        }
                                    }
                                }
                            }

                            if reinforce_if_rediscovery(cortex, content, &source_ids, scope).await {
                                total_rediscovered += 1;
                                continue;
                            }

                            // Prefix dedup kept as the FTS5-only (Nano) fallback —
                            // BM25 scores aren't a similarity, so no threshold works
                            // there — and as a cheap first line everywhere.
                            let prefix = truncate_chars(content, 40);
                            if memories.iter().any(|n| n.content.starts_with(prefix)) {
                                continue;
                            }

                            let procedure_tags = {
                                let mut t =
                                    vec!["procedure".to_string(), "dream_extracted".to_string()];
                                t.extend(tags);
                                t
                            };
                            if let Ok(mut node) = cortex
                                .remember(
                                    content.to_string(),
                                    Some(MemoryType::Procedural),
                                    Some(procedure_tags),
                                    Some(0.8),
                                    scope.clone(),
                                )
                                .await
                            {
                                total_procedures += 1;
                                // T1.3 (`MSG-010` #2): wire `DerivedFrom` source-cone provenance
                                // onto extracted procedures matching Exec #3 & Exec #4.
                                if !source_ids.is_empty() {
                                    if let serde_json::Value::Object(ref mut map) = node.metadata {
                                        map.insert("derived_from".to_string(), json!(source_ids));
                                    } else {
                                        node.metadata = json!({ "derived_from": source_ids });
                                    }
                                    if persist_node_unlocked(cortex, &node).await.is_ok() {
                                        for src_str in &source_ids {
                                            let src_id = MemoryId(src_str.clone());
                                            if src_id == node.id {
                                                continue;
                                            }
                                            let link = AssociativeLink::new(
                                                node.id.clone(),
                                                src_id.clone(),
                                                LinkType::DerivedFrom,
                                                0.7,
                                            );
                                            if cortex
                                                .associate(node.id.clone(), src_id, link)
                                                .await
                                                .is_ok()
                                            {
                                                result.links_created += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Err(e) => tracing::warn!("Phase 2 LLM call failed: {e}"),
            }
        }

        result.procedures_extracted = total_procedures;
        result.procedures_rediscovered = total_rediscovered;
        result.notes = format!(
            "Extracted {} novel procedures from {} clusters, reinforced {} re-discoveries (budget used: {}/{})",
            total_procedures, clusters_total, total_rediscovered, result.llm_calls, budget,
        );
        result.duration_secs = start.elapsed().as_secs_f64();
        Ok(result)
    }

    // -------------------------------------------------------------------------
    // Phase 3: Schema Formation — LLM-assisted
    //
    // Two consolidation passes into the `schematic` layer, sharing the phase
    // LLM budget:
    //   (a) episode → abstract principle (the original behavior)
    //   (b) successful procedure-cluster → abstract SKILL (evolutionary layer,
    //       build slice #1) — the Darwinian loop's consolidation step. See
    //       docs/evolutionary-layer.md.
    // -------------------------------------------------------------------------
    async fn schema_formation(
        &self,
        scope: &VisibilityScope,
        all_unconsolidated: &[serde_json::Value],
        cortex: &Arc<CerebroCortex>,
        calls_used: &mut usize,
        budget: usize,
        overall_budget: usize,
    ) -> Result<PhaseResult> {
        let start = std::time::Instant::now();
        let mut result = PhaseResult::new("schema_formation");

        if budget == 0 || *calls_used >= overall_budget {
            result.notes = "skipped: LLM budget is 0".into();
            result.duration_secs = start.elapsed().as_secs_f64();
            return Ok(result);
        }
        if !self.llm.is_configured() {
            result.notes = "skipped: no LLM provider configured".into();
            result.duration_secs = start.elapsed().as_secs_f64();
            return Ok(result);
        }

        let mut episodes_vec: Vec<serde_json::Value> =
            all_unconsolidated[..all_unconsolidated.len().min(50)].to_vec();
        if cortex.spinor_config.dream_tension && episodes_vec.len() > 1 {
            prioritize_episodes_by_spin_frustration(&mut episodes_vec, scope, cortex).await;
        }
        let episodes = episodes_vec.as_slice();

        // T1.1 (`D17`): pre-detect vertex-disjoint unconed topological cavities so Pass (a)/(b)
        // hold back at least 1-2 LLM slots when cavities exist instead of starving Pass (c).
        let cavity_targets = if cortex.topo_config.enabled
            && cortex.topo_config.max_cavity_schemas > 0
        {
            let _ = cortex.refresh_graph_if_stale().await;
            let storage = cortex.storage.read().await;
            let headers = storage.sqlite.load_topology_headers(scope).await?;
            let digraph = crate::topology::StructuralDigraph::build(
                &storage.graph,
                &headers,
                Utc::now(),
                true,
            );
            let mut cavs = crate::topology::detect_unconed_cavities(&digraph);
            if scope.agent_id.is_some() {
                cavs.retain(|c| {
                    c.boundary_ids.iter().any(|bid| {
                        headers
                            .get(bid)
                            .is_some_and(|h| scope.can_write(h.agent_id.as_ref()))
                    })
                });
            }
            crate::topology::select_disjoint_cavities(&cavs, cortex.topo_config.max_cavity_schemas)
        } else {
            Vec::new()
        };

        let mut budget_remaining = budget;
        let mut total_schemas = 0usize;

        // Reserve roughly half the phase budget for skill distillation (pass b)
        // and topological cavity synthesis (pass c).
        let skill_reserve = (budget / 2).max(usize::from(budget >= 2));
        let cavity_reserve = if cavity_targets.is_empty() {
            0
        } else {
            cavity_targets.len().min(2).min(budget / 2)
        };

        for ep in episodes {
            if budget_remaining <= skill_reserve || *calls_used >= overall_budget {
                break;
            }

            let ep_id = ep["id"].as_str().unwrap_or("");
            let mem_ids = cortex
                .storage
                .read()
                .await
                .sqlite
                .get_episode_memory_ids(ep_id)
                .await?;

            if mem_ids.len() < 2 {
                continue;
            }

            let nodes = cortex
                .storage
                .read()
                .await
                .sqlite
                .get_memories_by_ids(&mem_ids, scope)
                .await?;

            if nodes.is_empty() {
                continue;
            }

            let mem_text: String = nodes
                .iter()
                .take(10)
                .enumerate()
                .map(|(i, n)| {
                    let content = &n.content;
                    format!(
                        "[{}] {}",
                        i,
                        truncate_chars(content, DREAM_CLUSTER_ITEM_MAX_CHARS)
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");

            let prompt = PROMPT_FORM_SCHEMA.replace("{memories}", &mem_text);
            match self.llm.complete(SYSTEM_DREAM, &prompt).await {
                Ok(resp) => {
                    *calls_used += 1;
                    result.llm_calls += 1;
                    budget_remaining -= 1;
                    result.memories_processed += nodes.len();

                    if let Some(schema_data) = parse_json_object(&resp) {
                        let content = schema_data["content"].as_str().unwrap_or("").trim();
                        if content.len() < 10 {
                            continue;
                        }

                        let tags: Vec<String> = schema_data["tags"]
                            .as_array()
                            .map(|a| {
                                a.iter()
                                    .filter_map(|v| v.as_str().map(String::from))
                                    .collect()
                            })
                            .unwrap_or_default();

                        let source_ids: Vec<String> =
                            mem_ids.iter().map(|id| id.0.clone()).collect();

                        let schema_tags = {
                            let mut t = vec![
                                "schema".to_string(),
                                "support_count:0".to_string(),
                                "dream_formed".to_string(),
                            ];
                            t.extend(tags);
                            t
                        };

                        if let Ok(mut node) = cortex
                            .remember(
                                content.to_string(),
                                Some(MemoryType::Schematic),
                                Some(schema_tags),
                                Some(0.7),
                                scope.clone(),
                            )
                            .await
                        {
                            if let serde_json::Value::Object(ref mut map) = node.metadata {
                                map.insert("derived_from".to_string(), json!(source_ids));
                            } else {
                                node.metadata = json!({ "derived_from": source_ids });
                            }
                            // CB-024: only count work that actually persisted.
                            match persist_node_unlocked(cortex, &node).await {
                                Ok(_) => {
                                    total_schemas += 1;
                                    // M-12(4): materialize real `DerivedFrom` edges in SQLite + petgraph.
                                    for src in &mem_ids {
                                        if *src == node.id {
                                            continue;
                                        }
                                        let link = AssociativeLink::new(
                                            node.id.clone(),
                                            src.clone(),
                                            LinkType::DerivedFrom,
                                            0.7,
                                        );
                                        if cortex
                                            .associate(node.id.clone(), src.clone(), link)
                                            .await
                                            .is_ok()
                                        {
                                            result.links_created += 1;
                                        }
                                    }
                                }
                                Err(e) => tracing::warn!(
                                    "Phase 3 schema persist failed for {}: {e}",
                                    node.id.0
                                ),
                            }
                        }
                    }
                }
                Err(e) => tracing::warn!("Phase 3 LLM call failed: {e}"),
            }
        }

        // ---- (b) Skill distillation: successful procedure clusters → skills --
        // Load procedures and existing schemas once (the latter for dedup).
        let procedures = cortex
            .storage
            .read()
            .await
            .sqlite
            .list_memories_scoped(
                scope,
                &ListFilter {
                    memory_type: Some(MemoryType::Procedural),
                    limit: 500,
                    ..Default::default()
                },
            )
            .await?;

        // Selection pressure (`M-12(5)`): require ≥1 graded outcome success in
        // addition to `procedure_fitness >= SKILL_MIN_FITNESS` so brand-new
        // untested Phase 2 procedures are not prematurely distilled into skills.
        let successful: Vec<&MemoryNode> = procedures
            .iter()
            .filter(|n| {
                procedure_fitness(n) >= SKILL_MIN_FITNESS
                    && outcome_stats(n).is_some_and(|(s, _)| s >= 1)
            })
            .collect();

        // Cluster the survivors by topical tag (structural markers excluded).
        let tag_map = topical_tag_map(successful.iter().copied());

        // Existing schemas — prefix-dedup so re-running dream doesn't duplicate
        // a skill it already distilled.
        let existing_schemas = cortex
            .storage
            .read()
            .await
            .sqlite
            .list_memories_scoped(
                scope,
                &ListFilter {
                    memory_type: Some(MemoryType::Schematic),
                    limit: 200,
                    ..Default::default()
                },
            )
            .await?;

        let clusters_total = tag_map
            .values()
            .filter(|v| v.len() >= SKILL_CLUSTER_MIN_SIZE)
            .count();
        let mut total_skills = 0usize;

        for (tag, indices) in &tag_map {
            if indices.len() < SKILL_CLUSTER_MIN_SIZE {
                continue;
            }
            if budget_remaining <= cavity_reserve || *calls_used >= overall_budget {
                break;
            }

            let proc_text: String = indices
                .iter()
                .take(10)
                .enumerate()
                .map(|(i, &idx)| {
                    format!(
                        "[{}] {}",
                        i,
                        truncate_chars(&successful[idx].content, DREAM_CLUSTER_ITEM_MAX_CHARS)
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");

            let prompt = PROMPT_DISTILL_SKILL.replace("{procedures}", &proc_text);
            match self.llm.complete(SYSTEM_DREAM, &prompt).await {
                Ok(resp) => {
                    *calls_used += 1;
                    result.llm_calls += 1;
                    budget_remaining -= 1;
                    result.memories_processed += indices.len().min(10);

                    let skill = match parse_json_object(&resp) {
                        Some(s) => s,
                        None => continue,
                    };
                    let content = skill["content"].as_str().unwrap_or("").trim();
                    if content.len() < 10 {
                        continue;
                    }

                    // Skip if the first 40 chars match an existing schema.
                    let prefix = truncate_chars(content, 40);
                    if existing_schemas
                        .iter()
                        .any(|n| n.content.starts_with(prefix))
                    {
                        continue;
                    }

                    let llm_tags: Vec<String> = skill["tags"]
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .filter_map(|v| v.as_str().map(String::from))
                                .collect()
                        })
                        .unwrap_or_default();

                    let source_ids: Vec<String> = indices
                        .iter()
                        .map(|&idx| successful[idx].id.0.clone())
                        .collect();
                    // Skill salience tracks the mean fitness of its source
                    // procedures, floored at 0.7 so a distilled skill always
                    // outranks the raw memories it came from.
                    let mean_fitness = indices
                        .iter()
                        .map(|&idx| procedure_fitness(successful[idx]))
                        .sum::<f32>()
                        / indices.len() as f32;
                    let skill_salience = mean_fitness.clamp(0.7, 0.95);

                    let skill_tags = {
                        let mut t = vec![
                            "schema".to_string(),
                            "skill".to_string(),
                            "dream_distilled".to_string(),
                            format!("support_count:{}", indices.len()),
                            tag.clone(),
                        ];
                        t.extend(llm_tags);
                        t
                    };

                    if let Ok(mut node) = cortex
                        .remember(
                            content.to_string(),
                            Some(MemoryType::Schematic),
                            Some(skill_tags),
                            Some(skill_salience),
                            scope.clone(),
                        )
                        .await
                    {
                        if let serde_json::Value::Object(ref mut map) = node.metadata {
                            map.insert("derived_from".to_string(), json!(source_ids));
                        } else {
                            node.metadata = json!({ "derived_from": source_ids });
                        }
                        match persist_node_unlocked(cortex, &node).await {
                            Ok(_) => {
                                total_skills += 1;
                                for src_str in &source_ids {
                                    let src_id = MemoryId(src_str.clone());
                                    if src_id == node.id {
                                        continue;
                                    }
                                    let link = AssociativeLink::new(
                                        node.id.clone(),
                                        src_id.clone(),
                                        LinkType::DerivedFrom,
                                        0.7,
                                    );
                                    if cortex
                                        .associate(node.id.clone(), src_id, link)
                                        .await
                                        .is_ok()
                                    {
                                        result.links_created += 1;
                                    }
                                }
                            }
                            Err(e) => tracing::warn!(
                                "Phase 3 skill persist failed for {}: {e}",
                                node.id.0
                            ),
                        }
                    }
                }
                Err(e) => tracing::warn!("Phase 3 skill LLM call failed: {e}"),
            }
        }

        // ---- (c) Cavity-guided schema formation (`T1.1`, `D17`) --------------
        // Synthesize `Schematic` source-cones (`S --DerivedFrom(0.7)--> b_i`) across
        // unconed topological cavities so regular `Episodic`/`Semantic` knowledge
        // crystallizes into general principles and self-terminates `is_coned(B)` on
        // subsequent Dream cycles.
        let mut seen_schema_prefixes: Vec<String> = existing_schemas
            .iter()
            .map(|n| truncate_chars(&n.content, 40).to_string())
            .collect();
        let mut total_cavity_schemas = 0usize;

        for cav in &cavity_targets {
            if budget_remaining == 0 || *calls_used >= overall_budget {
                break;
            }

            let loaded = cortex
                .storage
                .read()
                .await
                .sqlite
                .get_memories_by_ids(&cav.boundary_ids, scope)
                .await?;
            let by_id: HashMap<MemoryId, MemoryNode> =
                loaded.into_iter().map(|n| (n.id.clone(), n)).collect();
            let ordered_nodes: Vec<&MemoryNode> = cav
                .boundary_ids
                .iter()
                .filter_map(|id| by_id.get(id))
                .collect();
            if ordered_nodes.len() < 3 {
                continue;
            }

            let mem_text: String = ordered_nodes
                .iter()
                .take(10)
                .enumerate()
                .map(|(i, n)| {
                    format!(
                        "[{}] {}",
                        i,
                        truncate_chars(&n.content, DREAM_CLUSTER_ITEM_MAX_CHARS)
                    )
                })
                .collect::<Vec<_>>()
                .join("\n");

            let prompt = PROMPT_FORM_CAVITY_SCHEMA.replace("{memories}", &mem_text);
            match self.llm.complete(SYSTEM_DREAM, &prompt).await {
                Ok(resp) => {
                    *calls_used += 1;
                    result.llm_calls += 1;
                    budget_remaining -= 1;
                    result.memories_processed += ordered_nodes.len();

                    let Some(schema_data) = parse_json_object(&resp) else {
                        continue;
                    };
                    let content = schema_data["content"].as_str().unwrap_or("").trim();
                    if content.len() < 10 {
                        continue;
                    }
                    let prefix = truncate_chars(content, 40).to_string();
                    if seen_schema_prefixes
                        .iter()
                        .any(|p| content.starts_with(p.as_str()))
                    {
                        continue;
                    }

                    let llm_tags: Vec<String> = schema_data["tags"]
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .filter_map(|v| v.as_str().map(String::from))
                                .collect()
                        })
                        .unwrap_or_default();

                    let source_ids: Vec<String> =
                        ordered_nodes.iter().map(|n| n.id.0.clone()).collect();
                    let schema_salience = cav.mean_salience.clamp(0.70, 0.95);
                    let schema_tags = {
                        let mut t = vec![
                            "schema".to_string(),
                            "dream_formed".to_string(),
                            "cavity_closed".to_string(),
                            format!("support_count:{}", source_ids.len()),
                        ];
                        for lt in llm_tags {
                            if !t.contains(&lt) {
                                t.push(lt);
                            }
                        }
                        t
                    };

                    if let Ok(mut node) = cortex
                        .remember(
                            content.to_string(),
                            Some(MemoryType::Schematic),
                            Some(schema_tags),
                            Some(schema_salience),
                            scope.clone(),
                        )
                        .await
                    {
                        if let serde_json::Value::Object(ref mut map) = node.metadata {
                            map.insert("derived_from".to_string(), json!(source_ids));
                            map.insert("cavity_dim".to_string(), json!(cav.dim));
                        } else {
                            node.metadata = json!({
                                "derived_from": source_ids,
                                "cavity_dim": cav.dim,
                            });
                        }
                        match persist_node_unlocked(cortex, &node).await {
                            Ok(_) => {
                                seen_schema_prefixes.push(prefix);
                                total_schemas += 1;
                                total_cavity_schemas += 1;
                                for src_str in &source_ids {
                                    let src_id = MemoryId(src_str.clone());
                                    if src_id == node.id {
                                        continue;
                                    }
                                    let link = AssociativeLink::new(
                                        node.id.clone(),
                                        src_id.clone(),
                                        LinkType::DerivedFrom,
                                        0.7,
                                    );
                                    if cortex
                                        .associate(node.id.clone(), src_id, link)
                                        .await
                                        .is_ok()
                                    {
                                        result.links_created += 1;
                                    }
                                }
                            }
                            Err(e) => tracing::warn!(
                                "Phase 3 cavity schema persist failed for {}: {e}",
                                node.id.0
                            ),
                        }
                    }
                }
                Err(e) => tracing::warn!("Phase 3 cavity LLM call failed: {e}"),
            }
        }

        result.schemas_extracted = total_schemas;
        result.cavity_schemas_formed = total_cavity_schemas;
        result.skills_distilled = total_skills;
        result.notes = format!(
            "Formed {} schemas ({} from {} episodes, {} from {} cavities); distilled {} skills from {} \
             successful procedure clusters (budget used: {}/{})",
            total_schemas,
            total_schemas.saturating_sub(total_cavity_schemas),
            episodes.len(),
            total_cavity_schemas,
            cavity_targets.len(),
            total_skills,
            clusters_total,
            result.llm_calls,
            budget,
        );
        result.duration_secs = start.elapsed().as_secs_f64();
        Ok(result)
    }

    // -------------------------------------------------------------------------
    // Phase 4: Emotional Reprocessing — algorithmic
    // Re-apply amygdala scoring to all episode memories
    // -------------------------------------------------------------------------
    async fn emotional_reprocessing(
        &self,
        scope: &VisibilityScope,
        episodes: &[serde_json::Value],
        cortex: &Arc<CerebroCortex>,
    ) -> Result<PhaseResult> {
        let start = std::time::Instant::now();
        let mut result = PhaseResult::new("emotional_reprocessing");
        let mut seen_ids: HashSet<MemoryId> = HashSet::new();

        for ep in episodes {
            let ep_id = ep["id"].as_str().unwrap_or("");
            let mem_ids = cortex
                .storage
                .read()
                .await
                .sqlite
                .get_episode_memory_ids(ep_id)
                .await?;

            for mid in mem_ids {
                if !seen_ids.insert(mid.clone()) {
                    continue;
                }
                if let Some(mut node) = cortex
                    .storage
                    .read()
                    .await
                    .sqlite
                    .get_memory(&mid, scope)
                    .await?
                {
                    if node
                        .metadata
                        .get("emotion_reprocessed")
                        .and_then(|v| v.as_bool())
                        == Some(true)
                    {
                        continue;
                    }
                    // H-08: refresh emotional valence & arousal idempotently without
                    // re-adding store-time `salience_adj` a second time.
                    let (valence, arousal, _) = cortex.amygdala.analyze_emotion(&node.content);
                    node.emotional_valence = Some(valence);
                    node.emotional_intensity = node.emotional_intensity.max(arousal);
                    if let serde_json::Value::Object(ref mut map) = node.metadata {
                        map.insert("emotion_reprocessed".to_string(), json!(true));
                    } else {
                        node.metadata = json!({ "emotion_reprocessed": true });
                    }
                    match cortex
                        .storage
                        .read()
                        .await
                        .sqlite
                        .update_memory(&node)
                        .await
                    {
                        Ok(_) => result.memories_processed += 1,
                        Err(e) => tracing::warn!(
                            "Phase 4 emotional persist failed for {}: {e}",
                            node.id.0
                        ),
                    }
                }
            }
        }

        result.notes = format!(
            "Reprocessed emotions for {} episode memories",
            result.memories_processed,
        );
        result.duration_secs = start.elapsed().as_secs_f64();
        Ok(result)
    }

    // -------------------------------------------------------------------------
    // Phase: Variation / Mutation — LLM-assisted (exo-evolution E2 / E2b)
    //
    // Generates fresh procedure variants so competition (E1) has new alternatives
    // to select among. Two operators share the phase budget:
    //   (a) REFINEMENT (E2): take a genuinely-underperforming procedure (graded,
    //       ≥1 failure, Wilson fitness below REFINE_FITNESS_CEILING) and ask the
    //       LLM for an improved variant for the SAME task (`dream_mutated`).
    //   (b) MERGE/recombination (E2b): take the two fittest DISTINCT procedures in
    //       a niche, both above MERGE_FITNESS_FLOOR, and synthesise a hybrid that
    //       combines their strengths (`dream_merged`) — crossover, not refinement.
    //
    // Every variant inherits its parent(s)' topical (niche) tags, links back via
    // `derived_from`, and starts un-graded — so E1 treats it as novelty (exempt)
    // until it has been tried, then it competes against its parent(s) on its own
    // record. Lose/recombine → re-compete is the variation→selection loop.
    //
    // Guards: one untested variant per parent / merged child per niche (no pile-up),
    // prefix dedup against existing procedures, distinct-content merge parents, and
    // a bounded LLM budget (refinement worst-fitness first; ~half reserved for
    // merge). Junk variants are self-correcting — if one underperforms it is
    // demoted/pruned by selection, exactly like any procedure.
    // -------------------------------------------------------------------------
    async fn variation(
        &self,
        scope: &VisibilityScope,
        cortex: &Arc<CerebroCortex>,
        calls_used: &mut usize,
        budget: usize,
        overall_budget: usize,
    ) -> Result<PhaseResult> {
        let start = std::time::Instant::now();
        let mut result = PhaseResult::new("variation");

        if budget == 0 || *calls_used >= overall_budget {
            result.notes = "skipped: LLM budget is 0".into();
            result.duration_secs = start.elapsed().as_secs_f64();
            return Ok(result);
        }
        if !self.llm.is_configured() {
            result.notes = "skipped: no LLM provider configured".into();
            result.duration_secs = start.elapsed().as_secs_f64();
            return Ok(result);
        }

        let procedures = cortex
            .storage
            .read()
            .await
            .sqlite
            .list_memories_scoped(
                scope,
                &ListFilter {
                    memory_type: Some(MemoryType::Procedural),
                    limit: 500,
                    ..Default::default()
                },
            )
            .await?;

        let candidates = refine_candidates(&procedures);
        let candidates_total = candidates.len();
        result.memories_processed = candidates_total;

        // Reserve roughly half the phase budget for the merge pass (b) so a
        // refinement-heavy brain still recombines — mirrors schema_formation.
        let merge_reserve = (budget / 2).max(1);
        let mut budget_remaining = budget;
        let mut total_mutated = 0usize;

        // ---- (a) Refinement: improve a struggling procedure into a variant ----
        for idx in candidates {
            if budget_remaining <= merge_reserve || *calls_used >= overall_budget {
                break;
            }
            let parent = &procedures[idx];

            let prompt = PROMPT_REFINE_PROCEDURE.replace(
                "{procedure}",
                truncate_chars(&parent.content, DREAM_PAIR_ITEM_MAX_CHARS),
            );
            let resp = match self.llm.complete(SYSTEM_DREAM, &prompt).await {
                Ok(r) => r,
                Err(e) => {
                    tracing::warn!("variation LLM call failed: {e}");
                    continue;
                }
            };
            *calls_used += 1;
            result.llm_calls += 1;
            budget_remaining -= 1;

            let variant = match parse_json_object(&resp) {
                Some(v) => v,
                None => continue,
            };
            let content = variant["content"].as_str().unwrap_or("").trim();
            if content.len() < 10 {
                continue;
            }

            // Prefix dedup against existing procedures (incl. the parent itself, so
            // a no-op "refinement" that just echoes the original is dropped).
            let prefix = truncate_chars(content, 40);
            if procedures.iter().any(|n| n.content.starts_with(prefix)) {
                continue;
            }

            let llm_tags: Vec<String> = variant["tags"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            // Inherit the parent's topical tags so the variant lands in the SAME
            // niche it must out-compete; add the mutation markers.
            let parent_topical = parent
                .tags
                .iter()
                .filter(|t| !is_structural_tag(t))
                .cloned();
            let variant_tags = {
                let mut t = vec!["procedure".to_string(), "dream_mutated".to_string()];
                t.extend(parent_topical);
                t.extend(llm_tags);
                t.sort();
                t.dedup();
                t
            };

            let parent_id = parent.id.0.clone();
            if let Ok(mut node) = cortex
                .remember(
                    content.to_string(),
                    Some(MemoryType::Procedural),
                    Some(variant_tags),
                    Some(0.7), // unproven — below the 0.8 store default and champions
                    scope.clone(),
                )
                .await
            {
                if let serde_json::Value::Object(ref mut map) = node.metadata {
                    map.insert("derived_from".to_string(), json!([parent_id]));
                } else {
                    node.metadata = json!({ "derived_from": [parent_id] });
                }
                match persist_node_unlocked(cortex, &node).await {
                    Ok(_) => {
                        total_mutated += 1;
                        let pid = MemoryId(parent_id);
                        if pid != node.id {
                            let link = AssociativeLink::new(
                                node.id.clone(),
                                pid.clone(),
                                LinkType::DerivedFrom,
                                0.7,
                            );
                            if cortex.associate(node.id.clone(), pid, link).await.is_ok() {
                                result.links_created += 1;
                            }
                        }
                    }
                    Err(e) => tracing::warn!("variation persist failed for {}: {e}", node.id.0),
                }
            }
        }

        // ---- (b) Merge: recombine two strong same-niche procedures into a hybrid ----
        let merge_pairs = merge_candidates(&procedures);
        let merge_pairs_total = merge_pairs.len();
        let mut total_merged = 0usize;

        for (a, b) in merge_pairs {
            if budget_remaining == 0 || *calls_used >= overall_budget {
                break;
            }
            let (pa, pb) = (&procedures[a], &procedures[b]);

            let prompt = PROMPT_MERGE_PROCEDURES
                .replace(
                    "{procedure_a}",
                    truncate_chars(&pa.content, DREAM_PAIR_ITEM_MAX_CHARS),
                )
                .replace(
                    "{procedure_b}",
                    truncate_chars(&pb.content, DREAM_PAIR_ITEM_MAX_CHARS),
                );
            let resp = match self.llm.complete(SYSTEM_DREAM, &prompt).await {
                Ok(r) => r,
                Err(e) => {
                    tracing::warn!("variation merge LLM call failed: {e}");
                    continue;
                }
            };
            *calls_used += 1;
            result.llm_calls += 1;
            budget_remaining -= 1;

            let merged = match parse_json_object(&resp) {
                Some(v) => v,
                None => continue,
            };
            let content = merged["content"].as_str().unwrap_or("").trim();
            if content.len() < 10 {
                continue;
            }

            // Prefix dedup against existing procedures (incl. either parent).
            let prefix = truncate_chars(content, 40);
            if procedures.iter().any(|n| n.content.starts_with(prefix)) {
                continue;
            }

            let llm_tags: Vec<String> = merged["tags"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            // Inherit BOTH parents' topical tags so the hybrid competes in their
            // shared niche; add the merge markers.
            let parent_topical = pa
                .tags
                .iter()
                .chain(pb.tags.iter())
                .filter(|t| !is_structural_tag(t))
                .cloned();
            let variant_tags = {
                let mut t = vec!["procedure".to_string(), "dream_merged".to_string()];
                t.extend(parent_topical);
                t.extend(llm_tags);
                t.sort();
                t.dedup();
                t
            };

            let parent_ids = vec![pa.id.0.clone(), pb.id.0.clone()];
            if let Ok(mut node) = cortex
                .remember(
                    content.to_string(),
                    Some(MemoryType::Procedural),
                    Some(variant_tags),
                    Some(0.7), // unproven — competes on its own record once tried
                    scope.clone(),
                )
                .await
            {
                if let serde_json::Value::Object(ref mut map) = node.metadata {
                    map.insert("derived_from".to_string(), json!(parent_ids));
                } else {
                    node.metadata = json!({ "derived_from": parent_ids });
                }
                match persist_node_unlocked(cortex, &node).await {
                    Ok(_) => {
                        total_merged += 1;
                        for pstr in &parent_ids {
                            let pid = MemoryId(pstr.clone());
                            if pid != node.id {
                                let link = AssociativeLink::new(
                                    node.id.clone(),
                                    pid.clone(),
                                    LinkType::DerivedFrom,
                                    0.7,
                                );
                                if cortex.associate(node.id.clone(), pid, link).await.is_ok() {
                                    result.links_created += 1;
                                }
                            }
                        }
                    }
                    Err(e) => {
                        tracing::warn!("variation merge persist failed for {}: {e}", node.id.0)
                    }
                }
            }
        }

        result.procedures_mutated = total_mutated;
        result.procedures_merged = total_merged;
        result.notes = format!(
            "Refined {} of {} struggling procedures; merged {} of {} niche pairs (budget used: {}/{})",
            total_mutated, candidates_total, total_merged, merge_pairs_total, result.llm_calls, budget,
        );
        result.duration_secs = start.elapsed().as_secs_f64();
        Ok(result)
    }

    // -------------------------------------------------------------------------
    // Phase: Skill Competition — algorithmic (exo-evolution)
    //
    // Procedures sharing a topical tag compete for that niche. The fittest
    // (confidence-aware Wilson lower bound of its win/loss ledger) is marked the
    // niche CHAMPION (`skill_champion` tag); rivals trailing the champion by more
    // than COMPETITION_MARGIN are demoted (bounded salience decay + difficulty
    // bump), so a persistent loser drifts to the prune floor and is retired by the
    // pruning phase. This is relative inferiority as selection pressure — the
    // complement to slice #3's absolute-failure demotion: a subtly-worse procedure
    // can no longer survive forever simply because it is rarely *failed*.
    //
    // Novelty is protected: a procedure below COMPETITION_MIN_GRADED_USES graded
    // outcomes is exempt (`competitive_fitness` → None) and neither wins nor loses,
    // so a fresh procedure is exercised before selection can retire it. A procedure
    // that is champion of ANY niche is never demoted, even if it loses another.
    // -------------------------------------------------------------------------
    async fn skill_competition(
        &self,
        scope: &VisibilityScope,
        cortex: &Arc<CerebroCortex>,
    ) -> Result<PhaseResult> {
        let start = std::time::Instant::now();
        let mut result = PhaseResult::new("skill_competition");

        let procedures = cortex
            .storage
            .read()
            .await
            .sqlite
            .list_memories_scoped(
                scope,
                &ListFilter {
                    memory_type: Some(MemoryType::Procedural),
                    limit: 500,
                    ..Default::default()
                },
            )
            .await?;
        result.memories_processed = procedures.len();

        let CompetitionVerdicts {
            actions,
            niches_contested,
        } = compute_competition_verdicts(&procedures);

        // Apply verdicts: one DB write per node that actually changed, and at most
        // one penalty per node per cycle regardless of how many niches it lost
        // (bounded, predictable decay).
        let mut champions_marked = 0usize;
        let mut procedures_demoted = 0usize;

        for (mut node, action) in procedures.into_iter().zip(actions) {
            let has_champion_tag = is_skill_champion(&node);
            let mut changed = false;

            match action {
                CompetitionAction::Champion => {
                    if !has_champion_tag {
                        node.tags.push(SKILL_CHAMPION_TAG.to_string());
                        changed = true;
                    }
                    // L-02 / R-14: clear stale `prune_candidate` on recovered champions.
                    if node.salience > PRUNE_CANDIDATE_SALIENCE
                        && node.tags.iter().any(|t| t == "prune_candidate")
                    {
                        node.tags.retain(|t| t != "prune_candidate");
                        changed = true;
                    }
                    champions_marked += 1;
                }
                CompetitionAction::Demote => {
                    if has_champion_tag {
                        node.tags.retain(|t| t != SKILL_CHAMPION_TAG);
                    }
                    node.salience = (node.salience - COMPETITION_PENALTY).max(0.0);
                    node.strength.difficulty = (node.strength.difficulty + 0.3).min(10.0);
                    if node.salience <= PRUNE_CANDIDATE_SALIENCE
                        && !node.tags.iter().any(|t| t == "prune_candidate")
                    {
                        node.tags.push("prune_candidate".to_string());
                    }
                    procedures_demoted += 1;
                    changed = true;
                }
                CompetitionAction::Leave => {
                    if has_champion_tag {
                        node.tags.retain(|t| t != SKILL_CHAMPION_TAG);
                        changed = true;
                    }
                    if node.salience > PRUNE_CANDIDATE_SALIENCE
                        && node.tags.iter().any(|t| t == "prune_candidate")
                    {
                        node.tags.retain(|t| t != "prune_candidate");
                        changed = true;
                    }
                }
            }

            if changed {
                if let Err(e) = cortex
                    .storage
                    .read()
                    .await
                    .sqlite
                    .update_memory(&node)
                    .await
                {
                    tracing::warn!("skill_competition persist failed for {}: {e}", node.id.0);
                }
            }
        }

        result.niches_contested = niches_contested;
        result.champions_marked = champions_marked;
        result.procedures_demoted = procedures_demoted;
        let mut cereb_note = String::new();
        if cortex.jepa_config.enabled {
            match train_cerebellum_jepa(scope, cortex).await {
                Ok(Some((n_samples, steps_run, loss))) => {
                    result.jepa_pairs_trained = n_samples;
                    result.jepa_steps = steps_run;
                    result.jepa_loss = Some(loss);
                    cereb_note = format!(
                        "; JEPA cerebellum_v1 trained {steps_run} steps on {n_samples} outcomes (loss {loss:.3})"
                    );
                }
                Ok(None) => {}
                Err(e) => tracing::warn!("skill_competition cerebellum_v1 skipped: {e}"),
            }
        }
        if cortex.spinor_config.dream_tension {
            match audit_skill_niche_spin_frustration(scope, cortex).await {
                Ok(Some((frust_cnt, mean_t))) => {
                    result.frustrated_pairs = frust_cnt;
                    result.mean_glial_tension = Some(mean_t);
                    cereb_note.push_str(&format!(
                        "; spin-glass niche tension: {frust_cnt} frustrated bonds (glial_T {mean_t:.3})"
                    ));
                }
                Ok(None) => {}
                Err(e) => tracing::warn!("skill_competition spin-glass tension skipped: {e}"),
            }
        }
        result.notes = format!(
            "Contested {} niches: marked {} champions, demoted {} dominated procedures{}",
            niches_contested, champions_marked, procedures_demoted, cereb_note,
        );
        result.duration_secs = start.elapsed().as_secs_f64();
        Ok(result)
    }

    // -------------------------------------------------------------------------
    // Phase 5: Pruning — algorithmic
    // Soft-delete two classes of stale memory:
    //   A) isolated, low-salience sensory-layer memories (original rule)
    //   B) `prune_candidate`-flagged memories — procedures demoted to the floor
    //      by repeated failure (evolutionary layer, slice #3). This is what makes
    //      the failure → demote → flag → retire selection loop actually retire.
    // -------------------------------------------------------------------------
    async fn pruning(
        &self,
        scope: &VisibilityScope,
        cortex: &Arc<CerebroCortex>,
    ) -> Result<PhaseResult> {
        let start = std::time::Instant::now();
        let mut result = PhaseResult::new("pruning");

        let cutoff = Utc::now() - chrono::Duration::hours(PRUNING_MIN_AGE_HOURS);
        let cutoff_str = cutoff.to_rfc3339();

        // H-06: query stale low-salience sensory & `prune_candidate` targets directly
        // in SQL (ordered lowest-salience-first) so >1,000-row brains never starve pruning.
        let candidates = cortex
            .storage
            .read()
            .await
            .sqlite
            .list_prune_candidates(scope, &cutoff_str, PRUNING_MAX_SALIENCE, 1000)
            .await?;

        let mut pruned = 0usize;
        let mut demoted_pruned = 0usize;
        for node in &candidates {
            let prune_candidate = node.tags.iter().any(|t| t == "prune_candidate");

            let should_prune = if prune_candidate {
                true
            } else if node.layer == MemoryLayer::Sensory && node.salience <= PRUNING_MAX_SALIENCE {
                !cortex
                    .storage
                    .read()
                    .await
                    .sqlite
                    .has_any_live_link(&node.id)
                    .await?
            } else {
                false
            };
            if !should_prune {
                continue;
            }

            let prune_result = cortex
                .storage
                .write()
                .await
                .delete_memory(&node.id, scope)
                .await;
            match prune_result {
                Ok(true) => {
                    pruned += 1;
                    if prune_candidate {
                        demoted_pruned += 1;
                    }
                }
                Ok(false) => {}
                Err(e) => tracing::warn!("Phase 5 prune failed for {}: {e}", node.id.0),
            }
        }

        let now_prune = Utc::now();
        let spines_pruned = if cortex.l5_config.enabled {
            cortex
                .storage
                .write()
                .await
                .prune_nascent_spines_with_topology(
                    scope,
                    now_prune,
                    cortex.l5_config.nascent_ttl_days,
                    cortex.topo_config.enabled,
                )
                .await?
        } else {
            0
        };

        let maximal_1simplices_pruned = if cortex.topo_config.enabled {
            cortex
                .storage
                .write()
                .await
                .prune_stale_maximal_1simplices(
                    scope,
                    now_prune,
                    cortex.topo_config.max_1simplex_ttl_days,
                    cortex.topo_config.max_1simplex_max_weight,
                    200,
                )
                .await?
        } else {
            0
        };

        result.memories_processed = candidates.len();
        result.memories_pruned = pruned;
        result.spines_pruned = spines_pruned;
        result.maximal_1simplices_pruned = maximal_1simplices_pruned;
        result.notes = format!(
            "Pruned {} memories of {} candidates ({} demoted procedures, {} isolated sensory), {} expired nascent REM spine(s), and {} stale maximal 1-simplex weed(s)",
            pruned,
            candidates.len(),
            demoted_pruned,
            pruned - demoted_pruned,
            spines_pruned,
            maximal_1simplices_pruned,
        );
        result.duration_secs = start.elapsed().as_secs_f64();
        Ok(result)
    }

    // -------------------------------------------------------------------------
    // Phase 6: REM Recombination — LLM-assisted
    // Sample random memory pairs, ask LLM for unexpected connections
    // -------------------------------------------------------------------------
    async fn rem_recombination(
        &self,
        scope: &VisibilityScope,
        cortex: &Arc<CerebroCortex>,
        calls_used: &mut usize,
        budget: usize,
        overall_budget: usize,
    ) -> Result<PhaseResult> {
        let start = std::time::Instant::now();
        let mut result = PhaseResult::new("rem_recombination");

        let llm_ready = budget > 0 && *calls_used < overall_budget && self.llm.is_configured();
        let jepa_state = if cortex.jepa_config.enabled && cortex.jepa_config.offline_rem {
            cortex
                .jepa_snapshot()
                .ready_associative(cortex.jepa_config.min_steps)
        } else {
            None
        };

        // L2 (`D16`): compute neuromodulatory apical gain `eta_rem in [1.0, 1.8]` from rolling
        // prediction surprise and recent procedural failure ratio ("M-channel brake release").
        let eta_rem = if cortex.l5_config.enabled {
            let mu_e = jepa_state.as_ref().map(|s| s.ema_surprise).unwrap_or(0.30);
            let fail_ratio = cortex
                .storage
                .read()
                .await
                .sqlite
                .recent_procedure_failure_ratio(scope, 32)
                .await
                .unwrap_or(0.0);
            compute_rem_apical_gain(mu_e, fail_ratio)
        } else {
            1.0
        };
        let hyper_associative = eta_rem > 1.25;
        let max_offline_bridges = if hyper_associative {
            8usize
        } else {
            REM_PAIR_CHECKS
        };
        let offline_spine_weight = if hyper_associative { 0.25f32 } else { 0.28f32 };

        // T1.2 (`D17`, `MSG-011` Guard #4): discover unconed opposite-pole cavity chords
        // (`newer_id -> older_id`), scored via `MicroJepaPredictor` when mature or
        // `jaccard_out` (`out_strong`) in Nano / cold-JEPA mode.
        let cavity_chords =
            discover_cavity_rem_chords(scope, jepa_state.as_ref(), cortex, max_offline_bridges)
                .await?;
        let cavity_chord_keys: HashSet<(String, String)> = cavity_chords
            .iter()
            .map(|(a, b)| canonical_pair_key(&a.0, &b.0))
            .collect();

        if !llm_ready && jepa_state.is_none() && cavity_chords.is_empty() {
            result.notes = if budget == 0 || *calls_used >= overall_budget {
                "skipped: LLM budget is 0 (and JEPA predictor not yet mature)".into()
            } else {
                "skipped: no LLM provider configured (and JEPA predictor not yet mature)".into()
            };
            result.duration_secs = start.elapsed().as_secs_f64();
            return Ok(result);
        }

        // M-12(2) / PF-03: sample directly within `scope` and exclude transient `Sensory` rows.
        let nodes = cortex
            .storage
            .read()
            .await
            .sqlite
            .sample_rem_candidates(scope, REM_SAMPLE_SIZE)
            .await?;

        if (nodes.len() < 2 || (!llm_ready && nodes.is_empty())) && cavity_chords.is_empty() {
            result.notes = "Not enough accessible memories for REM recombination".into();
            result.duration_secs = start.elapsed().as_secs_f64();
            return Ok(result);
        }

        result.memories_processed = nodes.len();

        // Discover 2-hop (+ 3-hop schema-mediated when `hyper_associative`) latent REM bridge candidates.
        let raw_jepa_candidates = if let Some(ref st) = jepa_state {
            discover_jepa_rem_candidates(scope, &nodes, st, cortex, hyper_associative).await?
        } else {
            Vec::new()
        };

        // Merge prioritized structural cavity chords ahead of JEPA latent rollouts.
        let mut prioritized_candidates: Vec<(MemoryId, MemoryId)> = Vec::new();
        let mut prio_seen: HashSet<(String, String)> = HashSet::new();
        for (a, b) in cavity_chords.into_iter().chain(raw_jepa_candidates) {
            if prio_seen.insert(canonical_pair_key(&a.0, &b.0)) {
                prioritized_candidates.push((a, b));
            }
        }

        // Offline Mode (`!llm_ready`): directly mint decay-safe tentative Semantic bridges.
        if !llm_ready {
            let mut created = 0usize;
            let mut cav_minted = 0usize;
            for (src_id, tgt_id) in prioritized_candidates.into_iter().take(max_offline_bridges) {
                let is_cav = cavity_chord_keys.contains(&canonical_pair_key(&src_id.0, &tgt_id.0));
                let already_linked = {
                    let st = cortex.storage.read().await;
                    if is_cav {
                        st.sqlite
                            .has_structural_link_between(&src_id, &tgt_id)
                            .await?
                    } else {
                        st.sqlite.has_link_between(&src_id, &tgt_id).await?
                    }
                };
                if already_linked {
                    continue;
                }
                let now = Utc::now();
                let link = AssociativeLink {
                    source_id: src_id.clone(),
                    target_id: tgt_id.clone(),
                    link_type: LinkType::Semantic,
                    weight: offline_spine_weight,
                    created_at: now,
                    // PF-03: stamp `last_traversed: Some(now)` so unused tentative REM links
                    // decay cleanly over `LINK_DECAY_HALFLIFE_DAYS` in `spreading.rs`.
                    last_traversed: Some(now),
                    traversal_count: 0,
                };
                if cortex.associate(src_id, tgt_id, link).await.is_ok() {
                    created += 1;
                    if is_cav {
                        cav_minted += 1;
                    }
                }
            }
            result.links_created = created;
            result.offline_rem_bridges = created;
            result.cavity_chords_minted = cav_minted;
            result.notes = format!(
                "Offline REM minted {} tentative semantic bridge(s) ({} cavity chord(s), 0 LLM calls, eta_rem={:.2})",
                created, cav_minted, eta_rem
            );
            result.duration_secs = start.elapsed().as_secs_f64();
            return Ok(result);
        }

        if nodes.len() < 4 && prioritized_candidates.is_empty() {
            result.notes = "Not enough accessible memories for REM recombination".into();
            result.duration_secs = start.elapsed().as_secs_f64();
            return Ok(result);
        }

        let mut rng = StdRng::from_entropy();
        let mut budget_remaining = budget;
        let mut links_created = 0usize;
        let mut cavity_minted = 0usize;
        let mut pairs_checked = 0usize;
        let mut seen_id_pairs: HashSet<(String, String)> = HashSet::new();

        // Build prioritized pair queue: cavity chords & JEPA analogies first, then random sampling.
        let mut candidate_pairs: Vec<(MemoryNode, MemoryNode)> = Vec::new();
        if !prioritized_candidates.is_empty() {
            let extra_ids: Vec<MemoryId> = prioritized_candidates
                .iter()
                .flat_map(|(a, b)| [a.clone(), b.clone()])
                .collect();
            let loaded = cortex
                .storage
                .read()
                .await
                .sqlite
                .get_memories_by_ids(&extra_ids, scope)
                .await?;
            let by_id: HashMap<MemoryId, MemoryNode> =
                loaded.into_iter().map(|n| (n.id.clone(), n)).collect();
            for (aid, bid) in &prioritized_candidates {
                if let (Some(na), Some(nb)) = (by_id.get(aid), by_id.get(bid)) {
                    let key = canonical_pair_key(&aid.0, &bid.0);
                    if seen_id_pairs.insert(key) {
                        candidate_pairs.push((na.clone(), nb.clone()));
                    }
                }
            }
        }
        if nodes.len() >= 2 {
            for _ in 0..(REM_PAIR_CHECKS * 2) {
                if candidate_pairs.len() >= REM_PAIR_CHECKS * 2 {
                    break;
                }
                let i = rng.gen_range(0..nodes.len());
                let mut j = rng.gen_range(0..nodes.len());
                while j == i {
                    j = rng.gen_range(0..nodes.len());
                }
                let (na, nb) = (&nodes[i], &nodes[j]);
                if na.memory_type == nb.memory_type && rng.gen::<f32>() > 0.3 {
                    continue;
                }
                let key = if na.id.0 < nb.id.0 {
                    (na.id.0.clone(), nb.id.0.clone())
                } else {
                    (nb.id.0.clone(), na.id.0.clone())
                };
                if seen_id_pairs.insert(key) {
                    candidate_pairs.push((na.clone(), nb.clone()));
                }
            }
        }

        let mut evaluated_pairs: HashSet<(String, String)> = HashSet::new();
        let mut budget_exhausted_mid_loop = false;

        for (node_a, node_b) in candidate_pairs {
            if pairs_checked >= REM_PAIR_CHECKS {
                break;
            }
            if budget_remaining == 0 || *calls_used >= overall_budget {
                budget_exhausted_mid_loop = true;
                break;
            }

            let pkey = canonical_pair_key(&node_a.id.0, &node_b.id.0);
            let is_cav = cavity_chord_keys.contains(&pkey);
            let already_linked = {
                let st = cortex.storage.read().await;
                if is_cav {
                    st.sqlite
                        .has_structural_link_between(&node_a.id, &node_b.id)
                        .await?
                } else {
                    st.sqlite.has_link_between(&node_a.id, &node_b.id).await?
                }
            };
            if already_linked {
                evaluated_pairs.insert(pkey);
                continue;
            }

            let prompt = PROMPT_REM_CONNECT
                .replace(
                    "{memory_a}",
                    truncate_chars(&node_a.content, DREAM_PAIR_ITEM_MAX_CHARS),
                )
                .replace(
                    "{memory_b}",
                    truncate_chars(&node_b.content, DREAM_PAIR_ITEM_MAX_CHARS),
                );

            evaluated_pairs.insert(canonical_pair_key(&node_a.id.0, &node_b.id.0));
            match self.llm.complete(SYSTEM_DREAM, &prompt).await {
                Ok(resp) => {
                    *calls_used += 1;
                    result.llm_calls += 1;
                    budget_remaining -= 1;
                    pairs_checked += 1;

                    if let Some(conn) = parse_json_object(&resp) {
                        if conn["connected"].as_bool().unwrap_or(false) {
                            let weight =
                                (conn["weight"].as_f64().unwrap_or(0.4) as f32).clamp(0.1, 0.9);

                            if weight >= REM_MIN_CONN_STRENGTH {
                                let link_type =
                                    match conn["link_type"].as_str().unwrap_or("semantic") {
                                        "causal" => LinkType::Causal,
                                        "supports" => LinkType::Supports,
                                        "contradicts" => LinkType::Contradicts,
                                        _ => LinkType::Semantic,
                                    };
                                let now = Utc::now();
                                let link = AssociativeLink {
                                    source_id: node_a.id.clone(),
                                    target_id: node_b.id.clone(),
                                    link_type,
                                    weight,
                                    created_at: now,
                                    last_traversed: Some(now),
                                    traversal_count: 0,
                                };
                                if cortex
                                    .associate(node_a.id.clone(), node_b.id.clone(), link)
                                    .await
                                    .is_ok()
                                {
                                    links_created += 1;
                                    if cavity_chord_keys
                                        .contains(&canonical_pair_key(&node_a.id.0, &node_b.id.0))
                                    {
                                        cavity_minted += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                Err(e) => tracing::warn!("Phase 6 LLM call failed: {e}"),
            }
        }

        // L2 (`MSG-004` Guard #3): if LLM budget ran out mid-phase, mint up to 4 remaining
        // quota bridges strictly from UNVISITED `jepa_candidates` (never resurrecting an
        // LLM-evaluated/rejected pair).
        let mut fallback_minted = 0usize;
        if budget_exhausted_mid_loop && links_created < REM_PAIR_CHECKS {
            let remaining_quota = (REM_PAIR_CHECKS - links_created).min(4);
            for (src_id, tgt_id) in prioritized_candidates {
                if fallback_minted >= remaining_quota {
                    break;
                }
                let pkey = canonical_pair_key(&src_id.0, &tgt_id.0);
                if evaluated_pairs.contains(&pkey) {
                    continue;
                }
                let is_cav = cavity_chord_keys.contains(&pkey);
                let already_linked = {
                    let st = cortex.storage.read().await;
                    if is_cav {
                        st.sqlite
                            .has_structural_link_between(&src_id, &tgt_id)
                            .await?
                    } else {
                        st.sqlite.has_link_between(&src_id, &tgt_id).await?
                    }
                };
                if already_linked {
                    continue;
                }
                let now = Utc::now();
                let link = AssociativeLink {
                    source_id: src_id.clone(),
                    target_id: tgt_id.clone(),
                    link_type: LinkType::Semantic,
                    weight: 0.25,
                    created_at: now,
                    last_traversed: Some(now),
                    traversal_count: 0,
                };
                if cortex.associate(src_id, tgt_id, link).await.is_ok() {
                    links_created += 1;
                    fallback_minted += 1;
                    if is_cav {
                        cavity_minted += 1;
                    }
                }
            }
        }

        result.links_created = links_created;
        result.offline_rem_bridges = fallback_minted;
        result.cavity_chords_minted = cavity_minted;
        result.notes = format!(
            "Checked {} pairs, created {} new connections ({} offline fallback, budget used: {}/{}, eta_rem={:.2})",
            pairs_checked, links_created, fallback_minted, result.llm_calls, budget, eta_rem,
        );
        result.duration_secs = start.elapsed().as_secs_f64();
        Ok(result)
    }
}

// ---------------------------------------------------------------------------
// JSON extraction helpers — handle `<think>` blocks, markdown fences & prose (`M-12`)
// ---------------------------------------------------------------------------
fn strip_fences(text: &str) -> String {
    let mut s = text.trim().to_string();
    // Strip `<think>...</think>` blocks emitted by reasoning models.
    while let Some(open) = s.find("<think>") {
        if let Some(rel_close) = s[open + 7..].find("</think>") {
            s.replace_range(open..open + 7 + rel_close + 8, "");
        } else {
            break;
        }
    }
    let cleaned = s.trim();
    if cleaned.contains("```") {
        cleaned
            .lines()
            .filter(|l| !l.trim().starts_with("```"))
            .collect::<Vec<_>>()
            .join("\n")
            .trim()
            .to_string()
    } else {
        cleaned.to_string()
    }
}

fn parse_json_array(text: &str) -> Option<Vec<serde_json::Value>> {
    let cleaned = strip_fences(text);
    if let Ok(serde_json::Value::Array(arr)) = serde_json::from_str::<serde_json::Value>(&cleaned) {
        return Some(arr);
    }
    for (idx, ch) in cleaned.char_indices() {
        if ch == '[' {
            let mut stream = serde_json::Deserializer::from_str(&cleaned[idx..])
                .into_iter::<serde_json::Value>();
            if let Some(Ok(serde_json::Value::Array(arr))) = stream.next() {
                return Some(arr);
            }
        }
    }
    None
}

fn parse_json_object(text: &str) -> Option<serde_json::Value> {
    let cleaned = strip_fences(text);
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(&cleaned) {
        if v.is_object() {
            return Some(v);
        }
    }
    for (idx, ch) in cleaned.char_indices() {
        if ch == '{' {
            let mut stream = serde_json::Deserializer::from_str(&cleaned[idx..])
                .into_iter::<serde_json::Value>();
            if let Some(Ok(v)) = stream.next() {
                if v.is_object() {
                    return Some(v);
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Helpers — truncation, procedure fitness, tag classification
// ---------------------------------------------------------------------------

/// Truncate `s` to at most `max_chars` characters on a char boundary.
/// Byte-indexed slicing (`&s[..n]`) panics when `n` lands mid-multibyte-char
/// (emoji, CJK, smart quotes); this is panic-safe.
fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

/// Outcome-graded fitness of a procedure, in `[0,1]` — the selection signal for
/// skill distillation (build slice #1). The only outcome signals on a node are
/// salience (rises on every graded use: +0.1 success, decays on failure) and
/// FSRS difficulty (rises on failure). So reward salience and penalise difficulty
/// above the `FSRS_INITIAL_DIFFICULTY` (5.0) baseline: an unfailed procedure keeps
/// its full salience, a repeatedly-failed one is driven toward zero and excluded.
fn procedure_fitness(node: &MemoryNode) -> f32 {
    let salience = node.salience.clamp(0.0, 1.0);
    let span = (10.0 - FSRS_INITIAL_DIFFICULTY).max(f32::EPSILON);
    let failure_penalty =
        ((node.strength.difficulty - FSRS_INITIAL_DIFFICULTY).max(0.0) / span).clamp(0.0, 1.0);
    (salience * (1.0 - failure_penalty)).clamp(0.0, 1.0)
}

/// True for tags that mark a memory's *role* or bookkeeping rather than its
/// *topic*. Excluded wherever tags define clusters (pattern extraction, skill
/// distillation, competition niches) so clusters form on subject matter
/// (e.g. "slint", "async") not on markers like `session_note` or `agent:*`.
pub(crate) fn is_structural_tag(tag: &str) -> bool {
    matches!(
        tag,
        "procedure"
            | "dream_extracted"
            | "schema"
            | "skill"
            | "dream_formed"
            | "dream_distilled"
            | "dream_mutated"
            | "dream_merged"
            | "skill_champion"
            | "prune_candidate"
            | "session_note"
    ) || [
        "support_count:",
        "priority:",
        "session_type:",
        "agent:",
        "source:",
    ]
    .iter()
    .any(|prefix| tag.starts_with(prefix))
}

/// Tag → indices (in iteration order) over the given nodes, skipping
/// structural/bookkeeping tags — clusters must form on subject matter, and the
/// bookkeeping tags are the most common ones in a real store, so an unfiltered
/// map spends the phase's LLM budget on grab-bag groups.
fn topical_tag_map<'a>(
    nodes: impl IntoIterator<Item = &'a MemoryNode>,
) -> HashMap<String, Vec<usize>> {
    let mut map: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, node) in nodes.into_iter().enumerate() {
        for tag in &node.tags {
            if is_structural_tag(tag) {
                continue;
            }
            map.entry(tag.clone()).or_default().push(i);
        }
    }
    map
}
/// Read a procedure's win/loss ledger (`metadata.outcomes`, written by
/// `record_procedure_outcome`) as `(successes, failures)`. `None` if the
/// procedure has never been graded — the ungraded case the competition phase
/// treats as exempt.
fn outcome_stats(node: &MemoryNode) -> Option<(u32, u32)> {
    let o = node.metadata.get("outcomes")?;
    let s = o.get("successes").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    let f = o.get("failures").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    if s + f == 0 {
        None
    } else {
        Some((s, f))
    }
}

/// 95% Wilson score interval lower bound of the success proportion for `s`
/// successes in `n = s + f` graded outcomes. Confidence-aware: a perfect 1/1
/// (LB ≈ 0.21) scores well below a proven 8/10 (LB ≈ 0.49), so a single lucky
/// success cannot dominate a niche over a procedure with a real track record.
/// Returns 0.0 for `n == 0`.
fn wilson_lower_bound(successes: u32, failures: u32) -> f32 {
    let n = (successes + failures) as f32;
    if n <= 0.0 {
        return 0.0;
    }
    const Z: f32 = 1.96; // 95% confidence
    let z2 = Z * Z;
    let phat = successes as f32 / n;
    let denom = 1.0 + z2 / n;
    let centre = phat + z2 / (2.0 * n);
    let margin = Z * ((phat * (1.0 - phat) + z2 / (4.0 * n)) / n).sqrt();
    ((centre - margin) / denom).clamp(0.0, 1.0)
}

/// Confidence-aware fitness used to rank procedures within a competition niche.
/// `Some(wilson_lower_bound)` once a procedure has at least
/// `COMPETITION_MIN_GRADED_USES` graded outcomes; `None` (exempt — neither
/// champion nor demotable) below that bar, which is how novelty is protected.
fn competitive_fitness(node: &MemoryNode) -> Option<f32> {
    let (s, f) = outcome_stats(node)?;
    if s + f < COMPETITION_MIN_GRADED_USES {
        return None;
    }
    Some(wilson_lower_bound(s, f))
}

/// The tag the competition phase stamps on the fittest procedure of a niche. The
/// single source of truth for the literal — read it via [`is_skill_champion`]
/// rather than re-spelling the string at call sites.
pub const SKILL_CHAMPION_TAG: &str = "skill_champion";

/// True if `node` is the marked champion of ≥1 competition niche
/// (carries [`SKILL_CHAMPION_TAG`], stamped by the dream `skill_competition`
/// phase).
pub fn is_skill_champion(node: &MemoryNode) -> bool {
    node.tags.iter().any(|t| t == SKILL_CHAMPION_TAG)
}

/// Champion-aware retrieval rank for a procedure — higher surfaces first. The
/// public counterpart to the competition phase's ordering, so the MCP retrieval
/// path (`find_relevant_procedures`, `cognitive_bootstrap`) prefers the same
/// procedures competition crowned rather than inventing a second, drifting
/// notion of "best". A niche champion gets a full +1.0 band so it always leads
/// the field; within a band, a graded procedure ranks by its confidence-aware
/// Wilson fitness and an ungraded one falls back to its raw salience — novelty
/// stays visible instead of sinking under proven-but-mediocre rivals.
pub fn retrieval_rank(node: &MemoryNode) -> f32 {
    let base = competitive_fitness(node).unwrap_or(node.salience);
    if is_skill_champion(node) {
        base + 1.0
    } else {
        base
    }
}

/// The `metadata.derived_from` provenance ids of a memory (the procedures/episodes
/// it was distilled or mutated from), or empty if none.
fn derived_from_ids(node: &MemoryNode) -> Vec<String> {
    node.metadata
        .get("derived_from")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

/// True if some existing procedure is an UNGRADED variant of `parent_id` — a
/// `dream_mutated` child deriving from it that has not yet been tried. Used so the
/// variation phase never spawns a second untested variant of a parent before the
/// first has earned an outcome (no untested-variant pile-up).
fn has_pending_variant(procedures: &[MemoryNode], parent_id: &str) -> bool {
    procedures.iter().any(|n| {
        outcome_stats(n).is_none()
            && n.tags.iter().any(|t| t == "dream_mutated")
            && derived_from_ids(n).iter().any(|id| id == parent_id)
    })
}

/// Indices of procedures worth refining (E2 variation), worst-fitness first.
/// A candidate is a graded procedure that has actually failed (≥1 failure) and
/// whose Wilson fitness is below `REFINE_FITNESS_CEILING` — genuinely
/// underperforming — and that does not already have an untested variant awaiting
/// trial. Pure (no I/O) so candidate selection is unit-testable. Sorting worst
/// first means a limited LLM budget refines the most-struggling procedures.
fn refine_candidates(procedures: &[MemoryNode]) -> Vec<usize> {
    let mut scored: Vec<(usize, f32)> = procedures
        .iter()
        .enumerate()
        .filter_map(|(i, n)| {
            let (s, f) = outcome_stats(n)?;
            if f == 0 {
                return None; // never failed → not struggling
            }
            let fit = wilson_lower_bound(s, f);
            if fit >= REFINE_FITNESS_CEILING {
                return None;
            }
            Some((i, fit))
        })
        .filter(|&(i, _)| !has_pending_variant(procedures, &procedures[i].id.0))
        .collect();
    scored.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    scored.into_iter().map(|(i, _)| i).collect()
}

/// True if a niche already holds an UNGRADED merged child — a `dream_merged`
/// procedure carrying `niche_tag` that has not yet been tried. Used so the merge
/// pass doesn't recombine the same niche every cycle before its last hybrid has
/// earned an outcome (no untested-merge pile-up).
fn has_pending_merge(procedures: &[MemoryNode], niche_tag: &str) -> bool {
    procedures.iter().any(|n| {
        outcome_stats(n).is_none()
            && n.tags.iter().any(|t| t == "dream_merged")
            && n.tags.iter().any(|t| t == niche_tag)
    })
}

/// Whether two procedure contents share a 40-char prefix — a cheap "these are
/// effectively the same procedure" check, so the merge pass doesn't recombine
/// near-duplicates (no new strength to combine).
fn same_prefix(a: &str, b: &str) -> bool {
    truncate_chars(a, 40) == truncate_chars(b, 40)
}

/// Pairs of procedure indices worth merging (E2b recombination): within each
/// niche, the fittest procedure and the best DISTINCT-content partner, both at or
/// above `MERGE_FITNESS_FLOOR` (two *proven* approaches, not a champion + a weak
/// straggler). Niches that already hold an untested merged child are skipped, and
/// each unordered pair is emitted once. Pure (no I/O) so it is unit-testable.
fn merge_candidates(procedures: &[MemoryNode]) -> Vec<(usize, usize)> {
    let fitness: Vec<Option<f32>> = procedures.iter().map(competitive_fitness).collect();

    // Niche = topical tag → indices of the eligible procedures carrying it.
    let mut niches: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, node) in procedures.iter().enumerate() {
        if fitness[i].is_none() {
            continue;
        }
        for tag in &node.tags {
            if is_structural_tag(tag) {
                continue;
            }
            niches.entry(tag.clone()).or_default().push(i);
        }
    }

    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut seen: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();

    for (tag, members) in &niches {
        if members.len() < 2 {
            continue;
        }
        if has_pending_merge(procedures, tag) {
            continue;
        }

        // Rank the niche by fitness, descending.
        let mut ranked = members.clone();
        ranked.sort_by(|&a, &b| {
            fitness[b]
                .unwrap()
                .partial_cmp(&fitness[a].unwrap())
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let best = ranked[0];
        if fitness[best].unwrap() < MERGE_FITNESS_FLOOR {
            continue;
        }
        // Best partner that is also proven and not a near-duplicate of the best.
        let partner = ranked.iter().skip(1).copied().find(|&idx| {
            fitness[idx].unwrap() >= MERGE_FITNESS_FLOOR
                && !same_prefix(&procedures[best].content, &procedures[idx].content)
        });

        if let Some(p) = partner {
            let key = if best < p { (best, p) } else { (p, best) };
            if seen.insert(key) {
                pairs.push(key);
            }
        }
    }

    pairs
}

/// What the competition phase should do to one procedure this cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CompetitionAction {
    /// Champion of ≥1 niche — mark `skill_champion`. A champion of any niche is
    /// never demoted, even if it loses another (it is the best at *something*).
    Champion,
    /// Dominated in ≥1 niche and champion of none — selected against (decay +
    /// prune-flag at the floor).
    Demote,
    /// Neither — left alone (any stale `skill_champion` marker is cleared).
    Leave,
}

/// Result of one competition round, indexed parallel to the input procedure
/// slice, plus the contest count for the phase report.
struct CompetitionVerdicts {
    actions: Vec<CompetitionAction>,
    niches_contested: usize,
}

/// Pure core of the competition phase: from the procedure set, decide each
/// procedure's action this cycle. Separated from I/O so the full selection rule
/// (including "champion of any niche is never demoted") is unit-testable without a
/// database. A procedure is a contender in a niche only when `competitive_fitness`
/// is `Some` (graded past the novelty bar); ungraded procedures never appear in a
/// niche, so they can neither win nor be dominated → `Leave`.
fn compute_competition_verdicts(procedures: &[MemoryNode]) -> CompetitionVerdicts {
    let fitness: Vec<Option<f32>> = procedures.iter().map(competitive_fitness).collect();

    // Niche = topical tag → indices of the eligible procedures carrying it.
    let mut niches: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, node) in procedures.iter().enumerate() {
        if fitness[i].is_none() {
            continue;
        }
        for tag in &node.tags {
            if is_structural_tag(tag) {
                continue;
            }
            niches.entry(tag.clone()).or_default().push(i);
        }
    }

    let mut won_any = vec![false; procedures.len()];
    let mut dominated = vec![false; procedures.len()];
    let mut niches_contested = 0usize;

    for members in niches.values() {
        if members.len() < COMPETITION_MIN_NICHE {
            continue;
        }
        niches_contested += 1;

        // Champion = highest fitness in the niche (ties keep the first seen).
        let champion = *members
            .iter()
            .max_by(|&&a, &&b| {
                fitness[a]
                    .unwrap()
                    .partial_cmp(&fitness[b].unwrap())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        won_any[champion] = true;

        let champ_fit = fitness[champion].unwrap();
        for &idx in members {
            if idx == champion {
                continue;
            }
            if champ_fit - fitness[idx].unwrap() > COMPETITION_MARGIN {
                dominated[idx] = true;
            }
        }
    }

    // Champion wins over Demote: being best at one thing beats losing another.
    let actions = (0..procedures.len())
        .map(|i| {
            if won_any[i] {
                CompetitionAction::Champion
            } else if dominated[i] {
                CompetitionAction::Demote
            } else {
                CompetitionAction::Leave
            }
        })
        .collect();

    CompetitionVerdicts {
        actions,
        niches_contested,
    }
}

// ---------------------------------------------------------------------------
// Report types — mirror Python DreamReport / PhaseReport
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DreamReport {
    pub agent_id: Option<String>,
    pub episodes_consolidated: usize,
    pub total_llm_calls: usize,
    pub total_duration_secs: f64,
    pub success: bool,
    pub phases: Vec<PhaseResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseResult {
    pub phase: String,
    pub memories_processed: usize,
    pub links_created: usize,
    pub links_strengthened: usize,
    pub memories_pruned: usize,
    pub schemas_extracted: usize,
    /// Abstract skills distilled from successful procedure clusters in phase 3
    /// (evolutionary layer). `#[serde(default)]` keeps older persisted reports
    /// (which lack the field) deserialisable.
    #[serde(default)]
    pub skills_distilled: usize,
    /// Niche-competition counters (exo-evolution `skill_competition` phase).
    /// `#[serde(default)]` keeps older persisted reports deserialisable.
    #[serde(default)]
    pub niches_contested: usize,
    #[serde(default)]
    pub champions_marked: usize,
    #[serde(default)]
    pub procedures_demoted: usize,
    /// Procedures refined into fresh variants by the variation phase (E2).
    #[serde(default)]
    pub procedures_mutated: usize,
    /// Procedure pairs recombined into hybrid variants by the variation phase (E2b).
    #[serde(default)]
    pub procedures_merged: usize,
    pub procedures_extracted: usize,
    /// Colony C2: extraction candidates that semantically matched an EXISTING
    /// procedure (≥ the rediscovery similarity floor) and reinforced it instead of
    /// storing a fragment. novel-vs-treading-water, visible in the dream journal.
    /// `#[serde(default)]` keeps older persisted reports deserialisable.
    #[serde(default)]
    pub procedures_rediscovered: usize,
    /// Micro-JEPA transition pairs trained during Dream Phase 1 (`J2`).
    #[serde(default)]
    pub jepa_pairs_trained: usize,
    /// Micro-JEPA mini-batch AdamW steps executed in this phase (`J2`).
    #[serde(default)]
    pub jepa_steps: u64,
    /// Final Micro-JEPA batch loss recorded in this phase (`J2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jepa_loss: Option<f32>,
    /// Tentative semantic bridges minted by zero-LLM Offline REM (`J2`).
    #[serde(default)]
    pub offline_rem_bridges: usize,
    /// Untouched nascent REM spines pruned past `nascent_ttl_days` (`L2`).
    #[serde(default)]
    pub spines_pruned: usize,
    /// Schematic cone memories synthesized across unconed topological cavities (`T1.1`).
    #[serde(default)]
    pub cavity_schemas_formed: usize,
    /// Opposite-pole cavity chord bridges minted in REM recombination (`T1.2`).
    #[serde(default)]
    pub cavity_chords_minted: usize,
    /// Stale untouched `<= 0.40` maximal 1-simplex weed links pruned (`T3.2`).
    #[serde(default)]
    pub maximal_1simplices_pruned: usize,
    /// Contradictory / frustrated bond pairs detected by `SP1` spin-glass Dream tension (`D21`).
    #[serde(default)]
    pub frustrated_pairs: usize,
    /// Mean local Glial Tension across audited `SP1` spin-glass clusters (`D21`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_glial_tension: Option<f32>,
    pub episodes_consolidated: usize,
    pub llm_calls: usize,
    pub duration_secs: f64,
    pub notes: String,
    pub success: bool,
}

impl PhaseResult {
    fn new(phase: &str) -> Self {
        Self {
            phase: phase.into(),
            memories_processed: 0,
            links_created: 0,
            links_strengthened: 0,
            memories_pruned: 0,
            schemas_extracted: 0,
            skills_distilled: 0,
            niches_contested: 0,
            champions_marked: 0,
            procedures_demoted: 0,
            procedures_mutated: 0,
            procedures_merged: 0,
            procedures_extracted: 0,
            procedures_rediscovered: 0,
            jepa_pairs_trained: 0,
            jepa_steps: 0,
            jepa_loss: None,
            offline_rem_bridges: 0,
            spines_pruned: 0,
            cavity_schemas_formed: 0,
            cavity_chords_minted: 0,
            maximal_1simplices_pruned: 0,
            frustrated_pairs: 0,
            mean_glial_tension: None,
            episodes_consolidated: 0,
            llm_calls: 0,
            duration_secs: 0.0,
            notes: String::new(),
            success: true,
        }
    }

    fn failed(phase: &str, notes: &str) -> Self {
        let mut r = Self::new(phase);
        r.success = false;
        r.notes = notes.into();
        r
    }
}

// ---------------------------------------------------------------------------
// Micro-JEPA Dream Phase 1 (`associative_v1` Replay) & Phase 8 (Offline REM)
// ---------------------------------------------------------------------------

async fn train_associative_jepa(
    scope: &VisibilityScope,
    episode_ids: &[String],
    cortex: &Arc<CerebroCortex>,
) -> Result<Option<(usize, u64, f32)>> {
    use crate::{
        config::EMBEDDING_DIM,
        jepa::{
            train_epochs, AssociativeJepaState, JepaModelRecord, MicroJepaPredictor,
            TransitionCondition, ARCH_VERSION_ASSOCIATIVE, MODEL_KEY_ASSOCIATIVE,
        },
        storage::vector::cosine,
    };

    const MIN_TRAIN_PAIRS: usize = 8;
    const MAX_HARVEST_PAIRS: usize = 1024;

    let samples = cortex
        .storage
        .read()
        .await
        .sqlite
        .harvest_jepa_replay_pairs(scope, episode_ids, EMBEDDING_DIM, MAX_HARVEST_PAIRS)
        .await?;

    if samples.len() < MIN_TRAIN_PAIRS {
        return Ok(None);
    }

    let prev = cortex.jepa_snapshot().associative.clone();
    let (mut predictor, prev_steps, prev_loss, prev_mu, prev_var) = match prev {
        Some(ref st) if st.predictor.embed_dim == EMBEDDING_DIM => (
            st.predictor.clone(),
            st.step_count,
            st.ema_loss,
            st.ema_surprise,
            st.var_surprise,
        ),
        _ => (MicroJepaPredictor::new_default(2026), 0, 0.0, 0.35, 0.04),
    };

    let pairs_count = samples.len();
    let seed = 2026u64
        .wrapping_add(prev_steps)
        .wrapping_add(pairs_count as u64);

    let (trained_pred, summary, cal_mu, cal_var) = tokio::task::spawn_blocking(move || {
        let Some(sum) = train_epochs(&mut predictor, &samples, 3, 64, 2.5e-3, 1e-4, seed) else {
            return (predictor, None, prev_mu, prev_var);
        };

        // J-M5: empirically calibrate rolling surprise baseline (mu_e, sigma_e^2) across up to
        // 128 harvested transitions so `remember()` never writes 5 MB blobs on the hot path.
        let mut errs = Vec::with_capacity(samples.len().min(128));
        for s in samples.iter().take(128) {
            let heads = predictor.predict(&s.sx, TransitionCondition::TemporalNext);
            let best_cos = heads
                .iter()
                .map(|h| cosine(h, &s.sy))
                .fold(-1.0f32, f32::max);
            let err = (1.0 - best_cos).clamp(0.0, 2.0);
            if err.is_finite() {
                errs.push(err);
            }
        }
        let (mu, var) = if errs.len() >= 4 {
            let mean = errs.iter().sum::<f32>() / (errs.len() as f32);
            let v = errs
                .iter()
                .map(|&e| {
                    let d = e - mean;
                    d * d
                })
                .sum::<f32>()
                / (errs.len() as f32);
            // Smooth EMA blend with prior baseline; floor variance >= 0.0025 (sigma >= 0.05, J-M5).
            let blended_mu = if prev_steps == 0 {
                mean
            } else {
                0.6 * prev_mu + 0.4 * mean
            };
            let blended_var = if prev_steps == 0 {
                v.max(0.0025)
            } else {
                (0.6 * prev_var + 0.4 * v).max(0.0025)
            };
            (blended_mu, blended_var)
        } else {
            (prev_mu, prev_var.max(0.0025))
        };

        (predictor, Some(sum), mu, var)
    })
    .await?;

    let Some(sum) = summary else {
        return Ok(None);
    };

    let new_step_count = prev_steps.saturating_add(sum.steps_run);
    let new_ema_loss = if prev_steps == 0 {
        sum.final_loss
    } else {
        0.7 * prev_loss + 0.3 * sum.final_loss
    };
    let updated_at = Utc::now().to_rfc3339();

    let rec = JepaModelRecord {
        model_key: MODEL_KEY_ASSOCIATIVE.to_string(),
        embed_model_id: cortex.jepa_config.embed_model_id.clone(),
        embed_dim: EMBEDDING_DIM,
        arch_version: ARCH_VERSION_ASSOCIATIVE,
        step_count: new_step_count,
        ema_loss: new_ema_loss,
        ema_surprise: cal_mu,
        var_surprise: cal_var,
        weights_blob: trained_pred.to_cjep_bytes(),
        updated_at: updated_at.clone(),
    };

    // D1 invariant: persist to SQLite FIRST, then swap in-memory snapshot.
    cortex
        .storage
        .read()
        .await
        .sqlite
        .save_jepa_model(&rec)
        .await?;

    cortex
        .publish_associative_jepa(AssociativeJepaState {
            predictor: trained_pred,
            embed_model_id: rec.embed_model_id,
            step_count: new_step_count,
            ema_loss: new_ema_loss,
            ema_surprise: cal_mu,
            var_surprise: cal_var,
            eff_batch_size: sum.eff_batch_size,
            updated_at: Some(updated_at),
        })
        .await;

    Ok(Some((pairs_count, sum.steps_run, sum.final_loss)))
}

fn canonical_pair_key(a: &str, b: &str) -> (String, String) {
    if a < b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

/// Neuromodulatory apical gain $\eta_{\text{rem}} \in [1.0, 1.8]$ for Dream Exec #8 REM (`L2`, `D16`).
///
/// Models 5-HT2A / M-channel brake release when the agent encounters elevated prediction
/// surprise ($\mu_e > 0.25$) or recent procedural failures, unlocking 3-hop schema-mediated
/// rollouts and wider cross-domain structural analogies when $\eta_{\text{rem}} > 1.25$.
pub fn compute_rem_apical_gain(ema_surprise: f32, fail_ratio: f32) -> f32 {
    let mu = if ema_surprise.is_finite() {
        ema_surprise.max(0.0)
    } else {
        0.30
    };
    let fr = if fail_ratio.is_finite() {
        fail_ratio.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (1.0 + 0.70 * (mu - 0.25).max(0.0) + 0.65 * fr).clamp(1.0, 1.8)
}

/// Discover unlinked opposite-pole cavity chords `(newer_id, older_id)` for Exec #8 REM (`T1.2`).
///
/// Uses `MicroJepaPredictor` alignment when mature & embedded, falling back cleanly to
/// `jaccard_out` (`out_strong`, `MSG-011` Guard #4) in `--no-default-features` Nano / cold mode.
async fn discover_cavity_rem_chords(
    scope: &VisibilityScope,
    jepa_state: Option<&Arc<crate::jepa::AssociativeJepaState>>,
    cortex: &Arc<CerebroCortex>,
    max_chords: usize,
) -> Result<Vec<(MemoryId, MemoryId)>> {
    if !cortex.topo_config.enabled || max_chords == 0 {
        return Ok(Vec::new());
    }
    let _ = cortex.refresh_graph_if_stale().await;

    let (cavities, headers) = {
        let storage = cortex.storage.read().await;
        let headers = storage.sqlite.load_topology_headers(scope).await?;
        let digraph =
            crate::topology::StructuralDigraph::build(&storage.graph, &headers, Utc::now(), true);
        (crate::topology::detect_unconed_cavities(&digraph), headers)
    };
    if cavities.is_empty() {
        return Ok(Vec::new());
    }

    let mut pole_ids: Vec<MemoryId> = Vec::new();
    for cav in &cavities {
        if let Some((ref newer, ref older)) = cav.chord_poles {
            pole_ids.push(newer.clone());
            pole_ids.push(older.clone());
        }
    }
    let pole_embs = if let Some(st) = jepa_state {
        cortex
            .storage
            .read()
            .await
            .sqlite
            .get_embeddings_by_ids(&pole_ids, st.predictor.embed_dim)
            .await
            .unwrap_or_default()
    } else {
        HashMap::new()
    };

    let storage = cortex.storage.read().await;
    let mut seen: HashSet<(String, String)> = HashSet::new();
    let mut scored: Vec<(MemoryId, MemoryId, f32)> = Vec::new();

    for cav in cavities {
        let Some((newer, older)) = cav.chord_poles else {
            continue;
        };
        if newer == older {
            continue;
        }
        if scope.agent_id.is_some() {
            let writable = headers
                .get(&newer)
                .is_some_and(|h| scope.can_write(h.agent_id.as_ref()))
                || headers
                    .get(&older)
                    .is_some_and(|h| scope.can_write(h.agent_id.as_ref()));
            if !writable {
                continue;
            }
        }
        if !seen.insert(canonical_pair_key(&newer.0, &older.0)) {
            continue;
        }
        if storage
            .sqlite
            .has_structural_link_between(&newer, &older)
            .await?
        {
            continue;
        }

        let rank_opt = if let Some(st) = jepa_state {
            let sn = pole_embs
                .get(&newer)
                .and_then(|v| crate::jepa::l2_normalize_checked(v));
            let so = pole_embs
                .get(&older)
                .and_then(|v| crate::jepa::l2_normalize_checked(v));
            if let (Some(sn_u), Some(so_u)) = (sn, so) {
                let mut best_cos = -1.0f32;
                for cond in [
                    crate::jepa::TransitionCondition::CoActivated,
                    crate::jepa::TransitionCondition::AnalogicalBridge,
                ] {
                    for head in st.predictor.predict(&sn_u, cond) {
                        let c = crate::storage::vector::cosine(&head, &so_u);
                        if c > best_cos {
                            best_cos = c;
                        }
                    }
                }
                if best_cos >= 0.25 || cav.jaccard >= 0.34 {
                    Some(0.55 * best_cos.max(0.0) + 0.45 * cav.jaccard)
                } else {
                    None
                }
            } else if cav.jaccard >= 0.34 {
                Some(cav.score)
            } else {
                None
            }
        } else if cav.jaccard >= 0.34 {
            Some(cav.score)
        } else {
            None
        };

        if let Some(sc) = rank_opt {
            scored.push((newer, older, sc));
        }
    }

    scored.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0 .0.cmp(&b.0 .0))
            .then_with(|| a.1 .0.cmp(&b.1 .0))
    });
    scored.truncate(max_chords);
    Ok(scored.into_iter().map(|(a, b, _)| (a, b)).collect())
}

async fn discover_jepa_rem_candidates(
    scope: &VisibilityScope,
    sampled_nodes: &[MemoryNode],
    jepa_state: &Arc<crate::jepa::AssociativeJepaState>,
    cortex: &Arc<CerebroCortex>,
    hyper_associative: bool,
) -> Result<Vec<(MemoryId, MemoryId)>> {
    use crate::{
        jepa::{l2_normalize_checked, TransitionCondition},
        storage::vector::cosine,
    };

    // Filter to salient non-Sensory anchors (`RFC-JEPA-02` §3 + `PF-03`).
    let anchors: Vec<&MemoryNode> = sampled_nodes
        .iter()
        .filter(|n| n.layer != MemoryLayer::Sensory && n.salience >= 0.45)
        .collect();
    if anchors.is_empty() {
        return Ok(Vec::new());
    }

    let anchor_ids: Vec<MemoryId> = anchors.iter().map(|n| n.id.clone()).collect();
    let dim = jepa_state.predictor.embed_dim;

    let (vec_available, anchor_embs) = {
        let storage = cortex.storage.read().await;
        if !storage.vector.is_vec_available() {
            return Ok(Vec::new());
        }
        let embs = storage
            .sqlite
            .get_embeddings_by_ids(&anchor_ids, dim)
            .await?;
        (true, embs)
    };
    let _ = vec_available;

    // 2-step latent rollout: s_A -> CausalLink -> s_1 -> AnalogicalBridge -> s_2
    let mut rollouts: Vec<(MemoryId, Vec<f32>, Vec<f32>)> = Vec::new();
    for a_node in &anchors {
        let Some(raw_a) = anchor_embs.get(&a_node.id) else {
            continue;
        };
        let Some(sa) = l2_normalize_checked(raw_a) else {
            continue;
        };
        let hop1_heads = jepa_state
            .predictor
            .predict(&sa, TransitionCondition::CausalLink);
        for h1 in hop1_heads {
            let hop2_heads = jepa_state
                .predictor
                .predict(&h1, TransitionCondition::AnalogicalBridge);
            for s2 in hop2_heads {
                rollouts.push((a_node.id.clone(), sa.clone(), s2));
            }
        }

        // L2 (`D16`): under elevated neuromodulatory gain (`eta_rem > 1.25`), add a
        // 3-hop schema-mediated rollout (`SchemaAbstraction -> CausalLink -> AnalogicalBridge`).
        if hyper_associative {
            let schema_heads = jepa_state
                .predictor
                .predict(&sa, TransitionCondition::SchemaAbstraction);
            for sh in schema_heads {
                for ch in jepa_state
                    .predictor
                    .predict(&sh, TransitionCondition::CausalLink)
                {
                    for s3 in jepa_state
                        .predictor
                        .predict(&ch, TransitionCondition::AnalogicalBridge)
                    {
                        rollouts.push((a_node.id.clone(), sa.clone(), s3));
                    }
                }
            }
        }
    }

    if rollouts.is_empty() {
        return Ok(Vec::new());
    }

    let (scope_sql, scope_params) = scope.sql_filter();
    let storage = cortex.storage.read().await;
    let mut scored: Vec<(MemoryId, MemoryId, f32)> = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();

    for (aid, sa, s2) in rollouts {
        let hits = storage
            .vector
            .search_by_vector(&s2, 6, scope_sql, &scope_params)
            .await?;
        if hits.is_empty() {
            continue;
        }
        let cand_ids: Vec<MemoryId> = hits
            .iter()
            .filter(|(bid, conv_sim)| *bid != aid && *conv_sim >= 0.72)
            .map(|(bid, _)| bid.clone())
            .collect();
        if cand_ids.is_empty() {
            continue;
        }
        let cand_embs = storage.sqlite.get_embeddings_by_ids(&cand_ids, dim).await?;
        let cand_nodes = storage.sqlite.get_memories_by_ids(&cand_ids, scope).await?;
        let non_sensory: HashSet<MemoryId> = cand_nodes
            .into_iter()
            .filter(|n| n.layer != MemoryLayer::Sensory)
            .map(|n| n.id)
            .collect();

        for (bid, conv_sim) in hits {
            if bid == aid || conv_sim < 0.72 || !non_sensory.contains(&bid) {
                continue;
            }
            let Some(raw_b) = cand_embs.get(&bid) else {
                continue;
            };
            let Some(sb) = l2_normalize_checked(raw_b) else {
                continue;
            };
            let surface_cos = cosine(&sa, &sb);
            // Non-obvious surface distance: hyper-associative mode (`eta_rem > 1.25`) widens
            // the floor down to `0.02` so orthogonal cross-domain analogies survive filtering.
            let min_surface = if hyper_associative { 0.02 } else { 0.10 };
            if !(min_surface..=0.55).contains(&surface_cos) {
                continue;
            }
            // Graph novelty: shortest path in GraphStore must be > 2 hops (len > 3 nodes) or disconnected.
            let novel = match cortex.association.find_path(&storage.graph, &aid, &bid) {
                None => true,
                Some(path) => path.len() > 3,
            };
            if !novel {
                continue;
            }
            let key = if aid.0 < bid.0 {
                (aid.0.clone(), bid.0.clone())
            } else {
                (bid.0.clone(), aid.0.clone())
            };
            if seen.insert(key) {
                scored.push((aid.clone(), bid, conv_sim));
            }
        }
    }

    let out_cap = if hyper_associative {
        8usize
    } else {
        REM_PAIR_CHECKS
    };
    scored.sort_by(|a, b| b.2.total_cmp(&a.2));
    Ok(scored
        .into_iter()
        .take(out_cap)
        .map(|(a, b, _)| (a, b))
        .collect())
}

async fn train_cerebellum_jepa(
    scope: &VisibilityScope,
    cortex: &Arc<CerebroCortex>,
) -> Result<Option<(usize, u64, f32)>> {
    use crate::{
        config::EMBEDDING_DIM,
        jepa::{
            train_cerebellum_epochs, CerebellumJepaState, CerebellumPredictor, JepaModelRecord,
            ARCH_VERSION_CEREBELLUM, MODEL_KEY_CEREBELLUM,
        },
    };

    const MIN_OUTCOME_SAMPLES: usize = 8;
    const MAX_OUTCOME_SAMPLES: usize = 2048;

    let samples = cortex
        .storage
        .read()
        .await
        .sqlite
        .harvest_procedure_outcome_samples(scope, EMBEDDING_DIM, MAX_OUTCOME_SAMPLES)
        .await?;
    if samples.len() < MIN_OUTCOME_SAMPLES {
        return Ok(None);
    }

    let prev = cortex.jepa_snapshot().cerebellum.clone();
    let (mut predictor, prev_steps, prev_loss) = match prev {
        Some(ref st) if st.predictor.embed_dim == EMBEDDING_DIM => {
            (st.predictor.clone(), st.step_count, st.ema_loss)
        }
        _ => (CerebellumPredictor::new_default(2026), 0, 0.0),
    };

    let n_samples = samples.len();
    let seed = 4096u64
        .wrapping_add(prev_steps)
        .wrapping_add(n_samples as u64);

    let (trained, opt_res) = tokio::task::spawn_blocking(move || {
        let res = train_cerebellum_epochs(&mut predictor, &samples, 30, 16, 1.0e-2, 1e-4, seed);
        (predictor, res)
    })
    .await?;

    let Some((steps_run, final_loss)) = opt_res else {
        return Ok(None);
    };

    let new_steps = prev_steps.saturating_add(steps_run);
    let new_ema = if prev_steps == 0 {
        final_loss
    } else {
        0.7 * prev_loss + 0.3 * final_loss
    };
    let updated_at = Utc::now().to_rfc3339();
    let rec = JepaModelRecord {
        model_key: MODEL_KEY_CEREBELLUM.to_string(),
        embed_model_id: cortex.jepa_config.embed_model_id.clone(),
        embed_dim: EMBEDDING_DIM,
        arch_version: ARCH_VERSION_CEREBELLUM,
        step_count: new_steps,
        ema_loss: new_ema,
        ema_surprise: 0.0,
        var_surprise: 0.0,
        weights_blob: trained.to_cjep_bytes(),
        updated_at: updated_at.clone(),
    };

    cortex
        .storage
        .read()
        .await
        .sqlite
        .save_jepa_model(&rec)
        .await?;
    cortex
        .publish_cerebellum_jepa(CerebellumJepaState {
            predictor: trained,
            embed_model_id: rec.embed_model_id,
            step_count: new_steps,
            ema_loss: new_ema,
            updated_at: Some(updated_at),
        })
        .await;

    Ok(Some((n_samples, steps_run, final_loss)))
}

async fn train_vision_bridge_jepa(
    scope: &VisibilityScope,
    cortex: &Arc<CerebroCortex>,
) -> Result<Option<(usize, u64, f32)>> {
    use crate::{
        config::EMBEDDING_DIM,
        jepa::{
            fit_stiefel_with_sinkhorn_refinement, JepaModelRecord, VisionBridgeJepaState,
            VisionBridgeModel, ARCH_VERSION_STIEFEL_BRIDGE, MODEL_KEY_VISION_BRIDGE,
        },
    };

    const MIN_VISION_PAIRS: usize = 8;
    const MAX_UNPAIRED_CLOUD: usize = 512;
    let max_vision_pairs = cortex
        .brain_tier
        .dream_jepa_max_pairs()
        .max(MIN_VISION_PAIRS);

    let Some((vision_dim, pairs)) = cortex
        .storage
        .read()
        .await
        .sqlite
        .harvest_vision_bridge_pairs_auto_dim(
            scope,
            EMBEDDING_DIM,
            MIN_VISION_PAIRS,
            max_vision_pairs,
        )
        .await?
    else {
        return Ok(None);
    };

    let (text_cloud, vision_cloud) = cortex
        .storage
        .read()
        .await
        .sqlite
        .harvest_unpaired_vision_clouds(scope, EMBEDDING_DIM, vision_dim, MAX_UNPAIRED_CLOUD)
        .await?;

    let prev = cortex.jepa_snapshot().vision_bridge.clone();
    let (prev_steps, prev_loss, prev_was_stiefel) = match prev {
        Some(ref st) => (
            st.step_count,
            st.ema_loss,
            matches!(st.model, VisionBridgeModel::Stiefel(_)),
        ),
        None => (0, 0.0, false),
    };

    let summary = tokio::task::spawn_blocking(move || {
        fit_stiefel_with_sinkhorn_refinement(
            &pairs,
            &text_cloud,
            &vision_cloud,
            EMBEDDING_DIM,
            vision_dim,
            true,
        )
    })
    .await??;

    let steps_run = (summary.sweeps_run.saturating_add(summary.sinkhorn_rounds)).max(1) as u64;
    let final_loss = (1.0 - summary.heldout_cosine).clamp(0.0, 2.0);
    let new_steps = prev_steps.saturating_add(steps_run);
    let new_ema = if prev_steps == 0 || !prev_was_stiefel {
        final_loss
    } else {
        0.7 * prev_loss + 0.3 * final_loss
    };
    let updated_at = Utc::now().to_rfc3339();
    let model = VisionBridgeModel::Stiefel(summary.bridge);
    let rec = JepaModelRecord {
        model_key: MODEL_KEY_VISION_BRIDGE.to_string(),
        embed_model_id: cortex.jepa_config.embed_model_id.clone(),
        embed_dim: EMBEDDING_DIM,
        arch_version: ARCH_VERSION_STIEFEL_BRIDGE,
        step_count: new_steps,
        ema_loss: new_ema,
        ema_surprise: 0.0,
        var_surprise: 0.0,
        weights_blob: model.to_cjep_bytes(),
        updated_at: updated_at.clone(),
    };

    cortex
        .storage
        .read()
        .await
        .sqlite
        .save_jepa_model(&rec)
        .await?;
    cortex
        .publish_vision_bridge_jepa(VisionBridgeJepaState {
            model,
            embed_model_id: rec.embed_model_id,
            step_count: new_steps,
            ema_loss: new_ema,
            updated_at: Some(updated_at),
        })
        .await;

    Ok(Some((summary.paired_count, steps_run, final_loss)))
}

async fn train_metadata_stiefel_bridge(
    scope: &VisibilityScope,
    cortex: &Arc<CerebroCortex>,
    model_key: &str,
    meta_key: &str,
) -> Result<Option<(usize, u64, f32)>> {
    use crate::{
        config::EMBEDDING_DIM,
        jepa::{
            fit_stiefel_with_sinkhorn_refinement, JepaModelRecord, StiefelBridgeJepaState,
            ARCH_VERSION_STIEFEL_BRIDGE, MODEL_KEY_AUDIO_BRIDGE, MODEL_KEY_SOMA_BRIDGE,
        },
    };

    const MIN_MODALITY_PAIRS: usize = 8;
    let max_pairs = cortex
        .brain_tier
        .dream_jepa_max_pairs()
        .max(MIN_MODALITY_PAIRS);

    let Some(harvested) = cortex
        .storage
        .read()
        .await
        .sqlite
        .harvest_metadata_modality_pairs_and_clouds(
            scope,
            EMBEDDING_DIM,
            meta_key,
            MIN_MODALITY_PAIRS,
            max_pairs,
        )
        .await?
    else {
        return Ok(None);
    };
    let mod_dim = harvested.modality_dim;
    let pairs = harvested.pairs;
    let text_cloud = harvested.text_cloud;
    let mod_cloud = harvested.modality_cloud;

    let snap = cortex.jepa_snapshot();
    let prev = if model_key == MODEL_KEY_AUDIO_BRIDGE {
        snap.audio_bridge.clone()
    } else {
        snap.soma_bridge.clone()
    };
    let (prev_steps, prev_loss) = match prev {
        Some(ref st) => (st.step_count, st.ema_loss),
        None => (0, 0.0),
    };

    let summary = tokio::task::spawn_blocking(move || {
        fit_stiefel_with_sinkhorn_refinement(
            &pairs,
            &text_cloud,
            &mod_cloud,
            EMBEDDING_DIM,
            mod_dim,
            true,
        )
    })
    .await??;

    let steps_run = (summary.sweeps_run.saturating_add(summary.sinkhorn_rounds)).max(1) as u64;
    let final_loss = (1.0 - summary.heldout_cosine).clamp(0.0, 2.0);
    let new_steps = prev_steps.saturating_add(steps_run);
    let new_ema = if prev_steps == 0 {
        final_loss
    } else {
        0.7 * prev_loss + 0.3 * final_loss
    };
    let updated_at = Utc::now().to_rfc3339();
    let rec = JepaModelRecord {
        model_key: model_key.to_string(),
        embed_model_id: cortex.jepa_config.embed_model_id.clone(),
        embed_dim: EMBEDDING_DIM,
        arch_version: ARCH_VERSION_STIEFEL_BRIDGE,
        step_count: new_steps,
        ema_loss: new_ema,
        ema_surprise: 0.0,
        var_surprise: 0.0,
        weights_blob: summary.bridge.to_cjep_bytes(),
        updated_at: updated_at.clone(),
    };

    cortex
        .storage
        .read()
        .await
        .sqlite
        .save_jepa_model(&rec)
        .await?;
    let state = StiefelBridgeJepaState {
        bridge: summary.bridge,
        embed_model_id: rec.embed_model_id,
        step_count: new_steps,
        ema_loss: new_ema,
        updated_at: Some(updated_at),
    };
    if model_key == MODEL_KEY_AUDIO_BRIDGE {
        cortex.publish_audio_bridge_jepa(state).await;
    } else if model_key == MODEL_KEY_SOMA_BRIDGE {
        cortex.publish_soma_bridge_jepa(state).await;
    }

    Ok(Some((summary.paired_count, steps_run, final_loss)))
}

// ---------------------------------------------------------------------------
// Spin-Glass Dream Frustration & Contradiction Sensing (`SP1`, `CHARTER.md` `D21`)
// ---------------------------------------------------------------------------

async fn audit_sws_spin_glass_frustration(
    scope: &VisibilityScope,
    cortex: &Arc<CerebroCortex>,
) -> Result<Option<(usize, f32, usize)>> {
    use crate::{
        activation::{
            estimate_empirical_cone_mean, relax_spin_glass_subgraph, signed_link_coupling,
            SpinEdge, SpinGlassParams, SpinNodeInput,
        },
        config::EMBEDDING_DIM,
        storage::vector::cosine,
        types::EmotionalValence,
    };
    use petgraph::visit::EdgeRef;

    let nodes = cortex
        .storage
        .read()
        .await
        .sqlite
        .list_memories_scoped(
            scope,
            &ListFilter {
                limit: 50,
                ..Default::default()
            },
        )
        .await?;
    if nodes.len() < 2 {
        return Ok(None);
    }

    let ids: Vec<MemoryId> = nodes.iter().map(|n| n.id.clone()).collect();
    let embs = cortex
        .storage
        .read()
        .await
        .sqlite
        .get_embeddings_by_ids(&ids, EMBEDDING_DIM)
        .await?;
    let active_nodes: Vec<MemoryNode> = nodes
        .into_iter()
        .filter(|n| embs.contains_key(&n.id))
        .collect();
    if active_nodes.len() < 2 {
        return Ok(None);
    }

    let mut idx_map: HashMap<MemoryId, usize> = HashMap::with_capacity(active_nodes.len());
    for (i, nd) in active_nodes.iter().enumerate() {
        idx_map.insert(nd.id.clone(), i);
    }

    let now = Utc::now();
    let mut pair_couplings: HashMap<(usize, usize), f32> = HashMap::new();
    {
        let storage = cortex.storage.read().await;
        for (u, nd) in active_nodes.iter().enumerate() {
            if let Some(&gidx) = storage.graph.index.get(&nd.id) {
                for edge in storage
                    .graph
                    .graph
                    .edges_directed(gidx, petgraph::Direction::Outgoing)
                {
                    if let Some(target_id) = storage.graph.graph.node_weight(edge.target()) {
                        if let Some(&v) = idx_map.get(target_id) {
                            if u != v {
                                let key = if u < v { (u, v) } else { (v, u) };
                                let j = signed_link_coupling(edge.weight(), now, 0.75);
                                let e = pair_couplings.entry(key).or_insert(0.0);
                                if j < 0.0 || (*e >= 0.0 && j.abs() > e.abs()) {
                                    *e = j;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Also synthesize implicit antiferromagnetic bonds for high-overlap (>= 0.80) opposite-valence pairs
    for u in 0..active_nodes.len() {
        for v in (u + 1)..active_nodes.len() {
            let val_u = active_nodes[u].emotional_valence;
            let val_v = active_nodes[v].emotional_valence;
            let opposite_valence = matches!(
                (val_u, val_v),
                (
                    Some(EmotionalValence::Positive),
                    Some(EmotionalValence::Negative)
                ) | (
                    Some(EmotionalValence::Negative),
                    Some(EmotionalValence::Positive)
                )
            );
            if !opposite_valence {
                continue;
            }
            let sim = cosine(&embs[&active_nodes[u].id], &embs[&active_nodes[v].id]);
            if sim >= 0.80 {
                pair_couplings.entry((u, v)).or_insert(-0.75 * sim);
            }
        }
    }

    if pair_couplings.is_empty() {
        return Ok(None);
    }

    let inputs: Vec<SpinNodeInput<'_>> = active_nodes
        .iter()
        .map(|n| SpinNodeInput {
            embedding: embs[&n.id].as_slice(),
            salience: n.salience,
        })
        .collect();
    let sample_slices: Vec<&[f32]> = inputs.iter().map(|i| i.embedding).collect();
    let cone = cortex
        .calibrated_hub_cone_mean_384()
        .or_else(|| estimate_empirical_cone_mean(&sample_slices, EMBEDDING_DIM));

    let mut edges: Vec<SpinEdge> = pair_couplings
        .into_iter()
        .map(|((u, v), coupling)| SpinEdge { u, v, coupling })
        .collect();
    edges.sort_by_key(|e| (e.u, e.v));

    let rep = match relax_spin_glass_subgraph(
        &inputs,
        &edges,
        None,
        cone.as_deref(),
        SpinGlassParams {
            ticks: 6,
            mu: cortex.spinor_config.mu,
            dt: cortex.spinor_config.dt,
            ..SpinGlassParams::default()
        },
    ) {
        Some(r) => r,
        None => return Ok(None),
    };

    let thresh = cortex.spinor_config.frustration_threshold;
    let mut frustrated_pairs = 0usize;
    let mut contested_nodes = std::collections::HashSet::new();
    for b in &rep.bonds {
        if b.frustration > thresh {
            frustrated_pairs += 1;
            contested_nodes.insert(b.u);
            contested_nodes.insert(b.v);
        }
    }

    // Shield unresolved high-frustration episodic conflicts from premature Phase 5 pruning (`D5` owner-safe).
    let mut shielded = 0usize;
    for idx in contested_nodes {
        let mut nd = active_nodes[idx].clone();
        if nd.memory_type == MemoryType::Episodic
            && scope.can_write(nd.agent_id.as_ref())
            && nd.salience < 0.85
        {
            nd.salience = (nd.salience + 0.04).min(0.90);
            if cortex
                .storage
                .read()
                .await
                .sqlite
                .update_memory(&nd)
                .await
                .is_ok()
            {
                shielded += 1;
            }
        }
    }

    tracing::info!(
        frustrated_pairs,
        mean_glial_tension = rep.mean_glial_tension,
        shielded,
        "dream SWS spin-glass tension audit complete"
    );
    Ok(Some((frustrated_pairs, rep.mean_glial_tension, shielded)))
}

async fn audit_skill_niche_spin_frustration(
    scope: &VisibilityScope,
    cortex: &Arc<CerebroCortex>,
) -> Result<Option<(usize, f32)>> {
    use crate::{
        activation::{
            estimate_empirical_cone_mean, relax_spin_glass_subgraph, SpinEdge, SpinGlassParams,
            SpinNodeInput,
        },
        config::EMBEDDING_DIM,
    };

    let procedures = cortex
        .storage
        .read()
        .await
        .sqlite
        .list_memories_scoped(
            scope,
            &ListFilter {
                memory_type: Some(MemoryType::Procedural),
                limit: 50,
                ..Default::default()
            },
        )
        .await?;
    if procedures.len() < 2 {
        return Ok(None);
    }

    let ids: Vec<MemoryId> = procedures.iter().map(|n| n.id.clone()).collect();
    let embs = cortex
        .storage
        .read()
        .await
        .sqlite
        .get_embeddings_by_ids(&ids, EMBEDDING_DIM)
        .await?;
    let active: Vec<MemoryNode> = procedures
        .into_iter()
        .filter(|n| embs.contains_key(&n.id))
        .collect();
    if active.len() < 2 {
        return Ok(None);
    }

    let tag_map = topical_tag_map(&active);
    let mut pair_couplings: HashMap<(usize, usize), f32> = HashMap::new();
    for members in tag_map.values() {
        for i in 0..members.len() {
            for j in (i + 1)..members.len() {
                let (u, v) = if members[i] < members[j] {
                    (members[i], members[j])
                } else {
                    (members[j], members[i])
                };
                let fit_u = competitive_fitness(&active[u]);
                let fit_v = competitive_fitness(&active[v]);
                let coupling = match (fit_u, fit_v) {
                    (Some(fu), Some(fv)) if (fu - fv).abs() >= 0.25 => -0.75,
                    _ => 0.45,
                };
                pair_couplings.insert((u, v), coupling);
            }
        }
    }
    if pair_couplings.is_empty() {
        return Ok(None);
    }

    let inputs: Vec<SpinNodeInput<'_>> = active
        .iter()
        .map(|n| SpinNodeInput {
            embedding: embs[&n.id].as_slice(),
            salience: n.salience,
        })
        .collect();
    let sample_slices: Vec<&[f32]> = inputs.iter().map(|i| i.embedding).collect();
    let cone = cortex
        .calibrated_hub_cone_mean_384()
        .or_else(|| estimate_empirical_cone_mean(&sample_slices, EMBEDDING_DIM));

    let mut edges: Vec<SpinEdge> = pair_couplings
        .into_iter()
        .map(|((u, v), coupling)| SpinEdge { u, v, coupling })
        .collect();
    edges.sort_by_key(|e| (e.u, e.v));

    let Some(rep) = relax_spin_glass_subgraph(
        &inputs,
        &edges,
        None,
        cone.as_deref(),
        SpinGlassParams {
            ticks: 6,
            mu: cortex.spinor_config.mu,
            dt: cortex.spinor_config.dt,
            ..SpinGlassParams::default()
        },
    ) else {
        return Ok(None);
    };

    let thresh = cortex.spinor_config.frustration_threshold;
    let frustrated_pairs = rep.bonds.iter().filter(|b| b.frustration > thresh).count();
    Ok(Some((frustrated_pairs, rep.mean_glial_tension)))
}

async fn prioritize_episodes_by_spin_frustration(
    episodes: &mut [serde_json::Value],
    _scope: &VisibilityScope,
    cortex: &Arc<CerebroCortex>,
) {
    use crate::{
        activation::{
            relax_spin_glass_subgraph, signed_link_coupling, SpinEdge, SpinGlassParams,
            SpinNodeInput,
        },
        config::EMBEDDING_DIM,
    };
    use petgraph::visit::EdgeRef;

    let cone = cortex.calibrated_hub_cone_mean_384();
    let now = Utc::now();
    let mut scores: Vec<(usize, f32)> = Vec::with_capacity(episodes.len());

    for (ep_idx, ep) in episodes.iter().enumerate() {
        let ep_id = ep["id"].as_str().unwrap_or("");
        let Ok(mem_ids) = cortex
            .storage
            .read()
            .await
            .sqlite
            .get_episode_memory_ids(ep_id)
            .await
        else {
            scores.push((ep_idx, 0.0));
            continue;
        };
        if mem_ids.len() < 2 {
            scores.push((ep_idx, 0.0));
            continue;
        }
        let Ok(embs) = cortex
            .storage
            .read()
            .await
            .sqlite
            .get_embeddings_by_ids(&mem_ids, EMBEDDING_DIM)
            .await
        else {
            scores.push((ep_idx, 0.0));
            continue;
        };
        let ordered: Vec<MemoryId> = mem_ids
            .into_iter()
            .filter(|id| embs.contains_key(id))
            .take(50)
            .collect();
        if ordered.len() < 2 {
            scores.push((ep_idx, 0.0));
            continue;
        }
        let idx_map: HashMap<MemoryId, usize> = ordered
            .iter()
            .enumerate()
            .map(|(i, id)| (id.clone(), i))
            .collect();
        let mut edges = Vec::new();
        {
            let storage = cortex.storage.read().await;
            for (u, mid) in ordered.iter().enumerate() {
                if let Some(&gidx) = storage.graph.index.get(mid) {
                    for edge in storage
                        .graph
                        .graph
                        .edges_directed(gidx, petgraph::Direction::Outgoing)
                    {
                        if let Some(tid) = storage.graph.graph.node_weight(edge.target()) {
                            if let Some(&v) = idx_map.get(tid) {
                                if u < v {
                                    edges.push(SpinEdge {
                                        u,
                                        v,
                                        coupling: signed_link_coupling(edge.weight(), now, 0.75),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
        let inputs: Vec<SpinNodeInput<'_>> = ordered
            .iter()
            .map(|id| SpinNodeInput {
                embedding: embs[id].as_slice(),
                salience: 0.6,
            })
            .collect();
        let max_f = relax_spin_glass_subgraph(
            &inputs,
            &edges,
            None,
            cone.as_deref(),
            SpinGlassParams {
                ticks: 5,
                ..SpinGlassParams::default()
            },
        )
        .map(|r| r.bonds.iter().map(|b| b.frustration).fold(0.0f32, f32::max))
        .unwrap_or(0.0);
        scores.push((ep_idx, max_f));
    }

    let mut paired: Vec<(f32, serde_json::Value)> = scores
        .into_iter()
        .map(|(i, s)| (s, episodes[i].clone()))
        .collect();
    paired.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (dst, (_, val)) in episodes.iter_mut().zip(paired) {
        *dst = val;
    }
}

#[cfg(test)]
mod tests {
    use super::RetentionCaps;
    use super::{
        competitive_fitness, compute_competition_verdicts, has_pending_merge, has_pending_variant,
        is_skill_champion, is_structural_tag, merge_candidates, outcome_stats, procedure_fitness,
        refine_candidates, retrieval_rank, topical_tag_map, truncate_chars, wilson_lower_bound,
        CompetitionAction, SKILL_MIN_FITNESS,
    };
    use crate::config::FSRS_INITIAL_DIFFICULTY;
    use crate::models::MemoryNode;
    use crate::types::MemoryType;
    use serde_json::json;

    #[test]
    fn retention_caps_env_parse() {
        // Unset → defaults.
        for v in [
            "CEREBRO_RETAIN_VERSIONS",
            "CEREBRO_RETAIN_DREAM_REPORTS",
            "CEREBRO_RETAIN_AUDIT_ROWS",
        ] {
            std::env::remove_var(v);
        }
        assert_eq!(RetentionCaps::from_env(), RetentionCaps::DEFAULT);

        // Explicit values win — including 0 (keep forever).
        std::env::set_var("CEREBRO_RETAIN_VERSIONS", "3");
        std::env::set_var("CEREBRO_RETAIN_DREAM_REPORTS", "0");
        std::env::set_var("CEREBRO_RETAIN_AUDIT_ROWS", "junk"); // garbage → default
        let caps = RetentionCaps::from_env();
        assert_eq!(caps.versions_per_memory, 3);
        assert_eq!(caps.dream_reports, 0);
        assert_eq!(caps.audit_rows, RetentionCaps::DEFAULT.audit_rows);
        for v in [
            "CEREBRO_RETAIN_VERSIONS",
            "CEREBRO_RETAIN_DREAM_REPORTS",
            "CEREBRO_RETAIN_AUDIT_ROWS",
        ] {
            std::env::remove_var(v);
        }
    }

    fn proc(salience: f32, difficulty: f32) -> MemoryNode {
        let mut n = MemoryNode::new("how I did X", MemoryType::Procedural);
        n.salience = salience;
        n.strength.difficulty = difficulty;
        n
    }

    #[test]
    fn unfailed_default_procedure_passes_skill_bar() {
        let n = proc(0.8, FSRS_INITIAL_DIFFICULTY);
        assert!((procedure_fitness(&n) - 0.8).abs() < 1e-6);
        assert!(procedure_fitness(&n) >= SKILL_MIN_FITNESS);
    }

    #[test]
    fn a_failure_drops_fitness_below_the_bar() {
        let n = proc(0.8, FSRS_INITIAL_DIFFICULTY + 0.5);
        assert!(procedure_fitness(&n) < SKILL_MIN_FITNESS);
    }

    #[test]
    fn chronic_failure_drives_fitness_toward_zero() {
        let n = proc(0.9, 10.0);
        assert!(procedure_fitness(&n) < 1e-6);
    }

    #[test]
    fn high_salience_success_scores_highest() {
        let strong = proc(0.95, FSRS_INITIAL_DIFFICULTY);
        let weak = proc(0.8, FSRS_INITIAL_DIFFICULTY);
        assert!(procedure_fitness(&strong) > procedure_fitness(&weak));
    }

    #[test]
    fn structural_tags_excluded_topical_kept() {
        for t in [
            "procedure",
            "skill",
            "schema",
            "dream_distilled",
            "support_count:3",
            "session_note",
            "priority:HIGH",
            "session_type:technical",
            "agent:FORGE",
            "source:report.pdf",
        ] {
            assert!(is_structural_tag(t), "{t} should be structural");
        }
        for t in ["slint", "async", "debugging", "rust", "next-session"] {
            assert!(!is_structural_tag(t), "{t} should be topical");
        }
    }

    #[test]
    fn topical_tag_map_skips_bookkeeping_tags() {
        let mut a = MemoryNode::new("wire view slimming", MemoryType::Episodic);
        a.tags = vec![
            "session_note".into(),
            "priority:HIGH".into(),
            "cerebro".into(),
        ];
        let mut b = MemoryNode::new("recall wire shape", MemoryType::Episodic);
        b.tags = vec![
            "session_note".into(),
            "cerebro".into(),
            "agent:FORGE".into(),
        ];
        let nodes = vec![a, b];

        let map = topical_tag_map(&nodes);
        assert_eq!(
            map.len(),
            1,
            "only the topical tag clusters: {:?}",
            map.keys()
        );
        assert_eq!(map["cerebro"], vec![0, 1]);
    }

    #[test]
    fn truncate_mid_emoji_does_not_panic() {
        let s = "a🦀🦀🦀🦀";
        for n in 0..=10 {
            let out = truncate_chars(s, n);
            assert!(s.starts_with(out));
        }
        assert_eq!(truncate_chars(s, 1), "a");
        assert_eq!(truncate_chars(s, 2), "a🦀");
        assert_eq!(truncate_chars(s, 100), s);
    }
    fn graded_proc(tags: &[&str], successes: u32, failures: u32) -> MemoryNode {
        let mut n = MemoryNode::new("how I did X", MemoryType::Procedural);
        n.tags = tags.iter().map(|t| t.to_string()).collect();
        n.metadata = json!({ "outcomes": { "successes": successes, "failures": failures } });
        n
    }

    /// An un-graded `dream_mutated` variant deriving from `parent_id` (no ledger),
    /// as the variation phase would store it.
    fn variant_of(parent_id: &str) -> MemoryNode {
        let mut n = MemoryNode::new("a refined approach", MemoryType::Procedural);
        n.tags = vec!["procedure".into(), "dream_mutated".into()];
        n.metadata = json!({ "derived_from": [parent_id] });
        n
    }

    /// Like `graded_proc` but with explicit `content` — needed for merge tests,
    /// where same-niche procedures must have DISTINCT content to be merge-worthy.
    fn graded_proc_c(content: &str, tags: &[&str], successes: u32, failures: u32) -> MemoryNode {
        let mut n = MemoryNode::new(content, MemoryType::Procedural);
        n.tags = tags.iter().map(|t| t.to_string()).collect();
        n.metadata = json!({ "outcomes": { "successes": successes, "failures": failures } });
        n
    }

    /// A `dream_merged` hybrid carrying `niche`, graded or not — for pending-merge
    /// guard tests.
    fn merged_node(niche: &str, graded: bool) -> MemoryNode {
        let mut n = MemoryNode::new("a hybrid approach", MemoryType::Procedural);
        n.tags = vec!["procedure".into(), "dream_merged".into(), niche.into()];
        if graded {
            n.metadata = json!({ "outcomes": { "successes": 1, "failures": 0 } });
        }
        n
    }

    // ---- exo-evolution: fitness ledger + niche competition ------------------

    #[test]
    fn wilson_zero_outcomes_is_zero() {
        assert_eq!(wilson_lower_bound(0, 0), 0.0);
    }

    #[test]
    fn wilson_penalises_small_samples() {
        // a perfect 1/1 must score below a proven 8/2 — confidence, not just rate
        assert!(wilson_lower_bound(1, 0) < wilson_lower_bound(8, 2));
    }

    #[test]
    fn wilson_rewards_more_evidence_at_equal_rate() {
        // identical 100% success rate, more trials → strictly higher lower bound
        assert!(wilson_lower_bound(10, 0) > wilson_lower_bound(2, 0));
    }

    #[test]
    fn wilson_failures_lower_the_score() {
        assert!(wilson_lower_bound(5, 5) < wilson_lower_bound(10, 0));
    }

    #[test]
    fn ungraded_procedure_has_no_ledger_and_no_fitness() {
        let n = MemoryNode::new("x", MemoryType::Procedural); // metadata = Null
        assert!(outcome_stats(&n).is_none());
        assert!(competitive_fitness(&n).is_none());
    }

    #[test]
    fn one_graded_use_is_below_the_novelty_bar() {
        // COMPETITION_MIN_GRADED_USES = 2: a single outcome is read but exempt
        let n = graded_proc(&["slint"], 1, 0);
        assert_eq!(outcome_stats(&n), Some((1, 0)));
        assert!(
            competitive_fitness(&n).is_none(),
            "1 use is below the novelty bar"
        );
    }

    #[test]
    fn two_graded_uses_clear_the_novelty_bar() {
        assert!(competitive_fitness(&graded_proc(&["slint"], 2, 0)).is_some());
    }

    #[test]
    fn champion_wins_and_clear_loser_is_demoted() {
        let procs = vec![
            graded_proc(&["deploy"], 10, 0), // strong track record
            graded_proc(&["deploy"], 1, 9),  // graded loser, far behind
        ];
        let v = compute_competition_verdicts(&procs);
        assert_eq!(v.niches_contested, 1);
        assert_eq!(v.actions[0], CompetitionAction::Champion);
        assert_eq!(v.actions[1], CompetitionAction::Demote);
    }

    #[test]
    fn ungraded_rival_is_protected_and_makes_no_contest() {
        // A fresh procedure (1 use, below the bar) shares a niche with a strong
        // champion. It is exempt, so the niche has only ONE eligible contender and
        // holds no contest — novelty is never demoted for losing.
        let procs = vec![
            graded_proc(&["deploy"], 10, 0),
            graded_proc(&["deploy"], 1, 0), // below novelty bar
        ];
        let v = compute_competition_verdicts(&procs);
        assert_eq!(
            v.niches_contested, 0,
            "only one eligible contender → no contest"
        );
        assert_eq!(v.actions[0], CompetitionAction::Leave);
        assert_eq!(v.actions[1], CompetitionAction::Leave);
    }

    #[test]
    fn near_tie_does_not_demote() {
        // both strong and within COMPETITION_MARGIN → a champion is marked but the
        // runner-up is left alone (a near-tie is not a loss).
        let procs = vec![
            graded_proc(&["async"], 10, 0),
            graded_proc(&["async"], 9, 1),
        ];
        let v = compute_competition_verdicts(&procs);
        assert_eq!(v.niches_contested, 1);
        assert!(v.actions.contains(&CompetitionAction::Champion));
        assert!(
            !v.actions.contains(&CompetitionAction::Demote),
            "within-margin runner-up is safe"
        );
    }

    #[test]
    fn champion_of_one_niche_survives_losing_another() {
        // proc 0 champions niche "a" but is dominated in niche "b"; being best at
        // something must outrank losing elsewhere → Champion, never Demote.
        let procs = vec![
            graded_proc(&["a", "b"], 7, 3), // champions "a", weak in "b"
            graded_proc(&["a"], 1, 9),      // clear loser in "a"
            graded_proc(&["b"], 20, 0),     // champions "b"
        ];
        let v = compute_competition_verdicts(&procs);
        assert_eq!(v.niches_contested, 2);
        assert_eq!(v.actions[0], CompetitionAction::Champion);
        assert_eq!(v.actions[1], CompetitionAction::Demote);
        assert_eq!(v.actions[2], CompetitionAction::Champion);
    }

    #[test]
    fn single_procedure_niche_holds_no_contest() {
        let v = compute_competition_verdicts(&[graded_proc(&["solo"], 5, 0)]);
        assert_eq!(v.niches_contested, 0);
        assert_eq!(v.actions[0], CompetitionAction::Leave);
    }

    #[test]
    fn structural_tags_alone_form_no_niche() {
        // Sharing only the structural "procedure" marker (no topical tag) is not a
        // niche — competition must form on subject matter, not bookkeeping.
        let procs = vec![
            graded_proc(&["procedure"], 10, 0),
            graded_proc(&["procedure"], 1, 9),
        ];
        let v = compute_competition_verdicts(&procs);
        assert_eq!(v.niches_contested, 0);
        assert!(v.actions.iter().all(|a| *a == CompetitionAction::Leave));
    }

    // ---- exo-evolution E1 follow-up: champion-aware retrieval ranking -------

    #[test]
    fn is_skill_champion_reads_the_tag() {
        assert!(is_skill_champion(&graded_proc(
            &["deploy", "skill_champion"],
            2,
            0
        )));
        assert!(!is_skill_champion(&graded_proc(&["deploy"], 2, 0)));
    }

    #[test]
    fn retrieval_rank_floats_champion_above_a_fitter_rival() {
        // The core contract: the niche champion ALWAYS leads, even when a
        // non-champion rival has a strictly higher raw Wilson fitness. The +1.0
        // band guarantees it — "prefer the procedure competition crowned".
        let champion = graded_proc(&["deploy", "skill_champion"], 2, 2); // Wilson ≈ 0.15
        let fitter = graded_proc(&["deploy"], 20, 0); // Wilson ≈ 0.84
        assert!(
            competitive_fitness(&fitter) > competitive_fitness(&champion),
            "rival is genuinely fitter on raw Wilson"
        );
        assert!(
            retrieval_rank(&champion) > retrieval_rank(&fitter),
            "but the champion still surfaces first"
        );
    }

    #[test]
    fn retrieval_rank_orders_graded_non_champions_by_wilson() {
        let strong = graded_proc(&["deploy"], 10, 0);
        let weak = graded_proc(&["deploy"], 3, 3);
        assert!(retrieval_rank(&strong) > retrieval_rank(&weak));
    }

    #[test]
    fn retrieval_rank_falls_back_to_salience_for_ungraded() {
        // An ungraded procedure has no Wilson fitness, so it ranks by its raw
        // salience (recall strength) — not forced to zero, so novelty stays
        // visible and a higher-salience fresh procedure leads a lower-salience one.
        let hi = proc(0.9, FSRS_INITIAL_DIFFICULTY);
        let lo = proc(0.4, FSRS_INITIAL_DIFFICULTY);
        assert!(
            competitive_fitness(&hi).is_none(),
            "ungraded → no Wilson fitness"
        );
        assert!(
            (retrieval_rank(&hi) - 0.9).abs() < 1e-6,
            "uses salience, not 0"
        );
        assert!(retrieval_rank(&hi) > retrieval_rank(&lo));
    }

    // ---- exo-evolution E2: variation / mutation ----------------------------

    #[test]
    fn refine_targets_failing_low_fitness_procedures() {
        let procs = vec![
            graded_proc(&["deploy"], 1, 5), // [0] fails often, low fitness → candidate
            graded_proc(&["deploy"], 10, 0), // [1] never failed → not a candidate
        ];
        let c = refine_candidates(&procs);
        assert_eq!(
            c,
            vec![0],
            "only the failing, low-fitness procedure is refined"
        );
    }

    #[test]
    fn refine_skips_ungraded_and_unfailed() {
        let procs = vec![
            MemoryNode::new("never graded", MemoryType::Procedural), // ungraded → skip
            graded_proc(&["a"], 8, 0),                               // graded, no failures → skip
        ];
        assert!(refine_candidates(&procs).is_empty());
    }

    #[test]
    fn refine_orders_worst_fitness_first() {
        let procs = vec![
            graded_proc(&["a"], 4, 4), // higher fitness of the two losers
            graded_proc(&["b"], 0, 6), // rock bottom → must come first
        ];
        assert_eq!(
            refine_candidates(&procs),
            vec![1, 0],
            "most-struggling refined first"
        );
    }

    #[test]
    fn refine_skips_parent_with_untested_variant() {
        // A struggling parent that already spawned an un-graded variant is skipped
        // until that variant has been tried — no untested-variant pile-up.
        let parent = graded_proc(&["deploy"], 1, 5);
        let child = variant_of(&parent.id.0);
        let procs = vec![parent, child];
        assert!(
            refine_candidates(&procs).is_empty(),
            "parent with a pending untested variant is not re-refined"
        );
    }

    #[test]
    fn refine_resumes_once_variant_is_graded() {
        // Once the variant has an outcome, the parent is eligible again.
        let parent = graded_proc(&["deploy"], 1, 5);
        let mut child = variant_of(&parent.id.0);
        child.metadata = json!({
            "derived_from": [parent.id.0.clone()],
            "outcomes": { "successes": 1, "failures": 0 }
        });
        let parent_idx_present = refine_candidates(&[parent, child]);
        assert!(
            parent_idx_present.contains(&0),
            "a graded variant no longer blocks re-refining the parent"
        );
    }

    #[test]
    fn has_pending_variant_only_counts_ungraded_children() {
        let parent = graded_proc(&["deploy"], 1, 5);
        let pid = parent.id.0.clone();
        // ungraded child blocks
        assert!(has_pending_variant(
            &[parent.clone(), variant_of(&pid)],
            &pid
        ));
        // a graded child does NOT block
        let mut graded_child = variant_of(&pid);
        graded_child.metadata = json!({
            "derived_from": [pid.clone()],
            "outcomes": { "successes": 2, "failures": 1 }
        });
        assert!(!has_pending_variant(&[parent, graded_child], &pid));
    }

    // ---- exo-evolution E2b: merge / recombination --------------------------

    #[test]
    fn merge_pairs_two_strong_distinct_procedures_in_a_niche() {
        let procs = vec![
            graded_proc_c("approach one: stop, swap, verify", &["deploy"], 8, 0),
            graded_proc_c("approach two: drain, swap, smoke-test", &["deploy"], 5, 0),
        ];
        assert_eq!(merge_candidates(&procs), vec![(0, 1)]);
    }

    #[test]
    fn merge_skips_a_weak_partner() {
        // champion is strong, but the only same-niche partner is below the floor →
        // nothing proven to recombine with.
        let procs = vec![
            graded_proc_c("strong approach", &["deploy"], 8, 0),
            graded_proc_c("weak approach", &["deploy"], 1, 3),
        ];
        assert!(merge_candidates(&procs).is_empty());
    }

    #[test]
    fn merge_skips_near_duplicate_partners() {
        // both strong, but effectively the same procedure (shared 40-char prefix) →
        // no new strength to combine.
        let dup = "identical opening that runs past forty characters for sure, then diverges";
        let procs = vec![
            graded_proc_c(dup, &["deploy"], 8, 0),
            graded_proc_c(dup, &["deploy"], 6, 0),
        ];
        assert!(merge_candidates(&procs).is_empty());
    }

    #[test]
    fn merge_skips_niche_with_a_pending_merged_child() {
        let procs = vec![
            graded_proc_c("approach one here", &["deploy"], 8, 0),
            graded_proc_c("approach two here", &["deploy"], 5, 0),
            merged_node("deploy", false), // ungraded hybrid already awaiting trial
        ];
        assert!(
            merge_candidates(&procs).is_empty(),
            "don't re-merge a niche with a pending hybrid"
        );
    }

    #[test]
    fn merge_dedups_a_pair_shared_across_two_niches() {
        // both procedures carry two topical tags → the same pair would surface in
        // niche "a" and niche "b"; it must be emitted only once.
        let procs = vec![
            graded_proc_c("approach one", &["a", "b"], 8, 0),
            graded_proc_c("approach two", &["a", "b"], 5, 0),
        ];
        assert_eq!(merge_candidates(&procs), vec![(0, 1)]);
    }

    #[test]
    fn has_pending_merge_only_counts_ungraded_children_in_the_niche() {
        // ungraded hybrid in the niche blocks
        assert!(has_pending_merge(&[merged_node("deploy", false)], "deploy"));
        // a graded hybrid does not block
        assert!(!has_pending_merge(&[merged_node("deploy", true)], "deploy"));
        // an ungraded hybrid in a DIFFERENT niche does not block "deploy"
        assert!(!has_pending_merge(&[merged_node("other", false)], "deploy"));
    }
}

#[cfg(test)]
mod report_compat_tests {
    use super::PhaseResult;

    #[test]
    fn phase_result_deserializes_without_rediscovered_field() {
        let old = r#"{"phase":"pattern_extraction","episodes_consolidated":0,
            "memories_processed":10,"links_created":0,"links_strengthened":0,
            "memories_pruned":0,"schemas_extracted":0,"procedures_extracted":3,
            "llm_calls":2,"duration_secs":1.0,"notes":"","success":true}"#;
        let r: PhaseResult = serde_json::from_str(old).unwrap();
        assert_eq!(r.procedures_rediscovered, 0);
        assert_eq!(r.procedures_extracted, 3);
    }

    #[test]
    fn parse_json_handles_think_blocks_and_prose_braces() {
        let obj_resp =
            "<think>Maybe {not json} or [1,2]</think>Here is {note}: ```json\n{\"content\":\"ok\",\"tags\":[\"a\"]}\n```";
        let parsed = super::parse_json_object(obj_resp).expect("must extract trailing object");
        assert_eq!(parsed["content"], "ok");

        let arr_resp =
            "Note [draft]:\n[{\"content\":\"use vec0 cosine\",\"source_indices\":[0],\"tags\":[\"vec\"]}]";
        let arr = super::parse_json_array(arr_resp).expect("must extract valid array");
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["content"], "use vec0 cosine");
    }
}
