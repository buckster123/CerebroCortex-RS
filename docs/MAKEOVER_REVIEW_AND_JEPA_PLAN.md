# CerebroCortex-RS — Makeover, Multi-Agent Review, Housekeeping & JEPA Pre-Flight Plan

> **Date:** 2026-12-21  
> **Baseline:** `origin/main` @ `f954ef1` (~23.1k LOC across 5 workspace crates + `ui-web/`)  
> **Project Agent:** `FORGE` (`agent_id = "FORGE"`)  
> **Scope of This Document:** Pre-flight alignment of `docs/ideas/JEPA/*` against live `main`, multi-tier backup & disaster-recovery architecture, 7-lane multi-agent codebase review blueprint, Claude-to-Gemini garden migration & root cleanup, and trunk-based PR slice sequence.

---

## 1. Mission & Current Field Reality

`CerebroCortex-RS` is the cognitive memory spine for the `~/Projects/*-RS` colony (`ApexOS-RS`, `Hadron-RS`, `Prefrontal-RS`, `NeuralSymphony-RS`, `Puerperium-RS`, and Antigravity `agy` CLI sessions). Before sibling integrations deepen and the 4-slice **Micro-JEPA** predictive layer lands, we want a clean, audited, Gemini-native codebase with zero hidden traps.

### Key Field Discoveries During Pre-Flight (2026-12-21)

1. **Uncommitted Critical AGY Handshake Fix in Working Tree (`crates/cerebro-mcp/src/{main.rs,dispatch.rs}`):**
   - Local working tree holds an unstaged fix moving `"initialize"` and `"ping"` into the main JSON-RPC dispatch loop behind an `initialized: bool` guard (per `rust-garden-sharp-edges.md`, allowing `agy` CLI's `server/discover` probe to fall back cleanly to `initialize`).
   - `~/.gemini/config/mcp_config.json` points directly at `target/release/cerebro-mcp` (built Dec 18 with this dirty patch). **Warning:** Rebuilding from clean `HEAD` without landing this patch first would break `agy`'s `cerebro-cortex` MCP connection.
2. **Three Distinct Live SQLite Brains on This Workstation:**
   - **Brain A (Active AGY / Dev Colony Brain):** `/home/andre/Projects/CerebroCortex/data/cerebro.db` (~20 MB + 4.2 MB WAL, active today; holds `FORGE`, `HADRON`, `CASTOR`, etc.).
   - **Brain B (Systemd `cerebro-api.service` / `agentd` Brain on `:8765`):** `/var/lib/agentd/cerebro/cerebro.db` (~30 MB + 5.2 MB WAL, owned by `agentd:agentd`, currently `0644` world-readable).
   - **Brain C (Default Home Dir Snapshot):** `/home/andre/.cerebro-cortex/cerebro.db` (~7.1 MB + 4.2 MB WAL, Aug 2026 snapshot).
3. **Four Divergent Release Binaries on Disk:**
   - `/usr/local/bin/cerebro-api`, `/usr/local/bin/cerebro-mcp`, `/home/andre/.local/bin/cerebro-mcp`, and `target/release/cerebro-mcp` all currently have different SHA-256 hashes.
4. **Two Tracked Credential Leaks in Public Repo (`P0` Hygiene):**
   - `CLAUDE.md` (line 52) contains a plaintext LAN Pi SSH password (previously noted in `Launchpad-RS/docs/house-doctrine.md`).
   - `.claude/settings.local.json` is **tracked in git** (not in `.gitignore`) and contains an `sshpass` command line in its permissions allowlist.
5. **Prior Review Context + Fresh Sibling Audit Notes:**
   - `SELF-REVIEW-2026-08-07.md` (`R-01..R-44`) landed Wave `W-A` + `W-G`, leaving `W-B..W-F` open, and **predates** the entire Lucida arc (`ui-web/`, `ui-slint/`, new `cerebro-api` routes).
   - `HADRON` (`2026-12-19`, memory `6f00b9cc-c1c9-4813-8085-5041b50b369d`) logged 4 concrete `CerebroCortex-RS` issues discovered under heavy multi-agent load: (1) `cognitive_bootstrap(agent_id=X)` cross-agent intention bleed (~45% token budget wasted on unrelated repo TODOs), (2) generic BGE vocabulary bleed in `cognitive_bootstrap` procedures/memories, (3) undocumented `Visibility::Thread` exclusion from `VisibilityScope::sql_filter()`, and (4) ~40 stale May–Aug `next-session` prospective rows (including mis-typed architectural vision docs).

---

## 2. Multi-Tier Backup & Disaster-Recovery Layer ("Belt, Suspenders & Parachute")

Because `CerebroCortex-RS` *is* the live exo-brain while we refactor it, every destructive cleanup, DB sweep, binary swap, or schema migration is gated behind a 4-layer local backup architecture (`chmod 0700` under `~/.backups/cerebro-cortex-rs/<UTC-timestamp>-<tag>/`).

> **Pre-Flight Baseline Already Captured:** `~/.backups/cerebro-cortex-rs/20261221-preflight/` was snapshotted read-only during pre-flight with `PRAGMA integrity_check = ok` and `SHA256SUMS` across all 3 brains, all 4 binaries, a full `git bundle --all`, the unstaged MCP handshake patch, and a copy of this plan.

| Layer | What It Protects Against | Mechanism |
| :--- | :--- | :--- |
| **B1 — WAL-Safe Atomic SQLite Snapshots** | Schema migration bugs, accidental purge/sweep mistakes, WAL corruption if `cerebro-mcp` / `cerebro-api` crashes mid-write | Uses SQLite's online `.backup()` API over a read-only URI (`?mode=ro`) — **never raw `cp`** on a live WAL DB — across all 3 brains (`CerebroCortex/data`, `/var/lib/agentd/cerebro`, `~/.cerebro-cortex`), followed by `PRAGMA integrity_check` + table row-count census + `SHA256SUMS`. |
| **B2 — Schema-Agnostic Logical JSON Export** | Subtle Rust/SQLite schema incompatibilities across versions | Dumps full JSON/JSONL records (`memories`, `links`, `episodes`, `agents`) via `cerebro-cli` / SQLite JSON exporter before any `sqlite.rs` migration or live brain backlog sweep (`S2d`). |
| **B3 — Binary, Git Bundle & Patch Capsule** | Broken `cerebro-mcp` binary cutting off `agy` mid-session, branch-prune mistakes, force/reset accidents | Archives running ELF binaries (`/usr/local/bin/cerebro-{mcp,api}`, `~/.local/bin/cerebro-mcp`, `target/release/cerebro-mcp`), `git bundle create --all`, dirty patches, and an executable `RESTORE.sh` that atomically restores binaries/DBs in one command. |
| **B4 — AGY & Cerebro Dual-Independent Plan Ledger** | `agy` session/artifact loss OR `cerebro` downtime mid-refactor | All plans (`docs/MAKEOVER_REVIEW_AND_JEPA_PLAN.md`), pre-flight maps (`docs/jepa/GROUNDING_MAP.md`), and review ledgers (`docs/reviews/2026-12-21-FULL-REVIEW.md`) are persisted on disk in the repo **and** mirrored to `~/.backups/cerebro-cortex-rs/`, while milestone checkpoints also write to `cerebro-cortex` (`session_save`, `agent_id="FORGE"`). |

**Deliverable in Housekeeping Slice (`S1`):** Commit a hardened, reusable `scripts/backup-cerebro.sh` (`--tag <label> --verify`) with zero external dependencies beyond `python3` stdlib `sqlite3` + `git` + `sha256sum`.

---

## 3. JEPA Pre-Flight Audit (`docs/ideas/JEPA/*` vs. Live `main` @ `f954ef1`)

Auditing the 5 JEPA RFCs (`jepa_master_architecture_slice.md`, `predictor_math_anti_collapse_rust_core.md`, `associative_recall_offline_dream_integration.md`, `predictive_coding_salience_cerebellum_skill_simulation.md`, `agy_agent_grounding_playbook_implementation_tasks.md`) against live source surfaced **10 concrete mismatches and integration traps**. Catching these now lets our review/refactor waves prepare exact clean seams before a single line of JEPA math is written.

### PF-01 (High — Architectural Seam): `engines/cerebellum.rs` & `engines/prefrontal.rs` Do Not Own Procedures or Intentions
- **JEPA RFC Assumption (`RFC-JEPA-03` §2–3, `RFC-JEPA-04` §1.3):** Assumes `crates/cerebro/src/engines/cerebellum.rs` (`ProceduralEngine`) implements `find_relevant_procedures` and `record_procedure_outcome`, and `crates/cerebro/src/engines/prefrontal.rs` (`ExecutiveEngine`) implements Prospective intentions (`store_intention`, `list_intentions`, `resolve_intention`).
- **Live `main` Reality:** `engines/cerebellum.rs` (25 LOC) and `engines/hippocampus.rs` (25 LOC) are empty unit structs. `engines/prefrontal.rs` (118 LOC) only implements `rank_results()` (wrapping `activation::recall_score()`). All procedure lookup/ranking, outcome ledger grading, intention management, and `cognitive_bootstrap` (`assemble_bootstrap`) live directly inside **`crates/cerebro-mcp/src/dispatch.rs:977-1580`** (which also caused `R-07` CLI/API parity drift!).
- **Alignment Action:** During Makeover Slice `S2b`, lift procedure matching/outcome grading (`ProceduralEngine`), prospective intention queries (`ExecutiveEngine`), and `cognitive_bootstrap` out of `cerebro-mcp/src/dispatch.rs` into `crates/cerebro`. This simultaneously fixes `R-07`, fixes `HADRON`'s bootstrap bleed across all front-ends, and gives JEPA Slices `J3b` & `J4` the exact library seams they expect.

### PF-02 (High — Training Compounding Hazard): `DreamEngine` Phase Order & `R-03` Unconsolidated-Episode Replay
- **JEPA RFC Assumption (`RFC-JEPA-00/02/03/04`):** Assumes 8 phases ordered `1..6, 7=Variation, 8=Skill Competition`, and trains `associative_v1` at the end of Phase 1 (`sws_replay`) weighted by `link.effective_weight()`.
- **Live `main` Reality:**
  1. `DreamEngine::run_cycle` (`crates/cerebro/src/engines/dream.rs:263-284`) actually runs `[sws_replay, pattern_extraction, schema_formation, variation, emotional_reprocessing, skill_competition, pruning, rem_recombination]` (Skill Competition runs *before* Pruning so newly-demoted procedures prune in the same cycle; REM runs last). Meanwhile `types::DreamPhase` (`types.rs:116`) only lists 6 variants.
  2. **Critical Interaction with `R-03`:** `sws_replay` (`dream.rs:325`) currently has no `consolidated` episode flag and replays the most recent 100 episodes *every dream cycle*, ratcheting consecutive-step temporal link weights `+0.08` toward `1.0` nightly. Training JEPA on un-gated `sws_replay` would repeatedly overfit on the same 100 episodes with artificially saturated weights.
- **Alignment Action:** Resolve `R-03` (add idempotent `episodes.consolidated` column/watermark in `sqlite.rs`) in Slice `S2a` *before* JEPA Slice `J2`, and sample JEPA Phase 1 replay pairs with controlled mix of newly-unconsolidated episodes + stratified historical graph links.

### PF-03 (High — Decay & Pruning Trap): Never-Traversed Link Decay in `spreading.rs` vs. Offline REM Bridges
- **JEPA RFC Assumption (`RFC-JEPA-02` §3):** Assumes offline Phase 6 REM can mint tentative links (`weight = 0.28`, `last_traversed = None`) via `AnalogicalBridge` rollouts, relying on 30-day `LINK_DECAY_HALFLIFE_DAYS` decay and Phase 5 pruning to clean up unused bridges.
- **Live `main` Reality:**
  1. `crates/cerebro/src/activation/spreading.rs:20` (`decayed_link_weight`) returns `link.weight` **unchanged forever** when `link.last_traversed == None` (deliberate Python `spreading.py` parity — unlike `AssociativeLink::effective_weight()` in `models/link.rs`). Thus an un-traversed tentative REM link with `last_traversed = None` **never decays** during spreading activation!
  2. `DreamEngine::pruning` (`dream.rs:1192`) **never prunes links** — it only soft-deletes isolated stale `Sensory` memories (`!has_any_live_link`) and `prune_candidate` procedures. Worse, current `rem_recombination` (`dream.rs:1256`) samples from `list_all_memory_ids()`, so linking a stale `Sensory` memory actually rescues it from ever pruning!
  3. `types::LinkType` (`types.rs:42`) has 9 DB enum variants (`Temporal`, `Causal`, `Semantic`, `Affective`, `Contextual`, `Contradicts`, `Supports`, `DerivedFrom`, `PartOf`) — `AnalogicalBridge` is a JEPA condition token, not a `LinkType`.
- **Alignment Action:**
  - Restrict both LLM and Offline JEPA Phase 6 REM sampling strictly to non-deleted `LongTerm` / `Cortex` (or high-salience `Working`) memories, excluding `Sensory`.
  - Mint offline REM tentative bridges as `LinkType::Semantic` (or `Contextual`) with `last_traversed: Some(now)` (so the 30-day FSRS-style half-life decay ticks immediately if never re-traversed!) and optional Phase 5 sweep for ancient un-reinforced tentative links (`traversal_count == 0` past decay floor).

### PF-04 (Medium — Binary Codec Pin): `TransitionCondition` Count (`C = 6` Named vs. `C = 8` Sized)
- **JEPA RFC Drift (`RFC-JEPA-01` §1.2 vs. §2.2):** §1.2 lists 6 conditions (`TemporalNext`, `CausalLink`, `CoActivated`, `ProceduralEffect`, `SchemaAbstraction`, `AnalogicalBridge`), whereas §2.2 computes `$E_c$: $8 \times 32 = 256$` (`1,331,587` params).
- **Alignment Action:** Pin `#[repr(u8)] pub enum TransitionCondition` with **8 explicit slots** (`0..=5` active + `Reserved6 = 6`, `Reserved7 = 7`) so `CJEP` binary headers (`cond_count = 8`, `cond_dim = 32`, `param_count = 1_331_587`) are deterministic and extensible without schema bumps.

### PF-05 (Medium — Storage/Vector Plumbing): `MemoryNode` Lacks `embedding` & `vec_search_blob` Is Private
- **JEPA RFC Assumption (`RFC-JEPA-02` §1):** Channel B queries `VectorStore` directly with 3 predicted vectors `$\hat{s}_y^{(1..3)}$`, and `recall` computes `effective_vector_sim(m) = max(cos(s_q, s_m), gamma_mat * max_k cos(\hat{s}_y^{(k)}, s_m))` for every candidate `m`.
- **Live `main` Reality:** `VectorStore::vec_search_blob` (`storage/vector.rs:265`) is private, while `search_seeded` falls back to `fts5_search(query, ...)` when empty (undesirable for 3 latent vector heads). Also, `SELECT_COLS` (`storage/sqlite.rs:213`) omits `memories.embedding` and `MemoryNode` carries no `Vec<f32>`.
- **Alignment Action:** Expose `pub async fn search_by_vector(&self, query_vec: &[f32], k: usize, scope_sql: &str, scope_params: &[String]) -> Result<Vec<(MemoryId, f32)>>` (vec0-only, `Ok(vec![])` when `vec_available == false`), and add a single batched `SqliteStore::get_embeddings_by_ids(&[MemoryId]) -> Result<HashMap<MemoryId, Vec<f32>>>` query (~50 × 1.5 KB = 75 KB per recall, `< 0.2 ms`) to compute exact `effective_vector_sim` across Channel A, Channel B, and 2-hop spreading neighbors.

### PF-06 (Medium — `remember` Pipeline Order): Post-Embed Surprise vs. Pre-Embed Thalamus/Amygdala
- **JEPA RFC Assumption (`RFC-JEPA-03` §1):** Modulates `GatingEngine` salience and `AffectEngine` arousal using embedding prediction error `$z_{\text{surprise}}$` so surprising memories earn stronger initial `StrengthState` / `fsrs_stability` and `MemoryLayer`.
- **Live `main` Reality (`cortex.rs:145-204`):** `thalamus.evaluate_input` (setting `salience`, `layer`, `strength.stability`) and `amygdala.apply_emotion` run **before** `embed_lockfree(&node.content)`. (Note: even today, `amygdala.apply_emotion` bumps `node.salience` *after* `thalamus` already computed `layer` and `initial_stability`, so emotional boosts don't currently upgrade `layer` or `stability`!) Furthermore, callers like `store_intention(salience=0.95)` and `store_procedure(salience=0.8)` pass explicit `salience: Some(...)`.
- **Alignment Action:** Compute `$z_{\text{surprise}}$` immediately after `embed_lockfree` returns `Some(vec)` (before taking `storage.write().await`). Only modulate `node.salience` when caller passed `salience: None` (always allow bounded `emotional_intensity` arousal boost), and re-derive `node.layer = self.thalamus.assign_layer(...)` + `node.strength.stability = self.thalamus.initial_stability(...)` whenever `node.salience` changes pre-insert.

### PF-07 (Medium — Concurrency & Hot-Reload): Lock-Free Forward Passes Under `Arc<CerebroCortex>`
- **Live `main` Reality:** `CerebroCortex` (`cortex.rs:60`) is shared as `Arc<CerebroCortex>` across `axum` 0.8 async handlers and MCP calls; only `storage` currently sits behind `Arc<RwLock<StorageCoordinator>>`.
- **Alignment Action:** Wrap loaded JEPA models in `std::sync::RwLock<Arc<JepaRegistry>>` (never held across `.await`; cloning the `Arc` takes nanoseconds so `< 0.15 ms` MLP inference runs outside `storage: tokio::sync::RwLock`), keep the per-agent $W=4$ trajectory ring buffer in a small dedicated `std::sync::Mutex<HashMap<Option<AgentId>, VecDeque<...>>>`, and piggypack the 1-integer `SELECT step_count FROM jepa_models` staleness check onto `StorageCoordinator::refresh_graph()`.

### PF-08 (Low — Workspace & Build Hygiene): 5 Crates, Test Path, and Ignored `Cargo.lock`
- Workspace has **5 members** (`crates/cerebro`, `cerebro-mcp`, `cerebro-api`, `cerebro-cli`, plus **`ui-slint`**), not 4.
- Gate integration tests live at **`crates/cerebro/tests/integration_test.rs`** (not root `tests/integration_test.rs`).
- `.gitignore` currently ignores `Cargo.lock` even though this workspace ships 4 production binaries (`cerebro-mcp`, `cerebro-api`, `cerebro`, `cerebro-ui`) across x86_64 and Pi 5 ARM64 — un-ignoring `Cargo.lock` will pin deterministic dependency resolution (including `rusqlite`, `sqlite-vec`, `fastembed`, `axum 0.8`, `slint`).

### PF-09 (Low — Vision Bridge Table Join): `vision_embeddings` Is Separate From `memories.embedding`
- `RFC-JEPA-03` §4 (`vision_bridge_v1`, $384 \rightarrow 512$) must join `memories.embedding` (384-dim BGE) against `vision_embeddings.embedding` (512-dim CLIP, `storage/vector.rs:124`) where `memories.deleted_at IS NULL`, honoring `VisibilityScope`.

### PF-10 (Low — Lucida Deserializers & Multi-Provider Dream LLM):
- Verify `ui-slint/src/main.rs` typed JSON response structs accept additive `cortex_stats` / `dream_reports` / `/events` JEPA fields cleanly (`#[serde(default)]`).
- `DreamEngine` (`dream.rs:1388`) currently hardcodes Anthropic `claude-haiku-4-5-20251001`; alongside JEPA's zero-LLM Phase 6 offline REM, review adding OpenAI-compatible / `ApexRouter` (`127.0.0.1:8888`) / Gemini support so full 8-phase dreams work without requiring an Anthropic key.

---

## 4. Multi-Agent / Teamwork Full Codebase Review Plan

To avoid starting from scratch or drowning in unverified noise, the review uses a **2-Stage Adversarial Swarm** (runnable via AGY `/teamwork`, `run_workflow`, or parallel `research` subagents):

- **Context Seeded to All Agents:** `ARCHITECTURE.md`, `CLAUDE.md`, `SELF-REVIEW-2026-08-07.md` (`R-01..R-44` baseline — verify open vs. fixed, do not blindly duplicate), `HADRON`'s `2026-12-19` field audit notes, `rust-garden-sharp-edges.md`, and `PF-01..PF-10` above.
- **Stage 1 — 7 Parallel Domain Review Lanes (Read-Only):**

| Lane | Agent Role | Target Files (~LOC) | Focus & Audit Checklist |
| :--- | :--- | :--- | :--- |
| **L1** | **Storage, SQLite & Concurrency Auditor** | `crates/cerebro/src/storage/*` (3,790), `cortex.rs` (741) | `RwLock`/`Mutex` ordering, `PRAGMA data_version` staleness races, WAL/busy_timeout, FK integrity on purge/delete/migration, `LIKE`/FTS5 escaping, DB file permissions (`0600` vs `0644`), and modular decomposition plan for 3,089-LOC `sqlite.rs`. |
| **L2** | **Cognitive Math, Scope & JEPA Seam Auditor** | `activation/*` (725), `models/*` (344), `types.rs` (166), deterministic `engines/*` (969) | ACT-R/FSRS numerical stability (NaN/Inf/clock-skew/future timestamps), `Visibility::Thread` mismatch (`can_access` vs `sql_filter`), `amygdala` salience$\rightarrow$layer/stability ordering bug, auto-link scaling, and `PF-01..PF-07` JEPA hook points. |
| **L3** | **Dream, Exo-Evolution & LLM Client Auditor** | `crates/cerebro/src/engines/dream.rs` (2,310), `vision.rs` (460), `ingest.rs` (822) | `R-03` episode consolidation watermark, HTTP client timeouts/retries (no `Client::new()` per call without timeout!), JSON fence/thought parsing, multi-provider (`ApexRouter`/Gemini) readiness, `lopdf`/image ingestion DoS bounds, Phase 5/6 link lifecycle. |
| **L4** | **MCP Contract, CCBS & Colony Integration Auditor** | `crates/cerebro-mcp/src/*` (4,174) | Verify unstaged `server/discover`+`ping` fix, 67-tool schema-to-handler honesty, `HADRON` 2026-12-19 fixes (`cognitive_bootstrap` cross-agent intention bleed + BGE generic bleed + `thread` docs), and extraction plan lifting `ProceduralEngine`/`ExecutiveEngine`/`bootstrap` out of 2,903-LOC `dispatch.rs` into `crates/cerebro`. |
| **L5** | **REST API, CLI & Security Auditor** | `crates/cerebro-api/src/*` (1,624), `crates/cerebro-cli/src/*` (832), `deploy/*` | Post-Aug-7 Lucida REST endpoints (`/graph/export?at=`, `/graph/layout`, `/recall/trace`, `/events` SSE lifecycle, CRUD audit/eviction parity), bearer/`?token=` auth & localhost browser CSRF/CORS exposure, CLI `R-01`/`R-07`/`R-09..R-11` status, tracked secret scan. |
| **L6** | **Lucida Dual-Observatory Auditor (`ui-web` + `ui-slint`)** | `ui-web/*` (1,910), `ui-slint/*` (1,797) | **First-ever audit of Lucida:** `ui-web/app.js` DOM XSS when rendering memory content/tags, SSE reconnect/backpressure, time-lapse projection state restore; `ui-slint` main-thread/tokio rules (`rust-garden-sharp-edges.md`), serde forward-compatibility (`#[serde(default)]`) for JEPA telemetry, placement math parity. |
| **L7** | **Deps, Licenses, CI & Workspace Hygiene Auditor** | `Cargo.toml`, `.gitignore`, `crates/*/Cargo.toml`, `benches/`, `tests/`, `scripts/` | Commercial-safe/MIT license audit across full crate graph (zero GPL/AGPL/LGPL), `Cargo.lock` tracking for binary reproducibility, `fastembed` Nano-tier feature gate feasibility, Rust 2024 edition readiness, clippy/dead-code/warning sweep, `.github/workflows/ci.yml` design, test coverage gaps. |

- **Stage 2 — Adversarial Verification & Deduplication Gate:**
  - Every raw finding from `L1–L7` is tested against live `file:line`, existing tests, and documented Python-parity deviations. Refuted claims are dropped; surviving findings are severity-ranked (`Critical / High / Medium / Low`), deduplicated, cross-referenced with open `R-*` IDs, and grouped into clean PR waves inside **`docs/reviews/2026-12-21-FULL-REVIEW.md`** (plus mirrored to `~/.backups/cerebro-cortex-rs/`).

---

## 5. Root Cleanup, Claude $\rightarrow$ Gemini Migration & Housekeeping Plan

### 5.1 Root Directory Transformation ("Clean Garden Root")

Currently the root holds **10 markdown files** (~256 KB of historical plans, backport logs, and reviews) plus tracked `.claude/` state. We align to the `Launchpad-RS` / `Hadron-RS` Gemini garden layout:

| Current Root Path | Action | Destination / Notes |
| :--- | :--- | :--- |
| *(new)* `GEMINI.md` | **Create (< 160 lines)** | Primary AGY operating charter (`agent_id="FORGE"`, 5-crate map, 3-brains ops table, verification gate, self-evolutionary loop). |
| *(new)* `docs/CHARTER.md` | **Create** | Binding decisions `D1–Dn` (SQLite truth, 67-tool contract, pure-Rust preference, Lucida parity, Micro-JEPA zero-bloat lock). |
| *(new)* `docs/gotchas.md` | **Create** | Consolidated failure-earned invariants (`stdout` sacred, AGY `server/discover` loop, 3-brains paths, `vec0` no-`OR REPLACE`, `spreading` `last_traversed` rule, Slint `winit-software` snapshot). |
| *(new)* `BACKLOG.md` | **Create** | Unified slice ledger (`S0..S2d`, `J0..J4`, plus consolidated open items). |
| `CLAUDE.md` | **Scrub secret + slim** | **Remove plaintext Pi SSH password immediately**; convert into a concise compatibility pointer to `GEMINI.md` + `docs/CHARTER.md` + `docs/gotchas.md` (or archive the historical build diary). |
| `ARCHITECTURE.md` | **Refresh & move or link** | Update stale 4-crate/root-`tests/`/dream-order drift; either move to `docs/design.md` (with pointer) or keep `ARCHITECTURE.md` synced + linked from `GEMINI.md`. |
| `CEREBRO_RS_MASTERPLAN.md` | **`git mv`** | `docs/archive/2026-06-10-port-masterplan.md` |
| `AUDIT-PLAN.md` | **`git mv`** | `docs/reviews/2026-06-12-audit-plan.md` |
| `ACTIONPLAN-REPORT.md` | **`git mv`** | `docs/reviews/2026-06-12-actionplan-report.md` |
| `BACKPORT-FROM-APEXOS.md` | **`git mv`** | `docs/archive/2026-07-22-backport-from-apexos.md` |
| `FORWARD-PORT-TO-APEXOS.md` | **`git rm` or `git mv`** | Superseded 10-line pointer (per its own header: delete once superseded, or archive in `docs/archive/`). |
| `SELF-REVIEW-2026-08-07.md` | **`git mv`** | `docs/reviews/2026-08-07-self-review.md` |
| `.claude/settings.local.json` | **`git rm --cached` + ignore** | Remove tracked local Claude permissions file (contains `sshpass` line!) from git index; add `.claude/` local files to `.gitignore`. |
| `.gitignore` | **Harden** | Add `.claude/*.local.json`, `scripts/topo/.venv/`, `scripts/topo/out/`, `__pycache__/`; **remove `Cargo.lock` from `.gitignore`** so binary builds lock deterministically. |

### 5.2 Regular Housekeeping Items
1. **Git Branch Pruning (Post-Bundle Backup):** 12 merged feature/docs branches (`feat/lucida-u1..u6`, `docs/*`, `fix/w-a-data-integrity`) still sit locally and on `origin`. After verifying every tip is an ancestor of `main` (and archived in `B3` `git bundle`), prune stale local/remote branches so `git branch -a` is crisp.
2. **GitHub Actions CI (`.github/workflows/ci.yml`):** Repo currently has **no `.github/` directory**. Add a fast offline CI gate (`cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`).
3. **Binary Deployment Unification:** Standardize a `scripts/install-local.sh` (or `cargo install --path`) helper so `/usr/local/bin/cerebro-{mcp,api}`, `~/.local/bin/cerebro-mcp`, and `target/release/cerebro-mcp` never silently diverge across `agy`, `agentd`, `prefrontal`, and `hadron-cerebro`.

---

## 6. Trunk-Based Execution Roadmap (One PR Slice at a Time)

Per House Doctrine #3, every code/doc change ships on a single fresh branch off `origin/main` via `gh pr create` (never stacked, never pushed straight to `main`), with offline gates (`fmt`, `clippy -D warnings`, `test`) + live smoke verification:

1. **Phase 0 — Pre-Flight Backup Capsule (`✅ Done 2026-12-21`):** Read-only `0700` backup of all 3 SQLite brains, 4 binaries, git bundle, unstaged patch, and this plan.
2. **Slice `S0` (`fix/mcp-agy-handshake-and-secrets`):**
   - Land and unit-test the unstaged `cerebro-mcp` `initialize` + `ping` main-loop handshake fix (`server/discover` resilience).
   - Scrub plaintext SSH password from `CLAUDE.md`, `git rm --cached .claude/settings.local.json`, harden `.gitignore`, track `Cargo.lock`.
3. **Slice `S1` (`docs/gemini-makeover-and-housekeeping`):**
   - Add `GEMINI.md`, `docs/CHARTER.md`, `docs/gotchas.md`, `BACKLOG.md`, `scripts/backup-cerebro.sh`, and `.github/workflows/ci.yml`.
   - `git mv` the 6 historical root `.md` dev-docs into `docs/archive/` and `docs/reviews/`; refresh `ARCHITECTURE.md`.
4. **Phase 1 — Execute 7-Lane Multi-Agent Review + Adversarial Verification (`✅ Done 2026-12-21`):**
   - Executed Lanes `L1–L7` + Stage-2 adversarial verification $\rightarrow$ persisted [`docs/reviews/2026-12-21-FULL-REVIEW.md`](reviews/2026-12-21-FULL-REVIEW.md) (`7 Critical`, `16 High`, `18 Medium`, `10 Low`, plus JEPA numerical/seam safeguards `J-M1..J-M6` & `J-S1..J-S5`, including Critical `C-01` `vec0` L2-vs-cosine discovery).
5. **Slices `S2a–S2d` — Review Remediation & Architecture Lift Waves:**
   - **`S2a` (`fix/core-storage-and-dream-gating`):** Fix `R-03` unconsolidated-episode watermark (`episodes.consolidated`), `Visibility::Thread` scope consistency, `amygdala` salience$\rightarrow$layer/FSRS-stability ordering, `reqwest` client timeouts in `dream.rs`/`vision.rs`, DB `0600` file creation permissions, plus any High findings from Phase 1.
   - **`S2b` (`refactor/lift-engines-and-bootstrap-scoping`):** Lift `ProceduralEngine`, `ExecutiveEngine` intentions, and `cognitive_bootstrap` from `cerebro-mcp/src/dispatch.rs` into `crates/cerebro`; fix `HADRON`'s cross-agent intention bleed & generic BGE vocabulary bleed (`PF-01`); modularize oversized `sqlite.rs` / `dispatch.rs` submodules cleanly.
   - **`S2c` (`fix/api-cli-lucida-hardening`):** Close remaining `cerebro-api`, `cerebro-cli` (`R-01`, `R-07`, `R-09..R-12`), and Lucida (`ui-web`/`ui-slint`) findings; sync all local binaries (`/usr/local/bin`, `~/.local/bin`, `target/release`).
   - **`S2d` (Live Brain Hygiene — Ops Pass):** Run `scripts/backup-cerebro.sh --tag pre-intention-sweep`, reclassify mis-typed architectural vision memories from `prospective` to `semantic`, and resolve the ~40 stale May–Aug `next-session` intentions.
6. **Slices `J0–J4` — Aligned Micro-JEPA Rollout:**
   - **`J0` (`docs/jepa-grounding-map`):** Fold `PF-01..PF-10` and post-`S2` exact struct signatures into `docs/jepa/GROUNDING_MAP.md`.
   - **`J1` (`feat/jepa-core-and-storage`):** Pure-Rust `crates/cerebro/src/jepa/` (`MicroJepaPredictor`, 8-slot `TransitionCondition`, analytical InfoNCE+WTA+diversity backprop, `CJEP` codec, `jepa_models` table, `criterion` bench, grad-check & multi-head branching tests).
   - **`J2` (`feat/jepa-inward-recall-and-offline-rem`):** `VectorStore::search_by_vector`, batched `get_embeddings_by_ids`, dual-channel phantom-hop recall + `effective_vector_sim`, consolidated-aware Dream Phase 1 training, and decay-safe Offline Phase 6 REM (`LongTerm`/`Cortex`, `last_traversed` stamped).
   - **`J3` (`feat/jepa-predictive-salience-and-intentions`):** Post-embed working-trajectory surprise `$z_{\text{surprise}}$` (honoring explicit salience + re-deriving layer/FSRS stability) and 1-step anticipatory intentions in `ExecutiveEngine`.
   - **`J4` (`feat/jepa-cerebellum-and-observatory`):** Action-conditioned `cerebellum_v1` in lifted `ProceduralEngine`, optional `vision_bridge_v1`, and `#[serde(default)]` Lucida telemetry.

---

## 7. Locked Decisions from Pre-Flight Alignment (2026-12-21)

1. **Multi-Agent Review Orchestration (Locked):** Run natively in-session via 7 parallel `research` subagent worker-frens (`L1–L7`) followed by Stage-2 adversarial verification against live `file:line` and Cargo gates — no manual slash command required.
2. **Unstaged AGY Handshake Patch & ApexOS Provisioning Password (Locked):**
   - Commit the local 2-week-old AGY `initialize` + `ping` main-loop handshake fix in `crates/cerebro-mcp/src/{main.rs,dispatch.rs}` (with regression tests) in Slice `S0`.
   - The `apexos` LAN password in legacy `CLAUDE.md` is a standard blank-Pi colony auto-discovery/provisioning default (no `git filter-repo` rewrite needed); we still untrack `.claude/settings.local.json` (`git rm --cached`) and keep the new `GEMINI.md` clean per house doctrine (`0600` env file references).
3. **Two Active Brains Topology (Locked):**
   - **Brain 1 (Active AGY MCP Brain):** `~/Projects/CerebroCortex/data/cerebro.db`
   - **Brain 2 (Active ApexOS `agentd` Brain on `:8765`):** `/var/lib/agentd/cerebro/cerebro.db`
   - **Retired Snapshot:** `~/.cerebro-cortex/cerebro.db` (preserved in backup capsule). Keep the two active DB directories distinct while unifying binary installation so all consumers run the same compiled release version.
4. **LLM Provider Direction — Google Gemini First, Anthropic Optional (Locked):**
   - Extend `DreamEngine` (and `vision.rs` VLM path) to support **Google Gemini** (`v1beta` native API, using SSE streaming + `thought`-part filtering per `rust-garden-sharp-edges.md`) and OpenAI-compatible / `ApexRouter` (`:8888`) endpoints as first-class providers, keeping Anthropic as an optional fallback alongside JEPA's zero-LLM offline REM.
5. **Project-Local `GEMINI.md` & Full Root Tidy-Up (Locked):**
   - Antigravity (`agy`) hierarchically auto-loads `GEMINI.md` from the workspace root (highest precedence above `~/.gemini/config/`). Create a crisp project-local `GEMINI.md` (< 160 lines) + `docs/CHARTER.md` + `docs/gotchas.md` + `BACKLOG.md`, refresh `ARCHITECTURE.md`, archive the 6 historical root `.md` dev-docs into `docs/archive/` and `docs/reviews/`, track `Cargo.lock`, add `.github/workflows/ci.yml` (with a clean standalone `cargo fmt --all` pass so formatting diffs stay isolated), and prune the 12 merged `feat/lucida-*` / `docs/*` branches.
