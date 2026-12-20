# RFC-JEPA-04: AGY Coding Agent Grounding Protocol & Task Breakdown

**Audience:** Autonomous/Collaborative Coding Agent (Gemini / Claude in AGY IDE)  
**Repository Grounded Against:** `Cargo.toml` (workspace v0.1.0, Rust 2021) & `ARCHITECTURE.md`  
**Workflow Stage:** Verify exact struct/method signatures in `crates/cerebro/src/` $\rightarrow$ Present diff plan $\rightarrow$ Implement slice-by-slice behind tests & `criterion` benchmarks.

---

## 1. Confirmed Workspace Constraints (From `Cargo.toml` & `ARCHITECTURE.md`)

The coding agent **MUST** honor these confirmed repository facts:

1. **Zero New `Cargo.toml` Dependencies Required:**
   * Do **NOT** add `ndarray`, `tch`, `candle`, or `bytemuck` unless explicitly requested by the user.
   * Use existing workspace dependencies already in `Cargo.toml`:
     * `rand = "0.8"` for weight init and mini-batch shuffling
     * `rusqlite = { version = "0.31", features = ["bundled", "blob"] }` for `jepa_models` BLOB storage
     * `chrono = "0.4"` for `Utc::now()` timestamps
     * `serde` / `serde_json` for `dream_reports` / `cortex_stats` JSON payloads
     * `tracing = "0.1"` for debug/info instrumentation (remember: in `cerebro-mcp`, logs go strictly to **stderr**, never stdout!)
     * `criterion = "0.5"` in `crates/cerebro/benches/` alongside `activation_bench.rs`.
2. **Sacred 67-Tool MCP Contract (`crates/cerebro-mcp/src/tools.rs` & `dispatch.rs`):**
   * Tool count (67), wire format (`"2024-11-05"`), and verbatim Python tool descriptions **MUST NOT** be altered unless the user explicitly decides during the master refactor to expand the tool surface.
   * All JEPA enhancements operate transparently behind existing tools (`remember`, `recall`, `dream_run`, `dream_status`, `find_relevant_procedures`, `record_procedure_outcome`, `cortex_stats`) and `cerebro-api` SSE `/events` for the **Lucida** observatory (`ui-web/` & `ui-slint/`).
3. **Exact Module Mapping (Do Not Confuse Engine Names!):**
   * Weighted recall score (`0.35 * vector_sim + 0.30 * actr_norm + 0.20 * fsrs + 0.15 * salience`) lives in **`crates/cerebro/src/activation/mod.rs` (`recall_score()`)**, NOT in `engines/prefrontal.rs`!
   * `crates/cerebro/src/engines/prefrontal.rs` is **`ExecutiveEngine`** (Prospective intentions: `store_intention`, `list_intentions`, `resolve_intention`).
   * `crates/cerebro/src/engines/thalamus.rs` is **`GatingEngine`**; `amygdala.rs` is **`AffectEngine`**; `association.rs` is **`LinkEngine`**; `cerebellum.rs` is **`ProceduralEngine`**; `neocortex.rs` is **`SchemaEngine`**; `dream.rs` is **`DreamEngine`**.
   * Storage lives in `crates/cerebro/src/storage/{mod.rs, sqlite.rs, graph.rs, vector.rs}` (`StorageCoordinator`, `GraphStore`, `VectorStore`). Write order is strictly **SQLite first, then in-memory `GraphStore`/`VectorStore`/JEPA cache**.

---

## 2. Phase 0: Quick Pre-Plan Code Read in AGY (10 Minutes)

Before promoting this RFC into an edit plan, run a quick read pass on these specific files to capture exact struct fields and lock semantics:

1. `crates/cerebro/src/config.rs` — Check how `SCORE_WEIGHT_*`, `DREAM_MAX_LLM_CALLS`, `CEREBRO_DATA_DIR`, and `CEREBRO_EMBED_MODEL` are resolved from env vars.
2. `crates/cerebro/src/types.rs` & `crates/cerebro/src/models/{memory.rs, link.rs, episode.rs}` — Check `LinkType` enum variants (for Phase 6 offline REM bridges), `VisibilityScope` SQL builder signature, and `MemoryNode` fields.
3. `crates/cerebro/src/storage/{mod.rs, sqlite.rs, vector.rs}` — Check how `memories.embedding` BLOBs are encoded/decoded (`sqlite-vec` format), how FTS5 fallback is detected when `CEREBRO_EMBED_MODEL=""`, and where `PRAGMA data_version` is checked.
4. `crates/cerebro/src/activation/{mod.rs, spreading.rs}` — Check `recall_score()` arguments and how seed `MemoryId`s enter the 2-hop BFS frontier.
5. `crates/cerebro/src/cortex.rs` — Check `Arc<Mutex<...>>` / `RwLock` concurrency around `StorageCoordinator` and `fastembed` (critical for `axum` 0.8 handlers in `cerebro-api`!).
6. `crates/cerebro/src/engines/{dream.rs, cerebellum.rs, thalamus.rs, amygdala.rs, prefrontal.rs}` — Check Phase 1, 6, 8 signatures in `DreamEngine` and how `ProceduralEngine` stores its win/loss ledger for `record_procedure_outcome`.
7. `crates/cerebro-api/src/` — Check `/events` SSE stream payloads (`async-stream`) so JEPA surprise/dream events can optionally light up **Lucida's Live/Thought lenses** cleanly.

Output a concise `docs/jepa/GROUNDING_MAP.md` summarizing those exact signatures before editing code.

---

## 3. Environment Variable & `config.rs` Additions

Add to `crates/cerebro/src/config.rs` with zero-config safe defaults:

| Config Constant / Field | Env Var | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `jepa_enabled: bool` | `CEREBRO_JEPA_ENABLED` | `true` (auto-false if embedder disabled) | Master toggle for Micro-JEPA subsystem. |
| `jepa_recall_seeds_per_head: usize` | `CEREBRO_JEPA_RECALL_SEEDS` | `2` | Phantom-hop `VectorStore` seeds per head ($3 \times 2 = 6$ max). |
| `jepa_surprise_gain: f32` | `CEREBRO_JEPA_SURPRISE_GAIN` | `0.18` | `GatingEngine` predictive-coding salience modulation ($\kappa_{\text{sal}}$). |
| `jepa_offline_rem: bool` | `CEREBRO_JEPA_OFFLINE_REM` | `true` | Enables zero-LLM Phase 6 REM latent rollouts in `DreamEngine`. |
| `jepa_train_scope: JepaTrainScope` | `CEREBRO_JEPA_TRAIN_SCOPE` | `Scoped` | Ensures replay harvester respects `VisibilityScope` boundaries. |

---

## 4. Slice-by-Slice Implementation Checklist & Build-Order Gates

Every slice **MUST** keep all 12 existing build-order gates in `tests/integration_test.rs` passing (`types_roundtrip`, `activation_fixtures`, `storage_basic`, `storage_vector`, `storage_graph`, `engines_*`, `cortex`, `db_compat`).

### Slice J1: `crates/cerebro/src/jepa/` Core + SQLite Migration + Criterion Bench
* [ ] Create `crates/cerebro/src/jepa/{mod.rs, mlp.rs, loss.rs, codec.rs}` and register `pub mod jepa;` in `crates/cerebro/src/lib.rs`.
* [ ] Implement `MicroJepaPredictor` (`f32` slices, 3-layer residual SiLU + LayerNorm, $K=3$ skip-gated L2-normalized heads, analytical backprop including exact L2-norm projection Jacobian, AdamW with grad-clip $1.0$).
* [ ] Implement `CJEP` little-endian binary codec (`f32::to_le_bytes` + checksum) and idempotent `jepa_models` table creation in `crates/cerebro/src/storage/sqlite.rs`.
* [ ] Add `crates/cerebro/benches/jepa_bench.rs` using `criterion = "0.5"` (matching `activation_bench.rs`).
* [ ] **Gate J1 Tests:**
  * `cargo test jepa_grad_check` — finite-difference vs analytical gradient within `1e-3`.
  * `cargo test jepa_multihead_branching` — synthetic $A \rightarrow B$ / $A \rightarrow C$ ($B \perp C$) converges two distinct heads to $> 0.90$ cosine instead of $\frac{B+C}{2}$ midpoint collapse.
  * `cargo test db_compat` — verify opening a legacy Python-generated `cerebro.db` auto-creates `jepa_models` without breaking existing tables.

### Slice J2: `DreamEngine` Phase 1 SWS Training, Dual-Channel Recall & Offline Phase 6 REM
* [ ] Add replay pair harvester in `engines/dream.rs` Phase 1 (`EpisodeStep` transitions + `AssociativeLink`s with `effective_weight >= 0.35` + `Schematic` links) and run 3-epoch mini-batch update on `associative_v1`.
* [ ] Extend `CerebroCortex::recall` (`cortex.rs`) to query `VectorStore` with JEPA heads when `step_count > 0`, merge scope-filtered seeds into `activation/spreading.rs`, and pass confidence-discounted `effective_vector_sim` into `activation::recall_score()`.
* [ ] Add 2-step latent REM rollout to `engines/dream.rs` Phase 6 (`LinkEngine` tentative bridge creation when offline or `DREAM_MAX_LLM_CALLS` exhausted; candidate pre-filter when Anthropic LLM is active).
* [ ] **Gate J2 Tests:**
  * `cargo test activation_fixtures` — **MUST** still pass within `1e-4` of Python fixtures (`tests/fixtures/activation.json`).
  * `cargo test jepa_cold_entry_recall` — orthogonal vector pair $(A \rightarrow B)$ with zero keyword overlap is successfully recalled after `dream_run` Phase 1 consolidation.
  * `cargo test jepa_visibility_isolation` — verify `Visibility::Private` memory of Agent A sitting right at predicted coordinate $\hat{s}_y$ is **never** returned to Agent B (`VisibilityScope` fail-closed).
  * `cargo test jepa_offline_rem` — verify `dream_run` with no `ANTHROPIC_API_KEY` creates non-obvious cross-graph bridges in Phase 6 once predictor is trained.

### Slice J3: Predictive-Coding Surprise (`thalamus.rs` / `amygdala.rs`) & Anticipatory Intentions (`prefrontal.rs`)
* [ ] Add bounded $W=4$ per-agent working-embedding ring buffer in `cortex.rs`.
* [ ] Feed standardized prediction-error $z_{\text{surprise}}$ into `GatingEngine` (`thalamus.rs`) salience and `AffectEngine` (`amygdala.rs`) arousal during `remember()`.
* [ ] Add 1-step trajectory lookahead check in `ExecutiveEngine` (`prefrontal.rs`) for unresolved `MemoryType::Prospective` intentions.
* [ ] **Gate J3 Tests:**
  * `cargo test jepa_surprise_salience` — anomalous orthogonal input after a predictable 4-step episode receives measurably higher salience & arousal than repetitive continuation.

### Slice J4: Action-Conditioned `ProceduralEngine` (`cerebellum.rs`) & Lucida Telemetry
* [ ] Hook `record_procedure_outcome` / procedure ledger history into `DreamEngine` Phase 8 to train `cerebellum_v1` ($P_\phi(s_{\text{ctx}}, s_{\text{proc}}) \rightarrow (\hat{s}_{\text{outcome}}, \hat{p}_{\text{win}})$).
* [ ] Blend $\hat{p}_{\text{win}}$ with Wilson lower bound inside `ProceduralEngine::find_relevant_procedures` (`engines/cerebellum.rs`).
* [ ] Append optional additive JEPA stats (`step_count`, `ema_loss`, `maturity_gamma`, `offline_rem_bridges`, `last_surprise_z`) to `cortex_stats`, `dream_reports`, and `cerebro-api` `/events` SSE stream (check `ui-web/` and `ui-slint/` JSON deserializers first so additive fields don't break strict parsers).
* [ ] **Gate J4 Benchmark Targets (`cargo bench --bench jepa_bench`):**
  * Single `predict()` forward pass: **< 0.25 ms**
  * 1,024-pair Phase 1 training burst: **< 300 ms**
  * Steady-state RSS delta (when idle between dreams): **< 8 MB**.