# CerebroCortex-RS — Failure-Earned Gotchas & Invariants

> **Grep this file for your subsystem before modifying code.** Whenever a live bug, wire quirk, or deployment trap bites, append a bold-lead **"Don't do X"** bullet in the same PR.

---

## MCP Transport & Protocol (`cerebro-mcp`)

- **Don't ever write logs or debug output to `stdout` in `cerebro-mcp`.** `stdout` is the newline-delimited JSON-RPC 2.0 stream; a single stray `println!` corrupts framing for `agy` and `agentd`. All `tracing` output goes strictly to `stderr`.
- **Don't read only one pre-loop `initialize` frame or use `read_line` on `take(max_bytes)`.** Antigravity (`agy`) probes `server/discover` before falling back to `initialize`, so `initialize` and `ping` must be handled inside the main dispatch loop behind an `initialized: bool` guard. Always frame via byte-level `read_until(b'\n')` before JSON parsing (`H-01`): `AsyncBufReadExt::read_line` crashes the daemon with `InvalidData` if a multibyte UTF-8 character straddles the 32 MiB cap.
- **Don't use `msg["id"].is_null()` to detect JSON-RPC notifications.** `serde_json::Value` returns `Null` for both missing `"id"` keys and explicit `"id": null` requests (and non-object JSON frames). Always check `msg.as_object()` (`-32600` if non-object) and `!obj.contains_key("id")` (`H-02`).
- **Don't spawn `cerebro-mcp` as a standalone `StandardInput=null` systemd daemon.** `cerebro-mcp` is an stdio child spawned by `agy` or `agentd` (`plugins.toml`); with `StandardInput=null` it hits immediate `EOF` and restart-loops (`L5-03`). Only `cerebro-api` runs as an HTTP systemd service.
- **Don't honor model-supplied `from_agent_id` or allow `set_agent_id` on owned/unscoped rows (`SA-5`).** `send_message` derives `from:{caller}` strictly from `agent_id` (`from_agent_id` is ignored), and `update_memory`'s `set_agent_id` only allows a stamped caller (`agent_id`) to claim an owner-less (`agent_id == None`) row to itself (`share_memory` owns transfers).
- **Don't depend on `cerebro` with default features enabled in binary crates (`cerebro-mcp`, `cerebro-api`, `cerebro-cli`).** Always set `cerebro = { path = "../cerebro", default-features = false }` and forward `default = ["embeddings"]` so `--no-default-features` on 512 MB `Nano` boards omits `fastembed` and `ort` completely.

---

## SQLite, `sqlite-vec`, FTS5 & Graph Sync (`crates/cerebro/src/storage/`)

- **Don't create `vec0` tables without `distance_metric=cosine`, and don't exceed `LIMIT 4096` in `vec0` KNN queries.** `sqlite-vec 0.1.9` defaults `vec0(embedding float[384])` to Euclidean L2 distance ($\sqrt{2(1-\cos\theta)}$), not cosine distance (`C-01`), and hard-errors (`SQLITE_ERROR`) whenever KNN `k > 4096` (`H-03`). Also, `vec0` rejects `INSERT OR REPLACE` — always `DELETE` by `rowid` then `INSERT` inside one transaction (`CB-005`, `M-03`).
- **Don't assume `PRAGMA data_version` increments on a connection's own commits, and don't inline `cortex.storage.read().await` directly inside a Rust 2021 `if`/`match` scrutinee whose arm calls `cortex.associate` (`storage.write().await`).** `PRAGMA data_version` only changes when *another* SQLite connection commits. In-process deletes (`delete_memory`, `purge_memory`, `bulk_delete`, `prune_thread`) must go through `StorageCoordinator` write-lock wrappers to evict nodes from `petgraph` immediately (`R-08`, `H-11`), and `StorageCoordinator::refresh_graph()` must check both `GraphStore` and `jepa_models` `step_count` before advancing `graph_data_version` (`PF-07`). Also wrap `storage.read().await` inside a helper or `{ ... }` block before branching into any `storage.write().await` call: Rust 2021 extends `match`/`if` scrutinee temporaries (`RwLockReadGuard`) across the entire arm body, causing a single-task `tokio::sync::RwLock` self-deadlock (`T1`).
- **Don't copy live `cerebro.db` files with raw `cp` while `cerebro-mcp` or `cerebro-api` is running.** Copying `.db` without atomically snapshotting `-wal` produces torn/corrupt databases. Always use `scripts/backup-cerebro.sh` (SQLite online `.backup()` API over `?mode=ro` + `PRAGMA integrity_check`).
- **Don't confuse the two active brains on the dev workstation.** AGY's `cerebro-cortex` MCP uses `/home/andre/Projects/CerebroCortex/data/cerebro.db`, whereas `agentd` / systemd `cerebro-api.service` (`:8765`) uses `/var/lib/agentd/cerebro/cerebro.db` (`~/.cerebro-cortex/` is an older snapshot). And after editing `cerebro-mcp` or `cerebro-api`, rebuild `--release` (and stop running binaries before `cp` to avoid `"text file busy"`).
- **Don't reuse read-visibility `VisibilityScope::sql_filter()` for destructive writes or unscoped auto-links.** Because `remember()` defaults to `Visibility::Shared`, read scope matches other agents' shared rows; scoped mutations must check write ownership (`C-06`), ownerless `auto_link` must use `VisibilityScope::shared_only()` rather than `global()` (`H-11`), and missing `vis_meta` rows in spreading activation must fail closed (`None => false`).
- **Don't index soft-deleted rows into `memories_fts` or use `LIKE` with stripped `_` on JSON tags.** FTS triggers enforce `CB-020` (only `deleted_at IS NULL` rows live in `memories_fts`); use SQLite `json_each(...)` instead of `LIKE` string-stripping so `snake_case` tags and concepts match accurately (`M-04`, `M-05`).

---

## Cognitive Math, Dream Engine & Micro-JEPA (`activation/`, `engines/`, `jepa/`)

- **Don't assume `last_traversed: None` links decay in `spreading.rs`, and don't pass sub-threshold (`< 0.05`) `vec0` KNN tail entries into `spreading::spread_events` `seeds`.** To match Python `spreading.py`, `spreading::decayed_link_weight` returns `link.weight` unchanged forever while `last_traversed == None` (unlike `AssociativeLink::effective_weight()` which falls back to `created_at`). Any speculative/REM bridge link that should fade if unused must stamp `last_traversed: Some(Utc::now())` at creation (`PF-03`). Also filter `seeds` by `>= SPREADING_ACTIVATION_THRESHOLD` (`0.05`): `vec0` KNN `LIMIT k*5` returns `0.0`-cosine tail rows on small stores, which pre-occupy `activated` as Hop-0 seeds and block `next_frontier` Hop-2 spreading (`L2`).
- **Don't scan low-salience prune targets via `list_memories_scoped(limit: 1000)`.** `list_memories_scoped` orders by `salience DESC`, starving Dream Phase 7 (`pruning`) completely once a brain exceeds 1,000 normal memories (`H-06`). Query prune predicates directly in SQL.
- **Don't allow unvalidated `salience` into FSRS or re-apply `amygdala` salience overrides blindly.** Negative `salience` yields `stability <= 0` $\rightarrow$ `stability.powf(-0.2) == NaN` $\rightarrow$ SQLite `NOT NULL` recall crash (`H-05`). Respect explicit caller `salience: Some(_)`, and re-derive `layer` + `initial_stability` whenever store-time salience is modulated (`M-08`, `PF-06`).
- **Don't trigger ACT-R/FSRS reinforcement on boot priming or discarded pre-filter over-fetches, and don't let verbose IT notes starve PT directives in `cognitive_bootstrap`.** `cognitive_bootstrap` must use read-only candidate recall (`H-13`), enforce `FOREIGN_BOOTSTRAP_COSINE_FLOOR` (`>= 0.62`) across both PT (`procedures`, `alerts`) and IT (`sessions`, `skills`, `memories`) foreign `Shared` rows, and pack PT Action Directives ahead of IT World Context when `l5_config.enabled` (`L4`).
- **Don't use non-streaming fixed-timeout `reqwest` calls for Gemini reasoning models.** Stream `:streamGenerateContent?alt=sse` with `180s` idle between-chunk timeout (`900s` ceiling), skip `part["thought"] == true` blocks, and never auto-retry timeouts 3× (`rust-garden-sharp-edges.md`).
- **Don't skip numerical guards in `MicroJepaPredictor` (`J-M1..J-M6`).** Always L2-normalize harvested vectors + subtract max-logit before `exp(sim / 0.07)`, use Boltzmann Soft-WTA (`tau_wta = 0.08`) with batch win-share tie-breaking (`-0.12 * win_share`) + $m_{\text{div}} = 0.85$ so Day-0 $\alpha_k = 0.25$ skip-gates neither blow up inter-head repulsion nor collapse orthogonal branches onto a single head's midpoint, zero L2 backward Jacobian at $\|\tilde{y}\|_2 \le 10^{-6}$, evict trajectory entries older than `1800s`, and use stable BCE-with-logits for `cerebellum_v1`. Also keep multi-hop synthetic InfoNCE test targets below `dup_mask_cos` (`0.98`) orthogonal (`cos == 0`) rather than semi-collinear (`cos ~ 0.84`) so in-batch negatives don't cross-repel.

---

## Lucida Observatory (`ui-web/` & `ui-slint/`)

- **Don't hash UTF-8 `.bytes()` in Rust when matching JS `charCodeAt` (`idHash`).** `'·'` (`U+00B7` in `"{id}·"` y-jitter) is 1 UTF-16 code unit (`0xB7`) in JS `charCodeAt` vs. 2 UTF-8 bytes (`[0xC2, 0xB7]`) in Rust; iterate `s.encode_utf16()` for star-for-star placement parity (`H-16`).
- **Don't put non-integer keys inside `/stats.by_type` or change `RecallTrace.seeds`/`.activated` away from `[id, score]` 2-tuples.** Both `ui-slint` and `ui-web` tolerate additive top-level JSON fields, but `ui-slint` parses all `"by_type"` entries as `i64` counts and destructures `seeds`/`activated` as 2-element arrays (`J-S5`).
- **Don't capture `cerebro-ui` snapshots under occluded `winit-femtovg` windows.** `take_snapshot` returns the last presented frame; run headless verification with `SLINT_BACKEND=winit-software`.

---

## Build & Deployment

- **Don't cross-compile ARM64 Pi 5 binaries from x86_64 unless verified static.** Build natively on the Pi 5 (`cargo build --release -p cerebro-mcp`, ~2 min on Cortex-A76) and keep `Cargo.lock` committed (`D14`).
- **Don't trust `ldd` alone for `ui-slint` CI apt dependencies.** `yeslogic-fontconfig-sys` (pulled by Slint/femtovg) dlopens fontconfig at runtime (invisible in `ldd`), while its `build.rs` still invokes `pkg-config fontconfig` at compile time — headless Ubuntu CI runners require `libfontconfig1-dev` (`pkg-config`). Also prefer `slice.as_chunks::<4>().0` over `slice.chunks_exact(4)` for `f32` byte codecs (`clippy::chunks_exact_to_as_chunks` on Rust 1.100+).
- **Don't pair `actions/deploy-pages@v4` with `actions/upload-pages-artifact@v3`.** GitHub sunsetted the v3 Actions Artifact API; `deploy-pages@v4` finds `0` artifacts unless uploaded via `actions/upload-pages-artifact@v4` in a `build` job feeding a `needs: build` `deploy` job.
