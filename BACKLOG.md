# CerebroCortex-RS — Slice Backlog & Execution Ledger

> **Discipline:** One branch = one reviewable PR slice off freshly-fetched `origin/main` (never stacked). Mark a slice `✅` only after `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, and live binary/wire verification pass.
> **Full Audit Reference:** [`docs/reviews/2026-12-21-FULL-REVIEW.md`](docs/reviews/2026-12-21-FULL-REVIEW.md) · **Master Plan:** [`docs/MAKEOVER_REVIEW_AND_JEPA_PLAN.md`](docs/MAKEOVER_REVIEW_AND_JEPA_PLAN.md)

---

## Phase A — Housekeeping & Gemini Garden Makeover

| Slice | Branch | Scope | Status |
| :--- | :--- | :--- | :---: |
| **`S0`** | `chore/gemini-makeover-and-agy-handshake` | Commit & harden AGY `initialize`/`ping` main-loop handshake (`H-02`) + byte-safe `read_frame` (`H-01`) + unit tests; fix Rust 1.97 `ui-slint` clippy lint (`L-01`); add `GEMINI.md`, `docs/CHARTER.md`, `docs/gotchas.md`, `BACKLOG.md`, `LICENSE`, `scripts/backup-cerebro.sh`, and `docs/reviews/2026-12-21-FULL-REVIEW.md`; refresh `ARCHITECTURE.md` & slim `CLAUDE.md`; archive 6 old root `.md` files; untrack `.claude/settings.local.json`, harden `.gitignore`, and track `Cargo.lock`. | ✅ Merged (#33) |
| **`S1`** | `chore/rustfmt-ci-and-install` | Isolated workspace-wide `cargo fmt --all` pass (zero semantic diff, `.git-blame-ignore-revs`); add `.github/workflows/ci.yml` (`fmt --check`, `clippy --locked -D warnings`, `test --workspace --locked`); add `scripts/install-local.sh` to unify `/usr/local/bin/cerebro-{mcp,api}`, `~/.local/bin/cerebro-mcp`, and `target/release/cerebro-mcp`; prune 12 merged `feat/lucida-*` / `docs/*` branches. | ✅ Merged (#34) |

---

## Phase B — Full-Review Remediation & Engine Uplift (`S2a` – `S2d`)

| Slice | Branch | Findings Closed | Core Deliverables | Status |
| :--- | :--- | :--- | :--- | :---: |
| **`S2a`** | `fix/storage-cosine-scope-and-dream-gating` | `C-01`, `C-06`, `C-07`, `H-03`..`H-06`, `H-08`..`H-12`, `H-14`, `H-15`, `M-03`..`M-10`, `M-12` | **`vec0` `distance_metric=cosine` + live-DB auto-rebuild (`C-01`)**; `vec0` 4096 cap & soft-delete eviction (`H-03`, `H-04`); `0700`/`0600` DB file permissions (`H-14`); write-ownership `write_sql_filter()` (`C-06`, `C-07`); `StorageCoordinator::prune_thread`, fail-closed `None => false` spreading, deterministic sorted spreading frontier & `Visibility::Thread` alignment (`H-11`, `M-07`); `salience` validation + `fsrs.rs` `NaN` guards + `R-21` FSRS elapsed fix (`H-05`, `M-08`, `M-09`); `episodes.consolidated` watermark (`H-08` / `R-03`), SQL-pushed `list_prune_candidates` (`H-06`), true `LinkType::DerivedFrom` edges & decay-safe REM sampling (`M-12`); `strip_html` UTF-8 panic fix & bounded canonicalized `ingest`/`vision` file reads (`H-09`, `H-10`); `sqlite.rs` submodule split (`storage/sqlite/*`). | ✅ Merged (#35) |
| **`S2b`** | `refactor/lift-engines-gemini-llm-and-bootstrap` | `H-07`, `H-13`, `M-01`, `M-02`, `M-11`, `M-13`, `M-14` | Lift `ProceduralEngine`, `ExecutiveEngine` intentions, `SchemaEngine`, and read-only ownership-prioritized `cognitive_bootstrap` (cosine floor `>= 0.62`, age decay, item-by-item token packing — closing `HADRON` `2026-12-19` bleed) out of `cerebro-mcp/src/dispatch.rs` into `crates/cerebro` (`PF-01`); split `cerebro-mcp` into focused modules; add unified pure-Rust `crates/cerebro/src/llm.rs` (**Google Gemini `v1beta` SSE** + `ApexRouter` OpenAI-compat + Ollama + optional Anthropic) with shared timeouts & single-flight `DreamEngine` lease (`H-07`); fix `ingest_markdown`/`ingest_csv` chunking (`M-13`) and lock-free `backfill`/`check_near_duplicates` (`M-02`). | ✅ Merged (#36) |
| **`S2c`** | `fix/api-cli-lucida-and-cargo-hygiene` | `C-02`..`C-05`, `H-16`, `M-06`, `M-15`..`M-18`, `L-02`..`L-10` | Exempt Lucida static shell from auth + percent-decode `?token=` (`C-02`); fix `#card-editform` `e-vis` privacy leak & 200-char truncation (`C-03`); add loopback `Host` + cross-origin mutation CSRF guard & empty-token/hostname bind fixes (`C-04`, `C-05`); fix `ui-slint` UTF-16 `id_hash` parity, scoped `select()`, TOCTOU/gen races, and `ui-web` projection/SSE reconnect bugs (`H-16`, `M-17`); fix `pca_2d` `NaN`/soft-delete staleness (`M-15`); close all CLI regressions (`delete --force` soft-delete, `procedure outcome`, `session save`, `update --content`, `agents list`) + add CLI/API HTTP test suites (`L-09`) and `deploy/cerebro-api.service`; switch `reqwest` to `rustls-tls`, drop dead `notify`/`thiserror`, set workspace `default-members`, fix `ui-slint` license metadata, and add optional `embeddings` Cargo feature (`M-18`). | ✅ Merged (#37) |
| **`S2d`** | *(Live Brain Ops Pass — No PR Needed)* | `HADRON` `2026-12-19` #4 | Run `scripts/backup-cerebro.sh --tag pre-s2d-sweep`; reclassify 8 mis-typed architectural vision docs from `prospective` to `semantic`; resolve 93 stale May–Aug `next-session` intentions + completed `HADRON` audit intention on live FORGE brain (`vec0` live-upgraded to `distance_metric=cosine`). | ✅ Verified |

---

## Phase C — Aligned Micro-JEPA Predictive Architecture (`J0` – `J4`)

| Slice | Branch | Core Capability & Verified Safeguards (`PF-01..10`, `J-M1..M6`, `J-S1..S5`) | Status |
| :--- | :--- | :--- | :---: |
| **`J0`** | `docs/jepa-grounding-map` | Author `docs/jepa/GROUNDING_MAP.md` pinning exact post-`S2` struct/method signatures, 8-slot `#[repr(u8)] TransitionCondition`, `CJEP` binary header, and numerical invariants. | ✅ Merged (#38) |
| **`J1`** | `feat/jepa-core-and-storage` | Pure-Rust `crates/cerebro/src/jepa/` (`MicroJepaPredictor`, centered LayerNorm `J-M4`, leaky WTA + $m_{\text{div}}=0.85$ `J-M2`, max-logit InfoNCE `J-M1`, clamped L2 Jacobian `J-M3`, AdamW, `CJEP` codec), idempotent `jepa_models` table, unified `StorageCoordinator` `data_version` + `step_count` hot-reload (`J-S1`), `criterion` bench, finite-diff grad-check & multi-head branching tests. | ✅ Merged (#39) |
| **`J2`** | `feat/jepa-inward-recall-and-offline-rem` | `VectorStore::search_by_vector` + batched `get_embeddings_by_ids` (`PF-05`); consolidated-aware Dream Phase 1 `associative_v1` replay training (`PF-02`); dual-channel phantom-hop recall with $\gamma_{\text{mat}}$-discounted spreading seeds (`J-S2`) and $\ln(B_{\text{eff}})$ maturity scaling (`J-S3`); zero-LLM Offline Dream Phase 8 REM (`layer != 'sensory'` + `last_traversed: Some(now)`, `PF-03`). | ✅ Merged (#40) |
| **`J3`** | `feat/jepa-predictive-salience-and-intentions` | Per-agent $W=4$ working-trajectory ring buffer (`Δt <= 1800s`, $\sigma_e \ge 0.05$ floor, `J-M5`); post-embed `$z_{\text{surprise}}$` salience/arousal modulation respecting explicit caller `salience` and re-deriving `layer`/FSRS stability (`PF-06`); 1-step anticipatory intentions in `ExecutiveEngine`. | ✅ Merged (#41) |
| **`J4`** | `feat/jepa-cerebellum-and-observatory` | `procedure_outcomes` supervision table (`J-S4`) + BCE-with-logits `cerebellum_v1` (`J-M6`) trained in Dream skill competition and blended in `ProceduralEngine::find_relevant_procedures`; optional `vision_bridge_v1` ($384 \rightarrow 512$ join over `vision_embeddings`, `PF-09`); additive Lucida telemetry (`J-S5`). | ✅ Verified |

---

## Parked / Post-JEPA Horizon

- **ApexOS-RS Upstream Sync (`BACKPORT-QUEUE.md` #337):** Sync `S2` storage/cosine/dream fixes and optional Lucida routes upstream once `S2` settles.
- **Dream Overlay Diff (Lucida U4 Note):** Persist per-phase affected `MemoryId` lists in `dream_reports` metadata for visual diff highlighting in the Dream lens.
- **Topology Exploration (`docs/ideas/CEREBRO_TOPO_EXPLORATION_PLAN.md`):** Re-evaluate persistent-homology / $H_0$ recall island signals after `C-01` (`distance_metric=cosine`) and JEPA `J2` land.
