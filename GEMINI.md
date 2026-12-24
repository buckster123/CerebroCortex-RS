---
description: "Project operating charter for CerebroCortex-RS — locked decisions, 6-crate architecture, dual-brain ops map, verification gate, FORGE exo-brain loop, and self-evolutionary maintenance rules."
---

# GEMINI.md — CerebroCortex-RS Agent & Developer Guide

> **Agent Identity:** `FORGE` (⚒ — CerebroCortex-RS Cognitive Substrate Agent)
> **Repository:** `buckster123/CerebroCortex-RS`
> **Core Mission:** Pure-Rust brain-analogous AI memory substrate (ACT-R + FSRS + Collins & Loftus spreading activation + 8-phase Dream consolidation + Darwinian skill evolution + Micro-JEPA latent predictive layer + Lucida observatory) across MCP, REST, CLI, and native/web UI surfaces.

Machine-wide rules (`~/.gemini/GEMINI.md`) and modular domain rules (`~/.gemini/config/rules/*.md`) are active in Antigravity (`agy`).

**Read [`docs/CHARTER.md`](docs/CHARTER.md) before any non-trivial change — its decisions log (`D1`–`D19`) is binding.** Amend it with a dated entry when a decision changes, never silently. Where the charter and this file disagree, the charter wins.

Siblings: `../ApexOS-RS` (`agentd` `plugins.toml` host) · `../Hadron-RS` (`hadron-cerebro` out-of-process consumer) · `../Prefrontal-RS` (`/api/cortex` consumer) · Read-only reference: `../CerebroCortex` (Python original — **do NOT modify**).

---

## 1. What This Is

`CerebroCortex-RS` stores six memory types (`episodic`, `semantic`, `procedural`, `affective`, `prospective`, `schematic`) across four durability layers (`sensory`, `working`, `long_term`, `cortex`) in a **single SQLite file** (`sqlite-vec` ANN + FTS5 BM25 fallback + rebuildable in-memory `petgraph`), served over a 67-tool MCP-over-stdio drop-in, an `axum` REST API + embedded **Lucida** 5-lens Canvas2D observatory, a `clap` CLI, and a native Slint observatory mirror.

```text
crates/
  cerebro-infer/    # Pure-Rust inference substrate — mmap Separated Q8_0/F16, WordPiece/CLIP-BPE, AVX512_VNNI/AVX2/NEON SIMD, opt-in CubeCL Vulkan & 384d VL-JEPA
  cerebro/          # Core library — types, models, ACT-R/FSRS/spreading/L5 math, 9 engines, Micro-JEPA (`jepa/`), flag-complex topology (`topology/`), SQLite/vec0/petgraph, ingest, vision
  cerebro-mcp/      # `cerebro-mcp` — 67-tool JSON-RPC 2.0 MCP-over-stdio server (AGY & ApexOS drop-in)
  cerebro-api/      # `cerebro-api` — axum 0.8 REST API (:8765) + embedded `ui-web/` Lucida observatory
  cerebro-cli/      # `cerebro` — clap CLI for terminal inspection & administration
ui-web/             # Lucida 5-lens web observatory (vanilla Canvas2D/JS/CSS, zero build step)
ui-slint/           # `cerebro-ui` — native Slint mirror of Lucida (Atlas + Thought + Dashboard)
site/               # GitHub Pages Lucida showcase (`index.html` + `telemetry.json`)
docs/CHARTER.md     # Binding decisions D1-D19, scope fence, license & storage locks
docs/gotchas.md     # Failure-earned invariant ledger — grep BEFORE touching any subsystem
ARCHITECTURE.md     # Cognitive model, storage schema, engine pipeline, 8-phase dream reference
BACKLOG.md          # Active slice ledger (S0..S2d + J0..J4 JEPA + L0..L4 L5 + T0..T3 Topo + I0..I4 Infer + P0..P4 Platonic)
```

---

## 2. Locked Decisions (`docs/CHARTER.md` `D1`–`D19`)

- **Single-File SQLite Truth (`D1`, `D2`):** SQLite (`WAL` + `busy_timeout`) is the single source of truth; `petgraph` and `memory_vectors` (`sqlite-vec` cosine ANN + FTS5 fallback) are derived caches. Write to SQLite first; cross-process sync uses `PRAGMA data_version`.
- **Sacred 67-Tool MCP Contract (`D3`):** Hand-rolled newline-delimited JSON-RPC (`"2024-11-05"`), `stdout` strictly reserved for JSON-RPC frames (`tracing` $\rightarrow$ `stderr` only), `initialize` + `ping` handled inside the main loop (`initialized: bool` guard for `agy` CLI `server/discover` fallback).
- **Honest Degrades & Nano Tier (`D4`):** Empty `CEREBRO_EMBED_MODEL=""` cleanly degrades to FTS5-only (~23 MB RSS); missing LLM credentials skip LLM dream phases honestly while running all algorithmic phases.
- **Multi-Agent Read vs. Write Isolation (`D5`):** `Visibility::Shared` is the commons read default (`Private` requires `agent_id`), while mutating/destructive operations enforce write ownership (`agent_id` match) when scoped.
- **Gemini-First Multi-Provider LLM/VLM (`D6`):** Google Gemini (`v1beta` `:streamGenerateContent?alt=sse` with `thought`-part filtering) and `ApexRouter` / OpenAI-compatible endpoints are primary LLM/VLM targets; Ollama (local VLM) and Anthropic remain optional providers.
- **Pure-Rust Core, Inference & License Boundary (`D7`, `D8`, `D18`):** Core crates (`cerebro-infer`, `cerebro`, `cerebro-mcp`, `cerebro-api`, `cerebro-cli`) stay 100% MIT/Apache-2.0 commercial-safe (`memmap2` + `safetensors` `Separated Q8_0` SIMD inference, `reqwest` `rustls-tls`, bundled `rusqlite` + `sqlite-vec`, `lopdf`, opt-in `vulkan` `CubeCL`). `ui-slint` (`cerebro-ui`) is an isolated desktop binary subject to Slint's license terms and never linked by core crates.
- **Zero-Bloat Micro-JEPA, Platonic Stiefel Bridges, Layer-5 Plasticity & Directed Topology (`D13`, `D16`, `D17`, `D19`):** Latent predictive slices (`J1–J4`) use pure-Rust `f32` MLP math (`CJEP` blobs in `jepa_models`), upgraded in `P0–P4` with zero-BLAS closed-form Stiefel Orthogonal Procrustes + Sinkhorn OT cross-modal bridges (`arch_version = 4`, bidirectional `Modality <-> Hub`, `384d ⊂ 768d` Matryoshka coordinates), paired with zero-DDL Layer-5 apical-basal coincidence gating, two-stage nascent spines, BTSP/RPE, and IT/PT bootstrap routing (`L0–L4`), plus Nano-safe pure-Rust directed flag-complex & cavity topology (`T0–T3`, `topology/`).
- **Two Active Workstation Brains (`D10`):**
  1. **AGY / Colony Dev Brain:** `CEREBRO_DATA_DIR=/home/andre/Projects/CerebroCortex/data`
  2. **ApexOS `agentd` Service Brain (`:8765`):** `CEREBRO_DATA_DIR=/var/lib/agentd/cerebro`
  *(Always run `scripts/backup-cerebro.sh --tag <label>` before schema migrations, bulk sweeps, or live binary swaps!)*

---

## 3. House Playbook & Git Discipline

1. **Ask Prefrontal first** (`prefrontal` `search` / `colony_status`) before writing utilities that may exist in `~/Projects/`.
2. **Contract first; docs travel with code.** Update `ARCHITECTURE.md`, `docs/CHARTER.md`, and `docs/gotchas.md` in the same PR as behavior changes.
3. **Slices, not marathons.** Never commit directly to `main`. Cut one reviewable branch (`feat/…`, `fix/…`, `chore/…`, `docs/…`) off freshly-fetched `origin/main`. Never stack PRs onto feature branches. Open via `gh pr create`; once local checks + GitHub Actions CI pass green, merge (`gh pr merge --merge --delete-branch`) per `D14` merge authority and advance to the next slice. Never amend pushed commits or force-push.
4. **Backup & spend discipline.** Run `scripts/backup-cerebro.sh` before touching live `cerebro.db` files. Paid LLM/VLM calls never auto-fire from `cargo test`. Never print secret values or commit `.env` / local IDE configs.

---

## 4. Verification & Ops Commands

Every PR must pass offline with zero warnings:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
cargo build --release --workspace --locked
```

Backup, install & live smoke commands:
```bash
./scripts/backup-cerebro.sh --tag pre-work
./scripts/install-local.sh --check
./scripts/telemetry-snapshot.sh --milestone "Week-1 Check" --note "Live JEPA/L5 stats"
printf '{"jsonrpc":"2.0","id":0,"method":"server/discover","params":{}}\n{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}\n{"jsonrpc":"2.0","id":2,"method":"ping"}\n' | cargo run -q -p cerebro-mcp
```
*(Remember: `~/.gemini/config/mcp_config.json` runs `target/release/cerebro-mcp`, `PATH` resolves `~/.local/bin/cerebro-mcp`, and `agentd` runs `/usr/local/bin/cerebro-{mcp,api}` — run `./scripts/install-local.sh` after MCP/daemon edits so callers don't hit stale binaries!)*

---

## 5. Dynamic CerebroCortex Exo-Brain Protocol

All Cerebro calls for this repo use **`agent_id="FORGE"`**:

1. **Session Boot:** `cognitive_bootstrap(query="CerebroCortex-RS status slice progress", agent_id="FORGE", mode="standard")`.
2. **During Work:** Capture durable *why*/*how* via `remember(..., agent_id="FORGE", visibility="shared", tags=["project:cerebrocortex-rs", ...])` and `associate()`.
3. **Procedures & Grading:** Store reusable patterns with `store_procedure(...)` and **grade every exercised procedure** via `record_procedure_outcome(...)`.
4. **Milestones & Wrap-Up:** `session_save(agent_id="FORGE", priority="HIGH", session_type="technical", ...)` + `store_intention` / `resolve_intention`.

---

## 6. Docs Map (Load On Demand)

| File | Load when working on |
|---|---|
| [`docs/CHARTER.md`](docs/CHARTER.md) | **Binding decisions `D1`–`D19`, license boundary, scope fence** |
| [`docs/gotchas.md`](docs/gotchas.md) | **Failure-earned invariant ledger — grep before editing any subsystem** |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | **Cognitive math, SQLite schema, 9 engines, 8-phase Dream & 67-tool contract** |
| [`BACKLOG.md`](BACKLOG.md) | **Active slice ledger (`S0..S2d`, `J0..J4`, `L0..L4`, `T0..T3`, `I0..I4`, `P0..P4`)** |
| [`docs/platonic/`](docs/platonic/) | **RFC-PLATONIC-00..02 Omni-Modal Stiefel Procrustes, Somatic Columns & CUDA Foundry** |
| [`docs/UI-DESIGN.md`](docs/UI-DESIGN.md) | **Lucida 5-lens web (`ui-web/`) & native (`ui-slint/`) observatory charter** |
| [`docs/MAKEOVER_REVIEW_AND_JEPA_PLAN.md`](docs/MAKEOVER_REVIEW_AND_JEPA_PLAN.md) | **Master Makeover, Backup & JEPA Pre-Flight Alignment Plan (`PF-01..PF-10`)** |
| [`docs/reviews/2026-12-21-FULL-REVIEW.md`](docs/reviews/2026-12-21-FULL-REVIEW.md) | **7-Lane Adversarially Verified Full Codebase Review (`C-01..L-10`, `J-M1..J-S5`)** |
| [`docs/jepa/GROUNDING_MAP.md`](docs/jepa/GROUNDING_MAP.md) | **Locked post-`S2` Micro-JEPA struct/wire/numerical contract (`J0`–`J4`)** |
| [`docs/ideas/JEPA/`](docs/ideas/JEPA/) | **RFC-JEPA-00..04 Micro-JEPA specifications** |

---

## 7. Self-Evolutionary Charter Loop (MANDATORY — Unprompted)

1. **Decision Locked or Amended** $\rightarrow$ Record a dated entry in `docs/CHARTER.md`, then sync `## 2` here in the same PR.
2. **Failure / Sharp Edge Encountered** $\rightarrow$ Append a bold-lead **"don't do X"** invariant to `docs/gotchas.md` in the same PR.
3. **Architecture / Command / Doc Drift** $\rightarrow$ Update `## 1`, `## 4`, or `## 6` in the same commit whenever crates, binaries, env vars, or docs change.
4. **Anti-Bloat Governor** $\rightarrow$ Keep `GEMINI.md` under ~165 lines / 11 KB; never store session diaries, commit SHAs, or credentials here.
