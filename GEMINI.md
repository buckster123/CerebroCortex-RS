---
description: "Project operating charter for CerebroCortex-RS — locked decisions, 9-crate architecture, dual-brain ops map, verification gate, FORGE exo-brain loop, and self-evolutionary maintenance rules."
---

# GEMINI.md — CerebroCortex-RS Agent & Developer Guide

> **Agent Identity:** `FORGE` (⚒ — CerebroCortex-RS Cognitive Substrate Agent)
> **Repository:** `buckster123/CerebroCortex-RS`
> **Core Mission:** Pure-Rust brain-analogous AI memory substrate (ACT-R + FSRS + Collins & Loftus spreading activation + 8-phase Dream consolidation + Darwinian skill evolution + Micro-JEPA latent predictive layer + Lucida observatory) across MCP, REST, CLI, and native/web UI surfaces.

Machine-wide rules (`~/.gemini/GEMINI.md`) and modular domain rules (`~/.gemini/config/rules/*.md`) are active in Antigravity (`agy`).

**Read [`docs/CHARTER.md`](docs/CHARTER.md) before any non-trivial change — its decisions log (`D1`–`D25`) is binding.** Amend it with a dated entry when a decision changes, never silently. Where the charter and this file disagree, the charter wins.

Siblings: `../ApexOS-RS` (`agentd` `plugins.toml` host) · `../Hadron-RS` (`hadron-cerebro` out-of-process consumer) · `../Prefrontal-RS` (`/api/cortex` consumer) · Read-only reference: `../CerebroCortex` (Python original — **do NOT modify**).

---

## 1. What This Is

`CerebroCortex-RS` stores six memory types (`episodic`, `semantic`, `procedural`, `affective`, `prospective`, `schematic`) across four durability layers (`sensory`, `working`, `long_term`, `cortex`) in a **single SQLite file** (`cerebro-ann` `RaBitQ + Q8_0` ANN + FTS5 BM25 + `petgraph` + `cerebro-spinal` lock-free bus), served over a 67-tool MCP-over-stdio server, an `axum` REST API + embedded **Lucida** 5-lens observatory, a `clap` CLI, and a native Slint mirror.

```text
crates/
  cerebro-infer/    # Pure-Rust inference — mmap Separated Q8_0/F16, SIMD, Vulkan/CUDA, VL-JEPA, Wernicke/Broca & Pulvinar/Cerebellum-MF/Purkinje-WM (D25)
  cerebro-ann/      # Pure-Rust centered RaBitQ (`[u64; 6]` POPCNT + tau_k) + Separated Q8_0 SIMD ANN (zero sqlite-vec C, D23)
  cerebro-spinal/   # Zero-crate lock-free bus — CachePadded, TripleBuffer/AtomicPodCell, SpscRing, 3.7µs Q8 HotHazardSlab & /dev/shm IPC (D23)
  cerebro-foundry/  # Isolated 100%-Rust organ trainer — tape-free VJP + dual JVP, Muon/AdamW, S3R-EC, cubek-matmul GPU GEMMs & 5 organ trainers (D24-D25)
  cerebro/          # Core library — ACT-R/FSRS/spreading/L5 math, 9 engines, ops firewall, SLM relay, SpinalBus, robotics MPC, Micro-JEPA, topology, SQLite/ANN
  cerebro-mcp/      # `cerebro-mcp` — 67-tool (`--profile=full`) & 3-verb (`--profile=slm`) JSON-RPC 2.0 MCP-over-stdio server
  cerebro-api/      # `cerebro-api` — axum 0.8 REST API (:8765, `/api/relay`, `/api/chat` SSE) + embedded `ui-web/` Lucida observatory
  cerebro-cli/      # `cerebro` — clap CLI for terminal inspection, administration & `spinal-mpc` /dev/shm robotics controller (D25)
ui-web/             # Lucida 5-lens web observatory + `"Ask Cortex"` streaming console drawer (vanilla Canvas2D/JS/CSS)
ui-slint/           # `cerebro-ui` — native Slint mirror of Lucida (Atlas + Thought + Dashboard)
site/               # GitHub Pages Lucida showcase (`index.html` + `telemetry.json`)
paper/              # 21-page hardware-grounded LaTeX manuscript (`main.pdf`, v2) & provenance `results/*.json`
docs/CHARTER.md     # Binding decisions D1-D25, scope fence, license & storage locks
docs/gotchas.md     # Failure-earned invariant ledger — grep BEFORE touching any subsystem
ARCHITECTURE.md     # Cognitive model, storage schema, engine pipeline, 8-phase dream & language-center reference
BACKLOG.md          # Active slice ledger (S0..S2d + J0..J4 + L0..L4 + T0..T3 + I0..I4 + P0..P4 + B0..B5 + SP1..SP5d + E1..E5 + K0..K3 + L0..L3 + M0..M3)
```

---

## 2. Locked Decisions (`docs/CHARTER.md` `D1`–`D25`)

- **Single-File SQLite Truth, Lock-Free `RaBitQ` ANN & Spinal Bus (`D1`, `D2`, `D22`, `D23`):** SQLite (`WAL` + `busy_timeout`) is primary truth; `petgraph`, `memories_ann` (`cerebro-ann` `RaBitQ + Separated Q8_0` lock-free snapshot + phrase/unigram `OR` `bm25(0,1,0.1)` FTS5 + $k=60$ RRF; legacy `vec0` auto-evicted), and `SpinalBus` (`HotHazardSlab` + `SpscRing` WAL coalescer + optional `CEREBRO_SPINAL_SHM` `/dev/shm` IPC) are derived caches. Explicit CRUD writes update SQLite + `RabitqIndex` synchronously; cross-process sync uses `PRAGMA data_version`.
- **Sacred 67-Tool MCP Contract & `--profile=slm` Relay (`D3`, `D20`, `D22`):** Hand-rolled newline-delimited JSON-RPC (`"2024-11-05"`), `stdout` strictly for JSON-RPC (`tracing` $\rightarrow$ `stderr`), `initialize` + `ping` inside main loop (`initialized: bool` guard). `--profile=full` preserves all 67 tools; `--profile=slm` exposes 3 verbs (`cerebro_ask`, `cerebro_save`, `cerebro_act` w/ Two-Phase Atomic `steps?` DAG) over `cerebro::ops` (`ExecMode` + `38/17/12` firewall + `confirm_id`).
- **Honest Degrades & Nano Tier (`D4`):** Empty `CEREBRO_EMBED_MODEL=""` degrades to FTS5-only (~23 MB RSS, `0 B` `RabitqIndex` & `HotHazardSlab`); missing LLM keys skip LLM dream phases honestly; missing SLM weights degrade `broca_32m -> wernicke_1.5m + MMR -> rule_lite`.
- **Multi-Agent Read vs. Write Isolation (`D5`):** `Visibility::Shared` is the commons read default (`Private` requires `agent_id`), while mutating/destructive calls enforce write ownership (`agent_id` match) when scoped.
- **Gemini-First Multi-Provider LLM/VLM (`D6`):** Google Gemini (`v1beta` `:streamGenerateContent?alt=sse` w/ `thought` filtering) and `ApexRouter` / OpenAI-compatible endpoints are primary LLM/VLM targets; Ollama and Anthropic remain optional.
- **Pure-Rust Core, Inference, Foundry & License Boundary (`D7`, `D8`, `D18`, `D23`–`D25`):** Core crates (`cerebro-infer`, `cerebro-ann`, `cerebro-spinal`, `cerebro`, `cerebro-mcp`, `cerebro-api`, `cerebro-cli`) and isolated organ trainer `cerebro-foundry` (never linked by `cerebro-mcp`/`cerebro-api`; tape-free VJP + dual `forward_jvp`, `Muon + AdamW`, `S3R-EC`, `cubek-matmul` GPU GEMMs, zero-Python `train-{mts-spinor,striatum-trm,pulvinar,cerebellum-mf,purkinje-wm}`) stay 100% MIT/Apache-2.0 commercial-safe (`memmap2` + `safetensors` `Q8_0` SIMD, `rustls-tls`, bundled `rusqlite`, `lopdf`, opt-in `vulkan`/`cuda` `CubeCL`, zero `sqlite-vec` C). `ui-slint` (`cerebro-ui`) is an isolated desktop binary never linked by core crates.
- **Micro-JEPA, Platonic Bridges, Layer-5, Topology, Language Center, Spinor/TRM & Robotics Organs (`D13`, `D16`–`D22`, `D25`):** Pure-Rust `CJEP` (`J1–J4`), Stiefel Procrustes + Sinkhorn OT bridges (`v4`, `P0–P4`), Layer-5 apical-basal gating & BTSP/RPE (`L0–L4`), `AutoDensity` flag-complex topology (`CEREBRO_TOPO_MODE=auto`, `T0–T3`, `E2`), onboard `Wernicke-1.5M` + `Broca-32M` FiD (`PlanFsm` SSE in `/api/chat` & Lucida `"Ask Cortex"`, `B0–B5`), opt-in Spinor-Cybernetics (`CEREBRO_SPINOR_*`, `CEREBRO_MTS_SPINOR`, `CEREBRO_STRIATUM_TRM`, `false` default: $\tilde{S}^{383}$ `BAOAB`, $SO(4)$ precession, $(S^2)^C$ `W8A8` SIMD, `mts-spinor-v1.1` & `striatum-trm-v1.1`, `SP1–SP5d`, `E3–E4`), and real-time `/dev/shm` `SpinalShm` robotics organs (`PulvinarSlots` + `CerebellumMeanFlow` `NFE=1` + `PurkinjeWorldModel` `[128, 384]` + 16-tick dendritic BTSP eligibility trace via `cerebro spinal-mpc`, `M0–M3`).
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
| [`docs/CHARTER.md`](docs/CHARTER.md) | **Binding decisions `D1`–`D25`, license boundary, scope fence** |
| [`docs/colony/RFC-COLONY-2027-DORY-HARNESS.md`](docs/colony/RFC-COLONY-2027-DORY-HARNESS.md) | **2027 10W `Dory` Colony Harness, `--profile=slm` sibling contracts & specialist foundry (`CD1`–`CD4`)** |
| [`docs/klm/`](docs/klm/) | **RFC-KLM-00..03 `RaBitQ` ANN, `SpinalBus`, `cerebro-foundry` & Robotics (`D23`–`D25`)** |
| [`paper/main.pdf`](paper/main.pdf) | **21-page empirical paper (`Exp A..F`, v2) & `results/exp_f_d25_closed_loop_robotics.json` (`D22`–`D25`)** |
| [`docs/spinor-trm/GROUNDING_CONTRACT.md`](docs/spinor-trm/GROUNDING_CONTRACT.md) | **Opt-in `D21`/`D22` Spinor-Cybernetics & `striatum-trm-v1.1` contract** |
| [`docs/gotchas.md`](docs/gotchas.md) | **Failure-earned invariant ledger — grep before editing any subsystem** |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | **Cognitive math, SQLite schema, 9 engines, Dream & 67-tool / SLM contract** |
| [`BACKLOG.md`](BACKLOG.md) | **Active slice ledger (`S0..M3`)** |
| [`docs/language-center/`](docs/language-center/) | **RFC-BROCA-00..02 `Wernicke-1.5M` + `Broca-32M` FiD & `--profile=slm`** |
| [`docs/platonic/`](docs/platonic/) | **RFC-PLATONIC-00..02 Stiefel Procrustes, Somatic Columns & CUDA Foundry** |
| [`docs/UI-DESIGN.md`](docs/UI-DESIGN.md) | **Lucida 5-lens web (`ui-web/`) & native (`ui-slint/`) observatory charter** |
| [`docs/jepa/GROUNDING_MAP.md`](docs/jepa/GROUNDING_MAP.md) | **Micro-JEPA struct/wire/numerical contract (`J0`–`J4`)** |

---

## 7. Self-Evolutionary Charter Loop (MANDATORY — Unprompted)

1. **Decision Locked or Amended** $\rightarrow$ Record a dated entry in `docs/CHARTER.md`, then sync `## 2` here in the same PR.
2. **Failure / Sharp Edge Encountered** $\rightarrow$ Append a bold-lead **"don't do X"** invariant to `docs/gotchas.md` in the same PR.
3. **Architecture / Command / Doc Drift** $\rightarrow$ Update `## 1`, `## 4`, or `## 6` in the same commit whenever crates, binaries, env vars, or docs change.
4. **Anti-Bloat Governor** $\rightarrow$ Keep `GEMINI.md` under ~165 lines / 11 KB; never store session diaries, commit SHAs, or credentials here.
