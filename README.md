<div align="center">

<img src="assets/banner.png" alt="CerebroCortex-RS — Pure-Rust cognitive, topological &amp; omni-modal predictive memory substrate" width="840"/>

<h1>CerebroCortex-RS</h1>

<p><strong>Pure-Rust cognitive, topological, omni-modal, onboard-SLM, Spinor-TRM &amp; sub-cortical robotics memory substrate for autonomous AI agents.</strong><br>
ACT-R + FSRS forgetting math · Collins &amp; Loftus / $\tilde{S}^{383}$ spin-glass spreading · Zero-C centered `RaBitQ + Separated Q8_0` ANN (`0.9960` R@10, `49.3 µs`) &amp; `3.73 µs` `SpinalBus` · 5-Column Platonic Stiefel Hub &amp; Pure-Rust Micro-JEPA · Layer-5 pyramidal cortical plasticity · Directed flag-complex &amp; cavity topology · Onboard `Wernicke-1.5M` + `Striatum-TRM` (`2.09 ms`) + `Broca-32M` FiD Language Center (`--profile=slm` &amp; `"Ask Cortex"`) · Pure-Rust `cerebro-foundry` (`Muon + AdamW` + dual `forward_jvp`) · Real-time `2.30 ms` `/dev/shm` robotics organs (`Pulvinar-Slots` + `Cerebellum-MeanFlow` `NFE=1` + `Purkinje-WM` + `mts-spinor-v1.2`) · 8-phase Dream consolidation · Lucida dual-observatory — one binary, one SQLite file.</p>

<p>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/core_license-MIT-blue"></a>
<a href="Cargo.toml"><img alt="Rust Workspace" src="https://img.shields.io/badge/rust-9_crates-orange?logo=rust&logoColor=white"></a>
<a href="https://github.com/buckster123/CerebroCortex-RS/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/buckster123/CerebroCortex-RS/ci.yml?label=ci"></a>
<a href="#67-tool-mcp-surface"><img alt="MCP Tools" src="https://img.shields.io/badge/MCP_tools-67%2F67-22c55e"></a>
<a href="#verification--test-matrix"><img alt="Tests" src="https://img.shields.io/badge/tests-460_passing-22c55e"></a>
<a href="https://huggingface.co/buckmazzta/cerebro-models"><img alt="Hugging Face Models" src="https://img.shields.io/badge/%F0%9F%A4%97_models-cerebro--models_v1.4-ffb000"></a>
<a href="paper/main.pdf"><img alt="Empirical Paper" src="https://img.shields.io/badge/paper-21p_empirical_study_v2-8b5cf6"></a>
<a href="https://buckster123.github.io/CerebroCortex-RS/"><img alt="Live Showcase" src="https://img.shields.io/badge/web_showcase-Lucida_Pages-3a7de0"></a>
</p>

<p>
<a href="https://buckster123.github.io/CerebroCortex-RS/"><strong>Live Web Showcase</strong></a> ·
<a href="https://huggingface.co/buckmazzta/cerebro-models"><strong>HF Model Suite (v1.4)</strong></a> ·
<a href="paper/main.pdf"><strong>Empirical Systems Paper (v2)</strong></a> ·
<a href="#60-second-quick-start">Quick Start</a> ·
<a href="#architecture--surfaces">Architecture</a> ·
<a href="#cognitive-micro-jepa-layer-5--platonic-pipeline">Cognitive &amp; Platonic Hub</a> ·
<a href="#8-phase-dream-consolidation--skill-evolution">Dream &amp; Evolution</a> ·
<a href="#live-field-telemetry--platonic-foundry-ledger">Field Telemetry</a> ·
<a href="#67-tool-mcp-surface">67 MCP Tools</a> ·
<a href="#documentation-map">Docs</a>
</p>

</div>

---

> [!NOTE]
> **100% Pure-Rust Cognitive, Lock-Free `RaBitQ` ANN, Organ Foundry &amp; Sub-Cortical Robotics Substrate (`D18`–`D25`, [`paper/main.pdf`](paper/main.pdf)):** Every activation curve, 2-hop / $\tilde{S}^{383}$ spin-glass spread, $SO(4)$ episodic precession, **lock-free centered `RaBitQ + Separated Q8_0` ANN (`crates/cerebro-ann`: `0.9960` R@10, `49.3 µs` @ 2k / `175.7 µs` @ 10k, `0` SQLite locks, zero `sqlite-vec` C) &amp; `3.73 µs` `HotHazardSlab` / `1.13 µs` `/dev/shm` `SpinalBus` (`crates/cerebro-spinal`, `D23`)**, multi-head Micro-JEPA predictor, Layer-5 dendritic gate, `AutoDensity`-gated directed flag-complex cavity scanner, closed-form Stiefel Orthogonal Procrustes + Sinkhorn OT bridge, **isolated 100%-Rust organ trainer (`crates/cerebro-foundry`: tape-free VJP + dual `forward_jvp` `< 7.8e-5`, `Muon + AdamW`, `S3R-EC`, Radeon 840M `cubek-matmul` GPU GEMMs, zero-Python `mts-spinor-v1.2` `93.33%` R@1 &amp; `1.0000` `AUROC`, `D24`)**, **real-time `2.30 ms` p50 sub-cortical robotics cascade (`Pulvinar-Slots` `420.7 µs` + `Cerebellum-MeanFlow` `NFE=1` `614.0 µs` + `Purkinje-WM` `[128, 384]` `1.81 ms` + 16-tick dendritic BTSP eligibility ring delivering `70.0%` vs `27.5%` reactive MuJoCo survival &amp; `10/10` zero-weight-update Trial-1 visual-hazard avoidance at `2.89 cm` pre-contact margin, `D25`)**, **and onboard Language Center** (`Wernicke-1.5M` `254 µs` + `striatum-trm-v1.1` `2.09 ms` `98.13%`-precision planner w/ `33.40 dB` tick-15 `W8A8` SNR + `Broca-32M` FiD `PlanFsm`) executes in **100% pure MIT/Apache-2.0 Rust** — **zero `sqlite-vec` C, zero C++ ONNX Runtime (`ort-sys`), zero `tokenizers` / `onig_sys`, zero `openssl-sys`, zero BLAS/LAPACK, zero Python/PyTorch**. Stripped binaries weigh **`11–13 MiB`**, idling at **~23 MB RSS** (`0 B` ANN &amp; hazard slabs) in Nano tier (`CEREBRO_EMBED_MODEL=""`, **`75.5%`** `LongMemEval-S` TurnR@5 in **`192.5 µs`**).

## Why CerebroCortex-RS Exists

Most "agent memory" wrappers are flat vector stores where old mistakes never decay, cross-agent notes pollute boot prompts, and retrieval has zero awareness of the agent's active trajectory, topological gaps, or non-text senses. **CerebroCortex-RS** models memory as an evolving biological and geometric substrate:

<table>
<tr>
<td width="50%" valign="top">

### 🧠 Classical Cognitive Math (`ACT-R` + `FSRS`)
Six memory types (`episodic`, `semantic`, `procedural`, `affective`, `prospective`, `schematic`) across four consolidation layers (`sensory` → `working` → `long_term` → `cortex`). Every recall is a genuine rehearsal that updates ACT-R access history and FSRS stability (`±1e-4` Python fixture parity).

</td>
<td width="50%" valign="top">

### 🌐 5-Column Platonic Hub &amp; Micro-JEPA (`D13`, `D19`)
Self-supervised `CJEP` predictors + closed-form isometric **Stiefel Orthogonal Procrustes + Sinkhorn OT** docks (`arch_version = 4`, $\|Q^\top Q - I\|_F < 10^{-6}$) inside SQLite:
- **`associative_v1`** (`737 µs`) &amp; **`cerebellum_v1`** (`58 µs`) — 3-head phantom-hop transition predictor + procedural `p_win` ranker (`SIGReg`-regularized).
- **Vision, Audio &amp; Soma Docks** — `vision_bridge_v1` (`1536d` `[CLS ; mean_patch]`), `audio_bridge_v1` (`16 kHz` `.wav` log-mel ViT), and `soma_bridge_v1` (`RevIN` / `mts-spinor-v1.2` somatic telemetry) project straight into the shared lock-free `memories_ann` (`RaBitQ + Separated Q8_0`) cosine hub (`384d ⊂ 768d` Matryoshka captures **`99.07%`** variance; **`97.0%`** zero-bridge `33M ↔ 109M` `R@1`).

</td>
</tr>
<tr>
<td valign="top">

### ⚡ Layer-5 Pyramidal Plasticity (`D16`, `L0`–`L4`)
Zero-DDL cortical integration connecting bottom-up evidence to top-down context:
- **Apical-basal coincidence** (`basal_floor = 0.18` anti-hallucination gate) boosts candidates aligned with the live trajectory &amp; open goals ($g_{\text{L5}}$).
- **Two-stage nascent REM spines** graduate via 2-hop-assist waking LTP (`l5_spine_ltp`) or prune cleanly.
- **One-shot BTSP plateau** (`3.5×` FSRS stability on high-surprise + high-arousal anomalies &amp; somatic hazards) &amp; signed **Procedural RPE** (`l5_rpe_alert`).
- **IT/PT `cognitive_bootstrap` routing** reserves budget for **PT Action Directives** ahead of verbose **IT World Context**.

</td>
<td valign="top">

### 🌙 8-Phase Dream, Topology &amp; Darwinian Skills (`D17`)
- **Waking Simplicial Coherence ($g_{\text{topo}}$):** Zero-I/O `u128` active-subgraph flag complex computes exact $\mathbb{F}_2$ $(\beta_0, \beta_1)$ homology and boosts causal sinks (`1.35×`) &amp; source-apexes (`1.25×`) even in ~23 MB Nano tier.
- **Sleep Cavity Contraction &amp; Evolution:** `dream_run` replays episodes, fits `StiefelBridge` docks, synthesizes self-terminating `Schematic` source-cones &amp; opposite-pole REM chords over unconed topological cavities, crowns **95% Wilson LB** `skill_champion`s, prunes simplex-shielded spines (`3.5d` vs. `10.5d`) &amp; `<= 0.40` maximal 1-simplex weeds, and runs adaptive $\eta_{\text{rem}} \in [1.0, 1.8]$ 3-hop REM rollouts.

</td>
</tr>
<tr>
<td valign="top">

### 🔭 Lucida Dual-Observatory, `"Ask Cortex"` &amp; `Striatum-TRM` (`D20`, `D21`)
Inspect the night-sky memory atlas, live 2-hop spreading traces, apical bursts, topological cavities, FSRS risk curves, and dream reports — or open the collapsible **`"Ask Cortex"`** console drawer (`POST /api/chat` SSE, `ASK · READ-ONLY` vs. `COMMAND · R/W` w/ `[Confirm]/[Cancel]` guardrails &amp; clickable citation chips) powered 100% offline by **`Wernicke-1.5M` (`254 µs`) → opt-in `Striatum-TRM` (`2.09 ms`, `97.82%` `DirectPlan` / `1.99 ms` prose bailout) → `Broca-32M`** (`cerebro-mcp --profile=slm` exposes the same 3-verb `cerebro_ask`/`cerebro_save`/`cerebro_act` relay to edge SLMs).

</td>
<td valign="top">

### 🌀 Spinor-Cybernetics, Streaming Soma &amp; 9-Format Ingest (`D21`)
Opt-in bounded product-sphere $(S^2)^C$ `W8A8` SIMD (`s_a = 1/127`, `+11.09%` over `RMSNorm` on fixed-127 quantization), $\tilde{S}^{383}$ `BAOAB` spin-glass contradiction repulsion, $SO(4)$ causal episode precession, and **`518.9 KiB` `mts-spinor-v1`** (`75.8 µs/tick`, `0.9891` real MuJoCo `bdx-blue-01` teacher cosine, Two-Key L5 BTSP) layer onto SQL-compiled `VisibilityScope`, `1536d` Platonic `search_vision`, reversible **9-format `ingest_file`**, and an append-only `audit_log`.

</td>
</tr>
</table>

---

## 60-Second Quick Start

```bash
# 1. Clone & build the release binaries (100% pure Rust, zero C++ ML runtime needed)
git clone https://github.com/buckster123/CerebroCortex-RS.git
cd CerebroCortex-RS
cargo build --release --locked

# Optional GPU backends (Radeon/Intel/Apple Vulkan UMA or NVIDIA CUDA / Blackwell sm_120):
# cargo build --release --locked -p cerebro-mcp --features vulkan
# cargo build --release --locked -p cerebro-mcp --features cuda

# Optional: install cerebro-mcp, cerebro-api, cerebro, and cerebro-ui into ~/.local/bin/
./scripts/install-local.sh --with-ui
```

### Wire into Google Antigravity (`agy`), Gemini CLI, or any MCP host

Add `cerebro-cortex` to `~/.gemini/config/mcp_config.json` (or your MCP client config):

```json
{
  "mcpServers": {
    "cerebro-cortex": {
      "command": "/path/to/CerebroCortex-RS/target/release/cerebro-mcp",
      "env": {
        "CEREBRO_DATA_DIR": "/path/to/brain-data",
        "CEREBRO_MODEL_DIR": "/path/to/cerebro-models",
        "CEREBRO_VISION_MODE": "platonic",
        "GEMINI_API_KEY": "optional-for-llm-dream-phases"
      }
    }
  }
}
```

- **First write** discovers local `$HF_HOME` / `CEREBRO_MODEL_DIR` weights or downloads `BAAI/bge-small-en-v1.5` (or official Platonic encoders from [`buckmazzta/cerebro-models`](https://huggingface.co/buckmazzta/cerebro-models)) over `rustls-tls` into `~/.cache/cerebro-models/`. To mirror the full omni-modal Platonic + Stiefel `v4` suite offline in one shot:
  ```bash
  hf download buckmazzta/cerebro-models --local-dir ~/.cache/cerebro-models
  ```
  Set `CEREBRO_EMBED_MODEL=""` for instant ~23 MB keyword + spreading-activation + flag-complex topology Nano mode.
- **Launch the Lucida Web Observatory:**
  ```bash
  CEREBRO_DATA_DIR=/path/to/brain-data ./target/release/cerebro-api
  # Open http://127.0.0.1:8765
  ```

> [!TIP]
> **Drop-in Python &amp; Legacy `vec0` Migration:** Point `CEREBRO_DATA_DIR` at an existing Python [`CerebroCortex`](https://github.com/buckster123/CerebroCortex) or pre-`v1.4` database directory and start the binary. Legacy schemas (`version < 100`), legacy `sqlite-vec` (`vec0`) shadow tables (rescued &amp; evicted to pure-Rust `memories_ann` in `133 ms`), and `v3` vision bridges migrate automatically in place. Run `./scripts/backup-cerebro.sh --tag pre-upgrade` anytime for a verified `zstd` WAL-safe backup capsule.

---

## Architecture & Surfaces

Nine workspace crates + embedded `ui-web/` sharing a single SQLite WAL file (`PRAGMA data_version` keeps `petgraph`, lock-free `RabitqIndex`, `SpinalBus`, and `jepa_models` synchronized across concurrent processes):

| Surface / Crate | Binary / Path | Role |
| :--- | :--- | :--- |
| **MCP Server** | `cerebro-mcp` (`crates/cerebro-mcp`) | 67-tool (`--profile=full`) &amp; 3-verb (`--profile=slm`) newline-delimited JSON-RPC 2.0 (`"2024-11-05"`) stdio server (`13 MiB` stripped) for `agy`, Gemini CLI, [`Axon-RS`](https://github.com/buckster123/Axon-RS), and [`ApexOS-RS`](https://github.com/buckster123/ApexOS-RS) `agentd` |
| **REST + Lucida Web** | `cerebro-api` (`crates/cerebro-api` + `ui-web/`) | `axum` 0.8 HTTP/SSE server (`127.0.0.1:8765`, `/api/relay`, `/api/chat`, `11 MiB` stripped) + embedded 5-lens Canvas2D observatory &amp; `"Ask Cortex"` console |
| **Terminal &amp; Robotics CLI** | `cerebro` (`crates/cerebro-cli`) | `clap` CLI (`12 MiB` stripped — `remember`, `recall`, `stats`, `dream`, `procedure`, `session`, `agents`, `backfill`, `spinal-mpc`, `spinal-bake-shards`) |
| **Native Observatory** | `cerebro-ui` (`ui-slint/`) | Isolated desktop Slint mirror of Lucida (never linked by MIT core crates) |
| **Organ Foundry** | `cerebro-foundry` (`crates/cerebro-foundry`) | Isolated 100%-Rust training engine (never linked by `cerebro-{mcp,api,cli}`; tape-free VJP + dual `forward_jvp`, `Muon + AdamW`, `S3R-EC`, `cubek-matmul` GPU GEMMs &amp; 5 organ trainers, `D24`–`D25`) |
| **Cognitive Core** | `cerebro` (`crates/cerebro`) | 100% MIT library — ACT-R/FSRS/spreading/spin-glass/L5 math, 9 engines, `ops/` `38/17/12` firewall, `relay/`, `robotics/` (`/dev/shm` `SpinalShm` MPC + dendritic BTSP), `jepa/`, `topology/`, SQLite/`memories_ann`/`petgraph`, `infer_hub`, `llm.rs`, `vision`, 9-format `ingest` |
| **Lock-Free ANN** | `cerebro-ann` (`crates/cerebro-ann`) | Pure-Rust centered cone-axis `RaBitQ` (`[u64; 6]` `POPCNT` + $\tau_k$) + `Separated Q8_0` SIMD rerank (`0.9960` R@10, `0` steady-state allocs, zero `sqlite-vec` C, `D23`) |
| **Spinal Reflex Bus** | `cerebro-spinal` (`crates/cerebro-spinal`) | Zero-crate lock-free bus — `CachePadded`, `TripleBuffer`, 4-slot `AtomicPodCell`, `SpscRing` WAL coalescer, `3.73 µs` L2-resident `HotHazardSlab` &amp; `64 KiB` `/dev/shm` seqlock `SpinalShm` (`D23`, `D25`) |
| **Inference Substrate** | `cerebro-infer` (`crates/cerebro-infer`) | 100% MIT zero-C++ runtime (`Separated Q8_0` `mmap`, $(S^2)^C$ `W8A8` `AVX512_VNNI`/`AVX2`/`NEON`, opt-in `CubeCL` Vulkan UMA &amp; CUDA, `BgeSmall`, `BertJepa`, `ClipVitB32`, `VlJepa`, `AudioJepa`, `MtsJepa`, `MtsSpinor`, `Wernicke`, `StriatumTrm`, `BrocaFid`, `PulvinarSlots`, `CerebellumMeanFlow`, `PurkinjeWorldModel`) |

```mermaid
flowchart TB
    subgraph Surfaces["Execution Surfaces"]
        MCP["cerebro-mcp<br/>67-Tool Stdio MCP"]
        API["cerebro-api :8765<br/>REST · SSE · Lucida Web"]
        CLI["cerebro<br/>Terminal CLI"]
        UI["cerebro-ui<br/>Native Slint Mirror"]
    end

    subgraph Infer["crates/cerebro-infer (Zero-C++ Q8_0 & W8A8 SIMD / Vulkan / CUDA)"]
        ENC["9 Sub-Cortical Neural Organs<br/>BGE / Platonic BERT · CLIP · Audio/MTS-JEPA · Wernicke · Striatum-TRM · Broca · MTS-Spinor · Pulvinar · Cerebellum-MF · Purkinje-WM"]
    end

    subgraph Core["crates/cerebro + cerebro-spinal (Pure-Rust Cognitive, Spinal & Robotics Core)"]
        CTX["CerebroCortex Coordinator<br/>Per-Agent Working Trajectory (W=4) · SpinalBus (3.73 µs HotHazardSlab + /dev/shm SpinalShm)"]
        BOOT["cognitive_bootstrap<br/>L5 IT/PT Budget Router · 0.62 Foreign Floor"]
        subgraph Engines["9 Brain-Region Engines"]
            E1["Thalamus (Gate + BTSP) · Amygdala (Emotion) · Temporal (Concepts)"]
            E2["Hippocampus (Episodes) · Association (Graph) · Cerebellum (Procedures + RPE)"]
            E3["Prefrontal (Ranking + Intentions) · Neocortex (Schemas) · Dream (8 Phases)"]
        end
        JEPA["Micro-JEPA & Platonic Hub (jepa/)<br/>associative_v1 · cerebellum_v1 · Stiefel v4 + Sinkhorn Bridges"]
        TOPO["Layer-5 & Simplicial Topology<br/>Apical-Basal g_L5 · AutoDensity u128 Flag-Complex g_topo & Cavity Scanner"]
        MM["Robotics MPC & Streaming LLM<br/>2.30 ms SubcorticalRoboticsEngine (16-Tick Dendritic BTSP) · Gemini SSE · 9-Format Ingest"]
    end

    subgraph Storage["Single-File Storage Coordinator"]
        SQ[("SQLite WAL (cerebro.db)<br/>memories · memories_ann · links · jepa_models · procedure_outcomes · audit_log")]
        VEC["cerebro-ann (RaBitQ + Separated Q8_0)<br/>0 SQLite Locks + Phrase/Unigram FTS5 BM25"]
        GR["petgraph<br/>Rebuildable In-Memory Graph"]
    end

    MCP & API & CLI --> CTX
    UI --> API
    CTX --> ENC & BOOT & Engines & JEPA & TOPO & MM
    CTX --> Storage
    VEC & GR --> SQ
```

---

## Cognitive, Micro-JEPA, Layer-5 & Platonic Pipeline

### 1. Omni-Modal Encoding (`remember` / `ingest_file`) — Stiefel Docking, Predictive Surprise & BTSP
1. **Thalamus, Amygdala & Temporal:** Validates bounds (`10 B – 64 KiB`), deduplicates exact matches, scores emotional valence/arousal, and extracts concepts & bigrams.
2. **Lock-Free 5-Column Encoding & Stiefel Hub Docking (`D18`, `D19`, `D23`):** Encodes text (`BgeSmallEncoder` / Matryoshka `BertJepaEncoder`), images/bursts (`1536d` unit-RMS `[CLS ; mean_patch]` $\to$ `vision_bridge_v1`), `16 kHz` `.wav` audio (`AudioJepaEncoder` $\to$ `audio_bridge_v1`), or `RevIN` / `mts-spinor-v1.2` somatic telemetry (`soma_bridge_v1`) outside the storage lock into the unified lock-free `memories_ann` (`RaBitQ + Separated Q8_0`) cosine hub, then scores trajectory prediction error (`associative_v1`).
3. **Behavioral Time-Scale Synaptic Plasticity (`L3`, `P3`, `M3`):** When an auto-salience write hits high surprise ($z \ge 2.5$) + high arousal ($\ge 0.65$) — or an acute somatic telemetry / closed-loop robotics hazard (credited via the 16-tick dendritic BTSP eligibility ring) — a trial-1 **BTSP plateau potential** promotes the memory straight to `LongTerm` with `3.5×` FSRS stability (`[7.0, 365.0]` days, `metadata.l5_plasticity = "btsp_plateau"`) and arms `HotHazardSlab` (`3.73 µs`).

### 2. Retrieval (`recall`) — Phantom Hop, Apical-Basal Coincidence & Simplicial Coherence

```mermaid
flowchart LR
    Q(["Query + Scope"]) --> CA["Channel A<br/>RaBitQ + Q8_0 ANN + FTS5 RRF"]
    Q --> CB["Channel B (J2)<br/>associative_v1 Phantom Hop<br/>γ_mat-discounted"]
    CA & CB --> SPR["2-Hop Spreading Activation<br/>≥0.05 seed guard · scope-closed"]
    SPR --> BAS["Basal Feed-Forward Score<br/>S_base (vec · ACT-R · FSRS · salience)"]
    BAS --> L5G["Layer-5 Apical Coincidence (L1)<br/>Trajectory + Open Goals → g_L5"]
    L5G --> TOPOG["Flag-Complex Topology (T2)<br/>u128 (β0, β1) Coherence → g_topo"]
    TOPOG --> TOP["Top-k Rehearsal + Waking Spine LTP (L2)<br/>Direct & 2-Hop-Assist Graduation"]
```

- **Anti-Hallucination Basal Gate (`L0`/`L1`):** Top-down apical tuft context ($A_{\text{traj}}$ working trajectory + $A_{\text{goal}}$ open `Prospective` goals) **cannot ignite noise on its own**. Below `basal_floor = 0.18`, $g_{\text{L5}} = 1.0$ identically; above it, aligned candidates burst smoothly (`RecallTrace.apical_bursts`).
- **Waking Simplicial Coherence (`T2`):** Projects up to `128` active recalled vertices onto a zero-I/O `u128` directed flag complex (`!Affective && !Contradicts`, `WAKING_SEMANTIC_MIN_RAW_WEIGHT = 0.50`), computes exact $\mathbb{F}_2$ $(\beta_0, \beta_1)$ homology (`RecallTrace.topology`), and boosts higher-order ($d_{\max} \ge 2$) causal sinks (`1.35×`) and source-apexes (`1.25×`).
- **Two-Stage Dendritic Spine Maturation (`L2`, `T3`):** Tentative REM bridges enter as *nascent spines* (`weight <= 0.35`, `traversal_count == 0`, `last_traversed != None`). Nearby 2-hop BFS splash leaves non-`top-k` spines untouched so unshielded maximal 1-simplices expire after `3.5` days (vs. `10.5` days when triangle-shielded) unless a direct or 2-hop-assist `top-k` retrieval graduates them via waking LTP (`l5_spine_ltp`).

<details>
<summary><b>Exact Mathematical Contracts (ACT-R, FSRS, Micro-JEPA, Layer-5, Topology, Stiefel Procrustes)</b></summary>

- **Basal Recall Score (`activation/mod.rs`):**
  $$S_{\text{base}} = 0.35 \cdot s_{\text{vec}} + 0.30 \cdot \sigma\!\left(\frac{B(t) + A_{\text{spread}} - \tau}{0.4}\right) + 0.20 \cdot \left(1 + \frac{t}{9S}\right)^{-1} + 0.15 \cdot \text{salience}$$
  where $B(t) = \ln\!\left(\sum_{k=1}^{\le 50} t_k^{-0.5}\right)$ (`ACT-R`) and $S \in [0.1, 365.0]$ days (`FSRS`).
- **Layer-5 Apical-Basal Coincidence & Simplicial Coherence (`activation/l5.rs`, `topology/complex.rs`):**
  $$g_{\text{L5}}(S_{\text{base}}, c_{\text{apical}}) = \begin{cases} 1.0 & \text{if } S_{\text{base}} \le 0.18 \text{ or } c_{\text{apical}} \le 0 \\ 1.0 + \lambda_{\text{burst}} \cdot \operatorname{clamp}\!\left(\frac{S_{\text{base}} - 0.18}{0.27}, 0, 1\right) \cdot c_{\text{apical}} & \text{otherwise} \end{cases}$$
  Candidates sort by unclamped $S_{\text{base}} \cdot g_{\text{L5}} \cdot g_{\text{topo}}$ and clamp to $[0.0, 1.0]$ on the wire.
- **Closed-Form Stiefel Orthogonal Procrustes + Sinkhorn OT (`jepa/procrustes.rs`, `jepa/sinkhorn.rs`, `D19`):**
  - Cone-centered paired representations $\tilde{Z}_{\text{mod}} = \operatorname{norm}(Z_{\text{mod}} - \mu_{\text{in}})$ and $\tilde{Z}_{\text{hub}} = \operatorname{norm}(Z_{\text{hub}} - \mu_{\text{out}})$ align via pure-Rust tall `f64` One-Sided Jacobi Thin SVD:
    $$Q^\star = \arg\min_{Q \in \mathcal{V}_d(\mathbb{R}^D)} \|\tilde{Z}_{\text{mod}} Q - \tilde{Z}_{\text{hub}}\|_F^2, \qquad Q^\top Q = I_d, \qquad \sigma = \sqrt{\max(\bar{c}, 0.05)^{-2} - 1}$$
  - Unpaired drift refines via 25-step log-domain Sinkhorn optimal transport ($\varepsilon = 0.05$) over the transport plan $P^\star = \operatorname{Sinkhorn}(\tilde{Z}_{\text{mod}} Q_0 \tilde{Z}_{\text{hub}}^\top / \varepsilon)$ followed by weighted Stiefel projection (`CJEP` `arch_version = 4`).
- **Micro-JEPA & Epps–Pulley `SIGReg` (`jepa/mlp.rs`, `jepa/sigreg.rs`, `jepa/cerebellum_mlp.rs`):**
  - `associative_v1`: 2-layer residual MLP (`384 + 16 cond → 512 → K=3` gated skip heads $\tilde{y}_k = s_x + \alpha_k v_k$), trained with max-logit symmetric InfoNCE ($\tau = 0.07$), Boltzmann Soft-WTA ($\tau_{\text{wta}} = 0.08$), diversity margin $m_{\text{div}} = 0.85$, and 17-point Epps–Pulley characteristic-function `SIGReg` isotropic Gaussian regularization.
  - `cerebellum_v1`: action-conditioned MLP (`[s_ctx; s_proc] 768 → 128 → 1`) trained via numerically stable BCE-with-logits over `procedure_outcomes`; drives signed procedural RPE $\delta_{\text{rpe}} = \text{actual} - \hat{p}_{\text{win}}$ (`±0.65` thresholds).

</details>

---

## 8-Phase Dream Consolidation & Skill Evolution

`dream_run` executes in a strict consolidation-to-selection sequence (`skill_competition` runs immediately before `pruning` so newly-dominated rivals at the `0.25` salience floor can be retired in the same cycle):

```mermaid
flowchart LR
    P1["① SWS Replay<br/>Episodes + JEPA + Stiefel"] --> P2["② Pattern Extraction<br/>LLM + 0.86 Rediscovery"]
    P2 --> P3["③ Schema Formation<br/>Episodes + Skills + Cavities"]
    P3 --> P4["④ Variation<br/>LLM Mutate + Merge"]
    P4 --> P5["⑤ Emotional Reproc.<br/>Algorithmic"]
    P5 --> P6["⑥ Skill Competition<br/>Wilson LB + cerebellum_v1"]
    P6 --> P7["⑦ Pruning<br/>Simplex-Shielded Spines"]
    P7 --> P8["⑧ REM Recombination<br/>Cavity Chords + 3-Hop JEPA"]
```

| Exec # | Phase | Mode | Core Role |
| :---: | :--- | :--- | :--- |
| **1** | `sws_replay` | Algorithmic | Replays unconsolidated episodes (`episodes.consolidated` watermark), strengthens temporal links, trains `associative_v1`, fits closed-form Stiefel + Sinkhorn `vision_bridge_v1` (`D19`), and calibrates surprise $(\mu_e, \sigma_e^2)$ |
| **2** | `pattern_extraction` | LLM | Clusters topical memories into reusable `Procedural` memories (`≥ 0.86` cosine reinforces existing procedures with `DerivedFrom` cone links) |
| **3** | `schema_formation` | LLM | Abstracts episodic sequences into `Schematic` principles, distills winning procedure clusters into `skill` schemas, and synthesizes self-terminating `Schematic` source-cones over unconed topological cavities (`cavity_schemas_formed`) |
| **4** | `variation` | LLM | Refines underperforming procedures (`dream_mutated`) and merges strong same-niche pairs (`dream_merged`) |
| **5** | `emotional_reprocessing` | Algorithmic | Re-evaluates valence/arousal markers across recent episodic memories |
| **6** | `skill_competition` | Algorithmic | Ranks same-niche procedures by **95% Wilson lower bound** (`skill_champion` vs. demotion) and trains `cerebellum_v1` on `procedure_outcomes` |
| **7** | `pruning` | Algorithmic | Soft-deletes stale isolated `Sensory` rows, `prune_candidate` procedures, simplex-shielded expired nascent spines (`3.5d` maximal 1-simplex vs. `10.5d` triangle-shielded), and stale `<= 0.40` `Semantic` maximal 1-simplex weeds (`D5` owner-guarded) |
| **8** | `rem_recombination` | Algorithmic + LLM | Closes opposite-pole topological cavities (`cavity_chords_minted`) and runs 2/3-hop ($\eta_{\text{rem}} \in [1.0, 1.8]$) Micro-JEPA latent rollouts to mint tentative `0.24..0.28` nascent bridges offline, plus LLM synthesis when configured |

---

## Live Field Telemetry & Platonic Foundry Ledger

We track how `cerebro-infer`, the 5-column Platonic Stiefel bridges, Micro-JEPA predictors, Layer-5 plasticity, and flag-complex topology behave across real hardware and live production brains. Run `./scripts/telemetry-snapshot.sh` anytime to print a fresh Markdown row from your active brain (or `--write-site` to refresh [`site/telemetry.json`](site/telemetry.json) for GitHub Pages).

### 1. Engine, Inference & Cross-Hardware Parity

| Benchmark / Footprint | Hardware | Result | Notes |
| :--- | :--- | :--- | :--- |
| `BgeSmallEncoder` (`Q8_0`, `seq=32`, 12L BERT) | Ryzen AI 5 340 (Zen 5 `AVX512_VNNI`, 1 thread) | **`12.24 ms`** | **`0.999846` median ONNX parity** (`1.000000` in `F32`; `45.78 MiB` `.q8.safetensors`) |
| `ClipVitB32Encoder` (`Q8_0` vision + `1536d` Platonic tap) | Ryzen AI 5 340 (Zen 5 `AVX512_VNNI`, 1 thread) | **`65.65 ms`** | **`0.99981` `512d` &amp; `0.99900` patch parity** (`184.1 MiB` dual-tower `mmap`) |
| `CubeCL` Vulkan UMA (`Q8_0` / `F32` / E2E transformer) | AMD Radeon 840M (`RADV KRACKAN1`, `20 GiB` UMA) | **`cos = 1.000000`** | Opt-in `--features vulkan`, `llvmpipe`-guarded `4-CU` `DispatchPolicy` |
| `CubeCL` NVIDIA Blackwell CUDA (`Q8_0` PTX vs. CPU SIMD) | `2× NVIDIA GeForce RTX 5090` (`sm_120`, CUDA 13.5) | **`cos = 0.999997`** | `109M` (`0.999917` on `33M`; **`1.00000000`** on `Audio-JEPA` &amp; `MTS-JEPA`) |
| `associative_v1` / `cerebellum_v1` forward | Ryzen AI 5 340 (CPU, 1 thread) | **`736.6 µs` / `57.9 µs`** | Criterion pure-Rust `f32` (`$0` API, `3.57 s` full `1,024`-pair SWS train) |
| Stripped binary size (`cerebro-mcp` / `cerebro-api`) | Linux `x86_64` (`LTO=thin`, zero ONNX/OpenSSL) | **`13 MiB` / `11 MiB`** | **`-66%` to `-69%`** vs. legacy `38 MiB` `ort-sys` build |
| Nano Tier idle footprint (`CEREBRO_EMBED_MODEL=""`) | ARM64 Pi Zero 2W / Pi 5 / x86_64 | **`~23 MB RSS`** | FTS5 BM25 + 2-hop spreading + flag-complex topology (`D17`) |

### 2. Platonic 5-Column & Stiefel Procrustes Empirical Benchmarks (`2× RTX 5090` Foundry, `$1.16` Total Compute)

| Evaluation / Cross-Modal Bridge (`CJEP` `v4`) | Dataset / Corpus | Empirical Result | Geometric & Operational Significance |
| :--- | :--- | :--- | :--- |
| **Matryoshka Spectral Coordinate Ordering (`384d ⊂ 768d`)** | `144,802` Rust code + COCO Good-View tuples | **`99.07%` variance** | Top-`384` PCA-ordered coordinates capture `99.07%` of `Platonic-109M` `768d` energy |
| **Stiefel Tier Dock (`Q_tier_384_to_768.cjep`)** | `25,000` paired `33M ↔ 109M` vectors (`1k` val) | **`99.6%` `R@1` / `100.0%` `R@5`** | `heldout_cos = 0.99995`, $\sigma = 0.0095$, $\|Q^\top Q - I\|_F = 6.8 \times 10^{-7}$ |
| **Zero-Bridge Edge ↔ Workstation Mesh (`33M ↔ 109M[0..384]`)** | `200`-way cross-tier `.q8.safetensors` recall | **`97.0%` `R@1` / `100.0%` `R@5`** | Cone-centering + Stiefel rotation folded directly into `encoder.out_proj.{weight,bias}` (`0.99986` Q8 parity) |
| **Vision → Text (`CLIP 1536d [CLS ; mean_patch]`)** | `COCO val2017` (`5,000` real photos, `1k`-way) | **`50.1%` `R@1` / `81.1%` `R@5`** | **`+7.6%` `R@1`** over `bge-small` (`42.5%`); `Platonic-33M` hits **`49.3%` `R@1`** (`cos = 0.875`) |
| **Acoustic & Somatic Columns (`Audio-JEPA` & `MTS-JEPA`)** | `2,000` `ESC-50` `.wav` + `12,000` `RevIN` `MTS` | **`15.0%` `R@5` · `cos = 0.0288`** | `3.9 MiB` / `3.8 MiB` `Q8_0` ViTs; near-orthogonal somatic hazard separation (`0.0288` cos) triggers `L3` BTSP |

### 3. Onboard `Wernicke-1.5M` + `Broca-32M` Language Center Benchmarks (`2× RTX 5090` Foundry, `$0.75` Total Compute, `D20`)

| Language Center Model (`Separated Q8_0`) | Held-Out Benchmark (Compiled Rust `Avx512Vnni`) | Empirical Result | Mean CPU Latency &amp; Footprint |
| :--- | :--- | :--- | :--- |
| **`wernicke-v1` UTF-8 Bilinear Span Pointers** | `2,310` leak-free held-out 67-tool utterances (4 slots) | **`99.50%` exact match** | **`253.7 µs`** · `3.67 MiB` `Q8_0` |
| **`wernicke-v1` Reflex Router &amp; Escalation** | 8 intent families / 72 opcodes / Broca escalation | **`98.48%` esc · `91.17%` fam · `81.56%` op** | Zero duplicate BGE pass (`encode_tokens_and_cls`) |
| **`broca-32m-v1` `<BOS_PLAN>` Bytecode (`PlanFsm`)** | `809` held-out single + compound trajectories (all 67 tools) | **`100.0%` valid · `88.13%` op1 · `84.80%` chain** | **`37.44 ms`** · `48.14 MiB` tied `Q8_0` |
| **`broca-32m-v1` `<BOS_CHAT>` Grounded FiD QA** | `500` held-out SQuAD v2 / Rust / telemetry multi-passage rows | **`84.69%` `<ABSTAIN_NO_MATCH>` · `75.37%` grounded** | **`57.09 ms`** · pre-projected Cross-KV + 2-slot `BrocaArena` |

### 4. Opt-In Spinor-Cybernetics & `Striatum-TRM` Sub-Cortex Benchmarks (`D21`, `v1.2.0-d21-spinor-trm`)

| Spinor-Cybernetics Organ (`Separated Q8_0`) | Controlled A/B or Held-Out Benchmark | Empirical Result | Bare-Metal Latency &amp; Footprint |
| :--- | :--- | :--- | :--- |
| **`striatum-trm-v1` `(S^2)^{128}` Glial vs. `RMSNorm` A/B** | `231,562` train / `4,310` eval rows, fixed-`1/127` `W8A8` SIMD | **`70.77%` vs. `59.68%` (`+11.09%`, `+18.65%` FiD)** | **`-0.12%` `ΔQ8`** (`s2_glial`) vs. `+2.67%` drop (`rmsnorm`) |
| **`striatum-trm-v1` Mode-A `DirectPlan` Cascade** | Selective offload @ $\tau_{C,0.25} = 0.84$ (`2,310` Mode-A eval) | **`97.82%` precision (`672/687`) · `42.6%` elig. cov.** | **`2.09 ms` p50** (`2.19×` faster full turn; `2.52 MiB` `Q8_0`) |
| **`striatum-trm-v1` `NeedsBrocaProse` Fast-Bailout** | `seg == 0` decisive prose exit (`695` `NeedsBrocaProse` rows) | **`1.22` mean segs · `0` `DirectPlan` loss** | **`1.99 ms` p50** (`2.43 ms` mean, down from `~5.8 ms`) |
| **`striatum-trm-v1` Mode-B FiD Gate** | `<ABSTAIN>` precision / `SupportFilter` 100%-cite-recall (`2k` eval) | **`100.00%` (`12/12`) · `99.44%` (`1,591/1,600`)** | Zero false abstentions on answerable queries |
| **`mts-spinor-v1` Streaming Somatic Organ** | Real MuJoCo `bdx-blue-01` (`n=22`) / `5×` uniform shock | **`cos = 0.9891` · `max z_glial = 52.21`** | **`75.8 µs/tick`** (`13.2 kHz` `Avx512Vnni`, `106.3 µs` `Avx2`, `518.9 KiB`) |

### 5. Zero-C `RaBitQ`/`SpinalBus`, Pure-Rust Foundry & Closed-Loop Robotics (`D23`–`D25`, `v1.4.0`)

| `v1.4.0` Subsystem / Organ (`$0.00` Local Compute, `0` Python) | Benchmark / Hardware Backend | Empirical Result | Bare-Metal Latency &amp; Footprint |
| :--- | :--- | :--- | :--- |
| **`cerebro-ann` Centered Cone-Axis `RaBitQ + Q8_0`** | `10,000 × 384d` anisotropic cone (`D5` bitmask-fused) | **`0.9960` Recall@10** (`max Δcos = 0.00096`) | **`49.4 µs` @ 2k / `180.2 µs` @ 10k** (`0` allocs, `0` SQLite locks) |
| **`cerebro-spinal` `HotHazardSlab` &amp; `/dev/shm` `SpinalShm`** | `512 × 384` L2 `Q8_0` reflex probe + `64 KiB` 64-bit seqlock | **`140` live primed reflexes** (`0` torn reads) | **`3.87 µs` probe · `1.13 µs` `/dev/shm` IPC** |
| **`cerebro-foundry` Self-Hosted Pure-Rust Trainer** | 4-pt $O(h^4)$ `FP64` VJP/JVP + Radeon 840M `cubek-matmul` `Muon` | **`7.80e-5` max grad err · `5.96e-7` GPU parity · `99.9%` `S3R-EC`** | **`mts-spinor-v1.2`: `93.33%` `R@1`** (`+2.50 pp` vs PyTorch) &amp; **`1.0000` `AUROC`** |
| **`Pulvinar-Slots` + `Cerebellum-MF` (`NFE=1`) + `Purkinje-WM`** | `Exp F` Part 1: `120` held-out `200 Hz` MuJoCo `bdx-blue-01` eps | **`70.0%` survival** (vs `50.0%` open-loop / `27.5%` reactive PD); **`4.67×` shove**; **`0.0 ms` stall unload (`-63.9%` $\Delta T$)** | **`2.30 ms` p50 full tick** (`420.7 µs` + `614.0 µs` + `1.81 ms`, `10.92 MiB` total) |
| **16-Tick Dendritic Layer-5 BTSP Eligibility Ring** | `Exp F` Part 2: `10` paired crimson-patch hazard trials (`0` grad) | **`10/10` (`100%`) Episode-2 pre-contact `HAZARD_VETO` &amp; survival** | **`2.89 cm` pre-contact margin** (`0.9958` `HotHazardSlab` cos) |

### 6. Rolling Colony Brain Field Log (`FORGE` Workstation Brain)

> **Target Calibration Bands (`D16`, `D17`, `D19`):** REM spine graduation in **`5%–25%`** · BTSP flashbulb write sparsity **`< 5%`** · `associative_v1` maturity unlocked at **`step_count ≥ 64`** · Stiefel orthogonality error **`< 1e-5`**.

| Date (UTC) | Milestone | Memories / Links | `associative_v1` Steps | InfoNCE Loss | Surprise ($\mu_e \pm \sigma_e$) | L5 Spines (Nascent / LTP) | BTSP / RPE Alerts | Field Observation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `2026-12-21` | Day-0 Cycle 1 (Cold Boot) | `1,356` / `18,819` | `48` | `2.062` / `2.062` | `0.657 ± 0.071` | `0` / `0` | `0` / `0` | First `1,024`-pair harvest + 3 consolidated episodes (`3.68 s` CPU) |
| `2026-12-21` | Day-0 Cycle 2 (`≥ 64` Mature) | `1,356` / `18,819` | **`96`** | **`1.630`** / **`1.932`** | `0.667 ± 0.068` | `0` / `0` | `0` / `0` | **`-20.9%` batch loss**; crossed `64`-step maturity gate; $\eta_{\text{rem}} = 1.29$ minted `0` spurious bridges |
| `2026-12-25` | Phase G 5-Column Platonic Hub &amp; Foundry (`D19`) | **`1,487` / `20,417`** | `48` | `2.251` (EMA) | `0.742 ± 0.062` | **`13` / `0`** | **`2` / `0`** | Spain `2× RTX 5090` Foundry (`$1.16`): `99.07%` Matryoshka-384, `97.0%` zero-bridge `33M↔109M` `R@1`, `50.1%` COCO `R@1`, **3 Stiefel `v4` columns live**, **`296,663` 4-simplices**, **`7` `Schematic` cones**, `13` nascent spines, `2` BTSP (`0.13%` sparsity) |
| `2026-12-26` | Phase H `Wernicke-1.5M` + `Broca-32M` Language Center (`D20`) | **`1,500+` / `20,600+`** | `48` | `2.251` (EMA) | `0.742 ± 0.062` | **`13` / `0`** | **`2` / `0`** | Norway `2× RTX 5090` Foundry (**`$0.75`**): `151.1k` Phase-1 FiD + `82.8k` Rust-`PlanFsm`-verified Phase-2 rows; **`99.50%` span exact** (`253.7 µs`), **`100.0%` FSM valid / `88.13%` 67-tool op1 / `84.80%` chain** (`37.4 ms`), **`84.69%` `<ABSTAIN>` recall** (`57.1 ms`), live on `buckmazzta/cerebro-models` |
| `2026-12-28` | Phase I Spinor-Cybernetics &amp; `Striatum-TRM` (`D21`) | **`1,577` / `21,449`** | `48` | `2.251` (EMA) | `0.742 ± 0.062` | **`13` / `0`** | **`23` / `0`** | Colab `T4` `231.6k`-row A/B (`s2_glial` **`+11.09%`** over `rmsnorm` on fixed-127 `W8A8`) + `$0` Ryzen `mts-spinor-v1` distillation (**`0.9891`** MuJoCo `bdx-blue-01` cos, **`75.8 µs/tick`**); **`2.09 ms` p50 `97.82%`** `DirectPlan` offload, **`1.99 ms` p50** prose bailout, **`299,556` 4-simplices**, **`12` `Schematic` cones**, live on `buckmazzta/cerebro-models` `v1.2.0-d21-spinor-trm` |
| `2026-12-31` | **Phases K–M Zero-C `RaBitQ`, Pure-Rust Foundry &amp; Robotics (`D23`–`D25`, `v1.4.0`)** | **`1,590` / `21,583`** | **`48`** | `2.251` (EMA) | `0.742 ± 0.062` | **`13` / `0`** | **`23` / `0`** | `sqlite-vec` C evicted (`133 ms` migration $\to$ `RaBitQ` `0.9960` R@10, `140` `HotHazardSlab` reflexes @ `3.87 µs`); 100%-Rust `cerebro-foundry` (`mts-spinor-v1.2` **`93.33%` R@1**); live `200 Hz` `/dev/shm` `Exp F` (**`2.30 ms` p50**, **`70.0%` survival**, **`10/10` Trial-1 dendritic BTSP** @ `2.89 cm`), 21-page paper `v2` &amp; `buckmazzta/cerebro-models` `v1.4.0-d25-subcortical-robotics` |

---

## 67-Tool MCP Surface

All **67 tools** ship fully implemented over newline-delimited JSON-RPC 2.0 (`"2024-11-05"`), compatible out of the box with Google Antigravity (`agy` `server/discover` → `initialize` handshake), Gemini CLI, Claude Code, Cursor, and [`ApexOS-RS`](https://github.com/buckster123/ApexOS-RS) `agentd`.

<details>
<summary><b>Expand all 67 MCP tools by category</b></summary>

| Category | Count | Tools |
| :--- | :---: | :--- |
| **Core Memory** | 7 | `remember` · `memory_store` · `recall` · `memory_search` · `get_memory` · `update_memory` · `delete_memory` |
| **Association &amp; Graph** | 5 | `associate` · `memory_neighbors` · `common_neighbors` · `find_path` · `check_near_duplicates` |
| **Session &amp; Threads** | 5 | `session_save` · `session_recall` · `get_thread_memories` · `list_threads` · `prune_thread` |
| **Episodic Sequences** | 6 | `episode_start` · `episode_add_step` · `episode_end` · `get_episode` · `get_episode_memories` · `list_episodes` |
| **Dream Engine** | 2 | `dream_run` · `dream_status` |
| **Prospective (Goals)** | 3 | `store_intention` · `list_intentions` · `resolve_intention` |
| **Procedural (Skills)** | 4 | `store_procedure` · `list_procedures` · `find_relevant_procedures` · `record_procedure_outcome` |
| **Schemas** | 4 | `create_schema` · `list_schemas` · `find_matching_schemas` · `get_schema_sources` |
| **Analytics &amp; Audit** | 9 | `emotional_summary` · `activation_curve` · `activation_heatmap` · `activation_at_risk` · `memory_health` · `cortex_stats` · `memory_graph_stats` · `audit_summary` · `query_audit` |
| **Tags** | 5 | `find_by_tags` · `list_tags` · `delete_tag` · `rename_tag` · `merge_tags` |
| **Multi-Agent Mesh** | 5 | `register_agent` · `list_agents` · `share_memory` · `send_message` · `check_inbox` |
| **Bootstrap, Vision &amp; Ingest** | 5 | `cognitive_bootstrap` · `ingest_file` · `describe_image` · `search_vision` · `export_memories` |
| **Lifecycle &amp; Undo** | 7 | `list_deleted` · `restore_memory` · `purge_memory` · `bulk_delete` · `purge_all_deleted` · `get_memory_versions` · `restore_version` |

</details>

<details>
<summary><b>Environment Variables (Storage, Inference/GPU, Platonic Columns, Gemini/LLM, JEPA, L5, Topology, API)</b></summary>

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `CEREBRO_DATA_DIR` | `~/.cerebro-cortex/` | Directory containing `cerebro.db` |
| `CEREBRO_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | `cerebro-infer` text model (`BAAI/bge-small-en-v1.5`, `buckmazzta/cerebro-models/cerebro-platonic-text-33m`/`109m`, or `""` = ~23 MB Nano tier) |
| `CEREBRO_MODEL_DIR` | `~/.cache/cerebro-models/` | Local `.q8.safetensors` &amp; `stiefel-bridges/` model cache (mirrors [`buckmazzta/cerebro-models`](https://huggingface.co/buckmazzta/cerebro-models) &amp; `$HF_HOME`) |
| `CEREBRO_AUTO_FETCH_MODELS` | `false` | When `true`, auto-fetches `wernicke-v1`, `striatum-trm-v1`, `broca-32m-v1`, `mts-spinor-v1`, `audio-jepa-v1` &amp; `mts-jepa-v1` from `buckmazzta/cerebro-models` over `rustls-tls` |
| `CEREBRO_MCP_PROFILE` | `full` | `full` (all 67 MCP tools) \| `slm` (`cerebro_ask`, `cerebro_save`, `cerebro_act` 3-verb Language Center relay, `D20`) |
| `CEREBRO_STRIATUM_TRM` / `CEREBRO_MTS_SPINOR` | `false` / `false` | Opt-in `D21` Stage-1.5 `striatum-trm-v1` (`2.52 MiB`, `2.09 ms` p50 `97.82%` `DirectPlan` &amp; FiD gate) and `mts-spinor-v1` (`518.9 KiB`, `75.8 µs/tick` streaming somatic organ) |
| `CEREBRO_SPINOR_SPREADING` / `_PRECESSION` / `_DREAM_TENSION` | `false` | Opt-in `D21` $\tilde{S}^{383}$ `BAOAB` spin-glass contradiction repulsion (`SP1`), $SO(4)$ causal episode precession (`SP2`), and Dream bond-frustration sensing |
| `CEREBRO_BRAIN_TIER` | `auto` | `auto` \| `nano` \| `edge` \| `workstation` \| `foundry` hardware dispatch &amp; batch-throttling profile (`P2`) |
| `CEREBRO_INFER_PRECISION` / `_DEVICE` | `q8_0` / `auto` | `q8_0` \| `f16` \| `f32` precision; `auto` \| `cpu` \| `gpu_force` (`--features cuda` or `--features vulkan`, `CUDA -> Vulkan -> CpuSimd`) |
| `CEREBRO_VISION_MODE` | `auto` | `platonic` (`1536d` unit-RMS `[CLS ; mean_patch]` + `StiefelBridge` `v4`) \| `auto` \| `vl_jepa` (`384d`) \| `clip` (`512d`) |
| `CEREBRO_AUDIO_JEPA_PATH` / `_MTS_JEPA_PATH` | `<MODEL_DIR>/{audio,mts}-jepa-v1` | Optional override directories for Column 3 `.wav` `AudioJepaEncoder` &amp; Column 4 `RevIN` `MtsJepaEncoder` (`P3`) |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | — | Primary Google Gemini `v1beta` SSE provider for Dream LLM phases |
| `CEREBRO_LLM_PROVIDER` / `_URL` / `_MODEL` | `auto` | `gemini` \| `openai` (`ApexRouter` `:8888`) \| `ollama` \| `anthropic` \| `off` |
| `CEREBRO_VISION_BACKEND` / `_URL` / `_MODEL` | `auto` | Tiered VLM captioning (`ollama` local/LAN → cloud fallback) |
| `CEREBRO_JEPA_ENABLED` | `true` | Enable/disable Micro-JEPA training, phantom-hop recall &amp; offline REM (`_MIN_STEPS=64`, `_PHANTOM_WEIGHT=0.65`, `_SURPRISE_GAIN=0.20`) |
| `CEREBRO_L5_ENABLED` | `true` | Enable/disable Layer-5 cortical plasticity (`_BASAL_FLOOR=0.22`, `_APICAL_GAIN=0.30`, `_NASCENT_TTL_DAYS=7.0`, `_BTSP_SURPRISE_Z=2.5`, `_BTSP_AROUSAL=0.65`) |
| `CEREBRO_TOPO_ENABLED` / `CEREBRO_TOPO_MODE` | `true` / `auto` | Enable/disable pure-Rust directed flag-complex &amp; cavity topology (`auto` = `AutoDensity` forest fast-path &amp; cross-context gate, `always`, `off`; `D22` `E2`) |
| `CEREBRO_API_ADDR` / `CEREBRO_API_TOKEN` | `127.0.0.1:8765` | `cerebro-api` + Lucida bind address &amp; bearer token (required for non-loopback binds) |
| `CEREBRO_RETAIN_VERSIONS` / `_DREAM_REPORTS` / `_AUDIT_ROWS` | `10` / `90` / `20000` | Lifecycle retention caps (`0` = keep forever) |

</details>

---

## Verification & Test Matrix

Every test runs **100% offline** with zero network calls and zero paid API spend:

```bash
cargo fmt --all -- --check
cargo check -p cerebro --no-default-features --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

| Suite | Passing Tests | What It Gates |
| :--- | :---: | :--- |
| `cerebro-infer` | **42** | 64-byte `mmap` `.q8.safetensors` (`__metadata__`-preserving), `WordPiece` UTF-8 byte offsets &amp; `CLIP-BPE`, 4-backend `Q8_0` &amp; L1D-tiled $(S^2)^C$ `W8A8` SIMD (`AVX512_VNNI`/`AVX2`/`NEON` `sdot`/`Scalar`), 3D `R_Cayley` `BAOAB`, `BgeSmallEncoder`, `BertJepaEncoder`, `ClipVitB32Encoder`, `AudioJepaEncoder`, `MtsJepaEncoder`, `MtsSpinorEncoder`, `WernickeRouter`, `StriatumTrm`, `BrocaFidDecoder` &amp; `PlanFsm`, `PulvinarSlots`, `CerebellumMeanFlow` (`NFE=1`), `PurkinjeWorldModel` (`[128, 384]`), Vulkan UMA &amp; CUDA `DispatchPolicy` |
| `cerebro-ann` | **3** | Orthonormal Walsh–Hadamard spike uniformization, centered cone-axis `RaBitQ` + `Separated Q8_0` (`>= 0.995` R@10 on 10k spiky vectors, `0` steady-state heap allocs), persisted blob &amp; tombstone/restore lifecycle |
| `cerebro-spinal` | **4** | Multi-thread tear-free `TripleBuffer` &amp; 4-slot `AtomicU64` `AtomicPodCell`, FIFO `SpscRing`, `0 B` Nano / sub-`5 µs` `HotHazardSlab::probe_reflex`, `64 KiB` `/dev/shm` `SpinalShm` seqlock IPC |
| `cerebro-foundry` | **21** | 4-point $O(h^4)$ `FP64` VJP + dual `forward_jvp` + adjoint duality across 9 blocks &amp; 5 losses (`< 1e-4`), `Muon + AdamW`, `S3R-EC` (`99.9%` variance reduction), Radeon 840M `cubek-matmul` GPU GEMMs, zero-Python `train-{mts-spinor,striatum-trm,pulvinar,cerebellum-mf,purkinje-wm}` QAT-vs-Serve parity |
| `cerebro` (unit) | **208** | ACT-R/FSRS (`±1e-4` Python fixtures), spreading &amp; $\tilde{S}^{383}$ spin-glass frontier, $SO(4)$ episodic precession, Layer-5 apical math, `38/17/12` `ops/` Blast-Radius Firewall &amp; Two-Phase Atomic `relay/`, lock-free `RabitqIndex` `D5` bitmap scope &amp; legacy `vec0` rescue/eviction, `/dev/shm` `SubcorticalRoboticsEngine` &amp; Trial-1 dendritic BTSP eligibility veto, `buckmazzta/cerebro-models` `robotics-v1.4` discovery, Micro-JEPA, `StiefelBridge` `v4`, `AutoDensity` `u128` flag-complex homology, 9 engines, LLM SSE, 9-format ingest, vision |
| `cerebro` (integration) | **101** | Scope &amp; write-ownership isolation, `J1`–`J4` Micro-JEPA, `L1`–`L4` apical recall/LTP/BTSP/RPE/IT-PT routing, `T0`–`T3` + `E1`–`E2` cavity `Schematic` cones, opposite-pole REM chords &amp; `AutoDensity` simplicial recall, `P0`–`P4` `StiefelBridge` `v3 → v4` upgrade, bidirectional `Modality ↔ Hub` docking, `.wav` acoustic &amp; `RevIN` / `mts-spinor` Two-Key BTSP hazard ingestion |
| `cerebro-mcp` | **57** | `agy` `server/discover` + `initialize` handshake, `--profile=full` (67 tools) &amp; `--profile=slm` (3-verb relay + Two-Phase Atomic `steps?` + `confirm_id` guard), byte-safe 32 MiB framing, caller-alias strictness, panic isolation, audit trail |
| `cerebro-api` | **11** | Loopback/CSRF/token security guards, PCA 2D layout, `/stats` top-level `ann`, `spinal`, `jepa`, `l5`, `topology`, `platonic` &amp; `language_center` telemetry, `/api/relay` &amp; `/api/chat` SSE |
| `cerebro-cli` | **3** | Subcommand argument parsing (`spinal-mpc`, `spinal-bake-shards`) &amp; non-destructive soft-delete / session / procedure CLI contracts |
| `ui-slint` (`cerebro-ui`) | **10** | UTF-16 FNV-1a star placement parity with `ui-web/`, star/edge ranking, 2-hop trace preparation |
| **Workspace Total** | **460** | Enforced across all 9 crates on every PR via GitHub Actions CI |

---

## Documentation Map

| Document | Scope |
| :--- | :--- |
| [**Empirical Systems Paper (`paper/main.pdf`, v2 / v1.4.0)**](paper/main.pdf) | Hardware-grounded `Exp A`–`F` study (`LoCoMo`, `LongMemEval-S`, live 10W XDNA 2 NPU, physical Pi 5 `SDOT`, 12k `(S^2)^{128}` SNR, `RaBitQ`/`SpinalBus` `D23`, pure-Rust `cerebro-foundry` `D24`, &amp; `200 Hz` `/dev/shm` `bdx-blue-01` closed-loop robotics + Trial-1 dendritic BTSP `Exp F` `D25`) |
| [**Live Web Showcase (`GitHub Pages`)**](https://buckster123.github.io/CerebroCortex-RS/) | Interactive Lucida night-sky architecture explorer, 6-layer substrate board &amp; live telemetry (`site/`) |
| [**Hugging Face Model Suite (`buckmazzta/cerebro-models`)**](https://huggingface.co/buckmazzta/cerebro-models) | MIT `Separated Q8_0` `.safetensors` (`robotics-v1.4`: `pulvinar_slots_v1`, `cerebellum_mf_v1`, `purkinje_wm_v1`, pure-Rust `mts_spinor_v1_2`; `striatum-trm-v1.1`, `mts-spinor-v1.1`, `wernicke-v1`, `broca-32m-v1`, `Platonic-33M`/`109M`, `Audio-JEPA`, `MTS-JEPA`), 17 `CJEP` `v4` Stiefel bridges &amp; `v1.0..v1.4` milestone tags |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Deep cognitive math, 5-column Stiefel hub, Language Center, Spinor-Cybernetics, Sub-Cortical Robotics, SQLite/`memories_ann` schema, 8-phase Dream &amp; 67-tool map |
| [`docs/CHARTER.md`](docs/CHARTER.md) | Binding architectural &amp; licensing decisions (`D1`–`D25`) |
| [`docs/klm/`](docs/klm/) | `RFC-KLM-00..03` `RaBitQ` ANN, `SpinalBus`, pure-Rust `cerebro-foundry` &amp; `bdx-blue-01` Sub-Cortical Robotics specifications (`D23`–`D25`) |
| [`docs/spinor-trm/GROUNDING_CONTRACT.md`](docs/spinor-trm/GROUNDING_CONTRACT.md) | Opt-in `D21` Spinor-Cybernetics, zero-reduction $(S^2)^C$ `W8A8` SIMD, `mts-spinor-v1`, `striatum-trm-v1` &amp; parked `v1.1` blueprint |
| [`docs/language-center/`](docs/language-center/) | `RFC-BROCA-00..02` Onboard `Wernicke-1.5M` + `Broca-32M` FiD, `--profile=slm` 3-verb relay &amp; Lucida `"Ask Cortex"` specs |
| [`docs/platonic/`](docs/platonic/) | `RFC-PLATONIC-00..02` Omni-Modal Stiefel Procrustes, Somatic Columns &amp; Blackwell CUDA Foundry specs |
| [`docs/UI-DESIGN.md`](docs/UI-DESIGN.md) | Lucida 5-lens Canvas2D web &amp; native Slint observatory specification |
| [`docs/jepa/GROUNDING_MAP.md`](docs/jepa/GROUNDING_MAP.md) | Micro-JEPA `CJEP` binary codec, 8-slot `TransitionCondition` &amp; numerical guards |
| [`docs/gotchas.md`](docs/gotchas.md) | Failure-earned engineering invariants across MCP, `RaBitQ` ANN, `SpinalBus`, JEPA, L5, Topology, Inference, Spinor/TRM, Foundry, Robotics &amp; UI |
| [`BACKLOG.md`](BACKLOG.md) | Shipped slice execution ledger (`S0..S2d`, `J0..J4`, `L0..L4`, `T0..T3`, `I0..I4`, `P0..P4`, `B0..B5`, `SP1..SP5d`, `E1..E5`, `K0..K3`, `L0..L3`, `M0..M3`) |

## Colony Ecosystem

- **[`ApexOS-RS`](https://github.com/buckster123/ApexOS-RS)** — Pi-native &amp; Linux autonomous agent runtime (`agentd` hosts `cerebro-mcp` via `plugins.toml`)
- **[`Hadron-RS`](https://github.com/buckster123/Hadron-RS)** — Cybernetic particle-accelerator coding &amp; verification harness (`hadron-cerebro` beam-isolated memory adapter)
- **[`Prefrontal-RS`](https://github.com/buckster123/Prefrontal-RS)** — Multi-repo project garden index &amp; colony health dashboard (`/api/cortex` consumer)
- **[`CerebroCortex`](https://github.com/buckster123/CerebroCortex)** — Original Python reference implementation &amp; source of the activation math fixtures

## License

Core crates (`cerebro-infer`, `cerebro-ann`, `cerebro-spinal`, `cerebro-foundry`, `cerebro`, `cerebro-mcp`, `cerebro-api`, `cerebro-cli`) and `ui-web/` are MIT-licensed — see [`LICENSE`](LICENSE). The optional isolated native desktop observatory [`ui-slint/`](ui-slint/README.md) (`cerebro-ui`) is subject to Slint's desktop licensing terms and is never linked by core crates (`CHARTER.md` `D8`).
