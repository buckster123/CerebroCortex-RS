<div align="center">

<img src="assets/banner.png" alt="CerebroCortex-RS — Pure-Rust cognitive & predictive memory substrate" width="840"/>

<h1>CerebroCortex-RS</h1>

<p><strong>Pure-Rust cognitive &amp; predictive memory substrate for autonomous AI agents.</strong><br>
ACT-R + FSRS forgetting math · Collins &amp; Loftus spreading activation · Pure-Rust Micro-JEPA latent predictors · Layer-5 pyramidal cortical plasticity · Directed flag-complex &amp; cavity topology · 8-phase Dream consolidation · Lucida dual-observatory — one binary, one SQLite file.</p>

<p>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/core_license-MIT-blue"></a>
<a href="Cargo.toml"><img alt="Rust Workspace" src="https://img.shields.io/badge/rust-6_crates-orange?logo=rust&logoColor=white"></a>
<a href="https://github.com/buckster123/CerebroCortex-RS/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/buckster123/CerebroCortex-RS/ci.yml?label=ci"></a>
<a href="#67-tool-mcp-surface"><img alt="MCP Tools" src="https://img.shields.io/badge/MCP_tools-67%2F67-22c55e"></a>
<a href="#verification--test-matrix"><img alt="Tests" src="https://img.shields.io/badge/tests-365_passing-22c55e"></a>
<a href="https://buckster123.github.io/CerebroCortex-RS/"><img alt="Live Showcase" src="https://img.shields.io/badge/web_showcase-Lucida_Pages-3a7de0"></a>
</p>

<p>
<a href="https://buckster123.github.io/CerebroCortex-RS/"><strong>Live Web Showcase</strong></a> ·
<a href="#60-second-quick-start">Quick Start</a> ·
<a href="#architecture--surfaces">Architecture</a> ·
<a href="#cognitive-micro-jepa--layer-5-pipeline">Micro-JEPA &amp; Layer-5</a> ·
<a href="#8-phase-dream-consolidation--skill-evolution">Dream &amp; Evolution</a> ·
<a href="#live-field-telemetry--micro-jepa-ledger">Field Telemetry</a> ·
<a href="#67-tool-mcp-surface">67 MCP Tools</a> ·
<a href="#documentation-map">Docs</a>
</p>

</div>

---

> [!NOTE]
> **100% Pure-Rust Cognitive &amp; Inference Substrate (`D18`):** Every activation curve, 2-hop graph spread, multi-head Micro-JEPA predictor, Layer-5 dendritic gate, directed flag-complex cavity scanner, **and neural embedding encoder** (`BAAI/bge-small-en-v1.5`, OpenAI `CLIP ViT-B/32`, and `384d` `VL-JEPA`) executes in **100% pure MIT/Apache-2.0 Rust** (`crates/cerebro-infer` `Separated Q8_0` `mmap` + `AVX512_VNNI` / `AVX2` / `NEON` SIMD + opt-in `CubeCL` Vulkan UMA) — **zero C++ ONNX Runtime (`ort-sys`), zero `tokenizers` / `onig_sys`, zero `openssl-sys`, zero Python/PyTorch**. Stripped binaries weigh just **`11–13 MiB`** (`-66%` vs. ONNX), idling at **~23 MB RSS** in Nano tier (`CEREBRO_EMBED_MODEL=""`) or `mmap`-backed **`45.8 MiB`** packed `Q8_0` BGE weights.

## Why CerebroCortex-RS Exists

Most "agent memory" wrappers are flat vector stores where old mistakes never decay, cross-agent notes pollute boot prompts, and retrieval has zero awareness of the agent's active trajectory or goals. **CerebroCortex-RS** models memory as an evolving biological substrate:

<table>
<tr>
<td width="50%" valign="top">

### 🧠 Classical Cognitive Math (`ACT-R` + `FSRS`)
Six memory types (`episodic`, `semantic`, `procedural`, `affective`, `prospective`, `schematic`) across four consolidation layers (`sensory` → `working` → `long_term` → `cortex`). Every recall is a genuine rehearsal that updates ACT-R access history and FSRS stability (`±1e-4` fixture parity).

</td>
<td width="50%" valign="top">

### 🔮 Pure-Rust Micro-JEPA (`J1`–`J4`)
Self-supervised `CJEP` predictors trained directly on frozen 384-dim vectors during sleep:
- **`associative_v1`** (`737 µs`) — 3-head conditional transition predictor powering phantom-hop recall, trajectory surprise, 1-step anticipatory intentions, and zero-LLM offline REM.
- **`cerebellum_v1`** (`58 µs`) — context-conditioned procedural `p_win` ranker trained on `procedure_outcomes`.
- **`vision_bridge_v1`** — `384 → 512` cross-modal text-to-CLIP bridge.

</td>
</tr>
<tr>
<td valign="top">

### ⚡ Layer-5 Pyramidal Plasticity (`D16`, `L0`–`L4`)
Zero-DDL cortical integration connecting bottom-up evidence to top-down context:
- **Apical-basal coincidence** (`basal_floor = 0.18` anti-hallucination gate) boosts candidates aligned with the live trajectory &amp; open goals.
- **Two-stage nascent REM spines** graduate via 2-hop-assist waking LTP (`l5_spine_ltp`) or prune after 7 days.
- **One-shot BTSP plateau** (`3.5×` FSRS stability on high-surprise + high-arousal anomalies) &amp; signed **Procedural RPE** (`l5_rpe_alert`).
- **IT/PT `cognitive_bootstrap` routing** reserves budget for **PT Action Directives** so verbose **IT World Context** notes never starve procedures or alerts.

</td>
<td valign="top">

### 🌙 8-Phase Dream, Topology &amp; Darwinian Skills
`dream_run` replays unconsolidated episodes, trains Micro-JEPA predictors, closes unconed **directed flag-complex cavities** (`D17` — synthesizing self-terminating `Schematic` source-cones &amp; opposite-pole REM chords), ranks same-niche procedures by **95% Wilson lower bound** (`skill_champion`), prunes stale sensory nodes, simplex-shielded nascent spines (`3.5d` vs. `10.5d`), and `<= 0.40` maximal 1-simplex weeds, and runs adaptive $\eta_{\text{rem}} \in [1.0, 1.8]$ 3-hop REM recombination.

</td>
</tr>
<tr>
<td valign="top">

### 🔭 Lucida Dual-Observatory (`Web` + `Slint`)
Inspect the night-sky memory atlas, live 2-hop spreading traces, apical bursts, FSRS risk curves, and dream reports through the zero-build Canvas2D web observatory (`cerebro-api` on `:8765`) or its native desktop mirror (`cerebro-ui`, star-for-star UTF-16 FNV-1a parity).

</td>
<td valign="top">

### 🛡 Multi-Agent Scope, Vision &amp; Ingest
`VisibilityScope` (`Private` / `Shared` / `Thread`) is compiled directly into SQL with strict write-ownership enforcement (`write_sql_filter`), a `0.62` cross-agent cosine floor on boot priming, tiered VLM + 512-dim CLIP `search_vision`, reversible 7-format `ingest_file`, and an append-only `audit_log`.

</td>
</tr>
</table>

---

## 60-Second Quick Start

```bash
# 1. Clone & build the release binaries
git clone https://github.com/buckster123/CerebroCortex-RS.git
cd CerebroCortex-RS
cargo build --release --locked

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
        "GEMINI_API_KEY": "optional-for-llm-dream-phases"
      }
    }
  }
}
```

- **First write** discovers local `$HF_HOME` weights or downloads `BAAI/bge-small-en-v1.5` over `rustls-tls` and atomically packs a 64-byte-aligned `model.q8.safetensors` (`45.8 MiB`) into `~/.cache/cerebro-models/`. Set `CEREBRO_EMBED_MODEL=""` for instant ~23 MB keyword + spreading-activation Nano mode.
- **Launch the Lucida Web Observatory:**
  ```bash
  CEREBRO_DATA_DIR=/path/to/brain-data ./target/release/cerebro-api
  # Open http://127.0.0.1:8765
  ```

> [!TIP]
> **Drop-in Python DB Migration:** Point `CEREBRO_DATA_DIR` at an existing Python [`CerebroCortex`](https://github.com/buckster123/CerebroCortex) directory and start the binary. Legacy schemas (`version < 100`) and Euclidean `vec0` indexes are migrated and rebuilt to `distance_metric=cosine` automatically in place. Run `./scripts/backup-cerebro.sh --tag pre-upgrade` anytime for a verified `zstd` WAL-safe backup capsule.

---

## Architecture &amp; Surfaces

Six workspace crates + embedded `ui-web/` sharing a single SQLite WAL file (`PRAGMA data_version` keeps `petgraph` and `jepa_models` synchronized across concurrent processes):

| Surface | Binary / Path | Role |
| :--- | :--- | :--- |
| **MCP Server** | `cerebro-mcp` (`crates/cerebro-mcp`) | 67-tool newline-delimited JSON-RPC 2.0 (`"2024-11-05"`) stdio server (`13 MiB` stripped) for `agy`, Gemini CLI, and [`ApexOS-RS`](https://github.com/buckster123/ApexOS-RS) `agentd` |
| **REST + Lucida Web** | `cerebro-api` (`crates/cerebro-api` + `ui-web/`) | `axum` 0.8 HTTP/SSE server (`127.0.0.1:8765`, `11 MiB` stripped) + embedded 5-lens Canvas2D observatory (`Atlas`, `Thought`, `Dream`, `Health`, `Live`) |
| **Terminal CLI** | `cerebro` (`crates/cerebro-cli`) | `clap` CLI (`12 MiB` stripped — `remember`, `recall`, `stats`, `dream`, `procedure`, `session`, `agents`, `backfill`) |
| **Native Observatory** | `cerebro-ui` (`ui-slint/`) | Isolated desktop Slint mirror of Lucida (never linked by MIT core crates) |
| **Cognitive Core** | `cerebro` (`crates/cerebro`) | 100% MIT library — ACT-R/FSRS/spreading/L5 math, 9 engines, pure-Rust `jepa/` (+ Epps–Pulley `SIGReg`), `topology/`, SQLite/`vec0`/`petgraph`, `infer_hub`, `llm.rs`, `vision`, `ingest` |
| **Inference Substrate** | `cerebro-infer` (`crates/cerebro-infer`) | 100% MIT zero-C++ neural encoder runtime (`Separated Q8_0` `mmap`, `WordPiece` &amp; `CLIP-BPE`, `AVX512_VNNI`/`AVX2`/`NEON`, opt-in `CubeCL` Vulkan UMA, `BgeSmallEncoder`, `ClipVitB32Encoder`, `384d` `VlJepaPredictor`) |

```mermaid
flowchart TB
    subgraph Surfaces["Execution Surfaces"]
        MCP["cerebro-mcp<br/>67-Tool Stdio MCP"]
        API["cerebro-api :8765<br/>REST · SSE · Lucida Web"]
        CLI["cerebro<br/>Terminal CLI"]
        UI["cerebro-ui<br/>Native Slint Mirror"]
    end

    subgraph Core["crates/cerebro (Pure-Rust Cognitive Core)"]
        CTX["CerebroCortex Coordinator<br/>Per-Agent Working Trajectory (W=4)"]
        BOOT["cognitive_bootstrap<br/>L5 IT/PT Budget Router · 0.62 Foreign Floor"]
        subgraph Engines["9 Brain-Region Engines"]
            E1["Thalamus (Gate + BTSP) · Amygdala (Emotion) · Temporal (Concepts)"]
            E2["Hippocampus (Episodes) · Association (Graph) · Cerebellum (Procedures + RPE)"]
            E3["Prefrontal (Ranking + Intentions) · Neocortex (Schemas) · Dream (8 Phases)"]
        end
        JEPA["Pure-Rust Micro-JEPA (jepa/)<br/>associative_v1 · cerebellum_v1 · vision_bridge_v1"]
        L5["Layer-5 Cortical Gating (activation/l5.rs)<br/>Apical-Basal Burst · Two-Stage Spines"]
        MM["Multimodal &amp; LLM<br/>Gemini v1beta SSE · ApexRouter · Ollama · CLIP · 7-Format Ingest"]
    end

    subgraph Storage["Single-File Storage Coordinator"]
        SQ[("SQLite WAL (cerebro.db)<br/>memories · links · jepa_models · procedure_outcomes · audit_log")]
        VEC["sqlite-vec (vec0 cosine)<br/>+ FTS5 BM25 + vision_embeddings"]
        GR["petgraph<br/>Rebuildable In-Memory Graph"]
    end

    MCP & API & CLI --> CTX
    UI --> API
    CTX --> BOOT & Engines & JEPA & L5 & MM
    CTX --> Storage
    VEC & GR --> SQ
```

---

## Cognitive, Micro-JEPA &amp; Layer-5 Pipeline

### 1. Encoding (`remember`) — Predictive Surprise &amp; One-Shot BTSP
1. **Thalamus, Amygdala &amp; Temporal:** Validates bounds (`10 B – 64 KiB`), deduplicates exact matches, scores emotional valence/arousal, and extracts concepts &amp; bigrams.
2. **Lock-Free 384-d Embedding &amp; Trajectory Surprise (`J3`, `D18`):** Embeds via pure-Rust `cerebro-infer` (`Separated Q8_0` `AVX512_VNNI` / `AVX2` / `NEON`) outside the storage lock, evaluates prediction error against the caller's $W=4$ working trajectory (`associative_v1`), and modulates auto-salience via standardized surprise $z$.
3. **Behavioral Time-Scale Synaptic Plasticity (`L3`):** When an auto-salience write hits both high surprise ($z \ge 2.5$) and high arousal ($\ge 0.65$), a trial-1 **BTSP plateau potential** promotes the memory straight to `LongTerm` with `3.5×` FSRS stability (`[7.0, 365.0]` days, `metadata.l5_plasticity = "btsp_plateau"`).

### 2. Retrieval (`recall`) — Dual-Channel Phantom Hop &amp; Apical-Basal Coincidence

```mermaid
flowchart LR
    Q([Query + Scope]) --> CA["Channel A<br/>vec0 cosine ANN + FTS5"]
    Q --> CB["Channel B (J2)<br/>associative_v1 Phantom Hop<br/>γ_mat-discounted"]
    CA & CB --> SPR["2-Hop Spreading Activation<br/>≥0.05 seed guard · scope-closed"]
    SPR --> BAS["Basal Feed-Forward Score<br/>S_base (vec · ACT-R · FSRS · salience)"]
    BAS --> L5G["Layer-5 Apical Coincidence (L1)<br/>Trajectory + Open Goals → g_L5"]
    L5G --> TOP["Top-k Rehearsal + Waking Spine LTP (L2)<br/>Direct &amp; 2-Hop-Assist Graduation"]
```

- **Anti-Hallucination Basal Gate (`L0`/`L1`):** Top-down apical tuft context ($A_{\text{traj}}$ working trajectory + $A_{\text{goal}}$ open `Prospective` goals) **cannot ignite noise on its own**. Below `basal_floor = 0.18`, $g_{\text{L5}} = 1.0$ identically; above it, candidates aligned with both bottom-up retrieval and top-down goals receive a smooth burst multiplier $g_{\text{L5}} \in [1.0, 1.35]$ (`RecallTrace.apical_bursts`).
- **Two-Stage Dendritic Spine Maturation (`L2`):** Tentative REM bridges enter as *nascent spines* (`weight <= 0.35`, `traversal_count == 0`, `last_traversed != None`). Nearby 2-hop BFS splash leaves non-`top-k` nascent spines untouched so they expire cleanly after `7` days unless a direct or 2-hop-assist `top-k` retrieval graduates them via waking LTP (`+0.22` weight jump, logged to `audit_log` as `l5_spine_ltp`).

<details>
<summary><b>Exact Mathematical Contracts (ACT-R, FSRS, Micro-JEPA, Layer-5)</b></summary>

- **Basal Recall Score (`activation/mod.rs`):**
  $$S_{\text{base}} = 0.35 \cdot s_{\text{vec}} + 0.30 \cdot \sigma\!\left(\frac{B(t) + A_{\text{spread}} - \tau}{0.4}\right) + 0.20 \cdot \left(1 + \frac{t}{9S}\right)^{-1} + 0.15 \cdot \text{salience}$$
  where $B(t) = \ln\!\left(\sum_{k=1}^{\le 50} t_k^{-0.5}\right)$ (`ACT-R`) and $S \in [0.1, 365.0]$ days (`FSRS`).
- **Layer-5 Apical-Basal Coincidence (`activation/l5.rs`):**
  $$g_{\text{L5}}(S_{\text{base}}, c_{\text{apical}}) = \begin{cases} 1.0 & \text{if } S_{\text{base}} \le 0.18 \text{ or } c_{\text{apical}} \le 0 \\ 1.0 + \lambda_{\text{burst}} \cdot \operatorname{clamp}\!\left(\frac{S_{\text{base}} - 0.18}{0.27}, 0, 1\right) \cdot c_{\text{apical}} & \text{otherwise} \end{cases}$$
  Candidates sort by unclamped $S_{\text{base}} \cdot g_{\text{L5}}$ and clamp to $[0.0, 1.0]$ on the wire.
- **Micro-JEPA (`jepa/mlp.rs`, `jepa/loss.rs`, `jepa/cerebellum_mlp.rs`):**
  - `associative_v1`: 2-layer residual MLP (`384 + 16 cond → 512 → K=3` gated skip heads $\tilde{y}_k = s_x + \alpha_k v_k$, L2-normalized), trained with max-logit-stabilized symmetric InfoNCE ($\tau = 0.07$), Boltzmann Soft-WTA ($\tau_{\text{wta}} = 0.08$, batch win-share tie-break), and inter-head diversity margin $m_{\text{div}} = 0.85$.
  - `cerebellum_v1`: action-conditioned MLP (`[s_ctx; s_proc] 768 → 128 → 1`) trained via numerically stable BCE-with-logits over `procedure_outcomes`; drives signed procedural RPE $\delta_{\text{rpe}} = \text{actual} - \hat{p}_{\text{win}}$ (`±0.65` thresholds).

</details>

---

## 8-Phase Dream Consolidation &amp; Skill Evolution

`dream_run` executes in a strict consolidation-to-selection sequence (`skill_competition` runs immediately before `pruning` so newly-dominated rivals at the `0.25` salience floor can be retired in the same cycle):

```mermaid
flowchart LR
    P1["① SWS Replay<br/>Episodes + JEPA Train"] --> P2["② Pattern Extraction<br/>LLM + 0.86 Rediscovery"]
    P2 --> P3["③ Schema Formation<br/>LLM Episodes + Skills"]
    P3 --> P4["④ Variation<br/>LLM Mutate + Merge"]
    P4 --> P5["⑤ Emotional Reproc.<br/>Algorithmic"]
    P5 --> P6["⑥ Skill Competition<br/>Wilson LB + cerebellum_v1"]
    P6 --> P7["⑦ Pruning<br/>Sensory + 7d Spines"]
    P7 --> P8["⑧ REM Recombination<br/>Adaptive 3-Hop JEPA + LLM"]
```

| Exec # | Phase | Mode | Core Role |
| :---: | :--- | :--- | :--- |
| **1** | `sws_replay` | Algorithmic | Replays unconsolidated episodes (`episodes.consolidated` watermark), strengthens temporal links, trains `associative_v1` (+ `vision_bridge_v1`), and calibrates surprise $(\mu_e, \sigma_e^2)$ |
| **2** | `pattern_extraction` | LLM | Clusters topical memories into reusable `Procedural` memories (≥ `0.86` cosine reinforces existing procedures rather than minting duplicates) |
| **3** | `schema_formation` | LLM | Abstracts episodic sequences into `Schematic` principles and distills winning procedure clusters into `skill`-tagged schemas |
| **4** | `variation` | LLM | Refines underperforming procedures (`dream_mutated`) and merges strong same-niche pairs (`dream_merged`) |
| **5** | `emotional_reprocessing` | Algorithmic | Re-evaluates valence/arousal markers across recent episodic memories |
| **6** | `skill_competition` | Algorithmic | Ranks same-niche procedures by **95% Wilson lower bound** (`skill_champion` vs. demotion) and trains `cerebellum_v1` on `procedure_outcomes` |
| **7** | `pruning` | Algorithmic | Soft-deletes stale isolated `Sensory` rows, `prune_candidate` procedures, and untouched nascent REM spines older than `7` days (`spines_pruned`) |
| **8** | `rem_recombination` | Algorithmic + LLM | Runs 2-hop / neuromodulatory 3-hop ($\eta_{\text{rem}} \in [1.0, 1.8]$) Micro-JEPA latent rollouts to mint tentative `0.24..0.28` nascent bridges offline, plus LLM synthesis when configured |

---

## Live Field Telemetry &amp; Micro-JEPA Ledger

We track how the pure-Rust Micro-JEPA predictors and Layer-5 plasticity rules behave on real production agent brains over time — not just synthetic benchmarks. Run `./scripts/telemetry-snapshot.sh` anytime to print a fresh Markdown row from your active brain (or `--write-site` to refresh the GitHub Pages telemetry feed).

### Engine &amp; Predictor Latency / Footprint

| Benchmark / Footprint | Hardware | Result | Notes |
| :--- | :--- | :--- | :--- |
| `BgeSmallEncoder` (`Q8_0`, `seq=32`, 12L BERT) | Ryzen AI 5 340 (Zen 5 `AVX512_VNNI`, 1 thread) | **`12.24 ms`** | **`0.999846` median ONNX parity** (`1.000000` in `F32`; `45.78 MiB` `.q8.safetensors`) |
| `ClipVitB32Encoder` (`Q8_0` vision + `[50×768]` patches) | Ryzen AI 5 340 (Zen 5 `AVX512_VNNI`, 1 thread) | **`65.65 ms`** | **`0.99981` `512d` &amp; `0.99900` patch parity** (`184.1 MiB` dual-tower `mmap`) |
| `CubeCL` Vulkan UMA (`Q8_0` / `F32` / E2E transformer) | AMD Radeon 840M (`RADV KRACKAN1`, `20 GiB` UMA) | **`cos = 1.000000`** | Opt-in `--features vulkan`, `llvmpipe`-guarded `4-CU` `DispatchPolicy` |
| `associative_v1` forward (`384 → 512 → 3×384`) | Ryzen AI 5 340 (CPU, 1 thread) | **`736.6 µs`** | Criterion `jepa_predict_384x512x3` (`$0` API, zero GPU) |
| `cerebellum_v1` forward (`768 → 128 → 1`) | Ryzen AI 5 340 (CPU, 1 thread) | **`57.9 µs`** | Criterion `cerebellum_predict_768x128x1` |
| `associative_v1` 1-epoch train (`64` pairs, `384`-d) | Ryzen AI 5 340 (CPU, 1 thread) | **`76.7 ms`** | InfoNCE + Boltzmann Soft-WTA + AdamW |
| Full `dream_run` SWS JEPA pass (`1,024` pairs, `48` steps) | Ryzen AI 5 340 (CPU) | **`3.57 s`** | Includes 128-pair $(\mu_e, \sigma_e^2)$ calibration + `CJEP` SQLite save |
| Stripped binary size (`cerebro-mcp` / `cerebro-api`) | Linux `x86_64` (`LTO=thin`, zero ONNX/OpenSSL) | **`13 MiB` / `11 MiB`** | **`-66%` to `-69%`** vs. legacy `38 MiB` `ort-sys` build |
| Nano Tier idle footprint (`CEREBRO_EMBED_MODEL=""`) | ARM64 Pi Zero 2W / Pi 5 / x86_64 | **`~23 MB RSS`** | FTS5 BM25 + 2-hop spreading + flag-complex topology |

### Rolling Colony Brain Field Log (`FORGE` Workstation Brain)

> **Target Calibration Bands (`D16`):** REM spine graduation `mature_rem_spines / (nascent_spines + spines_pruned + mature_rem_spines)` in **`5%–25%`** · BTSP flashbulb write sparsity `btsp_memories / total_memories` **`< 5%`** · `associative_v1` maturity unlocked at **`step_count ≥ 64`**.

| Date (UTC) | Milestone | Memories / Links | `associative_v1` Steps | InfoNCE Loss (Batch / EMA) | Surprise ($\mu_e \pm \sigma_e$) | L5 Spines (Nascent / Mature LTP) | BTSP / RPE Alerts | Field Observation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `2026-12-21` | Day-0 Cycle 1 (Cold Boot) | `1,356` / `18,819` | `48` | `2.062` / `2.062` | `0.657 ± 0.071` | `0` / `0` | `0` / `0` | First `1,024`-pair harvest + 3 consolidated episodes (`3.68 s` CPU) |
| `2026-12-21` | Day-0 Cycle 2 (`≥ 64` Mature) | `1,356` / `18,819` | **`96`** | **`1.630`** / **`1.932`** | `0.667 ± 0.068` | `0` / `0` | `0` / `0` | **`-20.9%` batch loss**; crossed `64`-step maturity gate; $\eta_{\text{rem}} = 1.29$ minted `0` spurious bridges; `procedure_outcomes = 1` |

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
<summary><b>Environment Variables (Storage, Gemini/LLM, Micro-JEPA, Layer-5, API)</b></summary>

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `CEREBRO_DATA_DIR` | `~/.cerebro-cortex/` | Directory containing `cerebro.db` |
| `CEREBRO_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | `cerebro-infer` 384-d model (`""` = ~23 MB FTS5 Nano tier) |
| `CEREBRO_MODEL_DIR` | `~/.cache/cerebro-models/` | Local `.q8.safetensors` model cache (also honors legacy `FASTEMBED_CACHE_DIR` &amp; `$HF_HOME`) |
| `CEREBRO_INFER_PRECISION` / `_DEVICE` | `q8_0` / `auto` | `q8_0` \| `f16` \| `f32` precision; `auto` \| `cpu` \| `vulkan_force` (`--features vulkan`) |
| `CEREBRO_VISION_MODE` | `auto` | `auto` \| `vl_jepa` (`384d` BGE target space) \| `clip` (`512d` OpenAI CLIP dual-tower) |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | — | Primary Google Gemini `v1beta` SSE provider for Dream LLM phases |
| `CEREBRO_LLM_PROVIDER` / `_URL` / `_MODEL` | `auto` | `gemini` \| `openai` (`ApexRouter` `:8888`) \| `ollama` \| `anthropic` \| `off` |
| `CEREBRO_VISION_BACKEND` / `_URL` / `_MODEL` | `auto` | Tiered VLM captioning (`ollama` local/LAN → cloud fallback) + 512-d CLIP |
| `CEREBRO_JEPA_ENABLED` | `true` | Enable/disable Micro-JEPA training, phantom-hop recall &amp; offline REM (`_MIN_STEPS=64`, `_PHANTOM_WEIGHT=0.65`, `_SURPRISE_GAIN=0.20`) |
| `CEREBRO_L5_ENABLED` | `true` | Enable/disable Layer-5 cortical plasticity (`_BASAL_FLOOR=0.22`, `_APICAL_GAIN=0.30`, `_NASCENT_TTL_DAYS=7.0`, `_BTSP_SURPRISE_Z=2.5`, `_BTSP_AROUSAL=0.65`) |
| `CEREBRO_TOPO_ENABLED` | `true` | Enable/disable pure-Rust directed flag-complex &amp; cavity topology even in Nano tier (`_GAIN=0.15`, `_MAX_CAVITY_SCHEMAS=3`, `_MAX_1SIMPLEX_TTL_DAYS=30.0`, `_MAX_1SIMPLEX_MAX_WEIGHT=0.40`) |
| `CEREBRO_API_ADDR` / `CEREBRO_API_TOKEN` | `127.0.0.1:8765` | `cerebro-api` + Lucida bind address &amp; bearer token (required for non-loopback binds) |
| `CEREBRO_RETAIN_VERSIONS` / `_DREAM_REPORTS` / `_AUDIT_ROWS` | `10` / `90` / `20000` | Lifecycle retention caps (`0` = keep forever) |

</details>

---

## Verification &amp; Test Matrix

Every test runs **100% offline** with zero network calls and zero paid API spend:

```bash
cargo fmt --all -- --check
cargo check -p cerebro --no-default-features --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

| Suite | Passing Tests | What It Gates |
| :--- | :---: | :--- |
| `cerebro-infer` | **12** | 64-byte `mmap` `.q8.safetensors` alignment, `WordPiece` &amp; `CLIP-BPE` Unicode/Norwegian parity, `AVX512_VNNI`/`AVX2`/`NEON`/`Scalar` Q8 GEMM, 100-memory `BgeSmallEncoder` ONNX parity, `ClipVitB32Encoder`, `4-CU` Vulkan UMA `DispatchPolicy` &amp; Radeon 840M parity, `64`-aligned `VlJepaPredictor` |
| `cerebro` (unit) | **177** | ACT-R/FSRS (`±1e-4` Python fixtures), spreading frontier, Layer-5 apical math, Micro-JEPA &amp; 17-point Epps–Pulley `SIGReg` finite-diff grad checks, `u128` flag-complex $(\beta_0, \beta_1)$ mod-2 homology &amp; cavity scanner, 9 engines, LLM SSE parser, ingest, vision |
| `cerebro` (integration) | **98** | Cosine `vec0` migration, scope &amp; write-ownership isolation, `J1`–`J4` Micro-JEPA, `L1`–`L4` apical recall/LTP/BTSP/RPE/IT-PT routing, `T0`–`T3` cavity `Schematic` cones, opposite-pole REM chords, waking simplicial recall &amp; simplex-shielded pruning |
| `cerebro-mcp` | **55** | `agy` `server/discover` + `initialize` handshake, byte-safe 32 MiB framing, all 67 tool contracts, caller-alias strictness, panic isolation, audit trail |
| `cerebro-api` | **10** | Loopback/CSRF/token security guards, PCA 2D layout, `/stats` top-level `jepa`, `l5` &amp; `topology` telemetry, SSE &amp; recall filtering |
| `cerebro-cli` | **3** | Subcommand argument parsing &amp; non-destructive soft-delete / session / procedure CLI contracts |
| `ui-slint` (`cerebro-ui`) | **10** | UTF-16 FNV-1a star placement parity with `ui-web/`, star/edge ranking, 2-hop trace preparation |
| **Workspace Total** | **365** | Enforced on every PR via GitHub Actions CI |

---

## Documentation Map

| Document | Scope |
| :--- | :--- |
| [**Live Web Showcase (`GitHub Pages`)**](https://buckster123.github.io/CerebroCortex-RS/) | Interactive Lucida night-sky architecture explorer &amp; live telemetry board (`site/`) |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Deep cognitive math, 13-table SQLite schema, 8-phase Dream reference &amp; 67-tool map |
| [`docs/CHARTER.md`](docs/CHARTER.md) | Binding architectural &amp; licensing decisions (`D1`–`D18`) |
| [`docs/UI-DESIGN.md`](docs/UI-DESIGN.md) | Lucida 5-lens Canvas2D web &amp; native Slint observatory specification |
| [`docs/jepa/GROUNDING_MAP.md`](docs/jepa/GROUNDING_MAP.md) | Micro-JEPA `CJEP` binary codec, 8-slot `TransitionCondition` &amp; numerical guards |
| [`docs/gotchas.md`](docs/gotchas.md) | Failure-earned engineering invariants across MCP, `sqlite-vec`, JEPA, L5, Topology, Inference &amp; UI |
| [`BACKLOG.md`](BACKLOG.md) | Shipped slice execution ledger (`S0..S2d`, `J0..J4`, `L0..L4`, `T0..T3`, `I0..I4`) |

## Colony Ecosystem

- **[`ApexOS-RS`](https://github.com/buckster123/ApexOS-RS)** — Pi-native &amp; Linux autonomous agent runtime (`agentd` hosts `cerebro-mcp` via `plugins.toml`)
- **[`Hadron-RS`](https://github.com/buckster123/Hadron-RS)** — Cybernetic particle-accelerator coding &amp; verification harness (`hadron-cerebro` beam-isolated memory adapter)
- **[`Prefrontal-RS`](https://github.com/buckster123/Prefrontal-RS)** — Multi-repo project garden index &amp; colony health dashboard (`/api/cortex` consumer)
- **[`CerebroCortex`](https://github.com/buckster123/CerebroCortex)** — Original Python reference implementation &amp; source of the activation math fixtures

## License

Core crates (`cerebro-infer`, `cerebro`, `cerebro-mcp`, `cerebro-api`, `cerebro-cli`) and `ui-web/` are MIT-licensed — see [`LICENSE`](LICENSE). The optional isolated native desktop observatory [`ui-slint/`](ui-slint/README.md) (`cerebro-ui`) is subject to Slint's desktop licensing terms and is never linked by core crates (`CHARTER.md` `D8`).
