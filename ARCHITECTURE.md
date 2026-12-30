# CerebroCortex-RS — Architecture

> Reference doc for anyone implementing a slice or reviewing a PR.  
> Operating charter & binding locks: [`GEMINI.md`](GEMINI.md) · [`docs/CHARTER.md`](docs/CHARTER.md) · [`docs/gotchas.md`](docs/gotchas.md)  
> Python original: `../CerebroCortex` (read-only reference — do not modify).

---

## Overview

CerebroCortex is a brain-analogous AI memory system. It models six memory types (`episodic`, `semantic`, `procedural`, `affective`, `prospective`, `schematic`) across four durability layers (`sensory`, `working`, `long_term`, `cortex`) using:

- **ACT-R base-level activation** — `B(t) = ln(Σ t_k^{-d})` (deterministic recency + frequency decay) mapped through a logistic retrieval probability `P(A) = sigmoid((A - τ) / s)`
- **FSRS retrievability** — `R(t, S) = (1 + t / 9S)^{-1}` — spaced-repetition power-law forgetting curve
- **Spreading activation** — Collins & Loftus undirected 2-hop BFS (`0.6` decay/hop, 50-new-node growth cap, `0.05` threshold)
- **9 brain-region engines** + **`cerebro-infer` pure-Rust `Separated Q8_0` SIMD / Vulkan UMA / Blackwell CUDA inference substrate (`D18`–`D25`)** (`BgeSmallEncoder`, multi-width Matryoshka `BertJepaEncoder`, `ClipVitB32Encoder` `512d`/`1536d`, `VlJepaPredictor`, `AudioJepaEncoder`, `MtsJepaEncoder`, `MtsSpinorEncoder`, `WernickeRouter`, `StriatumTrm`, `BrocaFidDecoder`, `PulvinarSlots`, `CerebellumMeanFlow`, `PurkinjeWorldModel`) + **`jepa` pure-Rust Micro-JEPA & Platonic Stiefel hub** (`associative_v1`, `cerebellum_v1`, closed-form Stiefel Orthogonal Procrustes + Sinkhorn OT `arch_version = 4` bridges `vision_bridge_v1`, `audio_bridge_v1`, `soma_bridge_v1` + Epps–Pulley `SIGReg`) + **zero-DDL Layer-5 pyramidal cortical plasticity (`activation/l5.rs`, `D16`)** + **`AutoDensity`-gated pure-Rust directed flag-complex & cavity topology (`topology/`, `D17`, `D22`, Nano-tier enabled)** + **opt-in $(S^2)^C$ / $\tilde{S}^{383}$ / $SO(4)$ Spinor-Cybernetics (`D21`, `D22`)** + **real-time `/dev/shm` `SpinalShm` closed-loop robotics sub-cortex (`robotics.rs`, `D25`)** + **9-format `ingest`** & **`vision`** omni-modal pipelines
- **8-phase dream engine** — memory consolidation, Micro-JEPA training, nascent-spine turnover, adaptive hyper-associative offline REM latent rollouts, & Darwinian skill evolution (4 algorithmic + 4 LLM-assisted)
- **Lucida dual-observatory** — 5-lens Canvas2D web UI (`ui-web/`, embedded in `cerebro-api`) + native Slint mirror (`ui-slint/`, binary `cerebro-ui`)

### `remember` / `recall` pipeline

```mermaid
flowchart LR
    subgraph remember
        TH["Thalamus\nsalience & size gate\n+ exact-content dedup"] --> AM["Amygdala\nvalence & arousal"]
        AM --> TE["Temporal\nconcepts & bigrams"]
        TE --> EMB["cerebro-infer\n384-d BGE Q8_0 SIMD (lock-free)"]
        EMB --> AL["Auto-Link\ntags · concepts · valence"]
    end
    subgraph storage
        SQ[("SQLite\ncerebro.db (truth)")] --- VE["cerebro-ann (memories_ann)\nRaBitQ + Q8_0 (0 SQLite locks)\n+ FTS5 RRF + vision_embeddings"]
        SQ --- GR["petgraph\nin-memory cache"]
        SQ --- SP["cerebro-spinal\n3.7µs HotHazardSlab + SPSC WAL\n+ /dev/shm seqlock IPC"]
    end
    subgraph recall
        SEED["Vector / FTS5\n+ JEPA Phantom Hop"] --> SPR["Spreading Activation\n2-hop BFS + trace"]
        SPR --> PF["Prefrontal\nS_base · g_L5 · g_topo"]
        PF --> Reinf["ACT-R / FSRS\n+ link traversal stamp"]
    end
    remember --> storage --> recall
```

### 8-phase Dream consolidation (`DreamEngine::run_cycle` execution order)

```mermaid
flowchart LR
    P1["① SWS Replay\nalgorithmic"] --> P2["② Pattern Extraction\nLLM"]
    P2 --> P3["③ Schema Formation\nLLM (episodes + skills)"]
    P3 --> P4["④ Variation\nLLM (mutate + merge)"]
    P4 --> P5["⑤ Emotional Reprocessing\nalgorithmic"]
    P5 --> P6["⑥ Skill Competition\nalgorithmic (Wilson LB)"]
    P6 --> P7["⑦ Pruning\nalgorithmic"]
    P7 --> P8["⑧ REM Recombination\nLLM + Micro-JEPA offline"]
```

*(Note: `skill_competition` runs immediately before `pruning` so dominated rival procedures demoted to the `0.25` salience floor can be retired in the same dream cycle.)*

---

## Workspace layout (9 Cargo members + `ui-web/`)

```text
CerebroCortex-RS/
├── Cargo.toml                        # Workspace (9 members: 8 MIT core + ui-slint)
├── Cargo.lock                        # Committed for reproducible x86_64 & Pi 5 builds
├── GEMINI.md                         # Primary agent & developer operating charter
├── ARCHITECTURE.md                   # This file
├── BACKLOG.md                        # Active slice ledger (S0..S2d, J0..J4, L0..L4, T0..T3, I0..I4, P0..P4, B0..B5, SP1..SP5d, E1..E5, K0..K3, L0..L3, M0..M3)
├── CONTRIBUTING.md                   # PR & contribution guide
├── LICENSE                           # MIT (core crates; see ui-slint/README.md for Slint binary terms)
├── paper/                            # 18-page hardware-grounded LaTeX manuscript (main.pdf, main.bbl) & provenance results/*.json
├── docs/
│   ├── CHARTER.md                    # Binding decisions D1-D25
│   ├── gotchas.md                    # Failure-earned sharp-edges ledger
│   ├── klm/                          # RFC-KLM-00..03 RaBitQ ANN, SpinalBus, cerebro-foundry & Robotics (D23-D25)
│   ├── UI-DESIGN.md                  # Lucida 5-lens observatory charter & field notes
│   ├── MAKEOVER_REVIEW_AND_JEPA_PLAN.md
│   ├── spinor-trm/                   # GROUNDING_CONTRACT.md for D21 Spinor-Cybernetics & striatum-trm-v1
│   ├── language-center/              # RFC-BROCA-00..02 Onboard Wernicke-1.5M + Broca-32M FiD & --profile=slm
│   ├── platonic/                     # RFC-PLATONIC-00..02 Stiefel Procrustes, somatic columns & CUDA Foundry
│   ├── jepa/                         # Locked Micro-JEPA GROUNDING_MAP.md contract
│   ├── reviews/                      # Adversarially verified codebase audits
│   ├── archive/                      # Historical bootstrap & backport ledgers
│   └── ideas/                        # Topology findings & RFC-JEPA-00..04 specs
├── crates/
│   ├── cerebro-infer/                # Pure-Rust inference substrate (MIT, D18-D21) — zero ort-sys / tokenizers / OpenSSL
│   │   ├── src/
│   │   │   ├── lib.rs                # PrecisionMode, InferError, public encoder/SLM/spinor/GPU exports
│   │   │   ├── pack.rs               # 64-byte-aligned Separated Q8_0 / F16 .safetensors packer (__metadata__ preserved)
│   │   │   ├── arena.rs              # 4-slot ScratchArena pool (zero per-call heap churn)
│   │   │   ├── spinor.rs             # 3D R_Cayley BAOAB, Glial ball squash & AdaptiveSpinorBlock (SP3)
│   │   │   ├── tokenizer/            # Pure-Rust WordPieceTokenizer (UTF-8 byte offsets) & ClipBpeTokenizer
│   │   │   ├── kernels/              # AVX512_VNNI VPDPBUSD, AVX2+FMA, ARM64 NEON sdot, scalar, (S^2)^C W8A8, flash_attention_cpu
│   │   │   ├── gpu/                  # Opt-in CubeCL 0.12 CUDA & Vulkan backends, runtime libcuda dlopen, discrete/UMA DispatchPolicy
│   │   │   └── models/               # BgeSmall, BertJepa, ClipVitB32, VlJepa, AudioJepa, MtsJepa, MtsSpinor, Wernicke, Broca, StriatumTrm, Pulvinar, CerebellumMf, PurkinjeWm
│   │   └── benches/
│   │       └── bge_bench.rs          # Criterion Separated Q8_0 SIMD benchmarks
│   ├── cerebro-ann/                  # Pure-Rust centered RaBitQ (`[u64; 6]` POPCNT + tau_k) + Separated Q8_0 SIMD ANN (MIT, D23)
│   ├── cerebro-spinal/               # Zero-crate lock-free nervous bus — CachePadded, TripleBuffer/AtomicPodCell, SpscRing, HotHazardSlab & /dev/shm IPC (MIT, D23)
│   ├── cerebro-foundry/              # Isolated 100%-Rust organ training engine — tape-free VJP + dual-number JVP, Muon/AdamW, S3R-EC, cubek-matmul GPU GEMMs & Q8/CJEPv4 exporters (MIT, D24)
│   ├── cerebro/                      # Library — cognitive core (MIT)
│   │   ├── src/
│   │   │   ├── lib.rs
│   │   │   ├── types.rs              # Enums + MemoryId/AgentId + VisibilityScope
│   │   │   ├── config.rs             # Tunable cognitive constants + BrainTier + env config
│   │   │   ├── cortex.rs             # CerebroCortex coordinator + RecallTrace + 384d/512d/1536d vision search
│   │   │   ├── bootstrap.rs          # Read-only ownership-prioritized cognitive_bootstrap (IT/PT router)
│   │   │   ├── infer_hub.rs          # Offline $HF_HOME discovery + rustls-tls fetcher (BAAI/CLIP + buckmazzta/cerebro-models)
│   │   │   ├── llm.rs                # Unified LLM client (Gemini v1beta SSE, OpenAI-compat/ApexRouter, Anthropic, Ollama)
│   │   │   ├── ingest.rs             # 9-format ingest_file pipeline (text/html/md/json/csv/pdf/image/wav/mts)
│   │   │   ├── vision.rs             # Tiered VLM captioning + pure-Rust CLIP (512d & 1536d Platonic) & 384d VL-JEPA
│   │   │   ├── jepa/                 # Pure-Rust Micro-JEPA & Stiefel bridges (mlp, loss, sigreg, procrustes, sinkhorn, codec, trajectory, cerebellum_mlp)
│   │   │   ├── topology/             # Pure-Rust directed flag complex, mod-2 (β0, β1) homology & cavity scanner (D17)
│   │   │   ├── models/               # MemoryNode, StrengthState, AssociativeLink, Episode, Agent
│   │   │   ├── activation/           # actr.rs, fsrs.rs, spreading.rs, l5.rs (apical-basal gating), mod.rs (recall_score)
│   │   │   ├── storage/              # StorageCoordinator, sqlite/* submodules, GraphStore, VectorStore
│   │   │   └── engines/              # thalamus, amygdala, temporal, hippocampus, association,
│   │   │                             # cerebellum, prefrontal, neocortex, dream
│   │   ├── benches/
│   │   │   ├── activation_bench.rs   # Criterion cognitive math benchmarks
│   │   │   └── jepa_bench.rs         # Criterion Micro-JEPA forward & epoch benchmarks
│   │   └── tests/
│   │       ├── integration_test.rs   # 12 build-order & DB-migration gate tests
│   │       └── fixtures/
│   │           └── activation.json   # Python ground-truth numeric fixtures
│   ├── cerebro-mcp/                  # 67-tool JSON-RPC 2.0 MCP-over-stdio binary
│   │   └── src/                      # main.rs, transport.rs, tools.rs, dispatch/{mod,memory_ops,cognitive_ops,tests}.rs
│   ├── cerebro-api/                  # axum 0.8 REST API (:8765) + embedded Lucida web UI
│   └── cerebro-cli/                  # clap CLI (`cerebro`)
├── ui-web/                           # Lucida 5-lens web observatory (index.html, app.js, style.css)
├── ui-slint/                         # `cerebro-ui` native Slint observatory (src/main.rs, logic.rs, ui/main.slint)
├── site/                             # GitHub Pages Lucida interactive showcase (index.html, telemetry.json)
├── deploy/                           # Systemd service unit(s)
└── scripts/
    ├── backup-cerebro.sh             # WAL-safe multi-brain backup capsule script
    ├── install-local.sh              # Unified release binary installer (target/release + ~/.local/bin + optional --system)
    ├── telemetry-snapshot.sh         # Live FORGE brain cortex_stats -> README & site/telemetry.json updater
    ├── gen_activation_fixtures.py    # Python parity fixture generator
    ├── foundry/                      # Blackwell RTX 5090 Platonic Good-View, LeJEPA/SIGReg & Stiefel CJEP v4 scripts
    └── topo/                         # Persistent-homology / H0 graph topology scripts
```

---

## Core types & scoping

### Memory types, layers, and visibility

```text
MemoryType:  Episodic | Semantic | Procedural | Affective | Prospective | Schematic
MemoryLayer: Sensory (transient) | Working (active) | LongTerm (consolidated) | Cortex (permanent)
Visibility:  Private (agent-only) | Shared (all agents, default) | Thread (thread-scoped)
LinkType:    Temporal | Causal | Semantic | Affective | Contextual | Contradicts | Supports | DerivedFrom | PartOf
```

### `VisibilityScope`

Every SQL query and graph traversal carries a `VisibilityScope`:

```rust
pub struct VisibilityScope {
    pub agent_id: Option<AgentId>,
    pub shared_only: bool, // Federation scope: strictly `visibility = 'shared'` only
}
```
- `VisibilityScope::global()` (`agent_id: None, shared_only: false`) — unrestricted admin view (`1=1`).
- `VisibilityScope::for_agent(id)` — caller's `Private` memories plus `Shared` commons.
- `VisibilityScope::shared_only()` — federation/public view (`visibility = 'shared'` only).

---

## Activation & ranking math

All numeric parameters use `f32` and match Python ground-truth fixtures within `1e-4`.

1. **ACT-R base-level activation (`activation/actr.rs`):**
   - `B(t) = ln( Σ t_k^{-d} )` (`d = 0.5`, `t_k >= 1.0s`, up to `MAX_STORED_TIMESTAMPS = 50` recent accesses; deterministic).
   - Combined with spreading activation `A(t) = B(t) + associative` and mapped to `[0, 1]` via `recall_probability(A) = 1 / (1 + exp(-(A - τ) / s))` (`τ = 0.0`, `s = ACTR_NOISE = 0.4`).
2. **FSRS forgetting curve (`activation/fsrs.rs`):**
   - `R(t, S) = (1 + t / (9 × S))^{-1}` (`t` in days, `S` in `[0.1, 365.0]`).
   - Recall reinforcement updates stability via `SInc = exp(11 - D) × S^{-0.2} × (exp((1 - R) × 9) - 1)`; lapses scale `S × 0.3 × (11 - D)^{0.2}`.
3. **Link conductance & decay (`models/link.rs` vs `activation/spreading.rs`):**
   - `AssociativeLink::effective_weight(now, H)` decays from `last_traversed.unwrap_or(created_at)` via `(1 + age_days / (9 × H))^{-1}` (`H = 30` days $\implies 0.9\times$ at 30d, `0.5\times` at 270d).
   - `spreading::decayed_link_weight` deliberately leaves `last_traversed == None` links un-decayed (Python `spreading.py` parity) and begins aging once traversed/stamped.
4. **Combined recall score & Layer-5 apical-basal coincidence (`activation/mod.rs`, `activation/l5.rs`, `D16`):**
   - Basal feed-forward score: `S_base = 0.35 × vector_sim + 0.30 × activation_prob + 0.20 × fsrs + 0.15 × salience`
   - When Layer-5 plasticity is enabled (`CEREBRO_L5_ENABLED=true`) and `S_base >= basal_floor` (`0.18` anti-hallucination gate), apical tuft alignment against the caller's working trajectory ($A_{\text{traj}}$) and open `Prospective` intentions ($A_{\text{goal}}$) applies a bounded burst multiplier $g_{\text{L5}} \in [1.0, 1 + \lambda_{\text{burst}}]$ (unclamped monotonic sort $S_{\text{base}} \cdot g_{\text{L5}}$, clamped to `[0.0, 1.0]` on the wire, logging `RecallTrace.apical_bursts`).
   - Layer-5 cortical plasticity also governs:
     1. **Two-stage nascent-spine LTP & turnover:** Speculative REM bridges (`traversal_count == 0`, `last_traversed != None`, `weight <= 0.35`) survive BFS splash un-reinforced, graduate to `>= 0.55` on direct or 2-hop-assist `top-k` recall (`audit_log` `l5_spine_ltp`), or prune after `spine_ttl_days` (`7d`) in Dream Phase 7 (`PhaseResult.spines_pruned`).
     2. **One-shot BTSP plateau & Procedural RPE:** Trial-1 `LongTerm` + `3.5x` FSRS stability when `surprise_z >= 2.5` & `arousal >= 0.65` (`metadata.l5_plasticity = "btsp_plateau"`), plus signed `cerebellum_v1` procedural RPE ($\delta_{\text{rpe}}$ breakthrough boost vs. `l5_rpe_alert` FSRS lapse).
     3. **IT/PT `cognitive_bootstrap` routing:** Reserves token budget for **PT Action Directives** (`intentions`, `[BTSP]`/`[RPE alert]` hazards, context-ranked `procedures`) ahead of **IT World Context** (`sessions`, `skills`, `memories`) and exposes top-level `/stats.l5` telemetry.
5. **Directed flag-complex & cavity topology (`topology/complex.rs`, `topology/cavities.rs`, `D17`):**
   - **Waking active-subgraph coherence (`T2`):** Projects up to `128` scope-visible recalled vertices onto a `u128` directed flag complex (`!Affective && !Contradicts`, canonical reciprocal arrow resolution, `WAKING_SEMANTIC_MIN_RAW_WEIGHT = 0.50`), computes exact $\mathbb{F}_2$ $(\beta_0, \beta_1)$ homology (`RecallTrace.topology`), and scales unclamped rankings by $S_{\text{base}} \cdot g_{\text{L5}} \cdot g_{\text{topo}}$ (positional sink `1.35`, source-apex `1.25`, interior `1.00`; strict `1.0` for $d_{\max} \le 1$).
   - **Sleep cavity contraction & simplex shielding (`T1`, `T3`):** Target-wedge cavity scanning detects unconed 1D diamonds, 3-cycles, and 2D octahedral cavities; Dream Exec #3 Pass (c) synthesizes self-terminating `Schematic` source-cones (`S --DerivedFrom(0.7)--> B`), Exec #8 mints opposite-pole REM chords, Exec #7 splits nascent-spine TTL by triangle shielding (`3.5d` maximal 1-simplex vs. `10.5d` triangle-shielded) and prunes stale `<= 0.40` `Semantic` maximal 1-simplex weeds (`D5` owner-guarded), and `GraphStore::generation` caches `/stats.topology`.
6. **Omni-modal 5-column Platonic hub & closed-form Stiefel bridges (`jepa/procrustes.rs`, `jepa/sinkhorn.rs`, `D19`):**
   - **Five cortical columns, one `vec0` hub:** `Text` (`BgeSmallEncoder` `384d` or Matryoshka `BertJepaEncoder` `384d ⊂ 768d`), `Vision` (`1536d` independent unit-RMS `[CLS ; mean_patch]` tap + 8-frame nuisance-canceling burst), `Audio` (`384d` `AudioJepaEncoder` `16 kHz` `.wav` log-mel `16×16` ViT), `Soma` (`256d` `RevIN` `MtsJepaEncoder` + acute `L3` BTSP hazard plateau), and `Action` (`cerebellum_v1`).
   - **Closed-form Stiefel Orthogonal Procrustes + Sinkhorn OT:** Pure-Rust tall `f64` One-Sided Jacobi Thin SVD solves $Q^\star = \arg\min_{Q \in \mathcal{V}_d(\mathbb{R}^D)} \|Z_{\text{mod}} Q - Z_{\text{hub}}\|_F^2$ with exact isometric columns ($Q^\top Q = I_d$, $\|Q^\top Q - I\|_F < 10^{-6}$), persisted cone means $(\mu_{\text{in}}, \mu_{\text{out}})$, analytical matched decoder noise $\sigma = \sqrt{\max(\bar{c}, 0.05)^{-2} - 1}$, and 25-step log-domain Sinkhorn OT unpaired refinement (`CJEP` `arch_version = 4` in `vision_bridge_v1`, `audio_bridge_v1`, and `soma_bridge_v1`, published in [`buckmazzta/cerebro-models`](https://huggingface.co/buckmazzta/cerebro-models) and exposed via `/stats.platonic`).

---

## Storage architecture

**SQLite is the single source of truth** (`WAL` mode + `PRAGMA data_version` cross-process cache invalidation):

- **Tables in `cerebro.db`:**
  - `memories` — 20 columns (content, type, layer, salience, JSON `tags`, `agent_id`, `visibility`, `thread_id`, emotion fields, timestamps, `access_count`, JSON `access_times`, `fsrs_*`, JSON `metadata`, `embedding` BLOB, `deleted_at`)
  - `memories_fts` — external-content FTS5 virtual table kept in sync for live (`deleted_at IS NULL`) rows by triggers
  - `memories_ann` & `memories_ann_meta` — pure-Rust `cerebro-ann` (`RaBitQ` `64B` 1-cache-line sign/bound block + `432B` `Separated Q8_0` row + dataset centroid/seed, `D23`; legacy `sqlite-vec` `memory_vectors*` virtual & shadow tables auto-rescued and evicted on boot)
  - `vision_embeddings` — `512d` CLIP or `1536d` Platonic `[CLS ; mean_patch]` image embeddings + `image_path`
  - `links` — `(source_id, target_id, link_type)` PK with `weight`, `created_at`, `last_traversed`, `traversal_count`
  - `memory_versions` — pre-edit content/tags/salience/visibility snapshots for undo (`restore_version`)
  - `episodes` & `episode_steps` — sequential episodic trajectories
  - `agents` — registered colony agent profiles
  - `graph_layout` — cached 2D PCA coordinates (`[-1, 1]^2`) for Lucida
  - `jepa_models` — `CJEP` little-endian weight blobs & rolling loss/surprise baselines (`associative_v1`, `cerebellum_v1`, and closed-form `StiefelBridge` `arch_version = 4` docks `vision_bridge_v1`, `audio_bridge_v1`, and `soma_bridge_v1`)
  - `procedure_outcomes` — context-tagged procedural execution ledger (`(context_embedding, success)`) for `cerebellum_v1`
  - `dream_reports` — JSON-serialized per-cycle consolidation reports
  - `audit_log` — append-only mutation ledger (powers `query_audit` and Lucida's Live `/events` SSE stream)
  - `schema_version` — tracks one-time Python `cerebro.db` in-place migration (`version = 100`)

---

## Dream engine (8-phase consolidation & exo-evolution)

| Exec # | Phase (`PhaseResult.phase`) | Type | Description |
| :---: | :--- | :--- | :--- |
| 1 | `sws_replay` | Algorithmic | Replay unconsolidated episodes (`episodes.consolidated` watermark), strengthen temporal links, train Micro-JEPA `associative_v1`, fit closed-form Stiefel Procrustes + Sinkhorn OT `vision_bridge_v1` (`D19`), and calibrate surprise $(\mu_e, \sigma_e^2)$ |
| 2 | `pattern_extraction` | LLM | Cluster topical memories $\rightarrow$ reusable `Procedural` memories (with semantic rediscovery reinforcement & `DerivedFrom` cone links) |
| 3 | `schema_formation` | LLM | Abstract episodes $\rightarrow$ `Schematic` principles, distil proven procedure clusters $\rightarrow$ `skill` schemas, & synthesize `Schematic` source-cones over unconed topological cavities (`cavity_schemas_formed`) |
| 4 | `variation` | LLM | Refine struggling procedures (`dream_mutated`) & merge strong same-niche pairs (`dream_merged`) |
| 5 | `emotional_reprocessing` | Algorithmic | Re-evaluate emotional valence/arousal across episodic memories |
| 6 | `skill_competition` | Algorithmic | Rank same-niche procedures by 95% Wilson lower bound (`skill_champion` / demotion) and train action-conditioned `cerebellum_v1` over `procedure_outcomes` |
| 7 | `pruning` | Algorithmic | Soft-delete stale isolated low-salience `Sensory` rows, `prune_candidate` procedures, simplex-shielded expired nascent spines (`3.5d` / `10.5d`), and stale `<= 0.40` `Semantic` maximal 1-simplex weeds (`maximal_1simplices_pruned`) |
| 8 | `rem_recombination` | Algorithmic / LLM | Opposite-pole cavity chord closure (`cavity_chords_minted`) + 2/3-hop Micro-JEPA latent rollout (`CausalLink -> AnalogicalBridge`, minting tentative nascent bridges offline) + LLM cross-graph discovery |

Pre-phase maintenance auto-closes stale episodes (`24h`) and enforces configurable retention caps (`CEREBRO_RETAIN_VERSIONS=10`, `_DREAM_REPORTS=90`, `_AUDIT_ROWS=20000`).

---

## MCP server (`cerebro-mcp` — 67 tools)

`cerebro-mcp` exposes all **67 tools** over newline-delimited JSON-RPC 2.0 (`"2024-11-05"`) on `stdin`/`stdout` (`stderr` for `tracing`):

- **Core (7):** `remember`, `memory_store`, `recall`, `memory_search`, `get_memory`, `update_memory`, `delete_memory`
- **Association & Graph (5):** `associate`, `memory_neighbors`, `common_neighbors`, `find_path`, `check_near_duplicates`
- **Session & Thread (4):** `session_save`, `session_recall`, `get_thread_memories`, `prune_thread`
- **Episodic (6):** `episode_start`, `episode_add_step`, `episode_end`, `get_episode`, `get_episode_memories`, `list_episodes`
- **Dream (2):** `dream_run`, `dream_status`
- **Prospective (3):** `store_intention`, `list_intentions`, `resolve_intention`
- **Procedural (4):** `store_procedure`, `list_procedures`, `find_relevant_procedures`, `record_procedure_outcome`
- **Analytics & Audit (9):** `emotional_summary`, `activation_curve`, `activation_heatmap`, `activation_at_risk`, `memory_health`, `cortex_stats`, `memory_graph_stats`, `audit_summary`, `query_audit`
- **Tags (5):** `find_by_tags`, `list_tags`, `delete_tag`, `rename_tag`, `merge_tags`
- **Schemas (4):** `create_schema`, `list_schemas`, `find_matching_schemas`, `get_schema_sources`
- **Multi-Agent (6):** `register_agent`, `list_agents`, `share_memory`, `send_message`, `check_inbox`, `list_threads`
- **Multimodal & Bootstrap (5):** `cognitive_bootstrap`, `ingest_file`, `describe_image`, `search_vision`, `export_memories`
- **Trash & Versioning (7):** `list_deleted`, `restore_memory`, `purge_memory`, `bulk_delete`, `purge_all_deleted`, `get_memory_versions`, `restore_version`

---

## Onboard Language Center & `--profile=slm` 3-Verb Relay (`CHARTER.md` `D20`, `docs/language-center/`)

Alongside the canonical 67-tool surface (`--profile=full`), `CerebroCortex-RS` provides a zero-API-key onboard language & tool-compilation center (`crates/cerebro/src/{ops,relay}`, `crates/cerebro-infer/src/models/{wernicke,broca,broca_fsm}.rs`):

1. **Unified 67-Tool Dispatcher & 3-Tier Blast-Radius Firewall (`ops/`):**
   - Partitions all 67 tools into **`38 Read + 17 Write + 12 Guarded = 67`** with kernel-level `ExecMode::{FullMcp, RelayReadOnly, RelayMutate { allow_guarded }}` enforcement (`RelayReadOnly` runs non-rehearsing `recall_readonly`, canonicalizes `CEREBRO_RELAY_ALLOW_INGEST_ROOTS` via `std::fs::canonicalize`, and blocks every mutation).
   - `Guarded` operations pause behind a tamper-proof `PendingGuardedPlan` (`confirm_id` 6-hex token, FNV-1a `plan_hash`, 5-minute TTL) isolated per `(VisibilityScope, session_id)`.
2. **Stage 1 `WernickeRouter` (`~1.5M`) $\to$ Stage 2 `BrocaFidDecoder` (`~32.4M` FiD):**
   - Taps `BertJepaEncoder::encode_tokens_and_cls` (`[L, 384]` pre-pool states + raw UTF-8 `encode_with_offsets` byte spans, `0` duplicate BGE passes; lazy dedicated `BAAI/bge-small-en-v1.5` fallback when `CEREBRO_EMBED_MODEL` differs).
   - `WernickeRouter` executes `< 1 ms` hierarchical family/opcode/escalation classification and `O(L)` suffix-max bilinear UTF-8 span extraction (`(0, 0)` `[CLS]` unused-slot sentinel).
   - `BrocaFidDecoder` (`8L`, `512d`, `8Q/2KV` `4:1` GQA `head_dim = 64`, NeoX `1D RoPE`, `SwiGLU` `1536`, self-contained weight-tied `[30656, 512]` `Separated Q8_0` `lm_head.weight` with $\sqrt{d_{\text{model}}}$ input scaling, pre-projected FiD `Cross-KV`, 2-slot `BrocaArena`, `BrainTier` decode semaphore, and per-token `is_cancelled`) runs compile-time `PlanFsm` `<BOS_PLAN>` bytecode generation (`0` invalid parses) and `<BOS_CHAT>` grounded `<CITE_0..7>` / `<ABSTAIN_NO_MATCH>` streaming synthesis (degrading gracefully to `extractive.rs` MMR + `rule_lite` when weights are absent).
3. **Three Unified Consumer Surfaces:**
   - **MCP (`cerebro-mcp --profile=slm` / `CEREBRO_MCP_PROFILE=slm`):** `cerebro_ask` (`Read`), `cerebro_save` (`Read + Write`), and `cerebro_act` (`Read + Write + Guarded preview` with optional `steps?: Vec<String>` executed under Two-Phase Atomic `Compile-All -> Guard-Check-All -> Execute-All` + SQLite `$ACTIVE_EPISODE` / `$INTENT_0..3` hydration, `D22` `E3`), cutting MCP schema overhead by `-93.5%` (`2.06 KB` vs `31.9 KB`) while preserving `100%` NPU prefix-cache hits.
   - **REST & SSE (`cerebro-api`):** `POST /api/relay` (JSON), `POST /api/chat` (chunked SSE `event: plan|token|citation|confirm_required|done` with `CancelOnDrop` disconnect abort), and `/stats.language_center`.
   - **Lucida Web Observatory (`ui-web/`):** Collapsible `"Ask Cortex"` console drawer (`?open=ask`, `ASK · READ-ONLY` vs `COMMAND · R/W`, inline op pills, `[CONFIRM]/[CANCEL]` bar, and clickable `[#id]` citation chips wired to `focusCitedMemory`).

---

## Opt-In Spinor-Cybernetics & `striatum-trm-v1` Sub-Cortex (`CHARTER.md` `D21`, `docs/spinor-trm/GROUNDING_CONTRACT.md`)

All five `D21` bounded-manifold extensions default to `false` in `SpinorConfig` so Python `activation_fixtures` (`1e-4` parity), the 67-tool MCP contract (`D3`), and Nano FTS5-only mode (`D4`) remain untouched until opted in:

1. **Cone-Centered $\tilde{S}^{383}$ Spin-Glass Spreading & Dream Tension (`SP1`, `CEREBRO_SPINOR_SPREADING`, `CEREBRO_SPINOR_DREAM_TENSION`):** Riemannian `BAOAB` geodesic relaxation (`activation/spin_glass.rs`) with $C^1$ half-space orthogonal repulsion on `LinkType::Contradicts` / rival procedures, post-settlement net-flux Lucida `TraceEvent`s, and `$0`/LLM Dream bond-frustration sensing.
2. **Split-Subspace $SO(4)$ Temporal Precession (`SP2`, `CEREBRO_SPINOR_PRECESSION`):** Keeps leading `0..288` in raw uncentered BGE coordinates ($\sqrt{0.75}$ energy) while cone-centering and rotating `288..384` ($\sqrt{0.25}$ energy) across `24` Two-Band 4D unit-quaternion blocks (`jepa/precession.rs`), persisting `precession_vec_b64` in `episodes.metadata` and guarding Dream Phase-2 (`0.86`) against false merges of causally reversed procedures.
3. **Zero-Reduction $(S^2)^C$ `W8A8` 4-Backend SIMD & `R_Cayley` `BAOAB` (`SP3`, `crates/cerebro-infer/src/spinor.rs`):** Constant activation scale $s_a = 1/127$ (`0` `absmax` scans, `0-ULP` `i32` parity across `Avx512Vnni` `VPDPBUSD`, saturation-safe `Avx2Fma`, inline-`asm!` `ArmNeonDot` `sdot`, and `Scalar`), including 16-slot L1D-tiled `gemm_s2_q8_l16` and zero-allocation `AdaptiveSpinorBlock`.
4. **Schema-Agnostic `F_MAX = 64` Streaming Somatic Organ (`SP4`, `SP5b`, `E4`, `CEREBRO_MTS_SPINOR`):** Post-lift-masked Galilean causal EMA + `54 KiB` 6-head Householder-Ewald gated delta recurrence + 5-tap chiral DMI ring (`models/mts_spinor.rs` $\to$ `256d` `soma_bridge_v1`, `mts-spinor-v1.1` `518.9 KiB`, `90.83%` zero-reembed MuJoCo regime `R@1` & `1.0000` overload `AUROC`, `75.8 µs/tick` Zen 5 `Avx512Vnni` / `216.6 µs/tick` physical Pi 5 `ArmNeonDot`) paired with the Two-Key (`d_cos < 0.15 && z_glial > 3.0`) L5 BTSP plasticity gate.
5. **Stage 1.5 `striatum-trm-v1.1` Sub-Cortex (`SP5`–`SP5d`, `E3`, `CEREBRO_STRIATUM_TRM`):** `2.53 MiB` `12,000`-step `[16, 384]` 2-layer weight-shared `Spinor-TRM-MLP` (`models/striatum_trm.rs`, `73.78%` Seg-2 exact, `33.40 dB` tick-15 static `W8A8` SNR vs `-1.52 dB` static `RMSNorm`, `0.000000` `INT32` x86-64 $\leftrightarrow$ Pi 5 `SDOT` parity) between `Wernicke-1.5M` and `Broca-32M` inside `LanguageCenterHandle`, running `2.09 ms` p50 `98.13%`-precision (`@0.90`) `43`-source `$STEP_OUT_0..2` DAG Mode A planning (`80.0%` overall / `70.0%` 3-step DAG live on 10W XDNA 2 NPU, `0` unsafe ops), `1.99 ms` p50 `NeedsBrocaProse` fast-bailout, and `100.0%`-precision Mode B FiD `<ABSTAIN>` (`@0.80`) / `98.19%` citation-recall filtering (`@0.72`, published on [`buckmazzta/cerebro-models`](https://huggingface.co/buckmazzta/cerebro-models) tag `v1.3.0-d22-empirical-closure`).

---

## Real-Time Predictive Sub-Cortical Robotics Organs (`CHARTER.md` `D25`, `docs/klm/phase_m_real_time_predictive_robotics_organs.md`)

`crates/cerebro/src/robotics.rs` (`cerebro spinal-mpc` & `cerebro spinal-bake-shards`) couples `cerebro-spinal` (`SpinalShm` `/dev/shm` `64 KiB` wait-free `64-bit` seqlock IPC @ `1.13 µs` + `HotHazardSlab` @ `3.73 µs` + `TripleBuffer`) with three pure-Rust sub-cortical organs trained entirely in `crates/cerebro-foundry`:

1. **`PulvinarSlots` (`models/pulvinar.rs`, `3.38 MiB` `W8A8`, `420.7 µs`):** Runs asynchronously on a dedicated `20–50 Hz` sensory worker publishing `[8, 384]` `(S^2)^{128}` causal object/terrain slots + `scene_384` from `BodyToCortexSlot.visor_rgb_32x32` + contact cues over `TripleBuffer` (`0` camera-frame jitter on the motor loop).
2. **`CerebellumMeanFlow` (`models/cerebellum_mf.rs`, `5.46 MiB` `Q8_0`/`F32`, `614.0 µs`):** Evaluates `NFE = 1` 1-step `MeanFlow` ($t = 1 \to r = 0$) conditioned on unit-RMS `[goal_384 ; soma_384 + w_kin * kin_32 ; scene_384]` across $K = 8$ parallel `16 × 8`-DoF action branches ($\mathbf{e}_0 = \mathbf{0}$ zero-chatter nominal mode + antithetic capture-step / crouch-brace / stall-unload probes).
3. **`PurkinjeWorldModel` (`models/purkinje_wm.rs`, `2.08 MiB` `W8A8`, `1.81 ms`):** Pre-lifts shared slots `0..=11` & `15` once per tick, populates `Fast-LeWM` multi-horizon action-prefix slots `12..=14`, executes all `[8 × 16, 384]` (`128` rows) in L1D-pinned `(S^2)^{128}` `W8A8` shards, and arbitrates via 4-dim `head_risk`, 3-horizon `head_glial`, `384d` Hub goal cosine, and **`HotHazardSlab::probe_reflex`** (`0.75/0.25` nominal smoothing; instant `0`-lag override + impedance modulation on `HAZARD_VETO`), paired with a **16-tick dendritic Layer-5 BTSP eligibility ring** (`SpinalWalEvent::SomaticBtspSpike` $\to$ SQLite $\to$ `HotHazardSlab`, `10/10` Trial-1 pre-contact hazard avoidance with `0` weight updates in `Exp F`).
