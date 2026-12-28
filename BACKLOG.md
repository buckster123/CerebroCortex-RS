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
| **`J4`** | `feat/jepa-cerebellum-and-observatory` | `procedure_outcomes` supervision table (`J-S4`) + BCE-with-logits `cerebellum_v1` (`J-M6`) trained in Dream skill competition and blended in `ProceduralEngine::find_relevant_procedures`; optional `vision_bridge_v1` ($384 \rightarrow 512$ join over `vision_embeddings`, `PF-09`); additive Lucida telemetry (`J-S5`). | ✅ Merged (#42) |

---

## Phase D — Layer-5 Pyramidal Cortical Integration (`L0` – `L4`, `D16`)

| Slice | Branch | Core Capability & Verified Safeguards | Status |
| :--- | :--- | :--- | :---: |
| **`L0`** | `feat/l5-config-trajectory-peek-and-apical-math` | `L5Config` (`CEREBRO_L5_*` env knobs), side-effect-free `TrajectoryBuffer::peek_context_vector(&self, ...)`, pure two-compartment `apical_burst_multiplier` (`activation/l5.rs`, exact `1.0` below `basal_floor` anti-hallucination gate), and `CHARTER.md` `D16`. | ✅ Merged (#43) |
| **`L1`** | `feat/l5-waking-apical-basal-recall` | Scoped apical tuft context bundle ($A_{\text{traj}}$ cold/mature blend + $A_{\text{goal}}$ open `Prospective` embeddings), unclamped monotonic sort $S_{\text{base}} \cdot g_{\text{L5}}$ $\rightarrow$ `[0.0, 1.0]` wire clamp, and additive `RecallTrace.apical_bursts` (`J-S5`). | ✅ Merged (#44) |
| **`L2`** | `feat/l5-two-stage-spines-and-adaptive-rem` | Zero-DDL `AssociativeLink::is_nascent_spine()`, post-`top-k` 2-hop-assist waking spine-head LTP + BFS-splash protection + `l5_spine_ltp` audit provenance, `GraphStore` swap-safe edge helpers, 7-day nascent-spine turnover in Dream Exec #7 `pruning`, and adaptive hyper-associative 3-hop REM ($\eta_{\text{rem}}$) + unvisited-tail budget fallback in Exec #8 `rem_recombination`. | ✅ Merged (#45) |
| **`L3`** | `feat/l5-btsp-plateau-and-procedural-rpe` | Trial-1 BTSP plateau switch (`LongTerm` + `3.5x` FSRS stability when `surprise_z >= 2.5` & `arousal >= 0.65`, respecting explicit caller `salience`) and signed `cerebellum_v1` procedural RPE ($\delta_{\text{rpe}}$ breakthrough boost & incumbent `l5_rpe_alert` lapse). | ✅ Merged (#46) |
| **`L4`** | `feat/l5-it-pt-bootstrap-routing-and-telemetry` | Transparent trajectory peek in `find_relevant_procedures` (`D3`), ~30%–80% reserved PT Action-Directive budget (`H-13` `0.62` foreign cosine floor) vs. IT World Context + additive `"l5_routing"` in `cognitive_bootstrap`, and top-level `/stats.l5` telemetry (`J-S5`). | ✅ Merged (#47) |

---

## Phase E — Directed Simplicial & Cavity Topology (`T0` – `T3`, `D17`)

| Slice | Branch | Core Capability & Verified Safeguards | Status |
| :--- | :--- | :--- | :---: |
| **`T0`** | `feat/topo-config-headers-and-flag-complex` | `TopoConfig` (`CEREBRO_TOPO_*`, Nano-tier enabled), single-scan `SqliteStore::load_topology_headers` (`is_session_note` SQL flag), pure-Rust `topology/{complex,cavities}` (`!Affective && !Contradicts` projection, canonical reciprocal tie-break, `u128` active solver + exact $\mathbb{F}_2$ $(\beta_0, \beta_1)$ homology, `u32` global scanner, dual-threshold target-wedge cavity detector with 1-motif-per-pole-pair dedup, and `CHARTER.md` `D17`). | ✅ Merged (#51) |
| **`T1`** | `feat/topo-cavity-schemas-and-rem-chords` | Cavity-guided Dream Exec #3 Pass (c) `Schematic` source-cone synthesis (`S --DerivedFrom(0.7)--> B`, self-terminating `is_coned(B)`), Exec #8 opposite-pole REM chord closure (`MicroJepaPredictor` / `jaccard_out` Nano fallback), and Exec #2 `pattern_extraction` `DerivedFrom` cone links. | ✅ Merged (#52) |
| **`T2`** | `feat/topo-waking-simplicial-recall` | Zero-I/O `u128` active-subgraph simplicial coherence gain $g_{\text{topo}}$ (positional sink `1.35`, source-apex `1.25`, interior `1.00`; strict `1.0` for $d_{\max} \le 1$; `WAKING_SEMANTIC_MIN_RAW_WEIGHT = 0.50` common-noun clique guard) in `recall_with_embedding` & `recall_readonly` + additive `RecallTrace.topology` (`J-S5`). | ✅ Merged (#53) |
| **`T3`** | `feat/topo-simplicial-shielding-and-telemetry` | Simplex-shielded nascent-spine TTL (`3.5d` maximal 1-simplex vs. `10.5d` triangle-shielded) + surgical `<= 0.40` stale maximal 1-simplex weed pruning (`D5` owner guard) in Exec #7, and `GraphStore`-generation-cached top-level `/stats.topology` across MCP `cortex_stats` & REST `GET /stats`. | ✅ Merged (#54) |

---

## Phase F — Pure-Rust Inference Substrate, Vulkan UMA & `384d` `VL-JEPA` (`I0` – `I4`, `D18`)

| Slice | Branch | Core Capability & Verified Safeguards | Status |
| :--- | :--- | :--- | :---: |
| **`I0`** | `feat/infer-core-simd-and-tokenizers` | New `crates/cerebro-infer` crate: 64-byte-aligned `.q8.safetensors` packer (`Separated Q8_0` + `i16` block sums & `F16` lookup tables, atomic `tmp -> rename`), 4-slot `ScratchArena` pool, pure-Rust `WordPieceTokenizer` & `ClipBpeTokenizer`, and runtime-dispatched SIMD kernels (`AVX512_VNNI` `VPDPBUSD`, `AVX2+FMA`, ARM64 `NEON` `SDOT`, scalar, online-softmax `flash_attention_cpu<32/64>`). | ✅ Merged (#56) |
| **`I1`** | `feat/infer-bge-small-encoder` | Pure-Rust `BgeSmallEncoder` (`12L, 384d, head_dim=32`, `[CLS]` pool + L2 norm, skipping `pooler.dense`), verified against `BAAI/bge-small-en-v1.5` (`F32` `cosine = 1.000000`, `Q8_0` `cosine = 0.999846` across 100 live ONNX memories; `12.24 ms` `seq32` on Zen 5 `AVX512_VNNI`) + Criterion bench. | ✅ Merged (#57) |
| **`I2`** | `feat/infer-clip-hub-and-drop-fastembed` | Pure-Rust `ClipVitB32Encoder` (`[49, 3072]` patch-gather vision tower + `[50, 768]` patch export + 77-token causal EOS text tower), `rustls-tls` + local `$HF_HOME` cache packer (`infer_hub.rs`), full `EmbedderHandle` + `vision.rs` cutover, and **complete removal of `fastembed` (`ort-sys`, `tokenizers`, `onig_sys`, `openssl-sys`)** (`cerebro-mcp` `38 MiB -> 13 MiB` `-66%`). | ✅ Merged (#58) |
| **`I3`** | `feat/infer-cubecl-vulkan-uma` | Opt-in `vulkan` feature (`cubecl = "=0.12.0-pre.4"`, `cubecl-wgpu = "=0.12.0-pre.4"`, `cubek-matmul = "=0.4.0-pre.4"`, `default-features = false` + `rusqlite 0.41` unification), hardware GPU selector (explicitly rejecting `llvmpipe`), UMA resident weight handle cache, `#[cube]` `Separated Q8_0` & `F32` GEMM shaders, and `4-CU` Radeon 840M UMA `DispatchPolicy` (`1.00000000` live parity). | ✅ Merged (#59) |
| **`I4`** | `feat/infer-vl-jepa-and-sigreg` | `64`-aligned `VlJepaPredictor` (`50x768` ViT patches + `384d` query conditioning $\to$ `384d` BGE latent space, `RMSNorm` + `SwiGLU` + no-bias), collapse-free pure-Rust 17-point Epps–Pulley `SIGReg` regularizer (`jepa/sigreg.rs`) in Dream Exec #1 (`vision_bridge_v1`), `scripts/train_vl_jepa.py`, and direct visual-to-`384d` ingestion (`CEREBRO_VISION_MODE=auto|vl_jepa|clip`). | ✅ Merged (#60) |

---

## Phase G — Omni-Modal Platonic Exo-Brain, Stiefel Procrustes, Somatic Columns & CUDA Foundry (`P0` – `P4`, `D19`)

| Slice | Branch | Core Capability & Verified Safeguards | Status |
| :--- | :--- | :--- | :---: |
| **`P0`** | `feat/platonic-stiefel-procrustes-and-sinkhorn` | `CHARTER.md` `D19` + `docs/platonic/`; `SIGReg` 16× batch-scaling invariance test & `f64` `clip_grad_norm_in_place` spike/NaN guard; pure-Rust tall column-major `f64` One-Sided Jacobi Thin SVD (`jepa/procrustes.rs`, non-square $V U^\top$ vs. $U V^\top$ orientation + MGS nullspace completion + persisted $(\mu_{\text{in}}, \mu_{\text{out}})$ + analytical noise $\sigma$); 25-step log-domain Sinkhorn OT unpaired refinement (`jepa/sinkhorn.rs`); `StiefelBridge` `CJEP` `arch_version = 4` in `vision_bridge_v1` with seamless `v3` auto-upgrade & bidirectional `Modality <-> Hub` projection. | ✅ Merged (#61) |
| **`P1`** | `feat/platonic-vision-features-neon-and-bert` | Independent unit-RMS rescaled `[CLS ; mean_patch]` (`1536d`) tap + `encode_frame_burst` (8-frame nuisance-canceling mean) in `ClipVitB32Encoder` + `CEREBRO_VISION_MODE=platonic`; `aarch64` `NEON` `vcvtnq_s32_f32` activation quantization + `dotprod` (`vdotq_s32`) outer-`r` tiling; `.safetensors` `__metadata__`-preserving Q8 packer + dynamic multi-width `BertJepaEncoder` (`LayerNorm | RMSNorm`, `ErfGelu | SwiGLU`, Pre/Post-Norm, Matryoshka `0..384` slice). | ✅ Merged (#62) |
| **`P2`** | `feat/platonic-cuda-and-brain-tier` | Opt-in `--features cuda` (`cubecl-cuda = "=0.12.0-pre.4"`, `default-features = false`, shared `CubeGpuContext`, runtime `dlopen("libcuda.so")` fallback to `Vulkan -> CpuSimd`, discrete PCIe `AdaptiveCudaDiscrete` vs. unified `AdaptiveCudaUnified` `DispatchPolicy`); `BrainTier` (`CEREBRO_BRAIN_TIER=auto|nano|edge|workstation|foundry`) batch throttling & `/stats.platonic` telemetry (`J-S5`-safe). | ✅ Merged (#63) |
| **`P3`** | `feat/platonic-audio-and-mts-columns` | Pure-Rust `AudioJepaEncoder` (`16 kHz` `.wav` RIFF decoder + 512-pt Hann FFT $\to$ `128`-bin log-mel $\to$ `16x16` ViT patches, `audio_bridge_v1`) and `MtsJepaEncoder` (`RevIN` somatic telemetry `*.mts.json` / `*.vitals.json` / `.mts` patches + acute `L3` BTSP hazard plateau, `soma_bridge_v1`) behind the unchanged 67-tool `ingest_file` contract (`D3`). | ✅ Merged (#64) |
| **`P4`** | `feat/platonic-foundry-scripts` | Vast.ai Blackwell RTX 5090 Foundry training, Matryoshka spectral `encoder.out_proj.{weight,bias}` folding & `CJEP` `v4` hub-docking scripts (`scripts/foundry/`) + `$0.00` `python3 -I` $\leftrightarrow$ Rust `.q8.safetensors` & `StiefelBridge` roundtrip contract tests; live Spain `2× RTX 5090` Foundry run verified (`$1.16` spend, `ACTIVE_INSTANCES: 0`, `99.07%` Matryoshka-384 variance, `97.0%` zero-bridge `33M <-> 109M` `R@1`, `50.1%` COCO `R@1`, 4 `StiefelBridge` `v4` docks active; `buckmazzta/cerebro-models` HF hub + Pi 5 `aarch64` `sdot` verified in `#69, #70`). | ✅ Merged (#65–#70) |

---

## Phase H — Onboard `Wernicke-1.5M` + `Broca-32M` Language Center, `--profile=slm` Relay & Lucida `"Ask Cortex"` (`B0` – `B5`, `D20`)

| Slice | Branch | Core Capability & Verified Safeguards (`MSG-032`..`MSG-034`) | Status |
| :--- | :--- | :--- | :---: |
| **`B0`** | `feat/b0-ops-firewall-wordpiece-spans-and-slm-relay` | Lift unified 67-tool `cerebro::ops::execute_tool` out of `cerebro-mcp` with `ExecMode` (`FullMcp | RelayReadOnly | RelayMutate`) & `38 Read + 17 Write + 12 Guarded = 67` Blast-Radius Firewall (symlink-safe canonicalized `CEREBRO_RELAY_ALLOW_INGEST_ROOTS`); `WordPieceTokenizer::encode_with_offsets` raw UTF-8 `(start, end)` byte spans; scope-isolated `RelaySession` coreference registers + tamper-proof `PendingGuardedPlan` `confirm_id` binding; `extractive.rs` MMR synthesizer; `cerebro-mcp --profile=full|slm` (`cerebro_ask`, `cerebro_save`, `cerebro_act`) + `docs/language-center/`. | ✅ Merged (#71) |
| **`B1`** | `feat/b1-bge-token-tap-and-wernicke-router` | `BertJepaEncoder::encode_tokens_and_cls` zero-duplicate-pass `[L, 384]` pre-pool token tap; pure-Rust `WernickeRouter` (`~1.5M`, hierarchical family/opcode/escalation + bilinear UTF-8 span pointers + enum/register heads); lazy `bge-small` cross-attention width guard when `CEREBRO_EMBED_MODEL` differs; wire `WernickeRouter` into `RelayEngine`. | ✅ Merged (#72) |
| **`B2`** | `feat/b2-broca-fid-decoder-and-plan-fsm` | Pure-Rust `BrocaFidDecoder` (`8L`, `512d`, `8Q/2KV` GQA `head_dim=64`, `1D RoPE`, pre-projected FiD `Cross-KV`, self-contained weight-tied `[30656, 512]` `Separated Q8_0` w/ scale, 2-slot `BrocaArena` `KvCache`, per-token cancellation hook) & compile-time `PlanFsmState` logit masker (`0` invalid bytecode parses across random logit fuzzing). | ✅ Merged (#73) |
| **`B3`** | `feat/b3-api-chat-sse-and-lucida-ask-cortex` | `cerebro-api` `POST /api/relay` & `POST /api/chat` chunked SSE (`BrainTier` decode semaphore + `tx.is_closed()` abort hook + `/stats.language_center` `J-S5` sibling telemetry) + Lucida `ui-web` collapsible `"Ask Cortex"` console drawer (`fetch()` `ReadableStream`, op pills, `[Confirm]/[Cancel]` bar, `focusCitedMemory`). | ✅ Merged (#74) |
| **`B4`** | `feat/b4-broca-foundry-scripts-and-d20-charter` | Two-phase Foundry scripts (`scripts/foundry/broca/`: Phase 1 noise-matched FiD grounded QA + hard-negative `<ABSTAIN_NO_MATCH>` + Phase 2 67-tool execution-verified distillation w/ final-10% Q8 STE QAT) + `$0.00` Python $\leftrightarrow$ Rust `.q8.safetensors` greedy-decode & FSM roundtrip tests + `CHARTER.md` `D20`. | ✅ Merged (#75) |
| **`B5`** | `feat/b5-language-center-foundry-metrics-and-eval` | Gemini Helium 67-tool + coreference corpus synthesis (`151,122` Phase-1 FiD/abstain/telemetry rows + `82,750` Rust-`PlanFsm`-verified Phase-2 trajectories, `0` errors); Norway `2× RTX 5090` DDP Foundry run (**`$0.75` total Vast spend**, `7.1 min` Phase 1 `loss=1.2790` + `7.8 min` Phase 2 w/ `0.044194` row-RMS parity, `18%` Phase-1 replay & final-`15%` block-32 `Q8_0` STE QAT); compiled-Rust `Avx512Vnni` `.q8.safetensors` eval gate (`eval_language_center.rs`: `wernicke-v1` `3.7 MiB`, `253.7 µs`, **`99.50%` span exact**, **`98.48%` escalate**, **`91.17%` family**; `broca-32m-v1` `48.1 MiB`, `37.4 ms` plan / `57.1 ms` chat, **`100.0%` FSM valid**, **`88.13%` 67-tool op1**, **`84.80%` compound chain**, **`84.69%` `<ABSTAIN_NO_MATCH>` recall**); published to [`buckmazzta/cerebro-models`](https://huggingface.co/buckmazzta/cerebro-models) + `ACTIVE_INSTANCES: 0` (`$0.00/hr`) verified. | ✅ Merged (#76) |

---

## Phase I — Opt-In Spinor-Cybernetics & `Striatum-TRM` Sub-Cortex (`SP1` – `SP5`, `D21`)

| Slice | Branch | Core Capability & Verified Safeguards (`MSG-001`..`MSG-002`) | Status |
| :--- | :--- | :--- | :---: |
| **`SP1`** | `feat/sp1-d21-charter-and-spin-glass` | `CHARTER.md` `D21` + `docs/spinor-trm/GROUNDING_CONTRACT.md` + `SpinorConfig` (all flags `false` default); cone-centered $\tilde{S}^{383}$ Riemannian `BAOAB` spin-glass spreading (`activation/spin_glass.rs`) with $C^1$ half-space orthogonal repulsion on `LinkType::Contradicts` / rival procedures, post-settlement Lucida `TraceEvent`s, and `$0`/LLM Dream bond-frustration sensing (`CEREBRO_SPINOR_SPREADING`, `CEREBRO_SPINOR_DREAM_TENSION`). | ✅ Merged (#80) |
| **`SP2`** | `feat/sp2-so4-temporal-precession` | Split-subspace (`0..288` static + `288..384` `24` 4D unit-quaternion blocks) $SO(4)$ temporal precession (`jepa/precession.rs`) with $\sqrt{0.75}/\sqrt{0.25}$ energy balancing, tail cone-centering, and two-band frequency schedule (`14` fast + `10` horizon) wired into episode bundling & Phase-2 `0.86` causal-reversal guard (`CEREBRO_SPINOR_PRECESSION`). | ✅ Merged (#81) |
| **`SP3`** | `feat/sp3-infer-s2-q8-and-adaptive-k` | Zero-reduction constant-scale (`s_a = 1/127`) $(S^2)^C$ `W8A8` SIMD (`gemv_s2_q8` & `gemm_s2_q8_l16` across `Avx512Vnni` `VPDPBUSD`, saturation-safe `Avx2Fma` `abs/sign`, stable inline-`asm!` `ArmNeonDot` `sdot`, and `Scalar`) + 3D `R_Cayley` `BAOAB` & `AdaptiveSpinorBlock` in `crates/cerebro-infer`. | ✅ Merged (#82) |
| **`SP4`** | `feat/sp4-somatic-mts-spinor-btsp` | Schema-agnostic `F_MAX = 64` post-lift-masked $O(1)$ streaming somatic organ (`mts-spinor-v1` $\to$ `256d` `soma_bridge_v1`) with Galilean causal EMA, `54 KiB` 6-head Householder-Ewald gated delta state, 5-tap chiral DMI ring, and Two-Key (`d_cos < 0.15 && z_glial > 3.0`) L5 BTSP gate (`CEREBRO_MTS_SPINOR`). | ✅ Merged (#83) |
| **`SP5`** | `feat/sp5-striatum-trm-subcortex` | `striatum-trm-v1` (`~2.25 MiB` `[16, 384]` 2-layer weight-shared `Spinor-TRM-MLP` with dynamic-`Q8` `w_in_lift`, `43`-source DAG/enum `PlanFsm` Mode A planner, Mode B FiD abstain/hard-negative gate, dual `q_hat`/Glial halting, `0` heap allocs) wired into `LanguageCenterHandle` + `scripts/foundry/striatum/` trainer & `.q8.safetensors` parity exporter (`CEREBRO_STRIATUM_TRM`). | ✅ Merged (#84) |

---

## Parked / Post-JEPA Horizon

- **ApexOS-RS Upstream Sync (`BACKPORT-QUEUE.md` #337):** Sibling cutover handover & parity completed (`PR #50`); cut `ApexOS-RS` over to standalone `cerebro-mcp` / `cerebro-api`.
- **Dream Overlay Diff (Lucida U4 Note):** Persist per-phase affected `MemoryId` lists in `dream_reports` metadata for visual diff highlighting in the Dream lens.
