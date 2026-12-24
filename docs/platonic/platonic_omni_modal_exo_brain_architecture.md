# RFC-PLATONIC-00: Omni-Modal Platonic Exo-Brain & Hardware-Tiered Cortical Columns (`D19`)

**Status:** Pre-Flight / Phase G Implementation Blueprint (Grounded on `main` @ `562bf38`, post-`PR #60`)  
**Target Workspace:** `CerebroCortex-RS` (`crates/cerebro`, `crates/cerebro-infer`) + `ApexOS-RS` Foundry Scripts  
**Theoretical Foundation:** Balestriero & LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs* (`arXiv:2610.39302`, Oct 2026) + `LeJEPA` (`SIGReg`, `arXiv:2511.08544`).

---

## 1. Architectural Shift: From "Vector Store" to Persistent Exo-Substrate

With Phases `D15` (Micro-JEPA), `D16` (Layer-5 Pyramidal Coincidence & BTSP), `D17` (Directed Simplicial & Cavity Topology), and `D18` (Pure-Rust `cerebro-infer`), `CerebroCortex-RS` eliminated all C++ inference runtimes (`13 MiB` binary, `74.85 MiB` RSS, `70 ms` cold recall).

Phase G (`D19`) elevates `CerebroCortex-RS` into a **cross-model, cross-platform omni-modal exo-substrate**:
1. **LLMs Become Swappable Speech Centers (Broca's Area):** Reasoning LLMs (`Gemini`, `Claude`, local `Qwen`/`Llama`, or deterministic robotics policies) attach transiently over MCP/IPC, while the persistent world geometry, causal simplices, surprise baselines, and Stiefel coordinate maps live permanently inside `CerebroCortex-RS`.
2. **Orthogonal Stiefel Hubs Beat Unconstrained MLP Bridges:** By Theorem 1 & Proposition 1 (`arXiv:2610.39302`), unimodal encoders trained with **Good Views** (distinct observations of one world state, aggressively span-trimmed) and isotropic regularization (`SIGReg`) converge to the *same* top-$k$ eigenvectors of the world kernel up to an **orthonormal Stiefel rotation** $Q_m \in \mathbb{R}^{d_{\text{hub}} \times d_m}$ ($Q_m Q_m^\top = I_{d_{\text{hub}}}$).
   - Unlike unconstrained linear maps or 2-layer MLPs—which overfit small local pair sets and lose ~20%–28% out-of-distribution transfer—a Stiefel map preserves Euclidean norms, cosine angles, and `SIGReg` Gaussian isotropy across unseen domains, and fits in **closed form via SVD in milliseconds** with zero learning-rate tuning.
3. **Nested Spectral Coordinates (`384d` Edge Slice $\subset$ `768d` Fat-Node Hub):**
   Because cross-modal alignment concentrates in the leading principal eigenvectors separated by spectral gaps ($\mu_k - \mu_{k+1} > 0$, Theorem 2 & Figure 6), ordering the `768d` Fat-Node Platonic Hub by descending singular value / spectral variance makes its **leading `0..384` slice directly isomorphic (up to $Q_{384 \in O(384)}$) to the `384d` Edge/Pi 5 brain!**
   - **Zero `sqlite-vec` (`vec0`) Schema Breakage:** Existing `384d` `cerebro.db` files (`1,461+` live memories on `FORGE`) remain 100% compatible with zero re-embed required, while Tier-2/Tier-3 nodes can optionally store or project full `768d` representations and exchange `384d` (`1.5 KiB` / `384 B` `Q8`) latent packets losslessly with Pi 5 edge nodes.

---

## 2. The Five Specialized Cortical Columns

Every sensory column runs as a fixed-graph, non-autoregressive pure-Rust ViT/Transformer inside `crates/cerebro-infer` (`64B`-aligned `.q8.safetensors` `mmap`, `ScratchArena`, `RMSNorm`/`LayerNorm`) and docks into the shared Platonic Hub via a lightweight Stiefel matrix `(mu_src, mu_tgt, Q_m)`:

| Column ID | Modality | Backbone Spec (`cerebro-infer`) | Pooling & Feature Tap | Hub Docking Map ($Q_m$) | Cognitive & Robotics Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Col 1: Lingua/Code** | Text, Code, Diffs, Logs | **Tier 1:** `33M` (`384d`, `bge-small` / `cerebro-text-s`)<br>**Tier 2/3:** `109M` Good-View JEPA (`768d`, `12L`, `12H`, **`head_dim=64`**) | `[CLS]` + L2 norm | Identity anchor ($I_{384}$ or $Q_{384 \leftrightarrow 768}$) | Primary semantic anchor; trained with trimmed multi-observation pairs (`diff <-> trace`, `recaption <-> note`). |
| **Col 2: Visus** | Photos, UI Frames, Video Clips | **Tier 1/2:** `ViT-B/32` or `DINOv2-B/14` (`768d`, `head_dim=64`)<br>**Tier 3:** `DINOv2-g + DINOv3-L` | **Unit-RMS `[CLS ; mean_patch]`** (`1536d`) + `8`-frame video mean + `[N, 768]` patch tap | Stiefel $Q_{\text{vis}} \in \mathbb{R}^{d_{\text{hub}} \times 1536}$ (`Q Q^\top = I`) + `VlJepaPredictor` regional probe | Zero-VLM visual indexing, video clip retrieval from photo rotations, and UI/camera surprise gating. |
| **Col 3: Auditus** | Machine Hearing, Room/Mic Audio | **`Audio-JEPA` ViT-S/B** over `128×T` log-mel spectrogram (`16×16` patches, `head_dim=64`) | Unit-RMS `[CLS ; mean_patch]` (`768d` or `1536d`) | Stiefel $Q_{\text{aud}} \in \mathbb{R}^{d_{\text{hub}} \times d_{\text{aud}}}$ | Detects fan whine, relay clicks, voice/environment shifts; reuses exact `cerebro-infer` ViT patch-gather kernels! |
| **Col 4: Soma** | Hardware & Telemetry Vitals | **`MTS-JEPA`** Multi-Scale Patch Encoder (`CPU/GPU temp, UMA PSI, IMU, servo current`, `dim=256`, `4H`, `head_dim=64`) | Multi-scale `[CLS ; horizon_mean]` (`256d`) | Stiefel $Q_{\text{soma}} \in \mathbb{R}^{d_{\text{hub}} \times 256}$ | Interoceptive anomaly detection; spikes Thalamus surprise & **L5 BTSP** trial-1 hazard memories before hardware faults. |
| **Col 5: Motus** *(Tier 3 / Thor)* | Embodied Slots & Action World Model | **`Causal-JEPA`** (`8–16` object slots) + **`H-JEPA` / `V-JEPA 2.1`** action-conditioned rollout predictor | Counterfactual slot delta $\|\hat{s}_{t+1}^B - \hat{s}_{t+1}^{B \setminus A}\|$ | Goal decoder $Q_{\text{vis}}^\top s_{\text{intent}}$ (turns text intention into visual goal!) | Mints physical `LinkType::Causal` simplices (`D17`) and simulates `32–64` motor trajectories per tick on GPU. |

---

## 3. Hardware Brain-Power Tiers (`Pi 5` $\rightarrow$ `DGX Spark` / `Jetson Thor`)

`CerebroCortex-RS` adapts active columns and compute dispatch automatically via `BrainTier` (`CEREBRO_BRAIN_TIER=auto|nano|edge|workstation|foundry`):

1. **Tier 0 (`Nano`, `--no-default-features` / `CEREBRO_EMBED_MODEL=""`):** `~23 MB` RSS. FTS5 + ACT-R/FSRS + `D17` pure-graph Simplicial & Cavity Topology (`< 5 ms`).
2. **Tier 1 (`Edge`, Pi 5 `aarch64` `NEON SDOT`):** `~65–80 MiB` RSS. `33M` `384d` `Q8_0` encoder (`mmap`), `MicroJepaPredictor`, `L5`, `D17` Topology, and `0.6 MiB` Stiefel maps ($Q_{\text{vis}}$, $Q_{\text{tier}}$). Background throttling (`nice`/micro-batched `ingest_file` & `$0` local `dream_run`) keeps waking recall `< 15 ms` without starving `agentd`.
3. **Tier 2 (`Workstation UMA`, Ryzen AI 5 340 `AVX512_VNNI` + Radeon 840M `CubeCL` Vulkan `20 GiB` GTT):** `~75–210 MiB` RSS. `AVX-512` handles `batch <= 2` low-latency text queries; `RADV` Vulkan runs `ViT` `[CLS ; mean_patch]`, `Audio-JEPA` spectrograms, `VlJepaPredictor`, and batched ingestion.
4. **Tier 3 (`Foundry / Colony Hub`, Vast.ai `RTX 5090` Blackwell, `NVIDIA DGX Spark GB10` `128 GB` `aarch64` UMA, `Jetson Thor` w/ `MIG`):** `--features cuda` (`CubeCL` + `CubeK` 5th-gen Tensor Cores). Runs `109M` `768d` Good-View Text-JEPA, concatenated `DINOv2/v3` + 8-frame video pooling, noise-matched local text-only caption decoder ($\sigma = (c^{-2} - 1)^{1/2}$), batched MPC robotics rollouts, and nightly colony `LeJEPA` + SVD/Sinkhorn Stiefel calibration.

---

## 4. Non-Negotiable `CHARTER.md` Invariants (`D1`–`D19`)

- **Zero External C/C++ BLAS/LAPACK (`D7`):** Do **not** link `openblas-sys`, `intel-mkl-sys`, `lapack-sys`, or `nalgebra-lapack`. All SVD Procrustes and Sinkhorn solvers are 100% self-contained pure Rust (`~180 LOC` one-sided Jacobi SVD).
- **Zero SQLite Schema Breakage & 67-Tool MCP Lock (`D1`, `D3`):** Store Stiefel rotation artifacts inside the existing `jepa_models` table (`arch_version = 4`, `CJEP` binary header + FNV-1a checksum) so `PRAGMA data_version` hot-reload works across `cerebro-mcp` and `cerebro-api` with zero DDL migrations.
- **Lucida Forward-Compat (`D12`, `J-S5`):** Keep `/stats.by_type` strictly `i64`; expose new alignment diagnostics (`heldout_cosine`, `matched_decoder_sigma`, `scene_explained_rho`, `active_tier`) under top-level `/stats.platonic` (or `/stats.jepa`).