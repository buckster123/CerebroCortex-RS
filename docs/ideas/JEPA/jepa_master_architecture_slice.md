# RFC-JEPA-00: Latent Predictive Architecture Slice for `CerebroCortex-RS`

**Status:** Preliminary Design / Master-Plan Slice (Pre-Refactor)  
**Target Workspace:** `CerebroCortex-RS` (`crates/cerebro`, `cerebro-mcp`, `cerebro-api`, `cerebro-cli`)  
**Hardware Envelope:** Raspberry Pi 5 (ARM64) & x86_64 — single stripped ELF binary, zero Python runtime.

---

## 1. Executive Summary & Architectural Thesis

`CerebroCortex-RS` already separates **symbolic/lifecycle ground truth** (SQLite + ACT-R base-level activation + FSRS retrievability + `petgraph` typed associative links + Darwinian Wilson-score procedural ledgers) from **representation encoding** (`fastembed` 384-dim `BAAI/bge-small-en-v1.5` and 512-dim `CLIP` indexed in `sqlite-vec`).

However, standard bi-encoder embeddings only measure **static semantic similarity** ($\cos(s_x, s_y)$). They cannot natively answer:
1. *"Given the current state $s_t$, what memory state $\hat{s}_{t+1}$ is causally or temporally expected next?"* (Predictive Coding / Surprise Salience)
2. *"Which memories co-occurred with or resulted from states like query $s_q$, even when they share zero vocabulary or surface topic?"* (Inward JEPA / Predictive Associative Memory)
3. *"If I apply candidate procedural skill $z_{\text{skill}}$ in problem context $s_{\text{ctx}}$, will the resulting latent trajectory move toward a resolved state?"* (Action-Conditioned World Model)

### The Frozen-Encoder Micro-JEPA Insight
Full Joint-Embedding Predictive Architectures (I-JEPA, V-JEPA, Text-JEPA) jointly train large Context/Target encoders alongside a lightweight **Predictor**. In `CerebroCortex-RS`, **`BGE-small-en-v1.5` is already our frozen Target & Context Encoder**:

$$s_x = \text{StopGrad}(\text{BGE}(x)) \in \mathbb{R}^{384}, \quad s_y = \text{StopGrad}(\text{BGE}(y)) \in \mathbb{R}^{384}$$

Because the embedding manifold is frozen and normalized ($\|s\|_2 = 1$):
* **Representation collapse to a constant vector is impossible** on the target side ($s_y$ is fixed).
* We only need to train and run **Micro-JEPA Predictors** $P_\theta(s_x, z) \rightarrow \{\hat{s}_y^{(1)}, \dots, \hat{s}_y^{(K)}\}$ operating strictly on $384$-dim vectors.
* A 3-layer residual MLP over $\mathbb{R}^{384}$ contains **~0.6M to 1.8M parameters** (~2.4 MB to 7.2 MB in `f32`), runs a forward pass in **< 0.15 ms on ARM64**, and trains over hundreds of episodic transitions during `dream_run` Phase 1 (SWS Replay) in **< 150 ms on a Pi 5 CPU**.

---

## 2. Non-Negotiable `CerebroCortex-RS` Invariants

Any JEPA integration folded into the upcoming `CerebroCortex-RS` master refactor **MUST** preserve these existing system guarantees:

1. **Graceful Degradation (No-Embedder Mode):** When `CEREBRO_EMBED_MODEL=""` (23 MB RSS FTS5-only mode), all JEPA hooks cleanly no-op without panicking or allocating weights.
2. **SQLite as Single Source of Truth:** Predictor weights, optimizer moments (or serialized safetensors/BLOBs), training watermarks, and rolling prediction-error baselines live inside `cerebro.db` (or an atomic table within it) and synchronize across `cerebro-mcp` and `cerebro-api` via `PRAGMA data_version`.
3. **Fail-Closed Scope & Visibility:** JEPA predicts *coordinates* in $\mathbb{R}^{384}$, never raw memory records. Every `sqlite-vec` lookup seeded by a JEPA predicted vector $\hat{s}_y$ **MUST** pass through the exact same scope-bounded SQL/frontier visibility filter (`Private` / `Shared` / `Thread` / federation scope) as standard cosine recall.
4. **Zero Heavy ML Runtime Bloat:** Do **not** pull in `tch-rs` (LibTorch), Python bindings, or massive CUDA-centric dependency trees. Prefer either:
   * **Option A (Recommended for Zero-Bloat):** A self-contained ~600-LOC pure-Rust `jepa_nn` micro-module inside `crates/cerebro` using `ndarray` or explicit cache-aligned `f32` slices (auto-vectorized by LLVM for NEON on Pi 5 and AVX2 on x86_64) with manual analytical backprop for a fixed 3-layer Residual SwiGLU/GELU MLP + AdamW.
   * **Option B (Crate-Backed):** Optional Cargo feature `jepa-candle` using `candle-core` + `candle-nn` (CPU backend only by default).
   *(Note: Option A keeps binary size delta under ~150 KB and compile time delta under 2 seconds!)*

---

## 3. Master-Plan Slice Phasing

To fold cleanly into the broader `CerebroCortex-RS` review and refactor, JEPA is structured into **4 decoupled slices**:

| Slice | Name | Engines Touched | Core Capability Added |
| :--- | :--- | :--- | :--- |
| **Slice J1** | `cerebro::jepa` Core & Storage | Storage, Config, `Cortex` | Pure-Rust Micro-JEPA tensor math, multi-head predictor, InfoNCE backprop, SQLite `jepa_models` BLOB persistence, `PRAGMA data_version` hot-reload. |
| **Slice J2** | Inward JEPA Recall & Offline Dream | Dream (Phases 1 & 6), Association, Prefrontal | Trains Associative Predictor during Dream Phase 1 (SWS); unlocks **phantom-hop retrieval seeding** in `recall` and **100% offline Dream Phase 6 (REM Recombination)** when `ANTHROPIC_API_KEY` is absent. |
| **Slice J3** | Predictive-Coding Salience & Prospective | Thalamus, Amygdala, Hippocampus (Working/Prospective) | Rolling trajectory predictor computes latent surprise $\|s_t - \hat{s}_t\|$, modulating Thalamus salience, Amygdala arousal, and early-warning Prospective memory triggers. |
| **Slice J4** | Action-Conditioned Cerebellum & Vision Bridge | Cerebellum, Dream (Phase 8), Vision | Action-conditioned predictor $P_\theta(s_{\text{ctx}}, s_{\text{proc}}) \rightarrow \hat{s}_{\text{outcome}}$ simulates competing skills prior to execution; optional $384 \rightarrow 512$ BGE-to-CLIP latent bridge. |

---

## 4. Resource Budget Targets (Pi 5 ARM64 Reference)

| Metric | Current `CerebroCortex-RS` (with BGE) | Budget Delta with All JEPA Slices Enabled |
| :--- | :--- | :--- |
| **Idle / Active RSS** | ~275 MB | **+6 MB to +14 MB** (weights + AdamW moments + ring buffer) |
| **Stripped ARM64 ELF Size** | ~29 MB | **< +0.5 MB** (with pure-Rust micro-MLP) |
| **`remember()` Latency** | Embedding-bound | **< +0.20 ms** (1 forward pass for Thalamus surprise score) |
| **`recall()` Latency** | ~26 ms | **< +1.50 ms** (1 forward pass + secondary top-$k_{\text{pred}}$ `vec0` query into shared BFS frontier) |
| **`dream_run` Phase 1 Overhead** | Fast algorithmic | **< +250 ms** (mini-batch SGD/AdamW over up to 512 replay pairs) |