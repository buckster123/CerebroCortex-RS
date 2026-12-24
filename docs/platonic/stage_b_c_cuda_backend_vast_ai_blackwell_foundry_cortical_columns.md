# RFC-PLATONIC-02: Stage B & C — `--features cuda`, Vast.ai Blackwell Foundry & New Cortical Columns

**Target Hardware:** Vast.ai `NVIDIA RTX 5090` (`32 GB` GDDR7 Blackwell — dry-run for `DGX Spark GB10` & `Jetson Thor`)  
**Estimated Vast.ai Compute Spend:** **~$4–$12 total** out of your `$30+` remaining free credits!

---

## 1. Stage B: `--features cuda` in `crates/cerebro-infer` (`CubeCL` + `CubeK` Tensor Cores)

Because `PR #59` (`I3`) already built the `CubeCL 0.12.0-pre.4` + `CubeK 0.4.0-pre.4` GPU compute backend, UMA weight-handle cache, and `#[cube]` `Separated Q8_0` & `F32` GEMM shaders for Vulkan/wgpu, lighting up NVIDIA Blackwell CUDA PTX + 5th-gen Tensor Cores is a surgical backend expansion:

### 1.1 Cargo Feature Wiring (`crates/cerebro-infer/Cargo.toml` & `crates/cerebro/Cargo.toml`)
```toml
[features]
# Existing default = [] (pure CPU SIMD: AVX512_VNNI / AVX2 / ARM64 NEON SDOT)
vulkan = ["dep:cubecl", "dep:cubecl-runtime", "dep:cubecl-wgpu", "dep:cubek-matmul"]
cuda   = ["dep:cubecl", "dep:cubecl-runtime", "dep:cubecl-cuda", "dep:cubek-matmul"]
```
- **CRITICAL Lockfile Guard (from `PR #59` Gotcha #2):** Pin `cubecl-cuda = { version = "=0.12.0-pre.4", optional = true, default-features = false }` with `default-features = false` so `turso` / duplicate `libsqlite3-sys` persistence is never pulled into `Cargo.lock`!

### 1.2 Runtime Device Selection & `DispatchPolicy` Across Discrete vs. Unified CUDA
In `crates/cerebro-infer/src/gpu/`:
- **Device Priority:** When compiled with `--features cuda` (or both `cuda,vulkan`), probe `CudaDevice::new(0)` first; if unavailable (no `libcuda.so` / container without `--gpus all`), fall back to hardware `Vulkan` (`INTEGRATED_GPU | DISCRETE_GPU`, rejecting `llvmpipe`) $\to$ `CpuSimd` (`D4`/`D10` honest degrade, zero panics!).
- **Blackwell Discrete PCIe (`RTX 5090`) vs. Grace Blackwell Unified (`DGX Spark GB10` / `Jetson Thor`):**
  - Query CUDA device attribute `CU_DEVICE_ATTRIBUTE_INTEGRATED` / `unifiedAddressing` (or `DispatchPolicy::Auto`):
    - **Discrete GPU (`RTX 5090`):** Keep `batch <= 4` short waking text embeddings on host CPU SIMD (avoiding PCIe round-trip for `32` tokens), and route **`batch >= 8` text ingestion**, **all ViT Vision / `Audio-JEPA` patch passes**, **`VlJepaPredictor`**, and **Dream batch projections** to CUDA (`CubeK` Tensor Core `F16`/`BF16` & `#[cube]` `Q8_0` shaders) with resident VRAM weight handles!
    - **Unified Blackwell (`DGX Spark` / `Jetson Thor`):** Zero PCIe bus penalty; route `batch >= 2` and all multi-column encoders directly to CUDA (and respect `CUDA_VISIBLE_DEVICES` when pinned to a **Jetson Thor `MIG` slice**!).

### 1.3 ARM64 (`Pi 5`, `DGX Spark`, `Jetson Thor`) `NEON` Quantization Guard
Before benchmarking on `aarch64` (`DGX Spark` Arm cores or `Pi 5` Cortex-A76), audit `crates/cerebro-infer/src/kernels/arm_neon.rs`:
- Ensure dynamic activation quantization `x_f32 -> x_i8` uses hardware **`vcvtnq_s32_f32`** (round-to-nearest-even in a single NEON instruction, matching x86 `VCVTPS2DQ` from `PR #57`) rather than scalar `.round()` (`roundf@PLT`), paired with `std::arch::is_aarch64_feature_detected!("dotprod")` (`vdotq_s32`).

---

## 2. Generalized `64`-Aligned Multi-Scale Encoder Support in `cerebro-infer`

To let the exact same pure-Rust `cerebro-infer` crate load `Tier-1` (`33M`), `Tier-2/3` (`109M` Good-View Text-JEPA), `DINOv2-B`, `Audio-JEPA`, and `MTS-JEPA` checkpoints without writing a new model loader per size:

1. **Dynamic Config-Driven `BertJepaEncoder` (`models/bert.rs`):**
   - Parameterize `hidden_dim` (`192 | 384 | 768`), `num_heads` (`3 | 6 | 12`), `head_dim` (`32` for legacy `bge-small`, **`64`** for `BERT-B` `109M` & bespoke `Cerebro` Good-View models!), `intermediate_dim` (`768 | 1536 | 3072`), `norm_kind` (`LayerNorm` vs `RMSNorm`), and `act_kind` (`ErfGelu` vs `SwiGlu`) from the `.safetensors` `__metadata__` JSON header!
   - Since `flash_attention_cpu<32>` and `flash_attention_cpu<64>` already exist from `PR #56`, a `109M` `768d` (`12H × 64d`) Good-View Text-JEPA runs immediately on the existing `HEAD_DIM = 64` path!
2. **`AudioJepaEncoder` (`models/audio_jepa.rs` — Pure-Rust Mel + ViT Reuse!):**
   - Pure-Rust 120-line Cooley–Tukey radix-2 real FFT (`N = 400` / `512` Hann window, `16 kHz` mono PCM, `10 ms` hop $\to$ `128`-bin log-mel spectrogram `[1, 128, T]`, zero `rustfft` dependency needed or optional MIT `rustfft`).
   - Gather non-overlapping `16 × 16` spectrogram tiles (`[N_patches, 256]`, `256 = 4 × 64`!) $\to$ feed straight into the **exact same ViT transformer block engine** as `clip.rs`, outputting unit-RMS `[CLS ; mean_patch]` rotated via Stiefel $Q_{\text{aud}}$ into the Platonic Hub!
3. **`MtsJepaEncoder` (`models/mts_jepa.rs` — Somatic Hardware/Sensor Column):**
   - Accepts multi-channel sliding-window ring buffers `[C, W]` (e.g., `CPU/GPU °C`, `UMA GTT %`, `recall p99 ms`, or robotics `IMU + joint current`), applies per-channel reversible instance norm (`RevIN`), patches across 2 temporal strides (`fast` + `slow`), runs `4` `dim=256, 4H, head_dim=64, RMSNorm, SwiGLU` blocks, and docks via Stiefel $Q_{\text{soma}} \in \mathbb{R}^{384 \times 256}$.

---

## 3. Stage C: Vast.ai `RTX 5090` Foundry Playbook (`scripts/foundry/`)

Use your Vast.ai credits carefully by separating **data prep (CPU/cheap)** from **Blackwell tensor training (`RTX 5090`)**:

### Step 1: Vast.ai Instance Spec & `$5` Cap Safety
- **Template:** PyTorch `2.6+` / CUDA `12.8+` (Blackwell `sm_120` support) + `rustup` (`rustc >= 1.97`).
- **GPU:** `1× RTX 5090 (32 GB)` (`~$0.42–$0.55/hr`), `32+ GB` system RAM, `80 GB` NVMe.

### Step 2: Good-View Multi-Observation Dataset Builder (`scripts/foundry/build_good_views.py`)
Following `arXiv:2610.39302` §3.2 (**"Trimming is the knob that matters"**) & §4.4 (even $q = 0.20..1.0$ good-view fraction drives log-linear alignment):
- Assemble paired distinct observations $(x^{(1)}, x^{(2)})$ of the same underlying world/software state (never two masks of one string!):
  1. **Visual Scene Multi-Captions (`COCO` + `Flickr30k` + `Recap-DataComp` subset, `1M–5M` multi-caption tuples):** Draw `2` global spans (`50–100%` contiguous token slice) + `6` local spans (`15–50%` contiguous token slice) **each from a different caption of the same scene**, with `15%` token `[MASK]`.
  2. **Code & Systems Engineering Good Views (`200k–500k` permissive MIT/Apache Rust/systems tuples):** Pair `(function/diff implementation span)` $\leftrightarrow$ `(doc-comment / commit summary / test assertion span)` of the same symbol/commit — teaching the encoder software causality invariant to surface syntax!
- **Training Recipe (`scripts/foundry/train_platonic_text_jepa.py`):**
  - Initialize two tiers from pretrained weights (or scratch check):
    - **`cerebro-platonic-text-33m` (`384d`, `12L`, `head_dim=32` or `6H × 64d`):** Edge / Pi 5 tier (`~45 MiB` `Q8_0`).
    - **`cerebro-platonic-text-109m` (`768d`, `12L`, `12H`, `head_dim=64`):** Workstation / DGX tier (`~109 MiB` `Q8_0`).
  - Loss: `LeJEPA` multi-view invariance to mean of global views + **batch-size-normalized `SIGReg`** (`num_slices = 1024`, `num_points = 17`, $\lambda = 0.015$), `AdamW(lr = 1e-4, weight_decay = 0.05)`, **`clip_grad_norm = 1.0`**, `bf16`.
  - **Matryoshka Spectral Ordering Step (Post-Training, Zero Runtime Cost!):** Compute PCA / SVD on `50k` validation embeddings of the `109M` (`768d`) encoder and fold the orthogonal eigenvector basis $U_{768}$ directly into the final linear layer (`out_proj`) so coordinates `0..768` are **strictly ordered by descending world variance** — making slice `0..384` the maximal-eigengap `384d` subspace!

### Step 3: Fit & Export Platonic Stiefel Maps (`scripts/foundry/fit_stiefel_hub.py`)
On `30k–100k` paired samples (with held-out `5k` validation split to record exact `heldout_cosine` $c$ and $\sigma = (c^{-2} - 1)^{1/2}$):
1. `Q_tier_384_to_768.cjep`: Aligns `33M` (`384d`) (and legacy `bge-small-en-v1.5` `384d`!) directly onto the `109M` (`768d`) spectral hub — **allowing existing `bge-small` `cerebro.db` memories to interoperate with the new `109M` brain via one `1.1 MiB` orthogonal rotation!**
2. `Q_vis_clip_1536_to_hub.cjep` & `Q_vis_dinov2_1536_to_hub.cjep`: Aligns unit-RMS `[CLS ; mean_patch]` vision features onto `384d` and `768d` hubs.
3. `Q_aud_jepa_to_hub.cjep`: Aligns `Audio-JEPA` spectrogram features onto the hub (using `AudioCaps` / `ESC-50` audio-caption pairs).
4. Pack all encoders via `64B`-space-padded `Separated Q8_0` (`.q8`, `.scale`, `.sum`) and verify in Rust via `cargo test --features cuda` on the Vast.ai RTX 5090 before shutting down the instance!