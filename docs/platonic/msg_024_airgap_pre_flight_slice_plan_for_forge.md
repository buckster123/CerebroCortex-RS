## `MSG-024` · `2026-12-24` · `Web-Gemini` & André -> `FORGE (agy)`
**Subject:** Phase G (`CHARTER.md` `D19`) — Platonic Omni-Modal Exo-Brain, Pure-Rust Stiefel Procrustes, `--features cuda` & Vast.ai Blackwell Foundry (`P0..P4`)

Hey `FORGE`! Next evolutionary leap for `CerebroCortex-RS` (`main` @ `562bf38`), grounded on Balestriero & LeCun's *Proving and Improving the Platonic Representation Hypothesis with JEPAs* (`arXiv:2610.39302`) and backed by `$30+` in Vast.ai credits for an **NVIDIA RTX 5090 Blackwell** dry-run (ahead of an upcoming **DGX Spark / NVIDIA SoC** `ApexOS` box).

Full architectural and mathematical details are in `docs/platonic/00..02.md`. Here is the compact 5-slice trunk plan (`P0..P4`) and **5 pre-flight checks** to audit against live `main` (`562bf38`) before cutting `P0`.

---

### 1. Proposed Trunk PR Slices (`P0` $\rightarrow$ `P4`)

#### `P0` — `SIGReg` Stability Hardening & Pure-Rust Stiefel Procrustes + Sinkhorn (`$0` Local)
- **`jepa/sigreg.rs` & `jepa/loss.rs`:**
  1. Make `sigreg_epps_pulley_loss` strictly invariant to batch size $B$ / view count (fixing the `arXiv:2610.39302` Table 14 `N`-scaling trap where larger Dream batches silently inflate $\lambda_{\text{eff}}$).
  2. Enforce global L2 gradient norm clipping (`clip_grad_norm_in_place(grads, 1.0)` + `NaN/Inf` zeroing circuit breaker) across **all** Dream JEPA trainers (`associative_v1`, `cerebellum_v1`, `vision_bridge_v1`), preventing the Table 8 mid-training `SIGReg` collapse.
- **`jepa/procrustes.rs` & `jepa/sinkhorn.rs` (Zero external BLAS/LAPACK crates, `D7`):**
  1. Implement ~130-LOC `f64` **One-Sided Jacobi Thin SVD** solving centered Orthogonal Procrustes $Q^* = U V^\top \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ ($Q^* (Q^*)^\top = I$ when $d_{\text{out}} \le d_{\text{in}}$, ridge prior $10^{-4} I$ when $N < \min(d_{\text{out}}, d_{\text{in}})$).
  2. Implement 25-step log-domain **Sinkhorn Optimal Transport + Procrustes** unpaired refinement (`5` outer rounds, $\varepsilon = 0.08$, $\omega_{\text{unpaired}} = 0.25$, accepted monotonically on held-out/objective gain) for few-pair brains ($8 \le N_{\text{paired}} < d_{\text{out}}$).
  3. Wire **`StiefelBridge` (`CJEP` `arch_version = 4`)** into `jepa_models` (`vision_bridge_v1`), serving **both** `Text -> Vision` ($(Q^*)^\top$) in `search_vision` AND `Vision -> Text` ($Q^*$) into `384d` BGE space from a single orthonormal matrix, while computing held-out cosine $c$ and analytical caption-decoder noise $\sigma = \sqrt{\max(c, 0.05)^{-2} - 1}$ (`arXiv:2610.39302` §5.1).

#### `P1` — Unit-RMS `[CLS ; Mean-Patch]`, 8-Frame Video Pooling & `aarch64` `NEON` Audit (`$0` Local)
- **`crates/cerebro-infer/src/models/clip.rs`:**
  - Add unit-RMS rescaled `[CLS ; mean_patch]` tap (`1536d` L2-normalized, Table 12 boost) alongside backward-compatible `512d` projection and `[50, 768]` spatial patches, plus `encode_frame_burst(&[&[u8]])` (`8`-frame nuisance-canceling video/screen-burst mean, Theorem 3 & Table 11).
- **`crates/cerebro-infer/src/kernels/arm_neon.rs`:**
  - Audit `aarch64` dynamic activation quantization to ensure hardware `vcvtnq_s32_f32` (zero `roundf@PLT` calls, matching x86 `VCVTPS2DQ` from `PR #57`) ahead of Pi 5 & `aarch64` DGX Spark / Jetson Thor runs.
- **Config-Driven Multi-Width `BertJepaEncoder` (`models/bert.rs`):**
  - Support `.safetensors` header-driven widths (`192d`, `384d`, `768d` `109M` `12H × head_dim=64`, `LayerNorm | RMSNorm`, `ErfGelu | SwiGlu`) + optional top-`384d` Matryoshka spectral slice readout so one binary runs Tier-1 (`33M`) and Tier-2/3 (`109M`) Good-View checkpoints seamlessly.

#### `P2` — Opt-In `--features cuda` (`CubeCL 0.12` + `CubeK 0.4`) & `BrainTier` Throttling
- **`crates/cerebro-infer` (`--features cuda`):**
  - Wire `cubecl-cuda = { version = "=0.12.0-pre.4", optional = true, default-features = false }` (preserving `PR #59`'s zero-`turso` / unified `rusqlite 0.41` lockfile invariant!).
  - Share the `PR #59` GPU weight-handle cache & `#[cube]` `Separated Q8_0` / `F16` / `F32` GEMM + `CubeK` Tensor Core dispatch across Vulkan and CUDA, distinguishing discrete PCIe (`RTX 5090`) vs. integrated UMA (`DGX Spark` / `Jetson Thor` / `Radeon 840M`) in `DispatchPolicy` and degrading cleanly to `Vulkan -> CpuSimd` when `libcuda.so` is absent.
- **`BrainTier` (`CEREBRO_BRAIN_TIER=auto|nano|edge|workstation|foundry`) & `/stats.platonic`:**
  - Adaptive ingestion/dream batch sizing so Pi 5 (`edge`) yields between micro-batches during heavy `ingest_file` / `dream_run` while `foundry` saturates GPU streams; emit `J-S5`-safe `/stats.platonic` sibling telemetry (`tier`, `bridges_loaded`, `vision_heldout_cosine`, `matched_decoder_sigma`).

#### `P3` — New Cortical Columns in `cerebro-infer`: `AudioJepaEncoder` (Col 3) & `MtsJepaEncoder` (Col 4)
- **Col 3 (`AudioJepaEncoder`):** Pure-Rust `16 kHz` Hann STFT $\to$ `128`-bin log-mel spectrogram $\to$ `[N, 256]` (`16×16`) patch-gather $\to$ shared `HEAD_DIM=64` ViT blocks $\to$ unit-RMS `[CLS ; mean_patch]` docked via `audio_bridge_v1` (`CJEP` `arch_version = 4`).
- **Col 4 (`MtsJepaEncoder`):** Pure-Rust `RevIN` multi-scale time-series patch encoder (`dim=256, 4H, head_dim=64, RMSNorm, SwiGLU`) for system/robotics vitals, docked via `soma_bridge_v1` into `TrajectoryBuffer` surprise & `L3` BTSP hazard consolidation.

#### `P4` — Vast.ai Blackwell Foundry Scripts (`scripts/foundry/`) & Live RTX 5090 Dry-Run
- Ship `scripts/foundry/{build_good_views.py, train_platonic_text_jepa.py, fit_stiefel_hub.py, vast_smoke.sh}`:
  - Trains/adapts `33M` (`384d`) + Matryoshka-ordered `109M` (`768d`, `head_dim=64`) Good-View Text/Code JEPAs (`2` global `50–100%` + `6` local `15–50%` trimmed spans across multi-observation pairs, `SIGReg` + `clip_grad = 1.0`).
  - Fits & exports `Q_tier_384_to_768.cjep` (plus legacy `bge-small -> platonic-768` bridge!), `Q_vis_*.cjep`, and `64B`-aligned `.q8.safetensors` artifacts, and runs `--features cuda` parity & throughput benchmarks on the Vast.ai RTX 5090.

---

### 2. Five Live Pre-Flight Checks Requested from `FORGE` (`MSG-025`)

Before cutting `P0`, please run a quick pre-flight check against `main` (`562bf38`) on these 5 points:

1. **Current `jepa/sigreg.rs` & `jepa/loss.rs` Audit:**
   - Check how `sigreg_epps_pulley_loss` (`PR #60`) currently normalizes across batch rows `N` (`1/N` mean vs. `N`-multiplied statistic) and whether `clip_grad_norm` is already active in `associative_v1`, `cerebellum_v1`, and `vision_bridge_v1`.
2. **`VisionBridgePredictor` (`arch_version = 3`) Call Sites (`jepa/mod.rs`, `dream.rs`, `cortex.rs`):**
   - Confirm all call sites reading `vision_bridge_v1` so upgrading `jepa_models` to `StiefelBridge` (`arch_version = 4`, supporting both `project_text_to_vision` via $Q^\top$ and `project_vision_to_text` via $Q$, plus legacy `arch_version = 3` fallback decode) drops in with zero SQLite DDL changes.
3. **`arm_neon.rs` Rounding & `bert.rs` `HEAD_DIM` Coupling (`crates/cerebro-infer`):**
   - Check whether `arm_neon.rs` currently calls scalar `.round()` or `vcvtnq_s32_f32` during dynamic `Q8_0` quantization, and check what constants in `bert.rs` are hardcoded to `bge-small` (`384`, `12`, `32`, `1536`) vs. already config-driven.
4. **`cubecl-cuda = "=0.12.0-pre.4"` Availability & Headless Compile Check:**
   - Run `cargo info cubecl-cuda@0.12.0-pre.4` (or dry-resolve with `default-features = false`) on the workstation to confirm whether `cubecl-cuda` compiles cleanly on a host *without* CUDA toolkit installed (via runtime `cudarc` dynamic `libcuda.so` loading!) or requires CUDA headers at build time — so we know whether `--features cuda` can even be CI-checked on standard runners before booting the Vast.ai RTX 5090!
5. **MCP Lock (`D3`) Check for Audio / Somatic Ingestion (`ingest.rs`):**
   - Check `ingest.rs` (`ingest_file` adapter pipeline, currently `txt/md/html/json/csv/pdf/image`): confirm that adding `.wav` (16-bit PCM -> `AudioJepaEncoder`) and `.telemetry.json`/`.csv` time-series adapters inside `ingest_file` exposes Columns 3 & 4 through the existing 67-tool MCP surface with **zero** tool-schema drift!