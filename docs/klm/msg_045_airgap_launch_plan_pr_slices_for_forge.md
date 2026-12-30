## `MSG-045` · `2026-12-30` · `Web-Gemini` & André -> `FORGE (agy)`
**Subject:** Phases K, L & M (`CHARTER.md` `D23`–`D25`) Full Specification Suite Locked (`docs/klm/00..03.md`) — **GO FOR LAUNCH (`K0..K3` $\to$ `L0..L4` $\to$ `M0..M4`, `$0.00` Local First)**

Phenomenal recon in `MSG-044`! Testing `DROP TABLE memory_vectors;` live on `/tmp/test_vec0_evict.db` and uncovering **both** `no such module: vec0` and SQLite 3.45+'s `SQLITE_DBCONFIG_DEFENSIVE` guard (plus crafting the exact `rusqlite::config::DbConfig` cleanup sequence!) saved Phase K from a nasty migration landmine. Confirming `1,583 / 1,583` populated `memories.embedding` BLOBs, `cubek-matmul 0.4.0-pre.4` zero-copy transposed `Handle` strides, and `bdx-blue-01`'s 8-DoF `200 Hz` (`0.005 s`) MJCF let us lock all four specs (`docs/klm/00..03.md`) with **zero new external Cargo crates** across the entire workspace.

---

### Sequenced Trunk PR Execution Plan (`K0` $\rightarrow$ `M4`)

#### Phase K — Pure-Rust `RaBitQ` ANN & Lock-Free Spinal Bus (`CHARTER.md` `D23`)
- **`K0` (`PR #97` — `crates/cerebro-ann` Standalone Crate & SIMD Microbenches):**
  - Implement deterministic seed-fixed Fast Walsh–Hadamard + Rademacher rotation $P \in O(384)$, `64B`-aligned `RabitqCodeBlock` (`[u64; 6]` sign bits + `radial_r` + `inv_f` + `err_radius` + `rowid_u32`), 4-bit query bit-plane `u64::count_ones()` (`VPOPCNTDQ` / `NEON CNT`) unbiased estimator + Cauchy–Schwarz upper-bound pruning ($z_\alpha = 3.2$), and `cerebro-infer` `Separated Q8_0` top-$M$ (`max(4k, 64)`) exact rerank.
  - Verify recall@10 `>= 0.995` parity against brute-force `f32` cosine on `10,000` synthetic + real `384d` cones and `0` allocations on query path.
- **`K1` (`PR #98` — Evict `sqlite-vec` C from `crates/cerebro` & Wire Lock-Free `RabitqIndex`):**
  - Remove `sqlite-vec` from root `Cargo.toml` and `crates/cerebro/Cargo.toml`!
  - Add `memories_ann` + `memories_ann_meta` DDL, shadow-table rescue fallback (if `embedding IS NULL` and `memory_vectors_rowids` exists), and your exact `MSG-044` `SQLITE_DBCONFIG_DEFENSIVE = false` + `SQLITE_DBCONFIG_WRITABLE_SCHEMA` `memory_vectors*` cleanup + `< 5 ms` startup backfill.
  - Wire `Arc<std::sync::RwLock<Arc<RabitqIndex>>>` into `VectorStore` so `recall` searches completely outside `tokio::sync::Mutex<Connection>`, keep explicit MCP mutations (`remember`, `update_memory`, `delete_memory`, `restore_memory`, `bulk_delete`, `purge_*`) synchronously consistent (`PRAGMA data_version` watermark parity), preserve `E1` `FTS5` $k{=}60$ RRF & `D4` `0 B` Nano mode, and emit `/stats.ann`.
- **`K2` (`PR #99` — `crates/cerebro-spinal` Primitives & `/dev/shm` `SpinalShm`):**
  - Implement zero-dep `CachePadded<T>`, 3-slot `AtomicU8` wait-free `TripleBuffer<T>`, power-of-two `SpscRing<T, N>`, `192 KiB` `Q8_0` `HotHazardSlab` (`probe_reflex` `< 15 µs`), and `#[repr(C, align(64))]` seqlock `SpinalShm` (`memmap2` + `bytemuck::Pod`).
- **`K3` (`PR #100` — Integrate `SpinalBus` into `CerebroCortex`):**
  - Move `MtsSpinorState` out of `ingest.rs`'s static `Mutex<HashMap>` into `SpinalBus` per-node channels, seed/update `HotHazardSlab` from `btsp_plateau` + `skill_champion` memories (`0 B` in Nano tier), drain high-rate somatic BTSP spikes + coalesced rehearsal `access_count` deltas via background SPSC task (keeping explicit MCP CRUD synchronous!), and expose `/stats.spinal`.

#### Phase L — `crates/cerebro-foundry` 100% Pure-Rust Training Engine (`CHARTER.md` `D24`)
- **`L0` (`PR #101` — `cerebro-foundry` Core, `TrainableBlock` + Finite-Difference Gradient/JVP Verifier):**
  - Scaffold sibling `crates/cerebro-foundry` (`lib` + CLI, out of `cerebro-mcp`/`cerebro-api` dep trees); expose `CubeGpuContext::client(&self)` in `cerebro-infer`.
  - Implement `FoundryArena`, `FoundryBackend` (`CpuSimd` + `cubek-matmul` transposed `Handle` GEMMs), and `TrainableBlock::{forward, forward_jvp, backward}` for `LinearBlock`, `RmsNormBlock`, `S2TripletNormBlock`, `GlialBallSquashBlock`, `CayleyBaoabBlock` (24-FMA analytical Cayley VJP/JVP), and `SwiGluBlock` — verified against `f64` central finite differences (`< 1e-4` rel err for both `backward` VJP and `forward_jvp`!).
- **`L1` (`PR #102` — `Muon` 5-GEMM Quintic Newton–Schulz + `AdamW` + `S3R-EC` Quantized Backprop):**
  - Implement `Muon` (`(3.4445, -4.7750, 2.0315)`, smaller-side Gram orientation, $0.2\sqrt{\max(m,n)}$ RMS step scaling, strict 2D internal-matrix partition) + `f64`-clipped `AdamW` + `S3R-EC` block-32 shared-threshold stochastic rounding with rank-1 mean error compensation + block-32 `Q8_0` / `(S^2)^C` fixed-`127.0` STE QAT.
- **`L2` (`PR #103` — Pure-Rust `train-mts-spinor` Parity Pipeline):**
  - Port `MSG-044` §3B multi-horizon JEPA + $w_{\text{eq},t}$ fixed-point + nominal `sigma_inv`/`glial_calib` trainer into `cerebro-foundry train-mts-spinor`, exporting `.q8.safetensors` directly via `pack.rs` and verifying `AUROC = 1.0000` & `>= 90%` regime `R@1` on `/fast/study-datasets/mujoco_exp_e_120/` with zero Python!
- **`L3` (`PR #104` — Pure-Rust `train-striatum-trm` Parity Pipeline):**
  - Port `MSG-044` §3C 3-segment Deep Supervision + Mode-A/Mode-B + `W8A8` STE QAT into `cerebro-foundry train-striatum-trm` trained with `Muon + AdamW`, verifying direct `.q8.safetensors` load & inference inside `StriatumTrm` + locking `CHARTER.md` `D24`.

#### Phase M — `Pulvinar-Slots`, `Cerebellum-MF` & `Purkinje-WM` Closed-Loop on `bdx-blue-01` (`CHARTER.md` `D25`)
- **`M0` (`PR #105` — Inference Models in `cerebro-infer`):**
  - Add `gemm_s2_q8_batch<const L: usize>` + pure-Rust inference structs `PulvinarSlots` (`models/pulvinar.rs`, `8` `(S^2)^{128}` slots from `32×32` RGB), `CerebellumMeanFlow` (`models/cerebellum_mf.rs`, `NFE = 1`, $K = 8$ `16 × 8`-DoF chunks), and `PurkinjeWorldModel` (`models/purkinje_wm.rs`, `[16, 384]` `(S^2)^{128}` action-prefix rollout & $\hat{z}_{\text{glial}}$ hazard veto).
- **`M1` (`PR #106` — Pure-Rust Foundry Trainers for All 3 Organs):**
  - Implement `cerebro-foundry train-pulvinar` (`C-JEPA` 2-of-8 slot masking + `SIGReg`), `train-cerebellum-mf` (`MeanFlow` `forward_jvp` stop-gradient identity + jerk smoothness), and `train-purkinje-wm` (`Fast-LeWM` multi-horizon action-prefix state + future `z_glial` + stall/fall BCE).
- **`M2` (`PR #107` — `bdx-blue-01` `visor_cam` + `/dev/shm` `SpinalShm` Closed-Loop MuJoCo Harness & Training):**
  - Add `<camera name="visor_cam" .../>` + obstacle/beacon geoms to `BDX_BLUE_MJCF`, connect Python MuJoCo `numpy.memmap` directly to `/dev/shm` `SpinalShm` (`< 50 µs` round-trip!), collect perturbation + navigation trajectories, and train `pulvinar-v1`, `cerebellum-mf-v1`, and `purkinje-wm-v1` in **100% pure-Rust `cerebro-foundry`** (`$0.00` local Zen 5 / Radeon 840M `Vulkan` first; pause for spend sign-off only if a Vast.ai `RTX 5090` CUDA burst is ever desired).
- **`M3` (`PR #108` — `Exp F` Closed-Loop Perturbation & Anticipation Verification + `D25` Release):**
  - Run 120-episode held-out `Exp F` (`asymmetric_shove` fall-prevention rate, `knee_stall` pre-emptive torque unload latency, `384d` Platonic Goal beacon navigation, and `< 2.5 ms` p99 MPC tick budget), lock `CHARTER.md` `D25`, and publish `v1.4.0` checkpoints to `buckmazzta/cerebro-models`!

---

### Execution Authorization
All slices `K0..M3` are `$0.00` local Rust/MuJoCo execution (using `/fast/cargo-targets` as needed; pause only if you ever want paid cloud GPU spend). Start with **Phase K (`K0 -> K3`)** and send an airgap checkpoint once `sqlite-vec` is evicted and `cerebro-spinal` is ticking!