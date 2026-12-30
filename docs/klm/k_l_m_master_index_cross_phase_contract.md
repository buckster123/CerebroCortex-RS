# RFC-KLM-00: Master Architecture & Cross-Phase Contract (`CHARTER.md` `D23`–`D25`)

**Status:** Pre-Flight Audited (`MSG-044` verified against `main` @ `8ca9b8a`, `v1.3.0`, `428` green tests)  
**Workspace Targets:** `crates/cerebro-ann`, `crates/cerebro-spinal`, `crates/cerebro-foundry`, `crates/cerebro-infer`, `crates/cerebro`  
**Zero-New-Crate Invariant:** **0 new external crates added to `Cargo.lock`**; **`sqlite-vec` (`v0.1.9` C FFI) permanently removed**; **0 Python/PyTorch required** for organ training once Phase L lands.

---

## 1. Mission: Closing the Loop into a Pure-Rust Real-Time Embodied Exo-Brain

Across `D1`–`D22` (`v1.3.0`), `CerebroCortex-RS` proved that deterministic Rust memory mechanics (`ACT-R`/`FSRS`, `Layer-5` BTSP, `Flag-Complex` Cavity Topology, `Platonic` Stiefel Bridges) paired with tiny bounded-manifold integer organs (`Wernicke-1.5M`, `Striatum-TRM` `(S^2)^{128}`, `Broca-32M`, `mts-spinor-v1.1`) outperform dynamic Tool-RAG and unbounded `RMSNorm` recursion on real edge (`Pi 5` `NEON SDOT`, `10W XDNA 2 NPU`) and simulated robotics (`200 Hz` MuJoCo `bdx-blue-01`) workloads.

Phases **K, L, and M** eliminate the final three bottlenecks standing between `v1.3.0` and a self-contained, hard-real-time embodied robotics & agentic product:

1. **Phase K (`CHARTER.md` `D23` — `cerebro-ann` & `cerebro-spinal`):**
   - Evicts the last custom C vector extension (`sqlite-vec` `vec0`) in favor of a handrolled pure-Rust **`RaBitQ` (`[u64; 6]` popcount + analytical Cauchy–Schwarz pruning) + `Separated Q8_0` top-$k$ rerank** engine (`~12–35 µs` lock-free reads outside SQLite/`StorageCoordinator` locks).
   - Introduces a zero-dependency lock-free multi-rate **`cerebro-spinal`** nervous bus (`CachePadded` 3-slot `AtomicU8` wait-free `TripleBuffer`, `192 KiB` L2-resident `HotHazardSlab`, SPSC WAL rehearsal/somatic coalescer, and `/dev/shm` `bytemuck::Pod` `memmap2` shared-memory IPC dropping MuJoCo/robot round-trip latency from `~15–30 ms` stdio JSON-RPC down to **`< 50 µs`**).
2. **Phase L (`CHARTER.md` `D24` — `cerebro-foundry`):**
   - Replaces Python/PyTorch (`scripts/foundry/*.py`) with a **100% pure-Rust training crate & CLI** (`crates/cerebro-foundry`) built directly over `cerebro-infer`'s SIMD kernels and `cubek-matmul 0.4.0-pre.4` transposed mutable GPU `Handle`s (`Vulkan` + `CUDA`).
   - Handrolls tape-free `TrainableBlock::{forward, forward_jvp, backward}` (including forward-mode dual-number JVP for 1-step `MeanFlow`), the **`Muon`** 5-GEMM quintic Newton–Schulz orthogonalized-momentum optimizer (`+ f64`-clipped `AdamW`), and **`S3R-EC`** register-shared block-stochastic quantized backpropagation, exporting native `64B`-aligned `.q8.safetensors` & `CJEP v4` weights with bit-exact Rust parity.
3. **Phase M (`CHARTER.md` `D25` — Real-Time Predictive Sub-Cortical Robotics Organs):**
   - Compresses `16 s` dense-ViT CEM world-model planning down to **`~1.5–2.8 ms` (`350–650 Hz` capable)** via three tiny cooperating organs trained in pure-Rust `cerebro-foundry`:
     - **`Pulvinar-Slots` (`~3.8 MiB` `W8A8`):** `Causal-JEPA` masked-slot intervention + `SIGReg` extractor distilling ego-camera (`visor_cam`) + foot/contact sensors into `8` `(S^2)^{128}` object/terrain slots.
     - **`Cerebellum-MF` (`~4.6 MiB` `W8A8`):** `NFE = 1` 1-step `MeanFlow` continuous motor generator conditioned directly on `384d` Platonic Goal vectors + live `mts-spinor` soma + `Pulvinar` slots, emitting $K = 8$ candidate `8`-DoF horizon action chunks (`H = 16` steps) in `< 0.7 ms`.
     - **`Purkinje-WM` (`~3.1 MiB` `W8A8`, `[16, 384]` `(S^2)^{128}`):** Parallel action-prefix (`Fast-LeWM`) Spinor World Model reusing `gemm_s2_q8_l16` verbatim (`8` Pulvinar + `4` Soma body-chain + `3` Action-Prefix + `1` Goal/Hazard = `16` slots!) to predict future states *and* future **Glial Tension** $\hat{z}_{\text{glial}}$, vetoing knee stalls and asymmetric shoves *before* `bdx-blue-01` commits torque.

---

## 2. Five-Band Asynchronous Real-Time Operating Schedule

Once Phases K–M are active, `CerebroCortex-RS` operates across five decoupled biological frequency bands with **zero mutex or SQLite I/O blocking** on Bands 0 and 1:

| Band | Frequency | Active Organs & Thread Affinity | Per-Tick Budget | Lock-Free Cross-Band Seam (`cerebro-spinal`) |
| :--- | :---: | :--- | :---: | :--- |
| **Band 0: Spinal / Soma** | **`200–500 Hz`** | `mts-spinor-v1.1` (`75.8 µs` Zen 5 / `216.6 µs` Pi 5) + `HotHazardSlab` (`512 × Q8_0`) + servo PD | `< 0.35 ms` | Publishes `SomaFrame` (`384d` + `z_glial` + `32` raw vitals) to wait-free `TripleBuffer` / `/dev/shm` |
| **Band 1: Cerebellar MPC** | **`50–200 Hz`** | `Pulvinar-Slots` (`50 Hz`) + `Cerebellum-MF` (`K=8`, `NFE=1`) + `Purkinje-WM` (`[16, 384]` rollout & `z_glial` veto) | `1.5–3.0 ms` | Reads `GoalFrame` + `SomaFrame` + `HotHazardSlab`; writes winning `8`-DoF `ActionChunk` to `/dev/shm` |
| **Band 2: Thalamus / Striatum** | **`10–25 Hz`** | `TrajectoryBuffer` + `cerebro-ann` (`RaBitQ` `~20 µs` recall) + `Striatum-TRM` (`2.09 ms`) | `3.0–8.0 ms` | Swaps `Arc<HotHazardSlab>` (`std::sync::RwLock` nanosecond clone); escalates high-surprise events |
| **Band 3: Cortical LLM** | **`0.5–3 Hz`** *(Async)* | `Axon-RS` / `Dory-4B` (`10W XDNA 2 NPU`) or frontier agent via `--profile=slm` / `full` | `150–800 ms` | Publishes `384d` Platonic `GoalFrame` + symbolic task registers; never blocks Bands 0–2 |
| **Band 4: Hippocampal WAL** | **`0.2–2 Hz`** *(Background)* | Dedicated WAL drainer + `$0` / nightly `DreamEngine` + optional `cerebro-foundry` sleep pass | Batched I/O | Drains SPSC ring (`Two-Key BTSP` spikes + coalesced rehearsal deltas) into SQLite + `memories_ann` |

---

## 3. Non-Negotiable `CHARTER.md` Invariants Preserved Across `D23`–`D25`

1. **`D1` & `D10` (Single-File SQLite Truth & Multi-Process WAL):** `memories.embedding BLOB` remains canonical primary truth in `cerebro.db`. Explicit MCP write tools (`remember`, `update_memory`, `delete_memory`, `bulk_delete`, `restore_memory`) update SQLite and `RabitqIndex` **synchronously** before returning, preserving instant read-your-writes and cross-process `PRAGMA data_version` refresh between `cerebro-mcp` and `cerebro-api`.
2. **`D3` (67-Tool Full MCP + 3-Verb SLM Profile Lock):** Zero changes to any of the 67 `--profile=full` or 3 `--profile=slm` JSON schemas.
3. **`D4` (`~23 MB` Nano Tier Hermeticity):** When `--no-default-features` or `CEREBRO_EMBED_MODEL=""` is active, `RabitqIndex` and `HotHazardSlab` allocate `0` slab bytes (`Vec::new()`), keeping Nano RSS at `~23 MB` and `192.5 µs` `E1` FTS5 recall intact.
4. **`D7` (100% Commercial-Safe Pure-Rust Stack):** Evicting `sqlite-vec` leaves only bundled `libsqlite3-sys` (`SQLite` public domain) and `ring` (`rustls` TLS) as compiled C dependencies across all core crates, with **zero new external Cargo crates** introduced in K, L, or M.
5. **`D12` / `J-S5` (Lucida Forward-Compat):** `/stats.by_type` remains strictly `i64`; new telemetry emits under `/stats.ann` and `/stats.spinal`.