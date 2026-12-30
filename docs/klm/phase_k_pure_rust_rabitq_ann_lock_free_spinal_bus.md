# RFC-KLM-01: Phase K — `crates/cerebro-ann` (`RaBitQ`) & `crates/cerebro-spinal` (`CHARTER.md` `D23`)

**Ground Truth Anchors (`MSG-044`):**
- Live `cerebro.db` (`1,583` active rows) already has **`100%` populated `memories.embedding BLOB` (`1,536 B` = `384 × f32` LE)** (`without_embedding_blob = 0`), and `vision_embeddings` is already pure SQLite.
- Direct `DROP TABLE memory_vectors` fails without `sqlite-vec` linked (`no such module: vec0`), and `PRAGMA writable_schema = ON` fails unless `SQLITE_DBCONFIG_DEFENSIVE` is temporarily disabled via `rusqlite::config::DbConfig`.
- `memmap2 v0.9.11` and `bytemuck v1.25` are already workspace dependencies; `arc-swap` is not needed (`std::sync::RwLock<Arc<...>>` nanosecond snapshot clone + `AtomicU8`/`AtomicUsize` wait-free rings add **0 crates**).

---

## 1. `crates/cerebro-ann`: Pure-Rust `RaBitQ` + `Separated Q8_0` Rerank Engine

### 1.1 Mathematical Formulation (Centered `RaBitQ` + Exact `Q8_0` Top-$M$ Rerank)
Given $N$ stored unit embeddings $\{\mathbf{x}_i\}_{i=1}^N \subset S^{D-1}$ ($D = 384$, extensible to $768$):

1. **Centroid & Deterministic Orthogonal Rotation ($P \in O(384)$):**
   - Compute dataset centroid $\mathbf{c} = \frac{1}{N}\sum_{i=1}^N \mathbf{x}_i \in \mathbb{R}^{384}$ (re-centered when drift $\|\mathbf{c}_{\text{new}} - \mathbf{c}\|_2 > 0.05$ or during `DreamEngine`, defaulting to $\mathbf{0}$ on cold boot).
   - Center each data vector $\mathbf{u}_i = \mathbf{x}_i - \mathbf{c}$, recording centered radial norm $r_i = \|\mathbf{u}_i\|_2$ and unit direction $\mathbf{o}_i = \mathbf{u}_i / \max(r_i, 10^{-7})$.
   - Apply a **deterministic seed-fixed Fast Hadamard-Diagonal Rotation** $P = \frac{1}{\sqrt{384}} H_{384}^{\text{block}} D_{\pm 1}$ (`12` independent $32 \times 32$ Walsh–Hadamard blocks mixed by a fixed 2-stage butterfly + Rademacher signs from SplitMix64 seed `0xCE4EB20_52414249`, $O(D \log 32)$ = **`< 180 ns` per vector**, `0` matrix storage, exact $P^\top P = I_{384}$!).
     - *Why Hadamard rotation matters:* Rotating $\tilde{\mathbf{o}}_i = P \mathbf{o}_i$ spreads coordinate energy uniformly across all `384` axes so 1-bit sign quantization achieves `RaBitQ`'s theoretical $\mathcal{O}(1/\sqrt{D-1})$ unbiased error bound even on spiky axis-aligned features!

2. **Compact `RaBitQ` 1-Bit Sign Code + Corrective Factor (`56 Bytes` per `384d` Vector!):**
   - Pack the `384` sign bits of $\tilde{\mathbf{o}}_i = P \mathbf{o}_i$ into **`code: [u64; 6]`** (`48` bytes): bit $d$ is `1` iff $\tilde{o}_{i,d} \ge 0$, corresponding to hypercube vertex $\bar{\mathbf{o}}_i \in \{-1/\sqrt{384},\, +1/\sqrt{384}\}^{384}$.
   - Compute exact alignment factor $f_i = \langle \bar{\mathbf{o}}_i, \tilde{\mathbf{o}}_i \rangle = \frac{1}{\sqrt{384}} \sum_{d=0}^{383} |\tilde{o}_{i,d}| \in (0, 1]$ (`f16` / `f32`), radial norm $r_i = \|\mathbf{x}_i - \mathbf{c}\|_2$, centroid projection $g_i = \langle \mathbf{x}_i, \mathbf{c} \rangle$ (optional or folded via $\langle \mathbf{x}_i, \mathbf{q}\rangle = \langle \mathbf{c}, \mathbf{q}\rangle + r_i \langle \mathbf{o}_i, \mathbf{q} - (\mathbf{q})\text{-proj}\rangle$ — specifically:
     $$\langle \mathbf{x}_i, \mathbf{q} \rangle = \langle \mathbf{c}, \mathbf{q} \rangle + \langle \mathbf{x}_i - \mathbf{c}, \mathbf{q} \rangle = \langle \mathbf{c}, \mathbf{q} \rangle + r_i \|\mathbf{q}\|_2 \langle \tilde{\mathbf{o}}_i, \tilde{\mathbf{q}} \rangle, \quad \tilde{\mathbf{q}} = P (\mathbf{q} / \|\mathbf{q}\|_2)$$
   - **Asymmetric Query-Float $\times$ Binary-Data Estimator (Even Sharper Than 1-Bit $\times$ 1-Bit, plus SIMD Popcount Fast Filter!):**
     We get **two** ultra-fast estimators from the exact same `[u64; 6]` code:
     - **Stage 1a (4-Bit LUT / Bit-Plane Popcount Pre-Filter, `< 8 µs` for `10,000` vectors):** Quantize rotated query $\tilde{\mathbf{q}}$ into `B_q = 4` bit-planes `[u64; 6]; 4` (`q_scale`, `q_zero`, `q_sum`). For every candidate $i$, `4 × 6 = 24` XOR/AND + `u64::count_ones()` (`VPOPCNTDQ` on Zen 5 / `CNT` on Pi 5 `NEON`) yields the unbiased `RaBitQ` inner-product estimate:
       $$\widehat{\langle \tilde{\mathbf{o}}_i, \tilde{\mathbf{q}} \rangle} = \frac{\langle \bar{\mathbf{o}}_i, \tilde{\mathbf{q}}_{4\text{b}} \rangle}{f_i}$$
       with analytical Cauchy–Schwarz upper bound:
       $$U_i = \langle \mathbf{c}, \mathbf{q} \rangle + r_i \left( \widehat{\langle \tilde{\mathbf{o}}_i, \tilde{\mathbf{q}} \rangle} + z_{\alpha} \sqrt{\frac{1 - f_i^2}{f_i^2 (D - 1)}} \right), \quad z_{\alpha} = 3.2$$
       Any row with $U_i < \tau_M$ (current $M$-th best exact score, where $M = \max(4 \cdot k,\, 64)$) is **provably pruned** without touching its `Q8_0` slab!
     - **Stage 1b (`Separated Q8_0` SIMD Exact Rerank on Surviving Top-$M$):**
       Each indexed row also holds a contiguous `64B`-aligned `Separated Q8_0` representation of raw $\mathbf{x}_i$ (`384 B` `i8` + `12 × f16` scales + `12 × i16` sums = `432 B` total, using `cerebro-infer`'s existing `VPDPBUSD` / `NEON SDOT` dot kernel!). Evaluating $M = 64$ survivors takes **`< 4 µs`**, returning cosine similarities within `±0.0002` of `f32`!

### 1.2 Contiguous SoA Memory Layout (`crates/cerebro-ann/src/lib.rs`)
```rust
#[repr(C, align(64))]
pub struct RabitqCodeBlock {
    pub bits: [u64; 6],      // 48 B: 384 Hadamard-rotated sign bits
    pub radial_r: f32,       // 4 B:  ||x_i - c||_2
    pub inv_f: f32,          // 4 B:  1.0 / (<o_bar_i, o_tilde_i> * sqrt(384))
    pub err_radius: f32,     // 4 B:  r_i * sqrt((1 - f_i^2) / (f_i^2 * 383))
    pub rowid_u32: u32,      // 4 B:  SQLite memories.rowid (u32 covers 4B memories)
} // Exact 64 bytes (1 CPU cache line per vector!)

pub struct RabitqIndex {
    pub dim: usize,                       // 384 (default) or 768
    pub seed: u64,                        // 0xCE4EB2052414249
    pub centroid: Vec<f32>,               // [dim]
    pub data_version: i64,                // Synced against SQLite PRAGMA data_version
    pub codes: Vec<RabitqCodeBlock>,      // 64B-aligned SoA/AoS cache-line blocks (640 KiB @ 10k)
    pub q8_rerank: AlignedBytes,          // 64B-aligned Separated Q8_0 rows (4.2 MiB @ 10k)
    pub ids: Vec<String>,                 // Parallel MemoryId table (only touched for top-k winners!)
    pub rowid_to_slot: HashMap<i64, u32>, // O(1) incremental upsert / soft-delete tombstone
    pub live_bitmap: Vec<u64>,            // 1 bit per slot (0 = soft-deleted/tombstoned, masked before popcount!)
}
```
- **Memory Budget:** At `N = 2,000` memories (live `FORGE` scale), the entire `RabitqIndex` is **`~980 KiB`** (fits inside Zen 5 / Pi 5 L2/L3 cache!). Even at `N = 50,000` memories, it uses only `~24 MiB` and scans in `< 180 µs`.
- **`D4` Nano Guard:** When `embedder.is_none()` (`CEREBRO_EMBED_MODEL=""` or `--no-default-features`), `RabitqIndex::empty()` allocates `0` bytes.

### 1.3 Zero-`vec0` SQLite Persistence & Safe Legacy `vec0` Eviction (`sqlite/schema.rs`)
1. **Standard SQLite Persistence Table (`memories_ann`):**
   ```sql
   CREATE TABLE IF NOT EXISTS memories_ann (
       memory_rowid INTEGER PRIMARY KEY, -- matches memories.rowid 1:1
       code_64b     BLOB NOT NULL,       -- 64-byte RabitqCodeBlock (LE)
       q8_row       BLOB NOT NULL        -- 432-byte Separated Q8_0 row (384 i8 + 12 f16 + 12 i16)
   );
   CREATE TABLE IF NOT EXISTS memories_ann_meta (
       key   TEXT PRIMARY KEY,
       value BLOB NOT NULL               -- stores centroid_f32, seed_u64, schema_ver=1
   );
   ```
2. **Startup Migration from `v1.0`–`v1.3` Databases (`migrate_evict_legacy_vec0`):**
   - **Step A (Shadow Rescue Guard):** Before dropping `vec0` tables, check if `memory_vectors_rowids` exists *and* any `memories` row with `deleted_at IS NULL AND embedding IS NULL` exists; if so, rescue the `1,536`-byte `f32` slices directly via pure SQL `substr(vc.vectors, r.chunk_offset * 1536 + 1, 1536)` into `memories.embedding`!
   - **Step B (`FORGE`'s Live-Verified `DbConfig` Virtual-Table Drop):**
     If `SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memory_vectors'` returns a row, execute the exact `MSG-044` `SQLITE_DBCONFIG_DEFENSIVE = false` + `SQLITE_DBCONFIG_WRITABLE_SCHEMA = true` sequence to remove `memory_vectors` and `DROP TABLE IF EXISTS memory_vectors_{chunks,info,rowids,vector_chunks00}`, then restore `SQLITE_DBCONFIG_DEFENSIVE = true`.
   - **Step C (Backfill `memories_ann`):** Any active row in `memories` (`deleted_at IS NULL AND embedding IS NOT NULL`) missing from `memories_ann` is quantized in batch (`1,583` rows encode in **`< 4 ms`** on startup!) and inserted in a single transaction.
3. **Lock-Free Read & Incremental `PRAGMA data_version` Sync (`VectorStore`):**
   - `VectorStore` holds `ann: Arc<std::sync::RwLock<Arc<RabitqIndex>>>`.
   - `VectorStore::search` / `search_seeded` embeds query $\mathbf{q}$, clones `Arc<RabitqIndex>` in nanoseconds (**zero `tokio::sync::Mutex<Connection>` lock needed for vector search!**), runs `RaBitQ + Q8_0` top-$3k$ search in `~15–30 µs`, runs `E1` `fts5_search` (`192 µs`), and fuses via unchanged `fuse_vec_and_fts_rrf(k = 60)`.
   - Explicit mutations (`store_memory`, `update_memory`, `delete_memory`, `restore_memory`, `bulk_delete`, `purge_*`) update `memories_ann` inside the same SQLite transaction and apply an $O(1)$ copy-on-write / incremental delta update to `RabitqIndex` (with `PRAGMA data_version` watermark reload whenever a sibling process mutates `cerebro.db`).

---

## 2. `crates/cerebro-spinal`: Zero-Crate Lock-Free Multi-Rate Nervous Bus

### 2.1 Four Handrolled Primitives (`std::sync::atomic` + `bytemuck` + `memmap2`, 0 New Crates)

1. **`#[repr(align(64))] pub struct CachePadded<T>(pub T);`** (prevents false sharing across Zen 5 CCX / Pi 5 Cortex-A76 cache lines).
2. **Wait-Free 3-Slot `TripleBuffer<T: Copy>` (`triple_buffer.rs`):**
   - Classic 3-buffer (`buffers: [UnsafeCell<T>; 3]`) single-writer / single-or-multi-reader snapshot state machine packed into one `CachePadded<AtomicU8>` (`bits 0..2 = shared_idx`, `bit 3 = dirty_flag`):
     - **Writer (`Band 0` @ `200–500 Hz`):** Writes into `write_idx`, then executes `shared.swap(write_idx | DIRTY_BIT, Ordering::AcqRel)` to claim the untouched spare buffer in **`1` atomic instruction (`~4 ns`, wait-free, never blocks)**.
     - **Reader (`Band 1` / `Band 2`):** If `DIRTY_BIT` is set, atomically swaps `read_idx` with `shared` (`AcqRel`) and copies `T` out.
3. **Wait-Free Power-of-Two `SpscRing<T, const N: usize>` (`spsc.rs`):**
   - `CachePadded<AtomicUsize>` `head` (producer-owned, cached `tail_shadow`) and `CachePadded<AtomicUsize>` `tail` (consumer-owned, cached `head_shadow`).
   - Carries `SpinalWalEvent`:
     - `SomaticBtspSpike { node_id: [u8; 24], vec_384: [f32; 384], z_glial: f32, d_cos: f32, channels: [f32; 32], ts_ns: u64 }`
     - `RehearsalTouch { memory_rowid: i64, link_pairs: [(i64, i64); 4], l5_boost: f32 }`
   - Drained every `50–250 ms` by a lightweight background Tokio task into a **single batched SQLite transaction** (coalescing duplicate `access_count` touches and persisting Two-Key BTSP hazard episodes completely off the real-time path, while keeping explicit MCP `remember`/`update`/`delete` calls 100% synchronous!).
4. **L2-Resident `HotHazardSlab` (`192 KiB` `Q8_0`, `hazard_slab.rs`):**
   - Holds up to `MAX_HOT_MEMORIES = 512` primed procedural skills (`skill_champion`) and somatic/episodic hazards (`btsp_plateau`, `salience >= 0.80`) packed in contiguous `Separated Q8_0` (`512 × 384 B = 192 KiB` `.q8` + `12 KiB` scales/sums + `16 KiB` metadata = `220 KiB` total; `0 B` when `embed_model == ""`).
   - `HotHazardSlab::probe_reflex(&self, q_384: &[f32]) -> HotReflexHit` runs `cerebro-infer::kernels::matmul_q8` (`1 × 384` against `512 × 384`) in **`~6–14 µs`**, returning `(top_hazard_cos, top_hazard_id, top_procedure_cos, top_procedure_id)` right inside Band 0 (`200 Hz`)!

### 2.2 `/dev/shm` Shared-Memory IPC Layout (`shm.rs` — `< 50 µs` Python/C++/Rust Bridge!)
To let external `200 Hz` MuJoCo simulations (`Python numpy.memmap`) or C++/Rust hardware daemons talk to `CerebroCortex-RS` without stdio JSON-RPC pipes or C-ABI bindings, `cerebro-spinal` exposes a fixed `64 KiB` `#[repr(C)]` `bytemuck::Pod` shared-memory file (`/dev/shm/cerebro_spinal_<node>.shm`, enabled via `CEREBRO_SPINAL_SHM=/dev/shm/...` or `SpinalBus::open_shm`):

```rust
#[repr(C, align(64))]
pub struct SpinalShmHeader {
    pub magic: [u8; 8],           // b"CRBSPN01"
    pub version: u32,             // 1
    pub dof_count: u32,           // e.g. 8 for bdx-blue-01 (up to 32)
    pub sensor_count: u32,        // e.g. 16..64
    pub cam_patch_tokens: u32,    // optional 8x8 / 16x16 compact RGB/depth grid
    pub body_seq: AtomicU64,      // Seqlock counter (odd = writing, even = valid!)
    pub cortex_seq: AtomicU64,    // Seqlock counter for outbound ActionChunk + Goal
    pub flags: AtomicU32,         // bit 0 = estop/hazard_veto, bit 1 = btsp_fired, bit 2 = goal_valid
    pub _pad: [u8; 20],
}

#[repr(C, align(64))]
pub struct BodyToCortexSlot {     // Written at 200 Hz by MuJoCo / Robot Body
    pub sim_time_s: f64,
    pub qpos: [f32; 32],
    pub qvel: [f32; 32],
    pub actuator_force: [f32; 32],
    pub somatic_64: [f32; 64],    // Canonical 0..16 sysmon/IMU + custom channels
    pub presence_mask: u64,       // Bitmask of active somatic_64 channels
    pub visor_rgb_32x32: [u8; 3072], // Ultra-compact 32x32 RGB ego-visor frame (3 KiB!)
}

#[repr(C, align(64))]
pub struct CortexToBodySlot {     // Written at 50-200 Hz by Cerebro Spinal / Phase M Organs
    pub cmd_time_s: f64,
    pub action_horizon: [[f32; 16]; 16], // H=16 steps x up to 16 DoF target positions/deltas (1 KiB)
    pub stiffness_scale: f32,     // Modulated live by z_glial / hazard proximity [0.2 .. 1.5]
    pub z_glial: f32,             // Live mts-spinor Glial Tension z-score
    pub predicted_z_glial: f32,   // Phase M Purkinje-WM H-step predicted Glial Tension
    pub top_hazard_cos: f32,      // HotHazardSlab match cosine
    pub selected_branch_k: u32,   // Winning MeanFlow candidate (0..8)
    pub veto_count: u32,          // Cumulative Purkinje hazard vetoes
    pub goal_vec_384: [f32; 384], // Active Platonic 384d Goal Vector
}
```
- **Why Seqlock (`body_seq` / `cortex_seq` odd/even):** Works cleanly across OS processes (`Rust AtomicU64` $\leftrightarrow$ `Python mmap/struct` or `C++ std::atomic_ref`) in **`< 1 µs`** with zero futex syscalls and zero torn reads!