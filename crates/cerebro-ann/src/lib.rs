//! `crates/cerebro-ann` — Handrolled Pure-Rust Centered `RaBitQ` Popcount + `Separated Q8_0`
//! SIMD Rerank ANN Engine (`CHARTER.md` `D23`, `RFC-KLM-01` §1).
//!
//! Evicts the `sqlite-vec` (`vec0`) C extension with **zero new external Cargo crates**:
//! 1. **Stage 1a (`RaBitQ` 4-Bit Query Bit-Plane Popcount Filter):**
//!    Rotates centered unit directions via a deterministic 2-pass Fast Walsh–Hadamard + Rademacher
//!    orthogonal butterfly $P \in O(D)$, packs 384 sign bits + analytical corrective/error scalars
//!    into an exact 1-cache-line `64B` [`RabitqCodeBlock`], and evaluates unbiased inner-product
//!    estimates + Cauchy–Schwarz upper bounds ($z_\alpha = 3.2$) via `u64::count_ones()`
//!    (`VPOPCNTDQ` on Zen 5 `AVX-512` / `CNT` on Pi 5 `NEON`).
//! 2. **Stage 1b (`Separated Q8_0` SIMD Exact Rerank on Surviving Candidates):**
//!    Seeds $\tau_M^{\text{exact}}$ ($M = \max(4k, 64)$) on the top-$M$ `RaBitQ` estimates first,
//!    then evaluates exact `cerebro-infer` `VPDPBUSD` / `AVX2` / `NEON SDOT` `Q8_0` dots strictly on
//!    unpruned candidates with $U_i \ge \tau_M^{\text{exact}}$ (`Recall@10 >= 0.998`, `0` heap allocs
//!    on steady-state search).

pub mod code;
pub mod rotation;

use std::{collections::HashMap, fmt, sync::Mutex};

use cerebro_infer::{
    active_simd_backend,
    kernels::{matmul_q8_with_backend, quantize_activations_q8},
    Q8MatrixView, QuantizedInput, Q8_BLOCK_SIZE,
};
use half::f16;
use serde::{Deserialize, Serialize};

pub use code::{
    pack_q8_row_wire, q8_row_wire_bytes, quantize_unit_vec_to_q8_parts, unpack_q8_row_wire,
    AlignedI8Slab, RabitqCodeBlock, RABITQ_CODE_BYTES,
};
pub use rotation::{
    fwht32_normalized_in_place, splitmix64_next, HadamardRotation, DEFAULT_RABITQ_SEED,
    RABITQ_BLOCK_LEN,
};

pub const DEFAULT_ANN_DIM: usize = 384;
/// Analytical Cauchy–Schwarz confidence multiplier ($z_\alpha = 3.2$, `RFC-KLM-01` §1.1).
pub const DEFAULT_PRUNE_Z_ALPHA: f32 = 3.2;
/// Minimum top-$M$ exact-rerank pool floor (`M = max(4 * k, 64)`).
pub const MIN_RERANK_POOL: usize = 64;

#[derive(Debug)]
pub enum AnnError {
    DimensionMismatch { expected: usize, got: usize },
    InvalidDimension(usize),
    CorruptBlob(String),
}

impl fmt::Display for AnnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, got } => {
                write!(
                    f,
                    "ANN vector dimension mismatch: expected {expected}, got {got}"
                )
            }
            Self::InvalidDimension(d) => {
                write!(f, "ANN dimension ({d}) must be a positive multiple of 64")
            }
            Self::CorruptBlob(msg) => write!(f, "corrupt ANN persisted blob: {msg}"),
        }
    }
}

impl std::error::Error for AnnError {}

/// One ranked ANN search result.
#[derive(Debug, Clone, PartialEq)]
pub struct RabitqHit {
    pub memory_id: String,
    pub rowid: i64,
    pub similarity: f32,
}

/// Per-query execution telemetry (`Stage 1a` popcount candidates vs `Stage 1b` `Q8_0` evaluations).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct RabitqSearchStats {
    pub live_scanned: usize,
    pub q8_evaluated: usize,
    pub pruned_by_bound: usize,
}

/// Telemetry snapshot exposed under `/stats.ann` (`CHARTER.md` `D12` / `J-S5` sibling block).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnnTelemetry {
    pub engine: &'static str,
    pub dim: usize,
    pub live_vectors: usize,
    pub total_slots: usize,
    pub memory_bytes: usize,
    pub data_version: i64,
    pub simd_backend: String,
}

/// Reusable zero-allocation query workspace for [`RabitqIndex::search_into_with_scratch`].
#[derive(Debug)]
pub struct RabitqSearchScratch {
    q_unit: Vec<f32>,
    q_rot: Vec<f32>,
    q_4b_recon: Vec<f32>,
    q_planes: Vec<[u64; 4]>, // per 64-bit word: 4 bit-planes
    q_in: QuantizedInput,
    /// `(est_sim, upper_bound, slot_u32)` across live candidates.
    candidates: Vec<(f32, f32, u32)>,
    /// Bitset marking which slots already had their exact `Q8_0` dot evaluated during seed pass.
    evaluated_bits: Vec<u64>,
    /// Top-$M$ exact `(similarity, slot_u32)` min-tracked pool.
    top_exact: Vec<(f32, u32)>,
}

impl Default for RabitqSearchScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl RabitqSearchScratch {
    pub fn new() -> Self {
        Self {
            q_unit: Vec::new(),
            q_rot: Vec::new(),
            q_4b_recon: Vec::new(),
            q_planes: Vec::new(),
            q_in: QuantizedInput::with_capacity(DEFAULT_ANN_DIM),
            candidates: Vec::new(),
            evaluated_bits: Vec::new(),
            top_exact: Vec::new(),
        }
    }

    /// Pre-size internal buffers for `dim` and `max_slots` so subsequent searches allocate `0` bytes.
    pub fn reserve_for(&mut self, dim: usize, max_slots: usize, max_rerank_m: usize) {
        if self.q_unit.len() < dim {
            self.q_unit.resize(dim, 0.0);
            self.q_rot.resize(dim, 0.0);
            self.q_4b_recon.resize(dim, 0.0);
        }
        let words = dim.div_ceil(64);
        if self.q_planes.len() < words {
            self.q_planes.resize(words, [0u64; 4]);
        }
        self.q_in.resize(1, dim.max(Q8_BLOCK_SIZE));
        if self.candidates.capacity() < max_slots {
            self.candidates
                .reserve(max_slots - self.candidates.capacity());
        }
        let eval_words = max_slots.div_ceil(64);
        if self.evaluated_bits.len() < eval_words {
            self.evaluated_bits.resize(eval_words, 0);
        }
        if self.top_exact.capacity() < max_rerank_m {
            self.top_exact
                .reserve(max_rerank_m - self.top_exact.capacity());
        }
    }
}

/// Persisted row tuple `(memory_rowid, memory_id, code_64b, q8_row, ext_bits_le)` for fast SQLite boot.
pub struct PersistedAnnRow<'a> {
    pub rowid: i64,
    pub memory_id: String,
    pub code_64b: &'a [u8],
    pub q8_row: &'a [u8],
}

/// Contiguous lock-free-snapshot-ready `RaBitQ + Separated Q8_0` ANN index (`RFC-KLM-01` §1.2).
pub struct RabitqIndex {
    dim: usize,
    seed: u64,
    rotator: HadamardRotation,
    centroid: Vec<f32>,
    centroid_axis: Vec<f32>,
    has_centroid_axis: bool,
    data_version: i64,
    codes: Vec<RabitqCodeBlock>,
    /// Extra `[u64]` sign words per slot when `dim > 384` (e.g. `6` words/slot for `dim = 768`; `0` bytes at `384d`!).
    ext_bits: Vec<u64>,
    /// `Separated Q8_0` rerank slab (`64B`-aligned `i8` rows + `f16` scales + `i16` sums).
    q8_data: AlignedI8Slab,
    q8_scales: Vec<f16>,
    q8_sums: Vec<i16>,
    ids: Vec<String>,
    rowids: Vec<i64>,
    rowid_to_slot: HashMap<i64, u32>,
    live_bitmap: Vec<u64>,
    live_count: usize,
    scratch_pool: [Mutex<Option<RabitqSearchScratch>>; 4],
}

impl Clone for RabitqIndex {
    fn clone(&self) -> Self {
        Self {
            dim: self.dim,
            seed: self.seed,
            rotator: self.rotator.clone(),
            centroid: self.centroid.clone(),
            centroid_axis: self.centroid_axis.clone(),
            has_centroid_axis: self.has_centroid_axis,
            data_version: self.data_version,
            codes: self.codes.clone(),
            ext_bits: self.ext_bits.clone(),
            q8_data: self.q8_data.clone(),
            q8_scales: self.q8_scales.clone(),
            q8_sums: self.q8_sums.clone(),
            ids: self.ids.clone(),
            rowids: self.rowids.clone(),
            rowid_to_slot: self.rowid_to_slot.clone(),
            live_bitmap: self.live_bitmap.clone(),
            live_count: self.live_count,
            scratch_pool: [
                Mutex::new(None),
                Mutex::new(None),
                Mutex::new(None),
                Mutex::new(None),
            ],
        }
    }
}

impl fmt::Debug for RabitqIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RabitqIndex")
            .field("dim", &self.dim)
            .field("live_count", &self.live_count)
            .field("slots", &self.codes.len())
            .field("data_version", &self.data_version)
            .finish()
    }
}

impl RabitqIndex {
    /// Zero-byte `D4` Nano-tier index (`embed_model == ""` or `--no-default-features`).
    pub fn empty() -> Self {
        Self {
            dim: 0,
            seed: DEFAULT_RABITQ_SEED,
            rotator: HadamardRotation::empty(),
            centroid: Vec::new(),
            centroid_axis: Vec::new(),
            has_centroid_axis: false,
            data_version: 0,
            codes: Vec::new(),
            ext_bits: Vec::new(),
            q8_data: AlignedI8Slab::new(),
            q8_scales: Vec::new(),
            q8_sums: Vec::new(),
            ids: Vec::new(),
            rowids: Vec::new(),
            rowid_to_slot: HashMap::new(),
            live_bitmap: Vec::new(),
            live_count: 0,
            scratch_pool: [
                Mutex::new(None),
                Mutex::new(None),
                Mutex::new(None),
                Mutex::new(None),
            ],
        }
    }

    /// Create an empty active index for dimension `dim` (`384` default, must be a multiple of `64`).
    pub fn new(dim: usize) -> Result<Self, AnnError> {
        Self::with_seed_and_centroid(dim, DEFAULT_RABITQ_SEED, vec![0.0f32; dim], 0)
    }

    pub fn with_seed_and_centroid(
        dim: usize,
        seed: u64,
        centroid: Vec<f32>,
        data_version: i64,
    ) -> Result<Self, AnnError> {
        if dim == 0 || !dim.is_multiple_of(64) {
            return Err(AnnError::InvalidDimension(dim));
        }
        if centroid.len() != dim {
            return Err(AnnError::DimensionMismatch {
                expected: dim,
                got: centroid.len(),
            });
        }
        let mut centroid_axis = vec![0.0f32; dim];
        let has_centroid_axis = normalize_l2(&centroid, &mut centroid_axis);
        Ok(Self {
            dim,
            seed,
            rotator: HadamardRotation::new(dim, seed),
            centroid,
            centroid_axis,
            has_centroid_axis,
            data_version,
            codes: Vec::new(),
            ext_bits: Vec::new(),
            q8_data: AlignedI8Slab::new(),
            q8_scales: Vec::new(),
            q8_sums: Vec::new(),
            ids: Vec::new(),
            rowids: Vec::new(),
            rowid_to_slot: HashMap::new(),
            live_bitmap: Vec::new(),
            live_count: 0,
            scratch_pool: [
                Mutex::new(None),
                Mutex::new(None),
                Mutex::new(None),
                Mutex::new(None),
            ],
        })
    }

    /// Bulk-build a centered `RabitqIndex` from `(rowid, memory_id, embedding_f32)` rows,
    /// computing the empirical dataset centroid $\mathbf{c} = \frac{1}{N}\sum \hat{\mathbf{x}}_i$.
    pub fn build_from_f32_rows(
        dim: usize,
        seed: u64,
        data_version: i64,
        rows: &[(i64, String, Vec<f32>)],
    ) -> Result<Self, AnnError> {
        if dim == 0 || !dim.is_multiple_of(64) {
            return Err(AnnError::InvalidDimension(dim));
        }
        let mut centroid = vec![0.0f32; dim];
        if !rows.is_empty() {
            let mut acc = vec![0.0f64; dim];
            let mut valid_n = 0usize;
            let mut unit_tmp = vec![0.0f32; dim];
            for (_, _, emb) in rows {
                if emb.len() != dim {
                    return Err(AnnError::DimensionMismatch {
                        expected: dim,
                        got: emb.len(),
                    });
                }
                if normalize_l2(emb, &mut unit_tmp) {
                    for d in 0..dim {
                        acc[d] += unit_tmp[d] as f64;
                    }
                    valid_n += 1;
                }
            }
            if valid_n > 0 {
                let inv_n = 1.0 / (valid_n as f64);
                for d in 0..dim {
                    centroid[d] = (acc[d] * inv_n) as f32;
                }
            }
        }

        let mut idx = Self::with_seed_and_centroid(dim, seed, centroid, data_version)?;
        idx.reserve(rows.len());
        for (rowid, mid, emb) in rows {
            let _ = idx.upsert_f32(*rowid, mid.clone(), emb)?;
        }
        Ok(idx)
    }

    /// Fast startup loader hydrating directly from persisted `memories_ann` BLOBs (`D = 384`).
    pub fn from_persisted_rows(
        dim: usize,
        seed: u64,
        centroid: Vec<f32>,
        data_version: i64,
        rows: &[PersistedAnnRow<'_>],
    ) -> Result<Self, AnnError> {
        if dim != DEFAULT_ANN_DIM {
            return Err(AnnError::InvalidDimension(dim));
        }
        let mut idx = Self::with_seed_and_centroid(dim, seed, centroid, data_version)?;
        idx.reserve(rows.len());
        for row in rows {
            let code = RabitqCodeBlock::from_le_bytes(row.code_64b)?;
            idx.upsert_encoded(row.rowid, row.memory_id.clone(), code, row.q8_row)?;
        }
        Ok(idx)
    }

    pub fn reserve(&mut self, additional: usize) {
        if self.dim == 0 || additional == 0 {
            return;
        }
        let blocks = self.dim / Q8_BLOCK_SIZE;
        self.codes.reserve(additional);
        let ext_words = self.ext_words_per_slot();
        if ext_words > 0 {
            self.ext_bits.reserve(additional * ext_words);
        }
        let target_bytes = (self.codes.len() + additional) * self.dim;
        if self.q8_data.capacity_bytes() < target_bytes {
            let mut next = AlignedI8Slab::with_capacity_bytes(target_bytes);
            if !self.q8_data.is_empty() {
                next.push_row(self.q8_data.as_slice());
            }
            self.q8_data = next;
        }
        self.q8_scales.reserve(additional * blocks);
        self.q8_sums.reserve(additional * blocks);
        self.ids.reserve(additional);
        self.rowids.reserve(additional);
        self.rowid_to_slot.reserve(additional);
    }

    #[inline]
    pub fn is_nano_empty(&self) -> bool {
        self.dim == 0
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    #[inline]
    pub fn centroid(&self) -> &[f32] {
        &self.centroid
    }

    #[inline]
    pub fn data_version(&self) -> i64 {
        self.data_version
    }

    #[inline]
    pub fn set_data_version(&mut self, data_version: i64) {
        self.data_version = data_version;
    }

    #[inline]
    pub fn live_count(&self) -> usize {
        self.live_count
    }

    #[inline]
    pub fn slot_count(&self) -> usize {
        self.codes.len()
    }

    #[inline]
    pub fn live_bitmap(&self) -> &[u64] {
        &self.live_bitmap
    }

    #[inline]
    pub fn slot_for_rowid(&self, rowid: i64) -> Option<u32> {
        self.rowid_to_slot.get(&rowid).copied()
    }

    /// Total heap footprint in bytes (`0` bytes in `D4` Nano tier!).
    pub fn memory_bytes(&self) -> usize {
        if self.dim == 0 {
            return 0;
        }
        self.centroid.capacity() * 4
            + self.codes.capacity() * std::mem::size_of::<RabitqCodeBlock>()
            + self.ext_bits.capacity() * 8
            + self.q8_data.capacity_bytes()
            + self.q8_scales.capacity() * 2
            + self.q8_sums.capacity() * 2
            + self
                .ids
                .iter()
                .map(|s| s.capacity() + std::mem::size_of::<String>())
                .sum::<usize>()
            + self.rowids.capacity() * 8
            + self.live_bitmap.capacity() * 8
    }

    pub fn telemetry(&self) -> AnnTelemetry {
        AnnTelemetry {
            engine: if self.dim == 0 {
                "nano_disabled"
            } else {
                "rabitq_q8_v1"
            },
            dim: self.dim,
            live_vectors: self.live_count,
            total_slots: self.codes.len(),
            memory_bytes: self.memory_bytes(),
            data_version: self.data_version,
            simd_backend: format!("{:?}", active_simd_backend()),
        }
    }

    #[inline]
    fn ext_words_per_slot(&self) -> usize {
        self.dim.div_ceil(64).saturating_sub(6)
    }

    /// Encode a raw `f32` vector into `(RabitqCodeBlock, q8_row_wire_bytes)` without mutating `self`.
    pub fn encode_vector(
        &self,
        rowid: i64,
        embedding: &[f32],
    ) -> Result<(RabitqCodeBlock, Vec<u8>, Vec<u64>), AnnError> {
        if embedding.len() != self.dim {
            return Err(AnnError::DimensionMismatch {
                expected: self.dim,
                got: embedding.len(),
            });
        }
        let mut x_unit = vec![0.0f32; self.dim];
        let non_zero = normalize_l2(embedding, &mut x_unit);

        let blocks = self.dim / Q8_BLOCK_SIZE;
        let mut q8 = vec![0i8; self.dim];
        let mut scales = vec![f16::ZERO; blocks];
        let mut sums = vec![0i16; blocks];
        if non_zero {
            quantize_unit_vec_to_q8_parts(&x_unit, &mut q8, &mut scales, &mut sums);
        }
        let q8_wire = pack_q8_row_wire(&q8, &scales, &sums);

        // Project out unit cone axis `c_hat` so shared cone energy `g_i = <x_hat, c_hat>` is exact!
        let proj_c = if non_zero && self.has_centroid_axis {
            x_unit
                .iter()
                .zip(self.centroid_axis.iter())
                .map(|(&x, &c)| x * c)
                .sum::<f32>()
        } else {
            0.0
        };
        let mut o_tilde = vec![0.0f32; self.dim];
        let mut r_sq = 0.0f32;
        if non_zero {
            if self.has_centroid_axis {
                for d in 0..self.dim {
                    let u = x_unit[d] - proj_c * self.centroid_axis[d];
                    o_tilde[d] = u;
                    r_sq += u * u;
                }
            } else {
                o_tilde.copy_from_slice(&x_unit);
                r_sq = 1.0;
            }
        }
        let radial_r = r_sq.sqrt();
        if radial_r > 1e-7 {
            let inv_r = 1.0 / radial_r;
            for v in &mut o_tilde {
                *v *= inv_r;
            }
            self.rotator.rotate_in_place(&mut o_tilde);
        } else {
            o_tilde.fill(0.0);
        }

        let total_words = self.dim / 64;
        let mut bits_head = [0u64; 6];
        let mut ext = vec![0u64; total_words.saturating_sub(6)];
        let mut l1_abs = 0.0f32;

        for (d, &val) in o_tilde.iter().enumerate() {
            l1_abs += val.abs();
            if val >= 0.0 {
                let w = d >> 6;
                let b = d & 63;
                if w < 6 {
                    bits_head[w] |= 1u64 << b;
                } else {
                    ext[w - 6] |= 1u64 << b;
                }
            }
        }

        let sqrt_d = (self.dim as f32).sqrt();
        let f_align = if radial_r > 1e-7 {
            (l1_abs / sqrt_d).clamp(1e-4, 1.0)
        } else {
            1.0
        };
        let scaled_inv_f = if radial_r > 1e-7 {
            radial_r / l1_abs.max(1e-5)
        } else {
            0.0
        };
        let err_radius = if radial_r > 1e-7 && self.dim > 1 {
            let f2 = (f_align * f_align).clamp(1e-6, 1.0);
            radial_r * ((1.0 - f2).max(0.0) / (f2 * ((self.dim - 1) as f32))).sqrt()
        } else {
            0.0
        };

        let block = RabitqCodeBlock {
            bits: bits_head,
            proj_c,
            scaled_inv_f,
            err_radius,
            rowid_u32: rowid as u32,
        };
        Ok((block, q8_wire, ext))
    }

    /// Upsert a raw `f32` embedding in $O(1)$ and return `(RabitqCodeBlock, q8_row_wire)` for SQLite persistence.
    pub fn upsert_f32(
        &mut self,
        rowid: i64,
        memory_id: String,
        embedding: &[f32],
    ) -> Result<(RabitqCodeBlock, Vec<u8>), AnnError> {
        let (code, q8_wire, ext) = self.encode_vector(rowid, embedding)?;
        self.upsert_encoded_with_ext(rowid, memory_id, code, &q8_wire, &ext)?;
        Ok((code, q8_wire))
    }

    /// Upsert a pre-encoded `D = 384` row loaded from `memories_ann`.
    pub fn upsert_encoded(
        &mut self,
        rowid: i64,
        memory_id: String,
        code: RabitqCodeBlock,
        q8_wire: &[u8],
    ) -> Result<(), AnnError> {
        if self.ext_words_per_slot() != 0 {
            return Err(AnnError::InvalidDimension(self.dim));
        }
        self.upsert_encoded_with_ext(rowid, memory_id, code, q8_wire, &[])
    }

    fn upsert_encoded_with_ext(
        &mut self,
        rowid: i64,
        memory_id: String,
        code: RabitqCodeBlock,
        q8_wire: &[u8],
        ext: &[u64],
    ) -> Result<(), AnnError> {
        let blocks = self.dim / Q8_BLOCK_SIZE;
        let ext_words = self.ext_words_per_slot();
        assert_eq!(ext.len(), ext_words);

        let mut row_q8 = vec![0i8; self.dim];
        let mut row_sc = vec![f16::ZERO; blocks];
        let mut row_sm = vec![0i16; blocks];
        unpack_q8_row_wire(q8_wire, self.dim, &mut row_q8, &mut row_sc, &mut row_sm)?;

        if let Some(&slot_u32) = self.rowid_to_slot.get(&rowid) {
            let slot = slot_u32 as usize;
            self.codes[slot] = code;
            if ext_words > 0 {
                self.ext_bits[slot * ext_words..(slot + 1) * ext_words].copy_from_slice(ext);
            }
            self.q8_data
                .row_mut(slot, self.dim)
                .copy_from_slice(&row_q8);
            self.q8_scales[slot * blocks..(slot + 1) * blocks].copy_from_slice(&row_sc);
            self.q8_sums[slot * blocks..(slot + 1) * blocks].copy_from_slice(&row_sm);
            self.ids[slot] = memory_id;
            self.rowids[slot] = rowid;
            self.set_live_bit(slot, true);
        } else {
            let slot = self.codes.len();
            self.codes.push(code);
            if ext_words > 0 {
                self.ext_bits.extend_from_slice(ext);
            }
            self.q8_data.push_row(&row_q8);
            self.q8_scales.extend_from_slice(&row_sc);
            self.q8_sums.extend_from_slice(&row_sm);
            self.ids.push(memory_id);
            self.rowids.push(rowid);
            let word_idx = slot >> 6;
            if word_idx >= self.live_bitmap.len() {
                self.live_bitmap.resize(word_idx + 1, 0);
            }
            self.set_live_bit(slot, true);
            self.rowid_to_slot.insert(rowid, slot as u32);
        }
        Ok(())
    }

    #[inline]
    pub fn is_slot_live(&self, slot: usize) -> bool {
        let w = slot >> 6;
        let b = slot & 63;
        w < self.live_bitmap.len() && ((self.live_bitmap[w] >> b) & 1) != 0
    }

    #[inline]
    fn set_live_bit(&mut self, slot: usize, live: bool) -> bool {
        let w = slot >> 6;
        let b = slot & 63;
        let mask = 1u64 << b;
        let was_live = (self.live_bitmap[w] & mask) != 0;
        if live && !was_live {
            self.live_bitmap[w] |= mask;
            self.live_count += 1;
            true
        } else if !live && was_live {
            self.live_bitmap[w] &= !mask;
            self.live_count -= 1;
            true
        } else {
            false
        }
    }

    /// Soft-delete (`tombstone`) a rowid in $O(1)$ without moving contiguous slabs.
    pub fn tombstone_rowid(&mut self, rowid: i64) -> bool {
        if let Some(&slot_u32) = self.rowid_to_slot.get(&rowid) {
            self.set_live_bit(slot_u32 as usize, false)
        } else {
            false
        }
    }

    /// Re-activate a soft-deleted rowid in $O(1)$ (`restore_memory`).
    pub fn restore_rowid(&mut self, rowid: i64) -> bool {
        if let Some(&slot_u32) = self.rowid_to_slot.get(&rowid) {
            self.set_live_bit(slot_u32 as usize, true)
        } else {
            false
        }
    }

    /// Permanently tombstone & unmap a hard-purged rowid (`purge_memory`).
    pub fn remove_rowid(&mut self, rowid: i64) -> bool {
        if let Some(slot_u32) = self.rowid_to_slot.remove(&rowid) {
            let _ = self.set_live_bit(slot_u32 as usize, false);
            self.ids[slot_u32 as usize].clear();
            true
        } else {
            false
        }
    }

    /// Look up `MemoryId` and `rowid` for a slot returned by [`Self::search_into_with_scratch`].
    #[inline]
    pub fn slot_identity(&self, slot: u32) -> (&str, i64) {
        let s = slot as usize;
        (self.ids[s].as_str(), self.rowids[s])
    }

    /// Ergonomic top-$k$ cosine search using the internal 4-slot zero-alloc scratch pool.
    pub fn search(&self, query: &[f32], top_k: usize) -> Vec<RabitqHit> {
        self.search_with_stats(query, top_k, DEFAULT_PRUNE_Z_ALPHA)
            .0
    }

    /// Scoped top-$k$ cosine search applying an optional caller bitmask (`1` = visible & live slot)
    /// directly inside Stage-1a popcount scanning so out-of-scope private memories never consume
    /// rerank pool capacity or starve `top_k` (`CHARTER.md` `D5` / `H-04`).
    pub fn search_with_bitmap(
        &self,
        query: &[f32],
        top_k: usize,
        active_bitmap: Option<&[u64]>,
    ) -> Vec<RabitqHit> {
        if self.dim == 0 || self.live_count == 0 || top_k == 0 || query.len() != self.dim {
            return Vec::new();
        }
        let mut slot_hits = Vec::with_capacity(top_k.min(self.live_count));
        self.with_pooled_scratch(|sc| {
            let _ = self.search_into_with_scratch_and_bitmap(
                query,
                top_k,
                DEFAULT_PRUNE_Z_ALPHA,
                active_bitmap,
                sc,
                &mut slot_hits,
            );
        });
        slot_hits
            .into_iter()
            .map(|(slot, sim)| {
                let (mid, rowid) = self.slot_identity(slot);
                RabitqHit {
                    memory_id: mid.to_string(),
                    rowid,
                    similarity: sim,
                }
            })
            .collect()
    }

    /// Top-$k$ cosine search returning both ranked [`RabitqHit`]s and pruning [`RabitqSearchStats`].
    pub fn search_with_stats(
        &self,
        query: &[f32],
        top_k: usize,
        z_alpha: f32,
    ) -> (Vec<RabitqHit>, RabitqSearchStats) {
        if self.dim == 0 || self.live_count == 0 || top_k == 0 || query.len() != self.dim {
            return (Vec::new(), RabitqSearchStats::default());
        }
        let mut slot_hits = Vec::with_capacity(top_k.min(self.live_count));
        let stats = self.with_pooled_scratch(|sc| {
            self.search_into_with_scratch(query, top_k, z_alpha, sc, &mut slot_hits)
        });
        let hits = slot_hits
            .into_iter()
            .map(|(slot, sim)| {
                let (mid, rowid) = self.slot_identity(slot);
                RabitqHit {
                    memory_id: mid.to_string(),
                    rowid,
                    similarity: sim,
                }
            })
            .collect();
        (hits, stats)
    }

    fn with_pooled_scratch<R>(&self, f: impl FnOnce(&mut RabitqSearchScratch) -> R) -> R {
        for slot in &self.scratch_pool {
            if let Ok(mut guard) = slot.try_lock() {
                let mut sc = guard.take().unwrap_or_default();
                let out = f(&mut sc);
                *guard = Some(sc);
                return out;
            }
        }
        let mut overflow = RabitqSearchScratch::new();
        f(&mut overflow)
    }

    /// Zero-heap-allocation hot search writing `(slot_u32, cosine_similarity)` into caller-owned `out_hits`.
    pub fn search_into_with_scratch(
        &self,
        query: &[f32],
        top_k: usize,
        z_alpha: f32,
        scratch: &mut RabitqSearchScratch,
        out_hits: &mut Vec<(u32, f32)>,
    ) -> RabitqSearchStats {
        self.search_into_with_scratch_and_bitmap(query, top_k, z_alpha, None, scratch, out_hits)
    }

    /// Zero-heap-allocation hot search with optional caller slot bitmask (`None` = `self.live_bitmap`).
    pub fn search_into_with_scratch_and_bitmap(
        &self,
        query: &[f32],
        top_k: usize,
        z_alpha: f32,
        active_bitmap: Option<&[u64]>,
        scratch: &mut RabitqSearchScratch,
        out_hits: &mut Vec<(u32, f32)>,
    ) -> RabitqSearchStats {
        out_hits.clear();
        if self.dim == 0 || self.live_count == 0 || top_k == 0 || query.len() != self.dim {
            return RabitqSearchStats::default();
        }
        let bitmap = active_bitmap.unwrap_or(&self.live_bitmap);

        let n_slots = self.codes.len();
        let rerank_m = (top_k.saturating_mul(4))
            .max(MIN_RERANK_POOL)
            .min(self.live_count);
        scratch.reserve_for(self.dim, n_slots, rerank_m);

        let q_unit = &mut scratch.q_unit[..self.dim];
        if !normalize_l2(query, q_unit) {
            return RabitqSearchStats::default();
        }

        // Pre-quantize raw unrotated query once for Stage 1b `Separated Q8_0` SIMD reranking!
        quantize_activations_q8(q_unit, 1, self.dim, &mut scratch.q_in);

        // Orthogonal cone decomposition `q_hat = alpha_q * c_hat + r_q * q_perp_hat`
        let alpha_q: f32 = if self.has_centroid_axis {
            q_unit
                .iter()
                .zip(self.centroid_axis.iter())
                .map(|(&q, &c)| q * c)
                .sum()
        } else {
            0.0
        };
        let q_rot = &mut scratch.q_rot[..self.dim];
        let mut r_q_sq = 0.0f32;
        if self.has_centroid_axis {
            for d in 0..self.dim {
                let qp = q_unit[d] - alpha_q * self.centroid_axis[d];
                q_rot[d] = qp;
                r_q_sq += qp * qp;
            }
        } else {
            q_rot.copy_from_slice(q_unit);
            r_q_sq = 1.0;
        }
        let r_q = r_q_sq.sqrt();
        if r_q > 1e-7 {
            let inv_rq = 1.0 / r_q;
            for v in q_rot.iter_mut() {
                *v *= inv_rq;
            }
            self.rotator.rotate_in_place(q_rot);
        } else {
            q_rot.fill(0.0);
        }

        // Pack 4-bit unsigned query bit-planes (`0..=15`) & measure exact 4-bit query residual `delta_q`
        let mut q_min = f32::INFINITY;
        let mut q_max = f32::NEG_INFINITY;
        for &v in q_rot.iter() {
            if v < q_min {
                q_min = v;
            }
            if v > q_max {
                q_max = v;
            }
        }
        let q_step = if q_max > q_min {
            (q_max - q_min) / 15.0
        } else {
            0.0
        };
        let inv_step = if q_step > 0.0 { 1.0 / q_step } else { 0.0 };

        let words = self.dim / 64;
        let planes = &mut scratch.q_planes[..words];
        planes.fill([0u64; 4]);
        let mut sum_u: u32 = 0;
        let mut q_err_sq = 0.0f32;
        for (d, &v) in q_rot.iter().enumerate() {
            let u = if inv_step > 0.0 {
                ((v - q_min) * inv_step).round().clamp(0.0, 15.0) as u32
            } else {
                0
            };
            sum_u += u;
            let recon = q_min + (u as f32) * q_step;
            let diff = v - recon;
            q_err_sq += diff * diff;

            let w = d >> 6;
            let b = d & 63;
            let bit = 1u64 << b;
            if (u & 1) != 0 {
                planes[w][0] |= bit;
            }
            if (u & 2) != 0 {
                planes[w][1] |= bit;
            }
            if (u & 4) != 0 {
                planes[w][2] |= bit;
            }
            if (u & 8) != 0 {
                planes[w][3] |= bit;
            }
        }
        // Quadrature combination of independent 1-bit data error & 4-bit rotated query residual
        // (`Var(<e_q, o_tilde>) = delta_q^2 / (D - 1)`, while `err_radius^2 >= 0.55 * r_i^2 / (D - 1)`):
        let eff_err_mult = r_q * z_alpha * (1.0 + 1.85 * q_err_sq).sqrt();
        let rq_two_q_min = r_q * 2.0 * q_min;
        let rq_two_q_step = r_q * 2.0 * q_step;
        let rq_sum_q4b = r_q * ((self.dim as f32) * q_min + q_step * (sum_u as f32));

        // ── Stage 1a: Sequential 1-cache-line RaBitQ popcount scan (`VPOPCNTDQ` / `NEON CNT`) ──
        scratch.candidates.clear();
        let ext_words = self.ext_words_per_slot();

        if ext_words == 0 {
            // Fast 384d path (`words == 6`, zero bounds checks on `ext_bits`).
            // CRITICAL (`x86_64` baseline target): wrap in `#[target_feature(enable = "avx2,popcnt")]`
            // so LLVM emits single-cycle hardware `POPCNT` / `VPOPCNTDQ` instead of 12-op SWAR emulation!
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("popcnt")
                && std::arch::is_x86_feature_detected!("avx2")
            {
                // SAFETY: `popcnt` and `avx2` verified at runtime.
                unsafe {
                    scan_rabitq_384_popcnt_x86(
                        &self.codes,
                        bitmap,
                        planes,
                        alpha_q,
                        rq_two_q_min,
                        rq_two_q_step,
                        rq_sum_q4b,
                        eff_err_mult,
                        &mut scratch.candidates,
                    );
                }
            } else {
                scan_rabitq_384_portable(
                    &self.codes,
                    bitmap,
                    planes,
                    alpha_q,
                    rq_two_q_min,
                    rq_two_q_step,
                    rq_sum_q4b,
                    eff_err_mult,
                    &mut scratch.candidates,
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            scan_rabitq_384_portable(
                &self.codes,
                bitmap,
                planes,
                alpha_q,
                rq_two_q_min,
                rq_two_q_step,
                rq_sum_q4b,
                eff_err_mult,
                &mut scratch.candidates,
            );
        } else {
            // General `dim = 64 * W` path (e.g. `dim = 768`)
            for (slot, blk) in self.codes.iter().enumerate() {
                let w = slot >> 6;
                if w >= bitmap.len() || ((bitmap[w] >> (slot & 63)) & 1) == 0 {
                    continue;
                }
                let mut ones = 0u32;
                let mut c0 = 0u32;
                let mut c1 = 0u32;
                let mut c2 = 0u32;
                let mut c3 = 0u32;
                for w in 0..6 {
                    let bw = blk.bits[w];
                    ones += bw.count_ones();
                    c0 += (bw & planes[w][0]).count_ones();
                    c1 += (bw & planes[w][1]).count_ones();
                    c2 += (bw & planes[w][2]).count_ones();
                    c3 += (bw & planes[w][3]).count_ones();
                }
                let ext_slice = &self.ext_bits[slot * ext_words..(slot + 1) * ext_words];
                for ew in 0..ext_words {
                    let bw = ext_slice[ew];
                    let pw = planes[6 + ew];
                    ones += bw.count_ones();
                    c0 += (bw & pw[0]).count_ones();
                    c1 += (bw & pw[1]).count_ones();
                    c2 += (bw & pw[2]).count_ones();
                    c3 += (bw & pw[3]).count_ones();
                }
                let weighted_pop = c0 + (c1 << 1) + (c2 << 2) + (c3 << 3);
                let rq_sign_dot = rq_two_q_min * (ones as f32)
                    + rq_two_q_step * (weighted_pop as f32)
                    - rq_sum_q4b;
                let est_sim = alpha_q * blk.proj_c + blk.scaled_inv_f * rq_sign_dot;
                let upper = est_sim + eff_err_mult * blk.err_radius;
                scratch.candidates.push((est_sim, upper, slot as u32));
            }
        }

        let live_scanned = scratch.candidates.len();
        if live_scanned == 0 {
            return RabitqSearchStats::default();
        }
        let seed_m = rerank_m.min(live_scanned);

        // Partition top-`seed_m` highest `est_sim` seeds in O(N) via `select_nth_unstable_by`
        if live_scanned > seed_m {
            scratch
                .candidates
                .select_nth_unstable_by(seed_m - 1, |a, b| b.0.total_cmp(&a.0));
        }

        // ── Stage 1b: Exact `Separated Q8_0` SIMD Rerank (`VPDPBUSD` / `AVX2` / `NEON SDOT`) ──
        // Maintain only the true `keep_k = top_k.min(live_scanned)` exact winners so Cauchy–Schwarz
        // pruning compares `U_i` against `tau_k` (the `k`-th best exact score, NOT the `64`-th best!).
        let keep_k = top_k.min(live_scanned);
        let eval_words = n_slots.div_ceil(64);
        scratch.evaluated_bits[..eval_words].fill(0);
        scratch.top_exact.clear();

        let simd = active_simd_backend();
        let blocks = self.dim / Q8_BLOCK_SIZE;
        let mut q8_evaluated = 0usize;

        let mut min_pos = 0usize;
        let mut tau_k = f32::NEG_INFINITY;

        let push_exact = |top_exact: &mut Vec<(f32, u32)>,
                          sim: f32,
                          slot_u32: u32,
                          tau: &mut f32,
                          mpos: &mut usize| {
            if top_exact.len() < keep_k {
                top_exact.push((sim, slot_u32));
                if top_exact.len() == keep_k {
                    let mut nm = top_exact[0].0;
                    let mut np = 0usize;
                    for (p, &(s, _)) in top_exact.iter().enumerate().skip(1) {
                        if s < nm {
                            nm = s;
                            np = p;
                        }
                    }
                    *tau = nm;
                    *mpos = np;
                }
            } else if sim > *tau {
                top_exact[*mpos] = (sim, slot_u32);
                let mut nm = top_exact[0].0;
                let mut np = 0usize;
                for (p, &(s, _)) in top_exact.iter().enumerate().skip(1) {
                    if s < nm {
                        nm = s;
                        np = p;
                    }
                }
                *tau = nm;
                *mpos = np;
            }
        };

        // 1. Evaluate the `seed_m` (`max(4*k, 64)`) top-estimated seeds first so `tau_k` starts near-optimal!
        for idx in 0..seed_m {
            let slot_u32 = scratch.candidates[idx].2;
            let slot = slot_u32 as usize;
            scratch.evaluated_bits[slot >> 6] |= 1u64 << (slot & 63);
            let sim = dot_q8_single_row(
                simd,
                &scratch.q_in,
                self.q8_data.row(slot, self.dim),
                &self.q8_scales[slot * blocks..(slot + 1) * blocks],
                &self.q8_sums[slot * blocks..(slot + 1) * blocks],
            );
            q8_evaluated += 1;
            push_exact(
                &mut scratch.top_exact,
                sim,
                slot_u32,
                &mut tau_k,
                &mut min_pos,
            );
        }

        // 2. Verify any remaining candidate whose Cauchy–Schwarz upper bound `U_i >= tau_k`
        for idx in seed_m..live_scanned {
            let (_, upper, slot_u32) = scratch.candidates[idx];
            if upper < tau_k {
                continue;
            }
            let slot = slot_u32 as usize;
            let mask = 1u64 << (slot & 63);
            if (scratch.evaluated_bits[slot >> 6] & mask) != 0 {
                continue;
            }
            scratch.evaluated_bits[slot >> 6] |= mask;

            let sim = dot_q8_single_row(
                simd,
                &scratch.q_in,
                self.q8_data.row(slot, self.dim),
                &self.q8_scales[slot * blocks..(slot + 1) * blocks],
                &self.q8_sums[slot * blocks..(slot + 1) * blocks],
            );
            q8_evaluated += 1;
            push_exact(
                &mut scratch.top_exact,
                sim,
                slot_u32,
                &mut tau_k,
                &mut min_pos,
            );
        }

        scratch.top_exact.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| self.rowids[a.1 as usize].cmp(&self.rowids[b.1 as usize]))
        });
        for &(sim, slot_u32) in scratch.top_exact.iter().take(top_k) {
            out_hits.push((slot_u32, sim));
        }

        RabitqSearchStats {
            live_scanned,
            q8_evaluated,
            pruned_by_bound: live_scanned.saturating_sub(q8_evaluated),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn scan_rabitq_384_portable(
    codes: &[RabitqCodeBlock],
    live_bitmap: &[u64],
    planes: &[[u64; 4]],
    alpha_q: f32,
    rq_two_q_min: f32,
    rq_two_q_step: f32,
    rq_sum_q4b: f32,
    eff_err_mult: f32,
    out: &mut Vec<(f32, f32, u32)>,
) {
    let p0 = planes[0];
    let p1 = planes[1];
    let p2 = planes[2];
    let p3 = planes[3];
    let p4 = planes[4];
    let p5 = planes[5];

    for (slot, blk) in codes.iter().enumerate() {
        let w = slot >> 6;
        if w >= live_bitmap.len() || ((live_bitmap[w] >> (slot & 63)) & 1) == 0 {
            continue;
        }
        let b = blk.bits;
        let ones = b[0].count_ones()
            + b[1].count_ones()
            + b[2].count_ones()
            + b[3].count_ones()
            + b[4].count_ones()
            + b[5].count_ones();
        let c0 = (b[0] & p0[0]).count_ones()
            + (b[1] & p1[0]).count_ones()
            + (b[2] & p2[0]).count_ones()
            + (b[3] & p3[0]).count_ones()
            + (b[4] & p4[0]).count_ones()
            + (b[5] & p5[0]).count_ones();
        let c1 = (b[0] & p0[1]).count_ones()
            + (b[1] & p1[1]).count_ones()
            + (b[2] & p2[1]).count_ones()
            + (b[3] & p3[1]).count_ones()
            + (b[4] & p4[1]).count_ones()
            + (b[5] & p5[1]).count_ones();
        let c2 = (b[0] & p0[2]).count_ones()
            + (b[1] & p1[2]).count_ones()
            + (b[2] & p2[2]).count_ones()
            + (b[3] & p3[2]).count_ones()
            + (b[4] & p4[2]).count_ones()
            + (b[5] & p5[2]).count_ones();
        let c3 = (b[0] & p0[3]).count_ones()
            + (b[1] & p1[3]).count_ones()
            + (b[2] & p2[3]).count_ones()
            + (b[3] & p3[3]).count_ones()
            + (b[4] & p4[3]).count_ones()
            + (b[5] & p5[3]).count_ones();

        let weighted_pop = c0 + (c1 << 1) + (c2 << 2) + (c3 << 3);
        let rq_sign_dot =
            rq_two_q_min * (ones as f32) + rq_two_q_step * (weighted_pop as f32) - rq_sum_q4b;
        let est_sim = alpha_q * blk.proj_c + blk.scaled_inv_f * rq_sign_dot;
        let upper = est_sim + eff_err_mult * blk.err_radius;
        out.push((est_sim, upper, slot as u32));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_rabitq_384_popcnt_x86(
    codes: &[RabitqCodeBlock],
    live_bitmap: &[u64],
    planes: &[[u64; 4]],
    alpha_q: f32,
    rq_two_q_min: f32,
    rq_two_q_step: f32,
    rq_sum_q4b: f32,
    eff_err_mult: f32,
    out: &mut Vec<(f32, f32, u32)>,
) {
    scan_rabitq_384_portable(
        codes,
        live_bitmap,
        planes,
        alpha_q,
        rq_two_q_min,
        rq_two_q_step,
        rq_sum_q4b,
        eff_err_mult,
        out,
    );
}

#[inline]
fn dot_q8_single_row(
    simd: cerebro_infer::SimdBackend,
    q_in: &QuantizedInput,
    row_q8: &[i8],
    row_scales: &[f16],
    row_sums: &[i16],
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(
            simd,
            cerebro_infer::SimdBackend::Avx512Vnni | cerebro_infer::SimdBackend::Avx2Fma
        ) && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: `avx2` + `fma` runtime-verified above.
            return unsafe { dot_q8_single_row_avx2(q_in, row_q8, row_scales) };
        }
    }
    let mut out = [0.0f32; 1];
    let row_view = Q8MatrixView {
        out_dim: 1,
        in_dim: row_q8.len(),
        q8: row_q8,
        scales: row_scales,
        sums: row_sums,
    };
    matmul_q8_with_backend(simd, q_in, &row_view, None, &mut out);
    out[0]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_single_row_avx2(q_in: &QuantizedInput, row_q8: &[i8], row_scales: &[f16]) -> f32 {
    use core::arch::x86_64::*;
    let blocks = row_scales.len();
    let ones_i16 = _mm256_set1_epi16(1);
    let mut acc_f32 = _mm256_setzero_ps();
    let xp = q_in.x_i8.as_ptr();
    let wp = row_q8.as_ptr();

    for b in 0..blocks {
        let off = b * Q8_BLOCK_SIZE;
        let vx = _mm256_loadu_si256(xp.add(off) as *const __m256i);
        let vw = _mm256_loadu_si256(wp.add(off) as *const __m256i);
        // Saturation-safe signed*signed dot: `abs(vx)` (`<= 127`, never `-128`!) * `sign(vw, vx)`
        let ax = _mm256_abs_epi8(vx);
        let sw = _mm256_sign_epi8(vw, vx);
        let prod16 = _mm256_maddubs_epi16(ax, sw);
        let prod32 = _mm256_madd_epi16(prod16, ones_i16);
        let sc =
            _mm256_set1_ps(*q_in.scales.get_unchecked(b) * row_scales.get_unchecked(b).to_f32());
        acc_f32 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod32), sc, acc_f32);
    }

    let hi = _mm256_extractf128_ps::<1>(acc_f32);
    let sum128 = _mm_add_ps(_mm256_castps256_ps128(acc_f32), hi);
    let sum64 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
    let sum32 = _mm_add_ss(sum64, _mm_shuffle_ps::<0x55>(sum64, sum64));
    _mm_cvtss_f32(sum32)
}

#[inline]
fn normalize_l2(src: &[f32], dst: &mut [f32]) -> bool {
    let mut sq = 0.0f32;
    for &v in src {
        sq += v * v;
    }
    if !sq.is_finite() || sq <= 1e-20 {
        dst.fill(0.0);
        return false;
    }
    let inv = 1.0 / sq.sqrt();
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = s * inv;
    }
    true
}
