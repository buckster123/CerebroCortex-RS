//! L2-Resident `HotHazardSlab` (`192 KiB` `Separated Q8_0`, `MAX_HOT_MEMORIES = 512`)
//! (`RFC-KLM-01` §2.1 #4, `CHARTER.md` `D4`, `D23`).
//!
//! - Holds up to `512` primed procedural skills (`skill_champion`) and somatic/episodic BTSP
//!   hazards (`btsp_plateau` / `somatic_hazard`, `salience >= 0.80`) packed in contiguous `64B`-aligned
//!   `Separated Q8_0` (`512 × 384 B = 192 KiB` `.q8` + `12 KiB` scales + `12 KiB` sums).
//! - `HotHazardSlab::empty()` allocates **`0` bytes** (`D4` Nano-tier hermeticity).
//! - `HotHazardSlab::probe_reflex(&self, q_384)` evaluates all `<= 512` cosines in **`~3–12 µs`**
//!   via `cerebro-infer`'s L2-resident `VPDPBUSD` / `AVX2` / `NEON SDOT` kernel!

use serde::{Deserialize, Serialize};

pub const HOT_SLAB_DIM: usize = 384;
pub const MAX_HOT_MEMORIES: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotSlotKind {
    Hazard,
    Procedure,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HotReflexHit {
    pub top_hazard_cos: f32,
    pub top_hazard_id: Option<String>,
    pub top_procedure_cos: f32,
    pub top_procedure_id: Option<String>,
}

/// Input row used to construct an immutable [`HotHazardSlab`] snapshot.
pub struct HotMemorySeed<'a> {
    pub memory_id: &'a str,
    pub kind: HotSlotKind,
    pub embedding_384: &'a [f32],
}

#[cfg(feature = "q8-slab")]
mod imp {
    use std::sync::Mutex;

    use cerebro_infer::{
        active_simd_backend,
        kernels::{matmul_q8_with_backend, quantize_activations_q8},
        Q8MatrixView, QuantizedInput, Q8_BLOCK_SIZE,
    };
    use half::f16;

    use super::{HotMemorySeed, HotReflexHit, HotSlotKind, HOT_SLAB_DIM, MAX_HOT_MEMORIES};

    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    struct Aligned64([i8; 64]);

    #[derive(Clone)]
    struct AlignedQ8Buffer {
        chunks: Vec<Aligned64>,
        byte_len: usize,
    }

    impl AlignedQ8Buffer {
        const fn empty() -> Self {
            Self {
                chunks: Vec::new(),
                byte_len: 0,
            }
        }

        fn with_rows(rows: usize) -> Self {
            if rows == 0 {
                return Self::empty();
            }
            let byte_len = rows * HOT_SLAB_DIM;
            let n_chunks = byte_len.div_ceil(64);
            Self {
                chunks: vec![Aligned64([0i8; 64]); n_chunks],
                byte_len,
            }
        }

        #[inline]
        fn as_slice(&self) -> &[i8] {
            if self.byte_len == 0 {
                return &[];
            }
            // SAFETY: `chunks` has `>= byte_len` contiguous `i8` elements aligned to 64B.
            unsafe { std::slice::from_raw_parts(self.chunks.as_ptr() as *const i8, self.byte_len) }
        }

        #[inline]
        fn row_mut(&mut self, row: usize) -> &mut [i8] {
            let start = row * HOT_SLAB_DIM;
            // SAFETY: `row < count` ensured by builder.
            let all = unsafe {
                std::slice::from_raw_parts_mut(self.chunks.as_mut_ptr() as *mut i8, self.byte_len)
            };
            &mut all[start..start + HOT_SLAB_DIM]
        }

        #[inline]
        fn capacity_bytes(&self) -> usize {
            self.chunks.capacity() * 64
        }
    }

    pub struct HotHazardSlab {
        count: usize,
        hazard_count: usize,
        procedure_count: usize,
        q8: AlignedQ8Buffer,
        scales: Vec<f16>,
        sums: Vec<i16>,
        kinds: Vec<HotSlotKind>,
        ids: Vec<String>,
        scratch_pool: [Mutex<Option<QuantizedInput>>; 4],
    }

    impl Clone for HotHazardSlab {
        fn clone(&self) -> Self {
            Self {
                count: self.count,
                hazard_count: self.hazard_count,
                procedure_count: self.procedure_count,
                q8: self.q8.clone(),
                scales: self.scales.clone(),
                sums: self.sums.clone(),
                kinds: self.kinds.clone(),
                ids: self.ids.clone(),
                scratch_pool: [
                    Mutex::new(None),
                    Mutex::new(None),
                    Mutex::new(None),
                    Mutex::new(None),
                ],
            }
        }
    }

    impl std::fmt::Debug for HotHazardSlab {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("HotHazardSlab")
                .field("count", &self.count)
                .field("hazards", &self.hazard_count)
                .field("procedures", &self.procedure_count)
                .field("memory_bytes", &self.memory_bytes())
                .finish()
        }
    }

    impl Default for HotHazardSlab {
        fn default() -> Self {
            Self::empty()
        }
    }

    impl HotHazardSlab {
        /// Zero-byte `D4` Nano-tier slab (`Vec::new()`).
        pub fn empty() -> Self {
            Self {
                count: 0,
                hazard_count: 0,
                procedure_count: 0,
                q8: AlignedQ8Buffer::empty(),
                scales: Vec::new(),
                sums: Vec::new(),
                kinds: Vec::new(),
                ids: Vec::new(),
                scratch_pool: [
                    Mutex::new(None),
                    Mutex::new(None),
                    Mutex::new(None),
                    Mutex::new(None),
                ],
            }
        }

        /// Pack up to `MAX_HOT_MEMORIES` (`512`) L2-normalized `384d` vectors into contiguous `Separated Q8_0`.
        pub fn build(seeds: &[HotMemorySeed<'_>]) -> Self {
            let valid: Vec<&HotMemorySeed<'_>> = seeds
                .iter()
                .filter(|s| s.embedding_384.len() == HOT_SLAB_DIM)
                .take(MAX_HOT_MEMORIES)
                .collect();
            if valid.is_empty() {
                return Self::empty();
            }

            let count = valid.len();
            let blocks = HOT_SLAB_DIM / Q8_BLOCK_SIZE;
            let mut q8 = AlignedQ8Buffer::with_rows(count);
            let mut scales = vec![f16::ZERO; count * blocks];
            let mut sums = vec![0i16; count * blocks];
            let mut kinds = Vec::with_capacity(count);
            let mut ids = Vec::with_capacity(count);
            let mut hazard_count = 0usize;
            let mut procedure_count = 0usize;
            let mut unit = [0.0f32; HOT_SLAB_DIM];

            for (row, seed) in valid.into_iter().enumerate() {
                if normalize_384(seed.embedding_384, &mut unit) {
                    quantize_row_q8(
                        &unit,
                        q8.row_mut(row),
                        &mut scales[row * blocks..(row + 1) * blocks],
                        &mut sums[row * blocks..(row + 1) * blocks],
                    );
                }
                match seed.kind {
                    HotSlotKind::Hazard => hazard_count += 1,
                    HotSlotKind::Procedure => procedure_count += 1,
                }
                kinds.push(seed.kind);
                ids.push(seed.memory_id.to_string());
            }

            Self {
                count,
                hazard_count,
                procedure_count,
                q8,
                scales,
                sums,
                kinds,
                ids,
                scratch_pool: [
                    Mutex::new(None),
                    Mutex::new(None),
                    Mutex::new(None),
                    Mutex::new(None),
                ],
            }
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.count
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.count == 0
        }

        #[inline]
        pub fn hazard_count(&self) -> usize {
            self.hazard_count
        }

        #[inline]
        pub fn procedure_count(&self) -> usize {
            self.procedure_count
        }

        /// Total heap footprint in bytes (`0` bytes when empty!).
        pub fn memory_bytes(&self) -> usize {
            if self.count == 0 {
                return 0;
            }
            self.q8.capacity_bytes()
                + self.scales.capacity() * 2
                + self.sums.capacity() * 2
                + self.kinds.capacity() * std::mem::size_of::<HotSlotKind>()
                + self
                    .ids
                    .iter()
                    .map(|s| s.capacity() + std::mem::size_of::<String>())
                    .sum::<usize>()
        }

        /// Band 0 (`200–500 Hz`) L2-resident `Separated Q8_0` SIMD reflex probe (`~3–12 µs`).
        pub fn probe_reflex(&self, q_384: &[f32]) -> HotReflexHit {
            if self.count == 0 || q_384.len() != HOT_SLAB_DIM {
                return HotReflexHit::default();
            }
            let mut q_unit = [0.0f32; HOT_SLAB_DIM];
            if !normalize_384(q_384, &mut q_unit) {
                return HotReflexHit::default();
            }

            let mut scores = [0.0f32; MAX_HOT_MEMORIES];
            let view = Q8MatrixView {
                out_dim: self.count,
                in_dim: HOT_SLAB_DIM,
                q8: self.q8.as_slice(),
                scales: &self.scales,
                sums: &self.sums,
            };

            let mut ran_pooled = false;
            for slot in &self.scratch_pool {
                if let Ok(mut guard) = slot.try_lock() {
                    let mut q_in = guard
                        .take()
                        .unwrap_or_else(|| QuantizedInput::with_capacity(HOT_SLAB_DIM));
                    quantize_activations_q8(&q_unit, 1, HOT_SLAB_DIM, &mut q_in);
                    matmul_q8_with_backend(
                        active_simd_backend(),
                        &q_in,
                        &view,
                        None,
                        &mut scores[..self.count],
                    );
                    *guard = Some(q_in);
                    ran_pooled = true;
                    break;
                }
            }
            if !ran_pooled {
                let mut q_in = QuantizedInput::with_capacity(HOT_SLAB_DIM);
                quantize_activations_q8(&q_unit, 1, HOT_SLAB_DIM, &mut q_in);
                matmul_q8_with_backend(
                    active_simd_backend(),
                    &q_in,
                    &view,
                    None,
                    &mut scores[..self.count],
                );
            }

            let mut best_haz = f32::NEG_INFINITY;
            let mut best_haz_idx: Option<usize> = None;
            let mut best_proc = f32::NEG_INFINITY;
            let mut best_proc_idx: Option<usize> = None;

            for i in 0..self.count {
                let sc = scores[i];
                match self.kinds[i] {
                    HotSlotKind::Hazard => {
                        if sc > best_haz {
                            best_haz = sc;
                            best_haz_idx = Some(i);
                        }
                    }
                    HotSlotKind::Procedure => {
                        if sc > best_proc {
                            best_proc = sc;
                            best_proc_idx = Some(i);
                        }
                    }
                }
            }

            HotReflexHit {
                top_hazard_cos: best_haz_idx
                    .map(|_| best_haz.clamp(-1.0, 1.0))
                    .unwrap_or(0.0),
                top_hazard_id: best_haz_idx.map(|idx| self.ids[idx].clone()),
                top_procedure_cos: best_proc_idx
                    .map(|_| best_proc.clamp(-1.0, 1.0))
                    .unwrap_or(0.0),
                top_procedure_id: best_proc_idx.map(|idx| self.ids[idx].clone()),
            }
        }
    }

    #[inline]
    fn normalize_384(src: &[f32], dst: &mut [f32; HOT_SLAB_DIM]) -> bool {
        let mut sq = 0.0f32;
        for &v in src {
            sq += v * v;
        }
        if !sq.is_finite() || sq <= 1e-20 {
            return false;
        }
        let inv = 1.0 / sq.sqrt();
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s * inv;
        }
        true
    }

    #[inline]
    fn quantize_row_q8(
        unit: &[f32; HOT_SLAB_DIM],
        out_q8: &mut [i8],
        out_scales: &mut [f16],
        out_sums: &mut [i16],
    ) {
        for (b, blk) in unit.as_chunks::<Q8_BLOCK_SIZE>().0.iter().enumerate() {
            let mut max_abs = 0.0f32;
            for &v in blk {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let scale_f = if max_abs > 1e-12 {
                max_abs / 127.0
            } else {
                0.0
            };
            let scale_h = f16::from_f32(scale_f);
            let eff = scale_h.to_f32();
            let inv = if eff > 0.0 { 1.0 / eff } else { 0.0 };
            out_scales[b] = scale_h;

            let base = b * Q8_BLOCK_SIZE;
            let mut sum_i16: i16 = 0;
            for j in 0..Q8_BLOCK_SIZE {
                let q = if inv > 0.0 {
                    (blk[j] * inv).round_ties_even().clamp(-127.0, 127.0) as i8
                } else {
                    0
                };
                out_q8[base + j] = q;
                sum_i16 += q as i16;
            }
            out_sums[b] = sum_i16;
        }
    }
}

#[cfg(not(feature = "q8-slab"))]
mod imp {
    use super::{HotMemorySeed, HotReflexHit};

    #[derive(Clone, Debug, Default)]
    pub struct HotHazardSlab;

    impl HotHazardSlab {
        pub const fn empty() -> Self {
            Self
        }

        pub fn build(_seeds: &[HotMemorySeed<'_>]) -> Self {
            Self
        }

        pub const fn len(&self) -> usize {
            0
        }

        pub const fn is_empty(&self) -> bool {
            true
        }

        pub const fn hazard_count(&self) -> usize {
            0
        }

        pub const fn procedure_count(&self) -> usize {
            0
        }

        pub const fn memory_bytes(&self) -> usize {
            0
        }

        pub fn probe_reflex(&self, _q_384: &[f32]) -> HotReflexHit {
            HotReflexHit::default()
        }
    }
}

pub use imp::HotHazardSlab;
