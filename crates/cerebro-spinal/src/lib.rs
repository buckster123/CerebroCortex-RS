//! `crates/cerebro-spinal` — Zero-Crate Lock-Free Multi-Rate Nervous Bus (`CHARTER.md` `D23`, `RFC-KLM-01` §2).
//!
//! Decouples `CerebroCortex-RS`'s 5 biological frequency bands (`200–500 Hz` Spinal/Soma,
//! `50–200 Hz` Cerebellar MPC, `10–25 Hz` Thalamus/Striatum, `0.5–3 Hz` Cortical LLM, and
//! `0.2–2 Hz` Hippocampal SQLite WAL) with **zero new external Cargo crates**:
//! 1. [`CachePadded<T>`] (`#[repr(align(64))]`) eliminating false sharing across Zen 5 CCX / Pi 5 cache lines.
//! 2. [`TripleBuffer`] (`AtomicU8` wait-free 3-slot `~4 ns` SPSC snapshot swap) & [`AtomicPodCell<T>`]
//!    (multi-reader wait-free `AtomicU64` word snapshot cell).
//! 3. [`SpscRing<T, N>`] & [`SpinalWalEvent`] (power-of-two wait-free ring carrying Two-Key BTSP
//!    somatic spikes and coalesced rehearsal deltas off the real-time path).
//! 4. [`HotHazardSlab`] (`192 KiB` L2-resident `Separated Q8_0` reflex slab probing up to `512`
//!    `btsp_plateau` hazards & `skill_champion` procedures in `< 15 µs`; `0 B` in Nano tier).
//! 5. [`SpinalShm`] (`64 KiB` `/dev/shm` `#[repr(C, align(64))]` seqlock shared-memory bridge for
//!    `< 50 µs` Python MuJoCo / C++ / Rust hardware IPC).

pub mod hazard_slab;
pub mod shm;
pub mod spsc;
pub mod triple_buffer;

use std::ops::{Deref, DerefMut};

use bytemuck::{Pod, Zeroable};

pub use hazard_slab::{
    HotHazardSlab, HotMemorySeed, HotReflexHit, HotSlotKind, HOT_SLAB_DIM, MAX_HOT_MEMORIES,
};
pub use shm::{
    BodyToCortexSlot, CortexToBodySlot, SpinalShm, SpinalShmHeader, BODY_SLOT_OFFSET,
    CORTEX_SLOT_OFFSET, HEADER_OFFSET, SPINAL_FLAG_BTSP_FIRED, SPINAL_FLAG_ESTOP_OR_VETO,
    SPINAL_FLAG_GOAL_VALID, SPINAL_SHM_MAGIC, SPINAL_SHM_TOTAL_BYTES, SPINAL_SHM_VERSION,
};
pub use spsc::{SpinalWalEvent, SpscConsumer, SpscProducer, SpscRing};
pub use triple_buffer::{AtomicPodCell, TripleBuffer, TripleBufferReader, TripleBufferWriter};

/// Cache-line-aligned wrapper (`64` bytes) preventing false sharing between producer/consumer cores.
#[repr(align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CachePadded<T>(pub T);

impl<T> Deref for CachePadded<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> DerefMut for CachePadded<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Band 0 (`200–500 Hz`) somatic state frame published into [`TripleBuffer`] / [`AtomicPodCell`].
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SomaFrame {
    pub seq: u64,
    pub ts_ns: u64,
    pub hub_vec_384: [f32; 384],
    pub raw_vitals_32: [f32; 32],
    pub z_glial: f32,
    pub glial_tension: f32,
    pub d_cos: f32,
    pub top_hazard_cos: f32,
    pub top_procedure_cos: f32,
    /// `0 = Nominal`, `1 = SilentDrift`, `2 = SensorSpike`, `3 = AcuteBtsp`.
    pub verdict_code: u32,
    pub _pad: [u8; 24],
}

impl Default for SomaFrame {
    fn default() -> Self {
        let mut f = Self::zeroed();
        f.d_cos = 1.0;
        f
    }
}

/// Band 3 (`0.5–3 Hz`) -> Band 1 (`50–200 Hz`) Platonic `384d` goal register frame.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GoalFrame {
    pub seq: u64,
    pub ts_ns: u64,
    pub goal_vec_384: [f32; 384],
    pub urgency: f32,
    pub valid: u32,
    pub _pad: [u8; 40],
}

impl Default for GoalFrame {
    fn default() -> Self {
        Self::zeroed()
    }
}

const _: () = {
    assert!(std::mem::align_of::<CachePadded<u8>>() == 64);
    assert!(std::mem::size_of::<SomaFrame>().is_multiple_of(64));
    assert!(std::mem::size_of::<GoalFrame>().is_multiple_of(64));
};
