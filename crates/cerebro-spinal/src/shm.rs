//! `/dev/shm` Shared-Memory Seqlock IPC (`< 50 µs` Python/C++/Rust Bridge!)
//! (`RFC-KLM-01` §2.2, `CHARTER.md` `D23`).
//!
//! Fixed `64 KiB` (`65,536` B) `#[repr(C, align(64))]` memory-mapped file:
//! - Bytes `0..64`:      [`SpinalShmHeader`] (`magic = b"CRBSPN01"`, `version = 1`, atomic seqlocks)
//! - Bytes `64..3840`:   [`BodyToCortexSlot`] (`3,776` B = `59 × 64` B, written at `200 Hz` by MuJoCo / Robot)
//! - Bytes `3840..6464`: [`CortexToBodySlot`] (`2,624` B = `41 × 64` B, written at `50–200 Hz` by Cerebro Spinal)

use std::{
    fs::OpenOptions,
    io,
    path::{Path, PathBuf},
    sync::atomic::{fence, AtomicU32, AtomicU64, Ordering},
};

use bytemuck::{Pod, Zeroable};
use memmap2::MmapMut;

use crate::triple_buffer::{load_pod_from_atomic_words, store_pod_into_atomic_words};

pub const SPINAL_SHM_MAGIC: [u8; 8] = *b"CRBSPN01";
pub const SPINAL_SHM_VERSION: u32 = 1;
pub const SPINAL_SHM_TOTAL_BYTES: usize = 65_536;

pub const SPINAL_FLAG_ESTOP_OR_VETO: u32 = 1 << 0;
pub const SPINAL_FLAG_BTSP_FIRED: u32 = 1 << 1;
pub const SPINAL_FLAG_GOAL_VALID: u32 = 1 << 2;

pub const HEADER_OFFSET: usize = 0;
pub const BODY_SLOT_OFFSET: usize = 64;
pub const CORTEX_SLOT_OFFSET: usize = BODY_SLOT_OFFSET + std::mem::size_of::<BodyToCortexSlot>();

#[repr(C, align(64))]
pub struct SpinalShmHeader {
    pub magic: [u8; 8],        // 0..8:   b"CRBSPN01"
    pub version: u32,          // 8..12:  1
    pub dof_count: u32,        // 12..16: e.g. 8 for bdx-blue-01 (up to 32)
    pub sensor_count: u32,     // 16..20: e.g. 16..64
    pub cam_patch_tokens: u32, // 20..24: optional patch token count
    pub body_seq: AtomicU64,   // 24..32: Seqlock counter (odd = writing, even > 0 = valid!)
    pub cortex_seq: AtomicU64, // 32..40: Seqlock counter for outbound ActionChunk + Goal
    pub flags: AtomicU32,      // 40..44: bit 0 = estop/veto, bit 1 = btsp_fired, bit 2 = goal_valid
    pub _pad: [u8; 20],        // 44..64: pad to exact 64-byte cache line
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct BodyToCortexSlot {
    pub sim_time_s: f64,             // 0..8
    pub qpos: [f32; 32],             // 8..136
    pub qvel: [f32; 32],             // 136..264
    pub actuator_force: [f32; 32],   // 264..392
    pub somatic_64: [f32; 64],       // 392..648
    pub presence_mask: u64,          // 648..656
    pub visor_rgb_32x32: [u8; 3072], // 656..3728 (32x32 RGB ego-visor frame)
    pub _pad: [u8; 48],              // 3728..3776 (exact multiple of 64 B)
}

impl Default for BodyToCortexSlot {
    fn default() -> Self {
        Self::zeroed()
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CortexToBodySlot {
    pub cmd_time_s: f64,                 // 0..8
    pub action_horizon: [[f32; 16]; 16], // 8..1032 (H=16 steps x up to 16 DoF targets)
    pub stiffness_scale: f32,            // 1032..1036
    pub z_glial: f32,                    // 1036..1040
    pub predicted_z_glial: f32,          // 1040..1044
    pub top_hazard_cos: f32,             // 1044..1048
    pub selected_branch_k: u32,          // 1048..1052
    pub veto_count: u32,                 // 1052..1056
    pub goal_vec_384: [f32; 384],        // 1056..2592
    pub _pad: [u8; 32],                  // 2592..2624 (exact multiple of 64 B)
}

impl Default for CortexToBodySlot {
    fn default() -> Self {
        let mut s = Self::zeroed();
        s.stiffness_scale = 1.0;
        s
    }
}

const _: () = {
    assert!(std::mem::size_of::<SpinalShmHeader>() == 64);
    assert!(std::mem::align_of::<SpinalShmHeader>() == 64);
    assert!(std::mem::size_of::<BodyToCortexSlot>() == 3776);
    assert!(std::mem::size_of::<CortexToBodySlot>() == 2624);
    assert!(CORTEX_SLOT_OFFSET + std::mem::size_of::<CortexToBodySlot>() <= SPINAL_SHM_TOTAL_BYTES);
};

/// Memory-mapped `/dev/shm` shared-memory nervous link (`< 1 µs` wait-free seqlock IPC).
pub struct SpinalShm {
    path: PathBuf,
    mmap: MmapMut,
}

// SAFETY: Access to `mmap` goes strictly through `AtomicU64`/`AtomicU32` header fields and
// `AtomicU64` word-level seqlock loads/stores (`0` unsynchronized non-atomic slice references).
unsafe impl Send for SpinalShm {}
unsafe impl Sync for SpinalShm {}

impl std::fmt::Debug for SpinalShm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpinalShm")
            .field("path", &self.path)
            .field("body_seq", &self.body_seq())
            .field("cortex_seq", &self.cortex_seq())
            .field("flags", &self.flags())
            .finish()
    }
}

impl SpinalShm {
    /// Create or attach to a `64 KiB` shared-memory file (e.g. `/dev/shm/cerebro_spinal_bdx.shm`).
    pub fn create_or_open(
        path: impl AsRef<Path>,
        dof_count: u32,
        sensor_count: u32,
    ) -> io::Result<Self> {
        let path_ref = path.as_ref();
        if let Some(parent) = path_ref.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path_ref)?;

        let meta_len = file.metadata()?.len();
        if meta_len < SPINAL_SHM_TOTAL_BYTES as u64 {
            file.set_len(SPINAL_SHM_TOTAL_BYTES as u64)?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(path_ref, std::fs::Permissions::from_mode(0o600));
        }

        // SAFETY: Fixed 64 KiB regular/tmpfs file backed by OS page cache.
        let mut mmap = unsafe { MmapMut::map_mut(&file)? };
        assert!(
            (mmap.as_ptr() as usize).is_multiple_of(64),
            "OS page-aligned mmap must satisfy 64-byte alignment"
        );

        let needs_init = mmap[..8] != SPINAL_SHM_MAGIC;
        if needs_init {
            mmap[..8].copy_from_slice(&SPINAL_SHM_MAGIC);
            mmap[8..12].copy_from_slice(&SPINAL_SHM_VERSION.to_ne_bytes());
            mmap[12..16].copy_from_slice(&dof_count.to_ne_bytes());
            mmap[16..20].copy_from_slice(&sensor_count.to_ne_bytes());
            mmap[20..24].copy_from_slice(&16u32.to_ne_bytes());
        } else {
            let ver = u32::from_ne_bytes([mmap[8], mmap[9], mmap[10], mmap[11]]);
            if ver != SPINAL_SHM_VERSION {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("SpinalShm version mismatch: expected {SPINAL_SHM_VERSION}, got {ver}"),
                ));
            }
        }

        let shm = Self {
            path: path_ref.to_path_buf(),
            mmap,
        };
        if needs_init {
            shm.header().body_seq.store(0, Ordering::Release);
            shm.header().cortex_seq.store(0, Ordering::Release);
            shm.header().flags.store(0, Ordering::Release);
        }
        Ok(shm)
    }

    #[inline]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[inline]
    pub fn header(&self) -> &SpinalShmHeader {
        // SAFETY: `mmap` is >= 64 KiB and page-aligned (>= 4096 B >= 64 B), and header mutations
        // after initialization happen exclusively via `AtomicU64` / `AtomicU32`.
        unsafe { &*(self.mmap.as_ptr().add(HEADER_OFFSET) as *const SpinalShmHeader) }
    }

    #[inline]
    fn body_atomic_words(&self) -> &[AtomicU64] {
        const WORDS: usize = std::mem::size_of::<BodyToCortexSlot>() / 8;
        // SAFETY: `BODY_SLOT_OFFSET` (64) is 64-byte aligned and `WORDS * 8 == 3776` fits in `mmap`.
        unsafe {
            std::slice::from_raw_parts(
                self.mmap.as_ptr().add(BODY_SLOT_OFFSET) as *const AtomicU64,
                WORDS,
            )
        }
    }

    #[inline]
    fn cortex_atomic_words(&self) -> &[AtomicU64] {
        const WORDS: usize = std::mem::size_of::<CortexToBodySlot>() / 8;
        // SAFETY: `CORTEX_SLOT_OFFSET` (3840) is 64-byte aligned and `WORDS * 8 == 2624` fits in `mmap`.
        unsafe {
            std::slice::from_raw_parts(
                self.mmap.as_ptr().add(CORTEX_SLOT_OFFSET) as *const AtomicU64,
                WORDS,
            )
        }
    }

    #[inline]
    pub fn body_seq(&self) -> u64 {
        self.header().body_seq.load(Ordering::Acquire)
    }

    #[inline]
    pub fn cortex_seq(&self) -> u64 {
        self.header().cortex_seq.load(Ordering::Acquire)
    }

    #[inline]
    pub fn flags(&self) -> u32 {
        self.header().flags.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_flags(&self, flags: u32) {
        self.header().flags.store(flags, Ordering::Release);
    }

    #[inline]
    pub fn fetch_or_flags(&self, bits: u32) -> u32 {
        self.header().flags.fetch_or(bits, Ordering::AcqRel)
    }

    /// Publish a `200 Hz` [`BodyToCortexSlot`] using the odd/even seqlock protocol (`< 1 µs`).
    pub fn write_body(&self, slot: &BodyToCortexSlot) -> u64 {
        let hdr = self.header();
        let cur = hdr.body_seq.load(Ordering::Relaxed);
        let odd = (cur & !1).wrapping_add(1);
        hdr.body_seq.store(odd, Ordering::Release);
        fence(Ordering::AcqRel);
        store_pod_into_atomic_words(slot, self.body_atomic_words());
        fence(Ordering::Release);
        let even = odd.wrapping_add(1);
        hdr.body_seq.store(even, Ordering::Release);
        even
    }

    /// Non-blocking single-attempt seqlock read of [`BodyToCortexSlot`].
    /// Returns `Some((even_seq, slot))` iff a valid quiescent frame was read without tearing.
    pub fn try_read_body(&self) -> Option<(u64, BodyToCortexSlot)> {
        let hdr = self.header();
        let s1 = hdr.body_seq.load(Ordering::Acquire);
        if s1 == 0 || (s1 & 1) != 0 {
            return None;
        }
        let slot: BodyToCortexSlot = load_pod_from_atomic_words(self.body_atomic_words());
        fence(Ordering::Acquire);
        let s2 = hdr.body_seq.load(Ordering::Relaxed);
        if s1 == s2 {
            Some((s1, slot))
        } else {
            None
        }
    }

    ///Bounded spin-retry seqlock read of [`BodyToCortexSlot`] (`max_spins = 32` default).
    pub fn read_body_spin(&self, max_spins: usize) -> Option<(u64, BodyToCortexSlot)> {
        for _ in 0..max_spins.max(1) {
            if let Some(hit) = self.try_read_body() {
                return Some(hit);
            }
            if self.body_seq() == 0 {
                return None;
            }
            std::hint::spin_loop();
        }
        None
    }

    /// Publish a `50–200 Hz` [`CortexToBodySlot`] using the odd/even seqlock protocol (`< 1 µs`).
    pub fn write_cortex(&self, slot: &CortexToBodySlot) -> u64 {
        let hdr = self.header();
        let cur = hdr.cortex_seq.load(Ordering::Relaxed);
        let odd = (cur & !1).wrapping_add(1);
        hdr.cortex_seq.store(odd, Ordering::Release);
        fence(Ordering::AcqRel);
        store_pod_into_atomic_words(slot, self.cortex_atomic_words());
        fence(Ordering::Release);
        let even = odd.wrapping_add(1);
        hdr.cortex_seq.store(even, Ordering::Release);
        even
    }

    /// Non-blocking single-attempt seqlock read of [`CortexToBodySlot`].
    pub fn try_read_cortex(&self) -> Option<(u64, CortexToBodySlot)> {
        let hdr = self.header();
        let s1 = hdr.cortex_seq.load(Ordering::Acquire);
        if s1 == 0 || (s1 & 1) != 0 {
            return None;
        }
        let slot: CortexToBodySlot = load_pod_from_atomic_words(self.cortex_atomic_words());
        fence(Ordering::Acquire);
        let s2 = hdr.cortex_seq.load(Ordering::Relaxed);
        if s1 == s2 {
            Some((s1, slot))
        } else {
            None
        }
    }

    /// Bounded spin-retry seqlock read of [`CortexToBodySlot`].
    pub fn read_cortex_spin(&self, max_spins: usize) -> Option<(u64, CortexToBodySlot)> {
        for _ in 0..max_spins.max(1) {
            if let Some(hit) = self.try_read_cortex() {
                return Some(hit);
            }
            if self.cortex_seq() == 0 {
                return None;
            }
            std::hint::spin_loop();
        }
        None
    }
}
