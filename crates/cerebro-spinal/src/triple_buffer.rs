//! Wait-free 3-slot `AtomicU8` `TripleBuffer<T: Copy>` (`RFC-KLM-01` §2.1 #2, `CHARTER.md` `D23`).
//!
//! Splits into a single [`TripleBufferWriter<T>`] (`Band 0` @ `200–500 Hz`) and a single
//! [`TripleBufferReader<T>`] (`Band 1` / `Band 2`), plus a multi-reader wait-free
//! [`AtomicPodCell<T>`] for lock-free `&self` broadcasts across multiple async readers.

use std::{
    cell::UnsafeCell,
    sync::{
        atomic::{fence, AtomicU64, AtomicU8, Ordering},
        Arc,
    },
};

use bytemuck::Pod;

use crate::CachePadded;

const DIRTY_BIT: u8 = 0x04;
const IDX_MASK: u8 = 0x03;

struct TripleBufferInner<T: Copy> {
    buffers: [CachePadded<UnsafeCell<T>>; 3],
    /// Bits `0..2` = `shared_idx` (`0, 1, 2`), bit `2` (`0x04`) = `dirty_flag`.
    shared: CachePadded<AtomicU8>,
}

// SAFETY: `{write_idx, shared & 3, read_idx}` is an invariant permutation of `{0, 1, 2}`
// preserved by every atomic `swap(AcqRel)`, so writer and reader never access the same buffer.
unsafe impl<T: Copy + Send> Send for TripleBufferInner<T> {}
unsafe impl<T: Copy + Send> Sync for TripleBufferInner<T> {}

/// Factory for a wait-free 3-slot SPSC triple buffer (`1` atomic `XCHG` per publish, `~4 ns`).
pub struct TripleBuffer;

impl TripleBuffer {
    pub fn split<T: Copy>(initial: T) -> (TripleBufferWriter<T>, TripleBufferReader<T>) {
        let inner = Arc::new(TripleBufferInner {
            buffers: [
                CachePadded(UnsafeCell::new(initial)),
                CachePadded(UnsafeCell::new(initial)),
                CachePadded(UnsafeCell::new(initial)),
            ],
            // Slot 0 = writer, Slot 1 = shared, Slot 2 = reader.
            shared: CachePadded(AtomicU8::new(1)),
        });
        (
            TripleBufferWriter {
                inner: inner.clone(),
                write_idx: 0,
            },
            TripleBufferReader { inner, read_idx: 2 },
        )
    }
}

pub struct TripleBufferWriter<T: Copy> {
    inner: Arc<TripleBufferInner<T>>,
    write_idx: u8,
}

impl<T: Copy> TripleBufferWriter<T> {
    /// Mutable access to the writer's private staging slot before publishing.
    #[inline]
    pub fn write_slot_mut(&mut self) -> &mut T {
        let idx = (self.write_idx & IDX_MASK) as usize;
        // SAFETY: `write_idx` is exclusively owned by this single writer until `publish_staged()`.
        unsafe { &mut *self.inner.buffers[idx].0.get() }
    }

    /// Publish whatever was written into [`Self::write_slot_mut`] in 1 wait-free atomic swap.
    #[inline]
    pub fn publish_staged(&mut self) {
        let prev = self
            .inner
            .shared
            .0
            .swap((self.write_idx & IDX_MASK) | DIRTY_BIT, Ordering::AcqRel);
        self.write_idx = prev & IDX_MASK;
    }

    /// Write `value` and publish it in 1 wait-free atomic swap (`~4 ns`, never blocks).
    #[inline]
    pub fn publish(&mut self, value: T) {
        *self.write_slot_mut() = value;
        self.publish_staged();
    }
}

pub struct TripleBufferReader<T: Copy> {
    inner: Arc<TripleBufferInner<T>>,
    read_idx: u8,
}

impl<T: Copy> TripleBufferReader<T> {
    /// True if a newer frame is waiting in the shared slot.
    #[inline]
    pub fn has_update(&self) -> bool {
        (self.inner.shared.0.load(Ordering::Acquire) & DIRTY_BIT) != 0
    }

    /// Claim the latest published snapshot (if dirty) and return a reference to the reader slot.
    #[inline]
    pub fn read(&mut self) -> &T {
        if (self.inner.shared.0.load(Ordering::Acquire) & DIRTY_BIT) != 0 {
            let prev = self
                .inner
                .shared
                .0
                .swap(self.read_idx & IDX_MASK, Ordering::AcqRel);
            self.read_idx = prev & IDX_MASK;
        }
        let idx = (self.read_idx & IDX_MASK) as usize;
        // SAFETY: `read_idx` is exclusively owned by this single reader until the next swap.
        unsafe { &*self.inner.buffers[idx].0.get() }
    }

    /// Copy out the latest published value (`(updated, T)`).
    #[inline]
    pub fn read_copy(&mut self) -> (bool, T) {
        let updated = (self.inner.shared.0.load(Ordering::Acquire) & DIRTY_BIT) != 0;
        if updated {
            let prev = self
                .inner
                .shared
                .0
                .swap(self.read_idx & IDX_MASK, Ordering::AcqRel);
            self.read_idx = prev & IDX_MASK;
        }
        let idx = (self.read_idx & IDX_MASK) as usize;
        // SAFETY: `read_idx` is exclusively owned by this reader.
        let val = unsafe { *self.inner.buffers[idx].0.get() };
        (updated, val)
    }
}

/// Multi-reader wait-free 4-slot atomic word cell for `Pod` frames (`SomaFrame` / `GoalFrame`)
/// where multiple async cortical/MPC readers inspect the latest monotonic snapshot concurrently
/// via `&self` with zero `Mutex` and zero Rust data-race UB.
pub struct AtomicPodCell<T: Pod> {
    seqs: [CachePadded<AtomicU64>; 4],
    words: [Vec<AtomicU64>; 4],
    latest: CachePadded<AtomicU8>,
    write_cursor: CachePadded<AtomicU64>,
    _marker: std::marker::PhantomData<T>,
}

impl<T: Pod> AtomicPodCell<T> {
    pub fn new(initial: T) -> Self {
        let word_len = std::mem::size_of::<T>().div_ceil(8).max(1);
        let make_words = || {
            let mut v = Vec::with_capacity(word_len);
            for _ in 0..word_len {
                v.push(AtomicU64::new(0));
            }
            v
        };
        let cell = Self {
            seqs: [
                CachePadded(AtomicU64::new(2)),
                CachePadded(AtomicU64::new(2)),
                CachePadded(AtomicU64::new(2)),
                CachePadded(AtomicU64::new(2)),
            ],
            words: [make_words(), make_words(), make_words(), make_words()],
            latest: CachePadded(AtomicU8::new(0)),
            write_cursor: CachePadded(AtomicU64::new(0)),
            _marker: std::marker::PhantomData,
        };
        for w in &cell.words {
            store_pod_into_atomic_words(&initial, w);
        }
        cell
    }

    /// Publish a new snapshot into the next rotating slot (`&self` single-writer or serialized writer).
    #[inline]
    pub fn store(&self, value: &T) {
        let slot = (self
            .write_cursor
            .0
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1)
            & 3) as usize;
        let s0 = self.seqs[slot].0.load(Ordering::Relaxed);
        let odd = (s0 & !1).wrapping_add(1);
        self.seqs[slot].0.store(odd, Ordering::Release);
        fence(Ordering::AcqRel);
        store_pod_into_atomic_words(value, &self.words[slot]);
        fence(Ordering::Release);
        self.seqs[slot]
            .0
            .store(odd.wrapping_add(1), Ordering::Release);
        self.latest.0.store(slot as u8, Ordering::Release);
    }

    /// Lock-free monotonic snapshot read (`0` locks, `0` torn reads, never regresses to an older slot).
    #[inline]
    pub fn load(&self) -> T {
        loop {
            let slot = (self.latest.0.load(Ordering::Acquire) & 3) as usize;
            let s1 = self.seqs[slot].0.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let val: T = load_pod_from_atomic_words(&self.words[slot]);
            fence(Ordering::Acquire);
            let s2 = self.seqs[slot].0.load(Ordering::Relaxed);
            if s1 == s2 {
                return val;
            }
            std::hint::spin_loop();
        }
    }
}

#[inline]
pub(crate) fn store_pod_into_atomic_words<T: Pod>(val: &T, dst: &[AtomicU64]) {
    let bytes = bytemuck::bytes_of(val);
    let full = bytes.len() / 8;
    for (i, chunk) in bytes.as_chunks::<8>().0.iter().enumerate() {
        dst[i].store(u64::from_ne_bytes(*chunk), Ordering::Relaxed);
    }
    let rem = bytes.len() % 8;
    if rem > 0 {
        let mut tail = [0u8; 8];
        tail[..rem].copy_from_slice(&bytes[full * 8..]);
        dst[full].store(u64::from_ne_bytes(tail), Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn load_pod_from_atomic_words<T: Pod>(src: &[AtomicU64]) -> T {
    let mut out = T::zeroed();
    let bytes = bytemuck::bytes_of_mut(&mut out);
    let full = bytes.len() / 8;
    for (i, chunk) in bytes.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        *chunk = src[i].load(Ordering::Relaxed).to_ne_bytes();
    }
    let rem = bytes.len() % 8;
    if rem > 0 {
        let tail = src[full].load(Ordering::Relaxed).to_ne_bytes();
        bytes[full * 8..].copy_from_slice(&tail[..rem]);
    }
    out
}
