//! Wait-free power-of-two `SpscRing<T, const N: usize>` & [`SpinalWalEvent`]
//! (`RFC-KLM-01` §2.1 #3, `CHARTER.md` `D23`).
//!
//! Uses `CachePadded<AtomicUsize>` producer `head` (with cached `tail_shadow`) and consumer `tail`
//! (with cached `head_shadow`) so steady-state `try_push` / `try_pop` avoid cross-core cache-line
//! traffic until the cached shadow reaches empty/full.

use std::{
    cell::UnsafeCell,
    mem::MaybeUninit,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

use crate::CachePadded;

struct SpscInner<T, const N: usize> {
    slots: Box<[UnsafeCell<MaybeUninit<T>>; N]>,
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
}

// SAFETY: Producer accesses only `slots[head & mask]` while `(head - tail) < N`;
// consumer accesses only `slots[tail & mask]` while `tail != head`.
unsafe impl<T: Send, const N: usize> Send for SpscInner<T, N> {}
unsafe impl<T: Send, const N: usize> Sync for SpscInner<T, N> {}

impl<T, const N: usize> Drop for SpscInner<T, N> {
    fn drop(&mut self) {
        let head = *self.head.0.get_mut();
        let mut tail = *self.tail.0.get_mut();
        let mask = N - 1;
        while tail != head {
            // SAFETY: slots in `[tail..head)` contain initialized values not yet popped.
            unsafe {
                (*self.slots[tail & mask].get()).assume_init_drop();
            }
            tail = tail.wrapping_add(1);
        }
    }
}

/// Factory for a wait-free bounded power-of-two SPSC ring buffer (`0` heap allocs after creation).
pub struct SpscRing<T, const N: usize>(std::marker::PhantomData<T>);

impl<T, const N: usize> SpscRing<T, N> {
    pub fn split() -> (SpscProducer<T, N>, SpscConsumer<T, N>) {
        const {
            assert!(
                N >= 2 && N.is_power_of_two(),
                "SpscRing N must be a power of two >= 2"
            );
        }
        let mut vec_slots: Vec<UnsafeCell<MaybeUninit<T>>> = Vec::with_capacity(N);
        for _ in 0..N {
            vec_slots.push(UnsafeCell::new(MaybeUninit::<T>::uninit()));
        }
        let boxed_slice = vec_slots.into_boxed_slice();
        let raw = Box::into_raw(boxed_slice) as *mut [UnsafeCell<MaybeUninit<T>>; N];
        // SAFETY: `vec_slots` has exact length `N`.
        let slots = unsafe { Box::from_raw(raw) };

        let inner = Arc::new(SpscInner {
            slots,
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
        });
        (
            SpscProducer {
                inner: inner.clone(),
                local_head: 0,
                tail_shadow: 0,
            },
            SpscConsumer {
                inner,
                local_tail: 0,
                head_shadow: 0,
            },
        )
    }
}

pub struct SpscProducer<T, const N: usize> {
    inner: Arc<SpscInner<T, N>>,
    local_head: usize,
    tail_shadow: usize,
}

impl<T, const N: usize> SpscProducer<T, N> {
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    #[inline]
    pub fn len(&self) -> usize {
        let tail = self.inner.tail.0.load(Ordering::Acquire);
        self.local_head.wrapping_sub(tail)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Wait-free push; returns `Err(item)` immediately if all `N` slots are full.
    #[inline]
    pub fn try_push(&mut self, item: T) -> Result<(), T> {
        if self.local_head.wrapping_sub(self.tail_shadow) == N {
            self.tail_shadow = self.inner.tail.0.load(Ordering::Acquire);
            if self.local_head.wrapping_sub(self.tail_shadow) == N {
                return Err(item);
            }
        }
        let slot_idx = self.local_head & (N - 1);
        // SAFETY: slot is free (`local_head - tail < N`) and exclusively owned by producer.
        unsafe {
            (*self.inner.slots[slot_idx].get()).write(item);
        }
        let next_head = self.local_head.wrapping_add(1);
        self.local_head = next_head;
        self.inner.head.0.store(next_head, Ordering::Release);
        Ok(())
    }
}

pub struct SpscConsumer<T, const N: usize> {
    inner: Arc<SpscInner<T, N>>,
    local_tail: usize,
    head_shadow: usize,
}

impl<T, const N: usize> SpscConsumer<T, N> {
    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    #[inline]
    pub fn len(&self) -> usize {
        let head = self.inner.head.0.load(Ordering::Acquire);
        head.wrapping_sub(self.local_tail)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Wait-free pop; returns `None` immediately when empty.
    #[inline]
    pub fn try_pop(&mut self) -> Option<T> {
        if self.local_tail == self.head_shadow {
            self.head_shadow = self.inner.head.0.load(Ordering::Acquire);
            if self.local_tail == self.head_shadow {
                return None;
            }
        }
        let slot_idx = self.local_tail & (N - 1);
        // SAFETY: `local_tail != head` guarantees producer wrote slot and published `Release`.
        let item = unsafe { (*self.inner.slots[slot_idx].get()).assume_init_read() };
        let next_tail = self.local_tail.wrapping_add(1);
        self.local_tail = next_tail;
        self.inner.tail.0.store(next_tail, Ordering::Release);
        Some(item)
    }

    /// Drain up to `max_items` into `out` in one consumer batch.
    pub fn drain_into(&mut self, max_items: usize, out: &mut Vec<T>) -> usize {
        let mut count = 0;
        while count < max_items {
            match self.try_pop() {
                Some(v) => {
                    out.push(v);
                    count += 1;
                }
                None => break,
            }
        }
        count
    }
}

/// Asynchronous Band 0 -> Band 4 hippocampal WAL events (`RFC-KLM-01` §2.1 #3).
///
/// Intentionally unboxed inside fixed-capacity [`SpscRing`] slots so Band 0 (`200–500 Hz`)
/// `try_push` executes `0` heap allocations on the real-time path.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum SpinalWalEvent {
    /// High-rate somatic Two-Key BTSP hazard spike emitted off the real-time path.
    SomaticBtspSpike {
        node_id: [u8; 24],
        node_id_len: u8,
        vec_384: [f32; 384],
        z_glial: f32,
        d_cos: f32,
        channels: [f32; 32],
        ts_ns: u64,
    },
    /// Coalesced background rehearsal touch (`access_count` + walked link pairs).
    RehearsalTouch {
        memory_rowid: i64,
        link_pairs: [(i64, i64); 4],
        l5_boost: f32,
    },
}

impl SpinalWalEvent {
    pub fn encode_node_id(name: &str) -> ([u8; 24], u8) {
        let mut buf = [0u8; 24];
        let bytes = name.as_bytes();
        let len = bytes.len().min(24);
        buf[..len].copy_from_slice(&bytes[..len]);
        (buf, len as u8)
    }

    pub fn decode_node_id(buf: &[u8; 24], len: u8) -> &str {
        let n = (len as usize).min(24);
        std::str::from_utf8(&buf[..n]).unwrap_or("unknown")
    }
}
