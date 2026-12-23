//! Pre-allocated `ScratchArena` pool for zero-allocation transformer forward passes (`I0.2`).
//!
//! Holds reusable ping-pong `f32` activation buffers and dynamically quantized per-32-block
//! input buffers (`x_i8`, `^ 0x80` biased `x_u8` for `AVX512_VNNI` `VPDPBUSD`, and `f32` `scales`).

use std::sync::{Arc, Mutex};

use crate::pack::Q8_BLOCK_SIZE;

/// Dynamically quantized activation matrix `[rows, cols]` (`cols % 32 == 0`).
#[derive(Debug, Clone, Default)]
pub struct QuantizedInput {
    pub rows: usize,
    pub cols: usize,
    /// Signed `i8` activations (`-127..=127`) for `NEON` `SDOT` / scalar / `AVX2`.
    pub x_i8: Vec<i8>,
    /// Unsigned `+128`-biased activations `(x_i8 as u8) ^ 0x80` (`0..=255`) for `AVX512_VNNI` `VPDPBUSD`.
    pub x_u8: Vec<u8>,
    /// Per-32-element block scales `[rows, cols / 32]` (`MSG-019` Refinement #2).
    pub scales: Vec<f32>,
}

impl QuantizedInput {
    pub fn with_capacity(max_elems: usize) -> Self {
        let blocks = max_elems.div_ceil(Q8_BLOCK_SIZE);
        Self {
            rows: 0,
            cols: 0,
            x_i8: Vec::with_capacity(max_elems),
            x_u8: Vec::with_capacity(max_elems),
            scales: Vec::with_capacity(blocks),
        }
    }

    /// Resize buffers without reallocating once warmed up.
    #[inline]
    pub fn resize(&mut self, rows: usize, cols: usize) {
        debug_assert_eq!(cols % Q8_BLOCK_SIZE, 0);
        let total = rows * cols;
        let blocks = total / Q8_BLOCK_SIZE;
        self.rows = rows;
        self.cols = cols;
        self.x_i8.resize(total, 0);
        self.x_u8.resize(total, 128);
        self.scales.resize(blocks, 0.0);
    }
}

/// Reusable workspace for one concurrent encoder forward pass (`~2.5 MB` default capacity).
#[derive(Debug)]
pub struct ScratchArena {
    pub hidden_a: Vec<f32>,
    pub hidden_b: Vec<f32>,
    pub qkv_buf: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub mlp_buf: Vec<f32>,
    pub norm_buf: Vec<f32>,
    pub q_in: QuantizedInput,
}

impl Default for ScratchArena {
    fn default() -> Self {
        // Pre-size for `[seq=512, dim=768]` / `[seq=128, intermediate=3072]` (~2.5 MB total).
        Self::with_token_capacity(512, 768, 3072)
    }
}

impl ScratchArena {
    pub fn with_token_capacity(max_seq: usize, max_hidden: usize, max_inter: usize) -> Self {
        let h_cap = max_seq * max_hidden;
        let qkv_cap = max_seq * max_hidden * 3;
        let mlp_cap = max_seq * max_inter;
        Self {
            hidden_a: Vec::with_capacity(h_cap),
            hidden_b: Vec::with_capacity(h_cap),
            qkv_buf: Vec::with_capacity(qkv_cap),
            attn_out: Vec::with_capacity(h_cap),
            mlp_buf: Vec::with_capacity(mlp_cap),
            norm_buf: Vec::with_capacity(h_cap),
            q_in: QuantizedInput::with_capacity(mlp_cap),
        }
    }
}

const POOL_SLOTS: usize = 4;
type PoolSlots = [Mutex<Option<ScratchArena>>; POOL_SLOTS];

/// Fixed 4-slot lock-free-style `ScratchArena` pool (`I0.2`).
///
/// Acquires an idle pre-allocated slot via non-blocking `try_lock`; if all 4 slots are
/// busy simultaneously, allocates a temporary overflow arena so callers never block or deadlock.
#[derive(Clone)]
pub struct ArenaPool {
    slots: Arc<PoolSlots>,
}

impl Default for ArenaPool {
    fn default() -> Self {
        Self::new()
    }
}

impl ArenaPool {
    pub fn new() -> Self {
        Self {
            slots: Arc::new(std::array::from_fn(|_| {
                Mutex::new(Some(ScratchArena::default()))
            })),
        }
    }

    pub fn acquire(&self) -> ArenaLease {
        for (slot_idx, slot_mtx) in self.slots.iter().enumerate() {
            if let Ok(mut guard) = slot_mtx.try_lock() {
                if let Some(arena) = guard.take() {
                    return ArenaLease {
                        arena: Some(arena),
                        pool: Some((Arc::clone(&self.slots), slot_idx)),
                    };
                }
            }
        }
        ArenaLease {
            arena: Some(ScratchArena::default()),
            pool: None,
        }
    }
}

/// RAII lease returning a `ScratchArena` to its `ArenaPool` slot on drop.
pub struct ArenaLease {
    arena: Option<ScratchArena>,
    pool: Option<(Arc<PoolSlots>, usize)>,
}

impl std::ops::Deref for ArenaLease {
    type Target = ScratchArena;
    fn deref(&self) -> &Self::Target {
        self.arena.as_ref().expect("ArenaLease active")
    }
}

impl std::ops::DerefMut for ArenaLease {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.arena.as_mut().expect("ArenaLease active")
    }
}

impl Drop for ArenaLease {
    fn drop(&mut self) {
        if let (Some(arena), Some((slots, idx))) = (self.arena.take(), self.pool.take()) {
            if let Ok(mut guard) = slots[idx].lock() {
                *guard = Some(arena);
            }
        }
    }
}
