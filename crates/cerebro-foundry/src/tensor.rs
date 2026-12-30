//! Zero-allocation 2D tensor views, pre-allocated [`FoundryArena`], parameter gradient
//! accumulators, and deterministic SplitMix64 PRNG (`CHARTER.md` `D24`, `RFC-KLM-02` §1).

/// Immutable row-major 2D `[rows, cols]` `f32` tensor slice.
#[derive(Clone, Copy, Debug)]
pub struct TensorView<'a> {
    pub data: &'a [f32],
    pub rows: usize,
    pub cols: usize,
}

impl<'a> TensorView<'a> {
    #[inline]
    pub fn new(data: &'a [f32], rows: usize, cols: usize) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "TensorView shape [{rows}, {cols}] != len {}",
            data.len()
        );
        Self { data, rows, cols }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub fn row(&self, r: usize) -> &'a [f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
}

/// Mutable row-major 2D `[rows, cols]` `f32` tensor slice.
#[derive(Debug)]
pub struct TensorMut<'a> {
    pub data: &'a mut [f32],
    pub rows: usize,
    pub cols: usize,
}

impl<'a> TensorMut<'a> {
    #[inline]
    pub fn new(data: &'a mut [f32], rows: usize, cols: usize) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "TensorMut shape [{rows}, {cols}] != len {}",
            data.len()
        );
        Self { data, rows, cols }
    }

    #[inline]
    pub fn as_view(&self) -> TensorView<'_> {
        TensorView {
            data: self.data,
            rows: self.rows,
            cols: self.cols,
        }
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        &mut self.data[r * self.cols..(r + 1) * self.cols]
    }

    #[inline]
    pub fn fill(&mut self, val: f32) {
        self.data.fill(val);
    }
}

/// Contiguous flat parameter-gradient accumulator slice (`RFC-KLM-02` §1).
#[derive(Debug)]
pub struct ParamGradSlice<'a> {
    pub grads: &'a mut [f32],
}

impl<'a> ParamGradSlice<'a> {
    #[inline]
    pub fn new(grads: &'a mut [f32]) -> Self {
        Self { grads }
    }

    #[inline]
    pub fn empty() -> Self {
        Self { grads: &mut [] }
    }

    #[inline]
    pub fn zero(&mut self) {
        self.grads.fill(0.0);
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.grads.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.grads.is_empty()
    }

    #[inline]
    pub fn subslice_mut(&mut self, offset: usize, len: usize) -> &mut [f32] {
        &mut self.grads[offset..offset + len]
    }
}

/// Pre-allocated bump-reset scratch arena so forward/JVP/backward training steps
/// execute `0` per-step heap allocations (`RFC-KLM-02` §1).
#[derive(Clone, Debug)]
pub struct FoundryArena {
    buf: Vec<f32>,
    cursor: usize,
}

impl Default for FoundryArena {
    fn default() -> Self {
        Self::with_capacity(65_536)
    }
}

impl FoundryArena {
    pub fn with_capacity(floats: usize) -> Self {
        Self {
            buf: vec![0.0f32; floats.max(64)],
            cursor: 0,
        }
    }

    /// Reset bump cursor to `0` in $O(1)$ without freeing capacity.
    #[inline]
    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn used(&self) -> usize {
        self.cursor
    }

    /// Ensure the arena has at least `total_floats` pre-allocated capacity before entering a hot loop.
    pub fn ensure_capacity(&mut self, total_floats: usize) {
        if self.buf.len() < total_floats {
            self.buf.resize(total_floats, 0.0);
        }
    }

    /// Sub-allocate a zeroed `[len]` scratch slice from pre-reserved capacity (`panics` if out of capacity
    /// so arena under-sizing is caught immediately instead of reallocating mid-borrow).
    #[inline]
    pub fn alloc_zeroed(&mut self, len: usize) -> &mut [f32] {
        let aligned = (self.cursor + 15) & !15;
        let end = aligned + len;
        assert!(
            end <= self.buf.len(),
            "FoundryArena capacity exceeded: requested {end} > {}",
            self.buf.len()
        );
        self.cursor = end;
        let slice = &mut self.buf[aligned..end];
        slice.fill(0.0);
        slice
    }
}

/// Deterministic zero-crate SplitMix64 PRNG for repeatable weight init, `SIGReg` slices,
/// `S3R-EC` block thresholds, and `f64` finite-difference gradient tests.
#[derive(Clone, Copy, Debug)]
pub struct FoundryRng {
    state: u64,
}

impl FoundryRng {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `(0.0, 1.0)`.
    #[inline]
    pub fn next_open01_f64(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) | 1;
        (u as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform `f32` in `[lo, hi)`.
    #[inline]
    pub fn uniform_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (self.next_open01_f64() as f32)
    }

    /// Standard normal `N(0, 1)` pair via Box–Muller.
    #[inline]
    pub fn normal_pair_f32(&mut self) -> (f32, f32) {
        let u1 = self.next_open01_f64().max(1e-12);
        let u2 = self.next_open01_f64() * std::f64::consts::TAU;
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = u2.sin_cos();
        ((r * c) as f32, (r * s) as f32)
    }

    pub fn fill_normal(&mut self, dst: &mut [f32], std_dev: f32) {
        let mut i = 0;
        while i < dst.len() {
            let (a, b) = self.normal_pair_f32();
            dst[i] = a * std_dev;
            if i + 1 < dst.len() {
                dst[i + 1] = b * std_dev;
            }
            i += 2;
        }
    }
}
