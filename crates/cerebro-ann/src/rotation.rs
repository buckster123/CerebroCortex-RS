//! Deterministic Zero-Matrix Fast Hadamard-Rademacher Orthogonal Rotation (`RFC-KLM-01` §1.1).
//!
//! Constructs an exact orthogonal operator $P \in O(D)$ ($P^\top P = I_D$) for any dimension
//! $D = 32 \cdot B$ (e.g. $D = 384 \implies B = 12$, $D = 768 \implies B = 24$, up to $D = 1024$)
//! with **zero $D \times D$ matrix storage** and **zero per-call heap allocations**:
//! $$P = \big(I_B \otimes \tfrac{1}{\sqrt{32}} H_{32}\big)\, D_2\, \Pi\, \big(I_B \otimes \tfrac{1}{\sqrt{32}} H_{32}\big)\, D_1$$
//! where $D_1, D_2 \in \{\pm 1\}^D$ are SplitMix64 Rademacher sign diagonals and
//! $\Pi(32 b + k) = 32 ((b + k) \bmod B) + k$ is an exact cross-block bijection ($\Pi^\top \Pi = I_D$)
//! spreading single-axis coordinate spikes across all $B$ Walsh–Hadamard blocks.

pub const RABITQ_BLOCK_LEN: usize = 32;
pub const MAX_STACK_ROTATION_DIM: usize = 1024;
pub const DEFAULT_RABITQ_SEED: u64 = 0x0CE4_EB20_5241_4249;

/// Deterministic SplitMix64 PRNG (zero external crate dependency, cross-platform reproducible).
#[inline]
pub fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// In-place normalized 32-point Fast Walsh–Hadamard Transform ($\frac{1}{\sqrt{32}} H_{32}$).
/// Symmetric and involutory: applying it twice yields the exact identity ($H_{32}^2 / 32 = I_{32}$).
#[inline]
pub fn fwht32_normalized_in_place(block: &mut [f32; RABITQ_BLOCK_LEN]) {
    // Stage 1: stride 1
    for base in (0..32).step_by(2) {
        let a = block[base];
        let b = block[base + 1];
        block[base] = a + b;
        block[base + 1] = a - b;
    }
    // Stage 2: stride 2
    for base in (0..32).step_by(4) {
        for j in 0..2 {
            let a = block[base + j];
            let b = block[base + j + 2];
            block[base + j] = a + b;
            block[base + j + 2] = a - b;
        }
    }
    // Stage 3: stride 4
    for base in (0..32).step_by(8) {
        for j in 0..4 {
            let a = block[base + j];
            let b = block[base + j + 4];
            block[base + j] = a + b;
            block[base + j + 4] = a - b;
        }
    }
    // Stage 4: stride 8
    for base in (0..32).step_by(16) {
        for j in 0..8 {
            let a = block[base + j];
            let b = block[base + j + 8];
            block[base + j] = a + b;
            block[base + j + 8] = a - b;
        }
    }
    // Stage 5: stride 16 + orthonormal scale `1 / sqrt(32) = (1 / sqrt(2)) / 4`
    const INV_SQRT_32: f32 = std::f32::consts::FRAC_1_SQRT_2 * 0.25;
    for j in 0..16 {
        let a = block[j];
        let b = block[j + 16];
        block[j] = (a + b) * INV_SQRT_32;
        block[j + 16] = (a - b) * INV_SQRT_32;
    }
}

/// Seed-fixed orthogonal Hadamard-Rademacher rotator $P \in O(D)$.
#[derive(Debug, Clone)]
pub struct HadamardRotation {
    dim: usize,
    seed: u64,
    signs1: Vec<f32>,
    signs2: Vec<f32>,
}

impl HadamardRotation {
    /// Construct a deterministic orthogonal rotator for `dim` (`dim > 0 && dim % 32 == 0`).
    pub fn new(dim: usize, seed: u64) -> Self {
        assert!(
            dim > 0 && dim.is_multiple_of(RABITQ_BLOCK_LEN),
            "HadamardRotation dim ({dim}) must be a positive multiple of 32"
        );
        let mut st = seed ^ ((dim as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
        let mut signs1 = Vec::with_capacity(dim);
        let mut signs2 = Vec::with_capacity(dim);

        for chunk in 0..dim.div_ceil(64) {
            let bits1 = splitmix64_next(&mut st);
            let bits2 = splitmix64_next(&mut st);
            let limit = (dim - chunk * 64).min(64);
            for bit in 0..limit {
                signs1.push(if ((bits1 >> bit) & 1) == 0 { 1.0 } else { -1.0 });
                signs2.push(if ((bits2 >> bit) & 1) == 0 { 1.0 } else { -1.0 });
            }
        }

        Self {
            dim,
            seed,
            signs1,
            signs2,
        }
    }

    /// Empty 0-byte placeholder used in `D4` Nano mode (`embed_model == ""`).
    pub const fn empty() -> Self {
        Self {
            dim: 0,
            seed: DEFAULT_RABITQ_SEED,
            signs1: Vec::new(),
            signs2: Vec::new(),
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Apply $\tilde{\mathbf{x}} = P \mathbf{x}$ in place with zero heap allocations for `dim <= 1024`.
    pub fn rotate_in_place(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.dim);
        if self.dim == 0 {
            return;
        }
        let num_blocks = self.dim / RABITQ_BLOCK_LEN;

        // Pass 1: D_1 + blockwise H_32 / sqrt(32)
        for (v, &s1) in x.iter_mut().zip(self.signs1.iter()) {
            *v *= s1;
        }
        for blk in x.as_chunks_mut::<RABITQ_BLOCK_LEN>().0 {
            fwht32_normalized_in_place(blk);
        }

        // Cross-block bijection Pi(32*b + k) = 32*((b + k) % B) + k, fused with D_2
        if self.dim <= MAX_STACK_ROTATION_DIM {
            let mut tmp = [0.0f32; MAX_STACK_ROTATION_DIM];
            for b in 0..num_blocks {
                let src_base = b * RABITQ_BLOCK_LEN;
                for k in 0..RABITQ_BLOCK_LEN {
                    let dst_b = (b + k) % num_blocks;
                    let dst_idx = dst_b * RABITQ_BLOCK_LEN + k;
                    tmp[dst_idx] = x[src_base + k];
                }
            }
            for i in 0..self.dim {
                x[i] = tmp[i] * self.signs2[i];
            }
        } else {
            let mut tmp = vec![0.0f32; self.dim];
            for b in 0..num_blocks {
                let src_base = b * RABITQ_BLOCK_LEN;
                for k in 0..RABITQ_BLOCK_LEN {
                    let dst_b = (b + k) % num_blocks;
                    tmp[dst_b * RABITQ_BLOCK_LEN + k] = x[src_base + k];
                }
            }
            for i in 0..self.dim {
                x[i] = tmp[i] * self.signs2[i];
            }
        }

        // Pass 2: second blockwise H_32 / sqrt(32)
        for blk in x.as_chunks_mut::<RABITQ_BLOCK_LEN>().0 {
            fwht32_normalized_in_place(blk);
        }
    }

    /// Exact transpose / inverse $\mathbf{x} = P^\top \tilde{\mathbf{x}}$ (`< 1e-6` roundtrip error).
    pub fn inverse_rotate_in_place(&self, y: &mut [f32]) {
        assert_eq!(y.len(), self.dim);
        if self.dim == 0 {
            return;
        }
        let num_blocks = self.dim / RABITQ_BLOCK_LEN;

        // Inverse Pass 2: H_32 / sqrt(32) then D_2
        for blk in y.as_chunks_mut::<RABITQ_BLOCK_LEN>().0 {
            fwht32_normalized_in_place(blk);
        }
        for (v, &s2) in y.iter_mut().zip(self.signs2.iter()) {
            *v *= s2;
        }

        // Inverse permutation Pi^{-1}
        let mut tmp = vec![0.0f32; self.dim];
        for b in 0..num_blocks {
            let orig_base = b * RABITQ_BLOCK_LEN;
            for k in 0..RABITQ_BLOCK_LEN {
                let src_b = (b + k) % num_blocks;
                tmp[orig_base + k] = y[src_b * RABITQ_BLOCK_LEN + k];
            }
        }
        y.copy_from_slice(&tmp);

        // Inverse Pass 1: H_32 / sqrt(32) then D_1
        for blk in y.as_chunks_mut::<RABITQ_BLOCK_LEN>().0 {
            fwht32_normalized_in_place(blk);
        }
        for (v, &s1) in y.iter_mut().zip(self.signs1.iter()) {
            *v *= s1;
        }
    }
}
