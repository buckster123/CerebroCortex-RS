//! Cache-Line-Aligned `RabitqCodeBlock` (`64B`) & `Separated Q8_0` Row Codec (`RFC-KLM-01` §§1.2–1.3).

use cerebro_infer::Q8_BLOCK_SIZE;
use half::f16;

use crate::AnnError;

pub const RABITQ_CODE_BYTES: usize = 64;

/// 64-byte (exact 1 CPU cache line) centered `RaBitQ` code block for `D = 384` (`[u64; 6]`).
///
/// For `D > 384` (e.g. `D = 768`), the first `384` rotated sign bits sit in `bits` and the
/// trailing `D - 384` bits sit in `RabitqIndex::ext_bits` (`0` bytes allocated at `D = 384`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RabitqCodeBlock {
    /// 48 B: first 384 Hadamard-rotated sign bits (`bit d = 1` iff `o_tilde[d] >= 0`).
    pub bits: [u64; 6],
    /// 4 B: exact projection `g_i = <x_hat_i, c_hat>` onto the unit centroid axis (`0.0` if `c == 0`).
    pub proj_c: f32,
    /// 4 B: pre-scaled `r_i / (f_i * sqrt(D))`, where `r_i = ||x_hat_i - g_i c_hat||_2`.
    pub scaled_inv_f: f32,
    /// 4 B: Cauchy–Schwarz 1-sigma residual error radius `r_i * sqrt((1 - f_i^2) / (f_i^2 * (D - 1)))`.
    pub err_radius: f32,
    /// 4 B: SQLite `memories.rowid` truncated to `u32` (supports up to 4.29B rows).
    pub rowid_u32: u32,
}

const _: () = assert!(std::mem::size_of::<RabitqCodeBlock>() == RABITQ_CODE_BYTES);
const _: () = assert!(std::mem::align_of::<RabitqCodeBlock>() == RABITQ_CODE_BYTES);

impl RabitqCodeBlock {
    /// Serialize into canonical 64-byte little-endian `memories_ann.code_64b` wire format.
    #[inline]
    pub fn to_le_bytes(&self) -> [u8; RABITQ_CODE_BYTES] {
        let mut out = [0u8; RABITQ_CODE_BYTES];
        for (i, &w) in self.bits.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
        }
        out[48..52].copy_from_slice(&self.proj_c.to_le_bytes());
        out[52..56].copy_from_slice(&self.scaled_inv_f.to_le_bytes());
        out[56..60].copy_from_slice(&self.err_radius.to_le_bytes());
        out[60..64].copy_from_slice(&self.rowid_u32.to_le_bytes());
        out
    }

    /// Deserialize a 64-byte `memories_ann.code_64b` BLOB.
    #[inline]
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, AnnError> {
        if bytes.len() != RABITQ_CODE_BYTES {
            return Err(AnnError::CorruptBlob(format!(
                "expected {RABITQ_CODE_BYTES}B RabitqCodeBlock, got {}B",
                bytes.len()
            )));
        }
        let mut bits = [0u64; 6];
        for (i, word) in bits.iter_mut().enumerate() {
            *word = u64::from_le_bytes(bytes[i * 8..(i + 1) * 8].try_into().unwrap());
        }
        let proj_c = f32::from_le_bytes(bytes[48..52].try_into().unwrap());
        let scaled_inv_f = f32::from_le_bytes(bytes[52..56].try_into().unwrap());
        let err_radius = f32::from_le_bytes(bytes[56..60].try_into().unwrap());
        let rowid_u32 = u32::from_le_bytes(bytes[60..64].try_into().unwrap());
        if !proj_c.is_finite() || !scaled_inv_f.is_finite() || !err_radius.is_finite() {
            return Err(AnnError::CorruptBlob(
                "non-finite scalar in RabitqCodeBlock".into(),
            ));
        }
        Ok(Self {
            bits,
            proj_c,
            scaled_inv_f,
            err_radius,
            rowid_u32,
        })
    }
}

/// Exact byte length of one persisted `Separated Q8_0` row (`dim` `i8` + `(dim/32)` `f16` + `(dim/32)` `i16`).
/// For `dim = 384`: `384 + 24 + 24 = 432` bytes.
#[inline]
pub const fn q8_row_wire_bytes(dim: usize) -> usize {
    let blocks = dim / Q8_BLOCK_SIZE;
    dim + blocks * 2 + blocks * 2
}

/// Quantize one L2-normalized `f32` vector into `Separated Q8_0` components (`q8`, `scales`, `sums`),
/// matching `cerebro_infer::pack` (`f16` effective scale + precomputed `i16` block sums for `VPDPBUSD`).
pub fn quantize_unit_vec_to_q8_parts(
    unit_vec: &[f32],
    out_q8: &mut [i8],
    out_scales: &mut [f16],
    out_sums: &mut [i16],
) {
    let dim = unit_vec.len();
    assert!(dim > 0 && dim.is_multiple_of(Q8_BLOCK_SIZE));
    let blocks = dim / Q8_BLOCK_SIZE;
    assert_eq!(out_q8.len(), dim);
    assert_eq!(out_scales.len(), blocks);
    assert_eq!(out_sums.len(), blocks);

    for b in 0..blocks {
        let base = b * Q8_BLOCK_SIZE;
        let blk = &unit_vec[base..base + Q8_BLOCK_SIZE];
        let mut max_abs = 0.0f32;
        for &v in blk {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale_f16 = f16::from_f32(if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 });
        let eff_scale = scale_f16.to_f32();
        let inv = if eff_scale > 0.0 && eff_scale.is_finite() {
            1.0 / eff_scale
        } else {
            0.0
        };

        let mut sum_acc = 0i16;
        for j in 0..Q8_BLOCK_SIZE {
            let q = (blk[j] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            out_q8[base + j] = q;
            sum_acc = sum_acc.wrapping_add(q as i16);
        }
        out_scales[b] = scale_f16;
        out_sums[b] = sum_acc;
    }
}

/// Pack `Separated Q8_0` row slices (`q8`, `scales`, `sums`) into `memories_ann.q8_row` wire bytes.
pub fn pack_q8_row_wire(q8: &[i8], scales: &[f16], sums: &[i16]) -> Vec<u8> {
    let dim = q8.len();
    let blocks = dim / Q8_BLOCK_SIZE;
    assert_eq!(scales.len(), blocks);
    assert_eq!(sums.len(), blocks);
    let mut out = Vec::with_capacity(q8_row_wire_bytes(dim));
    out.extend_from_slice(bytemuck::cast_slice(q8));
    for &sc in scales {
        out.extend_from_slice(&sc.to_bits().to_le_bytes());
    }
    for &sm in sums {
        out.extend_from_slice(&sm.to_le_bytes());
    }
    out
}

/// Unpack `memories_ann.q8_row` wire bytes into (`out_q8`, `out_scales`, `out_sums`).
pub fn unpack_q8_row_wire(
    wire: &[u8],
    dim: usize,
    out_q8: &mut [i8],
    out_scales: &mut [f16],
    out_sums: &mut [i16],
) -> Result<(), AnnError> {
    let expected = q8_row_wire_bytes(dim);
    if wire.len() != expected {
        return Err(AnnError::CorruptBlob(format!(
            "expected {expected}B q8_row for dim={dim}, got {}B",
            wire.len()
        )));
    }
    let blocks = dim / Q8_BLOCK_SIZE;
    out_q8.copy_from_slice(bytemuck::cast_slice(&wire[..dim]));
    let sc_bytes = &wire[dim..dim + blocks * 2];
    let sm_bytes = &wire[dim + blocks * 2..expected];
    for b in 0..blocks {
        let bits = u16::from_le_bytes([sc_bytes[2 * b], sc_bytes[2 * b + 1]]);
        out_scales[b] = f16::from_bits(bits);
        out_sums[b] = i16::from_le_bytes([sm_bytes[2 * b], sm_bytes[2 * b + 1]]);
    }
    Ok(())
}

/// 64-byte-aligned contiguous `i8` slab so every `384d` (`6 * 64B`) or `768d` (`12 * 64B`) row
/// begins on an exact 64-byte cache-line boundary (`Q8MatrixView::is_64_byte_aligned() == true`).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
struct Align64Chunk([i8; 64]);

#[derive(Debug, Clone, Default)]
pub struct AlignedI8Slab {
    chunks: Vec<Align64Chunk>,
    len_bytes: usize,
}

impl AlignedI8Slab {
    pub const fn new() -> Self {
        Self {
            chunks: Vec::new(),
            len_bytes: 0,
        }
    }

    pub fn with_capacity_bytes(bytes: usize) -> Self {
        Self {
            chunks: Vec::with_capacity(bytes.div_ceil(64)),
            len_bytes: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len_bytes
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len_bytes == 0
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.chunks.capacity() * 64
    }

    #[inline]
    pub fn as_slice(&self) -> &[i8] {
        if self.len_bytes == 0 {
            return &[];
        }
        let ptr = self.chunks.as_ptr() as *const i8;
        // SAFETY: `Align64Chunk` is `#[repr(C, align(64))]` wrapping `[i8; 64]` with `len_bytes <= chunks.len() * 64`.
        unsafe { std::slice::from_raw_parts(ptr, self.len_bytes) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [i8] {
        if self.len_bytes == 0 {
            return &mut [];
        }
        let ptr = self.chunks.as_mut_ptr() as *mut i8;
        // SAFETY: `len_bytes <= chunks.len() * 64`.
        unsafe { std::slice::from_raw_parts_mut(ptr, self.len_bytes) }
    }

    /// Resize to `new_len` bytes (zero-filled), preserving 64-byte base alignment.
    pub fn resize_zeroed(&mut self, new_len: usize) {
        let needed_chunks = new_len.div_ceil(64);
        if needed_chunks > self.chunks.len() {
            self.chunks.resize(needed_chunks, Align64Chunk([0i8; 64]));
        }
        self.len_bytes = new_len;
    }

    /// Append a row whose length is a multiple of 32 (for `384` or `768`, every row stays 64B-aligned).
    pub fn push_row(&mut self, row: &[i8]) {
        let start = self.len_bytes;
        let end = start + row.len();
        self.resize_zeroed(end);
        self.as_mut_slice()[start..end].copy_from_slice(row);
    }

    #[inline]
    pub fn row(&self, slot: usize, stride: usize) -> &[i8] {
        let start = slot * stride;
        &self.as_slice()[start..start + stride]
    }

    #[inline]
    pub fn row_mut(&mut self, slot: usize, stride: usize) -> &mut [i8] {
        let start = slot * stride;
        &mut self.as_mut_slice()[start..start + stride]
    }
}
