//! Zero-copy `memmap2` `.safetensors` loader & 64-byte-aligned `Separated Q8_0` packer (`I0.1`).
//!
//! ### `Separated Q8_0` Layout (`MSG-018` `I0.1`, `MSG-019` #1, `MSG-020` Guard #1)
//! Each quantized 2D linear projection `[out_dim, in_dim]` (`in_dim % 32 == 0`) is stored as three
//! separate tensors inside a standard `.safetensors` container:
//! - `<name>.q8`    (`I8`,  shape `[out_dim, in_dim]`)
//! - `<name>.scale` (`F16`, shape `[out_dim, in_dim / 32]`)
//! - `<name>.sum`   (`I16`, shape `[out_dim, in_dim / 32]`, precomputed $\sum_{j=0}^{31} w_{b,j}$)
//!
//! 4D non-overlapping ViT patch stems (`*patch_embedding.weight`, `[out, c, kh, kw]` with
//! `(c * kh * kw) % 32 == 0`) are flattened to `[out, c * kh * kw]` and packed into `Q8_0`,
//! while 2D token/position lookup tables (`*word_embeddings*`, `*token_embedding*`,
//! `*position_embedding*`, `*token_type_embeddings*`) are stored as `F16` and 1D norms/biases stay `F32`.
//!
//! The JSON header is space-padded (`0x20`) so `(8 + header_len) % 64 == 0`, and tensors are
//! emitted in strict decreasing alignment order (`64B .q8 -> 32B .q8 -> 4B F32 -> 2B F16/I16 -> 1B`)
//! so every `.q8` matrix starts on a 64-byte cache-line boundary with zero gaps in `data_offsets`.

use std::{collections::HashMap, fs::File, io::Write, path::Path};

use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde_json::{json, Map, Value};

use crate::{InferError, PrecisionMode, Result};

pub const Q8_BLOCK_SIZE: usize = 32;

/// Zero-copy view of a `Separated Q8_0` matrix `[out_dim, in_dim]`.
#[derive(Debug, Clone, Copy)]
pub struct Q8MatrixView<'a> {
    pub out_dim: usize,
    pub in_dim: usize,
    pub q8: &'a [i8],
    pub scales: &'a [f16],
    pub sums: &'a [i16],
}

impl<'a> Q8MatrixView<'a> {
    #[inline]
    pub fn blocks_per_row(&self) -> usize {
        self.in_dim / Q8_BLOCK_SIZE
    }

    #[inline]
    pub fn is_64_byte_aligned(&self) -> bool {
        (self.q8.as_ptr() as usize).is_multiple_of(64)
    }
}

/// Zero-copy view of an `F16` 2D matrix `[rows, cols]`.
#[derive(Debug, Clone, Copy)]
pub struct F16MatrixView<'a> {
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [f16],
}

impl<'a> F16MatrixView<'a> {
    #[inline]
    pub fn row(&self, idx: usize) -> &'a [f16] {
        let start = idx * self.cols;
        &self.data[start..start + self.cols]
    }
}

/// Zero-copy view of an `F32` 2D matrix `[rows, cols]`.
#[derive(Debug, Clone, Copy)]
pub struct F32MatrixView<'a> {
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [f32],
}

impl<'a> F32MatrixView<'a> {
    #[inline]
    pub fn row(&self, idx: usize) -> &'a [f32] {
        let start = idx * self.cols;
        &self.data[start..start + self.cols]
    }
}

/// Unified linear projection weight view supporting `.q8.safetensors`, `.f16.safetensors`,
/// and raw upstream `F32` `.safetensors` transparently.
#[derive(Debug, Clone, Copy)]
pub enum LinearWeightView<'a> {
    Q8(Q8MatrixView<'a>),
    F16(F16MatrixView<'a>),
    F32(F32MatrixView<'a>),
}

impl<'a> LinearWeightView<'a> {
    pub fn dims(&self) -> (usize, usize) {
        match self {
            Self::Q8(v) => (v.out_dim, v.in_dim),
            Self::F16(v) => (v.rows, v.cols),
            Self::F32(v) => (v.rows, v.cols),
        }
    }
}

enum BackingStore {
    Mmap(Mmap),
    Bytes(Vec<u8>),
}

impl AsRef<[u8]> for BackingStore {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_ref(),
            Self::Bytes(b) => b.as_slice(),
        }
    }
}

#[derive(Debug, Clone)]
struct TensorMeta {
    dtype: Dtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// Memory-mapped (or in-memory) `.safetensors` weight store with `O(1)` zero-copy slice lookup.
pub struct MmapWeights {
    backing: BackingStore,
    data_base: usize,
    metadata: HashMap<String, String>,
    tensors: HashMap<String, TensorMeta>,
}

impl MmapWeights {
    /// Memory-map a `.safetensors` file off disk (`memmap2::Mmap`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        // SAFETY: weight artifacts are immutable once atomically renamed into place (`MSG-018` `I0.1`).
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_backing(BackingStore::Mmap(mmap))
    }

    /// Parse an in-memory `.safetensors` byte buffer (used in unit & synthetic tests).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_backing(BackingStore::Bytes(bytes))
    }

    fn from_backing(backing: BackingStore) -> Result<Self> {
        let raw = backing.as_ref();
        if raw.len() < 8 {
            return Err(InferError::SafeTensors("buffer < 8 bytes".into()));
        }
        let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let data_base = 8usize
            .checked_add(header_len)
            .ok_or_else(|| InferError::SafeTensors("header length overflow".into()))?;
        if data_base > raw.len() {
            return Err(InferError::SafeTensors(
                "truncated safetensors header".into(),
            ));
        }

        // Validate full container integrity via `safetensors::SafeTensors::deserialize`.
        let (_, st_meta) = SafeTensors::read_metadata(raw)?;
        let metadata = st_meta.metadata().clone().unwrap_or_default();
        let st = SafeTensors::deserialize(raw)?;
        let payload_base_ptr = raw[data_base..].as_ptr() as usize;
        let mut tensors = HashMap::with_capacity(st.len());
        for (name, view) in st.tensors() {
            let slice = view.data();
            let start = (slice.as_ptr() as usize)
                .checked_sub(payload_base_ptr)
                .ok_or_else(|| InferError::SafeTensors("invalid tensor data pointer".into()))?;
            let end = start + slice.len();
            tensors.insert(
                name,
                TensorMeta {
                    dtype: view.dtype(),
                    shape: view.shape().to_vec(),
                    start,
                    end,
                },
            );
        }

        Ok(Self {
            backing,
            data_base,
            metadata,
            tensors,
        })
    }

    /// Optional string key-value `"__metadata__"` embedded in the `.safetensors` JSON header.
    #[inline]
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    #[inline]
    pub fn data_base_offset(&self) -> usize {
        self.data_base
    }

    #[inline]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Find the first matching tensor key from `candidates`.
    pub fn resolve_name<'b>(&self, candidates: &[&'b str]) -> Option<&'b str> {
        candidates.iter().copied().find(|k| self.contains(k))
    }

    /// Return `(rows, cols)` of a 2D embedding lookup table.
    pub fn embedding_shape(&self, name: &str) -> Result<(usize, usize)> {
        let (meta, _) = self.raw_slice(name)?;
        if meta.shape.len() != 2 {
            return Err(InferError::ShapeMismatch(format!(
                "{name}: expected 2D embedding table, got {:?}",
                meta.shape
            )));
        }
        Ok((meta.shape[0], meta.shape[1]))
    }

    fn raw_slice(&self, name: &str) -> Result<(&TensorMeta, &[u8])> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| InferError::MissingTensor(name.to_string()))?;
        let buf = &self.backing.as_ref()[self.data_base + meta.start..self.data_base + meta.end];
        Ok((meta, buf))
    }

    /// Zero-copy `Separated Q8_0` view (`<base>.q8`, `<base>.scale`, `<base>.sum`).
    pub fn q8_matrix(&self, base_name: &str) -> Result<Q8MatrixView<'_>> {
        let q8_key = format!("{base_name}.q8");
        let sc_key = format!("{base_name}.scale");
        let sm_key = format!("{base_name}.sum");

        let (m_q8, b_q8) = self.raw_slice(&q8_key)?;
        if m_q8.dtype != Dtype::I8 || m_q8.shape.len() != 2 {
            return Err(InferError::ShapeMismatch(format!(
                "{q8_key}: expected 2D I8, got {:?} {:?}",
                m_q8.dtype, m_q8.shape
            )));
        }
        let (out_dim, in_dim) = (m_q8.shape[0], m_q8.shape[1]);
        if in_dim == 0 || !in_dim.is_multiple_of(Q8_BLOCK_SIZE) {
            return Err(InferError::ShapeMismatch(format!(
                "{q8_key}: in_dim {in_dim} not divisible by 32"
            )));
        }
        let expected_blocks = [out_dim, in_dim / Q8_BLOCK_SIZE];

        let (m_sc, b_sc) = self.raw_slice(&sc_key)?;
        if m_sc.dtype != Dtype::F16 || m_sc.shape.as_slice() != expected_blocks {
            return Err(InferError::ShapeMismatch(format!(
                "{sc_key}: expected F16 {expected_blocks:?}, got {:?} {:?}",
                m_sc.dtype, m_sc.shape
            )));
        }
        let (m_sm, b_sm) = self.raw_slice(&sm_key)?;
        if m_sm.dtype != Dtype::I16 || m_sm.shape.as_slice() != expected_blocks {
            return Err(InferError::ShapeMismatch(format!(
                "{sm_key}: expected I16 {expected_blocks:?}, got {:?} {:?}",
                m_sm.dtype, m_sm.shape
            )));
        }

        let q8: &[i8] = bytemuck::try_cast_slice(b_q8)
            .map_err(|e| InferError::SafeTensors(format!("{q8_key} cast failed: {e}")))?;
        let scales_u16: &[u16] = bytemuck::try_cast_slice(b_sc)
            .map_err(|e| InferError::SafeTensors(format!("{sc_key} alignment/cast failed: {e}")))?;
        // SAFETY: `half::f16` is `#[repr(transparent)]` over `u16`.
        let scales: &[f16] = unsafe {
            std::slice::from_raw_parts(scales_u16.as_ptr() as *const f16, scales_u16.len())
        };
        let sums: &[i16] = bytemuck::try_cast_slice(b_sm)
            .map_err(|e| InferError::SafeTensors(format!("{sm_key} alignment/cast failed: {e}")))?;

        Ok(Q8MatrixView {
            out_dim,
            in_dim,
            q8,
            scales,
            sums,
        })
    }

    /// Zero-copy `F16` 2D matrix view `[rows, cols]`.
    pub fn f16_matrix(&self, name: &str) -> Result<F16MatrixView<'_>> {
        let (meta, bytes) = self.raw_slice(name)?;
        if meta.dtype != Dtype::F16 || meta.shape.len() != 2 {
            return Err(InferError::ShapeMismatch(format!(
                "{name}: expected 2D F16, got {:?} {:?}",
                meta.dtype, meta.shape
            )));
        }
        let u16_slice: &[u16] = bytemuck::try_cast_slice(bytes)
            .map_err(|e| InferError::SafeTensors(format!("{name} F16 alignment error: {e}")))?;
        let data: &[f16] = unsafe {
            std::slice::from_raw_parts(u16_slice.as_ptr() as *const f16, u16_slice.len())
        };
        Ok(F16MatrixView {
            rows: meta.shape[0],
            cols: meta.shape[1],
            data,
        })
    }

    /// Zero-copy `F32` 2D (or flattened 4D `[out, c, kh, kw]`) matrix view `[rows, cols]`.
    pub fn f32_matrix(&self, name: &str) -> Result<F32MatrixView<'_>> {
        let (meta, bytes) = self.raw_slice(name)?;
        if meta.dtype != Dtype::F32 || (meta.shape.len() != 2 && meta.shape.len() != 4) {
            return Err(InferError::ShapeMismatch(format!(
                "{name}: expected 2D/4D F32, got {:?} {:?}",
                meta.dtype, meta.shape
            )));
        }
        let rows = meta.shape[0];
        let cols: usize = meta.shape[1..].iter().product();
        let data: &[f32] = bytemuck::try_cast_slice(bytes)
            .map_err(|e| InferError::SafeTensors(format!("{name} F32 alignment error: {e}")))?;
        Ok(F32MatrixView { rows, cols, data })
    }

    /// Resolve a linear projection across `candidates` (trying `<cand>.q8` first, then `F16`, then `F32`).
    pub fn linear_weight(&self, candidates: &[&str]) -> Result<LinearWeightView<'_>> {
        for &cand in candidates {
            let q8_cand = format!("{cand}.q8");
            if self.contains(&q8_cand) {
                return Ok(LinearWeightView::Q8(self.q8_matrix(cand)?));
            }
            if let Some(meta) = self.tensors.get(cand) {
                return match meta.dtype {
                    Dtype::F16 => Ok(LinearWeightView::F16(self.f16_matrix(cand)?)),
                    Dtype::F32 => Ok(LinearWeightView::F32(self.f32_matrix(cand)?)),
                    other => Err(InferError::ShapeMismatch(format!(
                        "{cand}: unsupported linear dtype {other:?}"
                    ))),
                };
            }
        }
        Err(InferError::MissingTensor(candidates.join(" | ")))
    }

    /// Load an arbitrary-rank tensor (`F32`, `F16`, or `BF16`) into an owned `Vec<f32>` after validating `expected_shape`.
    pub fn load_f32_tensor(
        &self,
        candidates: &[&str],
        expected_shape: &[usize],
    ) -> Result<Vec<f32>> {
        let name = self
            .resolve_name(candidates)
            .ok_or_else(|| InferError::MissingTensor(candidates.join(" | ")))?;
        let (meta, bytes) = self.raw_slice(name)?;
        if meta.shape.as_slice() != expected_shape {
            return Err(InferError::ShapeMismatch(format!(
                "{name}: expected shape {expected_shape:?}, got {:?}",
                meta.shape
            )));
        }
        decode_to_f32_vec(meta.dtype, bytes, name)
    }

    /// Load a 1D vector (`F32`, `F16`, or `BF16`) into an owned `Vec<f32>` (used once at model init for norms/biases).
    pub fn load_f32_vec(&self, candidates: &[&str]) -> Result<Vec<f32>> {
        let name = self
            .resolve_name(candidates)
            .ok_or_else(|| InferError::MissingTensor(candidates.join(" | ")))?;
        let (meta, bytes) = self.raw_slice(name)?;
        if meta.shape.len() != 1 {
            return Err(InferError::ShapeMismatch(format!(
                "{name}: expected 1D vector, got {:?}",
                meta.shape
            )));
        }
        decode_to_f32_vec(meta.dtype, bytes, name)
    }

    /// Copy one embedding row `row_idx` from a 2D `F16` / `F32` / `BF16` lookup table into `dst`.
    #[inline]
    pub fn copy_embedding_row(&self, name: &str, row_idx: usize, dst: &mut [f32]) -> Result<()> {
        let (meta, bytes) = self.raw_slice(name)?;
        if meta.shape.len() != 2 || meta.shape[1] != dst.len() {
            return Err(InferError::ShapeMismatch(format!(
                "{name}: expected [_, {}], got {:?}",
                dst.len(),
                meta.shape
            )));
        }
        if row_idx >= meta.shape[0] {
            return Err(InferError::ShapeMismatch(format!(
                "{name}: row {row_idx} out of bounds {}",
                meta.shape[0]
            )));
        }
        let dim = dst.len();
        match meta.dtype {
            Dtype::F16 => {
                let start = row_idx * dim * 2;
                let row_bytes = &bytes[start..start + dim * 2];
                for (i, &chunk) in row_bytes.as_chunks::<2>().0.iter().enumerate() {
                    dst[i] = f16::from_le_bytes(chunk).to_f32();
                }
            }
            Dtype::F32 => {
                let start = row_idx * dim * 4;
                let row_bytes = &bytes[start..start + dim * 4];
                for (i, &chunk) in row_bytes.as_chunks::<4>().0.iter().enumerate() {
                    dst[i] = f32::from_le_bytes(chunk);
                }
            }
            Dtype::BF16 => {
                let start = row_idx * dim * 2;
                let row_bytes = &bytes[start..start + dim * 2];
                for (i, &chunk) in row_bytes.as_chunks::<2>().0.iter().enumerate() {
                    dst[i] = bf16::from_le_bytes(chunk).to_f32();
                }
            }
            other => {
                return Err(InferError::ShapeMismatch(format!(
                    "{name}: unsupported embedding dtype {other:?}"
                )))
            }
        }
        Ok(())
    }
}

fn decode_to_f32_vec(dtype: Dtype, bytes: &[u8], name: &str) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()),
        Dtype::F16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(|c| f16::from_le_bytes(c).to_f32())
            .collect()),
        Dtype::BF16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(|c| bf16::from_le_bytes(c).to_f32())
            .collect()),
        other => Err(InferError::ShapeMismatch(format!(
            "{name}: cannot decode dtype {other:?} to f32"
        ))),
    }
}

fn is_embedding_lookup_table(name: &str) -> bool {
    name.contains("word_embeddings")
        || name.contains("token_embedding")
        || name.contains("position_embedding")
        || name.contains("token_type_embeddings")
        || name == "pos_embed"
        || name.ends_with(".pos_embed")
}

/// Tiny 2D Spinor-TRM / MTS-Spinor / Phase-M Robotics structural tables & precision heads preserved in exact `F32`.
fn is_f32_preserved_2d(name: &str) -> bool {
    name.ends_with("slot_gate")
        || name.ends_with("slot_up")
        || name.ends_with("slot_down")
        || name == "head_fid"
        || name.ends_with(".head_fid")
        || name == "dmi_ex"
        || name == "dmi_chiral"
        || name == "patch_pos_emb"
        || name == "w_contact"
        || name == "slot_init"
        || name == "w_kin"
        || name == "w_time"
        || name == "w_z_in"
        || name == "w_out_act"
        || name == "noise_anchors"
        || name == "head_risk"
        || name == "head_glial"
        || name == "w_soma_chain"
        || name == "w_act_prefix"
        || name == "slot_role_emb"
        || name == "y_init"
        || name == "z_init"
}

/// Quantize a single row-major `[out_dim, in_dim]` `f32` matrix into `(q8, scales_f16, sums_i16)`.
pub fn quantize_matrix_q8_0(
    weights: &[f32],
    out_dim: usize,
    in_dim: usize,
) -> (Vec<i8>, Vec<f16>, Vec<i16>) {
    assert_eq!(weights.len(), out_dim * in_dim);
    assert_eq!(in_dim % Q8_BLOCK_SIZE, 0);
    let blocks_per_row = in_dim / Q8_BLOCK_SIZE;
    let total_blocks = out_dim * blocks_per_row;

    let mut q8 = vec![0i8; weights.len()];
    let mut scales = Vec::with_capacity(total_blocks);
    let mut sums = Vec::with_capacity(total_blocks);

    for (blk_idx, block) in weights.as_chunks::<Q8_BLOCK_SIZE>().0.iter().enumerate() {
        let mut max_abs = 0.0f32;
        for &v in block {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale_f16 = f16::from_f32(if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 });
        let eff_scale = scale_f16.to_f32();
        let inv_scale = if eff_scale > 0.0 {
            1.0 / eff_scale
        } else {
            0.0
        };

        let out_slice = &mut q8[blk_idx * Q8_BLOCK_SIZE..(blk_idx + 1) * Q8_BLOCK_SIZE];
        let mut sum_i16: i16 = 0;
        for j in 0..Q8_BLOCK_SIZE {
            let q = (block[j] * inv_scale).round().clamp(-127.0, 127.0) as i8;
            out_slice[j] = q;
            sum_i16 += q as i16;
        }
        scales.push(scale_f16);
        sums.push(sum_i16);
    }

    (q8, scales, sums)
}

struct PackedEntry {
    tier: u8,
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// Convert an upstream `F32`/`F16`/`BF16` `.safetensors` byte slice into a 64-byte-aligned
/// `Separated Q8_0` (or `F16`) `.safetensors` byte buffer (`MSG-020` Guard #1).
pub fn pack_safetensors_bytes(src_bytes: &[u8], mode: PrecisionMode) -> Result<Vec<u8>> {
    let (_, src_meta) = SafeTensors::read_metadata(src_bytes)?;
    let upstream_metadata = src_meta.metadata().clone().unwrap_or_default();
    let st = SafeTensors::deserialize(src_bytes)?;
    let mut entries: Vec<PackedEntry> = Vec::with_capacity(st.len() * 2);

    let mut names: Vec<String> = st.names().into_iter().map(str::to_string).collect();
    names.sort();

    for name in names {
        let view = st.tensor(&name)?;
        let shape = view.shape();
        // Skip dead `[1, 512]` / `[1, 77]` / `[1, 50]` `I64` `position_ids` index buffers and unused BERT `pooler.dense.*`.
        if view.dtype() == Dtype::I64
            || name.starts_with("pooler.")
            || name.starts_with("bert.pooler.")
        {
            continue;
        }

        // Flatten 4D non-overlapping ViT patch stems (`[out, c, kh, kw]`) into 2D `[out, c*kh*kw]` (`MSG-019` #1).
        let is_patch_4d = shape.len() == 4 && name.contains("patch_embedding.weight");
        let effective_2d: Option<(usize, usize)> = if shape.len() == 2 {
            Some((shape[0], shape[1]))
        } else if is_patch_4d {
            Some((shape[0], shape[1] * shape[2] * shape[3]))
        } else {
            None
        };

        if let Some((rows, cols)) = effective_2d {
            let f32_vals = decode_to_f32_vec(view.dtype(), view.data(), &name)?;
            if is_f32_preserved_2d(&name) || mode == PrecisionMode::F32 {
                let mut f32_bytes = Vec::with_capacity(f32_vals.len() * 4);
                for v in f32_vals {
                    f32_bytes.extend_from_slice(&v.to_le_bytes());
                }
                entries.push(PackedEntry {
                    tier: 2,
                    name,
                    dtype: "F32",
                    shape: vec![rows, cols],
                    bytes: f32_bytes,
                });
            } else if is_embedding_lookup_table(&name)
                || mode == PrecisionMode::F16
                || !cols.is_multiple_of(Q8_BLOCK_SIZE)
            {
                // Store lookup tables (or F16 mode matrices) as compact `F16` (`2`-byte aligned Tier 3).
                let mut f16_bytes = Vec::with_capacity(f32_vals.len() * 2);
                for v in f32_vals {
                    f16_bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                }
                entries.push(PackedEntry {
                    tier: 3,
                    name,
                    dtype: "F16",
                    shape: vec![rows, cols],
                    bytes: f16_bytes,
                });
            } else {
                // `Separated Q8_0`: `<name>.q8` (Tier 0 if `% 64 == 0`, else Tier 1 `% 32 == 0`),
                // `<name>.scale` (Tier 3 `F16`), `<name>.sum` (Tier 3 `I16`).
                let (q8, scales, sums) = quantize_matrix_q8_0(&f32_vals, rows, cols);
                let q8_bytes: Vec<u8> = bytemuck::cast_slice::<i8, u8>(&q8).to_vec();
                let q8_tier = if q8_bytes.len().is_multiple_of(64) {
                    0
                } else {
                    1
                };
                let blocks = cols / Q8_BLOCK_SIZE;

                let mut sc_bytes = Vec::with_capacity(scales.len() * 2);
                for s in scales {
                    sc_bytes.extend_from_slice(&s.to_le_bytes());
                }
                let mut sm_bytes = Vec::with_capacity(sums.len() * 2);
                for s in sums {
                    sm_bytes.extend_from_slice(&s.to_le_bytes());
                }

                entries.push(PackedEntry {
                    tier: q8_tier,
                    name: format!("{name}.q8"),
                    dtype: "I8",
                    shape: vec![rows, cols],
                    bytes: q8_bytes,
                });
                entries.push(PackedEntry {
                    tier: 3,
                    name: format!("{name}.scale"),
                    dtype: "F16",
                    shape: vec![rows, blocks],
                    bytes: sc_bytes,
                });
                entries.push(PackedEntry {
                    tier: 3,
                    name: format!("{name}.sum"),
                    dtype: "I16",
                    shape: vec![rows, blocks],
                    bytes: sm_bytes,
                });
            }
        } else {
            // 0D / 1D vectors (LayerNorm weights, biases, `class_embedding`, `logit_scale`): keep `F32` (Tier 2).
            let f32_vals = decode_to_f32_vec(view.dtype(), view.data(), &name)?;
            let mut f32_bytes = Vec::with_capacity(f32_vals.len() * 4);
            for v in f32_vals {
                f32_bytes.extend_from_slice(&v.to_le_bytes());
            }
            entries.push(PackedEntry {
                tier: 2,
                name,
                dtype: "F32",
                shape: shape.to_vec(),
                bytes: f32_bytes,
            });
        }
    }

    // Strict alignment sort: Tier 0 (`% 64 == 0`) -> Tier 1 (`% 32 == 0`) -> Tier 2 (`4B F32`) -> Tier 3 (`2B F16/I16`).
    entries.sort_by(|a, b| a.tier.cmp(&b.tier).then_with(|| a.name.cmp(&b.name)));

    let mut meta_obj = Map::with_capacity(upstream_metadata.len() + 2);
    for (k, v) in upstream_metadata {
        meta_obj.insert(k, Value::String(v));
    }
    meta_obj.insert(
        "format".to_string(),
        Value::String("cerebro-infer-v1".to_string()),
    );
    meta_obj.insert(
        "precision".to_string(),
        Value::String(
            match mode {
                PrecisionMode::Q8_0 => "q8_0",
                PrecisionMode::F16 => "f16",
                PrecisionMode::F32 => "f32",
            }
            .to_string(),
        ),
    );
    let mut header_map = Map::with_capacity(entries.len() + 1);
    header_map.insert("__metadata__".to_string(), Value::Object(meta_obj));

    let mut offset = 0usize;
    for e in &entries {
        let end = offset + e.bytes.len();
        header_map.insert(
            e.name.clone(),
            json!({
                "dtype": e.dtype,
                "shape": e.shape,
                "data_offsets": [offset, end],
            }),
        );
        offset = end;
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header_map))?;
    // Pad JSON header with trailing ASCII spaces (`0x20`) until `(8 + header_bytes.len()) % 64 == 0` (`MSG-020` #1).
    let rem = (8 + header_bytes.len()) % 64;
    if rem != 0 {
        header_bytes.resize(header_bytes.len() + (64 - rem), b' ');
    }
    debug_assert_eq!((8 + header_bytes.len()) % 64, 0);

    let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    for e in &entries {
        out.extend_from_slice(&e.bytes);
    }
    Ok(out)
}

/// Convenience wrapper for `Separated Q8_0` byte-to-byte packing.
pub fn pack_safetensors_bytes_to_q8(src_bytes: &[u8]) -> Result<Vec<u8>> {
    pack_safetensors_bytes(src_bytes, PrecisionMode::Q8_0)
}

/// Atomically pack an on-disk `.safetensors` file to `dst_path` (`tmp -> sync_all -> rename`, `I0.1`).
pub fn pack_safetensors_file_to_q8(
    src_path: impl AsRef<Path>,
    dst_path: impl AsRef<Path>,
) -> Result<()> {
    pack_safetensors_file(src_path, dst_path, PrecisionMode::Q8_0)
}

/// Atomically pack an on-disk `.safetensors` file using `mode` (`tmp -> sync_all -> rename`).
pub fn pack_safetensors_file(
    src_path: impl AsRef<Path>,
    dst_path: impl AsRef<Path>,
    mode: PrecisionMode,
) -> Result<()> {
    let dst = dst_path.as_ref();
    if let Some(parent) = dst.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let src_file = File::open(src_path.as_ref())?;
    let src_mmap = unsafe { Mmap::map(&src_file)? };
    let packed = pack_safetensors_bytes(&src_mmap, mode)?;

    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let tmp_path = dst.with_extension(format!("safetensors.tmp.{pid}.{nanos}"));
    {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&packed)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp_path, dst)?;
    Ok(())
}
