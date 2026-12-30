//! Native 64-Byte-Aligned `Separated Q8_0` `.q8.safetensors` & `CJEP v4` Bridge Exporter
//! (`CHARTER.md` `D24`, `RFC-KLM-02`, `MSG-047` §4 `round_ties_even()`).
//!
//! Produces artifacts directly loadable by `cerebro_infer::MmapWeights` (`.q8.safetensors`)
//! and `cerebro::jepa::procrustes::StiefelBridge::from_cjep_bytes` (`CJEP` `arch_version = 4`).

use std::{collections::BTreeMap, fs::File, io::Write, path::Path};

use cerebro_infer::{InferError, Q8_BLOCK_SIZE};
use half::f16;
use serde_json::{json, Map, Value};

pub const CJEP_MAGIC: [u8; 4] = *b"CJEP";
pub const CJEP_HEADER_BYTES: usize = 32;
pub const ARCH_VERSION_STIEFEL_BRIDGE: u32 = 4;
pub const STIEFEL_FLAG_CENTERED: u32 = 1 << 0;
pub const STIEFEL_FLAG_SINKHORN_OT: u32 = 1 << 1;

/// Named `f32` tensor entry for `.safetensors` / `.q8.safetensors` export.
#[derive(Debug, Clone)]
pub struct ExportTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl ExportTensor {
    pub fn new(name: impl Into<String>, shape: Vec<usize>, data: Vec<f32>) -> Self {
        let expected: usize = shape.iter().copied().product();
        assert_eq!(
            data.len(),
            expected,
            "ExportTensor shape {shape:?} != len {}",
            data.len()
        );
        Self {
            name: name.into(),
            shape,
            data,
        }
    }
}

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

fn is_embedding_lookup_table(name: &str) -> bool {
    name.contains("word_embeddings")
        || name.contains("token_embedding")
        || name.contains("position_embedding")
        || name.contains("token_type_embeddings")
        || name == "pos_embed"
        || name.ends_with(".pos_embed")
}

/// Hardware-matched `round_ties_even()` `Separated Q8_0` matrix quantizer (`MSG-047` §4).
pub fn quantize_matrix_q8_0_ties_even(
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

    for blk_idx in 0..total_blocks {
        let base = blk_idx * Q8_BLOCK_SIZE;
        let blk = &weights[base..base + Q8_BLOCK_SIZE];
        let mut max_abs = 0.0f32;
        for &v in blk {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let sc_f16 = f16::from_f32(if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 });
        let eff_sc = sc_f16.to_f32();
        let inv = if eff_sc > 0.0 && eff_sc.is_finite() {
            1.0 / eff_sc
        } else {
            0.0
        };

        let dst = &mut q8[base..base + Q8_BLOCK_SIZE];
        let mut s_acc: i16 = 0;
        for j in 0..Q8_BLOCK_SIZE {
            let q = (blk[j] * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            dst[j] = q;
            s_acc += q as i16;
        }
        scales.push(sc_f16);
        sums.push(s_acc);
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

/// Serialize `tensors` + `metadata` directly into a 64-byte-aligned `Separated Q8_0`
/// `.q8.safetensors` byte buffer (`round_ties_even`, `MSG-047` §4, compatible with `MmapWeights`).
pub fn export_q8_safetensors_bytes(
    tensors: &[ExportTensor],
    metadata: &BTreeMap<String, String>,
) -> Result<Vec<u8>, InferError> {
    let mut sorted: Vec<&ExportTensor> = tensors.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));

    let mut entries: Vec<PackedEntry> = Vec::with_capacity(sorted.len() * 3);
    for t in sorted {
        if t.shape.len() == 2 {
            let (rows, cols) = (t.shape[0], t.shape[1]);
            if is_f32_preserved_2d(&t.name) {
                entries.push(PackedEntry {
                    tier: 2,
                    name: t.name.clone(),
                    dtype: "F32",
                    shape: vec![rows, cols],
                    bytes: f32_slice_to_le_bytes(&t.data),
                });
            } else if is_embedding_lookup_table(&t.name) || !cols.is_multiple_of(Q8_BLOCK_SIZE) {
                let mut f16_bytes = Vec::with_capacity(t.data.len() * 2);
                for &v in &t.data {
                    f16_bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                }
                entries.push(PackedEntry {
                    tier: 3,
                    name: t.name.clone(),
                    dtype: "F16",
                    shape: vec![rows, cols],
                    bytes: f16_bytes,
                });
            } else {
                let (q8, scales, sums) = quantize_matrix_q8_0_ties_even(&t.data, rows, cols);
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
                for sm in sums {
                    sm_bytes.extend_from_slice(&sm.to_le_bytes());
                }

                entries.push(PackedEntry {
                    tier: q8_tier,
                    name: format!("{}.q8", t.name),
                    dtype: "I8",
                    shape: vec![rows, cols],
                    bytes: q8_bytes,
                });
                entries.push(PackedEntry {
                    tier: 3,
                    name: format!("{}.scale", t.name),
                    dtype: "F16",
                    shape: vec![rows, blocks],
                    bytes: sc_bytes,
                });
                entries.push(PackedEntry {
                    tier: 3,
                    name: format!("{}.sum", t.name),
                    dtype: "I16",
                    shape: vec![rows, blocks],
                    bytes: sm_bytes,
                });
            }
        } else {
            entries.push(PackedEntry {
                tier: 2,
                name: t.name.clone(),
                dtype: "F32",
                shape: t.shape.clone(),
                bytes: f32_slice_to_le_bytes(&t.data),
            });
        }
    }

    entries.sort_by(|a, b| a.tier.cmp(&b.tier).then_with(|| a.name.cmp(&b.name)));

    let mut meta_obj = Map::with_capacity(metadata.len() + 2);
    for (k, v) in metadata {
        meta_obj.insert(k.clone(), Value::String(v.clone()));
    }
    meta_obj
        .entry("format".to_string())
        .or_insert_with(|| Value::String("cerebro-infer-v1".to_string()));
    meta_obj
        .entry("precision".to_string())
        .or_insert_with(|| Value::String("q8_0".to_string()));

    serialize_aligned_safetensors(entries, meta_obj)
}

/// Serialize `tensors` + `metadata` as unquantized 64-byte-aligned `F32` `.safetensors` bytes.
pub fn export_f32_safetensors_bytes(
    tensors: &[ExportTensor],
    metadata: &BTreeMap<String, String>,
) -> Result<Vec<u8>, InferError> {
    let mut entries: Vec<PackedEntry> = tensors
        .iter()
        .map(|t| PackedEntry {
            tier: 2,
            name: t.name.clone(),
            dtype: "F32",
            shape: t.shape.clone(),
            bytes: f32_slice_to_le_bytes(&t.data),
        })
        .collect();
    entries.sort_by(|a, b| a.name.cmp(&b.name));

    let mut meta_obj = Map::with_capacity(metadata.len() + 2);
    for (k, v) in metadata {
        meta_obj.insert(k.clone(), Value::String(v.clone()));
    }
    meta_obj
        .entry("format".to_string())
        .or_insert_with(|| Value::String("cerebro-infer-v1".to_string()));
    meta_obj
        .entry("precision".to_string())
        .or_insert_with(|| Value::String("f32".to_string()));

    serialize_aligned_safetensors(entries, meta_obj)
}

/// Atomically write a 64-byte-aligned `.q8.safetensors` artifact to disk (`tmp -> sync_all -> rename`).
pub fn export_q8_safetensors_file(
    tensors: &[ExportTensor],
    metadata: &BTreeMap<String, String>,
    dst_path: impl AsRef<Path>,
) -> Result<(), InferError> {
    let bytes = export_q8_safetensors_bytes(tensors, metadata)?;
    atomic_write_bytes(dst_path.as_ref(), &bytes)
}

fn serialize_aligned_safetensors(
    entries: Vec<PackedEntry>,
    meta_obj: Map<String, Value>,
) -> Result<Vec<u8>, InferError> {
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

    let mut header_bytes =
        serde_json::to_vec(&Value::Object(header_map)).map_err(InferError::Json)?;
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

fn atomic_write_bytes(dst: &Path, bytes: &[u8]) -> Result<(), InferError> {
    if let Some(parent) = dst.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(InferError::Io)?;
        }
    }
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let tmp = dst.with_extension(format!("tmp.{pid}.{nanos}"));
    {
        let mut f = File::create(&tmp).map_err(InferError::Io)?;
        f.write_all(bytes).map_err(InferError::Io)?;
        f.sync_all().map_err(InferError::Io)?;
    }
    std::fs::rename(&tmp, dst).map_err(InferError::Io)?;
    Ok(())
}

#[inline]
fn f32_slice_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Deterministic 32-bit FNV-1a checksum matching `cerebro::jepa::codec::fnv1a_32`.
pub fn cjep_fnv1a_32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(16_777_619);
    }
    h
}

/// Locked 32-byte-header `CJEP` `arch_version = 4` Stiefel cross-modal bridge representation
/// matching `cerebro::jepa::procrustes::StiefelBridge` byte-for-byte.
#[derive(Debug, Clone, PartialEq)]
pub struct StiefelCjepV4 {
    pub out_dim: usize,
    pub in_dim: usize,
    pub flags: u32,
    pub heldout_cosine: f32,
    /// Row-major `[out_dim, in_dim]`.
    pub q_matrix: Vec<f32>,
    pub mean_in: Vec<f32>,
    pub mean_out: Vec<f32>,
}

impl StiefelCjepV4 {
    #[inline]
    pub fn is_centered(&self) -> bool {
        (self.flags & STIEFEL_FLAG_CENTERED) != 0
    }

    /// Project a single `in_dim` vector into the `out_dim` hub space (with optional centering + unit L2 norm).
    pub fn project_to_hub(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.in_dim);
        let centered = self.is_centered();
        let mut out = vec![0.0f32; self.out_dim];
        let mut norm_sq = 0.0f64;
        for r in 0..self.out_dim {
            let row = &self.q_matrix[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = if centered {
                self.mean_out[r] as f64
            } else {
                0.0
            };
            for c in 0..self.in_dim {
                let xc = if centered {
                    (x[c] - self.mean_in[c]) as f64
                } else {
                    x[c] as f64
                };
                acc += (row[c] as f64) * xc;
            }
            out[r] = acc as f32;
            norm_sq += acc * acc;
        }
        let inv = if norm_sq > 1e-24 {
            (1.0 / norm_sq.sqrt()) as f32
        } else {
            1.0
        };
        for v in &mut out {
            *v *= inv;
        }
        out
    }

    /// Serialize to locked 32-byte-header `CJEP v4` bytes.
    pub fn to_cjep_bytes(&self) -> Vec<u8> {
        let q_len = self.out_dim * self.in_dim;
        assert_eq!(self.q_matrix.len(), q_len);
        let params: Vec<f32> = if self.is_centered() {
            assert_eq!(self.mean_in.len(), self.in_dim);
            assert_eq!(self.mean_out.len(), self.out_dim);
            let mut v = Vec::with_capacity(q_len + self.in_dim + self.out_dim);
            v.extend_from_slice(&self.q_matrix);
            v.extend_from_slice(&self.mean_in);
            v.extend_from_slice(&self.mean_out);
            v
        } else {
            self.q_matrix.clone()
        };

        let cos_clamped = if self.heldout_cosine.is_finite() {
            self.heldout_cosine.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let payload = f32_slice_to_le_bytes(&params);
        let checksum = cjep_fnv1a_32(&payload);

        let mut out = Vec::with_capacity(CJEP_HEADER_BYTES + payload.len());
        out.extend_from_slice(&CJEP_MAGIC);
        out.extend_from_slice(&ARCH_VERSION_STIEFEL_BRIDGE.to_le_bytes());
        out.extend_from_slice(&(self.out_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.in_dim as u32).to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&cos_clamped.to_bits().to_le_bytes());
        out.extend_from_slice(&(params.len() as u32).to_le_bytes());
        out.extend_from_slice(&checksum.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    pub fn save_file(&self, dst_path: impl AsRef<Path>) -> Result<(), InferError> {
        let bytes = self.to_cjep_bytes();
        atomic_write_bytes(dst_path.as_ref(), &bytes)
    }

    /// Decode and checksum-verify a `CJEP` `arch_version = 4` Stiefel bridge blob.
    pub fn from_cjep_bytes(bytes: &[u8]) -> Result<Self, InferError> {
        if bytes.len() < CJEP_HEADER_BYTES || bytes[..4] != CJEP_MAGIC {
            return Err(InferError::InvalidConfig(
                "invalid CJEP v4 magic/header".into(),
            ));
        }
        let rd_u32 = |off: usize| -> u32 {
            let mut a = [0u8; 4];
            a.copy_from_slice(&bytes[off..off + 4]);
            u32::from_le_bytes(a)
        };
        let arch = rd_u32(4);
        if arch != ARCH_VERSION_STIEFEL_BRIDGE {
            return Err(InferError::InvalidConfig(format!(
                "unsupported CJEP arch_version {arch} (expected 4)"
            )));
        }
        let out_dim = rd_u32(8) as usize;
        let in_dim = rd_u32(12) as usize;
        let flags = rd_u32(16);
        let heldout_cosine = f32::from_bits(rd_u32(20)).clamp(-1.0, 1.0);
        let param_count = rd_u32(24) as usize;
        let expected_sum = rd_u32(28);
        let payload = &bytes[CJEP_HEADER_BYTES..];
        if payload.len() != param_count * 4 {
            return Err(InferError::ShapeMismatch(format!(
                "CJEP payload bytes {} != {}",
                payload.len(),
                param_count * 4
            )));
        }
        let actual_sum = cjep_fnv1a_32(payload);
        if actual_sum != expected_sum {
            return Err(InferError::InvalidConfig(format!(
                "CJEP checksum mismatch: {actual_sum:#010x} != {expected_sum:#010x}"
            )));
        }
        let params: Vec<f32> = payload
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let q_len = out_dim * in_dim;
        let centered = (flags & STIEFEL_FLAG_CENTERED) != 0;
        let expected_len = if centered {
            q_len + in_dim + out_dim
        } else {
            q_len
        };
        if params.len() != expected_len {
            return Err(InferError::ShapeMismatch(format!(
                "CJEP Stiefel param count {} != {expected_len}",
                params.len()
            )));
        }
        let q_matrix = params[..q_len].to_vec();
        let (mean_in, mean_out) = if centered {
            (
                params[q_len..q_len + in_dim].to_vec(),
                params[q_len + in_dim..].to_vec(),
            )
        } else {
            (vec![0.0; in_dim], vec![0.0; out_dim])
        };
        Ok(Self {
            out_dim,
            in_dim,
            flags,
            heldout_cosine,
            q_matrix,
            mean_in,
            mean_out,
        })
    }
}
