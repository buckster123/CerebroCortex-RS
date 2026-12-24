//! Column 4 (`Soma`): Pure-Rust `MtsJepaEncoder` (`RevIN` Reversible Instance Normalization +
//! Multi-Scale Fast/Slow Temporal Patching + `dim = 256, 4H x head_dim = 64, RMSNorm, SwiGLU`
//! Somatic Hardware/Robotics Sensor Column, `CHARTER.md` `D19`, `RFC-PLATONIC-02` §2.3, `Slice P3`).

use std::{collections::BTreeMap, path::Path, sync::Arc};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    arena::{ArenaPool, QuantizedInput, ScratchArena},
    gpu::WorkloadKind,
    kernels::{
        flash_attention_cpu, l2_normalize_inplace, linear_forward_for, matmul_q8_for,
        quantize_activations_q8, rms_norm, swiglu,
    },
    models::build_unit_rms_cls_plus_mean_patch,
    pack::{LinearWeightView, MmapWeights},
    InferError, Result,
};

pub const MTS_WINDOW_LEN: usize = 64;
/// `32`-aligned input token width (`64` floats = `2` `Q8_0` blocks):
/// - Fast patch token: `32` contiguous `RevIN` samples + `32` first-difference velocity samples (`64d`).
/// - Slow summary token: `32` 2x-downsampled `RevIN` envelope samples + `32` channel-id & `RevIN` scale anchors (`64d`).
pub const MTS_PATCH_DIM: usize = 64;
pub const MTS_TOKENS_PER_CHANNEL: usize = 3; // 2 fast (0..32, 32..64) + 1 slow global envelope

#[derive(Debug, Clone)]
pub struct ChannelVitals {
    pub name: String,
    pub mean: f32,
    pub std: f32,
    pub min: f32,
    pub max: f32,
    pub last: f32,
    pub tail_z_score: f32,
    pub slope: f32,
}

#[derive(Debug, Clone)]
pub struct MtsWindow {
    pub node_id: Option<String>,
    pub channels: Vec<(String, Vec<f32>)>,
    pub vitals: Vec<ChannelVitals>,
    pub peak_abs_z: f32,
}

impl MtsWindow {
    /// Parse somatic telemetry from `*.mts.json`, `*.vitals.json`, or line-oriented `.mts` text.
    pub fn parse_str(text: &str) -> Result<Self> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(InferError::InvalidConfig(
                "empty MTS telemetry payload".into(),
            ));
        }

        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            let val: Value = serde_json::from_str(trimmed)?;
            return Self::from_json_value(&val);
        }

        // Line-oriented `.mts` format (`channel_name: v1, v2, v3` or `node: pi5-htpc`).
        let mut node_id = None;
        let mut map: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        for line in trimmed.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some((k, rest)) = line.split_once(':') {
                let key = k.trim();
                if key.eq_ignore_ascii_case("node") || key.eq_ignore_ascii_case("node_id") {
                    node_id = Some(rest.trim().to_string());
                    continue;
                }
                let vals: Vec<f32> = rest
                    .split([',', ' ', '\t'])
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| s.parse::<f32>().ok())
                    .filter(|v| v.is_finite())
                    .collect();
                if !vals.is_empty() {
                    map.insert(key.to_string(), vals);
                }
            }
        }
        Self::from_channels(node_id, map.into_iter().collect())
    }

    pub fn from_json_value(val: &Value) -> Result<Self> {
        match val {
            Value::Object(obj) => {
                let node_id = obj
                    .get("node")
                    .or_else(|| obj.get("node_id"))
                    .or_else(|| obj.get("host"))
                    .and_then(Value::as_str)
                    .map(String::from);

                let ch_obj = obj
                    .get("channels")
                    .or_else(|| obj.get("metrics"))
                    .or_else(|| obj.get("series"))
                    .and_then(Value::as_object)
                    .unwrap_or(obj);

                let mut map: BTreeMap<String, Vec<f32>> = BTreeMap::new();
                for (k, v) in ch_obj {
                    if matches!(
                        k.as_str(),
                        "node" | "node_id" | "host" | "timestamp" | "notes"
                    ) {
                        continue;
                    }
                    if let Some(arr) = v.as_array() {
                        let series: Vec<f32> = arr
                            .iter()
                            .filter_map(Value::as_f64)
                            .map(|x| x as f32)
                            .filter(|x| x.is_finite())
                            .collect();
                        if !series.is_empty() {
                            map.insert(k.clone(), series);
                        }
                    } else if let Some(num) = v.as_f64() {
                        let f = num as f32;
                        if f.is_finite() {
                            map.insert(k.clone(), vec![f]);
                        }
                    }
                }
                Self::from_channels(node_id, map.into_iter().collect())
            }
            Value::Array(rows) => {
                let mut map: BTreeMap<String, Vec<f32>> = BTreeMap::new();
                let mut node_id = None;
                for row in rows {
                    if let Some(obj) = row.as_object() {
                        if node_id.is_none() {
                            node_id = obj
                                .get("node")
                                .or_else(|| obj.get("node_id"))
                                .and_then(Value::as_str)
                                .map(String::from);
                        }
                        for (k, v) in obj {
                            if let Some(num) = v.as_f64() {
                                let f = num as f32;
                                if f.is_finite() {
                                    map.entry(k.clone()).or_default().push(f);
                                }
                            }
                        }
                    }
                }
                Self::from_channels(node_id, map.into_iter().collect())
            }
            _ => Err(InferError::InvalidConfig(
                "MTS JSON must be an object of channel series or array of sample objects".into(),
            )),
        }
    }

    pub fn from_channels(
        node_id: Option<String>,
        channels: Vec<(String, Vec<f32>)>,
    ) -> Result<Self> {
        let valid: Vec<(String, Vec<f32>)> = channels
            .into_iter()
            .filter(|(name, vals)| !name.is_empty() && !vals.is_empty())
            .collect();
        if valid.is_empty() {
            return Err(InferError::InvalidConfig(
                "MTS window contains no numeric sensor channels".into(),
            ));
        }

        let mut vitals = Vec::with_capacity(valid.len());
        let mut peak_abs_z = 0.0f32;
        for (name, series) in &valid {
            let n = series.len() as f32;
            let mean = series.iter().sum::<f32>() / n;
            let var = series
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                / n;
            let std = var.sqrt();
            let mut min = f32::INFINITY;
            let mut max = f32::NEG_INFINITY;
            for &v in series {
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
            }
            let first = series[0];
            let last = *series.last().unwrap_or(&first);
            let slope = if series.len() > 1 {
                (last - first) / ((series.len() - 1) as f32)
            } else {
                0.0
            };
            let tail_z_score = if std > 1e-4 { (last - mean) / std } else { 0.0 };
            if tail_z_score.abs() > peak_abs_z {
                peak_abs_z = tail_z_score.abs();
            }
            vitals.push(ChannelVitals {
                name: name.clone(),
                mean,
                std,
                min,
                max,
                last,
                tail_z_score,
                slope,
            });
        }

        Ok(Self {
            node_id,
            channels: valid,
            vitals,
            peak_abs_z,
        })
    }

    /// Format a compact, human- and FTS5/BGE-searchable somatic vitals digest.
    pub fn format_summary(&self, source_label: &str) -> String {
        let host = self.node_id.as_deref().unwrap_or("local-node");
        let status = if self.peak_abs_z >= 2.5 {
            "HAZARD_SPIKE"
        } else if self.peak_abs_z >= 1.75 {
            "ELEVATED"
        } else {
            "NOMINAL"
        };
        let mut parts = Vec::with_capacity(self.vitals.len());
        for c in &self.vitals {
            parts.push(format!(
                "{}: mean={:.2} std={:.2} min={:.2} max={:.2} last={:.2} z={:+.2}",
                c.name, c.mean, c.std, c.min, c.max, c.last, c.tail_z_score
            ));
        }
        format!(
            "[Somatic Telemetry {status}] node={host} source={source_label} peak_z={:.2} | {}",
            self.peak_abs_z,
            parts.join(" | ")
        )
    }
}

/// Apply per-channel Reversible Instance Normalization (`RevIN`) and emit `[num_tokens * 64]`
/// fast + slow multi-scale patches (`3` `64d` tokens per channel, up to `max_channels`).
pub fn extract_revin_multiscale_patches(
    window: &MtsWindow,
    max_channels: usize,
) -> (Vec<f32>, usize) {
    let active_ch = window.channels.len().min(max_channels.max(1));
    let num_tokens = active_ch * MTS_TOKENS_PER_CHANNEL;
    let mut patches = Vec::with_capacity(num_tokens * MTS_PATCH_DIM);

    for (ch_idx, (_, raw_series)) in window.channels.iter().take(active_ch).enumerate() {
        let resampled = resample_series_64(raw_series);
        let mean = resampled.iter().sum::<f32>() / (MTS_WINDOW_LEN as f32);
        let var = resampled
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / (MTS_WINDOW_LEN as f32);
        let std = (var + 1e-5).sqrt();
        let inv_std = 1.0 / std;

        let mut revin = [0.0f32; MTS_WINDOW_LEN];
        for t in 0..MTS_WINDOW_LEN {
            revin[t] = (resampled[t] - mean) * inv_std;
        }

        // Token 0 & Token 1 (`fast` stride): 32 normalized samples + 32 first-difference velocities.
        for half in 0..2 {
            let base = half * 32;
            for i in 0..32 {
                patches.push(revin[base + i]);
            }
            for i in 0..32 {
                let idx = base + i;
                let prev = if idx > 0 { revin[idx - 1] } else { revin[0] };
                patches.push(revin[idx] - prev);
            }
        }

        // Token 2 (`slow` stride + RevIN affine statistics + deterministic channel Fourier positional ID).
        for i in 0..32 {
            patches.push(0.5 * (revin[2 * i] + revin[2 * i + 1]));
        }
        let mut meta_tail = [0.0f32; 32];
        meta_tail[0] = (mean / 100.0).tanh();
        meta_tail[1] = std.ln_1p().tanh();
        meta_tail[2] = (revin[MTS_WINDOW_LEN - 1] - revin[0]) * 0.25;
        let ch_f = (ch_idx + 1) as f32;
        for (k, slot) in meta_tail.iter_mut().enumerate().skip(3) {
            let freq = ((k - 2) as f32) * 0.35;
            *slot = if k % 2 == 0 {
                (ch_f * freq).sin() * 0.5
            } else {
                (ch_f * freq).cos() * 0.5
            };
        }
        patches.extend_from_slice(&meta_tail);
    }

    (patches, num_tokens)
}

fn resample_series_64(series: &[f32]) -> [f32; MTS_WINDOW_LEN] {
    let mut out = [0.0f32; MTS_WINDOW_LEN];
    if series.is_empty() {
        return out;
    }
    if series.len() == 1 {
        out.fill(series[0]);
        return out;
    }
    let last_idx = (series.len() - 1) as f32;
    for (i, dst) in out.iter_mut().enumerate() {
        let pos = (i as f32) * last_idx / ((MTS_WINDOW_LEN - 1) as f32);
        let i0 = (pos.floor() as usize).min(series.len() - 1);
        let i1 = (i0 + 1).min(series.len() - 1);
        let frac = pos - (i0 as f32);
        *dst = series[i0] * (1.0 - frac) + series[i1] * frac;
    }
    out
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MtsJepaConfig {
    #[serde(default = "default_mts_hidden")]
    pub hidden_dim: usize,
    #[serde(default = "default_mts_layers")]
    pub num_layers: usize,
    #[serde(default = "default_mts_heads")]
    pub num_heads: usize,
    #[serde(default = "default_mts_mlp")]
    pub mlp_dim: usize,
    #[serde(default = "default_mts_max_channels")]
    pub max_channels: usize,
    #[serde(default = "default_mts_eps")]
    pub rms_norm_eps: f32,
}

const fn default_mts_hidden() -> usize {
    256
}
const fn default_mts_layers() -> usize {
    4
}
const fn default_mts_heads() -> usize {
    4
}
const fn default_mts_mlp() -> usize {
    768
}
const fn default_mts_max_channels() -> usize {
    16
}
const fn default_mts_eps() -> f32 {
    1e-6
}

impl Default for MtsJepaConfig {
    fn default() -> Self {
        Self {
            hidden_dim: 256,
            num_layers: 4,
            num_heads: 4,
            mlp_dim: 768,
            max_channels: 16,
            rms_norm_eps: 1e-6,
        }
    }
}

impl MtsJepaConfig {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice(bytes)?)
    }

    pub fn from_weights_metadata(weights: &MmapWeights) -> Option<Self> {
        let meta = weights.metadata();
        if meta.get("cerebro_arch").map(String::as_str) != Some("mts_jepa")
            && !meta.contains_key("mts_hidden_dim")
        {
            return None;
        }
        let parse_u = |k: &str, def: usize| -> usize {
            meta.get(k)
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(def)
        };
        let hidden_dim = parse_u("mts_hidden_dim", parse_u("hidden_dim", 256));
        Some(Self {
            hidden_dim,
            num_layers: parse_u("num_layers", 4),
            num_heads: parse_u("num_heads", (hidden_dim / 64).max(1)),
            mlp_dim: parse_u("mlp_dim", hidden_dim * 3),
            max_channels: parse_u("max_channels", 16),
            rms_norm_eps: 1e-6,
        })
    }

    pub fn validate(&self) -> Result<()> {
        if self.hidden_dim == 0
            || self.num_layers == 0
            || self.num_heads == 0
            || self.max_channels == 0
        {
            return Err(InferError::InvalidConfig(
                "MtsJepaConfig dimensions must be > 0".into(),
            ));
        }
        let hd = self.hidden_dim / self.num_heads;
        if !self.hidden_dim.is_multiple_of(self.num_heads) || (hd != 64 && hd != 32) {
            return Err(InferError::InvalidConfig(format!(
                "MTS-JEPA head_dim must be 32 or 64 (hidden={}, heads={})",
                self.hidden_dim, self.num_heads
            )));
        }
        if !self.hidden_dim.is_multiple_of(32) || !self.mlp_dim.is_multiple_of(32) {
            return Err(InferError::InvalidConfig(
                "MTS-JEPA hidden_dim and mlp_dim must be multiples of 32".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub const fn max_tokens(&self) -> usize {
        self.max_channels * MTS_TOKENS_PER_CHANNEL
    }
}

#[derive(Debug, Clone)]
pub struct MtsJepaOutput {
    /// L2-normalized `hidden_dim` (`256d`) `[CLS]` representation for $Q_{\text{soma}} \in \mathbb{R}^{384 \times 256}$ (`RFC-PLATONIC-02` §2.3).
    pub cls_256: Vec<f32>,
    /// L2-normalized `2 * hidden_dim` (`512d`) independent unit-RMS `[CLS ; mean_patch]` representation.
    pub cls_plus_mean: Vec<f32>,
    pub num_tokens: usize,
}

struct MtsBlockMeta {
    attn_norm_w: Vec<f32>,
    q_key: String,
    k_key: String,
    v_key: String,
    o_key: String,
    mlp_norm_w: Vec<f32>,
    gate_key: String,
    up_key: String,
    down_key: String,
}

struct MtsInner {
    cfg: MtsJepaConfig,
    weights: MmapWeights,
    arenas: ArenaPool,
    cls_token: Vec<f32>,
    pos_key: String,
    patch_in_key: String,
    blocks: Vec<MtsBlockMeta>,
    final_norm_w: Vec<f32>,
}

/// Thread-safe pure-Rust `MTS-JEPA` somatic sensor encoder (`dim = 256, 4H x 64d, RMSNorm, SwiGLU`).
#[derive(Clone)]
pub struct MtsJepaEncoder {
    inner: Arc<MtsInner>,
}

impl MtsJepaEncoder {
    pub fn new(weights: MmapWeights, cfg: MtsJepaConfig) -> Result<Self> {
        cfg.validate()?;
        let h = cfg.hidden_dim;
        let inter = cfg.mlp_dim;
        let max_seq = cfg.max_tokens() + 1;

        let cls_token = load_vec_checked(&weights, "cls_token", h)?;
        let pos_key = "pos_embed".to_string();
        let (pos_rows, pos_cols) = weights.embedding_shape(&pos_key)?;
        if pos_rows < max_seq || pos_cols != h {
            return Err(InferError::ShapeMismatch(format!(
                "MTS-JEPA pos_embed: expected >=[{max_seq}, {h}], got [{pos_rows}, {pos_cols}]"
            )));
        }
        let patch_in_key = "patch_embed.weight".to_string();
        check_linear(&weights, &patch_in_key, h, MTS_PATCH_DIM)?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let p = format!("blocks.{l}");
            let attn_norm_w = load_vec_checked(&weights, &format!("{p}.attn_norm.weight"), h)?;
            let q_key = format!("{p}.attn.q_proj.weight");
            let k_key = format!("{p}.attn.k_proj.weight");
            let v_key = format!("{p}.attn.v_proj.weight");
            let o_key = format!("{p}.attn.o_proj.weight");
            for k_name in [&q_key, &k_key, &v_key, &o_key] {
                check_linear(&weights, k_name, h, h)?;
            }
            let mlp_norm_w = load_vec_checked(&weights, &format!("{p}.mlp_norm.weight"), h)?;
            let gate_key = format!("{p}.mlp.gate_proj.weight");
            let up_key = format!("{p}.mlp.up_proj.weight");
            let down_key = format!("{p}.mlp.down_proj.weight");
            check_linear(&weights, &gate_key, inter, h)?;
            check_linear(&weights, &up_key, inter, h)?;
            check_linear(&weights, &down_key, h, inter)?;

            blocks.push(MtsBlockMeta {
                attn_norm_w,
                q_key,
                k_key,
                v_key,
                o_key,
                mlp_norm_w,
                gate_key,
                up_key,
                down_key,
            });
        }
        let final_norm_w = load_vec_checked(&weights, "final_norm.weight", h)?;

        Ok(Self {
            inner: Arc::new(MtsInner {
                cfg,
                weights,
                arenas: ArenaPool::new(),
                cls_token,
                pos_key,
                patch_in_key,
                blocks,
                final_norm_w,
            }),
        })
    }

    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let d = dir.as_ref();
        let weights_path = if d.join("model.q8.safetensors").is_file() {
            d.join("model.q8.safetensors")
        } else {
            d.join("model.safetensors")
        };
        let weights = MmapWeights::open(weights_path)?;
        let cfg = if d.join("config.json").is_file() {
            MtsJepaConfig::from_json_bytes(&std::fs::read(d.join("config.json"))?)?
        } else {
            MtsJepaConfig::from_weights_metadata(&weights).unwrap_or_default()
        };
        Self::new(weights, cfg)
    }

    #[inline]
    pub fn config(&self) -> &MtsJepaConfig {
        &self.inner.cfg
    }

    pub fn encode_window(&self, window: &MtsWindow) -> Result<MtsJepaOutput> {
        let (patches, num_tokens) =
            extract_revin_multiscale_patches(window, self.inner.cfg.max_channels);
        self.encode_patches(&patches, num_tokens)
    }

    pub fn encode_patches(&self, patches: &[f32], num_tokens: usize) -> Result<MtsJepaOutput> {
        let inner = &*self.inner;
        let cfg = &inner.cfg;
        let max_tok = cfg.max_tokens();
        if num_tokens == 0 || num_tokens > max_tok {
            return Err(InferError::InvalidConfig(format!(
                "MTS-JEPA num_tokens {num_tokens} outside 1..={max_tok}"
            )));
        }
        if patches.len() != num_tokens * MTS_PATCH_DIM {
            return Err(InferError::ShapeMismatch(format!(
                "MTS-JEPA patches expected {}, got {}",
                num_tokens * MTS_PATCH_DIM,
                patches.len()
            )));
        }

        let h = cfg.hidden_dim;
        let inter = cfg.mlp_dim;
        let seq_len = num_tokens + 1;
        let head_dim = h / cfg.num_heads;
        let eps = cfg.rms_norm_eps;

        let mut arena = inner.arenas.acquire();
        let sh = seq_len * h;
        let si = seq_len * inter;
        arena.hidden_a.resize(sh, 0.0);
        arena.hidden_b.resize(sh, 0.0);
        arena.qkv_buf.resize(sh * 3, 0.0);
        arena.attn_out.resize(sh, 0.0);
        arena.mlp_buf.resize(si * 3, 0.0);
        arena.norm_buf.resize(h, 0.0);

        let MtsArenaSlices {
            hidden_a,
            hidden_b,
            qkv_buf,
            attn_out,
            mlp_buf,
            norm_buf,
            q_in,
        } = split_mts_arena(&mut arena, sh, si, h);

        hidden_a[..h].copy_from_slice(&inner.cls_token);
        let pw = inner
            .weights
            .linear_weight(&[inner.patch_in_key.as_str()])?;
        linear_forward_for(
            WorkloadKind::VisionViT,
            patches,
            num_tokens,
            MTS_PATCH_DIM,
            pw,
            None,
            q_in,
            &mut hidden_a[h..sh],
        );

        for pos in 0..seq_len {
            inner
                .weights
                .copy_embedding_row(&inner.pos_key, pos, norm_buf)?;
            let dst = &mut hidden_a[pos * h..(pos + 1) * h];
            for d in 0..h {
                dst[d] += norm_buf[d];
            }
        }

        for blk in &inner.blocks {
            rms_norm(hidden_a, h, &blk.attn_norm_w, eps, hidden_b);
            let q_w = inner.weights.linear_weight(&[blk.q_key.as_str()])?;
            let k_w = inner.weights.linear_weight(&[blk.k_key.as_str()])?;
            let v_w = inner.weights.linear_weight(&[blk.v_key.as_str()])?;
            let (q_slice, kv_rest) = qkv_buf.split_at_mut(sh);
            let (k_slice, v_slice) = kv_rest.split_at_mut(sh);

            if let (LinearWeightView::Q8(qw), LinearWeightView::Q8(kw), LinearWeightView::Q8(vw)) =
                (q_w, k_w, v_w)
            {
                quantize_activations_q8(hidden_b, seq_len, h, q_in);
                matmul_q8_for(WorkloadKind::VisionViT, q_in, &qw, None, q_slice);
                matmul_q8_for(WorkloadKind::VisionViT, q_in, &kw, None, k_slice);
                matmul_q8_for(WorkloadKind::VisionViT, q_in, &vw, None, v_slice);
            } else {
                linear_forward_for(
                    WorkloadKind::VisionViT,
                    hidden_b,
                    seq_len,
                    h,
                    q_w,
                    None,
                    q_in,
                    q_slice,
                );
                linear_forward_for(
                    WorkloadKind::VisionViT,
                    hidden_b,
                    seq_len,
                    h,
                    k_w,
                    None,
                    q_in,
                    k_slice,
                );
                linear_forward_for(
                    WorkloadKind::VisionViT,
                    hidden_b,
                    seq_len,
                    h,
                    v_w,
                    None,
                    q_in,
                    v_slice,
                );
            }

            if head_dim == 64 {
                flash_attention_cpu::<64>(
                    q_slice,
                    k_slice,
                    v_slice,
                    seq_len,
                    cfg.num_heads,
                    seq_len,
                    false,
                    attn_out,
                );
            } else {
                flash_attention_cpu::<32>(
                    q_slice,
                    k_slice,
                    v_slice,
                    seq_len,
                    cfg.num_heads,
                    seq_len,
                    false,
                    attn_out,
                );
            }

            let o_w = inner.weights.linear_weight(&[blk.o_key.as_str()])?;
            linear_forward_for(
                WorkloadKind::VisionViT,
                attn_out,
                seq_len,
                h,
                o_w,
                None,
                q_in,
                hidden_b,
            );
            for i in 0..sh {
                hidden_a[i] += hidden_b[i];
            }

            rms_norm(hidden_a, h, &blk.mlp_norm_w, eps, hidden_b);
            let gate_w = inner.weights.linear_weight(&[blk.gate_key.as_str()])?;
            let up_w = inner.weights.linear_weight(&[blk.up_key.as_str()])?;
            let down_w = inner.weights.linear_weight(&[blk.down_key.as_str()])?;
            let (gate_buf, rest) = mlp_buf.split_at_mut(si);
            let (up_buf, swiglu_buf) = rest.split_at_mut(si);

            if let (LinearWeightView::Q8(gw), LinearWeightView::Q8(uw)) = (gate_w, up_w) {
                quantize_activations_q8(hidden_b, seq_len, h, q_in);
                matmul_q8_for(WorkloadKind::VisionViT, q_in, &gw, None, gate_buf);
                matmul_q8_for(WorkloadKind::VisionViT, q_in, &uw, None, up_buf);
            } else {
                linear_forward_for(
                    WorkloadKind::VisionViT,
                    hidden_b,
                    seq_len,
                    h,
                    gate_w,
                    None,
                    q_in,
                    gate_buf,
                );
                linear_forward_for(
                    WorkloadKind::VisionViT,
                    hidden_b,
                    seq_len,
                    h,
                    up_w,
                    None,
                    q_in,
                    up_buf,
                );
            }

            swiglu(gate_buf, up_buf, swiglu_buf);
            linear_forward_for(
                WorkloadKind::VisionViT,
                swiglu_buf,
                seq_len,
                inter,
                down_w,
                None,
                q_in,
                hidden_b,
            );
            for i in 0..sh {
                hidden_a[i] += hidden_b[i];
            }
        }

        rms_norm(&hidden_a[..h], h, &inner.final_norm_w, eps, norm_buf);
        let cls_plus_mean =
            build_unit_rms_cls_plus_mean_patch(norm_buf, &hidden_a[h..sh], num_tokens, h);
        let mut cls_256 = norm_buf.to_vec();
        l2_normalize_inplace(&mut cls_256);

        Ok(MtsJepaOutput {
            cls_256,
            cls_plus_mean,
            num_tokens,
        })
    }
}

struct MtsArenaSlices<'a> {
    hidden_a: &'a mut [f32],
    hidden_b: &'a mut [f32],
    qkv_buf: &'a mut [f32],
    attn_out: &'a mut [f32],
    mlp_buf: &'a mut [f32],
    norm_buf: &'a mut [f32],
    q_in: &'a mut QuantizedInput,
}

fn split_mts_arena(arena: &mut ScratchArena, sh: usize, si: usize, h: usize) -> MtsArenaSlices<'_> {
    MtsArenaSlices {
        hidden_a: &mut arena.hidden_a[..sh],
        hidden_b: &mut arena.hidden_b[..sh],
        qkv_buf: &mut arena.qkv_buf[..sh * 3],
        attn_out: &mut arena.attn_out[..sh],
        mlp_buf: &mut arena.mlp_buf[..si * 3],
        norm_buf: &mut arena.norm_buf[..h],
        q_in: &mut arena.q_in,
    }
}

fn check_linear(weights: &MmapWeights, key: &str, out_dim: usize, in_dim: usize) -> Result<()> {
    let (got_out, got_in) = weights.linear_weight(&[key])?.dims();
    if got_out != out_dim || got_in != in_dim {
        return Err(InferError::ShapeMismatch(format!(
            "{key}: expected [{out_dim}, {in_dim}], got [{got_out}, {got_in}]"
        )));
    }
    Ok(())
}

fn load_vec_checked(weights: &MmapWeights, key: &str, expected_len: usize) -> Result<Vec<f32>> {
    let v = weights.load_f32_vec(&[key])?;
    if v.len() != expected_len {
        return Err(InferError::ShapeMismatch(format!(
            "{key}: expected len {expected_len}, got {}",
            v.len()
        )));
    }
    Ok(v)
}
