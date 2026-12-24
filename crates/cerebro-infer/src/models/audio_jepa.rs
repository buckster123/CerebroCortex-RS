//! Column 3 (`Auditus`): Pure-Rust `AudioJepaEncoder` (`16 kHz` WAV $\to$ 512-pt Hann FFT $\to$
//! `128`-bin Log-Mel Spectrogram $\to$ `16x16` `[N_patches, 256]` ViT blocks $\to$ unit-RMS
//! `[CLS ; mean_patch]`, `CHARTER.md` `D19`, `RFC-PLATONIC-02` §2.2, `Slice P3`).
//!
//! Zero external DSP/audio crates (`D7`):
//! - RIFF/WAVE decoder supporting 8/16/24/32-bit PCM & 32-bit IEEE float, channel downmix, and
//!   linear resampling to `16_000 Hz`.
//! - Iterative in-place radix-2 Cooley–Tukey `512`-point FFT (`400`-sample `25 ms` Hann window,
//!   `160`-sample `10 ms` hop) + `128`-bin triangular Mel filterbank (`20..8000 Hz`).
//! - Non-overlapping `16 x 16` log-mel patch gather (`patch_dim = 256 = 8 x 32` — `64B`-aligned
//!   for `Separated Q8_0`) feeding `HEAD_DIM = 64` Pre-`RMSNorm` `SwiGLU` transformer blocks.

use std::{path::Path, sync::Arc};

use serde::{Deserialize, Serialize};

use crate::{
    arena::{ArenaPool, QuantizedInput, ScratchArena},
    gpu::WorkloadKind,
    kernels::{
        flash_attention_cpu, linear_forward_for, matmul_q8_for, quantize_activations_q8, rms_norm,
        swiglu,
    },
    models::build_unit_rms_cls_plus_mean_patch,
    pack::{LinearWeightView, MmapWeights},
    InferError, Result,
};

pub const AUDIO_SAMPLE_RATE: u32 = 16_000;
pub const AUDIO_WIN_SAMPLES: usize = 400; // 25 ms @ 16 kHz
pub const AUDIO_HOP_SAMPLES: usize = 160; // 10 ms @ 16 kHz
pub const AUDIO_FFT_SIZE: usize = 512;
pub const AUDIO_MEL_BINS: usize = 128;
pub const AUDIO_TILE_FREQ: usize = 16;
pub const AUDIO_TILE_TIME: usize = 16;
pub const AUDIO_PATCH_DIM: usize = AUDIO_TILE_FREQ * AUDIO_TILE_TIME; // 256

/// Decoded mono `16 kHz` audio waveform + acoustic summary statistics.
#[derive(Debug, Clone)]
pub struct DecodedAudio {
    pub samples_16khz: Vec<f32>,
    pub orig_sample_rate: u32,
    pub orig_channels: u16,
    pub duration_secs: f32,
    pub rms_dbfs: f32,
    pub peak_dbfs: f32,
    pub zero_crossing_rate: f32,
    pub dominant_freq_hz: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AudioJepaConfig {
    #[serde(default = "default_audio_hidden")]
    pub hidden_dim: usize,
    #[serde(default = "default_audio_layers")]
    pub num_layers: usize,
    #[serde(default = "default_audio_heads")]
    pub num_heads: usize,
    #[serde(default = "default_audio_mlp")]
    pub mlp_dim: usize,
    #[serde(default = "default_audio_max_patches")]
    pub max_patches: usize,
    #[serde(default = "default_audio_eps")]
    pub rms_norm_eps: f32,
}

const fn default_audio_hidden() -> usize {
    256
}
const fn default_audio_layers() -> usize {
    4
}
const fn default_audio_heads() -> usize {
    4
}
const fn default_audio_mlp() -> usize {
    768
}
const fn default_audio_max_patches() -> usize {
    256
}
const fn default_audio_eps() -> f32 {
    1e-6
}

impl Default for AudioJepaConfig {
    fn default() -> Self {
        Self {
            hidden_dim: 256,
            num_layers: 4,
            num_heads: 4,
            mlp_dim: 768,
            max_patches: 256,
            rms_norm_eps: 1e-6,
        }
    }
}

impl AudioJepaConfig {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        Ok(serde_json::from_slice(bytes)?)
    }

    pub fn from_weights_metadata(weights: &MmapWeights) -> Option<Self> {
        let meta = weights.metadata();
        if meta.get("cerebro_arch").map(String::as_str) != Some("audio_jepa")
            && !meta.contains_key("audio_hidden_dim")
        {
            return None;
        }
        let parse_u = |k: &str, def: usize| -> usize {
            meta.get(k)
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(def)
        };
        let hidden_dim = parse_u("audio_hidden_dim", parse_u("hidden_dim", 256));
        let num_heads = parse_u("num_heads", (hidden_dim / 64).max(1));
        Some(Self {
            hidden_dim,
            num_layers: parse_u("num_layers", 4),
            num_heads,
            mlp_dim: parse_u("mlp_dim", hidden_dim * 3),
            max_patches: parse_u("max_patches", 256),
            rms_norm_eps: meta
                .get("rms_norm_eps")
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(1e-6),
        })
    }

    pub fn validate(&self) -> Result<()> {
        if self.hidden_dim == 0
            || self.num_layers == 0
            || self.num_heads == 0
            || self.max_patches == 0
        {
            return Err(InferError::InvalidConfig(
                "AudioJepaConfig dimensions must be > 0".into(),
            ));
        }
        let hd = self.hidden_dim / self.num_heads;
        if !self.hidden_dim.is_multiple_of(self.num_heads) || (hd != 64 && hd != 32) {
            return Err(InferError::InvalidConfig(format!(
                "Audio-JEPA head_dim must be 32 or 64 (hidden={}, heads={})",
                self.hidden_dim, self.num_heads
            )));
        }
        if !self.hidden_dim.is_multiple_of(32) || !self.mlp_dim.is_multiple_of(32) {
            return Err(InferError::InvalidConfig(
                "Audio-JEPA hidden_dim and mlp_dim must be multiples of 32".into(),
            ));
        }
        Ok(())
    }

    /// Output dimension of unit-RMS `[CLS ; mean_patch]` (`2 * hidden_dim`, e.g. `512d`).
    #[inline]
    pub const fn output_dim(&self) -> usize {
        self.hidden_dim * 2
    }
}

#[derive(Debug, Clone)]
pub struct AudioJepaOutput {
    /// Unit-RMS `[CLS ; mean_patch]` L2-normalized vector (`2 * hidden_dim`, default `512d`).
    pub cls_plus_mean: Vec<f32>,
    /// Number of `16 x 16` spectrogram patches processed.
    pub num_patches: usize,
    pub acoustic: DecodedAudio,
}

struct AudioBlockMeta {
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

struct AudioInner {
    cfg: AudioJepaConfig,
    weights: MmapWeights,
    arenas: ArenaPool,
    cls_token: Vec<f32>,
    pos_key: String,
    patch_in_key: String,
    blocks: Vec<AudioBlockMeta>,
    final_norm_w: Vec<f32>,
}

/// Thread-safe pure-Rust `Audio-JEPA` spectrogram ViT encoder (`Clone` via `Arc`).
#[derive(Clone)]
pub struct AudioJepaEncoder {
    inner: Arc<AudioInner>,
}

impl AudioJepaEncoder {
    pub fn new(weights: MmapWeights, cfg: AudioJepaConfig) -> Result<Self> {
        cfg.validate()?;
        let h = cfg.hidden_dim;
        let inter = cfg.mlp_dim;
        let max_seq = cfg.max_patches + 1;

        let cls_token = load_vec_checked(&weights, "cls_token", h)?;
        let pos_key = "pos_embed".to_string();
        let (pos_rows, pos_cols) = weights.embedding_shape(&pos_key)?;
        if pos_rows < max_seq || pos_cols != h {
            return Err(InferError::ShapeMismatch(format!(
                "Audio-JEPA pos_embed: expected >=[{max_seq}, {h}], got [{pos_rows}, {pos_cols}]"
            )));
        }
        let patch_in_key = "patch_embed.weight".to_string();
        check_linear(&weights, &patch_in_key, h, AUDIO_PATCH_DIM)?;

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

            blocks.push(AudioBlockMeta {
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
            inner: Arc::new(AudioInner {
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
            AudioJepaConfig::from_json_bytes(&std::fs::read(d.join("config.json"))?)?
        } else {
            AudioJepaConfig::from_weights_metadata(&weights).unwrap_or_default()
        };
        Self::new(weights, cfg)
    }

    #[inline]
    pub fn config(&self) -> &AudioJepaConfig {
        &self.inner.cfg
    }

    #[inline]
    pub fn output_dim(&self) -> usize {
        self.inner.cfg.output_dim()
    }

    /// Decode `.wav` bytes, extract `128`-bin log-mel `16x16` patches, and run the `Audio-JEPA` ViT.
    pub fn encode_wav_bytes(&self, wav_bytes: &[u8]) -> Result<AudioJepaOutput> {
        let decoded = decode_wav_mono_16khz(wav_bytes)?;
        let (patches, num_patches) =
            compute_log_mel_patches_16x16(&decoded.samples_16khz, self.inner.cfg.max_patches);
        let cls_plus_mean = self.encode_patches(&patches, num_patches)?;
        Ok(AudioJepaOutput {
            cls_plus_mean,
            num_patches,
            acoustic: decoded,
        })
    }

    /// Encode pre-extracted `[num_patches * 256]` spectrogram patches into unit-RMS `[CLS ; mean_patch]`.
    pub fn encode_patches(&self, patches: &[f32], num_patches: usize) -> Result<Vec<f32>> {
        let inner = &*self.inner;
        let cfg = &inner.cfg;
        if num_patches == 0 || num_patches > cfg.max_patches {
            return Err(InferError::InvalidConfig(format!(
                "Audio-JEPA num_patches {num_patches} outside 1..={}",
                cfg.max_patches
            )));
        }
        if patches.len() != num_patches * AUDIO_PATCH_DIM {
            return Err(InferError::ShapeMismatch(format!(
                "Audio-JEPA patches expected {}, got {}",
                num_patches * AUDIO_PATCH_DIM,
                patches.len()
            )));
        }

        let h = cfg.hidden_dim;
        let inter = cfg.mlp_dim;
        let seq_len = num_patches + 1;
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

        let AudioArenaSlices {
            hidden_a,
            hidden_b,
            qkv_buf,
            attn_out,
            mlp_buf,
            norm_buf,
            q_in,
        } = split_audio_arena(&mut arena, sh, si, h);

        hidden_a[..h].copy_from_slice(&inner.cls_token);
        let pw = inner
            .weights
            .linear_weight(&[inner.patch_in_key.as_str()])?;
        linear_forward_for(
            WorkloadKind::VisionViT,
            patches,
            num_patches,
            AUDIO_PATCH_DIM,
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
        Ok(build_unit_rms_cls_plus_mean_patch(
            norm_buf,
            &hidden_a[h..sh],
            num_patches,
            h,
        ))
    }
}

/// Decode RIFF/WAVE bytes (`8/16/24/32-bit PCM` or `32-bit IEEE float`), downmix to mono,
/// resample to `16_000 Hz`, and compute acoustic summary descriptors.
pub fn decode_wav_mono_16khz(bytes: &[u8]) -> Result<DecodedAudio> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(InferError::InvalidConfig(
            "invalid WAV header (expected RIFF/WAVE)".into(),
        ));
    }

    let mut pos = 12usize;
    let mut audio_format = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(chunk_len).min(bytes.len());

        if chunk_id == b"fmt " && body_end - body_start >= 16 {
            let b = &bytes[body_start..body_end];
            audio_format = u16::from_le_bytes([b[0], b[1]]);
            channels = u16::from_le_bytes([b[2], b[3]]);
            sample_rate = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            bits_per_sample = u16::from_le_bytes([b[14], b[15]]);
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[body_start..body_end]);
            break;
        }
        // RIFF chunks pad to even byte boundaries.
        pos = body_end.saturating_add(chunk_len & 1);
    }

    let raw = data_slice
        .ok_or_else(|| InferError::InvalidConfig("WAV file missing `data` chunk".into()))?;
    if channels == 0 || sample_rate == 0 {
        return Err(InferError::InvalidConfig(
            "WAV `fmt ` chunk missing channels or sample_rate".into(),
        ));
    }
    let ch = channels as usize;
    let bytes_per_sample = (bits_per_sample as usize) / 8;
    if bytes_per_sample == 0
        || !matches!(
            (audio_format, bits_per_sample),
            (1, 8 | 16 | 24 | 32) | (3, 32)
        )
    {
        return Err(InferError::InvalidConfig(format!(
            "unsupported WAV format={audio_format} bits={bits_per_sample} (supported: 8/16/24/32-bit PCM & 32-bit float)"
        )));
    }

    let frame_bytes = ch * bytes_per_sample;
    let num_frames = raw.len() / frame_bytes;
    if num_frames == 0 {
        return Err(InferError::InvalidConfig(
            "WAV audio contains 0 samples".into(),
        ));
    }

    let inv_ch = 1.0f32 / (ch as f32);
    let mut mono = Vec::with_capacity(num_frames);
    for f in 0..num_frames {
        let f_base = f * frame_bytes;
        let mut sum = 0.0f32;
        for c in 0..ch {
            let off = f_base + c * bytes_per_sample;
            let sample = match (audio_format, bits_per_sample) {
                (1, 8) => ((raw[off] as f32) - 128.0) / 128.0,
                (1, 16) => (i16::from_le_bytes([raw[off], raw[off + 1]]) as f32) / 32768.0,
                (1, 24) => {
                    let sign = if (raw[off + 2] & 0x80) != 0 {
                        0xFF
                    } else {
                        0x00
                    };
                    let v = i32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], sign]);
                    (v as f32) / 8_388_608.0
                }
                (1, 32) => {
                    let v =
                        i32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                    (v as f32) / 2_147_483_648.0
                }
                (3, 32) => {
                    let v =
                        f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                    if v.is_finite() {
                        v.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    }
                }
                _ => 0.0,
            };
            sum += sample;
        }
        mono.push((sum * inv_ch).clamp(-1.0, 1.0));
    }

    let duration_secs = (num_frames as f32) / (sample_rate as f32);
    let samples_16khz = if sample_rate == AUDIO_SAMPLE_RATE {
        mono
    } else {
        let out_len = (((num_frames as u64) * (AUDIO_SAMPLE_RATE as u64)) / (sample_rate as u64))
            .max(1) as usize;
        let ratio = (sample_rate as f64) / (AUDIO_SAMPLE_RATE as f64);
        let mut resampled = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let src_pos = (i as f64) * ratio;
            let i0 = (src_pos.floor() as usize).min(num_frames - 1);
            let i1 = (i0 + 1).min(num_frames - 1);
            let frac = (src_pos - (i0 as f64)) as f32;
            resampled.push(mono[i0] * (1.0 - frac) + mono[i1] * frac);
        }
        resampled
    };

    let n16 = samples_16khz.len().max(1);
    let mut sq_sum = 0.0f64;
    let mut peak = 0.0f32;
    let mut zc = 0usize;
    for (idx, &s) in samples_16khz.iter().enumerate() {
        sq_sum += (s as f64) * (s as f64);
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        if idx > 0 && ((samples_16khz[idx - 1] >= 0.0) != (s >= 0.0)) {
            zc += 1;
        }
    }
    let rms = ((sq_sum / (n16 as f64)).sqrt() as f32).max(1e-6);
    let rms_dbfs = 20.0 * rms.log10();
    let peak_dbfs = 20.0 * peak.max(1e-6).log10();
    let zero_crossing_rate = (zc as f32) / (n16 as f32);
    let dominant_freq_hz = estimate_dominant_freq_16khz(&samples_16khz);

    Ok(DecodedAudio {
        samples_16khz,
        orig_sample_rate: sample_rate,
        orig_channels: channels,
        duration_secs,
        rms_dbfs,
        peak_dbfs,
        zero_crossing_rate,
        dominant_freq_hz,
    })
}

/// Extract `128`-bin log-mel spectrogram and gather non-overlapping `16 x 16` (`256d`) tiles
/// (`[num_patches * 256]`, `1 <= num_patches <= max_patches`).
pub fn compute_log_mel_patches_16x16(
    samples_16khz: &[f32],
    max_patches: usize,
) -> (Vec<f32>, usize) {
    let freq_tiles = AUDIO_MEL_BINS / AUDIO_TILE_FREQ; // 8
    let max_time_tiles = (max_patches.max(freq_tiles) / freq_tiles).max(1);
    let max_frames = max_time_tiles * AUDIO_TILE_TIME;

    // Periodic Hann window (`win_len = 400`).
    let mut hann = [0.0f32; AUDIO_WIN_SAMPLES];
    let tau = std::f32::consts::TAU;
    for (n, w) in hann.iter_mut().enumerate() {
        *w = 0.5 * (1.0 - (tau * (n as f32) / (AUDIO_WIN_SAMPLES as f32)).cos());
    }

    let raw_frames = if samples_16khz.len() <= AUDIO_WIN_SAMPLES {
        1usize
    } else {
        1 + (samples_16khz.len() - AUDIO_WIN_SAMPLES) / AUDIO_HOP_SAMPLES
    }
    .min(max_frames);
    let padded_frames = raw_frames.div_ceil(AUDIO_TILE_TIME) * AUDIO_TILE_TIME;

    let filterbank = build_mel_filterbank_128();
    let n_bins = AUDIO_FFT_SIZE / 2 + 1; // 257

    let mut mel_spec = vec![-10.0f32; AUDIO_MEL_BINS * padded_frames];
    let mut re = [0.0f32; AUDIO_FFT_SIZE];
    let mut im = [0.0f32; AUDIO_FFT_SIZE];
    let mut power = [0.0f32; AUDIO_FFT_SIZE / 2 + 1];

    for t in 0..raw_frames {
        re.fill(0.0);
        im.fill(0.0);
        let start = t * AUDIO_HOP_SAMPLES;
        let avail = samples_16khz
            .len()
            .saturating_sub(start)
            .min(AUDIO_WIN_SAMPLES);
        for i in 0..avail {
            re[i] = samples_16khz[start + i] * hann[i];
        }
        fft_radix2_512_inplace(&mut re, &mut im);
        for k in 0..n_bins {
            power[k] = re[k] * re[k] + im[k] * im[k];
        }
        for m in 0..AUDIO_MEL_BINS {
            let fb_row = &filterbank[m * n_bins..(m + 1) * n_bins];
            let mut energy = 0.0f32;
            for k in 0..n_bins {
                energy += fb_row[k] * power[k];
            }
            mel_spec[m * padded_frames + t] = energy.max(1e-10).ln();
        }
    }

    // Standardize log-mel spectrogram per clip so patch activations have stable dynamic range.
    let total_vals = mel_spec.len() as f32;
    let mean: f32 = mel_spec.iter().sum::<f32>() / total_vals;
    let var: f32 = mel_spec
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / total_vals;
    let inv_std = 1.0 / (var + 1e-5).sqrt();
    for v in &mut mel_spec {
        *v = (*v - mean) * inv_std;
    }

    // Gather non-overlapping `16 x 16` tiles (`[num_patches, 256]`) in `(time_tile, freq_tile)` order.
    let time_tiles = padded_frames / AUDIO_TILE_TIME;
    let num_patches = time_tiles * freq_tiles;
    let mut patches = Vec::with_capacity(num_patches * AUDIO_PATCH_DIM);
    for tt in 0..time_tiles {
        for ft in 0..freq_tiles {
            for df in 0..AUDIO_TILE_FREQ {
                let m = ft * AUDIO_TILE_FREQ + df;
                let t0 = tt * AUDIO_TILE_TIME;
                patches.extend_from_slice(
                    &mel_spec[m * padded_frames + t0..m * padded_frames + t0 + AUDIO_TILE_TIME],
                );
            }
        }
    }

    (patches, num_patches)
}

/// Iterative in-place `512`-point radix-2 Cooley–Tukey complex FFT (`9` stages, zero allocations).
fn fft_radix2_512_inplace(re: &mut [f32; AUDIO_FFT_SIZE], im: &mut [f32; AUDIO_FFT_SIZE]) {
    let n = AUDIO_FFT_SIZE;
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    let tau = std::f32::consts::TAU;
    while len <= n {
        let half = len / 2;
        let ang = -tau / (len as f32);
        let (w_len_sin, w_len_cos) = ang.sin_cos();
        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;

                let next_w_re = w_re * w_len_cos - w_im * w_len_sin;
                let next_w_im = w_re * w_len_sin + w_im * w_len_cos;
                w_re = next_w_re;
                w_im = next_w_im;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn estimate_dominant_freq_16khz(samples: &[f32]) -> f32 {
    let mut re = [0.0f32; AUDIO_FFT_SIZE];
    let mut im = [0.0f32; AUDIO_FFT_SIZE];
    let mid = samples.len() / 2;
    let start = mid.saturating_sub(AUDIO_FFT_SIZE / 2);
    let count = samples.len().saturating_sub(start).min(AUDIO_FFT_SIZE);
    let tau = std::f32::consts::TAU;
    for i in 0..count {
        let w = 0.5 * (1.0 - (tau * (i as f32) / (count.max(1) as f32)).cos());
        re[i] = samples[start + i] * w;
    }
    fft_radix2_512_inplace(&mut re, &mut im);
    let mut best_k = 1usize;
    let mut best_p = 0.0f32;
    for k in 1..=(AUDIO_FFT_SIZE / 2) {
        let p = re[k] * re[k] + im[k] * im[k];
        if p > best_p {
            best_p = p;
            best_k = k;
        }
    }
    (best_k as f32) * (AUDIO_SAMPLE_RATE as f32) / (AUDIO_FFT_SIZE as f32)
}

fn build_mel_filterbank_128() -> Vec<f32> {
    let hz_to_mel = |hz: f32| -> f32 { 2595.0 * (1.0 + hz / 700.0).log10() };
    let mel_to_hz = |mel: f32| -> f32 { 700.0 * (10.0f32.powf(mel / 2595.0) - 1.0) };

    let n_bins = AUDIO_FFT_SIZE / 2 + 1;
    let mel_min = hz_to_mel(20.0);
    let mel_max = hz_to_mel((AUDIO_SAMPLE_RATE as f32) * 0.5);
    let mut mel_pts = [0.0f32; AUDIO_MEL_BINS + 2];
    for (i, dst) in mel_pts.iter_mut().enumerate() {
        let frac = (i as f32) / ((AUDIO_MEL_BINS + 1) as f32);
        let hz = mel_to_hz(mel_min + frac * (mel_max - mel_min));
        *dst = hz * (AUDIO_FFT_SIZE as f32) / (AUDIO_SAMPLE_RATE as f32);
    }

    let mut fb = vec![0.0f32; AUDIO_MEL_BINS * n_bins];
    for m in 0..AUDIO_MEL_BINS {
        let left = mel_pts[m];
        let center = mel_pts[m + 1].max(left + 1e-3);
        let right = mel_pts[m + 2].max(center + 1e-3);
        let row = &mut fb[m * n_bins..(m + 1) * n_bins];
        for (k, cell) in row.iter_mut().enumerate() {
            let kf = k as f32;
            if kf >= left && kf <= center {
                *cell = (kf - left) / (center - left);
            } else if kf > center && kf <= right {
                *cell = (right - kf) / (right - center);
            }
        }
    }
    fb
}

struct AudioArenaSlices<'a> {
    hidden_a: &'a mut [f32],
    hidden_b: &'a mut [f32],
    qkv_buf: &'a mut [f32],
    attn_out: &'a mut [f32],
    mlp_buf: &'a mut [f32],
    norm_buf: &'a mut [f32],
    q_in: &'a mut QuantizedInput,
}

fn split_audio_arena(
    arena: &mut ScratchArena,
    sh: usize,
    si: usize,
    h: usize,
) -> AudioArenaSlices<'_> {
    AudioArenaSlices {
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
