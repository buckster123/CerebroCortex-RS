//! Slice `P3` (`CHARTER.md` `D19`) verification suite:
//! - Column 3 (`AudioJepaEncoder`): RIFF/WAVE `48 kHz -> 16 kHz` stereo-to-mono decode, dominant-frequency
//!   512-point Cooley–Tukey FFT estimation (`440 Hz` A4 sine wave), `128`-bin log-mel `16x16` (`256d`)
//!   patch gather, and `F32 vs Q8_0` `AudioJepaEncoder` ViT parity.
//! - Column 4 (`MtsJepaEncoder`): `*.mts.json` / `*.vitals.json` / `.mts` parsing, `RevIN` scale invariance
//!   (`x` vs `10 * x + 500` producing identical `RevIN` fast waveforms), hazard z-score detection,
//!   and `F32 vs Q8_0` `MtsJepaEncoder` (`256d` + `512d` `[CLS ; mean_patch]`) parity.

use std::collections::HashMap;

use cerebro_infer::{
    compute_log_mel_patches_16x16, decode_wav_mono_16khz, extract_revin_multiscale_patches,
    pack::pack_safetensors_bytes, AudioJepaConfig, AudioJepaEncoder, MmapWeights, MtsJepaConfig,
    MtsJepaEncoder, MtsWindow, PrecisionMode, AUDIO_PATCH_DIM, MTS_PATCH_DIM,
};
use safetensors::{tensor::TensorView, Dtype};

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

fn lcg_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
            (2.0 * u - 1.0) * scale
        })
        .collect()
}

fn serialize_f32_tensors(
    tensors: &[(&str, Vec<usize>, Vec<f32>)],
    metadata: Option<HashMap<String, String>>,
) -> Vec<u8> {
    let raw_bytes: Vec<(&str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(name, shape, vals)| {
            let mut b = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
            (*name, shape.clone(), b)
        })
        .collect();
    let views: Vec<(&str, TensorView<'_>)> = raw_bytes
        .iter()
        .map(|(name, shape, bytes)| {
            (
                *name,
                TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap(),
            )
        })
        .collect();
    safetensors::serialize(views, metadata).unwrap()
}

fn make_stereo_48khz_sine_wav(freq_hz: f32, duration_secs: f32) -> Vec<u8> {
    let sr = 48_000u32;
    let ch = 2u16;
    let frames = ((sr as f32) * duration_secs) as usize;
    let data_bytes = frames * (ch as usize) * 2;
    let riff_size = (36 + data_bytes) as u32;
    let byte_rate = sr * (ch as u32) * 2;
    let block_align = ch * 2;

    let mut wav = Vec::with_capacity(44 + data_bytes);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&ch.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data_bytes as u32).to_le_bytes());

    let tau = std::f32::consts::TAU;
    for n in 0..frames {
        let t = (n as f32) / (sr as f32);
        let sample = (0.65 * (tau * freq_hz * t).sin() * 32767.0) as i16;
        wav.extend_from_slice(&sample.to_le_bytes()); // L
        wav.extend_from_slice(&sample.to_le_bytes()); // R
    }
    wav
}

fn build_synthetic_patch_vit_bytes(
    arch: &str,
    h: usize,
    inter: usize,
    patch_dim: usize,
    max_seq: usize,
    layers: usize,
) -> (Vec<u8>, Vec<u8>) {
    let mut meta = HashMap::new();
    meta.insert("cerebro_arch".into(), arch.into());
    meta.insert("hidden_dim".into(), h.to_string());
    meta.insert("num_layers".into(), layers.to_string());
    meta.insert("num_heads".into(), (h / 64).max(1).to_string());
    meta.insert("mlp_dim".into(), inter.to_string());

    let mut tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        ("cls_token", vec![h], lcg_vec(h, 1, 0.25)),
        ("pos_embed", vec![max_seq, h], lcg_vec(max_seq * h, 2, 0.08)),
        (
            "patch_embed.weight",
            vec![h, patch_dim],
            lcg_vec(h * patch_dim, 3, 0.1),
        ),
        ("final_norm.weight", vec![h], vec![1.0; h]),
    ];

    let mut owned = Vec::new();
    for l in 0..layers {
        let p = format!("blocks.{l}");
        for s in [
            "attn_norm.weight",
            "attn.q_proj.weight",
            "attn.k_proj.weight",
            "attn.v_proj.weight",
            "attn.o_proj.weight",
            "mlp_norm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            owned.push(format!("{p}.{s}"));
        }
    }
    for (idx, k) in owned.iter().enumerate() {
        let (shape, vals) = if k.ends_with("norm.weight") {
            (vec![h], vec![1.0; h])
        } else if k.ends_with("gate_proj.weight") || k.ends_with("up_proj.weight") {
            (vec![inter, h], lcg_vec(inter * h, 40 + idx as u64, 0.09))
        } else if k.ends_with("down_proj.weight") {
            (vec![h, inter], lcg_vec(h * inter, 80 + idx as u64, 0.09))
        } else {
            (vec![h, h], lcg_vec(h * h, 120 + idx as u64, 0.09))
        };
        tensors.push((k.as_str(), shape, vals));
    }

    let f32_b = serialize_f32_tensors(&tensors, Some(meta));
    let q8_b = pack_safetensors_bytes(&f32_b, PrecisionMode::Q8_0).unwrap();
    (f32_b, q8_b)
}

#[test]
fn audio_jepa_wav_decode_fft_mel_patches_and_q8_parity() {
    let wav_440 = make_stereo_48khz_sine_wav(440.0, 0.50);
    let wav_1760 = make_stereo_48khz_sine_wav(1760.0, 0.50);

    let dec = decode_wav_mono_16khz(&wav_440).unwrap();
    assert_eq!(dec.orig_sample_rate, 48_000);
    assert_eq!(dec.orig_channels, 2);
    assert!((dec.duration_secs - 0.50).abs() < 0.02);
    assert!(
        (dec.dominant_freq_hz - 440.0).abs() < 35.0,
        "512-pt FFT dominant_freq_hz={} should land within 1 FFT bin (31.25 Hz) of 440 Hz",
        dec.dominant_freq_hz
    );

    let (patches, num_patches) = compute_log_mel_patches_16x16(&dec.samples_16khz, 64);
    assert!(num_patches >= 8 && patches.len() == num_patches * AUDIO_PATCH_DIM);

    let cfg = AudioJepaConfig {
        hidden_dim: 128,
        num_layers: 2,
        num_heads: 2, // head_dim = 64
        mlp_dim: 256,
        max_patches: 64,
        rms_norm_eps: 1e-6,
    };
    let (f32_b, q8_b) =
        build_synthetic_patch_vit_bytes("audio_jepa", 128, 256, AUDIO_PATCH_DIM, 65, 2);
    let enc_f32 =
        AudioJepaEncoder::new(MmapWeights::from_bytes(f32_b).unwrap(), cfg.clone()).unwrap();
    let enc_q8 = AudioJepaEncoder::new(MmapWeights::from_bytes(q8_b).unwrap(), cfg).unwrap();

    let out_f32 = enc_f32.encode_wav_bytes(&wav_440).unwrap();
    let out_q8 = enc_q8.encode_wav_bytes(&wav_440).unwrap();
    let out_1760 = enc_q8.encode_wav_bytes(&wav_1760).unwrap();

    assert_eq!(out_q8.cls_plus_mean.len(), 256);
    assert!(
        cosine(&out_f32.cls_plus_mean, &out_q8.cls_plus_mean) > 0.995,
        "AudioJepaEncoder F32 vs Q8 parity failed"
    );
    assert!(
        cosine(&out_q8.cls_plus_mean, &out_1760.cls_plus_mean) < 0.99,
        "distinct 440 Hz vs 1760 Hz tones must produce distinct spectrogram embeddings"
    );
}

#[test]
fn mts_jepa_revin_shape_invariance_hazard_spike_and_q8_parity() {
    let json_payload = r#"{
        "node": "pi5-htpc",
        "channels": {
            "cpu_temp_c": [58.0, 58.2, 58.1, 58.3, 58.0, 58.2, 58.4, 58.1, 58.0, 58.2, 58.3, 94.5],
            "ram_pct":    [61.0, 61.5, 62.0, 61.8, 62.1, 62.4, 62.0, 61.9, 62.2, 62.5, 62.3, 98.9]
        }
    }"#;
    let win = MtsWindow::parse_str(json_payload).unwrap();
    assert_eq!(win.node_id.as_deref(), Some("pi5-htpc"));
    assert_eq!(win.channels.len(), 2);
    assert!(
        win.peak_abs_z > 2.8,
        "acute thermal/RAM OOM spike at tail must produce peak_abs_z > 2.8, got {}",
        win.peak_abs_z
    );
    assert!(win
        .format_summary("pi5.vitals.json")
        .contains("HAZARD_SPIKE"));

    // Verify RevIN affine invariance on fast tokens (`series` vs `10 * series + 500`)!
    let base_win = MtsWindow::parse_str("imu_z: 1.0, 2.0, 4.0, 2.0, 1.0, 0.0, -1.0, 1.0").unwrap();
    let scaled_win =
        MtsWindow::parse_str("imu_z: 510.0, 520.0, 540.0, 520.0, 510.0, 500.0, 490.0, 510.0")
            .unwrap();
    let (p_base, nt_b) = extract_revin_multiscale_patches(&base_win, 4);
    let (p_scaled, nt_s) = extract_revin_multiscale_patches(&scaled_win, 4);
    assert_eq!(nt_b, 3);
    assert_eq!(nt_s, 3);
    // Tokens 0 & 1 (`0..128`) are pure RevIN normalized waveform + velocity -> invariant to affine rescale!
    assert!(cosine(&p_base[..128], &p_scaled[..128]) > 0.9999);

    let cfg = MtsJepaConfig {
        hidden_dim: 256,
        num_layers: 2,
        num_heads: 4, // head_dim = 64
        mlp_dim: 512,
        max_channels: 8,
        rms_norm_eps: 1e-6,
    };
    let max_seq = cfg.max_tokens() + 1;
    let (f32_b, q8_b) =
        build_synthetic_patch_vit_bytes("mts_jepa", 256, 512, MTS_PATCH_DIM, max_seq, 2);
    let enc_f32 =
        MtsJepaEncoder::new(MmapWeights::from_bytes(f32_b).unwrap(), cfg.clone()).unwrap();
    let enc_q8 = MtsJepaEncoder::new(MmapWeights::from_bytes(q8_b).unwrap(), cfg).unwrap();

    let out_f32 = enc_f32.encode_window(&win).unwrap();
    let out_q8 = enc_q8.encode_window(&win).unwrap();
    assert_eq!(out_q8.cls_256.len(), 256);
    assert_eq!(out_q8.cls_plus_mean.len(), 512);
    assert!(
        cosine(&out_f32.cls_256, &out_q8.cls_256) > 0.995,
        "MtsJepaEncoder F32 vs Q8 parity failed"
    );
}
