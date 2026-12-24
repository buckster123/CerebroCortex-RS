//! `$0.00` Offline Python (`python3 -I`) <-> Rust `.safetensors` / `.q8.safetensors` Roundtrip
//! Contract Tests for Slice `P4` (`CHARTER.md` `D19`, `RFC-PLATONIC-02` §3).

use std::{path::PathBuf, process::Command};

use cerebro_infer::{
    models::{audio_jepa::AudioJepaEncoder, bert::BertJepaEncoder, mts_jepa::MtsJepaEncoder},
    pack::{pack_safetensors_file_to_q8, MmapWeights},
    MtsWindow,
};
use tempfile::TempDir;

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf()
}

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

fn make_mono_16khz_sine_wav(freq_hz: f32, duration_secs: f32) -> Vec<u8> {
    let sr = 16_000u32;
    let frames = ((sr as f32) * duration_secs) as usize;
    let data_bytes = frames * 2;
    let riff_size = (36 + data_bytes) as u32;

    let mut wav = Vec::with_capacity(44 + data_bytes);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&(sr * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data_bytes as u32).to_le_bytes());

    let tau = std::f32::consts::TAU;
    for n in 0..frames {
        let t = (n as f32) / (sr as f32);
        let sample = (0.6 * (tau * freq_hz * t).sin() * 32767.0) as i16;
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

#[test]
fn foundry_build_good_views_stdlib_harvests_distinct_views_and_rust_code() {
    let root = workspace_root();
    let script = root.join("scripts/foundry/build_good_views.py");
    let dir = TempDir::new().unwrap();
    let out_jsonl = dir.path().join("good_views.jsonl");

    let status = Command::new("python3")
        .arg("-I")
        .arg(&script)
        .arg("--export-synthetic")
        .arg("--synthetic-count")
        .arg("12")
        .arg("--rust-dir")
        .arg(root.join("crates/cerebro-infer/src"))
        .arg("--out")
        .arg(&out_jsonl)
        .status()
        .expect("python3 -I must run build_good_views.py");
    assert!(status.success(), "build_good_views.py failed: {status}");

    let content = std::fs::read_to_string(&out_jsonl).unwrap();
    let lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
    assert!(
        lines.len() > 12,
        "expected 12 synthetic + harvested Rust doc/impl tuples, got {}",
        lines.len()
    );

    let mut saw_rust_code = false;
    for line in lines {
        let rec: serde_json::Value = serde_json::from_str(line).unwrap();
        let globals = rec["global_views"].as_array().unwrap();
        let locals = rec["local_views"].as_array().unwrap();
        assert_eq!(globals.len(), 2);
        assert_eq!(locals.len(), 6);
        assert!(globals.iter().all(|v| !v.as_str().unwrap().is_empty()));
        if rec["domain"] == "systems_code" {
            saw_rust_code = true;
        }
    }
    assert!(
        saw_rust_code,
        "expected harvest_rust_good_views to emit systems_code tuples"
    );
}

#[test]
fn foundry_python_exported_safetensors_pack_to_q8_and_execute_in_rust() {
    let root = workspace_root();
    let script = root.join("scripts/foundry/train_platonic_text_jepa.py");
    let dir = TempDir::new().unwrap();
    let text_dir = dir.path().join("text-tiny");

    let status = Command::new("python3")
        .arg("-I")
        .arg(&script)
        .arg("--export-synthetic")
        .arg("--tier")
        .arg("tiny")
        .arg("--matryoshka-order")
        .arg("--export-audio-synthetic")
        .arg("--export-mts-synthetic")
        .arg("--out-dir")
        .arg(&text_dir)
        .status()
        .expect("python3 -I must run train_platonic_text_jepa.py");
    assert!(
        status.success(),
        "train_platonic_text_jepa.py failed: {status}"
    );

    // 1. Verify raw F32 `BertJepaEncoder` (with `encoder.out_proj.weight` + `__metadata__`) -> Q8_0 parity!
    let bert_f32 = BertJepaEncoder::from_dir(&text_dir).unwrap();
    assert_eq!(bert_f32.hidden_size(), 128);
    let emb_f32 = bert_f32.embed_one("platonic jepa stiefel cerebro").unwrap();
    assert_eq!(emb_f32.len(), 128);

    pack_safetensors_file_to_q8(
        text_dir.join("model.safetensors"),
        text_dir.join("model.q8.safetensors"),
    )
    .unwrap();
    let q8_weights = MmapWeights::open(text_dir.join("model.q8.safetensors")).unwrap();
    assert_eq!(
        q8_weights
            .metadata()
            .get("matryoshka_ordered")
            .map(String::as_str),
        Some("true")
    );
    assert!(
        q8_weights
            .q8_matrix("encoder.out_proj.weight")
            .unwrap()
            .is_64_byte_aligned(),
        "packed encoder.out_proj.weight.q8 must start on a 64-byte boundary"
    );

    let bert_q8 = BertJepaEncoder::from_dir(&text_dir).unwrap();
    let emb_q8 = bert_q8.embed_one("platonic jepa stiefel cerebro").unwrap();
    let cos_text = cosine(&emb_f32, &emb_q8);
    assert!(
        cos_text > 0.999,
        "Foundry BertJepaEncoder F32 vs Q8_0 cosine must exceed 0.999 (got {cos_text:.6})"
    );
    let emb_mat_64 = bert_q8
        .embed_one_matryoshka("platonic jepa stiefel cerebro", 64)
        .unwrap();
    assert_eq!(emb_mat_64.len(), 64);
    let mat_norm: f32 = emb_mat_64.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((mat_norm - 1.0).abs() < 1e-4);

    // 2. Verify Foundry-exported `AudioJepaEncoder` F32 -> Q8_0 forward pass!
    let aud_dir = text_dir.join("audio-jepa-v1");
    let aud_f32 = AudioJepaEncoder::from_dir(&aud_dir).unwrap();
    let wav = make_mono_16khz_sine_wav(440.0, 0.50);
    let aud_feat_f32 = aud_f32.encode_wav_bytes(&wav).unwrap();
    assert_eq!(aud_feat_f32.cls_plus_mean.len(), 256);

    pack_safetensors_file_to_q8(
        aud_dir.join("model.safetensors"),
        aud_dir.join("model.q8.safetensors"),
    )
    .unwrap();
    let aud_q8 = AudioJepaEncoder::from_dir(&aud_dir).unwrap();
    let aud_feat_q8 = aud_q8.encode_wav_bytes(&wav).unwrap();
    let cos_aud = cosine(&aud_feat_f32.cls_plus_mean, &aud_feat_q8.cls_plus_mean);
    assert!(
        cos_aud > 0.995,
        "Foundry AudioJepaEncoder F32 vs Q8_0 cosine must exceed 0.995 (got {cos_aud:.6})"
    );

    // 3. Verify Foundry-exported `MtsJepaEncoder` F32 -> Q8_0 forward pass!
    let mts_dir = text_dir.join("mts-jepa-v1");
    let mts_f32 = MtsJepaEncoder::from_dir(&mts_dir).unwrap();
    let win = MtsWindow::parse_str(
        r#"{"node":"pi5-htpc","channels":{"cpu_c":[51.0,51.2,51.5,51.4,51.8,52.0,52.3,52.1],"ram_pct":[40.0,40.5,41.0,40.8,41.2,41.5,41.4,41.8]}}"#,
    )
    .unwrap();
    let mts_feat_f32 = mts_f32.encode_window(&win).unwrap();
    assert_eq!(mts_feat_f32.cls_256.len(), 256);

    pack_safetensors_file_to_q8(
        mts_dir.join("model.safetensors"),
        mts_dir.join("model.q8.safetensors"),
    )
    .unwrap();
    let mts_q8 = MtsJepaEncoder::from_dir(&mts_dir).unwrap();
    let mts_feat_q8 = mts_q8.encode_window(&win).unwrap();
    let cos_mts = cosine(&mts_feat_f32.cls_256, &mts_feat_q8.cls_256);
    assert!(
        cos_mts > 0.995,
        "Foundry MtsJepaEncoder F32 vs Q8_0 cosine must exceed 0.995 (got {cos_mts:.6})"
    );
}
