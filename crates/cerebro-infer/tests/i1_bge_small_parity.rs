use std::{collections::HashMap, path::Path, process::Command};

use cerebro_infer::{
    models::{BertConfig, BgeSmallEncoder},
    pack::{pack_safetensors_bytes, pack_safetensors_file_to_q8},
    MmapWeights, PrecisionMode, WordPieceTokenizer,
};
use safetensors::{serialize, tensor::TensorView, Dtype};

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn synthetic_bert_f32_f16_and_q8_parity_and_batch_invariance() {
    // 2-layer `head_dim = 32` synthetic BERT (`hidden = 64, heads = 2, inter = 128`) — always runs in CI!
    let cfg = BertConfig {
        vocab_size: 32,
        hidden_size: 64,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        intermediate_size: 128,
        max_position_embeddings: 64,
        layer_norm_eps: 1e-12,
        ..BertConfig::default()
    };

    type RawBlob = (String, Vec<usize>, Vec<u8>);
    fn push(blobs: &mut Vec<RawBlob>, name: String, shape: Vec<usize>, scale: f32, seed: usize) {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|i| (((i * 7 + seed) as f32) * 0.09).sin() * scale)
            .collect();
        blobs.push((name, shape, f32_bytes(&vals)));
    }
    fn push_const(blobs: &mut Vec<RawBlob>, name: String, len: usize, val: f32) {
        blobs.push((name, vec![len], f32_bytes(&vec![val; len])));
    }

    let mut blobs: Vec<RawBlob> = Vec::new();
    // Exercise `"bert."`-prefixed naming + `.gamma`/`.beta` LayerNorm alias resolution too!
    push(
        &mut blobs,
        "bert.embeddings.word_embeddings.weight".into(),
        vec![32, 64],
        0.4,
        1,
    );
    push(
        &mut blobs,
        "bert.embeddings.position_embeddings.weight".into(),
        vec![64, 64],
        0.1,
        2,
    );
    push(
        &mut blobs,
        "bert.embeddings.token_type_embeddings.weight".into(),
        vec![2, 64],
        0.05,
        3,
    );
    push_const(
        &mut blobs,
        "bert.embeddings.LayerNorm.gamma".into(),
        64,
        1.0,
    );
    push_const(&mut blobs, "bert.embeddings.LayerNorm.beta".into(), 64, 0.0);

    for l in 0..2 {
        let p = format!("bert.encoder.layer.{l}");
        for (idx, sub) in ["query", "key", "value"].iter().enumerate() {
            push(
                &mut blobs,
                format!("{p}.attention.self.{sub}.weight"),
                vec![64, 64],
                0.15,
                l * 20 + idx,
            );
            push_const(
                &mut blobs,
                format!("{p}.attention.self.{sub}.bias"),
                64,
                0.01,
            );
        }
        push(
            &mut blobs,
            format!("{p}.attention.output.dense.weight"),
            vec![64, 64],
            0.15,
            l * 20 + 4,
        );
        push_const(
            &mut blobs,
            format!("{p}.attention.output.dense.bias"),
            64,
            0.0,
        );
        push_const(
            &mut blobs,
            format!("{p}.attention.output.LayerNorm.weight"),
            64,
            1.0,
        );
        push_const(
            &mut blobs,
            format!("{p}.attention.output.LayerNorm.bias"),
            64,
            0.0,
        );

        push(
            &mut blobs,
            format!("{p}.intermediate.dense.weight"),
            vec![128, 64],
            0.12,
            l * 20 + 5,
        );
        push_const(
            &mut blobs,
            format!("{p}.intermediate.dense.bias"),
            128,
            -0.02,
        );
        push(
            &mut blobs,
            format!("{p}.output.dense.weight"),
            vec![64, 128],
            0.12,
            l * 20 + 6,
        );
        push_const(&mut blobs, format!("{p}.output.dense.bias"), 64, 0.0);
        push_const(&mut blobs, format!("{p}.output.LayerNorm.weight"), 64, 1.0);
        push_const(&mut blobs, format!("{p}.output.LayerNorm.bias"), 64, 0.0);
    }

    let mut views = HashMap::new();
    for (name, shape, bytes) in &blobs {
        views.insert(
            name.clone(),
            TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap(),
        );
    }
    let raw_st = serialize(&views, None).unwrap();
    let f16_st = pack_safetensors_bytes(&raw_st, PrecisionMode::F16).unwrap();
    let q8_st = pack_safetensors_bytes(&raw_st, PrecisionMode::Q8_0).unwrap();

    let vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\nrust\ncognitive\nmemory\nsimplicial\ntopology\njepa\ncortex\nlayer\n";
    let tok = WordPieceTokenizer::from_vocab_txt_str(vocab, 64).unwrap();

    let enc_f32 = BgeSmallEncoder::new(
        MmapWeights::from_bytes(raw_st).unwrap(),
        tok.clone(),
        cfg.clone(),
    )
    .unwrap();
    let enc_f16 = BgeSmallEncoder::new(
        MmapWeights::from_bytes(f16_st).unwrap(),
        tok.clone(),
        cfg.clone(),
    )
    .unwrap();
    let enc_q8 =
        BgeSmallEncoder::new(MmapWeights::from_bytes(q8_st).unwrap(), tok.clone(), cfg).unwrap();

    let sample_a = "rust cognitive memory simplicial topology";
    let sample_b = "jepa cortex";

    let vf32 = enc_f32.embed_one(sample_a).unwrap();
    let vf16 = enc_f16.embed_one(sample_a).unwrap();
    let vq8 = enc_q8.embed_one(sample_a).unwrap();

    let norm: f32 = vf32.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-5, "unit norm expected, got {norm}");

    let cos_f16 = cosine(&vf32, &vf16);
    let cos_q8 = cosine(&vf32, &vq8);
    assert!(cos_f16 >= 0.9999, "F16 vs F32 cosine {cos_f16} < 0.9999");
    assert!(cos_q8 >= 0.998, "Q8_0 vs F32 cosine {cos_q8} < 0.998");

    // Batch invariance (`embed_batch` vs `embed_one` AND `encode_padded_batch`).
    let batched = enc_q8.embed_batch(&[sample_a, sample_b]).unwrap();
    assert_eq!(batched[0], vq8);
    let padded_enc = tok.encode_batch(&[sample_a, sample_b]);
    let padded_vecs = enc_q8.encode_padded_batch(&padded_enc).unwrap();
    assert!(cosine(&padded_vecs[0], &vq8) >= 0.999_999);
    assert!(cosine(&padded_vecs[1], &batched[1]) >= 0.999_999);
}

fn decode_hex_f32_vec(hex_str: &str) -> Option<Vec<f32>> {
    let h = hex_str.trim();
    if h.len() != 384 * 8 {
        return None;
    }
    let mut bytes = Vec::with_capacity(384 * 4);
    for pair in h.as_bytes().as_chunks::<2>().0 {
        let s = std::str::from_utf8(pair).ok()?;
        bytes.push(u8::from_str_radix(s, 16).ok()?);
    }
    Some(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect(),
    )
}

#[test]
fn local_bge_small_en_v1_5_golden_parity_against_f32_and_live_onnx_vectors() {
    let bge_dir = Path::new("/home/andre/Projects/bge-npu/bge-small-en-v1.5");
    if !bge_dir.join("model.safetensors").is_file() {
        eprintln!("skipping local BGE golden test (model.safetensors not on runner)");
        return;
    }

    let tmp = tempfile::tempdir().unwrap();
    let q8_path = tmp.path().join("model.q8.safetensors");
    pack_safetensors_file_to_q8(bge_dir.join("model.safetensors"), &q8_path).unwrap();
    let q8_bytes_len = std::fs::metadata(&q8_path).unwrap().len();
    // 133.5 MB FP32 -> ~46 MB (22 MB Q8 encoder + 23.4 MB F16 30522x384 word_embeddings + F32 norms).
    assert!(
        q8_bytes_len < 52 * 1024 * 1024,
        "packed BGE Q8_0 file unexpectedly large: {q8_bytes_len} B"
    );

    let cfg = BertConfig::from_json_file(bge_dir.join("config.json")).unwrap();
    let tok =
        WordPieceTokenizer::from_tokenizer_json_file(bge_dir.join("tokenizer.json"), 512).unwrap();
    let enc_f32 = BgeSmallEncoder::new(
        MmapWeights::open(bge_dir.join("model.safetensors")).unwrap(),
        tok.clone(),
        cfg.clone(),
    )
    .unwrap();
    let enc_q8 = BgeSmallEncoder::new(MmapWeights::open(&q8_path).unwrap(), tok, cfg).unwrap();

    // 1. Direct F32 vs Q8_0 parity across diverse synthetic + multilingual + >512-token samples.
    let long_doc = "rust tokio sqlite vec0 petgraph simplicial homology ".repeat(80);
    let diverse = [
        "CerebroCortex-RS pure-Rust cognitive memory substrate",
        "fn recall_with_embedding(&self, query: &str, k: usize) -> Result<Vec<(MemoryNode, f32)>>",
        "Oslo / Vågsbygd æøå Ålesund — Nordic magnetometer telemetry",
        "神经网络与认知架构 — CJK WordPiece spacing test",
        long_doc.as_str(),
    ];
    for s in diverse {
        let v32 = enc_f32.embed_one(s).unwrap();
        let vq8 = enc_q8.embed_one(s).unwrap();
        let c = cosine(&v32, &vq8);
        assert!(c >= 0.997, "Q8_0 vs F32 cosine {c} < 0.997 on {s:.40}");
    }

    // 2. Compare against 100 REAL `fastembed` ONNX Runtime 384d vectors from live FORGE `cerebro.db`
    // (only when the live DB is currently indexed with `BAAI/bge-small-en-v1.5`; skip live-DB
    // comparison if the workstation brain has been cut over to `cerebro-platonic-text-*`!).
    let live_db = Path::new("/home/andre/Projects/CerebroCortex/data/cerebro.db");
    if !live_db.is_file() {
        return;
    }
    if let Ok(model_out) = Command::new("sqlite3")
        .arg("-readonly")
        .arg(live_db)
        .arg("SELECT embed_model_id FROM jepa_models ORDER BY updated_at DESC LIMIT 1;")
        .output()
    {
        let active_model = String::from_utf8_lossy(&model_out.stdout);
        let trimmed = active_model.trim();
        if !trimmed.is_empty() && trimmed != "BAAI/bge-small-en-v1.5" {
            eprintln!(
                "[BGE-small Live DB Parity] skipping DB vector check (live DB active model is '{trimmed}')"
            );
            return;
        }
    }
    let out = Command::new("sqlite3")
        .arg("-readonly")
        .arg(live_db)
        .arg(
            "SELECT json_object('c', content, 'e', hex(embedding)) \
             FROM memories \
             WHERE deleted_at IS NULL AND embedding IS NOT NULL AND length(embedding) = 1536 \
             ORDER BY rowid ASC LIMIT 40;",
        )
        .output();
    let Ok(out) = out else {
        return;
    };
    if !out.status.success() {
        return;
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut pairs: Vec<(String, Vec<f32>)> = Vec::new();
    for line in stdout.lines() {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(line) {
            if let (Some(c), Some(h)) = (val["c"].as_str(), val["e"].as_str()) {
                if let Some(vec_onnx) = decode_hex_f32_vec(h) {
                    pairs.push((c.to_string(), vec_onnx));
                }
            }
        }
    }
    if pairs.len() < 10 {
        return;
    }

    // Check F32 vs stored DB vectors (historical ONNX F32 or live cerebro-infer Q8_0: both >= 0.9995)
    // AND check Q8_0 vs F32 directly (`>= 0.9997`)!
    let mut f32_vs_db = Vec::with_capacity(10);
    let mut q8_vs_f32 = Vec::with_capacity(10);
    for (content, db_vec) in pairs.iter().take(10) {
        let v32 = enc_f32.embed_one(content).unwrap();
        let vq8 = enc_q8.embed_one(content).unwrap();
        f32_vs_db.push(cosine(&v32, db_vec));
        q8_vs_f32.push(cosine(&v32, &vq8));
    }
    f32_vs_db.sort_by(|a, b| a.total_cmp(b));
    q8_vs_f32.sort_by(|a, b| a.total_cmp(b));
    let f32_median = f32_vs_db[f32_vs_db.len() / 2];
    let f32_min = f32_vs_db[0];
    let q8_f32_median = q8_vs_f32[q8_vs_f32.len() / 2];

    // Check Separated Q8_0 (`AVX512_VNNI` `VPDPBUSD`) vs stored DB embeddings across all 40 memories.
    let t0 = std::time::Instant::now();
    let mut q8_cosines = Vec::with_capacity(pairs.len());
    for (content, db_vec) in &pairs {
        let vq8 = enc_q8.embed_one(content).unwrap();
        q8_cosines.push(cosine(&vq8, db_vec));
    }
    let elapsed = t0.elapsed();
    q8_cosines.sort_by(|a, b| a.total_cmp(b));
    let q8_median = q8_cosines[q8_cosines.len() / 2];
    let q8_min = q8_cosines[0];
    let avg_ms = elapsed.as_secs_f64() * 1000.0 / (pairs.len() as f64);

    eprintln!(
        "[BGE-small Live DB Parity] packed={:.2} MiB | F32_vs_DB median={:.6} min={:.6} | Q8_vs_F32 median={:.6} | Q8_vs_DB median={:.6} min={:.6} | avg={:.2} ms/memory",
        q8_bytes_len as f64 / (1024.0 * 1024.0),
        f32_median,
        f32_min,
        q8_f32_median,
        q8_median,
        q8_min,
        avg_ms
    );

    assert!(
        f32_median >= 0.9995 && q8_f32_median >= 0.9997,
        "F32/Q8 BgeSmallEncoder parity drifted: f32_vs_db={f32_median} (min={f32_min}), q8_vs_f32={q8_f32_median}"
    );
    assert!(
        q8_median >= 0.998 && q8_min >= 0.995,
        "Separated Q8_0 BgeSmallEncoder vs stored DB median={q8_median}, min={q8_min}"
    );
}
