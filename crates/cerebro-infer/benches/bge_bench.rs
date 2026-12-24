use std::collections::HashMap;

use cerebro_infer::{
    models::{BertConfig, BgeSmallEncoder},
    pack::pack_safetensors_bytes,
    MmapWeights, PrecisionMode, WordPieceTokenizer,
};
use criterion::{black_box, criterion_group, criterion_main, Criterion};
use safetensors::{serialize, tensor::TensorView, Dtype};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn build_synthetic_bge_small_q8() -> BgeSmallEncoder {
    // Full `BGE-small-en-v1.5` transformer geometry (`12L, 384d, 12H, inter=1536`), compact 64-token vocab for instant CI bench init.
    let cfg = BertConfig {
        vocab_size: 64,
        hidden_size: 384,
        num_hidden_layers: 12,
        num_attention_heads: 12,
        intermediate_size: 1_536,
        max_position_embeddings: 512,
        layer_norm_eps: 1e-12,
        ..BertConfig::default()
    };

    type RawBlob = (String, Vec<usize>, Vec<u8>);
    fn push(blobs: &mut Vec<RawBlob>, name: String, shape: Vec<usize>, scale: f32, seed: usize) {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|i| (((i + seed) as f32) * 0.031).sin() * scale)
            .collect();
        blobs.push((name, shape, f32_bytes(&vals)));
    }
    fn push_ones(blobs: &mut Vec<RawBlob>, name: String, len: usize) {
        blobs.push((name, vec![len], f32_bytes(&vec![1.0f32; len])));
    }
    fn push_zeros(blobs: &mut Vec<RawBlob>, name: String, len: usize) {
        blobs.push((name, vec![len], f32_bytes(&vec![0.0f32; len])));
    }

    let mut raw_blobs: Vec<RawBlob> = Vec::new();
    push(
        &mut raw_blobs,
        "embeddings.word_embeddings.weight".into(),
        vec![64, 384],
        0.05,
        1,
    );
    push(
        &mut raw_blobs,
        "embeddings.position_embeddings.weight".into(),
        vec![512, 384],
        0.02,
        2,
    );
    push(
        &mut raw_blobs,
        "embeddings.token_type_embeddings.weight".into(),
        vec![2, 384],
        0.01,
        3,
    );
    push_ones(&mut raw_blobs, "embeddings.LayerNorm.weight".into(), 384);
    push_zeros(&mut raw_blobs, "embeddings.LayerNorm.bias".into(), 384);

    for l in 0..12 {
        let p = format!("encoder.layer.{l}");
        for sub in ["query", "key", "value"] {
            push(
                &mut raw_blobs,
                format!("{p}.attention.self.{sub}.weight"),
                vec![384, 384],
                0.04,
                l * 10 + 1,
            );
            push_zeros(
                &mut raw_blobs,
                format!("{p}.attention.self.{sub}.bias"),
                384,
            );
        }
        push(
            &mut raw_blobs,
            format!("{p}.attention.output.dense.weight"),
            vec![384, 384],
            0.04,
            l * 10 + 4,
        );
        push_zeros(
            &mut raw_blobs,
            format!("{p}.attention.output.dense.bias"),
            384,
        );
        push_ones(
            &mut raw_blobs,
            format!("{p}.attention.output.LayerNorm.weight"),
            384,
        );
        push_zeros(
            &mut raw_blobs,
            format!("{p}.attention.output.LayerNorm.bias"),
            384,
        );

        push(
            &mut raw_blobs,
            format!("{p}.intermediate.dense.weight"),
            vec![1536, 384],
            0.03,
            l * 10 + 5,
        );
        push_zeros(&mut raw_blobs, format!("{p}.intermediate.dense.bias"), 1536);
        push(
            &mut raw_blobs,
            format!("{p}.output.dense.weight"),
            vec![384, 1536],
            0.03,
            l * 10 + 6,
        );
        push_zeros(&mut raw_blobs, format!("{p}.output.dense.bias"), 384);
        push_ones(&mut raw_blobs, format!("{p}.output.LayerNorm.weight"), 384);
        push_zeros(&mut raw_blobs, format!("{p}.output.LayerNorm.bias"), 384);
    }

    let mut views = HashMap::with_capacity(raw_blobs.len());
    for (name, shape, bytes) in &raw_blobs {
        views.insert(
            name.clone(),
            TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap(),
        );
    }
    let f32_st = serialize(&views, None).unwrap();
    let q8_st = pack_safetensors_bytes(&f32_st, PrecisionMode::Q8_0).unwrap();
    let weights = MmapWeights::from_bytes(q8_st).unwrap();

    let mut vocab = String::from("[PAD]\n[UNK]\n[CLS]\n[SEP]\n");
    for i in 4..64 {
        vocab.push_str(&format!("tok{i}\n"));
    }
    let tok = WordPieceTokenizer::from_vocab_txt_str(&vocab, 512).unwrap();
    BgeSmallEncoder::new(weights, tok, cfg).unwrap()
}

fn bench_bge_small_q8(c: &mut Criterion) {
    let enc = build_synthetic_bge_small_q8();
    let ids_32: Vec<u32> = (0..32).map(|i| (i % 60 + 4) as u32).collect();
    let ids_128: Vec<u32> = (0..128).map(|i| (i % 60 + 4) as u32).collect();

    c.bench_function("bge_small_q8_seq32", |b| {
        b.iter(|| black_box(enc.encode_token_ids(black_box(&ids_32), 32).unwrap()))
    });
    c.bench_function("bge_small_q8_seq128", |b| {
        b.iter(|| black_box(enc.encode_token_ids(black_box(&ids_128), 128).unwrap()))
    });
}

criterion_group!(benches, bench_bge_small_q8);
criterion_main!(benches);
