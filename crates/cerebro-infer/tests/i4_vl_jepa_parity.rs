//! Slice `I4` parity & conditioning tests for `VlJepaPredictor`:
//! - Verifies `64`-aligned `RMSNorm` + `SwiGLU` + no-bias `VlJepaPredictor` across `F32`, `F16`,
//!   and `Separated Q8_0` (`cosine >= 0.998`) in both unconditional (`query_384 = None`) and
//!   query-conditioned (`query_384 = Some(&s_q)`) modes.
//! - Verifies query conditioning actively steers the output `384d` BGE target representation.

use std::collections::HashMap;

use cerebro_infer::{
    pack::pack_safetensors_bytes, MmapWeights, PrecisionMode, VlJepaConfig, VlJepaPredictor,
};
use safetensors::{serialize, tensor::TensorView, Dtype};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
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
    dot / (na.sqrt() * nb.sqrt())
}

#[test]
fn vl_jepa_64_aligned_f32_f16_q8_parity_and_query_conditioning() {
    type RawBlob = (String, Vec<usize>, Vec<u8>);
    fn push_sin(
        blobs: &mut Vec<RawBlob>,
        name: String,
        shape: Vec<usize>,
        scale: f32,
        seed: usize,
    ) {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|i| (((i * 11 + seed) as f32) * 0.043).sin() * scale)
            .collect();
        blobs.push((name, shape, f32_bytes(&vals)));
    }
    fn push_ones(blobs: &mut Vec<RawBlob>, name: String, len: usize) {
        blobs.push((name, vec![len], f32_bytes(&vec![1.0f32; len])));
    }

    // Use real `64`-aligned `head_dim = 64` dimensions (`patch=128, query=64, hidden=128, heads=2, mlp=256, target=64`)
    // AND full `384d` target test!
    let cfg = VlJepaConfig {
        num_patches: 50,
        patch_dim: 128,
        query_dim: 384,
        hidden_dim: 128,
        num_layers: 4,
        num_heads: 2, // head_dim = 64!
        mlp_dim: 256,
        target_dim: 384,
        rms_norm_eps: 1e-6,
    };

    let mut blobs: Vec<RawBlob> = Vec::new();
    push_sin(&mut blobs, "uncond_query".into(), vec![128], 0.25, 1);
    push_sin(&mut blobs, "pos_embed".into(), vec![51, 128], 0.08, 2);
    push_sin(
        &mut blobs,
        "patch_in.weight".into(),
        vec![128, 128],
        0.12,
        3,
    );
    push_sin(
        &mut blobs,
        "query_in.weight".into(),
        vec![128, 384],
        0.15,
        4,
    );

    for l in 0..4 {
        let p = format!("blocks.{l}");
        push_ones(&mut blobs, format!("{p}.attn_norm.weight"), 128);
        for (idx, proj) in ["q_proj", "k_proj", "v_proj", "o_proj"].iter().enumerate() {
            push_sin(
                &mut blobs,
                format!("{p}.attn.{proj}.weight"),
                vec![128, 128],
                0.10,
                10 + l * 10 + idx,
            );
        }
        push_ones(&mut blobs, format!("{p}.mlp_norm.weight"), 128);
        push_sin(
            &mut blobs,
            format!("{p}.mlp.gate_proj.weight"),
            vec![256, 128],
            0.09,
            50 + l,
        );
        push_sin(
            &mut blobs,
            format!("{p}.mlp.up_proj.weight"),
            vec![256, 128],
            0.09,
            60 + l,
        );
        push_sin(
            &mut blobs,
            format!("{p}.mlp.down_proj.weight"),
            vec![128, 256],
            0.09,
            70 + l,
        );
    }

    push_ones(&mut blobs, "final_norm.weight".into(), 128);
    push_sin(
        &mut blobs,
        "out_proj.weight".into(),
        vec![384, 128],
        0.14,
        99,
    );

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

    let pred_f32 =
        VlJepaPredictor::new(MmapWeights::from_bytes(raw_st).unwrap(), cfg.clone()).unwrap();
    let pred_f16 =
        VlJepaPredictor::new(MmapWeights::from_bytes(f16_st).unwrap(), cfg.clone()).unwrap();
    let pred_q8 = VlJepaPredictor::new(MmapWeights::from_bytes(q8_st).unwrap(), cfg).unwrap();

    let patches: Vec<f32> = (0..50 * 128)
        .map(|i| ((i as f32) * 0.051).cos() * 0.6)
        .collect();
    let query_a: Vec<f32> = (0..384).map(|i| ((i as f32) * 0.09).sin()).collect();
    let query_b: Vec<f32> = (0..384).map(|i| ((i as f32) * 0.21 + 1.4).cos()).collect();

    // 1. Unconditional standalone image ingestion (`query_384 = None`).
    let out_f32_u = pred_f32.predict_from_patches(&patches, None).unwrap();
    let out_f16_u = pred_f16.predict_from_patches(&patches, None).unwrap();
    let out_q8_u = pred_q8.predict_from_patches(&patches, None).unwrap();

    assert_eq!(out_q8_u.embedding.len(), 384);
    assert_eq!(out_q8_u.pre_norm_latent.len(), 384);
    assert!(cosine(&out_f32_u.embedding, &out_f16_u.embedding) >= 0.9999);
    assert!(
        cosine(&out_f32_u.embedding, &out_q8_u.embedding) >= 0.998,
        "uncond F32 vs Q8_0 cos={}",
        cosine(&out_f32_u.embedding, &out_q8_u.embedding)
    );

    // 2. Query-conditioned prediction (`Some(&query_a)` vs `Some(&query_b)`).
    let out_f32_a = pred_f32
        .predict_from_patches(&patches, Some(&query_a))
        .unwrap();
    let out_q8_a = pred_q8
        .predict_from_patches(&patches, Some(&query_a))
        .unwrap();
    let out_q8_b = pred_q8
        .predict_from_patches(&patches, Some(&query_b))
        .unwrap();

    assert!(
        cosine(&out_f32_a.embedding, &out_q8_a.embedding) >= 0.998,
        "cond F32 vs Q8_0 cos={}",
        cosine(&out_f32_a.embedding, &out_q8_a.embedding)
    );
    // Distinct query vectors actively steer the predicted `384d` semantic target!
    assert!(
        cosine(&out_q8_a.embedding, &out_q8_b.embedding) < 0.9999,
        "query conditioning must steer output embedding"
    );
}
