//! Slice `I2` integration & parity tests for `ClipVitB32Encoder`:
//! 1. Deterministic synthetic dual-tower CLIP (`F32` vs `F16` vs `Q8_0`) testing non-square PNG
//!    aspect-preserving `CatmullRom` resize + center crop, 4D `[out, 3, P, P]` patch-stem flattening,
//!    `pre_layrnorm` spelling quirk, `encode_image_with_patches` spatial token export, and causal EOS text pooling.
//! 2. Local workstation `openai/clip-vit-base-patch32` (`0_CLIPModel/model.safetensors`) vision tower
//!    `F32` vs `Separated Q8_0` (`~151 MiB`) golden parity across `512d` embeddings and `[50 * 768]` patches.

use std::{collections::HashMap, io::Cursor, path::PathBuf};

use cerebro_infer::{
    models::clip::{ClipConfig, ClipTextConfig, ClipVisionConfig, ClipVitB32Encoder},
    pack::pack_safetensors_bytes,
    ClipBpeTokenizer, MmapWeights, PrecisionMode,
};
use image::{ImageFormat, Rgb, RgbImage};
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
    if na <= 0.0 || nb <= 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

fn make_test_png(width: u32, height: u32, variant: u8) -> Vec<u8> {
    let mut img = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 7 + u32::from(variant) * 53) % 256) as u8;
            let g = ((y * 11 + u32::from(variant) * 97) % 256) as u8;
            let b = (((x ^ y) * 13 + u32::from(variant) * 29) % 256) as u8;
            img.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    let mut buf = Vec::new();
    img.write_to(&mut Cursor::new(&mut buf), ImageFormat::Png)
        .unwrap();
    buf
}

fn minimal_clip_tokenizer() -> ClipBpeTokenizer {
    let vocab_json = br#"{
        "<|startoftext|>": 0,
        "<|endoftext|>": 1,
        "a</w>": 2,
        "diagram</w>": 3,
        "of</w>": 4,
        "cortex</w>": 5,
        "c": 6,
        "at</w>": 7,
        "cat</w>": 8
    }"#;
    let merges = "#version: 0.2\nc at</w>\n";
    ClipBpeTokenizer::from_vocab_and_merges(vocab_json, merges).unwrap()
}

#[test]
fn synthetic_clip_dual_tower_f32_f16_q8_and_patch_export_parity() {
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
            .map(|i| (((i * 5 + seed) as f32) * 0.07).sin() * scale)
            .collect();
        blobs.push((name, shape, f32_bytes(&vals)));
    }
    fn push_const(blobs: &mut Vec<RawBlob>, name: String, len: usize, val: f32) {
        blobs.push((name, vec![len], f32_bytes(&vec![val; len])));
    }

    let cfg = ClipConfig {
        projection_dim: 64,
        vision_config: ClipVisionConfig {
            hidden_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 1, // head_dim = 64
            intermediate_size: 128,
            image_size: 64,
            patch_size: 32, // 2x2 = 4 patches + CLS = 5 tokens; patch_in_dim = 3072
            layer_norm_eps: 1e-5,
        },
        text_config: ClipTextConfig {
            hidden_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 1, // head_dim = 64
            intermediate_size: 128,
            max_position_embeddings: 16,
            vocab_size: 16,
            layer_norm_eps: 1e-5,
        },
    };

    let mut blobs: Vec<RawBlob> = Vec::new();
    // Vision stem (explicitly 4D `[64, 3, 32, 32]` + OpenAI `pre_layrnorm` typo!).
    push_sin(
        &mut blobs,
        "vision_model.embeddings.class_embedding".into(),
        vec![64],
        0.2,
        1,
    );
    push_sin(
        &mut blobs,
        "vision_model.embeddings.patch_embedding.weight".into(),
        vec![64, 3, 32, 32],
        0.04,
        2,
    );
    push_sin(
        &mut blobs,
        "vision_model.embeddings.position_embedding.weight".into(),
        vec![5, 64],
        0.1,
        3,
    );
    push_const(
        &mut blobs,
        "vision_model.pre_layrnorm.weight".into(),
        64,
        1.0,
    );
    push_const(&mut blobs, "vision_model.pre_layrnorm.bias".into(), 64, 0.0);

    for l in 0..2 {
        let p = format!("vision_model.encoder.layers.{l}");
        push_const(&mut blobs, format!("{p}.layer_norm1.weight"), 64, 1.0);
        push_const(&mut blobs, format!("{p}.layer_norm1.bias"), 64, 0.0);
        for (idx, proj) in ["q_proj", "k_proj", "v_proj", "out_proj"]
            .iter()
            .enumerate()
        {
            push_sin(
                &mut blobs,
                format!("{p}.self_attn.{proj}.weight"),
                vec![64, 64],
                0.12,
                10 + l * 10 + idx,
            );
            push_const(&mut blobs, format!("{p}.self_attn.{proj}.bias"), 64, 0.01);
        }
        push_const(&mut blobs, format!("{p}.layer_norm2.weight"), 64, 1.0);
        push_const(&mut blobs, format!("{p}.layer_norm2.bias"), 64, 0.0);
        push_sin(
            &mut blobs,
            format!("{p}.mlp.fc1.weight"),
            vec![128, 64],
            0.1,
            30 + l,
        );
        push_const(&mut blobs, format!("{p}.mlp.fc1.bias"), 128, 0.0);
        push_sin(
            &mut blobs,
            format!("{p}.mlp.fc2.weight"),
            vec![64, 128],
            0.1,
            40 + l,
        );
        push_const(&mut blobs, format!("{p}.mlp.fc2.bias"), 64, 0.0);
    }
    push_const(
        &mut blobs,
        "vision_model.post_layernorm.weight".into(),
        64,
        1.0,
    );
    push_const(
        &mut blobs,
        "vision_model.post_layernorm.bias".into(),
        64,
        0.0,
    );
    push_sin(
        &mut blobs,
        "visual_projection.weight".into(),
        vec![64, 64],
        0.15,
        50,
    );

    // Text stem + causal Pre-LN blocks + EOS projection.
    push_sin(
        &mut blobs,
        "text_model.embeddings.token_embedding.weight".into(),
        vec![16, 64],
        0.3,
        60,
    );
    push_sin(
        &mut blobs,
        "text_model.embeddings.position_embedding.weight".into(),
        vec![16, 64],
        0.1,
        61,
    );
    for l in 0..2 {
        let p = format!("text_model.encoder.layers.{l}");
        push_const(&mut blobs, format!("{p}.layer_norm1.weight"), 64, 1.0);
        push_const(&mut blobs, format!("{p}.layer_norm1.bias"), 64, 0.0);
        for (idx, proj) in ["q_proj", "k_proj", "v_proj", "out_proj"]
            .iter()
            .enumerate()
        {
            push_sin(
                &mut blobs,
                format!("{p}.self_attn.{proj}.weight"),
                vec![64, 64],
                0.12,
                70 + l * 10 + idx,
            );
            push_const(&mut blobs, format!("{p}.self_attn.{proj}.bias"), 64, -0.01);
        }
        push_const(&mut blobs, format!("{p}.layer_norm2.weight"), 64, 1.0);
        push_const(&mut blobs, format!("{p}.layer_norm2.bias"), 64, 0.0);
        push_sin(
            &mut blobs,
            format!("{p}.mlp.fc1.weight"),
            vec![128, 64],
            0.1,
            90 + l,
        );
        push_const(&mut blobs, format!("{p}.mlp.fc1.bias"), 128, 0.0);
        push_sin(
            &mut blobs,
            format!("{p}.mlp.fc2.weight"),
            vec![64, 128],
            0.1,
            95 + l,
        );
        push_const(&mut blobs, format!("{p}.mlp.fc2.bias"), 64, 0.0);
    }
    push_const(
        &mut blobs,
        "text_model.final_layer_norm.weight".into(),
        64,
        1.0,
    );
    push_const(
        &mut blobs,
        "text_model.final_layer_norm.bias".into(),
        64,
        0.0,
    );
    push_sin(
        &mut blobs,
        "text_projection.weight".into(),
        vec![64, 64],
        0.15,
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

    let tok = minimal_clip_tokenizer();
    let enc_f32 = ClipVitB32Encoder::new(
        MmapWeights::from_bytes(raw_st).unwrap(),
        tok.clone(),
        cfg.clone(),
    )
    .unwrap();
    let enc_f16 = ClipVitB32Encoder::new(
        MmapWeights::from_bytes(f16_st).unwrap(),
        tok.clone(),
        cfg.clone(),
    )
    .unwrap();
    let enc_q8 = ClipVitB32Encoder::new(MmapWeights::from_bytes(q8_st).unwrap(), tok, cfg).unwrap();

    // Non-square `120 x 72` PNG exercises aspect-preserving bicubic resize -> `64x64` center crop.
    let png_a = make_test_png(120, 72, 1);
    let png_b = make_test_png(72, 120, 7);
    for png in [&png_a, &png_b] {
        let (v_f32, patches_f32) = enc_f32.encode_image_with_patches(png).unwrap();
        let v_f16 = enc_f16.encode_image(png).unwrap();
        let (v_q8, patches_q8) = enc_q8.encode_image_with_patches(png).unwrap();
        let v_q8_direct = enc_q8.encode_image(png).unwrap();

        assert_eq!(v_f32.len(), 64);
        assert_eq!(patches_f32.len(), 5 * 64);
        assert_eq!(v_q8, v_q8_direct);
        assert!(
            cosine(&v_f32, &v_f16) >= 0.9999,
            "CLIP image F32 vs F16 cosine={}",
            cosine(&v_f32, &v_f16)
        );
        assert!(
            cosine(&v_f32, &v_q8) >= 0.998,
            "CLIP image F32 vs Q8_0 cosine={}",
            cosine(&v_f32, &v_q8)
        );
        assert!(
            cosine(&patches_f32, &patches_q8) >= 0.998,
            "CLIP pre-pool patches F32 vs Q8_0 cosine={}",
            cosine(&patches_f32, &patches_q8)
        );
    }

    for prompt in ["a diagram of cortex", "cat"] {
        let t_f32 = enc_f32.encode_text(prompt).unwrap();
        let t_f16 = enc_f16.encode_text(prompt).unwrap();
        let t_q8 = enc_q8.encode_text(prompt).unwrap();
        assert!(
            cosine(&t_f32, &t_f16) >= 0.9999,
            "CLIP text F32 vs F16 cosine={}",
            cosine(&t_f32, &t_f16)
        );
        assert!(
            cosine(&t_f32, &t_q8) >= 0.998,
            "CLIP text F32 vs Q8_0 cosine={}",
            cosine(&t_f32, &t_q8)
        );
    }
}

#[test]
fn local_clip_vit_b32_vision_and_patches_f32_vs_q8_golden_parity() {
    let snap = PathBuf::from(
        "/home/andre/.cache/huggingface/hub/models--sentence-transformers--clip-ViT-B-32/snapshots/327ab6726d33c0e22f920c83f2ff9e4bd38ca37f/0_CLIPModel/model.safetensors",
    );
    if !snap.is_file() {
        eprintln!("skipping local CLIP ViT-B/32 golden test (cached checkpoint absent on CI)");
        return;
    }

    let raw_bytes = std::fs::read(&snap).unwrap();
    let q8_bytes = pack_safetensors_bytes(&raw_bytes, PrecisionMode::Q8_0).unwrap();
    let packed_mib = (q8_bytes.len() as f64) / (1024.0 * 1024.0);

    let tok = minimal_clip_tokenizer();
    let cfg = ClipConfig::vit_b32_default();
    let enc_f32 = ClipVitB32Encoder::new(
        MmapWeights::from_bytes(raw_bytes).unwrap(),
        tok.clone(),
        cfg.clone(),
    )
    .unwrap();
    let enc_q8 =
        ClipVitB32Encoder::new(MmapWeights::from_bytes(q8_bytes).unwrap(), tok, cfg).unwrap();

    let img_1 = make_test_png(320, 240, 1);
    let img_2 = make_test_png(240, 360, 9);

    let t0 = std::time::Instant::now();
    let (v1_q8, p1_q8) = enc_q8.encode_image_with_patches(&img_1).unwrap();
    let q8_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let (v1_f32, p1_f32) = enc_f32.encode_image_with_patches(&img_1).unwrap();

    let v2_q8 = enc_q8.encode_image(&img_2).unwrap();
    let v2_f32 = enc_f32.encode_image(&img_2).unwrap();

    assert_eq!(v1_q8.len(), 512);
    assert_eq!(p1_q8.len(), 50 * 768);

    let cos_v1 = cosine(&v1_f32, &v1_q8);
    let cos_p1 = cosine(&p1_f32, &p1_q8);
    let cos_v2 = cosine(&v2_f32, &v2_q8);

    eprintln!(
        "[CLIP ViT-B/32 Golden Parity] packed={packed_mib:.2} MiB (from 577.2 MiB) | img1 cos={cos_v1:.6} patches_50x768 cos={cos_p1:.6} | img2 cos={cos_v2:.6} | Q8 encode={q8_ms:.2} ms"
    );

    assert!(
        cos_v1 >= 0.998 && cos_v2 >= 0.998,
        "CLIP ViT-B/32 512d F32 vs Q8_0 cosine dropped below 0.998: {cos_v1}, {cos_v2}"
    );
    assert!(
        cos_p1 >= 0.998,
        "CLIP ViT-B/32 [50, 768] patches F32 vs Q8_0 cosine dropped below 0.998: {cos_p1}"
    );
}
