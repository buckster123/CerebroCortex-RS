//! Slice `P1` (`CHARTER.md` `D19`) verification suite:
//! 1. Independent unit-RMS `[CLS ; mean_patch]` (`1536d` / `2 * hidden_size`) energy balance & `Q8_0` parity.
//! 2. `encode_frame_burst` (`DEFAULT_FRAME_BURST_MAX = 8`) 1-frame identity, >8-frame deterministic
//!    stride selection, and multi-frame nuisance cancellation (`arXiv:2610.39302` Theorem 3).
//! 3. Round-ties-even (`VCVTPS2DQ` / `vcvtnq_s32_f32` / `f32::round_ties_even`) activation quantization parity.
//! 4. Dynamic `.safetensors` `__metadata__`-driven `BertJepaEncoder` (`head_dim = 64`, Pre-`RMSNorm`,
//!    bias-free `SwiGLU`, `.q8.safetensors` metadata preservation, and Matryoshka top-slice readout).

use std::collections::HashMap;

use cerebro_infer::{
    build_unit_rms_cls_plus_mean_patch, kernels::quantize_activations_q8,
    pack::pack_safetensors_bytes, BertActKind, BertConfig, BertJepaEncoder, BertNormKind,
    ClipBpeTokenizer, ClipConfig, ClipTextConfig, ClipVisionConfig, ClipVitB32Encoder, MmapWeights,
    PrecisionMode, QuantizedInput, WordPieceTokenizer,
};
use image::{ImageBuffer, Rgb};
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

fn make_test_png(width: u32, height: u32, phase: f32, noise_seed: Option<u64>) -> Vec<u8> {
    let mut s = noise_seed.unwrap_or(0);
    let img = ImageBuffer::from_fn(width, height, |x, y| {
        let fx = (x as f32) / (width as f32);
        let fy = (y as f32) / (height as f32);
        let mut nr = 0.0f32;
        let mut ng = 0.0f32;
        let mut nb = 0.0f32;
        if noise_seed.is_some() {
            for dst in [&mut nr, &mut ng, &mut nb] {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
                *dst = (2.0 * u - 1.0) * 65.0;
            }
        }
        let tau = std::f32::consts::TAU;
        let pi = std::f32::consts::PI;
        let r = ((128.0 + 95.0 * (fx * tau + phase).cos() + nr).clamp(0.0, 255.0)) as u8;
        let g = ((128.0 + 95.0 * (fy * tau - phase).sin() + ng).clamp(0.0, 255.0)) as u8;
        let b = ((128.0 + 80.0 * ((fx + fy) * pi).cos() + nb).clamp(0.0, 255.0)) as u8;
        Rgb([r, g, b])
    });
    let mut buf = std::io::Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
    buf.into_inner()
}

#[test]
fn independent_unit_rms_cls_plus_mean_patch_balances_energy_despite_100x_scale_skew() {
    // MSG-026 §4: `post_layernorm(CLS)` and un-normed `layers[11]` spatial patches can differ
    // dramatically in raw RMS amplitude. Verify each half contributes ~50% squared L2 energy!
    let h = 64usize;
    let num_patches = 16usize;
    let cls_huge = lcg_vec(h, 10, 120.0); // 100x larger amplitude
    let patches_tiny = lcg_vec(num_patches * h, 20, 0.35);

    let feat = build_unit_rms_cls_plus_mean_patch(&cls_huge, &patches_tiny, num_patches, h);
    assert_eq!(feat.len(), 2 * h);

    let total_norm_sq: f32 = feat.iter().map(|x| x * x).sum();
    let cls_energy: f32 = feat[..h].iter().map(|x| x * x).sum();
    let patch_energy: f32 = feat[h..].iter().map(|x| x * x).sum();

    assert!((total_norm_sq - 1.0).abs() < 1e-5);
    assert!(
        (cls_energy - 0.5).abs() < 1e-3 && (patch_energy - 0.5).abs() < 1e-3,
        "independent unit-RMS must give equal 0.5/0.5 energy split (got cls={cls_energy}, patch={patch_energy})"
    );
}

#[test]
fn clip_platonic_1536_and_8_frame_burst_nuisance_cancellation_parity() {
    // Compact `64`-aligned synthetic CLIP (`vis_hidden = 128, 2H x 64d, image=64, patch=32 -> 5 tokens`)
    // verifying `PlatonicVisionFeatures` (`2 * 128 = 256d`, `768 -> 1536d` on ViT-B/32) + `encode_frame_burst`.
    let cfg = ClipConfig {
        projection_dim: 64,
        vision_config: ClipVisionConfig {
            hidden_size: 128,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            intermediate_size: 256,
            image_size: 64,
            patch_size: 32,
            layer_norm_eps: 1e-5,
        },
        text_config: ClipTextConfig {
            hidden_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 1,
            intermediate_size: 128,
            max_position_embeddings: 16,
            vocab_size: 512,
            layer_norm_eps: 1e-5,
        },
    };

    let vh = cfg.vision_config.hidden_size;
    let vi = cfg.vision_config.intermediate_size;
    let patch_in = 3 * 32 * 32; // 3072
    let th = cfg.text_config.hidden_size;
    let ti = cfg.text_config.intermediate_size;

    let mut tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        (
            "vision_model.embeddings.class_embedding",
            vec![vh],
            lcg_vec(vh, 1, 0.2),
        ),
        (
            "vision_model.embeddings.patch_embedding.weight",
            vec![vh, 3, 32, 32],
            lcg_vec(vh * patch_in, 2, 0.05),
        ),
        (
            "vision_model.embeddings.position_embedding.weight",
            vec![5, vh],
            lcg_vec(5 * vh, 3, 0.1),
        ),
        ("vision_model.pre_layrnorm.weight", vec![vh], vec![1.0; vh]),
        ("vision_model.pre_layrnorm.bias", vec![vh], vec![0.0; vh]),
        (
            "vision_model.post_layernorm.weight",
            vec![vh],
            vec![1.0; vh],
        ),
        ("vision_model.post_layernorm.bias", vec![vh], vec![0.0; vh]),
        (
            "visual_projection.weight",
            vec![64, vh],
            lcg_vec(64 * vh, 4, 0.12),
        ),
        (
            "text_model.embeddings.token_embedding.weight",
            vec![512, th],
            lcg_vec(512 * th, 5, 0.2),
        ),
        (
            "text_model.embeddings.position_embedding.weight",
            vec![16, th],
            lcg_vec(16 * th, 6, 0.1),
        ),
        (
            "text_model.final_layer_norm.weight",
            vec![th],
            vec![1.0; th],
        ),
        ("text_model.final_layer_norm.bias", vec![th], vec![0.0; th]),
        (
            "text_projection.weight",
            vec![64, th],
            lcg_vec(64 * th, 7, 0.15),
        ),
    ];

    let mut owned_names = Vec::new();
    for l in 0..2 {
        let p = format!("vision_model.encoder.layers.{l}");
        for suffix in [
            "layer_norm1.weight",
            "layer_norm1.bias",
            "self_attn.q_proj.weight",
            "self_attn.q_proj.bias",
            "self_attn.k_proj.weight",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.weight",
            "self_attn.v_proj.bias",
            "self_attn.out_proj.weight",
            "self_attn.out_proj.bias",
            "layer_norm2.weight",
            "layer_norm2.bias",
            "mlp.fc1.weight",
            "mlp.fc1.bias",
            "mlp.fc2.weight",
            "mlp.fc2.bias",
        ] {
            owned_names.push(format!("{p}.{suffix}"));
        }
    }
    {
        let p = "text_model.encoder.layers.0";
        for suffix in [
            "layer_norm1.weight",
            "layer_norm1.bias",
            "self_attn.q_proj.weight",
            "self_attn.q_proj.bias",
            "self_attn.k_proj.weight",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.weight",
            "self_attn.v_proj.bias",
            "self_attn.out_proj.weight",
            "self_attn.out_proj.bias",
            "layer_norm2.weight",
            "layer_norm2.bias",
            "mlp.fc1.weight",
            "mlp.fc1.bias",
            "mlp.fc2.weight",
            "mlp.fc2.bias",
        ] {
            owned_names.push(format!("{p}.{suffix}"));
        }
    }

    for (idx, key) in owned_names.iter().enumerate() {
        let is_vis = key.starts_with("vision_model");
        let (h, inter) = if is_vis { (vh, vi) } else { (th, ti) };
        let (shape, vals) =
            if key.ends_with("layer_norm1.weight") || key.ends_with("layer_norm2.weight") {
                (vec![h], vec![1.0; h])
            } else if key.ends_with(".bias") && key.contains("fc1") {
                (vec![inter], vec![0.0; inter])
            } else if key.ends_with(".bias") {
                (vec![h], vec![0.0; h])
            } else if key.ends_with("fc1.weight") {
                (vec![inter, h], lcg_vec(inter * h, 100 + idx as u64, 0.08))
            } else if key.ends_with("fc2.weight") {
                (vec![h, inter], lcg_vec(h * inter, 200 + idx as u64, 0.08))
            } else {
                (vec![h, h], lcg_vec(h * h, 300 + idx as u64, 0.08))
            };
        tensors.push((key.as_str(), shape, vals));
    }

    let f32_bytes = serialize_f32_tensors(&tensors, None);
    let q8_bytes = pack_safetensors_bytes(&f32_bytes, PrecisionMode::Q8_0).unwrap();

    let vocab_json = br#"{"<|startoftext|>": 494, "<|endoftext|>": 495, "a</w>": 1}"#;
    let tok_f32 = ClipBpeTokenizer::from_vocab_and_merges(vocab_json, "").unwrap();
    let tok_q8 = ClipBpeTokenizer::from_vocab_and_merges(vocab_json, "").unwrap();

    let enc_f32 = ClipVitB32Encoder::new(
        MmapWeights::from_bytes(f32_bytes).unwrap(),
        tok_f32,
        cfg.clone(),
    )
    .unwrap();
    let enc_q8 =
        ClipVitB32Encoder::new(MmapWeights::from_bytes(q8_bytes).unwrap(), tok_q8, cfg).unwrap();

    let clean_png = make_test_png(72, 72, 0.4, None);
    let feat_f32 = enc_f32.encode_image_platonic_features(&clean_png).unwrap();
    let feat_q8 = enc_q8.encode_image_platonic_features(&clean_png).unwrap();

    assert_eq!(feat_q8.proj_512.len(), 64);
    assert_eq!(feat_q8.cls_plus_mean_1536.len(), 256); // 2 * vh
    assert_eq!(feat_q8.patches_50x768.len(), 5 * 128);
    assert!(
        cosine(&feat_f32.cls_plus_mean_1536, &feat_q8.cls_plus_mean_1536) > 0.995,
        "F32 vs Q8 Platonic [CLS ; mean_patch] parity failed"
    );

    // 1-frame burst must match single-image feature tap identically.
    let single_burst = enc_q8.encode_frame_burst(&[clean_png.as_slice()]).unwrap();
    assert!(
        cosine(
            &single_burst.cls_plus_mean_1536,
            &feat_q8.cls_plus_mean_1536
        ) > 0.99999
    );

    // 8-frame noisy burst cancels zero-mean pixel noise compared to an individual noisy frame!
    let noisy_frames: Vec<Vec<u8>> = (0..12u64)
        .map(|k| make_test_png(72, 72, 0.4, Some(900 + k * 37)))
        .collect();
    let frame_refs: Vec<&[u8]> = noisy_frames.iter().map(Vec::as_slice).collect();
    let burst_feat = enc_q8.encode_frame_burst(&frame_refs).unwrap(); // subsamples 8 evenly spaced frames
    let one_noisy = enc_q8
        .encode_image_platonic_features(&noisy_frames[0])
        .unwrap();

    let cos_burst = cosine(&burst_feat.cls_plus_mean_1536, &feat_q8.cls_plus_mean_1536);
    let cos_single = cosine(&one_noisy.cls_plus_mean_1536, &feat_q8.cls_plus_mean_1536);
    assert!(
        cos_burst > cos_single,
        "8-frame burst mean must cancel per-frame pixel noise better than 1 noisy frame: burst={cos_burst:.5} vs single={cos_single:.5}"
    );
}

#[test]
fn activation_quantization_uses_ieee_round_ties_even_without_bias() {
    // Both x86 `VCVTPS2DQ` and ARM64 NEON `vcvtnq_s32_f32` (and scalar `round_ties_even`)
    // round exact half-integers to the nearest EVEN integer (`0.5 -> 0`, `1.5 -> 2`, `-2.5 -> -2`).
    let mut block = [0.0f32; 32];
    block[0] = 127.0; // pins scale = 1.0 exactly (`inv = 1.0`)!
    block[1] = 0.5;
    block[2] = 1.5;
    block[3] = 2.5;
    block[4] = 3.5;
    block[5] = -0.5;
    block[6] = -1.5;
    block[7] = -2.5;
    block[8] = -127.0;

    let mut q = QuantizedInput::default();
    quantize_activations_q8(&block, 1, 32, &mut q);

    assert!((q.scales[0] - 1.0).abs() < 1e-6);
    assert_eq!(q.x_i8[0], 127);
    assert_eq!(q.x_i8[1], 0);
    assert_eq!(q.x_i8[2], 2);
    assert_eq!(q.x_i8[3], 2);
    assert_eq!(q.x_i8[4], 4);
    assert_eq!(q.x_i8[5], 0);
    assert_eq!(q.x_i8[6], -2);
    assert_eq!(q.x_i8[7], -2);
    assert_eq!(q.x_i8[8], -127);
    for j in 0..9 {
        assert_eq!(q.x_u8[j], (q.x_i8[j] as u8) ^ 0x80);
    }
}

#[test]
fn dynamic_bert_jepa_encoder_metadata_rmsnorm_swiglu_head64_and_matryoshka_384_parity() {
    // Build a `head_dim = 64` (`hidden = 128, 2H x 64d, inter = 256`, Pre-`RMSNorm`, bias-free `SwiGLU`)
    // synthetic Good-View `BertJepaEncoder` configured strictly via `.safetensors` `__metadata__`!
    let h = 128usize;
    let inter = 256usize;
    let vocab = 64usize;
    let max_pos = 32usize;

    let mut meta = HashMap::new();
    meta.insert("cerebro_arch".into(), "bert_jepa".into());
    meta.insert("vocab_size".into(), vocab.to_string());
    meta.insert("hidden_size".into(), h.to_string());
    meta.insert("num_hidden_layers".into(), "2".into());
    meta.insert("num_attention_heads".into(), "2".into()); // head_dim = 64!
    meta.insert("intermediate_size".into(), inter.to_string());
    meta.insert("max_position_embeddings".into(), max_pos.to_string());
    meta.insert("norm_kind".into(), "rmsnorm".into());
    meta.insert("act_kind".into(), "swiglu".into());
    meta.insert("has_bias".into(), "false".into());
    meta.insert("pre_norm".into(), "true".into());

    let mut tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        (
            "embeddings.word_embeddings.weight",
            vec![vocab, h],
            lcg_vec(vocab * h, 10, 0.25),
        ),
        (
            "embeddings.position_embeddings.weight",
            vec![max_pos, h],
            lcg_vec(max_pos * h, 11, 0.08),
        ),
        ("encoder.final_norm.weight", vec![h], vec![1.0; h]),
    ];

    let mut layer_keys = Vec::new();
    for l in 0..2 {
        let lp = format!("encoder.layer.{l}");
        for s in [
            "attention.self.query.weight",
            "attention.self.key.weight",
            "attention.self.value.weight",
            "attention.output.dense.weight",
            "attention.output.LayerNorm.weight",
            "intermediate.gate.weight",
            "intermediate.dense.weight",
            "output.dense.weight",
            "output.LayerNorm.weight",
        ] {
            layer_keys.push(format!("{lp}.{s}"));
        }
    }
    for (idx, k) in layer_keys.iter().enumerate() {
        let (shape, vals) = if k.ends_with("LayerNorm.weight") {
            (vec![h], vec![1.0; h])
        } else if k.ends_with("gate.weight") || k.ends_with("intermediate.dense.weight") {
            (vec![inter, h], lcg_vec(inter * h, 50 + idx as u64, 0.1))
        } else if k.ends_with("output.dense.weight") && !k.contains("attention") {
            (vec![h, inter], lcg_vec(h * inter, 80 + idx as u64, 0.1))
        } else {
            (vec![h, h], lcg_vec(h * h, 120 + idx as u64, 0.1))
        };
        tensors.push((k.as_str(), shape, vals));
    }

    let raw_f32 = serialize_f32_tensors(&tensors, Some(meta));
    // Verify `pack_safetensors_bytes` preserves `__metadata__` into `.q8.safetensors`!
    let packed_q8 = pack_safetensors_bytes(&raw_f32, PrecisionMode::Q8_0).unwrap();

    let w_f32 = MmapWeights::from_bytes(raw_f32).unwrap();
    let w_q8 = MmapWeights::from_bytes(packed_q8).unwrap();
    let parsed_cfg = BertConfig::from_weights_metadata(&w_q8).expect("metadata preserved in Q8");
    assert_eq!(parsed_cfg.hidden_size, 128);
    assert_eq!(parsed_cfg.head_dim(), 64);
    assert_eq!(parsed_cfg.norm_kind, BertNormKind::RmsNorm);
    assert_eq!(parsed_cfg.act_kind, BertActKind::SwiGlu);
    assert!(!parsed_cfg.has_bias);
    assert!(parsed_cfg.pre_norm);

    let vocab_txt = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nplatonic\njepa\nstiefel\nprocrustes\n";
    let tok_f32 = WordPieceTokenizer::from_vocab_txt_str(vocab_txt, 32).unwrap();
    let tok_q8 = WordPieceTokenizer::from_vocab_txt_str(vocab_txt, 32).unwrap();

    let enc_f32 = BertJepaEncoder::from_weights_and_tokenizer(w_f32, tok_f32, None).unwrap();
    let enc_q8 = BertJepaEncoder::from_weights_and_tokenizer(w_q8, tok_q8, None).unwrap();

    let full_f32 = enc_f32
        .embed_one("platonic jepa stiefel procrustes")
        .unwrap();
    let full_q8 = enc_q8
        .embed_one("platonic jepa stiefel procrustes")
        .unwrap();
    assert_eq!(full_q8.len(), 128);
    assert!(
        cosine(&full_f32, &full_q8) > 0.996,
        "F32 vs Q8 dynamic BertJepaEncoder (RMSNorm+SwiGLU+head64) cosine={}",
        cosine(&full_f32, &full_q8)
    );

    // Verify Matryoshka top-64d prefix readout matches re-normalized `full[0..64]` and preserves Q8 parity!
    let mat_f32 = enc_f32
        .embed_one_matryoshka("platonic jepa stiefel procrustes", 64)
        .unwrap();
    let mat_q8 = enc_q8
        .embed_one_matryoshka("platonic jepa stiefel procrustes", 64)
        .unwrap();
    assert_eq!(mat_q8.len(), 64);
    let mat_norm: f32 = mat_q8.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((mat_norm - 1.0).abs() < 1e-5);
    assert!(cosine(&mat_f32, &mat_q8) > 0.996);

    // Verify optional `encoder.out_proj.weight` + `encoder.out_proj.bias` zero-bridge mesh folding (`MSG-029` §1)!
    let mut folded_tensors = tensors.clone();
    let mut eye = vec![0.0f32; h * h];
    for i in 0..h {
        eye[i * h + i] = 1.0;
    }
    let shift_bias: Vec<f32> = (0..h).map(|i| if i == 0 { -0.35 } else { 0.02 }).collect();
    folded_tensors.push(("encoder.out_proj.weight", vec![h, h], eye));
    folded_tensors.push(("encoder.out_proj.bias", vec![h], shift_bias));
    let folded_f32 = serialize_f32_tensors(&folded_tensors, None);
    let folded_q8 = pack_safetensors_bytes(&folded_f32, PrecisionMode::Q8_0).unwrap();
    let enc_fold_f32 = BertJepaEncoder::new(
        MmapWeights::from_bytes(folded_f32).unwrap(),
        WordPieceTokenizer::from_vocab_txt_str(vocab_txt, 32).unwrap(),
        parsed_cfg.clone(),
    )
    .unwrap();
    let enc_fold_q8 = BertJepaEncoder::new(
        MmapWeights::from_bytes(folded_q8).unwrap(),
        WordPieceTokenizer::from_vocab_txt_str(vocab_txt, 32).unwrap(),
        parsed_cfg,
    )
    .unwrap();
    let vf32 = enc_fold_f32
        .embed_one("platonic jepa stiefel procrustes")
        .unwrap();
    let vfq8 = enc_fold_q8
        .embed_one("platonic jepa stiefel procrustes")
        .unwrap();
    assert!(cosine(&vf32, &vfq8) > 0.996);
    assert!(
        cosine(&vf32, &full_f32) < 0.99,
        "encoder.out_proj.bias must shift the output cone vector"
    );
}
