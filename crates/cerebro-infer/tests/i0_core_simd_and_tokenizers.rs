use std::collections::HashMap;

use cerebro_infer::{
    active_simd_backend,
    kernels::{
        add_and_layer_norm_inplace, flash_attention_cpu, gelu_erf_scalar, l2_normalize_inplace,
        layer_norm, matmul_q8_with_backend, quantize_activations_q8, quick_gelu_scalar, rms_norm,
        swiglu,
    },
    pack_safetensors_file_to_q8, ArenaPool, ClipBpeTokenizer, MmapWeights, QuantizedInput,
    SimdBackend, WordPieceTokenizer,
};
use safetensors::{serialize, tensor::TensorView, Dtype};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn pack_q8_enforces_64_byte_mmap_alignment_and_flattens_4d_patch_stem() {
    let dir = tempfile::tempdir().unwrap();
    let src_path = dir.path().join("raw.safetensors");
    let dst_path = dir.path().join("packed.q8.safetensors");

    let dense: Vec<f32> = (0..(64 * 128))
        .map(|i| ((i as f32) * 0.013).sin())
        .collect();
    let patch4d: Vec<f32> = (0..(16 * 3 * 4 * 8))
        .map(|i| ((i as f32) * 0.021).cos() * 0.5)
        .collect();
    let word_emb: Vec<f32> = (0..(10 * 64)).map(|i| (i as f32) * 0.005 - 1.0).collect();
    let ln_w: Vec<f32> = (0..64).map(|i| 1.0 + (i as f32) * 0.001).collect();
    let pos_ids_i64 = vec![0u8; 10 * 8];

    let dense_b = f32_bytes(&dense);
    let patch_b = f32_bytes(&patch4d);
    let emb_b = f32_bytes(&word_emb);
    let ln_b = f32_bytes(&ln_w);

    let mut map = HashMap::new();
    map.insert(
        "encoder.layer.0.dense.weight".to_string(),
        TensorView::new(Dtype::F32, vec![64, 128], &dense_b).unwrap(),
    );
    map.insert(
        "vision_model.embeddings.patch_embedding.weight".to_string(),
        TensorView::new(Dtype::F32, vec![16, 3, 4, 8], &patch_b).unwrap(),
    );
    map.insert(
        "embeddings.word_embeddings.weight".to_string(),
        TensorView::new(Dtype::F32, vec![10, 64], &emb_b).unwrap(),
    );
    map.insert(
        "encoder.layer.0.LayerNorm.weight".to_string(),
        TensorView::new(Dtype::F32, vec![64], &ln_b).unwrap(),
    );
    map.insert(
        "embeddings.position_ids".to_string(),
        TensorView::new(Dtype::I64, vec![1, 10], &pos_ids_i64).unwrap(),
    );

    let raw_bytes = serialize(&map, None).unwrap();
    std::fs::write(&src_path, raw_bytes).unwrap();

    pack_safetensors_file_to_q8(&src_path, &dst_path).unwrap();
    let weights = MmapWeights::open(&dst_path).unwrap();

    // MSG-020 Guard #1: `(8 + header_len) % 64 == 0` and every `% 64 == 0` `.q8` matrix is 64-byte aligned!
    assert_eq!(weights.data_base_offset() % 64, 0);
    let q8_dense = weights.q8_matrix("encoder.layer.0.dense.weight").unwrap();
    assert_eq!((q8_dense.out_dim, q8_dense.in_dim), (64, 128));
    assert!(
        q8_dense.is_64_byte_aligned(),
        "mmap .q8 matrix must start on a 64-byte cache line"
    );

    // MSG-019 #1: 4D ViT `patch_embedding.weight [16, 3, 4, 8]` flattened to `[16, 96]` Q8_0!
    let q8_patch = weights
        .q8_matrix("vision_model.embeddings.patch_embedding.weight")
        .unwrap();
    assert_eq!((q8_patch.out_dim, q8_patch.in_dim), (16, 96));

    // Lookup table preserved as 2D F16 (`!contains(".q8")`) and decodes accurately.
    assert!(!weights.contains("embeddings.word_embeddings.weight.q8"));
    let mut row3 = [0.0f32; 64];
    weights
        .copy_embedding_row("embeddings.word_embeddings.weight", 3, &mut row3)
        .unwrap();
    for j in 0..64 {
        assert!((row3[j] - word_emb[3 * 64 + j]).abs() < 2e-3);
    }

    // 1D LayerNorm preserved as exact F32, and dead I64 `position_ids` stripped.
    let loaded_ln = weights
        .load_f32_vec(&["encoder.layer.0.LayerNorm.weight"])
        .unwrap();
    assert_eq!(loaded_ln, ln_w);
    assert!(!weights.contains("embeddings.position_ids"));
}

#[test]
fn simd_backends_agree_on_even_odd_and_saturation_q8_gemm() {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512vnni") {
        assert_eq!(active_simd_backend(), SimdBackend::Avx512Vnni);
    }

    // Test both even-block (`K = 384`, 12 blocks = 6 AVX-512 pairs) and odd-block (`K = 96`, 3 blocks = 1 pair + tail)
    // plus unaligned output row counts (`N = 7`, `4 + 3`).
    for (m_rows, n_cols, k_dim, saturate) in
        [(5, 7, 384, false), (3, 5, 96, false), (2, 5, 384, true)]
    {
        let x: Vec<f32> = if saturate {
            vec![1.0f32; m_rows * k_dim]
        } else {
            (0..(m_rows * k_dim))
                .map(|i| ((i as f32) * 0.173).sin() * 2.5)
                .collect()
        };
        let w: Vec<f32> = if saturate {
            vec![1.0f32; n_cols * k_dim]
        } else {
            (0..(n_cols * k_dim))
                .map(|i| ((i as f32) * 0.097).cos() * 1.4)
                .collect()
        };
        let bias: Vec<f32> = (0..n_cols).map(|r| (r as f32) * 0.15 - 0.3).collect();

        let w_bytes = f32_bytes(&w);
        let mut map = HashMap::new();
        map.insert(
            "proj.weight".to_string(),
            TensorView::new(Dtype::F32, vec![n_cols, k_dim], &w_bytes).unwrap(),
        );
        let packed =
            cerebro_infer::pack_safetensors_bytes_to_q8(&serialize(&map, None).unwrap()).unwrap();
        let mmap = MmapWeights::from_bytes(packed).unwrap();
        let q8_w = mmap.q8_matrix("proj.weight").unwrap();

        let mut q_in = QuantizedInput::with_capacity(m_rows * k_dim);
        quantize_activations_q8(&x, m_rows, k_dim, &mut q_in);

        let mut out_scalar = vec![0.0f32; m_rows * n_cols];
        matmul_q8_with_backend(
            SimdBackend::Scalar,
            &q_in,
            &q8_w,
            Some(&bias),
            &mut out_scalar,
        );

        let mut out_avx2 = vec![0.0f32; m_rows * n_cols];
        matmul_q8_with_backend(
            SimdBackend::Avx2Fma,
            &q_in,
            &q8_w,
            Some(&bias),
            &mut out_avx2,
        );

        let mut out_avx512 = vec![0.0f32; m_rows * n_cols];
        matmul_q8_with_backend(
            SimdBackend::Avx512Vnni,
            &q_in,
            &q8_w,
            Some(&bias),
            &mut out_avx512,
        );

        for i in 0..out_scalar.len() {
            let tol = 1e-3 * out_scalar[i].abs().max(1.0);
            assert!(
                (out_avx2[i] - out_scalar[i]).abs() <= tol,
                "AVX2 mismatch at {i} (K={k_dim}, sat={saturate}): avx2={} vs scalar={}",
                out_avx2[i],
                out_scalar[i]
            );
            assert!(
                (out_avx512[i] - out_scalar[i]).abs() <= tol,
                "AVX512_VNNI mismatch at {i} (K={k_dim}, sat={saturate}): avx512={} vs scalar={}",
                out_avx512[i],
                out_scalar[i]
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn naive_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
    valid_len: usize,
    causal: bool,
) -> Vec<f32> {
    let hidden = num_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; seq_len * hidden];
    for i in 0..valid_len {
        let j_lim = if causal { i + 1 } else { valid_len };
        for h in 0..num_heads {
            let off = h * head_dim;
            let mut scores = Vec::with_capacity(j_lim);
            let mut max_s = f32::NEG_INFINITY;
            for j in 0..j_lim {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[i * hidden + off + d] * k[j * hidden + off + d];
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let exps: Vec<f32> = scores.into_iter().map(|s| (s - max_s).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (j, &w) in exps.iter().enumerate() {
                    acc += (w / sum_e) * v[j * hidden + off + d];
                }
                out[i * hidden + off + d] = acc;
            }
        }
    }
    out
}

#[test]
fn flash_attention_cpu_32_and_64_match_naive_softmax_and_norms_work() {
    // 1. Bidirectional masked `HEAD_DIM = 32` (`BGE-small` shape: 12 heads * 32 = 384).
    let (seq, heads, hd, valid) = (15, 12, 32, 11);
    let q: Vec<f32> = (0..(seq * heads * hd))
        .map(|i| ((i as f32) * 0.07).sin())
        .collect();
    let k: Vec<f32> = (0..(seq * heads * hd))
        .map(|i| ((i as f32) * 0.11).cos())
        .collect();
    let v: Vec<f32> = (0..(seq * heads * hd))
        .map(|i| ((i as f32) * 0.05).sin() * 0.8)
        .collect();
    let mut out_flash = vec![0.0f32; seq * heads * hd];
    flash_attention_cpu::<32>(&q, &k, &v, seq, heads, valid, false, &mut out_flash);
    let out_ref = naive_attention(&q, &k, &v, seq, heads, hd, valid, false);
    for i in 0..out_ref.len() {
        assert!((out_flash[i] - out_ref[i]).abs() < 1e-5, "idx {i}");
    }

    // 2. Causal `HEAD_DIM = 64` (`CLIP Text` shape: 8 heads * 64 = 512).
    let (seq2, heads2, hd2) = (13, 8, 64);
    let q2: Vec<f32> = (0..(seq2 * heads2 * hd2))
        .map(|i| ((i as f32) * 0.09).cos())
        .collect();
    let k2: Vec<f32> = (0..(seq2 * heads2 * hd2))
        .map(|i| ((i as f32) * 0.03).sin())
        .collect();
    let v2: Vec<f32> = (0..(seq2 * heads2 * hd2))
        .map(|i| ((i as f32) * 0.13).cos())
        .collect();
    let mut out_flash2 = vec![0.0f32; seq2 * heads2 * hd2];
    flash_attention_cpu::<64>(&q2, &k2, &v2, seq2, heads2, seq2, true, &mut out_flash2);
    let out_ref2 = naive_attention(&q2, &k2, &v2, seq2, heads2, hd2, seq2, true);
    for i in 0..out_ref2.len() {
        assert!((out_flash2[i] - out_ref2[i]).abs() < 1e-5, "idx {i}");
    }

    // 3. Norms, activations & ArenaPool overflow lease.
    let mut ln_out = [0.0f32; 4];
    layer_norm(
        &[1.0, 2.0, 3.0, 4.0],
        4,
        &[1.0; 4],
        &[0.0; 4],
        1e-12,
        &mut ln_out,
    );
    assert!(ln_out.iter().sum::<f32>().abs() < 1e-5);

    let mut res_x = [1.0f32, 2.0, 3.0, 4.0];
    add_and_layer_norm_inplace(
        &mut res_x,
        &[0.5, 0.5, 0.5, 0.5],
        4,
        &[1.0; 4],
        &[0.0; 4],
        1e-12,
    );
    assert!(res_x.iter().sum::<f32>().abs() < 1e-5);

    let mut rms_out = [0.0f32; 4];
    rms_norm(&[2.0, 2.0, 2.0, 2.0], 4, &[1.0; 4], 1e-6, &mut rms_out);
    assert!((rms_out[0] - 1.0).abs() < 1e-5);

    assert!((gelu_erf_scalar(0.0)).abs() < 1e-7);
    assert!((gelu_erf_scalar(1.0) - 0.841_344_7).abs() < 1e-6);
    assert!((quick_gelu_scalar(1.0) - 0.845_795_7).abs() < 1e-5);

    let mut swi = [0.0f32; 2];
    swiglu(&[0.0, 1.0], &[5.0, 2.0], &mut swi);
    assert!(swi[0].abs() < 1e-7 && (swi[1] - 1.462_117_2).abs() < 1e-5);

    let mut unit = [3.0f32, 4.0];
    l2_normalize_inplace(&mut unit);
    assert!((unit[0] - 0.6).abs() < 1e-6 && (unit[1] - 0.8).abs() < 1e-6);

    let pool = ArenaPool::new();
    let _l1 = pool.acquire();
    let _l2 = pool.acquire();
    let _l3 = pool.acquire();
    let _l4 = pool.acquire();
    let mut l5 = pool.acquire(); // non-blocking overflow slot
    l5.hidden_a.push(42.0);
    assert_eq!(l5.hidden_a[0], 42.0);
}

#[test]
fn wordpiece_and_clip_bpe_tokenizers_handle_unicode_norwegian_code_and_merges() {
    let vocab_txt =
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\nrust\n##ing\nvec\n<\nf32\n>\n:\nvagsbygd\næ\nø\na\n中\n文\n";
    let wp = WordPieceTokenizer::from_vocab_txt_str(vocab_txt, 16).unwrap();

    // `Vågsbygd`: `å` decomposes in NFD (`a + U+030A`) -> `a`, while `æ` and `ø` stay `æ`, `ø`!
    let ids = wp.encode_one("Rusting Vec<f32>:: Vågsbygd æ ø å 中文");
    // Expected: [CLS]=2, rust=4, ##ing=5, vec=6, <=7, f32=8, >=9, :=10, :=10, vagsbygd=11, æ=12, ø=13, a=14, 中=15 (#13 body), 文=16 (#14 body -> truncated at max_body=14), [SEP]=3
    assert_eq!(ids[0], 2);
    assert_eq!(
        &ids[1..15],
        &[4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 15, 16]
    );
    assert_eq!(*ids.last().unwrap(), 3);

    // Optional local BGE `tokenizer.json` vs `vocab.txt` parity check when present on dev rig.
    let bge_dir = std::path::Path::new("/home/andre/Projects/bge-npu/bge-small-en-v1.5");
    if bge_dir.join("tokenizer.json").is_file() && bge_dir.join("vocab.txt").is_file() {
        let wp_json =
            WordPieceTokenizer::from_tokenizer_json_file(bge_dir.join("tokenizer.json"), 512)
                .unwrap();
        let wp_txt =
            WordPieceTokenizer::from_vocab_txt_file(bge_dir.join("vocab.txt"), 512).unwrap();
        assert_eq!(wp_json.vocab_size(), 30_522);
        for sample in [
            "CerebroCortex-RS: pure-Rust cognitive memory substrate!",
            "fn recall_with_embedding(&self, query: &str) -> Result<Vec<(MemoryNode, f32)>>",
            "Oslo / Vågsbygd æøå Ålesund — CJK 神经网络 test",
        ] {
            assert_eq!(wp_json.encode_one(sample), wp_txt.encode_one(sample));
        }
    }

    // CLIP BPE synthetic merge + contraction + digit splitting + `</w>` word-final test.
    let clip_vocab = r#"{
        "<|startoftext|>": 49406,
        "<|endoftext|>": 49407,
        "a": 1,
        "c": 2,
        "a</w>": 3,
        "t</w>": 4,
        "at</w>": 5,
        "cat</w>": 6,
        "'s</w>": 7,
        "2</w>": 8,
        "4</w>": 9
    }"#;
    let clip_merges = "#version: 0.2\na t</w>\nc at</w>\n' s</w>\n";
    let clip = ClipBpeTokenizer::from_vocab_and_merges(clip_vocab.as_bytes(), clip_merges).unwrap();
    let batch = clip.encode_batch(&["A CAT'S 24", "a"]);
    assert_eq!(batch.batch_size, 2);
    assert_eq!(batch.seq_len, 7); // [BOS, a</w>, cat</w>, 's</w>, 2</w>, 4</w>, EOS]
    assert_eq!(&batch.ids[0..7], &[49406, 3, 6, 7, 8, 9, 49407]);
    assert_eq!(batch.eos_indices, vec![6, 2]);
    // Second sequence `[BOS, a</w>, EOS]` padded with `49407` out to `seq_len = 7`.
    assert_eq!(
        &batch.ids[7..14],
        &[49406, 3, 49407, 49407, 49407, 49407, 49407]
    );
}
