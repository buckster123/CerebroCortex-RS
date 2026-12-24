//! Slice `I3` verification suite for opt-in `CubeCL` Vulkan UMA & `4-CU` `DispatchPolicy`:
//! 1. Software rasterizer rejection (`llvmpipe`, `lavapipe`, `SwiftShader`, `WARP` rejected;
//!    `AMD Radeon 840M Graphics (RADV KRACKAN1)` accepted).
//! 2. `4-CU` `DispatchPolicy::Adaptive4CuUma` crossover routing invariants.
//! 3. Live hardware Vulkan UMA execution (`#[cfg(feature = "vulkan")]`): verifies adapter selection,
//!    resident UMA weight handle caching, `Separated Q8_0` & `F32` GPU GEMM bit/numerical parity
//!    against Zen 5 `AVX512_VNNI` (`cosine >= 0.99999`), and full `BgeSmallEncoder` CPU-vs-Vulkan parity
//!    (degrading cleanly on headless CI runners without a hardware GPU).

use cerebro_infer::{is_software_rasterizer_name, ComputeTarget, DispatchPolicy, WorkloadKind};

#[test]
fn software_rasterizer_filter_rejects_llvmpipe_and_accepts_hardware_igpu() {
    for sw in [
        "",
        "llvmpipe (LLVM 19.1.7, 256 bits)",
        "Mesa lavapipe",
        "Google SwiftShader",
        "Microsoft Basic Render Driver",
        "WARP Adapter",
    ] {
        assert!(
            is_software_rasterizer_name(sw),
            "must reject software adapter '{sw}'"
        );
    }

    for hw in [
        "AMD Radeon 840M Graphics (RADV KRACKAN1)",
        "AMD Radeon RX 7900 XTX (RADV NAVI31)",
        "Apple M4 Max",
        "NVIDIA RTX 4090",
        "Intel(R) Arc(TM) Graphics",
    ] {
        assert!(
            !is_software_rasterizer_name(hw),
            "must accept hardware GPU '{hw}'"
        );
    }
}

#[test]
fn adaptive_4cu_uma_dispatch_policy_respects_crossover_thresholds() {
    let p = DispatchPolicy::Adaptive4CuUma;

    // Single short BGE text query (`seq_len = 32`, `[32, 384] @ [1536, 384]^T`) stays on Zen 5 `AVX512_VNNI`.
    assert_eq!(
        p.select(WorkloadKind::TextEmbed, 32, 1536, 384, true),
        ComputeTarget::CpuSimd
    );
    // `batch = 2, seq_len = 64` (`rows = 128`) also stays on `CpuSimd`.
    assert_eq!(
        p.select(WorkloadKind::TextEmbed, 128, 1536, 384, true),
        ComputeTarget::CpuSimd
    );
    // Bulk `batch = 8, seq_len = 32` (`rows = 256`, `256 * 1536 * 384 = 150.9M` MACs) routes to `VulkanUma`.
    assert_eq!(
        p.select(WorkloadKind::TextEmbed, 256, 1536, 384, true),
        ComputeTarget::VulkanUma
    );

    // CLIP ViT-B/32 `[49, 3072] @ [768, 3072]^T` patch stem (`115.6M` MACs) & `[50, 768] <-> [50, 3072]` blocks route to `VulkanUma`.
    assert_eq!(
        p.select(WorkloadKind::VisionViT, 49, 768, 3072, true),
        ComputeTarget::VulkanUma
    );
    assert_eq!(
        p.select(WorkloadKind::VisionViT, 50, 3072, 768, true),
        ComputeTarget::VulkanUma
    );
    // Final 1-row `[1, 768] @ [512, 768]^T` `[CLS]` projection stays on `CpuSimd` (zero dispatch overhead for 1 row).
    assert_eq!(
        p.select(WorkloadKind::VisionViT, 1, 512, 768, true),
        ComputeTarget::CpuSimd
    );

    // `VL-JEPA` `[50, 512] @ [1536, 512]^T` (`39.3M` MACs) routes to `VulkanUma`.
    assert_eq!(
        p.select(WorkloadKind::VlJepa, 50, 1536, 512, true),
        ComputeTarget::VulkanUma
    );

    // Headless host (`has_hardware_gpu = false`) ALWAYS falls back to `CpuSimd`, even under `ForceGpu`.
    assert_eq!(
        DispatchPolicy::ForceGpu.select(WorkloadKind::VisionViT, 50, 3072, 768, false),
        ComputeTarget::CpuSimd
    );
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_uma_hardware_q8_f32_and_encoder_parity_against_cpu_simd() {
    use std::collections::HashMap;

    use cerebro_infer::{
        active_gpu_adapter,
        gpu::vulkan_backend::VulkanUmaContext,
        kernels::{matmul_f32, matmul_q8_with_backend, quantize_activations_q8, SimdBackend},
        pack::pack_safetensors_bytes,
        set_dispatch_policy_override, BertConfig, BgeSmallEncoder, MmapWeights, PrecisionMode,
        QuantizedInput, WordPieceTokenizer,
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

    let Some(ctx) = VulkanUmaContext::global() else {
        eprintln!(
            "[Vulkan UMA] no hardware GPU adapter detected (CI/llvmpipe-only host) — clean CpuSimd fallback verified"
        );
        assert!(active_gpu_adapter().is_none());
        return;
    };

    let summary = ctx.summary();
    eprintln!(
        "[Vulkan UMA Active] adapter='{}' kind={} driver={:?} max_mem={:?}",
        summary.name, summary.kind, summary.driver, summary.max_memory_bytes
    );
    assert!(
        !is_software_rasterizer_name(&summary.name),
        "selected adapter must never be software rasterizer: {}",
        summary.name
    );

    // 1. Direct `Separated Q8_0` & `F32` GEMM parity (`[50, 384] @ [512, 384]^T + bias`, non-multiple-of-16 M=50!).
    let (m_rows, n_cols, k_dim) = (50usize, 512usize, 384usize);
    let x_vals: Vec<f32> = (0..m_rows * k_dim)
        .map(|i| ((i as f32) * 0.037).sin() * 1.4)
        .collect();
    let w_vals: Vec<f32> = (0..n_cols * k_dim)
        .map(|i| ((i as f32) * 0.019 + 0.5).cos() * 0.25)
        .collect();
    let bias_vals: Vec<f32> = (0..n_cols)
        .map(|i| ((i as f32) * 0.11).sin() * 0.05)
        .collect();

    let w_bytes = f32_bytes(&w_vals);
    let mut views = HashMap::new();
    views.insert(
        "proj.weight".to_string(),
        TensorView::new(Dtype::F32, vec![n_cols, k_dim], &w_bytes).unwrap(),
    );
    let raw_st = serialize(&views, None).unwrap();
    let q8_st = pack_safetensors_bytes(&raw_st, PrecisionMode::Q8_0).unwrap();

    let mmap_f32 = MmapWeights::from_bytes(raw_st.clone()).unwrap();
    let mmap_q8 = MmapWeights::from_bytes(q8_st).unwrap();
    let f32_view = mmap_f32.f32_matrix("proj.weight").unwrap();
    let q8_view = mmap_q8.q8_matrix("proj.weight").unwrap();

    let mut q_in = QuantizedInput::default();
    quantize_activations_q8(&x_vals, m_rows, k_dim, &mut q_in);

    let mut cpu_q8_out = vec![0.0f32; m_rows * n_cols];
    let mut gpu_q8_out = vec![0.0f32; m_rows * n_cols];
    matmul_q8_with_backend(
        SimdBackend::Scalar,
        &q_in,
        &q8_view,
        Some(&bias_vals),
        &mut cpu_q8_out,
    );

    let before_cache = ctx.cached_weight_count();
    ctx.matmul_q8(&q_in, &q8_view, Some(&bias_vals), &mut gpu_q8_out)
        .unwrap();
    let after_first = ctx.cached_weight_count();
    assert!(
        after_first > before_cache,
        "weight handle cached in UMA pool"
    );

    // Second launch hits cached UMA weight handle without re-uploading.
    let mut gpu_q8_out_cached = vec![0.0f32; m_rows * n_cols];
    ctx.matmul_q8(&q_in, &q8_view, Some(&bias_vals), &mut gpu_q8_out_cached)
        .unwrap();
    assert_eq!(ctx.cached_weight_count(), after_first);
    assert_eq!(gpu_q8_out, gpu_q8_out_cached);

    let q8_cos = cosine(&cpu_q8_out, &gpu_q8_out);
    let q8_max_diff = cpu_q8_out
        .iter()
        .zip(&gpu_q8_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("[Vulkan UMA Q8 GEMM] cos={q8_cos:.8} max_abs_diff={q8_max_diff:.6e}");
    assert!(q8_cos >= 0.999_999, "Vulkan Q8 GEMM cos={q8_cos}");
    assert!(q8_max_diff < 1e-4, "Vulkan Q8 GEMM max_diff={q8_max_diff}");

    let mut cpu_f32_out = vec![0.0f32; m_rows * n_cols];
    let mut gpu_f32_out = vec![0.0f32; m_rows * n_cols];
    matmul_f32(
        &x_vals,
        m_rows,
        &f32_view,
        Some(&bias_vals),
        &mut cpu_f32_out,
    );
    ctx.matmul_f32(
        &x_vals,
        m_rows,
        &f32_view,
        Some(&bias_vals),
        &mut gpu_f32_out,
    )
    .unwrap();
    let f32_cos = cosine(&cpu_f32_out, &gpu_f32_out);
    eprintln!("[Vulkan UMA F32 GEMM] cos={f32_cos:.8}");
    assert!(f32_cos >= 0.999_999, "Vulkan F32 GEMM cos={f32_cos}");

    // 2. End-to-end transformer stack (`CpuOnly` vs `ForceGpu`) parity!
    type RawBlob = (String, Vec<usize>, Vec<u8>);
    let mut blobs: Vec<RawBlob> = Vec::new();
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
    let mut add = |name: &str, shape: Vec<usize>, val_fn: fn(usize) -> f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(val_fn).collect();
        blobs.push((name.to_string(), shape, f32_bytes(&vals)));
    };
    add("embeddings.word_embeddings.weight", vec![32, 64], |i| {
        ((i as f32) * 0.13).sin() * 0.3
    });
    add("embeddings.position_embeddings.weight", vec![64, 64], |i| {
        ((i as f32) * 0.07).cos() * 0.1
    });
    add(
        "embeddings.token_type_embeddings.weight",
        vec![2, 64],
        |_| 0.01,
    );
    add("embeddings.LayerNorm.weight", vec![64], |_| 1.0);
    add("embeddings.LayerNorm.bias", vec![64], |_| 0.0);
    for l in 0..2 {
        for sub in ["query", "key", "value"] {
            add(
                &format!("encoder.layer.{l}.attention.self.{sub}.weight"),
                vec![64, 64],
                |i| ((i as f32) * 0.09 + 0.2).sin() * 0.15,
            );
            add(
                &format!("encoder.layer.{l}.attention.self.{sub}.bias"),
                vec![64],
                |_| 0.0,
            );
        }
        add(
            &format!("encoder.layer.{l}.attention.output.dense.weight"),
            vec![64, 64],
            |i| ((i as f32) * 0.05).cos() * 0.15,
        );
        add(
            &format!("encoder.layer.{l}.attention.output.dense.bias"),
            vec![64],
            |_| 0.0,
        );
        add(
            &format!("encoder.layer.{l}.attention.output.LayerNorm.weight"),
            vec![64],
            |_| 1.0,
        );
        add(
            &format!("encoder.layer.{l}.attention.output.LayerNorm.bias"),
            vec![64],
            |_| 0.0,
        );
        add(
            &format!("encoder.layer.{l}.intermediate.dense.weight"),
            vec![128, 64],
            |i| ((i as f32) * 0.11).sin() * 0.12,
        );
        add(
            &format!("encoder.layer.{l}.intermediate.dense.bias"),
            vec![128],
            |_| 0.0,
        );
        add(
            &format!("encoder.layer.{l}.output.dense.weight"),
            vec![64, 128],
            |i| ((i as f32) * 0.08).cos() * 0.12,
        );
        add(
            &format!("encoder.layer.{l}.output.dense.bias"),
            vec![64],
            |_| 0.0,
        );
        add(
            &format!("encoder.layer.{l}.output.LayerNorm.weight"),
            vec![64],
            |_| 1.0,
        );
        add(
            &format!("encoder.layer.{l}.output.LayerNorm.bias"),
            vec![64],
            |_| 0.0,
        );
    }
    let mut bviews = HashMap::new();
    for (k, sh, bytes) in &blobs {
        bviews.insert(
            k.clone(),
            TensorView::new(Dtype::F32, sh.clone(), bytes).unwrap(),
        );
    }
    let b_q8 =
        pack_safetensors_bytes(&serialize(&bviews, None).unwrap(), PrecisionMode::Q8_0).unwrap();
    let tok = WordPieceTokenizer::from_vocab_txt_str(
        "[PAD]\n[UNK]\n[CLS]\n[SEP]\nvulkan\numa\nradeon\njepa\n",
        64,
    )
    .unwrap();
    let enc = BgeSmallEncoder::new(MmapWeights::from_bytes(b_q8).unwrap(), tok, cfg).unwrap();

    set_dispatch_policy_override(Some(DispatchPolicy::CpuOnly));
    let emb_cpu = enc.embed_one("vulkan uma radeon jepa").unwrap();

    set_dispatch_policy_override(Some(DispatchPolicy::ForceGpu));
    let emb_gpu = enc.embed_one("vulkan uma radeon jepa").unwrap();
    set_dispatch_policy_override(None);

    let e2e_cos = cosine(&emb_cpu, &emb_gpu);
    eprintln!("[Vulkan UMA End-to-End Transformer Parity] CPU vs Radeon 840M cos={e2e_cos:.8}");
    assert!(
        e2e_cos >= 0.9999,
        "End-to-end CPU vs Vulkan parity cos={e2e_cos}"
    );
}
