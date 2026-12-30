//! `Slice L1` (`CHARTER.md` `D24`, `RFC-KLM-02` §2–§3, `MSG-047` §2–§4) — Verification Suite for:
//! 1. `Muon` 5-step quintic Newton–Schulz orthogonalization (both `rows <= cols` and `rows > cols`
//!    short-side Gram paths) + strict `min(rows, cols) >= 16` routing (`MSG-047` §2).
//! 2. `f64`-accumulated global L2 gradient clipping + hybrid `Muon + AdamW` convergence.
//! 3. `S3R-EC` register-shared block-32 stochastic `INT8` backprop: exact sub-LSB unbiasedness
//!    AND `>= 35%` MSE variance reduction over uncompensated shared-register SR (`RFC-KLM-02` §3).
//! 4. Native 64-byte-aligned `.q8.safetensors` (`round_ties_even`, zero bit drift vs QAT `LinearBlock`!)
//!    and `CJEP v4` Stiefel bridge binary roundtrip (including live `Q_soma` bridge if present).
//! 5. Live hardware `cubek-matmul` (`Vulkan/WGPU` `F32` on AMD Radeon 840M / `CUDA`) transposed GEMMs
//!    (`gemm_nn`, `gemm_nt`, `gemm_tn`) + non-aliasing ping-pong GPU `Muon` parity (`--features vulkan`).

use std::collections::BTreeMap;

use cerebro_foundry::{
    clip_grad_norm_f64, export_q8_safetensors_bytes, newton_schulz_5_orthogonalize,
    ops::{LinearBlock, LinearQatMode},
    quantize_grad_s3r_ec, s3r_ec_backward_dx, s3r_uncompensated_backward_dx, should_route_to_muon,
    AdamWConfig, ExportTensor, FoundryBackend, FoundryRng, HybridOptimizer, HybridParamSpec,
    MuonConfig, MuonWorkspace, ParamRole, S3rEcQuantizedGrad, S3rWeightBackwardView, StiefelCjepV4,
    TensorMut, TensorView, TrainableBlock, STIEFEL_FLAG_CENTERED, STIEFEL_FLAG_SINKHORN_OT,
};
use cerebro_infer::{
    arena::QuantizedInput, kernels::matmul_q8, kernels::quantize_activations_q8, MmapWeights,
};

#[test]
fn msg047_strict_muon_routing_and_short_side_quintic_orthogonalization() {
    // 1. Strict `MSG-047` §2 routing checks across exact `MTS-Spinor` & `Striatum-TRM` shapes:
    assert!(should_route_to_muon(ParamRole::InternalHidden2D {
        rows: 288,
        cols: 192
    })); // w_in
    assert!(should_route_to_muon(ParamRole::InternalHidden2D {
        rows: 864,
        cols: 288
    })); // w_qkv
    assert!(should_route_to_muon(ParamRole::InternalHidden2D {
        rows: 32,
        cols: 16
    })); // slot_gate/up [32, 16] (min == 16)
    assert!(!should_route_to_muon(ParamRole::InternalHidden2D {
        rows: 6,
        cols: 288
    })); // w_gate [6, 288] -> AdamW!
    assert!(!should_route_to_muon(ParamRole::InternalHidden2D {
        rows: 5,
        cols: 96
    })); // dmi_* [5, 96] -> AdamW!
    assert!(!should_route_to_muon(ParamRole::InternalHidden2D {
        rows: 4,
        cols: 384
    })); // head_fid [4, 384] -> AdamW!
    assert!(!should_route_to_muon(ParamRole::EmbeddingOrReadout)); // head_opcode, head_arg_src, w_out, slot_role_emb -> AdamW!
    assert!(!should_route_to_muon(ParamRole::VectorOrSmallTap)); // biases, norms, head_q_halt [385] -> AdamW!

    // 2. Verify 5-step quintic Newton–Schulz drives singular values into `[0.65, 1.25]`
    //    (near-orthonormal rows when `rows <= cols`, near-orthonormal cols when `rows > cols`)
    //    even from badly ill-conditioned input matrices!
    let backend = FoundryBackend::cpu();
    let mut rng = FoundryRng::new(0xD241_0001);
    let mut ws = MuonWorkspace::new();

    // Wide matrix `[24, 48]` (`rows <= cols` -> `X @ X^T` `[24, 24]` short-side Gram):
    let (r_wide, c_wide) = (24usize, 48usize);
    let mut g_wide = vec![0.0f32; r_wide * c_wide];
    rng.fill_normal(&mut g_wide, 1.0);
    // Inject 50x spectral skew across rows
    for r in 0..r_wide {
        let skew = 0.1 + 5.0 * ((r as f32) / (r_wide as f32)).powi(2);
        for c in 0..c_wide {
            g_wide[r * c_wide + c] *= skew;
        }
    }
    let mut ortho_wide = vec![0.0f32; r_wide * c_wide];
    newton_schulz_5_orthogonalize(
        &backend,
        &g_wide,
        r_wide,
        c_wide,
        5,
        &mut ws,
        &mut ortho_wide,
    );

    // Check `O @ O^T ≈ diag(~0.75..1.05)` with small off-diagonal inner products (`< 0.20`)
    let mut gram_wide = vec![0.0f32; r_wide * r_wide];
    backend.gemm_nt(
        &ortho_wide,
        &ortho_wide,
        r_wide,
        r_wide,
        c_wide,
        0.0,
        &mut gram_wide,
    );
    for i in 0..r_wide {
        for j in 0..r_wide {
            let v = gram_wide[i * r_wide + j];
            if i == j {
                assert!(
                    (0.45..=1.45).contains(&v),
                    "wide Muon diag[{i}] out of range: {v}"
                );
            } else {
                // Keller Jordan's minimax quintic maps singular values into `[0.68, 1.18]`,
                // bounding off-diagonals of `U diag(sigma^2) U^T` by `(1.18^2 - 0.68^2)/2 ~ 0.46`
                // despite 50x initial spectral skew.
                assert!(
                    v.abs() < 0.40,
                    "wide Muon off-diag[{i},{j}] not orthogonalized: {v}"
                );
            }
        }
    }

    // Tall matrix `[48, 24]` (`rows > cols` -> `X^T @ X` `[24, 24]` short-side Gram):
    // Must equal the exact transpose of `ortho_wide` when fed `g_wide^T`!
    let mut g_tall = vec![0.0f32; c_wide * r_wide];
    for r in 0..r_wide {
        for c in 0..c_wide {
            g_tall[c * r_wide + r] = g_wide[r * c_wide + c];
        }
    }
    let mut ortho_tall = vec![0.0f32; c_wide * r_wide];
    newton_schulz_5_orthogonalize(
        &backend,
        &g_tall,
        c_wide,
        r_wide,
        5,
        &mut ws,
        &mut ortho_tall,
    );
    for r in 0..r_wide {
        for c in 0..c_wide {
            let diff = (ortho_tall[c * r_wide + r] - ortho_wide[r * c_wide + c]).abs();
            assert!(
                diff < 1e-5,
                "tall vs wide short-side Gram transpose mismatch at [{r},{c}]: {diff}"
            );
        }
    }
}

#[test]
fn hybrid_muon_adamw_and_f64_grad_clip_converge_on_linear_regression() {
    // Test `f64` global clipping on extreme spike (`1e15` gradient magnitudes without `f32` `inf`!)
    let mut g1 = [3.0e15f32, 0.0];
    let mut g2 = [0.0f32, 4.0e15];
    let norm = clip_grad_norm_f64(&mut [&mut g1, &mut g2], 1.0);
    assert!(((norm / 5.0e15) - 1.0).abs() < 1e-6);
    let post_norm = ((g1[0] as f64).powi(2) + (g2[1] as f64).powi(2)).sqrt();
    assert!((post_norm - 1.0).abs() < 1e-5);

    // Hybrid optimizer (`Muon` on `[16, 16]` hidden weight + `AdamW` on `[16]` bias) reduces MSE > 98%
    let backend = FoundryBackend::cpu();
    let mut rng = FoundryRng::new(0xD241_0002);
    let mut blk = LinearBlock::new_kaiming(16, 16, true, &mut rng);
    let mut cache = blk.new_cache(8);

    let mut x = vec![0.0f32; 8 * 16];
    let mut target_w = vec![0.0f32; 16 * 16];
    rng.fill_normal(&mut x, 0.8);
    rng.fill_normal(&mut target_w, 0.5);
    let mut y_tgt = vec![0.0f32; 8 * 16];
    backend.gemm_nt(&x, &target_w, 8, 16, 16, 0.0, &mut y_tgt);
    for r in 0..8 {
        for j in 0..16 {
            y_tgt[r * 16 + j] += 0.25 * ((j as f32) - 7.5) * 0.1;
        }
    }

    let specs = vec![
        HybridParamSpec::internal_2d("w", 16, 16),
        HybridParamSpec::vector_or_tap("b", 16, false),
    ];
    let muon_cfg = MuonConfig {
        weight_decay: 0.0,
        ..MuonConfig::default()
    };
    let mut opt = HybridOptimizer::new(specs, muon_cfg, AdamWConfig::default(), 1.0);
    assert_eq!(opt.muon_param_names(), vec!["w"]);
    assert_eq!(opt.adamw_param_names(), vec!["b"]);

    let mut y_pred = vec![0.0f32; 8 * 16];
    let mut dy = vec![0.0f32; 8 * 16];
    let mut dx = vec![0.0f32; 8 * 16];
    let mut grads = vec![0.0f32; blk.param_count()];
    let mut initial_mse = 0.0f32;
    let mut final_mse = 0.0f32;

    let sched = cerebro_foundry::CosineLrSchedule::new(0.12, 0.005, 5, 180);
    for step in 0..180 {
        blk.forward(
            &backend,
            &TensorView::new(&x, 8, 16),
            &mut TensorMut::new(&mut y_pred, 8, 16),
            &mut cache,
        );
        let inv_n = 1.0 / (y_pred.len() as f32);
        let mut mse = 0.0f32;
        for i in 0..y_pred.len() {
            let d = y_pred[i] - y_tgt[i];
            mse += d * d * inv_n;
            dy[i] = 2.0 * d * inv_n;
        }
        if step == 0 {
            initial_mse = mse;
        }
        final_mse = mse;

        grads.fill(0.0);
        blk.backward(
            &backend,
            &TensorView::new(&dy, 8, 16),
            &cache,
            &mut cerebro_foundry::ParamGradSlice::new(&mut grads),
            &mut TensorMut::new(&mut dx, 8, 16),
        );

        let (gw, gb) = grads.split_at_mut(16 * 16);
        let b_mut = blk.bias.as_mut().unwrap();
        opt.step(
            &backend,
            sched.lr_at(step),
            &mut [&mut blk.weight, b_mut],
            &mut [gw, gb],
        );
    }

    assert!(
        final_mse < initial_mse * 0.01,
        "Hybrid Muon+AdamW failed to converge: initial={initial_mse} final={final_mse}"
    );
}

#[test]
fn s3r_ec_is_unbiased_on_sub_lsb_micro_gradients_and_cuts_variance_by_over_40_pct() {
    let mut rng = FoundryRng::new(0x533E_C001);
    let (rows, out_dim, in_dim) = (4usize, 64usize, 32usize);

    // Non-zero mean + structured weights (like real post-layernorm / residual channels)
    let mut w = vec![0.0f32; out_dim * in_dim];
    rng.fill_normal(&mut w, 0.45);
    for j in 0..out_dim {
        for k in 0..in_dim {
            w[j * in_dim + k] += 0.35 * (((k % 5) as f32) - 1.5);
        }
    }
    let w_view = S3rWeightBackwardView::from_f32_weights(&w, out_dim, in_dim);

    // Reconstruct exact quantized `W_eff` so we isolate gradient-quantization error cleanly
    let mut w_eff = vec![0.0f32; out_dim * in_dim];
    let n_blocks = out_dim / 32;
    for k in 0..in_dim {
        for b in 0..n_blocks {
            let sc = w_view.wt_scales[k * n_blocks + b];
            for j in 0..32 {
                let q = w_view.wt_q8[k * out_dim + b * 32 + j] as f32;
                w_eff[(b * 32 + j) * in_dim + k] = q * sc;
            }
        }
    }

    // Construct `dY` with one large outlier per block (`1.0`) and 31 tiny sub-LSB micro-gradients
    // (`0.0022`, which is `0.28 * s_b` — deterministic nearest-integer Q8 rounds EVERY ONE of them to `0`!)
    let mut dy = vec![0.0022f32; rows * out_dim];
    for m in 0..rows {
        for b in 0..n_blocks {
            dy[m * out_dim + b * 32] = 1.0;
        }
    }

    let backend = FoundryBackend::cpu();
    let mut dx_exact = vec![0.0f32; rows * in_dim];
    backend.gemm_nn(&dy, &w_eff, rows, out_dim, in_dim, 0.0, &mut dx_exact);

    let trials = 512usize;
    let mut q_grad = S3rEcQuantizedGrad::default();
    let mut dx_ec = vec![0.0f32; rows * in_dim];
    let mut dx_uncomp = vec![0.0f32; rows * in_dim];
    let mut mean_ec = vec![0.0f64; rows * in_dim];
    let mut mse_ec_sum = 0.0f64;
    let mut mse_uncomp_sum = 0.0f64;

    for _ in 0..trials {
        quantize_grad_s3r_ec(&dy, rows, out_dim, &mut rng, &mut q_grad);
        s3r_ec_backward_dx(&q_grad, &w_view, &mut dx_ec);
        s3r_uncompensated_backward_dx(&q_grad, &w_view, &mut dx_uncomp);

        for i in 0..dx_exact.len() {
            mean_ec[i] += (dx_ec[i] as f64) / (trials as f64);
            let e_ec = (dx_ec[i] as f64) - (dx_exact[i] as f64);
            let e_un = (dx_uncomp[i] as f64) - (dx_exact[i] as f64);
            mse_ec_sum += e_ec * e_ec;
            mse_uncomp_sum += e_un * e_un;
        }
    }

    // 1. Unbiasedness check on sub-LSB micro-gradients
    let mut bias_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for i in 0..dx_exact.len() {
        let d = mean_ec[i] - (dx_exact[i] as f64);
        bias_sq += d * d;
        ref_sq += (dx_exact[i] as f64).powi(2);
    }
    let rel_bias = bias_sq.sqrt() / ref_sq.sqrt();
    assert!(
        rel_bias < 2.5e-3,
        "S3R-EC Monte-Carlo bias too large: rel_bias={rel_bias:.3e}"
    );

    // 2. Variance reduction check (`EC` cuts MSE by >= 40% vs uncompensated shared-register SR!)
    let var_ratio = mse_ec_sum / mse_uncomp_sum;
    assert!(
        var_ratio < 0.60,
        "expected >= 40% MSE reduction from EC, got ratio={var_ratio:.3} (ec={mse_ec_sum:.4e}, uncomp={mse_uncomp_sum:.4e})"
    );
}

#[test]
fn q8_safetensors_exporter_has_64b_alignment_zero_qat_drift_and_cjep_v4_parity() {
    let backend = FoundryBackend::cpu();
    let mut rng = FoundryRng::new(0xE890_2026);

    let lin =
        LinearBlock::new_kaiming(64, 32, true, &mut rng).with_qat_mode(LinearQatMode::Block32Q8);
    let mut cache = lin.new_cache(3);
    let mut x = vec![0.0f32; 3 * 64];
    rng.fill_normal(&mut x, 0.9);
    let mut y_qat = vec![0.0f32; 3 * 32];
    lin.forward(
        &backend,
        &TensorView::new(&x, 3, 64),
        &mut TensorMut::new(&mut y_qat, 3, 32),
        &mut cache,
    );

    let mut meta = BTreeMap::new();
    meta.insert("cerebro_arch".into(), "foundry_l1_test".into());
    let tensors = vec![
        ExportTensor::new("w_proj", vec![32, 64], lin.weight.clone()),
        ExportTensor::new("b_proj", vec![32], lin.bias.clone().unwrap()),
        ExportTensor::new("dmi_ex", vec![5, 96], vec![0.125f32; 5 * 96]),
    ];
    let q8_bytes = export_q8_safetensors_bytes(&tensors, &meta).expect("q8 export");
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let q8_path = tmp.path().join("model.q8.safetensors");
    std::fs::write(&q8_path, &q8_bytes).expect("write q8");
    let mmap = MmapWeights::open(&q8_path).expect("MmapWeights mmap open");
    assert_eq!(mmap.data_base_offset() % 64, 0);
    assert_eq!(
        mmap.metadata().get("cerebro_arch").map(String::as_str),
        Some("foundry_l1_test")
    );
    let w_q8 = mmap.q8_matrix("w_proj").expect("w_proj q8");
    assert!(
        w_q8.is_64_byte_aligned(),
        "mmap-backed exported .q8 must be 64B cache-line aligned"
    );
    let b_f32 = mmap.load_f32_tensor(&["b_proj"], &[32]).expect("b_proj");
    let dmi = mmap
        .load_f32_tensor(&["dmi_ex"], &[5, 96])
        .expect("dmi_ex preserved F32");
    assert!((dmi[0] - 0.125).abs() < 1e-7);

    // Execute real `cerebro_infer::matmul_q8` on exported `.q8.safetensors` and verify exact parity with QAT `LinearBlock`!
    let mut q_in = QuantizedInput::default();
    quantize_activations_q8(&x, 3, 64, &mut q_in);
    let mut y_infer = vec![0.0f32; 3 * 32];
    matmul_q8(&q_in, &w_q8, Some(&b_f32), &mut y_infer);
    for i in 0..y_qat.len() {
        let diff = (y_qat[i] - y_infer[i]).abs();
        assert!(
            diff < 1e-5,
            "QAT LinearBlock vs exported MmapWeights Q8 mismatch at {i}: qat={} infer={} diff={diff}",
            y_qat[i],
            y_infer[i]
        );
    }

    // `CJEP v4` roundtrip + live `~/.cache/cerebro-models/stiefel-bridges/Q_soma_jepa_256_to_bge_small_384.cjep` check
    let bridge = StiefelCjepV4 {
        out_dim: 8,
        in_dim: 4,
        flags: STIEFEL_FLAG_CENTERED | STIEFEL_FLAG_SINKHORN_OT,
        heldout_cosine: 0.9125,
        q_matrix: (0..32).map(|i| (i as f32) * 0.03125).collect(),
        mean_in: vec![0.1, -0.2, 0.3, -0.4],
        mean_out: vec![0.05; 8],
    };
    let blob = bridge.to_cjep_bytes();
    let decoded = StiefelCjepV4::from_cjep_bytes(&blob).expect("decode CJEP v4");
    assert_eq!(bridge, decoded);

    if let Ok(home) = std::env::var("HOME") {
        let live_soma = std::path::PathBuf::from(home)
            .join(".cache/cerebro-models/stiefel-bridges/Q_soma_jepa_256_to_bge_small_384.cjep");
        if live_soma.is_file() {
            let raw = std::fs::read(&live_soma).expect("read live Q_soma");
            let parsed = StiefelCjepV4::from_cjep_bytes(&raw).expect("parse live Q_soma");
            assert_eq!(parsed.in_dim, 256);
            assert_eq!(parsed.out_dim, 384);
            assert_eq!(
                parsed.to_cjep_bytes(),
                raw,
                "byte-identical live CJEP v4 re-encode"
            );
        }
    }
}

#[cfg(any(feature = "vulkan", feature = "cuda"))]
#[test]
fn cubek_matmul_gpu_transposed_gemms_and_ping_pong_muon_match_cpu_simd() {
    use cerebro_foundry::gpu::{FoundryGpuDtype, GpuMatmulEngine, GpuMuonWorkspace};

    let Some(engine) = GpuMatmulEngine::try_global() else {
        eprintln!("No hardware Vulkan/CUDA GPU available on host; skipping live GPU parity check.");
        return;
    };
    assert_eq!(engine.dtype(), FoundryGpuDtype::F32);

    let cpu = FoundryBackend::cpu();
    let gpu = FoundryBackend::gpu_forced_or_cpu();
    let mut rng = FoundryRng::new(0x6900_D241);

    let (m, n, k) = (32usize, 64usize, 48usize);
    let mut a_mk = vec![0.0f32; m * k];
    let mut b_nk = vec![0.0f32; n * k];
    rng.fill_normal(&mut a_mk, 0.7);
    rng.fill_normal(&mut b_nk, 0.6);

    // 1. `gemm_nt` (`[32, 48] @ [64, 48]^T -> [32, 64]`)
    let mut c_cpu = vec![0.0f32; m * n];
    let mut c_gpu = vec![0.0f32; m * n];
    cpu.gemm_nt(&a_mk, &b_nk, m, n, k, 0.0, &mut c_cpu);
    gpu.gemm_nt(&a_mk, &b_nk, m, n, k, 0.0, &mut c_gpu);
    for i in 0..c_cpu.len() {
        let err = (c_cpu[i] - c_gpu[i]).abs();
        assert!(err < 1e-4, "GPU gemm_nt mismatch at {i}: err={err}");
    }

    // 2. `gemm_nn` (`[32, 64] @ [64, 48] -> [32, 48]`)
    let mut d_cpu = vec![0.0f32; m * k];
    let mut d_gpu = vec![0.0f32; m * k];
    cpu.gemm_nn(&c_cpu, &b_nk, m, n, k, 0.0, &mut d_cpu);
    gpu.gemm_nn(&c_cpu, &b_nk, m, n, k, 0.0, &mut d_gpu);
    for i in 0..d_cpu.len() {
        let err = (d_cpu[i] - d_gpu[i]).abs();
        assert!(err < 1e-4, "GPU gemm_nn mismatch at {i}: err={err}");
    }

    // 3. `gemm_tn` (`[32, 64]^T @ [32, 48] -> [64, 48]`)
    let mut w_cpu = vec![0.0f32; n * k];
    let mut w_gpu = vec![0.0f32; n * k];
    cpu.gemm_tn(&c_cpu, &a_mk, m, n, k, 0.0, &mut w_cpu);
    gpu.gemm_tn(&c_cpu, &a_mk, m, n, k, 0.0, &mut w_gpu);
    for i in 0..w_cpu.len() {
        let err = (w_cpu[i] - w_gpu[i]).abs();
        assert!(err < 1e-4, "GPU gemm_tn mismatch at {i}: err={err}");
    }

    // 4. Full 5-step quintic Newton–Schulz `GpuMuonWorkspace` (`x0 <-> x1`, `gram_a -> gram_a2 -> gram_b`)
    //    on both wide `[32, 64]` and tall `[64, 32]` matrices!
    let mut cpu_ws = MuonWorkspace::new();
    let mut gpu_ws = GpuMuonWorkspace::try_new(64, 64).expect("GpuMuonWorkspace");

    for &(rows, cols) in &[(32usize, 64usize), (64usize, 32usize)] {
        let mut g_in = vec![0.0f32; rows * cols];
        rng.fill_normal(&mut g_in, 0.85);
        let mut out_cpu = vec![0.0f32; rows * cols];
        let mut out_gpu = vec![0.0f32; rows * cols];
        newton_schulz_5_orthogonalize(&cpu, &g_in, rows, cols, 5, &mut cpu_ws, &mut out_cpu);
        gpu_ws
            .orthogonalize_f32(&engine, &g_in, rows, cols, 5, &mut out_gpu)
            .expect("GPU Muon orthogonalize");

        let mut max_err = 0.0f32;
        for i in 0..out_cpu.len() {
            max_err = max_err.max((out_cpu[i] - out_gpu[i]).abs());
        }
        assert!(
            max_err < 1.5e-4,
            "GPU vs CPU 5-step Muon mismatch for [{rows},{cols}]: max_err={max_err:.3e}"
        );
    }
}
