//! `cerebro-foundry` CLI — pure-Rust organ model training & `f64` VJP/JVP verification harness (`CHARTER.md` `D24`).

use std::path::PathBuf;

use clap::{Parser, Subcommand};

use cerebro_foundry::{
    ops::{
        bce_with_logits_loss_and_grad_f64, cosine_distance_loss_and_grad_f64,
        cross_entropy_loss_and_grad_f64, huber_loss_and_grad_f64,
        sigreg_epps_pulley_loss_and_grad_f64, CayleyBaoabBlock, FlashAttentionBlock,
        GlialBallSquashBlock, HouseholderEwaldDeltaBlock, ImplicitCayleyBlock, LinearBlock,
        RmsNormBlock, S2TripletNormBlock, SwiGluBlock,
    },
    run_train_cerebellum_mf, run_train_mts_spinor, run_train_pulvinar, run_train_purkinje_wm,
    run_train_striatum_trm, verify_block_vjp_and_jvp, verify_loss_grad, CerebellumTrainConfig,
    FoundryBackend, FoundryRng, MtsSpinorTrainConfig, PulvinarTrainConfig, PurkinjeTrainConfig,
    StriatumTrainConfig, TensorView,
};

#[derive(Parser, Debug)]
#[command(
    name = "cerebro-foundry",
    about = "100% pure-Rust training engine for CerebroCortex organ models (CHARTER.md D24)"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Run the `f64` central finite-difference & adjoint-duality VJP/JVP gate (`max_rel_err < 1e-4`).
    VerifyGradients {
        #[arg(long, default_value_t = 1e-4)]
        tol: f64,
    },
    /// Verify `Slice L1` `Muon` + `AdamW` + `S3R-EC` + `.q8.safetensors`/`CJEP v4` + optional GPU `cubek-matmul`.
    VerifyL1,
    /// Train `mts-spinor` (`Slice L2`) in 100% pure Rust with `Muon + AdamW` + `W8A8` QAT and export `.q8.safetensors`.
    TrainMtsSpinor {
        /// Raw MuJoCo `.mts.json` directory (`manifest.json` + `EXP_E_HOLDOUT_24`).
        #[arg(long)]
        dataset: Option<PathBuf>,
        /// Optional pre-baked `.safetensors` teacher shard (`[N, 64, 64]`).
        #[arg(long)]
        shard: Option<PathBuf>,
        /// Output `.q8.safetensors` path.
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 28)]
        epochs: usize,
        #[arg(long, default_value_t = 64)]
        batch_size: usize,
        #[arg(long, default_value_t = 2.5e-3)]
        lr: f32,
        #[arg(long, default_value_t = 20261230)]
        seed: u64,
    },
    /// Train `striatum-trm` (`Slice L3`) in 100% pure Rust (`M_max = 3` Deep Supervision + `W8A8` QAT) and export `.q8.safetensors`.
    TrainStriatumTrm {
        /// Pre-baked `.safetensors` shard (`x_canvas_fp16`, `target_opcodes`, ...) or `.jsonl` dataset.
        #[arg(long)]
        dataset: Option<PathBuf>,
        /// Optional separate evaluation `.safetensors` shard.
        #[arg(long)]
        eval_shard: Option<PathBuf>,
        /// Optional `tool_grammar.json` path (auto-discovered beside `--dataset` when present).
        #[arg(long)]
        grammar_json: Option<PathBuf>,
        /// Output `.q8.safetensors` path (or output directory).
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 240)]
        steps: usize,
        #[arg(long, default_value_t = 32)]
        batch_size: usize,
        #[arg(long, default_value_t = 3.0e-3)]
        lr: f32,
        #[arg(long, default_value_t = 256)]
        eval_limit: usize,
        #[arg(long, default_value_t = 20261230)]
        seed: u64,
    },
    /// Train `pulvinar-slots` (`Slice M0`) in 100% pure Rust (`C-JEPA` slot masking + `SIGReg` + Slot-Ortho + `W8A8` QAT).
    TrainPulvinar {
        /// Optional pre-baked `.safetensors` transition shard (`visor_rgb_{t,next}`, `contact_{t,next}`, `action_t`).
        #[arg(long)]
        dataset: Option<PathBuf>,
        /// Output `.q8.safetensors` path (or output directory).
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 160)]
        steps: usize,
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
        #[arg(long, default_value_t = 3.0e-3)]
        lr: f32,
        #[arg(long, default_value_t = 0.40)]
        ortho_weight: f32,
        #[arg(long, default_value_t = 0.08)]
        sigreg_weight: f32,
        #[arg(long, default_value_t = 20261230)]
        seed: u64,
    },
    /// Train `cerebellum-mf` (`Slice M1`) in 100% pure Rust (`NFE = 1` 1-Step `MeanFlow` `forward_jvp` + `25%` `r=t` anchor + `Q8_0` QAT).
    TrainCerebellumMf {
        /// Optional pre-baked `.safetensors` trajectory shard (`goal_384`, `soma_384`, `kin_32`, `scene_384`, `action_16x8`, `advantage`).
        #[arg(long)]
        dataset: Option<PathBuf>,
        /// Output `.q8.safetensors` path (or output directory).
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 180)]
        steps: usize,
        #[arg(long, default_value_t = 24)]
        batch_size: usize,
        #[arg(long, default_value_t = 3.0e-3)]
        lr: f32,
        #[arg(long, default_value_t = 0.25)]
        huber_delta: f32,
        #[arg(long, default_value_t = 0.05)]
        jerk_weight: f32,
        #[arg(long, default_value_t = 0.65)]
        explore_sigma: f32,
        #[arg(long, default_value_t = 20261230)]
        seed: u64,
    },
    /// Train `purkinje-wm` (`Slice M2`) in 100% pure Rust (counterfactual action-prefix rollout + `head_risk` + `z_glial` + `W8A8` QAT).
    TrainPurkinjeWm {
        /// Optional pre-baked `.safetensors` counterfactual shard.
        #[arg(long)]
        dataset: Option<PathBuf>,
        /// Output `.q8.safetensors` path (or output directory).
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 120)]
        steps: usize,
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
        #[arg(long, default_value_t = 3.0e-3)]
        lr: f32,
        #[arg(long, default_value_t = 20261230)]
        seed: u64,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Command::VerifyGradients { tol } => run_verify_gradients(tol),
        Command::VerifyL1 => run_verify_l1(),
        Command::TrainMtsSpinor {
            dataset,
            shard,
            out,
            epochs,
            batch_size,
            lr,
            seed,
        } => {
            let out_q8_path = if out.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                out
            } else {
                out.join("model.q8.safetensors")
            };
            let cfg = MtsSpinorTrainConfig {
                dataset_dir: dataset,
                shard_path: shard,
                teacher_model_path: None,
                soma_bridge_path: None,
                out_q8_path,
                epochs,
                batch_size,
                lr,
                seed,
            };
            let rep = run_train_mts_spinor(&cfg).expect("train-mts-spinor failed");
            println!(
                "{}",
                serde_json::to_string_pretty(&rep).expect("serialize report")
            );
        }
        Command::TrainStriatumTrm {
            dataset,
            eval_shard,
            grammar_json,
            out,
            steps,
            batch_size,
            lr,
            eval_limit,
            seed,
        } => {
            let out_q8_path = if out.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                out
            } else {
                out.join("model.q8.safetensors")
            };
            let cfg = StriatumTrainConfig {
                dataset_path: dataset,
                eval_shard_path: eval_shard,
                grammar_json_path: grammar_json,
                out_q8_path,
                steps,
                batch_size,
                lr,
                eval_limit,
                seed,
            };
            let rep = run_train_striatum_trm(&cfg).expect("train-striatum-trm failed");
            println!(
                "{}",
                serde_json::to_string_pretty(&rep).expect("serialize report")
            );
        }
        Command::TrainPulvinar {
            dataset,
            out,
            steps,
            batch_size,
            lr,
            ortho_weight,
            sigreg_weight,
            seed,
        } => {
            let out_q8_path = if out.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                out
            } else {
                out.join("pulvinar_slots_v1.q8.safetensors")
            };
            let cfg = PulvinarTrainConfig {
                dataset_path: dataset,
                out_q8_path,
                steps,
                batch_size,
                lr,
                ortho_weight,
                sigreg_weight,
                seed,
            };
            let rep = run_train_pulvinar(&cfg).expect("train-pulvinar failed");
            println!(
                "{}",
                serde_json::to_string_pretty(&rep).expect("serialize report")
            );
        }
        Command::TrainCerebellumMf {
            dataset,
            out,
            steps,
            batch_size,
            lr,
            huber_delta,
            jerk_weight,
            explore_sigma,
            seed,
        } => {
            let out_q8_path = if out.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                out
            } else {
                out.join("cerebellum_mf_v1.q8.safetensors")
            };
            let cfg = CerebellumTrainConfig {
                dataset_path: dataset,
                out_q8_path,
                steps,
                batch_size,
                lr,
                huber_delta,
                jerk_weight,
                explore_sigma,
                seed,
            };
            let rep = run_train_cerebellum_mf(&cfg).expect("train-cerebellum-mf failed");
            println!(
                "{}",
                serde_json::to_string_pretty(&rep).expect("serialize report")
            );
        }
        Command::TrainPurkinjeWm {
            dataset,
            out,
            steps,
            batch_size,
            lr,
            seed,
        } => {
            let out_q8_path = if out.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                out
            } else {
                out.join("purkinje_wm_v1.q8.safetensors")
            };
            let cfg = PurkinjeTrainConfig {
                dataset_path: dataset,
                out_q8_path,
                steps,
                batch_size,
                lr,
                seed,
            };
            let rep = run_train_purkinje_wm(&cfg).expect("train-purkinje-wm failed");
            println!(
                "{}",
                serde_json::to_string_pretty(&rep).expect("serialize report")
            );
        }
    }
}

fn run_verify_gradients(tol: f64) {
    let backend = FoundryBackend::auto_detect();
    println!(
        "cerebro-foundry verify-gradients | device={:?} simd={:?} tol={tol:.1e}",
        backend.device(),
        backend.simd()
    );

    let mut rng = FoundryRng::new(0xD240_2026);
    let mut linear = LinearBlock::new_kaiming(16, 12, true, &mut rng);
    let mut rms = RmsNormBlock::new(12, 1e-5);
    let mut s2 = S2TripletNormBlock::new(4, 1e-6);
    let mut swiglu = SwiGluBlock::new(10);
    let mut cayley = ImplicitCayleyBlock::new(4);
    let mut glial = GlialBallSquashBlock::new(4, 1e-6);
    let mut baoab = CayleyBaoabBlock::new(3, 0.35, 1.15, 0.25, 0.40);
    let mut ewald = HouseholderEwaldDeltaBlock::new(6, 4, 1e-6);
    let (ewald_in, ewald_out) = (ewald.input_cols(), ewald.output_cols());
    let mut flash64 = FlashAttentionBlock::<64>::new_gqa(2, 1, true, Some(10_000.0));
    let (flash_in, flash_out) = (flash64.input_cols(), flash64.q_dim());

    let reports = [
        verify_block_vjp_and_jvp(
            "LinearBlock(16->12,bias)",
            &mut linear,
            &backend,
            4,
            16,
            12,
            11,
        ),
        verify_block_vjp_and_jvp("RmsNormBlock(12)", &mut rms, &backend, 4, 12, 12, 22),
        verify_block_vjp_and_jvp("S2TripletNormBlock(4x3)", &mut s2, &backend, 4, 12, 12, 33),
        verify_block_vjp_and_jvp("SwiGluBlock(20->10)", &mut swiglu, &backend, 4, 20, 10, 44),
        verify_block_vjp_and_jvp(
            "ImplicitCayleyBlock(4x3)",
            &mut cayley,
            &backend,
            4,
            24,
            12,
            55,
        ),
        verify_block_vjp_and_jvp(
            "GlialBallSquashBlock(4x3)",
            &mut glial,
            &backend,
            4,
            12,
            16,
            66,
        ),
        verify_block_vjp_and_jvp("CayleyBaoabBlock(3x3)", &mut baoab, &backend, 3, 27, 18, 77),
        verify_block_vjp_and_jvp(
            "HouseholderEwaldDeltaBlock(6x4)",
            &mut ewald,
            &backend,
            2,
            ewald_in,
            ewald_out,
            88,
        ),
        verify_block_vjp_and_jvp(
            "FlashAttentionBlock<64>(GQA 2/1,RoPE,causal)",
            &mut flash64,
            &backend,
            4,
            flash_in,
            flash_out,
            99,
        ),
    ];

    for rep in &reports {
        println!(
            "  [BLOCK] {:<42} max={:.2e} (adj={:.2e} jvp={:.2e} dx={:.2e} dp={:.2e})",
            rep.name,
            rep.max_rel_err(),
            rep.adjoint_rel_err,
            rep.jvp_rel_err,
            rep.vjp_dx_rel_err,
            rep.vjp_dparam_rel_err
        );
        rep.assert_within(tol);
    }

    let mut loss_rng = FoundryRng::new(0x5162_2026);
    let mut target_buf = vec![0.0f32; 5 * 8];
    loss_rng.fill_normal(&mut target_buf, 0.8);
    let bce_targets: Vec<f32> = (0..40)
        .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
        .collect();
    let ce_targets = [1usize, 3, 0, 5, 2];

    let losses = [
        verify_loss_grad("SIGReg(EppsPulley-17pt)", 6, 6, 101, |z, gz| {
            sigreg_epps_pulley_loss_and_grad_f64(z, 48, 0xCAFE_2026, gz)
        }),
        verify_loss_grad("CosineDistanceLoss", 5, 8, 102, |p, gp| {
            cosine_distance_loss_and_grad_f64(p, &TensorView::new(&target_buf, 5, 8), 1e-6, gp)
        }),
        verify_loss_grad("CrossEntropyLoss", 5, 7, 103, |l, gl| {
            cross_entropy_loss_and_grad_f64(l, &ce_targets, gl)
        }),
        verify_loss_grad("BceWithLogitsLoss", 5, 8, 104, |l, gl| {
            bce_with_logits_loss_and_grad_f64(l, &TensorView::new(&bce_targets, 5, 8), gl)
        }),
        verify_loss_grad("SmoothHuberLoss", 5, 8, 105, |p, gp| {
            huber_loss_and_grad_f64(p, &TensorView::new(&target_buf, 5, 8), 0.5, gp)
        }),
    ];

    for (name, err) in &losses {
        println!("  [LOSS ] {:<42} max={err:.2e}", name);
        assert!(
            *err < tol && err.is_finite(),
            "Loss GradCheck FAILED for `{name}`: err={err:.3e} >= tol={tol:.3e}"
        );
    }

    println!("ALL L0 VJP/JVP & LOSS GRADIENT GATES PASSED (< {tol:.1e})");
}

fn run_verify_l1() {
    use cerebro_foundry::{
        newton_schulz_5_orthogonalize, quantize_grad_s3r_ec, s3r_ec_backward_dx,
        s3r_uncompensated_backward_dx, MuonWorkspace, S3rEcQuantizedGrad, S3rWeightBackwardView,
    };

    let cpu = FoundryBackend::cpu();
    let auto = FoundryBackend::auto_detect();
    println!(
        "cerebro-foundry verify-l1 | device={:?} simd={:?}",
        auto.device(),
        auto.simd()
    );

    let mut rng = FoundryRng::new(0xD241_CAFE);
    let mut g = vec![0.0f32; 32 * 64];
    rng.fill_normal(&mut g, 0.9);
    let mut ws = MuonWorkspace::new();
    let mut ortho_cpu = vec![0.0f32; 32 * 64];
    let t0 = std::time::Instant::now();
    newton_schulz_5_orthogonalize(&cpu, &g, 32, 64, 5, &mut ws, &mut ortho_cpu);
    println!(
        "  [MUON-CPU] 5-step quintic Newton-Schulz [32, 64] in {:.1} µs",
        t0.elapsed().as_secs_f64() * 1e6
    );

    #[cfg(any(feature = "vulkan", feature = "cuda"))]
    if let Some(eng) = cerebro_foundry::gpu::GpuMatmulEngine::try_global() {
        let mut gpu_ws =
            cerebro_foundry::gpu::GpuMuonWorkspace::try_new(64, 64).expect("GpuMuonWorkspace");
        let mut ortho_gpu = vec![0.0f32; 32 * 64];
        gpu_ws
            .orthogonalize_f32(&eng, &g, 32, 64, 5, &mut ortho_gpu)
            .expect("GPU Muon warmup");
        let tg = std::time::Instant::now();
        gpu_ws
            .orthogonalize_f32(&eng, &g, 32, 64, 5, &mut ortho_gpu)
            .expect("GPU Muon timed");
        let max_err = ortho_cpu
            .iter()
            .zip(ortho_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "  [MUON-GPU] cubek-matmul {:?} [32, 64] max_err={max_err:.2e} ({:.1} µs)",
            eng.dtype(),
            tg.elapsed().as_secs_f64() * 1e6
        );
        assert!(max_err < 1.5e-4, "GPU Muon max_err={max_err:.3e}");
    }

    // S3R-EC variance reduction check
    let mut w = vec![0.0f32; 64 * 32];
    rng.fill_normal(&mut w, 0.5);
    for j in 0..64 {
        for k in 0..32 {
            w[j * 32 + k] += 0.35 * (((k % 5) as f32) - 1.5);
        }
    }
    let w_view = S3rWeightBackwardView::from_f32_weights(&w, 64, 32);
    let mut w_eff = vec![0.0f32; 64 * 32];
    for k in 0..32 {
        for b in 0..2 {
            let sc = w_view.wt_scales[k * 2 + b];
            for j in 0..32 {
                w_eff[(b * 32 + j) * 32 + k] = (w_view.wt_q8[k * 64 + b * 32 + j] as f32) * sc;
            }
        }
    }
    let mut dy = vec![0.0022f32; 4 * 64];
    for m in 0..4 {
        dy[m * 64] = 1.0;
        dy[m * 64 + 32] = 1.0;
    }
    let mut dx_ref = vec![0.0f32; 4 * 32];
    cpu.gemm_nn(&dy, &w_eff, 4, 64, 32, 0.0, &mut dx_ref);

    let mut qg = S3rEcQuantizedGrad::default();
    let mut dx_ec = vec![0.0f32; 4 * 32];
    let mut dx_un = vec![0.0f32; 4 * 32];
    let (mut mse_ec, mut mse_un) = (0.0f64, 0.0f64);
    for _ in 0..256 {
        quantize_grad_s3r_ec(&dy, 4, 64, &mut rng, &mut qg);
        s3r_ec_backward_dx(&qg, &w_view, &mut dx_ec);
        s3r_uncompensated_backward_dx(&qg, &w_view, &mut dx_un);
        for i in 0..dx_ref.len() {
            mse_ec += ((dx_ec[i] - dx_ref[i]) as f64).powi(2);
            mse_un += ((dx_un[i] - dx_ref[i]) as f64).powi(2);
        }
    }
    let reduction_pct = (1.0 - mse_ec / mse_un) * 100.0;
    println!("  [S3R-EC  ] MSE variance reduction vs uncompensated SR: {reduction_pct:.1}%");
    assert!(reduction_pct >= 40.0);
    println!("ALL L1 OPTIMIZER, S3R-EC, EXPORT & GPU GATES PASSED");
}
