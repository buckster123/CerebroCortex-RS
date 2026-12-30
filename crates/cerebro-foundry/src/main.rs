//! `cerebro-foundry` CLI — pure-Rust organ model training & `f64` VJP/JVP verification harness (`CHARTER.md` `D24`).

use clap::{Parser, Subcommand};

use cerebro_foundry::{
    ops::{
        bce_with_logits_loss_and_grad_f64, cosine_distance_loss_and_grad_f64,
        cross_entropy_loss_and_grad_f64, huber_loss_and_grad_f64,
        sigreg_epps_pulley_loss_and_grad_f64, CayleyBaoabBlock, FlashAttentionBlock,
        GlialBallSquashBlock, HouseholderEwaldDeltaBlock, ImplicitCayleyBlock, LinearBlock,
        RmsNormBlock, S2TripletNormBlock, SwiGluBlock,
    },
    verify_block_vjp_and_jvp, verify_loss_grad, FoundryBackend, FoundryRng, TensorView,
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
}

fn main() {
    let cli = Cli::parse();
    match cli.cmd {
        Command::VerifyGradients { tol } => run_verify_gradients(tol),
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
