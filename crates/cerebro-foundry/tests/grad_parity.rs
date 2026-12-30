//! `Slice L0` (`CHARTER.md` `D24`, `MSG-047` §1 & §4) — `f64` Central Finite-Difference
//! & Adjoint-Duality Verification Suite across all `cerebro-foundry` operators and losses.

use cerebro_foundry::{
    ops::{
        bce_with_logits_loss_and_grad_f64, cayley_forward3, cayley_vjp3,
        cosine_distance_loss_and_grad_f64, cross_entropy_loss_and_grad_f64,
        fake_quantize_q8_block32_in_place, fake_quantize_s2_127_in_place, huber_loss_and_grad_f64,
        sigreg_epps_pulley_loss_and_grad_f64, CayleyBaoabBlock, FlashAttentionBlock,
        GlialBallSquashBlock, HouseholderEwaldDeltaBlock, ImplicitCayleyBlock, LinearBlock,
        RmsNormBlock, S2TripletNormBlock, SwiGluBlock,
    },
    verify_block_vjp_and_jvp, verify_loss_grad, FoundryArena, FoundryBackend, FoundryRng,
    TensorView,
};

const GRAD_TOL: f64 = 1e-4;

#[test]
fn msg047_implicit_cayley_analytical_spot_check_and_4_line_vjp_jvp() {
    // Exact analytical check from `MSG-047` §1:
    // At u = (0, 0, 0.5), s = (1, 0, 0), ds' = (0, 1, 0):
    // w x q == (0, 0, +0.96) == d/du_z [2 u_z / (1 + u_z^2)] |_{u_z = 0.5}
    let u = [0.0f32, 0.0, 0.5];
    let s = [1.0f32, 0.0, 0.0];
    let ds_next = [0.0f32, 1.0, 0.0];

    let (s_next, w) = cayley_forward3(u, s);
    // (1 - 0.25)/1.25 = 0.6, 2*0.5/1.25 = 0.8
    assert!((s_next[0] - 0.6).abs() < 1e-6);
    assert!((s_next[1] - 0.8).abs() < 1e-6);
    assert!(s_next[2].abs() < 1e-6);

    let (du, _ds) = cayley_vjp3(u, w, ds_next);
    assert!(du[0].abs() < 1e-6);
    assert!(du[1].abs() < 1e-6);
    assert!(
        (du[2] - 0.96).abs() < 1e-6,
        "expected du_z = 0.96, got {}",
        du[2]
    );

    let backend = FoundryBackend::cpu();
    let mut blk = ImplicitCayleyBlock::new(5);
    let rep =
        verify_block_vjp_and_jvp("ImplicitCayleyBlock", &mut blk, &backend, 4, 30, 15, 0xCA11);
    rep.assert_within(GRAD_TOL);
}

#[test]
fn linear_rmsnorm_s2norm_and_swiglu_match_f64_finite_differences() {
    let backend = FoundryBackend::cpu();
    let mut rng = FoundryRng::new(0x1010_2026);

    let mut lin_bias = LinearBlock::new_kaiming(16, 11, true, &mut rng);
    assert!(!lin_bias.is_muon_eligible());
    verify_block_vjp_and_jvp("Linear(16->11,bias)", &mut lin_bias, &backend, 4, 16, 11, 1)
        .assert_within(GRAD_TOL);

    let mut lin_muon = LinearBlock::new_kaiming(16, 20, false, &mut rng);
    assert!(lin_muon.is_muon_eligible());
    verify_block_vjp_and_jvp(
        "Linear(16->20,nobias)",
        &mut lin_muon,
        &backend,
        3,
        16,
        20,
        2,
    )
    .assert_within(GRAD_TOL);

    let mut rms = RmsNormBlock::new(14, 1e-5);
    for (i, w) in rms.weight.iter_mut().enumerate() {
        *w = 0.75 + 0.05 * (i as f32);
    }
    verify_block_vjp_and_jvp("RmsNorm(14)", &mut rms, &backend, 4, 14, 14, 3)
        .assert_within(GRAD_TOL);

    // Smooth `eps_sq` S2TripletNormBlock (`MSG-047` §1), including larger `eps_sq` near zero drive
    let mut s2_tight = S2TripletNormBlock::new(5, 1e-6);
    verify_block_vjp_and_jvp(
        "S2TripletNorm(5,1e-6)",
        &mut s2_tight,
        &backend,
        4,
        15,
        15,
        4,
    )
    .assert_within(GRAD_TOL);

    let mut s2_near_zero = S2TripletNormBlock::new(4, 5e-2);
    verify_block_vjp_and_jvp(
        "S2TripletNorm(4,5e-2)",
        &mut s2_near_zero,
        &backend,
        4,
        12,
        12,
        5,
    )
    .assert_within(GRAD_TOL);

    let mut swiglu = SwiGluBlock::new(12);
    verify_block_vjp_and_jvp("SwiGlu(24->12)", &mut swiglu, &backend, 4, 24, 12, 6)
        .assert_within(GRAD_TOL);
}

#[test]
fn glial_ball_squash_and_cayley_baoab_match_f64_finite_differences() {
    let backend = FoundryBackend::cpu();

    let mut glial = GlialBallSquashBlock::new(5, 1e-5);
    verify_block_vjp_and_jvp("GlialBallSquash(5)", &mut glial, &backend, 4, 15, 20, 7)
        .assert_within(GRAD_TOL);

    let mut baoab = CayleyBaoabBlock::new(4, 0.35, 1.2, 0.25, 0.45);
    verify_block_vjp_and_jvp("CayleyBaoab(4)", &mut baoab, &backend, 3, 36, 24, 8)
        .assert_within(GRAD_TOL);
}

#[test]
fn householder_ewald_delta_6_head_matches_f64_finite_differences() {
    let backend = FoundryBackend::cpu();
    let mut ewald = HouseholderEwaldDeltaBlock::new(6, 4, 1e-5);
    let (in_c, out_c) = (ewald.input_cols(), ewald.output_cols());
    verify_block_vjp_and_jvp(
        "HouseholderEwaldDelta(6x4)",
        &mut ewald,
        &backend,
        2,
        in_c,
        out_c,
        9,
    )
    .assert_within(GRAD_TOL);
}

#[test]
fn flash_attention_64_and_32_causal_bidir_gqa_rope_match_f64_finite_differences() {
    let backend = FoundryBackend::cpu();

    let mut attn64_causal_gqa = FlashAttentionBlock::<64>::new_gqa(2, 1, true, Some(10_000.0));
    let (in64, out64) = (attn64_causal_gqa.input_cols(), attn64_causal_gqa.q_dim());
    verify_block_vjp_and_jvp(
        "FlashAttention<64>(GQA 2/1,causal,RoPE)",
        &mut attn64_causal_gqa,
        &backend,
        4,
        in64,
        out64,
        10,
    )
    .assert_within(GRAD_TOL);

    let mut attn32_bidir_mha = FlashAttentionBlock::<32>::new_mha(2, false, None);
    let (in32, out32) = (attn32_bidir_mha.input_cols(), attn32_bidir_mha.q_dim());
    verify_block_vjp_and_jvp(
        "FlashAttention<32>(MHA 2,bidir,noRoPE)",
        &mut attn32_bidir_mha,
        &backend,
        4,
        in32,
        out32,
        11,
    )
    .assert_within(GRAD_TOL);
}

#[test]
fn all_five_losses_match_f64_finite_differences() {
    let mut rng = FoundryRng::new(0x55AA_2026);
    let mut target = vec![0.0f32; 5 * 8];
    rng.fill_normal(&mut target, 0.7);
    let bce_tgt: Vec<f32> = (0..40).map(|i| ((i * 7) % 3 == 0) as u8 as f32).collect();
    let ce_tgt = [2usize, 0, 4, 1, 5];

    let (_, err_sigreg) = verify_loss_grad("SIGReg", 6, 6, 201, |z, gz| {
        sigreg_epps_pulley_loss_and_grad_f64(z, 64, 0x1234_5678, gz)
    });
    assert!(err_sigreg < GRAD_TOL, "SIGReg rel_err={err_sigreg:.3e}");

    let (_, err_cos) = verify_loss_grad("Cosine", 5, 8, 202, |p, gp| {
        cosine_distance_loss_and_grad_f64(p, &TensorView::new(&target, 5, 8), 1e-5, gp)
    });
    assert!(err_cos < GRAD_TOL, "Cosine rel_err={err_cos:.3e}");

    let (_, err_ce) = verify_loss_grad("CrossEntropy", 5, 6, 203, |l, gl| {
        cross_entropy_loss_and_grad_f64(l, &ce_tgt, gl)
    });
    assert!(err_ce < GRAD_TOL, "CrossEntropy rel_err={err_ce:.3e}");

    let (_, err_bce) = verify_loss_grad("BCEWithLogits", 5, 8, 204, |l, gl| {
        bce_with_logits_loss_and_grad_f64(l, &TensorView::new(&bce_tgt, 5, 8), gl)
    });
    assert!(err_bce < GRAD_TOL, "BCEWithLogits rel_err={err_bce:.3e}");

    let (_, err_huber) = verify_loss_grad("Huber", 5, 8, 205, |p, gp| {
        huber_loss_and_grad_f64(p, &TensorView::new(&target, 5, 8), 0.4, gp)
    });
    assert!(err_huber < GRAD_TOL, "Huber rel_err={err_huber:.3e}");
}

#[test]
fn round_ties_even_qat_and_zero_alloc_arena_invariants() {
    // Verify `MSG-047` §4 ties-to-even (`0.5 -> 0.0`, `1.5 -> 2.0`, `2.5 -> 2.0`, `-2.5 -> -2.0`)
    let mut s2 = [0.5f32 / 127.0, 1.5 / 127.0, 2.5 / 127.0, -2.5 / 127.0];
    fake_quantize_s2_127_in_place(&mut s2);
    assert_eq!((s2[0] * 127.0).round() as i32, 0);
    assert_eq!((s2[1] * 127.0).round() as i32, 2);
    assert_eq!((s2[2] * 127.0).round() as i32, 2);
    assert_eq!((s2[3] * 127.0).round() as i32, -2);

    let mut q8 = vec![0.0f32; 32];
    q8[0] = 127.0;
    q8[1] = 0.5;
    q8[2] = 1.5;
    q8[3] = 2.5;
    fake_quantize_q8_block32_in_place(&mut q8, 32);
    assert_eq!(q8[1], 0.0);
    assert_eq!(q8[2], 2.0);
    assert_eq!(q8[3], 2.0);

    // Zero-reallocation `FoundryArena` reset loop
    let mut arena = FoundryArena::with_capacity(1024);
    let cap_before = arena.capacity();
    for _ in 0..32 {
        arena.reset();
        let a = arena.alloc_zeroed(256);
        a[0] = 1.0;
        let b = arena.alloc_zeroed(256);
        b[255] = 2.0;
    }
    assert_eq!(arena.capacity(), cap_before);
}
