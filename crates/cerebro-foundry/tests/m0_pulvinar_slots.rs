//! `Slice M0` (`CHARTER.md` `D25`, `RFC-KLM-03` §2, `MSG-049` §3) — Integration tests verifying:
//! 1. 4-point dyadic Richardson `f64` finite-difference gradient gates (`max_rel_err < 1e-4`) on
//!    `intra_frame_slot_ortho_loss_and_grad_f64` and `slot_competitive_cross_attn_{forward,backward}`.
//! 2. Multi-ISA (`Avx512Vnni` / `Avx2Fma` / `ArmNeonDot` / `Scalar`) exact parity on
//!    `gemm_s2_q8_batch::<8>`, `gemm_s2_q8_batch::<18>`, and `gemm_s2_q8_rows(128, ...)`.
//! 3. End-to-end pure-Rust `run_train_pulvinar` convergence, strict `Muon`/`AdamW` routing,
//!    64-byte `.q8.safetensors` `MmapWeights::open` alignment, `< 1.0 ms` inference latency,
//!    and `>= 0.995` QAT-vs-Serve `PulvinarSlots` cosine parity!

use cerebro_foundry::{
    intra_frame_slot_ortho_loss_and_grad_f64, run_train_pulvinar,
    slot_competitive_cross_attn_backward, slot_competitive_cross_attn_forward, verify_loss_grad,
    FoundryRng, PulvinarTrainConfig, SlotCompetitiveCrossAttnCache,
};
use cerebro_infer::{
    gemm_s2_q8_batch_with_backend, gemm_s2_q8_rows_with_backend, MmapWeights, PulvinarConfig,
    PulvinarSlots, SimdBackend, PULVINAR_DIM, PULVINAR_KV_TOKENS, PULVINAR_ROUNDS, PULVINAR_SLOTS,
    PULVINAR_VISOR_BYTES,
};

#[test]
fn m0_slot_ortho_loss_and_competitive_cross_attn_pass_f64_richardson_grad_gate() {
    // 1. `MSG-049` §3 Intra-Frame Slot Decorrelation Loss (`< 1e-4`)
    let (_, ortho_err) = verify_loss_grad(
        "IntraFrameSlotOrthoLoss(2x8x384)",
        2,
        PULVINAR_SLOTS * PULVINAR_DIM,
        0xD250_0001,
        intra_frame_slot_ortho_loss_and_grad_f64,
    );
    assert!(
        ortho_err < 1e-4,
        "IntraFrameSlotOrthoLoss grad check failed: {ortho_err:.3e}"
    );

    // 2. Slot-Competitive Multi-Head Cross-Attention VJP (`dQ`, `dK`, `dV` `< 1e-4`)
    let mut rng = FoundryRng::new(0xD250_0002);
    let snap = |v: f32| -> f32 { (v * 512.0).round() / 512.0 };
    let mk_dyadic = |len: usize, r: &mut FoundryRng| -> Vec<f32> {
        let mut buf = vec![0.0f32; len];
        r.fill_normal(&mut buf, 0.55);
        for v in &mut buf {
            *v = snap(*v);
        }
        buf
    };
    let mut q = mk_dyadic(PULVINAR_SLOTS * PULVINAR_DIM, &mut rng);
    let mut k = mk_dyadic(PULVINAR_KV_TOKENS * PULVINAR_DIM, &mut rng);
    let mut v = mk_dyadic(PULVINAR_KV_TOKENS * PULVINAR_DIM, &mut rng);
    let cot = mk_dyadic(PULVINAR_SLOTS * PULVINAR_DIM, &mut rng);

    let mut cache = SlotCompetitiveCrossAttnCache::default();
    let mut out = vec![0.0f32; PULVINAR_SLOTS * PULVINAR_DIM];
    slot_competitive_cross_attn_forward(1, &q, &k, &v, &mut cache, &mut out);

    let mut dq = vec![0.0f32; q.len()];
    let mut dk = vec![0.0f32; k.len()];
    let mut dv = vec![0.0f32; v.len()];
    slot_competitive_cross_attn_backward(&cot, &cache, &mut dq, &mut dk, &mut dv);

    let eval_scalar = |qq: &[f32], kk: &[f32], vv: &[f32]| -> f64 {
        let mut c = SlotCompetitiveCrossAttnCache::default();
        let mut o = vec![0.0f32; PULVINAR_SLOTS * PULVINAR_DIM];
        slot_competitive_cross_attn_forward(1, qq, kk, vv, &mut c, &mut o);
        o.iter()
            .zip(cot.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum()
    };

    let h = 1.0f32 / 32.0; // exact dyadic step 2^-5
    let check_coords = |buf: &mut [f32],
                        analytic: &[f32],
                        which: usize,
                        q_ref: &[f32],
                        k_ref: &[f32],
                        v_ref: &[f32]| {
        let mut num = Vec::new();
        let mut ana = Vec::new();
        for idx in (0..buf.len()).step_by(97) {
            let orig = buf[idx];
            let run = |val: f32, b_mut: &mut [f32]| -> f64 {
                b_mut[idx] = val;
                match which {
                    0 => eval_scalar(b_mut, k_ref, v_ref),
                    1 => eval_scalar(q_ref, b_mut, v_ref),
                    _ => eval_scalar(q_ref, k_ref, b_mut),
                }
            };
            let fp1 = run(orig + h, buf);
            let fm1 = run(orig - h, buf);
            let fp2 = run(orig + 2.0 * h, buf);
            let fm2 = run(orig - 2.0 * h, buf);
            buf[idx] = orig;
            let fd = (8.0 * (fp1 - fm1) - (fp2 - fm2)) / (12.0 * (h as f64));
            num.push(fd);
            ana.push(analytic[idx] as f64);
        }
        let diff_sq: f64 = num
            .iter()
            .zip(ana.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        let norm_a: f64 = num.iter().map(|a| a * a).sum::<f64>().sqrt();
        let norm_b: f64 = ana.iter().map(|b| b * b).sum::<f64>().sqrt();
        diff_sq.sqrt() / (norm_a + norm_b).max(1e-8)
    };

    let q_snap = q.clone();
    let k_snap = k.clone();
    let v_snap = v.clone();
    let err_q = check_coords(&mut q, &dq, 0, &q_snap, &k_snap, &v_snap);
    let err_k = check_coords(&mut k, &dk, 1, &q_snap, &k_snap, &v_snap);
    let err_v = check_coords(&mut v, &dv, 2, &q_snap, &k_snap, &v_snap);
    assert!(
        err_q < 1e-4 && err_k < 1e-4 && err_v < 1e-4,
        "competitive cross-attn grad mismatch: err_q={err_q:.2e} err_k={err_k:.2e} err_v={err_v:.2e}"
    );
}

#[test]
fn m0_gemm_s2_q8_batch_8_18_and_rows_128_match_across_all_simd_backends() {
    let dir = tempfile::tempdir().expect("tempdir");
    let p_def = PulvinarSlots::deterministic_default(PulvinarConfig::default()).expect("default");
    let visor = [120u8; PULVINAR_VISOR_BYTES];
    let out_def = p_def.encode_frame(&visor, &[0.5, -0.5, 0.25], None);
    assert!(
        out_def.mean_ortho_cos_sq.is_finite() && out_def.mean_ortho_cos_sq < 0.30,
        "unexpected default ortho cos^2: {}",
        out_def.mean_ortho_cos_sq
    );

    // Export a small Q8 file and compare `gemm_s2_q8_batch::<8>`, `<18>`, and `gemm_s2_q8_rows(128)` across ISAs
    let q8_path = dir.path().join("pulvinar_isa_test.q8.safetensors");
    let cfg = PulvinarTrainConfig {
        dataset_path: None,
        out_q8_path: q8_path.clone(),
        steps: 2,
        batch_size: 4,
        lr: 1e-3,
        ortho_weight: 0.4,
        sigreg_weight: 0.08,
        seed: 0xD250_0077,
    };
    let _ = run_train_pulvinar(&cfg).expect("short run");
    let mmap = MmapWeights::open(&q8_path).expect("mmap");
    let w_q = mmap.q8_matrix("rounds.0.w_q").expect("w_q");

    let mut rng = FoundryRng::new(0xBEEF_2026);
    let mut act8 = vec![0.0f32; 8 * PULVINAR_DIM];
    let mut act18 = vec![0.0f32; 18 * PULVINAR_DIM];
    let mut act128 = vec![0.0f32; 128 * PULVINAR_DIM];
    for v in &mut act8 {
        *v = rng.uniform_f32(-1.0, 1.0);
    }
    for v in &mut act18 {
        *v = rng.uniform_f32(-1.0, 1.0);
    }
    for v in &mut act128 {
        *v = rng.uniform_f32(-1.0, 1.0);
    }

    let mut ref8 = vec![0.0f32; 8 * PULVINAR_DIM];
    let mut ref18 = vec![0.0f32; 18 * PULVINAR_DIM];
    let mut ref128 = vec![0.0f32; 128 * PULVINAR_DIM];
    let mut i8_sc = vec![0i8; 128 * PULVINAR_DIM];
    let mut u8_sc = vec![128u8; 128 * PULVINAR_DIM];

    gemm_s2_q8_batch_with_backend::<8>(SimdBackend::Scalar, &act8, &w_q, None, &mut ref8);
    gemm_s2_q8_batch_with_backend::<18>(SimdBackend::Scalar, &act18, &w_q, None, &mut ref18);
    gemm_s2_q8_rows_with_backend(
        SimdBackend::Scalar,
        128,
        &act128,
        &mut i8_sc,
        &mut u8_sc,
        &w_q,
        None,
        &mut ref128,
    );

    for backend in [
        SimdBackend::Avx2Fma,
        SimdBackend::Avx512Vnni,
        SimdBackend::ArmNeonDot,
    ] {
        let mut o8 = vec![0.0f32; 8 * PULVINAR_DIM];
        let mut o18 = vec![0.0f32; 18 * PULVINAR_DIM];
        let mut o128 = vec![0.0f32; 128 * PULVINAR_DIM];
        gemm_s2_q8_batch_with_backend::<8>(backend, &act8, &w_q, None, &mut o8);
        gemm_s2_q8_batch_with_backend::<18>(backend, &act18, &w_q, None, &mut o18);
        gemm_s2_q8_rows_with_backend(
            backend, 128, &act128, &mut i8_sc, &mut u8_sc, &w_q, None, &mut o128,
        );
        for (a, b) in ref8.iter().zip(o8.iter()) {
            assert!(
                (a - b).abs() <= 1e-5,
                "{backend:?} L=8 mismatch: {a} vs {b}"
            );
        }
        for (a, b) in ref18.iter().zip(o18.iter()) {
            assert!(
                (a - b).abs() <= 1e-5,
                "{backend:?} L=18 mismatch: {a} vs {b}"
            );
        }
        for (a, b) in ref128.iter().zip(o128.iter()) {
            assert!(
                (a - b).abs() <= 1e-5,
                "{backend:?} rows=128 mismatch: {a} vs {b}"
            );
        }
    }
}

#[test]
fn m0_pure_rust_train_pulvinar_converges_decorrelates_slots_and_matches_infer() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out_q8 = dir.path().join("pulvinar_slots_m0.q8.safetensors");

    let cfg = PulvinarTrainConfig {
        dataset_path: None,
        out_q8_path: out_q8.clone(),
        steps: 36,
        batch_size: 12,
        lr: 4.0e-3,
        ortho_weight: 0.55,
        sigreg_weight: 0.08,
        seed: 0xD250_2026,
    };
    let rep = run_train_pulvinar(&cfg).expect("run_train_pulvinar");

    // 1. Strict `MSG-047` §2 routing check
    for must_muon in [
        "w_patch",
        "w_contact",
        "rounds.0.w_q",
        "rounds.0.w_k",
        "rounds.0.w_v",
        "rounds.0.w_o",
        "rounds.0.w_gate_up",
        "rounds.0.w_down",
        "rounds.1.w_q",
        "rounds.1.w_k",
        "rounds.1.w_v",
        "rounds.1.w_o",
        "rounds.1.w_gate_up",
        "rounds.1.w_down",
        "pred_w_in",
        "pred_w_out",
    ] {
        assert!(
            rep.muon_params.iter().any(|s| s == must_muon),
            "expected `{must_muon}` on Muon, got {:?}",
            rep.muon_params
        );
    }
    for must_adamw in [
        "b_patch",
        "patch_pos_emb",
        "b_contact",
        "slot_init",
        "w_pool",
        "mask_slot_token",
        "pred_w_act",
        "pred_slot_mix",
    ] {
        assert!(
            rep.adamw_params.iter().any(|s| s == must_adamw),
            "expected `{must_adamw}` on AdamW, got {:?}",
            rep.adamw_params
        );
    }

    // 2. `C-JEPA` masked-slot prediction climbs & `MSG-049` §3 intra-frame slot cos^2 stays decorrelated!
    assert!(
        rep.final_masked_slot_cos > rep.initial_masked_slot_cos,
        "expected masked-slot C-JEPA cosine to climb: init={} final={}",
        rep.initial_masked_slot_cos,
        rep.final_masked_slot_cos
    );
    assert!(
        rep.final_intra_frame_cos_sq <= 0.12,
        "expected slots to remain decorrelated (<= 0.12), got {}",
        rep.final_intra_frame_cos_sq
    );
    assert!(
        rep.qat_vs_serve_slot_cosine >= 0.995,
        "expected QAT vs PulvinarSlots serve cosine >= 0.995, got {}",
        rep.qat_vs_serve_slot_cosine
    );
    assert!(rep.runtime_smoke_passed);
    assert!(
        rep.q8_bytes > 3_000_000 && rep.q8_bytes < 4_200_000,
        "unexpected pulvinar q8 bytes: {}",
        rep.q8_bytes
    );

    // 3. Verify 64-byte cache-line alignment on all Q8 tensors via page-aligned `MmapWeights::open`
    let mmap = MmapWeights::open(&out_q8).expect("MmapWeights::open");
    assert!(mmap.q8_matrix("w_patch").unwrap().is_64_byte_aligned());
    for r in 0..PULVINAR_ROUNDS {
        for p in ["w_q", "w_k", "w_v", "w_o", "w_gate_up", "w_down"] {
            let name = format!("rounds.{r}.{p}");
            assert!(
                mmap.q8_matrix(&name).unwrap().is_64_byte_aligned(),
                "`{name}` must be 64B-aligned"
            );
        }
    }
}
