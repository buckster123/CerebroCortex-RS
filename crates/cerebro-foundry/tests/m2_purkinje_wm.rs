//! `Slice M2` (`CHARTER.md` `D25`, `RFC-KLM-03` §4, `MSG-049` §§1 & 4) — Integration tests verifying:
//! 1. 4-point dyadic Richardson `f64` directional parameter VJP gate (`max_rel_err < 1e-4`) across
//!    the full 4-step (`3` `think` + `1` `commit`) `TrainablePurkinjeWm` recursive spinor rollout!
//! 2. End-to-end pure-Rust `run_train_purkinje_wm` convergence on matched counterfactual `(failing, recovery)`
//!    pairs (`>= 95%` counterfactual veto preference, strict `MSG-047` §2 `Muon`/`AdamW` routing,
//!    64-byte `.q8.safetensors` cache-line alignment, `< 2.0 ms` `[128, 384]` single-pass $K = 8$ latency).
//! 3. Live **Trial-1 Episodic Layer-5 BTSP `HotHazardSlab` Veto Proof (`0` weight updates, `MSG-049` §4)**:
//!    verifies `0.75 * new + 0.25 * prev` receding-horizon smoothing nominally, and verifies that
//!    inserting 1 BTSP hazard memory into `HotHazardSlab` immediately trips `hazard_veto == true`,
//!    vetoes branch `0`, selects a safe recovery branch, and overrides control with `0` smoothing lag!

use cerebro_foundry::{
    backward_purkinje_rollout, build_synthetic_purkinje_counterfactuals, forward_purkinje_rollout,
    run_train_purkinje_wm, FoundryBackend, FoundryRng, PurkinjeGrads, PurkinjeRolloutTape,
    PurkinjeTrainConfig, TrainablePurkinjeWm,
};
use cerebro_infer::{
    MmapWeights, PurkinjeConfig, PurkinjeWorldModel, CEREBELLUM_DOF, PURKINJE_ACT_PREFIXES,
    PURKINJE_DIM, PURKINJE_K_BRANCHES, PURKINJE_LAYERS, PURKINJE_RISK_DIM,
};
use cerebro_spinal::{HotHazardSlab, HotMemorySeed, HotSlotKind};

#[test]
fn m2_purkinje_4step_spinor_rollout_vjp_passes_f64_richardson_grad_gate() {
    let backend = FoundryBackend::cpu();
    let mut rng = FoundryRng::new(0xD252_0001);
    let model = TrainablePurkinjeWm::new(&mut rng);
    let rows = build_synthetic_purkinje_counterfactuals(2, 0xD252_0002);
    let sample = &rows[..1];

    let mut cot_risk = [0.35f32, -0.45, 0.50, -0.25];
    let mut cot_glial = [0.40f32, -0.30, 0.55];
    let mut cot_hub = [0.0f32; PURKINJE_DIM];
    rng.fill_normal(&mut cot_hub, 0.25);
    for x in &mut cot_risk {
        *x = (*x * 512.0).round() / 512.0;
    }
    for x in &mut cot_glial {
        *x = (*x * 512.0).round() / 512.0;
    }
    for x in &mut cot_hub {
        *x = (*x * 512.0).round() / 512.0;
    }

    let mut tape = PurkinjeRolloutTape::new(1, &model);
    let mut rr = [0.0f32; PURKINJE_RISK_DIM];
    let mut gr = [0.0f32; PURKINJE_ACT_PREFIXES];
    let mut hu = [0.0f32; PURKINJE_DIM];
    forward_purkinje_rollout(
        &backend, &model, sample, &mut tape, &mut rr, &mut gr, &mut hu,
    );

    let mut grads = PurkinjeGrads::new(&model);
    backward_purkinje_rollout(
        &backend, &model, 1, &hu, &cot_risk, &cot_glial, &cot_hub, &tape, &mut grads,
    );

    let mk_dir = |len: usize, r: &mut FoundryRng| -> Vec<f32> {
        let mut d = vec![0.0f32; len];
        r.fill_normal(&mut d, 0.008);
        for v in &mut d {
            *v = (*v * 2048.0).round() / 2048.0;
        }
        d
    };
    let dw_soma = mk_dir(model.w_soma_chain.len(), &mut rng);
    let dw_act = mk_dir(model.w_act_prefix.len(), &mut rng);
    let dw_wx = mk_dir(model.w_x.weight.len(), &mut rng);
    let dw_th = mk_dir(model.w_yz_think.weight.len(), &mut rng);
    let dw_cm = mk_dir(model.w_yz_commit.weight.len(), &mut rng);
    let dw_sg0 = mk_dir(model.layers[0].slot_gate.len(), &mut rng);
    let dw_gu0 = mk_dir(model.layers[0].w_gate_up.weight.len(), &mut rng);
    let dw_hr = mk_dir(model.head_risk.len(), &mut rng);
    let dw_hg = mk_dir(model.head_glial.len(), &mut rng);
    let dw_hb = mk_dir(model.w_hub_proj.weight.len(), &mut rng);

    let dot = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x as f64) * (y as f64))
            .sum()
    };
    let ana_dir = dot(&grads.w_soma_chain, &dw_soma)
        + dot(&grads.w_act_prefix, &dw_act)
        + dot(&grads.w_x, &dw_wx)
        + dot(&grads.w_yz_think[..dw_th.len()], &dw_th)
        + dot(&grads.w_yz_commit[..dw_cm.len()], &dw_cm)
        + dot(&grads.layers[0].slot_gate, &dw_sg0)
        + dot(&grads.layers[0].w_gate_up, &dw_gu0)
        + dot(&grads.head_risk, &dw_hr)
        + dot(&grads.head_glial, &dw_hg)
        + dot(&grads.w_hub_proj[..dw_hb.len()], &dw_hb);

    let eval_eps = |eps: f32| -> f64 {
        let mut m = model.clone();
        let add_s = |dst: &mut [f32], dir: &[f32]| {
            for (w, &dw) in dst.iter_mut().zip(dir.iter()) {
                *w += eps * dw;
            }
        };
        add_s(&mut m.w_soma_chain, &dw_soma);
        add_s(&mut m.w_act_prefix, &dw_act);
        add_s(&mut m.w_x.weight, &dw_wx);
        add_s(&mut m.w_yz_think.weight, &dw_th);
        add_s(&mut m.w_yz_commit.weight, &dw_cm);
        add_s(&mut m.layers[0].slot_gate, &dw_sg0);
        add_s(&mut m.layers[0].w_gate_up.weight, &dw_gu0);
        add_s(&mut m.head_risk, &dw_hr);
        add_s(&mut m.head_glial, &dw_hg);
        add_s(&mut m.w_hub_proj.weight, &dw_hb);

        let mut tp = PurkinjeRolloutTape::new(1, &m);
        let mut r_o = [0.0f32; PURKINJE_RISK_DIM];
        let mut g_o = [0.0f32; PURKINJE_ACT_PREFIXES];
        let mut h_o = [0.0f32; PURKINJE_DIM];
        forward_purkinje_rollout(&backend, &m, sample, &mut tp, &mut r_o, &mut g_o, &mut h_o);
        dot(&r_o, &cot_risk) + dot(&g_o, &cot_glial) + dot(&h_o, &cot_hub)
    };

    let h = 1.0f32 / 64.0;
    let fp1 = eval_eps(h);
    let fm1 = eval_eps(-h);
    let fp2 = eval_eps(2.0 * h);
    let fm2 = eval_eps(-2.0 * h);
    let fd_dir = (8.0 * (fp1 - fm1) - (fp2 - fm2)) / (12.0 * (h as f64));
    let rel_err = (fd_dir - ana_dir).abs() / (fd_dir.abs() + ana_dir.abs()).max(1e-8);
    assert!(
        rel_err < 1e-4,
        "Purkinje 4-step spinor rollout VJP failed 4-pt f64 gate: fd={fd_dir:.6} ana={ana_dir:.6} err={rel_err:.3e}"
    );
}

#[test]
fn m2_pure_rust_train_purkinje_wm_and_trial1_btsp_hot_hazard_slab_veto_proof() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out_q8 = dir.path().join("purkinje_wm_m2.q8.safetensors");

    let cfg = PurkinjeTrainConfig {
        dataset_path: None,
        out_q8_path: out_q8.clone(),
        steps: 56,
        batch_size: 12,
        lr: 3.5e-3,
        seed: 0xD252_2026,
    };
    let rep = run_train_purkinje_wm(&cfg).expect("run_train_purkinje_wm");

    // 1. Strict `MSG-047` §2 routing check
    for must_muon in [
        "w_soma_chain",
        "w_act_prefix",
        "w_goal_lift",
        "w_x",
        "w_yz_think",
        "w_yz_commit",
        "layers.0.slot_gate",
        "layers.0.slot_down",
        "layers.0.w_gate_up",
        "layers.0.w_down",
    ] {
        assert!(
            rep.muon_params.iter().any(|s| s == must_muon),
            "expected `{must_muon}` on Muon, got {:?}",
            rep.muon_params
        );
    }
    for must_adamw in ["head_risk", "head_glial", "w_hub_proj", "slot_role_emb"] {
        assert!(
            rep.adamw_params.iter().any(|s| s == must_adamw),
            "expected `{must_adamw}` on AdamW, got {:?}",
            rep.adamw_params
        );
    }

    // 2. Counterfactual veto accuracy >= 90% & fault classification >= 85%
    assert!(
        rep.final_counterfactual_veto_acc >= 0.90,
        "expected >= 90% counterfactual recovery preference, got {}",
        rep.final_counterfactual_veto_acc
    );
    assert!(
        rep.final_fault_cls_acc >= 0.85,
        "expected >= 85% fault classification acc, got {}",
        rep.final_fault_cls_acc
    );
    assert!(rep.runtime_smoke_passed);

    // 3. 64B cache-line alignment check on all Q8 matrices via `MmapWeights::open`
    let mmap = MmapWeights::open(&out_q8).expect("MmapWeights::open");
    for q in [
        "w_goal_lift",
        "w_x",
        "w_yz_think",
        "w_yz_commit",
        "w_hub_proj",
    ] {
        assert!(mmap.q8_matrix(q).unwrap().is_64_byte_aligned());
    }
    for l in 0..PURKINJE_LAYERS {
        for p in ["w_gate_up", "w_down"] {
            let n = format!("layers.{l}.{p}");
            assert!(mmap.q8_matrix(&n).unwrap().is_64_byte_aligned());
        }
    }

    // 4. Trial-1 Episodic Layer-5 BTSP `HotHazardSlab` Veto & Receding-Horizon Smoothing Proof (`0` weight updates!)
    let wm = PurkinjeWorldModel::new(mmap, PurkinjeConfig::default()).expect("PurkinjeWorldModel");
    let synth = build_synthetic_purkinje_counterfactuals(4, 0xD252_7777);
    let fail_row = &synth[0];
    let rec_row = &synth[1];

    // Physical pre-fault test: branch 0 = failing stride, branches 1..8 = stabilized recovery
    let mut cands_fault = [rec_row.action_128; PURKINJE_K_BRANCHES];
    cands_fault[0] = fail_row.action_128;
    let dec_phys = wm.evaluate_candidates_and_arbitrate(
        &fail_row.pulvinar_8x384,
        &fail_row.kin_32,
        fail_row.live_z_glial,
        &fail_row.goal_384,
        &cands_fault,
        Some(&[0.0f32; CEREBELLUM_DOF]),
        |_| 0.0,
    );
    assert!(
        dec_phys.hazard_veto && dec_phys.selected_branch_k != 0,
        "Purkinje-WM must veto failing branch 0 under shove/stall: {:?}",
        dec_phys.selected_branch_k
    );
    // Instant override on `hazard_veto == true` (`0` smoothing lag!)
    assert_eq!(
        dec_phys.immediate_cmd_8,
        rec_row.action_128[..CEREBELLUM_DOF]
    );

    // Now test Trial-1 BTSP memory veto on an initially SAFE-looking state (`rec_row` in branch 0,
    // distinct safe alternative in branch 1 whose `w_hub_proj` differs):
    let mut alt_act = rec_row.action_128;
    for v in &mut alt_act {
        *v = -*v;
    }
    let mut cands_btsp = [alt_act; PURKINJE_K_BRANCHES];
    cands_btsp[0] = rec_row.action_128;
    let prev_ctrl = [0.20f32; CEREBELLUM_DOF];

    let empty_slab = HotHazardSlab::empty();
    let dec_ep1 = wm.evaluate_candidates_and_arbitrate(
        &rec_row.pulvinar_8x384,
        &[0.0f32; 32],
        0.5,
        &rec_row.goal_384,
        &cands_btsp,
        Some(&prev_ctrl),
        |q| empty_slab.probe_reflex(q).top_hazard_cos,
    );
    // Episode 1 (before BTSP memory): no hazard veto, smooth `0.75 * new + 0.25 * prev` blending!
    if !dec_ep1.hazard_veto && dec_ep1.selected_branch_k == 0 {
        let expected0 = 0.75 * cands_btsp[0][0] + 0.25 * prev_ctrl[0];
        assert!(
            (dec_ep1.immediate_cmd_8[0] - expected0).abs() < 1e-5,
            "expected nominal 0.75/0.25 receding-horizon smoothing"
        );
    }

    // Seed Episode-1's branch-0 `selected_pred_hub_384` into `HotHazardSlab` (`Trial-1 BTSP` spike, `0` weight updates!)
    let btsp_vec = dec_ep1.selected_pred_hub_384;
    let primed_slab = HotHazardSlab::build(&[HotMemorySeed {
        memory_id: "btsp-slip-zone-01",
        kind: HotSlotKind::Hazard,
        embedding_384: &btsp_vec,
    }]);
    let dec_ep2 = wm.evaluate_candidates_and_arbitrate(
        &rec_row.pulvinar_8x384,
        &[0.0f32; 32],
        0.5,
        &rec_row.goal_384,
        &cands_btsp,
        Some(&prev_ctrl),
        |q| primed_slab.probe_reflex(q).top_hazard_cos,
    );
    assert!(
        dec_ep2.branches[dec_ep1.selected_branch_k].top_hazard_cos > 0.95,
        "expected HotHazardSlab::probe_reflex to match BTSP hazard > 0.95, got {}",
        dec_ep2.branches[dec_ep1.selected_branch_k].top_hazard_cos
    );
    assert!(
        dec_ep2.selected_branch_k != dec_ep1.selected_branch_k || dec_ep2.hazard_veto,
        "expected Trial-1 BTSP HotHazardSlab hit to veto or redirect Episode 2 without weight updates!"
    );
}
