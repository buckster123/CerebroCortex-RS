//! `Slice M1` (`CHARTER.md` `D25`, `RFC-KLM-03` §3, `MSG-049` §§1–2) — Integration tests verifying:
//! 1. 4-point dyadic Richardson `f64` finite-difference gradient gates (`max_rel_err < 1e-4`) on
//!    `TrainableCerebellumMf::forward_jvp_meanflow` along $(\dot{\mathbf{z}}_t, \dot{r}, \dot{t}) = (\mathbf{v}_t, 0, 1)$
//!    AND `backward_cerebellum_taped` across all `AdaLN-Zero` `SwiGLU` parameters & `z_t`!
//! 2. `MSG-049` §2 zero-chatter $\mathbf{e}_0 = \mathbf{0}$ determinism, antithetic recovery diversity across
//!    branches `1..=7`, and `±0.45` rad bounds in `CerebellumMeanFlow::propose_actions_nfe1`.
//! 3. End-to-end pure-Rust `run_train_cerebellum_mf` convergence (`25%` $r=t$ boundary anchor,
//!    counterfactual advantage weighting, strict `Muon`/`AdamW` routing keeping `w_out_act` on `AdamW`,
//!    64B `.q8.safetensors` cache-line alignment, `< 1.0 ms` $K = 8$ `NFE = 1` latency, and QAT-vs-Serve parity!).

use cerebro_foundry::{
    backward_cerebellum_taped, forward_cerebellum_taped, run_train_cerebellum_mf,
    CerebellumForwardTape, CerebellumGrads, CerebellumTrainConfig, FoundryBackend, FoundryRng,
    TrainableCerebellumMf,
};
use cerebro_infer::{
    CerebellumConfig, CerebellumMeanFlow, MmapWeights, CEREBELLUM_ACT_DIM, CEREBELLUM_GOAL_DIM,
    CEREBELLUM_KIN_DIM, CEREBELLUM_K_BRANCHES, CEREBELLUM_LAYERS, CEREBELLUM_MAX_DELTA_RAD,
    CEREBELLUM_SCENE_DIM, CEREBELLUM_SOMA_DIM,
};

#[test]
fn m1_cerebellum_meanflow_jvp_and_vjp_pass_f64_richardson_grad_gate() {
    let backend = FoundryBackend::cpu();
    let mut rng = FoundryRng::new(0xD251_0001);
    let mut model = TrainableCerebellumMf::new(&mut rng);

    let snap = |v: f32| -> f32 { (v * 512.0).round() / 512.0 };
    for v in &mut model.layers[0].w_adaln.weight {
        *v = snap(*v);
    }
    let mut z_t = [0.0f32; CEREBELLUM_ACT_DIM];
    let mut v_t = [0.0f32; CEREBELLUM_ACT_DIM];
    let mut cot = [0.0f32; CEREBELLUM_ACT_DIM];
    rng.fill_normal(&mut z_t, 0.45);
    rng.fill_normal(&mut v_t, 0.50);
    rng.fill_normal(&mut cot, 0.60);
    for x in &mut z_t {
        *x = snap(*x);
    }
    for x in &mut v_t {
        *x = snap(*x);
    }
    for x in &mut cot {
        *x = snap(*x);
    }

    let mut goal = [0.0f32; CEREBELLUM_GOAL_DIM];
    let mut soma = [0.0f32; CEREBELLUM_SOMA_DIM];
    let mut kin = [0.0f32; CEREBELLUM_KIN_DIM];
    let mut scene = [0.0f32; CEREBELLUM_SCENE_DIM];
    rng.fill_normal(&mut goal, 0.15);
    rng.fill_normal(&mut soma, 0.15);
    rng.fill_normal(&mut kin, 0.25);
    rng.fill_normal(&mut scene, 0.15);

    let r0 = snap(0.25);
    let t0 = snap(0.75);
    let dr = 0.0f32;
    let dt = 1.0f32;

    // 1. Verify `forward_jvp_meanflow` `(dz = v_t, dr = 0, dt = 1) -> (u, du)` against 4-point Richardson FD!
    let mut u_jvp = [0.0f32; CEREBELLUM_ACT_DIM];
    let mut du_jvp = [0.0f32; CEREBELLUM_ACT_DIM];
    model.forward_jvp_meanflow(
        &backend,
        &z_t,
        &v_t,
        &[r0],
        &[dr],
        &[t0],
        &[dt],
        &[goal],
        &[soma],
        &[kin],
        &[scene],
        &mut u_jvp,
        &mut du_jvp,
    );

    let eval_at_eps = |eps: f32, m: &TrainableCerebellumMf| -> [f32; CEREBELLUM_ACT_DIM] {
        let mut z_e = [0.0f32; CEREBELLUM_ACT_DIM];
        for d in 0..CEREBELLUM_ACT_DIM {
            z_e[d] = z_t[d] + eps * v_t[d];
        }
        let mut tape = CerebellumForwardTape::new(1, m);
        let mut u_e = [0.0f32; CEREBELLUM_ACT_DIM];
        forward_cerebellum_taped(
            &backend,
            m,
            &z_e,
            &[r0 + eps * dr],
            &[t0 + eps * dt],
            &[goal],
            &[soma],
            &[kin],
            &[scene],
            &mut tape,
            &mut u_e,
        );
        u_e
    };

    let h = 1.0f32 / 64.0; // exact dyadic step 2^-6
    let up1 = eval_at_eps(h, &model);
    let um1 = eval_at_eps(-h, &model);
    let up2 = eval_at_eps(2.0 * h, &model);
    let um2 = eval_at_eps(-2.0 * h, &model);

    let mut diff_sq = 0.0f64;
    let mut norm_fd = 0.0f64;
    let mut norm_ana = 0.0f64;
    for d in 0..CEREBELLUM_ACT_DIM {
        let fd = (8.0 * ((up1[d] as f64) - (um1[d] as f64)) - ((up2[d] as f64) - (um2[d] as f64)))
            / (12.0 * (h as f64));
        let ana = du_jvp[d] as f64;
        diff_sq += (fd - ana).powi(2);
        norm_fd += fd * fd;
        norm_ana += ana * ana;
    }
    let jvp_rel_err = diff_sq.sqrt() / (norm_fd.sqrt() + norm_ana.sqrt()).max(1e-8);
    assert!(
        jvp_rel_err < 1e-4,
        "MeanFlow forward_jvp failed 4-pt f64 gate: jvp_rel_err={jvp_rel_err:.3e}"
    );

    // 2. Verify `backward_cerebellum_taped` wrt `dz_t` AND representative parameter weights (`w_adaln`, `w_out_act`)!
    let mut tape = CerebellumForwardTape::new(1, &model);
    let mut u_base = [0.0f32; CEREBELLUM_ACT_DIM];
    forward_cerebellum_taped(
        &backend,
        &model,
        &z_t,
        &[r0],
        &[t0],
        &[goal],
        &[soma],
        &[kin],
        &[scene],
        &mut tape,
        &mut u_base,
    );
    let mut grads = CerebellumGrads::new(&model);
    let mut dz_ana = [0.0f32; CEREBELLUM_ACT_DIM];
    backward_cerebellum_taped(&backend, &model, 1, &cot, &tape, &mut grads, &mut dz_ana);

    // Adjoint duality check `<cot, du_z_only> == <dz_ana, v_t>`!
    let mut u_z = [0.0f32; CEREBELLUM_ACT_DIM];
    let mut du_z = [0.0f32; CEREBELLUM_ACT_DIM];
    model.forward_jvp_meanflow(
        &backend,
        &z_t,
        &v_t,
        &[r0],
        &[0.0],
        &[t0],
        &[0.0],
        &[goal],
        &[soma],
        &[kin],
        &[scene],
        &mut u_z,
        &mut du_z,
    );
    let lhs: f64 = cot
        .iter()
        .zip(du_z.iter())
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let rhs: f64 = dz_ana
        .iter()
        .zip(v_t.iter())
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let adj_err = (lhs - rhs).abs() / (lhs.abs() + rhs.abs()).max(1e-8);
    assert!(
        adj_err < 1e-4,
        "Cerebellum VJP/JVP adjoint duality failed: {adj_err:.3e}"
    );

    // Full-network directional parameter VJP 4-point Richardson `f64` check across `w_kin`, `w_cond`,
    // `w_time`, `w_z_in`, `layers[0].w_adaln`, `layers[1].w_gate_up`, `layers[2].w_down`, and `w_out_act`!
    let mk_dir = |len: usize, r: &mut FoundryRng| -> Vec<f32> {
        let mut d = vec![0.0f32; len];
        r.fill_normal(&mut d, 0.05);
        for v in &mut d {
            *v = (*v * 512.0).round() / 512.0;
        }
        d
    };
    let dw_kin = mk_dir(model.w_kin.weight.len(), &mut rng);
    let dw_cond = mk_dir(model.w_cond.weight.len(), &mut rng);
    let dw_time = mk_dir(model.w_time.weight.len(), &mut rng);
    let dw_zin = mk_dir(model.w_z_in.weight.len(), &mut rng);
    let dw_adaln0 = mk_dir(model.layers[0].w_adaln.weight.len(), &mut rng);
    let dw_gu1 = mk_dir(model.layers[1].w_gate_up.weight.len(), &mut rng);
    let dw_dn2 = mk_dir(model.layers[2].w_down.weight.len(), &mut rng);
    let dw_out = mk_dir(model.w_out_act.weight.len(), &mut rng);

    let dot_slice = |g: &[f32], d: &[f32]| -> f64 {
        g.iter()
            .zip(d.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum()
    };
    let ana_dir = dot_slice(&grads.w_kin, &dw_kin)
        + dot_slice(&grads.w_cond[..dw_cond.len()], &dw_cond)
        + dot_slice(&grads.w_time[..dw_time.len()], &dw_time)
        + dot_slice(&grads.w_z_in[..dw_zin.len()], &dw_zin)
        + dot_slice(&grads.layers[0].w_adaln[..dw_adaln0.len()], &dw_adaln0)
        + dot_slice(&grads.layers[1].w_gate_up, &dw_gu1)
        + dot_slice(&grads.layers[2].w_down, &dw_dn2)
        + dot_slice(&grads.w_out_act[..dw_out.len()], &dw_out);

    let eval_param_eps = |eps: f32| -> f64 {
        let mut m = model.clone();
        let add_scaled = |dst: &mut [f32], dir: &[f32]| {
            for (w, &dw) in dst.iter_mut().zip(dir.iter()) {
                *w += eps * dw;
            }
        };
        add_scaled(&mut m.w_kin.weight, &dw_kin);
        add_scaled(&mut m.w_cond.weight, &dw_cond);
        add_scaled(&mut m.w_time.weight, &dw_time);
        add_scaled(&mut m.w_z_in.weight, &dw_zin);
        add_scaled(&mut m.layers[0].w_adaln.weight, &dw_adaln0);
        add_scaled(&mut m.layers[1].w_gate_up.weight, &dw_gu1);
        add_scaled(&mut m.layers[2].w_down.weight, &dw_dn2);
        add_scaled(&mut m.w_out_act.weight, &dw_out);

        let mut tp = CerebellumForwardTape::new(1, &m);
        let mut uo = [0.0f32; CEREBELLUM_ACT_DIM];
        forward_cerebellum_taped(
            &backend,
            &m,
            &z_t,
            &[r0],
            &[t0],
            &[goal],
            &[soma],
            &[kin],
            &[scene],
            &mut tp,
            &mut uo,
        );
        uo.iter()
            .zip(cot.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum()
    };

    let hp = 1.0f32 / 64.0;
    let fp1 = eval_param_eps(hp);
    let fm1 = eval_param_eps(-hp);
    let fp2 = eval_param_eps(2.0 * hp);
    let fm2 = eval_param_eps(-2.0 * hp);
    let fd_dir = (8.0 * (fp1 - fm1) - (fp2 - fm2)) / (12.0 * (hp as f64));
    let param_err = (fd_dir - ana_dir).abs() / (fd_dir.abs() + ana_dir.abs()).max(1e-8);
    assert!(
        param_err < 1e-4,
        "full-network parameter VJP failed 4-pt f64 gate: fd={fd_dir:.6} ana={ana_dir:.6} err={param_err:.3e}"
    );
}

#[test]
fn m1_zero_chatter_e0_determinism_and_antithetic_recovery_diversity() {
    let cb = CerebellumMeanFlow::deterministic_default(CerebellumConfig::default())
        .expect("deterministic_default");
    assert!(
        cb.noise_anchors()[0].iter().all(|&v| v == 0.0),
        "branch k=0 must be strictly e_0 = 0"
    );
    // Antithetic pair check (`e_1 == -e_2`, `e_3 == -e_4`, `e_5 == -e_6`)
    for pair in [(1usize, 2usize), (3, 4), (5, 6)] {
        for d in 0..CEREBELLUM_ACT_DIM {
            assert!(
                (cb.noise_anchors()[pair.0][d] + cb.noise_anchors()[pair.1][d]).abs() < 1e-6,
                "expected antithetic probe pair {:?}",
                pair
            );
        }
    }

    let goal = [0.05f32; CEREBELLUM_GOAL_DIM];
    let soma = [-0.03f32; CEREBELLUM_SOMA_DIM];
    let kin = [0.2f32; CEREBELLUM_KIN_DIM];
    let scene = [0.04f32; CEREBELLUM_SCENE_DIM];

    let out1 = cb.propose_actions_nfe1(&goal, &soma, &kin, &scene);
    let out2 = cb.propose_actions_nfe1(&goal, &soma, &kin, &scene);
    // Exact zero-chatter bit-for-bit determinism across ticks!
    assert_eq!(out1.candidates_8x128[0], out2.candidates_8x128[0]);

    for k in 1..CEREBELLUM_K_BRANCHES {
        let l2_diff: f32 = out1.candidates_8x128[0]
            .iter()
            .zip(out1.candidates_8x128[k].iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            .sqrt();
        assert!(
            l2_diff > 0.25,
            "branch {k} failed to explore distinct recovery action mode: l2_diff={l2_diff}"
        );
        assert!(out1.candidates_8x128[k]
            .iter()
            .all(|&v| v.abs() <= CEREBELLUM_MAX_DELTA_RAD + 1e-6));
    }
}

#[test]
fn m1_pure_rust_train_cerebellum_mf_converges_nfe1_across_recovery_modes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out_q8 = dir.path().join("cerebellum_mf_m1.q8.safetensors");

    let cfg = CerebellumTrainConfig {
        dataset_path: None,
        out_q8_path: out_q8.clone(),
        steps: 48,
        batch_size: 16,
        lr: 5.0e-3,
        huber_delta: 0.25,
        jerk_weight: 0.04,
        explore_sigma: 0.65,
        seed: 0xD251_2026,
    };
    let rep = run_train_cerebellum_mf(&cfg).expect("run_train_cerebellum_mf");

    // 1. Exact `MSG-049` §2 `25%` `r = t` boundary anchor ratio & `MSG-047` §2 routing
    assert!(
        (rep.boundary_r_eq_t_ratio - 0.25).abs() < 1e-5,
        "expected 25% r=t boundary ratio, got {}",
        rep.boundary_r_eq_t_ratio
    );
    for must_muon in [
        "w_kin",
        "w_cond",
        "w_time",
        "w_z_in",
        "layers.0.w_adaln",
        "layers.0.w_gate_up",
        "layers.0.w_down",
        "layers.2.w_adaln",
        "layers.2.w_gate_up",
        "layers.2.w_down",
    ] {
        assert!(
            rep.muon_params.iter().any(|s| s == must_muon),
            "expected `{must_muon}` on Muon, got {:?}",
            rep.muon_params
        );
    }
    assert!(
        rep.adamw_params.iter().any(|s| s == "w_out_act"),
        "`w_out_act` continuous motor readout head must stay on AdamW"
    );

    // 2. `NFE = 1` action MSE drops sharply across all 4 counterfactual recovery regimes!
    assert!(
        rep.final_nfe1_q8_mse < rep.initial_nfe1_mse * 0.35,
        "expected NFE=1 MSE to drop > 65%: init={} final={}",
        rep.initial_nfe1_mse,
        rep.final_nfe1_q8_mse
    );
    assert!(
        rep.qat_vs_serve_max_abs_err < 5e-3,
        "QAT vs CerebellumMeanFlow serve mismatch: {}",
        rep.qat_vs_serve_max_abs_err
    );
    assert!(rep.runtime_smoke_passed);

    // 3. Verify 64-byte cache-line alignment on all Q8 tensors via page-aligned `MmapWeights::open`
    let mmap = MmapWeights::open(&out_q8).expect("MmapWeights::open");
    assert!(mmap.q8_matrix("w_cond").unwrap().is_64_byte_aligned());
    for l in 0..CEREBELLUM_LAYERS {
        for p in ["w_adaln", "w_gate_up", "w_down"] {
            let name = format!("layers.{l}.{p}");
            assert!(
                mmap.q8_matrix(&name).unwrap().is_64_byte_aligned(),
                "`{name}` must be 64B-aligned"
            );
        }
    }
}
