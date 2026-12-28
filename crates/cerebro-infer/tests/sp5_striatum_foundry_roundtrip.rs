//! Slice `SP5` (`CHARTER.md` `D21`, `Specs 05 & 06`, `MSG-002` §A `PF-06` & §B.3) — `$0.00` Offline
//! `python3 -I` $\leftrightarrow$ Rust `striatum-trm-v1/model.q8.safetensors` 64-byte alignment,
//! recursive `(S^2)^{128}` Glial parity (`cos >= 0.9999`), Mode A 3-step `$STEP_OUT_0..1` DAG
//! compound planner, and Mode B FiD `<ABSTAIN>` gate contract test.

use std::{path::PathBuf, process::Command};

use cerebro_infer::{
    ActiveRegisterMask, BrocaVerbProfile, MmapWeights, StriatumConfig, StriatumFidOutcome,
    StriatumMode, StriatumPlanOutcome, StriatumTrm, STRIATUM_DIM, STRIATUM_SLOTS,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-12)
}

#[test]
fn python_striatum_trm_q8_safetensors_and_dag_parity_at_zero_spend() {
    let root = repo_root();
    let script = root.join("scripts/foundry/striatum/train_striatum_trm.py");
    let out_dir = std::env::temp_dir().join(format!("cerebro_sp5_striatum_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    let status = Command::new("python3")
        .arg("-I")
        .arg(&script)
        .arg("--export-synthetic")
        .arg("--out-dir")
        .arg(&out_dir)
        .status()
        .expect("python3 -I must run");
    assert!(
        status.success(),
        "train_striatum_trm.py --export-synthetic failed"
    );

    let parity: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out_dir.join("striatum_trm_parity.json")).unwrap(),
    )
    .unwrap();

    let q8_path = out_dir.join("striatum-trm-v1/model.q8.safetensors");
    let mmap = MmapWeights::open(&q8_path).unwrap();
    for q8_key in [
        "w_in_lift",
        "w_x",
        "w_yz_think",
        "w_yz_commit",
        "layers.0.w_gate_up",
        "layers.0.w_down",
        "layers.1.w_gate_up",
        "layers.1.w_down",
        "head_opcode",
        "head_arg_src",
    ] {
        assert!(
            mmap.q8_matrix(q8_key).unwrap().is_64_byte_aligned(),
            "Python exporter must 64-byte align {q8_key}.q8"
        );
    }

    let cfg = StriatumConfig::from_weights_metadata(&mmap).unwrap();
    let trm = StriatumTrm::new(mmap, cfg).unwrap();

    // 1. Mode A: verify step-by-step `(y, z, glial_tension)` parity (`cos >= 0.9999`) AND
    //    exact 3-step `$STEP_OUT_0` / `$STEP_OUT_1` DAG compound plan (`remember -> remember -> associate`)!
    let canvas_a: Vec<f32> = parity["mode_a"]["raw_canvas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let py_y12_a: Vec<f32> = parity["mode_a"]["y_settled_slot12"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let py_glial_a = parity["mode_a"]["glial_tension"].as_f64().unwrap() as f32;
    let py_q_a = parity["mode_a"]["q_halt_prob"].as_f64().unwrap() as f32;

    let mut x_s2 = vec![0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
    let mut x_proj = vec![0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
    trm.lift_and_project_x(StriatumMode::Plan, &canvas_a, &mut x_s2, &mut x_proj);

    let plan_out = trm.plan_mode_a(
        &canvas_a,
        BrocaVerbProfile::SaveReadWrite,
        ActiveRegisterMask::default(),
        &[
            Some("First causal premise alpha"),
            Some("Second causal consequence beta"),
            None,
            None,
        ],
        "remember alpha then remember beta and link them causally",
    );

    match plan_out {
        StriatumPlanOutcome::DirectPlan { ops, trace } => {
            assert!(
                (trace.glial_tension - py_glial_a).abs() < 1e-3,
                "Mode A Glial tension mismatch: rust={} vs py={py_glial_a}",
                trace.glial_tension
            );
            assert!(
                (trace.q_halt_prob - py_q_a).abs() < 1e-3,
                "Mode A q_halt_prob mismatch: rust={} vs py={py_q_a}",
                trace.q_halt_prob
            );
            let tools: Vec<&str> = ops.iter().map(|o| o.tool).collect();
            assert_eq!(tools, vec!["remember", "remember", "associate"]);
            assert_eq!(ops[0].args["content"], "First causal premise alpha");
            assert_eq!(ops[1].args["content"], "Second causal consequence beta");
            assert_eq!(ops[2].args["source_id"], "$STEP_OUT_0");
            assert_eq!(ops[2].args["target_id"], "$STEP_OUT_1");
            assert_eq!(ops[2].args["link_type"], "causal");
        }
        other => {
            panic!("expected DirectPlan 3-step DAG from Python-exported Q8 model, got {other:?}")
        }
    }

    // Verify direct `y_settled` cosine `>= 0.999` by opening weights again to inspect `y_init`/`z_init`
    let mmap_chk = MmapWeights::open(&q8_path).unwrap();
    let y_init_raw = mmap_chk
        .load_f32_tensor(&["y_init"], &[2, STRIATUM_SLOTS, STRIATUM_DIM])
        .unwrap();
    let z_init_raw = mmap_chk
        .load_f32_tensor(&["z_init"], &[2, STRIATUM_SLOTS, STRIATUM_DIM])
        .unwrap();
    let mut y_cur = y_init_raw[..STRIATUM_SLOTS * STRIATUM_DIM].to_vec();
    let mut z_cur = z_init_raw[..STRIATUM_SLOTS * STRIATUM_DIM].to_vec();
    cerebro_infer::normalize_s2_flat_in_place(&mut y_cur, 1e-8);
    cerebro_infer::normalize_s2_flat_in_place(&mut z_cur, 1e-8);
    let mut z_next = vec![0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
    for _ in 0..4 {
        trm.trm_net_think(&x_proj, &y_cur, &z_cur, &mut z_next);
        z_cur.copy_from_slice(&z_next);
    }
    let mut y_next = vec![0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
    trm.trm_net_commit(&y_cur, &z_cur, &mut y_next);
    let cos_y12 = cosine(&y_next[12 * STRIATUM_DIM..13 * STRIATUM_DIM], &py_y12_a);
    assert!(
        cos_y12 >= 0.9999,
        "expected Python <-> Rust Q8_0 Slot 12 cosine >= 0.9999, got {cos_y12}"
    );

    // 2. Mode B: verify hard-negative FiD `<ABSTAIN>` short-circuit parity!
    let canvas_b: Vec<f32> = parity["mode_b"]["raw_canvas"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    let fid_out = trm.fid_gate_mode_b(&canvas_b, 4);
    assert!(
        matches!(fid_out, StriatumFidOutcome::Abstain { .. }),
        "expected Mode B Abstain verdict, got {fid_out:?}"
    );

    let _ = std::fs::remove_dir_all(&out_dir);
}
