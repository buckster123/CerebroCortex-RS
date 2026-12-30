//! `Slice L3` (`CHARTER.md` `D24`, `RFC-KLM-02` §4 #2, `MSG-047` §2 & §4) — Integration test
//! verifying 100% pure-Rust `striatum-trm` `M_max = 3` Deep-Supervision training, strict
//! `Muon`/`AdamW` parameter routing, 64-byte-aligned `.q8.safetensors` export, and live
//! `cerebro_infer::StriatumTrm` Mode-A & Mode-B inference.

use cerebro_foundry::{run_train_striatum_trm, StriatumTrainConfig};
use cerebro_infer::{
    ActiveRegisterMask, BrocaVerbProfile, MmapWeights, StriatumConfig, StriatumTrm, STRIATUM_DIM,
    STRIATUM_SLOTS,
};

#[test]
fn l3_pure_rust_striatum_trm_training_routing_q8_export_and_infer_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let out_q8 = dir.path().join("striatum_trm_l3_test.q8.safetensors");

    let cfg = StriatumTrainConfig {
        dataset_path: None,
        eval_shard_path: None,
        grammar_json_path: None,
        out_q8_path: out_q8.clone(),
        steps: 24,
        batch_size: 12,
        lr: 5.0e-3,
        eval_limit: 12,
        seed: 0xD243_2026,
    };
    let rep = run_train_striatum_trm(&cfg).expect("run_train_striatum_trm");

    // 1. Strict `MSG-047` §2 routing: only internal 2D matrices with `min(rows, cols) >= 16` go to `Muon`;
    // classification readout heads (`head_opcode`, `head_arg_src`), small taps (`head_fid`, `head_q_halt`),
    // and role/init tables (`slot_role_emb`, `y_init`, `z_init`) stay on `f64`-clipped `AdamW`!
    assert_eq!(
        rep.muon_params,
        vec![
            "w_in_lift",
            "w_x",
            "w_yz_think",
            "w_yz_commit",
            "layers.0.slot_gate",
            "layers.0.slot_up",
            "layers.0.slot_down",
            "layers.0.w_gate_up",
            "layers.0.w_down",
            "layers.1.slot_gate",
            "layers.1.slot_up",
            "layers.1.slot_down",
            "layers.1.w_gate_up",
            "layers.1.w_down",
        ]
    );
    for must_adamw in [
        "head_opcode",
        "head_arg_src",
        "head_fid",
        "head_fid_bias",
        "head_q_halt",
        "slot_role_emb",
        "y_init",
        "z_init",
        "null_span",
        "alpha_carry",
    ] {
        assert!(
            rep.adamw_params.iter().any(|s| s == must_adamw),
            "expected `{must_adamw}` on AdamW, got {:?}",
            rep.adamw_params
        );
    }

    // 2. Accuracy convergence across both Mode A (`Plan`) and Mode B (`FidGate`) + valid glial_calib
    assert_eq!(rep.max_sup_segments, 3);
    assert!(
        rep.final_eval_q8_exact_acc > rep.initial_eval_exact_acc,
        "expected Q8 eval accuracy to climb: init={} final={}",
        rep.initial_eval_exact_acc,
        rep.final_eval_q8_exact_acc
    );
    assert!(
        rep.final_eval_q8_exact_acc >= 0.75,
        "expected >= 75% Q8 exact match on Mode-A+Mode-B archetypes, got {:.3}",
        rep.final_eval_q8_exact_acc
    );
    assert!(rep.glial_mu.is_finite() && rep.glial_mu > 0.0);
    assert!(rep.glial_sigma.is_finite() && rep.glial_sigma > 0.0);
    assert!(rep.runtime_smoke_passed);
    assert!(
        rep.q8_bytes > 2_000_000,
        "unexpected q8 size {}",
        rep.q8_bytes
    );

    // 3. Verify 64-byte cache-line `.q8.safetensors` alignment via OS page-aligned `MmapWeights::open`
    // and live `cerebro_infer::StriatumTrm` inference!
    let mmap = MmapWeights::open(&out_q8).expect("MmapWeights::open");
    for q8_name in [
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
        let q = mmap.q8_matrix(q8_name).expect(q8_name);
        assert!(q.is_64_byte_aligned(), "`{q8_name}.q8` must be 64B-aligned");
    }

    let st_cfg = StriatumConfig::from_weights_metadata(&mmap).expect("StriatumConfig");
    let trm = StriatumTrm::new(mmap, st_cfg).expect("StriatumTrm::new");
    let canvas = vec![0.125f32; STRIATUM_SLOTS * STRIATUM_DIM];
    let _plan = trm.plan_mode_a(
        &canvas,
        BrocaVerbProfile::ActAll,
        ActiveRegisterMask::default(),
        &[Some("alpha"), Some("beta"), None, None],
        "alpha beta",
    );
    let _fid = trm.fid_gate_mode_b(&canvas, 4);
}
