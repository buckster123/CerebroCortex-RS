//! `Slice L2` (`CHARTER.md` `D24`, `RFC-KLM-02` §4 #1, `MSG-047` §2 & §4) — Pure-Rust
//! `train-mts-spinor` End-to-End Training, `MSG-047` §2 Routing, & `MtsSpinorEncoder` Load Test.

use cerebro_foundry::{run_train_mts_spinor, MtsSpinorTrainConfig};
use cerebro_infer::{
    MmapWeights, MtsSpinorConfig, MtsSpinorEncoder, MtsSpinorState, MTS_SPINOR_F_MAX,
};

#[test]
fn pure_rust_train_mts_spinor_enforces_muon_routing_converges_and_loads_in_cerebro_infer() {
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let out_q8 = tmp.path().join("mts-spinor-v1.2.q8.safetensors");

    let cfg = MtsSpinorTrainConfig {
        dataset_dir: None,
        shard_path: None,
        teacher_model_path: None,
        soma_bridge_path: None,
        out_q8_path: out_q8.clone(),
        epochs: 6,
        batch_size: 8,
        lr: 4.0e-3,
        seed: 20261230,
    };
    let rep = run_train_mts_spinor(&cfg).expect("synthetic pure-Rust train-mts-spinor");

    // 1. Verify strict `MSG-047` §2 parameter partition (`w_gate`, `dmi_*`, `w_out` stay on `AdamW`!)
    assert_eq!(
        rep.muon_params,
        vec!["w_in", "w_qkv", "w_o", "jepa_pred_w"],
        "unexpected Muon parameter list"
    );
    assert!(rep.adamw_params.contains(&"w_gate".to_string()));
    assert!(rep.adamw_params.contains(&"dmi_ex".to_string()));
    assert!(rep.adamw_params.contains(&"dmi_chiral".to_string()));
    assert!(rep.adamw_params.contains(&"w_out".to_string()));
    assert!(
        rep.best_val_teacher_cosine > 0.25,
        "expected positive teacher cosine alignment on synthetic validation set, got {}",
        rep.best_val_teacher_cosine
    );
    assert!(
        rep.q8_bytes > 400_000,
        "unexpected q8_bytes={}",
        rep.q8_bytes
    );

    // 2. Verify zero-copy `MmapWeights` + `MtsSpinorEncoder` streaming inference on the exported artifact
    let mmap = MmapWeights::open(&out_q8).expect("mmap open");
    assert!(mmap.q8_matrix("w_in").unwrap().is_64_byte_aligned());
    assert!(mmap.q8_matrix("w_qkv").unwrap().is_64_byte_aligned());
    let spinor_cfg = MtsSpinorConfig::from_weights_metadata(&mmap).expect("mts_spinor_v1 metadata");
    let enc = MtsSpinorEncoder::new(mmap, spinor_cfg).expect("MtsSpinorEncoder::new");

    let mut st = MtsSpinorState::new();
    let mut vals = [0.0f32; MTS_SPINOR_F_MAX];
    let mut pres = [false; MTS_SPINOR_F_MAX];
    for ch in 0..8 {
        pres[ch] = true;
        vals[ch] = 0.5 * ((ch + 1) as f32);
    }
    let tick = enc.tick_somatic(&mut st, &vals, &pres);
    assert_eq!(tick.cls_256.len(), 256);
    assert!(tick.glial_tension.is_finite() && tick.glial_tension > 0.0);
}
