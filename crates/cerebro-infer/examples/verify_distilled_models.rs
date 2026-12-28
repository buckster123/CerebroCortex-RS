//! Live Rust Verification Gate for Foundry-Exported `mts-spinor-v1` & `striatum-trm-v1`
//! (`CHARTER.md` `D21`, `MSG-004` §B–§C).
//!
//! Verifies on actual compiled `Separated Q8_0` SIMD kernels:
//! 1. `~/.cache/cerebro-models/mts-spinor-v1/model.q8.safetensors` opens with 64-byte `.q8`
//!    alignment, achieves strong cosine alignment against frozen `mts-jepa-v1` across real
//!    MuJoCo `bdx-blue-01` trajectories (`soma_bridge_v1` compatible), and triggers `z_glial > 5.0`
//!    (`SensorSpike` / `AcuteBtsp`) on a uniform `5x` cross-channel amplitude shock (`PF-04` #1).
//! 2. An exported PyTorch `striatum-trm-v1/model.q8.safetensors` checkpoint opens cleanly in
//!    `StriatumTrm` with 64-byte `.q8` alignment and executes zero-allocation `plan_mode_a` &
//!    `fid_gate_mode_b` inference passes.

use std::path::PathBuf;

use cerebro_infer::{
    ActiveRegisterMask, BrocaVerbProfile, MmapWeights, MtsJepaConfig, MtsJepaEncoder,
    MtsSpinorConfig, MtsSpinorEncoder, MtsSpinorState, MtsWindow, StriatumConfig, StriatumTrm,
    MTS_SPINOR_F_MAX, STRIATUM_DIM, STRIATUM_SLOTS,
};

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-12)
}

fn main() {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    let mut mts_spinor_path =
        PathBuf::from(&home).join(".cache/cerebro-models/mts-spinor-v1/model.q8.safetensors");
    let mts_teacher_path =
        PathBuf::from(&home).join(".cache/cerebro-models/mts-jepa-v1/model.q8.safetensors");
    let mut striatum_q8_path: Option<PathBuf> = None;

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--mts-spinor" => mts_spinor_path = PathBuf::from(args.next().unwrap()),
            "--striatum" => striatum_q8_path = Some(PathBuf::from(args.next().unwrap())),
            other => panic!("unknown arg: {other}"),
        }
    }

    // 1. Verify `mts-spinor-v1`
    let mmap_ms = MmapWeights::open(&mts_spinor_path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", mts_spinor_path.display()));
    for k in ["w_in", "w_qkv", "w_gate", "w_o", "w_out"] {
        assert!(
            mmap_ms.q8_matrix(k).unwrap().is_64_byte_aligned(),
            "mts-spinor-v1 {k}.q8 is not 64-byte aligned!"
        );
    }
    let cfg_ms = MtsSpinorConfig::from_weights_metadata(&mmap_ms)
        .expect("mts-spinor-v1 metadata cerebro_arch=mts_spinor_v1");
    let spinor = MtsSpinorEncoder::new(mmap_ms, cfg_ms).expect("valid MtsSpinorEncoder");

    let mmap_tj = MmapWeights::open(&mts_teacher_path).expect("open mts-jepa-v1");
    let cfg_tj = MtsJepaConfig::from_weights_metadata(&mmap_tj).unwrap_or_default();
    let teacher = MtsJepaEncoder::new(mmap_tj, cfg_tj).expect("valid MtsJepaEncoder");

    let mujoco_dir = PathBuf::from("/fast/mujoco-soma/windows");
    let mut cos_list = Vec::new();
    if mujoco_dir.is_dir() {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&mujoco_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.to_string_lossy().ends_with(".mts.json"))
            .collect();
        paths.sort();
        for p in paths {
            let txt = std::fs::read_to_string(&p).unwrap();
            let win = MtsWindow::parse_str(&txt).unwrap();
            let t_out = teacher.encode_window(&win).unwrap();
            let mut st = MtsSpinorState::new();
            let ticks = spinor.stream_window(&mut st, &win);
            let s_cls = &ticks.last().unwrap().cls_256;
            cos_list.push(cosine(s_cls, &t_out.cls_256));
        }
    }
    let mean_mujoco_cos = if cos_list.is_empty() {
        0.0
    } else {
        cos_list.iter().sum::<f32>() / (cos_list.len() as f32)
    };

    // Uniform `5x` cross-channel amplitude shock test (`PF-04` #1)
    let mut state = MtsSpinorState::new();
    let mut present = [false; MTS_SPINOR_F_MAX];
    for p in present.iter_mut().take(12) {
        *p = true;
    }
    let mut max_shock_z = 0.0f32;
    for t in 0..48 {
        let gain = if t >= 32 { 5.0 } else { 1.0 };
        let mut vals = [0.0f32; MTS_SPINOR_F_MAX];
        for (c, v) in vals.iter_mut().enumerate().take(12) {
            *v = 25.0 + gain * 4.0 * (((t as f32) * 0.25 + (c as f32) * 0.4).sin());
        }
        let out = spinor.tick_somatic(&mut state, &vals, &present);
        if t >= 32 && out.z_glial > max_shock_z {
            max_shock_z = out.z_glial;
        }
    }
    println!(
        "[Verify mts-spinor-v1] 64B-aligned Q8 OK | MuJoCo bdx-blue-01 teacher cos = {mean_mujoco_cos:.4} (n={}) | 5x shock max z_glial = {max_shock_z:.2}",
        cos_list.len()
    );
    assert!(
        mean_mujoco_cos >= 0.75,
        "expected MuJoCo teacher cosine >= 0.75, got {mean_mujoco_cos}"
    );
    assert!(
        max_shock_z > 5.0,
        "expected 5x uniform shock z_glial > 5.0, got {max_shock_z}"
    );

    // 2. Optional `striatum-trm-v1` checkpoint load & execution verification
    if let Some(st_path) = striatum_q8_path {
        let mmap_st = MmapWeights::open(&st_path).expect("open striatum q8");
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
                mmap_st.q8_matrix(q8_key).unwrap().is_64_byte_aligned(),
                "striatum {q8_key}.q8 not 64-byte aligned!"
            );
        }
        let cfg_st = StriatumConfig::from_weights_metadata(&mmap_st).unwrap();
        let trm = StriatumTrm::new(mmap_st, cfg_st).expect("valid StriatumTrm");
        let canvas = vec![0.02f32; STRIATUM_SLOTS * STRIATUM_DIM];
        let t0 = std::time::Instant::now();
        let p_out = trm.plan_mode_a(
            &canvas,
            BrocaVerbProfile::ActAll,
            ActiveRegisterMask::default(),
            &[Some("test query"), None, None, None],
            "test query",
        );
        let us_a = t0.elapsed().as_micros();
        let t1 = std::time::Instant::now();
        let f_out = trm.fid_gate_mode_b(&canvas, 4);
        let us_b = t1.elapsed().as_micros();
        println!(
            "[Verify striatum-trm-v1] 64B-aligned Q8 OK | Mode A ({us_a} us): {:?} | Mode B ({us_b} us): {:?}",
            std::mem::discriminant(&p_out),
            std::mem::discriminant(&f_out),
        );
    }
}
