//! `Slice L2` (`CHARTER.md` `D24`, `RFC-KLM-02` §4 #1, `MSG-047` §2 & §4) — 100% Pure-Rust
//! `mts-spinor` Trainer & Live MuJoCo `Exp E` (`96/24` Holdout `AUROC` & `Q_soma` `R@1`) Verifier.
//!
//! Zero Python lines. Composes `LinearBlock` (`round_ties_even` `Block32Q8` & `S2Fixed127Q8` STE QAT),
//! `S2TripletNormBlock`, `HouseholderEwaldDeltaBlock`, `GlialBallSquashBlock`, `CayleyBaoabBlock`,
//! and `HybridOptimizer` (`Muon` strictly on `min(rows, cols) >= 16` internal 2D matrices `w_in`,
//! `w_qkv`, `w_o`, `jepa_pred_w`; `f64`-clipped `AdamW` on `w_out`, `w_gate`, `dmi_*`, and 1D params).

use std::{
    collections::{BTreeMap, HashSet},
    path::{Path, PathBuf},
    time::Instant,
};

use cerebro_infer::{
    baoab_step_s2_slice, cross3, dot3, glial_ball_squash_slice, map_somatic_channel_slots,
    norm3_sq, normalize_s2_triplet, MmapWeights, MtsJepaConfig, MtsJepaEncoder, MtsSpinorConfig,
    MtsSpinorEncoder, MtsSpinorState, MtsWindow, TwoKeyBtspVerdict, MTS_SPINOR_DIM,
    MTS_SPINOR_DMI_TAPS, MTS_SPINOR_F_MAX, MTS_SPINOR_HEADS, MTS_SPINOR_HEAD_DIM,
    MTS_SPINOR_LIFT_DIM, MTS_SPINOR_OUT_DIM, MTS_SPINOR_SPINS, MTS_WINDOW_LEN,
};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

use crate::{
    backend::FoundryBackend,
    block::TrainableBlock,
    export::{export_q8_safetensors_file, ExportTensor, StiefelCjepV4},
    ops::{
        cosine_distance_loss_and_grad, CayleyBaoabBlock, CayleyBaoabCache, GlialBallSquashBlock,
        GlialBallSquashCache, HouseholderEwaldDeltaBlock, HouseholderEwaldDeltaCache, LinearBlock,
        LinearCache, LinearQatMode, S2TripletNormBlock,
    },
    optim::{
        AdamWConfig, CosineLrSchedule, HybridOptimizer, HybridParamSpec, MuonConfig, MuonScaleMode,
    },
    tensor::{FoundryRng, ParamGradSlice, TensorMut, TensorView},
};

/// Strict 24-episode unseen holdout (`6` per regime out of `120`, zero training overlap in `E4` & `L2`).
pub const EXP_E_HOLDOUT_24: [usize; 24] = [
    0, 7, 12, 15, 22, 27, // 6 nominal
    30, 38, 42, 45, 52, 57, // 6 asymmetric_shove
    60, 68, 72, 75, 82, 87, // 6 knee_stall
    90, 98, 102, 105, 112, 117, // 6 sustained_overload
];

const JEPA_SRC_TICKS: [usize; 6] = [15, 23, 31, 39, 47, 55];
const MID_CLS_TICKS: [usize; 2] = [47, 55];

#[derive(Debug, Clone)]
pub struct MtsSpinorTrainConfig {
    /// Directory containing `.mts.json` episodes + `manifest.json` (e.g. `/fast/study-datasets/mujoco_exp_e_120`).
    pub dataset_dir: Option<PathBuf>,
    /// Optional pre-baked `.safetensors` teacher shard (e.g. `/fast/striatum-foundry/mts_teacher_windows_v1_1.safetensors`).
    pub shard_path: Option<PathBuf>,
    /// Optional frozen `mts-jepa-v1/model.q8.safetensors` path (used when building windows directly from `dataset_dir`).
    pub teacher_model_path: Option<PathBuf>,
    /// Optional frozen `Q_soma_jepa_256_to_bge_small_384.cjep` Stiefel bridge path for 384d Hub `R@1` evaluation.
    pub soma_bridge_path: Option<PathBuf>,
    /// Output `.q8.safetensors` file path.
    pub out_q8_path: PathBuf,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct MtsSpinorTrainReport {
    pub out_q8_path: String,
    pub q8_bytes: usize,
    pub train_windows: usize,
    pub val_windows: usize,
    pub nominal_calib_windows: usize,
    pub best_val_teacher_cosine: f32,
    pub glial_mu: f32,
    pub glial_sigma: f32,
    pub muon_params: Vec<String>,
    pub adamw_params: Vec<String>,
    pub exp_e_eval: Option<MtsSpinorExpEReport>,
    pub elapsed_sec: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct MtsSpinorExpEReport {
    pub episodes_total: usize,
    pub galilean_z_glial_overall_auroc: f64,
    pub galilean_z_glial_overload_auroc: f64,
    pub two_key_overall_auroc: f64,
    pub holdout_24_teacher_cosine: f32,
    pub holdout_24_hub_cosine: f32,
    pub zero_reembed_hub_regime_r1: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct MujocoManifestRow {
    file: String,
    regime: String,
    is_anomaly: bool,
}

struct LoadedMtsDataset {
    n_windows: usize,
    /// `[N * 64 * 64]`
    frames: Vec<f32>,
    /// `[N * 64]` (`0.0` or `1.0`)
    present_mask: Vec<f32>,
    /// `[N * 256]` unit-normalized teacher embeddings
    teacher_256: Vec<f32>,
    train_idx: Vec<usize>,
    val_idx: Vec<usize>,
    calib_idx: Vec<usize>,
}

/// Synthetic dataset generator for fast offline `$0` unit/CI tests without `/fast/` files.
pub fn build_synthetic_mts_dataset(n_windows: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut rng = FoundryRng::new(seed);
    let mut frames = vec![0.0f32; n_windows * MTS_WINDOW_LEN * MTS_SPINOR_F_MAX];
    let mut mask = vec![0.0f32; n_windows * MTS_SPINOR_F_MAX];
    let mut teacher = vec![0.0f32; n_windows * MTS_SPINOR_OUT_DIM];

    for w in 0..n_windows {
        let freq = 0.12 + 0.08 * ((w % 4) as f32);
        for ch in 0..12 {
            mask[w * MTS_SPINOR_F_MAX + ch] = 1.0;
            let amp = 1.0 + 0.5 * ((w % 3) as f32);
            for t in 0..MTS_WINDOW_LEN {
                frames[(w * MTS_WINDOW_LEN + t) * MTS_SPINOR_F_MAX + ch] =
                    amp * ((t as f32) * freq + (ch as f32) * 0.3).sin();
            }
        }
        let t_sl = &mut teacher[w * MTS_SPINOR_OUT_DIM..(w + 1) * MTS_SPINOR_OUT_DIM];
        for (d, slot) in t_sl.iter_mut().enumerate() {
            *slot = (((w % 4 + 1) * (d + 3)) as f32 * 0.17).cos() + rng.uniform_f32(-0.05, 0.05);
        }
        l2_norm_slice_in_place(t_sl, 1e-12);
    }
    (frames, mask, teacher)
}

fn load_dataset(cfg: &MtsSpinorTrainConfig) -> Result<LoadedMtsDataset, String> {
    if let Some(ref shard) = cfg.shard_path {
        if shard.is_file() {
            return load_from_safetensors_shard(shard, cfg.seed);
        }
    }
    if let Some(ref dir) = cfg.dataset_dir {
        if dir.join("manifest.json").is_file() {
            return build_from_raw_mujoco_dir(dir, cfg.teacher_model_path.as_deref(), cfg.seed);
        }
    }
    // Fallback synthetic dataset for offline unit tests
    let n = 32usize;
    let (frames, present_mask, teacher_256) = build_synthetic_mts_dataset(n, cfg.seed);
    let train_idx: Vec<usize> = (0..24).collect();
    let val_idx: Vec<usize> = (24..32).collect();
    let calib_idx: Vec<usize> = (0..12).collect();
    Ok(LoadedMtsDataset {
        n_windows: n,
        frames,
        present_mask,
        teacher_256,
        train_idx,
        val_idx,
        calib_idx,
    })
}

fn load_from_safetensors_shard(path: &Path, seed: u64) -> Result<LoadedMtsDataset, String> {
    let raw = std::fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let st = SafeTensors::deserialize(&raw)
        .map_err(|e| format!("failed to parse safetensors {}: {e}", path.display()))?;

    let frames_v = st.tensor("frames").map_err(|e| e.to_string())?;
    if frames_v.dtype() != Dtype::F32 || frames_v.shape().len() != 3 {
        return Err(format!("unexpected frames shape {:?}", frames_v.shape()));
    }
    let n = frames_v.shape()[0];
    assert_eq!(frames_v.shape()[1], MTS_WINDOW_LEN);
    assert_eq!(frames_v.shape()[2], MTS_SPINOR_F_MAX);

    let frames: Vec<f32> = frames_v
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| {
            let v = f32::from_le_bytes(*c);
            if v.is_finite() {
                v
            } else {
                0.0
            }
        })
        .collect();

    let mask_v = st.tensor("present_mask").map_err(|e| e.to_string())?;
    let present_mask: Vec<f32> = mask_v
        .data()
        .iter()
        .map(|&b| if b > 0 { 1.0 } else { 0.0 })
        .collect();
    assert_eq!(present_mask.len(), n * MTS_SPINOR_F_MAX);

    let teacher_v = st.tensor("teacher_cls_256").map_err(|e| e.to_string())?;
    let mut teacher_256: Vec<f32> = teacher_v
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    assert_eq!(teacher_256.len(), n * MTS_SPINOR_OUT_DIM);
    for w in 0..n {
        l2_norm_slice_in_place(
            &mut teacher_256[w * MTS_SPINOR_OUT_DIM..(w + 1) * MTS_SPINOR_OUT_DIM],
            1e-12,
        );
    }

    let is_holdout: Option<Vec<bool>> = st
        .tensor("is_holdout")
        .ok()
        .map(|v| v.data().iter().map(|&b| b > 0).collect());
    let is_nominal: Option<Vec<bool>> = st
        .tensor("is_nominal")
        .ok()
        .map(|v| v.data().iter().map(|&b| b > 0).collect());

    let (train_idx, val_idx) = match is_holdout {
        Some(ref h) if h.iter().any(|&x| x) => {
            let mut tr = Vec::new();
            let mut va = Vec::new();
            for (i, &hold) in h.iter().enumerate() {
                if hold {
                    va.push(i);
                } else {
                    tr.push(i);
                }
            }
            (tr, va)
        }
        _ => {
            let mut perm: Vec<usize> = (0..n).collect();
            shuffle_indices(&mut perm, &mut FoundryRng::new(seed));
            let n_val = (n / 10).max(1);
            (perm[n_val..].to_vec(), perm[..n_val].to_vec())
        }
    };

    let calib_idx: Vec<usize> = match is_nominal {
        Some(ref nom) => {
            let c: Vec<usize> = train_idx.iter().copied().filter(|&i| nom[i]).collect();
            if c.len() >= 16 {
                c
            } else {
                train_idx.clone()
            }
        }
        None => train_idx.clone(),
    };

    Ok(LoadedMtsDataset {
        n_windows: n,
        frames,
        present_mask,
        teacher_256,
        train_idx,
        val_idx,
        calib_idx,
    })
}

fn build_from_raw_mujoco_dir(
    suite_dir: &Path,
    teacher_model_override: Option<&Path>,
    seed: u64,
) -> Result<LoadedMtsDataset, String> {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/andre".into());
    let default_teacher =
        PathBuf::from(&home).join(".cache/cerebro-models/mts-jepa-v1/model.q8.safetensors");
    let teacher_path = teacher_model_override.unwrap_or(&default_teacher);
    let mmap = MmapWeights::open(teacher_path)
        .map_err(|e| format!("failed to open teacher {}: {e}", teacher_path.display()))?;
    let cfg = MtsJepaConfig::from_weights_metadata(&mmap).unwrap_or_default();
    let teacher = MtsJepaEncoder::new(mmap, cfg).map_err(|e| e.to_string())?;

    let manifest_txt = std::fs::read_to_string(suite_dir.join("manifest.json"))
        .map_err(|e| format!("failed to read manifest.json: {e}"))?;
    let manifest: Vec<MujocoManifestRow> =
        serde_json::from_str(&manifest_txt).map_err(|e| e.to_string())?;
    let holdout_set: HashSet<usize> = EXP_E_HOLDOUT_24.into_iter().collect();

    let mut rng = FoundryRng::new(seed);
    let mut windows: Vec<(MtsWindow, bool, bool)> = Vec::new();

    // Also include interactive MuJoCo patrol windows if present on `/fast/mujoco-soma/windows`
    let interactive_dir = PathBuf::from("/fast/mujoco-soma/windows");
    if interactive_dir.is_dir() {
        if let Ok(rd) = std::fs::read_dir(&interactive_dir) {
            let mut paths: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.to_string_lossy().ends_with(".mts.json"))
                .collect();
            paths.sort();
            for p in paths {
                if let Ok(txt) = std::fs::read_to_string(&p) {
                    if let Ok(w) = MtsWindow::parse_str(&txt) {
                        for _ in 0..6 {
                            windows.push((w.clone(), true, false));
                        }
                    }
                }
            }
        }
    }

    for (ep_idx, row) in manifest.iter().enumerate() {
        let txt = std::fs::read_to_string(suite_dir.join(&row.file)).map_err(|e| e.to_string())?;
        let w = MtsWindow::parse_str(&txt).map_err(|e| e.to_string())?;
        let is_nom = !row.is_anomaly;
        if holdout_set.contains(&ep_idx) {
            windows.push((w, is_nom, true));
        } else {
            for rep in 0..18 {
                let aug = perturb_mts_window(&w, &mut rng, rep);
                windows.push((aug, is_nom, false));
            }
        }
    }

    let n = windows.len();
    let mut frames = vec![0.0f32; n * MTS_WINDOW_LEN * MTS_SPINOR_F_MAX];
    let mut present_mask = vec![0.0f32; n * MTS_SPINOR_F_MAX];
    let mut teacher_256 = vec![0.0f32; n * MTS_SPINOR_OUT_DIM];
    let mut train_idx = Vec::new();
    let mut val_idx = Vec::new();
    let mut calib_idx = Vec::new();

    for (i, (win, is_nom, is_hold)) in windows.iter().enumerate() {
        let names: Vec<&str> = win.channels.iter().map(|(nm, _)| nm.as_str()).collect();
        let slots = map_somatic_channel_slots(&names);
        for (ch_idx, (_, series)) in win.channels.iter().enumerate() {
            let slot = slots[ch_idx];
            present_mask[i * MTS_SPINOR_F_MAX + slot] = 1.0;
            for t in 0..MTS_WINDOW_LEN {
                let idx = if series.len() >= MTS_WINDOW_LEN {
                    series.len() - MTS_WINDOW_LEN + t
                } else {
                    t.min(series.len() - 1)
                };
                let v = series[idx];
                frames[(i * MTS_WINDOW_LEN + t) * MTS_SPINOR_F_MAX + slot] =
                    if v.is_finite() { v } else { 0.0 };
            }
        }
        let t_out = teacher.encode_window(win).map_err(|e| e.to_string())?;
        let dst = &mut teacher_256[i * MTS_SPINOR_OUT_DIM..(i + 1) * MTS_SPINOR_OUT_DIM];
        dst.copy_from_slice(&t_out.cls_256);
        l2_norm_slice_in_place(dst, 1e-12);

        if *is_hold {
            val_idx.push(i);
        } else {
            train_idx.push(i);
            if *is_nom {
                calib_idx.push(i);
            }
        }
    }
    if calib_idx.len() < 16 {
        calib_idx = train_idx.clone();
    }

    Ok(LoadedMtsDataset {
        n_windows: n,
        frames,
        present_mask,
        teacher_256,
        train_idx,
        val_idx,
        calib_idx,
    })
}

fn perturb_mts_window(win: &MtsWindow, rng: &mut FoundryRng, rep_idx: usize) -> MtsWindow {
    if rep_idx == 0 {
        return win.clone();
    }
    let shift = ((rep_idx * 3 + (rng.uniform_f32(0.0, 7.0) as usize)) % 9) as isize - 4;
    let global_gain = rng.uniform_f32(0.88, 1.12);
    let mut new_channels = Vec::with_capacity(win.channels.len());
    for (name, series) in &win.channels {
        let len = series.len().max(1);
        let mean = series.iter().sum::<f32>() / (len as f32);
        let var = series.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / (len as f32);
        let std = var.sqrt().max(1e-4);
        let ch_gain = global_gain * rng.uniform_f32(0.92, 1.08);
        let ch_off = rng.uniform_f32(-0.05, 0.05) * std;
        let mut out = Vec::with_capacity(len);
        for t in 0..len {
            let src_t = (t as isize + shift).clamp(0, (len - 1) as isize) as usize;
            let dither = rng.uniform_f32(-0.035, 0.035) * std;
            out.push(mean + (series[src_t] - mean) * ch_gain + ch_off + dither);
        }
        new_channels.push((name.clone(), out));
    }
    MtsWindow::from_channels(win.node_id.clone(), new_channels).unwrap()
}

/// Calibrate static Galilean `sigma_inv [64]` strictly over NOMINAL training windows (`Physics Guard #1`)
/// and precompute strictly-causal post-lift `u_lift [N, 64, 192]`.
fn calibrate_sigma_inv_and_precompute_u_lift(
    ds: &LoadedMtsDataset,
) -> ([f32; MTS_SPINOR_F_MAX], Vec<f32>) {
    let warmup_ticks = 4usize;
    let alpha_base = 0.01f32;

    let mut sq_sum = [0.0f64; MTS_SPINOR_F_MAX];
    let mut cnt_sum = [0.0f64; MTS_SPINOR_F_MAX];
    for &w in &ds.calib_idx {
        let m_row = &ds.present_mask[w * MTS_SPINOR_F_MAX..(w + 1) * MTS_SPINOR_F_MAX];
        let mut mu_b = [0.0f32; MTS_SPINOR_F_MAX];
        mu_b.copy_from_slice(
            &ds.frames[w * MTS_WINDOW_LEN * MTS_SPINOR_F_MAX
                ..(w * MTS_WINDOW_LEN + 1) * MTS_SPINOR_F_MAX],
        );
        for t in 1..MTS_WINDOW_LEN {
            let c_alpha = if t < warmup_ticks * 3 {
                1.0 / ((t + 1) as f32)
            } else {
                alpha_base
            };
            let fr = &ds.frames[(w * MTS_WINDOW_LEN + t) * MTS_SPINOR_F_MAX
                ..(w * MTS_WINDOW_LEN + t + 1) * MTS_SPINOR_F_MAX];
            for f in 0..MTS_SPINOR_F_MAX {
                if m_row[f] > 0.5 {
                    let diff = (fr[f] - mu_b[f]) as f64;
                    sq_sum[f] += diff * diff;
                    cnt_sum[f] += 1.0;
                    mu_b[f] = (1.0 - c_alpha) * mu_b[f] + c_alpha * fr[f];
                }
            }
        }
    }

    let mut sigma_inv = [1.0f32; MTS_SPINOR_F_MAX];
    for f in 0..MTS_SPINOR_F_MAX {
        if cnt_sum[f] > 10.0 {
            let rms = (sq_sum[f] / cnt_sum[f]).sqrt().max(0.05);
            sigma_inv[f] = ((1.0 / rms) as f32).clamp(0.01, 4.0);
        }
    }

    let mut u_lift_all = vec![0.0f32; ds.n_windows * MTS_WINDOW_LEN * MTS_SPINOR_LIFT_DIM];
    for w in 0..ds.n_windows {
        let m_row = &ds.present_mask[w * MTS_SPINOR_F_MAX..(w + 1) * MTS_SPINOR_F_MAX];
        let mut mu_b = [0.0f32; MTS_SPINOR_F_MAX];
        mu_b.copy_from_slice(
            &ds.frames[w * MTS_WINDOW_LEN * MTS_SPINOR_F_MAX
                ..(w * MTS_WINDOW_LEN + 1) * MTS_SPINOR_F_MAX],
        );

        // Tick 0: `!seen_channel` -> `x_tilde = 0`, `(sin(0), cos(0)) = (0, 1)` masked AFTER lift!
        let u0 = &mut u_lift_all[w * MTS_WINDOW_LEN * MTS_SPINOR_LIFT_DIM
            ..(w * MTS_WINDOW_LEN + 1) * MTS_SPINOR_LIFT_DIM];
        for f in 0..MTS_SPINOR_F_MAX {
            u0[2 * MTS_SPINOR_F_MAX + f] = m_row[f];
        }

        for t in 1..MTS_WINDOW_LEN {
            let c_alpha = if t < warmup_ticks * 3 {
                1.0 / ((t + 1) as f32)
            } else {
                alpha_base
            };
            let fr = &ds.frames[(w * MTS_WINDOW_LEN + t) * MTS_SPINOR_F_MAX
                ..(w * MTS_WINDOW_LEN + t + 1) * MTS_SPINOR_F_MAX];
            let ut = &mut u_lift_all[(w * MTS_WINDOW_LEN + t) * MTS_SPINOR_LIFT_DIM
                ..(w * MTS_WINDOW_LEN + t + 1) * MTS_SPINOR_LIFT_DIM];
            for f in 0..MTS_SPINOR_F_MAX {
                if m_row[f] > 0.5 {
                    let x_tilde = (fr[f] - mu_b[f]) * sigma_inv[f];
                    mu_b[f] = (1.0 - c_alpha) * mu_b[f] + c_alpha * fr[f];
                    let (sx, cx) = x_tilde.sin_cos();
                    ut[f] = x_tilde;
                    ut[MTS_SPINOR_F_MAX + f] = sx;
                    ut[2 * MTS_SPINOR_F_MAX + f] = cx;
                }
            }
        }
    }

    (sigma_inv, u_lift_all)
}

#[derive(Clone)]
struct TrainableMtsSpinor {
    w_in: LinearBlock,                       // [288, 192] + b_in [288] -> Muon + AdamW
    raw_eta_ext: Vec<f32>,                   // [96] -> AdamW
    w_qkv: LinearBlock,                      // [864, 288] -> Muon
    w_gate: LinearBlock,                     // [6, 288] + b_gate [6] -> AdamW (`min = 6 < 16`!)
    raw_head_decay: [f32; MTS_SPINOR_HEADS], // [6] -> AdamW
    w_o: LinearBlock,                        // [288, 288] -> Muon
    dmi_ex: Vec<f32>,                        // [5 * 96] -> AdamW (`min = 5 < 16`!)
    dmi_chiral: Vec<f32>,                    // [5 * 96] -> AdamW (`min = 5 < 16`!)
    field_bias: Vec<f32>,                    // [288] -> AdamW
    field_anis: Vec<f32>,                    // [288] -> AdamW
    w_out: LinearBlock,                      // [256, 288] + b_out [256] -> AdamW (readout head!)
    jepa_pred: LinearBlock,                  // [288, 288] + b [288] -> Muon + AdamW
    sigma_inv: [f32; MTS_SPINOR_F_MAX],
}

impl TrainableMtsSpinor {
    fn new(sigma_inv: [f32; MTS_SPINOR_F_MAX], rng: &mut FoundryRng) -> Self {
        let mut w_in = LinearBlock::new_kaiming(MTS_SPINOR_LIFT_DIM, MTS_SPINOR_DIM, true, rng);
        for v in &mut w_in.weight {
            *v *= 1.2;
        }
        let w_qkv = LinearBlock::new_kaiming(MTS_SPINOR_DIM, 3 * MTS_SPINOR_DIM, false, rng);
        let mut w_gate = LinearBlock::new_kaiming(MTS_SPINOR_DIM, MTS_SPINOR_HEADS, true, rng);
        rng.fill_normal(&mut w_gate.weight, 0.12);
        w_gate.bias.as_mut().unwrap().fill(-0.4);

        let mut w_o = LinearBlock::new_kaiming(MTS_SPINOR_DIM, MTS_SPINOR_DIM, false, rng);
        for v in &mut w_o.weight {
            *v *= 0.5;
        }

        let mut dmi_ex = vec![0.0f32; MTS_SPINOR_DMI_TAPS * MTS_SPINOR_SPINS];
        let mut dmi_chiral = vec![0.0f32; MTS_SPINOR_DMI_TAPS * MTS_SPINOR_SPINS];
        for tap in 0..MTS_SPINOR_DMI_TAPS {
            let ex_val = 0.20 / ((tap + 1) as f32);
            let ch_std = 0.06 / ((tap + 1) as f32);
            let base = tap * MTS_SPINOR_SPINS;
            dmi_ex[base..base + MTS_SPINOR_SPINS].fill(ex_val);
            rng.fill_normal(&mut dmi_chiral[base..base + MTS_SPINOR_SPINS], ch_std);
        }

        let w_out = LinearBlock::new_kaiming(MTS_SPINOR_DIM, MTS_SPINOR_OUT_DIM, true, rng);
        let jepa_pred = LinearBlock::new_kaiming(MTS_SPINOR_DIM, MTS_SPINOR_DIM, true, rng);

        Self {
            w_in,
            raw_eta_ext: vec![0.35f32; MTS_SPINOR_SPINS],
            w_qkv,
            w_gate,
            raw_head_decay: [1.8, 2.2, 2.5, 2.9, 3.3, 3.7],
            w_o,
            dmi_ex,
            dmi_chiral,
            field_bias: vec![0.0f32; MTS_SPINOR_DIM],
            field_anis: vec![0.08f32; MTS_SPINOR_DIM],
            w_out,
            jepa_pred,
            sigma_inv,
        }
    }

    fn set_qat(&mut self, qat: bool) {
        self.w_in.qat_mode = if qat {
            LinearQatMode::Block32Q8
        } else {
            LinearQatMode::None
        };
        self.w_qkv.qat_mode = if qat {
            LinearQatMode::S2Fixed127Q8
        } else {
            LinearQatMode::None
        };
        self.w_gate.qat_mode = if qat {
            LinearQatMode::S2Fixed127Q8
        } else {
            LinearQatMode::None
        };
        self.w_o.qat_mode = if qat {
            LinearQatMode::Block32Q8
        } else {
            LinearQatMode::None
        };
        self.w_out.qat_mode = if qat {
            LinearQatMode::S2Fixed127Q8
        } else {
            LinearQatMode::None
        };
    }

    fn effective_eta_ext(&self) -> [f32; MTS_SPINOR_SPINS] {
        let mut out = [0.0f32; MTS_SPINOR_SPINS];
        for (o, &r) in out.iter_mut().zip(self.raw_eta_ext.iter()) {
            let rf = r as f64;
            let sp = rf.max(0.0) + (1.0 + (-rf.abs()).exp()).ln();
            *o = (0.35 + sp) as f32;
        }
        out
    }

    fn effective_head_decay(&self) -> [f32; MTS_SPINOR_HEADS] {
        let mut out = [0.0f32; MTS_SPINOR_HEADS];
        for (o, &r) in out.iter_mut().zip(self.raw_head_decay.iter()) {
            let sig = 1.0 / (1.0 + (-(r as f64)).exp());
            *o = ((0.50 + 0.495 * sig) as f32).clamp(0.01, 1.0);
        }
        out
    }

    fn ema_update_from(&mut self, src: &Self, decay: f32) {
        let blend = |dst: &mut [f32], s: &[f32]| {
            let one_m = 1.0 - decay;
            for (d, &sv) in dst.iter_mut().zip(s.iter()) {
                *d = decay * (*d) + one_m * sv;
            }
        };
        blend(&mut self.w_in.weight, &src.w_in.weight);
        blend(
            self.w_in.bias.as_mut().unwrap(),
            src.w_in.bias.as_ref().unwrap(),
        );
        blend(&mut self.raw_eta_ext, &src.raw_eta_ext);
        blend(&mut self.w_qkv.weight, &src.w_qkv.weight);
        blend(&mut self.w_gate.weight, &src.w_gate.weight);
        blend(
            self.w_gate.bias.as_mut().unwrap(),
            src.w_gate.bias.as_ref().unwrap(),
        );
        blend(&mut self.raw_head_decay, &src.raw_head_decay);
        blend(&mut self.w_o.weight, &src.w_o.weight);
        blend(&mut self.dmi_ex, &src.dmi_ex);
        blend(&mut self.dmi_chiral, &src.dmi_chiral);
        blend(&mut self.field_bias, &src.field_bias);
        blend(&mut self.field_anis, &src.field_anis);
        blend(&mut self.w_out.weight, &src.w_out.weight);
        blend(
            self.w_out.bias.as_mut().unwrap(),
            src.w_out.bias.as_ref().unwrap(),
        );
        blend(&mut self.jepa_pred.weight, &src.jepa_pred.weight);
        blend(
            self.jepa_pred.bias.as_mut().unwrap(),
            src.jepa_pred.bias.as_ref().unwrap(),
        );
    }

    fn export_tensors(&self) -> Vec<ExportTensor> {
        vec![
            ExportTensor::new(
                "w_in",
                vec![MTS_SPINOR_DIM, MTS_SPINOR_LIFT_DIM],
                self.w_in.weight.clone(),
            ),
            ExportTensor::new(
                "b_in",
                vec![MTS_SPINOR_DIM],
                self.w_in.bias.clone().unwrap(),
            ),
            ExportTensor::new(
                "eta_ext",
                vec![MTS_SPINOR_SPINS],
                self.effective_eta_ext().to_vec(),
            ),
            ExportTensor::new(
                "w_qkv",
                vec![3 * MTS_SPINOR_DIM, MTS_SPINOR_DIM],
                self.w_qkv.weight.clone(),
            ),
            ExportTensor::new(
                "w_gate",
                vec![MTS_SPINOR_HEADS, MTS_SPINOR_DIM],
                self.w_gate.weight.clone(),
            ),
            ExportTensor::new(
                "b_gate",
                vec![MTS_SPINOR_HEADS],
                self.w_gate.bias.clone().unwrap(),
            ),
            ExportTensor::new(
                "head_decay",
                vec![MTS_SPINOR_HEADS],
                self.effective_head_decay().to_vec(),
            ),
            ExportTensor::new(
                "w_o",
                vec![MTS_SPINOR_DIM, MTS_SPINOR_DIM],
                self.w_o.weight.clone(),
            ),
            ExportTensor::new(
                "dmi_ex",
                vec![MTS_SPINOR_DMI_TAPS, MTS_SPINOR_SPINS],
                self.dmi_ex.clone(),
            ),
            ExportTensor::new(
                "dmi_chiral",
                vec![MTS_SPINOR_DMI_TAPS, MTS_SPINOR_SPINS],
                self.dmi_chiral.clone(),
            ),
            ExportTensor::new("field_bias", vec![MTS_SPINOR_DIM], self.field_bias.clone()),
            ExportTensor::new("field_anis", vec![MTS_SPINOR_DIM], self.field_anis.clone()),
            ExportTensor::new(
                "w_out",
                vec![MTS_SPINOR_OUT_DIM, MTS_SPINOR_DIM],
                self.w_out.weight.clone(),
            ),
            ExportTensor::new(
                "b_out",
                vec![MTS_SPINOR_OUT_DIM],
                self.w_out.bias.clone().unwrap(),
            ),
            ExportTensor::new("sigma_inv", vec![MTS_SPINOR_F_MAX], self.sigma_inv.to_vec()),
        ]
    }
}

fn build_mts_hybrid_optimizer() -> HybridOptimizer {
    // Strict `MSG-047` §2 routing: ONLY dense internal 2D matrices with `min(rows, cols) >= 16` use `Muon`!
    let specs = vec![
        HybridParamSpec::internal_2d("w_in", MTS_SPINOR_DIM, MTS_SPINOR_LIFT_DIM),
        HybridParamSpec::vector_or_tap("b_in", MTS_SPINOR_DIM, false),
        HybridParamSpec::vector_or_tap("raw_eta_ext", MTS_SPINOR_SPINS, false),
        HybridParamSpec::internal_2d("w_qkv", 3 * MTS_SPINOR_DIM, MTS_SPINOR_DIM),
        HybridParamSpec::vector_or_tap("w_gate", MTS_SPINOR_HEADS * MTS_SPINOR_DIM, true), // [6, 288] -> AdamW!
        HybridParamSpec::vector_or_tap("b_gate", MTS_SPINOR_HEADS, false),
        HybridParamSpec::vector_or_tap("raw_head_decay", MTS_SPINOR_HEADS, false),
        HybridParamSpec::internal_2d("w_o", MTS_SPINOR_DIM, MTS_SPINOR_DIM),
        HybridParamSpec::vector_or_tap("dmi_ex", MTS_SPINOR_DMI_TAPS * MTS_SPINOR_SPINS, false),
        HybridParamSpec::vector_or_tap("dmi_chiral", MTS_SPINOR_DMI_TAPS * MTS_SPINOR_SPINS, false),
        HybridParamSpec::vector_or_tap("field_bias", MTS_SPINOR_DIM, false),
        HybridParamSpec::vector_or_tap("field_anis", MTS_SPINOR_DIM, false),
        HybridParamSpec::readout_or_embed("w_out", MTS_SPINOR_OUT_DIM * MTS_SPINOR_DIM, true), // readout -> AdamW!
        HybridParamSpec::vector_or_tap("b_out", MTS_SPINOR_OUT_DIM, false),
        HybridParamSpec::internal_2d("jepa_pred_w", MTS_SPINOR_DIM, MTS_SPINOR_DIM),
        HybridParamSpec::vector_or_tap("jepa_pred_b", MTS_SPINOR_DIM, false),
    ];
    let muon_cfg = MuonConfig {
        momentum: 0.95,
        weight_decay: 2.5e-2,
        ns_steps: 5,
        scale_mode: MuonScaleMode::RmsMatched,
    };
    let adamw_cfg = AdamWConfig {
        beta1: 0.9,
        beta2: 0.98,
        eps: 1e-8,
        weight_decay: 2.5e-2,
    };
    HybridOptimizer::new(specs, muon_cfg, adamw_cfg, 1.0)
}

#[derive(Default)]
struct MtsGrads {
    w_in: Vec<f32>, // weight + bias
    raw_eta_ext: Vec<f32>,
    w_qkv: Vec<f32>,
    w_gate: Vec<f32>, // weight + bias
    raw_head_decay: [f32; MTS_SPINOR_HEADS],
    w_o: Vec<f32>,
    dmi_ex: Vec<f32>,
    dmi_chiral: Vec<f32>,
    field_bias: Vec<f32>,
    field_anis: Vec<f32>,
    w_out: Vec<f32>,     // weight + bias
    jepa_pred: Vec<f32>, // weight + bias
}

impl MtsGrads {
    fn new(m: &TrainableMtsSpinor) -> Self {
        Self {
            w_in: vec![0.0; m.w_in.param_count()],
            raw_eta_ext: vec![0.0; MTS_SPINOR_SPINS],
            w_qkv: vec![0.0; m.w_qkv.param_count()],
            w_gate: vec![0.0; m.w_gate.param_count()],
            raw_head_decay: [0.0; MTS_SPINOR_HEADS],
            w_o: vec![0.0; m.w_o.param_count()],
            dmi_ex: vec![0.0; MTS_SPINOR_DMI_TAPS * MTS_SPINOR_SPINS],
            dmi_chiral: vec![0.0; MTS_SPINOR_DMI_TAPS * MTS_SPINOR_SPINS],
            field_bias: vec![0.0; MTS_SPINOR_DIM],
            field_anis: vec![0.0; MTS_SPINOR_DIM],
            w_out: vec![0.0; m.w_out.param_count()],
            jepa_pred: vec![0.0; m.jepa_pred.param_count()],
        }
    }

    fn zero(&mut self) {
        self.w_in.fill(0.0);
        self.raw_eta_ext.fill(0.0);
        self.w_qkv.fill(0.0);
        self.w_gate.fill(0.0);
        self.raw_head_decay.fill(0.0);
        self.w_o.fill(0.0);
        self.dmi_ex.fill(0.0);
        self.dmi_chiral.fill(0.0);
        self.field_bias.fill(0.0);
        self.field_anis.fill(0.0);
        self.w_out.fill(0.0);
        self.jepa_pred.fill(0.0);
    }
}

struct OuterStepTape {
    s_pre3: Vec<f32>,
    qkv_cache: LinearCache,
    gate_cache: LinearCache,
    ewald_cache: HouseholderEwaldDeltaCache,
    wo_cache: LinearCache,
    g_wk: Vec<f32>,
    dmi_vec: Vec<f32>,
    glial_cache: GlialBallSquashCache,
    baoab_cache: CayleyBaoabCache,
    s_settled: Vec<f32>,
    v_settled: Vec<f32>,
    max_spin_idx: Vec<usize>,
    w_eq: Vec<f32>,
}

impl OuterStepTape {
    fn new(
        max_b: usize,
        m: &TrainableMtsSpinor,
        ewald: &HouseholderEwaldDeltaBlock,
        glial: &GlialBallSquashBlock,
        baoab: &CayleyBaoabBlock,
    ) -> Self {
        Self {
            s_pre3: Vec::with_capacity(max_b * MTS_SPINOR_DIM),
            qkv_cache: m.w_qkv.new_cache(max_b),
            gate_cache: m.w_gate.new_cache(max_b),
            ewald_cache: ewald.new_cache(max_b),
            wo_cache: m.w_o.new_cache(max_b),
            g_wk: Vec::with_capacity(max_b),
            dmi_vec: Vec::with_capacity(max_b * MTS_SPINOR_DIM),
            glial_cache: glial.new_cache(max_b),
            baoab_cache: baoab.new_cache(max_b),
            s_settled: Vec::with_capacity(max_b * MTS_SPINOR_DIM),
            v_settled: Vec::with_capacity(max_b * MTS_SPINOR_DIM),
            max_spin_idx: Vec::with_capacity(max_b),
            w_eq: Vec::with_capacity(max_b),
        }
    }
}

/// Forward-only evaluation pass returning `(mean_teacher_cosine, mean_fp_res, mean_cls_std, glial_samples)`.
fn eval_mts_batch(
    backend: &FoundryBackend,
    model: &mut TrainableMtsSpinor,
    u_lift_all: &[f32],
    present_mask: &[f32],
    teacher_all: &[f32],
    indices: &[usize],
    qat: bool,
) -> (f32, f32, f32, Vec<f32>) {
    if indices.is_empty() {
        return (0.0, 0.0, 0.0, Vec::new());
    }
    model.set_qat(qat);
    let b = indices.len();
    let eta = model.effective_eta_ext();
    let mut ewald = HouseholderEwaldDeltaBlock::new(MTS_SPINOR_HEADS, MTS_SPINOR_HEAD_DIM, 1e-12);
    ewald
        .head_decay
        .copy_from_slice(&model.effective_head_decay());

    let mut u_batch = vec![0.0f32; b * MTS_WINDOW_LEN * MTS_SPINOR_LIFT_DIM];
    let mut ch_counts = vec![1.0f32; b];
    for (bi, &idx) in indices.iter().enumerate() {
        u_batch[bi * MTS_WINDOW_LEN * MTS_SPINOR_LIFT_DIM
            ..(bi + 1) * MTS_WINDOW_LEN * MTS_SPINOR_LIFT_DIM]
            .copy_from_slice(
                &u_lift_all[idx * MTS_WINDOW_LEN * MTS_SPINOR_LIFT_DIM
                    ..(idx + 1) * MTS_WINDOW_LEN * MTS_SPINOR_LIFT_DIM],
            );
        let cnt: f32 = present_mask[idx * MTS_SPINOR_F_MAX..(idx + 1) * MTS_SPINOR_F_MAX]
            .iter()
            .sum();
        ch_counts[bi] = cnt.max(1.0);
    }

    let mut w_in_cache = model.w_in.new_cache(b * MTS_WINDOW_LEN);
    let mut z_all = vec![0.0f32; b * MTS_WINDOW_LEN * MTS_SPINOR_DIM];
    model.w_in.forward(
        backend,
        &TensorView::new(&u_batch, b * MTS_WINDOW_LEN, MTS_SPINOR_LIFT_DIM),
        &mut TensorMut::new(&mut z_all, b * MTS_WINDOW_LEN, MTS_SPINOR_DIM),
        &mut w_in_cache,
    );

    let mem_floats = ewald.mem_floats();
    let mut assoc_mem = vec![0.0f32; b * mem_floats];
    let mut s_ring: Vec<Vec<f32>> = Vec::with_capacity(MTS_SPINOR_DMI_TAPS);

    let mut qkv_cache = model.w_qkv.new_cache(b);
    let mut gate_cache = model.w_gate.new_cache(b);
    let mut ewald_cache = ewald.new_cache(b);
    let mut wo_cache = model.w_o.new_cache(b);

    let mut qkv = vec![0.0f32; b * 3 * MTS_SPINOR_DIM];
    let mut gate = vec![0.0f32; b * MTS_SPINOR_HEADS];
    let mut ew_in = vec![0.0f32; b * ewald.input_cols()];
    let mut ew_out = vec![0.0f32; b * ewald.output_cols()];
    let mut h_mem = vec![0.0f32; b * MTS_SPINOR_DIM];
    let mut h_mem_proj = vec![0.0f32; b * MTS_SPINOR_DIM];
    let mut spins = vec![0.0f32; b * MTS_SPINOR_DIM];
    let mut vels = vec![0.0f32; b * MTS_SPINOR_DIM];

    let mut fp_accum = 0.0f32;
    let mut glial_samples = Vec::new();

    for t in 0..MTS_WINDOW_LEN {
        for bi in 0..b {
            let zt = &z_all[(bi * MTS_WINDOW_LEN + t) * MTS_SPINOR_DIM
                ..(bi * MTS_WINDOW_LEN + t + 1) * MTS_SPINOR_DIM];
            let sp = &mut spins[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
            for c in 0..MTS_SPINOR_SPINS {
                let s3 = normalize_s2_triplet([zt[3 * c], zt[3 * c + 1], zt[3 * c + 2]], 1e-8);
                sp[3 * c..3 * c + 3].copy_from_slice(&s3);
            }
        }
        vels.fill(0.0);

        for k_tick in 0..4 {
            model.w_qkv.forward(
                backend,
                &TensorView::new(&spins, b, MTS_SPINOR_DIM),
                &mut TensorMut::new(&mut qkv, b, 3 * MTS_SPINOR_DIM),
                &mut qkv_cache,
            );
            model.w_gate.forward(
                backend,
                &TensorView::new(&spins, b, MTS_SPINOR_DIM),
                &mut TensorMut::new(&mut gate, b, MTS_SPINOR_HEADS),
                &mut gate_cache,
            );

            let ew_in_cols = ewald.input_cols();
            let ew_out_cols = ewald.output_cols();
            for bi in 0..b {
                let row = &mut ew_in[bi * ew_in_cols..(bi + 1) * ew_in_cols];
                row[..mem_floats]
                    .copy_from_slice(&assoc_mem[bi * mem_floats..(bi + 1) * mem_floats]);
                row[mem_floats..mem_floats + 3 * MTS_SPINOR_DIM]
                    .copy_from_slice(&qkv[bi * 3 * MTS_SPINOR_DIM..(bi + 1) * 3 * MTS_SPINOR_DIM]);
                row[mem_floats + 3 * MTS_SPINOR_DIM..]
                    .copy_from_slice(&gate[bi * MTS_SPINOR_HEADS..(bi + 1) * MTS_SPINOR_HEADS]);
            }
            ewald.forward(
                backend,
                &TensorView::new(&ew_in, b, ew_in_cols),
                &mut TensorMut::new(&mut ew_out, b, ew_out_cols),
                &mut ewald_cache,
            );
            for bi in 0..b {
                let row = &ew_out[bi * ew_out_cols..(bi + 1) * ew_out_cols];
                h_mem[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM]
                    .copy_from_slice(&row[..MTS_SPINOR_DIM]);
                if k_tick == 3 {
                    assoc_mem[bi * mem_floats..(bi + 1) * mem_floats]
                        .copy_from_slice(&row[MTS_SPINOR_DIM..]);
                }
            }

            model.w_o.forward(
                backend,
                &TensorView::new(&h_mem, b, MTS_SPINOR_DIM),
                &mut TensorMut::new(&mut h_mem_proj, b, MTS_SPINOR_DIM),
                &mut wo_cache,
            );

            let mut step_fp_sum = 0.0f32;
            for bi in 0..b {
                let zt = &z_all[(bi * MTS_WINDOW_LEN + t) * MTS_SPINOR_DIM
                    ..(bi * MTS_WINDOW_LEN + t + 1) * MTS_SPINOR_DIM];
                let sp = &mut spins[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                let vl = &mut vels[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                let hmp = &h_mem_proj[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];

                let g_wk = if let Some(prev0) = s_ring.first() {
                    let p_sl = &prev0[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                    let mut dsq = 0.0f32;
                    for c in 0..MTS_SPINOR_SPINS {
                        let d = [
                            sp[3 * c] - p_sl[3 * c],
                            sp[3 * c + 1] - p_sl[3 * c + 1],
                            sp[3 * c + 2] - p_sl[3 * c + 2],
                        ];
                        dsq += norm3_sq(d);
                    }
                    1.0 + 0.12 * (dsq / (MTS_SPINOR_SPINS as f32))
                } else {
                    1.0
                };

                let mut h_raw_3 = [[0.0f32; 3]; MTS_SPINOR_SPINS];
                let mut sp_3 = [[0.0f32; 3]; MTS_SPINOR_SPINS];
                let mut vl_3 = [[0.0f32; 3]; MTS_SPINOR_SPINS];
                for c in 0..MTS_SPINOR_SPINS {
                    let sc = [sp[3 * c], sp[3 * c + 1], sp[3 * c + 2]];
                    sp_3[c] = sc;
                    vl_3[c] = [vl[3 * c], vl[3 * c + 1], vl[3 * c + 2]];
                    let mut dmi = [0.0f32; 3];
                    for (tap_i, sr) in s_ring.iter().enumerate() {
                        let sp_prev = [
                            sr[bi * MTS_SPINOR_DIM + 3 * c],
                            sr[bi * MTS_SPINOR_DIM + 3 * c + 1],
                            sr[bi * MTS_SPINOR_DIM + 3 * c + 2],
                        ];
                        let w_ex = model.dmi_ex[tap_i * MTS_SPINOR_SPINS + c];
                        let w_ch = model.dmi_chiral[tap_i * MTS_SPINOR_SPINS + c];
                        let cr = cross3(sc, sp_prev);
                        dmi[0] += w_ex * sp_prev[0] + w_ch * cr[0];
                        dmi[1] += w_ex * sp_prev[1] + w_ch * cr[1];
                        dmi[2] += w_ex * sp_prev[2] + w_ch * cr[2];
                    }
                    h_raw_3[c] = [
                        eta[c] * zt[3 * c]
                            + model.field_bias[3 * c]
                            + model.field_anis[3 * c] * sc[0]
                            + hmp[3 * c]
                            + g_wk * dmi[0],
                        eta[c] * zt[3 * c + 1]
                            + model.field_bias[3 * c + 1]
                            + model.field_anis[3 * c + 1] * sc[1]
                            + hmp[3 * c + 1]
                            + g_wk * dmi[1],
                        eta[c] * zt[3 * c + 2]
                            + model.field_bias[3 * c + 2]
                            + model.field_anis[3 * c + 2] * sc[2]
                            + hmp[3 * c + 2]
                            + g_wk * dmi[2],
                    ];
                }
                let glial_mean = glial_ball_squash_slice(&mut h_raw_3);
                if k_tick == 3 && t >= 12 {
                    glial_samples.push(glial_mean);
                }
                let s_before = sp_3;
                let _ = baoab_step_s2_slice(&mut sp_3, &mut vl_3, &h_raw_3, 0.25, 6.0, 1.6, 0.12);
                if k_tick == 3 && t >= 48 {
                    let mut max_res = 0.0f32;
                    for c in 0..MTS_SPINOR_SPINS {
                        let ds = [
                            sp_3[c][0] - s_before[c][0],
                            sp_3[c][1] - s_before[c][1],
                            sp_3[c][2] - s_before[c][2],
                        ];
                        let res = norm3_sq(ds) + (1.0 / 6.0) * norm3_sq(vl_3[c]);
                        if res > max_res {
                            max_res = res;
                        }
                    }
                    let u_t = &u_batch[(bi * MTS_WINDOW_LEN + t) * MTS_SPINOR_LIFT_DIM
                        ..(bi * MTS_WINDOW_LEN + t) * MTS_SPINOR_LIFT_DIM + MTS_SPINOR_F_MAX];
                    let rms_t =
                        (u_t.iter().map(|x| x * x).sum::<f32>() / ch_counts[bi] + 1e-8).sqrt();
                    let w_eq = (-(rms_t - 2.0).max(0.0)).exp();
                    step_fp_sum += w_eq * max_res;
                }
                for c in 0..MTS_SPINOR_SPINS {
                    sp[3 * c..3 * c + 3].copy_from_slice(&sp_3[c]);
                    vl[3 * c..3 * c + 3].copy_from_slice(&vl_3[c]);
                }
            }
            if k_tick == 3 && t >= 48 {
                fp_accum += (step_fp_sum / (b as f32)) / 16.0;
            }
        }

        s_ring.insert(0, spins.clone());
        if s_ring.len() > MTS_SPINOR_DMI_TAPS {
            s_ring.pop();
        }
    }

    let mut w_out_cache = model.w_out.new_cache(b);
    let mut cls_raw = vec![0.0f32; b * MTS_SPINOR_OUT_DIM];
    model.w_out.forward(
        backend,
        &TensorView::new(&spins, b, MTS_SPINOR_DIM),
        &mut TensorMut::new(&mut cls_raw, b, MTS_SPINOR_OUT_DIM),
        &mut w_out_cache,
    );

    let mut cos_sum = 0.0f32;
    for (bi, &idx) in indices.iter().enumerate() {
        let row = &mut cls_raw[bi * MTS_SPINOR_OUT_DIM..(bi + 1) * MTS_SPINOR_OUT_DIM];
        l2_norm_slice_in_place(row, 1e-12);
        let tgt = &teacher_all[idx * MTS_SPINOR_OUT_DIM..(idx + 1) * MTS_SPINOR_OUT_DIM];
        let dot: f32 = row.iter().zip(tgt.iter()).map(|(a, b)| a * b).sum();
        cos_sum += dot;
    }

    let mut std_sum = 0.0f32;
    if b > 1 {
        for d in 0..MTS_SPINOR_OUT_DIM {
            let mean = (0..b)
                .map(|bi| cls_raw[bi * MTS_SPINOR_OUT_DIM + d])
                .sum::<f32>()
                / (b as f32);
            let var = (0..b)
                .map(|bi| (cls_raw[bi * MTS_SPINOR_OUT_DIM + d] - mean).powi(2))
                .sum::<f32>()
                / ((b - 1) as f32);
            std_sum += (var + 1e-6).sqrt();
        }
        std_sum /= MTS_SPINOR_OUT_DIM as f32;
    }

    (cos_sum / (b as f32), fp_accum, std_sum, glial_samples)
}

/// Execute one full pure-Rust training + backward + `HybridOptimizer` (`Muon` + `AdamW`) batch step.
#[allow(clippy::too_many_arguments)]
fn train_mts_batch_step(
    backend: &FoundryBackend,
    model: &mut TrainableMtsSpinor,
    grads: &mut MtsGrads,
    opt: &mut HybridOptimizer,
    tapes: &mut [OuterStepTape],
    u_lift_all: &[f32],
    present_mask: &[f32],
    teacher_all: &[f32],
    batch_ids: &[usize],
    qat: bool,
    lr: f32,
) -> f32 {
    let b = batch_ids.len();
    model.set_qat(qat);
    grads.zero();

    let eta = model.effective_eta_ext();
    let mut ewald = HouseholderEwaldDeltaBlock::new(MTS_SPINOR_HEADS, MTS_SPINOR_HEAD_DIM, 1e-12);
    ewald
        .head_decay
        .copy_from_slice(&model.effective_head_decay());
    let glial_blk = GlialBallSquashBlock::new(MTS_SPINOR_SPINS, 1e-12);
    let baoab_blk = CayleyBaoabBlock::new(MTS_SPINOR_SPINS, 0.25, 6.0, 1.6, 0.12);
    let s2_norm_blk = S2TripletNormBlock::new(MTS_SPINOR_SPINS, 1e-12);

    let mut u_batch = vec![0.0f32; b * MTS_WINDOW_LEN * MTS_SPINOR_LIFT_DIM];
    let mut y_teacher = vec![0.0f32; b * MTS_SPINOR_OUT_DIM];
    let mut ch_counts = vec![1.0f32; b];
    for (bi, &idx) in batch_ids.iter().enumerate() {
        u_batch[bi * MTS_WINDOW_LEN * MTS_SPINOR_LIFT_DIM
            ..(bi + 1) * MTS_WINDOW_LEN * MTS_SPINOR_LIFT_DIM]
            .copy_from_slice(
                &u_lift_all[idx * MTS_WINDOW_LEN * MTS_SPINOR_LIFT_DIM
                    ..(idx + 1) * MTS_WINDOW_LEN * MTS_SPINOR_LIFT_DIM],
            );
        y_teacher[bi * MTS_SPINOR_OUT_DIM..(bi + 1) * MTS_SPINOR_OUT_DIM].copy_from_slice(
            &teacher_all[idx * MTS_SPINOR_OUT_DIM..(idx + 1) * MTS_SPINOR_OUT_DIM],
        );
        let cnt: f32 = present_mask[idx * MTS_SPINOR_F_MAX..(idx + 1) * MTS_SPINOR_F_MAX]
            .iter()
            .sum();
        ch_counts[bi] = cnt.max(1.0);
    }

    // 1. Batched `w_in` projection `[B * 64, 192] -> [B * 64, 288]` + initial `S2` lift
    let mut w_in_cache = model.w_in.new_cache(b * MTS_WINDOW_LEN);
    let mut z_all = vec![0.0f32; b * MTS_WINDOW_LEN * MTS_SPINOR_DIM];
    model.w_in.forward(
        backend,
        &TensorView::new(&u_batch, b * MTS_WINDOW_LEN, MTS_SPINOR_LIFT_DIM),
        &mut TensorMut::new(&mut z_all, b * MTS_WINDOW_LEN, MTS_SPINOR_DIM),
        &mut w_in_cache,
    );
    let mut s_init_cache = s2_norm_blk.new_cache(b * MTS_WINDOW_LEN);
    let mut s_init_all = vec![0.0f32; b * MTS_WINDOW_LEN * MTS_SPINOR_DIM];
    s2_norm_blk.forward(
        backend,
        &TensorView::new(&z_all, b * MTS_WINDOW_LEN, MTS_SPINOR_DIM),
        &mut TensorMut::new(&mut s_init_all, b * MTS_WINDOW_LEN, MTS_SPINOR_DIM),
        &mut s_init_cache,
    );

    let mem_floats = ewald.mem_floats();
    let ew_in_cols = ewald.input_cols();
    let ew_out_cols = ewald.output_cols();
    let mut assoc_mem = vec![0.0f32; b * mem_floats];
    let mut s_ring: Vec<Vec<f32>> = Vec::with_capacity(MTS_SPINOR_DMI_TAPS);

    let mut ng_qkv_cache = model.w_qkv.new_cache(b);
    let mut ng_gate_cache = model.w_gate.new_cache(b);
    let mut ng_ew_cache = ewald.new_cache(b);
    let mut ng_wo_cache = model.w_o.new_cache(b);

    let mut spins = vec![0.0f32; b * MTS_SPINOR_DIM];
    let mut vels = vec![0.0f32; b * MTS_SPINOR_DIM];
    let mut qkv = vec![0.0f32; b * 3 * MTS_SPINOR_DIM];
    let mut gate = vec![0.0f32; b * MTS_SPINOR_HEADS];
    let mut ew_in = vec![0.0f32; b * ew_in_cols];
    let mut ew_out = vec![0.0f32; b * ew_out_cols];
    let mut h_mem = vec![0.0f32; b * MTS_SPINOR_DIM];
    let mut h_mem_proj = vec![0.0f32; b * MTS_SPINOR_DIM];
    let mut h_raw = vec![0.0f32; b * MTS_SPINOR_DIM];
    let mut glial_out = vec![0.0f32; b * 4 * MTS_SPINOR_SPINS];
    let mut baoab_in = vec![0.0f32; b * 3 * MTS_SPINOR_DIM];
    let mut baoab_out = vec![0.0f32; b * 2 * MTS_SPINOR_DIM];

    // 2. Outer 64-step recurrence: `k_tick = 0..3` no-grad settling, `k_tick == 3` taped autograd!
    for (t, tape) in tapes.iter_mut().enumerate().take(MTS_WINDOW_LEN) {
        for bi in 0..b {
            spins[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM].copy_from_slice(
                &s_init_all[(bi * MTS_WINDOW_LEN + t) * MTS_SPINOR_DIM
                    ..(bi * MTS_WINDOW_LEN + t + 1) * MTS_SPINOR_DIM],
            );
        }
        vels.fill(0.0);

        // No-grad settling ticks `0..3`
        for _k in 0..3 {
            model.w_qkv.forward(
                backend,
                &TensorView::new(&spins, b, MTS_SPINOR_DIM),
                &mut TensorMut::new(&mut qkv, b, 3 * MTS_SPINOR_DIM),
                &mut ng_qkv_cache,
            );
            model.w_gate.forward(
                backend,
                &TensorView::new(&spins, b, MTS_SPINOR_DIM),
                &mut TensorMut::new(&mut gate, b, MTS_SPINOR_HEADS),
                &mut ng_gate_cache,
            );
            for bi in 0..b {
                let row = &mut ew_in[bi * ew_in_cols..(bi + 1) * ew_in_cols];
                row[..mem_floats]
                    .copy_from_slice(&assoc_mem[bi * mem_floats..(bi + 1) * mem_floats]);
                row[mem_floats..mem_floats + 3 * MTS_SPINOR_DIM]
                    .copy_from_slice(&qkv[bi * 3 * MTS_SPINOR_DIM..(bi + 1) * 3 * MTS_SPINOR_DIM]);
                row[mem_floats + 3 * MTS_SPINOR_DIM..]
                    .copy_from_slice(&gate[bi * MTS_SPINOR_HEADS..(bi + 1) * MTS_SPINOR_HEADS]);
            }
            ewald.forward(
                backend,
                &TensorView::new(&ew_in, b, ew_in_cols),
                &mut TensorMut::new(&mut ew_out, b, ew_out_cols),
                &mut ng_ew_cache,
            );
            for bi in 0..b {
                h_mem[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM]
                    .copy_from_slice(&ew_out[bi * ew_out_cols..bi * ew_out_cols + MTS_SPINOR_DIM]);
            }
            model.w_o.forward(
                backend,
                &TensorView::new(&h_mem, b, MTS_SPINOR_DIM),
                &mut TensorMut::new(&mut h_mem_proj, b, MTS_SPINOR_DIM),
                &mut ng_wo_cache,
            );
            for bi in 0..b {
                let zt = &z_all[(bi * MTS_WINDOW_LEN + t) * MTS_SPINOR_DIM
                    ..(bi * MTS_WINDOW_LEN + t + 1) * MTS_SPINOR_DIM];
                let sp = &mut spins[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                let vl = &mut vels[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                let hmp = &h_mem_proj[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];

                let g_wk = if let Some(prev0) = s_ring.first() {
                    let p_sl = &prev0[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                    let mut dsq = 0.0f32;
                    for c in 0..MTS_SPINOR_SPINS {
                        dsq += norm3_sq([
                            sp[3 * c] - p_sl[3 * c],
                            sp[3 * c + 1] - p_sl[3 * c + 1],
                            sp[3 * c + 2] - p_sl[3 * c + 2],
                        ]);
                    }
                    1.0 + 0.12 * (dsq / (MTS_SPINOR_SPINS as f32))
                } else {
                    1.0
                };

                let mut hr3 = [[0.0f32; 3]; MTS_SPINOR_SPINS];
                let mut sp3 = [[0.0f32; 3]; MTS_SPINOR_SPINS];
                let mut vl3 = [[0.0f32; 3]; MTS_SPINOR_SPINS];
                for c in 0..MTS_SPINOR_SPINS {
                    let sc = [sp[3 * c], sp[3 * c + 1], sp[3 * c + 2]];
                    sp3[c] = sc;
                    vl3[c] = [vl[3 * c], vl[3 * c + 1], vl[3 * c + 2]];
                    let mut dmi = [0.0f32; 3];
                    for (tap_i, sr) in s_ring.iter().enumerate() {
                        let sp_prev = [
                            sr[bi * MTS_SPINOR_DIM + 3 * c],
                            sr[bi * MTS_SPINOR_DIM + 3 * c + 1],
                            sr[bi * MTS_SPINOR_DIM + 3 * c + 2],
                        ];
                        let w_ex = model.dmi_ex[tap_i * MTS_SPINOR_SPINS + c];
                        let w_ch = model.dmi_chiral[tap_i * MTS_SPINOR_SPINS + c];
                        let cr = cross3(sc, sp_prev);
                        dmi[0] += w_ex * sp_prev[0] + w_ch * cr[0];
                        dmi[1] += w_ex * sp_prev[1] + w_ch * cr[1];
                        dmi[2] += w_ex * sp_prev[2] + w_ch * cr[2];
                    }
                    hr3[c] = [
                        eta[c] * zt[3 * c]
                            + model.field_bias[3 * c]
                            + model.field_anis[3 * c] * sc[0]
                            + hmp[3 * c]
                            + g_wk * dmi[0],
                        eta[c] * zt[3 * c + 1]
                            + model.field_bias[3 * c + 1]
                            + model.field_anis[3 * c + 1] * sc[1]
                            + hmp[3 * c + 1]
                            + g_wk * dmi[1],
                        eta[c] * zt[3 * c + 2]
                            + model.field_bias[3 * c + 2]
                            + model.field_anis[3 * c + 2] * sc[2]
                            + hmp[3 * c + 2]
                            + g_wk * dmi[2],
                    ];
                }
                let _ = glial_ball_squash_slice(&mut hr3);
                let _ = baoab_step_s2_slice(&mut sp3, &mut vl3, &hr3, 0.25, 6.0, 1.6, 0.12);
                for c in 0..MTS_SPINOR_SPINS {
                    sp[3 * c..3 * c + 3].copy_from_slice(&sp3[c]);
                    vl[3 * c..3 * c + 3].copy_from_slice(&vl3[c]);
                }
            }
        }

        // Taped autograd `k_tick == 3` (`spins`, `vels` detached!)
        tape.s_pre3.resize(b * MTS_SPINOR_DIM, 0.0);
        tape.s_pre3.copy_from_slice(&spins);

        model.w_qkv.forward(
            backend,
            &TensorView::new(&tape.s_pre3, b, MTS_SPINOR_DIM),
            &mut TensorMut::new(&mut qkv, b, 3 * MTS_SPINOR_DIM),
            &mut tape.qkv_cache,
        );
        model.w_gate.forward(
            backend,
            &TensorView::new(&tape.s_pre3, b, MTS_SPINOR_DIM),
            &mut TensorMut::new(&mut gate, b, MTS_SPINOR_HEADS),
            &mut tape.gate_cache,
        );
        for bi in 0..b {
            let row = &mut ew_in[bi * ew_in_cols..(bi + 1) * ew_in_cols];
            row[..mem_floats].copy_from_slice(&assoc_mem[bi * mem_floats..(bi + 1) * mem_floats]);
            row[mem_floats..mem_floats + 3 * MTS_SPINOR_DIM]
                .copy_from_slice(&qkv[bi * 3 * MTS_SPINOR_DIM..(bi + 1) * 3 * MTS_SPINOR_DIM]);
            row[mem_floats + 3 * MTS_SPINOR_DIM..]
                .copy_from_slice(&gate[bi * MTS_SPINOR_HEADS..(bi + 1) * MTS_SPINOR_HEADS]);
        }
        ewald.forward(
            backend,
            &TensorView::new(&ew_in, b, ew_in_cols),
            &mut TensorMut::new(&mut ew_out, b, ew_out_cols),
            &mut tape.ewald_cache,
        );
        for bi in 0..b {
            let row = &ew_out[bi * ew_out_cols..(bi + 1) * ew_out_cols];
            h_mem[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM]
                .copy_from_slice(&row[..MTS_SPINOR_DIM]);
            assoc_mem[bi * mem_floats..(bi + 1) * mem_floats]
                .copy_from_slice(&row[MTS_SPINOR_DIM..]);
        }

        model.w_o.forward(
            backend,
            &TensorView::new(&h_mem, b, MTS_SPINOR_DIM),
            &mut TensorMut::new(&mut h_mem_proj, b, MTS_SPINOR_DIM),
            &mut tape.wo_cache,
        );

        tape.g_wk.resize(b, 1.0);
        tape.dmi_vec.resize(b * MTS_SPINOR_DIM, 0.0);
        for bi in 0..b {
            let zt = &z_all[(bi * MTS_WINDOW_LEN + t) * MTS_SPINOR_DIM
                ..(bi * MTS_WINDOW_LEN + t + 1) * MTS_SPINOR_DIM];
            let sp = &tape.s_pre3[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
            let hmp = &h_mem_proj[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];

            let g_wk = if let Some(prev0) = s_ring.first() {
                let p_sl = &prev0[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                let mut dsq = 0.0f32;
                for c in 0..MTS_SPINOR_SPINS {
                    dsq += norm3_sq([
                        sp[3 * c] - p_sl[3 * c],
                        sp[3 * c + 1] - p_sl[3 * c + 1],
                        sp[3 * c + 2] - p_sl[3 * c + 2],
                    ]);
                }
                1.0 + 0.12 * (dsq / (MTS_SPINOR_SPINS as f32))
            } else {
                1.0
            };
            tape.g_wk[bi] = g_wk;

            let dmi_dst = &mut tape.dmi_vec[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
            let hr_dst = &mut h_raw[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
            for c in 0..MTS_SPINOR_SPINS {
                let sc = [sp[3 * c], sp[3 * c + 1], sp[3 * c + 2]];
                let mut dmi = [0.0f32; 3];
                for (tap_i, sr) in s_ring.iter().enumerate() {
                    let sp_prev = [
                        sr[bi * MTS_SPINOR_DIM + 3 * c],
                        sr[bi * MTS_SPINOR_DIM + 3 * c + 1],
                        sr[bi * MTS_SPINOR_DIM + 3 * c + 2],
                    ];
                    let w_ex = model.dmi_ex[tap_i * MTS_SPINOR_SPINS + c];
                    let w_ch = model.dmi_chiral[tap_i * MTS_SPINOR_SPINS + c];
                    let cr = cross3(sc, sp_prev);
                    dmi[0] += w_ex * sp_prev[0] + w_ch * cr[0];
                    dmi[1] += w_ex * sp_prev[1] + w_ch * cr[1];
                    dmi[2] += w_ex * sp_prev[2] + w_ch * cr[2];
                }
                dmi_dst[3 * c..3 * c + 3].copy_from_slice(&dmi);
                hr_dst[3 * c] = eta[c] * zt[3 * c]
                    + model.field_bias[3 * c]
                    + model.field_anis[3 * c] * sc[0]
                    + hmp[3 * c]
                    + g_wk * dmi[0];
                hr_dst[3 * c + 1] = eta[c] * zt[3 * c + 1]
                    + model.field_bias[3 * c + 1]
                    + model.field_anis[3 * c + 1] * sc[1]
                    + hmp[3 * c + 1]
                    + g_wk * dmi[1];
                hr_dst[3 * c + 2] = eta[c] * zt[3 * c + 2]
                    + model.field_bias[3 * c + 2]
                    + model.field_anis[3 * c + 2] * sc[2]
                    + hmp[3 * c + 2]
                    + g_wk * dmi[2];
            }
        }

        glial_blk.forward(
            backend,
            &TensorView::new(&h_raw, b, MTS_SPINOR_DIM),
            &mut TensorMut::new(&mut glial_out, b, 4 * MTS_SPINOR_SPINS),
            &mut tape.glial_cache,
        );
        for bi in 0..b {
            let bin_row = &mut baoab_in[bi * 3 * MTS_SPINOR_DIM..(bi + 1) * 3 * MTS_SPINOR_DIM];
            bin_row[..MTS_SPINOR_DIM]
                .copy_from_slice(&tape.s_pre3[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM]);
            bin_row[MTS_SPINOR_DIM..2 * MTS_SPINOR_DIM]
                .copy_from_slice(&vels[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM]);
            bin_row[2 * MTS_SPINOR_DIM..].copy_from_slice(
                &glial_out[bi * 4 * MTS_SPINOR_SPINS..bi * 4 * MTS_SPINOR_SPINS + MTS_SPINOR_DIM],
            );
        }
        baoab_blk.forward(
            backend,
            &TensorView::new(&baoab_in, b, 3 * MTS_SPINOR_DIM),
            &mut TensorMut::new(&mut baoab_out, b, 2 * MTS_SPINOR_DIM),
            &mut tape.baoab_cache,
        );

        tape.s_settled.resize(b * MTS_SPINOR_DIM, 0.0);
        tape.v_settled.resize(b * MTS_SPINOR_DIM, 0.0);
        tape.max_spin_idx.resize(b, 0);
        tape.w_eq.resize(b, 0.0);
        for bi in 0..b {
            let bout = &baoab_out[bi * 2 * MTS_SPINOR_DIM..(bi + 1) * 2 * MTS_SPINOR_DIM];
            tape.s_settled[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM]
                .copy_from_slice(&bout[..MTS_SPINOR_DIM]);
            tape.v_settled[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM]
                .copy_from_slice(&bout[MTS_SPINOR_DIM..]);

            if t >= 48 {
                let mut best_c = 0usize;
                let mut best_res = -1.0f32;
                let sp_pre = &tape.s_pre3[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                let sp_set = &tape.s_settled[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                let vl_set = &tape.v_settled[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                for c in 0..MTS_SPINOR_SPINS {
                    let ds = [
                        sp_set[3 * c] - sp_pre[3 * c],
                        sp_set[3 * c + 1] - sp_pre[3 * c + 1],
                        sp_set[3 * c + 2] - sp_pre[3 * c + 2],
                    ];
                    let vc = [vl_set[3 * c], vl_set[3 * c + 1], vl_set[3 * c + 2]];
                    let res = norm3_sq(ds) + (1.0 / 6.0) * norm3_sq(vc);
                    if res > best_res {
                        best_res = res;
                        best_c = c;
                    }
                }
                tape.max_spin_idx[bi] = best_c;
                let u_t = &u_batch[(bi * MTS_WINDOW_LEN + t) * MTS_SPINOR_LIFT_DIM
                    ..(bi * MTS_WINDOW_LEN + t) * MTS_SPINOR_LIFT_DIM + MTS_SPINOR_F_MAX];
                let rms_t = (u_t.iter().map(|x| x * x).sum::<f32>() / ch_counts[bi] + 1e-8).sqrt();
                tape.w_eq[bi] = (-(rms_t - 2.0).max(0.0)).exp();
            }
        }

        s_ring.insert(0, tape.s_settled.clone());
        if s_ring.len() > MTS_SPINOR_DMI_TAPS {
            s_ring.pop();
        }
    }

    // 3. Head losses & output gradients at `t = 63`, `t in [47, 55]`, and `t in [15,23,31,39,47,55]`
    let mut ds_external = vec![vec![0.0f32; b * MTS_SPINOR_DIM]; MTS_WINDOW_LEN];

    // (a) `t = 63` teacher cosine loss + `0.5 * l_eq` anti-collapse variance floor
    let mut w_out_cache_63 = model.w_out.new_cache(b);
    let mut cls_raw_63 = vec![0.0f32; b * MTS_SPINOR_OUT_DIM];
    model.w_out.forward(
        backend,
        &TensorView::new(&tapes[63].s_settled, b, MTS_SPINOR_DIM),
        &mut TensorMut::new(&mut cls_raw_63, b, MTS_SPINOR_OUT_DIM),
        &mut w_out_cache_63,
    );

    // Smooth L2 normalize `cls_raw_63` -> `cls_63` so both `l_eq` and `l_teacher` backprop cleanly
    let mut cls_63 = vec![0.0f32; b * MTS_SPINOR_OUT_DIM];
    let mut cls_63_inv_r = vec![1.0f32; b];
    for bi in 0..b {
        let src = &cls_raw_63[bi * MTS_SPINOR_OUT_DIM..(bi + 1) * MTS_SPINOR_OUT_DIM];
        let dst = &mut cls_63[bi * MTS_SPINOR_OUT_DIM..(bi + 1) * MTS_SPINOR_OUT_DIM];
        let sq: f64 = src.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() + 1e-12;
        let inv = (1.0 / sq.sqrt()) as f32;
        cls_63_inv_r[bi] = inv;
        for d in 0..MTS_SPINOR_OUT_DIM {
            dst[d] = src[d] * inv;
        }
    }

    let mut d_cls_raw_63 = vec![0.0f32; b * MTS_SPINOR_OUT_DIM];
    let l_teacher = cosine_distance_loss_and_grad(
        &TensorView::new(&cls_raw_63, b, MTS_SPINOR_OUT_DIM),
        &TensorView::new(&y_teacher, b, MTS_SPINOR_OUT_DIM),
        1e-12,
        &mut TensorMut::new(&mut d_cls_raw_63, b, MTS_SPINOR_OUT_DIM),
    );
    let batch_train_cos = 1.0 - l_teacher;

    // `0.5 * l_eq`: `relu(0.15 - std_batch(cls_63)).mean()`
    if b > 1 {
        let mut d_cls_63 = vec![0.0f32; b * MTS_SPINOR_OUT_DIM];
        let scale_eq = 0.5 / (MTS_SPINOR_OUT_DIM as f32);
        for d in 0..MTS_SPINOR_OUT_DIM {
            let mean = (0..b)
                .map(|bi| cls_63[bi * MTS_SPINOR_OUT_DIM + d])
                .sum::<f32>()
                / (b as f32);
            let var = (0..b)
                .map(|bi| (cls_63[bi * MTS_SPINOR_OUT_DIM + d] - mean).powi(2))
                .sum::<f32>()
                / ((b - 1) as f32);
            let std = (var + 1e-6).sqrt();
            if std < 0.15 {
                let coeff = -scale_eq / (std * ((b - 1) as f32));
                for bi in 0..b {
                    d_cls_63[bi * MTS_SPINOR_OUT_DIM + d] +=
                        coeff * (cls_63[bi * MTS_SPINOR_OUT_DIM + d] - mean);
                }
            }
        }
        for bi in 0..b {
            let c_hat = &cls_63[bi * MTS_SPINOR_OUT_DIM..(bi + 1) * MTS_SPINOR_OUT_DIM];
            let dc = &d_cls_63[bi * MTS_SPINOR_OUT_DIM..(bi + 1) * MTS_SPINOR_OUT_DIM];
            let dot: f32 = c_hat.iter().zip(dc.iter()).map(|(a, b)| a * b).sum();
            let inv = cls_63_inv_r[bi];
            for d in 0..MTS_SPINOR_OUT_DIM {
                d_cls_raw_63[bi * MTS_SPINOR_OUT_DIM + d] += inv * (dc[d] - dot * c_hat[d]);
            }
        }
    }

    model.w_out.backward(
        backend,
        &TensorView::new(&d_cls_raw_63, b, MTS_SPINOR_OUT_DIM),
        &w_out_cache_63,
        &mut ParamGradSlice::new(&mut grads.w_out),
        &mut TensorMut::new(&mut ds_external[63], b, MTS_SPINOR_DIM),
    );

    // (b) Multi-horizon stabilization `0.5 * 0.25 * mean_{t in [47, 55]}(1 - cos(cls_t, sg(cls_63)))`
    let w_horizon = (0.5 * 0.25) / (MID_CLS_TICKS.len() as f32);
    let mut mid_cache = model.w_out.new_cache(b);
    let mut mid_raw = vec![0.0f32; b * MTS_SPINOR_OUT_DIM];
    let mut d_mid_raw = vec![0.0f32; b * MTS_SPINOR_OUT_DIM];
    let mut d_mid_s = vec![0.0f32; b * MTS_SPINOR_DIM];
    for &tm in &MID_CLS_TICKS {
        model.w_out.forward(
            backend,
            &TensorView::new(&tapes[tm].s_settled, b, MTS_SPINOR_DIM),
            &mut TensorMut::new(&mut mid_raw, b, MTS_SPINOR_OUT_DIM),
            &mut mid_cache,
        );
        let _ = cosine_distance_loss_and_grad(
            &TensorView::new(&mid_raw, b, MTS_SPINOR_OUT_DIM),
            &TensorView::new(&cls_63, b, MTS_SPINOR_OUT_DIM),
            1e-12,
            &mut TensorMut::new(&mut d_mid_raw, b, MTS_SPINOR_OUT_DIM),
        );
        for v in &mut d_mid_raw {
            *v *= w_horizon;
        }
        model.w_out.backward(
            backend,
            &TensorView::new(&d_mid_raw, b, MTS_SPINOR_OUT_DIM),
            &mid_cache,
            &mut ParamGradSlice::new(&mut grads.w_out),
            &mut TensorMut::new(&mut d_mid_s, b, MTS_SPINOR_DIM),
        );
        for i in 0..d_mid_s.len() {
            ds_external[tm][i] += d_mid_s[i];
        }
    }

    // (c) Self-supervised next-step Spin-JEPA `0.5 * (1/6) * sum_{t_src} mean_{b,c}(1 - <pred_s, sg(s_init[t_src+4])>)`
    let w_jepa = 0.5 / ((JEPA_SRC_TICKS.len() * b * MTS_SPINOR_SPINS) as f32);
    let mut jepa_lin_cache = model.jepa_pred.new_cache(b);
    let mut jepa_s2_cache = s2_norm_blk.new_cache(b);
    let mut jepa_raw = vec![0.0f32; b * MTS_SPINOR_DIM];
    let mut jepa_unit = vec![0.0f32; b * MTS_SPINOR_DIM];
    let mut d_jepa_unit = vec![0.0f32; b * MTS_SPINOR_DIM];
    let mut d_jepa_raw = vec![0.0f32; b * MTS_SPINOR_DIM];
    let mut d_jepa_s = vec![0.0f32; b * MTS_SPINOR_DIM];

    for &ts in &JEPA_SRC_TICKS {
        model.jepa_pred.forward(
            backend,
            &TensorView::new(&tapes[ts].s_settled, b, MTS_SPINOR_DIM),
            &mut TensorMut::new(&mut jepa_raw, b, MTS_SPINOR_DIM),
            &mut jepa_lin_cache,
        );
        s2_norm_blk.forward(
            backend,
            &TensorView::new(&jepa_raw, b, MTS_SPINOR_DIM),
            &mut TensorMut::new(&mut jepa_unit, b, MTS_SPINOR_DIM),
            &mut jepa_s2_cache,
        );
        for bi in 0..b {
            let tgt = &s_init_all[(bi * MTS_WINDOW_LEN + ts + 4) * MTS_SPINOR_DIM
                ..(bi * MTS_WINDOW_LEN + ts + 5) * MTS_SPINOR_DIM];
            let dst = &mut d_jepa_unit[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
            for d in 0..MTS_SPINOR_DIM {
                dst[d] = -w_jepa * tgt[d];
            }
        }
        s2_norm_blk.backward(
            backend,
            &TensorView::new(&d_jepa_unit, b, MTS_SPINOR_DIM),
            &jepa_s2_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut d_jepa_raw, b, MTS_SPINOR_DIM),
        );
        model.jepa_pred.backward(
            backend,
            &TensorView::new(&d_jepa_raw, b, MTS_SPINOR_DIM),
            &jepa_lin_cache,
            &mut ParamGradSlice::new(&mut grads.jepa_pred),
            &mut TensorMut::new(&mut d_jepa_s, b, MTS_SPINOR_DIM),
        );
        for i in 0..d_jepa_s.len() {
            ds_external[ts][i] += d_jepa_s[i];
        }
    }

    // 4. Reverse 64-step BPTT (`t = 63..=0`) with 16-step truncation boundaries!
    let mut dz_all = vec![0.0f32; b * MTS_WINDOW_LEN * MTS_SPINOR_DIM];
    let mut d_assoc_mem = vec![0.0f32; b * mem_floats];
    let mut d_s_ring = vec![vec![0.0f32; b * MTS_SPINOR_DIM]; MTS_SPINOR_DMI_TAPS];
    let mut d_eta_ext = [0.0f64; MTS_SPINOR_SPINS];
    let mut d_head_decay = [0.0f32; MTS_SPINOR_HEADS];

    let mut d_baoab_out = vec![0.0f32; b * 2 * MTS_SPINOR_DIM];
    let mut d_baoab_in = vec![0.0f32; b * 3 * MTS_SPINOR_DIM];
    let mut d_glial_out = vec![0.0f32; b * 4 * MTS_SPINOR_SPINS];
    let mut dh_raw = vec![0.0f32; b * MTS_SPINOR_DIM];
    let mut dh_mem = vec![0.0f32; b * MTS_SPINOR_DIM];
    let mut d_ew_out = vec![0.0f32; b * ew_out_cols];
    let mut d_ew_in = vec![0.0f32; b * ew_in_cols];
    let mut dqkv = vec![0.0f32; b * 3 * MTS_SPINOR_DIM];
    let mut dgate = vec![0.0f32; b * MTS_SPINOR_HEADS];
    let mut ds_dummy = vec![0.0f32; b * MTS_SPINOR_DIM];

    for t in (0..MTS_WINDOW_LEN).rev() {
        d_baoab_out.fill(0.0);
        for bi in 0..b {
            let (ds_dst, dv_dst) = d_baoab_out
                [bi * 2 * MTS_SPINOR_DIM..(bi + 1) * 2 * MTS_SPINOR_DIM]
                .split_at_mut(MTS_SPINOR_DIM);
            for d in 0..MTS_SPINOR_DIM {
                ds_dst[d] =
                    ds_external[t][bi * MTS_SPINOR_DIM + d] + d_s_ring[0][bi * MTS_SPINOR_DIM + d];
            }
            if t >= 48 {
                let c_max = tapes[t].max_spin_idx[bi];
                let fp_scale = (0.05 / 16.0) * tapes[t].w_eq[bi] / (b as f32);
                let sp_pre = &tapes[t].s_pre3[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                let sp_set = &tapes[t].s_settled[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                let vl_set = &tapes[t].v_settled[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                for k in 0..3 {
                    ds_dst[3 * c_max + k] +=
                        fp_scale * 2.0 * (sp_set[3 * c_max + k] - sp_pre[3 * c_max + k]);
                    dv_dst[3 * c_max + k] += fp_scale * (2.0 / 6.0) * vl_set[3 * c_max + k];
                }
            }
        }
        // Shift `d_s_ring` back by one tick
        for tap in 0..(MTS_SPINOR_DMI_TAPS - 1) {
            let (left, right) = d_s_ring.split_at_mut(tap + 1);
            left[tap].copy_from_slice(&right[0]);
        }
        d_s_ring[MTS_SPINOR_DMI_TAPS - 1].fill(0.0);

        baoab_blk.backward(
            backend,
            &TensorView::new(&d_baoab_out, b, 2 * MTS_SPINOR_DIM),
            &tapes[t].baoab_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut d_baoab_in, b, 3 * MTS_SPINOR_DIM),
        );

        d_glial_out.fill(0.0);
        for bi in 0..b {
            d_glial_out[bi * 4 * MTS_SPINOR_SPINS..bi * 4 * MTS_SPINOR_SPINS + MTS_SPINOR_DIM]
                .copy_from_slice(
                    &d_baoab_in[bi * 3 * MTS_SPINOR_DIM + 2 * MTS_SPINOR_DIM
                        ..(bi + 1) * 3 * MTS_SPINOR_DIM],
                );
        }
        glial_blk.backward(
            backend,
            &TensorView::new(&d_glial_out, b, 4 * MTS_SPINOR_SPINS),
            &tapes[t].glial_cache,
            &mut ParamGradSlice::empty(),
            &mut TensorMut::new(&mut dh_raw, b, MTS_SPINOR_DIM),
        );

        // Field + `eta_ext * z_t` + 5-tap Chiral DMI + `g_wk` backward
        let active_taps = t.min(MTS_SPINOR_DMI_TAPS);
        for bi in 0..b {
            let dhr = &dh_raw[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
            let sp = &tapes[t].s_pre3[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
            let zt = &z_all[(bi * MTS_WINDOW_LEN + t) * MTS_SPINOR_DIM
                ..(bi * MTS_WINDOW_LEN + t + 1) * MTS_SPINOR_DIM];
            let dz_dst = &mut dz_all[(bi * MTS_WINDOW_LEN + t) * MTS_SPINOR_DIM
                ..(bi * MTS_WINDOW_LEN + t + 1) * MTS_SPINOR_DIM];
            let dmi_sl = &tapes[t].dmi_vec[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
            let g_wk = tapes[t].g_wk[bi];

            let mut d_g_wk = 0.0f32;
            for d in 0..MTS_SPINOR_DIM {
                grads.field_bias[d] += dhr[d];
                grads.field_anis[d] += dhr[d] * sp[d];
                d_g_wk += dhr[d] * dmi_sl[d];
            }

            if active_taps > 0 {
                let prev0 = &tapes[t - 1].s_settled[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                let wk_coeff = d_g_wk * (0.12 / (MTS_SPINOR_SPINS as f32)) * 2.0;
                for d in 0..MTS_SPINOR_DIM {
                    d_s_ring[0][bi * MTS_SPINOR_DIM + d] += wk_coeff * (prev0[d] - sp[d]);
                }
            }

            for c in 0..MTS_SPINOR_SPINS {
                let dh3 = [dhr[3 * c], dhr[3 * c + 1], dhr[3 * c + 2]];
                let z3 = [zt[3 * c], zt[3 * c + 1], zt[3 * c + 2]];
                d_eta_ext[c] += (dot3(dh3, z3)) as f64;
                dz_dst[3 * c] += dh3[0] * eta[c];
                dz_dst[3 * c + 1] += dh3[1] * eta[c];
                dz_dst[3 * c + 2] += dh3[2] * eta[c];

                let sc = [sp[3 * c], sp[3 * c + 1], sp[3 * c + 2]];
                let dh_dmi = [g_wk * dh3[0], g_wk * dh3[1], g_wk * dh3[2]];
                for tap_i in 0..active_taps {
                    let prev_t = t - 1 - tap_i;
                    let sp_prev_sl =
                        &tapes[prev_t].s_settled[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM];
                    let sp_prev = [
                        sp_prev_sl[3 * c],
                        sp_prev_sl[3 * c + 1],
                        sp_prev_sl[3 * c + 2],
                    ];
                    let cr = cross3(sc, sp_prev);
                    grads.dmi_ex[tap_i * MTS_SPINOR_SPINS + c] += dot3(dh_dmi, sp_prev);
                    grads.dmi_chiral[tap_i * MTS_SPINOR_SPINS + c] += dot3(dh_dmi, cr);

                    let w_ex = model.dmi_ex[tap_i * MTS_SPINOR_SPINS + c];
                    let w_ch = model.dmi_chiral[tap_i * MTS_SPINOR_SPINS + c];
                    let dh_x_sc = cross3(dh_dmi, sc);
                    let dst_ring = &mut d_s_ring[tap_i]
                        [bi * MTS_SPINOR_DIM + 3 * c..bi * MTS_SPINOR_DIM + 3 * c + 3];
                    dst_ring[0] += w_ex * dh_dmi[0] + w_ch * dh_x_sc[0];
                    dst_ring[1] += w_ex * dh_dmi[1] + w_ch * dh_x_sc[1];
                    dst_ring[2] += w_ex * dh_dmi[2] + w_ch * dh_x_sc[2];
                }
            }
        }

        // `w_o` backward
        model.w_o.backward(
            backend,
            &TensorView::new(&dh_raw, b, MTS_SPINOR_DIM),
            &tapes[t].wo_cache,
            &mut ParamGradSlice::new(&mut grads.w_o),
            &mut TensorMut::new(&mut dh_mem, b, MTS_SPINOR_DIM),
        );

        // `HouseholderEwaldDeltaBlock` backward (`[dh_mem | d_assoc_mem]` -> `[d_assoc_mem_prev | dqkv | dgate]`)
        for bi in 0..b {
            let row = &mut d_ew_out[bi * ew_out_cols..(bi + 1) * ew_out_cols];
            row[..MTS_SPINOR_DIM]
                .copy_from_slice(&dh_mem[bi * MTS_SPINOR_DIM..(bi + 1) * MTS_SPINOR_DIM]);
            row[MTS_SPINOR_DIM..]
                .copy_from_slice(&d_assoc_mem[bi * mem_floats..(bi + 1) * mem_floats]);
        }
        ewald.backward(
            backend,
            &TensorView::new(&d_ew_out, b, ew_out_cols),
            &tapes[t].ewald_cache,
            &mut ParamGradSlice::new(&mut d_head_decay),
            &mut TensorMut::new(&mut d_ew_in, b, ew_in_cols),
        );
        for bi in 0..b {
            let row = &d_ew_in[bi * ew_in_cols..(bi + 1) * ew_in_cols];
            d_assoc_mem[bi * mem_floats..(bi + 1) * mem_floats].copy_from_slice(&row[..mem_floats]);
            dqkv[bi * 3 * MTS_SPINOR_DIM..(bi + 1) * 3 * MTS_SPINOR_DIM]
                .copy_from_slice(&row[mem_floats..mem_floats + 3 * MTS_SPINOR_DIM]);
            dgate[bi * MTS_SPINOR_HEADS..(bi + 1) * MTS_SPINOR_HEADS]
                .copy_from_slice(&row[mem_floats + 3 * MTS_SPINOR_DIM..]);
        }

        model.w_qkv.backward(
            backend,
            &TensorView::new(&dqkv, b, 3 * MTS_SPINOR_DIM),
            &tapes[t].qkv_cache,
            &mut ParamGradSlice::new(&mut grads.w_qkv),
            &mut TensorMut::new(&mut ds_dummy, b, MTS_SPINOR_DIM),
        );
        model.w_gate.backward(
            backend,
            &TensorView::new(&dgate, b, MTS_SPINOR_HEADS),
            &tapes[t].gate_cache,
            &mut ParamGradSlice::new(&mut grads.w_gate),
            &mut TensorMut::new(&mut ds_dummy, b, MTS_SPINOR_DIM),
        );

        // 16-step truncated BPTT boundary (`t % 16 == 0`)
        if t > 0 && t % 16 == 0 {
            d_assoc_mem.fill(0.0);
            for sr in &mut d_s_ring {
                sr.fill(0.0);
            }
        }
    }

    // Batched `w_in` backward across all `B * 64` frames in one GEMM!
    let mut du_unused = vec![0.0f32; b * MTS_WINDOW_LEN * MTS_SPINOR_LIFT_DIM];
    model.w_in.backward(
        backend,
        &TensorView::new(&dz_all, b * MTS_WINDOW_LEN, MTS_SPINOR_DIM),
        &w_in_cache,
        &mut ParamGradSlice::new(&mut grads.w_in),
        &mut TensorMut::new(&mut du_unused, b * MTS_WINDOW_LEN, MTS_SPINOR_LIFT_DIM),
    );

    // Chain-rule transforms for `raw_eta_ext` (`0.35 + softplus(raw)`) and `raw_head_decay` (`0.50 + 0.495 * sigmoid(raw)`)
    for c in 0..MTS_SPINOR_SPINS {
        let sig = 1.0 / (1.0 + (-(model.raw_eta_ext[c] as f64)).exp());
        grads.raw_eta_ext[c] = (d_eta_ext[c] * sig) as f32;
    }
    for h in 0..MTS_SPINOR_HEADS {
        let sig = 1.0 / (1.0 + (-(model.raw_head_decay[h] as f64)).exp());
        grads.raw_head_decay[h] = ((d_head_decay[h] as f64) * 0.495 * sig * (1.0 - sig)) as f32;
    }

    // 5. Step `HybridOptimizer` (`Muon` + `f64`-clipped `AdamW`)!
    let (gw_in, gb_in) = grads
        .w_in
        .split_at_mut(MTS_SPINOR_DIM * MTS_SPINOR_LIFT_DIM);
    let (gw_gate, gb_gate) = grads.w_gate.split_at_mut(MTS_SPINOR_HEADS * MTS_SPINOR_DIM);
    let (gw_out, gb_out) = grads
        .w_out
        .split_at_mut(MTS_SPINOR_OUT_DIM * MTS_SPINOR_DIM);
    let (gw_jepa, gb_jepa) = grads
        .jepa_pred
        .split_at_mut(MTS_SPINOR_DIM * MTS_SPINOR_DIM);

    let b_in_mut = model.w_in.bias.as_mut().unwrap();
    let b_gate_mut = model.w_gate.bias.as_mut().unwrap();
    let b_out_mut = model.w_out.bias.as_mut().unwrap();
    let b_jepa_mut = model.jepa_pred.bias.as_mut().unwrap();

    opt.step(
        backend,
        lr,
        &mut [
            &mut model.w_in.weight,
            b_in_mut,
            &mut model.raw_eta_ext,
            &mut model.w_qkv.weight,
            &mut model.w_gate.weight,
            b_gate_mut,
            &mut model.raw_head_decay,
            &mut model.w_o.weight,
            &mut model.dmi_ex,
            &mut model.dmi_chiral,
            &mut model.field_bias,
            &mut model.field_anis,
            &mut model.w_out.weight,
            b_out_mut,
            &mut model.jepa_pred.weight,
            b_jepa_mut,
        ],
        &mut [
            gw_in,
            gb_in,
            &mut grads.raw_eta_ext,
            &mut grads.w_qkv,
            gw_gate,
            gb_gate,
            &mut grads.raw_head_decay,
            &mut grads.w_o,
            &mut grads.dmi_ex,
            &mut grads.dmi_chiral,
            &mut grads.field_bias,
            &mut grads.field_anis,
            gw_out,
            gb_out,
            gw_jepa,
            gb_jepa,
        ],
    );

    batch_train_cos
}

/// Run the full pure-Rust `mts-spinor` training, QAT, `.q8.safetensors` export, and live `Exp E` evaluation.
pub fn run_train_mts_spinor(cfg: &MtsSpinorTrainConfig) -> Result<MtsSpinorTrainReport, String> {
    let t0 = Instant::now();
    let backend = FoundryBackend::auto_detect();
    let ds = load_dataset(cfg)?;
    let (sigma_inv, u_lift_all) = calibrate_sigma_inv_and_precompute_u_lift(&ds);

    println!(
        "[cerebro-foundry train-mts-spinor] device={:?} simd={:?} | train={} val={} nominal_calib={}",
        backend.device(),
        backend.simd(),
        ds.train_idx.len(),
        ds.val_idx.len(),
        ds.calib_idx.len()
    );

    let mut rng = FoundryRng::new(cfg.seed);
    let mut model = TrainableMtsSpinor::new(sigma_inv, &mut rng);
    let mut ema_model = model.clone();
    let mut best_ema = ema_model.clone();
    let mut grads = MtsGrads::new(&model);
    let mut opt = build_mts_hybrid_optimizer();

    let muon_params: Vec<String> = opt
        .muon_param_names()
        .into_iter()
        .map(String::from)
        .collect();
    let adamw_params: Vec<String> = opt
        .adamw_param_names()
        .into_iter()
        .map(String::from)
        .collect();

    let n_train = ds.train_idx.len().max(1);
    let batch_size = cfg.batch_size.max(1).min(n_train);
    let steps_per_epoch = n_train.div_ceil(batch_size);
    let total_steps = (cfg.epochs.max(1)) * steps_per_epoch;
    let qat_start_epoch = ((cfg.epochs * 55) / 100)
        .max(1)
        .min(cfg.epochs.saturating_sub(1));
    let sched = CosineLrSchedule::new(cfg.lr, 0.05, steps_per_epoch.min(20), total_steps);

    let dummy_ewald = HouseholderEwaldDeltaBlock::new(MTS_SPINOR_HEADS, MTS_SPINOR_HEAD_DIM, 1e-12);
    let dummy_glial = GlialBallSquashBlock::new(MTS_SPINOR_SPINS, 1e-12);
    let dummy_baoab = CayleyBaoabBlock::new(MTS_SPINOR_SPINS, 0.25, 6.0, 1.6, 0.12);
    let mut tapes: Vec<OuterStepTape> = (0..MTS_WINDOW_LEN)
        .map(|_| OuterStepTape::new(batch_size, &model, &dummy_ewald, &dummy_glial, &dummy_baoab))
        .collect();

    let mut best_val_cos = -1.0f32;
    let mut step_num = 0usize;
    let mut shuf = ds.train_idx.clone();

    for epoch in 0..cfg.epochs {
        let qat = epoch >= qat_start_epoch;
        shuffle_indices(&mut shuf, &mut rng);

        let mut tr_cos_sum = 0.0f32;
        let mut tr_batches = 0usize;

        for b_start in (0..shuf.len()).step_by(batch_size) {
            let b_end = (b_start + batch_size).min(shuf.len());
            let b_ids = &shuf[b_start..b_end];
            let lr = sched.lr_at(step_num);
            let b_cos = train_mts_batch_step(
                &backend,
                &mut model,
                &mut grads,
                &mut opt,
                &mut tapes,
                &u_lift_all,
                &ds.present_mask,
                &ds.teacher_256,
                b_ids,
                qat,
                lr,
            );
            step_num += 1;
            let ema_decay = if step_num > 40 { 0.99 } else { 0.95 };
            ema_model.ema_update_from(&model, ema_decay);
            tr_cos_sum += b_cos;
            tr_batches += 1;
        }

        let (val_cos, v_fp, v_std, _) = eval_mts_batch(
            &backend,
            &mut ema_model,
            &u_lift_all,
            &ds.present_mask,
            &ds.teacher_256,
            &ds.val_idx,
            true,
        );
        if val_cos > best_val_cos {
            best_val_cos = val_cos;
            best_ema = ema_model.clone();
        }
        if (epoch + 1) % 2 == 0 || epoch + 1 == cfg.epochs {
            println!(
                "  [Epoch {:02}/{} {}] train_cos={:.4} | ema_q8_val_cos={val_cos:.4} (best={best_val_cos:.4}) | fp_res={v_fp:.5} | cls_std={v_std:.4} ({:.1}s)",
                epoch + 1,
                cfg.epochs,
                if qat { "QAT " } else { "FP32" },
                tr_cos_sum / (tr_batches.max(1) as f32),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // Calibrate `glial_mu` & `glial_sigma` strictly over NOMINAL calibration windows (`Physics Guard #1`)
    let nom_sub_len = ds.calib_idx.len().min(256);
    let (_, _, _, nom_glial) = eval_mts_batch(
        &backend,
        &mut best_ema,
        &u_lift_all,
        &ds.present_mask,
        &ds.teacher_256,
        &ds.calib_idx[..nom_sub_len],
        true,
    );
    let glial_mu = if nom_glial.is_empty() {
        0.5
    } else {
        nom_glial.iter().sum::<f32>() / (nom_glial.len() as f32)
    };
    let glial_sigma = if nom_glial.len() <= 1 {
        0.1
    } else {
        let var = nom_glial
            .iter()
            .map(|&g| (g - glial_mu).powi(2))
            .sum::<f32>()
            / ((nom_glial.len() - 1) as f32);
        var.sqrt().max(1e-4)
    };

    let mut meta = BTreeMap::new();
    meta.insert("cerebro_arch".into(), "mts_spinor_v1".into());
    meta.insert("version".into(), "1.2.0-rust-foundry".into());
    meta.insert("teacher".into(), "mts_jepa_v1".into());
    meta.insert("val_teacher_cosine".into(), format!("{best_val_cos:.4}"));
    meta.insert("glial_mu".into(), format!("{glial_mu:.6}"));
    meta.insert("glial_sigma".into(), format!("{glial_sigma:.6}"));

    export_q8_safetensors_file(&best_ema.export_tensors(), &meta, &cfg.out_q8_path)
        .map_err(|e| format!("failed to export .q8.safetensors: {e}"))?;
    let q8_bytes = std::fs::metadata(&cfg.out_q8_path)
        .map(|m| m.len() as usize)
        .unwrap_or(0);

    // Verify immediate load in `cerebro_infer::MtsSpinorEncoder` + optional full `Exp E` 120-episode evaluation!
    let mmap_out = MmapWeights::open(&cfg.out_q8_path)
        .map_err(|e| format!("MtsSpinorEncoder mmap open failed: {e}"))?;
    let spinor_cfg = MtsSpinorConfig::from_weights_metadata(&mmap_out).unwrap_or_default();
    let enc_spinor = MtsSpinorEncoder::new(mmap_out, spinor_cfg)
        .map_err(|e| format!("MtsSpinorEncoder init failed: {e}"))?;

    let exp_e_eval = if let Some(ref suite_dir) = cfg.dataset_dir {
        if suite_dir.join("manifest.json").is_file() {
            Some(evaluate_exp_e_mujoco_120(
                &enc_spinor,
                suite_dir,
                cfg.teacher_model_path.as_deref(),
                cfg.soma_bridge_path.as_deref(),
            )?)
        } else {
            None
        }
    } else {
        None
    };

    Ok(MtsSpinorTrainReport {
        out_q8_path: cfg.out_q8_path.display().to_string(),
        q8_bytes,
        train_windows: ds.train_idx.len(),
        val_windows: ds.val_idx.len(),
        nominal_calib_windows: ds.calib_idx.len(),
        best_val_teacher_cosine: best_val_cos,
        glial_mu,
        glial_sigma,
        muon_params,
        adamw_params,
        exp_e_eval,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    })
}

/// Evaluate an exported `MtsSpinorEncoder` directly on the 120-episode `200 Hz` MuJoCo `bdx-blue-01`
/// physics suite (`AUROC` + `96/24` holdout cosine + zero-reembed `Q_soma` 384d Hub `R@1`).
pub fn evaluate_exp_e_mujoco_120(
    enc_spinor: &MtsSpinorEncoder,
    suite_dir: &Path,
    teacher_override: Option<&Path>,
    bridge_override: Option<&Path>,
) -> Result<MtsSpinorExpEReport, String> {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/andre".into());
    let default_teacher =
        PathBuf::from(&home).join(".cache/cerebro-models/mts-jepa-v1/model.q8.safetensors");
    let default_bridge = PathBuf::from(&home)
        .join(".cache/cerebro-models/stiefel-bridges/Q_soma_jepa_256_to_bge_small_384.cjep");
    let teacher_path = teacher_override.unwrap_or(&default_teacher);
    let bridge_path = bridge_override.unwrap_or(&default_bridge);

    let mmap_jepa = MmapWeights::open(teacher_path).map_err(|e| e.to_string())?;
    let cfg_jepa = MtsJepaConfig::from_weights_metadata(&mmap_jepa).unwrap_or_default();
    let enc_jepa = MtsJepaEncoder::new(mmap_jepa, cfg_jepa).map_err(|e| e.to_string())?;
    let soma_bridge =
        StiefelCjepV4::from_cjep_bytes(&std::fs::read(bridge_path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;

    let manifest: Vec<MujocoManifestRow> = serde_json::from_str(
        &std::fs::read_to_string(suite_dir.join("manifest.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;

    let mut warm_state = MtsSpinorState::new();
    for idx in [0usize, 5, 10, 15, 20, 25] {
        let w = MtsWindow::parse_str(
            &std::fs::read_to_string(suite_dir.join(format!("nominal_{idx:03}.mts.json")))
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let _ = enc_spinor.stream_window(&mut warm_state, &w);
    }

    let holdout_set: HashSet<usize> = EXP_E_HOLDOUT_24.into_iter().collect();
    let mut z_pairs_all = Vec::with_capacity(manifest.len());
    let mut z_pairs_overload = Vec::new();
    let mut twokey_pairs_all = Vec::with_capacity(manifest.len());
    let mut holdout_t_cos = Vec::with_capacity(24);
    let mut holdout_h_cos = Vec::with_capacity(24);
    let mut jepa_hub_vecs = Vec::with_capacity(manifest.len());
    let mut spinor_hub_vecs = Vec::with_capacity(manifest.len());

    for (ep_idx, row) in manifest.iter().enumerate() {
        let win = MtsWindow::parse_str(
            &std::fs::read_to_string(suite_dir.join(&row.file)).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        let j_out = enc_jepa.encode_window(&win).map_err(|e| e.to_string())?;

        let mut fresh_st = MtsSpinorState::new();
        let fresh_ticks = enc_spinor.stream_window(&mut fresh_st, &win);
        let s_256 = &fresh_ticks.last().unwrap().cls_256;
        let t_cos = cosine_f32(s_256, &j_out.cls_256);
        let j_hub = soma_bridge.project_to_hub(&j_out.cls_256);
        let s_hub = soma_bridge.project_to_hub(s_256);
        let h_cos = cosine_f32(&s_hub, &j_hub);
        if holdout_set.contains(&ep_idx) {
            holdout_t_cos.push(t_cos);
            holdout_h_cos.push(h_cos);
        }
        jepa_hub_vecs.push(j_hub);
        spinor_hub_vecs.push(s_hub);

        let mut st = warm_state.clone();
        let ticks = enc_spinor.stream_window(&mut st, &win);
        let max_zg = ticks.iter().map(|t| t.z_glial).fold(0.0f32, f32::max);
        let min_dcos = ticks.iter().map(|t| t.d_cos_somatic).fold(1.0f32, f32::min);
        let _any_btsp = ticks.iter().any(|t| {
            matches!(
                t.verdict,
                TwoKeyBtspVerdict::AcuteBtsp | TwoKeyBtspVerdict::SensorSpike
            )
        });
        let twokey_score = max_zg + 4.0 * (1.0 - min_dcos).max(0.0);
        z_pairs_all.push((max_zg, row.is_anomaly));
        twokey_pairs_all.push((twokey_score, row.is_anomaly));
        if !row.is_anomaly || row.regime == "sustained_overload" {
            z_pairs_overload.push((max_zg, row.is_anomaly));
        }
    }

    let mut regime_r1_hits = 0usize;
    for i in 0..manifest.len() {
        let mut best_j = 0usize;
        let mut best_sim = f32::NEG_INFINITY;
        for (j, jv) in jepa_hub_vecs.iter().enumerate() {
            let sim = cosine_f32(&spinor_hub_vecs[i], jv);
            if sim > best_sim {
                best_sim = sim;
                best_j = j;
            }
        }
        if manifest[best_j].regime == manifest[i].regime {
            regime_r1_hits += 1;
        }
    }

    let mean_f32 = |v: &[f32]| -> f32 {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f32>() / (v.len() as f32)
        }
    };

    Ok(MtsSpinorExpEReport {
        episodes_total: manifest.len(),
        galilean_z_glial_overall_auroc: compute_auroc(&z_pairs_all),
        galilean_z_glial_overload_auroc: compute_auroc(&z_pairs_overload),
        two_key_overall_auroc: compute_auroc(&twokey_pairs_all),
        holdout_24_teacher_cosine: mean_f32(&holdout_t_cos),
        holdout_24_hub_cosine: mean_f32(&holdout_h_cos),
        zero_reembed_hub_regime_r1: (regime_r1_hits as f64) / (manifest.len().max(1) as f64),
    })
}

fn compute_auroc(pairs: &[(f32, bool)]) -> f64 {
    let pos: Vec<f32> = pairs.iter().filter(|p| p.1).map(|p| p.0).collect();
    let neg: Vec<f32> = pairs.iter().filter(|p| !p.1).map(|p| p.0).collect();
    if pos.is_empty() || neg.is_empty() {
        return 0.5;
    }
    let mut wins = 0.0f64;
    for &p in &pos {
        for &n in &neg {
            if p > n {
                wins += 1.0;
            } else if (p - n).abs() <= 1e-12 {
                wins += 0.5;
            }
        }
    }
    wins / ((pos.len() * neg.len()) as f64)
}

#[inline]
fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

#[inline]
fn l2_norm_slice_in_place(v: &mut [f32], eps_sq: f64) {
    let sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() + eps_sq;
    let inv = (1.0 / sq.sqrt()) as f32;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

fn shuffle_indices(indices: &mut [usize], rng: &mut FoundryRng) {
    for i in (1..indices.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        indices.swap(i, j);
    }
}
