//! Pure-Rust Somatic Teacher Target Exporter for `mts-spinor-v1` (`MSG-004` §C, `CHARTER.md` `D21`).
//!
//! Runs frozen production `~/.cache/cerebro-models/mts-jepa-v1/model.q8.safetensors` (`MtsJepaEncoder`)
//! over all local MuJoCo `bdx-blue-01` windows (`/fast/mujoco-soma/windows/*.mts.json`) plus
//! `1,536` multi-regime synthetic 64-step somatic windows (sysmon + coupled Lorenz-96 + drifts +
//! step hazards), exporting `[N, 64, 64]` `F_MAX = 64` slot-mapped sequences, presence masks, and
//! `256d` `mts-jepa-v1` teacher embeddings aligned directly to `Q_soma_jepa_256_to_bge_small_384.cjep`.

use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

use cerebro_infer::{
    map_somatic_channel_slots, MmapWeights, MtsJepaConfig, MtsJepaEncoder, MtsWindow,
    MTS_SPINOR_F_MAX, MTS_SPINOR_OUT_DIM, MTS_WINDOW_LEN,
};
use safetensors::{serialize, tensor::TensorView, Dtype};
use serde::Deserialize;

/// Strict 24-episode unseen holdout (`6` per regime out of `120` in `/fast/study-datasets/mujoco_exp_e_120`),
/// containing ALL 16 `selected_indices` evaluated in `study_exp_e_omnimodal_somatic.rs` (`D22` Slice `E4`).
const EXP_E_HOLDOUT_24: [usize; 24] = [
    0, 7, 12, 15, 22, 27, // 6 nominal
    30, 38, 42, 45, 52, 57, // 6 asymmetric_shove
    60, 68, 72, 75, 82, 87, // 6 knee_stall
    90, 98, 102, 105, 112, 117, // 6 sustained_overload
];

#[derive(Debug, Deserialize)]
struct MujocoManifestEntry {
    file: String,
    is_anomaly: bool,
}

const CANONICAL_SYSMON: [&str; 12] = [
    "cpu_load",
    "cpu_pct",
    "ram_used_pct",
    "rss_mb",
    "temp_c",
    "gpu_pct",
    "npu_pct",
    "disk_io_mbps",
    "net_rx_mbps",
    "net_tx_mbps",
    "latency_ms",
    "error_rate",
];

struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (((self.0 >> 32) as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.next_f32() * 0.5 + 0.5) * (hi - lo)
    }
}

fn generate_synthetic_window(rng: &mut Lcg, idx: usize) -> (MtsWindow, bool) {
    let regime = idx % 4;
    match regime {
        0 => {
            // Canonical workstation / Pi-5 sysmon nominal & load bursts (`6..12` channels)
            let n_ch = 6 + (idx % 7);
            let freq = rng.uniform(0.08, 0.35);
            let burst_t = if idx % 3 == 0 { 42 } else { 999 };
            let is_nom = burst_t > MTS_WINDOW_LEN;
            let burst_amp = rng.uniform(1.8, 4.5);
            let mut channels = Vec::with_capacity(n_ch);
            for (c, &cname) in CANONICAL_SYSMON.iter().take(n_ch).enumerate() {
                let base = 20.0 + (c as f32) * 5.0 + rng.uniform(-4.0, 4.0);
                let phase = rng.uniform(0.0, std::f32::consts::TAU);
                let amp = rng.uniform(1.5, 8.0);
                let mut s = Vec::with_capacity(MTS_WINDOW_LEN);
                for t in 0..MTS_WINDOW_LEN {
                    let mut v = base
                        + amp * ((t as f32) * freq + phase).sin()
                        + rng.next_f32() * (0.15 * amp);
                    if t >= burst_t {
                        v += burst_amp * amp * (((t - burst_t) as f32) * 0.4).cos();
                    }
                    s.push(v);
                }
                channels.push((cname.to_string(), s));
            }
            (
                MtsWindow::from_channels(Some("synth-sysmon".into()), channels).unwrap(),
                is_nom,
            )
        }
        1 => {
            // Coupled 8D Lorenz-96 chaotic somatic dynamics (`dx_i/dt = (x_{i+1} - x_{i-2})*x_{i-1} - x_i + F`)
            let n_ch = 8usize;
            let forcing = rng.uniform(4.0, 7.5);
            let dt = 0.01f32;
            let mut x: Vec<f32> = (0..n_ch)
                .map(|i| forcing * 0.4 + rng.next_f32() * 0.8 + (i as f32) * 0.1)
                .collect();
            let mut series: Vec<Vec<f32>> = (0..n_ch)
                .map(|_| Vec::with_capacity(MTS_WINDOW_LEN))
                .collect();
            // Warmup 40 sub-steps, then record 64 frames (2 sub-steps per frame)
            for step in 0..(40 + 2 * MTS_WINDOW_LEN) {
                let mut k1 = [0.0f32; 8];
                for i in 0..n_ch {
                    let xp1 = x[(i + 1) % n_ch];
                    let xm1 = x[(i + n_ch - 1) % n_ch];
                    let xm2 = x[(i + n_ch - 2) % n_ch];
                    k1[i] = (xp1 - xm2) * xm1 - x[i] + forcing;
                }
                let mut x_mid = [0.0f32; 8];
                for i in 0..n_ch {
                    x_mid[i] = (x[i] + 0.5 * dt * k1[i]).clamp(-50.0, 50.0);
                }
                let mut k2 = [0.0f32; 8];
                for i in 0..n_ch {
                    let xp1 = x_mid[(i + 1) % n_ch];
                    let xm1 = x_mid[(i + n_ch - 1) % n_ch];
                    let xm2 = x_mid[(i + n_ch - 2) % n_ch];
                    k2[i] = (xp1 - xm2) * xm1 - x_mid[i] + forcing;
                }
                for i in 0..n_ch {
                    x[i] = (x[i] + dt * k2[i]).clamp(-50.0, 50.0);
                    if step >= 40 && (step - 40) % 2 == 0 {
                        series[i].push(x[i]);
                    }
                }
            }
            let channels: Vec<(String, Vec<f32>)> = series
                .into_iter()
                .enumerate()
                .map(|(i, s)| (format!("lorenz96_state_{i}"), s))
                .collect();
            (
                MtsWindow::from_channels(Some("synth-lorenz".into()), channels).unwrap(),
                false,
            )
        }
        2 => {
            // Robotics / MuJoCo-style 16..28 joint IMU & torque telemetry
            let n_ch = 14 + (idx % 14);
            let gait_w = rng.uniform(0.18, 0.45);
            let stumble_t = if idx % 2 == 0 { 46 } else { 999 };
            let is_nom = stumble_t > MTS_WINDOW_LEN;
            let mut channels = Vec::with_capacity(n_ch);
            for j in 0..n_ch {
                let phase = (j as f32) * 0.55 + rng.uniform(-0.2, 0.2);
                let scale = rng.uniform(0.4, 2.8);
                let mut s = Vec::with_capacity(MTS_WINDOW_LEN);
                for t in 0..MTS_WINDOW_LEN {
                    let tf = t as f32;
                    let mut v = scale * (tf * gait_w + phase).sin()
                        + 0.3 * scale * (2.0 * tf * gait_w - phase).cos()
                        + rng.next_f32() * 0.06;
                    if t >= stumble_t {
                        v = v * -2.6 + scale * 3.2 * ((tf * 1.3).sin());
                    }
                    s.push(v);
                }
                channels.push((format!("bdx_joint_{j:02}_vel"), s));
            }
            (
                MtsWindow::from_channels(Some("synth-bdx".into()), channels).unwrap(),
                is_nom,
            )
        }
        _ => {
            // Gradual thermal / memory leak ramp + multi-harmonic oscillation (`10` channels)
            let n_ch = 10usize;
            let slope = rng.uniform(-0.18, 0.25);
            let mut channels = Vec::with_capacity(n_ch);
            for (c, canon_opt) in (0..n_ch).map(|i| (i, CANONICAL_SYSMON.get(i).copied())) {
                let offset = rng.uniform(10.0, 75.0);
                let w = rng.uniform(0.05, 0.25);
                let s: Vec<f32> = (0..MTS_WINDOW_LEN)
                    .map(|t| {
                        offset
                            + slope * (t as f32) * ((c % 3 + 1) as f32)
                            + ((t as f32) * w + (c as f32)).sin() * 1.2
                            + rng.next_f32() * 0.08
                    })
                    .collect();
                let name = match canon_opt.filter(|_| c < 5) {
                    Some(cn) => cn.to_string(),
                    None => format!("edge_metric_{c}"),
                };
                channels.push((name, s));
            }
            (
                MtsWindow::from_channels(Some("synth-drift".into()), channels).unwrap(),
                true,
            )
        }
    }
}

fn perturb_training_window(win: &MtsWindow, rng: &mut Lcg, rep_idx: usize) -> MtsWindow {
    if rep_idx == 0 {
        return win.clone();
    }
    let shift = ((rep_idx * 3 + (rng.uniform(0.0, 7.0) as usize)) % 9) as isize - 4;
    let global_gain = rng.uniform(0.88, 1.12);
    let mut new_channels = Vec::with_capacity(win.channels.len());
    for (name, series) in &win.channels {
        let len = series.len().max(1);
        let mean = series.iter().sum::<f32>() / (len as f32);
        let var = series.iter().map(|&x| (x - mean) * (x - mean)).sum::<f32>() / (len as f32);
        let std = var.sqrt().max(1e-4);
        let ch_gain = global_gain * rng.uniform(0.92, 1.08);
        let ch_offset = rng.next_f32() * 0.05 * std;
        let mut out = Vec::with_capacity(len);
        for t in 0..len {
            let src_t = (t as isize + shift).clamp(0, (len - 1) as isize) as usize;
            let dither = rng.next_f32() * 0.035 * std;
            out.push(mean + (series[src_t] - mean) * ch_gain + ch_offset + dither);
        }
        new_channels.push((name.clone(), out));
    }
    MtsWindow::from_channels(win.node_id.clone(), new_channels).unwrap()
}

fn window_to_f64_frames(
    win: &MtsWindow,
) -> (
    [f32; MTS_WINDOW_LEN * MTS_SPINOR_F_MAX],
    [u8; MTS_SPINOR_F_MAX],
) {
    let names: Vec<&str> = win.channels.iter().map(|(n, _)| n.as_str()).collect();
    let slots = map_somatic_channel_slots(&names);
    let mut frames = [0.0f32; MTS_WINDOW_LEN * MTS_SPINOR_F_MAX];
    let mut mask = [0u8; MTS_SPINOR_F_MAX];

    for (ch_idx, (_, series)) in win.channels.iter().enumerate() {
        let slot = slots[ch_idx];
        mask[slot] = 1;
        for t in 0..MTS_WINDOW_LEN {
            let idx = if series.len() >= MTS_WINDOW_LEN {
                series.len() - MTS_WINDOW_LEN + t
            } else {
                t.min(series.len() - 1)
            };
            frames[t * MTS_SPINOR_F_MAX + slot] = series[idx];
        }
    }
    (frames, mask)
}

fn main() {
    let fault_aug = std::env::args().any(|a| a == "--fault-augmented");
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    let teacher_path =
        PathBuf::from(&home).join(".cache/cerebro-models/mts-jepa-v1/model.q8.safetensors");
    let mujoco_dir = PathBuf::from("/fast/mujoco-soma/windows");
    let exp_e_dir = PathBuf::from("/fast/study-datasets/mujoco_exp_e_120");
    let out_path = if fault_aug {
        PathBuf::from("/fast/striatum-foundry/mts_teacher_windows_v1_1.safetensors")
    } else {
        PathBuf::from("/fast/striatum-foundry/mts_teacher_windows.safetensors")
    };

    let mmap = MmapWeights::open(&teacher_path)
        .unwrap_or_else(|e| panic!("failed to open {}: {e}", teacher_path.display()));
    let cfg = MtsJepaConfig::from_weights_metadata(&mmap).unwrap_or_default();
    let teacher = MtsJepaEncoder::new(mmap, cfg).expect("valid MtsJepaEncoder");

    // Tuple: `(window, is_nominal, is_holdout)`
    let mut windows: Vec<(MtsWindow, bool, bool)> = Vec::new();
    if mujoco_dir.is_dir() {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&mujoco_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.to_string_lossy().ends_with(".mts.json"))
            .collect();
        paths.sort();
        for p in paths {
            if let Ok(txt) = std::fs::read_to_string(&p) {
                if let Ok(w) = MtsWindow::parse_str(&txt) {
                    let reps = if fault_aug { 6 } else { 8 };
                    for _ in 0..reps {
                        windows.push((w.clone(), true, false));
                    }
                }
            }
        }
    }

    let mut rng = Lcg(0x5040_D21C_7EA0);
    let mut fault_train_count = 0usize;
    let mut holdout_count = 0usize;
    if fault_aug && exp_e_dir.join("manifest.json").is_file() {
        let holdout_set: HashSet<usize> = EXP_E_HOLDOUT_24.into_iter().collect();
        let manifest: Vec<MujocoManifestEntry> = serde_json::from_str(
            &std::fs::read_to_string(exp_e_dir.join("manifest.json")).unwrap(),
        )
        .expect("valid manifest.json");
        assert_eq!(manifest.len(), 120);
        for (ep_idx, row) in manifest.iter().enumerate() {
            let txt = std::fs::read_to_string(exp_e_dir.join(&row.file)).unwrap();
            let w = MtsWindow::parse_str(&txt).unwrap();
            let is_nom = !row.is_anomaly;
            if holdout_set.contains(&ep_idx) {
                windows.push((w, is_nom, true));
                holdout_count += 1;
            } else {
                // 96 non-holdout MuJoCo physics episodes (`24` per regime) perturbed across 18 phase/gain/noise views
                for rep in 0..18 {
                    let aug_w = perturb_training_window(&w, &mut rng, rep);
                    windows.push((aug_w, is_nom, false));
                    fault_train_count += 1;
                }
            }
        }
    }
    let real_count = windows.len();

    let n_synth = if fault_aug { 384 } else { 1_536 };
    for idx in 0..n_synth {
        let (w, is_nom) = generate_synthetic_window(&mut rng, idx);
        windows.push((w, is_nom, false));
    }

    let n = windows.len();
    println!(
        "[MTS Teacher Export] encoding {n} windows (real={real_count}, exp_e_train_reps={fault_train_count}, holdout_24={holdout_count}, synth={n_synth}) with frozen mts-jepa-v1..."
    );

    let mut all_frames = Vec::with_capacity(n * MTS_WINDOW_LEN * MTS_SPINOR_F_MAX * 4);
    let mut all_masks = Vec::with_capacity(n * MTS_SPINOR_F_MAX);
    let mut all_targets = Vec::with_capacity(n * MTS_SPINOR_OUT_DIM * 4);
    let mut all_nominal = Vec::with_capacity(n);
    let mut all_holdout = Vec::with_capacity(n);

    for (win, is_nom, is_hold) in &windows {
        let (frames, mask) = window_to_f64_frames(win);
        let out = teacher.encode_window(win).expect("teacher encode_window");
        for &f in &frames {
            all_frames.extend_from_slice(&f.to_le_bytes());
        }
        all_masks.extend_from_slice(&mask);
        for &y in &out.cls_256 {
            all_targets.extend_from_slice(&y.to_le_bytes());
        }
        all_nominal.push(u8::from(*is_nom));
        all_holdout.push(u8::from(*is_hold));
    }

    let mut map = HashMap::new();
    map.insert(
        "frames".to_string(),
        TensorView::new(
            Dtype::F32,
            vec![n, MTS_WINDOW_LEN, MTS_SPINOR_F_MAX],
            &all_frames,
        )
        .unwrap(),
    );
    map.insert(
        "present_mask".to_string(),
        TensorView::new(Dtype::U8, vec![n, MTS_SPINOR_F_MAX], &all_masks).unwrap(),
    );
    map.insert(
        "teacher_cls_256".to_string(),
        TensorView::new(Dtype::F32, vec![n, MTS_SPINOR_OUT_DIM], &all_targets).unwrap(),
    );
    map.insert(
        "is_nominal".to_string(),
        TensorView::new(Dtype::U8, vec![n], &all_nominal).unwrap(),
    );
    map.insert(
        "is_holdout".to_string(),
        TensorView::new(Dtype::U8, vec![n], &all_holdout).unwrap(),
    );

    if let Some(parent) = Path::new(&out_path).parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let bytes = serialize(map, None).unwrap();
    std::fs::write(&out_path, bytes).unwrap();
    println!(
        "[MTS Teacher Export] wrote {} ({:.2} MiB)",
        out_path.display(),
        (std::fs::metadata(&out_path).unwrap().len() as f64) / (1024.0 * 1024.0)
    );
}
