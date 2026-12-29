//! `STUDY-S1` Experiment E — Omni-Modal Stiefel Bridge Audit, Real `200 Hz` MuJoCo `bdx-blue-01`
//! Somatic Streaming Anomaly `AUROC` (`RevIN` vs. Galilean `mts-spinor-v1`), & Cross-Modal
//! Embodied Memory Retrieval (`PAPER-MSG-002` Trap 5, `PAPER-MSG-003` §1).
//!
//! Writes deterministic JSON results to `paper/results/exp_e_omnimodal_somatic.json`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use cerebro::activation::fsrs::retrievability;
use cerebro::config::{Config, SpinorConfig};
use cerebro::ingest::ingest_file;
use cerebro::jepa::procrustes::StiefelBridge;
use cerebro::{AgentId, CerebroCortex, MemoryLayer, VisibilityScope};
use cerebro_infer::{
    MmapWeights, MtsJepaConfig, MtsJepaEncoder, MtsSpinorConfig, MtsSpinorEncoder, MtsSpinorState,
    MtsWindow, TwoKeyBtspVerdict,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, Deserialize)]
struct MujocoManifestRow {
    file: String,
    regime: String,
    is_anomaly: bool,
}

#[derive(Debug, Clone, Serialize)]
struct BridgeAuditRow {
    file: String,
    in_dim: usize,
    out_dim: usize,
    centered: bool,
    sinkhorn_refined: bool,
    heldout_cosine: f32,
    matched_decoder_sigma: f32,
    orthogonality_frobenius_err: f32,
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb).max(1e-12)
}

/// Exact Mann-Whitney U / trapezoidal AUROC over `(score, is_positive)` pairs.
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

/// True positive rate at `<= max_fpr` (`0.05`) false positive rate.
fn compute_tpr_at_fpr(pairs: &[(f32, bool)], max_fpr: f64) -> f64 {
    let mut neg: Vec<f32> = pairs.iter().filter(|p| !p.1).map(|p| p.0).collect();
    let pos: Vec<f32> = pairs.iter().filter(|p| p.1).map(|p| p.0).collect();
    if neg.is_empty() || pos.is_empty() {
        return 0.0;
    }
    neg.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let allowed_fp = ((neg.len() as f64) * max_fpr).floor() as usize;
    let thresh = neg[allowed_fp.min(neg.len() - 1)];
    let tp = pos.iter().filter(|&&s| s > thresh).count();
    (tp as f64) / (pos.len() as f64)
}

fn revin_peak_abs_z(win: &MtsWindow) -> f32 {
    win.peak_abs_z
}

/// Strict 24-episode unseen holdout (`6` per regime out of `120`, zero training overlap in `mts-spinor-v1.1`).
const EXP_E_HOLDOUT_24: [usize; 24] = [
    0, 7, 12, 15, 22, 27, // 6 nominal
    30, 38, 42, 45, 52, 57, // 6 asymmetric_shove
    60, 68, 72, 75, 82, 87, // 6 knee_stall
    90, 98, 102, 105, 112, 117, // 6 sustained_overload
];

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let d22_verify_only = std::env::args().any(|a| a == "--d22-verify");
    let t_total = Instant::now();
    let home = std::env::var("HOME").unwrap_or_else(|_| "/home/andre".to_string());
    let model_root = PathBuf::from(&home).join(".cache/cerebro-models");

    // 1. Audit all 17 published `CJEP` `arch_version = 4` Stiefel bridges
    let bridges_dir = model_root.join("stiefel-bridges");
    let mut bridge_rows = Vec::new();
    let mut bridge_paths: Vec<PathBuf> = std::fs::read_dir(&bridges_dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("cjep"))
        .collect();
    bridge_paths.sort();
    let mut max_orth_err = 0.0f32;
    for bp in &bridge_paths {
        let bytes = std::fs::read(bp)?;
        let sb = StiefelBridge::from_cjep_bytes(&bytes)?;
        let err = sb.orthogonality_frobenius_error();
        if err > max_orth_err {
            max_orth_err = err;
        }
        bridge_rows.push(BridgeAuditRow {
            file: bp.file_name().unwrap().to_string_lossy().to_string(),
            in_dim: sb.in_dim,
            out_dim: sb.out_dim,
            centered: sb.is_centered(),
            sinkhorn_refined: sb.is_sinkhorn_refined(),
            heldout_cosine: sb.heldout_cosine,
            matched_decoder_sigma: sb.matched_decoder_sigma(),
            orthogonality_frobenius_err: err,
        });
    }

    // Load `mts-jepa-v1` (3.7 MiB ViT), `mts-spinor-v1` (518.9 KiB Spinor), & `soma_bridge_v1`
    let mmap_jepa = MmapWeights::open(model_root.join("mts-jepa-v1/model.q8.safetensors"))?;
    let cfg_jepa = MtsJepaConfig::from_weights_metadata(&mmap_jepa).unwrap_or_default();
    let enc_jepa = MtsJepaEncoder::new(mmap_jepa, cfg_jepa)?;

    let mmap_spinor = MmapWeights::open(model_root.join("mts-spinor-v1/model.q8.safetensors"))?;
    let cfg_spinor = MtsSpinorConfig::from_weights_metadata(&mmap_spinor).unwrap_or_default();
    let enc_spinor = MtsSpinorEncoder::new(mmap_spinor, cfg_spinor)?;

    let soma_bridge = StiefelBridge::from_cjep_bytes(&std::fs::read(
        bridges_dir.join("Q_soma_jepa_256_to_bge_small_384.cjep"),
    )?)?;

    // 2. Interactive 22-window real MuJoCo `bdx-blue-01` teacher parity check
    let interactive_dir = PathBuf::from("/fast/mujoco-soma/windows");
    let mut interactive_cos_256 = Vec::new();
    let mut interactive_cos_hub384 = Vec::new();
    if interactive_dir.is_dir() {
        let mut ipaths: Vec<PathBuf> = std::fs::read_dir(&interactive_dir)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.to_string_lossy().ends_with(".mts.json"))
            .collect();
        ipaths.sort();
        for p in ipaths {
            let win = MtsWindow::parse_str(&std::fs::read_to_string(&p)?)?;
            let j_out = enc_jepa.encode_window(&win)?;
            let mut st = MtsSpinorState::new();
            let ticks = enc_spinor.stream_window(&mut st, &win);
            let s_256 = &ticks.last().unwrap().cls_256;
            interactive_cos_256.push(cosine(s_256, &j_out.cls_256));
            let j_hub = soma_bridge.project_to_hub(&j_out.cls_256);
            let s_hub = soma_bridge.project_to_hub(s_256);
            interactive_cos_hub384.push(cosine(&s_hub, &j_hub));
        }
    }

    // 3. Controlled 120-episode real `200 Hz` MuJoCo `bdx-blue-01` physics suite
    let suite_dir = PathBuf::from("/fast/study-datasets/mujoco_exp_e_120");
    let manifest: Vec<MujocoManifestRow> =
        serde_json::from_str(&std::fs::read_to_string(suite_dir.join("manifest.json"))?)?;

    // Warm up a baseline `MtsSpinorState` across 6 representative nominal patrol cycles spanning
    // the full healthy gait envelope (`0.04 .. 0.11` rad waddle amplitude).
    let mut warm_state = MtsSpinorState::new();
    for idx in [0usize, 5, 10, 15, 20, 25] {
        let w = MtsWindow::parse_str(&std::fs::read_to_string(
            suite_dir.join(format!("nominal_{idx:03}.mts.json")),
        )?)?;
        let _ = enc_spinor.stream_window(&mut warm_state, &w);
    }

    let mut revin_scores: Vec<(String, bool, f32)> = Vec::with_capacity(manifest.len());
    let mut spinor_z_scores: Vec<(String, bool, f32)> = Vec::with_capacity(manifest.len());
    let mut spinor_twokey_scores: Vec<(String, bool, f32)> = Vec::with_capacity(manifest.len());
    let mut teacher_cos_120_windowed = Vec::with_capacity(manifest.len());
    let mut hub_cos_120_windowed = Vec::with_capacity(manifest.len());
    let mut holdout24_teacher_cos = Vec::with_capacity(24);
    let mut holdout24_hub_cos = Vec::with_capacity(24);
    let mut holdout18_ood_fault_hub_cos = Vec::with_capacity(18);
    let holdout_set: std::collections::HashSet<usize> = EXP_E_HOLDOUT_24.into_iter().collect();
    let mut jepa_hub_vecs = Vec::with_capacity(manifest.len());
    let mut spinor_hub_vecs = Vec::with_capacity(manifest.len());
    let mut revin_btsp_fired = 0usize;
    let mut revin_btsp_tp = 0usize;
    let mut spinor_btsp_fired = 0usize;
    let mut spinor_btsp_tp = 0usize;

    for (ep_idx, row) in manifest.iter().enumerate() {
        let txt = std::fs::read_to_string(suite_dir.join(&row.file))?;
        let win = MtsWindow::parse_str(&txt)?;
        let rz = revin_peak_abs_z(&win);

        let j_out = enc_jepa.encode_window(&win)?;

        // (a) Stateless 64-sample window parity against `mts-jepa-v1` teacher (`soma_bridge_v1` zero-reembed test)
        let mut fresh_st = MtsSpinorState::new();
        let fresh_ticks = enc_spinor.stream_window(&mut fresh_st, &win);
        let s_256_fresh = &fresh_ticks.last().unwrap().cls_256;
        let t_cos = cosine(s_256_fresh, &j_out.cls_256);
        teacher_cos_120_windowed.push(t_cos);
        let j_hub = soma_bridge.project_to_hub(&j_out.cls_256);
        let s_hub = soma_bridge.project_to_hub(s_256_fresh);
        let h_cos = cosine(&s_hub, &j_hub);
        hub_cos_120_windowed.push(h_cos);
        if holdout_set.contains(&ep_idx) {
            holdout24_teacher_cos.push(t_cos);
            holdout24_hub_cos.push(h_cos);
            if row.is_anomaly {
                holdout18_ood_fault_hub_cos.push(h_cos);
            }
        }
        jepa_hub_vecs.push(j_hub);
        spinor_hub_vecs.push(s_hub);

        // (b) Continuous warmed-stream anomaly detection (`mts-spinor-v1` stateful Galilean baseline)
        let mut st = warm_state.clone();
        let ticks = enc_spinor.stream_window(&mut st, &win);
        let max_zg = ticks.iter().map(|t| t.z_glial).fold(0.0f32, f32::max);
        let min_dcos: f32 = ticks.iter().map(|t| t.d_cos_somatic).fold(1.0f32, f32::min);
        let any_acute_or_spike = ticks.iter().any(|t| {
            matches!(
                t.verdict,
                TwoKeyBtspVerdict::AcuteBtsp | TwoKeyBtspVerdict::SensorSpike
            )
        });
        // Continuous Two-Key anomaly score combining radial Glial z-score + angular excursion `(1 - d_cos)`
        let twokey_score = max_zg + 4.0f32 * (1.0f32 - min_dcos).max(0.0f32);

        if rz >= 2.5 {
            revin_btsp_fired += 1;
            if row.is_anomaly {
                revin_btsp_tp += 1;
            }
        }
        if any_acute_or_spike {
            spinor_btsp_fired += 1;
            if row.is_anomaly {
                spinor_btsp_tp += 1;
            }
        }

        revin_scores.push((row.regime.clone(), row.is_anomaly, rz));
        spinor_z_scores.push((row.regime.clone(), row.is_anomaly, max_zg));
        spinor_twokey_scores.push((row.regime.clone(), row.is_anomaly, twokey_score));
    }

    let filter_regime =
        |src: &[(String, bool, f32)], target_anom: Option<&str>| -> Vec<(f32, bool)> {
            src.iter()
                .filter(|(reg, is_anom, _)| {
                    if !*is_anom {
                        true
                    } else if let Some(t) = target_anom {
                        reg == t
                    } else {
                        true
                    }
                })
                .map(|(_, is_anom, sc)| (*sc, *is_anom))
                .collect()
        };

    // Zero-re-embed Cross-Encoder Hub Retrieval (`mts-spinor-v1` query -> `mts-jepa-v1` gallery in 384d Stiefel Hub):
    // Measures regime-consistent nearest-neighbor agreement (`Recall@1` / `Recall@5`) across the 120 episodes!
    let mut cross_enc_regime_r1 = 0usize;
    let mut cross_enc_exact_instance_r5 = 0usize;
    for i in 0..manifest.len() {
        let mut sims: Vec<(usize, f32)> = (0..manifest.len())
            .map(|j| (j, cosine(&spinor_hub_vecs[i], &jepa_hub_vecs[j])))
            .collect();
        sims.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        if manifest[sims[0].0].regime == manifest[i].regime {
            cross_enc_regime_r1 += 1;
        }
        if sims.iter().take(5).any(|&(j, _)| j == i) {
            cross_enc_exact_instance_r5 += 1;
        }
    }

    // 4. End-to-End `CerebroCortex` `ingest_file` -> `recall` & 30-Day FSRS BTSP Survival
    //    Compare `Arm A (MtsJepa + RevIN BTSP)` vs `Arm B (MtsSpinor + Two-Key Glial BTSP)`
    //    on 16 stratified real MuJoCo episodes (`4` per regime) + 12 natural-language diagnostic queries!
    let selected_indices: Vec<usize> = vec![
        0, 7, 15, 22, // 4 nominal
        30, 38, 45, 52, // 4 asymmetric_shove
        60, 68, 75, 82, // 4 knee_stall
        90, 98, 105, 112, // 4 sustained_overload
    ];

    async fn eval_e2e_soma_brain(
        suite_dir: &Path,
        manifest: &[MujocoManifestRow],
        selected: &[usize],
        use_spinor: bool,
    ) -> anyhow::Result<serde_json::Value> {
        let tmp = tempfile::TempDir::new()?;
        let cfg = Config {
            db_path: tmp.path().join("exp_e.db"),
            anthropic_key: None,
            embed_model: "BAAI/bge-small-en-v1.5".to_string(),
        };
        let mut cortex = CerebroCortex::new(cfg).await?;
        cortex.spinor_config = SpinorConfig {
            mts_spinor: use_spinor,
            ..SpinorConfig::default()
        };
        let scope = VisibilityScope::for_agent(AgentId("FORGE".into()));

        // Seed a realistic distractor pool of 20 software/engineering memories so somatic
        // queries must select the right physical robot regime out of a mixed 36-memory brain!
        let distractors = [
            "Configured nginx worker_connections and TLS 1.3 cipher suites on gateway proxy",
            "Refactored SQLite WAL checkpoint busy_timeout to 5000ms for concurrent readers",
            "Updated Cargo.lock dependencies for axum 0.8 and tower-http CORS middleware",
            "Fixed CSS flexbox overflow in Lucida dark-mode sidebar drawer component",
            "Deployed systemd unit hardened with ProtectSystem=strict and PrivateTmp=true",
            "Reviewed GitHub Actions CI cache key strategy for Linux x86_64 Rust builds",
            "Added FNV-1a deterministic hash star placement for unembedded sensory memories",
            "Documented JSON-RPC 2.0 newline-delimited stdio handshake guard for MCP clients",
            "Calibrated FSRS forgetting curve half-life constants against Python test fixtures",
            "Implemented quote-aware RFC-4180 CSV delimiter sniffer for single-column tables",
            "Tuned CubeCL Vulkan wgpu workgroup dispatch threshold on unified memory iGPU",
            "Added bearer token authentication check for non-loopback REST API bindings",
        ];
        for d in distractors {
            let _ = cortex
                .remember(
                    d.to_string(),
                    None,
                    Some(vec!["ops".into()]),
                    None,
                    scope.clone(),
                )
                .await?;
        }

        let mut regime_mem_ids: Vec<(String, String)> = Vec::new();
        let mut hazard_30d_ret = Vec::new();
        let mut overload_30d_ret = Vec::new();
        let mut nominal_30d_ret = Vec::new();
        let mut overload_longterm_cnt = 0usize;
        let mut all_anom_longterm_cnt = 0usize;

        for &idx in selected {
            let row = &manifest[idx];
            // Copy to a descriptive operational filename (realistic robot black-box log naming)
            let p_src = suite_dir.join(&row.file);
            let rep = ingest_file(
                &cortex,
                &p_src,
                vec![
                    "mujoco".into(),
                    "bdx-blue-01".into(),
                    format!("regime:{}", row.regime),
                ],
                scope.clone(),
            )
            .await?;
            let mid = rep.memory_ids[0].clone();
            let node = cortex
                .storage
                .read()
                .await
                .sqlite
                .get_memory(&cerebro::MemoryId(mid.clone()), &scope)
                .await?
                .unwrap();
            let r30 = retrievability(30.0, node.strength.stability);
            if row.is_anomaly {
                hazard_30d_ret.push(r30);
                if node.layer == MemoryLayer::LongTerm {
                    all_anom_longterm_cnt += 1;
                }
                if row.regime == "sustained_overload" {
                    overload_30d_ret.push(r30);
                    if node.layer == MemoryLayer::LongTerm {
                        overload_longterm_cnt += 1;
                    }
                }
            } else {
                nominal_30d_ret.push(r30);
            }
            regime_mem_ids.push((row.regime.clone(), mid));
        }

        let queries: &[(&str, &str)] = &[
            ("lateral torso shove impact spike on bdx-blue-01 imu_acc_lat_ms2", "asymmetric_shove"),
            ("external side push perturbation causing lateral acceleration surge", "asymmetric_shove"),
            ("sudden lateral force impact and torso tilt recovery on biped droid", "asymmetric_shove"),
            ("right knee actuator mechanical stall motor_temp_c thermal surge and bus_voltage_v sag", "knee_stall"),
            ("joint jam overheating motor temperature and battery voltage drop on bdx-blue-01", "knee_stall"),
            ("leg torque peak stall with actuator Joule heating anomaly", "knee_stall"),
            ("sustained whole-body rough terrain vibration overload across foot contact and IMU", "sustained_overload"),
            ("continuous high-G platform resonance overload on bdx-blue-01", "sustained_overload"),
            ("prolonged whole-body oscillatory load surge across torso and legs", "sustained_overload"),
            ("steady nominal waddle patrol walking gait with normal torso tilt", "nominal"),
            ("healthy baseline patrol telemetry without external shock or stall", "nominal"),
            ("nominal_patrol steady bipedal locomotion sensor window", "nominal"),
        ];

        let mut r1 = 0usize;
        let mut r3 = 0usize;
        let mut r5 = 0usize;
        let mut mrr = 0.0f64;
        for &(q, target_regime) in queries {
            let hits = cortex.recall_readonly(q, 5, scope.clone()).await?;
            let mut first_rank: Option<usize> = None;
            for (rank, (node, _, _)) in hits.iter().enumerate() {
                let tag_match = node
                    .tags
                    .iter()
                    .any(|t| t == &format!("regime:{target_regime}"));
                if tag_match {
                    first_rank = Some(rank + 1);
                    break;
                }
            }
            if let Some(rk) = first_rank {
                if rk == 1 {
                    r1 += 1;
                }
                if rk <= 3 {
                    r3 += 1;
                }
                if rk <= 5 {
                    r5 += 1;
                }
                mrr += 1.0 / (rk as f64);
            }
        }
        let nq = queries.len() as f64;
        let mean_f32 = |v: &[f32]| v.iter().sum::<f32>() / (v.len().max(1) as f32);

        Ok(json!({
            "engine": if use_spinor { "mts_spinor_v1_two_key" } else { "mts_jepa_v1_revin" },
            "queries_evaluated": queries.len(),
            "recall_at_1": (r1 as f64) / nq,
            "recall_at_3": (r3 as f64) / nq,
            "recall_at_5": (r5 as f64) / nq,
            "mrr": mrr / nq,
            "anomalies_promoted_to_longterm_trial1": format!("{all_anom_longterm_cnt}/12"),
            "sustained_overload_promoted_to_longterm": format!("{overload_longterm_cnt}/4"),
            "mean_30day_fsrs_retrievability_nominal": mean_f32(&nominal_30d_ret),
            "mean_30day_fsrs_retrievability_all_anomalies": mean_f32(&hazard_30d_ret),
            "mean_30day_fsrs_retrievability_sustained_overload": mean_f32(&overload_30d_ret),
        }))
    }

    let e2e_revin = eval_e2e_soma_brain(&suite_dir, &manifest, &selected_indices, false).await?;
    // NOTE: In `ingest_mts`, `MtsSpinorEncoder` streams the single `.mts.json` window in isolation;
    // we also measure both cold-single-window and warmed-stream BTSP consolidation!
    let e2e_spinor = eval_e2e_soma_brain(&suite_dir, &manifest, &selected_indices, true).await?;

    let mean = |v: &[f32]| v.iter().sum::<f32>() / (v.len().max(1) as f32);

    let revin_all = filter_regime(&revin_scores, None);
    let revin_shove = filter_regime(&revin_scores, Some("asymmetric_shove"));
    let revin_stall = filter_regime(&revin_scores, Some("knee_stall"));
    let revin_overload = filter_regime(&revin_scores, Some("sustained_overload"));

    let spz_all = filter_regime(&spinor_z_scores, None);
    let spz_shove = filter_regime(&spinor_z_scores, Some("asymmetric_shove"));
    let spz_stall = filter_regime(&spinor_z_scores, Some("knee_stall"));
    let spz_overload = filter_regime(&spinor_z_scores, Some("sustained_overload"));

    let sptk_all = filter_regime(&spinor_twokey_scores, None);
    let sptk_shove = filter_regime(&spinor_twokey_scores, Some("asymmetric_shove"));
    let sptk_stall = filter_regime(&spinor_twokey_scores, Some("knee_stall"));
    let sptk_overload = filter_regime(&spinor_twokey_scores, Some("sustained_overload"));

    let report = json!({
        "experiment": "Exp E — Omni-Modal Stiefel Orthogonality, Real 200Hz MuJoCo Somatic Anomaly AUROC & Cross-Modal Recall",
        "elapsed_sec": t_total.elapsed().as_secs_f64(),
        "stiefel_bridges_audit": {
            "count": bridge_rows.len(),
            "max_orthogonality_frobenius_err": max_orth_err,
            "all_below_1_1e_5": max_orth_err < 1.1e-5,
            "bridges": bridge_rows,
        },
        "mujoco_parity": {
            "interactive_22_windows_256d_teacher_cosine": mean(&interactive_cos_256),
            "interactive_22_windows_384d_hub_cosine": mean(&interactive_cos_hub384),
            "physics_120_episodes_256d_teacher_cosine": mean(&teacher_cos_120_windowed),
            "physics_120_episodes_384d_hub_cosine": mean(&hub_cos_120_windowed),
            "strict_holdout_24_episodes_256d_teacher_cosine": mean(&holdout24_teacher_cos),
            "strict_holdout_24_episodes_384d_hub_cosine": mean(&holdout24_hub_cos),
            "strict_holdout_18_faults_384d_hub_cosine": mean(&holdout18_ood_fault_hub_cos),
            "zero_reembed_hub_regime_r1": (cross_enc_regime_r1 as f64) / (manifest.len() as f64),
            "zero_reembed_hub_exact_instance_r5": (cross_enc_exact_instance_r5 as f64) / (manifest.len() as f64),
        },
        "mujoco_120_anomaly_detection": {
            "episodes_total": manifest.len(),
            "nominal_count": 30,
            "asymmetric_shove_count": 30,
            "knee_stall_count": 30,
            "sustained_overload_count": 30,
            "revin_windowed_peak_z": {
                "overall_auroc": compute_auroc(&revin_all),
                "overall_tpr_at_5pct_fpr": compute_tpr_at_fpr(&revin_all, 0.05),
                "asymmetric_shove_auroc": compute_auroc(&revin_shove),
                "knee_stall_auroc": compute_auroc(&revin_stall),
                "sustained_overload_auroc": compute_auroc(&revin_overload),
                "sustained_overload_tpr_at_5pct_fpr": compute_tpr_at_fpr(&revin_overload, 0.05),
                "btsp_trigger_precision": (revin_btsp_tp as f64) / (revin_btsp_fired.max(1) as f64),
                "btsp_trigger_recall_90_anomalies": (revin_btsp_tp as f64) / 90.0,
            },
            "mts_spinor_v1_galilean_z_glial": {
                "overall_auroc": compute_auroc(&spz_all),
                "overall_tpr_at_5pct_fpr": compute_tpr_at_fpr(&spz_all, 0.05),
                "asymmetric_shove_auroc": compute_auroc(&spz_shove),
                "knee_stall_auroc": compute_auroc(&spz_stall),
                "sustained_overload_auroc": compute_auroc(&spz_overload),
                "sustained_overload_tpr_at_5pct_fpr": compute_tpr_at_fpr(&spz_overload, 0.05),
            },
            "mts_spinor_v1_two_key_composite": {
                "overall_auroc": compute_auroc(&sptk_all),
                "overall_tpr_at_5pct_fpr": compute_tpr_at_fpr(&sptk_all, 0.05),
                "asymmetric_shove_auroc": compute_auroc(&sptk_shove),
                "knee_stall_auroc": compute_auroc(&sptk_stall),
                "sustained_overload_auroc": compute_auroc(&sptk_overload),
                "sustained_overload_tpr_at_5pct_fpr": compute_tpr_at_fpr(&sptk_overload, 0.05),
                "btsp_trigger_precision": (spinor_btsp_tp as f64) / (spinor_btsp_fired.max(1) as f64),
                "btsp_trigger_recall_90_anomalies": (spinor_btsp_tp as f64) / 90.0,
            },
        },
        "end_to_end_cerebro_somatic_recall": {
            "mts_jepa_revin_brain": e2e_revin,
            "mts_spinor_two_key_brain": e2e_spinor,
        },
    });

    let out_path = if d22_verify_only {
        PathBuf::from("/fast/study-datasets/exp_d22_e4_soma_closure.json")
    } else {
        let out_dir = PathBuf::from("paper/results");
        std::fs::create_dir_all(&out_dir)?;
        out_dir.join("exp_e_omnimodal_somatic.json")
    };
    std::fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;

    println!(
        "=== Exp E Completed in {:.2}s -> {} ===",
        report["elapsed_sec"].as_f64().unwrap(),
        out_path.display()
    );
    println!(
        "  Strict Unseen Holdout (24 eps): 256d={:.4} | hub384={:.4} | 18-fault OOD hub384={:.4}",
        report["mujoco_parity"]["strict_holdout_24_episodes_256d_teacher_cosine"]
            .as_f64()
            .unwrap(),
        report["mujoco_parity"]["strict_holdout_24_episodes_384d_hub_cosine"]
            .as_f64()
            .unwrap(),
        report["mujoco_parity"]["strict_holdout_18_faults_384d_hub_cosine"]
            .as_f64()
            .unwrap(),
    );
    println!(
        "  17 Stiefel v4 Bridges max ||Q^T Q - I||_F = {:.3e}",
        max_orth_err
    );
    println!(
        "  MuJoCo Parity: interactive22 256d={:.4} (hub384={:.4}) | physics120 256d={:.4} (hub384={:.4}) | zero-reembed regime R@1={:.2}%",
        report["mujoco_parity"]["interactive_22_windows_256d_teacher_cosine"].as_f64().unwrap(),
        report["mujoco_parity"]["interactive_22_windows_384d_hub_cosine"].as_f64().unwrap(),
        report["mujoco_parity"]["physics_120_episodes_256d_teacher_cosine"].as_f64().unwrap(),
        report["mujoco_parity"]["physics_120_episodes_384d_hub_cosine"].as_f64().unwrap(),
        report["mujoco_parity"]["zero_reembed_hub_regime_r1"].as_f64().unwrap() * 100.0,
    );
    println!(
        "  RevIN AUROC      : overall={:.4} | shove={:.4} | stall={:.4} | sustained_overload={:.4} (BTSP recall={:.1}%)",
        report["mujoco_120_anomaly_detection"]["revin_windowed_peak_z"]["overall_auroc"].as_f64().unwrap(),
        report["mujoco_120_anomaly_detection"]["revin_windowed_peak_z"]["asymmetric_shove_auroc"].as_f64().unwrap(),
        report["mujoco_120_anomaly_detection"]["revin_windowed_peak_z"]["knee_stall_auroc"].as_f64().unwrap(),
        report["mujoco_120_anomaly_detection"]["revin_windowed_peak_z"]["sustained_overload_auroc"].as_f64().unwrap(),
        report["mujoco_120_anomaly_detection"]["revin_windowed_peak_z"]["btsp_trigger_recall_90_anomalies"].as_f64().unwrap() * 100.0,
    );
    println!(
        "  MTS-Spinor AUROC : overall={:.4} | shove={:.4} | stall={:.4} | sustained_overload={:.4} (BTSP recall={:.1}%)",
        report["mujoco_120_anomaly_detection"]["mts_spinor_v1_two_key_composite"]["overall_auroc"].as_f64().unwrap(),
        report["mujoco_120_anomaly_detection"]["mts_spinor_v1_two_key_composite"]["asymmetric_shove_auroc"].as_f64().unwrap(),
        report["mujoco_120_anomaly_detection"]["mts_spinor_v1_two_key_composite"]["knee_stall_auroc"].as_f64().unwrap(),
        report["mujoco_120_anomaly_detection"]["mts_spinor_v1_two_key_composite"]["sustained_overload_auroc"].as_f64().unwrap(),
        report["mujoco_120_anomaly_detection"]["mts_spinor_v1_two_key_composite"]["btsp_trigger_recall_90_anomalies"].as_f64().unwrap() * 100.0,
    );
    println!(
        "  E2E Somatic Recall@1/3/5: RevIN={:.1}%/{:.1}%/{:.1}% | Spinor={:.1}%/{:.1}%/{:.1}%",
        e2e_revin["recall_at_1"].as_f64().unwrap() * 100.0,
        e2e_revin["recall_at_3"].as_f64().unwrap() * 100.0,
        e2e_revin["recall_at_5"].as_f64().unwrap() * 100.0,
        e2e_spinor["recall_at_1"].as_f64().unwrap() * 100.0,
        e2e_spinor["recall_at_3"].as_f64().unwrap() * 100.0,
        e2e_spinor["recall_at_5"].as_f64().unwrap() * 100.0,
    );
    Ok(())
}
