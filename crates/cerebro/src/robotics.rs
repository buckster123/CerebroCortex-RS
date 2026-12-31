//! Real-Time Predictive Sub-Cortical Robotics Loop (`CHARTER.md` `D25`, `RFC-KLM-03`, `Slice M3`, `MSG-049` §§1–4).
//!
//! Bridges the three pure-Rust sub-cortical organs in `crates/cerebro-infer`:
//! 1. [`PulvinarSlots`] (`50 Hz` async sensory worker over wait-free [`TripleBuffer`], `~434 µs`),
//! 2. [`CerebellumMeanFlow`] (`100–200 Hz`, `NFE = 1`, $K = 8$ zero-chatter + antithetic motor proposals, `~632 µs`),
//! 3. [`PurkinjeWorldModel`] (`100–200 Hz`, `[128, 384]` parallel action-prefix spinor rollout + `HotHazardSlab`
//!    `3.73 µs` reflex arbiter, `~1.81 ms`),
//!
//! alongside streaming [`MtsSpinorEncoder`] + [`StiefelBridge`] (`Q_soma`) and a **16-tick dendritic
//! Layer-5 BTSP eligibility trace** (`Bittner et al., Science 2017`) over `/dev/shm` [`SpinalShm`] seqlock IPC.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Configuration for the real-time `/dev/shm` sub-cortical robotics controller (`cerebro spinal-mpc`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpinalMpcConfig {
    pub node_id: String,
    pub shm_path: PathBuf,
    pub pulvinar_path: Option<PathBuf>,
    pub cerebellum_path: Option<PathBuf>,
    pub purkinje_path: Option<PathBuf>,
    pub mts_spinor_path: Option<PathBuf>,
    pub soma_bridge_path: Option<PathBuf>,
    pub goal_text: Option<String>,
    pub target_hz: u32,
    pub pulvinar_stride: usize,
    pub purkinje_think_ticks: Option<usize>,
    pub max_ticks: Option<usize>,
    pub idle_timeout_ms: u64,
    /// Dendritic BTSP eligibility lookback ticks (`~12` ticks @ `100 Hz` = `120 ms` pre-fault credit assignment).
    pub btsp_eligibility_lookback_ticks: usize,
    /// Persist `AcuteBtsp` spikes to SQLite + `HotHazardSlab` (`true` default; `false` for zero-shot holdout ablations).
    pub enable_btsp_wal_write: bool,
}

impl Default for SpinalMpcConfig {
    fn default() -> Self {
        Self {
            node_id: "bdx-blue-01".to_string(),
            shm_path: PathBuf::from("/dev/shm/cerebro_spinal_bdx.shm"),
            pulvinar_path: None,
            cerebellum_path: None,
            purkinje_path: None,
            mts_spinor_path: None,
            soma_bridge_path: None,
            goal_text: None,
            target_hz: 100,
            pulvinar_stride: 2,
            purkinje_think_ticks: None,
            max_ticks: None,
            idle_timeout_ms: 2_500,
            btsp_eligibility_lookback_ticks: 12,
            enable_btsp_wal_write: true,
        }
    }
}

/// Summary telemetry emitted by a completed `cerebro spinal-mpc` run (`Exp F` provenance).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpinalMpcRunReport {
    pub node_id: String,
    pub shm_path: String,
    pub ticks_executed: usize,
    pub episodes_seen: usize,
    pub pulvinar_frames_encoded: usize,
    pub hazard_veto_ticks: usize,
    pub btsp_spikes_fired: usize,
    pub hot_slab_hazards_initial: usize,
    pub hot_slab_hazards_final: usize,
    pub tick_latency_p50_us: f64,
    pub tick_latency_p95_us: f64,
    pub tick_latency_p99_us: f64,
    pub tick_latency_mean_us: f64,
    pub shm_ipc_mean_us: f64,
}

#[cfg(not(feature = "embeddings"))]
pub async fn run_spinal_mpc_loop(
    _cortex: &crate::CerebroCortex,
    _cfg: &SpinalMpcConfig,
) -> anyhow::Result<SpinalMpcRunReport> {
    anyhow::bail!("`cerebro spinal-mpc` requires the `embeddings` feature (`cerebro-infer`)")
}

#[cfg(not(feature = "embeddings"))]
pub async fn bake_robotics_organ_shards(
    _cortex: &crate::CerebroCortex,
    _raw_shard: &std::path::Path,
    _pulvinar_q8: &std::path::Path,
    _mts_spinor_q8: Option<&std::path::Path>,
    _soma_bridge_cjep: Option<&std::path::Path>,
    _out_cerebellum: &std::path::Path,
    _out_purkinje: &std::path::Path,
) -> anyhow::Result<serde_json::Value> {
    anyhow::bail!("`cerebro spinal-bake-shards` requires the `embeddings` feature")
}

#[cfg(feature = "embeddings")]
mod imp {
    use std::{
        path::Path,
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc, Condvar, Mutex,
        },
        time::{Duration, Instant, SystemTime, UNIX_EPOCH},
    };

    use anyhow::{ensure, Context, Result};
    use cerebro_infer::{
        classify_two_key_btsp, CerebellumConfig, CerebellumMeanFlow, MmapWeights, MtsSpinorConfig,
        MtsSpinorEncoder, MtsSpinorState, PulvinarConfig, PulvinarSlots, PurkinjeConfig,
        PurkinjeDecision, PurkinjeWorldModel, TwoKeyBtspVerdict, CEREBELLUM_ACT_DIM,
        CEREBELLUM_DOF, CEREBELLUM_HORIZON, MTS_SPINOR_F_MAX, PULVINAR_DIM, PULVINAR_SLOTS,
        PULVINAR_VISOR_BYTES, PURKINJE_DIM,
    };
    use cerebro_spinal::{
        BodyToCortexSlot, CortexToBodySlot, SpinalWalEvent, TripleBuffer, TripleBufferReader,
        SPINAL_FLAG_BTSP_FIRED, SPINAL_FLAG_ESTOP_OR_VETO, SPINAL_FLAG_GOAL_VALID,
    };

    use super::{SpinalMpcConfig, SpinalMpcRunReport};
    use crate::{
        infer_hub::{
            discover_local_robotics_v1_4_organ, discover_local_stiefel_bridge, model_cache_root,
            resolve_or_fetch_robotics_v1_4_organ, CEREBELLUM_MF_Q8_FILE, MTS_SPINOR_V1_2_Q8_FILE,
            PULVINAR_SLOTS_Q8_FILE, PURKINJE_WM_Q8_FILE,
        },
        jepa::StiefelBridge,
        CerebroCortex,
    };

    const ELIGIBILITY_RING_CAP: usize = 16;
    const PULVINAR_CANVAS_LEN: usize = PULVINAR_SLOTS * PULVINAR_DIM; // 3072

    #[derive(Clone, Copy)]
    struct PulvinarSnapshot {
        seq: u64,
        slots_8x384: [f32; PULVINAR_CANVAS_LEN],
        scene_384: [f32; PULVINAR_DIM],
    }

    impl Default for PulvinarSnapshot {
        fn default() -> Self {
            let mut slots = [0.0f32; PULVINAR_CANVAS_LEN];
            for c in 0..(PULVINAR_CANVAS_LEN / 3) {
                slots[c * 3] = 1.0;
            }
            let mut scene = [0.0f32; PULVINAR_DIM];
            scene[0] = 1.0;
            Self {
                seq: 0,
                slots_8x384: slots,
                scene_384: scene,
            }
        }
    }

    struct PulvinarSensoryInput {
        seq: u64,
        reset_carry: bool,
        visor_rgb: [u8; PULVINAR_VISOR_BYTES],
        kin_32: [f32; 32],
    }

    struct AsyncPulvinarWorker {
        shared_in: Arc<(Mutex<Option<PulvinarSensoryInput>>, Condvar)>,
        stop: Arc<AtomicBool>,
        reader: TripleBufferReader<PulvinarSnapshot>,
        handle: Option<std::thread::JoinHandle<usize>>,
    }

    impl AsyncPulvinarWorker {
        fn spawn(pulvinar: PulvinarSlots, init: PulvinarSnapshot) -> Self {
            let (mut writer, reader) = TripleBuffer::split(init);
            let shared_in = Arc::new((Mutex::new(None::<PulvinarSensoryInput>), Condvar::new()));
            let stop = Arc::new(AtomicBool::new(false));
            let s_in = Arc::clone(&shared_in);
            let st = Arc::clone(&stop);

            let handle = std::thread::Builder::new()
                .name("pulvinar-50hz".to_string())
                .spawn(move || {
                    let mut prev_slots: Option<[f32; PULVINAR_CANVAS_LEN]> = None;
                    let mut encoded = 0usize;
                    loop {
                        let req = {
                            let (lock, cv) = &*s_in;
                            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                            while guard.is_none() && !st.load(Ordering::Acquire) {
                                guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                            if st.load(Ordering::Acquire) && guard.is_none() {
                                break;
                            }
                            guard.take()
                        };
                        if let Some(inp) = req {
                            if inp.reset_carry {
                                prev_slots = None;
                            }
                            let out = pulvinar.encode_frame(
                                &inp.visor_rgb,
                                &inp.kin_32,
                                prev_slots.as_ref().map(|a| a.as_slice()),
                            );
                            prev_slots = Some(out.slots_8x384);
                            encoded += 1;
                            writer.publish(PulvinarSnapshot {
                                seq: inp.seq,
                                slots_8x384: out.slots_8x384,
                                scene_384: out.scene_384,
                            });
                        }
                    }
                    encoded
                })
                .expect("failed to spawn pulvinar-50hz worker");

            Self {
                shared_in,
                stop,
                reader,
                handle: Some(handle),
            }
        }

        fn submit(&self, inp: PulvinarSensoryInput) {
            let (lock, cv) = &*self.shared_in;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some(inp);
            cv.notify_one();
        }

        fn latest(&mut self) -> PulvinarSnapshot {
            *self.reader.read()
        }

        fn shutdown(mut self) -> usize {
            self.stop.store(true, Ordering::Release);
            self.shared_in.1.notify_all();
            self.handle.take().and_then(|h| h.join().ok()).unwrap_or(0)
        }
    }

    impl Drop for AsyncPulvinarWorker {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Release);
            self.shared_in.1.notify_all();
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    /// Map a `200 Hz` [`BodyToCortexSlot`] + live `z_glial` into the canonical `kin_32` layout
    /// shared across `PulvinarSlots`, `CerebellumMeanFlow`, and `PurkinjeWorldModel`:
    /// - `0..8`:   8-DoF joint `qpos` (`neck_p, neck_y, hip_l, knee_l, ankle_l, hip_r, knee_r, ankle_r`)
    /// - `8..16`:  8-DoF joint `qvel`
    /// - `16..18`: `touch_l, touch_r` (`somatic_64[0..2]`)
    /// - `18..24`: `imu_acc[0..3], imu_gyro[0..3]` (`somatic_64[2..8]`)
    /// - `24..28`: leg actuator torques (`actuator_force[2..6]`)
    /// - `28`:     `motor_temp_c` (`somatic_64[8]`)
    /// - `29`:     `bus_voltage_v` (`somatic_64[9]`)
    /// - `30`:     `torso_tilt_rad` (`somatic_64[10]`)
    /// - `31`:     `live_z_glial`
    #[inline]
    pub fn extract_bdx_kin_32(body: &BodyToCortexSlot, live_z_glial: f32) -> [f32; 32] {
        let mut k = [0.0f32; 32];
        k[0..8].copy_from_slice(&body.qpos[0..8]);
        k[8..16].copy_from_slice(&body.qvel[0..8]);
        k[16] = body.somatic_64[0]; // touch_l
        k[17] = body.somatic_64[1]; // touch_r
        k[18..24].copy_from_slice(&body.somatic_64[2..8]); // imu_acc_xyz + imu_gyro_xyz
        k[24..28].copy_from_slice(&body.actuator_force[2..6]);
        k[28] = body.somatic_64[8]; // motor_temp_c
        k[29] = body.somatic_64[9]; // bus_voltage_v
        k[30] = body.somatic_64[10]; // torso_tilt_rad
        k[31] = live_z_glial;
        k
    }

    /// Fuse rolled-out `Purkinje-WM` action-outcome Hub vector `pred_hub_384` with `Pulvinar`
    /// `scene_384` into a unit-L2 **Visual-Motor Action-Outcome Key** (`0` heap allocs) for
    /// `HotHazardSlab::probe_reflex` and dendritic Layer-5 BTSP eligibility-trace storage!
    #[inline]
    pub fn fuse_visual_motor_hazard_key(
        pred_hub_384: &[f32; PURKINJE_DIM],
        scene_384: &[f32; PURKINJE_DIM],
    ) -> [f32; PURKINJE_DIM] {
        let mut key = [0.0f32; PURKINJE_DIM];
        let mut sq = 0.0f32;
        for d in 0..PURKINJE_DIM {
            let v = 0.65 * pred_hub_384[d] + 0.35 * scene_384[d];
            key[d] = v;
            sq += v * v;
        }
        let inv = 1.0 / (sq + 1e-12).sqrt();
        for v in &mut key {
            *v *= inv;
        }
        key
    }

    /// Project `cls_256` to `384d` unit-L2 Hub using `StiefelBridge` (`0` heap allocs) or
    /// zero-padded unit-L2 fallback when no external `CJEP` file is configured.
    fn project_soma_256_to_384(
        cls_256: &[f32],
        bridge_opt: Option<&StiefelBridge>,
        out_384: &mut [f32; PURKINJE_DIM],
    ) {
        if let Some(sb) =
            bridge_opt.filter(|b| b.in_dim == cls_256.len() && b.out_dim == PURKINJE_DIM)
        {
            let centered = sb.is_centered();
            let mut sq = 0.0f32;
            for (o, dst) in out_384.iter_mut().enumerate() {
                let row = &sb.q_matrix[o * sb.in_dim..(o + 1) * sb.in_dim];
                let mut sum = if centered { sb.mean_out[o] } else { 0.0 };
                if centered {
                    for c in 0..sb.in_dim {
                        sum += row[c] * (cls_256[c] - sb.mean_in[c]);
                    }
                } else {
                    for c in 0..sb.in_dim {
                        sum += row[c] * cls_256[c];
                    }
                }
                *dst = sum;
                sq += sum * sum;
            }
            let inv = 1.0 / (sq + 1e-12).sqrt();
            for v in out_384.iter_mut() {
                *v *= inv;
            }
        } else {
            out_384.fill(0.0);
            let n = cls_256.len().min(PURKINJE_DIM);
            out_384[..n].copy_from_slice(&cls_256[..n]);
            let sq: f32 = out_384.iter().map(|v| v * v).sum();
            let inv = 1.0 / (sq + 1e-12).sqrt();
            for v in out_384.iter_mut() {
                *v *= inv;
            }
        }
    }

    /// Real-time stateful sub-cortical robotics engine (`Pulvinar + Cerebellum-MF + Purkinje-WM + mts-spinor`).
    pub struct SubcorticalRoboticsEngine {
        node_id: String,
        pulvinar: PulvinarSlots,
        cerebellum: CerebellumMeanFlow,
        purkinje: PurkinjeWorldModel,
        mts_spinor: MtsSpinorEncoder,
        soma_bridge: Option<StiefelBridge>,
        spinor_state: MtsSpinorState,
        nom_hub_384: Option<[f32; PURKINJE_DIM]>,
        prev_slots_sync: Option<[f32; PULVINAR_CANVAS_LEN]>,
        cached_pulvinar: PulvinarSnapshot,
        prev_ctrl_8: Option<[f32; CEREBELLUM_DOF]>,
        goal_384: [f32; PURKINJE_DIM],
        eligibility_ring: [([f32; PURKINJE_DIM], f64, bool); ELIGIBILITY_RING_CAP],
        eligibility_head: usize,
        eligibility_len: usize,
        btsp_fired_this_episode: bool,
        last_sim_time_s: f64,
        btsp_lookback_ticks: usize,
        enable_btsp_wal_write: bool,
    }

    #[derive(Debug, Clone)]
    pub struct SubcorticalStepOutcome {
        pub decision: PurkinjeDecision,
        pub live_z_glial: f32,
        pub d_cos_hub: f32,
        pub verdict: TwoKeyBtspVerdict,
        pub btsp_spike_vec: Option<[f32; PURKINJE_DIM]>,
    }

    impl SubcorticalRoboticsEngine {
        pub fn load(cfg: &SpinalMpcConfig, initial_goal_384: [f32; PURKINJE_DIM]) -> Result<Self> {
            let pulv_path = discover_local_robotics_v1_4_organ(
                cfg.pulvinar_path.as_deref(),
                "CEREBRO_PULVINAR_PATH",
                PULVINAR_SLOTS_Q8_FILE,
            )?;
            let pulvinar = match pulv_path.as_ref().filter(|p| p.is_file()) {
                Some(p) => {
                    let w = MmapWeights::open(p)
                        .with_context(|| format!("opening Pulvinar {}", p.display()))?;
                    let pc = PulvinarConfig::from_weights_metadata(&w).unwrap_or_default();
                    PulvinarSlots::new(w, pc)?
                }
                None => PulvinarSlots::deterministic_default(PulvinarConfig::default())?,
            };

            let cereb_path = discover_local_robotics_v1_4_organ(
                cfg.cerebellum_path.as_deref(),
                "CEREBRO_CEREBELLUM_MF_PATH",
                CEREBELLUM_MF_Q8_FILE,
            )?;
            let cerebellum = match cereb_path.as_ref().filter(|p| p.is_file()) {
                Some(p) => {
                    let w = MmapWeights::open(p)
                        .with_context(|| format!("opening Cerebellum-MF {}", p.display()))?;
                    let cc = CerebellumConfig::from_weights_metadata(&w).unwrap_or_default();
                    CerebellumMeanFlow::new(w, cc)?
                }
                None => CerebellumMeanFlow::deterministic_default(CerebellumConfig::default())?,
            };

            let purk_path = discover_local_robotics_v1_4_organ(
                cfg.purkinje_path.as_deref(),
                "CEREBRO_PURKINJE_WM_PATH",
                PURKINJE_WM_Q8_FILE,
            )?;
            let purkinje = match purk_path.as_ref().filter(|p| p.is_file()) {
                Some(p) => {
                    let w = MmapWeights::open(p)
                        .with_context(|| format!("opening Purkinje-WM {}", p.display()))?;
                    let mut pkc = PurkinjeConfig::from_weights_metadata(&w).unwrap_or_default();
                    if let Some(nt) = cfg.purkinje_think_ticks {
                        pkc.n_think_ticks = nt.clamp(1, 6);
                    }
                    PurkinjeWorldModel::new(w, pkc)?
                }
                None => {
                    let mut pkc = PurkinjeConfig::default();
                    if let Some(nt) = cfg.purkinje_think_ticks {
                        pkc.n_think_ticks = nt.clamp(1, 6);
                    }
                    PurkinjeWorldModel::deterministic_default(pkc)?
                }
            };

            let default_mts = model_cache_root()
                .join("mts-spinor-v1")
                .join("model.q8.safetensors");
            let mts_path = cfg
                .mts_spinor_path
                .clone()
                .or_else(|| default_mts.is_file().then_some(default_mts))
                .or_else(|| {
                    discover_local_robotics_v1_4_organ(
                        None,
                        "CEREBRO_MTS_SPINOR_PATH",
                        MTS_SPINOR_V1_2_Q8_FILE,
                    )
                    .ok()
                    .flatten()
                });
            let mts_spinor = match mts_path.as_ref().filter(|p| p.is_file()) {
                Some(p) => {
                    let w = MmapWeights::open(p)
                        .with_context(|| format!("opening mts-spinor {}", p.display()))?;
                    let mc = MtsSpinorConfig::from_weights_metadata(&w).unwrap_or_default();
                    MtsSpinorEncoder::new(w, mc)?
                }
                None => MtsSpinorEncoder::deterministic_default(MtsSpinorConfig::default())?,
            };

            let bridge_path = discover_local_stiefel_bridge(
                cfg.soma_bridge_path.as_deref(),
                "Q_soma_jepa_256_to_bge_small_384.cjep",
            );
            let soma_bridge = match bridge_path.as_ref().filter(|p| p.is_file()) {
                Some(p) => {
                    let bytes = std::fs::read(p)
                        .with_context(|| format!("reading soma bridge {}", p.display()))?;
                    StiefelBridge::from_cjep_bytes(&bytes).ok()
                }
                None => None,
            };

            Ok(Self {
                node_id: cfg.node_id.clone(),
                pulvinar,
                cerebellum,
                purkinje,
                mts_spinor,
                soma_bridge,
                spinor_state: MtsSpinorState::new(),
                nom_hub_384: None,
                prev_slots_sync: None,
                cached_pulvinar: PulvinarSnapshot::default(),
                prev_ctrl_8: None,
                goal_384: initial_goal_384,
                eligibility_ring: [([0.0f32; PURKINJE_DIM], 0.0, false); ELIGIBILITY_RING_CAP],
                eligibility_head: 0,
                eligibility_len: 0,
                btsp_fired_this_episode: false,
                last_sim_time_s: -1.0,
                btsp_lookback_ticks: cfg
                    .btsp_eligibility_lookback_ticks
                    .clamp(1, ELIGIBILITY_RING_CAP - 1),
                enable_btsp_wal_write: cfg.enable_btsp_wal_write,
            })
        }

        pub fn reset_episode(&mut self) {
            self.spinor_state = MtsSpinorState::new();
            self.nom_hub_384 = None;
            self.prev_slots_sync = None;
            self.prev_ctrl_8 = None;
            self.eligibility_ring = [([0.0f32; PURKINJE_DIM], 0.0, false); ELIGIBILITY_RING_CAP];
            self.eligibility_head = 0;
            self.eligibility_len = 0;
            self.btsp_fired_this_episode = false;
            self.last_sim_time_s = -1.0;
        }

        #[inline]
        pub fn set_goal_384(&mut self, goal_384: [f32; PURKINJE_DIM]) {
            self.goal_384 = goal_384;
        }

        /// Synchronous single-thread step (used in hermetic tests and initial frame prime).
        pub fn step_body_sync(
            &mut self,
            cortex: &CerebroCortex,
            body: &BodyToCortexSlot,
            refresh_pulvinar: bool,
        ) -> SubcorticalStepOutcome {
            if self.last_sim_time_s >= 0.0 && body.sim_time_s + 1e-6 < self.last_sim_time_s {
                self.reset_episode();
            }
            self.last_sim_time_s = body.sim_time_s;

            if refresh_pulvinar || self.prev_slots_sync.is_none() {
                let kin0 = extract_bdx_kin_32(body, 0.0);
                let p_out = self.pulvinar.encode_frame(
                    &body.visor_rgb_32x32,
                    &kin0,
                    self.prev_slots_sync.as_ref().map(|a| a.as_slice()),
                );
                self.prev_slots_sync = Some(p_out.slots_8x384);
                self.cached_pulvinar = PulvinarSnapshot {
                    seq: self.cached_pulvinar.seq + 1,
                    slots_8x384: p_out.slots_8x384,
                    scene_384: p_out.scene_384,
                };
            }
            let snap = self.cached_pulvinar;
            self.step_motor_with_pulvinar(cortex, body, &snap)
        }

        fn step_motor_with_pulvinar(
            &mut self,
            cortex: &CerebroCortex,
            body: &BodyToCortexSlot,
            pulv: &PulvinarSnapshot,
        ) -> SubcorticalStepOutcome {
            // 1. Streaming `mts-spinor-v1` somatic tick (`~75 µs`) + `Q_soma` `384d` Hub projection!
            let mut present = [false; MTS_SPINOR_F_MAX];
            let mask = if body.presence_mask != 0 {
                body.presence_mask
            } else {
                0xFFFF
            };
            for (f, p) in present.iter_mut().enumerate() {
                *p = ((mask >> f) & 1) != 0;
            }
            let tick =
                self.mts_spinor
                    .tick_somatic(&mut self.spinor_state, &body.somatic_64, &present);

            let mut soma_384 = [0.0f32; PURKINJE_DIM];
            project_soma_256_to_384(&tick.cls_256, self.soma_bridge.as_ref(), &mut soma_384);

            let d_cos_hub = match self.nom_hub_384 {
                Some(ref nh) => {
                    let dot: f32 = soma_384.iter().zip(nh.iter()).map(|(a, b)| a * b).sum();
                    (1.0 - dot).max(0.0)
                }
                None => 0.0,
            };
            let warmed =
                (self.spinor_state.nominal_count as usize) >= self.mts_spinor.config().warmup_ticks;
            let torso_tilt_rad = body.somatic_64[10].abs();
            // Combine `mts-spinor` Glial Tension with direct physical IMU/slip surprise (`somatic_64[11]`)
            let phys_shock_z = body.somatic_64[11].max(0.0);
            let live_z_glial = tick.z_glial.max(phys_shock_z);

            let mut verdict = if warmed {
                classify_two_key_btsp(1.0 - d_cos_hub, live_z_glial)
            } else {
                TwoKeyBtspVerdict::Nominal
            };
            // Physical slip/shove plateau potential triggers acute BTSP even during early stride ticks
            if live_z_glial >= 3.2 && torso_tilt_rad >= 0.30 {
                verdict = TwoKeyBtspVerdict::AcuteBtsp;
            }

            if verdict == TwoKeyBtspVerdict::Nominal && torso_tilt_rad < 0.22 {
                self.nom_hub_384 = Some(match self.nom_hub_384.take() {
                    None => soma_384,
                    Some(mut prev) => {
                        let a = 0.05f32;
                        let mut sq = 0.0f32;
                        for (p, &c) in prev.iter_mut().zip(soma_384.iter()) {
                            *p = (1.0 - a) * (*p) + a * c;
                            sq += (*p) * (*p);
                        }
                        let inv = 1.0 / (sq + 1e-12).sqrt();
                        for p in &mut prev {
                            *p *= inv;
                        }
                        prev
                    }
                });
            }

            let kin_32 = extract_bdx_kin_32(body, live_z_glial);

            // 2. `Cerebellum-MF` (`NFE = 1`, `~632 µs`): propose $K = 8$ 16-tick 8-DoF trajectories!
            let proposals = self.cerebellum.propose_actions_nfe1(
                &self.goal_384,
                &soma_384,
                &kin_32,
                &pulv.scene_384,
            );

            // 3. `Purkinje-WM` (`[128, 384]`, `~1.81 ms`) + `HotHazardSlab::probe_reflex` (`3.73 µs`)!
            let slab = cortex.spinal.hot_slab();
            let scene_ref = &pulv.scene_384;
            let decision = self.purkinje.evaluate_candidates_and_arbitrate(
                &pulv.slots_8x384,
                &kin_32,
                live_z_glial,
                &self.goal_384,
                &proposals.candidates_8x128,
                self.prev_ctrl_8.as_ref(),
                |pred_hub| {
                    let key = fuse_visual_motor_hazard_key(pred_hub, scene_ref);
                    slab.probe_reflex(&key).top_hazard_cos
                },
            );
            self.prev_ctrl_8 = Some(decision.immediate_cmd_8);

            // 4. Compute Branch-0 Visual-Motor Eligibility Trace & Check Dendritic Layer-5 BTSP Plateau!
            let b0_key = fuse_visual_motor_hazard_key(&decision.branch0_pred_hub_384, scene_ref);

            let mut btsp_spike_vec = None;
            if self.enable_btsp_wal_write
                && verdict == TwoKeyBtspVerdict::AcuteBtsp
                && !self.btsp_fired_this_episode
            {
                self.btsp_fired_this_episode = true;
                // Dendritic eligibility-trace credit assignment (`Bittner et al., Science 2017`):
                // credit the pre-contact visual-motor representation `~100–160 ms` earlier that led into the shock!
                let spike_vec = if self.eligibility_len > 0 {
                    let back = self.btsp_lookback_ticks.min(self.eligibility_len);
                    let idx = (self.eligibility_head + ELIGIBILITY_RING_CAP - back)
                        % ELIGIBILITY_RING_CAP;
                    if self.eligibility_ring[idx].2 {
                        self.eligibility_ring[idx].0
                    } else {
                        b0_key
                    }
                } else {
                    b0_key
                };

                let (nid, nlen) = SpinalWalEvent::encode_node_id(&self.node_id);
                let _ = cortex
                    .spinal
                    .enqueue_wal_event(SpinalWalEvent::SomaticBtspSpike {
                        node_id: nid,
                        node_id_len: nlen,
                        vec_384: spike_vec,
                        z_glial: live_z_glial,
                        d_cos: d_cos_hub,
                        channels: kin_32,
                        ts_ns: now_unix_ns(),
                    });
                btsp_spike_vec = Some(spike_vec);
            } else if torso_tilt_rad < 0.25 && live_z_glial < 2.6 {
                // Record pre-fault visual-motor branch-0 prediction into dendritic eligibility ring
                self.eligibility_ring[self.eligibility_head] = (b0_key, body.sim_time_s, true);
                self.eligibility_head = (self.eligibility_head + 1) % ELIGIBILITY_RING_CAP;
                self.eligibility_len = (self.eligibility_len + 1).min(ELIGIBILITY_RING_CAP);
            }

            SubcorticalStepOutcome {
                decision,
                live_z_glial,
                d_cos_hub,
                verdict,
                btsp_spike_vec,
            }
        }
    }

    /// Resolve a `384d` Platonic Goal vector from natural-language text via `CerebroCortex`'s
    /// active text embedder (falling back to deterministic hash-seeded unit vector in FTS-only mode).
    pub async fn resolve_goal_384(
        cortex: &CerebroCortex,
        goal_text: Option<&str>,
    ) -> [f32; PURKINJE_DIM] {
        let prompt = goal_text
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("walk forward steadily toward target beacon");
        let maybe_vec = cortex.storage.read().await.vector.embed_text(prompt).await;
        if let Some(v) = maybe_vec.filter(|v| v.len() >= PURKINJE_DIM) {
            let mut out = [0.0f32; PURKINJE_DIM];
            out.copy_from_slice(&v[..PURKINJE_DIM]);
            let sq: f32 = out.iter().map(|x| x * x).sum();
            let inv = 1.0 / (sq + 1e-12).sqrt();
            for x in &mut out {
                *x *= inv;
            }
            return out;
        }
        deterministic_goal_from_text(prompt)
    }

    fn deterministic_goal_from_text(text: &str) -> [f32; PURKINJE_DIM] {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        for &b in text.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01B3);
        }
        let mut out = [0.0f32; PURKINJE_DIM];
        let mut st = h | 1;
        let mut sq = 0.0f32;
        for v in &mut out {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            let u = (st.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32);
            *v = u * 2.0 - 1.0;
            sq += (*v) * (*v);
        }
        let inv = 1.0 / (sq + 1e-12).sqrt();
        for v in &mut out {
            *v *= inv;
        }
        out
    }

    /// Run the live `/dev/shm` [`SpinalShm`] closed-loop sub-cortical robotics daemon (`100 Hz` MPC +
    /// `50 Hz` async [`PulvinarSlots`] over [`TripleBuffer`] + SQLite BTSP `HotHazardSlab` sync).
    pub async fn run_spinal_mpc_loop(
        cortex: &CerebroCortex,
        cfg: &SpinalMpcConfig,
    ) -> Result<SpinalMpcRunReport> {
        let shm = cortex
            .spinal
            .attach_shm(&cfg.shm_path, 8, 32)
            .with_context(|| format!("attaching SpinalShm {}", cfg.shm_path.display()))?;

        let initial_goal = resolve_goal_384(cortex, cfg.goal_text.as_deref()).await;
        cortex.spinal.publish_goal(&initial_goal, 1.0);

        let initial_hazards = cortex.spinal.hot_slab().hazard_count();
        let mut resolved_cfg = cfg.clone();
        if resolved_cfg.pulvinar_path.is_none() {
            resolved_cfg.pulvinar_path = resolve_or_fetch_robotics_v1_4_organ(
                None,
                "CEREBRO_PULVINAR_PATH",
                PULVINAR_SLOTS_Q8_FILE,
            )
            .await?;
        }
        if resolved_cfg.cerebellum_path.is_none() {
            resolved_cfg.cerebellum_path = resolve_or_fetch_robotics_v1_4_organ(
                None,
                "CEREBRO_CEREBELLUM_MF_PATH",
                CEREBELLUM_MF_Q8_FILE,
            )
            .await?;
        }
        if resolved_cfg.purkinje_path.is_none() {
            resolved_cfg.purkinje_path = resolve_or_fetch_robotics_v1_4_organ(
                None,
                "CEREBRO_PURKINJE_WM_PATH",
                PURKINJE_WM_Q8_FILE,
            )
            .await?;
        }
        let mut engine = SubcorticalRoboticsEngine::load(&resolved_cfg, initial_goal)?;

        // Prime initial `Pulvinar` worker on its dedicated 50 Hz sensory thread (`TripleBuffer`)
        let pulv_clone = engine.pulvinar.clone();
        let mut pulv_worker = AsyncPulvinarWorker::spawn(pulv_clone, PulvinarSnapshot::default());

        let min_period =
            Duration::from_micros((1_000_000u64 / (cfg.target_hz.max(10) as u64)).max(500));
        let idle_limit = Duration::from_millis(cfg.idle_timeout_ms.max(100));
        let stride = cfg.pulvinar_stride.max(1);

        let mut last_body_seq = 0u64;
        let mut last_activity = Instant::now();
        let mut ticks_executed = 0usize;
        let mut episodes_seen = 0usize;
        let mut hazard_veto_ticks = 0usize;
        let mut btsp_spikes_fired = 0usize;
        let mut veto_counter = 0u32;
        let mut tick_latencies_us: Vec<f64> = Vec::with_capacity(cfg.max_ticks.unwrap_or(4096));
        let mut ipc_us_accum = 0.0f64;

        loop {
            if let Some(max_t) = cfg.max_ticks {
                if ticks_executed >= max_t {
                    break;
                }
            }
            if ticks_executed > 0 && last_activity.elapsed() >= idle_limit {
                break;
            }
            // Also allow initial startup wait up to `3 * idle_limit` for MuJoCo process attachment
            if ticks_executed == 0 && last_activity.elapsed() >= idle_limit * 3 {
                break;
            }

            let cur_seq = shm.body_seq();
            if cur_seq == 0 || (cur_seq & 1) != 0 || cur_seq == last_body_seq {
                std::thread::sleep(Duration::from_micros(40));
                continue;
            }

            let t_ipc0 = Instant::now();
            let Some((seq, body)) = shm.read_body_spin(32) else {
                continue;
            };
            let ipc_read_us = t_ipc0.elapsed().as_secs_f64() * 1e6;
            last_body_seq = seq;
            last_activity = Instant::now();

            // Detect episode boundary (`sim_time_s` rewind) outside per-tick motor timer
            // so SQLite WAL flushes between episodes do not pollute steady-state MPC tick latency!
            let is_new_episode =
                engine.last_sim_time_s < 0.0 || body.sim_time_s + 1e-6 < engine.last_sim_time_s;
            if is_new_episode {
                if engine.last_sim_time_s >= 0.0 {
                    let _ = cortex.spinal.flush_wal(&cortex.storage).await;
                }
                engine.reset_episode();
                episodes_seen += 1;
            }
            engine.last_sim_time_s = body.sim_time_s;

            let t_tick0 = Instant::now();

            // Check if external harness updated `CortexToBodySlot.goal_vec_384` dynamically (`SPINAL_FLAG_GOAL_VALID`)
            if (shm.flags() & SPINAL_FLAG_GOAL_VALID) != 0 {
                if let Some((_, cslot_in)) = shm.read_cortex_spin(8) {
                    let norm_sq: f32 = cslot_in.goal_vec_384.iter().map(|v| v * v).sum();
                    if norm_sq > 0.25 {
                        engine.set_goal_384(cslot_in.goal_vec_384);
                    }
                }
            }

            let pulv_snap = if is_new_episode && ticks_executed == 0 {
                // First-boot prime on episode 0; subsequent ticks read wait-free `TripleBuffer` (`~4 ns`)!
                let kin0 = extract_bdx_kin_32(&body, 0.0);
                let out0 = engine
                    .pulvinar
                    .encode_frame(&body.visor_rgb_32x32, &kin0, None);
                let snap0 = PulvinarSnapshot {
                    seq,
                    slots_8x384: out0.slots_8x384,
                    scene_384: out0.scene_384,
                };
                pulv_worker.submit(PulvinarSensoryInput {
                    seq,
                    reset_carry: true,
                    visor_rgb: body.visor_rgb_32x32,
                    kin_32: kin0,
                });
                snap0
            } else {
                if is_new_episode || ticks_executed.is_multiple_of(stride) {
                    pulv_worker.submit(PulvinarSensoryInput {
                        seq,
                        reset_carry: is_new_episode,
                        visor_rgb: body.visor_rgb_32x32,
                        kin_32: extract_bdx_kin_32(&body, 0.0),
                    });
                }
                pulv_worker.latest()
            };

            let step_out = engine.step_motor_with_pulvinar(cortex, &body, &pulv_snap);
            let dec = &step_out.decision;

            if dec.hazard_veto {
                hazard_veto_ticks += 1;
                veto_counter = veto_counter.saturating_add(1);
            }

            // Pack `[16, 8]` selected action chunk into `CortexToBodySlot.action_horizon` (`[[f32; 16]; 16]`)
            let mut action_horizon = [[0.0f32; 16]; 16];
            action_horizon[0][..CEREBELLUM_DOF].copy_from_slice(&dec.immediate_cmd_8);
            for h in 1..CEREBELLUM_HORIZON {
                action_horizon[h][..CEREBELLUM_DOF].copy_from_slice(
                    &dec.selected_chunk_128[h * CEREBELLUM_DOF..(h + 1) * CEREBELLUM_DOF],
                );
            }
            let sel_br = &dec.branches[dec.selected_branch_k];
            let pred_z_max = sel_br.pred_z_glial_3[0]
                .max(sel_br.pred_z_glial_3[1])
                .max(sel_br.pred_z_glial_3[2]);

            let cslot = CortexToBodySlot {
                cmd_time_s: body.sim_time_s,
                action_horizon,
                stiffness_scale: dec.stiffness_scale,
                z_glial: step_out.live_z_glial,
                predicted_z_glial: pred_z_max,
                top_hazard_cos: dec.branches[0].top_hazard_cos,
                selected_branch_k: dec.selected_branch_k as u32,
                veto_count: veto_counter,
                goal_vec_384: engine.goal_384,
                _pad: [0u8; 32],
            };

            let t_ipc1 = Instant::now();
            shm.write_cortex(&cslot);
            let mut cur_flags = shm.flags() & SPINAL_FLAG_GOAL_VALID;
            if dec.hazard_veto {
                cur_flags |= SPINAL_FLAG_ESTOP_OR_VETO;
            }
            if engine.btsp_fired_this_episode {
                cur_flags |= SPINAL_FLAG_BTSP_FIRED;
            }
            shm.set_flags(cur_flags);
            let ipc_write_us = t_ipc1.elapsed().as_secs_f64() * 1e6;

            let tick_us = t_tick0.elapsed().as_secs_f64() * 1e6;
            tick_latencies_us.push(tick_us);
            ipc_us_accum += ipc_read_us + ipc_write_us;
            ticks_executed += 1;

            // Persist any newly fired BTSP spike immediately off the seqlock write path so
            // `HotHazardSlab` is hot before Episode 2!
            if step_out.btsp_spike_vec.is_some() {
                btsp_spikes_fired += 1;
                let _ = cortex.spinal.flush_wal(&cortex.storage).await;
            }
            let _ = min_period;
        }

        let _ = cortex.spinal.flush_wal(&cortex.storage).await;
        let pulvinar_frames_encoded = pulv_worker.shutdown();
        let final_hazards = cortex.spinal.hot_slab().hazard_count();

        tick_latencies_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let pct = |q: f64| -> f64 {
            if tick_latencies_us.is_empty() {
                0.0
            } else {
                let idx = (((tick_latencies_us.len() - 1) as f64) * q).round() as usize;
                tick_latencies_us[idx.min(tick_latencies_us.len() - 1)]
            }
        };
        let mean_us = if tick_latencies_us.is_empty() {
            0.0
        } else {
            tick_latencies_us.iter().sum::<f64>() / (tick_latencies_us.len() as f64)
        };
        let ipc_mean = if ticks_executed == 0 {
            0.0
        } else {
            ipc_us_accum / (ticks_executed as f64)
        };

        Ok(SpinalMpcRunReport {
            node_id: cfg.node_id.clone(),
            shm_path: cfg.shm_path.display().to_string(),
            ticks_executed,
            episodes_seen,
            pulvinar_frames_encoded,
            hazard_veto_ticks,
            btsp_spikes_fired,
            hot_slab_hazards_initial: initial_hazards,
            hot_slab_hazards_final: final_hazards,
            tick_latency_p50_us: pct(0.50),
            tick_latency_p95_us: pct(0.95),
            tick_latency_p99_us: pct(0.99),
            tick_latency_mean_us: mean_us,
            shm_ipc_mean_us: ipc_mean,
        })
    }

    /// Pure-Rust zero-drift feature baker for `Cerebellum-MF` & `Purkinje-WM` training shards!
    ///
    /// Reads raw MuJoCo counterfactual transitions (`raw_shard`) + trained `pulvinar_q8`
    /// (`PulvinarSlots`) + `mts-spinor-v1` + `Q_soma` + `BgeSmallEncoder` goal prompts and writes:
    /// - `out_cerebellum` (`goal_384`, `soma_384`, `kin_32`, `scene_384`, `action_16x8`, `advantage`)
    /// - `out_purkinje` (`pulvinar_8x384`, `kin_32`, `live_z_glial`, `goal_384`, `action_128`, `target_risk_4`, `target_z_glial_3`, `target_hub_384`).
    pub async fn bake_robotics_organ_shards(
        cortex: &CerebroCortex,
        raw_shard: &Path,
        pulvinar_q8: &Path,
        mts_spinor_q8: Option<&Path>,
        soma_bridge_cjep: Option<&Path>,
        out_cerebellum: &Path,
        out_purkinje: &Path,
    ) -> Result<serde_json::Value> {
        let w_pulv = MmapWeights::open(pulvinar_q8)
            .with_context(|| format!("opening Pulvinar {}", pulvinar_q8.display()))?;
        let pc = PulvinarConfig::from_weights_metadata(&w_pulv).unwrap_or_default();
        let pulvinar = PulvinarSlots::new(w_pulv, pc)?;

        let default_mts = model_cache_root()
            .join("mts-spinor-v1")
            .join("model.q8.safetensors");
        let mp = mts_spinor_q8
            .map(Path::to_path_buf)
            .or_else(|| default_mts.is_file().then_some(default_mts));
        let mts_spinor = match mp.as_ref().filter(|p| p.is_file()) {
            Some(p) => {
                let w = MmapWeights::open(p)?;
                let mc = MtsSpinorConfig::from_weights_metadata(&w).unwrap_or_default();
                MtsSpinorEncoder::new(w, mc)?
            }
            None => MtsSpinorEncoder::deterministic_default(MtsSpinorConfig::default())?,
        };

        let default_bridge = model_cache_root()
            .join("stiefel-bridges")
            .join("Q_soma_jepa_256_to_bge_small_384.cjep");
        let bp = soma_bridge_cjep
            .map(Path::to_path_buf)
            .or_else(|| default_bridge.is_file().then_some(default_bridge));
        let soma_bridge = bp
            .as_ref()
            .filter(|p| p.is_file())
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|b| StiefelBridge::from_cjep_bytes(&b).ok());

        // Pre-embed canonical goal bank (`0 = forward beacon`, `1 = left beacon`, `2 = right beacon`)
        let goals = [
            resolve_goal_384(cortex, Some("walk forward steadily toward target beacon")).await,
            resolve_goal_384(cortex, Some("turn left and walk toward left beacon")).await,
            resolve_goal_384(cortex, Some("turn right and walk toward right beacon")).await,
        ];

        let raw_bytes = std::fs::read(raw_shard)
            .with_context(|| format!("reading raw robotics shard {}", raw_shard.display()))?;
        let parsed = parse_raw_safetensors(&raw_bytes)?;

        let (visor_shape, visor_data) = parsed.tensor("visor_rgb")?;
        let (_, visor_end_data) = parsed.tensor("visor_rgb_end")?;
        let (_, soma64_data) = parsed.tensor("somatic_64")?;
        let (_, kin32_data) = parsed.tensor("kin_32")?;
        let (_, act_data) = parsed.tensor("action_128")?;
        let (_, adv_data) = parsed.tensor("advantage")?;
        let (_, goal_id_data) = parsed.tensor("goal_id")?;
        let (_, risk4_data) = parsed.tensor("target_risk_4")?;
        let (_, zglial3_data) = parsed.tensor("target_z_glial_3")?;

        let n = *visor_shape.first().unwrap_or(&0);
        let mut present = [false; MTS_SPINOR_F_MAX];
        for p in present.iter_mut().take(16) {
            *p = true;
        }

        let read_f32_slice = |raw: &[u8], row: usize, dim: usize, dst: &mut [f32]| {
            for (d, ch) in raw[row * dim * 4..(row + 1) * dim * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                dst[d] = f32::from_le_bytes(*ch);
            }
        };

        let mut c_goal = Vec::with_capacity(n * PURKINJE_DIM);
        let mut c_soma = Vec::with_capacity(n * PURKINJE_DIM);
        let mut c_kin = Vec::with_capacity(n * 32);
        let mut c_scene = Vec::with_capacity(n * PURKINJE_DIM);
        let mut c_act = Vec::with_capacity(n * CEREBELLUM_ACT_DIM);
        let mut c_adv = Vec::with_capacity(n);

        let mut p_pulv = Vec::with_capacity(n * PULVINAR_CANVAS_LEN);
        let mut p_zlive = Vec::with_capacity(n);
        let mut p_risk = Vec::with_capacity(n * 4);
        let mut p_zglial = Vec::with_capacity(n * 3);
        let mut p_hub = Vec::with_capacity(n * PURKINJE_DIM);

        let mut spin_state = MtsSpinorState::new();
        for i in 0..n {
            if i.is_multiple_of(16) {
                spin_state = MtsSpinorState::new();
            }
            let mut visor = [0u8; PULVINAR_VISOR_BYTES];
            visor.copy_from_slice(
                &visor_data[i * PULVINAR_VISOR_BYTES..(i + 1) * PULVINAR_VISOR_BYTES],
            );
            let mut visor_end = [0u8; PULVINAR_VISOR_BYTES];
            visor_end.copy_from_slice(
                &visor_end_data[i * PULVINAR_VISOR_BYTES..(i + 1) * PULVINAR_VISOR_BYTES],
            );

            let mut soma64 = [0.0f32; 64];
            let mut kin32 = [0.0f32; 32];
            let mut act128 = [0.0f32; CEREBELLUM_ACT_DIM];
            let mut adv1 = [0.0f32; 1];
            let mut gid1 = [0.0f32; 1];
            let mut risk4 = [0.0f32; 4];
            let mut zg3 = [0.0f32; 3];

            read_f32_slice(soma64_data, i, 64, &mut soma64);
            read_f32_slice(kin32_data, i, 32, &mut kin32);
            read_f32_slice(act_data, i, CEREBELLUM_ACT_DIM, &mut act128);
            read_f32_slice(adv_data, i, 1, &mut adv1);
            read_f32_slice(goal_id_data, i, 1, &mut gid1);
            read_f32_slice(risk4_data, i, 4, &mut risk4);
            read_f32_slice(zglial3_data, i, 3, &mut zg3);

            let tick = mts_spinor.tick_somatic(&mut spin_state, &soma64, &present);
            let live_z = tick.z_glial.max(soma64[11].max(0.0));
            kin32[31] = live_z;

            let mut soma_384 = [0.0f32; PURKINJE_DIM];
            project_soma_256_to_384(&tick.cls_256, soma_bridge.as_ref(), &mut soma_384);

            let p_out = pulvinar.encode_frame(&visor, &kin32, None);
            let p_end = pulvinar.encode_frame(&visor_end, &kin32, Some(&p_out.slots_8x384));

            let gid = (gid1[0].round() as usize).min(2);
            let goal = goals[gid];

            // Target Hub for `Purkinje-WM`: goal-aligned + end-scene visual-semantic representation
            // when the candidate branch stabilizes (`risk4[0] < 0.5 && risk4[2] < 0.5`), else
            // antipodal/end-scene fault direction so counterfactual Hub alignment separates recovery vs fall!
            let safe = risk4[0] < 0.5 && risk4[2] < 0.5;
            let mut tgt_hub = [0.0f32; PURKINJE_DIM];
            let mut sq = 0.0f32;
            for d in 0..PURKINJE_DIM {
                let v = if safe {
                    0.70 * goal[d] + 0.30 * p_end.scene_384[d]
                } else {
                    -0.45 * goal[d] + 0.55 * p_end.scene_384[d]
                };
                tgt_hub[d] = v;
                sq += v * v;
            }
            let inv = 1.0 / (sq + 1e-12).sqrt();
            for v in &mut tgt_hub {
                *v *= inv;
            }

            c_goal.extend_from_slice(&goal);
            c_soma.extend_from_slice(&soma_384);
            c_kin.extend_from_slice(&kin32);
            c_scene.extend_from_slice(&p_out.scene_384);
            c_act.extend_from_slice(&act128);
            c_adv.push(adv1[0]);

            p_pulv.extend_from_slice(&p_out.slots_8x384);
            p_zlive.push(live_z);
            p_risk.extend_from_slice(&risk4);
            p_zglial.extend_from_slice(&zg3);
            p_hub.extend_from_slice(&tgt_hub);
        }

        write_f32_safetensors(
            out_cerebellum,
            &[
                ("goal_384", vec![n, PURKINJE_DIM], &c_goal),
                ("soma_384", vec![n, PURKINJE_DIM], &c_soma),
                ("kin_32", vec![n, 32], &c_kin),
                ("scene_384", vec![n, PURKINJE_DIM], &c_scene),
                ("action_16x8", vec![n, CEREBELLUM_ACT_DIM], &c_act),
                ("advantage", vec![n], &c_adv),
            ],
        )?;

        write_f32_safetensors(
            out_purkinje,
            &[
                ("pulvinar_8x384", vec![n, PULVINAR_CANVAS_LEN], &p_pulv),
                ("kin_32", vec![n, 32], &c_kin),
                ("live_z_glial", vec![n, 1], &p_zlive),
                ("goal_384", vec![n, PURKINJE_DIM], &c_goal),
                ("action_128", vec![n, CEREBELLUM_ACT_DIM], &c_act),
                ("target_risk_4", vec![n, 4], &p_risk),
                ("target_z_glial_3", vec![n, 3], &p_zglial),
                ("target_hub_384", vec![n, PURKINJE_DIM], &p_hub),
            ],
        )?;

        Ok(serde_json::json!({
            "rows_baked": n,
            "out_cerebellum": out_cerebellum.display().to_string(),
            "out_purkinje": out_purkinje.display().to_string(),
            "soma_bridge_loaded": soma_bridge.is_some(),
            "canonical_goals_3x384": [
                goals[0].as_slice(),
                goals[1].as_slice(),
                goals[2].as_slice(),
            ],
        }))
    }

    struct MinimalSafetensors<'a> {
        header: serde_json::Map<String, serde_json::Value>,
        payload: &'a [u8],
    }

    impl<'a> MinimalSafetensors<'a> {
        fn tensor(&self, name: &str) -> Result<(Vec<usize>, &'a [u8])> {
            let entry = self
                .header
                .get(name)
                .and_then(|v| v.as_object())
                .ok_or_else(|| anyhow::anyhow!("missing tensor `{name}` in safetensors"))?;
            let shape: Vec<usize> = entry
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| anyhow::anyhow!("missing shape on `{name}`"))?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as usize)
                .collect();
            let offs = entry
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| anyhow::anyhow!("missing data_offsets on `{name}`"))?;
            ensure!(offs.len() == 2, "invalid data_offsets on `{name}`");
            let s = offs[0].as_u64().unwrap_or(0) as usize;
            let e = offs[1].as_u64().unwrap_or(0) as usize;
            ensure!(
                s <= e && e <= self.payload.len(),
                "out-of-bounds tensor `{name}`"
            );
            Ok((shape, &self.payload[s..e]))
        }
    }

    fn parse_raw_safetensors(bytes: &[u8]) -> Result<MinimalSafetensors<'_>> {
        ensure!(bytes.len() >= 8, "safetensors file < 8 bytes");
        let hdr_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        ensure!(8 + hdr_len <= bytes.len(), "truncated safetensors header");
        let val: serde_json::Value = serde_json::from_slice(&bytes[8..8 + hdr_len])?;
        let header = val
            .as_object()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("safetensors header is not a JSON object"))?;
        Ok(MinimalSafetensors {
            header,
            payload: &bytes[8 + hdr_len..],
        })
    }

    fn write_f32_safetensors(path: &Path, tensors: &[(&str, Vec<usize>, &[f32])]) -> Result<()> {
        use std::io::Write;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut hdr = serde_json::Map::new();
        hdr.insert(
            "__metadata__".to_string(),
            serde_json::json!({ "format": "cerebro_robotics_v1" }),
        );
        let mut offset = 0usize;
        for (name, shape, vals) in tensors {
            let byte_len = vals.len() * 4;
            hdr.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [offset, offset + byte_len],
                }),
            );
            offset += byte_len;
        }
        let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
        let pad = (8 - (hdr_bytes.len() % 8)) % 8;
        hdr_bytes.resize(hdr_bytes.len() + pad, b' ');

        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        f.write_all(&hdr_bytes)?;
        for (_, _, vals) in tensors {
            for &v in *vals {
                f.write_all(&v.to_le_bytes())?;
            }
        }
        f.flush()?;
        Ok(())
    }

    #[inline]
    fn now_unix_ns() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::{config::Config, types::VisibilityScope};

        #[tokio::test]
        async fn m3_spinal_shm_closed_loop_and_trial1_btsp_eligibility_veto_roundtrip() {
            let dir = tempfile::tempdir().expect("tempdir");
            let shm_path = dir.path().join("m3_bdx_spinal.shm");
            let cortex = CerebroCortex::new(Config {
                db_path: dir.path().join("m3_robotics.db"),
                embed_model: String::new(),
                anthropic_key: None,
            })
            .await
            .expect("CerebroCortex::new");

            assert_eq!(cortex.spinal.hot_slab().hazard_count(), 0);

            let mpc_cfg = SpinalMpcConfig {
                node_id: "bdx-blue-01".to_string(),
                shm_path: shm_path.clone(),
                goal_text: Some("walk forward toward target beacon".to_string()),
                btsp_eligibility_lookback_ticks: 4,
                ..SpinalMpcConfig::default()
            };
            let goal = resolve_goal_384(&cortex, mpc_cfg.goal_text.as_deref()).await;
            let mut engine = SubcorticalRoboticsEngine::load(&mpc_cfg, goal).expect("load engine");

            // Create a distinctive crimson-patch `32x32` RGB visor frame
            let mut crimson_visor = [20u8; PULVINAR_VISOR_BYTES];
            for px in 0..(32 * 16) {
                let base = (16 * 32 + px) * 3;
                crimson_visor[base] = 235;
                crimson_visor[base + 1] = 28;
                crimson_visor[base + 2] = 36;
            }

            // Episode 1 (`HotHazardSlab` empty): 6 pre-contact approach ticks followed by acute slip/shove shock!
            let mut ep1_pre_veto = false;
            for t in 0..6 {
                let mut body = BodyToCortexSlot {
                    sim_time_s: (t as f64) * 0.01,
                    presence_mask: 0xFFFF,
                    visor_rgb_32x32: crimson_visor,
                    ..BodyToCortexSlot::default()
                };
                body.somatic_64[8] = 38.0; // temp
                body.somatic_64[9] = 24.1; // bus_v
                body.somatic_64[10] = 0.05; // nominal tilt
                let out = engine.step_body_sync(&cortex, &body, true);
                if out.decision.branches[0].top_hazard_cos >= 0.70 {
                    ep1_pre_veto = true;
                }
            }
            assert!(!ep1_pre_veto, "Episode 1 must have 0 HotHazardSlab hits");

            // Tick 6: steps onto crimson patch -> acute slip/shove shock (`z_glial = 5.4, tilt = 0.52 rad`)!
            let mut shock_body = BodyToCortexSlot {
                sim_time_s: 0.06,
                presence_mask: 0xFFFF,
                visor_rgb_32x32: crimson_visor,
                ..BodyToCortexSlot::default()
            };
            shock_body.somatic_64[10] = 0.52;
            shock_body.somatic_64[11] = 5.40;
            let shock_out = engine.step_body_sync(&cortex, &shock_body, true);
            assert_eq!(shock_out.verdict, TwoKeyBtspVerdict::AcuteBtsp);
            assert!(
                shock_out.btsp_spike_vec.is_some(),
                "AcuteBtsp must enqueue dendritic eligibility-trace SomaticBtspSpike"
            );

            // Drain SPSC WAL -> SQLite `memories` + `memories_ann` -> atomic `HotHazardSlab` refresh (`0` weight updates!)
            let drained = cortex
                .spinal
                .flush_wal(&cortex.storage)
                .await
                .expect("flush_wal");
            assert_eq!(drained, 1);
            assert_eq!(cortex.spinal.hot_slab().hazard_count(), 1);
            let stats = cortex
                .stats_with_telemetry(&VisibilityScope::global())
                .await
                .unwrap();
            assert_eq!(stats["spinal"]["btsp_spikes_persisted"], 1);

            // Episode 2 (`sim_time_s` rewinds to `0.0`, `0` neural weight updates!):
            // Verify pre-contact approach (`tilt = 0.05`, `z_glial = 0.0`) immediately hits `HotHazardSlab` (`> 0.90`)
            // and trips `HAZARD_VETO` BEFORE stepping onto the fault!
            let mut ep2_approach = BodyToCortexSlot {
                sim_time_s: 0.0,
                presence_mask: 0xFFFF,
                visor_rgb_32x32: crimson_visor,
                ..BodyToCortexSlot::default()
            };
            ep2_approach.somatic_64[8] = 38.0;
            ep2_approach.somatic_64[9] = 24.1;
            ep2_approach.somatic_64[10] = 0.05;
            let ep2_out = engine.step_body_sync(&cortex, &ep2_approach, true);
            assert!(
                ep2_out.decision.branches[0].top_hazard_cos > 0.90,
                "expected HotHazardSlab::probe_reflex pre-contact match > 0.90, got {}",
                ep2_out.decision.branches[0].top_hazard_cos
            );
            assert!(
                ep2_out.decision.hazard_veto,
                "Episode 2 must pre-emptively trip HAZARD_VETO before fault contact with 0 weight updates!"
            );

            // Also verify real `SpinalShm` `/dev/shm`-compatible seqlock loop execution (`max_ticks = 1`)
            let shm =
                cerebro_spinal::SpinalShm::create_or_open(&shm_path, 8, 32).expect("SpinalShm");
            ep2_approach.sim_time_s = 0.01;
            shm.write_body(&ep2_approach);
            let run_rep = run_spinal_mpc_loop(
                &cortex,
                &SpinalMpcConfig {
                    max_ticks: Some(1),
                    idle_timeout_ms: 200,
                    ..mpc_cfg
                },
            )
            .await
            .expect("run_spinal_mpc_loop");
            assert_eq!(run_rep.ticks_executed, 1);
            assert_eq!(run_rep.hazard_veto_ticks, 1);
            let (_, cslot) = shm.read_cortex_spin(16).expect("CortexToBodySlot written");
            assert!(cslot.top_hazard_cos > 0.90);
            assert_ne!(shm.flags() & SPINAL_FLAG_ESTOP_OR_VETO, 0);
        }
    }
}

#[cfg(feature = "embeddings")]
pub use imp::{
    bake_robotics_organ_shards, extract_bdx_kin_32, fuse_visual_motor_hazard_key, resolve_goal_384,
    run_spinal_mpc_loop, SubcorticalRoboticsEngine, SubcorticalStepOutcome,
};
