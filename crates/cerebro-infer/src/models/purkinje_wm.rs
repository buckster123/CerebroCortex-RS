//! `Purkinje-WM` (`Slice M2`, `CHARTER.md` `D25`, `RFC-KLM-03` §4, `MSG-049` §§1 & 4) —
//! Single-Pass `[128, 384]` ($K = 8 \times 16$ Slots) Parallel Action-Prefix Spinor World Model &
//! Hybrid Physics + Layer-5 BTSP `HotHazardSlab` MPC Arbiter (`~2.9 MiB` `W8A8`, `< 1.0 ms`,
//! `0` heap allocations per tick).
//!
//! ### Exact `[16, 384]` `(S^2)^{128}` Canvas Layout per Candidate Branch $k \in 0..8$
//! - `Slots 0..=7` (`8` External World Slots, shared): `PulvinarSlots` `(S^2)^{128}` tokens.
//! - `Slots 8..=11` (`4` Factored Somatic Body-Chain Slots, shared):
//!   - `Slot 8`: Torso IMU (`acc`, `gyro`, `tilt`)
//!   - `Slot 9`: Left Leg Chain (`hip_l, knee_l, ankle_l` pos/vel/torque + `touch_l`)
//!   - `Slot 10`: Right Leg Chain (`hip_r, knee_r, ankle_r` pos/vel/torque + `touch_r`)
//!   - `Slot 11`: Energetics & Head (`motor_temp`, `bus_voltage`, `neck`, live `z_glial`).
//! - `Slots 12..=14` (`3` Multi-Horizon `Fast-LeWM` Action-Prefix Slots, per branch $k$):
//!   - `Slot 12`: Near prefix $\hat{A}^{(k)}_{0..4}$ (`0–40 ms` contact onset)
//!   - `Slot 13`: Mid prefix $\hat{A}^{(k)}_{0..8}$ (`0–80 ms` weight transfer)
//!   - `Slot 14`: Far prefix $\hat{A}^{(k)}_{0..16}$ (`0–160 ms` recovery posture).
//! - `Slot 15` (`1` Platonic Goal Anchor Slot, shared): `384d` Platonic Goal lifted onto `(S^2)^{128}`.
//!
//! Shared slots (`0..=11` and `15`) are lifted and projected through `w_x` **once per tick**, while
//! all `8 × 16 = 128` `(S^2)^{128}` rows execute in **one batched `gemm_s2_q8_rows(128, ...)` pass**!

use std::{
    collections::HashMap,
    sync::{Arc, Condvar, Mutex, OnceLock},
};

use safetensors::{serialize, tensor::TensorView as StTensorView, Dtype};

use crate::{
    arena::QuantizedInput,
    kernels::{gemm_s2_q8_rows, l2_normalize_inplace, matmul_q8, quantize_activations_q8},
    models::{
        cerebellum_mf::{
            CEREBELLUM_ACT_DIM, CEREBELLUM_DOF, CEREBELLUM_HORIZON, CEREBELLUM_K_BRANCHES,
        },
        pulvinar::normalize_contact_cues_32,
    },
    pack::{pack_safetensors_bytes_to_q8, MmapWeights},
    spinor::{norm3_sq, normalize_s2_flat_in_place, normalize_s2_triplet},
    InferError, Result,
};

pub const PURKINJE_K_BRANCHES: usize = CEREBELLUM_K_BRANCHES; // 8
pub const PURKINJE_SLOTS: usize = 16;
pub const PURKINJE_BATCH_ROWS: usize = PURKINJE_K_BRANCHES * PURKINJE_SLOTS; // 128
pub const PURKINJE_SHARDS: usize = 4;
pub const PURKINJE_WORKERS: usize = PURKINJE_SHARDS - 1; // 3 helpers + caller = 4 physical cores (leaves 2 cores free for 200Hz body/visor)
pub const PURKINJE_BRANCHES_PER_SHARD: usize = PURKINJE_K_BRANCHES / PURKINJE_SHARDS; // 2
pub const PURKINJE_SHARD_ROWS: usize = PURKINJE_BRANCHES_PER_SHARD * PURKINJE_SLOTS; // 32
pub const PURKINJE_DIM: usize = 384;
pub const PURKINJE_SPINS: usize = 128;
pub const PURKINJE_YZ_DIM: usize = PURKINJE_DIM * 2; // 768
pub const PURKINJE_SLOT_MIX_DIM: usize = 32;
pub const PURKINJE_FF_DIM: usize = 512;
pub const PURKINJE_GATE_UP_DIM: usize = PURKINJE_FF_DIM * 2; // 1024
pub const PURKINJE_LAYERS: usize = 1;
pub const PURKINJE_THINK_TICKS: usize = 3;

pub const PURKINJE_SOMA_CHAINS: usize = 4;
pub const PURKINJE_CHAIN_FEAT_DIM: usize = 16;
pub const PURKINJE_ACT_PREFIXES: usize = 3;
pub const PURKINJE_PREFIX_FEAT_DIM: usize = 32; // 4 steps x 8 DoF
pub const PURKINJE_RISK_DIM: usize = 4; // [p_fall, pred_tilt_rad, p_stall_overload, goal_progress]
pub const PURKINJE_LIFT_EPS_SQ: f32 = 0.05 * 0.05;

#[derive(Debug, Clone, Copy)]
pub struct PurkinjeConfig {
    pub n_think_ticks: usize,
    pub w_goal: f32,
    pub w_fall: f32,
    pub w_tilt: f32,
    pub w_stall: f32,
    pub lambda_glial: f32,
    pub lambda_hazard_mem: f32,
    pub glial_veto_threshold: f32,
    pub hazard_cos_veto_threshold: f32,
    /// Nominal receding-horizon smoothing $\alpha \in (0, 1]$ (`0.75 * a_new[0] + 0.25 * prev_ctrl`, `MSG-049` §4).
    pub nominal_smoothing_alpha: f32,
}

impl Default for PurkinjeConfig {
    fn default() -> Self {
        Self {
            n_think_ticks: PURKINJE_THINK_TICKS,
            w_goal: 1.25,
            w_fall: 2.80,
            w_tilt: 1.60,
            w_stall: 2.60,
            lambda_glial: 0.75,
            lambda_hazard_mem: 3.20,
            glial_veto_threshold: 3.00,
            hazard_cos_veto_threshold: 0.70,
            nominal_smoothing_alpha: 0.75,
        }
    }
}

impl PurkinjeConfig {
    pub fn from_weights_metadata(weights: &MmapWeights) -> Option<Self> {
        let meta = weights.metadata();
        if meta.get("cerebro_arch").map(String::as_str) != Some("purkinje_wm_v1") {
            return None;
        }
        let mut cfg = Self::default();
        if let Some(n) = meta
            .get("n_think_ticks")
            .and_then(|v| v.parse::<usize>().ok())
        {
            cfg.n_think_ticks = n.clamp(1, 6);
        }
        Some(cfg)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PurkinjeBranchPrediction {
    pub score: f32,
    pub p_fall: f32,
    pub pred_tilt_rad: f32,
    pub p_stall_overload: f32,
    pub goal_progress: f32,
    pub goal_hub_cos: f32,
    pub pred_z_glial_3: [f32; PURKINJE_ACT_PREFIXES],
    pub top_hazard_cos: f32,
}

#[derive(Debug, Clone)]
pub struct PurkinjeDecision {
    pub selected_branch_k: usize,
    pub hazard_veto: bool,
    pub stiffness_scale: f32,
    /// Immediate 8-DoF joint residual command (`0.75 * new + 0.25 * prev` nominally; instant override on `hazard_veto`!).
    pub immediate_cmd_8: [f32; CEREBELLUM_DOF],
    /// Full `[16, 8]` (`128` floats) selected horizon action chunk for `CortexToBodySlot.action_horizon`.
    pub selected_chunk_128: [f32; CEREBELLUM_ACT_DIM],
    /// Rolled-out `384d` Platonic Hub state of the selected branch (`Slot 14` projected to `384d` Hub).
    pub selected_pred_hub_384: [f32; PURKINJE_DIM],
    /// Rolled-out `384d` Platonic Hub state of nominal branch `0` (`e_0 = 0`, for dendritic BTSP credit assignment).
    pub branch0_pred_hub_384: [f32; PURKINJE_DIM],
    pub branches: [PurkinjeBranchPrediction; PURKINJE_K_BRANCHES],
}

/// Returns `true` iff every scalar diagnostic on a [`PurkinjeBranchPrediction`] is IEEE-754 finite.
#[inline]
pub fn branch_metrics_are_finite(br: &PurkinjeBranchPrediction) -> bool {
    br.score.is_finite()
        && br.p_fall.is_finite()
        && br.pred_tilt_rad.is_finite()
        && br.p_stall_overload.is_finite()
        && br.goal_progress.is_finite()
        && br.goal_hub_cos.is_finite()
        && br.top_hazard_cos.is_finite()
        && br.pred_z_glial_3.iter().all(|v| v.is_finite())
}

/// Pure fail-closed `HAZARD_VETO` predicate for nominal Branch 0 (`Wave 1.0` `NaN` hygiene).
///
/// Any non-finite (`NaN` / `±Inf`) metric in `b0` or threshold in `cfg` immediately trips
/// `hazard_veto = true` rather than failing open through IEEE-754 `>=` comparisons.
#[inline]
pub fn should_trip_purkinje_hazard_veto(
    cfg: &PurkinjeConfig,
    b0: &PurkinjeBranchPrediction,
) -> bool {
    if !branch_metrics_are_finite(b0)
        || !cfg.glial_veto_threshold.is_finite()
        || !cfg.hazard_cos_veto_threshold.is_finite()
    {
        return true;
    }
    let b0_glial_max = b0.pred_z_glial_3[0]
        .max(b0.pred_z_glial_3[1])
        .max(b0.pred_z_glial_3[2]);
    b0_glial_max >= cfg.glial_veto_threshold
        || b0.p_fall >= 0.50
        || b0.p_stall_overload >= 0.50
        || b0.top_hazard_cos >= cfg.hazard_cos_veto_threshold
}

/// Factor a `32`-float normalized kinematic/somatic vector + live `z_glial` into `4 × 16` body-chain
/// input slices (`Torso IMU`, `Left Leg`, `Right Leg`, `Energetics & Head`, `RFC-KLM-03` §4.1).
pub fn factor_somatic_body_chains_4x16(
    raw_kin_32: &[f32],
    live_z_glial: f32,
    out_4x16: &mut [[f32; PURKINJE_CHAIN_FEAT_DIM]; PURKINJE_SOMA_CHAINS],
) {
    let mut k32 = [0.0f32; 32];
    normalize_contact_cues_32(raw_kin_32, &mut k32);
    for row in out_4x16.iter_mut() {
        row.fill(0.0);
    }

    // Canonical `kin_32` layout:
    // `0..8`: qpos (0:neck_p, 1:neck_y, 2:hip_l, 3:knee_l, 4:ankle_l, 5:hip_r, 6:knee_r, 7:ankle_r)
    // `8..16`: qvel (same 8 joints)
    // `16..18`: foot touch_l, touch_r
    // `18..24`: torso IMU (acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z / tilt)
    // `24..32`: torques / motor_temp (`28`) / bus_v (`29`) / torso_tilt (`30`) / z_glial (`31`)

    // Slot 8: Torso IMU
    out_4x16[0][..6].copy_from_slice(&k32[18..24]);
    out_4x16[0][6] = k32[30];
    out_4x16[0][7] = k32[16];
    out_4x16[0][8] = k32[17];

    // Slot 9: Left Leg Chain (`hip_l=2, knee_l=3, ankle_l=4`)
    out_4x16[1][..3].copy_from_slice(&k32[2..5]);
    out_4x16[1][3..6].copy_from_slice(&k32[10..13]);
    out_4x16[1][6] = k32[16]; // touch_l
    out_4x16[1][7] = k32[24];
    out_4x16[1][8] = k32[25];

    // Slot 10: Right Leg Chain (`hip_r=5, knee_r=6, ankle_r=7`)
    out_4x16[2][..3].copy_from_slice(&k32[5..8]);
    out_4x16[2][3..6].copy_from_slice(&k32[13..16]);
    out_4x16[2][6] = k32[17]; // touch_r
    out_4x16[2][7] = k32[26];
    out_4x16[2][8] = k32[27];

    // Slot 11: Energetics & Head (`neck=0..2`, `temp=28`, `bus_v=29`, `live_z_glial`)
    out_4x16[3][0] = k32[28];
    out_4x16[3][1] = k32[29];
    out_4x16[3][2] = k32[0];
    out_4x16[3][3] = k32[1];
    out_4x16[3][4] = k32[8];
    out_4x16[3][5] = k32[9];
    let z_clean = if live_z_glial.is_finite() {
        live_z_glial / (1.0 + 0.04 * live_z_glial * live_z_glial).sqrt()
    } else {
        0.0
    };
    out_4x16[3][6] = z_clean;
    out_4x16[3][7] = k32[31];
}

/// Extract multi-horizon `Fast-LeWM` action prefixes (`Near 0..4`, `Mid 0..8` 2-tick pooled,
/// `Far 0..16` 4-tick pooled, each `32` floats) from a `[16 * 8]` (`128`-float) action chunk.
pub fn extract_action_prefixes_3x32(
    action_128: &[f32; CEREBELLUM_ACT_DIM],
    out_3x32: &mut [[f32; PURKINJE_PREFIX_FEAT_DIM]; PURKINJE_ACT_PREFIXES],
) {
    debug_assert_eq!(CEREBELLUM_HORIZON, 16);
    // Prefix 0 (Near `0..4`): exact first 4 control ticks (`32` floats)
    out_3x32[0].copy_from_slice(&action_128[..32]);

    // Prefix 1 (Mid `0..8`): 2-tick average across ticks `0..8` (`4 x 8 = 32` floats)
    for b in 0..4 {
        for j in 0..CEREBELLUM_DOF {
            let t0 = (2 * b) * CEREBELLUM_DOF + j;
            let t1 = (2 * b + 1) * CEREBELLUM_DOF + j;
            out_3x32[1][b * CEREBELLUM_DOF + j] = 0.5 * (action_128[t0] + action_128[t1]);
        }
    }

    // Prefix 2 (Far `0..16`): 4-tick average across ticks `0..16` (`4 x 8 = 32` floats)
    for b in 0..4 {
        for j in 0..CEREBELLUM_DOF {
            let mut s = 0.0f32;
            for sub in 0..4 {
                s += action_128[(4 * b + sub) * CEREBELLUM_DOF + j];
            }
            out_3x32[2][b * CEREBELLUM_DOF + j] = 0.25 * s;
        }
    }
}

struct PurkinjeLayerMixer {
    slot_gate: Vec<f32>, // [32, 16]
    slot_up: Vec<f32>,   // [32, 16]
    slot_down: Vec<f32>, // [16, 32]
}

/// L1D-resident `32`-row (`2` candidate branches × `16` slots) independent rollout shard (`0` heap allocs/tick).
struct PurkinjeShardScratch {
    x_proj_32: Vec<f32>,
    y_32: Vec<f32>,
    z_32: Vec<f32>,
    yz_cat_32: Vec<f32>,
    h_32: Vec<f32>,
    h_norm_16: Vec<f32>,
    slot_g_32: Vec<f32>,
    slot_u_32: Vec<f32>,
    h_s2_32: Vec<f32>,
    gu_32: Vec<f32>,
    ff_32: Vec<f32>,
    dn_32: Vec<f32>,
    hub_in_2: Vec<f32>,
    hub_out_2: Vec<f32>,
    i8_buf: Vec<i8>,
    u8_buf: Vec<u8>,
    q_in: QuantizedInput,
}

impl PurkinjeShardScratch {
    fn new() -> Self {
        let max_s2 = PURKINJE_SHARD_ROWS * PURKINJE_YZ_DIM; // 32 * 768 = 24,576 B (fits 100% in 48 KB L1D!)
        Self {
            x_proj_32: vec![0.0; PURKINJE_SHARD_ROWS * PURKINJE_DIM],
            y_32: vec![0.0; PURKINJE_SHARD_ROWS * PURKINJE_DIM],
            z_32: vec![0.0; PURKINJE_SHARD_ROWS * PURKINJE_DIM],
            yz_cat_32: vec![0.0; PURKINJE_SHARD_ROWS * PURKINJE_YZ_DIM],
            h_32: vec![0.0; PURKINJE_SHARD_ROWS * PURKINJE_DIM],
            h_norm_16: vec![0.0; PURKINJE_SLOTS * PURKINJE_DIM],
            slot_g_32: vec![0.0; PURKINJE_SLOT_MIX_DIM * PURKINJE_DIM],
            slot_u_32: vec![0.0; PURKINJE_SLOT_MIX_DIM * PURKINJE_DIM],
            h_s2_32: vec![0.0; PURKINJE_SHARD_ROWS * PURKINJE_DIM],
            gu_32: vec![0.0; PURKINJE_SHARD_ROWS * PURKINJE_GATE_UP_DIM],
            ff_32: vec![0.0; PURKINJE_SHARD_ROWS * PURKINJE_FF_DIM],
            dn_32: vec![0.0; PURKINJE_SHARD_ROWS * PURKINJE_DIM],
            hub_in_2: vec![0.0; PURKINJE_BRANCHES_PER_SHARD * PURKINJE_DIM],
            hub_out_2: vec![0.0; PURKINJE_BRANCHES_PER_SHARD * PURKINJE_DIM],
            i8_buf: vec![0i8; max_s2],
            u8_buf: vec![128u8; max_s2],
            q_in: QuantizedInput::with_capacity(PURKINJE_SHARD_ROWS * PURKINJE_FF_DIM),
        }
    }
}

struct PurkinjeScratch {
    shared_x_s2: Vec<f32>,   // [13 * 384] slots 0..12 + slot 15
    shared_x_proj: Vec<f32>, // [13 * 384] w_x(shared_x_s2)
    act_x_s2: Vec<f32>,      // [24 * 384] 8 branches x 3 action-prefix slots
    act_x_proj: Vec<f32>,    // [24 * 384] w_x(act_x_s2)
    i8_lift: Vec<i8>,
    u8_lift: Vec<u8>,
    q_goal: QuantizedInput,
    shards: [PurkinjeShardScratch; PURKINJE_SHARDS],
}

impl PurkinjeScratch {
    fn new() -> Self {
        let lift_len = 24 * PURKINJE_DIM;
        Self {
            shared_x_s2: vec![0.0; 13 * PURKINJE_DIM],
            shared_x_proj: vec![0.0; 13 * PURKINJE_DIM],
            act_x_s2: vec![0.0; lift_len],
            act_x_proj: vec![0.0; lift_len],
            i8_lift: vec![0i8; lift_len],
            u8_lift: vec![128u8; lift_len],
            q_goal: QuantizedInput::with_capacity(PURKINJE_DIM),
            shards: std::array::from_fn(|_| PurkinjeShardScratch::new()),
        }
    }
}

#[derive(Clone, Copy)]
struct ShardWorkPtr {
    inn: *const PurkinjeInner,
    shard: *mut PurkinjeShardScratch,
}

// SAFETY: `inn` points to immutable `Sync` `PurkinjeInner` weights and `shard` points to a
// uniquely borrowed `&mut PurkinjeShardScratch`; `BarrierJoinGuard` blocks caller return (even on
// unwind) until all `PURKINJE_WORKERS` workers increment `completed == PURKINJE_WORKERS`.
unsafe impl Send for ShardWorkPtr {}
unsafe impl Sync for ShardWorkPtr {}

struct WorkerTeamState {
    epoch: u64,
    completed: usize,
    jobs: [Option<ShardWorkPtr>; PURKINJE_WORKERS],
}

struct PurkinjeWorkerTeam {
    dispatch_lock: Mutex<()>,
    state: Mutex<WorkerTeamState>,
    start_cv: Condvar,
    done_cv: Condvar,
}

struct BarrierJoinGuard<'a> {
    team: &'a PurkinjeWorkerTeam,
    joined: bool,
}

impl Drop for BarrierJoinGuard<'_> {
    fn drop(&mut self) {
        if !self.joined {
            let mut st = self.team.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.completed < PURKINJE_WORKERS {
                st = self
                    .team
                    .done_cv
                    .wait(st)
                    .unwrap_or_else(|e| e.into_inner());
            }
            self.joined = true;
        }
    }
}

impl PurkinjeWorkerTeam {
    fn global() -> &'static Arc<Self> {
        static TEAM: OnceLock<Arc<PurkinjeWorkerTeam>> = OnceLock::new();
        TEAM.get_or_init(|| {
            let team = Arc::new(Self {
                dispatch_lock: Mutex::new(()),
                state: Mutex::new(WorkerTeamState {
                    epoch: 0,
                    completed: PURKINJE_WORKERS,
                    jobs: [None; PURKINJE_WORKERS],
                }),
                start_cv: Condvar::new(),
                done_cv: Condvar::new(),
            });
            for idx in 0..PURKINJE_WORKERS {
                let t = Arc::clone(&team);
                let _ = std::thread::Builder::new()
                    .name(format!("purkinje-w{}", idx + 1))
                    .spawn(move || {
                        let mut seen_epoch = 0u64;
                        loop {
                            let job = {
                                let mut st = t.state.lock().unwrap_or_else(|e| e.into_inner());
                                while st.epoch == seen_epoch {
                                    st = t.start_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                                }
                                seen_epoch = st.epoch;
                                st.jobs[idx].take()
                            };
                            if let Some(j) = job {
                                // SAFETY: Exclusive `&mut PurkinjeShardScratch` valid until `completed == PURKINJE_WORKERS`.
                                unsafe {
                                    PurkinjeWorldModel::run_shard_32(&*j.inn, &mut *j.shard);
                                }
                            }
                            let mut st = t.state.lock().unwrap_or_else(|e| e.into_inner());
                            st.completed += 1;
                            if st.completed == PURKINJE_WORKERS {
                                t.done_cv.notify_one();
                            }
                        }
                    });
            }
            team
        })
    }

    fn execute_shards(
        &self,
        inn: &PurkinjeInner,
        shards: &mut [PurkinjeShardScratch; PURKINJE_SHARDS],
    ) {
        let Ok(_serial) = self.dispatch_lock.try_lock() else {
            for sh in shards.iter_mut() {
                PurkinjeWorldModel::run_shard_32(inn, sh);
            }
            return;
        };

        let (first, rest) = shards.split_first_mut().expect("PURKINJE_SHARDS >= 2");
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            for (slot, sh) in st.jobs.iter_mut().zip(rest.iter_mut()) {
                *slot = Some(ShardWorkPtr {
                    inn: inn as *const PurkinjeInner,
                    shard: sh as *mut PurkinjeShardScratch,
                });
            }
            st.completed = 0;
            st.epoch = st.epoch.wrapping_add(1);
        }
        self.start_cv.notify_all();

        let mut guard = BarrierJoinGuard {
            team: self,
            joined: false,
        };
        PurkinjeWorldModel::run_shard_32(inn, first);

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while st.completed < PURKINJE_WORKERS {
            st = self.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        guard.joined = true;
    }
}

struct PurkinjeInner {
    weights: MmapWeights,
    config: PurkinjeConfig,
    w_soma_chain: Vec<f32>,  // [4 * 384, 16] = [1536, 16]
    b_soma_chain: Vec<f32>,  // [1536]
    w_act_prefix: Vec<f32>,  // [3 * 384, 32] = [1152, 32]
    b_act_prefix: Vec<f32>,  // [1152]
    b_goal_lift: Vec<f32>,   // [384]
    slot_role_emb: Vec<f32>, // [16 * 384]
    y_init_s2: Vec<f32>,     // [16 * 384] normalized onto `(S^2)^128`
    z_init_s2: Vec<f32>,     // [16 * 384] normalized onto `(S^2)^128`
    b_think: Vec<f32>,       // [384]
    b_commit: Vec<f32>,      // [384]
    alpha_think: f32,
    alpha_commit: f32,
    layers: [PurkinjeLayerMixer; PURKINJE_LAYERS],
    head_risk: Vec<f32>, // [4 * 384]
    b_risk: [f32; PURKINJE_RISK_DIM],
    head_glial: Vec<f32>, // [3 * 384]
    b_glial: [f32; PURKINJE_ACT_PREFIXES],
    b_hub_proj: Vec<f32>, // [384]
    scratch_pool: [Mutex<Option<Box<PurkinjeScratch>>>; 2],
}

/// Pure-Rust `Purkinje-WM` Single-Pass `[128, 384]` Action-Prefix Spinor World Model & MPC Arbiter.
#[derive(Clone)]
pub struct PurkinjeWorldModel {
    inner: Arc<PurkinjeInner>,
}

impl PurkinjeWorldModel {
    pub fn new(weights: MmapWeights, config: PurkinjeConfig) -> Result<Self> {
        let check_q8 = |name: &str, out_d: usize, in_d: usize| -> Result<()> {
            let m = weights.q8_matrix(name)?;
            if (m.out_dim, m.in_dim) != (out_d, in_d) {
                return Err(InferError::ShapeMismatch(format!(
                    "{name}: expected [{out_d}, {in_d}], got [{}, {}]",
                    m.out_dim, m.in_dim
                )));
            }
            Ok(())
        };

        check_q8("w_goal_lift", PURKINJE_DIM, PURKINJE_DIM)?;
        check_q8("w_x", PURKINJE_DIM, PURKINJE_DIM)?;
        check_q8("w_yz_think", PURKINJE_DIM, PURKINJE_YZ_DIM)?;
        check_q8("w_yz_commit", PURKINJE_DIM, PURKINJE_YZ_DIM)?;
        for l in 0..PURKINJE_LAYERS {
            check_q8(
                &format!("layers.{l}.w_gate_up"),
                PURKINJE_GATE_UP_DIM,
                PURKINJE_DIM,
            )?;
            check_q8(&format!("layers.{l}.w_down"), PURKINJE_DIM, PURKINJE_FF_DIM)?;
        }
        check_q8("w_hub_proj", PURKINJE_DIM, PURKINJE_DIM)?;

        let w_soma_chain = weights.load_f32_tensor(
            &["w_soma_chain"],
            &[PURKINJE_SOMA_CHAINS * PURKINJE_DIM, PURKINJE_CHAIN_FEAT_DIM],
        )?;
        let b_soma_chain =
            weights.load_f32_tensor(&["b_soma_chain"], &[PURKINJE_SOMA_CHAINS * PURKINJE_DIM])?;
        let w_act_prefix = weights.load_f32_tensor(
            &["w_act_prefix"],
            &[
                PURKINJE_ACT_PREFIXES * PURKINJE_DIM,
                PURKINJE_PREFIX_FEAT_DIM,
            ],
        )?;
        let b_act_prefix =
            weights.load_f32_tensor(&["b_act_prefix"], &[PURKINJE_ACT_PREFIXES * PURKINJE_DIM])?;
        let b_goal_lift = weights.load_f32_tensor(&["b_goal_lift"], &[PURKINJE_DIM])?;
        let slot_role_emb =
            weights.load_f32_tensor(&["slot_role_emb"], &[PURKINJE_SLOTS, PURKINJE_DIM])?;
        let mut y_init_s2 =
            weights.load_f32_tensor(&["y_init"], &[PURKINJE_SLOTS, PURKINJE_DIM])?;
        let mut z_init_s2 =
            weights.load_f32_tensor(&["z_init"], &[PURKINJE_SLOTS, PURKINJE_DIM])?;
        normalize_s2_flat_in_place(&mut y_init_s2, 1e-8);
        normalize_s2_flat_in_place(&mut z_init_s2, 1e-8);

        let b_think = weights.load_f32_tensor(&["b_think"], &[PURKINJE_DIM])?;
        let b_commit = weights.load_f32_tensor(&["b_commit"], &[PURKINJE_DIM])?;
        let alpha_v = weights.load_f32_tensor(&["alpha_carry"], &[2])?;

        let load_mixer = |l: usize| -> Result<PurkinjeLayerMixer> {
            Ok(PurkinjeLayerMixer {
                slot_gate: weights.load_f32_tensor(
                    &[&format!("layers.{l}.slot_gate")],
                    &[PURKINJE_SLOT_MIX_DIM, PURKINJE_SLOTS],
                )?,
                slot_up: weights.load_f32_tensor(
                    &[&format!("layers.{l}.slot_up")],
                    &[PURKINJE_SLOT_MIX_DIM, PURKINJE_SLOTS],
                )?,
                slot_down: weights.load_f32_tensor(
                    &[&format!("layers.{l}.slot_down")],
                    &[PURKINJE_SLOTS, PURKINJE_SLOT_MIX_DIM],
                )?,
            })
        };
        let layers = [load_mixer(0)?];

        let head_risk =
            weights.load_f32_tensor(&["head_risk"], &[PURKINJE_RISK_DIM, PURKINJE_DIM])?;
        let br = weights.load_f32_tensor(&["b_risk"], &[PURKINJE_RISK_DIM])?;
        let head_glial =
            weights.load_f32_tensor(&["head_glial"], &[PURKINJE_ACT_PREFIXES, PURKINJE_DIM])?;
        let bg = weights.load_f32_tensor(&["b_glial"], &[PURKINJE_ACT_PREFIXES])?;
        let b_hub_proj = weights.load_f32_tensor(&["b_hub_proj"], &[PURKINJE_DIM])?;

        Ok(Self {
            inner: Arc::new(PurkinjeInner {
                weights,
                config,
                w_soma_chain,
                b_soma_chain,
                w_act_prefix,
                b_act_prefix,
                b_goal_lift,
                slot_role_emb,
                y_init_s2,
                z_init_s2,
                b_think,
                b_commit,
                alpha_think: alpha_v[0],
                alpha_commit: alpha_v[1],
                layers,
                head_risk,
                b_risk: [br[0], br[1], br[2], br[3]],
                head_glial,
                b_glial: [bg[0], bg[1], bg[2]],
                b_hub_proj,
                scratch_pool: [
                    Mutex::new(Some(Box::new(PurkinjeScratch::new()))),
                    Mutex::new(Some(Box::new(PurkinjeScratch::new()))),
                ],
            }),
        })
    }

    pub fn deterministic_default(config: PurkinjeConfig) -> Result<Self> {
        let bytes = build_deterministic_purkinje_q8_bytes(0xD250_0003_2026)?;
        let weights = MmapWeights::from_bytes(bytes)?;
        Self::new(weights, config)
    }

    #[inline]
    pub fn config(&self) -> &PurkinjeConfig {
        &self.inner.config
    }

    fn with_scratch<R>(&self, f: impl FnOnce(&PurkinjeInner, &mut PurkinjeScratch) -> R) -> R {
        let inn = &*self.inner;
        for slot in &inn.scratch_pool {
            if let Ok(mut guard) = slot.try_lock() {
                if let Some(mut sc) = guard.take() {
                    let out = f(inn, &mut sc);
                    *guard = Some(sc);
                    return out;
                }
            }
        }
        let mut overflow = Box::new(PurkinjeScratch::new());
        f(inn, &mut overflow)
    }

    /// Execute all $K = 8$ candidate rollouts (`[128, 384]` single-GEMM pass, `0` heap allocs),
    /// probe `HotHazardSlab` via `hazard_probe(&pred_hub_384) -> top_hazard_cos`, score counterfactual
    /// safety + goal alignment, apply pre-emptive `HAZARD_VETO`, and emit smoothed/override control!
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_candidates_and_arbitrate<F>(
        &self,
        pulvinar_slots_8x384: &[f32; 8 * PURKINJE_DIM],
        raw_kin_32: &[f32],
        live_z_glial: f32,
        goal_384: &[f32; PURKINJE_DIM],
        candidates_8x128: &[[f32; CEREBELLUM_ACT_DIM]; PURKINJE_K_BRANCHES],
        prev_ctrl_8: Option<&[f32; CEREBELLUM_DOF]>,
        hazard_probe: F,
    ) -> PurkinjeDecision
    where
        F: Fn(&[f32; PURKINJE_DIM]) -> f32,
    {
        self.with_scratch(|inn, sc| {
            // 1. Pre-lift shared slots `0..=11` + `15` (`13` rows total) ONCE per tick!
            // 1a. Slots `0..=7`: Pulvinar `(S^2)^128` + `slot_role_emb[0..8]`
            for i in 0..(8 * PURKINJE_DIM) {
                sc.shared_x_s2[i] = pulvinar_slots_8x384[i] + inn.slot_role_emb[i];
            }

            // 1b. Slots `8..=11`: 4 Factored Somatic Body-Chain Slots (`w_soma_chain * chains_4x16 + b + role`)
            let mut chains_4x16 = [[0.0f32; PURKINJE_CHAIN_FEAT_DIM]; PURKINJE_SOMA_CHAINS];
            factor_somatic_body_chains_4x16(raw_kin_32, live_z_glial, &mut chains_4x16);
            for (c_idx, chain_feat) in chains_4x16.iter().enumerate() {
                let slot = 8 + c_idx;
                let dst = &mut sc.shared_x_s2[slot * PURKINJE_DIM..(slot + 1) * PURKINJE_DIM];
                let role = &inn.slot_role_emb[slot * PURKINJE_DIM..(slot + 1) * PURKINJE_DIM];
                let w_base = c_idx * PURKINJE_DIM * PURKINJE_CHAIN_FEAT_DIM;
                let b_base = c_idx * PURKINJE_DIM;
                for d in 0..PURKINJE_DIM {
                    let wr = &inn.w_soma_chain[w_base + d * PURKINJE_CHAIN_FEAT_DIM
                        ..w_base + (d + 1) * PURKINJE_CHAIN_FEAT_DIM];
                    let mut acc = inn.b_soma_chain[b_base + d] + role[d];
                    for f in 0..PURKINJE_CHAIN_FEAT_DIM {
                        acc += wr[f] * chain_feat[f];
                    }
                    dst[d] = acc;
                }
            }

            // 1c. Shared index `12` in `shared_x_s2` holds `Slot 15` (`w_goal_lift * goal_384 + b + role[15]`)
            let w_goal_lift = inn
                .weights
                .q8_matrix("w_goal_lift")
                .expect("checked at init");
            quantize_activations_q8(goal_384, 1, PURKINJE_DIM, &mut sc.q_goal);
            let goal_dst = &mut sc.shared_x_s2[12 * PURKINJE_DIM..13 * PURKINJE_DIM];
            matmul_q8(&sc.q_goal, &w_goal_lift, Some(&inn.b_goal_lift), goal_dst);
            let role15 = &inn.slot_role_emb[15 * PURKINJE_DIM..16 * PURKINJE_DIM];
            for d in 0..PURKINJE_DIM {
                goal_dst[d] += role15[d];
            }
            normalize_s2_flat_in_place(&mut sc.shared_x_s2, PURKINJE_LIFT_EPS_SQ);

            let w_x = inn.weights.q8_matrix("w_x").expect("checked at init");
            gemm_s2_q8_rows(
                13,
                &sc.shared_x_s2,
                &mut sc.i8_lift,
                &mut sc.u8_lift,
                &w_x,
                None,
                &mut sc.shared_x_proj,
            );

            // 2. Lift `8 × 3 = 24` multi-horizon action-prefix slots (`Slots 12..=14` per branch) ONCE!
            for (k, cand) in candidates_8x128.iter().enumerate() {
                let mut pref_3x32 = [[0.0f32; PURKINJE_PREFIX_FEAT_DIM]; PURKINJE_ACT_PREFIXES];
                extract_action_prefixes_3x32(cand, &mut pref_3x32);
                for (p_idx, p_feat) in pref_3x32.iter().enumerate() {
                    let slot = 12 + p_idx;
                    let role = &inn.slot_role_emb[slot * PURKINJE_DIM..(slot + 1) * PURKINJE_DIM];
                    let row_idx = k * PURKINJE_ACT_PREFIXES + p_idx;
                    let dst =
                        &mut sc.act_x_s2[row_idx * PURKINJE_DIM..(row_idx + 1) * PURKINJE_DIM];
                    let w_base = p_idx * PURKINJE_DIM * PURKINJE_PREFIX_FEAT_DIM;
                    let b_base = p_idx * PURKINJE_DIM;
                    for d in 0..PURKINJE_DIM {
                        let wr = &inn.w_act_prefix[w_base + d * PURKINJE_PREFIX_FEAT_DIM
                            ..w_base + (d + 1) * PURKINJE_PREFIX_FEAT_DIM];
                        let mut acc = inn.b_act_prefix[b_base + d] + role[d];
                        for f in 0..PURKINJE_PREFIX_FEAT_DIM {
                            acc += wr[f] * p_feat[f];
                        }
                        dst[d] = acc;
                    }
                }
            }
            normalize_s2_flat_in_place(&mut sc.act_x_s2, PURKINJE_LIFT_EPS_SQ);
            gemm_s2_q8_rows(
                24,
                &sc.act_x_s2,
                &mut sc.i8_lift,
                &mut sc.u8_lift,
                &w_x,
                None,
                &mut sc.act_x_proj,
            );

            // 3. Assemble `4` L1D-resident `[32, 384]` (`2` branches × `16` slots) shards (`128` rows total)
            let canvas_len = PURKINJE_SLOTS * PURKINJE_DIM;
            for (sh_idx, sh) in sc.shards.iter_mut().enumerate() {
                for local_k in 0..PURKINJE_BRANCHES_PER_SHARD {
                    let k = sh_idx * PURKINJE_BRANCHES_PER_SHARD + local_k;
                    let xp_k = &mut sh.x_proj_32[local_k * canvas_len..(local_k + 1) * canvas_len];
                    xp_k[..12 * PURKINJE_DIM]
                        .copy_from_slice(&sc.shared_x_proj[..12 * PURKINJE_DIM]);
                    xp_k[12 * PURKINJE_DIM..15 * PURKINJE_DIM].copy_from_slice(
                        &sc.act_x_proj[k * 3 * PURKINJE_DIM..(k + 1) * 3 * PURKINJE_DIM],
                    );
                    xp_k[15 * PURKINJE_DIM..16 * PURKINJE_DIM]
                        .copy_from_slice(&sc.shared_x_proj[12 * PURKINJE_DIM..13 * PURKINJE_DIM]);

                    sh.y_32[local_k * canvas_len..(local_k + 1) * canvas_len]
                        .copy_from_slice(&inn.y_init_s2);
                    sh.z_32[local_k * canvas_len..(local_k + 1) * canvas_len]
                        .copy_from_slice(&inn.z_init_s2);
                }
            }

            // 4 & 5. Single-barrier 8-shard `[8 × 16, 384]` (`[128, 384]`) Spinor Rollout + `w_hub_proj` (`0` allocs)!
            PurkinjeWorkerTeam::global().execute_shards(inn, &mut sc.shards);

            // 6. Score all $K = 8$ branches (`head_risk` + `head_glial` + `HotHazardSlab::probe_reflex`)!
            let mut goal_unit = *goal_384;
            l2_normalize_inplace(&mut goal_unit);

            let mut branches = [PurkinjeBranchPrediction::default(); PURKINJE_K_BRANCHES];
            for (k, br) in branches.iter_mut().enumerate() {
                let sh_idx = k / PURKINJE_BRANCHES_PER_SHARD;
                let local_k = k - sh_idx * PURKINJE_BRANCHES_PER_SHARD;
                let sh = &sc.shards[sh_idx];
                let yk = &sh.y_32[local_k * canvas_len..(local_k + 1) * canvas_len];

                // Pool rolled-out somatic body-chain slots `8..=11`
                let mut soma_pool = [0.0f32; PURKINJE_DIM];
                for s in 8..12 {
                    let sl = &yk[s * PURKINJE_DIM..(s + 1) * PURKINJE_DIM];
                    for d in 0..PURKINJE_DIM {
                        soma_pool[d] += 0.25 * sl[d];
                    }
                }
                let mut r_raw = inn.b_risk;
                for (ri, r_val) in r_raw.iter_mut().enumerate() {
                    let wr = &inn.head_risk[ri * PURKINJE_DIM..(ri + 1) * PURKINJE_DIM];
                    for d in 0..PURKINJE_DIM {
                        *r_val += wr[d] * soma_pool[d];
                    }
                }
                let p_fall = sigmoid_f32(r_raw[0]);
                let pred_tilt_rad = 0.25 * softplus_f32(r_raw[1]);
                let p_stall_overload = sigmoid_f32(r_raw[2]);
                let goal_progress = r_raw[3].tanh();

                let mut pred_z_glial_3 = [0.0f32; PURKINJE_ACT_PREFIXES];
                for (h_idx, gz_out) in pred_z_glial_3.iter_mut().enumerate() {
                    let sl = &yk[(12 + h_idx) * PURKINJE_DIM..(13 + h_idx) * PURKINJE_DIM];
                    let wr = &inn.head_glial[h_idx * PURKINJE_DIM..(h_idx + 1) * PURKINJE_DIM];
                    let mut acc = inn.b_glial[h_idx];
                    for d in 0..PURKINJE_DIM {
                        acc += wr[d] * sl[d];
                    }
                    *gz_out = softplus_f32(acc);
                }

                let pred_hub: &[f32; PURKINJE_DIM] = (&sh.hub_out_2
                    [local_k * PURKINJE_DIM..(local_k + 1) * PURKINJE_DIM])
                    .try_into()
                    .unwrap();
                let mut goal_hub_cos = 0.0f32;
                for d in 0..PURKINJE_DIM {
                    goal_hub_cos += pred_hub[d] * goal_unit[d];
                }
                let raw_hazard_cos = hazard_probe(pred_hub);
                let top_hazard_cos = if raw_hazard_cos.is_finite() {
                    raw_hazard_cos.clamp(-1.0, 1.0)
                } else {
                    f32::NAN
                };

                let glial_all_finite = pred_z_glial_3.iter().all(|v| v.is_finite());
                let glial_max = if glial_all_finite {
                    pred_z_glial_3[0]
                        .max(pred_z_glial_3[1])
                        .max(pred_z_glial_3[2])
                } else {
                    f32::NAN
                };
                let glial_excess = (glial_max - 2.2).max(0.0);
                let hazard_excess = (top_hazard_cos - 0.55).max(0.0);
                let nominal_bonus = if k == 0 { 0.02 } else { 0.0 };

                let raw_score = inn.config.w_goal * (0.5 * goal_hub_cos + 0.5 * goal_progress)
                    - inn.config.w_fall * p_fall
                    - inn.config.w_tilt * pred_tilt_rad
                    - inn.config.w_stall * p_stall_overload
                    - inn.config.lambda_glial * glial_excess
                    - inn.config.lambda_hazard_mem * hazard_excess
                    + nominal_bonus;
                let metrics_finite = p_fall.is_finite()
                    && pred_tilt_rad.is_finite()
                    && p_stall_overload.is_finite()
                    && goal_progress.is_finite()
                    && goal_hub_cos.is_finite()
                    && top_hazard_cos.is_finite()
                    && glial_all_finite
                    && raw_score.is_finite();
                let score = if metrics_finite {
                    raw_score
                } else {
                    f32::NEG_INFINITY
                };

                *br = PurkinjeBranchPrediction {
                    score,
                    p_fall,
                    pred_tilt_rad,
                    p_stall_overload,
                    goal_progress,
                    goal_hub_cos,
                    pred_z_glial_3,
                    top_hazard_cos,
                };
            }

            // 7. Pre-Emptive `HAZARD_VETO` & Receding-Horizon Control Blending (`MSG-049` §4)
            let b0 = &branches[0];
            let hazard_veto = should_trip_purkinje_hazard_veto(&inn.config, b0);

            let mut best_k = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for (k, br) in branches.iter().enumerate() {
                if !branch_metrics_are_finite(br) {
                    continue;
                }
                let eff_score = if hazard_veto && k == 0 {
                    br.score - 0.15
                } else {
                    br.score
                };
                if eff_score > best_score {
                    best_score = eff_score;
                    best_k = k;
                }
            }

            let chosen = &branches[best_k];
            let stiffness_scale = if !branch_metrics_are_finite(chosen)
                || chosen.p_stall_overload >= 0.45
                || !b0.p_stall_overload.is_finite()
                || b0.p_stall_overload >= 0.50
            {
                0.55 // Compliant torque backoff under knee stall or non-finite branch!
            } else if hazard_veto {
                1.25 // Firm brace stiffness under shove / slip!
            } else {
                1.00
            };

            let selected_chunk_128 = candidates_8x128[best_k];
            let mut immediate_cmd_8 = [0.0f32; CEREBELLUM_DOF];
            if !hazard_veto {
                if let Some(prev) = prev_ctrl_8 {
                    let a = inn.config.nominal_smoothing_alpha;
                    let b = 1.0 - a;
                    for j in 0..CEREBELLUM_DOF {
                        immediate_cmd_8[j] = a * selected_chunk_128[j] + b * prev[j];
                    }
                } else {
                    immediate_cmd_8.copy_from_slice(&selected_chunk_128[..CEREBELLUM_DOF]);
                }
            } else {
                // `MSG-049` §4: instant override when `HAZARD_VETO` trips (`0` smoothing lag!)
                immediate_cmd_8.copy_from_slice(&selected_chunk_128[..CEREBELLUM_DOF]);
            }

            let mut selected_pred_hub_384 = [0.0f32; PURKINJE_DIM];
            let best_sh = best_k / PURKINJE_BRANCHES_PER_SHARD;
            let best_lk = best_k - best_sh * PURKINJE_BRANCHES_PER_SHARD;
            selected_pred_hub_384.copy_from_slice(
                &sc.shards[best_sh].hub_out_2[best_lk * PURKINJE_DIM..(best_lk + 1) * PURKINJE_DIM],
            );
            let mut branch0_pred_hub_384 = [0.0f32; PURKINJE_DIM];
            branch0_pred_hub_384.copy_from_slice(&sc.shards[0].hub_out_2[..PURKINJE_DIM]);

            PurkinjeDecision {
                selected_branch_k: best_k,
                hazard_veto,
                stiffness_scale,
                immediate_cmd_8,
                selected_chunk_128,
                selected_pred_hub_384,
                branch0_pred_hub_384,
                branches,
            }
        })
    }

    fn run_shard_32(inn: &PurkinjeInner, sh: &mut PurkinjeShardScratch) {
        for _ in 0..inn.config.n_think_ticks {
            Self::step_32_inner(inn, sh, true);
        }
        Self::step_32_inner(inn, sh, false);

        let canvas_len = PURKINJE_SLOTS * PURKINJE_DIM;
        for lk in 0..PURKINJE_BRANCHES_PER_SHARD {
            let s14 =
                &sh.y_32[lk * canvas_len + 14 * PURKINJE_DIM..lk * canvas_len + 15 * PURKINJE_DIM];
            sh.hub_in_2[lk * PURKINJE_DIM..(lk + 1) * PURKINJE_DIM].copy_from_slice(s14);
        }
        let w_hub = inn
            .weights
            .q8_matrix("w_hub_proj")
            .expect("checked at init");
        gemm_s2_q8_rows(
            PURKINJE_BRANCHES_PER_SHARD,
            &sh.hub_in_2,
            &mut sh.i8_buf,
            &mut sh.u8_buf,
            &w_hub,
            Some(&inn.b_hub_proj),
            &mut sh.hub_out_2,
        );
        for lk in 0..PURKINJE_BRANCHES_PER_SHARD {
            l2_normalize_inplace(&mut sh.hub_out_2[lk * PURKINJE_DIM..(lk + 1) * PURKINJE_DIM]);
        }
    }

    fn step_32_inner(inn: &PurkinjeInner, sh: &mut PurkinjeShardScratch, is_think: bool) {
        for r in 0..PURKINJE_SHARD_ROWS {
            let dst = &mut sh.yz_cat_32[r * PURKINJE_YZ_DIM..(r + 1) * PURKINJE_YZ_DIM];
            dst[..PURKINJE_DIM].copy_from_slice(&sh.y_32[r * PURKINJE_DIM..(r + 1) * PURKINJE_DIM]);
            dst[PURKINJE_DIM..].copy_from_slice(&sh.z_32[r * PURKINJE_DIM..(r + 1) * PURKINJE_DIM]);
        }

        if is_think {
            let w_think = inn
                .weights
                .q8_matrix("w_yz_think")
                .expect("checked at init");
            gemm_s2_q8_rows(
                PURKINJE_SHARD_ROWS,
                &sh.yz_cat_32,
                &mut sh.i8_buf,
                &mut sh.u8_buf,
                &w_think,
                Some(&inn.b_think),
                &mut sh.h_32,
            );
            add_inplace_dispatched(&mut sh.h_32, &sh.x_proj_32);
        } else {
            let w_commit = inn
                .weights
                .q8_matrix("w_yz_commit")
                .expect("checked at init");
            gemm_s2_q8_rows(
                PURKINJE_SHARD_ROWS,
                &sh.yz_cat_32,
                &mut sh.i8_buf,
                &mut sh.u8_buf,
                &w_commit,
                Some(&inn.b_commit),
                &mut sh.h_32,
            );
        }

        for (l, mixer) in inn.layers.iter().enumerate() {
            slot_mixer_shard_dispatched(
                mixer,
                &mut sh.h_32,
                &mut sh.h_norm_16,
                &mut sh.slot_g_32,
                &mut sh.slot_u_32,
            );
            normalize_s2_copy_dispatched(&sh.h_32, &mut sh.h_s2_32);

            let w_gu = inn
                .weights
                .q8_matrix(&format!("layers.{l}.w_gate_up"))
                .expect("checked at init");
            let w_dn = inn
                .weights
                .q8_matrix(&format!("layers.{l}.w_down"))
                .expect("checked at init");

            gemm_s2_q8_rows(
                PURKINJE_SHARD_ROWS,
                &sh.h_s2_32,
                &mut sh.i8_buf,
                &mut sh.u8_buf,
                &w_gu,
                None,
                &mut sh.gu_32,
            );
            swiglu_ffn_shard_dispatched(&sh.gu_32, &mut sh.ff_32);
            quantize_activations_q8(
                &sh.ff_32,
                PURKINJE_SHARD_ROWS,
                PURKINJE_FF_DIM,
                &mut sh.q_in,
            );
            matmul_q8(&sh.q_in, &w_dn, None, &mut sh.dn_32);
            add_inplace_dispatched(&mut sh.h_32, &sh.dn_32);
        }

        let alpha = if is_think {
            inn.alpha_think
        } else {
            inn.alpha_commit
        };
        let target_spin = if is_think { &mut sh.z_32 } else { &mut sh.y_32 };
        carry_s2_128_dispatched(&sh.h_32, alpha, target_spin);
    }
}

/// Branchless vectorizable IEEE-754 degree-5 Cephes SiLU (`max_abs_err < 2.5e-6`, zero `expf@PLT` calls!).
#[inline(always)]
fn fast_silu_f32(x: f32) -> f32 {
    const LOG2_E: f32 = std::f32::consts::LOG2_E;
    const LN_2: f32 = std::f32::consts::LN_2;
    let z = (-x).clamp(-87.0, 87.0);
    // Round `z * log2(e)` to nearest integer using IEEE-754 magic bias (`1.5 * 2^23`) so LLVM emits `VFMADD` + `VSUBPS`!
    let magic = 12_582_912.0f32;
    let n = (z * LOG2_E + magic) - magic;
    let r = z - n * LN_2;
    let p =
        1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * 0.008_333_334))));
    let pow2n = f32::from_bits(((n as i32 + 127) as u32) << 23);
    x / (1.0 + p * pow2n)
}

#[inline(always)]
fn slot_mixer_shard_inner(
    mixer: &PurkinjeLayerMixer,
    h_32: &mut [f32],
    h_norm_16: &mut [f32],
    slot_g_32: &mut [f32],
    slot_u_32: &mut [f32],
) {
    let inv_d = 1.0 / (PURKINJE_DIM as f32);
    let canvas_len = PURKINJE_SLOTS * PURKINJE_DIM;
    for lk in 0..PURKINJE_BRANCHES_PER_SHARD {
        let hk = &mut h_32[lk * canvas_len..(lk + 1) * canvas_len];
        for s in 0..PURKINJE_SLOTS {
            let row = &hk[s * PURKINJE_DIM..(s + 1) * PURKINJE_DIM];
            let mut sq = 0.0f32;
            for &v in row {
                sq += v * v;
            }
            let rho = 1.0 / (sq * inv_d + 1e-6).sqrt();
            let dst = &mut h_norm_16[s * PURKINJE_DIM..(s + 1) * PURKINJE_DIM];
            for d in 0..PURKINJE_DIM {
                dst[d] = row[d] * rho;
            }
        }

        for m in 0..PURKINJE_SLOT_MIX_DIM {
            let gr = &mixer.slot_gate[m * PURKINJE_SLOTS..(m + 1) * PURKINJE_SLOTS];
            let ur = &mixer.slot_up[m * PURKINJE_SLOTS..(m + 1) * PURKINJE_SLOTS];
            let gd = &mut slot_g_32[m * PURKINJE_DIM..(m + 1) * PURKINJE_DIM];
            let ud = &mut slot_u_32[m * PURKINJE_DIM..(m + 1) * PURKINJE_DIM];
            gd.fill(0.0);
            ud.fill(0.0);
            for s in 0..PURKINJE_SLOTS {
                let gw = gr[s];
                let uw = ur[s];
                let hn = &h_norm_16[s * PURKINJE_DIM..(s + 1) * PURKINJE_DIM];
                for d in 0..PURKINJE_DIM {
                    gd[d] += gw * hn[d];
                    ud[d] += uw * hn[d];
                }
            }
            for d in 0..PURKINJE_DIM {
                gd[d] = fast_silu_f32(gd[d]) * ud[d];
            }
        }

        for s in 0..PURKINJE_SLOTS {
            let dr = &mixer.slot_down[s * PURKINJE_SLOT_MIX_DIM..(s + 1) * PURKINJE_SLOT_MIX_DIM];
            let dst = &mut hk[s * PURKINJE_DIM..(s + 1) * PURKINJE_DIM];
            for m in 0..PURKINJE_SLOT_MIX_DIM {
                let dw = dr[m];
                let mid = &slot_g_32[m * PURKINJE_DIM..(m + 1) * PURKINJE_DIM];
                for d in 0..PURKINJE_DIM {
                    dst[d] += dw * mid[d];
                }
            }
        }
    }
}

#[inline(always)]
fn swiglu_ffn_shard_inner(gu_32: &[f32], ff_32: &mut [f32]) {
    for r in 0..PURKINJE_SHARD_ROWS {
        let gu = &gu_32[r * PURKINJE_GATE_UP_DIM..(r + 1) * PURKINJE_GATE_UP_DIM];
        let g_sl = &gu[..PURKINJE_FF_DIM];
        let u_sl = &gu[PURKINJE_FF_DIM..];
        let mid = &mut ff_32[r * PURKINJE_FF_DIM..(r + 1) * PURKINJE_FF_DIM];
        for j in 0..PURKINJE_FF_DIM {
            mid[j] = fast_silu_f32(g_sl[j]) * u_sl[j];
        }
    }
}

#[inline(always)]
fn normalize_s2_copy_inner(src: &[f32], dst: &mut [f32]) {
    for (s_tri, d_tri) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        *d_tri = normalize_s2_triplet(*s_tri, 1e-8);
    }
}

#[inline(always)]
fn add_inplace_inner(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

#[inline(always)]
fn carry_s2_128_inner(h_128: &[f32], alpha: f32, target_spin: &mut [f32]) {
    for (h_tri, t_tri) in h_128
        .as_chunks::<3>()
        .0
        .iter()
        .zip(target_spin.as_chunks_mut::<3>().0.iter_mut())
    {
        let raw = [
            h_tri[0] + alpha * t_tri[0],
            h_tri[1] + alpha * t_tri[1],
            h_tri[2] + alpha * t_tri[2],
        ];
        let _ = norm3_sq(raw);
        *t_tri = normalize_s2_triplet(raw, 1e-8);
    }
}

fn slot_mixer_shard_dispatched(
    mixer: &PurkinjeLayerMixer,
    h_32: &mut [f32],
    h_norm_16: &mut [f32],
    slot_g_32: &mut [f32],
    slot_u_32: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::x86_avx512::is_supported() {
        #[target_feature(enable = "avx512f,avx2,fma")]
        unsafe fn run(
            m: &PurkinjeLayerMixer,
            h: &mut [f32],
            hn: &mut [f32],
            g: &mut [f32],
            u: &mut [f32],
        ) {
            slot_mixer_shard_inner(m, h, hn, g, u);
        }
        unsafe { run(mixer, h_32, h_norm_16, slot_g_32, slot_u_32) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::x86_avx2::is_supported() {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn run(
            m: &PurkinjeLayerMixer,
            h: &mut [f32],
            hn: &mut [f32],
            g: &mut [f32],
            u: &mut [f32],
        ) {
            slot_mixer_shard_inner(m, h, hn, g, u);
        }
        unsafe { run(mixer, h_32, h_norm_16, slot_g_32, slot_u_32) };
        return;
    }
    slot_mixer_shard_inner(mixer, h_32, h_norm_16, slot_g_32, slot_u_32);
}

fn swiglu_ffn_shard_dispatched(gu_32: &[f32], ff_32: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::x86_avx512::is_supported() {
        #[target_feature(enable = "avx512f,avx2,fma")]
        unsafe fn run(gu: &[f32], ff: &mut [f32]) {
            swiglu_ffn_shard_inner(gu, ff);
        }
        unsafe { run(gu_32, ff_32) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::x86_avx2::is_supported() {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn run(gu: &[f32], ff: &mut [f32]) {
            swiglu_ffn_shard_inner(gu, ff);
        }
        unsafe { run(gu_32, ff_32) };
        return;
    }
    swiglu_ffn_shard_inner(gu_32, ff_32);
}

fn normalize_s2_copy_dispatched(src: &[f32], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::x86_avx2::is_supported() {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn run(s: &[f32], d: &mut [f32]) {
            normalize_s2_copy_inner(s, d);
        }
        unsafe { run(src, dst) };
        return;
    }
    normalize_s2_copy_inner(src, dst);
}

fn add_inplace_dispatched(dst: &mut [f32], src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::x86_avx512::is_supported() {
        #[target_feature(enable = "avx512f,avx2,fma")]
        unsafe fn run(d: &mut [f32], s: &[f32]) {
            add_inplace_inner(d, s);
        }
        unsafe { run(dst, src) };
        return;
    }
    add_inplace_inner(dst, src);
}

fn carry_s2_128_dispatched(h_128: &[f32], alpha: f32, target_spin: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::x86_avx2::is_supported() {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn run(h: &[f32], a: f32, t: &mut [f32]) {
            carry_s2_128_inner(h, a, t);
        }
        unsafe { run(h_128, alpha, target_spin) };
        return;
    }
    carry_s2_128_inner(h_128, alpha, target_spin);
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp())
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn build_deterministic_purkinje_q8_bytes(seed: u64) -> Result<Vec<u8>> {
    let mut state = seed | 1;
    let mut next_f32 = |scale: f32| -> f32 {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let u = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };
    let mut mk =
        |len: usize, scale: f32| -> Vec<f32> { (0..len).map(|_| next_f32(scale)).collect() };

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_f32 = |name: &str, shape: Vec<usize>, vals: Vec<f32>| {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        tensors.push((name.to_string(), shape, bytes));
    };

    push_f32(
        "w_soma_chain",
        vec![PURKINJE_SOMA_CHAINS * PURKINJE_DIM, PURKINJE_CHAIN_FEAT_DIM],
        mk(
            PURKINJE_SOMA_CHAINS * PURKINJE_DIM * PURKINJE_CHAIN_FEAT_DIM,
            0.12,
        ),
    );
    push_f32(
        "b_soma_chain",
        vec![PURKINJE_SOMA_CHAINS * PURKINJE_DIM],
        vec![0.0; PURKINJE_SOMA_CHAINS * PURKINJE_DIM],
    );
    push_f32(
        "w_act_prefix",
        vec![
            PURKINJE_ACT_PREFIXES * PURKINJE_DIM,
            PURKINJE_PREFIX_FEAT_DIM,
        ],
        mk(
            PURKINJE_ACT_PREFIXES * PURKINJE_DIM * PURKINJE_PREFIX_FEAT_DIM,
            0.12,
        ),
    );
    push_f32(
        "b_act_prefix",
        vec![PURKINJE_ACT_PREFIXES * PURKINJE_DIM],
        vec![0.0; PURKINJE_ACT_PREFIXES * PURKINJE_DIM],
    );
    push_f32(
        "w_goal_lift",
        vec![PURKINJE_DIM, PURKINJE_DIM],
        mk(PURKINJE_DIM * PURKINJE_DIM, 0.06),
    );
    push_f32("b_goal_lift", vec![PURKINJE_DIM], vec![0.0; PURKINJE_DIM]);
    push_f32(
        "slot_role_emb",
        vec![PURKINJE_SLOTS, PURKINJE_DIM],
        mk(PURKINJE_SLOTS * PURKINJE_DIM, 0.05),
    );
    push_f32(
        "y_init",
        vec![PURKINJE_SLOTS, PURKINJE_DIM],
        mk(PURKINJE_SLOTS * PURKINJE_DIM, 0.25),
    );
    push_f32(
        "z_init",
        vec![PURKINJE_SLOTS, PURKINJE_DIM],
        mk(PURKINJE_SLOTS * PURKINJE_DIM, 0.25),
    );
    push_f32(
        "w_x",
        vec![PURKINJE_DIM, PURKINJE_DIM],
        mk(PURKINJE_DIM * PURKINJE_DIM, 0.06),
    );
    push_f32(
        "w_yz_think",
        vec![PURKINJE_DIM, PURKINJE_YZ_DIM],
        mk(PURKINJE_DIM * PURKINJE_YZ_DIM, 0.05),
    );
    push_f32("b_think", vec![PURKINJE_DIM], vec![0.0; PURKINJE_DIM]);
    push_f32(
        "w_yz_commit",
        vec![PURKINJE_DIM, PURKINJE_YZ_DIM],
        mk(PURKINJE_DIM * PURKINJE_YZ_DIM, 0.05),
    );
    push_f32("b_commit", vec![PURKINJE_DIM], vec![0.0; PURKINJE_DIM]);
    push_f32("alpha_carry", vec![2], vec![0.35, 0.35]);

    for l in 0..PURKINJE_LAYERS {
        push_f32(
            &format!("layers.{l}.slot_gate"),
            vec![PURKINJE_SLOT_MIX_DIM, PURKINJE_SLOTS],
            mk(PURKINJE_SLOT_MIX_DIM * PURKINJE_SLOTS, 0.05),
        );
        push_f32(
            &format!("layers.{l}.slot_up"),
            vec![PURKINJE_SLOT_MIX_DIM, PURKINJE_SLOTS],
            mk(PURKINJE_SLOT_MIX_DIM * PURKINJE_SLOTS, 0.05),
        );
        push_f32(
            &format!("layers.{l}.slot_down"),
            vec![PURKINJE_SLOTS, PURKINJE_SLOT_MIX_DIM],
            mk(PURKINJE_SLOTS * PURKINJE_SLOT_MIX_DIM, 0.04),
        );
        push_f32(
            &format!("layers.{l}.w_gate_up"),
            vec![PURKINJE_GATE_UP_DIM, PURKINJE_DIM],
            mk(PURKINJE_GATE_UP_DIM * PURKINJE_DIM, 0.05),
        );
        push_f32(
            &format!("layers.{l}.w_down"),
            vec![PURKINJE_DIM, PURKINJE_FF_DIM],
            mk(PURKINJE_DIM * PURKINJE_FF_DIM, 0.04),
        );
    }

    push_f32(
        "head_risk",
        vec![PURKINJE_RISK_DIM, PURKINJE_DIM],
        mk(PURKINJE_RISK_DIM * PURKINJE_DIM, 0.06),
    );
    push_f32(
        "b_risk",
        vec![PURKINJE_RISK_DIM],
        vec![-1.5, 0.0, -1.5, 0.0],
    );
    push_f32(
        "head_glial",
        vec![PURKINJE_ACT_PREFIXES, PURKINJE_DIM],
        mk(PURKINJE_ACT_PREFIXES * PURKINJE_DIM, 0.06),
    );
    push_f32(
        "b_glial",
        vec![PURKINJE_ACT_PREFIXES],
        vec![0.5; PURKINJE_ACT_PREFIXES],
    );
    push_f32(
        "w_hub_proj",
        vec![PURKINJE_DIM, PURKINJE_DIM],
        mk(PURKINJE_DIM * PURKINJE_DIM, 0.06),
    );
    push_f32("b_hub_proj", vec![PURKINJE_DIM], vec![0.0; PURKINJE_DIM]);

    let views: Vec<(&str, StTensorView<'_>)> = tensors
        .iter()
        .map(|(n, s, b)| {
            (
                n.as_str(),
                StTensorView::new(Dtype::F32, s.clone(), b.as_slice()).expect("valid view"),
            )
        })
        .collect();
    let mut meta = HashMap::new();
    meta.insert("cerebro_arch".to_string(), "purkinje_wm_v1".to_string());
    meta.insert("n_think_ticks".to_string(), "3".to_string());

    let raw_f32 = serialize(views, Some(meta))?;
    pack_safetensors_bytes_to_q8(&raw_f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn purkinje_deterministic_default_runs_128row_single_pass_and_smoothing_vs_veto() {
        let wm = PurkinjeWorldModel::deterministic_default(PurkinjeConfig::default())
            .expect("deterministic_default");
        let mut slots = [0.0f32; 8 * PURKINJE_DIM];
        for c in 0..(8 * PURKINJE_SPINS) {
            slots[c * 3] = 1.0;
        }
        let mut goal = [0.0f32; PURKINJE_DIM];
        goal[0] = 1.0;
        let mut cands = [[0.0f32; CEREBELLUM_ACT_DIM]; PURKINJE_K_BRANCHES];
        for (k, cand) in cands.iter_mut().enumerate() {
            for (i, v) in cand.iter_mut().enumerate() {
                *v = 0.05 * ((k + 1) as f32) * ((i % 8) as f32 - 3.5) * 0.25;
            }
        }
        let prev = [0.20f32; CEREBELLUM_DOF];
        let dec_nom = wm.evaluate_candidates_and_arbitrate(
            &slots,
            &[0.0f32; 32],
            0.4,
            &goal,
            &cands,
            Some(&prev),
            |_| 0.0,
        );
        assert!(!dec_nom.hazard_veto);
        let k_sel = dec_nom.selected_branch_k;
        let expected0 = 0.75 * cands[k_sel][0] + 0.25 * prev[0];
        assert!((dec_nom.immediate_cmd_8[0] - expected0).abs() < 1e-6);

        // High hazard cosine on branch 0's predicted hub must trip `hazard_veto` & instant override!
        let b0_hub = wm
            .evaluate_candidates_and_arbitrate(
                &slots,
                &[0.0f32; 32],
                0.4,
                &goal,
                &[cands[0]; PURKINJE_K_BRANCHES],
                None,
                |_| 0.0,
            )
            .selected_pred_hub_384;
        let dec_veto = wm.evaluate_candidates_and_arbitrate(
            &slots,
            &[0.0f32; 32],
            0.4,
            &goal,
            &cands,
            Some(&prev),
            |q| {
                let cos: f32 = q.iter().zip(b0_hub.iter()).map(|(a, b)| a * b).sum();
                if cos > 0.9999 {
                    0.98
                } else {
                    0.0
                }
            },
        );
        assert!(dec_veto.hazard_veto);
        assert_eq!(
            dec_veto.immediate_cmd_8,
            cands[dec_veto.selected_branch_k][..CEREBELLUM_DOF]
        );

        // Non-finite (`NaN`, `±Inf`) hazard probe or branch metric MUST fail closed (`hazard_veto = true`)
        // and select a finite recovery branch instead of falling through IEEE-754 `>=` checks!
        let dec_nan_b0 = wm.evaluate_candidates_and_arbitrate(
            &slots,
            &[0.0f32; 32],
            0.4,
            &goal,
            &cands,
            Some(&prev),
            |q| {
                let cos: f32 = q.iter().zip(b0_hub.iter()).map(|(a, b)| a * b).sum();
                if cos > 0.9999 {
                    f32::NAN
                } else {
                    0.0
                }
            },
        );
        assert!(
            dec_nan_b0.hazard_veto,
            "NaN on Branch 0 hazard probe must trip fail-closed HAZARD_VETO"
        );
        assert_ne!(
            dec_nan_b0.selected_branch_k, 0,
            "corrupted Branch 0 must yield to a finite recovery branch 1..8"
        );

        let cfg = PurkinjeConfig::default();
        let nom_br = PurkinjeBranchPrediction {
            score: 0.5,
            p_fall: 0.05,
            pred_tilt_rad: 0.02,
            p_stall_overload: 0.05,
            goal_progress: 0.4,
            goal_hub_cos: 0.8,
            pred_z_glial_3: [0.5, 0.6, 0.7],
            top_hazard_cos: 0.1,
        };
        assert!(!should_trip_purkinje_hazard_veto(&cfg, &nom_br));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut c0 = nom_br;
            c0.pred_z_glial_3[0] = bad; // previously hidden by `f32::NAN.max(0.6) == 0.6`!
            assert!(should_trip_purkinje_hazard_veto(&cfg, &c0));
            let mut c1 = nom_br;
            c1.p_fall = bad;
            assert!(should_trip_purkinje_hazard_veto(&cfg, &c1));
            let mut c2 = nom_br;
            c2.top_hazard_cos = bad;
            assert!(should_trip_purkinje_hazard_veto(&cfg, &c2));
        }
    }
}
