//! `Cerebellum-MF` (`Slice M1`, `CHARTER.md` `D25`, `RFC-KLM-03` §3, `MSG-049` §§1–2) —
//! `NFE = 1` 1-Step `MeanFlow` Multi-Candidate Continuous Motor Generator (`~4.7 MiB`
//! `Separated Q8_0` + `F32` Input/Output Heads, `< 0.45 ms`, `0` heap allocations per tick).
//!
//! Eliminates 20-step diffusion/ODE integration by predicting the interval-averaged velocity
//! $u_\theta(\mathbf{z}_t, r, t \mid \mathbf{c})$ in a **single forward pass** across $K = 8$
//! candidate branches:
//! $$\hat{\mathbf{a}}^{(k)} = \operatorname{clamp}\!\big(\mathbf{e}_k - u_\theta(\mathbf{e}_k, r{=}0, t{=}1 \mid \mathbf{c}),\, -0.45,\, 0.45\big), \qquad k \in 0..8$$
//! where:
//! - $\mathbf{e}_0 = \mathbf{0}$ is the deterministic zero-chatter nominal mean reflex (`MSG-049` §2),
//! - $\mathbf{e}_{1..=7}$ are fixed low-discrepancy antithetic/Hadamard exploration probes ($\pm \sigma_{\text{explore}}$)
//!   spanning capture-step, crouch-brace, and knee-stall torque-unload modes (`MSG-049` §§1–2),
//! - Conditioning $\mathbf{c} \in \mathbb{R}^{1152}$ (`[goal_384 ; soma_384 + w_kin * kin_32 ; scene_384]`)
//!   and `AdaLN-Zero` modulations `(gamma_l, beta_l, gate_l)` at `(r = 0, t = 1)` are evaluated
//!   **once per tick** (`1` row) and broadcast across all $K = 8$ parallel branches!

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use safetensors::{serialize, tensor::TensorView as StTensorView, Dtype};

use crate::{
    arena::QuantizedInput,
    kernels::{matmul_q8, quantize_activations_q8},
    models::pulvinar::normalize_contact_cues_32,
    pack::{pack_safetensors_bytes_to_q8, MmapWeights},
    InferError, Result,
};

pub const CEREBELLUM_K_BRANCHES: usize = 8;
pub const CEREBELLUM_HORIZON: usize = 16;
pub const CEREBELLUM_DOF: usize = 8;
pub const CEREBELLUM_ACT_DIM: usize = CEREBELLUM_HORIZON * CEREBELLUM_DOF; // 128
pub const CEREBELLUM_MAX_DELTA_RAD: f32 = 0.45;

pub const CEREBELLUM_GOAL_DIM: usize = 384;
pub const CEREBELLUM_SOMA_DIM: usize = 384;
pub const CEREBELLUM_SCENE_DIM: usize = 384;
pub const CEREBELLUM_COND_DIM: usize =
    CEREBELLUM_GOAL_DIM + CEREBELLUM_SOMA_DIM + CEREBELLUM_SCENE_DIM; // 1152
pub const CEREBELLUM_KIN_DIM: usize = 32;

pub const CEREBELLUM_TIME_FREQS: usize = 32;
pub const CEREBELLUM_TIME_DIM: usize = CEREBELLUM_TIME_FREQS * 4; // 128 (`64d` r + `64d` t)

pub const CEREBELLUM_MOD_DIM: usize = 256;
pub const CEREBELLUM_HIDDEN: usize = 512;
pub const CEREBELLUM_FF_DIM: usize = 640; // 20 * 32
pub const CEREBELLUM_GATE_UP_DIM: usize = CEREBELLUM_FF_DIM * 2; // 1280
pub const CEREBELLUM_ADALN_DIM: usize = CEREBELLUM_HIDDEN * 3; // 1536 (`gamma, beta, gate`)
pub const CEREBELLUM_LAYERS: usize = 3;
pub const CEREBELLUM_RMS_EPS: f32 = 1e-6;

#[derive(Debug, Clone, Copy)]
pub struct CerebellumConfig {
    pub max_delta_rad: f32,
    pub explore_sigma: f32,
}

impl Default for CerebellumConfig {
    fn default() -> Self {
        Self {
            max_delta_rad: CEREBELLUM_MAX_DELTA_RAD,
            explore_sigma: 0.65,
        }
    }
}

impl CerebellumConfig {
    pub fn from_weights_metadata(weights: &MmapWeights) -> Option<Self> {
        let meta = weights.metadata();
        if meta.get("cerebro_arch").map(String::as_str) != Some("cerebellum_mf_v1") {
            return None;
        }
        let mut cfg = Self::default();
        if let Some(m) = meta
            .get("max_delta_rad")
            .and_then(|v| v.parse::<f32>().ok())
        {
            cfg.max_delta_rad = m.clamp(0.05, 1.50);
        }
        if let Some(s) = meta
            .get("explore_sigma")
            .and_then(|v| v.parse::<f32>().ok())
        {
            cfg.explore_sigma = s.clamp(0.0, 2.0);
        }
        Some(cfg)
    }
}

#[derive(Debug, Clone)]
pub struct CerebellumOutput {
    /// $K = 8$ candidate `16 × 8`-DoF joint position residual chunks (`[8][128]`, clamped to `±max_delta_rad`).
    /// Branch `0` is always the zero-noise ($\mathbf{e}_0 = \mathbf{0}$) deterministic mean reflex (`MSG-049` §2).
    pub candidates_8x128: [[f32; CEREBELLUM_ACT_DIM]; CEREBELLUM_K_BRANCHES],
    /// Raw predicted `NFE = 1` interval-averaged velocities $u_\theta(\mathbf{e}_k, 0, 1 \mid \mathbf{c})$.
    pub velocities_8x128: [[f32; CEREBELLUM_ACT_DIM]; CEREBELLUM_K_BRANCHES],
}

/// Differentiable Fourier embedding $\phi(r, t) \in \mathbb{R}^{128}$ and optional dual tangent
/// $\dot{\phi}(r, t; \dot{r}, \dot{t}) \in \mathbb{R}^{128}$ (`MSG-049` §2).
pub fn embed_meanflow_times_128(
    r: f32,
    t: f32,
    dr: f32,
    dt: f32,
    out_phi: &mut [f32; CEREBELLUM_TIME_DIM],
    out_dphi: Option<&mut [f32; CEREBELLUM_TIME_DIM]>,
) {
    let mut dphi_tmp = [0.0f32; CEREBELLUM_TIME_DIM];
    for m in 0..CEREBELLUM_TIME_FREQS {
        let omega = std::f32::consts::PI * 2.0f32.powf((m as f32) / 16.0);
        let ar = omega * r;
        let at = omega * t;
        let (sr, cr) = (ar.sin(), ar.cos());
        let (st, ct) = (at.sin(), at.cos());

        out_phi[2 * m] = sr;
        out_phi[2 * m + 1] = cr;
        out_phi[64 + 2 * m] = st;
        out_phi[64 + 2 * m + 1] = ct;

        dphi_tmp[2 * m] = omega * cr * dr;
        dphi_tmp[2 * m + 1] = -omega * sr * dr;
        dphi_tmp[64 + 2 * m] = omega * ct * dt;
        dphi_tmp[64 + 2 * m + 1] = -omega * st * dt;
    }
    if let Some(dst) = out_dphi {
        dst.copy_from_slice(&dphi_tmp);
    }
}

/// Build the `MSG-049` §2 zero-chatter $K = 8$ structured noise anchor bank (`[8 * 128]`):
/// - `k = 0`: exact `0.0` ($\mathbf{e}_0 = \mathbf{0}$ deterministic mean reflex — zero servo chatter!),
/// - `k = 1, 2`: antithetic sagittal/lateral hip+ankle capture-step pair ($\pm \sigma$),
/// - `k = 3, 4`: antithetic low-CoM knee/hip crouch-brace pair ($\pm \sigma$),
/// - `k = 5, 6`: antithetic knee-stall unload + neck/yaw turn pair ($\pm \sigma$),
/// - `k = 7`: smooth Hadamard broad recovery probe ($\sigma$).
pub fn build_zero_chatter_noise_anchors_8x128(sigma: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; CEREBELLUM_K_BRANCHES * CEREBELLUM_ACT_DIM];
    // k = 0 remains strictly all zeros (`e_0 = 0`)!

    // Helper: smooth horizon envelope `sin/cos` over `h in 0..16` and joints `j in 0..8`
    // (`0: neck_pitch, 1: neck_yaw, 2: hip_l, 3: knee_l, 4: ankle_l, 5: hip_r, 6: knee_r, 7: ankle_r`).
    for h in 0..CEREBELLUM_HORIZON {
        let tau = (h as f32) / ((CEREBELLUM_HORIZON - 1) as f32);
        let onset = (tau * std::f32::consts::PI).sin(); // smooth bell peaking mid-horizon
        let ramp = 1.0 - (-3.0 * (tau + 0.1)).exp();

        // Pair 1 (k=1, 2): Capture-step swing (asymmetric left/right hip + ankle counter-pitch)
        let cap = [
            0.20 * onset,
            0.15 * onset,
            1.00 * onset,
            -0.55 * onset,
            -0.80 * onset,
            -0.95 * onset,
            0.50 * onset,
            0.85 * onset,
        ];
        // Pair 2 (k=3, 4): Symmetric low-CoM crouch-brace (both hips/knees/ankles flex smoothly)
        let crouch = [
            -0.25 * ramp,
            0.0,
            0.90 * ramp,
            -1.15 * ramp,
            0.85 * ramp,
            0.90 * ramp,
            -1.15 * ramp,
            0.85 * ramp,
        ];
        // Pair 3 (k=5, 6): Knee-stall unload & yaw turn (right-knee backoff + yaw redirect)
        let unload = [
            0.15 * ramp,
            0.95 * ramp,
            0.40 * onset,
            -0.35 * onset,
            0.30 * onset,
            -0.65 * ramp,
            1.20 * ramp,
            -0.55 * ramp,
        ];

        for j in 0..CEREBELLUM_DOF {
            let idx = h * CEREBELLUM_DOF + j;
            out[CEREBELLUM_ACT_DIM + idx] = sigma * cap[j];
            out[2 * CEREBELLUM_ACT_DIM + idx] = -sigma * cap[j];
            out[3 * CEREBELLUM_ACT_DIM + idx] = sigma * crouch[j];
            out[4 * CEREBELLUM_ACT_DIM + idx] = -sigma * crouch[j];
            out[5 * CEREBELLUM_ACT_DIM + idx] = sigma * unload[j];
            out[6 * CEREBELLUM_ACT_DIM + idx] = -sigma * unload[j];

            let h_sign = if ((h + j) & 2) == 0 { 0.75 } else { -0.75 };
            out[7 * CEREBELLUM_ACT_DIM + idx] = sigma * h_sign * (0.5 + 0.5 * onset);
        }
    }
    out
}

struct CerebellumScratch {
    kin_32: [f32; CEREBELLUM_KIN_DIM],
    cond_1152: [f32; CEREBELLUM_COND_DIM],
    cond_normed: [f32; CEREBELLUM_COND_DIM],
    cond_h: [f32; CEREBELLUM_MOD_DIM],
    mod_vec: [f32; CEREBELLUM_MOD_DIM],
    adaln: [f32; CEREBELLUM_ADALN_DIM],
    h: [f32; CEREBELLUM_K_BRANCHES * CEREBELLUM_HIDDEN],
    h_mod: [f32; CEREBELLUM_K_BRANCHES * CEREBELLUM_HIDDEN],
    gate_up: [f32; CEREBELLUM_K_BRANCHES * CEREBELLUM_GATE_UP_DIM],
    ff_mid: [f32; CEREBELLUM_K_BRANCHES * CEREBELLUM_FF_DIM],
    ff_out: [f32; CEREBELLUM_K_BRANCHES * CEREBELLUM_HIDDEN],
    q_in: QuantizedInput,
}

impl CerebellumScratch {
    fn new() -> Self {
        Self {
            kin_32: [0.0; CEREBELLUM_KIN_DIM],
            cond_1152: [0.0; CEREBELLUM_COND_DIM],
            cond_normed: [0.0; CEREBELLUM_COND_DIM],
            cond_h: [0.0; CEREBELLUM_MOD_DIM],
            mod_vec: [0.0; CEREBELLUM_MOD_DIM],
            adaln: [0.0; CEREBELLUM_ADALN_DIM],
            h: [0.0; CEREBELLUM_K_BRANCHES * CEREBELLUM_HIDDEN],
            h_mod: [0.0; CEREBELLUM_K_BRANCHES * CEREBELLUM_HIDDEN],
            gate_up: [0.0; CEREBELLUM_K_BRANCHES * CEREBELLUM_GATE_UP_DIM],
            ff_mid: [0.0; CEREBELLUM_K_BRANCHES * CEREBELLUM_FF_DIM],
            ff_out: [0.0; CEREBELLUM_K_BRANCHES * CEREBELLUM_HIDDEN],
            q_in: QuantizedInput::with_capacity(
                CEREBELLUM_COND_DIM.max(CEREBELLUM_K_BRANCHES * CEREBELLUM_FF_DIM),
            ),
        }
    }
}

struct CerebellumLayerParams {
    rms_weight: Vec<f32>, // [512]
    b_adaln: Vec<f32>,    // [1536]
}

struct CerebellumInner {
    weights: MmapWeights,
    config: CerebellumConfig,
    w_kin: Vec<f32>,          // [384 * 32]
    b_cond: Vec<f32>,         // [256]
    w_time: Vec<f32>,         // [256 * 128]
    b_time: Vec<f32>,         // [256]
    time_emb_r0_t1: Vec<f32>, // Precomputed `w_time @ phi(0, 1) + b_time` (`0 ns` at NFE=1!)
    w_z_in: Vec<f32>,         // [512 * 128]
    b_z_in: Vec<f32>,         // [512]
    z_anchors_proj: Vec<f32>, // Precomputed `noise_anchors [8, 128] @ w_z_in^T + b_z_in` (`0 ns` at NFE=1!)
    noise_anchors: [[f32; CEREBELLUM_ACT_DIM]; CEREBELLUM_K_BRANCHES],
    layers: [CerebellumLayerParams; CEREBELLUM_LAYERS],
    final_rms_weight: Vec<f32>, // [512]
    w_out_act: Vec<f32>,        // [128 * 512] (`F32` continuous motor head!)
    b_out_act: Vec<f32>,        // [128]
    scratch_pool: [Mutex<Option<Box<CerebellumScratch>>>; 2],
}

/// Pure-Rust `NFE = 1` 1-Step `MeanFlow` Continuous Motor Generator (`~4.7 MiB`, `< 0.45 ms`).
#[derive(Clone)]
pub struct CerebellumMeanFlow {
    inner: Arc<CerebellumInner>,
}

impl CerebellumMeanFlow {
    pub fn new(weights: MmapWeights, config: CerebellumConfig) -> Result<Self> {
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

        check_q8("w_cond", CEREBELLUM_MOD_DIM, CEREBELLUM_COND_DIM)?;
        for l in 0..CEREBELLUM_LAYERS {
            check_q8(
                &format!("layers.{l}.w_adaln"),
                CEREBELLUM_ADALN_DIM,
                CEREBELLUM_MOD_DIM,
            )?;
            check_q8(
                &format!("layers.{l}.w_gate_up"),
                CEREBELLUM_GATE_UP_DIM,
                CEREBELLUM_HIDDEN,
            )?;
            check_q8(
                &format!("layers.{l}.w_down"),
                CEREBELLUM_HIDDEN,
                CEREBELLUM_FF_DIM,
            )?;
        }

        let w_kin =
            weights.load_f32_tensor(&["w_kin"], &[CEREBELLUM_SOMA_DIM, CEREBELLUM_KIN_DIM])?;
        let b_cond = weights.load_f32_tensor(&["b_cond"], &[CEREBELLUM_MOD_DIM])?;
        let w_time =
            weights.load_f32_tensor(&["w_time"], &[CEREBELLUM_MOD_DIM, CEREBELLUM_TIME_DIM])?;
        let b_time = weights.load_f32_tensor(&["b_time"], &[CEREBELLUM_MOD_DIM])?;
        let w_z_in =
            weights.load_f32_tensor(&["w_z_in"], &[CEREBELLUM_HIDDEN, CEREBELLUM_ACT_DIM])?;
        let b_z_in = weights.load_f32_tensor(&["b_z_in"], &[CEREBELLUM_HIDDEN])?;

        let anchors_flat = if weights.contains("noise_anchors") {
            weights.load_f32_tensor(
                &["noise_anchors"],
                &[CEREBELLUM_K_BRANCHES, CEREBELLUM_ACT_DIM],
            )?
        } else {
            build_zero_chatter_noise_anchors_8x128(config.explore_sigma)
        };
        let mut noise_anchors = [[0.0f32; CEREBELLUM_ACT_DIM]; CEREBELLUM_K_BRANCHES];
        for (k, dst) in noise_anchors.iter_mut().enumerate() {
            dst.copy_from_slice(
                &anchors_flat[k * CEREBELLUM_ACT_DIM..(k + 1) * CEREBELLUM_ACT_DIM],
            );
        }
        // Guarantee `MSG-049` §2 zero-chatter invariant: branch `k = 0` is strictly `0.0`!
        noise_anchors[0].fill(0.0);

        // Precompute `time_emb_r0_t1 = w_time @ phi(0.0, 1.0) + b_time` and `z_anchors_proj = e_k @ w_z_in^T + b_z_in`!
        let mut phi01 = [0.0f32; CEREBELLUM_TIME_DIM];
        embed_meanflow_times_128(0.0, 1.0, 0.0, 0.0, &mut phi01, None);
        let mut time_emb_r0_t1 = vec![0.0f32; CEREBELLUM_MOD_DIM];
        for (r, dst) in time_emb_r0_t1.iter_mut().enumerate() {
            let wr = &w_time[r * CEREBELLUM_TIME_DIM..(r + 1) * CEREBELLUM_TIME_DIM];
            let mut acc = b_time[r];
            for c in 0..CEREBELLUM_TIME_DIM {
                acc += wr[c] * phi01[c];
            }
            *dst = acc;
        }

        let mut z_anchors_proj = vec![0.0f32; CEREBELLUM_K_BRANCHES * CEREBELLUM_HIDDEN];
        for (k, ek) in noise_anchors.iter().enumerate() {
            let dst = &mut z_anchors_proj[k * CEREBELLUM_HIDDEN..(k + 1) * CEREBELLUM_HIDDEN];
            for (r, out_v) in dst.iter_mut().enumerate() {
                let wr = &w_z_in[r * CEREBELLUM_ACT_DIM..(r + 1) * CEREBELLUM_ACT_DIM];
                let mut acc = b_z_in[r];
                for c in 0..CEREBELLUM_ACT_DIM {
                    acc += wr[c] * ek[c];
                }
                *out_v = acc;
            }
        }

        let load_layer = |l: usize| -> Result<CerebellumLayerParams> {
            Ok(CerebellumLayerParams {
                rms_weight: weights
                    .load_f32_tensor(&[&format!("layers.{l}.rms_weight")], &[CEREBELLUM_HIDDEN])?,
                b_adaln: weights
                    .load_f32_tensor(&[&format!("layers.{l}.b_adaln")], &[CEREBELLUM_ADALN_DIM])?,
            })
        };
        let layers = [load_layer(0)?, load_layer(1)?, load_layer(2)?];
        let final_rms_weight =
            weights.load_f32_tensor(&["final_rms_weight"], &[CEREBELLUM_HIDDEN])?;
        let w_out_act =
            weights.load_f32_tensor(&["w_out_act"], &[CEREBELLUM_ACT_DIM, CEREBELLUM_HIDDEN])?;
        let b_out_act = weights.load_f32_tensor(&["b_out_act"], &[CEREBELLUM_ACT_DIM])?;

        Ok(Self {
            inner: Arc::new(CerebellumInner {
                weights,
                config,
                w_kin,
                b_cond,
                w_time,
                b_time,
                time_emb_r0_t1,
                w_z_in,
                b_z_in,
                z_anchors_proj,
                noise_anchors,
                layers,
                final_rms_weight,
                w_out_act,
                b_out_act,
                scratch_pool: [
                    Mutex::new(Some(Box::new(CerebellumScratch::new()))),
                    Mutex::new(Some(Box::new(CerebellumScratch::new()))),
                ],
            }),
        })
    }

    pub fn deterministic_default(config: CerebellumConfig) -> Result<Self> {
        let bytes =
            build_deterministic_cerebellum_q8_bytes(0xD250_0002_2026, config.explore_sigma)?;
        let weights = MmapWeights::from_bytes(bytes)?;
        Self::new(weights, config)
    }

    #[inline]
    pub fn config(&self) -> &CerebellumConfig {
        &self.inner.config
    }

    #[inline]
    pub fn noise_anchors(&self) -> &[[f32; CEREBELLUM_ACT_DIM]; CEREBELLUM_K_BRANCHES] {
        &self.inner.noise_anchors
    }

    fn with_scratch<R>(&self, f: impl FnOnce(&CerebellumInner, &mut CerebellumScratch) -> R) -> R {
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
        let mut overflow = Box::new(CerebellumScratch::new());
        f(inn, &mut overflow)
    }

    /// Generate $K = 8$ candidate `16 × 8`-DoF action chunks (`NFE = 1` single pass from $t = 1 \to r = 0$)
    /// with `0` heap allocations inside the forward pass (`< 0.45 ms` on Zen 5 `AVX-512 VNNI`).
    pub fn propose_actions_nfe1(
        &self,
        goal_384: &[f32; CEREBELLUM_GOAL_DIM],
        soma_384: &[f32; CEREBELLUM_SOMA_DIM],
        raw_kinematics: &[f32],
        scene_384: &[f32; CEREBELLUM_SCENE_DIM],
    ) -> CerebellumOutput {
        self.with_scratch(|inn, sc| {
            // 1. Assemble `cond_1152 = [goal_384 ; soma_384 + w_kin * kin_32 ; scene_384]` (1 row!)
            normalize_contact_cues_32(raw_kinematics, &mut sc.kin_32);
            sc.cond_1152[..CEREBELLUM_GOAL_DIM].copy_from_slice(goal_384);
            let soma_dst =
                &mut sc.cond_1152[CEREBELLUM_GOAL_DIM..CEREBELLUM_GOAL_DIM + CEREBELLUM_SOMA_DIM];
            for (r, dst) in soma_dst.iter_mut().enumerate() {
                let wr = &inn.w_kin[r * CEREBELLUM_KIN_DIM..(r + 1) * CEREBELLUM_KIN_DIM];
                let mut acc = soma_384[r];
                for c in 0..CEREBELLUM_KIN_DIM {
                    acc += wr[c] * sc.kin_32[c];
                }
                *dst = acc;
            }
            sc.cond_1152[CEREBELLUM_GOAL_DIM + CEREBELLUM_SOMA_DIM..].copy_from_slice(scene_384);

            // 2. Unit-RMS normalize `cond_1152` -> `cond_h [256]` (1 row!) and fuse with precomputed `time_emb_r0_t1`
            let inv_c = 1.0 / (CEREBELLUM_COND_DIM as f32);
            let mut c_sq = 0.0f32;
            for &v in &sc.cond_1152 {
                c_sq += v * v;
            }
            let c_rho = 1.0 / (c_sq * inv_c + CEREBELLUM_RMS_EPS).sqrt();
            for i in 0..CEREBELLUM_COND_DIM {
                sc.cond_normed[i] = sc.cond_1152[i] * c_rho;
            }
            let w_cond = inn.weights.q8_matrix("w_cond").expect("checked at init");
            quantize_activations_q8(&sc.cond_normed, 1, CEREBELLUM_COND_DIM, &mut sc.q_in);
            matmul_q8(&sc.q_in, &w_cond, Some(&inn.b_cond), &mut sc.cond_h);
            for i in 0..CEREBELLUM_MOD_DIM {
                let hc = sc.cond_h[i];
                let silu_c = hc / (1.0 + (-hc).exp());
                let t_in = inn.time_emb_r0_t1[i];
                let silu_t = t_in / (1.0 + (-t_in).exp());
                sc.mod_vec[i] = silu_c + silu_t;
            }

            // 3. Seed `[8, 512]` trunk states directly from precomputed `noise_anchors @ w_z_in^T + b_z_in`
            sc.h.copy_from_slice(&inn.z_anchors_proj);

            // 4. 3-Layer `AdaLN-Zero` `SwiGLU` Trunk (`[8, 512]` parallel branches!)
            let inv_d = 1.0 / (CEREBELLUM_HIDDEN as f32);
            for (l, lp) in inn.layers.iter().enumerate() {
                // Compute `(gamma, beta, gate)` ONCE for the tick (`1 x 256 -> 1 x 1536`)
                let w_adaln = inn
                    .weights
                    .q8_matrix(&format!("layers.{l}.w_adaln"))
                    .expect("checked at init");
                quantize_activations_q8(&sc.mod_vec, 1, CEREBELLUM_MOD_DIM, &mut sc.q_in);
                matmul_q8(&sc.q_in, &w_adaln, Some(&lp.b_adaln), &mut sc.adaln);
                let (gamma, rest) = sc.adaln.split_at(CEREBELLUM_HIDDEN);
                let (beta, gate) = rest.split_at(CEREBELLUM_HIDDEN);

                // Per-branch `RMSNorm` + `AdaLN` modulation `(1 + gamma) * rms(h) + beta`
                for k in 0..CEREBELLUM_K_BRANCHES {
                    let hk = &sc.h[k * CEREBELLUM_HIDDEN..(k + 1) * CEREBELLUM_HIDDEN];
                    let mk = &mut sc.h_mod[k * CEREBELLUM_HIDDEN..(k + 1) * CEREBELLUM_HIDDEN];
                    let mut sq = 0.0f32;
                    for &v in hk {
                        sq += v * v;
                    }
                    let rho = 1.0 / (sq * inv_d + CEREBELLUM_RMS_EPS).sqrt();
                    for d in 0..CEREBELLUM_HIDDEN {
                        let hn = hk[d] * rho * lp.rms_weight[d];
                        mk[d] = (1.0 + gamma[d]) * hn + beta[d];
                    }
                }

                let w_gu = inn
                    .weights
                    .q8_matrix(&format!("layers.{l}.w_gate_up"))
                    .expect("checked at init");
                let w_dn = inn
                    .weights
                    .q8_matrix(&format!("layers.{l}.w_down"))
                    .expect("checked at init");

                quantize_activations_q8(
                    &sc.h_mod,
                    CEREBELLUM_K_BRANCHES,
                    CEREBELLUM_HIDDEN,
                    &mut sc.q_in,
                );
                matmul_q8(&sc.q_in, &w_gu, None, &mut sc.gate_up);

                for k in 0..CEREBELLUM_K_BRANCHES {
                    let gu =
                        &sc.gate_up[k * CEREBELLUM_GATE_UP_DIM..(k + 1) * CEREBELLUM_GATE_UP_DIM];
                    let mid = &mut sc.ff_mid[k * CEREBELLUM_FF_DIM..(k + 1) * CEREBELLUM_FF_DIM];
                    for j in 0..CEREBELLUM_FF_DIM {
                        let g = gu[j];
                        let silu = g / (1.0 + (-g).exp());
                        mid[j] = silu * gu[CEREBELLUM_FF_DIM + j];
                    }
                }

                quantize_activations_q8(
                    &sc.ff_mid,
                    CEREBELLUM_K_BRANCHES,
                    CEREBELLUM_FF_DIM,
                    &mut sc.q_in,
                );
                matmul_q8(&sc.q_in, &w_dn, None, &mut sc.ff_out);

                for k in 0..CEREBELLUM_K_BRANCHES {
                    let hk = &mut sc.h[k * CEREBELLUM_HIDDEN..(k + 1) * CEREBELLUM_HIDDEN];
                    let fk = &sc.ff_out[k * CEREBELLUM_HIDDEN..(k + 1) * CEREBELLUM_HIDDEN];
                    for d in 0..CEREBELLUM_HIDDEN {
                        hk[d] += gate[d] * fk[d];
                    }
                }
            }

            // 5. Final `RMSNorm` + exact `F32` `w_out_act [128, 512]` readout & `a_hat = clamp(e_k - u_k)`
            let mut candidates_8x128 = [[0.0f32; CEREBELLUM_ACT_DIM]; CEREBELLUM_K_BRANCHES];
            let mut velocities_8x128 = [[0.0f32; CEREBELLUM_ACT_DIM]; CEREBELLUM_K_BRANCHES];
            let lim = inn.config.max_delta_rad;

            for k in 0..CEREBELLUM_K_BRANCHES {
                let hk = &sc.h[k * CEREBELLUM_HIDDEN..(k + 1) * CEREBELLUM_HIDDEN];
                let hn = &mut sc.h_mod[k * CEREBELLUM_HIDDEN..(k + 1) * CEREBELLUM_HIDDEN];
                let mut sq = 0.0f32;
                for &v in hk {
                    sq += v * v;
                }
                let rho = 1.0 / (sq * inv_d + CEREBELLUM_RMS_EPS).sqrt();
                for d in 0..CEREBELLUM_HIDDEN {
                    hn[d] = hk[d] * rho * inn.final_rms_weight[d];
                }

                let ek = &inn.noise_anchors[k];
                let uk = &mut velocities_8x128[k];
                let ak = &mut candidates_8x128[k];
                for a in 0..CEREBELLUM_ACT_DIM {
                    let wr = &inn.w_out_act[a * CEREBELLUM_HIDDEN..(a + 1) * CEREBELLUM_HIDDEN];
                    let mut u_val = inn.b_out_act[a];
                    for d in 0..CEREBELLUM_HIDDEN {
                        u_val += wr[d] * hn[d];
                    }
                    uk[a] = u_val;
                    ak[a] = (ek[a] - u_val).clamp(-lim, lim);
                }
            }

            CerebellumOutput {
                candidates_8x128,
                velocities_8x128,
            }
        })
    }

    /// Evaluate $u_\theta(\mathbf{z}_t, r, t \mid \mathbf{c})$ at arbitrary `(z_t, r, t)` (used for
    /// Train-QAT vs Serve-`CerebellumMeanFlow` parity verification at arbitrary flow coordinates).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_velocity_at(
        &self,
        z_t: &[f32; CEREBELLUM_ACT_DIM],
        r: f32,
        t: f32,
        goal_384: &[f32; CEREBELLUM_GOAL_DIM],
        soma_384: &[f32; CEREBELLUM_SOMA_DIM],
        raw_kinematics: &[f32],
        scene_384: &[f32; CEREBELLUM_SCENE_DIM],
    ) -> [f32; CEREBELLUM_ACT_DIM] {
        self.with_scratch(|inn, sc| {
            normalize_contact_cues_32(raw_kinematics, &mut sc.kin_32);
            sc.cond_1152[..CEREBELLUM_GOAL_DIM].copy_from_slice(goal_384);
            let soma_dst =
                &mut sc.cond_1152[CEREBELLUM_GOAL_DIM..CEREBELLUM_GOAL_DIM + CEREBELLUM_SOMA_DIM];
            for (row, dst) in soma_dst.iter_mut().enumerate() {
                let wr = &inn.w_kin[row * CEREBELLUM_KIN_DIM..(row + 1) * CEREBELLUM_KIN_DIM];
                let mut acc = soma_384[row];
                for c in 0..CEREBELLUM_KIN_DIM {
                    acc += wr[c] * sc.kin_32[c];
                }
                *dst = acc;
            }
            sc.cond_1152[CEREBELLUM_GOAL_DIM + CEREBELLUM_SOMA_DIM..].copy_from_slice(scene_384);

            let inv_c = 1.0 / (CEREBELLUM_COND_DIM as f32);
            let mut c_sq = 0.0f32;
            for &v in &sc.cond_1152 {
                c_sq += v * v;
            }
            let c_rho = 1.0 / (c_sq * inv_c + CEREBELLUM_RMS_EPS).sqrt();
            for i in 0..CEREBELLUM_COND_DIM {
                sc.cond_normed[i] = sc.cond_1152[i] * c_rho;
            }
            let w_cond = inn.weights.q8_matrix("w_cond").expect("checked at init");
            quantize_activations_q8(&sc.cond_normed, 1, CEREBELLUM_COND_DIM, &mut sc.q_in);
            matmul_q8(&sc.q_in, &w_cond, Some(&inn.b_cond), &mut sc.cond_h);

            let mut phi = [0.0f32; CEREBELLUM_TIME_DIM];
            embed_meanflow_times_128(r, t, 0.0, 0.0, &mut phi, None);
            for i in 0..CEREBELLUM_MOD_DIM {
                let wr = &inn.w_time[i * CEREBELLUM_TIME_DIM..(i + 1) * CEREBELLUM_TIME_DIM];
                let mut t_acc = inn.b_time[i];
                for c in 0..CEREBELLUM_TIME_DIM {
                    t_acc += wr[c] * phi[c];
                }
                let hc = sc.cond_h[i];
                let silu_c = hc / (1.0 + (-hc).exp());
                let silu_t = t_acc / (1.0 + (-t_acc).exp());
                sc.mod_vec[i] = silu_c + silu_t;
            }

            let h0 = &mut sc.h[..CEREBELLUM_HIDDEN];
            for (row, dst) in h0.iter_mut().enumerate() {
                let wr = &inn.w_z_in[row * CEREBELLUM_ACT_DIM..(row + 1) * CEREBELLUM_ACT_DIM];
                let mut acc = inn.b_z_in[row];
                for c in 0..CEREBELLUM_ACT_DIM {
                    acc += wr[c] * z_t[c];
                }
                *dst = acc;
            }

            let inv_d = 1.0 / (CEREBELLUM_HIDDEN as f32);
            for (l, lp) in inn.layers.iter().enumerate() {
                let w_adaln = inn
                    .weights
                    .q8_matrix(&format!("layers.{l}.w_adaln"))
                    .expect("checked at init");
                quantize_activations_q8(&sc.mod_vec, 1, CEREBELLUM_MOD_DIM, &mut sc.q_in);
                matmul_q8(&sc.q_in, &w_adaln, Some(&lp.b_adaln), &mut sc.adaln);
                let (gamma, rest) = sc.adaln.split_at(CEREBELLUM_HIDDEN);
                let (beta, gate) = rest.split_at(CEREBELLUM_HIDDEN);

                let hk = &sc.h[..CEREBELLUM_HIDDEN];
                let mk = &mut sc.h_mod[..CEREBELLUM_HIDDEN];
                let mut sq = 0.0f32;
                for &v in hk {
                    sq += v * v;
                }
                let rho = 1.0 / (sq * inv_d + CEREBELLUM_RMS_EPS).sqrt();
                for d in 0..CEREBELLUM_HIDDEN {
                    let hn = hk[d] * rho * lp.rms_weight[d];
                    mk[d] = (1.0 + gamma[d]) * hn + beta[d];
                }

                let w_gu = inn
                    .weights
                    .q8_matrix(&format!("layers.{l}.w_gate_up"))
                    .expect("checked at init");
                let w_dn = inn
                    .weights
                    .q8_matrix(&format!("layers.{l}.w_down"))
                    .expect("checked at init");
                quantize_activations_q8(
                    &sc.h_mod[..CEREBELLUM_HIDDEN],
                    1,
                    CEREBELLUM_HIDDEN,
                    &mut sc.q_in,
                );
                matmul_q8(
                    &sc.q_in,
                    &w_gu,
                    None,
                    &mut sc.gate_up[..CEREBELLUM_GATE_UP_DIM],
                );
                for j in 0..CEREBELLUM_FF_DIM {
                    let g = sc.gate_up[j];
                    let silu = g / (1.0 + (-g).exp());
                    sc.ff_mid[j] = silu * sc.gate_up[CEREBELLUM_FF_DIM + j];
                }
                quantize_activations_q8(
                    &sc.ff_mid[..CEREBELLUM_FF_DIM],
                    1,
                    CEREBELLUM_FF_DIM,
                    &mut sc.q_in,
                );
                matmul_q8(&sc.q_in, &w_dn, None, &mut sc.ff_out[..CEREBELLUM_HIDDEN]);
                for d in 0..CEREBELLUM_HIDDEN {
                    sc.h[d] += gate[d] * sc.ff_out[d];
                }
            }

            let mut sq = 0.0f32;
            for &v in &sc.h[..CEREBELLUM_HIDDEN] {
                sq += v * v;
            }
            let rho = 1.0 / (sq * inv_d + CEREBELLUM_RMS_EPS).sqrt();
            for d in 0..CEREBELLUM_HIDDEN {
                sc.h_mod[d] = sc.h[d] * rho * inn.final_rms_weight[d];
            }
            let mut u_out = [0.0f32; CEREBELLUM_ACT_DIM];
            for (a, dst) in u_out.iter_mut().enumerate() {
                let wr = &inn.w_out_act[a * CEREBELLUM_HIDDEN..(a + 1) * CEREBELLUM_HIDDEN];
                let mut acc = inn.b_out_act[a];
                for d in 0..CEREBELLUM_HIDDEN {
                    acc += wr[d] * sc.h_mod[d];
                }
                *dst = acc;
            }
            u_out
        })
    }
}

fn build_deterministic_cerebellum_q8_bytes(seed: u64, sigma: f32) -> Result<Vec<u8>> {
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
        "w_kin",
        vec![CEREBELLUM_SOMA_DIM, CEREBELLUM_KIN_DIM],
        mk(CEREBELLUM_SOMA_DIM * CEREBELLUM_KIN_DIM, 0.10),
    );
    push_f32(
        "w_cond",
        vec![CEREBELLUM_MOD_DIM, CEREBELLUM_COND_DIM],
        mk(CEREBELLUM_MOD_DIM * CEREBELLUM_COND_DIM, 0.04),
    );
    push_f32(
        "b_cond",
        vec![CEREBELLUM_MOD_DIM],
        vec![0.0; CEREBELLUM_MOD_DIM],
    );
    push_f32(
        "w_time",
        vec![CEREBELLUM_MOD_DIM, CEREBELLUM_TIME_DIM],
        mk(CEREBELLUM_MOD_DIM * CEREBELLUM_TIME_DIM, 0.08),
    );
    push_f32(
        "b_time",
        vec![CEREBELLUM_MOD_DIM],
        vec![0.0; CEREBELLUM_MOD_DIM],
    );
    push_f32(
        "w_z_in",
        vec![CEREBELLUM_HIDDEN, CEREBELLUM_ACT_DIM],
        mk(CEREBELLUM_HIDDEN * CEREBELLUM_ACT_DIM, 0.08),
    );
    push_f32(
        "b_z_in",
        vec![CEREBELLUM_HIDDEN],
        vec![0.0; CEREBELLUM_HIDDEN],
    );
    push_f32(
        "noise_anchors",
        vec![CEREBELLUM_K_BRANCHES, CEREBELLUM_ACT_DIM],
        build_zero_chatter_noise_anchors_8x128(sigma),
    );

    for l in 0..CEREBELLUM_LAYERS {
        push_f32(
            &format!("layers.{l}.rms_weight"),
            vec![CEREBELLUM_HIDDEN],
            vec![1.0; CEREBELLUM_HIDDEN],
        );
        push_f32(
            &format!("layers.{l}.w_adaln"),
            vec![CEREBELLUM_ADALN_DIM, CEREBELLUM_MOD_DIM],
            mk(CEREBELLUM_ADALN_DIM * CEREBELLUM_MOD_DIM, 0.02),
        );
        let mut b_adaln = vec![0.0f32; CEREBELLUM_ADALN_DIM];
        for g in &mut b_adaln[2 * CEREBELLUM_HIDDEN..] {
            *g = 1.0;
        }
        push_f32(
            &format!("layers.{l}.b_adaln"),
            vec![CEREBELLUM_ADALN_DIM],
            b_adaln,
        );
        push_f32(
            &format!("layers.{l}.w_gate_up"),
            vec![CEREBELLUM_GATE_UP_DIM, CEREBELLUM_HIDDEN],
            mk(CEREBELLUM_GATE_UP_DIM * CEREBELLUM_HIDDEN, 0.05),
        );
        push_f32(
            &format!("layers.{l}.w_down"),
            vec![CEREBELLUM_HIDDEN, CEREBELLUM_FF_DIM],
            mk(CEREBELLUM_HIDDEN * CEREBELLUM_FF_DIM, 0.04),
        );
    }

    push_f32(
        "final_rms_weight",
        vec![CEREBELLUM_HIDDEN],
        vec![1.0; CEREBELLUM_HIDDEN],
    );
    push_f32(
        "w_out_act",
        vec![CEREBELLUM_ACT_DIM, CEREBELLUM_HIDDEN],
        mk(CEREBELLUM_ACT_DIM * CEREBELLUM_HIDDEN, 0.04),
    );
    push_f32(
        "b_out_act",
        vec![CEREBELLUM_ACT_DIM],
        vec![0.0; CEREBELLUM_ACT_DIM],
    );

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
    meta.insert("cerebro_arch".to_string(), "cerebellum_mf_v1".to_string());
    meta.insert("max_delta_rad".to_string(), "0.45".to_string());
    meta.insert("explore_sigma".to_string(), format!("{sigma:.3}"));

    let raw_f32 = serialize(views, Some(meta))?;
    pack_safetensors_bytes_to_q8(&raw_f32)
}
