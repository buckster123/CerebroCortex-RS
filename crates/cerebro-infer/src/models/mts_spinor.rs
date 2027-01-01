//! Column 4 (`Soma`) $O(1)$ Streaming Spinor Somatic Organ (`mts-spinor-v1`) & Two-Key Glial
//! L5 BTSP Plasticity Gate (`CHARTER.md` `D21`, `Slice SP4`, `Spec 03`, `MSG-002` §A `PF-04`).
//!
//! ### Core Invariants
//! 1. **Collision-Free Schema-Agnostic `F_MAX = 64` Mapper (`PF-04` #2):**
//!    Slots `0..16` are reserved for canonical workstation/edge sysmon metrics; unknown/robotics
//!    channel names (`16..64`) map deterministically via FNV-1a open-addressed linear probing over
//!    lexicographically sorted schema names (`0` collisions up to 64 channels).
//! 2. **Galilean Strictly-Causal EMA Baseline + Post-Lift Presence Mask (`PF-04` #1):**
//!    Replaces windowed `RevIN` std-division so uniform cross-channel amplitude explosions remain
//!    alive in Glial Tension $\mathcal{T}_{\text{glial}}$. Presence mask $m_f \in \{0, 1\}$ is
//!    applied **after** $[\tilde{x}, \sin\tilde{x}, \cos\tilde{x}]$ so absent sensors enter
//!    `W_in [288, 192]` as exact `[0.0, 0.0, 0.0]` (`0` $\cos(0) = 1.0$ bias leakage).
//! 3. **$O(1)$ `54 KiB` 6-Head Householder-Ewald Gated Delta Recurrence + 5-Tap Chiral DMI Ring:**
//!    Inner `BAOAB` ticks ($k = 0..K-1$) query previewed $\tilde{\mathcal{M}}_t^{(h)}\hat{\mathbf{q}}_{t,h}$
//!    without mutating $\mathcal{M}_{t-1}^{(h)}$; $\mathcal{M}_t^{(h)}$ commits once per outer sample $t$.

use std::{collections::HashMap, sync::Arc};

use safetensors::{serialize, tensor::TensorView, Dtype};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    arena::{ArenaPool, QuantizedInput},
    kernels::{gemv_s2_q8, l2_normalize_inplace, matmul_q8, quantize_activations_q8},
    models::mts_jepa::MtsWindow,
    pack::{pack_safetensors_bytes_to_q8, MmapWeights},
    spinor::{
        baoab_step_s2_slice, cross3, glial_ball_squash_slice, norm3_sq, normalize_s2_triplet,
    },
    Result,
};

pub const MTS_SPINOR_F_MAX: usize = 64;
pub const MTS_SPINOR_LIFT_DIM: usize = 3 * MTS_SPINOR_F_MAX; // 192 (divisible by 32)
pub const MTS_SPINOR_SPINS: usize = 96;
pub const MTS_SPINOR_DIM: usize = 3 * MTS_SPINOR_SPINS; // 288 (divisible by 32)
pub const MTS_SPINOR_HEADS: usize = 6;
pub const MTS_SPINOR_HEAD_DIM: usize = MTS_SPINOR_DIM / MTS_SPINOR_HEADS; // 48
pub const MTS_SPINOR_DMI_TAPS: usize = 5;
pub const MTS_SPINOR_OUT_DIM: usize = 256;

const CANONICAL_SYSMON_SLOTS: [&str; 16] = [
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
    "swap_pct",
    "load_1m",
    "battery_pct",
    "fan_rpm",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TwoKeyBtspVerdict {
    /// `d_cos >= 0.15 && z_glial <= 4.5`: healthy nominal regime (eligible to update slow baseline).
    Nominal,
    /// `d_cos < 0.15 && z_glial > 3.0`: directional shift + high Glial tension -> Trial-1 L5 BTSP write!
    AcuteBtsp,
    /// `d_cos < 0.15 && z_glial <= 3.0`: gradual directional drift without recurrent tension fight.
    SilentDrift,
    /// `d_cos >= 0.15 && z_glial > 4.5`: transient somatic shock / corrupted sensor spike.
    SensorSpike,
}

/// Evaluate the Two-Key L5 BTSP rule (`Spec 03` §3), failing closed to [`TwoKeyBtspVerdict::SensorSpike`]
/// on non-finite (`NaN` / `±Inf`) sensor inputs (`Wave 1.0`).
#[inline]
pub fn classify_two_key_btsp(d_cos: f32, z_glial: f32) -> TwoKeyBtspVerdict {
    if !d_cos.is_finite() || !z_glial.is_finite() {
        return TwoKeyBtspVerdict::SensorSpike;
    }
    if d_cos < 0.15 && z_glial > 3.0 {
        TwoKeyBtspVerdict::AcuteBtsp
    } else if d_cos < 0.15 {
        TwoKeyBtspVerdict::SilentDrift
    } else if z_glial > 4.5 {
        TwoKeyBtspVerdict::SensorSpike
    } else {
        TwoKeyBtspVerdict::Nominal
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtsSpinorConfig {
    pub alpha_base: f32,
    pub baoab_ticks: usize,
    pub dt: f32,
    pub mu: f32,
    pub alpha_c: f32,
    pub gamma_c: f32,
    pub wk_gain: f32,
    pub glial_ema_alpha: f32,
    pub warmup_ticks: usize,
}

impl Default for MtsSpinorConfig {
    fn default() -> Self {
        Self {
            alpha_base: 0.01,
            baoab_ticks: 4,
            dt: 0.25,
            mu: 6.0,
            alpha_c: 1.6,
            gamma_c: 0.12,
            wk_gain: 0.12,
            glial_ema_alpha: 0.05,
            warmup_ticks: 4,
        }
    }
}

impl MtsSpinorConfig {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let v: Value = serde_json::from_slice(bytes)?;
        let d = Self::default();
        Ok(Self {
            alpha_base: v["alpha_base"].as_f64().unwrap_or(d.alpha_base as f64) as f32,
            baoab_ticks: v["baoab_ticks"].as_u64().unwrap_or(d.baoab_ticks as u64) as usize,
            dt: v["dt"].as_f64().unwrap_or(d.dt as f64) as f32,
            mu: v["mu"].as_f64().unwrap_or(d.mu as f64) as f32,
            alpha_c: v["alpha_c"].as_f64().unwrap_or(d.alpha_c as f64) as f32,
            gamma_c: v["gamma_c"].as_f64().unwrap_or(d.gamma_c as f64) as f32,
            wk_gain: v["wk_gain"].as_f64().unwrap_or(d.wk_gain as f64) as f32,
            glial_ema_alpha: v["glial_ema_alpha"]
                .as_f64()
                .unwrap_or(d.glial_ema_alpha as f64) as f32,
            warmup_ticks: v["warmup_ticks"].as_u64().unwrap_or(d.warmup_ticks as u64) as usize,
        })
    }

    pub fn from_weights_metadata(weights: &MmapWeights) -> Option<Self> {
        let meta = weights.metadata();
        if meta.get("cerebro_arch").map(String::as_str) != Some("mts_spinor_v1") {
            return None;
        }
        Some(Self::default())
    }
}

/// Map arbitrary named sensor channels into collision-free `[0..64)` slots (`MSG-002` `PF-04` #2).
pub fn map_somatic_channel_slots(names: &[&str]) -> Vec<usize> {
    let mut norm_indexed: Vec<(usize, String)> = names
        .iter()
        .enumerate()
        .map(|(i, s)| (i, canonicalize_channel_key(s)))
        .collect();

    let mut occupied = [false; MTS_SPINOR_F_MAX];
    let mut assigned = vec![usize::MAX; names.len()];

    // Pass 1: exact canonical sysmon slots `0..16`
    for &(orig_idx, ref key) in &norm_indexed {
        if let Some(slot) = canonical_sysmon_slot(key) {
            if !occupied[slot] {
                occupied[slot] = true;
                assigned[orig_idx] = slot;
            }
        }
    }

    // Pass 2: sort remaining names lexicographically so slot assignment is permutation-invariant
    norm_indexed.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    for (orig_idx, key) in norm_indexed {
        if assigned[orig_idx] != usize::MAX {
            continue;
        }
        let h = fnv1a_64(key.as_bytes());
        let dynamic_span = MTS_SPINOR_F_MAX - 16; // 48 slots (`16..64`)
        let start = (h as usize) % dynamic_span;
        let mut chosen = None;
        for step in 0..dynamic_span {
            let cand = 16 + ((start + step) % dynamic_span);
            if !occupied[cand] {
                occupied[cand] = true;
                chosen = Some(cand);
                break;
            }
        }
        if chosen.is_none() {
            // Overflow into any unused `0..16` sysmon slot if a robot has 49..=64 custom channels
            for (cand, occ) in occupied.iter_mut().enumerate().take(16) {
                if !*occ {
                    *occ = true;
                    chosen = Some(cand);
                    break;
                }
            }
        }
        assigned[orig_idx] = chosen.unwrap_or(16 + start);
    }

    assigned
}

fn canonicalize_channel_key(raw: &str) -> String {
    raw.trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect()
}

fn canonical_sysmon_slot(norm: &str) -> Option<usize> {
    for (idx, &canon) in CANONICAL_SYSMON_SLOTS.iter().enumerate() {
        if norm == canon {
            return Some(idx);
        }
    }
    match norm {
        "cpu" | "cpu_usage" => Some(1),
        "ram" | "mem_pct" | "memory_pct" => Some(2),
        "rss" | "memory_rss_mb" => Some(3),
        "temp" | "cpu_temp" | "soc_temp_c" => Some(4),
        "gpu" | "igpu_pct" => Some(5),
        "npu" | "xdna_pct" => Some(6),
        _ => None,
    }
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Output of a single $O(1)$ somatic streaming tick $t$.
#[derive(Debug, Clone)]
pub struct MtsSpinorTickOutput {
    /// Unit-normalized `256`-d somatic vector docking directly into `soma_bridge_v1` (`StiefelBridge`).
    pub cls_256: Vec<f32>,
    /// Settled `(S^2)^96` spin state (`288` floats).
    pub settled_spins_288: Vec<f32>,
    /// Mean raw field magnitude $\mathcal{T}_{\text{glial}, t} = \frac{1}{96}\sum_c \|\mathbf{h}_{t,c}^{\text{raw}}\|_2$.
    pub glial_tension: f32,
    /// Two-sided Glial tension z-score $|\mathcal{T}_t - \mu_{\mathcal{T}}| / \max(\sigma_{\mathcal{T}}, 10^{-4})$.
    pub z_glial: f32,
    /// Cosine similarity against the slow nominal somatic anchor (`1.0` during initial warmup).
    pub d_cos_somatic: f32,
    /// Two-Key L5 BTSP classification in `256`-d somatic space (upgradable with `384`-d hub `d_cos`).
    pub verdict: TwoKeyBtspVerdict,
}

/// Per-node streaming recurrent state (`~56 KiB` fixed footprint, zero per-tick heap allocations).
#[derive(Debug, Clone)]
pub struct MtsSpinorState {
    pub mu_base: [f32; MTS_SPINOR_F_MAX],
    pub seen_channel: [bool; MTS_SPINOR_F_MAX],
    /// `6` heads x `48 x 48` associative Householder-Ewald memory (`54 KiB`).
    pub assoc_mem: Vec<f32>,
    /// `5 x 96 x 3` causal settled-spin ring buffer (`s_ring[0]` = $t-1$, ..., `s_ring[4]` = $t-5$).
    pub s_ring: [[[f32; 3]; MTS_SPINOR_SPINS]; MTS_SPINOR_DMI_TAPS],
    pub ring_filled: usize,
    pub ticks_seen: u64,
    pub glial_mean: f32,
    pub glial_var: f32,
    pub nominal_count: u64,
    pub nominal_soma_256: Option<[f32; MTS_SPINOR_OUT_DIM]>,
}

impl Default for MtsSpinorState {
    fn default() -> Self {
        Self::new()
    }
}

impl MtsSpinorState {
    pub fn new() -> Self {
        Self {
            mu_base: [0.0; MTS_SPINOR_F_MAX],
            seen_channel: [false; MTS_SPINOR_F_MAX],
            assoc_mem: vec![0.0; MTS_SPINOR_HEADS * MTS_SPINOR_HEAD_DIM * MTS_SPINOR_HEAD_DIM],
            s_ring: [[[0.0; 3]; MTS_SPINOR_SPINS]; MTS_SPINOR_DMI_TAPS],
            ring_filled: 0,
            ticks_seen: 0,
            glial_mean: 0.0,
            glial_var: 1e-3,
            nominal_count: 0,
            nominal_soma_256: None,
        }
    }

    #[inline]
    pub fn glial_std(&self) -> f32 {
        self.glial_var.max(0.0).sqrt().max(1e-4)
    }
}

struct MtsSpinorInner {
    weights: MmapWeights,
    config: MtsSpinorConfig,
    arenas: ArenaPool,
    b_in: Vec<f32>,
    eta_ext: Vec<f32>,
    b_gate: [f32; MTS_SPINOR_HEADS],
    head_decay: [f32; MTS_SPINOR_HEADS],
    dmi_ex: [[f32; MTS_SPINOR_SPINS]; MTS_SPINOR_DMI_TAPS],
    dmi_chiral: [[f32; MTS_SPINOR_SPINS]; MTS_SPINOR_DMI_TAPS],
    field_bias: [[f32; 3]; MTS_SPINOR_SPINS],
    field_anis: [[f32; 3]; MTS_SPINOR_SPINS],
    b_out: Vec<f32>,
    sigma_inv: [f32; MTS_SPINOR_F_MAX],
}

/// Pure-Rust `mts-spinor-v1` encoder (`~450 KiB` `Separated Q8_0` `.safetensors`).
#[derive(Clone)]
pub struct MtsSpinorEncoder {
    inner: Arc<MtsSpinorInner>,
}

impl MtsSpinorEncoder {
    pub fn new(weights: MmapWeights, config: MtsSpinorConfig) -> Result<Self> {
        let _ = weights.q8_matrix("w_in")?;
        let _ = weights.q8_matrix("w_qkv")?;
        let _ = weights.q8_matrix("w_gate")?;
        let _ = weights.q8_matrix("w_o")?;
        let _ = weights.q8_matrix("w_out")?;

        let b_in = weights.load_f32_tensor(&["b_in"], &[MTS_SPINOR_DIM])?;
        let eta_ext = weights.load_f32_tensor(&["eta_ext"], &[MTS_SPINOR_SPINS])?;
        let b_gate_v = weights.load_f32_tensor(&["b_gate"], &[MTS_SPINOR_HEADS])?;
        let decay_v = weights.load_f32_tensor(&["head_decay"], &[MTS_SPINOR_HEADS])?;
        let dmi_ex_v =
            weights.load_f32_tensor(&["dmi_ex"], &[MTS_SPINOR_DMI_TAPS, MTS_SPINOR_SPINS])?;
        let dmi_ch_v =
            weights.load_f32_tensor(&["dmi_chiral"], &[MTS_SPINOR_DMI_TAPS, MTS_SPINOR_SPINS])?;
        let fb_v = weights.load_f32_tensor(&["field_bias"], &[MTS_SPINOR_DIM])?;
        let fa_v = weights.load_f32_tensor(&["field_anis"], &[MTS_SPINOR_DIM])?;
        let b_out = weights.load_f32_tensor(&["b_out"], &[MTS_SPINOR_OUT_DIM])?;
        let sig_v = weights.load_f32_tensor(&["sigma_inv"], &[MTS_SPINOR_F_MAX])?;

        let mut b_gate = [0.0f32; MTS_SPINOR_HEADS];
        b_gate.copy_from_slice(&b_gate_v);
        let mut head_decay = [0.95f32; MTS_SPINOR_HEADS];
        for (h, &d) in decay_v.iter().enumerate() {
            head_decay[h] = d.clamp(0.01, 1.0);
        }

        let mut dmi_ex = [[0.0f32; MTS_SPINOR_SPINS]; MTS_SPINOR_DMI_TAPS];
        let mut dmi_chiral = [[0.0f32; MTS_SPINOR_SPINS]; MTS_SPINOR_DMI_TAPS];
        for tap in 0..MTS_SPINOR_DMI_TAPS {
            dmi_ex[tap]
                .copy_from_slice(&dmi_ex_v[tap * MTS_SPINOR_SPINS..(tap + 1) * MTS_SPINOR_SPINS]);
            dmi_chiral[tap]
                .copy_from_slice(&dmi_ch_v[tap * MTS_SPINOR_SPINS..(tap + 1) * MTS_SPINOR_SPINS]);
        }

        let mut field_bias = [[0.0f32; 3]; MTS_SPINOR_SPINS];
        let mut field_anis = [[0.0f32; 3]; MTS_SPINOR_SPINS];
        for c in 0..MTS_SPINOR_SPINS {
            field_bias[c] = [fb_v[3 * c], fb_v[3 * c + 1], fb_v[3 * c + 2]];
            field_anis[c] = [fa_v[3 * c], fa_v[3 * c + 1], fa_v[3 * c + 2]];
        }

        let mut sigma_inv = [1.0f32; MTS_SPINOR_F_MAX];
        sigma_inv.copy_from_slice(&sig_v);

        Ok(Self {
            inner: Arc::new(MtsSpinorInner {
                weights,
                config,
                arenas: ArenaPool::new(),
                b_in,
                eta_ext,
                b_gate,
                head_decay,
                dmi_ex,
                dmi_chiral,
                field_bias,
                field_anis,
                b_out,
                sigma_inv,
            }),
        })
    }

    /// Build a deterministic Q8-packed `mts-spinor-v1` reservoir core (`$0` offline / edge ready
    /// even when no external checkpoint file is installed yet).
    pub fn deterministic_default(config: MtsSpinorConfig) -> Result<Self> {
        let packed = build_deterministic_mts_spinor_q8_bytes(0x5040_D21C_0004)?;
        let weights = MmapWeights::from_bytes(packed)?;
        Self::new(weights, config)
    }

    #[inline]
    pub fn config(&self) -> &MtsSpinorConfig {
        &self.inner.config
    }

    /// Step one `64`-channel frame (`values[f]` valid iff `present[f] == true`) strictly causally.
    pub fn tick_somatic(
        &self,
        state: &mut MtsSpinorState,
        values: &[f32; MTS_SPINOR_F_MAX],
        present: &[bool; MTS_SPINOR_F_MAX],
    ) -> MtsSpinorTickOutput {
        let inn = &*self.inner;
        let cfg = &inn.config;

        // 1. Galilean strictly-causal baseline anchoring + post-lift presence mask (`PF-04` #1)
        let causal_alpha = if (state.ticks_seen as usize) < cfg.warmup_ticks * 3 {
            1.0 / ((state.ticks_seen + 1) as f32)
        } else {
            cfg.alpha_base
        };
        let mut u_lift = [0.0f32; MTS_SPINOR_LIFT_DIM];
        for f in 0..MTS_SPINOR_F_MAX {
            if !present[f] {
                continue;
            }
            let x_raw = if values[f].is_finite() {
                values[f]
            } else {
                0.0
            };
            let x_tilde = if !state.seen_channel[f] {
                state.mu_base[f] = x_raw;
                state.seen_channel[f] = true;
                0.0
            } else {
                let prev_mu = state.mu_base[f];
                let centered = (x_raw - prev_mu) * inn.sigma_inv[f];
                state.mu_base[f] = (1.0 - causal_alpha) * prev_mu + causal_alpha * x_raw;
                centered
            };
            // Mask applied AFTER `[x, sin(x), cos(x)]`: absent slots stayed `[0.0, 0.0, 0.0]`!
            let (sx, cx) = x_tilde.sin_cos();
            u_lift[f] = x_tilde;
            u_lift[MTS_SPINOR_F_MAX + f] = sx;
            u_lift[2 * MTS_SPINOR_F_MAX + f] = cx;
        }

        // 2. Project `z_t = W_in * u_t + b_in` (`[288, 192]`) via dynamic Q8 so raw Galilean shock
        //    amplitude enters `h_ext` before Glial open-unit-ball squashing bounds `h_eff`!
        let mut z_in = [0.0f32; MTS_SPINOR_DIM];
        {
            let mut arena = inn.arenas.acquire();
            let w_in = inn.weights.q8_matrix("w_in").expect("validated at init");
            let q_in: &mut QuantizedInput = &mut arena.q_in;
            quantize_activations_q8(&u_lift, 1, MTS_SPINOR_LIFT_DIM, q_in);
            matmul_q8(q_in, &w_in, Some(&inn.b_in), &mut z_in);
        }

        let mut spins = [[0.0f32; 3]; MTS_SPINOR_SPINS];
        let mut vels = [[0.0f32; 3]; MTS_SPINOR_SPINS];
        let mut h_ext = [[0.0f32; 3]; MTS_SPINOR_SPINS];
        for c in 0..MTS_SPINOR_SPINS {
            let zc = [z_in[3 * c], z_in[3 * c + 1], z_in[3 * c + 2]];
            spins[c] = normalize_s2_triplet(zc, 1e-8);
            let eta = inn.eta_ext[c];
            h_ext[c] = [eta * zc[0], eta * zc[1], eta * zc[2]];
        }

        // 3–5. Inner `K = 4` 3D `R_Cayley` `BAOAB` relaxation ticks
        let w_qkv = inn.weights.q8_matrix("w_qkv").expect("validated at init");
        let w_gate = inn.weights.q8_matrix("w_gate").expect("validated at init");
        let w_o = inn.weights.q8_matrix("w_o").expect("validated at init");
        let w_out = inn.weights.q8_matrix("w_out").expect("validated at init");

        let mut s_flat = [0.0f32; MTS_SPINOR_DIM];
        let mut qkv_buf = [0.0f32; 3 * MTS_SPINOR_DIM];
        let mut gate_logits = [0.0f32; MTS_SPINOR_HEADS];
        let mut h_mem_heads = [0.0f32; MTS_SPINOR_DIM];
        let mut h_mem_proj = [0.0f32; MTS_SPINOR_DIM];
        let mut h_raw_buf = [[0.0f32; 3]; MTS_SPINOR_SPINS];
        let mut last_betas = [0.0f32; MTS_SPINOR_HEADS];
        let mut last_k_norm = [[0.0f32; MTS_SPINOR_HEAD_DIM]; MTS_SPINOR_HEADS];
        let mut last_v = [[0.0f32; MTS_SPINOR_HEAD_DIM]; MTS_SPINOR_HEADS];
        let mut settled_glial = 0.0f32;

        let k_ticks = cfg.baoab_ticks.max(1);
        for _tick in 0..k_ticks {
            for c in 0..MTS_SPINOR_SPINS {
                s_flat[3 * c] = spins[c][0];
                s_flat[3 * c + 1] = spins[c][1];
                s_flat[3 * c + 2] = spins[c][2];
            }

            // Zero-reduction `(S^2)^96` W8A8 projection for Q, K, V and head write gates
            gemv_s2_q8(&s_flat, &w_qkv, None, &mut qkv_buf);
            gemv_s2_q8(&s_flat, &w_gate, Some(&inn.b_gate), &mut gate_logits);

            for h in 0..MTS_SPINOR_HEADS {
                // Scalar head write-gate `beta = 2 * sigmoid(g)`
                let beta = 2.0 / (1.0 + (-gate_logits[h]).exp());
                let gamma = inn.head_decay[h];

                let q_off = h * MTS_SPINOR_HEAD_DIM;
                let k_off = MTS_SPINOR_DIM + h * MTS_SPINOR_HEAD_DIM;
                let v_off = 2 * MTS_SPINOR_DIM + h * MTS_SPINOR_HEAD_DIM;

                let mut q_h = [0.0f32; MTS_SPINOR_HEAD_DIM];
                let mut k_h = [0.0f32; MTS_SPINOR_HEAD_DIM];
                let mut v_h = [0.0f32; MTS_SPINOR_HEAD_DIM];
                q_h.copy_from_slice(&qkv_buf[q_off..q_off + MTS_SPINOR_HEAD_DIM]);
                k_h.copy_from_slice(&qkv_buf[k_off..k_off + MTS_SPINOR_HEAD_DIM]);
                v_h.copy_from_slice(&qkv_buf[v_off..v_off + MTS_SPINOR_HEAD_DIM]);
                l2_normalize_inplace(&mut q_h);
                l2_normalize_inplace(&mut k_h);

                last_betas[h] = beta;
                last_k_norm[h] = k_h;
                last_v[h] = v_h;

                // Preview `M_t * q_h = gamma * (M_{t-1}*q_h - beta*(k_h.q_h)*(M_{t-1}*k_h)) + beta*(k_h.q_h)*v_h`
                // without mutating `state.assoc_mem` during inner relaxation ticks!
                let mem_h = &state.assoc_mem[h * MTS_SPINOR_HEAD_DIM * MTS_SPINOR_HEAD_DIM
                    ..(h + 1) * MTS_SPINOR_HEAD_DIM * MTS_SPINOR_HEAD_DIM];
                let mut k_dot_q = 0.0f32;
                for i in 0..MTS_SPINOR_HEAD_DIM {
                    k_dot_q += k_h[i] * q_h[i];
                }
                let dst_h =
                    &mut h_mem_heads[h * MTS_SPINOR_HEAD_DIM..(h + 1) * MTS_SPINOR_HEAD_DIM];
                for r in 0..MTS_SPINOR_HEAD_DIM {
                    let row = &mem_h[r * MTS_SPINOR_HEAD_DIM..(r + 1) * MTS_SPINOR_HEAD_DIM];
                    let mut mq = 0.0f32;
                    let mut mk = 0.0f32;
                    for j in 0..MTS_SPINOR_HEAD_DIM {
                        mq += row[j] * q_h[j];
                        mk += row[j] * k_h[j];
                    }
                    dst_h[r] = gamma * (mq - beta * k_dot_q * mk) + beta * k_dot_q * v_h[r];
                }
            }

            // Cross-head readout `W_o` via dynamic Q8
            {
                let mut arena = inn.arenas.acquire();
                let q_in: &mut QuantizedInput = &mut arena.q_in;
                quantize_activations_q8(&h_mem_heads, 1, MTS_SPINOR_DIM, q_in);
                matmul_q8(q_in, &w_o, None, &mut h_mem_proj);
            }

            // Causal WK stiffening against `t - 1` settled spins
            let g_wk = if state.ring_filled > 0 {
                let prev = &state.s_ring[0];
                let mut diff_sum = 0.0f32;
                for c in 0..MTS_SPINOR_SPINS {
                    let ds = [
                        spins[c][0] - prev[c][0],
                        spins[c][1] - prev[c][1],
                        spins[c][2] - prev[c][2],
                    ];
                    diff_sum += norm3_sq(ds);
                }
                1.0 + cfg.wk_gain * (diff_sum / (MTS_SPINOR_SPINS as f32))
            } else {
                1.0
            };

            let active_taps = state.ring_filled.min(MTS_SPINOR_DMI_TAPS);
            for c in 0..MTS_SPINOR_SPINS {
                let sc = spins[c];
                let mut dmi = [0.0f32; 3];
                for tap in 0..active_taps {
                    let sp = state.s_ring[tap][c];
                    let w_ex = inn.dmi_ex[tap][c];
                    let w_ch = inn.dmi_chiral[tap][c];
                    let cr = cross3(sc, sp);
                    dmi[0] += w_ex * sp[0] + w_ch * cr[0];
                    dmi[1] += w_ex * sp[1] + w_ch * cr[1];
                    dmi[2] += w_ex * sp[2] + w_ch * cr[2];
                }

                let fb = inn.field_bias[c];
                let fa = inn.field_anis[c];
                h_raw_buf[c] = [
                    h_ext[c][0] + fb[0] + fa[0] * sc[0] + h_mem_proj[3 * c] + g_wk * dmi[0],
                    h_ext[c][1] + fb[1] + fa[1] * sc[1] + h_mem_proj[3 * c + 1] + g_wk * dmi[1],
                    h_ext[c][2] + fb[2] + fa[2] * sc[2] + h_mem_proj[3 * c + 2] + g_wk * dmi[2],
                ];
            }

            settled_glial = glial_ball_squash_slice(&mut h_raw_buf);
            let _ = baoab_step_s2_slice(
                &mut spins,
                &mut vels,
                &h_raw_buf,
                cfg.dt,
                cfg.mu,
                cfg.alpha_c,
                cfg.gamma_c,
            );
        }

        // Commit `M_t^{(h)}` ONCE per outer sample `t` using settled `(k_h, v_h, beta_h)` (`Spec 03` §2.2 Step 3)
        for h in 0..MTS_SPINOR_HEADS {
            let beta = last_betas[h];
            let gamma = inn.head_decay[h];
            let k_h = &last_k_norm[h];
            let v_h = &last_v[h];
            let mem_h = &mut state.assoc_mem[h * MTS_SPINOR_HEAD_DIM * MTS_SPINOR_HEAD_DIM
                ..(h + 1) * MTS_SPINOR_HEAD_DIM * MTS_SPINOR_HEAD_DIM];
            let mut m_old = [0.0f32; MTS_SPINOR_HEAD_DIM];
            for r in 0..MTS_SPINOR_HEAD_DIM {
                let row = &mem_h[r * MTS_SPINOR_HEAD_DIM..(r + 1) * MTS_SPINOR_HEAD_DIM];
                let mut acc = 0.0f32;
                for j in 0..MTS_SPINOR_HEAD_DIM {
                    acc += row[j] * k_h[j];
                }
                m_old[r] = acc;
            }
            for r in 0..MTS_SPINOR_HEAD_DIM {
                let row = &mut mem_h[r * MTS_SPINOR_HEAD_DIM..(r + 1) * MTS_SPINOR_HEAD_DIM];
                let mo_r = m_old[r];
                let vr = v_h[r];
                for j in 0..MTS_SPINOR_HEAD_DIM {
                    row[j] = gamma * (row[j] - beta * mo_r * k_h[j]) + beta * vr * k_h[j];
                }
            }
        }

        // Shift 5-tap causal DMI ring buffer and push settled `s_t^(K)`
        for tap in (1..MTS_SPINOR_DMI_TAPS).rev() {
            state.s_ring[tap] = state.s_ring[tap - 1];
        }
        state.s_ring[0] = spins;
        state.ring_filled = (state.ring_filled + 1).min(MTS_SPINOR_DMI_TAPS);
        state.ticks_seen += 1;

        for c in 0..MTS_SPINOR_SPINS {
            s_flat[3 * c] = spins[c][0];
            s_flat[3 * c + 1] = spins[c][1];
            s_flat[3 * c + 2] = spins[c][2];
        }

        // Zero-reduction `(S^2)^96` W8A8 readout `W_out [256, 288]`
        let mut cls_256 = vec![0.0f32; MTS_SPINOR_OUT_DIM];
        gemv_s2_q8(&s_flat, &w_out, Some(&inn.b_out), &mut cls_256);
        l2_normalize_inplace(&mut cls_256);

        // Two-Key Glial tension z-score & slow nominal baseline update (`Spec 03` §3)
        let d_cos_somatic = match state.nominal_soma_256 {
            Some(ref nom) => cls_256
                .iter()
                .zip(nom.iter())
                .map(|(a, b)| a * b)
                .sum::<f32>(),
            None => 1.0,
        };

        let in_warmup = (state.nominal_count as usize) < cfg.warmup_ticks;
        let z_glial = if in_warmup {
            0.0
        } else {
            (settled_glial - state.glial_mean).abs() / state.glial_std()
        };

        let verdict = if in_warmup {
            TwoKeyBtspVerdict::Nominal
        } else {
            classify_two_key_btsp(d_cos_somatic, z_glial)
        };

        // Update nominal baseline strictly during calm nominal ticks (`Spec 03` §3),
        // freezing variance adaptation once `z_glial > 2.0` so multi-tick shock ramps
        // never inflate `glial_std` at shock onset!
        let eligible_for_baseline = verdict == TwoKeyBtspVerdict::Nominal
            && (in_warmup || (z_glial <= 2.0 && d_cos_somatic >= 0.50));
        if eligible_for_baseline {
            if state.nominal_count == 0 {
                state.glial_mean = settled_glial;
                state.glial_var = 1e-6;
            } else {
                let a = cfg.glial_ema_alpha;
                let diff = settled_glial - state.glial_mean;
                state.glial_mean += a * diff;
                state.glial_var = (1.0 - a) * (state.glial_var + a * diff * diff);
            }
            let mut next_nom = [0.0f32; MTS_SPINOR_OUT_DIM];
            match state.nominal_soma_256 {
                None => next_nom.copy_from_slice(&cls_256),
                Some(ref prev) => {
                    let a = cfg.glial_ema_alpha;
                    for i in 0..MTS_SPINOR_OUT_DIM {
                        next_nom[i] = (1.0 - a) * prev[i] + a * cls_256[i];
                    }
                    l2_normalize_inplace(&mut next_nom);
                }
            }
            state.nominal_soma_256 = Some(next_nom);
            state.nominal_count += 1;
        }

        MtsSpinorTickOutput {
            cls_256,
            settled_spins_288: s_flat.to_vec(),
            glial_tension: settled_glial,
            z_glial,
            d_cos_somatic,
            verdict,
        }
    }

    /// Stream an entire `MtsWindow` sample-by-sample through `state`, returning per-sample tick outputs.
    pub fn stream_window(
        &self,
        state: &mut MtsSpinorState,
        window: &MtsWindow,
    ) -> Vec<MtsSpinorTickOutput> {
        let names: Vec<&str> = window.channels.iter().map(|(n, _)| n.as_str()).collect();
        let slots = map_somatic_channel_slots(&names);
        let max_len = window
            .channels
            .iter()
            .map(|(_, s)| s.len())
            .max()
            .unwrap_or(0);

        let mut outputs = Vec::with_capacity(max_len);
        for t in 0..max_len {
            let mut values = [0.0f32; MTS_SPINOR_F_MAX];
            let mut present = [false; MTS_SPINOR_F_MAX];
            for (ch_idx, (_, series)) in window.channels.iter().enumerate() {
                if let Some(&val) = series.get(t).or_else(|| series.last()) {
                    let slot = slots[ch_idx];
                    values[slot] = val;
                    present[slot] = true;
                }
            }
            outputs.push(self.tick_somatic(state, &values, &present));
        }
        outputs
    }
}

fn build_deterministic_mts_spinor_q8_bytes(seed: u64) -> Result<Vec<u8>> {
    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((self.0 >> 32) as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
        }
    }
    let mut rng = Lcg(seed);
    let to_bytes = |v: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(v.len() * 4);
        for &f in v {
            b.extend_from_slice(&f.to_le_bytes());
        }
        b
    };

    let scale_in = (1.0 / (MTS_SPINOR_LIFT_DIM as f32).sqrt()) * 1.4;
    let w_in: Vec<f32> = (0..MTS_SPINOR_DIM * MTS_SPINOR_LIFT_DIM)
        .map(|_| rng.next_f32() * scale_in)
        .collect();
    let b_in = vec![0.0f32; MTS_SPINOR_DIM];
    let eta_ext = vec![0.85f32; MTS_SPINOR_SPINS];

    let scale_d = 1.0 / (MTS_SPINOR_DIM as f32).sqrt();
    let w_qkv: Vec<f32> = (0..(3 * MTS_SPINOR_DIM) * MTS_SPINOR_DIM)
        .map(|_| rng.next_f32() * scale_d)
        .collect();
    let w_gate: Vec<f32> = (0..MTS_SPINOR_HEADS * MTS_SPINOR_DIM)
        .map(|_| rng.next_f32() * 0.15)
        .collect();
    let b_gate = vec![-0.4f32; MTS_SPINOR_HEADS];
    let head_decay = vec![0.94f32, 0.96, 0.97, 0.98, 0.985, 0.99];
    let w_o: Vec<f32> = (0..MTS_SPINOR_DIM * MTS_SPINOR_DIM)
        .map(|_| rng.next_f32() * (scale_d * 0.5))
        .collect();

    let mut dmi_ex = Vec::with_capacity(MTS_SPINOR_DMI_TAPS * MTS_SPINOR_SPINS);
    let mut dmi_chiral = Vec::with_capacity(MTS_SPINOR_DMI_TAPS * MTS_SPINOR_SPINS);
    for tap in 0..MTS_SPINOR_DMI_TAPS {
        let decay = 0.22 / ((tap + 1) as f32);
        for _ in 0..MTS_SPINOR_SPINS {
            dmi_ex.push(decay);
            dmi_chiral.push(decay * 0.35 * rng.next_f32());
        }
    }

    let field_bias = vec![0.0f32; MTS_SPINOR_DIM];
    let field_anis = vec![0.08f32; MTS_SPINOR_DIM];
    let w_out: Vec<f32> = (0..MTS_SPINOR_OUT_DIM * MTS_SPINOR_DIM)
        .map(|_| rng.next_f32() * scale_d)
        .collect();
    let b_out = vec![0.0f32; MTS_SPINOR_OUT_DIM];
    let sigma_inv = vec![1.0f32; MTS_SPINOR_F_MAX];

    let raw_vecs: Vec<(&str, Vec<usize>, Vec<u8>)> = vec![
        (
            "w_in",
            vec![MTS_SPINOR_DIM, MTS_SPINOR_LIFT_DIM],
            to_bytes(&w_in),
        ),
        ("b_in", vec![MTS_SPINOR_DIM], to_bytes(&b_in)),
        ("eta_ext", vec![MTS_SPINOR_SPINS], to_bytes(&eta_ext)),
        (
            "w_qkv",
            vec![3 * MTS_SPINOR_DIM, MTS_SPINOR_DIM],
            to_bytes(&w_qkv),
        ),
        (
            "w_gate",
            vec![MTS_SPINOR_HEADS, MTS_SPINOR_DIM],
            to_bytes(&w_gate),
        ),
        ("b_gate", vec![MTS_SPINOR_HEADS], to_bytes(&b_gate)),
        ("head_decay", vec![MTS_SPINOR_HEADS], to_bytes(&head_decay)),
        ("w_o", vec![MTS_SPINOR_DIM, MTS_SPINOR_DIM], to_bytes(&w_o)),
        (
            "dmi_ex",
            vec![MTS_SPINOR_DMI_TAPS, MTS_SPINOR_SPINS],
            to_bytes(&dmi_ex),
        ),
        (
            "dmi_chiral",
            vec![MTS_SPINOR_DMI_TAPS, MTS_SPINOR_SPINS],
            to_bytes(&dmi_chiral),
        ),
        ("field_bias", vec![MTS_SPINOR_DIM], to_bytes(&field_bias)),
        ("field_anis", vec![MTS_SPINOR_DIM], to_bytes(&field_anis)),
        (
            "w_out",
            vec![MTS_SPINOR_OUT_DIM, MTS_SPINOR_DIM],
            to_bytes(&w_out),
        ),
        ("b_out", vec![MTS_SPINOR_OUT_DIM], to_bytes(&b_out)),
        ("sigma_inv", vec![MTS_SPINOR_F_MAX], to_bytes(&sigma_inv)),
    ];

    let mut views = HashMap::with_capacity(raw_vecs.len());
    for (name, shape, bytes) in &raw_vecs {
        views.insert(
            (*name).to_string(),
            TensorView::new(Dtype::F32, shape.clone(), bytes)?,
        );
    }
    let mut meta = HashMap::new();
    meta.insert("cerebro_arch".to_string(), "mts_spinor_v1".to_string());
    let raw_st = serialize(views, Some(meta))?;
    pack_safetensors_bytes_to_q8(&raw_st)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::mts_jepa::{extract_revin_multiscale_patches, MTS_WINDOW_LEN};

    #[test]
    fn schema_agnostic_f64_mapper_has_zero_collisions_and_post_lift_zero_leak() {
        let mut names_owned: Vec<String> = CANONICAL_SYSMON_SLOTS
            .iter()
            .take(10)
            .map(|s| (*s).to_string())
            .collect();
        for j in 0..28 {
            names_owned.push(format!("mujoco_joint_{j:02}_torque"));
        }
        let refs: Vec<&str> = names_owned.iter().map(String::as_str).collect();
        let slots = map_somatic_channel_slots(&refs);
        let mut uniq = slots.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(
            uniq.len(),
            refs.len(),
            "expected 0 collisions across 38 sysmon+MuJoCo channels"
        );

        // Permuting channel order yields identical slot assignments per channel name
        let mut rev_names = names_owned.clone();
        rev_names.reverse();
        let rev_refs: Vec<&str> = rev_names.iter().map(String::as_str).collect();
        let rev_slots = map_somatic_channel_slots(&rev_refs);
        for (i, name) in names_owned.iter().enumerate() {
            let rev_i = rev_names.iter().position(|n| n == name).unwrap();
            assert_eq!(slots[i], rev_slots[rev_i]);
        }

        // Absent channels inject zero cos(0)=1.0 bias into `tick_somatic`
        let enc = MtsSpinorEncoder::deterministic_default(MtsSpinorConfig::default()).unwrap();
        let mut st_a = MtsSpinorState::new();
        let mut st_b = MtsSpinorState::new();
        let mut vals_a = [0.0f32; MTS_SPINOR_F_MAX];
        let mut vals_b = [999.0f32; MTS_SPINOR_F_MAX]; // garbage on absent channels must be 100% masked out!
        let mut pres = [false; MTS_SPINOR_F_MAX];
        for f in 0..4 {
            vals_a[f] = 1.5 + (f as f32) * 0.2;
            vals_b[f] = vals_a[f];
            pres[f] = true;
        }
        let out_a = enc.tick_somatic(&mut st_a, &vals_a, &pres);
        let out_b = enc.tick_somatic(&mut st_b, &vals_b, &pres);
        assert_eq!(out_a.cls_256, out_b.cls_256);
    }

    #[test]
    fn somatic_streaming_causal_invariance() {
        let enc = MtsSpinorEncoder::deterministic_default(MtsSpinorConfig::default()).unwrap();
        let t_len = 24usize;

        let make_window = |mutate_after_10: bool| -> MtsWindow {
            let mut channels = Vec::new();
            for ch in 0..8 {
                let mut s = Vec::with_capacity(t_len);
                for t in 0..t_len {
                    let base = ((t as f32) * 0.21 + (ch as f32) * 0.5).sin() * 0.8 + 40.0;
                    let val = if mutate_after_10 && t > 10 {
                        base * 50.0 - 999.0
                    } else {
                        base
                    };
                    s.push(val);
                }
                channels.push((format!("sensor_{ch}"), s));
            }
            MtsWindow::from_channels(Some("pi5-edge".into()), channels).unwrap()
        };

        let win_clean = make_window(false);
        let win_mutated_future = make_window(true);

        let mut st1 = MtsSpinorState::new();
        let mut st2 = MtsSpinorState::new();
        let outs1 = enc.stream_window(&mut st1, &win_clean);
        let outs2 = enc.stream_window(&mut st2, &win_mutated_future);

        for t in 0..=10 {
            let max_diff = outs1[t]
                .cls_256
                .iter()
                .zip(outs2[t].cls_256.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "tick {t} leaked future information: max_diff={max_diff}"
            );
            assert!(
                (outs1[t].glial_tension - outs2[t].glial_tension).abs() < 1e-6,
                "tick {t} glial tension differed"
            );
        }
    }

    #[test]
    fn somatic_regime_shock_detection() {
        // Pure 5x uniform amplitude scale jump across all 8 oscillating channels:
        // Windowed RevIN divides `(x - mean) / std`, erasing a pure 5x scale multiplication!
        let mut ch_nom = Vec::new();
        let mut ch_5x = Vec::new();
        for ch in 0..8 {
            let series_nom: Vec<f32> = (0..MTS_WINDOW_LEN)
                .map(|t| ((t as f32) * 0.31 + (ch as f32) * 0.7).sin() * 0.45)
                .collect();
            let series_5x: Vec<f32> = series_nom.iter().map(|&v| v * 5.0).collect();
            ch_nom.push((format!("imu_ch_{ch}"), series_nom));
            ch_5x.push((format!("imu_ch_{ch}"), series_5x));
        }
        let win_nom = MtsWindow::from_channels(Some("robot-0".into()), ch_nom.clone()).unwrap();
        let win_5x = MtsWindow::from_channels(Some("robot-0".into()), ch_5x.clone()).unwrap();

        let patches_nom = extract_revin_multiscale_patches(&win_nom, 8).0;
        let patches_5x = extract_revin_multiscale_patches(&win_5x, 8).0;
        // Fast patch 0 (`0..64` per channel) is completely blind to uniform 5x scaling under RevIN!
        let revin_fast_diff = patches_nom[..64]
            .iter()
            .zip(patches_5x[..64].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            revin_fast_diff < 1e-4,
            "expected RevIN fast patch to divide out 5x uniform scale jump, got {revin_fast_diff}"
        );

        // Now stream 32 nominal samples followed by the 5x uniform shock into `mts-spinor-v1`:
        let mut stream_channels = Vec::new();
        for ch in 0..8 {
            let mut combined = ch_nom[ch].1[..32].to_vec();
            combined.extend_from_slice(&ch_5x[ch].1[32..40]);
            stream_channels.push((format!("imu_ch_{ch}"), combined));
        }
        let win_shock = MtsWindow::from_channels(Some("robot-0".into()), stream_channels).unwrap();

        let enc = MtsSpinorEncoder::deterministic_default(MtsSpinorConfig::default()).unwrap();
        let mut state = MtsSpinorState::new();
        let outs = enc.stream_window(&mut state, &win_shock);
        let peak_shock_z = outs[32..].iter().map(|o| o.z_glial).fold(0.0f32, f32::max);
        assert!(
            peak_shock_z > 5.0,
            "expected mts-spinor-v1 z_glial > 5.0 on 5x uniform shock, got {peak_shock_z}"
        );

        // Non-finite (`NaN` / `±Inf`) Two-Key BTSP inputs must fail closed to `SensorSpike`, never `Nominal`!
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                classify_two_key_btsp(bad, 1.0),
                TwoKeyBtspVerdict::SensorSpike
            );
            assert_eq!(
                classify_two_key_btsp(0.5, bad),
                TwoKeyBtspVerdict::SensorSpike
            );
            assert_eq!(
                classify_two_key_btsp(bad, bad),
                TwoKeyBtspVerdict::SensorSpike
            );
        }
    }
}
