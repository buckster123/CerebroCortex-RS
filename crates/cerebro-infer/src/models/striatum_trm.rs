//! Stage 1.5 Bare-Metal Spinor-TRM Sub-Cortex (`striatum-trm-v1`, `~2.25 MiB` `Separated Q8_0`,
//! `CHARTER.md` `D21`, `Slice SP5`, `Specs 05 & 06`, `MSG-002` §A `PF-06` & §B.3).
//!
//! Attention-free, 2-layer weight-shared **Tiny Recursive Model (`TRM-MLP`)** hybridized with
//! $(S^2)^{128}$ Glial boundary projection sitting between `wernicke-v1` (`~250 µs`) and
//! `broca-32m-v1` (`~37–58 ms`) across two fixed-canvas (`L = 16, D = 384`) modes:
//! - **Mode A (`StriatumMode::Plan`):** Compound 1-to-4-step Action-Slot & `43`-source symbolic
//!   DAG/register/enum planner (`0..4` `WernickeSpan`, `4..18` session registers, `18..38` `20`
//!   typed enums/booleans, `38` `DefaultOmit`, `39..42` `StepOut_0..2` causal DAG wires,
//!   `42` `NeedsBrocaProse`) with sequential `ActiveRegisterMask` propagation.
//! - **Mode B (`StriatumMode::FidGate`):** Grounded FiD multi-hop citation filter & `<ABSTAIN>`
//!   hard-negative gate (`Slot 12` verdict + `Slots 1..=8` per-citation support mask).

use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

use safetensors::{serialize, tensor::TensorView, Dtype};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    arena::QuantizedInput,
    kernels::{gemm_s2_q8_l16, l2_normalize_inplace, matmul_q8, quantize_activations_q8},
    models::broca_fsm::{
        assemble_op_json, ActiveRegisterMask, ArgValueKind, BrocaArgSlot, BrocaSafetyClass,
        BrocaVerbProfile, ParsedBrocaOp, RawSlotVal, BROCA_LINK_TYPES, BROCA_MEM_TYPES,
        BROCA_NUM_ARGS, BROCA_NUM_TOOLS, BROCA_TOOL_NAMES, BROCA_TOOL_SPECS, BROCA_VISIBILITIES,
    },
    pack::{pack_safetensors_bytes_to_q8, MmapWeights},
    spinor::{norm3_sq, normalize_s2_flat_in_place, normalize_s2_triplet},
    InferError, Result,
};

pub const STRIATUM_SLOTS: usize = 16;
pub const STRIATUM_DIM: usize = 384; // 128 S^2 triplets
pub const STRIATUM_SPINS: usize = STRIATUM_DIM / 3; // 128
pub const STRIATUM_YZ_DIM: usize = 2 * STRIATUM_DIM; // 768
pub const STRIATUM_FF_DIM: usize = 512;
pub const STRIATUM_GATE_UP_DIM: usize = 2 * STRIATUM_FF_DIM; // 1024
pub const STRIATUM_SLOT_MIX_DIM: usize = 32;
pub const STRIATUM_LAYERS: usize = 2;

pub const STRIATUM_OPCODE_HEAD_ROWS: usize = 96; // 0..67 tools, 67 NOP, 68..73 control, padded to 96
pub const STRIATUM_OPCODE_NOP: usize = 67;
pub const STRIATUM_ARG_POSITIONS: usize = 4;
pub const STRIATUM_ARG_SRC_STRIDE: usize = 64; // 43 active sources padded to 64
pub const STRIATUM_ARG_HEAD_ROWS: usize = STRIATUM_ARG_POSITIONS * STRIATUM_ARG_SRC_STRIDE; // 256
pub const STRIATUM_ACTIVE_SOURCES: usize = 43;

/// Stabilized lift $\epsilon^2 = 0.05^2$ preventing $\chi^2_3$ near-zero 3-tuple noise amplification (`MSG-002` §B.3 #2).
pub const STRIATUM_LIFT_EPS_SQ: f32 = 0.0025;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(usize)]
pub enum StriatumMode {
    Plan = 0,
    FidGate = 1,
}

/// The `43` symbolic argument sources decoded per slot (`MSG-002` §A `PF-06`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StriatumArgSource {
    /// `0..4`: UTF-8 extracted `WernickeSpan` `0..=3`.
    WernickeSpan(u8),
    /// `4`: `$LAST_SAVED`.
    LastSaved,
    /// `5..13`: `$RECALL_0..7`.
    Recall(u8),
    /// `13`: `$ACTIVE_EPISODE`.
    ActiveEpisode,
    /// `14..18`: `$INTENT_0..3`.
    Intent(u8),
    /// `18..24`: `BROCA_MEM_TYPES[0..6]`.
    MemType(u8),
    /// `24..33`: `BROCA_LINK_TYPES[0..9]`.
    LinkType(u8),
    /// `33..36`: `BROCA_VISIBILITIES[0..3]`.
    Visibility(u8),
    /// `36..38`: `true` (`36`) / `false` (`37`).
    BoolVal(bool),
    /// `38`: Omit optional argument.
    DefaultOmit,
    /// `39..42`: Intra-plan causal DAG output wire `$STEP_OUT_0..2` (`j < current_step_idx`).
    StepOut(u8),
    /// `42`: Requires free-form prose/literal generation by `Broca-32M`.
    NeedsBrocaProse,
}

impl StriatumArgSource {
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0..=3 => Some(Self::WernickeSpan(idx as u8)),
            4 => Some(Self::LastSaved),
            5..=12 => Some(Self::Recall((idx - 5) as u8)),
            13 => Some(Self::ActiveEpisode),
            14..=17 => Some(Self::Intent((idx - 14) as u8)),
            18..=23 => Some(Self::MemType((idx - 18) as u8)),
            24..=32 => Some(Self::LinkType((idx - 24) as u8)),
            33..=35 => Some(Self::Visibility((idx - 33) as u8)),
            36 => Some(Self::BoolVal(true)),
            37 => Some(Self::BoolVal(false)),
            38 => Some(Self::DefaultOmit),
            39..=41 => Some(Self::StepOut((idx - 39) as u8)),
            42 => Some(Self::NeedsBrocaProse),
            _ => None,
        }
    }

    pub const fn index(self) -> usize {
        match self {
            Self::WernickeSpan(k) => k as usize,
            Self::LastSaved => 4,
            Self::Recall(k) => 5 + (k as usize),
            Self::ActiveEpisode => 13,
            Self::Intent(k) => 14 + (k as usize),
            Self::MemType(k) => 18 + (k as usize),
            Self::LinkType(k) => 24 + (k as usize),
            Self::Visibility(k) => 33 + (k as usize),
            Self::BoolVal(true) => 36,
            Self::BoolVal(false) => 37,
            Self::DefaultOmit => 38,
            Self::StepOut(j) => 39 + (j as usize),
            Self::NeedsBrocaProse => 42,
        }
    }
}

/// Explicit recursive loop exit provenance (`Issue #86`).
///
/// Set only when the runtime early-exit predicate fires inside the recursive loop — never
/// inferred from `segments_used == max_sup_segments`, which conflates final-segment convergence
/// (`seg == max_segs - 1`) with recursion-budget exhaustion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StriatumTerminationReason {
    /// Segment 0 reflex halt (`seg == 0`: high `q_halt_prob`, wide logit margin, bounded Glial z-score).
    ConvergedSeg0,
    /// Continuous readout fixed-point halt (`seg >= 1`: `q_halt_prob >= halt_prob_threshold`,
    /// `fp_delta < fp_delta_threshold`, and `glial_zscore <= max_glial_zscore`).
    ConvergedFixedPoint,
    /// Discrete `PlanFsm` verdict-hash repetition exit (`seg >= 1` under `SelectiveBestEffort` when
    /// `q_halt_prob >= halt_prob_threshold` and the decoded discrete plan stabilized across
    /// consecutive segments while continuous `fp_delta >= fp_delta_threshold`).
    DiscreteVerdictStable,
    /// Segment 0 `NeedsBrocaProse (42)` fast-bailout (`seg == 0`: decisive free-form prose slot detected,
    /// avoiding redundant TRM segments before escalating to `Broca-32M`).
    ProseFastBailout,
    /// Exhausted `0..max_sup_segments` without satisfying the early-HALT predicate.
    BudgetExhausted,
}

impl StriatumTerminationReason {
    /// Returns `true` iff recursion terminated via full semantic-HALT + geometric settling
    /// (`ConvergedSeg0 | ConvergedFixedPoint`).
    #[inline]
    pub const fn is_converged(self) -> bool {
        matches!(self, Self::ConvergedSeg0 | Self::ConvergedFixedPoint)
    }
}

/// Terminal acceptance & recursion commit policy (`Issue #86`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StriatumCommitPolicy {
    /// Production latency/coverage cascade default (`CHARTER.md` `D21`, `MSG-006` §2):
    /// allows discrete verdict-hash early exit and budget-exhausted terminal commits provided
    /// finite metrics, `glial_zscore <= max_glial_zscore`, `q_halt_prob >= min_commit_prob`,
    /// and calibrated selective confidence $C_\beta \ge \tau_{\text{conf}}$.
    #[default]
    SelectiveBestEffort,
    /// Strict fixed-point convergence policy (`Issue #86`):
    /// requires continuous readout settling (`fp_delta < fp_delta_threshold`) on `seg >= 1` and
    /// escalates any terminal `DirectPlan`, `PartialSkeleton`, `Abstain`, or pruned `SupportFilter`
    /// to `Broca-32M` unless `termination.is_converged()` with full HALT & fixed-point thresholds met.
    StrictConverged,
}

impl StriatumCommitPolicy {
    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "selective_best_effort" | "best_effort" | "best-effort" | "selective" | "default" => {
                Some(Self::SelectiveBestEffort)
            }
            "strict_converged" | "strict" | "strict-converged" | "converged" => {
                Some(Self::StrictConverged)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StriatumConfig {
    pub n_latent_ticks: usize,
    pub max_sup_segments: usize,
    pub halt_prob_threshold: f32,
    pub seg0_halt_prob_threshold: f32,
    pub seg0_margin_threshold: f32,
    pub min_commit_prob: f32,
    pub max_glial_zscore: f32,
    /// Mean active-readout triplet squared distance threshold for `seg >= 1` early exit (`MSG-006` §1).
    pub fp_delta_threshold: f32,
    /// Minimum selective confidence $C_{0.25} = \sigma(q_{\text{halt}})\cdot\sigma(0.25 \cdot \Delta\text{logit})$
    /// required to short-circuit `Broca-32M` via `DirectPlan` (`0.82` -> `97.08%` precision, `MSG-006` §2).
    pub direct_plan_min_confidence: f32,
    /// Minimum selective confidence $C_{1.0} = \sigma(q_{\text{halt}})\cdot\sigma(|l_{\text{abstain}}|)$
    /// required for Mode-B `<ABSTAIN>` short-circuit (`0.62` -> `100.00%` precision).
    pub abstain_min_confidence: f32,
    /// Minimum selective confidence required to prune citations in Mode-B `SupportFilter`
    /// (`0.65` -> `99.44%` 100%-citation-recall preservation).
    pub support_filter_min_confidence: f32,
    /// Minimum raw `NeedsBrocaProse (42)` logit margin (`top1 - top2`) on a decisive active step
    /// to fast-escalate after `seg == 0` (`4.4` -> `0.25 * 4.4 = 1.10`, `sigmoid >= 0.75`, `MSG-008` §A).
    pub seg0_prose_bailout_margin_threshold: f32,
    /// Terminal commit policy (`SelectiveBestEffort` default vs `StrictConverged`, `Issue #86`).
    #[serde(default)]
    pub commit_policy: StriatumCommitPolicy,
}

impl Default for StriatumConfig {
    fn default() -> Self {
        Self {
            n_latent_ticks: 4,
            max_sup_segments: 3,
            halt_prob_threshold: 0.88,
            seg0_halt_prob_threshold: 0.95,
            seg0_margin_threshold: 3.0,
            min_commit_prob: 0.55,
            max_glial_zscore: 3.5,
            fp_delta_threshold: 0.35,
            direct_plan_min_confidence: 0.86,
            abstain_min_confidence: 0.80,
            support_filter_min_confidence: 0.72,
            seg0_prose_bailout_margin_threshold: 4.4,
            commit_policy: StriatumCommitPolicy::SelectiveBestEffort,
        }
    }
}

impl StriatumConfig {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let v: Value = serde_json::from_slice(bytes)?;
        let d = Self::default();
        Ok(Self {
            n_latent_ticks: v["n_latent_ticks"]
                .as_u64()
                .unwrap_or(d.n_latent_ticks as u64) as usize,
            max_sup_segments: v["max_sup_segments"]
                .as_u64()
                .unwrap_or(d.max_sup_segments as u64) as usize,
            halt_prob_threshold: v["halt_prob_threshold"]
                .as_f64()
                .unwrap_or(d.halt_prob_threshold as f64) as f32,
            seg0_halt_prob_threshold: v["seg0_halt_prob_threshold"]
                .as_f64()
                .unwrap_or(d.seg0_halt_prob_threshold as f64)
                as f32,
            seg0_margin_threshold: v["seg0_margin_threshold"]
                .as_f64()
                .unwrap_or(d.seg0_margin_threshold as f64)
                as f32,
            min_commit_prob: v["min_commit_prob"]
                .as_f64()
                .unwrap_or(d.min_commit_prob as f64) as f32,
            max_glial_zscore: v["max_glial_zscore"]
                .as_f64()
                .unwrap_or(d.max_glial_zscore as f64) as f32,
            fp_delta_threshold: v["fp_delta_threshold"]
                .as_f64()
                .unwrap_or(d.fp_delta_threshold as f64) as f32,
            direct_plan_min_confidence: v["direct_plan_min_confidence"]
                .as_f64()
                .unwrap_or(d.direct_plan_min_confidence as f64)
                as f32,
            abstain_min_confidence: v["abstain_min_confidence"]
                .as_f64()
                .unwrap_or(d.abstain_min_confidence as f64)
                as f32,
            support_filter_min_confidence: v["support_filter_min_confidence"]
                .as_f64()
                .unwrap_or(d.support_filter_min_confidence as f64)
                as f32,
            seg0_prose_bailout_margin_threshold: v["seg0_prose_bailout_margin_threshold"]
                .as_f64()
                .unwrap_or(d.seg0_prose_bailout_margin_threshold as f64)
                as f32,
            commit_policy: v["commit_policy"]
                .as_str()
                .and_then(StriatumCommitPolicy::parse_str)
                .unwrap_or(d.commit_policy),
        })
    }

    pub fn from_weights_metadata(weights: &MmapWeights) -> Option<Self> {
        let meta = weights.metadata();
        if meta.get("cerebro_arch").map(String::as_str) != Some("striatum_trm_v1") {
            return None;
        }
        let mut cfg = Self::default();
        if let Some(n) = meta.get("n_latent_ticks").and_then(|s| s.parse().ok()) {
            cfg.n_latent_ticks = n;
        }
        if let Some(m) = meta.get("max_sup_segments").and_then(|s| s.parse().ok()) {
            cfg.max_sup_segments = m;
        }
        if let Some(c) = meta
            .get("direct_plan_min_confidence")
            .and_then(|s| s.parse().ok())
        {
            cfg.direct_plan_min_confidence = c;
        }
        if let Some(c) = meta
            .get("abstain_min_confidence")
            .and_then(|s| s.parse().ok())
        {
            cfg.abstain_min_confidence = c;
        }
        if let Some(c) = meta
            .get("support_filter_min_confidence")
            .and_then(|s| s.parse().ok())
        {
            cfg.support_filter_min_confidence = c;
        }
        if let Some(p) = meta
            .get("commit_policy")
            .and_then(|s| StriatumCommitPolicy::parse_str(s))
        {
            cfg.commit_policy = p;
        }
        Some(cfg)
    }
}

/// Boundary-reinforced mean span pooling onto $S^{383}$ (`MSG-002` §B.3 #3):
/// $\mathbf{h}_{\text{span}} = \operatorname{normalize}(0.5 \cdot \operatorname{mean}_{t \in [s..=e]}(\mathbf{h}_t) + 0.25 \cdot (\mathbf{h}_s + \mathbf{h}_e))$.
pub fn pool_span_boundary_reinforced(
    token_states: &[f32],
    hidden_dim: usize,
    tok_start: usize,
    tok_end: usize,
    out: &mut [f32],
) {
    assert_eq!(out.len(), hidden_dim);
    if hidden_dim == 0 || token_states.len() < hidden_dim {
        out.fill(0.0);
        return;
    }
    let seq_len = token_states.len() / hidden_dim;
    let s = tok_start.min(seq_len - 1);
    let e = tok_end.max(s).min(seq_len - 1);
    let count = (e - s + 1) as f32;
    let mean_w = 0.5 / count;

    out.fill(0.0);
    for t in s..=e {
        let row = &token_states[t * hidden_dim..(t + 1) * hidden_dim];
        for d in 0..hidden_dim {
            out[d] += mean_w * row[d];
        }
    }
    let hs = &token_states[s * hidden_dim..(s + 1) * hidden_dim];
    let he = &token_states[e * hidden_dim..(e + 1) * hidden_dim];
    for d in 0..hidden_dim {
        out[d] += 0.25 * (hs[d] + he[d]);
    }
    l2_normalize_inplace(out);
}

#[derive(Debug, Clone, PartialEq)]
pub struct StriatumSkeletonStep {
    pub op_idx: usize,
    pub tool: &'static str,
    pub bindings: Vec<(BrocaArgSlot, StriatumArgSource)>,
}

#[derive(Debug, Clone)]
pub struct StriatumTrace {
    pub segments_used: usize,
    pub termination: StriatumTerminationReason,
    pub q_halt_prob: f32,
    pub glial_tension: f32,
    pub glial_zscore: f32,
    /// Mean squared distance across active readout triplets (`Slots 12..=15` Mode A; `1..=cite_cap, 12` Mode B).
    pub fp_delta: f32,
    /// Max squared distance across active readout triplets.
    pub readout_max_fp_delta: f32,
    /// Minimum active Boltzmann logit margin (`top1 - top2`).
    pub min_logit_margin: f32,
    /// Selective cascade confidence $C(\mathbf{y}, \mathbf{z}) = \sigma(q_{\text{halt}}) \cdot \sigma(\beta \cdot \Delta\text{logit})$.
    pub selective_confidence: f32,
}

#[derive(Debug, Clone)]
pub enum StriatumPlanOutcome {
    /// Complete `PlanFsm`-verified 1..=4 step plan with zero free-form prose synthesis required.
    DirectPlan {
        ops: Vec<ParsedBrocaOp>,
        trace: StriatumTrace,
    },
    /// Settled tool skeleton where `>= 1` slot chose `NeedsBrocaProse`, escalating to `Broca-32M`.
    PartialSkeleton {
        steps: Vec<StriatumSkeletonStep>,
        trace: StriatumTrace,
    },
    /// Unsettled (`q_hat < min_commit_prob` or `StrictConverged` rejection), non-finite, or OOD -> full `Broca-32M`.
    EscalateFullBroca { trace: StriatumTrace },
}

impl StriatumPlanOutcome {
    #[inline]
    pub fn trace(&self) -> &StriatumTrace {
        match self {
            Self::DirectPlan { trace, .. }
            | Self::PartialSkeleton { trace, .. }
            | Self::EscalateFullBroca { trace } => trace,
        }
    }

    #[inline]
    pub fn into_trace(self) -> StriatumTrace {
        match self {
            Self::DirectPlan { trace, .. }
            | Self::PartialSkeleton { trace, .. }
            | Self::EscalateFullBroca { trace } => trace,
        }
    }
}

#[derive(Debug, Clone)]
pub enum StriatumFidOutcome {
    /// High-confidence hard-negative abstention (`q_hat >= halt_prob_threshold && abstain_prob >= 0.5`).
    Abstain {
        abstain_prob: f32,
        trace: StriatumTrace,
    },
    /// Filtered per-citation support mask (`[bool; 8]`) passed into `Broca-32M` Cross-KV projection.
    SupportFilter {
        support_mask: [bool; 8],
        abstain_prob: f32,
        trace: StriatumTrace,
    },
    /// Unsettled, non-finite, or OOD -> run full `Broca-32M` unfiltered.
    EscalateFullBroca { trace: StriatumTrace },
}

impl StriatumFidOutcome {
    #[inline]
    pub fn trace(&self) -> &StriatumTrace {
        match self {
            Self::Abstain { trace, .. }
            | Self::SupportFilter { trace, .. }
            | Self::EscalateFullBroca { trace } => trace,
        }
    }

    #[inline]
    pub fn into_trace(self) -> StriatumTrace {
        match self {
            Self::Abstain { trace, .. }
            | Self::SupportFilter { trace, .. }
            | Self::EscalateFullBroca { trace } => trace,
        }
    }
}

/// Returns `true` iff every scalar diagnostic in `trace` is IEEE-754 finite (`!is_nan() && !is_infinite()`).
#[inline]
pub fn trace_metrics_are_finite(trace: &StriatumTrace) -> bool {
    trace.q_halt_prob.is_finite()
        && trace.glial_tension.is_finite()
        && trace.glial_zscore.is_finite()
        && trace.fp_delta.is_finite()
        && trace.readout_max_fp_delta.is_finite()
        && trace.min_logit_margin.is_finite()
        && trace.selective_confidence.is_finite()
}

#[inline]
fn finite_le(a: f32, b: f32) -> bool {
    a.is_finite() && b.is_finite() && a <= b
}

#[inline]
fn finite_ge(a: f32, b: f32) -> bool {
    a.is_finite() && b.is_finite() && a >= b
}

#[inline]
fn finite_lt(a: f32, b: f32) -> bool {
    a.is_finite() && b.is_finite() && a < b
}

#[inline]
fn terminal_trace_admissible_mode_a(cfg: &StriatumConfig, trace: &StriatumTrace) -> bool {
    if !trace_metrics_are_finite(trace)
        || !finite_le(trace.glial_zscore, cfg.max_glial_zscore)
        || !finite_ge(trace.q_halt_prob, cfg.min_commit_prob)
    {
        return false;
    }
    match cfg.commit_policy {
        StriatumCommitPolicy::SelectiveBestEffort => true,
        StriatumCommitPolicy::StrictConverged => match trace.termination {
            StriatumTerminationReason::ConvergedSeg0 => {
                finite_ge(trace.q_halt_prob, cfg.seg0_halt_prob_threshold)
                    && finite_ge(trace.min_logit_margin, cfg.seg0_margin_threshold)
            }
            StriatumTerminationReason::ConvergedFixedPoint => {
                finite_ge(trace.q_halt_prob, cfg.halt_prob_threshold)
                    && finite_lt(trace.fp_delta, cfg.fp_delta_threshold)
            }
            StriatumTerminationReason::DiscreteVerdictStable
            | StriatumTerminationReason::ProseFastBailout
            | StriatumTerminationReason::BudgetExhausted => false,
        },
    }
}

/// Pure Mode-A terminal acceptance gate separating `SelectiveBestEffort` from `StrictConverged`
/// and enforcing IEEE-754 finiteness + Glial OOD bounds (`Issue #86`).
pub fn evaluate_terminal_mode_a_gate(
    cfg: &StriatumConfig,
    decoded: StriatumPlanOutcome,
) -> StriatumPlanOutcome {
    if !terminal_trace_admissible_mode_a(cfg, decoded.trace()) {
        return StriatumPlanOutcome::EscalateFullBroca {
            trace: decoded.into_trace(),
        };
    }
    match decoded {
        StriatumPlanOutcome::DirectPlan { ops, trace } => {
            if !finite_ge(trace.selective_confidence, cfg.direct_plan_min_confidence) {
                StriatumPlanOutcome::EscalateFullBroca { trace }
            } else {
                StriatumPlanOutcome::DirectPlan { ops, trace }
            }
        }
        other => other,
    }
}

/// Pure Mode-B terminal acceptance gate (`Abstain | SupportFilter | EscalateFullBroca`)
/// separating `SelectiveBestEffort` from `StrictConverged` and enforcing IEEE-754 finiteness (`Issue #86`).
pub fn evaluate_terminal_mode_b_gate(
    cfg: &StriatumConfig,
    trace: StriatumTrace,
    abstain_logit: f32,
    raw_support_mask: [bool; 8],
    cite_cap: usize,
) -> StriatumFidOutcome {
    let cap = cite_cap.min(8);
    if !trace_metrics_are_finite(&trace)
        || !abstain_logit.is_finite()
        || !finite_le(trace.glial_zscore, cfg.max_glial_zscore)
        || !finite_ge(trace.q_halt_prob, cfg.min_commit_prob)
    {
        return StriatumFidOutcome::EscalateFullBroca { trace };
    }

    if cfg.commit_policy == StriatumCommitPolicy::StrictConverged {
        let mode_b_fp_thresh = cfg.fp_delta_threshold.min(0.08);
        let strict_ok = match trace.termination {
            StriatumTerminationReason::ConvergedSeg0 => {
                finite_ge(trace.q_halt_prob, cfg.seg0_halt_prob_threshold)
                    && finite_ge(trace.min_logit_margin, cfg.seg0_margin_threshold.max(6.0))
            }
            StriatumTerminationReason::ConvergedFixedPoint => {
                finite_ge(trace.q_halt_prob, cfg.halt_prob_threshold)
                    && finite_lt(trace.fp_delta, mode_b_fp_thresh)
            }
            StriatumTerminationReason::DiscreteVerdictStable
            | StriatumTerminationReason::ProseFastBailout
            | StriatumTerminationReason::BudgetExhausted => false,
        };
        if !strict_ok {
            return StriatumFidOutcome::EscalateFullBroca { trace };
        }
    }

    let abstain_prob = sigmoid_f32(abstain_logit);
    let abstain_conf = trace.q_halt_prob * sigmoid_f32(abstain_logit.abs());
    let filter_conf = trace.q_halt_prob * sigmoid_f32(trace.min_logit_margin);

    if abstain_prob >= 0.50 && finite_ge(abstain_conf, cfg.abstain_min_confidence) {
        return StriatumFidOutcome::Abstain {
            abstain_prob,
            trace,
        };
    }

    let mut support_mask = raw_support_mask;
    for slot in &mut support_mask[cap..] {
        *slot = false;
    }
    if abstain_prob >= 0.50 || !finite_ge(filter_conf, cfg.support_filter_min_confidence) {
        // Recall-safe fallback (`99.44%` 100%-cite-recall): retain all valid citations for Broca Cross-KV!
        support_mask = [false; 8];
        support_mask[..cap].fill(true);
    }

    StriatumFidOutcome::SupportFilter {
        support_mask,
        abstain_prob,
        trace,
    }
}

/// Pre-allocated zero-allocation scratchpad for one `StriatumTrm` evaluation (`~140 KiB`).
struct StriatumScratch {
    x_lifted: Vec<f32>,   // [16 * 384]
    x_s2: Vec<f32>,       // [16 * 384]
    x_proj: Vec<f32>,     // [16 * 384]
    y: Vec<f32>,          // [16 * 384]
    y_next: Vec<f32>,     // [16 * 384]
    z: Vec<f32>,          // [16 * 384]
    yz_cat: Vec<f32>,     // [16 * 768]
    h: Vec<f32>,          // [16 * 384]
    h_norm: Vec<f32>,     // [16 * 384]
    slot_gate: Vec<f32>,  // [32 * 384]
    slot_up: Vec<f32>,    // [32 * 384]
    h_s2: Vec<f32>,       // [16 * 384]
    gate_up: Vec<f32>,    // [16 * 1024]
    mid: Vec<f32>,        // [16 * 512]
    down_out: Vec<f32>,   // [16 * 384]
    step_s2: Vec<f32>,    // [16 * 384] padded for `gemm_s2_q8_l16` readout
    op_logits: Vec<f32>,  // [16 * 96]
    arg_logits: Vec<f32>, // [16 * 256]
    q_in: QuantizedInput,
}

impl StriatumScratch {
    fn new() -> Self {
        let canvas = STRIATUM_SLOTS * STRIATUM_DIM;
        Self {
            x_lifted: vec![0.0; canvas],
            x_s2: vec![0.0; canvas],
            x_proj: vec![0.0; canvas],
            y: vec![0.0; canvas],
            y_next: vec![0.0; canvas],
            z: vec![0.0; canvas],
            yz_cat: vec![0.0; STRIATUM_SLOTS * STRIATUM_YZ_DIM],
            h: vec![0.0; canvas],
            h_norm: vec![0.0; canvas],
            slot_gate: vec![0.0; STRIATUM_SLOT_MIX_DIM * STRIATUM_DIM],
            slot_up: vec![0.0; STRIATUM_SLOT_MIX_DIM * STRIATUM_DIM],
            h_s2: vec![0.0; canvas],
            gate_up: vec![0.0; STRIATUM_SLOTS * STRIATUM_GATE_UP_DIM],
            mid: vec![0.0; STRIATUM_SLOTS * STRIATUM_FF_DIM],
            down_out: vec![0.0; canvas],
            step_s2: vec![0.0; canvas],
            op_logits: vec![0.0; STRIATUM_SLOTS * STRIATUM_OPCODE_HEAD_ROWS],
            arg_logits: vec![0.0; STRIATUM_SLOTS * STRIATUM_ARG_HEAD_ROWS],
            q_in: QuantizedInput::with_capacity(STRIATUM_SLOTS * STRIATUM_FF_DIM),
        }
    }
}

struct LayerSlotMixer {
    slot_gate: Vec<f32>, // [32, 16]
    slot_up: Vec<f32>,   // [32, 16]
    slot_down: Vec<f32>, // [16, 32]
}

struct StriatumInner {
    weights: MmapWeights,
    config: StriatumConfig,
    b_think: Vec<f32>,                         // [384]
    b_commit: Vec<f32>,                        // [384]
    layers: [LayerSlotMixer; STRIATUM_LAYERS], // F32 16-slot mixers
    alpha_think: f32,
    alpha_commit: f32,
    slot_role_emb: [Vec<f32>; 2], // [16 * 384] per mode
    y_init_s2: [Vec<f32>; 2],     // [16 * 384] normalized onto (S^2)^128
    z_init_s2: [Vec<f32>; 2],     // [16 * 384] normalized onto (S^2)^128
    null_span: Vec<f32>,          // [384]
    head_fid: Vec<f32>,           // [4 * 384]
    head_fid_bias: [f32; 4],
    head_q_halt: Vec<f32>, // [385] (384 weights + 1 bias)
    glial_mu: f32,
    glial_sigma: f32,
    scratch_pool: [Mutex<Option<StriatumScratch>>; 2],
}

/// Pure-Rust `striatum-trm-v1` sub-cortex (`~2.25 MiB` `Separated Q8_0` `.safetensors`).
#[derive(Clone)]
pub struct StriatumTrm {
    inner: Arc<StriatumInner>,
}

impl StriatumTrm {
    pub fn new(weights: MmapWeights, config: StriatumConfig) -> Result<Self> {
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

        check_q8("w_in_lift", STRIATUM_DIM, STRIATUM_DIM)?;
        check_q8("w_x", STRIATUM_DIM, STRIATUM_DIM)?;
        check_q8("w_yz_think", STRIATUM_DIM, STRIATUM_YZ_DIM)?;
        check_q8("w_yz_commit", STRIATUM_DIM, STRIATUM_YZ_DIM)?;
        for l in 0..STRIATUM_LAYERS {
            check_q8(
                &format!("layers.{l}.w_gate_up"),
                STRIATUM_GATE_UP_DIM,
                STRIATUM_DIM,
            )?;
            check_q8(&format!("layers.{l}.w_down"), STRIATUM_DIM, STRIATUM_FF_DIM)?;
        }
        check_q8("head_opcode", STRIATUM_OPCODE_HEAD_ROWS, STRIATUM_DIM)?;
        check_q8("head_arg_src", STRIATUM_ARG_HEAD_ROWS, STRIATUM_DIM)?;

        let b_think = weights.load_f32_tensor(&["b_think"], &[STRIATUM_DIM])?;
        let b_commit = weights.load_f32_tensor(&["b_commit"], &[STRIATUM_DIM])?;

        let load_mixer = |l: usize| -> Result<LayerSlotMixer> {
            Ok(LayerSlotMixer {
                slot_gate: weights.load_f32_tensor(
                    &[&format!("layers.{l}.slot_gate")],
                    &[STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS],
                )?,
                slot_up: weights.load_f32_tensor(
                    &[&format!("layers.{l}.slot_up")],
                    &[STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS],
                )?,
                slot_down: weights.load_f32_tensor(
                    &[&format!("layers.{l}.slot_down")],
                    &[STRIATUM_SLOTS, STRIATUM_SLOT_MIX_DIM],
                )?,
            })
        };
        let layers = [load_mixer(0)?, load_mixer(1)?];

        let alpha_v = if weights.contains("alpha_carry") {
            weights.load_f32_tensor(&["alpha_carry"], &[2])?
        } else {
            vec![0.35, 0.35]
        };

        let role_raw =
            weights.load_f32_tensor(&["slot_role_emb"], &[2, STRIATUM_SLOTS, STRIATUM_DIM])?;
        let y_raw = weights.load_f32_tensor(&["y_init"], &[2, STRIATUM_SLOTS, STRIATUM_DIM])?;
        let z_raw = weights.load_f32_tensor(&["z_init"], &[2, STRIATUM_SLOTS, STRIATUM_DIM])?;
        let canvas = STRIATUM_SLOTS * STRIATUM_DIM;

        let slot_role_emb = [role_raw[..canvas].to_vec(), role_raw[canvas..].to_vec()];
        let mut y0 = y_raw[..canvas].to_vec();
        let mut y1 = y_raw[canvas..].to_vec();
        let mut z0 = z_raw[..canvas].to_vec();
        let mut z1 = z_raw[canvas..].to_vec();
        normalize_s2_flat_in_place(&mut y0, 1e-8);
        normalize_s2_flat_in_place(&mut y1, 1e-8);
        normalize_s2_flat_in_place(&mut z0, 1e-8);
        normalize_s2_flat_in_place(&mut z1, 1e-8);

        let null_span = if weights.contains("null_span") {
            weights.load_f32_tensor(&["null_span"], &[STRIATUM_DIM])?
        } else {
            vec![0.0; STRIATUM_DIM]
        };

        let head_fid = weights.load_f32_tensor(&["head_fid"], &[4, STRIATUM_DIM])?;
        let head_fid_bias = if weights.contains("head_fid_bias") {
            let v = weights.load_f32_tensor(&["head_fid_bias"], &[4])?;
            [v[0], v[1], v[2], v[3]]
        } else {
            [0.0; 4]
        };
        let head_q_halt = weights.load_f32_tensor(&["head_q_halt"], &[STRIATUM_DIM + 1])?;
        let glial_calib = weights.load_f32_tensor(&["glial_calib"], &[2])?;

        Ok(Self {
            inner: Arc::new(StriatumInner {
                weights,
                config,
                b_think,
                b_commit,
                layers,
                alpha_think: alpha_v[0],
                alpha_commit: alpha_v[1],
                slot_role_emb,
                y_init_s2: [y0, y1],
                z_init_s2: [z0, z1],
                null_span,
                head_fid,
                head_fid_bias,
                head_q_halt,
                glial_mu: glial_calib[0],
                glial_sigma: glial_calib[1].abs().max(1e-4),
                scratch_pool: [
                    Mutex::new(Some(StriatumScratch::new())),
                    Mutex::new(Some(StriatumScratch::new())),
                ],
            }),
        })
    }

    pub fn deterministic_default(config: StriatumConfig) -> Result<Self> {
        let bytes = build_deterministic_striatum_q8_bytes(0x5050_D21E_0005)?;
        let weights = MmapWeights::from_bytes(bytes)?;
        Self::new(weights, config)
    }

    #[inline]
    pub fn config(&self) -> &StriatumConfig {
        &self.inner.config
    }

    #[inline]
    pub fn null_span(&self) -> &[f32] {
        &self.inner.null_span
    }

    fn with_scratch<R>(&self, f: impl FnOnce(&StriatumInner, &mut StriatumScratch) -> R) -> R {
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
        let mut overflow = StriatumScratch::new();
        f(inn, &mut overflow)
    }

    /// Lift raw `[16, 384]` Platonic canvas via dynamic-`Q8` `w_in_lift [384, 384]` + `slot_role_emb`
    /// onto $(S^2)^{128}$ (`eps_sq = 0.05^2`), then precompute `x_proj = gemm_s2_q8_l16(x_s2, w_x)`.
    pub fn lift_and_project_x(
        &self,
        mode: StriatumMode,
        raw_canvas_16x384: &[f32],
        out_x_s2: &mut [f32],
        out_x_proj: &mut [f32],
    ) {
        assert_eq!(raw_canvas_16x384.len(), STRIATUM_SLOTS * STRIATUM_DIM);
        assert_eq!(out_x_s2.len(), STRIATUM_SLOTS * STRIATUM_DIM);
        assert_eq!(out_x_proj.len(), STRIATUM_SLOTS * STRIATUM_DIM);

        self.with_scratch(|inn, sc| {
            Self::lift_and_project_x_inner(inn, sc, mode, raw_canvas_16x384);
            out_x_s2.copy_from_slice(&sc.x_s2);
            out_x_proj.copy_from_slice(&sc.x_proj);
        });
    }

    fn lift_and_project_x_inner(
        inn: &StriatumInner,
        sc: &mut StriatumScratch,
        mode: StriatumMode,
        raw_canvas_16x384: &[f32],
    ) {
        let w_lift = inn.weights.q8_matrix("w_in_lift").expect("checked at init");
        let w_x = inn.weights.q8_matrix("w_x").expect("checked at init");
        quantize_activations_q8(
            raw_canvas_16x384,
            STRIATUM_SLOTS,
            STRIATUM_DIM,
            &mut sc.q_in,
        );
        matmul_q8(&sc.q_in, &w_lift, None, &mut sc.x_lifted);

        let role = &inn.slot_role_emb[mode as usize];
        for i in 0..(STRIATUM_SLOTS * STRIATUM_DIM) {
            sc.x_s2[i] = sc.x_lifted[i] + role[i];
        }
        normalize_s2_flat_in_place(&mut sc.x_s2, STRIATUM_LIFT_EPS_SQ);
        gemm_s2_q8_l16(&sc.x_s2, &w_x, None, &mut sc.x_proj);
    }

    /// Execute one `think` step (`z` update given `(x_proj, y, z)`). Exposed for `trm_omits_x_on_commit` parity tests.
    pub fn trm_net_think(
        &self,
        x_proj: &[f32],
        y: &[f32],
        z: &[f32],
        out_z_next: &mut [f32],
    ) -> f32 {
        self.with_scratch(|inn, sc| Self::net_step_inner(inn, sc, Some(x_proj), y, z, out_z_next))
    }

    /// Execute one `commit` step (`y` update given `(y, z)` with `x_proj` strictly OMITTED!).
    pub fn trm_net_commit(&self, y: &[f32], z: &[f32], out_y_next: &mut [f32]) -> f32 {
        self.with_scratch(|inn, sc| Self::net_step_inner(inn, sc, None, y, z, out_y_next))
    }

    fn net_step_inner(
        inn: &StriatumInner,
        sc: &mut StriatumScratch,
        x_proj_opt: Option<&[f32]>,
        y: &[f32],
        z: &[f32],
        out_spin: &mut [f32],
    ) -> f32 {
        // Concatenate `[y; z]` per slot -> `[16, 768]` on `(S^2)^256`
        for slot in 0..STRIATUM_SLOTS {
            let src_off = slot * STRIATUM_DIM;
            let dst_off = slot * STRIATUM_YZ_DIM;
            sc.yz_cat[dst_off..dst_off + STRIATUM_DIM]
                .copy_from_slice(&y[src_off..src_off + STRIATUM_DIM]);
            sc.yz_cat[dst_off + STRIATUM_DIM..dst_off + STRIATUM_YZ_DIM]
                .copy_from_slice(&z[src_off..src_off + STRIATUM_DIM]);
        }

        let (prev_spin, alpha_carry) = if let Some(xp) = x_proj_opt {
            let w_think = inn
                .weights
                .q8_matrix("w_yz_think")
                .expect("checked at init");
            gemm_s2_q8_l16(&sc.yz_cat, &w_think, Some(&inn.b_think), &mut sc.h);
            for i in 0..(STRIATUM_SLOTS * STRIATUM_DIM) {
                sc.h[i] += xp[i];
            }
            (z, inn.alpha_think)
        } else {
            let w_commit = inn
                .weights
                .q8_matrix("w_yz_commit")
                .expect("checked at init");
            gemm_s2_q8_l16(&sc.yz_cat, &w_commit, Some(&inn.b_commit), &mut sc.h);
            (y, inn.alpha_commit)
        };

        // 2-layer weight-shared `TRM-MLP` (`Spec 05` §3.3)
        for l in 0..STRIATUM_LAYERS {
            let mixer = &inn.layers[l];
            // 1. Per-slot RMS scale + bidirectional F32 16-slot SwiGLU mixer
            let inv_d = 1.0 / (STRIATUM_DIM as f32);
            for slot in 0..STRIATUM_SLOTS {
                let row = &sc.h[slot * STRIATUM_DIM..(slot + 1) * STRIATUM_DIM];
                let mut sq = 0.0f32;
                for &v in row {
                    sq += v * v;
                }
                let inv_rms = 1.0 / (sq * inv_d + 1e-6).sqrt();
                let dst = &mut sc.h_norm[slot * STRIATUM_DIM..(slot + 1) * STRIATUM_DIM];
                for d in 0..STRIATUM_DIM {
                    dst[d] = row[d] * inv_rms;
                }
            }

            sc.slot_gate.fill(0.0);
            sc.slot_up.fill(0.0);
            for m in 0..STRIATUM_SLOT_MIX_DIM {
                let g_w = &mixer.slot_gate[m * STRIATUM_SLOTS..(m + 1) * STRIATUM_SLOTS];
                let u_w = &mixer.slot_up[m * STRIATUM_SLOTS..(m + 1) * STRIATUM_SLOTS];
                let g_dst = &mut sc.slot_gate[m * STRIATUM_DIM..(m + 1) * STRIATUM_DIM];
                let u_dst = &mut sc.slot_up[m * STRIATUM_DIM..(m + 1) * STRIATUM_DIM];
                for s in 0..STRIATUM_SLOTS {
                    let gw = g_w[s];
                    let uw = u_w[s];
                    let src = &sc.h_norm[s * STRIATUM_DIM..(s + 1) * STRIATUM_DIM];
                    for d in 0..STRIATUM_DIM {
                        g_dst[d] += gw * src[d];
                        u_dst[d] += uw * src[d];
                    }
                }
                for d in 0..STRIATUM_DIM {
                    let g = g_dst[d];
                    let silu = g / (1.0 + (-g).exp());
                    g_dst[d] = silu * u_dst[d];
                }
            }

            for s in 0..STRIATUM_SLOTS {
                let d_w =
                    &mixer.slot_down[s * STRIATUM_SLOT_MIX_DIM..(s + 1) * STRIATUM_SLOT_MIX_DIM];
                let h_dst = &mut sc.h[s * STRIATUM_DIM..(s + 1) * STRIATUM_DIM];
                for m in 0..STRIATUM_SLOT_MIX_DIM {
                    let dw = d_w[m];
                    let mid_row = &sc.slot_gate[m * STRIATUM_DIM..(m + 1) * STRIATUM_DIM];
                    for d in 0..STRIATUM_DIM {
                        h_dst[d] += dw * mid_row[d];
                    }
                }
            }

            // 2. Quantized `Q8_0` channel SwiGLU (`[16, 384] -> [16, 1024] -> [16, 512] -> [16, 384]`)
            sc.h_s2.copy_from_slice(&sc.h);
            normalize_s2_flat_in_place(&mut sc.h_s2, 1e-8);
            let w_gu = inn
                .weights
                .q8_matrix(&format!("layers.{l}.w_gate_up"))
                .expect("checked at init");
            let w_dn = inn
                .weights
                .q8_matrix(&format!("layers.{l}.w_down"))
                .expect("checked at init");

            gemm_s2_q8_l16(&sc.h_s2, &w_gu, None, &mut sc.gate_up);
            for slot in 0..STRIATUM_SLOTS {
                let gu =
                    &sc.gate_up[slot * STRIATUM_GATE_UP_DIM..(slot + 1) * STRIATUM_GATE_UP_DIM];
                let mid_dst = &mut sc.mid[slot * STRIATUM_FF_DIM..(slot + 1) * STRIATUM_FF_DIM];
                for j in 0..STRIATUM_FF_DIM {
                    let g = gu[j];
                    let silu = g / (1.0 + (-g).exp());
                    mid_dst[j] = silu * gu[STRIATUM_FF_DIM + j];
                }
            }

            // Preserve SwiGLU amplitude via dynamic `ScratchArena` Q8 (`MSG-002` `PF-07`)
            quantize_activations_q8(&sc.mid, STRIATUM_SLOTS, STRIATUM_FF_DIM, &mut sc.q_in);
            matmul_q8(&sc.q_in, &w_dn, None, &mut sc.down_out);
            for i in 0..(STRIATUM_SLOTS * STRIATUM_DIM) {
                sc.h[i] += sc.down_out[i];
            }
        }

        // 3. Glial carry projection onto `(S^2)^128` + mean Glial Tension
        let mut sum_tension = 0.0f32;
        for i in 0..(STRIATUM_SLOTS * STRIATUM_SPINS) {
            let b = i * 3;
            let raw = [
                sc.h[b] + alpha_carry * prev_spin[b],
                sc.h[b + 1] + alpha_carry * prev_spin[b + 1],
                sc.h[b + 2] + alpha_carry * prev_spin[b + 2],
            ];
            sum_tension += norm3_sq(raw).sqrt();
            let s = normalize_s2_triplet(raw, 1e-8);
            out_spin[b] = s[0];
            out_spin[b + 1] = s[1];
            out_spin[b + 2] = s[2];
        }
        sum_tension / ((STRIATUM_SLOTS * STRIATUM_SPINS) as f32)
    }

    fn think_in_scratch(inn: &StriatumInner, sc: &mut StriatumScratch) {
        let mut x_proj = [0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
        let mut y_buf = [0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
        let mut z_buf = [0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
        x_proj.copy_from_slice(&sc.x_proj);
        y_buf.copy_from_slice(&sc.y);
        z_buf.copy_from_slice(&sc.z);
        let mut z_out = [0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
        let _ = Self::net_step_inner(inn, sc, Some(&x_proj), &y_buf, &z_buf, &mut z_out);
        sc.z.copy_from_slice(&z_out);
    }

    fn commit_in_scratch(inn: &StriatumInner, sc: &mut StriatumScratch) -> f32 {
        let mut y_buf = [0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
        let mut z_buf = [0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
        y_buf.copy_from_slice(&sc.y);
        z_buf.copy_from_slice(&sc.z);
        let mut y_out = [0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
        let g = Self::net_step_inner(inn, sc, None, &y_buf, &z_buf, &mut y_out);
        sc.y_next.copy_from_slice(&y_out);
        g
    }

    fn eval_mode_a_heads_in_scratch(inn: &StriatumInner, sc: &mut StriatumScratch) {
        sc.step_s2.copy_from_slice(&sc.y);
        for step in 0..4 {
            let src = (12 + step) * STRIATUM_DIM;
            let dst = step * STRIATUM_DIM;
            sc.step_s2.copy_within(src..src + STRIATUM_DIM, dst);
        }
        let w_op = inn
            .weights
            .q8_matrix("head_opcode")
            .expect("checked at init");
        let w_arg = inn
            .weights
            .q8_matrix("head_arg_src")
            .expect("checked at init");
        gemm_s2_q8_l16(&sc.step_s2, &w_op, None, &mut sc.op_logits);
        gemm_s2_q8_l16(&sc.step_s2, &w_arg, None, &mut sc.arg_logits);
    }

    /// Run Mode A (`Action-Slot & 43-Source Register/DAG Planner`) end-to-end with zero heap allocations
    /// inside the recursive loop (`Spec 05` §4, `MSG-006` §§1–2).
    pub fn plan_mode_a(
        &self,
        raw_canvas_16x384: &[f32],
        verb: BrocaVerbProfile,
        initial_regs: ActiveRegisterMask,
        spans: &[Option<&str>; 4],
        raw_query_fallback: &str,
    ) -> StriatumPlanOutcome {
        self.with_scratch(|inn, sc| {
            Self::lift_and_project_x_inner(inn, sc, StriatumMode::Plan, raw_canvas_16x384);
            sc.y.copy_from_slice(&inn.y_init_s2[StriatumMode::Plan as usize]);
            sc.z.copy_from_slice(&inn.z_init_s2[StriatumMode::Plan as usize]);

            let max_segs = inn.config.max_sup_segments.max(1);
            let n_ticks = inn.config.n_latent_ticks.max(1);
            let mut last_q_prob = 0.0f32;
            let mut last_glial = 0.0f32;
            let mut last_zscore = 0.0f32;
            let mut last_ro_mean = f32::INFINITY;
            let mut last_ro_max = f32::INFINITY;
            let mut last_margin = 0.0f32;
            let mut prev_verdict_hash: Option<u64> = None;
            let mut segs_used = max_segs;
            let mut termination = StriatumTerminationReason::BudgetExhausted;

            for seg in 0..max_segs {
                for _ in 0..n_ticks {
                    Self::think_in_scratch(inn, sc);
                }
                last_glial = Self::commit_in_scratch(inn, sc);
                let (ro_mean, ro_max) =
                    readout_triplet_dist_stats(&sc.y_next, &sc.y, StriatumMode::Plan, 0);
                last_ro_mean = ro_mean;
                last_ro_max = ro_max;
                let q_logit = eval_q_halt_logit(&inn.head_q_halt, &sc.y_next, &sc.z);
                last_q_prob = sigmoid_f32(q_logit);
                last_zscore = (last_glial - inn.glial_mu).abs() / inn.glial_sigma;
                sc.y.copy_from_slice(&sc.y_next);

                Self::eval_mode_a_heads_in_scratch(inn, sc);
                let (min_m, v_hash, prose_fast_bailout) = measure_mode_a_margin_and_hash(
                    &sc.op_logits[..4 * STRIATUM_OPCODE_HEAD_ROWS],
                    &sc.arg_logits[..4 * STRIATUM_ARG_HEAD_ROWS],
                    verb,
                    initial_regs,
                    spans,
                    raw_query_fallback,
                    inn.config.seg0_prose_bailout_margin_threshold,
                );
                last_margin = min_m;

                let sel_conf_now = last_q_prob * sigmoid_f32(0.25 * min_m);
                let step_finite = last_q_prob.is_finite()
                    && last_glial.is_finite()
                    && last_zscore.is_finite()
                    && ro_mean.is_finite()
                    && ro_max.is_finite()
                    && min_m.is_finite()
                    && sel_conf_now.is_finite();
                let exit_reason = if !step_finite
                    || !finite_le(last_zscore, inn.config.max_glial_zscore)
                {
                    None
                } else if seg == 0 {
                    if last_q_prob >= inn.config.seg0_halt_prob_threshold
                        && min_m >= inn.config.seg0_margin_threshold
                        && sel_conf_now >= inn.config.direct_plan_min_confidence
                    {
                        Some(StriatumTerminationReason::ConvergedSeg0)
                    } else if prose_fast_bailout {
                        Some(StriatumTerminationReason::ProseFastBailout)
                    } else {
                        None
                    }
                } else if last_q_prob >= inn.config.halt_prob_threshold {
                    if ro_mean < inn.config.fp_delta_threshold {
                        Some(StriatumTerminationReason::ConvergedFixedPoint)
                    } else if inn.config.commit_policy == StriatumCommitPolicy::SelectiveBestEffort
                        && prev_verdict_hash == Some(v_hash)
                    {
                        Some(StriatumTerminationReason::DiscreteVerdictStable)
                    } else {
                        None
                    }
                } else {
                    None
                };
                prev_verdict_hash = Some(v_hash);

                if let Some(reason) = exit_reason {
                    termination = reason;
                    segs_used = seg + 1;
                    break;
                }
            }

            let sel_conf = last_q_prob * sigmoid_f32(0.25 * last_margin);
            let trace = StriatumTrace {
                segments_used: segs_used,
                termination,
                q_halt_prob: last_q_prob,
                glial_tension: last_glial,
                glial_zscore: last_zscore,
                fp_delta: last_ro_mean,
                readout_max_fp_delta: last_ro_max,
                min_logit_margin: last_margin,
                selective_confidence: sel_conf,
            };

            if !terminal_trace_admissible_mode_a(&inn.config, &trace) {
                return StriatumPlanOutcome::EscalateFullBroca { trace };
            }

            let decoded = decode_planfsm_mode_a(
                &sc.op_logits[..4 * STRIATUM_OPCODE_HEAD_ROWS],
                &sc.arg_logits[..4 * STRIATUM_ARG_HEAD_ROWS],
                verb,
                initial_regs,
                spans,
                raw_query_fallback,
                trace,
            );

            evaluate_terminal_mode_a_gate(&inn.config, decoded)
        })
    }

    /// Run Mode B (`Grounded FiD Multi-Hop Citation Filter & Hard-Negative Abstain Gate`, `Spec 05` §4, `MSG-006` §§1–2).
    pub fn fid_gate_mode_b(
        &self,
        raw_canvas_16x384: &[f32],
        num_citations: usize,
    ) -> StriatumFidOutcome {
        self.with_scratch(|inn, sc| {
            let cite_cap = num_citations.min(8);
            Self::lift_and_project_x_inner(inn, sc, StriatumMode::FidGate, raw_canvas_16x384);
            sc.y.copy_from_slice(&inn.y_init_s2[StriatumMode::FidGate as usize]);
            sc.z.copy_from_slice(&inn.z_init_s2[StriatumMode::FidGate as usize]);

            let max_segs = inn.config.max_sup_segments.max(1);
            let n_ticks = inn.config.n_latent_ticks.max(1);
            let mut last_q_prob = 0.0f32;
            let mut last_glial = 0.0f32;
            let mut last_zscore = 0.0f32;
            let mut last_ro_mean = f32::INFINITY;
            let mut last_ro_max = f32::INFINITY;
            let mut last_abstain_logit = 0.0f32;
            let mut last_support_mask = [false; 8];
            let mut last_margin = 0.0f32;
            let mut prev_verdict_hash: Option<u64> = None;
            let mut segs_used = max_segs;
            let mut termination = StriatumTerminationReason::BudgetExhausted;

            for seg in 0..max_segs {
                for _ in 0..n_ticks {
                    Self::think_in_scratch(inn, sc);
                }
                last_glial = Self::commit_in_scratch(inn, sc);
                let (ro_mean, ro_max) =
                    readout_triplet_dist_stats(&sc.y_next, &sc.y, StriatumMode::FidGate, cite_cap);
                last_ro_mean = ro_mean;
                last_ro_max = ro_max;
                let q_logit = eval_q_halt_logit(&inn.head_q_halt, &sc.y_next, &sc.z);
                last_q_prob = sigmoid_f32(q_logit);
                last_zscore = (last_glial - inn.glial_mu).abs() / inn.glial_sigma;
                sc.y.copy_from_slice(&sc.y_next);

                let (abs_l, sup_m, eff_m, v_hash) =
                    eval_mode_b_heads(&sc.y, &inn.head_fid, &inn.head_fid_bias, cite_cap);
                last_abstain_logit = abs_l;
                last_support_mask = sup_m;
                last_margin = eff_m;

                // Mode B compares up to 8 citation passages against Slot 0 through the rank-32
                // slot mixer (`Seg 0: 54.7% -> Seg 1: 64.5% -> Seg 2: 69.0%`), so require tight
                // readout spin convergence (`ro_mean < 0.08`) before halting early on `seg >= 1`.
                let mode_b_fp_thresh = inn.config.fp_delta_threshold.min(0.08);
                let step_finite = last_q_prob.is_finite()
                    && last_glial.is_finite()
                    && last_zscore.is_finite()
                    && ro_mean.is_finite()
                    && ro_max.is_finite()
                    && abs_l.is_finite()
                    && eff_m.is_finite();
                let exit_reason =
                    if !step_finite || !finite_le(last_zscore, inn.config.max_glial_zscore) {
                        None
                    } else if seg == 0 {
                        if last_q_prob >= inn.config.seg0_halt_prob_threshold
                            && eff_m >= inn.config.seg0_margin_threshold.max(6.0)
                        {
                            Some(StriatumTerminationReason::ConvergedSeg0)
                        } else {
                            None
                        }
                    } else if last_q_prob >= inn.config.halt_prob_threshold
                        && ro_mean < mode_b_fp_thresh
                        && prev_verdict_hash == Some(v_hash)
                    {
                        Some(StriatumTerminationReason::ConvergedFixedPoint)
                    } else {
                        None
                    };
                prev_verdict_hash = Some(v_hash);

                if let Some(reason) = exit_reason {
                    termination = reason;
                    segs_used = seg + 1;
                    break;
                }
            }

            let abstain_prob = sigmoid_f32(last_abstain_logit);
            let abstain_conf = last_q_prob * sigmoid_f32(last_abstain_logit.abs());
            let filter_conf = last_q_prob * sigmoid_f32(last_margin);
            let sel_conf = if abstain_prob >= 0.50 {
                abstain_conf
            } else {
                filter_conf
            };
            let trace = StriatumTrace {
                segments_used: segs_used,
                termination,
                q_halt_prob: last_q_prob,
                glial_tension: last_glial,
                glial_zscore: last_zscore,
                fp_delta: last_ro_mean,
                readout_max_fp_delta: last_ro_max,
                min_logit_margin: last_margin,
                selective_confidence: sel_conf,
            };

            evaluate_terminal_mode_b_gate(
                &inn.config,
                trace,
                last_abstain_logit,
                last_support_mask,
                cite_cap,
            )
        })
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn readout_triplet_dist_stats(
    a: &[f32],
    b: &[f32],
    mode: StriatumMode,
    cite_cap: usize,
) -> (f32, f32) {
    let mut sum_d = 0.0f32;
    let mut max_d = 0.0f32;
    let mut count = 0usize;
    for slot in 0..STRIATUM_SLOTS {
        let active = match mode {
            StriatumMode::Plan => (12..16).contains(&slot),
            StriatumMode::FidGate => slot == 12 || (slot >= 1 && slot <= cite_cap),
        };
        if !active {
            continue;
        }
        let sa = &a[slot * STRIATUM_DIM..(slot + 1) * STRIATUM_DIM];
        let sb = &b[slot * STRIATUM_DIM..(slot + 1) * STRIATUM_DIM];
        for (ta, tb) in sa
            .as_chunks::<3>()
            .0
            .iter()
            .zip(sb.as_chunks::<3>().0.iter())
        {
            let d = norm3_sq([ta[0] - tb[0], ta[1] - tb[1], ta[2] - tb[2]]);
            sum_d += d;
            if d > max_d {
                max_d = d;
            }
            count += 1;
        }
    }
    (sum_d / (count.max(1) as f32), max_d)
}

fn eval_mode_b_heads(
    y: &[f32],
    head_fid: &[f32],
    head_fid_bias: &[f32; 4],
    cite_cap: usize,
) -> (f32, [bool; 8], f32, u64) {
    let slot12 = &y[12 * STRIATUM_DIM..13 * STRIATUM_DIM];
    let w_abstain = &head_fid[0..STRIATUM_DIM];
    let mut abstain_logit = head_fid_bias[0];
    for d in 0..STRIATUM_DIM {
        abstain_logit += w_abstain[d] * slot12[d];
    }
    let abs_margin = abstain_logit.abs();
    let pred_abs = abstain_logit >= 0.0;

    let w_sup = &head_fid[STRIATUM_DIM..2 * STRIATUM_DIM];
    let b_sup = head_fid_bias[1];
    let mut support_mask = [false; 8];
    let mut best_idx = 0usize;
    let mut best_logit = f32::NEG_INFINITY;
    let mut any_supported = false;
    let mut min_c_margin = f32::INFINITY;

    for (c, sup_dst) in support_mask.iter_mut().enumerate().take(cite_cap) {
        let slot_c = &y[(1 + c) * STRIATUM_DIM..(2 + c) * STRIATUM_DIM];
        let mut l = b_sup;
        for d in 0..STRIATUM_DIM {
            l += w_sup[d] * slot_c[d];
        }
        let cm = l.abs();
        if cm < min_c_margin {
            min_c_margin = cm;
        }
        if l > best_logit {
            best_logit = l;
            best_idx = c;
        }
        if l >= 0.0 {
            *sup_dst = true;
            any_supported = true;
        }
    }
    if !any_supported && cite_cap > 0 {
        support_mask[best_idx] = true;
    }

    let mut v_hash = 0xcbf2_9ce4_8422_2325u64 ^ u64::from(pred_abs);
    for &s in support_mask.iter().take(cite_cap) {
        v_hash = (v_hash ^ u64::from(s)).wrapping_mul(0x0100_0000_01b3);
    }
    let eff_margin = if pred_abs || !min_c_margin.is_finite() {
        abs_margin
    } else {
        abs_margin.min(min_c_margin)
    };
    (abstain_logit, support_mask, eff_margin, v_hash)
}

/// Zero-allocation stack pass computing `(min_active_logit_margin, discrete_verdict_hash, prose_fast_bailout)` for Mode A.
fn measure_mode_a_margin_and_hash(
    op_logits_4x96: &[f32],
    arg_logits_4x256: &[f32],
    verb: BrocaVerbProfile,
    mut regs: ActiveRegisterMask,
    spans: &[Option<&str>; 4],
    raw_query_fallback: &str,
    prose_bailout_margin: f32,
) -> (f32, u64, bool) {
    let mut prior_ops = [0usize; 4];
    let mut n_prior = 0usize;
    let mut min_margin = f32::INFINITY;
    let mut v_hash = 0xcbf2_9ce4_8422_2325u64;
    let mut prose_fast_bailout = false;

    for step_idx in 0..4 {
        let op_row = &op_logits_4x96
            [step_idx * STRIATUM_OPCODE_HEAD_ROWS..(step_idx + 1) * STRIATUM_OPCODE_HEAD_ROWS];
        let mut best_op = STRIATUM_OPCODE_NOP;
        let mut top1 = f32::NEG_INFINITY;
        let mut top2 = f32::NEG_INFINITY;

        let mut consider = |idx: usize, sc: f32| {
            let eff = if sc.is_finite() { sc } else { -1e30 };
            if best_op == STRIATUM_OPCODE_NOP && top1 == f32::NEG_INFINITY {
                best_op = idx;
                top1 = eff;
            } else if eff > top1 {
                top2 = top1;
                top1 = eff;
                best_op = idx;
            } else if eff > top2 {
                top2 = eff;
            }
        };

        if step_idx > 0 {
            consider(STRIATUM_OPCODE_NOP, op_row[STRIATUM_OPCODE_NOP]);
        }
        for (op_idx, &sc) in op_row.iter().enumerate().take(BROCA_NUM_TOOLS) {
            if op_allowed_for_verb(verb, op_idx) {
                consider(op_idx, sc);
            }
        }
        let mut step_op_margin = 0.0f32;
        if top2 > f32::NEG_INFINITY {
            let m_op = (top1 - top2).max(0.0);
            step_op_margin = m_op;
            if m_op < min_margin {
                min_margin = m_op;
            }
        }

        v_hash = (v_hash ^ (best_op as u64)).wrapping_mul(0x0100_0000_01b3);
        if best_op == STRIATUM_OPCODE_NOP {
            break;
        }

        let spec = BROCA_TOOL_SPECS[best_op];
        let step_arg_logits = &arg_logits_4x256
            [step_idx * STRIATUM_ARG_HEAD_ROWS..(step_idx + 1) * STRIATUM_ARG_HEAD_ROWS];
        let mut pos_idx = 0usize;

        for pass in 0..2 {
            let mask = if pass == 0 {
                spec.required_mask
            } else {
                spec.optional_mask
            };
            let is_required = pass == 0;
            for idx in 0..BROCA_NUM_ARGS {
                if pos_idx >= STRIATUM_ARG_POSITIONS {
                    break;
                }
                if (mask & (1u16 << idx)) == 0 {
                    continue;
                }
                let Some(slot) = BrocaArgSlot::from_index(idx) else {
                    continue;
                };
                let pos_logits = &step_arg_logits
                    [pos_idx * STRIATUM_ARG_SRC_STRIDE..(pos_idx + 1) * STRIATUM_ARG_SRC_STRIDE];
                pos_idx += 1;

                let mut allow = [false; STRIATUM_ACTIVE_SOURCES];
                if !is_required {
                    allow[StriatumArgSource::DefaultOmit.index()] = true;
                }
                match slot.value_kind() {
                    ArgValueKind::EnumMemType => {
                        for k in 0..6 {
                            allow[StriatumArgSource::MemType(k).index()] = true;
                        }
                    }
                    ArgValueKind::EnumLinkType => {
                        for k in 0..9 {
                            allow[StriatumArgSource::LinkType(k).index()] = true;
                        }
                    }
                    ArgValueKind::EnumVisibility => {
                        for k in 0..3 {
                            allow[StriatumArgSource::Visibility(k).index()] = true;
                        }
                    }
                    ArgValueKind::EnumBool => {
                        allow[StriatumArgSource::BoolVal(true).index()] = true;
                        allow[StriatumArgSource::BoolVal(false).index()] = true;
                    }
                    ArgValueKind::ProseText | ArgValueKind::CompactText => {
                        let mut any_span = false;
                        for (k, sp_opt) in spans.iter().enumerate() {
                            if sp_opt.is_some_and(|s| !s.trim().is_empty()) {
                                allow[StriatumArgSource::WernickeSpan(k as u8).index()] = true;
                                any_span = true;
                            }
                        }
                        if !any_span
                            && !raw_query_fallback.trim().is_empty()
                            && matches!(
                                slot,
                                BrocaArgSlot::Query | BrocaArgSlot::Content | BrocaArgSlot::Title
                            )
                        {
                            allow[StriatumArgSource::WernickeSpan(0).index()] = true;
                        }
                        allow[StriatumArgSource::NeedsBrocaProse.index()] = true;
                    }
                    ArgValueKind::EntityRef => {
                        if regs.has_last_saved {
                            allow[StriatumArgSource::LastSaved.index()] = true;
                        }
                        for k in 0..8 {
                            if (regs.recall_mask & (1u8 << k)) != 0 {
                                allow[StriatumArgSource::Recall(k).index()] = true;
                            }
                        }
                        for k in 0..4 {
                            if (regs.intent_mask & (1u8 << k)) != 0 {
                                allow[StriatumArgSource::Intent(k).index()] = true;
                            }
                        }
                        for (j, &po) in prior_ops.iter().take(n_prior.min(3)).enumerate() {
                            if op_produces_memory_id(po) {
                                allow[StriatumArgSource::StepOut(j as u8).index()] = true;
                            }
                        }
                        allow[StriatumArgSource::NeedsBrocaProse.index()] = true;
                    }
                    ArgValueKind::EpisodeRef => {
                        if regs.has_active_episode {
                            allow[StriatumArgSource::ActiveEpisode.index()] = true;
                        }
                        for (j, &po) in prior_ops.iter().take(n_prior.min(3)).enumerate() {
                            if op_produces_episode_id(po) {
                                allow[StriatumArgSource::StepOut(j as u8).index()] = true;
                            }
                        }
                        allow[StriatumArgSource::NeedsBrocaProse.index()] = true;
                    }
                }

                let mut a_top1 = f32::NEG_INFINITY;
                let mut a_top2 = f32::NEG_INFINITY;
                let mut best_s = StriatumArgSource::NeedsBrocaProse.index();
                let mut valid_cnt = 0usize;
                for (s_idx, &ok) in allow.iter().enumerate() {
                    if !ok {
                        continue;
                    }
                    valid_cnt += 1;
                    let eff = if pos_logits[s_idx].is_finite() {
                        pos_logits[s_idx]
                    } else {
                        -1e30
                    };
                    if valid_cnt == 1 || eff > a_top1 {
                        a_top2 = a_top1;
                        a_top1 = eff;
                        best_s = s_idx;
                    } else if eff > a_top2 {
                        a_top2 = eff;
                    }
                }
                if valid_cnt >= 2 {
                    let m_a = (a_top1 - a_top2).max(0.0);
                    if m_a < min_margin {
                        min_margin = m_a;
                    }
                    let step_is_decisive = if step_idx == 0 {
                        step_op_margin >= 2.0
                    } else {
                        step_op_margin >= 2.5
                    };
                    if best_s == StriatumArgSource::NeedsBrocaProse.index()
                        && step_is_decisive
                        && m_a >= prose_bailout_margin
                    {
                        prose_fast_bailout = true;
                    }
                }
                v_hash = (v_hash ^ (best_s as u64)).wrapping_mul(0x0100_0000_01b3);
            }
        }

        prior_ops[n_prior] = best_op;
        n_prior += 1;
        advance_register_mask_for_op(&mut regs, best_op);
    }

    (
        if min_margin.is_finite() {
            min_margin
        } else {
            0.0
        },
        v_hash,
        prose_fast_bailout,
    )
}

fn eval_q_halt_logit(head_q_halt: &[f32], y_next: &[f32], z: &[f32]) -> f32 {
    let mut acc = head_q_halt[STRIATUM_DIM];
    // Pool verdict/step slots `12..=15` (`0.5 * (y_next + z)`, averaged across 4 slots = `* 0.125`)
    for (d, &qh_w) in head_q_halt.iter().enumerate().take(STRIATUM_DIM) {
        let mut sum = 0.0f32;
        for slot in 12..16 {
            let idx = slot * STRIATUM_DIM + d;
            sum += y_next[idx] + z[idx];
        }
        acc += qh_w * (0.125 * sum);
    }
    acc
}

#[inline]
fn op_allowed_for_verb(verb: BrocaVerbProfile, op_idx: usize) -> bool {
    let safety = BROCA_TOOL_SPECS[op_idx].safety;
    match verb {
        BrocaVerbProfile::AskReadOnly => safety == BrocaSafetyClass::Read,
        BrocaVerbProfile::SaveReadWrite => {
            matches!(safety, BrocaSafetyClass::Read | BrocaSafetyClass::Write)
        }
        BrocaVerbProfile::ActAll => true,
    }
}

#[inline]
fn op_produces_memory_id(op_idx: usize) -> bool {
    matches!(
        BROCA_TOOL_NAMES[op_idx],
        "remember"
            | "memory_store"
            | "session_save"
            | "store_intention"
            | "store_procedure"
            | "create_schema"
            | "recall"
            | "memory_search"
            | "session_recall"
            | "list_intentions"
    )
}

#[inline]
fn op_produces_episode_id(op_idx: usize) -> bool {
    BROCA_TOOL_NAMES[op_idx] == "episode_start"
}

fn advance_register_mask_for_op(regs: &mut ActiveRegisterMask, op_idx: usize) {
    match BROCA_TOOL_NAMES[op_idx] {
        "remember" | "memory_store" | "session_save" | "store_intention" | "store_procedure"
        | "create_schema" => {
            regs.has_last_saved = true;
            if BROCA_TOOL_NAMES[op_idx] == "store_intention" {
                regs.intent_mask |= 1;
            }
        }
        "recall" | "memory_search" | "session_recall" => {
            regs.recall_mask |= 1;
        }
        "episode_start" => {
            regs.has_active_episode = true;
        }
        "episode_end" => {
            regs.has_active_episode = false;
        }
        "list_intentions" => {
            regs.intent_mask |= 1;
        }
        _ => {}
    }
}

/// Ordered candidate argument positions (`[required_slots ++ optional_slots]`, up to `4`) for `op_idx`.
pub fn ordered_tool_arg_positions(op_idx: usize) -> Vec<(BrocaArgSlot, bool)> {
    let spec = BROCA_TOOL_SPECS[op_idx];
    let mut out = Vec::with_capacity(4);
    for idx in 0..BROCA_NUM_ARGS {
        if (spec.required_mask & (1u16 << idx)) != 0 {
            if let Some(slot) = BrocaArgSlot::from_index(idx) {
                out.push((slot, true));
            }
        }
    }
    for idx in 0..BROCA_NUM_ARGS {
        if out.len() >= STRIATUM_ARG_POSITIONS {
            break;
        }
        if (spec.optional_mask & (1u16 << idx)) != 0 {
            if let Some(slot) = BrocaArgSlot::from_index(idx) {
                out.push((slot, false));
            }
        }
    }
    out
}

/// Strictly grammar-masked `43`-source Mode A decoder (`MSG-002` §A `PF-06` & §B.3 #1).
///
/// Publicly exposed so unit tests (`trm_planfsm_zero_malformed`) can fuzz arbitrary logits and
/// register masks directly against `PlanFsm`'s 67-tool invariants.
pub fn decode_planfsm_mode_a(
    op_logits_4x96: &[f32],
    arg_logits_4x256: &[f32],
    verb: BrocaVerbProfile,
    mut regs: ActiveRegisterMask,
    spans: &[Option<&str>; 4],
    raw_query_fallback: &str,
    trace: StriatumTrace,
) -> StriatumPlanOutcome {
    let mut parsed_ops: Vec<ParsedBrocaOp> = Vec::with_capacity(4);
    let mut skeleton_steps: Vec<StriatumSkeletonStep> = Vec::with_capacity(4);
    let mut prior_op_indices: Vec<usize> = Vec::with_capacity(4);
    let mut needs_broca_prose = false;

    for step_idx in 0..4 {
        let op_row = &op_logits_4x96
            [step_idx * STRIATUM_OPCODE_HEAD_ROWS..(step_idx + 1) * STRIATUM_OPCODE_HEAD_ROWS];

        // Pick best verb-allowed opcode (`0..67`, plus `67 = NOP` allowed only once `>= 1` op emitted!)
        let mut best_op = STRIATUM_OPCODE_NOP;
        let mut best_op_score = if step_idx > 0 {
            op_row[STRIATUM_OPCODE_NOP]
        } else {
            f32::NEG_INFINITY
        };
        for (op_idx, &sc) in op_row.iter().enumerate().take(BROCA_NUM_TOOLS) {
            if !op_allowed_for_verb(verb, op_idx) {
                continue;
            }
            // Handle `-inf`/`NaN` safely so Step 0 always selects a valid verb-allowed tool
            if best_op == STRIATUM_OPCODE_NOP && best_op_score == f32::NEG_INFINITY {
                best_op = op_idx;
                best_op_score = if sc.is_finite() { sc } else { -1e30 };
            } else if sc > best_op_score {
                best_op = op_idx;
                best_op_score = sc;
            }
        }

        if best_op == STRIATUM_OPCODE_NOP {
            break;
        }

        let positions = ordered_tool_arg_positions(best_op);
        let step_arg_logits = &arg_logits_4x256
            [step_idx * STRIATUM_ARG_HEAD_ROWS..(step_idx + 1) * STRIATUM_ARG_HEAD_ROWS];

        let mut slots: [Option<RawSlotVal>; BROCA_NUM_ARGS] = Default::default();
        let mut step_bindings: Vec<(BrocaArgSlot, StriatumArgSource)> =
            Vec::with_capacity(positions.len());

        for (pos_idx, &(slot, is_required)) in positions.iter().enumerate() {
            let pos_logits = &step_arg_logits
                [pos_idx * STRIATUM_ARG_SRC_STRIDE..(pos_idx + 1) * STRIATUM_ARG_SRC_STRIDE];
            let kind = slot.value_kind();

            let mut allow = [false; STRIATUM_ACTIVE_SOURCES];
            if !is_required {
                allow[StriatumArgSource::DefaultOmit.index()] = true;
            }

            match kind {
                ArgValueKind::EnumMemType => {
                    for k in 0..6 {
                        allow[StriatumArgSource::MemType(k).index()] = true;
                    }
                }
                ArgValueKind::EnumLinkType => {
                    for k in 0..9 {
                        allow[StriatumArgSource::LinkType(k).index()] = true;
                    }
                }
                ArgValueKind::EnumVisibility => {
                    for k in 0..3 {
                        allow[StriatumArgSource::Visibility(k).index()] = true;
                    }
                }
                ArgValueKind::EnumBool => {
                    allow[StriatumArgSource::BoolVal(true).index()] = true;
                    allow[StriatumArgSource::BoolVal(false).index()] = true;
                }
                ArgValueKind::ProseText | ArgValueKind::CompactText => {
                    let mut any_span = false;
                    for (k, sp_opt) in spans.iter().enumerate() {
                        if sp_opt.is_some_and(|s| !s.trim().is_empty()) {
                            allow[StriatumArgSource::WernickeSpan(k as u8).index()] = true;
                            any_span = true;
                        }
                    }
                    if !any_span
                        && !raw_query_fallback.trim().is_empty()
                        && matches!(
                            slot,
                            BrocaArgSlot::Query | BrocaArgSlot::Content | BrocaArgSlot::Title
                        )
                    {
                        allow[StriatumArgSource::WernickeSpan(0).index()] = true;
                    }
                    allow[StriatumArgSource::NeedsBrocaProse.index()] = true;
                }
                ArgValueKind::EntityRef => {
                    if regs.has_last_saved {
                        allow[StriatumArgSource::LastSaved.index()] = true;
                    }
                    for k in 0..8 {
                        if (regs.recall_mask & (1u8 << k)) != 0 {
                            allow[StriatumArgSource::Recall(k).index()] = true;
                        }
                    }
                    for k in 0..4 {
                        if (regs.intent_mask & (1u8 << k)) != 0 {
                            allow[StriatumArgSource::Intent(k).index()] = true;
                        }
                    }
                    for (j, &prior_op) in prior_op_indices.iter().enumerate().take(3) {
                        if op_produces_memory_id(prior_op) {
                            allow[StriatumArgSource::StepOut(j as u8).index()] = true;
                        }
                    }
                    // Safe escape hatch -> escalates explicit literal IDs (`<REG:$LITERAL>`) to Broca-32M!
                    allow[StriatumArgSource::NeedsBrocaProse.index()] = true;
                }
                ArgValueKind::EpisodeRef => {
                    if regs.has_active_episode {
                        allow[StriatumArgSource::ActiveEpisode.index()] = true;
                    }
                    for (j, &prior_op) in prior_op_indices.iter().enumerate().take(3) {
                        if op_produces_episode_id(prior_op) {
                            allow[StriatumArgSource::StepOut(j as u8).index()] = true;
                        }
                    }
                    allow[StriatumArgSource::NeedsBrocaProse.index()] = true;
                }
            }

            let mut best_src_idx = None;
            let mut best_src_logit = f32::NEG_INFINITY;
            for (s_idx, &ok) in allow.iter().enumerate() {
                if !ok {
                    continue;
                }
                let l = pos_logits[s_idx];
                let eff = if l.is_finite() { l } else { -1e30 };
                if best_src_idx.is_none() || eff > best_src_logit {
                    best_src_idx = Some(s_idx);
                    best_src_logit = eff;
                }
            }

            let chosen = StriatumArgSource::from_index(
                best_src_idx.unwrap_or(StriatumArgSource::NeedsBrocaProse.index()),
            )
            .unwrap();
            step_bindings.push((slot, chosen));

            match chosen {
                StriatumArgSource::DefaultOmit => {}
                StriatumArgSource::NeedsBrocaProse => {
                    needs_broca_prose = true;
                }
                StriatumArgSource::WernickeSpan(k) => {
                    let txt = spans[k as usize]
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or_else(|| raw_query_fallback.trim());
                    slots[slot as usize] = Some(RawSlotVal::Str(txt.to_string()));
                }
                StriatumArgSource::LastSaved => {
                    slots[slot as usize] = Some(RawSlotVal::Str("$LAST_SAVED".to_string()));
                }
                StriatumArgSource::Recall(k) => {
                    slots[slot as usize] = Some(RawSlotVal::Str(format!("$RECALL_{k}")));
                }
                StriatumArgSource::ActiveEpisode => {
                    slots[slot as usize] = Some(RawSlotVal::Str("$ACTIVE_EPISODE".to_string()));
                }
                StriatumArgSource::Intent(k) => {
                    slots[slot as usize] = Some(RawSlotVal::Str(format!("$INTENT_{k}")));
                }
                StriatumArgSource::MemType(k) => {
                    slots[slot as usize] =
                        Some(RawSlotVal::Str(BROCA_MEM_TYPES[k as usize].to_string()));
                }
                StriatumArgSource::LinkType(k) => {
                    slots[slot as usize] =
                        Some(RawSlotVal::Str(BROCA_LINK_TYPES[k as usize].to_string()));
                }
                StriatumArgSource::Visibility(k) => {
                    slots[slot as usize] =
                        Some(RawSlotVal::Str(BROCA_VISIBILITIES[k as usize].to_string()));
                }
                StriatumArgSource::BoolVal(b) => {
                    slots[slot as usize] = Some(RawSlotVal::Bool(b));
                }
                StriatumArgSource::StepOut(j) => {
                    slots[slot as usize] = Some(RawSlotVal::Str(format!("$STEP_OUT_{j}")));
                }
            }
        }

        skeleton_steps.push(StriatumSkeletonStep {
            op_idx: best_op,
            tool: BROCA_TOOL_NAMES[best_op],
            bindings: step_bindings,
        });

        if !needs_broca_prose {
            let args = assemble_op_json(best_op, &slots);
            parsed_ops.push(ParsedBrocaOp {
                op_idx: best_op,
                tool: BROCA_TOOL_NAMES[best_op],
                args,
            });
        }

        prior_op_indices.push(best_op);
        advance_register_mask_for_op(&mut regs, best_op);
    }

    if needs_broca_prose {
        StriatumPlanOutcome::PartialSkeleton {
            steps: skeleton_steps,
            trace,
        }
    } else if parsed_ops.is_empty() {
        StriatumPlanOutcome::EscalateFullBroca { trace }
    } else {
        StriatumPlanOutcome::DirectPlan {
            ops: parsed_ops,
            trace,
        }
    }
}

fn build_deterministic_striatum_q8_bytes(seed: u64) -> Result<Vec<u8>> {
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
    let rand_mat = |rng: &mut Lcg, rows: usize, cols: usize, scale: f32| -> Vec<f32> {
        (0..rows * cols).map(|_| rng.next_f32() * scale).collect()
    };

    let sd = 1.0 / (STRIATUM_DIM as f32).sqrt();
    let syz = 1.0 / (STRIATUM_YZ_DIM as f32).sqrt();
    let sff = 1.0 / (STRIATUM_FF_DIM as f32).sqrt();
    let sslot = 1.0 / (STRIATUM_SLOTS as f32).sqrt();

    let mut q_halt = vec![0.0f32; STRIATUM_DIM + 1];
    q_halt[STRIATUM_DIM] = 2.5; // positive halting bias on nominal settled test states

    let raw_vecs: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        (
            "w_in_lift".into(),
            vec![STRIATUM_DIM, STRIATUM_DIM],
            to_bytes(&rand_mat(&mut rng, STRIATUM_DIM, STRIATUM_DIM, sd)),
        ),
        (
            "w_x".into(),
            vec![STRIATUM_DIM, STRIATUM_DIM],
            to_bytes(&rand_mat(&mut rng, STRIATUM_DIM, STRIATUM_DIM, sd)),
        ),
        (
            "w_yz_think".into(),
            vec![STRIATUM_DIM, STRIATUM_YZ_DIM],
            to_bytes(&rand_mat(&mut rng, STRIATUM_DIM, STRIATUM_YZ_DIM, syz)),
        ),
        (
            "b_think".into(),
            vec![STRIATUM_DIM],
            to_bytes(&vec![0.0; STRIATUM_DIM]),
        ),
        (
            "w_yz_commit".into(),
            vec![STRIATUM_DIM, STRIATUM_YZ_DIM],
            to_bytes(&rand_mat(&mut rng, STRIATUM_DIM, STRIATUM_YZ_DIM, syz)),
        ),
        (
            "b_commit".into(),
            vec![STRIATUM_DIM],
            to_bytes(&vec![0.0; STRIATUM_DIM]),
        ),
        (
            "layers.0.slot_gate".into(),
            vec![STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS],
            to_bytes(&rand_mat(
                &mut rng,
                STRIATUM_SLOT_MIX_DIM,
                STRIATUM_SLOTS,
                sslot * 0.3,
            )),
        ),
        (
            "layers.0.slot_up".into(),
            vec![STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS],
            to_bytes(&rand_mat(
                &mut rng,
                STRIATUM_SLOT_MIX_DIM,
                STRIATUM_SLOTS,
                sslot * 0.3,
            )),
        ),
        (
            "layers.0.slot_down".into(),
            vec![STRIATUM_SLOTS, STRIATUM_SLOT_MIX_DIM],
            to_bytes(&rand_mat(
                &mut rng,
                STRIATUM_SLOTS,
                STRIATUM_SLOT_MIX_DIM,
                sslot * 0.2,
            )),
        ),
        (
            "layers.0.w_gate_up".into(),
            vec![STRIATUM_GATE_UP_DIM, STRIATUM_DIM],
            to_bytes(&rand_mat(
                &mut rng,
                STRIATUM_GATE_UP_DIM,
                STRIATUM_DIM,
                sd * 0.5,
            )),
        ),
        (
            "layers.0.w_down".into(),
            vec![STRIATUM_DIM, STRIATUM_FF_DIM],
            to_bytes(&rand_mat(
                &mut rng,
                STRIATUM_DIM,
                STRIATUM_FF_DIM,
                sff * 0.3,
            )),
        ),
        (
            "layers.1.slot_gate".into(),
            vec![STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS],
            to_bytes(&rand_mat(
                &mut rng,
                STRIATUM_SLOT_MIX_DIM,
                STRIATUM_SLOTS,
                sslot * 0.3,
            )),
        ),
        (
            "layers.1.slot_up".into(),
            vec![STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS],
            to_bytes(&rand_mat(
                &mut rng,
                STRIATUM_SLOT_MIX_DIM,
                STRIATUM_SLOTS,
                sslot * 0.3,
            )),
        ),
        (
            "layers.1.slot_down".into(),
            vec![STRIATUM_SLOTS, STRIATUM_SLOT_MIX_DIM],
            to_bytes(&rand_mat(
                &mut rng,
                STRIATUM_SLOTS,
                STRIATUM_SLOT_MIX_DIM,
                sslot * 0.2,
            )),
        ),
        (
            "layers.1.w_gate_up".into(),
            vec![STRIATUM_GATE_UP_DIM, STRIATUM_DIM],
            to_bytes(&rand_mat(
                &mut rng,
                STRIATUM_GATE_UP_DIM,
                STRIATUM_DIM,
                sd * 0.5,
            )),
        ),
        (
            "layers.1.w_down".into(),
            vec![STRIATUM_DIM, STRIATUM_FF_DIM],
            to_bytes(&rand_mat(
                &mut rng,
                STRIATUM_DIM,
                STRIATUM_FF_DIM,
                sff * 0.3,
            )),
        ),
        ("alpha_carry".into(), vec![2], to_bytes(&[0.55f32, 0.55f32])),
        (
            "slot_role_emb".into(),
            vec![2, STRIATUM_SLOTS, STRIATUM_DIM],
            to_bytes(&rand_mat(&mut rng, 2 * STRIATUM_SLOTS, STRIATUM_DIM, 0.08)),
        ),
        (
            "y_init".into(),
            vec![2, STRIATUM_SLOTS, STRIATUM_DIM],
            to_bytes(&rand_mat(&mut rng, 2 * STRIATUM_SLOTS, STRIATUM_DIM, 0.5)),
        ),
        (
            "z_init".into(),
            vec![2, STRIATUM_SLOTS, STRIATUM_DIM],
            to_bytes(&rand_mat(&mut rng, 2 * STRIATUM_SLOTS, STRIATUM_DIM, 0.5)),
        ),
        (
            "null_span".into(),
            vec![STRIATUM_DIM],
            to_bytes(&rand_mat(&mut rng, 1, STRIATUM_DIM, 0.2)),
        ),
        (
            "head_opcode".into(),
            vec![STRIATUM_OPCODE_HEAD_ROWS, STRIATUM_DIM],
            to_bytes(&rand_mat(
                &mut rng,
                STRIATUM_OPCODE_HEAD_ROWS,
                STRIATUM_DIM,
                sd,
            )),
        ),
        (
            "head_arg_src".into(),
            vec![STRIATUM_ARG_HEAD_ROWS, STRIATUM_DIM],
            to_bytes(&rand_mat(
                &mut rng,
                STRIATUM_ARG_HEAD_ROWS,
                STRIATUM_DIM,
                sd,
            )),
        ),
        (
            "head_fid".into(),
            vec![4, STRIATUM_DIM],
            to_bytes(&rand_mat(&mut rng, 4, STRIATUM_DIM, sd)),
        ),
        (
            "head_q_halt".into(),
            vec![STRIATUM_DIM + 1],
            to_bytes(&q_halt),
        ),
        ("glial_calib".into(), vec![2], to_bytes(&[0.75f32, 0.35f32])),
    ];

    let mut views = HashMap::with_capacity(raw_vecs.len());
    for (name, shape, bytes) in &raw_vecs {
        views.insert(
            name.clone(),
            TensorView::new(Dtype::F32, shape.clone(), bytes)?,
        );
    }
    let mut meta = HashMap::new();
    meta.insert("cerebro_arch".into(), "striatum_trm_v1".into());
    meta.insert("n_latent_ticks".into(), "4".into());
    meta.insert("max_sup_segments".into(), "3".into());
    let raw_st = serialize(views, Some(meta))?;
    pack_safetensors_bytes_to_q8(&raw_st)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            self.0
        }
        fn next_f32(&mut self) -> f32 {
            (((self.next_u64() >> 32) as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
        }
        fn s2_canvas(&mut self) -> Vec<f32> {
            let mut v: Vec<f32> = (0..STRIATUM_SLOTS * STRIATUM_DIM)
                .map(|_| self.next_f32())
                .collect();
            normalize_s2_flat_in_place(&mut v, 1e-8);
            v
        }
    }

    #[test]
    fn trm_omits_x_on_commit() {
        let trm = StriatumTrm::deterministic_default(StriatumConfig::default()).unwrap();
        let mut rng = Lcg(0x7472_6D01);
        let x_proj_a: Vec<f32> = (0..STRIATUM_SLOTS * STRIATUM_DIM)
            .map(|_| rng.next_f32())
            .collect();
        let x_proj_b: Vec<f32> = (0..STRIATUM_SLOTS * STRIATUM_DIM)
            .map(|_| rng.next_f32() * 50.0 + 17.0)
            .collect();
        let y = rng.s2_canvas();
        let z = rng.s2_canvas();

        // Think step DOES depend on `x_proj`:
        let mut z_a = vec![0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
        let mut z_b = vec![0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
        trm.trm_net_think(&x_proj_a, &y, &z, &mut z_a);
        trm.trm_net_think(&x_proj_b, &y, &z, &mut z_b);
        assert_ne!(z_a, z_b, "think step must read x_proj");

        // Commit step strictly OMITS `x_proj` (`0.0` diff regardless of prior think x_proj):
        let mut y_out1 = vec![0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
        let mut y_out2 = vec![0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
        let g1 = trm.trm_net_commit(&y, &z, &mut y_out1);
        // Run a think call with wildly mutated `x_proj_b` to pollute internal scratch buffers first!
        let mut z_throwaway = vec![0.0f32; STRIATUM_SLOTS * STRIATUM_DIM];
        trm.trm_net_think(&x_proj_b, &y, &z, &mut z_throwaway);
        let g2 = trm.trm_net_commit(&y, &z, &mut y_out2);

        assert_eq!(
            y_out1, y_out2,
            "commit step must be 100% invariant to x_proj"
        );
        assert_eq!(g1, g2);
    }

    #[test]
    fn trm_planfsm_zero_malformed() {
        let mut rng = Lcg(0x7472_6D02);
        let verbs = [
            BrocaVerbProfile::AskReadOnly,
            BrocaVerbProfile::SaveReadWrite,
            BrocaVerbProfile::ActAll,
        ];

        for trial in 0..1_000 {
            let verb = verbs[trial % verbs.len()];
            let regs = ActiveRegisterMask {
                has_last_saved: (rng.next_u64() & 1) != 0,
                recall_mask: (rng.next_u64() & 0xFF) as u8,
                has_active_episode: (rng.next_u64() & 2) != 0,
                intent_mask: (rng.next_u64() & 0x0F) as u8,
            };
            let op_logits: Vec<f32> = (0..4 * STRIATUM_OPCODE_HEAD_ROWS)
                .map(|_| rng.next_f32() * 6.0)
                .collect();
            let arg_logits: Vec<f32> = (0..4 * STRIATUM_ARG_HEAD_ROWS)
                .map(|_| rng.next_f32() * 6.0)
                .collect();

            let span0 = (trial % 3 != 0).then_some("spinor trm architecture");
            let span1 = (trial % 5 == 0).then_some("docs/CHARTER.md");
            let spans = [span0, span1, Some("cerebro,rust"), Some("0.85")];

            let trace = StriatumTrace {
                segments_used: 1,
                termination: StriatumTerminationReason::ConvergedSeg0,
                q_halt_prob: 0.96,
                glial_tension: 0.72,
                glial_zscore: 0.4,
                fp_delta: 1e-4,
                readout_max_fp_delta: 1e-3,
                min_logit_margin: 4.0,
                selective_confidence: 0.90,
            };
            let out = decode_planfsm_mode_a(
                &op_logits,
                &arg_logits,
                verb,
                regs,
                &spans,
                "fallback query text",
                trace,
            );

            match out {
                StriatumPlanOutcome::DirectPlan { ops, .. } => {
                    assert!(
                        !ops.is_empty() && ops.len() <= 4,
                        "trial {trial}: invalid op count {}",
                        ops.len()
                    );
                    let mut sim_regs = regs;
                    let mut step_kinds = Vec::with_capacity(ops.len());

                    for (s_idx, op) in ops.iter().enumerate() {
                        assert!(op.op_idx < BROCA_NUM_TOOLS);
                        assert!(
                            op_allowed_for_verb(verb, op.op_idx),
                            "trial {trial}: verb {verb:?} violated by {}",
                            op.tool
                        );
                        assert!(
                            op.args.is_object(),
                            "trial {trial}: args must be JSON object"
                        );

                        // Verify zero dangling coreference registers or out-of-order `$STEP_OUT_j`!
                        let serialized = op.args.to_string();
                        if serialized.contains("\"$LAST_SAVED\"") {
                            assert!(
                                sim_regs.has_last_saved,
                                "trial {trial}: dangling $LAST_SAVED"
                            );
                        }
                        if serialized.contains("\"$ACTIVE_EPISODE\"") {
                            assert!(
                                sim_regs.has_active_episode,
                                "trial {trial}: dangling $ACTIVE_EPISODE"
                            );
                        }
                        for k in 0..8 {
                            if serialized.contains(&format!("\"$RECALL_{k}\"")) {
                                assert!(
                                    (sim_regs.recall_mask & (1u8 << k)) != 0,
                                    "trial {trial}: dangling $RECALL_{k}"
                                );
                            }
                        }
                        for k in 0..4 {
                            if serialized.contains(&format!("\"$INTENT_{k}\"")) {
                                assert!(
                                    (sim_regs.intent_mask & (1u8 << k)) != 0,
                                    "trial {trial}: dangling $INTENT_{k}"
                                );
                            }
                        }
                        for j in 0..4 {
                            if serialized.contains(&format!("\"$STEP_OUT_{j}\"")) {
                                assert!(
                                    j < s_idx && step_kinds.get(j).copied().unwrap_or(false),
                                    "trial {trial}: invalid DAG wire $STEP_OUT_{j} at step {s_idx}"
                                );
                            }
                        }

                        step_kinds.push(
                            op_produces_memory_id(op.op_idx) || op_produces_episode_id(op.op_idx),
                        );
                        advance_register_mask_for_op(&mut sim_regs, op.op_idx);
                    }
                }
                StriatumPlanOutcome::PartialSkeleton { steps, .. } => {
                    assert!(!steps.is_empty());
                    assert!(
                        steps
                            .iter()
                            .flat_map(|s| s.bindings.iter())
                            .any(|(_, src)| *src == StriatumArgSource::NeedsBrocaProse),
                        "trial {trial}: PartialSkeleton must contain NeedsBrocaProse"
                    );
                }
                StriatumPlanOutcome::EscalateFullBroca { .. } => {}
            }
        }
    }

    #[test]
    fn trm_boundary_reinforced_span_pooling_and_end_to_end_modes() {
        // 1-token span equals normalized token vector
        let tok_states: Vec<f32> = (0..4 * STRIATUM_DIM)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();
        let mut single = vec![0.0f32; STRIATUM_DIM];
        pool_span_boundary_reinforced(&tok_states, STRIATUM_DIM, 2, 2, &mut single);
        let mut expected = tok_states[2 * STRIATUM_DIM..3 * STRIATUM_DIM].to_vec();
        l2_normalize_inplace(&mut expected);
        let diff = single
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-6);

        // End-to-end Mode A & Mode B execution over a `[16, 384]` canvas:
        // Random untrained `deterministic_default` weights have low logit margins (`C_0.25 < 0.82`),
        // so the selective `>= 97%` cascade precision gate safely escalates untrained `DirectPlan`
        // drafts to `EscalateFullBroca`, while setting `direct_plan_min_confidence = 0.0` exposes
        // the underlying `DirectPlan | PartialSkeleton` decode!
        let trm_gated = StriatumTrm::deterministic_default(StriatumConfig::default()).unwrap();
        let trm_ungated = StriatumTrm::deterministic_default(StriatumConfig {
            direct_plan_min_confidence: 0.0,
            ..StriatumConfig::default()
        })
        .unwrap();
        let mut rng = Lcg(0x7472_6D03);
        let canvas: Vec<f32> = (0..STRIATUM_SLOTS * STRIATUM_DIM)
            .map(|_| rng.next_f32() * 0.05)
            .collect();

        let regs = ActiveRegisterMask {
            has_last_saved: true,
            recall_mask: 0b0011,
            has_active_episode: true,
            intent_mask: 0b0001,
        };
        let spans = [
            Some("Shipped SP5 striatum-trm-v1"),
            Some("project:cerebro"),
            None,
            None,
        ];

        let gated_out = trm_gated.plan_mode_a(
            &canvas,
            BrocaVerbProfile::SaveReadWrite,
            regs,
            &spans,
            "Remember shipped SP5 striatum-trm-v1",
        );
        assert!(
            matches!(
                gated_out,
                StriatumPlanOutcome::EscalateFullBroca { .. }
                    | StriatumPlanOutcome::PartialSkeleton { .. }
            ),
            "untrained random logits must not pass 0.82 selective DirectPlan gate: {gated_out:?}"
        );

        let t0 = std::time::Instant::now();
        let plan_out = trm_ungated.plan_mode_a(
            &canvas,
            BrocaVerbProfile::SaveReadWrite,
            regs,
            &spans,
            "Remember shipped SP5 striatum-trm-v1",
        );
        let elapsed_us = t0.elapsed().as_micros();
        assert!(
            matches!(
                plan_out,
                StriatumPlanOutcome::DirectPlan { .. }
                    | StriatumPlanOutcome::PartialSkeleton { .. }
            ),
            "unexpected escalation on ungated fixture ({elapsed_us} us): {plan_out:?}"
        );

        let fid_out = trm_gated.fid_gate_mode_b(&canvas, 4);
        match fid_out {
            StriatumFidOutcome::SupportFilter { support_mask, .. } => {
                assert_eq!(
                    &support_mask[..4],
                    &[true, true, true, true],
                    "low-confidence untrained Mode-B must preserve 100% citation recall"
                );
            }
            other => {
                panic!("expected recall-safe SupportFilter on untrained fixture, got {other:?}")
            }
        }
    }

    #[test]
    fn trm_seg0_needs_broca_prose_fast_bailout_guard() {
        let remember_idx = BROCA_TOOL_NAMES
            .iter()
            .position(|&n| n == "remember")
            .expect("remember opcode exists");
        let recall_idx = BROCA_TOOL_NAMES
            .iter()
            .position(|&n| n == "recall")
            .expect("recall opcode exists");

        let mut op_logits = vec![0.0f32; 4 * STRIATUM_OPCODE_HEAD_ROWS];
        let mut arg_logits = vec![0.0f32; 4 * STRIATUM_ARG_HEAD_ROWS];
        // Step 0 decisively selects `remember` (`m_op = 8.0`), steps 1..3 select `NOP`
        op_logits[remember_idx] = 8.0;
        for step in 1..4 {
            op_logits[step * STRIATUM_OPCODE_HEAD_ROWS + STRIATUM_OPCODE_NOP] = 8.0;
        }
        // Step 0 position 0 (`content`, required) selects `NeedsBrocaProse (42)` with margin `5.2 >= 4.4`
        arg_logits[StriatumArgSource::WernickeSpan(0).index()] = 1.0;
        arg_logits[StriatumArgSource::NeedsBrocaProse.index()] = 6.2;

        let spans = [Some("short span"), None, None, None];
        let (_, _, bail_hi) = measure_mode_a_margin_and_hash(
            &op_logits,
            &arg_logits,
            BrocaVerbProfile::SaveReadWrite,
            ActiveRegisterMask::default(),
            &spans,
            "remember a detailed architectural synthesis",
            4.4,
        );
        assert!(
            bail_hi,
            "decisive step-0 NeedsBrocaProse margin >= 4.4 must trigger seg0 prose fast-bailout"
        );

        // Margin below 4.4 (`3.0 < 4.4`) does not fast-bail on seg 0
        arg_logits[StriatumArgSource::NeedsBrocaProse.index()] = 4.0;
        let (_, _, bail_lo) = measure_mode_a_margin_and_hash(
            &op_logits,
            &arg_logits,
            BrocaVerbProfile::SaveReadWrite,
            ActiveRegisterMask::default(),
            &spans,
            "remember a detailed architectural synthesis",
            4.4,
        );
        assert!(
            !bail_lo,
            "sub-threshold NeedsBrocaProse margin must keep refining"
        );

        // Ghost step-1 guard: step 0 is `recall(Span0)` (`DirectPlan`), while step 1 barely beats `NOP` (`m_op = 0.2 < 2.5`)
        op_logits.fill(0.0);
        arg_logits.fill(0.0);
        op_logits[recall_idx] = 8.0;
        arg_logits[StriatumArgSource::WernickeSpan(0).index()] = 7.5;
        op_logits[STRIATUM_OPCODE_HEAD_ROWS + remember_idx] = 0.2;
        op_logits[STRIATUM_OPCODE_HEAD_ROWS + STRIATUM_OPCODE_NOP] = 0.0;
        arg_logits[STRIATUM_ARG_HEAD_ROWS + StriatumArgSource::NeedsBrocaProse.index()] = 7.0;
        for step in 2..4 {
            op_logits[step * STRIATUM_OPCODE_HEAD_ROWS + STRIATUM_OPCODE_NOP] = 8.0;
        }
        let (_, _, bail_ghost) = measure_mode_a_margin_and_hash(
            &op_logits,
            &arg_logits,
            BrocaVerbProfile::SaveReadWrite,
            ActiveRegisterMask::default(),
            &spans,
            "recall spinor notes",
            4.4,
        );
        assert!(
            !bail_ghost,
            "indecisive step-1 ghost opcode must not trigger premature prose bailout on DirectPlan"
        );
    }

    #[test]
    fn trm_issue_86_strict_vs_best_effort_terminal_policy_matrix() {
        let recall_idx = BROCA_TOOL_NAMES
            .iter()
            .position(|&n| n == "recall")
            .expect("recall opcode exists");
        let sample_direct_op = ParsedBrocaOp {
            op_idx: recall_idx,
            tool: "recall",
            args: serde_json::json!({ "query": "spinor trm halt contract" }),
        };

        // Match `@jschmied`'s `bf4eec8` terminal matrix thresholds (`halt_prob = 0.85`,
        // `fp_delta_threshold = 0.01`, `max_glial_zscore = 3.5`) alongside selective confidence.
        let strict_cfg = StriatumConfig {
            halt_prob_threshold: 0.85,
            fp_delta_threshold: 0.01,
            max_glial_zscore: 3.5,
            min_commit_prob: 0.55,
            direct_plan_min_confidence: 0.65,
            abstain_min_confidence: 0.65,
            support_filter_min_confidence: 0.65,
            commit_policy: StriatumCommitPolicy::StrictConverged,
            ..StriatumConfig::default()
        };
        let best_effort_cfg = StriatumConfig {
            commit_policy: StriatumCommitPolicy::SelectiveBestEffort,
            ..strict_cfg.clone()
        };

        let mk_trace =
            |q: f32, fp: f32, z: f32, margin: f32, term: StriatumTerminationReason| StriatumTrace {
                segments_used: 3,
                termination: term,
                q_halt_prob: q,
                glial_tension: 1.0,
                glial_zscore: z,
                fp_delta: fp,
                readout_max_fp_delta: fp * 2.0,
                min_logit_margin: margin,
                selective_confidence: q * sigmoid_f32(0.25 * margin),
            };

        // 1. `(0.90, 0.001, 1.0)` with gate fired on final segment (`segments_used == 3`, `ConvergedFixedPoint`):
        //    accepted under BOTH `StrictConverged` and `SelectiveBestEffort`.
        let tr_converged_final = mk_trace(
            0.90,
            0.001,
            1.0,
            16.0,
            StriatumTerminationReason::ConvergedFixedPoint,
        );
        assert!(matches!(
            evaluate_terminal_mode_a_gate(
                &strict_cfg,
                StriatumPlanOutcome::DirectPlan {
                    ops: vec![sample_direct_op.clone()],
                    trace: tr_converged_final.clone(),
                },
            ),
            StriatumPlanOutcome::DirectPlan { .. }
        ));
        assert!(matches!(
            evaluate_terminal_mode_b_gate(
                &strict_cfg,
                tr_converged_final.clone(),
                -4.0,
                [true, false, true, false, false, false, false, false],
                4,
            ),
            StriatumFidOutcome::SupportFilter {
                support_mask: [true, false, true, false, false, false, false, false],
                ..
            }
        ));
        assert!(matches!(
            evaluate_terminal_mode_b_gate(&strict_cfg, tr_converged_final, 4.0, [false; 8], 4,),
            StriatumFidOutcome::Abstain { .. }
        ));

        // 2. `(0.90, 0.02, 1.0)` cap exhausted (`fp_delta = 0.02 >= 0.01`, unsettled):
        //    `StrictConverged` escalates (even if `termination` were forged to `ConvergedFixedPoint`!),
        //    whereas `SelectiveBestEffort` commits explicitly as budget-limited best effort.
        for term in [
            StriatumTerminationReason::BudgetExhausted,
            StriatumTerminationReason::DiscreteVerdictStable,
            StriatumTerminationReason::ConvergedFixedPoint,
        ] {
            let tr_unsettled = mk_trace(0.90, 0.02, 1.0, 16.0, term);
            assert!(
                matches!(
                    evaluate_terminal_mode_a_gate(
                        &strict_cfg,
                        StriatumPlanOutcome::DirectPlan {
                            ops: vec![sample_direct_op.clone()],
                            trace: tr_unsettled.clone(),
                        },
                    ),
                    StriatumPlanOutcome::EscalateFullBroca { .. }
                ),
                "StrictConverged must escalate unsettled fp_delta=0.02 ({term:?})"
            );
            assert!(
                matches!(
                    evaluate_terminal_mode_b_gate(
                        &strict_cfg,
                        tr_unsettled.clone(),
                        -4.0,
                        [true, false, false, false, false, false, false, false],
                        4,
                    ),
                    StriatumFidOutcome::EscalateFullBroca { .. }
                ),
                "StrictConverged Mode B must escalate unsettled fp_delta=0.02 ({term:?})"
            );
            assert!(matches!(
                evaluate_terminal_mode_a_gate(
                    &best_effort_cfg,
                    StriatumPlanOutcome::DirectPlan {
                        ops: vec![sample_direct_op.clone()],
                        trace: tr_unsettled,
                    },
                ),
                StriatumPlanOutcome::DirectPlan { .. }
            ));
        }

        // 3. `(0.70, 0.001, 1.0)` cap exhausted (`min_commit_prob <= 0.70 < halt_prob_threshold`):
        //    `StrictConverged` escalates (completion uncertain); `SelectiveBestEffort` commits only when
        //    `selective_confidence >= direct_plan_min_confidence` (`0.688 >= 0.65`, escalated at prod `0.86`).
        let tr_uncertain = mk_trace(
            0.70,
            0.001,
            1.0,
            16.0,
            StriatumTerminationReason::BudgetExhausted,
        );
        assert!(matches!(
            evaluate_terminal_mode_a_gate(
                &strict_cfg,
                StriatumPlanOutcome::DirectPlan {
                    ops: vec![sample_direct_op.clone()],
                    trace: tr_uncertain.clone(),
                },
            ),
            StriatumPlanOutcome::EscalateFullBroca { .. }
        ));
        assert!(matches!(
            evaluate_terminal_mode_b_gate(&strict_cfg, tr_uncertain.clone(), -4.0, [true; 8], 4),
            StriatumFidOutcome::EscalateFullBroca { .. }
        ));
        assert!(matches!(
            evaluate_terminal_mode_a_gate(
                &best_effort_cfg,
                StriatumPlanOutcome::DirectPlan {
                    ops: vec![sample_direct_op.clone()],
                    trace: tr_uncertain.clone(),
                },
            ),
            StriatumPlanOutcome::DirectPlan { .. }
        ));
        assert!(matches!(
            evaluate_terminal_mode_a_gate(
                &StriatumConfig::default(),
                StriatumPlanOutcome::DirectPlan {
                    ops: vec![sample_direct_op.clone()],
                    trace: tr_uncertain,
                },
            ),
            StriatumPlanOutcome::EscalateFullBroca { .. }
        ));

        // 4. `(0.99, 0.001, 4.0)` Glial OOD (`z = 4.0 > 3.5`): escalates under BOTH policies & modes.
        let tr_ood = mk_trace(
            0.99,
            0.001,
            4.0,
            16.0,
            StriatumTerminationReason::ConvergedFixedPoint,
        );
        for cfg in [&strict_cfg, &best_effort_cfg] {
            assert!(matches!(
                evaluate_terminal_mode_a_gate(
                    cfg,
                    StriatumPlanOutcome::DirectPlan {
                        ops: vec![sample_direct_op.clone()],
                        trace: tr_ood.clone(),
                    },
                ),
                StriatumPlanOutcome::EscalateFullBroca { .. }
            ));
            assert!(matches!(
                evaluate_terminal_mode_b_gate(cfg, tr_ood.clone(), 4.0, [true; 8], 4),
                StriatumFidOutcome::EscalateFullBroca { .. }
            ));
        }

        // 5. Non-finite (`NaN`, `+Inf`, `-Inf`) across EVERY trace scalar & Mode-B `abstain_logit`:
        //    must NEVER fall through IEEE-754 `<` / `>` comparisons under either policy!
        let base_valid = mk_trace(
            0.95,
            0.001,
            0.8,
            16.0,
            StriatumTerminationReason::ConvergedFixedPoint,
        );
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut corrupted = [
                base_valid.clone(),
                base_valid.clone(),
                base_valid.clone(),
                base_valid.clone(),
                base_valid.clone(),
                base_valid.clone(),
                base_valid.clone(),
            ];
            corrupted[0].q_halt_prob = bad;
            corrupted[1].glial_tension = bad;
            corrupted[2].glial_zscore = bad;
            corrupted[3].fp_delta = bad;
            corrupted[4].readout_max_fp_delta = bad;
            corrupted[5].min_logit_margin = bad;
            corrupted[6].selective_confidence = bad;

            for (field_idx, tr_bad) in corrupted.into_iter().enumerate() {
                assert!(!trace_metrics_are_finite(&tr_bad));
                for cfg in [&strict_cfg, &best_effort_cfg] {
                    assert!(
                        matches!(
                            evaluate_terminal_mode_a_gate(
                                cfg,
                                StriatumPlanOutcome::DirectPlan {
                                    ops: vec![sample_direct_op.clone()],
                                    trace: tr_bad.clone(),
                                },
                            ),
                            StriatumPlanOutcome::EscalateFullBroca { .. }
                        ),
                        "Mode A failed to escalate non-finite {bad} on field {field_idx}"
                    );
                    assert!(
                        matches!(
                            evaluate_terminal_mode_b_gate(cfg, tr_bad.clone(), 4.0, [true; 8], 4,),
                            StriatumFidOutcome::EscalateFullBroca { .. }
                        ),
                        "Mode B failed to escalate non-finite {bad} on field {field_idx}"
                    );
                }
            }
            for cfg in [&strict_cfg, &best_effort_cfg] {
                assert!(matches!(
                    evaluate_terminal_mode_b_gate(cfg, base_valid.clone(), bad, [true; 8], 4,),
                    StriatumFidOutcome::EscalateFullBroca { .. }
                ));
            }
        }
    }

    #[test]
    fn trm_issue_86_final_segment_convergence_vs_budget_exhaustion_not_inferred_from_count() {
        let mut rng = Lcg(0x7472_6D86);
        let canvas: Vec<f32> = (0..STRIATUM_SLOTS * STRIATUM_DIM)
            .map(|_| rng.next_f32() * 0.05)
            .collect();
        let spans = [
            Some("final segment boundary probe"),
            Some("project:cerebro"),
            None,
            None,
        ];

        // Probe the natural 3-segment trajectory so we know exact `seg=1` and `seg=2` `fp_delta` & `q_halt_prob`.
        let probe_trm = StriatumTrm::deterministic_default(StriatumConfig {
            max_sup_segments: 2,
            seg0_halt_prob_threshold: 1.1,
            halt_prob_threshold: 1.1,
            seg0_prose_bailout_margin_threshold: 1e9,
            direct_plan_min_confidence: 0.0,
            ..StriatumConfig::default()
        })
        .unwrap();
        let seg2_probe = probe_trm.plan_mode_a(
            &canvas,
            BrocaVerbProfile::SaveReadWrite,
            ActiveRegisterMask::default(),
            &spans,
            "remember final segment boundary probe",
        );
        let d_seg1 = seg2_probe.trace().fp_delta;

        let probe_trm3 = StriatumTrm::deterministic_default(StriatumConfig {
            max_sup_segments: 3,
            seg0_halt_prob_threshold: 1.1,
            halt_prob_threshold: 1.1,
            seg0_prose_bailout_margin_threshold: 1e9,
            direct_plan_min_confidence: 0.0,
            ..StriatumConfig::default()
        })
        .unwrap();
        let seg3_probe = probe_trm3.plan_mode_a(
            &canvas,
            BrocaVerbProfile::SaveReadWrite,
            ActiveRegisterMask::default(),
            &spans,
            "remember final segment boundary probe",
        );
        let d_seg2 = seg3_probe.trace().fp_delta;
        let q_seg2 = seg3_probe.trace().q_halt_prob;
        assert!(
            d_seg2 < d_seg1,
            "expected contracting readout delta across segments: seg1={d_seg1} vs seg2={d_seg2}"
        );

        // Set `fp_delta_threshold` strictly between `d_seg2` and `d_seg1` so `seg == 0` and `seg == 1`
        // keep iterating, and `can_exit` fires ONLY on the final segment (`seg == 2`, `segments_used == 3`).
        let mid_fp_thresh = 0.5 * (d_seg1 + d_seg2);
        let trm_final_converged = StriatumTrm::deterministic_default(StriatumConfig {
            max_sup_segments: 3,
            seg0_halt_prob_threshold: 1.1,
            halt_prob_threshold: q_seg2 * 0.95,
            min_commit_prob: q_seg2 * 0.50,
            fp_delta_threshold: mid_fp_thresh,
            seg0_prose_bailout_margin_threshold: 1e9,
            direct_plan_min_confidence: 0.0,
            commit_policy: StriatumCommitPolicy::StrictConverged,
            ..StriatumConfig::default()
        })
        .unwrap();
        let out_conv = trm_final_converged.plan_mode_a(
            &canvas,
            BrocaVerbProfile::SaveReadWrite,
            ActiveRegisterMask::default(),
            &spans,
            "remember final segment boundary probe",
        );
        assert_eq!(out_conv.trace().segments_used, 3);
        assert_eq!(
            out_conv.trace().termination,
            StriatumTerminationReason::ConvergedFixedPoint
        );
        assert!(
            !matches!(out_conv, StriatumPlanOutcome::EscalateFullBroca { .. }),
            "StrictConverged must accept final-segment ConvergedFixedPoint even when segments_used == max_sup_segments"
        );

        // Tightening `fp_delta_threshold` below `d_seg2` causes the exact same `segments_used == 3`
        // trajectory to exhaust its budget (`BudgetExhausted`), escalating under `StrictConverged`
        // while still committing under `SelectiveBestEffort`.
        let tight_fp_thresh = d_seg2 * 0.5;
        let trm_strict_exhausted = StriatumTrm::deterministic_default(StriatumConfig {
            fp_delta_threshold: tight_fp_thresh,
            commit_policy: StriatumCommitPolicy::StrictConverged,
            ..trm_final_converged.config().clone()
        })
        .unwrap();
        let out_exhausted_strict = trm_strict_exhausted.plan_mode_a(
            &canvas,
            BrocaVerbProfile::SaveReadWrite,
            ActiveRegisterMask::default(),
            &spans,
            "remember final segment boundary probe",
        );
        assert_eq!(out_exhausted_strict.trace().segments_used, 3);
        assert_eq!(
            out_exhausted_strict.trace().termination,
            StriatumTerminationReason::BudgetExhausted
        );
        assert!(matches!(
            out_exhausted_strict,
            StriatumPlanOutcome::EscalateFullBroca { .. }
        ));

        let trm_best_effort_exhausted = StriatumTrm::deterministic_default(StriatumConfig {
            commit_policy: StriatumCommitPolicy::SelectiveBestEffort,
            ..trm_strict_exhausted.config().clone()
        })
        .unwrap();
        let out_exhausted_be = trm_best_effort_exhausted.plan_mode_a(
            &canvas,
            BrocaVerbProfile::SaveReadWrite,
            ActiveRegisterMask::default(),
            &spans,
            "remember final segment boundary probe",
        );
        assert_eq!(out_exhausted_be.trace().segments_used, 3);
        assert!(
            matches!(
                out_exhausted_be.trace().termination,
                StriatumTerminationReason::BudgetExhausted
                    | StriatumTerminationReason::DiscreteVerdictStable
            ) && !out_exhausted_be.trace().termination.is_converged()
        );
        assert!(!matches!(
            out_exhausted_be,
            StriatumPlanOutcome::EscalateFullBroca { .. }
        ));
    }

    #[test]
    fn trm_issue_86_novel_dag_compositions_and_stable_wrong_vs_unsettled_correct_candidates() {
        let ep_start_idx = BROCA_TOOL_NAMES
            .iter()
            .position(|&n| n == "episode_start")
            .unwrap();
        let remember_idx = BROCA_TOOL_NAMES
            .iter()
            .position(|&n| n == "remember")
            .unwrap();
        let ep_add_idx = BROCA_TOOL_NAMES
            .iter()
            .position(|&n| n == "episode_add_step")
            .unwrap();
        let assoc_idx = BROCA_TOOL_NAMES
            .iter()
            .position(|&n| n == "associate")
            .unwrap();
        let recall_idx = BROCA_TOOL_NAMES
            .iter()
            .position(|&n| n == "recall")
            .unwrap();
        let mem_search_idx = BROCA_TOOL_NAMES
            .iter()
            .position(|&n| n == "memory_search")
            .unwrap();

        let set_arg = |arg_logits: &mut [f32],
                       step: usize,
                       op_idx: usize,
                       slot: BrocaArgSlot,
                       src: StriatumArgSource,
                       val: f32| {
            let pos = ordered_tool_arg_positions(op_idx)
                .into_iter()
                .position(|a| a.0 == slot)
                .expect("tool exposes target slot");
            arg_logits
                [step * STRIATUM_ARG_HEAD_ROWS + pos * STRIATUM_ARG_SRC_STRIDE + src.index()] = val;
        };

        // 1. Novel 4-step causal DAG composing `$STEP_OUT_0` (episode_id), `$STEP_OUT_1` (memory_id),
        //    typed enums (`semantic`, `supports`), and pre-existing session register `$RECALL_2`:
        let mut op_logits = vec![-10.0f32; 4 * STRIATUM_OPCODE_HEAD_ROWS];
        let mut arg_logits = vec![-10.0f32; 4 * STRIATUM_ARG_HEAD_ROWS];
        for step in 0..4 {
            for pos in 0..STRIATUM_ARG_POSITIONS {
                arg_logits[step * STRIATUM_ARG_HEAD_ROWS
                    + pos * STRIATUM_ARG_SRC_STRIDE
                    + StriatumArgSource::DefaultOmit.index()] = 4.0;
            }
        }

        // Step 0: `episode_start(title = Span0)` -> `$STEP_OUT_0`
        op_logits[ep_start_idx] = 12.0;
        set_arg(
            &mut arg_logits,
            0,
            ep_start_idx,
            BrocaArgSlot::Title,
            StriatumArgSource::WernickeSpan(0),
            14.0,
        );
        // Step 1: `remember(content = Span1, memory_type = Semantic(1), tags = Span2)` -> `$STEP_OUT_1`
        op_logits[STRIATUM_OPCODE_HEAD_ROWS + remember_idx] = 12.0;
        set_arg(
            &mut arg_logits,
            1,
            remember_idx,
            BrocaArgSlot::Content,
            StriatumArgSource::WernickeSpan(1),
            14.0,
        );
        let semantic_idx = BROCA_MEM_TYPES
            .iter()
            .position(|&m| m == "semantic")
            .unwrap() as u8;
        set_arg(
            &mut arg_logits,
            1,
            remember_idx,
            BrocaArgSlot::MemoryType,
            StriatumArgSource::MemType(semantic_idx),
            14.0,
        );
        set_arg(
            &mut arg_logits,
            1,
            remember_idx,
            BrocaArgSlot::Tag,
            StriatumArgSource::WernickeSpan(2),
            14.0,
        );
        // Step 2: `episode_add_step(episode_id = $STEP_OUT_0, memory_id = $STEP_OUT_1)`
        op_logits[2 * STRIATUM_OPCODE_HEAD_ROWS + ep_add_idx] = 12.0;
        set_arg(
            &mut arg_logits,
            2,
            ep_add_idx,
            BrocaArgSlot::EpisodeId,
            StriatumArgSource::StepOut(0),
            14.0,
        );
        set_arg(
            &mut arg_logits,
            2,
            ep_add_idx,
            BrocaArgSlot::MemoryId,
            StriatumArgSource::StepOut(1),
            14.0,
        );
        // Step 3: `associate(source_id = $STEP_OUT_1, target_id = $RECALL_2, link_type = supports)`
        op_logits[3 * STRIATUM_OPCODE_HEAD_ROWS + assoc_idx] = 12.0;
        let supports_idx = BROCA_LINK_TYPES
            .iter()
            .position(|&l| l == "supports")
            .unwrap() as u8;
        set_arg(
            &mut arg_logits,
            3,
            assoc_idx,
            BrocaArgSlot::Src,
            StriatumArgSource::StepOut(1),
            14.0,
        );
        set_arg(
            &mut arg_logits,
            3,
            assoc_idx,
            BrocaArgSlot::Dst,
            StriatumArgSource::Recall(2),
            14.0,
        );
        set_arg(
            &mut arg_logits,
            3,
            assoc_idx,
            BrocaArgSlot::LinkType,
            StriatumArgSource::LinkType(supports_idx),
            14.0,
        );

        let initial_regs = ActiveRegisterMask {
            has_last_saved: false,
            recall_mask: 1u8 << 2,
            has_active_episode: false,
            intent_mask: 0,
        };
        let spans = [
            Some("SLRN HALT verification"),
            Some("Explicit termination provenance separates convergence from cap exhaustion"),
            Some("trm,halt,slrn"),
            None,
        ];
        let settled_trace = StriatumTrace {
            segments_used: 2,
            termination: StriatumTerminationReason::ConvergedFixedPoint,
            q_halt_prob: 0.94,
            glial_tension: 1.0,
            glial_zscore: 0.6,
            fp_delta: 0.002,
            readout_max_fp_delta: 0.009,
            min_logit_margin: 10.0,
            selective_confidence: 0.94 * sigmoid_f32(2.5),
        };
        let strict_cfg = StriatumConfig {
            commit_policy: StriatumCommitPolicy::StrictConverged,
            ..StriatumConfig::default()
        };
        let decoded_dag = decode_planfsm_mode_a(
            &op_logits,
            &arg_logits,
            BrocaVerbProfile::ActAll,
            initial_regs,
            &spans,
            "start episode, save note, attach step, and link recall 2",
            settled_trace,
        );
        let accepted_dag = evaluate_terminal_mode_a_gate(&strict_cfg, decoded_dag);
        match accepted_dag {
            StriatumPlanOutcome::DirectPlan { ops, .. } => {
                assert_eq!(ops.len(), 4);
                assert_eq!(ops[0].tool, "episode_start");
                assert_eq!(ops[1].tool, "remember");
                assert_eq!(ops[2].tool, "episode_add_step");
                assert_eq!(ops[2].args["episode_id"], "$STEP_OUT_0");
                assert_eq!(ops[2].args["memory_id"], "$STEP_OUT_1");
                assert_eq!(ops[3].tool, "associate");
                assert_eq!(ops[3].args["source_id"], "$STEP_OUT_1");
                assert_eq!(ops[3].args["target_id"], "$RECALL_2");
                assert_eq!(ops[3].args["link_type"], "supports");
            }
            other => {
                panic!("expected 4-step composed DirectPlan under StrictConverged, got {other:?}")
            }
        }

        // 2. Intentionally stable-but-incorrect candidate (`fp_delta = 1e-5`, `ConvergedFixedPoint`):
        //    (a) Low-margin fixed-point attractor (`recall` = 6.10 vs `memory_search` = 6.00, `margin = 0.10`)
        //        is rejected by selective confidence under BOTH policies despite `q_halt_prob = 0.92`;
        //    (b) Out-of-order `$STEP_OUT_2` wire at Step 0 is masked out by `PlanFsm` typing.
        let mut ambig_ops = vec![-10.0f32; 4 * STRIATUM_OPCODE_HEAD_ROWS];
        ambig_ops[recall_idx] = 6.10;
        ambig_ops[mem_search_idx] = 6.00;
        for step in 1..4 {
            ambig_ops[step * STRIATUM_OPCODE_HEAD_ROWS + STRIATUM_OPCODE_NOP] = 12.0;
        }
        let mut ambig_args = vec![-10.0f32; 4 * STRIATUM_ARG_HEAD_ROWS];
        set_arg(
            &mut ambig_args,
            0,
            recall_idx,
            BrocaArgSlot::Query,
            StriatumArgSource::WernickeSpan(0),
            12.0,
        );
        // Attempt illegal forward DAG wire `$STEP_OUT_2` on Step 0 (`associate` under `ActAll`):
        let mut illegal_wire_ops = vec![-10.0f32; 4 * STRIATUM_OPCODE_HEAD_ROWS];
        illegal_wire_ops[assoc_idx] = 12.0;
        for step in 1..4 {
            illegal_wire_ops[step * STRIATUM_OPCODE_HEAD_ROWS + STRIATUM_OPCODE_NOP] = 12.0;
        }
        let mut illegal_wire_args = vec![-10.0f32; 4 * STRIATUM_ARG_HEAD_ROWS];
        set_arg(
            &mut illegal_wire_args,
            0,
            assoc_idx,
            BrocaArgSlot::Src,
            StriatumArgSource::StepOut(2),
            50.0,
        );
        set_arg(
            &mut illegal_wire_args,
            0,
            assoc_idx,
            BrocaArgSlot::Dst,
            StriatumArgSource::Recall(2),
            12.0,
        );
        let stable_wrong_trace = StriatumTrace {
            segments_used: 3,
            termination: StriatumTerminationReason::ConvergedFixedPoint,
            q_halt_prob: 0.92,
            glial_tension: 1.0,
            glial_zscore: 0.4,
            fp_delta: 1e-5,
            readout_max_fp_delta: 2e-5,
            min_logit_margin: 0.10,
            selective_confidence: 0.92 * sigmoid_f32(0.25 * 0.10),
        };
        let dec_illegal = decode_planfsm_mode_a(
            &illegal_wire_ops,
            &illegal_wire_args,
            BrocaVerbProfile::ActAll,
            initial_regs,
            &spans,
            "illegal forward step out",
            stable_wrong_trace.clone(),
        );
        if let StriatumPlanOutcome::DirectPlan { ref ops, .. } = dec_illegal {
            assert!(
                !ops[0].args.to_string().contains("$STEP_OUT_2"),
                "PlanFsm must block forward $STEP_OUT_2 wire even on a settled trace"
            );
        }
        let dec_ambig = decode_planfsm_mode_a(
            &ambig_ops,
            &ambig_args,
            BrocaVerbProfile::AskReadOnly,
            initial_regs,
            &spans,
            "recall halt notes",
            stable_wrong_trace,
        );
        assert!(matches!(
            evaluate_terminal_mode_a_gate(&strict_cfg, dec_ambig.clone()),
            StriatumPlanOutcome::EscalateFullBroca { .. }
        ));
        assert!(matches!(
            evaluate_terminal_mode_a_gate(&StriatumConfig::default(), dec_ambig),
            StriatumPlanOutcome::EscalateFullBroca { .. }
        ));

        // 3. Correct-but-not-yet-settled candidate (`BudgetExhausted`, `fp_delta = 0.42 >= 0.35`,
        //    `q_halt_prob = 0.95`, `margin = 12.0` -> `C_0.25 = 0.905 >= 0.86`):
        //    `StrictConverged` escalates, while `SelectiveBestEffort` commits the valid 4-step DAG.
        let unsettled_correct_trace = StriatumTrace {
            segments_used: 3,
            termination: StriatumTerminationReason::BudgetExhausted,
            q_halt_prob: 0.95,
            glial_tension: 1.0,
            glial_zscore: 0.7,
            fp_delta: 0.42,
            readout_max_fp_delta: 0.85,
            min_logit_margin: 12.0,
            selective_confidence: 0.95 * sigmoid_f32(0.25 * 12.0),
        };
        let dec_unsettled_correct = decode_planfsm_mode_a(
            &op_logits,
            &arg_logits,
            BrocaVerbProfile::ActAll,
            initial_regs,
            &spans,
            "start episode, save note, attach step, and link recall 2",
            unsettled_correct_trace,
        );
        assert!(matches!(
            evaluate_terminal_mode_a_gate(&strict_cfg, dec_unsettled_correct.clone()),
            StriatumPlanOutcome::EscalateFullBroca { .. }
        ));
        assert!(matches!(
            evaluate_terminal_mode_a_gate(&StriatumConfig::default(), dec_unsettled_correct),
            StriatumPlanOutcome::DirectPlan { ref ops, .. } if ops.len() == 4
        ));
    }
}
