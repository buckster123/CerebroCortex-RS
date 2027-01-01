//! Pure-Rust inference substrate for `CerebroCortex-RS` (`CHARTER.md` `D18`).
//!
//! Replaces C++ ONNX Runtime (`ort-sys`), `tokenizers`/`esaxx-rs`, and `onig_sys` with:
//! - **64-byte cache-line-aligned `mmap` `.safetensors`** (`Separated Q8_0` + `i16` block sums & `F16` tables),
//! - **Pre-allocated `ScratchArena` pool** (zero per-call heap allocations on hot inference paths),
//! - **Pure-Rust `WordPieceTokenizer` (BERT/BGE) & `ClipBpeTokenizer` (OpenAI CLIP)**,
//! - **Runtime-dispatched SIMD kernels** (`AVX512_VNNI` `VPDPBUSD`, `AVX2+FMA`, ARM64 `NEON` `SDOT`, scalar)
//!   and const-generic online-softmax `flash_attention_cpu<HEAD_DIM>`.

pub mod arena;
pub mod gpu;
pub mod kernels;
pub mod models;
pub mod pack;
pub mod spinor;
pub mod tokenizer;

use std::fmt;

pub use arena::{ArenaLease, ArenaPool, QuantizedInput, ScratchArena};
pub use gpu::{
    active_dispatch_policy, active_gpu_adapter, active_gpu_backend_kind, has_hardware_cuda_gpu,
    has_hardware_gpu, has_hardware_vulkan_gpu, is_software_rasterizer_name,
    set_dispatch_policy_override, ComputeTarget, DispatchPolicy, GpuAdapterSummary, GpuBackendKind,
    WorkloadKind,
};
pub use kernels::{
    active_simd_backend, gemm_s2_q8_batch, gemm_s2_q8_batch_with_backend, gemm_s2_q8_l16,
    gemm_s2_q8_l16_with_backend, gemm_s2_q8_rows, gemm_s2_q8_rows_with_backend, gemv_s2_q8,
    gemv_s2_q8_with_backend, matmul_s2_q8_packed_with_backend, quantize_s2_q8, SimdBackend,
};
pub use models::{
    branch_metrics_are_finite, build_grounded_chat_vocab_mask, build_orthogonal_slot_prototypes,
    build_sinusoidal_2d_pos_emb, build_unit_rms_cls_plus_mean_patch,
    build_zero_chatter_noise_anchors_8x128, classify_two_key_btsp,
    compute_intra_frame_slot_ortho_cos_sq, compute_log_mel_patches_16x16, decode_planfsm_mode_a,
    decode_wav_mono_16khz, embed_meanflow_times_128, evaluate_terminal_mode_a_gate,
    evaluate_terminal_mode_b_gate, extract_action_prefixes_3x32, extract_revin_multiscale_patches,
    extract_visor_patches_8x8, factor_somatic_body_chains_4x16, format_broca_token,
    map_somatic_channel_slots, normalize_contact_cues_32, ordered_tool_arg_positions,
    parse_plan_tokens, pool_span_boundary_reinforced, preprocess_clip_patches,
    select_finite_argmax_token, should_escalate_wernicke_to_broca,
    should_trip_purkinje_hazard_veto, slot_competitive_cross_attn_eval, trace_metrics_are_finite,
    ActiveRegisterMask, AudioJepaConfig, AudioJepaEncoder, AudioJepaOutput, BertActKind,
    BertConfig, BertJepaEncoder, BertNormKind, BgeSmallEncoder, BrocaArgSlot, BrocaChatOutput,
    BrocaConfig, BrocaFidDecoder, BrocaPlanOutput, BrocaSafetyClass, BrocaSegmentKind,
    BrocaVerbProfile, CerebellumConfig, CerebellumMeanFlow, CerebellumOutput, ChannelVitals,
    ClipConfig, ClipTextConfig, ClipVisionConfig, ClipVitB32Encoder, DecodedAudio,
    EncodedTextSequence, FidSegment, MtsJepaConfig, MtsJepaEncoder, MtsJepaOutput, MtsSpinorConfig,
    MtsSpinorEncoder, MtsSpinorState, MtsSpinorTickOutput, MtsWindow, ParsedBrocaOp, PlanFsm,
    PlanFsmState, PlatonicVisionFeatures, PulvinarConfig, PulvinarOutput, PulvinarSlots,
    PurkinjeBranchPrediction, PurkinjeConfig, PurkinjeDecision, PurkinjeWorldModel,
    StriatumArgSource, StriatumCommitPolicy, StriatumConfig, StriatumFidOutcome, StriatumMode,
    StriatumPlanOutcome, StriatumSkeletonStep, StriatumTerminationReason, StriatumTrace,
    StriatumTrm, ToolArgSpec, TwoKeyBtspVerdict, VlJepaConfig, VlJepaOutput, VlJepaPredictor,
    WernickeConfig, WernickeFamily, WernickeOpcode, WernickePrediction, WernickeRegCode,
    WernickeRouter, WernickeSlotRole, WernickeSpan, AUDIO_MEL_BINS, AUDIO_PATCH_DIM,
    AUDIO_SAMPLE_RATE, BGE_WORDPIECE_VOCAB_SIZE, BROCA_LINK_TYPES, BROCA_MAX_CITATIONS,
    BROCA_MAX_PLAN_OPS, BROCA_MEM_TYPES, BROCA_NUM_ARGS, BROCA_NUM_SEGMENTS, BROCA_NUM_TOOLS,
    BROCA_TOOL_NAMES, BROCA_TOOL_SPECS, BROCA_VISIBILITIES, BROCA_VOCAB_SIZE, CEREBELLUM_ACT_DIM,
    CEREBELLUM_ADALN_DIM, CEREBELLUM_COND_DIM, CEREBELLUM_DOF, CEREBELLUM_FF_DIM,
    CEREBELLUM_GATE_UP_DIM, CEREBELLUM_GOAL_DIM, CEREBELLUM_HIDDEN, CEREBELLUM_HORIZON,
    CEREBELLUM_KIN_DIM, CEREBELLUM_K_BRANCHES, CEREBELLUM_LAYERS, CEREBELLUM_MAX_DELTA_RAD,
    CEREBELLUM_MOD_DIM, CEREBELLUM_RMS_EPS, CEREBELLUM_SCENE_DIM, CEREBELLUM_SOMA_DIM,
    CEREBELLUM_TIME_DIM, CEREBELLUM_TIME_FREQS, DEFAULT_FRAME_BURST_MAX, MTS_PATCH_DIM,
    MTS_SPINOR_DIM, MTS_SPINOR_DMI_TAPS, MTS_SPINOR_F_MAX, MTS_SPINOR_HEADS, MTS_SPINOR_HEAD_DIM,
    MTS_SPINOR_LIFT_DIM, MTS_SPINOR_OUT_DIM, MTS_SPINOR_SPINS, MTS_TOKENS_PER_CHANNEL,
    MTS_WINDOW_LEN, PULVINAR_CONTACT_DIM, PULVINAR_CONTACT_TOKENS, PULVINAR_DIM, PULVINAR_FF_DIM,
    PULVINAR_GATE_UP_DIM, PULVINAR_HEADS, PULVINAR_HEAD_DIM, PULVINAR_KV_TOKENS,
    PULVINAR_LIFT_EPS_SQ, PULVINAR_PATCHES, PULVINAR_PATCH_DIM, PULVINAR_PATCH_GRID,
    PULVINAR_PATCH_SIZE, PULVINAR_ROUNDS, PULVINAR_SLOTS, PULVINAR_SPINS, PULVINAR_VISOR_BYTES,
    PULVINAR_VISOR_H, PULVINAR_VISOR_W, PURKINJE_ACT_PREFIXES, PURKINJE_BATCH_ROWS,
    PURKINJE_CHAIN_FEAT_DIM, PURKINJE_DIM, PURKINJE_FF_DIM, PURKINJE_GATE_UP_DIM,
    PURKINJE_K_BRANCHES, PURKINJE_LAYERS, PURKINJE_LIFT_EPS_SQ, PURKINJE_PREFIX_FEAT_DIM,
    PURKINJE_RISK_DIM, PURKINJE_SLOTS, PURKINJE_SLOT_MIX_DIM, PURKINJE_SOMA_CHAINS, PURKINJE_SPINS,
    PURKINJE_THINK_TICKS, PURKINJE_YZ_DIM, STRIATUM_ACTIVE_SOURCES, STRIATUM_ARG_HEAD_ROWS,
    STRIATUM_ARG_POSITIONS, STRIATUM_ARG_SRC_STRIDE, STRIATUM_DIM, STRIATUM_FF_DIM,
    STRIATUM_GATE_UP_DIM, STRIATUM_LAYERS, STRIATUM_LIFT_EPS_SQ, STRIATUM_OPCODE_HEAD_ROWS,
    STRIATUM_OPCODE_NOP, STRIATUM_SLOTS, STRIATUM_SLOT_MIX_DIM, STRIATUM_SPINS, STRIATUM_YZ_DIM,
    TOK_ABSTAIN_NO_MATCH, TOK_ARG_BASE, TOK_BOOL_BASE, TOK_BOS_CHAT, TOK_BOS_PLAN, TOK_BTSP,
    TOK_CITE_BASE, TOK_END_OP, TOK_EOS, TOK_LINKTYPE_BASE, TOK_MEMTYPE_BASE, TOK_OP_BASE,
    TOK_REG_ACTIVE_EPISODE, TOK_REG_BASE, TOK_REG_INTENT_BASE, TOK_REG_LAST_SAVED, TOK_REG_LITERAL,
    TOK_REG_RECALL_BASE, TOK_SCHEMATIC, TOK_STATS, TOK_VIS_BASE, WERNICKE_NUM_FAMILIES,
    WERNICKE_NUM_LINK_TYPES, WERNICKE_NUM_MEM_TYPES, WERNICKE_NUM_OPCODES, WERNICKE_NUM_PTR_SLOTS,
    WERNICKE_NUM_REG_CODES, WERNICKE_TRUNK_IN_DIM,
};
pub use pack::{
    pack_safetensors_bytes_to_q8, pack_safetensors_file_to_q8, F16MatrixView, F32MatrixView,
    LinearWeightView, MmapWeights, Q8MatrixView, Q8_BLOCK_SIZE,
};
pub use spinor::{
    baoab_step_s2_slice, baoab_tick_s2, cayley_rotate_unit, cross3, dot3, glial_ball_squash3,
    glial_ball_squash_slice, norm3_sq, normalize_s2_flat_in_place, normalize_s2_triplet,
    parallel_transport3, project_tangent3, AdaptiveSpinorBlock, AdaptiveSpinorConfig,
    AdaptiveSpinorOutcome,
};
pub use tokenizer::{
    BatchEncoding, ClipBatchEncoding, ClipBpeTokenizer, TokenizedSequence, WordPieceTokenizer,
};

/// Execution weight precision mode (`CEREBRO_INFER_PRECISION`, default `q8_0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrecisionMode {
    #[default]
    Q8_0,
    F16,
    F32,
}

impl PrecisionMode {
    pub fn from_env() -> Self {
        match std::env::var("CEREBRO_INFER_PRECISION")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some(v) if v.eq_ignore_ascii_case("f16") || v.eq_ignore_ascii_case("fp16") => Self::F16,
            Some(v) if v.eq_ignore_ascii_case("f32") || v.eq_ignore_ascii_case("fp32") => Self::F32,
            _ => Self::Q8_0,
        }
    }
}

/// Lightweight zero-proc-macro inference error type (`D7`, `S2c` no-`thiserror` diet).
#[derive(Debug)]
pub enum InferError {
    Io(std::io::Error),
    SafeTensors(String),
    Json(serde_json::Error),
    Image(String),
    MissingTensor(String),
    ShapeMismatch(String),
    InvalidConfig(String),
}

impl fmt::Display for InferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::SafeTensors(msg) => write!(f, "safetensors error: {msg}"),
            Self::Json(e) => write!(f, "JSON parse error: {e}"),
            Self::Image(msg) => write!(f, "image decode error: {msg}"),
            Self::MissingTensor(name) => write!(f, "missing required tensor: {name}"),
            Self::ShapeMismatch(msg) => write!(f, "tensor shape mismatch: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid inference config: {msg}"),
        }
    }
}

impl std::error::Error for InferError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Json(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for InferError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for InferError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

impl From<safetensors::SafeTensorError> for InferError {
    fn from(e: safetensors::SafeTensorError) -> Self {
        Self::SafeTensors(e.to_string())
    }
}

impl From<image::ImageError> for InferError {
    fn from(e: image::ImageError) -> Self {
        Self::Image(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, InferError>;
