//! Pure-Rust encoder & predictor architectures (`I1`, `I2`, `I4`, `P1`, `P3`).

pub mod audio_jepa;
pub mod bert;
pub mod broca;
pub mod broca_fsm;
pub mod cerebellum_mf;
pub mod clip;
pub mod mts_jepa;
pub mod mts_spinor;
pub mod pulvinar;
pub mod purkinje_wm;
pub mod striatum_trm;
pub mod vl_jepa;
pub mod wernicke;

pub use audio_jepa::{
    compute_log_mel_patches_16x16, decode_wav_mono_16khz, AudioJepaConfig, AudioJepaEncoder,
    AudioJepaOutput, DecodedAudio, AUDIO_FFT_SIZE, AUDIO_HOP_SAMPLES, AUDIO_MEL_BINS,
    AUDIO_PATCH_DIM, AUDIO_SAMPLE_RATE, AUDIO_TILE_FREQ, AUDIO_TILE_TIME, AUDIO_WIN_SAMPLES,
};
pub use bert::{
    BertActKind, BertConfig, BertJepaEncoder, BertNormKind, BgeSmallEncoder, EncodedTextSequence,
};
pub use broca::{
    build_grounded_chat_vocab_mask, select_finite_argmax_token, BrocaChatOutput, BrocaConfig,
    BrocaFidDecoder, BrocaPlanOutput, BrocaSegmentKind, FidSegment, BROCA_NUM_SEGMENTS,
};
pub use broca_fsm::{
    format_broca_token, parse_plan_tokens, ActiveRegisterMask, BrocaArgSlot, BrocaSafetyClass,
    BrocaVerbProfile, ParsedBrocaOp, PlanFsm, PlanFsmState, ToolArgSpec, BGE_WORDPIECE_VOCAB_SIZE,
    BROCA_LINK_TYPES, BROCA_MAX_CITATIONS, BROCA_MAX_PLAN_OPS, BROCA_MEM_TYPES, BROCA_NUM_ARGS,
    BROCA_NUM_TOOLS, BROCA_TOOL_NAMES, BROCA_TOOL_SPECS, BROCA_VISIBILITIES, BROCA_VOCAB_SIZE,
    TOK_ABSTAIN_NO_MATCH, TOK_ARG_BASE, TOK_BOOL_BASE, TOK_BOS_CHAT, TOK_BOS_PLAN, TOK_BTSP,
    TOK_CITE_BASE, TOK_END_OP, TOK_EOS, TOK_LINKTYPE_BASE, TOK_MEMTYPE_BASE, TOK_OP_BASE,
    TOK_REG_ACTIVE_EPISODE, TOK_REG_BASE, TOK_REG_INTENT_BASE, TOK_REG_LAST_SAVED, TOK_REG_LITERAL,
    TOK_REG_RECALL_BASE, TOK_SCHEMATIC, TOK_STATS, TOK_VIS_BASE,
};
pub use cerebellum_mf::{
    build_zero_chatter_noise_anchors_8x128, embed_meanflow_times_128, CerebellumConfig,
    CerebellumMeanFlow, CerebellumOutput, CEREBELLUM_ACT_DIM, CEREBELLUM_ADALN_DIM,
    CEREBELLUM_COND_DIM, CEREBELLUM_DOF, CEREBELLUM_FF_DIM, CEREBELLUM_GATE_UP_DIM,
    CEREBELLUM_GOAL_DIM, CEREBELLUM_HIDDEN, CEREBELLUM_HORIZON, CEREBELLUM_KIN_DIM,
    CEREBELLUM_K_BRANCHES, CEREBELLUM_LAYERS, CEREBELLUM_MAX_DELTA_RAD, CEREBELLUM_MOD_DIM,
    CEREBELLUM_RMS_EPS, CEREBELLUM_SCENE_DIM, CEREBELLUM_SOMA_DIM, CEREBELLUM_TIME_DIM,
    CEREBELLUM_TIME_FREQS,
};
pub use clip::{
    build_unit_rms_cls_plus_mean_patch, preprocess_clip_patches, ClipConfig, ClipTextConfig,
    ClipVisionConfig, ClipVitB32Encoder, PlatonicVisionFeatures, DEFAULT_FRAME_BURST_MAX,
};
pub use mts_jepa::{
    extract_revin_multiscale_patches, ChannelVitals, MtsJepaConfig, MtsJepaEncoder, MtsJepaOutput,
    MtsWindow, MTS_PATCH_DIM, MTS_TOKENS_PER_CHANNEL, MTS_WINDOW_LEN,
};
pub use mts_spinor::{
    classify_two_key_btsp, map_somatic_channel_slots, MtsSpinorConfig, MtsSpinorEncoder,
    MtsSpinorState, MtsSpinorTickOutput, TwoKeyBtspVerdict, MTS_SPINOR_DIM, MTS_SPINOR_DMI_TAPS,
    MTS_SPINOR_F_MAX, MTS_SPINOR_HEADS, MTS_SPINOR_HEAD_DIM, MTS_SPINOR_LIFT_DIM,
    MTS_SPINOR_OUT_DIM, MTS_SPINOR_SPINS,
};
pub use pulvinar::{
    build_orthogonal_slot_prototypes, build_sinusoidal_2d_pos_emb,
    compute_intra_frame_slot_ortho_cos_sq, extract_visor_patches_8x8, normalize_contact_cues_32,
    slot_competitive_cross_attn_eval, PulvinarConfig, PulvinarOutput, PulvinarSlots,
    PULVINAR_CONTACT_DIM, PULVINAR_CONTACT_TOKENS, PULVINAR_DIM, PULVINAR_FF_DIM,
    PULVINAR_GATE_UP_DIM, PULVINAR_HEADS, PULVINAR_HEAD_DIM, PULVINAR_KV_TOKENS,
    PULVINAR_LIFT_EPS_SQ, PULVINAR_PATCHES, PULVINAR_PATCH_DIM, PULVINAR_PATCH_GRID,
    PULVINAR_PATCH_SIZE, PULVINAR_ROUNDS, PULVINAR_SLOTS, PULVINAR_SPINS, PULVINAR_VISOR_BYTES,
    PULVINAR_VISOR_H, PULVINAR_VISOR_W,
};
pub use purkinje_wm::{
    branch_metrics_are_finite, extract_action_prefixes_3x32, factor_somatic_body_chains_4x16,
    should_trip_purkinje_hazard_veto, PurkinjeBranchPrediction, PurkinjeConfig, PurkinjeDecision,
    PurkinjeWorldModel, PURKINJE_ACT_PREFIXES, PURKINJE_BATCH_ROWS, PURKINJE_CHAIN_FEAT_DIM,
    PURKINJE_DIM, PURKINJE_FF_DIM, PURKINJE_GATE_UP_DIM, PURKINJE_K_BRANCHES, PURKINJE_LAYERS,
    PURKINJE_LIFT_EPS_SQ, PURKINJE_PREFIX_FEAT_DIM, PURKINJE_RISK_DIM, PURKINJE_SLOTS,
    PURKINJE_SLOT_MIX_DIM, PURKINJE_SOMA_CHAINS, PURKINJE_SPINS, PURKINJE_THINK_TICKS,
    PURKINJE_YZ_DIM,
};
pub use striatum_trm::{
    decode_planfsm_mode_a, evaluate_terminal_mode_a_gate, evaluate_terminal_mode_b_gate,
    ordered_tool_arg_positions, pool_span_boundary_reinforced, trace_metrics_are_finite,
    StriatumArgSource, StriatumCommitPolicy, StriatumConfig, StriatumFidOutcome, StriatumMode,
    StriatumPlanOutcome, StriatumSkeletonStep, StriatumTerminationReason, StriatumTrace,
    StriatumTrm, STRIATUM_ACTIVE_SOURCES, STRIATUM_ARG_HEAD_ROWS, STRIATUM_ARG_POSITIONS,
    STRIATUM_ARG_SRC_STRIDE, STRIATUM_DIM, STRIATUM_FF_DIM, STRIATUM_GATE_UP_DIM, STRIATUM_LAYERS,
    STRIATUM_LIFT_EPS_SQ, STRIATUM_OPCODE_HEAD_ROWS, STRIATUM_OPCODE_NOP, STRIATUM_SLOTS,
    STRIATUM_SLOT_MIX_DIM, STRIATUM_SPINS, STRIATUM_YZ_DIM,
};
pub use vl_jepa::{VlJepaConfig, VlJepaOutput, VlJepaPredictor};
pub use wernicke::{
    should_escalate_wernicke_to_broca, WernickeConfig, WernickeFamily, WernickeOpcode,
    WernickePrediction, WernickeRegCode, WernickeRouter, WernickeSlotRole, WernickeSpan,
    WERNICKE_NUM_FAMILIES, WERNICKE_NUM_LINK_TYPES, WERNICKE_NUM_MEM_TYPES, WERNICKE_NUM_OPCODES,
    WERNICKE_NUM_PTR_SLOTS, WERNICKE_NUM_REG_CODES, WERNICKE_TRUNK_IN_DIM,
};
