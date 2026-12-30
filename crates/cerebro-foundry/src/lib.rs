//! `cerebro-foundry` — 100% Pure-Rust Training Engine for CerebroCortex Organ Models
//! (`CHARTER.md` `D24`, `RFC-KLM-02`, zero Python / zero PyTorch / zero new external crates).
//!
//! Kept strictly out of `cerebro-mcp` and `cerebro-api` release dependency trees (`RFC-KLM-00` §3).

pub mod backend;
pub mod block;
pub mod export;
#[cfg(any(feature = "vulkan", feature = "cuda"))]
pub mod gpu;
pub mod grad_check;
pub mod ops;
pub mod optim;
pub mod quant;
pub mod tensor;
pub mod train_cerebellum_mf;
pub mod train_mts_spinor;
pub mod train_pulvinar;
pub mod train_purkinje_wm;
pub mod train_striatum_trm;

pub use backend::{FoundryBackend, FoundryDevice};
pub use block::TrainableBlock;
pub use export::{
    export_f32_safetensors_bytes, export_q8_safetensors_bytes, export_q8_safetensors_file,
    quantize_matrix_q8_0_ties_even, ExportTensor, StiefelCjepV4, ARCH_VERSION_STIEFEL_BRIDGE,
    CJEP_HEADER_BYTES, CJEP_MAGIC, STIEFEL_FLAG_CENTERED, STIEFEL_FLAG_SINKHORN_OT,
};
pub use grad_check::{verify_block_vjp_and_jvp, verify_loss_grad, GradCheckReport};
pub use optim::{
    clip_grad_norm_f64, newton_schulz_5_orthogonalize, should_route_to_muon, AdamWConfig,
    AdamWState, CosineLrSchedule, HybridOptimizer, HybridParamSpec, MuonConfig, MuonMatrixState,
    MuonScaleMode, MuonWorkspace, ParamRole,
};
pub use quant::{
    quantize_grad_s3r_ec, s3r_ec_backward_dx, s3r_uncompensated_backward_dx, S3rEcQuantizedGrad,
    S3rWeightBackwardView,
};
pub use tensor::{FoundryArena, FoundryRng, ParamGradSlice, TensorMut, TensorView};
pub use train_cerebellum_mf::{
    backward_cerebellum_taped, build_synthetic_cerebellum_trajectories, forward_cerebellum_taped,
    run_train_cerebellum_mf, CerebellumForwardTape, CerebellumGrads, CerebellumTrainConfig,
    CerebellumTrainReport, CerebellumTrajectoryRow, TrainableCerebellumMf,
};
pub use train_mts_spinor::{
    evaluate_exp_e_mujoco_120, run_train_mts_spinor, MtsSpinorExpEReport, MtsSpinorTrainConfig,
    MtsSpinorTrainReport, EXP_E_HOLDOUT_24,
};
pub use train_pulvinar::{
    build_synthetic_pulvinar_transitions, intra_frame_slot_ortho_loss_and_grad_f64,
    run_train_pulvinar, slot_competitive_cross_attn_backward, slot_competitive_cross_attn_forward,
    PulvinarTrainConfig, PulvinarTrainReport, PulvinarTransitionRow, SlotCompetitiveCrossAttnCache,
    PULVINAR_ACTION_DIM,
};
pub use train_purkinje_wm::{
    backward_purkinje_rollout, build_synthetic_purkinje_counterfactuals, forward_purkinje_rollout,
    run_train_purkinje_wm, PurkinjeCounterfactualRow, PurkinjeGrads, PurkinjeRolloutTape,
    PurkinjeTrainConfig, PurkinjeTrainReport, TrainablePurkinjeWm,
};
pub use train_striatum_trm::{run_train_striatum_trm, StriatumTrainConfig, StriatumTrainReport};
