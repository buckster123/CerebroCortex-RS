//! Hybrid `Muon` (5-GEMM Quintic Newton–Schulz) + `f64`-Clipped `AdamW` optimizers (`CHARTER.md` `D24`).

pub mod adamw;
pub mod muon;

pub use adamw::{
    clip_grad_norm_f64, AdamWConfig, AdamWState, CosineLrSchedule, HybridOptimizer, HybridParamSpec,
};
pub use muon::{
    newton_schulz_5_orthogonalize, should_route_to_muon, MuonConfig, MuonMatrixState,
    MuonScaleMode, MuonWorkspace, ParamRole, MUON_MIN_SHORT_DIM, MUON_NS_COEFFS,
};
