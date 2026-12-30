//! `cerebro-foundry` — 100% Pure-Rust Training Engine for CerebroCortex Organ Models
//! (`CHARTER.md` `D24`, `RFC-KLM-02`, zero Python / zero PyTorch / zero new external crates).
//!
//! Kept strictly out of `cerebro-mcp` and `cerebro-api` release dependency trees (`RFC-KLM-00` §3).

pub mod backend;
pub mod block;
pub mod grad_check;
pub mod ops;
pub mod tensor;

pub use backend::{FoundryBackend, FoundryDevice};
pub use block::TrainableBlock;
pub use grad_check::{verify_block_vjp_and_jvp, verify_loss_grad, GradCheckReport};
pub use tensor::{FoundryArena, FoundryRng, ParamGradSlice, TensorMut, TensorView};
