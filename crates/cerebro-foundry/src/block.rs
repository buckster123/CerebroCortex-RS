//! Tape-free composable autograd + dual-number forward-mode JVP trait (`CHARTER.md` `D24`, `RFC-KLM-02` §1).

use crate::{
    backend::FoundryBackend,
    tensor::{ParamGradSlice, TensorMut, TensorView},
};

/// Static, arena-friendly three-method differentiable building block:
/// - `forward`: computes primal output `y` and records activations into pre-allocated `Self::Cache`.
/// - `forward_jvp`: dual-number tangent pass `(x, dx) -> (y, dy)` for 1-step `MeanFlow` JVP
///   ($u_{\text{tgt}} = v - (t - r)\,\text{JVP}(u)$) with `0` backward tape!
/// - `backward`: reverse-mode VJP consuming `dy` and `cache`, accumulating parameter gradients into
///   `ParamGradSlice` (exact length `self.param_count()`), and writing input gradient `dx`.
pub trait TrainableBlock: Send + Sync {
    type Cache: Send + Sync;

    /// Number of flat `f32` trainable parameters owned by this block (`0` for parameter-free ops).
    fn param_count(&self) -> usize {
        0
    }

    /// Copy flat `f32` trainable parameters into `dst` (`dst.len() == self.param_count()`).
    fn read_params(&self, dst: &mut [f32]) {
        assert_eq!(dst.len(), 0);
    }

    /// Overwrite trainable parameters from flat `src` (`src.len() == self.param_count()`).
    fn write_params(&mut self, src: &[f32]) {
        assert_eq!(src.len(), 0);
    }

    /// Allocate a reusable `Self::Cache` sized for `[max_rows]`.
    fn new_cache(&self, max_rows: usize) -> Self::Cache;

    /// Primal forward pass: writes `y` and records intermediate state into `cache`.
    fn forward(
        &self,
        backend: &FoundryBackend,
        x: &TensorView<'_>,
        y: &mut TensorMut<'_>,
        cache: &mut Self::Cache,
    );

    /// Forward-mode Jacobian-vector product `(x, dx) -> (y, dy)` (holding block parameters fixed).
    fn forward_jvp(
        &self,
        backend: &FoundryBackend,
        x: &TensorView<'_>,
        dx: &TensorView<'_>,
        y: &mut TensorMut<'_>,
        dy: &mut TensorMut<'_>,
    );

    /// Reverse-mode vector-Jacobian product: accumulates parameter gradients into `grads`
    /// (`grads.len() == self.param_count()`) and writes `dx`.
    fn backward(
        &self,
        backend: &FoundryBackend,
        dy: &TensorView<'_>,
        cache: &Self::Cache,
        grads: &mut ParamGradSlice<'_>,
        dx: &mut TensorMut<'_>,
    );
}
