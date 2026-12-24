//! Thin backward-compatible `VulkanUmaContext` facade delegating to `CubeGpuContext` (`Slice I3` & `P2`).

use std::sync::OnceLock;

use super::{cubecl_backend::CubeGpuContext, GpuAdapterSummary, GpuBackendKind};
use crate::{
    arena::QuantizedInput,
    pack::{F32MatrixView, Q8MatrixView},
    Result,
};

pub struct VulkanUmaContext {
    inner: CubeGpuContext,
}

impl VulkanUmaContext {
    pub fn global() -> Option<&'static Self> {
        static CTX: OnceLock<Option<VulkanUmaContext>> = OnceLock::new();
        CTX.get_or_init(|| {
            if let Some(g) = CubeGpuContext::global() {
                if g.backend_kind() == GpuBackendKind::Vulkan {
                    return CubeGpuContext::try_init_vulkan().map(|inner| Self { inner });
                }
            }
            CubeGpuContext::try_init_vulkan().map(|inner| Self { inner })
        })
        .as_ref()
    }

    #[inline]
    pub fn summary(&self) -> &GpuAdapterSummary {
        self.inner.summary()
    }

    #[inline]
    pub fn cached_weight_count(&self) -> usize {
        self.inner.cached_weight_count()
    }

    #[inline]
    pub fn matmul_q8(
        &self,
        q_in: &QuantizedInput,
        weight: &Q8MatrixView<'_>,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) -> Result<()> {
        self.inner.matmul_q8(q_in, weight, bias, out)
    }

    #[inline]
    pub fn matmul_f32(
        &self,
        x: &[f32],
        m_rows: usize,
        weight: &F32MatrixView<'_>,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) -> Result<()> {
        self.inner.matmul_f32(x, m_rows, weight, bias, out)
    }
}
