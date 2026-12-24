//! Opt-in `CubeCL` GPU hardware backends (`--features cuda` & `--features vulkan`) and
//! topology-aware `DispatchPolicy` (`CHARTER.md` `D18` & `D19`, Slices `I3` & `P2`).
//!
//! ### Device Priority & Honest Fallback (`RFC-PLATONIC-02` §1.2)
//! 1. **NVIDIA `CUDA` (`--features cuda`):** Probes `libcuda.so` via `dlopen` at runtime (`zero`
//!    compile-time CUDA Toolkit requirement) and classifies discrete PCIe (`RTX 5090`,
//!    `AdaptiveCudaDiscrete`) vs. unified memory (`DGX Spark GB10` / `Jetson Thor`,
//!    `AdaptiveCudaUnified` via `CU_DEVICE_ATTRIBUTE_INTEGRATED`).
//! 2. **Hardware `Vulkan` (`--features vulkan`):** Probes `DiscreteGpu` / `IntegratedGpu`
//!    (validated on `AMD Radeon 840M` UMA) while strictly rejecting `llvmpipe` / `lavapipe` / `SwiftShader`.
//! 3. **CPU SIMD (`CpuSimd`):** Automatic zero-panic fallback (`AVX512_VNNI`, `AVX2`, `ARM64 NEON SDOT`).

#[cfg(any(feature = "vulkan", feature = "cuda"))]
pub mod cubecl_backend;
#[cfg(feature = "vulkan")]
pub mod vulkan_backend;

use std::sync::atomic::{AtomicU8, Ordering};

use crate::{
    arena::QuantizedInput,
    pack::{F32MatrixView, Q8MatrixView},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuBackendKind {
    CudaDiscrete,
    CudaUnified,
    Vulkan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeTarget {
    CpuSimd,
    VulkanUma,
    CudaGpu,
}

impl ComputeTarget {
    #[inline]
    pub fn is_gpu(self) -> bool {
        matches!(self, Self::VulkanUma | Self::CudaGpu)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadKind {
    /// Short or batched BGE / CLIP / BertJepa text transformer GEMMs.
    TextEmbed,
    /// `[49..50, 768..3072]` spatial ViT / `Audio-JEPA` / `MTS-JEPA` patch stem & encoder blocks.
    VisionViT,
    /// `[50, 512..1536]` `VL-JEPA` conditioned predictor blocks (`I4`).
    VlJepa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DispatchPolicy {
    /// Route all GEMMs to CPU SIMD (`AVX512_VNNI` / `AVX2` / `NEON` / `Scalar`).
    CpuOnly = 0,
    /// `4-CU` Vulkan UMA crossover policy (`Radeon 840M` / laptop iGPU).
    Adaptive4CuUma = 1,
    /// Route every eligible GEMM (`rows >= 1`) to the active hardware GPU (for parity tests & benchmarks).
    ForceGpu = 2,
    /// Discrete PCIe CUDA GPU (`RTX 5090` Blackwell): keeps `batch <= 4` (`rows < 128`) short
    /// waking text calls on host CPU SIMD to avoid PCIe round-trip, routing `batch >= 8` text
    /// sweeps and all ViT / Audio / VL-JEPA passes to resident VRAM on CUDA.
    AdaptiveCudaDiscrete = 3,
    /// Unified-memory CUDA SoC (`DGX Spark GB10` / `Jetson Thor`): zero PCIe bus penalty;
    /// routes `batch >= 2` (`rows >= 64`) text and all multi-column passes to CUDA.
    AdaptiveCudaUnified = 4,
}

/// Metadata summary of the active hardware CUDA or Vulkan/WGPU adapter (if any).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuAdapterSummary {
    pub name: String,
    pub kind: String,
    pub driver: Option<String>,
    pub max_memory_bytes: Option<u64>,
}

/// Pure predicate rejecting software Vulkan/WGPU rasterizers (`MSG-017` §4, `MSG-018` `I3`).
pub fn is_software_rasterizer_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return true;
    }
    const FORBIDDEN: [&str; 6] = [
        "llvmpipe",
        "lavapipe",
        "swiftshader",
        "microsoft basic render",
        "software rasterizer",
        "warp",
    ];
    FORBIDDEN.iter().any(|needle| lower.contains(needle))
}

impl DispatchPolicy {
    pub fn from_env_default(has_hardware_gpu: bool) -> Self {
        Self::from_env_for_backend(if has_hardware_gpu {
            active_gpu_backend_kind().or(Some(GpuBackendKind::Vulkan))
        } else {
            None
        })
    }

    pub fn from_env_for_backend(backend: Option<GpuBackendKind>) -> Self {
        let Some(kind) = backend else {
            return Self::CpuOnly;
        };
        match std::env::var("CEREBRO_INFER_DEVICE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some(v) if v.eq_ignore_ascii_case("cpu") || v.eq_ignore_ascii_case("simd") => {
                Self::CpuOnly
            }
            Some(v)
                if v.eq_ignore_ascii_case("vulkan_force")
                    || v.eq_ignore_ascii_case("cuda_force")
                    || v.eq_ignore_ascii_case("gpu_force")
                    || v.eq_ignore_ascii_case("force_gpu") =>
            {
                Self::ForceGpu
            }
            _ => match kind {
                GpuBackendKind::CudaDiscrete => Self::AdaptiveCudaDiscrete,
                GpuBackendKind::CudaUnified => Self::AdaptiveCudaUnified,
                GpuBackendKind::Vulkan => Self::Adaptive4CuUma,
            },
        }
    }

    /// Back-compat 2-target selector (`VulkanUma` when `has_hardware_gpu`, else `CpuSimd`),
    /// delegating to `select_for_backend` with `GpuBackendKind::Vulkan` default when CUDA is absent.
    #[inline]
    pub fn select(
        self,
        workload: WorkloadKind,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
        has_hardware_gpu: bool,
    ) -> ComputeTarget {
        let default_kind = match self {
            Self::AdaptiveCudaDiscrete | Self::AdaptiveCudaUnified => GpuBackendKind::CudaDiscrete,
            _ => active_gpu_backend_kind().unwrap_or(GpuBackendKind::Vulkan),
        };
        self.select_for_backend(
            workload,
            rows,
            out_dim,
            in_dim,
            if has_hardware_gpu {
                Some(default_kind)
            } else {
                None
            },
        )
    }

    /// Topology-aware dispatch across `CpuSimd`, `VulkanUma`, and `CudaGpu`.
    #[inline]
    pub fn select_for_backend(
        self,
        workload: WorkloadKind,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
        backend: Option<GpuBackendKind>,
    ) -> ComputeTarget {
        let Some(kind) = backend else {
            return ComputeTarget::CpuSimd;
        };
        if rows == 0 || out_dim == 0 || in_dim == 0 {
            return ComputeTarget::CpuSimd;
        }
        let gpu_target = match kind {
            GpuBackendKind::CudaDiscrete | GpuBackendKind::CudaUnified => ComputeTarget::CudaGpu,
            GpuBackendKind::Vulkan => ComputeTarget::VulkanUma,
        };
        let macs = (rows as u64)
            .saturating_mul(out_dim as u64)
            .saturating_mul(in_dim as u64);

        match self {
            Self::CpuOnly => ComputeTarget::CpuSimd,
            Self::ForceGpu => gpu_target,
            Self::Adaptive4CuUma => match workload {
                WorkloadKind::TextEmbed => {
                    if rows >= 256 && macs >= 32_000_000 {
                        gpu_target
                    } else {
                        ComputeTarget::CpuSimd
                    }
                }
                WorkloadKind::VisionViT | WorkloadKind::VlJepa => {
                    if rows >= 32 && macs >= 12_000_000 {
                        gpu_target
                    } else {
                        ComputeTarget::CpuSimd
                    }
                }
            },
            Self::AdaptiveCudaDiscrete => match workload {
                // Keep `batch <= 4` (`rows < 128`) short waking text calls on CPU SIMD (avoiding PCIe
                // round-trip); route `batch >= 8` sweeps (`rows >= 128`, `>= 8M` MACs) to CUDA VRAM.
                WorkloadKind::TextEmbed => {
                    if rows >= 128 && macs >= 8_000_000 {
                        ComputeTarget::CudaGpu
                    } else {
                        ComputeTarget::CpuSimd
                    }
                }
                WorkloadKind::VisionViT | WorkloadKind::VlJepa => {
                    if rows >= 16 && macs >= 4_000_000 {
                        ComputeTarget::CudaGpu
                    } else {
                        ComputeTarget::CpuSimd
                    }
                }
            },
            Self::AdaptiveCudaUnified => match workload {
                // Unified Grace Blackwell (`DGX Spark` / `Jetson Thor`): zero PCIe penalty!
                WorkloadKind::TextEmbed => {
                    if rows >= 64 && macs >= 4_000_000 {
                        ComputeTarget::CudaGpu
                    } else {
                        ComputeTarget::CpuSimd
                    }
                }
                WorkloadKind::VisionViT | WorkloadKind::VlJepa => {
                    if rows >= 8 && macs >= 1_000_000 {
                        ComputeTarget::CudaGpu
                    } else {
                        ComputeTarget::CpuSimd
                    }
                }
            },
        }
    }
}

/// Optional runtime override (`0 = unset`, `1 = CpuOnly`, `2 = Adaptive4CuUma`, `3 = ForceGpu`,
/// `4 = AdaptiveCudaDiscrete`, `5 = AdaptiveCudaUnified`).
static POLICY_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Override `DispatchPolicy` at runtime (used by GPU parity tests & benchmarks; `None` restores env default).
pub fn set_dispatch_policy_override(policy: Option<DispatchPolicy>) {
    let code = match policy {
        None => 0,
        Some(DispatchPolicy::CpuOnly) => 1,
        Some(DispatchPolicy::Adaptive4CuUma) => 2,
        Some(DispatchPolicy::ForceGpu) => 3,
        Some(DispatchPolicy::AdaptiveCudaDiscrete) => 4,
        Some(DispatchPolicy::AdaptiveCudaUnified) => 5,
    };
    POLICY_OVERRIDE.store(code, Ordering::SeqCst);
}

pub fn active_gpu_backend_kind() -> Option<GpuBackendKind> {
    #[cfg(any(feature = "vulkan", feature = "cuda"))]
    {
        cubecl_backend::CubeGpuContext::global().map(|ctx| ctx.backend_kind())
    }
    #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
    {
        None
    }
}

pub fn has_hardware_cuda_gpu() -> bool {
    matches!(
        active_gpu_backend_kind(),
        Some(GpuBackendKind::CudaDiscrete | GpuBackendKind::CudaUnified)
    )
}

pub fn has_hardware_vulkan_gpu() -> bool {
    #[cfg(feature = "vulkan")]
    {
        if active_gpu_backend_kind() == Some(GpuBackendKind::Vulkan) {
            return true;
        }
        vulkan_backend::VulkanUmaContext::global().is_some()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        false
    }
}

pub fn has_hardware_gpu() -> bool {
    active_gpu_backend_kind().is_some()
}

pub fn active_gpu_adapter() -> Option<GpuAdapterSummary> {
    #[cfg(any(feature = "vulkan", feature = "cuda"))]
    {
        cubecl_backend::CubeGpuContext::global().map(|ctx| ctx.summary().clone())
    }
    #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
    {
        None
    }
}

pub fn active_dispatch_policy() -> DispatchPolicy {
    let backend = active_gpu_backend_kind();
    let has_gpu = backend.is_some();
    match POLICY_OVERRIDE.load(Ordering::Relaxed) {
        1 => DispatchPolicy::CpuOnly,
        2 if has_gpu => DispatchPolicy::Adaptive4CuUma,
        3 if has_gpu => DispatchPolicy::ForceGpu,
        4 if has_gpu => DispatchPolicy::AdaptiveCudaDiscrete,
        5 if has_gpu => DispatchPolicy::AdaptiveCudaUnified,
        2..=5 => DispatchPolicy::CpuOnly,
        _ => DispatchPolicy::from_env_for_backend(backend),
    }
}

/// Attempt to execute `Separated Q8_0` GEMM on active `CUDA` or `Vulkan` GPU when selected by `DispatchPolicy`.
#[inline]
pub fn try_gpu_matmul_q8(
    workload: WorkloadKind,
    q_in: &QuantizedInput,
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    #[cfg(any(feature = "vulkan", feature = "cuda"))]
    {
        let policy = active_dispatch_policy();
        if let Some(ctx) = cubecl_backend::CubeGpuContext::global() {
            if policy
                .select_for_backend(
                    workload,
                    q_in.rows,
                    weight.out_dim,
                    weight.in_dim,
                    Some(ctx.backend_kind()),
                )
                .is_gpu()
            {
                return ctx.matmul_q8(q_in, weight, bias, out).is_ok();
            }
        }
        false
    }
    #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
    {
        let _ = (workload, q_in, weight, bias, out);
        false
    }
}

/// Attempt to execute `F32` GEMM on active `CUDA` or `Vulkan` GPU when selected by `DispatchPolicy`.
#[inline]
pub fn try_gpu_matmul_f32(
    workload: WorkloadKind,
    x: &[f32],
    rows: usize,
    weight: &F32MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    #[cfg(any(feature = "vulkan", feature = "cuda"))]
    {
        let policy = active_dispatch_policy();
        if let Some(ctx) = cubecl_backend::CubeGpuContext::global() {
            if policy
                .select_for_backend(
                    workload,
                    rows,
                    weight.rows,
                    weight.cols,
                    Some(ctx.backend_kind()),
                )
                .is_gpu()
            {
                return ctx.matmul_f32(x, rows, weight, bias, out).is_ok();
            }
        }
        false
    }
    #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
    {
        let _ = (workload, x, rows, weight, bias, out);
        false
    }
}
