//! Opt-in `CubeCL` Vulkan UMA hardware backend & `4-CU` `DispatchPolicy` (`CHARTER.md` `D18`, Slice `I3`).
//!
//! Designed around integrated RDNA 3.5 / Apple / Intel UMA accelerators (validated live on
//! `AMD Radeon 840M Graphics (RADV KRACKAN1)` with `20.0 GiB` shared GTT UMA alongside `12`-thread
//! Zen 5 `AVX512_VNNI`):
//! - **Strict Hardware Adapter Filter:** Explicitly rejects `WgpuDeviceKind::Cpu` and software
//!   rasterizers (`llvmpipe`, `lavapipe`, `SwiftShader`, `WARP`) so headless Linux servers/CI
//!   never silently route compute onto slow CPU shader emulation.
//! - **`4-CU` UMA `DispatchPolicy`:** Keeps single/short text embeddings (`rows < 256`) on zero-overhead
//!   L1D-resident `AVX512_VNNI` / `AVX2` / `NEON`, while routing `batch >= 8` text sweeps, `ViT`
//!   `[49..50, 768..3072]` image blocks, and `VL-JEPA` `[50, 512..1536]` predictor blocks to Vulkan UMA.

#[cfg(feature = "vulkan")]
pub mod vulkan_backend;

use std::sync::atomic::{AtomicU8, Ordering};

use crate::{
    arena::QuantizedInput,
    pack::{F32MatrixView, Q8MatrixView},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeTarget {
    CpuSimd,
    VulkanUma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadKind {
    /// Short or batched BGE / CLIP text transformer GEMMs.
    TextEmbed,
    /// `[49..50, 768..3072]` spatial ViT patch stem & encoder blocks.
    VisionViT,
    /// `[50, 512..1536]` `VL-JEPA` conditioned predictor blocks (`I4`).
    VlJepa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DispatchPolicy {
    /// Route all GEMMs to CPU SIMD (`AVX512_VNNI` / `AVX2` / `NEON` / `Scalar`).
    CpuOnly = 0,
    /// Default `4-CU` UMA crossover policy when a hardware Vulkan GPU is active.
    Adaptive4CuUma = 1,
    /// Route every eligible GEMM (`rows >= 1`) to `VulkanUma` (for GPU parity tests & forced benchmarks).
    ForceGpu = 2,
}

/// Metadata summary of the active hardware Vulkan/WGPU adapter (if any).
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
        if !has_hardware_gpu {
            return Self::CpuOnly;
        }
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
                    || v.eq_ignore_ascii_case("gpu_force")
                    || v.eq_ignore_ascii_case("force_gpu") =>
            {
                Self::ForceGpu
            }
            _ => Self::Adaptive4CuUma,
        }
    }

    /// Decide whether a `[rows, in_dim] @ [out_dim, in_dim]^T` GEMM should run on `CpuSimd` or `VulkanUma`.
    #[inline]
    pub fn select(
        self,
        workload: WorkloadKind,
        rows: usize,
        out_dim: usize,
        in_dim: usize,
        has_hardware_gpu: bool,
    ) -> ComputeTarget {
        if !has_hardware_gpu || rows == 0 || out_dim == 0 || in_dim == 0 {
            return ComputeTarget::CpuSimd;
        }
        let macs = (rows as u64)
            .saturating_mul(out_dim as u64)
            .saturating_mul(in_dim as u64);

        match self {
            Self::CpuOnly => ComputeTarget::CpuSimd,
            Self::ForceGpu => ComputeTarget::VulkanUma,
            Self::Adaptive4CuUma => match workload {
                // Keep `batch < 8` (`rows < 256` tokens) short text calls on Zen 5 `AVX512_VNNI` (`12.2 ms`),
                // routing bulk `batch >= 8` sweeps (`rows >= 256`, `>= 32M` MACs) to Vulkan UMA.
                WorkloadKind::TextEmbed => {
                    if rows >= 256 && macs >= 32_000_000 {
                        ComputeTarget::VulkanUma
                    } else {
                        ComputeTarget::CpuSimd
                    }
                }
                // `ViT` `[49..50, 768 <-> 3072]` & `VL-JEPA` `[50, 512 <-> 1536]` dense spatial blocks.
                WorkloadKind::VisionViT | WorkloadKind::VlJepa => {
                    if rows >= 32 && macs >= 12_000_000 {
                        ComputeTarget::VulkanUma
                    } else {
                        ComputeTarget::CpuSimd
                    }
                }
            },
        }
    }
}

/// Optional runtime override (`0 = unset`, `1 = CpuOnly`, `2 = Adaptive4CuUma`, `3 = ForceGpu`).
static POLICY_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Override `DispatchPolicy` at runtime (used by GPU parity tests & benchmarks; `None` restores env default).
pub fn set_dispatch_policy_override(policy: Option<DispatchPolicy>) {
    let code = match policy {
        None => 0,
        Some(DispatchPolicy::CpuOnly) => 1,
        Some(DispatchPolicy::Adaptive4CuUma) => 2,
        Some(DispatchPolicy::ForceGpu) => 3,
    };
    POLICY_OVERRIDE.store(code, Ordering::SeqCst);
}

pub fn has_hardware_vulkan_gpu() -> bool {
    #[cfg(feature = "vulkan")]
    {
        vulkan_backend::VulkanUmaContext::global().is_some()
    }
    #[cfg(not(feature = "vulkan"))]
    {
        false
    }
}

pub fn active_gpu_adapter() -> Option<GpuAdapterSummary> {
    #[cfg(feature = "vulkan")]
    {
        vulkan_backend::VulkanUmaContext::global().map(|ctx| ctx.summary().clone())
    }
    #[cfg(not(feature = "vulkan"))]
    {
        None
    }
}

pub fn active_dispatch_policy() -> DispatchPolicy {
    let has_gpu = has_hardware_vulkan_gpu();
    match POLICY_OVERRIDE.load(Ordering::Relaxed) {
        1 => DispatchPolicy::CpuOnly,
        2 if has_gpu => DispatchPolicy::Adaptive4CuUma,
        3 if has_gpu => DispatchPolicy::ForceGpu,
        2 | 3 => DispatchPolicy::CpuOnly,
        _ => DispatchPolicy::from_env_default(has_gpu),
    }
}

/// Attempt to execute `Separated Q8_0` GEMM on `VulkanUmaContext` when `DispatchPolicy` selects `VulkanUma`.
/// Returns `true` if executed on GPU, or `false` to fall through to CPU SIMD.
#[inline]
pub fn try_gpu_matmul_q8(
    workload: WorkloadKind,
    q_in: &QuantizedInput,
    weight: &Q8MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    #[cfg(feature = "vulkan")]
    {
        let policy = active_dispatch_policy();
        if let Some(ctx) = vulkan_backend::VulkanUmaContext::global() {
            if policy.select(workload, q_in.rows, weight.out_dim, weight.in_dim, true)
                == ComputeTarget::VulkanUma
            {
                return ctx.matmul_q8(q_in, weight, bias, out).is_ok();
            }
        }
        false
    }
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (workload, q_in, weight, bias, out);
        false
    }
}

/// Attempt to execute `F32` GEMM on `VulkanUmaContext` when `DispatchPolicy` selects `VulkanUma`.
#[inline]
pub fn try_gpu_matmul_f32(
    workload: WorkloadKind,
    x: &[f32],
    rows: usize,
    weight: &F32MatrixView<'_>,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    #[cfg(feature = "vulkan")]
    {
        let policy = active_dispatch_policy();
        if let Some(ctx) = vulkan_backend::VulkanUmaContext::global() {
            if policy.select(workload, rows, weight.rows, weight.cols, true)
                == ComputeTarget::VulkanUma
            {
                return ctx.matmul_f32(x, rows, weight, bias, out).is_ok();
            }
        }
        false
    }
    #[cfg(not(feature = "vulkan"))]
    {
        let _ = (workload, x, rows, weight, bias, out);
        false
    }
}
