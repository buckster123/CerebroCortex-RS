//! Slice `P2` (`CHARTER.md` `D19`) verification suite:
//! - Discrete PCIe CUDA (`RTX 5090`) vs. Unified CUDA (`DGX Spark` / `Jetson Thor`) vs. `4-CU` Vulkan UMA
//!   crossover thresholds in `DispatchPolicy::select_for_backend`.
//! - Clean zero-panic runtime fallback (`CUDA -> Vulkan -> CpuSimd`) on hosts without `libcuda.so`.

use cerebro_infer::{
    active_dispatch_policy, active_gpu_adapter, active_gpu_backend_kind, has_hardware_cuda_gpu,
    has_hardware_gpu, ComputeTarget, DispatchPolicy, GpuBackendKind, WorkloadKind,
};

#[test]
fn discrete_vs_unified_cuda_dispatch_policies_enforce_pcie_and_uma_thresholds() {
    // 1. Discrete PCIe CUDA (`RTX 5090`): keeps short `batch <= 4` (`rows = 32` or `96`) waking
    // text calls on host CPU SIMD to avoid PCIe round-trip, while routing `batch >= 8` (`rows = 128`,
    // `>= 8M` MACs) and ViT (`rows = 50`) to `CudaGpu`.
    let disc = DispatchPolicy::AdaptiveCudaDiscrete;
    let d_kind = Some(GpuBackendKind::CudaDiscrete);

    assert_eq!(
        disc.select_for_backend(WorkloadKind::TextEmbed, 32, 384, 384, d_kind),
        ComputeTarget::CpuSimd
    );
    assert_eq!(
        disc.select_for_backend(WorkloadKind::TextEmbed, 96, 768, 768, d_kind),
        ComputeTarget::CpuSimd
    );
    assert_eq!(
        disc.select_for_backend(WorkloadKind::TextEmbed, 128, 384, 384, d_kind),
        ComputeTarget::CudaGpu
    );
    assert_eq!(
        disc.select_for_backend(WorkloadKind::VisionViT, 50, 768, 768, d_kind),
        ComputeTarget::CudaGpu
    );
    assert_eq!(
        disc.select_for_backend(WorkloadKind::VlJepa, 50, 512, 512, d_kind),
        ComputeTarget::CudaGpu
    );

    // 2. Unified Grace Blackwell / Jetson Thor (`CU_DEVICE_ATTRIBUTE_INTEGRATED == 1`):
    // zero PCIe bus penalty -> already routes `rows = 64` (`batch = 2`) text to `CudaGpu`!
    let uni = DispatchPolicy::AdaptiveCudaUnified;
    let u_kind = Some(GpuBackendKind::CudaUnified);
    assert_eq!(
        uni.select_for_backend(WorkloadKind::TextEmbed, 16, 384, 384, u_kind),
        ComputeTarget::CpuSimd
    );
    assert_eq!(
        uni.select_for_backend(WorkloadKind::TextEmbed, 64, 384, 384, u_kind),
        ComputeTarget::CudaGpu
    );
    assert_eq!(
        uni.select_for_backend(WorkloadKind::VisionViT, 16, 384, 384, u_kind),
        ComputeTarget::CudaGpu
    );

    // 3. When no GPU backend is present (`None`), every policy degrades cleanly to `CpuSimd`.
    for pol in [
        DispatchPolicy::Adaptive4CuUma,
        DispatchPolicy::AdaptiveCudaDiscrete,
        DispatchPolicy::AdaptiveCudaUnified,
        DispatchPolicy::ForceGpu,
    ] {
        assert_eq!(
            pol.select_for_backend(WorkloadKind::VisionViT, 256, 768, 3072, None),
            ComputeTarget::CpuSimd
        );
    }
}

#[test]
fn runtime_cuda_and_vulkan_probing_never_panics_when_libcuda_absent() {
    let _ = has_hardware_cuda_gpu();
    let _ = has_hardware_gpu();
    let _ = active_gpu_backend_kind();
    let _ = active_gpu_adapter();
    let _ = active_dispatch_policy();
}
