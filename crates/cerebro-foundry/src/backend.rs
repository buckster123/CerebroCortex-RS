//! Foundry compute backend (`CpuSimd` `AVX2+FMA` / `NEON` / portable tiled GEMM + GPU hook
//! for `Slice L1` `cubek-matmul` transposed ping-pong `Handle`s, `CHARTER.md` `D24`).

use cerebro_infer::{active_gpu_backend_kind, active_simd_backend, GpuBackendKind, SimdBackend};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoundryDevice {
    CpuSimd,
    VulkanF32,
    CudaGpu,
}

#[derive(Debug, Clone)]
pub struct FoundryBackend {
    device: FoundryDevice,
    simd: SimdBackend,
    force_gpu: bool,
}

impl Default for FoundryBackend {
    fn default() -> Self {
        Self::cpu()
    }
}

impl FoundryBackend {
    pub fn cpu() -> Self {
        Self {
            device: FoundryDevice::CpuSimd,
            simd: active_simd_backend(),
            force_gpu: false,
        }
    }

    /// Auto-select hardware backend (`CUDA -> Vulkan F32 -> CpuSimd`, `MSG-047` §3).
    pub fn auto_detect() -> Self {
        let device = match active_gpu_backend_kind() {
            Some(GpuBackendKind::CudaDiscrete | GpuBackendKind::CudaUnified) => {
                FoundryDevice::CudaGpu
            }
            Some(GpuBackendKind::Vulkan) => FoundryDevice::VulkanF32,
            None => FoundryDevice::CpuSimd,
        };
        Self {
            device,
            simd: active_simd_backend(),
            force_gpu: false,
        }
    }

    /// Route every GEMM (`rows >= 1`) through `cubek-matmul` when a hardware GPU is active
    /// (falling back cleanly to `CpuSimd` on GPU-less hosts).
    pub fn gpu_forced_or_cpu() -> Self {
        let mut b = Self::auto_detect();
        b.force_gpu = b.device != FoundryDevice::CpuSimd;
        b
    }

    #[inline]
    pub fn should_dispatch_gpu(&self, m: usize, n: usize, k: usize) -> bool {
        if self.device == FoundryDevice::CpuSimd {
            return false;
        }
        if self.force_gpu {
            return true;
        }
        // UMA / PCIe crossover: dispatch heavy batched GEMMs (`>= 2M` MACs) to GPU, keeping tiny
        // micro-GEMMs in L1/L2 CPU SIMD cache with zero submission latency.
        (m as u64) * (n as u64) * (k as u64) >= 2_000_000
    }

    #[inline]
    pub fn device(&self) -> FoundryDevice {
        self.device
    }

    #[inline]
    pub fn simd(&self) -> SimdBackend {
        self.simd
    }

    /// `C [M, N] = beta * C [M, N] + A [M, K] @ B [N, K]^T` (`Linear` forward & `forward_jvp`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
        beta: f32,
        c: &mut [f32],
    ) {
        assert_eq!(a.len(), m * k);
        assert_eq!(b.len(), n * k);
        assert_eq!(c.len(), m * n);
        #[cfg(any(feature = "vulkan", feature = "cuda"))]
        if self.should_dispatch_gpu(m, n, k) {
            if let Some(eng) = crate::gpu::GpuMatmulEngine::try_global() {
                if eng.gemm_nt_f32(a, b, m, n, k, beta, c).is_ok() {
                    return;
                }
            }
        }
        scale_c(c, beta);
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        if (m as u64) * (n as u64) * (k as u64) >= 1_000_000 && m >= 16 {
            let n_threads = std::thread::available_parallelism()
                .map(|p| p.get().min(12))
                .unwrap_or(4)
                .min(m);
            if n_threads > 1 {
                let rows_per = m.div_ceil(n_threads);
                std::thread::scope(|s| {
                    for (a_chunk, c_chunk) in a.chunks(rows_per * k).zip(c.chunks_mut(rows_per * n))
                    {
                        let cm = c_chunk.len() / n;
                        s.spawn(move || gemm_nt_single(a_chunk, b, cm, n, k, c_chunk));
                    }
                });
                return;
            }
        }
        gemm_nt_single(a, b, m, n, k, c);
    }

    /// `C [M, K] = beta * C [M, K] + A [M, N] @ B [N, K]` (`Linear` backward `dX = dY @ W`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nn(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
        beta: f32,
        c: &mut [f32],
    ) {
        assert_eq!(a.len(), m * n);
        assert_eq!(b.len(), n * k);
        assert_eq!(c.len(), m * k);
        #[cfg(any(feature = "vulkan", feature = "cuda"))]
        if self.should_dispatch_gpu(m, k, n) {
            if let Some(eng) = crate::gpu::GpuMatmulEngine::try_global() {
                if eng.gemm_nn_f32(a, b, m, n, k, beta, c).is_ok() {
                    return;
                }
            }
        }
        scale_c(c, beta);
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        if (m as u64) * (n as u64) * (k as u64) >= 1_000_000 && m >= 16 {
            let n_threads = std::thread::available_parallelism()
                .map(|p| p.get().min(12))
                .unwrap_or(4)
                .min(m);
            if n_threads > 1 {
                let rows_per = m.div_ceil(n_threads);
                std::thread::scope(|s| {
                    for (a_chunk, c_chunk) in a.chunks(rows_per * n).zip(c.chunks_mut(rows_per * k))
                    {
                        let cm = c_chunk.len() / k;
                        s.spawn(move || gemm_nn_single(a_chunk, b, cm, n, k, c_chunk));
                    }
                });
                return;
            }
        }
        gemm_nn_single(a, b, m, n, k, c);
    }

    /// `C [N, K] = beta * C [N, K] + A [M, N]^T @ B [M, K]` (`Linear` backward `dW += dY^T @ X`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tn(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
        beta: f32,
        c: &mut [f32],
    ) {
        assert_eq!(a.len(), m * n);
        assert_eq!(b.len(), m * k);
        assert_eq!(c.len(), n * k);
        #[cfg(any(feature = "vulkan", feature = "cuda"))]
        if self.should_dispatch_gpu(n, k, m) {
            if let Some(eng) = crate::gpu::GpuMatmulEngine::try_global() {
                if eng.gemm_tn_f32(a, b, m, n, k, beta, c).is_ok() {
                    return;
                }
            }
        }
        scale_c(c, beta);
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: `avx2` + `fma` verified at runtime.
            unsafe { gemm_tn_avx2(a, b, m, n, k, c) };
            return;
        }
        gemm_tn_portable(a, b, m, n, k, c);
    }
}

#[inline]
fn gemm_nt_single(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, c: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: `avx2` + `fma` verified at runtime.
        unsafe { gemm_nt_avx2(a, b, m, n, k, c) };
        return;
    }
    gemm_nt_portable(a, b, m, n, k, c);
}

#[inline]
fn gemm_nn_single(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, c: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: `avx2` + `fma` verified at runtime.
        unsafe { gemm_nn_avx2(a, b, m, n, k, c) };
        return;
    }
    gemm_nn_portable(a, b, m, n, k, c);
}

#[inline]
fn scale_c(c: &mut [f32], beta: f32) {
    if beta == 0.0 {
        c.fill(0.0);
    } else if (beta - 1.0).abs() > 1e-12 {
        for v in c.iter_mut() {
            *v *= beta;
        }
    }
}

fn gemm_nt_portable(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, c: &mut [f32]) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for j in 0..n {
            let b_row = &b[j * k..(j + 1) * k];
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += a_row[p] * b_row[p];
            }
            c_row[j] += acc;
        }
    }
}

fn gemm_nn_portable(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, c: &mut [f32]) {
    for i in 0..m {
        let a_row = &a[i * n..(i + 1) * n];
        let c_row = &mut c[i * k..(i + 1) * k];
        for (p, &aik) in a_row.iter().enumerate() {
            if aik == 0.0 {
                continue;
            }
            let b_row = &b[p * k..(p + 1) * k];
            for j in 0..k {
                c_row[j] += aik * b_row[j];
            }
        }
    }
}

fn gemm_tn_portable(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, c: &mut [f32]) {
    for p in 0..m {
        let a_row = &a[p * n..(p + 1) * n];
        let b_row = &b[p * k..(p + 1) * k];
        for (i, &api) in a_row.iter().enumerate() {
            if api == 0.0 {
                continue;
            }
            let c_row = &mut c[i * k..(i + 1) * k];
            for j in 0..k {
                c_row[j] += api * b_row[j];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_nt_avx2(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, c: &mut [f32]) {
    use core::arch::x86_64::*;
    let k8 = k & !7;
    for i in 0..m {
        let ap = a.as_ptr().add(i * k);
        let c_row = &mut c[i * n..(i + 1) * n];
        for (j, cj) in c_row.iter_mut().enumerate() {
            let bp = b.as_ptr().add(j * k);
            let mut acc = _mm256_setzero_ps();
            let mut p = 0usize;
            while p < k8 {
                let va = _mm256_loadu_ps(ap.add(p));
                let vb = _mm256_loadu_ps(bp.add(p));
                acc = _mm256_fmadd_ps(va, vb, acc);
                p += 8;
            }
            let hi = _mm256_extractf128_ps::<1>(acc);
            let sum128 = _mm_add_ps(_mm256_castps256_ps128(acc), hi);
            let sum64 = _mm_add_ps(sum128, _mm_movehl_ps(sum128, sum128));
            let sum32 = _mm_add_ss(sum64, _mm_shuffle_ps::<0x55>(sum64, sum64));
            let mut total = _mm_cvtss_f32(sum32);
            while p < k {
                total += *ap.add(p) * *bp.add(p);
                p += 1;
            }
            *cj += total;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_nn_avx2(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, c: &mut [f32]) {
    use core::arch::x86_64::*;
    let k8 = k & !7;
    for i in 0..m {
        let a_row = &a[i * n..(i + 1) * n];
        let cp = c.as_mut_ptr().add(i * k);
        for (p, &aik) in a_row.iter().enumerate() {
            if aik == 0.0 {
                continue;
            }
            let va = _mm256_set1_ps(aik);
            let bp = b.as_ptr().add(p * k);
            let mut j = 0usize;
            while j < k8 {
                let vc = _mm256_loadu_ps(cp.add(j));
                let vb = _mm256_loadu_ps(bp.add(j));
                _mm256_storeu_ps(cp.add(j), _mm256_fmadd_ps(va, vb, vc));
                j += 8;
            }
            while j < k {
                *cp.add(j) += aik * *bp.add(j);
                j += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_tn_avx2(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, c: &mut [f32]) {
    use core::arch::x86_64::*;
    let k8 = k & !7;
    for p in 0..m {
        let a_row = &a[p * n..(p + 1) * n];
        let bp = b.as_ptr().add(p * k);
        for (i, &api) in a_row.iter().enumerate() {
            if api == 0.0 {
                continue;
            }
            let va = _mm256_set1_ps(api);
            let cp = c.as_mut_ptr().add(i * k);
            let mut j = 0usize;
            while j < k8 {
                let vc = _mm256_loadu_ps(cp.add(j));
                let vb = _mm256_loadu_ps(bp.add(j));
                _mm256_storeu_ps(cp.add(j), _mm256_fmadd_ps(va, vb, vc));
                j += 8;
            }
            while j < k {
                *cp.add(j) += api * *bp.add(j);
                j += 1;
            }
        }
    }
}
