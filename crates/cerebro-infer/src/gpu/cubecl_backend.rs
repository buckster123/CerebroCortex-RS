//! Shared `CubeCL` (`=0.12.0-pre.4`) GPU execution engine supporting BOTH NVIDIA `CUDA`
//! (`cubecl-cuda`, Blackwell `RTX 5090`, `DGX Spark`, `Jetson Thor`) and `WGPU/Vulkan`
//! (`cubecl-wgpu`, AMD Radeon 840M UMA, Apple Metal, DX12) via type-erased `Client` (`Slice I3` & `P2`).
//!
//! ### Runtime Priority & Graceful Fallback (`RFC-PLATONIC-02` §1.2, `D4`)
//! 1. `CUDA` (`CudaDevice`): probed via `CudaRuntime::description` (`dlopen("libcuda.so")`, zero panic
//!    when NVIDIA drivers are absent). Distinguishes discrete PCIe (`CU_DEVICE_ATTRIBUTE_INTEGRATED == 0`,
//!    e.g., `RTX 5090`) from unified memory (`CU_DEVICE_ATTRIBUTE_INTEGRATED == 1`, e.g., `DGX Spark` / `Thor`).
//! 2. `Vulkan` (`WgpuDevice`): probed across `DiscreteGpu(0..2)` and `IntegratedGpu(0..2)`, strictly
//!    rejecting `WgpuDeviceKind::Cpu` and software rasterizers (`llvmpipe`, `lavapipe`, `SwiftShader`, `WARP`).
//! 3. `None` -> clean `CpuSimd` fallback (`AVX512_VNNI` / `AVX2` / `ARM64 NEON SDOT`).

use std::{
    collections::HashMap,
    sync::{OnceLock, RwLock},
};

use cubecl::prelude::*;
use cubecl_runtime::{
    runtime::{DeviceKind, Runtime},
    server::Handle,
};

use super::{is_software_rasterizer_name, GpuAdapterSummary, GpuBackendKind};
use crate::{
    arena::QuantizedInput,
    pack::{F32MatrixView, Q8MatrixView, Q8_BLOCK_SIZE},
    InferError, Result,
};

#[allow(unused_imports)]
use cubek_matmul as _;

#[derive(Clone)]
struct CachedQ8Handles {
    w_packed_u32: Handle,
    w_packed_words: usize,
    w_scales_f32: Handle,
    w_scales_len: usize,
}

#[derive(Clone)]
struct CachedF32Handle {
    w_f32: Handle,
    w_len: usize,
}

pub struct CubeGpuContext {
    backend_kind: GpuBackendKind,
    summary: GpuAdapterSummary,
    client: Client,
    q8_cache: RwLock<HashMap<(usize, usize, usize), CachedQ8Handles>>,
    f32_cache: RwLock<HashMap<(usize, usize, usize), CachedF32Handle>>,
}

impl CubeGpuContext {
    /// Lazily probe `CUDA -> Vulkan` and initialize the singleton hardware GPU context.
    pub fn global() -> Option<&'static Self> {
        static CTX: OnceLock<Option<CubeGpuContext>> = OnceLock::new();
        CTX.get_or_init(Self::try_init).as_ref()
    }

    pub fn try_init() -> Option<Self> {
        let dev_pref = std::env::var("CEREBRO_INFER_DEVICE")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase());
        if matches!(dev_pref.as_deref(), Some("cpu" | "simd")) {
            return None;
        }

        let force_vulkan_only = matches!(
            dev_pref.as_deref(),
            Some("vulkan" | "vulkan_force" | "wgpu")
        );
        let force_cuda_only = matches!(dev_pref.as_deref(), Some("cuda" | "cuda_force"));

        #[cfg(feature = "cuda")]
        if !force_vulkan_only {
            if let Some(ctx) = Self::try_init_cuda() {
                return Some(ctx);
            }
        }

        #[cfg(feature = "vulkan")]
        if !force_cuda_only {
            if let Some(ctx) = Self::try_init_vulkan() {
                return Some(ctx);
            }
        }

        let _ = (force_vulkan_only, force_cuda_only);
        None
    }

    #[cfg(feature = "cuda")]
    pub fn try_init_cuda() -> Option<Self> {
        use cubecl_cuda::{CudaDevice, CudaRuntime};

        let index = std::env::var("CEREBRO_CUDA_DEVICE_INDEX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let device = CudaDevice { index };
        // `CudaRuntime::description` checks `cudarc::driver::sys::is_culib_present()` via `dlopen`
        // first, returning `None` cleanly on hosts without NVIDIA drivers (`libcuda.so`).
        let desc = CudaRuntime::description(&device)?;
        if is_software_rasterizer_name(&desc.name) {
            return None;
        }
        let backend_kind = match desc.kind {
            DeviceKind::Integrated => GpuBackendKind::CudaUnified,
            _ => GpuBackendKind::CudaDiscrete,
        };
        let kind_label = match backend_kind {
            GpuBackendKind::CudaUnified => "CudaUnifiedGpu",
            _ => "CudaDiscreteGpu",
        };
        let summary = GpuAdapterSummary {
            name: desc.name,
            kind: kind_label.to_string(),
            driver: desc.driver_version,
            max_memory_bytes: desc.max_memory,
        };
        let client = CudaRuntime::client(&device);
        Some(Self {
            backend_kind,
            summary,
            client,
            q8_cache: RwLock::new(HashMap::new()),
            f32_cache: RwLock::new(HashMap::new()),
        })
    }

    #[cfg(feature = "vulkan")]
    pub fn try_init_vulkan() -> Option<Self> {
        use cubecl_wgpu::{AutoCompiler, WgpuBackend, WgpuDevice, WgpuDeviceKind, WgpuRuntime};

        let backends = [WgpuBackend::Vulkan, WgpuBackend::Auto];
        for backend in backends {
            for kind in [
                WgpuDeviceKind::DiscreteGpu(0),
                WgpuDeviceKind::DiscreteGpu(1),
                WgpuDeviceKind::IntegratedGpu(0),
                WgpuDeviceKind::IntegratedGpu(1),
            ] {
                let candidate = WgpuDevice::new(kind).on(backend);
                let Some(desc) = WgpuRuntime::<AutoCompiler>::description(&candidate) else {
                    continue;
                };
                if !matches!(desc.kind, DeviceKind::Discrete | DeviceKind::Integrated) {
                    continue;
                }
                if is_software_rasterizer_name(&desc.name) {
                    continue;
                }
                let kind_label = match desc.kind {
                    DeviceKind::Discrete => "DiscreteGpu",
                    DeviceKind::Integrated => "IntegratedGpu",
                    _ => "HardwareGpu",
                };
                let summary = GpuAdapterSummary {
                    name: desc.name,
                    kind: kind_label.to_string(),
                    driver: desc.driver_version,
                    max_memory_bytes: desc.max_memory,
                };
                let client = WgpuRuntime::<AutoCompiler>::client(&candidate);
                return Some(Self {
                    backend_kind: GpuBackendKind::Vulkan,
                    summary,
                    client,
                    q8_cache: RwLock::new(HashMap::new()),
                    f32_cache: RwLock::new(HashMap::new()),
                });
            }
        }
        None
    }

    #[inline]
    pub fn backend_kind(&self) -> GpuBackendKind {
        self.backend_kind
    }

    #[inline]
    pub fn summary(&self) -> &GpuAdapterSummary {
        &self.summary
    }

    /// Expose the persistent `CubeCL` compute `Client` for `crates/cerebro-foundry` GPU GEMMs (`D24`, `L0`).
    #[inline]
    pub fn client(&self) -> &Client {
        &self.client
    }

    pub fn cached_weight_count(&self) -> usize {
        let q8_n = self.q8_cache.read().map(|g| g.len()).unwrap_or(0);
        let f32_n = self.f32_cache.read().map(|g| g.len()).unwrap_or(0);
        q8_n + f32_n
    }

    /// Execute `out [M, N] = q_in [M, K] @ weight [N, K]^T + bias` on `CUDA` or `Vulkan` via `CubeCL`.
    pub fn matmul_q8(
        &self,
        q_in: &QuantizedInput,
        weight: &Q8MatrixView<'_>,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) -> Result<()> {
        let m_rows = q_in.rows;
        let n_cols = weight.out_dim;
        let k_dim = weight.in_dim;
        if m_rows == 0 || n_cols == 0 || k_dim == 0 || !k_dim.is_multiple_of(Q8_BLOCK_SIZE) {
            return Err(InferError::ShapeMismatch(format!(
                "invalid GPU Q8 GEMM dims [{m_rows}, {k_dim}] x [{n_cols}, {k_dim}]"
            )));
        }
        let blocks = k_dim / Q8_BLOCK_SIZE;
        let k_words = k_dim / 4;

        let cached = self.get_or_upload_q8_weight(weight, blocks, k_words);

        let x_u8_bytes: &[u8] = bytemuck::cast_slice(&q_in.x_i8[..m_rows * k_dim]);
        let x_words_len = (m_rows * k_dim) / 4;
        let x_handle = self.client.create_from_slice(x_u8_bytes);
        let sx_handle = self
            .client
            .create_from_slice(bytemuck::cast_slice(&q_in.scales[..m_rows * blocks]));

        let (bias_handle, bias_len, has_bias) = match bias {
            Some(b) => (
                self.client.create_from_slice(bytemuck::cast_slice(b)),
                b.len(),
                1u32,
            ),
            None => (
                self.client
                    .create_from_slice(bytemuck::cast_slice(&[0.0f32])),
                1usize,
                0u32,
            ),
        };

        let meta = [m_rows as u32, n_cols as u32, blocks as u32, has_bias];
        let meta_handle = self.client.create_from_slice(bytemuck::cast_slice(&meta));

        let out_elems = m_rows * n_cols;
        let out_handle = self.client.empty(out_elems * std::mem::size_of::<f32>());

        let cube_dim = CubeDim::new_2d(16, 16);
        let cube_count =
            CubeCount::Static(n_cols.div_ceil(16) as u32, m_rows.div_ceil(16) as u32, 1);

        unsafe {
            q8_gemm_kernel::launch_unchecked(
                &self.client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(x_handle, x_words_len),
                BufferArg::from_raw_parts(sx_handle, m_rows * blocks),
                BufferArg::from_raw_parts(cached.w_packed_u32, cached.w_packed_words),
                BufferArg::from_raw_parts(cached.w_scales_f32, cached.w_scales_len),
                BufferArg::from_raw_parts(bias_handle, bias_len),
                BufferArg::from_raw_parts(meta_handle, 4),
                BufferArg::from_raw_parts(out_handle.clone(), out_elems),
            );
        }

        let bytes = self
            .client
            .read_one(out_handle)
            .map_err(|e| InferError::InvalidConfig(format!("GPU Q8 readback failed: {e}")))?;
        let floats: &[f32] = bytemuck::try_cast_slice(&bytes)
            .map_err(|e| InferError::InvalidConfig(format!("GPU Q8 cast failed: {e}")))?;
        out[..out_elems].copy_from_slice(&floats[..out_elems]);
        Ok(())
    }

    /// Execute `out [M, N] = x [M, K] @ weight [N, K]^T + bias` on `CUDA` or `Vulkan` via `CubeCL`.
    pub fn matmul_f32(
        &self,
        x: &[f32],
        m_rows: usize,
        weight: &F32MatrixView<'_>,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) -> Result<()> {
        let n_cols = weight.rows;
        let k_dim = weight.cols;
        if m_rows == 0 || n_cols == 0 || k_dim == 0 {
            return Err(InferError::ShapeMismatch(format!(
                "invalid GPU F32 GEMM dims [{m_rows}, {k_dim}] x [{n_cols}, {k_dim}]"
            )));
        }

        let cached = self.get_or_upload_f32_weight(weight);
        let x_handle = self
            .client
            .create_from_slice(bytemuck::cast_slice(&x[..m_rows * k_dim]));

        let (bias_handle, bias_len, has_bias) = match bias {
            Some(b) => (
                self.client.create_from_slice(bytemuck::cast_slice(b)),
                b.len(),
                1u32,
            ),
            None => (
                self.client
                    .create_from_slice(bytemuck::cast_slice(&[0.0f32])),
                1usize,
                0u32,
            ),
        };

        let meta = [m_rows as u32, n_cols as u32, k_dim as u32, has_bias];
        let meta_handle = self.client.create_from_slice(bytemuck::cast_slice(&meta));

        let out_elems = m_rows * n_cols;
        let out_handle = self.client.empty(out_elems * std::mem::size_of::<f32>());

        let cube_dim = CubeDim::new_2d(16, 16);
        let cube_count =
            CubeCount::Static(n_cols.div_ceil(16) as u32, m_rows.div_ceil(16) as u32, 1);

        unsafe {
            f32_gemm_kernel::launch_unchecked(
                &self.client,
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(x_handle, m_rows * k_dim),
                BufferArg::from_raw_parts(cached.w_f32, cached.w_len),
                BufferArg::from_raw_parts(bias_handle, bias_len),
                BufferArg::from_raw_parts(meta_handle, 4),
                BufferArg::from_raw_parts(out_handle.clone(), out_elems),
            );
        }

        let bytes = self
            .client
            .read_one(out_handle)
            .map_err(|e| InferError::InvalidConfig(format!("GPU F32 readback failed: {e}")))?;
        let floats: &[f32] = bytemuck::try_cast_slice(&bytes)
            .map_err(|e| InferError::InvalidConfig(format!("GPU F32 cast failed: {e}")))?;
        out[..out_elems].copy_from_slice(&floats[..out_elems]);
        Ok(())
    }

    fn get_or_upload_q8_weight(
        &self,
        weight: &Q8MatrixView<'_>,
        blocks: usize,
        k_words: usize,
    ) -> CachedQ8Handles {
        let key = (weight.q8.as_ptr() as usize, weight.out_dim, weight.in_dim);
        if let Ok(guard) = self.q8_cache.read() {
            if let Some(found) = guard.get(&key) {
                return found.clone();
            }
        }

        let w_bytes: &[u8] = bytemuck::cast_slice(weight.q8);
        let w_packed_words = weight.out_dim * k_words;
        let w_packed_u32 = self.client.create_from_slice(w_bytes);

        let scales_f32: Vec<f32> = weight.scales.iter().map(|s| s.to_f32()).collect();
        let w_scales_len = weight.out_dim * blocks;
        let w_scales_f32 = self
            .client
            .create_from_slice(bytemuck::cast_slice(&scales_f32));

        let entry = CachedQ8Handles {
            w_packed_u32,
            w_packed_words,
            w_scales_f32,
            w_scales_len,
        };
        if let Ok(mut guard) = self.q8_cache.write() {
            guard.insert(key, entry.clone());
        }
        entry
    }

    fn get_or_upload_f32_weight(&self, weight: &F32MatrixView<'_>) -> CachedF32Handle {
        let key = (weight.data.as_ptr() as usize, weight.rows, weight.cols);
        if let Ok(guard) = self.f32_cache.read() {
            if let Some(found) = guard.get(&key) {
                return found.clone();
            }
        }
        let w_len = weight.rows * weight.cols;
        let w_f32 = self
            .client
            .create_from_slice(bytemuck::cast_slice(weight.data));
        let entry = CachedF32Handle { w_f32, w_len };
        if let Ok(mut guard) = self.f32_cache.write() {
            guard.insert(key, entry.clone());
        }
        entry
    }
}

/// `CubeCL` `Separated Q8_0` GEMM compute kernel (`4x i8` packed per `u32` word, `32` elements = `8` words/block).
#[cube(launch_unchecked)]
fn q8_gemm_kernel(
    x_packed: &[u32],
    x_scales: &[f32],
    w_packed: &[u32],
    w_scales: &[f32],
    bias: &[f32],
    meta: &[u32],
    out: &mut [f32],
) {
    let n = ABSOLUTE_POS_X;
    let m = ABSOLUTE_POS_Y;
    let m_rows = meta[0];
    let n_cols = meta[1];
    let blocks = meta[2];
    let has_bias = meta[3];

    if m < m_rows && n < n_cols {
        let words_per_row = blocks * 8u32;
        let x_row_base = m * words_per_row;
        let w_row_base = n * words_per_row;
        let sx_base = m * blocks;
        let sw_base = n * blocks;

        let mut acc = 0.0f32;
        for b in 0..blocks {
            let word_off = b * 8u32;
            let mut block_dot = 0i32;

            for w_idx in 0..8u32 {
                let xw = x_packed[(x_row_base + word_off + w_idx) as usize];
                let ww = w_packed[(w_row_base + word_off + w_idx) as usize];

                let x0 = i32::cast_from(xw << 24u32) >> 24i32;
                let w0 = i32::cast_from(ww << 24u32) >> 24i32;
                let x1 = i32::cast_from(xw << 16u32) >> 24i32;
                let w1 = i32::cast_from(ww << 16u32) >> 24i32;
                let x2 = i32::cast_from(xw << 8u32) >> 24i32;
                let w2 = i32::cast_from(ww << 8u32) >> 24i32;
                let x3 = i32::cast_from(xw) >> 24i32;
                let w3 = i32::cast_from(ww) >> 24i32;

                block_dot += x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
            }

            let sx = x_scales[(sx_base + b) as usize];
            let sw = w_scales[(sw_base + b) as usize];
            acc += f32::cast_from(block_dot) * (sx * sw);
        }

        if has_bias != 0u32 {
            acc += bias[n as usize];
        }
        out[(m * n_cols + n) as usize] = acc;
    }
}

/// `CubeCL` `F32` GEMM compute kernel (`out [M, N] = x [M, K] @ w [N, K]^T + bias`).
#[cube(launch_unchecked)]
fn f32_gemm_kernel(x: &[f32], w: &[f32], bias: &[f32], meta: &[u32], out: &mut [f32]) {
    let n = ABSOLUTE_POS_X;
    let m = ABSOLUTE_POS_Y;
    let m_rows = meta[0];
    let n_cols = meta[1];
    let k_dim = meta[2];
    let has_bias = meta[3];

    if m < m_rows && n < n_cols {
        let x_base = m * k_dim;
        let w_base = n * k_dim;
        let mut acc = 0.0f32;
        for k in 0..k_dim {
            acc += x[(x_base + k) as usize] * w[(w_base + k) as usize];
        }
        if has_bias != 0u32 {
            acc += bias[n as usize];
        }
        out[(m * n_cols + n) as usize] = acc;
    }
}
