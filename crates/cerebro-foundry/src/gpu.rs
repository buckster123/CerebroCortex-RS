//! `cubek-matmul` (`=0.4.0-pre.4`) Transposed GPU GEMM Engine & Non-Aliasing Ping-Pong
//! `Muon` Workspace (`CHARTER.md` `D24`, `RFC-KLM-02` §1–§2, `MSG-047` §3).
//!
//! - Uses `CubeGpuContext::global()?.client()` from `cerebro-infer`.
//! - Defaults Foundry GPU training buffers to **`F32`** on `Vulkan/WGPU` (`Radeon 840M` UMA,
//!   avoiding WGSL `bf16` shader capability gaps, `MSG-047` §3) and `F32` (with optional `BF16`) on `CUDA`.
//! - Enforces strict non-aliasing between `lhs`, `rhs`, and `out` handles via pre-allocated
//!   ping-pong workspace handles (`x0`, `x1`, `gram_a`, `gram_a2`, `gram_b`).

use cerebro_infer::{gpu::cubecl_backend::CubeGpuContext, GpuBackendKind, InferError};
use cubecl::{
    ir::{ElemType, FloatKind},
    prelude::*,
    std::tensor::TensorHandle,
    zspace::Shape,
};
use cubecl_runtime::server::Handle;
use cubek_matmul::{Matmul, MatmulStrategy, PlainTensor, StoredTensor};

use crate::optim::MUON_NS_COEFFS;

/// Foundry GPU training element precision (`MSG-047` §3: `F32` default on `Vulkan/WGPU`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoundryGpuDtype {
    F32,
    Bf16,
}

impl FoundryGpuDtype {
    #[inline]
    pub fn default_for_backend(kind: GpuBackendKind) -> Self {
        match kind {
            // `MSG-047` §3: Always default `Vulkan/WGPU` (`Radeon 840M` UMA) to `F32`.
            GpuBackendKind::Vulkan => Self::F32,
            // Default `CUDA` master/GEMM buffers to `F32` unless caller explicitly selects `Bf16`.
            GpuBackendKind::CudaDiscrete | GpuBackendKind::CudaUnified => Self::F32,
        }
    }

    #[inline]
    pub fn elem_type(self) -> ElemType {
        match self {
            Self::F32 => ElemType::Float(FloatKind::F32),
            Self::Bf16 => ElemType::Float(FloatKind::BF16),
        }
    }
}

/// Hardware `cubek-matmul` execution wrapper over `CubeGpuContext::global()`.
#[derive(Clone)]
pub struct GpuMatmulEngine {
    matmul: Matmul,
    dtype: FoundryGpuDtype,
}

impl GpuMatmulEngine {
    pub fn try_global() -> Option<Self> {
        let ctx = CubeGpuContext::global()?;
        let dtype = FoundryGpuDtype::default_for_backend(ctx.backend_kind());
        Some(Self {
            matmul: Matmul::new(MatmulStrategy::Heuristic),
            dtype,
        })
    }

    #[inline]
    pub fn dtype(&self) -> FoundryGpuDtype {
        self.dtype
    }

    /// Execute `C [M, K] = beta * C [M, K] + A [M, N] @ B [N, K]` on GPU via `cubek-matmul`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nn_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
        beta: f32,
        c: &mut [f32],
    ) -> Result<(), InferError> {
        self.run_host_gemm(a, [m, n], false, b, [n, k], false, m, k, beta, c)
    }

    /// Execute `C [M, N] = beta * C [M, N] + A [M, K] @ B [N, K]^T` on GPU via `PlainTensor::transposed()`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_nt_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
        beta: f32,
        c: &mut [f32],
    ) -> Result<(), InferError> {
        self.run_host_gemm(a, [m, k], false, b, [n, k], true, m, n, beta, c)
    }

    /// Execute `C [N, K] = beta * C [N, K] + A [M, N]^T @ B [M, K]` on GPU via `PlainTensor::transposed()`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tn_f32(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        n: usize,
        k: usize,
        beta: f32,
        c: &mut [f32],
    ) -> Result<(), InferError> {
        self.run_host_gemm(a, [m, n], true, b, [m, k], false, n, k, beta, c)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_host_gemm(
        &self,
        a: &[f32],
        a_shape: [usize; 2],
        trans_a: bool,
        b: &[f32],
        b_shape: [usize; 2],
        trans_b: bool,
        out_rows: usize,
        out_cols: usize,
        beta: f32,
        c: &mut [f32],
    ) -> Result<(), InferError> {
        assert_eq!(a.len(), a_shape[0] * a_shape[1]);
        assert_eq!(b.len(), b_shape[0] * b_shape[1]);
        assert_eq!(c.len(), out_rows * out_cols);
        if out_rows == 0 || out_cols == 0 || a.is_empty() || b.is_empty() {
            if beta == 0.0 {
                c.fill(0.0);
            } else if (beta - 1.0).abs() > 1e-12 {
                for v in c.iter_mut() {
                    *v *= beta;
                }
            }
            return Ok(());
        }

        let ctx = CubeGpuContext::global()
            .ok_or_else(|| InferError::InvalidConfig("no hardware GPU context active".into()))?;
        let client = ctx.client();
        let elem = ElemType::Float(FloatKind::F32);

        let a_handle = client.create_from_slice(bytemuck::cast_slice(a));
        let b_handle = client.create_from_slice(bytemuck::cast_slice(b));
        let out_elems = out_rows * out_cols;
        let out_handle = client.empty(out_elems * core::mem::size_of::<f32>());

        let mut lhs_plain = PlainTensor::from_handle(TensorHandle::new_contiguous(
            Shape::from(a_shape),
            a_handle,
            elem,
        ));
        if trans_a {
            lhs_plain = lhs_plain.transposed();
        }
        let mut rhs_plain = PlainTensor::from_handle(TensorHandle::new_contiguous(
            Shape::from(b_shape),
            b_handle,
            elem,
        ));
        if trans_b {
            rhs_plain = rhs_plain.transposed();
        }
        let out_plain = PlainTensor::from_handle(TensorHandle::new_contiguous(
            Shape::from([out_rows, out_cols]),
            out_handle.clone(),
            elem,
        ));

        self.matmul
            .execute(
                client,
                StoredTensor::plain(lhs_plain),
                StoredTensor::plain(rhs_plain),
                out_plain,
            )
            .map_err(|e| InferError::InvalidConfig(format!("cubek-matmul execute failed: {e}")))?;

        let bytes = client
            .read_one(out_handle)
            .map_err(|e| InferError::InvalidConfig(format!("GPU GEMM readback failed: {e}")))?;
        let prod: &[f32] = bytemuck::try_cast_slice(&bytes)
            .map_err(|e| InferError::InvalidConfig(format!("GPU GEMM cast failed: {e}")))?;

        if beta == 0.0 {
            c.copy_from_slice(&prod[..out_elems]);
        } else if (beta - 1.0).abs() <= 1e-12 {
            for i in 0..out_elems {
                c[i] += prod[i];
            }
        } else {
            for i in 0..out_elems {
                c[i] = beta * c[i] + prod[i];
            }
        }
        Ok(())
    }
}

/// Persistent non-aliasing ping-pong GPU device workspace (`x0`, `x1`, `gram_a`, `gram_a2`, `gram_b`)
/// for 5-step quintic Newton–Schulz `Muon` orthogonalization (`MSG-047` §3: `0` per-step device allocs,
/// `0` `out` aliasing `lhs`/`rhs`!).
pub struct GpuMuonWorkspace {
    max_elems: usize,
    max_short: usize,
    x0: Handle,
    x1: Handle,
    gram_a: Handle,
    gram_a2: Handle,
    gram_b: Handle,
    coeffs_meta: Handle,
}

impl GpuMuonWorkspace {
    pub fn try_new(max_rows: usize, max_cols: usize) -> Option<Self> {
        let ctx = CubeGpuContext::global()?;
        let client = ctx.client();
        let max_elems = (max_rows * max_cols).max(16);
        let max_short = max_rows.min(max_cols).max(4);
        let gram_bytes = max_short * max_short * core::mem::size_of::<f32>();
        let mat_bytes = max_elems * core::mem::size_of::<f32>();

        let (a, b, c) = MUON_NS_COEFFS;
        let coeffs_meta = client.create_from_slice(bytemuck::cast_slice(&[a, b, c]));

        Some(Self {
            max_elems,
            max_short,
            x0: client.empty(mat_bytes),
            x1: client.empty(mat_bytes),
            gram_a: client.empty(gram_bytes),
            gram_a2: client.empty(gram_bytes),
            gram_b: client.empty(gram_bytes),
            coeffs_meta,
        })
    }

    /// Execute all `ns_steps` (default `5`) quintic Newton–Schulz iterations 100% on GPU
    /// across non-aliasing ping-pong `Handle`s (`x0 <-> x1`, `gram_a -> gram_a2 -> gram_b`).
    pub fn orthogonalize_f32(
        &mut self,
        engine: &GpuMatmulEngine,
        g_in: &[f32],
        rows: usize,
        cols: usize,
        ns_steps: usize,
        out: &mut [f32],
    ) -> Result<(), InferError> {
        let elems = rows * cols;
        let short = rows.min(cols);
        let gram_elems = short * short;
        assert_eq!(g_in.len(), elems);
        assert_eq!(out.len(), elems);

        let ctx = CubeGpuContext::global()
            .ok_or_else(|| InferError::InvalidConfig("no hardware GPU context active".into()))?;
        let client = ctx.client();

        if elems > self.max_elems || short > self.max_short {
            self.max_elems = self.max_elems.max(elems);
            self.max_short = self.max_short.max(short);
            let mat_bytes = self.max_elems * core::mem::size_of::<f32>();
            let gram_bytes = self.max_short * self.max_short * core::mem::size_of::<f32>();
            self.x0 = client.empty(mat_bytes);
            self.x1 = client.empty(mat_bytes);
            self.gram_a = client.empty(gram_bytes);
            self.gram_a2 = client.empty(gram_bytes);
            self.gram_b = client.empty(gram_bytes);
        }

        // Frobenius pre-normalization `X_0 = G / (||G||_F + 1e-7)` (`MSG-047` §2).
        let mut frob_sq = 0.0f64;
        for &v in g_in {
            let vf = v as f64;
            frob_sq += vf * vf;
        }
        let inv_frob = (1.0 / (frob_sq.sqrt() + 1e-7)) as f32;
        let x0_host: Vec<f32> = g_in.iter().map(|&v| v * inv_frob).collect();
        self.x0 = client.create_from_slice(bytemuck::cast_slice(&x0_host));

        let elem = ElemType::Float(FloatKind::F32);
        let bind_2d = |h: &Handle, r: usize, c: usize| -> PlainTensor {
            PlainTensor::from_handle(TensorHandle::new_contiguous(
                Shape::from([r, c]),
                h.clone(),
                elem,
            ))
        };

        for step in 0..ns_steps {
            let (x_cur_h, x_next_h) = if step % 2 == 0 {
                (&self.x0, &self.x1)
            } else {
                (&self.x1, &self.x0)
            };

            let x_cur = bind_2d(x_cur_h, rows, cols);
            let x_next = bind_2d(x_next_h, rows, cols);
            let gram_a_out = bind_2d(&self.gram_a, short, short);

            if rows <= cols {
                // `gram_a = x_cur @ x_cur^T` (`out = gram_a` != `x_cur`)
                engine
                    .matmul
                    .execute(
                        client,
                        StoredTensor::plain(x_cur.clone()),
                        StoredTensor::plain(x_cur.transposed()),
                        gram_a_out,
                    )
                    .map_err(|e| InferError::InvalidConfig(format!("GPU Muon A=XX^T: {e}")))?;
            } else {
                // `gram_a = x_cur^T @ x_cur` (`out = gram_a` != `x_cur`)
                engine
                    .matmul
                    .execute(
                        client,
                        StoredTensor::plain(x_cur.transposed()),
                        StoredTensor::plain(x_cur.clone()),
                        gram_a_out,
                    )
                    .map_err(|e| InferError::InvalidConfig(format!("GPU Muon A=X^TX: {e}")))?;
            }

            // `gram_a2 = gram_a @ gram_a` (`out = gram_a2` != `gram_a`)
            let ga = bind_2d(&self.gram_a, short, short);
            let ga2 = bind_2d(&self.gram_a2, short, short);
            engine
                .matmul
                .execute(
                    client,
                    StoredTensor::plain(ga.clone()),
                    StoredTensor::plain(ga),
                    ga2,
                )
                .map_err(|e| InferError::InvalidConfig(format!("GPU Muon A^2: {e}")))?;

            // `gram_b = b * gram_a + c * gram_a2` (`out = gram_b` != `gram_a`, `gram_a2`)
            launch_gram_poly(
                client,
                &self.gram_a,
                &self.gram_a2,
                &self.coeffs_meta,
                &self.gram_b,
                gram_elems,
            );

            // `x_next = gram_b @ x_cur` (or `x_cur @ gram_b`), then `x_next += a * x_cur`
            // (`out = x_next` != `x_cur`, `gram_b`!)
            let gb = bind_2d(&self.gram_b, short, short);
            if rows <= cols {
                engine
                    .matmul
                    .execute(
                        client,
                        StoredTensor::plain(gb),
                        StoredTensor::plain(x_cur),
                        x_next,
                    )
                    .map_err(|e| InferError::InvalidConfig(format!("GPU Muon B@X: {e}")))?;
            } else {
                engine
                    .matmul
                    .execute(
                        client,
                        StoredTensor::plain(x_cur),
                        StoredTensor::plain(gb),
                        x_next,
                    )
                    .map_err(|e| InferError::InvalidConfig(format!("GPU Muon X@B: {e}")))?;
            }

            launch_axpy_in_place(client, x_cur_h, &self.coeffs_meta, x_next_h, elems);
        }

        let final_h = if ns_steps % 2 == 1 {
            self.x1.clone()
        } else {
            self.x0.clone()
        };
        let bytes = client
            .read_one(final_h)
            .map_err(|e| InferError::InvalidConfig(format!("GPU Muon readback: {e}")))?;
        let floats: &[f32] = bytemuck::try_cast_slice(&bytes)
            .map_err(|e| InferError::InvalidConfig(format!("GPU Muon cast: {e}")))?;
        out.copy_from_slice(&floats[..elems]);
        Ok(())
    }
}

fn launch_gram_poly(
    client: &Client,
    gram_a: &Handle,
    gram_a2: &Handle,
    coeffs: &Handle,
    gram_b: &Handle,
    len: usize,
) {
    let cube_dim = CubeDim::new_1d(64);
    let cube_count = CubeCount::Static(len.div_ceil(64) as u32, 1, 1);
    let len_h = client.create_from_slice(bytemuck::cast_slice(&[len as u32]));
    unsafe {
        gram_poly_f32_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(gram_a.clone(), len),
            BufferArg::from_raw_parts(gram_a2.clone(), len),
            BufferArg::from_raw_parts(coeffs.clone(), 3),
            BufferArg::from_raw_parts(len_h, 1),
            BufferArg::from_raw_parts(gram_b.clone(), len),
        );
    }
}

fn launch_axpy_in_place(
    client: &Client,
    x_cur: &Handle,
    coeffs: &Handle,
    x_next: &Handle,
    len: usize,
) {
    let cube_dim = CubeDim::new_1d(64);
    let cube_count = CubeCount::Static(len.div_ceil(64) as u32, 1, 1);
    let len_h = client.create_from_slice(bytemuck::cast_slice(&[len as u32]));
    unsafe {
        axpy_a_f32_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(x_cur.clone(), len),
            BufferArg::from_raw_parts(coeffs.clone(), 3),
            BufferArg::from_raw_parts(len_h, 1),
            BufferArg::from_raw_parts(x_next.clone(), len),
        );
    }
}

#[cube(launch_unchecked)]
fn gram_poly_f32_kernel(a: &[f32], a2: &[f32], coeffs: &[f32], meta: &[u32], out: &mut [f32]) {
    let idx = ABSOLUTE_POS_X;
    if idx < meta[0] {
        let i = idx as usize;
        out[i] = coeffs[1] * a[i] + coeffs[2] * a2[i];
    }
}

#[cube(launch_unchecked)]
fn axpy_a_f32_kernel(x_cur: &[f32], coeffs: &[f32], meta: &[u32], x_next: &mut [f32]) {
    let idx = ABSOLUTE_POS_X;
    if idx < meta[0] {
        let i = idx as usize;
        x_next[i] += coeffs[0] * x_cur[i];
    }
}
