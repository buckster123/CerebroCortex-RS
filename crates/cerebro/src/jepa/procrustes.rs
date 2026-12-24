//! Pure-Rust Closed-Form Stiefel Orthogonal Procrustes Bridge (`CHARTER.md` `D19`, `Slice P0`).
//!
//! Replaces small-sample unconstrained SGD in cross-modal hub docking (`vision_bridge_v1`,
//! plus future `tier_bridge_384_768_v1`, `audio_bridge_v1`, `soma_bridge_v1`) with an exact
//! closed-form orthonormal Stiefel projection ($Q Q^\top = I_{d_{\text{out}}}$ when
//! $d_{\text{out}} \le d_{\text{in}}$, or $Q^\top Q = I_{d_{\text{in}}}$ when
//! $d_{\text{out}} > d_{\text{in}}$), grounded on Balestriero & LeCun (`arXiv:2610.39302`
//! Proposition 2, §5.1, Table 10):
//! - Zero external BLAS/LAPACK dependencies (`D7`): ~150-LOC column-major `f64` One-Sided
//!   Jacobi Thin SVD with Modified Gram-Schmidt nullspace completion.
//! - Bidirectional projection (`Modality -> Hub` via $Q$ and `Hub -> Modality` via $Q^\top$)
//!   from a single orthonormal matrix + persisted modality cone means $(\mu_{\text{in}}, \mu_{\text{out}})$.
//! - Zero SQLite DDL (`CJEP` `arch_version = 4` reusing the locked 32-byte header).

use anyhow::{bail, ensure, Result};

use super::codec::{decode_cjep, encode_cjep};

pub const ARCH_VERSION_STIEFEL_BRIDGE: u32 = 4;
pub const STIEFEL_FLAG_CENTERED: u32 = 1 << 0;
pub const STIEFEL_FLAG_SINKHORN_REFINED: u32 = 1 << 1;

pub const DEFAULT_PROCRUSTES_RIDGE: f64 = 1e-4;
pub const DEFAULT_JACOBI_MAX_SWEEPS: usize = 14;
pub const DEFAULT_JACOBI_TOL: f64 = 1e-9;

/// Orthonormal Stiefel cross-modal bridge persisted as `CJEP` `arch_version = 4`.
#[derive(Debug, Clone, PartialEq)]
pub struct StiefelBridge {
    /// Hub dimension $d_{\text{out}}$ (e.g., `384` or `768`), stored in `CJEP.embed_dim`.
    pub out_dim: usize,
    /// Modality dimension $d_{\text{in}}$ (e.g., `512`, `1536`, `256`, `384`), stored in `CJEP.hidden_dim`.
    pub in_dim: usize,
    /// Bitmask of `STIEFEL_FLAG_*`, stored in `CJEP.num_heads`.
    pub flags: u32,
    /// Cross-validated held-out cosine alignment $c \in [-1, 1]$, stored in `CJEP.cond_dim` (`f32::to_bits`).
    pub heldout_cosine: f32,
    /// Row-major orthonormal matrix $Q \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$.
    pub q_matrix: Vec<f32>,
    /// Uncentered modality cone mean $\mu_{\text{in}} \in \mathbb{R}^{d_{\text{in}}}$.
    pub mean_in: Vec<f32>,
    /// Uncentered hub cone mean $\mu_{\text{out}} \in \mathbb{R}^{d_{\text{out}}}$.
    pub mean_out: Vec<f32>,
}

/// Result of column-major tall One-Sided Jacobi Thin SVD $A = U \operatorname{diag}(s) V^\top$
/// for $A \in \mathbb{R}^{m \times r}$ with $m \ge r$.
#[derive(Debug, Clone)]
pub struct ThinSvdResult {
    pub u_col_major: Vec<f64>,
    pub s: Vec<f64>,
    pub v_col_major: Vec<f64>,
    pub m_rows: usize,
    pub r_cols: usize,
    pub sweeps: usize,
}

impl StiefelBridge {
    #[inline]
    pub fn is_centered(&self) -> bool {
        (self.flags & STIEFEL_FLAG_CENTERED) != 0
    }

    #[inline]
    pub fn is_sinkhorn_refined(&self) -> bool {
        (self.flags & STIEFEL_FLAG_SINKHORN_REFINED) != 0
    }

    /// Analytical caption-decoder noise $\sigma = \sqrt{\max(c, 0.05)^{-2} - 1}$ (`arXiv:2610.39302` §5.1).
    #[inline]
    pub fn matched_decoder_sigma(&self) -> f32 {
        let c = sanitize_cosine(self.heldout_cosine).clamp(0.05, 1.0);
        ((1.0 / (c * c)) - 1.0).max(0.0).sqrt()
    }

    /// Forward projection `Modality -> Hub`:
    /// $\hat{y}(x) = \operatorname{L2Norm}(Q (x - \mu_{\text{in}}) + \mu_{\text{out}})$.
    pub fn project_to_hub(&self, x_mod: &[f32]) -> Vec<f32> {
        assert_eq!(x_mod.len(), self.in_dim);
        let centered = self.is_centered();
        let mut out = vec![0.0f32; self.out_dim];
        if centered {
            let mut x_shift = vec![0.0f32; self.in_dim];
            for c in 0..self.in_dim {
                x_shift[c] = x_mod[c] - self.mean_in[c];
            }
            for (o, dst) in out.iter_mut().enumerate() {
                let row = &self.q_matrix[o * self.in_dim..(o + 1) * self.in_dim];
                let mut sum = self.mean_out[o];
                for (&qv, &xv) in row.iter().zip(x_shift.iter()) {
                    sum += qv * xv;
                }
                *dst = sum;
            }
        } else {
            for (o, dst) in out.iter_mut().enumerate() {
                let row = &self.q_matrix[o * self.in_dim..(o + 1) * self.in_dim];
                let mut sum = 0.0f32;
                for (&qv, &xv) in row.iter().zip(x_mod.iter()) {
                    sum += qv * xv;
                }
                *dst = sum;
            }
        }
        l2_normalize_in_place(&mut out);
        out
    }

    /// Inverse projection `Hub -> Modality`:
    /// $\hat{x}(y) = \operatorname{L2Norm}(Q^\top (y - \mu_{\text{out}}) + \mu_{\text{in}})$.
    pub fn project_from_hub(&self, y_hub: &[f32]) -> Vec<f32> {
        assert_eq!(y_hub.len(), self.out_dim);
        let centered = self.is_centered();
        let mut out = if centered {
            self.mean_in.clone()
        } else {
            vec![0.0f32; self.in_dim]
        };
        for (o, &yv) in y_hub.iter().enumerate() {
            let y_shift = if centered { yv - self.mean_out[o] } else { yv };
            let row = &self.q_matrix[o * self.in_dim..(o + 1) * self.in_dim];
            for (dst, &qv) in out.iter_mut().zip(row.iter()) {
                *dst += qv * y_shift;
            }
        }
        l2_normalize_in_place(&mut out);
        out
    }

    /// Orthonormality residual $\|Q Q^\top - I_{d_{\text{out}}}\|_F$ (when $d_{\text{out}} \le d_{\text{in}}$)
    /// or $\|Q^\top Q - I_{d_{\text{in}}}\|_F$ (when $d_{\text{out}} > d_{\text{in}}$).
    pub fn orthogonality_frobenius_error(&self) -> f32 {
        let mut sq_err = 0.0f64;
        if self.out_dim <= self.in_dim {
            for r0 in 0..self.out_dim {
                let row0 = &self.q_matrix[r0 * self.in_dim..(r0 + 1) * self.in_dim];
                for r1 in 0..self.out_dim {
                    let row1 = &self.q_matrix[r1 * self.in_dim..(r1 + 1) * self.in_dim];
                    let dot: f64 = row0
                        .iter()
                        .zip(row1.iter())
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum();
                    let target = if r0 == r1 { 1.0 } else { 0.0 };
                    let diff = dot - target;
                    sq_err += diff * diff;
                }
            }
        } else {
            for c0 in 0..self.in_dim {
                for c1 in 0..self.in_dim {
                    let mut dot = 0.0f64;
                    for r in 0..self.out_dim {
                        let a = self.q_matrix[r * self.in_dim + c0] as f64;
                        let b = self.q_matrix[r * self.in_dim + c1] as f64;
                        dot += a * b;
                    }
                    let target = if c0 == c1 { 1.0 } else { 0.0 };
                    let diff = dot - target;
                    sq_err += diff * diff;
                }
            }
        }
        sq_err.sqrt() as f32
    }

    /// Serialize into the locked 32-byte `CJEP` format (`arch_version = 4`, `MSG-026` §2).
    pub fn to_cjep_bytes(&self) -> Vec<u8> {
        let q_len = self.out_dim * self.in_dim;
        assert_eq!(self.q_matrix.len(), q_len);
        let params = if self.is_centered() {
            assert_eq!(self.mean_in.len(), self.in_dim);
            assert_eq!(self.mean_out.len(), self.out_dim);
            let mut buf = Vec::with_capacity(q_len + self.in_dim + self.out_dim);
            buf.extend_from_slice(&self.q_matrix);
            buf.extend_from_slice(&self.mean_in);
            buf.extend_from_slice(&self.mean_out);
            buf
        } else {
            self.q_matrix.clone()
        };
        let cos_bits = sanitize_cosine(self.heldout_cosine).to_bits();
        encode_cjep(
            ARCH_VERSION_STIEFEL_BRIDGE,
            self.out_dim as u32,
            self.in_dim as u32,
            self.flags,
            cos_bits,
            &params,
        )
    }

    /// Decode and validate a `CJEP` `arch_version = 4` `StiefelBridge` blob.
    pub fn from_cjep_bytes(bytes: &[u8]) -> Result<Self> {
        let p = decode_cjep(bytes)?;
        if p.arch_version != ARCH_VERSION_STIEFEL_BRIDGE {
            bail!(
                "unsupported StiefelBridge arch_version {} (expected {})",
                p.arch_version,
                ARCH_VERSION_STIEFEL_BRIDGE
            );
        }
        let out_dim = p.embed_dim as usize;
        let in_dim = p.hidden_dim as usize;
        ensure!(out_dim > 0 && in_dim > 0, "zero StiefelBridge dimensions");
        let flags = p.num_heads;
        let centered = (flags & STIEFEL_FLAG_CENTERED) != 0;
        let q_len = out_dim
            .checked_mul(in_dim)
            .ok_or_else(|| anyhow::anyhow!("StiefelBridge q_len overflow"))?;
        let expected = if centered {
            q_len + in_dim + out_dim
        } else {
            q_len
        };
        ensure!(
            p.params.len() == expected,
            "StiefelBridge CJEP param count {} != expected {}",
            p.params.len(),
            expected
        );

        let q_matrix = p.params[0..q_len].to_vec();
        let (mean_in, mean_out) = if centered {
            let mi = p.params[q_len..q_len + in_dim].to_vec();
            let mo = p.params[q_len + in_dim..q_len + in_dim + out_dim].to_vec();
            (mi, mo)
        } else {
            (vec![0.0f32; in_dim], vec![0.0f32; out_dim])
        };
        let heldout_cosine = sanitize_cosine(f32::from_bits(p.cond_dim));

        Ok(Self {
            out_dim,
            in_dim,
            flags,
            heldout_cosine,
            q_matrix,
            mean_in,
            mean_out,
        })
    }
}

/// Column-major One-Sided Jacobi Thin SVD for tall-or-square matrices $A \in \mathbb{R}^{m \times r}$ ($m \ge r$).
///
/// Orthogonalizes the $r$ columns in `f64` with Rutishauser's cancellation-free Givens angle,
/// sorts singular values descending, and completes any rank-deficient columns ($s_k < 10^{-12}$)
/// via deterministic standard-basis Modified Gram-Schmidt so $U^\top U = I_r$ and $V^\top V = I_r$
/// hold to machine precision even on rank-deficient or zero matrices.
pub fn jacobi_thin_svd_tall(m_rows: usize, r_cols: usize, a_col_major: &[f64]) -> ThinSvdResult {
    assert!(
        m_rows >= r_cols && r_cols > 0,
        "jacobi_thin_svd_tall requires m_rows ({m_rows}) >= r_cols ({r_cols}) > 0"
    );
    assert_eq!(a_col_major.len(), m_rows * r_cols);

    let mut w = a_col_major.to_vec();
    let mut v = vec![0.0f64; r_cols * r_cols];
    for k in 0..r_cols {
        v[k * r_cols + k] = 1.0;
    }

    let mut sweeps_done = 0usize;
    if r_cols > 1 {
        for sweep in 0..DEFAULT_JACOBI_MAX_SWEEPS {
            let mut max_off_cos = 0.0f64;
            for p in 0..r_cols {
                for q in (p + 1)..r_cols {
                    let (a_pp, a_qq, a_pq) = {
                        let col_p = &w[p * m_rows..(p + 1) * m_rows];
                        let col_q = &w[q * m_rows..(q + 1) * m_rows];
                        let mut pp = 0.0f64;
                        let mut qq = 0.0f64;
                        let mut pq = 0.0f64;
                        for i in 0..m_rows {
                            let wp = col_p[i];
                            let wq = col_q[i];
                            pp += wp * wp;
                            qq += wq * wq;
                            pq += wp * wq;
                        }
                        (pp, qq, pq)
                    };

                    if a_pp <= 1e-30 || a_qq <= 1e-30 {
                        continue;
                    }
                    let denom = (a_pp * a_qq).sqrt();
                    let off_cos = a_pq.abs() / denom;
                    if off_cos > max_off_cos {
                        max_off_cos = off_cos;
                    }
                    if off_cos <= DEFAULT_JACOBI_TOL {
                        continue;
                    }

                    // Rutishauser small-angle Givens root zeroing `(w_p')^T (w_q') = 0`
                    // under `col_p' = c * col_p - s * col_q`, `col_q' = s * col_p + c * col_q`.
                    let tau = (a_qq - a_pp) / (2.0 * a_pq);
                    let sign_tau = if tau >= 0.0 { 1.0 } else { -1.0 };
                    let t = sign_tau / (tau.abs() + (1.0 + tau * tau).sqrt());
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;

                    let (left_w, right_w) = w.split_at_mut(q * m_rows);
                    let col_p = &mut left_w[p * m_rows..(p + 1) * m_rows];
                    let col_q = &mut right_w[0..m_rows];
                    for i in 0..m_rows {
                        let wp = col_p[i];
                        let wq = col_q[i];
                        col_p[i] = c * wp - s * wq;
                        col_q[i] = s * wp + c * wq;
                    }

                    let (left_v, right_v) = v.split_at_mut(q * r_cols);
                    let v_p = &mut left_v[p * r_cols..(p + 1) * r_cols];
                    let v_q = &mut right_v[0..r_cols];
                    for i in 0..r_cols {
                        let vp = v_p[i];
                        let vq = v_q[i];
                        v_p[i] = c * vp - s * vq;
                        v_q[i] = s * vp + c * vq;
                    }
                }
            }
            sweeps_done = sweep + 1;
            if max_off_cos <= DEFAULT_JACOBI_TOL {
                break;
            }
        }
    } else {
        sweeps_done = 1;
    }

    // Compute singular values and sort columns descending so non-null directions come first
    // (Matryoshka spectral ordering + clean MGS completion for nullspace tail columns).
    let mut order: Vec<(usize, f64)> = (0..r_cols)
        .map(|k| {
            let col = &w[k * m_rows..(k + 1) * m_rows];
            let norm = col.iter().map(|&x| x * x).sum::<f64>().sqrt();
            (k, norm)
        })
        .collect();
    order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut u_col_major = vec![0.0f64; m_rows * r_cols];
    let mut v_sorted = vec![0.0f64; r_cols * r_cols];
    let mut s_vals = vec![0.0f64; r_cols];
    let mut basis_cursor = 0usize;

    for (new_k, &(old_k, sigma)) in order.iter().enumerate() {
        s_vals[new_k] = sigma;
        v_sorted[new_k * r_cols..(new_k + 1) * r_cols]
            .copy_from_slice(&v[old_k * r_cols..(old_k + 1) * r_cols]);

        if sigma >= 1e-12 {
            let inv_s = 1.0 / sigma;
            let src = &w[old_k * m_rows..(old_k + 1) * m_rows];
            let dst_start = new_k * m_rows;
            for i in 0..m_rows {
                u_col_major[dst_start + i] = src[i] * inv_s;
            }
            // Modified Gram-Schmidt polish against preceding columns `0..new_k`.
            if mgs_orthogonalize_column(&mut u_col_major, m_rows, new_k) {
                continue;
            }
        }

        // Nullspace completion: pick first standard basis vector `e_idx` linearly independent
        // of `u_0..u_{new_k - 1}`.
        complete_orthonormal_column(&mut u_col_major, m_rows, new_k, &mut basis_cursor);
    }

    let mut v_basis_cursor = 0usize;
    for k in 0..r_cols {
        if !mgs_orthogonalize_column(&mut v_sorted, r_cols, k) {
            complete_orthonormal_column(&mut v_sorted, r_cols, k, &mut v_basis_cursor);
        }
    }

    ThinSvdResult {
        u_col_major,
        s: s_vals,
        v_col_major: v_sorted,
        m_rows,
        r_cols,
        sweeps: sweeps_done,
    }
}

/// Solve $\arg\max_Q \operatorname{tr}(Q \Sigma^\top)$ on the Stiefel manifold given row-major
/// cross-covariance $\Sigma \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ (`MSG-026` §1).
///
/// - When $d_{\text{out}} \le d_{\text{in}}$: factors $M = \Sigma^\top \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}} = U S V^\top$
///   and emits row-major $Q^* = V U^\top \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ ($Q^* (Q^*)^\top = I_{d_{\text{out}}}$).
/// - When $d_{\text{out}} > d_{\text{in}}$: factors $M = \Sigma \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}} = U S V^\top$
///   and emits row-major $Q^* = U V^\top \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ ($(Q^*)^\top Q^* = I_{d_{\text{in}}}$).
pub fn solve_stiefel_from_covariance(
    out_dim: usize,
    in_dim: usize,
    sigma_row_major: &[f64],
    ridge: f64,
) -> (Vec<f32>, usize) {
    assert!(out_dim > 0 && in_dim > 0);
    assert_eq!(sigma_row_major.len(), out_dim * in_dim);

    let mut q_out = vec![0.0f32; out_dim * in_dim];
    if out_dim <= in_dim {
        // Tall matrix M = Sigma^T of shape [m_rows = in_dim, r_cols = out_dim] in column-major:
        // col `o` (0..out_dim), row `c` (0..in_dim) is `Sigma[o, c]`.
        let m_rows = in_dim;
        let r_cols = out_dim;
        let mut m_col_major = vec![0.0f64; m_rows * r_cols];
        for o in 0..r_cols {
            let src_row = &sigma_row_major[o * in_dim..(o + 1) * in_dim];
            let dst_col = &mut m_col_major[o * m_rows..(o + 1) * m_rows];
            dst_col.copy_from_slice(src_row);
            if ridge > 0.0 {
                dst_col[o] += ridge;
            }
        }
        let svd = jacobi_thin_svd_tall(m_rows, r_cols, &m_col_major);
        // Q* = V * U^T of shape [out_dim, in_dim]:
        // Q*[o, c] = sum_{k=0..r_cols} V[o, k] * U[c, k].
        for k in 0..r_cols {
            let v_col = &svd.v_col_major[k * r_cols..(k + 1) * r_cols];
            let u_col = &svd.u_col_major[k * m_rows..(k + 1) * m_rows];
            for o in 0..out_dim {
                let vo = v_col[o];
                let q_row = &mut q_out[o * in_dim..(o + 1) * in_dim];
                for c in 0..in_dim {
                    q_row[c] += (vo * u_col[c]) as f32;
                }
            }
        }
        (q_out, svd.sweeps)
    } else {
        // Tall matrix M = Sigma of shape [m_rows = out_dim, r_cols = in_dim] in column-major:
        // col `c` (0..in_dim), row `o` (0..out_dim) is `Sigma[o, c]`.
        let m_rows = out_dim;
        let r_cols = in_dim;
        let mut m_col_major = vec![0.0f64; m_rows * r_cols];
        for o in 0..out_dim {
            for c in 0..in_dim {
                m_col_major[c * m_rows + o] = sigma_row_major[o * in_dim + c];
            }
        }
        if ridge > 0.0 {
            for c in 0..r_cols {
                m_col_major[c * m_rows + c] += ridge;
            }
        }
        let svd = jacobi_thin_svd_tall(m_rows, r_cols, &m_col_major);
        // Q* = U * V^T of shape [out_dim, in_dim]:
        // Q*[o, c] = sum_{k=0..r_cols} U[o, k] * V[c, k].
        for k in 0..r_cols {
            let u_col = &svd.u_col_major[k * m_rows..(k + 1) * m_rows];
            let v_col = &svd.v_col_major[k * r_cols..(k + 1) * r_cols];
            for o in 0..out_dim {
                let uo = u_col[o];
                let q_row = &mut q_out[o * in_dim..(o + 1) * in_dim];
                for c in 0..in_dim {
                    q_row[c] += (uo * v_col[c]) as f32;
                }
            }
        }
        (q_out, svd.sweeps)
    }
}

/// Compute coordinate-wise mean over all valid `dim`-length finite vectors in `cloud`.
pub fn compute_modality_mean(cloud: &[Vec<f32>], dim: usize) -> Vec<f32> {
    let mut sum = vec![0.0f64; dim];
    let mut count = 0usize;
    for v in cloud {
        if v.len() == dim && v.iter().all(|x| x.is_finite()) {
            for (dst, &x) in sum.iter_mut().zip(v.iter()) {
                *dst += x as f64;
            }
            count += 1;
        }
    }
    if count == 0 {
        return vec![0.0f32; dim];
    }
    let inv = 1.0 / (count as f64);
    sum.into_iter().map(|s| (s * inv) as f32).collect()
}

/// Subtract `mean` and normalize to unit L2 length (falling back cleanly if `v == mean`).
pub fn center_and_unit_norm(v: &[f32], mean: &[f32]) -> Vec<f32> {
    debug_assert_eq!(v.len(), mean.len());
    let mut out: Vec<f32> = v.iter().zip(mean.iter()).map(|(&a, &m)| a - m).collect();
    let sq: f32 = out.iter().map(|x| x * x).sum();
    if sq >= 1e-12 && sq.is_finite() {
        let inv = 1.0 / sq.sqrt();
        for x in &mut out {
            *x *= inv;
        }
        out
    } else {
        let mut fallback = v.to_vec();
        l2_normalize_in_place(&mut fallback);
        fallback
    }
}

/// Accumulate mean normalized cross-covariance $\bar{\Sigma} = \frac{1}{N} \sum_i \tilde{y}_i \tilde{x}_i^\top \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$.
pub fn build_mean_cross_covariance(
    pairs_hub_mod: &[(Vec<f32>, Vec<f32>)],
    out_dim: usize,
    in_dim: usize,
    mean_out: &[f32],
    mean_in: &[f32],
    centered: bool,
) -> Vec<f64> {
    let mut sigma = vec![0.0f64; out_dim * in_dim];
    if pairs_hub_mod.is_empty() {
        return sigma;
    }
    let inv_n = 1.0 / (pairs_hub_mod.len() as f64);
    let zero_out = vec![0.0f32; out_dim];
    let zero_in = vec![0.0f32; in_dim];
    let mo = if centered { mean_out } else { &zero_out };
    let mi = if centered { mean_in } else { &zero_in };

    for (y_hub, x_mod) in pairs_hub_mod {
        let ty = center_and_unit_norm(y_hub, mo);
        let tx = center_and_unit_norm(x_mod, mi);
        for o in 0..out_dim {
            let y_scaled = (ty[o] as f64) * inv_n;
            let row = &mut sigma[o * in_dim..(o + 1) * in_dim];
            for c in 0..in_dim {
                row[c] += y_scaled * (tx[c] as f64);
            }
        }
    }
    sigma
}

/// Mean bidirectional cosine alignment on `(y_hub, x_mod)` evaluation pairs.
pub fn evaluate_bridge_cosine(
    bridge: &StiefelBridge,
    eval_pairs_hub_mod: &[(Vec<f32>, Vec<f32>)],
) -> f32 {
    if eval_pairs_hub_mod.is_empty() {
        return 0.0;
    }
    let mut sum_cos = 0.0f64;
    let mut count = 0usize;
    for (y_hub, x_mod) in eval_pairs_hub_mod {
        if y_hub.len() != bridge.out_dim || x_mod.len() != bridge.in_dim {
            continue;
        }
        let y_hat = bridge.project_to_hub(x_mod);
        let mut y_unit = y_hub.clone();
        l2_normalize_in_place(&mut y_unit);
        let cos_fwd: f32 = y_hat.iter().zip(y_unit.iter()).map(|(&a, &b)| a * b).sum();
        sum_cos += cos_fwd as f64;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        sanitize_cosine((sum_cos / (count as f64)) as f32)
    }
}

/// Fit a closed-form centered (or uncentered) `StiefelBridge` on `(y_hub, x_mod)` pairs,
/// estimating honest held-out cosine $c$ via 80/20 split ($N \ge 16$) or 4-fold CV ($4 \le N < 16$).
pub fn fit_stiefel_procrustes_paired(
    pairs_hub_mod: &[(Vec<f32>, Vec<f32>)],
    out_dim: usize,
    in_dim: usize,
    centered: bool,
    all_hub_for_mean: Option<&[Vec<f32>]>,
    all_mod_for_mean: Option<&[Vec<f32>]>,
) -> Result<(StiefelBridge, usize)> {
    ensure!(out_dim > 0 && in_dim > 0, "StiefelBridge dims must be > 0");
    let valid: Vec<(Vec<f32>, Vec<f32>)> = pairs_hub_mod
        .iter()
        .filter(|(y, x)| {
            y.len() == out_dim
                && x.len() == in_dim
                && y.iter().all(|v| v.is_finite())
                && x.iter().all(|v| v.is_finite())
        })
        .cloned()
        .collect();
    ensure!(
        !valid.is_empty(),
        "no valid ({out_dim}, {in_dim}) pairs supplied to fit_stiefel_procrustes_paired"
    );

    let mean_out = if centered {
        match all_hub_for_mean.filter(|c| !c.is_empty()) {
            Some(cloud) => compute_modality_mean(cloud, out_dim),
            None => {
                let ys: Vec<Vec<f32>> = valid.iter().map(|(y, _)| y.clone()).collect();
                compute_modality_mean(&ys, out_dim)
            }
        }
    } else {
        vec![0.0f32; out_dim]
    };

    let mean_in = if centered {
        match all_mod_for_mean.filter(|c| !c.is_empty()) {
            Some(cloud) => compute_modality_mean(cloud, in_dim),
            None => {
                let xs: Vec<Vec<f32>> = valid.iter().map(|(_, x)| x.clone()).collect();
                compute_modality_mean(&xs, in_dim)
            }
        }
    } else {
        vec![0.0f32; in_dim]
    };

    let r_min = out_dim.min(in_dim);
    let ridge = if valid.len() < r_min {
        DEFAULT_PROCRUSTES_RIDGE
    } else {
        0.0
    };

    let sigma = build_mean_cross_covariance(&valid, out_dim, in_dim, &mean_out, &mean_in, centered);
    let (q_matrix, mut total_sweeps) =
        solve_stiefel_from_covariance(out_dim, in_dim, &sigma, ridge);

    let flags = if centered { STIEFEL_FLAG_CENTERED } else { 0 };
    let mut bridge = StiefelBridge {
        out_dim,
        in_dim,
        flags,
        heldout_cosine: 0.0,
        q_matrix,
        mean_in: mean_in.clone(),
        mean_out: mean_out.clone(),
    };

    // Out-of-sample held-out cosine calibration (`arXiv:2610.39302` §5.1).
    let heldout_cosine = if valid.len() >= 16 {
        let mut train_sub = Vec::with_capacity(valid.len() * 4 / 5 + 1);
        let mut val_sub = Vec::with_capacity(valid.len() / 5 + 1);
        for (idx, pair) in valid.iter().enumerate() {
            if idx % 5 == 0 {
                val_sub.push(pair.clone());
            } else {
                train_sub.push(pair.clone());
            }
        }
        let sub_ridge = if train_sub.len() < r_min {
            DEFAULT_PROCRUSTES_RIDGE
        } else {
            0.0
        };
        let sub_sigma =
            build_mean_cross_covariance(&train_sub, out_dim, in_dim, &mean_out, &mean_in, centered);
        let (q_val, sw) = solve_stiefel_from_covariance(out_dim, in_dim, &sub_sigma, sub_ridge);
        total_sweeps += sw;
        let probe = StiefelBridge {
            out_dim,
            in_dim,
            flags,
            heldout_cosine: 0.0,
            q_matrix: q_val,
            mean_in,
            mean_out,
        };
        evaluate_bridge_cosine(&probe, &val_sub)
    } else if valid.len() >= 4 {
        let folds = 4usize;
        let mut cos_sum = 0.0f64;
        let mut folds_eval = 0usize;
        for fold in 0..folds {
            let mut train_sub = Vec::with_capacity(valid.len());
            let mut val_sub = Vec::new();
            for (idx, pair) in valid.iter().enumerate() {
                if idx % folds == fold {
                    val_sub.push(pair.clone());
                } else {
                    train_sub.push(pair.clone());
                }
            }
            if train_sub.is_empty() || val_sub.is_empty() {
                continue;
            }
            let sub_sigma = build_mean_cross_covariance(
                &train_sub, out_dim, in_dim, &mean_out, &mean_in, centered,
            );
            let (q_val, sw) = solve_stiefel_from_covariance(
                out_dim,
                in_dim,
                &sub_sigma,
                DEFAULT_PROCRUSTES_RIDGE,
            );
            total_sweeps += sw;
            let probe = StiefelBridge {
                out_dim,
                in_dim,
                flags,
                heldout_cosine: 0.0,
                q_matrix: q_val,
                mean_in: bridge.mean_in.clone(),
                mean_out: bridge.mean_out.clone(),
            };
            cos_sum += evaluate_bridge_cosine(&probe, &val_sub) as f64;
            folds_eval += 1;
        }
        if folds_eval > 0 {
            sanitize_cosine((cos_sum / (folds_eval as f64)) as f32)
        } else {
            evaluate_bridge_cosine(&bridge, &valid)
        }
    } else {
        evaluate_bridge_cosine(&bridge, &valid)
    };

    bridge.heldout_cosine = heldout_cosine;
    Ok((bridge, total_sweeps))
}

#[inline]
pub(crate) fn sanitize_cosine(c: f32) -> f32 {
    if c.is_finite() {
        c.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn l2_normalize_in_place(v: &mut [f32]) {
    let sq: f32 = v.iter().map(|x| x * x).sum();
    if sq > 1e-12 && sq.is_finite() {
        let inv = 1.0 / sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

/// Project out columns `0..col_idx` from column `col_idx` and unit-normalize.
/// Returns `false` if the residual norm collapses below `1e-9`.
fn mgs_orthogonalize_column(mat_col_major: &mut [f64], rows: usize, col_idx: usize) -> bool {
    for prev in 0..col_idx {
        let dot: f64 = {
            let p_slice = &mat_col_major[prev * rows..(prev + 1) * rows];
            let c_slice = &mat_col_major[col_idx * rows..(col_idx + 1) * rows];
            p_slice
                .iter()
                .zip(c_slice.iter())
                .map(|(&a, &b)| a * b)
                .sum()
        };
        let (left, right) = mat_col_major.split_at_mut(col_idx * rows);
        let p_slice = &left[prev * rows..(prev + 1) * rows];
        let c_slice = &mut right[0..rows];
        for i in 0..rows {
            c_slice[i] -= dot * p_slice[i];
        }
    }
    let col = &mut mat_col_major[col_idx * rows..(col_idx + 1) * rows];
    let norm = col.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm >= 1e-9 && norm.is_finite() {
        let inv = 1.0 / norm;
        for x in col.iter_mut() {
            *x *= inv;
        }
        true
    } else {
        false
    }
}

/// Deterministically complete column `col_idx` with the next linearly independent standard basis
/// vector orthogonalized against columns `0..col_idx`.
fn complete_orthonormal_column(
    mat_col_major: &mut [f64],
    rows: usize,
    col_idx: usize,
    cursor: &mut usize,
) {
    for offset in 0..rows {
        let axis = (*cursor + offset) % rows;
        let dst = &mut mat_col_major[col_idx * rows..(col_idx + 1) * rows];
        dst.fill(0.0);
        dst[axis] = 1.0;
        if mgs_orthogonalize_column(mat_col_major, rows, col_idx) {
            *cursor = (axis + 1) % rows;
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    fn random_orthonormal_tall(rows: usize, cols: usize, seed: u64) -> Vec<f64> {
        assert!(rows >= cols);
        let mut rng = StdRng::seed_from_u64(seed);
        let mut m_col = vec![0.0f64; rows * cols];
        for v in &mut m_col {
            *v = rng.gen_range(-1.0..1.0);
        }
        let mut cur = 0usize;
        for c in 0..cols {
            if !mgs_orthogonalize_column(&mut m_col, rows, c) {
                complete_orthonormal_column(&mut m_col, rows, c, &mut cur);
            }
        }
        m_col
    }

    #[test]
    fn non_square_stiefel_recovery_both_orientations_and_rank_deficient_completion() {
        // Test Case A (`d_out < d_in`, e.g. `16 -> 8`, modeling `1536 -> 384` vision bridge)
        // and Case B (`d_out > d_in`, e.g. `8 -> 16`, modeling `384 -> 768` tier bridge).
        let mut rng = StdRng::seed_from_u64(2026);
        let d_small = 8usize;
        let d_large = 16usize;

        // Ground-truth isometric embedding `R_col` (`16 x 8` with orthonormal columns: `R^T R = I_8`).
        let r_col = random_orthonormal_tall(d_large, d_small, 77);
        let bias_small: Vec<f32> = (0..d_small).map(|i| 0.35 * ((i as f32).cos())).collect();
        let mut bias_large = vec![0.0f32; d_large];
        for c in 0..d_small {
            for r in 0..d_large {
                bias_large[r] += (r_col[c * d_large + r] as f32) * bias_small[c];
            }
        }

        // Generate 40 paired points on an off-center cone so centering + Stiefel are exercised together.
        let mut pairs_16_to_8 = Vec::new();
        let mut pairs_8_to_16 = Vec::new();
        for _ in 0..40 {
            let mut y8: Vec<f32> = (0..d_small)
                .map(|i| bias_small[i] + rng.gen_range(-0.45..0.45))
                .collect();
            l2_normalize_in_place(&mut y8);

            // Map `y8` isometrically into `R^16`: `x16 = R * y8` (unit norm preserved because `R^T R = I_8`!).
            let mut x16 = vec![0.0f32; d_large];
            for c in 0..d_small {
                for r in 0..d_large {
                    x16[r] += (r_col[c * d_large + r] as f32) * y8[c];
                }
            }
            l2_normalize_in_place(&mut x16);

            pairs_16_to_8.push((y8.clone(), x16.clone()));
            pairs_8_to_16.push((x16, y8));
        }

        // 1. Fit `16 -> 8` (`d_out = 8 <= d_in = 16`): `Q * Q^T = I_8`.
        let (bridge_down, _) =
            fit_stiefel_procrustes_paired(&pairs_16_to_8, d_small, d_large, true, None, None)
                .unwrap();
        assert!(
            bridge_down.orthogonality_frobenius_error() < 1e-5,
            "Q Q^T != I_8: err={}",
            bridge_down.orthogonality_frobenius_error()
        );
        assert!(
            bridge_down.heldout_cosine > 0.999,
            "16 -> 8 heldout_cosine={} must exceed 0.999",
            bridge_down.heldout_cosine
        );
        // Verify BOTH directions (`16 -> 8` and `8 -> 16`) from the single `8 x 16` matrix!
        for (y8, x16) in &pairs_16_to_8[0..5] {
            let y_pred = bridge_down.project_to_hub(x16);
            let x_pred = bridge_down.project_from_hub(y8);
            let cos_y: f32 = y_pred.iter().zip(y8.iter()).map(|(a, b)| a * b).sum();
            let cos_x: f32 = x_pred.iter().zip(x16.iter()).map(|(a, b)| a * b).sum();
            assert!(cos_y > 0.999, "16->8 forward cos={cos_y}");
            assert!(cos_x > 0.999, "8->16 inverse cos={cos_x}");
        }

        // 2. Fit `8 -> 16` (`d_out = 16 > d_in = 8`): `Q^T * Q = I_8`.
        let (bridge_up, _) =
            fit_stiefel_procrustes_paired(&pairs_8_to_16, d_large, d_small, true, None, None)
                .unwrap();
        assert!(
            bridge_up.orthogonality_frobenius_error() < 1e-5,
            "Q^T Q != I_8: err={}",
            bridge_up.orthogonality_frobenius_error()
        );
        assert!(
            bridge_up.heldout_cosine > 0.999,
            "8 -> 16 heldout_cosine={} must exceed 0.999",
            bridge_up.heldout_cosine
        );

        // 3. Rank-deficient (`rank = 2` on `12 x 8` with `ridge = 0.0`) still satisfies `Q Q^T = I_8`!
        let mut rank2_sigma = vec![0.0f64; 8 * 12];
        for r in 0..8 {
            for c in 0..12 {
                rank2_sigma[r * 12 + c] =
                    ((r + 1) as f64) * ((c + 1) as f64) + if r == c && r < 2 { 3.0 } else { 0.0 };
            }
        }
        let (q_rank_def, _) = solve_stiefel_from_covariance(8, 12, &rank2_sigma, 0.0);
        let rank_def_bridge = StiefelBridge {
            out_dim: 8,
            in_dim: 12,
            flags: 0,
            heldout_cosine: 0.5,
            q_matrix: q_rank_def,
            mean_in: vec![0.0; 12],
            mean_out: vec![0.0; 8],
        };
        assert!(
            rank_def_bridge.orthogonality_frobenius_error() < 1e-5,
            "rank-deficient MGS completion must preserve Q Q^T = I: err={}",
            rank_def_bridge.orthogonality_frobenius_error()
        );

        // 4. Verify CJEP v4 binary roundtrip preserves Q, means, flags, and heldout_cosine.
        let blob = bridge_down.to_cjep_bytes();
        let restored = StiefelBridge::from_cjep_bytes(&blob).unwrap();
        assert_eq!(restored, bridge_down);
        assert!(restored.matched_decoder_sigma() < 0.05);
    }
}
