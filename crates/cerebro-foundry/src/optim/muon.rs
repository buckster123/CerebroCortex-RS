//! `Muon` 5-Step Quintic Newton–Schulz Matrix Orthogonalizing Optimizer (`CHARTER.md` `D24`,
//! `RFC-KLM-02` §2, `MSG-047` §2).
//!
//! ### Strict Routing Invariant (`MSG-047` §2)
//! Only dense internal 2D transformation matrices with `min(rows, cols) >= 16` route to `Muon`.
//! 1D norms/biases/decays, small tap tables (`w_gate [6, 288]`, `dmi_* [5, 96]`, `head_fid [4, 384]`,
//! `head_q_halt [385]`), lookup/role embeddings (`slot_role_emb`), and final readout/classification
//! heads (`head_opcode`, `head_arg_src`, `w_out`) MUST route to `f64`-clipped `AdamW`.

use crate::backend::FoundryBackend;

pub const MUON_NS_COEFFS: (f32, f32, f32) = (3.4445, -4.7750, 2.0315);
pub const MUON_MIN_SHORT_DIM: usize = 16;

/// Structural role of a trainable parameter tensor for strict `Muon` vs `AdamW` routing (`MSG-047` §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamRole {
    /// Internal hidden 2D transformation matrix `[rows, cols]` (eligible for `Muon` iff `min(rows, cols) >= 16`).
    InternalHidden2D { rows: usize, cols: usize },
    /// Input embedding / role table or final classification / projection readout head (always `AdamW`).
    EmbeddingOrReadout,
    /// 1D vector (norm, bias, decay, scale) or small 2D tap table (always `AdamW`).
    VectorOrSmallTap,
}

/// Returns `true` iff `role` satisfies `MSG-047` §2's `Muon` routing rule.
#[inline]
pub const fn should_route_to_muon(role: ParamRole) -> bool {
    match role {
        ParamRole::InternalHidden2D { rows, cols } => {
            let short = if rows < cols { rows } else { cols };
            short >= MUON_MIN_SHORT_DIM
        }
        ParamRole::EmbeddingOrReadout | ParamRole::VectorOrSmallTap => false,
    }
}

/// Step-size shape normalization convention (`RFC-KLM-02` §2.2 & `MSG-047` §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MuonScaleMode {
    /// `0.2 * sqrt(max(rows, cols))` — matches standard `AdamW` RMS update magnitude so a single `lr`
    /// governs both `Muon` and `AdamW` parameter groups (`RFC-KLM-02` §2.2).
    #[default]
    RmsMatched,
    /// `sqrt(max(1.0, rows / cols))` — Keller Jordan aspect-ratio scaling when `Muon` uses its own
    /// dedicated matrix learning rate (`MSG-047` §2).
    AspectRatio,
}

impl MuonScaleMode {
    #[inline]
    pub fn factor(self, rows: usize, cols: usize) -> f32 {
        match self {
            Self::RmsMatched => 0.2 * (rows.max(cols) as f32).sqrt(),
            Self::AspectRatio => ((rows as f32) / (cols.max(1) as f32)).max(1.0).sqrt(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MuonConfig {
    pub momentum: f32,
    pub weight_decay: f32,
    pub ns_steps: usize,
    pub scale_mode: MuonScaleMode,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            momentum: 0.95,
            weight_decay: 0.01,
            ns_steps: 5,
            scale_mode: MuonScaleMode::RmsMatched,
        }
    }
}

/// Pre-allocated non-aliasing ping-pong buffers (`x0`, `x1`, `gram_a`, `gram_a2`, `gram_b`) so
/// 5-step quintic Newton–Schulz executes `0` per-step heap allocations (`MSG-047` §3).
#[derive(Debug, Clone, Default)]
pub struct MuonWorkspace {
    x0: Vec<f32>,
    x1: Vec<f32>,
    gram_a: Vec<f32>,
    gram_a2: Vec<f32>,
    gram_b: Vec<f32>,
}

impl MuonWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reserve_for_shape(&mut self, rows: usize, cols: usize) {
        let elems = rows * cols;
        let short = rows.min(cols);
        let gram_elems = short * short;
        if self.x0.len() < elems {
            self.x0.resize(elems, 0.0);
            self.x1.resize(elems, 0.0);
        }
        if self.gram_a.len() < gram_elems {
            self.gram_a.resize(gram_elems, 0.0);
            self.gram_a2.resize(gram_elems, 0.0);
            self.gram_b.resize(gram_elems, 0.0);
        }
    }
}

/// Per-matrix Nesterov momentum buffer for `Muon`.
#[derive(Debug, Clone)]
pub struct MuonMatrixState {
    pub rows: usize,
    pub cols: usize,
    pub velocity: Vec<f32>,
}

impl MuonMatrixState {
    pub fn new(rows: usize, cols: usize) -> Self {
        assert!(
            rows.min(cols) >= MUON_MIN_SHORT_DIM,
            "MuonMatrixState requires min(rows, cols) >= {MUON_MIN_SHORT_DIM}, got [{rows}, {cols}]"
        );
        Self {
            rows,
            cols,
            velocity: vec![0.0f32; rows * cols],
        }
    }

    /// Perform one `Muon` parameter update on `weights` (`[rows, cols]`) given `grads` (`[rows, cols]`).
    pub fn step(
        &mut self,
        backend: &FoundryBackend,
        ws: &mut MuonWorkspace,
        cfg: &MuonConfig,
        lr: f32,
        weights: &mut [f32],
        grads: &[f32],
    ) {
        let elems = self.rows * self.cols;
        assert_eq!(weights.len(), elems);
        assert_eq!(grads.len(), elems);
        ws.reserve_for_shape(self.rows, self.cols);

        // 1. Nesterov momentum `v <- mu * v + g`, `g_tilde = g + mu * v` into `ws.x0`.
        let mu = cfg.momentum;
        let g_tilde = &mut ws.x0[..elems];
        for i in 0..elems {
            let gi = grads[i];
            let vi = mu * self.velocity[i] + gi;
            self.velocity[i] = vi;
            g_tilde[i] = gi + mu * vi;
        }

        // 2–3. Frobenius pre-scale + shorter-side 5-step quintic Newton–Schulz (`MSG-047` §2).
        newton_schulz_5_in_place(backend, self.rows, self.cols, cfg.ns_steps, ws);

        // Result resides in `ws.x1` if `ns_steps` is odd (default `5`), else `ws.x0`.
        let ortho = if cfg.ns_steps % 2 == 1 {
            &ws.x1[..elems]
        } else {
            &ws.x0[..elems]
        };

        // 4. Decoupled weight decay + shape-scaled orthogonal step.
        let decay_keep = 1.0 - lr * cfg.weight_decay;
        let step_scale = lr * cfg.scale_mode.factor(self.rows, self.cols);
        for i in 0..elems {
            weights[i] = decay_keep * weights[i] - step_scale * ortho[i];
        }
    }
}

/// Standalone 5-step quintic Newton–Schulz orthogonalizer over `[rows, cols]` (`RFC-KLM-02` §2.2, `MSG-047` §2).
pub fn newton_schulz_5_orthogonalize(
    backend: &FoundryBackend,
    g_in: &[f32],
    rows: usize,
    cols: usize,
    ns_steps: usize,
    ws: &mut MuonWorkspace,
    out: &mut [f32],
) {
    let elems = rows * cols;
    assert_eq!(g_in.len(), elems);
    assert_eq!(out.len(), elems);
    ws.reserve_for_shape(rows, cols);
    ws.x0[..elems].copy_from_slice(g_in);
    newton_schulz_5_in_place(backend, rows, cols, ns_steps, ws);
    let src = if ns_steps % 2 == 1 {
        &ws.x1[..elems]
    } else {
        &ws.x0[..elems]
    };
    out.copy_from_slice(src);
}

fn newton_schulz_5_in_place(
    backend: &FoundryBackend,
    rows: usize,
    cols: usize,
    ns_steps: usize,
    ws: &mut MuonWorkspace,
) {
    let elems = rows * cols;
    if elems == 0 {
        return;
    }

    // Frobenius pre-normalization `X_0 = G / (||G||_F + 1e-7)` in `f64` (`MSG-047` §2).
    let mut frob_sq = 0.0f64;
    for &v in &ws.x0[..elems] {
        let vf = v as f64;
        frob_sq += vf * vf;
    }
    let inv_frob = (1.0 / (frob_sq.sqrt() + 1e-7)) as f32;
    for v in &mut ws.x0[..elems] {
        *v *= inv_frob;
    }

    let (a, b, c) = MUON_NS_COEFFS;
    let short = rows.min(cols);
    let gram_elems = short * short;

    for step in 0..ns_steps {
        let (x_cur, x_next) = if step % 2 == 0 {
            (&ws.x0[..elems], &mut ws.x1[..elems])
        } else {
            (&ws.x1[..elems], &mut ws.x0[..elems])
        };
        let gram_a = &mut ws.gram_a[..gram_elems];
        let gram_a2 = &mut ws.gram_a2[..gram_elems];
        let gram_b = &mut ws.gram_b[..gram_elems];

        if rows <= cols {
            // Short axis = `rows`: `A = X @ X^T` (`[rows, rows]`), `X_{k+1} = a*X + (b*A + c*A^2) @ X`.
            backend.gemm_nt(x_cur, x_cur, rows, rows, cols, 0.0, gram_a);
            backend.gemm_nn(gram_a, gram_a, rows, rows, rows, 0.0, gram_a2);
            for i in 0..gram_elems {
                gram_b[i] = b * gram_a[i] + c * gram_a2[i];
            }
            backend.gemm_nn(gram_b, x_cur, rows, rows, cols, 0.0, x_next);
        } else {
            // Short axis = `cols`: `A = X^T @ X` (`[cols, cols]`), `X_{k+1} = a*X + X @ (b*A + c*A^2)`.
            backend.gemm_tn(x_cur, x_cur, rows, cols, cols, 0.0, gram_a);
            backend.gemm_nn(gram_a, gram_a, cols, cols, cols, 0.0, gram_a2);
            for i in 0..gram_elems {
                gram_b[i] = b * gram_a[i] + c * gram_a2[i];
            }
            backend.gemm_nn(x_cur, gram_b, rows, cols, cols, 0.0, x_next);
        }

        for i in 0..elems {
            x_next[i] += a * x_cur[i];
        }
    }
}
