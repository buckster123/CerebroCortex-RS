//! `f64` Central Finite-Difference & Adjoint-Duality Verifier (`CHARTER.md` `D24`, `MSG-047` `L0`).
//!
//! Verifies every [`TrainableBlock`] against three mathematical invariants:
//! 1. **Exact Adjoint Duality:** $\langle \bar{y}, \text{JVP}(x, dx)\rangle = \langle \text{VJP}(x, \bar{y}), dx\rangle$.
//! 2. **Forward-Mode `forward_jvp` vs `f64` Central Finite Differences:**
//!    $\text{JVP}(x, dx) \approx \frac{f(x + h\,dx) - f(x - h\,dx)}{2h}$.
//! 3. **Reverse-Mode `backward` (`dx` AND trainable `dparams`) vs `f64` Central Finite Differences**
//!    on scalar projection $L(x, \theta) = \langle \bar{y}, f_\theta(x)\rangle$.

use crate::{
    backend::FoundryBackend,
    block::TrainableBlock,
    tensor::{FoundryRng, ParamGradSlice, TensorMut, TensorView},
};

#[derive(Clone, Debug)]
pub struct GradCheckReport {
    pub name: String,
    pub adjoint_rel_err: f64,
    pub jvp_rel_err: f64,
    pub vjp_dx_rel_err: f64,
    pub vjp_dparam_rel_err: f64,
}

impl GradCheckReport {
    #[inline]
    pub fn max_rel_err(&self) -> f64 {
        self.adjoint_rel_err
            .max(self.jvp_rel_err)
            .max(self.vjp_dx_rel_err)
            .max(self.vjp_dparam_rel_err)
    }

    pub fn assert_within(&self, tol: f64) {
        let m = self.max_rel_err();
        assert!(
            m < tol && m.is_finite(),
            "GradCheck FAILED for `{}`: max_rel_err={m:.3e} >= tol={tol:.3e} \
             (adjoint={:.3e}, jvp={:.3e}, vjp_dx={:.3e}, vjp_dparam={:.3e})",
            self.name,
            self.adjoint_rel_err,
            self.jvp_rel_err,
            self.vjp_dx_rel_err,
            self.vjp_dparam_rel_err
        );
    }
}

#[inline]
fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut s = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += (x as f64) * (y as f64);
    }
    s
}

/// Combined L2 + coordinate-wise normalized relative error (guarded against `f32` quantization floor
/// on near-zero coordinates while catching any single-element bug).
fn vector_and_coord_rel_err(ana: &[f32], num: &[f64]) -> f64 {
    assert_eq!(ana.len(), num.len());
    if ana.is_empty() {
        return 0.0;
    }
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&a, &b) in ana.iter().zip(num.iter()) {
        let d = (a as f64) - b;
        diff_sq += d * d;
        ref_sq += b * b;
    }
    let l2_rel = diff_sq.sqrt() / ref_sq.sqrt().max(1e-6);
    let rms_floor = (ref_sq / (ana.len() as f64)).sqrt().max(2e-2);

    let mut max_coord_rel = 0.0f64;
    for (&a, &b) in ana.iter().zip(num.iter()) {
        let af = a as f64;
        let denom = af.abs().max(b.abs()).max(rms_floor);
        let rel = (af - b).abs() / denom;
        if rel > max_coord_rel {
            max_coord_rel = rel;
        }
    }
    l2_rel.max(max_coord_rel)
}

/// Verify `forward`, `forward_jvp`, and `backward` (`dx` + `dparams`) of `block` against
/// `f64`-accumulated 4-point Richardson central finite differences
/// ($\frac{8(f(x+h)-f(x-h)) - (f(x+2h)-f(x-2h))}{12h}$, exact binary step $h = 2^{-6} = 0.015625$,
/// $O(h^4) \approx 2\times 10^{-9}$ truncation error with $8\times$ lower `f32` ULP amplification).
pub fn verify_block_vjp_and_jvp<B: TrainableBlock>(
    name: &str,
    block: &mut B,
    backend: &FoundryBackend,
    rows: usize,
    in_cols: usize,
    out_cols: usize,
    seed: u64,
) -> GradCheckReport {
    let step_h_vjp: f32 = 1.0 / 32.0;
    let step_2h_vjp: f32 = 2.0 * step_h_vjp;
    let inv_12h_vjp = 1.0 / (12.0 * (step_h_vjp as f64));
    let step_h_jvp: f32 = 1.0 / 64.0;
    let step_2h_jvp: f32 = 2.0 * step_h_jvp;
    let inv_12h_jvp = 1.0 / (12.0 * (step_h_jvp as f64));
    let mut rng = FoundryRng::new(seed);

    let mut x = vec![0.0f32; rows * in_cols];
    let mut dx_tan = vec![0.0f32; rows * in_cols];
    let mut dy_cot = vec![0.0f32; rows * out_cols];
    rng.fill_normal(&mut x, 0.75);
    rng.fill_normal(&mut dx_tan, 0.50);
    rng.fill_normal(&mut dy_cot, 0.60);
    // Snap base evaluation point `x` and tangent `dx_tan` to exact dyadic rationals
    // so `x ± h` and `x ± 2h` incur `0` IEEE-754 `f32` input grid-spacing jitter.
    for v in &mut x {
        *v = (*v * 512.0).round() * (1.0 / 512.0);
        if v.abs() < 0.3125 {
            *v = if *v >= 0.0 { 0.3125 } else { -0.3125 };
        }
    }
    for v in &mut dx_tan {
        *v = (*v * 128.0).round() * (1.0 / 128.0);
    }

    let mut cache = block.new_cache(rows);
    let mut y_fwd = vec![0.0f32; rows * out_cols];
    let mut y_jvp = vec![0.0f32; rows * out_cols];
    let mut dy_jvp = vec![0.0f32; rows * out_cols];

    block.forward(
        backend,
        &TensorView::new(&x, rows, in_cols),
        &mut TensorMut::new(&mut y_fwd, rows, out_cols),
        &mut cache,
    );
    block.forward_jvp(
        backend,
        &TensorView::new(&x, rows, in_cols),
        &TensorView::new(&dx_tan, rows, in_cols),
        &mut TensorMut::new(&mut y_jvp, rows, out_cols),
        &mut TensorMut::new(&mut dy_jvp, rows, out_cols),
    );

    let n_params = block.param_count();
    let mut dparams = vec![0.0f32; n_params];
    let mut dx_vjp = vec![0.0f32; rows * in_cols];
    block.backward(
        backend,
        &TensorView::new(&dy_cot, rows, out_cols),
        &cache,
        &mut ParamGradSlice::new(&mut dparams),
        &mut TensorMut::new(&mut dx_vjp, rows, in_cols),
    );

    // 1. Exact adjoint duality `<dy_cot, dy_jvp> == <dx_vjp, dx_tan>`
    let lhs = dot_f64(&dy_cot, &dy_jvp);
    let rhs = dot_f64(&dx_vjp, &dx_tan);
    let adjoint_rel_err = (lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1e-6);

    // 2. Directional JVP vs 4-point Richardson central finite differences
    let eval_dir = |alpha: f32, out: &mut [f32], sc: &mut B::Cache| {
        let xp: Vec<f32> = x
            .iter()
            .zip(dx_tan.iter())
            .map(|(&xi, &dxi)| xi + alpha * dxi)
            .collect();
        block.forward(
            backend,
            &TensorView::new(&xp, rows, in_cols),
            &mut TensorMut::new(out, rows, out_cols),
            sc,
        );
    };
    let mut y_p1 = vec![0.0f32; rows * out_cols];
    let mut y_m1 = vec![0.0f32; rows * out_cols];
    let mut y_p2 = vec![0.0f32; rows * out_cols];
    let mut y_m2 = vec![0.0f32; rows * out_cols];
    let mut scratch_cache = block.new_cache(rows);
    eval_dir(step_h_jvp, &mut y_p1, &mut scratch_cache);
    eval_dir(-step_h_jvp, &mut y_m1, &mut scratch_cache);
    eval_dir(step_2h_jvp, &mut y_p2, &mut scratch_cache);
    eval_dir(-step_2h_jvp, &mut y_m2, &mut scratch_cache);

    let dy_num: Vec<f64> = (0..y_p1.len())
        .map(|k| {
            let d1 = (y_p1[k] as f64) - (y_m1[k] as f64);
            let d2 = (y_p2[k] as f64) - (y_m2[k] as f64);
            (8.0 * d1 - d2) * inv_12h_jvp
        })
        .collect();
    let jvp_rel_err = vector_and_coord_rel_err(&dy_jvp, &dy_num);

    // 3. Coordinate-wise input VJP `dx` vs 4-point Richardson central finite differences
    let mut x_work = x.clone();
    let mut dx_num = vec![0.0f64; x.len()];
    for i in 0..x_work.len() {
        let orig = x_work[i];
        let mut eval_coord = |delta: f32| -> f64 {
            x_work[i] = orig + delta;
            block.forward(
                backend,
                &TensorView::new(&x_work, rows, in_cols),
                &mut TensorMut::new(&mut y_p1, rows, out_cols),
                &mut scratch_cache,
            );
            dot_f64(&dy_cot, &y_p1)
        };
        let lp1 = eval_coord(step_h_vjp);
        let lm1 = eval_coord(-step_h_vjp);
        let lp2 = eval_coord(step_2h_vjp);
        let lm2 = eval_coord(-step_2h_vjp);
        x_work[i] = orig;

        dx_num[i] = (8.0 * (lp1 - lm1) - (lp2 - lm2)) * inv_12h_vjp;
    }
    let vjp_dx_rel_err = vector_and_coord_rel_err(&dx_vjp, &dx_num);

    // 4. Coordinate-wise parameter VJP `dparams` vs 4-point Richardson central finite differences
    let vjp_dparam_rel_err = if n_params == 0 {
        0.0
    } else {
        let mut p_orig = vec![0.0f32; n_params];
        block.read_params(&mut p_orig);
        let mut p_work = p_orig.clone();
        let mut dp_num = vec![0.0f64; n_params];
        for i in 0..n_params {
            let orig = p_work[i];
            let mut eval_param = |delta: f32| -> f64 {
                p_work[i] = orig + delta;
                block.write_params(&p_work);
                block.forward(
                    backend,
                    &TensorView::new(&x, rows, in_cols),
                    &mut TensorMut::new(&mut y_p1, rows, out_cols),
                    &mut scratch_cache,
                );
                dot_f64(&dy_cot, &y_p1)
            };
            let lp1 = eval_param(step_h_vjp);
            let lm1 = eval_param(-step_h_vjp);
            let lp2 = eval_param(step_2h_vjp);
            let lm2 = eval_param(-step_2h_vjp);
            p_work[i] = orig;

            dp_num[i] = (8.0 * (lp1 - lm1) - (lp2 - lm2)) * inv_12h_vjp;
        }
        block.write_params(&p_orig);
        vector_and_coord_rel_err(&dparams, &dp_num)
    };

    GradCheckReport {
        name: name.to_string(),
        adjoint_rel_err,
        jvp_rel_err,
        vjp_dx_rel_err,
        vjp_dparam_rel_err,
    }
}

/// Verify a scalar loss function `(x -> (loss_f64, grad))` against 4-point Richardson `f64` central finite differences.
pub fn verify_loss_grad<F>(
    name: &str,
    rows: usize,
    cols: usize,
    seed: u64,
    mut loss_and_grad: F,
) -> (String, f64)
where
    F: FnMut(&TensorView<'_>, &mut TensorMut<'_>) -> f64,
{
    let step_h: f32 = 1.0 / 32.0;
    let step_2h: f32 = 2.0 * step_h;
    let inv_12h = 1.0 / (12.0 * (step_h as f64));
    let mut rng = FoundryRng::new(seed);
    let mut x = vec![0.0f32; rows * cols];
    rng.fill_normal(&mut x, 0.75);
    for v in &mut x {
        *v = (*v * 512.0).round() * (1.0 / 512.0);
    }

    let mut grad_ana = vec![0.0f32; rows * cols];
    let loss0 = loss_and_grad(
        &TensorView::new(&x, rows, cols),
        &mut TensorMut::new(&mut grad_ana, rows, cols),
    );
    assert!(loss0.is_finite(), "non-finite loss for `{name}`");

    let mut scratch_grad = vec![0.0f32; rows * cols];
    let mut grad_num = vec![0.0f64; rows * cols];
    for i in 0..x.len() {
        let orig = x[i];
        let mut eval = |delta: f32| -> f64 {
            x[i] = orig + delta;
            loss_and_grad(
                &TensorView::new(&x, rows, cols),
                &mut TensorMut::new(&mut scratch_grad, rows, cols),
            )
        };
        let lp1 = eval(step_h);
        let lm1 = eval(-step_h);
        let lp2 = eval(step_2h);
        let lm2 = eval(-step_2h);
        x[i] = orig;
        grad_num[i] = (8.0 * (lp1 - lm1) - (lp2 - lm2)) * inv_12h;
    }

    (
        name.to_string(),
        vector_and_coord_rel_err(&grad_ana, &grad_num),
    )
}
