//! Split-subspace (`0..288` static + `288..384` $SO(4)$ unit-quaternion) temporal precession
//! for causal-order-preserving episodic memory bundling (`CHARTER.md` `D21`, `Slice SP2`).

use std::sync::OnceLock;

pub const PRECESSION_DIM: usize = 384;
pub const STATIC_SUBSPACE_DIM: usize = 288;
pub const TAIL_SUBSPACE_DIM: usize = PRECESSION_DIM - STATIC_SUBSPACE_DIM; // 96
pub const PRECESSION_BLOCKS: usize = TAIL_SUBSPACE_DIM / 4; // 24

const STATIC_ENERGY_WEIGHT: f32 = 0.866_025_4; // sqrt(0.75)
const TAIL_ENERGY_WEIGHT: f32 = 0.5; // sqrt(0.25)

#[derive(Debug, Clone, Copy)]
struct BlockRotorSpec {
    axis: [f32; 3],
    omega: f32,
}

/// Deterministic 24-block Golden-Spiral $S^2$ axes + Two-Band angular frequency table (`MSG-002` §B.2).
///
/// - Band 1 (`b = 0..14`): linearly spaced in $[\pi/2, 11\pi/12]$ so 2-step causal swaps (`[A, B]` vs `[B, A]`)
///   separate cleanly below Dream Phase-2's `0.86` rediscovery merge threshold.
/// - Band 2 (`b = 14..24`): log-spaced in $[\pi/3, \pi/128]$ for smooth 128-step horizon probing.
fn rotor_table() -> &'static [BlockRotorSpec; PRECESSION_BLOCKS] {
    static TABLE: OnceLock<[BlockRotorSpec; PRECESSION_BLOCKS]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let inv_phi: f64 = (5.0f64.sqrt() - 1.0) * 0.5;
        let pi = std::f64::consts::PI;
        let mut arr = [BlockRotorSpec {
            axis: [0.0, 0.0, 1.0],
            omega: 0.0,
        }; PRECESSION_BLOCKS];

        for (b, slot) in arr.iter_mut().enumerate() {
            let z = 1.0 - (2.0 * (b as f64) + 1.0) / (PRECESSION_BLOCKS as f64);
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = 2.0 * pi * (b as f64) * inv_phi;
            let ux = (r * phi.cos()) as f32;
            let uy = (r * phi.sin()) as f32;
            let uz = z as f32;

            let omega = if b < 14 {
                let t = (b as f64) / 13.0;
                (0.5 * pi) + t * ((11.0 * pi / 12.0) - (0.5 * pi))
            } else {
                let t = ((b - 14) as f64) / 9.0;
                (pi / 3.0) * (3.0f64 / 128.0).powf(t)
            };

            *slot = BlockRotorSpec {
                axis: [ux, uy, uz],
                omega: omega as f32,
            };
        }
        arr
    })
}

/// Hamilton left product $\mathbf{q} \otimes \mathbf{p}$ for unit quaternion $\mathbf{q} = (w, x, y, z) \in S^3$.
#[inline]
pub fn quat_left_mul(q: [f32; 4], p: [f32; 4]) -> [f32; 4] {
    let [w, x, y, z] = q;
    let [p0, p1, p2, p3] = p;
    [
        w * p0 - x * p1 - y * p2 - z * p3,
        w * p1 + x * p0 + y * p3 - z * p2,
        w * p2 - x * p3 + y * p0 + z * p1,
        w * p3 + x * p2 - y * p1 + z * p0,
    ]
}

#[inline]
fn rotor_for_block(b: usize, step: i32) -> [f32; 4] {
    let spec = &rotor_table()[b];
    let theta = (step as f32) * spec.omega;
    let (s, c) = theta.sin_cos();
    [c, spec.axis[0] * s, spec.axis[1] * s, spec.axis[2] * s]
}

/// Rotate the `96`-d trailing slice (`24` 4D quaternion blocks) in place by signed `step`.
/// Negative `step` applies the exact inverse $SO(4)$ rotation $\bar{\mathbf{q}}_b^{(m)}$.
pub fn precess_tail_in_place(tail96: &mut [f32], step: i32) {
    assert_eq!(tail96.len(), TAIL_SUBSPACE_DIM);
    if step == 0 {
        return;
    }
    for b in 0..PRECESSION_BLOCKS {
        let base = b * 4;
        let p = [
            tail96[base],
            tail96[base + 1],
            tail96[base + 2],
            tail96[base + 3],
        ];
        let q = rotor_for_block(b, step);
        let rot = quat_left_mul(q, p);
        tail96[base..base + 4].copy_from_slice(&rot);
    }
}

/// Apply split-subspace $SO(4)$ precession to a `384`-d vector (`0..288` unchanged, `288..384` rotated).
pub fn precess(e: &[f32], step: i32) -> Vec<f32> {
    assert_eq!(e.len(), PRECESSION_DIM);
    let mut out = e.to_vec();
    precess_tail_in_place(&mut out[STATIC_SUBSPACE_DIM..], step);
    out
}

#[inline]
fn norm_sq(v: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for &x in v {
        acc += x * x;
    }
    acc
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// Bundle an ordered sequence of `384`-d step embeddings `[(e_0, s_0), ..., (e_{M-1}, s_{M-1})]`
/// into an order-sensitive unit vector $\mathbf{z}_{\text{ep}} \in S^{383}$ (`MSG-002` §B.2):
///
/// - Leading `0..288` stays in raw uncentered coordinates scaled to $\sqrt{0.75}$.
/// - Trailing `288..384` subtracts `cone_mean[288..384]` (when provided) before $SO(4)$ precession
///   and scales to $\sqrt{0.25}$ so $1/\sqrt{M}$ decoherence never washes out temporal order.
pub fn bundle_episode(steps: &[(&[f32], f32)], cone_mean: Option<&[f32]>) -> Option<Vec<f32>> {
    if steps.is_empty() || steps.iter().any(|(e, _)| e.len() != PRECESSION_DIM) {
        return None;
    }
    let cone_tail = cone_mean
        .filter(|c| c.len() >= PRECESSION_DIM)
        .map(|c| &c[STATIC_SUBSPACE_DIM..PRECESSION_DIM]);

    let mut head_acc = [0.0f32; STATIC_SUBSPACE_DIM];
    let mut tail_acc = [0.0f32; TAIL_SUBSPACE_DIM];
    let mut tail_buf = [0.0f32; TAIL_SUBSPACE_DIM];

    for (m, &(emb, salience)) in steps.iter().enumerate() {
        let w = salience.max(0.05);
        for d in 0..STATIC_SUBSPACE_DIM {
            head_acc[d] += w * emb[d];
        }
        for d in 0..TAIL_SUBSPACE_DIM {
            let centered = emb[STATIC_SUBSPACE_DIM + d] - cone_tail.map_or(0.0, |ct| ct[d]);
            tail_buf[d] = centered;
        }
        precess_tail_in_place(&mut tail_buf, m as i32);
        for d in 0..TAIL_SUBSPACE_DIM {
            tail_acc[d] += w * tail_buf[d];
        }
    }

    let head_norm = norm_sq(&head_acc).sqrt();
    let tail_norm = norm_sq(&tail_acc).sqrt();
    if !head_norm.is_finite() || !tail_norm.is_finite() {
        return None;
    }

    let mut out = vec![0.0f32; PRECESSION_DIM];
    if head_norm >= 1e-6 && tail_norm >= 1e-6 {
        let h_scale = STATIC_ENERGY_WEIGHT / head_norm;
        let t_scale = TAIL_ENERGY_WEIGHT / tail_norm;
        for d in 0..STATIC_SUBSPACE_DIM {
            out[d] = head_acc[d] * h_scale;
        }
        for d in 0..TAIL_SUBSPACE_DIM {
            out[STATIC_SUBSPACE_DIM + d] = tail_acc[d] * t_scale;
        }
        Some(out)
    } else {
        out[..STATIC_SUBSPACE_DIM].copy_from_slice(&head_acc);
        out[STATIC_SUBSPACE_DIM..].copy_from_slice(&tail_acc);
        let full_norm = norm_sq(&out).sqrt();
        if full_norm < 1e-6 {
            return None;
        }
        for x in &mut out {
            *x /= full_norm;
        }
        Some(out)
    }
}

/// Score whether `query_probe` (`384`-d) occurred near `step` inside bundled episode `ep_vec`.
pub fn probe_at_step(
    ep_vec: &[f32],
    query_probe: &[f32],
    step: i32,
    cone_mean: Option<&[f32]>,
) -> f32 {
    if ep_vec.len() != PRECESSION_DIM || query_probe.len() != PRECESSION_DIM {
        return 0.0;
    }
    let cone_tail = cone_mean
        .filter(|c| c.len() >= PRECESSION_DIM)
        .map(|c| &c[STATIC_SUBSPACE_DIM..PRECESSION_DIM]);

    let mut q_tail = [0.0f32; TAIL_SUBSPACE_DIM];
    for d in 0..TAIL_SUBSPACE_DIM {
        q_tail[d] = query_probe[STATIC_SUBSPACE_DIM + d] - cone_tail.map_or(0.0, |ct| ct[d]);
    }
    let q_norm = norm_sq(&q_tail).sqrt();
    if q_norm >= 1e-6 {
        let inv_norm = 1.0 / q_norm;
        for x in &mut q_tail {
            *x *= inv_norm;
        }
    }
    precess_tail_in_place(&mut q_tail, step);
    dot(&ep_vec[STATIC_SUBSPACE_DIM..], &q_tail)
}

/// $O(M)$ prefix-sum causal direction score testing whether `concept_a` preceded `concept_b`
/// inside an episode of length `num_steps` (`Spec 02` §3.3).
///
/// Positive $\implies \mathbf{a} \to \mathbf{b}$; negative $\implies \mathbf{b} \to \mathbf{a}$.
pub fn relative_order_score(
    ep_vec: &[f32],
    concept_a: &[f32],
    concept_b: &[f32],
    num_steps: usize,
    cone_mean: Option<&[f32]>,
) -> f32 {
    if num_steps < 2 || ep_vec.len() != PRECESSION_DIM {
        return 0.0;
    }
    let mut prefix_a = 0.0f32;
    let mut prefix_b = 0.0f32;
    let mut score = 0.0f32;

    for m in 0..num_steps {
        let sa = probe_at_step(ep_vec, concept_a, m as i32, cone_mean);
        let sb = probe_at_step(ep_vec, concept_b, m as i32, cone_mean);
        if m > 0 {
            score += prefix_a * sb - prefix_b * sa;
        }
        prefix_a += sa;
        prefix_b += sb;
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((self.0 >> 32) as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
        }
        fn unit_vec(&mut self) -> Vec<f32> {
            let mut v: Vec<f32> = (0..PRECESSION_DIM).map(|_| self.next_f32()).collect();
            let n = norm_sq(&v).sqrt();
            for x in &mut v {
                *x /= n;
            }
            v
        }
    }

    #[test]
    fn precession_isometry_and_group_law() {
        let mut rng = Lcg(0x5040_D21B_0001);
        for step in [-37, -5, -1, 0, 1, 7, 42] {
            let e = rng.unit_vec();
            let p = precess(&e, step);
            let norm_diff = (norm_sq(&p).sqrt() - norm_sq(&e).sqrt()).abs();
            assert!(norm_diff < 1e-6, "step {step}: norm changed by {norm_diff}");

            // Exact group inverse `-m`
            let recovered = precess(&p, -step);
            let max_inv_err = e
                .iter()
                .zip(recovered.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_inv_err < 1e-5,
                "step {step}: inverse max error {max_inv_err}"
            );
        }

        // Homomorphism: precess(precess(e, m1), m2) == precess(e, m1 + m2)
        let e = rng.unit_vec();
        let m1 = 9;
        let m2 = -4;
        let lhs = precess(&precess(&e, m1), m2);
        let rhs = precess(&e, m1 + m2);
        let max_grp_err = lhs
            .iter()
            .zip(rhs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_grp_err < 1e-5, "group law max error {max_grp_err}");
    }

    #[test]
    fn precession_distinguishes_ab_from_ba_below_phase2_merge_gate() {
        let mut rng = Lcg(0x5040_D21B_0002);
        let a = rng.unit_vec();
        let mut b_raw = rng.unit_vec();
        // Enforce ~0.20 cosine overlap between A and B (`Spec 02` §5.2)
        let cur_dot = dot(&a, &b_raw);
        for d in 0..PRECESSION_DIM {
            b_raw[d] = b_raw[d] - cur_dot * a[d] + 0.204 * a[d];
        }
        let bn = norm_sq(&b_raw).sqrt();
        for x in &mut b_raw {
            *x /= bn;
        }
        assert!((dot(&a, &b_raw) - 0.20).abs() < 0.03);

        let ep_ab = bundle_episode(&[(&a, 1.0), (&b_raw, 1.0)], None).unwrap();
        let ep_ba = bundle_episode(&[(&b_raw, 1.0), (&a, 1.0)], None).unwrap();

        // Static leading `0..288` similarity is identical (1.0 when re-normalized on 0..288)
        let head_cos = dot(&ep_ab[..STATIC_SUBSPACE_DIM], &ep_ba[..STATIC_SUBSPACE_DIM]) / 0.75;
        assert!(
            (head_cos - 1.0).abs() < 1e-5,
            "expected identical static subspace, got {head_cos}"
        );

        // Full `0..384` cosine drops strictly below Dream Phase-2's `0.86` merge threshold!
        let full_cos = dot(&ep_ab, &ep_ba);
        assert!(
            full_cos < 0.86,
            "expected AB vs BA full cosine < 0.86, got {full_cos}"
        );

        // Relative order score yields strictly opposite signs
        let ord_ab = relative_order_score(&ep_ab, &a, &b_raw, 2, None);
        let ord_ba = relative_order_score(&ep_ba, &a, &b_raw, 2, None);
        assert!(
            ord_ab > 0.05 && ord_ba < -0.05,
            "expected opposite signs: ord_ab={ord_ab}, ord_ba={ord_ba}"
        );
    }

    #[test]
    fn precession_tail_cone_centering_and_m32_energy_balance() {
        let mut rng = Lcg(0x5040_D21B_0003);
        let cone: Vec<f32> = (0..PRECESSION_DIM)
            .map(|i| if i % 3 == 0 { 0.06 } else { -0.03 })
            .collect();
        let mut steps_owned = Vec::with_capacity(32);
        for _ in 0..32 {
            let mut v = rng.unit_vec();
            for d in 0..PRECESSION_DIM {
                v[d] += cone[d];
            }
            let n = norm_sq(&v).sqrt();
            for x in &mut v {
                *x /= n;
            }
            steps_owned.push(v);
        }
        let step_refs: Vec<(&[f32], f32)> =
            steps_owned.iter().map(|v| (v.as_slice(), 0.8)).collect();

        let bundled = bundle_episode(&step_refs, Some(&cone)).unwrap();
        let total_norm = norm_sq(&bundled).sqrt();
        let tail_energy = norm_sq(&bundled[STATIC_SUBSPACE_DIM..]);
        assert!((total_norm - 1.0).abs() < 1e-5);
        assert!(
            (tail_energy - 0.25).abs() < 1e-5,
            "expected exact 25% tail energy at M=32, got {tail_energy}"
        );

        let ord_early_late =
            relative_order_score(&bundled, &steps_owned[1], &steps_owned[28], 32, Some(&cone));
        assert!(
            ord_early_late > 0.0,
            "expected step 1 -> step 28 positive causal order score, got {ord_early_late}"
        );
    }
}
