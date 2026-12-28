//! Exact 3D `R_Cayley` Riemannian `BAOAB` $(S^2)^C$ spin dynamics, Glial open-unit-ball
//! field projection, and `AdaptiveSpinorBlock` looped reflex runner (`CHARTER.md` `D21`, `Slice SP3`).

/// 3D cross product $\mathbf{a} \times \mathbf{b}$.
#[inline]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// 3D dot product $\mathbf{a} \cdot \mathbf{b}$.
#[inline]
pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Squared 3D Euclidean norm $\|\mathbf{a}\|_2^2$.
#[inline]
pub fn norm3_sq(a: [f32; 3]) -> f32 {
    dot3(a, a)
}

/// Orthogonal projection of $\mathbf{v} \in \mathbb{R}^3$ onto the tangent plane $T_{\mathbf{s}} S^2$.
#[inline]
pub fn project_tangent3(s: [f32; 3], v: [f32; 3]) -> [f32; 3] {
    let sv = dot3(s, v);
    [v[0] - sv * s[0], v[1] - sv * s[1], v[2] - sv * s[2]]
}

/// Stabilized projection of a 3D triplet $\mathbf{z}$ onto $S^2$ (`eps_sq` default `1e-8`, or `0.05^2` at lift entry).
#[inline]
pub fn normalize_s2_triplet(z: [f32; 3], eps_sq: f32) -> [f32; 3] {
    let n2 = norm3_sq(z);
    if n2 < 1e-16 {
        return [0.0, 0.0, 1.0];
    }
    let inv = 1.0 / (n2 + eps_sq).sqrt();
    let cand = [z[0] * inv, z[1] * inv, z[2] * inv];
    // Re-polish onto exact unit sphere when stabilized `eps_sq > 0` softened near-zero norms
    let cn = norm3_sq(cand).sqrt();
    if cn > 1e-8 {
        [cand[0] / cn, cand[1] / cn, cand[2] / cn]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Project a flat `3 * C` slice onto $(S^2)^C$ in place (`len % 3 == 0`).
pub fn normalize_s2_flat_in_place(buf: &mut [f32], eps_sq: f32) {
    assert_eq!(buf.len() % 3, 0);
    for tri in buf.as_chunks_mut::<3>().0 {
        *tri = normalize_s2_triplet(*tri, eps_sq);
    }
}

/// Glial open-unit-ball squash $\mathbf{h}^{\text{eff}} = \mathbf{h}^{\text{raw}} / \sqrt{\|\mathbf{h}^{\text{raw}}\|_2^2 + 1.0}$,
/// returning `(h_eff, raw_norm)`.
#[inline]
pub fn glial_ball_squash3(h_raw: [f32; 3]) -> ([f32; 3], f32) {
    let n2 = norm3_sq(h_raw);
    let raw_norm = n2.sqrt();
    let inv = 1.0 / (n2 + 1.0).sqrt();
    ([h_raw[0] * inv, h_raw[1] * inv, h_raw[2] * inv], raw_norm)
}

/// Squash `h_raw` triplets in place into `h_eff` on the open unit ball and return mean Glial Tension
/// $\mathcal{T}_{\text{glial}} = \frac{1}{C}\sum_{c=0}^{C-1} \|\mathbf{h}_c^{\text{raw}}\|_2$.
pub fn glial_ball_squash_slice(h_raw_to_eff: &mut [[f32; 3]]) -> f32 {
    if h_raw_to_eff.is_empty() {
        return 0.0;
    }
    let mut sum_tension = 0.0f32;
    for slot in h_raw_to_eff.iter_mut() {
        let (eff, t) = glial_ball_squash3(*slot);
        *slot = eff;
        sum_tension += t;
    }
    sum_tension / (h_raw_to_eff.len() as f32)
}

/// Exact Cayley map $(I + [\mathbf{u}]_\times)(I - [\mathbf{u}]_\times)^{-1}\mathbf{s}$ when $\mathbf{u} \cdot \mathbf{s} = 0$;
/// rotates unit $\mathbf{s} \in S^2$ by $2\arctan(\|\mathbf{u}\|_2)$ with zero drift (`Spec 04` §3).
#[inline]
pub fn cayley_rotate_unit(u: [f32; 3], s: [f32; 3]) -> [f32; 3] {
    let u2 = dot3(u, u);
    let inv = 1.0 / (1.0 + u2);
    let one_minus = 1.0 - u2;
    let uxs = cross3(u, s);
    [
        (one_minus * s[0] + 2.0 * uxs[0]) * inv,
        (one_minus * s[1] + 2.0 * uxs[1]) * inv,
        (one_minus * s[2] + 2.0 * uxs[2]) * inv,
    ]
}

/// Minimal-geodesic Levi-Civita parallel transport from $T_{\mathbf{s}_{\text{old}}} S^2$ to $T_{\mathbf{s}_{\text{new}}} S^2$.
#[inline]
pub fn parallel_transport3(s_old: [f32; 3], s_new: [f32; 3], w: [f32; 3]) -> [f32; 3] {
    let denom = 1.0 + dot3(s_old, s_new);
    if denom < 1e-6 {
        return project_tangent3(s_new, w);
    }
    let sum = [
        s_old[0] + s_new[0],
        s_old[1] + s_new[1],
        s_old[2] + s_new[2],
    ];
    let coeff = dot3(sum, w) / denom;
    [
        w[0] - coeff * sum[0],
        w[1] - coeff * sum[1],
        w[2] - coeff * sum[2],
    ]
}

/// Closed-form 3D Riemannian `BAOAB` tick on $S^2 \times T_{\mathbf{s}} S^2$ (`Spec 04` §3).
#[inline]
pub fn baoab_tick_s2(
    s: [f32; 3],
    v: [f32; 3],
    h_eff: [f32; 3],
    dt: f32,
    mu: f32,
    alpha_c: f32,
    gamma_c: f32,
) -> ([f32; 3], [f32; 3]) {
    // B1: half torque kick in angular-velocity tangent representation
    let v0 = project_tangent3(s, v);
    let torque0 = cross3(s, h_eff);
    let half_dt_mu = 0.5 * dt * mu;
    let v1 = [
        v0[0] + half_dt_mu * torque0[0],
        v0[1] + half_dt_mu * torque0[1],
        v0[2] + half_dt_mu * torque0[2],
    ];

    // A1: quarter-dt factor inside Cayley yields half-dt rotation angle
    let q_dt = 0.25 * dt;
    let s_mid = cayley_rotate_unit([q_dt * v1[0], q_dt * v1[1], q_dt * v1[2]], s);
    let v1_mid = parallel_transport3(s, s_mid, v1);

    // O: energy-conserving Coriolis swirl + deterministic Ornstein-Uhlenbeck damping
    let theta = dt * gamma_c * dot3(s_mid, h_eff);
    let (sin_t, cos_t) = theta.sin_cos();
    let damp = (-(2.0 * alpha_c + 0.5) * dt).exp();
    let sxv = cross3(s_mid, v1_mid);
    let v2 = [
        damp * (cos_t * v1_mid[0] + sin_t * sxv[0]),
        damp * (cos_t * v1_mid[1] + sin_t * sxv[1]),
        damp * (cos_t * v1_mid[2] + sin_t * sxv[2]),
    ];

    // A2
    let s_next = cayley_rotate_unit([q_dt * v2[0], q_dt * v2[1], q_dt * v2[2]], s_mid);
    let v2_next = parallel_transport3(s_mid, s_next, v2);

    // B2
    let torque1 = cross3(s_next, h_eff);
    let v_next = project_tangent3(
        s_next,
        [
            v2_next[0] + half_dt_mu * torque1[0],
            v2_next[1] + half_dt_mu * torque1[1],
            v2_next[2] + half_dt_mu * torque1[2],
        ],
    );
    (s_next, v_next)
}

/// Advance all $C$ spin triplets by one `BAOAB` tick and return the max D'Alembert fixed-point residual:
/// $r^{(k)} = \max_c (\|\mathbf{s}_c^{(k)} - \mathbf{s}_c^{(k-1)}\|_2^2 + \mu^{-1}\|\mathbf{v}_c^{(k)}\|_2^2)$.
pub fn baoab_step_s2_slice(
    spins: &mut [[f32; 3]],
    vels: &mut [[f32; 3]],
    h_eff: &[[f32; 3]],
    dt: f32,
    mu: f32,
    alpha_c: f32,
    gamma_c: f32,
) -> f32 {
    assert_eq!(spins.len(), vels.len());
    assert_eq!(spins.len(), h_eff.len());
    let inv_mu = 1.0 / mu.max(1e-6);
    let mut max_res = 0.0f32;

    for c in 0..spins.len() {
        let s_prev = spins[c];
        let (s_next, v_next) = baoab_tick_s2(s_prev, vels[c], h_eff[c], dt, mu, alpha_c, gamma_c);
        let ds = [
            s_next[0] - s_prev[0],
            s_next[1] - s_prev[1],
            s_next[2] - s_prev[2],
        ];
        let res = norm3_sq(ds) + inv_mu * norm3_sq(v_next);
        if res > max_res {
            max_res = res;
        }
        spins[c] = s_next;
        vels[c] = v_next;
    }
    max_res
}

/// Configuration for the `Adaptive K` looped spinor reflex runner (`Spec 04` §4).
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveSpinorConfig {
    pub k_min: usize,
    pub k_max: usize,
    pub dt: f32,
    pub mu: f32,
    pub alpha_c: f32,
    pub gamma_c: f32,
    pub eps_fp: f32,
    pub eps_escalate: f32,
    pub max_glial_tension: Option<f32>,
}

impl Default for AdaptiveSpinorConfig {
    fn default() -> Self {
        Self {
            k_min: 2,
            k_max: 8,
            dt: 0.25,
            mu: 6.0,
            alpha_c: 1.7,
            gamma_c: 0.15,
            eps_fp: 1e-4,
            eps_escalate: 5e-3,
            max_glial_tension: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AdaptiveSpinorOutcome {
    Settled {
        ticks_used: usize,
        residual: f32,
        glial_tension: f32,
    },
    UnsettledEscalate {
        ticks_used: usize,
        residual: f32,
        glial_tension: f32,
    },
}

/// Reusable zero-allocation `Adaptive K` looped spinor runner (`K_min = 2 .. K_max = 8`, `Spec 04` §4).
#[derive(Debug, Clone, Copy, Default)]
pub struct AdaptiveSpinorBlock {
    pub config: AdaptiveSpinorConfig,
}

impl AdaptiveSpinorBlock {
    pub const fn new(config: AdaptiveSpinorConfig) -> Self {
        Self { config }
    }

    /// Evolve `(spins, vels)` in place using caller-supplied `h_buf` scratch (`0` heap allocations).
    /// `raw_field_fn(tick_idx, current_spins, out_h_raw)` populates raw 3D fields per channel.
    pub fn run_in_place(
        &self,
        spins: &mut [[f32; 3]],
        vels: &mut [[f32; 3]],
        h_buf: &mut [[f32; 3]],
        mut raw_field_fn: impl FnMut(usize, &[[f32; 3]], &mut [[f32; 3]]),
    ) -> AdaptiveSpinorOutcome {
        assert_eq!(spins.len(), vels.len());
        assert_eq!(spins.len(), h_buf.len());
        let k_max = self.config.k_max.max(1);
        let k_min = self.config.k_min.clamp(1, k_max);

        let mut last_res = f32::INFINITY;
        let mut last_glial = 0.0f32;

        for k in 0..k_max {
            raw_field_fn(k, spins, h_buf);
            last_glial = glial_ball_squash_slice(h_buf);
            last_res = baoab_step_s2_slice(
                spins,
                vels,
                h_buf,
                self.config.dt,
                self.config.mu,
                self.config.alpha_c,
                self.config.gamma_c,
            );

            let ticks_done = k + 1;
            if ticks_done >= k_min && last_res < self.config.eps_fp {
                if let Some(max_g) = self.config.max_glial_tension {
                    if last_glial > max_g {
                        return AdaptiveSpinorOutcome::UnsettledEscalate {
                            ticks_used: ticks_done,
                            residual: last_res,
                            glial_tension: last_glial,
                        };
                    }
                }
                return AdaptiveSpinorOutcome::Settled {
                    ticks_used: ticks_done,
                    residual: last_res,
                    glial_tension: last_glial,
                };
            }
        }

        let glial_exceeded = self
            .config
            .max_glial_tension
            .is_some_and(|max_g| last_glial > max_g);
        if last_res > self.config.eps_escalate || glial_exceeded {
            AdaptiveSpinorOutcome::UnsettledEscalate {
                ticks_used: k_max,
                residual: last_res,
                glial_tension: last_glial,
            }
        } else {
            AdaptiveSpinorOutcome::Settled {
                ticks_used: k_max,
                residual: last_res,
                glial_tension: last_glial,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        kernels::{
            arm_neon, block_dots_s2_q8_i32_with_backend, gemm_s2_q8_l16_with_backend,
            gemv_s2_q8_with_backend, x86_avx2, x86_avx512, SimdBackend,
        },
        pack::{pack_safetensors_bytes_to_q8, MmapWeights},
    };
    use safetensors::{serialize, tensor::TensorView, Dtype};
    use std::collections::HashMap;

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((self.0 >> 32) as u32) as f32 / (u32::MAX as f32)) * 2.0 - 1.0
        }
        fn s2_vec(&mut self, c_spins: usize) -> Vec<f32> {
            let mut out = Vec::with_capacity(c_spins * 3);
            for _ in 0..c_spins {
                let z = [self.next_f32(), self.next_f32(), self.next_f32()];
                let s = normalize_s2_triplet(z, 1e-8);
                out.extend_from_slice(&s);
            }
            out
        }
    }

    fn build_q8_fixture(
        out_dim: usize,
        in_dim: usize,
        seed: u64,
    ) -> (Vec<f32>, Vec<f32>, MmapWeights) {
        let mut rng = Lcg(seed);
        let w_f32: Vec<f32> = (0..out_dim * in_dim)
            .map(|_| rng.next_f32() * 0.35)
            .collect();
        let b_f32: Vec<f32> = (0..out_dim).map(|_| rng.next_f32() * 0.05).collect();

        let mut w_bytes = Vec::with_capacity(w_f32.len() * 4);
        for &f in &w_f32 {
            w_bytes.extend_from_slice(&f.to_le_bytes());
        }
        let mut b_bytes = Vec::with_capacity(b_f32.len() * 4);
        for &f in &b_f32 {
            b_bytes.extend_from_slice(&f.to_le_bytes());
        }

        let mut map = HashMap::new();
        map.insert(
            "lin.weight".to_string(),
            TensorView::new(Dtype::F32, vec![out_dim, in_dim], &w_bytes).unwrap(),
        );
        map.insert(
            "lin.bias".to_string(),
            TensorView::new(Dtype::F32, vec![out_dim], &b_bytes).unwrap(),
        );
        let raw_st = serialize(map, None).unwrap();
        let packed_q8 = pack_safetensors_bytes_to_q8(&raw_st).unwrap();
        let mmap = MmapWeights::from_bytes(packed_q8).unwrap();
        (w_f32, b_f32, mmap)
    }

    fn available_simd_backends() -> Vec<SimdBackend> {
        let mut b = vec![SimdBackend::Scalar];
        if x86_avx2::is_supported() {
            b.push(SimdBackend::Avx2Fma);
        }
        if x86_avx512::is_supported() {
            b.push(SimdBackend::Avx512Vnni);
        }
        if arm_neon::is_supported() {
            b.push(SimdBackend::ArmNeonDot);
        }
        b
    }

    #[test]
    fn s2_q8_simd_vs_scalar_parity() {
        let backends = available_simd_backends();
        for &(c_spins, n_out) in &[(32usize, 19usize), (64, 64), (96, 131), (128, 256)] {
            let k_in = c_spins * 3;
            let (_, _, mmap) = build_q8_fixture(n_out, k_in, 0x5030_0001 ^ (k_in as u64));
            let w_q8 = mmap.q8_matrix("lin.weight").unwrap();
            let bias = mmap.load_f32_vec(&["lin.bias"]).unwrap();

            let mut rng = Lcg(0x5030_9999 ^ (c_spins as u64));
            let act = rng.s2_vec(c_spins);

            let blocks = k_in / 32;
            let mut ref_dots = vec![0i32; n_out * blocks];
            block_dots_s2_q8_i32_with_backend(SimdBackend::Scalar, 1, &act, &w_q8, &mut ref_dots);

            let mut ref_out = vec![0.0f32; n_out];
            gemv_s2_q8_with_backend(SimdBackend::Scalar, &act, &w_q8, Some(&bias), &mut ref_out);

            for &backend in &backends[1..] {
                let mut cand_dots = vec![0i32; n_out * blocks];
                block_dots_s2_q8_i32_with_backend(backend, 1, &act, &w_q8, &mut cand_dots);
                assert_eq!(
                    ref_dots, cand_dots,
                    "0-ULP i32 block accumulator mismatch on {backend:?} (C={c_spins}, N={n_out})"
                );

                let mut cand_out = vec![0.0f32; n_out];
                gemv_s2_q8_with_backend(backend, &act, &w_q8, Some(&bias), &mut cand_out);
                let max_diff = ref_out
                    .iter()
                    .zip(cand_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-5,
                    "{backend:?} f32 max_diff {max_diff} >= 1e-5 (C={c_spins}, N={n_out})"
                );
            }
        }
    }

    #[test]
    fn trm_l16_gemm_s2_parity() {
        let backends = available_simd_backends();
        for &(c_spins, n_out) in &[(128usize, 384usize), (256, 384), (128, 259)] {
            let k_in = c_spins * 3; // 384 and 768
            let (_, _, mmap) = build_q8_fixture(n_out, k_in, 0x5030_1616 ^ (k_in as u64));
            let w_q8 = mmap.q8_matrix("lin.weight").unwrap();
            let bias = mmap.load_f32_vec(&["lin.bias"]).unwrap();

            let mut rng = Lcg(0x7472_6D16 ^ (n_out as u64));
            let mut act16 = Vec::with_capacity(16 * k_in);
            for _ in 0..16 {
                act16.extend_from_slice(&rng.s2_vec(c_spins));
            }

            // Reference: 16 sequential scalar `gemv_s2_q8` calls
            let mut ref16 = vec![0.0f32; 16 * n_out];
            for slot in 0..16 {
                gemv_s2_q8_with_backend(
                    SimdBackend::Scalar,
                    &act16[slot * k_in..(slot + 1) * k_in],
                    &w_q8,
                    Some(&bias),
                    &mut ref16[slot * n_out..(slot + 1) * n_out],
                );
            }

            for &backend in &backends {
                let mut cand16 = vec![0.0f32; 16 * n_out];
                gemm_s2_q8_l16_with_backend(backend, &act16, &w_q8, Some(&bias), &mut cand16);
                let max_diff = ref16
                    .iter()
                    .zip(cand16.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-5,
                    "L16 GEMM {backend:?} max_diff {max_diff} >= 1e-5 (K={k_in}, N={n_out})"
                );
            }
        }
    }

    #[test]
    fn s2_w8a8_quantization_distortion() {
        let c_spins = 96usize;
        let k_in = c_spins * 3; // 288
        let n_out = 256usize;
        let (w_f32, b_f32, mmap) = build_q8_fixture(n_out, k_in, 0x5030_0096);
        let w_q8 = mmap.q8_matrix("lin.weight").unwrap();
        let bias = mmap.load_f32_vec(&["lin.bias"]).unwrap();

        let mut rng = Lcg(0x5030_7788);
        let act = rng.s2_vec(c_spins);

        let mut fp32_out = vec![0.0f32; n_out];
        for r in 0..n_out {
            let mut acc = b_f32[r];
            for k in 0..k_in {
                acc += act[k] * w_f32[r * k_in + k];
            }
            fp32_out[r] = acc;
        }

        let mut q8_out = vec![0.0f32; n_out];
        crate::kernels::gemv_s2_q8(&act, &w_q8, Some(&bias), &mut q8_out);

        let dot: f32 = fp32_out.iter().zip(q8_out.iter()).map(|(a, b)| a * b).sum();
        let na = fp32_out.iter().map(|a| a * a).sum::<f32>().sqrt();
        let nb = q8_out.iter().map(|b| b * b).sum::<f32>().sqrt();
        let cos = dot / (na * nb);
        assert!(
            cos > 0.999,
            "expected S2 W8A8 vs FP32 cosine > 0.999, got {cos}"
        );
    }

    #[test]
    fn baoab_s2_norm_and_orthogonality() {
        let mut rng = Lcg(0xBA0A_B520);
        let mut s = normalize_s2_triplet([rng.next_f32(), rng.next_f32(), rng.next_f32()], 1e-8);
        let mut v = project_tangent3(s, [rng.next_f32(), rng.next_f32(), rng.next_f32()]);

        for step in 0..1_000 {
            let h_raw = [
                rng.next_f32() * 2.5,
                rng.next_f32() * 2.5,
                rng.next_f32() * 2.5,
            ];
            let (h_eff, _) = glial_ball_squash3(h_raw);
            let (s_next, v_next) = baoab_tick_s2(s, v, h_eff, 0.25, 6.0, 1.5, 0.15);
            let n = norm3_sq(s_next).sqrt();
            let ortho = dot3(s_next, v_next).abs();
            assert!(
                (n - 1.0).abs() < 1e-5,
                "step {step}: S2 norm drifted to {n}"
            );
            assert!(
                ortho < 1e-5,
                "step {step}: tangent orthogonality violated ({ortho})"
            );
            s = s_next;
            v = v_next;
        }

        // Monotonic fixed-point alignment under constant external field
        let target = normalize_s2_triplet([0.3, -0.7, 0.6], 1e-8);
        let (h_const, _) = glial_ball_squash3([target[0] * 1.8, target[1] * 1.8, target[2] * 1.8]);
        let mut s_fp = normalize_s2_triplet([-0.6, 0.4, -0.5], 1e-8);
        let mut v_fp = [0.0f32; 3];
        let initial_align = dot3(s_fp, target);
        for _ in 0..24 {
            let (sn, vn) = baoab_tick_s2(s_fp, v_fp, h_const, 0.25, 6.0, 1.8, 0.1);
            s_fp = sn;
            v_fp = vn;
        }
        let final_align = dot3(s_fp, target);
        assert!(
            final_align > 0.99 && final_align > initial_align,
            "expected convergence to constant field (>0.99), got {final_align} from {initial_align}"
        );
    }

    #[test]
    fn adaptive_k_lyapunov_kick_recovery() {
        let mut rng = Lcg(0xADA9_717E);
        let c_spins = 32usize;
        let targets: Vec<[f32; 3]> = (0..c_spins)
            .map(|_| normalize_s2_triplet([rng.next_f32(), rng.next_f32(), rng.next_f32()], 1e-8))
            .collect();

        // Initialize spins at feed-forward lift `s^(0) = targets` (`Spec 03` §2.2), then settle coupled attractor in 6 ticks
        let mut spins: Vec<[f32; 3]> = targets.clone();
        let mut vels = vec![[0.0f32; 3]; c_spins];
        let mut h_buf = vec![[0.0f32; 3]; c_spins];

        let runner = AdaptiveSpinorBlock::new(AdaptiveSpinorConfig {
            k_min: 6,
            k_max: 6,
            dt: 0.25,
            mu: 6.0,
            alpha_c: 1.8,
            gamma_c: 0.1,
            eps_fp: 1e-4,
            eps_escalate: 5e-3,
            max_glial_tension: None,
        });

        let outcome = runner.run_in_place(&mut spins, &mut vels, &mut h_buf, |_k, cur, out_h| {
            for c in 0..c_spins {
                let prev = cur[(c + c_spins - 1) % c_spins];
                out_h[c] = [
                    1.6 * targets[c][0] + 0.25 * prev[0],
                    1.6 * targets[c][1] + 0.25 * prev[1],
                    1.6 * targets[c][2] + 0.25 * prev[2],
                ];
            }
        });
        assert!(
            matches!(outcome, AdaptiveSpinorOutcome::Settled { .. }),
            "expected coupled block to settle in 6 ticks, got {outcome:?}"
        );
        let clean_k = spins.clone();

        // Inject sigma = 0.25 tangent kick projected onto S^2
        let mut kicked = clean_k.clone();
        for s in &mut kicked {
            let tang = project_tangent3(*s, [rng.next_f32(), rng.next_f32(), rng.next_f32()]);
            let tn = norm3_sq(tang).sqrt().max(1e-6);
            let pert = [
                s[0] + 0.25 * (tang[0] / tn),
                s[1] + 0.25 * (tang[1] / tn),
                s[2] + 0.25 * (tang[2] / tn),
            ];
            *s = normalize_s2_triplet(pert, 1e-8);
        }

        let dist_sq_at_kick: f32 = kicked
            .iter()
            .zip(clean_k.iter())
            .map(|(a, b)| norm3_sq([a[0] - b[0], a[1] - b[1], a[2] - b[2]]))
            .sum();

        let recovery_runner = AdaptiveSpinorBlock::new(AdaptiveSpinorConfig {
            k_min: 4,
            k_max: 4,
            ..runner.config
        });
        let mut kicked_vels = vels.clone();
        let _ = recovery_runner.run_in_place(
            &mut kicked,
            &mut kicked_vels,
            &mut h_buf,
            |_k, cur, out_h| {
                for c in 0..c_spins {
                    let prev = cur[(c + c_spins - 1) % c_spins];
                    out_h[c] = [
                        1.6 * targets[c][0] + 0.25 * prev[0],
                        1.6 * targets[c][1] + 0.25 * prev[1],
                        1.6 * targets[c][2] + 0.25 * prev[2],
                    ];
                }
            },
        );

        let dist_sq_after_4: f32 = kicked
            .iter()
            .zip(clean_k.iter())
            .map(|(a, b)| norm3_sq([a[0] - b[0], a[1] - b[1], a[2] - b[2]]))
            .sum();

        assert!(
            dist_sq_after_4 < dist_sq_at_kick,
            "expected negative empirical Lyapunov recovery: after={dist_sq_after_4} vs kick={dist_sq_at_kick}"
        );
    }
}
