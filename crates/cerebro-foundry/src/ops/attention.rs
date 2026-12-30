//! Differentiable Multi-Head & Grouped-Query `FlashAttentionBlock<const HEAD_DIM: usize>`
//! (`HEAD_DIM = 64` or `32`) with optional NeoX half-split 1D `RoPE` and causal/bidirectional masking
//! (`CHARTER.md` `D24`, `RFC-KLM-02` §1.1 #4, `MSG-047` `L0`).

use crate::{
    backend::FoundryBackend,
    block::TrainableBlock,
    tensor::{ParamGradSlice, TensorMut, TensorView},
};

#[derive(Clone, Debug)]
pub struct FlashAttentionCache {
    pub q_rot: Vec<f32>,
    pub k_rot: Vec<f32>,
    pub v_raw: Vec<f32>,
    /// `[num_q_heads * seq_len * seq_len]` row-normalized attention probabilities.
    pub probs: Vec<f32>,
    pub seq_len: usize,
}

/// Differentiable scaled dot-product MHA / GQA operator with optional NeoX 1D `RoPE`.
///
/// Row packing across sequence positions `t in 0..seq_len`:
/// - Input `x`: `[seq_len, q_dim + 2 * kv_dim]` = `[Q_t (q_dim) | K_t (kv_dim) | V_t (kv_dim)]`
/// - Output `y`: `[seq_len, q_dim]`
#[derive(Clone, Copy, Debug)]
pub struct FlashAttentionBlock<const HEAD_DIM: usize> {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub causal: bool,
    pub rope_theta: Option<f32>,
}

/// Alias matching `RFC-KLM-02` §1.1 #4 naming.
pub type RoPeGqaAttentionBlock<const HEAD_DIM: usize> = FlashAttentionBlock<HEAD_DIM>;

impl<const HEAD_DIM: usize> FlashAttentionBlock<HEAD_DIM> {
    pub fn new_mha(num_heads: usize, causal: bool, rope_theta: Option<f32>) -> Self {
        Self::new_gqa(num_heads, num_heads, causal, rope_theta)
    }

    pub fn new_gqa(
        num_q_heads: usize,
        num_kv_heads: usize,
        causal: bool,
        rope_theta: Option<f32>,
    ) -> Self {
        assert!(HEAD_DIM > 0 && HEAD_DIM.is_multiple_of(2));
        assert!(num_q_heads > 0 && num_kv_heads > 0);
        assert!(num_q_heads.is_multiple_of(num_kv_heads));
        Self {
            num_q_heads,
            num_kv_heads,
            causal,
            rope_theta,
        }
    }

    #[inline]
    pub fn q_dim(&self) -> usize {
        self.num_q_heads * HEAD_DIM
    }

    #[inline]
    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * HEAD_DIM
    }

    #[inline]
    pub fn input_cols(&self) -> usize {
        self.q_dim() + 2 * self.kv_dim()
    }

    #[inline]
    pub fn scale(&self) -> f32 {
        1.0 / (HEAD_DIM as f32).sqrt()
    }

    #[inline]
    fn apply_rope_pos(&self, pos: usize, heads: usize, inverse: bool, buf: &mut [f32]) {
        let Some(theta) = self.rope_theta else {
            return;
        };
        let half = HEAD_DIM / 2;
        let sign = if inverse { -1.0f32 } else { 1.0f32 };
        for i in 0..half {
            let inv_freq = 1.0f32 / theta.powf((2 * i) as f32 / (HEAD_DIM as f32));
            let angle = (pos as f32) * inv_freq;
            let (s_raw, c) = angle.sin_cos();
            let s = sign * s_raw;
            for h in 0..heads {
                let base = h * HEAD_DIM;
                let x0 = buf[base + i];
                let x1 = buf[base + half + i];
                buf[base + i] = x0 * c - x1 * s;
                buf[base + half + i] = x1 * c + x0 * s;
            }
        }
    }
}

impl<const HEAD_DIM: usize> TrainableBlock for FlashAttentionBlock<HEAD_DIM> {
    type Cache = FlashAttentionCache;

    fn new_cache(&self, max_rows: usize) -> Self::Cache {
        FlashAttentionCache {
            q_rot: Vec::with_capacity(max_rows * self.q_dim()),
            k_rot: Vec::with_capacity(max_rows * self.kv_dim()),
            v_raw: Vec::with_capacity(max_rows * self.kv_dim()),
            probs: Vec::with_capacity(self.num_q_heads * max_rows * max_rows),
            seq_len: 0,
        }
    }

    fn forward(
        &self,
        _backend: &FoundryBackend,
        x: &TensorView<'_>,
        y: &mut TensorMut<'_>,
        cache: &mut Self::Cache,
    ) {
        let seq_len = x.rows;
        let q_dim = self.q_dim();
        let kv_dim = self.kv_dim();
        assert_eq!(x.cols, self.input_cols());
        assert_eq!(y.rows, seq_len);
        assert_eq!(y.cols, q_dim);

        cache.seq_len = seq_len;
        cache.q_rot.resize(seq_len * q_dim, 0.0);
        cache.k_rot.resize(seq_len * kv_dim, 0.0);
        cache.v_raw.resize(seq_len * kv_dim, 0.0);
        cache
            .probs
            .resize(self.num_q_heads * seq_len * seq_len, 0.0);
        cache.probs.fill(0.0);

        for t in 0..seq_len {
            let xr = x.row(t);
            let q_dst = &mut cache.q_rot[t * q_dim..(t + 1) * q_dim];
            let k_dst = &mut cache.k_rot[t * kv_dim..(t + 1) * kv_dim];
            let v_dst = &mut cache.v_raw[t * kv_dim..(t + 1) * kv_dim];
            q_dst.copy_from_slice(&xr[..q_dim]);
            k_dst.copy_from_slice(&xr[q_dim..q_dim + kv_dim]);
            v_dst.copy_from_slice(&xr[q_dim + kv_dim..]);
            self.apply_rope_pos(t, self.num_q_heads, false, q_dst);
            self.apply_rope_pos(t, self.num_kv_heads, false, k_dst);
        }

        let scale = self.scale() as f64;
        let gqa_group = self.num_q_heads / self.num_kv_heads;
        y.fill(0.0);

        let mut scores = vec![0.0f64; seq_len];
        for qh in 0..self.num_q_heads {
            let kvh = qh / gqa_group;
            let prob_head = &mut cache.probs[qh * seq_len * seq_len..(qh + 1) * seq_len * seq_len];
            for t in 0..seq_len {
                let valid = if self.causal { t + 1 } else { seq_len };
                let qt = &cache.q_rot[t * q_dim + qh * HEAD_DIM..t * q_dim + (qh + 1) * HEAD_DIM];

                let mut max_s = f64::NEG_INFINITY;
                for (j, score_slot) in scores.iter_mut().enumerate().take(valid) {
                    let kj = &cache.k_rot
                        [j * kv_dim + kvh * HEAD_DIM..j * kv_dim + (kvh + 1) * HEAD_DIM];
                    let mut dot = 0.0f64;
                    for d in 0..HEAD_DIM {
                        dot += (qt[d] as f64) * (kj[d] as f64);
                    }
                    let s = dot * scale;
                    *score_slot = s;
                    if s > max_s {
                        max_s = s;
                    }
                }

                let mut sum_exp = 0.0f64;
                for s in scores.iter_mut().take(valid) {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let inv_sum = 1.0 / sum_exp;

                let out_t = &mut y.row_mut(t)[qh * HEAD_DIM..(qh + 1) * HEAD_DIM];
                let p_row = &mut prob_head[t * seq_len..t * seq_len + valid];
                for j in 0..valid {
                    let p = (scores[j] * inv_sum) as f32;
                    p_row[j] = p;
                    let vj = &cache.v_raw
                        [j * kv_dim + kvh * HEAD_DIM..j * kv_dim + (kvh + 1) * HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        out_t[d] += p * vj[d];
                    }
                }
            }
        }
    }

    fn forward_jvp(
        &self,
        _backend: &FoundryBackend,
        x: &TensorView<'_>,
        dx: &TensorView<'_>,
        y: &mut TensorMut<'_>,
        dy: &mut TensorMut<'_>,
    ) {
        let seq_len = x.rows;
        let q_dim = self.q_dim();
        let kv_dim = self.kv_dim();
        assert_eq!(x.cols, self.input_cols());
        assert_eq!(dx.rows, seq_len);
        assert_eq!(dx.cols, self.input_cols());
        assert_eq!(y.rows, seq_len);
        assert_eq!(y.cols, q_dim);
        assert_eq!(dy.rows, seq_len);
        assert_eq!(dy.cols, q_dim);

        let mut q_rot = vec![0.0f32; seq_len * q_dim];
        let mut dq_rot = vec![0.0f32; seq_len * q_dim];
        let mut k_rot = vec![0.0f32; seq_len * kv_dim];
        let mut dk_rot = vec![0.0f32; seq_len * kv_dim];
        let mut v_raw = vec![0.0f32; seq_len * kv_dim];
        let mut dv_raw = vec![0.0f32; seq_len * kv_dim];

        for t in 0..seq_len {
            let xr = x.row(t);
            let dxr = dx.row(t);
            q_rot[t * q_dim..(t + 1) * q_dim].copy_from_slice(&xr[..q_dim]);
            dq_rot[t * q_dim..(t + 1) * q_dim].copy_from_slice(&dxr[..q_dim]);
            k_rot[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&xr[q_dim..q_dim + kv_dim]);
            dk_rot[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&dxr[q_dim..q_dim + kv_dim]);
            v_raw[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&xr[q_dim + kv_dim..]);
            dv_raw[t * kv_dim..(t + 1) * kv_dim].copy_from_slice(&dxr[q_dim + kv_dim..]);

            self.apply_rope_pos(
                t,
                self.num_q_heads,
                false,
                &mut q_rot[t * q_dim..(t + 1) * q_dim],
            );
            self.apply_rope_pos(
                t,
                self.num_q_heads,
                false,
                &mut dq_rot[t * q_dim..(t + 1) * q_dim],
            );
            self.apply_rope_pos(
                t,
                self.num_kv_heads,
                false,
                &mut k_rot[t * kv_dim..(t + 1) * kv_dim],
            );
            self.apply_rope_pos(
                t,
                self.num_kv_heads,
                false,
                &mut dk_rot[t * kv_dim..(t + 1) * kv_dim],
            );
        }

        let scale = self.scale() as f64;
        let gqa_group = self.num_q_heads / self.num_kv_heads;
        y.fill(0.0);
        dy.fill(0.0);

        let mut scores = vec![0.0f64; seq_len];
        let mut dscores = vec![0.0f64; seq_len];
        let mut probs = vec![0.0f64; seq_len];

        for qh in 0..self.num_q_heads {
            let kvh = qh / gqa_group;
            for t in 0..seq_len {
                let valid = if self.causal { t + 1 } else { seq_len };
                let qt = &q_rot[t * q_dim + qh * HEAD_DIM..t * q_dim + (qh + 1) * HEAD_DIM];
                let dqt = &dq_rot[t * q_dim + qh * HEAD_DIM..t * q_dim + (qh + 1) * HEAD_DIM];

                let mut max_s = f64::NEG_INFINITY;
                for j in 0..valid {
                    let kj = &k_rot[j * kv_dim + kvh * HEAD_DIM..j * kv_dim + (kvh + 1) * HEAD_DIM];
                    let dkj =
                        &dk_rot[j * kv_dim + kvh * HEAD_DIM..j * kv_dim + (kvh + 1) * HEAD_DIM];
                    let mut dot = 0.0f64;
                    let mut ddot = 0.0f64;
                    for d in 0..HEAD_DIM {
                        dot += (qt[d] as f64) * (kj[d] as f64);
                        ddot += (dqt[d] as f64) * (kj[d] as f64) + (qt[d] as f64) * (dkj[d] as f64);
                    }
                    let s = dot * scale;
                    scores[j] = s;
                    dscores[j] = ddot * scale;
                    if s > max_s {
                        max_s = s;
                    }
                }

                let mut sum_exp = 0.0f64;
                for j in 0..valid {
                    probs[j] = (scores[j] - max_s).exp();
                    sum_exp += probs[j];
                }
                let inv_sum = 1.0 / sum_exp;
                let mut expected_ds = 0.0f64;
                for j in 0..valid {
                    probs[j] *= inv_sum;
                    expected_ds += probs[j] * dscores[j];
                }

                let out_t = &mut y.row_mut(t)[qh * HEAD_DIM..(qh + 1) * HEAD_DIM];
                let dout_t = &mut dy.row_mut(t)[qh * HEAD_DIM..(qh + 1) * HEAD_DIM];
                for j in 0..valid {
                    let p = probs[j] as f32;
                    let dp = (probs[j] * (dscores[j] - expected_ds)) as f32;
                    let vj = &v_raw[j * kv_dim + kvh * HEAD_DIM..j * kv_dim + (kvh + 1) * HEAD_DIM];
                    let dvj =
                        &dv_raw[j * kv_dim + kvh * HEAD_DIM..j * kv_dim + (kvh + 1) * HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        out_t[d] += p * vj[d];
                        dout_t[d] += dp * vj[d] + p * dvj[d];
                    }
                }
            }
        }
    }

    fn backward(
        &self,
        _backend: &FoundryBackend,
        dy: &TensorView<'_>,
        cache: &Self::Cache,
        grads: &mut ParamGradSlice<'_>,
        dx: &mut TensorMut<'_>,
    ) {
        let seq_len = cache.seq_len;
        let q_dim = self.q_dim();
        let kv_dim = self.kv_dim();
        assert_eq!(dy.rows, seq_len);
        assert_eq!(dy.cols, q_dim);
        assert_eq!(dx.rows, seq_len);
        assert_eq!(dx.cols, self.input_cols());
        assert!(grads.is_empty());

        let mut dq_rot = vec![0.0f32; seq_len * q_dim];
        let mut dk_rot = vec![0.0f32; seq_len * kv_dim];
        let mut dv_raw = vec![0.0f32; seq_len * kv_dim];
        let mut dp_buf = vec![0.0f64; seq_len];

        let scale = self.scale();
        let gqa_group = self.num_q_heads / self.num_kv_heads;

        for qh in 0..self.num_q_heads {
            let kvh = qh / gqa_group;
            let prob_head = &cache.probs[qh * seq_len * seq_len..(qh + 1) * seq_len * seq_len];
            for t in 0..seq_len {
                let valid = if self.causal { t + 1 } else { seq_len };
                let dout_t = &dy.row(t)[qh * HEAD_DIM..(qh + 1) * HEAD_DIM];
                let p_row = &prob_head[t * seq_len..t * seq_len + valid];

                let mut sum_p_dp = 0.0f64;
                for j in 0..valid {
                    let p = p_row[j];
                    let vj = &cache.v_raw
                        [j * kv_dim + kvh * HEAD_DIM..j * kv_dim + (kvh + 1) * HEAD_DIM];
                    let dvj =
                        &mut dv_raw[j * kv_dim + kvh * HEAD_DIM..j * kv_dim + (kvh + 1) * HEAD_DIM];
                    let mut dp = 0.0f64;
                    for d in 0..HEAD_DIM {
                        dp += (dout_t[d] as f64) * (vj[d] as f64);
                        dvj[d] += p * dout_t[d];
                    }
                    dp_buf[j] = dp;
                    sum_p_dp += (p as f64) * dp;
                }

                let qt = &cache.q_rot[t * q_dim + qh * HEAD_DIM..t * q_dim + (qh + 1) * HEAD_DIM];
                let dqt = &mut dq_rot[t * q_dim + qh * HEAD_DIM..t * q_dim + (qh + 1) * HEAD_DIM];
                for j in 0..valid {
                    let ds = ((p_row[j] as f64) * (dp_buf[j] - sum_p_dp)) as f32 * scale;
                    let kj = &cache.k_rot
                        [j * kv_dim + kvh * HEAD_DIM..j * kv_dim + (kvh + 1) * HEAD_DIM];
                    let dkj =
                        &mut dk_rot[j * kv_dim + kvh * HEAD_DIM..j * kv_dim + (kvh + 1) * HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        dqt[d] += ds * kj[d];
                        dkj[d] += ds * qt[d];
                    }
                }
            }
        }

        for t in 0..seq_len {
            let dqt = &mut dq_rot[t * q_dim..(t + 1) * q_dim];
            let dkt = &mut dk_rot[t * kv_dim..(t + 1) * kv_dim];
            self.apply_rope_pos(t, self.num_q_heads, true, dqt);
            self.apply_rope_pos(t, self.num_kv_heads, true, dkt);

            let dxr = dx.row_mut(t);
            dxr[..q_dim].copy_from_slice(dqt);
            dxr[q_dim..q_dim + kv_dim].copy_from_slice(dkt);
            dxr[q_dim + kv_dim..].copy_from_slice(&dv_raw[t * kv_dim..(t + 1) * kv_dim]);
        }
    }
}
