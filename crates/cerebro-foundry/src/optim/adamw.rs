//! `f64`-Accumulated Global Gradient Norm Clipping, Decoupled `AdamW`, Cosine Warmup Schedule,
//! and Hybrid `Muon + AdamW` Parameter Router (`CHARTER.md` `D24`, `RFC-KLM-02` §2, `MSG-047` §2).

use crate::{
    backend::FoundryBackend,
    optim::muon::{should_route_to_muon, MuonConfig, MuonMatrixState, MuonWorkspace, ParamRole},
};

/// Accumulate global L2 gradient norm across all parameter slices in `f64` and clip in-place to `max_norm`.
/// Returns the unclipped `f64` global L2 norm.
pub fn clip_grad_norm_f64(grad_slices: &mut [&mut [f32]], max_norm: f64) -> f64 {
    let mut sum_sq = 0.0f64;
    for sl in grad_slices.iter() {
        for &g in sl.iter() {
            let gf = g as f64;
            sum_sq += gf * gf;
        }
    }
    let total_norm = sum_sq.sqrt();
    if max_norm > 0.0 && total_norm > max_norm && total_norm.is_finite() {
        let scale = (max_norm / (total_norm + 1e-12)) as f32;
        for sl in grad_slices.iter_mut() {
            for g in sl.iter_mut() {
                *g *= scale;
            }
        }
    }
    total_norm
}

#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.01,
        }
    }
}

#[derive(Debug, Clone)]
pub struct AdamWState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step_count: u64,
    pub apply_weight_decay: bool,
}

impl AdamWState {
    pub fn new(len: usize, apply_weight_decay: bool) -> Self {
        Self {
            m: vec![0.0f32; len],
            v: vec![0.0f32; len],
            step_count: 0,
            apply_weight_decay,
        }
    }

    pub fn step(&mut self, cfg: &AdamWConfig, lr: f32, params: &mut [f32], grads: &[f32]) {
        assert_eq!(params.len(), self.m.len());
        assert_eq!(grads.len(), self.m.len());
        self.step_count += 1;

        let b1 = cfg.beta1 as f64;
        let b2 = cfg.beta2 as f64;
        let t = self.step_count as i32;
        let corr1 = 1.0 / (1.0 - b1.powi(t));
        let corr2 = 1.0 / (1.0 - b2.powi(t));
        let eps = cfg.eps as f64;
        let lr64 = lr as f64;
        let decay_keep = if self.apply_weight_decay {
            1.0 - lr64 * (cfg.weight_decay as f64)
        } else {
            1.0
        };

        for i in 0..params.len() {
            let g = grads[i] as f64;
            let m_new = b1 * (self.m[i] as f64) + (1.0 - b1) * g;
            let v_new = b2 * (self.v[i] as f64) + (1.0 - b2) * g * g;
            self.m[i] = m_new as f32;
            self.v[i] = v_new as f32;

            let m_hat = m_new * corr1;
            let v_hat = v_new * corr2;
            let upd = m_hat / (v_hat.sqrt() + eps);
            params[i] = ((params[i] as f64) * decay_keep - lr64 * upd) as f32;
        }
    }
}

/// Linear warmup + cosine annealing learning-rate schedule.
#[derive(Debug, Clone, Copy)]
pub struct CosineLrSchedule {
    pub base_lr: f32,
    pub min_lr_ratio: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl CosineLrSchedule {
    pub fn new(base_lr: f32, min_lr_ratio: f32, warmup_steps: usize, total_steps: usize) -> Self {
        Self {
            base_lr,
            min_lr_ratio: min_lr_ratio.clamp(0.0, 1.0),
            warmup_steps,
            total_steps: total_steps.max(1),
        }
    }

    #[inline]
    pub fn lr_at(&self, step: usize) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            return self.base_lr * ((step + 1) as f32) / (self.warmup_steps as f32);
        }
        let denom = self.total_steps.saturating_sub(self.warmup_steps).max(1) as f64;
        let prog = ((step.saturating_sub(self.warmup_steps)) as f64 / denom).min(1.0);
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * prog).cos());
        let ratio = (self.min_lr_ratio as f64) + (1.0 - (self.min_lr_ratio as f64)) * cosine;
        (self.base_lr as f64 * ratio) as f32
    }
}

/// Descriptor of a registered parameter slice in [`HybridOptimizer`].
#[derive(Debug, Clone)]
pub struct HybridParamSpec {
    pub name: String,
    pub len: usize,
    pub role: ParamRole,
    pub apply_weight_decay: bool,
}

impl HybridParamSpec {
    pub fn internal_2d(name: impl Into<String>, rows: usize, cols: usize) -> Self {
        Self {
            name: name.into(),
            len: rows * cols,
            role: ParamRole::InternalHidden2D { rows, cols },
            apply_weight_decay: true,
        }
    }

    pub fn readout_or_embed(name: impl Into<String>, len: usize, apply_weight_decay: bool) -> Self {
        Self {
            name: name.into(),
            len,
            role: ParamRole::EmbeddingOrReadout,
            apply_weight_decay,
        }
    }

    pub fn vector_or_tap(name: impl Into<String>, len: usize, apply_weight_decay: bool) -> Self {
        Self {
            name: name.into(),
            len,
            role: ParamRole::VectorOrSmallTap,
            apply_weight_decay,
        }
    }

    #[inline]
    pub fn uses_muon(&self) -> bool {
        should_route_to_muon(self.role)
    }
}

#[derive(Debug, Clone)]
enum SlotState {
    Muon(MuonMatrixState),
    AdamW(AdamWState),
}

/// Unified `Muon + f64-clipped AdamW` hybrid optimizer enforcing `MSG-047` §2 parameter routing.
#[derive(Debug, Clone)]
pub struct HybridOptimizer {
    pub muon_cfg: MuonConfig,
    pub adamw_cfg: AdamWConfig,
    pub max_grad_norm: f64,
    specs: Vec<HybridParamSpec>,
    states: Vec<SlotState>,
    ws: MuonWorkspace,
}

impl HybridOptimizer {
    pub fn new(
        specs: Vec<HybridParamSpec>,
        muon_cfg: MuonConfig,
        adamw_cfg: AdamWConfig,
        max_grad_norm: f64,
    ) -> Self {
        let mut ws = MuonWorkspace::new();
        let mut states = Vec::with_capacity(specs.len());
        for sp in &specs {
            if should_route_to_muon(sp.role) {
                let ParamRole::InternalHidden2D { rows, cols } = sp.role else {
                    unreachable!();
                };
                assert_eq!(sp.len, rows * cols);
                ws.reserve_for_shape(rows, cols);
                states.push(SlotState::Muon(MuonMatrixState::new(rows, cols)));
            } else {
                states.push(SlotState::AdamW(AdamWState::new(
                    sp.len,
                    sp.apply_weight_decay,
                )));
            }
        }
        Self {
            muon_cfg,
            adamw_cfg,
            max_grad_norm,
            specs,
            states,
            ws,
        }
    }

    #[inline]
    pub fn specs(&self) -> &[HybridParamSpec] {
        &self.specs
    }

    pub fn muon_param_names(&self) -> Vec<&str> {
        self.specs
            .iter()
            .filter(|s| s.uses_muon())
            .map(|s| s.name.as_str())
            .collect()
    }

    pub fn adamw_param_names(&self) -> Vec<&str> {
        self.specs
            .iter()
            .filter(|s| !s.uses_muon())
            .map(|s| s.name.as_str())
            .collect()
    }

    /// Clip global gradient L2 norm in `f64` and step every parameter buffer with `Muon` or `AdamW`.
    /// Returns the unclipped `f64` global gradient norm.
    pub fn step(
        &mut self,
        backend: &FoundryBackend,
        lr: f32,
        params: &mut [&mut [f32]],
        grads: &mut [&mut [f32]],
    ) -> f64 {
        assert_eq!(params.len(), self.states.len());
        assert_eq!(grads.len(), self.states.len());

        let grad_norm = clip_grad_norm_f64(grads, self.max_grad_norm);

        for ((st, p_sl), g_sl) in self
            .states
            .iter_mut()
            .zip(params.iter_mut())
            .zip(grads.iter())
        {
            match st {
                SlotState::Muon(m_st) => {
                    m_st.step(backend, &mut self.ws, &self.muon_cfg, lr, p_sl, g_sl);
                }
                SlotState::AdamW(a_st) => {
                    a_st.step(&self.adamw_cfg, lr, p_sl, g_sl);
                }
            }
        }
        grad_norm
    }
}
