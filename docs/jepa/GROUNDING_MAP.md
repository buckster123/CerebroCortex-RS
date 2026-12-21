# Micro-JEPA Grounding Map & Post-`S2` Contract (`J0`)

> **Status:** Locked Pre-Implementation Contract for Slices `J1`–`J4` (`main` @ `a27a23e`)  
> **Source Specs:** [`docs/ideas/JEPA/*`](../ideas/JEPA/) + [`docs/MAKEOVER_REVIEW_AND_JEPA_PLAN.md`](../MAKEOVER_REVIEW_AND_JEPA_PLAN.md) (`PF-01..PF-10`) + [`docs/reviews/2026-12-21-FULL-REVIEW.md`](../reviews/2026-12-21-FULL-REVIEW.md) (`J-M1..J-M6`, `J-S1..J-S5`)

---

## 1. Confirmed Post-`S2` Workspace Seams

| Subsystem | Live File & Signature | Micro-JEPA Hook (`J1`–`J4`) |
| :--- | :--- | :--- |
| **Config (`config.rs`)** | `pub struct Config { pub db_path, pub anthropic_key, pub embed_model }` (`EMBEDDING_DIM = 384`) | Add `jepa_enabled: bool` (`CEREBRO_JEPA_ENABLED`, default `true`), `jepa_min_steps: u64` (`CEREBRO_JEPA_MIN_STEPS`, default `32`), `jepa_recall_seeds_per_head: usize` (`CEREBRO_JEPA_RECALL_SEEDS`, default `2`), `jepa_surprise_gain: f32` (`CEREBRO_JEPA_SURPRISE_GAIN`, default `0.18`), `jepa_offline_rem: bool` (`CEREBRO_JEPA_OFFLINE_REM`, default `true`). |
| **SQLite (`storage/sqlite/`)** | Submodules `mod.rs`, `schema.rs`, `memories.rs`, `links.rs`, `episodes.rs`, `lifecycle.rs` (`get_embeddings_by_ids(&[MemoryId], 384)` already live) | Add `storage/sqlite/jepa.rs`: idempotent `jepa_models` + `procedure_outcomes` DDL in `schema.rs`; `load_jepa_model`, `save_jepa_model`, `jepa_step_counts`, `record_procedure_outcome_sample`, `list_procedure_outcome_samples`, `harvest_jepa_replay_pairs`. |
| **Vector (`storage/vector.rs`)** | `pub async fn search_by_vector(&self, query_vec: &[f32], k: usize, scope_sql: &str, scope_params: &[String])` (`vec0` with `distance_metric=cosine`, `C-01` closed) | Channel B queries `search_by_vector` per predicted head $\hat{s}_y^{(1..3)}$ with caller's exact `VisibilityScope::sql_filter()`. |
| **Coordinator (`storage/mod.rs`)** | `StorageCoordinator::refresh_graph(&mut self)` checks `PRAGMA data_version != graph_data_version` | Track `jepa_step_counts: HashMap<String, i64>` alongside `graph_data_version` inside `StorageCoordinator` (`PF-07` / `J-S1`) so cross-process `DreamEngine` commits hot-reload `JepaRegistry` without being swallowed by `graph_data_version`. |
| **Cortex (`cortex.rs`)** | `CerebroCortex` shared via `Arc<CerebroCortex>`; `embed_lockfree(&self, text)` runs outside `storage: RwLock` | Hold `pub jepa: std::sync::RwLock<Arc<JepaRegistry>>` (nanosecond `Arc::clone`, never held across `.await`) + `trajectory: std::sync::Mutex<TrajectoryBuffer>` ($W=4$ per-agent ring buffer, `Δt <= 1800s`). |
| **Spreading & Score (`activation/`)** | `spread_events(graph, seeds, visible_nodes)` & `recall_score(vector_sim, base_level, associative, fsrs, salience)` (`0.35/0.30/0.20/0.15`) | Multiply Channel B spreading seed weights by $\gamma_{\text{mat}}$ (`J-S2`), and pass `effective_vector_sim(m) = max(cos(s_q, s_m), gamma_mat * max_k cos(y_hat_k, s_m))` into `recall_score`'s `vector_sim` slot (`activation_fixtures` stays bit-identical at `step_count == 0`). |
| **Thalamus & Amygdala (`engines/`)** | `thalamus.assign_layer(salience, mtype)`, `thalamus.initial_stability(salience)` (`pub(crate)` -> `pub`) | Post-`embed_lockfree` `$z_{\text{surprise}}$` modulates `node.salience` **only** when `explicit_salience.is_none()`, boosts `node.emotional_intensity`, and re-derives `node.layer` + `node.strength.stability` (`PF-06`). |
| **Executive (`engines/prefrontal.rs`)** | Lifted `ExecutiveEngine::{store_intention, list_intentions, resolve_intention}` (`S2b`) | Add `anticipatory_intentions(cortex, &scope, threshold)` matching unresolved `Prospective` embeddings against 1-step $P_\theta(\bar{s}_{\text{ctx}}, \text{TemporalNext})$ hypotheses ($\cos \ge 0.80$). |
| **Cerebellum (`engines/cerebellum.rs`)** | Lifted `ProceduralEngine::{store_procedure, find_relevant_procedures, record_outcome}` (`S2b`) | Log `(procedure_id, agent_id, context_vec, proc_vec, success)` into `procedure_outcomes` (`J-S4`); blend BCE-with-logits `cerebellum_v1` $\hat{p}_{\text{win}}$ with Wilson LB inside `find_relevant_procedures` (`J4`). |
| **Dream (`engines/dream.rs`)** | 8-phase `DreamEngine::run_cycle`: `① sws_replay` (`episodes.consolidated` watermark live), `⑥ skill_competition`, `⑦ pruning`, `⑧ rem_recombination` | Phase 1 trains `associative_v1` (+ optional `vision_bridge_v1`) and calibrates $(\mu_e, \sigma_e^2)$; Phase 6 trains `cerebellum_v1`; Phase 8 runs zero-LLM 2-hop latent REM rollouts (`layer != 'sensory'`, stamping `last_traversed: Some(Utc::now())`, `PF-03`). |

---

## 2. Locked Binary & Tensor Specifications (`J1`)

### 2.1 8-Slot `TransitionCondition` (`PF-04`)

```rust
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransitionCondition {
    TemporalNext      = 0, // Consecutive EpisodeStep (m_t -> m_{t+1})
    CausalLink        = 1, // AssociativeLink (Causal / Temporal / Supports)
    CoActivated       = 2, // High-weight Semantic / Contextual / Affective link
    ProceduralEffect  = 3, // Context -> Procedure / Outcome transition
    SchemaAbstraction = 4, // Episodic source -> Schematic principle (DerivedFrom)
    AnalogicalBridge  = 5, // 2nd hop of Dream Phase 8 latent REM rollout
    Reserved6         = 6, // Reserved slot (keeps E_c = 8 x 32 = 256 fixed)
    Reserved7         = 7, // Reserved slot
}
```

### 2.2 `MicroJepaPredictor` Exact Parameter Count (`1,331,587` `f32` = `5,326,348` payload bytes)

For default dimensions `(D = 384, D_c = 32, C = 8, H = 512, K = 3)`:

1. $E_c \in \mathbb{R}^{8 \times 32}$ (`256`)
2. $W_1 \in \mathbb{R}^{512 \times 416}$, $b_1 \in \mathbb{R}^{512}$, $\gamma_1, \beta_1 \in \mathbb{R}^{512}$ (`213,504 + 1,024 = 214,528`)
3. $W_2 \in \mathbb{R}^{512 \times 512}$, $b_2 \in \mathbb{R}^{512}$, $\gamma_2, \beta_2 \in \mathbb{R}^{512}$ (`262,656 + 1,024 = 263,680`)
4. $W_3 \in \mathbb{R}^{512 \times 512}$ (`262,144`)
5. Per head $k \in \{0, 1, 2\}$: $W_{\text{out}}^{(k)} \in \mathbb{R}^{384 \times 512}$, $b_{\text{out}}^{(k)} \in \mathbb{R}^{384}$, $\alpha_k \in \mathbb{R}$ (`3 * 196,993 = 590,979`, initialized $\alpha_k = 0.25$)
6. **Total:** `256 + 214,528 + 263,680 + 262,144 + 590,979 = 1,331,587` `f32` parameters.

### 2.3 `CJEP` 32-Byte Little-Endian Binary Header

| Byte Offset | Type | Value | Meaning |
| :--- | :--- | :--- | :--- |
| `0..4` | `[u8; 4]` | `*b"CJEP"` | Magic identifier |
| `4..8` | `u32` LE | `1` | `arch_version` (`1` = `MicroJepaPredictor`, `2` = `CerebellumPredictor`, `3` = `LinearBridge`) |
| `8..12` | `u32` LE | `384` (or `in_dim`) | `embed_dim` |
| `12..16` | `u32` LE | `512` | `hidden_dim` |
| `16..20` | `u32` LE | `3` (or `out_dim`) | `num_heads` (for `arch_version == 1`) |
| `20..24` | `u32` LE | `32` (`8` conds) | `cond_dim` |
| `24..28` | `u32` LE | `param_count` | Exact `f32` count (`payload.len() == param_count * 4`) |
| `28..32` | `u32` LE | FNV-1a `u32` | Checksum over `bytes[32..]` payload |

---

## 3. Mandatory Numerical & Wire Invariants (`J-M1..J-M6`, `J-S1..J-S5`)

1. **`J-M1` (InfoNCE Log-Sum-Exp & Unit-Norm Sanitization):** L2-normalize all harvested `(s_x, s_y)` pairs on load (skip if $\|s\|_2 < 10^{-6}$); subtract row max-logit $m_i = \max_{j: M_{ij}=1} z_{ij}$ before `exp` at $\tau = 0.07$; skip/merge batches with $B_{\text{eff}} < 8$; floor `weight_sum.max(1e-8)`.
2. **`J-M2` (Leaky WTA & Day-0 Diversity Margin):** Use **leaky WTA** ($0.90$ on winner $k_i^*$, $0.05$ on each non-winner head, plus optional $5\%$ exploration) so non-winner heads never die; set $m_{\text{div}} = 0.85$ (above Day-0 $\alpha_k = 0.25$ skip-gate cosine) and apply repulsion gradient only to non-winner heads against detached winner $\hat{s}_y^{(k_i^*)}$.
3. **`J-M3` (Clamped L2-Projection Jacobian):** In forward L2 normalization $\hat{y} = \tilde{y} / \max(\|\tilde{y}\|_2, 10^{-6})$, emit exact zero gradient $\frac{\partial \mathcal{L}}{\partial \tilde{y}} = \mathbf{0}$ whenever $\|\tilde{y}\|_2 \le 10^{-6}$.
4. **`J-M4` (Centered Two-Pass LayerNorm & Clamped SiLU):** Compute $\sigma^2 = \frac{1}{H}\sum (x_i - \mu)^2$ ($\epsilon = 10^{-5}$) with exact 3-term analytical backward pass; clamp SiLU pre-activation to `[-80.0, 80.0]` before `(-x).exp()`.
5. **`J-M5` (Trajectory Ring Buffer & Surprise Floor):** Evict trajectory entries older than `1800s` (`Δt.max(0.0)`), skip surprise when pre-norm context $\|\sum w_j s_{t-j}\|_2 < 10^{-4}$, floor $\sigma_e$ at `0.05` ($\sqrt{\sigma_e^2 + 0.0025}$), and calibrate $(\mu_e, \sigma_e^2)$ during Dream Phase 1 (zero 5 MB BLOB writes on `remember()`).
6. **`J-M6` (`cerebellum_v1` Stable BCE-With-Logits):** Compute $\max(z, 0) - z y + \ln(1 + e^{-|z|})$ directly on raw pre-sigmoid logits with analytical gradient $\sigma(z) - y$.
7. **`J-S2` & `J-S3` (Maturity Scaling):** Normalize $\gamma_{\text{mat}}$ loss factor against $\ln(B_{\text{eff}})$ (stored or clamped $\ge \ln(8)$) and scale Channel B spreading seeds by $\gamma_{\text{mat}}$.
8. **`J-S5` (Lucida Forward-Compatibility):** Emit additive JEPA telemetry at top level of `/stats` (`"jepa": { ... }`) — **never** inside `"by_type"` (`ui-slint` parses `"by_type"` values as `i64`); keep `RecallTrace.seeds` and `.activated` as `[[id, score], ...]` 2-tuples (add `#[serde(default)] pub jepa_seeds: Vec<(String, f32)>` as a sibling field); add JEPA phase counters to `phaseEffects(p)` in `ui-web/app.js`.
