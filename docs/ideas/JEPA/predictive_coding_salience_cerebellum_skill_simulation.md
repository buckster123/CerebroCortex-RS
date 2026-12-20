# RFC-JEPA-03: Predictive-Coding Salience, Prospective Lookahead & Cerebellum Simulation

**Exact Modules Touched:**
* `crates/cerebro/src/engines/thalamus.rs` (`GatingEngine` — salience gating)
* `crates/cerebro/src/engines/amygdala.rs` (`AffectEngine` — emotional salience / arousal)
* `crates/cerebro/src/engines/prefrontal.rs` (`ExecutiveEngine` — `MemoryType::Prospective` intentions: `store_intention`, `list_intentions`)
* `crates/cerebro/src/engines/cerebellum.rs` (`ProceduralEngine` — `find_relevant_procedures`, `record_procedure_outcome`)
* `crates/cerebro/src/engines/dream.rs` (`DreamEngine` — Phase 8 Skill Competition)
* `crates/cerebro/src/vision.rs` (`describe_image` / `search_vision` cross-modal bridge)

---

## 1. Slice J3: Predictive-Coding Surprise in `GatingEngine` (`thalamus.rs`) & `AffectEngine` (`amygdala.rs`)

Look at the `remember` pipeline in `ARCHITECTURE.md`:
$$\text{Thalamus (salience gate)} \longrightarrow \text{Amygdala (emotion)} \longrightarrow \text{Temporal (concepts)} \longrightarrow \text{Hippocampus / Association}$$

Right now, `GatingEngine` (`engines/thalamus.rs`) and `AffectEngine` (`engines/amygdala.rs`) inspect the incoming text/metadata before storage. Once `fastembed` computes the 384-dim embedding $s_t$ for the incoming memory in `CerebroCortex::remember` (`cortex.rs`), we can compute **Neuro-Inspired Predictive Coding Surprise** in `< 0.15 ms`:

### 1.1 Per-Agent Working Trajectory Ring Buffer
Inside `CerebroCortex` (`cortex.rs`), hold a lightweight in-memory `HashMap<Option<AgentId>, VecDeque<(DateTime<Utc>, Vec<f32>)>>` capped at the last $W = 4$ `remember()` embeddings per agent:

1. Compute recency-weighted context vector $\bar{s}_{\text{ctx}}$ ($\tau_w = 300\text{ s}$ half-life):
   $$\bar{s}_{\text{ctx}} = \text{Normalize}\left( \sum_{j=1}^{W} \exp\left(-\frac{\Delta t_j}{300.0}\right) s_{t-j} \right)$$
2. Predict expected next state hypotheses:
   $$\{\hat{s}_t^{(1)}, \dots, \hat{s}_t^{(K)}\} = P_\theta(\bar{s}_{\text{ctx}}, \text{TemporalNext})$$
3. Measure minimum cosine prediction error across heads:
   $$e_t = 1.0 - \max_{k \in \{1..K\}} \left(\hat{s}_t^{(k)} \cdot s_t\right)$$
4. Convert to standardized surprise $z$-score against rolling `ema_surprise` ($\mu_e$) and `var_surprise` ($\sigma_e^2$):
   $$z_{\text{surprise}} = \text{clamp}\left(\frac{e_t - \mu_e}{\sqrt{\sigma_e^2 + 10^{-5}}}, -2.0, +3.0\right)$$

### 1.2 Bounded Modulation Rules (Active Only When `step_count >= 100`)
* **`GatingEngine` (`thalamus.rs`) Salience Adjustment:**
  $$\text{salience} = \text{clamp}\Big(\text{base\_salience} + \kappa_{\text{sal}} \cdot \tanh(0.5 \cdot z_{\text{surprise}}),\; 0.05,\; 1.0\Big), \quad \kappa_{\text{sal}} = 0.18$$
  * Repetitive status/log lines ($z_{\text{surprise}} < -1.0$) get gently dampened so `MemoryLayer::Sensory` / `Working` pruning in Dream Phase 5 cleans them up faster.
  * Genuine causal surprises—like a terse compiler error or unexpected output shift in the middle of a smooth workflow ($z_{\text{surprise}} > +1.5$)—spike in salience and earn stronger initial `StrengthState` / `fsrs_stability`.
* **`AffectEngine` (`amygdala.rs`) Arousal Boost:**
  Surprise increases physiological arousal regardless of positive/negative valence:
  $$\text{arousal} = \text{clamp}\Big(\text{base\_arousal} + 0.15 \cdot \max(0.0, z_{\text{surprise}}),\; 0.0,\; 1.0\Big)$$

---

## 2. Slice J3b: Anticipatory Intentions in `ExecutiveEngine` (`engines/prefrontal.rs`)

In `CerebroCortex-RS`, `engines/prefrontal.rs` is `ExecutiveEngine`, managing `MemoryType::Prospective` intentions (`store_intention`, `list_intentions`, `resolve_intention`).

* When checking active intentions during `recall`, `session_recall`, or `episode_add_step`, `ExecutiveEngine` can evaluate candidate unresolved `Prospective` embeddings $s_{\text{intent}}$ against **both** current vector $s_t$ and the 1-step JEPA trajectory prediction $\{\hat{s}_{t+1}^{(k)}\} = P_\theta(\bar{s}_{\text{ctx}}, \text{TemporalNext})$.
* If an unresolved intention matches $\max_k \cos(\hat{s}_{t+1}^{(k)}, s_{\text{intent}}) \ge 0.80$ (within `VisibilityScope`), include it in relevant context results so the agent catches preconditions *before* taking the irreversible step!

---

## 3. Slice J4: Action-Conditioned `ProceduralEngine` (`engines/cerebellum.rs`)

`CerebroCortex-RS` exposes four procedural MCP tools backed by `ProceduralEngine` (`engines/cerebellum.rs`) and Dream Phase 8 (`⑧ Skill Competition`):
* `store_procedure`
* `list_procedures`
* `find_relevant_procedures`
* `record_procedure_outcome`

Dream Phase 8 ranks same-niche rival procedures by **Wilson lower bound**, crowning a `skill_champion`. However, Wilson score is context-agnostic within a niche: it cannot distinguish *when* Contender B outperforms Champion A in a specific sub-environment.

### 3.1 Action-Conditioned Predictor (`cerebellum_v1` in `jepa_models`)
Define a compact action-conditioned predictor taking concatenated `(task_context_embedding, procedure_embedding)` ($384 + 384 = 768 \rightarrow 512$):

$$P_\phi(s_{\text{ctx}}, s_{\text{proc}}) \longrightarrow \Big(\hat{s}_{\text{outcome}} \in \mathbb{S}^{383},\; \hat{p}_{\text{win}} \in (0, 1)\Big)$$

* **Zero-Friction Supervision from `record_procedure_outcome`:**
  Whenever an agent calls `record_procedure_outcome` (which already logs to SQLite / `audit_log` and updates the procedure win/loss ledger), capture `(recent_context_vec, procedure_vec, binary_win_loss, optional_outcome_memory_vec)`.
* **Training:** During `DreamEngine` Phase 8 (`Skill Competition`, already algorithmic!), run a `< 50 ms` mini-batch update on `cerebellum_v1` using Binary Cross-Entropy on $\hat{p}_{\text{win}}$ + InfoNCE on $\hat{s}_{\text{outcome}}$ (when outcome memory vectors exist).
* **Inference Inside `find_relevant_procedures` (Zero MCP Schema Change!):**
  When `find_relevant_procedures` ranks candidate `MemoryType::Procedural` nodes for a query context $s_q$:
  1. Run a batched forward pass of $P_\phi(s_q, s_{\text{proc}})$ over the top-$M$ ($M \le 10$) candidate procedures (**< 0.3 ms**).
  2. Blend the global Darwinian Wilson lower bound $W_{\text{wilson}}$ with context-conditioned predicted success $\hat{p}_{\text{win}}$:
     $$\text{proc\_rank\_boost} = (1 - \beta_{\text{sim}}) \cdot W_{\text{wilson}} + \beta_{\text{sim}} \cdot \hat{p}_{\text{win}}(s_q, s_{\text{proc}})$$
     where $\beta_{\text{sim}} \in [0.0, 0.35]$ scales smoothly with total recorded procedure outcomes ($\beta_{\text{sim}} = 0$ until $\ge 50$ outcomes exist).
  * **Result:** All **67 MCP tool schemas and verbatim Python descriptions in `cerebro-mcp/src/tools.rs` stay 100% untouched**, while `find_relevant_procedures` becomes context-aware!

---

## 4. Slice J4b: Optional Text-to-Vision Latent Bridge (`vision.rs`)

For visual memories processed through `ingest.rs` / `vision.rs` (`describe_image`, `search_vision`), SQLite holds paired 384-dim BGE text embeddings and 512-dim CLIP image embeddings. A lightweight $384 \rightarrow 512$ predictor (`vision_bridge_v1`, ~1.2 MB) trained during Dream Phase 1 allows pure text-graph spreading activation to project latent queries directly into `search_vision` space without requiring extra VLM calls.