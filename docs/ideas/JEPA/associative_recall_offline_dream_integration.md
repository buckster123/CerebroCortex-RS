# RFC-JEPA-02: "Inward JEPA" Associative Recall & Offline Dream Loop

**Exact Modules Touched:**
* `crates/cerebro/src/cortex.rs` (`CerebroCortex::recall`)
* `crates/cerebro/src/storage/vector.rs` (`VectorStore` ANN seed queries)
* `crates/cerebro/src/activation/spreading.rs` (Collins & Loftus 2-hop BFS seed frontier)
* `crates/cerebro/src/activation/mod.rs` (`recall_score()` weighted blend)
* `crates/cerebro/src/engines/dream.rs` (`DreamEngine` Phase 1 SWS Replay & Phase 6 REM Recombination)
* `crates/cerebro/src/engines/association.rs` (`LinkEngine` for minting REM associative links)

---

## 1. Solving the "Cold Entry Node" Problem in `CerebroCortex::recall`

Currently, `CerebroCortex::recall` embeds the query via `fastembed` ($s_q \in \mathbb{R}^{384}$), pulls cosine ANN seeds from `VectorStore` (`storage/vector.rs`), expands up to 50 nodes via 2-hop spreading activation (`activation/spreading.rs`, $0.6$ decay/hop, $0.05$ threshold), and ranks candidates via `activation::recall_score()`:

$$\text{score} = 0.35 \times \text{vector\_sim} + 0.30 \times \text{actr\_norm} + 0.20 \times \text{fsrs} + 0.15 \times \text{salience}$$

If a causally/temporally critical target memory $M_{\text{target}}$ shares zero surface vocabulary with query $q$ (e.g., symptom query $\rightarrow$ root-cause fix stored in a separate step) and its intermediate bridge node fell outside top-$K$ cosine seeds or was pruned in Dream Phase 5, `VectorStore` misses the island and `spreading.rs` never reaches $M_{\text{target}}$.

### Dual-Channel Phantom-Hop Seeding

When `jepa.is_ready()` (`step_count >= config.jepa_min_steps` and `VectorStore` sqlite-vec is active):

1. **Channel A — Direct Semantic Seeds (Existing):**
   Query `VectorStore` with $s_q$ filtered by `VisibilityScope` (`types.rs`).
2. **Channel B — JEPA Predictive Seeds (New):**
   Compute $\{\hat{s}_y^{(1)}, \hat{s}_y^{(2)}, \hat{s}_y^{(3)}\} = P_\theta(s_q, \text{CausalLink})$ (< 0.15 ms).
   For each head $k \in \{1..3\}$, query `VectorStore` for top-$K_{\text{pred}}$ (`default = 2`) nearest neighbors **carrying the exact same `VisibilityScope` SQL `AND` fragment**.
3. **Unified Spreading Frontier (`activation/spreading.rs`):**
   Merge Channel A and Channel B seed `MemoryId`s (deduplicated, keeping max initial seed activation) before running the existing 2-hop, 50-node cap Collins & Loftus BFS over `GraphStore`!

### Confidence-Discounted `effective_vector_sim` for `activation::recall_score()`

To preserve exact `SCORE_WEIGHT_*` constants in `config.rs` (`0.35 / 0.30 / 0.20 / 0.15`) and guarantee **zero regression on `cargo test activation_fixtures`**, we feed `effective_vector_sim` into the `vector_sim` slot of `recall_score()`:

$$\gamma_{\text{mat}} = 0.85 \cdot \left(1 - \exp\left(-\frac{\text{step\_count}}{250}\right)\right) \cdot \text{clamp}\left(1.0 - \frac{\text{ema\_loss}}{\ln(64)}, 0.2, 1.0\right)$$

$$\text{effective\_vector\_sim}(m) = \max\left( \cos(s_q, s_m),\; \gamma_{\text{mat}} \cdot \max_{k \in \{1..K\}} \cos(\hat{s}_y^{(k)}, s_m) \right)$$

* When `step_count == 0` (fresh DB or fixture tests), $\gamma_{\text{mat}} = 0.0$, so `effective_vector_sim(m) == cos(s_q, s_m)` to the bit!
* When mature, a cross-domain causal memory strongly predicted by Head $k$ ($\cos(\hat{s}_y^{(k)}, s_m) = 0.90 \implies \approx 0.72$ effective sim) competes fairly alongside direct lexical matches without ever demoting an exact $0.95$ cosine match.

---

## 2. `DreamEngine` Phase 1 (`engines/dream.rs`) — SWS Replay Training

Phase 1 (`① SWS Replay`) is already **100% algorithmic** and replays recent `Episode` / `EpisodeStep` sequences (`models/episode.rs`) while strengthening temporal `AssociativeLink`s (`models/link.rs`).

At the end of Phase 1, `DreamEngine` runs `train_associative_jepa()`:

1. **Harvest up to $1,024$ Non-Deleted (`deleted_at IS NULL`) Embedding Pairs $(s_x, c, s_y^+, w)$:**
   * **`TemporalNext`:** Consecutive `EpisodeStep` memories $(m_t \rightarrow m_{t+1})$ from `episodes` / `episode_steps` tables where both memories have non-null `memories.embedding` BLOBs.
   * **`CausalLink`:** Edges $(u \rightarrow v)$ in `links` / `GraphStore` where `link.effective_weight(now, halflife) >= 0.35`. Weight $w = \text{link\_type.activation\_weight()} \times \text{link.effective\_weight}$.
   * **`SchemaAbstraction`:** Source episodic memories linked to `MemoryType::Schematic` schemas created by `SchemaEngine` (`engines/neocortex.rs`).
   * *Multi-Agent Scope Hygiene:* Respect `config.jepa_train_scope` (default: train per-agent or on `Visibility::Shared` + agent's own memories; remember `VectorStore` always enforces `VisibilityScope` at recall time).
2. **Mini-Batch Update:**
   * If harvested pairs $< 32$, skip training gracefully.
   * Otherwise, allocate transient AdamW buffers, run 3 epochs ($B = 64$, shuffled via `rand::seq::SliceRandom`), drop AdamW buffers, persist updated `jepa_models` row to `storage/sqlite.rs`, and record `jepa_phase1_loss` + `jepa_pairs_trained` in `dream_reports`!

---

## 3. `DreamEngine` Phase 6 (`engines/dream.rs`) — Zero-LLM Offline REM Mode

In `ARCHITECTURE.md`, Phase 6 (`⑥ REM Recombination`) is marked as an **LLM phase** sharing `DREAM_MAX_LLM_CALLS = 20` via `reqwest` to Anthropic. When no API key is configured—or when `DREAM_MAX_LLM_CALLS` is exhausted by Phases 2 & 3—Phase 6 currently cannot discover new cross-graph bridges.

### Dual-Mode Phase 6 Upgrade:

1. **Latent 2-Step REM Rollout (Runs in < 15 ms, Zero LLM Calls):**
   * Sample up to 20 high-salience (`salience >= 0.6`), non-deleted `LongTerm` or `Cortex` memories $A$ within the dreaming agent's `VisibilityScope`.
   * Roll forward 2 hops in latent space:
     $$s_A \xrightarrow{P_\theta(\cdot, \text{CausalLink})} \hat{s}_1^{(k^*)} \xrightarrow{P_\theta(\cdot, \text{AnalogicalBridge})} \hat{s}_2^{(k^*)}$$
   * Query `VectorStore` around $\hat{s}_2^{(k^*)}$ (with `VisibilityScope`) for candidate memories $B$ satisfying:
     * **Strong Latent Convergence:** $\cos(\hat{s}_2^{(k^*)}, s_B) \ge 0.78$
     * **Non-Obvious Surface Distance:** $0.15 \le \cos(s_A, s_B) \le 0.52$
     * **Graph Novelty:** Shortest path in `GraphStore` (`petgraph`) between $A$ and $B$ is $> 2$ hops (or unreachable).

2. **Mode Dispatch:**
   * **Offline Mode (No Anthropic API key OR `DREAM_MAX_LLM_CALLS` budget remaining == 0):**
     Directly mint tentative associative links via `LinkEngine` (`engines/association.rs`) with conservative initial weight `0.28` (persisting to `links` table in SQLite first, then updating `GraphStore`). If real future `recall` spreading activation traverses the bridge, `traversal_count` and `last_traversed` reinforce it; otherwise, the 30-day `LINK_DECAY_HALFLIFE_DAYS` decays it for Phase 5 pruning.
   * **LLM-Assisted Mode (API key present & budget available):**
     Feed the top JEPA-discovered $(A, B)$ bridge candidates into the Phase 6 LLM prompt instead of random/naive sampling—giving Claude high-signal structural analogies while saving `DREAM_MAX_LLM_CALLS` budget for Phases 2, 3, and 7!