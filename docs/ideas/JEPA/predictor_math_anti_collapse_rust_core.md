# RFC-JEPA-01: Mathematical Specification, Anti-Collapse & Pure-Rust Core

**Module Target:** `crates/cerebro/src/jepa/` (exported in `crates/cerebro/src/lib.rs`)  
**Workspace Dependencies Used:** **Zero new crates!** Uses only existing workspace dependencies: `std` (`f32` slices), `rand = "0.8"` (Xavier/Kaiming init & mini-batch shuffling), `rusqlite = "0.31"` (`blob` feature), `chrono = "0.4"`, `serde = "1"`, `thiserror = "1"`, and `tracing = "0.1"`.

---

## 1. Solving the Two Classic JEPA Failure Modes in Memory Space

Before implementing structs, two mathematical safeguards ensure stable learning over `fastembed` (`BAAI/bge-small-en-v1.5`) embeddings stored in `memories.embedding`:

### 1.1 Frozen Targets Prevent Global Collapse; Contrastive Loss Prevents Mean Collapse
Because target embeddings $s_y \in \mathbb{R}^{384}$ come from frozen `fastembed` and satisfy $\|s_y\|_2 = 1$, the target manifold cannot collapse to $0$. However, a naive MSE regressor can still collapse onto the database mean vector $\bar{s}$.
* **Fix:** Train with **In-Batch InfoNCE Contrastive Loss** over L2-normalized outputs using other batch targets as negatives, paired with an **Inter-Head Diversity Hinge Penalty**.

### 1.2 Multi-Head Latent Output Solves the "Average Future" Trap
In `GraphStore` (`petgraph::Graph<MemoryId, AssociativeLink>`), a single memory $A$ often branches to semantically orthogonal valid targets ($A \rightarrow B$ during debugging, $A \rightarrow C$ during deployment). A deterministic single-vector predictor outputs $\frac{B+C}{2}$, which projects into empty space in `VectorStore` (`sqlite-vec`) where neither $B$ nor $C$ resides.
* **Fix (Conditioned Winner-Take-All Multi-Head Predictor):**
  * Condition the input on a discrete **Transition Condition Embedding** $e_c \in \mathbb{R}^{32}$ (`TemporalNext`, `CausalLink`, `CoActivated`, `ProceduralEffect`, `SchemaAbstraction`, `AnalogicalBridge`).
  * Output **$K = 3$ distinct normalized latent hypotheses** $\{\hat{s}_y^{(1)}, \hat{s}_y^{(2)}, \hat{s}_y^{(3)}\} \subset \mathbb{S}^{383}$.
  * Apply **Winner-Take-All (WTA) InfoNCE** during backprop so only the best-matching hypothesis head $k^* = \arg\max_k (\hat{s}_y^{(k)} \cdot s_y^+)$ is pulled toward $s_y^+$, allowing heads $1..K$ to specialize in distinct associative branches.

---

## 2. Network Architecture (`MicroJepaPredictor`)

Let $D = 384$ (default `fastembed` dimension; configurable so 512-dim vision embeddings or upgraded text models work seamlessly), $D_c = 32$, $H = 512$, and $K = 3$.

### 2.1 Forward Pass Equations

Given L2-normalized context vector $s_x \in \mathbb{R}^{D}$ and discrete condition index $c \in \{0, \dots, C-1\}$:

1. **Condition Lookup & Concatenation:**
   $$u_0 = [s_x \,;\, E_c[c]] \in \mathbb{R}^{D + D_c} \quad (384 + 32 = 416)$$

2. **Input Projection + LayerNorm + SiLU:**
   $$h_1 = \text{SiLU}(\text{LN}_1(W_1 u_0 + b_1)) \in \mathbb{R}^{H}$$

3. **Residual Bottleneck Block:**
   $$h_2 = h_1 + W_3 \left( \text{SiLU}(\text{LN}_2(W_2 h_1 + b_2)) \right) \in \mathbb{R}^{H}$$

4. **Residual Skip-Gated Multi-Head Output & L2 Projection:**
   For each head $k \in \{1, \dots, K\}$:
   $$\tilde{y}^{(k)} = s_x + \alpha_k \cdot (W_{\text{out}}^{(k)} h_2 + b_{\text{out}}^{(k)}) \in \mathbb{R}^{D}$$
   $$\hat{s}_y^{(k)} = \frac{\tilde{y}^{(k)}}{\max(\|\tilde{y}^{(k)}\|_2, 10^{-8})}$$

   *Day-0 Safety Property:* Initializing learnable scalar gates $\alpha_k = 0.25$ ensures predictions begin in the local neighborhood of $s_x$ and smoothly expand into long-range cross-graph jumps as `DreamEngine` Phase 1 accumulates replay steps.

### 2.2 Parameter & Memory Footprint ($D=384, D_c=32, H=512, K=3$)
* $E_c$: $8 \times 32 = 256$
* $W_1, b_1$: $416 \times 512 + 512 = 213,504$
* $W_2, b_2$: $512 \times 512 + 512 = 262,656$
* $W_3$: $512 \times 512 = 262,144$
* $W_{\text{out}}^{(1..3)}, b_{\text{out}}^{(1..3)}, \alpha_{1..3}$: $3 \times (512 \times 384 + 384 + 1) = 590,979$
* LayerNorm parameters ($\gamma_1, \beta_1, \gamma_2, \beta_2$): $4 \times 512 = 2,048$
* **Total Parameters:** **$1,331,587$ `f32` values $\approx 5.08\text{ MB}$** (consistent with `ARCHITECTURE.md` rule: use `f32` everywhere for weights and scores).
* Transient AdamW state ($m, v$ buffers $\approx 10.1\text{ MB}$) can be allocated only inside `DreamEngine::run` Phase 1 and dropped immediately after saving weights, keeping steady-state `cerebro-mcp` RSS impact to **~5.1 MB**!

---

## 3. Loss Function & Exact Analytical Gradients

Given a mini-batch of $B$ positive transition tuples $\{(s_{x,i}, c_i, s_{y,i}^+, w_i)\}_{i=1}^B$ ($B = 64$ default), where $w_i \in [0.1, 2.0]$ weights the pair by `salience * link.effective_weight() * fsrs_retrievability`:

1. **Winner-Head Selection (with $5\%$ `rand::Rng` exploration during training to prevent dead heads):**
   $$k_i^* = \arg\max_{k \in \{1..K\}} \left( \hat{s}_{y,i}^{(k)} \cdot s_{y,i}^+ \right)$$

2. **False-Negative Masked InfoNCE ($\tau = 0.07$):**
   $$\mathcal{L}_{\text{InfoNCE}} = -\frac{1}{\sum_i w_i} \sum_{i=1}^B w_i \ln \frac{\exp\left((\hat{s}_{y,i}^{(k_i^*)} \cdot s_{y,i}^+) / \tau\right)}{\sum_{j=1}^B M_{ij} \exp\left((\hat{s}_{y,i}^{(k_i^*)} \cdot s_{y,j}^+) / \tau\right)}$$
   where mask $M_{ij} = 0$ if $j \neq i \land (s_{y,i}^+ \cdot s_{y,j}^+ > 0.98)$ (same/near-duplicate target memory), and $M_{ij} = 1$ otherwise.

3. **Inter-Head Repulsion Penalty ($m_{\text{div}} = 0.75, \lambda_{\text{div}} = 0.20$):**
   $$\mathcal{L}_{\text{div}} = \frac{1}{B \cdot \binom{K}{2}} \sum_{i=1}^B \sum_{1 \le a < b \le K} \max\left(0, \left(\hat{s}_{y,i}^{(a)} \cdot \hat{s}_{y,i}^{(b)}\right) - m_{\text{div}}\right)^2$$

4. **Critical Jacobian for L2 Normalization Backward Pass:**
   For $\hat{y} = \tilde{y} / r$ where $r = \max(\|\tilde{y}\|_2, 10^{-8})$ and upstream gradient $g = \frac{\partial \mathcal{L}}{\partial \hat{y}}$:
   $$\frac{\partial \mathcal{L}}{\partial \tilde{y}} = \frac{1}{r} \Big( g - \hat{y} (\hat{y}^\top g) \Big)$$

---

## 4. Pure-Rust Implementation (`crates/cerebro/src/jepa/`)

Because `[profile.release]` in root `Cargo.toml` already sets `opt-level = 3` and `lto = "thin"`, clean slice-tiled loops over `&[f32]` auto-vectorize to ARM64 NEON (`fmla`) on Pi 5 and AVX2 on x86_64 with **zero external crates**.

### Serialization Without `bytemuck`
Serialize weights to `Vec<u8>` deterministically using standard Rust `f32::to_le_bytes()` / `f32::from_le_bytes()` with a 32-byte header:
* Bytes `0..4`: Magic `b"CJEP"`
* Bytes `4..8`: `arch_version: u32` (`1`)
* Bytes `8..12`: `embed_dim: u32` (`384`)
* Bytes `12..16`: `hidden_dim: u32` (`512`)
* Bytes `16..20`: `num_heads: u32` (`3`)
* Bytes `20..24`: `cond_dim: u32` (`32`)
* Bytes `24..28`: `param_count: u32`
* Bytes `28..32`: Simple FNV-1a / CRC32 `u32` checksum over payload bytes.

---

## 5. SQLite Schema Migration (`crates/cerebro/src/storage/sqlite.rs`)

Add an idempotent `CREATE TABLE IF NOT EXISTS` migration inside `storage/sqlite.rs` (preserving Gate 12 `cargo test db_compat` when opening older Python or Rust `cerebro.db` files!):

```sql
CREATE TABLE IF NOT EXISTS jepa_models (
    model_key       TEXT PRIMARY KEY,          -- 'associative_v1' | 'cerebellum_v1' | 'vision_bridge_v1'
    embed_model_id  TEXT NOT NULL,             -- e.g. 'BAAI/bge-small-en-v1.5'
    embed_dim       INTEGER NOT NULL,
    arch_version    INTEGER NOT NULL DEFAULT 1,
    step_count      INTEGER NOT NULL DEFAULT 0,
    ema_loss        REAL NOT NULL DEFAULT 0.0,
    ema_surprise    REAL NOT NULL DEFAULT 0.35,
    var_surprise    REAL NOT NULL DEFAULT 0.04,
    weights_blob    BLOB NOT NULL,
    updated_at      TEXT NOT NULL              -- chrono::Utc::now().to_rfc3339()
);
```

### `StorageCoordinator` Write-Order & Sync Rules:
1. Follow `ARCHITECTURE.md` invariant: **Write `jepa_models` to SQLite first**, then swap in-memory `MicroJepaPredictor` weights inside `StorageCoordinator` / `CerebroCortex`.
2. When `PRAGMA data_version` changes across processes (`cerebro-mcp` vs `cerebro-api`), query `SELECT step_count FROM jepa_models WHERE model_key = ?1` (1 integer read) and only reload the 5 MB `weights_blob` if `step_count > local_step_count`.
3. Parse `memories.embedding` BLOBs using the exact same `f32` little-endian decoding helper already used by `storage/vector.rs` (`VectorStore`).