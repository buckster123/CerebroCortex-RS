# RFC-PLATONIC-01: Stage A — Pure-Rust Stiefel Procrustes, Sinkhorn Refinement & `SIGReg` Stability

**Target Crates:** `crates/cerebro/src/jepa/` & `crates/cerebro-infer/src/`  
**Cloud Spend:** `$0.00` (100% local pure-Rust upgrades & numerical unit tests)

---

## 1. Hardening `jepa/sigreg.rs` & `jepa/loss.rs` (Two Production Traps from `arXiv:2610.39302`)

Balestriero & LeCun (§3.2, Table 8, & Appendix C p. 32) uncovered two failure modes in `LeJEPA` / `SIGReg` training that directly affect `CerebroCortex-RS`'s Dream Exec #1 trainer as memory counts scale from `8` pairs to `1,024+` pairs:

### 1.1 Batch-Size & View-Count Invariant `SIGReg` Normalization
In standard `stable-pretraining` implementations, the 17-point Epps–Pulley characteristic-function test statistic scales linearly with sample count $N$ ($T_{\text{EP}} = N \cdot \int |\hat{\phi}_N(t) - e^{-t^2/2}|^2 w(t)\,dt$). Consequently, increasing batch size $B$ from `16` to `256` silently multiplies the effective regularization pressure $\lambda_{\text{eff}}$ by `16×`, degrading WIT alignment from `.184` down to `.121` (Table 14)!

- **Fix in `crates/cerebro/src/jepa/sigreg.rs`:**
  Ensure `sigreg_epps_pulley_loss` returns the **sample-mean** discrepancy (dividing the integrated squared characteristic-function error by `1.0` rather than multiplying by `N`, or dividing $T_{\text{EP}}$ by $N = \text{latents.len()}$), and verify with a dedicated unit test `sigreg_scale_invariant_across_batch_sizes` that draws $B = 32$ vs. $B = 512$ from $\mathcal{N}(0.4, 0.5 I_D)$ and asserts both loss magnitude and per-sample gradient RMS scale predictably ($\frac{1}{B}$) without inflating $\lambda_{\text{eff}}$.

### 1.2 Mandatory Global L2 Gradient Norm Clipping (`max_grad_norm = 1.0`)
In Table 8, `3 / 36` default `SIGReg` runs collapsed abruptly between epochs 20 and 60 without gradient clipping, while **global L2 gradient norm clipping at `1.0`** prevented collapses across view counts and $\lambda \in [0.005, 0.1]$.

- **Fix in `crates/cerebro/src/jepa/loss.rs` & `vision_bridge` / `cerebellum` trainers:**
  Before every `AdamW::step(params, grads, lr)` across **all** JEPA trainers (`associative_v1`, `cerebellum_v1`, `vision_bridge_v1`):
  ```rust
  pub fn clip_grad_norm_in_place(grads: &mut [f32], max_norm: f32) -> f32 {
      let sq_sum: f64 = grads.iter().map(|&g| (g as f64) * (g as f64)).sum();
      let norm = sq_sum.sqrt() as f32;
      if norm > max_norm && norm.is_finite() {
          let scale = max_norm / (norm + 1e-12);
          for g in grads.iter_mut() { *g *= scale; }
      } else if !norm.is_finite() {
          grads.fill(0.0); // NaN/Inf circuit breaker — never corrupt persistent CJEP weights!
      }
      norm
  }
  ```

---

## 2. Closed-Form Stiefel Orthogonal Procrustes Bridge (`jepa/procrustes.rs`)

### 2.1 Why Stiefel ($Q Q^\top = I$) Replaces Unconstrained SGD in `VisionBridgePredictor`
In `arXiv:2610.39302` Proposition 2 & Table 10:
- Fitting an unconstrained linear matrix or 2-layer MLP on `30,000` paired images & captions **dropped out-of-distribution COCO CIDEr from `.802` down to `.635` and `.585`**.
- On a personal `CerebroCortex-RS` brain with `8..500` image-text pairs (`N < D`), unconstrained SGD severely overfits the sample subspace and distorts unseen directions, whereas an orthonormal-row Stiefel map $Q \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ ($d_{\text{out}} \le d_{\text{in}}$, $Q Q^\top = I_{d_{\text{out}}}$, or $Q^\top Q = I_{d_{\text{in}}}$ when $d_{\text{out}} > d_{\text{in}}$) can *only* rigidly rotate/embed one space onto the other!

### 2.2 Exact Centered Formulation & Analytical Noise Calibration
Given $N$ paired target embeddings $\{y_i\}_{i=1}^N \subset \mathbb{R}^{d_y}$ (e.g., `384d` BGE text) and source embeddings $\{x_i\}_{i=1}^N \subset \mathbb{R}^{d_x}$ (e.g., `512d` CLIP or `1024d`/`1536d` `[CLS ; mean_patch]` vision):

1. **Modality Centering & Unit-RMS Rescaling:**
   $$\mu_x = \frac{1}{N_{\text{all}, x}} \sum x, \qquad \mu_y = \frac{1}{N_{\text{all}, y}} \sum y$$
   *(Note from Appendix C p. 28 & 30: $\mu_x$ and $\mu_y$ can be estimated over **all** unpaired visual and text memories in scope, not just paired rows! When concatenating two vision features like `[CLS ; mean_patch]`, rescale each block to unit root-mean-square per coordinate or equal L2 norm before concatenating so neither dominates.)*
   Let $\tilde{x}_i = \operatorname{L2Norm}(x_i - \mu_x)$ and $\tilde{y}_i = \operatorname{L2Norm}(y_i - \mu_y)$.

2. **Cross-Covariance & Closed-Form SVD Solution:**
   Form cross-covariance matrix $\Sigma = \sum_{i=1}^N w_i \, \tilde{y}_i \tilde{x}_i^\top \in \mathbb{R}^{d_y \times d_x}$.
   Compute thin SVD $\Sigma = U S V^\top$ ($U \in \mathbb{R}^{d_y \times r}, V \in \mathbb{R}^{d_x \times r}, r = \min(d_y, d_x)$).
   The unique Frobenius-optimal Stiefel map minimizing $\sum_i w_i \|\tilde{y}_i - Q \tilde{x}_i\|_2^2$ subject to $Q Q^\top = I_{d_y}$ (when $d_y \le d_x$) or $Q^\top Q = I_{d_x}$ (when $d_y > d_x$) is:
   $$Q^* = U V^\top \in \mathbb{R}^{d_y \times d_x}$$
   *(Low-Pair Shrinkage Guard when $N < r$:* Add tiny prior $\Sigma \leftarrow \Sigma + 10^{-4} I_{d_y \times d_x}$ so null-space singular vectors anchor deterministically rather than rotating arbitrarily on rank-deficient pair counts!)*

3. **Bidirectional Inference Without Training Two Models!**
   Because $Q^*$ has orthonormal rows/columns:
   - **Source $\to$ Target (`Vision -> Text`, e.g., captioning / visual surprise in `384d` BGE space):**
     $$\hat{y}(x) = \operatorname{L2Norm}\!\Big( Q^* \operatorname{L2Norm}(x - \mu_x) + \mu_y \Big)$$
   - **Target $\to$ Source (`Text -> Vision`, e.g., `search_vision` `384d` text query $\to$ `512d`/`1536d` `vision_embeddings`):**
     $$\hat{x}(y) = \operatorname{L2Norm}\!\Big( (Q^*)^\top \operatorname{L2Norm}(y - \mu_y) + \mu_x \Big)$$
   **One `768 KiB` (`384 × 512` `f32`) Stiefel matrix handles BOTH directions (`Text -> Vision` AND `Vision -> Text`) simultaneously!**

4. **Held-Out Alignment Cosine $c$ & Matched Decoder Noise $\sigma$ (Section 5.1):**
   On a held-out split (or Leave-One-Out / 80-20 validation split when $N \ge 16$), compute mean aligned cosine:
   $$c = \frac{1}{|V|} \sum_{j \in V} \cos\!\big(\operatorname{L2Norm}(Q^* \tilde{x}_j),\, \tilde{y}_j\big)$$
   Store both `heldout_cosine = c` and analytical caption-decoder noise $\sigma = \sqrt{\max(c, 0.05)^{-2} - 1.0}$ right in the model metadata / `/stats.platonic`!

### 2.3 Pure-Rust One-Sided Jacobi SVD (~130 LOC, Zero External Crates)
We never need a 50,000-line FORTRAN LAPACK port! For $d_y = 384, d_x \in \{384, 512, 768, 1536\}$:
- Run **One-Sided Jacobi Orthogonalization** on $A = \Sigma^\top \in \mathbb{R}^{d_x \times d_y}$ (so columns $j \in 0..d_y$ are orthogonalized in place; `384` columns $\implies \binom{384}{2} = 73,536$ pairs per sweep $\times$ dot product of length `512`–`1536`):
  - For each sweep (`max_sweeps = 12`, early-exit when max off-diagonal cosine $< 10^{-7}$):
    - For $0 \le p < q < d_y$: compute $a_{pp} = \|A_{:,p}\|^2$, $a_{qq} = \|A_{:,q}\|^2$, $a_{pq} = A_{:,p}^\top A_{:,q}$ (auto-vectorized `f64` dot product!).
    - Apply $2 \times 2$ symmetric Jacobi rotation $(c, s)$ zeroing $a_{pq}$ simultaneously to columns $(p, q)$ of $A$ and columns $(p, q)$ of $U = I_{d_y}$.
  - After convergence (`~6–8` sweeps $\approx$ **`18–45 ms` in release Rust on Zen 5**, run offline during `DreamEngine` Exec #1!):
    - Singular values are $s_p = \|A_{:,p}\|_2$; left singular vectors are $U_{:,p}$ (`[d_y, d_y]`); right singular vectors are $V_{:,p} = A_{:,p} / s_p$ (with deterministic standard-basis completion for any $s_p < 10^{-9}$).
    - Return $Q^* = U V^\top \in \mathbb{R}^{d_y \times d_x}$, verifying $\|Q^* (Q^*)^\top - I_{d_y}\|_F < 10^{-5}$!

---

## 3. Few-Pair Unpaired Sinkhorn + Procrustes Refinement (`jepa/sinkhorn.rs`)

In Table 9 & Figure 13 (`arXiv:2610.39302`), when only **30 to 100 paired image-text memories** exist (`N < 384`), pure paired Procrustes is underdetermined on the remaining $384 - N$ dimensions—yet alternating **entropic Optimal Transport (Sinkhorn)** and **Procrustes** over *unpaired* clouds boosts CIDEr from `.244 -> .294` (and makes `30` pairs match `1,014`-pair retrieval!).

When $8 \le N_{\text{paired}} < d_y$ and the brain also holds unpaired text memories $\tilde{Y}_U$ ($M_y \le 512$ sampled high-salience `Episodic | Semantic` vectors) and unpaired/all vision vectors $\tilde{X}_U$ ($M_x \le 512$):
1. Initialize $Q^{(0)}$ from the $N_{\text{paired}}$ anchor pairs via Jacobi SVD Procrustes.
2. For $r = 1..=5$ refinement rounds:
   - Project $\hat{Y}_U = Q^{(r-1)} \tilde{X}_U$.
   - Build cosine similarity matrix $C_{ij} = \tilde{y}_{U,i}^\top \hat{y}_{U,j} / \varepsilon$ ($\varepsilon = 0.08$, `M_y x M_x <= 512 x 512`).
   - Run `25` log-domain stabilized Sinkhorn iterations to obtain doubly-stochastic transport coupling $P \in \mathbb{R}^{M_y \times M_x}$.
   - Re-solve SVD Procrustes on combined covariance:
     $$\Sigma^{(r)} = \Sigma_{\text{paired}} + \omega_{\text{unpaired}} \cdot (\tilde{Y}_U^\top P \tilde{X}_U), \qquad \omega_{\text{unpaired}} = 0.25$$
3. **Monotonicity Guard:** Accept $Q^{(5)}$ iff held-out validation cosine (or paired anchor alignment + transport objective) improves over $Q^{(0)}$.

---

## 4. Free Vision & Video Upgrade in `crates/cerebro-infer` (`[CLS ; Mean-Patch]` & Multi-Frame Mean)

From Table 11 & Table 12 (`arXiv:2610.39302`):
1. **Unit-RMS `[CLS ; Mean-Patch]` Feature Tap (`models/clip.rs`):**
   `ClipVitB32Encoder::encode_image_with_patches` (`PR #58`) already computes the `[50, 768]` pre-projection hidden states! Add `encode_image_platonic_features(&self, bytes: &[u8]) -> Result<PlatonicVisionFeatures>`:
   - `proj_512: [f32; 512]` (existing backward-compatible CLIP `[CLS]` projection)
   - `cls_plus_mean_1536: Vec<f32>` (`post_layernorm(cls_768)` unit-RMS rescaled concatenated with `mean(patches[1..50])` unit-RMS rescaled $\to$ L2-normalized `1536d` vector — ready for `1536 -> 384` / `1536 -> 768` Stiefel rotation!).
   - `patches_50x768: Vec<f32>` (for `VlJepaPredictor` regional queries).
2. **Multi-Frame Video / Screen-Burst Pooling (`encode_video_frames_mean`):**
   By Theorem 3, averaging $F$ (`default = 8`) evenly spaced frames' L2-normalized visual embeddings cancels frame-specific viewpoint/motion nuisance and boosts fit-free video-text alignment immediately with zero video training! Expose `encode_frame_burst(&self, frames: &[&[u8]]) -> Result<PlatonicVisionFeatures>` averaging the per-frame representations and re-normalizing.

---

## 5. `CJEP` Binary Persistence (`arch_version = 4`, Zero SQLite DDL)

Persist `StiefelBridge` (`vision_bridge_v1` upgraded, plus future `tier_bridge_384_768_v1`, `audio_bridge_v1`, `soma_bridge_v1`) right inside `jepa_models.weights_blob` using your 32-byte `CJEP` little-endian header:
- `magic = b"CJEP"`, `arch_version = 4` (`StiefelProcrustes`)
- `in_dim: u32` (e.g., `512` or `1536`), `out_dim: u32` (`384` or `768`)
- `flags: u32` (`bit 0 = centered`, `bit 1 = sinkhorn_refined`)
- `heldout_cosine_bits: u32` (`f32::to_bits(c)`)
- Payload (`f32` LE + FNV-1a `u32` checksum): `mu_in [in_dim]` + `mu_out [out_dim]` + `q_matrix [out_dim * in_dim]`.
- *Backward-Compat:* If an existing `arch_version == 3` (`VisionBridgePredictor` MLP) blob is on disk, Dream Exec #1 cleanly upgrades it to `arch_version = 4` on the next consolidation cycle once $\ge 8$ paired rows exist!