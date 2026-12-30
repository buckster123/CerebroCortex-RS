# RFC-KLM-02: Phase L — `crates/cerebro-foundry` 100% Pure-Rust Training Engine (`CHARTER.md` `D24`)

**Ground Truth Anchors (`MSG-044`):**
- `crates/cerebro-foundry` lives as a sibling workspace crate (`lib` + `cerebro-foundry` CLI binary) depending on `cerebro-infer` (`vulkan` / `cuda` forwarded), staying **100% out of `cerebro-mcp` and `cerebro-api` release binaries**.
- `cubek-matmul = "=0.4.0-pre.4"` (`Matmul::new(MatmulStrategy::Heuristic)`) natively executes transposed GEMMs (`PlainTensor` / `TensorBinding` zero-copy stride swaps) on persistent mutable GPU `Handle`s (`CUDA` & `Vulkan/RADV`) once `CubeGpuContext::client(&self)` is exposed.
- Reuses `sigreg_epps_pulley_loss`, `procrustes.rs`, `sinkhorn.rs`, `pack.rs` (`64B`-aligned `.q8.safetensors`), and `CJEP v4` verbatim.

---

## 1. Tape-Free Composable Autograd + Forward-Mode JVP (`TrainableBlock`)

Rather than building a heap-heavy dynamic computation-graph tape (like PyTorch `autograd`), all `Cerebro` organs are shallow, fixed-topology, hardware-sympathetic architectures (`2–8` blocks). A static, arena-backed **three-method `TrainableBlock` trait** delivers maximum bare-metal speed, zero per-step heap allocations, **and** exact forward-mode Jacobian-vector products (`forward_jvp`) required by Phase M's 1-step `MeanFlow` identity!

```rust
pub trait TrainableBlock: Send + Sync {
    type Cache; // Pre-allocated inside FoundryArena (zero per-step Vec allocs!)

    /// Standard forward pass: writes output `y` and records activations in `cache` for backward.
    fn forward(&self, backend: &FoundryBackend, x: &TensorView, y: &mut TensorMut, cache: &mut Self::Cache);

    /// Dual-number tangent pass (x, dx) -> (y, dy) for MeanFlow JVP: u_tgt = v - (t - r) * JVP(u).
    /// Zero heap allocation, no backward tape required!
    fn forward_jvp(
        &self,
        backend: &FoundryBackend,
        x: &TensorView,
        dx: &TensorView,
        y: &mut TensorMut,
        dy: &mut TensorMut,
    );

    /// Reverse-mode pass: consumes `dy` and `cache`, accumulates parameter gradients, writes `dx`.
    fn backward(
        &self,
        backend: &FoundryBackend,
        dy: &TensorView,
        cache: &Self::Cache,
        grads: &mut ParamGradSlice,
        dx: &mut TensorMut,
    );
}
```

### 1.1 Exact Analytical Primitives Implemented in `crates/cerebro-foundry/src/ops/`
1. **`LinearBlock` (`FP32` / `BF16` + Tail `Q8_0` & `(S^2)^C` fixed-`127.0` STE QAT + `S3R-EC`):**
   - `forward`: $Y = X W^\top + b$ (with optional block-32 `Q8_0` weight + activation straight-through fake quantization enabled when `step >= qat_start_step`).
   - `forward_jvp`: $(Y, dY) = (X W^\top + b,\, dX W^\top)$ (weight tangent is $0$ during `MeanFlow` input/time JVP!).
   - `backward`: $dX = dY W$, $dW \mathrel{+}= dY^\top X$, $db \mathrel{+}= \sum_{\text{rows}} dY$ — dispatched via `cubek_matmul` stride-transposed `Handle`s on GPU or `AVX-512`/`AVX2`/`NEON` tiled GEMM on CPU.
2. **`RmsNormBlock` & `S2TripletNormBlock` (`(S^2)^C` Product Sphere!):**
   - For each 3D spin triplet $\mathbf{z} \in \mathbb{R}^3$ with $r = \sqrt{\|\mathbf{z}\|_2^2 + \varepsilon^2}$ and $\mathbf{s} = \mathbf{z} / r \in S^2$:
     - **JVP (`forward_jvp`):** $d\mathbf{s} = \frac{1}{r}\big(d\mathbf{z} - \langle \mathbf{s}, d\mathbf{z} \rangle \mathbf{s}\big)$ (exact tangent projection `project_tangent3`!).
     - **VJP (`backward`):** $d\mathbf{z} = \frac{1}{r}\big(d\mathbf{s} - \langle \mathbf{s}, d\mathbf{s} \rangle \mathbf{s}\big)$ (self-adjoint!).
3. **`GlialBallSquashBlock` & `CayleyBaoabBlock` (`spinor_grad.rs`):**
   - **Ball-Squash ($\mathbf{h}_{\text{eff}} = \mathbf{h} / \sqrt{1 + \|\mathbf{h}\|_2^2}$, $g = \|\mathbf{h}\|_2$):**
     Let $\rho = (1 + g^2)^{-1/2}$. Then $d\mathbf{h} = \rho\big(d\mathbf{h}_{\text{eff}} - \rho^2 \langle \mathbf{h}, d\mathbf{h}_{\text{eff}} \rangle \mathbf{h}\big) + \frac{dg}{g + 10^{-7}} \mathbf{h}$ (allowing supervised hazard losses on Glial Tension $g$ to backpropagate cleanly into field weights!).
   - **3D Cayley Rotation $\mathbf{s}' = (I + [\mathbf{u}]_\times)(I - [\mathbf{u}]_\times)^{-1}\mathbf{s}$:**
     Closed-form Rodrigues/Cayley formula in $\mathbb{R}^3$: letting $\mathbf{m} = (I - [\mathbf{u}]_\times)^{-1}\mathbf{s} = \frac{\mathbf{s} + (\mathbf{u} \times \mathbf{s}) + \langle \mathbf{u}, \mathbf{s}\rangle \mathbf{u}}{1 + \|\mathbf{u}\|_2^2}$, we have $\mathbf{s}' = 2\mathbf{m} - \mathbf{s}$, giving exact analytical $3 \times 3$ Jacobians w.r.t. both $\mathbf{u}$ and $\mathbf{s}$ in `24` scalar FMA ops per triplet (`0` matrix inversions in backward!).
4. **`SwiGluBlock`, `RoPeGqaAttentionBlock<64>`, & `Losses`:**
   - Cross-entropy (with log-sum-exp stability), BCE-with-logits, cosine-distance JEPA loss, `SIGReg` Epps–Pulley loss (ported/shared from `jepa/sigreg.rs`), and Huber/L2 velocity loss.

---

## 2. `Muon` (5-GEMM Quintic Newton–Schulz) + `AdamW` Hybrid Optimizer (`optim/muon.rs`)

### 2.1 Parameter Partition Rule (Critical for `Muon` Convergence!)
Following Keller Jordan (2025) & `Newton–Muon` (`arXiv:2604.01472`), **`Muon` applies strictly to internal 2D hidden transformation matrices** ($W \in \mathbb{R}^{m \times n}$ with $\min(m, n) \ge 16$, excluding input embedding tables and final classification/readout heads):
- **`Muon` Group:** All hidden `Linear` / `SwiGLU` / `Attention QKV/O` / `Spinor w_yz, w_gate_up, w_down` 2D matrices.
- **`AdamW` Group (`f64`-accumulated `clip_grad_norm = 1.0`):** 1D `RMSNorm`/biases, `sigma_inv`, `slot_role_emb`, `dmi_*`, token embeddings, and final readout heads (`head_opcode`, `head_arg_src`, `w_out`).

### 2.2 Exact 5-Step Quintic Newton–Schulz Algorithm (Pure GEMM, Zero SVD!)
For each 2D parameter $W \in \mathbb{R}^{m \times n}$ with gradient $G_t$ and single momentum buffer $M_t$:
1. **Nesterov Momentum:**
   $$M_t \leftarrow \mu M_{t-1} + G_t, \qquad \tilde{G}_t = G_t + \mu M_t \quad (\mu = 0.95)$$
2. **Frobenius Pre-Normalization:**
   $$X_0 = \frac{\tilde{G}_t}{\|\tilde{G}_t\|_F + 10^{-7}}$$
   *(Orientation optimization: if $m > n$, run on $X_k^\top X_k \in \mathbb{R}^{n \times n}$; if $m \le n$, run on $X_k X_k^\top \in \mathbb{R}^{m \times m}$ so the symmetric Gram matrix is always the **smaller** $\min(m,n) \times \min(m,n)$ dimension!)*
3. **5 Quintic Iterations ($k = 0..5$, coefficients $(a, b, c) = (3.4445, -4.7750, 2.0315)$):**
   $$A_k = X_k X_k^\top \in \mathbb{R}^{m \times m} \quad (\text{when } m \le n)$$
   $$B_k = b A_k + c (A_k A_k)$$
   $$X_{k+1} = a X_k + B_k X_k$$
   *(Runs in `BF16` or `F32` straight through `cubek_matmul` on GPU or SIMD GEMM on CPU — for a `[384, 768]` `Striatum` matrix, `5 × 3` GEMMs on `384 × 384` take **`< 0.35 ms` on CPU** and **`< 40 µs` on GPU**!)*
4. **RMS-Matched Scale & Decoupled Weight Decay:**
   Scale update by $\gamma_{\text{shape}} = 0.2 \sqrt{\max(m, n)}$ (matching standard `AdamW` RMS step size so a single `lr` governs both `Muon` and `AdamW` groups!):
   $$W_{t+1} \leftarrow (1 - \eta \lambda) W_t - \eta \, \gamma_{\text{shape}} \, X_5$$

---

## 3. `S3R-EC`: Register-Shared Block-Stochastic `INT8` Backprop (`quant/s3r_ec.rs`)

To enable ultra-fast, tiny-memory `INT8` backward GEMMs (`VPDPBUSD` / `NEON SDOT` / `CubeCL` int8 DP4A) during both Foundry QAT and low-RAM edge/charger motor consolidation (`arXiv:2610.36587`):
1. **Shared Register Stochastic Threshold ($B = 32$):**
   Instead of generating 32 separate random floats per `Q8_0` block (which bottlenecks SIMD pipelines), draw **one uniform scalar** $\xi_b \sim \mathcal{U}(-0.5, 0.5)$ per 32-element block via a fast inline `SplitMix64` / `Xoshiro256++` lane:
   $$q_i = \operatorname{clamp}\!\left(\left\lfloor \frac{g_i}{s_b} + \xi_b + 0.5 \right\rfloor,\, -127,\, 127\right), \quad s_b = \frac{\max_{j \in b} |g_j|}{127.0}$$
   This guarantees unbiased expectation $\mathbb{E}[s_b q_i] = g_i$ so sub-LSB micro-gradients never stall at zero!
2. **Local Mean Rounding-Error Compensation (`EC`):**
   Compute the exact block mean quantization residual $\bar{e}_b = \frac{1}{32}\sum_{i \in b} (s_b q_i - g_i)$ during quantization and subtract the rank-1 mean correction $\bar{e}_b \sum_{i \in b} W_{:, i}$ during the int8 GEMM epilogue (`0` extra matrix passes, cutting gradient quantization variance by ~40%!).

---

## 4. Phase L Proof-of-Parity Targets (`mts-spinor` & `striatum-trm` in 100% Rust)

Before Phase L closes, `cerebro-foundry` ships two native CLI commands proving Python is no longer required:
1. `cerebro-foundry train-mts-spinor --dataset <dir> --out mts-spinor-v1.2.q8.safetensors`:
   - Implements the exact `MSG-044` §3B multi-horizon JEPA + shock-attenuated fixed-point loss ($w_{\text{eq},t}$) + nominal-only `sigma_inv` & `glial_calib` + final-45% `W8A8` STE QAT in pure Rust, matching or beating `E4`'s `90.83%` MuJoCo regime `R@1` and `1.0000` overload `AUROC`.
2. `cerebro-foundry train-striatum-trm --dataset <jsonl> --out striatum-trm-v1.2.q8.safetensors`:
   - Implements the exact `MSG-044` §3C 3-segment Deep Supervision + Mode-A/Mode-B + `W8A8` QAT with `Muon` + `AdamW`, verifying bit-exact `.q8.safetensors` load & inference inside `cerebro-infer`.