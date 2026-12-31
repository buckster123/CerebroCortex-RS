# Spinor-Cybernetics & `striatum-trm-v1` Grounding Contract (`CHARTER.md` `D21`, `SP1–SP5`)

> **Status:** Locked `2026-12-28` following `MSG-001` / `MSG-002` Pre-Flight Audit (`PF-01..PF-07` & `Probes 1–3`).
> **Compatibility Guarantee:** Every extension defaults to `false` (classic mode) in `SpinorConfig` so Python `activation_fixtures` (`1e-4` parity), the 67-tool MCP contract (`D3`), and `--no-default-features` Nano tier (`D4`) remain untouched unless explicitly enabled.

---

## 1. Environment & `SpinorConfig` Surface (`crates/cerebro/src/config.rs`)

| Env Var | Field | Default | Purpose |
|---|---|---|---|
| `CEREBRO_SPINOR_SPREADING` | `spreading` | `false` | Replace 2-hop scalar BFS in `recall` with $\tilde{S}^{383}$ Riemannian `BAOAB` spin-glass relaxation (`SP1`) |
| `CEREBRO_SPINOR_TICKS` | `ticks` | `5` | `BAOAB` relaxation ticks $K \in [1, 32]$ |
| `CEREBRO_SPINOR_MU` | `mu` | `6.0` | Stiffness $\mu$ (critically damped $\gamma_{\text{damp}} = 2\sqrt{\mu}$) |
| `CEREBRO_SPINOR_DT` | `dt` | `0.25` | Geodesic step size $\Delta t$ |
| `CEREBRO_SPINOR_DREAM_TENSION` | `dream_tension` | `false` | Zero-LLM & LLM-ranked Dream bond-frustration sensing (`SP1`) |
| `CEREBRO_SPINOR_FRUSTRATION_THRESH` | `frustration_threshold` | `0.65` | Rectified bond-frustration threshold $\theta_{\text{frust}}$ |
| `CEREBRO_SPINOR_PRECESSION` | `precession` | `false` | Split-subspace (`75%` static + `25%` $SO(4)$ unit-quaternion) episode bundling & Phase-2 `0.86` causal-reversal guard (`SP2`) |
| `CEREBRO_MTS_SPINOR` | `mts_spinor` | `false` | Column 4 `F_MAX = 64` streaming somatic organ (`mts-spinor-v1`) + Two-Key Glial L5 BTSP gate (`SP4`) |
| `CEREBRO_STRIATUM_TRM` | `striatum_trm` | `false` | `[16, 384]` `striatum-trm-v1` Spinor-TRM sub-cortex between `Wernicke-1.5M` and `Broca-32M` (`SP5`) |
| `CEREBRO_STRIATUM_COMMIT_POLICY` | `StriatumConfig.commit_policy` | `selective_best_effort` | Terminal commit policy: `selective_best_effort` (`best_effort`) vs `strict_converged` (`strict`, `Issue #86`) |

---

## 2. Locked Mathematical Refinements (`MSG-002`)

1. **Cone-Centered $\tilde{S}^{383}$ + $C^1$ Half-Space Orthogonal Repulsion (`SP1`):**
   - Center active subgraph embeddings and query against the BGE hub cone mean $\boldsymbol{\mu}_{\text{cone}}$ (`StiefelBridge.mean_out` when available, else empirical cone estimator when mean pairwise cosine $> 0.20$): $\tilde{\mathbf{e}}_i = \operatorname{normalize}(\hat{\mathbf{e}}_i - \boldsymbol{\mu}_{\text{cone}})$.
   - Antiferromagnetic edges (`LinkType::Contradicts`, rival losing same-niche procedures, high-overlap opposite-valence pairs) use half-space orthogonal repulsion $-|J_{ij}|\max(0, \tilde{\mathbf{s}}_i \cdot \tilde{\mathbf{s}}_j)\tilde{\mathbf{s}}_j$ and rectified bond frustration $\mathcal{F}_{ij} = |J_{ij}|\max(0, \tilde{\mathbf{s}}_i^{(K)} \cdot \tilde{\mathbf{s}}_j^{(K)})^2$ so unrelated orthogonal memories ($\text{dot} \le 0$) incur zero artificial frustration.
   - Lucida `TraceEvent` compatibility (`PF-02`): emit one post-settlement net-flux `TraceEvent` per active edge with `amount = flux.max(0.0)` and shortest-path BFS `hop`.

2. **Energy-Balanced, Tail-Centered, Two-Band $SO(4)$ Episode Precession (`SP2`):**
   - Keep `0..288` in raw uncentered BGE coordinates (`sqrt(0.75) * normalize(sum s_m e_m[0..288])`) for zero-friction `sqlite-vec` ANN compatibility.
   - Subtract $\boldsymbol{\mu}_{\text{cone}}[288..384]$ from `288..384` before left-quaternion precession (`24` 4D blocks, golden-spiral axes $\hat{\mathbf{u}}_b \in S^2$) and balance energy (`sqrt(0.25) * normalize(...)`) so $1/\sqrt{M}$ decoherence never washes out long episodes.
   - Two-Band $\omega_b$ schedule: `b = 0..14` linearly spaced in $[\pi/2, 11\pi/12]$ (adjacent-step swap separation below Phase-2's `0.86` merge gate) and `b = 14..24` log-spaced in $[\pi/3, \pi/128]$ (`128`-step monotonic horizon).

3. **Zero-Reduction $(S^2)^C$ `W8A8` 4-Backend SIMD & 3D `R_Cayley` `BAOAB` (`SP3`):**
   - Constant activation scale $s_a = 1/127$ across `Avx512Vnni` (`VPDPBUSD` + `128 * sums[b]`), `Avx2Fma` (`_mm256_abs_epi8(a)` / `_mm256_sign_epi8(w, a)` avoiding `i16` `-32,768` saturation for `0 ULP` integer accumulator parity), `ArmNeonDot` (stable inline `asm!("sdot ...")`), and `Scalar`, including micro-batched `gemm_s2_q8_l16` (`[16, K]`).

4. **Schema-Agnostic `F_MAX = 64` Post-Lift-Masked `mts-spinor-v1` & Two-Key BTSP (`SP4`):**
   - Canonical `0..16` sysmon slots + FNV-1a open-addressed `16..64` slots; apply presence mask $m_f \in \{0, 1\}$ **after** $[x, \sin x, \cos x]$ so absent channels never leak $\cos(0) = 1.0$ bias columns (`W_in [288, 192]`, `6` heads $\times D_h = 48$ Householder-Ewald gated delta state, 5-tap chiral DMI ring, `W_out [256, 288]` $\to$ `soma_bridge_v1`).
   - Two-Key L5 BTSP trigger: `d_cos < 0.15 && z_glial > 3.0`.

5. **`striatum-trm-v1` (`[16, 384]` Spinor-TRM Sub-Cortex, `SP5`–`SP5d`):**
   - Entry `w_in_lift.{q8,scale,sum} [384, 384]` via dynamic `ScratchArena` `Q8` + `slot_role_emb [2, 16, 384]` + stabilized $(S^2)^{128}$ projection (`eps = 0.05^2`), boundary-reinforced mean span pooling, `n = 4` `think` ticks + `1` `x_proj`-omitted `commit` tick, `43`-source sequential-`ActiveRegisterMask` `PlanFsm` Mode A readout (`StepOut_0..2` DAG + `20` typed enums/bools), and Mode B FiD abstain/citation gate.
   - **Two-Stage Adaptive Halting, `NeedsBrocaProse` Fast-Bailout & `>= 97%` Selective Cascade Calibration (`MSG-006`..`MSG-008`, `SP5c`–`SP5d`):**
     - `seg == 0` (`~2.0 ms` Fast Reflex / Prose Bailout Exit): (a) `DirectPlan` fast exit when `q_halt_prob >= 0.93 && min_logit_margin >= 2.5 && C_0.25 >= 0.84` (`2.09 ms` p50); or (b) immediate `NeedsBrocaProse (42)` fast-escalate bailout (`seg0_prose_bailout_margin_threshold = 4.4`, `0.25 * margin >= 1.1` on a decisive active step `m_op >= 2.0` / `2.5`, cutting prose-turn overhead to `1.99 ms` p50 / `1.22` mean segments across `695` `NeedsBrocaProse` eval rows with `0` `DirectPlan` loss).
     - `seg >= 1` (`~4.0 ms` Readout-Settled Exit): `q_halt_prob >= 0.85` and active-readout mean triplet squared distance `< 0.45` (`Slots 12..=15` Mode A; `< 0.08` across `1..=cite_cap, 12` Mode B) or unchanged discrete verdict hash.
     - Selective cascade confidence $C_\beta(\mathbf{y}, \mathbf{z}) = \sigma(q_{\text{halt}})\cdot\sigma(\beta \cdot \Delta\text{logit}_{\min})$ gates `Broca-32M` short-circuiting (`direct_plan_min_confidence = 0.84` at $\beta = 0.25$ $\implies$ `97.82%` `672/687` Mode-A precision on `42.6%` of `DirectPlan`-eligible queries; `abstain_min_confidence = 0.62` $\implies$ `100.0%` `12/12` hard-negative precision; `support_filter_min_confidence = 0.65` $\implies$ `99.44%` `1591/1600` 100%-citation-recall preservation).
   - **Explicit `StriatumTerminationReason`, `StriatumCommitPolicy`, & Non-Finite IEEE-754 Guards (`Issue #86`, `2026-12-31`):**
     - `StriatumTrace.termination` records exact loop exit provenance (`ConvergedSeg0 | ConvergedFixedPoint | DiscreteVerdictStable | ProseFastBailout | BudgetExhausted`) directly from the live early-exit predicate — **never** inferred from `segments_used == max_sup_segments`, which conflates final-segment `ConvergedFixedPoint` (`337` / `491` rows on `eval_canvas.safetensors`) with `BudgetExhausted` (`1,703` rows).
     - Pure terminal gates (`trace_metrics_are_finite`, `evaluate_terminal_mode_a_gate`, `evaluate_terminal_mode_b_gate`) enforce IEEE-754 finiteness across all trace scalars and `abstain_logit` before threshold checks (preventing `NaN` fallthroughs on `<` / `>`) and separate `StriatumCommitPolicy::SelectiveBestEffort` (default) from `StriatumCommitPolicy::StrictConverged` (`CEREBRO_STRIATUM_COMMIT_POLICY=strict`).
     - Live `striatum-trm-v1.1` (`12,000` steps, `config.json` `direct_plan_min_confidence = 0.90`) comparison across `4,310` held-out trajectories (`2,310` Mode A + `2,000` Mode B) & `300` end-to-end Phase-2 turns:

| Policy | Mean Segs (`p50` / `mean` ms) | `s3` Split (`ConvergedFP` / `Exhausted`) | Mode-A `DirectPlan` Precision (Offload) | `$STEP_OUT_j` / Reg DAG Precision (`900` rows) | Mode-B `100%`-Cite-Recall (`Pruned` / `Escalated`) | `300`-Turn Cascade Exact Acc (Offload) |
|---|---|---|---|---|---|---|
| `SelectiveBestEffort` (default) | `2.29` (`4.08` / `4.51 ms`) | `337` / `1,703` (`+154` `DiscreteVerdict` @ `s2`) | `96.59%` (`510/528`, `22.9%`) | `97.79%` (`133/136`, `15.1%`) | `98.19%` (`1571/1600`; `591` / `261`) | `80.00%` (`240/300`, `25.0%`) |
| `StrictConverged` (`strict`) | `2.33` (`5.77` / `4.58 ms`) | `491` / `1,703` (`154/154` settle @ `s3`) | **`96.85%`** (`522/539`, **`23.3%`**) | **`97.84%`** (`136/139`, **`15.4%`**) | **`100.00%`** (`1600/1600`; `114` / `1,585`) | `80.00%` (`240/300`, **`25.7%`**) |

## 6. Parked `striatum-trm-v1.1` Maturity Blueprint & Pi 5 Hardware Check (`MSG-008`)

1. **`12,000`-Step `s2_glial`-Only Trajectory Exposure:** Train solely the `s2_glial` arm on the existing `2.70 GiB` `train_canvas.safetensors` archive (~13–15 passes across the `16×` register/citation permutation space) on the identical `2.52 MiB` binary schema.
2. **Readout-Focused Attractor Penalty:** Weight `fp_reg` `4×` on active readout slots (`Slots 12..=15` Mode A; `Slots 1..=8, 12` Mode B) and `0.25×` on auxiliary context slots (`Slots 0..=11`) so verdict attractors settle tightly by Segment 2 while scratchpad channels stay free to route intermediate state.
3. **Tap `net_think` Verdict-Slot Glial Tension:** Calibrate `glial_calib` `[mu, sigma]` on the pre-squash field norm inside `net_think` across `Slots 12..=15` (where `x_proj` interferes directly with `W_yz_think [y; z]`) rather than `x_proj`-omitted `net_commit`.
4. **`PartialSkeleton` Prefix-Mask Benchmark:** On `NeedsBrocaProse` turns where `StriatumTrm`'s opcode + non-literal register margins clear `tau = 0.88`, pre-seed `Broca-32M`'s `PlanFsm` opcode/register tokens so `Broca` only decodes `$LITERAL` prose spans.
5. **Native Pi 5 Cortex-A76 `SDOT` Timer Confirmation:** Run `bench_language_center_cascade` natively on `ArmNeonDot` (`asm!("sdot ...")`) during the next physical Pi 5 ApexOS colony sync to replace the interpolated `~140–160 µs/tick` `mts-spinor-v1` estimate and log native Cortex-A76 `StriatumTrm` p50 `ms` in `CHARTER.md` `D21`.
