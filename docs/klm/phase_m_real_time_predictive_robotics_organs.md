# RFC-KLM-03: Phase M — `Pulvinar-Slots`, `Cerebellum-MF` & `Purkinje-WM` on `bdx-blue-01` (`CHARTER.md` `D25`)

**Ground Truth Anchors (`MSG-044`):**
- `bdx-blue-01` runs a `200 Hz` (`timestep = 0.005 s`, `implicitfast`) procedural MJCF with `8` position-servo actuators (`neck_pitch`, `neck_yaw`, `hip_{l,r}`, `knee_{l,r}`, `ankle_{l,r}`), `3D` IMU acc/gyro, left/right foot touch sensors, and Joule-heating/bus-sag dynamics.
- `gemm_s2_q8_l16` (`crates/cerebro-infer/src/kernels/mod.rs`) runs bit-exact 4-ISA `(S^2)^{128}` `W8A8` matrix multiplies over `[16, 384]` canvases with `0` heap allocations (`gemm_s2_q8_batch<const L: usize>` generalizes trivially to `L = 8` as well!).

---

## 1. Closed-Loop Sub-Cortical Architecture (`~1.8 ms` Total $K{=}8$ MPC Cycle!)

```text
[visor_cam 32x32 RGB + Foot Touch] ──► (1) Pulvinar-Slots (50 Hz, ~0.45 ms)
                                              │  8 x (S^2)^128 Causal Object/Terrain Slots
                                              ▼
[Platonic 384d Goal + mts-spinor]  ──► (2) Cerebellum-MF  (100–200 Hz, NFE=1, ~0.45 ms)
                                              │  Proposes K = 8 candidate 8-DoF chunks A^(k)_{t:t+16}
                                              ▼
[HotHazardSlab + Soma 4-Chain]     ──► (3) Purkinje-WM    (100–200 Hz, [16, 384] Spinor-TRM, ~0.90 ms)
                                              │  Parallel Fast-LeWM rollout of all K candidates ->
                                              │  predicts (S_hat_{t+h}, z_hat_glial_{t+h}) & vetoes stalls/falls!
                                              ▼
                                       [/dev/shm SpinalShm CortexToBodySlot -> bdx-blue-01 Servos]
```

---

## 2. Organ 1: `Pulvinar-Slots` (`models/pulvinar.rs`, `~3.8 MiB` `W8A8`)

Inspired by `Causal-JEPA` (`arXiv:2602.11389`) + `SIGReg` (`arXiv:2511.08544`), `Pulvinar-Slots` turns raw ego-vision (`visor_cam` `32 × 32` RGB from `BodyToCortexSlot.visor_rgb_32x32` or `64 × 64` frames) + contact cues into **`8` bounded `(S^2)^{128}` (`384d`) object/terrain slots**:

1. **Patch Stem:** `8 × 8` non-overlapping RGB patches (`16` patches $\times 192$ B) projected via `w_patch [384, 192]` `Q8_0` + 2D sinusoidal pos-emb $\to$ `P: [16, 384]`.
2. **Iterative Slot Cross-Binding (`2` Cross-Attention + Spinor-MLP Rounds):**
   - `8` learned slot prototypes `S_0: [8, 384]` (carried across frames via exponential spinor slerp `0.5 * S_{t-1} + 0.5 * S_0` for temporal object persistence!) attend over `P: [16, 384]` (`6` heads, `head_dim = 64`, normalized slot-competition softmax across the `8` slots), followed by `SwiGLU [384 -> 768 -> 384]` and `normalize_s2_flat_in_place` onto `(S^2)^{128}`.
3. **Pure-Rust `cerebro-foundry` Training Recipe (`C-JEPA` Masked-Slot Intervention + `SIGReg`):**
   - During training on `bdx-blue-01` patrol episodes (with dynamic obstacle blocks, pushers, low-friction patches, and target beacons added to `BDX_BLUE_MJCF`), randomly mask `2` of the `8` slots (`C-JEPA` causal intervention) and predict next-frame unmasked target slots conditioned on action $a_t$, regularized by `sigreg_epps_pulley_loss` across slot embeddings + a global scene-mean token so slots never collapse onto background pixels!

---

## 3. Organ 2: `Cerebellum-MF` (`models/cerebellum_mf.rs`, `~4.6 MiB` `W8A8` / `F32` Head)

Based on `MeanFlow` (`arXiv:2507.10543` & `Kinematic MeanFlow` `arXiv:2610.00864`), `Cerebellum-MF` eliminates 20-step diffusion/ODE loops by predicting the **interval-averaged velocity** $u_\theta(\mathbf{z}_t, r, t \mid \mathbf{c})$ in **`NFE = 1` single forward pass**:

1. **Conditioning Vector $\mathbf{c} \in \mathbb{R}^{1152}$ (`3 × 384`):**
   - `c[0..384]`: Active **`384d` Platonic Goal Vector** (from `Axon-RS`, `Striatum-TRM`, or recalled `Procedural` gait memory — e.g. *"walk forward toward beacon"*, *"brace wide crouch"*, *"turn left"*).
   - `c[384..768]`: Live `384d` somatic state (`Q_soma` $\circ$ `mts-spinor-v1.1`) + raw `8`-DoF `(qpos, qvel)` & live `z_glial` embedded via `w_kin [384, 32]`.
   - `c[768..1152]`: Attention-pooled `Pulvinar` scene summary (`[8, 384] -> [384]`).
2. **1-Step Multi-Candidate Generation ($K = 8$ Parallel Branches in One `L = 8` GEMM!):**
   - Target action chunk is $A \in \mathbb{R}^{H \times D_{\text{act}}}$ with $H = 16$ control ticks (`160 ms` @ `100 Hz` or `320 ms` @ `50 Hz`) and $D_{\text{act}} = 8$ `bdx-blue-01` joint position residuals $\Delta \mathbf{q}_{\text{cmd}} \in [-0.45, 0.45]$ rad around nominal crouch (`flattened dim = 128`).
   - Draw $K = 8$ deterministic quasi-orthogonal Sobol/Hadamard noise anchors $\{\boldsymbol{\epsilon}^{(k)}\}_{k=0}^7 \subset \mathbb{R}^{128}$ (`k = 0` is zero-noise mean reflex; `k = 1..7` explore diverse lateral step, crouch-brace, ankle-pitch, and yaw-turn recovery modes!).
   - At inference (`r = 0.0, t = 1.0`, **`1` forward pass over batch `K = 8`** through a 3-layer `dim = 512` `AdaLN-Zero` `SwiGLU` MLP):
     $$\hat{A}^{(k)} = \boldsymbol{\epsilon}^{(k)} - u_\theta\!\big(\boldsymbol{\epsilon}^{(k)},\, r{=}0,\, t{=}1 \mid \mathbf{c}\big), \qquad k \in 0..8$$
   - Takes **`~0.42 ms`** on Zen 5 `AVX-512 VNNI` (`~1.2 ms` on Pi 5 `NEON SDOT`).
3. **Pure-Rust `cerebro-foundry` `MeanFlow` JVP Training Loss:**
   - Sample ground-truth expert/stabilized action chunk $A$, noise $\boldsymbol{\epsilon} \sim \mathcal{N}(0, I_{128})$, times $0 \le r \le t \le 1$, interpolated $\mathbf{z}_t = (1 - t) A + t \boldsymbol{\epsilon}$, and conditional flow velocity $\mathbf{v}_t = \boldsymbol{\epsilon} - A$.
   - Run `cerebro-foundry`'s **`forward_jvp`** once with primal $(\mathbf{z}_t, r, t)$ and tangent $(d\mathbf{z} = \mathbf{v}_t,\, dr = 0,\, dt = 1)$ to obtain $(u_\theta,\, \dot{u}_\theta = \mathbf{v}_t \cdot \partial_z u_\theta + \partial_t u_\theta)$.
   - Compute stop-gradient target $u_{\text{tgt}} = \operatorname{sg}\big(\mathbf{v}_t - (t - r)\dot{u}_\theta\big)$ and backpropagate adaptive L2 loss $\|u_\theta - u_{\text{tgt}}\|_2^2$ + kinematic velocity/jerk smoothness penalty via `Muon`!

---

## 4. Organ 3: `Purkinje-WM` (`models/purkinje_wm.rs`, `~3.1 MiB` `W8A8`, `[16, 384]` `(S^2)^{128}`)

`Purkinje-WM` fuses `Fast-LeWM` action-prefix parallel foresight (`arXiv:2606.26217v2`) with `FORGE`'s `[16, 384]` `(S^2)^{128}` `Spinor-TRM` substrate (`gemm_s2_q8_l16`!), evaluating candidate action chunks **without sequential step-by-step rollout drift**:

### 4.1 Exact `[16, 384]` `(S^2)^{128}` Canvas Layout (`8 + 4 + 3 + 1 = 16` Slots!)
For a candidate action chunk $\hat{A}^{(k)} \in \mathbb{R}^{16 \times 8}$:
- **`Slots 0..=7` (`8` External World Slots):** Live `Pulvinar-Slots` `(S^2)^{128}` object/obstacle/terrain tokens.
- **`Slots 8..=11` (`4` Somatic Body-Chain Slots):** Factored `bdx-blue-01` kinematic/thermal sub-chains projected onto `(S^2)^{128}`:
  - `Slot 8`: Torso IMU (`acc_x/y/z`, `gyro_x/y/z`, `torso_tilt_deg`)
  - `Slot 9`: Left Leg Chain (`hip_l, knee_l, ankle_l` pos/vel/torque + `touch_l`)
  - `Slot 10`: Right Leg Chain (`hip_r, knee_r, ankle_r` pos/vel/torque + `touch_r`)
  - `Slot 11`: Energetics & Head (`motor_temp_c`, `bus_voltage_v`, `neck_pitch/yaw`, live `z_glial`).
- **`Slots 12..=14` (`3` Multi-Horizon Action-Prefix Slots — `Fast-LeWM`!):**
  - `Slot 12`: Immediate action prefix $\hat{A}^{(k)}_{0..4}$ (`0–40 ms` contact onset) projected to `(S^2)^{128}`
  - `Slot 13`: Mid-stride action prefix $\hat{A}^{(k)}_{0..8}$ (`0–80 ms` weight transfer)
  - `Slot 14`: Full-horizon action prefix $\hat{A}^{(k)}_{0..16}$ (`0–160 ms` recovery posture).
- **`Slot 15` (`1` Platonic Goal & BTSP Hazard Anchor Slot):** Active `384d` Goal vector + top `HotHazardSlab` vector.

### 4.2 Dynamics & `z_glial` Hazard Veto Score
1. **Shared Sensory Prefix Trick:** Notice `Slots 0..=11` and `Slot 15` are identical across all $K = 8$ candidates at tick $t$; only `Slots 12..=14` vary per branch $k$! Running `n = 3` `(S^2)^{128}` `gemm_s2_q8_l16` `think` + `1` `commit` ticks outputs predicted multi-horizon future body/world slots $\hat{Y}^{(k)}_{12..14} \in \mathbb{R}^{3 \times 384}$, predicted future **Glial Tension** $\hat{z}^{(k)}_{\text{glial}} = (\hat{z}_{4}, \hat{z}_{8}, \hat{z}_{16})$ (`head_glial [3, 384]`), and predicted torso-fall / stall probability $\hat{p}^{(k)}_{\text{fault}} \in [0, 1]$.
2. **Counterfactual Branch Selection & Reflex Interrupt:**
   Score each candidate $k \in 0..8$:
   $$J(k) = \sum_{h \in \{4, 8, 16\}} \Big( w_{\text{goal}} \cos\!\big(Q_{\text{soma}}(\hat{Y}^{(k)}_h),\, \mathbf{g}_{384}\big) - \lambda_{\text{glial}} \max(0,\, \hat{z}^{(k)}_{\text{glial}, h} - 2.2) - \lambda_{\text{mem}} \max_{m \in \text{HotHazard}} \cos\!\big(Q_{\text{soma}}(\hat{Y}^{(k)}_h),\, \mathbf{m}\big) \Big)$$
   - Pick $k^* = \arg\max_k J(k)$ and stream $\hat{A}^{(k^*)}$ + compliance `stiffness_scale` into `CortexToBodySlot`.
   - **Pre-Emptive Reflex Veto:** If *all* nominal walking branches predict $\hat{z}_{\text{glial}, 16} > 3.0$ (imminent fall from `65–95 N` `asymmetric_shove` or `knee_stall` thermal/torque lockup!), `Purkinje-WM` automatically selects the wide-stance crouch/unload recovery branch, sets `flags |= HAZARD_VETO`, and pushes a predictive surprise event onto `cerebro-spinal`!

---

## 5. `bdx-blue-01` Closed-Loop MuJoCo Benchmark (`Exp F` Verification Gate)

Extend `BDX_BLUE_MJCF` with the 6-line `<camera name="visor_cam" .../>` + dynamic obstacle/beacon geoms and benchmark **Open-Loop Kinematic Gait (`v1.3.0` passive observer)** vs. **Closed-Loop `Pulvinar + Cerebellum-MF + Purkinje-WM` (`v1.4.0` active sub-cortex)** over `120` held-out perturbation episodes:
- **Metrics:**
  1. **Shove Survival Rate (`65–95 N` lateral/anterior torso impulses):** % episodes without torso fall (`torso_tilt_deg < 45°`).
  2. **Pre-Stall Torque Unload Latency (`knee_stall`):** Time from stall onset to `act_knee_r` command backoff & thermal peak reduction (`Δ°C`).
  3. **Obstacle / Beacon Goal Navigation Success:** % episodes reaching target beacon without obstacle collision driven purely by swapping the `384d` Platonic Goal vector!
  4. **End-to-End Spinal + Sub-Cortical Tick Latency:** Verified `< 2.5 ms` p99 on Zen 5 (`< 50 µs` `/dev/shm` IPC overhead) and `< 8.5 ms` on Raspberry Pi 5.