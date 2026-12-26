# MuJoCo Somatic Column (`Column 4`) Live Proprioception Bridge (`D16`, `D19`)

Streams real-time `200 Hz` articulated-robot proprioception (`IMU` proper acceleration & angular velocity, torso tilt, peak leg actuator torque, bilateral foot contact force, Joule actuator thermals, and battery bus voltage) from an expressive 10-DoF bipedal droid (**`bdx-blue-01`**, inspired by the open Disney / Google DeepMind / NVIDIA `Blue` BDX research robot) in **Google DeepMind `MuJoCo`** (`Apache-2.0`, `< 1%` single-core CPU, zero NVIDIA GPU required) straight into `CerebroCortex-RS`:

1. **`MtsWindow` `RevIN` 64-Sample Parsing (`crates/cerebro-infer/src/models/mts_jepa.rs`):** Computes per-channel `mean`, `std`, `slope`, and `tail_z_score` (`peak_abs_z`).
2. **Pure-Rust `MtsJepaEncoder` (`mts-jepa-v1`, `3.8 MiB` `Separated Q8_0`):** Encodes `2` fast + `1` slow multi-scale temporal patch tokens per sensor channel into a `256d` somatic latent (`metadata.soma_embedding_b64`) docked to the `384d` semantic hub via `soma_bridge_v1` (`CJEP` `arch_version = 4` Stiefel Orthogonal Procrustes).
3. **Layer-5 Trial-1 BTSP Hazard Plateau (`crates/cerebro/src/ingest.rs`):** Acute physical perturbations (`peak_abs_z >= 2.5`, e.g. an external shove or actuator jam/overheat) immediately promote the somatic episode to `LongTerm` with `3.5×` FSRS stability, `salience >= 0.85`, `somatic_hazard` tag, and `metadata.l5_plasticity = "btsp_plateau"`.

---

## Setup (`/fast` Python `uv` Virtualenv — `< 1s`, `~38 MiB`)

```bash
uv venv --python 3.12 /fast/mujoco-soma-venv
uv pip install --python /fast/mujoco-soma-venv/bin/python mujoco
```

## 1. Headless 3-Episode Verification (`Nominal Patrol` vs `85 N Shove` vs `Knee Stall`)

```bash
/fast/mujoco-soma-venv/bin/python scripts/somatic/mujoco_bdx_soma_bridge.py \
    --demo-episodes \
    --data-dir /home/andre/Projects/CerebroCortex/data
```

## 2. Interactive 3D Desktop Viewer (Shove the Droid Live with Your Mouse!)

```bash
/fast/mujoco-soma-venv/bin/python scripts/somatic/mujoco_bdx_soma_bridge.py \
    --viewer \
    --data-dir /home/andre/Projects/CerebroCortex/data
```

- Double-click `bdx-blue-01` in the 3D window, then hold **`Ctrl + Right-Click` drag** (or `Ctrl + Left-Click` torque drag) to shove or trip the droid.
- Every physical anomaly (`peak_abs_z >= 2.5`) writes a 64-sample `.mts.json` window, runs `MtsJepaEncoder`, mints a `LongTerm` `btsp_plateau` star in Lucida (`http://127.0.0.1:8766/?open=ask`), and becomes immediately queryable in plain English via `"Ask Cortex"`.
