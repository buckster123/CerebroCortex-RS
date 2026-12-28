# Platonic Blackwell Foundry Playbook (`CHARTER.md` `D19`, Slice `P4`)

Offline training, Matryoshka spectral ordering, and `CJEP` `arch_version = 4` (`StiefelBridge`) export scripts targeting a Vast.ai **`1× NVIDIA RTX 5090` (`32 GB` GDDR7 Blackwell)** dry-run ahead of local `DGX Spark` / `Jetson Thor` deployment.

> **Hard Spend Gate:** Never rent or boot Vast.ai instances from automated tests or CI. Always run the `$0.00` offline `python3 -I` smoke checks first and obtain explicit spend sign-off before renting cloud GPUs. Always verify `ACTIVE_INSTANCES: 0` (`$0.00/hr`) upon teardown.

---

## 1. `$0.00` Offline Local Smoke Verification (`python3 -I` + Rust Roundtrip)

All three Foundry scripts include zero-dependency stdlib (`python3 -I`) modes verified automatically by `cargo test`:

```bash
python3 -I scripts/foundry/build_good_views.py --export-synthetic --rust-dir crates/ \
    --out /tmp/platonic_good_views.jsonl

python3 -I scripts/foundry/train_platonic_text_jepa.py --export-synthetic --tier tiny \
    --export-audio-synthetic --export-mts-synthetic --out-dir /tmp/platonic_foundry_smoke

python3 -I scripts/foundry/fit_stiefel_hub.py --export-synthetic --out-dim 384 --in-dim 1536 \
    --out /tmp/platonic_foundry_smoke/Q_vis_clip_1536_to_hub.cjep
```

---

## 2. Estimated Vast.ai `RTX 5090` Compute Budget (Preflight Estimate)

| Stage | Workload | Est. Wall Time (`1× RTX 5090` @ `~$0.48/hr`) | Est. Spend |
| :--- | :--- | :---: | :---: |
| **Stage 0 (Local CPU, `$0`)** | `build_good_views.py` over multi-caption JSON + permissive MIT/Apache Rust repos | `~15 min` local | **`$0.00`** |
| **Stage 1 (`33M` Edge Hub)** | `train_platonic_text_jepa.py --tier 33m` (`bf16`, `SIGReg` `1024` slices, `clip_grad_norm=1.0`) | `~2.5 – 4.0 hrs` | **`~$1.20 – $2.00`** |
| **Stage 2 (`109M` Matryoshka Hub)** | `train_platonic_text_jepa.py --tier 109m` (`768d`, `12H × 64d`, spectral PCA `0..384` ordering) | `~5.0 – 8.0 hrs` | **`~$2.40 – $4.00`** |
| **Stage 3 (Stiefel Hub Docking)** | `fit_stiefel_hub.py` (`Q_tier_384_to_768.cjep`, `Q_vis_clip_1536_to_hub.cjep`, `Q_aud_jepa_to_hub.cjep`) + `cargo test --features cuda` parity check | `~0.5 – 1.0 hr` | **`~$0.25 – $0.50`** |
| **Total Dry-Run Estimate** | Full multi-tier Platonic Foundry pass + artifact download + verified teardown | **`~8 – 13 hrs`** | **`~$3.85 – $6.50`** |

---

## 3. `CHARTER.md` `D21` Spinor-Cybernetics & `striatum-trm-v1` Foundry (`MSG-004`)

### A. `$0.00` Local Ryzen `mts-spinor-v1` Teacher Distillation (`soma_bridge_v1` Docking)

```bash
# 1. Export frozen `mts-jepa-v1` 256d teacher targets across real MuJoCo + multi-regime windows
cargo run --release --locked -p cerebro-infer --example export_mts_teacher_targets

# 2. Train `< 500K`-param `mts-spinor-v1` with teacher cosine + next-step Spin-JEPA + block-32 Q8 QAT
/fast/foundry-cpu-venv/bin/python scripts/foundry/soma/train_mts_spinor.py --epochs 28 --batch-size 64

# 3. Verify 64B Q8 alignment, MuJoCo teacher cosine, and `z_glial > 5.0` uniform 5x shock detection
cargo run --release --locked -p cerebro-infer --example verify_distilled_models
```

### B. Local Pre-Bake $\rightarrow$ VRAM-Resident Colab Ultra `striatum-trm-v1` A/B Sweep

```bash
# 1. Local `$0.00` Zen 5 pre-bake (`eval_canvas.safetensors` + `tool_grammar.json` + Mode-A `WernickeRouter` shard)
cargo run --release --locked -p cerebro-infer --example prebake_striatum_canvas -- --eval-only
cargo run --release --locked -p cerebro-infer --example prebake_striatum_canvas -- --phase2-train-only

# 2. On Colab L4/A100 GPU: 15s Tensor-Core Mode-B (`BAAI/bge-small-en-v1.5`) bake & merge -> `train_canvas.safetensors`
python3 scripts/foundry/striatum/bake_phase1_and_merge_gpu.py \
    --phase1-jsonl /content/striatum/phase1_train.jsonl \
    --mode-a-shard /content/striatum/train_mode_a_canvas.safetensors \
    --out-shard /content/striatum/train_canvas.safetensors

# 3. VRAM-resident `--ab-sweep` (`s2_glial` vs `rmsnorm` with MSG-004 Guards 1–3)
python3 scripts/foundry/striatum/train_striatum_trm.py --ab-sweep \
    --train-shard /content/striatum/train_canvas.safetensors \
    --eval-shard /content/striatum/eval_canvas.safetensors \
    --grammar-json /content/striatum/tool_grammar.json \
    --checkpoint-dir /content/striatum/ckpts \
    --epochs 12 --batch-size 1024 --out-dir /content/striatum/out
```
