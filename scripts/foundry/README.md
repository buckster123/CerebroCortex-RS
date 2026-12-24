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
