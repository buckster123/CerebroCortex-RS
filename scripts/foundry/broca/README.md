# Wernicke-1.5M + Broca-32M Language Center Foundry Playbook (`CHARTER.md` `D20`, Slices `B4`–`B5`)

Two-phase Blackwell (`RTX 5090`) / Colab (`A100`) training, 67-tool execution-verified trajectory distillation, final-10% block-32 `Q8_0` Straight-Through Estimator (STE) QAT, and 64-byte-aligned `Separated Q8_0` `.q8.safetensors` export targeting [`buckmazzta/cerebro-models`](https://huggingface.co/buckmazzta/cerebro-models) (`wernicke-v1/` and `broca-32m-v1/`).

> **Hard Spend Gate (`MSG-034`):** Never rent or boot Vast.ai instances from automated tests or CI. Always verify the `$0.00` offline `python3 -I` contract roundtrip first, present a preflight cost/time estimate, and obtain explicit spend sign-off before renting cloud GPUs. Always verify `ACTIVE_INSTANCES: 0` (`$0.00/hr`) upon teardown.

---

## 1. `$0.00` Offline Local Contract Verification (`python3 -I` $\leftrightarrow$ Rust)

All three scripts support zero-dependency stdlib-only (`python3 -I`) execution verified automatically by `cargo test -p cerebro-infer --test b4_broca_foundry_roundtrip`:

```bash
python3 -I scripts/foundry/broca/build_broca_tool_corpus.py --export-synthetic \
    --count 134 --out /tmp/broca_foundry_smoke/tool_corpus.jsonl

python3 -I scripts/foundry/broca/train_broca_phase1_fid.py --export-synthetic \
    --out-dir /tmp/broca_foundry_smoke/phase1

python3 -I scripts/foundry/broca/train_broca_phase2_joint.py --export-synthetic \
    --out-dir /tmp/broca_foundry_smoke/phase2
```

---

## 2. Two-Phase Cloud GPU Foundry Run (`Slice B5`, Spend-Gated)

1. **Synthesize & Verify 67-Tool Trajectory Corpus (`~75,000` rows):**
   ```bash
   python3 scripts/foundry/broca/build_broca_tool_corpus.py \
       --count 75000 --out /fast/foundry/broca_tool_corpus.jsonl
   ```
2. **Phase 1 — Noise-Matched Grounded FiD Reading & `<ABSTAIN_NO_MATCH>` Pretrain (`~25–35 min` on `2× RTX 5090`):**
   ```bash
   python3 scripts/foundry/broca/train_broca_phase1_fid.py \
       --corpus-jsonl /fast/foundry/phase1_fid_qa.jsonl \
       --out-dir /fast/foundry/broca-phase1 \
       --epochs 3 --batch-size 64 --lr 6e-4
   ```
3. **Phase 2 — Joint `Wernicke-1.5M` + `Broca-32M` Distillation w/ Final-10% `Q8_0` STE QAT (`~30–45 min` on `2× RTX 5090`):**
   ```bash
   python3 scripts/foundry/broca/train_broca_phase2_joint.py \
       --corpus-jsonl /fast/foundry/broca_tool_corpus.jsonl \
       --phase1-ckpt /fast/foundry/broca-phase1/phase1_fid.pt \
       --out-dir /fast/foundry/language-center-v1 \
       --epochs 3 --batch-size 64 --lr 3e-4
   ```
4. **Publish to `buckmazzta/cerebro-models` & Verify Teardown:**
   Upload `wernicke-v1/model.q8.safetensors` (`~1.5 MiB`) and `broca-32m-v1/model.q8.safetensors` (`~34 MiB`), verify local `CPU SIMD` vs. `Vulkan` parity, and confirm `vastai show instances` reports `0` active instances (`$0.00/hr`).
