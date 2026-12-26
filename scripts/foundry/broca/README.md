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

1. **Synthesize & Verify 67-Tool + Compound Trajectory Corpus in Compiled Rust (`$0.00` GPU Time):**
   ```bash
   cargo run --release -p cerebro --example eval_language_center -- \
       --verify-corpus /fast/broca-foundry/data/phase2_train.jsonl \
       --bge-dir .fastembed_cache/bge-small-en-v1.5
   ```
2. **Production Dual-5090 DDP Phase 1 + Phase 2 (`foundry_broca_ddp.py`, `~15 min` total on `2× RTX 5090`, `$0.75` actual Vast spend):**
   - Enforces exact row-RMS parity (`0.044194`) across `0..30522` Stiefel-projected BGE rows and `30522..30656` `134` reserved opcode/register rows + `weight_decay = 0.0` on all `RMSNorm` / `logit_scale` / `seg_embeddings` parameters.
   - Mixes `~18%` Phase-1 grounded FiD reading + `<ABSTAIN_NO_MATCH>` + telemetry replay into every Phase-2 joint step (`with broca_ddp.no_sync():` split backward + `broadcast_buffers=False`).
   - Runs final-`15%` 32-element block `Q8_0` Straight-Through Estimator (STE) QAT across all linear projections and weight-tied `lm_head.weight`, then exports 64B-aligned `Separated Q8_0` `wernicke-v1/model.q8.safetensors` (`3.7 MiB`) & `broca-32m-v1/model.q8.safetensors` (`48.1 MiB`).
   ```bash
   export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 NCCL_SHM_DISABLE=1 TOKENIZERS_PARALLELISM=false
   torchrun --nproc_per_node=2 scripts/foundry/broca/foundry_broca_ddp.py \
       --data-dir /workspace/broca-foundry/data \
       --out-dir /workspace/broca-foundry/out \
       --batch-size 128 --phase1-epochs 3 --phase2-epochs 5
   ```
3. **In-Rust `.q8.safetensors` Eval Gate BEFORE Instance Teardown (`MSG-036` Check #3):**
   ```bash
   cargo run --release -p cerebro --example eval_language_center -- \
       --eval-models \
       --wernicke /fast/broca-foundry/out/wernicke-v1/model.q8.safetensors \
       --broca /fast/broca-foundry/out/broca-32m-v1/model.q8.safetensors \
       --bge-dir .fastembed_cache/bge-small-en-v1.5 \
       --phase2-eval /fast/broca-foundry/data/phase2_eval.jsonl \
       --phase1-val /fast/broca-foundry/data/phase1_val.jsonl \
       --out-json /fast/broca-foundry/out/foundry_broca_metrics.json
   ```
4. **Shipped `Slice B5` Empirical Ledger ([`buckmazzta/cerebro-models`](https://huggingface.co/buckmazzta/cerebro-models)):**
   - **`wernicke-v1` (`3.7 MiB` `Q8_0`, `253.7 µs` on Zen 5 `Avx512Vnni`):** **`99.50%`** UTF-8 span exact match · **`98.48%`** escalation accuracy · **`91.17%`** family accuracy · **`81.56%`** 72-opcode accuracy (`2,310` leak-free held-out rows).
   - **`broca-32m-v1` (`48.1 MiB` `Q8_0`, `37.4 ms` `<BOS_PLAN>` / `57.1 ms` `<BOS_CHAT>` on Zen 5 `Avx512Vnni`):** **`100.0%`** `PlanFsm` valid parse rate (`0` invalid parses) · **`88.13%`** 67-tool first-op accuracy · **`84.80%`** exact compound chain accuracy (`809` held-out) · **`84.69%`** `<ABSTAIN_NO_MATCH>` hard-negative recall · **`75.37%`** grounded answer rate (`500` held-out).
   - **Spend & Teardown:** Norway `2× RTX 5090` (`$0.75` total Vast spend, `ACTIVE_INSTANCES: 0`, `$0.00/hr`).
