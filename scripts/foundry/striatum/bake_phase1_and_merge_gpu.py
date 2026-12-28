#!/usr/bin/env python3
"""
Fast Colab GPU Mode-B (`phase1_train.jsonl`, `151,122` rows) `BAAI/bge-small-en-v1.5` Pre-Baker &
Shard Merger (`MSG-004` §A).

Why:
  - Mode A (`phase2_train.jsonl`, `80,440` rows) depends on compiled Rust `Separated Q8_0`
    `WernickeRouter` + `pool_span_boundary_reinforced` (`train_mode_a_canvas.safetensors`, zero
    train/serve drift!).
  - Mode B (`phase1_train.jsonl`, `151,122` rows) uses ONLY `BAAI/bge-small-en-v1.5` `[CLS]`
    L2-normalized embeddings (`Slot 0` query + `Slots 1..=8` passages) and `target_ids` citation /
    abstain supervision (`TOK_ABSTAIN_NO_MATCH = 30525`, `TOK_CITE_BASE = 30526`).
  - Baking Mode B on Colab's L4/A100 Tensor Cores (`FP16`, `batch_size = 1024`) takes ~15 seconds
    and shrinks SSH upload size by ~3.5x!
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.numpy import save_file
from transformers import AutoModel, AutoTokenizer

TOK_ABSTAIN_NO_MATCH = 30525
TOK_CITE_BASE = 30526
STRIATUM_OPCODE_NOP = 67


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1-jsonl", type=Path, required=True)
    ap.add_argument("--mode-a-shard", type=Path, required=True)
    ap.add_argument("--out-shard", type=Path, required=True)
    ap.add_argument("--bge-model", type=str, default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--batch-size", type=int, default=1024)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Mode-B GPU Prebake] loading {args.bge_model} on {device}...")
    tok = AutoTokenizer.from_pretrained(args.bge_model)
    bge = AutoModel.from_pretrained(args.bge_model, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32).to(device).eval()

    # 1. Parse `phase1_train.jsonl` and collect unique strings for batched GPU encoding
    rows_meta: list[tuple[int, list[int], int, list[int]]] = []
    uniq_texts: dict[str, int] = {}
    text_list: list[str] = []

    def intern(s: str) -> int:
        idx = uniq_texts.get(s)
        if idx is None:
            idx = len(text_list)
            uniq_texts[s] = idx
            text_list.append(s)
        return idx

    with args.phase1_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            v = json.loads(line)
            q = (v.get("query") or "").strip()
            if not q:
                continue
            passages = v.get("passages") or []
            target_ids = set(int(x) for x in (v.get("target_ids") or []))
            q_id = intern(q)
            p_ids: list[int] = []
            for p in passages[:8]:
                if isinstance(p, str):
                    p_ids.append(intern(p))
            is_abstain = 1 if (v.get("kind") == "abstain" or TOK_ABSTAIN_NO_MATCH in target_ids) else 0
            cites = [
                (0 if is_abstain else (1 if (TOK_CITE_BASE + c) in target_ids else 0))
                for c in range(len(p_ids))
            ]
            rows_meta.append((q_id, p_ids, is_abstain, cites))

    n_b = len(rows_meta)
    n_u = len(text_list)
    print(f"[Mode-B GPU Prebake] {n_b} Mode-B rows -> {n_u} unique strings ({time.time() - t0:.1f}s)")

    # Sort unique strings by length so tokenized padding wastes near-zero FLOPs!
    order = sorted(range(n_u), key=lambda i: len(text_list[i]))
    embs_f16 = np.zeros((n_u, 384), dtype=np.float16)

    with torch.no_grad():
        for b0 in range(0, n_u, args.batch_size):
            b1 = min(n_u, b0 + args.batch_size)
            batch_ids = order[b0:b1]
            batch_txts = [text_list[i] for i in batch_ids]
            enc = tok(batch_txts, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            out = bge(**enc)
            cls = F.normalize(out.last_hidden_state[:, 0, :384].float(), p=2, dim=-1).to(torch.float16).cpu().numpy()
            embs_f16[batch_ids] = cls
            if (b1 % (args.batch_size * 32) == 0) or b1 == n_u:
                print(f"  encoded {b1}/{n_u} strings ({time.time() - t0:.1f}s)")

    # Assemble Mode-B tensors
    x_b = np.zeros((n_b, 16, 384), dtype=np.float16)
    reg_b = np.zeros((n_b,), dtype=np.uint16)
    mode_b = np.ones((n_b,), dtype=np.uint8)
    verb_b = np.zeros((n_b,), dtype=np.uint8)
    sc_b = np.zeros((n_b,), dtype=np.uint8)
    ops_b = np.full((n_b, 4), STRIATUM_OPCODE_NOP, dtype=np.uint8)
    args_b = np.full((n_b, 4, 4), 255, dtype=np.uint8)
    fid_b = np.full((n_b, 9), 255, dtype=np.uint8)

    for i, (q_id, p_ids, is_abs, cites) in enumerate(rows_meta):
        x_b[i, 0, :] = embs_f16[q_id]
        cm = 0
        for c, pid in enumerate(p_ids):
            x_b[i, 1 + c, :] = embs_f16[pid]
            cm |= 1 << c
            fid_b[i, 1 + c] = cites[c]
        sc_b[i] = cm
        fid_b[i, 0] = is_abs

    print(f"[Mode-B GPU Prebake] merging with Mode-A shard {args.mode_a_shard}...")
    with safe_open(str(args.mode_a_shard), framework="np") as fa:
        merged = {
            "x_canvas_fp16": np.concatenate([x_b, fa.get_tensor("x_canvas_fp16")], axis=0),
            "reg_masks": np.concatenate([reg_b, fa.get_tensor("reg_masks")], axis=0),
            "mode_ids": np.concatenate([mode_b, fa.get_tensor("mode_ids")], axis=0),
            "verb_ids": np.concatenate([verb_b, fa.get_tensor("verb_ids")], axis=0),
            "span_cite_mask": np.concatenate([sc_b, fa.get_tensor("span_cite_mask")], axis=0),
            "target_opcodes": np.concatenate([ops_b, fa.get_tensor("target_opcodes")], axis=0),
            "target_arg_srcs": np.concatenate([args_b, fa.get_tensor("target_arg_srcs")], axis=0),
            "target_fid": np.concatenate([fid_b, fa.get_tensor("target_fid")], axis=0),
        }

    args.out_shard.parent.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(args.out_shard), metadata={"format": "striatum_prebake_v1"})
    sz_gib = args.out_shard.stat().st_size / (1024**3)
    print(
        f"[Mode-B GPU Prebake] wrote {args.out_shard} ({merged['mode_ids'].shape[0]} total rows, "
        f"{sz_gib:.2f} GiB) in {time.time() - t0:.1f}s!"
    )


if __name__ == "__main__":
    main()
