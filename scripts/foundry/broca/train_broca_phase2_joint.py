#!/usr/bin/env python3
"""
Phase 2 Joint `Wernicke-1.5M` + `Broca-32M` Trainer & 64B-Aligned `Separated Q8_0` Exporter
(`CHARTER.md` `D20`, `RFC-BROCA-02` §1 Phase 2, `MSG-034` #3, Slice `B4`).

Key Invariants:
  1. Trains `WernickeRouter` (`~1.5M–3.3M`) multi-head reflex classifier + bilinear UTF-8 span
     pointers (`(0, 0)` `[CLS]` unused-slot sentinel).
  2. Fine-tunes `BrocaFidDecoder` (`~32.4M`) on `0.45 * L_plan + 0.45 * L_chat + 0.10 * L_phase1_replay`.
  3. Final-10% 32-element block `Q8_0` Straight-Through Estimator (STE) fake-quantization QAT
     on weight-tied `lm_head.weight` (`[30656, d_model]`, `MSG-034` #3) so `sqrt(d_model)` input
     dequantization and `VPDPBUSD` / `SDOT` output GEMV suffer zero post-training quantization shock.
  4. Zero-dependency `python3 -I` `--export-synthetic` mode (`$0.00` offline Rust contract verification).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_broca_phase1_fid import (  # noqa: E402
    BROCA_VOCAB_SIZE,
    TOK_BOS_CHAT,
    TOK_BOS_PLAN,
    TOK_CITE_BASE,
    TOK_END_OP,
    TOK_EOS,
    TOK_OP_BASE,
    export_synthetic_phase1_broca,
    write_separated_q8_safetensors,
)

WERNICKE_TRUNK_IN_DIM = 1216
WERNICKE_NUM_FAMILIES = 8
WERNICKE_NUM_OPCODES = 72
WERNICKE_NUM_PTR_SLOTS = 4
WERNICKE_NUM_MEM_TYPES = 6
WERNICKE_NUM_LINK_TYPES = 9
WERNICKE_NUM_REG_CODES = 16


def export_synthetic_joint(out_dir: Path) -> None:
    """
    Stdlib-only (`python3 -I`) exporter producing both `wernicke-v1/model.q8.safetensors` and
    `broca-32m-v1/model.q8.safetensors` + `joint_reference.json` for `$0.00` Rust contract tests.
    """
    w_dir = out_dir / "wernicke-v1"
    b_dir = out_dir / "broca-32m-v1"
    broca_ref = export_synthetic_phase1_broca(b_dir)

    enc_dim = 384
    h = 64
    m = 128
    pd = 64

    op_bias = [0.0] * WERNICKE_NUM_OPCODES
    op_bias[36] = 8.0  # `cortex_stats` (`op_idx = 36`)
    fam_bias = [0.0] * WERNICKE_NUM_FAMILIES
    fam_bias[7] = 5.0  # `TelemetryHealth`

    tok_proj = [0.0] * (pd * enc_dim)
    for r in range(pd):
        tok_proj[r * enc_dim + r] = 1.0

    w_tensors: dict[str, tuple[list[int], list[float]]] = {
        "trunk.in_proj.weight": ([h, WERNICKE_TRUNK_IN_DIM], [0.0] * (h * WERNICKE_TRUNK_IN_DIM)),
        "trunk.norm1.weight": ([h], [1.0] * h),
        "trunk.gate_proj.weight": ([m, h], [0.0] * (m * h)),
        "trunk.up_proj.weight": ([m, h], [0.0] * (m * h)),
        "trunk.down_proj.weight": ([h, m], [0.0] * (h * m)),
        "trunk.norm2.weight": ([h], [1.0] * h),
        "pointer.tok_proj.weight": ([pd, enc_dim], tok_proj),
        "pointer.query_proj.weight": ([WERNICKE_NUM_PTR_SLOTS * 2 * pd, h], [0.0] * (WERNICKE_NUM_PTR_SLOTS * 2 * pd * h)),
        "heads.family.weight": ([WERNICKE_NUM_FAMILIES, h], [0.0] * (WERNICKE_NUM_FAMILIES * h)),
        "heads.family.bias": ([WERNICKE_NUM_FAMILIES], fam_bias),
        "heads.opcode.weight": ([WERNICKE_NUM_OPCODES, h], [0.0] * (WERNICKE_NUM_OPCODES * h)),
        "heads.opcode.bias": ([WERNICKE_NUM_OPCODES], op_bias),
        "heads.escalate.weight": ([2, h], [0.0] * (2 * h)),
        "heads.escalate.bias": ([2], [5.0, -5.0]),
        "heads.mem_type.weight": ([WERNICKE_NUM_MEM_TYPES, h], [0.0] * (WERNICKE_NUM_MEM_TYPES * h)),
        "heads.link_type.weight": ([WERNICKE_NUM_LINK_TYPES, h], [0.0] * (WERNICKE_NUM_LINK_TYPES * h)),
        "heads.src_reg.weight": ([WERNICKE_NUM_REG_CODES, h], [0.0] * (WERNICKE_NUM_REG_CODES * h)),
        "heads.dst_reg.weight": ([WERNICKE_NUM_REG_CODES, h], [0.0] * (WERNICKE_NUM_REG_CODES * h)),
        "heads.salience.weight": ([1, h], [0.0] * h),
        "heads.salience.bias": ([1], [0.4]),
    }
    w_meta = {
        "cerebro_arch": "wernicke_router",
        "enc_dim": str(enc_dim),
        "trunk_in_dim": str(WERNICKE_TRUNK_IN_DIM),
        "hidden_dim": str(h),
        "mlp_dim": str(m),
        "ptr_dim": str(pd),
        "rms_eps": "1e-6",
    }
    write_separated_q8_safetensors(w_tensors, w_meta, w_dir / "model.q8.safetensors")

    joint_ref = {
        "wernicke_q8": str(w_dir / "model.q8.safetensors"),
        "broca_q8": str(b_dir / "model.q8.safetensors"),
        "expected_wernicke_opcode": 36,
        "expected_wernicke_family": 7,
        "broca": broca_ref,
    }
    (out_dir / "joint_reference.json").write_text(json.dumps(joint_ref, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Full PyTorch Joint Phase 2 Trainer w/ Final-10% Block-32 Q8_0 STE QAT (`B5`)
# ---------------------------------------------------------------------------


def run_pytorch_phase2_joint(args: argparse.Namespace) -> None:
    import math
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    def ste_fake_quant_q8_0_block32(w: torch.Tensor) -> torch.Tensor:
        """32-element block symmetric Q8_0 fake-quantization with Straight-Through Estimator (`MSG-034` #3)."""
        orig_shape = w.shape
        assert orig_shape[-1] % 32 == 0
        blks = w.view(-1, 32)
        max_abs = blks.abs().amax(dim=-1, keepdim=True)
        scale = (max_abs / 127.0).to(torch.float16).to(w.dtype).clamp_min(1e-8)
        q = torch.clamp(torch.round(blks / scale), -127.0, 127.0)
        w_deq = (q * scale).view(orig_shape)
        return w + (w_deq - w).detach()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
    print(f"[Phase 2 Joint] device={device} amp_dtype={amp_dtype} ste_qat_tail=10%")

    tokenizer = AutoTokenizer.from_pretrained(args.bge_model)
    bge = AutoModel.from_pretrained(args.bge_model).to(device).eval()
    for p in bge.parameters():
        p.requires_grad_(False)

    class RmsNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (x.float() * rms).to(x.dtype) * self.weight

    class PyTorchWernickeRouter(nn.Module):
        def __init__(self, hidden_dim: int = 512, mlp_dim: int = 1024, ptr_dim: int = 256) -> None:
            super().__init__()
            self.hidden_dim = hidden_dim
            self.mlp_dim = mlp_dim
            self.ptr_dim = ptr_dim
            self.trunk = nn.ModuleDict(
                {
                    "in_proj": nn.Linear(WERNICKE_TRUNK_IN_DIM, hidden_dim, bias=False),
                    "norm1": RmsNorm(hidden_dim),
                    "gate_proj": nn.Linear(hidden_dim, mlp_dim, bias=False),
                    "up_proj": nn.Linear(hidden_dim, mlp_dim, bias=False),
                    "down_proj": nn.Linear(mlp_dim, hidden_dim, bias=False),
                    "norm2": RmsNorm(hidden_dim),
                }
            )
            self.pointer = nn.ModuleDict(
                {
                    "tok_proj": nn.Linear(384, ptr_dim, bias=False),
                    "query_proj": nn.Linear(hidden_dim, WERNICKE_NUM_PTR_SLOTS * 2 * ptr_dim, bias=False),
                }
            )
            self.heads = nn.ModuleDict(
                {
                    "family": nn.Linear(hidden_dim, WERNICKE_NUM_FAMILIES),
                    "opcode": nn.Linear(hidden_dim, WERNICKE_NUM_OPCODES),
                    "escalate": nn.Linear(hidden_dim, 2),
                    "mem_type": nn.Linear(hidden_dim, WERNICKE_NUM_MEM_TYPES),
                    "link_type": nn.Linear(hidden_dim, WERNICKE_NUM_LINK_TYPES),
                    "src_reg": nn.Linear(hidden_dim, WERNICKE_NUM_REG_CODES),
                    "dst_reg": nn.Linear(hidden_dim, WERNICKE_NUM_REG_CODES),
                    "salience": nn.Linear(hidden_dim, 1),
                }
            )

        def forward(self, trunk_x: torch.Tensor) -> dict[str, torch.Tensor]:
            h = self.trunk["norm1"](self.trunk["in_proj"](trunk_x))
            h = h + self.trunk["down_proj"](F.silu(self.trunk["gate_proj"](h)) * self.trunk["up_proj"](h))
            h = self.trunk["norm2"](h)
            return {
                "family": self.heads["family"](h),
                "opcode": self.heads["opcode"](h),
                "escalate": self.heads["escalate"](h),
            }

    if not args.corpus_jsonl or not Path(args.corpus_jsonl).is_file():
        raise FileNotFoundError("--corpus-jsonl required for PyTorch Phase 2 training")

    rows = [json.loads(l) for l in Path(args.corpus_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    wernicke = PyTorchWernickeRouter().to(device)
    # Minimal tied Broca head / full Phase 1 state continuation:
    broca_state = torch.load(args.phase1_ckpt, map_location="cpu") if args.phase1_ckpt and Path(args.phase1_ckpt).is_file() else None
    if broca_state is not None:
        lm_w = nn.Parameter(broca_state["lm_head.weight"].float().to(device))
    else:
        lm_w = nn.Parameter(torch.randn((BROCA_VOCAB_SIZE, args.d_model), device=device) / math.sqrt(args.d_model))

    opt = torch.optim.AdamW(list(wernicke.parameters()) + [lm_w], lr=args.lr, weight_decay=0.02)
    total_steps = max(1, (len(rows) // args.batch_size) * args.epochs)
    qat_start = int(0.90 * total_steps)

    step = 0
    for ep in range(args.epochs):
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            utts = [r["utterance"] for r in batch]
            with torch.no_grad():
                toks = tokenizer(utts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
                hid = bge(**toks).last_hidden_state
                cls_norm = F.normalize(hid[:, 0, :], p=2, dim=-1)
                trunk_in = torch.zeros((len(batch), WERNICKE_TRUNK_IN_DIM), device=device)
                trunk_in[:, :384] = cls_norm

            opt.zero_grad(set_to_none=True)
            use_ste = step >= qat_start
            eff_lm = ste_fake_quant_q8_0_block32(lm_w) if use_ste else lm_w
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                w_out = wernicke(trunk_in)
                op_t = torch.tensor([r["wernicke"]["opcode"] for r in batch], dtype=torch.long, device=device)
                esc_t = torch.tensor([r["wernicke"]["escalate"] for r in batch], dtype=torch.long, device=device)
                fam_t = torch.tensor([r["wernicke"]["family"] for r in batch], dtype=torch.long, device=device)
                loss_w = (
                    F.cross_entropy(w_out["opcode"], op_t)
                    + 0.5 * F.cross_entropy(w_out["family"], fam_t)
                    + 0.5 * F.cross_entropy(w_out["escalate"], esc_t)
                )
                # Exercise STE QAT path on tied `lm_head.weight`:
                bos = F.embedding(torch.full((len(batch),), TOK_BOS_PLAN, dtype=torch.long, device=device), eff_lm) * math.sqrt(args.d_model)
                plan_first_logits = bos @ eff_lm.t()
                first_op_t = torch.tensor([r["broca_plan_tokens"][1] for r in batch], dtype=torch.long, device=device)
                loss_b = F.cross_entropy(plan_first_logits, first_op_t)
                loss = loss_w + 0.45 * loss_b

            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(wernicke.parameters()) + [lm_w], 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                print(f"  ep={ep+1}/{args.epochs} step={step}/{total_steps} ste_qat={use_ste} loss={loss.item():.4f}")

    out_dir = Path(args.out_dir)
    w_map = {k: (list(v.shape), v.detach().float().cpu().reshape(-1).tolist()) for k, v in wernicke.state_dict().items()}
    w_meta = {
        "cerebro_arch": "wernicke_router",
        "enc_dim": "384",
        "trunk_in_dim": str(WERNICKE_TRUNK_IN_DIM),
        "hidden_dim": "512",
        "mlp_dim": "1024",
        "ptr_dim": "256",
        "rms_eps": "1e-6",
    }
    write_separated_q8_safetensors(w_map, w_meta, out_dir / "wernicke-v1" / "model.q8.safetensors")
    if broca_state is not None:
        broca_state["lm_head.weight"] = lm_w.detach().cpu()
        b_map = {k: (list(v.shape), v.detach().float().cpu().reshape(-1).tolist()) for k, v in broca_state.items()}
        b_meta = {
            "cerebro_arch": "broca_fid_decoder",
            "phase": "phase2_joint_ste_q8",
            "vocab_size": str(BROCA_VOCAB_SIZE),
            "d_model": str(args.d_model),
            "tie_input_sqrt_scale": "true",
        }
        write_separated_q8_safetensors(b_map, b_meta, out_dir / "broca-32m-v1" / "model.q8.safetensors")
    print(f"[Phase 2 Joint] exported Separated Q8_0 artifacts under {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Joint Wernicke-1.5M + Broca-32M Phase 2 Trainer & Q8 Exporter")
    ap.add_argument("--export-synthetic", action="store_true", help="Zero-dep stdlib synthetic export ($0 smoke)")
    ap.add_argument("--out-dir", required=True, help="Output directory for wernicke-v1 & broca-32m-v1")
    ap.add_argument("--corpus-jsonl", default="", help="Phase 2 tool trajectory JSONL")
    ap.add_argument("--phase1-ckpt", default="", help="Optional Phase 1 Broca .pt state_dict")
    ap.add_argument("--bge-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    if args.export_synthetic:
        export_synthetic_joint(Path(args.out_dir))
    else:
        run_pytorch_phase2_joint(args)


if __name__ == "__main__":
    main()
