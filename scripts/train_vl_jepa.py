#!/usr/bin/env python3
"""
Offline pretraining & Separated-Q8_0-ready `.safetensors` exporter for `VlJepaPredictor`
(`CHARTER.md` `D18`, Slice `I4` — 50x768 frozen CLIP ViT-B/32 patches + 384d query -> 384d BGE space).

Matches `crates/cerebro-infer/src/models/vl_jepa.rs` 1:1:
  - `uncond_query`                     [512]          F32
  - `pos_embed`                        [51, 512]      F32 (packed to F16 lookup table on first boot)
  - `patch_in.weight`                  [512, 768]     F32 (packed to Separated Q8_0 on first boot)
  - `query_in.weight`                  [512, 384]     F32
  - `blocks.{0..3}.attn_norm.weight`   [512]          F32 (RMSNorm, eps=1e-6)
  - `blocks.{0..3}.attn.{q,k,v,o}_proj.weight` [512, 512]
  - `blocks.{0..3}.mlp_norm.weight`    [512]          F32 (RMSNorm, eps=1e-6)
  - `blocks.{0..3}.mlp.{gate,up}_proj.weight`  [1536, 512]
  - `blocks.{0..3}.mlp.down_proj.weight`       [512, 1536]
  - `final_norm.weight`                [512]          F32
  - `out_proj.weight`                  [384, 512]     F32

Objective:
  Collapse-free Cosine/MSE alignment against frozen `BAAI/bge-small-en-v1.5` targets +
  17-point Epps-Pulley Sketched Isotropic Gaussian Regularization (`SIGReg`, Balestriero & LeCun `LeJEPA`).

Usage:
  # Smoke-export a randomly initialized checkpoint (zero network / zero GPU spend):
  python3 scripts/train_vl_jepa.py --export-synthetic --out /tmp/vl_jepa_bge384_v1.safetensors

  # Train on pre-extracted (patches [N, 50, 768], bge_targets [N, 384], queries [N, 384]) `.pt` dataset:
  python3 scripts/train_vl_jepa.py --dataset data/vl_jepa_pairs.pt --epochs 25 \
      --out ~/.cache/cerebro-models/vl-jepa-bge384-v1/model.safetensors
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def build_torch_modules():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return x * rms * self.weight

    class VlJepaAttention(nn.Module):
        def __init__(self, dim: int = 512, num_heads: int = 8):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.k_proj = nn.Linear(dim, dim, bias=False)
            self.v_proj = nn.Linear(dim, dim, bias=False)
            self.o_proj = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            q = self.q_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            return self.o_proj(attn.transpose(1, 2).contiguous().view(b, s, d))

    class VlJepaSwiGlu(nn.Module):
        def __init__(self, dim: int = 512, mlp_dim: int = 1536):
            super().__init__()
            self.gate_proj = nn.Linear(dim, mlp_dim, bias=False)
            self.up_proj = nn.Linear(dim, mlp_dim, bias=False)
            self.down_proj = nn.Linear(mlp_dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class VlJepaBlock(nn.Module):
        def __init__(self, dim: int = 512, num_heads: int = 8, mlp_dim: int = 1536, eps: float = 1e-6):
            super().__init__()
            self.attn_norm = RMSNorm(dim, eps)
            self.attn = VlJepaAttention(dim, num_heads)
            self.mlp_norm = RMSNorm(dim, eps)
            self.mlp = VlJepaSwiGlu(dim, mlp_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.attn(self.attn_norm(x))
            x = x + self.mlp(self.mlp_norm(x))
            return x

    class VlJepaPredictor(nn.Module):
        def __init__(
            self,
            num_patches: int = 50,
            patch_dim: int = 768,
            query_dim: int = 384,
            hidden_dim: int = 512,
            num_layers: int = 4,
            num_heads: int = 8,
            mlp_dim: int = 1536,
            target_dim: int = 384,
            eps: float = 1e-6,
        ):
            super().__init__()
            self.uncond_query = nn.Parameter(torch.randn(hidden_dim) * 0.02)
            self.pos_embed = nn.Parameter(torch.randn(num_patches + 1, hidden_dim) * 0.02)
            self.patch_in = nn.Linear(patch_dim, hidden_dim, bias=False)
            self.query_in = nn.Linear(query_dim, hidden_dim, bias=False)
            self.blocks = nn.ModuleList(
                [VlJepaBlock(hidden_dim, num_heads, mlp_dim, eps) for _ in range(num_layers)]
            )
            self.final_norm = RMSNorm(hidden_dim, eps)
            self.out_proj = nn.Linear(hidden_dim, target_dim, bias=False)

        def forward(self, patches: torch.Tensor, query: torch.Tensor | None = None):
            b = patches.size(0)
            if query is None:
                q_tok = self.uncond_query.unsqueeze(0).expand(b, -1)
            else:
                q_tok = self.query_in(query)
            p_toks = self.patch_in(patches)
            x = torch.cat([q_tok.unsqueeze(1), p_toks], dim=1) + self.pos_embed.unsqueeze(0)
            for blk in self.blocks:
                x = blk(x)
            pre_norm = self.out_proj(self.final_norm(x[:, 0, :]))
            emb = pre_norm / (pre_norm.norm(dim=-1, keepdim=True) + 1e-12)
            return pre_norm, emb

    def sigreg_epps_pulley_loss(z: torch.Tensor, num_slices: int = 256) -> torch.Tensor:
        """17-point Epps-Pulley Sketched Isotropic Gaussian Regularizer (`LeJEPA`)."""
        dirs = F.normalize(torch.randn(z.size(-1), num_slices, device=z.device, dtype=z.dtype), dim=0)
        proj = z @ dirs  # [B, M]
        t = torch.linspace(-3.0, 3.0, 17, device=z.device, dtype=z.dtype)  # [17]
        dt = 6.0 / 16.0
        trap = torch.ones_like(t)
        trap[0] = 0.5
        trap[-1] = 0.5
        alpha = dt * trap * torch.exp(-t * t)
        phi = torch.exp(-0.5 * t * t)

        angles = proj.unsqueeze(-1) * t.view(1, 1, -1)  # [B, M, 17]
        c_mean = torch.cos(angles).mean(dim=0)  # [M, 17]
        s_mean = torch.sin(angles).mean(dim=0)  # [M, 17]
        err = ((c_mean - phi.unsqueeze(0)).pow(2) + s_mean.pow(2)) * alpha.unsqueeze(0)
        return err.sum(dim=-1).mean()

    return torch, VlJepaPredictor, sigreg_epps_pulley_loss


def write_minimal_safetensors(tensors: dict[str, tuple[list[int], bytes]], out_path: Path) -> None:
    """Zero-dependency `.safetensors` writer for `--export-synthetic` smoke runs."""
    header: dict[str, object] = {}
    offset = 0
    payload = bytearray()
    for name in sorted(tensors.keys()):
        shape, data = tensors[name]
        end = offset + len(data)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, end]}
        payload.extend(data)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (64 - ((8 + len(header_bytes)) % 64)) % 64
    header_bytes += b" " * pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(len(header_bytes).to_bytes(8, "little"))
        f.write(header_bytes)
        f.write(payload)


def export_synthetic_stdlib(out_path: Path) -> None:
    import struct

    def make_blob(shape: list[int], scale: float, seed: int) -> tuple[list[int], bytes]:
        n = 1
        for dim in shape:
            n *= dim
        vals = [math.sin((i * 7 + seed) * 0.031) * scale for i in range(n)]
        return shape, struct.pack(f"<{n}f", *vals)

    def make_ones(length: int) -> tuple[list[int], bytes]:
        return [length], struct.pack(f"<{length}f", *([1.0] * length))

    tensors: dict[str, tuple[list[int], bytes]] = {
        "uncond_query": make_blob([512], 0.02, 1),
        "pos_embed": make_blob([51, 512], 0.02, 2),
        "patch_in.weight": make_blob([512, 768], 0.03, 3),
        "query_in.weight": make_blob([512, 384], 0.04, 4),
        "final_norm.weight": make_ones(512),
        "out_proj.weight": make_blob([384, 512], 0.04, 99),
    }
    for layer in range(4):
        p = f"blocks.{layer}"
        tensors[f"{p}.attn_norm.weight"] = make_ones(512)
        for idx, proj in enumerate(("q_proj", "k_proj", "v_proj", "o_proj")):
            tensors[f"{p}.attn.{proj}.weight"] = make_blob([512, 512], 0.03, 10 + layer * 10 + idx)
        tensors[f"{p}.mlp_norm.weight"] = make_ones(512)
        tensors[f"{p}.mlp.gate_proj.weight"] = make_blob([1536, 512], 0.025, 50 + layer)
        tensors[f"{p}.mlp.up_proj.weight"] = make_blob([1536, 512], 0.025, 60 + layer)
        tensors[f"{p}.mlp.down_proj.weight"] = make_blob([512, 1536], 0.025, 70 + layer)

    write_minimal_safetensors(tensors, out_path)
    print(f"exported synthetic VL-JEPA checkpoint ({out_path.stat().st_size / (1024 * 1024):.2f} MiB) -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train or export VlJepaPredictor (.safetensors)")
    ap.add_argument("--dataset", type=Path, help="Path to .pt dict with 'patches' [N,50,768] and 'targets' [N,384]")
    ap.add_argument("--out", type=Path, required=True, help="Destination .safetensors path")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--sigreg-lambda", type=float, default=0.15)
    ap.add_argument("--export-synthetic", action="store_true", help="Write deterministic stdlib-only checkpoint")
    args = ap.parse_args()

    if args.export_synthetic:
        export_synthetic_stdlib(args.out)
        return

    if args.dataset is None:
        raise SystemExit("pass --dataset <pairs.pt> or --export-synthetic")

    torch, VlJepaPredictor, sigreg_loss = build_torch_modules()
    from safetensors.torch import save_file

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(args.dataset, map_location="cpu")
    patches = blob["patches"].float()
    targets = torch.nn.functional.normalize(blob["targets"].float(), dim=-1)
    queries = blob.get("queries")
    if queries is not None:
        queries = queries.float()

    model = VlJepaPredictor().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    n = patches.size(0)

    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(n)
        ep_loss = 0.0
        steps = 0
        for start in range(0, n, args.batch_size):
            idx = perm[start : start + args.batch_size]
            if idx.numel() < 4:
                continue
            p_b = patches[idx].to(device)
            t_b = targets[idx].to(device)
            q_b = queries[idx].to(device) if (queries is not None and (steps % 2 == 1)) else None

            pre_norm, emb = model(p_b, q_b)
            align_loss = (1.0 - (emb * t_b).sum(dim=-1)).mean()
            reg_loss = sigreg_loss(pre_norm)
            loss = align_loss + args.sigreg_lambda * reg_loss

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        print(f"epoch {ep:03d}/{args.epochs:03d} | loss={ep_loss / max(steps, 1):.5f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, str(args.out))
    print(f"saved trained VL-JEPA checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
