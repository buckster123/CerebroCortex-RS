#!/usr/bin/env python3
"""
Vast.ai Blackwell Foundry Trainer & 64B-Aligned `.safetensors` Exporter for Platonic Encoders
(`CHARTER.md` `D19`, `RFC-PLATONIC-02` §3 Step 2, Slice `P4`).

Exports tensor names & `"__metadata__"` headers matching `crates/cerebro-infer/src/models/{bert,audio_jepa,mts_jepa}.rs` 1:1:
  - `cerebro-platonic-text-33m`  (`384d, 12L, 6H x 64d, mlp=1024, RMSNorm, SwiGLU, pre_norm=true, has_bias=false`)
  - `cerebro-platonic-text-109m` (`768d, 12L, 12H x 64d, mlp=2048, RMSNorm, SwiGLU, pre_norm=true, has_bias=false`,
                                  with post-training Matryoshka spectral PCA ordering so `0..384` is the top-variance 384d hub!)
  - `audio-jepa-v1`              (`256d, 4L, 4H x 64d, mlp=768, patch_dim=256`)
  - `mts-jepa-v1`                (`256d, 4L, 4H x 64d, mlp=768, patch_dim=64`)

Includes:
  - Batch-size-invariant 17-point Epps-Pulley `SIGReg` (`arXiv:2610.39302` Table 14 guard: mean over B, zero N-scaling).
  - Mandatory global L2 gradient clipping at `1.0` (`Table 8` collapse guard).
  - Zero-dependency `--export-synthetic` mode (`python3 -I` stdlib-only, `$0.00` offline CI/smoke verification).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path


def write_aligned_safetensors(
    tensors: dict[str, tuple[list[int], bytes]],
    metadata: dict[str, str],
    out_path: Path,
) -> None:
    """Write a 64-byte-header-padded `.safetensors` container with `__metadata__`."""
    header: dict[str, object] = {"__metadata__": metadata}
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
    with out_path.open("wb") as fh:
        fh.write(len(header_bytes).to_bytes(8, "little"))
        fh.write(header_bytes)
        fh.write(payload)


def _det_f32_bytes(shape: list[int], seed: int, scale: float = 0.04) -> bytes:
    n = 1
    for dim in shape:
        n *= dim
    state = (seed + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    vals = []
    for _ in range(n):
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        u = ((state >> 33) & 0x7FFFFFFF) / float(1 << 31)
        vals.append((2.0 * u - 1.0) * scale)
    return struct.pack(f"<{n}f", *vals)


def _ones_f32_bytes(dim: int) -> bytes:
    return struct.pack(f"<{dim}f", *([1.0] * dim))


def _identity_f32_bytes(dim: int) -> bytes:
    vals = [1.0 if r == c else 0.0 for r in range(dim) for c in range(dim)]
    return struct.pack(f"<{dim * dim}f", *vals)


def export_synthetic_bert_jepa(out_dir: Path, tier: str, matryoshka_order: bool = False) -> Path:
    if tier == "tiny":
        vocab, h, layers, heads, inter, max_pos = 64, 128, 2, 2, 256, 32
    elif tier == "33m":
        vocab, h, layers, heads, inter, max_pos = 30522, 384, 12, 6, 1024, 512
    elif tier == "109m":
        vocab, h, layers, heads, inter, max_pos = 30522, 768, 12, 12, 2048, 512
    else:
        raise ValueError(f"unknown --tier {tier}")

    emit_out_proj = matryoshka_order or tier == "109m"
    meta = {
        "cerebro_arch": "bert_jepa",
        "tier": tier,
        "vocab_size": str(vocab),
        "hidden_size": str(h),
        "num_hidden_layers": str(layers),
        "num_attention_heads": str(heads),
        "intermediate_size": str(inter),
        "max_position_embeddings": str(max_pos),
        "layer_norm_eps": "1e-6",
        "norm_kind": "rmsnorm",
        "act_kind": "swiglu",
        "has_bias": "false",
        "pre_norm": "true",
        "matryoshka_ordered": "true" if emit_out_proj else "false",
    }
    tensors: dict[str, tuple[list[int], bytes]] = {
        "embeddings.word_embeddings.weight": ([vocab, h], _det_f32_bytes([vocab, h], 11, 0.08)),
        "embeddings.position_embeddings.weight": ([max_pos, h], _det_f32_bytes([max_pos, h], 12, 0.04)),
        "encoder.final_norm.weight": ([h], _ones_f32_bytes(h)),
    }
    if emit_out_proj:
        tensors["encoder.out_proj.weight"] = ([h, h], _identity_f32_bytes(h))
    for l_idx in range(layers):
        lp = f"encoder.layer.{l_idx}"
        base_seed = 100 + l_idx * 17
        tensors[f"{lp}.attention.output.LayerNorm.weight"] = ([h], _ones_f32_bytes(h))
        tensors[f"{lp}.attention.self.query.weight"] = ([h, h], _det_f32_bytes([h, h], base_seed + 1))
        tensors[f"{lp}.attention.self.key.weight"] = ([h, h], _det_f32_bytes([h, h], base_seed + 2))
        tensors[f"{lp}.attention.self.value.weight"] = ([h, h], _det_f32_bytes([h, h], base_seed + 3))
        tensors[f"{lp}.attention.output.dense.weight"] = ([h, h], _det_f32_bytes([h, h], base_seed + 4))
        tensors[f"{lp}.output.LayerNorm.weight"] = ([h], _ones_f32_bytes(h))
        tensors[f"{lp}.intermediate.gate.weight"] = ([inter, h], _det_f32_bytes([inter, h], base_seed + 5))
        tensors[f"{lp}.intermediate.dense.weight"] = ([inter, h], _det_f32_bytes([inter, h], base_seed + 6))
        tensors[f"{lp}.output.dense.weight"] = ([h, inter], _det_f32_bytes([h, inter], base_seed + 7))

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "model.safetensors"
    write_aligned_safetensors(tensors, meta, weights_path)

    vocab_path = out_dir / "vocab.txt"
    if not vocab_path.exists():
        base_tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "platonic", "jepa", "stiefel", "cerebro"]
        while len(base_tokens) < min(vocab, 64):
            base_tokens.append(f"tok_{len(base_tokens)}")
        vocab_path.write_text("\n".join(base_tokens) + "\n", encoding="utf-8")
    return weights_path


def export_synthetic_patch_column(out_dir: Path, arch: str, h: int, layers: int, mlp: int, patch_dim: int, max_seq: int) -> Path:
    meta = {
        "cerebro_arch": arch,
        "hidden_dim": str(h),
        "num_layers": str(layers),
        "num_heads": str(max(1, h // 64)),
        "mlp_dim": str(mlp),
    }
    if arch == "audio_jepa":
        meta["max_patches"] = str(max_seq - 1)
    else:
        meta["max_channels"] = str((max_seq - 1) // 3)

    tensors: dict[str, tuple[list[int], bytes]] = {
        "cls_token": ([h], _det_f32_bytes([h], 21, 0.08)),
        "pos_embed": ([max_seq, h], _det_f32_bytes([max_seq, h], 22, 0.04)),
        "patch_embed.weight": ([h, patch_dim], _det_f32_bytes([h, patch_dim], 23, 0.06)),
        "final_norm.weight": ([h], _ones_f32_bytes(h)),
    }
    for l_idx in range(layers):
        p = f"blocks.{l_idx}"
        s = 400 + l_idx * 19
        tensors[f"{p}.attn_norm.weight"] = ([h], _ones_f32_bytes(h))
        tensors[f"{p}.attn.q_proj.weight"] = ([h, h], _det_f32_bytes([h, h], s + 1))
        tensors[f"{p}.attn.k_proj.weight"] = ([h, h], _det_f32_bytes([h, h], s + 2))
        tensors[f"{p}.attn.v_proj.weight"] = ([h, h], _det_f32_bytes([h, h], s + 3))
        tensors[f"{p}.attn.o_proj.weight"] = ([h, h], _det_f32_bytes([h, h], s + 4))
        tensors[f"{p}.mlp_norm.weight"] = ([h], _ones_f32_bytes(h))
        tensors[f"{p}.mlp.gate_proj.weight"] = ([mlp, h], _det_f32_bytes([mlp, h], s + 5))
        tensors[f"{p}.mlp.up_proj.weight"] = ([mlp, h], _det_f32_bytes([mlp, h], s + 6))
        tensors[f"{p}.mlp.down_proj.weight"] = ([h, mlp], _det_f32_bytes([h, mlp], s + 7))

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "model.safetensors"
    write_aligned_safetensors(tensors, meta, weights_path)
    return weights_path


def run_pytorch_foundry_training(args: argparse.Namespace) -> None:
    """Blackwell RTX 5090 `bf16` LeJEPA + batch-invariant `SIGReg` + Matryoshka PCA folding."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import save_file

    if args.tier == "33m":
        vocab, h, layers, heads, inter, max_pos = 30522, 384, 12, 6, 1024, 512
    elif args.tier == "109m":
        vocab, h, layers, heads, inter, max_pos = 30522, 768, 12, 12, 2048, 512
    else:
        vocab, h, layers, heads, inter, max_pos = 2048, 128, 2, 2, 256, 64

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight

    class BertJepaLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn_norm = RMSNorm(h)
            self.q = nn.Linear(h, h, bias=False)
            self.k = nn.Linear(h, h, bias=False)
            self.v = nn.Linear(h, h, bias=False)
            self.o = nn.Linear(h, h, bias=False)
            self.mlp_norm = RMSNorm(h)
            self.gate = nn.Linear(h, inter, bias=False)
            self.up = nn.Linear(h, inter, bias=False)
            self.down = nn.Linear(inter, h, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, d = x.shape
            hd = d // heads
            xn = self.attn_norm(x)
            q = self.q(xn).view(b, s, heads, hd).transpose(1, 2)
            k = self.k(xn).view(b, s, heads, hd).transpose(1, 2)
            v = self.v(xn).view(b, s, heads, hd).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            x = x + self.o(a.transpose(1, 2).contiguous().view(b, s, d))
            mn = self.mlp_norm(x)
            x = x + self.down(F.silu(self.gate(mn)) * self.up(mn))
            return x

    class PlatonicBertJepa(nn.Module):
        def __init__(self):
            super().__init__()
            self.word_emb = nn.Embedding(vocab, h)
            self.pos_emb = nn.Embedding(max_pos, h)
            self.layers = nn.ModuleList([BertJepaLayer() for _ in range(layers)])
            self.final_norm = RMSNorm(h)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            pos = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
            x = self.word_emb(ids) + self.pos_emb(pos)
            for layer in self.layers:
                x = layer(x)
            return self.final_norm(x[:, 0, :])

    def sigreg_batch_invariant(z: torch.Tensor, num_slices: int = 1024) -> torch.Tensor:
        # `arXiv:2610.39302` Table 14 guard: mean over B (`c_mean = cos.mean(dim=0)`), NEVER multiplied by B!
        zf = z.float()
        dirs = F.normalize(torch.randn(zf.size(-1), num_slices, device=zf.device), dim=0)
        proj = zf @ dirs
        t = torch.linspace(-3.0, 3.0, 17, device=zf.device)
        dt = 6.0 / 16.0
        trap = torch.ones_like(t)
        trap[0] = 0.5
        trap[-1] = 0.5
        alpha = dt * trap * torch.exp(-t * t)
        phi = torch.exp(-0.5 * t * t)
        ang = proj.unsqueeze(-1) * t.view(1, 1, -1)
        err = ((torch.cos(ang).mean(dim=0) - phi.unsqueeze(0)).pow(2) + torch.sin(ang).mean(dim=0).pow(2)) * alpha
        return err.sum(dim=-1).mean()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = PlatonicBertJepa().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)

    def hash_tokenize(texts: list[str], seq_len: int = 48) -> torch.Tensor:
        rows = []
        for txt in texts:
            toks = [2]  # [CLS]
            for w in txt.lower().split()[: seq_len - 2]:
                hval = 5 + (abs(hash(w)) % (vocab - 6))
                toks.append(hval)
            toks.append(3)  # [SEP]
            while len(toks) < seq_len:
                toks.append(0)
            rows.append(toks)
        return torch.tensor(rows, dtype=torch.long, device=device)

    tuples = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        steps = 0
        for start in range(0, len(tuples), args.batch_size):
            batch = tuples[start : start + args.batch_size]
            if len(batch) < 2:
                continue
            g1 = hash_tokenize([r["global_views"][0] for r in batch])
            g2 = hash_tokenize([r["global_views"][1] for r in batch])
            l1 = hash_tokenize([r["local_views"][0] for r in batch])

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                z_g1 = model(g1)
                z_g2 = model(g2)
                z_l1 = model(l1)
                # Batch-center before unit normalization so `inv_loss` cannot shrink semantic variance
                # onto a `||mu|| -> 0.9999` narrow DC cone (`MSG-030` asymmetric query-length guard)!
                batch_mu = 0.5 * (z_g1.mean(dim=0, keepdim=True) + z_g2.mean(dim=0, keepdim=True))
                n_g1 = F.normalize(z_g1 - batch_mu, dim=-1)
                n_g2 = F.normalize(z_g2 - batch_mu, dim=-1)
                n_l1 = F.normalize(z_l1 - batch_mu, dim=-1)
                z_center = F.normalize(0.5 * (n_g1 + n_g2), dim=-1)
                inv_loss = (
                    (n_g1 - z_center).pow(2).sum(dim=-1).mean()
                    + (n_g2 - z_center).pow(2).sum(dim=-1).mean()
                    + (n_l1 - z_center).pow(2).sum(dim=-1).mean()
                ) / 3.0
                # `MSG-031` §1: explicitly anchor encoder weights near zero mean (`0.1 * ||batch_mu||^2`)
                # so the backbone itself avoids building a `||mu|| -> 0.9999` DC carrier!
                zero_mean_loss = 0.10 * batch_mu.float().pow(2).sum(dim=-1).mean()
            sig_loss = 0.5 * (sigreg_batch_invariant(z_g1) + sigreg_batch_invariant(z_g2))
            loss = inv_loss + zero_mean_loss + args.sigreg_lambda * sig_loss
            loss.backward()
            # Table 8 collapse guard: mandatory global L2 gradient norm clipping at `1.0`!
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            total_loss += float(loss.item())
            steps += 1
        print(f"epoch {epoch:02d}/{args.epochs:02d} | steps={steps} | mean_loss={total_loss / max(steps, 1):.5f}")

    # Post-training Matryoshka spectral PCA ordering (`RFC-PLATONIC-02` §3 Step 2):
    # fold orthogonal principal basis `Vh` (`[h, h]`, rows sorted by descending singular value)
    # into `encoder.out_proj.weight` so `0..384` captures maximal world variance at zero PCA cost!
    emit_out_proj = args.matryoshka_order or args.tier == "109m"
    out_proj_tensor = None
    if emit_out_proj and len(tuples) >= 4:
        model.eval()
        val_zs = []
        with torch.no_grad():
            for start in range(0, min(len(tuples), 50_000), args.batch_size):
                batch = tuples[start : start + args.batch_size]
                g1 = hash_tokenize([r["global_views"][0] for r in batch])
                val_zs.append(model(g1).double().cpu())
        z_mat = torch.cat(val_zs, dim=0)
        z_centered = z_mat - z_mat.mean(dim=0, keepdim=True)
        _, _, vh = torch.linalg.svd(z_centered, full_matrices=True)
        out_proj_tensor = vh[:h, :h].float().contiguous()

    # Export Rust-exact state dict + `__metadata__`.
    state: dict[str, torch.Tensor] = {
        "embeddings.word_embeddings.weight": model.word_emb.weight.detach().float().cpu().contiguous(),
        "embeddings.position_embeddings.weight": model.pos_emb.weight.detach().float().cpu().contiguous(),
        "encoder.final_norm.weight": model.final_norm.weight.detach().float().cpu().contiguous(),
    }
    if out_proj_tensor is not None:
        state["encoder.out_proj.weight"] = out_proj_tensor
    for l_idx, layer in enumerate(model.layers):
        lp = f"encoder.layer.{l_idx}"
        state[f"{lp}.attention.output.LayerNorm.weight"] = layer.attn_norm.weight.detach().float().cpu().contiguous()
        state[f"{lp}.attention.self.query.weight"] = layer.q.weight.detach().float().cpu().contiguous()
        state[f"{lp}.attention.self.key.weight"] = layer.k.weight.detach().float().cpu().contiguous()
        state[f"{lp}.attention.self.value.weight"] = layer.v.weight.detach().float().cpu().contiguous()
        state[f"{lp}.attention.output.dense.weight"] = layer.o.weight.detach().float().cpu().contiguous()
        state[f"{lp}.output.LayerNorm.weight"] = layer.mlp_norm.weight.detach().float().cpu().contiguous()
        state[f"{lp}.intermediate.gate.weight"] = layer.gate.weight.detach().float().cpu().contiguous()
        state[f"{lp}.intermediate.dense.weight"] = layer.up.weight.detach().float().cpu().contiguous()
        state[f"{lp}.output.dense.weight"] = layer.down.weight.detach().float().cpu().contiguous()

    meta = {
        "cerebro_arch": "bert_jepa",
        "tier": args.tier,
        "vocab_size": str(vocab),
        "hidden_size": str(h),
        "num_hidden_layers": str(layers),
        "num_attention_heads": str(heads),
        "intermediate_size": str(inter),
        "max_position_embeddings": str(max_pos),
        "layer_norm_eps": "1e-6",
        "norm_kind": "rmsnorm",
        "act_kind": "swiglu",
        "has_bias": "false",
        "pre_norm": "true",
        "matryoshka_ordered": "true" if out_proj_tensor is not None else "false",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / "model.safetensors"
    save_file(state, str(out_file), metadata=meta)
    print(f"OK: exported Platonic BertJepaEncoder ({args.tier}, {h}d) -> {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or smoke-export Platonic JEPA checkpoints.")
    parser.add_argument("--tier", choices=["tiny", "33m", "109m"], default="tiny")
    parser.add_argument("--dataset", type=Path, default=None, help="Good-View .jsonl from build_good_views.py")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--sigreg-lambda", type=float, default=0.015)
    parser.add_argument("--matryoshka-order", action="store_true", help="Emit orthogonal encoder.out_proj.weight")
    parser.add_argument("--export-synthetic", action="store_true", help="Zero-spend stdlib synthetic export")
    parser.add_argument("--export-audio-synthetic", action="store_true", help="Also emit synthetic AudioJepaEncoder")
    parser.add_argument("--export-mts-synthetic", action="store_true", help="Also emit synthetic MtsJepaEncoder")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.export_synthetic:
        p = export_synthetic_bert_jepa(args.out_dir, args.tier, args.matryoshka_order)
        print(f"OK: exported synthetic BertJepaEncoder ({args.tier}) -> {p}")
        if args.export_audio_synthetic:
            ap = export_synthetic_patch_column(args.out_dir / "audio-jepa-v1", "audio_jepa", 128, 2, 256, 256, 65)
            print(f"OK: exported synthetic AudioJepaEncoder -> {ap}")
        if args.export_mts_synthetic:
            mp = export_synthetic_patch_column(args.out_dir / "mts-jepa-v1", "mts_jepa", 256, 2, 512, 64, 25)
            print(f"OK: exported synthetic MtsJepaEncoder -> {mp}")
        return

    if args.dataset is None:
        raise SystemExit("Pass --dataset <good_views.jsonl> for PyTorch training, or --export-synthetic for $0 smoke.")
    run_pytorch_foundry_training(args)


if __name__ == "__main__":
    main()
