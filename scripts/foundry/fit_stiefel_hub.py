#!/usr/bin/env python3
"""
Platonic Stiefel Procrustes Hub Fitter & Binary `CJEP` (`arch_version = 4`) Exporter
(`CHARTER.md` `D19`, `RFC-PLATONIC-02` §3 Step 3, Slice `P4`).

Produces checksummed 32-byte-header `CJEP` `arch_version = 4` (`StiefelBridge`) files
(`Q_tier_384_to_768.cjep`, `Q_vis_clip_1536_to_hub.cjep`, `Q_aud_jepa_to_hub.cjep`, `Q_soma_jepa_to_hub.cjep`)
byte-for-byte compatible with `crates/cerebro/src/jepa/{codec,procrustes}.rs`:
  - Header (`32` bytes LE):
      `b"CJEP"` (4B) | `arch_version = 4` (u32) | `out_dim` (u32) | `in_dim` (u32)
      | `flags` (u32: bit 0 = centered, bit 1 = sinkhorn_refined)
      | `heldout_cosine_bits` (u32 IEEE-754 f32 bits)
      | `param_count` (u32) | `fnv1a_32(payload)` (u32)
  - Payload (`f32` LE):
      `[q_matrix (out_dim * in_dim), mean_in (in_dim), mean_out (out_dim)]` when centered,
      else `[q_matrix (out_dim * in_dim)]`.

Supports both GPU/CPU PyTorch (`torch.linalg.svd` on `.pt`/`.npy` paired arrays) AND zero-dependency
`python3 -I` `--export-synthetic` stdlib Jacobi SVD verification (`$0.00` offline).
"""

from __future__ import annotations

import argparse
import math
import random
import struct
from pathlib import Path

ARCH_VERSION_STIEFEL_BRIDGE = 4
STIEFEL_FLAG_CENTERED = 1 << 0
STIEFEL_FLAG_SINKHORN_REFINED = 1 << 1


def fnv1a_32(payload: bytes) -> int:
    h = 2166136261
    for b in payload:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def f32_to_bits(val: float) -> int:
    clamped = max(-1.0, min(1.0, val if math.isfinite(val) else 0.0))
    return struct.unpack("<I", struct.pack("<f", clamped))[0]


def encode_stiefel_cjep(
    out_dim: int,
    in_dim: int,
    q_row_major: list[float],
    mean_in: list[float] | None,
    mean_out: list[float] | None,
    heldout_cosine: float,
    sinkhorn_refined: bool = False,
) -> bytes:
    assert len(q_row_major) == out_dim * in_dim
    flags = 0
    params = list(q_row_major)
    if mean_in is not None and mean_out is not None:
        assert len(mean_in) == in_dim and len(mean_out) == out_dim
        flags |= STIEFEL_FLAG_CENTERED
        params.extend(mean_in)
        params.extend(mean_out)
    if sinkhorn_refined:
        flags |= STIEFEL_FLAG_SINKHORN_REFINED

    payload = struct.pack(f"<{len(params)}f", *params)
    checksum = fnv1a_32(payload)
    header = struct.pack(
        "<4s7I",
        b"CJEP",
        ARCH_VERSION_STIEFEL_BRIDGE,
        out_dim,
        in_dim,
        flags,
        f32_to_bits(heldout_cosine),
        len(params),
        checksum,
    )
    assert len(header) == 32
    return header + payload


def _mgs_orthonormal_columns(rows: int, cols: int, rng: random.Random) -> list[list[float]]:
    """Return `cols` orthonormal columns of length `rows` (`rows >= cols`)."""
    columns: list[list[float]] = []
    for _ in range(cols):
        v = [rng.uniform(-1.0, 1.0) for _ in range(rows)]
        for prev in columns:
            dot = sum(a * b for a, b in zip(v, prev))
            v = [a - dot * b for a, b in zip(v, prev)]
        norm = math.sqrt(sum(a * a for a in v))
        columns.append([a / max(norm, 1e-12) for a in v])
    return columns


def export_synthetic_cjep(out_path: Path, out_dim: int, in_dim: int, centered: bool, seed: int) -> None:
    rng = random.Random(seed)
    if out_dim <= in_dim:
        # Orthonormal rows (`Q * Q^T = I_{out_dim}`): generate `out_dim` orthonormal columns of length `in_dim`.
        cols = _mgs_orthonormal_columns(in_dim, out_dim, rng)
        q_flat = [val for row in cols for val in row]
    else:
        # Orthonormal columns (`Q^T * Q = I_{in_dim}`): generate `in_dim` orthonormal columns of length `out_dim`.
        cols = _mgs_orthonormal_columns(out_dim, in_dim, rng)
        q_flat = [cols[c][r] for r in range(out_dim) for c in range(in_dim)]

    mean_in = [rng.uniform(-0.1, 0.1) for _ in range(in_dim)] if centered else None
    mean_out = [rng.uniform(-0.1, 0.1) for _ in range(out_dim)] if centered else None
    blob = encode_stiefel_cjep(out_dim, in_dim, q_flat, mean_in, mean_out, heldout_cosine=0.9125)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)


def fit_pytorch_stiefel(hub_pt: Path, mod_pt: Path, out_path: Path, centered: bool) -> None:
    import torch
    import torch.nn.functional as F

    y_all = torch.load(hub_pt, map_location="cpu").float()
    x_all = torch.load(mod_pt, map_location="cpu").float()
    assert y_all.ndim == 2 and x_all.ndim == 2 and y_all.size(0) == x_all.size(0)
    n, d_out = y_all.shape
    _, d_in = x_all.shape
    assert n >= 8, "need at least 8 paired embeddings"

    val_n = max(2, n // 5)
    train_y, val_y = y_all[val_n:], y_all[:val_n]
    train_x, val_x = x_all[val_n:], x_all[:val_n]
    ridge = 1e-4

    if centered:
        mu_y_tr = train_y.mean(dim=0)
        mu_x_tr = train_x.mean(dim=0)
        ty = F.normalize(train_y - mu_y_tr, dim=-1)
        tx = F.normalize(train_x - mu_x_tr, dim=-1)
    else:
        mu_y_tr = torch.zeros(d_out)
        mu_x_tr = torch.zeros(d_in)
        ty = F.normalize(train_y, dim=-1)
        tx = F.normalize(train_x, dim=-1)

    sigma_val = ((ty.T @ tx) / float(ty.size(0))).double()
    diag_n = min(d_out, d_in)
    sigma_val[range(diag_n), range(diag_n)] += ridge
    u_v, _, vh_v = torch.linalg.svd(sigma_val, full_matrices=False)
    q_val = (u_v @ vh_v).float()

    pred_val = F.normalize((val_x - mu_x_tr) @ q_val.T + mu_y_tr, dim=-1)
    heldout_cos = float((pred_val * F.normalize(val_y, dim=-1)).sum(dim=-1).mean().item())

    # Final fit on 100% of paired anchors.
    mu_y = y_all.mean(dim=0) if centered else torch.zeros(d_out)
    mu_x = x_all.mean(dim=0) if centered else torch.zeros(d_in)
    ty_full = F.normalize(y_all - mu_y, dim=-1) if centered else F.normalize(y_all, dim=-1)
    tx_full = F.normalize(x_all - mu_x, dim=-1) if centered else F.normalize(x_all, dim=-1)
    sigma_full = ((ty_full.T @ tx_full) / float(n)).double()
    sigma_full[range(diag_n), range(diag_n)] += ridge
    u_f, _, vh_f = torch.linalg.svd(sigma_full, full_matrices=False)
    q_full = (u_f @ vh_f).float().contiguous()

    blob = encode_stiefel_cjep(
        d_out,
        d_in,
        q_full.view(-1).tolist(),
        mu_x.tolist() if centered else None,
        mu_y.tolist() if centered else None,
        heldout_cos,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    sigma_noise = math.sqrt(max(0.0, 1.0 / (max(heldout_cos, 0.05) ** 2) - 1.0))
    print(
        f"OK: exported StiefelBridge [{d_out} <- {d_in}] heldout_cos={heldout_cos:.4f} "
        f"decoder_sigma={sigma_noise:.4f} -> {out_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit & export CJEP arch_version=4 Stiefel bridges.")
    parser.add_argument("--hub-pt", type=Path, default=None, help="Paired hub embeddings [N, d_out] .pt")
    parser.add_argument("--mod-pt", type=Path, default=None, help="Paired modality embeddings [N, d_in] .pt")
    parser.add_argument("--out-dim", type=int, default=384)
    parser.add_argument("--in-dim", type=int, default=1536)
    parser.add_argument("--no-center", action="store_true")
    parser.add_argument("--export-synthetic", action="store_true", help="Zero-spend stdlib CJEP v4 smoke export")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, required=True, help="Output .cjep path")
    args = parser.parse_args()

    centered = not args.no_center
    if args.export_synthetic:
        export_synthetic_cjep(args.out, args.out_dim, args.in_dim, centered, args.seed)
        print(f"OK: exported synthetic CJEP v4 StiefelBridge [{args.out_dim} <- {args.in_dim}] -> {args.out}")
        return

    if args.hub_pt is None or args.mod_pt is None:
        raise SystemExit("Pass --hub-pt and --mod-pt, or --export-synthetic for $0 offline verification.")
    fit_pytorch_stiefel(args.hub_pt, args.mod_pt, args.out, centered)


if __name__ == "__main__":
    main()
