#!/usr/bin/env python3
"""
Phase 1 Broca-32M Foundry Trainer: Noise-Matched Grounded FiD Reading & Hard-Negative Abstention
(`CHARTER.md` `D20`, `RFC-BROCA-02` §1 Phase 1, `MSG-034` #3, Slice `B4`).

Features:
  - Frozen `BAAI/bge-small-en-v1.5` encoder (`384d` pre-pool `token_states` tap).
  - Semi-Orthogonal Stiefel warm-start (`[30522, 384] @ W_orth[384, 512] -> lm_head.weight[:30522]`)
    with Gemma-style `sqrt(d_model)` tied input lookup scaling + `logit_scale` (`F32 [1]`).
  - Noise-matched encoder jitter (`sigma_tok ~ U[0.03, 0.08]`, `arXiv:2610.39302` §5.1).
  - 65% grounded multi-passage QA (`<CITE_0..7>`), 20% hard-negative `<ABSTAIN_NO_MATCH>`,
    15% structured cortex telemetry-to-prose reading.
  - Zero-dependency `python3 -I` `--export-synthetic` mode (`$0.00` offline Rust contract verification).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

BGE_WORDPIECE_VOCAB_SIZE = 30_522
BROCA_VOCAB_SIZE = 30_656
TOK_BOS_PLAN = 30_522
TOK_BOS_CHAT = 30_523
TOK_EOS = 30_524
TOK_ABSTAIN_NO_MATCH = 30_525
TOK_CITE_BASE = 30_526
TOK_END_OP = 30_537
TOK_OP_BASE = 30_538
TOK_ARG_BASE = 30_605
Q8_BLOCK_SIZE = 32


def f32_to_f16_bits(val: float) -> int:
    """IEEE-754 float32 -> float16 little-endian u16 bits (stdlib-only via struct `'e'`)."""
    return struct.unpack("<H", struct.pack("<e", val))[0]


def f16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def quantize_matrix_q8_0(vals: list[float], rows: int, cols: int) -> tuple[bytes, bytes, bytes]:
    """Quantize `[rows, cols]` (`cols % 32 == 0`) into Separated Q8_0 (`.q8`, `.scale`, `.sum`)."""
    assert len(vals) == rows * cols and cols % Q8_BLOCK_SIZE == 0
    blocks_per_row = cols // Q8_BLOCK_SIZE
    q8_arr = bytearray(rows * cols)
    sc_u16 = []
    sm_i16 = []

    for b_idx in range(rows * blocks_per_row):
        base = b_idx * Q8_BLOCK_SIZE
        blk = vals[base : base + Q8_BLOCK_SIZE]
        max_abs = max((abs(x) for x in blk), default=0.0)
        raw_scale = max_abs / 127.0 if max_abs > 0.0 else 0.0
        sc_bits = f32_to_f16_bits(raw_scale)
        eff_scale = f16_bits_to_f32(sc_bits)
        inv = (1.0 / eff_scale) if (eff_scale > 0.0 and math.isfinite(eff_scale)) else 0.0

        s_acc = 0
        for j, v in enumerate(blk):
            q = int(max(-127.0, min(127.0, round(v * inv))))
            q8_arr[base + j] = q & 0xFF
            s_acc += q
        sc_u16.append(sc_bits)
        sm_i16.append(s_acc)

    sc_bytes = struct.pack(f"<{len(sc_u16)}H", *sc_u16)
    sm_bytes = struct.pack(f"<{len(sm_i16)}h", *sm_i16)
    return bytes(q8_arr), sc_bytes, sm_bytes


def write_separated_q8_safetensors(
    f32_tensors: dict[str, tuple[list[int], list[float]]],
    metadata: dict[str, str],
    out_path: Path,
) -> None:
    """Pack 2D linear tensors into 64-byte-aligned Separated Q8_0 `.q8.safetensors` matching `pack.rs`."""
    entries: list[tuple[int, str, str, list[int], bytes]] = []
    for name in sorted(f32_tensors.keys()):
        shape, vals = f32_tensors[name]
        is_lookup = "word_embeddings" in name or "token_embedding" in name or "position_embedding" in name
        if len(shape) == 2 and (not is_lookup) and (shape[1] % Q8_BLOCK_SIZE == 0):
            rows, cols = shape
            q8_b, sc_b, sm_b = quantize_matrix_q8_0(vals, rows, cols)
            tier = 0 if (len(q8_b) % 64 == 0) else 1
            blocks = cols // Q8_BLOCK_SIZE
            entries.append((tier, f"{name}.q8", "I8", [rows, cols], q8_b))
            entries.append((3, f"{name}.scale", "F16", [rows, blocks], sc_b))
            entries.append((3, f"{name}.sum", "I16", [rows, blocks], sm_b))
        elif len(shape) == 2 and is_lookup:
            u16s = [f32_to_f16_bits(v) for v in vals]
            entries.append((3, name, "F16", shape, struct.pack(f"<{len(u16s)}H", *u16s)))
        else:
            entries.append((2, name, "F32", shape, struct.pack(f"<{len(vals)}f", *vals)))

    entries.sort(key=lambda e: (e[0], e[1]))
    header: dict[str, object] = {"__metadata__": metadata}
    payload = bytearray()
    offset = 0
    for _, name, dtype, shape, raw in entries:
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        payload.extend(raw)
        offset = end

    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (64 - ((8 + len(hdr)) % 64)) % 64
    hdr += b" " * pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(len(hdr).to_bytes(8, "little"))
        fh.write(hdr)
        fh.write(payload)


def write_f32_safetensors(
    f32_tensors: dict[str, tuple[list[int], list[float]]],
    metadata: dict[str, str],
    out_path: Path,
) -> None:
    header: dict[str, object] = {"__metadata__": metadata}
    payload = bytearray()
    offset = 0
    for name in sorted(f32_tensors.keys()):
        shape, vals = f32_tensors[name]
        raw = struct.pack(f"<{len(vals)}f", *vals)
        end = offset + len(raw)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, end]}
        payload.extend(raw)
        offset = end
    hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (64 - ((8 + len(hdr)) % 64)) % 64
    hdr += b" " * pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(len(hdr).to_bytes(8, "little"))
        fh.write(hdr)
        fh.write(payload)


def det_floats(n: int, seed: int, scale: float = 0.05) -> list[float]:
    s = (seed ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    out = []
    for _ in range(n):
        s ^= (s << 13) & 0xFFFFFFFFFFFFFFFF
        s ^= (s >> 7) & 0xFFFFFFFFFFFFFFFF
        s ^= (s << 17) & 0xFFFFFFFFFFFFFFFF
        out.append((((s % 2000) / 1000.0) - 1.0) * scale)
    return out


def _rms_norm_1d(x: list[float], w: list[float], eps: float) -> list[float]:
    d = len(x)
    ms = sum(v * v for v in x) / float(d)
    inv = 1.0 / math.sqrt(ms + eps)
    return [x[i] * inv * w[i] for i in range(d)]


def export_synthetic_phase1_broca(out_dir: Path) -> dict[str, object]:
    """
    Stdlib-only (`python3 -I`) deterministic synthetic Broca-FiD checkpoint + reference trace
    for `$0.00` Python <-> Rust `.q8.safetensors` greedy-decode parity verification (`Slice B4`).
    """
    d_model = 64
    num_layers = 2
    num_q_heads = 2
    num_kv_heads = 1
    head_dim = 32
    kv_dim = num_kv_heads * head_dim
    mlp_dim = 128
    enc_dim = 384
    num_segments = 12

    # Construct orthogonal chain basis in `lm_head.weight` (`[30656, 64]`) so greedy decode
    # emits an exact verifiable sequence in both `<BOS_CHAT>` and `<BOS_PLAN>`!
    lm = [0.0] * (BROCA_VOCAB_SIZE * d_model)

    def set_row(tok_id: int, pairs: list[tuple[int, float]]) -> None:
        base = tok_id * d_model
        for coord, val in pairs:
            lm[base + coord] = val

    # `<BOS_CHAT>` -> word#4 -> `<CITE_0>` -> `<EOS>`
    set_row(TOK_BOS_CHAT, [(3, 1.0)])
    set_row(4, [(3, 1.0), (4, 1.0)])
    set_row(TOK_CITE_BASE, [(3, -1.0), (4, 4.0), (5, 1.0)])
    # `<BOS_PLAN>` -> `<OP:36 (cortex_stats)>` -> `<END_OP>` -> `<EOS>`
    set_row(TOK_BOS_PLAN, [(0, 1.0)])
    set_row(TOK_OP_BASE + 36, [(0, 1.0), (1, 1.0)])
    set_row(TOK_END_OP, [(0, -1.0), (1, 4.0), (2, 1.0)])
    set_row(TOK_EOS, [(0, -2.0), (1, -2.0), (2, 30.0), (3, -2.0), (4, -2.0), (5, 30.0)])

    ones = [1.0] * d_model
    tensors: dict[str, tuple[list[int], list[float]]] = {
        "lm_head.weight": ([BROCA_VOCAB_SIZE, d_model], lm),
        "seg_embeddings.weight": ([num_segments, enc_dim], [0.0] * (num_segments * enc_dim)),
        "final_norm.weight": ([d_model], ones),
        "logit_scale": ([1], [1.0]),
    }
    for l in range(num_layers):
        tensors[f"layers.{l}.self_attn_norm.weight"] = ([d_model], ones)
        tensors[f"layers.{l}.self_attn.q_proj.weight"] = ([d_model, d_model], [0.0] * (d_model * d_model))
        tensors[f"layers.{l}.self_attn.k_proj.weight"] = ([kv_dim, d_model], [0.0] * (kv_dim * d_model))
        tensors[f"layers.{l}.self_attn.v_proj.weight"] = ([kv_dim, d_model], [0.0] * (kv_dim * d_model))
        tensors[f"layers.{l}.self_attn.o_proj.weight"] = ([d_model, d_model], [0.0] * (d_model * d_model))
        tensors[f"layers.{l}.cross_attn_norm.weight"] = ([d_model], ones)
        tensors[f"layers.{l}.cross_attn.q_proj.weight"] = ([d_model, d_model], [0.0] * (d_model * d_model))
        tensors[f"layers.{l}.cross_attn.k_proj.weight"] = ([kv_dim, enc_dim], [0.0] * (kv_dim * enc_dim))
        tensors[f"layers.{l}.cross_attn.v_proj.weight"] = ([kv_dim, enc_dim], [0.0] * (kv_dim * enc_dim))
        tensors[f"layers.{l}.cross_attn.o_proj.weight"] = ([d_model, d_model], [0.0] * (d_model * d_model))
        tensors[f"layers.{l}.mlp_norm.weight"] = ([d_model], ones)
        tensors[f"layers.{l}.mlp.gate_proj.weight"] = ([mlp_dim, d_model], [0.0] * (mlp_dim * d_model))
        tensors[f"layers.{l}.mlp.up_proj.weight"] = ([mlp_dim, d_model], [0.0] * (mlp_dim * d_model))
        tensors[f"layers.{l}.mlp.down_proj.weight"] = ([d_model, mlp_dim], [0.0] * (d_model * mlp_dim))

    meta = {
        "cerebro_arch": "broca_fid_decoder",
        "phase": "phase1_fid",
        "vocab_size": str(BROCA_VOCAB_SIZE),
        "d_model": str(d_model),
        "num_layers": str(num_layers),
        "num_q_heads": str(num_q_heads),
        "num_kv_heads": str(num_kv_heads),
        "head_dim": str(head_dim),
        "mlp_dim": str(mlp_dim),
        "enc_dim": str(enc_dim),
        "num_segments": str(num_segments),
        "max_gen_len": "64",
        "max_enc_tokens": "128",
        "rope_theta": "10000.0",
        "rms_eps": "1e-6",
        "tie_input_sqrt_scale": "true",
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    write_f32_safetensors(tensors, meta, out_dir / "model.safetensors")
    write_separated_q8_safetensors(tensors, meta, out_dir / "model.q8.safetensors")

    ref = {
        "arch": "broca_fid_decoder",
        "expected_chat_tokens": [4, TOK_CITE_BASE],
        "expected_plan_tokens": [TOK_BOS_PLAN, TOK_OP_BASE + 36, TOK_END_OP, TOK_EOS],
        "expected_plan_tool": "cortex_stats",
    }
    (out_dir / "phase1_reference.json").write_text(json.dumps(ref, indent=2), encoding="utf-8")
    return ref


# ---------------------------------------------------------------------------
# Full PyTorch Blackwell RTX 5090 / Colab A100 Phase 1 FiD Trainer (`B5`)
# ---------------------------------------------------------------------------


def run_pytorch_phase1_training(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    print(f"[Broca Phase 1] device={device} amp_dtype={amp_dtype} out_dir={args.out_dir}")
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

    def apply_neox_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T, D], cos/sin: [1, 1, T, D/2]
        half = x.shape[-1] // 2
        x0, x1 = x[..., :half], x[..., half:]
        return torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1)

    class BrocaBlock(nn.Module):
        def __init__(self, d_model: int, n_q: int, n_kv: int, hd: int, mlp_dim: int, enc_dim: int) -> None:
            super().__init__()
            self.n_q, self.n_kv, self.hd = n_q, n_kv, hd
            self.group = n_q // n_kv
            kv_dim = n_kv * hd
            self.self_attn_norm = RmsNorm(d_model)
            self.self_attn = nn.ModuleDict(
                {
                    "q_proj": nn.Linear(d_model, d_model, bias=False),
                    "k_proj": nn.Linear(d_model, kv_dim, bias=False),
                    "v_proj": nn.Linear(d_model, kv_dim, bias=False),
                    "o_proj": nn.Linear(d_model, d_model, bias=False),
                }
            )
            self.cross_attn_norm = RmsNorm(d_model)
            self.cross_attn = nn.ModuleDict(
                {
                    "q_proj": nn.Linear(d_model, d_model, bias=False),
                    "k_proj": nn.Linear(enc_dim, kv_dim, bias=False),
                    "v_proj": nn.Linear(enc_dim, kv_dim, bias=False),
                    "o_proj": nn.Linear(d_model, d_model, bias=False),
                }
            )
            self.mlp_norm = RmsNorm(d_model)
            self.mlp = nn.ModuleDict(
                {
                    "gate_proj": nn.Linear(d_model, mlp_dim, bias=False),
                    "up_proj": nn.Linear(d_model, mlp_dim, bias=False),
                    "down_proj": nn.Linear(mlp_dim, d_model, bias=False),
                }
            )

        def forward(
            self,
            x: torch.Tensor,
            enc_states: torch.Tensor,
            enc_mask: torch.Tensor | None,
            cos: torch.Tensor,
            sin: torch.Tensor,
        ) -> torch.Tensor:
            b, t, d = x.shape
            nx = self.self_attn_norm(x)
            q = self.self_attn["q_proj"](nx).view(b, t, self.n_q, self.hd).transpose(1, 2)
            k = self.self_attn["k_proj"](nx).view(b, t, self.n_kv, self.hd).transpose(1, 2)
            v = self.self_attn["v_proj"](nx).view(b, t, self.n_kv, self.hd).transpose(1, 2)
            q = apply_neox_rope(q, cos[:, :, :t, :], sin[:, :, :t, :])
            k = apply_neox_rope(k, cos[:, :, :t, :], sin[:, :, :t, :])
            k = k.repeat_interleave(self.group, dim=1)
            v = v.repeat_interleave(self.group, dim=1)
            sa = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.self_attn["o_proj"](sa.transpose(1, 2).contiguous().view(b, t, d))

            cnx = self.cross_attn_norm(x)
            cq = self.cross_attn["q_proj"](cnx).view(b, t, self.n_q, self.hd).transpose(1, 2)
            ck = self.cross_attn["k_proj"](enc_states).view(b, -1, self.n_kv, self.hd).transpose(1, 2)
            cv = self.cross_attn["v_proj"](enc_states).view(b, -1, self.n_kv, self.hd).transpose(1, 2)
            ck = ck.repeat_interleave(self.group, dim=1)
            cv = cv.repeat_interleave(self.group, dim=1)
            attn_bias = None
            if enc_mask is not None:
                attn_bias = torch.zeros((b, 1, 1, enc_mask.shape[1]), dtype=cq.dtype, device=cq.device)
                attn_bias.masked_fill_(~enc_mask[:, None, None, :].bool(), float("-inf"))
            ca = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=attn_bias, is_causal=False)
            x = x + self.cross_attn["o_proj"](ca.transpose(1, 2).contiguous().view(b, t, d))

            mnx = self.mlp_norm(x)
            h = F.silu(self.mlp["gate_proj"](mnx)) * self.mlp["up_proj"](mnx)
            return x + self.mlp["down_proj"](h)

    class PyTorchBrocaFidDecoder(nn.Module):
        def __init__(self, d_model: int = 512, n_layers: int = 8, n_q: int = 8, n_kv: int = 2, mlp_dim: int = 1536) -> None:
            super().__init__()
            self.d_model = d_model
            self.hd = d_model // n_q
            self.lm_head = nn.Linear(d_model, BROCA_VOCAB_SIZE, bias=False)
            self.seg_embeddings = nn.Embedding(12, 384)
            nn.init.normal_(self.seg_embeddings.weight, mean=0.0, std=0.02)
            self.layers = nn.ModuleList([BrocaBlock(d_model, n_q, n_kv, self.hd, mlp_dim, 384) for _ in range(n_layers)])
            self.final_norm = RmsNorm(d_model)
            self.logit_scale = nn.Parameter(torch.ones(1))

            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2).float() / self.hd))
            pos = torch.arange(0, 256).float()
            angles = torch.outer(pos, inv_freq)
            self.register_buffer("rope_cos", angles.cos()[None, None, :, :], persistent=False)
            self.register_buffer("rope_sin", angles.sin()[None, None, :, :], persistent=False)

        @torch.no_grad()
        def warm_start_from_bge(self, bge_word_emb: torch.Tensor) -> None:
            # Semi-Orthogonal Stiefel warm-start (`MSG-033` #2):
            proj = torch.empty((384, self.d_model), device=bge_word_emb.device, dtype=torch.float32)
            nn.init.orthogonal_(proj)
            projected = bge_word_emb.float() @ proj
            projected = projected / (projected.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)) * (1.0 / math.sqrt(self.d_model))
            self.lm_head.weight.data[:BGE_WORDPIECE_VOCAB_SIZE] = projected
            nn.init.normal_(self.lm_head.weight.data[BGE_WORDPIECE_VOCAB_SIZE:], mean=0.0, std=1.0 / math.sqrt(self.d_model))

        def forward(self, input_ids: torch.Tensor, enc_states: torch.Tensor, enc_mask: torch.Tensor | None = None) -> torch.Tensor:
            x = F.embedding(input_ids, self.lm_head.weight) * math.sqrt(self.d_model)
            for blk in self.layers:
                x = blk(x, enc_states, enc_mask, self.rope_cos.to(x.dtype), self.rope_sin.to(x.dtype))
            x = self.final_norm(x)
            return self.lm_head(x) * self.logit_scale

    model = PyTorchBrocaFidDecoder(
        d_model=args.d_model,
        n_layers=args.num_layers,
        n_q=args.num_q_heads,
        n_kv=args.num_kv_heads,
        mlp_dim=args.mlp_dim,
    ).to(device)
    model.warm_start_from_bge(bge.embeddings.word_embeddings.weight)

    if not args.corpus_jsonl or not Path(args.corpus_jsonl).is_file():
        raise FileNotFoundError(
            f"--corpus-jsonl '{args.corpus_jsonl}' required for full GPU training (use --export-synthetic for $0 smoke)"
        )

    rows = [json.loads(line) for line in Path(args.corpus_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    total_steps = max(1, (len(rows) // args.batch_size) * args.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.1)

    step = 0
    for ep in range(args.epochs):
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            queries = [r["query"] for r in batch]
            passages = [r.get("passages", []) for r in batch]

            with torch.no_grad():
                q_tok = tokenizer(queries, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
                q_hid = bge(**q_tok).last_hidden_state + model.seg_embeddings.weight[0]
                bank_chunks = [q_hid]
                mask_chunks = [q_tok["attention_mask"]]
                max_p = max((len(ps) for ps in passages), default=0)
                for p_idx in range(min(max_p, 5)):
                    p_texts = [ps[p_idx] if p_idx < len(ps) else "" for ps in passages]
                    p_tok = tokenizer(p_texts, padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
                    p_hid = bge(**p_tok).last_hidden_state + model.seg_embeddings.weight[1 + p_idx]
                    has_p = torch.tensor([1 if p_idx < len(ps) else 0 for ps in passages], device=device)[:, None]
                    bank_chunks.append(p_hid)
                    mask_chunks.append(p_tok["attention_mask"] * has_p)
                enc_bank = torch.cat(bank_chunks, dim=1)
                enc_mask = torch.cat(mask_chunks, dim=1)
                sigma = 0.03 + 0.05 * torch.rand((enc_bank.shape[0], 1, 1), device=device)
                enc_bank = enc_bank + sigma * torch.randn_like(enc_bank)

            max_t = max(len(r["target_ids"]) for r in batch)
            inp = torch.full((len(batch), max_t), 0, dtype=torch.long, device=device)
            tgt = torch.full((len(batch), max_t), -100, dtype=torch.long, device=device)
            for bi, r in enumerate(batch):
                seq = [TOK_BOS_CHAT] + list(r["target_ids"])
                t_seq = list(r["target_ids"]) + [TOK_EOS]
                inp[bi, : len(r["target_ids"])] = torch.tensor(seq[: len(r["target_ids"])], device=device)
                tgt[bi, : len(r["target_ids"])] = torch.tensor(t_seq[: len(r["target_ids"])], device=device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                logits = model(inp, enc_bank, enc_mask)
                loss = F.cross_entropy(logits.view(-1, BROCA_VOCAB_SIZE), tgt.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                print(f"  ep={ep+1}/{args.epochs} step={step}/{total_steps} loss={loss.item():.4f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "phase1_fid.pt")
    f32_map = {k: (list(v.shape), v.detach().float().cpu().reshape(-1).tolist()) for k, v in model.state_dict().items()}
    meta = {
        "cerebro_arch": "broca_fid_decoder",
        "phase": "phase1_fid",
        "vocab_size": str(BROCA_VOCAB_SIZE),
        "d_model": str(args.d_model),
        "num_layers": str(args.num_layers),
        "num_q_heads": str(args.num_q_heads),
        "num_kv_heads": str(args.num_kv_heads),
        "head_dim": str(args.d_model // args.num_q_heads),
        "mlp_dim": str(args.mlp_dim),
        "enc_dim": "384",
        "num_segments": "12",
        "tie_input_sqrt_scale": "true",
    }
    write_separated_q8_safetensors(f32_map, meta, out_dir / "model.q8.safetensors")
    print(f"[Broca Phase 1] exported {out_dir / 'model.q8.safetensors'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Broca-32M Phase 1 Grounded FiD Reading & Abstention Trainer")
    ap.add_argument("--export-synthetic", action="store_true", help="Zero-dep stdlib synthetic export ($0 smoke)")
    ap.add_argument("--out-dir", required=True, help="Output directory for checkpoints & .q8.safetensors")
    ap.add_argument("--corpus-jsonl", default="", help="Phase 1 grounded QA + abstention JSONL path")
    ap.add_argument("--bge-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--num-layers", type=int, default=8)
    ap.add_argument("--num-q-heads", type=int, default=8)
    ap.add_argument("--num-kv-heads", type=int, default=2)
    ap.add_argument("--mlp-dim", type=int, default=1536)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=6e-4)
    args = ap.parse_args()

    if args.export_synthetic:
        export_synthetic_phase1_broca(Path(args.out_dir))
    else:
        run_pytorch_phase1_training(args)


if __name__ == "__main__":
    main()
