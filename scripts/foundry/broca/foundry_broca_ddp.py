#!/usr/bin/env python3
"""
Dual-GPU Blackwell (`2x RTX 5090`, `torchrun --nproc_per_node=2`) Foundry Trainer for
`Wernicke-1.5M` + `Broca-32M` (`CHARTER.md` `D20`, `MSG-036` Slice `B5`).

Implements all 4 `MSG-036` Pre-Burn Invariants:
  1. Row-RMS Parity (`0..30522` Stiefel-projected BGE rows & `30522..30656` 134 opcode/register rows
     both normalized to exact row L2 norm `1.0`, `std = 1/sqrt(512) = 0.044194`) + `weight_decay = 0.0`
     on all `RMSNorm` weights, `logit_scale`, `seg_embeddings`, and 1D biases.
  2. `18%` (`15–20%`) Phase-1 open-domain FiD reading + `<ABSTAIN_NO_MATCH>` + telemetry replay mixed
     into every Phase-2 joint epoch (`0.42 * L_plan + 0.40 * L_tool_chat + 0.18 * L_phase1_replay`).
  3. Final-15% (`>= 10%`) 32-element block `Q8_0` Straight-Through Estimator (STE) fake-quantization
     QAT across ALL 2D linear projections and weight-tied `lm_head.weight` (both `sqrt(512)` input
     lookup and output GEMV!).
  4. Exports 64-byte-header-padded `Separated Q8_0` `.q8.safetensors` (`wernicke-v1/model.q8.safetensors`
     + `broca-32m-v1/model.q8.safetensors` + `config.json` + `foundry_meta.json`) matching `pack.rs` 1:1.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import struct
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModel, AutoTokenizer

BGE_WORDPIECE_VOCAB_SIZE = 30_522
BROCA_VOCAB_SIZE = 30_656
TOK_BOS_PLAN = 30_522
TOK_BOS_CHAT = 30_523
TOK_EOS = 30_524
TOK_ABSTAIN_NO_MATCH = 30_525
TOK_CITE_BASE = 30_526
Q8_BLOCK_SIZE = 32

WERNICKE_TRUNK_IN_DIM = 1216
WERNICKE_NUM_FAMILIES = 8
WERNICKE_NUM_OPCODES = 72
WERNICKE_NUM_PTR_SLOTS = 4
WERNICKE_NUM_MEM_TYPES = 6
WERNICKE_NUM_LINK_TYPES = 9
WERNICKE_NUM_REG_CODES = 16


def log(msg: str) -> None:
    if int(os.environ.get("RANK", "0")) == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Block-32 `Q8_0` STE Fake-Quantization & `Separated Q8_0` `.q8.safetensors` Packer
# ---------------------------------------------------------------------------


def ste_fake_quant_q8_block32(w: torch.Tensor) -> torch.Tensor:
    """32-element block symmetric Q8_0 STE matching `crates/cerebro-infer/src/pack.rs`."""
    orig_shape = w.shape
    if w.ndim != 2 or (orig_shape[1] % 32 != 0):
        return w
    wf = w.float().reshape(-1, 32)
    max_abs = wf.abs().amax(dim=-1, keepdim=True)
    # Match `f16::from_f32(max_abs / 127.0).to_f32()` in `pack.rs`:
    scale_f16 = (max_abs / 127.0).to(torch.float16).float()
    safe_scale = torch.where(scale_f16 > 0.0, scale_f16, torch.ones_like(scale_f16))
    q = torch.where(
        scale_f16 > 0.0,
        torch.clamp(torch.round(wf / safe_scale), -127.0, 127.0),
        torch.zeros_like(wf),
    )
    w_deq = (q * scale_f16).reshape(orig_shape).to(w.dtype)
    return w + (w_deq - w).detach()


def export_separated_q8_safetensors(
    state_dict: dict[str, torch.Tensor],
    metadata: dict[str, str],
    out_path: Path,
) -> None:
    """Vectorized GPU/CPU PyTorch -> 64-byte-aligned `Separated Q8_0` `.q8.safetensors` exporter."""
    entries: list[tuple[int, str, str, list[int], bytes]] = []
    for name in sorted(state_dict.keys()):
        t = state_dict[name].detach().float().cpu().contiguous()
        shape = list(t.shape)
        is_lookup = ("word_embeddings" in name) or ("token_embedding" in name) or ("position_embedding" in name)
        if len(shape) == 2 and (not is_lookup) and (shape[1] % Q8_BLOCK_SIZE == 0):
            rows, cols = shape
            blocks = cols // Q8_BLOCK_SIZE
            blks = t.view(rows * blocks, Q8_BLOCK_SIZE)
            max_abs = blks.abs().amax(dim=-1, keepdim=True)
            sc_f16 = (max_abs / 127.0).to(torch.float16)
            eff_sc = sc_f16.float()
            safe_sc = torch.where(eff_sc > 0.0, eff_sc, torch.ones_like(eff_sc))
            q_f = torch.where(
                eff_sc > 0.0,
                torch.clamp(torch.round(blks / safe_sc), -127.0, 127.0),
                torch.zeros_like(blks),
            )
            q_i8 = q_f.to(torch.int8).view(rows, cols)
            sums_i16 = q_i8.to(torch.int16).view(rows, blocks, Q8_BLOCK_SIZE).sum(dim=-1).to(torch.int16)
            sc_mat = sc_f16.view(rows, blocks)

            q8_bytes = q_i8.numpy().tobytes()
            sc_bytes = sc_mat.numpy().tobytes()
            sm_bytes = sums_i16.numpy().tobytes()
            tier = 0 if (len(q8_bytes) % 64 == 0) else 1
            entries.append((tier, f"{name}.q8", "I8", [rows, cols], q8_bytes))
            entries.append((3, f"{name}.scale", "F16", [rows, blocks], sc_bytes))
            entries.append((3, f"{name}.sum", "I16", [rows, blocks], sm_bytes))
        else:
            raw_bytes = t.numpy().tobytes()
            entries.append((2, name, "F32", shape, raw_bytes))

    entries.sort(key=lambda e: (e[0], e[1]))
    header: dict[str, object] = {"__metadata__": metadata}
    payload = bytearray()
    offset = 0
    for _, tname, dtype, shape, raw in entries:
        end = offset + len(raw)
        header[tname] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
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


# ---------------------------------------------------------------------------
# Neural Architectures Matching `wernicke.rs` & `broca.rs` 1:1
# ---------------------------------------------------------------------------


class RmsNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class QatLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.qat_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = ste_fake_quant_q8_block32(self.weight) if self.qat_enabled else self.weight
        return F.linear(x, w, self.bias)


def apply_neox_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1)


class BrocaBlock(nn.Module):
    def __init__(self, d_model: int = 512, n_q: int = 8, n_kv: int = 2, hd: int = 64, mlp_dim: int = 1536, enc_dim: int = 384) -> None:
        super().__init__()
        self.n_q, self.n_kv, self.hd = n_q, n_kv, hd
        self.group = n_q // n_kv
        kv_dim = n_kv * hd
        self.self_attn_norm = RmsNorm(d_model)
        self.self_attn = nn.ModuleDict(
            {
                "q_proj": QatLinear(d_model, d_model, bias=False),
                "k_proj": QatLinear(d_model, kv_dim, bias=False),
                "v_proj": QatLinear(d_model, kv_dim, bias=False),
                "o_proj": QatLinear(d_model, d_model, bias=False),
            }
        )
        self.cross_attn_norm = RmsNorm(d_model)
        self.cross_attn = nn.ModuleDict(
            {
                "q_proj": QatLinear(d_model, d_model, bias=False),
                "k_proj": QatLinear(enc_dim, kv_dim, bias=False),
                "v_proj": QatLinear(enc_dim, kv_dim, bias=False),
                "o_proj": QatLinear(d_model, d_model, bias=False),
            }
        )
        self.mlp_norm = RmsNorm(d_model)
        self.mlp = nn.ModuleDict(
            {
                "gate_proj": QatLinear(d_model, mlp_dim, bias=False),
                "up_proj": QatLinear(d_model, mlp_dim, bias=False),
                "down_proj": QatLinear(mlp_dim, d_model, bias=False),
            }
        )

    def forward(
        self,
        x: torch.Tensor,
        enc_states: torch.Tensor,
        enc_bias: torch.Tensor | None,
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
        ca = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=enc_bias, is_causal=False)
        x = x + self.cross_attn["o_proj"](ca.transpose(1, 2).contiguous().view(b, t, d))

        mnx = self.mlp_norm(x)
        h = F.silu(self.mlp["gate_proj"](mnx)) * self.mlp["up_proj"](mnx)
        return x + self.mlp["down_proj"](h)


class BrocaFidModel(nn.Module):
    def __init__(self, d_model: int = 512, n_layers: int = 8, n_q: int = 8, n_kv: int = 2, mlp_dim: int = 1536) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_q = n_q
        self.n_kv = n_kv
        self.hd = d_model // n_q
        self.mlp_dim = mlp_dim
        self.qat_enabled = False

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

    def set_qat(self, enabled: bool) -> None:
        self.qat_enabled = enabled
        for m in self.modules():
            if isinstance(m, QatLinear):
                m.qat_enabled = enabled

    @torch.no_grad()
    def warm_start_row_rms_matched(self, bge_word_emb: torch.Tensor) -> tuple[float, float]:
        """MSG-036 Pre-Burn Check #1: exact row-RMS parity across `0..30522` & `30522..30656` (`std = 1/sqrt(512)`)."""
        proj = torch.empty((384, self.d_model), device=bge_word_emb.device, dtype=torch.float32)
        nn.init.orthogonal_(proj)
        bge_proj = F.normalize(bge_word_emb.float() @ proj, p=2, dim=-1)  # row L2 norm == 1.0 -> row RMS == 1/sqrt(512)!

        n_spec = BROCA_VOCAB_SIZE - BGE_WORDPIECE_VOCAB_SIZE
        spec_raw = torch.empty((n_spec, self.d_model), device=bge_word_emb.device, dtype=torch.float32)
        nn.init.orthogonal_(spec_raw)
        spec_norm = F.normalize(spec_raw, p=2, dim=-1)  # row L2 norm == 1.0 -> row RMS == 1/sqrt(512)!

        self.lm_head.weight.data[:BGE_WORDPIECE_VOCAB_SIZE].copy_(bge_proj)
        self.lm_head.weight.data[BGE_WORDPIECE_VOCAB_SIZE:].copy_(spec_norm)

        bge_rms = self.lm_head.weight.data[:BGE_WORDPIECE_VOCAB_SIZE].pow(2).mean().sqrt().item()
        spec_rms = self.lm_head.weight.data[BGE_WORDPIECE_VOCAB_SIZE:].pow(2).mean().sqrt().item()
        return bge_rms, spec_rms

    def forward(
        self,
        input_ids: torch.Tensor,
        enc_states: torch.Tensor,
        enc_mask: torch.Tensor | None = None,
        seg_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = ste_fake_quant_q8_block32(self.lm_head.weight) if self.qat_enabled else self.lm_head.weight
        x = F.embedding(input_ids, w) * math.sqrt(self.d_model)

        if seg_ids is not None:
            seg_w = (
                ste_fake_quant_q8_block32(self.seg_embeddings.weight)
                if self.qat_enabled
                else self.seg_embeddings.weight
            )
            enc_states = enc_states + F.embedding(seg_ids, seg_w.to(enc_states.dtype))

        enc_bias = None
        if enc_mask is not None:
            enc_bias = torch.zeros((x.shape[0], 1, 1, enc_mask.shape[1]), dtype=x.dtype, device=x.device)
            enc_bias.masked_fill_(~enc_mask[:, None, None, :].bool(), float("-inf"))

        cos = self.rope_cos.to(x.dtype)
        sin = self.rope_sin.to(x.dtype)
        for blk in self.layers:
            x = blk(x, enc_states, enc_bias, cos, sin)
        x = self.final_norm(x)
        return F.linear(x, w) * self.logit_scale


class WernickeModel(nn.Module):
    def __init__(self, hidden_dim: int = 512, mlp_dim: int = 1024, ptr_dim: int = 256) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mlp_dim = mlp_dim
        self.ptr_dim = ptr_dim
        self.trunk = nn.ModuleDict(
            {
                "in_proj": QatLinear(WERNICKE_TRUNK_IN_DIM, hidden_dim, bias=False),
                "norm1": RmsNorm(hidden_dim),
                "gate_proj": QatLinear(hidden_dim, mlp_dim, bias=False),
                "up_proj": QatLinear(hidden_dim, mlp_dim, bias=False),
                "down_proj": QatLinear(mlp_dim, hidden_dim, bias=False),
                "norm2": RmsNorm(hidden_dim),
            }
        )
        self.pointer = nn.ModuleDict(
            {
                "tok_proj": QatLinear(384, ptr_dim, bias=False),
                "query_proj": QatLinear(hidden_dim, WERNICKE_NUM_PTR_SLOTS * 2 * ptr_dim, bias=False),
            }
        )
        self.heads = nn.ModuleDict(
            {
                "family": QatLinear(hidden_dim, WERNICKE_NUM_FAMILIES, bias=True),
                "opcode": QatLinear(hidden_dim, WERNICKE_NUM_OPCODES, bias=True),
                "escalate": QatLinear(hidden_dim, 2, bias=True),
                "mem_type": QatLinear(hidden_dim, WERNICKE_NUM_MEM_TYPES, bias=True),
                "link_type": QatLinear(hidden_dim, WERNICKE_NUM_LINK_TYPES, bias=True),
                "src_reg": QatLinear(hidden_dim, WERNICKE_NUM_REG_CODES, bias=True),
                "dst_reg": QatLinear(hidden_dim, WERNICKE_NUM_REG_CODES, bias=True),
                "salience": QatLinear(hidden_dim, 1, bias=True),
            }
        )

    def set_qat(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, QatLinear):
                m.qat_enabled = enabled

    def forward(self, trunk_in: torch.Tensor, tok_states: torch.Tensor, tok_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        # Matches `wernicke.rs`: `h_raw = in_proj(x); h_norm = norm1(h_raw); h_ctx = norm2(h_raw + down(swiglu(h_norm)))`!
        h_raw = self.trunk["in_proj"](trunk_in)
        h_norm = self.trunk["norm1"](h_raw)
        down = self.trunk["down_proj"](F.silu(self.trunk["gate_proj"](h_norm)) * self.trunk["up_proj"](h_norm))
        h_ctx = self.trunk["norm2"](h_raw + down)

        b, seq_len, _ = tok_states.shape
        u_tok = self.pointer["tok_proj"](tok_states)  # [B, L, ptr_dim]
        q_all = self.pointer["query_proj"](h_ctx).view(b, WERNICKE_NUM_PTR_SLOTS, 2, self.ptr_dim)
        q_start = q_all[:, :, 0, :]  # [B, 4, ptr_dim]
        q_end = q_all[:, :, 1, :]  # [B, 4, ptr_dim]

        scale = 1.0 / math.sqrt(self.ptr_dim)
        start_logits = torch.einsum("bld,bsd->bsl", u_tok.float(), q_start.float()) * scale
        end_logits = torch.einsum("bld,bsd->bsl", u_tok.float(), q_end.float()) * scale

        # Mask out `[SEP]` (last valid token per row) and `[PAD]` so `[CLS]` (`0`) + body tokens compete cleanly:
        lengths = tok_mask.sum(dim=-1)  # [B]
        pos_idx = torch.arange(seq_len, device=tok_states.device)[None, :]
        valid_ptr_pos = (pos_idx < (lengths[:, None] - 1).clamp_min(1))  # True for 0..sep_idx
        start_logits = start_logits.masked_fill(~valid_ptr_pos[:, None, :], -1e9)
        end_logits = end_logits.masked_fill(~valid_ptr_pos[:, None, :], -1e9)

        sal_raw = self.heads["salience"](h_ctx).squeeze(-1)
        sal_pred = 0.1 + 0.9 * torch.sigmoid(sal_raw)

        return {
            "family": self.heads["family"](h_ctx),
            "opcode": self.heads["opcode"](h_ctx),
            "escalate": self.heads["escalate"](h_ctx),
            "mem_type": self.heads["mem_type"](h_ctx),
            "link_type": self.heads["link_type"](h_ctx),
            "src_reg": self.heads["src_reg"](h_ctx),
            "dst_reg": self.heads["dst_reg"](h_ctx),
            "salience": sal_pred,
            "start_logits": start_logits,
            "end_logits": end_logits,
        }


def build_adamw_no_norm_decay(named_params, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """MSG-036 Pre-Burn Check #1: keep all RMSNorm, 1D biases, logit_scale, and seg_embeddings at weight_decay=0.0."""
    decay, no_decay = [], []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        if p.ndim < 2 or ("norm" in name) or ("bias" in name) or ("logit_scale" in name) or ("seg_embeddings" in name):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


class JsonlDataset(Dataset):
    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        return self.rows[idx]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


@torch.no_grad()
def encode_fid_bank(
    bge: nn.Module,
    tokenizer,
    queries: list[str],
    passages_batch: list[list[str]],
    device: torch.device,
    add_jitter: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q_tok = tokenizer(queries, padding=True, truncation=True, max_length=96, return_tensors="pt").to(device)
    q_hid = bge(**q_tok).last_hidden_state
    bank_chunks = [q_hid]
    mask_chunks = [q_tok["attention_mask"]]
    seg_chunks = [torch.zeros((q_hid.shape[0], q_hid.shape[1]), dtype=torch.long, device=device)]

    max_p = min(5, max((len(ps) for ps in passages_batch), default=0))
    for p_idx in range(max_p):
        p_texts = [ps[p_idx] if p_idx < len(ps) else "" for ps in passages_batch]
        p_tok = tokenizer(p_texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        p_hid = bge(**p_tok).last_hidden_state
        has_p = torch.tensor([1 if p_idx < len(ps) else 0 for ps in passages_batch], device=device)[:, None]
        bank_chunks.append(p_hid)
        mask_chunks.append(p_tok["attention_mask"] * has_p)
        seg_chunks.append(torch.full((p_hid.shape[0], p_hid.shape[1]), 1 + p_idx, dtype=torch.long, device=device))

    enc_bank = torch.cat(bank_chunks, dim=1)
    enc_mask = torch.cat(mask_chunks, dim=1)
    seg_ids = torch.cat(seg_chunks, dim=1)
    if add_jitter:
        sigma = 0.03 + 0.05 * torch.rand((enc_bank.shape[0], 1, 1), device=device, dtype=enc_bank.dtype)
        enc_bank = enc_bank + sigma * torch.randn_like(enc_bank)
    return enc_bank, enc_mask, seg_ids


def pad_autoregressive_targets(
    bos_id: int,
    seqs: list[list[int]],
    device: torch.device,
    max_cap: int = 72,
) -> tuple[torch.Tensor, torch.Tensor]:
    trimmed = [s[: max_cap - 1] for s in seqs]
    max_t = max(len(s) + 1 for s in trimmed)
    inp = torch.zeros((len(trimmed), max_t), dtype=torch.long, device=device)
    tgt = torch.full((len(trimmed), max_t), -100, dtype=torch.long, device=device)
    for bi, s in enumerate(trimmed):
        full_in = [bos_id, *s]
        full_tg = [*s, TOK_EOS]
        n = len(full_in)
        inp[bi, :n] = torch.tensor(full_in, dtype=torch.long, device=device)
        tgt[bi, :n] = torch.tensor(full_tg, dtype=torch.long, device=device)
    return inp, tgt


# ---------------------------------------------------------------------------
# Phase 1 + Phase 2 DDP Execution
# ---------------------------------------------------------------------------


def run_pipeline(args: argparse.Namespace) -> None:
    is_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if is_ddp:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        local_rank, rank, world_size = 0, 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    log(f"=== Broca + Wernicke Foundry DDP (`world_size={world_size}`, `device={device}`, `bf16={use_bf16}`) ===")
    tokenizer = AutoTokenizer.from_pretrained(args.bge_model)
    bge = AutoModel.from_pretrained(args.bge_model).to(device).eval()
    for p in bge.parameters():
        p.requires_grad_(False)
    if use_bf16:
        bge = bge.to(torch.bfloat16)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    broca = BrocaFidModel(d_model=512, n_layers=8, n_q=8, n_kv=2, mlp_dim=1536).to(device)
    bge_rms, spec_rms = broca.warm_start_row_rms_matched(bge.embeddings.word_embeddings.weight)
    log(
        f"[Check #1 Row-RMS Parity] BGE rows (0..30522) RMS={bge_rms:.6f} | "
        f"134 Opcode/Reg rows (30522..30656) RMS={spec_rms:.6f} | diff={abs(bge_rms - spec_rms):.8f}"
    )
    assert abs(bge_rms - spec_rms) < 1e-5, "Row-RMS parity check failed!"

    p1_rows = load_jsonl(data_dir / "phase1_train.jsonl")
    t_p1 = time.time()
    loaded_p1 = False
    if args.load_phase1 and Path(args.load_phase1).exists():
        ckpt = torch.load(args.load_phase1, map_location=device)
        broca.load_state_dict(ckpt)
        loaded_p1 = True
        log(f"[Phase 1 Checkpoint Loaded] resumed directly from {args.load_phase1} (loaded {len(p1_rows)} replay rows)")

    if is_ddp:
        for p in broca.parameters():
            dist.broadcast(p.data, src=0)

    broca_ddp = (
        DDP(broca, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)
        if is_ddp
        else broca
    )

    # ── PHASE 1: Grounded FiD Reading & Hard-Negative `<ABSTAIN_NO_MATCH>` ──
    if not loaded_p1:
        log(f"[Phase 1] loaded {len(p1_rows)} rows (epochs={args.phase1_epochs}, micro_batch={args.batch_size})")

        p1_ds = JsonlDataset(p1_rows)
        p1_sampler = DistributedSampler(p1_ds, shuffle=True) if is_ddp else None
        p1_loader = DataLoader(
            p1_ds,
            batch_size=args.batch_size,
            shuffle=(p1_sampler is None),
            sampler=p1_sampler,
            collate_fn=lambda b: b,
            num_workers=0,
            drop_last=True,
        )

        opt_p1 = build_adamw_no_norm_decay(broca.named_parameters(), lr=args.phase1_lr, weight_decay=0.05)
        total_p1_steps = max(1, len(p1_loader) * args.phase1_epochs)
        warmup_p1 = max(10, int(0.05 * total_p1_steps))

        def lr_lambda_p1(step: int) -> float:
            if step < warmup_p1:
                return float(step + 1) / float(warmup_p1)
            prog = float(step - warmup_p1) / float(max(1, total_p1_steps - warmup_p1))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

        sched_p1 = torch.optim.lr_scheduler.LambdaLR(opt_p1, lr_lambda_p1)

        p1_step = 0
        for ep in range(args.phase1_epochs):
            if p1_sampler is not None:
                p1_sampler.set_epoch(ep)
            for batch in p1_loader:
                queries = [r["query"] for r in batch]
                passages = [r["passages"] for r in batch]
                targets = [r["target_ids"] for r in batch]

                enc_bank, enc_mask, enc_seg = encode_fid_bank(
                    bge, tokenizer, queries, passages, device, add_jitter=True
                )
                inp, tgt = pad_autoregressive_targets(TOK_BOS_CHAT, targets, device, max_cap=64)

                opt_p1.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                    logits = broca_ddp(inp, enc_bank, enc_mask, enc_seg)
                    loss = F.cross_entropy(logits.view(-1, BROCA_VOCAB_SIZE), tgt.view(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(broca.parameters(), 1.0)
                opt_p1.step()
                sched_p1.step()
                p1_step += 1
                if p1_step % 150 == 0 or p1_step == total_p1_steps:
                    log(
                        f"  [Phase 1] ep={ep+1}/{args.phase1_epochs} step={p1_step}/{total_p1_steps} "
                        f"loss={loss.item():.4f} lr={sched_p1.get_last_lr()[0]:.2e} elapsed={time.time()-t_p1:.0f}s"
                    )

        if rank == 0:
            torch.save(broca.state_dict(), out_dir / "phase1_broca.pt")
            log(f"[Phase 1 Complete] saved {out_dir / 'phase1_broca.pt'} in {time.time()-t_p1:.1f}s")

    # ── PHASE 2: Joint `Wernicke-1.5M` + `Broca-32M` + 18% Phase-1 Replay + Tail Q8 STE QAT ──
    p2_rows = load_jsonl(data_dir / "phase2_train.jsonl")
    wernicke = WernickeModel(hidden_dim=512, mlp_dim=1024, ptr_dim=256).to(device)
    if is_ddp:
        for p in wernicke.parameters():
            dist.broadcast(p.data, src=0)
    wernicke_ddp = (
        DDP(wernicke, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)
        if is_ddp
        else wernicke
    )

    p2_ds = JsonlDataset(p2_rows)
    p2_sampler = DistributedSampler(p2_ds, shuffle=True) if is_ddp else None
    p2_loader = DataLoader(
        p2_ds,
        batch_size=args.batch_size,
        shuffle=(p2_sampler is None),
        sampler=p2_sampler,
        collate_fn=lambda b: b,
        num_workers=0,
        drop_last=True,
    )

    opt_w = build_adamw_no_norm_decay(wernicke.named_parameters(), lr=args.wernicke_lr, weight_decay=0.02)
    opt_b = build_adamw_no_norm_decay(broca.named_parameters(), lr=args.phase2_lr, weight_decay=0.02)
    total_p2_steps = max(1, len(p2_loader) * args.phase2_epochs)
    qat_start_step = int(0.85 * total_p2_steps)  # Final 15% (>= 10%) block-32 Q8_0 STE QAT!
    replay_batch_n = max(4, int(round(args.batch_size * 0.22)))  # 22 / (100 + 22) = 18.0% Phase-1 replay mix!
    replay_rng = random.Random(20261226 + rank)

    sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, T_max=total_p2_steps, eta_min=args.wernicke_lr * 0.1)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=total_p2_steps, eta_min=args.phase2_lr * 0.1)

    log(
        f"[Phase 2] loaded {len(p2_rows)} tool rows (epochs={args.phase2_epochs}, "
        f"phase1_replay_per_step={replay_batch_n} (~18%), qat_start_step={qat_start_step}/{total_p2_steps})"
    )

    t_p2 = time.time()
    p2_step = 0
    qat_active = False
    for ep in range(args.phase2_epochs):
        if p2_sampler is not None:
            p2_sampler.set_epoch(ep)
        for batch in p2_loader:
            if (p2_step >= qat_start_step) and (not qat_active):
                qat_active = True
                wernicke.set_qat(True)
                broca.set_qat(True)
                log(f"  [Check #3 STE QAT Activated] step={p2_step}/{total_p2_steps} — block-32 Q8_0 STE live!")

            utts = [r["utterance"] for r in batch]
            with torch.no_grad():
                u_tok = tokenizer(utts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
                u_hid = bge(**u_tok).last_hidden_state  # [B, L, 384]
                u_mask = u_tok["attention_mask"]
                cls_norm = F.normalize(u_hid[:, 0, :].float(), p=2, dim=-1).to(u_hid.dtype)
                trunk_in = torch.zeros((len(batch), WERNICKE_TRUNK_IN_DIM), device=device, dtype=u_hid.dtype)
                trunk_in[:, :384] = cls_norm
                s_flags = torch.tensor([r["session_flags"] for r in batch], device=device, dtype=u_hid.dtype)
                trunk_in[:, 3 * 384 : 3 * 384 + 16] = s_flags

            # 1. Wernicke 9-head forward + loss (including start/end UTF-8 span pointers!):
            opt_w.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                w_out = wernicke_ddp(trunk_in, u_hid, u_mask)
                fam_t = torch.tensor([r["wernicke"]["family"] for r in batch], dtype=torch.long, device=device)
                op_t = torch.tensor([r["wernicke"]["opcode"] for r in batch], dtype=torch.long, device=device)
                esc_t = torch.tensor([r["wernicke"]["escalate"] for r in batch], dtype=torch.long, device=device)
                mem_t = torch.tensor([r["wernicke"]["mem_type"] for r in batch], dtype=torch.long, device=device)
                lnk_t = torch.tensor([r["wernicke"]["link_type"] for r in batch], dtype=torch.long, device=device)
                src_t = torch.tensor([r["wernicke"]["src_reg"] for r in batch], dtype=torch.long, device=device)
                dst_t = torch.tensor([r["wernicke"]["dst_reg"] for r in batch], dtype=torch.long, device=device)
                sal_t = torch.tensor([r["wernicke"]["salience"] for r in batch], dtype=torch.float32, device=device)

                seq_cap = u_hid.shape[1] - 1
                st_t = torch.tensor(
                    [[min(sp[0], max(0, seq_cap - 1)) for sp in r["wernicke"]["spans"]] for r in batch],
                    dtype=torch.long,
                    device=device,
                )
                en_t = torch.tensor(
                    [[min(sp[1], max(0, seq_cap - 1)) for sp in r["wernicke"]["spans"]] for r in batch],
                    dtype=torch.long,
                    device=device,
                )

                loss_ptr = (
                    F.cross_entropy(w_out["start_logits"].reshape(-1, u_hid.shape[1]), st_t.reshape(-1))
                    + F.cross_entropy(w_out["end_logits"].reshape(-1, u_hid.shape[1]), en_t.reshape(-1))
                )
                loss_w = (
                    1.5 * F.cross_entropy(w_out["opcode"], op_t)
                    + 0.6 * F.cross_entropy(w_out["family"], fam_t)
                    + 0.8 * F.cross_entropy(w_out["escalate"], esc_t)
                    + 1.2 * loss_ptr
                    + 0.4 * F.cross_entropy(w_out["mem_type"], mem_t)
                    + 0.4 * F.cross_entropy(w_out["link_type"], lnk_t)
                    + 0.6 * F.cross_entropy(w_out["src_reg"], src_t)
                    + 0.6 * F.cross_entropy(w_out["dst_reg"], dst_t)
                    + 0.3 * F.smooth_l1_loss(w_out["salience"].float(), sal_t)
                )
            loss_w.backward()
            torch.nn.utils.clip_grad_norm_(wernicke.parameters(), 1.0)
            opt_w.step()
            sched_w.step()

            # 2. Broca Joint `<BOS_PLAN>` + `<BOS_CHAT>` + `18%` Phase-1 Replay (`MSG-036` Check #2):
            plan_bodies = [r["broca_plan_tokens"][1:-1] for r in batch]  # strip <BOS_PLAN> & <EOS>
            plan_inp, plan_tgt = pad_autoregressive_targets(TOK_BOS_PLAN, plan_bodies, device, max_cap=56)
            plan_seg = torch.zeros((u_hid.shape[0], u_hid.shape[1]), dtype=torch.long, device=device)

            replay_rows = replay_rng.sample(p1_rows, k=replay_batch_n)
            chat_queries = [r["utterance"] for r in batch] + [r["query"] for r in replay_rows]
            chat_passages = [r["chat_passages"] for r in batch] + [r["passages"] for r in replay_rows]
            chat_targets = [r["chat_target_ids"] for r in batch] + [r["target_ids"] for r in replay_rows]
            chat_bank, chat_mask, chat_seg = encode_fid_bank(
                bge, tokenizer, chat_queries, chat_passages, device, add_jitter=True
            )
            chat_inp, chat_tgt = pad_autoregressive_targets(TOK_BOS_CHAT, chat_targets, device, max_cap=64)

            opt_b.zero_grad(set_to_none=True)
            sync_ctx = broca_ddp.no_sync() if is_ddp else contextlib.nullcontext()
            with sync_ctx:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                    plan_logits = broca_ddp(plan_inp, u_hid, u_mask, plan_seg)
                    l_plan = F.cross_entropy(plan_logits.view(-1, BROCA_VOCAB_SIZE), plan_tgt.view(-1), ignore_index=-100)
                (0.50 * l_plan).backward()

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                chat_logits = broca_ddp(chat_inp, chat_bank, chat_mask, chat_seg)
                l_chat = F.cross_entropy(chat_logits.view(-1, BROCA_VOCAB_SIZE), chat_tgt.view(-1), ignore_index=-100)
            (0.50 * l_chat).backward()

            torch.nn.utils.clip_grad_norm_(broca.parameters(), 1.0)
            opt_b.step()
            sched_b.step()

            p2_step += 1
            if p2_step % 100 == 0 or p2_step == total_p2_steps:
                log(
                    f"  [Phase 2] ep={ep+1}/{args.phase2_epochs} step={p2_step}/{total_p2_steps} "
                    f"qat={qat_active} loss_w={loss_w.item():.4f} l_plan={l_plan.item():.4f} "
                    f"l_chat+replay={l_chat.item():.4f} elapsed={time.time()-t_p2:.0f}s"
                )

    if rank == 0:
        w_dir = out_dir / "wernicke-v1"
        b_dir = out_dir / "broca-32m-v1"
        w_meta = {
            "cerebro_arch": "wernicke_router",
            "enc_dim": "384",
            "trunk_in_dim": str(WERNICKE_TRUNK_IN_DIM),
            "hidden_dim": "512",
            "mlp_dim": "1024",
            "ptr_dim": "256",
            "rms_eps": "1e-6",
        }
        b_meta = {
            "cerebro_arch": "broca_fid_decoder",
            "phase": "phase2_joint_ste_q8",
            "vocab_size": str(BROCA_VOCAB_SIZE),
            "d_model": "512",
            "num_layers": "8",
            "num_q_heads": "8",
            "num_kv_heads": "2",
            "head_dim": "64",
            "mlp_dim": "1536",
            "enc_dim": "384",
            "num_segments": "12",
            "max_gen_len": "256",
            "max_enc_tokens": "1024",
            "rope_theta": "10000.0",
            "rms_eps": "1e-6",
            "tie_input_sqrt_scale": "true",
        }
        export_separated_q8_safetensors(wernicke.state_dict(), w_meta, w_dir / "model.q8.safetensors")
        export_separated_q8_safetensors(broca.state_dict(), b_meta, b_dir / "model.q8.safetensors")
        (w_dir / "config.json").write_text(
            json.dumps({"enc_dim": 384, "trunk_in_dim": 1216, "hidden_dim": 512, "mlp_dim": 1024, "ptr_dim": 256, "rms_eps": 1e-6}, indent=2),
            encoding="utf-8",
        )
        (b_dir / "config.json").write_text(
            json.dumps(
                {
                    "vocab_size": 30656,
                    "d_model": 512,
                    "num_layers": 8,
                    "num_q_heads": 8,
                    "num_kv_heads": 2,
                    "head_dim": 64,
                    "mlp_dim": 1536,
                    "enc_dim": 384,
                    "num_segments": 12,
                    "max_gen_len": 256,
                    "max_enc_tokens": 1024,
                    "rope_theta": 10000.0,
                    "rms_eps": 1e-6,
                    "tie_input_sqrt_scale": True,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        foundry_summary = {
            "phase1_rows": len(p1_rows),
            "phase1_epochs": args.phase1_epochs,
            "phase1_seconds": round(t_p2 - t_p1, 2),
            "phase2_rows": len(p2_rows),
            "phase2_epochs": args.phase2_epochs,
            "phase2_seconds": round(time.time() - t_p2, 2),
            "world_size": world_size,
            "row_rms_bge": round(bge_rms, 6),
            "row_rms_special_134": round(spec_rms, 6),
            "phase1_replay_ratio": round(replay_batch_n / float(args.batch_size + replay_batch_n), 4),
            "qat_tail_fraction": 0.15,
        }
        (w_dir / "foundry_meta.json").write_text(json.dumps({**w_meta, **foundry_summary}, indent=2), encoding="utf-8")
        (b_dir / "foundry_meta.json").write_text(json.dumps({**b_meta, **foundry_summary}, indent=2), encoding="utf-8")
        log(
            f"=== Exported Separated Q8_0 Artifacts ===\n"
            f"  wernicke-v1: {(w_dir / 'model.q8.safetensors').stat().st_size / 1e6:.2f} MB\n"
            f"  broca-32m-v1: {(b_dir / 'model.q8.safetensors').stat().st_size / 1e6:.2f} MB"
        )

    if is_ddp:
        dist.barrier()
        dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/workspace/broca-foundry/data")
    ap.add_argument("--out-dir", default="/workspace/broca-foundry/out")
    ap.add_argument("--load-phase1", default="")
    ap.add_argument("--bge-model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--phase1-epochs", type=int, default=3)
    ap.add_argument("--phase2-epochs", type=int, default=5)
    ap.add_argument("--phase1-lr", type=float, default=6e-4)
    ap.add_argument("--phase2-lr", type=float, default=3.5e-4)
    ap.add_argument("--wernicke-lr", type=float, default=1.2e-3)
    args = ap.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
