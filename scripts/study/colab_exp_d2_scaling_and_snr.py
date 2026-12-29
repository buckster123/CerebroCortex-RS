#!/usr/bin/env python3
"""
`STUDY-S3` Experiment D2 — Striatum-TRM `(S^2)^128` Glial vs `RMSNorm`:
  1. Matched `2,400 -> 6,000 -> 12,000` Step Scaling Closure (`Trap 4` disarmed)
  2. Multi-Seed `2,400`-Step Variance Audit (`3` seeds: `20261228`, `20261229`, `20261230`)
  3. Exact §3.4 (`03_manifold_formalism.tex` Eqs. `eq:sqnr_step` & `eq:snr_traj`)
     Per-Tick Recursive `W8A8` Quantization Drift & Carry-Trajectory Fidelity across
     `t = 1..15` (`3` segments x `[4 think + 1 commit]`) comparing:
       - `s2_glial_static`          : `(S^2)^128`, compile-time `s_a = 1/127` (zero reductions)
       - `rmsnorm_static_clip`      : `RMSNorm`, fixed `s_a = 1/127` (zero reductions; clips tails)
       - `rmsnorm_dynamic_block32`  : `RMSNorm`, dynamic per-32-block `absmax` reduction

Checkpoints `/content/exp_d2_striatum_scaling_and_snr.json` after every completed run & milestone.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
for cand in (SCRIPT_DIR, Path("/content"), SCRIPT_DIR.parent / "foundry" / "striatum"):
    if (cand / "train_striatum_trm.py").is_file():
        sys.path.insert(0, str(cand))
        break

from train_striatum_trm import (  # type: ignore
    STRIATUM_ACTIVE_SOURCES,
    STRIATUM_ARG_HEAD_ROWS,
    STRIATUM_ARG_POSITIONS,
    STRIATUM_ARG_SRC_STRIDE,
    STRIATUM_DIM,
    STRIATUM_FF_DIM,
    STRIATUM_GATE_UP_DIM,
    STRIATUM_LIFT_EPS_SQ,
    STRIATUM_OPCODE_HEAD_ROWS,
    STRIATUM_OPCODE_NOP,
    STRIATUM_SLOTS,
    STRIATUM_SLOT_MIX_DIM,
    STRIATUM_SPINS,
    STRIATUM_YZ_DIM,
    compute_binary_auroc,
    write_striatum_q8_safetensors,
)


def ste_s2_act_q8(s: torch.Tensor) -> torch.Tensor:
    sf = s.float()
    q = torch.clamp(torch.round(sf * 127.0), -127.0, 127.0) / 127.0
    return (sf + (q - sf).detach()).to(s.dtype)


def ste_dyn_act_q8_block32(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    orig = xf.shape
    blks = xf.reshape(-1, 32)
    sc = (blks.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(blks / sc), -127.0, 127.0) * sc
    return (xf + (q.reshape(orig) - xf).detach()).to(x.dtype)


def ste_weight_q8_block32(w: torch.Tensor) -> torch.Tensor:
    wf = w.float()
    orig = wf.shape
    blks = wf.reshape(-1, 32)
    sc = (blks.abs().amax(dim=-1, keepdim=True) / 127.0).to(torch.float16).float().clamp_min(1e-8)
    q = torch.clamp(torch.round(blks / sc), -127.0, 127.0) * sc
    return (wf + (q.reshape(orig) - wf).detach()).to(w.dtype)


def project_s2_triplets(x: torch.Tensor, eps_sq: float = 1e-8) -> torch.Tensor:
    xf = x.float()
    tri = xf.view(*xf.shape[:-1], STRIATUM_SPINS, 3)
    n2 = tri.pow(2).sum(dim=-1, keepdim=True)
    cand = tri * torch.rsqrt(n2 + eps_sq)
    cand = cand * torch.rsqrt(cand.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12))
    return cand.view_as(xf)


def rmsnorm_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


class StriatumLayer(nn.Module):
    def __init__(self, carry_norm: str = "s2_glial") -> None:
        super().__init__()
        self.carry_norm = carry_norm
        self.slot_gate = nn.Parameter(torch.randn(STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS) * 0.05)
        self.slot_up = nn.Parameter(torch.randn(STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS) * 0.05)
        self.slot_down = nn.Parameter(torch.randn(STRIATUM_SLOTS, STRIATUM_SLOT_MIX_DIM) * 0.04)
        self.w_gate_up = nn.Parameter(
            torch.randn(STRIATUM_GATE_UP_DIM, STRIATUM_DIM) * (0.5 / math.sqrt(STRIATUM_DIM))
        )
        self.w_down = nn.Parameter(
            torch.randn(STRIATUM_DIM, STRIATUM_FF_DIM) * (0.3 / math.sqrt(STRIATUM_FF_DIM))
        )

    def forward(self, h: torch.Tensor, qat: bool, force_s2_rust_w8a8: bool = False) -> torch.Tensor:
        h_norm = rmsnorm_last(h, 1e-6)
        h_t = h_norm.transpose(1, 2)  # [B, D, S]
        g_slot = F.linear(h_t, self.slot_gate)  # [B, D, M]
        u_slot = F.linear(h_t, self.slot_up)    # [B, D, M]
        h = h + F.linear(F.silu(g_slot) * u_slot, self.slot_down).transpose(1, 2)

        if self.carry_norm == "rmsnorm":
            h_act = rmsnorm_last(h, 1e-6)
            if qat:
                h_act = ste_s2_act_q8(h_act) if force_s2_rust_w8a8 else ste_dyn_act_q8_block32(h_act)
        else:
            h_act = project_s2_triplets(h, 1e-8)
            if qat:
                h_act = ste_s2_act_q8(h_act)

        w_gu = ste_weight_q8_block32(self.w_gate_up) if qat else self.w_gate_up
        w_dn = ste_weight_q8_block32(self.w_down) if qat else self.w_down
        gu = F.linear(h_act, w_gu)
        gate, up = gu.chunk(2, dim=-1)
        mid = F.silu(gate) * up
        if qat:
            mid = ste_s2_act_q8(mid) if (self.carry_norm == "rmsnorm" and force_s2_rust_w8a8) else ste_dyn_act_q8_block32(mid)
        return h + F.linear(mid, w_dn)


class PyTorchStriatumTrm(nn.Module):
    def __init__(self, carry_norm: str = "s2_glial") -> None:
        super().__init__()
        self.carry_norm = carry_norm
        sd = 1.0 / math.sqrt(STRIATUM_DIM)
        syz = 1.0 / math.sqrt(STRIATUM_YZ_DIM)
        self.w_in_lift = nn.Parameter(torch.randn(STRIATUM_DIM, STRIATUM_DIM) * sd)
        self.w_x = nn.Parameter(torch.randn(STRIATUM_DIM, STRIATUM_DIM) * sd)
        self.w_yz_think = nn.Parameter(torch.randn(STRIATUM_DIM, STRIATUM_YZ_DIM) * syz)
        self.b_think = nn.Parameter(torch.zeros(STRIATUM_DIM))
        self.w_yz_commit = nn.Parameter(torch.randn(STRIATUM_DIM, STRIATUM_YZ_DIM) * syz)
        self.b_commit = nn.Parameter(torch.zeros(STRIATUM_DIM))
        self.layers = nn.ModuleList([StriatumLayer(carry_norm), StriatumLayer(carry_norm)])
        self.alpha_carry = nn.Parameter(torch.tensor([0.35, 0.35]))
        self.slot_role_emb = nn.Parameter(torch.randn(2, STRIATUM_SLOTS, STRIATUM_DIM) * 0.05)
        self.y_init = nn.Parameter(torch.randn(2, STRIATUM_SLOTS, STRIATUM_DIM) * 0.3)
        self.z_init = nn.Parameter(torch.randn(2, STRIATUM_SLOTS, STRIATUM_DIM) * 0.3)
        self.null_span = nn.Parameter(torch.zeros(STRIATUM_DIM))
        self.head_opcode = nn.Parameter(torch.randn(STRIATUM_OPCODE_HEAD_ROWS, STRIATUM_DIM) * sd)
        self.head_arg_src = nn.Parameter(torch.randn(STRIATUM_ARG_HEAD_ROWS, STRIATUM_DIM) * sd)
        self.head_fid = nn.Parameter(torch.randn(4, STRIATUM_DIM) * sd)
        self.head_fid_bias = nn.Parameter(torch.zeros(4))
        self.head_q_halt = nn.Parameter(torch.zeros(STRIATUM_DIM + 1))

    def init_carry_states(self, mode_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y0 = self.y_init[mode_ids]
        z0 = self.z_init[mode_ids]
        if self.carry_norm == "rmsnorm":
            return rmsnorm_last(y0, 1e-6), rmsnorm_last(z0, 1e-6)
        return project_s2_triplets(y0, 1e-8), project_s2_triplets(z0, 1e-8)

    def apply_null_span(
        self, raw_x: torch.Tensor, mode_ids: torch.Tensor, span_cite_mask: torch.Tensor
    ) -> torch.Tensor:
        x = raw_x.clone()
        ns = self.null_span.view(1, 1, STRIATUM_DIM).to(x.dtype)
        is_a = (mode_ids == 0).view(-1, 1)
        is_b = (mode_ids == 1).view(-1, 1)
        bits4 = torch.arange(4, device=x.device).view(1, 4)
        empty_a = is_a & (((span_cite_mask.view(-1, 1) >> bits4) & 1) == 0)
        x[:, 1:5, :] = torch.where(empty_a.unsqueeze(-1), ns, x[:, 1:5, :])
        bits8 = torch.arange(8, device=x.device).view(1, 8)
        empty_b = is_b & (((span_cite_mask.view(-1, 1) >> bits8) & 1) == 0)
        x[:, 1:9, :] = torch.where(empty_b.unsqueeze(-1), ns, x[:, 1:9, :])
        return x

    def quantize_carry_act(
        self, act: torch.Tensor, qat: bool, force_s2_rust_w8a8: bool = False
    ) -> torch.Tensor:
        if not qat:
            return act
        if self.carry_norm == "rmsnorm" and not force_s2_rust_w8a8:
            return ste_dyn_act_q8_block32(act)
        return ste_s2_act_q8(act)

    def project_x(
        self,
        raw_x: torch.Tensor,
        mode_ids: torch.Tensor,
        span_cite_mask: torch.Tensor,
        qat: bool,
        force_s2_rust_w8a8: bool = False,
    ) -> torch.Tensor:
        x_filled = self.apply_null_span(raw_x, mode_ids, span_cite_mask)
        if qat:
            x_filled = ste_dyn_act_q8_block32(x_filled)
        w_lift = ste_weight_q8_block32(self.w_in_lift) if qat else self.w_in_lift
        lifted = F.linear(x_filled, w_lift) + self.slot_role_emb[mode_ids]
        if self.carry_norm == "rmsnorm":
            x_norm = rmsnorm_last(lifted, 1e-6)
        else:
            x_norm = project_s2_triplets(lifted, STRIATUM_LIFT_EPS_SQ)
        x_norm = self.quantize_carry_act(x_norm, qat, force_s2_rust_w8a8)
        w_x = ste_weight_q8_block32(self.w_x) if qat else self.w_x
        return F.linear(x_norm, w_x)

    def _carry_finish(
        self, h: torch.Tensor, prev: torch.Tensor, alpha: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = h + alpha * prev
        tri = raw.view(*raw.shape[:-1], STRIATUM_SPINS, 3)
        glial = tri.norm(dim=-1).mean(dim=(-1, -2))
        if self.carry_norm == "rmsnorm":
            return rmsnorm_last(raw, 1e-6), glial
        return project_s2_triplets(raw, 1e-8), glial

    def net_think(
        self,
        x_proj: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        qat: bool,
        force_s2_rust_w8a8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        yz = torch.cat([y, z], dim=-1)
        yz = self.quantize_carry_act(yz, qat, force_s2_rust_w8a8)
        w_t = ste_weight_q8_block32(self.w_yz_think) if qat else self.w_yz_think
        h = x_proj + F.linear(yz, w_t, self.b_think)
        for layer in self.layers:
            h = layer(h, qat, force_s2_rust_w8a8=force_s2_rust_w8a8)
        return self._carry_finish(h, z, self.alpha_carry[0])

    def net_commit(
        self,
        y: torch.Tensor,
        z: torch.Tensor,
        qat: bool,
        force_s2_rust_w8a8: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        yz = torch.cat([y, z], dim=-1)
        yz = self.quantize_carry_act(yz, qat, force_s2_rust_w8a8)
        w_c = ste_weight_q8_block32(self.w_yz_commit) if qat else self.w_yz_commit
        h = F.linear(yz, w_c, self.b_commit)
        for layer in self.layers:
            h = layer(h, qat, force_s2_rust_w8a8=force_s2_rust_w8a8)
        return self._carry_finish(h, y, self.alpha_carry[1])

    def predict_q_halt(self, y_out: torch.Tensor, z_out: torch.Tensor) -> torch.Tensor:
        pooled = 0.5 * (y_out[:, 12:16, :] + z_out[:, 12:16, :]).mean(dim=1)
        return F.linear(
            pooled, self.head_q_halt[:STRIATUM_DIM].unsqueeze(0), self.head_q_halt[STRIATUM_DIM:]
        ).squeeze(-1)

    def readout_heads(
        self, y_out: torch.Tensor, qat: bool, force_s2_rust_w8a8: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s_steps = self.quantize_carry_act(y_out[:, 12:16, :], qat, force_s2_rust_w8a8)
        w_op = ste_weight_q8_block32(self.head_opcode) if qat else self.head_opcode
        w_arg = ste_weight_q8_block32(self.head_arg_src) if qat else self.head_arg_src
        op_logits = F.linear(s_steps, w_op)[:, :, :68]
        arg_logits = F.linear(s_steps, w_arg).view(
            -1, 4, STRIATUM_ARG_POSITIONS, STRIATUM_ARG_SRC_STRIDE
        )[:, :, :, :STRIATUM_ACTIVE_SOURCES]
        fid_abstain = F.linear(y_out[:, 12, :], self.head_fid[0:1, :], self.head_fid_bias[0:1]).squeeze(-1)
        fid_cites = F.linear(y_out[:, 1:9, :], self.head_fid[1:2, :], self.head_fid_bias[1:2]).squeeze(-1)
        return op_logits, arg_logits, fid_abstain, fid_cites


class GrammarHelper:
    def __init__(self, grammar_path: Path, device: torch.device) -> None:
        self.device = device
        kind_map = {
            "mem_type": 1, "link_type": 2, "visibility": 3, "bool": 4,
            "text": 5, "entity_ref": 6, "episode_ref": 7,
        }
        eff_map = {
            "none": 0, "save": 1, "save_and_intent0": 2, "recall0": 3,
            "ep_start": 4, "ep_end": 5, "intent0": 6,
        }
        self.tool_min_verb = torch.zeros(68, dtype=torch.long, device=device)
        self.tool_prod_mem = torch.zeros(68, dtype=torch.bool, device=device)
        self.tool_prod_ep = torch.zeros(68, dtype=torch.bool, device=device)
        self.tool_reg_eff = torch.zeros(68, dtype=torch.long, device=device)
        self.tool_pos_active = torch.zeros(68, 4, dtype=torch.bool, device=device)
        self.tool_pos_req = torch.zeros(68, 4, dtype=torch.bool, device=device)
        self.tool_pos_kind = torch.zeros(68, 4, dtype=torch.long, device=device)
        self.tool_pos_fb0 = torch.zeros(68, 4, dtype=torch.bool, device=device)

        g_obj = json.loads(grammar_path.read_text(encoding="utf-8"))
        for t_entry in g_obj["tools"]:
            oid = int(t_entry["op_idx"])
            self.tool_min_verb[oid] = int(t_entry["min_verb"])
            self.tool_prod_mem[oid] = bool(t_entry["produces_mem_id"])
            self.tool_prod_ep[oid] = bool(t_entry["produces_ep_id"])
            self.tool_reg_eff[oid] = eff_map[t_entry["reg_effect"]]
            for p_idx, p_entry in enumerate(t_entry["positions"][:4]):
                self.tool_pos_active[oid, p_idx] = True
                self.tool_pos_req[oid, p_idx] = bool(p_entry["required"])
                self.tool_pos_kind[oid, p_idx] = kind_map[p_entry["kind"]]
                self.tool_pos_fb0[oid, p_idx] = bool(p_entry["fallback_span0"])

    def advance_reg(self, reg_m: torch.Tensor, op_ids: torch.Tensor) -> torch.Tensor:
        eff = self.tool_reg_eff[op_ids]
        out = reg_m.clone()
        out = torch.where((eff == 1) | (eff == 2), out | 1, out)
        out = torch.where((eff == 2) | (eff == 6), out | (1 << 10), out)
        out = torch.where(eff == 3, out | (1 << 2), out)
        out = torch.where(eff == 4, out | 2, out)
        out = torch.where(eff == 5, out & (~2), out)
        return out

    def build_arg_allow(
        self,
        op_ids: torch.Tensor,
        reg_m: torch.Tensor,
        span_m: torch.Tensor,
        prior_mem: torch.Tensor,
        prior_ep: torch.Tensor,
    ) -> torch.Tensor:
        M = op_ids.shape[0]
        allow = torch.zeros(M, 4, STRIATUM_ACTIVE_SOURCES, dtype=torch.bool, device=op_ids.device)
        p_act = self.tool_pos_active[op_ids]
        p_req = self.tool_pos_req[op_ids]
        p_knd = self.tool_pos_kind[op_ids]
        p_fb0 = self.tool_pos_fb0[op_ids]
        allow[:, :, 38] = p_act & (~p_req)
        allow[:, :, 18:24] = (p_knd == 1).unsqueeze(-1)
        allow[:, :, 24:33] = (p_knd == 2).unsqueeze(-1)
        allow[:, :, 33:36] = (p_knd == 3).unsqueeze(-1)
        allow[:, :, 36:38] = (p_knd == 4).unsqueeze(-1)
        is_text = p_knd == 5
        any_span = (span_m & 0x0F) != 0
        for k in range(4):
            has_sp_k = ((span_m >> k) & 1) != 0
            allow[:, :, k] = is_text & (
                has_sp_k.unsqueeze(-1) | ((~any_span).unsqueeze(-1) & p_fb0 if k == 0 else False)
            )
        is_ent = p_knd == 6
        is_ep = p_knd == 7
        allow[:, :, 42] = is_text | is_ent | is_ep
        has_ls = (reg_m & 1) != 0
        has_ae = (reg_m & 2) != 0
        allow[:, :, 4] = is_ent & has_ls.unsqueeze(-1)
        for k in range(8):
            allow[:, :, 5 + k] = is_ent & (((reg_m >> (2 + k)) & 1) != 0).unsqueeze(-1)
        allow[:, :, 13] = is_ep & has_ae.unsqueeze(-1)
        for k in range(4):
            allow[:, :, 14 + k] = is_ent & (((reg_m >> (10 + k)) & 1) != 0).unsqueeze(-1)
        for j in range(3):
            allow[:, :, 39 + j] = (is_ent & prior_mem[:, j].unsqueeze(-1)) | (
                is_ep & prior_ep[:, j].unsqueeze(-1)
            )
        allow[:, :, 38] = allow[:, :, 38] | (~p_act)
        return allow

    def mask_op_logits(self, op_logits: torch.Tensor, verb_ids: torch.Tensor) -> torch.Tensor:
        allow_op = self.tool_min_verb.view(1, 1, 68) <= verb_ids.view(-1, 1, 1)
        allow_steps = allow_op.expand(-1, 4, -1).clone()
        allow_steps[:, 0, STRIATUM_OPCODE_NOP] = False
        allow_steps[:, 1:, STRIATUM_OPCODE_NOP] = True
        return op_logits.masked_fill(~allow_steps, -1e9)

    def decode_discrete_decisions(
        self,
        op_logits_raw: torch.Tensor,
        arg_logits_raw: torch.Tensor,
        fid_abstain: torch.Tensor,
        fid_cites: torch.Tensor,
        mode_ids: torch.Tensor,
        verb_ids: torch.Tensor,
        reg_masks: torch.Tensor,
        sc_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = mode_ids.shape[0]
        op_masked = self.mask_op_logits(op_logits_raw, verb_ids)
        pred_ops = op_masked.argmax(dim=-1)  # [B, 4]
        pred_args = torch.full((B, 4, 4), 38, dtype=torch.long, device=mode_ids.device)

        cur_reg = reg_masks.clone()
        prior_mem = torch.zeros(B, 3, dtype=torch.bool, device=mode_ids.device)
        prior_ep = torch.zeros(B, 3, dtype=torch.bool, device=mode_ids.device)
        for st_i in range(4):
            st_op = pred_ops[:, st_i]
            allow = self.build_arg_allow(st_op, cur_reg, sc_masks, prior_mem, prior_ep)
            masked_a = arg_logits_raw[:, st_i, :, :].masked_fill(~allow, -1e9)
            pred_args[:, st_i, :] = masked_a.argmax(dim=-1)
            if st_i < 3:
                prior_mem[:, st_i] = self.tool_prod_mem[st_op]
                prior_ep[:, st_i] = self.tool_prod_ep[st_op]
                cur_reg = self.advance_reg(cur_reg, st_op)

        pred_abs = (fid_abstain > 0.0).long()
        pred_cites = (fid_cites > 0.0).long()
        return pred_ops, pred_args, pred_abs, pred_cites

    def compute_losses_and_exact(
        self,
        op_logits_raw: torch.Tensor,
        arg_logits_raw: torch.Tensor,
        fid_abstain: torch.Tensor,
        fid_cites: torch.Tensor,
        mode_ids: torch.Tensor,
        verb_ids: torch.Tensor,
        reg_masks: torch.Tensor,
        sc_masks: torch.Tensor,
        t_ops: torch.Tensor,
        t_args: torch.Tensor,
        t_fid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = mode_ids.shape[0]
        is_a = mode_ids == 0
        is_b = mode_ids == 1
        is_exact = torch.zeros(B, dtype=torch.bool, device=mode_ids.device)

        loss_a = torch.tensor(0.0, device=mode_ids.device)
        if is_a.any():
            idx_a = torch.nonzero(is_a, as_tuple=False).squeeze(-1)
            op_l = self.mask_op_logits(op_logits_raw[idx_a], verb_ids[idx_a])
            to_a = t_ops[idx_a]
            ta_a = t_args[idx_a]
            loss_op = F.cross_entropy(op_l.reshape(-1, 68), to_a.reshape(-1))

            cur_reg = reg_masks[idx_a].clone()
            sp_m = sc_masks[idx_a]
            M = idx_a.shape[0]
            prior_mem = torch.zeros(M, 3, dtype=torch.bool, device=mode_ids.device)
            prior_ep = torch.zeros(M, 3, dtype=torch.bool, device=mode_ids.device)
            arg_loss_sum = torch.tensor(0.0, device=mode_ids.device)
            arg_valid_cnt = 0
            arg_ok_all = torch.ones(M, dtype=torch.bool, device=mode_ids.device)
            pred_ops = op_l.argmax(dim=-1)

            for st_i in range(4):
                gt_op = to_a[:, st_i]
                allow = self.build_arg_allow(gt_op, cur_reg, sp_m, prior_mem, prior_ep)
                al_step = arg_logits_raw[idx_a, st_i, :, :].masked_fill(~allow, -1e9)
                gt_arg = ta_a[:, st_i, :]
                valid_pos = (gt_arg >= 0) & (gt_arg < STRIATUM_ACTIVE_SOURCES)
                if valid_pos.any():
                    arg_loss_sum = arg_loss_sum + F.cross_entropy(
                        al_step[valid_pos], gt_arg[valid_pos], reduction="sum"
                    )
                    arg_valid_cnt += int(valid_pos.sum().item())
                    pred_a = al_step.argmax(dim=-1)
                    arg_ok_all = arg_ok_all & ((~valid_pos) | (pred_a == gt_arg)).all(dim=-1)
                if st_i < 3:
                    prior_mem[:, st_i] = self.tool_prod_mem[gt_op]
                    prior_ep[:, st_i] = self.tool_prod_ep[gt_op]
                    cur_reg = self.advance_reg(cur_reg, gt_op)

            loss_arg = arg_loss_sum / max(arg_valid_cnt, 1)
            loss_a = loss_op + loss_arg
            is_exact[idx_a] = (pred_ops == to_a).all(dim=-1) & arg_ok_all

        loss_b = torch.tensor(0.0, device=mode_ids.device)
        if is_b.any():
            idx_b = torch.nonzero(is_b, as_tuple=False).squeeze(-1)
            tf_b = t_fid[idx_b]
            tgt_abs = tf_b[:, 0].float()
            loss_abs = F.binary_cross_entropy_with_logits(fid_abstain[idx_b], tgt_abs)
            cite_t = tf_b[:, 1:9]
            valid_c = (cite_t == 0) | (cite_t == 1)
            if valid_c.any():
                loss_c = F.binary_cross_entropy_with_logits(
                    fid_cites[idx_b][valid_c], cite_t[valid_c].float()
                )
            else:
                loss_c = torch.tensor(0.0, device=mode_ids.device)
            loss_b = loss_abs + loss_c
            pred_abs = (fid_abstain[idx_b] > 0.0).long()
            pred_c = (fid_cites[idx_b] > 0.0).long()
            abs_ok = pred_abs == tf_b[:, 0]
            cite_ok = ((~valid_c) | (pred_c == cite_t)).all(dim=-1)
            is_exact[idx_b] = abs_ok & ((tf_b[:, 0] == 1) | cite_ok)

        return loss_a, loss_b, is_exact


def load_shard(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    with safe_open(str(path), framework="np") as f:
        return {
            "x_fp16": torch.from_numpy(np.array(f.get_tensor("x_canvas_fp16"), copy=True)).to(device),
            "reg_masks": torch.from_numpy(np.array(f.get_tensor("reg_masks"), dtype=np.int32, copy=True)).to(device),
            "mode_ids": torch.from_numpy(np.array(f.get_tensor("mode_ids"), dtype=np.int64, copy=True)).to(device),
            "verb_ids": torch.from_numpy(np.array(f.get_tensor("verb_ids"), dtype=np.int64, copy=True)).to(device),
            "span_cite_mask": torch.from_numpy(np.array(f.get_tensor("span_cite_mask"), dtype=np.int32, copy=True)).to(device),
            "target_opcodes": torch.from_numpy(np.array(f.get_tensor("target_opcodes"), dtype=np.int64, copy=True)).to(device),
            "target_arg_srcs": torch.from_numpy(np.array(f.get_tensor("target_arg_srcs"), dtype=np.int64, copy=True)).to(device),
            "target_fid": torch.from_numpy(np.array(f.get_tensor("target_fid"), dtype=np.int64, copy=True)).to(device),
        }


def evaluate_scorecard_and_per_tick_snr(
    ema_model: PyTorchStriatumTrm,
    eval_data: dict[str, torch.Tensor],
    grammar: GrammarHelper,
    force_s2_rust_w8a8: bool,
) -> dict[str, object]:
    """
    Computes exact §3.4 (`03_manifold_formalism.tex` Eqs. `eq:sqnr_step`, `eq:snr_traj`):
      - `sqnr_step_db[1..15]` (local 1-step operator SQNR from identical FP32 state)
      - `snr_traj_all_db[1..15]` & `snr_traj_readout_db[1..15]` (closed-loop rollout SNR)
      - `cos_fidelity_all[1..15]` & `cos_fidelity_readout[1..15]`
      - `commit_decision_agreement[seg=1,2,3]` (t = 5, 10, 15 discrete FP32 vs Q8 readout agreement)
      - Plus exact `FP32` and `W8A8` accuracies (All, Mode A, Mode B) at seg=3.
    """
    ema_model.eval()
    n_ev = eval_data["x_fp16"].shape[0]
    bs = min(512, n_ev)
    eps = 1e-12

    sum_sqnr_step = np.zeros(15, dtype=np.float64)
    sum_snr_all = np.zeros(15, dtype=np.float64)
    sum_snr_ro = np.zeros(15, dtype=np.float64)
    sum_cos_all = np.zeros(15, dtype=np.float64)
    sum_cos_ro = np.zeros(15, dtype=np.float64)
    sum_commit_agree = np.zeros(3, dtype=np.float64)

    fp_ex_list, q8_ex_list, m_list = [], [], []

    def batch_snr_db(u_fp: torch.Tensor, u_q8: torch.Tensor) -> torch.Tensor:
        sig = u_fp.pow(2).sum(dim=(-1, -2))
        err = (u_fp - u_q8).pow(2).sum(dim=(-1, -2))
        return 10.0 * torch.log10(sig / (err + eps))

    def batch_cos(u_fp: torch.Tensor, u_q8: torch.Tensor) -> torch.Tensor:
        dot = (u_fp * u_q8).sum(dim=(-1, -2))
        n1 = u_fp.pow(2).sum(dim=(-1, -2)).sqrt()
        n2 = u_q8.pow(2).sum(dim=(-1, -2)).sqrt()
        return dot / (n1 * n2 + eps)

    def extract_readout_slots(u: torch.Tensor, mode_ids: torch.Tensor) -> torch.Tensor:
        # Mode A readout: slots 12..16 (4 slots). Mode B readout: slots 1..9 + 12 (use slots 12..16 & 1..5 -> unify via mask)
        ro_mask = torch.zeros_like(u)
        is_a = (mode_ids == 0).view(-1, 1, 1)
        ro_mask[:, 12:16, :] = torch.where(is_a, 1.0, ro_mask[:, 12:16, :])
        is_b = (mode_ids == 1).view(-1, 1, 1)
        ro_mask[:, 1:9, :] = torch.where(is_b, 1.0, ro_mask[:, 1:9, :])
        ro_mask[:, 12:13, :] = torch.where(is_b, 1.0, ro_mask[:, 12:13, :])
        return u * ro_mask

    with torch.no_grad():
        for s0 in range(0, n_ev, bs):
            s1 = min(n_ev, s0 + bs)
            ex = eval_data["x_fp16"][s0:s1].float()
            em = eval_data["mode_ids"][s0:s1]
            ev = eval_data["verb_ids"][s0:s1]
            er = eval_data["reg_masks"][s0:s1]
            esc = eval_data["span_cite_mask"][s0:s1]
            eop = eval_data["target_opcodes"][s0:s1]
            earg = eval_data["target_arg_srcs"][s0:s1]
            efid = eval_data["target_fid"][s0:s1]

            xp_fp = ema_model.project_x(ex, em, esc, qat=False)
            xp_q8 = ema_model.project_x(ex, em, esc, qat=True, force_s2_rust_w8a8=force_s2_rust_w8a8)
            y_fp, z_fp = ema_model.init_carry_states(em)
            y_q8, z_q8 = y_fp.clone(), z_fp.clone()

            tick = 0
            for seg in range(3):
                for _inner in range(4):
                    z_fp_next, _ = ema_model.net_think(xp_fp, y_fp, z_fp, qat=False)
                    z_1step_q8, _ = ema_model.net_think(
                        xp_fp, y_fp, z_fp, qat=True, force_s2_rust_w8a8=force_s2_rust_w8a8
                    )
                    z_q8_next, _ = ema_model.net_think(
                        xp_q8, y_q8, z_q8, qat=True, force_s2_rust_w8a8=force_s2_rust_w8a8
                    )

                    sum_sqnr_step[tick] += float(batch_snr_db(z_fp_next, z_1step_q8).sum().item())
                    sum_snr_all[tick] += float(batch_snr_db(z_fp_next, z_q8_next).sum().item())
                    sum_cos_all[tick] += float(batch_cos(z_fp_next, z_q8_next).sum().item())
                    z_fp_ro = extract_readout_slots(z_fp_next, em)
                    z_q8_ro = extract_readout_slots(z_q8_next, em)
                    sum_snr_ro[tick] += float(batch_snr_db(z_fp_ro, z_q8_ro).sum().item())
                    sum_cos_ro[tick] += float(batch_cos(z_fp_ro, z_q8_ro).sum().item())

                    z_fp, z_q8 = z_fp_next, z_q8_next
                    tick += 1

                # Commit tick (t = 5, 10, 15)
                y_fp_next, _ = ema_model.net_commit(y_fp, z_fp, qat=False)
                y_1step_q8, _ = ema_model.net_commit(
                    y_fp, z_fp, qat=True, force_s2_rust_w8a8=force_s2_rust_w8a8
                )
                y_q8_next, _ = ema_model.net_commit(
                    y_q8, z_q8, qat=True, force_s2_rust_w8a8=force_s2_rust_w8a8
                )

                sum_sqnr_step[tick] += float(batch_snr_db(y_fp_next, y_1step_q8).sum().item())
                sum_snr_all[tick] += float(batch_snr_db(y_fp_next, y_q8_next).sum().item())
                sum_cos_all[tick] += float(batch_cos(y_fp_next, y_q8_next).sum().item())
                y_fp_ro = extract_readout_slots(y_fp_next, em)
                y_q8_ro = extract_readout_slots(y_q8_next, em)
                sum_snr_ro[tick] += float(batch_snr_db(y_fp_ro, y_q8_ro).sum().item())
                sum_cos_ro[tick] += float(batch_cos(y_fp_ro, y_q8_ro).sum().item())

                y_fp, y_q8 = y_fp_next, y_q8_next
                tick += 1

                op_fp, arg_fp, abs_fp, cite_fp = ema_model.readout_heads(y_fp, qat=False)
                op_q8, arg_q8, abs_q8, cite_q8 = ema_model.readout_heads(
                    y_q8, qat=True, force_s2_rust_w8a8=force_s2_rust_w8a8
                )
                p_op_fp, p_arg_fp, p_abs_fp, p_cite_fp = grammar.decode_discrete_decisions(
                    op_fp, arg_fp, abs_fp, cite_fp, em, ev, er, esc
                )
                p_op_q8, p_arg_q8, p_abs_q8, p_cite_q8 = grammar.decode_discrete_decisions(
                    op_q8, arg_q8, abs_q8, cite_q8, em, ev, er, esc
                )
                agree_a = (p_op_fp == p_op_q8).all(dim=-1) & (p_arg_fp == p_arg_q8).all(dim=(-1, -2))
                valid_c = (efid[:, 1:9] == 0) | (efid[:, 1:9] == 1)
                agree_b = (p_abs_fp == p_abs_q8) & ((p_abs_fp == 1) | ((~valid_c) | (p_cite_fp == p_cite_q8)).all(dim=-1))
                agree = torch.where(em == 0, agree_a, agree_b)
                sum_commit_agree[seg] += float(agree.float().sum().item())

                if seg == 2:
                    _, _, ex_fp = grammar.compute_losses_and_exact(
                        op_fp, arg_fp, abs_fp, cite_fp, em, ev, er, esc, eop, earg, efid
                    )
                    _, _, ex_q8 = grammar.compute_losses_and_exact(
                        op_q8, arg_q8, abs_q8, cite_q8, em, ev, er, esc, eop, earg, efid
                    )
                    fp_ex_list.append(ex_fp.cpu())
                    q8_ex_list.append(ex_q8.cpu())
                    m_list.append(em.cpu())

    fp_all = torch.cat(fp_ex_list).float()
    q8_all = torch.cat(q8_ex_list).float()
    m_all = torch.cat(m_list)
    return {
        "n_eval": int(n_ev),
        "fp32_exact_acc": round(float(fp_all.mean().item()), 5),
        "fp32_mode_a_acc": round(float(fp_all[m_all == 0].mean().item()), 5),
        "fp32_mode_b_acc": round(float(fp_all[m_all == 1].mean().item()), 5),
        "q8_exact_acc": round(float(q8_all.mean().item()), 5),
        "q8_mode_a_acc": round(float(q8_all[m_all == 0].mean().item()), 5),
        "q8_mode_b_acc": round(float(q8_all[m_all == 1].mean().item()), 5),
        "delta_q8_drop": round(float((fp_all.mean() - q8_all.mean()).item()), 5),
        "sqnr_step_db": [round(float(x / n_ev), 3) for x in sum_sqnr_step],
        "snr_traj_all_db": [round(float(x / n_ev), 3) for x in sum_snr_all],
        "snr_traj_readout_db": [round(float(x / n_ev), 3) for x in sum_snr_ro],
        "cos_fidelity_all": [round(float(x / n_ev), 6) for x in sum_cos_all],
        "cos_fidelity_readout": [round(float(x / n_ev), 6) for x in sum_cos_ro],
        "commit_decision_agreement": [round(float(x / n_ev), 5) for x in sum_commit_agree],
    }


def train_one_trajectory(
    carry_norm: str,
    seed: int,
    total_steps: int,
    eval_milestones: list[int],
    train_data: dict[str, torch.Tensor],
    eval_data: dict[str, torch.Tensor],
    grammar: GrammarHelper,
    device: torch.device,
    batch_size: int = 1024,
    lr: float = 6e-4,
    export_q8_path: Path | None = None,
) -> dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PyTorchStriatumTrm(carry_norm=carry_norm).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Fuse elementwise S2 / RMSNorm / SiLU / STE ops via torch.compile on CUDA (with safe fallback)
    if device.type == "cuda" and hasattr(torch, "compile"):
        try:
            if hasattr(torch, "_dynamo"):
                torch._dynamo.reset()
                torch._dynamo.config.cache_size_limit = 64
            model.net_think = torch.compile(model.net_think)  # type: ignore
            model.net_commit = torch.compile(model.net_commit)  # type: ignore
            print(f"  [{carry_norm}] torch.compile enabled for net_think & net_commit", flush=True)
        except Exception as e:
            print(f"  [{carry_norm}] torch.compile skipped ({e})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(20, min(150, total_steps // 16))

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, total_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    # Activate QAT at step 2000 for multi-milestone runs (so 2.4k, 6k, 12k are all QAT-calibrated!)
    qat_start = min(2000, int(total_steps * 0.83))

    n_train = train_data["x_fp16"].shape[0]
    cursor_perm = torch.randperm(n_train, device=device)
    cursor_pos = 0

    def augment_batch(
        x: torch.Tensor,
        mode_i: torch.Tensor,
        reg_m: torch.Tensor,
        sc_m: torch.Tensor,
        t_arg: torch.Tensor,
        t_fid: torch.Tensor,
    ):
        M = x.shape[0]
        x = x.clone()
        sc_m = sc_m.clone()
        t_arg = t_arg.clone()
        t_fid = t_fid.clone()
        is_a = mode_i == 0
        if is_a.any():
            ia = torch.nonzero(is_a, as_tuple=False).squeeze(-1)
            na = ia.shape[0]
            p4 = torch.argsort(torch.rand(na, 4, device=device), dim=-1)
            inv_p4 = torch.argsort(p4, dim=-1)
            x[ia, 1:5, :] = torch.gather(
                x[ia, 1:5, :], 1, p4.unsqueeze(-1).expand(-1, -1, STRIATUM_DIM)
            )
            old_sc = sc_m[ia]
            new_sc = torch.zeros_like(old_sc)
            for k in range(4):
                bit = (old_sc >> p4[:, k].to(old_sc.dtype)) & 1
                new_sc = new_sc | (bit << k)
            sc_m[ia] = new_sc.to(sc_m.dtype)
            ta_a = t_arg[ia]
            is_sp = (ta_a >= 0) & (ta_a < 4)
            remapped = torch.gather(inv_p4.view(na, 1, 1, 4).expand(-1, 4, 4, -1), -1, ta_a.clamp(0, 3).unsqueeze(-1)).squeeze(-1)
            t_arg[ia] = torch.where(is_sp, remapped, ta_a)
        is_b = mode_i == 1
        if is_b.any():
            ib = torch.nonzero(is_b, as_tuple=False).squeeze(-1)
            nb = ib.shape[0]
            p8 = torch.argsort(torch.rand(nb, 8, device=device), dim=-1)
            x[ib, 1:9, :] = torch.gather(
                x[ib, 1:9, :], 1, p8.unsqueeze(-1).expand(-1, -1, STRIATUM_DIM)
            )
            old_sc = sc_m[ib]
            new_sc = torch.zeros_like(old_sc)
            for k in range(8):
                bit = (old_sc >> p8[:, k].to(old_sc.dtype)) & 1
                new_sc = new_sc | (bit << k)
            sc_m[ib] = new_sc.to(sc_m.dtype)
            t_fid[ib, 1:9] = torch.gather(t_fid[ib, 1:9], 1, p8)
        return x, reg_m, sc_m, t_arg, t_fid

    def sample_rows(n_need: int):
        nonlocal cursor_perm, cursor_pos
        chunks = []
        rem = n_need
        while rem > 0:
            if cursor_pos >= n_train:
                cursor_perm = torch.randperm(n_train, device=device)
                cursor_pos = 0
            take = min(rem, n_train - cursor_pos)
            chunks.append(cursor_perm[cursor_pos : cursor_pos + take])
            cursor_pos += take
            rem -= take
        ids = torch.cat(chunks, dim=0)
        fx = train_data["x_fp16"][ids].float()
        fm = train_data["mode_ids"][ids]
        fv = train_data["verb_ids"][ids]
        fr = train_data["reg_masks"][ids]
        fsc = train_data["span_cite_mask"][ids]
        fop = train_data["target_opcodes"][ids]
        farg = train_data["target_arg_srcs"][ids]
        ffid = train_data["target_fid"][ids]
        fx, fr, fsc, farg, ffid = augment_batch(fx, fm, fr, fsc, farg, ffid)
        return fx, fm, fv, fr, fsc, fop, farg, ffid

    raw_x, mode_p, verb_p, reg_p, sc_p, top_p, targ_p, tfid_p = sample_rows(batch_size)
    seg_idx = torch.zeros(batch_size, dtype=torch.long, device=device)
    settled_armed = torch.zeros(batch_size, dtype=torch.bool, device=device)
    settle_rem = torch.zeros(batch_size, dtype=torch.long, device=device)
    with torch.no_grad():
        y_pool, z_pool = model.init_carry_states(mode_p)

    milestone_set = set(eval_milestones)
    milestone_results: dict[str, object] = {}
    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8)
        else torch.float16
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    print(f"  [{carry_norm}] AMP enabled={use_amp} dtype={amp_dtype} grad_scaler={scaler.is_enabled()}", flush=True)
    t0 = time.time()

    for step in range(total_steps):
        model.train()
        qat = step >= qat_start

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                xp_ng = model.project_x(raw_x, mode_p, sc_p, qat)
                y_cur, z_cur = y_pool, z_pool
                corrupt = (seg_idx == 1) & (torch.rand(batch_size, device=device) < 0.15)
                if corrupt.any():
                    c_noise = torch.randn_like(y_cur[corrupt])
                    y_cur = y_cur.clone()
                    y_cur[corrupt] = (
                        rmsnorm_last(c_noise, 1e-6)
                        if carry_norm == "rmsnorm"
                        else project_s2_triplets(c_noise, 1e-8)
                    )
                for _ in range(2):
                    for _ in range(4):
                        z_cur, _ = model.net_think(xp_ng, y_cur, z_cur, qat)
                    y_cur, _ = model.net_commit(y_cur, z_cur, qat)

        y_in, z_in = y_cur.detach().float(), z_cur.detach().float()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            xp = model.project_x(raw_x, mode_p, sc_p, qat)
            y_out, z_out = y_in, z_in
            for _ in range(4):
                z_out, _ = model.net_think(xp, y_out, z_out, qat)
            y_out, _ = model.net_commit(y_out, z_out, qat)
            op_l, arg_l, fid_abs, fid_cites = model.readout_heads(y_out, qat)

        y_out_f, z_out_f = y_out.float(), z_out.float()
        loss_a, loss_b, is_exact = grammar.compute_losses_and_exact(
            op_l.float(), arg_l.float(), fid_abs.float(), fid_cites.float(),
            mode_p, verb_p, reg_p, sc_p, top_p, targ_p, tfid_p
        )
        q_logit = model.predict_q_halt(y_out_f, z_out_f).float()
        halt_loss = F.binary_cross_entropy_with_logits(q_logit, is_exact.float())
        fp_reg = 0.05 * (y_out_f - y_in).pow(2).mean()
        loss = loss_a + loss_b + 0.5 * halt_loss + fp_reg

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scale_before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if (not scaler.is_enabled()) or (scaler.get_scale() >= scale_before):
            sched.step()

        with torch.no_grad():
            ema_decay = 0.999 if (step + 1) >= 200 else min(0.999, (step + 1) / (step + 10.0))
            for p_ema, p_src in zip(ema_model.parameters(), model.parameters()):
                p_ema.mul_(ema_decay).add_(p_src, alpha=1.0 - ema_decay)

            still_settling = settled_armed & is_exact & (settle_rem > 0)
            settle_rem = torch.where(still_settling, settle_rem - 1, settle_rem)
            newly_exact = is_exact & (~settled_armed)
            if newly_exact.any():
                keep_20 = (torch.rand(batch_size, device=device) < 0.20) & newly_exact
                extra = torch.randint(1, 3, (batch_size,), device=device)
                settle_rem = torch.where(keep_20, extra, settle_rem)
                settled_armed = settled_armed | newly_exact

            should_halt = (
                (torch.sigmoid(q_logit) >= 0.85)
                & is_exact
                & (seg_idx >= 1)
                & (~still_settling)
                & (settle_rem == 0)
            )
            done = should_halt | (seg_idx + 1 >= 12)
            seg_idx = seg_idx + 1
            y_pool, z_pool = y_out_f.detach(), z_out_f.detach()
            if done.any():
                n_done = int(done.sum().item())
                fx, fm, fv, fr, fsc, fop, farg, ffid = sample_rows(n_done)
                raw_x[done], mode_p[done], verb_p[done] = fx, fm, fv
                reg_p[done], sc_p[done] = fr, fsc
                top_p[done], targ_p[done], tfid_p[done] = fop, farg, ffid
                ny, nz = model.init_carry_states(fm)
                y_pool[done], z_pool[done] = ny, nz
                seg_idx[done] = 0
                settled_armed[done] = False
                settle_rem[done] = 0

        cur_step = step + 1
        if cur_step in (50, 200) or cur_step % 400 == 0 or cur_step in milestone_set:
            print(
                f"  [{carry_norm} seed={seed} step {cur_step}/{total_steps} {'QAT' if qat else 'FP32'}] "
                f"loss={float(loss.item()):.4f} (A={float(loss_a.item()):.3f}, B={float(loss_b.item()):.3f}) "
                f"| exact={float(is_exact.float().mean().item()):.3f} ({time.time() - t0:.1f}s)",
                flush=True,
            )

        if cur_step in milestone_set:
            if carry_norm == "s2_glial":
                ev_static = evaluate_scorecard_and_per_tick_snr(
                    ema_model, eval_data, grammar, force_s2_rust_w8a8=True
                )
                milestone_results[str(cur_step)] = {
                    "step": cur_step,
                    "elapsed_sec": round(time.time() - t0, 2),
                    "s2_glial_static": ev_static,
                }
                print(
                    f"    -> [Milestone {cur_step} s2_glial] FP32={ev_static['fp32_exact_acc']*100:.2f}% "
                    f"Q8_static={ev_static['q8_exact_acc']*100:.2f}% (ModeA={ev_static['q8_mode_a_acc']*100:.2f}%, "
                    f"ModeB={ev_static['q8_mode_b_acc']*100:.2f}%) | SNR_traj_t15={ev_static['snr_traj_readout_db'][-1]:.2f}dB "
                    f"| F_cos_t15={ev_static['cos_fidelity_readout'][-1]:.5f} | Agree_s3={ev_static['commit_decision_agreement'][-1]*100:.2f}%",
                    flush=True,
                )
            else:
                ev_dyn = evaluate_scorecard_and_per_tick_snr(
                    ema_model, eval_data, grammar, force_s2_rust_w8a8=False
                )
                ev_clip = evaluate_scorecard_and_per_tick_snr(
                    ema_model, eval_data, grammar, force_s2_rust_w8a8=True
                )
                milestone_results[str(cur_step)] = {
                    "step": cur_step,
                    "elapsed_sec": round(time.time() - t0, 2),
                    "rmsnorm_dynamic_block32": ev_dyn,
                    "rmsnorm_static_clip": ev_clip,
                }
                print(
                    f"    -> [Milestone {cur_step} rmsnorm] FP32={ev_dyn['fp32_exact_acc']*100:.2f}% "
                    f"Q8_dyn={ev_dyn['q8_exact_acc']*100:.2f}% Q8_static_clip={ev_clip['q8_exact_acc']*100:.2f}% "
                    f"| SNR_clip_t15={ev_clip['snr_traj_readout_db'][-1]:.2f}dB vs SNR_dyn_t15={ev_dyn['snr_traj_readout_db'][-1]:.2f}dB "
                    f"| Agree_clip_s3={ev_clip['commit_decision_agreement'][-1]*100:.2f}%",
                    flush=True,
                )

    if export_q8_path is not None and carry_norm == "s2_glial":
        # Calibrate glial_calib=[mu, sigma] on clean eval trajectories before Q8 export
        ema_model.eval()
        gts = []
        with torch.no_grad():
            n_ev = eval_data["x_fp16"].shape[0]
            for s0 in range(0, n_ev, 512):
                s1 = min(n_ev, s0 + 512)
                ex = eval_data["x_fp16"][s0:s1].float()
                em = eval_data["mode_ids"][s0:s1]
                esc = eval_data["span_cite_mask"][s0:s1]
                xp_c = ema_model.project_x(ex, em, esc, qat=True)
                yc, zc = ema_model.init_carry_states(em)
                for _ in range(3):
                    for _ in range(4):
                        zc, _ = ema_model.net_think(xp_c, yc, zc, qat=True)
                    yc, gt = ema_model.net_commit(yc, zc, qat=True)
                    gts.append(gt.detach().cpu())
        all_gt = torch.cat(gts, dim=0)
        mu_t = float(all_gt.mean().item())
        sigma_t = max(float(all_gt.std(unbiased=False).item()), 1e-4)
        f32_out = {
            k: (list(t.shape), t.detach().cpu().float().reshape(-1).tolist())
            for k, t in ema_model.state_dict().items()
        }
        f32_out["glial_calib"] = ([2], [mu_t, sigma_t])
        write_striatum_q8_safetensors(
            f32_out,
            {
                "cerebro_arch": "striatum_trm_v1",
                "carry_norm": carry_norm,
                "n_latent_ticks": "4",
                "max_sup_segments": "3",
                "steps": str(total_steps),
            },
            export_q8_path,
        )
        print(f"  Exported {total_steps}-step Q8 safetensors -> {export_q8_path}", flush=True)

    return {
        "carry_norm": carry_norm,
        "seed": seed,
        "total_steps": total_steps,
        "elapsed_sec": round(time.time() - t0, 2),
        "milestones": milestone_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-shard", type=Path, required=True)
    ap.add_argument("--eval-shard", type=Path, required=True)
    ap.add_argument("--grammar-json", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--export-12k-q8", type=Path, default=Path("/content/striatum_trm_v1_1_12k.q8.safetensors"))
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--scale-steps", type=int, default=12000)
    ap.add_argument("--only-norm", choices=["all", "s2_glial", "rmsnorm"], default="all")
    ap.add_argument("--phase", choices=["all", "s2_12k", "rms_12k", "seeds"], default="all")
    args = ap.parse_args()

    norms_to_run = ("s2_glial", "rmsnorm") if args.only_norm == "all" else (args.only_norm,)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"=== Exp D2 Scaling & Per-Tick W8A8 SNR Study on {gpu_name} (norms={norms_to_run}, phase={args.phase}) ===", flush=True)

    train_data = load_shard(args.train_shard, device)
    eval_data = load_shard(args.eval_shard, device)
    grammar = GrammarHelper(args.grammar_json, device)
    print(
        f"  Loaded shards on {device}: train={train_data['x_fp16'].shape[0]}, eval={eval_data['x_fp16'].shape[0]}",
        flush=True,
    )

    state: dict[str, object] = {
        "experiment": "Exp D2 — Striatum-TRM (S^2)^128 vs RMSNorm 2.4k->6k->12k Scaling, 3-Seed Variance & Per-Tick t=1..15 W8A8 SNR/Fidelity",
        "gpu": gpu_name,
        "train_rows": int(train_data["x_fp16"].shape[0]),
        "eval_rows": int(eval_data["x_fp16"].shape[0]),
        "batch_size": args.batch_size,
        "scaling_12k": {},
        "multi_seed_2400": {"s2_glial": {}, "rmsnorm": {}},
        "completed": False,
    }
    if args.out_json.is_file():
        try:
            state = json.loads(args.out_json.read_text())
            state.setdefault("completed", False)
            print(f"  Resuming existing partial state from {args.out_json}", flush=True)
        except Exception:
            pass

    def flush_state() -> None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(state, indent=2) + "\n")

    # 1. Matched 2,400 -> 6,000 -> 12,000 step scaling curves + t=1..15 SNR curves (`seed=20261228`)
    #    Eliminates redundant duplicate 2,400-step run of seed=20261228 by reusing milestone 2400!
    scaling_milestones = sorted({2400, 6000, args.scale_steps})
    if args.phase in ("all", "s2_12k", "rms_12k"):
        if args.phase == "s2_12k":
            phase_norms: tuple[str, ...] = ("s2_glial",)
        elif args.phase == "rms_12k":
            phase_norms = ("rmsnorm",)
        else:
            phase_norms = norms_to_run
        for norm in phase_norms:
            if norm in state["scaling_12k"]:
                print(f"  [skip] scaling_12k[{norm}] already done.", flush=True)
            else:
                print(f"\n>>> [Scaling 2.4k->6k->{args.scale_steps}] Training {norm} (seed=20261228)...", flush=True)
                res = train_one_trajectory(
                    carry_norm=norm,
                    seed=20261228,
                    total_steps=args.scale_steps,
                    eval_milestones=scaling_milestones,
                    train_data=train_data,
                    eval_data=eval_data,
                    grammar=grammar,
                    device=device,
                    batch_size=args.batch_size,
                    export_q8_path=args.export_12k_q8 if norm == "s2_glial" else None,
                )
                state["scaling_12k"][norm] = res
                if "2400" in res["milestones"]:
                    state["multi_seed_2400"][norm]["20261228"] = res["milestones"]["2400"]
                flush_state()
        if args.phase in ("s2_12k", "rms_12k"):
            print(f"\n=== PHASE_DONE ({args.phase}) -> {args.out_json} ===", flush=True)
            return

    # 2. Additional 2 seeds (`20261229`, `20261230`) at 2,400 steps for 3-seed mean +/- std!
    seed_norms = ("s2_glial", "rmsnorm") if args.phase == "seeds" else norms_to_run
    for norm in seed_norms:
        for sd in (20261229, 20261230):
            skey = str(sd)
            if skey in state["multi_seed_2400"][norm]:
                print(f"  [skip] multi_seed_2400[{norm}][{skey}] already done.", flush=True)
                continue
            print(f"\n>>> [Multi-Seed 2,400] Training {norm} (seed={sd})...", flush=True)
            res = train_one_trajectory(
                carry_norm=norm,
                seed=sd,
                total_steps=2400,
                eval_milestones=[2400],
                train_data=train_data,
                eval_data=eval_data,
                grammar=grammar,
                device=device,
                batch_size=args.batch_size,
                export_q8_path=None,
            )
            state["multi_seed_2400"][norm][skey] = res["milestones"]["2400"]
            flush_state()

    # Aggregate 3-seed mean +/- std summary for all completed norms
    summary_3seed = state.get("multi_seed_2400_summary", {})
    for norm in seed_norms:
        if all(str(sd) in state["multi_seed_2400"][norm] for sd in (20261228, 20261229, 20261230)):
            sub_key = "s2_glial_static" if norm == "s2_glial" else "rmsnorm_dynamic_block32"
            vals_all = [state["multi_seed_2400"][norm][str(sd)][sub_key]["q8_exact_acc"] for sd in (20261228, 20261229, 20261230)]
            vals_a = [state["multi_seed_2400"][norm][str(sd)][sub_key]["q8_mode_a_acc"] for sd in (20261228, 20261229, 20261230)]
            vals_b = [state["multi_seed_2400"][norm][str(sd)][sub_key]["q8_mode_b_acc"] for sd in (20261228, 20261229, 20261230)]
            entry = {
                "q8_exact_acc_mean": round(float(np.mean(vals_all)), 5),
                "q8_exact_acc_std": round(float(np.std(vals_all, ddof=1)), 5),
                "q8_mode_a_mean": round(float(np.mean(vals_a)), 5),
                "q8_mode_a_std": round(float(np.std(vals_a, ddof=1)), 5),
                "q8_mode_b_mean": round(float(np.mean(vals_b)), 5),
                "q8_mode_b_std": round(float(np.std(vals_b, ddof=1)), 5),
            }
            if norm == "rmsnorm":
                clip_all = [state["multi_seed_2400"][norm][str(sd)]["rmsnorm_static_clip"]["q8_exact_acc"] for sd in (20261228, 20261229, 20261230)]
                entry["q8_static_clip_mean"] = round(float(np.mean(clip_all)), 5)
                entry["q8_static_clip_std"] = round(float(np.std(clip_all, ddof=1)), 5)
            summary_3seed[norm] = entry

    state["multi_seed_2400_summary"] = summary_3seed
    state["completed"] = True
    flush_state()
    print(f"\n=== EXP_D2_DONE ({args.only_norm}, phase={args.phase}) -> {args.out_json} ===", flush=True)
    print(json.dumps(summary_3seed, indent=2), flush=True)


if __name__ == "__main__":
    main()
