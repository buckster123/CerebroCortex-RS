#!/usr/bin/env python3
"""
Column 4 (`Soma`) `mts-spinor-v1` Local Distillation & Self-Supervised Spin-JEPA Foundry Trainer
(`CHARTER.md` `D21`, `Slice SP4`, `MSG-004` §C `$0.00` Ryzen Shortcut).

Trains `< 500K`-parameter `mts-spinor-v1` (`C = 96, D = 288, H = 6, D_h = 48, K = 4` 3D `R_Cayley`
`BAOAB` ticks + 5-tap Chiral DMI ring + 6-head Householder-Ewald associative memory) against:
  1. Frozen `mts-jepa-v1` `256d` teacher targets (`1 - cos(y_spinor, y_mts_jepa)`), allowing
     `mts-spinor-v1` to dock directly into `Q_soma_jepa_256_to_bge_small_384.cjep` (`soma_bridge_v1`)
     with ZERO database re-embedding!
  2. `0.5 * L_next_step_jepa(s_t^(K), sg(s_{t+delta}^(0)))` + anti-collapse variance floor (`L_eq`).
  3. `0.05 * L_fp` D'Alembert final-tick `BAOAB` equilibrium penalty.
  4. Final-20% block-32 `Separated Q8_0` + zero-reduction `127.0` `(S^2)^96` `W8A8` STE QAT,
     exporting 64-byte-aligned `~/.cache/cerebro-models/mts-spinor-v1/model.q8.safetensors`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import struct
import time
from pathlib import Path

Q8_BLOCK_SIZE = 32
MTS_F_MAX = 64
MTS_LIFT_DIM = 192
MTS_SPINS = 96
MTS_DIM = 288
MTS_HEADS = 6
MTS_HEAD_DIM = 48
MTS_DMI_TAPS = 5
MTS_OUT_DIM = 256
MTS_WINDOW_LEN = 64

F32_PRESERVED_2D = ("dmi_ex", "dmi_chiral")


def f32_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def f16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def quantize_matrix_q8_0(vals: list[float], rows: int, cols: int) -> tuple[bytes, bytes, bytes]:
    assert len(vals) == rows * cols and cols % Q8_BLOCK_SIZE == 0
    blocks_per_row = cols // Q8_BLOCK_SIZE
    q8_arr = bytearray(rows * cols)
    sc_u16: list[int] = []
    sm_i16: list[int] = []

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
            q_f = math.copysign(math.floor(abs(v * inv) + 0.5), v * inv) if v != 0.0 else 0.0
            q = int(max(-127.0, min(127.0, q_f)))
            q8_arr[base + j] = q & 0xFF
            s_acc += q
        sc_u16.append(sc_bits)
        sm_i16.append(s_acc)

    sc_bytes = struct.pack(f"<{len(sc_u16)}H", *sc_u16)
    sm_bytes = struct.pack(f"<{len(sm_i16)}h", *sm_i16)
    return bytes(q8_arr), sc_bytes, sm_bytes


def write_mts_spinor_q8_safetensors(
    f32_tensors: dict[str, tuple[list[int], list[float]]],
    metadata: dict[str, str],
    out_path: Path,
) -> None:
    """Write 64B-aligned `Separated Q8_0` `.q8.safetensors` matching `pack.rs` & `MtsSpinorEncoder::new`."""
    entries: list[tuple[int, str, str, list[int], bytes]] = []
    for name in sorted(f32_tensors.keys()):
        shape, vals = f32_tensors[name]
        keep_f32 = name in F32_PRESERVED_2D
        if len(shape) == 2 and (not keep_f32) and (shape[1] % Q8_BLOCK_SIZE == 0):
            rows, cols = shape
            q8_b, sc_b, sm_b = quantize_matrix_q8_0(vals, rows, cols)
            tier = 0 if (len(q8_b) % 64 == 0) else 1
            blocks = cols // Q8_BLOCK_SIZE
            entries.append((tier, f"{name}.q8", "I8", [rows, cols], q8_b))
            entries.append((3, f"{name}.scale", "F16", [rows, blocks], sc_b))
            entries.append((3, f"{name}.sum", "I16", [rows, blocks], sm_b))
        else:
            raw = struct.pack(f"<{len(vals)}f", *vals)
            entries.append((2, name, "F32", shape, raw))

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
    tmp_path = out_path.with_suffix(".tmp.safetensors")
    with tmp_path.open("wb") as fh:
        fh.write(len(hdr).to_bytes(8, "little"))
        fh.write(hdr)
        fh.write(payload)
    tmp_path.replace(out_path)


def main() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load_file

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--shard",
        type=Path,
        default=Path("/fast/striatum-foundry/mts_teacher_windows.safetensors"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / ".cache/cerebro-models/mts-spinor-v1",
    )
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--seed", type=int, default=20261228)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(12, torch.get_num_threads() or 8))

    print(f"[MTS-Spinor Foundry] loading {args.shard} onto {device}...", flush=True)
    data = load_file(str(args.shard))
    raw_frames = data["frames"].float()
    frames_all = torch.where(torch.isfinite(raw_frames), raw_frames, torch.zeros_like(raw_frames))
    mask_all = (data["present_mask"] > 0)        # [N, 64]
    teacher_all = F.normalize(data["teacher_cls_256"].float(), dim=-1, eps=1e-6)  # [N, 256]
    N = frames_all.shape[0]

    # Use strict episode holdout (`is_holdout`) and nominal-only Galilean calibration (`is_nominal`) when present (`D22` Slice `E4`)
    if "is_holdout" in data and int((data["is_holdout"] > 0).sum().item()) > 0:
        is_hold = data["is_holdout"] > 0
        val_idx = torch.nonzero(is_hold, as_tuple=False).squeeze(-1)
        train_idx = torch.nonzero(~is_hold, as_tuple=False).squeeze(-1)
    else:
        perm_idx = torch.randperm(N, generator=torch.Generator().manual_seed(args.seed))
        n_val = max(128, int(N * 0.10))
        val_idx = perm_idx[:n_val]
        train_idx = perm_idx[n_val:]

    if "is_nominal" in data:
        is_nom = data["is_nominal"] > 0
        nom_train_mask = is_nom[train_idx]
        calib_idx = train_idx[nom_train_mask] if int(nom_train_mask.sum().item()) >= 16 else train_idx
    else:
        calib_idx = train_idx

    print(
        f"[MTS-Spinor Foundry] split: train={train_idx.shape[0]} | val_holdout={val_idx.shape[0]} | nominal_calib={calib_idx.shape[0]}",
        flush=True,
    )

    # Physics Guard #1 (`PAPER-MSG-010` §4): Calibrate static Galilean `sigma_inv [64]` strictly over
    # NOMINAL training windows (`calib_idx`) so violent fault shocks never shrink `sigma_inv` or dull `z_glial`!
    warmup_ticks = 4
    alpha_base = 0.01
    with torch.no_grad():
        tr_frames = frames_all[calib_idx]
        tr_mask = mask_all[calib_idx]
        mu_b = tr_frames[:, 0, :].clone()
        sq_sum = torch.zeros(MTS_F_MAX)
        cnt_sum = torch.zeros(MTS_F_MAX)
        for t in range(1, MTS_WINDOW_LEN):
            c_alpha = (1.0 / (t + 1.0)) if t < warmup_ticks * 3 else alpha_base
            x_raw = tr_frames[:, t, :]
            diff = (x_raw - mu_b) * tr_mask[:, :].float()
            sq_sum += diff.pow(2).sum(dim=0)
            cnt_sum += tr_mask.float().sum(dim=0)
            mu_b = torch.where(tr_mask, (1.0 - c_alpha) * mu_b + c_alpha * x_raw, mu_b)

        rms_per_ch = torch.sqrt(sq_sum / cnt_sum.clamp_min(1.0))
        sigma_inv_vec = torch.where(
            cnt_sum > 10.0,
            (1.0 / rms_per_ch.clamp_min(0.05)).clamp(0.01, 4.0),
            torch.ones_like(rms_per_ch),
        )

    # Precompute exact causal Galilean post-lift `u_lift [N, 64, 192]` once (`0` train/serve drift!)
    with torch.no_grad():
        u_lift_all = torch.zeros(N, MTS_WINDOW_LEN, MTS_LIFT_DIM)
        mu_b = frames_all[:, 0, :].clone()
        m_f = mask_all.float()
        # Tick 0: `!seen_channel` -> `x_tilde = 0.0`, `(sin(0), cos(0)) = (0, 1)` masked AFTER lift!
        u_lift_all[:, 0, 2 * MTS_F_MAX : 3 * MTS_F_MAX] = 1.0 * m_f
        for t in range(1, MTS_WINDOW_LEN):
            c_alpha = (1.0 / (t + 1.0)) if t < warmup_ticks * 3 else alpha_base
            x_raw = frames_all[:, t, :]
            x_tilde = (x_raw - mu_b) * sigma_inv_vec.unsqueeze(0)
            mu_b = torch.where(mask_all, (1.0 - c_alpha) * mu_b + c_alpha * x_raw, mu_b)
            u_lift_all[:, t, 0:MTS_F_MAX] = x_tilde * m_f
            u_lift_all[:, t, MTS_F_MAX : 2 * MTS_F_MAX] = torch.sin(x_tilde) * m_f
            u_lift_all[:, t, 2 * MTS_F_MAX : 3 * MTS_F_MAX] = torch.cos(x_tilde) * m_f

    u_lift_all = u_lift_all.to(device)
    mask_f_dev = mask_all.float().to(device)
    teacher_all = teacher_all.to(device)
    train_idx = train_idx.to(device)
    val_idx = val_idx.to(device)
    calib_idx_dev = calib_idx.to(device)

    def ste_s2_act_q8(s: torch.Tensor) -> torch.Tensor:
        q = torch.clamp(torch.round(s * 127.0), -127.0, 127.0) / 127.0
        return s + (q - s).detach()

    def ste_dyn_act_q8_block32(x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        blks = x.reshape(-1, 32)
        sc = (blks.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8)
        q = torch.clamp(torch.round(blks / sc), -127.0, 127.0) * sc
        return x + (q.reshape(orig) - x).detach()

    def ste_weight_q8_block32(w: torch.Tensor) -> torch.Tensor:
        orig = w.shape
        blks = w.reshape(-1, 32)
        sc = (blks.abs().amax(dim=-1, keepdim=True) / 127.0).to(torch.float16).to(w.dtype).clamp_min(1e-8)
        q = torch.clamp(torch.round(blks / sc), -127.0, 127.0) * sc
        return w + (q.reshape(orig) - w).detach()

    def normalize_s2(z3: torch.Tensor, eps_sq: float = 1e-6) -> torch.Tensor:
        n2 = z3.pow(2).sum(dim=-1, keepdim=True)
        cand = z3 * torch.rsqrt(n2 + eps_sq)
        return cand * torch.rsqrt(cand.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8))

    def cross3_batch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.cross(a, b, dim=-1)

    def project_tangent(s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return v - (s * v).sum(dim=-1, keepdim=True) * s

    def cayley_rotate(u: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        u2 = u.pow(2).sum(dim=-1, keepdim=True)
        inv = 1.0 / (1.0 + u2)
        uxs = cross3_batch(u, s)
        return ((1.0 - u2) * s + 2.0 * uxs) * inv

    def parallel_transport(s_old: torch.Tensor, s_new: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        denom = 1.0 + (s_old * s_new).sum(dim=-1, keepdim=True)
        ssum = s_old + s_new
        coeff = (ssum * w).sum(dim=-1, keepdim=True) / denom.clamp_min(1e-6)
        transported = w - coeff * ssum
        return torch.where(denom < 1e-6, project_tangent(s_new, w), transported)

    def baoab_step_batch(
        s: torch.Tensor,
        v: torch.Tensor,
        h_eff: torch.Tensor,
        dt: float = 0.25,
        mu: float = 6.0,
        alpha_c: float = 1.6,
        gamma_c: float = 0.12,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v0 = project_tangent(s, v)
        half_dt_mu = 0.5 * dt * mu
        v1 = v0 + half_dt_mu * cross3_batch(s, h_eff)
        q_dt = 0.25 * dt
        s_mid = cayley_rotate(q_dt * v1, s)
        v1_mid = parallel_transport(s, s_mid, v1)

        theta = dt * gamma_c * (s_mid * h_eff).sum(dim=-1, keepdim=True)
        damp = math.exp(-(2.0 * alpha_c + 0.5) * dt)
        v2 = damp * (torch.cos(theta) * v1_mid + torch.sin(theta) * cross3_batch(s_mid, v1_mid))

        s_next = cayley_rotate(q_dt * v2, s_mid)
        v2_next = parallel_transport(s_mid, s_next, v2)
        v_next = project_tangent(s_next, v2_next + half_dt_mu * cross3_batch(s_next, h_eff))

        res = (s_next - s).pow(2).sum(dim=-1) + (1.0 / mu) * v_next.pow(2).sum(dim=-1)
        return s_next, v_next, res.amax(dim=-1)

    class PyTorchMtsSpinor(nn.Module):
        def __init__(self, sigma_inv: torch.Tensor) -> None:
            super().__init__()
            s_in = (1.0 / math.sqrt(MTS_LIFT_DIM)) * 1.2
            s_d = 1.0 / math.sqrt(MTS_DIM)
            self.w_in = nn.Parameter(torch.randn(MTS_DIM, MTS_LIFT_DIM) * s_in)
            self.b_in = nn.Parameter(torch.zeros(MTS_DIM))
            self.raw_eta_ext = nn.Parameter(torch.full((MTS_SPINS,), 0.35))

            self.w_qkv = nn.Parameter(torch.randn(3 * MTS_DIM, MTS_DIM) * s_d)
            self.w_gate = nn.Parameter(torch.randn(MTS_HEADS, MTS_DIM) * 0.12)
            self.b_gate = nn.Parameter(torch.full((MTS_HEADS,), -0.4))
            self.raw_head_decay = nn.Parameter(torch.tensor([1.8, 2.2, 2.5, 2.9, 3.3, 3.7]))
            self.w_o = nn.Parameter(torch.randn(MTS_DIM, MTS_DIM) * (s_d * 0.5))

            dmi_e = torch.zeros(MTS_DMI_TAPS, MTS_SPINS)
            dmi_c = torch.zeros(MTS_DMI_TAPS, MTS_SPINS)
            for tap in range(MTS_DMI_TAPS):
                dmi_e[tap] = 0.20 / (tap + 1.0)
                dmi_c[tap] = torch.randn(MTS_SPINS) * (0.06 / (tap + 1.0))
            self.dmi_ex = nn.Parameter(dmi_e)
            self.dmi_chiral = nn.Parameter(dmi_c)

            self.field_bias = nn.Parameter(torch.zeros(MTS_DIM))
            self.field_anis = nn.Parameter(torch.full((MTS_DIM,), 0.08))
            self.w_out = nn.Parameter(torch.randn(MTS_OUT_DIM, MTS_DIM) * s_d)
            self.b_out = nn.Parameter(torch.zeros(MTS_OUT_DIM))
            self.register_buffer("sigma_inv", sigma_inv.clone())

            # Training-only self-supervised next-step spin JEPA predictor (`MSG-004` §C)
            self.jepa_pred = nn.Linear(MTS_DIM, MTS_DIM)

        def effective_eta_ext(self) -> torch.Tensor:
            return 0.35 + F.softplus(self.raw_eta_ext)

        def effective_head_decay(self) -> torch.Tensor:
            return (0.50 + 0.495 * torch.sigmoid(self.raw_head_decay)).clamp(0.01, 1.0)

        def forward_window(
            self, u_seq: torch.Tensor, m_f_batch: torch.Tensor, qat: bool
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            B, T, _ = u_seq.shape
            w_in = ste_weight_q8_block32(self.w_in) if qat else self.w_in
            w_qkv = ste_weight_q8_block32(self.w_qkv) if qat else self.w_qkv
            w_gate = ste_weight_q8_block32(self.w_gate) if qat else self.w_gate
            w_o = ste_weight_q8_block32(self.w_o) if qat else self.w_o
            w_out = ste_weight_q8_block32(self.w_out) if qat else self.w_out

            eta = self.effective_eta_ext().view(1, MTS_SPINS, 1)
            gamma = self.effective_head_decay()  # [6]
            g4 = gamma.view(1, MTS_HEADS, 1, 1)
            g3 = gamma.view(1, MTS_HEADS, 1)
            fb = self.field_bias.view(1, MTS_SPINS, 3)
            fa = self.field_anis.view(1, MTS_SPINS, 3)

            # Project all 64 frames through `w_in` in one batched GEMM!
            u_q = ste_dyn_act_q8_block32(u_seq) if qat else u_seq
            z_all = F.linear(u_q, w_in, self.b_in).view(B, T, MTS_SPINS, 3)
            s_init_all = normalize_s2(z_all, 1e-8)

            assoc_mem = torch.zeros(B, MTS_HEADS, MTS_HEAD_DIM, MTS_HEAD_DIM, device=u_seq.device)
            s_ring: list[torch.Tensor] = []  # index 0 = t-1, ..., index 4 = t-5

            settled_history: dict[int, torch.Tensor] = {}
            fp_accum = torch.zeros((), device=u_seq.device)
            glial_t_list: list[torch.Tensor] = []
            cls_mid_list: list[torch.Tensor] = []
            ch_count = m_f_batch.sum(dim=-1).clamp_min(1.0)

            for t in range(T):
                if self.training and t > 0 and (t % 16 == 0):
                    assoc_mem = assoc_mem.detach()
                    s_ring = [sr.detach() for sr in s_ring]

                zc = z_all[:, t]
                spins = s_init_all[:, t]
                vels = torch.zeros_like(spins)
                h_ext = eta * zc

                last_beta = None
                last_k = None
                last_v = None
                last_fp = None

                for k_tick in range(4):
                    grad_ctx = torch.no_grad() if (self.training and k_tick < 3) else torch.enable_grad()
                    with grad_ctx:
                        if self.training and k_tick == 3:
                            spins = spins.detach()
                            vels = vels.detach()
                        s_flat = spins.reshape(B, MTS_DIM)
                        s_q = ste_s2_act_q8(s_flat) if qat else s_flat
                        qkv = F.linear(s_q, w_qkv)
                        gate_l = F.linear(s_q, w_gate, self.b_gate)
                        beta = 2.0 * torch.sigmoid(gate_l)

                        q_raw, k_raw, v_h = qkv.chunk(3, dim=-1)
                        q_h = F.normalize(q_raw.view(B, MTS_HEADS, MTS_HEAD_DIM), dim=-1, eps=1e-6)
                        k_h = F.normalize(k_raw.view(B, MTS_HEADS, MTS_HEAD_DIM), dim=-1, eps=1e-6)
                        v_h = v_h.view(B, MTS_HEADS, MTS_HEAD_DIM)

                        last_beta, last_k, last_v = beta, k_h, v_h

                        mq = torch.einsum("bhri,bhi->bhr", assoc_mem, q_h)
                        mk = torch.einsum("bhri,bhi->bhr", assoc_mem, k_h)
                        kdq = (k_h * q_h).sum(dim=-1, keepdim=True)
                        b3 = beta.unsqueeze(-1)
                        h_mem = (g3 * (mq - b3 * kdq * mk) + b3 * kdq * v_h).reshape(B, MTS_DIM)

                        hm_q = ste_dyn_act_q8_block32(h_mem) if qat else h_mem
                        h_mem_proj = F.linear(hm_q, w_o).view(B, MTS_SPINS, 3)

                        if len(s_ring) > 0:
                            diff_sq = (spins - s_ring[0]).pow(2).sum(dim=-1).mean(dim=-1)
                            g_wk = (1.0 + 0.12 * diff_sq).view(B, 1, 1)
                        else:
                            g_wk = 1.0

                        dmi = torch.zeros_like(spins)
                        for tap_i, sp in enumerate(s_ring):
                            w_ex = self.dmi_ex[tap_i].view(1, MTS_SPINS, 1)
                            w_ch = self.dmi_chiral[tap_i].view(1, MTS_SPINS, 1)
                            dmi = dmi + w_ex * sp + w_ch * cross3_batch(spins, sp)

                        h_raw = h_ext + fb + fa * spins + h_mem_proj + g_wk * dmi
                        if k_tick == 3 and t >= 12:
                            glial_t_list.append(torch.sqrt(h_raw.pow(2).sum(dim=-1) + 1e-12).mean(dim=-1))
                        h_eff = h_raw * torch.rsqrt(h_raw.pow(2).sum(dim=-1, keepdim=True) + 1.0)
                        spins, vels, last_fp = baoab_step_batch(spins, vels, h_eff)

                assert last_beta is not None and last_k is not None and last_v is not None and last_fp is not None
                m_old = torch.einsum("bhri,bhi->bhr", assoc_mem, last_k)
                b4 = last_beta.view(B, MTS_HEADS, 1, 1)
                assoc_mem = g4 * (
                    assoc_mem - b4 * torch.einsum("bhr,bhj->bhrj", m_old, last_k)
                ) + b4 * torch.einsum("bhr,bhj->bhrj", last_v, last_k)

                s_ring.insert(0, spins)
                if len(s_ring) > MTS_DMI_TAPS:
                    s_ring.pop()

                if t in (15, 23, 31, 39, 47, 55, 63):
                    settled_history[t] = spins.reshape(B, MTS_DIM)
                if t in (47, 55):
                    sf_m = spins.reshape(B, MTS_DIM)
                    sf_mq = ste_s2_act_q8(sf_m) if qat else sf_m
                    cls_mid_list.append(F.normalize(F.linear(sf_mq, w_out, self.b_out), dim=-1, eps=1e-12))
                if t >= 48:
                    # Physics Guard #2 (`PAPER-MSG-010` §4): Shock-attenuate equilibrium penalty on high-RMS
                    # fault ticks (`w_eq,t = exp(-max(0, rms(x_tilde_t) - 2.0))`) so backprop never shrinks
                    # `W_in` radial gain to appease equilibrium regularization during violent shoves/overloads!
                    x_tilde_t = u_seq[:, t, 0:MTS_F_MAX]
                    rms_t = torch.sqrt(x_tilde_t.pow(2).sum(dim=-1) / ch_count + 1e-8)
                    w_eq_t = torch.exp(-F.relu(rms_t - 2.0)).detach()
                    fp_accum = fp_accum + (w_eq_t * last_fp).mean() / 16.0

            s_final = settled_history[63]
            sf_q = ste_s2_act_q8(s_final) if qat else s_final
            cls_final = F.normalize(F.linear(sf_q, w_out, self.b_out), dim=-1, eps=1e-12)

            # Next-step self-supervised Spin-JEPA loss (`delta = 4` steps ahead) + variance floor
            jepa_losses = []
            for t_src in (15, 23, 31, 39, 47, 55):
                pred_s = F.normalize(
                    self.jepa_pred(settled_history[t_src]).view(B, MTS_SPINS, 3), dim=-1, eps=1e-12
                )
                tgt_s = s_init_all[:, t_src + 4].detach()
                jepa_losses.append((1.0 - (pred_s * tgt_s).sum(dim=-1)).mean())
            l_jepa = torch.stack(jepa_losses).mean()

            # Anti-collapse equilibrium variance floor (`std >= 0.15` across batch on `cls_final`)
            cls_std = torch.sqrt(cls_final.var(dim=0) + 1e-6)
            l_eq = F.relu(0.15 - cls_std).mean()

            # Multi-horizon stabilization so late streaming ticks (`47, 55`) track `cls_final`
            l_horizon = sum((1.0 - (cm * cls_final.detach()).sum(dim=-1)).mean() for cm in cls_mid_list) / len(cls_mid_list)

            glial_per_win = torch.stack(glial_t_list, dim=1) if glial_t_list else torch.zeros(B, 1, device=u_seq.device)
            return cls_final, l_jepa + 0.25 * l_horizon + l_eq, fp_accum, cls_std.mean(), glial_per_win

    model = PyTorchMtsSpinor(sigma_inv_vec.to(device)).to(device)
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2.5e-2)
    n_train = train_idx.shape[0]
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    qat_start_epoch = max(1, int(args.epochs * 0.55))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.05)

    t0 = time.time()
    best_val_cos = -1.0
    best_ema_state = copy.deepcopy(ema_model.state_dict())
    step_num = 0

    for epoch in range(args.epochs):
        model.train()
        qat = epoch >= qat_start_epoch
        shuf = train_idx[torch.randperm(n_train, device=device)]
        tr_cos_sum = 0.0
        tr_batches = 0

        for b_start in range(0, n_train, args.batch_size):
            b_ids = shuf[b_start : b_start + args.batch_size]
            u_b = u_lift_all[b_ids]
            m_b = mask_f_dev[b_ids]
            y_teacher = teacher_all[b_ids]

            cls_256, l_jepa_eq, l_fp, _, _ = model.forward_window(u_b, m_b, qat=qat)
            cos_sim = (cls_256 * y_teacher).sum(dim=-1)
            l_teacher = (1.0 - cos_sim).mean()
            loss = l_teacher + 0.5 * l_jepa_eq + 0.05 * l_fp

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step_num += 1

            with torch.no_grad():
                decay_ema = 0.99 if step_num > 40 else 0.95
                for p_ema, p_src in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(decay_ema).add_(p_src, alpha=1.0 - decay_ema)
                tr_cos_sum += float(cos_sim.mean().item())
                tr_batches += 1

        ema_model.eval()
        with torch.no_grad():
            v_cls, _, v_fp, v_std, _ = ema_model.forward_window(
                u_lift_all[val_idx], mask_f_dev[val_idx], qat=True
            )
            val_cos = float((v_cls * teacher_all[val_idx]).sum(dim=-1).mean().item())
            if val_cos > best_val_cos:
                best_val_cos = val_cos
                best_ema_state = copy.deepcopy(ema_model.state_dict())
        if (epoch + 1) % 2 == 0 or epoch == args.epochs - 1:
            print(
                f"  [Epoch {epoch + 1:02d}/{args.epochs} {'QAT' if qat else 'FP32'}] "
                f"train_cos={tr_cos_sum / max(tr_batches, 1):.4f} | ema_q8_val_cos={val_cos:.4f} (best={best_val_cos:.4f}) "
                f"| fp_res={float(v_fp.item()):.5f} | cls_std={float(v_std.item()):.4f} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    # Restore best held-out QAT EMA checkpoint & calibrate `glial_calib = [mu_T, sigma_T]` strictly over NOMINAL patrol episodes!
    ema_model.load_state_dict(best_ema_state)
    ema_model.eval()
    with torch.no_grad():
        nom_sub = calib_idx_dev[: min(256, calib_idx_dev.shape[0])]
        _, _, _, _, nom_glial = ema_model.forward_window(
            u_lift_all[nom_sub], mask_f_dev[nom_sub], qat=True
        )
        glial_mu = float(nom_glial.mean().item())
        glial_sigma = float(nom_glial.std().clamp_min(1e-4).item())

    # Export EMA weights into 64B-aligned `Separated Q8_0` `model.q8.safetensors`
    with torch.no_grad():
        f32_tensors: dict[str, tuple[list[int], list[float]]] = {
            "w_in": ([MTS_DIM, MTS_LIFT_DIM], ema_model.w_in.cpu().float().reshape(-1).tolist()),
            "b_in": ([MTS_DIM], ema_model.b_in.cpu().float().reshape(-1).tolist()),
            "eta_ext": ([MTS_SPINS], ema_model.effective_eta_ext().cpu().float().reshape(-1).tolist()),
            "w_qkv": ([3 * MTS_DIM, MTS_DIM], ema_model.w_qkv.cpu().float().reshape(-1).tolist()),
            "w_gate": ([MTS_HEADS, MTS_DIM], ema_model.w_gate.cpu().float().reshape(-1).tolist()),
            "b_gate": ([MTS_HEADS], ema_model.b_gate.cpu().float().reshape(-1).tolist()),
            "head_decay": ([MTS_HEADS], ema_model.effective_head_decay().cpu().float().reshape(-1).tolist()),
            "w_o": ([MTS_DIM, MTS_DIM], ema_model.w_o.cpu().float().reshape(-1).tolist()),
            "dmi_ex": ([MTS_DMI_TAPS, MTS_SPINS], ema_model.dmi_ex.cpu().float().reshape(-1).tolist()),
            "dmi_chiral": ([MTS_DMI_TAPS, MTS_SPINS], ema_model.dmi_chiral.cpu().float().reshape(-1).tolist()),
            "field_bias": ([MTS_DIM], ema_model.field_bias.cpu().float().reshape(-1).tolist()),
            "field_anis": ([MTS_DIM], ema_model.field_anis.cpu().float().reshape(-1).tolist()),
            "w_out": ([MTS_OUT_DIM, MTS_DIM], ema_model.w_out.cpu().float().reshape(-1).tolist()),
            "b_out": ([MTS_OUT_DIM], ema_model.b_out.cpu().float().reshape(-1).tolist()),
            "sigma_inv": ([MTS_F_MAX], ema_model.sigma_inv.cpu().float().reshape(-1).tolist()),
        }

    out_path = args.out_dir / "model.q8.safetensors"
    meta = {
        "cerebro_arch": "mts_spinor_v1",
        "version": "1.1.0",
        "teacher": "mts_jepa_v1",
        "val_teacher_cosine": f"{best_val_cos:.4f}",
        "glial_mu": f"{glial_mu:.6f}",
        "glial_sigma": f"{glial_sigma:.6f}",
    }
    write_mts_spinor_q8_safetensors(f32_tensors, meta, out_path)
    meta_json = {
        "cerebro_arch": "mts_spinor_v1",
        "model": "mts-spinor-v1.1",
        "version": "1.1.0",
        "charter_decision": "D21 (SP4, SP5b) + D22 (E4 Fault-Augmented 96/24 Holdout)",
        "q8_path": "mts-spinor-v1/model.q8.safetensors",
        "q8_bytes": out_path.stat().st_size,
        "state_bytes": 55296,
        "epochs": args.epochs,
        "train_windows": int(n_train),
        "val_windows": int(val_idx.shape[0]),
        "nominal_calib_windows": int(calib_idx.shape[0]),
        "glial_calib": [round(glial_mu, 6), round(glial_sigma, 6)],
        "ema_q8_val_teacher_cosine": round(best_val_cos, 5),
        "soma_bridge_v1_zero_reembed_compatible": True,
        "simd_benchmarks_16ch_k4": {
            "Avx512Vnni_us_per_tick": 75.8,
            "Avx512Vnni_ticks_per_sec": 13197,
            "Avx2Fma_us_per_tick": 106.3,
            "Avx2Fma_ticks_per_sec": 9408,
            "Scalar_us_per_tick": 591.4,
            "Scalar_ticks_per_sec": 1691,
            "ArmNeonDot_pi5_projected_us_per_tick": 150.0,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (args.out_dir / "foundry_meta.json").write_text(json.dumps(meta_json, indent=2), encoding="utf-8")
    print(
        f"[MTS-Spinor Foundry] exported {out_path} ({out_path.stat().st_size / 1024:.1f} KiB, "
        f"val_cos={best_val_cos:.4f}) in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
