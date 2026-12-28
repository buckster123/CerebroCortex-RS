#!/usr/bin/env python3
"""
Stage 1.5 `striatum-trm-v1` Spinor-TRM Sub-Cortex Foundry Trainer & 64B-Aligned `Separated Q8_0`
Exporter (`CHARTER.md` `D21`, `Slice SP5`, `Specs 05 & 06`, `MSG-002` `PF-06`, `MSG-004` §A–§B).

Features:
  1. VRAM-Resident Pre-Baked `.safetensors` Loader (`--train-shard`, `--eval-shard`, `--grammar-json`)
     with dynamic `null_span` empty-slot injection and on-GPU `576x`/`8!` label-consistent slot
     permutation `torch.gather` (`0` DataLoader / BGE CPU bottleneck on Colab L4/T4/A100).
  2. Two-level TRM No-Grad Warmup (`T - 1 = 2` cycles) + Detached Deep Supervision (`1` autograd
     cycle through `n + 1 = 5` calls of the 2-layer shared `TRM-MLP` = 10 effective layers) +
     mandatory `EMA(decay=0.999)` shadow weight export (`arXiv:2510.04871`).
  3. Three `MSG-004` §B Recursive-Training & A/B Guards:
     - **Guard 1:** Strict ground-truth eviction (`never evict wrong drafts early`) + `20%`
       post-match attractor settling (`+1..2` extra segments on already-solved rows so `net_commit`
       learns `(y*, z) -> y*` fixed-point contractivity).
     - **Guard 2:** Apples-to-apples `--carry-norm s2_glial | rmsnorm` `W8A8` QAT & 4-metric A/B
       scorecard (`FP32 Exact Acc`, `Exported Q8 Exact Acc & ΔQ8`, `Mean Segments-to-Halt`, and
       `OOD / Contradiction AUROC` comparing `glial_zscore` vs `max_logit` confidence), plus
       `--ab-sweep` back-to-back runner.
     - **Guard 3:** Dedicated post-QAT `torch.no_grad()` calibration pass computing
       `glial_calib = [mu_T, sigma_T]` on clean nominal validation trajectories (`seg_idx = 0..2`)
       using fake-quantized `EMA(0.999)` shadow weights right before `.q8.safetensors` packing.
  4. Zero-dependency `python3 -I --export-synthetic` mode producing 64B-aligned
     `striatum-trm-v1/model.q8.safetensors` + `striatum_trm_parity.json` (`$0.00` offline Rust CI gate).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path

Q8_BLOCK_SIZE = 32
STRIATUM_SLOTS = 16
STRIATUM_DIM = 384
STRIATUM_SPINS = 128
STRIATUM_YZ_DIM = 768
STRIATUM_FF_DIM = 512
STRIATUM_GATE_UP_DIM = 1024
STRIATUM_SLOT_MIX_DIM = 32
STRIATUM_OPCODE_HEAD_ROWS = 96
STRIATUM_OPCODE_NOP = 67
STRIATUM_ARG_POSITIONS = 4
STRIATUM_ARG_SRC_STRIDE = 64
STRIATUM_ARG_HEAD_ROWS = 256
STRIATUM_ACTIVE_SOURCES = 43
STRIATUM_LIFT_EPS_SQ = 0.0025

F32_PRESERVED_SUFFIXES = ("slot_gate", "slot_up", "slot_down", "head_fid")


def f32_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def f16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def round_ties_even(x: float) -> int:
    return int(round(x))


def quantize_matrix_q8_0(
    vals: list[float], rows: int, cols: int
) -> tuple[bytes, bytes, bytes, list[int], list[float]]:
    assert len(vals) == rows * cols and cols % Q8_BLOCK_SIZE == 0
    blocks_per_row = cols // Q8_BLOCK_SIZE
    q8_arr = bytearray(rows * cols)
    q8_signed = [0] * (rows * cols)
    sc_u16: list[int] = []
    sc_f32: list[float] = []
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
            q8_signed[base + j] = q
            s_acc += q
        sc_u16.append(sc_bits)
        sc_f32.append(eff_scale)
        sm_i16.append(s_acc)

    sc_bytes = struct.pack(f"<{len(sc_u16)}H", *sc_u16)
    sm_bytes = struct.pack(f"<{len(sm_i16)}h", *sm_i16)
    return bytes(q8_arr), sc_bytes, sm_bytes, q8_signed, sc_f32


def write_striatum_q8_safetensors(
    f32_tensors: dict[str, tuple[list[int], list[float]]],
    metadata: dict[str, str],
    out_path: Path,
) -> dict[str, tuple[list[int], list[int], list[float]]]:
    """Write 64B-aligned `Separated Q8_0` `.q8.safetensors` matching `pack.rs` verbatim."""
    entries: list[tuple[int, str, str, list[int], bytes]] = []
    packed_cache: dict[str, tuple[list[int], list[int], list[float]]] = {}

    for name in sorted(f32_tensors.keys()):
        shape, vals = f32_tensors[name]
        keep_f32 = name.endswith(F32_PRESERVED_SUFFIXES)
        if len(shape) == 2 and (not keep_f32) and (shape[1] % Q8_BLOCK_SIZE == 0):
            rows, cols = shape
            q8_b, sc_b, sm_b, q8_s, sc_f = quantize_matrix_q8_0(vals, rows, cols)
            packed_cache[name] = ([rows, cols], q8_s, sc_f)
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
    return packed_cache


def normalize_s2_flat(vals: list[float], eps_sq: float) -> list[float]:
    out = [0.0] * len(vals)
    for i in range(0, len(vals), 3):
        x, y, z = vals[i], vals[i + 1], vals[i + 2]
        n2 = x * x + y * y + z * z
        if n2 < 1e-16:
            out[i], out[i + 1], out[i + 2] = 0.0, 0.0, 1.0
            continue
        inv = 1.0 / math.sqrt(n2 + eps_sq)
        cx, cy, cz = x * inv, y * inv, z * inv
        cn = math.sqrt(cx * cx + cy * cy + cz * cz)
        if cn > 1e-8:
            out[i], out[i + 1], out[i + 2] = cx / cn, cy / cn, cz / cn
        else:
            out[i], out[i + 1], out[i + 2] = 0.0, 0.0, 1.0
    return out


def gemm_s2_q8_ref(
    act_s2: list[float],
    rows: int,
    q8_entry: tuple[list[int], list[int], list[float]],
    bias: list[float] | None,
) -> list[float]:
    (out_dim, in_dim), w_q8, w_sc = q8_entry
    blocks = in_dim // Q8_BLOCK_SIZE
    x_i8 = [max(-127, min(127, round_ties_even(v * 127.0))) for v in act_s2]
    out = [0.0] * (rows * out_dim)
    for m in range(rows):
        xm = x_i8[m * in_dim : (m + 1) * in_dim]
        for r in range(out_dim):
            wr = w_q8[r * in_dim : (r + 1) * in_dim]
            sr = w_sc[r * blocks : (r + 1) * blocks]
            acc = 0.0
            for b in range(blocks):
                off = b * Q8_BLOCK_SIZE
                dot = sum(xm[off + j] * wr[off + j] for j in range(Q8_BLOCK_SIZE))
                acc += float(dot) * sr[b]
            b_val = bias[r] if bias is not None else 0.0
            out[m * out_dim + r] = acc * (1.0 / 127.0) + b_val
    return out


def gemm_dyn_q8_ref(
    x_f32: list[float],
    rows: int,
    q8_entry: tuple[list[int], list[int], list[float]],
) -> list[float]:
    (out_dim, in_dim), w_q8, w_sc = q8_entry
    blocks = in_dim // Q8_BLOCK_SIZE
    x_i8 = [0] * (rows * in_dim)
    x_sc = [0.0] * (rows * blocks)
    for blk_idx in range(rows * blocks):
        off = blk_idx * Q8_BLOCK_SIZE
        blk = x_f32[off : off + Q8_BLOCK_SIZE]
        max_abs = max((abs(v) for v in blk), default=0.0)
        sc = float(struct.unpack("<f", struct.pack("<f", max_abs / 127.0 if max_abs > 0.0 else 0.0))[0])
        inv = (1.0 / sc) if sc > 0.0 else 0.0
        x_sc[blk_idx] = sc
        for j, v in enumerate(blk):
            x_i8[off + j] = max(-127, min(127, round_ties_even(v * inv)))

    out = [0.0] * (rows * out_dim)
    for m in range(rows):
        xm = x_i8[m * in_dim : (m + 1) * in_dim]
        sx = x_sc[m * blocks : (m + 1) * blocks]
        for r in range(out_dim):
            wr = w_q8[r * in_dim : (r + 1) * in_dim]
            sw = w_sc[r * blocks : (r + 1) * blocks]
            acc = 0.0
            for b in range(blocks):
                off = b * Q8_BLOCK_SIZE
                dot = sum(xm[off + j] * wr[off + j] for j in range(Q8_BLOCK_SIZE))
                acc += float(dot) * (sx[b] * sw[b])
            out[m * out_dim + r] = acc
    return out


def export_synthetic_striatum(out_dir: Path) -> None:
    """
    Stdlib-only (`python3 -I`) exporter producing `striatum-trm-v1/model.q8.safetensors` and
    `striatum_trm_parity.json` (`sp5_striatum_foundry_roundtrip.rs` CI gate).
    """
    canvas = STRIATUM_SLOTS * STRIATUM_DIM

    state = 0x5050_D21E_CAFE

    def next_f(scale: float) -> float:
        nonlocal state
        state = (state * 6364136223846793005 + 1) & 0xFFFFFFFFFFFFFFFF
        u = ((state >> 32) & 0xFFFFFFFF) / 4294967295.0
        return (u * 2.0 - 1.0) * scale

    w_in_lift = [next_f(0.04) for _ in range(STRIATUM_DIM * STRIATUM_DIM)]
    for d in range(STRIATUM_DIM):
        w_in_lift[d * STRIATUM_DIM + d] += 0.35

    w_x = [next_f(0.02) for _ in range(STRIATUM_DIM * STRIATUM_DIM)]
    w_yz_think = [next_f(0.015) for _ in range(STRIATUM_DIM * STRIATUM_YZ_DIM)]
    w_yz_commit = [next_f(0.01) for _ in range(STRIATUM_DIM * STRIATUM_YZ_DIM)]
    b_think = [0.0] * STRIATUM_DIM
    b_commit = [0.0] * STRIATUM_DIM

    y_init = [0.0] * (2 * canvas)
    z_init = [0.0] * (2 * canvas)
    for m in range(2):
        for s in range(STRIATUM_SLOTS):
            for c in range(STRIATUM_SPINS):
                base = m * canvas + s * STRIATUM_DIM + c * 3
                ang = (s + 1) * 0.41 + c * 0.07 + m * 0.9
                y_init[base] = math.cos(ang)
                y_init[base + 1] = math.sin(ang)
                y_init[base + 2] = 0.25
                z_init[base] = math.sin(ang * 0.7)
                z_init[base + 1] = math.cos(ang * 0.7)
                z_init[base + 2] = -0.2

    slot_role_emb = [next_f(0.02) for _ in range(2 * canvas)]
    alpha_carry = [0.85, 0.90]

    tensors: dict[str, tuple[list[int], list[float]]] = {
        "w_in_lift": ([STRIATUM_DIM, STRIATUM_DIM], w_in_lift),
        "w_x": ([STRIATUM_DIM, STRIATUM_DIM], w_x),
        "w_yz_think": ([STRIATUM_DIM, STRIATUM_YZ_DIM], w_yz_think),
        "b_think": ([STRIATUM_DIM], b_think),
        "w_yz_commit": ([STRIATUM_DIM, STRIATUM_YZ_DIM], w_yz_commit),
        "b_commit": ([STRIATUM_DIM], b_commit),
        "alpha_carry": ([2], alpha_carry),
        "slot_role_emb": ([2, STRIATUM_SLOTS, STRIATUM_DIM], slot_role_emb),
        "y_init": ([2, STRIATUM_SLOTS, STRIATUM_DIM], y_init),
        "z_init": ([2, STRIATUM_SLOTS, STRIATUM_DIM], z_init),
        "null_span": ([STRIATUM_DIM], [0.0] * STRIATUM_DIM),
    }

    for l in range(2):
        tensors[f"layers.{l}.slot_gate"] = (
            [STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS],
            [next_f(0.02) for _ in range(STRIATUM_SLOT_MIX_DIM * STRIATUM_SLOTS)],
        )
        tensors[f"layers.{l}.slot_up"] = (
            [STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS],
            [next_f(0.02) for _ in range(STRIATUM_SLOT_MIX_DIM * STRIATUM_SLOTS)],
        )
        tensors[f"layers.{l}.slot_down"] = (
            [STRIATUM_SLOTS, STRIATUM_SLOT_MIX_DIM],
            [next_f(0.015) for _ in range(STRIATUM_SLOTS * STRIATUM_SLOT_MIX_DIM)],
        )
        tensors[f"layers.{l}.w_gate_up"] = (
            [STRIATUM_GATE_UP_DIM, STRIATUM_DIM],
            [next_f(0.015) for _ in range(STRIATUM_GATE_UP_DIM * STRIATUM_DIM)],
        )
        tensors[f"layers.{l}.w_down"] = (
            [STRIATUM_DIM, STRIATUM_FF_DIM],
            [next_f(0.01) for _ in range(STRIATUM_DIM * STRIATUM_FF_DIM)],
        )

    tensors["head_opcode"] = ([STRIATUM_OPCODE_HEAD_ROWS, STRIATUM_DIM], [0.0] * (STRIATUM_OPCODE_HEAD_ROWS * STRIATUM_DIM))
    tensors["head_arg_src"] = ([STRIATUM_ARG_HEAD_ROWS, STRIATUM_DIM], [0.0] * (STRIATUM_ARG_HEAD_ROWS * STRIATUM_DIM))
    tensors["head_fid"] = ([4, STRIATUM_DIM], [0.0] * (4 * STRIATUM_DIM))
    tensors["head_q_halt"] = ([STRIATUM_DIM + 1], [0.0] * STRIATUM_DIM + [4.0])
    tensors["glial_calib"] = ([2], [0.90, 0.35])

    meta = {
        "cerebro_arch": "striatum_trm_v1",
        "n_latent_ticks": "4",
        "max_sup_segments": "1",
    }
    model_dir = out_dir / "striatum-trm-v1"
    q8_path = model_dir / "model.q8.safetensors"
    packed = write_striatum_q8_safetensors(tensors, meta, q8_path)

    def run_py_forward(mode: int, raw_canvas: list[float]) -> tuple[list[float], list[float], float, float]:
        lifted = gemm_dyn_q8_ref(raw_canvas, STRIATUM_SLOTS, packed["w_in_lift"])
        role = slot_role_emb[mode * canvas : (mode + 1) * canvas]
        x_s2 = normalize_s2_flat([lifted[i] + role[i] for i in range(canvas)], STRIATUM_LIFT_EPS_SQ)
        x_proj = gemm_s2_q8_ref(x_s2, STRIATUM_SLOTS, packed["w_x"], None)
        y = normalize_s2_flat(y_init[mode * canvas : (mode + 1) * canvas], 1e-8)
        z = normalize_s2_flat(z_init[mode * canvas : (mode + 1) * canvas], 1e-8)

        def net_step(xp: list[float] | None, cur_y: list[float], cur_z: list[float]) -> tuple[list[float], float]:
            yz_cat: list[float] = []
            for s in range(STRIATUM_SLOTS):
                yz_cat.extend(cur_y[s * STRIATUM_DIM : (s + 1) * STRIATUM_DIM])
                yz_cat.extend(cur_z[s * STRIATUM_DIM : (s + 1) * STRIATUM_DIM])
            if xp is not None:
                h = gemm_s2_q8_ref(yz_cat, STRIATUM_SLOTS, packed["w_yz_think"], b_think)
                h = [h[i] + xp[i] for i in range(canvas)]
                prev, alpha = cur_z, alpha_carry[0]
            else:
                h = gemm_s2_q8_ref(yz_cat, STRIATUM_SLOTS, packed["w_yz_commit"], b_commit)
                prev, alpha = cur_y, alpha_carry[1]

            for l in range(2):
                h_norm = [0.0] * canvas
                for s in range(STRIATUM_SLOTS):
                    row = h[s * STRIATUM_DIM : (s + 1) * STRIATUM_DIM]
                    inv_rms = 1.0 / math.sqrt(sum(v * v for v in row) / STRIATUM_DIM + 1e-6)
                    for d in range(STRIATUM_DIM):
                        h_norm[s * STRIATUM_DIM + d] = row[d] * inv_rms
                sg_w = tensors[f"layers.{l}.slot_gate"][1]
                su_w = tensors[f"layers.{l}.slot_up"][1]
                sd_w = tensors[f"layers.{l}.slot_down"][1]
                mid_slot = [0.0] * (STRIATUM_SLOT_MIX_DIM * STRIATUM_DIM)
                for m_idx in range(STRIATUM_SLOT_MIX_DIM):
                    for d in range(STRIATUM_DIM):
                        g_val = sum(sg_w[m_idx * STRIATUM_SLOTS + s] * h_norm[s * STRIATUM_DIM + d] for s in range(STRIATUM_SLOTS))
                        u_val = sum(su_w[m_idx * STRIATUM_SLOTS + s] * h_norm[s * STRIATUM_DIM + d] for s in range(STRIATUM_SLOTS))
                        mid_slot[m_idx * STRIATUM_DIM + d] = (g_val / (1.0 + math.exp(-g_val))) * u_val
                for s in range(STRIATUM_SLOTS):
                    for d in range(STRIATUM_DIM):
                        h[s * STRIATUM_DIM + d] += sum(
                            sd_w[s * STRIATUM_SLOT_MIX_DIM + m_idx] * mid_slot[m_idx * STRIATUM_DIM + d]
                            for m_idx in range(STRIATUM_SLOT_MIX_DIM)
                        )

                h_s2 = normalize_s2_flat(h, 1e-8)
                gu = gemm_s2_q8_ref(h_s2, STRIATUM_SLOTS, packed[f"layers.{l}.w_gate_up"], None)
                mid = [0.0] * (STRIATUM_SLOTS * STRIATUM_FF_DIM)
                for s in range(STRIATUM_SLOTS):
                    gu_s = gu[s * STRIATUM_GATE_UP_DIM : (s + 1) * STRIATUM_GATE_UP_DIM]
                    for j in range(STRIATUM_FF_DIM):
                        gv = gu_s[j]
                        mid[s * STRIATUM_FF_DIM + j] = (gv / (1.0 + math.exp(-gv))) * gu_s[STRIATUM_FF_DIM + j]
                dn = gemm_dyn_q8_ref(mid, STRIATUM_SLOTS, packed[f"layers.{l}.w_down"])
                h = [h[i] + dn[i] for i in range(canvas)]

            raw_c = [h[i] + alpha * prev[i] for i in range(canvas)]
            t_sum = 0.0
            for i in range(0, canvas, 3):
                t_sum += math.sqrt(raw_c[i] ** 2 + raw_c[i + 1] ** 2 + raw_c[i + 2] ** 2)
            glial = t_sum / (STRIATUM_SLOTS * STRIATUM_SPINS)
            return normalize_s2_flat(raw_c, 1e-8), glial

        for _ in range(4):
            z, _ = net_step(x_proj, y, z)
        y_next, glial_t = net_step(None, y, z)
        q_w = tensors["head_q_halt"][1]
        q_logit = q_w[STRIATUM_DIM]
        for d in range(STRIATUM_DIM):
            s_pool = sum(y_next[slot * STRIATUM_DIM + d] + z[slot * STRIATUM_DIM + d] for slot in range(12, 16))
            q_logit += q_w[d] * (0.125 * s_pool)
        q_prob = 1.0 / (1.0 + math.exp(-q_logit))
        return y_next, z, glial_t, q_prob

    canvas_a = [math.sin((i + 1) * 0.031) * 0.25 for i in range(canvas)]
    canvas_b = [math.cos((i + 3) * 0.029) * 0.25 for i in range(canvas)]
    y_a0, _, _, _ = run_py_forward(0, canvas_a)
    y_b0, _, _, _ = run_py_forward(1, canvas_b)

    s_vecs = [y_a0[(12 + k) * STRIATUM_DIM : (13 + k) * STRIATUM_DIM] for k in range(4)]
    ortho: list[list[float]] = []
    for k in range(4):
        v = list(s_vecs[k])
        for j in range(k):
            proj = sum(v[d] * ortho[j][d] for d in range(STRIATUM_DIM))
            v = [v[d] - proj * ortho[j][d] for d in range(STRIATUM_DIM)]
        n = math.sqrt(sum(x * x for x in v))
        ortho.append([x / n for x in v])
    r_mat = [[sum(ortho[i][d] * s_vecs[j][d] for d in range(STRIATUM_DIM)) for j in range(4)] for i in range(4)]
    duals: list[list[float]] = []
    for target_step in range(4):
        c = [0.0] * 4
        for j in range(4):
            rhs = 1.0 if j == target_step else 0.0
            rhs -= sum(c[i] * r_mat[i][j] for i in range(j))
            c[j] = rhs / r_mat[j][j]
        dual = [sum(c[i] * ortho[i][d] for i in range(4)) for d in range(STRIATUM_DIM)]
        duals.append(dual)

    head_op = [0.0] * (STRIATUM_OPCODE_HEAD_ROWS * STRIATUM_DIM)

    def add_op_row(op_row: int, step_k: int, gain: float) -> None:
        for d in range(STRIATUM_DIM):
            head_op[op_row * STRIATUM_DIM + d] += gain * duals[step_k][d]

    add_op_row(0, 0, 8.0)
    add_op_row(0, 1, 8.0)
    add_op_row(5, 2, 8.0)
    add_op_row(67, 3, 8.0)

    head_arg = [0.0] * (STRIATUM_ARG_HEAD_ROWS * STRIATUM_DIM)

    def add_arg_row(pos: int, src_idx: int, step_k: int, gain: float) -> None:
        row = pos * STRIATUM_ARG_SRC_STRIDE + src_idx
        for d in range(STRIATUM_DIM):
            head_arg[row * STRIATUM_DIM + d] += gain * duals[step_k][d]

    add_arg_row(0, 0, 0, 8.0)
    for p in (1, 2, 3):
        add_arg_row(p, 38, 0, 8.0)
    add_arg_row(0, 1, 1, 8.0)
    for p in (1, 2, 3):
        add_arg_row(p, 38, 1, 8.0)
    add_arg_row(0, 39, 2, 8.0)
    add_arg_row(1, 40, 2, 8.0)
    add_arg_row(2, 25, 2, 8.0)
    add_arg_row(3, 38, 2, 8.0)

    s12_b = y_b0[12 * STRIATUM_DIM : 13 * STRIATUM_DIM]
    head_fid = [0.0] * (4 * STRIATUM_DIM)
    for d in range(STRIATUM_DIM):
        head_fid[d] = 0.08 * s12_b[d]

    tensors["head_opcode"] = ([STRIATUM_OPCODE_HEAD_ROWS, STRIATUM_DIM], head_op)
    tensors["head_arg_src"] = ([STRIATUM_ARG_HEAD_ROWS, STRIATUM_DIM], head_arg)
    tensors["head_fid"] = ([4, STRIATUM_DIM], head_fid)

    packed = write_striatum_q8_safetensors(tensors, meta, q8_path)
    y_a, z_a, glial_a, q_a = run_py_forward(0, canvas_a)
    y_b, z_b, glial_b, q_b = run_py_forward(1, canvas_b)

    parity = {
        "q8_path": str(q8_path),
        "mode_a": {
            "raw_canvas": canvas_a,
            "y_settled_slot12": y_a[12 * STRIATUM_DIM : 13 * STRIATUM_DIM],
            "z_settled_slot12": z_a[12 * STRIATUM_DIM : 13 * STRIATUM_DIM],
            "glial_tension": glial_a,
            "q_halt_prob": q_a,
            "expected_tools": ["remember", "remember", "associate"],
            "expected_step2_src": "$STEP_OUT_0",
            "expected_step2_dst": "$STEP_OUT_1",
            "expected_step2_link_type": "causal",
        },
        "mode_b": {
            "raw_canvas": canvas_b,
            "y_settled_slot12": y_b[12 * STRIATUM_DIM : 13 * STRIATUM_DIM],
            "glial_tension": glial_b,
            "q_halt_prob": q_b,
            "expected_abstain": True,
        },
    }
    (out_dir / "striatum_trm_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Full PyTorch `Spec 06` + `MSG-004` Pre-Baked VRAM Trainer & A/B Evaluator
# ---------------------------------------------------------------------------


def compute_binary_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact rank-based Mann-Whitney U AUROC (`0` sklearn dependency)."""
    if not pos_scores or not neg_scores:
        return 0.5
    combined = [(s, 1) for s in pos_scores] + [(s, 0) for s in neg_scores]
    combined.sort(key=lambda x: x[0])
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    rank_sum_pos = 0.0
    i = 0
    n_tot = len(combined)
    while i < n_tot:
        j = i + 1
        while j < n_tot and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            if combined[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    u = rank_sum_pos - (n_pos * (n_pos + 1)) * 0.5
    return float(u / (n_pos * n_neg))


def run_pytorch_striatum_trainer(args: argparse.Namespace) -> dict[str, object]:
    import copy
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors import safe_open

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def load_prebaked_shard(path: Path) -> dict[str, torch.Tensor]:
        with safe_open(str(path), framework="np") as f:
            x_fp16 = torch.from_numpy(np.array(f.get_tensor("x_canvas_fp16"), copy=True))  # [N, 16, 384] f16
            reg_m = torch.from_numpy(np.array(f.get_tensor("reg_masks"), dtype=np.int32, copy=True))
            mode_i = torch.from_numpy(np.array(f.get_tensor("mode_ids"), dtype=np.int64, copy=True))
            verb_i = torch.from_numpy(np.array(f.get_tensor("verb_ids"), dtype=np.int64, copy=True))
            sc_m = torch.from_numpy(np.array(f.get_tensor("span_cite_mask"), dtype=np.int32, copy=True))
            t_ops = torch.from_numpy(np.array(f.get_tensor("target_opcodes"), dtype=np.int64, copy=True))
            t_args = torch.from_numpy(np.array(f.get_tensor("target_arg_srcs"), dtype=np.int64, copy=True))
            t_fid = torch.from_numpy(np.array(f.get_tensor("target_fid"), dtype=np.int64, copy=True))
        return {
            "x_fp16": x_fp16.to(device),
            "reg_masks": reg_m.to(device),
            "mode_ids": mode_i.to(device),
            "verb_ids": verb_i.to(device),
            "span_cite_mask": sc_m.to(device),
            "target_opcodes": t_ops.to(device),
            "target_arg_srcs": t_args.to(device),
            "target_fid": t_fid.to(device),
        }

    # Load exact 67-tool `PlanFsm` grammar table exported by Rust `prebake_striatum_canvas`
    KIND_NONE = 0
    KIND_MEM_TYPE = 1
    KIND_LINK_TYPE = 2
    KIND_VIS = 3
    KIND_BOOL = 4
    KIND_TEXT = 5
    KIND_ENTITY_REF = 6
    KIND_EPISODE_REF = 7
    KIND_MAP = {
        "mem_type": KIND_MEM_TYPE,
        "link_type": KIND_LINK_TYPE,
        "visibility": KIND_VIS,
        "bool": KIND_BOOL,
        "text": KIND_TEXT,
        "entity_ref": KIND_ENTITY_REF,
        "episode_ref": KIND_EPISODE_REF,
    }
    EFF_NONE = 0
    EFF_SAVE = 1
    EFF_SAVE_INTENT0 = 2
    EFF_RECALL0 = 3
    EFF_EP_START = 4
    EFF_EP_END = 5
    EFF_INTENT0 = 6
    EFF_MAP = {
        "none": EFF_NONE,
        "save": EFF_SAVE,
        "save_and_intent0": EFF_SAVE_INTENT0,
        "recall0": EFF_RECALL0,
        "ep_start": EFF_EP_START,
        "ep_end": EFF_EP_END,
        "intent0": EFF_INTENT0,
    }

    tool_min_verb = torch.zeros(68, dtype=torch.long, device=device)
    tool_prod_mem = torch.zeros(68, dtype=torch.bool, device=device)
    tool_prod_ep = torch.zeros(68, dtype=torch.bool, device=device)
    tool_reg_eff = torch.zeros(68, dtype=torch.long, device=device)
    tool_pos_active = torch.zeros(68, 4, dtype=torch.bool, device=device)
    tool_pos_req = torch.zeros(68, 4, dtype=torch.bool, device=device)
    tool_pos_kind = torch.zeros(68, 4, dtype=torch.long, device=device)
    tool_pos_fb0 = torch.zeros(68, 4, dtype=torch.bool, device=device)

    grammar_path = args.grammar_json
    if grammar_path is None and args.train_shard is not None:
        cand = args.train_shard.parent / "tool_grammar.json"
        if cand.exists():
            grammar_path = cand

    has_grammar = False
    if grammar_path is not None and grammar_path.exists():
        g_obj = json.loads(grammar_path.read_text(encoding="utf-8"))
        for t_entry in g_obj["tools"]:
            oid = int(t_entry["op_idx"])
            tool_min_verb[oid] = int(t_entry["min_verb"])
            tool_prod_mem[oid] = bool(t_entry["produces_mem_id"])
            tool_prod_ep[oid] = bool(t_entry["produces_ep_id"])
            tool_reg_eff[oid] = EFF_MAP[t_entry["reg_effect"]]
            for p_idx, p_entry in enumerate(t_entry["positions"][:4]):
                tool_pos_active[oid, p_idx] = True
                tool_pos_req[oid, p_idx] = bool(p_entry["required"])
                tool_pos_kind[oid, p_idx] = KIND_MAP[p_entry["kind"]]
                tool_pos_fb0[oid, p_idx] = bool(p_entry["fallback_span0"])
        has_grammar = True

    def advance_reg_state_batch(reg_m: torch.Tensor, op_ids: torch.Tensor) -> torch.Tensor:
        eff = tool_reg_eff[op_ids]
        out = reg_m.clone()
        out = torch.where((eff == EFF_SAVE) | (eff == EFF_SAVE_INTENT0), out | 1, out)
        out = torch.where((eff == EFF_SAVE_INTENT0) | (eff == EFF_INTENT0), out | (1 << 10), out)
        out = torch.where(eff == EFF_RECALL0, out | (1 << 2), out)
        out = torch.where(eff == EFF_EP_START, out | 2, out)
        out = torch.where(eff == EFF_EP_END, out & (~2), out)
        return out

    def build_step_arg_allow_mask(
        op_ids: torch.Tensor,         # [M] in 0..68
        reg_m: torch.Tensor,          # [M] int32 bitmask
        span_m: torch.Tensor,         # [M] int32 bit0..3
        prior_mem: torch.Tensor,      # [M, 3] bool (j < step_idx)
        prior_ep: torch.Tensor,       # [M, 3] bool (j < step_idx)
    ) -> torch.Tensor:
        """Vectorized `decode_planfsm_mode_a` `[M, 4, 43]` boolean grammar mask on GPU!"""
        M = op_ids.shape[0]
        allow = torch.zeros(M, 4, STRIATUM_ACTIVE_SOURCES, dtype=torch.bool, device=op_ids.device)
        p_act = tool_pos_active[op_ids]  # [M, 4]
        p_req = tool_pos_req[op_ids]     # [M, 4]
        p_knd = tool_pos_kind[op_ids]    # [M, 4]
        p_fb0 = tool_pos_fb0[op_ids]     # [M, 4]

        # Optional slots allow `DefaultOmit` (38)
        allow[:, :, 38] = p_act & (~p_req)
        allow[:, :, 18:24] = (p_knd == KIND_MEM_TYPE).unsqueeze(-1)
        allow[:, :, 24:33] = (p_knd == KIND_LINK_TYPE).unsqueeze(-1)
        allow[:, :, 33:36] = (p_knd == KIND_VIS).unsqueeze(-1)
        allow[:, :, 36:38] = (p_knd == KIND_BOOL).unsqueeze(-1)

        is_text = p_knd == KIND_TEXT  # [M, 4]
        any_span = (span_m & 0x0F) != 0  # [M]
        for k in range(4):
            has_sp_k = ((span_m >> k) & 1) != 0  # [M]
            allow[:, :, k] = is_text & (
                has_sp_k.unsqueeze(-1) | ((~any_span).unsqueeze(-1) & p_fb0 if k == 0 else False)
            )

        is_ent = p_knd == KIND_ENTITY_REF
        is_ep = p_knd == KIND_EPISODE_REF
        allow[:, :, 42] = is_text | is_ent | is_ep

        has_ls = (reg_m & 1) != 0
        has_ae = (reg_m & 2) != 0
        allow[:, :, 4] = is_ent & has_ls.unsqueeze(-1)
        for k in range(8):
            has_rk = ((reg_m >> (2 + k)) & 1) != 0
            allow[:, :, 5 + k] = is_ent & has_rk.unsqueeze(-1)
        allow[:, :, 13] = is_ep & has_ae.unsqueeze(-1)
        for k in range(4):
            has_ik = ((reg_m >> (10 + k)) & 1) != 0
            allow[:, :, 14 + k] = is_ent & has_ik.unsqueeze(-1)
        for j in range(3):
            allow[:, :, 39 + j] = (is_ent & prior_mem[:, j].unsqueeze(-1)) | (
                is_ep & prior_ep[:, j].unsqueeze(-1)
            )

        # Inactive positions (`op == NOP` or `pos >= num_args`) default to dummy index 38 so argmax stays clean
        allow[:, :, 38] = allow[:, :, 38] | (~p_act)
        return allow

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

    def project_s2_triplets(x: torch.Tensor, eps_sq: float = 1e-8) -> torch.Tensor:
        tri = x.view(*x.shape[:-1], STRIATUM_SPINS, 3)
        n2 = tri.pow(2).sum(dim=-1, keepdim=True)
        cand = tri * torch.rsqrt(n2 + eps_sq)
        cand = cand * torch.rsqrt(cand.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12))
        return cand.view_as(x)

    def rmsnorm_last(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)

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

        def forward(self, h: torch.Tensor, qat: bool) -> torch.Tensor:
            h_norm = rmsnorm_last(h, 1e-6)
            g_slot = torch.einsum("ms,bsd->bmd", self.slot_gate, h_norm)
            u_slot = torch.einsum("ms,bsd->bmd", self.slot_up, h_norm)
            h = h + torch.einsum("sm,bmd->bsd", self.slot_down, F.silu(g_slot) * u_slot)

            # Guard 2 (`MSG-004` §B.2): `s2_glial` uses fixed `s_a = 1/127` `(S^2)^128` W8A8;
            # `rmsnorm` uses `RMSNorm(384)` + dynamic per-32-block Q8 so `±3.5` tails are not clipped!
            if self.carry_norm == "rmsnorm":
                h_act = rmsnorm_last(h, 1e-6)
                if qat:
                    h_act = ste_dyn_act_q8_block32(h_act)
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
                mid = ste_dyn_act_q8_block32(mid)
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
            """Fill empty `Span 0..3` (Mode A) and `Cite 0..7` (Mode B) slots with `self.null_span`."""
            x = raw_x.clone()
            ns = self.null_span.view(1, 1, STRIATUM_DIM).to(x.dtype)
            is_a = (mode_ids == 0).view(-1, 1)
            is_b = (mode_ids == 1).view(-1, 1)
            bits4 = torch.arange(4, device=x.device).view(1, 4)
            empty_a = is_a & (((span_cite_mask.view(-1, 1) >> bits4) & 1) == 0)  # [B, 4]
            x[:, 1:5, :] = torch.where(empty_a.unsqueeze(-1), ns, x[:, 1:5, :])

            bits8 = torch.arange(8, device=x.device).view(1, 8)
            empty_b = is_b & (((span_cite_mask.view(-1, 1) >> bits8) & 1) == 0)  # [B, 8]
            x[:, 1:9, :] = torch.where(empty_b.unsqueeze(-1), ns, x[:, 1:9, :])
            return x

        def quantize_carry_act(self, act: torch.Tensor, qat: bool, force_s2_rust_w8a8: bool = False) -> torch.Tensor:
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
            if self.carry_norm == "rmsnorm" and not force_s2_rust_w8a8:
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
                h = layer(h, qat)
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
                h = layer(h, qat)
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
            op_logits = F.linear(s_steps, w_op)[:, :, :68]  # [B, 4, 68]
            arg_logits = F.linear(s_steps, w_arg).view(
                -1, 4, STRIATUM_ARG_POSITIONS, STRIATUM_ARG_SRC_STRIDE
            )[:, :, :, :STRIATUM_ACTIVE_SOURCES]  # [B, 4, 4, 43]
            fid_abstain = F.linear(y_out[:, 12, :], self.head_fid[0:1, :], self.head_fid_bias[0:1]).squeeze(-1)
            fid_cites = F.linear(y_out[:, 1:9, :], self.head_fid[1:2, :], self.head_fid_bias[1:2]).squeeze(-1)
            return op_logits, arg_logits, fid_abstain, fid_cites

    def mask_verb_op_logits(op_logits: torch.Tensor, verb_ids: torch.Tensor) -> torch.Tensor:
        """Apply `op_allowed_for_verb` + forbid `NOP (67)` at `step == 0` matching `decode_planfsm_mode_a`."""
        if not has_grammar:
            return op_logits
        # `tool_min_verb [68]`: allowed iff `tool_min_verb <= verb_id`
        allow_op = tool_min_verb.view(1, 1, 68) <= verb_ids.view(-1, 1, 1)  # [B, 1, 68]
        allow_steps = allow_op.expand(-1, 4, -1).clone()
        allow_steps[:, 0, STRIATUM_OPCODE_NOP] = False
        allow_steps[:, 1:, STRIATUM_OPCODE_NOP] = True
        return op_logits.masked_fill(~allow_steps, -1e9)

    def compute_batch_losses_and_exact(
        op_logits_raw: torch.Tensor,
        arg_logits_raw: torch.Tensor,
        fid_abstain: torch.Tensor,
        fid_cites: torch.Tensor,
        mode_b: torch.Tensor,
        verb_b: torch.Tensor,
        reg_b: torch.Tensor,
        sc_b: torch.Tensor,
        t_ops_b: torch.Tensor,
        t_args_b: torch.Tensor,
        t_fid_b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B_cur = mode_b.shape[0]
        is_a = mode_b == 0
        is_b = mode_b == 1

        # --- Mode A Losses & Sequential Predicted `ActiveRegisterMask` Exact Match ---
        op_logits = mask_verb_op_logits(op_logits_raw, verb_b)
        if is_a.any():
            op_loss = F.cross_entropy(op_logits[is_a].reshape(-1, 68), t_ops_b[is_a].reshape(-1))
            if has_grammar:
                # Teacher-forced grammar-masked `arg_loss` across steps `0..3`
                tf_reg = reg_b[is_a].clone()
                M_a = tf_reg.shape[0]
                tf_prior_mem = torch.zeros(M_a, 3, dtype=torch.bool, device=device)
                tf_prior_ep = torch.zeros(M_a, 3, dtype=torch.bool, device=device)
                arg_l_steps = []
                for s_i in range(4):
                    s_ops = t_ops_b[is_a, s_i]
                    allow_s = build_step_arg_allow_mask(
                        s_ops, tf_reg, sc_b[is_a], tf_prior_mem, tf_prior_ep
                    )  # [M_a, 4, 43]
                    s_targs = t_args_b[is_a, s_i]  # [M_a, 4]
                    valid_pos = s_targs != 255
                    # Guarantee ground-truth target bit is unmasked (zero `-inf` NaN risk)
                    safe_idx = torch.where(valid_pos, s_targs, torch.zeros_like(s_targs)).unsqueeze(-1)
                    allow_s = allow_s.scatter(-1, safe_idx, True)
                    masked_al = arg_logits_raw[is_a, s_i].masked_fill(~allow_s, -1e9)
                    arg_l_steps.append(masked_al)
                    if s_i < 3:
                        tf_prior_mem[:, s_i] = tool_prod_mem[s_ops]
                        tf_prior_ep[:, s_i] = tool_prod_ep[s_ops]
                        tf_reg = advance_reg_state_batch(tf_reg, s_ops)

                all_masked_al = torch.stack(arg_l_steps, dim=1)  # [M_a, 4, 4, 43]
                act_mask = t_args_b[is_a] != 255
                if act_mask.any():
                    arg_loss = F.cross_entropy(all_masked_al[act_mask], t_args_b[is_a][act_mask])
                else:
                    arg_loss = torch.zeros((), device=device)
            else:
                act_mask = t_args_b[is_a] != 255
                arg_loss = (
                    F.cross_entropy(arg_logits_raw[is_a][act_mask], t_args_b[is_a][act_mask])
                    if act_mask.any()
                    else torch.zeros((), device=device)
                )
            loss_a = op_loss + arg_loss
        else:
            loss_a = torch.zeros((), device=device)

        # Sequential predicted `ActiveRegisterMask` propagation for `mode_a_exact`
        with torch.no_grad():
            raw_pred_ops = op_logits.argmax(dim=-1)  # [B, 4]
            # Once `NOP (67)` is predicted at step `s`, `decode_planfsm_mode_a` breaks (`> s` become NOP)
            pred_ops = raw_pred_ops.clone()
            halted_plan = torch.zeros(B_cur, dtype=torch.bool, device=device)
            for s_i in range(4):
                pred_ops[:, s_i] = torch.where(
                    halted_plan,
                    torch.full_like(pred_ops[:, s_i], STRIATUM_OPCODE_NOP),
                    pred_ops[:, s_i],
                )
                halted_plan = halted_plan | (pred_ops[:, s_i] == STRIATUM_OPCODE_NOP)

            ops_match = (pred_ops == t_ops_b).all(dim=-1)
            if has_grammar:
                sim_reg = reg_b.clone()
                sim_pmem = torch.zeros(B_cur, 3, dtype=torch.bool, device=device)
                sim_pep = torch.zeros(B_cur, 3, dtype=torch.bool, device=device)
                args_match = torch.ones(B_cur, dtype=torch.bool, device=device)
                for s_i in range(4):
                    p_op_s = pred_ops[:, s_i]
                    allow_p = build_step_arg_allow_mask(p_op_s, sim_reg, sc_b, sim_pmem, sim_pep)
                    p_args_s = arg_logits_raw[:, s_i].masked_fill(~allow_p, -1e9).argmax(dim=-1)  # [B, 4]
                    t_args_s = t_args_b[:, s_i]
                    step_ok = ((t_args_s == 255) | (p_args_s == t_args_s)).all(dim=-1)
                    args_match = args_match & step_ok
                    if s_i < 3:
                        sim_pmem[:, s_i] = tool_prod_mem[p_op_s]
                        sim_pep[:, s_i] = tool_prod_ep[p_op_s]
                        sim_reg = advance_reg_state_batch(sim_reg, p_op_s)
                mode_a_exact = ops_match & args_match
            else:
                p_args = arg_logits_raw.argmax(dim=-1)
                mode_a_exact = ops_match & ((t_args_b == 255) | (p_args == t_args_b)).all(dim=-1).all(dim=-1)

        # --- Mode B Losses & Exact Match ---
        if is_b.any():
            t_abs = t_fid_b[is_b, 0].float()
            abs_loss = F.binary_cross_entropy_with_logits(fid_abstain[is_b], t_abs)
            t_cites = t_fid_b[is_b, 1:9]  # [M_b, 8]
            valid_c = (t_cites != 255) & (t_fid_b[is_b, 0:1] == 0)
            if valid_c.any():
                cite_loss = F.binary_cross_entropy_with_logits(
                    fid_cites[is_b][valid_c], t_cites[valid_c].float()
                )
            else:
                cite_loss = torch.zeros((), device=device)
            loss_b = abs_loss + cite_loss
        else:
            loss_b = torch.zeros((), device=device)

        with torch.no_grad():
            pred_abs = fid_abstain >= 0.0  # [B]
            tgt_abs = t_fid_b[:, 0] == 1
            valid_c_all = t_fid_b[:, 1:9] != 255
            masked_c_logits = fid_cites.masked_fill(~valid_c_all, -1e9)
            pred_sup = (fid_cites >= 0.0) & valid_c_all
            none_pos = (~pred_sup.any(dim=-1)) & valid_c_all.any(dim=-1)
            if none_pos.any():
                top1_idx = masked_c_logits.argmax(dim=-1, keepdim=True)
                top1_mask = torch.zeros_like(pred_sup).scatter(1, top1_idx, True)
                pred_sup = torch.where(none_pos.unsqueeze(-1), top1_mask & valid_c_all, pred_sup)
            cites_ok = ((~valid_c_all) | (pred_sup == (t_fid_b[:, 1:9] == 1))).all(dim=-1)
            mode_b_exact = (pred_abs == tgt_abs) & (tgt_abs | cites_ok)

        is_exact = torch.where(is_a, mode_a_exact, mode_b_exact)
        return loss_a, loss_b, is_exact

    # Precompute permutation lookup tables on GPU for `576x` Mode A & `8!` Mode B slot equivariance!
    def augment_refill_batch(
        x_in: torch.Tensor,
        mode_in: torch.Tensor,
        reg_in: torch.Tensor,
        sc_in: torch.Tensor,
        t_args_in: torch.Tensor,
        t_fid_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = x_in.shape[0]
        if n == 0 or not args.slot_perm_aug:
            return x_in, reg_in, sc_in, t_args_in, t_fid_in
        x_out = x_in.clone()
        reg_out = reg_in.clone()
        sc_out = sc_in.clone()
        t_args_out = t_args_in.clone()
        t_fid_out = t_fid_in.clone()

        # 1. Mode A (`mode == 0`): permute `Span 0..3` (`Slots 1..=4`) + `$RECALL_1..4` (`Slots 7..=10`)
        idx_a = torch.nonzero(mode_in == 0, as_tuple=False).squeeze(-1)
        if idx_a.numel() > 0:
            sp_perm = torch.randperm(4, device=device)
            sp_inv = torch.argsort(sp_perm)
            x_out[idx_a, 1:5, :] = x_out[idx_a][:, 1 + sp_perm, :]
            old_sc_a = sc_out[idx_a]
            new_sc_a = torch.zeros_like(old_sc_a)
            for new_k in range(4):
                old_k = int(sp_perm[new_k].item())
                new_sc_a = new_sc_a | (((old_sc_a >> old_k) & 1) << new_k)
            sc_out[idx_a] = new_sc_a

            # Permute `$RECALL_1..4` (`Slots 7..=10`, `reg_mask` bits `3..7`, `arg_src` `6..10`)
            rc_perm = torch.randperm(4, device=device)
            rc_inv = torch.argsort(rc_perm)
            x_out[idx_a, 7:11, :] = x_out[idx_a][:, 7 + rc_perm, :]
            old_reg_a = reg_out[idx_a]
            cleared_reg_a = old_reg_a & (~0x78)
            new_rc_bits = torch.zeros_like(old_reg_a)
            for new_r in range(4):
                old_r = int(rc_perm[new_r].item())
                new_rc_bits = new_rc_bits | (((old_reg_a >> (3 + old_r)) & 1) << (3 + new_r))
            reg_out[idx_a] = cleared_reg_a | new_rc_bits

            lut = torch.arange(256, dtype=torch.long, device=device)
            for old_k in range(4):
                lut[old_k] = sp_inv[old_k]
            for old_r in range(4):
                lut[6 + old_r] = 6 + rc_inv[old_r]
            t_args_out[idx_a] = lut[t_args_out[idx_a]]

        # 2. Mode B (`mode == 1`): permute `Cite 0..7` (`Slots 1..=8`)
        idx_b = torch.nonzero(mode_in == 1, as_tuple=False).squeeze(-1)
        if idx_b.numel() > 0:
            c_perm = torch.randperm(8, device=device)
            x_out[idx_b, 1:9, :] = x_out[idx_b][:, 1 + c_perm, :]
            t_fid_out[idx_b, 1:9] = t_fid_out[idx_b][:, 1 + c_perm]
            old_sc_b = sc_out[idx_b]
            new_sc_b = torch.zeros_like(old_sc_b)
            for new_c in range(8):
                old_c = int(c_perm[new_c].item())
                new_sc_b = new_sc_b | (((old_sc_b >> old_c) & 1) << new_c)
            sc_out[idx_b] = new_sc_b

        return x_out, reg_out, sc_out, t_args_out, t_fid_out

    # Load VRAM-resident shards (or build synthetic pool if `--train-shard` omitted)
    train_data = load_prebaked_shard(args.train_shard) if args.train_shard is not None else None
    eval_data = (
        load_prebaked_shard(args.eval_shard)
        if args.eval_shard is not None
        else (train_data if train_data is not None else None)
    )

    model = PyTorchStriatumTrm(carry_norm=args.carry_norm).to(device)
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05, betas=(0.9, 0.95))

    B = args.batch_size
    if train_data is not None:
        n_train_rows = train_data["x_fp16"].shape[0]
        if args.epochs > 0:
            # ~3.2 avg segments per trajectory in the async carry pool
            total_steps = max(args.steps, int(math.ceil((args.epochs * n_train_rows * 3.2) / B)))
        else:
            total_steps = args.steps
        print(
            f"[Striatum-TRM ({args.carry_norm})] VRAM-resident shard loaded on {device}: "
            f"train={n_train_rows} rows, eval={eval_data['x_fp16'].shape[0] if eval_data else 0} rows, "
            f"B={B}, total_steps={total_steps}"
        )
    else:
        n_train_rows = 0
        total_steps = args.steps

    warmup_steps = min(400, max(10, total_steps // 20))

    def lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        prog = float(cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    start_step = 0

    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(str(args.resume), map_location=device)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        start_step = int(ckpt["step"])
        print(f"[Striatum-TRM] resumed from {args.resume} at step {start_step}/{total_steps}")

    qat_start = int(total_steps * 0.85)
    cursor_perm = torch.randperm(max(n_train_rows, 1), device=device)
    cursor_pos = 0

    def sample_fresh_rows(n_need: int) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        nonlocal cursor_perm, cursor_pos
        if train_data is None:
            fx = F.normalize(torch.randn(n_need, STRIATUM_SLOTS, STRIATUM_DIM, device=device), dim=-1)
            fm = torch.randint(0, 2, (n_need,), device=device)
            fv = torch.full((n_need,), 2, dtype=torch.long, device=device)
            fr = torch.full((n_need,), 0xFFFF, dtype=torch.int32, device=device)
            fsc = torch.full((n_need,), 0xFF, dtype=torch.int32, device=device)
            fop = torch.randint(0, 68, (n_need, 4), device=device)
            farg = torch.full((n_need, 4, 4), 255, dtype=torch.long, device=device)
            ffid = torch.full((n_need, 9), 255, dtype=torch.long, device=device)
            ffid[:, 0] = torch.randint(0, 2, (n_need,), device=device)
            return fx, fm, fv, fr, fsc, fop, farg, ffid

        picked_chunks = []
        rem = n_need
        while rem > 0:
            if cursor_pos >= n_train_rows:
                cursor_perm = torch.randperm(n_train_rows, device=device)
                cursor_pos = 0
            take = min(rem, n_train_rows - cursor_pos)
            picked_chunks.append(cursor_perm[cursor_pos : cursor_pos + take])
            cursor_pos += take
            rem -= take
        ids = torch.cat(picked_chunks, dim=0)

        fx = train_data["x_fp16"][ids].float()
        fm = train_data["mode_ids"][ids]
        fv = train_data["verb_ids"][ids]
        fr = train_data["reg_masks"][ids]
        fsc = train_data["span_cite_mask"][ids]
        fop = train_data["target_opcodes"][ids]
        farg = train_data["target_arg_srcs"][ids]
        ffid = train_data["target_fid"][ids]
        fx, fr, fsc, farg, ffid = augment_refill_batch(fx, fm, fr, fsc, farg, ffid)
        return fx, fm, fv, fr, fsc, fop, farg, ffid

    # Initialize rolling asynchronous carry pool (`B` trajectories)
    (
        raw_x_pool,
        mode_pool,
        verb_pool,
        reg_pool,
        sc_pool,
        t_op_pool,
        t_arg_pool,
        t_fid_pool,
    ) = sample_fresh_rows(B)
    seg_idx = torch.zeros(B, dtype=torch.long, device=device)
    # Guard 1 (`MSG-004` §B.1): 20% post-match attractor settling state
    settled_armed = torch.zeros(B, dtype=torch.bool, device=device)
    settle_rem = torch.zeros(B, dtype=torch.long, device=device)
    with torch.no_grad():
        y_pool, z_pool = model.init_carry_states(mode_pool)

    t_start = time.time()
    n_sup_max = 12

    for step in range(start_step, total_steps):
        model.train()
        qat = step >= qat_start

        # 1. `T - 1 = 2` no-grad warmup cycles (`Spec 06` §2)
        with torch.no_grad():
            xp_ng = model.project_x(raw_x_pool, mode_pool, sc_pool, qat)
            y_cur, z_cur = y_pool, z_pool
            # 15% Draft Corruption Injection at `seg_idx == 1` (`Spec 06` §3.3)
            corrupt_mask = (seg_idx == 1) & (torch.rand(B, device=device) < 0.15)
            if corrupt_mask.any():
                c_noise = torch.randn_like(y_cur[corrupt_mask])
                y_cur = y_cur.clone()
                y_cur[corrupt_mask] = (
                    rmsnorm_last(c_noise, 1e-6)
                    if args.carry_norm == "rmsnorm"
                    else project_s2_triplets(c_noise, 1e-8)
                )
            for _ in range(2):
                for _ in range(4):
                    z_cur, _ = model.net_think(xp_ng, y_cur, z_cur, qat)
                y_cur, _ = model.net_commit(y_cur, z_cur, qat)

        # 2. Final cycle WITH full autograd through `n + 1 = 5` calls (10 effective layers)
        y_in, z_in = y_cur.detach(), z_cur.detach()
        xp = model.project_x(raw_x_pool, mode_pool, sc_pool, qat)
        y_out, z_out = y_in, z_in
        for _ in range(4):
            z_out, _ = model.net_think(xp, y_out, z_out, qat)
        y_out, _glial_t = model.net_commit(y_out, z_out, qat)

        # 3. Mode A + Mode B losses + 1-pass ACT halting loss
        op_l, arg_l, fid_abs, fid_cites = model.readout_heads(y_out, qat)
        loss_a, loss_b, is_exact = compute_batch_losses_and_exact(
            op_l,
            arg_l,
            fid_abs,
            fid_cites,
            mode_pool,
            verb_pool,
            reg_pool,
            sc_pool,
            t_op_pool,
            t_arg_pool,
            t_fid_pool,
        )

        q_logit = model.predict_q_halt(y_out, z_out)
        halt_loss = F.binary_cross_entropy_with_logits(q_logit, is_exact.float())
        fp_reg = 0.05 * (y_out - y_in).pow(2).mean()
        loss = loss_a + loss_b + 0.5 * halt_loss + fp_reg

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            ema_decay = 0.999 if (step + 1) >= 200 else min(0.999, (step + 1) / (step + 10.0))
            for p_ema, p_src in zip(ema_model.parameters(), model.parameters()):
                p_ema.mul_(ema_decay).add_(p_src, alpha=1.0 - ema_decay)

            # Guard 1 (`MSG-004` §B.1):
            # - Decrement active post-match settle counters on rows that remain exact.
            # - On first exact hit (`is_exact & ~settled_armed`), keep random `20%` of rows in the
            #   carry pool for `+1..2` extra segments so `net_commit` learns `(y*, z) -> y*`!
            # - NEVER evict a wrong draft early (`is_exact` required in `should_halt`).
            still_settling = settled_armed & is_exact & (settle_rem > 0)
            settle_rem = torch.where(still_settling, settle_rem - 1, settle_rem)

            newly_exact = is_exact & (~settled_armed)
            if newly_exact.any():
                keep_20 = (torch.rand(B, device=device) < 0.20) & newly_exact
                extra = torch.randint(1, 3, (B,), device=device)  # +1 or +2 extra segments
                settle_rem = torch.where(keep_20, extra, settle_rem)
                settled_armed = settled_armed | newly_exact

            # If a previously settled row ever overshoots (`~is_exact`), force it to repair before halting!
            should_halt = (
                (torch.sigmoid(q_logit) >= 0.85)
                & is_exact
                & (seg_idx >= 1)
                & (~still_settling)
                & (settle_rem == 0)
            )
            done = should_halt | (seg_idx + 1 >= n_sup_max)
            seg_idx = seg_idx + 1
            y_pool, z_pool = y_out.detach(), z_out.detach()

            if done.any():
                n_done = int(done.sum().item())
                fx, fm, fv, fr, fsc, fop, farg, ffid = sample_fresh_rows(n_done)
                raw_x_pool[done] = fx
                mode_pool[done] = fm
                verb_pool[done] = fv
                reg_pool[done] = fr
                sc_pool[done] = fsc
                t_op_pool[done] = fop
                t_arg_pool[done] = farg
                t_fid_pool[done] = ffid
                ny, nz = model.init_carry_states(fm)
                y_pool[done] = ny
                z_pool[done] = nz
                seg_idx[done] = 0
                settled_armed[done] = False
                settle_rem[done] = 0

        if (step + 1) % args.log_every == 0 or (step + 1) == total_steps:
            elapsed = time.time() - t_start
            print(
                f"  [{args.carry_norm} step {step + 1}/{total_steps} {'QAT' if qat else 'FP32'}] "
                f"loss={float(loss.item()):.4f} (A={float(loss_a.item()):.3f}, B={float(loss_b.item()):.3f}, "
                f"q={float(halt_loss.item()):.3f}) | pool_exact={float(is_exact.float().mean().item()):.3f} "
                f"| mean_seg={float(seg_idx.float().mean().item()):.2f} ({elapsed:.1f}s)",
                flush=True,
            )

        if (
            args.checkpoint_dir is not None
            and args.save_every > 0
            and ((step + 1) % args.save_every == 0)
        ):
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = args.checkpoint_dir / f"ckpt_{args.carry_norm}_latest.pt"
            torch.save(
                {
                    "step": step + 1,
                    "carry_norm": args.carry_norm,
                    "model": model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                },
                str(ckpt_path),
            )

    # -----------------------------------------------------------------------
    # Guard 3 (`MSG-004` §B.3): Dedicated Post-QAT `torch.no_grad()` Calibration
    # of `glial_calib = [mu_T, sigma_T]` using fake-quantized EMA(0.999) shadow weights!
    # -----------------------------------------------------------------------
    ema_model.eval()
    calib_tensions: list[torch.Tensor] = []
    with torch.no_grad():
        if eval_data is not None:
            n_ev = eval_data["x_fp16"].shape[0]
            ev_bs = min(512, n_ev)
            for s0 in range(0, n_ev, ev_bs):
                s1 = min(n_ev, s0 + ev_bs)
                ex = eval_data["x_fp16"][s0:s1].float()
                em = eval_data["mode_ids"][s0:s1]
                esc = eval_data["span_cite_mask"][s0:s1]
                xp_cal = ema_model.project_x(ex, em, esc, qat=True)
                yc, zc = ema_model.init_carry_states(em)
                for _seg in range(3):  # `seg_idx = 0..2` matching inference `max_sup_segments = 3`
                    for _ in range(4):
                        zc, _ = ema_model.net_think(xp_cal, yc, zc, qat=True)
                    yc, gt = ema_model.net_commit(yc, zc, qat=True)
                    calib_tensions.append(gt.detach().cpu())
        else:
            xp_cal = ema_model.project_x(raw_x_pool, mode_pool, sc_pool, qat=True)
            yc, zc = ema_model.init_carry_states(mode_pool)
            for _seg in range(3):
                for _ in range(4):
                    zc, _ = ema_model.net_think(xp_cal, yc, zc, qat=True)
                yc, gt = ema_model.net_commit(yc, zc, qat=True)
                calib_tensions.append(gt.detach().cpu())

        all_gt = torch.cat(calib_tensions, dim=0)
        mu_t = float(all_gt.mean().item())
        sigma_t = max(float(all_gt.std(unbiased=False).item()), 1e-4)

    # Also compute per-mode `(mu_m, sigma_m)` so Guard 2's OOD / Contradiction AUROC isn't
    # confounded by bimodal Mode-A vs Mode-B baseline tensions!
    per_mode_calib: dict[int, tuple[float, float]] = {0: (mu_t, sigma_t), 1: (mu_t, sigma_t)}
    if eval_data is not None:
        with torch.no_grad():
            for m_val in (0, 1):
                m_idx = torch.nonzero(eval_data["mode_ids"] == m_val, as_tuple=False).squeeze(-1)[:512]
                if m_idx.numel() > 0:
                    mx = eval_data["x_fp16"][m_idx].float()
                    mm = eval_data["mode_ids"][m_idx]
                    msc = eval_data["span_cite_mask"][m_idx]
                    mxp = ema_model.project_x(mx, mm, msc, qat=True)
                    myc, mzc = ema_model.init_carry_states(mm)
                    for _seg in range(3):
                        for _ in range(4):
                            mzc, _ = ema_model.net_think(mxp, myc, mzc, qat=True)
                        myc, mgt = ema_model.net_commit(myc, mzc, qat=True)
                    per_mode_calib[m_val] = (
                        float(mgt.mean().item()),
                        max(float(mgt.std(unbiased=False).item()), 1e-4),
                    )

    # -----------------------------------------------------------------------
    # Guard 2 (`MSG-004` §B.2): 4-Metric Scientific A/B Evaluation Scorecard
    # -----------------------------------------------------------------------
    def eval_inference_pass(
        qat_mode: bool, force_s2_rust_w8a8: bool = False
    ) -> tuple[float, float, float, float, list[float], list[float], list[float]]:
        if eval_data is None:
            return 0.0, 0.0, 0.0, 1.0, [0.5], [0.5], [0.5]
        n_ev = eval_data["x_fp16"].shape[0]
        ev_bs = min(512, n_ev)
        exact_flags: list[torch.Tensor] = []
        mode_flags: list[torch.Tensor] = []
        segs_list: list[torch.Tensor] = []
        nom_zscores: list[float] = []
        nom_neg_maxlogit: list[float] = []
        nom_unhalt: list[float] = []

        with torch.no_grad():
            for s0 in range(0, n_ev, ev_bs):
                s1 = min(n_ev, s0 + ev_bs)
                ex = eval_data["x_fp16"][s0:s1].float()
                em = eval_data["mode_ids"][s0:s1]
                ev = eval_data["verb_ids"][s0:s1]
                er = eval_data["reg_masks"][s0:s1]
                esc = eval_data["span_cite_mask"][s0:s1]
                eop = eval_data["target_opcodes"][s0:s1]
                earg = eval_data["target_arg_srcs"][s0:s1]
                efid = eval_data["target_fid"][s0:s1]

                mb = s1 - s0
                xp_e = ema_model.project_x(
                    ex, em, esc, qat=qat_mode, force_s2_rust_w8a8=force_s2_rust_w8a8
                )
                ye, ze = ema_model.init_carry_states(em)
                halted = torch.zeros(mb, dtype=torch.bool, device=device)
                segs_used = torch.full((mb,), 3, dtype=torch.long, device=device)
                y_settled = ye.clone()
                zscore_settled = torch.zeros(mb, device=device)
                qprob_settled = torch.zeros(mb, device=device)

                for seg in range(3):
                    for _ in range(4):
                        ze, _ = ema_model.net_think(
                            xp_e, ye, ze, qat=qat_mode, force_s2_rust_w8a8=force_s2_rust_w8a8
                        )
                    y_next, gt = ema_model.net_commit(
                        ye, ze, qat=qat_mode, force_s2_rust_w8a8=force_s2_rust_w8a8
                    )
                    fp_d = (
                        (y_next - ye)
                        .view(mb, -1, 3)
                        .pow(2)
                        .sum(dim=-1)
                        .amax(dim=-1)
                    )
                    q_prob = torch.sigmoid(ema_model.predict_q_halt(y_next, ze))
                    zsc = (gt - mu_t).abs() / sigma_t
                    ye = y_next

                    newly_halt = (~halted) & (q_prob >= 0.85) & (fp_d < 1e-2) & (zsc <= 3.5)
                    y_settled = torch.where(newly_halt.view(mb, 1, 1), ye, y_settled)
                    zscore_settled = torch.where(newly_halt, zsc, zscore_settled)
                    qprob_settled = torch.where(newly_halt, q_prob, qprob_settled)
                    segs_used = torch.where(newly_halt, torch.full_like(segs_used, seg + 1), segs_used)
                    halted = halted | newly_halt

                y_settled = torch.where((~halted).view(mb, 1, 1), ye, y_settled)
                zscore_settled = torch.where(~halted, zsc, zscore_settled)
                qprob_settled = torch.where(~halted, q_prob, qprob_settled)

                op_l, arg_l, fid_abs, fid_cites = ema_model.readout_heads(
                    y_settled, qat=qat_mode, force_s2_rust_w8a8=force_s2_rust_w8a8
                )
                _, _, ex_ok = compute_batch_losses_and_exact(
                    op_l, arg_l, fid_abs, fid_cites, em, ev, er, esc, eop, earg, efid
                )
                exact_flags.append(ex_ok.cpu())
                mode_flags.append(em.cpu())
                segs_list.append(segs_used.cpu())

                op_conf = op_l[:, 0, :].amax(dim=-1)
                fid_conf = fid_abs.abs()
                conf = torch.where(em == 0, op_conf, fid_conf)
                nom_zscores.extend(zscore_settled.cpu().tolist())
                nom_neg_maxlogit.extend((-conf).cpu().tolist())
                nom_unhalt.extend((1.0 - qprob_settled).cpu().tolist())

        all_ex = torch.cat(exact_flags).float()
        all_m = torch.cat(mode_flags)
        all_segs = torch.cat(segs_list).float()
        acc_all = float(all_ex.mean().item())
        acc_a = float(all_ex[all_m == 0].mean().item()) if (all_m == 0).any() else 0.0
        acc_b = float(all_ex[all_m == 1].mean().item()) if (all_m == 1).any() else 0.0
        mean_seg = float(all_segs.mean().item())
        return acc_all, acc_a, acc_b, mean_seg, nom_zscores, nom_neg_maxlogit, nom_unhalt

    def eval_ood_contradiction_probes(
        nom_neg_maxlogit: list[float], nom_unhalt: list[float]
    ) -> tuple[float, float, float, float]:
        """Probe OOD / Contradiction detection (`glial_zscore`, `fp_delta`, `1 - q_halt` vs `-max_logit`)."""
        if eval_data is None:
            return 0.5, 0.5, 0.5, 0.5
        n_probe = min(1024, eval_data["x_fp16"].shape[0])
        with torch.no_grad():
            nx = eval_data["x_fp16"][:n_probe].float()
            pm = eval_data["mode_ids"][:n_probe].clone()
            psc = eval_data["span_cite_mask"][:n_probe].clone()

            mu_vec = torch.where(
                pm == 0,
                torch.full_like(pm, per_mode_calib[0][0], dtype=torch.float32),
                torch.full_like(pm, per_mode_calib[1][0], dtype=torch.float32),
            )
            sig_vec = torch.where(
                pm == 0,
                torch.full_like(pm, per_mode_calib[0][1], dtype=torch.float32),
                torch.full_like(pm, per_mode_calib[1][1], dtype=torch.float32),
            )

            # Clean nominal settled pass for exact paired per-mode Glial z-score & FP delta baseline
            xp_n = ema_model.project_x(nx, pm, psc, qat=True)
            yn, zn = ema_model.init_carry_states(pm)
            nom_fp = torch.zeros(n_probe, device=device)
            gt_n = torch.zeros(n_probe, device=device)
            for _seg in range(3):
                for _ in range(4):
                    zn, _ = ema_model.net_think(xp_n, yn, zn, qat=True)
                yn_next, gt_n = ema_model.net_commit(yn, zn, qat=True)
                nom_fp = (yn_next - yn).view(n_probe, -1, 3).pow(2).sum(dim=-1).amax(dim=-1)
                yn = yn_next
            nom_mode_z = ((gt_n - mu_vec).abs() / sig_vec).cpu().tolist()
            nom_fp_list = nom_fp.cpu().tolist()

            # Chimeric cross-trajectory contradiction + corrupted-register / tied-opcode probe (`MSG-004` Guard 2)
            px = nx.clone()
            rot1 = torch.roll(px, shifts=137, dims=0)
            rot2 = torch.roll(px, shifts=503, dims=0)
            px[:, 1:9, :] = rot1[:, 1:9, :]
            px[:, 5:12, :] = -rot2[:, 5:12, :]
            # Tied flat opcode confusion (entropy max) rather than single winning spike
            px[:, 12:16, :67] = 1.5

            xp_o = ema_model.project_x(px, pm, psc, qat=True)
            yo, zo = ema_model.init_carry_states(pm)
            ood_fp = torch.zeros(n_probe, device=device)
            gt_o = torch.zeros(n_probe, device=device)
            for _seg in range(3):
                for _ in range(4):
                    zo, _ = ema_model.net_think(xp_o, yo, zo, qat=True)
                yo_next, gt_o = ema_model.net_commit(yo, zo, qat=True)
                ood_fp = (yo_next - yo).view(n_probe, -1, 3).pow(2).sum(dim=-1).amax(dim=-1)
                yo = yo_next
            ood_z = ((gt_o - mu_vec).abs() / sig_vec).cpu().tolist()
            ood_fp_list = ood_fp.cpu().tolist()
            ood_unhalt = (1.0 - torch.sigmoid(ema_model.predict_q_halt(yo, zo))).cpu().tolist()
            op_lo, _, fid_abso, _ = ema_model.readout_heads(yo, qat=True)
            conf_o = torch.where(pm == 0, op_lo[:, 0, :].amax(dim=-1), fid_abso.abs())
            ood_neg_ml = (-conf_o).cpu().tolist()

        auroc_glial = compute_binary_auroc(ood_z, nom_mode_z)
        auroc_fp = compute_binary_auroc(ood_fp_list, nom_fp_list)
        auroc_qhalt = compute_binary_auroc(ood_unhalt, nom_unhalt[:n_probe])
        auroc_maxlogit = compute_binary_auroc(ood_neg_ml, nom_neg_maxlogit[:n_probe])
        return auroc_glial, auroc_fp, auroc_qhalt, auroc_maxlogit

    fp32_acc, fp32_a, fp32_b, _, _, _, _ = eval_inference_pass(qat_mode=False)
    q8_acc, q8_a, q8_b, mean_segs_halt, _nom_z, nom_nml, nom_uh = eval_inference_pass(qat_mode=True)
    # Also test exact fixed `s_a = 1/127` Rust `gemm_s2_q8_l16` clamping drop (`Guard 2`)
    if args.carry_norm == "rmsnorm":
        rust_fixed_s2_q8_acc, _, _, _, _, _, _ = eval_inference_pass(
            qat_mode=True, force_s2_rust_w8a8=True
        )
    else:
        rust_fixed_s2_q8_acc = q8_acc
    auroc_glial, auroc_fp, auroc_qhalt, auroc_maxlogit = eval_ood_contradiction_probes(
        nom_nml, nom_uh
    )

    # Export 64B-aligned `Separated Q8_0` `model.q8.safetensors`
    sd_ema = ema_model.state_dict()
    f32_out: dict[str, tuple[list[int], list[float]]] = {}
    for k, t in sd_ema.items():
        f32_out[k] = (list(t.shape), t.detach().cpu().float().reshape(-1).tolist())
    f32_out["glial_calib"] = ([2], [mu_t, sigma_t])

    out_dir = Path(args.out_dir)
    q8_out_path = out_dir / "striatum-trm-v1" / "model.q8.safetensors"
    write_striatum_q8_safetensors(
        f32_out,
        {
            "cerebro_arch": "striatum_trm_v1",
            "carry_norm": args.carry_norm,
            "n_latent_ticks": "4",
            "max_sup_segments": "3",
        },
        q8_out_path,
    )

    scorecard = {
        "carry_norm": args.carry_norm,
        "steps": total_steps,
        "batch_size": B,
        "fp32_exact_acc": round(fp32_acc, 5),
        "fp32_mode_a_plan_acc": round(fp32_a, 5),
        "fp32_mode_b_fid_acc": round(fp32_b, 5),
        "q8_exact_acc": round(q8_acc, 5),
        "q8_mode_a_plan_acc": round(q8_a, 5),
        "q8_mode_b_fid_acc": round(q8_b, 5),
        "delta_q8_drop": round(fp32_acc - q8_acc, 5),
        "rust_fixed_127_w8a8_acc": round(rust_fixed_s2_q8_acc, 5),
        "rust_fixed_127_delta_drop": round(fp32_acc - rust_fixed_s2_q8_acc, 5),
        "mean_segments_to_halt": round(mean_segs_halt, 4),
        "ood_glial_zscore_auroc": round(auroc_glial, 5),
        "ood_fp_delta_auroc": round(auroc_fp, 5),
        "ood_qhalt_uncertainty_auroc": round(auroc_qhalt, 5),
        "ood_max_logit_auroc": round(auroc_maxlogit, 5),
        "glial_calib_mu": round(mu_t, 5),
        "glial_calib_sigma": round(sigma_t, 5),
        "q8_safetensors_path": str(q8_out_path),
        "q8_bytes": q8_out_path.stat().st_size,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    (out_dir / f"scorecard_{args.carry_norm}.json").write_text(
        json.dumps(scorecard, indent=2), encoding="utf-8"
    )
    print(f"[Striatum-TRM ({args.carry_norm})] Scorecard:\n{json.dumps(scorecard, indent=2)}")
    return scorecard


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-synthetic", action="store_true")
    ap.add_argument("--ab-sweep", action="store_true", help="Run both s2_glial and rmsnorm back-to-back")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--train-shard", type=Path, default=None)
    ap.add_argument("--eval-shard", type=Path, default=None)
    ap.add_argument("--grammar-json", type=Path, default=None)
    ap.add_argument("--checkpoint-dir", type=Path, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--carry-norm", choices=["s2_glial", "rmsnorm"], default="s2_glial")
    ap.add_argument("--epochs", type=int, default=0, help="If > 0 with --train-shard, derives steps from epochs")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--no-slot-perm-aug", dest="slot_perm_aug", action="store_false")
    ap.set_defaults(slot_perm_aug=True)
    args = ap.parse_args()

    if args.export_synthetic:
        export_synthetic_striatum(args.out_dir)
    elif args.ab_sweep:
        base_out = Path(args.out_dir)
        results = {}
        for norm_kind in ("s2_glial", "rmsnorm"):
            sub_args = argparse.Namespace(**vars(args))
            sub_args.carry_norm = norm_kind
            sub_args.out_dir = base_out / norm_kind
            results[norm_kind] = run_pytorch_striatum_trainer(sub_args)
        ab_path = base_out / "ab_scorecard.json"
        ab_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[Striatum-TRM A/B Sweep Complete] wrote {ab_path}")
    else:
        run_pytorch_striatum_trainer(args)


if __name__ == "__main__":
    main()
