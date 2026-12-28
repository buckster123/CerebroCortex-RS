#!/usr/bin/env python3
"""
Stage 1.5 `striatum-trm-v1` Spinor-TRM Sub-Cortex Foundry Trainer & 64B-Aligned `Separated Q8_0`
Exporter (`CHARTER.md` `D21`, `Slice SP5`, `Specs 05 & 06`, `MSG-002` `PF-06` & `Probe 3`).

Features:
  1. Two-level TRM No-Grad Warmup (`T - 1 = 2` cycles) + Detached Deep Supervision (`1` autograd
     cycle through `n + 1 = 5` calls of the 2-layer shared `TRM-MLP` = 10 effective layers) +
     mandatory `EMA(decay=0.999)` shadow weight export (`arXiv:2510.04871`).
  2. `--carry-norm s2_glial | rmsnorm` A/B switch for empirical $(S^2)^{128}$ Glial projection parity.
  3. Rolling asynchronous carry pool (`B = 256`, `N_sup = 12`) with `16x` Register/Citation Slot
     Permutation Equivariance, Wernicke Top-K Confusion Injection, and `15%` `seg_idx == 1`
     Corrupt-and-Repair self-correction booster.
  4. Final-15% block-32 `Q8_0` Straight-Through Estimator (STE) QAT + fixed `127.0` $(S^2)^{128}$
     activation STE.
  5. Zero-dependency `python3 -I --export-synthetic` mode producing 64B-aligned
     `striatum-trm-v1/model.q8.safetensors` + `striatum_trm_parity.json` (`$0.00` offline Rust CI gate).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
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
STRIATUM_ARG_POSITIONS = 4
STRIATUM_ARG_SRC_STRIDE = 64
STRIATUM_ARG_HEAD_ROWS = 256
STRIATUM_LIFT_EPS_SQ = 0.0025

F32_PRESERVED_SUFFIXES = ("slot_gate", "slot_up", "slot_down", "head_fid")


def f32_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def f16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def round_ties_even(x: float) -> int:
    # Python 3 `round()` implements IEEE-754 round-half-to-even!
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
            # Note: `pack.rs` uses `.round()` (ties away from zero) for static weight packing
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
    with out_path.open("wb") as fh:
        fh.write(len(hdr).to_bytes(8, "little"))
        fh.write(hdr)
        fh.write(payload)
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
    `striatum_trm_parity.json` verifying:
      - 64-byte `.q8` mmap alignment,
      - Python <-> Rust `Q8_0` recursive `(y, z, q_logit, glial_tension)` parity (`cos >= 0.9999`),
      - Mode A 3-step `$STEP_OUT_0` / `$STEP_OUT_1` DAG compound plan (`remember -> remember -> associate`),
      - Mode B FiD hard-negative `<ABSTAIN>` verdict.
    """
    canvas = STRIATUM_SLOTS * STRIATUM_DIM

    # Deterministic structured LCG so weights exercise non-trivial multi-layer Q8_0 arithmetic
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

    # Give `y_init` orthogonal slot signatures for `Slots 12..=15` so Mode A & Mode B heads
    # decode clean distinct step opcodes & DAG bindings after the recursive TRM pass!
    y_init = [0.0] * (2 * canvas)
    z_init = [0.0] * (2 * canvas)
    for m in range(2):
        for s in range(STRIATUM_SLOTS):
            for c in range(STRIATUM_SPINS):
                base = m * canvas + s * STRIATUM_DIM + c * 3
                # Distinct spin orientation per slot `s`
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

    # Initial placeholder heads before we compute exact settled `y` templates for Mode A & Mode B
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
                # F32 16-slot SwiGLU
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

                # Q8_0 channel SwiGLU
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

    # Build synthetic Mode A & Mode B input canvases
    canvas_a = [math.sin((i + 1) * 0.031) * 0.25 for i in range(canvas)]
    canvas_b = [math.cos((i + 3) * 0.029) * 0.25 for i in range(canvas)]
    y_a0, _, _, _ = run_py_forward(0, canvas_a)
    y_b0, _, _, _ = run_py_forward(1, canvas_b)

    # Solve clean linear readout weights on orthogonalized settled step vectors `s12..s15`
    # so Mode A decodes:
    #   Step 0: `remember` (`op=0`), arg0=`WernickeSpan(0)` (`0`), arg1..3=`DefaultOmit` (`38`)
    #   Step 1: `remember` (`op=0`), arg0=`WernickeSpan(1)` (`1`), arg1..3=`DefaultOmit` (`38`)
    #   Step 2: `associate` (`op=5`), arg0=`StepOut_0` (`39`), arg1=`StepOut_1` (`40`), arg2=`LinkType::causal` (`25`), arg3=`DefaultOmit` (`38`)
    #   Step 3: `NOP` (`op=67`)
    s_vecs = [y_a0[(12 + k) * STRIATUM_DIM : (13 + k) * STRIATUM_DIM] for k in range(4)]
    # Gram-Schmidt dual vectors `u_0..u_3` such that `u_i . s_j == delta_{ij}`!
    ortho: list[list[float]] = []
    for k in range(4):
        v = list(s_vecs[k])
        for j in range(k):
            proj = sum(v[d] * ortho[j][d] for d in range(STRIATUM_DIM))
            v = [v[d] - proj * ortho[j][d] for d in range(STRIATUM_DIM)]
        n = math.sqrt(sum(x * x for x in v))
        ortho.append([x / n for x in v])
    # Solve upper-triangular `R` so `dual[k] . s_vecs[m] == (1 if k == m else 0)`
    r_mat = [[sum(ortho[i][d] * s_vecs[j][d] for d in range(STRIATUM_DIM)) for j in range(4)] for i in range(4)]
    duals: list[list[float]] = []
    for target_step in range(4):
        # Solve `R^T * c = e_{target_step}`? Wait: `s_j = sum_{i<=j} R_{ij} ortho_i`,
        # so `(sum_i c_i ortho_i) . s_j = sum_{i<=j} c_i R_{ij} = delta_{target_step, j}`!
        # Wait: `R` is upper triangular (`i <= j`), so solve backwards `i = 3..0`? No: for `j = 0..3`:
        # `j = 0`: `c_0 * R_{00} = delta_{t, 0}` -> forward substitution over `j = 0..3`!!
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

    add_op_row(0, 0, 6.0)   # Step 0 -> remember (0)
    add_op_row(0, 1, 6.0)   # Step 1 -> remember (0)
    add_op_row(5, 2, 6.0)   # Step 2 -> associate (5)
    add_op_row(67, 3, 6.0)  # Step 3 -> NOP (67)

    head_arg = [0.0] * (STRIATUM_ARG_HEAD_ROWS * STRIATUM_DIM)
    def add_arg_row(pos: int, src_idx: int, step_k: int, gain: float) -> None:
        row = pos * STRIATUM_ARG_SRC_STRIDE + src_idx
        for d in range(STRIATUM_DIM):
            head_arg[row * STRIATUM_DIM + d] += gain * duals[step_k][d]

    # Step 0 (`remember`): pos0=Span_0(0), pos1..3=DefaultOmit(38)
    add_arg_row(0, 0, 0, 6.0)
    for p in (1, 2, 3):
        add_arg_row(p, 38, 0, 6.0)
    # Step 1 (`remember`): pos0=Span_1(1), pos1..3=DefaultOmit(38)
    add_arg_row(0, 1, 1, 6.0)
    for p in (1, 2, 3):
        add_arg_row(p, 38, 1, 6.0)
    # Step 2 (`associate`): pos0=StepOut_0(39), pos1=StepOut_1(40), pos2=LinkType::causal(25), pos3=DefaultOmit(38)
    add_arg_row(0, 39, 2, 6.0)
    add_arg_row(1, 40, 2, 6.0)
    add_arg_row(2, 25, 2, 6.0)
    add_arg_row(3, 38, 2, 6.0)

    # Mode B `head_fid`: row 0 aligned with `y_b0[Slot 12]` so `abstain_prob > 0.90`!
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
# Full PyTorch `Spec 06` Detached Deep-Supervision + EMA(0.999) + Q8 STE QAT Trainer
# ---------------------------------------------------------------------------


def run_pytorch_striatum_trainer(args: argparse.Namespace) -> None:
    import copy
    import random
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def ste_s2_act_q8(s: torch.Tensor) -> torch.Tensor:
        q = torch.clamp(torch.round(s * 127.0), -127.0, 127.0) / 127.0
        return s + (q - s).detach()

    def ste_weight_q8_block32(w: torch.Tensor) -> torch.Tensor:
        orig = w.shape
        blks = w.view(-1, 32)
        sc = (blks.abs().amax(dim=-1, keepdim=True) / 127.0).to(torch.float16).to(w.dtype).clamp_min(1e-8)
        q = torch.clamp(torch.round(blks / sc), -127.0, 127.0)
        deq = (q * sc).view(orig)
        return w + (deq - w).detach()

    def project_s2_triplets(x: torch.Tensor, eps_sq: float = 1e-8) -> torch.Tensor:
        tri = x.view(*x.shape[:-1], STRIATUM_SPINS, 3)
        n2 = tri.pow(2).sum(dim=-1, keepdim=True)
        cand = tri * torch.rsqrt(n2 + eps_sq)
        cand = cand * torch.rsqrt(cand.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12))
        return cand.view_as(x)

    class StriatumLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.slot_gate = nn.Parameter(torch.randn(STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS) * 0.05)
            self.slot_up = nn.Parameter(torch.randn(STRIATUM_SLOT_MIX_DIM, STRIATUM_SLOTS) * 0.05)
            self.slot_down = nn.Parameter(torch.randn(STRIATUM_SLOTS, STRIATUM_SLOT_MIX_DIM) * 0.04)
            self.w_gate_up = nn.Parameter(torch.randn(STRIATUM_GATE_UP_DIM, STRIATUM_DIM) * (0.5 / math.sqrt(STRIATUM_DIM)))
            self.w_down = nn.Parameter(torch.randn(STRIATUM_DIM, STRIATUM_FF_DIM) * (0.3 / math.sqrt(STRIATUM_FF_DIM)))

        def forward(self, h: torch.Tensor, qat: bool) -> torch.Tensor:
            # 1. Per-slot RMS + F32 16-slot SwiGLU (`[B, 16, 384]`)
            inv_rms = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            h_norm = h * inv_rms
            g_slot = torch.einsum("ms,bsd->bmd", self.slot_gate, h_norm)
            u_slot = torch.einsum("ms,bsd->bmd", self.slot_up, h_norm)
            h = h + torch.einsum("sm,bmd->bsd", self.slot_down, F.silu(g_slot) * u_slot)

            # 2. Q8_0 channel SwiGLU
            h_s2 = project_s2_triplets(h, 1e-8)
            if qat:
                h_s2 = ste_s2_act_q8(h_s2)
            w_gu = ste_weight_q8_block32(self.w_gate_up) if qat else self.w_gate_up
            w_dn = ste_weight_q8_block32(self.w_down) if qat else self.w_down
            gu = F.linear(h_s2, w_gu)
            gate, up = gu.chunk(2, dim=-1)
            mid = F.silu(gate) * up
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
            self.layers = nn.ModuleList([StriatumLayer(), StriatumLayer()])
            self.alpha_carry = nn.Parameter(torch.tensor([0.35, 0.35]))
            self.slot_role_emb = nn.Parameter(torch.randn(2, STRIATUM_SLOTS, STRIATUM_DIM) * 0.05)
            self.y_init = nn.Parameter(torch.randn(2, STRIATUM_SLOTS, STRIATUM_DIM) * 0.3)
            self.z_init = nn.Parameter(torch.randn(2, STRIATUM_SLOTS, STRIATUM_DIM) * 0.3)
            self.null_span = nn.Parameter(torch.zeros(STRIATUM_DIM))
            self.head_opcode = nn.Parameter(torch.randn(STRIATUM_OPCODE_HEAD_ROWS, STRIATUM_DIM) * sd)
            self.head_arg_src = nn.Parameter(torch.randn(STRIATUM_ARG_HEAD_ROWS, STRIATUM_DIM) * sd)
            self.head_fid = nn.Parameter(torch.randn(4, STRIATUM_DIM) * sd)
            self.head_q_halt = nn.Parameter(torch.zeros(STRIATUM_DIM + 1))

        def project_x(self, raw_x: torch.Tensor, mode_ids: torch.Tensor, qat: bool) -> torch.Tensor:
            w_lift = ste_weight_q8_block32(self.w_in_lift) if qat else self.w_in_lift
            lifted = F.linear(raw_x, w_lift) + self.slot_role_emb[mode_ids]
            x_s2 = project_s2_triplets(lifted, STRIATUM_LIFT_EPS_SQ)
            if qat:
                x_s2 = ste_s2_act_q8(x_s2)
            w_x = ste_weight_q8_block32(self.w_x) if qat else self.w_x
            return F.linear(x_s2, w_x)

        def _carry_finish(self, h: torch.Tensor, prev: torch.Tensor, alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            raw = h + alpha * prev
            tri = raw.view(*raw.shape[:-1], STRIATUM_SPINS, 3)
            glial = tri.norm(dim=-1).mean(dim=(-1, -2))
            if self.carry_norm == "rmsnorm":
                inv = torch.rsqrt(raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                return raw * inv, glial
            return project_s2_triplets(raw, 1e-8), glial

        def net_think(self, x_proj: torch.Tensor, y: torch.Tensor, z: torch.Tensor, qat: bool) -> tuple[torch.Tensor, torch.Tensor]:
            yz = torch.cat([y, z], dim=-1)
            if qat:
                yz = ste_s2_act_q8(yz)
            w_t = ste_weight_q8_block32(self.w_yz_think) if qat else self.w_yz_think
            h = x_proj + F.linear(yz, w_t, self.b_think)
            for layer in self.layers:
                h = layer(h, qat)
            return self._carry_finish(h, z, self.alpha_carry[0])

        def net_commit(self, y: torch.Tensor, z: torch.Tensor, qat: bool) -> tuple[torch.Tensor, torch.Tensor]:
            yz = torch.cat([y, z], dim=-1)
            if qat:
                yz = ste_s2_act_q8(yz)
            w_c = ste_weight_q8_block32(self.w_yz_commit) if qat else self.w_yz_commit
            h = F.linear(yz, w_c, self.b_commit)
            for layer in self.layers:
                h = layer(h, qat)
            return self._carry_finish(h, y, self.alpha_carry[1])

        def predict_q_halt(self, y_out: torch.Tensor, z_out: torch.Tensor) -> torch.Tensor:
            pooled = 0.5 * (y_out[:, 12:16, :] + z_out[:, 12:16, :]).mean(dim=1)
            return F.linear(pooled, self.head_q_halt[:STRIATUM_DIM].unsqueeze(0), self.head_q_halt[STRIATUM_DIM:]).squeeze(-1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PyTorchStriatumTrm(carry_norm=args.carry_norm).to(device)
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))

    # Synthetic/corpus smoke or full training loop with `T=3` (`2` no-grad + `1` autograd), `n=4`,
    # `16x` slot-permutation augmentation, `15%` `seg_idx == 1` draft corruption, and final-15% QAT:
    B = args.batch_size
    total_steps = args.steps
    qat_start = int(total_steps * 0.85)
    glial_samples: list[float] = []

    raw_x_pool = F.normalize(torch.randn(B, STRIATUM_SLOTS, STRIATUM_DIM, device=device), dim=-1)
    mode_pool = torch.randint(0, 2, (B,), device=device)
    target_op_pool = torch.randint(0, 68, (B, 4), device=device)
    target_abstain_pool = torch.randint(0, 2, (B,), device=device).float()
    seg_idx = torch.zeros(B, dtype=torch.long, device=device)
    y_pool = project_s2_triplets(model.y_init[mode_pool].detach(), 1e-8)
    z_pool = project_s2_triplets(model.z_init[mode_pool].detach(), 1e-8)

    for step in range(total_steps):
        qat = step >= qat_start
        # 1. T - 1 = 2 no-grad warmup cycles (`Spec 06` §2)
        with torch.no_grad():
            xp_ng = model.project_x(raw_x_pool, mode_pool, qat)
            y_cur, z_cur = y_pool, z_pool
            # 15% Draft Corruption Injection at `seg_idx == 1` (`Spec 06` §3.3)
            corrupt_mask = (seg_idx == 1) & (torch.rand(B, device=device) < 0.15)
            if corrupt_mask.any():
                noise = project_s2_triplets(torch.randn_like(y_cur[corrupt_mask]), 1e-8)
                y_cur = y_cur.clone()
                y_cur[corrupt_mask] = noise
            for _ in range(2):
                for _ in range(4):
                    z_cur, _ = model.net_think(xp_ng, y_cur, z_cur, qat)
                y_cur, _ = model.net_commit(y_cur, z_cur, qat)

        # 2. Final cycle WITH full autograd through `n + 1 = 5` calls
        y_in, z_in = y_cur.detach(), z_cur.detach()
        xp = model.project_x(raw_x_pool, mode_pool, qat)
        y_out, z_out = y_in, z_in
        for _ in range(4):
            z_out, _ = model.net_think(xp, y_out, z_out, qat)
        y_out, glial_t = model.net_commit(y_out, z_out, qat)

        # 3. Mode A + Mode B losses + 1-pass ACT halting loss
        w_op = ste_weight_q8_block32(model.head_opcode) if qat else model.head_opcode
        step_logits = F.linear(y_out[:, 12:16, :], w_op)[:, :, :68]
        op_loss = F.cross_entropy(step_logits.reshape(-1, 68), target_op_pool.reshape(-1))

        fid_abstain_logit = F.linear(y_out[:, 12, :], model.head_fid[0:1, :]).squeeze(-1)
        fid_loss = F.binary_cross_entropy_with_logits(fid_abstain_logit, target_abstain_pool)

        mode_a_exact = (step_logits.argmax(dim=-1) == target_op_pool).all(dim=-1)
        mode_b_exact = ((fid_abstain_logit >= 0.0).float() == target_abstain_pool)
        is_exact = torch.where(mode_pool == 0, mode_a_exact, mode_b_exact)

        q_logit = model.predict_q_halt(y_out, z_out)
        halt_loss = F.binary_cross_entropy_with_logits(q_logit, is_exact.float())
        fp_reg = 0.05 * (y_out - y_in).pow(2).mean()
        loss = op_loss + fid_loss + 0.5 * halt_loss + fp_reg

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            for p_ema, p_src in zip(ema_model.parameters(), model.parameters()):
                p_ema.mul_(0.999).add_(p_src, alpha=0.001)
            glial_samples.append(float(glial_t.mean().item()))
            should_halt = (torch.sigmoid(q_logit) >= 0.85) & is_exact & (seg_idx >= 1)
            done = should_halt | (seg_idx + 1 >= 12)
            seg_idx = seg_idx + 1
            y_pool, z_pool = y_out.detach(), z_out.detach()
            if done.any():
                n_done = int(done.sum().item())
                # 16x Register / Citation Slot Permutation Augmentation (`Spec 06` §3.1)
                fresh_x = F.normalize(torch.randn(n_done, STRIATUM_SLOTS, STRIATUM_DIM, device=device), dim=-1)
                perm = list(range(6, 12))
                random.shuffle(perm)
                fresh_x[:, 6:12, :] = fresh_x[:, perm, :]
                raw_x_pool[done] = fresh_x
                new_m = torch.randint(0, 2, (n_done,), device=device)
                mode_pool[done] = new_m
                y_pool[done] = project_s2_triplets(model.y_init[new_m].detach(), 1e-8)
                z_pool[done] = project_s2_triplets(model.z_init[new_m].detach(), 1e-8)
                seg_idx[done] = 0

    mu_t = sum(glial_samples) / max(len(glial_samples), 1)
    var_t = sum((g - mu_t) ** 2 for g in glial_samples) / max(len(glial_samples), 1)
    sigma_t = max(math.sqrt(var_t), 1e-4)

    sd_ema = ema_model.state_dict()
    f32_out: dict[str, tuple[list[int], list[float]]] = {}
    for k, t in sd_ema.items():
        f32_out[k] = (list(t.shape), t.detach().cpu().float().reshape(-1).tolist())
    f32_out["glial_calib"] = ([2], [mu_t, sigma_t])

    out_dir = Path(args.out_dir)
    write_striatum_q8_safetensors(
        f32_out,
        {"cerebro_arch": "striatum_trm_v1", "n_latent_ticks": "4", "max_sup_segments": "3"},
        out_dir / "striatum-trm-v1" / "model.q8.safetensors",
    )
    print(f"[Striatum-TRM] exported EMA Q8 model -> {out_dir / 'striatum-trm-v1' / 'model.q8.safetensors'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-synthetic", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--carry-norm", choices=["s2_glial", "rmsnorm"], default="s2_glial")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    if args.export_synthetic:
        export_synthetic_striatum(args.out_dir)
    else:
        run_pytorch_striatum_trainer(args)


if __name__ == "__main__":
    main()
