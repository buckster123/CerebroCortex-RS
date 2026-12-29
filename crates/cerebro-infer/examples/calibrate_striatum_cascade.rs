//! Empirical Segment-0/1/2 Halting & Selective Precision-Coverage Calibrator for `striatum-trm-v1`
//! (`CHARTER.md` `D21`, `MSG-006` §§1–2).
//!
//! Runs the installed `2.52 MiB` `~/.cache/cerebro-models/striatum-trm-v1/model.q8.safetensors`
//! across all `4,310` held-out trajectories in `/fast/striatum-foundry/eval_canvas.safetensors`
//! and prints:
//! 1. Per-segment (`seg = 0, 1, 2`) exact accuracy, `q_prob` quantiles, active-readout vs all-slot
//!    triplet squared distances (`mean` & `max`), and wall-clock `ms` per query.
//! 2. Selective confidence $C(y, z) = \sigma(q_{\text{halt}}) \cdot \sigma(\min \Delta\text{logit})$
//!    Precision-Coverage curves for Mode-A `DirectPlan` offload, Mode-B `<ABSTAIN>` short-circuit,
//!    and Mode-B `SupportFilter` citation recall preservation (`>= 97%` target precision).

use std::{path::PathBuf, time::Instant};

use cerebro_infer::{
    gemm_s2_q8_l16, norm3_sq, normalize_s2_flat_in_place, ordered_tool_arg_positions,
    ActiveRegisterMask, BrocaArgSlot, BrocaSafetyClass, MmapWeights, StriatumArgSource,
    StriatumConfig, StriatumMode, StriatumTrm, BROCA_NUM_TOOLS, BROCA_TOOL_NAMES, BROCA_TOOL_SPECS,
    STRIATUM_ACTIVE_SOURCES, STRIATUM_ARG_HEAD_ROWS, STRIATUM_ARG_POSITIONS,
    STRIATUM_ARG_SRC_STRIDE, STRIATUM_DIM, STRIATUM_OPCODE_HEAD_ROWS, STRIATUM_OPCODE_NOP,
    STRIATUM_SLOTS,
};
use half::f16;
use safetensors::SafeTensors;

const CANVAS_FLOATS: usize = STRIATUM_SLOTS * STRIATUM_DIM;

struct EvalDataset {
    n: usize,
    canvases: Vec<Vec<f32>>,
    reg_masks: Vec<u16>,
    mode_ids: Vec<u8>,
    verb_ids: Vec<u8>,
    span_cite_masks: Vec<u8>,
    target_opcodes: Vec<[u8; 4]>,
    target_arg_srcs: Vec<[[u8; 4]; 4]>,
    target_fid: Vec<[u8; 9]>,
}

fn load_eval_shard(path: &std::path::Path, null_span: &[f32]) -> EvalDataset {
    let bytes = std::fs::read(path).expect("read eval_canvas.safetensors");
    let st = SafeTensors::deserialize(&bytes).expect("valid safetensors");
    let x_t = st.tensor("x_canvas_fp16").unwrap();
    let n = x_t.shape()[0];
    let x_raw = x_t.data();
    let reg_raw = st.tensor("reg_masks").unwrap().data();
    let mode_ids = st.tensor("mode_ids").unwrap().data().to_vec();
    let verb_ids = st.tensor("verb_ids").unwrap().data().to_vec();
    let span_cite_masks = st.tensor("span_cite_mask").unwrap().data().to_vec();
    let op_raw = st.tensor("target_opcodes").unwrap().data();
    let arg_raw = st.tensor("target_arg_srcs").unwrap().data();
    let fid_raw = st.tensor("target_fid").unwrap().data();

    let mut reg_masks = Vec::with_capacity(n);
    for c in reg_raw.as_chunks::<2>().0 {
        reg_masks.push(u16::from_le_bytes(*c));
    }

    let mut canvases = Vec::with_capacity(n);
    let mut target_opcodes = Vec::with_capacity(n);
    let mut target_arg_srcs = Vec::with_capacity(n);
    let mut target_fid = Vec::with_capacity(n);

    for i in 0..n {
        let mut c_vec = vec![0.0f32; CANVAS_FLOATS];
        let row_bytes = &x_raw[i * CANVAS_FLOATS * 2..(i + 1) * CANVAS_FLOATS * 2];
        for (j, b2) in row_bytes.as_chunks::<2>().0.iter().enumerate() {
            c_vec[j] = f16::from_le_bytes(*b2).to_f32();
        }
        let sc_m = span_cite_masks[i];
        if mode_ids[i] == 0 {
            for s in 0..4 {
                if (sc_m & (1u8 << s)) == 0 {
                    c_vec[(1 + s) * STRIATUM_DIM..(2 + s) * STRIATUM_DIM]
                        .copy_from_slice(null_span);
                }
            }
        } else {
            for c in 0..8 {
                if (sc_m & (1u8 << c)) == 0 {
                    c_vec[(1 + c) * STRIATUM_DIM..(2 + c) * STRIATUM_DIM]
                        .copy_from_slice(null_span);
                }
            }
        }
        canvases.push(c_vec);

        let mut ops = [0u8; 4];
        ops.copy_from_slice(&op_raw[i * 4..(i + 1) * 4]);
        target_opcodes.push(ops);

        let mut args = [[255u8; 4]; 4];
        for (s, step_dst) in args.iter_mut().enumerate() {
            let base = i * 16 + s * 4;
            step_dst.copy_from_slice(&arg_raw[base..base + 4]);
        }
        target_arg_srcs.push(args);

        let mut fid = [255u8; 9];
        fid.copy_from_slice(&fid_raw[i * 9..(i + 1) * 9]);
        target_fid.push(fid);
    }

    EvalDataset {
        n,
        canvases,
        reg_masks,
        mode_ids,
        verb_ids,
        span_cite_masks,
        target_opcodes,
        target_arg_srcs,
        target_fid,
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn readout_dist_stats(a: &[f32], b: &[f32], mode_id: u8, cite_cap: usize) -> (f32, f32, f32) {
    let mut all_max = 0.0f32;
    for (ta, tb) in a.as_chunks::<3>().0.iter().zip(b.as_chunks::<3>().0.iter()) {
        let d = norm3_sq([ta[0] - tb[0], ta[1] - tb[1], ta[2] - tb[2]]);
        if d > all_max {
            all_max = d;
        }
    }

    let mut sum_ro = 0.0f32;
    let mut max_ro = 0.0f32;
    let mut count_ro = 0usize;
    for slot in 0..STRIATUM_SLOTS {
        let active = if mode_id == 0 {
            (12..16).contains(&slot)
        } else {
            slot == 12 || (slot >= 1 && slot <= cite_cap)
        };
        if !active {
            continue;
        }
        let sa = &a[slot * STRIATUM_DIM..(slot + 1) * STRIATUM_DIM];
        let sb = &b[slot * STRIATUM_DIM..(slot + 1) * STRIATUM_DIM];
        for (ta, tb) in sa
            .as_chunks::<3>()
            .0
            .iter()
            .zip(sb.as_chunks::<3>().0.iter())
        {
            let d = norm3_sq([ta[0] - tb[0], ta[1] - tb[1], ta[2] - tb[2]]);
            sum_ro += d;
            if d > max_ro {
                max_ro = d;
            }
            count_ro += 1;
        }
    }
    (sum_ro / (count_ro.max(1) as f32), max_ro, all_max)
}

fn op_allowed(verb_id: u8, op_idx: usize) -> bool {
    let min_v = match BROCA_TOOL_SPECS[op_idx].safety {
        BrocaSafetyClass::Read => 0,
        BrocaSafetyClass::Write => 1,
        BrocaSafetyClass::Guarded => 2,
    };
    min_v <= verb_id
}

fn op_produces_mem(op_idx: usize) -> bool {
    matches!(
        BROCA_TOOL_NAMES[op_idx],
        "remember"
            | "memory_store"
            | "session_save"
            | "store_intention"
            | "store_procedure"
            | "create_schema"
            | "recall"
            | "memory_search"
            | "session_recall"
            | "list_intentions"
    )
}

fn advance_regs(regs: &mut ActiveRegisterMask, op_idx: usize) {
    match BROCA_TOOL_NAMES[op_idx] {
        "remember" | "memory_store" | "session_save" | "store_intention" | "store_procedure"
        | "create_schema" => {
            regs.has_last_saved = true;
            if BROCA_TOOL_NAMES[op_idx] == "store_intention" {
                regs.intent_mask |= 1;
            }
        }
        "recall" | "memory_search" | "session_recall" => regs.recall_mask |= 1,
        "episode_start" => regs.has_active_episode = true,
        "episode_end" => regs.has_active_episode = false,
        "list_intentions" => regs.intent_mask |= 1,
        _ => {}
    }
}

/// Decode Mode A from `y`, returning `(is_exact_all, has_needs_prose, min_active_margin, verdict_hash, op0, num_steps)`.
#[allow(clippy::too_many_arguments)]
fn eval_mode_a_readout(
    y: &[f32],
    w_op: &cerebro_infer::Q8MatrixView<'_>,
    w_arg: &cerebro_infer::Q8MatrixView<'_>,
    verb_id: u8,
    reg_mask: u16,
    span_mask: u8,
    t_ops: &[u8; 4],
    t_args: &[[u8; 4]; 4],
) -> (bool, bool, f32, u64, u8, u8) {
    let mut step_s2 = y.to_vec();
    for s in 0..4 {
        let src = (12 + s) * STRIATUM_DIM;
        let dst = s * STRIATUM_DIM;
        step_s2.copy_within(src..src + STRIATUM_DIM, dst);
    }
    let mut op_logits = vec![0.0f32; STRIATUM_SLOTS * STRIATUM_OPCODE_HEAD_ROWS];
    let mut arg_logits = vec![0.0f32; STRIATUM_SLOTS * STRIATUM_ARG_HEAD_ROWS];
    gemm_s2_q8_l16(&step_s2, w_op, None, &mut op_logits);
    gemm_s2_q8_l16(&step_s2, w_arg, None, &mut arg_logits);

    let mut regs = ActiveRegisterMask {
        has_last_saved: (reg_mask & 1) != 0,
        has_active_episode: (reg_mask & 2) != 0,
        recall_mask: ((reg_mask >> 2) & 0xFF) as u8,
        intent_mask: ((reg_mask >> 10) & 0x0F) as u8,
    };

    let mut pred_ops = [STRIATUM_OPCODE_NOP as u8; 4];
    let mut pred_args = [[255u8; 4]; 4];
    let mut prior_ops: Vec<usize> = Vec::with_capacity(4);
    let mut min_margin = f32::INFINITY;
    let mut has_needs_prose = false;

    for step in 0..4 {
        let row =
            &op_logits[step * STRIATUM_OPCODE_HEAD_ROWS..(step + 1) * STRIATUM_OPCODE_HEAD_ROWS];
        let mut top1 = f32::NEG_INFINITY;
        let mut top2 = f32::NEG_INFINITY;
        let mut best_op = STRIATUM_OPCODE_NOP;

        let mut consider = |idx: usize, sc: f32| {
            if sc > top1 {
                top2 = top1;
                top1 = sc;
                best_op = idx;
            } else if sc > top2 {
                top2 = sc;
            }
        };
        if step > 0 {
            consider(STRIATUM_OPCODE_NOP, row[STRIATUM_OPCODE_NOP]);
        }
        for (op_idx, &sc) in row.iter().enumerate().take(BROCA_NUM_TOOLS) {
            if op_allowed(verb_id, op_idx) {
                consider(op_idx, sc);
            }
        }
        let m_op = (top1 - top2).max(0.0);
        if m_op < min_margin {
            min_margin = m_op;
        }
        if best_op == STRIATUM_OPCODE_NOP {
            break;
        }
        pred_ops[step] = best_op as u8;

        let positions = ordered_tool_arg_positions(best_op);
        let s_args =
            &arg_logits[step * STRIATUM_ARG_HEAD_ROWS..(step + 1) * STRIATUM_ARG_HEAD_ROWS];
        let any_span = (span_mask & 0x0F) != 0;

        for (p_idx, &(slot, is_req)) in positions.iter().take(STRIATUM_ARG_POSITIONS).enumerate() {
            let p_row =
                &s_args[p_idx * STRIATUM_ARG_SRC_STRIDE..(p_idx + 1) * STRIATUM_ARG_SRC_STRIDE];
            let mut allow = [false; STRIATUM_ACTIVE_SOURCES];
            if !is_req {
                allow[38] = true;
            }
            match slot {
                BrocaArgSlot::MemoryType => allow[18..24].fill(true),
                BrocaArgSlot::LinkType => allow[24..33].fill(true),
                BrocaArgSlot::Visibility => allow[33..36].fill(true),
                BrocaArgSlot::Success => allow[36..38].fill(true),
                BrocaArgSlot::Query
                | BrocaArgSlot::Content
                | BrocaArgSlot::Title
                | BrocaArgSlot::Tag
                | BrocaArgSlot::FilePath
                | BrocaArgSlot::Salience
                | BrocaArgSlot::MaxLlmCalls
                | BrocaArgSlot::Limit => {
                    for (k, allow_k) in allow.iter_mut().enumerate().take(4) {
                        if (span_mask & (1u8 << k)) != 0 {
                            *allow_k = true;
                        }
                    }
                    if !any_span
                        && matches!(
                            slot,
                            BrocaArgSlot::Query | BrocaArgSlot::Content | BrocaArgSlot::Title
                        )
                    {
                        allow[0] = true;
                    }
                    allow[42] = true;
                }
                BrocaArgSlot::Src | BrocaArgSlot::Dst | BrocaArgSlot::MemoryId => {
                    if regs.has_last_saved {
                        allow[4] = true;
                    }
                    for k in 0..8 {
                        if (regs.recall_mask & (1u8 << k)) != 0 {
                            allow[5 + k] = true;
                        }
                    }
                    for k in 0..4 {
                        if (regs.intent_mask & (1u8 << k)) != 0 {
                            allow[14 + k] = true;
                        }
                    }
                    for (j, &po) in prior_ops.iter().enumerate().take(3) {
                        if op_produces_mem(po) {
                            allow[39 + j] = true;
                        }
                    }
                    allow[42] = true;
                }
                BrocaArgSlot::EpisodeId => {
                    if regs.has_active_episode {
                        allow[13] = true;
                    }
                    for (j, &po) in prior_ops.iter().enumerate().take(3) {
                        if BROCA_TOOL_NAMES[po] == "episode_start" {
                            allow[39 + j] = true;
                        }
                    }
                    allow[42] = true;
                }
            }

            let mut a_top1 = f32::NEG_INFINITY;
            let mut a_top2 = f32::NEG_INFINITY;
            let mut best_s = 42usize;
            let mut valid_cnt = 0usize;
            for (s_idx, &ok) in allow.iter().enumerate() {
                if !ok {
                    continue;
                }
                valid_cnt += 1;
                let sc = p_row[s_idx];
                if sc > a_top1 {
                    a_top2 = a_top1;
                    a_top1 = sc;
                    best_s = s_idx;
                } else if sc > a_top2 {
                    a_top2 = sc;
                }
            }
            if valid_cnt >= 2 {
                let m_a = (a_top1 - a_top2).max(0.0);
                if m_a < min_margin {
                    min_margin = m_a;
                }
            }
            if best_s == StriatumArgSource::NeedsBrocaProse.index() {
                has_needs_prose = true;
            }
            pred_args[step][p_idx] = best_s as u8;
        }
        prior_ops.push(best_op);
        advance_regs(&mut regs, best_op);
    }

    let ops_ok = pred_ops == *t_ops;
    let mut args_ok = true;
    let mut v_hash = 0xcbf2_9ce4_8422_2325u64;
    let mut n_steps = 0u8;
    for s in 0..4 {
        if pred_ops[s] != STRIATUM_OPCODE_NOP as u8 {
            n_steps += 1;
        }
        v_hash = (v_hash ^ u64::from(pred_ops[s])).wrapping_mul(0x0100_0000_01b3);
        for p in 0..4 {
            v_hash = (v_hash ^ u64::from(pred_args[s][p])).wrapping_mul(0x0100_0000_01b3);
            if t_args[s][p] != 255 && pred_args[s][p] != t_args[s][p] {
                args_ok = false;
            }
        }
    }
    (
        ops_ok && args_ok,
        has_needs_prose,
        min_margin,
        v_hash,
        pred_ops[0],
        n_steps.max(1),
    )
}

/// Decode Mode B from `y`, returning `(is_exact, pred_abstain, cite_recall_ok, keep_ratio, verdict_hash, abstain_margin, min_cite_margin)`.
fn eval_mode_b_readout(
    y: &[f32],
    head_fid: &[f32],
    head_fid_bias: &[f32],
    cite_cap: usize,
    t_fid: &[u8; 9],
) -> (bool, bool, bool, f32, u64, f32, f32) {
    let slot12 = &y[12 * STRIATUM_DIM..13 * STRIATUM_DIM];
    let mut abs_l = head_fid_bias[0];
    for d in 0..STRIATUM_DIM {
        abs_l += head_fid[d] * slot12[d];
    }
    let pred_abs = abs_l >= 0.0;
    let tgt_abs = t_fid[0] == 1;
    let abs_margin = abs_l.abs(); // binary logit distance from 0 decision boundary (= top1 - top2)

    let w_sup = &head_fid[STRIATUM_DIM..2 * STRIATUM_DIM];
    let b_sup = head_fid_bias[1];
    let mut sup_mask = [false; 8];
    let mut best_c = 0usize;
    let mut best_l = f32::NEG_INFINITY;
    let mut any_pos = false;
    let mut min_c_margin = f32::INFINITY;

    for (c, sup_dst) in sup_mask.iter_mut().enumerate().take(cite_cap) {
        let sc = &y[(1 + c) * STRIATUM_DIM..(2 + c) * STRIATUM_DIM];
        let mut l = b_sup;
        for d in 0..STRIATUM_DIM {
            l += w_sup[d] * sc[d];
        }
        let cm = l.abs();
        if cm < min_c_margin {
            min_c_margin = cm;
        }
        if l > best_l {
            best_l = l;
            best_c = c;
        }
        if l >= 0.0 {
            *sup_dst = true;
            any_pos = true;
        }
    }
    if !any_pos && cite_cap > 0 {
        sup_mask[best_c] = true;
    }

    let mut cites_exact = true;
    let mut cites_recall_100 = true;
    let mut kept = 0usize;
    let mut v_hash = 0xcbf2_9ce4_8422_2325u64 ^ u64::from(pred_abs);
    for (c, &pred_s) in sup_mask.iter().enumerate().take(cite_cap) {
        if pred_s {
            kept += 1;
        }
        v_hash = (v_hash ^ u64::from(pred_s)).wrapping_mul(0x0100_0000_01b3);
        if t_fid[1 + c] != 255 {
            let want = t_fid[1 + c] == 1;
            if pred_s != want {
                cites_exact = false;
            }
            if want && !pred_s {
                cites_recall_100 = false;
            }
        }
    }
    let exact = (pred_abs == tgt_abs) && (tgt_abs || cites_exact);
    let recall_ok = !pred_abs && (tgt_abs || cites_recall_100);
    let keep_ratio = if cite_cap > 0 {
        (kept as f32) / (cite_cap as f32)
    } else {
        1.0
    };
    (
        exact,
        pred_abs,
        recall_ok,
        keep_ratio,
        v_hash,
        abs_margin,
        if min_c_margin.is_finite() {
            min_c_margin
        } else {
            abs_margin
        },
    )
}

fn quantile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f32) * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    let model_path =
        PathBuf::from(&home).join(".cache/cerebro-models/striatum-trm-v1/model.q8.safetensors");
    let eval_path = PathBuf::from("/fast/striatum-foundry/eval_canvas.safetensors");

    let mmap = MmapWeights::open(&model_path).expect("open striatum-trm-v1");
    let cfg = StriatumConfig::from_weights_metadata(&mmap).unwrap();
    let trm = StriatumTrm::new(mmap, cfg).expect("init StriatumTrm");
    let mmap_ro = MmapWeights::open(&model_path).unwrap();
    let w_op = mmap_ro.q8_matrix("head_opcode").unwrap();
    let w_arg = mmap_ro.q8_matrix("head_arg_src").unwrap();
    let head_fid = mmap_ro
        .load_f32_tensor(&["head_fid"], &[4, STRIATUM_DIM])
        .unwrap();
    let head_fid_bias = if mmap_ro.contains("head_fid_bias") {
        mmap_ro.load_f32_tensor(&["head_fid_bias"], &[4]).unwrap()
    } else {
        vec![0.0; 4]
    };
    let head_q_halt = mmap_ro
        .load_f32_tensor(&["head_q_halt"], &[STRIATUM_DIM + 1])
        .unwrap();
    let y_init_raw = mmap_ro
        .load_f32_tensor(&["y_init"], &[2, STRIATUM_SLOTS, STRIATUM_DIM])
        .unwrap();
    let z_init_raw = mmap_ro
        .load_f32_tensor(&["z_init"], &[2, STRIATUM_SLOTS, STRIATUM_DIM])
        .unwrap();
    let mut y_init = [
        y_init_raw[..CANVAS_FLOATS].to_vec(),
        y_init_raw[CANVAS_FLOATS..].to_vec(),
    ];
    let mut z_init = [
        z_init_raw[..CANVAS_FLOATS].to_vec(),
        z_init_raw[CANVAS_FLOATS..].to_vec(),
    ];
    for m in 0..2 {
        normalize_s2_flat_in_place(&mut y_init[m], 1e-8);
        normalize_s2_flat_in_place(&mut z_init[m], 1e-8);
    }

    let ds = load_eval_shard(&eval_path, trm.null_span());
    println!("[Calibrate] loaded {} eval trajectories", ds.n);

    // Measure per-segment metrics across all 4,310 rows
    let mut seg_exact_a = [0usize; 3];
    let mut seg_exact_b = [0usize; 3];
    let mut count_a = 0usize;
    let mut count_b = 0usize;
    let mut q_probs = [Vec::new(), Vec::new(), Vec::new()];
    let mut ro_means = [Vec::new(), Vec::new(), Vec::new()];
    let mut ro_maxs = [Vec::new(), Vec::new(), Vec::new()];
    let mut all_maxs = [Vec::new(), Vec::new(), Vec::new()];
    let mut margins_a = [Vec::new(), Vec::new(), Vec::new()];
    let mut margins_b_abs = [Vec::new(), Vec::new(), Vec::new()];

    // Store per-row per-segment records for halting & cascade simulation
    #[derive(Clone, Copy)]
    struct SegObs {
        q_prob: f32,
        ro_mean: f32,
        margin: f32,
        exact: bool,
        needs_prose: bool,
        pred_abstain: bool,
        tgt_abstain: bool,
        cite_recall_100: bool,
        cite_keep_ratio: f32,
        verdict_hash: u64,
        wernicke_op_agree: bool,
        num_pred_steps: u8,
    }
    let mut all_obs: Vec<(u8, [SegObs; 3])> = Vec::with_capacity(ds.n);

    let mut x_s2 = vec![0.0f32; CANVAS_FLOATS];
    let mut x_proj = vec![0.0f32; CANVAS_FLOATS];
    let mut y = vec![0.0f32; CANVAS_FLOATS];
    let mut y_next = vec![0.0f32; CANVAS_FLOATS];
    let mut z = vec![0.0f32; CANVAS_FLOATS];
    let mut z_next = vec![0.0f32; CANVAS_FLOATS];

    let t_run = Instant::now();
    for i in 0..ds.n {
        let m = ds.mode_ids[i];
        let mode = if m == 0 {
            count_a += 1;
            StriatumMode::Plan
        } else {
            count_b += 1;
            StriatumMode::FidGate
        };
        let cite_cap = (0..8)
            .filter(|&c| (ds.span_cite_masks[i] & (1u8 << c)) != 0)
            .count();

        trm.lift_and_project_x(mode, &ds.canvases[i], &mut x_s2, &mut x_proj);
        y.copy_from_slice(&y_init[m as usize]);
        z.copy_from_slice(&z_init[m as usize]);

        let mut row_segs = [SegObs {
            q_prob: 0.0,
            ro_mean: 0.0,
            margin: 0.0,
            exact: false,
            needs_prose: false,
            pred_abstain: false,
            tgt_abstain: false,
            cite_recall_100: false,
            cite_keep_ratio: 1.0,
            verdict_hash: 0,
            wernicke_op_agree: false,
            num_pred_steps: 1,
        }; 3];

        // Find Wernicke top-1 tool opcode from `Slot 12 [0..67]`
        let w_slot12 = &ds.canvases[i][12 * STRIATUM_DIM..12 * STRIATUM_DIM + BROCA_NUM_TOOLS];
        let mut w_top1_op = 0usize;
        let mut w_top1_sc = f32::NEG_INFINITY;
        for (oid, &wsc) in w_slot12.iter().enumerate() {
            if op_allowed(ds.verb_ids[i], oid) && wsc > w_top1_sc {
                w_top1_sc = wsc;
                w_top1_op = oid;
            }
        }

        for seg in 0..3 {
            for _ in 0..4 {
                trm.trm_net_think(&x_proj, &y, &z, &mut z_next);
                z.copy_from_slice(&z_next);
            }
            trm.trm_net_commit(&y, &z, &mut y_next);

            let (ro_mean, ro_max, all_max) = readout_dist_stats(&y_next, &y, m, cite_cap);
            let mut q_logit = head_q_halt[STRIATUM_DIM];
            for d in 0..STRIATUM_DIM {
                let mut s = 0.0f32;
                for slot in 12..16 {
                    s += y_next[slot * STRIATUM_DIM + d] + z[slot * STRIATUM_DIM + d];
                }
                q_logit += head_q_halt[d] * (0.125 * s);
            }
            let qp = sigmoid(q_logit);
            y.copy_from_slice(&y_next);

            q_probs[seg].push(qp);
            ro_means[seg].push(ro_mean);
            ro_maxs[seg].push(ro_max);
            all_maxs[seg].push(all_max);

            if m == 0 {
                let (ex, np, marg, v_hash, p_op0, n_steps) = eval_mode_a_readout(
                    &y,
                    &w_op,
                    &w_arg,
                    ds.verb_ids[i],
                    ds.reg_masks[i],
                    ds.span_cite_masks[i],
                    &ds.target_opcodes[i],
                    &ds.target_arg_srcs[i],
                );
                if ex {
                    seg_exact_a[seg] += 1;
                }
                margins_a[seg].push(marg);
                row_segs[seg] = SegObs {
                    q_prob: qp,
                    ro_mean,
                    margin: marg,
                    exact: ex,
                    needs_prose: np,
                    pred_abstain: false,
                    tgt_abstain: false,
                    cite_recall_100: false,
                    cite_keep_ratio: 1.0,
                    verdict_hash: v_hash,
                    wernicke_op_agree: (p_op0 as usize) == w_top1_op,
                    num_pred_steps: n_steps,
                };
            } else {
                let (ex, p_abs, rec_ok, keep_rat, v_hash, abs_m, min_cm) =
                    eval_mode_b_readout(&y, &head_fid, &head_fid_bias, cite_cap, &ds.target_fid[i]);
                if ex {
                    seg_exact_b[seg] += 1;
                }
                margins_b_abs[seg].push(abs_m);
                let eff_m = if p_abs { abs_m } else { abs_m.min(min_cm) };
                row_segs[seg] = SegObs {
                    q_prob: qp,
                    ro_mean,
                    margin: eff_m,
                    exact: ex,
                    needs_prose: false,
                    pred_abstain: p_abs,
                    tgt_abstain: ds.target_fid[i][0] == 1,
                    cite_recall_100: rec_ok,
                    cite_keep_ratio: keep_rat,
                    verdict_hash: v_hash,
                    wernicke_op_agree: false,
                    num_pred_steps: 1,
                };
            }
        }
        all_obs.push((m, row_segs));
    }
    let total_3seg_ms = t_run.elapsed().as_secs_f64() * 1000.0;
    let ms_per_query_3seg = total_3seg_ms / (ds.n as f64);

    println!(
        "\n=== 1. Per-Segment Telemetry (3-seg avg = {:.2} ms/query -> ~{:.2} ms/segment) ===",
        ms_per_query_3seg,
        ms_per_query_3seg / 3.0
    );
    for seg in 0..3 {
        q_probs[seg].sort_by(|a, b| a.partial_cmp(b).unwrap());
        ro_means[seg].sort_by(|a, b| a.partial_cmp(b).unwrap());
        ro_maxs[seg].sort_by(|a, b| a.partial_cmp(b).unwrap());
        all_maxs[seg].sort_by(|a, b| a.partial_cmp(b).unwrap());
        margins_a[seg].sort_by(|a, b| a.partial_cmp(b).unwrap());
        let acc_a = (seg_exact_a[seg] as f64) / (count_a as f64);
        let acc_b = (seg_exact_b[seg] as f64) / (count_b as f64);
        let acc_all = ((seg_exact_a[seg] + seg_exact_b[seg]) as f64) / (ds.n as f64);
        println!(
            "  Seg {seg}: combined={:.4} (ModeA={:.4}, ModeB={:.4}) | q_prob p50={:.3} p75={:.3} p90={:.3} | ro_mean_dist2 p50={:.5} p75={:.5} | ro_max_dist2 p50={:.4} vs all_max p50={:.4} | margA p50={:.2}",
            acc_all,
            acc_a,
            acc_b,
            quantile(&q_probs[seg], 0.50),
            quantile(&q_probs[seg], 0.75),
            quantile(&q_probs[seg], 0.90),
            quantile(&ro_means[seg], 0.50),
            quantile(&ro_means[seg], 0.75),
            quantile(&ro_maxs[seg], 0.50),
            quantile(&all_maxs[seg], 0.50),
            quantile(&margins_a[seg], 0.50),
        );
    }

    // Sweep candidate halting policies (`MSG-006` §1: `seg0` Reflex + `seg1` Readout-FP / Verdict-Settled)
    println!(
        "\n=== 2. Candidate Early-Halting Policies (`seg0` Reflex + `seg1` Readout-Settled) ==="
    );
    for &(q0_th, m0_th, q1_th, ro_mean_th) in &[
        (0.95f32, 3.0f32, 0.88f32, 0.35f32),
        (0.93, 2.5, 0.85, 0.45),
        (0.90, 2.2, 0.85, 0.55),
        (0.88, 2.0, 0.82, 0.65),
        (0.85, 1.8, 0.80, 0.80),
    ] {
        let mut tot_segs = 0usize;
        let mut tot_ex = 0usize;
        let mut s_hist = [0usize; 3];
        for &(_m, ref s_arr) in &all_obs {
            let chosen = if s_arr[0].q_prob >= q0_th && s_arr[0].margin >= m0_th {
                0
            } else if s_arr[1].q_prob >= q1_th
                && (s_arr[1].ro_mean < ro_mean_th || s_arr[1].verdict_hash == s_arr[0].verdict_hash)
            {
                1
            } else {
                2
            };
            s_hist[chosen] += 1;
            tot_segs += chosen + 1;
            if s_arr[chosen].exact {
                tot_ex += 1;
            }
        }
        let mean_s = (tot_segs as f64) / (ds.n as f64);
        let est_ms = mean_s * (ms_per_query_3seg / 3.0);
        println!(
            "  Policy(q0>={q0_th:.2}, m0>={m0_th:.1}, q1>={q1_th:.2}, ro_mean<{ro_mean_th:.2}|verdict_eq) -> acc={:.4} | mean_segs={:.2} (~{:.2} ms) | exit=[s1:{}, s2:{}, s3:{}]",
            (tot_ex as f64) / (ds.n as f64),
            mean_s,
            est_ms,
            s_hist[0],
            s_hist[1],
            s_hist[2],
        );
    }

    // 3. Temperature-Scaled Selective Precision-Coverage Curve (`C_0.25(y, z) = q_prob * sigmoid(0.25 * margin)`)
    println!("\n=== 3. Mode-A `DirectPlan` Selective Precision-Coverage (`C_0.25 = q_prob * sigmoid(0.25 * margin)`) ===");
    let total_direct_eligible = all_obs
        .iter()
        .filter(|&&(m, ref s)| m == 0 && !s[2].needs_prose)
        .count();
    println!(
        "  (Mode-A rows={count_a}, DirectPlan-eligible (!needs_prose at seg2)={total_direct_eligible})"
    );
    for &(tau_c, req_wernicke) in &[
        (0.75f32, false),
        (0.82, false),
        (0.86, false),
        (0.90, false),
        (0.92, false),
        (0.94, false),
        (0.95, false),
        (0.96, false),
        (0.85, true),
        (0.90, true),
        (0.92, true),
        (0.94, true),
        (0.95, true),
    ] {
        let mut accepted = 0usize;
        let mut correct = 0usize;
        for &(m, ref s) in &all_obs {
            if m != 0 || s[2].needs_prose {
                continue;
            }
            if req_wernicke && s[2].num_pred_steps == 1 && !s[2].wernicke_op_agree {
                continue;
            }
            let conf = s[2].q_prob * sigmoid(0.25 * s[2].margin);
            if conf >= tau_c {
                accepted += 1;
                if s[2].exact {
                    correct += 1;
                }
            }
        }
        let prec = if accepted > 0 {
            (correct as f64) / (accepted as f64)
        } else {
            1.0
        };
        let cov_all_a = (accepted as f64) / (count_a as f64);
        let cov_elig = (accepted as f64) / (total_direct_eligible.max(1) as f64);
        println!(
            "  tau_C0.25 >= {tau_c:.2} (w_agree={req_wernicke:5}) -> precision = {:6.2}% ({correct:4}/{accepted:4}) | Mode-A offload = {:5.1}% ({:5.1}% eligible)",
            prec * 100.0,
            cov_all_a * 100.0,
            cov_elig * 100.0,
        );
    }

    println!("\n=== 4. Mode-B `<ABSTAIN>` & `SupportFilter` Citation-Recall Calibration ===");
    let total_true_abstain = all_obs
        .iter()
        .filter(|&&(m, ref s)| m == 1 && s[2].tgt_abstain)
        .count();
    for &tau_abs in &[0.62f32, 0.75, 0.85, 0.90, 0.93, 0.95, 0.97, 0.985] {
        let mut fired = 0usize;
        let mut true_pos = 0usize;
        for &(m, ref s) in &all_obs {
            if m != 1 || !s[2].pred_abstain {
                continue;
            }
            let conf = s[2].q_prob * sigmoid(s[2].margin);
            if conf >= tau_abs {
                fired += 1;
                if s[2].tgt_abstain {
                    true_pos += 1;
                }
            }
        }
        let prec = if fired > 0 {
            (true_pos as f64) / (fired as f64)
        } else {
            1.0
        };
        let recall_abs = (true_pos as f64) / (total_true_abstain.max(1) as f64);
        println!(
            "  tau_C_abstain >= {tau_abs:.2} -> abstain_precision = {:6.2}% ({true_pos:3}/{fired:3}) | short-circuit recall = {:5.1}%",
            prec * 100.0,
            recall_abs * 100.0,
        );
    }

    // SupportFilter citation recall preservation on answerable Mode-B rows (`!tgt_abstain`)
    let answerable_b: Vec<&SegObs> = all_obs
        .iter()
        .filter(|&&(m, ref s)| m == 1 && !s[2].tgt_abstain)
        .map(|(_, s)| &s[2])
        .collect();
    for &tau_sup in &[0.40f32, 0.55, 0.65, 0.72, 0.78, 0.82] {
        let mut filtered_cnt = 0usize;
        let mut recall_ok_cnt = 0usize;
        let mut keep_sum = 0.0f64;
        for obs in &answerable_b {
            let conf = obs.q_prob * sigmoid(obs.margin);
            if !obs.pred_abstain && conf >= tau_sup {
                filtered_cnt += 1;
                if obs.cite_recall_100 {
                    recall_ok_cnt += 1;
                }
                keep_sum += obs.cite_keep_ratio as f64;
            } else {
                // Escalated to full unfiltered Broca (`100%` citation recall!)
                recall_ok_cnt += 1;
                keep_sum += 1.0;
            }
        }
        println!(
            "  SupportFilter tau_C >= {tau_sup:.2} -> 100%-cite-recall = {:6.2}% | filter_active = {:5.1}% | effective Cross-KV cites = {:5.1}%",
            (recall_ok_cnt as f64 / answerable_b.len().max(1) as f64) * 100.0,
            (filtered_cnt as f64 / answerable_b.len().max(1) as f64) * 100.0,
            (keep_sum / answerable_b.len().max(1) as f64) * 100.0,
        );
    }

    // 5. Benchmark live single-thread latency of `StriatumTrm` and `MtsSpinorEncoder`
    let mts_path =
        PathBuf::from(&home).join(".cache/cerebro-models/mts-spinor-v1/model.q8.safetensors");
    if mts_path.is_file() {
        let mmap_m = MmapWeights::open(&mts_path).unwrap();
        let cfg_m = cerebro_infer::MtsSpinorConfig::from_weights_metadata(&mmap_m).unwrap();
        let enc_m = cerebro_infer::MtsSpinorEncoder::new(mmap_m, cfg_m).unwrap();
        let mut st_m = cerebro_infer::MtsSpinorState::new();
        let vals = [12.5f32; cerebro_infer::MTS_SPINOR_F_MAX];
        let mut pres = [false; cerebro_infer::MTS_SPINOR_F_MAX];
        pres[..16].fill(true);
        for _ in 0..16 {
            let _ = enc_m.tick_somatic(&mut st_m, &vals, &pres);
        }
        let t_m = Instant::now();
        let iters = 2_000usize;
        for _ in 0..iters {
            let _ = std::hint::black_box(enc_m.tick_somatic(&mut st_m, &vals, &pres));
        }
        let us_per_tick = (t_m.elapsed().as_secs_f64() * 1e6) / (iters as f64);
        println!(
            "\n=== 5. `mts-spinor-v1` Bare-Metal Somatic Tick Benchmark ({:?}) ===",
            cerebro_infer::active_simd_backend()
        );
        println!("  16-channel K=4 BAOAB + 6-head Householder + 5-tap DMI: {us_per_tick:.2} us/tick ({:.0} ticks/sec)", 1e6 / us_per_tick);
    }
}
