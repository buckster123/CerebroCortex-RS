//! End-to-End `Wernicke-1.5M -> Striatum-TRM (2.52 MiB) -> Broca-32M` Selective Cascade &
//! `mts-spinor-v1` (`518.9 KiB`) Bare-Metal Benchmark (`CHARTER.md` `D21`, `MSG-006` §§1–3).
//!
//! Verifies on live production `.q8.safetensors` weights:
//! 1. Live `StriatumTrm::plan_mode_a` & `fid_gate_mode_b` latency, `segments_used` `[1, 2, 3]`
//!    distribution, and `>= 97%` selective offload precision across all `4,310` held-out
//!    trajectories in `/fast/striatum-foundry/eval_canvas.safetensors`.
//! 2. End-to-end `BGE-small + Wernicke -> Broca-32M` (`CEREBRO_STRIATUM_TRM=false`) vs
//!    `BGE-small + Wernicke -> Striatum-TRM -> Broca-32M` (`CEREBRO_STRIATUM_TRM=true`) across
//!    `300` real `phase2_eval.jsonl` trajectories (`mean_ms`, `p50_ms`, `% offloaded`, and
//!    `PlanFsm` ground-truth exact accuracy comparing baseline vs cascade).
//! 3. `mts-spinor-v1` `16`-channel `K = 4` `BAOAB` + 6-head Householder + 5-tap DMI `µs/tick`.

use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    time::Instant,
};

use cerebro_infer::{
    parse_plan_tokens, pool_span_boundary_reinforced, ActiveRegisterMask, BgeSmallEncoder,
    BrocaConfig, BrocaFidDecoder, BrocaSegmentKind, BrocaVerbProfile, FidSegment, MmapWeights,
    MtsSpinorConfig, MtsSpinorEncoder, MtsSpinorState, ParsedBrocaOp, StriatumCommitPolicy,
    StriatumConfig, StriatumFidOutcome, StriatumPlanOutcome, StriatumTerminationReason,
    StriatumTrm, MTS_SPINOR_F_MAX, STRIATUM_DIM, STRIATUM_SLOTS,
};
use half::f16;
use safetensors::SafeTensors;
use serde_json::Value;

const CANVAS_FLOATS: usize = STRIATUM_SLOTS * STRIATUM_DIM;

fn default_cache_root() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".cache/cerebro-models")
}

fn quantile_f64(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn normalize_str(s: &str) -> String {
    s.trim()
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '.' | ',' | ';' | ':'))
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn plans_match_ground_truth(pred: &[ParsedBrocaOp], gt: &[ParsedBrocaOp]) -> bool {
    if pred.len() != gt.len() {
        return false;
    }
    // Track which steps in `gt` produced save/recall/episode IDs so `$STEP_OUT_j` in `Striatum`
    // matches `<REG:$LAST_SAVED>` / `<REG:$RECALL_0>` / `<REG:$ACTIVE_EPISODE>` in `gt` (`PlanFsm` tokens)!
    let mut last_save_step: Option<usize> = None;
    let mut last_recall_step: Option<usize> = None;
    let mut last_ep_step: Option<usize> = None;

    for (s_idx, (p, g)) in pred.iter().zip(gt.iter()).enumerate() {
        if p.op_idx != g.op_idx {
            return false;
        }
        let Some(p_obj) = p.args.as_object() else {
            return false;
        };
        let Some(g_obj) = g.args.as_object() else {
            return false;
        };
        if p_obj.len() != g_obj.len() {
            return false;
        }
        for (k, g_val) in g_obj {
            let Some(p_val) = p_obj.get(k) else {
                return false;
            };
            let ok = match (p_val.as_str(), g_val.as_str()) {
                (Some(ps), Some(gs)) => {
                    ps == gs
                        || normalize_str(ps) == normalize_str(gs)
                        || (gs == "$LAST_SAVED"
                            && last_save_step.is_some_and(|j| ps == format!("$STEP_OUT_{j}")))
                        || (gs == "$RECALL_0"
                            && last_recall_step.is_some_and(|j| ps == format!("$STEP_OUT_{j}")))
                        || (gs == "$ACTIVE_EPISODE"
                            && last_ep_step.is_some_and(|j| ps == format!("$STEP_OUT_{j}")))
                }
                _ => p_val == g_val,
            };
            if !ok {
                return false;
            }
        }

        match g.tool {
            "remember" | "memory_store" | "session_save" | "store_intention"
            | "store_procedure" | "create_schema" => last_save_step = Some(s_idx),
            "recall" | "memory_search" | "session_recall" => last_recall_step = Some(s_idx),
            "episode_start" => last_ep_step = Some(s_idx),
            _ => {}
        }
    }
    true
}

fn bench_striatum_on_eval_shard(label: &str, trm: &StriatumTrm, eval_path: &Path) {
    let bytes = std::fs::read(eval_path).expect("read eval_canvas.safetensors");
    let st = SafeTensors::deserialize(&bytes).expect("valid safetensors");
    let x_t = st.tensor("x_canvas_fp16").unwrap();
    let n = x_t.shape()[0];
    let x_raw = x_t.data();
    let reg_raw = st.tensor("reg_masks").unwrap().data();
    let mode_ids = st.tensor("mode_ids").unwrap().data();
    let verb_ids = st.tensor("verb_ids").unwrap().data();
    let sc_masks = st.tensor("span_cite_mask").unwrap().data();
    let op_raw = st.tensor("target_opcodes").unwrap().data();
    let arg_raw = st.tensor("target_arg_srcs").unwrap().data();
    let fid_raw = st.tensor("target_fid").unwrap().data();

    let mut seg_hist = [0usize; 4];
    let mut term_counts = [0usize; 5]; // [Seg0, FixedPoint, DiscreteVerdict, ProseBailout, BudgetExhausted]
    let mut seg3_converged = 0usize;
    let mut seg3_exhausted = 0usize;
    let mut lat_ms_all = Vec::with_capacity(n);
    let mut lat_ms_direct = Vec::new();
    let mut lat_ms_prose = Vec::new();
    let mut prose_seg_sum = 0usize;
    let mut mode_a_total = 0usize;
    let mut mode_a_direct = 0usize;
    let mut mode_a_direct_exact = 0usize;
    let mut mode_a_escalated = 0usize;
    let mut mode_a_multistep_total = 0usize;
    let mut mode_a_multistep_direct = 0usize;
    let mut mode_a_multistep_exact = 0usize;
    let mut mode_a_dag_reg_total = 0usize;
    let mut mode_a_dag_reg_direct = 0usize;
    let mut mode_a_dag_reg_exact = 0usize;
    let mut mode_b_total = 0usize;
    let mut mode_b_escalated = 0usize;
    let mut mode_b_pruned_filter = 0usize;
    let mut mode_b_abstain_fired = 0usize;
    let mut mode_b_abstain_tp = 0usize;
    let mut mode_b_ans_total = 0usize;
    let mut mode_b_ans_recall_100 = 0usize;

    let dummy_spans = [Some("span0"), Some("span1"), Some("span2"), Some("span3")];
    let record_term = |term: StriatumTerminationReason,
                       segs: usize,
                       counts: &mut [usize; 5],
                       s3_conv: &mut usize,
                       s3_exh: &mut usize| {
        match term {
            StriatumTerminationReason::ConvergedSeg0 => counts[0] += 1,
            StriatumTerminationReason::ConvergedFixedPoint => {
                counts[1] += 1;
                if segs == 3 {
                    *s3_conv += 1;
                }
            }
            StriatumTerminationReason::DiscreteVerdictStable => counts[2] += 1,
            StriatumTerminationReason::ProseFastBailout => counts[3] += 1,
            StriatumTerminationReason::BudgetExhausted => {
                counts[4] += 1;
                if segs == 3 {
                    *s3_exh += 1;
                }
            }
        }
    };

    for i in 0..n {
        let mut canvas = vec![0.0f32; CANVAS_FLOATS];
        let row_b = &x_raw[i * CANVAS_FLOATS * 2..(i + 1) * CANVAS_FLOATS * 2];
        for (j, b2) in row_b.as_chunks::<2>().0.iter().enumerate() {
            canvas[j] = f16::from_le_bytes(*b2).to_f32();
        }
        let sc_m = sc_masks[i];
        if mode_ids[i] == 0 {
            mode_a_total += 1;
            let active_gt_steps = (0..4).filter(|&s| op_raw[4 * i + s] < 67).count();
            let gt_args = &arg_raw[i * 16..(i + 1) * 16];
            let is_multistep = active_gt_steps >= 2;
            let has_dag_or_reg_binding = gt_args
                .iter()
                .any(|&src| (4..=17).contains(&src) || (39..=41).contains(&src));
            if is_multistep {
                mode_a_multistep_total += 1;
            }
            if has_dag_or_reg_binding {
                mode_a_dag_reg_total += 1;
            }

            let mut sp_opt = [None; 4];
            for s in 0..4 {
                if (sc_m & (1u8 << s)) != 0 {
                    sp_opt[s] = dummy_spans[s];
                } else {
                    canvas[(1 + s) * STRIATUM_DIM..(2 + s) * STRIATUM_DIM]
                        .copy_from_slice(trm.null_span());
                }
            }
            let reg_u16 = u16::from_le_bytes([reg_raw[2 * i], reg_raw[2 * i + 1]]);
            let regs = ActiveRegisterMask {
                has_last_saved: (reg_u16 & 1) != 0,
                has_active_episode: (reg_u16 & 2) != 0,
                recall_mask: ((reg_u16 >> 2) & 0xFF) as u8,
                intent_mask: ((reg_u16 >> 10) & 0x0F) as u8,
            };
            let verb = match verb_ids[i] {
                0 => BrocaVerbProfile::AskReadOnly,
                1 => BrocaVerbProfile::SaveReadWrite,
                _ => BrocaVerbProfile::ActAll,
            };

            let t0 = Instant::now();
            let out = trm.plan_mode_a(&canvas, verb, regs, &sp_opt, "fallback");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            lat_ms_all.push(ms);

            let trace = out.trace();
            let trace_segs = trace.segments_used;
            seg_hist[trace_segs.min(3)] += 1;
            record_term(
                trace.termination,
                trace_segs,
                &mut term_counts,
                &mut seg3_converged,
                &mut seg3_exhausted,
            );
            let gt_needs_prose = gt_args.contains(&42u8);
            if gt_needs_prose {
                lat_ms_prose.push(ms);
                prose_seg_sum += trace_segs;
            }

            if let StriatumPlanOutcome::DirectPlan { ref ops, .. } = out {
                mode_a_direct += 1;
                if is_multistep {
                    mode_a_multistep_direct += 1;
                }
                if has_dag_or_reg_binding {
                    mode_a_dag_reg_direct += 1;
                }
                lat_ms_direct.push(ms);
                // Re-assemble ground-truth `ParsedBrocaOp` using the exact same `sp_opt` dummy spans
                // via `decode_planfsm_mode_a` with one-hot ground-truth logits (`0` JSON key-alias mismatch!)
                let mut gt_op_l = vec![-20.0f32; 4 * cerebro_infer::STRIATUM_OPCODE_HEAD_ROWS];
                let mut gt_arg_l = vec![-20.0f32; 4 * cerebro_infer::STRIATUM_ARG_HEAD_ROWS];
                for s_i in 0..4 {
                    let top = op_raw[4 * i + s_i] as usize;
                    gt_op_l[s_i * cerebro_infer::STRIATUM_OPCODE_HEAD_ROWS + top] = 20.0;
                    for p_i in 0..4 {
                        let tsrc = arg_raw[i * 16 + s_i * 4 + p_i] as usize;
                        if tsrc < cerebro_infer::STRIATUM_ACTIVE_SOURCES {
                            gt_arg_l[s_i * cerebro_infer::STRIATUM_ARG_HEAD_ROWS
                                + p_i * cerebro_infer::STRIATUM_ARG_SRC_STRIDE
                                + tsrc] = 20.0;
                        }
                    }
                }
                let dummy_tr = cerebro_infer::StriatumTrace {
                    segments_used: 1,
                    termination: StriatumTerminationReason::ConvergedSeg0,
                    q_halt_prob: 1.0,
                    glial_tension: 1.0,
                    glial_zscore: 0.0,
                    fp_delta: 0.0,
                    readout_max_fp_delta: 0.0,
                    min_logit_margin: 40.0,
                    selective_confidence: 1.0,
                };
                if let StriatumPlanOutcome::DirectPlan { ops: gt_ops, .. } =
                    cerebro_infer::decode_planfsm_mode_a(
                        &gt_op_l, &gt_arg_l, verb, regs, &sp_opt, "fallback", dummy_tr,
                    )
                {
                    if ops == &gt_ops {
                        mode_a_direct_exact += 1;
                        if is_multistep {
                            mode_a_multistep_exact += 1;
                        }
                        if has_dag_or_reg_binding {
                            mode_a_dag_reg_exact += 1;
                        }
                    }
                }
            } else {
                mode_a_escalated += 1;
            }
        } else {
            mode_b_total += 1;
            let mut cite_cap = 0usize;
            for c in 0..8 {
                if (sc_m & (1u8 << c)) != 0 {
                    cite_cap = c + 1;
                } else {
                    canvas[(1 + c) * STRIATUM_DIM..(2 + c) * STRIATUM_DIM]
                        .copy_from_slice(trm.null_span());
                }
            }
            let t0 = Instant::now();
            let out = trm.fid_gate_mode_b(&canvas, cite_cap);
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            lat_ms_all.push(ms);

            let trace = out.trace();
            let trace_segs = trace.segments_used;
            seg_hist[trace_segs.min(3)] += 1;
            record_term(
                trace.termination,
                trace_segs,
                &mut term_counts,
                &mut seg3_converged,
                &mut seg3_exhausted,
            );
            let gt_needs_prose = arg_raw[i * 16..(i + 1) * 16].contains(&42u8);
            if gt_needs_prose {
                lat_ms_prose.push(ms);
                prose_seg_sum += trace_segs;
            }

            let t_fid = &fid_raw[9 * i..9 * i + 9];
            let tgt_abs = t_fid[0] == 1;
            match out {
                StriatumFidOutcome::Abstain { .. } => {
                    mode_b_abstain_fired += 1;
                    if tgt_abs {
                        mode_b_abstain_tp += 1;
                    }
                }
                StriatumFidOutcome::SupportFilter { support_mask, .. } => {
                    if support_mask.iter().take(cite_cap).any(|&k| !k) {
                        mode_b_pruned_filter += 1;
                    }
                    if !tgt_abs {
                        mode_b_ans_total += 1;
                        let mut rec_ok = true;
                        for (c, &kept) in support_mask.iter().enumerate().take(cite_cap) {
                            if t_fid[1 + c] == 1 && !kept {
                                rec_ok = false;
                            }
                        }
                        if rec_ok {
                            mode_b_ans_recall_100 += 1;
                        }
                    }
                }
                StriatumFidOutcome::EscalateFullBroca { .. } => {
                    mode_b_escalated += 1;
                    if !tgt_abs {
                        mode_b_ans_total += 1;
                        mode_b_ans_recall_100 += 1;
                    }
                }
            }
        }
    }

    lat_ms_all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    lat_ms_direct.sort_by(|a, b| a.partial_cmp(b).unwrap());
    lat_ms_prose.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean_segs = ((seg_hist[1] + 2 * seg_hist[2] + 3 * seg_hist[3]) as f64) / (n.max(1) as f64);
    let mean_ms = lat_ms_all.iter().sum::<f64>() / (lat_ms_all.len().max(1) as f64);
    let direct_mean_ms = lat_ms_direct.iter().sum::<f64>() / (lat_ms_direct.len().max(1) as f64);
    let prose_mean_ms = lat_ms_prose.iter().sum::<f64>() / (lat_ms_prose.len().max(1) as f64);
    let prose_mean_segs = (prose_seg_sum as f64) / (lat_ms_prose.len().max(1) as f64);

    println!("=== A. Live `StriatumTrm` Verification — {label} (`{n}` Held-Out Eval Rows) ===");
    println!(
        "  Segments Used  : mean = {mean_segs:.2} | s1 = {} ({:.1}%), s2 = {} ({:.1}%), s3 = {} ({:.1}%) [s3 ConvergedFixedPoint = {seg3_converged}, s3 BudgetExhausted = {seg3_exhausted}]",
        seg_hist[1],
        (seg_hist[1] as f64 / n as f64) * 100.0,
        seg_hist[2],
        (seg_hist[2] as f64 / n as f64) * 100.0,
        seg_hist[3],
        (seg_hist[3] as f64 / n as f64) * 100.0,
    );
    println!(
        "  Terminations   : ConvergedSeg0 = {} ({:.1}%) | ConvergedFixedPoint = {} ({:.1}%) | DiscreteVerdictStable = {} ({:.1}%) | ProseFastBailout = {} ({:.1}%) | BudgetExhausted = {} ({:.1}%)",
        term_counts[0],
        (term_counts[0] as f64 / n as f64) * 100.0,
        term_counts[1],
        (term_counts[1] as f64 / n as f64) * 100.0,
        term_counts[2],
        (term_counts[2] as f64 / n as f64) * 100.0,
        term_counts[3],
        (term_counts[3] as f64 / n as f64) * 100.0,
        term_counts[4],
        (term_counts[4] as f64 / n as f64) * 100.0,
    );
    println!(
        "  Striatum CPU   : mean = {mean_ms:.2} ms | p50 = {:.2} ms | p90 = {:.2} ms | DirectPlan-offload mean = {direct_mean_ms:.2} ms (p50 = {:.2} ms)",
        quantile_f64(&lat_ms_all, 0.50),
        quantile_f64(&lat_ms_all, 0.90),
        quantile_f64(&lat_ms_direct, 0.50),
    );
    println!(
        "  Prose Bailout  : NeedsBrocaProse rows = {} | mean_segs = {prose_mean_segs:.2} | mean = {prose_mean_ms:.2} ms (p50 = {:.2} ms)",
        lat_ms_prose.len(),
        quantile_f64(&lat_ms_prose, 0.50),
    );
    println!(
        "  Mode-A Offload : precision = {:.2}% ({mode_a_direct_exact}/{mode_a_direct}) | offloaded = {:.1}% ({mode_a_direct}/{mode_a_total}) | escalated = {:.1}% ({mode_a_escalated}/{mode_a_total})",
        (mode_a_direct_exact as f64 / mode_a_direct.max(1) as f64) * 100.0,
        (mode_a_direct as f64 / mode_a_total.max(1) as f64) * 100.0,
        (mode_a_escalated as f64 / mode_a_total.max(1) as f64) * 100.0,
    );
    println!(
        "  Mode-A Subsets : multi-step (2..=4 ops) precision = {:.2}% ({mode_a_multistep_exact}/{mode_a_multistep_direct}, offloaded {:.1}% of {mode_a_multistep_total}) | $STEP_OUT_j/reg DAG precision = {:.2}% ({mode_a_dag_reg_exact}/{mode_a_dag_reg_direct}, offloaded {:.1}% of {mode_a_dag_reg_total})",
        (mode_a_multistep_exact as f64 / mode_a_multistep_direct.max(1) as f64) * 100.0,
        (mode_a_multistep_direct as f64 / mode_a_multistep_total.max(1) as f64) * 100.0,
        (mode_a_dag_reg_exact as f64 / mode_a_dag_reg_direct.max(1) as f64) * 100.0,
        (mode_a_dag_reg_direct as f64 / mode_a_dag_reg_total.max(1) as f64) * 100.0,
    );
    println!(
        "  Mode-B Gates   : <ABSTAIN> precision = {:.2}% ({mode_b_abstain_tp}/{mode_b_abstain_fired}) | SupportFilter 100%-cite-recall = {:.2}% ({mode_b_ans_recall_100}/{mode_b_ans_total}) | pruned = {mode_b_pruned_filter}/{mode_b_total} | escalated = {mode_b_escalated}/{mode_b_total}\n",
        if mode_b_abstain_fired > 0 {
            (mode_b_abstain_tp as f64 / mode_b_abstain_fired as f64) * 100.0
        } else {
            100.0
        },
        (mode_b_ans_recall_100 as f64 / mode_b_ans_total.max(1) as f64) * 100.0,
    );
}

fn bench_end_to_end_broca_cascade(
    bge: &BgeSmallEncoder,
    wernicke: &cerebro_infer::WernickeRouter,
    striatum: &StriatumTrm,
    broca: &BrocaFidDecoder,
    phase2_eval_path: &Path,
    sample_cap: usize,
) {
    let f = File::open(phase2_eval_path).expect("open phase2_eval.jsonl");
    let lines: Vec<String> = BufReader::new(f)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .collect();
    let stride = (lines.len() / sample_cap.max(1)).max(1);
    let sampled: Vec<&str> = lines
        .iter()
        .step_by(stride)
        .take(sample_cap)
        .map(String::as_str)
        .collect();

    let mut base_lat_ms = Vec::with_capacity(sampled.len());
    let mut casc_lat_ms = Vec::with_capacity(sampled.len());
    let mut offloaded_turn_ms = Vec::new();
    let mut offloaded_broca_ms = Vec::new();
    let mut base_exact = 0usize;
    let mut casc_exact = 0usize;
    let mut offloaded = 0usize;
    let mut evaluated = 0usize;

    for line in sampled {
        let Ok(v) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        let Some(utt) = v["utterance"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let verb = match v["verb"].as_str().unwrap_or("act") {
            "ask" => BrocaVerbProfile::AskReadOnly,
            "save" => BrocaVerbProfile::SaveReadWrite,
            _ => BrocaVerbProfile::ActAll,
        };
        let ar = &v["active_registers"];
        let has_ls = ar["has_last_saved"].as_bool().unwrap_or(false);
        let has_ep = ar["has_active_episode"].as_bool().unwrap_or(false);
        let mut rec_m = 0u8;
        for k in 0..8 {
            if ar[format!("has_recall_{k}")].as_bool().unwrap_or(false) {
                rec_m |= 1u8 << k;
            }
        }
        let mut int_m = 0u8;
        for k in 0..4 {
            if ar[format!("has_intent_{k}")].as_bool().unwrap_or(false) {
                int_m |= 1u8 << k;
            }
        }
        let regs = ActiveRegisterMask {
            has_last_saved: has_ls,
            recall_mask: rec_m,
            has_active_episode: has_ep,
            intent_mask: int_m,
        };
        let mut sflags = [0.0f32; 16];
        if let Some(arr) = v["session_flags"].as_array() {
            for (idx, fv) in arr.iter().take(16).enumerate() {
                sflags[idx] = fv.as_f64().unwrap_or(0.0) as f32;
            }
        }
        let gt_toks: Vec<u32> = v["broca_plan_tokens"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64().map(|u| u as u32))
                    .collect()
            })
            .unwrap_or_default();
        let Ok(gt_ops) = parse_plan_tokens(&gt_toks, bge.tokenizer()) else {
            continue;
        };

        let mut p_embs: Vec<Vec<f32>> = Vec::new();
        if let Some(cp) = v["chat_passages"].as_array() {
            for pv in cp.iter().take(6) {
                if let Some(ps) = pv.as_str() {
                    if let Ok(pe) = bge.embed_one(ps) {
                        p_embs.push(pe);
                    }
                }
            }
        }
        evaluated += 1;

        // 1. Baseline: `BGE + Wernicke -> Broca-32M` (`Striatum OFF`)
        let tb0 = Instant::now();
        let enc_b = bge.encode_tokens_and_cls(utt).unwrap();
        let _pred_b = wernicke.route(utt, &enc_b, None, None, &sflags).unwrap();
        let segs_b = [FidSegment {
            kind: BrocaSegmentKind::Query,
            token_states: &enc_b.token_states,
        }];
        let b_out = broca
            .generate_plan(&segs_b, bge.tokenizer(), verb, regs, 48, || false)
            .unwrap();
        let b_ms = tb0.elapsed().as_secs_f64() * 1000.0;
        base_lat_ms.push(b_ms);
        if plans_match_ground_truth(&b_out.ops, &gt_ops) {
            base_exact += 1;
        }

        // 2. Selective Cascade: `BGE + Wernicke -> Striatum-TRM -> Broca-32M` (`Striatum ON`)
        let tc0 = Instant::now();
        let enc_c = bge.encode_tokens_and_cls(utt).unwrap();
        let pred_c = wernicke.route(utt, &enc_c, None, None, &sflags).unwrap();

        let mut canvas = vec![0.0f32; CANVAS_FLOATS];
        canvas[..STRIATUM_DIM].copy_from_slice(&enc_c.cls_norm);
        let mut span_texts: [Option<String>; 4] = [None, None, None, None];
        for s_idx in 0..4 {
            let dst = &mut canvas[(1 + s_idx) * STRIATUM_DIM..(2 + s_idx) * STRIATUM_DIM];
            if let Some(ref sp) = pred_c.spans[s_idx] {
                if !sp.text.trim().is_empty() {
                    pool_span_boundary_reinforced(
                        &enc_c.token_states,
                        STRIATUM_DIM,
                        sp.token_range.0,
                        sp.token_range.1,
                        dst,
                    );
                    span_texts[s_idx] = Some(sp.text.clone());
                } else {
                    dst.copy_from_slice(striatum.null_span());
                }
            } else {
                dst.copy_from_slice(striatum.null_span());
            }
        }
        {
            let slot5 = &mut canvas[5 * STRIATUM_DIM..6 * STRIATUM_DIM];
            if has_ls {
                if let Some(pe) = p_embs.last() {
                    slot5.copy_from_slice(pe);
                }
            }
            slot5[0] += if has_ls { 0.5 } else { -0.5 };
            slot5[1] += if has_ep { 0.5 } else { -0.5 };
        }
        for r_idx in 0..5 {
            if (rec_m & (1u8 << r_idx)) != 0 {
                if let Some(pe) = p_embs.get(r_idx % p_embs.len().max(1)) {
                    canvas[(6 + r_idx) * STRIATUM_DIM..(7 + r_idx) * STRIATUM_DIM]
                        .copy_from_slice(pe);
                }
            }
        }
        if (int_m & 1) != 0 || (rec_m & (1u8 << 5)) != 0 {
            if let Some(pe) = p_embs.first() {
                canvas[11 * STRIATUM_DIM..12 * STRIATUM_DIM].copy_from_slice(pe);
            }
        }
        for step in 0..4 {
            let dst = &mut canvas[(12 + step) * STRIATUM_DIM..(13 + step) * STRIATUM_DIM];
            let nc = pred_c.opcode_logits.len().min(72);
            dst[..nc].copy_from_slice(&pred_c.opcode_logits[..nc]);
            dst[72..88].copy_from_slice(&sflags);
            dst[88 + step] = 1.0;
        }
        let sp_refs = [
            span_texts[0].as_deref(),
            span_texts[1].as_deref(),
            span_texts[2].as_deref(),
            span_texts[3].as_deref(),
        ];

        let st_out = striatum.plan_mode_a(&canvas, verb, regs, &sp_refs, utt);
        let mut was_offloaded = false;
        let final_ops = match st_out {
            StriatumPlanOutcome::DirectPlan { ops, .. } => {
                offloaded += 1;
                was_offloaded = true;
                ops
            }
            _ => {
                let segs_c = [FidSegment {
                    kind: BrocaSegmentKind::Query,
                    token_states: &enc_c.token_states,
                }];
                broca
                    .generate_plan(&segs_c, bge.tokenizer(), verb, regs, 48, || false)
                    .unwrap()
                    .ops
            }
        };
        let c_ms = tc0.elapsed().as_secs_f64() * 1000.0;
        casc_lat_ms.push(c_ms);
        if was_offloaded {
            offloaded_turn_ms.push(c_ms);
            offloaded_broca_ms.push(b_ms);
        }
        if plans_match_ground_truth(&final_ops, &gt_ops) {
            casc_exact += 1;
        }
    }

    base_lat_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    casc_lat_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let base_mean = base_lat_ms.iter().sum::<f64>() / (evaluated.max(1) as f64);
    let casc_mean = casc_lat_ms.iter().sum::<f64>() / (evaluated.max(1) as f64);

    println!(
        "\n=== B. End-to-End `BGE + Wernicke -> [Striatum] -> Broca-32M` Cascade (`{evaluated}` Phase-2 Eval Turns) ==="
    );
    println!(
        "  Broca-Only (Striatum OFF) : exact_acc = {:.2}% ({base_exact}/{evaluated}) | mean = {base_mean:.2} ms | p50 = {:.2} ms | p90 = {:.2} ms",
        (base_exact as f64 / evaluated.max(1) as f64) * 100.0,
        quantile_f64(&base_lat_ms, 0.50),
        quantile_f64(&base_lat_ms, 0.90),
    );
    println!(
        "  Cascade    (Striatum ON ) : exact_acc = {:.2}% ({casc_exact}/{evaluated}) | mean = {casc_mean:.2} ms | p50 = {:.2} ms | p90 = {:.2} ms | Striatum-offloaded = {:.1}% ({offloaded}/{evaluated})",
        (casc_exact as f64 / evaluated.max(1) as f64) * 100.0,
        quantile_f64(&casc_lat_ms, 0.50),
        quantile_f64(&casc_lat_ms, 0.90),
        (offloaded as f64 / evaluated.max(1) as f64) * 100.0,
    );
    if !offloaded_turn_ms.is_empty() {
        let off_mean = offloaded_turn_ms.iter().sum::<f64>() / (offloaded_turn_ms.len() as f64);
        let bro_mean = offloaded_broca_ms.iter().sum::<f64>() / (offloaded_broca_ms.len() as f64);
        println!(
            "  Offloaded Subset Speedup  : full turn (BGE + Wernicke + Striatum) = {off_mean:.2} ms vs Broca turn = {bro_mean:.2} ms ({:.2}x faster!)",
            bro_mean / off_mean.max(1e-6)
        );
    }
}

fn bench_mts_spinor(cache_root: &Path) {
    let mts_path = cache_root.join("mts-spinor-v1/model.q8.safetensors");
    let mmap = MmapWeights::open(&mts_path).expect("open mts-spinor-v1");
    let cfg = MtsSpinorConfig::from_weights_metadata(&mmap).unwrap();
    let enc = MtsSpinorEncoder::new(mmap, cfg).unwrap();
    let mut st = MtsSpinorState::new();
    let vals = [12.5f32; MTS_SPINOR_F_MAX];
    let mut pres = [false; MTS_SPINOR_F_MAX];
    pres[..16].fill(true);
    for _ in 0..32 {
        let _ = enc.tick_somatic(&mut st, &vals, &pres);
    }
    let t0 = Instant::now();
    let iters = 4_000usize;
    for _ in 0..iters {
        let _ = std::hint::black_box(enc.tick_somatic(&mut st, &vals, &pres));
    }
    let us = (t0.elapsed().as_secs_f64() * 1e6) / (iters as f64);
    println!(
        "\n=== C. `mts-spinor-v1` Somatic Organ (`{:?}`) ===",
        cerebro_infer::active_simd_backend()
    );
    println!(
        "  16-ch K=4 BAOAB + 6-head Householder + 5-tap DMI: {us:.2} us/tick ({:.0} ticks/sec)",
        1e6 / us
    );
}

fn main() {
    let mts_only = std::env::args().any(|a| a == "--mts-only");
    let cache = default_cache_root();
    if mts_only {
        bench_mts_spinor(&cache);
        return;
    }

    let bge = BgeSmallEncoder::from_dir_with_matryoshka(
        cache.join("bge-small-en-v1.5"),
        Some(STRIATUM_DIM),
    )
    .expect("load BGE-small");
    let w_mmap = MmapWeights::open(cache.join("wernicke-v1/model.q8.safetensors")).unwrap();
    let w_cfg = cerebro_infer::WernickeConfig::from_weights_metadata(&w_mmap).unwrap_or_default();
    let wernicke = cerebro_infer::WernickeRouter::new(w_mmap, w_cfg).unwrap();

    let s_path = cache.join("striatum-trm-v1/model.q8.safetensors");
    let s_cfg_path = cache.join("striatum-trm-v1/config.json");
    let s_mmap = MmapWeights::open(&s_path).unwrap();
    let s_cfg = if s_cfg_path.is_file() {
        StriatumConfig::from_json_bytes(&std::fs::read(&s_cfg_path).unwrap()).unwrap()
    } else {
        StriatumConfig::from_weights_metadata(&s_mmap).unwrap()
    };
    let striatum = StriatumTrm::new(s_mmap, s_cfg.clone()).unwrap();
    let striatum_strict = StriatumTrm::new(
        MmapWeights::open(&s_path).unwrap(),
        StriatumConfig {
            commit_policy: StriatumCommitPolicy::StrictConverged,
            ..s_cfg
        },
    )
    .unwrap();

    let eval_only = std::env::args().any(|a| a == "--eval-only");
    let eval_shard = Path::new("/fast/striatum-foundry/eval_canvas.safetensors");
    bench_striatum_on_eval_shard("SelectiveBestEffort (default)", &striatum, eval_shard);
    bench_striatum_on_eval_shard("StrictConverged (Issue #86)", &striatum_strict, eval_shard);
    if eval_only {
        return;
    }

    let b_mmap = MmapWeights::open(cache.join("broca-32m-v1/model.q8.safetensors")).unwrap();
    let b_cfg = BrocaConfig::from_weights_metadata(&b_mmap).unwrap_or_default();
    let broca = BrocaFidDecoder::new(b_mmap, b_cfg).unwrap();

    bench_end_to_end_broca_cascade(
        &bge,
        &wernicke,
        &striatum,
        &broca,
        Path::new("/fast/broca-foundry/data/phase2_eval.jsonl"),
        300,
    );
    bench_end_to_end_broca_cascade(
        &bge,
        &wernicke,
        &striatum_strict,
        &broca,
        Path::new("/fast/broca-foundry/data/phase2_eval.jsonl"),
        300,
    );
    bench_mts_spinor(&cache);
}
