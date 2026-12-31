//! `STUDY-S3` Experiment D1 — Cross-Silicon Sub-Cortical Organ Benchmark & Bit-Parity Verifier.
//!
//! Runs identically across x86-64 (`Avx512Vnni`, `Avx2Fma`, `Scalar`) and physical ARM64
//! Raspberry Pi 5 (`Cortex-A76` `ArmNeonDot` `SDOT`, `Scalar`), measuring `p50`, `p90`, `p95`,
//! `mean` latency, peak `VmRSS` (`MiB`), and cross-ISA numerical parity across all 5 production
//! `Separated Q8_0` sub-cortical organs:
//!   1. `mts-spinor-v1` (`518.9 KiB` streaming somatic organ, `µs/tick`)
//!   2. `bge-small-en-v1.5` (`33 MiB` 12-layer `384d` WordPiece + token-tap encoder, `ms`)
//!   3. `wernicke-v1` (`3.67 MiB` zero-copy token-tap router & 4 bilinear UTF-8 span pointers, `µs`)
//!   4. `striatum-trm-v1` (`2.52 MiB` `(S^2)^{128}` static `s_a=1/127` `W8A8` recursive planner &
//!      FiD gate across all `4,310` held-out `eval_canvas.safetensors` trajectories, `ms`)
//!   5. `broca-32m-v1` (`48.14 MiB` `PlanFsm` bytecode & Cross-KV FiD generator, `ms` & `tok/s`)

use std::path::{Path, PathBuf};
use std::time::Instant;

use cerebro_infer::{
    active_simd_backend, pool_span_boundary_reinforced, ActiveRegisterMask, BgeSmallEncoder,
    BrocaConfig, BrocaFidDecoder, BrocaSegmentKind, BrocaVerbProfile, FidSegment, MmapWeights,
    MtsSpinorConfig, MtsSpinorEncoder, MtsSpinorState, StriatumConfig, StriatumFidOutcome,
    StriatumPlanOutcome, StriatumTrm, WernickeConfig, WernickeRouter, MTS_SPINOR_F_MAX,
    STRIATUM_DIM, STRIATUM_SLOTS,
};
use half::f16;
use safetensors::SafeTensors;
use serde_json::{json, Value};

const CANVAS_FLOATS: usize = STRIATUM_SLOTS * STRIATUM_DIM;

const BENCH_UTTERANCES: &[(&str, BrocaVerbProfile)] = &[
    (
        "Remember that we switched local inference to FastFlowLM on port 52625 for 10W NPU execution.",
        BrocaVerbProfile::SaveReadWrite,
    ),
    (
        "Search my memories for Raspberry Pi 5 ARM64 NEON SDOT kernel benchmarks.",
        BrocaVerbProfile::AskReadOnly,
    ),
    (
        "Start a new debugging episode for the LoCoMo temporal category evaluation audit.",
        BrocaVerbProfile::SaveReadWrite,
    ),
    (
        "Store this procedure for chunked zstd uploads to Colab and link it to our recalled memory.",
        BrocaVerbProfile::SaveReadWrite,
    ),
    (
        "What open intentions do we currently have scheduled for CerebroCortex-RS?",
        BrocaVerbProfile::AskReadOnly,
    ),
    (
        "Show me cortex memory health and graph topology statistics.",
        BrocaVerbProfile::AskReadOnly,
    ),
    (
        "Record a successful outcome for our recalled procedure and wrap up the active episode.",
        BrocaVerbProfile::SaveReadWrite,
    ),
    (
        "Save an intention to verify 12000-step Striatum-TRM scaling curves on held-out eval shards.",
        BrocaVerbProfile::SaveReadWrite,
    ),
    (
        "Run an offline dream consolidation cycle with zero LLM calls.",
        BrocaVerbProfile::ActAll,
    ),
    (
        "Summarize how Stiefel Procrustes bridges align vision and somatic telemetry onto the 384d hub.",
        BrocaVerbProfile::AskReadOnly,
    ),
    (
        "Associate our last saved memory as supporting the recalled memory on product-sphere quantization.",
        BrocaVerbProfile::SaveReadWrite,
    ),
    (
        "Find memories tagged project:cerebrocortex-rs about Layer-5 apical coincidence gating.",
        BrocaVerbProfile::AskReadOnly,
    ),
];

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn summarize_lat(samples: &mut [f64]) -> Value {
    samples.sort_by(|a, b| a.total_cmp(b));
    let mean = if samples.is_empty() {
        0.0
    } else {
        samples.iter().sum::<f64>() / samples.len() as f64
    };
    json!({
        "n": samples.len(),
        "mean": mean,
        "p50": quantile(samples, 0.50),
        "p90": quantile(samples, 0.90),
        "p95": quantile(samples, 0.95),
        "min": samples.first().copied().unwrap_or(0.0),
        "max": samples.last().copied().unwrap_or(0.0),
    })
}

fn read_rss_mib() -> f64 {
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kib) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<f64>().ok())
                {
                    return kib / 1024.0;
                }
            }
        }
    }
    0.0
}

fn read_hw_info() -> Value {
    let arch = std::env::consts::ARCH;
    let os = std::env::consts::OS;
    let mut cpu_model = String::from("unknown");
    if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in cpuinfo.lines() {
            if let Some(rest) = line
                .strip_prefix("model name")
                .or_else(|| line.strip_prefix("Model"))
            {
                if let Some((_, val)) = rest.split_once(':') {
                    cpu_model = val.trim().to_string();
                    break;
                }
            }
        }
    }
    let mut mem_total_mib = 0.0f64;
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kib) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<f64>().ok())
                {
                    mem_total_mib = kib / 1024.0;
                    break;
                }
            }
        }
    }
    let hostname = std::fs::read_to_string("/etc/hostname")
        .unwrap_or_default()
        .trim()
        .to_string();
    json!({
        "hostname": hostname,
        "arch": arch,
        "os": os,
        "cpu_model": cpu_model,
        "mem_total_mib": mem_total_mib,
        "simd_backend": format!("{:?}", active_simd_backend()),
    })
}

fn main() {
    let mut cache_dir = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string()))
        .join(".cache/cerebro-models");
    let mut eval_shard: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut eval_limit: usize = 4310;

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--cache-dir" if i + 1 < args.len() => {
                cache_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--eval-shard" if i + 1 < args.len() => {
                eval_shard = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--json-out" if i + 1 < args.len() => {
                json_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--eval-limit" if i + 1 < args.len() => {
                eval_limit = args[i + 1].parse().unwrap_or(4310);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let hw = read_hw_info();
    println!(
        "=== Exp D1 Silicon Benchmark: host={} arch={} simd={:?} ram={:.0} MiB ===",
        hw["hostname"].as_str().unwrap_or(""),
        hw["arch"].as_str().unwrap_or(""),
        active_simd_backend(),
        hw["mem_total_mib"].as_f64().unwrap_or(0.0)
    );

    let rss_before_load = read_rss_mib();

    // 1. Load all 5 production organs via zero-copy mmap
    let mts_mmap = MmapWeights::open(cache_dir.join("mts-spinor-v1/model.q8.safetensors"))
        .expect("open mts-spinor-v1");
    let mts_cfg = MtsSpinorConfig::from_weights_metadata(&mts_mmap).unwrap();
    let mts = MtsSpinorEncoder::new(mts_mmap, mts_cfg).unwrap();

    let bge = BgeSmallEncoder::from_dir_with_matryoshka(
        cache_dir.join("bge-small-en-v1.5"),
        Some(STRIATUM_DIM),
    )
    .expect("open bge-small-en-v1.5");

    let w_mmap = MmapWeights::open(cache_dir.join("wernicke-v1/model.q8.safetensors"))
        .expect("open wernicke-v1");
    let w_cfg = WernickeConfig::from_weights_metadata(&w_mmap).unwrap_or_default();
    let wernicke = WernickeRouter::new(w_mmap, w_cfg).unwrap();

    let s_mmap = MmapWeights::open(cache_dir.join("striatum-trm-v1/model.q8.safetensors"))
        .expect("open striatum-trm-v1");
    let s_cfg = StriatumConfig::from_weights_metadata(&s_mmap).unwrap();
    let striatum = StriatumTrm::new(s_mmap, s_cfg).unwrap();

    let b_mmap = MmapWeights::open(cache_dir.join("broca-32m-v1/model.q8.safetensors"))
        .expect("open broca-32m-v1");
    let b_cfg = BrocaConfig::from_weights_metadata(&b_mmap).unwrap_or_default();
    let broca = BrocaFidDecoder::new(b_mmap, b_cfg).unwrap();

    let rss_after_mmap = read_rss_mib();

    // -----------------------------------------------------------------------
    // Organ 1: `mts-spinor-v1` (`518.9 KiB`) streaming somatic tick (`µs/tick`)
    // -----------------------------------------------------------------------
    let mut mts_state = MtsSpinorState::new();
    let mut vals = [0.0f32; MTS_SPINOR_F_MAX];
    let mut pres = [false; MTS_SPINOR_F_MAX];
    for c in 0..16 {
        vals[c] = 1.25 + (c as f32) * 0.37;
        pres[c] = true;
    }
    for _ in 0..64 {
        let _ = mts.tick_somatic(&mut mts_state, &vals, &pres);
    }
    let mut mts_us = Vec::with_capacity(2000);
    let mut parity_mts_state = MtsSpinorState::new();
    let mut mts_parity_vec = Vec::new();
    for k in 0..2000 {
        vals[0] = 1.25 + ((k as f32) * 0.05).sin() * 0.4;
        let t0 = Instant::now();
        let out = std::hint::black_box(mts.tick_somatic(&mut mts_state, &vals, &pres));
        mts_us.push(t0.elapsed().as_secs_f64() * 1e6);
        if k == 0 {
            let p_out = mts.tick_somatic(&mut parity_mts_state, &vals, &pres);
            mts_parity_vec = p_out.cls_256[..16]
                .iter()
                .map(|x| (*x as f64 * 1e6).round() / 1e6)
                .collect();
        }
        let _ = out;
    }
    let mts_summary = summarize_lat(&mut mts_us);
    println!(
        "  [1] mts-spinor-v1 (518.9 KiB) : p50 = {:.2} us | mean = {:.2} us | p95 = {:.2} us",
        mts_summary["p50"].as_f64().unwrap(),
        mts_summary["mean"].as_f64().unwrap(),
        mts_summary["p95"].as_f64().unwrap(),
    );

    // -----------------------------------------------------------------------
    // Organ 2 & 3: `BGE-small` (token-tap) + `Wernicke-1.5M` (bilinear UTF-8 spans)
    // -----------------------------------------------------------------------
    let sflags = [0.0f32; 16];
    // Warmup
    for &(utt, _) in BENCH_UTTERANCES.iter().take(4) {
        let enc = bge.encode_tokens_and_cls(utt).unwrap();
        let _ = wernicke.route(utt, &enc, None, None, &sflags).unwrap();
    }

    let mut bge_ms = Vec::new();
    let mut wernicke_us = Vec::new();
    let mut broca_plan_ms = Vec::new();
    let mut broca_plan_tps = Vec::new();
    let mut cascade_turn_ms = Vec::new();
    let mut broca_only_turn_ms = Vec::new();
    let mut bge_cls0_head16: Vec<f64> = Vec::new();

    let regs = ActiveRegisterMask {
        has_last_saved: true,
        recall_mask: 0b0000_0011,
        has_active_episode: true,
        intent_mask: 0b0001,
    };

    for pass in 0..5 {
        for (u_idx, &(utt, verb)) in BENCH_UTTERANCES.iter().enumerate() {
            let t_bge = Instant::now();
            let enc = bge.encode_tokens_and_cls(utt).unwrap();
            let d_bge_ms = t_bge.elapsed().as_secs_f64() * 1000.0;
            bge_ms.push(d_bge_ms);

            if pass == 0 && u_idx == 0 {
                bge_cls0_head16 = enc.cls_norm[..16]
                    .iter()
                    .map(|x| (*x as f64 * 1e6).round() / 1e6)
                    .collect();
            }

            let t_w = Instant::now();
            let w_pred = wernicke.route(utt, &enc, None, None, &sflags).unwrap();
            let d_w_us = t_w.elapsed().as_secs_f64() * 1e6;
            wernicke_us.push(d_w_us);

            // Build exact Striatum Mode-A canvas from BGE + Wernicke spans & opcode_logits
            let mut canvas = vec![0.0f32; CANVAS_FLOATS];
            canvas[..STRIATUM_DIM].copy_from_slice(&enc.cls_norm);
            let mut sp_opt: [Option<&str>; 4] = [None; 4];
            for s in 0..4 {
                let dst = &mut canvas[(1 + s) * STRIATUM_DIM..(2 + s) * STRIATUM_DIM];
                if let Some(ref sp) = w_pred.spans[s] {
                    if !sp.text.trim().is_empty() {
                        sp_opt[s] = Some(sp.text.as_str());
                        pool_span_boundary_reinforced(
                            &enc.token_states,
                            STRIATUM_DIM,
                            sp.token_range.0,
                            sp.token_range.1,
                            dst,
                        );
                    } else {
                        dst.copy_from_slice(striatum.null_span());
                    }
                } else {
                    dst.copy_from_slice(striatum.null_span());
                }
            }
            canvas[5 * STRIATUM_DIM] = 0.5;
            canvas[5 * STRIATUM_DIM + 1] = 0.5;
            for step in 0..4 {
                let dst = &mut canvas[(12 + step) * STRIATUM_DIM..(13 + step) * STRIATUM_DIM];
                let nc = w_pred.opcode_logits.len().min(72);
                dst[..nc].copy_from_slice(&w_pred.opcode_logits[..nc]);
                dst[72..88].copy_from_slice(&sflags);
                dst[88 + step] = 1.0;
            }

            let t_st = Instant::now();
            let st_out = striatum.plan_mode_a(&canvas, verb, regs, &sp_opt, utt);
            let d_st_ms = t_st.elapsed().as_secs_f64() * 1000.0;

            if pass < 2 {
                // Measure Broca-32M PlanFsm decode + 2-tier vs 3-tier cascade turn latency
                let segs = [FidSegment {
                    kind: BrocaSegmentKind::Query,
                    token_states: &enc.token_states,
                }];
                let t_br = Instant::now();
                let br_out = broca
                    .generate_plan(&segs, bge.tokenizer(), verb, regs, 40, || false)
                    .unwrap();
                let d_br_ms = t_br.elapsed().as_secs_f64() * 1000.0;
                let n_tok = br_out.raw_tokens.len().max(1);
                broca_plan_ms.push(d_br_ms);
                broca_plan_tps.push((n_tok as f64) / (d_br_ms / 1000.0));

                broca_only_turn_ms.push(d_bge_ms + (d_w_us / 1000.0) + d_br_ms);
                let casc_ms = match st_out {
                    StriatumPlanOutcome::DirectPlan { .. } => {
                        d_bge_ms + (d_w_us / 1000.0) + d_st_ms
                    }
                    _ => d_bge_ms + (d_w_us / 1000.0) + d_st_ms + d_br_ms,
                };
                cascade_turn_ms.push(casc_ms);
            }
        }
    }

    let bge_summary = summarize_lat(&mut bge_ms);
    let wernicke_summary = summarize_lat(&mut wernicke_us);
    let broca_ms_summary = summarize_lat(&mut broca_plan_ms);
    let broca_tps_summary = summarize_lat(&mut broca_plan_tps);
    let broca_turn_summary = summarize_lat(&mut broca_only_turn_ms);
    let cascade_turn_summary = summarize_lat(&mut cascade_turn_ms);

    println!(
        "  [2] bge-small-en-v1.5 (Q8_0)  : p50 = {:.2} ms | mean = {:.2} ms",
        bge_summary["p50"].as_f64().unwrap(),
        bge_summary["mean"].as_f64().unwrap(),
    );
    println!(
        "  [3] wernicke-1.5m (3.67 MiB)  : p50 = {:.1} us | mean = {:.1} us",
        wernicke_summary["p50"].as_f64().unwrap(),
        wernicke_summary["mean"].as_f64().unwrap(),
    );
    println!(
        "  [5] broca-32m PlanFsm (48 MiB): p50 = {:.2} ms ({:.1} tok/s) | mean = {:.2} ms",
        broca_ms_summary["p50"].as_f64().unwrap(),
        broca_tps_summary["p50"].as_f64().unwrap(),
        broca_ms_summary["mean"].as_f64().unwrap(),
    );

    // -----------------------------------------------------------------------
    // Organ 4: `Striatum-TRM` (`2.52 MiB`) Held-Out Eval Shard Benchmark & Parity
    // -----------------------------------------------------------------------
    let striatum_shard_summary = eval_shard
        .filter(|p| p.is_file())
        .as_ref()
        .map(|shard_path| bench_striatum_shard(&striatum, shard_path, eval_limit));

    let peak_rss = read_rss_mib();
    println!(
        "  [RSS] before_load = {:.1} MiB | after_mmap = {:.1} MiB | peak_working_rss = {:.1} MiB",
        rss_before_load, rss_after_mmap, peak_rss
    );

    let report = json!({
        "hardware": hw,
        "rss_mib": {
            "before_load": rss_before_load,
            "after_5_organ_mmap": rss_after_mmap,
            "peak_working": peak_rss,
        },
        "organs": {
            "mts_spinor_v1_tick_us": mts_summary,
            "bge_small_q8_encode_ms": bge_summary,
            "wernicke_1_5m_route_us": wernicke_summary,
            "broca_32m_planfsm_ms": broca_ms_summary,
            "broca_32m_planfsm_tok_per_sec": broca_tps_summary,
            "end_to_end_2tier_broca_turn_ms": broca_turn_summary,
            "end_to_end_3tier_cascade_turn_ms": cascade_turn_summary,
            "striatum_trm_eval_shard": striatum_shard_summary,
        },
        "cross_isa_parity_fingerprints": {
            "mts_spinor_tick0_cls16": mts_parity_vec,
            "bge_small_utt0_cls16": bge_cls0_head16,
        }
    });

    if let Some(out_p) = json_out {
        if let Some(parent) = out_p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(
            &out_p,
            serde_json::to_string_pretty(&report).unwrap() + "\n",
        )
        .unwrap();
        println!("  -> Saved silicon benchmark report to {}", out_p.display());
    }
}

fn bench_striatum_shard(trm: &StriatumTrm, eval_path: &Path, limit: usize) -> Value {
    let bytes = std::fs::read(eval_path).expect("read eval_canvas.safetensors");
    let st = SafeTensors::deserialize(&bytes).expect("valid safetensors");
    let x_t = st.tensor("x_canvas_fp16").unwrap();
    let n_total = x_t.shape()[0];
    let n = n_total.min(limit);
    let x_raw = x_t.data();
    let reg_raw = st.tensor("reg_masks").unwrap().data();
    let mode_ids = st.tensor("mode_ids").unwrap().data();
    let verb_ids = st.tensor("verb_ids").unwrap().data();
    let sc_masks = st.tensor("span_cite_mask").unwrap().data();
    let op_raw = st.tensor("target_opcodes").unwrap().data();
    let arg_raw = st.tensor("target_arg_srcs").unwrap().data();
    let fid_raw = st.tensor("target_fid").unwrap().data();

    let dummy_spans = [Some("span0"), Some("span1"), Some("span2"), Some("span3")];
    let mut seg_hist = [0usize; 4];
    let mut lat_all = Vec::with_capacity(n);
    let mut lat_direct = Vec::new();
    let mut lat_prose = Vec::new();
    let mut mode_a_total = 0usize;
    let mut mode_a_direct = 0usize;
    let mut mode_a_direct_exact = 0usize;
    let mut mode_b_abstain_fired = 0usize;
    let mut mode_b_abstain_tp = 0usize;
    let mut row0_trace_fp: Option<Value> = None;

    for i in 0..n {
        let mut canvas = vec![0.0f32; CANVAS_FLOATS];
        let row_b = &x_raw[i * CANVAS_FLOATS * 2..(i + 1) * CANVAS_FLOATS * 2];
        for (j, b2) in row_b.as_chunks::<2>().0.iter().enumerate() {
            canvas[j] = f16::from_le_bytes(*b2).to_f32();
        }
        let sc_m = sc_masks[i];
        if mode_ids[i] == 0 {
            mode_a_total += 1;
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
            lat_all.push(ms);

            let trace = match &out {
                StriatumPlanOutcome::DirectPlan { trace, .. }
                | StriatumPlanOutcome::PartialSkeleton { trace, .. }
                | StriatumPlanOutcome::EscalateFullBroca { trace } => trace.clone(),
            };
            if i == 0 {
                row0_trace_fp = Some(json!({
                    "segments_used": trace.segments_used,
                    "q_halt_prob": (trace.q_halt_prob as f64 * 1e6).round() / 1e6,
                    "glial_tension": (trace.glial_tension as f64 * 1e6).round() / 1e6,
                    "min_logit_margin": (trace.min_logit_margin as f64 * 1e6).round() / 1e6,
                }));
            }
            seg_hist[trace.segments_used.min(3)] += 1;
            if arg_raw[i * 16..(i + 1) * 16].contains(&42u8) {
                lat_prose.push(ms);
            }
            if let StriatumPlanOutcome::DirectPlan { ref ops, .. } = out {
                mode_a_direct += 1;
                lat_direct.push(ms);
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
                    termination: cerebro_infer::StriatumTerminationReason::ConvergedSeg0,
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
                    }
                }
            }
        } else {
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
            lat_all.push(ms);
            let trace = match &out {
                StriatumFidOutcome::Abstain { trace, .. }
                | StriatumFidOutcome::SupportFilter { trace, .. }
                | StriatumFidOutcome::EscalateFullBroca { trace } => trace.clone(),
            };
            if i == 0 {
                row0_trace_fp = Some(json!({
                    "segments_used": trace.segments_used,
                    "q_halt_prob": (trace.q_halt_prob as f64 * 1e6).round() / 1e6,
                    "glial_tension": (trace.glial_tension as f64 * 1e6).round() / 1e6,
                    "min_logit_margin": (trace.min_logit_margin as f64 * 1e6).round() / 1e6,
                }));
            }
            seg_hist[trace.segments_used.min(3)] += 1;
            if let StriatumFidOutcome::Abstain { .. } = out {
                mode_b_abstain_fired += 1;
                if fid_raw[9 * i] == 1 {
                    mode_b_abstain_tp += 1;
                }
            }
        }
    }

    let mean_segs = ((seg_hist[1] + 2 * seg_hist[2] + 3 * seg_hist[3]) as f64) / (n.max(1) as f64);
    let all_sum = summarize_lat(&mut lat_all);
    let dir_sum = summarize_lat(&mut lat_direct);
    let pro_sum = summarize_lat(&mut lat_prose);

    println!(
        "  [4] striatum-trm-v1 (2.52 MiB, N={n}): p50 = {:.2} ms | mean = {:.2} ms | DirectPlan p50 = {:.2} ms | ProseBail p50 = {:.2} ms | prec = {:.2}% ({}/{})",
        all_sum["p50"].as_f64().unwrap(),
        all_sum["mean"].as_f64().unwrap(),
        dir_sum["p50"].as_f64().unwrap(),
        pro_sum["p50"].as_f64().unwrap(),
        (mode_a_direct_exact as f64 / mode_a_direct.max(1) as f64) * 100.0,
        mode_a_direct_exact,
        mode_a_direct,
    );

    json!({
        "n_evaluated": n,
        "mean_segments_used": mean_segs,
        "segment_histogram_1_2_3": &seg_hist[1..=3],
        "overall_ms": all_sum,
        "direct_plan_ms": dir_sum,
        "prose_bailout_ms": pro_sum,
        "mode_a_direct_exact": mode_a_direct_exact,
        "mode_a_direct_total": mode_a_direct,
        "mode_a_total": mode_a_total,
        "mode_a_precision": (mode_a_direct_exact as f64) / (mode_a_direct.max(1) as f64),
        "mode_b_abstain_tp": mode_b_abstain_tp,
        "mode_b_abstain_fired": mode_b_abstain_fired,
        "row0_trace_fingerprint": row0_trace_fp,
    })
}
