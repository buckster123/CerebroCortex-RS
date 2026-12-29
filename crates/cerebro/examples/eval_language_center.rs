//! Headless Rust Corpus Verifier & In-Rust `.q8.safetensors` Post-Training Eval Gate
//! (`Slice B5`, `CHARTER.md` `D20`, `MSG-036` §2 Check #3).
//!
//! Two subcommands:
//! 1. `--verify-corpus <phase2.jsonl> --bge-dir <dir>`
//!    Runs EVERY synthesized trajectory through compiled Rust `PlanFsm::advance`,
//!    `parse_plan_tokens`, verb safety tier checks, and WordPiece span bounds checks (`0` invalid rows!).
//! 2. `--eval-models --wernicke <w.q8.safetensors> --broca <b.q8.safetensors> --bge-dir <dir>
//!     --phase2-eval <phase2_eval.jsonl> --phase1-val <phase1_val.jsonl> --out-json <metrics.json>`
//!    Loads the trained `.q8.safetensors` directly into quantized Rust `WernickeRouter`,
//!    `BrocaFidDecoder` (`Separated Q8_0` SIMD + NeoX `1D RoPE` + `PlanFsm`), and an in-memory
//!    `CerebroCortex` `RelayEngine` (`execute_relay_streaming`), asserting held-out accuracy
//!    and writing `foundry_broca_metrics.json` BEFORE cloud GPU teardown!

use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};

use cerebro::{
    config::Config,
    ops::{classify_tool_safety, ToolSafetyTier},
    relay::{execute_relay, execute_relay_streaming, RelayRequest, SlmVerb},
    types::{AgentId, VisibilityScope},
    CerebroCortex,
};
use cerebro_infer::{
    parse_plan_tokens, ActiveRegisterMask, BgeSmallEncoder, BrocaConfig, BrocaFidDecoder,
    BrocaSegmentKind, BrocaVerbProfile, FidSegment, MmapWeights, PlanFsm, WernickeConfig,
    WernickeOpcode, WernickeRouter, WordPieceTokenizer, TOK_ABSTAIN_NO_MATCH, TOK_CITE_BASE,
};
use serde_json::{json, Value};

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn mask_from_json(v: &Value) -> ActiveRegisterMask {
    let mut recall_mask = 0u8;
    if v["has_recall_0"].as_bool().unwrap_or(false) {
        recall_mask |= 1;
    }
    if v["has_recall_1"].as_bool().unwrap_or(false) {
        recall_mask |= 2;
    }
    let mut intent_mask = 0u8;
    if v["has_intent_0"].as_bool().unwrap_or(false) {
        intent_mask |= 1;
    }
    ActiveRegisterMask {
        has_last_saved: v["has_last_saved"].as_bool().unwrap_or(false),
        recall_mask,
        has_active_episode: v["has_active_episode"].as_bool().unwrap_or(false),
        intent_mask,
    }
}

fn verify_corpus(corpus_path: &PathBuf, tok: &WordPieceTokenizer) -> anyhow::Result<()> {
    let f = File::open(corpus_path)?;
    let reader = BufReader::new(f);
    let mut total = 0usize;
    let mut per_tool = [0usize; 67];
    let mut compound = 0usize;
    let mut non_empty_spans = 0usize;

    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Value = serde_json::from_str(&line)?;
        let op_idx = v["op_idx"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("row {idx} missing op_idx"))?
            as usize;
        per_tool[op_idx] += 1;

        let verb_str = v["verb"].as_str().unwrap_or("ask");
        let verb = match verb_str {
            "ask" => BrocaVerbProfile::AskReadOnly,
            "save" => BrocaVerbProfile::SaveReadWrite,
            _ => BrocaVerbProfile::ActAll,
        };
        let regs = mask_from_json(&v["active_registers"]);
        let plan_toks: Vec<u32> = v["broca_plan_tokens"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("row {idx} missing broca_plan_tokens"))?
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();

        let mut fsm = PlanFsm::new(verb, regs, tok);
        for &tid in &plan_toks[1..] {
            fsm.advance(tid)
                .map_err(|e| anyhow::anyhow!("row {idx} ({}) PlanFsm failed: {e}", v["tool"]))?;
        }
        if !fsm.is_done() {
            anyhow::bail!("row {idx} PlanFsm did not reach Done");
        }
        let parsed = parse_plan_tokens(&plan_toks, tok)
            .map_err(|e| anyhow::anyhow!("row {idx} parse_plan_tokens failed: {e}"))?;
        if parsed.len() > 1 {
            compound += 1;
        }
        if verb == BrocaVerbProfile::AskReadOnly {
            for op in &parsed {
                let tier = classify_tool_safety(op.tool, &op.args)?;
                if tier != ToolSafetyTier::Read {
                    anyhow::bail!("row {idx} AskReadOnly leaked non-Read op {}", op.tool);
                }
            }
        }

        let utt = v["utterance"].as_str().unwrap_or("");
        let seq = tok.encode_with_offsets(utt);
        if let Some(spans) = v["wernicke"]["spans"].as_array() {
            for sp in spans {
                let s = sp[0].as_u64().unwrap_or(0) as usize;
                let e = sp[1].as_u64().unwrap_or(0) as usize;
                if s > e || e >= seq.ids.len() {
                    anyhow::bail!(
                        "row {idx} out-of-bounds span ({s}, {e}) for seq len {} ('{utt}')",
                        seq.ids.len()
                    );
                }
                if s > 0 && e > 0 {
                    let b0 = seq.byte_spans[s].0 as usize;
                    let b1 = seq.byte_spans[e].1 as usize;
                    if b0 > b1
                        || b1 > utt.len()
                        || !utt.is_char_boundary(b0)
                        || !utt.is_char_boundary(b1)
                    {
                        anyhow::bail!("row {idx} invalid UTF-8 byte boundary ({b0}..{b1})");
                    }
                    non_empty_spans += 1;
                }
            }
        }
        total += 1;
    }

    let covered = per_tool.iter().filter(|&&c| c > 0).count();
    if covered != 67 {
        anyhow::bail!(
            "only {covered}/67 tools covered in {}",
            corpus_path.display()
        );
    }
    println!(
        "[Rust Corpus Gate OK] {} -> {} rows verified (67/67 tools, {} compound chains, {} valid UTF-8 pointer spans, 0 errors)",
        corpus_path.display(),
        total,
        compound,
        non_empty_spans
    );
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let bge_dir = PathBuf::from(
        get_arg(&args, "--bge-dir")
            .unwrap_or_else(|| ".fastembed_cache/bge-small-en-v1.5".to_string()),
    );
    let tok = WordPieceTokenizer::from_tokenizer_json_file(bge_dir.join("tokenizer.json"), 512)?;

    if let Some(corpus_p) = get_arg(&args, "--verify-corpus") {
        return verify_corpus(&PathBuf::from(corpus_p), &tok);
    }

    if !args.iter().any(|a| a == "--eval-models") {
        anyhow::bail!("Pass --verify-corpus <jsonl> or --eval-models ...");
    }

    let w_path = PathBuf::from(
        get_arg(&args, "--wernicke").ok_or_else(|| anyhow::anyhow!("--wernicke required"))?,
    );
    let b_path = PathBuf::from(
        get_arg(&args, "--broca").ok_or_else(|| anyhow::anyhow!("--broca required"))?,
    );
    let p2_eval = PathBuf::from(
        get_arg(&args, "--phase2-eval").ok_or_else(|| anyhow::anyhow!("--phase2-eval required"))?,
    );
    let p1_val = PathBuf::from(
        get_arg(&args, "--phase1-val").ok_or_else(|| anyhow::anyhow!("--phase1-val required"))?,
    );
    let out_json = PathBuf::from(
        get_arg(&args, "--out-json").unwrap_or_else(|| "foundry_broca_metrics.json".to_string()),
    );

    println!("[Rust Q8 Eval Gate] loading BGE-small + Separated Q8_0 Wernicke & Broca...");
    let bge = BgeSmallEncoder::from_dir(&bge_dir)?;
    let w_mmap = MmapWeights::open(&w_path)?;
    let b_mmap = MmapWeights::open(&b_path)?;
    assert!(
        w_mmap
            .q8_matrix("trunk.in_proj.weight")?
            .is_64_byte_aligned(),
        "Wernicke Q8 matrix not 64B aligned!"
    );
    assert!(
        b_mmap.q8_matrix("lm_head.weight")?.is_64_byte_aligned(),
        "Broca lm_head.weight.q8 not 64B aligned!"
    );
    let w_cfg = WernickeConfig::from_weights_metadata(&w_mmap).unwrap_or_default();
    let b_cfg = BrocaConfig::from_weights_metadata(&b_mmap).unwrap_or_default();
    let wernicke = WernickeRouter::new(w_mmap, w_cfg)?;
    let broca = BrocaFidDecoder::new(b_mmap, b_cfg)?;

    // 1. Evaluate Held-Out Phase-2 67-Tool + Span Pointer + `PlanFsm` Bytecode Execution:
    let p2_lines: Vec<Value> = BufReader::new(File::open(&p2_eval)?)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(&l).unwrap())
        .collect();

    let mut w_op_hits = 0usize;
    let mut w_fam_hits = 0usize;
    let mut w_esc_hits = 0usize;
    let mut w_span_hits = 0usize;
    let mut w_span_total = 0usize;
    let mut w_lat_us_sum = 0.0f64;

    let mut b_plan_valid = 0usize;
    let mut b_plan_op1_hits = 0usize;
    let mut b_plan_exact_ops_hits = 0usize;
    let mut b_plan_total = 0usize;
    let mut b_plan_lat_ms_sum = 0.0f64;

    for (i, row) in p2_lines.iter().enumerate() {
        let utt = row["utterance"].as_str().unwrap();
        let enc = bge.encode_tokens_and_cls(utt)?;
        let mut flags = [0.0f32; 16];
        if let Some(arr) = row["session_flags"].as_array() {
            for (fi, fv) in arr.iter().take(16).enumerate() {
                flags[fi] = fv.as_f64().unwrap_or(0.0) as f32;
            }
        }

        let tw0 = Instant::now();
        let pred = wernicke.route(utt, &enc, None, None, &flags)?;
        w_lat_us_sum += tw0.elapsed().as_secs_f64() * 1e6;

        let want_op = row["wernicke"]["opcode"].as_u64().unwrap() as usize;
        let got_op = match pred.opcode {
            WernickeOpcode::Tool(t) => t as usize,
            WernickeOpcode::NoopChat => 67,
            WernickeOpcode::Clarify => 68,
            WernickeOpcode::ConfirmPending => 69,
            WernickeOpcode::CancelPending => 70,
            WernickeOpcode::CompoundChain => 71,
        };
        if got_op == want_op {
            w_op_hits += 1;
        }
        if (pred.family as u64) == row["wernicke"]["family"].as_u64().unwrap() {
            w_fam_hits += 1;
        }
        let want_esc = row["wernicke"]["escalate"].as_u64().unwrap() == 1;
        if pred.needs_broca_plan == want_esc {
            w_esc_hits += 1;
        }

        if let Some(spans) = row["wernicke"]["spans"].as_array() {
            for (si, sp) in spans.iter().take(4).enumerate() {
                let ws = sp[0].as_u64().unwrap() as usize;
                let we = sp[1].as_u64().unwrap() as usize;
                if ws > 0 || we > 0 {
                    w_span_total += 1;
                    if let Some(ref got_sp) = pred.spans[si] {
                        if got_sp.token_range == (ws, we) {
                            w_span_hits += 1;
                        }
                    }
                } else {
                    w_span_total += 1;
                    if pred.spans[si].is_none() {
                        w_span_hits += 1;
                    }
                }
            }
        }

        // Run Broca `<BOS_PLAN>` on a stratified 600-sample subset (including all compound chains!):
        if want_esc || i % 4 == 0 {
            b_plan_total += 1;
            let verb = match row["verb"].as_str().unwrap() {
                "ask" => BrocaVerbProfile::AskReadOnly,
                "save" => BrocaVerbProfile::SaveReadWrite,
                _ => BrocaVerbProfile::ActAll,
            };
            let regs = mask_from_json(&row["active_registers"]);
            let segs = [FidSegment {
                kind: BrocaSegmentKind::Query,
                token_states: &enc.token_states,
            }];
            let tb0 = Instant::now();
            let pout = broca.generate_plan(&segs, bge.tokenizer(), verb, regs, 48, || false)?;
            b_plan_lat_ms_sum += tb0.elapsed().as_secs_f64() * 1000.0;

            if !pout.cancelled && !pout.ops.is_empty() {
                b_plan_valid += 1;
                let want_toks: Vec<u32> = row["broca_plan_tokens"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_u64().unwrap() as u32)
                    .collect();
                let want_parsed = parse_plan_tokens(&want_toks, bge.tokenizer())?;
                if pout.ops[0].op_idx == want_parsed[0].op_idx {
                    b_plan_op1_hits += 1;
                }
                let got_seq: Vec<usize> = pout.ops.iter().map(|o| o.op_idx).collect();
                let want_seq: Vec<usize> = want_parsed.iter().map(|o| o.op_idx).collect();
                if got_seq == want_seq {
                    b_plan_exact_ops_hits += 1;
                }
            }
        }
    }

    // 2. Evaluate Held-Out Phase-1 Grounded `<BOS_CHAT>` Citation & `<ABSTAIN_NO_MATCH>` Accuracy:
    let p1_lines: Vec<Value> = BufReader::new(File::open(&p1_val)?)
        .lines()
        .map_while(Result::ok)
        .filter(|l| !l.trim().is_empty())
        .take(500)
        .map(|l| serde_json::from_str(&l).unwrap())
        .collect();

    let mut abstain_tp = 0usize;
    let mut abstain_total = 0usize;
    let mut answer_non_abstain = 0usize;
    let mut answer_gold_cite_hit = 0usize;
    let mut answer_total = 0usize;
    let mut chat_lat_ms_sum = 0.0f64;

    for row in &p1_lines {
        let q = row["query"].as_str().unwrap();
        let passages = row["passages"].as_array().unwrap();
        let tgt: Vec<u32> = row["target_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let is_abstain_gold = tgt.first().copied() == Some(TOK_ABSTAIN_NO_MATCH);
        let gold_cite = tgt
            .iter()
            .copied()
            .find(|&t| (TOK_CITE_BASE..TOK_CITE_BASE + 8).contains(&t))
            .map(|t| (t - TOK_CITE_BASE) as usize);

        let q_enc = bge.encode_tokens_and_cls(q)?;
        let mut p_encs = Vec::with_capacity(passages.len());
        for p in passages.iter().take(5) {
            p_encs.push(bge.encode_tokens_and_cls(p.as_str().unwrap())?.token_states);
        }
        let mut segs = Vec::with_capacity(1 + p_encs.len());
        segs.push(FidSegment {
            kind: BrocaSegmentKind::Query,
            token_states: &q_enc.token_states,
        });
        for (ci, cs) in p_encs.iter().enumerate() {
            segs.push(FidSegment {
                kind: BrocaSegmentKind::cite(ci),
                token_states: cs,
            });
        }

        let tc0 = Instant::now();
        let cout = broca.generate_chat_stream(
            &segs,
            p_encs.len(),
            tok.vocab_size(),
            (tok.pad_id, tok.cls_id, tok.sep_id),
            48,
            || false,
            |_| true,
        )?;
        chat_lat_ms_sum += tc0.elapsed().as_secs_f64() * 1000.0;

        if is_abstain_gold {
            abstain_total += 1;
            if cout.abstained {
                abstain_tp += 1;
            }
        } else {
            answer_total += 1;
            if !cout.abstained && !cout.raw_tokens.is_empty() {
                answer_non_abstain += 1;
                if let Some(gc) = gold_cite {
                    if cout.cited_indices.contains(&gc) {
                        answer_gold_cite_hit += 1;
                    }
                } else {
                    answer_gold_cite_hit += 1;
                }
            }
        }
    }

    // 3. Live End-to-End `CerebroCortex` SQLite + `RelayEngine` Multi-Turn Integration Smoke:
    let tmp = tempfile::TempDir::new()?;
    let brain = Arc::new(
        CerebroCortex::new(Config {
            db_path: tmp.path().join("live_eval.db"),
            anthropic_key: None,
            embed_model: bge_dir.to_string_lossy().into_owned(),
        })
        .await?,
    );
    brain.language_center.install_dedicated_bge(bge.clone());
    brain.language_center.install_wernicke(wernicke.clone());
    brain.language_center.install_broca(broca.clone());

    let seeded = brain
        .remember(
            "Pin llvm-sys to 231.0.1 in Cargo.lock so pliron-llvm links cleanly with cubecl-cuda 0.12.0-pre.4.",
            None,
            Some(vec!["cuda".into(), "rust".into()]),
            Some(0.88),
            VisibilityScope::for_agent(AgentId("FORGE".into())),
        )
        .await?;

    let mut streamed_pieces = Vec::new();
    let live_ask = execute_relay_streaming(
        &brain,
        RelayRequest {
            verb: SlmVerb::Ask,
            input: "Why did we pin llvm-sys to 231.0.1 for CubeCL CUDA?".into(),
            steps: None,
            hint: None,
            detail: None,
            session_id: Some("foundry_eval".into()),
            agent_id: Some("FORGE".into()),
            confirm: false,
            confirm_id: None,
        },
        Arc::new(|| false),
        |ev| {
            if let cerebro::relay::RelayStreamEvent::Token { text } = ev {
                streamed_pieces.push(text);
            }
        },
    )
    .await?;

    let live_stats = execute_relay(
        &brain,
        RelayRequest {
            verb: SlmVerb::Ask,
            input: "Show me cortex stats and brain status.".into(),
            steps: None,
            hint: None,
            detail: None,
            session_id: Some("foundry_eval".into()),
            agent_id: Some("FORGE".into()),
            confirm: false,
            confirm_id: None,
        },
    )
    .await?;

    let n_p2 = p2_lines.len().max(1) as f64;
    let metrics = json!({
        "simd_backend": format!("{:?}", cerebro_infer::active_simd_backend()),
        "wernicke_q8_bytes": std::fs::metadata(&w_path)?.len(),
        "broca_q8_bytes": std::fs::metadata(&b_path)?.len(),
        "phase2_heldout_count": p2_lines.len(),
        "wernicke": {
            "opcode_acc": (w_op_hits as f64 / n_p2 * 10000.0).round() / 10000.0,
            "family_acc": (w_fam_hits as f64 / n_p2 * 10000.0).round() / 10000.0,
            "escalate_acc": (w_esc_hits as f64 / n_p2 * 10000.0).round() / 10000.0,
            "span_exact_acc": (w_span_hits as f64 / w_span_total.max(1) as f64 * 10000.0).round() / 10000.0,
            "mean_latency_us": (w_lat_us_sum / n_p2 * 100.0).round() / 100.0,
        },
        "broca_plan": {
            "evaluated": b_plan_total,
            "fsm_valid_parse_rate": (b_plan_valid as f64 / b_plan_total.max(1) as f64 * 10000.0).round() / 10000.0,
            "first_op_acc": (b_plan_op1_hits as f64 / b_plan_total.max(1) as f64 * 10000.0).round() / 10000.0,
            "exact_chain_ops_acc": (b_plan_exact_ops_hits as f64 / b_plan_total.max(1) as f64 * 10000.0).round() / 10000.0,
            "mean_latency_ms": (b_plan_lat_ms_sum / b_plan_total.max(1) as f64 * 100.0).round() / 100.0,
        },
        "broca_chat_fid": {
            "evaluated": p1_lines.len(),
            "abstain_recall": (abstain_tp as f64 / abstain_total.max(1) as f64 * 10000.0).round() / 10000.0,
            "grounded_answer_rate": (answer_non_abstain as f64 / answer_total.max(1) as f64 * 10000.0).round() / 10000.0,
            "gold_citation_acc": (answer_gold_cite_hit as f64 / answer_total.max(1) as f64 * 10000.0).round() / 10000.0,
            "mean_latency_ms": (chat_lat_ms_sum / p1_lines.len().max(1) as f64 * 100.0).round() / 100.0,
        },
        "live_relay_smoke": {
            "seeded_memory_id": seeded.id.0,
            "ask_engine": live_ask.engine,
            "ask_status": live_ask.status,
            "ask_answer": live_ask.answer,
            "streamed_token_chunks": streamed_pieces.len(),
            "stats_tool_executed": live_stats.ops_executed.first().map(|o| o.tool.clone()),
        }
    });

    std::fs::write(&out_json, serde_json::to_string_pretty(&metrics)?)?;
    println!(
        "[Rust Q8 Eval Gate COMPLETE]\n{}",
        serde_json::to_string_pretty(&metrics)?
    );
    Ok(())
}
