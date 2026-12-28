//! Pure-Rust 12-Thread `AVX512_VNNI` Pre-Baker for `striatum-trm-v1` (`MSG-004` §A, `CHARTER.md` `D21`).
//!
//! Runs frozen production `Separated Q8_0` `BgeSmallEncoder` + `WernickeRouter` once across all
//! Phase-1 (`151,122` train + `2,000` val) and Phase-2 (`80,440` train + `2,310` eval) Language
//! Center JSONL trajectories and writes memory-mapped `.safetensors` shards directly to disk:
//! - `x_canvas_fp16`: `F16 [N, 16, 384]` (`~2.65 GiB` train, `~50.5 MiB` eval)
//! - `mode_ids`: `U8 [N]` (`0` = Mode A Plan, `1` = Mode B FiD Gate)
//! - `verb_ids`: `U8 [N]` (`0` = AskReadOnly, `1` = SaveReadWrite, `2` = ActAll)
//! - `reg_masks`: `U16 [N]` (`bit0=last_saved, bit1=active_ep, bits2..10=recall, bits10..14=intent`)
//! - `span_cite_mask`: `U8 [N]` (active `Span 0..3` bits in Mode A; active `Cite 0..7` bits in Mode B)
//! - `target_opcodes`: `U8 [N, 4]` (`0..67` tool index, padded with `67 = NOP`)
//! - `target_arg_srcs`: `U8 [N, 4, 4]` (`0..43` `StriatumArgSource` index, `255` = inactive)
//! - `target_fid`: `U8 [N, 9]` (`[0]` = abstain `0|1`; `[1..9]` = cite support `0|1`, `255` = pad)

use std::{
    collections::HashMap,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

use cerebro_infer::{
    ordered_tool_arg_positions, pool_span_boundary_reinforced, ActiveRegisterMask, BgeSmallEncoder,
    BrocaArgSlot, BrocaSafetyClass, MmapWeights, StriatumArgSource, WernickeConfig,
    WernickePrediction, WernickeRouter, WordPieceTokenizer, BGE_WORDPIECE_VOCAB_SIZE,
    BROCA_NUM_ARGS, BROCA_NUM_TOOLS, BROCA_TOOL_NAMES, BROCA_TOOL_SPECS, STRIATUM_ARG_POSITIONS,
    STRIATUM_DIM, STRIATUM_OPCODE_NOP, STRIATUM_SLOTS, TOK_ABSTAIN_NO_MATCH, TOK_ARG_BASE,
    TOK_BOOL_BASE, TOK_BOS_PLAN, TOK_CITE_BASE, TOK_END_OP, TOK_EOS, TOK_LINKTYPE_BASE,
    TOK_MEMTYPE_BASE, TOK_OP_BASE, TOK_REG_ACTIVE_EPISODE, TOK_REG_INTENT_BASE, TOK_REG_LAST_SAVED,
    TOK_REG_LITERAL, TOK_REG_RECALL_BASE, TOK_VIS_BASE,
};
use half::f16;
use serde_json::Value;

const CANVAS_FLOATS: usize = STRIATUM_SLOTS * STRIATUM_DIM; // 6144

struct BakedRow {
    canvas_f16: Vec<u16>, // [6144]
    mode_id: u8,
    verb_id: u8,
    reg_mask: u16,
    span_cite_mask: u8,
    target_opcodes: [u8; 4],
    target_arg_srcs: [[u8; 4]; 4],
    target_fid: [u8; 9],
}

enum RawInputRow {
    Phase1(String),
    Phase2(String),
}

fn default_model_cache_root() -> PathBuf {
    if let Ok(v) = std::env::var("CEREBRO_MODEL_DIR") {
        if !v.trim().is_empty() {
            return PathBuf::from(v.trim());
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".cache/cerebro-models")
}

fn load_bge_and_wernicke(cache_root: &Path) -> (BgeSmallEncoder, WernickeRouter) {
    let bge_dir = cache_root.join("bge-small-en-v1.5");
    let bge = BgeSmallEncoder::from_dir_with_matryoshka(&bge_dir, Some(STRIATUM_DIM))
        .unwrap_or_else(|e| panic!("failed to load BGE-small from {}: {e}", bge_dir.display()));

    let w_path = cache_root.join("wernicke-v1/model.q8.safetensors");
    let w_mmap = MmapWeights::open(&w_path)
        .unwrap_or_else(|e| panic!("failed to open Wernicke from {}: {e}", w_path.display()));
    let w_cfg = WernickeConfig::from_weights_metadata(&w_mmap).unwrap_or_default();
    let wernicke = WernickeRouter::new(w_mmap, w_cfg)
        .unwrap_or_else(|e| panic!("failed to init WernickeRouter: {e}"));
    (bge, wernicke)
}

fn normalize_text_for_span_match(s: &str) -> String {
    s.trim()
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '.' | ',' | ';' | ':'))
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn op_produces_memory_id(op_idx: usize) -> bool {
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

fn op_produces_save_id(op_idx: usize) -> bool {
    matches!(
        BROCA_TOOL_NAMES[op_idx],
        "remember"
            | "memory_store"
            | "session_save"
            | "store_intention"
            | "store_procedure"
            | "create_schema"
    )
}

fn op_produces_recall_id(op_idx: usize) -> bool {
    matches!(
        BROCA_TOOL_NAMES[op_idx],
        "recall" | "memory_search" | "session_recall"
    )
}

fn op_produces_episode_id(op_idx: usize) -> bool {
    BROCA_TOOL_NAMES[op_idx] == "episode_start"
}

fn decode_plan_targets(
    plan_tokens: &[u32],
    pred: &WernickePrediction,
    utterance: &str,
    tokenizer: &WordPieceTokenizer,
    initial_regs: ActiveRegisterMask,
) -> ([u8; 4], [[u8; 4]; 4]) {
    let mut sim_has_last_saved = initial_regs.has_last_saved;
    let mut sim_has_active_ep = initial_regs.has_active_episode;
    let mut sim_recall_mask = initial_regs.recall_mask;
    let mut sim_intent_mask = initial_regs.intent_mask;
    let mut target_ops = [STRIATUM_OPCODE_NOP as u8; 4];
    let mut target_args = [[255u8; 4]; 4];

    let norm_spans: [Option<String>; 4] = std::array::from_fn(|k| {
        pred.spans[k]
            .as_ref()
            .map(|sp| normalize_text_for_span_match(&sp.text))
            .filter(|s| !s.is_empty())
    });
    let any_span_present = norm_spans.iter().any(Option::is_some);
    let norm_utterance = normalize_text_for_span_match(utterance);

    let mut i = 0usize;
    if plan_tokens.first().copied() == Some(TOK_BOS_PLAN) {
        i += 1;
    }

    let mut step_idx = 0usize;
    let mut prior_ops: Vec<usize> = Vec::with_capacity(4);

    while i < plan_tokens.len() && step_idx < 4 {
        let tok = plan_tokens[i];
        i += 1;
        if tok == TOK_EOS {
            break;
        }
        if !(TOK_OP_BASE..TOK_OP_BASE + BROCA_NUM_TOOLS as u32).contains(&tok) {
            break;
        }
        let op_idx = (tok - TOK_OP_BASE) as usize;
        target_ops[step_idx] = op_idx as u8;

        let mut slot_sources: [Option<StriatumArgSource>; BROCA_NUM_ARGS] = [None; BROCA_NUM_ARGS];

        while i < plan_tokens.len() {
            let atok = plan_tokens[i];
            i += 1;
            if atok == TOK_END_OP {
                break;
            }
            if !(TOK_ARG_BASE..TOK_ARG_BASE + BROCA_NUM_ARGS as u32).contains(&atok) {
                break;
            }
            let slot_idx = (atok - TOK_ARG_BASE) as usize;
            let Some(slot) = BrocaArgSlot::from_index(slot_idx) else {
                break;
            };
            if i >= plan_tokens.len() {
                break;
            }

            let vtok = plan_tokens[i];
            let src = if (TOK_MEMTYPE_BASE..TOK_MEMTYPE_BASE + 6).contains(&vtok) {
                i += 1;
                StriatumArgSource::MemType((vtok - TOK_MEMTYPE_BASE) as u8)
            } else if (TOK_LINKTYPE_BASE..TOK_LINKTYPE_BASE + 9).contains(&vtok) {
                i += 1;
                StriatumArgSource::LinkType((vtok - TOK_LINKTYPE_BASE) as u8)
            } else if (TOK_VIS_BASE..TOK_VIS_BASE + 3).contains(&vtok) {
                i += 1;
                StriatumArgSource::Visibility((vtok - TOK_VIS_BASE) as u8)
            } else if (TOK_BOOL_BASE..TOK_BOOL_BASE + 2).contains(&vtok) {
                i += 1;
                StriatumArgSource::BoolVal(vtok == TOK_BOOL_BASE)
            } else if vtok == TOK_REG_LAST_SAVED {
                i += 1;
                if let Some(j) = prior_ops
                    .iter()
                    .enumerate()
                    .take(3)
                    .rev()
                    .find_map(|(j, &po)| op_produces_save_id(po).then_some(j))
                {
                    StriatumArgSource::StepOut(j as u8)
                } else if sim_has_last_saved {
                    StriatumArgSource::LastSaved
                } else {
                    StriatumArgSource::NeedsBrocaProse
                }
            } else if (TOK_REG_RECALL_BASE..TOK_REG_RECALL_BASE + 8).contains(&vtok) {
                i += 1;
                let k = (vtok - TOK_REG_RECALL_BASE) as u8;
                if k == 0 {
                    if let Some(j) = prior_ops
                        .iter()
                        .enumerate()
                        .take(3)
                        .rev()
                        .find_map(|(j, &po)| op_produces_recall_id(po).then_some(j))
                    {
                        StriatumArgSource::StepOut(j as u8)
                    } else if (sim_recall_mask & 1) != 0 {
                        StriatumArgSource::Recall(0)
                    } else {
                        StriatumArgSource::NeedsBrocaProse
                    }
                } else if (sim_recall_mask & (1u8 << k)) != 0 {
                    StriatumArgSource::Recall(k)
                } else if let Some(j) = prior_ops
                    .iter()
                    .enumerate()
                    .take(3)
                    .rev()
                    .find_map(|(j, &po)| op_produces_memory_id(po).then_some(j))
                {
                    StriatumArgSource::StepOut(j as u8)
                } else {
                    StriatumArgSource::NeedsBrocaProse
                }
            } else if vtok == TOK_REG_ACTIVE_EPISODE {
                i += 1;
                if let Some(j) = prior_ops
                    .iter()
                    .enumerate()
                    .take(3)
                    .rev()
                    .find_map(|(j, &po)| op_produces_episode_id(po).then_some(j))
                {
                    StriatumArgSource::StepOut(j as u8)
                } else if sim_has_active_ep {
                    StriatumArgSource::ActiveEpisode
                } else {
                    StriatumArgSource::NeedsBrocaProse
                }
            } else if (TOK_REG_INTENT_BASE..TOK_REG_INTENT_BASE + 4).contains(&vtok) {
                i += 1;
                let k = (vtok - TOK_REG_INTENT_BASE) as u8;
                if (sim_intent_mask & (1u8 << k)) != 0 {
                    StriatumArgSource::Intent(k)
                } else if let Some(j) = prior_ops
                    .iter()
                    .enumerate()
                    .take(3)
                    .rev()
                    .find_map(|(j, &po)| op_produces_memory_id(po).then_some(j))
                {
                    StriatumArgSource::StepOut(j as u8)
                } else {
                    StriatumArgSource::NeedsBrocaProse
                }
            } else {
                if vtok == TOK_REG_LITERAL {
                    i += 1;
                }
                let start = i;
                while i < plan_tokens.len() && (plan_tokens[i] as usize) < BGE_WORDPIECE_VOCAB_SIZE
                {
                    i += 1;
                }
                let compact = matches!(
                    slot,
                    BrocaArgSlot::Tag
                        | BrocaArgSlot::FilePath
                        | BrocaArgSlot::Salience
                        | BrocaArgSlot::MaxLlmCalls
                        | BrocaArgSlot::Limit
                        | BrocaArgSlot::Src
                        | BrocaArgSlot::Dst
                        | BrocaArgSlot::MemoryId
                        | BrocaArgSlot::EpisodeId
                );
                let decoded = tokenizer.decode_arg_text(&plan_tokens[start..i], compact);
                let norm_dec = normalize_text_for_span_match(&decoded);

                let matched_span = norm_spans.iter().enumerate().find_map(|(k, sp_opt)| {
                    let sp = sp_opt.as_ref()?;
                    if sp == &norm_dec
                        || (!norm_dec.is_empty()
                            && (sp.contains(&norm_dec) || norm_dec.contains(sp))
                            && sp.len().min(norm_dec.len()) * 5 >= sp.len().max(norm_dec.len()) * 4)
                    {
                        Some(k as u8)
                    } else {
                        None
                    }
                });

                if matches!(
                    slot,
                    BrocaArgSlot::Src
                        | BrocaArgSlot::Dst
                        | BrocaArgSlot::MemoryId
                        | BrocaArgSlot::EpisodeId
                ) {
                    StriatumArgSource::NeedsBrocaProse
                } else if let Some(k) = matched_span {
                    StriatumArgSource::WernickeSpan(k)
                } else if !any_span_present
                    && !norm_utterance.is_empty()
                    && norm_dec == norm_utterance
                    && matches!(
                        slot,
                        BrocaArgSlot::Query | BrocaArgSlot::Content | BrocaArgSlot::Title
                    )
                {
                    StriatumArgSource::WernickeSpan(0)
                } else {
                    StriatumArgSource::NeedsBrocaProse
                }
            };

            slot_sources[slot_idx] = Some(src);
        }

        let positions = ordered_tool_arg_positions(op_idx);
        for (pos_idx, &(slot, is_req)) in positions.iter().take(STRIATUM_ARG_POSITIONS).enumerate()
        {
            let chosen = match slot_sources[slot as usize] {
                Some(s) => s,
                None if !is_req => StriatumArgSource::DefaultOmit,
                None => StriatumArgSource::NeedsBrocaProse,
            };
            target_args[step_idx][pos_idx] = chosen.index() as u8;
        }

        prior_ops.push(op_idx);
        match BROCA_TOOL_NAMES[op_idx] {
            "remember" | "memory_store" | "session_save" | "store_intention"
            | "store_procedure" | "create_schema" => {
                sim_has_last_saved = true;
                if BROCA_TOOL_NAMES[op_idx] == "store_intention" {
                    sim_intent_mask |= 1;
                }
            }
            "recall" | "memory_search" | "session_recall" => {
                sim_recall_mask |= 1;
            }
            "episode_start" => sim_has_active_ep = true,
            "episode_end" => sim_has_active_ep = false,
            "list_intentions" => sim_intent_mask |= 1,
            _ => {}
        }
        step_idx += 1;
    }

    (target_ops, target_args)
}

fn bake_phase1_row(line: &str, bge: &BgeSmallEncoder) -> Option<BakedRow> {
    let v: Value = serde_json::from_str(line).ok()?;
    let query = v["query"].as_str()?.trim();
    if query.is_empty() {
        return None;
    }
    let passages = v["passages"].as_array()?;
    let target_ids = v["target_ids"].as_array()?;

    let mut canvas = vec![0.0f32; CANVAS_FLOATS];
    let q_emb = bge.embed_one(query).ok()?;
    canvas[..STRIATUM_DIM].copy_from_slice(&q_emb);

    let cite_cap = passages.len().min(8);
    let mut cite_mask = 0u8;
    for c in 0..cite_cap {
        if let Some(p_str) = passages[c].as_str() {
            if let Ok(c_emb) = bge.embed_one(p_str) {
                canvas[(1 + c) * STRIATUM_DIM..(2 + c) * STRIATUM_DIM].copy_from_slice(&c_emb);
                cite_mask |= 1u8 << c;
            }
        }
    }

    let is_abstain = v["kind"].as_str() == Some("abstain")
        || target_ids
            .iter()
            .any(|t| t.as_u64() == Some(u64::from(TOK_ABSTAIN_NO_MATCH)));

    let mut target_fid = [255u8; 9];
    target_fid[0] = u8::from(is_abstain);
    for c in 0..cite_cap {
        let cite_tok = u64::from(TOK_CITE_BASE) + (c as u64);
        let is_cited = !is_abstain && target_ids.iter().any(|t| t.as_u64() == Some(cite_tok));
        target_fid[1 + c] = u8::from(is_cited);
    }

    let canvas_f16: Vec<u16> = canvas
        .into_iter()
        .map(|x| f16::from_f32(x).to_bits())
        .collect();
    Some(BakedRow {
        canvas_f16,
        mode_id: 1,
        verb_id: 0,
        reg_mask: 0,
        span_cite_mask: cite_mask,
        target_opcodes: [STRIATUM_OPCODE_NOP as u8; 4],
        target_arg_srcs: [[255u8; 4]; 4],
        target_fid,
    })
}

fn bake_phase2_row(
    line: &str,
    bge: &BgeSmallEncoder,
    wernicke: &WernickeRouter,
) -> Option<BakedRow> {
    let v: Value = serde_json::from_str(line).ok()?;
    let utterance = v["utterance"].as_str()?.trim();
    if utterance.is_empty() {
        return None;
    }
    let verb_id = match v["verb"].as_str().unwrap_or("act") {
        "ask" => 0u8,
        "save" => 1u8,
        _ => 2u8,
    };

    let ar = &v["active_registers"];
    let has_last_saved = ar["has_last_saved"].as_bool().unwrap_or(false);
    let has_active_ep = ar["has_active_episode"].as_bool().unwrap_or(false);
    let mut recall_mask = 0u8;
    for k in 0..8 {
        let key = format!("has_recall_{k}");
        if ar[&key].as_bool().unwrap_or(false) {
            recall_mask |= 1u8 << k;
        }
    }
    let mut intent_mask = 0u8;
    for k in 0..4 {
        let key = format!("has_intent_{k}");
        if ar[&key].as_bool().unwrap_or(false) {
            intent_mask |= 1u8 << k;
        }
    }
    let reg_mask: u16 = u16::from(has_last_saved)
        | (u16::from(has_active_ep) << 1)
        | (u16::from(recall_mask) << 2)
        | (u16::from(intent_mask) << 10);

    let mut session_flags = [0.0f32; 16];
    if let Some(sf_arr) = v["session_flags"].as_array() {
        for (i, fv) in sf_arr.iter().take(16).enumerate() {
            session_flags[i] = fv.as_f64().unwrap_or(0.0) as f32;
        }
    }

    let encoded = bge.encode_tokens_and_cls(utterance).ok()?;
    let pred = wernicke
        .route(utterance, &encoded, None, None, &session_flags)
        .ok()?;

    let mut canvas = vec![0.0f32; CANVAS_FLOATS];
    // Slot 0: H_query
    canvas[..STRIATUM_DIM].copy_from_slice(&encoded.cls_norm);

    // Slots 1..=4: Boundary-reinforced mean span pooling
    let mut span_mask = 0u8;
    for s_idx in 0..4 {
        if let Some(ref sp) = pred.spans[s_idx] {
            if !sp.text.trim().is_empty() {
                pool_span_boundary_reinforced(
                    &encoded.token_states,
                    STRIATUM_DIM,
                    sp.token_range.0,
                    sp.token_range.1,
                    &mut canvas[(1 + s_idx) * STRIATUM_DIM..(2 + s_idx) * STRIATUM_DIM],
                );
                span_mask |= 1u8 << s_idx;
            }
        }
    }

    // Embed optional `chat_passages` into active register slots `5..=11`
    let mut passage_embs: Vec<Vec<f32>> = Vec::new();
    if let Some(cp_arr) = v["chat_passages"].as_array() {
        for pv in cp_arr.iter().take(6) {
            if let Some(ps) = pv.as_str() {
                if let Ok(pe) = bge.embed_one(ps) {
                    passage_embs.push(pe);
                }
            }
        }
    }

    // Slot 5: `$LAST_SAVED` + `$ACTIVE_EPISODE`
    {
        let slot5 = &mut canvas[5 * STRIATUM_DIM..6 * STRIATUM_DIM];
        if has_last_saved {
            if let Some(pe) = passage_embs.last() {
                slot5.copy_from_slice(pe);
            }
        }
        slot5[0] += if has_last_saved { 0.5 } else { -0.5 };
        slot5[1] += if has_active_ep { 0.5 } else { -0.5 };
    }

    // Slots 6..=10: `$RECALL_0..4`, Slot 11: `$INTENT_0` or `$RECALL_5`
    for r_idx in 0..5 {
        if (recall_mask & (1u8 << r_idx)) != 0 {
            if let Some(pe) = passage_embs.get(r_idx % passage_embs.len().max(1)) {
                canvas[(6 + r_idx) * STRIATUM_DIM..(7 + r_idx) * STRIATUM_DIM].copy_from_slice(pe);
            }
        }
    }
    if (intent_mask & 1) != 0 || (recall_mask & (1u8 << 5)) != 0 {
        if let Some(pe) = passage_embs.first() {
            canvas[11 * STRIATUM_DIM..12 * STRIATUM_DIM].copy_from_slice(pe);
        }
    }

    // Slots 12..=15: Wernicke coarse 72-op confusion logits + session flags + step prior
    for step in 0..4 {
        let dst = &mut canvas[(12 + step) * STRIATUM_DIM..(13 + step) * STRIATUM_DIM];
        let n_copy = pred.opcode_logits.len().min(72);
        dst[..n_copy].copy_from_slice(&pred.opcode_logits[..n_copy]);
        dst[72..88].copy_from_slice(&session_flags);
        dst[88 + step] = 1.0;
    }

    let plan_toks: Vec<u32> = v["broca_plan_tokens"]
        .as_array()?
        .iter()
        .filter_map(|x| x.as_u64().map(|u| u as u32))
        .collect();
    let (target_opcodes, target_arg_srcs) = decode_plan_targets(
        &plan_toks,
        &pred,
        utterance,
        bge.tokenizer(),
        ActiveRegisterMask {
            has_last_saved,
            recall_mask,
            has_active_episode: has_active_ep,
            intent_mask,
        },
    );
    let mut eff_verb = verb_id;
    for &op in &target_opcodes {
        if (op as usize) < BROCA_NUM_TOOLS {
            let min_v = match BROCA_TOOL_SPECS[op as usize].safety {
                BrocaSafetyClass::Read => 0u8,
                BrocaSafetyClass::Write => 1u8,
                BrocaSafetyClass::Guarded => 2u8,
            };
            eff_verb = eff_verb.max(min_v);
        }
    }

    let canvas_f16: Vec<u16> = canvas
        .into_iter()
        .map(|x| f16::from_f32(x).to_bits())
        .collect();
    Some(BakedRow {
        canvas_f16,
        mode_id: 0,
        verb_id: eff_verb,
        reg_mask,
        span_cite_mask: span_mask,
        target_opcodes,
        target_arg_srcs,
        target_fid: [255u8; 9],
    })
}

fn read_single_jsonl(is_p1: bool, path: &Path, max_rows: Option<usize>) -> Vec<RawInputRow> {
    let mut rows = Vec::new();
    let f = File::open(path).unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
    let reader = BufReader::new(f);
    let mut count = 0usize;
    for line in reader.lines() {
        let l = line.expect("valid UTF-8 JSONL line");
        if l.trim().is_empty() {
            continue;
        }
        if is_p1 {
            rows.push(RawInputRow::Phase1(l));
        } else {
            rows.push(RawInputRow::Phase2(l));
        }
        count += 1;
        if max_rows.is_some_and(|m| count >= m) {
            break;
        }
    }
    rows
}

fn read_split_rows(p1_path: &Path, p2_path: &Path, max_rows: Option<usize>) -> Vec<RawInputRow> {
    let mut rows = read_single_jsonl(true, p1_path, max_rows);
    rows.extend(read_single_jsonl(false, p2_path, max_rows));
    rows
}

fn bake_shard_parallel(raw_rows: &[RawInputRow], cache_root: &Path, out_path: &Path, label: &str) {
    let total = raw_rows.len();
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    println!(
        "[Prebake {label}] baking {total} rows across {n_threads} Zen 5 threads -> {}",
        out_path.display()
    );

    let t0 = Instant::now();
    let cursor = AtomicUsize::new(0);
    let done_counter = AtomicUsize::new(0);
    let chunk_size = 128usize;

    let mut results: Vec<Option<BakedRow>> = (0..total).map(|_| None).collect();
    // Split output into disjoint chunks of 128 via unsafe-free index collection per thread:
    let indexed_out: std::sync::Mutex<Vec<(usize, Vec<Option<BakedRow>>)>> =
        std::sync::Mutex::new(Vec::with_capacity(total.div_ceil(chunk_size)));

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            s.spawn(|| {
                // Dedicated per-thread `ScratchArena` (sharing OS page-cache `mmap` weights, `0` overflow allocs!)
                let (bge_t, wernicke_t) = load_bge_and_wernicke(cache_root);
                loop {
                    let start = cursor.fetch_add(chunk_size, Ordering::Relaxed);
                    if start >= total {
                        break;
                    }
                    let end = (start + chunk_size).min(total);
                    let mut local = Vec::with_capacity(end - start);
                    for item in &raw_rows[start..end] {
                        let baked = match item {
                            RawInputRow::Phase1(line) => bake_phase1_row(line, &bge_t),
                            RawInputRow::Phase2(line) => bake_phase2_row(line, &bge_t, &wernicke_t),
                        };
                        local.push(baked);
                    }
                    let finished =
                        done_counter.fetch_add(end - start, Ordering::Relaxed) + (end - start);
                    if finished.is_multiple_of(16_384) || finished == total {
                        let secs = t0.elapsed().as_secs_f64().max(1e-3);
                        println!(
                            "  [{label}] {finished}/{total} ({:.1}%, {:.0} rows/s, {:.1}s)",
                            (finished as f64 / total as f64) * 100.0,
                            finished as f64 / secs,
                            secs
                        );
                    }
                    indexed_out.lock().unwrap().push((start, local));
                }
            });
        }
    });

    for (start, chunk) in indexed_out.into_inner().unwrap() {
        for (offset, row) in chunk.into_iter().enumerate() {
            results[start + offset] = row;
        }
    }

    let valid: Vec<BakedRow> = results.into_iter().flatten().collect();
    let n = valid.len();
    println!(
        "[Prebake {label}] streaming {n} valid rows to 64B-aligned .safetensors ({:.1}s bake)...",
        t0.elapsed().as_secs_f64()
    );

    write_streaming_safetensors(&valid, out_path);
}

fn write_streaming_safetensors(rows: &[BakedRow], out_path: &Path) {
    let n = rows.len();
    let canvas_bytes = n * CANVAS_FLOATS * 2;
    let reg_bytes = n * 2;
    let mode_bytes = n;
    let verb_bytes = n;
    let mask_bytes = n;
    let op_bytes = n * 4;
    let arg_bytes = n * 16;
    let fid_bytes = n * 9;

    // `safetensors` strictly forbids gaps between `data_offsets`; order decreasing by element
    // alignment (`F16` -> `U16` -> `U8`) after a 64-byte-padded header (`gotchas.md`).
    let specs: Vec<(&str, &str, Vec<usize>, usize)> = vec![
        (
            "x_canvas_fp16",
            "F16",
            vec![n, STRIATUM_SLOTS, STRIATUM_DIM],
            canvas_bytes,
        ),
        ("reg_masks", "U16", vec![n], reg_bytes),
        ("mode_ids", "U8", vec![n], mode_bytes),
        ("verb_ids", "U8", vec![n], verb_bytes),
        ("span_cite_mask", "U8", vec![n], mask_bytes),
        ("target_opcodes", "U8", vec![n, 4], op_bytes),
        ("target_arg_srcs", "U8", vec![n, 4, 4], arg_bytes),
        ("target_fid", "U8", vec![n, 9], fid_bytes),
    ];

    let mut header_map = serde_json::Map::new();
    let mut meta = serde_json::Map::new();
    meta.insert("format".into(), Value::String("striatum_prebake_v1".into()));
    meta.insert("rows".into(), Value::String(n.to_string()));
    header_map.insert("__metadata__".into(), Value::Object(meta));

    let mut cur_off = 0usize;
    for (name, dtype, shape, byte_len) in &specs {
        let start = cur_off;
        let end = start + *byte_len;
        cur_off = end;
        header_map.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }

    let mut hdr_bytes = serde_json::to_vec(&Value::Object(header_map)).unwrap();
    let pad = (64 - ((8 + hdr_bytes.len()) % 64)) % 64;
    hdr_bytes.resize(hdr_bytes.len() + pad, b' ');

    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let tmp_path = out_path.with_extension("tmp.safetensors");
    let file = File::create(&tmp_path).unwrap();
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, file);
    w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
        .unwrap();
    w.write_all(&hdr_bytes).unwrap();

    let mut written = 0usize;

    // 0: x_canvas_fp16
    for r in rows {
        let bytes: &[u8] = bytemuck::cast_slice(&r.canvas_f16);
        w.write_all(bytes).unwrap();
        written += bytes.len();
    }
    // 1: reg_masks
    for r in rows {
        w.write_all(&r.reg_mask.to_le_bytes()).unwrap();
        written += 2;
    }
    // 2: mode_ids
    for r in rows {
        w.write_all(&[r.mode_id]).unwrap();
        written += 1;
    }
    // 3: verb_ids
    for r in rows {
        w.write_all(&[r.verb_id]).unwrap();
        written += 1;
    }
    // 4: span_cite_mask
    for r in rows {
        w.write_all(&[r.span_cite_mask]).unwrap();
        written += 1;
    }
    // 5: target_opcodes
    for r in rows {
        w.write_all(&r.target_opcodes).unwrap();
        written += 4;
    }
    // 6: target_arg_srcs
    for r in rows {
        for step_a in &r.target_arg_srcs {
            w.write_all(step_a).unwrap();
            written += 4;
        }
    }
    // 7: target_fid
    for r in rows {
        w.write_all(&r.target_fid).unwrap();
        written += 9;
    }

    w.flush().unwrap();
    drop(w);
    std::fs::rename(&tmp_path, out_path).unwrap();

    // Summary stats across the baked shard
    let mut src_hist: HashMap<u8, usize> = HashMap::new();
    let mut mode_a_count = 0usize;
    let mut abstain_count = 0usize;
    for r in rows {
        if r.mode_id == 0 {
            mode_a_count += 1;
            for step_a in &r.target_arg_srcs {
                for &src in step_a {
                    if src != 255 {
                        *src_hist.entry(src).or_insert(0) += 1;
                    }
                }
            }
        } else if r.target_fid[0] == 1 {
            abstain_count += 1;
        }
    }
    let step_out_uses: usize = (39u8..=41).filter_map(|k| src_hist.get(&k)).sum();
    let span_uses: usize = (0u8..=3).filter_map(|k| src_hist.get(&k)).sum();
    let reg_uses: usize = (4u8..=17).filter_map(|k| src_hist.get(&k)).sum();
    let enum_uses: usize = (18u8..=37).filter_map(|k| src_hist.get(&k)).sum();
    let prose_uses = src_hist.get(&42).copied().unwrap_or(0);
    println!(
        "[Prebake Summary] {} ({:.2} MiB): total={} mode_a={} mode_b={} (abstain={}) | arg_srcs: span={} reg={} enum={} step_out_dag={} broca_prose={}",
        out_path.display(),
        (written as f64) / (1024.0 * 1024.0),
        n,
        mode_a_count,
        n - mode_a_count,
        abstain_count,
        span_uses,
        reg_uses,
        enum_uses,
        step_out_uses,
        prose_uses
    );
}

fn write_tool_grammar_json(out_path: &Path) {
    let mut tools = Vec::with_capacity(BROCA_NUM_TOOLS);
    for op_idx in 0..BROCA_NUM_TOOLS {
        let spec = BROCA_TOOL_SPECS[op_idx];
        let safety_min_verb = match spec.safety {
            BrocaSafetyClass::Read => 0u8,
            BrocaSafetyClass::Write => 1u8,
            BrocaSafetyClass::Guarded => 2u8,
        };
        let reg_effect = match BROCA_TOOL_NAMES[op_idx] {
            "store_intention" => "save_and_intent0",
            "remember" | "memory_store" | "session_save" | "store_procedure" | "create_schema" => {
                "save"
            }
            "recall" | "memory_search" | "session_recall" => "recall0",
            "episode_start" => "ep_start",
            "episode_end" => "ep_end",
            "list_intentions" => "intent0",
            _ => "none",
        };
        let positions = ordered_tool_arg_positions(op_idx);
        let mut pos_list = Vec::with_capacity(STRIATUM_ARG_POSITIONS);
        for &(slot, is_req) in positions.iter().take(STRIATUM_ARG_POSITIONS) {
            let kind_code = match slot {
                BrocaArgSlot::MemoryType => "mem_type",
                BrocaArgSlot::LinkType => "link_type",
                BrocaArgSlot::Visibility => "visibility",
                BrocaArgSlot::Success => "bool",
                BrocaArgSlot::Query
                | BrocaArgSlot::Content
                | BrocaArgSlot::Title
                | BrocaArgSlot::Tag
                | BrocaArgSlot::FilePath
                | BrocaArgSlot::Salience
                | BrocaArgSlot::MaxLlmCalls
                | BrocaArgSlot::Limit => "text",
                BrocaArgSlot::Src | BrocaArgSlot::Dst | BrocaArgSlot::MemoryId => "entity_ref",
                BrocaArgSlot::EpisodeId => "episode_ref",
            };
            let fallback_span0 = matches!(
                slot,
                BrocaArgSlot::Query | BrocaArgSlot::Content | BrocaArgSlot::Title
            );
            pos_list.push(serde_json::json!({
                "required": is_req,
                "kind": kind_code,
                "fallback_span0": fallback_span0,
            }));
        }
        tools.push(serde_json::json!({
            "op_idx": op_idx,
            "name": BROCA_TOOL_NAMES[op_idx],
            "min_verb": safety_min_verb,
            "produces_mem_id": op_produces_memory_id(op_idx),
            "produces_ep_id": op_produces_episode_id(op_idx),
            "reg_effect": reg_effect,
            "positions": pos_list,
        }));
    }
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(
        out_path,
        serde_json::to_vec_pretty(&serde_json::json!({ "tools": tools })).unwrap(),
    )
    .unwrap();
}

fn main() {
    let mut data_dir = PathBuf::from("/fast/broca-foundry/data");
    let mut out_dir = PathBuf::from("/fast/striatum-foundry");
    let mut max_rows: Option<usize> = None;
    let mut eval_only = false;
    let mut train_only = false;
    let mut phase2_train_only = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--data-dir" => data_dir = PathBuf::from(args.next().expect("--data-dir value")),
            "--out-dir" => out_dir = PathBuf::from(args.next().expect("--out-dir value")),
            "--eval-only" => eval_only = true,
            "--train-only" => train_only = true,
            "--phase2-train-only" => phase2_train_only = true,
            "--max-rows" => {
                max_rows = Some(
                    args.next()
                        .expect("--max-rows value")
                        .parse()
                        .expect("integer"),
                )
            }
            other => panic!("unknown argument: {other}"),
        }
    }

    write_tool_grammar_json(&out_dir.join("tool_grammar.json"));
    let cache_root = default_model_cache_root();
    // Validate model cache paths upfront
    let _ = load_bge_and_wernicke(&cache_root);

    if phase2_train_only {
        let p2_raw = read_single_jsonl(false, &data_dir.join("phase2_train.jsonl"), max_rows);
        bake_shard_parallel(
            &p2_raw,
            &cache_root,
            &out_dir.join("train_mode_a_canvas.safetensors"),
            "TRAIN_MODE_A",
        );
        return;
    }

    if !train_only {
        let eval_raw = read_split_rows(
            &data_dir.join("phase1_val.jsonl"),
            &data_dir.join("phase2_eval.jsonl"),
            max_rows,
        );
        bake_shard_parallel(
            &eval_raw,
            &cache_root,
            &out_dir.join("eval_canvas.safetensors"),
            "EVAL",
        );
    }

    if !eval_only {
        let train_raw = read_split_rows(
            &data_dir.join("phase1_train.jsonl"),
            &data_dir.join("phase2_train.jsonl"),
            max_rows,
        );
        bake_shard_parallel(
            &train_raw,
            &cache_root,
            &out_dir.join("train_canvas.safetensors"),
            "TRAIN",
        );
    }
}
