//! Slice `B2` (`CHARTER.md` `D20`, `RFC-BROCA-01` §3–§4, `MSG-034` #3 & #5) —
//! Pure-Rust `BrocaFidDecoder` (`Separated Q8_0` tied `[30656, d_model]` `lm_head.weight`,
//! pre-projected FiD `Cross-KV`, incremental GQA `1D RoPE` `BrocaKvCache` parity, per-token
//! cancellation) and compile-time `PlanFsm` bytecode logit masker (`1,200` randomized logit
//! walks with `0` invalid parses, `0` non-`Read` leaks under `AskReadOnly`, and `0` dangling
//! coreference registers).

use std::{
    collections::HashMap,
    sync::atomic::{AtomicUsize, Ordering},
};

use cerebro_infer::{
    pack_safetensors_bytes_to_q8, parse_plan_tokens, ActiveRegisterMask, BrocaConfig,
    BrocaFidDecoder, BrocaSafetyClass, BrocaSegmentKind, BrocaVerbProfile, FidSegment, MmapWeights,
    PlanFsm, WordPieceTokenizer, BGE_WORDPIECE_VOCAB_SIZE, BROCA_MAX_CITATIONS, BROCA_NUM_ARGS,
    BROCA_NUM_SEGMENTS, BROCA_NUM_TOOLS, BROCA_TOOL_SPECS, BROCA_VOCAB_SIZE, TOK_ABSTAIN_NO_MATCH,
    TOK_ARG_BASE, TOK_BOOL_BASE, TOK_BOS_CHAT, TOK_BOS_PLAN, TOK_CITE_BASE, TOK_END_OP, TOK_EOS,
    TOK_LINKTYPE_BASE, TOK_MEMTYPE_BASE, TOK_OP_BASE, TOK_REG_BASE, TOK_VIS_BASE,
};

fn build_safetensors(tensors: &[(&str, &[usize], &[f32])], meta: &[(&str, &str)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    if !meta.is_empty() {
        let mut m = serde_json::Map::new();
        for &(k, v) in meta {
            m.insert(k.to_string(), serde_json::Value::String(v.to_string()));
        }
        header.insert("__metadata__".to_string(), serde_json::Value::Object(m));
    }
    let mut offset = 0usize;
    let mut body = Vec::new();
    for &(name, shape, data) in tensors {
        let byte_len = data.len() * 4;
        let start = offset;
        let end = start + byte_len;
        offset = end;
        for &v in data {
            body.extend_from_slice(&v.to_le_bytes());
        }
        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + body.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&body);
    out
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s % 2000) as f32 / 1000.0) - 1.0;
            u * scale
        })
        .collect()
}

struct XorShift64(u64);
impl XorShift64 {
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 % 10_000) as f32 / 5_000.0) - 1.0
    }
}

fn make_test_tokenizer() -> WordPieceTokenizer {
    let toks = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "rust", "memory", "vagsbygd", "##note", "/", "home",
        "andre", ".", "md", "5", "0", "8", "#", "cortex",
    ];
    let mut map = HashMap::new();
    for (i, &t) in toks.iter().enumerate() {
        map.insert(t.to_string(), i as u32);
    }
    WordPieceTokenizer::from_vocab_map(map, 64, true).unwrap()
}

#[test]
fn broca_vocabulary_layout_is_exact_and_64_aligned() {
    assert_eq!(BROCA_VOCAB_SIZE, 30_656);
    assert_eq!(BROCA_VOCAB_SIZE % 64, 0);
    assert_eq!(BGE_WORDPIECE_VOCAB_SIZE, 30_522);
    assert_eq!(TOK_BOS_PLAN, 30_522);
    assert_eq!(TOK_CITE_BASE + BROCA_MAX_CITATIONS as u32, 30_534);
    assert_eq!(TOK_END_OP, 30_537);
    assert_eq!(TOK_OP_BASE, 30_538);
    assert_eq!(TOK_OP_BASE + BROCA_NUM_TOOLS as u32, TOK_ARG_BASE);
    assert_eq!(TOK_ARG_BASE + BROCA_NUM_ARGS as u32, TOK_REG_BASE);
    assert_eq!(TOK_REG_BASE + 15, TOK_MEMTYPE_BASE);
    assert_eq!(TOK_MEMTYPE_BASE + 6, TOK_LINKTYPE_BASE);
    assert_eq!(TOK_LINKTYPE_BASE + 9, TOK_VIS_BASE);
    assert_eq!(TOK_VIS_BASE + 3, TOK_BOOL_BASE);
    assert_eq!(TOK_BOOL_BASE + 2, BROCA_VOCAB_SIZE as u32);
}

#[test]
fn plan_fsm_1200_random_logit_walks_have_zero_invalid_parses_and_strict_verb_register_guards() {
    let tok = make_test_tokenizer();
    let verbs = [
        BrocaVerbProfile::AskReadOnly,
        BrocaVerbProfile::SaveReadWrite,
        BrocaVerbProfile::ActAll,
    ];
    let reg_masks = [
        ActiveRegisterMask::default(),
        ActiveRegisterMask {
            has_last_saved: true,
            recall_mask: 0b0000_0101,
            has_active_episode: false,
            intent_mask: 0,
        },
        ActiveRegisterMask {
            has_last_saved: false,
            recall_mask: 0,
            has_active_episode: true,
            intent_mask: 0b0011,
        },
        ActiveRegisterMask {
            has_last_saved: true,
            recall_mask: 0xFF,
            has_active_episode: true,
            intent_mask: 0x0F,
        },
    ];

    let mut rng = XorShift64(0xC0FF_EE42_F00D_1337);
    let mut logits = vec![0.0f32; BROCA_VOCAB_SIZE];

    for walk_idx in 0..1_200usize {
        let verb = verbs[walk_idx % verbs.len()];
        let init_regs = reg_masks[(walk_idx / 3) % reg_masks.len()];
        let budget = 14 + (walk_idx % 35); // varies across tight (`14`) and roomy (`48`) horizons

        let mut fsm = PlanFsm::new(verb, init_regs, &tok);
        let mut emitted = vec![TOK_BOS_PLAN];

        for step in 0..budget {
            // Fill only active slots + random special tokens quickly:
            for slot in logits.iter_mut().take(tok.vocab_size()) {
                *slot = rng.next_f32();
            }
            for slot in logits
                .iter_mut()
                .take(BROCA_VOCAB_SIZE)
                .skip(BGE_WORDPIECE_VOCAB_SIZE)
            {
                *slot = rng.next_f32() + 0.35; // encourage exercising opcodes/args/registers/enums!
            }
            logits[tok.vocab_size()..BGE_WORDPIECE_VOCAB_SIZE].fill(0.0);

            let rem = budget - step;
            fsm.mask_logits(rem, &mut logits);

            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = i;
                }
            }
            assert!(
                best_val.is_finite(),
                "walk {walk_idx} step {step} (rem={rem}, state={:?}) masked EVERY token!",
                fsm.state()
            );

            fsm.advance(best_id as u32)
                .unwrap_or_else(|e| panic!("walk {walk_idx} advance failed: {e}"));
            emitted.push(best_id as u32);
            if fsm.is_done() {
                break;
            }
        }

        assert!(
            fsm.is_done(),
            "walk {walk_idx} failed to reach <EOS> within budget={budget}: {:?}",
            emitted
        );

        let parsed = parse_plan_tokens(&emitted, &tok)
            .unwrap_or_else(|e| panic!("walk {walk_idx} parse_plan_tokens failed: {e}"));
        assert!(parsed.len() <= 4, "max 4 compound ops enforced");

        // Verify verb-level safety & virtual-register causality across every emitted step!
        let mut sim_regs = init_regs;
        for op in &parsed {
            let safety = BROCA_TOOL_SPECS[op.op_idx].safety;
            match verb {
                BrocaVerbProfile::AskReadOnly => {
                    assert_eq!(
                        safety,
                        BrocaSafetyClass::Read,
                        "AskReadOnly emitted non-Read tool '{}'",
                        op.tool
                    );
                }
                BrocaVerbProfile::SaveReadWrite => {
                    assert_ne!(
                        safety,
                        BrocaSafetyClass::Guarded,
                        "SaveReadWrite emitted Guarded tool '{}'",
                        op.tool
                    );
                }
                BrocaVerbProfile::ActAll => {}
            }

            let serialized = op.args.to_string();
            if serialized.contains("$LAST_SAVED") {
                assert!(
                    sim_regs.has_last_saved,
                    "walk {walk_idx} emitted dangling $LAST_SAVED on '{}'",
                    op.tool
                );
            }
            if serialized.contains("$ACTIVE_EPISODE") {
                assert!(
                    sim_regs.has_active_episode,
                    "walk {walk_idx} emitted dangling $ACTIVE_EPISODE on '{}'",
                    op.tool
                );
            }
            for k in 0..8 {
                if serialized.contains(&format!("$RECALL_{k}")) {
                    assert!(
                        (sim_regs.recall_mask & (1u8 << k)) != 0,
                        "walk {walk_idx} emitted dangling $RECALL_{k} on '{}'",
                        op.tool
                    );
                }
            }
            for k in 0..4 {
                if serialized.contains(&format!("$INTENT_{k}")) {
                    assert!(
                        (sim_regs.intent_mask & (1u8 << k)) != 0,
                        "walk {walk_idx} emitted dangling $INTENT_{k} on '{}'",
                        op.tool
                    );
                }
            }

            match op.tool {
                "remember" | "memory_store" | "session_save" | "store_intention"
                | "store_procedure" | "create_schema" => {
                    sim_regs.has_last_saved = true;
                    if op.tool == "store_intention" {
                        sim_regs.intent_mask |= 1;
                    }
                }
                "recall" | "memory_search" | "session_recall" => {
                    sim_regs.recall_mask |= 1;
                }
                "episode_start" => sim_regs.has_active_episode = true,
                "episode_end" => sim_regs.has_active_episode = false,
                "list_intentions" => sim_regs.intent_mask |= 1,
                _ => {}
            }
        }
    }
}

fn make_synthetic_broca_q8(abstain_bias_tok: Option<u32>) -> (BrocaFidDecoder, Vec<u8>) {
    let cfg = BrocaConfig {
        vocab_size: BROCA_VOCAB_SIZE,
        d_model: 128,
        num_layers: 2,
        num_q_heads: 4,
        num_kv_heads: 2,
        head_dim: 32,
        mlp_dim: 256,
        enc_dim: 384,
        num_segments: BROCA_NUM_SEGMENTS,
        max_gen_len: 64,
        max_enc_tokens: 128,
        rope_theta: 10_000.0,
        rms_eps: 1e-6,
        tie_input_sqrt_scale: true,
        arena_slots: 2,
    };
    let d = cfg.d_model;
    let kv = cfg.kv_dim();
    let m = cfg.mlp_dim;
    let ed = cfg.enc_dim;

    let mut lm_head = det_vec(cfg.vocab_size * d, 100, 0.05);
    if let Some(boost_tok) = abstain_bias_tok {
        for c in 0..d {
            lm_head[(TOK_BOS_CHAT as usize) * d + c] = 1.0;
            lm_head[(boost_tok as usize) * d + c] = 1.0;
        }
    }
    let seg_emb = det_vec(cfg.num_segments * ed, 101, 0.02);
    let ones_d = if abstain_bias_tok.is_some() {
        vec![1.0f32; d]
    } else {
        det_vec(d, 102, 0.2).into_iter().map(|v| 1.0 + v).collect()
    };

    let mut owned: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("lm_head.weight".into(), vec![cfg.vocab_size, d], lm_head),
        (
            "seg_embeddings.weight".into(),
            vec![cfg.num_segments, ed],
            seg_emb,
        ),
        ("final_norm.weight".into(), vec![d], ones_d.clone()),
        ("logit_scale".into(), vec![1], vec![1.0f32]),
    ];

    for l in 0..cfg.num_layers {
        let seed_base = 200 + (l as u64) * 20;
        let scale = if abstain_bias_tok.is_some() {
            0.0
        } else {
            0.06
        };
        owned.extend([
            (
                format!("layers.{l}.self_attn_norm.weight"),
                vec![d],
                ones_d.clone(),
            ),
            (
                format!("layers.{l}.self_attn.q_proj.weight"),
                vec![d, d],
                det_vec(d * d, seed_base + 1, scale),
            ),
            (
                format!("layers.{l}.self_attn.k_proj.weight"),
                vec![kv, d],
                det_vec(kv * d, seed_base + 2, scale),
            ),
            (
                format!("layers.{l}.self_attn.v_proj.weight"),
                vec![kv, d],
                det_vec(kv * d, seed_base + 3, scale),
            ),
            (
                format!("layers.{l}.self_attn.o_proj.weight"),
                vec![d, d],
                det_vec(d * d, seed_base + 4, scale),
            ),
            (
                format!("layers.{l}.cross_attn_norm.weight"),
                vec![d],
                ones_d.clone(),
            ),
            (
                format!("layers.{l}.cross_attn.q_proj.weight"),
                vec![d, d],
                det_vec(d * d, seed_base + 5, scale),
            ),
            (
                format!("layers.{l}.cross_attn.k_proj.weight"),
                vec![kv, ed],
                det_vec(kv * ed, seed_base + 6, scale),
            ),
            (
                format!("layers.{l}.cross_attn.v_proj.weight"),
                vec![kv, ed],
                det_vec(kv * ed, seed_base + 7, scale),
            ),
            (
                format!("layers.{l}.cross_attn.o_proj.weight"),
                vec![d, d],
                det_vec(d * d, seed_base + 8, scale),
            ),
            (
                format!("layers.{l}.mlp_norm.weight"),
                vec![d],
                ones_d.clone(),
            ),
            (
                format!("layers.{l}.mlp.gate_proj.weight"),
                vec![m, d],
                det_vec(m * d, seed_base + 9, scale),
            ),
            (
                format!("layers.{l}.mlp.up_proj.weight"),
                vec![m, d],
                det_vec(m * d, seed_base + 10, scale),
            ),
            (
                format!("layers.{l}.mlp.down_proj.weight"),
                vec![d, m],
                det_vec(d * m, seed_base + 11, scale),
            ),
        ]);
    }

    let refs: Vec<(&str, &[usize], &[f32])> = owned
        .iter()
        .map(|(n, s, v)| (n.as_str(), s.as_slice(), v.as_slice()))
        .collect();
    let meta = [
        ("cerebro_arch", "broca_fid_decoder"),
        ("d_model", "128"),
        ("num_layers", "2"),
        ("num_q_heads", "4"),
        ("num_kv_heads", "2"),
        ("head_dim", "32"),
        ("mlp_dim", "256"),
        ("enc_dim", "384"),
    ];
    let q8_bytes = pack_safetensors_bytes_to_q8(&build_safetensors(&refs, &meta)).unwrap();
    let weights = MmapWeights::from_bytes(q8_bytes.clone()).unwrap();
    let parsed_cfg = BrocaConfig::from_weights_metadata(&weights).unwrap();
    assert_eq!(parsed_cfg.d_model, 128);
    let dec = BrocaFidDecoder::new(weights, parsed_cfg).unwrap();
    (dec, q8_bytes)
}

#[test]
fn broca_q8_roundtrip_kv_cache_parity_and_per_token_cancellation() {
    let (broca, q8_bytes) = make_synthetic_broca_q8(None);
    // Verify 64-byte container offset AND real OS page-aligned `MmapWeights::open` cache-line alignment:
    let tmp_path = std::env::temp_dir().join(format!(
        "broca_b2_align_{}.q8.safetensors",
        std::process::id()
    ));
    std::fs::write(&tmp_path, &q8_bytes).unwrap();
    let mmap_weights = MmapWeights::open(&tmp_path).unwrap();
    let _ = std::fs::remove_file(&tmp_path);
    let lm_q8 = mmap_weights.q8_matrix("lm_head.weight").unwrap();
    assert!(
        lm_q8.is_64_byte_aligned(),
        "Separated Q8_0 lm_head.weight.q8 must start on a 64-byte cache line under mmap"
    );

    let q_seg = det_vec(4 * 384, 501, 0.3);
    let c0_seg = det_vec(5 * 384, 502, 0.3);
    let segs = [
        FidSegment {
            kind: BrocaSegmentKind::Query,
            token_states: &q_seg,
        },
        FidSegment {
            kind: BrocaSegmentKind::Cite0,
            token_states: &c0_seg,
        },
    ];

    let tok = make_test_tokenizer();

    // 1. Incremental `BrocaKvCache` vs. full sequence forward parity:
    let chat_out = broca
        .generate_chat_stream(
            &segs,
            1,
            tok.vocab_size(),
            (tok.pad_id, tok.cls_id, tok.sep_id),
            5,
            || false,
            |_| true,
        )
        .unwrap();
    assert!(!chat_out.cancelled);
    assert_eq!(chat_out.raw_tokens.len(), 5);

    // Build `[TOK_BOS_CHAT, t_0, t_1, t_2, t_3]` and verify `forward_sequence_last_logits`
    // argmax at step 4 matches `t_4` from incremental `BrocaKvCache`!
    let mut seq_in = vec![TOK_BOS_CHAT];
    seq_in.extend_from_slice(&chat_out.raw_tokens[..4]);
    let mut batch_logits = broca.forward_sequence_last_logits(&segs, &seq_in).unwrap();
    batch_logits[tok.pad_id as usize] = f32::NEG_INFINITY;
    batch_logits[tok.cls_id as usize] = f32::NEG_INFINITY;
    batch_logits[tok.sep_id as usize] = f32::NEG_INFINITY;
    for (idx, val) in batch_logits.iter_mut().enumerate().skip(tok.vocab_size()) {
        let id = idx as u32;
        if id != TOK_EOS && id != TOK_CITE_BASE {
            *val = f32::NEG_INFINITY;
        }
    }
    let batch_argmax = batch_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0 as u32;
    assert_eq!(
        batch_argmax, chat_out.raw_tokens[4],
        "incremental BrocaKvCache step 4 argmax must match batched sequence forward pass"
    );

    // 2. Per-token `is_cancelled` hook aborts immediately on step 2 (`MSG-034` #5):
    let seen = AtomicUsize::new(0);
    let aborted = broca
        .generate_chat_stream(
            &segs,
            1,
            tok.vocab_size(),
            (tok.pad_id, tok.cls_id, tok.sep_id),
            32,
            || seen.load(Ordering::SeqCst) >= 2,
            |_| {
                seen.fetch_add(1, Ordering::SeqCst);
                true
            },
        )
        .unwrap();
    assert!(aborted.cancelled);
    assert_eq!(aborted.raw_tokens.len(), 2);

    // 3. Constrained `<BOS_PLAN>` execution over synthetic `BrocaFidDecoder`:
    let plan_out = broca
        .generate_plan(
            &segs,
            &tok,
            BrocaVerbProfile::AskReadOnly,
            ActiveRegisterMask::default(),
            32,
            || false,
        )
        .unwrap();
    assert!(!plan_out.cancelled);
    for op in &plan_out.ops {
        assert_eq!(BROCA_TOOL_SPECS[op.op_idx].safety, BrocaSafetyClass::Read);
    }

    // 4. `<ABSTAIN_NO_MATCH>` immediate abstention when token 30525 dominates step 0:
    let (abstain_broca, _) = make_synthetic_broca_q8(Some(TOK_ABSTAIN_NO_MATCH));
    let abstain_out = abstain_broca
        .generate_chat_stream(
            &segs,
            1,
            tok.vocab_size(),
            (tok.pad_id, tok.cls_id, tok.sep_id),
            16,
            || false,
            |_| true,
        )
        .unwrap();
    assert!(abstain_out.abstained);
    assert_eq!(abstain_out.raw_tokens, vec![TOK_ABSTAIN_NO_MATCH]);
}
