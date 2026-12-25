//! Slice `B4` (`CHARTER.md` `D20`, `MSG-034` #3) — `$0.00` Offline `python3 -I` $\leftrightarrow$ Rust
//! `.q8.safetensors` (`WernickeRouter` + `BrocaFidDecoder`) & 67-Tool `PlanFsm` Bytecode
//! Execution-Verification Roundtrip Contract Test.

use std::{collections::HashMap, path::PathBuf, process::Command};

use cerebro_infer::{
    parse_plan_tokens, ActiveRegisterMask, BrocaConfig, BrocaFidDecoder, BrocaSegmentKind,
    BrocaVerbProfile, EncodedTextSequence, FidSegment, MmapWeights, PlanFsm, TokenizedSequence,
    WernickeConfig, WernickeOpcode, WernickeRouter, WordPieceTokenizer,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn make_roundtrip_tokenizer() -> WordPieceTokenizer {
    let toks = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "stats", "rust", "cortex", "memory",
    ];
    let mut map = HashMap::new();
    for (i, &t) in toks.iter().enumerate() {
        map.insert(t.to_string(), i as u32);
    }
    WordPieceTokenizer::from_vocab_map(map, 64, true).unwrap()
}

#[test]
fn python_foundry_corpus_and_q8_safetensors_roundtrip_in_rust_at_zero_spend() {
    let root = repo_root();
    let scripts_dir = root.join("scripts/foundry/broca");
    let out_dir = std::env::temp_dir().join(format!("cerebro_b4_roundtrip_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    std::fs::create_dir_all(&out_dir).unwrap();

    // 1. Run `build_broca_tool_corpus.py --export-synthetic --count 134` under `python3 -I`:
    let corpus_path = out_dir.join("tool_corpus.jsonl");
    let st_corpus = Command::new("python3")
        .arg("-I")
        .arg(scripts_dir.join("build_broca_tool_corpus.py"))
        .arg("--export-synthetic")
        .arg("--count")
        .arg("134")
        .arg("--out")
        .arg(&corpus_path)
        .status()
        .expect("python3 -I must run");
    assert!(st_corpus.success(), "build_broca_tool_corpus.py failed");

    // Verify EVERY single synthesized trajectory across all 67 tools + 2-step compound chains
    // passes Rust's compile-time `PlanFsm::advance` AND `parse_plan_tokens` with `0` errors!
    let tok = make_roundtrip_tokenizer();
    let lines = std::fs::read_to_string(&corpus_path).unwrap();
    let mut seen_tools = [false; 67];
    let mut compound_count = 0usize;

    for (line_idx, line) in lines.lines().enumerate() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let op_idx = v["op_idx"].as_u64().unwrap() as usize;
        seen_tools[op_idx] = true;
        let verb = match v["verb"].as_str().unwrap() {
            "ask" => BrocaVerbProfile::AskReadOnly,
            "save" => BrocaVerbProfile::SaveReadWrite,
            _ => BrocaVerbProfile::ActAll,
        };
        let regs = ActiveRegisterMask {
            has_last_saved: v["active_registers"]["has_last_saved"]
                .as_bool()
                .unwrap_or(false),
            recall_mask: if v["active_registers"]["has_recall_0"]
                .as_bool()
                .unwrap_or(false)
            {
                1
            } else {
                0
            },
            has_active_episode: v["active_registers"]["has_active_episode"]
                .as_bool()
                .unwrap_or(false),
            intent_mask: 0,
        };
        let plan_toks: Vec<u32> = v["broca_plan_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();

        let mut fsm = PlanFsm::new(verb, regs, &tok);
        for &tid in &plan_toks[1..] {
            fsm.advance(tid)
                .unwrap_or_else(|e| panic!("row {line_idx} PlanFsm rejected token {tid}: {e}"));
        }
        assert!(fsm.is_done(), "row {line_idx} did not reach Done");

        let parsed = parse_plan_tokens(&plan_toks, &tok)
            .unwrap_or_else(|e| panic!("row {line_idx} parse_plan_tokens failed: {e}"));
        assert!(!parsed.is_empty());
        if parsed.len() > 1 {
            compound_count += 1;
        }
    }
    assert!(
        seen_tools.iter().all(|&b| b),
        "corpus must cover all 67 canonical tools"
    );
    assert!(
        compound_count >= 10,
        "expected compound multi-op trajectories"
    );

    // 2. Run `train_broca_phase2_joint.py --export-synthetic` under `python3 -I`:
    let joint_dir = out_dir.join("joint");
    let st_joint = Command::new("python3")
        .arg("-I")
        .arg(scripts_dir.join("train_broca_phase2_joint.py"))
        .arg("--export-synthetic")
        .arg("--out-dir")
        .arg(&joint_dir)
        .status()
        .expect("python3 -I must run");
    assert!(st_joint.success(), "train_broca_phase2_joint.py failed");

    let ref_json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(joint_dir.join("joint_reference.json")).unwrap(),
    )
    .unwrap();

    // 3. Open Python-packed `wernicke-v1/model.q8.safetensors` via Rust `MmapWeights::open`
    //    and verify 64-byte alignment + exact opcode/family parity:
    let w_path = joint_dir.join("wernicke-v1/model.q8.safetensors");
    let w_mmap = MmapWeights::open(&w_path).unwrap();
    assert!(
        w_mmap
            .q8_matrix("trunk.in_proj.weight")
            .unwrap()
            .is_64_byte_aligned(),
        "Python Separated Q8_0 packer must emit 64-byte-aligned .q8 matrices"
    );
    let w_cfg = WernickeConfig::from_weights_metadata(&w_mmap).unwrap();
    let wernicke = WernickeRouter::new(w_mmap, w_cfg).unwrap();

    let dummy_enc = EncodedTextSequence {
        cls_norm: vec![0.0f32; 384],
        token_states: vec![0.0f32; 4 * 384],
        hidden_size: 384,
        tokens: TokenizedSequence {
            ids: vec![2, 4, 5, 3],
            byte_spans: vec![(0, 0), (0, 5), (6, 10), (0, 0)],
        },
    };
    let w_pred = wernicke
        .route("stats rust", &dummy_enc, None, None, &[0.0f32; 16])
        .unwrap();
    assert_eq!(
        w_pred.opcode,
        WernickeOpcode::Tool(ref_json["expected_wernicke_opcode"].as_u64().unwrap() as u8)
    );
    assert_eq!(
        w_pred.family as u64,
        ref_json["expected_wernicke_family"].as_u64().unwrap()
    );

    // 4. Open Python-packed `broca-32m-v1/model.q8.safetensors` via Rust `MmapWeights::open`
    //    and verify 64-byte alignment + exact `<BOS_PLAN>` & `<BOS_CHAT>` greedy-decode parity!
    let b_path = joint_dir.join("broca-32m-v1/model.q8.safetensors");
    let b_mmap = MmapWeights::open(&b_path).unwrap();
    assert!(
        b_mmap
            .q8_matrix("lm_head.weight")
            .unwrap()
            .is_64_byte_aligned(),
        "Python Separated Q8_0 lm_head.weight.q8 must be 64-byte aligned"
    );
    let b_cfg = BrocaConfig::from_weights_metadata(&b_mmap).unwrap();
    let broca = BrocaFidDecoder::new(b_mmap, b_cfg).unwrap();

    let q_seg = vec![0.0f32; 4 * 384];
    let segs = [FidSegment {
        kind: BrocaSegmentKind::Query,
        token_states: &q_seg,
    }];

    let plan_out = broca
        .generate_plan(
            &segs,
            &tok,
            BrocaVerbProfile::AskReadOnly,
            ActiveRegisterMask::default(),
            24,
            || false,
        )
        .unwrap();
    let expected_plan_toks: Vec<u32> = ref_json["broca"]["expected_plan_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(plan_out.raw_tokens, expected_plan_toks);
    assert_eq!(
        plan_out.ops[0].tool,
        ref_json["broca"]["expected_plan_tool"].as_str().unwrap()
    );

    let chat_out = broca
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
    let expected_chat_toks: Vec<u32> = ref_json["broca"]["expected_chat_tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(chat_out.raw_tokens, expected_chat_toks);

    let _ = std::fs::remove_dir_all(&out_dir);
}
