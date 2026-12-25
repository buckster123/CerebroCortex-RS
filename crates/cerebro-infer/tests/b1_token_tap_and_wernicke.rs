//! Slice `B1` (`CHARTER.md` `D20`, `RFC-BROCA-01` §1–§2) — Zero-duplicate-pass
//! `BertJepaEncoder::encode_tokens_and_cls` `[L, 384]` tap & pure-Rust `WernickeRouter`
//! (`Separated Q8_0` roundtrip, bilinear UTF-8 span pointers, `[CLS]` unused-slot sentinel,
//! and `BGE-small` backbone detection).

use std::collections::HashMap;

use cerebro_infer::{
    pack_safetensors_bytes_to_q8, BertActKind, BertConfig, BertJepaEncoder, BertNormKind,
    MmapWeights, WernickeConfig, WernickeFamily, WernickeOpcode, WernickeRegCode, WernickeRouter,
    WernickeSlotRole, WordPieceTokenizer, WERNICKE_NUM_FAMILIES, WERNICKE_NUM_LINK_TYPES,
    WERNICKE_NUM_MEM_TYPES, WERNICKE_NUM_OPCODES, WERNICKE_NUM_PTR_SLOTS, WERNICKE_NUM_REG_CODES,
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

fn make_tiny_tokenizer() -> WordPieceTokenizer {
    let toks = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "save", "note", "about", "vag", "##sby", "##gd",
        "link", "that", "causal", "#", "rust",
    ];
    let mut map = HashMap::new();
    for (i, &t) in toks.iter().enumerate() {
        map.insert(t.to_string(), i as u32);
    }
    WordPieceTokenizer::from_vocab_map(map, 64, true).unwrap()
}

fn make_synthetic_bge_encoder(
    hidden_size: usize,
    pre_norm: bool,
    with_out_proj: bool,
) -> BertJepaEncoder {
    let vocab = 32usize;
    let max_pos = 64usize;
    let inter = hidden_size * 2;
    let heads = 12usize; // 384/12=32, 768/12=64
    let cfg = BertConfig {
        vocab_size: vocab,
        hidden_size,
        num_hidden_layers: 1,
        num_attention_heads: heads,
        intermediate_size: inter,
        max_position_embeddings: max_pos,
        layer_norm_eps: 1e-6,
        norm_kind: if pre_norm {
            BertNormKind::RmsNorm
        } else {
            BertNormKind::LayerNorm
        },
        act_kind: BertActKind::ErfGelu,
        has_bias: !pre_norm,
        pre_norm,
        truncate_dim: if hidden_size > 384 { Some(384) } else { None },
    };

    let ones_h = vec![1.0f32; hidden_size];
    let zeros_h = vec![0.0f32; hidden_size];
    let zeros_i = vec![0.0f32; inter];

    let w_emb = det_vec(vocab * hidden_size, 1, 0.2);
    let p_emb = det_vec(max_pos * hidden_size, 2, 0.05);
    let tt_emb = vec![0.0f32; 2 * hidden_size];
    let q = det_vec(hidden_size * hidden_size, 3, 0.08);
    let k = det_vec(hidden_size * hidden_size, 4, 0.08);
    let v = det_vec(hidden_size * hidden_size, 5, 0.08);
    let ao = det_vec(hidden_size * hidden_size, 6, 0.08);
    let inter_w = det_vec(inter * hidden_size, 7, 0.08);
    let fo = det_vec(hidden_size * inter, 8, 0.08);
    let op_w = det_vec(hidden_size * hidden_size, 9, 0.08);

    let mut list: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        (
            "embeddings.word_embeddings.weight",
            vec![vocab, hidden_size],
            w_emb,
        ),
        (
            "embeddings.position_embeddings.weight",
            vec![max_pos, hidden_size],
            p_emb,
        ),
        (
            "embeddings.token_type_embeddings.weight",
            vec![2, hidden_size],
            tt_emb,
        ),
        (
            "encoder.layer.0.attention.self.query.weight",
            vec![hidden_size, hidden_size],
            q,
        ),
        (
            "encoder.layer.0.attention.self.key.weight",
            vec![hidden_size, hidden_size],
            k,
        ),
        (
            "encoder.layer.0.attention.self.value.weight",
            vec![hidden_size, hidden_size],
            v,
        ),
        (
            "encoder.layer.0.attention.output.dense.weight",
            vec![hidden_size, hidden_size],
            ao,
        ),
        (
            "encoder.layer.0.attention.output.LayerNorm.weight",
            vec![hidden_size],
            ones_h.clone(),
        ),
        (
            "encoder.layer.0.intermediate.dense.weight",
            vec![inter, hidden_size],
            inter_w,
        ),
        (
            "encoder.layer.0.output.dense.weight",
            vec![hidden_size, inter],
            fo,
        ),
        (
            "encoder.layer.0.output.LayerNorm.weight",
            vec![hidden_size],
            ones_h.clone(),
        ),
    ];
    if !pre_norm {
        list.extend([
            (
                "embeddings.LayerNorm.weight",
                vec![hidden_size],
                ones_h.clone(),
            ),
            (
                "embeddings.LayerNorm.bias",
                vec![hidden_size],
                zeros_h.clone(),
            ),
            (
                "encoder.layer.0.attention.self.query.bias",
                vec![hidden_size],
                zeros_h.clone(),
            ),
            (
                "encoder.layer.0.attention.self.key.bias",
                vec![hidden_size],
                zeros_h.clone(),
            ),
            (
                "encoder.layer.0.attention.self.value.bias",
                vec![hidden_size],
                zeros_h.clone(),
            ),
            (
                "encoder.layer.0.attention.output.dense.bias",
                vec![hidden_size],
                zeros_h.clone(),
            ),
            (
                "encoder.layer.0.attention.output.LayerNorm.bias",
                vec![hidden_size],
                zeros_h.clone(),
            ),
            (
                "encoder.layer.0.intermediate.dense.bias",
                vec![inter],
                zeros_i,
            ),
            (
                "encoder.layer.0.output.dense.bias",
                vec![hidden_size],
                zeros_h.clone(),
            ),
            (
                "encoder.layer.0.output.LayerNorm.bias",
                vec![hidden_size],
                zeros_h.clone(),
            ),
        ]);
    } else {
        list.push((
            "encoder.final_norm.weight",
            vec![hidden_size],
            ones_h.clone(),
        ));
    }
    if with_out_proj {
        list.push((
            "encoder.out_proj.weight",
            vec![hidden_size, hidden_size],
            op_w,
        ));
    }

    let refs: Vec<(&str, &[usize], &[f32])> = list
        .iter()
        .map(|(n, s, d)| (*n, s.as_slice(), d.as_slice()))
        .collect();
    let q8 = pack_safetensors_bytes_to_q8(&build_safetensors(&refs, &[])).unwrap();
    BertJepaEncoder::new(
        MmapWeights::from_bytes(q8).unwrap(),
        make_tiny_tokenizer(),
        cfg,
    )
    .unwrap()
}

#[test]
fn encode_tokens_and_cls_has_bit_exact_cls_parity_and_backbone_guard() {
    let bge = make_synthetic_bge_encoder(384, false, false);
    assert!(bge.is_standard_bge_small_backbone());

    let plat_33m = make_synthetic_bge_encoder(384, false, true);
    assert!(!plat_33m.is_standard_bge_small_backbone());

    let plat_109m = make_synthetic_bge_encoder(768, true, true);
    assert!(!plat_109m.is_standard_bge_small_backbone());

    for enc in [&bge, &plat_33m, &plat_109m] {
        let text = "Save note about Vågsbygd #rust";
        let cls_only = enc.embed_one(text).unwrap();
        let tapped = enc.encode_tokens_and_cls(text).unwrap();
        assert_eq!(cls_only, tapped.cls_norm, "bit-exact [CLS] parity required");
        assert_eq!(
            tapped.token_states.len(),
            tapped.tokens.ids.len() * enc.hidden_size()
        );
        assert!(tapped.token_states.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn wernicke_router_q8_roundtrip_extracts_utf8_spans_and_cls_unused_sentinel() {
    let bge = make_synthetic_bge_encoder(384, false, false);
    let text = "save note about Vågsbygd #rust";
    let encoded = bge.encode_tokens_and_cls(text).unwrap();
    // Tokens: [CLS](0), save(1), note(2), about(3), vag(4), ##sby(5), ##gd(6), #(7), rust(8), [SEP](9)
    assert_eq!(encoded.tokens.ids.len(), 10);

    let cfg = WernickeConfig {
        enc_dim: 384,
        trunk_in_dim: 1216,
        hidden_dim: 256,
        mlp_dim: 512,
        ptr_dim: 128,
        rms_eps: 1e-6,
    };

    // Build deterministic weights where:
    // - `pointer.tok_proj` copies the first `ptr_dim` features of each token state `U_t = token_states[t, 0..128]`,
    // - `heads.opcode.bias` selects opcode `0` (`remember`), `heads.family.bias` selects `Store` (`1`),
    //   `heads.src_reg.bias` selects `$LAST_SAVED` (`1`), `heads.dst_reg.bias` selects `$RECALL_1` (`3`),
    // - `pointer.query_proj` aligns `slot 0` (`PrimaryText`) start query with token 4 (`"Våg"`) and
    //   end query with token 6 (`"gd"`), while `slot 1` (`SecondaryTarget`) aligns start & end with
    //   token 0 (`[CLS]` unused sentinel -> `None`!) and `slot 2` (`TagList`) aligns with token 8 (`"rust"`).
    let ed = cfg.enc_dim;
    let h = cfg.hidden_dim;
    let m = cfg.mlp_dim;
    let pd = cfg.ptr_dim;

    let mut tok_proj = vec![0.0f32; pd * ed];
    for r in 0..pd {
        tok_proj[r * ed + r] = 1.0;
    }

    // First run trunk with small deterministic weights so we know `h_ctx` direction, or even simpler:
    // align `query_proj` rows directly with `h_ctx` after a probe, OR set `in_proj` so `h_ctx` has
    // unit energy along coordinate 0 (`h_ctx[0] > 0`) and put our desired `U_target` vectors in column 0 of `query_proj`!
    let mut in_proj = vec![0.0f32; h * cfg.trunk_in_dim];
    in_proj[..ed].copy_from_slice(&encoded.cls_norm[..ed]); // row 0 dots positively with `cls_norm`!
    let gate_proj = vec![0.0f32; m * h];
    let up_proj = vec![0.0f32; m * h];
    let down_proj = vec![0.0f32; h * m];
    let norm1_w = vec![1.0f32; h];
    let norm2_w = vec![1.0f32; h];

    let tok_u = |tok_idx: usize| -> Vec<f32> {
        let slice = &encoded.token_states[tok_idx * ed..tok_idx * ed + pd];
        let norm = slice.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        slice.iter().map(|x| x / norm).collect()
    };
    let u_cls = tok_u(0);
    let u_vag_start = tok_u(4);
    let u_vag_end = tok_u(6);
    let u_tag = tok_u(8);

    // Because `gate_proj = 0`, `h_ctx` after `RMSNorm` has `h_ctx[0] = sqrt(h)` and `h_ctx[1..] = 0`!
    let mut query_proj = vec![0.0f32; (WERNICKE_NUM_PTR_SLOTS * 2 * pd) * h];
    let set_q_col0 = |qp: &mut [f32], row_vec_idx: usize, target_u: &[f32]| {
        for d in 0..pd {
            qp[(row_vec_idx * pd + d) * h] = target_u[d];
        }
    };
    // Slot 0 (`PrimaryText`): start = token 4 ("Våg"), end = token 6 ("gd") -> `"Vågsbygd"`!
    set_q_col0(&mut query_proj, 0, &u_vag_start);
    set_q_col0(&mut query_proj, 1, &u_vag_end);
    // Slot 1 (`SecondaryTarget`): start = [CLS](0), end = [CLS](0) -> `None` sentinel!
    set_q_col0(&mut query_proj, 2, &u_cls);
    set_q_col0(&mut query_proj, 3, &u_cls);
    // Slot 2 (`TagList`): start = token 8 ("rust"), end = token 8 ("rust") -> `"rust"`!
    set_q_col0(&mut query_proj, 4, &u_tag);
    set_q_col0(&mut query_proj, 5, &u_tag);
    // Slot 3 (`FilePath`): unused `[CLS]` sentinel -> `None`!
    set_q_col0(&mut query_proj, 6, &u_cls);
    set_q_col0(&mut query_proj, 7, &u_cls);

    let fam_w = det_vec(WERNICKE_NUM_FAMILIES * h, 10, 0.01);
    let mut fam_b = vec![0.0f32; WERNICKE_NUM_FAMILIES];
    fam_b[WernickeFamily::Store as usize] = 5.0;

    let op_w = det_vec(WERNICKE_NUM_OPCODES * h, 11, 0.01);
    let mut op_b = vec![0.0f32; WERNICKE_NUM_OPCODES];
    op_b[0] = 6.0; // tool 0 = "remember"

    let esc_w = det_vec(2 * h, 12, 0.01);
    let esc_b = vec![3.0f32, -3.0]; // DirectFastPath

    let mem_w = det_vec(WERNICKE_NUM_MEM_TYPES * h, 13, 0.01);
    let mut mem_b = vec![0.0f32; WERNICKE_NUM_MEM_TYPES];
    mem_b[1] = 4.0; // semantic

    let link_w = det_vec(WERNICKE_NUM_LINK_TYPES * h, 14, 0.01);
    let mut link_b = vec![0.0f32; WERNICKE_NUM_LINK_TYPES];
    link_b[1] = 4.0; // causal

    let src_w = det_vec(WERNICKE_NUM_REG_CODES * h, 15, 0.01);
    let mut src_b = vec![0.0f32; WERNICKE_NUM_REG_CODES];
    src_b[1] = 4.0; // $LAST_SAVED

    let dst_w = det_vec(WERNICKE_NUM_REG_CODES * h, 16, 0.01);
    let mut dst_b = vec![0.0f32; WERNICKE_NUM_REG_CODES];
    dst_b[3] = 4.0; // $RECALL_1

    let sal_w = det_vec(h, 17, 0.01);
    let sal_b = vec![1.5f32];

    let raw_bytes = build_safetensors(
        &[
            ("trunk.in_proj.weight", &[h, cfg.trunk_in_dim], &in_proj),
            ("trunk.norm1.weight", &[h], &norm1_w),
            ("trunk.gate_proj.weight", &[m, h], &gate_proj),
            ("trunk.up_proj.weight", &[m, h], &up_proj),
            ("trunk.down_proj.weight", &[h, m], &down_proj),
            ("trunk.norm2.weight", &[h], &norm2_w),
            ("pointer.tok_proj.weight", &[pd, ed], &tok_proj),
            (
                "pointer.query_proj.weight",
                &[WERNICKE_NUM_PTR_SLOTS * 2 * pd, h],
                &query_proj,
            ),
            ("heads.family.weight", &[WERNICKE_NUM_FAMILIES, h], &fam_w),
            ("heads.family.bias", &[WERNICKE_NUM_FAMILIES], &fam_b),
            ("heads.opcode.weight", &[WERNICKE_NUM_OPCODES, h], &op_w),
            ("heads.opcode.bias", &[WERNICKE_NUM_OPCODES], &op_b),
            ("heads.escalate.weight", &[2, h], &esc_w),
            ("heads.escalate.bias", &[2], &esc_b),
            (
                "heads.mem_type.weight",
                &[WERNICKE_NUM_MEM_TYPES, h],
                &mem_w,
            ),
            ("heads.mem_type.bias", &[WERNICKE_NUM_MEM_TYPES], &mem_b),
            (
                "heads.link_type.weight",
                &[WERNICKE_NUM_LINK_TYPES, h],
                &link_w,
            ),
            ("heads.link_type.bias", &[WERNICKE_NUM_LINK_TYPES], &link_b),
            ("heads.src_reg.weight", &[WERNICKE_NUM_REG_CODES, h], &src_w),
            ("heads.src_reg.bias", &[WERNICKE_NUM_REG_CODES], &src_b),
            ("heads.dst_reg.weight", &[WERNICKE_NUM_REG_CODES, h], &dst_w),
            ("heads.dst_reg.bias", &[WERNICKE_NUM_REG_CODES], &dst_b),
            ("heads.salience.weight", &[1, h], &sal_w),
            ("heads.salience.bias", &[1], &sal_b),
        ],
        &[
            ("cerebro_arch", "wernicke_router"),
            ("enc_dim", "384"),
            ("trunk_in_dim", "1216"),
            ("hidden_dim", "256"),
            ("mlp_dim", "512"),
            ("ptr_dim", "128"),
        ],
    );

    let router_f32 = WernickeRouter::new(
        MmapWeights::from_bytes(raw_bytes.clone()).unwrap(),
        cfg.clone(),
    )
    .unwrap();
    let q8_bytes = pack_safetensors_bytes_to_q8(&raw_bytes).unwrap();
    let q8_weights = MmapWeights::from_bytes(q8_bytes).unwrap();
    let meta_cfg = WernickeConfig::from_weights_metadata(&q8_weights).expect("metadata preserved");
    assert_eq!(meta_cfg.hidden_dim, 256);
    let router_q8 = WernickeRouter::new(q8_weights, meta_cfg).unwrap();

    let flags = [0.0f32; 16];
    let p_f32 = router_f32
        .route(text, &encoded, None, None, &flags)
        .unwrap();
    let p_q8 = router_q8.route(text, &encoded, None, None, &flags).unwrap();

    assert_eq!(p_q8.family, WernickeFamily::Store);
    assert_eq!(p_q8.opcode, WernickeOpcode::Tool(0));
    assert!(!p_q8.needs_broca_plan);
    assert_eq!(p_q8.mem_type_idx, 1);
    assert_eq!(p_q8.link_type_idx, 1);
    assert_eq!(p_q8.src_reg, WernickeRegCode::LastSaved);
    assert_eq!(p_q8.dst_reg, WernickeRegCode::Recall(1));
    assert!((p_f32.salience - p_q8.salience).abs() < 1e-2);

    assert_eq!(
        p_q8.spans[WernickeSlotRole::PrimaryText as usize]
            .as_ref()
            .map(|s| s.text.as_str()),
        Some("Vågsbygd")
    );
    assert!(
        p_q8.spans[WernickeSlotRole::SecondaryTarget as usize].is_none(),
        "[CLS] (0,0) sentinel must decode as unused None"
    );
    assert_eq!(
        p_q8.spans[WernickeSlotRole::TagList as usize]
            .as_ref()
            .map(|s| s.text.as_str()),
        Some("rust")
    );
    assert!(p_q8.spans[WernickeSlotRole::FilePath as usize].is_none());
}
