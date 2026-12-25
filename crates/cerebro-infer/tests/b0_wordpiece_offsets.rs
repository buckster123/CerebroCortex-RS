//! Slice `B0` (`CHARTER.md` `D20`, `MSG-034` #4) — `WordPieceTokenizer::encode_with_offsets`
//! raw UTF-8 `(start, end)` byte-span tests across ASCII, Rust paths, Nordic (`æøå`, `İ`),
//! CJK, emoji, BOM/zero-width control characters, `##` subword splits, `[UNK]` fallbacks, and empty inputs.

use std::collections::HashMap;

use cerebro_infer::WordPieceTokenizer;

fn make_test_tokenizer() -> WordPieceTokenizer {
    let tokens = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]", "save", "note", "in", "vag", "##sby", "##gd", "æ",
        "##ø", "##a", "i", "crates", "/", "cerebro", "-", "infer", "src", "lib", ".", "rs", "東",
        "京", "hello", "##world", ":", "$",
    ];
    let mut vocab = HashMap::new();
    for (idx, &t) in tokens.iter().enumerate() {
        vocab.insert(t.to_string(), idx as u32);
    }
    WordPieceTokenizer::from_vocab_map(vocab, 64, true).expect("valid vocab")
}

#[test]
fn wordpiece_encode_with_offsets_preserves_raw_utf8_char_boundaries_and_subwords() {
    let tok = make_test_tokenizer();

    let cases = [
        "",
        "   ",
        "/?:$...",
        "\u{FEFF}\u{200B}\0",
        "Save note in Vågsbygd æøå İ!",
        "crates/cerebro-infer/src/lib.rs",
        "東京🦀\u{200B}HelloWorld",
        &"x".repeat(140), // triggers > max_input_chars_per_word -> [UNK]
    ];

    for &input in &cases {
        let seq = tok.encode_with_offsets(input);
        assert_eq!(seq.ids, tok.encode_one(input), "ID parity on {input:?}");
        assert_eq!(seq.ids.len(), seq.byte_spans.len());
        assert!(seq.ids.len() >= 2);
        assert_eq!(seq.byte_spans[0], (0, 0), "[CLS] sentinel");
        assert_eq!(
            seq.byte_spans[seq.byte_spans.len() - 1],
            (0, 0),
            "[SEP] sentinel"
        );

        for (pos, &(st, en)) in seq.byte_spans.iter().enumerate() {
            let st_u = st as usize;
            let en_u = en as usize;
            assert!(
                st_u <= en_u && en_u <= input.len(),
                "out-of-bounds span ({st_u}, {en_u}) at token {pos} for {input:?}"
            );
            assert!(
                input.is_char_boundary(st_u) && input.is_char_boundary(en_u),
                "non-char-boundary span ({st_u}, {en_u}) at token {pos} for {input:?}"
            );
            if pos > 0 && pos + 1 < seq.ids.len() {
                assert!(
                    st_u < en_u,
                    "body token {pos} must cover non-empty raw slice in {input:?}"
                );
                let _slice = &input[st_u..en_u];
            }
        }
    }

    // Exact raw substring reconstruction on Nordic NFD accent-stripped `"Vågsbygd"` (`##` subwords!):
    let nordic = "Save in Vågsbygd";
    let seq = tok.encode_with_offsets(nordic);
    // Tokens: [CLS], "save", "in", "vag", "##sby", "##gd", [SEP]
    assert_eq!(seq.ids.len(), 7);
    let slices: Vec<&str> = seq.byte_spans[1..6]
        .iter()
        .map(|&(s, e)| &nordic[s as usize..e as usize])
        .collect();
    assert_eq!(slices, vec!["Save", "in", "Våg", "sby", "gd"]);
    // Spanning from subword 3 ("Våg") to subword 5 ("gd") recovers exact original "Vågsbygd"!
    let full_word = &nordic[seq.byte_spans[3].0 as usize..seq.byte_spans[5].1 as usize];
    assert_eq!(full_word, "Vågsbygd");

    // Exact Rust path extraction:
    let path_str = "ingest crates/cerebro-infer/src/lib.rs";
    let p_seq = tok.encode_with_offsets(path_str);
    // Token 1 is "ingest" -> [UNK]; tokens 2..(len-1) cover `crates/cerebro-infer/src/lib.rs`.
    let p_start = p_seq.byte_spans[2].0 as usize;
    let p_end = p_seq.byte_spans[p_seq.byte_spans.len() - 2].1 as usize;
    assert_eq!(&path_str[p_start..p_end], "crates/cerebro-infer/src/lib.rs");

    // CJK + unspaced emoji (`[UNK]` whole-word fallback) vs spaced emoji + `##world` subword:
    let cjk_attached = "東京🦀HelloWorld";
    let c_seq = tok.encode_with_offsets(cjk_attached);
    let c_slices: Vec<&str> = c_seq.byte_spans[1..c_seq.byte_spans.len() - 1]
        .iter()
        .map(|&(s, e)| &cjk_attached[s as usize..e as usize])
        .collect();
    assert_eq!(c_slices, vec!["東", "京", "🦀HelloWorld"]);

    let cjk_spaced = "東京 🦀 HelloWorld";
    let cs_seq = tok.encode_with_offsets(cjk_spaced);
    let cs_slices: Vec<&str> = cs_seq.byte_spans[1..cs_seq.byte_spans.len() - 1]
        .iter()
        .map(|&(s, e)| &cjk_spaced[s as usize..e as usize])
        .collect();
    assert_eq!(cs_slices, vec!["東", "京", "🦀", "Hello", "World"]);
}
