//! Pure-Rust BERT `WordPieceTokenizer` matching HuggingFace `BertNormalizer` + `BertPreTokenizer` (`I0.3`).
//!
//! Verified against `BAAI/bge-small-en-v1.5` (`tokenizer.json` / `vocab.txt`):
//! - `clean_text = true`, `handle_chinese_chars = true`, `lowercase = true`, NFD `Mn` accent stripping
//!   (`å -> a`, while preserving non-decomposing `ø` and `æ`),
//! - `BertPreTokenizer` isolating ASCII printable punctuation/symbols (`33..=47`, `58..=64`,
//!   `91..=96`, `123..=126`) + Unicode `P*` punctuation,
//! - Greedy longest-prefix `##` WordPiece (`max_input_chars_per_word = 100` -> `[UNK]=100`),
//! - Truncation to `max_length - 2` (`510`) wrapped with `[CLS]=101 ... [SEP]=102` (`max_length = 512`),
//!   padded to batch longest with `[PAD]=0`.

use std::{collections::HashMap, path::Path};

use serde_json::Value;
use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};

use crate::{InferError, Result};

/// Single BERT/BGE tokenized sequence with raw UTF-8 byte spans (`Slice B0`, `D20`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenizedSequence {
    /// `[CLS, t_1, ..., t_n, SEP]` token IDs (`len <= max_length`).
    pub ids: Vec<u32>,
    /// Raw UTF-8 `(start, end)` byte offsets in the original input `&str`
    /// (`(0, 0)` sentinel for `[CLS]` and `[SEP]`).
    pub byte_spans: Vec<(u32, u32)>,
}

/// Padded batch of tokenized BERT/BGE sequences (`[batch_size, seq_len]`).
#[derive(Debug, Clone)]
pub struct BatchEncoding {
    pub ids: Vec<u32>,
    pub attention_mask: Vec<u8>,
    pub batch_size: usize,
    pub seq_len: usize,
}

#[derive(Debug, Clone)]
pub struct WordPieceTokenizer {
    vocab: HashMap<String, u32>,
    id_to_tok: Vec<String>,
    pub pad_id: u32,
    pub unk_id: u32,
    pub cls_id: u32,
    pub sep_id: u32,
    pub max_length: usize,
    pub max_input_chars_per_word: usize,
    pub do_lower_case: bool,
}

impl WordPieceTokenizer {
    /// Load from a line-delimited `vocab.txt` file (token index == 0-based line number).
    pub fn from_vocab_txt_str(vocab_txt: &str, max_length: usize) -> Result<Self> {
        let mut vocab = HashMap::new();
        for (idx, line) in vocab_txt.lines().enumerate() {
            let tok = line.trim_end_matches('\r');
            vocab.insert(tok.to_string(), idx as u32);
        }
        Self::from_vocab_map(vocab, max_length, true)
    }

    pub fn from_vocab_txt_file(path: impl AsRef<Path>, max_length: usize) -> Result<Self> {
        let txt = std::fs::read_to_string(path.as_ref())?;
        Self::from_vocab_txt_str(&txt, max_length)
    }

    /// Load directly from a HuggingFace `tokenizer.json` file (`model.vocab` map).
    pub fn from_tokenizer_json_bytes(json_bytes: &[u8], max_length: usize) -> Result<Self> {
        let root: Value = serde_json::from_slice(json_bytes)?;
        let vocab_obj = root["model"]["vocab"].as_object().ok_or_else(|| {
            InferError::InvalidConfig("tokenizer.json missing model.vocab".into())
        })?;
        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        for (tok, id_val) in vocab_obj {
            let id = id_val.as_u64().ok_or_else(|| {
                InferError::InvalidConfig(format!("non-integer token id for {tok}"))
            })? as u32;
            vocab.insert(tok.clone(), id);
        }
        let do_lower = root["normalizer"]["lowercase"].as_bool().unwrap_or(true);
        let max_chars = root["model"]["max_input_chars_per_word"]
            .as_u64()
            .unwrap_or(100) as usize;
        let mut wp = Self::from_vocab_map(vocab, max_length, do_lower)?;
        wp.max_input_chars_per_word = max_chars;
        Ok(wp)
    }

    pub fn from_tokenizer_json_file(path: impl AsRef<Path>, max_length: usize) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())?;
        Self::from_tokenizer_json_bytes(&bytes, max_length)
    }

    pub fn from_vocab_map(
        vocab: HashMap<String, u32>,
        max_length: usize,
        do_lower_case: bool,
    ) -> Result<Self> {
        if vocab.is_empty() {
            return Err(InferError::InvalidConfig("empty WordPiece vocab".into()));
        }
        let pad_id = vocab.get("[PAD]").copied().unwrap_or(0);
        let unk_id = vocab
            .get("[UNK]")
            .copied()
            .ok_or_else(|| InferError::InvalidConfig("vocab missing [UNK]".into()))?;
        let cls_id = vocab
            .get("[CLS]")
            .copied()
            .ok_or_else(|| InferError::InvalidConfig("vocab missing [CLS]".into()))?;
        let sep_id = vocab
            .get("[SEP]")
            .copied()
            .ok_or_else(|| InferError::InvalidConfig("vocab missing [SEP]".into()))?;

        let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_tok = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            if let Some(slot) = id_to_tok.get_mut(id as usize) {
                *slot = tok.clone();
            }
        }

        Ok(Self {
            vocab,
            id_to_tok,
            pad_id,
            unk_id,
            cls_id,
            sep_id,
            max_length: max_length.max(4),
            max_input_chars_per_word: 100,
            do_lower_case,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    #[inline]
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_tok
            .get(id as usize)
            .map(String::as_str)
            .filter(|s| !s.is_empty())
    }

    /// Incremental detokenizer step for `<BOS_CHAT>` streaming (`Slice B2`, `D20`).
    /// Appends `##subword` suffixes and closing punctuation without a leading space.
    pub fn decode_prose_step(&self, no_space_next: &mut bool, id: u32) -> Option<String> {
        if id == self.pad_id || id == self.cls_id || id == self.sep_id {
            return None;
        }
        let raw = self.id_to_token(id).unwrap_or("[UNK]");
        if let Some(sub) = raw.strip_prefix("##") {
            *no_space_next = false;
            return Some(sub.to_string());
        }
        let is_close_punct = matches!(
            raw,
            "." | "," | "!" | "?" | ":" | ";" | ")" | "]" | "}" | "%" | "'"
        );
        let is_open_punct = matches!(raw, "(" | "[" | "{" | "#" | "$");
        let out = if *no_space_next || is_close_punct {
            raw.to_string()
        } else {
            format!(" {raw}")
        };
        *no_space_next = is_open_punct;
        Some(out)
    }

    /// Detokenize a slice of WordPiece token IDs into natural prose.
    pub fn decode_prose(&self, ids: &[u32]) -> String {
        let mut out = String::new();
        let mut no_space_next = true;
        for &id in ids {
            if let Some(piece) = self.decode_prose_step(&mut no_space_next, id) {
                out.push_str(&piece);
            }
        }
        out
    }

    /// Detokenize `<BOS_PLAN>` WordPiece text argument tokens (`compact_punct = true` joins
    /// `/`, `.`, `-`, `_`, `:` tightly for file paths, hex IDs, and tags).
    pub fn decode_arg_text(&self, ids: &[u32], compact_punct: bool) -> String {
        if !compact_punct {
            return self.decode_prose(ids);
        }
        let mut out = String::new();
        let mut glue_next = true;
        for &id in ids {
            if id == self.pad_id || id == self.cls_id || id == self.sep_id {
                continue;
            }
            let raw = self.id_to_token(id).unwrap_or("[UNK]");
            if let Some(sub) = raw.strip_prefix("##") {
                out.push_str(sub);
                glue_next = false;
                continue;
            }
            let is_glue = matches!(raw, "/" | "." | "-" | "_" | ":" | "#" | "$" | "~");
            if glue_next || is_glue {
                out.push_str(raw);
            } else {
                out.push(' ');
                out.push_str(raw);
            }
            glue_next = is_glue;
        }
        out
    }

    /// Encode a single string into `[CLS] ... [SEP]` token IDs (length `<= self.max_length`).
    pub fn encode_one(&self, text: &str) -> Vec<u32> {
        self.encode_with_offsets(text).ids
    }

    /// Encode a single string into `[CLS] ... [SEP]` token IDs paired with exact raw UTF-8
    /// `(start, end)` byte offsets in `text` (`Slice B0`, `D20`, `MSG-034` #4).
    pub fn encode_with_offsets(&self, text: &str) -> TokenizedSequence {
        let max_body = self.max_length.saturating_sub(2);
        let cap = 64.min(self.max_length);
        let mut ids = Vec::with_capacity(cap);
        let mut byte_spans = Vec::with_capacity(cap);
        ids.push(self.cls_id);
        byte_spans.push((0, 0));

        let (cleaned, norm_map) = self.normalize_with_spans(text);
        'outer: for (w_start, w_end) in bert_pre_tokenize_spans(&cleaned) {
            let word = &cleaned[w_start..w_end];
            let char_count = word.chars().count();
            if char_count == 0 {
                continue;
            }
            let whole_span = (norm_map[w_start].0, norm_map[w_end - 1].1);
            if char_count > self.max_input_chars_per_word {
                if ids.len() > max_body {
                    break;
                }
                ids.push(self.unk_id);
                byte_spans.push(whole_span);
                continue;
            }

            // Fast exact whole-word lookup before subword splitting.
            if let Some(&id) = self.vocab.get(word) {
                if ids.len() > max_body {
                    break;
                }
                ids.push(id);
                byte_spans.push(whole_span);
                continue;
            }

            let mut sub_tokens: Vec<(u32, (u32, u32))> = Vec::with_capacity(4);
            let mut start = 0usize;
            let mut is_bad = false;
            let mut prefix_buf = String::with_capacity(word.len() + 2);

            while start < word.len() {
                let mut end = word.len();
                let mut cur_id: Option<u32> = None;
                while start < end {
                    let slice = &word[start..end];
                    let found = if start == 0 {
                        self.vocab.get(slice).copied()
                    } else {
                        prefix_buf.clear();
                        prefix_buf.push_str("##");
                        prefix_buf.push_str(slice);
                        self.vocab.get(&prefix_buf).copied()
                    };
                    if let Some(id) = found {
                        cur_id = Some(id);
                        break;
                    }
                    // Step `end` back by one UTF-8 scalar value.
                    end -= word[..end]
                        .chars()
                        .next_back()
                        .map(char::len_utf8)
                        .unwrap_or(1);
                }

                if let Some(id) = cur_id {
                    // `start..end` indexes `word` (`&cleaned[w_start..w_end]`), excluding `"##"`.
                    let raw_span = (norm_map[w_start + start].0, norm_map[w_start + end - 1].1);
                    sub_tokens.push((id, raw_span));
                    start = end;
                } else {
                    is_bad = true;
                    break;
                }
            }

            if is_bad {
                if ids.len() > max_body {
                    break;
                }
                ids.push(self.unk_id);
                byte_spans.push(whole_span);
            } else {
                for (id, span) in sub_tokens {
                    if ids.len() > max_body {
                        break 'outer;
                    }
                    ids.push(id);
                    byte_spans.push(span);
                }
            }
        }

        ids.push(self.sep_id);
        byte_spans.push((0, 0));
        TokenizedSequence { ids, byte_spans }
    }

    /// Encode a batch of texts padded to `PaddingStrategy::BatchLongest` (`<= self.max_length`).
    pub fn encode_batch<S: AsRef<str>>(&self, texts: &[S]) -> BatchEncoding {
        if texts.is_empty() {
            return BatchEncoding {
                ids: Vec::new(),
                attention_mask: Vec::new(),
                batch_size: 0,
                seq_len: 0,
            };
        }
        let encoded: Vec<Vec<u32>> = texts.iter().map(|t| self.encode_one(t.as_ref())).collect();
        let seq_len = encoded.iter().map(Vec::len).max().unwrap_or(2);
        let batch_size = encoded.len();

        let mut ids = vec![self.pad_id; batch_size * seq_len];
        let mut attention_mask = vec![0u8; batch_size * seq_len];
        for (b, seq) in encoded.iter().enumerate() {
            let row_off = b * seq_len;
            ids[row_off..row_off + seq.len()].copy_from_slice(seq);
            attention_mask[row_off..row_off + seq.len()].fill(1);
        }

        BatchEncoding {
            ids,
            attention_mask,
            batch_size,
            seq_len,
        }
    }

    fn normalize_with_spans(&self, text: &str) -> (String, Vec<(u32, u32)>) {
        let mut out = String::with_capacity(text.len() + 8);
        let mut spans = Vec::with_capacity(text.len() + 8);

        let push_mapped =
            |c: char, raw_span: (u32, u32), out: &mut String, spans: &mut Vec<(u32, u32)>| {
                out.push(c);
                for _ in 0..c.len_utf8() {
                    spans.push(raw_span);
                }
            };

        for (raw_idx, c) in text.char_indices() {
            if c == '\0' || c == '\u{FFFD}' || is_bert_control(c) {
                continue;
            }
            let raw_span = (raw_idx as u32, (raw_idx + c.len_utf8()) as u32);
            if is_bert_whitespace(c) {
                push_mapped(' ', raw_span, &mut out, &mut spans);
                continue;
            }
            if is_cjk_char(c) {
                push_mapped(' ', raw_span, &mut out, &mut spans);
                push_mapped(c, raw_span, &mut out, &mut spans);
                push_mapped(' ', raw_span, &mut out, &mut spans);
                continue;
            }
            if self.do_lower_case {
                for lc in c.to_lowercase() {
                    for d in lc.nfd() {
                        if !is_combining_mark(d) {
                            push_mapped(d, raw_span, &mut out, &mut spans);
                        }
                    }
                }
            } else {
                push_mapped(c, raw_span, &mut out, &mut spans);
            }
        }
        debug_assert_eq!(out.len(), spans.len());
        (out, spans)
    }
}

#[inline]
fn is_bert_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r') || c.is_whitespace()
}

#[inline]
fn is_bert_control(c: char) -> bool {
    if matches!(c, '\t' | '\n' | '\r') {
        return false;
    }
    c.is_control()
        || matches!(
            c,
            '\u{00AD}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{202F}'
                | '\u{2060}'..='\u{206F}'
                | '\u{FEFF}'
                | '\u{FFF9}'..='\u{FFFB}'
        )
}

#[inline]
fn is_cjk_char(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0xF900..=0xFAFF
            | 0x2F800..=0x2FA1F
    )
}

/// HF `BertPreTokenizer` punctuation definition: all 4 ASCII printable non-alphanumeric ranges
/// (`!`..`/`, `:`..`@`, `[`..`` ` ``, `{`..`~`, including ASCII symbols `$+<=>^`|~`) plus Unicode `P*`.
#[inline]
pub fn is_bert_punctuation(c: char) -> bool {
    let cp = c as u32;
    if matches!(cp, 33..=47 | 58..=64 | 91..=96 | 123..=126) {
        return true;
    }
    if c.is_ascii() {
        return false;
    }
    is_unicode_general_punctuation(cp)
}

#[inline]
fn is_unicode_general_punctuation(cp: u32) -> bool {
    // Covers Latin-1 / General Punctuation / CJK Symbols & Punctuation / Fullwidth & Halfwidth P* blocks.
    matches!(
        cp,
        0x00A1 | 0x00A7 | 0x00AB | 0x00B6..=0x00B7 | 0x00BB | 0x00BF
            | 0x037E | 0x0387 | 0x055A..=0x055F | 0x0589..=0x058A | 0x05BE | 0x05C0 | 0x05C3 | 0x05C6
            | 0x05F3..=0x05F4 | 0x0609..=0x060A | 0x060C..=0x060D | 0x061B | 0x061E..=0x061F
            | 0x066A..=0x066D | 0x06D4 | 0x0964..=0x0965 | 0x2010..=0x2027 | 0x2030..=0x205E
            | 0x2E00..=0x2E5D | 0x3001..=0x3003 | 0x3008..=0x3011 | 0x3014..=0x301F | 0x3030
            | 0x303D | 0x30A0 | 0x30FB | 0xFE10..=0xFE19 | 0xFE30..=0xFE52 | 0xFE54..=0xFE61
            | 0xFE63 | 0xFE68 | 0xFE6A..=0xFE6B | 0xFF01..=0xFF03 | 0xFF05..=0xFF0A
            | 0xFF0C..=0xFF0F | 0xFF1A..=0xFF1B | 0xFF1F..=0xFF20 | 0xFF3B..=0xFF3D | 0xFF3F
            | 0xFF5B | 0xFF5D | 0xFF5F..=0xFF65
    )
}

fn bert_pre_tokenize_spans(s: &str) -> Vec<(usize, usize)> {
    let mut tokens = Vec::new();
    let mut span_start: Option<usize> = None;

    for (idx, c) in s.char_indices() {
        if c == ' ' || c.is_whitespace() {
            if let Some(st) = span_start.take() {
                tokens.push((st, idx));
            }
        } else if is_bert_punctuation(c) {
            if let Some(st) = span_start.take() {
                tokens.push((st, idx));
            }
            tokens.push((idx, idx + c.len_utf8()));
        } else if span_start.is_none() {
            span_start = Some(idx);
        }
    }
    if let Some(st) = span_start {
        tokens.push((st, s.len()));
    }
    tokens
}
