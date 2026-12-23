//! Pure-Rust OpenAI CLIP Byte-Level BPE Tokenizer (`I0.3`, `MSG-020` Guard #3).
//!
//! Matches `openai/clip-vit-base-patch32` (`vocab_size = 49,408`, `max_length = 77`):
//! - OpenAI 256-byte-to-Unicode bijective table,
//! - Whitespace collapse + lowercase + CLIP contraction/letter/digit/symbol pre-tokenization
//!   (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`, `\p{L}+`, `\p{N}`, `[^\s\p{L}\p{N}]+`),
//! - Appends `"</w>"` to the final byte-mapped char of every pre-token prior to ranked BPE merges,
//! - Wraps `<|startoftext|> = 49406 ... <|endoftext|> = 49407` truncated to `77` tokens, recording
//!   exact `eos_indices` per sequence for causal EOS pooling (`pad_id = 49407`).

use std::{collections::HashMap, path::Path};

use serde_json::Value;

use crate::{InferError, Result};

pub const CLIP_BOS_ID: u32 = 49406;
pub const CLIP_EOS_ID: u32 = 49407;
pub const CLIP_MAX_LENGTH: usize = 77;

/// Padded batch of CLIP BPE sequences (`[batch_size, seq_len]`) with exact per-row EOS positions.
#[derive(Debug, Clone)]
pub struct ClipBatchEncoding {
    pub ids: Vec<u32>,
    pub eos_indices: Vec<usize>,
    pub batch_size: usize,
    pub seq_len: usize,
}

#[derive(Debug, Clone)]
pub struct ClipBpeTokenizer {
    vocab: HashMap<String, u32>,
    bpe_ranks: HashMap<(String, String), usize>,
    byte_encoder: [char; 256],
    pub bos_id: u32,
    pub eos_id: u32,
    pub max_length: usize,
}

impl ClipBpeTokenizer {
    /// Load from OpenAI / HF `vocab.json` + `merges.txt`.
    pub fn from_vocab_and_merges(vocab_json: &[u8], merges_txt: &str) -> Result<Self> {
        let vocab_val: Value = serde_json::from_slice(vocab_json)?;
        let obj = vocab_val
            .as_object()
            .ok_or_else(|| InferError::InvalidConfig("CLIP vocab.json is not an object".into()))?;
        let mut vocab = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            let id = v.as_u64().ok_or_else(|| {
                InferError::InvalidConfig(format!("invalid CLIP token id for {k}"))
            })? as u32;
            vocab.insert(k.clone(), id);
        }

        let mut bpe_ranks = HashMap::new();
        for line in merges_txt.lines() {
            let s = line.trim();
            if s.is_empty() || s.starts_with("#version") {
                continue;
            }
            if let Some((a, b)) = s.split_once(' ') {
                let rank = bpe_ranks.len();
                bpe_ranks.insert((a.to_string(), b.to_string()), rank);
            }
        }
        Self::build(vocab, bpe_ranks)
    }

    /// Load from HuggingFace `tokenizer.json` (`model.vocab` + `model.merges`).
    pub fn from_tokenizer_json_bytes(json_bytes: &[u8]) -> Result<Self> {
        let root: Value = serde_json::from_slice(json_bytes)?;
        let obj = root["model"]["vocab"].as_object().ok_or_else(|| {
            InferError::InvalidConfig("CLIP tokenizer.json missing model.vocab".into())
        })?;
        let mut vocab = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if let Some(id) = v.as_u64() {
                vocab.insert(k.clone(), id as u32);
            }
        }
        let merges_arr = root["model"]["merges"].as_array().ok_or_else(|| {
            InferError::InvalidConfig("CLIP tokenizer.json missing model.merges".into())
        })?;
        let mut bpe_ranks = HashMap::with_capacity(merges_arr.len());
        for (rank, entry) in merges_arr.iter().enumerate() {
            if let Some(s) = entry.as_str() {
                if let Some((a, b)) = s.split_once(' ') {
                    bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                }
            } else if let Some(pair) = entry.as_array() {
                if pair.len() == 2 {
                    if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                        bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }
        Self::build(vocab, bpe_ranks)
    }

    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let d = dir.as_ref();
        let tok_json = d.join("tokenizer.json");
        if tok_json.is_file() {
            return Self::from_tokenizer_json_bytes(&std::fs::read(tok_json)?);
        }
        let vocab_path = d.join("vocab.json");
        let merges_path = d.join("merges.txt");
        Self::from_vocab_and_merges(
            &std::fs::read(vocab_path)?,
            &std::fs::read_to_string(merges_path)?,
        )
    }

    fn build(
        vocab: HashMap<String, u32>,
        bpe_ranks: HashMap<(String, String), usize>,
    ) -> Result<Self> {
        if vocab.is_empty() {
            return Err(InferError::InvalidConfig("empty CLIP BPE vocab".into()));
        }
        let bos_id = vocab.get("<|startoftext|>").copied().unwrap_or(CLIP_BOS_ID);
        let eos_id = vocab.get("<|endoftext|>").copied().unwrap_or(CLIP_EOS_ID);
        Ok(Self {
            vocab,
            bpe_ranks,
            byte_encoder: build_gpt2_byte_encoder(),
            bos_id,
            eos_id,
            max_length: CLIP_MAX_LENGTH,
        })
    }

    /// Encode a single string into `[<|startoftext|>, ..., <|endoftext|>]` (`len <= 77`).
    pub fn encode_one(&self, text: &str) -> Vec<u32> {
        let max_body = self.max_length.saturating_sub(2);
        let mut ids = Vec::with_capacity(32.min(self.max_length));
        ids.push(self.bos_id);

        // Collapse whitespace and lowercase (`do_lower_case: true`).
        let normalized = text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();

        'outer: for piece in clip_pre_tokenize(&normalized) {
            if piece.is_empty() {
                continue;
            }
            let bytes = piece.as_bytes();
            let mut word: Vec<String> = Vec::with_capacity(bytes.len());
            for (i, &b) in bytes.iter().enumerate() {
                let mut s = String::with_capacity(6);
                s.push(self.byte_encoder[b as usize]);
                if i + 1 == bytes.len() {
                    s.push_str("</w>");
                }
                word.push(s);
            }

            let merged = self.apply_bpe(word);
            for tok in merged {
                if ids.len() > max_body {
                    break 'outer;
                }
                let id = self.vocab.get(&tok).copied().unwrap_or(self.eos_id);
                ids.push(id);
            }
        }

        ids.push(self.eos_id);
        ids
    }

    /// Encode a batch of texts, padding to the batch longest (`<= 77`) with `eos_id` (`49407`)
    /// and recording each row's true EOS index (`seq.len() - 1`).
    pub fn encode_batch<S: AsRef<str>>(&self, texts: &[S]) -> ClipBatchEncoding {
        if texts.is_empty() {
            return ClipBatchEncoding {
                ids: Vec::new(),
                eos_indices: Vec::new(),
                batch_size: 0,
                seq_len: 0,
            };
        }
        let encoded: Vec<Vec<u32>> = texts.iter().map(|t| self.encode_one(t.as_ref())).collect();
        let seq_len = encoded.iter().map(Vec::len).max().unwrap_or(2);
        let batch_size = encoded.len();

        let mut ids = vec![self.eos_id; batch_size * seq_len];
        let mut eos_indices = Vec::with_capacity(batch_size);
        for (b, seq) in encoded.iter().enumerate() {
            let row_off = b * seq_len;
            ids[row_off..row_off + seq.len()].copy_from_slice(seq);
            eos_indices.push(seq.len() - 1);
        }

        ClipBatchEncoding {
            ids,
            eos_indices,
            batch_size,
            seq_len,
        }
    }

    fn apply_bpe(&self, mut word: Vec<String>) -> Vec<String> {
        while word.len() > 1 {
            let mut best: Option<(usize, usize)> = None; // (rank, first_idx)
            for i in 0..word.len() - 1 {
                let key = (word[i].clone(), word[i + 1].clone());
                if let Some(&rank) = self.bpe_ranks.get(&key) {
                    if best.map(|(r, _)| rank < r).unwrap_or(true) {
                        best = Some((rank, i));
                    }
                }
            }
            let Some((_, best_idx)) = best else {
                break;
            };
            let target_a = word[best_idx].clone();
            let target_b = word[best_idx + 1].clone();

            let mut next_word = Vec::with_capacity(word.len() - 1);
            let mut i = 0usize;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == target_a && word[i + 1] == target_b {
                    let mut combined = String::with_capacity(target_a.len() + target_b.len());
                    combined.push_str(&target_a);
                    combined.push_str(&target_b);
                    next_word.push(combined);
                    i += 2;
                } else {
                    next_word.push(std::mem::take(&mut word[i]));
                    i += 1;
                }
            }
            word = next_word;
        }
        word
    }
}

/// OpenAI GPT-2 / CLIP byte-to-Unicode bijective mapping (`bytes_to_unicode()`).
fn build_gpt2_byte_encoder() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut used = [false; 256];
    for b in (b'!'..=b'~').chain(0xA1u8..=0xACu8).chain(0xAEu8..=0xFFu8) {
        table[b as usize] = b as char;
        used[b as usize] = true;
    }
    let mut n = 0u32;
    for b in 0usize..256 {
        if !used[b] {
            table[b] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    table
}

/// Zero-regex implementation of OpenAI CLIP's pre-tokenizer pattern:
/// `'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+` on already-lowercased text.
fn clip_pre_tokenize(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0usize;

    while i < s.len() {
        let rem = &s[i..];
        let ch = rem.chars().next().unwrap();
        let ch_len = ch.len_utf8();

        if ch.is_whitespace() {
            i += ch_len;
            continue;
        }

        // English contractions `'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`.
        if bytes[i] == b'\'' {
            let after = &s[i + 1..];
            let matched_len =
                if after.starts_with("re") || after.starts_with("ve") || after.starts_with("ll") {
                    Some(3)
                } else if after.starts_with('s')
                    || after.starts_with('t')
                    || after.starts_with('m')
                    || after.starts_with('d')
                {
                    Some(2)
                } else {
                    None
                };
            if let Some(len) = matched_len {
                out.push(&s[i..i + len]);
                i += len;
                continue;
            }
        }

        if ch.is_alphabetic() {
            let start = i;
            i += ch_len;
            while i < s.len() {
                let c2 = s[i..].chars().next().unwrap();
                if c2.is_alphabetic() {
                    i += c2.len_utf8();
                } else {
                    break;
                }
            }
            out.push(&s[start..i]);
            continue;
        }

        // CLIP splits digits individually (`[\p{N}]`, NOT `+`!).
        if ch.is_numeric() {
            out.push(&s[i..i + ch_len]);
            i += ch_len;
            continue;
        }

        // Run of symbols/punctuation (`[^\s\p{L}\p{N}]+`), stopping before a contraction `'s` etc.
        let start = i;
        i += ch_len;
        while i < s.len() {
            let c2 = s[i..].chars().next().unwrap();
            if c2.is_whitespace() || c2.is_alphabetic() || c2.is_numeric() {
                break;
            }
            if c2 == '\'' {
                let after = &s[i + 1..];
                if after.starts_with("re")
                    || after.starts_with("ve")
                    || after.starts_with("ll")
                    || after.starts_with('s')
                    || after.starts_with('t')
                    || after.starts_with('m')
                    || after.starts_with('d')
                {
                    break;
                }
            }
            i += c2.len_utf8();
        }
        out.push(&s[start..i]);
    }
    out
}
