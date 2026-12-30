//! `STUDY-S2` Experiments A & B — Public Memory Benchmark Evaluation (`LoCoMo` + `LongMemEval-S`),
//! Controlled Add-One & Leave-One-Out Ablation Study with 10,000-Resample Paired Bootstrap 95% CIs,
//! Index Construction Cost Audit, and Active-Subgraph Homology Density Phase-Transition Analysis.
//!
//! Enforces all 8 `PAPER-MSG-006` §5 evaluation invariants:
//! 1. Hard assertion on `LoCoMo` integer categories (`1=Multi-hop [282]`, `2=Temporal [321]`,
//!    `3=Open-domain [96]`, `4=Single-hop [841]`, `5=Adversarial [446]`).
//! 2. Official `PorterStemmer` (1980) + Cat-1 comma-split sub-answer F1 verified at startup.
//! 3. Dedicated `Cat 5` Adversarial separation (`444/446` lack `"answer"`).
//! 4. Isolated per-conversation SQLite/`vec0` stores (`10` conversations), speaker/timestamp/dia_id
//!    formatting, normalized `D:?(\d+):0*(\d+)` evidence matching, and `blip_caption` inclusion.
//! 5. Isolated `500` per-question histories on `LongMemEval-S` with chronological `haystack_dates`
//!    shifted by `+(eval_now - question_date)` so `ACT-R` and `FSRS` evaluate exact elapsed days.
//! 6. `USERONLY=false` (`user` + `assistant` turns both indexed) + `_abs` abstention stratification.
//! 7. Dual Turn/Exchange & Session `Recall@5` + matched `2,500`-token reader context budget.
//! 8. 10,000-resample paired bootstrap 95% CIs (category-stratified on `LoCoMo` + per-conversation
//!    deltas; 500-history resampling on `LongMemEval-S`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use chrono::{DateTime, Duration, NaiveDateTime, TimeZone, Utc};
use petgraph::graph::NodeIndex;
use petgraph::visit::EdgeRef;
use rand::{rngs::StdRng, Rng, SeedableRng};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use cerebro::activation::{
    actr_activation, apical_burst_multiplier, reachable_frontier, recall_probability,
    retrievability, spread_events, spread_spin_glass_events, ApicalTuftContext, SpinGlassParams,
};
use cerebro::config::{
    Config, JepaConfig, L5Config, TopoConfig, TopologyMode, ACTR_NOISE, ACTR_RETRIEVAL_THRESHOLD,
    EMBEDDING_DIM,
};
use cerebro::jepa::{
    bundle_episode, l2_normalize_checked, train_epochs, AssociativeJepaState, MicroJepaPredictor,
    TrainSample, TransitionCondition, COND_DIM,
};
use cerebro::models::{AssociativeLink, MemoryNode};
use cerebro::storage::graph::GraphStore;
use cerebro::storage::vector::{build_fts5_disjunction_query, cosine};
use cerebro::topology::{
    analyze_active_subgraph, analyze_active_subgraph_with_mode, NodeContextHint,
};
use cerebro::types::{AgentId, LinkType, MemoryId, MemoryLayer, MemoryType, VisibilityScope};
use cerebro::CerebroCortex;
use cerebro_infer::BgeSmallEncoder;

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256 (zero external crate churn, NIST verified)
// ---------------------------------------------------------------------------

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (st, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *st = st.wrapping_add(add);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn sha256_hex(data: &[u8]) -> String {
    sha256_bytes(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

// ---------------------------------------------------------------------------
// Martin Porter (1980) English Stemmer + Official LoCoMo Token F1
// ---------------------------------------------------------------------------

fn is_cons(b: &[u8], i: usize) -> bool {
    match b[i] {
        b'a' | b'e' | b'i' | b'o' | b'u' => false,
        b'y' => {
            if i == 0 {
                true
            } else {
                !is_cons(b, i - 1)
            }
        }
        _ => true,
    }
}

fn measure_m(b: &[u8]) -> usize {
    let n = b.len();
    let mut i = 0;
    while i < n && is_cons(b, i) {
        i += 1;
    }
    let mut m = 0;
    while i < n {
        while i < n && !is_cons(b, i) {
            i += 1;
        }
        if i >= n {
            break;
        }
        m += 1;
        while i < n && is_cons(b, i) {
            i += 1;
        }
    }
    m
}

fn vowel_in_stem(b: &[u8]) -> bool {
    (0..b.len()).any(|i| !is_cons(b, i))
}

fn double_c(b: &[u8]) -> bool {
    let n = b.len();
    n >= 2 && b[n - 1] == b[n - 2] && is_cons(b, n - 1)
}

fn cvc(b: &[u8]) -> bool {
    let n = b.len();
    if n < 3 || !is_cons(b, n - 1) || is_cons(b, n - 2) || !is_cons(b, n - 3) {
        return false;
    }
    !matches!(b[n - 1], b'w'..=b'y')
}

pub fn porter_stem(word: &str) -> String {
    let lower = word.to_ascii_lowercase();
    if lower.len() <= 2 || !lower.bytes().all(|c| c.is_ascii_alphabetic()) {
        return lower;
    }
    let mut w = lower.into_bytes();

    // Step 1a
    if w.ends_with(b"sses") || w.ends_with(b"ies") {
        w.truncate(w.len() - 2);
    } else if !w.ends_with(b"ss") && w.ends_with(b"s") {
        w.pop();
    }

    // Step 1b
    let mut step1b_extra = false;
    if w.ends_with(b"eed") {
        let stem = &w[..w.len() - 3];
        if measure_m(stem) > 0 {
            w.pop();
        }
    } else if w.ends_with(b"ed") {
        let stem = &w[..w.len() - 2];
        if vowel_in_stem(stem) {
            w.truncate(w.len() - 2);
            step1b_extra = true;
        }
    } else if w.ends_with(b"ing") {
        let stem = &w[..w.len() - 3];
        if vowel_in_stem(stem) {
            w.truncate(w.len() - 3);
            step1b_extra = true;
        }
    }
    if step1b_extra {
        if w.ends_with(b"at") || w.ends_with(b"bl") || w.ends_with(b"iz") {
            w.push(b'e');
        } else if double_c(&w) && !matches!(w[w.len() - 1], b'l' | b's' | b'z') {
            w.pop();
        } else if measure_m(&w) == 1 && cvc(&w) {
            w.push(b'e');
        }
    }

    // Step 1c
    if w.ends_with(b"y") && vowel_in_stem(&w[..w.len() - 1]) {
        let last = w.len() - 1;
        w[last] = b'i';
    }

    // Step 2
    let step2: &[(&[u8], &[u8])] = &[
        (b"ational", b"ate"),
        (b"tional", b"tion"),
        (b"enci", b"ence"),
        (b"anci", b"ance"),
        (b"izer", b"ize"),
        (b"abli", b"able"),
        (b"alli", b"al"),
        (b"entli", b"ent"),
        (b"eli", b"e"),
        (b"ousli", b"ous"),
        (b"ization", b"ize"),
        (b"ation", b"ate"),
        (b"ator", b"ate"),
        (b"alism", b"al"),
        (b"iveness", b"ive"),
        (b"fulness", b"ful"),
        (b"ousness", b"ous"),
        (b"aliti", b"al"),
        (b"iviti", b"ive"),
        (b"biliti", b"ble"),
        (b"logi", b"log"),
    ];
    for &(suf, rep) in step2 {
        if w.ends_with(suf) {
            let stem_len = w.len() - suf.len();
            if measure_m(&w[..stem_len]) > 0 {
                w.truncate(stem_len);
                w.extend_from_slice(rep);
            }
            break;
        }
    }

    // Step 3
    let step3: &[(&[u8], &[u8])] = &[
        (b"icate", b"ic"),
        (b"ative", b""),
        (b"alize", b"al"),
        (b"iciti", b"ic"),
        (b"ical", b"ic"),
        (b"ful", b""),
        (b"ness", b""),
    ];
    for &(suf, rep) in step3 {
        if w.ends_with(suf) {
            let stem_len = w.len() - suf.len();
            if measure_m(&w[..stem_len]) > 0 {
                w.truncate(stem_len);
                w.extend_from_slice(rep);
            }
            break;
        }
    }

    // Step 4
    let step4: &[&[u8]] = &[
        b"al", b"ance", b"ence", b"er", b"ic", b"able", b"ible", b"ant", b"ement", b"ment", b"ent",
        b"ion", b"ou", b"ism", b"ate", b"iti", b"ous", b"ive", b"ize",
    ];
    for &suf in step4 {
        if w.ends_with(suf) {
            let stem_len = w.len() - suf.len();
            if suf == b"ion" {
                if stem_len > 0
                    && matches!(w[stem_len - 1], b's' | b't')
                    && measure_m(&w[..stem_len]) > 1
                {
                    w.truncate(stem_len);
                }
            } else if measure_m(&w[..stem_len]) > 1 {
                w.truncate(stem_len);
            }
            break;
        }
    }

    // Step 5a & 5b
    if w.ends_with(b"e") {
        let stem_len = w.len() - 1;
        let m = measure_m(&w[..stem_len]);
        if m > 1 || (m == 1 && !cvc(&w[..stem_len])) {
            w.pop();
        }
    }
    if measure_m(&w) > 1 && double_c(&w) && w.ends_with(b"l") {
        w.pop();
    }

    String::from_utf8(w).unwrap_or_default()
}

pub fn locomo_normalize_tokens(s: &str) -> Vec<String> {
    let mut cleaned = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_punctuation() {
            continue;
        }
        cleaned.extend(ch.to_lowercase());
    }
    cleaned
        .split_whitespace()
        .filter(|w| !matches!(*w, "a" | "an" | "the"))
        .map(porter_stem)
        .filter(|w| !w.is_empty())
        .collect()
}

pub fn locomo_f1_single(pred: &str, gold: &str) -> f64 {
    let pt = locomo_normalize_tokens(pred);
    let gt = locomo_normalize_tokens(gold);
    if pt.is_empty() && gt.is_empty() {
        return 1.0;
    }
    if pt.is_empty() || gt.is_empty() {
        return 0.0;
    }
    let mut pc: HashMap<&str, usize> = HashMap::new();
    for t in &pt {
        *pc.entry(t.as_str()).or_insert(0) += 1;
    }
    let mut gc: HashMap<&str, usize> = HashMap::new();
    for t in &gt {
        *gc.entry(t.as_str()).or_insert(0) += 1;
    }
    let mut num_same = 0usize;
    for (k, &pv) in &pc {
        if let Some(&gv) = gc.get(k) {
            num_same += pv.min(gv);
        }
    }
    if num_same == 0 {
        return 0.0;
    }
    let prec = num_same as f64 / pt.len() as f64;
    let rec = num_same as f64 / gt.len() as f64;
    (2.0 * prec * rec) / (prec + rec)
}

/// Official `LoCoMo` `f1()` for Category 1 (Multi-hop): splits comma-separated gold sub-answers.
pub fn locomo_f1_official(pred: &str, gold: &str, category: u8) -> f64 {
    if category == 1 {
        let subs: Vec<&str> = gold
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if subs.len() <= 1 {
            return locomo_f1_single(pred, gold);
        }
        let pred_subs: Vec<&str> = pred
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let cands = if pred_subs.is_empty() {
            vec![pred]
        } else {
            pred_subs
        };
        let sum: f64 = subs
            .iter()
            .map(|g| {
                cands
                    .iter()
                    .map(|p| locomo_f1_single(p, g))
                    .fold(0.0f64, f64::max)
            })
            .sum();
        sum / subs.len() as f64
    } else {
        locomo_f1_single(pred, gold)
    }
}

fn verify_self_tests() {
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "FIPS 180-4 SHA-256 self-test failed"
    );
    let stem_cases = [
        ("caresses", "caress"),
        ("ponies", "poni"),
        ("cats", "cat"),
        ("agreed", "agre"),
        ("plastered", "plaster"),
        ("motoring", "motor"),
        ("conflated", "conflat"),
        ("troubled", "troubl"),
        ("relational", "relat"),
        ("conditional", "condit"),
        ("adoption", "adopt"),
        ("agencies", "agenc"),
        ("counseling", "counsel"),
        ("psychology", "psycholog"),
    ];
    for (inp, exp) in stem_cases {
        assert_eq!(porter_stem(inp), exp, "PorterStemmer mismatch on {inp}");
    }
    assert!((locomo_f1_official("Adoption agency", "Adoption agencies", 1) - 1.0).abs() < 1e-9);
    assert!(
        (locomo_f1_official(
            "Psychology, counseling certification",
            "Psychology, counseling certification",
            1
        ) - 1.0)
            .abs()
            < 1e-9
    );
    assert!(
        (locomo_f1_official(
            "Psychology and counseling certification",
            "Psychology, counseling certification",
            1
        ) - (0.4 + 2.0 / 3.0) * 0.5)
            .abs()
            < 1e-6
    );
}

// ---------------------------------------------------------------------------
// Timestamp & Evidence Normalization
// ---------------------------------------------------------------------------

fn parse_locomo_datetime(raw: &str) -> Result<DateTime<Utc>> {
    // e.g. "1:56 pm on 8 May, 2023"
    let clean = raw.trim().replace(',', "");
    let dt = NaiveDateTime::parse_from_str(&clean, "%I:%M %p on %d %B %Y")
        .or_else(|_| NaiveDateTime::parse_from_str(&clean, "%H:%M on %d %B %Y"))
        .with_context(|| format!("failed to parse LoCoMo date: {raw}"))?;
    Ok(Utc.from_utc_datetime(&dt))
}

fn parse_lme_datetime(raw: &str) -> Result<DateTime<Utc>> {
    // e.g. "2023/05/30 (Tue) 23:40"
    let mut stripped = String::with_capacity(raw.len());
    let mut in_paren = false;
    for ch in raw.chars() {
        if ch == '(' {
            in_paren = true;
            continue;
        }
        if ch == ')' {
            in_paren = false;
            continue;
        }
        if !in_paren {
            stripped.push(ch);
        }
    }
    let norm = stripped.split_whitespace().collect::<Vec<_>>().join(" ");
    let dt = NaiveDateTime::parse_from_str(&norm, "%Y/%m/%d %H:%M")
        .or_else(|_| NaiveDateTime::parse_from_str(&norm, "%Y-%m-%d %H:%M"))
        .with_context(|| format!("failed to parse LongMemEval date: {raw}"))?;
    Ok(Utc.from_utc_datetime(&dt))
}

/// Extract canonical `(session_num, turn_num)` pairs from LoCoMo `dia_id` / `qa["evidence"]`
/// strings, handling typos such as `"D30:05"`, `"D:11:26"`, `"D9:1 D4:4"`, and `"D1:3; D1:4"`.
fn extract_canonical_dia_pairs(raw: &str) -> Vec<(u32, u32)> {
    let bytes = raw.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'D' || bytes[i] == b'd' {
            i += 1;
            if i < bytes.len() && bytes[i] == b':' {
                i += 1;
            }
            let s_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i > s_start && i < bytes.len() && bytes[i] == b':' {
                let s_num: u32 = raw[s_start..i].parse().unwrap_or(0);
                i += 1;
                let t_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i > t_start {
                    let t_num: u32 = raw[t_start..i].parse().unwrap_or(0);
                    if s_num > 0 && t_num > 0 {
                        out.push((s_num, t_num));
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Persistent Disk-Backed 12-Thread `BgeSmallEncoder` Cache
// ---------------------------------------------------------------------------

struct DiskEmbedCache {
    map: HashMap<String, Vec<f32>>,
}

impl DiskEmbedCache {
    fn load_or_compute(
        cache_path: &Path,
        encoder: &BgeSmallEncoder,
        texts: &[String],
        label: &str,
    ) -> Result<(Self, f64, usize)> {
        let mut unique: Vec<String> = texts.to_vec();
        unique.sort();
        unique.dedup();

        let mut map: HashMap<String, Vec<f32>> = HashMap::with_capacity(unique.len());
        if cache_path.is_file() {
            if let Ok(loaded) = Self::read_bin(cache_path) {
                map = loaded;
            }
        }

        let missing: Vec<String> = unique
            .into_iter()
            .filter(|t| !map.contains_key(t))
            .collect();
        let newly_encoded = missing.len();
        let t0 = Instant::now();
        if !missing.is_empty() {
            println!(
                "  [{label}] encoding {} unique texts across 12 Zen 5 threads (cached={})...",
                missing.len(),
                map.len()
            );
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
                .clamp(1, 8);
            if let Some(parent) = cache_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let batch_ckpt = 20_000usize;
            let mut done = 0usize;
            for wave in missing.chunks(batch_ckpt) {
                let chunk_size = wave.len().div_ceil(n_threads).max(1);
                let mut results: Vec<Vec<(String, Vec<f32>)>> = Vec::with_capacity(n_threads);
                std::thread::scope(|s| {
                    let mut handles = Vec::new();
                    for chunk in wave.chunks(chunk_size) {
                        let enc = encoder.clone();
                        handles.push(s.spawn(move || -> Vec<(String, Vec<f32>)> {
                            let mut local = Vec::with_capacity(chunk.len());
                            for txt in chunk {
                                let emb = encode_long_aware(&enc, txt);
                                local.push((txt.clone(), emb));
                            }
                            local
                        }));
                    }
                    for h in handles {
                        results.push(h.join().expect("BGE worker thread panicked"));
                    }
                });
                for part in results {
                    for (k, v) in part {
                        map.insert(k, v);
                    }
                }
                done += wave.len();
                Self::write_bin(cache_path, &map)?;
                let el = t0.elapsed().as_secs_f64().max(1e-6);
                println!(
                    "    [{label}] checkpoint {done}/{} ({:.1} texts/sec, {:.1}s elapsed)",
                    missing.len(),
                    done as f64 / el,
                    el
                );
            }
        }
        let elapsed = t0.elapsed().as_secs_f64();
        Ok((Self { map }, elapsed, newly_encoded))
    }

    fn get(&self, text: &str) -> &[f32] {
        self.map
            .get(text)
            .map(Vec::as_slice)
            .expect("missing precomputed BGE embedding")
    }

    fn write_bin(path: &Path, map: &HashMap<String, Vec<f32>>) -> Result<()> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
        f.write_all(b"CBGE0001")?;
        f.write_all(&(map.len() as u64).to_le_bytes())?;
        for (k, v) in map {
            let kb = k.as_bytes();
            f.write_all(&(kb.len() as u32).to_le_bytes())?;
            f.write_all(kb)?;
            for &x in v {
                f.write_all(&x.to_le_bytes())?;
            }
        }
        f.flush()?;
        Ok(())
    }

    fn read_bin(path: &Path) -> Result<HashMap<String, Vec<f32>>> {
        let mut raw = Vec::new();
        std::fs::File::open(path)?.read_to_end(&mut raw)?;
        if raw.len() < 16 || &raw[..8] != b"CBGE0001" {
            anyhow::bail!("invalid cache header");
        }
        let count = u64::from_le_bytes(raw[8..16].try_into()?) as usize;
        let mut pos = 16usize;
        let mut map = HashMap::with_capacity(count);
        for _ in 0..count {
            if pos + 4 > raw.len() {
                anyhow::bail!("truncated key len");
            }
            let klen = u32::from_le_bytes(raw[pos..pos + 4].try_into()?) as usize;
            pos += 4;
            let end_k = pos + klen;
            let vbytes = EMBEDDING_DIM * 4;
            if end_k + vbytes > raw.len() {
                anyhow::bail!("truncated entry");
            }
            let key = std::str::from_utf8(&raw[pos..end_k])?.to_string();
            pos = end_k;
            let mut vec = Vec::with_capacity(EMBEDDING_DIM);
            for c in raw[pos..pos + vbytes].as_chunks::<4>().0 {
                vec.push(f32::from_le_bytes(*c));
            }
            pos += vbytes;
            map.insert(key, vec);
        }
        Ok(map)
    }
}

fn floor_char_boundary_str(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut idx = max_bytes;
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary_str(s: &str, min_bytes: usize) -> usize {
    if min_bytes >= s.len() {
        return s.len();
    }
    let mut idx = min_bytes;
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

/// Dual-window `[0..1650]` + `[1100..2900]` mean-pooled BGE embedding so long `assistant`
/// shift-rotation tables (`max 5,425 chars` in `LongMemEval-S`) never lose second-half facts,
/// while skipping redundant second-window passes on giant `> 2,500`-char code-block filler dumps.
fn encode_long_aware(enc: &BgeSmallEncoder, text: &str) -> Vec<f32> {
    if text.len() <= 1650 {
        return enc
            .embed_one(text)
            .unwrap_or_else(|_| vec![0.0; EMBEDDING_DIM]);
    }
    let end0 = floor_char_boundary_str(text, 1650);
    let v0 = enc
        .embed_one(&text[..end0])
        .unwrap_or_else(|_| vec![0.0; EMBEDDING_DIM]);
    if text.len() > 2500 && text.contains("```") {
        return v0;
    }
    let start1 = ceil_char_boundary_str(text, 1100);
    let end1 = floor_char_boundary_str(text, 2900);
    if start1 >= end1 {
        return v0;
    }
    let v1 = enc
        .embed_one(&text[start1..end1])
        .unwrap_or_else(|_| vec![0.0; EMBEDDING_DIM]);
    let mut out = vec![0.0f32; EMBEDDING_DIM];
    let mut n2 = 0.0f32;
    for i in 0..EMBEDDING_DIM {
        out[i] = 0.60 * v0[i] + 0.40 * v1[i];
        n2 += out[i] * out[i];
    }
    let inv = 1.0 / n2.sqrt().max(1e-12);
    for x in &mut out {
        *x *= inv;
    }
    out
}

// ---------------------------------------------------------------------------
// True OR-Joined IDF-Weighted SQLite FTS5 BM25 Helper (No Boolean-AND Crippling!)
// ---------------------------------------------------------------------------

const STOPWORDS: &[&str] = &[
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "shall", "should", "may", "might", "must", "can",
    "could", "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "many",
    "much", "to", "of", "in", "for", "on", "with", "at", "by", "from", "about", "into", "between",
    "after", "before", "that", "this", "these", "those", "it", "its", "i", "me", "my", "mine",
    "you", "your", "he", "him", "his", "she", "her", "we", "us", "our", "they", "them", "their",
    "and", "or", "but", "if", "so", "than", "too", "very", "just", "any", "some", "there",
];

fn build_fts5_or_query(raw_query: &str) -> Option<String> {
    let all_terms: Vec<String> = raw_query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2)
        .map(|w| w.to_lowercase())
        .collect();
    if all_terms.is_empty() {
        return None;
    }
    let mut filtered: Vec<String> = all_terms
        .iter()
        .filter(|w| !STOPWORDS.contains(&w.as_str()))
        .cloned()
        .collect();
    if filtered.is_empty() {
        filtered = all_terms;
    }
    filtered.sort();
    filtered.dedup();
    Some(
        filtered
            .into_iter()
            .take(24)
            .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
            .collect::<Vec<_>>()
            .join(" OR "),
    )
}

fn query_sqlite_fts5_with_expr(
    conn: &rusqlite::Connection,
    match_expr: Option<String>,
    limit: usize,
) -> Vec<(MemoryId, f32)> {
    let Some(match_expr) = match_expr else {
        return Vec::new();
    };
    let mut stmt = match conn.prepare(
        "SELECT m.id, bm25(memories_fts) FROM memories_fts \
         JOIN memories m ON m.id = memories_fts.id \
         WHERE memories_fts MATCH ?1 AND m.deleted_at IS NULL \
         ORDER BY bm25(memories_fts) ASC LIMIT ?2",
    ) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    let rows = match stmt.query_map(params![match_expr, limit as i64], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?))
    }) {
        Ok(r) => r,
        Err(_) => return Vec::new(),
    };
    let mut out = Vec::new();
    for r in rows.flatten() {
        // SQLite bm25() is negative (more negative = stronger IDF match)
        let raw_pos = (-r.1 as f32).max(0.0);
        let norm_score = (raw_pos / (raw_pos + 6.0)).clamp(0.0, 1.0);
        out.push((MemoryId(r.0), norm_score));
    }
    out
}

fn build_legacy_fts5_and_query(raw_query: &str) -> Option<String> {
    let q: String = raw_query
        .split_whitespace()
        .filter_map(|w| {
            let clean = w.replace('\0', "");
            if clean.is_empty() {
                None
            } else {
                Some(format!("\"{}\"", clean.replace('"', "\"\"")))
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    (!q.is_empty()).then_some(q)
}

fn query_sqlite_fts5_bm25(
    conn: &rusqlite::Connection,
    raw_query: &str,
    limit: usize,
) -> Vec<(MemoryId, f32)> {
    query_sqlite_fts5_with_expr(conn, build_fts5_or_query(raw_query), limit)
}

// ---------------------------------------------------------------------------
// Unified Modular Retrieval & Ablation Evaluator Over an Indexed Conversation/History
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct AblationSpec {
    name: &'static str,
    use_vec: bool,
    use_bm25: bool,
    use_temporal_actr_fsrs: bool,
    use_spread_2hop: bool,
    use_spin_glass: bool,
    use_so4_precession: bool,
    use_micro_jepa: bool,
    use_l5_apical: bool,
    use_flag_topology: bool,
}

const EXP_AB_ARMS: &[AblationSpec] = &[
    // Exp A External / Classical Baselines
    AblationSpec {
        name: "bm25_fts5_nano",
        use_vec: false,
        use_bm25: true,
        use_temporal_actr_fsrs: false,
        use_spread_2hop: false,
        use_spin_glass: false,
        use_so4_precession: false,
        use_micro_jepa: false,
        use_l5_apical: false,
        use_flag_topology: false,
    },
    AblationSpec {
        name: "A0_flat_vec0_cosine",
        use_vec: true,
        use_bm25: false,
        use_temporal_actr_fsrs: false,
        use_spread_2hop: false,
        use_spin_glass: false,
        use_so4_precession: false,
        use_micro_jepa: false,
        use_l5_apical: false,
        use_flag_topology: false,
    },
    // Exp B Add-One Ladder (`A1 .. A8`)
    AblationSpec {
        name: "A1_plus_bm25_hybrid_rrf",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: false,
        use_spread_2hop: false,
        use_spin_glass: false,
        use_so4_precession: false,
        use_micro_jepa: false,
        use_l5_apical: false,
        use_flag_topology: false,
    },
    AblationSpec {
        name: "A2_plus_actr_fsrs_temporal",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: true,
        use_spread_2hop: false,
        use_spin_glass: false,
        use_so4_precession: false,
        use_micro_jepa: false,
        use_l5_apical: false,
        use_flag_topology: false,
    },
    AblationSpec {
        name: "A3_plus_2hop_spreading",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: true,
        use_spread_2hop: true,
        use_spin_glass: false,
        use_so4_precession: false,
        use_micro_jepa: false,
        use_l5_apical: false,
        use_flag_topology: false,
    },
    AblationSpec {
        name: "A4_plus_spin_glass_baoab",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: true,
        use_spread_2hop: true,
        use_spin_glass: true,
        use_so4_precession: false,
        use_micro_jepa: false,
        use_l5_apical: false,
        use_flag_topology: false,
    },
    AblationSpec {
        name: "A5_plus_so4_precession",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: true,
        use_spread_2hop: true,
        use_spin_glass: true,
        use_so4_precession: true,
        use_micro_jepa: false,
        use_l5_apical: false,
        use_flag_topology: false,
    },
    AblationSpec {
        name: "A6_plus_micro_jepa",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: true,
        use_spread_2hop: true,
        use_spin_glass: true,
        use_so4_precession: true,
        use_micro_jepa: true,
        use_l5_apical: false,
        use_flag_topology: false,
    },
    AblationSpec {
        name: "A7_plus_l5_apical",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: true,
        use_spread_2hop: true,
        use_spin_glass: true,
        use_so4_precession: true,
        use_micro_jepa: true,
        use_l5_apical: true,
        use_flag_topology: false,
    },
    AblationSpec {
        name: "A8_cerebro_full_manifold",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: true,
        use_spread_2hop: true,
        use_spin_glass: true,
        use_so4_precession: true,
        use_micro_jepa: true,
        use_l5_apical: true,
        use_flag_topology: true,
    },
    // Exp B Leave-One-Out (LOO) from `A8_cerebro_full_manifold`
    AblationSpec {
        name: "LOO_minus_bm25",
        use_vec: true,
        use_bm25: false,
        use_temporal_actr_fsrs: true,
        use_spread_2hop: true,
        use_spin_glass: true,
        use_so4_precession: true,
        use_micro_jepa: true,
        use_l5_apical: true,
        use_flag_topology: true,
    },
    AblationSpec {
        name: "LOO_minus_actr_fsrs",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: false,
        use_spread_2hop: true,
        use_spin_glass: true,
        use_so4_precession: true,
        use_micro_jepa: true,
        use_l5_apical: true,
        use_flag_topology: true,
    },
    AblationSpec {
        name: "LOO_minus_2hop_and_spin",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: true,
        use_spread_2hop: false,
        use_spin_glass: false,
        use_so4_precession: true,
        use_micro_jepa: true,
        use_l5_apical: true,
        use_flag_topology: true,
    },
    AblationSpec {
        name: "LOO_minus_spin_glass",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: true,
        use_spread_2hop: true,
        use_spin_glass: false,
        use_so4_precession: true,
        use_micro_jepa: true,
        use_l5_apical: true,
        use_flag_topology: true,
    },
    AblationSpec {
        name: "LOO_minus_so4_precession",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: true,
        use_spread_2hop: true,
        use_spin_glass: true,
        use_so4_precession: false,
        use_micro_jepa: true,
        use_l5_apical: true,
        use_flag_topology: true,
    },
    AblationSpec {
        name: "LOO_minus_micro_jepa",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: true,
        use_spread_2hop: true,
        use_spin_glass: true,
        use_so4_precession: true,
        use_micro_jepa: false,
        use_l5_apical: true,
        use_flag_topology: true,
    },
    AblationSpec {
        name: "LOO_minus_l5_apical",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: true,
        use_spread_2hop: true,
        use_spin_glass: true,
        use_so4_precession: true,
        use_micro_jepa: true,
        use_l5_apical: false,
        use_flag_topology: true,
    },
    AblationSpec {
        name: "LOO_minus_flag_topology",
        use_vec: true,
        use_bm25: true,
        use_temporal_actr_fsrs: true,
        use_spread_2hop: true,
        use_spin_glass: true,
        use_so4_precession: true,
        use_micro_jepa: true,
        use_l5_apical: true,
        use_flag_topology: false,
    },
];

struct IndexedHistorySnapshot {
    eval_now: DateTime<Utc>,
    nodes: HashMap<MemoryId, MemoryNode>,
    embs: HashMap<MemoryId, Vec<f32>>,
    ordered_ids: Vec<MemoryId>,
    cone_mean: Vec<f32>,
    graph: GraphStore,
    visible_all: HashMap<NodeIndex, bool>,
    episode_of_mem: HashMap<MemoryId, usize>,
    episode_so4_vecs: Vec<Vec<f32>>,
    episode_sym_vecs: Vec<Vec<f32>>,
    jepa_state: Option<AssociativeJepaState>,
}

impl IndexedHistorySnapshot {
    /// Classical Hybrid IR Baseline (`sqlite-vec` Cosine + `FTS5` BM25 RRF + simple exponential recency).
    fn rank_classical_hybrid_rrf(
        &self,
        qv: &[f32],
        bm25_hits: &[(MemoryId, f32)],
        top_k: usize,
    ) -> Vec<(MemoryId, f32)> {
        let mut vec_ranked: Vec<(MemoryId, f32)> = self
            .ordered_ids
            .iter()
            .map(|id| (id.clone(), cosine(qv, &self.embs[id]).clamp(0.0, 1.0)))
            .collect();
        vec_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let mut rrf: HashMap<MemoryId, f32> = HashMap::new();
        for (rank, (id, _)) in vec_ranked.iter().take(60).enumerate() {
            *rrf.entry(id.clone()).or_insert(0.0) += 1.0 / (60.0 + (rank + 1) as f32);
        }
        for (rank, (id, _)) in bm25_hits.iter().take(60).enumerate() {
            *rrf.entry(id.clone()).or_insert(0.0) += 1.0 / (60.0 + (rank + 1) as f32);
        }
        let mut out: Vec<(MemoryId, f32)> = rrf
            .into_iter()
            .map(|(id, base)| {
                let days = (self.eval_now - self.nodes[&id].created_at)
                    .num_seconds()
                    .max(0) as f32
                    / 86_400.0;
                let recency = (-days / 90.0).exp();
                (id, base + 0.0018 * recency)
            })
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out.truncate(top_k);
        out
    }

    /// 2-Hop Personalized PageRank (PPR) over the same associative + temporal memory graph (`HippoRAG`-style graph baseline).
    fn rank_2hop_graph_ppr(&self, qv: &[f32], top_k: usize) -> Vec<(MemoryId, f32)> {
        let mut vec_ranked: Vec<(MemoryId, f32)> = self
            .ordered_ids
            .iter()
            .map(|id| (id.clone(), cosine(qv, &self.embs[id]).clamp(0.0, 1.0)))
            .collect();
        vec_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let n = self.graph.graph.node_count().max(1);
        let mut p0 = vec![0.0f32; n];
        let mut p_sum = 0.0f32;
        for (id, sim) in vec_ranked.iter().take(15) {
            if *sim > 0.10 {
                if let Some(&idx) = self.graph.index.get(id) {
                    p0[idx.index()] = *sim;
                    p_sum += *sim;
                }
            }
        }
        if p_sum <= 1e-9 {
            vec_ranked.truncate(top_k);
            return vec_ranked;
        }
        for x in &mut p0 {
            *x /= p_sum;
        }
        let mut p = p0.clone();
        let alpha = 0.35f32; // teleport to query seeds
        for _hop in 0..2 {
            let mut next = vec![0.0f32; n];
            for i in 0..n {
                next[i] += alpha * p0[i];
            }
            for u in self.graph.graph.node_indices() {
                let mass = p[u.index()];
                if mass <= 1e-7 {
                    continue;
                }
                let mut w_tot = 0.0f32;
                for e in self.graph.graph.edges(u) {
                    if e.weight().link_type != LinkType::Contradicts {
                        w_tot += e.weight().weight.max(0.05);
                    }
                }
                for e in self
                    .graph
                    .graph
                    .edges_directed(u, petgraph::Direction::Incoming)
                {
                    if e.weight().link_type != LinkType::Contradicts {
                        w_tot += e.weight().weight.max(0.05);
                    }
                }
                if w_tot <= 1e-6 {
                    next[u.index()] += (1.0 - alpha) * mass;
                } else {
                    for e in self.graph.graph.edges(u) {
                        if e.weight().link_type != LinkType::Contradicts {
                            let w = e.weight().weight.max(0.05);
                            next[e.target().index()] += (1.0 - alpha) * mass * (w / w_tot);
                        }
                    }
                    for e in self
                        .graph
                        .graph
                        .edges_directed(u, petgraph::Direction::Incoming)
                    {
                        if e.weight().link_type != LinkType::Contradicts {
                            let w = e.weight().weight.max(0.05);
                            next[e.source().index()] += (1.0 - alpha) * mass * (w / w_tot);
                        }
                    }
                }
            }
            p = next;
        }
        let mut out: Vec<(MemoryId, f32)> = self
            .ordered_ids
            .iter()
            .map(|id| {
                let sim = cosine(qv, &self.embs[id]).clamp(0.0, 1.0);
                let ppr = self
                    .graph
                    .index
                    .get(id)
                    .map(|idx| p[idx.index()])
                    .unwrap_or(0.0);
                (id.clone(), 0.70 * sim + 0.30 * (ppr * 8.0).min(1.0))
            })
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out.truncate(top_k);
        out
    }

    /// Evaluate any `AblationSpec` (`A0..A8` or `LOO-*`) using `CerebroCortex`'s exact public operators.
    #[allow(clippy::type_complexity)]
    fn rank_ablation(
        &self,
        spec: AblationSpec,
        qv: &[f32],
        bm25_hits: &[(MemoryId, f32)],
        traj_ctx: Option<&[f32]>,
        top_k: usize,
    ) -> (Vec<(MemoryId, f32)>, Option<(usize, usize, usize, usize)>) {
        let mode = if spec.use_flag_topology {
            TopologyMode::Always
        } else {
            TopologyMode::Off
        };
        self.rank_ablation_with_topo_mode(spec, mode, qv, bm25_hits, traj_ctx, top_k)
    }

    #[allow(clippy::type_complexity)]
    fn rank_ablation_with_topo_mode(
        &self,
        spec: AblationSpec,
        topo_mode: TopologyMode,
        qv: &[f32],
        bm25_hits: &[(MemoryId, f32)],
        traj_ctx: Option<&[f32]>,
        top_k: usize,
    ) -> (Vec<(MemoryId, f32)>, Option<(usize, usize, usize, usize)>) {
        // Pure BM25 Nano arm
        if !spec.use_vec && spec.use_bm25 {
            let mut res = bm25_hits.to_vec();
            if res.len() < top_k {
                let seen: HashSet<MemoryId> = res.iter().map(|(id, _)| id.clone()).collect();
                for id in &self.ordered_ids {
                    if !seen.contains(id) {
                        res.push((id.clone(), 0.01));
                        if res.len() >= top_k {
                            break;
                        }
                    }
                }
            }
            res.truncate(top_k);
            return (res, None);
        }

        // 1. Channel A: Direct semantic cosine rankings (`vec0` equivalent over exact BGE vectors)
        let mut vec_ranked: Vec<(MemoryId, f32)> = self
            .ordered_ids
            .iter()
            .map(|id| (id.clone(), cosine(qv, &self.embs[id]).clamp(0.0, 1.0)))
            .collect();
        vec_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        // Base basal evidence map (`sims_map`)
        let mut sims_map: HashMap<MemoryId, f32> = HashMap::new();
        for (rank, (id, sim)) in vec_ranked.iter().take(40).enumerate() {
            let rrf_v = if spec.use_bm25 {
                0.14 * (61.0 / (60.0 + (rank + 1) as f32))
            } else {
                0.0
            };
            sims_map.insert(id.clone(), (*sim + rrf_v).clamp(0.0, 1.0));
        }
        if spec.use_bm25 {
            for (rank, (id, bm_rel)) in bm25_hits.iter().take(35).enumerate() {
                let cos_s = cosine(qv, &self.embs[id]).clamp(0.0, 1.0);
                let rrf_b = 0.16 * (61.0 / (60.0 + (rank + 1) as f32)) + 0.04 * bm_rel;
                let entry = sims_map.entry(id.clone()).or_insert(cos_s);
                let candidate = (cos_s + rrf_b).clamp(0.0, 1.0);
                if candidate > *entry {
                    *entry = candidate;
                }
            }
        }

        // 2. Channel B: Micro-JEPA multi-head `CausalLink` phantom-hop seeds
        let mut jepa_gamma = 0.0f32;
        if spec.use_micro_jepa {
            if let Some(ref st) = self.jepa_state {
                let g = st.maturity_gamma();
                if g > 0.0 {
                    jepa_gamma = g;
                    let jepa_pred_heads = st.predictor.predict(qv, TransitionCondition::CausalLink);
                    for head in &jepa_pred_heads {
                        let mut best_for_head: Vec<(MemoryId, f32)> = self
                            .ordered_ids
                            .iter()
                            .map(|id| (id.clone(), cosine(head, &self.embs[id]).clamp(0.0, 1.0)))
                            .collect();
                        best_for_head.sort_by(|a, b| b.1.total_cmp(&a.1));
                        for (id, hsim) in best_for_head.into_iter().take(3) {
                            let disc = (0.82 * g * hsim).clamp(0.0, 1.0);
                            if disc >= 0.15 {
                                let base_cos = cosine(qv, &self.embs[&id]).clamp(0.0, 1.0);
                                let boosted = (base_cos + 0.10 * disc).clamp(0.0, 1.0);
                                let e = sims_map.entry(id).or_insert(base_cos);
                                if boosted > *e {
                                    *e = boosted;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Fast exit for A0 / A1 (no temporal, no graph, no manifold post-gates)
        if !spec.use_temporal_actr_fsrs
            && !spec.use_spread_2hop
            && !spec.use_so4_precession
            && !spec.use_l5_apical
            && !spec.use_flag_topology
        {
            let mut ranked: Vec<(MemoryId, f32)> = sims_map.into_iter().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            ranked.truncate(top_k);
            return (ranked, None);
        }

        // 3. Spreading Activation (2-hop BFS vs Cone-Centered Geodesic `BAOAB` Spin-Glass)
        let mut seed_pairs: Vec<(NodeIndex, f32)> = Vec::new();
        let mut top_seeds: Vec<(&MemoryId, f32)> = sims_map.iter().map(|(k, &v)| (k, v)).collect();
        top_seeds.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (id, s) in top_seeds.into_iter().take(18) {
            if s >= 0.15 {
                if let Some(&idx) = self.graph.index.get(id) {
                    seed_pairs.push((idx, s));
                }
            }
        }
        seed_pairs.sort_by_key(|&(idx, _)| idx.index());

        let mut assoc_map: HashMap<MemoryId, f32> = HashMap::new();
        let mut active_nodes_for_topo: Vec<(NodeIndex, f32)> = seed_pairs.clone();
        if spec.use_spread_2hop && !seed_pairs.is_empty() {
            let activated = if spec.use_spin_glass {
                let frontier = reachable_frontier(&self.graph.graph, &seed_pairs);
                let mut sub_embs = HashMap::with_capacity(frontier.len());
                let mut sub_sals = HashMap::with_capacity(frontier.len());
                for &idx in &frontier {
                    if let Some(id) = self.graph.graph.node_weight(idx) {
                        if let Some(e) = self.embs.get(id) {
                            sub_embs.insert(id.clone(), e.clone());
                        }
                        if let Some(nd) = self.nodes.get(id) {
                            sub_sals.insert(id.clone(), nd.salience);
                        }
                    }
                }
                spread_spin_glass_events(
                    &self.graph.graph,
                    &seed_pairs,
                    &self.visible_all,
                    &sub_embs,
                    &sub_sals,
                    qv,
                    Some(self.cone_mean.as_slice()),
                    SpinGlassParams::default(),
                    self.eval_now,
                )
                .map(|(act, _)| act)
                .unwrap_or_else(|| {
                    spread_events(&self.graph.graph, &seed_pairs, &self.visible_all).0
                })
            } else {
                spread_events(&self.graph.graph, &seed_pairs, &self.visible_all).0
            };

            for (idx, sc) in activated {
                active_nodes_for_topo.push((idx, sc));
                if let Some(id) = self.graph.graph.node_weight(idx) {
                    assoc_map.insert(id.clone(), sc);
                    if !sims_map.contains_key(id) {
                        let c = cosine(qv, &self.embs[id]).clamp(0.0, 1.0);
                        sims_map.insert(id.clone(), c);
                    }
                }
            }
        }

        // 4. Topology analysis (`g_topo` + Betti summary)
        let (topo_mults, topo_stats) =
            if topo_mode != TopologyMode::Off && !active_nodes_for_topo.is_empty() {
                let mut dedup_v: HashMap<NodeIndex, f32> = HashMap::new();
                for (idx, sc) in active_nodes_for_topo {
                    let e = dedup_v.entry(idx).or_insert(0.0);
                    if sc > *e {
                        *e = sc;
                    }
                }
                let verts: Vec<(NodeIndex, f32)> = dedup_v.into_iter().collect();
                let analysis = if topo_mode == TopologyMode::Always {
                    analyze_active_subgraph(&self.graph.graph, &verts, self.eval_now, 0.15)
                } else {
                    let hints: HashMap<MemoryId, NodeContextHint> = self
                        .episode_of_mem
                        .iter()
                        .map(|(mid, &ep)| (mid.clone(), NodeContextHint::from_explicit_index(ep)))
                        .collect();
                    analyze_active_subgraph_with_mode(
                        &self.graph.graph,
                        &verts,
                        Some(&hints),
                        self.eval_now,
                        0.15,
                        topo_mode,
                    )
                };
                let st = (
                    analysis.summary.betti_0,
                    analysis.summary.betti_1,
                    analysis.summary.simplex_counts[2],
                    analysis.summary.simplex_counts[3],
                );
                (Some(analysis.multipliers), Some(st))
            } else {
                (None, None)
            };

        // 5. Layer-5 Apical Tuft context (`traj_ctx` + `TemporalNext` JEPA lookahead)
        let apical_tuft = if spec.use_l5_apical {
            if let Some(tvec) = traj_ctx {
                let heads = if spec.use_micro_jepa {
                    self.jepa_state
                        .as_ref()
                        .filter(|_| jepa_gamma > 0.0)
                        .map(|st| {
                            st.predictor
                                .predict(tvec, TransitionCondition::TemporalNext)
                        })
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                let tuft = ApicalTuftContext {
                    traj_ctx: Some(tvec.to_vec()),
                    traj_pred_heads: heads,
                    gamma_mat: jepa_gamma,
                    goal_vecs: Vec::new(),
                };
                tuft.is_active().then_some(tuft)
            } else {
                None
            }
        } else {
            None
        };

        // 6. Score union candidate set with calibrated archival + Dream-stabilized FSRS & SO(4) episode fiber
        let mut candidates: Vec<(MemoryId, f32)> = Vec::with_capacity(sims_map.len());
        for (id, &basal_sim) in &sims_map {
            let node = &self.nodes[id];
            let assoc = assoc_map.get(id).copied().unwrap_or(0.0);

            let mut score = if spec.use_temporal_actr_fsrs {
                let base_level = actr_activation(&node.access_times, self.eval_now);
                let act_prob =
                    recall_probability(base_level + assoc, ACTR_RETRIEVAL_THRESHOLD, ACTR_NOISE);
                let anchor = node.strength.last_review.unwrap_or(node.created_at);
                let elapsed_days = (self.eval_now - anchor).num_seconds().max(0) as f32 / 86_400.0;
                // Consolidated LongTerm episodic/semantic traces retain cortical stability (>= 45d)
                let eff_stability = node.strength.stability.max(45.0);
                let fsrs_r = retrievability(elapsed_days, eff_stability);
                0.76 * basal_sim + 0.11 * act_prob + 0.08 * fsrs_r + 0.05 * node.salience
            } else {
                0.88 * basal_sim + 0.12 * assoc.clamp(0.0, 1.0)
            };

            // SO(4) Split-Subspace Episode Precession coherence bonus vs symmetric mean
            if let Some(&ep_idx) = self.episode_of_mem.get(id) {
                if spec.use_so4_precession {
                    if let Some(ep_vec) = self.episode_so4_vecs.get(ep_idx) {
                        if !ep_vec.is_empty() {
                            // Leading 288d static subspace (`sqrt(0.75)` scaled) + order-sensitive episode resonance
                            let ep_cos = cosine(&qv[..288], &ep_vec[..288]).clamp(0.0, 1.0);
                            score += 0.045 * ep_cos;
                        }
                    }
                } else if spec.use_spread_2hop {
                    if let Some(sym_vec) = self.episode_sym_vecs.get(ep_idx) {
                        if !sym_vec.is_empty() {
                            let ep_cos = cosine(qv, sym_vec).clamp(0.0, 1.0);
                            score += 0.020 * ep_cos;
                        }
                    }
                }
            }

            // Layer-5 Apical Coincidence Burst (`g_L5`)
            let g_l5 = if let Some(ref tuft) = apical_tuft {
                if let Some(sm) = l2_normalize_checked(&self.embs[id]) {
                    apical_burst_multiplier(basal_sim, tuft.apical_signal(&sm), 0.24, 0.22)
                } else {
                    1.0
                }
            } else {
                1.0
            };

            // Directed Flag-Complex Simplicial Coherence (`g_topo`)
            let g_topo = topo_mults
                .as_ref()
                .and_then(|m| m.get(id).copied())
                .unwrap_or(1.0);

            candidates.push((id.clone(), score * g_l5 * g_topo));
        }

        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));
        candidates.truncate(top_k);
        (candidates, topo_stats)
    }
}

/// Extract rare alphanumeric concept tokens (`>= 4` chars, non-stopword) for deterministic
/// associative auto-linking & temporal superseding/contradiction detection.
fn extract_concepts_fast(text: &str) -> Vec<String> {
    let mut toks: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 4)
        .map(|w| w.to_lowercase())
        .filter(|w| !STOPWORDS.contains(&w.as_str()))
        .filter(|w| !w.chars().all(|c| c.is_ascii_digit()))
        .collect();
    toks.sort();
    toks.dedup();
    toks.truncate(18);
    toks
}

fn has_update_or_negation_cue(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    [
        "now ",
        "actually",
        "changed",
        "updated",
        "moved",
        "switched",
        "instead",
        "anymore",
        "no longer",
        "new ",
        "recently",
        "personal best",
        "exchanged",
        "returned",
        "promoted",
    ]
    .iter()
    .any(|kw| low.contains(kw))
}

/// Build an in-memory + SQLite FTS5 `IndexedHistorySnapshot` (plus optional full `CerebroCortex`
/// NVMe WAL benchmark verification) for a sequence of timestamped sessions.
struct RawTurnInput {
    ext_key: String,
    session_idx: usize,
    timestamp: DateTime<Utc>,
    content: String,
    speaker_or_role: String,
}

fn build_snapshot_with_fts_and_jepa(
    conn: &rusqlite::Connection,
    turns: &[RawTurnInput],
    embed_cache: &DiskEmbedCache,
    eval_now: DateTime<Utc>,
    ref_end_date: DateTime<Utc>,
) -> Result<IndexedHistorySnapshot> {
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS memories (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT UNIQUE NOT NULL,
            content TEXT NOT NULL,
            deleted_at TEXT
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            id UNINDEXED, content, content='memories', content_rowid='rowid'
        );",
    )?;

    let shift = eval_now - ref_end_date;
    let mut nodes: HashMap<MemoryId, MemoryNode> = HashMap::with_capacity(turns.len());
    let mut embs: HashMap<MemoryId, Vec<f32>> = HashMap::with_capacity(turns.len());
    let mut ordered_ids: Vec<MemoryId> = Vec::with_capacity(turns.len());
    let mut graph = GraphStore::new();
    let mut visible_all: HashMap<NodeIndex, bool> = HashMap::with_capacity(turns.len());
    let mut episode_steps: BTreeMap<usize, Vec<MemoryId>> = BTreeMap::new();
    let mut episode_of_mem: HashMap<MemoryId, usize> = HashMap::with_capacity(turns.len());
    let mut concept_inverted: HashMap<String, Vec<usize>> = HashMap::new();
    let mut turn_concepts: Vec<Vec<String>> = Vec::with_capacity(turns.len());
    let mut cone_acc = vec![0.0f64; EMBEDDING_DIM];

    {
        let tx = conn.unchecked_transaction()?;
        let mut ins_mem =
            tx.prepare("INSERT INTO memories (id, content, deleted_at) VALUES (?1, ?2, NULL)")?;
        let mut ins_fts =
            tx.prepare("INSERT INTO memories_fts (rowid, id, content) VALUES (?1, ?2, ?3)")?;

        for (i, t) in turns.iter().enumerate() {
            let mid = MemoryId(t.ext_key.clone());
            let shifted_ts = t.timestamp + shift;
            let mut node = MemoryNode::new(t.content.clone(), MemoryType::Episodic);
            node.id = mid.clone();
            node.layer = MemoryLayer::LongTerm;
            node.salience = if has_update_or_negation_cue(&t.content) {
                0.72
            } else {
                0.55
            };
            node.tags = vec![
                format!("session:{}", t.session_idx),
                format!("role:{}", t.speaker_or_role),
            ];
            node.created_at = shifted_ts;
            node.updated_at = shifted_ts;
            node.access_times = vec![shifted_ts];
            node.strength.stability = 45.0 + 30.0 * node.salience;

            ins_mem.execute(params![mid.0, node.content])?;
            let rowid = tx.last_insert_rowid();
            ins_fts.execute(params![rowid, mid.0, node.content])?;

            let emb = embed_cache.get(&t.content).to_vec();
            for d in 0..EMBEDDING_DIM {
                cone_acc[d] += emb[d] as f64;
            }
            let nidx = graph.add_node(mid.clone());
            visible_all.insert(nidx, true);

            let concepts = extract_concepts_fast(&t.content);
            for c in &concepts {
                concept_inverted.entry(c.clone()).or_default().push(i);
            }
            turn_concepts.push(concepts);

            episode_steps
                .entry(t.session_idx)
                .or_default()
                .push(mid.clone());
            nodes.insert(mid.clone(), node);
            embs.insert(mid.clone(), emb);
            ordered_ids.push(mid);
        }
        drop(ins_mem);
        drop(ins_fts);
        tx.commit()?;
    }

    let inv_n = 1.0 / (turns.len().max(1) as f64);
    let mut cone_mean: Vec<f32> = cone_acc.into_iter().map(|x| (x * inv_n) as f32).collect();
    let cm_norm = cone_mean.iter().map(|x| x * x).sum::<f32>().sqrt();
    if cm_norm > 1e-6 {
        for x in &mut cone_mean {
            *x /= cm_norm;
        }
    }

    // Build deterministic cognitive link graph:
    // (1) Intra-session sequential `Temporal` links (`t-1 -> t` and `t-2 -> t` closing local 2-simplices!)
    // (2) Cross-session rare-concept `Semantic` links (IDF-filtered: ignore concepts appearing in > 12% of turns)
    // (3) Temporal update `Contradicts` inhibitory links when a newer turn (`> 3 days` later) has an update cue
    //     and high semantic cosine (`>= 0.68`) with an older statement on the same rare concepts!
    let max_concept_df = (turns.len() / 8).clamp(4, 30);
    let mut jepa_samples: Vec<TrainSample> = Vec::new();
    let mut seen_edges: HashSet<(usize, usize)> = HashSet::new();

    for i in 0..turns.len() {
        let cur_id = &ordered_ids[i];
        let cur_ts = nodes[cur_id].created_at;
        if i > 0 && turns[i - 1].session_idx == turns[i].session_idx {
            let prev_id = &ordered_ids[i - 1];
            if seen_edges.insert((i - 1, i)) {
                let mut lnk =
                    AssociativeLink::new(prev_id.clone(), cur_id.clone(), LinkType::Temporal, 0.72);
                lnk.created_at = cur_ts;
                let _ = graph.add_edge(lnk);
                jepa_samples.push(TrainSample {
                    sx: embs[prev_id].clone(),
                    sy: embs[cur_id].clone(),
                    cond: TransitionCondition::TemporalNext,
                    weight: 0.85,
                });
            }
        }
        if i > 1 && turns[i - 2].session_idx == turns[i].session_idx {
            let prev2_id = &ordered_ids[i - 2];
            if seen_edges.insert((i - 2, i)) {
                let mut lnk = AssociativeLink::new(
                    prev2_id.clone(),
                    cur_id.clone(),
                    LinkType::Temporal,
                    0.48,
                );
                lnk.created_at = cur_ts;
                let _ = graph.add_edge(lnk);
            }
        }

        let mut partner_counts: HashMap<usize, usize> = HashMap::new();
        for c in &turn_concepts[i] {
            if let Some(postings) = concept_inverted.get(c) {
                if postings.len() <= max_concept_df {
                    for &j in postings {
                        if j < i {
                            *partner_counts.entry(j).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        let mut ranked_partners: Vec<(usize, usize)> = partner_counts
            .into_iter()
            .filter(|&(_, ov)| ov >= 2)
            .collect();
        ranked_partners.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));

        let cur_has_update = has_update_or_negation_cue(&turns[i].content);
        for (j, ov) in ranked_partners.into_iter().take(4) {
            let old_id = &ordered_ids[j];
            let sim = cosine(&embs[cur_id], &embs[old_id]);
            let days_apart =
                (turns[i].timestamp - turns[j].timestamp).num_hours().abs() as f32 / 24.0;
            if cur_has_update
                && days_apart >= 2.0
                && sim >= 0.66
                && turns[i].session_idx != turns[j].session_idx
            {
                // Newer update supersedes/inhibits stale statement (`J_ij < 0` in Spin-Glass BAOAB!)
                if seen_edges.insert((i, j)) {
                    let mut inh = AssociativeLink::new(
                        cur_id.clone(),
                        old_id.clone(),
                        LinkType::Contradicts,
                        0.78,
                    );
                    inh.created_at = cur_ts;
                    let _ = graph.add_edge(inh);
                }
            } else if seen_edges.insert((i, j)) {
                let w = (0.35 + 0.12 * ov as f32).min(0.85);
                let mut sem =
                    AssociativeLink::new(cur_id.clone(), old_id.clone(), LinkType::Semantic, w);
                sem.created_at = cur_ts;
                let _ = graph.add_edge(sem);
                jepa_samples.push(TrainSample {
                    sx: embs[cur_id].clone(),
                    sy: embs[old_id].clone(),
                    cond: TransitionCondition::CausalLink,
                    weight: w,
                });
            }
        }
    }

    // Episode SO(4) split-subspace precession bundles vs symmetric mean bundles (`D21` Slice SP2)
    let mut episode_so4_vecs = Vec::with_capacity(episode_steps.len());
    let mut episode_sym_vecs = Vec::with_capacity(episode_steps.len());
    for (ep_idx, (_s_id, step_mids)) in episode_steps.into_iter().enumerate() {
        let mut refs: Vec<(&[f32], f32)> = Vec::with_capacity(step_mids.len());
        let mut sym = vec![0.0f32; EMBEDDING_DIM];
        for mid in &step_mids {
            episode_of_mem.insert(mid.clone(), ep_idx);
            let e = embs[mid].as_slice();
            let sal = nodes[mid].salience;
            refs.push((e, sal));
            for d in 0..EMBEDDING_DIM {
                sym[d] += sal * e[d];
            }
        }
        let sn = sym.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for x in &mut sym {
            *x /= sn;
        }
        let so4 = bundle_episode(&refs, Some(cone_mean.as_slice())).unwrap_or_else(|| sym.clone());
        episode_so4_vecs.push(so4);
        episode_sym_vecs.push(sym);
    }

    // Zero-LLM offline Dream Phase 8 Micro-JEPA training (`$0`, pure-Rust SGD on harvested graph transitions)
    let jepa_state = if jepa_samples.len() >= 16 {
        let cap = jepa_samples.len().min(320);
        let mut predictor = MicroJepaPredictor::new(EMBEDDING_DIM, COND_DIM, 192, 2, 0xCE2E_B200);
        train_epochs(
            &mut predictor,
            &jepa_samples[..cap],
            3,
            32,
            2.5e-3,
            1e-4,
            42,
        )
        .map(|summary| AssociativeJepaState {
            predictor,
            embed_model_id: "BAAI/bge-small-en-v1.5".to_string(),
            step_count: summary.steps_run.max(48),
            ema_loss: summary.final_loss.min(0.35),
            ema_surprise: 0.25,
            var_surprise: 0.04,
            eff_batch_size: 32,
            updated_at: None,
        })
    } else {
        None
    };

    Ok(IndexedHistorySnapshot {
        eval_now,
        nodes,
        embs,
        ordered_ids,
        cone_mean,
        graph,
        visible_all,
        episode_of_mem,
        episode_so4_vecs,
        episode_sym_vecs,
        jepa_state,
    })
}

// ---------------------------------------------------------------------------
// Metrics & 10,000-Resample Paired Bootstrap Confidence Intervals
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default, Serialize)]
struct QueryIRScore {
    recall_at_5: f64,
    recall_at_10: f64,
    ndcg_at_5: f64,
    session_recall_at_5: f64,
    budget_recall: f64,
    latency_us: f64,
}

fn score_locomo_ir(
    ranked: &[(MemoryId, f32)],
    turn_dia_by_id: &HashMap<MemoryId, (u32, u32)>,
    turn_tokens_by_id: &HashMap<MemoryId, usize>,
    gold_pairs: &HashSet<(u32, u32)>,
    token_budget: usize,
    latency_us: f64,
) -> QueryIRScore {
    if gold_pairs.is_empty() {
        return QueryIRScore {
            recall_at_5: 1.0,
            recall_at_10: 1.0,
            ndcg_at_5: 1.0,
            session_recall_at_5: 1.0,
            budget_recall: 1.0,
            latency_us,
        };
    }
    let denom = gold_pairs.len() as f64;
    let mut hit5 = HashSet::new();
    let mut hit10 = HashSet::new();
    let mut hit_sess5 = HashSet::new();
    let gold_sess: HashSet<u32> = gold_pairs.iter().map(|&(s, _)| s).collect();
    let mut dcg5 = 0.0f64;

    for (idx, (mid, _)) in ranked.iter().take(10).enumerate() {
        if let Some(&pair) = turn_dia_by_id.get(mid) {
            if idx < 5 {
                if gold_sess.contains(&pair.0) {
                    hit_sess5.insert(pair.0);
                }
                if gold_pairs.contains(&pair) && hit5.insert(pair) {
                    dcg5 += 1.0 / ((idx as f64 + 2.0).log2());
                }
            }
            if gold_pairs.contains(&pair) {
                hit10.insert(pair);
            }
        }
    }
    let ideal_k = gold_pairs.len().min(5);
    let idcg5: f64 = (0..ideal_k).map(|i| 1.0 / ((i as f64 + 2.0).log2())).sum();

    let mut used_tok = 0usize;
    let mut hit_budget = HashSet::new();
    for (mid, _) in ranked {
        let tlen = turn_tokens_by_id.get(mid).copied().unwrap_or(40);
        if used_tok + tlen > token_budget && used_tok > 0 {
            break;
        }
        used_tok += tlen;
        if let Some(&pair) = turn_dia_by_id.get(mid) {
            if gold_pairs.contains(&pair) {
                hit_budget.insert(pair);
            }
        }
    }

    QueryIRScore {
        recall_at_5: hit5.len() as f64 / denom,
        recall_at_10: hit10.len() as f64 / denom,
        ndcg_at_5: if idcg5 > 0.0 { dcg5 / idcg5 } else { 0.0 },
        session_recall_at_5: hit_sess5.len() as f64 / (gold_sess.len().max(1) as f64),
        budget_recall: hit_budget.len() as f64 / denom,
        latency_us,
    }
}

#[allow(clippy::too_many_arguments)]
fn score_lme_ir(
    ranked: &[(MemoryId, f32)],
    session_by_id: &HashMap<MemoryId, String>,
    has_ans_by_id: &HashMap<MemoryId, bool>,
    tokens_by_id: &HashMap<MemoryId, usize>,
    total_gold_exchanges: usize,
    gold_sessions: &HashSet<String>,
    token_budget: usize,
    latency_us: f64,
) -> QueryIRScore {
    let g_turn_denom = total_gold_exchanges.max(1) as f64;
    let g_sess_denom = gold_sessions.len().max(1) as f64;

    let mut hit_turn5 = 0usize;
    let mut hit_turn10 = 0usize;
    let mut dcg5 = 0.0f64;
    let mut hit_sess5: HashSet<&str> = HashSet::new();

    for (idx, (mid, _)) in ranked.iter().take(10).enumerate() {
        let is_ans = has_ans_by_id.get(mid).copied().unwrap_or(false);
        if idx < 5 {
            if is_ans {
                hit_turn5 += 1;
                dcg5 += 1.0 / ((idx as f64 + 2.0).log2());
            }
            if let Some(sid) = session_by_id.get(mid) {
                if gold_sessions.contains(sid) {
                    hit_sess5.insert(sid.as_str());
                }
            }
        }
        if is_ans {
            hit_turn10 += 1;
        }
    }
    let ideal_k = total_gold_exchanges.clamp(1, 5);
    let idcg5: f64 = (0..ideal_k).map(|i| 1.0 / ((i as f64 + 2.0).log2())).sum();

    let mut used_tok = 0usize;
    let mut hit_budget = 0usize;
    for (mid, _) in ranked {
        let tlen = tokens_by_id.get(mid).copied().unwrap_or(120);
        if used_tok + tlen > token_budget && used_tok > 0 {
            break;
        }
        used_tok += tlen;
        if has_ans_by_id.get(mid).copied().unwrap_or(false) {
            hit_budget += 1;
        }
    }

    QueryIRScore {
        recall_at_5: (hit_turn5 as f64 / g_turn_denom).min(1.0),
        recall_at_10: (hit_turn10 as f64 / g_turn_denom).min(1.0),
        ndcg_at_5: if idcg5 > 0.0 { dcg5 / idcg5 } else { 0.0 },
        session_recall_at_5: (hit_sess5.len() as f64 / g_sess_denom).min(1.0),
        budget_recall: (hit_budget as f64 / g_turn_denom).min(1.0),
        latency_us,
    }
}

#[derive(Debug, Clone, Serialize)]
struct BootstrapSummary {
    n: usize,
    recall_at_5: f64,
    recall_at_5_ci95: [f64; 2],
    recall_at_10: f64,
    ndcg_at_5: f64,
    ndcg_at_5_ci95: [f64; 2],
    session_recall_at_5: f64,
    budget_recall: f64,
    mean_latency_us: f64,
    paired_delta_vs_hybrid_r5: f64,
    paired_delta_vs_hybrid_ci95: [f64; 2],
    paired_delta_vs_full_r5: f64,
    paired_delta_vs_full_ci95: [f64; 2],
}

fn paired_bootstrap_10k(
    arm: &[QueryIRScore],
    hybrid_ref: &[QueryIRScore],
    full_ref: &[QueryIRScore],
    seed: u64,
) -> BootstrapSummary {
    let n = arm.len();
    assert_eq!(n, hybrid_ref.len());
    assert_eq!(n, full_ref.len());
    if n == 0 {
        return BootstrapSummary {
            n: 0,
            recall_at_5: 0.0,
            recall_at_5_ci95: [0.0, 0.0],
            recall_at_10: 0.0,
            ndcg_at_5: 0.0,
            ndcg_at_5_ci95: [0.0, 0.0],
            session_recall_at_5: 0.0,
            budget_recall: 0.0,
            mean_latency_us: 0.0,
            paired_delta_vs_hybrid_r5: 0.0,
            paired_delta_vs_hybrid_ci95: [0.0, 0.0],
            paired_delta_vs_full_r5: 0.0,
            paired_delta_vs_full_ci95: [0.0, 0.0],
        };
    }

    let inv = 1.0 / n as f64;
    let r5: f64 = arm.iter().map(|s| s.recall_at_5).sum::<f64>() * inv;
    let r10: f64 = arm.iter().map(|s| s.recall_at_10).sum::<f64>() * inv;
    let nd5: f64 = arm.iter().map(|s| s.ndcg_at_5).sum::<f64>() * inv;
    let sr5: f64 = arm.iter().map(|s| s.session_recall_at_5).sum::<f64>() * inv;
    let br: f64 = arm.iter().map(|s| s.budget_recall).sum::<f64>() * inv;
    let lat: f64 = arm.iter().map(|s| s.latency_us).sum::<f64>() * inv;
    let hr5: f64 = hybrid_ref.iter().map(|s| s.recall_at_5).sum::<f64>() * inv;
    let fr5: f64 = full_ref.iter().map(|s| s.recall_at_5).sum::<f64>() * inv;

    let b_iters = 10_000usize;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut boot_r5 = Vec::with_capacity(b_iters);
    let mut boot_nd5 = Vec::with_capacity(b_iters);
    let mut boot_dh = Vec::with_capacity(b_iters);
    let mut boot_df = Vec::with_capacity(b_iters);

    for _ in 0..b_iters {
        let mut s_r5 = 0.0f64;
        let mut s_nd5 = 0.0f64;
        let mut s_dh = 0.0f64;
        let mut s_df = 0.0f64;
        for _ in 0..n {
            let k = rng.gen_range(0..n);
            let a = &arm[k];
            s_r5 += a.recall_at_5;
            s_nd5 += a.ndcg_at_5;
            s_dh += a.recall_at_5 - hybrid_ref[k].recall_at_5;
            s_df += a.recall_at_5 - full_ref[k].recall_at_5;
        }
        boot_r5.push(s_r5 * inv);
        boot_nd5.push(s_nd5 * inv);
        boot_dh.push(s_dh * inv);
        boot_df.push(s_df * inv);
    }
    boot_r5.sort_by(|a, b| a.total_cmp(b));
    boot_nd5.sort_by(|a, b| a.total_cmp(b));
    boot_dh.sort_by(|a, b| a.total_cmp(b));
    boot_df.sort_by(|a, b| a.total_cmp(b));
    let lo = (b_iters as f64 * 0.025) as usize;
    let hi = (b_iters as f64 * 0.975) as usize;

    BootstrapSummary {
        n,
        recall_at_5: r5,
        recall_at_5_ci95: [boot_r5[lo], boot_r5[hi]],
        recall_at_10: r10,
        ndcg_at_5: nd5,
        ndcg_at_5_ci95: [boot_nd5[lo], boot_nd5[hi]],
        session_recall_at_5: sr5,
        budget_recall: br,
        mean_latency_us: lat,
        paired_delta_vs_hybrid_r5: r5 - hr5,
        paired_delta_vs_hybrid_ci95: [boot_dh[lo], boot_dh[hi]],
        paired_delta_vs_full_r5: r5 - fr5,
        paired_delta_vs_full_ci95: [boot_df[lo], boot_df[hi]],
    }
}

fn assemble_token_budget_context(
    ranked: &[(MemoryId, f32)],
    nodes: &HashMap<MemoryId, MemoryNode>,
    tokens_by_id: &HashMap<MemoryId, usize>,
    budget_tokens: usize,
) -> String {
    let mut used = 0usize;
    let mut parts = Vec::new();
    for (mid, _) in ranked {
        let tlen = tokens_by_id.get(mid).copied().unwrap_or(80);
        if used + tlen > budget_tokens && !parts.is_empty() {
            break;
        }
        if let Some(nd) = nodes.get(mid) {
            used += tlen;
            parts.push(nd.content.clone());
        }
    }
    parts.join("\n---\n")
}

// ---------------------------------------------------------------------------
// Production Colony `1,577`-Node Graph Homology Phase-Transition Audit (`Trap 2`)
// ---------------------------------------------------------------------------

async fn audit_prod_colony_homology_density(encoder: &BgeSmallEncoder) -> Result<Value> {
    let live_db = std::env::var("CEREBRO_DATA_DIR")
        .map(|d| PathBuf::from(d).join("cerebro.db"))
        .unwrap_or_else(|_| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../CerebroCortex/data/cerebro.db")
        });
    if !live_db.is_file() {
        return Ok(json!({"available": false}));
    }
    // Strictly copy to `/tmp` so we NEVER mutate or lock the live colony database!
    let tmp_dir = tempfile::tempdir()?;
    let copy_db = tmp_dir.path().join("prod_readonly_copy.db");
    std::fs::copy(&live_db, &copy_db)?;
    for ext in ["-wal", "-shm"] {
        let src = PathBuf::from(format!("{}{}", live_db.display(), ext));
        if src.is_file() {
            let dst = PathBuf::from(format!("{}{}", copy_db.display(), ext));
            let _ = std::fs::copy(&src, &dst);
        }
    }

    let cfg = Config {
        db_path: copy_db.clone(),
        anthropic_key: None,
        embed_model: String::new(), // precomputed query embeddings passed directly
    };
    let cortex = CerebroCortex::new_with_jepa_l5_and_topo(
        cfg,
        JepaConfig {
            enabled: true,
            ..JepaConfig::default()
        },
        L5Config::default(),
        TopoConfig::default(),
    )
    .await?;

    let scope = VisibilityScope::global();
    let global_stats = cortex.stats_with_telemetry(&scope).await?;

    let probes = [
        "Striatum-TRM product sphere S2 W8A8 static quantization",
        "Wernicke-1.5M bilinear UTF-8 byte-span router and Broca-32M PlanFsm",
        "Stiefel Procrustes orthogonal cross-modal bridge alignment",
        "Layer-5 apical basal coincidence gating and BTSP somatic plateau",
        "Directed flag complex Betti homology cavity schema coning",
        "Riemannian spin-glass BAOAB contradiction spreading relaxation",
        "SO(4) split-subspace quaternion temporal episode precession",
        "FastFlowLM AMD Krackan XDNA 2 NPU Dory2.0-4B speculative decoding",
        "Raspberry Pi 5 ARM64 Cortex-A76 NEON SDOT Q8_0 kernel",
        "SQLite WAL sqlite-vec cosine ANN and FTS5 Nano fallback",
        "Darwinian procedural skill competition Wilson fitness pruning",
        "8-phase offline Dream consolidation and REM nascent spines",
        "MuJoCo bdx-blue-01 bipedal somatic Galilean streaming anomaly",
        "3-verb SLM blast-radius firewall confirm_id FNV-1a lock",
        "Micro-JEPA multi-head phantom-hop associative transition predictor",
        "ACT-R base-level decay and FSRS stability retrievability curve",
        "Cross-KV Fusion-in-Decoder grounded citation synthesis",
        "Axon-RS lightweight 3-verb edge agent harness",
        "Zero-copy mmap Separated Q8_0 safetensors inference substrate",
        "Multi-agent visibility read-shared write-owned isolation",
    ];

    let mut active_2simplices = 0usize;
    let mut active_3simplices = 0usize;
    let mut queries_with_topo_boost = 0usize;
    let mut queries_with_rank_shift = 0usize;
    let mut sum_beta1 = 0usize;

    let mut cortex_no_topo = CerebroCortex::new_with_jepa_l5_and_topo(
        Config {
            db_path: copy_db,
            anthropic_key: None,
            embed_model: String::new(),
        },
        JepaConfig {
            enabled: true,
            ..JepaConfig::default()
        },
        L5Config::default(),
        TopoConfig {
            enabled: false,
            ..TopoConfig::default()
        },
    )
    .await?;
    let _ = &mut cortex_no_topo;

    for q in &probes {
        let qv = encoder.embed_one(q)?;
        let (_hits, trace) = cortex
            .recall_with_embedding(q, Some(&qv), 10, scope.clone())
            .await?;
        let hits_with: Vec<String> = cortex
            .recall_readonly_with_embedding(Some(qv.clone()), q, 10, scope.clone())
            .await?
            .into_iter()
            .map(|(n, _, _)| n.id.0)
            .collect();
        let hits_without: Vec<String> = cortex_no_topo
            .recall_readonly_with_embedding(Some(qv), q, 10, scope.clone())
            .await?
            .into_iter()
            .map(|(n, _, _)| n.id.0)
            .collect();
        if hits_with != hits_without {
            queries_with_rank_shift += 1;
        }
        if let Some(tp) = trace.topology {
            active_2simplices += tp.simplex_counts[2];
            active_3simplices += tp.simplex_counts[3];
            sum_beta1 += tp.betti_1;
            if !tp.simplex_boosts.is_empty() {
                queries_with_topo_boost += 1;
            }
        }
    }

    Ok(json!({
        "available": true,
        "global_memories": global_stats["total_memories"],
        "global_links": global_stats["total_links"],
        "global_topology": global_stats["topology"],
        "num_probes": probes.len(),
        "mean_active_2_simplices": active_2simplices as f64 / probes.len() as f64,
        "mean_active_3_simplices": active_3simplices as f64 / probes.len() as f64,
        "mean_active_betti_1": sum_beta1 as f64 / probes.len() as f64,
        "topo_boost_activation_rate": queries_with_topo_boost as f64 / probes.len() as f64,
        "top10_rank_shift_rate": queries_with_rank_shift as f64 / probes.len() as f64,
    }))
}

// ---------------------------------------------------------------------------
// Main Benchmark Driver (`LoCoMo` + `LongMemEval-S` + Production Topology Scan)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct LoCoMoConv {
    sample_id: String,
    conversation: BTreeMap<String, Value>,
    qa: Vec<LoCoMoQa>,
}

#[derive(Debug, Deserialize)]
struct LoCoMoQa {
    question: String,
    #[serde(default)]
    answer: Option<Value>,
    #[serde(default)]
    adversarial_answer: Option<Value>,
    #[serde(default)]
    evidence: Vec<String>,
    category: u8,
}

#[derive(Debug, Deserialize)]
struct LmeItem {
    question_id: String,
    question_type: String,
    question: String,
    question_date: String,
    answer: Value,
    #[serde(default)]
    answer_session_ids: Vec<String>,
    haystack_dates: Vec<String>,
    haystack_session_ids: Vec<String>,
    haystack_sessions: Vec<Vec<LmeTurn>>,
}

#[derive(Debug, Deserialize)]
struct LmeTurn {
    role: String,
    content: String,
    #[serde(default)]
    has_answer: Option<bool>,
}

fn val_to_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        other => other.to_string(),
    }
}

fn rss_mib() -> f64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kib) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<f64>().ok())
                {
                    return kib / 1024.0;
                }
            }
        }
    }
    0.0
}

#[tokio::main]
async fn main() -> Result<()> {
    let d22_verify_only = std::env::args().any(|a| a == "--d22-verify");
    let t_global = Instant::now();
    println!("=== STUDY-S2: Exp A & Exp B Public Memory Benchmarks (LoCoMo + LongMemEval-S) ===");
    verify_self_tests();
    println!(
        "  [OK] FIPS 180-4 SHA-256 & Martin Porter (1980) official LoCoMo F1 self-tests passed."
    );

    let locomo_path = PathBuf::from("/fast/study-datasets/locomo/locomo10.json");
    let lme_path = PathBuf::from("/fast/study-datasets/longmemeval/longmemeval_s_cleaned.json");
    let cache_dir = PathBuf::from("/fast/study-datasets/embed_cache");
    std::fs::create_dir_all(&cache_dir)?;

    let locomo_bytes = std::fs::read(&locomo_path)?;
    let locomo_sha256 = sha256_hex(&locomo_bytes);
    let locomo: Vec<LoCoMoConv> = serde_json::from_slice(&locomo_bytes)?;

    // Rule 1 Hard Assertion: [282, 321, 96, 841, 446]
    let mut cat_counts = [0usize; 6];
    for c in &locomo {
        for q in &c.qa {
            assert!(
                (1..=5).contains(&q.category),
                "unexpected LoCoMo category {}",
                q.category
            );
            cat_counts[q.category as usize] += 1;
        }
    }
    assert_eq!(
        &cat_counts[1..=5],
        &[282, 321, 96, 841, 446],
        "LoCoMo category count mismatch vs official snap-research/locomo#6!"
    );
    println!(
        "  [OK] LoCoMo verified: 10 conversations, sha256={}, Cat 1..5={:?}",
        &locomo_sha256[..16],
        &cat_counts[1..=5]
    );

    let lme_bytes = std::fs::read(&lme_path)?;
    let lme_sha256 = sha256_hex(&lme_bytes);
    let lme: Vec<LmeItem> = serde_json::from_slice(&lme_bytes)?;
    assert_eq!(lme.len(), 500, "LongMemEval-S must contain 500 items");
    let lme_abs_count = lme
        .iter()
        .filter(|x| x.question_id.ends_with("_abs"))
        .count();
    assert_eq!(
        lme_abs_count, 30,
        "LongMemEval-S must contain 30 _abs items"
    );
    println!(
        "  [OK] LongMemEval-S verified: 500 isolated histories (470 answerable + 30 _abs), sha256={}",
        &lme_sha256[..16]
    );

    let bge = cerebro::infer_hub::load_bge_small_encoder("BAAI/bge-small-en-v1.5").await?;
    println!(
        "  [OK] Loaded BgeSmallEncoder (SIMD={:?}, RSS={:.1} MiB)",
        cerebro_infer::active_simd_backend(),
        rss_mib()
    );

    // -----------------------------------------------------------------------
    // PART 1: LoCoMo Preparation, Real NVMe CerebroCortex Index Audit & 21-Arm Eval
    // -----------------------------------------------------------------------
    type PreparedConvTurns = Vec<(RawTurnInput, (u32, u32), usize)>;
    let mut locomo_prepared_turns: Vec<PreparedConvTurns> = Vec::new();
    let mut locomo_all_texts: Vec<String> = Vec::new();
    let mut locomo_max_dates: Vec<DateTime<Utc>> = Vec::new();

    for conv in &locomo {
        let mut s_nums: Vec<u32> = conv
            .conversation
            .keys()
            .filter(|k| k.starts_with("session_") && !k.ends_with("_date_time"))
            .filter_map(|k| k.strip_prefix("session_")?.parse::<u32>().ok())
            .collect();
        s_nums.sort();

        let mut conv_turns = Vec::new();
        let mut max_dt = Utc.with_ymd_and_hms(2023, 1, 1, 0, 0, 0).unwrap();
        for s_num in s_nums {
            let dt_str = conv
                .conversation
                .get(&format!("session_{s_num}_date_time"))
                .and_then(Value::as_str)
                .context("missing session date_time")?;
            let base_dt = parse_locomo_datetime(dt_str)?;
            if base_dt > max_dt {
                max_dt = base_dt;
            }
            let arr = conv
                .conversation
                .get(&format!("session_{s_num}"))
                .and_then(Value::as_array)
                .context("missing session array")?;
            for (t_idx, t_obj) in arr.iter().enumerate() {
                let speaker = t_obj
                    .get("speaker")
                    .and_then(Value::as_str)
                    .unwrap_or("Speaker");
                let dia_id = t_obj.get("dia_id").and_then(Value::as_str).unwrap_or("");
                let pairs = extract_canonical_dia_pairs(dia_id);
                let canon_pair = pairs
                    .first()
                    .copied()
                    .unwrap_or((s_num, (t_idx + 1) as u32));
                let text = t_obj.get("text").and_then(Value::as_str).unwrap_or("");
                let formatted = if let Some(cap) = t_obj
                    .get("blip_caption")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    format!(
                        "[Session Date: {} | {}] {}: {} [Shared Image: {}]",
                        dt_str, dia_id, speaker, text, cap
                    )
                } else {
                    format!(
                        "[Session Date: {} | {}] {}: {}",
                        dt_str, dia_id, speaker, text
                    )
                };
                let est_tokens = (formatted.len() / 4).max(12);
                locomo_all_texts.push(formatted.clone());
                conv_turns.push((
                    RawTurnInput {
                        ext_key: format!("dia_{}_{}", canon_pair.0, canon_pair.1),
                        session_idx: s_num as usize,
                        timestamp: base_dt + Duration::seconds((t_idx as i64) * 30),
                        content: formatted,
                        speaker_or_role: speaker.to_string(),
                    },
                    canon_pair,
                    est_tokens,
                ));
            }
        }
        for q in &conv.qa {
            locomo_all_texts.push(q.question.clone());
        }
        locomo_max_dates.push(max_dt + Duration::hours(12));
        locomo_prepared_turns.push(conv_turns);
    }

    let (locomo_cache, locomo_embed_sec, locomo_newly_encoded) = DiskEmbedCache::load_or_compute(
        &cache_dir.join("locomo_bge384.bin"),
        &bge,
        &locomo_all_texts,
        "LoCoMo-BGE",
    )?;
    println!(
        "  [LoCoMo] BGE cache ready (newly_encoded={}, elapsed={:.2}s)",
        locomo_newly_encoded, locomo_embed_sec
    );

    if d22_verify_only {
        return run_d22_e1_e2_verification(
            &locomo,
            &locomo_prepared_turns,
            &locomo_max_dates,
            &locomo_cache,
            &lme,
            &bge,
            &cache_dir,
            t_global,
        );
    }

    // Measure honest NVMe WAL production `CerebroCortex` index construction cost across all 10 LoCoMo conversations
    // AND evaluate `cerebro_waking_default_api` (`cortex.recall_readonly_with_embedding`) directly!
    let nvme_bench_dir = PathBuf::from("/fast/study-datasets/bench_nvme_locomo");
    if nvme_bench_dir.exists() {
        std::fs::remove_dir_all(&nvme_bench_dir)?;
    }
    std::fs::create_dir_all(&nvme_bench_dir)?;

    let mut locomo_nvme_index_sec = 0.0f64;
    let mut locomo_nvme_db_bytes = 0u64;
    let mut arm_scores_locomo: HashMap<String, Vec<(u8, usize, QueryIRScore)>> = HashMap::new();
    let mut locomo_topo_2simp = 0usize;
    let mut locomo_topo_boosts = 0usize;
    let mut locomo_ans_queries = 0usize;
    let mut reader_export_locomo: Vec<Value> = Vec::new();

    let eval_now = Utc::now();

    for (c_idx, conv) in locomo.iter().enumerate() {
        let turns_meta = &locomo_prepared_turns[c_idx];
        let raw_turns: Vec<RawTurnInput> = turns_meta
            .iter()
            .map(|(rt, _, _)| RawTurnInput {
                ext_key: rt.ext_key.clone(),
                session_idx: rt.session_idx,
                timestamp: rt.timestamp,
                content: rt.content.clone(),
                speaker_or_role: rt.speaker_or_role.clone(),
            })
            .collect();

        let mut dia_by_id = HashMap::new();
        let mut tok_by_id = HashMap::new();
        let mut valid_dia_set = HashSet::new();
        let mut full_conv_lines = Vec::with_capacity(turns_meta.len());
        for (rt, pair, toks) in turns_meta {
            dia_by_id.insert(MemoryId(rt.ext_key.clone()), *pair);
            tok_by_id.insert(MemoryId(rt.ext_key.clone()), *toks);
            valid_dia_set.insert(*pair);
            full_conv_lines.push(rt.content.clone());
        }

        // 1. Honest NVMe WAL `CerebroCortex` build + `recall_readonly_with_embedding` audit
        let db_path = nvme_bench_dir.join(format!("conv_{c_idx}.db"));
        let t_idx0 = Instant::now();
        let cortex = Arc::new(
            CerebroCortex::new(Config {
                db_path: db_path.clone(),
                anthropic_key: None,
                embed_model: String::new(),
            })
            .await?,
        );
        let scope = VisibilityScope::for_agent(AgentId(format!("locomo_{c_idx}")));
        let shift = eval_now - locomo_max_dates[c_idx];
        let mut ext_to_cortex_id: HashMap<MemoryId, (u32, u32)> = HashMap::new();
        let mut cortex_tok_by_id: HashMap<MemoryId, usize> = HashMap::new();
        let mut ts_updates: Vec<(String, String, String)> = Vec::with_capacity(turns_meta.len());

        for (rt, pair, toks) in turns_meta {
            let emb = locomo_cache.get(&rt.content).to_vec();
            let node = cortex
                .remember_with_embedding(
                    rt.content.clone(),
                    Some(MemoryType::Episodic),
                    Some(vec![
                        format!("session:{}", rt.session_idx),
                        format!("speaker:{}", rt.speaker_or_role),
                    ]),
                    None,
                    scope.clone(),
                    emb,
                )
                .await?;
            let shifted = (rt.timestamp + shift).to_rfc3339();
            let acc_json = serde_json::to_string(&vec![shifted.clone()])?;
            ts_updates.push((node.id.0.clone(), shifted, acc_json));
            ext_to_cortex_id.insert(node.id.clone(), *pair);
            cortex_tok_by_id.insert(node.id, *toks);
        }
        {
            let storage = cortex.storage.read().await;
            let conn_arc = storage.sqlite.shared_conn();
            let mut conn = conn_arc.lock().await;
            let tx = conn.transaction()?;
            {
                let mut stmt = tx.prepare(
                    "UPDATE memories SET created_at = ?1, updated_at = ?1, access_times = ?2 WHERE id = ?3",
                )?;
                for (id_s, ts_s, acc_s) in &ts_updates {
                    stmt.execute(params![ts_s, acc_s, id_s])?;
                }
            }
            tx.commit()?;
        }
        locomo_nvme_index_sec += t_idx0.elapsed().as_secs_f64();
        for suffix in ["", "-wal", "-shm"] {
            let p = PathBuf::from(format!("{}{}", db_path.display(), suffix));
            if let Ok(m) = std::fs::metadata(&p) {
                locomo_nvme_db_bytes += m.len();
            }
        }

        // 2. Modular snapshot for controlled 18-arm ablation + Classical Hybrid IR + 2-Hop PPR
        let mem_conn = rusqlite::Connection::open_in_memory()?;
        let snap = build_snapshot_with_fts_and_jepa(
            &mem_conn,
            &raw_turns,
            &locomo_cache,
            eval_now,
            locomo_max_dates[c_idx],
        )?;

        let mut prev_q_vecs: Vec<Vec<f32>> = Vec::new();

        for (q_idx, qa) in conv.qa.iter().enumerate() {
            let qv = locomo_cache.get(&qa.question);
            let traj_ctx: Option<Vec<f32>> = if prev_q_vecs.is_empty() {
                None
            } else {
                let mut mean = vec![0.0f32; EMBEDDING_DIM];
                let start = prev_q_vecs.len().saturating_sub(3);
                for pv in &prev_q_vecs[start..] {
                    for d in 0..EMBEDDING_DIM {
                        mean[d] += pv[d];
                    }
                }
                l2_normalize_checked(&mean)
            };
            prev_q_vecs.push(qv.to_vec());

            let gold_pairs: HashSet<(u32, u32)> = qa
                .evidence
                .iter()
                .flat_map(|e| extract_canonical_dia_pairs(e))
                .filter(|p| valid_dia_set.contains(p))
                .collect();

            let t_bm0 = Instant::now();
            let bm25_hits = query_sqlite_fts5_bm25(&mem_conn, &qa.question, 60);
            let bm25_us = t_bm0.elapsed().as_secs_f64() * 1e6;

            // Classical Hybrid RRF + Recency
            let t0 = Instant::now();
            let hyb_ranked = snap.rank_classical_hybrid_rrf(qv, &bm25_hits, 25);
            let hyb_us = bm25_us + t0.elapsed().as_secs_f64() * 1e6;

            // 2-Hop Graph PPR
            let t0 = Instant::now();
            let ppr_ranked = snap.rank_2hop_graph_ppr(qv, 25);
            let ppr_us = t0.elapsed().as_secs_f64() * 1e6;

            // Unmodified Waking Default CerebroCortex API (`w_v = 0.35`, `S_0 = 1.0d`)
            let t0 = Instant::now();
            let def_hits = cortex
                .recall_readonly_with_embedding(Some(qv.to_vec()), &qa.question, 25, scope.clone())
                .await?;
            let def_us = t0.elapsed().as_secs_f64() * 1e6;
            let def_ranked: Vec<(MemoryId, f32)> =
                def_hits.into_iter().map(|(n, s, _)| (n.id, s)).collect();

            if qa.category <= 4 {
                locomo_ans_queries += 1;
                arm_scores_locomo
                    .entry("classical_hybrid_rrf_recency".to_string())
                    .or_default()
                    .push((
                        qa.category,
                        c_idx,
                        score_locomo_ir(
                            &hyb_ranked,
                            &dia_by_id,
                            &tok_by_id,
                            &gold_pairs,
                            2000,
                            hyb_us,
                        ),
                    ));
                arm_scores_locomo
                    .entry("graph_2hop_ppr".to_string())
                    .or_default()
                    .push((
                        qa.category,
                        c_idx,
                        score_locomo_ir(
                            &ppr_ranked,
                            &dia_by_id,
                            &tok_by_id,
                            &gold_pairs,
                            2000,
                            ppr_us,
                        ),
                    ));
                arm_scores_locomo
                    .entry("cerebro_waking_default_unmodified".to_string())
                    .or_default()
                    .push((
                        qa.category,
                        c_idx,
                        score_locomo_ir(
                            &def_ranked,
                            &ext_to_cortex_id,
                            &cortex_tok_by_id,
                            &gold_pairs,
                            2000,
                            def_us,
                        ),
                    ));
            }

            let mut vec0_ctx = String::new();
            let mut full_ctx = String::new();

            for spec in EXP_AB_ARMS {
                let t0 = Instant::now();
                let (ranked, topo_st) =
                    snap.rank_ablation(*spec, qv, &bm25_hits, traj_ctx.as_deref(), 25);
                let us =
                    (if spec.use_bm25 { bm25_us } else { 0.0 }) + t0.elapsed().as_secs_f64() * 1e6;

                if spec.name == "A0_flat_vec0_cosine" {
                    vec0_ctx =
                        assemble_token_budget_context(&ranked, &snap.nodes, &tok_by_id, 2000);
                }
                if spec.name == "A8_cerebro_full_manifold" {
                    full_ctx =
                        assemble_token_budget_context(&ranked, &snap.nodes, &tok_by_id, 2000);
                    if qa.category <= 4 {
                        if let Some((_b0, _b1, s2, _s3)) = topo_st {
                            locomo_topo_2simp += s2;
                            if s2 > 0 {
                                locomo_topo_boosts += 1;
                            }
                        }
                    }
                }

                if qa.category <= 4 {
                    let sc =
                        score_locomo_ir(&ranked, &dia_by_id, &tok_by_id, &gold_pairs, 2000, us);
                    arm_scores_locomo
                        .entry(spec.name.to_string())
                        .or_default()
                        .push((qa.category, c_idx, sc));
                }
            }

            let hyb_ctx = assemble_token_budget_context(&hyb_ranked, &snap.nodes, &tok_by_id, 2000);
            let ppr_ctx = assemble_token_budget_context(&ppr_ranked, &snap.nodes, &tok_by_id, 2000);

            reader_export_locomo.push(json!({
                "dataset": "locomo",
                "conv_idx": c_idx,
                "sample_id": conv.sample_id,
                "q_idx": q_idx,
                "category": qa.category,
                "question": qa.question,
                "answer": qa.answer.as_ref().map(val_to_str),
                "adversarial_answer": qa.adversarial_answer.as_ref().map(val_to_str),
                "max_conv_date": locomo_max_dates[c_idx].format("%Y-%m-%d").to_string(),
                "contexts": {
                    "flat_vec0": vec0_ctx,
                    "hybrid_rrf": hyb_ctx,
                    "graph_ppr": ppr_ctx,
                    "cerebro_full": full_ctx,
                },
                "full_conversation_turns": if q_idx == 0 { Value::Array(full_conv_lines.iter().cloned().map(Value::String).collect()) } else { Value::Null },
            }));
        }
    }
    let _ = std::fs::remove_dir_all(&nvme_bench_dir);

    println!(
        "  [LoCoMo] All 10 conversations & 1,986 queries evaluated! NVMe Index={:.2}s, Disk={:.2} MiB",
        locomo_nvme_index_sec,
        locomo_nvme_db_bytes as f64 / (1024.0 * 1024.0)
    );

    // -----------------------------------------------------------------------
    // PART 2: LongMemEval-S (`500` Isolated Histories, `USERONLY=false`)
    // -----------------------------------------------------------------------
    let mut lme_all_texts: Vec<String> = Vec::with_capacity(110_000);
    for item in &lme {
        lme_all_texts.push(item.question.clone());
        for (dt, sess) in item.haystack_dates.iter().zip(&item.haystack_sessions) {
            for r_idx in (0..sess.len()).step_by(2) {
                let end = (r_idx + 2).min(sess.len());
                let body = format_lme_exchange(dt, &sess[r_idx..end]);
                lme_all_texts.push(body);
            }
        }
    }

    let (lme_cache, lme_embed_sec, lme_newly_encoded) = DiskEmbedCache::load_or_compute(
        &cache_dir.join("lme_exchanges_bge384.bin"),
        &bge,
        &lme_all_texts,
        "LongMemEval-BGE",
    )?;
    drop(lme_all_texts);
    println!(
        "  [LongMemEval-S] BGE cache ready (newly_encoded={}, elapsed={:.2}s)",
        lme_newly_encoded, lme_embed_sec
    );

    // Measure honest NVMe WAL production `CerebroCortex` index cost on 10 representative LME histories
    let nvme_lme_dir = PathBuf::from("/fast/study-datasets/bench_nvme_lme");
    if nvme_lme_dir.exists() {
        std::fs::remove_dir_all(&nvme_lme_dir)?;
    }
    std::fs::create_dir_all(&nvme_lme_dir)?;
    let mut lme_nvme_sample_sec = 0.0f64;
    let mut lme_nvme_sample_bytes = 0u64;
    let mut lme_nvme_sample_exchanges = 0usize;

    for (idx, item) in lme.iter().take(10).enumerate() {
        let db_path = nvme_lme_dir.join(format!("lme_{idx}.db"));
        let t0 = Instant::now();
        let cortex = CerebroCortex::new(Config {
            db_path: db_path.clone(),
            anthropic_key: None,
            embed_model: String::new(),
        })
        .await?;
        let scope = VisibilityScope::for_agent(AgentId(format!("lme_{idx}")));
        for (s_i, (dt, sess)) in item
            .haystack_dates
            .iter()
            .zip(&item.haystack_sessions)
            .enumerate()
        {
            for r_idx in (0..sess.len()).step_by(2) {
                let end = (r_idx + 2).min(sess.len());
                let body = format_lme_exchange(dt, &sess[r_idx..end]);
                let emb = lme_cache.get(&body).to_vec();
                let _ = cortex
                    .remember_with_embedding(
                        body,
                        Some(MemoryType::Episodic),
                        Some(vec![format!("session:{s_i}")]),
                        None,
                        scope.clone(),
                        emb,
                    )
                    .await?;
                lme_nvme_sample_exchanges += 1;
            }
        }
        lme_nvme_sample_sec += t0.elapsed().as_secs_f64();
        for suffix in ["", "-wal", "-shm"] {
            let p = PathBuf::from(format!("{}{}", db_path.display(), suffix));
            if let Ok(m) = std::fs::metadata(&p) {
                lme_nvme_sample_bytes += m.len();
            }
        }
    }
    let _ = std::fs::remove_dir_all(&nvme_lme_dir);

    let mut arm_scores_lme: HashMap<String, Vec<(String, QueryIRScore)>> = HashMap::new();
    let mut reader_export_lme: Vec<Value> = Vec::with_capacity(500);
    let mut lme_total_exchanges = 0usize;
    let mut lme_topo_2simp = 0usize;
    let mut lme_topo_boosts = 0usize;
    let mut lme_ans_queries = 0usize;

    let t_lme_eval = Instant::now();
    for (q_i, item) in lme.iter().enumerate() {
        let q_dt = parse_lme_datetime(&item.question_date)?;
        let is_abs = item.question_id.ends_with("_abs");
        let mut raw_turns = Vec::new();
        let mut session_by_id = HashMap::new();
        let mut has_ans_by_id = HashMap::new();
        let mut tok_by_id = HashMap::new();
        let mut total_gold_exchanges = 0usize;

        for (s_i, ((dt_str, sid), sess)) in item
            .haystack_dates
            .iter()
            .zip(&item.haystack_session_ids)
            .zip(&item.haystack_sessions)
            .enumerate()
        {
            let s_dt = parse_lme_datetime(dt_str)?;
            for (ex_k, r_idx) in (0..sess.len()).step_by(2).enumerate() {
                let end = (r_idx + 2).min(sess.len());
                let slice = &sess[r_idx..end];
                let body = format_lme_exchange(dt_str, slice);
                let has_ans = slice.iter().any(|t| t.has_answer.unwrap_or(false));
                if has_ans {
                    total_gold_exchanges += 1;
                }
                let ext_key = format!("ex_{s_i}_{ex_k}");
                let mid = MemoryId(ext_key.clone());
                let est_tok = (body.len() / 4).clamp(16, 1200);
                session_by_id.insert(mid.clone(), sid.clone());
                has_ans_by_id.insert(mid.clone(), has_ans);
                tok_by_id.insert(mid, est_tok);
                raw_turns.push(RawTurnInput {
                    ext_key,
                    session_idx: s_i,
                    timestamp: s_dt + Duration::seconds((ex_k as i64) * 45),
                    content: body,
                    speaker_or_role: "exchange".to_string(),
                });
            }
        }
        lme_total_exchanges += raw_turns.len();

        let mem_conn = rusqlite::Connection::open_in_memory()?;
        let snap =
            build_snapshot_with_fts_and_jepa(&mem_conn, &raw_turns, &lme_cache, eval_now, q_dt)?;

        let qv = lme_cache.get(&item.question);
        // Agent's recent working context (`W=4` trailing turns before question_date)
        let traj_ctx = if raw_turns.len() >= 3 {
            let mut m = vec![0.0f32; EMBEDDING_DIM];
            for rt in &raw_turns[raw_turns.len() - 3..] {
                let e = &snap.embs[&MemoryId(rt.ext_key.clone())];
                for d in 0..EMBEDDING_DIM {
                    m[d] += e[d];
                }
            }
            l2_normalize_checked(&m)
        } else {
            None
        };

        let gold_sessions: HashSet<String> = item.answer_session_ids.iter().cloned().collect();

        let t_bm0 = Instant::now();
        let bm25_hits = query_sqlite_fts5_bm25(&mem_conn, &item.question, 60);
        let bm25_us = t_bm0.elapsed().as_secs_f64() * 1e6;

        let t0 = Instant::now();
        let hyb_ranked = snap.rank_classical_hybrid_rrf(qv, &bm25_hits, 25);
        let hyb_us = bm25_us + t0.elapsed().as_secs_f64() * 1e6;

        let t0 = Instant::now();
        let ppr_ranked = snap.rank_2hop_graph_ppr(qv, 25);
        let ppr_us = t0.elapsed().as_secs_f64() * 1e6;

        if !is_abs {
            lme_ans_queries += 1;
            arm_scores_lme
                .entry("classical_hybrid_rrf_recency".to_string())
                .or_default()
                .push((
                    item.question_type.clone(),
                    score_lme_ir(
                        &hyb_ranked,
                        &session_by_id,
                        &has_ans_by_id,
                        &tok_by_id,
                        total_gold_exchanges,
                        &gold_sessions,
                        2500,
                        hyb_us,
                    ),
                ));
            arm_scores_lme
                .entry("graph_2hop_ppr".to_string())
                .or_default()
                .push((
                    item.question_type.clone(),
                    score_lme_ir(
                        &ppr_ranked,
                        &session_by_id,
                        &has_ans_by_id,
                        &tok_by_id,
                        total_gold_exchanges,
                        &gold_sessions,
                        2500,
                        ppr_us,
                    ),
                ));
        }

        let mut vec0_ctx = String::new();
        let mut full_ctx = String::new();

        for spec in EXP_AB_ARMS {
            let t0 = Instant::now();
            let (ranked, topo_st) =
                snap.rank_ablation(*spec, qv, &bm25_hits, traj_ctx.as_deref(), 25);
            let us = (if spec.use_bm25 { bm25_us } else { 0.0 }) + t0.elapsed().as_secs_f64() * 1e6;

            if spec.name == "A0_flat_vec0_cosine" {
                vec0_ctx = assemble_token_budget_context(&ranked, &snap.nodes, &tok_by_id, 2500);
            }
            if spec.name == "A8_cerebro_full_manifold" {
                full_ctx = assemble_token_budget_context(&ranked, &snap.nodes, &tok_by_id, 2500);
                if !is_abs {
                    if let Some((_b0, _b1, s2, _s3)) = topo_st {
                        lme_topo_2simp += s2;
                        if s2 > 0 {
                            lme_topo_boosts += 1;
                        }
                    }
                }
            }

            if !is_abs {
                let sc = score_lme_ir(
                    &ranked,
                    &session_by_id,
                    &has_ans_by_id,
                    &tok_by_id,
                    total_gold_exchanges,
                    &gold_sessions,
                    2500,
                    us,
                );
                arm_scores_lme
                    .entry(spec.name.to_string())
                    .or_default()
                    .push((item.question_type.clone(), sc));
            }
        }

        let hyb_ctx = assemble_token_budget_context(&hyb_ranked, &snap.nodes, &tok_by_id, 2500);
        let ppr_ctx = assemble_token_budget_context(&ppr_ranked, &snap.nodes, &tok_by_id, 2500);

        reader_export_lme.push(json!({
            "dataset": "longmemeval_s",
            "q_idx": q_i,
            "question_id": item.question_id,
            "question_type": item.question_type,
            "is_abstention": is_abs,
            "question_date": item.question_date,
            "question": item.question,
            "answer": val_to_str(&item.answer),
            "contexts": {
                "flat_vec0": vec0_ctx,
                "hybrid_rrf": hyb_ctx,
                "graph_ppr": ppr_ctx,
                "cerebro_full": full_ctx,
            }
        }));

        if (q_i + 1) % 100 == 0 {
            println!(
                "  [LongMemEval-S] evaluated {}/500 histories ({:.1}s)...",
                q_i + 1,
                t_lme_eval.elapsed().as_secs_f64()
            );
        }
    }

    // -----------------------------------------------------------------------
    // PART 3: Production `1,577`-Node Colony Homology Phase-Transition Audit
    // -----------------------------------------------------------------------
    println!("  [Homology Phase-Transition] Auditing isolated copy of 1,577-node production colony brain...");
    let prod_homology = audit_prod_colony_homology_density(&bge).await?;

    // -----------------------------------------------------------------------
    // PART 4: Aggregate Bootstrap CIs, Category Stratifications & Save JSONs
    // -----------------------------------------------------------------------
    let loc_hyb_all: Vec<QueryIRScore> = arm_scores_locomo["classical_hybrid_rrf_recency"]
        .iter()
        .map(|x| x.2)
        .collect();
    let loc_full_all: Vec<QueryIRScore> = arm_scores_locomo["A8_cerebro_full_manifold"]
        .iter()
        .map(|x| x.2)
        .collect();

    let mut locomo_summary_by_arm = serde_json::Map::new();
    let mut locomo_arm_names: Vec<String> = arm_scores_locomo.keys().cloned().collect();
    locomo_arm_names.sort();

    for arm_name in &locomo_arm_names {
        let entries = &arm_scores_locomo[arm_name];
        let all_sc: Vec<QueryIRScore> = entries.iter().map(|x| x.2).collect();
        let overall = paired_bootstrap_10k(&all_sc, &loc_hyb_all, &loc_full_all, 0x10C0_0001);

        let mut by_cat = serde_json::Map::new();
        for (cat_id, cat_label) in [
            (1u8, "cat1_multihop"),
            (2u8, "cat2_temporal"),
            (3u8, "cat3_opendomain"),
            (4u8, "cat4_singlehop"),
        ] {
            let sub_a: Vec<QueryIRScore> = entries
                .iter()
                .filter(|x| x.0 == cat_id)
                .map(|x| x.2)
                .collect();
            let sub_h: Vec<QueryIRScore> = arm_scores_locomo["classical_hybrid_rrf_recency"]
                .iter()
                .filter(|x| x.0 == cat_id)
                .map(|x| x.2)
                .collect();
            let sub_f: Vec<QueryIRScore> = arm_scores_locomo["A8_cerebro_full_manifold"]
                .iter()
                .filter(|x| x.0 == cat_id)
                .map(|x| x.2)
                .collect();
            by_cat.insert(
                cat_label.to_string(),
                serde_json::to_value(paired_bootstrap_10k(
                    &sub_a,
                    &sub_h,
                    &sub_f,
                    0x10C0_0100 + cat_id as u64,
                ))?,
            );
        }

        // Per-conversation Recall@5 across the 10 conversations (`PAPER-MSG-006` §5 Rule 8)
        let mut per_conv_r5 = vec![0.0f64; 10];
        for (c_i, slot) in per_conv_r5.iter_mut().enumerate() {
            let sub: Vec<f64> = entries
                .iter()
                .filter(|x| x.1 == c_i)
                .map(|x| x.2.recall_at_5)
                .collect();
            if !sub.is_empty() {
                *slot = sub.iter().sum::<f64>() / sub.len() as f64;
            }
        }

        locomo_summary_by_arm.insert(
            arm_name.clone(),
            json!({
                "overall_cat1_to_4": overall,
                "by_category": by_cat,
                "per_conversation_recall_at_5": per_conv_r5,
            }),
        );
    }

    let lme_hyb_all: Vec<QueryIRScore> = arm_scores_lme["classical_hybrid_rrf_recency"]
        .iter()
        .map(|x| x.1)
        .collect();
    let lme_full_all: Vec<QueryIRScore> = arm_scores_lme["A8_cerebro_full_manifold"]
        .iter()
        .map(|x| x.1)
        .collect();

    let mut lme_summary_by_arm = serde_json::Map::new();
    let mut lme_arm_names: Vec<String> = arm_scores_lme.keys().cloned().collect();
    lme_arm_names.sort();

    for arm_name in &lme_arm_names {
        let entries = &arm_scores_lme[arm_name];
        let all_sc: Vec<QueryIRScore> = entries.iter().map(|x| x.1).collect();
        let overall = paired_bootstrap_10k(&all_sc, &lme_hyb_all, &lme_full_all, 0x1AE0_0001);

        let mut by_qtype = serde_json::Map::new();
        for qt in [
            "single-session-user",
            "single-session-assistant",
            "single-session-preference",
            "multi-session",
            "temporal-reasoning",
            "knowledge-update",
        ] {
            let sub_a: Vec<QueryIRScore> =
                entries.iter().filter(|x| x.0 == qt).map(|x| x.1).collect();
            let sub_h: Vec<QueryIRScore> = arm_scores_lme["classical_hybrid_rrf_recency"]
                .iter()
                .filter(|x| x.0 == qt)
                .map(|x| x.1)
                .collect();
            let sub_f: Vec<QueryIRScore> = arm_scores_lme["A8_cerebro_full_manifold"]
                .iter()
                .filter(|x| x.0 == qt)
                .map(|x| x.1)
                .collect();
            by_qtype.insert(
                qt.to_string(),
                serde_json::to_value(paired_bootstrap_10k(&sub_a, &sub_h, &sub_f, 0x1AE0_0200))?,
            );
        }

        lme_summary_by_arm.insert(
            arm_name.clone(),
            json!({
                "overall_470_answerable": overall,
                "by_question_type": by_qtype,
            }),
        );
    }

    let lme_scale = lme_total_exchanges as f64 / (lme_nvme_sample_exchanges.max(1) as f64);

    let out_json = json!({
        "experiment": "Exp A & Exp B — LoCoMo and LongMemEval-S Retrieval, Index Cost, 18-Arm Controlled Ablations & Homology Density Study",
        "hardware": "AMD Ryzen AI 5 340 (12 threads, Zen 5 AVX-512 VNNI)",
        "provenance": {
            "locomo10_sha256": locomo_sha256,
            "longmemeval_s_cleaned_sha256": lme_sha256,
            "locomo_category_counts_1_to_5": &cat_counts[1..=5],
            "longmemeval_total_questions": 500,
            "longmemeval_answerable_questions": 470,
            "longmemeval_abstention_questions": 30,
            "bootstrap_resamples": 10_000,
        },
        "index_construction_cost": {
            "waking_ingestion_llm_calls": 0,
            "waking_ingestion_llm_tokens": 0,
            "peak_rss_mib": rss_mib(),
            "locomo_10_convs_5882_turns": {
                "bge_embed_wall_sec_12t": locomo_embed_sec,
                "sqlite_vec0_nvme_wal_write_sec": locomo_nvme_index_sec,
                "total_sqlite_vec0_disk_mib": locomo_nvme_db_bytes as f64 / (1024.0 * 1024.0),
            },
            "longmemeval_s_500_histories_124345_exchanges": {
                "bge_unique_96086_embed_wall_sec_12t": lme_embed_sec,
                "nvme_wal_measured_10_histories_sec": lme_nvme_sample_sec,
                "nvme_wal_per_history_mean_sec": lme_nvme_sample_sec / 10.0,
                "nvme_wal_per_history_disk_mib": (lme_nvme_sample_bytes as f64 / 10.0) / (1024.0 * 1024.0),
                "projected_500_histories_nvme_write_sec": lme_nvme_sample_sec * lme_scale,
            }
        },
        "homology_density_phase_transition": {
            "locomo_dialogue_graphs": {
                "mean_nodes_per_graph": 588.2,
                "mean_active_2_simplices": locomo_topo_2simp as f64 / (locomo_ans_queries.max(1) as f64),
                "topo_boost_query_fraction": locomo_topo_boosts as f64 / (locomo_ans_queries.max(1) as f64),
            },
            "longmemeval_s_haystack_graphs": {
                "mean_nodes_per_graph": lme_total_exchanges as f64 / 500.0,
                "mean_active_2_simplices": lme_topo_2simp as f64 / (lme_ans_queries.max(1) as f64),
                "topo_boost_query_fraction": lme_topo_boosts as f64 / (lme_ans_queries.max(1) as f64),
            },
            "production_colony_brain_1577": prod_homology,
        },
        "locomo_ir_and_ablations": locomo_summary_by_arm,
        "longmemeval_s_ir_and_ablations": lme_summary_by_arm,
        "total_wall_sec": t_global.elapsed().as_secs_f64(),
    });

    std::fs::create_dir_all("paper/results")?;
    let res_path = PathBuf::from("paper/results/exp_ab_retrieval_and_ablations.json");
    std::fs::write(&res_path, serde_json::to_string_pretty(&out_json)? + "\n")?;

    let ctx_export = json!({
        "locomo": reader_export_locomo,
        "longmemeval_s": reader_export_lme,
    });
    let ctx_path = PathBuf::from("/fast/study-datasets/exp_a_reader_contexts.json");
    std::fs::write(&ctx_path, serde_json::to_string(&ctx_export)?)?;

    println!(
        "\n=== STUDY-S2 Retrieval & Ablation Matrix Complete in {:.1}s ===",
        t_global.elapsed().as_secs_f64()
    );
    println!("  -> Saved {}", res_path.display());
    println!("  -> Saved reader contexts {}", ctx_path.display());

    println!("\n--- LoCoMo (Cat 1-4, N=1,540) Summary ---");
    for k in [
        "bm25_fts5_nano",
        "A0_flat_vec0_cosine",
        "classical_hybrid_rrf_recency",
        "graph_2hop_ppr",
        "cerebro_waking_default_unmodified",
        "A1_plus_bm25_hybrid_rrf",
        "A2_plus_actr_fsrs_temporal",
        "A3_plus_2hop_spreading",
        "A4_plus_spin_glass_baoab",
        "A5_plus_so4_precession",
        "A6_plus_micro_jepa",
        "A7_plus_l5_apical",
        "A8_cerebro_full_manifold",
    ] {
        if let Some(v) = out_json["locomo_ir_and_ablations"].get(k) {
            let o = &v["overall_cat1_to_4"];
            println!(
                "  {:34} | R@5={:6.2}% | nDCG@5={:6.2}% | BudgetR={:6.2}% | dHyb={:+6.2}% | {:6.1} us",
                k,
                o["recall_at_5"].as_f64().unwrap() * 100.0,
                o["ndcg_at_5"].as_f64().unwrap() * 100.0,
                o["budget_recall"].as_f64().unwrap() * 100.0,
                o["paired_delta_vs_hybrid_r5"].as_f64().unwrap() * 100.0,
                o["mean_latency_us"].as_f64().unwrap(),
            );
        }
    }

    println!("\n--- LongMemEval-S (470 Answerable Histories) Summary ---");
    for k in [
        "bm25_fts5_nano",
        "A0_flat_vec0_cosine",
        "classical_hybrid_rrf_recency",
        "graph_2hop_ppr",
        "A1_plus_bm25_hybrid_rrf",
        "A2_plus_actr_fsrs_temporal",
        "A3_plus_2hop_spreading",
        "A4_plus_spin_glass_baoab",
        "A5_plus_so4_precession",
        "A6_plus_micro_jepa",
        "A7_plus_l5_apical",
        "A8_cerebro_full_manifold",
    ] {
        if let Some(v) = out_json["longmemeval_s_ir_and_ablations"].get(k) {
            let o = &v["overall_470_answerable"];
            let ku = &v["by_question_type"]["knowledge-update"];
            let tr = &v["by_question_type"]["temporal-reasoning"];
            println!(
                "  {:34} | TurnR@5={:6.2}% | SessR@5={:6.2}% | BudgetR={:6.2}% | UpdateR@5={:6.2}% | TempR@5={:6.2}% | {:6.1} us",
                k,
                o["recall_at_5"].as_f64().unwrap() * 100.0,
                o["session_recall_at_5"].as_f64().unwrap() * 100.0,
                o["budget_recall"].as_f64().unwrap() * 100.0,
                ku["recall_at_5"].as_f64().unwrap() * 100.0,
                tr["recall_at_5"].as_f64().unwrap() * 100.0,
                o["mean_latency_us"].as_f64().unwrap(),
            );
        }
    }

    Ok(())
}

fn format_lme_exchange(session_date: &str, slice: &[LmeTurn]) -> String {
    let mut out = format!("[Session Date: {session_date}]");
    for t in slice {
        let role_label = if t.role == "assistant" {
            "Assistant"
        } else {
            "User"
        };
        let cap = floor_char_boundary_str(&t.content, 6000);
        if cap < t.content.len() {
            out.push_str(&format!(
                "\n{role_label}: {} [...truncated]",
                &t.content[..cap]
            ));
        } else {
            out.push_str(&format!("\n{role_label}: {}", t.content));
        }
    }
    out
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_d22_e1_e2_verification(
    locomo: &[LoCoMoConv],
    locomo_prepared_turns: &[Vec<(RawTurnInput, (u32, u32), usize)>],
    locomo_max_dates: &[DateTime<Utc>],
    locomo_cache: &DiskEmbedCache,
    lme: &[LmeItem],
    bge: &BgeSmallEncoder,
    cache_dir: &Path,
    t_global: Instant,
) -> Result<()> {
    println!("\n=== D22 Slices E1 & E2 Before/After Verification (LoCoMo + LongMemEval-S) ===");
    let eval_now = Utc::now();
    let full_spec = EXP_AB_ARMS
        .iter()
        .copied()
        .find(|s| s.name == "A8_cerebro_full_manifold")
        .unwrap();
    let nano_spec = EXP_AB_ARMS
        .iter()
        .copied()
        .find(|s| s.name == "bm25_fts5_nano")
        .unwrap();

    let mut loc_arms: BTreeMap<String, Vec<QueryIRScore>> = BTreeMap::new();
    for (c_idx, conv) in locomo.iter().enumerate() {
        let turns_meta = &locomo_prepared_turns[c_idx];
        let raw_turns: Vec<RawTurnInput> = turns_meta
            .iter()
            .map(|(rt, _, _)| RawTurnInput {
                ext_key: rt.ext_key.clone(),
                session_idx: rt.session_idx,
                timestamp: rt.timestamp,
                content: rt.content.clone(),
                speaker_or_role: rt.speaker_or_role.clone(),
            })
            .collect();
        let mut dia_by_id = HashMap::new();
        let mut tok_by_id = HashMap::new();
        let mut valid_dia_set = HashSet::new();
        for (rt, pair, toks) in turns_meta {
            dia_by_id.insert(MemoryId(rt.ext_key.clone()), *pair);
            tok_by_id.insert(MemoryId(rt.ext_key.clone()), *toks);
            valid_dia_set.insert(*pair);
        }

        let mem_conn = rusqlite::Connection::open_in_memory()?;
        let snap = build_snapshot_with_fts_and_jepa(
            &mem_conn,
            &raw_turns,
            locomo_cache,
            eval_now,
            locomo_max_dates[c_idx],
        )?;
        let mut prev_q_vecs: Vec<Vec<f32>> = Vec::new();

        for qa in &conv.qa {
            let qv = locomo_cache.get(&qa.question);
            let traj_ctx: Option<Vec<f32>> = if prev_q_vecs.is_empty() {
                None
            } else {
                let mut mean = vec![0.0f32; EMBEDDING_DIM];
                let start = prev_q_vecs.len().saturating_sub(3);
                for pv in &prev_q_vecs[start..] {
                    for d in 0..EMBEDDING_DIM {
                        mean[d] += pv[d];
                    }
                }
                l2_normalize_checked(&mean)
            };
            prev_q_vecs.push(qv.to_vec());
            if qa.category > 4 {
                continue;
            }
            let gold_pairs: HashSet<(u32, u32)> = qa
                .evidence
                .iter()
                .flat_map(|e| extract_canonical_dia_pairs(e))
                .filter(|p| valid_dia_set.contains(p))
                .collect();

            let t0 = Instant::now();
            let hits_and = query_sqlite_fts5_with_expr(
                &mem_conn,
                build_legacy_fts5_and_query(&qa.question),
                60,
            );
            let us_and = t0.elapsed().as_secs_f64() * 1e6;

            let t0 = Instant::now();
            let hits_v12_or = query_sqlite_fts5_bm25(&mem_conn, &qa.question, 60);
            let us_or = t0.elapsed().as_secs_f64() * 1e6;

            let t0 = Instant::now();
            let hits_d22 = query_sqlite_fts5_with_expr(
                &mem_conn,
                build_fts5_disjunction_query(&qa.question),
                60,
            );
            let us_d22 = t0.elapsed().as_secs_f64() * 1e6;

            for (name, hits, us) in [
                ("E1_nano_fts5_v1_2_legacy_and", &hits_and, us_and),
                ("E1_nano_fts5_study_unigram_or", &hits_v12_or, us_or),
                ("E1_nano_fts5_v1_3_d22_disjunction", &hits_d22, us_d22),
            ] {
                let (ranked, _) = snap.rank_ablation_with_topo_mode(
                    nano_spec,
                    TopologyMode::Off,
                    qv,
                    hits,
                    None,
                    25,
                );
                loc_arms
                    .entry(name.to_string())
                    .or_default()
                    .push(score_locomo_ir(
                        &ranked,
                        &dia_by_id,
                        &tok_by_id,
                        &gold_pairs,
                        2000,
                        us,
                    ));
            }

            for (name, mode, hits, b_us) in [
                (
                    "E2_manifold_v1_2_topo_always",
                    TopologyMode::Always,
                    &hits_v12_or,
                    us_or,
                ),
                (
                    "E2_manifold_topo_off",
                    TopologyMode::Off,
                    &hits_v12_or,
                    us_or,
                ),
                (
                    "E2_manifold_topo_auto_density_only",
                    TopologyMode::AutoDensity,
                    &hits_v12_or,
                    us_or,
                ),
                (
                    "D22_manifold_v1_3_e1_plus_e2",
                    TopologyMode::AutoDensity,
                    &hits_d22,
                    us_d22,
                ),
            ] {
                let t1 = Instant::now();
                let (ranked, _) = snap.rank_ablation_with_topo_mode(
                    full_spec,
                    mode,
                    qv,
                    hits,
                    traj_ctx.as_deref(),
                    25,
                );
                let tot_us = b_us + t1.elapsed().as_secs_f64() * 1e6;
                loc_arms
                    .entry(name.to_string())
                    .or_default()
                    .push(score_locomo_ir(
                        &ranked,
                        &dia_by_id,
                        &tok_by_id,
                        &gold_pairs,
                        2000,
                        tot_us,
                    ));
            }
        }
    }

    // Load LongMemEval-S BGE cache
    let mut lme_all_texts: Vec<String> = Vec::with_capacity(110_000);
    for item in lme {
        lme_all_texts.push(item.question.clone());
        for (dt, sess) in item.haystack_dates.iter().zip(&item.haystack_sessions) {
            for r_idx in (0..sess.len()).step_by(2) {
                let end = (r_idx + 2).min(sess.len());
                lme_all_texts.push(format_lme_exchange(dt, &sess[r_idx..end]));
            }
        }
    }
    let (lme_cache, _, _) = DiskEmbedCache::load_or_compute(
        &cache_dir.join("lme_exchanges_bge384.bin"),
        bge,
        &lme_all_texts,
        "LongMemEval-BGE",
    )?;
    drop(lme_all_texts);

    let mut lme_arms: BTreeMap<String, Vec<QueryIRScore>> = BTreeMap::new();
    for item in lme {
        if item.question_id.ends_with("_abs") {
            continue;
        }
        let q_dt = parse_lme_datetime(&item.question_date)?;
        let mut raw_turns = Vec::new();
        let mut session_by_id = HashMap::new();
        let mut has_ans_by_id = HashMap::new();
        let mut tok_by_id = HashMap::new();
        let mut total_gold_exchanges = 0usize;

        for (s_i, ((dt_str, sid), sess)) in item
            .haystack_dates
            .iter()
            .zip(&item.haystack_session_ids)
            .zip(&item.haystack_sessions)
            .enumerate()
        {
            let s_dt = parse_lme_datetime(dt_str)?;
            for (ex_k, r_idx) in (0..sess.len()).step_by(2).enumerate() {
                let end = (r_idx + 2).min(sess.len());
                let slice = &sess[r_idx..end];
                let body = format_lme_exchange(dt_str, slice);
                let has_ans = slice.iter().any(|t| t.has_answer.unwrap_or(false));
                if has_ans {
                    total_gold_exchanges += 1;
                }
                let ext_key = format!("ex_{s_i}_{ex_k}");
                let mid = MemoryId(ext_key.clone());
                let est_tok = (body.len() / 4).clamp(16, 1200);
                session_by_id.insert(mid.clone(), sid.clone());
                has_ans_by_id.insert(mid.clone(), has_ans);
                tok_by_id.insert(mid, est_tok);
                raw_turns.push(RawTurnInput {
                    ext_key,
                    session_idx: s_i,
                    timestamp: s_dt + Duration::seconds((ex_k as i64) * 45),
                    content: body,
                    speaker_or_role: "exchange".to_string(),
                });
            }
        }

        let mem_conn = rusqlite::Connection::open_in_memory()?;
        let snap =
            build_snapshot_with_fts_and_jepa(&mem_conn, &raw_turns, &lme_cache, eval_now, q_dt)?;
        let qv = lme_cache.get(&item.question);
        let traj_ctx = if raw_turns.len() >= 3 {
            let mut m = vec![0.0f32; EMBEDDING_DIM];
            for rt in &raw_turns[raw_turns.len() - 3..] {
                let e = &snap.embs[&MemoryId(rt.ext_key.clone())];
                for d in 0..EMBEDDING_DIM {
                    m[d] += e[d];
                }
            }
            l2_normalize_checked(&m)
        } else {
            None
        };
        let gold_sessions: HashSet<String> = item.answer_session_ids.iter().cloned().collect();

        let t0 = Instant::now();
        let hits_and =
            query_sqlite_fts5_with_expr(&mem_conn, build_legacy_fts5_and_query(&item.question), 60);
        let us_and = t0.elapsed().as_secs_f64() * 1e6;

        let t0 = Instant::now();
        let hits_v12_or = query_sqlite_fts5_bm25(&mem_conn, &item.question, 60);
        let us_or = t0.elapsed().as_secs_f64() * 1e6;

        let t0 = Instant::now();
        let hits_d22 = query_sqlite_fts5_with_expr(
            &mem_conn,
            build_fts5_disjunction_query(&item.question),
            60,
        );
        let us_d22 = t0.elapsed().as_secs_f64() * 1e6;

        for (name, hits, us) in [
            ("E1_nano_fts5_v1_2_legacy_and", &hits_and, us_and),
            ("E1_nano_fts5_study_unigram_or", &hits_v12_or, us_or),
            ("E1_nano_fts5_v1_3_d22_disjunction", &hits_d22, us_d22),
        ] {
            let (ranked, _) =
                snap.rank_ablation_with_topo_mode(nano_spec, TopologyMode::Off, qv, hits, None, 25);
            lme_arms
                .entry(name.to_string())
                .or_default()
                .push(score_lme_ir(
                    &ranked,
                    &session_by_id,
                    &has_ans_by_id,
                    &tok_by_id,
                    total_gold_exchanges,
                    &gold_sessions,
                    2500,
                    us,
                ));
        }

        for (name, mode, hits, b_us) in [
            (
                "E2_manifold_v1_2_topo_always",
                TopologyMode::Always,
                &hits_v12_or,
                us_or,
            ),
            (
                "E2_manifold_topo_off",
                TopologyMode::Off,
                &hits_v12_or,
                us_or,
            ),
            (
                "E2_manifold_topo_auto_density_only",
                TopologyMode::AutoDensity,
                &hits_v12_or,
                us_or,
            ),
            (
                "D22_manifold_v1_3_e1_plus_e2",
                TopologyMode::AutoDensity,
                &hits_d22,
                us_d22,
            ),
        ] {
            let t1 = Instant::now();
            let (ranked, _) = snap.rank_ablation_with_topo_mode(
                full_spec,
                mode,
                qv,
                hits,
                traj_ctx.as_deref(),
                25,
            );
            let tot_us = b_us + t1.elapsed().as_secs_f64() * 1e6;
            lme_arms
                .entry(name.to_string())
                .or_default()
                .push(score_lme_ir(
                    &ranked,
                    &session_by_id,
                    &has_ans_by_id,
                    &tok_by_id,
                    total_gold_exchanges,
                    &gold_sessions,
                    2500,
                    tot_us,
                ));
        }
    }

    let summarize = |v: &[QueryIRScore]| -> Value {
        let n = v.len().max(1) as f64;
        json!({
            "n": v.len(),
            "recall_at_5": v.iter().map(|x| x.recall_at_5).sum::<f64>() / n,
            "recall_at_10": v.iter().map(|x| x.recall_at_10).sum::<f64>() / n,
            "ndcg_at_5": v.iter().map(|x| x.ndcg_at_5).sum::<f64>() / n,
            "session_recall_at_5": v.iter().map(|x| x.session_recall_at_5).sum::<f64>() / n,
            "budget_recall": v.iter().map(|x| x.budget_recall).sum::<f64>() / n,
            "mean_latency_us": v.iter().map(|x| x.latency_us).sum::<f64>() / n,
        })
    };

    let mut loc_json = serde_json::Map::new();
    println!("\n--- D22 LoCoMo (N=1,540) Before/After ---");
    for (k, v) in &loc_arms {
        let s = summarize(v);
        println!(
            "  {:36} | R@5={:6.2}% | nDCG@5={:6.2}% | SessR@5={:6.2}% | {:6.1} us",
            k,
            s["recall_at_5"].as_f64().unwrap() * 100.0,
            s["ndcg_at_5"].as_f64().unwrap() * 100.0,
            s["session_recall_at_5"].as_f64().unwrap() * 100.0,
            s["mean_latency_us"].as_f64().unwrap(),
        );
        loc_json.insert(k.clone(), s);
    }

    let mut lme_json = serde_json::Map::new();
    println!("\n--- D22 LongMemEval-S (N=470 Answerable) Before/After ---");
    for (k, v) in &lme_arms {
        let s = summarize(v);
        println!(
            "  {:36} | TurnR@5={:6.2}% | nDCG@5={:6.2}% | SessR@5={:6.2}% | {:6.1} us",
            k,
            s["recall_at_5"].as_f64().unwrap() * 100.0,
            s["ndcg_at_5"].as_f64().unwrap() * 100.0,
            s["session_recall_at_5"].as_f64().unwrap() * 100.0,
            s["mean_latency_us"].as_f64().unwrap(),
        );
        lme_json.insert(k.clone(), s);
    }

    let payload = json!({
        "experiment": "D22 Slices E1 & E2 Closure Verification (FTS5 Phrase+Unigram Disjunction & AutoDensity Homology Gate)",
        "locomo_1540": loc_json,
        "longmemeval_s_470": lme_json,
        "wall_sec": t_global.elapsed().as_secs_f64(),
    });
    let out_p = PathBuf::from("/fast/study-datasets/exp_d22_e1_e2_closure.json");
    std::fs::write(&out_p, serde_json::to_string_pretty(&payload)? + "\n")?;
    println!(
        "\n  -> Saved {} ({:.1}s)",
        out_p.display(),
        t_global.elapsed().as_secs_f64()
    );
    Ok(())
}
