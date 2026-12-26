//! Sub-millisecond Maximal Marginal Relevance (`MMR`) extractive sentence synthesizer
//! and structured telemetry card formatter (`Slice B0`, `RFC-BROCA-01` §2.3).
//!
//! Serves three permanent roles:
//! 1. `23 MB` Nano-tier (`CEREBRO_EMBED_MODEL=""`) zero-LLM answer synthesis.
//! 2. `Wernicke-1.5M` reflex fast-path when `Broca-32M` is absent or `detail == "extractive"`.
//! 3. Verifiable citation builder (`CitationChip`) mapping recalled `MemoryNode` wire payloads.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::ops::round3;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CitationChip {
    pub id: String,
    pub memory_type: String,
    pub layer: String,
    pub score: f64,
    pub preview: String,
}

fn extract_iso_date(mem: &Value) -> Option<String> {
    let ts = mem["created_at"].as_str()?;
    let b = ts.as_bytes();
    if b.len() >= 10 && b[4] == b'-' && b[7] == b'-' {
        Some(ts[..10].to_string())
    } else {
        None
    }
}

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "that", "this", "with", "from", "what", "when", "where", "which", "who",
    "how", "why", "are", "was", "were", "been", "have", "has", "had", "about", "into", "over",
    "under", "our", "your", "their", "did", "does", "can", "could", "should", "would", "will",
];

fn keyword_set(text: &str) -> HashSet<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .map(|w| w.trim().to_ascii_lowercase())
        .filter(|w| w.len() >= 2 && !STOPWORDS.contains(&w.as_str()))
        .collect()
}

fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f32;
    let union = a.union(b).count() as f32;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

fn split_sentences(content: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim().trim_start_matches(['-', '*', '•', '#']).trim();
        if trimmed.len() < 8 {
            continue;
        }
        let mut start = 0usize;
        let bytes = trimmed.as_bytes();
        for (idx, c) in trimmed.char_indices() {
            if matches!(c, '.' | '!' | '?') {
                let next_is_break =
                    idx + c.len_utf8() >= bytes.len() || bytes[idx + c.len_utf8()] == b' ';
                if next_is_break {
                    let seg = trimmed[start..idx + c.len_utf8()].trim();
                    if seg.len() >= 8 {
                        out.push(seg.to_string());
                    }
                    start = idx + c.len_utf8();
                }
            }
        }
        if start < trimmed.len() {
            let tail = trimmed[start..].trim();
            if tail.len() >= 8 {
                out.push(tail.to_string());
            }
        }
    }
    if out.is_empty() && !content.trim().is_empty() {
        out.push(content.trim().chars().take(220).collect());
    }
    out
}

fn short_id(id: &str) -> &str {
    &id[..id.len().min(8)]
}

/// Extract citations and synthesize a concise grounded digest via Maximal Marginal Relevance
/// ($\lambda_{\text{MMR}} = 0.70$, suppressing duplicate facts across overlapping memories).
pub fn synthesize_mmr_from_recall_array(
    question: &str,
    recall_items: &[Value],
    max_bullets: usize,
    lambda: f32,
) -> (String, Vec<CitationChip>) {
    if recall_items.is_empty() {
        return (
            format!(
                "No stored memories matched '{}'.",
                question.trim().chars().take(96).collect::<String>()
            ),
            Vec::new(),
        );
    }

    let q_terms = keyword_set(question);
    let mut citations = Vec::new();
    let mut cite_dates: Vec<Option<String>> = Vec::new();
    struct Candidate {
        cite_idx: usize,
        sentence: String,
        terms: HashSet<String>,
        relevance: f32,
    }
    let mut cands = Vec::new();

    for item in recall_items.iter().take(6) {
        let mem = if item.get("memory").is_some() {
            &item["memory"]
        } else {
            item
        };
        let id = mem["id"]
            .as_str()
            .or_else(|| mem["memory_id"].as_str())
            .unwrap_or("")
            .to_string();
        if id.is_empty() {
            continue;
        }
        let mtype = mem["memory_type"].as_str().unwrap_or("memory").to_string();
        let layer = mem["layer"].as_str().unwrap_or("working").to_string();
        let score = item["score"]
            .as_f64()
            .or_else(|| mem["salience"].as_f64())
            .unwrap_or(0.5);
        let body = mem["content"]
            .as_str()
            .or_else(|| mem["caption"].as_str())
            .or_else(|| mem["content_head"].as_str())
            .unwrap_or("");
        let preview: String = body.chars().take(120).collect();
        let cite_idx = citations.len();
        cite_dates.push(extract_iso_date(mem));
        citations.push(CitationChip {
            id,
            memory_type: mtype,
            layer,
            score: round3(score as f32),
            preview,
        });

        for sent in split_sentences(body).into_iter().take(6) {
            let terms = keyword_set(&sent);
            let overlap = if q_terms.is_empty() {
                0.0
            } else {
                (q_terms.intersection(&terms).count() as f32) / (q_terms.len() as f32)
            };
            let rel = 0.60 * overlap + 0.40 * (score as f32);
            cands.push(Candidate {
                cite_idx,
                sentence: sent,
                terms,
                relevance: rel,
            });
        }
    }

    if cands.is_empty() {
        return (
            "Matched memories contained no extractable text.".to_string(),
            citations,
        );
    }

    let cap = max_bullets.clamp(1, 6);
    let mut selected_indices: Vec<usize> = Vec::with_capacity(cap);
    while selected_indices.len() < cap && selected_indices.len() < cands.len() {
        let mut best_i: Option<usize> = None;
        let mut best_mmr = f32::NEG_INFINITY;
        for (i, c) in cands.iter().enumerate() {
            if selected_indices.contains(&i) {
                continue;
            }
            let max_sim = selected_indices
                .iter()
                .map(|&j| jaccard(&c.terms, &cands[j].terms))
                .fold(0.0f32, f32::max);
            let mmr = lambda * c.relevance - (1.0 - lambda) * max_sim;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_i = Some(i);
            }
        }
        if let Some(win) = best_i {
            selected_indices.push(win);
        } else {
            break;
        }
    }

    let mut lines = Vec::with_capacity(selected_indices.len());
    for idx in selected_indices {
        let c = &cands[idx];
        let chip = &citations[c.cite_idx];
        let snippet: String = if c.sentence.chars().count() > 220 {
            let mut s: String = c.sentence.chars().take(220).collect();
            s.push('…');
            s
        } else {
            c.sentence.clone()
        };
        if let Some(ref ymd) = cite_dates[c.cite_idx] {
            lines.push(format!(
                "- {} `[#{} · {} · {}]`",
                snippet,
                short_id(&chip.id),
                ymd,
                chip.memory_type
            ));
        } else {
            lines.push(format!(
                "- {} `[#{} · {} · {}]`",
                snippet,
                short_id(&chip.id),
                chip.memory_type,
                chip.layer
            ));
        }
    }

    (lines.join("\n"), citations)
}

/// Format structured analytics/telemetry responses (`cortex_stats`, `memory_health`, `dream_status`,
/// `list_intentions`, `list_episodes`) into a concise natural-language summary.
pub fn summarize_tool_output(tool: &str, out: &Value) -> String {
    match tool {
        "cortex_stats" => {
            let mems = out["total_memories"].as_u64().unwrap_or(0);
            let links = out["total_links"].as_u64().unwrap_or(0);
            let cavs = out["topology"]["unconed_cavities"].as_u64();
            let bridges = out["platonic"]["bridges_loaded"]
                .as_array()
                .map(Vec::len)
                .unwrap_or(0);
            match cavs {
                Some(c) => format!(
                    "Brain holds {mems} memories and {links} associative links ({c} unconed topological cavities, {bridges} Stiefel bridges loaded)."
                ),
                None => format!("Brain holds {mems} memories and {links} associative links."),
            }
        }
        "memory_health" => {
            let total = out["total_memories"]
                .as_u64()
                .or_else(|| out["memories"]["total"].as_u64())
                .unwrap_or(0);
            let comps = out["graph"]["components"].as_u64().unwrap_or(0);
            let iso = out["graph"]["isolated_memories"].as_u64().unwrap_or(0);
            format!(
                "Memory health: {total} active memories across {comps} graph components ({iso} isolated nodes)."
            )
        }
        "dream_status" => {
            if out["status"].as_str() == Some("no_cycles_run") {
                "No dream consolidation cycles have been recorded yet.".to_string()
            } else {
                let phases = out["phases"].as_array().map(Vec::len).unwrap_or(0);
                let ok = out["success"].as_bool().unwrap_or(true);
                format!("Last dream cycle ran {phases} phases (success={ok}).")
            }
        }
        "list_intentions" => {
            let arr = out.as_array().map(Vec::as_slice).unwrap_or(&[]);
            if arr.is_empty() {
                "No open prospective intentions in scope.".to_string()
            } else {
                let items: Vec<String> = arr
                    .iter()
                    .take(5)
                    .map(|n| {
                        let id = n["id"].as_str().unwrap_or("");
                        let head = n["content_head"].as_str().unwrap_or("");
                        format!(
                            "- `[#{}]` {}",
                            short_id(id),
                            head.chars().take(110).collect::<String>()
                        )
                    })
                    .collect();
                format!("Open intentions ({}):\n{}", arr.len(), items.join("\n"))
            }
        }
        _ => {
            if let Some(arr) = out.as_array() {
                format!("{tool} returned {} item(s).", arr.len())
            } else {
                let s = out.to_string();
                if s.chars().count() > 260 {
                    let mut cut: String = s.chars().take(260).collect();
                    cut.push('…');
                    cut
                } else {
                    s
                }
            }
        }
    }
}
