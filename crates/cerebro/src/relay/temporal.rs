//! Hippocampal Temporal-Recency Gate (`crates/cerebro/src/relay/temporal.rs`).
//!
//! Bridges two natural properties of ACT-R / FSRS + cosine vector retrieval during
//! conversational `"Ask Cortex"` and `--profile=slm` `cerebro_ask` queries:
//! 1. **Veteran Rehearsal Dominance:** Older memories with `access_count >= 10` and `fsrs_stability = 365d`
//!    enjoy a high permanent ACT-R/FSRS floor over freshly stored `access_count = 0` memories.
//!    When a query explicitly carries a temporal-recency cue (`"recently"`, `"latest"`, `"this week"`),
//!    we over-fetch semantic candidates (`top_k = 30`), supplement recent scoped topic matches,
//!    and re-rank with a smooth exponential recency factor ($\tau_{1/2} = 10\text{ days}$).
//! 2. **Pure Chronological Check-Ins:** Words like `"tonight"`, `"today"`, or `"recently"` do not
//!    appear inside stored memory prose — they live in `created_at`. When a query has a recency
//!    cue and zero narrow subject nouns (`"What did we work on tonight?"`), we harvest the newest
//!    scoped memories directly by `created_at DESC`.

use chrono::{DateTime, Utc};

use crate::models::MemoryNode;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TemporalRecencyIntent {
    /// Standard atemporal semantic/graph query — keep 100% standard ACT-R + FSRS + vector ranking.
    None,
    /// Subject noun(s) + explicit recency cue (e.g. `"What have we worked on recently in Imaginarium?"`).
    TopicWithRecency {
        lookback_hours: i64,
        topic_terms: Vec<String>,
    },
    /// Pure chronological check-in with no narrow subject noun (e.g. `"What did we work on tonight?"`).
    PureChronological { lookback_hours: i64 },
}

const IMMEDIATE_PHRASES: &[&str] = &[
    "just now",
    "this evening",
    "this morning",
    "last hour",
    "last few hours",
    "right now",
    "i kveld",
    "i natt",
    "i dag",
    "akkurat nå",
    "akkurat na",
];

const IMMEDIATE_WORDS: &[&str] = &["tonight", "today", "nettopp"];

const RECENT_PHRASES: &[&str] = &[
    "most recent",
    "last session",
    "this week",
    "last few days",
    "up to now",
    "where was i",
    "what was i working on",
    "what have we worked on",
    "what did we work on",
    "what have we been working on",
    "i går",
    "i gar",
];

const RECENT_WORDS: &[&str] = &[
    "recently",
    "recent",
    "lately",
    "latest",
    "newest",
    "yesterday",
    "nylig",
    "siste",
];

const TEMPORAL_GENERIC_WORDS: &[&str] = &[
    "what",
    "when",
    "where",
    "which",
    "who",
    "whom",
    "whose",
    "how",
    "why",
    "did",
    "does",
    "do",
    "have",
    "has",
    "had",
    "was",
    "were",
    "are",
    "is",
    "be",
    "been",
    "being",
    "we",
    "you",
    "i",
    "me",
    "my",
    "our",
    "us",
    "the",
    "a",
    "an",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "with",
    "about",
    "from",
    "by",
    "and",
    "or",
    "as",
    "into",
    "over",
    "up",
    "out",
    "any",
    "all",
    "some",
    "that",
    "this",
    "these",
    "those",
    "it",
    "its",
    "there",
    "here",
    "work",
    "worked",
    "working",
    "done",
    "doing",
    "build",
    "built",
    "building",
    "ship",
    "shipped",
    "shipping",
    "make",
    "made",
    "making",
    "cook",
    "cooked",
    "cooking",
    "happen",
    "happened",
    "happening",
    "going",
    "went",
    "memory",
    "memories",
    "note",
    "notes",
    "session",
    "sessions",
    "stuff",
    "things",
    "thing",
    "progress",
    "update",
    "updates",
    "summary",
    "recap",
    "status",
    "current",
    "tell",
    "show",
    "give",
    "list",
    "dig",
    "dug",
    "get",
    "got",
    "find",
    "check",
    "tonight",
    "today",
    "just",
    "now",
    "evening",
    "morning",
    "night",
    "last",
    "hour",
    "hours",
    "few",
    "right",
    "recently",
    "recent",
    "lately",
    "latest",
    "newest",
    "most",
    "yesterday",
    "week",
    "days",
    "day",
    "time",
    "ago",
    "new",
    "hva",
    "har",
    "vi",
    "jobbet",
    "med",
    "kveld",
    "natt",
    "dag",
    "nylig",
    "siste",
    "sist",
    "går",
    "gar",
    "akkurat",
    "nå",
    "na",
    "nettopp",
    "gjort",
    "gjorde",
];

/// Pure classifier detecting explicit temporal-recency intent and remaining topic nouns.
pub fn classify_temporal_recency_intent(query: &str) -> TemporalRecencyIntent {
    let low = query.trim().to_lowercase();
    if low.is_empty() {
        return TemporalRecencyIntent::None;
    }

    let words: Vec<&str> = low
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|w| !w.is_empty())
        .collect();

    let is_immediate = IMMEDIATE_PHRASES.iter().any(|p| low.contains(p))
        || words.iter().any(|w| IMMEDIATE_WORDS.contains(w));
    let is_recent = RECENT_PHRASES.iter().any(|p| low.contains(p))
        || words.iter().any(|w| RECENT_WORDS.contains(w));

    if !is_immediate && !is_recent {
        return TemporalRecencyIntent::None;
    }

    let lookback_hours = if is_immediate { 36 } else { 168 };

    let mut topic_terms = Vec::new();
    for &w in &words {
        let has_digit = w.chars().any(|c| c.is_ascii_digit());
        if (has_digit || w.chars().count() >= 3) && !TEMPORAL_GENERIC_WORDS.contains(&w) {
            let owned = w.to_string();
            if !topic_terms.contains(&owned) {
                topic_terms.push(owned);
            }
        }
    }

    if topic_terms.is_empty() {
        TemporalRecencyIntent::PureChronological { lookback_hours }
    } else {
        TemporalRecencyIntent::TopicWithRecency {
            lookback_hours,
            topic_terms,
        }
    }
}

/// Smooth Hippocampal recency re-ranking score (`[0.0, 1.0]`, $\tau_{1/2} = 10\text{ days}$)
/// blending `base_score`, exponential `created_at` freshness, and on-topic keyword confirmation.
pub fn recency_rerank_score(
    base_score: f32,
    created_at: DateTime<Utc>,
    now: DateTime<Utc>,
    topic_hit: bool,
) -> f32 {
    let age_secs = (now - created_at).num_seconds().max(0) as f64;
    let age_days = age_secs / 86_400.0;
    // 10-day half-life (`tau = 10 / ln(2) ≈ 14.427 days`):
    // - 0..1d old: decay ≈ 0.93..1.00
    // - 10d old:   decay = 0.50
    // - 150d old:  decay ≈ 0.00003
    let tau = 10.0 / std::f64::consts::LN_2;
    let freshness = (-age_days / tau).exp() as f32;
    let base_clamped = if base_score.is_finite() {
        base_score.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let topic_bonus = if topic_hit { 0.10 } else { 0.0 };
    (0.55 * base_clamped + 0.35 * freshness + topic_bonus).clamp(0.0, 1.0)
}

/// True when `node` matches at least one extracted `topic_terms` token across `content` or `tags`.
pub fn node_matches_topic_terms(node: &MemoryNode, topic_terms: &[String]) -> bool {
    if topic_terms.is_empty() {
        return true;
    }
    let body_low = node.content.to_lowercase();
    topic_terms.iter().any(|term| {
        body_low.contains(term.as_str())
            || node
                .tags
                .iter()
                .any(|t| t.to_lowercase().contains(term.as_str()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    #[test]
    fn classifies_atemporal_topic_recency_and_pure_chronological_queries() {
        assert_eq!(
            classify_temporal_recency_intent(
                "How does Stiefel Procrustes align CLIP 1536d vision patches?"
            ),
            TemporalRecencyIntent::None
        );
        assert_eq!(
            classify_temporal_recency_intent("What is the boiling point of unobtanium on Jupiter?"),
            TemporalRecencyIntent::None
        );

        assert_eq!(
            classify_temporal_recency_intent("What did we work on tonight?"),
            TemporalRecencyIntent::PureChronological { lookback_hours: 36 }
        );
        assert_eq!(
            classify_temporal_recency_intent("Hva har vi jobbet med i kveld?"),
            TemporalRecencyIntent::PureChronological { lookback_hours: 36 }
        );
        assert_eq!(
            classify_temporal_recency_intent("What have we worked on recently?"),
            TemporalRecencyIntent::PureChronological {
                lookback_hours: 168
            }
        );

        assert_eq!(
            classify_temporal_recency_intent("What have we worked on recently in Imaginarium?"),
            TemporalRecencyIntent::TopicWithRecency {
                lookback_hours: 168,
                topic_terms: vec!["imaginarium".to_string()],
            }
        );
        assert_eq!(
            classify_temporal_recency_intent("Show me our latest Broca 5090 benchmarks"),
            TemporalRecencyIntent::TopicWithRecency {
                lookback_hours: 168,
                topic_terms: vec![
                    "broca".to_string(),
                    "5090".to_string(),
                    "benchmarks".to_string()
                ],
            }
        );
    }

    #[test]
    fn recency_rerank_promotes_fresh_topic_hit_ahead_of_five_month_veteran() {
        let now = Utc::now();
        let july_veteran = recency_rerank_score(0.74, now - Duration::days(151), now, true);
        let dec_fresh_hit = recency_rerank_score(0.58, now - Duration::days(1), now, true);
        let tonight_off_topic = recency_rerank_score(0.32, now - Duration::hours(2), now, false);

        assert!(
            dec_fresh_hit > july_veteran + 0.20,
            "fresh Dec topic hit ({dec_fresh_hit}) must outrank 151d July veteran ({july_veteran})"
        );
        assert!(
            dec_fresh_hit > tonight_off_topic,
            "fresh on-topic hit ({dec_fresh_hit}) must outrank off-topic tonight memory ({tonight_off_topic})"
        );
    }
}
