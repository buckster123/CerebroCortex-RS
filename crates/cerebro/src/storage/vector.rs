use std::sync::Arc;

use anyhow::Result;
use rusqlite::params;
#[cfg(feature = "embeddings")]
use rusqlite::OptionalExtension;
use tokio::sync::Mutex;

use crate::{
    storage::{
        ann::{parse_canonical_scope_sql, AnnIndexHandle},
        SqliteStore,
    },
    types::MemoryId,
};

/// Lock-free embedder handle (`CB-007` / `CB-019` / `M-18` / `D18`).
///
/// Wraps pure-Rust `cerebro_infer::BgeSmallEncoder` when the default `embeddings`
/// Cargo feature is enabled, and degrades cleanly when compiled with
/// `--no-default-features` for Nano / FTS5-only builds.
#[derive(Clone)]
pub struct EmbedderHandle {
    #[cfg(feature = "embeddings")]
    inner: cerebro_infer::BgeSmallEncoder,
}

impl EmbedderHandle {
    #[cfg(feature = "embeddings")]
    pub fn from_bge_encoder(inner: cerebro_infer::BgeSmallEncoder) -> Self {
        Self { inner }
    }

    #[cfg(feature = "embeddings")]
    pub fn bge_encoder(&self) -> &cerebro_infer::BgeSmallEncoder {
        &self.inner
    }

    /// True when the active embedder uses unrotated `384d` `BAAI/bge-small-en-v1.5` token geometry.
    pub fn is_standard_bge_small(&self) -> bool {
        #[cfg(feature = "embeddings")]
        {
            self.inner.is_standard_bge_small_backbone()
        }
        #[cfg(not(feature = "embeddings"))]
        {
            false
        }
    }

    /// Single-pass encoding returning both L2-normalized `[CLS]` and pre-pool `[L, H]` token states (`B1`).
    #[cfg(feature = "embeddings")]
    pub async fn encode_tokens_and_cls(
        &self,
        text: String,
    ) -> Result<cerebro_infer::EncodedTextSequence> {
        let inner = self.inner.clone();
        tokio::task::spawn_blocking(move || {
            inner
                .encode_tokens_and_cls(&text)
                .map_err(anyhow::Error::from)
        })
        .await?
    }

    /// Run single-text embedding on `spawn_blocking` without holding storage locks.
    pub async fn embed_one(&self, text: String) -> Result<Vec<f32>> {
        #[cfg(feature = "embeddings")]
        {
            let inner = self.inner.clone();
            tokio::task::spawn_blocking(move || inner.embed_one(&text).map_err(anyhow::Error::from))
                .await?
        }
        #[cfg(not(feature = "embeddings"))]
        {
            let _ = text;
            anyhow::bail!("compiled without `embeddings` feature")
        }
    }

    /// Run batched text embeddings on `spawn_blocking` without holding storage locks.
    pub async fn embed_batch(&self, texts: Vec<String>) -> Result<Vec<Vec<f32>>> {
        #[cfg(feature = "embeddings")]
        {
            let inner = self.inner.clone();
            tokio::task::spawn_blocking(move || {
                inner.embed_batch(&texts).map_err(anyhow::Error::from)
            })
            .await?
        }
        #[cfg(not(feature = "embeddings"))]
        {
            let _ = texts;
            anyhow::bail!("compiled without `embeddings` feature")
        }
    }
}

/// Vector similarity search via pure-Rust `cerebro-ann` (`RaBitQ + Separated Q8_0`, `D23`)
/// + FTS5 BM25 keyword fallback (`D4`, `D22` `E1`).
///
/// Vector queries clone an immutable `Arc<ScopedAnnState>` snapshot and execute completely
/// outside `tokio::sync::Mutex<rusqlite::Connection>`, fusing `VisibilityScope` (`D5`)
/// directly as a Stage-1a bitwise mask.
///
/// Embeddings: pure-Rust `cerebro-infer` `BAAI/bge-small-en-v1.5` (`D18`) — 384-dim f32.
/// Initialized lazily via `infer_hub`; if the model cannot be loaded (offline first
/// run without cached weights, or `--no-default-features`), `embedder` stays `None`
/// and FTS5 is the sole search path (`D4`).
pub struct VectorStore {
    conn: Arc<Mutex<rusqlite::Connection>>,
    ann: AnnIndexHandle,
    embedder: Option<EmbedderHandle>,
    pub vec_available: bool,
}

impl VectorStore {
    pub async fn new(sqlite: &SqliteStore, embed_model: &str) -> Result<Self> {
        let conn = sqlite.shared_conn();
        let ann = sqlite.ann_handle();
        let vec_available = sqlite.vec_available;

        // Initialize `cerebro-infer` BGE-small unless `embed_model` is empty (skipped in tests)
        // or the crate was built without the `embeddings` feature (`D4` / `D18`).
        #[cfg(feature = "embeddings")]
        let embedder = if embed_model.is_empty() {
            None
        } else {
            match crate::infer_hub::load_bge_small_encoder(embed_model).await {
                Ok(inner) => {
                    tracing::info!(
                        "cerebro-infer BGE model loaded: {embed_model} (simd={:?})",
                        cerebro_infer::active_simd_backend()
                    );
                    Some(EmbedderHandle { inner })
                }
                Err(e) => {
                    tracing::warn!(
                        "cerebro-infer init failed ({e}) — embedding disabled, FTS5 only"
                    );
                    None
                }
            }
        };

        #[cfg(not(feature = "embeddings"))]
        let embedder = {
            if !embed_model.is_empty() {
                tracing::info!(
                    "cerebro compiled without `embeddings` feature — degrading to FTS5-only"
                );
            }
            None
        };

        Ok(Self {
            conn,
            ann,
            embedder,
            vec_available,
        })
    }

    /// `/stats.ann` telemetry payload (`CHARTER.md` `D12` / `J-S5` sibling block).
    pub fn ann_telemetry_json(&self) -> serde_json::Value {
        self.ann.telemetry_json()
    }

    /// Embed a query/goal string without persisting it (`None` when in FTS-only / Nano mode).
    pub async fn embed_text(&self, content: &str) -> Option<Vec<f32>> {
        let embedder = self.embedder.as_ref()?;
        embedder.embed_one(content.to_string()).await.ok()
    }

    /// Embed content and persist the vector into `memories.embedding`, `memories_ann`,
    /// and the in-memory lock-free `RabitqIndex` snapshot (`D1`, `D23`).
    pub async fn embed_and_store(&self, memory_id: &MemoryId, content: &str) -> Result<Vec<f32>> {
        let Some(ref embedder) = self.embedder else {
            return Ok(vec![]);
        };

        let embedding = embedder.embed_one(content.to_string()).await?;
        self.store_raw_embedding(memory_id, &embedding).await?;
        Ok(embedding)
    }

    /// Store a pre-computed embedding (for testing / offline ingestion) into
    /// `memories.embedding`, `memories_ann`, and the lock-free `RabitqIndex` snapshot.
    pub async fn store_raw_embedding(&self, memory_id: &MemoryId, embedding: &[f32]) -> Result<()> {
        let blob = vec_to_blob(embedding);
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        tx.execute(
            "UPDATE memories SET embedding = ?1 WHERE id = ?2",
            params![blob, memory_id.0],
        )?;
        #[cfg(feature = "embeddings")]
        let pending_ann = if self.vec_available {
            let row_opt: Option<(i64, String, Option<String>)> = tx
                .query_row(
                    "SELECT rowid, visibility, agent_id \
                     FROM memories WHERE id = ?1 AND deleted_at IS NULL",
                    params![memory_id.0],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()?;
            if let Some((rowid, vis_s, agent_opt)) = row_opt {
                let vis = crate::storage::ann::parse_visibility_str(&vis_s);
                self.ann
                    .persist_in_tx(&tx, rowid, &memory_id.0, vis, agent_opt, embedding)?
            } else {
                None
            }
        } else {
            None
        };
        tx.commit()?;
        #[cfg(feature = "embeddings")]
        if let Some(pending) = pending_ann {
            self.ann.apply_committed_upsert(pending)?;
        }
        Ok(())
    }

    // ── CLIP visual recall (search_vision) ──────────────────────────────────
    // A separate 512-dim CLIP image-vector space (distinct from the 384-dim bge
    // text store above). Stored in the plain `vision_embeddings` row table; recall
    // is brute-force cosine in Rust (image counts are modest). The embedding itself
    // is computed by the caller (`cerebro::vision` CLIP towers) — this layer only
    // persists + ranks, so the store stays embedder-agnostic.

    /// Persist (or replace) a memory's CLIP image embedding + source path.
    pub async fn store_vision_embedding(
        &self,
        memory_id: &MemoryId,
        embedding: &[f32],
        image_path: Option<&str>,
    ) -> Result<()> {
        let blob = vec_to_blob(embedding);
        let now = chrono::Utc::now().to_rfc3339();
        let path = image_path.map(|s| s.to_string());
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO vision_embeddings (memory_id, embedding, image_path, created_at) \
             VALUES (?1, ?2, ?3, ?4) \
             ON CONFLICT(memory_id) DO UPDATE SET embedding=?2, image_path=?3, created_at=?4",
            params![memory_id.0, blob, path, now],
        )?;
        Ok(())
    }

    /// Brute-force cosine search over stored CLIP image vectors, joined against
    /// `memories` so soft-deleted and out-of-scope images never starve `k` (`H-04` / `PF-09`).
    pub async fn vision_search(
        &self,
        query: &[f32],
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
    ) -> Result<Vec<(MemoryId, f32, Option<String>)>> {
        if k == 0 || query.is_empty() {
            return Ok(Vec::new());
        }
        let expected_bytes = std::mem::size_of_val(query) as i64;
        let conn = self.conn.lock().await;
        let sql = format!(
            "SELECT ve.memory_id, ve.embedding, ve.image_path \
             FROM vision_embeddings ve \
             JOIN memories m ON m.id = ve.memory_id \
             WHERE {scope_sql} AND m.deleted_at IS NULL AND length(ve.embedding) = ?"
        );
        let mut dp: Vec<&dyn rusqlite::ToSql> = scope_params
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        dp.push(&expected_bytes);
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), |row| {
            let id: String = row.get(0)?;
            let blob: Vec<u8> = row.get(1)?;
            let path: Option<String> = row.get(2)?;
            Ok((id, blob, path))
        })?;
        let mut scored: Vec<(MemoryId, f32, Option<String>)> = Vec::new();
        for r in rows {
            let (id, blob, path) = r?;
            let sim = cosine(query, &blob_to_vec(&blob));
            scored.push((MemoryId(id), sim, path));
        }
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        Ok(scored)
    }

    /// Direct cosine KNN over `memory_vectors` given an already-computed 384-dim
    /// vector (`PF-05` — also powers Micro-JEPA latent phantom-hop queries in `J2`).
    pub async fn search_by_vector(
        &self,
        query_vec: &[f32],
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
    ) -> Result<Vec<(MemoryId, f32)>> {
        if !self.vec_available || k == 0 {
            return Ok(Vec::new());
        }
        self.vec_search_blob(query_vec, k, scope_sql, scope_params)
            .await
    }

    /// Return top-k most similar memory IDs.
    ///
    /// When vec0 is available and the embedder is initialized, runs cosine-distance
    /// KNN in sqlite-vec (over-fetches 5× then filters by scope) and fuses any
    /// FTS5 BM25 lexical hits via Reciprocal Rank Fusion (`D22` Slice `E1`).
    /// Falls back to FTS5 BM25 keyword search otherwise.
    pub async fn search(
        &self,
        query: &str,
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
    ) -> Result<Vec<(MemoryId, f32)>> {
        if self.vec_available {
            if let Some(ref embedder) = self.embedder {
                let vec_results = self
                    .vec_search(query, k, scope_sql, scope_params, embedder.clone())
                    .await?;
                if !vec_results.is_empty() {
                    let fts_results = self
                        .fts5_search(query, k.min(64), scope_sql, scope_params)
                        .await
                        .unwrap_or_default();
                    return Ok(fuse_vec_and_fts_rrf(vec_results, fts_results, k));
                }
                // vec0 returned nothing (e.g. no embeddings stored yet) — fall through to FTS5
            }
        }
        self.fts5_search(query, k, scope_sql, scope_params).await
    }

    /// `search` with a caller-supplied query embedding (CB-019): this method
    /// NEVER embeds — the caller computes the vector lock-free *before* taking
    /// the storage guard (see `CerebroCortex::embed_lockfree`), so query
    /// inference can't stall writers for the embed duration. `None` (no
    /// embedder, or the embed failed upstream) → straight to FTS5.
    /// When `query_vec` is `Some`, also blends FTS5 BM25 lexical RRF hits (`D22` Slice `E1`).
    pub async fn search_seeded(
        &self,
        query: &str,
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
        query_vec: Option<&[f32]>,
    ) -> Result<Vec<(MemoryId, f32)>> {
        if self.vec_available {
            if let Some(qv) = query_vec {
                let vec_results = self.vec_search_blob(qv, k, scope_sql, scope_params).await?;
                if !vec_results.is_empty() {
                    let fts_results = self
                        .fts5_search(query, k.min(64), scope_sql, scope_params)
                        .await
                        .unwrap_or_default();
                    return Ok(fuse_vec_and_fts_rrf(vec_results, fts_results, k));
                }
                // vec0 returned nothing (e.g. no embeddings stored yet) — fall through to FTS5
            }
        }
        self.fts5_search(query, k, scope_sql, scope_params).await
    }

    /// Clone of the embedder handle so callers can run inference WITHOUT any
    /// storage lock held (CB-007/CB-019). `None` on the FTS5-only tier.
    pub fn embedder_handle(&self) -> Option<EmbedderHandle> {
        self.embedder.clone()
    }

    pub fn is_vec_available(&self) -> bool {
        self.vec_available
    }
    pub fn is_embedder_loaded(&self) -> bool {
        self.embedder.is_some()
    }

    // -----------------------------------------------------------------------
    // Private helpers
    // -----------------------------------------------------------------------

    async fn vec_search(
        &self,
        query: &str,
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
        embedder: EmbedderHandle,
    ) -> Result<Vec<(MemoryId, f32)>> {
        let query_vec = embedder.embed_one(query.to_string()).await?;
        self.vec_search_blob(&query_vec, k, scope_sql, scope_params)
            .await
    }

    /// Lock-free `cerebro-ann` (`RaBitQ + Separated Q8_0`) cosine KNN search (`D23`).
    ///
    /// For all canonical `VisibilityScope::sql_filter()` scopes, executes 100% in RAM
    /// with **zero `tokio::sync::Mutex<rusqlite::Connection>` lock acquisition**.
    async fn vec_search_blob(
        &self,
        query_vec: &[f32],
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
    ) -> Result<Vec<(MemoryId, f32)>> {
        if k == 0 || !self.vec_available {
            return Ok(Vec::new());
        }
        if let Some(scope) = parse_canonical_scope_sql(scope_sql, scope_params) {
            return Ok(self.ann.search_scoped(query_vec, k, &scope));
        }

        // Custom-SQL fallback (in case an external caller passes non-canonical WHERE clauses):
        // rank candidates in lock-free RAM first, then filter surviving IDs against `memories`.
        let candidates = self
            .ann
            .search_unfiltered(query_vec, k.saturating_mul(5).max(64));
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = vec!["?"; candidates.len()].join(", ");
        let sql = format!(
            "SELECT id FROM memories WHERE id IN ({placeholders}) AND {scope_sql} AND deleted_at IS NULL"
        );
        let conn = self.conn.lock().await;
        let mut dyn_params: Vec<&dyn rusqlite::ToSql> = candidates
            .iter()
            .map(|(mid, _)| &mid.0 as &dyn rusqlite::ToSql)
            .collect();
        for s in scope_params {
            dyn_params.push(s);
        }
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dyn_params.as_slice(), |r| r.get::<_, String>(0))?;
        let mut allowed = std::collections::HashSet::with_capacity(candidates.len());
        for r in rows {
            allowed.insert(r?);
        }
        Ok(candidates
            .into_iter()
            .filter(|(mid, _)| allowed.contains(&mid.0))
            .take(k)
            .collect())
    }

    /// Public FTS5 BM25 disjunction keyword search (`D4`, `D22` Slice `E1`).
    ///
    /// Replaces stock whitespace boolean-`AND` quoting with source-contiguous quoted
    /// content bigrams (`<= 5`) + stopword-filtered quoted unigrams (`<= 24`) joined
    /// by `OR` and ranked by column-weighted Okapi `bm25(memories_fts, 0.0, 1.0, 0.1)`
    /// (`10:1` `content:tags` priority across `memories_fts(id UNINDEXED, content, tags)`).
    pub async fn fts5_search(
        &self,
        query: &str,
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
    ) -> Result<Vec<(MemoryId, f32)>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let Some(safe_query) = build_fts5_disjunction_query(query) else {
            return Ok(Vec::new());
        };
        let k_i64 = k as i64;

        // CB-014 + D22 Slice E1: surface column-weighted FTS5 `bm25(memories_fts, 0.0, 1.0, 0.1)`
        // (`id UNINDEXED = 0.0`, `content = 1.0`, `tags = 0.1` -> 10:1 content-to-tags ratio).
        // `bm25()` is negative (more negative = stronger IDF / exact-phrase match); order `ASC`
        // and map monotonically into `(0, 1]` with temperature `4.0` so multi-clause queries
        // never saturate `f32` at `1.0` while tiny 2-doc unit tests stay strictly separated.
        let sql = format!(
            "SELECT m.id, bm25(memories_fts, 0.0, 1.0, 0.1) AS bm25_score FROM memories_fts \
             JOIN memories m ON m.id = memories_fts.id \
             WHERE memories_fts MATCH ? AND {scope_sql} AND m.deleted_at IS NULL \
             ORDER BY bm25_score ASC LIMIT ?"
        );

        let conn = self.conn.lock().await;
        let mut all_params: Vec<&dyn rusqlite::ToSql> = vec![&safe_query];
        for s in scope_params {
            all_params.push(s);
        }
        all_params.push(&k_i64);

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(all_params.as_slice(), |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?))
        })?;

        let mut results = Vec::new();
        for row in rows {
            let (id, bm25) = row?;
            let relevance = (1.0 / (1.0 + ((bm25 / 4.0) as f32).exp())).clamp(0.0, 1.0);
            results.push((MemoryId(id), relevance));
        }
        Ok(results)
    }
}

// ---------------------------------------------------------------------------
// FTS5 Disjunction Query Builder & Hybrid RRF Fusion (`D22` Slice `E1`)
// ---------------------------------------------------------------------------

const FTS5_STOPWORDS: &[&str] = &[
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "shall", "should", "may", "might", "must", "can",
    "could", "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "many",
    "much", "to", "of", "in", "for", "on", "with", "at", "by", "from", "about", "into", "between",
    "after", "before", "that", "this", "these", "those", "it", "its", "i", "me", "my", "mine",
    "you", "your", "he", "him", "his", "she", "her", "we", "us", "our", "they", "them", "their",
    "and", "or", "not", "no", "but", "if", "so", "than", "too", "very", "just", "any", "some",
    "there", "say", "said", "tell", "told", "ask", "asked",
];

#[inline]
fn is_fts5_stopword(lower: &str) -> bool {
    FTS5_STOPWORDS.contains(&lower)
}

#[inline]
fn quote_fts5_phrase(s: &str) -> String {
    format!("\"{}\"", s.replace('\0', "").replace('"', "\"\""))
}

/// Build an injection-safe SQLite FTS5 `OR`-disjoined query with source-contiguous
/// content bigrams (`<= 5`) + stopword-filtered unigrams (`<= 24`) (`D22` Slice `E1`).
///
/// Safeguards (`PAPER-MSG-010` §1):
/// 1. Only emits bigrams `(tok_i, tok_{i+1})` that were **adjacent in the raw query before
///    stopword stripping** with only whitespace/`-`/`_` between them (never across clause
///    punctuation or dropped stopwords, preventing phantom bigrams like `"melanie painted"`
///    from `"What did Melanie say she painted"`).
/// 2. Wraps every bigram and unigram in double quotes (`"..."`) so hyphens (`bdx-blue-01`,
///    `--profile=slm`), colons, and uppercase FTS5 operators (`AND`, `NOT`, `NEAR`) never
///    trigger `fts5: syntax error`.
/// 3. Falls back cleanly to unfiltered quoted tokens whenever all query tokens are stopwords
///    (`"to be or not to be"` -> `"to" OR "be" OR "or" OR "not"`).
pub fn build_fts5_disjunction_query(raw_query: &str) -> Option<String> {
    #[derive(Debug)]
    struct RawSpan<'a> {
        raw: &'a str,
        lower: String,
        start: usize,
        end: usize,
        keep_len: bool,
        is_stop: bool,
        has_upper_or_digit: bool,
    }

    let cleaned_owned;
    let src: &str = if raw_query.contains('\0') {
        cleaned_owned = raw_query.replace('\0', " ");
        &cleaned_owned
    } else {
        raw_query
    };

    let mut spans: Vec<RawSpan<'_>> = Vec::new();
    let mut cur_start: Option<usize> = None;
    for (byte_idx, ch) in src.char_indices() {
        if ch.is_alphanumeric() {
            if cur_start.is_none() {
                cur_start = Some(byte_idx);
            }
        } else if let Some(st) = cur_start.take() {
            let slice = &src[st..byte_idx];
            let lower = slice.to_lowercase();
            let char_len = slice.chars().count();
            let all_digits = slice.chars().all(|c| c.is_ascii_digit());
            let keep_len = char_len >= 2 || all_digits;
            let is_stop = is_fts5_stopword(&lower);
            let has_upper_or_digit = slice
                .chars()
                .any(|c| c.is_uppercase() || c.is_ascii_digit());
            spans.push(RawSpan {
                raw: slice,
                lower,
                start: st,
                end: byte_idx,
                keep_len,
                is_stop,
                has_upper_or_digit,
            });
        }
    }
    if let Some(st) = cur_start {
        let slice = &src[st..];
        let lower = slice.to_lowercase();
        let char_len = slice.chars().count();
        let all_digits = slice.chars().all(|c| c.is_ascii_digit());
        let keep_len = char_len >= 2 || all_digits;
        let is_stop = is_fts5_stopword(&lower);
        let has_upper_or_digit = slice
            .chars()
            .any(|c| c.is_uppercase() || c.is_ascii_digit());
        spans.push(RawSpan {
            raw: slice,
            lower,
            start: st,
            end: src.len(),
            keep_len,
            is_stop,
            has_upper_or_digit,
        });
    }

    if spans.is_empty() {
        return None;
    }

    // 1. Source-contiguous content bigrams (adjacent in `spans`, separated only by whitespace / `-` / `_`,
    //    both non-stopwords with `keep_len == true`), prioritized by entity/digit case and length, capped at 5.
    let mut bigram_candidates: Vec<(u8, usize, usize, String)> = Vec::new();
    for (idx, pair) in spans.windows(2).enumerate() {
        let (a, b) = (&pair[0], &pair[1]);
        if !a.keep_len || !b.keep_len || a.is_stop || b.is_stop {
            continue;
        }
        let gap = &src[a.end..b.start];
        if !gap.is_empty()
            && gap
                .chars()
                .all(|c| c.is_whitespace() || c == '-' || c == '_')
        {
            let _ = a.raw;
            let entity_prio = u8::from(a.has_upper_or_digit) + u8::from(b.has_upper_or_digit);
            let combined_len = a.lower.len() + b.lower.len();
            let phrase = format!("{} {}", a.lower, b.lower);
            bigram_candidates.push((entity_prio, combined_len, idx, phrase));
        }
    }
    bigram_candidates.sort_by(|x, y| {
        y.0.cmp(&x.0)
            .then_with(|| y.1.cmp(&x.1))
            .then_with(|| x.2.cmp(&y.2))
    });
    let mut clauses: Vec<String> = Vec::new();
    let mut seen_bigrams: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (_, _, _, phrase) in bigram_candidates {
        if seen_bigrams.insert(phrase.clone()) {
            clauses.push(quote_fts5_phrase(&phrase));
            if seen_bigrams.len() >= 5 {
                break;
            }
        }
    }

    // 2. Stopword-filtered unigrams (`<= 24`), falling back to unfiltered tokens if empty.
    let mut unigrams: Vec<String> = Vec::new();
    let mut seen_uni: std::collections::HashSet<String> = std::collections::HashSet::new();
    for sp in &spans {
        if sp.keep_len && !sp.is_stop && seen_uni.insert(sp.lower.clone()) {
            unigrams.push(sp.lower.clone());
            if unigrams.len() >= 24 {
                break;
            }
        }
    }
    if unigrams.is_empty() {
        for sp in &spans {
            if sp.keep_len && seen_uni.insert(sp.lower.clone()) {
                unigrams.push(sp.lower.clone());
                if unigrams.len() >= 24 {
                    break;
                }
            }
        }
    }
    if unigrams.is_empty() {
        for sp in &spans {
            if seen_uni.insert(sp.lower.clone()) {
                unigrams.push(sp.lower.clone());
                if unigrams.len() >= 24 {
                    break;
                }
            }
        }
    }

    for u in unigrams {
        clauses.push(quote_fts5_phrase(&u));
    }

    if clauses.is_empty() {
        None
    } else {
        Some(clauses.join(" OR "))
    }
}

/// Reciprocal Rank Fusion between `vec0` cosine results and `FTS5` BM25 disjunction hits (`D22` Slice `E1`).
///
/// - When `fts_results` is empty, returns `vec_results` untouched (zero overhead, exact synthetic vector parity).
/// - Boosts `vec0` hits that also match lexical FTS5 terms/phrases, and reserves up to `(k / 4).clamp(2, 12)`
///   candidate slots for top lexical-only hits (rescuing rare identifiers/entities outside `vec0` top-`k`
///   and un-embedded rows in mixed stores per `CB-009`).
fn fuse_vec_and_fts_rrf(
    mut vec_results: Vec<(MemoryId, f32)>,
    fts_results: Vec<(MemoryId, f32)>,
    k: usize,
) -> Vec<(MemoryId, f32)> {
    if fts_results.is_empty() || k == 0 {
        vec_results.truncate(k);
        return vec_results;
    }

    let mut fts_rank_map: std::collections::HashMap<MemoryId, (usize, f32)> =
        std::collections::HashMap::with_capacity(fts_results.len());
    for (idx, (id, rel)) in fts_results.iter().enumerate() {
        fts_rank_map.entry(id.clone()).or_insert((idx + 1, *rel));
    }

    let mut seen_in_vec: std::collections::HashSet<MemoryId> =
        std::collections::HashSet::with_capacity(vec_results.len());
    for (id, cos_sim) in &mut vec_results {
        seen_in_vec.insert(id.clone());
        if let Some(&(r_f, bm_rel)) = fts_rank_map.get(id) {
            let rrf_b = 0.15 * (61.0 / (60.0 + r_f as f32)) + 0.04 * (bm_rel - 0.5).max(0.0);
            *cos_sim = (*cos_sim + rrf_b).clamp(0.0, 1.0);
        }
    }

    let mut rescued: Vec<(MemoryId, f32)> = Vec::new();
    let rescue_cap = (k / 4).clamp(2, 12).min(k);
    for (idx, (id, bm_rel)) in fts_results.into_iter().enumerate() {
        if !seen_in_vec.contains(&id) {
            let r_f = idx + 1;
            // Conservative seed floor in `[0.06, 0.34]`: high enough to enter `seeds` (`>= 0.05`)
            // and let `cortex.rs` substitute exact `cosine(qv, &sm)` when embedded (or retain
            // lexical relevance when un-embedded), while never outranking strong semantic matches
            // on an accidental single-word collision.
            let seed_score = (0.22 * (61.0 / (60.0 + r_f as f32)) + 0.12 * (bm_rel - 0.5).max(0.0))
                .clamp(0.06, 0.34);
            rescued.push((id, seed_score));
            if rescued.len() >= rescue_cap {
                break;
            }
        }
    }

    vec_results.sort_by(|a, b| b.1.total_cmp(&a.1));
    if !rescued.is_empty() {
        let keep_vec = k.saturating_sub(rescued.len());
        vec_results.truncate(keep_vec);
        vec_results.extend(rescued);
        vec_results.sort_by(|a, b| b.1.total_cmp(&a.1));
    } else {
        vec_results.truncate(k);
    }
    vec_results
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Serialize a f32 slice as little-endian bytes — the format sqlite-vec expects.
pub fn vec_to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Deserialize little-endian bytes back to f32 slice.
pub fn blob_to_vec(blob: &[u8]) -> Vec<f32> {
    blob.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

/// Cosine similarity in [-1, 1]; 0 for a zero/empty or length-mismatched vector.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::MemoryNode;
    use crate::types::MemoryType;

    async fn fresh_store() -> (SqliteStore, VectorStore, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let sqlite = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();
        let vector = VectorStore::new(&sqlite, "").await.unwrap(); // "" → no embedder
        (sqlite, vector, dir)
    }

    /// Regression (reported by APEX, 2026-06-20): re-embedding an existing memory
    /// must not fail. sqlite-vec's vec0 table rejects `INSERT OR REPLACE` (raises
    /// "UNIQUE constraint failed on memory_vectors primary key" on an existing
    /// rowid), which is exactly what `update_memory`'s re-embed hit. `store_raw_
    /// embedding` shares the vec-upsert path with `embed_and_store`, so this covers
    /// both without needing the ONNX model.
    #[tokio::test]
    async fn reembedding_an_existing_memory_succeeds() {
        let (sqlite, vector, _dir) = fresh_store().await;
        assert!(
            vector.vec_available,
            "vec0 must be available for this regression test"
        );

        let node = MemoryNode::new("a thermal frame caption", MemoryType::Episodic);
        sqlite.insert_memory(&node).await.unwrap();

        vector
            .store_raw_embedding(&node.id, &vec![0.1f32; 384])
            .await
            .expect("first embed");
        // The bug: this second write hit `UNIQUE constraint failed on memory_vectors`.
        vector
            .store_raw_embedding(&node.id, &vec![0.9f32; 384])
            .await
            .expect("re-embed of the same memory must succeed");
    }

    #[test]
    fn cosine_basics() {
        assert!(
            (cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6,
            "identical → 1"
        );
        assert!(
            cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6,
            "orthogonal → 0"
        );
        assert_eq!(cosine(&[1.0], &[1.0, 2.0]), 0.0, "length mismatch → 0");
        assert_eq!(cosine(&[], &[]), 0.0, "empty → 0");
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0, "zero vector → 0");
    }

    // The CLIP visual-recall store/search ranking, exercised with fake vectors so it
    // needs no ONNX model. Covers the brute-force cosine ordering, image_path
    // round-trip, and the ON CONFLICT replace.
    #[tokio::test]
    async fn vision_store_and_search_ranks_by_cosine() {
        use crate::types::{AgentId, Visibility, VisibilityScope};

        let (sqlite, vector, _dir) = fresh_store().await;
        let a = MemoryNode::new("a red bicycle", MemoryType::Episodic);
        let b = MemoryNode::new("a blue car", MemoryType::Episodic);
        let mut priv_other = MemoryNode::new("alice private diagram", MemoryType::Episodic);
        priv_other.agent_id = Some(AgentId("alice".into()));
        priv_other.visibility = Visibility::Private;

        sqlite.insert_memory(&a).await.unwrap();
        sqlite.insert_memory(&b).await.unwrap();
        sqlite.insert_memory(&priv_other).await.unwrap();

        vector
            .store_vision_embedding(&a.id, &[1.0, 0.0, 0.0, 0.0], Some("imgs/a.png"))
            .await
            .unwrap();
        vector
            .store_vision_embedding(&b.id, &[0.0, 1.0, 0.0, 0.0], None)
            .await
            .unwrap();
        vector
            .store_vision_embedding(&priv_other.id, &[1.0, 0.0, 0.0, 0.0], Some("imgs/priv.png"))
            .await
            .unwrap();

        // Scoped to Bob: Alice's private image must be excluded before truncate(k) (`H-04`).
        let bob = VisibilityScope::for_agent(AgentId("bob".into()));
        let (bob_sql, bob_params) = bob.sql_filter();
        let hits = vector
            .vision_search(&[0.9, 0.1, 0.0, 0.0], 5, bob_sql, &bob_params)
            .await
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, a.id, "nearest vector ranks first");
        assert_eq!(
            hits[0].2.as_deref(),
            Some("imgs/a.png"),
            "image_path returned"
        );
        assert!(hits[0].1 > hits[1].1, "cosine descending");

        // ON CONFLICT replaces the vector + path in place (no error).
        vector
            .store_vision_embedding(&a.id, &[0.0, 0.0, 1.0, 0.0], Some("imgs/a2.png"))
            .await
            .unwrap();
        let hits2 = vector
            .vision_search(&[0.0, 0.0, 1.0, 0.0], 1, bob_sql, &bob_params)
            .await
            .unwrap();
        assert_eq!(hits2[0].0, a.id);
        assert_eq!(
            hits2[0].2.as_deref(),
            Some("imgs/a2.png"),
            "path updated on conflict"
        );

        // Soft-deleting `a` removes it from `vision_search` immediately (`H-04`).
        sqlite
            .delete_memory(&a.id, &VisibilityScope::global())
            .await
            .unwrap();
        let hits3 = vector
            .vision_search(&[0.0, 0.0, 1.0, 0.0], 5, bob_sql, &bob_params)
            .await
            .unwrap();
        assert!(hits3.iter().all(|(id, _, _)| *id != a.id));
    }

    #[test]
    fn fts5_disjunction_builder_emits_only_source_contiguous_bigrams_and_escapes_operators() {
        // 1. Intervening stopwords ("say she") and punctuation must NEVER form a phantom
        //    bigram `"melanie painted"`, while contiguous `"Lake Tahoe"` MUST emit `"lake tahoe"`.
        let q = build_fts5_disjunction_query("What did Melanie say she painted at Lake Tahoe?")
            .expect("non-empty query");
        assert!(
            q.contains("\"lake tahoe\""),
            "expected contiguous entity bigram in {q}"
        );
        assert!(
            !q.contains("\"melanie painted\""),
            "must never emit phantom bigram across stripped stopwords: {q}"
        );
        assert!(q.contains("\"melanie\"") && q.contains("\"painted\""));

        // 2. Clause boundary punctuation (`;`, `,`) blocks bigram formation across clauses.
        let q_punct = build_fts5_disjunction_query("alpha, beta; gamma").expect("punctuated terms");
        assert!(
            !q_punct.contains("\"alpha beta\"") && !q_punct.contains("\"beta gamma\""),
            "comma/semicolon boundary must prevent cross-clause bigrams: {q_punct}"
        );

        // 3. All-stopword queries fall back cleanly to quoted unfiltered tokens.
        let q_stop =
            build_fts5_disjunction_query("to be or not to be").expect("all-stopword fallback");
        assert_eq!(q_stop, "\"to\" OR \"be\" OR \"or\" OR \"not\"");

        // 4. Pure punctuation / empty string returns None.
        assert!(build_fts5_disjunction_query("   ??? --- ...  ").is_none());
    }

    #[tokio::test]
    async fn fts5_disjunction_handles_hyphens_operators_and_conversational_partial_matches() {
        use crate::types::VisibilityScope;

        let (sqlite, vector, _dir) = fresh_store().await;
        let m_phrase = MemoryNode::new(
            "Melanie painted a sunrise landscape over Lake Tahoe during autumn",
            MemoryType::Episodic,
        );
        let m_partial = MemoryNode::new(
            "We swam in a cold mountain lake near Tahoe City last summer",
            MemoryType::Episodic,
        );
        let m_robot = MemoryNode::new(
            "Telemetry spike on bdx-blue-01 under --profile=slm firewall test",
            MemoryType::Episodic,
        );
        let mut m_tag_only = MemoryNode::new(
            "General maintenance checklist entry for peripheral servo inspection",
            MemoryType::Semantic,
        );
        m_tag_only.tags = vec!["quartzbeacon".to_string()];
        let m_content_match = MemoryNode::new(
            "Primary quartzbeacon calibration reference document",
            MemoryType::Semantic,
        );

        for n in [
            &m_phrase,
            &m_partial,
            &m_robot,
            &m_tag_only,
            &m_content_match,
        ] {
            sqlite.insert_memory(n).await.unwrap();
        }

        let (scope_sql, scope_params) = VisibilityScope::global().sql_filter();

        // Conversational question with many words NOT in `m_phrase` ("What", "did", "say", "she", "trip"):
        // old implicit boolean-AND returned 0 rows; OR-disjunction retrieves both and ranks exact `"Lake Tahoe"` first!
        let hits = vector
            .fts5_search(
                "What did Melanie say she painted on her trip to Lake Tahoe?",
                5,
                scope_sql,
                &scope_params,
            )
            .await
            .unwrap();
        assert!(
            hits.len() >= 2,
            "disjunction FTS5 must retrieve partial conversational matches: {hits:?}"
        );
        assert_eq!(
            hits[0].0, m_phrase.id,
            "exact phrase + entity match must rank #1: {hits:?}"
        );

        // Hyphens, CLI flags, colons, quotes, and uppercase FTS5 keywords (`AND`, `NOT`, `NEAR`) never throw syntax error!
        let hits_ops = vector
            .fts5_search(
                "--profile=slm bdx-blue-01 AND NOT NEAR \"unbalanced col:val",
                5,
                scope_sql,
                &scope_params,
            )
            .await
            .unwrap();
        assert_eq!(hits_ops.first().map(|h| &h.0), Some(&m_robot.id));

        // 10:1 `content:tags` weighting (`bm25(memories_fts, 0.0, 1.0, 0.1)`): content hit outranks tag-only hit!
        let hits_weight = vector
            .fts5_search("quartzbeacon", 5, scope_sql, &scope_params)
            .await
            .unwrap();
        assert_eq!(hits_weight.len(), 2);
        assert_eq!(
            hits_weight[0].0, m_content_match.id,
            "10:1 content:tags BM25 weight must rank content match ahead of tag-only match: {hits_weight:?}"
        );
        assert!(hits_weight[0].1 > hits_weight[1].1);
    }
}
