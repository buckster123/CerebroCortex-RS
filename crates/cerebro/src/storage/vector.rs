use std::sync::Arc;

use anyhow::Result;
use rusqlite::params;
use tokio::sync::Mutex;

use crate::{storage::SqliteStore, types::MemoryId};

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

/// Vector similarity search via sqlite-vec (vec0) + FTS5 keyword fallback.
///
/// sqlite-vec is registered as an auto-extension in SqliteStore::open.
/// If that fails (extension missing on system), vec_available stays false and
/// every search falls through to the FTS5 path automatically.
///
/// Embeddings: pure-Rust `cerebro-infer` `BAAI/bge-small-en-v1.5` (`D18`) — 384-dim f32.
/// Initialized lazily via `infer_hub`; if the model cannot be loaded (offline first
/// run without cached weights, or `--no-default-features`), `embedder` stays `None`
/// and FTS5 is the sole search path (`D4`).
pub struct VectorStore {
    conn: Arc<Mutex<rusqlite::Connection>>,
    embedder: Option<EmbedderHandle>,
    pub vec_available: bool,
}

impl VectorStore {
    pub async fn new(sqlite: &SqliteStore, embed_model: &str) -> Result<Self> {
        let conn = sqlite.shared_conn();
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
            embedder,
            vec_available,
        })
    }

    /// Embed content and persist the vector.
    ///
    /// Stores the embedding as a BLOB in `memories.embedding` and, if vec0 is
    /// available, inserts into `memory_vectors` keyed by the memory's integer rowid.
    /// Returns the embedding or an empty vec if fastembed is not available.
    pub async fn embed_and_store(&self, memory_id: &MemoryId, content: &str) -> Result<Vec<f32>> {
        let Some(ref embedder) = self.embedder else {
            return Ok(vec![]);
        };

        let embedding = embedder.embed_one(content.to_string()).await?;

        let blob = vec_to_blob(&embedding);
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;

        // Persist in memories.embedding column + vec0 inside one transaction (`M-03`).
        tx.execute(
            "UPDATE memories SET embedding = ?1 WHERE id = ?2",
            params![blob, memory_id.0],
        )?;
        if self.vec_available {
            upsert_memory_vector(&tx, memory_id, &blob)?;
        }
        tx.commit()?;

        Ok(embedding)
    }

    /// Store a pre-computed embedding (for testing / offline ingestion).
    pub async fn store_raw_embedding(&self, memory_id: &MemoryId, embedding: &[f32]) -> Result<()> {
        let blob = vec_to_blob(embedding);
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        tx.execute(
            "UPDATE memories SET embedding = ?1 WHERE id = ?2",
            params![blob, memory_id.0],
        )?;
        if self.vec_available {
            upsert_memory_vector(&tx, memory_id, &blob)?;
        }
        tx.commit()?;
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
    /// KNN in sqlite-vec (over-fetches 5× then filters by scope).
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
                let results = self
                    .vec_search(query, k, scope_sql, scope_params, embedder.clone())
                    .await?;
                if !results.is_empty() {
                    return Ok(results);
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
                let results = self.vec_search_blob(qv, k, scope_sql, scope_params).await?;
                if !results.is_empty() {
                    return Ok(results);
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

    /// The vec0 KNN body, given an already-computed query vector — shared by
    /// `vec_search` (embeds itself) and `search_seeded` (caller embedded
    /// lock-free, CB-019).
    async fn vec_search_blob(
        &self,
        query_vec: &[f32],
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
    ) -> Result<Vec<(MemoryId, f32)>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        // H-03: `sqlite-vec 0.1.9` enforces `SQLITE_VEC_VEC0_K_MAX = 4096` and
        // hard-errors (`SQLITE_ERROR`) on larger `LIMIT`s; `saturating_mul` prevents
        // `usize` overflow while `clamp(64, 4096)` keeps small-`k` scoped queries healthy.
        const VEC0_MAX_K: usize = 4096;
        let query_blob = vec_to_blob(query_vec);
        let candidates = k.saturating_mul(5).clamp(64, VEC0_MAX_K) as i64;
        let k_i64 = k.min(VEC0_MAX_K) as i64;

        // Over-fetch from vec0, then apply scope + deleted filter in outer query.
        // vec0 distance is cosine distance [0, 1]; similarity = 1 - distance.
        let sql = format!(
            "SELECT m.id, 1.0 - v.distance \
             FROM (SELECT rowid, distance FROM memory_vectors \
                   WHERE embedding MATCH ? ORDER BY distance LIMIT ?) v \
             JOIN memories m ON m.rowid = v.rowid \
             WHERE {scope_sql} AND m.deleted_at IS NULL \
             ORDER BY v.distance LIMIT ?"
        );

        let conn = self.conn.lock().await;
        let mut dyn_params: Vec<&dyn rusqlite::ToSql> = vec![&query_blob, &candidates];
        for s in scope_params {
            dyn_params.push(s);
        }
        dyn_params.push(&k_i64);

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dyn_params.as_slice(), |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)? as f32))
        })?;

        let mut results = Vec::new();
        for row in rows {
            let (id, score) = row?;
            results.push((MemoryId(id), score.clamp(0.0, 1.0)));
        }
        Ok(results)
    }

    async fn fts5_search(
        &self,
        query: &str,
        k: usize,
        scope_sql: &str,
        scope_params: &[String],
    ) -> Result<Vec<(MemoryId, f32)>> {
        // Quote each token individually — FTS5 treats "word1" "word2" as implicit
        // AND with no positional constraint, which matches the original semantics
        // while safely neutralizing any FTS5 operators in the raw query string.
        let safe_query: String = query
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
        let safe_query = if safe_query.is_empty() {
            return Ok(Vec::new());
        } else {
            safe_query
        };
        let k_i64 = k as i64;

        // CB-014: surface FTS5's bm25() rank instead of a flat 0.5, so keyword
        // relevance actually discriminates results when this score feeds
        // recall_score (vector_sim, the largest weight) and the spreading seed.
        // bm25() is more negative for a better match; map it monotonically into
        // (0,1] via a logistic on the negated score so a better match scores higher.
        let sql = format!(
            "SELECT m.id, bm25(memories_fts) FROM memories_fts \
             JOIN memories m ON m.id = memories_fts.id \
             WHERE memories_fts MATCH ? AND {scope_sql} AND m.deleted_at IS NULL \
             ORDER BY rank LIMIT ?"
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
            // bm25 < 0 → relevance > 0.5 (good match); bm25 → 0 → relevance → 0.5.
            let relevance = (1.0 / (1.0 + (bm25 as f32).exp())).clamp(0.0, 1.0);
            results.push((MemoryId(id), relevance));
        }
        Ok(results)
    }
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

/// Upsert a memory's row in the vec0 index, keyed by its integer rowid.
///
/// sqlite-vec's vec0 virtual table does **not** honor `INSERT OR REPLACE` — it
/// raises "UNIQUE constraint failed on memory_vectors primary key" when the rowid
/// already holds a vector (i.e. re-embedding an existing memory via update_memory).
/// So delete the stale row then insert — the same convention `insert_memory` /
/// `purge_memory` already use (CB-005). No-op if the memory row is gone (the
/// SELECT yields no rowid). Caller holds the connection lock, so the pair is
/// effectively atomic against other writers.
fn upsert_memory_vector(
    conn: &rusqlite::Connection,
    memory_id: &MemoryId,
    blob: &[u8],
) -> rusqlite::Result<()> {
    conn.execute(
        "DELETE FROM memory_vectors WHERE rowid IN \
         (SELECT rowid FROM memories WHERE id = ?1)",
        params![memory_id.0],
    )?;
    conn.execute(
        "INSERT INTO memory_vectors(rowid, embedding) \
         SELECT rowid, ?1 FROM memories WHERE id = ?2 AND deleted_at IS NULL",
        params![blob, memory_id.0],
    )?;
    Ok(())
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
}
