use std::collections::HashMap;

use anyhow::Result;
use chrono::Utc;
use rusqlite::{params, OptionalExtension};
use serde_json::{json, Value};

use super::SqliteStore;
use crate::jepa::JepaModelRecord;

pub type ModalityPair = (Vec<f32>, Vec<f32>);

#[derive(Debug, Clone)]
pub struct ModalityPairsAndClouds {
    pub modality_dim: usize,
    pub pairs: Vec<ModalityPair>,
    pub text_cloud: Vec<Vec<f32>>,
    pub modality_cloud: Vec<Vec<f32>>,
}

impl SqliteStore {
    /// Persist or update a Micro-JEPA model row atomically (`RFC-JEPA-01` §5).
    pub async fn save_jepa_model(&self, rec: &JepaModelRecord) -> Result<()> {
        let now = if rec.updated_at.is_empty() {
            Utc::now().to_rfc3339()
        } else {
            rec.updated_at.clone()
        };
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO jepa_models \
             (model_key, embed_model_id, embed_dim, arch_version, step_count, \
              ema_loss, ema_surprise, var_surprise, weights_blob, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10) \
             ON CONFLICT(model_key) DO UPDATE SET \
                 embed_model_id = excluded.embed_model_id, \
                 embed_dim      = excluded.embed_dim, \
                 arch_version   = excluded.arch_version, \
                 step_count     = excluded.step_count, \
                 ema_loss       = excluded.ema_loss, \
                 ema_surprise   = excluded.ema_surprise, \
                 var_surprise   = excluded.var_surprise, \
                 weights_blob   = excluded.weights_blob, \
                 updated_at     = excluded.updated_at",
            params![
                rec.model_key,
                rec.embed_model_id,
                rec.embed_dim as i64,
                rec.arch_version as i64,
                rec.step_count as i64,
                rec.ema_loss as f64,
                rec.ema_surprise as f64,
                rec.var_surprise as f64,
                rec.weights_blob,
                now,
            ],
        )?;
        Ok(())
    }

    /// Load one Micro-JEPA model row (including its `CJEP` `weights_blob`).
    pub async fn load_jepa_model(&self, model_key: &str) -> Result<Option<JepaModelRecord>> {
        let conn = self.conn.lock().await;
        let row = conn
            .query_row(
                "SELECT model_key, embed_model_id, embed_dim, arch_version, step_count, \
                        ema_loss, ema_surprise, var_surprise, weights_blob, updated_at \
                 FROM jepa_models WHERE model_key = ?1",
                params![model_key],
                |r| {
                    Ok(JepaModelRecord {
                        model_key: r.get(0)?,
                        embed_model_id: r.get(1)?,
                        embed_dim: r.get::<_, i64>(2)?.max(0) as usize,
                        arch_version: r.get::<_, i64>(3)?.max(0) as u32,
                        step_count: r.get::<_, i64>(4)?.max(0) as u64,
                        ema_loss: r.get::<_, f64>(5)? as f32,
                        ema_surprise: r.get::<_, f64>(6)? as f32,
                        var_surprise: r.get::<_, f64>(7)? as f32,
                        weights_blob: r.get(8)?,
                        updated_at: r.get(9)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    /// Lightweight `model_key -> step_count` map (no BLOB reads) for cross-process
    /// `PRAGMA data_version` staleness checks (`PF-07` / `J-S1`).
    pub async fn list_jepa_step_counts(&self) -> Result<HashMap<String, u64>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare("SELECT model_key, step_count FROM jepa_models")?;
        let rows = stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as u64))
        })?;
        let mut map = HashMap::new();
        for row in rows {
            let (k, sc) = row?;
            map.insert(k, sc);
        }
        Ok(map)
    }

    /// Metadata-only summaries (reading at most the 32-byte `CJEP` header, never the full
    /// multi-megabyte `weights_blob`) for telemetry / `/stats`.
    pub async fn list_jepa_model_summaries(&self) -> Result<Vec<Value>> {
        let conn = self.conn.lock().await;
        query_jepa_model_summaries_sync(&conn)
    }
}

pub(super) fn query_jepa_model_summaries_sync(conn: &rusqlite::Connection) -> Result<Vec<Value>> {
    use crate::jepa::{
        ARCH_VERSION_STIEFEL_BRIDGE, CJEP_HEADER_BYTES, CJEP_MAGIC, STIEFEL_FLAG_CENTERED,
        STIEFEL_FLAG_SINKHORN_REFINED,
    };

    let mut stmt = conn.prepare(
        "SELECT model_key, embed_model_id, embed_dim, arch_version, step_count, \
                ema_loss, ema_surprise, var_surprise, length(weights_blob), updated_at, \
                substr(weights_blob, 1, 32) \
         FROM jepa_models ORDER BY model_key ASC",
    )?;
    let rows = stmt.query_map([], |r| {
        let arch = r.get::<_, i64>(3)?;
        let hdr: Vec<u8> = r.get(10)?;
        let mut obj = json!({
            "model_key": r.get::<_, String>(0)?,
            "embed_model_id": r.get::<_, String>(1)?,
            "embed_dim": r.get::<_, i64>(2)?,
            "arch_version": arch,
            "step_count": r.get::<_, i64>(4)?,
            "ema_loss": r.get::<_, f64>(5)?,
            "ema_surprise": r.get::<_, f64>(6)?,
            "var_surprise": r.get::<_, f64>(7)?,
            "blob_bytes": r.get::<_, i64>(8)?,
            "updated_at": r.get::<_, String>(9)?,
        });
        if arch == ARCH_VERSION_STIEFEL_BRIDGE as i64
            && hdr.len() >= CJEP_HEADER_BYTES
            && hdr[0..4] == CJEP_MAGIC
        {
            let in_dim = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
            let flags = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
            let cos_raw = f32::from_bits(u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]));
            let c = if cos_raw.is_finite() {
                cos_raw.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let c_pos = c.clamp(0.05, 1.0);
            let sigma = ((1.0 / (c_pos * c_pos)) - 1.0).max(0.0).sqrt();
            if let Some(map) = obj.as_object_mut() {
                map.insert("in_dim".into(), json!(in_dim));
                map.insert(
                    "centered".into(),
                    json!((flags & STIEFEL_FLAG_CENTERED) != 0),
                );
                map.insert(
                    "sinkhorn_refined".into(),
                    json!((flags & STIEFEL_FLAG_SINKHORN_REFINED) != 0),
                );
                map.insert("heldout_cosine".into(), json!(c));
                map.insert("matched_decoder_sigma".into(), json!(sigma));
            }
        }
        Ok(obj)
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

impl SqliteStore {
    /// Record a context-tagged execution outcome in `procedure_outcomes` (`J4`, `J-S4`),
    /// bounding total retained rows to `10_000`.
    pub async fn record_procedure_outcome_sample(
        &self,
        procedure_id: &str,
        agent_id: Option<&str>,
        context_vec: Option<&[f32]>,
        success: bool,
    ) -> Result<()> {
        let ctx_blob = context_vec.map(crate::storage::vector::vec_to_blob);
        let now = Utc::now().to_rfc3339();
        let succ_i64 = if success { 1i64 } else { 0i64 };
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO procedure_outcomes \
             (procedure_id, agent_id, context_embedding, success, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![procedure_id, agent_id, ctx_blob, succ_i64, now],
        )?;
        conn.execute(
            "DELETE FROM procedure_outcomes WHERE id NOT IN ( \
                 SELECT id FROM procedure_outcomes ORDER BY id DESC LIMIT 10000 \
             )",
            [],
        )?;
        Ok(())
    }

    /// Failure ratio (`failures / total`) across the most recent `window` `procedure_outcomes`
    /// rows in `scope` (`L2` neuromodulatory REM apical gain $\eta_{\text{rem}}$).
    /// Returns `0.0` until at least `4` outcomes exist.
    pub async fn recent_procedure_failure_ratio(
        &self,
        scope: &crate::types::VisibilityScope,
        window: usize,
    ) -> Result<f32> {
        if window == 0 {
            return Ok(0.0);
        }
        let (s_sql, s_params) = scope.sql_filter();
        let s_sql_m = qualify_memories_scope(s_sql, "m");
        let win_i64 = window as i64;
        let sql = format!(
            "SELECT po.success \
             FROM procedure_outcomes po \
             JOIN memories m ON m.id = po.procedure_id \
             WHERE m.deleted_at IS NULL AND {s_sql_m} \
             ORDER BY po.id DESC LIMIT ?"
        );
        let conn = self.conn.lock().await;
        let mut dp: Vec<&dyn rusqlite::ToSql> =
            s_params.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        dp.push(&win_i64);
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), |r| Ok(r.get::<_, i64>(0)? != 0))?;
        let mut total = 0usize;
        let mut fails = 0usize;
        for row in rows {
            total += 1;
            if !row? {
                fails += 1;
            }
        }
        if total < 4 {
            Ok(0.0)
        } else {
            Ok((fails as f32 / total as f32).clamp(0.0, 1.0))
        }
    }

    /// Harvest up to `max_samples` unit-norm `(s_ctx, s_proc, success)` supervision rows
    /// for Dream `skill_competition` `cerebellum_v1` training (`J4`, `J-S4`).
    pub async fn harvest_procedure_outcome_samples(
        &self,
        scope: &crate::types::VisibilityScope,
        expected_dim: usize,
        max_samples: usize,
    ) -> Result<Vec<crate::jepa::CerebellumSample>> {
        use crate::{jepa::CerebellumSample, storage::vector::blob_to_vec};

        if expected_dim == 0 || max_samples == 0 {
            return Ok(Vec::new());
        }
        let expected_bytes = (expected_dim * std::mem::size_of::<f32>()) as i64;
        let (s_sql, s_params) = scope.sql_filter();
        let s_sql_m = qualify_memories_scope(s_sql, "m");
        let limit_i64 = max_samples as i64;

        let sql = format!(
            "SELECT po.context_embedding, m.embedding, po.success \
             FROM procedure_outcomes po \
             JOIN memories m ON m.id = po.procedure_id \
             WHERE m.deleted_at IS NULL \
               AND m.embedding IS NOT NULL AND length(m.embedding) = ? \
               AND {s_sql_m} \
             ORDER BY po.id DESC LIMIT ?"
        );

        let conn = self.conn.lock().await;
        let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&expected_bytes];
        for p in &s_params {
            dp.push(p);
        }
        dp.push(&limit_i64);

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), |r| {
            Ok((
                r.get::<_, Option<Vec<u8>>>(0)?,
                r.get::<_, Vec<u8>>(1)?,
                r.get::<_, i64>(2)? != 0,
            ))
        })?;

        let mut out = Vec::new();
        for r in rows {
            let (ctx_blob_opt, proc_blob, succ) = r?;
            let proc_vec = blob_to_vec(&proc_blob);
            let ctx_vec = match ctx_blob_opt {
                Some(ref cb) if cb.len() as i64 == expected_bytes => blob_to_vec(cb),
                _ => proc_vec.clone(),
            };
            if let Some(sample) =
                CerebellumSample::sanitized(&ctx_vec, &proc_vec, succ, expected_dim)
            {
                out.push(sample);
            }
        }
        Ok(out)
    }

    /// Harvest paired `(text_384, clip_512)` unit-norm embeddings joining `memories` and
    /// `vision_embeddings` within `scope` (`PF-09`) for `vision_bridge_v1` training.
    pub async fn harvest_vision_bridge_pairs(
        &self,
        scope: &crate::types::VisibilityScope,
        text_dim: usize,
        clip_dim: usize,
        max_pairs: usize,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        use crate::{jepa::l2_normalize_checked, storage::vector::blob_to_vec};

        if text_dim == 0 || clip_dim == 0 || max_pairs == 0 {
            return Ok(Vec::new());
        }
        let text_bytes = (text_dim * std::mem::size_of::<f32>()) as i64;
        let clip_bytes = (clip_dim * std::mem::size_of::<f32>()) as i64;
        let (s_sql, s_params) = scope.sql_filter();
        let s_sql_m = qualify_memories_scope(s_sql, "m");
        let limit_i64 = max_pairs as i64;

        let sql = format!(
            "SELECT m.embedding, ve.embedding \
             FROM vision_embeddings ve \
             JOIN memories m ON m.id = ve.memory_id \
             WHERE m.deleted_at IS NULL \
               AND m.embedding IS NOT NULL AND length(m.embedding) = ? \
               AND length(ve.embedding) = ? \
               AND {s_sql_m} \
             ORDER BY ve.created_at DESC LIMIT ?"
        );

        let conn = self.conn.lock().await;
        let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&text_bytes, &clip_bytes];
        for p in &s_params {
            dp.push(p);
        }
        dp.push(&limit_i64);

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), |r| {
            Ok((r.get::<_, Vec<u8>>(0)?, r.get::<_, Vec<u8>>(1)?))
        })?;

        let mut out = Vec::new();
        for r in rows {
            let (tb, cb) = r?;
            let tv = blob_to_vec(&tb);
            let cv = blob_to_vec(&cb);
            if let (Some(ut), Some(uc)) = (l2_normalize_checked(&tv), l2_normalize_checked(&cv)) {
                out.push((ut, uc));
            }
        }
        Ok(out)
    }

    /// Auto-detect the dominant paired visual embedding dimension in `scope` (preferring
    /// `1536d` `[CLS ; mean_patch]` once `>= min_pairs` exist, falling back to `512d` CLIP
    /// or the most populous valid dimension) and harvest up to `max_pairs` `(hub_vec, vision_vec)` pairs.
    pub async fn harvest_vision_bridge_pairs_auto_dim(
        &self,
        scope: &crate::types::VisibilityScope,
        text_dim: usize,
        min_pairs: usize,
        max_pairs: usize,
    ) -> Result<Option<(usize, Vec<(Vec<f32>, Vec<f32>)>)>> {
        if text_dim == 0 || max_pairs == 0 {
            return Ok(None);
        }
        // Prefer richer 1536d Platonic `[CLS ; mean_patch]` features whenever enough pairs exist.
        for preferred_dim in [1536usize, crate::jepa::CLIP_EMBEDDING_DIM, 384usize] {
            let pairs = self
                .harvest_vision_bridge_pairs(scope, text_dim, preferred_dim, max_pairs)
                .await?;
            if pairs.len() >= min_pairs {
                return Ok(Some((preferred_dim, pairs)));
            }
        }

        // General fallback for any custom encoder width stored in `vision_embeddings`.
        let text_bytes = (text_dim * std::mem::size_of::<f32>()) as i64;
        let (s_sql, s_params) = scope.sql_filter();
        let s_sql_m = qualify_memories_scope(s_sql, "m");
        let candidate_dim = {
            let conn = self.conn.lock().await;
            let sql = format!(
                "SELECT length(ve.embedding), COUNT(*) AS cnt \
                 FROM vision_embeddings ve \
                 JOIN memories m ON m.id = ve.memory_id \
                 WHERE m.deleted_at IS NULL \
                   AND m.embedding IS NOT NULL AND length(m.embedding) = ? \
                   AND length(ve.embedding) > 0 AND (length(ve.embedding) % 4) = 0 \
                   AND {s_sql_m} \
                 GROUP BY length(ve.embedding) \
                 ORDER BY cnt DESC LIMIT 1"
            );
            let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&text_bytes];
            for p in &s_params {
                dp.push(p);
            }
            conn.query_row(&sql, dp.as_slice(), |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
            })
            .optional()?
        };

        if let Some((v_bytes, cnt)) = candidate_dim {
            if (cnt as usize) >= min_pairs && v_bytes > 0 {
                let v_dim = (v_bytes as usize) / std::mem::size_of::<f32>();
                let pairs = self
                    .harvest_vision_bridge_pairs(scope, text_dim, v_dim, max_pairs)
                    .await?;
                if pairs.len() >= min_pairs {
                    return Ok(Some((v_dim, pairs)));
                }
            }
        }
        Ok(None)
    }

    /// Harvest unpaired/global hub text embeddings (`text_dim`) and visual embeddings (`vision_dim`)
    /// in `scope` for modality cone centering (`arXiv:2610.39302` Appendix C) and Sinkhorn OT refinement.
    pub async fn harvest_unpaired_vision_clouds(
        &self,
        scope: &crate::types::VisibilityScope,
        text_dim: usize,
        vision_dim: usize,
        max_samples: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        use crate::{jepa::l2_normalize_checked, storage::vector::blob_to_vec};

        if text_dim == 0 || vision_dim == 0 || max_samples == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let text_bytes = (text_dim * std::mem::size_of::<f32>()) as i64;
        let vision_bytes = (vision_dim * std::mem::size_of::<f32>()) as i64;
        let limit_i64 = max_samples as i64;
        let (s_sql, s_params) = scope.sql_filter();
        let s_sql_m = qualify_memories_scope(s_sql, "m");

        let conn = self.conn.lock().await;

        let text_sql = format!(
            "SELECT m.embedding FROM memories m \
             WHERE m.deleted_at IS NULL \
               AND m.embedding IS NOT NULL AND length(m.embedding) = ? \
               AND m.memory_type IN ('episodic', 'semantic', 'schematic') \
               AND {s_sql_m} \
             ORDER BY m.salience DESC, m.updated_at DESC LIMIT ?"
        );
        let mut t_dp: Vec<&dyn rusqlite::ToSql> = vec![&text_bytes];
        for p in &s_params {
            t_dp.push(p);
        }
        t_dp.push(&limit_i64);
        let mut t_stmt = conn.prepare(&text_sql)?;
        let t_rows = t_stmt.query_map(t_dp.as_slice(), |r| r.get::<_, Vec<u8>>(0))?;
        let mut text_cloud = Vec::new();
        for r in t_rows {
            let v = blob_to_vec(&r?);
            if let Some(u) = l2_normalize_checked(&v) {
                text_cloud.push(u);
            }
        }

        let vis_sql = format!(
            "SELECT ve.embedding FROM vision_embeddings ve \
             JOIN memories m ON m.id = ve.memory_id \
             WHERE m.deleted_at IS NULL \
               AND length(ve.embedding) = ? \
               AND {s_sql_m} \
             ORDER BY ve.created_at DESC LIMIT ?"
        );
        let mut v_dp: Vec<&dyn rusqlite::ToSql> = vec![&vision_bytes];
        for p in &s_params {
            v_dp.push(p);
        }
        v_dp.push(&limit_i64);
        let mut v_stmt = conn.prepare(&vis_sql)?;
        let v_rows = v_stmt.query_map(v_dp.as_slice(), |r| r.get::<_, Vec<u8>>(0))?;
        let mut vision_cloud = Vec::new();
        for r in v_rows {
            let v = blob_to_vec(&r?);
            if let Some(u) = l2_normalize_checked(&v) {
                vision_cloud.push(u);
            }
        }

        Ok((text_cloud, vision_cloud))
    }

    /// Persist a secondary modality embedding (`Audio-JEPA` or `MTS-JEPA`) inside `memories.metadata[meta_key]`
    /// as base64 little-endian `f32` bytes (`Slice P3`, `D19` zero-DDL contract).
    pub async fn store_modality_metadata_embedding(
        &self,
        memory_id: &crate::types::MemoryId,
        meta_key: &str,
        vec: &[f32],
    ) -> Result<()> {
        use base64::Engine;
        let blob = crate::storage::vector::vec_to_blob(vec);
        let b64 = base64::engine::general_purpose::STANDARD.encode(blob);
        let json_path = format!("$.{meta_key}");
        let conn = self.conn.lock().await;
        conn.execute(
            "UPDATE memories \
             SET metadata = json_set(COALESCE(NULLIF(metadata, ''), '{}'), ?1, ?2) \
             WHERE id = ?3",
            params![json_path, b64, memory_id.0],
        )?;
        Ok(())
    }

    /// Harvest paired `(hub_text_vec, modality_vec)` and unpaired `(text_cloud, modality_cloud)`
    /// for zero-DDL metadata-backed columns (`audio_bridge_v1`, `soma_bridge_v1`, `Slice P3`).
    pub async fn harvest_metadata_modality_pairs_and_clouds(
        &self,
        scope: &crate::types::VisibilityScope,
        text_dim: usize,
        meta_key: &str,
        min_pairs: usize,
        max_pairs: usize,
    ) -> Result<Option<ModalityPairsAndClouds>> {
        use crate::{jepa::l2_normalize_checked, storage::vector::blob_to_vec};
        use base64::Engine;

        if text_dim == 0 || max_pairs == 0 {
            return Ok(None);
        }
        let text_bytes = (text_dim * std::mem::size_of::<f32>()) as i64;
        let json_path = format!("$.{meta_key}");
        let (s_sql, s_params) = scope.sql_filter();
        let s_sql_m = qualify_memories_scope(s_sql, "m");
        let limit_i64 = max_pairs as i64;

        let conn = self.conn.lock().await;
        let sql = format!(
            "SELECT m.embedding, json_extract(m.metadata, ?1) \
             FROM memories m \
             WHERE m.deleted_at IS NULL \
               AND json_extract(m.metadata, ?1) IS NOT NULL \
               AND {s_sql_m} \
             ORDER BY m.updated_at DESC LIMIT ?"
        );
        let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&json_path];
        for p in &s_params {
            dp.push(p);
        }
        dp.push(&limit_i64);

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), |r| {
            Ok((r.get::<_, Option<Vec<u8>>>(0)?, r.get::<_, String>(1)?))
        })?;

        let mut by_dim: HashMap<usize, Vec<ModalityPair>> = HashMap::new();
        let mut mod_clouds: HashMap<usize, Vec<Vec<f32>>> = HashMap::new();
        for r in rows {
            let (t_opt, b64) = r?;
            let Ok(raw_mod) = base64::engine::general_purpose::STANDARD.decode(b64.trim()) else {
                continue;
            };
            if raw_mod.is_empty() || raw_mod.len() % 4 != 0 {
                continue;
            }
            let mv = blob_to_vec(&raw_mod);
            let Some(um) = l2_normalize_checked(&mv) else {
                continue;
            };
            let m_dim = um.len();
            mod_clouds.entry(m_dim).or_default().push(um.clone());

            if let Some(tb) = t_opt {
                if tb.len() as i64 == text_bytes {
                    let tv = blob_to_vec(&tb);
                    if let Some(ut) = l2_normalize_checked(&tv) {
                        by_dim.entry(m_dim).or_default().push((ut, um));
                    }
                }
            }
        }

        let Some((best_dim, pairs)) = by_dim
            .into_iter()
            .filter(|(_, ps)| ps.len() >= min_pairs)
            .max_by_key(|(_, ps)| ps.len())
        else {
            return Ok(None);
        };
        let mod_cloud = mod_clouds.remove(&best_dim).unwrap_or_default();

        // Also harvest global scoped text cloud (`<= 512`) for centering & Sinkhorn OT.
        let cloud_cap = 512i64;
        let t_sql = format!(
            "SELECT m.embedding FROM memories m \
             WHERE m.deleted_at IS NULL \
               AND m.embedding IS NOT NULL AND length(m.embedding) = ? \
               AND m.memory_type IN ('episodic', 'semantic', 'schematic') \
               AND {s_sql_m} \
             ORDER BY m.salience DESC, m.updated_at DESC LIMIT ?"
        );
        let mut t_dp: Vec<&dyn rusqlite::ToSql> = vec![&text_bytes];
        for p in &s_params {
            t_dp.push(p);
        }
        t_dp.push(&cloud_cap);
        let mut t_stmt = conn.prepare(&t_sql)?;
        let t_rows = t_stmt.query_map(t_dp.as_slice(), |r| r.get::<_, Vec<u8>>(0))?;
        let mut text_cloud = Vec::new();
        for r in t_rows {
            let v = blob_to_vec(&r?);
            if let Some(u) = l2_normalize_checked(&v) {
                text_cloud.push(u);
            }
        }

        Ok(Some(ModalityPairsAndClouds {
            modality_dim: best_dim,
            pairs,
            text_cloud,
            modality_cloud: mod_cloud,
        }))
    }
}

impl SqliteStore {
    /// Harvest up to `max_pairs` unit-norm-sanitized `(s_x, cond, s_y, weight)` transition
    /// pairs for Dream Phase 1 (`associative_v1`) training (`RFC-JEPA-02` §2, `PF-02`, `J-M1`).
    ///
    /// Combines:
    /// 1. Consecutive `EpisodeStep` transitions from newly-unconsolidated `episode_ids` (`TemporalNext`).
    /// 2. `DerivedFrom` links targeting `schematic` principles (`SchemaAbstraction`).
    /// 3. High-weight (`effective_weight >= 0.35`) scoped graph links (`CausalLink` / `CoActivated`).
    pub async fn harvest_jepa_replay_pairs(
        &self,
        scope: &crate::types::VisibilityScope,
        episode_ids: &[String],
        expected_dim: usize,
        max_pairs: usize,
    ) -> Result<Vec<crate::jepa::TrainSample>> {
        use crate::{
            config::LINK_DECAY_HALFLIFE_DAYS,
            jepa::{TrainSample, TransitionCondition},
            storage::vector::blob_to_vec,
            types::LinkType,
        };

        if max_pairs == 0 || expected_dim == 0 {
            return Ok(Vec::new());
        }
        let expected_bytes = (expected_dim * std::mem::size_of::<f32>()) as i64;
        let (s_sql_a, s_params_a) = scope.sql_filter();
        let s_sql_src = qualify_memories_scope(s_sql_a, "ms");
        let s_sql_tgt = qualify_memories_scope(s_sql_a, "mt");

        let now = Utc::now();
        let conn = self.conn.lock().await;
        let mut out: Vec<TrainSample> = Vec::with_capacity(max_pairs.min(256));

        // 1. Consecutive episode step pairs from current unconsolidated episodes (`PF-02`).
        if !episode_ids.is_empty() {
            for chunk in episode_ids.chunks(200) {
                if out.len() >= max_pairs {
                    break;
                }
                let placeholders = vec!["?"; chunk.len()].join(", ");
                let sql = format!(
                    "SELECT s1.episode_id, ms.embedding, mt.embedding, mt.salience \
                     FROM episode_steps s1 \
                     JOIN episode_steps s2 \
                       ON s2.episode_id = s1.episode_id AND s2.step_index = s1.step_index + 1 \
                     JOIN memories ms ON ms.id = s1.memory_id \
                     JOIN memories mt ON mt.id = s2.memory_id \
                     WHERE s1.episode_id IN ({placeholders}) \
                       AND s1.memory_id != s2.memory_id \
                       AND ms.deleted_at IS NULL AND mt.deleted_at IS NULL \
                       AND ms.embedding IS NOT NULL AND length(ms.embedding) = ? \
                       AND mt.embedding IS NOT NULL AND length(mt.embedding) = ? \
                       AND {s_sql_src} AND {s_sql_tgt}"
                );
                let mut dp: Vec<&dyn rusqlite::ToSql> =
                    chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
                dp.push(&expected_bytes);
                dp.push(&expected_bytes);
                for p in &s_params_a {
                    dp.push(p);
                }
                for p in &s_params_a {
                    dp.push(p);
                }
                let mut stmt = conn.prepare(&sql)?;
                let rows = stmt.query_map(dp.as_slice(), |r| {
                    Ok((
                        r.get::<_, Vec<u8>>(1)?,
                        r.get::<_, Vec<u8>>(2)?,
                        r.get::<_, f64>(3)? as f32,
                    ))
                })?;
                for row in rows {
                    if out.len() >= max_pairs {
                        break;
                    }
                    let (bx, by, sal) = row?;
                    let vx = blob_to_vec(&bx);
                    let vy = blob_to_vec(&by);
                    if let Some(sample) = TrainSample::sanitized(
                        &vx,
                        TransitionCondition::TemporalNext,
                        &vy,
                        1.0 + 0.5 * sal.clamp(0.0, 1.0),
                        expected_dim,
                    ) {
                        out.push(sample);
                    }
                }
            }
        }

        if out.len() >= max_pairs {
            return Ok(out);
        }

        // 2 & 3. Stratified live graph links (`SchemaAbstraction`, `CausalLink`, `CoActivated`).
        let rem_cap = (max_pairs - out.len()) as i64;
        let link_sql = format!(
            "SELECT l.link_type, l.weight, l.created_at, l.last_traversed, \
                    ms.embedding, mt.embedding, ms.salience, mt.memory_type \
             FROM links l \
             JOIN memories ms ON ms.id = l.source_id \
             JOIN memories mt ON mt.id = l.target_id \
             WHERE l.source_id != l.target_id \
               AND ms.deleted_at IS NULL AND mt.deleted_at IS NULL \
               AND ms.embedding IS NOT NULL AND length(ms.embedding) = ? \
               AND mt.embedding IS NOT NULL AND length(mt.embedding) = ? \
               AND {s_sql_src} AND {s_sql_tgt} \
             ORDER BY l.weight DESC LIMIT ?"
        );
        let scan_limit = rem_cap.saturating_mul(2).max(128);
        let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&expected_bytes, &expected_bytes];
        for p in &s_params_a {
            dp.push(p);
        }
        for p in &s_params_a {
            dp.push(p);
        }
        dp.push(&scan_limit);

        let mut stmt = conn.prepare(&link_sql)?;
        let rows = stmt.query_map(dp.as_slice(), |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, f64>(1)? as f32,
                r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, Vec<u8>>(4)?,
                r.get::<_, Vec<u8>>(5)?,
                r.get::<_, f64>(6)? as f32,
                r.get::<_, String>(7)?,
            ))
        })?;

        for row in rows {
            if out.len() >= max_pairs {
                break;
            }
            let (lt_str, raw_w, created_s, last_s, bx, by, src_sal, tgt_mtype) = row?;
            let anchor_str = last_s.as_deref().unwrap_or(created_s.as_str());
            let age_days = chrono::DateTime::parse_from_rfc3339(anchor_str)
                .map(|dt| ((now - dt.with_timezone(&Utc)).num_seconds().max(0) as f32) / 86_400.0)
                .unwrap_or(0.0);
            let decay = (1.0 + age_days / (9.0 * LINK_DECAY_HALFLIFE_DAYS)).powi(-1);
            let eff_w = raw_w * decay;
            if eff_w < 0.35 {
                continue;
            }

            let (cond, lt_weight) = match lt_str.as_str() {
                "derived_from" if tgt_mtype == "schematic" => (
                    TransitionCondition::SchemaAbstraction,
                    LinkType::DerivedFrom.activation_weight(),
                ),
                "causal" => (
                    TransitionCondition::CausalLink,
                    LinkType::Causal.activation_weight(),
                ),
                "temporal" => (
                    TransitionCondition::TemporalNext,
                    LinkType::Temporal.activation_weight(),
                ),
                "supports" => (
                    TransitionCondition::CausalLink,
                    LinkType::Supports.activation_weight(),
                ),
                "derived_from" => (
                    TransitionCondition::CausalLink,
                    LinkType::DerivedFrom.activation_weight(),
                ),
                "part_of" => (
                    TransitionCondition::CoActivated,
                    LinkType::PartOf.activation_weight(),
                ),
                "affective" => (
                    TransitionCondition::CoActivated,
                    LinkType::Affective.activation_weight(),
                ),
                "contextual" => (
                    TransitionCondition::CoActivated,
                    LinkType::Contextual.activation_weight(),
                ),
                "contradicts" => continue,
                _ => (
                    TransitionCondition::CoActivated,
                    LinkType::Semantic.activation_weight(),
                ),
            };

            let vx = blob_to_vec(&bx);
            let vy = blob_to_vec(&by);
            let pair_w = (lt_weight * eff_w * src_sal.clamp(0.2, 1.0) * 1.5).clamp(0.1, 2.0);
            if let Some(sample) = TrainSample::sanitized(&vx, cond, &vy, pair_w, expected_dim) {
                out.push(sample);
            }
        }

        Ok(out)
    }
}

fn qualify_memories_scope(scope_sql: &str, alias: &str) -> String {
    scope_sql
        .replace("visibility", &format!("{alias}.visibility"))
        .replace("agent_id", &format!("{alias}.agent_id"))
}
