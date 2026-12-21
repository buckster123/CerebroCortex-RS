use std::collections::HashMap;

use anyhow::Result;
use chrono::Utc;
use rusqlite::{params, OptionalExtension};
use serde_json::{json, Value};

use super::SqliteStore;
use crate::jepa::JepaModelRecord;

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

    /// Metadata-only summaries (no 5 MB `weights_blob` read) for telemetry / `/stats`.
    pub async fn list_jepa_model_summaries(&self) -> Result<Vec<Value>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT model_key, embed_model_id, embed_dim, arch_version, step_count, \
                    ema_loss, ema_surprise, var_surprise, length(weights_blob), updated_at \
             FROM jepa_models ORDER BY model_key ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(json!({
                "model_key": r.get::<_, String>(0)?,
                "embed_model_id": r.get::<_, String>(1)?,
                "embed_dim": r.get::<_, i64>(2)?,
                "arch_version": r.get::<_, i64>(3)?,
                "step_count": r.get::<_, i64>(4)?,
                "ema_loss": r.get::<_, f64>(5)?,
                "ema_surprise": r.get::<_, f64>(6)?,
                "var_surprise": r.get::<_, f64>(7)?,
                "blob_bytes": r.get::<_, i64>(8)?,
                "updated_at": r.get::<_, String>(9)?,
            }))
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }
}
