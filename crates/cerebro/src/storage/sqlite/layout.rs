use std::collections::HashSet;

use anyhow::Result;
use chrono::Utc;
use rusqlite::params;

use super::SqliteStore;
use crate::types::MemoryId;

impl SqliteStore {
    /// Every live memory's stored text embedding, decoded — the projection input.
    pub async fn list_embeddings(&self) -> Result<Vec<(MemoryId, Vec<f32>)>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, embedding FROM memories \
             WHERE embedding IS NOT NULL AND deleted_at IS NULL",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((MemoryId(r.get::<_, String>(0)?), r.get::<_, Vec<u8>>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, blob) = row?;
            out.push((id, crate::storage::vector::blob_to_vec(&blob)));
        }
        Ok(out)
    }

    /// Count of live embedded memories — the layout-staleness denominator.
    pub async fn count_embedded(&self) -> Result<usize> {
        let conn = self.conn.lock().await;
        let n: i64 = conn.query_row(
            "SELECT COUNT(*) FROM memories \
             WHERE embedding IS NOT NULL AND deleted_at IS NULL",
            [],
            |r| r.get(0),
        )?;
        Ok(n as usize)
    }

    /// IDs of embedded live memories — the graph export's per-node `embedded` flag.
    pub async fn list_embedded_ids(&self) -> Result<HashSet<String>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id FROM memories WHERE embedding IS NOT NULL AND deleted_at IS NULL",
        )?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        let mut out = HashSet::new();
        for r in rows {
            out.insert(r?);
        }
        Ok(out)
    }

    /// Replace the whole cached layout in one transaction, skipping any non-finite
    /// coordinates so `graph_layout.x/y NOT NULL` can never fail on degenerate PCA (`M-15`).
    pub async fn replace_layout(&self, coords: &[(MemoryId, f32, f32)]) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM graph_layout", [])?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO graph_layout (memory_id, x, y, computed_at) \
                 VALUES (?1, ?2, ?3, ?4)",
            )?;
            for (id, x, y) in coords {
                let sx = if x.is_finite() { *x as f64 } else { 0.0 };
                let sy = if y.is_finite() { *y as f64 } else { 0.0 };
                stmt.execute(params![id.0, sx, sy, now])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Cached 2D layout filtered to currently live memories (`M-15`), plus its
    /// `computed_at` timestamp (`None` when empty).
    pub async fn get_layout(&self) -> Result<(Vec<(MemoryId, f32, f32)>, Option<String>)> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT gl.memory_id, gl.x, gl.y, gl.computed_at \
             FROM graph_layout gl \
             JOIN memories m ON m.id = gl.memory_id \
             WHERE m.deleted_at IS NULL",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                MemoryId(r.get::<_, String>(0)?),
                r.get::<_, f64>(1)? as f32,
                r.get::<_, f64>(2)? as f32,
                r.get::<_, String>(3)?,
            ))
        })?;
        let mut out = Vec::new();
        let mut stamp: Option<String> = None;
        for row in rows {
            let (id, x, y, at) = row?;
            stamp = Some(at);
            out.push((id, x, y));
        }
        Ok((out, stamp))
    }
}
