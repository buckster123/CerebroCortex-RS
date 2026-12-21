use anyhow::Result;
use chrono::Utc;
use rusqlite::params;

use super::{
    row::{enum_to_str, row_to_raw_link},
    SqliteStore,
};
use crate::{
    models::AssociativeLink,
    types::{LinkType, MemoryId},
};

impl SqliteStore {
    /// Insert a link, or treat a duplicate `(source_id, target_id, link_type)`
    /// as a re-assertion (ratcheting `weight` to `MAX` and advancing `last_traversed`
    /// and `traversal_count`).
    pub async fn insert_link(&self, link: &AssociativeLink) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO links \
             (source_id, target_id, link_type, weight, created_at, last_traversed, traversal_count) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7) \
             ON CONFLICT(source_id, target_id, link_type) DO UPDATE SET \
               weight          = MAX(weight, excluded.weight), \
               last_traversed  = excluded.created_at, \
               traversal_count = traversal_count + 1",
            params![
                link.source_id.0,
                link.target_id.0,
                enum_to_str(&link.link_type)?,
                link.weight as f64,
                link.created_at.to_rfc3339(),
                link.last_traversed.map(|t| t.to_rfc3339()),
                link.traversal_count as i64,
            ],
        )?;
        Ok(())
    }

    /// Hebbian replay weight boost (`M-12` / `R-30`): strengthen any existing
    /// link between `a` and `b` (in either direction) by `delta` (capped at `1.0`)
    /// **without** clobbering `last_traversed` backwards or inflating real recall
    /// `traversal_count`. Returns `true` if at least one link existed and was boosted.
    pub async fn strengthen_link_between(
        &self,
        a: &MemoryId,
        b: &MemoryId,
        delta: f32,
    ) -> Result<bool> {
        let conn = self.conn.lock().await;
        let changed = conn.execute(
            "UPDATE links SET weight = MIN(1.0, weight + ?3) \
             WHERE (source_id = ?1 AND target_id = ?2) \
                OR (source_id = ?2 AND target_id = ?1)",
            params![a.0, b.0, delta as f64],
        )?;
        Ok(changed > 0)
    }

    /// Batch-stamp links spreading activation actually walked in a recall.
    pub async fn record_traversals(&self, keys: &[(MemoryId, MemoryId, LinkType)]) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let now = Utc::now().to_rfc3339();
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "UPDATE links SET last_traversed = ?1, traversal_count = traversal_count + 1 \
                 WHERE source_id = ?2 AND target_id = ?3 AND link_type = ?4",
            )?;
            for (src, tgt, lt) in keys {
                stmt.execute(params![now, src.0, tgt.0, enum_to_str(lt)?])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub async fn list_links_from(&self, id: &MemoryId) -> Result<Vec<AssociativeLink>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT source_id, target_id, link_type, weight, created_at, last_traversed, traversal_count \
             FROM links WHERE source_id = ?",
        )?;
        let rows = stmt.query_map(params![id.0], row_to_raw_link)?;
        let mut results = Vec::new();
        for row in rows {
            results.push(row?.into_link()?);
        }
        Ok(results)
    }

    /// True if the memory participates in any link whose other endpoint is live,
    /// in either direction.
    pub async fn has_any_live_link(&self, id: &MemoryId) -> Result<bool> {
        let conn = self.conn.lock().await;
        let exists: i64 = conn.query_row(
            "SELECT EXISTS(
                SELECT 1 FROM links l
                JOIN memories other
                  ON other.id = CASE WHEN l.source_id = ?1
                                     THEN l.target_id ELSE l.source_id END
                WHERE (l.source_id = ?1 OR l.target_id = ?1)
                  AND other.deleted_at IS NULL
             )",
            params![id.0],
            |r| r.get(0),
        )?;
        Ok(exists != 0)
    }

    /// All links whose both endpoints are non-deleted memories.
    pub async fn list_all_links(&self) -> Result<Vec<AssociativeLink>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT l.source_id, l.target_id, l.link_type, l.weight, \
                    l.created_at, l.last_traversed, l.traversal_count \
             FROM links l \
             JOIN memories ms ON ms.id = l.source_id AND ms.deleted_at IS NULL \
             JOIN memories mt ON mt.id = l.target_id AND mt.deleted_at IS NULL",
        )?;
        let rows = stmt.query_map([], row_to_raw_link)?;
        let mut results = Vec::new();
        for row in rows {
            results.push(row?.into_link()?);
        }
        Ok(results)
    }

    pub async fn has_link_between(&self, a: &MemoryId, b: &MemoryId) -> Result<bool> {
        let conn = self.conn.lock().await;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM links \
             WHERE (source_id = ?1 AND target_id = ?2) \
                OR (source_id = ?2 AND target_id = ?1)",
            params![a.0, b.0],
            |r| r.get(0),
        )?;
        Ok(count > 0)
    }
}
