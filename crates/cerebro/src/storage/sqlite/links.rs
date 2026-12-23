use anyhow::Result;
use chrono::Utc;
use rusqlite::params;

use super::{
    row::{enum_to_str, row_to_raw_link},
    SqliteStore,
};
use crate::{
    models::AssociativeLink,
    types::{LinkType, MemoryId, VisibilityScope},
};

/// One waking recall edge maturation / Hebbian strengthening update (`L2`, `D16`).
#[derive(Debug, Clone)]
pub struct WakingLtpUpdate {
    pub source_id: MemoryId,
    pub target_id: MemoryId,
    pub link_type: LinkType,
    pub new_weight: f32,
    pub graduated_nascent: bool,
}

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

    /// True if any structural link (`link_type NOT IN ('affective', 'contradicts')`)
    /// already connects `a` and `b` in either direction (`T1.2`).
    pub async fn has_structural_link_between(&self, a: &MemoryId, b: &MemoryId) -> Result<bool> {
        let conn = self.conn.lock().await;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM links \
             WHERE link_type NOT IN ('affective', 'contradicts') \
               AND ((source_id = ?1 AND target_id = ?2) \
                 OR (source_id = ?2 AND target_id = ?1))",
            params![a.0, b.0],
            |r| r.get(0),
        )?;
        Ok(count > 0)
    }

    /// Persist post-`top-k` waking edge LTP graduations and non-nascent traversals
    /// atomically, recording `audit_log` `action = "l5_spine_ltp"` provenance rows
    /// whenever a nascent REM spine matures (`L2`, `MSG-003` #3, `MSG-004` Guard #4).
    pub async fn apply_waking_edge_updates(
        &self,
        ltp_updates: &[WakingLtpUpdate],
        plain_traversals: &[(MemoryId, MemoryId, LinkType)],
        agent_id: Option<&str>,
        now: chrono::DateTime<Utc>,
    ) -> Result<()> {
        if ltp_updates.is_empty() && plain_traversals.is_empty() {
            return Ok(());
        }
        let now_str = now.to_rfc3339();
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        {
            if !ltp_updates.is_empty() {
                let mut ltp_stmt = tx.prepare(
                    "UPDATE links \
                     SET weight = ?1, last_traversed = ?2, traversal_count = traversal_count + 1 \
                     WHERE source_id = ?3 AND target_id = ?4 AND link_type = ?5",
                )?;
                let mut audit_stmt = tx.prepare(
                    "INSERT INTO audit_log (timestamp, agent_id, action, memory_id, details) \
                     VALUES (?1, ?2, 'l5_spine_ltp', ?3, ?4)",
                )?;
                for u in ltp_updates {
                    let lt_str = enum_to_str(&u.link_type)?;
                    let changed = ltp_stmt.execute(params![
                        u.new_weight as f64,
                        now_str,
                        u.source_id.0,
                        u.target_id.0,
                        lt_str,
                    ])?;
                    if changed > 0 && u.graduated_nascent {
                        let w_round = (u.new_weight * 1000.0).round() / 1000.0;
                        let details = serde_json::json!({
                            "source_id": u.source_id.0,
                            "target_id": u.target_id.0,
                            "link_type": lt_str,
                            "new_weight": w_round,
                        })
                        .to_string();
                        audit_stmt.execute(params![now_str, agent_id, u.source_id.0, details,])?;
                    }
                }
            }
            if !plain_traversals.is_empty() {
                let mut trav_stmt = tx.prepare(
                    "UPDATE links SET last_traversed = ?1, traversal_count = traversal_count + 1 \
                     WHERE source_id = ?2 AND target_id = ?3 AND link_type = ?4",
                )?;
                for (src, tgt, lt) in plain_traversals {
                    trav_stmt.execute(params![now_str, src.0, tgt.0, enum_to_str(lt)?])?;
                }
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Delete untouched nascent REM spines (`traversal_count == 0`, `last_traversed <= cutoff`,
    /// `weight <= 0.35`) within `scope` (`L2`, `D16`), returning removed keys so `GraphStore`
    /// stays in sync without a full rebuild.
    pub async fn prune_expired_nascent_spines(
        &self,
        scope: &VisibilityScope,
        cutoff_rfc3339: &str,
    ) -> Result<Vec<(MemoryId, MemoryId, LinkType)>> {
        if scope.shared_only {
            return Ok(Vec::new());
        }
        let candidates = self
            .list_nascent_spine_candidates(scope, cutoff_rfc3339)
            .await?;
        let doomed: Vec<(MemoryId, MemoryId, LinkType)> = candidates
            .into_iter()
            .map(|(src, tgt, lt, _)| (src, tgt, lt))
            .collect();
        self.delete_untraversed_links_batch(&doomed).await
    }

    /// List untouched nascent REM spines (`traversal_count == 0`, `last_traversed IS NOT NULL`,
    /// `weight <= 0.35`, `last_traversed <= early_cutoff_rfc3339`) within `scope` (`T3.1`, `D5`),
    /// returning `(source_id, target_id, link_type, last_traversed)` so `StorageCoordinator` can
    /// apply simplex-shielded TTL (`3.5d` maximal 1-simplex vs. `10.5d` triangle-shielded).
    pub async fn list_nascent_spine_candidates(
        &self,
        scope: &VisibilityScope,
        early_cutoff_rfc3339: &str,
    ) -> Result<Vec<(MemoryId, MemoryId, LinkType, chrono::DateTime<Utc>)>> {
        if scope.shared_only {
            return Ok(Vec::new());
        }
        let (s_sql, s_params) = scope.sql_filter();
        let s_ms = s_sql
            .replace("visibility", "ms.visibility")
            .replace("agent_id", "ms.agent_id");
        let s_mt = s_sql
            .replace("visibility", "mt.visibility")
            .replace("agent_id", "mt.agent_id");
        let max_w = AssociativeLink::NASCENT_SPINE_MAX_WEIGHT as f64;

        let owner_clause = if scope.agent_id.is_some() {
            " AND (ms.agent_id = ? OR mt.agent_id = ? OR (ms.agent_id IS NULL AND mt.agent_id IS NULL))"
        } else {
            ""
        };

        let select_sql = format!(
            "SELECT l.source_id, l.target_id, l.link_type, l.last_traversed \
             FROM links l \
             JOIN memories ms ON ms.id = l.source_id AND ms.deleted_at IS NULL \
             JOIN memories mt ON mt.id = l.target_id AND mt.deleted_at IS NULL \
             WHERE l.traversal_count = 0 \
               AND l.last_traversed IS NOT NULL \
               AND l.weight <= ? \
               AND l.last_traversed <= ? \
               AND {s_ms} AND {s_mt}{owner_clause}"
        );

        let conn = self.conn.lock().await;
        let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&max_w, &early_cutoff_rfc3339];
        for p in &s_params {
            dp.push(p);
        }
        for p in &s_params {
            dp.push(p);
        }
        if let Some(ref caller) = scope.agent_id {
            dp.push(&caller.0);
            dp.push(&caller.0);
        }
        let mut stmt = conn.prepare(&select_sql)?;
        let rows = stmt.query_map(dp.as_slice(), |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (src, tgt, lt_str, ts_str) = row?;
            let lt: LinkType = serde_json::from_value(serde_json::Value::String(lt_str))?;
            if let Ok(dt) = chrono::DateTime::parse_from_rfc3339(&ts_str) {
                out.push((MemoryId(src), MemoryId(tgt), lt, dt.with_timezone(&Utc)));
            }
        }
        Ok(out)
    }

    /// List stale, never-walked non-nascent `LinkType::Semantic` auto-link weed candidates
    /// (`last_traversed IS NULL`, `traversal_count == 0`, `weight <= max_weight`,
    /// `created_at <= cutoff_rfc3339`) enforcing strict `D5` write-ownership on `ms.agent_id`
    /// (`T3.2`).
    pub async fn list_stale_semantic_weed_candidates(
        &self,
        scope: &VisibilityScope,
        cutoff_rfc3339: &str,
        max_weight: f32,
        scan_limit: usize,
    ) -> Result<Vec<(MemoryId, MemoryId, LinkType)>> {
        if scope.shared_only || scan_limit == 0 {
            return Ok(Vec::new());
        }
        let (s_sql, s_params) = scope.sql_filter();
        let s_ms = s_sql
            .replace("visibility", "ms.visibility")
            .replace("agent_id", "ms.agent_id");
        let s_mt = s_sql
            .replace("visibility", "mt.visibility")
            .replace("agent_id", "mt.agent_id");
        let (w_sql, w_params) = scope.write_sql_filter();
        let w_ms = w_sql.replace("agent_id", "ms.agent_id");
        let max_w = max_weight as f64;
        let lim = scan_limit as i64;

        let select_sql = format!(
            "SELECT l.source_id, l.target_id \
             FROM links l \
             JOIN memories ms ON ms.id = l.source_id AND ms.deleted_at IS NULL \
             JOIN memories mt ON mt.id = l.target_id AND mt.deleted_at IS NULL \
             WHERE l.link_type = 'semantic' \
               AND l.traversal_count = 0 \
               AND l.last_traversed IS NULL \
               AND l.weight <= ? \
               AND l.created_at <= ? \
               AND {s_ms} AND {s_mt} AND {w_ms} \
             ORDER BY l.weight ASC, l.created_at ASC \
             LIMIT ?"
        );

        let conn = self.conn.lock().await;
        let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&max_w, &cutoff_rfc3339];
        for p in &s_params {
            dp.push(p);
        }
        for p in &s_params {
            dp.push(p);
        }
        for p in &w_params {
            dp.push(p);
        }
        dp.push(&lim);

        let mut stmt = conn.prepare(&select_sql)?;
        let rows = stmt.query_map(dp.as_slice(), |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (src, tgt) = row?;
            out.push((MemoryId(src), MemoryId(tgt), LinkType::Semantic));
        }
        Ok(out)
    }

    /// Atomically delete a batch of `(source_id, target_id, link_type)` edges only if they
    /// still have `traversal_count == 0`, returning the keys actually deleted (`D1`, `T3.1`/`T3.2`).
    pub async fn delete_untraversed_links_batch(
        &self,
        doomed: &[(MemoryId, MemoryId, LinkType)],
    ) -> Result<Vec<(MemoryId, MemoryId, LinkType)>> {
        if doomed.is_empty() {
            return Ok(Vec::new());
        }
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        let mut removed = Vec::with_capacity(doomed.len());
        {
            let mut del = tx.prepare(
                "DELETE FROM links WHERE source_id = ?1 AND target_id = ?2 AND link_type = ?3 \
                 AND traversal_count = 0",
            )?;
            for (src, tgt, lt) in doomed {
                let lt_str = enum_to_str(lt)?;
                let changed = del.execute(params![src.0, tgt.0, lt_str])?;
                if changed > 0 {
                    removed.push((src.clone(), tgt.clone(), *lt));
                }
            }
        }
        tx.commit()?;
        Ok(removed)
    }
}
