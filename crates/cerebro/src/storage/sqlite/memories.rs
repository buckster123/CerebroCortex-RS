use std::collections::HashMap;

use anyhow::Result;
use chrono::{DateTime, Utc};
use rusqlite::{params, OptionalExtension};

use super::{
    row::{enum_to_str, row_to_raw, SELECT_COLS},
    ListFilter, SqliteStore,
};
use crate::{
    models::MemoryNode,
    types::{AgentId, MemoryId, MemoryLayer, MemoryType, Visibility, VisibilityScope},
};

const IN_CHUNK: usize = 500;

impl SqliteStore {
    pub async fn insert_memory(&self, node: &MemoryNode) -> Result<()> {
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;

        // R-36 / M-03: SQLite `INSERT OR REPLACE` deletes a conflicting row without
        // firing `AFTER DELETE` triggers when `recursive_triggers` is off, and
        // `memories_ann` is keyed by `memories.rowid` (`CB-005`). Evict any prior
        // FTS + `memories_ann` entries inside the same transaction before replacing.
        let prior_rowid: Option<i64> = tx
            .query_row(
                "SELECT rowid FROM memories WHERE id = ?1",
                params![node.id.0],
                |r| r.get(0),
            )
            .optional()?;
        tx.execute(
            "INSERT INTO memories_fts(memories_fts, rowid, id, content, tags) \
             SELECT 'delete', rowid, id, content, tags FROM memories \
             WHERE id = ?1 AND deleted_at IS NULL",
            params![node.id.0],
        )?;
        if let Some(old_rid) = prior_rowid {
            tx.execute(
                "DELETE FROM memories_ann WHERE memory_rowid = ?1",
                params![old_rid],
            )?;
        }

        tx.execute(
            "INSERT OR REPLACE INTO memories \
             (id, content, memory_type, layer, salience, tags, agent_id, visibility, \
              thread_id, emotional_valence, emotional_intensity, \
              created_at, updated_at, access_count, access_times, \
              fsrs_stability, fsrs_difficulty, fsrs_last_review, metadata) \
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19)",
            params![
                node.id.0,
                node.content,
                enum_to_str(&node.memory_type)?,
                enum_to_str(&node.layer)?,
                node.salience as f64,
                serde_json::to_string(&node.tags)?,
                node.agent_id.as_ref().map(|a| &a.0),
                enum_to_str(&node.visibility)?,
                node.thread_id,
                node.emotional_valence
                    .as_ref()
                    .map(enum_to_str)
                    .transpose()?,
                node.emotional_intensity as f64,
                node.created_at.to_rfc3339(),
                node.updated_at.to_rfc3339(),
                node.access_count as i64,
                serde_json::to_string(&node.access_times)?,
                node.strength.stability as f64,
                node.strength.difficulty as f64,
                node.strength.last_review.map(|t| t.to_rfc3339()),
                serde_json::to_string(&node.metadata)?,
            ],
        )?;
        tx.commit()?;
        if let Some(old_rid) = prior_rowid {
            self.ann.remove_rowids(&[old_rid]);
        }
        Ok(())
    }

    pub async fn get_memory(
        &self,
        id: &MemoryId,
        scope: &VisibilityScope,
    ) -> Result<Option<MemoryNode>> {
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let sql = format!(
            "SELECT {SELECT_COLS} FROM memories \
             WHERE id = ? AND {scope_sql} AND deleted_at IS NULL"
        );
        let id_str = id.0.clone();
        let mut dyn_params: Vec<&dyn rusqlite::ToSql> = vec![&id_str];
        for s in &scope_params {
            dyn_params.push(s);
        }
        let mut stmt = conn.prepare(&sql)?;
        let result = stmt.query_row(dyn_params.as_slice(), row_to_raw);
        match result {
            Ok(raw) => Ok(Some(raw.into_memory_node()?)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Candidates sharing at least one of `tags` via `json_each(memories.tags)` (`M-04` / `R-25`),
    /// preserving `snake_case` underscores and exact element equality.
    pub async fn find_by_any_tag(
        &self,
        exclude: &MemoryId,
        tags: &[String],
        scope: &VisibilityScope,
        limit: usize,
    ) -> Result<Vec<(MemoryId, Vec<String>)>> {
        if tags.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let placeholders = vec!["?"; tags.len()].join(", ");
        let sql = format!(
            "SELECT id, tags FROM memories \
             WHERE id != ? AND deleted_at IS NULL AND {scope_sql} \
               AND EXISTS (SELECT 1 FROM json_each(memories.tags) WHERE value IN ({placeholders})) \
             LIMIT ?"
        );
        let limit_i64 = limit as i64;
        let params_all: Vec<&dyn rusqlite::ToSql> =
            std::iter::once(&exclude.0 as &dyn rusqlite::ToSql)
                .chain(scope_params.iter().map(|s| s as &dyn rusqlite::ToSql))
                .chain(tags.iter().map(|t| t as &dyn rusqlite::ToSql))
                .chain(std::iter::once(&limit_i64 as &dyn rusqlite::ToSql))
                .collect();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params_all.as_slice(), |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, tags_json) = row?;
            let parsed: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
            out.push((MemoryId(id), parsed));
        }
        Ok(out)
    }

    /// Candidates whose `metadata.concepts` share at least one of `concepts` via
    /// `json_each(memories.metadata, '$.concepts')` (`M-04` / `R-25`).
    pub async fn find_by_any_concept(
        &self,
        exclude: &MemoryId,
        concepts: &[String],
        scope: &VisibilityScope,
        limit: usize,
    ) -> Result<Vec<(MemoryId, Vec<String>)>> {
        if concepts.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let placeholders = vec!["?"; concepts.len()].join(", ");
        let sql = format!(
            "SELECT id, metadata FROM memories \
             WHERE id != ? AND deleted_at IS NULL AND {scope_sql} \
               AND json_valid(memories.metadata) \
               AND json_type(memories.metadata, '$.concepts') = 'array' \
               AND EXISTS (\
                   SELECT 1 FROM json_each(memories.metadata, '$.concepts') \
                   WHERE value IN ({placeholders})\
               ) \
             LIMIT ?"
        );
        let limit_i64 = limit as i64;
        let params_all: Vec<&dyn rusqlite::ToSql> =
            std::iter::once(&exclude.0 as &dyn rusqlite::ToSql)
                .chain(scope_params.iter().map(|s| s as &dyn rusqlite::ToSql))
                .chain(concepts.iter().map(|c| c as &dyn rusqlite::ToSql))
                .chain(std::iter::once(&limit_i64 as &dyn rusqlite::ToSql))
                .collect();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params_all.as_slice(), |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, meta_json) = row?;
            let parsed: Vec<String> = serde_json::from_str::<serde_json::Value>(&meta_json)
                .ok()
                .and_then(|m| {
                    m.get("concepts")
                        .and_then(|c| serde_json::from_value(c.clone()).ok())
                })
                .unwrap_or_default();
            out.push((MemoryId(id), parsed));
        }
        Ok(out)
    }

    /// Highest-salience live memories sharing an emotional valence, scope-filtered.
    pub async fn find_same_valence(
        &self,
        exclude: &MemoryId,
        valence: &str,
        scope: &VisibilityScope,
        limit: usize,
    ) -> Result<Vec<(MemoryId, f32)>> {
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let sql = format!(
            "SELECT id, emotional_intensity FROM memories \
             WHERE id != ? AND deleted_at IS NULL AND emotional_valence = ? AND {scope_sql} \
             ORDER BY salience DESC LIMIT ?"
        );
        let limit_i64 = limit as i64;
        let params_all: Vec<&dyn rusqlite::ToSql> = [
            &exclude.0 as &dyn rusqlite::ToSql,
            &valence as &dyn rusqlite::ToSql,
        ]
        .into_iter()
        .chain(scope_params.iter().map(|s| s as &dyn rusqlite::ToSql))
        .chain(std::iter::once(&limit_i64 as &dyn rusqlite::ToSql))
        .collect();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params_all.as_slice(), |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)? as f32))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, intensity) = row?;
            out.push((MemoryId(id), intensity));
        }
        Ok(out)
    }

    /// Live memories with no live-endpoint link at all, oldest first.
    pub async fn list_linkless_memory_ids(&self, limit: usize) -> Result<Vec<MemoryId>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT m.id FROM memories m WHERE m.deleted_at IS NULL AND NOT EXISTS (
                SELECT 1 FROM links l
                JOIN memories other
                  ON other.id = CASE WHEN l.source_id = m.id
                                     THEN l.target_id ELSE l.source_id END
                WHERE (l.source_id = m.id OR l.target_id = m.id)
                  AND other.deleted_at IS NULL
             ) ORDER BY m.created_at LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |r| r.get::<_, String>(0))?;
        let mut out = Vec::new();
        for row in rows {
            out.push(MemoryId(row?));
        }
        Ok(out)
    }

    /// Live memories with no stored embedding vector, oldest first.
    pub async fn list_missing_embeddings(&self, limit: usize) -> Result<Vec<(MemoryId, String)>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, content FROM memories \
             WHERE embedding IS NULL AND deleted_at IS NULL \
             ORDER BY created_at LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |r| {
            Ok((MemoryId(r.get::<_, String>(0)?), r.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Soft-delete a memory, enforcing write-ownership (`C-06`) and evicting its
    /// `memories_ann` row + tombstoning `RabitqIndex` (`H-04`) in the same transaction (`M-03`).
    pub async fn delete_memory(&self, id: &MemoryId, scope: &VisibilityScope) -> Result<bool> {
        let (scope_sql, scope_params) = scope.write_sql_filter();
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        let sql = format!(
            "UPDATE memories SET deleted_at = ? \
             WHERE id = ? AND deleted_at IS NULL AND {scope_sql} \
             RETURNING rowid"
        );
        let now = Utc::now().to_rfc3339();
        let deleted_rowid: Option<i64> = {
            let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&now, &id.0];
            for s in &scope_params {
                dp.push(s);
            }
            tx.query_row(&sql, dp.as_slice(), |r| r.get(0)).optional()?
        };
        if let Some(rid) = deleted_rowid {
            tx.execute(
                "DELETE FROM memories_ann WHERE memory_rowid = ?1",
                params![rid],
            )?;
        }
        tx.commit()?;
        if let Some(rid) = deleted_rowid {
            self.ann.tombstone_rowids(&[rid]);
        }
        Ok(deleted_rowid.is_some())
    }

    pub async fn update_memory(&self, node: &MemoryNode) -> Result<()> {
        self.update_memory_noted(node, None, None).await
    }

    /// `update_memory` plus version provenance (`R-04`).
    pub async fn update_memory_noted(
        &self,
        node: &MemoryNode,
        edited_by: Option<&str>,
        change_note: Option<&str>,
    ) -> Result<()> {
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        let prior: Option<(String, String, f64, String)> = tx
            .query_row(
                "SELECT content, tags, salience, visibility \
                 FROM memories WHERE id = ? AND deleted_at IS NULL",
                params![node.id.0],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
            )
            .optional()?;
        if let Some((old_content, old_tags, old_salience, old_visibility)) = prior {
            if old_content != node.content {
                tx.execute(
                    "INSERT INTO memory_versions \
                     (memory_id, content, tags_json, salience, visibility, \
                      edited_by, edited_at, change_note) \
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                    params![
                        node.id.0,
                        old_content,
                        old_tags,
                        old_salience,
                        old_visibility,
                        edited_by,
                        Utc::now().to_rfc3339(),
                        change_note,
                    ],
                )?;
            }
        }
        tx.execute(
            "UPDATE memories SET \
             content=?2, memory_type=?3, layer=?4, salience=?5, tags=?6, agent_id=?7, \
             visibility=?8, thread_id=?9, emotional_valence=?10, emotional_intensity=?11, \
             updated_at=?12, access_count=?13, access_times=?14, \
             fsrs_stability=?15, fsrs_difficulty=?16, fsrs_last_review=?17, metadata=?18 \
             WHERE id=?1 AND deleted_at IS NULL",
            params![
                node.id.0,
                node.content,
                enum_to_str(&node.memory_type)?,
                enum_to_str(&node.layer)?,
                node.salience as f64,
                serde_json::to_string(&node.tags)?,
                node.agent_id.as_ref().map(|a| &a.0),
                enum_to_str(&node.visibility)?,
                node.thread_id,
                node.emotional_valence
                    .as_ref()
                    .map(enum_to_str)
                    .transpose()?,
                node.emotional_intensity as f64,
                Utc::now().to_rfc3339(),
                node.access_count as i64,
                serde_json::to_string(&node.access_times)?,
                node.strength.stability as f64,
                node.strength.difficulty as f64,
                node.strength.last_review.map(|t| t.to_rfc3339()),
                serde_json::to_string(&node.metadata)?,
            ],
        )?;
        let updated_rowid: Option<i64> = tx
            .query_row(
                "SELECT rowid FROM memories WHERE id = ?1 AND deleted_at IS NULL",
                params![node.id.0],
                |r| r.get(0),
            )
            .optional()?;
        tx.commit()?;
        if let Some(rid) = updated_rowid {
            self.ann.rescope_rowid(
                rid,
                node.visibility,
                node.agent_id.as_ref().map(|a| a.0.clone()),
            );
        }
        Ok(())
    }

    #[allow(clippy::type_complexity)]
    pub async fn record_accesses(
        &self,
        updates: &[(MemoryId, u32, String, f32, f32, Option<String>)],
    ) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        for (id, count, times_json, stability, difficulty, last_review) in updates {
            tx.execute(
                "UPDATE memories SET access_count = ?1, access_times = ?2, \
                 fsrs_stability = ?3, fsrs_difficulty = ?4, fsrs_last_review = ?5 \
                 WHERE id = ?6 AND deleted_at IS NULL",
                params![
                    *count as i64,
                    times_json,
                    *stability as f64,
                    *difficulty as f64,
                    last_review,
                    id.0
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub async fn list_memories_scoped(
        &self,
        scope: &VisibilityScope,
        filter: &ListFilter,
    ) -> Result<Vec<MemoryNode>> {
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let type_str: Option<String> = filter.memory_type.as_ref().map(enum_to_str).transpose()?;
        let deleted_clause = if filter.include_deleted {
            ""
        } else {
            "AND deleted_at IS NULL"
        };
        let type_clause = if type_str.is_some() {
            "AND memory_type = ?"
        } else {
            ""
        };
        let since_str = filter.since.map(|dt| dt.to_rfc3339());
        let since_clause = if since_str.is_some() {
            "AND julianday(created_at) >= julianday(?) - 0.00002"
        } else {
            ""
        };
        let order_clause = if since_str.is_some() {
            "ORDER BY created_at DESC"
        } else {
            "ORDER BY salience DESC, created_at DESC"
        };
        let sql = format!(
            "SELECT {SELECT_COLS} FROM memories \
             WHERE {scope_sql} {deleted_clause} {type_clause} {since_clause} \
             {order_clause} \
             LIMIT ? OFFSET ?"
        );
        let limit_val = filter.limit as i64;
        let offset_val = filter.offset as i64;

        let mut dyn_params: Vec<&dyn rusqlite::ToSql> = Vec::new();
        for s in &scope_params {
            dyn_params.push(s);
        }
        if let Some(ref ts) = type_str {
            dyn_params.push(ts);
        }
        if let Some(ref ss) = since_str {
            dyn_params.push(ss);
        }
        dyn_params.push(&limit_val);
        dyn_params.push(&offset_val);

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dyn_params.as_slice(), row_to_raw)?;
        let mut results = Vec::new();
        for row in rows {
            let node = row?.into_memory_node()?;
            if let Some(cutoff) = filter.since {
                if node.created_at <= cutoff {
                    continue;
                }
            }
            results.push(node);
        }
        Ok(results)
    }

    /// Exact-tag lookup: memories carrying **every** tag in `tags` (AND), scoped,
    /// newest first, evaluated via `json_each(memories.tags)`.
    pub async fn find_by_tags(
        &self,
        scope: &VisibilityScope,
        tags: &[String],
        limit: usize,
    ) -> Result<Vec<MemoryNode>> {
        if tags.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let tag_clause = "AND EXISTS (SELECT 1 FROM json_each(memories.tags) WHERE value = ?) "
            .repeat(tags.len());
        let sql = format!(
            "SELECT {SELECT_COLS} FROM memories \
             WHERE {scope_sql} AND deleted_at IS NULL {tag_clause} \
             ORDER BY created_at DESC LIMIT ?"
        );
        let limit_val = limit as i64;
        let mut dyn_params: Vec<&dyn rusqlite::ToSql> = Vec::new();
        for s in &scope_params {
            dyn_params.push(s);
        }
        for t in tags {
            dyn_params.push(t);
        }
        dyn_params.push(&limit_val);

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dyn_params.as_slice(), row_to_raw)?;
        let mut results = Vec::new();
        for row in rows {
            results.push(row?.into_memory_node()?);
        }
        Ok(results)
    }

    /// Exact-content probe within one `(agent_id, visibility)` space — thalamus gate 2 (`M-10`).
    pub async fn find_exact_content(
        &self,
        content: &str,
        agent_id: Option<&str>,
        visibility: Visibility,
    ) -> Result<Option<MemoryId>> {
        let vis_str = enum_to_str(&visibility)?;
        let conn = self.conn.lock().await;
        let id: Option<String> = conn
            .query_row(
                "SELECT id FROM memories \
                 WHERE content = ?1 AND agent_id IS ?2 AND visibility = ?3 \
                   AND deleted_at IS NULL LIMIT 1",
                params![content, agent_id, vis_str],
                |r| r.get(0),
            )
            .optional()?;
        Ok(id.map(MemoryId))
    }

    /// Hard-delete a single memory and all dependent rows, enforcing write ownership (`C-06`).
    pub async fn purge_memory(&self, id: &MemoryId, scope: &VisibilityScope) -> Result<bool> {
        let (scope_sql, scope_params) = scope.write_sql_filter();
        let mut conn = self.conn.lock().await;
        let owned = {
            let sql = format!("SELECT 1 FROM memories WHERE id = ? AND {scope_sql}");
            let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&id.0];
            for s in &scope_params {
                dp.push(s);
            }
            conn.prepare(&sql)?.exists(dp.as_slice())?
        };
        if !owned {
            return Ok(false);
        }
        let tx = conn.transaction()?;
        let doomed_rowid: Option<i64> = tx
            .query_row(
                "SELECT rowid FROM memories WHERE id = ?1",
                params![id.0],
                |r| r.get(0),
            )
            .optional()?;
        if let Some(rid) = doomed_rowid {
            tx.execute(
                "DELETE FROM memories_ann WHERE memory_rowid = ?1",
                params![rid],
            )?;
        }
        tx.execute(
            "DELETE FROM links WHERE source_id = ?1 OR target_id = ?1",
            params![id.0],
        )?;
        tx.execute(
            "DELETE FROM memory_versions WHERE memory_id = ?",
            params![id.0],
        )?;
        tx.execute(
            "DELETE FROM vision_embeddings WHERE memory_id = ?",
            params![id.0],
        )?;
        let changed = tx.execute("DELETE FROM memories WHERE id = ?", params![id.0])?;
        tx.commit()?;
        if let Some(rid) = doomed_rowid {
            self.ann.remove_rowids(&[rid]);
        }
        Ok(changed > 0)
    }

    /// Hard-delete all soft-deleted memories owned by `scope` (`C-06`).
    pub async fn purge_all_deleted(&self, scope: &VisibilityScope) -> Result<usize> {
        self.purge_deleted_older_than(scope, None).await
    }

    /// Hard-delete soft-deleted memories owned by `scope`, optionally restricted
    /// to rows whose `deleted_at` is at least `older_than_days` old (`C-06`, `R-17`).
    pub async fn purge_deleted_older_than(
        &self,
        scope: &VisibilityScope,
        older_than_days: Option<u32>,
    ) -> Result<usize> {
        let (scope_sql, mut bound_strings) = scope.write_sql_filter();
        let age_sql = if let Some(days) = older_than_days {
            let cutoff = (Utc::now() - chrono::Duration::days(days as i64)).to_rfc3339();
            bound_strings.push(cutoff);
            " AND deleted_at <= ?"
        } else {
            ""
        };
        let doomed = format!(
            "SELECT id FROM memories WHERE deleted_at IS NOT NULL AND {scope_sql}{age_sql}"
        );
        let mut conn = self.conn.lock().await;
        let dp: Vec<&dyn rusqlite::ToSql> = bound_strings
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        let tx = conn.transaction()?;
        let doomed_rowids: Vec<i64> = {
            let rid_sql = format!(
                "SELECT rowid FROM memories WHERE deleted_at IS NOT NULL AND {scope_sql}{age_sql}"
            );
            let mut stmt = tx.prepare(&rid_sql)?;
            let rows = stmt.query_map(dp.as_slice(), |r| r.get::<_, i64>(0))?;
            let mut out = Vec::new();
            for r in rows {
                out.push(r?);
            }
            out
        };
        if !doomed_rowids.is_empty() {
            for rchunk in doomed_rowids.chunks(IN_CHUNK) {
                let placeholders = vec!["?"; rchunk.len()].join(", ");
                let sql =
                    format!("DELETE FROM memories_ann WHERE memory_rowid IN ({placeholders})");
                let rdp: Vec<&dyn rusqlite::ToSql> =
                    rchunk.iter().map(|r| r as &dyn rusqlite::ToSql).collect();
                tx.execute(&sql, rdp.as_slice())?;
            }
        }
        tx.execute(
            &format!("DELETE FROM links WHERE source_id IN ({doomed})"),
            dp.as_slice(),
        )?;
        tx.execute(
            &format!("DELETE FROM links WHERE target_id IN ({doomed})"),
            dp.as_slice(),
        )?;
        tx.execute(
            &format!("DELETE FROM memory_versions WHERE memory_id IN ({doomed})"),
            dp.as_slice(),
        )?;
        tx.execute(
            &format!("DELETE FROM vision_embeddings WHERE memory_id IN ({doomed})"),
            dp.as_slice(),
        )?;
        let changed = tx.execute(
            &format!("DELETE FROM memories WHERE id IN ({doomed})"),
            dp.as_slice(),
        )?;
        tx.commit()?;
        if !doomed_rowids.is_empty() {
            self.ann.remove_rowids(&doomed_rowids);
        }
        Ok(changed)
    }

    /// Restore a soft-deleted memory owned by `scope` (`C-06`) and re-index its
    /// stored embedding into `memories_ann` + `RabitqIndex` (`H-04`, `D23`).
    pub async fn restore_memory(&self, id: &MemoryId, scope: &VisibilityScope) -> Result<bool> {
        let (scope_sql, scope_params) = scope.write_sql_filter();
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        let sql = format!(
            "UPDATE memories SET deleted_at = NULL \
             WHERE id = ? AND deleted_at IS NOT NULL AND {scope_sql}"
        );
        let changed = {
            let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&id.0];
            for s in &scope_params {
                dp.push(s);
            }
            tx.execute(&sql, dp.as_slice())?
        };
        #[cfg(feature = "embeddings")]
        let mut pending_ann = None;
        #[cfg(feature = "embeddings")]
        if changed > 0 {
            type RestoredEmbeddingRow = (i64, String, Option<String>, Option<Vec<u8>>);
            let row_opt: Option<RestoredEmbeddingRow> = tx
                .query_row(
                    "SELECT rowid, visibility, agent_id, embedding \
                     FROM memories WHERE id = ?1 AND deleted_at IS NULL",
                    params![id.0],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
                )
                .optional()?;
            if let Some((rowid, vis_s, agent_opt, Some(blob))) = row_opt {
                if blob.len() == cerebro_ann::DEFAULT_ANN_DIM * 4 {
                    let emb = crate::storage::vector::blob_to_vec(&blob);
                    let vis = crate::storage::ann::parse_visibility_str(&vis_s);
                    pending_ann = self
                        .ann
                        .persist_in_tx(&tx, rowid, &id.0, vis, agent_opt, &emb)?;
                }
            }
        }
        tx.commit()?;
        #[cfg(feature = "embeddings")]
        if let Some(pending) = pending_ann {
            self.ann.apply_committed_upsert(pending)?;
        }
        Ok(changed > 0)
    }

    /// Bulk-load memories by ID list, chunked at 500 IDs per `IN` clause (`L-03`).
    pub async fn get_memories_by_ids(
        &self,
        ids: &[MemoryId],
        scope: &VisibilityScope,
    ) -> Result<Vec<MemoryNode>> {
        if ids.is_empty() {
            return Ok(vec![]);
        }
        let (scope_sql, scope_params) = scope.sql_filter();
        let conn = self.conn.lock().await;
        let mut results = Vec::new();

        for chunk in ids.chunks(IN_CHUNK) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let sql = format!(
                "SELECT {SELECT_COLS} FROM memories \
                 WHERE id IN ({placeholders}) AND {scope_sql} AND deleted_at IS NULL"
            );
            let id_strs: Vec<&str> = chunk.iter().map(|id| id.0.as_str()).collect();
            let mut dyn_params: Vec<&dyn rusqlite::ToSql> =
                id_strs.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            for s in &scope_params {
                dyn_params.push(s);
            }
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(dyn_params.as_slice(), row_to_raw)?;
            for row in rows {
                results.push(row?.into_memory_node()?);
            }
        }
        Ok(results)
    }

    /// Bulk-load frozen embedding vectors by ID list (`PF-05`), chunked at 500 IDs
    /// and pre-filtered to live memories matching `expected_dim` (`f32` elements).
    pub async fn get_embeddings_by_ids(
        &self,
        ids: &[MemoryId],
        expected_dim: usize,
    ) -> Result<HashMap<MemoryId, Vec<f32>>> {
        if ids.is_empty() || expected_dim == 0 {
            return Ok(HashMap::new());
        }
        let expected_bytes = (expected_dim * std::mem::size_of::<f32>()) as i64;
        let conn = self.conn.lock().await;
        let mut out = HashMap::new();

        for chunk in ids.chunks(IN_CHUNK) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let sql = format!(
                "SELECT id, embedding FROM memories \
                 WHERE id IN ({placeholders}) AND deleted_at IS NULL \
                   AND embedding IS NOT NULL AND length(embedding) = ?"
            );
            let id_strs: Vec<&str> = chunk.iter().map(|id| id.0.as_str()).collect();
            let mut dyn_params: Vec<&dyn rusqlite::ToSql> =
                id_strs.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            dyn_params.push(&expected_bytes);

            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(dyn_params.as_slice(), |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))
            })?;
            for row in rows {
                let (id, blob) = row?;
                out.insert(MemoryId(id), crate::storage::vector::blob_to_vec(&blob));
            }
        }
        Ok(out)
    }

    /// All non-deleted memory IDs.
    pub async fn list_all_memory_ids(&self) -> Result<Vec<MemoryId>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare("SELECT id FROM memories WHERE deleted_at IS NULL")?;
        let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
        let mut ids = Vec::new();
        for row in rows {
            ids.push(MemoryId(row?));
        }
        Ok(ids)
    }

    /// Bulk-fetch `(visibility, agent_id)` for spreading activation scope gating (`CB-008`).
    pub async fn get_visibility_meta(
        &self,
        ids: &[MemoryId],
    ) -> Result<HashMap<MemoryId, (Visibility, Option<AgentId>)>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        let conn = self.conn.lock().await;
        let mut map = HashMap::new();
        for chunk in ids.chunks(IN_CHUNK) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let sql = format!(
                "SELECT id, visibility, agent_id FROM memories \
                 WHERE id IN ({placeholders}) AND deleted_at IS NULL"
            );
            let id_strs: Vec<&str> = chunk.iter().map(|id| id.0.as_str()).collect();
            let dyn_params: Vec<&dyn rusqlite::ToSql> =
                id_strs.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(dyn_params.as_slice(), |row| {
                let id: String = row.get(0)?;
                let vis: String = row.get(1)?;
                let agent: Option<String> = row.get(2)?;
                Ok((id, vis, agent))
            })?;
            for row in rows {
                let (id, vis, agent) = row?;
                let visibility = match vis.as_str() {
                    "private" => Visibility::Private,
                    "thread" => Visibility::Thread,
                    _ => Visibility::Shared,
                };
                map.insert(MemoryId(id), (visibility, agent.map(AgentId)));
            }
        }
        Ok(map)
    }

    pub async fn list_deleted_memories(
        &self,
        scope: &VisibilityScope,
        limit: usize,
    ) -> Result<Vec<MemoryNode>> {
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let sql = format!(
            "SELECT {SELECT_COLS} FROM memories WHERE {scope_sql} AND deleted_at IS NOT NULL \
             ORDER BY deleted_at DESC LIMIT ?"
        );
        let limit_val = limit as i64;
        let mut dp: Vec<&dyn rusqlite::ToSql> = scope_params
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        dp.push(&limit_val);
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), row_to_raw)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?.into_memory_node()?);
        }
        Ok(out)
    }

    /// Bulk soft-delete, write-ownership-enforced (`C-06`), chunked at 500 IDs (`L-03`),
    /// and evicting soft-deleted rowids from `memory_vectors` (`H-04`).
    pub async fn bulk_delete(
        &self,
        ids: &[MemoryId],
        scope: &VisibilityScope,
    ) -> Result<Vec<MemoryId>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let (scope_sql, scope_params) = scope.write_sql_filter();
        let now = Utc::now().to_rfc3339();
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        let mut deleted = Vec::new();
        let mut deleted_rowids = Vec::new();

        for chunk in ids.chunks(IN_CHUNK) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let sql = format!(
                "UPDATE memories SET deleted_at = ? \
                 WHERE id IN ({placeholders}) AND deleted_at IS NULL AND {scope_sql} \
                 RETURNING rowid, id"
            );
            let id_strs: Vec<&str> = chunk.iter().map(|id| id.0.as_str()).collect();
            let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&now as &dyn rusqlite::ToSql];
            for s in &id_strs {
                dp.push(s);
            }
            for s in &scope_params {
                dp.push(s);
            }
            let mut stmt = tx.prepare(&sql)?;
            let rows = stmt.query_map(dp.as_slice(), |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))
            })?;
            for r in rows {
                let (rowid, id) = r?;
                deleted_rowids.push(rowid);
                deleted.push(MemoryId(id));
            }
        }

        if !deleted_rowids.is_empty() {
            for rchunk in deleted_rowids.chunks(IN_CHUNK) {
                let placeholders = vec!["?"; rchunk.len()].join(", ");
                let sql =
                    format!("DELETE FROM memories_ann WHERE memory_rowid IN ({placeholders})");
                let dp: Vec<&dyn rusqlite::ToSql> =
                    rchunk.iter().map(|r| r as &dyn rusqlite::ToSql).collect();
                tx.execute(&sql, dp.as_slice())?;
            }
        }

        tx.commit()?;
        if !deleted_rowids.is_empty() {
            self.ann.tombstone_rowids(&deleted_rowids);
        }
        Ok(deleted)
    }

    /// Re-scope a memory (`private` ↔ `shared`), ownership-gated (`CB-018` / `C-07`).
    /// Publishing `private -> shared` (`target_agent_id == None`) preserves the original
    /// `agent_id` authorship instead of wiping it to `NULL` (`C-07`).
    pub async fn share_memory(
        &self,
        memory_id: &MemoryId,
        target_agent_id: Option<&str>,
        scope: &VisibilityScope,
    ) -> Result<bool> {
        let (scope_sql, scope_params) = scope.sql_filter();
        let conn = self.conn.lock().await;
        let row: Option<Option<String>> = {
            let sql = format!(
                "SELECT agent_id FROM memories WHERE id = ? AND deleted_at IS NULL AND {scope_sql}"
            );
            let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&memory_id.0];
            for s in &scope_params {
                dp.push(s);
            }
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query_map(dp.as_slice(), |r| r.get::<_, Option<String>>(0))?;
            match rows.next() {
                Some(r) => Some(r?),
                None => None,
            }
        };
        let Some(owner) = row else {
            return Ok(false);
        };
        if !scope.can_write(owner.as_deref().map(|s| AgentId(s.to_string())).as_ref()) {
            let caller = scope
                .agent_id
                .as_ref()
                .map(|a| a.0.as_str())
                .unwrap_or("shared_only");
            anyhow::bail!(
                "share_memory refused: {} is not owned by {} — only the owning agent \
                 (or the node admin) may re-scope a memory; a shared/ownerless memory \
                 belongs to the commons",
                memory_id.0,
                caller
            );
        }
        let changed = if let Some(aid) = target_agent_id {
            conn.execute(
                "UPDATE memories SET visibility='private', agent_id=?1 \
                 WHERE id=?2 AND deleted_at IS NULL",
                params![aid, memory_id.0],
            )?
        } else {
            conn.execute(
                "UPDATE memories SET visibility='shared' \
                 WHERE id=?1 AND deleted_at IS NULL",
                params![memory_id.0],
            )?
        };
        if changed > 0 {
            if let Some((rowid, vis_s, agent_opt)) = conn
                .query_row(
                    "SELECT rowid, visibility, agent_id FROM memories \
                     WHERE id = ?1 AND deleted_at IS NULL",
                    params![memory_id.0],
                    |r| {
                        Ok((
                            r.get::<_, i64>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, Option<String>>(2)?,
                        ))
                    },
                )
                .optional()?
            {
                let vis = match vis_s.as_str() {
                    "private" => Visibility::Private,
                    "thread" => Visibility::Thread,
                    _ => Visibility::Shared,
                };
                self.ann.rescope_rowid(rowid, vis, agent_opt);
            }
        }
        Ok(changed > 0)
    }

    /// SQL-pushed Dream Phase 7 (`pruning`) candidate query (`H-06`).
    ///
    /// Directly queries stale `prune_candidate`-flagged rows and stale low-salience
    /// `sensory` rows owned by `scope` (ordered lowest-salience-first), eliminating
    /// the `ORDER BY salience DESC LIMIT 1000` starvation cliff on `>1,000`-memory brains.
    pub async fn list_prune_candidates(
        &self,
        scope: &VisibilityScope,
        cutoff_rfc3339: &str,
        max_sensory_salience: f32,
        limit: usize,
    ) -> Result<Vec<MemoryNode>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let (scope_sql, scope_params) = scope.write_sql_filter();
        let conn = self.conn.lock().await;
        let sql = format!(
            "SELECT {SELECT_COLS} FROM memories \
             WHERE {scope_sql} \
               AND deleted_at IS NULL \
               AND created_at <= ? \
               AND (\
                   (layer = 'sensory' AND salience <= ?) \
                   OR EXISTS (SELECT 1 FROM json_each(memories.tags) WHERE value = 'prune_candidate')\
               ) \
             ORDER BY salience ASC, created_at ASC \
             LIMIT ?"
        );
        let max_sal = max_sensory_salience as f64;
        let limit_i64 = limit as i64;
        let mut dp: Vec<&dyn rusqlite::ToSql> = scope_params
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        dp.push(&cutoff_rfc3339);
        dp.push(&max_sal);
        dp.push(&limit_i64);

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), row_to_raw)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?.into_memory_node()?);
        }
        Ok(out)
    }

    /// Scoped, non-`Sensory` random candidate sampling for Dream Phase 8 (`REM`) (`M-12` / `PF-03`).
    pub async fn sample_rem_candidates(
        &self,
        scope: &VisibilityScope,
        limit: usize,
    ) -> Result<Vec<MemoryNode>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let (scope_sql, scope_params) = scope.sql_filter();
        let conn = self.conn.lock().await;
        let sql = format!(
            "SELECT {SELECT_COLS} FROM memories \
             WHERE {scope_sql} AND deleted_at IS NULL AND layer != 'sensory' \
             ORDER BY RANDOM() LIMIT ?"
        );
        let limit_i64 = limit as i64;
        let mut dp: Vec<&dyn rusqlite::ToSql> = scope_params
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        dp.push(&limit_i64);

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), row_to_raw)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?.into_memory_node()?);
        }
        Ok(out)
    }

    /// Fetch up to `limit` unit-norm embeddings of active unresolved `Prospective`
    /// intentions for Layer-5 apical goal amplification (`L1`, `D16`).
    ///
    /// When `scope.agent_id` is set, restricts to the caller's own intentions or
    /// shared intentions explicitly addressed via `to:{caller}` (`HADRON` #1).
    pub async fn get_open_intention_embeddings(
        &self,
        scope: &VisibilityScope,
        expected_dim: usize,
        limit: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if limit == 0 || expected_dim == 0 {
            return Ok(Vec::new());
        }
        let expected_bytes = (expected_dim * std::mem::size_of::<f32>()) as i64;
        let fetch_cap = limit.saturating_mul(6).max(24) as i64;
        let (scope_sql, scope_params) = scope.sql_filter();
        let sql = format!(
            "SELECT agent_id, tags, embedding FROM memories \
             WHERE memory_type = 'prospective' AND deleted_at IS NULL \
               AND embedding IS NOT NULL AND length(embedding) = ? \
               AND {scope_sql} \
             ORDER BY salience DESC, created_at DESC LIMIT ?"
        );

        let conn = self.conn.lock().await;
        let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&expected_bytes];
        for p in &scope_params {
            dp.push(p);
        }
        dp.push(&fetch_cap);

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), |r| {
            Ok((
                r.get::<_, Option<String>>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Vec<u8>>(2)?,
            ))
        })?;

        let caller_str = scope.agent_id.as_ref().map(|a| a.0.as_str());
        let to_caller_tag = caller_str.map(|c| format!("to:{c}"));
        let mut out = Vec::with_capacity(limit);

        for row in rows {
            if out.len() >= limit {
                break;
            }
            let (owner_opt, tags_json, blob) = row?;
            let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
            if tags
                .iter()
                .any(|t| t == "status:resolved" || t == "undo_snapshot")
            {
                continue;
            }
            if let Some(caller) = caller_str {
                let owned = owner_opt.as_deref() == Some(caller);
                let addressed = to_caller_tag
                    .as_ref()
                    .is_some_and(|tag| tags.iter().any(|t| t == tag));
                if !owned && !addressed {
                    continue;
                }
            }
            let vec = crate::storage::vector::blob_to_vec(&blob);
            if let Some(unit) = crate::jepa::l2_normalize_checked(&vec) {
                out.push(unit);
            }
        }

        Ok(out)
    }

    /// Single-scan lightweight node headers for offline Dream & `/stats.topology`
    /// directed flag complex analysis (`T0.2`, `MSG-011` Guard #1).
    ///
    /// Loads zero `content`, `embedding`, or `access_times` payloads while
    /// enforcing fail-closed `VisibilityScope` filtering and computing
    /// `is_session_note` directly in SQLite.
    pub async fn load_topology_headers(
        &self,
        scope: &VisibilityScope,
    ) -> Result<HashMap<MemoryId, crate::topology::NodeTopoHeader>> {
        let (scope_sql, scope_params) = scope.sql_filter();
        let sql = format!(
            "SELECT id, memory_type, layer, salience, created_at, visibility, agent_id, \
                    CASE WHEN json_valid(tags) THEN \
                      EXISTS (SELECT 1 FROM json_each(tags) WHERE value = 'session_note') \
                    ELSE 0 END \
             FROM memories \
             WHERE {scope_sql} AND deleted_at IS NULL"
        );

        let conn = self.conn.lock().await;
        let dp: Vec<&dyn rusqlite::ToSql> = scope_params
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, f64>(3)? as f32,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, Option<String>>(6)?,
                r.get::<_, i64>(7)? != 0,
            ))
        })?;

        let mut out = HashMap::new();
        for row in rows {
            let (id_s, mt_s, layer_s, sal, created_s, vis_s, agent_opt, is_sn) = row?;
            let memory_type = match mt_s.as_str() {
                "episodic" => MemoryType::Episodic,
                "procedural" => MemoryType::Procedural,
                "affective" => MemoryType::Affective,
                "prospective" => MemoryType::Prospective,
                "schematic" => MemoryType::Schematic,
                _ => MemoryType::Semantic,
            };
            let layer = match layer_s.as_str() {
                "sensory" => MemoryLayer::Sensory,
                "long_term" => MemoryLayer::LongTerm,
                "cortex" => MemoryLayer::Cortex,
                _ => MemoryLayer::Working,
            };
            let visibility = match vis_s.as_str() {
                "private" => Visibility::Private,
                "thread" => Visibility::Thread,
                _ => Visibility::Shared,
            };
            let created_at = DateTime::parse_from_rfc3339(&created_s)
                .map(|dt| dt.with_timezone(&Utc))
                .unwrap_or_else(|_| Utc::now());
            let id = MemoryId(id_s);
            out.insert(
                id.clone(),
                crate::topology::NodeTopoHeader {
                    id,
                    memory_type,
                    layer,
                    salience: sal.clamp(0.0, 1.0),
                    created_at,
                    visibility,
                    agent_id: agent_opt.map(AgentId),
                    is_session_note: is_sn,
                },
            );
        }
        Ok(out)
    }

    /// Select up to `limit` (`<= 512`) live `384d`-embedded BTSP/somatic hazards and
    /// `skill_champion` procedures for L2-resident [`cerebro_spinal::HotHazardSlab`] (`D23`).
    pub async fn list_hot_reflex_seeds(
        &self,
        limit: usize,
    ) -> Result<Vec<(String, cerebro_spinal::HotSlotKind, Vec<f32>)>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let expected_bytes = (cerebro_spinal::HOT_SLAB_DIM * std::mem::size_of::<f32>()) as i64;
        let cap = limit as i64;
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, memory_type, embedding
             FROM memories
             WHERE deleted_at IS NULL
               AND embedding IS NOT NULL
               AND length(embedding) = ?1
               AND (
                   (memory_type = 'procedural' AND (
                       salience >= 0.85
                       OR (json_valid(tags) AND EXISTS (
                           SELECT 1 FROM json_each(memories.tags) WHERE value = 'skill_champion'
                       ))
                   ))
                   OR (salience >= 0.80 AND (
                       (json_valid(tags) AND EXISTS (
                           SELECT 1 FROM json_each(memories.tags)
                           WHERE value IN ('somatic_hazard', 'btsp_plateau', 'spinal_btsp')
                       ))
                       OR (json_valid(metadata) AND json_extract(metadata, '$.l5_plasticity')
                           IN ('btsp_plateau', 'btsp_two_key_plateau'))
                   ))
               )
             ORDER BY salience DESC, updated_at DESC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![expected_bytes, cap], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Vec<u8>>(2)?,
            ))
        })?;
        let mut out = Vec::new();
        for r in rows {
            let (id, mt, blob) = r?;
            let kind = if mt == "procedural" {
                cerebro_spinal::HotSlotKind::Procedure
            } else {
                cerebro_spinal::HotSlotKind::Hazard
            };
            out.push((id, kind, crate::storage::vector::blob_to_vec(&blob)));
        }
        Ok(out)
    }

    /// Apply coalesced background `SpinalWalEvent::RehearsalTouch` `access_count` deltas
    /// in a single batched SQLite transaction (`RFC-KLM-01` §2.1 #3, `D23`).
    pub async fn apply_coalesced_rehearsal_touches(&self, deltas: &[(i64, u32)]) -> Result<usize> {
        if deltas.is_empty() {
            return Ok(0);
        }
        let now = Utc::now().to_rfc3339();
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        let mut updated = 0usize;
        {
            let mut stmt = tx.prepare(
                "UPDATE memories
                 SET access_count = access_count + ?1,
                     updated_at = ?2
                 WHERE rowid = ?3 AND deleted_at IS NULL",
            )?;
            for &(rowid, count) in deltas {
                if count > 0 {
                    updated += stmt.execute(params![count as i64, now, rowid])?;
                }
            }
        }
        tx.commit()?;
        Ok(updated)
    }
}
