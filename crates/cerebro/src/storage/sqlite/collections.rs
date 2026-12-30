use anyhow::Result;
use chrono::Utc;
use rusqlite::params;

use super::{
    row::{row_to_raw, SELECT_COLS},
    SqliteStore,
};
use crate::{
    models::MemoryNode,
    types::{MemoryId, VisibilityScope},
};

const IN_CHUNK: usize = 500;

impl SqliteStore {
    // -----------------------------------------------------------------------
    // Agent registry
    // -----------------------------------------------------------------------

    /// Register or heartbeat an agent, preserving its original `registered_at` (`L-03` / `R-38`).
    pub async fn register_agent(
        &self,
        id: &str,
        name: &str,
        description: Option<&str>,
        metadata: &serde_json::Value,
    ) -> Result<()> {
        let conn = self.conn.lock().await;
        let now = Utc::now().to_rfc3339();
        let meta_str = serde_json::to_string(metadata)?;
        conn.execute(
            "INSERT INTO agents (id, name, description, registered_at, last_seen, metadata) \
             VALUES (?1, ?2, ?3, ?4, ?4, ?5) \
             ON CONFLICT(id) DO UPDATE SET \
               name        = excluded.name, \
               description = COALESCE(excluded.description, agents.description), \
               last_seen   = excluded.last_seen, \
               metadata    = CASE WHEN excluded.metadata = 'null' THEN agents.metadata ELSE excluded.metadata END",
            params![id, name, description, now, meta_str],
        )?;
        Ok(())
    }

    pub async fn list_agents(&self) -> Result<Vec<serde_json::Value>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, name, description, registered_at, last_seen, metadata \
             FROM agents ORDER BY name",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, Option<String>>(4)?,
                r.get::<_, String>(5)?,
            ))
        })?;
        let mut agents = Vec::new();
        for row in rows {
            let (id, name, desc, reg_at, last_seen, meta_str) = row?;
            let metadata: serde_json::Value =
                serde_json::from_str(&meta_str).unwrap_or(serde_json::Value::Null);
            agents.push(serde_json::json!({
                "id": id, "name": name, "description": desc,
                "registered_at": reg_at, "last_seen": last_seen,
                "metadata": metadata,
            }));
        }
        Ok(agents)
    }

    // -----------------------------------------------------------------------
    // Thread operations
    // -----------------------------------------------------------------------

    pub async fn list_threads(&self, scope: &VisibilityScope) -> Result<Vec<String>> {
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.thread_sql_filter();
        let sql = format!(
            "SELECT DISTINCT thread_id FROM memories \
             WHERE {scope_sql} AND deleted_at IS NULL AND thread_id IS NOT NULL \
             ORDER BY thread_id"
        );
        let dp: Vec<&dyn rusqlite::ToSql> = scope_params
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), |r| r.get::<_, String>(0))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub async fn get_thread_memories(
        &self,
        thread_id: &str,
        scope: &VisibilityScope,
    ) -> Result<Vec<MemoryNode>> {
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.thread_sql_filter();
        let sql = format!(
            "SELECT {SELECT_COLS} FROM memories \
             WHERE {scope_sql} AND deleted_at IS NULL AND thread_id = ? \
             ORDER BY created_at ASC"
        );
        let tid = thread_id.to_string();
        let mut dp: Vec<&dyn rusqlite::ToSql> = scope_params
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        dp.push(&tid as &dyn rusqlite::ToSql);
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), row_to_raw)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?.into_memory_node()?);
        }
        Ok(out)
    }

    /// Soft-delete thread memories owned by `scope` (`C-06`), evicting their
    /// `memories_ann` rowids + tombstoning `RabitqIndex` (`H-04`, `D23`) and returning
    /// the deleted `MemoryId`s so `StorageCoordinator::prune_thread` can evict them from `petgraph` (`H-11`).
    pub async fn prune_thread_ids(
        &self,
        thread_id: &str,
        scope: &VisibilityScope,
    ) -> Result<Vec<MemoryId>> {
        let (scope_sql, scope_params) = scope.write_sql_filter();
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        let sql = format!(
            "UPDATE memories SET deleted_at = ? \
             WHERE thread_id = ? AND deleted_at IS NULL AND {scope_sql} \
             RETURNING rowid, id"
        );
        let now = Utc::now().to_rfc3339();
        let tid = thread_id.to_string();
        let mut deleted = Vec::new();
        let mut deleted_rowids = Vec::new();
        {
            let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&now, &tid];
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

    pub async fn prune_thread(&self, thread_id: &str, scope: &VisibilityScope) -> Result<usize> {
        Ok(self.prune_thread_ids(thread_id, scope).await?.len())
    }

    // -----------------------------------------------------------------------
    // Inbox (tag-based messaging: tag = "to:{agent_id}")
    // -----------------------------------------------------------------------

    pub async fn check_inbox(
        &self,
        agent_id: &str,
        scope: &VisibilityScope,
        limit: usize,
    ) -> Result<Vec<MemoryNode>> {
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let tag_val = format!("to:{agent_id}");
        let limit_val = limit as i64;
        let sql = format!(
            "SELECT {SELECT_COLS} FROM memories \
             WHERE {scope_sql} AND deleted_at IS NULL \
               AND EXISTS (SELECT 1 FROM json_each(tags) WHERE value = ?) \
             ORDER BY created_at DESC LIMIT ?"
        );
        let mut dp: Vec<&dyn rusqlite::ToSql> = scope_params
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        dp.push(&tag_val as &dyn rusqlite::ToSql);
        dp.push(&limit_val as &dyn rusqlite::ToSql);
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), row_to_raw)?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?.into_memory_node()?);
        }
        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Tag operations (operate on memories.tags JSON array)
    // -----------------------------------------------------------------------

    pub async fn list_tags(&self, scope: &VisibilityScope) -> Result<Vec<serde_json::Value>> {
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let sql = format!(
            "SELECT value, COUNT(*) as cnt \
             FROM memories, json_each(memories.tags) \
             WHERE {scope_sql} AND deleted_at IS NULL \
             GROUP BY value ORDER BY cnt DESC"
        );
        let dp: Vec<&dyn rusqlite::ToSql> = scope_params
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
        })?;
        let mut out = Vec::new();
        for r in rows {
            let (tag, cnt) = r?;
            out.push(serde_json::json!({ "tag": tag, "count": cnt }));
        }
        Ok(out)
    }

    /// Tag removal, write-ownership-enforced (`C-06`).
    pub async fn delete_tag_everywhere(&self, tag: &str, scope: &VisibilityScope) -> Result<usize> {
        let (scope_sql, scope_params) = scope.write_sql_filter();
        let conn = self.conn.lock().await;
        let sql = format!(
            "UPDATE memories \
             SET tags = IFNULL(\
                 (SELECT json_group_array(value) FROM json_each(tags) WHERE value != ?1), '[]') \
             WHERE deleted_at IS NULL AND {scope_sql} \
               AND EXISTS (SELECT 1 FROM json_each(tags) WHERE value = ?1)"
        );
        let t = tag.to_string();
        let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&t];
        for s in &scope_params {
            dp.push(s);
        }
        Ok(conn.execute(&sql, dp.as_slice())?)
    }

    /// Tag rename, write-ownership-enforced (`C-06`) and deduplicating (`M-14`)
    /// so merging `old_tag -> new_tag` on a memory that already carries `new_tag`
    /// preserves original tag order without creating duplicate entries.
    pub async fn rename_tag_everywhere(
        &self,
        old_tag: &str,
        new_tag: &str,
        scope: &VisibilityScope,
    ) -> Result<usize> {
        if old_tag == new_tag {
            return Ok(0);
        }
        let (scope_sql, scope_params) = scope.write_sql_filter();
        let conn = self.conn.lock().await;
        let sql = format!(
            "UPDATE memories \
             SET tags = (\
                 SELECT json_group_array(val) FROM (\
                     SELECT \
                         CASE WHEN value = ?1 THEN ?2 ELSE value END AS val, \
                         MIN(key) AS first_pos \
                     FROM json_each(memories.tags) \
                     GROUP BY CASE WHEN value = ?1 THEN ?2 ELSE value END \
                     ORDER BY first_pos\
                 )\
             ) \
             WHERE deleted_at IS NULL AND {scope_sql} \
               AND EXISTS (SELECT 1 FROM json_each(tags) WHERE value = ?1)"
        );
        let ot = old_tag.to_string();
        let nt = new_tag.to_string();
        let mut dp: Vec<&dyn rusqlite::ToSql> = vec![&ot, &nt];
        for s in &scope_params {
            dp.push(s);
        }
        Ok(conn.execute(&sql, dp.as_slice())?)
    }
}
