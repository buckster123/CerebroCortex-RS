use std::collections::HashSet;

use anyhow::Result;
use chrono::Utc;
use rusqlite::params;

use super::SqliteStore;
use crate::types::MemoryId;

const IN_CHUNK: usize = 500;

impl SqliteStore {
    pub async fn create_episode(
        &self,
        id: &str,
        title: Option<&str>,
        agent_id: Option<&str>,
        thread_id: Option<&str>,
    ) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO episodes \
             (id, title, agent_id, thread_id, started_at, memory_ids, metadata, consolidated) \
             VALUES (?1, ?2, ?3, ?4, ?5, '[]', 'null', 0)",
            params![id, title, agent_id, thread_id, Utc::now().to_rfc3339()],
        )?;
        Ok(())
    }

    /// Append or replace a step inside `episode_id` in one atomic transaction (`M-03`, `H-15`, `R-39`).
    ///
    /// - Accepts either an explicit `i64` / `Some(idx)` or `None` (which atomically
    ///   allocates `COALESCE(MAX(step_index) + 1, 0)` instead of overwriting Step 0).
    /// - Appends `memory_id` to `episodes.memory_ids` without duplicating existing IDs.
    pub async fn add_episode_step(
        &self,
        episode_id: &str,
        step_index: impl Into<Option<i64>>,
        description: &str,
        memory_id: Option<&str>,
    ) -> Result<i64> {
        let requested_idx = step_index.into();
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;

        let idx: i64 = match requested_idx {
            Some(i) => i,
            None => tx.query_row(
                "SELECT COALESCE(MAX(step_index) + 1, 0) FROM episode_steps WHERE episode_id = ?1",
                params![episode_id],
                |r| r.get(0),
            )?,
        };

        tx.execute(
            "INSERT OR REPLACE INTO episode_steps \
             (episode_id, step_index, description, memory_id, timestamp) \
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                episode_id,
                idx,
                description,
                memory_id,
                Utc::now().to_rfc3339()
            ],
        )?;

        if let Some(mid) = memory_id {
            tx.execute(
                "UPDATE episodes \
                 SET memory_ids = json_insert(memory_ids, '$[#]', ?1) \
                 WHERE id = ?2 \
                   AND NOT EXISTS (SELECT 1 FROM json_each(episodes.memory_ids) WHERE value = ?1)",
                params![mid, episode_id],
            )?;
        }

        tx.commit()?;
        Ok(idx)
    }

    pub async fn end_episode(&self, episode_id: &str, summary: Option<&str>) -> Result<bool> {
        let conn = self.conn.lock().await;
        Ok(conn.execute(
            "UPDATE episodes SET ended_at=?1, summary=?2 WHERE id=?3 AND ended_at IS NULL",
            params![Utc::now().to_rfc3339(), summary, episode_id],
        )? > 0)
    }

    /// Merge additive JSON key/value metadata into `episodes.metadata` (`SP2`, zero-DDL `D21`).
    pub async fn merge_episode_metadata(
        &self,
        episode_id: &str,
        patch: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<bool> {
        if patch.is_empty() {
            return Ok(false);
        }
        let conn = self.conn.lock().await;
        let current_raw: Option<String> = match conn.query_row(
            "SELECT metadata FROM episodes WHERE id = ?1",
            params![episode_id],
            |r| r.get(0),
        ) {
            Ok(s) => Some(s),
            Err(rusqlite::Error::QueryReturnedNoRows) => return Ok(false),
            Err(e) => return Err(e.into()),
        };
        let mut obj = current_raw
            .as_deref()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok())
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        for (k, v) in patch {
            obj.insert(k.clone(), v.clone());
        }
        let updated = serde_json::Value::Object(obj).to_string();
        Ok(conn.execute(
            "UPDATE episodes SET metadata = ?1 WHERE id = ?2",
            params![updated, episode_id],
        )? > 0)
    }

    /// Auto-close stale open episodes whose `started_at` is older than `max_age_hours`.
    pub async fn close_stale_episodes(&self, max_age_hours: i64) -> Result<usize> {
        let cutoff = (Utc::now() - chrono::Duration::hours(max_age_hours)).to_rfc3339();
        let conn = self.conn.lock().await;
        let n = conn.execute(
            "UPDATE episodes \
             SET ended_at = ?1, \
                 title    = COALESCE(title, '(auto-closed)'), \
                 summary  = COALESCE(summary, 'auto-closed: stale open episode') \
             WHERE ended_at IS NULL AND started_at < ?2",
            params![Utc::now().to_rfc3339(), cutoff],
        )?;
        Ok(n)
    }

    pub async fn get_episode_raw(&self, episode_id: &str) -> Result<Option<serde_json::Value>> {
        let conn = self.conn.lock().await;
        let ep = conn.query_row(
            "SELECT id, title, agent_id, thread_id, started_at, ended_at, summary, \
                    memory_ids, metadata, consolidated \
             FROM episodes WHERE id = ?",
            params![episode_id],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, Option<String>>(1)?,
                    r.get::<_, Option<String>>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, Option<String>>(5)?,
                    r.get::<_, Option<String>>(6)?,
                    r.get::<_, String>(7)?,
                    r.get::<_, String>(8)?,
                    r.get::<_, i64>(9)?,
                ))
            },
        );
        match ep {
            Ok((
                id,
                title,
                aid,
                tid,
                started_at,
                ended_at,
                summary,
                mem_ids_str,
                meta_str,
                consolidated,
            )) => {
                let memory_ids: serde_json::Value =
                    serde_json::from_str(&mem_ids_str).unwrap_or(serde_json::json!([]));
                let metadata: serde_json::Value =
                    serde_json::from_str(&meta_str).unwrap_or(serde_json::Value::Null);
                let mut stmt = conn.prepare(
                    "SELECT step_index, description, memory_id, timestamp \
                     FROM episode_steps WHERE episode_id = ? ORDER BY step_index",
                )?;
                let step_rows = stmt.query_map(params![&id], |r| {
                    Ok((
                        r.get::<_, i64>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, Option<String>>(2)?,
                        r.get::<_, String>(3)?,
                    ))
                })?;
                let mut steps = Vec::new();
                for sr in step_rows {
                    let (idx, desc, mid, ts) = sr?;
                    steps.push(serde_json::json!({
                        "step_index": idx,
                        "description": desc,
                        "memory_id": mid,
                        "timestamp": ts,
                    }));
                }
                Ok(Some(serde_json::json!({
                    "id": id,
                    "title": title,
                    "agent_id": aid,
                    "thread_id": tid,
                    "started_at": started_at,
                    "ended_at": ended_at,
                    "summary": summary,
                    "memory_ids": memory_ids,
                    "metadata": metadata,
                    "consolidated": consolidated != 0,
                    "steps": steps,
                })))
            }
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub async fn list_episodes(
        &self,
        agent_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<serde_json::Value>> {
        let conn = self.conn.lock().await;
        let limit_val = limit as i64;
        let mut episodes = Vec::new();
        let row_to_ep = |r: &rusqlite::Row<'_>| -> rusqlite::Result<serde_json::Value> {
            Ok(serde_json::json!({
                "id":           r.get::<_, String>(0)?,
                "title":        r.get::<_, Option<String>>(1)?,
                "agent_id":     r.get::<_, Option<String>>(2)?,
                "thread_id":    r.get::<_, Option<String>>(3)?,
                "started_at":   r.get::<_, String>(4)?,
                "ended_at":     r.get::<_, Option<String>>(5)?,
                "summary":      r.get::<_, Option<String>>(6)?,
                "consolidated": r.get::<_, i64>(7)? != 0,
            }))
        };
        if let Some(aid) = agent_id {
            let aid_s = aid.to_string();
            let mut stmt = conn.prepare(
                "SELECT id, title, agent_id, thread_id, started_at, ended_at, summary, consolidated \
                 FROM episodes WHERE agent_id = ?1 ORDER BY started_at DESC LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![aid_s, limit_val], row_to_ep)?;
            for r in rows {
                episodes.push(r?);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT id, title, agent_id, thread_id, started_at, ended_at, summary, consolidated \
                 FROM episodes ORDER BY started_at DESC LIMIT ?1",
            )?;
            let rows = stmt.query_map(params![limit_val], row_to_ep)?;
            for r in rows {
                episodes.push(r?);
            }
        }
        Ok(episodes)
    }

    /// Closed, not-yet-consolidated episodes (`ended_at IS NOT NULL AND consolidated = 0`),
    /// oldest-first so Dream consolidation drains the backlog monotonically without
    /// re-replaying already consolidated or still-open active episodes (`H-08` / `R-03`).
    pub async fn list_unconsolidated_episodes(
        &self,
        agent_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<serde_json::Value>> {
        let conn = self.conn.lock().await;
        let limit_val = limit as i64;
        let mut episodes = Vec::new();
        let row_to_ep = |r: &rusqlite::Row<'_>| -> rusqlite::Result<serde_json::Value> {
            Ok(serde_json::json!({
                "id":           r.get::<_, String>(0)?,
                "title":        r.get::<_, Option<String>>(1)?,
                "agent_id":     r.get::<_, Option<String>>(2)?,
                "thread_id":    r.get::<_, Option<String>>(3)?,
                "started_at":   r.get::<_, String>(4)?,
                "ended_at":     r.get::<_, Option<String>>(5)?,
                "summary":      r.get::<_, Option<String>>(6)?,
                "consolidated": false,
            }))
        };
        if let Some(aid) = agent_id {
            let aid_s = aid.to_string();
            let mut stmt = conn.prepare(
                "SELECT id, title, agent_id, thread_id, started_at, ended_at, summary \
                 FROM episodes \
                 WHERE agent_id = ?1 AND ended_at IS NOT NULL AND consolidated = 0 \
                 ORDER BY started_at ASC LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![aid_s, limit_val], row_to_ep)?;
            for r in rows {
                episodes.push(r?);
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT id, title, agent_id, thread_id, started_at, ended_at, summary \
                 FROM episodes \
                 WHERE ended_at IS NOT NULL AND consolidated = 0 \
                 ORDER BY started_at ASC LIMIT ?1",
            )?;
            let rows = stmt.query_map(params![limit_val], row_to_ep)?;
            for r in rows {
                episodes.push(r?);
            }
        }
        Ok(episodes)
    }

    /// Mark closed episodes consolidated (`consolidated = 1`) at the end of a Dream cycle (`H-08`).
    pub async fn mark_episodes_consolidated(&self, episode_ids: &[String]) -> Result<usize> {
        if episode_ids.is_empty() {
            return Ok(0);
        }
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        let mut updated = 0usize;
        for chunk in episode_ids.chunks(IN_CHUNK) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let sql = format!(
                "UPDATE episodes SET consolidated = 1 \
                 WHERE id IN ({placeholders}) AND ended_at IS NOT NULL AND consolidated = 0"
            );
            let dp: Vec<&dyn rusqlite::ToSql> =
                chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
            updated += tx.execute(&sql, dp.as_slice())?;
        }
        tx.commit()?;
        Ok(updated)
    }

    /// Ordered, deduplicated `MemoryId` sequence for an episode (`episode_steps`
    /// ordered by `step_index ASC` first, followed by any extra IDs in `episodes.memory_ids`).
    pub async fn get_episode_memory_ids(&self, episode_id: &str) -> Result<Vec<MemoryId>> {
        let conn = self.conn.lock().await;
        let mut ids: Vec<String> = Vec::new();
        {
            let mut stmt = conn.prepare(
                "SELECT memory_id FROM episode_steps \
                 WHERE episode_id = ? AND memory_id IS NOT NULL \
                 ORDER BY step_index ASC",
            )?;
            let step_ids = stmt.query_map(params![episode_id], |r| r.get::<_, String>(0))?;
            for r in step_ids {
                ids.push(r?);
            }
        }
        let mem_ids_str: String = conn
            .query_row(
                "SELECT memory_ids FROM episodes WHERE id = ?",
                params![episode_id],
                |r| r.get(0),
            )
            .unwrap_or_else(|_| "[]".to_string());
        let extra: Vec<String> = serde_json::from_str(&mem_ids_str).unwrap_or_default();
        ids.extend(extra);

        let mut seen = HashSet::new();
        Ok(ids
            .into_iter()
            .filter(|id| seen.insert(id.clone()))
            .map(MemoryId)
            .collect())
    }
}
