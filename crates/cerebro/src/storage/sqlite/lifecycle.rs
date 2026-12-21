use anyhow::Result;
use chrono::Utc;
use rusqlite::params;

use super::{row::enum_to_str, SqliteStore};
use crate::models::MemoryNode;

impl SqliteStore {
    // -----------------------------------------------------------------------
    // Audit log
    // -----------------------------------------------------------------------

    pub async fn log_audit_event(
        &self,
        agent_id: Option<&str>,
        action: &str,
        memory_id: Option<&str>,
        details: Option<&str>,
    ) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO audit_log (timestamp, agent_id, action, memory_id, details) \
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                Utc::now().to_rfc3339(),
                agent_id,
                action,
                memory_id,
                details
            ],
        )?;
        Ok(())
    }

    pub async fn max_audit_id(&self) -> Result<i64> {
        let conn = self.conn.lock().await;
        let id: Option<i64> = conn.query_row("SELECT MAX(id) FROM audit_log", [], |r| r.get(0))?;
        Ok(id.unwrap_or(0))
    }

    pub async fn list_audit_since(
        &self,
        after_id: i64,
        limit: usize,
    ) -> Result<Vec<serde_json::Value>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, timestamp, agent_id, action, memory_id, details \
             FROM audit_log WHERE id > ?1 ORDER BY id ASC LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![after_id, limit as i64], |r| {
            Ok(serde_json::json!({
                "id":        r.get::<_, i64>(0)?,
                "timestamp": r.get::<_, String>(1)?,
                "agent_id":  r.get::<_, Option<String>>(2)?,
                "action":    r.get::<_, String>(3)?,
                "memory_id": r.get::<_, Option<String>>(4)?,
                "details":   r.get::<_, Option<String>>(5)?,
            }))
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub async fn query_audit(
        &self,
        limit: usize,
        agent_id_filter: Option<&str>,
        action_filter: Option<&str>,
        since: Option<&str>,
    ) -> Result<Vec<serde_json::Value>> {
        let conn = self.conn.lock().await;
        let row_to_entry = |r: &rusqlite::Row<'_>| -> rusqlite::Result<serde_json::Value> {
            Ok(serde_json::json!({
                "id":        r.get::<_, i64>(0)?,
                "timestamp": r.get::<_, String>(1)?,
                "agent_id":  r.get::<_, Option<String>>(2)?,
                "action":    r.get::<_, String>(3)?,
                "memory_id": r.get::<_, Option<String>>(4)?,
                "details":   r.get::<_, Option<String>>(5)?,
            }))
        };
        let mut clauses: Vec<&str> = Vec::new();
        let mut bound: Vec<Box<dyn rusqlite::ToSql>> = Vec::new();
        if let Some(aid) = agent_id_filter {
            bound.push(Box::new(aid.to_string()));
            clauses.push("agent_id = ?");
        }
        if let Some(act) = action_filter {
            bound.push(Box::new(act.to_string()));
            clauses.push("action = ?");
        }
        if let Some(ts) = since {
            bound.push(Box::new(ts.to_string()));
            clauses.push("timestamp >= ?");
        }
        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!("WHERE {} ", clauses.join(" AND "))
        };
        bound.push(Box::new(limit as i64));
        let sql = format!(
            "SELECT id, timestamp, agent_id, action, memory_id, details \
             FROM audit_log {where_sql}ORDER BY timestamp DESC LIMIT ?"
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(
            rusqlite::params_from_iter(bound.iter().map(|p| p.as_ref())),
            row_to_entry,
        )?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub async fn audit_summary(&self) -> Result<serde_json::Value> {
        let conn = self.conn.lock().await;
        let total: i64 = conn.query_row("SELECT COUNT(*) FROM audit_log", [], |r| r.get(0))?;
        let mut stmt = conn.prepare(
            "SELECT action, COUNT(*) FROM audit_log GROUP BY action ORDER BY COUNT(*) DESC",
        )?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?;
        let mut by_action = serde_json::Map::new();
        for r in rows {
            let (a, cnt) = r?;
            by_action.insert(a, cnt.into());
        }
        Ok(serde_json::json!({ "total_events": total, "by_action": by_action }))
    }

    // -----------------------------------------------------------------------
    // Retention (CB-021 / M-03) — single transaction across all three tables
    // -----------------------------------------------------------------------

    pub async fn retention_sweep(
        &self,
        versions_per_memory: usize,
        dream_reports_keep: usize,
        audit_rows_keep: usize,
    ) -> Result<(usize, usize, usize)> {
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;

        let versions = if versions_per_memory > 0 {
            tx.execute(
                "DELETE FROM memory_versions WHERE id IN (
                     SELECT id FROM (
                         SELECT id, ROW_NUMBER() OVER (
                             PARTITION BY memory_id
                             ORDER BY edited_at DESC, id DESC
                         ) AS rn FROM memory_versions
                     ) WHERE rn > ?1
                 )",
                params![versions_per_memory as i64],
            )?
        } else {
            0
        };
        let reports = if dream_reports_keep > 0 {
            tx.execute(
                "DELETE FROM dream_reports WHERE id NOT IN (
                     SELECT id FROM dream_reports ORDER BY started_at DESC LIMIT ?1
                 )",
                params![dream_reports_keep as i64],
            )?
        } else {
            0
        };
        let audits = if audit_rows_keep > 0 {
            tx.execute(
                "DELETE FROM audit_log WHERE id NOT IN (
                     SELECT id FROM audit_log ORDER BY id DESC LIMIT ?1
                 )",
                params![audit_rows_keep as i64],
            )?
        } else {
            0
        };

        if versions + reports + audits > 0 {
            let details = format!(
                "pruned {versions} old memory version(s), {reports} dream report(s), \
                 {audits} audit row(s) past the retention caps \
                 ({versions_per_memory}/memory · {dream_reports_keep} reports · {audit_rows_keep} rows)"
            );
            tx.execute(
                "INSERT INTO audit_log (timestamp, agent_id, action, memory_id, details) \
                 VALUES (?1, NULL, 'retention_sweep', NULL, ?2)",
                params![Utc::now().to_rfc3339(), details],
            )?;
        }

        tx.commit()?;
        Ok((versions, reports, audits))
    }

    // -----------------------------------------------------------------------
    // Memory versions
    // -----------------------------------------------------------------------

    pub async fn log_memory_version(
        &self,
        node: &MemoryNode,
        edited_by: Option<&str>,
        change_note: Option<&str>,
    ) -> Result<i64> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO memory_versions \
             (memory_id, content, tags_json, salience, visibility, edited_by, edited_at, change_note) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                node.id.0,
                node.content,
                serde_json::to_string(&node.tags)?,
                node.salience as f64,
                enum_to_str(&node.visibility)?,
                edited_by,
                Utc::now().to_rfc3339(),
                change_note,
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    pub async fn get_memory_versions_raw(
        &self,
        memory_id: &str,
        limit: usize,
    ) -> Result<Vec<serde_json::Value>> {
        let conn = self.conn.lock().await;
        let limit_val = limit as i64;
        let mut stmt = conn.prepare(
            "SELECT id, memory_id, content, tags_json, salience, visibility, \
                    edited_by, edited_at, change_note \
             FROM memory_versions WHERE memory_id = ? ORDER BY edited_at DESC LIMIT ?",
        )?;
        let rows = stmt.query_map(params![memory_id, limit_val], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, f64>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, Option<String>>(6)?,
                r.get::<_, String>(7)?,
                r.get::<_, Option<String>>(8)?,
            ))
        })?;
        let mut out = Vec::new();
        for r in rows {
            let (
                id,
                mid,
                content,
                tags_json,
                salience,
                visibility,
                edited_by,
                edited_at,
                change_note,
            ) = r?;
            out.push(serde_json::json!({
                "id":          id,
                "memory_id":   mid,
                "content":     content,
                "tags_json":   tags_json,
                "salience":    salience,
                "visibility":  visibility,
                "edited_by":   edited_by,
                "edited_at":   edited_at,
                "change_note": change_note,
            }));
        }
        Ok(out)
    }

    pub async fn get_version_raw(&self, version_id: i64) -> Result<Option<serde_json::Value>> {
        let conn = self.conn.lock().await;
        let result = conn.query_row(
            "SELECT id, memory_id, content, tags_json, salience, visibility, \
                    edited_by, edited_at, change_note \
             FROM memory_versions WHERE id = ?",
            params![version_id],
            |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, f64>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, Option<String>>(6)?,
                    r.get::<_, String>(7)?,
                    r.get::<_, Option<String>>(8)?,
                ))
            },
        );
        match result {
            Ok((
                id,
                mid,
                content,
                tags_json,
                salience,
                visibility,
                edited_by,
                edited_at,
                change_note,
            )) => Ok(Some(serde_json::json!({
                "id":          id,
                "memory_id":   mid,
                "content":     content,
                "tags_json":   tags_json,
                "salience":    salience,
                "visibility":  visibility,
                "edited_by":   edited_by,
                "edited_at":   edited_at,
                "change_note": change_note,
            }))),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    // -----------------------------------------------------------------------
    // Dream reports
    // -----------------------------------------------------------------------

    pub async fn save_dream_report(
        &self,
        id: &str,
        agent_id: Option<&str>,
        report: &crate::engines::dream::DreamReport,
    ) -> Result<()> {
        let ended = Utc::now();
        let started =
            ended - chrono::Duration::milliseconds((report.total_duration_secs * 1000.0) as i64);
        let started_at = started.to_rfc3339();
        let ended_at = ended.to_rfc3339();
        let phases_json = serde_json::to_string(&report.phases)?;
        let metadata_json = serde_json::to_string(&serde_json::json!({
            "total_llm_calls":     report.total_llm_calls,
            "total_duration_secs": report.total_duration_secs,
            "success":             report.success,
        }))?;
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT OR REPLACE INTO dream_reports \
             (id, agent_id, started_at, ended_at, phases, metadata) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                id,
                agent_id,
                started_at,
                ended_at,
                phases_json,
                metadata_json
            ],
        )?;
        Ok(())
    }

    pub async fn get_last_dream_report(&self) -> Result<Option<serde_json::Value>> {
        let conn = self.conn.lock().await;
        let result = conn.query_row(
            "SELECT id, agent_id, started_at, ended_at, phases, metadata \
             FROM dream_reports ORDER BY started_at DESC LIMIT 1",
            [],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, Option<String>>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                ))
            },
        );
        match result {
            Ok((id, agent_id, started_at, ended_at, phases_json, metadata_json)) => {
                let phases = serde_json::from_str::<serde_json::Value>(&phases_json)
                    .unwrap_or(serde_json::Value::Array(vec![]));
                let metadata = serde_json::from_str::<serde_json::Value>(&metadata_json)
                    .unwrap_or(serde_json::Value::Null);
                Ok(Some(serde_json::json!({
                    "id":         id,
                    "agent_id":   agent_id,
                    "started_at": started_at,
                    "ended_at":   ended_at,
                    "phases":     phases,
                    "metadata":   metadata,
                })))
            }
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub async fn list_dream_reports(&self, limit: usize) -> Result<Vec<serde_json::Value>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, agent_id, started_at, ended_at, phases, metadata \
             FROM dream_reports ORDER BY started_at DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, Option<String>>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, String>(5)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, agent_id, started_at, ended_at, phases_json, metadata_json) = row?;
            out.push(serde_json::json!({
                "id":         id,
                "agent_id":   agent_id,
                "started_at": started_at,
                "ended_at":   ended_at,
                "phases":     serde_json::from_str::<serde_json::Value>(&phases_json)
                                  .unwrap_or(serde_json::Value::Array(vec![])),
                "metadata":   serde_json::from_str::<serde_json::Value>(&metadata_json)
                                  .unwrap_or(serde_json::Value::Null),
            }));
        }
        Ok(out)
    }
}
