use std::collections::HashMap;

use anyhow::Result;
use chrono::{DateTime, Utc};

use super::SqliteStore;
use crate::types::VisibilityScope;

impl SqliteStore {
    pub async fn memory_stats(&self) -> Result<serde_json::Value> {
        let conn = self.conn.lock().await;
        let live: i64 = conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE deleted_at IS NULL",
            [],
            |r| r.get(0),
        )?;
        let deleted: i64 = conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE deleted_at IS NOT NULL",
            [],
            |r| r.get(0),
        )?;
        let links: i64 = conn.query_row("SELECT COUNT(*) FROM links", [], |r| r.get(0))?;

        let mut by_type: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
        let mut stmt = conn.prepare(
            "SELECT memory_type, COUNT(*) FROM memories WHERE deleted_at IS NULL GROUP BY memory_type",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })?;
        for row in rows {
            let (t, count) = row?;
            by_type.insert(t, serde_json::Value::Number(count.into()));
        }

        // J-S5: emit additive Micro-JEPA telemetry strictly at the top level of
        // `memory_stats` — NEVER inside `"by_type"` (`ui-slint` parses `by_type` values as `i64`).
        let proc_outcomes: i64 = conn
            .query_row("SELECT COUNT(*) FROM procedure_outcomes", [], |r| r.get(0))
            .unwrap_or(0);
        let mut jepa_models = Vec::new();
        if let Ok(mut jstmt) = conn.prepare(
            "SELECT model_key, embed_model_id, embed_dim, arch_version, step_count, \
                    ema_loss, ema_surprise, var_surprise, length(weights_blob), updated_at \
             FROM jepa_models ORDER BY model_key ASC",
        ) {
            if let Ok(jrows) = jstmt.query_map([], |r| {
                Ok(serde_json::json!({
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
            }) {
                for jr in jrows.flatten() {
                    jepa_models.push(jr);
                }
            }
        }

        // L4 (`D16`, `J-S5`, `MSG-004` #4): emit additive zero-DDL Layer-5 cortical
        // plasticity telemetry strictly at the top level (never inside `"by_type"`).
        // `mature_rem_spines` counts waking 2-hop/direct spine-head LTP graduations
        // recorded in `audit_log` (`action = 'l5_spine_ltp'`) within its retention window.
        let nascent_spines: i64 = conn
            .query_row(
                "SELECT COUNT(*) \
                 FROM links l \
                 JOIN memories ms ON ms.id = l.source_id AND ms.deleted_at IS NULL \
                 JOIN memories mt ON mt.id = l.target_id AND mt.deleted_at IS NULL \
                 WHERE l.traversal_count = 0 \
                   AND l.last_traversed IS NOT NULL \
                   AND l.weight <= 0.35",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let mature_rem_spines: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM audit_log WHERE action = 'l5_spine_ltp'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let btsp_memories: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memories \
                 WHERE deleted_at IS NULL \
                   AND json_extract(metadata, '$.l5_plasticity') = 'btsp_plateau'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let rpe_alerts: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memories \
                 WHERE deleted_at IS NULL \
                   AND json_extract(metadata, '$.l5_rpe_alert') = 1",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);

        Ok(serde_json::json!({
            "total_memories": live,
            "deleted_memories": deleted,
            "total_links": links,
            "by_type": by_type,
            "jepa": {
                "models": jepa_models,
                "procedure_outcomes": proc_outcomes,
            },
            "l5": {
                "nascent_spines": nascent_spines,
                "mature_rem_spines": mature_rem_spines,
                "btsp_memories": btsp_memories,
                "rpe_alerts": rpe_alerts,
            },
        }))
    }

    pub async fn emotional_summary(&self, scope: &VisibilityScope) -> Result<serde_json::Value> {
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let sql = format!(
            "SELECT emotional_valence, COUNT(*), AVG(emotional_intensity) \
             FROM memories WHERE {scope_sql} AND deleted_at IS NULL \
             GROUP BY emotional_valence"
        );
        let dp: Vec<&dyn rusqlite::ToSql> = scope_params
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), |r| {
            Ok((
                r.get::<_, Option<String>>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, f64>(2)?,
            ))
        })?;
        let mut by_valence = serde_json::Map::new();
        let (mut total, mut total_intensity) = (0i64, 0.0f64);
        for r in rows {
            let (valence, cnt, avg_i) = r?;
            let key = valence.unwrap_or_else(|| "neutral".to_string());
            by_valence.insert(
                key,
                serde_json::json!({ "count": cnt, "avg_intensity": avg_i }),
            );
            total += cnt;
            total_intensity += avg_i * cnt as f64;
        }
        Ok(serde_json::json!({
            "by_valence": by_valence,
            "total_with_emotion": total,
            "avg_intensity": if total > 0 { total_intensity / total as f64 } else { 0.0 },
        }))
    }

    /// Memories whose FSRS retrievability falls below `threshold`, falling back
    /// to `created_at` when `fsrs_last_review` is `NULL` (`M-09` / `R-21`) so
    /// never-recalled memories decay along their initial stability curve instead
    /// of being invisible to risk monitoring.
    pub async fn activation_at_risk(
        &self,
        scope: &VisibilityScope,
        threshold: f32,
        limit: usize,
    ) -> Result<Vec<serde_json::Value>> {
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let sql = format!(
            "SELECT id, content, fsrs_stability, COALESCE(fsrs_last_review, created_at), \
                    salience, memory_type \
             FROM memories \
             WHERE {scope_sql} AND deleted_at IS NULL"
        );
        let dp: Vec<&dyn rusqlite::ToSql> = scope_params
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, f64>(2)? as f32,
                r.get::<_, String>(3)?,
                r.get::<_, f64>(4)? as f32,
                r.get::<_, String>(5)?,
            ))
        })?;
        let now = Utc::now();
        let mut at_risk: Vec<serde_json::Value> = Vec::new();
        for r in rows {
            let (id, content, stability, anchor_str, salience, mem_type) = r?;
            if let Ok(anchor) = DateTime::parse_from_rfc3339(&anchor_str) {
                let days = (now - anchor.with_timezone(&Utc)).num_seconds() as f32 / 86400.0;
                let ret = crate::activation::retrievability(days.max(0.0), stability);
                if ret < threshold {
                    at_risk.push(serde_json::json!({
                        "id": id,
                        "content": content,
                        "retrievability": ret,
                        "stability": stability,
                        "salience": salience,
                        "memory_type": mem_type,
                    }));
                }
            }
        }
        at_risk.sort_by(|a, b| {
            a["retrievability"]
                .as_f64()
                .unwrap_or(1.0)
                .partial_cmp(&b["retrievability"].as_f64().unwrap_or(1.0))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        at_risk.truncate(limit);
        Ok(at_risk)
    }

    pub async fn memory_health(&self, scope: &VisibilityScope) -> Result<serde_json::Value> {
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.sql_filter();

        let stats_sql = format!(
            "SELECT \
               SUM(CASE WHEN deleted_at IS NULL THEN 1 ELSE 0 END), \
               SUM(CASE WHEN deleted_at IS NOT NULL THEN 1 ELSE 0 END), \
               AVG(CASE WHEN deleted_at IS NULL THEN salience ELSE NULL END), \
               AVG(CASE WHEN deleted_at IS NULL THEN fsrs_stability ELSE NULL END) \
             FROM memories WHERE {scope_sql}"
        );
        let (total, deleted, avg_sal, avg_stab): (i64, i64, f64, f64) = {
            let dp: Vec<&dyn rusqlite::ToSql> = scope_params
                .iter()
                .map(|s| s as &dyn rusqlite::ToSql)
                .collect();
            conn.query_row(&stats_sql, dp.as_slice(), |r| {
                Ok((
                    r.get::<_, i64>(0).unwrap_or(0),
                    r.get::<_, i64>(1).unwrap_or(0),
                    r.get::<_, f64>(2).unwrap_or(0.0),
                    r.get::<_, f64>(3).unwrap_or(1.0),
                ))
            })?
        };
        let links: i64 = conn.query_row("SELECT COUNT(*) FROM links", [], |r| r.get(0))?;

        let type_sql = format!(
            "SELECT memory_type, COUNT(*) FROM memories \
             WHERE {scope_sql} AND deleted_at IS NULL GROUP BY memory_type"
        );
        let mut by_type = serde_json::Map::new();
        {
            let dp: Vec<&dyn rusqlite::ToSql> = scope_params
                .iter()
                .map(|s| s as &dyn rusqlite::ToSql)
                .collect();
            let mut stmt = conn.prepare(&type_sql)?;
            let rows = stmt.query_map(dp.as_slice(), |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
            })?;
            for r in rows {
                let (t, cnt) = r?;
                by_type.insert(t, cnt.into());
            }
        }

        let graph = {
            const ISLAND_CAP: usize = 8;
            const MEMBER_CAP: usize = 3;

            let mut ids: Vec<String> = Vec::new();
            {
                let mut stmt = conn
                    .prepare("SELECT id FROM memories WHERE deleted_at IS NULL ORDER BY rowid")?;
                let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
                for r in rows {
                    ids.push(r?);
                }
            }
            let index: HashMap<&str, usize> = ids
                .iter()
                .enumerate()
                .map(|(i, s)| (s.as_str(), i))
                .collect();
            let n = ids.len();
            let mut uf = petgraph::unionfind::UnionFind::<usize>::new(n);
            let mut is_linked = vec![false; n];
            let mut live_links = 0i64;
            let mut frozen = 0i64;
            {
                let mut stmt =
                    conn.prepare("SELECT source_id, target_id, last_traversed FROM links")?;
                let rows = stmt.query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, Option<String>>(2)?,
                    ))
                })?;
                for row in rows {
                    let (s, t, traversed) = row?;
                    let (Some(&si), Some(&ti)) = (index.get(s.as_str()), index.get(t.as_str()))
                    else {
                        continue;
                    };
                    live_links += 1;
                    if traversed.is_none() {
                        frozen += 1;
                    }
                    is_linked[si] = true;
                    is_linked[ti] = true;
                    uf.union(si, ti);
                }
            }

            let mut comp: HashMap<usize, Vec<usize>> = Default::default();
            for (i, &l) in is_linked.iter().enumerate() {
                if l {
                    comp.entry(uf.find_mut(i)).or_default().push(i);
                }
            }
            let mut components: Vec<Vec<usize>> = comp.into_values().collect();
            components.sort_by_key(|c| std::cmp::Reverse(c.len()));
            let linked_count = components.iter().map(Vec::len).sum::<usize>();
            let isolated = n - linked_count;

            let member_ids: Vec<&str> = components
                .iter()
                .skip(1)
                .take(ISLAND_CAP)
                .flat_map(|c| c.iter().take(MEMBER_CAP).map(|&i| ids[i].as_str()))
                .collect();
            let mut previews: HashMap<String, String> = Default::default();
            if !member_ids.is_empty() {
                let placeholders = vec!["?"; member_ids.len()].join(",");
                let sql = format!(
                    "SELECT id, substr(content, 1, 80) FROM memories \
                     WHERE {scope_sql} AND deleted_at IS NULL AND id IN ({placeholders})"
                );
                let params_all: Vec<&dyn rusqlite::ToSql> = scope_params
                    .iter()
                    .map(|s| s as &dyn rusqlite::ToSql)
                    .chain(member_ids.iter().map(|s| s as &dyn rusqlite::ToSql))
                    .collect();
                let mut stmt = conn.prepare(&sql)?;
                let rows = stmt.query_map(params_all.as_slice(), |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
                })?;
                for r in rows {
                    let (id, preview) = r?;
                    previews.insert(id, preview);
                }
            }

            let islands: Vec<serde_json::Value> = components
                .iter()
                .skip(1)
                .take(ISLAND_CAP)
                .map(|c| {
                    let members: Vec<serde_json::Value> = c
                        .iter()
                        .take(MEMBER_CAP)
                        .map(|&i| {
                            let id = &ids[i];
                            match previews.get(id) {
                                Some(p) => serde_json::json!({ "id": id, "preview": p }),
                                None => serde_json::json!({ "id": id }),
                            }
                        })
                        .collect();
                    serde_json::json!({ "size": c.len(), "members": members })
                })
                .collect();

            let pct = |num: i64, den: i64| {
                if den == 0 {
                    0.0
                } else {
                    (num as f64 / den as f64 * 1000.0).round() / 10.0
                }
            };
            serde_json::json!({
                "live_memories": n,
                "linked_memories": linked_count,
                "isolated_memories": isolated,
                "isolated_pct": pct(isolated as i64, n as i64),
                "live_links": live_links,
                "never_traversed_links_pct": pct(frozen, live_links),
                "components": components.len(),
                "largest_component": components.first().map_or(0, Vec::len),
                "islands": islands,
                "islands_truncated": components.len().saturating_sub(1) > ISLAND_CAP,
            })
        };

        Ok(serde_json::json!({
            "total_memories": total,
            "deleted_memories": deleted,
            "total_links": links,
            "avg_salience": avg_sal,
            "avg_stability": avg_stab,
            "by_type": by_type,
            "graph": graph,
        }))
    }

    pub async fn activation_heatmap(&self, scope: &VisibilityScope) -> Result<serde_json::Value> {
        let conn = self.conn.lock().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let sql = format!(
            "SELECT memory_type, strftime('%Y-%m', created_at) as month, COUNT(*) \
             FROM memories WHERE {scope_sql} AND deleted_at IS NULL \
             GROUP BY memory_type, month ORDER BY month ASC"
        );
        let dp: Vec<&dyn rusqlite::ToSql> = scope_params
            .iter()
            .map(|s| s as &dyn rusqlite::ToSql)
            .collect();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(dp.as_slice(), |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
            ))
        })?;
        let mut heatmap: HashMap<String, serde_json::Map<String, serde_json::Value>> =
            Default::default();
        for r in rows {
            let (mt, month, cnt) = r?;
            heatmap.entry(mt).or_default().insert(month, cnt.into());
        }
        Ok(serde_json::to_value(heatmap)?)
    }
}
