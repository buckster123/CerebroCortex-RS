use anyhow::Result;
use rusqlite::{Connection, OptionalExtension};

/// Rebuild `memory_versions` when its FK points at a dropped Python table
/// (`REFERENCES memory_nodes(id)`). Preserves rows + IDs verbatim; idempotent.
pub(super) fn repair_ghost_fk_memory_versions(conn: &Connection) -> Result<()> {
    let ghost: bool = conn.query_row(
        "SELECT EXISTS(
            SELECT 1 FROM pragma_foreign_key_list('memory_versions') f
            WHERE f.\"table\" NOT IN (SELECT name FROM sqlite_master WHERE type='table'))",
        [],
        |r| r.get(0),
    )?;
    if !ghost {
        return Ok(());
    }
    conn.execute_batch("PRAGMA foreign_keys=OFF;")?;
    let repair = conn.execute_batch(
        "BEGIN;
         CREATE TABLE memory_versions_repair (
             id          INTEGER PRIMARY KEY AUTOINCREMENT,
             memory_id   TEXT NOT NULL,
             content     TEXT NOT NULL,
             tags_json   TEXT NOT NULL DEFAULT '[]',
             salience    REAL NOT NULL,
             visibility  TEXT NOT NULL,
             edited_by   TEXT,
             edited_at   TEXT NOT NULL,
             change_note TEXT,
             FOREIGN KEY (memory_id) REFERENCES memories(id)
         );
         INSERT INTO memory_versions_repair
             (id, memory_id, content, tags_json, salience, visibility,
              edited_by, edited_at, change_note)
             SELECT id, memory_id, content, tags_json, salience, visibility,
                    edited_by, edited_at, change_note
             FROM memory_versions;
         DROP TABLE memory_versions;
         ALTER TABLE memory_versions_repair RENAME TO memory_versions;
         CREATE INDEX IF NOT EXISTS idx_versions_memory ON memory_versions(memory_id);
         COMMIT;",
    );
    let _ = conn.execute_batch("PRAGMA foreign_keys=ON;");
    repair?;
    tracing::info!(
        "repaired memory_versions ghost FK (Python-migration residue → REFERENCES memories)"
    );
    Ok(())
}

/// Drop remaining Python/dead orphan tables once `memory_nodes` has already been
/// reaped (`M-05` / `L-03` — fixes live DBs that still carried `memory_nodes_fts`,
/// `attachments`, `dream_log`, or empty unused `memory_tags`/`tags`).
pub(super) fn reap_legacy_orphan_tables(conn: &Connection) -> Result<()> {
    let has_py: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='memory_nodes'",
            [],
            |r| r.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if has_py {
        // First migration boot keeps Python tables as fallback until second open.
        return Ok(());
    }

    let has_orphans: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' \
             AND name IN ('memory_nodes_fts', 'attachments', 'dream_log')",
            [],
            |r| r.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if has_orphans {
        conn.execute_batch("PRAGMA foreign_keys=OFF;")?;
        let res = conn.execute_batch(
            "DROP TABLE IF EXISTS memory_nodes_fts;
             DROP TABLE IF EXISTS attachments;
             DROP TABLE IF EXISTS dream_log;",
        );
        let _ = conn.execute_batch("PRAGMA foreign_keys=ON;");
        if let Err(e) = res {
            tracing::warn!("legacy orphan table reap failed (non-fatal): {e}");
        } else {
            tracing::info!(
                "reaped legacy Python orphan tables (memory_nodes_fts, attachments, dream_log)"
            );
        }
    }

    // Reap dead `memory_tags` / `tags` tables if present and completely empty (`L-03` / `R-24`).
    for tbl in ["memory_tags", "tags"] {
        let exists: bool = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?1",
                [tbl],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0)
            > 0;
        if exists {
            let count: i64 = conn
                .query_row(&format!("SELECT COUNT(*) FROM {tbl}"), [], |r| r.get(0))
                .unwrap_or(1);
            if count == 0 {
                let _ = conn.execute_batch(&format!("DROP TABLE IF EXISTS {tbl};"));
            }
        }
    }

    Ok(())
}

/// Ensure `memories_ai` includes `WHEN new.deleted_at IS NULL` (`M-05`) on pre-existing DBs.
pub(super) fn ensure_fts_triggers(conn: &Connection) -> Result<()> {
    let ai_sql: Option<String> = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type='trigger' AND name='memories_ai'",
            [],
            |r| r.get(0),
        )
        .optional()?;
    if let Some(ddl) = ai_sql {
        if !ddl.to_ascii_lowercase().contains("deleted_at is null") {
            conn.execute_batch(
                "DROP TRIGGER IF EXISTS memories_ai;
                 CREATE TRIGGER memories_ai AFTER INSERT ON memories
                 WHEN new.deleted_at IS NULL BEGIN
                     INSERT INTO memories_fts(rowid, id, content, tags)
                     VALUES (new.rowid, new.id, new.content, new.tags);
                 END;",
            )?;
        }
    }
    Ok(())
}

/// Ensure `episodes.consolidated` column exists on pre-existing databases (`H-08` / `R-03`).
pub(super) fn ensure_episodes_consolidated_column(conn: &Connection) -> Result<()> {
    let has_col: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM pragma_table_info('episodes') WHERE name='consolidated')",
        [],
        |r| r.get(0),
    )?;
    if !has_col {
        conn.execute_batch(
            "ALTER TABLE episodes ADD COLUMN consolidated INTEGER NOT NULL DEFAULT 0;",
        )?;
        tracing::info!("added episodes.consolidated watermark column");
    }
    Ok(())
}

/// Rescue any missing `memories.embedding` blobs from legacy `sqlite-vec` (`vec0`) shadow
/// tables and permanently evict `memory_vectors*` without linking `sqlite-vec` C (`RFC-KLM-01` §1.3, `D23`).
pub(super) fn migrate_evict_legacy_vec0(conn: &mut Connection) -> Result<usize> {
    let has_any_vec0: bool = conn.query_row(
        "SELECT EXISTS(
            SELECT 1 FROM sqlite_master
            WHERE type = 'table' AND (name = 'memory_vectors' OR name LIKE 'memory_vectors_%')
        )",
        [],
        |r| r.get(0),
    )?;
    if !has_any_vec0 {
        return Ok(0);
    }

    // Step A (Shadow-Table Rescue Guard): if `memory_vectors_rowids` and
    // `memory_vectors_vector_chunks00` exist and any live `memories` row lacks a 1536B
    // `embedding` BLOB, copy the exact 384x f32 slice out of the `vec0` chunk slab first!
    let has_shadow_chunks: bool = conn.query_row(
        "SELECT COUNT(*) = 2 FROM sqlite_master
         WHERE type = 'table'
           AND name IN ('memory_vectors_rowids', 'memory_vectors_vector_chunks00')",
        [],
        |r| r.get(0),
    )?;
    let mut rescued = 0usize;
    if has_shadow_chunks {
        rescued = conn.execute(
            "UPDATE memories
             SET embedding = (
                 SELECT substr(vc.vectors, r.chunk_offset * 1536 + 1, 1536)
                 FROM memory_vectors_rowids r
                 JOIN memory_vectors_vector_chunks00 vc ON vc.rowid = r.chunk_id
                 WHERE r.rowid = memories.rowid
                   AND length(vc.vectors) >= (r.chunk_offset + 1) * 1536
             )
             WHERE deleted_at IS NULL
               AND (embedding IS NULL OR length(embedding) != 1536)
               AND EXISTS (
                   SELECT 1
                   FROM memory_vectors_rowids r
                   JOIN memory_vectors_vector_chunks00 vc ON vc.rowid = r.chunk_id
                   WHERE r.rowid = memories.rowid
                     AND length(vc.vectors) >= (r.chunk_offset + 1) * 1536
               )",
            [],
        )?;
        if rescued > 0 {
            tracing::info!(
                rescued,
                "rescued missing memories.embedding blobs from legacy vec0 shadow chunks"
            );
        }
    }

    // Step B (`MSG-044` verified zero-C virtual-table & shadow drop):
    // Direct `DROP TABLE memory_vectors` fails with `no such module: vec0` once `sqlite-vec`
    // is unlinked, and SQLite 3.45+ blocks `writable_schema` unless `DEFENSIVE` is disabled.
    let shadow_tables: Vec<String> = {
        let mut stmt = conn.prepare(
            "SELECT name FROM sqlite_master
             WHERE type = 'table' AND name LIKE 'memory_vectors_%'
             ORDER BY name",
        )?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        out
    };

    use rusqlite::config::DbConfig;
    conn.set_db_config(DbConfig::SQLITE_DBCONFIG_DEFENSIVE, false)?;
    let drop_res = (|| -> Result<()> {
        conn.set_db_config(DbConfig::SQLITE_DBCONFIG_WRITABLE_SCHEMA, true)?;
        let del_vtab = conn.execute(
            "DELETE FROM sqlite_master WHERE type = 'table' AND name = 'memory_vectors'",
            [],
        );
        let _ = conn.set_db_config(DbConfig::SQLITE_DBCONFIG_WRITABLE_SCHEMA, false);
        del_vtab?;
        conn.execute_batch("PRAGMA writable_schema = RESET;")?;
        for tbl in &shadow_tables {
            if tbl.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                conn.execute_batch(&format!("DROP TABLE IF EXISTS \"{tbl}\";"))?;
            }
        }
        Ok(())
    })();
    let _ = conn.set_db_config(DbConfig::SQLITE_DBCONFIG_DEFENSIVE, true);
    drop_res?;

    tracing::info!(
        rescued,
        dropped_shadow_tables = shadow_tables.len(),
        "evicted legacy sqlite-vec vec0 virtual and shadow tables"
    );
    Ok(rescued)
}

pub(super) fn migrate_from_python(conn: &mut Connection) -> Result<()> {
    let has_py: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='memory_nodes'",
            [],
            |r| r.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if !has_py {
        return Ok(());
    }

    let sv_exists: bool = conn
        .query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='schema_version'",
            [],
            |r| r.get::<_, i64>(0),
        )
        .unwrap_or(0)
        > 0;
    if sv_exists {
        let done: bool = conn
            .query_row(
                "SELECT COUNT(*) FROM schema_version WHERE version=100",
                [],
                |r| r.get::<_, i64>(0),
            )
            .unwrap_or(0)
            > 0;
        if done {
            let reap = conn.execute_batch(
                "PRAGMA foreign_keys=OFF;
                 DROP TABLE IF EXISTS memory_nodes_fts;
                 DROP TABLE IF EXISTS memory_nodes;
                 DROP TABLE IF EXISTS associative_links;
                 DROP TABLE IF EXISTS attachments;
                 DROP TABLE IF EXISTS dream_log;
                 DROP TABLE IF EXISTS _py_agents;
                 DROP TABLE IF EXISTS _py_episodes;
                 DROP TABLE IF EXISTS _py_episode_steps;
                 DROP TABLE IF EXISTS _py_audit_log;",
            );
            let _ = conn.execute_batch("PRAGMA foreign_keys=ON;");
            if let Err(e) = reap {
                tracing::warn!("orphan Python-table reap failed (non-fatal): {e}");
            } else {
                tracing::info!(
                    "reaped Python-migration orphan tables (memory_nodes, associative_links, _py_*)"
                );
            }
            return Ok(());
        }
    }

    tracing::info!(
        "Python CerebroCortex schema detected — running one-time migration to Rust schema"
    );

    conn.execute_batch("PRAGMA foreign_keys=OFF;")?;
    {
        let tx = conn.transaction()?;
        tx.execute_batch(MIGRATION_SQL)?;
        tx.commit()?;
    }
    conn.execute_batch("PRAGMA foreign_keys=ON;")?;

    // Rebuild FTS5, then evict soft-deleted rows so CB-020 holds immediately (`M-05` / `R-35`).
    if let Err(e) = conn.execute_batch(
        "INSERT INTO memories_fts(memories_fts) VALUES('rebuild');
         INSERT INTO memories_fts(memories_fts, rowid, id, content, tags)
             SELECT 'delete', rowid, id, content, tags
             FROM memories WHERE deleted_at IS NOT NULL;",
    ) {
        tracing::warn!("FTS5 rebuild after migration failed (non-fatal): {e}");
    }

    let n: i64 = conn.query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))?;
    tracing::info!("Migration complete — {n} memories now in Rust schema");
    Ok(())
}

const MIGRATION_SQL: &str = r#"
-- 1. Memories: memory_nodes → memories (preserving non-empty concepts_json in metadata.concepts)
INSERT OR IGNORE INTO memories (
    id, content, memory_type, layer, salience, tags, agent_id, visibility,
    thread_id, emotional_valence, emotional_intensity, created_at, updated_at,
    access_count, access_times, fsrs_stability, fsrs_difficulty, fsrs_last_review,
    metadata, embedding, deleted_at
)
SELECT
    id,
    content,
    memory_type,
    layer,
    salience,
    COALESCE(tags_json, '[]'),
    agent_id,
    visibility,
    conversation_thread,
    valence,
    COALESCE(arousal, 0.5),
    strftime('%Y-%m-%dT%H:%M:%SZ', created_at),
    strftime('%Y-%m-%dT%H:%M:%SZ', COALESCE(last_accessed_at, created_at)),
    COALESCE(access_count, 0),
    COALESCE(
        (SELECT json_group_array(strftime('%Y-%m-%dT%H:%M:%SZ', value, 'unixepoch'))
         FROM json_each(memory_nodes.access_timestamps_json)),
        '[]'
    ),
    COALESCE(stability, 1.0),
    COALESCE(difficulty, 5.0),
    NULL,
    CASE
        WHEN concepts_json IS NOT NULL
             AND json_valid(concepts_json)
             AND json_array_length(concepts_json) > 0
        THEN json_set(
            CASE
                WHEN metadata_json IS NOT NULL
                     AND json_valid(metadata_json)
                     AND json_type(metadata_json) = 'object'
                THEN metadata_json
                ELSE '{}'
            END,
            '$.concepts',
            json(concepts_json)
        )
        ELSE COALESCE(metadata_json, 'null')
    END,
    NULL,
    deleted_at
FROM memory_nodes;

-- 2. Links: associative_links → links (filtering dangling endpoints)
INSERT OR IGNORE INTO links (
    source_id, target_id, link_type, weight, created_at, last_traversed, traversal_count
)
SELECT source_id, target_id, link_type, weight,
       strftime('%Y-%m-%dT%H:%M:%SZ', created_at),
       CASE WHEN last_activated IS NULL THEN NULL
            ELSE strftime('%Y-%m-%dT%H:%M:%SZ', last_activated) END,
       COALESCE(activation_count, 0)
FROM associative_links
WHERE source_id IN (SELECT id FROM memories)
  AND target_id IN (SELECT id FROM memories);

-- 3. Agents: rename Python table, recreate with Rust schema
ALTER TABLE agents RENAME TO _py_agents;
CREATE TABLE agents (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL UNIQUE,
    description   TEXT,
    registered_at TEXT NOT NULL,
    last_seen     TEXT,
    metadata      TEXT NOT NULL DEFAULT 'null'
);
INSERT OR IGNORE INTO agents (id, name, description, registered_at, last_seen, metadata)
SELECT
    id,
    display_name,
    specialization,
    strftime('%Y-%m-%dT%H:%M:%SZ', registered_at),
    NULL,
    json_object(
        'symbol',     COALESCE(symbol, 'A'),
        'color',      COALESCE(color, '#888888'),
        'generation', COALESCE(generation, 0)
    )
FROM _py_agents;

-- 4. Episodes: rename Python table, recreate with Rust schema (carrying consolidated watermark)
ALTER TABLE episodes RENAME TO _py_episodes;
CREATE TABLE episodes (
    id           TEXT PRIMARY KEY,
    title        TEXT,
    agent_id     TEXT,
    thread_id    TEXT,
    started_at   TEXT NOT NULL,
    ended_at     TEXT,
    summary      TEXT,
    memory_ids   TEXT NOT NULL DEFAULT '[]',
    metadata     TEXT NOT NULL DEFAULT 'null',
    consolidated INTEGER NOT NULL DEFAULT 0
);
INSERT OR IGNORE INTO episodes (
    id, title, agent_id, thread_id, started_at, ended_at, summary, memory_ids, metadata, consolidated
)
SELECT id, title, agent_id, session_id,
       strftime('%Y-%m-%dT%H:%M:%SZ', COALESCE(started_at, created_at)),
       CASE WHEN ended_at IS NULL THEN NULL
            ELSE strftime('%Y-%m-%dT%H:%M:%SZ', ended_at) END,
       NULL, '[]', 'null', COALESCE(consolidated, 0)
FROM _py_episodes;

-- 5. Episode steps: rename Python table, recreate with Rust schema
ALTER TABLE episode_steps RENAME TO _py_episode_steps;
CREATE TABLE episode_steps (
    episode_id  TEXT    NOT NULL,
    step_index  INTEGER NOT NULL,
    description TEXT    NOT NULL,
    memory_id   TEXT,
    timestamp   TEXT    NOT NULL,
    PRIMARY KEY (episode_id, step_index),
    FOREIGN KEY (episode_id) REFERENCES episodes(id)
);
INSERT OR IGNORE INTO episode_steps (episode_id, step_index, description, memory_id, timestamp)
SELECT episode_id, position, COALESCE(role, ''),
       memory_id,
       strftime('%Y-%m-%dT%H:%M:%SZ', timestamp)
FROM _py_episode_steps
WHERE episode_id IN (SELECT id FROM episodes);

-- 6. Audit log: rename Python table, recreate with Rust schema
ALTER TABLE audit_log RENAME TO _py_audit_log;
DROP INDEX IF EXISTS idx_audit_ts;
CREATE TABLE audit_log (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    agent_id  TEXT,
    action    TEXT NOT NULL,
    memory_id TEXT,
    details   TEXT
);
CREATE INDEX idx_audit_ts ON audit_log(timestamp);
INSERT OR IGNORE INTO audit_log (timestamp, agent_id, action, memory_id, details)
SELECT strftime('%Y-%m-%dT%H:%M:%SZ', timestamp),
       actor_agent_id, event_type, target_memory_id, details_json
FROM _py_audit_log;

-- 7. Mark migration complete in Python's schema_version table.
INSERT OR REPLACE INTO schema_version (version, applied_at, description)
VALUES (100, datetime('now'), 'Migrated from Python CerebroCortex to Rust schema');
"#;

pub(super) const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS memories (
    id                  TEXT PRIMARY KEY,
    content             TEXT NOT NULL,
    memory_type         TEXT NOT NULL,
    layer               TEXT NOT NULL DEFAULT 'working',
    salience            REAL NOT NULL DEFAULT 0.5,
    tags                TEXT NOT NULL DEFAULT '[]',
    agent_id            TEXT,
    visibility          TEXT NOT NULL DEFAULT 'shared',
    thread_id           TEXT,
    emotional_valence   TEXT,
    emotional_intensity REAL NOT NULL DEFAULT 0.0,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    access_count        INTEGER NOT NULL DEFAULT 0,
    access_times        TEXT NOT NULL DEFAULT '[]',
    fsrs_stability      REAL NOT NULL DEFAULT 1.0,
    fsrs_difficulty     REAL NOT NULL DEFAULT 5.0,
    fsrs_last_review    TEXT,
    metadata            TEXT NOT NULL DEFAULT 'null',
    embedding           BLOB,
    deleted_at          TEXT
);

CREATE TABLE IF NOT EXISTS links (
    source_id           TEXT NOT NULL,
    target_id           TEXT NOT NULL,
    link_type           TEXT NOT NULL,
    weight              REAL NOT NULL DEFAULT 0.5,
    created_at          TEXT NOT NULL,
    last_traversed      TEXT,
    traversal_count     INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (source_id, target_id, link_type),
    FOREIGN KEY (source_id) REFERENCES memories(id),
    FOREIGN KEY (target_id) REFERENCES memories(id)
);

CREATE TABLE IF NOT EXISTS agents (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,
    description     TEXT,
    registered_at   TEXT NOT NULL,
    last_seen       TEXT,
    metadata        TEXT NOT NULL DEFAULT 'null'
);

CREATE TABLE IF NOT EXISTS episodes (
    id           TEXT PRIMARY KEY,
    title        TEXT,
    agent_id     TEXT,
    thread_id    TEXT,
    started_at   TEXT NOT NULL,
    ended_at     TEXT,
    summary      TEXT,
    memory_ids   TEXT NOT NULL DEFAULT '[]',
    metadata     TEXT NOT NULL DEFAULT 'null',
    consolidated INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS episode_steps (
    episode_id  TEXT NOT NULL,
    step_index  INTEGER NOT NULL,
    description TEXT NOT NULL,
    memory_id   TEXT,
    timestamp   TEXT NOT NULL,
    PRIMARY KEY (episode_id, step_index),
    FOREIGN KEY (episode_id) REFERENCES episodes(id)
);

CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT NOT NULL,
    agent_id    TEXT,
    action      TEXT NOT NULL,
    memory_id   TEXT,
    details     TEXT
);

CREATE TABLE IF NOT EXISTS dream_reports (
    id          TEXT PRIMARY KEY,
    agent_id    TEXT,
    started_at  TEXT NOT NULL,
    ended_at    TEXT,
    phases      TEXT NOT NULL DEFAULT '[]',
    metadata    TEXT NOT NULL DEFAULT 'null'
);

CREATE TABLE IF NOT EXISTS memory_versions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id   TEXT NOT NULL,
    content     TEXT NOT NULL,
    tags_json   TEXT NOT NULL DEFAULT '[]',
    salience    REAL NOT NULL,
    visibility  TEXT NOT NULL,
    edited_by   TEXT,
    edited_at   TEXT NOT NULL,
    change_note TEXT,
    FOREIGN KEY (memory_id) REFERENCES memories(id)
);

CREATE INDEX IF NOT EXISTS idx_versions_memory ON memory_versions(memory_id);

CREATE TABLE IF NOT EXISTS vision_embeddings (
    memory_id   TEXT PRIMARY KEY,
    embedding   BLOB NOT NULL,
    image_path  TEXT,
    created_at  TEXT NOT NULL,
    FOREIGN KEY (memory_id) REFERENCES memories(id)
);

CREATE TABLE IF NOT EXISTS memories_ann (
    memory_rowid INTEGER PRIMARY KEY,
    code_64b     BLOB NOT NULL,
    q8_row       BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS memories_ann_meta (
    key   TEXT PRIMARY KEY,
    value BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS graph_layout (
    memory_id   TEXT PRIMARY KEY,
    x           REAL NOT NULL,
    y           REAL NOT NULL,
    computed_at TEXT NOT NULL,
    FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS jepa_models (
    model_key       TEXT PRIMARY KEY,
    embed_model_id  TEXT NOT NULL,
    embed_dim       INTEGER NOT NULL,
    arch_version    INTEGER NOT NULL DEFAULT 1,
    step_count      INTEGER NOT NULL DEFAULT 0,
    ema_loss        REAL NOT NULL DEFAULT 0.0,
    ema_surprise    REAL NOT NULL DEFAULT 0.35,
    var_surprise    REAL NOT NULL DEFAULT 0.04,
    weights_blob    BLOB NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS procedure_outcomes (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    procedure_id      TEXT NOT NULL,
    agent_id          TEXT,
    context_embedding BLOB,
    success           INTEGER NOT NULL,
    created_at        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_proc_outcomes_proc ON procedure_outcomes(procedure_id);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    id UNINDEXED,
    content,
    tags,
    content='memories',
    content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories
WHEN new.deleted_at IS NULL BEGIN
    INSERT INTO memories_fts(rowid, id, content, tags)
    VALUES (new.rowid, new.id, new.content, new.tags);
END;

CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, id, content, tags)
    SELECT 'delete', old.rowid, old.id, old.content, old.tags
    WHERE old.deleted_at IS NULL;
END;

CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, id, content, tags)
    SELECT 'delete', old.rowid, old.id, old.content, old.tags
    WHERE old.deleted_at IS NULL;
    INSERT INTO memories_fts(rowid, id, content, tags)
    SELECT new.rowid, new.id, new.content, new.tags
    WHERE new.deleted_at IS NULL;
END;

CREATE INDEX IF NOT EXISTS idx_memories_agent    ON memories(agent_id);
CREATE INDEX IF NOT EXISTS idx_memories_type     ON memories(memory_type);
CREATE INDEX IF NOT EXISTS idx_memories_layer    ON memories(layer);
CREATE INDEX IF NOT EXISTS idx_memories_vis      ON memories(visibility);
CREATE INDEX IF NOT EXISTS idx_memories_thread   ON memories(thread_id);
CREATE INDEX IF NOT EXISTS idx_memories_deleted  ON memories(deleted_at);
CREATE INDEX IF NOT EXISTS idx_links_source      ON links(source_id);
CREATE INDEX IF NOT EXISTS idx_links_target      ON links(target_id);
CREATE INDEX IF NOT EXISTS idx_audit_ts          ON audit_log(timestamp);
"#;
