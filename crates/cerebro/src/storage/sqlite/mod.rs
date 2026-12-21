use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

use anyhow::Result;
use rusqlite::Connection;
use tokio::sync::Mutex;

use crate::{
    models::AssociativeLink,
    types::{MemoryId, MemoryType},
};

mod analytics;
mod collections;
mod episodes;
mod jepa;
mod layout;
mod lifecycle;
mod links;
mod memories;
mod row;
mod schema;

#[cfg(test)]
mod tests;

pub use links::WakingLtpUpdate;

/// Register the sqlite-vec extension exactly once for the process.
/// Uses `sqlite3_auto_extension` so every subsequent `Connection::open*` call has `vec0`.
fn register_sqlite_vec() -> bool {
    static REGISTERED: OnceLock<bool> = OnceLock::new();
    *REGISTERED.get_or_init(|| {
        unsafe {
            use rusqlite::ffi::sqlite3_auto_extension;
            use sqlite_vec::sqlite3_vec_init;
            type ExtInit = unsafe extern "C" fn(
                *mut rusqlite::ffi::sqlite3,
                *mut *const std::os::raw::c_char,
                *const rusqlite::ffi::sqlite3_api_routines,
            ) -> std::os::raw::c_int;
            sqlite3_auto_extension(Some(std::mem::transmute::<*const (), ExtInit>(
                sqlite3_vec_init as *const (),
            )));
        }
        true
    })
}

/// Restrict data directory (`0700`) and SQLite/WAL/SHM files (`0600`) to the
/// owning Unix user (`H-14` / `D10`). Best-effort on parent dirs when pointing
/// at shared temp/system roots so `/tmp/*.db` tests never fail with `EPERM`.
#[cfg(unix)]
fn tighten_db_permissions(path: &Path, created_parent: bool) {
    use std::os::unix::fs::PermissionsExt;

    if created_parent {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() && parent != std::env::temp_dir() {
                if let Err(e) =
                    std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))
                {
                    tracing::debug!("skipping chmod 0700 on {}: {e}", parent.display());
                }
            }
        }
    }

    for suffix in ["", "-wal", "-shm"] {
        let candidate = if suffix.is_empty() {
            path.to_path_buf()
        } else {
            let mut os = path.as_os_str().to_os_string();
            os.push(suffix);
            std::path::PathBuf::from(os)
        };
        if candidate.exists() {
            if let Err(e) =
                std::fs::set_permissions(&candidate, std::fs::Permissions::from_mode(0o600))
            {
                tracing::warn!(
                    "failed to enforce 0600 permissions on {}: {e}",
                    candidate.display()
                );
            }
        }
    }
}

#[cfg(not(unix))]
fn tighten_db_permissions(_path: &Path, _created_parent: bool) {}

/// SQLite backend — single source of truth for all persistent state.
/// Graph and vector index are derived from this; never written independently.
pub struct SqliteStore {
    pub(super) conn: Arc<Mutex<Connection>>,
    /// True when `sqlite-vec` was registered and `memory_vectors` (`distance_metric=cosine`) exists.
    pub vec_available: bool,
}

/// Filters for `list_memories_scoped`.
pub struct ListFilter {
    pub memory_type: Option<MemoryType>,
    pub limit: usize,
    pub offset: usize,
    pub include_deleted: bool,
    pub since: Option<chrono::DateTime<chrono::Utc>>,
}

impl Default for ListFilter {
    fn default() -> Self {
        Self {
            memory_type: None,
            limit: 50,
            offset: 0,
            include_deleted: false,
            since: None,
        }
    }
}

impl SqliteStore {
    pub async fn open(path: &Path) -> Result<Self> {
        let mut created_parent = false;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() && !parent.exists() {
                std::fs::create_dir_all(parent)?;
                created_parent = true;
            }
        }

        register_sqlite_vec();
        let mut conn = Connection::open(path)?;
        // CB-002: two daemons (cerebro-mcp + cerebro-api) share one DB file.
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA synchronous=NORMAL;",
        )?;

        // Base schema (no vec0 dependency)
        conn.execute_batch(schema::SCHEMA_SQL)?;

        // One-time migration from Python CerebroCortex schema (if `memory_nodes` is present).
        schema::migrate_from_python(&mut conn)?;

        // Heal legacy Python-migrated databases: ghost FK on `memory_versions`,
        // stranded orphan tables (`memory_nodes_fts`, `attachments`, `dream_log`, empty `tags`),
        // FTS insert trigger guard, and `episodes.consolidated` watermark column.
        schema::repair_ghost_fk_memory_versions(&conn)?;
        schema::reap_legacy_orphan_tables(&conn)?;
        schema::ensure_fts_triggers(&conn)?;
        schema::ensure_episodes_consolidated_column(&conn)?;

        // Ensure `memory_vectors` uses `distance_metric=cosine` (`C-01`), transparently
        // upgrading legacy L2 `vec0` tables by re-indexing live `memories.embedding` blobs.
        let vec_available = schema::ensure_cosine_vec0(&mut conn);

        tighten_db_permissions(path, created_parent);

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            vec_available,
        })
    }

    /// Clone the shared connection `Arc` — used by `VectorStore`.
    pub fn shared_conn(&self) -> Arc<Mutex<Connection>> {
        self.conn.clone()
    }

    /// SQLite's cross-connection change counter (`PRAGMA data_version`).
    /// Moves only when ANOTHER connection commits (`CB-003`).
    pub async fn data_version(&self) -> Result<i64> {
        let conn = self.conn.lock().await;
        Ok(conn.query_row("PRAGMA data_version", [], |r| r.get(0))?)
    }

    /// Atomically snapshot `(data_version, live_memory_ids, live_links)` inside a
    /// single read transaction under one connection lock (`M-06`), preventing torn
    /// node/edge views during cross-process commits.
    pub async fn load_graph_snapshot(&self) -> Result<(i64, Vec<MemoryId>, Vec<AssociativeLink>)> {
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        let version: i64 = tx.query_row("PRAGMA data_version", [], |r| r.get(0))?;

        let mut ids = Vec::new();
        {
            let mut stmt = tx.prepare("SELECT id FROM memories WHERE deleted_at IS NULL")?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
            for r in rows {
                ids.push(MemoryId(r?));
            }
        }

        let mut links = Vec::new();
        {
            let mut stmt = tx.prepare(
                "SELECT l.source_id, l.target_id, l.link_type, l.weight, \
                        l.created_at, l.last_traversed, l.traversal_count \
                 FROM links l \
                 JOIN memories ms ON ms.id = l.source_id AND ms.deleted_at IS NULL \
                 JOIN memories mt ON mt.id = l.target_id AND mt.deleted_at IS NULL",
            )?;
            let rows = stmt.query_map([], row::row_to_raw_link)?;
            for r in rows {
                links.push(r?.into_link()?);
            }
        }

        Ok((version, ids, links))
    }
}
