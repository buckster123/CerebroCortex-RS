use std::collections::{HashMap, HashSet};

pub mod graph;
pub mod sqlite;
pub mod vector;

pub use sqlite::{ListFilter, SqliteStore, WakingLtpUpdate};
pub use vector::VectorStore;

/// StorageCoordinator owns all three storage backends and keeps them in sync.
/// Graph, vector index, and JEPA step watermarks are derived from SQLite (single source of truth).
pub struct StorageCoordinator {
    pub sqlite: SqliteStore,
    pub graph: graph::GraphStore,
    pub vector: vector::VectorStore,
    /// `PRAGMA data_version` at the time the graph & JEPA watermarks were last synced (`CB-003` / `J-S1`).
    graph_data_version: i64,
    /// Last observed `jepa_models.step_count` per `model_key` (`PF-07` / `J-S1`).
    jepa_step_counts: HashMap<String, u64>,
    /// `model_key`s modified by a foreign commit awaiting hot-reload into `CerebroCortex.jepa`.
    pending_jepa_reload: HashSet<String>,
}

impl StorageCoordinator {
    pub async fn new(config: &crate::config::Config) -> anyhow::Result<Self> {
        let sqlite = SqliteStore::open(&config.db_path).await?;
        let (graph_data_version, ids, links) = sqlite.load_graph_snapshot().await?;
        let jepa_step_counts = sqlite.list_jepa_step_counts().await?;
        let graph = graph::GraphStore::from_snapshot(ids, links);
        let vector = vector::VectorStore::new(&sqlite, &config.embed_model).await?;
        Ok(Self {
            sqlite,
            graph,
            vector,
            graph_data_version,
            jepa_step_counts,
            pending_jepa_reload: HashSet::new(),
        })
    }

    /// Whether another process has committed to the database since this
    /// process last synced its graph / JEPA watermarks (`CB-003` / `J-S1`).
    pub async fn graph_is_stale(&self) -> anyhow::Result<bool> {
        Ok(!self.pending_jepa_reload.is_empty()
            || self.sqlite.data_version().await? != self.graph_data_version)
    }

    /// Whether any `jepa_models` rows changed in a foreign commit and await reload.
    pub fn has_pending_jepa_reload(&self) -> bool {
        !self.pending_jepa_reload.is_empty()
    }

    /// Drain pending JEPA model keys flagged by `refresh_graph`.
    pub fn take_pending_jepa_reload(&mut self) -> HashSet<String> {
        std::mem::take(&mut self.pending_jepa_reload)
    }

    /// Record an in-process JEPA step update so our own writes match `jepa_step_counts`.
    pub fn note_jepa_step(&mut self, model_key: &str, step_count: u64) {
        self.jepa_step_counts
            .insert(model_key.to_string(), step_count);
        self.pending_jepa_reload.remove(model_key);
    }

    /// Rebuild the in-memory graph and check `jepa_models.step_count` watermarks
    /// if a foreign commit made `PRAGMA data_version` stale (`CB-003` + `J-S1`).
    /// Never swallows a foreign JEPA update even when called directly by `associate()`.
    pub async fn refresh_graph(&mut self) -> anyhow::Result<bool> {
        let current = self.sqlite.data_version().await?;
        if current == self.graph_data_version {
            return Ok(false);
        }
        let (snap_version, ids, links) = self.sqlite.load_graph_snapshot().await?;
        let latest_jepa = self.sqlite.list_jepa_step_counts().await?;
        for (key, sc) in &latest_jepa {
            if self.jepa_step_counts.get(key).copied() != Some(*sc) {
                self.pending_jepa_reload.insert(key.clone());
            }
        }
        self.jepa_step_counts = latest_jepa;
        self.graph = graph::GraphStore::from_snapshot(ids, links);
        self.graph_data_version = snap_version;
        tracing::debug!(
            "graph + jepa watermarks synced after foreign commit (data_version {snap_version})"
        );
        Ok(true)
    }

    /// Soft-delete a memory and prune it from the in-memory graph so spreading
    /// stops traversing it immediately (not just after the next restart rebuild).
    /// Returns whether a live row was deleted. Callers must hold a write lock.
    /// Scope-enforced (CB-018); the graph eviction is GATED on the row actually
    /// deleting — evicting on a scope-denied delete would hide a live memory
    /// from spreading until restart.
    pub async fn delete_memory(
        &mut self,
        id: &crate::types::MemoryId,
        scope: &crate::types::VisibilityScope,
    ) -> anyhow::Result<bool> {
        let deleted = self.sqlite.delete_memory(id, scope).await?;
        if deleted {
            self.graph.remove_node(id); // idempotent if already absent
        }
        Ok(deleted)
    }

    /// Hard-delete a memory (and dependents) and prune it from the graph.
    /// Scope-enforced (CB-018); eviction gated like `delete_memory`.
    pub async fn purge_memory(
        &mut self,
        id: &crate::types::MemoryId,
        scope: &crate::types::VisibilityScope,
    ) -> anyhow::Result<bool> {
        let purged = self.sqlite.purge_memory(id, scope).await?;
        if purged {
            self.graph.remove_node(id);
        }
        Ok(purged)
    }

    /// Soft-delete many memories and prune each from the graph. Scope-enforced
    /// (CB-018): only the ids the store ACTUALLY deleted (its RETURNING set)
    /// are evicted — a scoped-out id keeps its graph node. Returns the count.
    pub async fn bulk_delete(
        &mut self,
        ids: &[crate::types::MemoryId],
        scope: &crate::types::VisibilityScope,
    ) -> anyhow::Result<usize> {
        let deleted = self.sqlite.bulk_delete(ids, scope).await?;
        for id in &deleted {
            self.graph.remove_node(id);
        }
        Ok(deleted.len())
    }

    /// Soft-delete a thread's owned memories and evict them from `petgraph` (`H-11` / `R-08`).
    pub async fn prune_thread(
        &mut self,
        thread_id: &str,
        scope: &crate::types::VisibilityScope,
    ) -> anyhow::Result<usize> {
        let deleted = self.sqlite.prune_thread_ids(thread_id, scope).await?;
        for id in &deleted {
            self.graph.remove_node(id);
        }
        Ok(deleted.len())
    }

    /// Strengthen any existing link between `a` and `b` in both SQLite and `petgraph`
    /// without altering `last_traversed` or `traversal_count` (`M-12` / `R-30`).
    pub async fn strengthen_link_between(
        &mut self,
        a: &crate::types::MemoryId,
        b: &crate::types::MemoryId,
        delta: f32,
    ) -> anyhow::Result<bool> {
        let updated = self.sqlite.strengthen_link_between(a, b, delta).await?;
        if updated {
            self.graph.strengthen_edge_between(a, b, delta);
        }
        Ok(updated)
    }

    /// Persist waking recall edge LTP graduations + plain traversals to SQLite first,
    /// then mirror into `GraphStore` (`L2`, `D1`).
    pub async fn apply_waking_edge_updates(
        &mut self,
        ltp_updates: &[WakingLtpUpdate],
        plain_traversals: &[(
            crate::types::MemoryId,
            crate::types::MemoryId,
            crate::types::LinkType,
        )],
        agent_id: Option<&str>,
        now: chrono::DateTime<chrono::Utc>,
    ) -> anyhow::Result<()> {
        self.sqlite
            .apply_waking_edge_updates(ltp_updates, plain_traversals, agent_id, now)
            .await?;
        for u in ltp_updates {
            self.graph.update_edge_traversal(
                &u.source_id,
                &u.target_id,
                u.link_type,
                u.new_weight,
                now,
            );
        }
        for (src, tgt, lt) in plain_traversals {
            self.graph.record_edge_traversal_only(src, tgt, *lt, now);
        }
        Ok(())
    }

    /// Prune expired nascent REM spines from SQLite first, then swap-safely remove
    /// each edge from `GraphStore` (`L2`, `MSG-004` Guard #2).
    pub async fn prune_expired_nascent_spines(
        &mut self,
        scope: &crate::types::VisibilityScope,
        cutoff_rfc3339: &str,
    ) -> anyhow::Result<usize> {
        let removed = self
            .sqlite
            .prune_expired_nascent_spines(scope, cutoff_rfc3339)
            .await?;
        let count = removed.len();
        for (src, tgt, lt) in removed {
            self.graph.remove_edge_exact(&src, &tgt, lt);
        }
        Ok(count)
    }

    /// Un-delete a memory and re-introduce it to the graph. A full rebuild (rare
    /// admin op, not a hot path) restores the node **and its links** in one shot —
    /// incrementally re-adding edges would need to re-fetch them anyway.
    /// Scope-enforced (CB-018).
    pub async fn restore_memory(
        &mut self,
        id: &crate::types::MemoryId,
        scope: &crate::types::VisibilityScope,
    ) -> anyhow::Result<bool> {
        let restored = self.sqlite.restore_memory(id, scope).await?;
        if restored {
            let (snap_version, ids, links) = self.sqlite.load_graph_snapshot().await?;
            self.graph = graph::GraphStore::from_snapshot(ids, links);
            self.graph_data_version = snap_version;
        }
        Ok(restored)
    }
}
