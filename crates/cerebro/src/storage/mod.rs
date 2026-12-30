use std::collections::{HashMap, HashSet};

pub mod ann;
pub mod graph;
pub mod sqlite;
pub mod vector;

pub use sqlite::{ListFilter, SqliteStore, WakingLtpUpdate};
pub use vector::VectorStore;

/// Eviction-bounded `(graph_generation, scope_key -> topology_json)` cache (`T3.3`, `MSG-011` #3).
type TopoStatsCache = (u64, HashMap<(Option<String>, bool), serde_json::Value>);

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
    /// `GraphStore::generation`-keyed `/stats.topology` cache (capped at `<= 16` scopes).
    topo_stats_cache: std::sync::Mutex<TopoStatsCache>,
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
            topo_stats_cache: std::sync::Mutex::new((0, HashMap::new())),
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
        self.sqlite.sync_ann_from_sqlite().await?;
        self.graph_data_version = snap_version;
        tracing::debug!(
            "graph + ann + jepa watermarks synced after foreign commit (data_version {snap_version})"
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

    /// Simplex-shielded nascent REM spine turnover (`T3.1`, `D17`):
    /// - When `!topo_enabled`, preserves exact `base_ttl_days` (`7.0d`) cutoff.
    /// - When `topo_enabled`:
    ///   - Isolated maximal 1-simplex nascent spines (`0` structural triangles) expire at `0.5 * base_ttl_days` (`3.5d`).
    ///   - Triangle-embedded nascent spines (`edge_in_structural_triangle`) are shielded up to `1.5 * base_ttl_days` (`10.5d`).
    pub async fn prune_nascent_spines_with_topology(
        &mut self,
        scope: &crate::types::VisibilityScope,
        now: chrono::DateTime<chrono::Utc>,
        base_ttl_days: f32,
        topo_enabled: bool,
    ) -> anyhow::Result<usize> {
        let base_days = base_ttl_days.max(0.1);
        if !topo_enabled {
            let cutoff =
                (now - chrono::Duration::seconds((base_days * 86_400.0) as i64)).to_rfc3339();
            return self.prune_expired_nascent_spines(scope, &cutoff).await;
        }

        let early_cutoff = now - chrono::Duration::seconds((0.5 * base_days * 86_400.0) as i64);
        let shielded_cutoff = now - chrono::Duration::seconds((1.5 * base_days * 86_400.0) as i64);
        let candidates = self
            .sqlite
            .list_nascent_spine_candidates(scope, &early_cutoff.to_rfc3339())
            .await?;
        if candidates.is_empty() {
            return Ok(0);
        }

        let headers = self.sqlite.load_topology_headers(scope).await?;
        let digraph = crate::topology::StructuralDigraph::build(&self.graph, &headers, now, false);

        let mut doomed = Vec::new();
        for (src, tgt, lt, last_trav) in candidates {
            if last_trav <= shielded_cutoff || !digraph.edge_in_structural_triangle(&src, &tgt) {
                doomed.push((src, tgt, lt));
            }
        }
        if doomed.is_empty() {
            return Ok(0);
        }

        let removed = self.sqlite.delete_untraversed_links_batch(&doomed).await?;
        let count = removed.len();
        for (src, tgt, lt) in removed {
            self.graph.remove_edge_exact(&src, &tgt, lt);
        }
        Ok(count)
    }

    /// Surgical stale maximal 1-simplex weed pruning (`T3.2`, `D5`, `D17`):
    /// deletes up to `max_prune` non-nascent, never-walked `LinkType::Semantic` auto-links
    /// (`last_traversed IS NULL`, `traversal_count == 0`, `weight <= max_weight`,
    /// `age >= min_age_days`, caller write-owned `ms.agent_id`) that belong to **zero**
    /// structural triangles (`!edge_in_structural_triangle`).
    pub async fn prune_stale_maximal_1simplices(
        &mut self,
        scope: &crate::types::VisibilityScope,
        now: chrono::DateTime<chrono::Utc>,
        min_age_days: f32,
        max_weight: f32,
        max_prune: usize,
    ) -> anyhow::Result<usize> {
        if max_prune == 0 {
            return Ok(0);
        }
        let cutoff = (now - chrono::Duration::seconds((min_age_days.max(1.0) * 86_400.0) as i64))
            .to_rfc3339();
        let scan_limit = max_prune.saturating_mul(8).max(200);
        let candidates = self
            .sqlite
            .list_stale_semantic_weed_candidates(scope, &cutoff, max_weight, scan_limit)
            .await?;
        if candidates.is_empty() {
            return Ok(0);
        }

        let headers = self.sqlite.load_topology_headers(scope).await?;
        let digraph = crate::topology::StructuralDigraph::build(&self.graph, &headers, now, false);

        let mut doomed = Vec::with_capacity(max_prune.min(candidates.len()));
        for (src, tgt, lt) in candidates {
            if !digraph.edge_in_structural_triangle(&src, &tgt) {
                doomed.push((src, tgt, lt));
                if doomed.len() >= max_prune {
                    break;
                }
            }
        }
        if doomed.is_empty() {
            return Ok(0);
        }

        let removed = self.sqlite.delete_untraversed_links_batch(&doomed).await?;
        let count = removed.len();
        for (src, tgt, lt) in removed {
            self.graph.remove_edge_exact(&src, &tgt, lt);
        }
        Ok(count)
    }

    /// Return `GraphStore::generation`-cached `/stats.topology` telemetry (`T3.3`, `MSG-011` #3).
    pub async fn cached_topology_stats(
        &self,
        scope: &crate::types::VisibilityScope,
        topo_enabled: bool,
    ) -> anyhow::Result<serde_json::Value> {
        let cur_gen = self.graph.generation;
        let scope_key = (
            scope.agent_id.as_ref().map(|a| a.0.clone()),
            scope.shared_only,
        );
        {
            let cache = self
                .topo_stats_cache
                .lock()
                .expect("topo_stats_cache mutex poisoned");
            if cache.0 == cur_gen {
                if let Some(existing) = cache.1.get(&scope_key) {
                    let mut out = existing.clone();
                    if let Some(obj) = out.as_object_mut() {
                        obj.insert("enabled".to_string(), serde_json::json!(topo_enabled));
                    }
                    return Ok(out);
                }
            }
        }

        let headers = self.sqlite.load_topology_headers(scope).await?;
        let now = chrono::Utc::now();
        let digraph_all =
            crate::topology::StructuralDigraph::build(&self.graph, &headers, now, false);
        let rep = digraph_all.scan_global_simplices(crate::topology::GLOBAL_OPS_BUDGET);
        let digraph_cav =
            crate::topology::StructuralDigraph::build(&self.graph, &headers, now, true);
        let cavities = crate::topology::detect_unconed_cavities(&digraph_cav);

        let val = serde_json::json!({
            "enabled": topo_enabled,
            "raw_structural_edges": rep.raw_structural_edges,
            "structural_edges": rep.structural_edges,
            "simplex_counts": rep.simplex_counts,
            "max_dim": rep.max_dim,
            "euler_char": rep.euler_char,
            "maximal_1_simplices": rep.maximal_1_simplices,
            "directed_3_cycles": rep.directed_3_cycles,
            "unconed_cavities": cavities.len(),
        });

        {
            let mut cache = self
                .topo_stats_cache
                .lock()
                .expect("topo_stats_cache mutex poisoned");
            if cache.0 != cur_gen {
                cache.0 = cur_gen;
                cache.1.clear();
            }
            if cache.1.len() >= 16 {
                cache.1.clear();
            }
            cache.1.insert(scope_key, val.clone());
        }
        Ok(val)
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
