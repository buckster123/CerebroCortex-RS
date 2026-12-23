use std::{
    collections::HashMap,
    sync::atomic::{AtomicU64, Ordering},
};

use petgraph::{graph::NodeIndex, Graph};

use crate::{models::AssociativeLink, storage::SqliteStore, types::MemoryId};

static NEXT_GRAPH_GEN: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_graph_gen() -> u64 {
    NEXT_GRAPH_GEN.fetch_add(1, Ordering::Relaxed)
}

/// In-memory petgraph — rebuilt from SQLite on startup.
/// The graph is the read-fast cache; SQLite is always written first.
pub struct GraphStore {
    pub graph: Graph<MemoryId, AssociativeLink>,
    pub index: HashMap<MemoryId, NodeIndex>,
    /// Strictly monotonic process-wide mutation counter (`T3.3`, `MSG-011` Guard #3)
    /// used to invalidate cached `/stats.topology` snapshots on both in-process
    /// mutations and foreign-commit `from_snapshot` rebuilds (`PRAGMA data_version`
    /// does not increment on own-connection commits).
    pub generation: u64,
}

impl Default for GraphStore {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphStore {
    pub fn new() -> Self {
        Self {
            graph: Graph::new(),
            index: HashMap::new(),
            generation: next_graph_gen(),
        }
    }

    #[inline]
    fn bump_generation(&mut self) {
        self.generation = next_graph_gen();
    }

    pub fn from_snapshot(ids: Vec<MemoryId>, links: Vec<AssociativeLink>) -> Self {
        let mut store = Self::new();
        for id in ids {
            store.add_node(id);
        }
        for link in links {
            if let Err(e) = store.add_edge(link) {
                tracing::warn!("graph rebuild: skipping orphan link — {e}");
            }
        }
        store.bump_generation();
        tracing::info!(
            nodes = store.graph.node_count(),
            edges = store.graph.edge_count(),
            generation = store.generation,
            "graph rebuilt from SQLite"
        );
        store
    }

    pub async fn rebuild_from_db(sqlite: &SqliteStore) -> anyhow::Result<Self> {
        let (_, ids, links) = sqlite.load_graph_snapshot().await?;
        Ok(Self::from_snapshot(ids, links))
    }

    pub fn add_node(&mut self, id: MemoryId) -> NodeIndex {
        if let Some(&existing) = self.index.get(&id) {
            return existing;
        }
        let idx = self.graph.add_node(id.clone());
        self.index.insert(id, idx);
        self.bump_generation();
        idx
    }

    pub fn remove_node(&mut self, id: &MemoryId) {
        let Some(idx) = self.index.remove(id) else {
            return;
        };
        self.graph.remove_node(idx); // swaps the last node into `idx`
                                     // If a node was swapped into `idx`, its map entry is now stale → repair it.
        if let Some(swapped_id) = self.graph.node_weight(idx) {
            self.index.insert(swapped_id.clone(), idx);
        }
        self.bump_generation();
    }

    pub fn add_edge(&mut self, link: AssociativeLink) -> anyhow::Result<()> {
        let src = self
            .index
            .get(&link.source_id)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("source {} not in graph", link.source_id.0))?;
        let tgt = self
            .index
            .get(&link.target_id)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("target {} not in graph", link.target_id.0))?;
        // Re-assertion updates the existing edge in place — mirroring
        // `insert_link`'s upsert (weight ratchets, activation stamp/count
        // advance). petgraph happily stores parallel edges, and a duplicate
        // edge would double-count in spreading conductance.
        use petgraph::visit::EdgeRef;
        let existing = self
            .graph
            .edges_connecting(src, tgt)
            .find(|e| e.weight().link_type == link.link_type)
            .map(|e| e.id());
        if let Some(eidx) = existing {
            let e = self
                .graph
                .edge_weight_mut(eidx)
                .expect("edge index from edges_connecting");
            e.weight = e.weight.max(link.weight);
            e.last_traversed = Some(link.created_at);
            e.traversal_count += 1;
            self.bump_generation();
            return Ok(());
        }
        self.graph.add_edge(src, tgt, link);
        self.bump_generation();
        Ok(())
    }

    /// Boost existing edge weights between `a` and `b` (either direction) by `delta`
    /// without altering `last_traversed` or `traversal_count` (`M-12` / `R-30`).
    pub fn strengthen_edge_between(&mut self, a: &MemoryId, b: &MemoryId, delta: f32) -> bool {
        use petgraph::visit::EdgeRef;
        let (Some(&ai), Some(&bi)) = (self.index.get(a), self.index.get(b)) else {
            return false;
        };
        let edge_ids: Vec<_> = self
            .graph
            .edges_connecting(ai, bi)
            .chain(self.graph.edges_connecting(bi, ai))
            .map(|e| e.id())
            .collect();
        if edge_ids.is_empty() {
            return false;
        }
        for eid in edge_ids {
            if let Some(w) = self.graph.edge_weight_mut(eid) {
                w.weight = (w.weight + delta).min(1.0);
            }
        }
        self.bump_generation();
        true
    }

    pub fn neighbors(&self, id: &MemoryId) -> Vec<&MemoryId> {
        match self.index.get(id) {
            None => vec![],
            Some(&idx) => self.graph.neighbors(idx).map(|n| &self.graph[n]).collect(),
        }
    }

    /// Update an existing directed edge's weight, `last_traversed`, and `traversal_count`
    /// in place after waking spine-head LTP (`L2`).
    pub fn update_edge_traversal(
        &mut self,
        src: &MemoryId,
        tgt: &MemoryId,
        link_type: crate::types::LinkType,
        new_weight: f32,
        now: chrono::DateTime<chrono::Utc>,
    ) -> bool {
        use petgraph::visit::EdgeRef;
        let (Some(&u), Some(&v)) = (self.index.get(src), self.index.get(tgt)) else {
            return false;
        };
        let eid = self
            .graph
            .edges_connecting(u, v)
            .find(|e| e.weight().link_type == link_type)
            .map(|e| e.id());
        if let Some(id) = eid {
            if let Some(w) = self.graph.edge_weight_mut(id) {
                w.weight = new_weight;
                w.last_traversed = Some(now);
                w.traversal_count = w.traversal_count.saturating_add(1);
                self.bump_generation();
                return true;
            }
        }
        false
    }

    /// Stamp `last_traversed` and `traversal_count += 1` in place without changing `weight` (`L2`).
    pub fn record_edge_traversal_only(
        &mut self,
        src: &MemoryId,
        tgt: &MemoryId,
        link_type: crate::types::LinkType,
        now: chrono::DateTime<chrono::Utc>,
    ) -> bool {
        use petgraph::visit::EdgeRef;
        let (Some(&u), Some(&v)) = (self.index.get(src), self.index.get(tgt)) else {
            return false;
        };
        let eid = self
            .graph
            .edges_connecting(u, v)
            .find(|e| e.weight().link_type == link_type)
            .map(|e| e.id());
        if let Some(id) = eid {
            if let Some(w) = self.graph.edge_weight_mut(id) {
                w.last_traversed = Some(now);
                w.traversal_count = w.traversal_count.saturating_add(1);
                self.bump_generation();
                return true;
            }
        }
        false
    }

    /// Swap-safe removal of a specific `(src, tgt, link_type)` edge (`L2`, `MSG-004` Guard #2):
    /// resolves `EdgeIndex` fresh on every call because `petgraph::Graph::remove_edge`
    /// swap-invalidates the highest `EdgeIndex` while keeping `NodeIndex` handles intact.
    pub fn remove_edge_exact(
        &mut self,
        src: &MemoryId,
        tgt: &MemoryId,
        link_type: crate::types::LinkType,
    ) -> bool {
        use petgraph::visit::EdgeRef;
        let (Some(&u), Some(&v)) = (self.index.get(src), self.index.get(tgt)) else {
            return false;
        };
        let eid = self
            .graph
            .edges_connecting(u, v)
            .find(|e| e.weight().link_type == link_type)
            .map(|e| e.id());
        match eid {
            Some(id) => {
                let removed = self.graph.remove_edge(id).is_some();
                if removed {
                    self.bump_generation();
                }
                removed
            }
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::LinkType;

    #[test]
    fn add_node_is_idempotent_and_remove_repairs_swapped_index() {
        let mut g = GraphStore::new();
        let a = MemoryId("a".into());
        let b = MemoryId("b".into());
        let c = MemoryId("c".into());
        let ia1 = g.add_node(a.clone());
        let ia2 = g.add_node(a.clone());
        assert_eq!(ia1, ia2);
        assert_eq!(g.graph.node_count(), 1);

        g.add_node(b.clone());
        g.add_node(c.clone());
        g.remove_node(&a); // swaps `c` into `a`'s old NodeIndex(0)
        assert_eq!(g.graph[g.index[&c]], c);
        assert_eq!(g.graph[g.index[&b]], b);
    }

    #[test]
    fn add_edge_ratchets_and_strengthen_preserves_timestamps() {
        let mut g = GraphStore::new();
        let a = MemoryId("a".into());
        let b = MemoryId("b".into());
        g.add_node(a.clone());
        g.add_node(b.clone());

        g.add_edge(AssociativeLink::new(
            a.clone(),
            b.clone(),
            LinkType::Temporal,
            0.5,
        ))
        .unwrap();
        assert!(g.strengthen_edge_between(&b, &a, 0.2));
        let e = g.graph.edge_weights().next().unwrap();
        assert!((e.weight - 0.7).abs() < 1e-6);
        assert!(e.last_traversed.is_none());
        assert_eq!(e.traversal_count, 0);
    }

    #[test]
    fn remove_edge_exact_is_swap_safe_across_multiple_deletions() {
        let mut g = GraphStore::new();
        let a = MemoryId("a".into());
        let b = MemoryId("b".into());
        let c = MemoryId("c".into());
        g.add_node(a.clone());
        g.add_node(b.clone());
        g.add_node(c.clone());
        g.add_edge(AssociativeLink::new(
            a.clone(),
            b.clone(),
            LinkType::Semantic,
            0.28,
        ))
        .unwrap();
        g.add_edge(AssociativeLink::new(
            b.clone(),
            c.clone(),
            LinkType::Semantic,
            0.28,
        ))
        .unwrap();
        g.add_edge(AssociativeLink::new(
            a.clone(),
            c.clone(),
            LinkType::Causal,
            0.50,
        ))
        .unwrap();

        // Removing the first edge swap-relocates the third edge's EdgeIndex inside petgraph.
        assert!(g.remove_edge_exact(&a, &b, LinkType::Semantic));
        assert!(g.remove_edge_exact(&b, &c, LinkType::Semantic));
        assert_eq!(g.graph.edge_count(), 1);
        assert!(g.remove_edge_exact(&a, &c, LinkType::Causal));
        assert_eq!(g.graph.edge_count(), 0);
    }

    #[test]
    fn generation_monotonically_increases_across_mutators_and_rebuilds() {
        let mut g = GraphStore::new();
        let g0 = g.generation;
        let a = MemoryId("a".into());
        let b = MemoryId("b".into());
        g.add_node(a.clone());
        let g1 = g.generation;
        assert!(g1 > g0);
        // Idempotent duplicate `add_node` must NOT bump generation.
        g.add_node(a.clone());
        assert_eq!(g.generation, g1);

        g.add_node(b.clone());
        let g2 = g.generation;
        assert!(g2 > g1);

        g.add_edge(AssociativeLink::new(
            a.clone(),
            b.clone(),
            LinkType::Causal,
            0.50,
        ))
        .unwrap();
        let g3 = g.generation;
        assert!(g3 > g2);

        assert!(g.strengthen_edge_between(&a, &b, 0.10));
        let g4 = g.generation;
        assert!(g4 > g3);

        let now = chrono::Utc::now();
        assert!(g.record_edge_traversal_only(&a, &b, LinkType::Causal, now));
        let g5 = g.generation;
        assert!(g5 > g4);

        assert!(g.update_edge_traversal(&a, &b, LinkType::Causal, 0.70, now));
        let g6 = g.generation;
        assert!(g6 > g5);

        assert!(g.remove_edge_exact(&a, &b, LinkType::Causal));
        let g7 = g.generation;
        assert!(g7 > g6);

        let rebuilt = GraphStore::from_snapshot(vec![a.clone(), b.clone()], vec![]);
        assert!(
            rebuilt.generation > g7,
            "fresh snapshot rebuild must never collide with an older generation"
        );
    }
}
