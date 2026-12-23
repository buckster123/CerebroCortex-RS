//! Zero-dependency Directed Flag Complex & Cavity Topology Layer (`T0..T3`, `CHARTER.md` `D17`).
//!
//! Models Reimann, Hess & Markram's directed-simplex and topological-cavity cortical framework
//! over CerebroCortex's structural link digraph (`!Affective && !Contradicts`), completely
//! independent of ONNX embeddings so `--no-default-features` Nano-tier nodes benefit too (`D4`).

pub mod cavities;
pub mod complex;

use chrono::{DateTime, Utc};

use crate::types::{AgentId, MemoryId, MemoryLayer, MemoryType, Visibility};

pub use cavities::{
    detect_unconed_cavities, is_coned, jaccard_out, select_disjoint_cavities, CavityKind,
    DetectedCavity,
};
pub use complex::{
    analyze_active_subgraph, effective_conductance, is_structural_link_type,
    simplicial_coherence_multiplier, ActiveSubgraphAnalysis, ActiveTopologySummary,
    GlobalTopologyReport, StructuralDigraph, ACTIVE_MAX_VERTICES, ACTIVE_OPS_BUDGET,
    GLOBAL_OPS_BUDGET,
};

/// Lightweight memory metadata header loaded in a single SQLite scan (`T0.2`, `MSG-011` #1).
#[derive(Debug, Clone)]
pub struct NodeTopoHeader {
    pub id: MemoryId,
    pub memory_type: MemoryType,
    pub layer: MemoryLayer,
    pub salience: f32,
    pub created_at: DateTime<Utc>,
    pub visibility: Visibility,
    pub agent_id: Option<AgentId>,
    pub is_session_note: bool,
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use chrono::{Duration, Utc};

    use super::*;
    use crate::{
        models::AssociativeLink,
        storage::graph::GraphStore,
        types::{LinkType, MemoryId, MemoryLayer, MemoryType, Visibility},
    };

    fn hdr(id: &str, mt: MemoryType, sal: f32, is_sn: bool, secs_offset: i64) -> NodeTopoHeader {
        NodeTopoHeader {
            id: MemoryId(id.to_string()),
            memory_type: mt,
            layer: MemoryLayer::Working,
            salience: sal,
            created_at: Utc::now() + Duration::seconds(secs_offset),
            visibility: Visibility::Shared,
            agent_id: None,
            is_session_note: is_sn,
        }
    }

    #[test]
    fn f2_betti_distinguishes_hollow_cycle_filled_simplex_and_coned_diamond() {
        let now = Utc::now();

        // 1. Hollow 3-cycle `a -> b -> c -> a`: beta_0 = 1, beta_1 = 1, S = [3, 3, 0, 0, 0, 0].
        let mut g = GraphStore::new();
        let a = g.add_node(MemoryId("a".into()));
        let b = g.add_node(MemoryId("b".into()));
        let c = g.add_node(MemoryId("c".into()));
        g.add_edge(AssociativeLink::new(
            MemoryId("a".into()),
            MemoryId("b".into()),
            LinkType::Causal,
            0.8,
        ))
        .unwrap();
        g.add_edge(AssociativeLink::new(
            MemoryId("b".into()),
            MemoryId("c".into()),
            LinkType::Causal,
            0.8,
        ))
        .unwrap();
        g.add_edge(AssociativeLink::new(
            MemoryId("c".into()),
            MemoryId("a".into()),
            LinkType::Causal,
            0.8,
        ))
        .unwrap();

        let res_hollow =
            analyze_active_subgraph(&g.graph, &[(a, 0.9), (b, 0.8), (c, 0.7)], now, 0.15);
        assert_eq!(res_hollow.summary.betti_0, 1);
        assert_eq!(res_hollow.summary.betti_1, 1);
        assert_eq!(res_hollow.summary.simplex_counts[2], 0);
        // 1D-only graph must keep strict 1.0 coherence multipliers!
        for &m in res_hollow.multipliers.values() {
            assert!((m - 1.0).abs() < 1e-6);
        }

        // 2. Transitive 2-simplex `a -> b, b -> c, a -> c`: beta_0 = 1, beta_1 = 0, S_2 = 1.
        let mut g2 = GraphStore::new();
        let a2 = g2.add_node(MemoryId("a".into()));
        let b2 = g2.add_node(MemoryId("b".into()));
        let c2 = g2.add_node(MemoryId("c".into()));
        for (u, v) in [("a", "b"), ("b", "c"), ("a", "c")] {
            g2.add_edge(AssociativeLink::new(
                MemoryId(u.into()),
                MemoryId(v.into()),
                LinkType::Semantic,
                0.8,
            ))
            .unwrap();
        }
        let res_filled =
            analyze_active_subgraph(&g2.graph, &[(a2, 0.9), (b2, 0.8), (c2, 0.7)], now, 0.15);
        assert_eq!(res_filled.summary.betti_0, 1);
        assert_eq!(res_filled.summary.betti_1, 0);
        assert_eq!(res_filled.summary.simplex_counts[2], 1);
        // Positional hierarchy: sink `c` (1.35) > source-apex `a` (1.25) > interior `b` (1.00) > 1.0!
        let ga = res_filled.multipliers[&MemoryId("a".into())];
        let gb = res_filled.multipliers[&MemoryId("b".into())];
        let gc = res_filled.multipliers[&MemoryId("c".into())];
        assert!(
            gc > ga && ga > gb && gb > 1.0,
            "got gc={gc}, ga={ga}, gb={gb}"
        );

        // 3. Bipartite diamond `{a1, a2} -> {b1, b2}`: beta_1 = 1 before coning, beta_1 = 0 after Schematic source-cone `s -> all`!
        let mut gd = GraphStore::new();
        let na1 = gd.add_node(MemoryId("a1".into()));
        let na2 = gd.add_node(MemoryId("a2".into()));
        let nb1 = gd.add_node(MemoryId("b1".into()));
        let nb2 = gd.add_node(MemoryId("b2".into()));
        for (u, v) in [("a1", "b1"), ("a1", "b2"), ("a2", "b1"), ("a2", "b2")] {
            gd.add_edge(AssociativeLink::new(
                MemoryId(u.into()),
                MemoryId(v.into()),
                LinkType::Semantic,
                0.7,
            ))
            .unwrap();
        }
        let unconed = analyze_active_subgraph(
            &gd.graph,
            &[(na1, 0.8), (na2, 0.8), (nb1, 0.6), (nb2, 0.6)],
            now,
            0.15,
        );
        assert_eq!(unconed.summary.betti_1, 1);

        let ns = gd.add_node(MemoryId("schema_s".into()));
        for v in ["a1", "a2", "b1", "b2"] {
            gd.add_edge(AssociativeLink::new(
                MemoryId("schema_s".into()),
                MemoryId(v.into()),
                LinkType::DerivedFrom,
                0.7,
            ))
            .unwrap();
        }
        let coned = analyze_active_subgraph(
            &gd.graph,
            &[(ns, 0.85), (na1, 0.8), (na2, 0.8), (nb1, 0.6), (nb2, 0.6)],
            now,
            0.15,
        );
        assert_eq!(
            coned.summary.betti_1, 0,
            "Schematic source-cone must contract 1D diamond homology to beta_1 = 0"
        );
    }

    #[test]
    fn reciprocal_resolution_affective_exclusion_and_one_motif_per_pole_pair() {
        let now = Utc::now();
        let mut g = GraphStore::new();
        let mut headers: HashMap<MemoryId, NodeTopoHeader> = HashMap::new();

        for (id, mt, is_sn, off) in [
            ("a1", MemoryType::Episodic, false, 10),
            ("a2", MemoryType::Semantic, false, 20),
            ("m1", MemoryType::Semantic, false, 5),
            ("m2", MemoryType::Semantic, false, 6),
            ("b1", MemoryType::Semantic, false, 1),
            ("b2", MemoryType::Semantic, false, 2),
            ("b3", MemoryType::Semantic, false, 3),
            ("sn_pole", MemoryType::Episodic, true, 30),
        ] {
            g.add_node(MemoryId(id.into()));
            headers.insert(MemoryId(id.into()), hdr(id, mt, 0.85, is_sn, off));
        }

        // Reciprocal pair between `a1 -> b1` (0.80) and `b1 -> a1` (0.50): must orient `a1 -> b1` only!
        g.add_edge(AssociativeLink::new(
            MemoryId("a1".into()),
            MemoryId("b1".into()),
            LinkType::Semantic,
            0.80,
        ))
        .unwrap();
        g.add_edge(AssociativeLink::new(
            MemoryId("b1".into()),
            MemoryId("a1".into()),
            LinkType::Semantic,
            0.50,
        ))
        .unwrap();

        // `Affective` chord between `a1` and `a2` MUST be ignored by structural projection!
        g.add_edge(AssociativeLink::new(
            MemoryId("a1".into()),
            MemoryId("a2".into()),
            LinkType::Affective,
            0.95,
        ))
        .unwrap();

        // Wire `(a1, a2)` to `b1`, `b2`, `b3`, PLUS non-adjacent mediators `m1`, `m2` pointing to `{b1, b2}`:
        // `(a1, a2)` could form a 1D Diamond with `{b1, b3}` AND a 2D Octahedron with `{m1, m2, b1, b2}`.
        // MSG-011 Guard #2: must emit EXACTLY ONE motif for `(a1, a2)`, preferring `Octahedron2D`!
        for (u, v) in [
            ("a1", "b2"),
            ("a1", "b3"),
            ("a2", "b1"),
            ("a2", "b2"),
            ("a2", "b3"),
            ("a1", "m1"),
            ("a1", "m2"),
            ("a2", "m1"),
            ("a2", "m2"),
            ("m1", "b1"),
            ("m1", "b2"),
            ("m2", "b1"),
            ("m2", "b2"),
            // `sn_pole` is a `session_note`, so `(sn_pole, a1)` must NOT emit a diamond!
            ("sn_pole", "b1"),
            ("sn_pole", "b3"),
        ] {
            g.add_edge(AssociativeLink::new(
                MemoryId(u.into()),
                MemoryId(v.into()),
                LinkType::Semantic,
                0.75,
            ))
            .unwrap();
        }

        let digraph = StructuralDigraph::build(&g, &headers, now, true);
        let cavities = detect_unconed_cavities(&digraph);
        assert_eq!(
            cavities.len(),
            1,
            "must emit exactly 1 motif for (a1, a2) and skip session_note pole: {cavities:?}"
        );
        assert_eq!(cavities[0].kind, CavityKind::Octahedron2D);
        assert_eq!(cavities[0].dim, 2);
        // Newer pole `a2` (`off=20`) -> older pole `a1` (`off=10`).
        assert_eq!(
            cavities[0].chord_poles,
            Some((MemoryId("a2".into()), MemoryId("a1".into())))
        );

        assert_eq!(jaccard_out(&[], &[]), 0.0, "0/0 guard must return 0.0");
    }

    #[test]
    fn waking_active_subgraph_ignores_single_word_semantic_cliques_until_consolidated() {
        let now = Utc::now();
        let mut g = GraphStore::new();
        let a = g.add_node(MemoryId("a".into()));
        let b = g.add_node(MemoryId("b".into()));
        let c = g.add_node(MemoryId("c".into()));

        // 1-word `auto_link_locked` Semantic triangle (`w = 0.45 < 0.50`): excluded from waking simplices.
        for (u, v) in [("a", "b"), ("b", "c"), ("a", "c")] {
            g.add_edge(AssociativeLink::new(
                MemoryId(u.into()),
                MemoryId(v.into()),
                LinkType::Semantic,
                0.45,
            ))
            .unwrap();
        }
        let weak = analyze_active_subgraph(&g.graph, &[(a, 0.9), (b, 0.5), (c, 0.5)], now, 0.15);
        assert_eq!(weak.summary.simplex_counts[2], 0);
        assert!((weak.multipliers[&MemoryId("c".into())] - 1.0).abs() < 1e-6);

        // Once links mature (>= 0.50, e.g. 2-concept overlap `0.60` or LTP-graduated REM spine `0.52`),
        // the triangle forms and boosts sink `c` (`g_topo > 1.0`).
        let mut g2 = GraphStore::new();
        let a2 = g2.add_node(MemoryId("a".into()));
        let b2 = g2.add_node(MemoryId("b".into()));
        let c2 = g2.add_node(MemoryId("c".into()));
        for (u, v) in [("a", "b"), ("b", "c"), ("a", "c")] {
            g2.add_edge(AssociativeLink::new(
                MemoryId(u.into()),
                MemoryId(v.into()),
                LinkType::Semantic,
                0.52,
            ))
            .unwrap();
        }
        let strong =
            analyze_active_subgraph(&g2.graph, &[(a2, 0.9), (b2, 0.5), (c2, 0.5)], now, 0.15);
        assert_eq!(strong.summary.simplex_counts[2], 1);
        assert!(strong.multipliers[&MemoryId("c".into())] > 1.005);
    }
}
