// Integration tests — build-order gates.
//
// Step 1: types serde round-trips
// Step 2: activation values match Python fixtures within 1e-4
// Step 3: SQLite schema init and CRUD (coming)
//
// Fixture generation: `PYTHONPATH=../CerebroCortex/src python3 scripts/gen_activation_fixtures.py`
// using the CerebroCortex venv:
//   `/home/andre/Projects/CerebroCortex/venv/bin/python3 scripts/gen_activation_fixtures.py`

// =============================================================================
// Step 1 — types serde round-trips
// =============================================================================

#[cfg(test)]
mod types_roundtrip {
    use cerebro::types::*;

    #[test]
    fn memory_type_all_variants() {
        let variants = [
            MemoryType::Episodic,
            MemoryType::Semantic,
            MemoryType::Procedural,
            MemoryType::Affective,
            MemoryType::Prospective,
            MemoryType::Schematic,
        ];
        for v in variants {
            let json = serde_json::to_string(&v).unwrap();
            let back: MemoryType = serde_json::from_str(&json).unwrap();
            assert_eq!(back, v, "failed round-trip for {v:?}");
        }
    }

    #[test]
    fn visibility_scope_shared_only_is_the_narrowest() {
        let fed = VisibilityScope::shared_only();
        let (sql, params) = fed.sql_filter();
        assert_eq!(sql, "visibility='shared'");
        assert!(params.is_empty());
        let owner = AgentId("APEX".into());
        assert!(fed.can_access(Visibility::Shared, None));
        assert!(
            !fed.can_access(Visibility::Private, Some(&owner)),
            "private never matches"
        );
        assert!(
            !fed.can_access(Visibility::Thread, None),
            "thread never matches"
        );
        // Sanity: global stays the unrestricted admin view, agent scope unchanged.
        assert_eq!(VisibilityScope::global().sql_filter().0, "1=1");
        assert!(
            VisibilityScope::for_agent(owner.clone()).can_access(Visibility::Private, Some(&owner))
        );
    }

    #[test]
    fn link_type_all_variants_with_weights() {
        let cases = [
            (LinkType::Causal, 0.9),
            (LinkType::Semantic, 0.8),
            (LinkType::Supports, 0.8),
            (LinkType::PartOf, 0.8),
            (LinkType::Contextual, 0.7),
            (LinkType::DerivedFrom, 0.7),
            (LinkType::Temporal, 0.6),
            (LinkType::Affective, 0.5),
            (LinkType::Contradicts, 0.3),
        ];
        for (lt, expected_w) in cases {
            let json = serde_json::to_string(&lt).unwrap();
            let back: LinkType = serde_json::from_str(&json).unwrap();
            assert_eq!(back, lt);
            let w = back.activation_weight();
            assert!(
                (w - expected_w).abs() < f32::EPSILON,
                "{lt:?}: got {w}, expected {expected_w}"
            );
        }
    }

    #[test]
    fn memory_layer_serde() {
        for v in [
            MemoryLayer::Sensory,
            MemoryLayer::Working,
            MemoryLayer::LongTerm,
            MemoryLayer::Cortex,
        ] {
            let back: MemoryLayer =
                serde_json::from_str(&serde_json::to_string(&v).unwrap()).unwrap();
            assert_eq!(back, v);
        }
    }

    #[test]
    fn visibility_scope_global_sql() {
        let scope = VisibilityScope::global();
        let (sql, params) = scope.sql_filter();
        assert_eq!(sql, "1=1");
        assert!(params.is_empty());
    }

    #[test]
    fn visibility_scope_agent_sql() {
        let scope = VisibilityScope::for_agent(AgentId("test-agent".into()));
        let (sql, params) = scope.sql_filter();
        assert!(sql.contains("visibility='shared'"));
        assert!(sql.contains("agent_id=?"));
        assert_eq!(params[0], "test-agent");
    }

    #[test]
    fn memory_node_new_defaults() {
        use cerebro::models::MemoryNode;
        let node = MemoryNode::new("hello world", cerebro::types::MemoryType::Semantic);
        assert_eq!(node.content, "hello world");
        assert_eq!(node.memory_type, cerebro::types::MemoryType::Semantic);
        assert_eq!(node.visibility, cerebro::types::Visibility::Shared);
        assert_eq!(node.access_count, 0);
        assert_eq!(node.access_times.len(), 1); // created_at added as first access
        assert!(!node.id.0.is_empty());
    }
}

// =============================================================================
// Step 2 — activation math vs Python fixtures (tolerance: 1e-4)
// =============================================================================

#[cfg(test)]
mod activation_fixtures {
    use cerebro::activation::{
        base_level_activation, recall_probability, retrievability, update_difficulty_on_recall,
        update_stability_on_lapse, update_stability_on_recall,
    };
    use chrono::{DateTime, Duration, TimeZone, Utc};

    // Fixed reference time matching the fixture generator: 2025-01-01T12:00:00Z
    fn now_fixed() -> DateTime<Utc> {
        Utc.timestamp_opt(1_735_732_800, 0).unwrap()
    }

    // -----------------------------------------------------------------------
    // Fixture loading helpers
    // -----------------------------------------------------------------------

    const FIXTURE_PATH: &str = "tests/fixtures/activation.json";
    const TOL: f32 = 1e-4;

    fn load_fixtures() -> serde_json::Value {
        let path = std::path::Path::new(FIXTURE_PATH);
        if !path.exists() {
            panic!(
                "Fixture file not found: {FIXTURE_PATH}\n\
                 Run: /home/andre/Projects/CerebroCortex/venv/bin/python3 \
                 scripts/gen_activation_fixtures.py"
            );
        }
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    // -----------------------------------------------------------------------
    // ACT-R fixtures
    // -----------------------------------------------------------------------

    #[test]
    fn actr_all_fixture_cases() {
        let fixtures = load_fixtures();
        let now = now_fixed();

        for (i, case) in fixtures["actr"].as_array().unwrap().iter().enumerate() {
            let times_ago: Vec<i64> =
                serde_json::from_value(case["access_times_ago_secs"].clone()).unwrap();
            let decay = case["decay"].as_f64().unwrap() as f32;
            let expected = case["actr"].as_f64().unwrap() as f32;

            let times: Vec<DateTime<Utc>> = times_ago
                .iter()
                .map(|&s| now - Duration::seconds(s))
                .collect();

            let got = base_level_activation(&times, now, decay);
            assert!(
                (got - expected).abs() < TOL,
                "ACT-R case {i}: got {got}, expected {expected} (diff {})",
                (got - expected).abs()
            );
        }
    }

    // -----------------------------------------------------------------------
    // FSRS retrievability fixtures
    // -----------------------------------------------------------------------

    #[test]
    fn fsrs_retrievability_all_fixture_cases() {
        let fixtures = load_fixtures();

        for (i, case) in fixtures["fsrs_retrievability"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let elapsed = case["elapsed_days"].as_f64().unwrap() as f32;
            let stability = case["stability"].as_f64().unwrap() as f32;
            let expected = case["retrievability"].as_f64().unwrap() as f32;

            let got = retrievability(elapsed, stability);
            assert!(
                (got - expected).abs() < TOL,
                "FSRS retrievability case {i}: got {got}, expected {expected}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // FSRS update_stability_on_recall fixtures
    // -----------------------------------------------------------------------

    #[test]
    fn fsrs_update_recall_all_fixture_cases() {
        let fixtures = load_fixtures();

        for (i, case) in fixtures["fsrs_update_recall"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let s = case["stability"].as_f64().unwrap() as f32;
            let d = case["difficulty"].as_f64().unwrap() as f32;
            let r = case["retrievability"].as_f64().unwrap() as f32;
            let exp = case["new_stability"].as_f64().unwrap() as f32;

            let got = update_stability_on_recall(s, d, r);
            assert!(
                (got - exp).abs() < TOL,
                "update_stability_on_recall case {i}: s={s} d={d} r={r} → got {got}, expected {exp}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // FSRS update_stability_on_lapse fixtures
    // -----------------------------------------------------------------------

    #[test]
    fn fsrs_update_lapse_all_fixture_cases() {
        let fixtures = load_fixtures();

        for (i, case) in fixtures["fsrs_update_lapse"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let s = case["stability"].as_f64().unwrap() as f32;
            let d = case["difficulty"].as_f64().unwrap() as f32;
            let exp = case["new_stability"].as_f64().unwrap() as f32;

            let got = update_stability_on_lapse(s, d);
            assert!(
                (got - exp).abs() < TOL,
                "update_stability_on_lapse case {i}: s={s} d={d} → got {got}, expected {exp}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // FSRS update_difficulty_on_recall fixtures
    // -----------------------------------------------------------------------

    #[test]
    fn fsrs_update_difficulty_all_fixture_cases() {
        let fixtures = load_fixtures();

        for (i, case) in fixtures["fsrs_update_difficulty"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let d = case["difficulty"].as_f64().unwrap() as f32;
            let r = case["retrievability"].as_f64().unwrap() as f32;
            let exp = case["new_difficulty"].as_f64().unwrap() as f32;

            let got = update_difficulty_on_recall(d, r);
            assert!(
                (got - exp).abs() < TOL,
                "update_difficulty case {i}: d={d} r={r} → got {got}, expected {exp}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // recall_probability (sigmoid) fixtures
    // -----------------------------------------------------------------------

    #[test]
    fn recall_probability_all_fixture_cases() {
        let fixtures = load_fixtures();

        for (i, case) in fixtures["recall_probability"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let act = case["activation"].as_f64().unwrap() as f32;
            let tau = case["threshold"].as_f64().unwrap() as f32;
            let noise = case["noise"].as_f64().unwrap() as f32;
            let exp = case["probability"].as_f64().unwrap() as f32;

            let got = recall_probability(act, tau, noise);
            assert!(
                (got - exp).abs() < TOL,
                "recall_probability case {i}: act={act} tau={tau} noise={noise} → got {got}, expected {exp}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Link decay fixtures
    // -----------------------------------------------------------------------

    #[test]
    fn link_decay_all_fixture_cases() {
        use cerebro::models::AssociativeLink;
        use cerebro::types::{LinkType, MemoryId};

        let fixtures = load_fixtures();
        let now = Utc::now();

        for (i, case) in fixtures["link_decay"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let w = case["stored_weight"].as_f64().unwrap() as f32;
            let age_days = case["age_days"].as_f64().unwrap() as f32;
            let halflife = case["halflife_days"].as_f64().unwrap() as f32;
            let exp = case["effective_weight"].as_f64().unwrap() as f32;

            let mut link = AssociativeLink::new(
                MemoryId("a".into()),
                MemoryId("b".into()),
                LinkType::Semantic,
                w,
            );
            // Set last_traversed to age_days ago
            if age_days > 0.0 {
                link.last_traversed = Some(now - Duration::seconds((age_days * 86400.0) as i64));
            } else {
                link.last_traversed = Some(now);
            }

            let got = link.effective_weight(now, halflife);
            assert!(
                (got - exp).abs() < TOL,
                "link_decay case {i}: w={w} age={age_days}d H={halflife}d → got {got}, expected {exp}"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Spreading activation fixtures (C-RS-001) — full-pipeline parity with the
    // real Python spreading_activation() over fixed graphs. Covers seed
    // weighting, undirected BFS, per-hop decay, link-type weights, sublinear
    // accumulation, and [0,1] normalisation.
    // -----------------------------------------------------------------------

    #[test]
    fn spreading_all_fixture_cases() {
        use cerebro::activation::spread;
        use cerebro::models::AssociativeLink;
        use cerebro::storage::graph::GraphStore;
        use cerebro::types::{LinkType, MemoryId};

        fn link_type(s: &str) -> LinkType {
            match s {
                "temporal" => LinkType::Temporal,
                "causal" => LinkType::Causal,
                "semantic" => LinkType::Semantic,
                "affective" => LinkType::Affective,
                "contextual" => LinkType::Contextual,
                "contradicts" => LinkType::Contradicts,
                "supports" => LinkType::Supports,
                "derived_from" => LinkType::DerivedFrom,
                "part_of" => LinkType::PartOf,
                other => panic!("unknown link_type {other}"),
            }
        }

        let fixtures = load_fixtures();
        let cases = fixtures["spreading"].as_array().unwrap();
        assert!(
            !cases.is_empty(),
            "no spreading fixtures — regenerate fixtures"
        );

        for case in cases {
            let name = case["name"].as_str().unwrap();

            // Rebuild the identical graph.
            let mut store = GraphStore::new();
            for n in case["nodes"].as_array().unwrap() {
                store.add_node(MemoryId(n.as_str().unwrap().to_string()));
            }
            for l in case["links"].as_array().unwrap() {
                let link = AssociativeLink::new(
                    MemoryId(l["source"].as_str().unwrap().to_string()),
                    MemoryId(l["target"].as_str().unwrap().to_string()),
                    link_type(l["link_type"].as_str().unwrap()),
                    l["weight"].as_f64().unwrap() as f32,
                );
                store.add_edge(link).unwrap();
            }

            // Seeds (id, weight) → (NodeIndex, weight). All nodes visible.
            let seeds: Vec<_> = case["seeds"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| {
                    let id = MemoryId(s["id"].as_str().unwrap().to_string());
                    let idx = *store.index.get(&id).unwrap();
                    (idx, s["weight"].as_f64().unwrap() as f32)
                })
                .collect();
            let visible: std::collections::HashMap<_, _> =
                store.index.values().map(|&idx| (idx, true)).collect();

            let activated = spread(&store.graph, &seeds, &visible);

            // Map NodeIndex → id, compare against expected per-node.
            let got: std::collections::HashMap<String, f32> = activated
                .iter()
                .map(|(&idx, &score)| (store.graph[idx].0.clone(), score))
                .collect();

            let expected = case["expected"].as_object().unwrap();

            // Same node set (no extra/missing activated nodes).
            assert_eq!(
                got.len(),
                expected.len(),
                "spreading '{name}': node count differs — got {:?}, expected {:?}",
                got.keys().collect::<Vec<_>>(),
                expected.keys().collect::<Vec<_>>()
            );

            for (id, exp_v) in expected {
                let exp = exp_v.as_f64().unwrap() as f32;
                let g = *got.get(id).unwrap_or_else(|| {
                    panic!("spreading '{name}': node {id} missing from result {got:?}")
                });
                assert!(
                    (g - exp).abs() < TOL,
                    "spreading '{name}' node {id}: got {g}, expected {exp} (diff {})",
                    (g - exp).abs()
                );
            }
        }
    }
}

// =============================================================================
// Step 3 — SQLite storage (basic)
// =============================================================================

#[cfg(test)]
mod storage_basic {
    use cerebro::{
        config::Config,
        models::{AssociativeLink, MemoryNode},
        storage::{ListFilter, StorageCoordinator},
        types::{AgentId, LinkType, MemoryType, Visibility, VisibilityScope},
    };
    use tempfile::TempDir;

    async fn make_store() -> (StorageCoordinator, TempDir) {
        let dir = TempDir::new().unwrap();
        let config = Config {
            db_path: dir.path().join("test.db"),
            anthropic_key: None,
            // Empty string skips fastembed model download in tests.
            // Vector search falls back to FTS5 in this configuration.
            embed_model: "".into(),
        };
        let store = StorageCoordinator::new(&config).await.unwrap();
        (store, dir)
    }

    #[tokio::test]
    async fn schema_creates_without_error() {
        let (_store, _dir) = make_store().await;
    }

    #[tokio::test]
    async fn schema_is_idempotent() {
        let dir = TempDir::new().unwrap();
        let config = Config {
            db_path: dir.path().join("test.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        StorageCoordinator::new(&config).await.unwrap();
        StorageCoordinator::new(&config).await.unwrap();
    }

    #[tokio::test]
    async fn insert_and_get_memory_global_scope() {
        let (store, _dir) = make_store().await;
        let node = MemoryNode::new("hello world", MemoryType::Semantic);
        let id = node.id.clone();
        store.sqlite.insert_memory(&node).await.unwrap();

        let got = store
            .sqlite
            .get_memory(&id, &VisibilityScope::global())
            .await
            .unwrap();
        let got = got.expect("should find the inserted memory");
        assert_eq!(got.id, id);
        assert_eq!(got.content, "hello world");
        assert_eq!(got.memory_type, MemoryType::Semantic);
        assert_eq!(got.visibility, Visibility::Shared);
    }

    #[tokio::test]
    async fn destructive_ops_are_scope_enforced() {
        // CB-018: a scoped caller can only destroy/restore what it can see.
        let (mut store, _dir) = make_store().await;
        let mut node = MemoryNode::new("alice's private plan", MemoryType::Semantic);
        node.visibility = Visibility::Private;
        node.agent_id = Some(AgentId("alice".into()));
        node.thread_id = Some("thread-x".into());
        let id = node.id.clone();
        store.sqlite.insert_memory(&node).await.unwrap();
        store.graph.add_node(id.clone());
        let alice = VisibilityScope::for_agent(AgentId("alice".into()));
        let bob = VisibilityScope::for_agent(AgentId("bob".into()));

        // Bob can't delete what he can't see — and the coordinator must NOT
        // evict the graph node on a denied delete.
        assert!(!store.delete_memory(&id, &bob).await.unwrap());
        assert!(
            store.graph.index.contains_key(&id),
            "denied delete must not evict the graph node"
        );
        assert!(store
            .sqlite
            .get_memory(&id, &alice)
            .await
            .unwrap()
            .is_some());

        // Bob can't purge it either — the row survives.
        assert!(!store.sqlite.purge_memory(&id, &bob).await.unwrap());
        assert!(store
            .sqlite
            .get_memory(&id, &alice)
            .await
            .unwrap()
            .is_some());

        // Bulk delete under bob skips it; under alice it lands.
        assert_eq!(
            store
                .bulk_delete(std::slice::from_ref(&id), &bob)
                .await
                .unwrap(),
            0
        );
        assert_eq!(
            store
                .bulk_delete(std::slice::from_ref(&id), &alice)
                .await
                .unwrap(),
            1
        );

        // Bob can't resurrect alice's deleted memory; alice can.
        assert!(!store.sqlite.restore_memory(&id, &bob).await.unwrap());
        assert!(store.sqlite.restore_memory(&id, &alice).await.unwrap());

        // Scoped prune_thread (`C-06` + `H-11`): bob's own shared row in the thread
        // is pruned + evicted from petgraph, while alice's private/shared rows AND
        // ownerless commons rows survive bob's scoped prune.
        let mut bob_shared = MemoryNode::new("bob shared thread note", MemoryType::Semantic);
        bob_shared.agent_id = Some(AgentId("bob".into()));
        bob_shared.thread_id = Some("thread-x".into());
        let bob_shared_id = bob_shared.id.clone();
        store.sqlite.insert_memory(&bob_shared).await.unwrap();
        store.graph.add_node(bob_shared_id.clone());

        let mut commons = MemoryNode::new("commons thread note", MemoryType::Semantic);
        commons.thread_id = Some("thread-x".into());
        let commons_id = commons.id.clone();
        store.sqlite.insert_memory(&commons).await.unwrap();
        store.graph.add_node(commons_id.clone());

        assert_eq!(store.prune_thread("thread-x", &bob).await.unwrap(), 1);
        assert!(
            !store.graph.index.contains_key(&bob_shared_id),
            "coordinator prune_thread must evict pruned node from petgraph"
        );
        assert!(
            store
                .sqlite
                .get_memory(&commons_id, &VisibilityScope::global())
                .await
                .unwrap()
                .is_some(),
            "ownerless commons row survives bob's scoped thread prune"
        );
        assert!(
            store
                .sqlite
                .get_memory(&id, &alice)
                .await
                .unwrap()
                .is_some(),
            "another agent's private memory survives a scoped thread prune"
        );

        // Scoped tag surgery: bob's rename doesn't touch alice's private tags.
        let mut tagged = MemoryNode::new("alice's tagged secret", MemoryType::Semantic);
        tagged.visibility = Visibility::Private;
        tagged.agent_id = Some(AgentId("alice".into()));
        tagged.tags = vec!["ritual".into()];
        store.sqlite.insert_memory(&tagged).await.unwrap();
        assert_eq!(
            store
                .sqlite
                .rename_tag_everywhere("ritual", "habit", &bob)
                .await
                .unwrap(),
            0
        );
        assert_eq!(
            store
                .sqlite
                .delete_tag_everywhere("ritual", &bob)
                .await
                .unwrap(),
            0
        );
        assert_eq!(
            store
                .sqlite
                .rename_tag_everywhere("ritual", "habit", &alice)
                .await
                .unwrap(),
            1
        );
    }

    #[tokio::test]
    async fn share_memory_requires_ownership() {
        // CB-018: only the owner (or admin/global) may re-scope a memory —
        // before this, one call could seize any agent's memory by id.
        let (store, _dir) = make_store().await;
        let mut node = MemoryNode::new("alice's discovery", MemoryType::Semantic);
        node.visibility = Visibility::Private;
        node.agent_id = Some(AgentId("alice".into()));
        let id = node.id.clone();
        store.sqlite.insert_memory(&node).await.unwrap();
        let alice = VisibilityScope::for_agent(AgentId("alice".into()));
        let bob = VisibilityScope::for_agent(AgentId("bob".into()));

        // Bob can't even see it → honest not-found (false), not an error.
        assert!(!store
            .sqlite
            .share_memory(&id, Some("bob"), &bob)
            .await
            .unwrap());

        // Alice shares her own memory to the commons (`C-07`: authorship is preserved!).
        assert!(store.sqlite.share_memory(&id, None, &alice).await.unwrap());

        // Now bob CAN see it (shared) — but seizing it is refused LOUDLY.
        let err = store
            .sqlite
            .share_memory(&id, Some("bob"), &bob)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("not owned by bob"), "got: {err}");

        // Alice retains authorship (`agent_id = Some("alice")`) and CAN re-privatize her own note (`C-07`).
        assert!(store
            .sqlite
            .share_memory(&id, Some("alice"), &alice)
            .await
            .unwrap());

        // An ownerless commons memory (`agent_id: None`) cannot be seized by Alice or Bob;
        // only the admin (`global()` scope) may assign ownership.
        let commons = MemoryNode::new("ownerless commons wisdom", MemoryType::Semantic);
        let cid = commons.id.clone();
        store.sqlite.insert_memory(&commons).await.unwrap();
        assert!(store
            .sqlite
            .share_memory(&cid, Some("alice"), &alice)
            .await
            .is_err());
        assert!(store
            .sqlite
            .share_memory(&cid, Some("alice"), &VisibilityScope::global())
            .await
            .unwrap());
    }

    #[tokio::test]
    async fn remember_auto_links_by_shared_topical_tags_not_bookkeeping() {
        // Python remember() step 5, restored: a new memory sharing a TOPICAL
        // tag with an existing one gets a semantic encoding link (weight
        // 0.3 + 0.1·overlap) and becomes spreading-reachable immediately.
        // Bookkeeping tags (session_note, …) never count toward overlap.
        use cerebro::CerebroCortex;
        let dir = TempDir::new().unwrap();
        let config = Config {
            db_path: dir.path().join("test.db"),
            anthropic_key: None,
            embed_model: "".into(), // the pass is symbolic — no vectors needed
        };
        let brain = CerebroCortex::new(config).await.unwrap();
        let a = brain
            .remember(
                "slint scissor pass clips the face view to its window rect",
                None,
                Some(vec!["slint".into(), "session_note".into()]),
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        let b = brain
            .remember(
                "quaternion gimbal rig calibration for the studio camera crane",
                None,
                Some(vec!["slint".into(), "session_note".into()]),
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();

        let links = brain
            .storage
            .read()
            .await
            .sqlite
            .list_links_from(&b.id)
            .await
            .unwrap();
        let to_a: Vec<_> = links.iter().filter(|l| l.target_id == a.id).collect();
        assert!(
            to_a.iter().any(|l| {
                l.link_type == cerebro::types::LinkType::Semantic && (l.weight - 0.4).abs() < 1e-6
            }),
            "one shared topical tag must create a semantic link at 0.3 + 0.1·1 = 0.4: {to_a:?}"
        );
        // Reachability is the point: both ends now sit in the live graph
        // with an edge between them.
        assert!(
            brain
                .storage
                .read()
                .await
                .graph
                .neighbors(&b.id)
                .iter()
                .any(|n| **n == a.id),
            "auto-link must mirror into the spreading graph immediately"
        );
        assert!(brain
            .storage
            .read()
            .await
            .sqlite
            .has_any_live_link(&a.id)
            .await
            .unwrap());
    }

    #[tokio::test]
    async fn recall_stamps_walked_links() {
        // The colony's 4/4 field finding (2026-07-28): never_traversed_links_pct
        // read exactly 100.0 on every node because the write half was never
        // wired — spreading consumed last_traversed but nothing ever set it.
        // A recall whose spread walks a link must stamp it.
        use cerebro::CerebroCortex;
        let dir = TempDir::new().unwrap();
        let config = Config {
            db_path: dir.path().join("test.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let brain = CerebroCortex::new(config).await.unwrap();
        brain
            .remember(
                "thermal sensor calibration drift on the mlx lens assembly",
                None,
                Some(vec!["sensors".into()]),
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        brain
            .remember(
                "bme688 air quality baseline needs a burn-in period",
                None,
                Some(vec!["sensors".into()]),
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();

        let before = brain
            .storage
            .read()
            .await
            .sqlite
            .memory_health(&VisibilityScope::global())
            .await
            .unwrap();
        assert_eq!(
            before["graph"]["never_traversed_links_pct"], 100.0,
            "auto-link creates links untraversed: {}",
            before["graph"]
        );

        // FTS5 recall seeds on one memory; spreading walks the shared-tag link.
        let hits = brain
            .recall("thermal calibration mlx", 5, VisibilityScope::global())
            .await
            .unwrap();
        assert!(!hits.is_empty(), "recall must find the seed");

        let after = brain
            .storage
            .read()
            .await
            .sqlite
            .memory_health(&VisibilityScope::global())
            .await
            .unwrap();
        let pct = after["graph"]["never_traversed_links_pct"]
            .as_f64()
            .unwrap();
        assert!(
            pct < 100.0,
            "a walked link must be stamped — the metric has to move: {}",
            after["graph"]
        );
    }

    // U2 (the Thought lens): recall_traced returns the same act as recall —
    // plus its anatomy. Seeds carry search similarities, events narrate the
    // spread walks in hop order with valid endpoints, activated covers every
    // event target, and the trace does not perturb the results themselves.
    #[tokio::test]
    async fn recall_traced_narrates_the_spread() {
        use cerebro::CerebroCortex;
        let dir = TempDir::new().unwrap();
        let config = Config {
            db_path: dir.path().join("test.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let brain = CerebroCortex::new(config).await.unwrap();
        let a = brain
            .remember(
                "the flux capacitor hums at exactly eighty-eight megahertz",
                None,
                Some(vec!["lab".into()]),
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        let b = brain
            .remember(
                "temporal displacement coil draws too much from the lab supply",
                None,
                Some(vec!["lab".into()]),
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();

        let (results, trace) = brain
            .recall_traced("flux capacitor megahertz", 5, VisibilityScope::global())
            .await
            .unwrap();

        assert!(!results.is_empty(), "traced recall must still recall");
        assert!(results.iter().any(|(n, _)| n.id == a.id));

        assert!(!trace.seeds.is_empty(), "seeds carry the search hits");
        assert!(trace
            .seeds
            .iter()
            .any(|(id, sim)| *id == a.id && *sim > 0.0));

        assert!(
            !trace.events.is_empty(),
            "the shared-tag auto-link must produce at least one walk event"
        );
        let known = |id: &cerebro::types::MemoryId| *id == a.id || *id == b.id;
        let mut last_hop = 0;
        for e in &trace.events {
            assert!(e.hop >= 1, "seeds are hop 0; walks start at 1");
            assert!(e.hop >= last_hop, "events fire in hop order");
            last_hop = e.hop;
            assert!(
                known(&e.source) && known(&e.target),
                "event endpoints must be real memory ids"
            );
            assert!(e.amount > 0.0);
            assert!(
                trace.activated.iter().any(|(id, _)| *id == e.target),
                "every walk target appears in the activation map"
            );
        }

        // An unmatched query yields an empty act AND an empty trace.
        let (none, empty) = brain
            .recall_traced("zzz qqq xxx unmatched", 5, VisibilityScope::global())
            .await
            .unwrap();
        assert!(none.is_empty());
        assert!(empty.seeds.is_empty() && empty.events.is_empty() && empty.activated.is_empty());
    }

    #[tokio::test]
    async fn remember_exact_duplicate_reinforces_not_duplicates() {
        // Thalamus gate 2 (the Python dedup step the port dropped — the
        // "install prewarm" fossil): identical content in the SAME owner
        // space returns the existing node reinforced; a different space keeps
        // its own copy; messages are always stored.
        use cerebro::CerebroCortex;
        let dir = TempDir::new().unwrap();
        let config = Config {
            db_path: dir.path().join("test.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let brain = CerebroCortex::new(config).await.unwrap();

        let body = "ApexOS-RS install prewarm sentinel body for the dedup gate";
        let first = brain
            .remember(body, None, None, None, VisibilityScope::global())
            .await
            .unwrap();
        let again = brain
            .remember(body, None, None, None, VisibilityScope::global())
            .await
            .unwrap();
        assert_eq!(
            again.id, first.id,
            "same space + same body = the same memory"
        );
        assert!(
            again.access_count > first.access_count,
            "the re-encounter reinforces: {} vs {}",
            again.access_count,
            first.access_count
        );

        // A different owner space is a different memory (provenance stays).
        let alice = VisibilityScope::for_agent(AgentId("alice".into()));
        let scoped = brain.remember(body, None, None, None, alice).await.unwrap();
        assert_ne!(
            scoped.id, first.id,
            "another agent's identical note is its own"
        );

        // Messages are exempt — a repeated "ping, still there?" is two events.
        let m1 = brain
            .remember(
                "ping — you still there, BOB?",
                None,
                Some(vec!["message".into(), "to:BOB".into()]),
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        let m2 = brain
            .remember(
                "ping — you still there, BOB?",
                None,
                Some(vec!["message".into(), "to:BOB".into()]),
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        assert_ne!(m1.id, m2.id, "messages are always stored");
    }

    #[tokio::test]
    async fn auto_link_retrofit_links_a_linkless_memory() {
        // The `cerebro autolink` path: a pre-existing link-less memory gets
        // its encoding links after the fact.
        use cerebro::CerebroCortex;
        let dir = TempDir::new().unwrap();
        let config = Config {
            db_path: dir.path().join("test.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let brain = CerebroCortex::new(config).await.unwrap();
        let a = brain
            .remember(
                "occipital politeness bucket honors the crawl delay",
                None,
                Some(vec!["occipital".into()]),
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();

        // Strand a second memory the pre-fix way: direct insert, no links.
        let mut b = cerebro::models::MemoryNode::new(
            "occipital robots cache keyed by origin with a ttl",
            cerebro::types::MemoryType::Semantic,
        );
        b.tags = vec!["occipital".into()];
        brain
            .storage
            .read()
            .await
            .sqlite
            .insert_memory(&b)
            .await
            .unwrap();
        let linkless = brain
            .storage
            .read()
            .await
            .sqlite
            .list_linkless_memory_ids(100)
            .await
            .unwrap();
        assert!(linkless.contains(&b.id), "b starts link-less");

        let created = brain.auto_link(&b).await.unwrap();
        assert!(created >= 1, "retrofit must create at least the tag link");
        assert!(brain
            .storage
            .read()
            .await
            .sqlite
            .has_any_live_link(&b.id)
            .await
            .unwrap());
        let after = brain
            .storage
            .read()
            .await
            .sqlite
            .list_linkless_memory_ids(100)
            .await
            .unwrap();
        assert!(!after.contains(&b.id), "b leaves the worklist");
        // a's links list gained nothing (direction: b → a), but connectivity
        // is direction-blind — reachable either way.
        assert!(brain
            .storage
            .read()
            .await
            .sqlite
            .list_links_from(&b.id)
            .await
            .unwrap()
            .iter()
            .any(|l| l.target_id == a.id));
    }

    #[tokio::test]
    async fn backfill_without_embedder_errors_honestly() {
        // The backfill exists to CREATE vectors; silently scanning rows with
        // no embedder loaded would report success while doing nothing.
        use cerebro::CerebroCortex;
        let dir = TempDir::new().unwrap();
        let config = Config {
            db_path: dir.path().join("test.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let brain = CerebroCortex::new(config).await.unwrap();
        brain
            .remember(
                "vectorless row",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        let err = brain.backfill_embeddings(100).await.unwrap_err();
        assert!(
            err.to_string().contains("embedder"),
            "error names the missing embedder: {err}"
        );
    }

    #[tokio::test]
    async fn remember_lands_in_graph_even_without_a_vector() {
        // CB-007/CB-009: the embed runs lock-free before the write guard and a
        // missing/failed embedding is non-fatal — the memory must still land in
        // sqlite AND the in-memory graph (spreading activation reachability),
        // and recall must find it through the FTS5 path (search_seeded(None)).
        use cerebro::CerebroCortex;
        let dir = TempDir::new().unwrap();
        let config = Config {
            db_path: dir.path().join("test.db"),
            anthropic_key: None,
            embed_model: "".into(), // no embedder → embed_lockfree yields None
        };
        let brain = CerebroCortex::new(config).await.unwrap();
        let node = brain
            .remember(
                "the mesh relay token rotates monthly",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();

        // In the graph (CB-009's observable): reachable by spreading activation.
        assert!(
            brain
                .storage
                .read()
                .await
                .graph
                .index
                .contains_key(&node.id),
            "memory must be a graph node immediately, not only after restart"
        );

        // Recall finds it via FTS5 despite no vector existing.
        let hits = brain
            .recall("mesh relay token", 5, VisibilityScope::global())
            .await
            .unwrap();
        assert!(
            hits.iter().any(|(n, _)| n.id == node.id),
            "FTS5 recall must find the vector-less memory"
        );
    }

    #[tokio::test]
    async fn search_seeded_none_matches_plain_search() {
        // CB-019 compat: with no query vector, search_seeded must behave exactly
        // like search on the FTS5 path.
        let (store, _dir) = make_store().await;
        let node = MemoryNode::new("the quick brown fox jumps", MemoryType::Semantic);
        store.sqlite.insert_memory(&node).await.unwrap();

        let scope = VisibilityScope::global();
        let (scope_sql, scope_params) = scope.sql_filter();
        let plain = store
            .vector
            .search("fox", 10, scope_sql, &scope_params)
            .await
            .unwrap();
        let seeded = store
            .vector
            .search_seeded("fox", 10, scope_sql, &scope_params, None)
            .await
            .unwrap();
        assert_eq!(plain, seeded);
        assert!(!seeded.is_empty());
    }

    #[tokio::test]
    async fn retention_sweep_bounds_the_three_lifecycle_tables() {
        use cerebro::engines::dream::DreamReport;
        let (store, _dir) = make_store().await;

        // A memory with 15 version snapshots (newest = note "v14").
        let node = MemoryNode::new("retained", MemoryType::Semantic);
        let mid = node.id.clone();
        store.sqlite.insert_memory(&node).await.unwrap();
        for i in 0..15 {
            store
                .sqlite
                .log_memory_version(&node, Some("test"), Some(&format!("v{i}")))
                .await
                .unwrap();
        }

        // 12 dream reports; started_at = now - duration, so duration 0 is newest.
        for i in 0..12 {
            let report = DreamReport {
                agent_id: Some("APEX".into()),
                episodes_consolidated: 0,
                total_llm_calls: 0,
                total_duration_secs: (11 - i) as f64 * 60.0, // r11 → duration 0 = newest
                success: true,
                phases: vec![],
            };
            store
                .sqlite
                .save_dream_report(&format!("r{i}"), Some("APEX"), &report)
                .await
                .unwrap();
        }

        // 30 audit rows.
        for i in 0..30 {
            store
                .sqlite
                .log_audit_event(Some("APEX"), "remember", None, Some(&format!("a{i}")))
                .await
                .unwrap();
        }

        // Sweep versions + reports (audit cap 0 = untouched this pass).
        let (v, r, a) = store.sqlite.retention_sweep(5, 4, 0).await.unwrap();
        assert_eq!((v, r, a), (10, 8, 0));

        // The NEWEST 5 versions survive.
        let versions = store
            .sqlite
            .get_memory_versions_raw(&mid.0, 100)
            .await
            .unwrap();
        assert_eq!(versions.len(), 5);
        let notes: Vec<String> = versions
            .iter()
            .map(|v| v["change_note"].as_str().unwrap().to_string())
            .collect();
        assert!(
            notes.contains(&"v14".to_string()) && !notes.contains(&"v9".to_string()),
            "newest versions must survive, got {notes:?}"
        );

        // The newest dream report survives and is still the latest.
        let last = store.sqlite.get_last_dream_report().await.unwrap().unwrap();
        assert_eq!(last["id"].as_str(), Some("r11"));

        // Audit untouched so far: 30 rows + 1 sweep marker = 31, marker newest.
        let audit = store
            .sqlite
            .query_audit(100, None, None, None)
            .await
            .unwrap();
        assert_eq!(audit.len(), 31);
        assert_eq!(audit[0]["action"].as_str(), Some("retention_sweep"));
        assert!(audit[0]["details"]
            .as_str()
            .unwrap()
            .contains("10 old memory version(s)"));

        // Second sweep bounds the audit log; the sweep audits itself, so the
        // survivor set is cap + 1 marker, marker first.
        let (v2, r2, a2) = store.sqlite.retention_sweep(5, 4, 10).await.unwrap();
        assert_eq!((v2, r2), (0, 0), "versions/reports already within caps");
        assert_eq!(a2, 21);
        let audit = store
            .sqlite
            .query_audit(100, None, None, None)
            .await
            .unwrap();
        assert_eq!(audit.len(), 11);
        assert_eq!(audit[0]["action"].as_str(), Some("retention_sweep"));
    }

    #[tokio::test]
    async fn get_memory_returns_none_for_missing_id() {
        let (store, _dir) = make_store().await;
        use cerebro::types::MemoryId;
        let result = store
            .sqlite
            .get_memory(
                &MemoryId("does-not-exist".into()),
                &VisibilityScope::global(),
            )
            .await
            .unwrap();
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn scope_filters_private_memories() {
        let (store, _dir) = make_store().await;

        // Private memory owned by agent-a
        let mut node = MemoryNode::new("agent-a secret", MemoryType::Semantic);
        node.visibility = Visibility::Private;
        node.agent_id = Some(AgentId("agent-a".into()));
        let id = node.id.clone();
        store.sqlite.insert_memory(&node).await.unwrap();

        // agent-a can see it
        let scope_a = VisibilityScope::for_agent(AgentId("agent-a".into()));
        assert!(
            store
                .sqlite
                .get_memory(&id, &scope_a)
                .await
                .unwrap()
                .is_some(),
            "agent-a should see its own private memory"
        );

        // agent-b cannot see it
        let scope_b = VisibilityScope::for_agent(AgentId("agent-b".into()));
        assert!(
            store
                .sqlite
                .get_memory(&id, &scope_b)
                .await
                .unwrap()
                .is_none(),
            "agent-b must not see agent-a's private memory"
        );

        // global scope sees everything
        assert!(
            store
                .sqlite
                .get_memory(&id, &VisibilityScope::global())
                .await
                .unwrap()
                .is_some(),
            "global scope sees private memories"
        );
    }

    #[tokio::test]
    async fn soft_delete_hides_memory() {
        let (store, _dir) = make_store().await;
        let node = MemoryNode::new("to be deleted", MemoryType::Episodic);
        let id = node.id.clone();
        store.sqlite.insert_memory(&node).await.unwrap();

        let deleted = store
            .sqlite
            .delete_memory(&id, &VisibilityScope::global())
            .await
            .unwrap();
        assert!(deleted, "first delete returns true");

        // Should be invisible now
        let got = store
            .sqlite
            .get_memory(&id, &VisibilityScope::global())
            .await
            .unwrap();
        assert!(
            got.is_none(),
            "deleted memory must not appear in get_memory"
        );

        // Second delete returns false (already deleted)
        let deleted2 = store
            .sqlite
            .delete_memory(&id, &VisibilityScope::global())
            .await
            .unwrap();
        assert!(!deleted2, "double-delete returns false");
    }

    #[tokio::test]
    async fn update_memory_persists_changes() {
        let (store, _dir) = make_store().await;
        let mut node = MemoryNode::new("original", MemoryType::Semantic);
        let id = node.id.clone();
        store.sqlite.insert_memory(&node).await.unwrap();

        node.content = "updated content".into();
        node.salience = 0.9;
        store.sqlite.update_memory(&node).await.unwrap();

        let got = store
            .sqlite
            .get_memory(&id, &VisibilityScope::global())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(got.content, "updated content");
        assert!(
            (got.salience - 0.9).abs() < 1e-5,
            "salience should be 0.9, got {}",
            got.salience
        );
    }

    #[tokio::test]
    async fn insert_link_and_list_links_from() {
        let (store, _dir) = make_store().await;

        let a = MemoryNode::new("node a", MemoryType::Semantic);
        let b = MemoryNode::new("node b", MemoryType::Semantic);
        let a_id = a.id.clone();
        let b_id = b.id.clone();
        store.sqlite.insert_memory(&a).await.unwrap();
        store.sqlite.insert_memory(&b).await.unwrap();

        let link = AssociativeLink::new(a_id.clone(), b_id.clone(), LinkType::Causal, 0.8);
        store.sqlite.insert_link(&link).await.unwrap();

        let links = store.sqlite.list_links_from(&a_id).await.unwrap();
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].source_id, a_id);
        assert_eq!(links[0].target_id, b_id);
        assert!((links[0].weight - 0.8).abs() < 1e-5, "weight should be 0.8");

        // No links from b
        let links_b = store.sqlite.list_links_from(&b_id).await.unwrap();
        assert!(links_b.is_empty());
    }

    #[tokio::test]
    async fn list_memories_scoped_type_filter() {
        let (store, _dir) = make_store().await;

        store
            .sqlite
            .insert_memory(&MemoryNode::new("ep1", MemoryType::Episodic))
            .await
            .unwrap();
        store
            .sqlite
            .insert_memory(&MemoryNode::new("ep2", MemoryType::Episodic))
            .await
            .unwrap();
        store
            .sqlite
            .insert_memory(&MemoryNode::new("sem1", MemoryType::Semantic))
            .await
            .unwrap();

        let filter = ListFilter {
            memory_type: Some(MemoryType::Episodic),
            limit: 50,
            offset: 0,
            include_deleted: false,
            ..Default::default()
        };
        let results = store
            .sqlite
            .list_memories_scoped(&VisibilityScope::global(), &filter)
            .await
            .unwrap();
        assert_eq!(
            results.len(),
            2,
            "should return 2 episodic memories, got {}",
            results.len()
        );
        for r in &results {
            assert_eq!(r.memory_type, MemoryType::Episodic);
        }
    }

    // CB-022: purging a still-linked memory used to fail with a FOREIGN KEY
    // constraint error (links REFERENCES memories(id), foreign_keys=ON). The
    // purge now deletes dependent link rows in the same transaction.
    #[tokio::test]
    async fn purge_memory_cleans_dependent_links() {
        let (store, _dir) = make_store().await;

        let a = MemoryNode::new("link source", MemoryType::Semantic);
        let b = MemoryNode::new("link target", MemoryType::Semantic);
        let a_id = a.id.clone();
        let b_id = b.id.clone();
        store.sqlite.insert_memory(&a).await.unwrap();
        store.sqlite.insert_memory(&b).await.unwrap();
        store
            .sqlite
            .insert_link(&AssociativeLink::new(
                a_id.clone(),
                b_id.clone(),
                LinkType::Causal,
                0.7,
            ))
            .await
            .unwrap();

        // Soft-delete then purge the linked source — must not hit a FK error.
        store
            .sqlite
            .delete_memory(&a_id, &VisibilityScope::global())
            .await
            .unwrap();
        let purged = store
            .sqlite
            .purge_memory(&a_id, &VisibilityScope::global())
            .await
            .unwrap();
        assert!(purged, "purge of a linked memory should succeed");

        // The dependent link is gone too (both directions).
        assert!(store
            .sqlite
            .list_links_from(&a_id)
            .await
            .unwrap()
            .is_empty());
        assert!(store
            .sqlite
            .list_links_from(&b_id)
            .await
            .unwrap()
            .is_empty());
    }

    // R-06: memory_versions and vision_embeddings both REFERENCE memories(id)
    // with no CASCADE — purging a memory that has either kind of child row
    // used to fail with SQLITE_CONSTRAINT (FK 19). Both purge paths now clear
    // them in-transaction, like links/vectors before them.
    #[tokio::test]
    async fn purge_memory_cleans_versions_and_vision_rows() {
        let (store, _dir) = make_store().await;

        let node = MemoryNode::new("versioned + captioned memory", MemoryType::Semantic);
        let id = node.id.clone();
        store.sqlite.insert_memory(&node).await.unwrap();
        store
            .sqlite
            .log_memory_version(&node, Some("test"), Some("v0"))
            .await
            .unwrap();
        store
            .vector
            .store_vision_embedding(&id, &[0.1, 0.2, 0.3], Some("x.png"))
            .await
            .unwrap();

        store
            .sqlite
            .delete_memory(&id, &VisibilityScope::global())
            .await
            .unwrap();
        let purged = store
            .sqlite
            .purge_memory(&id, &VisibilityScope::global())
            .await
            .unwrap();
        assert!(
            purged,
            "purge with version + vision child rows should succeed"
        );
        assert!(store
            .sqlite
            .get_memory_versions_raw(&id.0, 10)
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn purge_all_deleted_cleans_versions_and_vision_rows() {
        let (store, _dir) = make_store().await;

        let node = MemoryNode::new("bulk versioned + captioned", MemoryType::Semantic);
        let id = node.id.clone();
        store.sqlite.insert_memory(&node).await.unwrap();
        store
            .sqlite
            .log_memory_version(&node, Some("test"), Some("v0"))
            .await
            .unwrap();
        store
            .vector
            .store_vision_embedding(&id, &[0.4, 0.5], None)
            .await
            .unwrap();

        store
            .sqlite
            .delete_memory(&id, &VisibilityScope::global())
            .await
            .unwrap();
        let n = store
            .sqlite
            .purge_all_deleted(&VisibilityScope::global())
            .await
            .unwrap();
        assert_eq!(n, 1, "bulk purge with child rows should succeed");
        assert!(store
            .sqlite
            .get_memory_versions_raw(&id.0, 10)
            .await
            .unwrap()
            .is_empty());
    }

    // U1: graph_layout round-trip, and the CASCADE that keeps purge safe —
    // layout rows are pure derivation and must vanish with their memory
    // (the R-06 lesson, applied at this table's birth).
    #[tokio::test]
    async fn graph_layout_roundtrip_and_purge_cascade() {
        let (store, _dir) = make_store().await;

        let a = MemoryNode::new("north star", MemoryType::Semantic);
        let b = MemoryNode::new("south star", MemoryType::Semantic);
        store.sqlite.insert_memory(&a).await.unwrap();
        store.sqlite.insert_memory(&b).await.unwrap();

        store
            .sqlite
            .replace_layout(&[(a.id.clone(), -0.5, 0.25), (b.id.clone(), 0.5, -0.25)])
            .await
            .unwrap();

        let (rows, stamp) = store.sqlite.get_layout().await.unwrap();
        assert_eq!(rows.len(), 2);
        assert!(stamp.is_some());
        let ra = rows.iter().find(|r| r.0 == a.id).unwrap();
        assert!((ra.1 + 0.5).abs() < 1e-6 && (ra.2 - 0.25).abs() < 1e-6);

        // replace_layout is a full swap, not an append.
        store
            .sqlite
            .replace_layout(&[(a.id.clone(), 0.1, 0.1)])
            .await
            .unwrap();
        assert_eq!(store.sqlite.get_layout().await.unwrap().0.len(), 1);

        // Purging the memory takes its layout row with it (ON DELETE CASCADE).
        store
            .sqlite
            .delete_memory(&a.id, &VisibilityScope::global())
            .await
            .unwrap();
        assert!(store
            .sqlite
            .purge_memory(&a.id, &VisibilityScope::global())
            .await
            .unwrap());
        assert!(store.sqlite.get_layout().await.unwrap().0.is_empty());
    }

    // The ghost-FK repair (U1b field find): a Python-migrated DB carries a
    // memory_versions whose FK references the dropped memory_nodes — every
    // R-04 snapshot and R-06 purge then fails "no such table". Reopening
    // must rebuild the table (data intact) with the canonical FK.
    #[tokio::test]
    async fn python_ghost_fk_memory_versions_repaired_on_open() {
        use cerebro::storage::sqlite::SqliteStore;
        let dir = TempDir::new().unwrap();
        let db = dir.path().join("test.db");

        {
            let store = SqliteStore::open(&db).await.unwrap();
            let node = MemoryNode::new("survives the table rebuild", MemoryType::Semantic);
            store.insert_memory(&node).await.unwrap();
            store
                .log_memory_version(&node, Some("py-era"), Some("v0"))
                .await
                .unwrap();
        }
        // Simulate the Python residue: same columns, FK aimed at the ghost.
        {
            let conn = rusqlite::Connection::open(&db).unwrap();
            conn.execute_batch(
                "PRAGMA foreign_keys=OFF;
                 CREATE TABLE mv_py (
                     id INTEGER PRIMARY KEY AUTOINCREMENT,
                     memory_id TEXT NOT NULL, content TEXT NOT NULL,
                     tags_json TEXT NOT NULL DEFAULT '[]', salience REAL NOT NULL,
                     visibility TEXT NOT NULL, edited_by TEXT,
                     edited_at TEXT NOT NULL, change_note TEXT,
                     FOREIGN KEY (memory_id) REFERENCES memory_nodes(id) ON DELETE CASCADE
                 );
                 INSERT INTO mv_py SELECT * FROM memory_versions;
                 DROP TABLE memory_versions;
                 ALTER TABLE mv_py RENAME TO memory_versions;",
            )
            .unwrap();
        }

        // Reopen: the repair must fire, keep the row, and unbreak writes.
        let store = SqliteStore::open(&db).await.unwrap();
        let mut node = store
            .list_memories_scoped(&VisibilityScope::global(), &Default::default())
            .await
            .unwrap()
            .pop()
            .unwrap();
        let versions = store.get_memory_versions_raw(&node.id.0, 10).await.unwrap();
        assert_eq!(
            versions.len(),
            1,
            "pre-repair snapshot must survive the rebuild"
        );
        assert_eq!(versions[0]["change_note"], "v0");

        // R-04 write path works again…
        node.content = "edited after repair".into();
        store
            .update_memory_noted(&node, Some("FORGE"), None)
            .await
            .unwrap();
        assert_eq!(
            store
                .get_memory_versions_raw(&node.id.0, 10)
                .await
                .unwrap()
                .len(),
            2
        );

        // …and so does the R-06 purge (FK now resolves against memories).
        store
            .delete_memory(&node.id, &VisibilityScope::global())
            .await
            .unwrap();
        assert!(store
            .purge_memory(&node.id, &VisibilityScope::global())
            .await
            .unwrap());
    }

    // U3 (the Live lens): the SSE tail's cursor primitives — rowid-strict,
    // oldest-first, capped, and never skipping a burst.
    #[tokio::test]
    async fn audit_since_cursor_tails_in_order() {
        let (store, _dir) = make_store().await;
        assert_eq!(
            store.sqlite.max_audit_id().await.unwrap(),
            0,
            "empty log = cursor 0"
        );

        for i in 0..5 {
            store
                .sqlite
                .log_audit_event(Some("FORGE"), "remember", Some(&format!("mem{i}")), None)
                .await
                .unwrap();
        }
        let top = store.sqlite.max_audit_id().await.unwrap();
        assert_eq!(top, 5);

        // Tail from 0: all five, oldest first.
        let all = store.sqlite.list_audit_since(0, 100).await.unwrap();
        assert_eq!(all.len(), 5);
        assert_eq!(all[0]["memory_id"], "mem0");
        assert_eq!(all[4]["memory_id"], "mem4");

        // Cursor mid-stream: strictly-after semantics.
        let after3 = store.sqlite.list_audit_since(3, 100).await.unwrap();
        assert_eq!(after3.len(), 2);
        assert_eq!(after3[0]["id"], 4);

        // The cap holds; the caller resumes from the last delivered id.
        let capped = store.sqlite.list_audit_since(0, 2).await.unwrap();
        assert_eq!(capped.len(), 2);
        let resume = store
            .sqlite
            .list_audit_since(capped[1]["id"].as_i64().unwrap(), 100)
            .await
            .unwrap();
        assert_eq!(resume.len(), 3, "no row lost between capped batches");
    }

    // R-04: a content edit snapshots the PRIOR row into memory_versions
    // (Python parity — get_memory_versions' "each content change creates a
    // snapshot" contract). Metadata-only updates snapshot nothing.
    #[tokio::test]
    async fn update_memory_snapshots_prior_content() {
        let (store, _dir) = make_store().await;

        let mut node = MemoryNode::new("first draft of the idea", MemoryType::Semantic);
        let id = node.id.clone();
        store.sqlite.insert_memory(&node).await.unwrap();

        node.content = "second draft, sharpened".to_string();
        store
            .sqlite
            .update_memory_noted(&node, Some("FORGE"), Some("sharpen"))
            .await
            .unwrap();

        let versions = store
            .sqlite
            .get_memory_versions_raw(&id.0, 10)
            .await
            .unwrap();
        assert_eq!(
            versions.len(),
            1,
            "content edit must snapshot the prior row"
        );
        assert_eq!(
            versions[0]["content"].as_str().unwrap(),
            "first draft of the idea"
        );
        assert_eq!(versions[0]["edited_by"].as_str().unwrap(), "FORGE");

        // Metadata-only update (the dream engine's usual write) — no snapshot.
        node.salience = 0.9;
        store.sqlite.update_memory(&node).await.unwrap();
        let versions = store
            .sqlite
            .get_memory_versions_raw(&id.0, 10)
            .await
            .unwrap();
        assert_eq!(versions.len(), 1, "metadata-only update must not snapshot");
    }

    // CB-022 (set form): purge_all_deleted must also clear links of every
    // soft-deleted memory before the bulk DELETE.
    #[tokio::test]
    async fn purge_all_deleted_cleans_dependent_links() {
        let (store, _dir) = make_store().await;

        let a = MemoryNode::new("bulk source", MemoryType::Semantic);
        let b = MemoryNode::new("bulk target", MemoryType::Semantic);
        let a_id = a.id.clone();
        let b_id = b.id.clone();
        store.sqlite.insert_memory(&a).await.unwrap();
        store.sqlite.insert_memory(&b).await.unwrap();
        store
            .sqlite
            .insert_link(&AssociativeLink::new(
                a_id.clone(),
                b_id.clone(),
                LinkType::Causal,
                0.7,
            ))
            .await
            .unwrap();

        // Soft-delete both ends, then bulk-purge — no FK error.
        store
            .sqlite
            .delete_memory(&a_id, &VisibilityScope::global())
            .await
            .unwrap();
        store
            .sqlite
            .delete_memory(&b_id, &VisibilityScope::global())
            .await
            .unwrap();
        let n = store
            .sqlite
            .purge_all_deleted(&VisibilityScope::global())
            .await
            .unwrap();
        assert_eq!(n, 2, "both soft-deleted memories purged");
        assert!(store
            .sqlite
            .list_links_from(&a_id)
            .await
            .unwrap()
            .is_empty());
    }

    // CB-020: a soft-deleted memory must be evicted from the FTS5 index so the
    // keyword index shrinks (it is no longer MATCH-able), while restore re-indexes.
    #[tokio::test]
    async fn soft_delete_evicts_from_fts_index() {
        let (store, _dir) = make_store().await;
        let node = MemoryNode::new("zorblax keyword unique", MemoryType::Semantic);
        let id = node.id.clone();
        store.sqlite.insert_memory(&node).await.unwrap();

        // Present in the raw FTS index before delete.
        let count_before: i64 = {
            let conn = store.sqlite.shared_conn();
            let conn = conn.lock().await;
            conn.query_row(
                "SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH 'zorblax'",
                [],
                |r| r.get(0),
            )
            .unwrap()
        };
        assert_eq!(
            count_before, 1,
            "memory should be indexed before soft-delete"
        );

        store
            .sqlite
            .delete_memory(&id, &VisibilityScope::global())
            .await
            .unwrap();
        let count_after: i64 = {
            let conn = store.sqlite.shared_conn();
            let conn = conn.lock().await;
            conn.query_row(
                "SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH 'zorblax'",
                [],
                |r| r.get(0),
            )
            .unwrap()
        };
        assert_eq!(
            count_after, 0,
            "soft-delete must evict the row from the FTS index"
        );

        // Restore re-indexes (memories_au trigger re-inserts).
        store
            .sqlite
            .restore_memory(&id, &VisibilityScope::global())
            .await
            .unwrap();
        let count_restored: i64 = {
            let conn = store.sqlite.shared_conn();
            let conn = conn.lock().await;
            conn.query_row(
                "SELECT COUNT(*) FROM memories_fts WHERE memories_fts MATCH 'zorblax'",
                [],
                |r| r.get(0),
            )
            .unwrap()
        };
        assert_eq!(count_restored, 1, "restore must re-index the memory");
    }

    // CB-013: activation_at_risk must use the canonical FSRS power-law curve,
    // not the divergent exp(-t/S). For t=1 day, S=1, FSRS R≈0.90 (NOT 0.368),
    // so a high-stability 1-day-old memory is NOT at risk under the 0.7 default.
    #[tokio::test]
    async fn activation_at_risk_uses_fsrs_curve() {
        use chrono::{Duration, Utc};
        let (store, _dir) = make_store().await;

        let mut node = MemoryNode::new("recently reviewed", MemoryType::Semantic);
        node.strength.stability = 1.0;
        node.strength.last_review = Some(Utc::now() - Duration::days(1));
        store.sqlite.insert_memory(&node).await.unwrap();

        // FSRS R(1, 1) = 1/(1 + 1/9) = 0.9 > 0.7 → not at risk.
        let at_risk = store
            .sqlite
            .activation_at_risk(&VisibilityScope::global(), 0.7, 50)
            .await
            .unwrap();
        assert!(
            at_risk.is_empty(),
            "FSRS R≈0.90 should be above the 0.7 threshold; the old exp curve (0.368) would wrongly flag it"
        );

        // The reported retrievability is the FSRS value, ~0.90.
        let all = store
            .sqlite
            .activation_at_risk(&VisibilityScope::global(), 1.0, 50)
            .await
            .unwrap();
        assert_eq!(all.len(), 1);
        let ret = all[0]["retrievability"].as_f64().unwrap();
        assert!((ret - 0.9).abs() < 0.02, "expected FSRS R≈0.90, got {ret}");
    }

    #[tokio::test]
    async fn visibility_meta_chunks_past_the_parameter_limit_shape() {
        // CB-008: get_visibility_meta chunks its IN-clause at 500 ids — 1,200
        // ids = 3 chunks, all returned, none dropped at the seams.
        let (store, _dir) = make_store().await;
        let mut ids = Vec::new();
        for i in 0..1200 {
            let node = MemoryNode::new(
                format!("chunk fodder {i} padding text"),
                MemoryType::Semantic,
            );
            ids.push(node.id.clone());
            store.sqlite.insert_memory(&node).await.unwrap();
        }
        let meta = store.sqlite.get_visibility_meta(&ids).await.unwrap();
        assert_eq!(meta.len(), 1200, "every chunk's rows must land in the map");
    }
}

// =============================================================================
// Step 4 — vector store (FTS5 path + embedding blob roundtrip)
// Tests run without downloading the fastembed model (embed_model = "").
// Vector index (vec0) may or may not be available depending on the build.
// =============================================================================

#[cfg(test)]
mod vector_store {
    use cerebro::{
        config::Config,
        models::MemoryNode,
        storage::{
            vector::{blob_to_vec, vec_to_blob},
            StorageCoordinator,
        },
        types::{MemoryType, VisibilityScope},
    };
    use tempfile::TempDir;

    async fn make_store() -> (StorageCoordinator, TempDir) {
        let dir = TempDir::new().unwrap();
        let store = StorageCoordinator::new(&Config {
            db_path: dir.path().join("test.db"),
            anthropic_key: None,
            embed_model: "".into(), // no fastembed in tests
        })
        .await
        .unwrap();
        (store, dir)
    }

    #[tokio::test]
    async fn vec_store_constructs_without_error() {
        let (_store, _dir) = make_store().await;
    }

    #[tokio::test]
    async fn embedder_not_loaded_when_model_empty() {
        let (store, _dir) = make_store().await;
        assert!(
            !store.vector.is_embedder_loaded(),
            "embedder should be None when embed_model is empty"
        );
    }

    #[tokio::test]
    async fn embed_and_store_noop_when_no_embedder() {
        let (store, _dir) = make_store().await;
        let node = MemoryNode::new("test content", MemoryType::Semantic);
        store.sqlite.insert_memory(&node).await.unwrap();

        // Should return empty vec, no error
        let result = store
            .vector
            .embed_and_store(&node.id, &node.content)
            .await
            .unwrap();
        assert!(result.is_empty(), "no embedder → empty return");
    }

    #[tokio::test]
    async fn store_raw_embedding_roundtrip() {
        let (store, _dir) = make_store().await;
        let node = MemoryNode::new("embedding test", MemoryType::Semantic);
        store.sqlite.insert_memory(&node).await.unwrap();

        // Store a known 384-dim vector
        let embedding: Vec<f32> = (0..384).map(|i| i as f32 / 384.0).collect();
        store
            .vector
            .store_raw_embedding(&node.id, &embedding)
            .await
            .unwrap();

        // Read back from memories.embedding blob
        let conn = store.sqlite.shared_conn();
        let conn = conn.lock().await;
        let blob: Vec<u8> = conn
            .query_row(
                "SELECT embedding FROM memories WHERE id = ?",
                rusqlite::params![node.id.0],
                |r| r.get(0),
            )
            .unwrap();

        let recovered = blob_to_vec(&blob);
        assert_eq!(recovered.len(), 384);
        for (a, b) in embedding.iter().zip(recovered.iter()) {
            assert!(
                (a - b).abs() < 1e-7,
                "embedding roundtrip mismatch at index"
            );
        }
    }

    #[tokio::test]
    async fn blob_vec_roundtrip() {
        let v: Vec<f32> = vec![0.0, 0.5, -1.0, f32::MAX, f32::MIN_POSITIVE];
        let blob = vec_to_blob(&v);
        let back = blob_to_vec(&blob);
        for (a, b) in v.iter().zip(back.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "f32 bit-exact roundtrip failed");
        }
    }

    #[tokio::test]
    async fn fts5_search_returns_matching_ids() {
        let (store, _dir) = make_store().await;

        let a = MemoryNode::new("the quick brown fox jumps", MemoryType::Semantic);
        let b = MemoryNode::new("lazy dog sat down", MemoryType::Semantic);
        let a_id = a.id.clone();
        store.sqlite.insert_memory(&a).await.unwrap();
        store.sqlite.insert_memory(&b).await.unwrap();

        // FTS5 search for "fox" — should return a only
        let (scope_sql, scope_params) = VisibilityScope::global().sql_filter();
        let results = store
            .vector
            .search("fox", 10, scope_sql, &scope_params)
            .await
            .unwrap();
        assert!(!results.is_empty(), "FTS5 should find 'fox'");
        assert!(
            results.iter().any(|(id, _)| id == &a_id),
            "result should include the 'fox' memory"
        );
    }

    #[tokio::test]
    async fn fts5_search_scope_filters_deleted() {
        let (store, _dir) = make_store().await;

        let node = MemoryNode::new("unique xyzzy content", MemoryType::Semantic);
        let id = node.id.clone();
        store.sqlite.insert_memory(&node).await.unwrap();
        store
            .sqlite
            .delete_memory(&id, &VisibilityScope::global())
            .await
            .unwrap();

        let (scope_sql, scope_params) = VisibilityScope::global().sql_filter();
        let results = store
            .vector
            .search("xyzzy", 10, scope_sql, &scope_params)
            .await
            .unwrap();
        assert!(
            results.iter().all(|(rid, _)| rid != &id),
            "deleted memory must not appear in search results"
        );
    }

    // CB-014: FTS5 fallback must surface a bm25-derived relevance, not a flat
    // 0.5 for every row. The better keyword match must score strictly higher,
    // and all scores must stay within (0,1].
    #[tokio::test]
    async fn fts5_search_scores_by_bm25_not_flat() {
        let (store, _dir) = make_store().await;

        // `a` mentions "vector" twice → better bm25 rank for the query "vector".
        let a = MemoryNode::new("vector vector search index", MemoryType::Semantic);
        let b = MemoryNode::new(
            "vector and many other unrelated words here",
            MemoryType::Semantic,
        );
        let a_id = a.id.clone();
        let b_id = b.id.clone();
        store.sqlite.insert_memory(&a).await.unwrap();
        store.sqlite.insert_memory(&b).await.unwrap();

        let (scope_sql, scope_params) = VisibilityScope::global().sql_filter();
        let results = store
            .vector
            .search("vector", 10, scope_sql, &scope_params)
            .await
            .unwrap();
        assert_eq!(results.len(), 2, "both memories match 'vector'");

        // Scores stay in (0,1].
        for (_, score) in &results {
            assert!(*score > 0.0 && *score <= 1.0, "score {score} out of (0,1]");
        }

        // The bm25-derived score discriminates: the stronger keyword match (a, which
        // mentions "vector" twice) scores strictly higher than b. The old flat-0.5
        // placeholder made these exactly equal, so a strict inequality here proves
        // keyword relevance now carries through (CB-014).
        let score_a = results.iter().find(|(id, _)| id == &a_id).unwrap().1;
        let score_b = results.iter().find(|(id, _)| id == &b_id).unwrap().1;
        assert!(
            score_a > score_b,
            "the stronger keyword match must score strictly higher (was flat 0.5 before): a={score_a} b={score_b}"
        );
    }
}

mod graph_store {
    use cerebro::{
        config::Config,
        models::{AssociativeLink, MemoryNode},
        storage::{graph::GraphStore, StorageCoordinator},
        types::{LinkType, MemoryType, VisibilityScope},
    };
    use tempfile::TempDir;

    async fn make_store() -> (StorageCoordinator, TempDir) {
        let dir = TempDir::new().unwrap();
        let config = Config {
            db_path: dir.path().join("test.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let store = StorageCoordinator::new(&config).await.unwrap();
        (store, dir)
    }

    #[tokio::test]
    async fn rebuild_empty_graph() {
        let (store, _dir) = make_store().await;
        let graph = GraphStore::rebuild_from_db(&store.sqlite).await.unwrap();
        assert_eq!(graph.graph.node_count(), 0);
        assert_eq!(graph.graph.edge_count(), 0);
    }

    #[tokio::test]
    async fn rebuild_nodes_only() {
        let (store, _dir) = make_store().await;
        let a = MemoryNode::new("memory alpha", MemoryType::Semantic);
        let b = MemoryNode::new("memory beta", MemoryType::Semantic);
        let a_id = a.id.clone();
        let b_id = b.id.clone();
        store.sqlite.insert_memory(&a).await.unwrap();
        store.sqlite.insert_memory(&b).await.unwrap();

        let graph = GraphStore::rebuild_from_db(&store.sqlite).await.unwrap();
        assert_eq!(graph.graph.node_count(), 2);
        assert_eq!(graph.graph.edge_count(), 0);
        assert!(graph.index.contains_key(&a_id));
        assert!(graph.index.contains_key(&b_id));
    }

    #[tokio::test]
    async fn rebuild_with_link_neighbors() {
        let (store, _dir) = make_store().await;
        let a = MemoryNode::new("node A", MemoryType::Semantic);
        let b = MemoryNode::new("node B", MemoryType::Semantic);
        let a_id = a.id.clone();
        let b_id = b.id.clone();
        store.sqlite.insert_memory(&a).await.unwrap();
        store.sqlite.insert_memory(&b).await.unwrap();

        let link = AssociativeLink::new(a_id.clone(), b_id.clone(), LinkType::Semantic, 0.8);
        store.sqlite.insert_link(&link).await.unwrap();

        let graph = GraphStore::rebuild_from_db(&store.sqlite).await.unwrap();
        assert_eq!(graph.graph.node_count(), 2);
        assert_eq!(graph.graph.edge_count(), 1);

        let neighbors = graph.neighbors(&a_id);
        assert_eq!(neighbors.len(), 1);
        assert_eq!(neighbors[0], &b_id);

        // B has no outbound edges
        assert!(graph.neighbors(&b_id).is_empty());
    }

    #[tokio::test]
    async fn deleted_memories_excluded_from_graph() {
        let (store, _dir) = make_store().await;
        let a = MemoryNode::new("alive node", MemoryType::Semantic);
        let b = MemoryNode::new("deleted node", MemoryType::Semantic);
        let a_id = a.id.clone();
        let b_id = b.id.clone();
        store.sqlite.insert_memory(&a).await.unwrap();
        store.sqlite.insert_memory(&b).await.unwrap();
        store
            .sqlite
            .delete_memory(&b_id, &VisibilityScope::global())
            .await
            .unwrap();

        let graph = GraphStore::rebuild_from_db(&store.sqlite).await.unwrap();
        assert_eq!(
            graph.graph.node_count(),
            1,
            "only non-deleted node expected"
        );
        assert!(graph.index.contains_key(&a_id));
        assert!(!graph.index.contains_key(&b_id));
    }

    #[tokio::test]
    async fn link_to_deleted_endpoint_excluded() {
        let (store, _dir) = make_store().await;
        let a = MemoryNode::new("alive", MemoryType::Semantic);
        let b = MemoryNode::new("will be deleted", MemoryType::Semantic);
        let a_id = a.id.clone();
        let b_id = b.id.clone();
        store.sqlite.insert_memory(&a).await.unwrap();
        store.sqlite.insert_memory(&b).await.unwrap();

        let link = AssociativeLink::new(a_id.clone(), b_id.clone(), LinkType::Semantic, 0.5);
        store.sqlite.insert_link(&link).await.unwrap();

        // Delete b — the link's target disappears
        store
            .sqlite
            .delete_memory(&b_id, &VisibilityScope::global())
            .await
            .unwrap();

        let graph = GraphStore::rebuild_from_db(&store.sqlite).await.unwrap();
        assert_eq!(graph.graph.node_count(), 1);
        assert_eq!(
            graph.graph.edge_count(),
            0,
            "link to deleted target must be excluded"
        );
        assert!(graph.neighbors(&a_id).is_empty());
    }
}

// =============================================================================
// Step 7 — cortex.rs remember() + recall() end-to-end
// =============================================================================

#[cfg(test)]
mod cortex_pipeline {
    use cerebro::{
        config::Config,
        cortex::CerebroCortex,
        models::AssociativeLink,
        types::{AgentId, LinkType, Visibility, VisibilityScope},
    };
    use tempfile::TempDir;

    async fn make_cortex() -> (CerebroCortex, TempDir) {
        let dir = TempDir::new().unwrap();
        let config = Config {
            db_path: dir.path().join("test.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let cortex = CerebroCortex::new(config).await.unwrap();
        (cortex, dir)
    }

    #[tokio::test]
    async fn remember_returns_enriched_node() {
        let (cortex, _dir) = make_cortex().await;
        let node = cortex
            .remember(
                "Rust is a systems programming language focused on safety and performance.",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        assert!(!node.id.0.is_empty());
        assert!(node.salience > 0.0);
        // Temporal engine should have added concepts
        let concepts = node.metadata["concepts"]
            .as_array()
            .expect("concepts array");
        assert!(
            !concepts.is_empty(),
            "temporal engine should extract concepts"
        );
    }

    #[tokio::test]
    async fn thalamus_rejects_short_content() {
        let (cortex, _dir) = make_cortex().await;
        let result = cortex
            .remember("hi", None, None, None, VisibilityScope::global())
            .await;
        assert!(result.is_err(), "content under 10 chars should be rejected");
    }

    #[tokio::test]
    async fn recall_finds_remembered_node() {
        let (cortex, _dir) = make_cortex().await;
        let node = cortex
            .remember(
                "sqlite vector storage is the primary persistence layer",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();

        // FTS5 search (fastembed disabled in tests)
        let results = cortex
            .recall("sqlite vector storage", 5, VisibilityScope::global())
            .await
            .unwrap();
        assert!(
            !results.is_empty(),
            "recall should return at least one result"
        );
        assert_eq!(
            results[0].0.id, node.id,
            "remembered node should rank first"
        );
        assert!(results[0].1 > 0.0, "recall score should be positive");
    }

    #[tokio::test]
    async fn frontier_bounding_keeps_association_hits_and_scope_denial() {
        // CB-008: the visibility map is now fetched for the seeds' reachable
        // frontier only. Two properties must hold end-to-end:
        // (1) an association-only hit (reachable purely through spreading, no
        //     keyword match) still surfaces for a caller who may see it — i.e.
        //     the frontier map isn't under-collected;
        // (2) another agent's private memory one hop from a seed stays out of
        //     a scoped recall — the C-RS-003 guarantee survives the bounding.
        let (cortex, _dir) = make_cortex().await;
        let alice = AgentId("alice".into());

        let seed = cortex
            .remember(
                "zeppelin navigation requires patient barometric discipline",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        // Content deliberately shares NO keywords with the query — reachable
        // only via the associative link. Explicitly private (R-05: remember
        // defaults to Shared now, Python parity).
        let private = cortex
            .remember_with_visibility(
                "meadow rituals and quiet unrelated things",
                None,
                None,
                None,
                VisibilityScope::for_agent(alice.clone()),
                Some(Visibility::Private),
            )
            .await
            .unwrap();
        cortex
            .associate(
                seed.id.clone(),
                private.id.clone(),
                AssociativeLink::new(seed.id.clone(), private.id.clone(), LinkType::Semantic, 1.0),
            )
            .await
            .unwrap();

        // Alice: the private neighbour arrives as an association-only hit.
        let own = cortex
            .recall("zeppelin navigation", 10, VisibilityScope::for_agent(alice))
            .await
            .unwrap();
        assert!(
            own.iter().any(|(n, _)| n.id == private.id),
            "association-only hit must survive frontier bounding for its owner"
        );

        // Bob: same query, the private neighbour never surfaces.
        let other = cortex
            .recall(
                "zeppelin navigation",
                10,
                VisibilityScope::for_agent(AgentId("bob".into())),
            )
            .await
            .unwrap();
        assert!(
            other.iter().any(|(n, _)| n.id == seed.id),
            "shared seed visible to bob"
        );
        assert!(
            !other.iter().any(|(n, _)| n.id == private.id),
            "another agent's private memory must stay out of a scoped recall"
        );
    }

    #[tokio::test]
    async fn cross_process_graph_stays_fresh() {
        // CB-003: two CerebroCortex instances over ONE db file — the real
        // cerebro-mcp + cerebro-api deployment shape. Each holds its own
        // in-memory graph; before the data_version refresh, a memory/link
        // committed by one NEVER appeared in the other's graph until restart
        // (missing association hits, false "memory does not exist" on
        // associate). Both directions verified here.
        let dir = TempDir::new().unwrap();
        let config = Config {
            db_path: dir.path().join("shared.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let a = CerebroCortex::new(config.clone()).await.unwrap();
        let b = CerebroCortex::new(config).await.unwrap();

        // A commits a seed + an association-only neighbour AFTER b booted.
        let seed = a
            .remember(
                "gyroscope calibration needs a perfectly level table",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        let neighbor = a
            .remember(
                "quiet meadow words sharing no query keywords",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        a.associate(
            seed.id.clone(),
            neighbor.id.clone(),
            AssociativeLink::new(
                seed.id.clone(),
                neighbor.id.clone(),
                LinkType::Semantic,
                1.0,
            ),
        )
        .await
        .unwrap();

        // B's recall sees A's link: the association-only hit arrives through
        // B's refreshed graph (pre-fix its graph was empty).
        let hits = b
            .recall("gyroscope calibration", 10, VisibilityScope::global())
            .await
            .unwrap();
        assert!(
            hits.iter().any(|(n, _)| n.id == neighbor.id),
            "the other process's link must reach this process's spreading"
        );

        // B can associate onto ids A created (pre-fix: false 'does not exist').
        let third = b
            .remember(
                "level tables and spirit bubbles for calibration work",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        b.associate(
            seed.id.clone(),
            third.id.clone(),
            AssociativeLink::new(seed.id.clone(), third.id.clone(), LinkType::Semantic, 1.0),
        )
        .await
        .unwrap();

        // …and A sees B's new memory+link on its next recall, symmetrically.
        let hits = a
            .recall("gyroscope calibration", 10, VisibilityScope::global())
            .await
            .unwrap();
        assert!(
            hits.iter().any(|(n, _)| n.id == third.id),
            "freshness must work in both directions"
        );
    }

    #[tokio::test]
    async fn own_writes_do_not_flag_the_graph_stale() {
        // PRAGMA data_version moves only on FOREIGN commits — this process's
        // own writes maintain the graph incrementally and must never trigger
        // a rebuild (the property the whole CB-003 design leans on).
        let (cortex, _dir) = make_cortex().await;
        cortex
            .remember(
                "own writes keep the graph warm without rebuilds",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        assert!(
            !cortex.storage.read().await.graph_is_stale().await.unwrap(),
            "an own-connection commit must not read as foreign"
        );
    }

    #[tokio::test]
    async fn shared_only_scope_hides_private_memories() {
        // The federation scope (colony-federation Slice 2): a mesh peer's query
        // must see ONLY visibility=shared — private never crosses the wire.
        let (cortex, _dir) = make_cortex().await;
        let apex = AgentId("APEX".into());
        // Explicitly-private agent memory vs a shared (default) global one
        // (R-05: remember defaults to Shared regardless of scope now).
        cortex
            .remember_with_visibility(
                "sqlite calibration detail this node keeps to itself".to_string(),
                None,
                None,
                None,
                VisibilityScope::for_agent(apex.clone()),
                Some(Visibility::Private),
            )
            .await
            .unwrap();
        let published = cortex
            .remember(
                "sqlite calibration wisdom published for the colony".to_string(),
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();

        // The owning agent sees both…
        let own = cortex
            .recall("sqlite calibration", 5, VisibilityScope::for_agent(apex))
            .await
            .unwrap();
        assert_eq!(own.len(), 2, "owner scope sees shared + own private");

        // …the federation scope sees only the published one.
        let fed = cortex
            .recall("sqlite calibration", 5, VisibilityScope::shared_only())
            .await
            .unwrap();
        assert_eq!(fed.len(), 1, "shared_only hides private");
        assert_eq!(fed[0].0.id, published.id);
        assert_eq!(fed[0].0.visibility, Visibility::Shared);
    }

    #[tokio::test]
    async fn recall_empty_when_no_match() {
        let (cortex, _dir) = make_cortex().await;
        let results = cortex
            .recall(
                "completely unrelated query xyz",
                5,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        assert!(results.is_empty());
    }

    #[tokio::test]
    async fn recall_reinforces_access_count_across_calls() {
        // ACT-R reinforcement: a successful retrieval is an access, so access_count
        // must rise AND persist (proven by the count growing across two recalls —
        // the second call reloads from sqlite, so c2 > c1 means c1's bump was saved).
        let (cortex, _dir) = make_cortex().await;
        cortex
            .remember(
                "sqlite vector storage is the primary persistence layer",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();

        let r1 = cortex
            .recall("sqlite vector storage", 5, VisibilityScope::global())
            .await
            .unwrap();
        assert!(!r1.is_empty());
        let c1 = r1[0].0.access_count;

        let r2 = cortex
            .recall("sqlite vector storage", 5, VisibilityScope::global())
            .await
            .unwrap();
        let c2 = r2[0].0.access_count;

        assert!(
            c2 > c1,
            "recall should reinforce + persist access_count (got {c1} then {c2})"
        );
    }

    #[tokio::test]
    async fn associate_creates_graph_edge() {
        let (cortex, _dir) = make_cortex().await;
        let a = cortex
            .remember(
                "Rust memory safety prevents use after free vulnerabilities",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        let b = cortex
            .remember(
                "C++ requires manual memory management and is prone to leaks",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();

        let link = AssociativeLink::new(a.id.clone(), b.id.clone(), LinkType::Semantic, 0.8);
        cortex
            .associate(a.id.clone(), b.id.clone(), link)
            .await
            .unwrap();

        let storage = cortex.storage.read().await;
        let neighbors = storage.graph.neighbors(&a.id);
        assert_eq!(neighbors.len(), 1);
        assert_eq!(neighbors[0], &b.id);
    }

    #[tokio::test]
    async fn remember_increments_graph_node_count() {
        let (cortex, _dir) = make_cortex().await;
        cortex
            .remember(
                "first memory about programming",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        cortex
            .remember(
                "second memory about databases and storage",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        let storage = cortex.storage.read().await;
        assert_eq!(storage.graph.graph.node_count(), 2);
    }

    // C-RS-010: associating with a nonexistent endpoint must error and must NOT
    // leave a dangling orphan row in `links`.
    #[tokio::test]
    async fn associate_rejects_nonexistent_endpoint() {
        use cerebro::types::MemoryId;
        let (cortex, _dir) = make_cortex().await;
        let a = cortex
            .remember(
                "a real memory about graph databases and edges",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();

        let bogus = MemoryId("mem_does_not_exist".into());
        let link = AssociativeLink::new(a.id.clone(), bogus.clone(), LinkType::Semantic, 0.8);
        let res = cortex.associate(a.id.clone(), bogus, link).await;
        assert!(res.is_err(), "associate with bogus target should error");

        // No edge persisted.
        let storage = cortex.storage.read().await;
        assert!(
            storage.graph.neighbors(&a.id).is_empty(),
            "no edge should be created for a bogus endpoint"
        );
    }

    // C-RS-004: a dream cycle reports the episodes it consolidated in phase 1
    // (SWS replay), no longer a hardcoded 0.
    #[tokio::test]
    async fn dream_run_reports_episodes_consolidated() {
        use std::sync::Arc;
        let (cortex, _dir) = make_cortex().await;

        // Two memories tied together in one episode.
        let a = cortex
            .remember(
                "debugging an async deadlock in the scheduler",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        let b = cortex
            .remember(
                "the deadlock was a lock-ordering inversion bug",
                None,
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        {
            let storage = cortex.storage.read().await;
            storage
                .sqlite
                .create_episode("ep_dream_test", Some("debug"), None, None)
                .await
                .unwrap();
            storage
                .sqlite
                .add_episode_step("ep_dream_test", 0, "found", Some(&a.id.0))
                .await
                .unwrap();
            storage
                .sqlite
                .add_episode_step("ep_dream_test", 1, "fixed", Some(&b.id.0))
                .await
                .unwrap();
            storage
                .sqlite
                .end_episode("ep_dream_test", Some("resolved lock inversion"))
                .await
                .unwrap();
        }

        let cortex = Arc::new(cortex);
        // max_llm_calls=0 → LLM phases skip; phase 1 (algorithmic) still runs.
        let report = cortex
            .dream
            .run_cycle(VisibilityScope::global(), Arc::clone(&cortex), 0)
            .await
            .unwrap();

        assert_eq!(
            report.episodes_consolidated, 1,
            "one closed 2-memory episode should be consolidated, got {}",
            report.episodes_consolidated
        );
        // 8 phases since the exo-evolution port.
        assert_eq!(report.phases.len(), 8, "all 8 phases should be present");

        // H-08 / R-03: re-running dream must NOT re-consolidate already consolidated episodes.
        let report2 = cortex
            .dream
            .run_cycle(VisibilityScope::global(), Arc::clone(&cortex), 0)
            .await
            .unwrap();
        assert_eq!(
            report2.episodes_consolidated, 0,
            "consolidated watermark must prevent nightly compounding"
        );
    }
}

// =============================================================================
// Step 12 — Python → Rust DB schema migration
// =============================================================================

#[cfg(test)]
mod db_compat {
    use cerebro::storage::sqlite::SqliteStore;
    use cerebro::types::{MemoryId, VisibilityScope};
    use rusqlite::Connection;
    use tempfile::TempDir;

    /// Minimal Python-schema SQL — same table/column names as
    /// src/cerebro/storage/sqlite_schema.py in the CerebroCortex Python repo.
    const PYTHON_SCHEMA: &str = r#"
    CREATE TABLE IF NOT EXISTS memory_nodes (
        id TEXT PRIMARY KEY,
        content TEXT NOT NULL DEFAULT '',
        content_hash TEXT NOT NULL DEFAULT '',
        memory_type TEXT NOT NULL DEFAULT 'semantic',
        layer TEXT NOT NULL DEFAULT 'working',
        agent_id TEXT NOT NULL DEFAULT 'CLAUDE',
        visibility TEXT NOT NULL DEFAULT 'shared',
        stability REAL NOT NULL DEFAULT 1.0,
        difficulty REAL NOT NULL DEFAULT 5.0,
        access_count INTEGER NOT NULL DEFAULT 0,
        access_timestamps_json TEXT NOT NULL DEFAULT '[]',
        compressed_count INTEGER NOT NULL DEFAULT 0,
        compressed_avg_interval REAL NOT NULL DEFAULT 0.0,
        last_retrievability REAL NOT NULL DEFAULT 1.0,
        last_activation REAL NOT NULL DEFAULT 0.0,
        last_computed_at REAL,
        valence TEXT NOT NULL DEFAULT 'neutral',
        arousal REAL NOT NULL DEFAULT 0.5,
        salience REAL NOT NULL DEFAULT 0.5,
        episode_id TEXT,
        session_id TEXT,
        conversation_thread TEXT,
        tags_json TEXT NOT NULL DEFAULT '[]',
        concepts_json TEXT NOT NULL DEFAULT '[]',
        responding_to_json TEXT NOT NULL DEFAULT '[]',
        related_agents_json TEXT NOT NULL DEFAULT '[]',
        recipient TEXT,
        source TEXT NOT NULL DEFAULT 'user_input',
        derived_from_json TEXT NOT NULL DEFAULT '[]',
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        last_accessed_at TEXT,
        promoted_at TEXT,
        media_type TEXT NOT NULL DEFAULT 'text',
        source_file TEXT,
        deleted_at TEXT
    );
    CREATE TABLE IF NOT EXISTS associative_links (
        id TEXT PRIMARY KEY,
        source_id TEXT NOT NULL,
        target_id TEXT NOT NULL,
        link_type TEXT NOT NULL,
        weight REAL NOT NULL DEFAULT 0.5,
        activation_count INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        last_activated TEXT,
        source_reason TEXT NOT NULL DEFAULT 'system',
        evidence TEXT
    );
    CREATE TABLE IF NOT EXISTS agents (
        id TEXT PRIMARY KEY,
        display_name TEXT NOT NULL,
        generation INTEGER NOT NULL DEFAULT 0,
        lineage TEXT,
        specialization TEXT,
        origin_story TEXT,
        color TEXT DEFAULT '#888888',
        symbol TEXT DEFAULT 'A',
        registered_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS episodes (
        id TEXT PRIMARY KEY,
        title TEXT,
        agent_id TEXT NOT NULL DEFAULT 'CLAUDE',
        session_id TEXT,
        started_at TEXT,
        ended_at TEXT,
        overall_valence TEXT NOT NULL DEFAULT 'neutral',
        peak_arousal REAL NOT NULL DEFAULT 0.5,
        tags_json TEXT NOT NULL DEFAULT '[]',
        consolidated INTEGER NOT NULL DEFAULT 0,
        schema_extracted INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS episode_steps (
        episode_id TEXT NOT NULL,
        memory_id TEXT NOT NULL,
        position INTEGER NOT NULL,
        role TEXT NOT NULL DEFAULT 'event',
        timestamp TEXT NOT NULL,
        PRIMARY KEY (episode_id, position),
        FOREIGN KEY (episode_id) REFERENCES episodes(id) ON DELETE CASCADE,
        FOREIGN KEY (memory_id) REFERENCES memory_nodes(id) ON DELETE CASCADE
    );
    CREATE TABLE IF NOT EXISTS audit_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL DEFAULT (datetime('now')),
        event_type TEXT NOT NULL,
        actor_agent_id TEXT,
        target_memory_id TEXT,
        old_value TEXT,
        new_value TEXT,
        details_json TEXT NOT NULL DEFAULT '{}'
    );
    CREATE TABLE IF NOT EXISTS dream_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        cycle_id TEXT,
        agent_id TEXT,
        phase TEXT NOT NULL,
        started_at TEXT NOT NULL,
        completed_at TEXT
    );
    CREATE TABLE IF NOT EXISTS memory_versions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        memory_id TEXT NOT NULL,
        content TEXT NOT NULL,
        tags_json TEXT NOT NULL DEFAULT '[]',
        salience REAL NOT NULL,
        visibility TEXT NOT NULL,
        edited_by TEXT,
        edited_at TEXT NOT NULL,
        change_note TEXT
    );
    CREATE TABLE IF NOT EXISTS schema_version (
        version INTEGER PRIMARY KEY,
        applied_at TEXT NOT NULL,
        description TEXT
    );
    INSERT INTO schema_version (version, applied_at, description)
    VALUES (7, datetime('now'), 'Initial CerebroCortex schema');
    "#;

    fn seed_python_db(path: &std::path::Path) {
        let conn = Connection::open(path).unwrap();
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=OFF;")
            .unwrap();
        conn.execute_batch(PYTHON_SCHEMA).unwrap();

        // Insert a memory
        conn.execute(
            "INSERT INTO memory_nodes (id, content, memory_type, layer, salience, tags_json, \
             agent_id, visibility, conversation_thread, valence, arousal, access_count, \
             access_timestamps_json, stability, difficulty, metadata_json, created_at, last_accessed_at) \
             VALUES (?1, ?2, 'semantic', 'working', 0.8, '[\"rust\",\"migration\"]', \
             'FORGE', 'shared', NULL, 'positive', 0.7, 3, '[1700000000.0,1700001000.0,1700002000.0]', 5.0, 4.0, '{\"foo\":\"bar\"}', \
             '2026-01-01T00:00:00Z', '2026-01-02T00:00:00Z')",
            rusqlite::params!["mem_test_migrate_001", "test memory content about Rust migration"],
        ).unwrap();

        // Insert a second memory
        conn.execute(
            "INSERT INTO memory_nodes (id, content, memory_type, layer, salience, tags_json, \
             agent_id, visibility, valence, arousal, created_at) \
             VALUES ('mem_test_migrate_002', 'second memory for link test', 'episodic', 'long_term', \
             0.9, '[]', 'FORGE', 'private', 'neutral', 0.5, '2026-01-01T01:00:00Z')",
            [],
        ).unwrap();

        // Insert a link
        conn.execute(
            "INSERT INTO associative_links (id, source_id, target_id, link_type, weight, \
             activation_count, created_at, last_activated) \
             VALUES ('lnk_001', 'mem_test_migrate_001', 'mem_test_migrate_002', \
             'semantic', 0.75, 2, '2026-01-01T00:01:00Z', '2026-01-02T00:00:00Z')",
            [],
        )
        .unwrap();

        // Insert an agent
        conn.execute(
            "INSERT INTO agents (id, display_name, generation, color, symbol, registered_at) \
             VALUES ('FORGE', 'Forge Agent', 1, '#B7410E', '⚒', '2026-01-01T00:00:00Z')",
            [],
        )
        .unwrap();

        // Insert an episode
        conn.execute(
            "INSERT INTO episodes (id, title, agent_id, session_id, started_at, created_at) \
             VALUES ('ep_001', 'Test episode', 'FORGE', 'sess_001', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
            [],
        ).unwrap();

        // Insert an episode step
        conn.execute(
            "INSERT INTO episode_steps (episode_id, memory_id, position, role, timestamp) \
             VALUES ('ep_001', 'mem_test_migrate_001', 0, 'event', '2026-01-01T00:00:00Z')",
            [],
        )
        .unwrap();

        conn.execute_batch("PRAGMA foreign_keys=ON;").unwrap();
    }

    #[tokio::test]
    async fn migration_reads_python_memories() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("cerebro.db");

        // Create a Python-schema DB with seed data
        seed_python_db(&db_path);

        // Open with Rust SqliteStore — triggers auto-migration
        let store = SqliteStore::open(&db_path).await.unwrap();

        // Verify both memories are readable
        let id1 = MemoryId("mem_test_migrate_001".into());
        let mem = store
            .get_memory(&id1, &VisibilityScope::global())
            .await
            .unwrap()
            .expect("migrated memory should be retrievable");
        assert_eq!(mem.content, "test memory content about Rust migration");
        assert_eq!(mem.salience, 0.8);
        assert_eq!(mem.access_count, 3);
        assert_eq!(mem.tags, vec!["rust".to_string(), "migration".to_string()]);
        assert!((mem.strength.stability - 5.0).abs() < 1e-6);

        let id2 = MemoryId("mem_test_migrate_002".into());
        let mem2 = store
            .get_memory(&id2, &VisibilityScope::global())
            .await
            .unwrap()
            .expect("second migrated memory should be retrievable");
        assert_eq!(mem2.content, "second memory for link test");

        // Verify link was migrated
        let links = store.list_links_from(&id1).await.unwrap();
        assert!(!links.is_empty(), "link should have been migrated");
        assert_eq!(links[0].link_type, cerebro::types::LinkType::Semantic);
        assert!((links[0].weight - 0.75).abs() < 1e-6);

        // Verify migration is idempotent — re-opening should not error
        drop(store);
        SqliteStore::open(&db_path).await.unwrap();
    }

    #[tokio::test]
    async fn second_open_reaps_all_python_orphan_tables() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("cerebro.db");
        seed_python_db(&db_path);

        // First open migrates; the Python originals + _py_* renames survive it
        // (deliberate: the fallback holds through the migration boot itself).
        let store = SqliteStore::open(&db_path).await.unwrap();
        drop(store);

        // Second open runs the reap. Regression (FK edge): `episode_steps`
        // declares an FK to `memory_nodes`, and with foreign_keys=ON the drop
        // of `_py_episodes` errored "no such table: memory_nodes" mid-batch —
        // stranding the remaining _py_* tables forever (the has_py probe skips
        // once memory_nodes is gone). The reap must run with FKs off.
        let store = SqliteStore::open(&db_path).await.unwrap();
        drop(store);

        let conn = rusqlite::Connection::open(&db_path).unwrap();
        let leftovers: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND \
             (name LIKE '\\_py\\_%' ESCAPE '\\' OR name IN ('memory_nodes','associative_links'))",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            leftovers, 0,
            "all Python orphan tables must be reaped on the second open"
        );

        // And the migrated data is still intact afterwards.
        let store = SqliteStore::open(&db_path).await.unwrap();
        let mem = store
            .get_memory(
                &MemoryId("mem_test_migrate_001".into()),
                &VisibilityScope::global(),
            )
            .await
            .unwrap();
        assert!(mem.is_some(), "migrated memory must survive the reap");
    }

    #[tokio::test]
    async fn migration_preserves_enum_strings() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("cerebro.db");
        seed_python_db(&db_path);
        let store = SqliteStore::open(&db_path).await.unwrap();

        let id1 = MemoryId("mem_test_migrate_001".into());
        let mem = store
            .get_memory(&id1, &VisibilityScope::global())
            .await
            .unwrap()
            .unwrap();

        // Python stores "semantic"/"working"/"shared"/"positive" — Rust must parse them correctly
        assert_eq!(mem.memory_type, cerebro::types::MemoryType::Semantic);
        assert_eq!(mem.layer, cerebro::types::MemoryLayer::Working);
        assert_eq!(mem.visibility, cerebro::types::Visibility::Shared);

        let id2 = MemoryId("mem_test_migrate_002".into());
        let mem2 = store
            .get_memory(&id2, &VisibilityScope::global())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(mem2.memory_type, cerebro::types::MemoryType::Episodic);
        assert_eq!(mem2.layer, cerebro::types::MemoryLayer::LongTerm);
        assert_eq!(mem2.visibility, cerebro::types::Visibility::Private);
    }
}

// =============================================================================
// find_by_tags — exact-tag provenance lookup (colony-federation Slice 4)
// =============================================================================

#[cfg(test)]
mod find_by_tags {
    use cerebro::{config::Config, cortex::CerebroCortex, types::VisibilityScope};
    use tempfile::TempDir;

    async fn make_cortex() -> (CerebroCortex, TempDir) {
        let dir = TempDir::new().unwrap();
        let config = Config {
            db_path: dir.path().join("test.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let cortex = CerebroCortex::new(config).await.unwrap();
        (cortex, dir)
    }

    #[tokio::test]
    async fn finds_by_exact_tags_and_requires_all() {
        let (cortex, _dir) = make_cortex().await;
        let imported = cortex
            .remember(
                "a federated calibration memory from a peer node",
                None,
                Some(vec![
                    "colony".into(),
                    "from:apex1".into(),
                    "origin:mem_x".into(),
                ]),
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        cortex
            .remember(
                "another memory from the same peer, different origin",
                None,
                Some(vec![
                    "colony".into(),
                    "from:apex1".into(),
                    "origin:mem_y".into(),
                ]),
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();

        let storage = cortex.storage.read().await;
        // Both provenance tags → exactly the one import.
        let hits = storage
            .sqlite
            .find_by_tags(
                &VisibilityScope::global(),
                &["from:apex1".into(), "origin:mem_x".into()],
                10,
            )
            .await
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, imported.id);
        // Per-peer sweep: one tag → both.
        let hits = storage
            .sqlite
            .find_by_tags(&VisibilityScope::global(), &["from:apex1".into()], 10)
            .await
            .unwrap();
        assert_eq!(hits.len(), 2);
        // A tag that exists nowhere → empty; exactness: substring must NOT match.
        assert!(
            storage
                .sqlite
                .find_by_tags(&VisibilityScope::global(), &["from:apex".into()], 10,)
                .await
                .unwrap()
                .is_empty(),
            "exact tag match, not substring"
        );
        assert!(
            storage
                .sqlite
                .find_by_tags(&VisibilityScope::global(), &[], 10,)
                .await
                .unwrap()
                .is_empty(),
            "empty tags → empty, no full scan"
        );
    }
}

// ===========================================================================
// Micro-JEPA J1 Gate — Persistence & Cross-Process Hot-Reload (`J-S1` / `PF-07`)
// ===========================================================================
mod jepa_j1_storage {
    use cerebro::{
        config::{Config, JepaConfig, EMBEDDING_DIM},
        jepa::{
            JepaModelRecord, MicroJepaPredictor, TransitionCondition, ARCH_VERSION_ASSOCIATIVE,
            MODEL_KEY_ASSOCIATIVE,
        },
        models::AssociativeLink,
        types::{LinkType, MemoryType, VisibilityScope},
        CerebroCortex,
    };
    use chrono::Utc;
    use tempfile::TempDir;

    #[tokio::test]
    async fn jepa_sqlite_roundtrip_and_cross_process_hot_reload() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("jepa_j1.db");
        let base_cfg = Config {
            db_path: db_path.clone(),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let jepa_cfg = JepaConfig {
            enabled: true,
            min_steps: 10,
            ..JepaConfig::default()
        };

        // Process A (e.g. cerebro-mcp running dream_run) and Process B (e.g. cerebro-api serving recall)
        let proc_a = CerebroCortex::new_with_jepa(base_cfg.clone(), jepa_cfg.clone())
            .await
            .unwrap();
        let proc_b = CerebroCortex::new_with_jepa(base_cfg, jepa_cfg)
            .await
            .unwrap();

        assert!(proc_b.jepa_snapshot().ready_associative(10).is_none());

        // Seed two memories in Process A so we can ALSO test the J-S1 `associate()` race!
        let m1 = proc_a
            .remember(
                "first memory for cross-process jepa sync check",
                Some(MemoryType::Semantic),
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        let m2 = proc_a
            .remember(
                "second memory for cross-process jepa sync check",
                Some(MemoryType::Semantic),
                None,
                None,
                VisibilityScope::global(),
            )
            .await
            .unwrap();

        // Process A saves a trained MicroJepaPredictor (`step_count = 48`) to SQLite.
        let predictor = MicroJepaPredictor::new_default(2026);
        let rec = JepaModelRecord {
            model_key: MODEL_KEY_ASSOCIATIVE.to_string(),
            embed_model_id: cerebro::config::EMBED_MODEL.to_string(),
            embed_dim: EMBEDDING_DIM,
            arch_version: ARCH_VERSION_ASSOCIATIVE,
            step_count: 48,
            ema_loss: 1.25,
            ema_surprise: 0.31,
            var_surprise: 0.03,
            weights_blob: predictor.to_cjep_bytes(),
            updated_at: Utc::now().to_rfc3339(),
        };
        proc_a
            .storage
            .read()
            .await
            .sqlite
            .save_jepa_model(&rec)
            .await
            .unwrap();

        // J-S1 torture test: Process B runs `associate()` FIRST (which calls `storage.refresh_graph()`
        // directly and advances `graph_data_version`), then runs `refresh_graph_if_stale()`.
        // Process B MUST still detect `pending_jepa_reload` and hot-load step_count=48!
        proc_b
            .associate(
                m1.id.clone(),
                m2.id.clone(),
                AssociativeLink {
                    source_id: m1.id,
                    target_id: m2.id,
                    link_type: LinkType::Causal,
                    weight: 0.7,
                    created_at: Utc::now(),
                    last_traversed: None,
                    traversal_count: 0,
                },
            )
            .await
            .unwrap();

        proc_b.refresh_graph_if_stale().await.unwrap();
        let snap = proc_b
            .jepa_snapshot()
            .ready_associative(10)
            .expect("Process B must hot-reload associative_v1 after foreign commit");
        assert_eq!(snap.step_count, 48);

        let mut sx = vec![0.0f32; EMBEDDING_DIM];
        sx[0] = 1.0;
        assert_eq!(
            snap.predictor.predict(&sx, TransitionCondition::CausalLink),
            predictor.predict(&sx, TransitionCondition::CausalLink)
        );
    }
}

// ===========================================================================
// Micro-JEPA J2 Gate — Cold-Entry Recall, Scope Isolation & Offline REM
// ===========================================================================
mod jepa_j2_recall_and_rem {
    use cerebro::{
        config::{Config, JepaConfig, EMBEDDING_DIM},
        models::AssociativeLink,
        types::{AgentId, LinkType, MemoryLayer, MemoryType, Visibility, VisibilityScope},
        CerebroCortex,
    };
    use chrono::Utc;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use tempfile::TempDir;

    fn unit_axis(axis: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; EMBEDDING_DIM];
        v[axis] = 1.0;
        v
    }

    fn blend_unit(a_axis: usize, w_a: f32, b_axis: usize, w_b: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; EMBEDDING_DIM];
        v[a_axis] = w_a;
        v[b_axis] = w_b;
        cerebro::jepa::l2_normalize_checked(&v).unwrap()
    }

    #[tokio::test]
    async fn jepa_cold_entry_recall_and_visibility_isolation() {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            db_path: dir.path().join("jepa_j2.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let jepa_cfg = JepaConfig {
            enabled: true,
            min_steps: 3,
            recall_seeds_per_head: 3,
            ..JepaConfig::default()
        };
        let cortex =
            std::sync::Arc::new(CerebroCortex::new_with_jepa(cfg, jepa_cfg).await.unwrap());

        let alice = VisibilityScope::for_agent(AgentId("ALICE".into()));
        let bob = VisibilityScope::for_agent(AgentId("BOB".into()));

        // Store causal transitions mapping symptom region `axis 0` -> root-cause fix `axis 1` (orthogonal!).
        // Neither text shares any keywords with our query string "totally_unmatched_query_token".
        let sym_vec = unit_axis(0);
        let fix_vec = unit_axis(1);

        let ep_id = "ep_jepa_cold";
        cortex
            .storage
            .read()
            .await
            .sqlite
            .create_episode(ep_id, Some("jepa cold entry training"), Some("BOB"), None)
            .await
            .unwrap();

        let mut rng = StdRng::seed_from_u64(404);
        let mut target_fix_id = None;

        // 8 consistent symptom -> fix pairs + 12 orthogonal distractor pairs for InfoNCE negatives.
        for idx in 0..8 {
            let mut sx = sym_vec.clone();
            sx[10 + idx] = 0.04;
            let sx = cerebro::jepa::l2_normalize_checked(&sx).unwrap();

            let mut sy = fix_vec.clone();
            sy[30 + idx] = 0.04;
            let sy = cerebro::jepa::l2_normalize_checked(&sy).unwrap();

            let m_sym = cortex
                .remember(
                    format!("observed latency spike alpha variant {idx} on gateway"),
                    Some(MemoryType::Episodic),
                    None,
                    Some(0.8),
                    bob.clone(),
                )
                .await
                .unwrap();
            let m_fix = cortex
                .remember(
                    format!("adjusted epoll backlog sysctl knob revision {idx}"),
                    Some(MemoryType::Semantic),
                    None,
                    Some(0.9),
                    bob.clone(),
                )
                .await
                .unwrap();
            if idx == 0 {
                target_fix_id = Some(m_fix.id.clone());
            }

            {
                let storage = cortex.storage.read().await;
                storage
                    .vector
                    .store_raw_embedding(&m_sym.id, &sx)
                    .await
                    .unwrap();
                storage
                    .vector
                    .store_raw_embedding(&m_fix.id, &sy)
                    .await
                    .unwrap();
                storage
                    .sqlite
                    .add_episode_step(ep_id, None, "step", Some(&m_sym.id.0))
                    .await
                    .unwrap();
                storage
                    .sqlite
                    .add_episode_step(ep_id, None, "step", Some(&m_fix.id.0))
                    .await
                    .unwrap();
            }
            cortex
                .associate(
                    m_sym.id.clone(),
                    m_fix.id.clone(),
                    AssociativeLink::new(m_sym.id, m_fix.id, LinkType::Causal, 0.9),
                )
                .await
                .unwrap();
        }

        for idx in 0..12 {
            let rx: Vec<f32> = (0..EMBEDDING_DIM)
                .map(|d| if d < 4 { 0.0 } else { rng.gen_range(-1.0..1.0) })
                .collect();
            let ry: Vec<f32> = (0..EMBEDDING_DIM)
                .map(|d| if d < 4 { 0.0 } else { rng.gen_range(-1.0..1.0) })
                .collect();
            let rx = cerebro::jepa::l2_normalize_checked(&rx).unwrap();
            let ry = cerebro::jepa::l2_normalize_checked(&ry).unwrap();
            let mx = cortex
                .remember(
                    format!("background distractor context item {idx} unrelated"),
                    Some(MemoryType::Semantic),
                    None,
                    Some(0.6),
                    bob.clone(),
                )
                .await
                .unwrap();
            let my = cortex
                .remember(
                    format!("background distractor outcome item {idx} unrelated"),
                    Some(MemoryType::Semantic),
                    None,
                    Some(0.6),
                    bob.clone(),
                )
                .await
                .unwrap();
            {
                let storage = cortex.storage.read().await;
                storage
                    .vector
                    .store_raw_embedding(&mx.id, &rx)
                    .await
                    .unwrap();
                storage
                    .vector
                    .store_raw_embedding(&my.id, &ry)
                    .await
                    .unwrap();
            }
            cortex
                .associate(
                    mx.id.clone(),
                    my.id.clone(),
                    AssociativeLink::new(mx.id, my.id, LinkType::Causal, 0.8),
                )
                .await
                .unwrap();
        }

        cortex
            .storage
            .read()
            .await
            .sqlite
            .end_episode(ep_id, Some("closed for SWS consolidation"))
            .await
            .unwrap();

        // Plant an unlinked "cold island" fix memory right at `fix_vec` (0 graph edges!)
        // AND plant ALICE's Private secret memory ALSO right at `fix_vec` (`jepa_visibility_isolation`).
        let cold_island_fix = cortex
            .remember(
                "isolated cold island fix record without graph edges",
                Some(MemoryType::Semantic),
                None,
                Some(0.92),
                bob.clone(),
            )
            .await
            .unwrap();
        let alice_private_at_pred = cortex
            .remember_with_visibility(
                "alice top secret private credential rotation procedure",
                Some(MemoryType::Semantic),
                None,
                Some(0.99),
                alice.clone(),
                Some(Visibility::Private),
            )
            .await
            .unwrap();
        {
            let storage = cortex.storage.read().await;
            storage
                .vector
                .store_raw_embedding(&cold_island_fix.id, &fix_vec)
                .await
                .unwrap();
            storage
                .vector
                .store_raw_embedding(&alice_private_at_pred.id, &fix_vec)
                .await
                .unwrap();
        }

        // Run 3 Dream consolidation cycles (`max_llm_calls = 0`, 100% offline!) so Phase 1 trains `associative_v1`.
        for _ in 0..3 {
            let rep = cortex
                .dream
                .run_cycle(bob.clone(), std::sync::Arc::clone(&cortex), 0)
                .await
                .unwrap();
            assert!(rep.success);
        }
        let jepa_st = cortex
            .jepa_snapshot()
            .ready_associative(3)
            .expect("Dream Phase 1 must train and publish associative_v1");
        assert!(jepa_st.step_count >= 3);

        // Query with `sym_vec` (`cos(sym_vec, fix_vec) == 0.0`!) and a non-matching text string:
        // Channel A only sees `sym_vec` neighbors (none of which link to `cold_island_fix`),
        // whereas Channel B predicts `fix_vec` and directly seeds `cold_island_fix`!
        let (hits, trace) = cortex
            .recall_with_embedding("zz_nonmatching_token_zz", Some(&sym_vec), 15, bob.clone())
            .await
            .unwrap();

        let hit_ids: Vec<&str> = hits.iter().map(|(n, _)| n.id.0.as_str()).collect();
        assert!(
            hit_ids.contains(&cold_island_fix.id.0.as_str())
                || hit_ids.contains(&target_fix_id.unwrap().0.as_str()),
            "Channel B phantom-hop must recall orthogonal fix memory; got {hit_ids:?}"
        );
        assert!(
            !trace.jepa_seeds.is_empty(),
            "RecallTrace.jepa_seeds must record Channel B phantom-hop seeds"
        );

        // Gate J2 (`jepa_visibility_isolation`): BOB must NEVER receive ALICE's Private memory
        // sitting at the exact predicted coordinate `fix_vec`!
        assert!(
            !hit_ids.contains(&alice_private_at_pred.id.0.as_str()),
            "Private memory of Alice at predicted coordinate must never leak to Bob"
        );
        assert!(
            trace
                .jepa_seeds
                .iter()
                .all(|(id, _)| *id != alice_private_at_pred.id),
            "Private memory of Alice must never appear in RecallTrace.jepa_seeds"
        );
        assert!(
            trace
                .activated
                .iter()
                .all(|(id, _)| *id != alice_private_at_pred.id),
            "Private memory of Alice must never appear in RecallTrace.activated"
        );
    }

    #[tokio::test]
    async fn jepa_offline_rem_mints_decay_safe_non_sensory_bridges() {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            db_path: dir.path().join("jepa_rem.db"),
            anthropic_key: None, // ZERO LLM key!
            embed_model: "".into(),
        };
        let jepa_cfg = JepaConfig {
            enabled: true,
            min_steps: 1,
            offline_rem: true,
            ..JepaConfig::default()
        };
        let cortex =
            std::sync::Arc::new(CerebroCortex::new_with_jepa(cfg, jepa_cfg).await.unwrap());
        let scope = VisibilityScope::for_agent(AgentId("FORGE".into()));

        // Train a predictor so `sa -> mid_vec` (CausalLink) and `mid_vec -> sb` (AnalogicalBridge),
        // where `sb` has surface cosine `cos(sa, sb) == 0.35` (inside `[0.10, 0.55]`),
        // `mid_vec` is orthogonal to both (`cos == 0.0` so in-batch InfoNCE negatives never cross-repel),
        // and 2-hop latent convergence `cos(s2_pred, sb) >= 0.85` (`>= 0.72`).
        let sa = unit_axis(0);
        let mid_vec = unit_axis(1);
        let sb = blend_unit(0, 0.35, 2, 0.9367);

        let mut trained_pred = cerebro::jepa::MicroJepaPredictor::new_default(2026);
        let mut samples = Vec::new();
        samples.push(
            cerebro::jepa::TrainSample::sanitized(
                &sa,
                cerebro::jepa::TransitionCondition::CausalLink,
                &mid_vec,
                1.5,
                EMBEDDING_DIM,
            )
            .unwrap(),
        );
        samples.push(
            cerebro::jepa::TrainSample::sanitized(
                &mid_vec,
                cerebro::jepa::TransitionCondition::AnalogicalBridge,
                &sb,
                1.5,
                EMBEDDING_DIM,
            )
            .unwrap(),
        );
        for i in 0..10 {
            let d1 = unit_axis(10 + i);
            let d2 = unit_axis(30 + i);
            samples.push(
                cerebro::jepa::TrainSample::sanitized(
                    &d1,
                    cerebro::jepa::TransitionCondition::TemporalNext,
                    &d2,
                    0.8,
                    EMBEDDING_DIM,
                )
                .unwrap(),
            );
        }
        cerebro::jepa::train_epochs(&mut trained_pred, &samples, 160, 12, 8e-3, 1e-4, 55).unwrap();

        let best_2hop_cos = trained_pred
            .predict(&sa, cerebro::jepa::TransitionCondition::CausalLink)
            .into_iter()
            .flat_map(|h1| {
                trained_pred.predict(&h1, cerebro::jepa::TransitionCondition::AnalogicalBridge)
            })
            .map(|s2| cerebro::storage::vector::cosine(&s2, &sb))
            .fold(-1.0f32, f32::max);
        assert!(
            best_2hop_cos >= 0.80,
            "2-hop latent rollout must converge to sb >= 0.80, got {best_2hop_cos:.4}"
        );

        let rec = cerebro::jepa::JepaModelRecord {
            model_key: cerebro::jepa::MODEL_KEY_ASSOCIATIVE.to_string(),
            embed_model_id: cerebro::config::EMBED_MODEL.to_string(),
            embed_dim: EMBEDDING_DIM,
            arch_version: cerebro::jepa::ARCH_VERSION_ASSOCIATIVE,
            step_count: 120,
            ema_loss: 0.8,
            ema_surprise: 0.30,
            var_surprise: 0.03,
            weights_blob: trained_pred.to_cjep_bytes(),
            updated_at: Utc::now().to_rfc3339(),
        };
        cortex
            .storage
            .read()
            .await
            .sqlite
            .save_jepa_model(&rec)
            .await
            .unwrap();
        cortex
            .publish_associative_jepa(
                cerebro::jepa::AssociativeJepaState::from_record(&rec).unwrap(),
            )
            .await;

        // Distinct emotional valences + distinct vocabulary so `auto_link` leaves `mem_a` and `mem_b` disconnected!
        let mem_a = cortex
            .remember(
                "excellent breakthrough solved alpha subsystem throughput",
                Some(MemoryType::Semantic),
                None,
                Some(0.85),
                scope.clone(),
            )
            .await
            .unwrap();
        let mem_b = cortex
            .remember(
                "terrible crash failure inside zeta telemetry collector",
                Some(MemoryType::Semantic),
                None,
                Some(0.85),
                scope.clone(),
            )
            .await
            .unwrap();
        // Sensory decoy right at `sb` (`salience = 0.15` -> `MemoryLayer::Sensory`, neutral valence) — MUST NOT be linked (`PF-03`)!
        let mem_sensory = cortex
            .remember(
                "routine status tick counter nominal reading",
                Some(MemoryType::Episodic),
                None,
                Some(0.15),
                scope.clone(),
            )
            .await
            .unwrap();
        assert_eq!(mem_sensory.layer, MemoryLayer::Sensory);
        assert!(
            !cortex
                .storage
                .read()
                .await
                .sqlite
                .has_link_between(&mem_a.id, &mem_b.id)
                .await
                .unwrap(),
            "precondition: mem_a and mem_b start disconnected"
        );

        {
            let storage = cortex.storage.read().await;
            storage
                .vector
                .store_raw_embedding(&mem_a.id, &sa)
                .await
                .unwrap();
            storage
                .vector
                .store_raw_embedding(&mem_b.id, &sb)
                .await
                .unwrap();
            storage
                .vector
                .store_raw_embedding(&mem_sensory.id, &sb)
                .await
                .unwrap();
        }

        // Run Dream cycle with 0 LLM calls (`max_llm_calls = 0`, no API key).
        let report = cortex
            .dream
            .run_cycle(scope.clone(), std::sync::Arc::clone(&cortex), 0)
            .await
            .unwrap();
        assert_eq!(report.total_llm_calls, 0);

        let rem_phase = report
            .phases
            .iter()
            .find(|p| p.phase == "rem_recombination")
            .unwrap();
        assert!(
            rem_phase.offline_rem_bridges >= 1 && rem_phase.links_created >= 1,
            "Offline REM must mint at least 1 bridge without an LLM, got {rem_phase:?}"
        );

        let storage = cortex.storage.read().await;
        assert!(
            storage
                .sqlite
                .has_link_between(&mem_a.id, &mem_b.id)
                .await
                .unwrap(),
            "Offline REM must link anchor A to non-obvious target B"
        );
        assert!(
            !storage
                .sqlite
                .has_link_between(&mem_a.id, &mem_sensory.id)
                .await
                .unwrap(),
            "PF-03: Offline REM must never link Sensory memories"
        );

        // PF-03: verify minted REM link stamps `last_traversed: Some(_)` and conservative `weight == 0.28`.
        let all_links = storage.sqlite.list_all_links().await.unwrap();
        let minted = all_links
            .iter()
            .find(|l| {
                (l.source_id == mem_a.id && l.target_id == mem_b.id)
                    || (l.source_id == mem_b.id && l.target_id == mem_a.id)
            })
            .expect("minted REM link present in SQLite");
        assert!(
            minted.last_traversed.is_some(),
            "PF-03: tentative REM bridge must stamp last_traversed so spreading decay ticks immediately"
        );
        assert!((minted.weight - 0.28).abs() < 1e-5);
    }
}

// ============================================================================
// Gate J3: Predictive-Coding Surprise (`thalamus`/`amygdala`) & Anticipatory Intentions (`prefrontal`)
// ============================================================================
mod jepa_j3_surprise_and_intentions {
    use cerebro::{
        config::{Config, JepaConfig, EMBEDDING_DIM},
        types::{AgentId, MemoryType, Visibility, VisibilityScope},
        CerebroCortex,
    };
    use chrono::Utc;
    use tempfile::TempDir;

    fn unit_axis(axis: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; EMBEDDING_DIM];
        v[axis] = 1.0;
        v
    }

    async fn install_trained_temporal_predictor(
        cortex: &CerebroCortex,
        from_vec: &[f32],
        to_vec: &[f32],
    ) {
        let mut pred = cerebro::jepa::MicroJepaPredictor::new_default(2026);
        let mut samples = Vec::new();
        samples.push(
            cerebro::jepa::TrainSample::sanitized(
                from_vec,
                cerebro::jepa::TransitionCondition::TemporalNext,
                to_vec,
                1.5,
                EMBEDDING_DIM,
            )
            .unwrap(),
        );
        for i in 0..10 {
            let d1 = unit_axis(20 + i);
            let d2 = unit_axis(40 + i);
            samples.push(
                cerebro::jepa::TrainSample::sanitized(
                    &d1,
                    cerebro::jepa::TransitionCondition::TemporalNext,
                    &d2,
                    0.8,
                    EMBEDDING_DIM,
                )
                .unwrap(),
            );
        }
        cerebro::jepa::train_epochs(&mut pred, &samples, 160, 11, 8e-3, 1e-4, 99).unwrap();

        let best_cos = pred
            .predict(from_vec, cerebro::jepa::TransitionCondition::TemporalNext)
            .iter()
            .map(|h| cerebro::storage::vector::cosine(h, to_vec))
            .fold(-1.0f32, f32::max);
        assert!(
            best_cos >= 0.88,
            "temporal predictor must converge >= 0.88, got {best_cos:.4}"
        );

        let rec = cerebro::jepa::JepaModelRecord {
            model_key: cerebro::jepa::MODEL_KEY_ASSOCIATIVE.to_string(),
            embed_model_id: cerebro::config::EMBED_MODEL.to_string(),
            embed_dim: EMBEDDING_DIM,
            arch_version: cerebro::jepa::ARCH_VERSION_ASSOCIATIVE,
            step_count: 150,
            ema_loss: 0.5,
            ema_surprise: 0.18,
            var_surprise: 0.01,
            weights_blob: pred.to_cjep_bytes(),
            updated_at: Utc::now().to_rfc3339(),
        };
        cortex
            .storage
            .read()
            .await
            .sqlite
            .save_jepa_model(&rec)
            .await
            .unwrap();
        cortex
            .publish_associative_jepa(
                cerebro::jepa::AssociativeJepaState::from_record(&rec).unwrap(),
            )
            .await;
    }

    #[tokio::test]
    async fn jepa_surprise_salience() {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            db_path: dir.path().join("jepa_surprise.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let jepa_cfg = JepaConfig {
            enabled: true,
            min_steps: 32,
            surprise_gain: 0.18,
            ..JepaConfig::default()
        };
        let cortex = CerebroCortex::new_with_jepa(cfg, jepa_cfg).await.unwrap();
        let scope_pred = VisibilityScope::for_agent(AgentId("AGENT_PRED".into()));
        let scope_anom = VisibilityScope::for_agent(AgentId("AGENT_ANOM".into()));

        let ctx_vec = unit_axis(0);
        let expected_next = unit_axis(1);
        let anomalous_vec = unit_axis(2);
        install_trained_temporal_predictor(&cortex, &ctx_vec, &expected_next).await;

        // Warm up 4 predictable trajectory steps for both agents.
        for idx in 0..4 {
            cortex
                .remember_with_embedding(
                    format!("routine pipeline stage checkpoint {idx} alpha"),
                    Some(MemoryType::Episodic),
                    None,
                    None,
                    scope_pred.clone(),
                    ctx_vec.clone(),
                )
                .await
                .unwrap();
            cortex
                .remember_with_embedding(
                    format!("routine pipeline stage checkpoint {idx} beta"),
                    Some(MemoryType::Episodic),
                    None,
                    None,
                    scope_anom.clone(),
                    ctx_vec.clone(),
                )
                .await
                .unwrap();
        }

        // Identical neutral vocabulary & length so Thalamus/Amygdala text heuristics match 1:1.
        let predictable = cortex
            .remember_with_embedding(
                "neutral routine telemetry reading alpha",
                Some(MemoryType::Episodic),
                None,
                None,
                scope_pred.clone(),
                expected_next.clone(),
            )
            .await
            .unwrap();
        let anomalous = cortex
            .remember_with_embedding(
                "neutral routine telemetry reading omega",
                Some(MemoryType::Episodic),
                None,
                None,
                scope_anom.clone(),
                anomalous_vec.clone(),
            )
            .await
            .unwrap();

        assert!(
            anomalous.salience > predictable.salience + 0.12,
            "anomalous input must earn measurably higher salience: anom={} vs pred={}",
            anomalous.salience,
            predictable.salience
        );
        assert!(
            anomalous.emotional_intensity > predictable.emotional_intensity + 0.20,
            "anomalous input must earn higher arousal: anom={} vs pred={}",
            anomalous.emotional_intensity,
            predictable.emotional_intensity
        );
        assert!(
            anomalous.strength.stability > predictable.strength.stability,
            "PF-06: higher surprise salience must re-derive stronger initial FSRS stability"
        );
        let z_anom = anomalous.metadata["jepa_surprise_z"].as_f64().unwrap();
        let z_pred = predictable.metadata["jepa_surprise_z"].as_f64().unwrap();
        assert!(
            z_anom > 1.5 && z_pred < 0.0,
            "z_anom={z_anom}, z_pred={z_pred}"
        );

        // PF-06: explicit caller salience MUST be preserved verbatim even under high surprise!
        let explicit = cortex
            .remember_with_embedding(
                "neutral routine telemetry reading explicit pin",
                Some(MemoryType::Episodic),
                None,
                Some(0.42),
                scope_anom,
                anomalous_vec,
            )
            .await
            .unwrap();
        assert!(
            (explicit.salience - 0.42).abs() < 1e-5,
            "PF-06: explicit caller salience must never be overwritten by JEPA surprise"
        );
    }

    #[tokio::test]
    async fn jepa_anticipatory_intentions_and_scope_isolation() {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            db_path: dir.path().join("jepa_intentions.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let jepa_cfg = JepaConfig {
            enabled: true,
            min_steps: 32,
            ..JepaConfig::default()
        };
        let cortex = CerebroCortex::new_with_jepa(cfg, jepa_cfg).await.unwrap();
        let bob = VisibilityScope::for_agent(AgentId("BOB".into()));
        let alice = VisibilityScope::for_agent(AgentId("ALICE".into()));

        let pre_deploy_vec = unit_axis(0);
        let deploy_target_vec = unit_axis(1);
        install_trained_temporal_predictor(&cortex, &pre_deploy_vec, &deploy_target_vec).await;

        // Unresolved precondition intention at `deploy_target_vec` (`salience = 0.38`, below static 0.50 bootstrap floor).
        let active_intent = cortex
            .prefrontal
            .store_intention(
                &cortex,
                "rotate production gateway certificate before deployment",
                vec![],
                0.38,
                bob.clone(),
            )
            .await
            .unwrap();
        // Resolved decoy also at `deploy_target_vec` — must NOT surface.
        let resolved_decoy = cortex
            .prefrontal
            .store_intention(
                &cortex,
                "already completed staging smoke checklist item",
                vec![],
                0.90,
                bob.clone(),
            )
            .await
            .unwrap();
        cortex
            .prefrontal
            .resolve_intention(&cortex, &resolved_decoy.id.0, &bob)
            .await
            .unwrap();
        // Alice's Private intention also at `deploy_target_vec` — must NEVER leak to Bob!
        let alice_private = cortex
            .remember_with_visibility(
                "alice private prospective audit checklist item",
                Some(MemoryType::Prospective),
                Some(vec!["intention".into()]),
                Some(0.95),
                alice,
                Some(Visibility::Private),
            )
            .await
            .unwrap();

        {
            let storage = cortex.storage.read().await;
            for id in [&active_intent.id, &resolved_decoy.id, &alice_private.id] {
                storage
                    .vector
                    .store_raw_embedding(id, &deploy_target_vec)
                    .await
                    .unwrap();
            }
        }

        // Bob is currently at `pre_deploy_vec` (`cos(pre_deploy_vec, deploy_target_vec) == 0.0`!).
        cortex
            .remember_with_embedding(
                "finished pre-flight staging build verification",
                Some(MemoryType::Episodic),
                None,
                Some(0.7),
                bob.clone(),
                pre_deploy_vec,
            )
            .await
            .unwrap();

        let anticipated = cortex
            .prefrontal
            .find_anticipatory_intentions(&cortex, None, 0.80, 5, &bob)
            .await
            .unwrap();
        assert_eq!(anticipated.len(), 1);
        assert_eq!(anticipated[0].0.id, active_intent.id);
        assert!(anticipated[0].1 >= 0.85);

        // Also verify `cognitive_bootstrap` surfaces the 1-step anticipated precondition!
        let boot = cerebro::bootstrap::assemble_bootstrap(&cortex, "", "standard", 2000, bob)
            .await
            .unwrap();
        let block = boot["assembled_block"].as_str().unwrap_or("");
        assert!(
            block.contains("rotate production gateway certificate"),
            "bootstrap must surface 1-step anticipated intention; got:\n{block}"
        );
        assert!(!block.contains("alice private"));
    }
}

// ============================================================================
// Gate J4: Action-Conditioned `CerebellumPredictor`, Cross-Modal `vision_bridge_v1`, & Lucida Telemetry
// ============================================================================
mod jepa_j4_cerebellum_vision_and_telemetry {
    use cerebro::{
        config::{Config, JepaConfig, EMBEDDING_DIM},
        jepa::CLIP_EMBEDDING_DIM,
        types::{AgentId, MemoryType, VisibilityScope},
        CerebroCortex,
    };
    use tempfile::TempDir;

    fn axis(dim: usize, idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; dim];
        v[idx] = 1.0;
        v
    }

    #[tokio::test]
    async fn jepa_cerebellum_context_specialized_procedure_ranking() {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            db_path: dir.path().join("jepa_cereb.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let jepa_cfg = JepaConfig {
            enabled: true,
            min_steps: 4,
            ..JepaConfig::default()
        };
        let cortex =
            std::sync::Arc::new(CerebroCortex::new_with_jepa(cfg, jepa_cfg).await.unwrap());
        let scope = VisibilityScope::for_agent(AgentId("FORGE".into()));

        // Two rival procedures in the same `deploy-niche`:
        // - `proc_a` is the overall niche champion (more total wins), excelling in `ctx_linux`
        //   but reliably failing in `ctx_embedded`.
        // - `proc_b` is the sub-environment specialist for `ctx_embedded`.
        let proc_a = cortex
            .cerebellum
            .store_procedure(
                &cortex,
                "deploy release via systemd socket activation reload",
                vec!["deploy-niche".into()],
                0.80,
                vec![],
                scope.clone(),
            )
            .await
            .unwrap();
        let proc_b = cortex
            .cerebellum
            .store_procedure(
                &cortex,
                "deploy release via atomic A/B flash partition swap",
                vec!["deploy-niche".into()],
                0.78,
                vec![],
                scope.clone(),
            )
            .await
            .unwrap();

        let vec_proc_a = axis(EMBEDDING_DIM, 10);
        let vec_proc_b = axis(EMBEDDING_DIM, 11);
        let ctx_linux = axis(EMBEDDING_DIM, 0);
        let ctx_embedded = axis(EMBEDDING_DIM, 1);

        {
            let storage = cortex.storage.read().await;
            storage
                .vector
                .store_raw_embedding(&proc_a.id, &vec_proc_a)
                .await
                .unwrap();
            storage
                .vector
                .store_raw_embedding(&proc_b.id, &vec_proc_b)
                .await
                .unwrap();
        }

        // Record graded outcomes across both sub-environments (`proc_a` 6W/3L, `proc_b` 5W/3L -> near-tie Wilson, `proc_a` slightly higher overall).
        for _ in 0..6 {
            cortex
                .cerebellum
                .record_outcome_with_context(&cortex, &proc_a.id.0, true, &scope, Some(&ctx_linux))
                .await
                .unwrap();
        }
        for _ in 0..3 {
            cortex
                .cerebellum
                .record_outcome_with_context(
                    &cortex,
                    &proc_a.id.0,
                    false,
                    &scope,
                    Some(&ctx_embedded),
                )
                .await
                .unwrap();
            cortex
                .cerebellum
                .record_outcome_with_context(&cortex, &proc_b.id.0, false, &scope, Some(&ctx_linux))
                .await
                .unwrap();
        }
        for _ in 0..5 {
            cortex
                .cerebellum
                .record_outcome_with_context(
                    &cortex,
                    &proc_b.id.0,
                    true,
                    &scope,
                    Some(&ctx_embedded),
                )
                .await
                .unwrap();
        }

        // Run 4 offline Dream cycles so `skill_competition` trains `cerebellum_v1` to high confidence.
        for _ in 0..4 {
            let rep = cortex
                .dream
                .run_cycle(scope.clone(), std::sync::Arc::clone(&cortex), 0)
                .await
                .unwrap();
            assert!(rep.success);
        }
        let cereb_st = cortex
            .jepa_snapshot()
            .ready_cerebellum(4)
            .expect("skill_competition must train and publish cerebellum_v1");
        assert!(cereb_st.step_count >= 4);

        let tags = vec!["deploy-niche".to_string()];
        let in_linux = cortex
            .cerebellum
            .find_relevant_procedures_with_context(
                &cortex,
                &tags,
                &[],
                "",
                5,
                scope.clone(),
                Some(&ctx_linux),
            )
            .await
            .unwrap();
        assert_eq!(
            in_linux.procedures[0].id, proc_a.id,
            "proc_a must rank #1 in ctx_linux"
        );

        let in_embedded = cortex
            .cerebellum
            .find_relevant_procedures_with_context(
                &cortex,
                &tags,
                &[],
                "",
                5,
                scope,
                Some(&ctx_embedded),
            )
            .await
            .unwrap();
        assert_eq!(
            in_embedded.procedures[0].id, proc_b.id,
            "cerebellum_v1 must promote specialist proc_b to #1 in ctx_embedded"
        );
    }

    #[tokio::test]
    async fn jepa_vision_bridge_and_stats_telemetry_forward_compat() {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            db_path: dir.path().join("jepa_vision.db"),
            anthropic_key: None,
            embed_model: "".into(), // vision_embed = false (no 350 MB CLIP ONNX loaded!)
        };
        let jepa_cfg = JepaConfig {
            enabled: true,
            min_steps: 4,
            ..JepaConfig::default()
        };
        let cortex =
            std::sync::Arc::new(CerebroCortex::new_with_jepa(cfg, jepa_cfg).await.unwrap());
        let scope = VisibilityScope::for_agent(AgentId("FORGE".into()));

        let mut target_id = None;
        for idx in 0..8 {
            let text_vec = axis(EMBEDDING_DIM, idx);
            let clip_vec = axis(CLIP_EMBEDDING_DIM, 20 + idx);
            let node = cortex
                .remember(
                    format!("captured schematic diagram plate number {idx} from oscilloscope"),
                    Some(MemoryType::Episodic),
                    Some(vec!["vision".into()]),
                    Some(0.75),
                    scope.clone(),
                )
                .await
                .unwrap();
            if idx == 3 {
                target_id = Some(node.id.clone());
            }
            let storage = cortex.storage.read().await;
            storage
                .vector
                .store_raw_embedding(&node.id, &text_vec)
                .await
                .unwrap();
            storage
                .vector
                .store_vision_embedding(&node.id, &clip_vec, Some(&format!("/tmp/plate_{idx}.png")))
                .await
                .unwrap();
        }

        // Run 4 offline Dream cycles so Phase 1 trains `vision_bridge_v1` (`384 -> 512`).
        for _ in 0..4 {
            let rep = cortex
                .dream
                .run_cycle(scope.clone(), std::sync::Arc::clone(&cortex), 0)
                .await
                .unwrap();
            assert!(rep.success);
        }
        assert!(cortex.jepa_snapshot().ready_vision_bridge(4).is_some());

        let query_text_384 = axis(EMBEDDING_DIM, 3);
        let hits = cortex
            .search_vision_with_text_embedding(&query_text_384, 3, &scope)
            .await
            .unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].memory.id, target_id.unwrap());
        assert_eq!(hits[0].image_path.as_deref(), Some("/tmp/plate_3.png"));

        // J-S5: verify `memory_stats()` places `"jepa"` strictly at top level and keeps
        // every value inside `"by_type"` a strict integer count for `ui-slint` compatibility.
        let stats = cortex
            .storage
            .read()
            .await
            .sqlite
            .memory_stats()
            .await
            .unwrap();
        let by_type = stats["by_type"].as_object().expect("by_type object");
        for (k, v) in by_type {
            assert!(
                v.as_i64().is_some(),
                "J-S5: by_type['{k}'] must remain an integer count for ui-slint, got {v}"
            );
        }
        let jepa_models = stats["jepa"]["models"]
            .as_array()
            .expect("top-level jepa.models array");
        let vb_entry = jepa_models
            .iter()
            .find(|m| m["model_key"] == "vision_bridge_v1")
            .expect("jepa.models must report vision_bridge_v1 metadata without weights_blob");
        assert_eq!(
            vb_entry["arch_version"],
            cerebro::jepa::ARCH_VERSION_STIEFEL_BRIDGE,
            "vision_bridge_v1 must train as closed-form StiefelBridge (arch_version = 4)"
        );
        assert!(vb_entry["heldout_cosine"].as_f64().is_some());
        assert!(vb_entry["matched_decoder_sigma"].as_f64().is_some());

        // P2 (`D19`, `J-S5`): verify `stats_with_telemetry` emits top-level `/stats.platonic`
        // (`tier`, `bridges_loaded`, `vision_heldout_cosine`, `matched_decoder_sigma`) while
        // keeping `"by_type"` strictly `i64`.
        let full_stats = cortex.stats_with_telemetry(&scope).await.unwrap();
        let platonic = full_stats["platonic"]
            .as_object()
            .expect("top-level platonic telemetry object");
        assert!(platonic["tier"].as_str().is_some());
        assert!(platonic["bridges_loaded"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b == "vision_bridge_v1"));
        assert!(platonic["vision_heldout_cosine"].as_f64().is_some());
        assert!(platonic["matched_decoder_sigma"].as_f64().is_some());

        // Verify bidirectional Vision -> Hub projection (`512 -> 384`) on the exact same Stiefel matrix,
        // and verify seamless backward-compatible load + Dream upgrade of a legacy `arch_version = 3` blob!
        let hub_from_clip3 = cortex
            .project_vision_to_hub(&axis(CLIP_EMBEDDING_DIM, 23))
            .expect("StiefelBridge supports bidirectional Vision -> Hub projection");
        let cos_hub3: f32 = hub_from_clip3
            .iter()
            .zip(query_text_384.iter())
            .map(|(a, b)| a * b)
            .sum();
        assert!(
            cos_hub3 > 0.99,
            "bidirectional Stiefel Vision -> Hub must recover plate 3 hub vector (got cos={cos_hub3:.4})"
        );

        let legacy_v3 = cerebro::jepa::VisionBridgePredictor::new_default(99);
        let legacy_rec = cerebro::jepa::JepaModelRecord {
            model_key: cerebro::jepa::MODEL_KEY_VISION_BRIDGE.to_string(),
            embed_model_id: cerebro::config::EMBED_MODEL.to_string(),
            embed_dim: EMBEDDING_DIM,
            arch_version: cerebro::jepa::ARCH_VERSION_VISION_BRIDGE,
            step_count: 10,
            ema_loss: 0.42,
            ema_surprise: 0.0,
            var_surprise: 0.0,
            weights_blob: legacy_v3.to_cjep_bytes(),
            updated_at: chrono::Utc::now().to_rfc3339(),
        };
        let loaded_legacy = cerebro::jepa::VisionBridgeJepaState::from_record(&legacy_rec)
            .expect("VisionBridgeJepaState must decode legacy arch_version = 3 blobs");
        assert_eq!(
            loaded_legacy.model.arch_version(),
            cerebro::jepa::ARCH_VERSION_VISION_BRIDGE
        );
    }
}

// ============================================================================
// Gate L1: Waking Layer-5 Apical-Basal Coincidence Integration in `recall`
// ============================================================================
mod l5_l1_apical_basal_recall {
    use cerebro::{
        config::{Config, JepaConfig, L5Config, EMBEDDING_DIM},
        jepa::l2_normalize_checked,
        models::AssociativeLink,
        types::{AgentId, LinkType, MemoryType, VisibilityScope},
        CerebroCortex,
    };
    use tempfile::TempDir;

    fn blend(a0: usize, w0: f32, a1: usize, w1: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; EMBEDDING_DIM];
        v[a0] = w0;
        v[a1] = w1;
        l2_normalize_checked(&v).unwrap()
    }

    fn axis(idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; EMBEDDING_DIM];
        v[idx] = 1.0;
        v
    }

    #[tokio::test]
    async fn l5_apical_goal_and_trajectory_disambiguate_without_offtopic_hallucination() {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            db_path: dir.path().join("l5_recall.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let jepa_cfg = JepaConfig {
            enabled: true,
            min_steps: 32,
            ..JepaConfig::default()
        };
        let l5_cfg = L5Config {
            enabled: true,
            apical_gain: 0.30,
            basal_floor: 0.22,
            ..L5Config::default()
        };
        let cortex = CerebroCortex::new_with_jepa_and_l5(cfg, jepa_cfg, l5_cfg)
            .await
            .unwrap();
        let bob = VisibilityScope::for_agent(AgentId("BOB".into()));
        let alice = VisibilityScope::for_agent(AgentId("ALICE".into()));

        // Shared query axis 0 (`q_vec = axis(0)`):
        // - `mem_python`: cos(q, mem_python) = 0.7071 (axis 0 + axis 2), slightly higher salience (0.64) -> wins baseline!
        // - `mem_rust`:   cos(q, mem_rust)   = 0.7071 (axis 0 + axis 1), salience 0.60 -> trails baseline without apical tuft!
        // - `mem_offtopic`: cos(q, mem_offtopic) = 0.12 (<= basal_floor 0.22!), aligned 0.99 with axis 1 (Bob's goal!),
        //   and graph-linked to `mem_python` so spreading activation brings it into the candidate set.
        let q_vec = axis(0);
        let vec_rust = blend(0, 1.0, 1, 1.0);
        let vec_python = blend(0, 1.0, 2, 1.0);
        let vec_offtopic = blend(0, 0.12, 1, 0.9928);
        let vec_rust_goal = axis(1);

        let mem_python = cortex
            .remember(
                "serialize framing buffers using python asyncio streams",
                Some(MemoryType::Semantic),
                None,
                Some(0.64),
                bob.clone(),
            )
            .await
            .unwrap();
        let mem_rust = cortex
            .remember(
                "serialize framing buffers using rust tokio codec",
                Some(MemoryType::Semantic),
                None,
                Some(0.60),
                bob.clone(),
            )
            .await
            .unwrap();
        let mem_offtopic = cortex
            .remember(
                "unrelated rust cargo workspace license header note",
                Some(MemoryType::Semantic),
                None,
                Some(0.55),
                bob.clone(),
            )
            .await
            .unwrap();

        {
            let storage = cortex.storage.read().await;
            storage
                .vector
                .store_raw_embedding(&mem_python.id, &vec_python)
                .await
                .unwrap();
            storage
                .vector
                .store_raw_embedding(&mem_rust.id, &vec_rust)
                .await
                .unwrap();
            storage
                .vector
                .store_raw_embedding(&mem_offtopic.id, &vec_offtopic)
                .await
                .unwrap();
        }
        cortex
            .associate(
                mem_python.id.clone(),
                mem_offtopic.id.clone(),
                AssociativeLink::new(
                    mem_python.id.clone(),
                    mem_offtopic.id.clone(),
                    LinkType::Semantic,
                    0.6,
                ),
            )
            .await
            .unwrap();

        // 1. Baseline before any Bob goal/trajectory: `mem_python` leads `mem_rust`.
        let (base_hits, base_trace) = cortex
            .recall_with_embedding("zz_ambiguous_framing_zz", Some(&q_vec), 5, bob.clone())
            .await
            .unwrap();
        assert_eq!(base_hits[0].0.id, mem_python.id);
        assert!(base_trace.apical_bursts.is_empty());

        // 2. Bob sets an active Prospective goal on Rust (`axis(1)`) and records a Rust working-trajectory step.
        let bob_intent = cortex
            .prefrontal
            .store_intention(
                &cortex,
                "migrate gateway framing layer to pure rust crates",
                vec![],
                0.85,
                bob.clone(),
            )
            .await
            .unwrap();
        {
            let storage = cortex.storage.read().await;
            storage
                .vector
                .store_raw_embedding(&bob_intent.id, &vec_rust_goal)
                .await
                .unwrap();
        }
        cortex
            .remember_with_embedding(
                "inspecting rust workspace dependencies for gateway",
                Some(MemoryType::Episodic),
                None,
                Some(0.50),
                bob.clone(),
                vec_rust_goal.clone(),
            )
            .await
            .unwrap();

        // 3. Now Bob runs the exact same query: L5 apical-basal coincidence boosts `mem_rust` to #1,
        //    records `mem_rust` in `trace.apical_bursts`, keeps scores clamped in [0.0, 1.0],
        //    AND leaves `mem_offtopic` (`basal = 0.12 <= 0.22`) at `g_l5 == 1.0` (absent from `apical_bursts`)!
        let (bob_hits, bob_trace) = cortex
            .recall_with_embedding("zz_ambiguous_framing_zz", Some(&q_vec), 5, bob.clone())
            .await
            .unwrap();
        assert_eq!(
            bob_hits[0].0.id, mem_rust.id,
            "L5 apical coincidence must promote goal-aligned mem_rust to #1"
        );
        for (_, score) in &bob_hits {
            assert!(
                (0.0..=1.0).contains(score),
                "wire score must stay in [0, 1]: {score}"
            );
        }
        assert!(
            bob_trace
                .apical_bursts
                .iter()
                .any(|(id, g)| *id == mem_rust.id && *g > 1.10),
            "RecallTrace.apical_bursts must log mem_rust burst, got {:?}",
            bob_trace.apical_bursts
        );
        assert!(
            bob_trace
                .apical_bursts
                .iter()
                .all(|(id, _)| *id != mem_offtopic.id),
            "anti-hallucination gate: sub-basal mem_offtopic (cos=0.12 <= 0.22) must never receive apical burst"
        );

        // 4. Multi-agent isolation: Alice and unscoped Global calls must NOT inherit Bob's apical tuft!
        let (alice_hits, alice_trace) = cortex
            .recall_with_embedding("zz_ambiguous_framing_zz", Some(&q_vec), 5, alice)
            .await
            .unwrap();
        assert_eq!(alice_hits[0].0.id, mem_python.id);
        assert!(alice_trace.apical_bursts.is_empty());

        let (_, global_trace) = cortex
            .recall_with_embedding(
                "zz_ambiguous_framing_zz",
                Some(&q_vec),
                5,
                VisibilityScope::global(),
            )
            .await
            .unwrap();
        assert!(global_trace.apical_bursts.is_empty());
    }
}

// ============================================================================
// Gate L2: Two-Stage Dendritic Spines (2-Hop Assist LTP, BFS-Splash Guard, 7d Prune & Hyper-Associative 3-Hop REM)
// ============================================================================
mod l5_l2_spines_and_adaptive_rem {
    use cerebro::{
        config::{Config, JepaConfig, L5Config, EMBEDDING_DIM},
        jepa::l2_normalize_checked,
        models::AssociativeLink,
        types::{AgentId, LinkType, MemoryType, VisibilityScope},
        CerebroCortex,
    };
    use chrono::{Duration, Utc};
    use tempfile::TempDir;

    fn axis(idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; EMBEDDING_DIM];
        v[idx] = 1.0;
        v
    }

    fn blend(a0: usize, w0: f32, a1: usize, w1: f32) -> Vec<f32> {
        let mut v = vec![0.0f32; EMBEDDING_DIM];
        v[a0] = w0;
        v[a1] = w1;
        l2_normalize_checked(&v).unwrap()
    }

    #[tokio::test]
    async fn l5_two_hop_assist_ltp_bfs_splash_guard_and_7day_spine_pruning() {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            db_path: dir.path().join("l5_spines.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let l5_cfg = L5Config {
            enabled: true,
            nascent_ttl_days: 7.0,
            spine_ltp_delta: 0.22,
            ..L5Config::default()
        };
        let cortex = std::sync::Arc::new(
            CerebroCortex::new_with_jepa_and_l5(cfg, JepaConfig::default(), l5_cfg)
                .await
                .unwrap(),
        );
        let scope = VisibilityScope::for_agent(AgentId("FORGE".into()));

        // Topology:
        // - `seed` matches the keyword query directly (salience 0.90).
        // - `seed --e1 (nascent REM spine, w=0.28)--> mid` (low salience 0.20, does NOT make top-k=2!).
        // - `mid --e2 (normal link, w=0.80)--> hit` (high salience 0.98, lands in top-k=2 via 2-hop spread!).
        // - `seed --e_splash (nascent REM spine, w=0.28, 9 days old)--> loser` (low salience 0.15, walked in BFS, NOT in top-k=2!).
        // Distinct emotional valences (`Positive`, `Negative`, `Mixed`, `Neutral`) + distinct
        // vocabulary so `auto_link` creates zero spurious shortcut edges between the 4 nodes!
        let seed = cortex
            .remember(
                "amazing breakthrough uniquequasar telemetry pipeline anchor",
                Some(MemoryType::Semantic),
                None,
                Some(0.90),
                scope.clone(),
            )
            .await
            .unwrap();
        let mid = cortex
            .remember(
                "terrible crash intermediate relay station alpha",
                Some(MemoryType::Semantic),
                None,
                Some(0.20),
                scope.clone(),
            )
            .await
            .unwrap();
        let hit = cortex
            .remember(
                "excellent victory despite error in downstream target omega",
                Some(MemoryType::Semantic),
                None,
                Some(0.98),
                scope.clone(),
            )
            .await
            .unwrap();
        let loser = cortex
            .remember(
                "low priority dead end distractor branch",
                Some(MemoryType::Semantic),
                None,
                Some(0.15),
                scope.clone(),
            )
            .await
            .unwrap();

        let seed_vec = axis(0);
        {
            let storage = cortex.storage.read().await;
            storage
                .vector
                .store_raw_embedding(&seed.id, &seed_vec)
                .await
                .unwrap();
            storage
                .vector
                .store_raw_embedding(&mid.id, &axis(1))
                .await
                .unwrap();
            storage
                .vector
                .store_raw_embedding(&hit.id, &axis(2))
                .await
                .unwrap();
            storage
                .vector
                .store_raw_embedding(&loser.id, &axis(3))
                .await
                .unwrap();
        }

        let now = Utc::now();
        let nine_days_ago = now - Duration::days(9);
        cortex
            .associate(
                seed.id.clone(),
                mid.id.clone(),
                AssociativeLink {
                    source_id: seed.id.clone(),
                    target_id: mid.id.clone(),
                    link_type: LinkType::Causal,
                    weight: 0.35,
                    created_at: nine_days_ago,
                    last_traversed: Some(nine_days_ago),
                    traversal_count: 0,
                },
            )
            .await
            .unwrap();
        cortex
            .associate(
                mid.id.clone(),
                hit.id.clone(),
                AssociativeLink::new(mid.id.clone(), hit.id.clone(), LinkType::Causal, 1.0),
            )
            .await
            .unwrap();
        cortex
            .associate(
                seed.id.clone(),
                loser.id.clone(),
                AssociativeLink {
                    source_id: seed.id.clone(),
                    target_id: loser.id.clone(),
                    link_type: LinkType::Semantic,
                    weight: 0.28,
                    created_at: nine_days_ago,
                    last_traversed: Some(nine_days_ago),
                    traversal_count: 0,
                },
            )
            .await
            .unwrap();

        // Recall top-2 with `seed_vec` (`source_activation = 1.0`): returns `[seed, hit]` (`mid` and `loser` do NOT make top-2!).
        let (results, _) = cortex
            .recall_with_embedding("uniquequasar", Some(&seed_vec), 2, scope.clone())
            .await
            .unwrap();
        let returned_ids: Vec<_> = results.iter().map(|(n, _)| n.id.clone()).collect();
        assert!(returned_ids.contains(&seed.id) && returned_ids.contains(&hit.id));
        assert!(!returned_ids.contains(&mid.id) && !returned_ids.contains(&loser.id));

        // 1. Verify Hop-1 assist nascent spine `seed -> mid` graduated via LTP (`0.35 + 0.22 = 0.57`, `traversal_count = 1`)
        //    AND logged an `l5_spine_ltp` audit row, while non-top-k `seed -> loser` was protected from BFS splash!
        {
            let storage = cortex.storage.read().await;
            let links = storage.sqlite.list_links_from(&seed.id).await.unwrap();
            let e1 = links.iter().find(|l| l.target_id == mid.id).unwrap();
            assert!(
                (e1.weight - 0.57).abs() < 1e-4
                    && e1.traversal_count == 1
                    && !e1.is_nascent_spine(),
                "Hop-1 assist spine must graduate via LTP, got {e1:?}"
            );

            let e_splash = links.iter().find(|l| l.target_id == loser.id).unwrap();
            assert!(
                (e_splash.weight - 0.28).abs() < 1e-4
                    && e_splash.traversal_count == 0
                    && e_splash.is_nascent_spine(),
                "BFS-splash guard: non-top-k nascent spine must stay traversal_count == 0, got {e_splash:?}"
            );

            let audits = storage
                .sqlite
                .query_audit(10, Some("FORGE"), Some("l5_spine_ltp"), None)
                .await
                .unwrap();
            assert_eq!(audits.len(), 1, "must record l5_spine_ltp audit provenance");
        }

        // 2. Run Dream cycle: Exec #7 `pruning` must delete the 9-day-old untouched `seed -> loser`
        //    nascent spine from BOTH SQLite and GraphStore while preserving graduated `seed -> mid`!
        let report = cortex
            .dream
            .run_cycle(scope, std::sync::Arc::clone(&cortex), 0)
            .await
            .unwrap();
        let prune_phase = report.phases.iter().find(|p| p.phase == "pruning").unwrap();
        assert_eq!(prune_phase.spines_pruned, 1);

        let storage = cortex.storage.read().await;
        assert!(
            storage
                .sqlite
                .has_link_between(&seed.id, &mid.id)
                .await
                .unwrap(),
            "graduated LTP synapse must survive pruning"
        );
        assert!(
            !storage
                .sqlite
                .has_link_between(&seed.id, &loser.id)
                .await
                .unwrap(),
            "expired untouched nascent spine must be pruned from SQLite"
        );
        assert!(
            !storage.graph.neighbors(&seed.id).contains(&&loser.id),
            "expired untouched nascent spine must be pruned from GraphStore"
        );
    }

    #[tokio::test]
    async fn l5_hyper_associative_3hop_rem_unlocks_under_elevated_surprise() {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            db_path: dir.path().join("l5_hyper_rem.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let jepa_cfg = JepaConfig {
            enabled: true,
            min_steps: 1,
            offline_rem: true,
            ..JepaConfig::default()
        };
        let cortex = std::sync::Arc::new(
            CerebroCortex::new_with_jepa_and_l5(cfg, jepa_cfg, L5Config::default())
                .await
                .unwrap(),
        );
        let scope = VisibilityScope::for_agent(AgentId("FORGE".into()));

        // Train a 3-hop schema-mediated chain (`sa --SchemaAbstraction--> s1 --CausalLink--> s2 --AnalogicalBridge--> sb`)
        // where `cos(sa, sb) == 0.04` (below normal `0.10` surface floor, unlocked ONLY when `eta_rem > 1.25`!).
        let sa = axis(0);
        let s1 = axis(1);
        let s2 = axis(2);
        let sb = blend(0, 0.04, 3, 0.9992);

        let mut pred = cerebro::jepa::MicroJepaPredictor::new_default(2026);
        let mut samples = vec![
            cerebro::jepa::TrainSample::sanitized(
                &sa,
                cerebro::jepa::TransitionCondition::SchemaAbstraction,
                &s1,
                1.5,
                EMBEDDING_DIM,
            )
            .unwrap(),
            cerebro::jepa::TrainSample::sanitized(
                &s1,
                cerebro::jepa::TransitionCondition::CausalLink,
                &s2,
                1.5,
                EMBEDDING_DIM,
            )
            .unwrap(),
            cerebro::jepa::TrainSample::sanitized(
                &s2,
                cerebro::jepa::TransitionCondition::AnalogicalBridge,
                &sb,
                1.5,
                EMBEDDING_DIM,
            )
            .unwrap(),
        ];
        for i in 0..10 {
            samples.push(
                cerebro::jepa::TrainSample::sanitized(
                    &axis(15 + i),
                    cerebro::jepa::TransitionCondition::TemporalNext,
                    &axis(35 + i),
                    0.8,
                    EMBEDDING_DIM,
                )
                .unwrap(),
            );
        }
        cerebro::jepa::train_epochs(&mut pred, &samples, 175, 13, 8e-3, 1e-4, 77).unwrap();

        // Elevated `ema_surprise = 0.85` -> `eta_rem = 1.0 + 0.70 * 0.60 = 1.42 > 1.25`!
        let rec = cerebro::jepa::JepaModelRecord {
            model_key: cerebro::jepa::MODEL_KEY_ASSOCIATIVE.to_string(),
            embed_model_id: cerebro::config::EMBED_MODEL.to_string(),
            embed_dim: EMBEDDING_DIM,
            arch_version: cerebro::jepa::ARCH_VERSION_ASSOCIATIVE,
            step_count: 160,
            ema_loss: 0.6,
            ema_surprise: 0.85,
            var_surprise: 0.04,
            weights_blob: pred.to_cjep_bytes(),
            updated_at: Utc::now().to_rfc3339(),
        };
        cortex
            .storage
            .read()
            .await
            .sqlite
            .save_jepa_model(&rec)
            .await
            .unwrap();
        cortex
            .publish_associative_jepa(
                cerebro::jepa::AssociativeJepaState::from_record(&rec).unwrap(),
            )
            .await;

        let mem_a = cortex
            .remember(
                "excellent breakthrough solved alpha subsystem throughput",
                Some(MemoryType::Semantic),
                None,
                Some(0.85),
                scope.clone(),
            )
            .await
            .unwrap();
        let mem_b = cortex
            .remember(
                "terrible crash failure inside zeta telemetry collector",
                Some(MemoryType::Semantic),
                None,
                Some(0.85),
                scope.clone(),
            )
            .await
            .unwrap();
        {
            let storage = cortex.storage.read().await;
            storage
                .vector
                .store_raw_embedding(&mem_a.id, &sa)
                .await
                .unwrap();
            storage
                .vector
                .store_raw_embedding(&mem_b.id, &sb)
                .await
                .unwrap();
        }

        let report = cortex
            .dream
            .run_cycle(scope, std::sync::Arc::clone(&cortex), 0)
            .await
            .unwrap();
        let rem = report
            .phases
            .iter()
            .find(|p| p.phase == "rem_recombination")
            .unwrap();
        assert!(
            rem.offline_rem_bridges >= 1,
            "3-hop hyper-associative REM must bridge sa -> sb under elevated surprise, got {rem:?}"
        );
        assert!(cortex
            .storage
            .read()
            .await
            .sqlite
            .has_link_between(&mem_a.id, &mem_b.id)
            .await
            .unwrap());
    }
}

// ============================================================================
// Gate L3: One-Shot BTSP Plateau Consolidation & Procedural Reward Prediction Error (RPE)
// ============================================================================
mod l5_l3_btsp_and_procedural_rpe {
    use cerebro::{
        config::{Config, JepaConfig, L5Config, EMBEDDING_DIM},
        types::{AgentId, MemoryLayer, MemoryType, VisibilityScope},
        CerebroCortex,
    };
    use chrono::Utc;
    use tempfile::TempDir;

    fn axis(idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; EMBEDDING_DIM];
        v[idx] = 1.0;
        v
    }

    #[tokio::test]
    async fn l5_btsp_plateau_promotes_high_surprise_and_arousal_only_on_auto_salience() {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            db_path: dir.path().join("l5_btsp.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let jepa_cfg = JepaConfig {
            enabled: true,
            min_steps: 10,
            ..JepaConfig::default()
        };
        // Set `btsp_arousal = 0.80` so a calm neutral outlier (`0.30 + 0.45 = 0.75 < 0.80`)
        // does NOT fire BTSP, while an alarmed high-arousal anomaly (`>= 0.80`) DOES fire BTSP.
        let l5_cfg = L5Config {
            enabled: true,
            btsp_surprise_z: 2.5,
            btsp_arousal: 0.80,
            ..L5Config::default()
        };
        let cortex = CerebroCortex::new_with_jepa_and_l5(cfg, jepa_cfg, l5_cfg)
            .await
            .unwrap();

        let ctx_vec = axis(0);
        let expected_next = axis(1);
        let anomaly_vec = axis(2);

        let mut pred = cerebro::jepa::MicroJepaPredictor::new_default(2026);
        let mut samples = vec![cerebro::jepa::TrainSample::sanitized(
            &ctx_vec,
            cerebro::jepa::TransitionCondition::TemporalNext,
            &expected_next,
            1.5,
            EMBEDDING_DIM,
        )
        .unwrap()];
        for i in 0..10 {
            samples.push(
                cerebro::jepa::TrainSample::sanitized(
                    &axis(20 + i),
                    cerebro::jepa::TransitionCondition::TemporalNext,
                    &axis(40 + i),
                    0.8,
                    EMBEDDING_DIM,
                )
                .unwrap(),
            );
        }
        cerebro::jepa::train_epochs(&mut pred, &samples, 160, 11, 8e-3, 1e-4, 42).unwrap();

        let rec = cerebro::jepa::JepaModelRecord {
            model_key: cerebro::jepa::MODEL_KEY_ASSOCIATIVE.to_string(),
            embed_model_id: cerebro::config::EMBED_MODEL.to_string(),
            embed_dim: EMBEDDING_DIM,
            arch_version: cerebro::jepa::ARCH_VERSION_ASSOCIATIVE,
            step_count: 150,
            ema_loss: 0.4,
            ema_surprise: 0.12,
            var_surprise: 0.0025,
            weights_blob: pred.to_cjep_bytes(),
            updated_at: Utc::now().to_rfc3339(),
        };
        cortex
            .storage
            .read()
            .await
            .sqlite
            .save_jepa_model(&rec)
            .await
            .unwrap();
        cortex
            .publish_associative_jepa(
                cerebro::jepa::AssociativeJepaState::from_record(&rec).unwrap(),
            )
            .await;

        let agent_btsp = VisibilityScope::for_agent(AgentId("BTSP_AGENT".into()));
        let agent_calm = VisibilityScope::for_agent(AgentId("CALM_AGENT".into()));
        let agent_explicit = VisibilityScope::for_agent(AgentId("EXPLICIT_AGENT".into()));

        for (idx, sc) in [&agent_btsp, &agent_calm, &agent_explicit]
            .iter()
            .enumerate()
        {
            for step in 0..3 {
                cortex
                    .remember_with_embedding(
                        format!("steady baseline workflow checkpoint {idx}-{step}"),
                        Some(MemoryType::Episodic),
                        None,
                        None,
                        (*sc).clone(),
                        ctx_vec.clone(),
                    )
                    .await
                    .unwrap();
            }
        }

        // 1. High surprise (`z = 3.0 >= 2.5`) + high arousal (`>= 0.80`) + auto salience -> BTSP plateau!
        let flashbulb = cortex
            .remember_with_embedding(
                "critical panic! unexpected disaster crash in storage kernel!",
                Some(MemoryType::Episodic),
                None,
                None,
                agent_btsp,
                anomaly_vec.clone(),
            )
            .await
            .unwrap();
        assert_eq!(flashbulb.layer, MemoryLayer::LongTerm);
        assert!(
            flashbulb.strength.stability >= 7.0,
            "BTSP must boost trial-1 FSRS stability >= 7.0d, got {}",
            flashbulb.strength.stability
        );
        assert_eq!(flashbulb.metadata["l5_plasticity"], "btsp_plateau");

        // 2. High surprise (`z = 3.0`) + calm neutral text (`arousal = 0.75 < 0.80`) -> NO BTSP plateau.
        let calm_outlier = cortex
            .remember_with_embedding(
                "neutral routine telemetry counter reading shifted",
                Some(MemoryType::Episodic),
                None,
                None,
                agent_calm,
                anomaly_vec.clone(),
            )
            .await
            .unwrap();
        assert_ne!(calm_outlier.layer, MemoryLayer::LongTerm);
        assert!(calm_outlier.metadata.get("l5_plasticity").is_none());

        // 3. Explicit caller salience (`Some(0.35)`) -> respected verbatim, NO BTSP override!
        let pinned = cortex
            .remember_with_embedding(
                "critical panic! unexpected disaster crash with explicit low salience!",
                Some(MemoryType::Episodic),
                None,
                Some(0.35),
                agent_explicit,
                anomaly_vec,
            )
            .await
            .unwrap();
        assert!((pinned.salience - 0.35).abs() < 1e-5);
        assert!(pinned.metadata.get("l5_plasticity").is_none());
    }

    #[tokio::test]
    async fn l5_procedural_rpe_flags_champion_lapse_and_promotes_underdog_breakthrough() {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            db_path: dir.path().join("l5_rpe.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let jepa_cfg = JepaConfig {
            enabled: true,
            min_steps: 4,
            ..JepaConfig::default()
        };
        let cortex = CerebroCortex::new_with_jepa_and_l5(cfg, jepa_cfg, L5Config::default())
            .await
            .unwrap();
        let scope = VisibilityScope::for_agent(AgentId("FORGE".into()));

        let ctx_prod = axis(0);
        let vec_champ = axis(5);
        let vec_underdog = axis(6);

        let mut cereb = cerebro::jepa::CerebellumPredictor::new_default(2026);
        let mut csamples = Vec::new();
        for _ in 0..6 {
            csamples.push(
                cerebro::jepa::CerebellumSample::sanitized(
                    &ctx_prod,
                    &vec_champ,
                    true,
                    EMBEDDING_DIM,
                )
                .unwrap(),
            );
            csamples.push(
                cerebro::jepa::CerebellumSample::sanitized(
                    &ctx_prod,
                    &vec_underdog,
                    false,
                    EMBEDDING_DIM,
                )
                .unwrap(),
            );
        }
        cerebro::jepa::train_cerebellum_epochs(&mut cereb, &csamples, 60, 6, 1.5e-2, 1e-4, 17)
            .unwrap();
        assert!(cereb.predict_win_prob(&ctx_prod, &vec_champ) > 0.88);
        assert!(cereb.predict_win_prob(&ctx_prod, &vec_underdog) < 0.12);

        let rec = cerebro::jepa::JepaModelRecord {
            model_key: cerebro::jepa::MODEL_KEY_CEREBELLUM.to_string(),
            embed_model_id: cerebro::config::EMBED_MODEL.to_string(),
            embed_dim: EMBEDDING_DIM,
            arch_version: cerebro::jepa::ARCH_VERSION_CEREBELLUM,
            step_count: 80,
            ema_loss: 0.15,
            ema_surprise: 0.0,
            var_surprise: 0.0,
            weights_blob: cereb.to_cjep_bytes(),
            updated_at: Utc::now().to_rfc3339(),
        };
        cortex
            .storage
            .read()
            .await
            .sqlite
            .save_jepa_model(&rec)
            .await
            .unwrap();
        cortex
            .publish_cerebellum_jepa(cerebro::jepa::CerebellumJepaState::from_record(&rec).unwrap())
            .await;

        let proc_champ = cortex
            .cerebellum
            .store_procedure(
                &cortex,
                "incumbent champion zero-downtime reload procedure",
                vec!["ops".into(), "skill_champion".into()],
                0.85,
                vec![],
                scope.clone(),
            )
            .await
            .unwrap();
        let proc_underdog = cortex
            .cerebellum
            .store_procedure(
                &cortex,
                "experimental underdog fallback recovery procedure",
                vec!["ops".into()],
                0.55,
                vec![],
                scope.clone(),
            )
            .await
            .unwrap();

        {
            let storage = cortex.storage.read().await;
            storage
                .vector
                .store_raw_embedding(&proc_champ.id, &vec_champ)
                .await
                .unwrap();
            storage
                .vector
                .store_raw_embedding(&proc_underdog.id, &vec_underdog)
                .await
                .unwrap();
        }

        // Push `ctx_prod` into FORGE's working trajectory so `record_outcome` (with NO explicit `context_vec`!)
        // automatically peeks `ctx_prod` via `peek_context_vector`!
        cortex
            .remember_with_embedding(
                "entering production gateway cutover context",
                Some(MemoryType::Episodic),
                None,
                Some(0.6),
                scope.clone(),
                ctx_prod,
            )
            .await
            .unwrap();

        // 1. Shocking failure on incumbent champion (`actual 0.0 - p_win 0.90 <= -0.65`) -> FSRS lapse + `l5_rpe_alert = true`!
        let champ_stab_before = proc_champ.strength.stability;
        cortex
            .cerebellum
            .record_outcome(&cortex, &proc_champ.id.0, false, &scope)
            .await
            .unwrap();
        let updated_champ = cortex
            .storage
            .read()
            .await
            .sqlite
            .get_memory(&proc_champ.id, &scope)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(updated_champ.metadata["l5_rpe_alert"], true);
        assert!(updated_champ.metadata["last_rpe"].as_f64().unwrap() <= -0.65);
        assert!(
            updated_champ.strength.stability < champ_stab_before,
            "negative RPE must apply FSRS lapse to stability"
        );

        // 2. Shocking breakthrough on underdog (`actual 1.0 - p_win 0.10 >= +0.65`) -> `LongTerm` + stability jump!
        let underdog_stab_before = proc_underdog.strength.stability;
        cortex
            .cerebellum
            .record_outcome(&cortex, &proc_underdog.id.0, true, &scope)
            .await
            .unwrap();
        let updated_underdog = cortex
            .storage
            .read()
            .await
            .sqlite
            .get_memory(&proc_underdog.id, &scope)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(updated_underdog.layer, MemoryLayer::LongTerm);
        assert!(updated_underdog.metadata["last_rpe"].as_f64().unwrap() >= 0.65);
        assert!(
            updated_underdog.strength.stability > underdog_stab_before * 1.4,
            "positive RPE must boost FSRS stability"
        );
    }
}

// ---------------------------------------------------------------------------
// Gate L4: Layer-5 IT/PT Bootstrap Routing, Transparent Trajectory Peek & Telemetry
// ---------------------------------------------------------------------------
mod l5_l4_it_pt_routing_and_telemetry {
    use cerebro::bootstrap::assemble_bootstrap;
    use cerebro::config::{Config, JepaConfig, L5Config, EMBEDDING_DIM};
    use cerebro::cortex::CerebroCortex;
    use cerebro::models::AssociativeLink;
    use cerebro::types::{AgentId, LinkType, MemoryType, VisibilityScope};
    use chrono::Utc;
    use serde_json::json;
    use tempfile::TempDir;

    fn axis(dim_idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; EMBEDDING_DIM];
        v[dim_idx] = 1.0;
        v
    }

    #[tokio::test]
    async fn l5_bootstrap_reserves_pt_directives_under_tight_budget_and_prioritizes_owner() {
        let dir = TempDir::new().unwrap();
        let db_path = dir.path().join("l5_boot.db");

        let cortex = CerebroCortex::new_with_jepa_and_l5(
            Config {
                db_path: db_path.clone(),
                anthropic_key: None,
                embed_model: "".into(),
            },
            JepaConfig::default(),
            L5Config::default(),
        )
        .await
        .unwrap();

        let forge = VisibilityScope::for_agent(AgentId("FORGE".into()));
        let hadron = VisibilityScope::for_agent(AgentId("HADRON".into()));

        // 1. Open PT intention owned by FORGE.
        let intent = cortex
            .prefrontal
            .store_intention(
                &cortex,
                "FORGE goal: ship zero-downtime release binary cutover",
                vec!["deploy".into()],
                0.85,
                forge.clone(),
            )
            .await
            .unwrap();

        // 2. PT BTSP flashbulb hazard (`metadata.l5_plasticity = "btsp_plateau"`).
        let mut btsp_node = cortex
            .remember(
                "release binary cutover hazard: stop running daemon before cp to avoid ETXTBSY",
                Some(MemoryType::Episodic),
                Some(vec!["deploy".into()]),
                Some(0.90),
                forge.clone(),
            )
            .await
            .unwrap();
        btsp_node.metadata = json!({ "l5_plasticity": "btsp_plateau" });
        let btsp_id = btsp_node.id.clone();
        cortex
            .storage
            .read()
            .await
            .sqlite
            .update_memory(&btsp_node)
            .await
            .unwrap();

        // 3. Foreign Shared champion procedure vs. FORGE-owned procedure (ownership priority!).
        let foreign_proc = cortex
            .cerebellum
            .store_procedure(
                &cortex,
                "release binary cutover via hadron collider remoterunner",
                vec!["deploy".into(), "skill_champion".into()],
                0.85,
                vec![],
                hadron.clone(),
            )
            .await
            .unwrap();
        let own_proc = cortex
            .cerebellum
            .store_procedure(
                &cortex,
                "release binary cutover via scripts/install-local.sh check",
                vec!["deploy".into()],
                0.80,
                vec![],
                forge.clone(),
            )
            .await
            .unwrap();

        // 4. Three huge ~380-char IT `session_note` memories matching the query — in legacy
        // sequential packing these consume the tight budget before `procedures` ever runs!
        for idx in 0..3 {
            let filler = "detailed historical context diary padding ".repeat(8);
            cortex
                .remember(
                    format!("release binary cutover session log {idx}: {filler}"),
                    Some(MemoryType::Episodic),
                    Some(vec!["session_note".into(), "deploy".into()]),
                    Some(0.75),
                    forge.clone(),
                )
                .await
                .unwrap();
        }

        // Tight budget (`160` tokens): verify L5 IT/PT routing preserves PT intention +
        // `[BTSP]` alert + FORGE's procedure instead of starving behind 400-char session notes!
        let report = assemble_bootstrap(
            &cortex,
            "release binary cutover",
            "minimal",
            160,
            forge.clone(),
        )
        .await
        .unwrap();

        let block = report["assembled_block"].as_str().unwrap();
        assert!(
            report["total_tokens"].as_u64().unwrap() <= 160,
            "must strictly respect budget: {report}"
        );
        assert!(
            block.contains("## Open intentions"),
            "PT intentions must survive tight budget:\n{block}"
        );
        assert!(
            block.contains("## Critical alerts (BTSP / RPE)") && block.contains("[BTSP]"),
            "PT BTSP flashbulb alert must survive tight budget:\n{block}"
        );
        assert!(
            block.contains("## Relevant procedures")
                && block.contains("scripts/install-local.sh"),
            "FORGE's own PT procedure must survive tight budget and rank ahead of foreign Shared procedure:\n{block}"
        );
        // Ensure BTSP memory is not duplicated in `## Relevant memories`.
        assert_eq!(
            block.matches("ETXTBSY").count(),
            1,
            "BTSP flashbulb alert must not be duplicated in Relevant memories:\n{block}"
        );

        let routing = &report["l5_routing"];
        assert_eq!(routing["enabled"], true);
        assert_eq!(routing["apical_active"], true);
        let pt_ids: Vec<&str> = routing["pt_directives"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(pt_ids.contains(&intent.id.0.as_str()));
        assert!(pt_ids.contains(&btsp_id.0.as_str()));
        assert!(pt_ids.contains(&own_proc.id.0.as_str()));

        // Under generous budget (`2000` tokens), both procedures fit and FORGE-owned sorts ahead of foreign Shared!
        let full_report = assemble_bootstrap(
            &cortex,
            "release binary cutover",
            "standard",
            2000,
            forge.clone(),
        )
        .await
        .unwrap();
        let full_block = full_report["assembled_block"].as_str().unwrap();
        let own_pos = full_block.find("scripts/install-local.sh").unwrap();
        let foreign_pos = full_block.find(&foreign_proc.content[..35]).unwrap();
        assert!(
            own_pos < foreign_pos,
            "caller-owned procedure must sort ahead of foreign Shared procedure:\n{full_block}"
        );

        // Verify `D16` kill-switch (`L5Config.enabled = false`) restores legacy sequential packing
        // (where the 380-char `session_note` consumes the 160-token budget before `procedures`).
        let legacy_cortex = CerebroCortex::new_with_jepa_and_l5(
            Config {
                db_path,
                anthropic_key: None,
                embed_model: "".into(),
            },
            JepaConfig::default(),
            L5Config {
                enabled: false,
                ..L5Config::default()
            },
        )
        .await
        .unwrap();
        let legacy_report = assemble_bootstrap(
            &legacy_cortex,
            "release binary cutover",
            "minimal",
            160,
            forge,
        )
        .await
        .unwrap();
        assert_eq!(legacy_report["l5_routing"]["enabled"], false);
        assert!(!legacy_report["assembled_block"]
            .as_str()
            .unwrap()
            .contains("## Critical alerts (BTSP / RPE)"));
    }

    #[tokio::test]
    async fn l5_transparent_find_relevant_procedures_and_stats_l5_telemetry() {
        let dir = TempDir::new().unwrap();
        let cortex = CerebroCortex::new_with_jepa_and_l5(
            Config {
                db_path: dir.path().join("l5_stats_and_proc.db"),
                anthropic_key: None,
                embed_model: "".into(),
            },
            JepaConfig {
                enabled: true,
                min_steps: 4,
                ..JepaConfig::default()
            },
            L5Config::default(),
        )
        .await
        .unwrap();

        let forge = VisibilityScope::for_agent(AgentId("FORGE".into()));
        let hadron = VisibilityScope::for_agent(AgentId("HADRON".into()));

        let ctx_alpha = axis(0);
        let ctx_beta = axis(1);
        let vec_proc_alpha = axis(10);
        let vec_proc_beta = axis(11);

        // Train `cerebellum_v1` so `proc_alpha` wins in `ctx_alpha` and `proc_beta` wins in `ctx_beta`.
        let mut cereb = cerebro::jepa::CerebellumPredictor::new_default(99);
        let mut samples = Vec::new();
        for _ in 0..8 {
            samples.push(
                cerebro::jepa::CerebellumSample::sanitized(
                    &ctx_alpha,
                    &vec_proc_alpha,
                    true,
                    EMBEDDING_DIM,
                )
                .unwrap(),
            );
            samples.push(
                cerebro::jepa::CerebellumSample::sanitized(
                    &ctx_alpha,
                    &vec_proc_beta,
                    false,
                    EMBEDDING_DIM,
                )
                .unwrap(),
            );
            samples.push(
                cerebro::jepa::CerebellumSample::sanitized(
                    &ctx_beta,
                    &vec_proc_beta,
                    true,
                    EMBEDDING_DIM,
                )
                .unwrap(),
            );
            samples.push(
                cerebro::jepa::CerebellumSample::sanitized(
                    &ctx_beta,
                    &vec_proc_alpha,
                    false,
                    EMBEDDING_DIM,
                )
                .unwrap(),
            );
        }
        cerebro::jepa::train_cerebellum_epochs(&mut cereb, &samples, 80, 8, 1.5e-2, 1e-4, 7)
            .unwrap();
        assert!(cereb.predict_win_prob(&ctx_alpha, &vec_proc_alpha) > 0.85);
        assert!(cereb.predict_win_prob(&ctx_beta, &vec_proc_beta) > 0.85);

        let rec = cerebro::jepa::JepaModelRecord {
            model_key: cerebro::jepa::MODEL_KEY_CEREBELLUM.to_string(),
            embed_model_id: cerebro::config::EMBED_MODEL.to_string(),
            embed_dim: EMBEDDING_DIM,
            arch_version: cerebro::jepa::ARCH_VERSION_CEREBELLUM,
            step_count: 100,
            ema_loss: 0.12,
            ema_surprise: 0.0,
            var_surprise: 0.0,
            weights_blob: cereb.to_cjep_bytes(),
            updated_at: Utc::now().to_rfc3339(),
        };
        cortex
            .storage
            .read()
            .await
            .sqlite
            .save_jepa_model(&rec)
            .await
            .unwrap();
        cortex
            .publish_cerebellum_jepa(cerebro::jepa::CerebellumJepaState::from_record(&rec).unwrap())
            .await;

        let proc_alpha = cortex
            .cerebellum
            .store_procedure(
                &cortex,
                "alpha-environment deployment playbook",
                vec!["ops".into()],
                0.70,
                vec![],
                forge.clone(),
            )
            .await
            .unwrap();
        let proc_beta = cortex
            .cerebellum
            .store_procedure(
                &cortex,
                "beta-environment deployment playbook",
                vec!["ops".into()],
                0.70,
                vec![],
                forge.clone(),
            )
            .await
            .unwrap();

        {
            let storage = cortex.storage.read().await;
            storage
                .vector
                .store_raw_embedding(&proc_alpha.id, &vec_proc_alpha)
                .await
                .unwrap();
            storage
                .vector
                .store_raw_embedding(&proc_beta.id, &vec_proc_beta)
                .await
                .unwrap();
        }

        // Seed FORGE trajectory with `ctx_alpha` and HADRON trajectory with `ctx_beta`.
        let m_forge = cortex
            .remember_with_embedding(
                "FORGE active working episode in alpha environment",
                Some(MemoryType::Episodic),
                None,
                Some(0.6),
                forge.clone(),
                ctx_alpha.clone(),
            )
            .await
            .unwrap();
        let _m_hadron = cortex
            .remember_with_embedding(
                "HADRON active working episode in beta environment",
                Some(MemoryType::Episodic),
                None,
                Some(0.35),
                hadron.clone(),
                ctx_beta.clone(),
            )
            .await
            .unwrap();

        // Call standard 6-arg `find_relevant_procedures` (NO explicit `context_vec`, empty `query`)!
        let forge_match = cortex
            .cerebellum
            .find_relevant_procedures(&cortex, &["ops".into()], &[], "", 5, forge.clone())
            .await
            .unwrap();
        assert_eq!(
            forge_match.procedures[0].id, proc_alpha.id,
            "FORGE's trajectory peek must rank proc_alpha #1"
        );

        let hadron_match = cortex
            .cerebellum
            .find_relevant_procedures(&cortex, &["ops".into()], &[], "", 5, hadron.clone())
            .await
            .unwrap();
        assert_eq!(
            hadron_match.procedures[0].id, proc_beta.id,
            "HADRON's isolated trajectory peek must rank proc_beta #1"
        );

        // Trigger a shocking RPE failure on `proc_alpha` while FORGE is in `ctx_alpha`
        // (`actual 0.0 - p_win > 0.85 <= -0.65`) -> stamps `l5_rpe_alert = true` and demotes it!
        cortex
            .cerebellum
            .record_outcome(&cortex, &proc_alpha.id.0, false, &forge)
            .await
            .unwrap();

        // Seed telemetry fixtures on two isolated linkless targets (distinct vocabulary so `auto_link`
        // does not create a stronger parallel edge alongside the nascent REM spines!):
        // - 1 remaining nascent REM spine (`m_forge --0.28--> iso_splash`, `traversal_count == 0`, `last_traversed != None`)
        // - 1 graduated REM spine (`m_forge --0.30--> iso_winner`, recalled into top-2 -> `l5_spine_ltp` in `audit_log`)
        // - 1 `btsp_plateau` memory
        let iso_splash = cortex
            .remember(
                "quasar77x silent splash candidate",
                Some(MemoryType::Semantic),
                None,
                Some(0.25),
                forge.clone(),
            )
            .await
            .unwrap();
        let iso_winner = cortex
            .remember(
                "pulsar88y bright target destination",
                Some(MemoryType::Semantic),
                None,
                Some(0.92),
                forge.clone(),
            )
            .await
            .unwrap();

        let now = Utc::now();
        let mut nascent_rem = AssociativeLink::new(
            m_forge.id.clone(),
            iso_splash.id.clone(),
            LinkType::Semantic,
            0.28,
        );
        nascent_rem.last_traversed = Some(now);
        nascent_rem.traversal_count = 0;

        let mut graduating_spine = AssociativeLink::new(
            m_forge.id.clone(),
            iso_winner.id.clone(),
            LinkType::Causal,
            0.30,
        );
        graduating_spine.last_traversed = Some(now);
        graduating_spine.traversal_count = 0;

        cortex
            .associate(m_forge.id.clone(), iso_splash.id.clone(), nascent_rem)
            .await
            .unwrap();
        cortex
            .associate(m_forge.id.clone(), iso_winner.id.clone(), graduating_spine)
            .await
            .unwrap();

        // Recall top-2 with `ctx_alpha` + non-FTS query `"zircon99z"` so ONLY `m_forge` (`cos = 1.0`)
        // is a Hop-0 seed, spreading into `iso_winner` (`salience = 0.92` > `iso_splash` `0.25`),
        // graduating `graduating_spine` via waking LTP (`l5_spine_ltp` in `audit_log`)
        // while BFS-splash protection leaves `nascent_rem` (`m_forge -> iso_splash`) nascent!
        let (recalled, _) = cortex
            .recall_with_embedding("zircon99z", Some(&ctx_alpha), 2, forge.clone())
            .await
            .unwrap();
        assert!(
            recalled.iter().any(|(n, _)| n.id == iso_winner.id),
            "iso_winner must enter top-2 to graduate graduating_spine: {recalled:?}"
        );

        let mut btsp = cortex
            .remember(
                "BTSP flashbulb checkpoint for stats telemetry verification",
                Some(MemoryType::Semantic),
                None,
                Some(0.85),
                forge.clone(),
            )
            .await
            .unwrap();
        btsp.metadata = json!({ "l5_plasticity": "btsp_plateau" });
        cortex
            .storage
            .read()
            .await
            .sqlite
            .update_memory(&btsp)
            .await
            .unwrap();

        let stats = cortex
            .storage
            .read()
            .await
            .sqlite
            .memory_stats()
            .await
            .unwrap();
        assert_eq!(stats["l5"]["nascent_spines"], 1);
        assert!(
            stats["l5"]["mature_rem_spines"].as_i64().unwrap() >= 1,
            "graduated spine must increment mature_rem_spines via audit_log: {stats}"
        );
        assert_eq!(stats["l5"]["btsp_memories"], 1);
        assert_eq!(stats["l5"]["rpe_alerts"], 1);

        // J-S5 Slint Observatory lock: every entry inside `by_type` MUST remain a strict `i64`!
        let by_type = stats["by_type"].as_object().unwrap();
        assert!(!by_type.is_empty());
        for (k, v) in by_type {
            assert!(
                v.is_i64(),
                "by_type[{k}] must remain strict i64 for ui-slint, got {v}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Gate T0: Scoped Topology Headers, Directed Flag Complex & Source-Cone Contraction
// ---------------------------------------------------------------------------
mod topo_t0_headers_and_cavities {
    use cerebro::config::{Config, JepaConfig, L5Config, TopoConfig};
    use cerebro::cortex::CerebroCortex;
    use cerebro::models::AssociativeLink;
    use cerebro::topology::{
        detect_unconed_cavities, select_disjoint_cavities, CavityKind, StructuralDigraph,
        GLOBAL_OPS_BUDGET,
    };
    use cerebro::types::{AgentId, LinkType, MemoryType, Visibility, VisibilityScope};
    use chrono::Utc;
    use tempfile::TempDir;

    #[tokio::test]
    async fn t0_scoped_headers_detect_diamond_and_schematic_cone_contracts_it() {
        let dir = TempDir::new().unwrap();
        let cortex = CerebroCortex::new_with_jepa_l5_and_topo(
            Config {
                db_path: dir.path().join("topo_t0.db"),
                anthropic_key: None,
                embed_model: "".into(), // Nano-tier FTS5-only mode!
            },
            JepaConfig::default(),
            L5Config::default(),
            TopoConfig::default(),
        )
        .await
        .unwrap();

        let forge = VisibilityScope::for_agent(AgentId("FORGE".into()));
        let hadron = VisibilityScope::for_agent(AgentId("HADRON".into()));

        // Store 4 completely disjoint-vocabulary memories so `auto_link_locked` creates
        // zero accidental concept chords between `a1<->a2` or `b1<->b2`.
        let b1 = cortex
            .remember(
                "alpha11 quartz crystal monolith",
                Some(MemoryType::Semantic),
                None,
                Some(0.85),
                forge.clone(),
            )
            .await
            .unwrap();
        let b2 = cortex
            .remember(
                "beta22 velvet lantern harbor",
                Some(MemoryType::Semantic),
                None,
                Some(0.85),
                forge.clone(),
            )
            .await
            .unwrap();
        let a1 = cortex
            .remember(
                "gamma33 cobalt turbine relay",
                Some(MemoryType::Episodic),
                None,
                Some(0.80),
                forge.clone(),
            )
            .await
            .unwrap();
        let a2 = cortex
            .remember(
                "delta44 saffron compass prism",
                Some(MemoryType::Episodic),
                None,
                Some(0.80),
                forge.clone(),
            )
            .await
            .unwrap();

        // Also store a HADRON `Private` node linking into `{b1, b2}` — must NOT leak into FORGE's scoped headers!
        let foreign_priv = cortex
            .remember_with_visibility(
                "epsilon55 obsidian vault cipher",
                Some(MemoryType::Episodic),
                None,
                Some(0.95),
                hadron.clone(),
                Some(Visibility::Private),
            )
            .await
            .unwrap();
        // And a `session_note` memory — SQL header scan must flag `is_session_note = true` and skip it as a pole!
        let sn = cortex
            .remember(
                "zeta66 crimson ledger journal",
                Some(MemoryType::Episodic),
                Some(vec!["session_note".into()]),
                Some(0.95),
                forge.clone(),
            )
            .await
            .unwrap();

        for (src, tgt) in [
            (&a1.id, &b1.id),
            (&a1.id, &b2.id),
            (&a2.id, &b1.id),
            (&a2.id, &b2.id),
            (&foreign_priv.id, &b1.id),
            (&foreign_priv.id, &b2.id),
            (&sn.id, &b1.id),
            (&sn.id, &b2.id),
        ] {
            cortex
                .associate(
                    src.clone(),
                    tgt.clone(),
                    AssociativeLink::new(src.clone(), tgt.clone(), LinkType::Causal, 0.80),
                )
                .await
                .unwrap();
        }

        // 1. Verify scoped `load_topology_headers` excludes HADRON's private node and marks `sn.is_session_note = true`.
        let (cavities_before, report_before) = {
            let storage = cortex.storage.read().await;
            let headers = storage.sqlite.load_topology_headers(&forge).await.unwrap();
            assert!(!headers.contains_key(&foreign_priv.id));
            assert!(headers[&sn.id].is_session_note);
            assert!(!headers[&a1.id].is_session_note);

            let dg = StructuralDigraph::build(&storage.graph, &headers, Utc::now(), true);
            let rep = dg.scan_global_simplices(GLOBAL_OPS_BUDGET);
            let cavs = detect_unconed_cavities(&dg);
            (cavs, rep)
        };
        assert_eq!(report_before.simplex_counts[0], 5);
        assert_eq!(cavities_before.len(), 1);
        assert_eq!(cavities_before[0].kind, CavityKind::Diamond1D);
        assert_eq!(select_disjoint_cavities(&cavities_before, 3).len(), 1);

        // 2. Mint a `Schematic` cone via `SchemaEngine::create_schema` (`S --DerivedFrom--> {a1, a2, b1, b2}`):
        //    must contract the diamond cavity to ZERO unconed cavities immediately!
        cortex
            .neocortex
            .create_schema(
                &cortex,
                "Unified subsystem invariant spanning gamma33 and delta44 over alpha11/beta22",
                vec![
                    a1.id.0.clone(),
                    a2.id.0.clone(),
                    b1.id.0.clone(),
                    b2.id.0.clone(),
                ],
                vec!["cavity_closed".into()],
                0.88,
                forge.clone(),
            )
            .await
            .unwrap();

        let cavities_after = {
            let storage = cortex.storage.read().await;
            let headers = storage.sqlite.load_topology_headers(&forge).await.unwrap();
            let dg = StructuralDigraph::build(&storage.graph, &headers, Utc::now(), true);
            detect_unconed_cavities(&dg)
        };
        assert!(
            cavities_after.is_empty(),
            "Schematic source-cone must self-terminate cavity detection, got {cavities_after:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Gate T1: Cavity-Guided Schema Synthesis, Self-Terminating Cones & Offline REM Chords
// ---------------------------------------------------------------------------
mod topo_t1_cavity_schemas_and_rem_chords {
    use std::sync::Arc;

    use cerebro::config::{Config, JepaConfig, L5Config, TopoConfig};
    use cerebro::cortex::CerebroCortex;
    use cerebro::engines::DreamEngine;
    use cerebro::llm::LlmProvider;
    use cerebro::models::AssociativeLink;
    use cerebro::storage::ListFilter;
    use cerebro::types::{AgentId, LinkType, MemoryType, VisibilityScope};
    use tempfile::TempDir;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    /// Tiny local loopback OpenAI-compatible mock server (`$0` spend, zero external network)
    /// returning deterministic JSON responses based on the Dream prompt template.
    async fn spawn_mock_dream_llm() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = Vec::with_capacity(8192);
                    let mut chunk = [0u8; 4096];
                    // Read until HTTP headers + full Content-Length body arrive.
                    loop {
                        let n = sock.read(&mut chunk).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        let s = String::from_utf8_lossy(&buf);
                        if let Some(hdr_end) = s.find("\r\n\r\n") {
                            let body_start = hdr_end + 4;
                            let content_len = s[..hdr_end]
                                .lines()
                                .find_map(|line| {
                                    let (k, v) = line.split_once(':')?;
                                    if k.eq_ignore_ascii_case("content-length") {
                                        v.trim().parse::<usize>().ok()
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0);
                            if buf.len() >= body_start + content_len {
                                break;
                            }
                        }
                    }
                    let req = String::from_utf8_lossy(&buf);

                    let content_json = if req.contains("Return a JSON array of extracted patterns")
                    {
                        r#"[{\"content\":\"Verify socket readiness before swapping active release daemons\",\"source_indices\":[0,1],\"tags\":[\"ops-cluster\"]}]"#
                    } else if req.contains("boundary of an unclosed conceptual cavity") {
                        r#"{\"content\":\"Parallel subsystem relays sharing dual foundational anchors converge via an explicit unifying schema cone\",\"tags\":[\"topology\",\"unifier\"]}"#
                    } else if req.contains("Is there a meaningful connection between these") {
                        r#"{\"connected\":false,\"link_type\":\"semantic\",\"reason\":\"none\",\"weight\":0.0}"#
                    } else {
                        r#"{\"content\":\"General synthesized principle\",\"tags\":[\"general\"]}"#
                    };

                    let body = format!(
                        "{{\"choices\":[{{\"message\":{{\"content\":\"{content_json}\"}}}}]}}"
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        });
        format!("http://{addr}/v1")
    }

    #[tokio::test]
    async fn t1_offline_nano_rem_mints_opposite_pole_cavity_chord_as_nascent_spine() {
        let dir = TempDir::new().unwrap();
        let cortex = Arc::new(
            CerebroCortex::new_with_jepa_l5_and_topo(
                Config {
                    db_path: dir.path().join("topo_t1_rem.db"),
                    anthropic_key: None,
                    embed_model: "".into(), // Pure Nano tier (zero embeddings, zero JEPA, zero LLM!)
                },
                JepaConfig::default(),
                L5Config {
                    enabled: true,
                    ..L5Config::default()
                },
                TopoConfig::default(),
            )
            .await
            .unwrap(),
        );
        let forge = VisibilityScope::for_agent(AgentId("FORGE".into()));

        let b1 = cortex
            .remember(
                "alpha11 quartz crystal monolith",
                Some(MemoryType::Semantic),
                None,
                Some(0.85),
                forge.clone(),
            )
            .await
            .unwrap();
        let b2 = cortex
            .remember(
                "beta22 velvet lantern harbor",
                Some(MemoryType::Semantic),
                None,
                Some(0.85),
                forge.clone(),
            )
            .await
            .unwrap();
        let a_older = cortex
            .remember(
                "gamma33 cobalt turbine relay",
                Some(MemoryType::Episodic),
                None,
                Some(0.80),
                forge.clone(),
            )
            .await
            .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        let a_newer = cortex
            .remember(
                "delta44 saffron compass prism",
                Some(MemoryType::Episodic),
                None,
                Some(0.82),
                forge.clone(),
            )
            .await
            .unwrap();

        for (src, tgt) in [
            (&a_older.id, &b1.id),
            (&a_older.id, &b2.id),
            (&a_newer.id, &b1.id),
            (&a_newer.id, &b2.id),
        ] {
            cortex
                .associate(
                    src.clone(),
                    tgt.clone(),
                    AssociativeLink::new(src.clone(), tgt.clone(), LinkType::Causal, 0.80),
                )
                .await
                .unwrap();
        }

        // Cycle 1 (`max_llm_calls = 0`): Exec #3 is skipped, so Exec #8 closes the unconed diamond
        // offline via `jaccard_out = 1.0`, minting nascent spine `a_newer -> a_older`!
        let report1 = cortex
            .dream
            .run_cycle(forge.clone(), Arc::clone(&cortex), 0)
            .await
            .unwrap();
        let rem1 = report1
            .phases
            .iter()
            .find(|p| p.phase == "rem_recombination")
            .unwrap();
        assert_eq!(rem1.cavity_chords_minted, 1, "got {rem1:?}");
        assert_eq!(rem1.offline_rem_bridges, 1);

        let links_from_newer = cortex
            .storage
            .read()
            .await
            .sqlite
            .list_links_from(&a_newer.id)
            .await
            .unwrap();
        let chord = links_from_newer
            .iter()
            .find(|l| l.target_id == a_older.id && l.link_type == LinkType::Semantic)
            .expect("must orient Semantic cavity chord newer -> older");
        assert!(
            chord.is_nascent_spine(),
            "offline cavity chord must enter as a nascent spine: {chord:?}"
        );

        // Cycle 2 (`max_llm_calls = 0`): `a_newer -> a_older` triangulates the diamond, so 0 duplicate chords mint!
        let report2 = cortex
            .dream
            .run_cycle(forge, Arc::clone(&cortex), 0)
            .await
            .unwrap();
        let rem2 = report2
            .phases
            .iter()
            .find(|p| p.phase == "rem_recombination")
            .unwrap();
        assert_eq!(rem2.cavity_chords_minted, 0);
    }

    #[tokio::test]
    async fn t1_cavity_schema_synthesis_wires_source_cone_and_self_terminates_next_cycle() {
        let dir = TempDir::new().unwrap();
        let base_url = spawn_mock_dream_llm().await;
        let cortex = Arc::new(
            CerebroCortex::new_with_jepa_l5_and_topo(
                Config {
                    db_path: dir.path().join("topo_t1_llm.db"),
                    anthropic_key: None,
                    embed_model: "".into(),
                },
                JepaConfig::default(),
                L5Config::default(),
                TopoConfig::default(),
            )
            .await
            .unwrap(),
        );
        let dream = DreamEngine::with_provider(LlmProvider::OpenAiCompat {
            base_url,
            api_key: None,
            model: "mock-dream".into(),
        });
        let forge = VisibilityScope::for_agent(AgentId("FORGE".into()));

        // Seed 3 same-tag memories to ALSO exercise Exec #2 `pattern_extraction` `DerivedFrom` cone links (`T1.3`),
        // PLUS a clean 4-node diamond `{a1, a2} -> {b1, b2}` (with ZERO `episodes`!) to exercise Exec #3 Pass (c)!
        for txt in [
            "opsitem11 check port release before binary swap",
            "opsitem22 inspect journal tail during reload",
            "opsitem33 confirm health probe after restart",
        ] {
            cortex
                .remember(
                    txt,
                    Some(MemoryType::Episodic),
                    Some(vec!["ops-cluster".into()]),
                    Some(0.75),
                    forge.clone(),
                )
                .await
                .unwrap();
        }

        let b1 = cortex
            .remember(
                "alpha11 quartz crystal monolith",
                Some(MemoryType::Semantic),
                None,
                Some(0.85),
                forge.clone(),
            )
            .await
            .unwrap();
        let b2 = cortex
            .remember(
                "beta22 velvet lantern harbor",
                Some(MemoryType::Semantic),
                None,
                Some(0.85),
                forge.clone(),
            )
            .await
            .unwrap();
        let a1 = cortex
            .remember(
                "gamma33 cobalt turbine relay",
                Some(MemoryType::Episodic),
                None,
                Some(0.80),
                forge.clone(),
            )
            .await
            .unwrap();
        let a2 = cortex
            .remember(
                "delta44 saffron compass prism",
                Some(MemoryType::Episodic),
                None,
                Some(0.82),
                forge.clone(),
            )
            .await
            .unwrap();
        for (src, tgt) in [
            (&a1.id, &b1.id),
            (&a1.id, &b2.id),
            (&a2.id, &b1.id),
            (&a2.id, &b2.id),
        ] {
            cortex
                .associate(
                    src.clone(),
                    tgt.clone(),
                    AssociativeLink::new(src.clone(), tgt.clone(), LinkType::Causal, 0.80),
                )
                .await
                .unwrap();
        }

        // Cycle 1: Exec #2 extracts 1 procedure with 2 `DerivedFrom` cone links (`source_indices: [0, 1]`),
        // and Exec #3 Pass (c) synthesizes 1 `Schematic` cavity cone (`cavity_schemas_formed == 1`) with 4 `DerivedFrom` links!
        let rep1 = dream
            .run_cycle(forge.clone(), Arc::clone(&cortex), 10)
            .await
            .unwrap();
        let p2 = rep1
            .phases
            .iter()
            .find(|p| p.phase == "pattern_extraction")
            .unwrap();
        assert_eq!(p2.procedures_extracted, 1);
        assert_eq!(
            p2.links_created, 2,
            "Exec #2 must wire DerivedFrom cone links to source_indices: {p2:?}"
        );

        let p3 = rep1
            .phases
            .iter()
            .find(|p| p.phase == "schema_formation")
            .unwrap();
        assert_eq!(p3.cavity_schemas_formed, 1, "got {p3:?}");
        assert_eq!(p3.schemas_extracted, 1);
        assert_eq!(p3.links_created, 4);

        let schemas = cortex
            .storage
            .read()
            .await
            .sqlite
            .list_memories_scoped(
                &forge,
                &ListFilter {
                    memory_type: Some(MemoryType::Schematic),
                    limit: 10,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(schemas.len(), 1);
        assert!(schemas[0].tags.iter().any(|t| t == "cavity_closed"));
        assert_eq!(schemas[0].metadata["cavity_dim"], 1);
        let sources = cortex
            .neocortex
            .get_schema_sources(&cortex, &schemas[0].id.0, &forge)
            .await
            .unwrap();
        assert_eq!(sources.len(), 4);

        // Cycle 2: `S --DerivedFrom--> {a1, a2, b1, b2}` makes `is_coned(B) == true`,
        // so Pass (c) makes ZERO LLM calls and forms ZERO duplicate cavity schemas!
        let rep2 = dream
            .run_cycle(forge, Arc::clone(&cortex), 10)
            .await
            .unwrap();
        let p3_second = rep2
            .phases
            .iter()
            .find(|p| p.phase == "schema_formation")
            .unwrap();
        assert_eq!(
            p3_second.cavity_schemas_formed, 0,
            "Schematic source-cone must self-terminate Pass (c) on subsequent cycles: {p3_second:?}"
        );
        assert_eq!(p3_second.llm_calls, 0);
    }
}

// ===========================================================================
// Gate T2 — Waking Active-Subgraph Simplicial Coherence Recall (`D17`)
// ===========================================================================
mod topo_t2_waking_simplicial_recall {
    use cerebro::{
        config::{Config, JepaConfig, L5Config, TopoConfig},
        models::AssociativeLink,
        types::{AgentId, LinkType, MemoryType, Visibility, VisibilityScope},
        CerebroCortex,
    };

    #[tokio::test]
    async fn t2_converged_3simplex_sink_outranks_equal_basal_1d_star_in_nano_mode() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("t2_nano.db");

        let mk_cfg = || Config {
            db_path: db_path.clone(),
            embed_model: String::new(),
            anthropic_key: None,
        };
        let jepa_off = JepaConfig {
            enabled: false,
            ..JepaConfig::default()
        };
        let l5_off = L5Config {
            enabled: false,
            ..L5Config::default()
        };

        let cortex = CerebroCortex::new_with_jepa_l5_and_topo(
            mk_cfg(),
            jepa_off.clone(),
            l5_off.clone(),
            TopoConfig {
                mode: cerebro::config::TopologyMode::Always,
                ..TopoConfig::default()
            },
        )
        .await
        .unwrap();
        let scope = VisibilityScope::for_agent(AgentId("FORGE".into()));

        // All 9 memories use strictly disjoint synthetic tokens so `auto_link_locked`
        // adds zero ambient semantic/concept edges; only `q_seed` matches `"zzqseed99"`.
        let q_seed = cortex
            .remember(
                "zzqseed99 origin00",
                Some(MemoryType::Semantic),
                None,
                Some(0.60),
                scope.clone(),
            )
            .await
            .unwrap();

        // Subgraph A: 1D 3-spoke star `(s1, s2, s3) -> star_1d` (`max_dim == 1 => g_topo == 1.0`),
        // given slightly HIGHER salience (`0.72` vs `0.70`) so it wins when `TopoConfig.enabled == false`.
        let star_1d = cortex
            .remember(
                "alpha101 quartz",
                Some(MemoryType::Semantic),
                None,
                Some(0.72),
                scope.clone(),
            )
            .await
            .unwrap();
        let s1 = cortex
            .remember(
                "beta102 lantern",
                Some(MemoryType::Semantic),
                None,
                Some(0.50),
                scope.clone(),
            )
            .await
            .unwrap();
        let s2 = cortex
            .remember(
                "gamma103 turbine",
                Some(MemoryType::Semantic),
                None,
                Some(0.50),
                scope.clone(),
            )
            .await
            .unwrap();
        let s3 = cortex
            .remember(
                "delta104 compass",
                Some(MemoryType::Semantic),
                None,
                Some(0.50),
                scope.clone(),
            )
            .await
            .unwrap();

        // Subgraph B: converged directed 3-simplex `(v0 -> v1 -> v2 -> sink_3d)` (`max_dim == 3 => g_topo > 1.06`),
        // given slightly LOWER salience (`0.70`).
        let sink_3d = cortex
            .remember(
                "epsilon201 prism",
                Some(MemoryType::Semantic),
                None,
                Some(0.70),
                scope.clone(),
            )
            .await
            .unwrap();
        let v0 = cortex
            .remember(
                "zeta202 basalt",
                Some(MemoryType::Semantic),
                None,
                Some(0.50),
                scope.clone(),
            )
            .await
            .unwrap();
        let v1 = cortex
            .remember(
                "eta203 cobalt",
                Some(MemoryType::Semantic),
                None,
                Some(0.50),
                scope.clone(),
            )
            .await
            .unwrap();
        let v2 = cortex
            .remember(
                "theta204 zircon",
                Some(MemoryType::Semantic),
                None,
                Some(0.50),
                scope.clone(),
            )
            .await
            .unwrap();

        let edges = [
            // Equal Hop-1 bridges from `q_seed` into `star_1d` and `sink_3d`
            (&q_seed.id, &star_1d.id),
            (&q_seed.id, &sink_3d.id),
            // 1D 3-spoke star into `star_1d` (zero triangles)
            (&s1.id, &star_1d.id),
            (&s2.id, &star_1d.id),
            (&s3.id, &star_1d.id),
            // Directed 3-simplex (6 transitive edges) converging on `sink_3d`
            (&v0.id, &v1.id),
            (&v0.id, &v2.id),
            (&v0.id, &sink_3d.id),
            (&v1.id, &v2.id),
            (&v1.id, &sink_3d.id),
            (&v2.id, &sink_3d.id),
        ];
        for (src, tgt) in edges {
            cortex
                .associate(
                    src.clone(),
                    tgt.clone(),
                    AssociativeLink::new(src.clone(), tgt.clone(), LinkType::Causal, 0.80),
                )
                .await
                .unwrap();
        }

        // 1. Read-only control first with `TopoConfig.enabled == false`: `star_1d` (salience 0.72) outranks `sink_3d` (0.70).
        let cortex_topo_off = CerebroCortex::new_with_jepa_l5_and_topo(
            mk_cfg(),
            jepa_off,
            l5_off,
            TopoConfig {
                enabled: false,
                ..TopoConfig::default()
            },
        )
        .await
        .unwrap();
        let ro_off = cortex_topo_off
            .recall_readonly("zzqseed99", 5, scope.clone())
            .await
            .unwrap();
        let pos_star_off = ro_off
            .iter()
            .position(|(n, _, _)| n.id == star_1d.id)
            .unwrap();
        let pos_sink_off = ro_off
            .iter()
            .position(|(n, _, _)| n.id == sink_3d.id)
            .unwrap();
        assert!(
            pos_star_off < pos_sink_off,
            "with topology disabled, higher-salience 1D star must outrank 3-simplex sink: {ro_off:?}"
        );

        // 2. With `TopoConfig.enabled == true` (Nano tier default), `recall_readonly` and `recall_traced`
        //    promote `sink_3d` strictly ahead of `star_1d` and populate `RecallTrace.topology`!
        let ro_on = cortex
            .recall_readonly("zzqseed99", 5, scope.clone())
            .await
            .unwrap();
        let pos_star_ro = ro_on
            .iter()
            .position(|(n, _, _)| n.id == star_1d.id)
            .unwrap();
        let pos_sink_ro = ro_on
            .iter()
            .position(|(n, _, _)| n.id == sink_3d.id)
            .unwrap();
        assert!(
            pos_sink_ro < pos_star_ro,
            "recall_readonly must promote converged 3-simplex sink over 1D star"
        );

        let (hits_on, trace_on) = cortex
            .recall_traced("zzqseed99", 5, scope.clone())
            .await
            .unwrap();
        let pos_star_on = hits_on
            .iter()
            .position(|(n, _)| n.id == star_1d.id)
            .unwrap();
        let pos_sink_on = hits_on
            .iter()
            .position(|(n, _)| n.id == sink_3d.id)
            .unwrap();
        assert!(
            pos_sink_on < pos_star_on,
            "recall_traced must promote converged 3-simplex sink over 1D star: {hits_on:?}"
        );
        for (_, sc) in &hits_on {
            assert!((0.0..=1.0).contains(sc), "wire score clamped: {sc}");
        }

        let topo = trace_on
            .topology
            .expect("RecallTrace.topology must be populated when enabled");
        assert_eq!(topo.active_nodes, 9);
        assert_eq!(topo.active_edges, 11);
        assert_eq!(topo.simplex_counts, [9, 11, 4, 1, 0, 0]);
        assert_eq!(topo.max_dim, 3);
        assert_eq!(topo.euler_char, 1);
        assert_eq!(topo.betti_0, 1);
        assert_eq!(topo.betti_1, 0);
        assert!(
            topo.simplex_boosts
                .iter()
                .any(|(id, g)| *id == sink_3d.id && *g > 1.05),
            "simplex_boosts must log sink_3d boost > 1.05, got {:?}",
            topo.simplex_boosts
        );
        assert!(
            topo.simplex_boosts.iter().all(|(id, _)| *id != star_1d.id),
            "1D star node must keep g_topo == 1.0 and stay out of simplex_boosts"
        );

        // And `recall_traced` with `TopoConfig.enabled == false` omits `trace.topology` (`None`).
        let (_, trace_off) = cortex_topo_off
            .recall_traced("zzqseed99", 5, scope)
            .await
            .unwrap();
        assert!(trace_off.topology.is_none());
    }

    #[tokio::test]
    async fn t2_private_foreign_vertex_never_completes_phantom_simplex() {
        let dir = tempfile::tempdir().unwrap();
        let cortex = CerebroCortex::new_with_jepa_l5_and_topo(
            Config {
                db_path: dir.path().join("t2_priv.db"),
                embed_model: String::new(),
                anthropic_key: None,
            },
            JepaConfig {
                enabled: false,
                ..JepaConfig::default()
            },
            L5Config {
                enabled: false,
                ..L5Config::default()
            },
            TopoConfig::default(),
        )
        .await
        .unwrap();
        let alice = VisibilityScope::for_agent(AgentId("ALICE".into()));
        let bob = VisibilityScope::for_agent(AgentId("BOB".into()));

        let q_seed = cortex
            .remember(
                "zzprivq88 anchor01",
                Some(MemoryType::Semantic),
                None,
                Some(0.75),
                bob.clone(),
            )
            .await
            .unwrap();
        let u_node = cortex
            .remember(
                "spoke202 quartz",
                Some(MemoryType::Semantic),
                None,
                Some(0.70),
                bob.clone(),
            )
            .await
            .unwrap();
        let v_node = cortex
            .remember(
                "spoke303 cobalt",
                Some(MemoryType::Semantic),
                None,
                Some(0.70),
                bob.clone(),
            )
            .await
            .unwrap();

        // Visible 1D chain `q_seed -> u_node -> v_node` (zero visible triangles!).
        for (src, tgt) in [(&q_seed.id, &u_node.id), (&u_node.id, &v_node.id)] {
            cortex
                .associate(
                    src.clone(),
                    tgt.clone(),
                    AssociativeLink::new(src.clone(), tgt.clone(), LinkType::Causal, 0.85),
                )
                .await
                .unwrap();
        }

        // Alice inserts a Private memory bridging `{q_seed, u_node, alice_priv, v_node}` into triangles!
        let alice_priv = cortex
            .remember_with_visibility(
                "secret404 zircon",
                Some(MemoryType::Semantic),
                None,
                Some(0.80),
                alice.clone(),
                Some(Visibility::Private),
            )
            .await
            .unwrap();

        // Close `(q_seed -> u_node -> alice_priv)` and `(u_node -> alice_priv -> v_node)` triangles via Alice's private vertex
        for (src, tgt) in [
            (&q_seed.id, &alice_priv.id),
            (&u_node.id, &alice_priv.id),
            (&alice_priv.id, &v_node.id),
        ] {
            cortex
                .associate(
                    src.clone(),
                    tgt.clone(),
                    AssociativeLink::new(src.clone(), tgt.clone(), LinkType::Causal, 0.85),
                )
                .await
                .unwrap();
        }

        // Positive control: Alice can access her private vertex, so she observes triangles (`max_dim == 2`).
        let (_, alice_trace) = cortex.recall_traced("zzprivq88", 5, alice).await.unwrap();
        let alice_topo = alice_trace.topology.unwrap();
        assert_eq!(alice_topo.active_nodes, 4);
        assert_eq!(alice_topo.simplex_counts[2], 2);
        assert_eq!(alice_topo.max_dim, 2);

        // Isolation invariant (`D5`): Bob cannot access `alice_priv`, so it NEVER enters `active_vertices`
        // and NEVER completes a phantom triangle or boosts `u_node` / `v_node`!
        let (_, bob_trace) = cortex.recall_traced("zzprivq88", 5, bob).await.unwrap();
        let bob_topo = bob_trace.topology.unwrap();
        assert_eq!(bob_topo.active_nodes, 3);
        assert_eq!(bob_topo.active_edges, 2);
        assert_eq!(bob_topo.simplex_counts[2], 0);
        assert_eq!(bob_topo.max_dim, 1);
        assert!(bob_topo.simplex_boosts.is_empty());
    }
}

// ===========================================================================
// Gate T3 — Simplex-Shielded Spine TTL, Maximal 1-Simplex Weed Pruning & `/stats.topology` (`D17`)
// ===========================================================================
mod topo_t3_shielding_pruning_and_telemetry {
    use std::sync::Arc;

    use cerebro::{
        config::{Config, JepaConfig, L5Config, TopoConfig},
        models::AssociativeLink,
        types::{AgentId, LinkType, MemoryType, VisibilityScope},
        CerebroCortex,
    };
    use chrono::{Duration, Utc};

    async fn make_t3_cortex(dir: &tempfile::TempDir, name: &str) -> Arc<CerebroCortex> {
        Arc::new(
            CerebroCortex::new_with_jepa_l5_and_topo(
                Config {
                    db_path: dir.path().join(name),
                    embed_model: String::new(),
                    anthropic_key: None,
                },
                JepaConfig {
                    enabled: false,
                    ..JepaConfig::default()
                },
                L5Config {
                    enabled: true,
                    nascent_ttl_days: 7.0,
                    ..L5Config::default()
                },
                TopoConfig::default(),
            )
            .await
            .unwrap(),
        )
    }

    #[tokio::test]
    async fn t3_simplex_shielding_splits_nascent_spine_ttl_between_3_5d_and_10_5d() {
        let dir = tempfile::tempdir().unwrap();
        let cortex = make_t3_cortex(&dir, "t3_shielding.db").await;
        let forge = VisibilityScope::for_agent(AgentId("FORGE".into()));

        // Disjoint synthetic vocabulary so zero auto-links form.
        let n_iso_a = cortex
            .remember(
                "iso101 quartz",
                Some(MemoryType::Semantic),
                None,
                Some(0.75),
                forge.clone(),
            )
            .await
            .unwrap();
        let n_iso_b = cortex
            .remember(
                "iso102 cobalt",
                Some(MemoryType::Semantic),
                None,
                Some(0.75),
                forge.clone(),
            )
            .await
            .unwrap();

        let n_tri_a = cortex
            .remember(
                "tri201 lantern",
                Some(MemoryType::Semantic),
                None,
                Some(0.75),
                forge.clone(),
            )
            .await
            .unwrap();
        let n_tri_b = cortex
            .remember(
                "tri202 turbine",
                Some(MemoryType::Semantic),
                None,
                Some(0.75),
                forge.clone(),
            )
            .await
            .unwrap();
        let n_tri_c = cortex
            .remember(
                "tri203 compass",
                Some(MemoryType::Semantic),
                None,
                Some(0.75),
                forge.clone(),
            )
            .await
            .unwrap();

        let n_old_a = cortex
            .remember(
                "old301 prism",
                Some(MemoryType::Semantic),
                None,
                Some(0.75),
                forge.clone(),
            )
            .await
            .unwrap();
        let n_old_b = cortex
            .remember(
                "old302 basalt",
                Some(MemoryType::Semantic),
                None,
                Some(0.75),
                forge.clone(),
            )
            .await
            .unwrap();
        let n_old_c = cortex
            .remember(
                "old303 zircon",
                Some(MemoryType::Semantic),
                None,
                Some(0.75),
                forge.clone(),
            )
            .await
            .unwrap();

        let now = Utc::now();
        let five_days_ago = now - Duration::days(5);
        let eleven_days_ago = now - Duration::days(11);

        // 1. 5-day-old isolated nascent spine (`>= 3.5d`, 0 triangles) -> MUST PRUNE!
        cortex
            .associate(
                n_iso_a.id.clone(),
                n_iso_b.id.clone(),
                AssociativeLink {
                    source_id: n_iso_a.id.clone(),
                    target_id: n_iso_b.id.clone(),
                    link_type: LinkType::Semantic,
                    weight: 0.28,
                    created_at: five_days_ago,
                    last_traversed: Some(five_days_ago),
                    traversal_count: 0,
                },
            )
            .await
            .unwrap();

        // 2. 5-day-old triangle-shielded nascent spine (`5d < 10.5d`, inside `{n_tri_a, n_tri_b, n_tri_c}`) -> MUST SURVIVE!
        cortex
            .associate(
                n_tri_a.id.clone(),
                n_tri_b.id.clone(),
                AssociativeLink {
                    source_id: n_tri_a.id.clone(),
                    target_id: n_tri_b.id.clone(),
                    link_type: LinkType::Semantic,
                    weight: 0.28,
                    created_at: five_days_ago,
                    last_traversed: Some(five_days_ago),
                    traversal_count: 0,
                },
            )
            .await
            .unwrap();
        for (src, tgt) in [(&n_tri_a.id, &n_tri_c.id), (&n_tri_c.id, &n_tri_b.id)] {
            cortex
                .associate(
                    src.clone(),
                    tgt.clone(),
                    AssociativeLink::new(src.clone(), tgt.clone(), LinkType::Causal, 0.80),
                )
                .await
                .unwrap();
        }

        // 3. 11-day-old triangle-shielded nascent spine (`11d >= 10.5d`) -> MUST PRUNE!
        cortex
            .associate(
                n_old_a.id.clone(),
                n_old_b.id.clone(),
                AssociativeLink {
                    source_id: n_old_a.id.clone(),
                    target_id: n_old_b.id.clone(),
                    link_type: LinkType::Semantic,
                    weight: 0.28,
                    created_at: eleven_days_ago,
                    last_traversed: Some(eleven_days_ago),
                    traversal_count: 0,
                },
            )
            .await
            .unwrap();
        for (src, tgt) in [(&n_old_a.id, &n_old_c.id), (&n_old_c.id, &n_old_b.id)] {
            cortex
                .associate(
                    src.clone(),
                    tgt.clone(),
                    AssociativeLink::new(src.clone(), tgt.clone(), LinkType::Causal, 0.80),
                )
                .await
                .unwrap();
        }

        let rep = cortex
            .dream
            .run_cycle(forge, Arc::clone(&cortex), 0)
            .await
            .unwrap();
        let p7 = rep.phases.iter().find(|p| p.phase == "pruning").unwrap();
        assert_eq!(
            p7.spines_pruned, 2,
            "expected iso(5d) + old_tri(11d) pruned: {p7:?}"
        );

        let st = cortex.storage.read().await;
        assert!(
            !st.sqlite
                .has_structural_link_between(&n_iso_a.id, &n_iso_b.id)
                .await
                .unwrap(),
            "5d isolated nascent spine must expire at 3.5d"
        );
        assert!(
            st.sqlite
                .list_links_from(&n_tri_a.id)
                .await
                .unwrap()
                .iter()
                .any(|l| l.target_id == n_tri_b.id && l.link_type == LinkType::Semantic),
            "5d triangle-shielded nascent spine must survive up to 10.5d"
        );
        assert!(
            !st.sqlite
                .has_structural_link_between(&n_old_a.id, &n_old_b.id)
                .await
                .unwrap(),
            "11d triangle-shielded nascent spine must expire past 10.5d"
        );
    }

    #[tokio::test]
    async fn t3_surgical_maximal_1simplex_weed_pruning_respects_triangles_types_and_d5_ownership() {
        let dir = tempfile::tempdir().unwrap();
        let cortex = make_t3_cortex(&dir, "t3_weeds.db").await;
        let forge = VisibilityScope::for_agent(AgentId("FORGE".into()));
        let alice = VisibilityScope::for_agent(AgentId("ALICE".into()));

        let w_src = cortex
            .remember(
                "weed101 quartz",
                Some(MemoryType::Semantic),
                None,
                Some(0.70),
                forge.clone(),
            )
            .await
            .unwrap();
        let w_tgt = cortex
            .remember(
                "weed102 cobalt",
                Some(MemoryType::Semantic),
                None,
                Some(0.70),
                forge.clone(),
            )
            .await
            .unwrap();

        let tri_a = cortex
            .remember(
                "wtri201 lantern",
                Some(MemoryType::Semantic),
                None,
                Some(0.70),
                forge.clone(),
            )
            .await
            .unwrap();
        let tri_b = cortex
            .remember(
                "wtri202 turbine",
                Some(MemoryType::Semantic),
                None,
                Some(0.70),
                forge.clone(),
            )
            .await
            .unwrap();
        let tri_c = cortex
            .remember(
                "wtri203 compass",
                Some(MemoryType::Semantic),
                None,
                Some(0.70),
                forge.clone(),
            )
            .await
            .unwrap();

        let caus_a = cortex
            .remember(
                "wcaus301 prism",
                Some(MemoryType::Semantic),
                None,
                Some(0.70),
                forge.clone(),
            )
            .await
            .unwrap();
        let caus_b = cortex
            .remember(
                "wcaus302 basalt",
                Some(MemoryType::Semantic),
                None,
                Some(0.70),
                forge.clone(),
            )
            .await
            .unwrap();

        let strong_a = cortex
            .remember(
                "wstr401 zircon",
                Some(MemoryType::Semantic),
                None,
                Some(0.70),
                forge.clone(),
            )
            .await
            .unwrap();
        let strong_b = cortex
            .remember(
                "wstr402 garnet",
                Some(MemoryType::Semantic),
                None,
                Some(0.70),
                forge.clone(),
            )
            .await
            .unwrap();

        let alice_src = cortex
            .remember(
                "walice501 topaz",
                Some(MemoryType::Semantic),
                None,
                Some(0.70),
                alice,
            )
            .await
            .unwrap();
        let alice_tgt = cortex
            .remember(
                "walice502 beryl",
                Some(MemoryType::Semantic),
                None,
                Some(0.70),
                forge.clone(),
            )
            .await
            .unwrap();

        let old_ts = Utc::now() - Duration::days(35);

        // 1. True maximal 1-simplex weed: 35d old, `Semantic`, `w = 0.38 <= 0.40`, `last_traversed = None`, `traversal_count = 0`, FORGE-owned -> PRUNE!
        for (src, tgt, lt, w) in [
            (&w_src.id, &w_tgt.id, LinkType::Semantic, 0.38),
            // 2. Triangle-embedded `w = 0.38` Semantic link -> SURVIVE!
            (&tri_a.id, &tri_b.id, LinkType::Semantic, 0.38),
            // 3. `Causal` `w = 0.38` maximal 1-simplex -> SURVIVE!
            (&caus_a.id, &caus_b.id, LinkType::Causal, 0.38),
            // 4. `Semantic` `w = 0.45 > 0.40` maximal 1-simplex -> SURVIVE!
            (&strong_a.id, &strong_b.id, LinkType::Semantic, 0.45),
            // 5. Foreign ALICE-owned `ms.agent_id` `w = 0.38` maximal 1-simplex -> SURVIVE (`D5`)!
            (&alice_src.id, &alice_tgt.id, LinkType::Semantic, 0.38),
        ] {
            cortex
                .associate(
                    src.clone(),
                    tgt.clone(),
                    AssociativeLink {
                        source_id: src.clone(),
                        target_id: tgt.clone(),
                        link_type: lt,
                        weight: w,
                        created_at: old_ts,
                        last_traversed: None,
                        traversal_count: 0,
                    },
                )
                .await
                .unwrap();
        }
        for (src, tgt) in [(&tri_a.id, &tri_c.id), (&tri_c.id, &tri_b.id)] {
            cortex
                .associate(
                    src.clone(),
                    tgt.clone(),
                    AssociativeLink::new(src.clone(), tgt.clone(), LinkType::Causal, 0.80),
                )
                .await
                .unwrap();
        }

        let rep = cortex
            .dream
            .run_cycle(forge, Arc::clone(&cortex), 0)
            .await
            .unwrap();
        let p7 = rep.phases.iter().find(|p| p.phase == "pruning").unwrap();
        assert_eq!(p7.maximal_1simplices_pruned, 1, "got {p7:?}");

        let st = cortex.storage.read().await;
        assert!(
            !st.sqlite
                .has_structural_link_between(&w_src.id, &w_tgt.id)
                .await
                .unwrap(),
            "stale owned Semantic maximal 1-simplex weed must be pruned"
        );
        assert!(st
            .sqlite
            .list_links_from(&tri_a.id)
            .await
            .unwrap()
            .iter()
            .any(|l| l.target_id == tri_b.id && l.link_type == LinkType::Semantic));
        assert!(st
            .sqlite
            .has_structural_link_between(&caus_a.id, &caus_b.id)
            .await
            .unwrap());
        assert!(st
            .sqlite
            .has_structural_link_between(&strong_a.id, &strong_b.id)
            .await
            .unwrap());
        assert!(
            st.sqlite
                .has_structural_link_between(&alice_src.id, &alice_tgt.id)
                .await
                .unwrap(),
            "D5 write-ownership must protect ALICE-owned maximal 1-simplex from FORGE prune"
        );
    }

    #[tokio::test]
    async fn t3_generation_cached_topology_stats_invalidates_on_mutation_and_keeps_by_type_strict_i64(
    ) {
        let dir = tempfile::tempdir().unwrap();
        let cortex = make_t3_cortex(&dir, "t3_stats.db").await;
        let forge = VisibilityScope::for_agent(AgentId("FORGE".into()));

        let a = cortex
            .remember(
                "stat101 quartz",
                Some(MemoryType::Semantic),
                None,
                Some(0.80),
                forge.clone(),
            )
            .await
            .unwrap();
        let b = cortex
            .remember(
                "stat102 cobalt",
                Some(MemoryType::Semantic),
                None,
                Some(0.80),
                forge.clone(),
            )
            .await
            .unwrap();
        let c = cortex
            .remember(
                "stat103 lantern",
                Some(MemoryType::Semantic),
                None,
                Some(0.80),
                forge.clone(),
            )
            .await
            .unwrap();

        // Open 2-edge wedge `a -> b` and `b -> c` (2 maximal 1-simplices, 0 triangles).
        for (src, tgt) in [(&a.id, &b.id), (&b.id, &c.id)] {
            cortex
                .associate(
                    src.clone(),
                    tgt.clone(),
                    AssociativeLink::new(src.clone(), tgt.clone(), LinkType::Causal, 0.80),
                )
                .await
                .unwrap();
        }

        let s1 = cortex
            .stats_with_telemetry(&VisibilityScope::global())
            .await
            .unwrap();
        // J-S5 forward-compatibility lock: every value in `by_type` is strictly an integer (`i64`).
        let by_type = s1["by_type"].as_object().unwrap();
        assert!(!by_type.is_empty());
        for (k, val) in by_type {
            assert!(
                val.as_i64().is_some(),
                "by_type[{k}] must stay strict i64 for ui-slint, got {val}"
            );
        }
        assert_eq!(s1["topology"]["enabled"], true);
        assert_eq!(s1["topology"]["structural_edges"], 2);
        assert_eq!(
            s1["topology"]["simplex_counts"],
            serde_json::json!([3, 2, 0, 0, 0])
        );
        assert_eq!(s1["topology"]["max_dim"], 1);
        assert_eq!(s1["topology"]["maximal_1_simplices"], 2);

        // Close the transitive triangle `a -> c` in-process (`PRAGMA data_version` unchanged on own connection!):
        // `GraphStore.generation` MUST bump and invalidate `topo_stats_cache` immediately!
        let gen_before = cortex.storage.read().await.graph.generation;
        cortex
            .associate(
                a.id.clone(),
                c.id.clone(),
                AssociativeLink::new(a.id.clone(), c.id.clone(), LinkType::Causal, 0.80),
            )
            .await
            .unwrap();
        let gen_after = cortex.storage.read().await.graph.generation;
        assert!(gen_after > gen_before);

        let s2 = cortex
            .stats_with_telemetry(&VisibilityScope::global())
            .await
            .unwrap();
        assert_eq!(s2["topology"]["structural_edges"], 3);
        assert_eq!(
            s2["topology"]["simplex_counts"],
            serde_json::json!([3, 3, 1, 0, 0])
        );
        assert_eq!(s2["topology"]["max_dim"], 2);
        assert_eq!(s2["topology"]["euler_char"], 1);
        assert_eq!(s2["topology"]["maximal_1_simplices"], 0);
    }
}

// ============================================================================
// Gate P3: Acoustic (`.wav`) & Somatic (`*.vitals.json`) Ingestion, BTSP Hazard,
// and `audio_bridge_v1` / `soma_bridge_v1` Non-Square Stiefel Docking (`D19`)
// ============================================================================
mod platonic_p3_audio_and_soma_columns {
    use cerebro::{
        config::{Config, JepaConfig, L5Config, EMBEDDING_DIM},
        ingest::{ingest_file, FileKind},
        types::{AgentId, MemoryLayer, MemoryType, VisibilityScope},
        CerebroCortex,
    };
    use tempfile::TempDir;

    fn make_mini_wav_16khz() -> Vec<u8> {
        let sr = 16_000u32;
        let ch = 1u16;
        let frames = 3_200usize; // 0.20s
        let data_bytes = frames * 2;
        let mut wav = Vec::with_capacity(44 + data_bytes);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((36 + data_bytes) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&ch.to_le_bytes());
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data_bytes as u32).to_le_bytes());
        let tau = std::f32::consts::TAU;
        for n in 0..frames {
            let s = (0.5 * (tau * 440.0 * (n as f32) / (sr as f32)).sin() * 32767.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
        }
        wav
    }

    fn axis(dim: usize, idx: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; dim];
        v[idx % dim] = 1.0;
        v
    }

    #[tokio::test]
    async fn ingest_wav_and_vitals_json_triggers_somatic_btsp_and_trains_stiefel_bridges() {
        let dir = TempDir::new().unwrap();
        let cfg = Config {
            db_path: dir.path().join("p3_columns.db"),
            anthropic_key: None,
            embed_model: "".into(),
        };
        let jepa_cfg = JepaConfig {
            enabled: true,
            min_steps: 1,
            ..JepaConfig::default()
        };
        let l5_cfg = L5Config {
            enabled: true,
            ..L5Config::default()
        };
        let cortex = std::sync::Arc::new(
            CerebroCortex::new_with_jepa_and_l5(cfg, jepa_cfg, l5_cfg)
                .await
                .unwrap(),
        );
        let scope = VisibilityScope::for_agent(AgentId("FORGE".into()));

        // 1. Ingest a `.wav` file via unchanged `ingest_file` contract (`D3`).
        let wav_path = dir.path().join("tone_440hz.wav");
        std::fs::write(&wav_path, make_mini_wav_16khz()).unwrap();
        let wav_rep = ingest_file(&cortex, &wav_path, vec!["lab".into()], scope.clone())
            .await
            .unwrap();
        assert_eq!(wav_rep.kind, Some(FileKind::Audio));
        assert_eq!(wav_rep.memories_imported, 1);

        // 2. Ingest a `*.vitals.json` somatic telemetry window with an acute OOM/thermal tail spike!
        let vitals_path = dir.path().join("htpc_pi5.vitals.json");
        std::fs::write(
            &vitals_path,
            r#"{"node":"pi5-htpc","channels":{"cpu_temp_c":[55,55,56,55,55,56,55,55,56,55,55,95],"ram_pct":[50,51,50,51,50,51,50,51,50,51,50,99]}}"#,
        )
        .unwrap();
        let vit_rep = ingest_file(&cortex, &vitals_path, vec!["colony".into()], scope.clone())
            .await
            .unwrap();
        assert_eq!(vit_rep.kind, Some(FileKind::Telemetry));
        assert_eq!(vit_rep.memories_imported, 1);

        let vit_id = cerebro::types::MemoryId(vit_rep.memory_ids[0].clone());
        let vit_node = cortex
            .storage
            .read()
            .await
            .sqlite
            .get_memory(&vit_id, &scope)
            .await
            .unwrap()
            .unwrap();
        assert!(vit_node.tags.iter().any(|t| t == "soma"));
        assert!(vit_node.tags.iter().any(|t| t == "somatic_hazard"));
        assert_eq!(vit_node.layer, MemoryLayer::LongTerm);
        assert_eq!(vit_node.metadata["l5_plasticity"], "btsp_plateau");

        // 3. Seed 8 somatic `256d` (`out_dim = 384 > in_dim = 256`!) & 8 acoustic `512d` pairs
        // and verify Dream Exec #1 docks BOTH `soma_bridge_v1` and `audio_bridge_v1`!
        for idx in 0..8 {
            let n = cortex
                .remember(
                    format!("somatic & acoustic calibration observation number {idx}"),
                    Some(MemoryType::Episodic),
                    Some(vec!["calibration".into()]),
                    Some(0.7),
                    scope.clone(),
                )
                .await
                .unwrap();
            let hub_vec = axis(EMBEDDING_DIM, 10 + idx);
            let soma_vec = axis(256, 30 + idx);
            let audio_vec = axis(512, 60 + idx);
            let st = cortex.storage.read().await;
            st.vector
                .store_raw_embedding(&n.id, &hub_vec)
                .await
                .unwrap();
            st.sqlite
                .store_modality_metadata_embedding(
                    &n.id,
                    cerebro::jepa::META_KEY_SOMA_EMBEDDING,
                    &soma_vec,
                )
                .await
                .unwrap();
            st.sqlite
                .store_modality_metadata_embedding(
                    &n.id,
                    cerebro::jepa::META_KEY_AUDIO_EMBEDDING,
                    &audio_vec,
                )
                .await
                .unwrap();
        }

        let dream_rep = cortex
            .dream
            .run_cycle(scope.clone(), std::sync::Arc::clone(&cortex), 0)
            .await
            .unwrap();
        assert!(dream_rep.success);
        assert!(cortex.jepa_snapshot().ready_soma_bridge().is_some());
        assert!(cortex.jepa_snapshot().ready_audio_bridge().is_some());

        let projected_soma = cortex.project_soma_to_hub(&axis(256, 34)).unwrap();
        let target_hub = axis(EMBEDDING_DIM, 14);
        let cos_soma: f32 = projected_soma
            .iter()
            .zip(target_hub.iter())
            .map(|(a, b)| a * b)
            .sum();
        assert!(
            cos_soma > 0.99,
            "non-square 256 -> 384 soma_bridge_v1 Stiefel projection must recover hub axis 14 (got {cos_soma:.4})"
        );

        let stats = cortex.stats_with_telemetry(&scope).await.unwrap();
        let bridges = stats["platonic"]["bridges_loaded"].as_array().unwrap();
        assert!(bridges.iter().any(|b| b == "audio_bridge_v1"));
        assert!(bridges.iter().any(|b| b == "soma_bridge_v1"));
    }

    #[test]
    fn platonic_p4_foundry_cjep_roundtrip() {
        let workspace_root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf();
        let script = workspace_root.join("scripts/foundry/fit_stiefel_hub.py");
        let dir = TempDir::new().unwrap();

        // 1. `out_dim <= in_dim` (`384 <- 1536`, e.g., `Q_vis_clip_1536_to_hub.cjep`).
        let vis_cjep = dir.path().join("Q_vis_clip_1536_to_hub.cjep");
        let st_vis = std::process::Command::new("python3")
            .arg("-I")
            .arg(&script)
            .arg("--export-synthetic")
            .arg("--out-dim")
            .arg("64")
            .arg("--in-dim")
            .arg("128")
            .arg("--out")
            .arg(&vis_cjep)
            .status()
            .expect("python3 -I must run fit_stiefel_hub.py");
        assert!(st_vis.success());

        let bridge_vis =
            cerebro::jepa::StiefelBridge::from_cjep_bytes(&std::fs::read(&vis_cjep).unwrap())
                .unwrap();
        assert_eq!(bridge_vis.out_dim, 64);
        assert_eq!(bridge_vis.in_dim, 128);
        assert!(bridge_vis.is_centered());
        assert!((bridge_vis.heldout_cosine - 0.9125).abs() < 1e-5);
        assert!(bridge_vis.matched_decoder_sigma().is_finite());
        assert!(
            bridge_vis.orthogonality_frobenius_error() < 1e-5,
            "Q*Q^T residual too high: {}",
            bridge_vis.orthogonality_frobenius_error()
        );
        let x_in: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.13).cos()).collect();
        let y_hub = bridge_vis.project_to_hub(&x_in);
        assert_eq!(y_hub.len(), 64);
        let y_norm: f32 = y_hub.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((y_norm - 1.0).abs() < 1e-5);

        // 2. `out_dim > in_dim` (`768 <- 384`, e.g., `Q_tier_384_to_768.cjep`).
        let tier_cjep = dir.path().join("Q_tier_384_to_768.cjep");
        let st_tier = std::process::Command::new("python3")
            .arg("-I")
            .arg(&script)
            .arg("--export-synthetic")
            .arg("--out-dim")
            .arg("128")
            .arg("--in-dim")
            .arg("64")
            .arg("--out")
            .arg(&tier_cjep)
            .status()
            .expect("python3 -I must run fit_stiefel_hub.py");
        assert!(st_tier.success());

        let bridge_tier =
            cerebro::jepa::StiefelBridge::from_cjep_bytes(&std::fs::read(&tier_cjep).unwrap())
                .unwrap();
        assert_eq!(bridge_tier.out_dim, 128);
        assert_eq!(bridge_tier.in_dim, 64);
        assert!(
            bridge_tier.orthogonality_frobenius_error() < 1e-5,
            "Q^T*Q residual too high: {}",
            bridge_tier.orthogonality_frobenius_error()
        );
        let x_384: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.17).sin()).collect();
        let y_768 = bridge_tier.project_to_hub(&x_384);
        let x_back = bridge_tier.project_from_hub(&y_768);
        assert_eq!(y_768.len(), 128);
        assert_eq!(x_back.len(), 64);
    }

    #[tokio::test]
    async fn d22_e1_e2_conversational_nano_recall_and_auto_density_topology_gate() {
        let dir = tempfile::tempdir().unwrap();
        let cortex = CerebroCortex::new_with_jepa_l5_and_topo(
            Config {
                db_path: dir.path().join("d22_e1_e2.db"),
                embed_model: String::new(),
                anthropic_key: None,
            },
            cerebro::config::JepaConfig {
                enabled: false,
                ..Default::default()
            },
            cerebro::config::L5Config {
                enabled: false,
                ..Default::default()
            },
            cerebro::config::TopoConfig::default(), // `AutoDensity` default!
        )
        .await
        .unwrap();
        let scope = VisibilityScope::for_agent(AgentId("FORGE".into()));

        // 1. Slice E1: Conversational multi-word Nano recall where not all query tokens exist in target memory,
        //    plus an intra-session filler triangle (`session:99`) that has slightly lower salience (`0.68`)
        //    than the concise answer (`0.72`) and must NOT be over-boosted in `AutoDensity` mode (`betti_1 == 0`)!
        let ans = cortex
            .remember(
                "Melanie painted a glowing alpine sunrise over Lake Tahoe in October",
                Some(MemoryType::Episodic),
                Some(vec!["session:1".into()]),
                Some(0.72),
                scope.clone(),
            )
            .await
            .unwrap();
        let f0 = cortex
            .remember(
                "Filler turn zero mentioning Lake views and trail maps",
                Some(MemoryType::Episodic),
                Some(vec!["session:99".into()]),
                Some(0.68),
                scope.clone(),
            )
            .await
            .unwrap();
        let f1 = cortex
            .remember(
                "Filler turn one continuing trail chat inside verbose dump",
                Some(MemoryType::Episodic),
                Some(vec!["session:99".into()]),
                Some(0.68),
                scope.clone(),
            )
            .await
            .unwrap();
        let f2 = cortex
            .remember(
                "Filler turn two concluding single session triangle sink",
                Some(MemoryType::Episodic),
                Some(vec!["session:99".into()]),
                Some(0.71),
                scope.clone(),
            )
            .await
            .unwrap();

        for (u, v) in [(&f0.id, &f1.id), (&f1.id, &f2.id), (&f0.id, &f2.id)] {
            cortex
                .associate(
                    u.clone(),
                    v.clone(),
                    cerebro::models::AssociativeLink::new(
                        u.clone(),
                        v.clone(),
                        cerebro::types::LinkType::Temporal,
                        0.78,
                    ),
                )
                .await
                .unwrap();
        }

        let (hits, trace) = cortex
            .recall_traced(
                "What did Melanie say she painted during her trip to Lake Tahoe?",
                4,
                scope,
            )
            .await
            .unwrap();
        assert!(
            !hits.is_empty(),
            "Nano disjunction FTS5 recall must find answer"
        );
        assert_eq!(
            hits[0].0.id, ans.id,
            "exact phrase + entity answer must rank #1"
        );
        let topo = trace
            .topology
            .expect("AutoDensity still populates Lucida RecallTrace.topology telemetry");
        assert_eq!(topo.betti_1, 0);
        assert_eq!(topo.alpha_topo, 0.0);
        assert!(
            topo.simplex_boosts.is_empty(),
            "contractible single-session filler triangle must receive zero g_topo boost in AutoDensity: {topo:?}"
        );
    }
}
