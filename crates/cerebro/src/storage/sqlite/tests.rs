use chrono::Utc;
use rusqlite::params;
use tempfile::TempDir;

use super::*;
use crate::{
    models::{AssociativeLink, MemoryNode},
    storage::vector::{vec_to_blob, VectorStore},
    types::{AgentId, LinkType, MemoryLayer, MemoryType, Visibility, VisibilityScope},
};

#[tokio::test]
async fn list_missing_embeddings_lists_only_live_vectorless_rows() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();

    let mut old = MemoryNode::new("oldest, no vector", MemoryType::Semantic);
    old.created_at = Utc::now() - chrono::Duration::hours(2);
    old.updated_at = old.created_at;
    let newer = MemoryNode::new("newer, no vector", MemoryType::Semantic);
    let vectored = MemoryNode::new("has a vector", MemoryType::Semantic);
    let deleted = MemoryNode::new("deleted, no vector", MemoryType::Semantic);
    for n in [&old, &newer, &vectored, &deleted] {
        store.insert_memory(n).await.unwrap();
    }
    {
        let conn = store.conn.lock().await;
        conn.execute(
            "UPDATE memories SET embedding = X'00' WHERE id = ?1",
            params![vectored.id.0],
        )
        .unwrap();
    }
    store
        .delete_memory(&deleted.id, &VisibilityScope::global())
        .await
        .unwrap();

    let missing = store.list_missing_embeddings(10).await.unwrap();
    let ids: Vec<_> = missing.iter().map(|(id, _)| id.0.as_str()).collect();
    assert_eq!(
        ids,
        vec![old.id.0.as_str(), newer.id.0.as_str()],
        "live vector-less rows only, oldest first"
    );
    assert_eq!(missing[0].1, "oldest, no vector");
}

#[tokio::test]
async fn memory_health_reports_graph_fragmentation() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();

    let mk = |content: &str| MemoryNode::new(content, MemoryType::Semantic);
    let link = |a: &MemoryNode, b: &MemoryNode, traversed: bool| AssociativeLink {
        source_id: a.id.clone(),
        target_id: b.id.clone(),
        link_type: LinkType::Semantic,
        weight: 0.5,
        created_at: Utc::now(),
        last_traversed: traversed.then(Utc::now),
        traversal_count: i64::from(traversed) as u32,
    };

    let a0 = mk("main component anchor");
    let a1 = mk("main component middle");
    let a2 = mk("main component tail");
    let mut b0 = mk("island member private to bob");
    b0.agent_id = Some(AgentId("bob".into()));
    b0.visibility = Visibility::Private;
    let b1 = mk("island member shared");
    let iso = mk("all alone, no links at all");
    let dead = mk("soft-deleted endpoint");
    for m in [&a0, &a1, &a2, &b0, &b1, &iso, &dead] {
        store.insert_memory(m).await.unwrap();
    }
    store.insert_link(&link(&a0, &a1, true)).await.unwrap();
    store.insert_link(&link(&a1, &a2, false)).await.unwrap();
    store.insert_link(&link(&b0, &b1, false)).await.unwrap();
    store.insert_link(&link(&dead, &a0, false)).await.unwrap();
    store
        .delete_memory(&dead.id, &VisibilityScope::global())
        .await
        .unwrap();

    let health = store
        .memory_health(&VisibilityScope::global())
        .await
        .unwrap();
    let g = &health["graph"];
    assert_eq!(g["live_memories"], 6);
    assert_eq!(g["linked_memories"], 5);
    assert_eq!(g["isolated_memories"], 1);
    assert_eq!(g["live_links"], 3, "dead-endpoint link must not count");
    assert_eq!(g["never_traversed_links_pct"], 66.7);
    assert_eq!(g["components"], 2);
    assert_eq!(g["largest_component"], 3);
    assert_eq!(g["islands_truncated"], false);
    let islands = g["islands"].as_array().unwrap();
    assert_eq!(islands.len(), 1);
    assert_eq!(islands[0]["size"], 2);
    let members = islands[0]["members"].as_array().unwrap();
    assert_eq!(members.len(), 2);
    assert!(members.iter().all(|m| m.get("preview").is_some()));

    let alice = VisibilityScope::for_agent(AgentId("alice".into()));
    let scoped = store.memory_health(&alice).await.unwrap();
    let members = scoped["graph"]["islands"][0]["members"].as_array().unwrap();
    let by_id = |id: &str| members.iter().find(|m| m["id"] == id).unwrap();
    assert!(
        by_id(b0.id.0.as_str()).get("preview").is_none(),
        "private member of another agent must not leak content"
    );
    assert!(by_id(b1.id.0.as_str()).get("preview").is_some());
}

#[tokio::test]
async fn close_stale_episodes_closes_only_old_open_ones() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();
    {
        let conn = store.conn.lock().await;
        let old = (Utc::now() - chrono::Duration::hours(48)).to_rfc3339();
        conn.execute(
            "INSERT INTO episodes (id, started_at, memory_ids, metadata) VALUES ('ep_old', ?1, '[]', 'null')",
            params![old],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO episodes (id, started_at, memory_ids, metadata) VALUES ('ep_new', ?1, '[]', 'null')",
            params![Utc::now().to_rfc3339()],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO episodes (id, started_at, ended_at, memory_ids, metadata) VALUES ('ep_done', ?1, ?2, '[]', 'null')",
            params![old, Utc::now().to_rfc3339()],
        )
        .unwrap();
    }

    let n = store.close_stale_episodes(24).await.unwrap();
    assert_eq!(n, 1, "only the 48h-old open episode should be closed");

    let old = store.get_episode_raw("ep_old").await.unwrap().unwrap();
    assert!(!old["ended_at"].is_null(), "stale episode should be closed");
    let fresh = store.get_episode_raw("ep_new").await.unwrap().unwrap();
    assert!(fresh["ended_at"].is_null(), "fresh open episode stays open");
}

#[tokio::test]
async fn has_any_live_link_sees_both_directions_and_dead_endpoints() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();

    let a = MemoryNode::new("source node", MemoryType::Semantic);
    let b = MemoryNode::new("target node", MemoryType::Semantic);
    store.insert_memory(&a).await.unwrap();
    store.insert_memory(&b).await.unwrap();
    store
        .insert_link(&AssociativeLink {
            source_id: a.id.clone(),
            target_id: b.id.clone(),
            link_type: LinkType::Semantic,
            weight: 0.5,
            created_at: Utc::now(),
            last_traversed: None,
            traversal_count: 0,
        })
        .await
        .unwrap();

    assert!(store.has_any_live_link(&a.id).await.unwrap());
    assert!(store.has_any_live_link(&b.id).await.unwrap());

    store
        .delete_memory(&a.id, &VisibilityScope::global())
        .await
        .unwrap();
    assert!(!store.has_any_live_link(&b.id).await.unwrap());
}

#[tokio::test]
async fn link_reassertion_ratchets_instead_of_wiping() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();
    let a = MemoryNode::new("re-assert source", MemoryType::Semantic);
    let b = MemoryNode::new("re-assert target", MemoryType::Semantic);
    store.insert_memory(&a).await.unwrap();
    store.insert_memory(&b).await.unwrap();

    let mk = |w: f32| AssociativeLink {
        source_id: a.id.clone(),
        target_id: b.id.clone(),
        link_type: LinkType::Semantic,
        weight: w,
        created_at: Utc::now(),
        last_traversed: None,
        traversal_count: 0,
    };
    store.insert_link(&mk(0.9)).await.unwrap();
    store.insert_link(&mk(0.2)).await.unwrap();

    let links = store.list_links_from(&a.id).await.unwrap();
    let l = links.iter().find(|l| l.target_id == b.id).unwrap();
    assert!((l.weight - 0.9).abs() < 1e-6);
    assert_eq!(l.traversal_count, 1);
    assert!(l.last_traversed.is_some());
}

/// Regression `D23` (`Slice K1`) + `C-01` + `H-04`:
/// - `0`-byte Nano empty mode (`engine == "nano_disabled"`, `memory_bytes == 0`) when 0 vectors exist.
/// - Rescues missing `memories.embedding` blobs from legacy `sqlite-vec` (`vec0`) shadow tables
///   (`memory_vectors_rowids` + `memory_vectors_vector_chunks00`), permanently drops `memory_vectors*`
///   via `SQLITE_DBCONFIG_DEFENSIVE = false` + `SQLITE_DBCONFIG_WRITABLE_SCHEMA` without linking
///   `sqlite-vec` C, and backfills pure-Rust `memories_ann` (`RaBitQ + Separated Q8_0`).
/// - Keeps soft-delete, restore, and `share_memory` visibility rescoping synchronously consistent
///   between SQLite `memories_ann` and the lock-free RAM `RabitqIndex`.
#[tokio::test]
async fn legacy_vec0_shadow_rescue_eviction_and_rabitq_lifecycle_parity() {
    use rusqlite::config::DbConfig;

    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("legacy_vec0_migration.db");

    // 0. Verify D4 Nano 0-byte hermeticity on a fresh vector-free DB first.
    let (node_with_blob_id, node_shadow_only_id, v_rescued_blob) = {
        let store = SqliteStore::open(&db_path).await.unwrap();
        assert!(store.vec_available);
        let tel_empty = store.ann_handle().telemetry_json();
        assert_eq!(tel_empty["engine"], "nano_disabled");
        assert_eq!(tel_empty["memory_bytes"], 0);

        let n1 = MemoryNode::new("cosine vector target with blob", MemoryType::Semantic);
        let mut n2 = MemoryNode::new(
            "legacy vec0 shadow-only vector target owned by alice",
            MemoryType::Semantic,
        );
        n2.agent_id = Some(AgentId("alice".into()));
        n2.visibility = Visibility::Private;
        store.insert_memory(&n1).await.unwrap();
        store.insert_memory(&n2).await.unwrap();

        let mut v1 = vec![0.0f32; 384];
        v1[0] = 0.6;
        v1[1] = 0.8; // cos(query=[1,0,...]) == 0.60
        let v1_blob = vec_to_blob(&v1);

        let mut v2 = vec![0.0f32; 384];
        v2[0] = 0.8;
        v2[2] = 0.6; // cos(query=[1,0,...]) == 0.80
        let v2_blob = vec_to_blob(&v2);

        // Simulate a v1.3.0 `sqlite-vec` database:
        // - `n1` has `memories.embedding` populated; `n2` has `memories.embedding IS NULL`
        //   and only lives inside `memory_vectors_vector_chunks00` at `chunk_offset = 1`!
        // - `sqlite_master` also holds the orphaned `CREATE VIRTUAL TABLE memory_vectors USING vec0(...)` entry.
        {
            let conn = store.conn.lock().await;
            conn.execute(
                "UPDATE memories SET embedding = ?1 WHERE id = ?2",
                params![v1_blob, n1.id.0],
            )
            .unwrap();
            let r1: i64 = conn
                .query_row(
                    "SELECT rowid FROM memories WHERE id = ?1",
                    params![n1.id.0],
                    |r| r.get(0),
                )
                .unwrap();
            let r2: i64 = conn
                .query_row(
                    "SELECT rowid FROM memories WHERE id = ?1",
                    params![n2.id.0],
                    |r| r.get(0),
                )
                .unwrap();

            conn.execute_batch(
                "CREATE TABLE memory_vectors_info (key TEXT PRIMARY KEY, value ANY);
                 CREATE TABLE memory_vectors_chunks (chunk_id INTEGER PRIMARY KEY, size INTEGER NOT NULL, validity BLOB NOT NULL, rowids BLOB NOT NULL);
                 CREATE TABLE memory_vectors_rowids (rowid INTEGER PRIMARY KEY, id, chunk_id INTEGER, chunk_offset INTEGER);
                 CREATE TABLE memory_vectors_vector_chunks00 (rowid PRIMARY KEY, vectors BLOB NOT NULL);",
            )
            .unwrap();

            let mut chunk_blob = Vec::with_capacity(3072);
            chunk_blob.extend_from_slice(&v1_blob); // offset 0
            chunk_blob.extend_from_slice(&v2_blob); // offset 1
            conn.execute(
                "INSERT INTO memory_vectors_vector_chunks00 (rowid, vectors) VALUES (5, ?1)",
                params![chunk_blob],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO memory_vectors_rowids (rowid, id, chunk_id, chunk_offset) VALUES (?1, NULL, 5, 0)",
                params![r1],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO memory_vectors_rowids (rowid, id, chunk_id, chunk_offset) VALUES (?1, NULL, 5, 1)",
                params![r2],
            )
            .unwrap();

            // Inject orphaned virtual-table catalog row exactly as SQLite stores a `vec0` vtab.
            conn.set_db_config(DbConfig::SQLITE_DBCONFIG_DEFENSIVE, false)
                .unwrap();
            conn.set_db_config(DbConfig::SQLITE_DBCONFIG_WRITABLE_SCHEMA, true)
                .unwrap();
            let next_root: i64 = conn
                .query_row(
                    "SELECT COALESCE(MAX(rootpage), 1) + 1 FROM sqlite_master",
                    [],
                    |r| r.get(0),
                )
                .unwrap();
            conn.execute(
                "INSERT INTO sqlite_master (type, name, tbl_name, rootpage, sql)
                 VALUES ('table', 'memory_vectors', 'memory_vectors', 0,
                         'CREATE VIRTUAL TABLE memory_vectors USING vec0(embedding float[384] distance_metric=cosine)')",
                [],
            )
            .unwrap();
            let _ = next_root;
            conn.set_db_config(DbConfig::SQLITE_DBCONFIG_WRITABLE_SCHEMA, false)
                .unwrap();
            conn.execute_batch("PRAGMA writable_schema = RESET;")
                .unwrap();
            conn.set_db_config(DbConfig::SQLITE_DBCONFIG_DEFENSIVE, true)
                .unwrap();
        }
        (n1.id, n2.id, v2_blob)
    };

    // 2. Re-open: `migrate_evict_legacy_vec0` must rescue `n2`'s missing `memories.embedding`
    //    from `memory_vectors_vector_chunks00`, drop `memory_vectors` + all 4 shadow tables,
    //    and backfill `memories_ann` (`2` live vectors).
    let store = SqliteStore::open(&db_path).await.unwrap();
    assert!(store.vec_available);
    {
        let conn = store.conn.lock().await;
        let remaining_vec0: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE name LIKE 'memory_vectors%'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            remaining_vec0, 0,
            "all legacy vec0 virtual & shadow tables must be evicted"
        );
        let rescued: Vec<u8> = conn
            .query_row(
                "SELECT embedding FROM memories WHERE id = ?1",
                params![node_shadow_only_id.0],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(
            rescued, v_rescued_blob,
            "shadow-table rescue must recover exact 1536B f32 vector"
        );
        let ann_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM memories_ann", [], |r| r.get(0))
            .unwrap();
        assert_eq!(ann_count, 2);
    }

    let tel = store.ann_handle().telemetry_json();
    assert_eq!(tel["engine"], "rabitq_q8_v1");
    assert_eq!(tel["live_vectors"], 2);

    let vector = VectorStore::new(&store, "").await.unwrap();
    let mut query = vec![0.0f32; 384];
    query[0] = 1.0;

    // Bob cannot see Alice's private `n2` (`cos = 0.80`), so Bob only gets `n1` (`cos = 0.60`)!
    let bob = VisibilityScope::for_agent(AgentId("bob".into()));
    let (bob_sql, bob_params) = bob.sql_filter();
    let bob_hits = vector
        .search_by_vector(&query, 5, bob_sql, &bob_params)
        .await
        .unwrap();
    assert_eq!(bob_hits.len(), 1);
    assert_eq!(bob_hits[0].0, node_with_blob_id);
    assert!(
        (bob_hits[0].1 - 0.60).abs() < 0.005,
        "expected Q8_0 cosine ~0.60, got {}",
        bob_hits[0].1
    );

    // Alice publishes `n2` via `share_memory(..., None, &alice)` -> Bob immediately sees `n2` ranked #1!
    let alice = VisibilityScope::for_agent(AgentId("alice".into()));
    assert!(store
        .share_memory(&node_shadow_only_id, None, &alice)
        .await
        .unwrap());
    let bob_hits_after_share = vector
        .search_by_vector(&query, 5, bob_sql, &bob_params)
        .await
        .unwrap();
    assert_eq!(bob_hits_after_share.len(), 2);
    assert_eq!(bob_hits_after_share[0].0, node_shadow_only_id);
    assert!((bob_hits_after_share[0].1 - 0.80).abs() < 0.005);

    // 3. Soft-delete evicts from `memories_ann` and tombstones lock-free RAM index;
    //    `restore_memory` restores both immediately.
    let (glob_sql, glob_params) = VisibilityScope::global().sql_filter();
    assert!(store
        .delete_memory(&node_with_blob_id, &VisibilityScope::global())
        .await
        .unwrap());
    {
        let conn = store.conn.lock().await;
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM memories_ann", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1, "soft-delete must evict memories_ann row");
    }
    let after_del = vector
        .search_by_vector(&query, 5, glob_sql, &glob_params)
        .await
        .unwrap();
    assert_eq!(after_del.len(), 1);
    assert_eq!(after_del[0].0, node_shadow_only_id);

    assert!(store
        .restore_memory(&node_with_blob_id, &VisibilityScope::global())
        .await
        .unwrap());
    let restored_hits = vector
        .search_by_vector(&query, 5, glob_sql, &glob_params)
        .await
        .unwrap();
    assert_eq!(restored_hits.len(), 2);
}

#[cfg(unix)]
#[tokio::test]
async fn sqlite_open_enforces_owner_only_0600_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let dir = TempDir::new().unwrap();
    let sub = dir.path().join("vault");
    let db_path = sub.join("cerebro.db");
    let _store = SqliteStore::open(&db_path).await.unwrap();

    let dir_mode = std::fs::metadata(&sub).unwrap().permissions().mode() & 0o777;
    let db_mode = std::fs::metadata(&db_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(dir_mode, 0o700, "created data dir must be 0700");
    assert_eq!(db_mode, 0o600, "cerebro.db must be 0600");
}

/// Regression `C-06`: agent-scoped destructive calls must NOT touch another
/// agent's `Shared` memories or trash.
#[tokio::test]
async fn write_ownership_protects_other_agents_shared_memories_and_trash() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();

    let mut alice_shared = MemoryNode::new("alice shared architecture note", MemoryType::Semantic);
    alice_shared.agent_id = Some(AgentId("alice".into()));
    alice_shared.visibility = Visibility::Shared;
    alice_shared.tags = vec!["rust_core".into(), "shared_tag".into()];
    store.insert_memory(&alice_shared).await.unwrap();

    let alice = VisibilityScope::for_agent(AgentId("alice".into()));
    let bob = VisibilityScope::for_agent(AgentId("bob".into()));

    // Bob CAN read Alice's shared memory...
    assert!(store
        .get_memory(&alice_shared.id, &bob)
        .await
        .unwrap()
        .is_some());

    // ...but Bob CANNOT delete, bulk-delete, purge, or rewrite tags on Alice's shared memory!
    assert!(!store.delete_memory(&alice_shared.id, &bob).await.unwrap());
    assert!(store
        .bulk_delete(std::slice::from_ref(&alice_shared.id), &bob)
        .await
        .unwrap()
        .is_empty());
    assert!(!store.purge_memory(&alice_shared.id, &bob).await.unwrap());
    assert_eq!(
        store
            .delete_tag_everywhere("shared_tag", &bob)
            .await
            .unwrap(),
        0
    );
    assert_eq!(
        store
            .rename_tag_everywhere("rust_core", "hijacked", &bob)
            .await
            .unwrap(),
        0
    );

    // When Alice soft-deletes her own shared memory, Bob's `purge_all_deleted` leaves Alice's trash intact!
    assert!(store.delete_memory(&alice_shared.id, &alice).await.unwrap());
    assert_eq!(store.purge_all_deleted(&bob).await.unwrap(), 0);
    assert!(store
        .restore_memory(&alice_shared.id, &alice)
        .await
        .unwrap());
}

/// Regression `H-06`: `list_prune_candidates` finds low-salience sensory targets
/// even when >1,050 higher-salience memories exist in the store.
#[tokio::test]
async fn list_prune_candidates_is_immune_to_high_salience_starvation() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();

    let old_ts = Utc::now() - chrono::Duration::hours(72);
    let mut target = MemoryNode::new("stale low salience sensory crumb", MemoryType::Episodic);
    target.layer = MemoryLayer::Sensory;
    target.salience = 0.15;
    target.created_at = old_ts;
    target.updated_at = old_ts;
    store.insert_memory(&target).await.unwrap();

    {
        let mut conn = store.conn.lock().await;
        let tx = conn.transaction().unwrap();
        let now = Utc::now().to_rfc3339();
        for i in 0..1050 {
            tx.execute(
                "INSERT INTO memories (id, content, memory_type, layer, salience, tags, visibility, created_at, updated_at) \
                 VALUES (?1, ?2, 'semantic', 'long_term', 0.9, '[]', 'shared', ?3, ?3)",
                params![format!("hi_{i}"), format!("high salience memory {i}"), now],
            )
            .unwrap();
        }
        tx.commit().unwrap();
    }

    let cutoff = (Utc::now() - chrono::Duration::hours(48)).to_rfc3339();
    let cands = store
        .list_prune_candidates(&VisibilityScope::global(), &cutoff, 0.3, 100)
        .await
        .unwrap();
    assert_eq!(cands.len(), 1);
    assert_eq!(cands[0].id, target.id);
}

/// Regression `M-04` + `M-14` + `H-08` + `H-15`:
/// - `snake_case` tags and `metadata.concepts` match exact JSON array elements.
/// - `rename_tag_everywhere` deduplicates when merging into an already-present tag.
/// - `add_episode_step(..., None, ...)` auto-increments `step_index` and `episodes.consolidated` filters re-runs.
#[tokio::test]
async fn snake_case_json_matching_tag_merge_dedup_and_episode_watermark() {
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(&dir.path().join("t.db")).await.unwrap();

    let mut a = MemoryNode::new("alpha node with snake_case", MemoryType::Semantic);
    a.tags = vec!["mesh_recall".into(), "ops".into(), "legacy_ops".into()];
    a.metadata = serde_json::json!({ "concepts": ["sqlite_vec", "cosine_sim"] });
    let mut b = MemoryNode::new("beta node decoy", MemoryType::Semantic);
    b.tags = vec!["meshXrecall".into()];
    b.metadata = serde_json::json!({ "other_field": "sqlite_vec", "concepts": ["unrelated"] });
    store.insert_memory(&a).await.unwrap();
    store.insert_memory(&b).await.unwrap();

    let probe = MemoryId("probe".into());
    let tag_hits = store
        .find_by_any_tag(
            &probe,
            &["mesh_recall".into()],
            &VisibilityScope::global(),
            10,
        )
        .await
        .unwrap();
    assert_eq!(tag_hits.len(), 1);
    assert_eq!(tag_hits[0].0, a.id);

    let concept_hits = store
        .find_by_any_concept(
            &probe,
            &["sqlite_vec".into()],
            &VisibilityScope::global(),
            10,
        )
        .await
        .unwrap();
    assert_eq!(
        concept_hits.len(),
        1,
        "must not match other_field or wildcard '_'"
    );
    assert_eq!(concept_hits[0].0, a.id);

    // Merging `legacy_ops` into `ops` must deduplicate to `["mesh_recall", "ops"]`.
    store
        .rename_tag_everywhere("legacy_ops", "ops", &VisibilityScope::global())
        .await
        .unwrap();
    let a_after = store
        .get_memory(&a.id, &VisibilityScope::global())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(a_after.tags, vec!["mesh_recall", "ops"]);

    // Auto-incrementing episode steps + consolidated watermark.
    store
        .create_episode("ep_auto", Some("auto steps"), Some("FORGE"), None)
        .await
        .unwrap();
    let s0 = store
        .add_episode_step("ep_auto", None, "first", Some(&a.id.0))
        .await
        .unwrap();
    let s1 = store
        .add_episode_step("ep_auto", None, "second", Some(&b.id.0))
        .await
        .unwrap();
    assert_eq!((s0, s1), (0, 1));

    // Still open -> not yet in unconsolidated closed queue.
    assert!(store
        .list_unconsolidated_episodes(Some("FORGE"), 10)
        .await
        .unwrap()
        .is_empty());

    // Closed -> appears once, then disappears after `mark_episodes_consolidated`.
    store.end_episode("ep_auto", Some("done")).await.unwrap();
    let pending = store
        .list_unconsolidated_episodes(Some("FORGE"), 10)
        .await
        .unwrap();
    assert_eq!(pending.len(), 1);
    assert_eq!(
        store
            .mark_episodes_consolidated(&["ep_auto".to_string()])
            .await
            .unwrap(),
        1
    );
    assert!(store
        .list_unconsolidated_episodes(Some("FORGE"), 10)
        .await
        .unwrap()
        .is_empty());
}
