use super::*;
use cerebro::{config::Config, types::MemoryId};
use tempfile::TempDir;

async fn make_brain() -> (Arc<CerebroCortex>, TempDir) {
    let dir = TempDir::new().unwrap();
    let config = Config {
        db_path: dir.path().join("test.db"),
        anthropic_key: None,
        embed_model: "".into(),
    };
    let brain = Arc::new(CerebroCortex::new(config).await.unwrap());
    (brain, dir)
}

// R-05: `visibility` on remember/memory_store is honored, defaults Shared
// (Python parity — the port used to force agent-scoped stores Private),
// and private-without-owner is refused.
#[tokio::test]
async fn remember_honors_visibility_and_defaults_shared() {
    let (brain, _dir) = make_brain().await;
    let call = |name: &str, args: Value| {
        json!({
            "jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name": name, "arguments": args}
        })
    };
    let read = |resp: &Value| -> Value {
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    };

    // Agent-scoped store with no visibility arg → Shared (was: Private).
    let r = read(
        &dispatch_tool(
            call(
                "remember",
                json!({
                    "content": "agent-scoped memories default to shared now",
                    "agent_id": "FORGE"
                }),
            ),
            Arc::clone(&brain),
        )
        .await,
    );
    assert_eq!(r["visibility"].as_str(), Some("shared"));
    assert_eq!(r["agent_id"].as_str(), Some("FORGE"));

    // Explicit private is honored (memory_store alias too).
    let r = read(
        &dispatch_tool(
            call(
                "memory_store",
                json!({
                    "content": "explicitly private memory stays private",
                    "agent_id": "FORGE", "visibility": "private"
                }),
            ),
            Arc::clone(&brain),
        )
        .await,
    );
    assert_eq!(r["visibility"].as_str(), Some("private"));

    // Private with no owner would be visible to no one → hard error.
    let resp = dispatch_tool(
        call(
            "remember",
            json!({
                "content": "an owner-less private memory must be refused",
                "visibility": "private"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert!(
        resp.get("error").is_some(),
        "owner-less private must error, got {resp}"
    );

    // Unknown visibility → hard error, not a silent fallback.
    let resp = dispatch_tool(
        call(
            "remember",
            json!({
                "content": "unknown visibility values are rejected loudly",
                "visibility": "public"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert!(
        resp.get("error").is_some(),
        "unknown visibility must error, got {resp}"
    );
}

// R-04 at the wire: a content edit through update_memory creates a
// get_memory_versions snapshot of the prior content.
#[tokio::test]
async fn update_memory_content_edit_creates_version() {
    let (brain, _dir) = make_brain().await;
    let call = |name: &str, args: Value| {
        json!({
            "jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name": name, "arguments": args}
        })
    };
    let read = |resp: &Value| -> Value {
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    };

    let r = read(
        &dispatch_tool(
            call(
                "remember",
                json!({
                    "content": "the original wording of this memory",
                    "agent_id": "FORGE"
                }),
            ),
            Arc::clone(&brain),
        )
        .await,
    );
    let id = r["id"].as_str().unwrap().to_string();

    read(
        &dispatch_tool(
            call(
                "update_memory",
                json!({
                    "memory_id": id, "content": "the revised wording of this memory",
                    "agent_id": "FORGE"
                }),
            ),
            Arc::clone(&brain),
        )
        .await,
    );

    let versions = read(
        &dispatch_tool(
            call(
                "get_memory_versions",
                json!({
                    "memory_id": id
                }),
            ),
            Arc::clone(&brain),
        )
        .await,
    );
    let list = versions
        .as_array()
        .or_else(|| versions["versions"].as_array())
        .unwrap_or_else(|| panic!("unexpected versions shape: {versions}"));
    assert_eq!(
        list.len(),
        1,
        "content edit must create exactly one snapshot"
    );
    assert_eq!(
        list[0]["content"].as_str(),
        Some("the original wording of this memory")
    );
    assert_eq!(list[0]["edited_by"].as_str(), Some("FORGE"));
}

#[tokio::test]
async fn record_procedure_outcome_failure_demotes_and_flags() {
    let (brain, _dir) = make_brain().await;

    // Store a procedure (default salience 0.8) and capture its id.
    let store = json!({
        "jsonrpc":"2.0","id":0,"method":"tools/call",
        "params":{"name":"store_procedure","arguments":{
            "content":"flaky approach: restart the service and hope it sticks",
            "tags":["ops"]
        }}
    });
    let resp = dispatch_tool(store, Arc::clone(&brain)).await;
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let id = serde_json::from_str::<Value>(text).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();

    let outcome = |success: bool| {
        json!({
            "jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":"record_procedure_outcome","arguments":{
                "procedure_id": id, "success": success
            }}
        })
    };
    let read = |resp: &Value| -> Value {
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    };

    // One failure must DEMOTE (the old code raised salience +0.02).
    let r = read(&dispatch_tool(outcome(false), Arc::clone(&brain)).await);
    let after_one = r["new_salience"].as_f64().unwrap();
    assert!(
        after_one < 0.8 - 1e-6,
        "failure must lower salience, got {after_one}"
    );
    assert!(
        !r["prune_candidate"].as_bool().unwrap(),
        "one failure shouldn't yet flag"
    );

    // Keep failing until it decays to the prune floor → flagged for retirement.
    let mut flagged = false;
    for _ in 0..5 {
        let r = read(&dispatch_tool(outcome(false), Arc::clone(&brain)).await);
        if r["prune_candidate"].as_bool().unwrap() {
            flagged = true;
            break;
        }
    }
    assert!(
        flagged,
        "repeated failure must eventually flag prune_candidate"
    );

    // A success clears the flag (a recovering procedure isn't retired).
    let r = read(&dispatch_tool(outcome(true), Arc::clone(&brain)).await);
    assert!(
        !r["prune_candidate"].as_bool().unwrap(),
        "success must clear the prune_candidate flag"
    );
}

#[tokio::test]
async fn record_procedure_outcome_builds_fitness_ledger() {
    let (brain, _dir) = make_brain().await;

    let store = json!({
        "jsonrpc":"2.0","id":0,"method":"tools/call",
        "params":{"name":"store_procedure","arguments":{
            "content":"deploy by hot-swapping the single binary after systemctl stop",
            "tags":["deploy"]
        }}
    });
    let resp = dispatch_tool(store, Arc::clone(&brain)).await;
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let id = serde_json::from_str::<Value>(text).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();

    let outcome = |success: bool| {
        json!({
            "jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":"record_procedure_outcome","arguments":{
                "procedure_id": id, "success": success
            }}
        })
    };
    let read = |resp: &Value| -> Value {
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    };

    // Two wins and a loss accumulate a 2/1 win-loss ledger in metadata.outcomes.
    dispatch_tool(outcome(true), Arc::clone(&brain)).await;
    dispatch_tool(outcome(true), Arc::clone(&brain)).await;
    let r = read(&dispatch_tool(outcome(false), Arc::clone(&brain)).await);
    assert_eq!(
        r["outcomes"]["successes"].as_u64().unwrap(),
        2,
        "two graded successes must be recorded"
    );
    assert_eq!(
        r["outcomes"]["failures"].as_u64().unwrap(),
        1,
        "one graded failure must be recorded"
    );
}

// ---- exo-evolution E1 follow-up: champion-aware retrieval ---------------

#[tokio::test]
async fn find_relevant_procedures_surfaces_the_champion_first() {
    let (brain, _dir) = make_brain().await;
    let store = |content: &str, tags: Value| {
        json!({
            "jsonrpc":"2.0","id":0,"method":"tools/call",
            "params":{"name":"store_procedure","arguments":{ "content": content, "tags": tags }}
        })
    };

    // A plain niche procedure, stored FIRST (so unordered DB listing would
    // surface it first)…
    let r = dispatch_tool(
        store("deploy: scp the binary over and pray", json!(["deploy"])),
        Arc::clone(&brain),
    )
    .await;
    assert!(
        r["error"].is_null(),
        "store should not error: {}",
        r["error"]
    );
    // …and the niche CHAMPION, stored SECOND.
    let r = dispatch_tool(
        store(
            "deploy: stop service, hot-swap binary, start, tail journal",
            json!(["deploy", "skill_champion"]),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert!(
        r["error"].is_null(),
        "store should not error: {}",
        r["error"]
    );

    let find = json!({
        "jsonrpc":"2.0","id":7,"method":"tools/call",
        "params":{"name":"find_relevant_procedures","arguments":{ "tags":["deploy"], "limit": 5 }}
    });
    let resp = dispatch_tool(find, Arc::clone(&brain)).await;
    assert!(
        resp["error"].is_null(),
        "find should not error: {}",
        resp["error"]
    );
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let result: Value = serde_json::from_str(text).unwrap();
    let procs = result["procedures"].as_array().unwrap();
    assert_eq!(procs.len(), 2, "both niche procedures returned");
    // The champion floats to the front despite being stored second.
    assert!(
        procs[0]["tags"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t == "skill_champion"),
        "champion must surface first, got: {}",
        procs[0]
    );
    assert_eq!(result["matched"]["exact"].as_u64(), Some(2));
}

// ---- colony C6: the silent-miss fixes ----------------------------------

#[tokio::test]
async fn find_relevant_procedures_matches_normalized_tags() {
    // apex2's C6: a well-tagged procedure returned [] because the matcher
    // was exact string equality — "mesh_recall" vs "Mesh-Recall" missed.
    let (brain, _dir) = make_brain().await;
    let r = dispatch_tool(json!({
            "jsonrpc":"2.0","id":0,"method":"tools/call",
            "params":{"name":"store_procedure","arguments":{
                "content": "to query the colony: mesh_recall with a short query, group hits per peer",
                "tags": ["mesh_recall", "Federation"]
            }}
        }), Arc::clone(&brain)).await;
    assert!(
        r["error"].is_null(),
        "store should not error: {}",
        r["error"]
    );

    for asked in ["Mesh-Recall", "mesh recall", "FEDERATION"] {
        let resp = dispatch_tool(
            json!({
                "jsonrpc":"2.0","id":1,"method":"tools/call",
                "params":{"name":"find_relevant_procedures","arguments":{ "tags":[asked] }}
            }),
            Arc::clone(&brain),
        )
        .await;
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        let result: Value = serde_json::from_str(text).unwrap();
        assert_eq!(
            result["procedures"].as_array().unwrap().len(),
            1,
            "normalized tag '{asked}' must match, got: {result}"
        );
    }
}

#[tokio::test]
async fn find_relevant_procedures_empty_result_is_honest() {
    // An empty result over a non-empty procedure store must SAY the matcher
    // may have missed — "no match" and "nothing exists" are different states.
    let (brain, _dir) = make_brain().await;
    dispatch_tool(
        json!({
            "jsonrpc":"2.0","id":0,"method":"tools/call",
            "params":{"name":"store_procedure","arguments":{
                "content": "deploy: stop service, hot-swap binary, start, tail journal",
                "tags": ["deploy"]
            }}
        }),
        Arc::clone(&brain),
    )
    .await;

    let resp = dispatch_tool(json!({
            "jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":"find_relevant_procedures","arguments":{ "tags":["zzz-unrelated-topic"] }}
        }), Arc::clone(&brain)).await;
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let result: Value = serde_json::from_str(text).unwrap();
    assert!(result["procedures"].as_array().unwrap().is_empty());
    assert_eq!(result["procedures_in_scope"].as_u64(), Some(1));
    let note = result["note"].as_str().unwrap_or_default();
    assert!(
        note.contains("matcher missed") || note.contains("matcher may"),
        "empty result must state the matcher may have missed, got: {note}"
    );
}

#[tokio::test]
async fn find_relevant_procedures_widens_semantically_via_query() {
    // No tag overlap at all — the free-text query must still find the
    // procedure through the recall path (FTS in tests), filtered to
    // procedural type, and report it as a semantic hit.
    let (brain, _dir) = make_brain().await;
    dispatch_tool(
        json!({
            "jsonrpc":"2.0","id":0,"method":"tools/call",
            "params":{"name":"store_procedure","arguments":{
                "content": "hotfix rollout: push through the mesh relay pipeline node by node",
                "tags": ["ops"]
            }}
        }),
        Arc::clone(&brain),
    )
    .await;

    let resp = dispatch_tool(
        json!({
            "jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name":"find_relevant_procedures","arguments":{
                "query": "mesh relay pipeline"
            }}
        }),
        Arc::clone(&brain),
    )
    .await;
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let result: Value = serde_json::from_str(text).unwrap();
    assert_eq!(
        result["procedures"].as_array().unwrap().len(),
        1,
        "semantic query must reach the procedure, got: {result}"
    );
    assert_eq!(result["matched"]["semantic"].as_u64(), Some(1));
    assert_eq!(result["matched"]["exact"].as_u64(), Some(0));
}

// ---- colony C3: the audit log actually gets written now ----------------

#[tokio::test]
async fn mutations_write_the_audit_trail_reads_do_not() {
    let (brain, _dir) = make_brain().await;
    let call = |name: &str, args: Value| {
        json!({
            "jsonrpc":"2.0","id":0,"method":"tools/call",
            "params":{"name":name,"arguments":args}
        })
    };

    // Two mutations + one read.
    let r = dispatch_tool(
        call(
            "remember",
            json!({
                "content": "the mesh relay needs its token refreshed monthly",
                "agent_id": "APEX"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert!(r["error"].is_null(), "remember: {}", r["error"]);
    let r = dispatch_tool(
        call(
            "store_intention",
            json!({
                "content": "refresh the relay token", "agent_id": "APEX"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert!(r["error"].is_null(), "store_intention: {}", r["error"]);
    let r = dispatch_tool(
        call(
            "recall",
            json!({
                "query": "relay token", "agent_id": "APEX"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert!(r["error"].is_null(), "recall: {}", r["error"]);

    // The trail holds exactly the two mutations, newest first, attributed.
    let resp = dispatch_tool(call("query_audit", json!({})), Arc::clone(&brain)).await;
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let entries: Value = serde_json::from_str(text).unwrap();
    let entries = entries.as_array().unwrap();
    assert_eq!(entries.len(), 2, "two mutations, zero reads: {entries:?}");
    assert_eq!(entries[0]["action"], "store_intention");
    assert_eq!(entries[1]["action"], "remember");
    assert_eq!(entries[1]["agent_id"], "APEX");
    assert!(
        entries[1]["memory_id"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "the minted memory id must be recorded: {}",
        entries[1]
    );
    assert!(entries[1]["details"]
        .as_str()
        .unwrap()
        .contains("mesh relay"));

    // Action filter narrows to one verb.
    let resp = dispatch_tool(
        call("query_audit", json!({ "action": "remember" })),
        Arc::clone(&brain),
    )
    .await;
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let only: Value = serde_json::from_str(text).unwrap();
    assert_eq!(only.as_array().unwrap().len(), 1);
    assert_eq!(only[0]["action"], "remember");

    // A future `since` excludes everything; a past one keeps all.
    let resp = dispatch_tool(
        call("query_audit", json!({ "since": "2999-01-01T00:00:00Z" })),
        Arc::clone(&brain),
    )
    .await;
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let none: Value = serde_json::from_str(text).unwrap();
    assert!(none.as_array().unwrap().is_empty());
    let resp = dispatch_tool(
        call("query_audit", json!({ "since": "2020-01-01T00:00:00Z" })),
        Arc::clone(&brain),
    )
    .await;
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let all: Value = serde_json::from_str(text).unwrap();
    assert_eq!(all.as_array().unwrap().len(), 2);
}

#[test]
fn audit_action_gates_mutations_only() {
    assert_eq!(audit_action("remember", &json!({})), Some("remember"));
    assert_eq!(audit_action("dream_run", &json!({})), Some("dream_run"));
    assert_eq!(audit_action("recall", &json!({})), None);
    assert_eq!(audit_action("query_audit", &json!({})), None);
    assert_eq!(audit_action("find_relevant_procedures", &json!({})), None);
    // describe_image mutates only when it remembers.
    assert_eq!(audit_action("describe_image", &json!({})), None);
    assert_eq!(
        audit_action("describe_image", &json!({"remember": true})),
        Some("describe_image")
    );
}

#[test]
fn audit_memory_id_prefers_args_then_result() {
    let id = audit_memory_id(&json!({"memory_id": "mem_a"}), &json!({"id": "mem_b"}));
    assert_eq!(id.as_deref(), Some("mem_a"));
    let id = audit_memory_id(&json!({}), &json!({"id": "mem_b"}));
    assert_eq!(id.as_deref(), Some("mem_b"));
    let id = audit_memory_id(&json!({}), &json!({"episode_id": "ep_1"}));
    assert_eq!(id.as_deref(), Some("ep_1"));
    assert_eq!(audit_memory_id(&json!({}), &json!({"status": "ok"})), None);
}

#[test]
fn audit_details_previews_and_caps() {
    let long = "x".repeat(300);
    let d = audit_details(&json!({"content": long})).unwrap();
    assert_eq!(d.chars().count(), 121, "120 chars + ellipsis");
    assert!(d.ends_with('…'));
    assert!(audit_details(&json!({"limit": 5})).is_none());
    assert_eq!(
        audit_details(&json!({"content": "secret token", "visibility": "private"})).as_deref(),
        Some("[private]"),
        "private payloads must be redacted in audit details (H-12)"
    );
}

#[test]
fn norm_tag_folds_case_and_separators() {
    assert_eq!(norm_tag("Mesh_Recall"), norm_tag("mesh-recall"));
    assert_eq!(norm_tag(" mesh recall "), norm_tag("MESH-RECALL"));
    assert_ne!(
        norm_tag("mesh"),
        norm_tag("mesh-recall"),
        "no substring over-match"
    );
}

#[tokio::test]
async fn cognitive_bootstrap_promotes_the_champion_in_procedures() {
    let (brain, _dir) = make_brain().await;
    let store = |content: &str, tags: Value| {
        json!({
            "jsonrpc":"2.0","id":0,"method":"tools/call",
            "params":{"name":"store_procedure","arguments":{ "content": content, "tags": tags }}
        })
    };

    // Two procedures both relevant to the query; the champion is stored first
    // so that ordering — not insertion order — is what floats it to the top.
    dispatch_tool(
        store(
            "deploy the release by hot-swapping the systemd binary",
            json!(["deploy", "skill_champion"]),
        ),
        Arc::clone(&brain),
    )
    .await;
    dispatch_tool(
        store(
            "deploy the release by copying files over manually",
            json!(["deploy"]),
        ),
        Arc::clone(&brain),
    )
    .await;

    let boot = json!({
        "jsonrpc":"2.0","id":44,"method":"tools/call",
        "params":{"name":"cognitive_bootstrap","arguments":{
            "query":"deploy the release", "mode":"standard"
        }}
    });
    let resp = dispatch_tool(boot, Arc::clone(&brain)).await;
    assert!(
        resp["error"].is_null(),
        "bootstrap should not error: {}",
        resp["error"]
    );
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let result: Value = serde_json::from_str(text).unwrap();
    let block = result["assembled_block"].as_str().unwrap();

    let champ_at = block
        .find("hot-swapping")
        .expect("champion procedure must appear");
    let rival_at = block
        .find("copying files")
        .expect("rival procedure must appear");
    assert!(
        champ_at < rival_at,
        "champion must be listed ahead of the non-champion rival:\n{block}"
    );
}

#[tokio::test]
async fn dispatch_cognitive_bootstrap_assembles_live_state() {
    let (brain, _dir) = make_brain().await;

    // Seed a memory the bootstrap query should surface.
    let remember = json!({
        "jsonrpc":"2.0","id":0,"method":"tools/call",
        "params":{"name":"remember","arguments":{
            "content":"sqlite vector storage is the primary persistence layer for cerebro"
        }}
    });
    let _ = dispatch_tool(remember, Arc::clone(&brain)).await;

    // Bootstrap with a matching query — must return a SUCCESS (not the old
    // not_yet_implemented stub) carrying an assembled priming block.
    let boot = json!({
        "jsonrpc":"2.0","id":42,"method":"tools/call",
        "params":{"name":"cognitive_bootstrap","arguments":{
            "query":"sqlite vector storage", "mode":"standard"
        }}
    });
    let resp = dispatch_tool(boot, Arc::clone(&brain)).await;
    assert!(
        resp["error"].is_null(),
        "bootstrap should not error: {}",
        resp["error"]
    );
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let result: Value = serde_json::from_str(text).unwrap();

    assert_ne!(
        result["status"], "not_yet_implemented",
        "bootstrap must be implemented, not a stub"
    );
    assert_eq!(result["mode"], "standard");
    let block = result["assembled_block"].as_str().unwrap();
    assert!(
        block.contains("# Cognitive Bootstrap"),
        "must carry a priming header: {block}"
    );
    assert!(
        block.contains("sqlite vector storage"),
        "query-relevant memory should appear: {block}"
    );
    assert!(
        result["total_tokens"].as_u64().unwrap() <= 2000,
        "standard mode caps at 2000 tokens"
    );
}

#[tokio::test]
async fn dispatch_cognitive_bootstrap_surfaces_distilled_skills() {
    let (brain, _dir) = make_brain().await;

    // A distilled skill is a Schematic memory tagged `skill` (what dream's
    // procedure-cluster distillation writes). create_schema gives us a
    // Schematic node; we add the `skill` tag so is_skill() classifies it.
    let skill = json!({
        "jsonrpc":"2.0","id":0,"method":"tools/call",
        "params":{"name":"create_schema","arguments":{
            "content":"To debug async Rust, confirm the runtime is multi-threaded then trace each await for a held lock",
            "tags":["skill","async","rust"]
        }}
    });
    let resp = dispatch_tool(skill, Arc::clone(&brain)).await;
    assert!(
        resp["error"].is_null(),
        "create_schema should not error: {}",
        resp["error"]
    );

    // Bootstrap with a query that matches the skill — it must appear under the
    // dedicated Skills section, not buried in "Relevant memories".
    let boot = json!({
        "jsonrpc":"2.0","id":43,"method":"tools/call",
        "params":{"name":"cognitive_bootstrap","arguments":{
            "query":"debug async rust runtime", "mode":"standard"
        }}
    });
    let resp = dispatch_tool(boot, Arc::clone(&brain)).await;
    assert!(
        resp["error"].is_null(),
        "bootstrap should not error: {}",
        resp["error"]
    );
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let result: Value = serde_json::from_str(text).unwrap();

    let block = result["assembled_block"].as_str().unwrap();
    assert!(
        block.contains("## Skills (distilled competence)"),
        "distilled skill must surface under its own section: {block}"
    );
    let sections = result["sections_loaded"].as_array().unwrap();
    assert!(
        sections
            .iter()
            .any(|s| s.as_str().unwrap_or("").starts_with("skills(")),
        "skills section must be listed in sections_loaded: {sections:?}"
    );
}

#[test]
fn initialize_returns_capabilities_with_echoed_id() {
    let req = json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}});
    let resp = handle_initialize(&req);
    assert_eq!(resp["id"], 1, "id must be echoed");
    assert!(resp["result"]["capabilities"]["tools"].is_object());
    assert_eq!(resp["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(resp["result"]["serverInfo"]["name"], "cerebro-mcp");
}

#[test]
fn tools_list_echoes_id_and_contains_67_tools() {
    let req = json!({"jsonrpc":"2.0","id":42,"method":"tools/list","params":{}});
    let resp = tools_list(&req);
    assert_eq!(resp["id"], 42, "id must be echoed");
    let tools = resp["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 67);
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert!(names.contains(&"remember"));
    assert!(names.contains(&"recall"));
}

#[test]
fn tools_list_remember_has_proper_schema() {
    let req = json!({"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}});
    let resp = tools_list(&req);
    let tools = resp["result"]["tools"].as_array().unwrap();
    let remember = tools.iter().find(|t| t["name"] == "remember").unwrap();
    let schema = &remember["inputSchema"];
    assert_eq!(schema["type"], "object");
    assert!(
        schema["properties"]["content"].is_object(),
        "content property must exist"
    );
    let required = schema["required"].as_array().unwrap();
    assert!(
        required.iter().any(|v| v == "content"),
        "content must be required"
    );
}

#[tokio::test]
async fn dispatch_remember_stores_and_returns_node() {
    let (brain, _dir) = make_brain().await;
    let msg = json!({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {
            "name": "remember",
            "arguments": { "content": "Rust is a memory-safe systems language" }
        }
    });
    let resp = dispatch_tool(msg, brain).await;
    assert!(
        resp["error"].is_null(),
        "unexpected error: {}",
        resp["error"]
    );
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let node: Value = serde_json::from_str(text).unwrap();
    assert!(node["id"].as_str().is_some_and(|s| !s.is_empty()));
    assert!(node["salience"].as_f64().is_some_and(|s| s > 0.0));
}

#[tokio::test]
async fn dispatch_remember_rejects_short_content() {
    let (brain, _dir) = make_brain().await;
    let msg = json!({
        "jsonrpc":"2.0","id":4,"method":"tools/call",
        "params":{"name":"remember","arguments":{"content":"hi"}}
    });
    let resp = dispatch_tool(msg, brain).await;
    assert!(
        !resp["error"].is_null(),
        "short content should produce an error"
    );
}

#[tokio::test]
async fn dispatch_recall_returns_remembered_node_at_top() {
    let (brain, _dir) = make_brain().await;

    // Store first
    let store_msg = json!({
        "jsonrpc":"2.0","id":5,"method":"tools/call",
        "params":{"name":"remember","arguments":{
            "content": "sqlite fts5 full text search is the keyword fallback path"
        }}
    });
    let store_resp = dispatch_tool(store_msg, Arc::clone(&brain)).await;
    assert!(store_resp["error"].is_null());
    let text = store_resp["result"]["content"][0]["text"].as_str().unwrap();
    let stored: Value = serde_json::from_str(text).unwrap();
    let stored_id = stored["id"].as_str().unwrap();

    // Recall
    let recall_msg = json!({
        "jsonrpc":"2.0","id":6,"method":"tools/call",
        "params":{"name":"recall","arguments":{"query":"sqlite fts5 keyword search","top_k":5}}
    });
    let recall_resp = dispatch_tool(recall_msg, brain).await;
    assert!(recall_resp["error"].is_null());
    let text = recall_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    let results: Vec<Value> = serde_json::from_str(text).unwrap();
    assert!(!results.is_empty(), "should return at least one result");
    assert_eq!(
        results[0]["memory"]["id"].as_str().unwrap(),
        stored_id,
        "stored memory should rank first"
    );
}

#[tokio::test]
async fn dispatch_associate_creates_link() {
    let (brain, _dir) = make_brain().await;

    let store = |content: &'static str, brain: Arc<CerebroCortex>| async move {
        let msg = json!({
            "jsonrpc":"2.0","id":0,"method":"tools/call",
            "params":{"name":"remember","arguments":{"content":content}}
        });
        let resp = dispatch_tool(msg, brain).await;
        let text = resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .to_string();
        let node: Value = serde_json::from_str(&text).unwrap();
        node["id"].as_str().unwrap().to_string()
    };

    let a_id = store(
        "Rust ownership model prevents memory leaks at compile time",
        Arc::clone(&brain),
    )
    .await;
    let b_id = store(
        "C++ uses RAII for deterministic resource management patterns",
        Arc::clone(&brain),
    )
    .await;

    let assoc_msg = json!({
        "jsonrpc":"2.0","id":7,"method":"tools/call",
        "params":{"name":"associate","arguments":{
            "source_id": a_id,
            "target_id": b_id,
            "link_type": "semantic",
            "weight": 0.8
        }}
    });
    let resp = dispatch_tool(assoc_msg, Arc::clone(&brain)).await;
    assert!(
        resp["error"].is_null(),
        "associate should not error: {}",
        resp["error"]
    );
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let result: Value = serde_json::from_str(text).unwrap();
    assert_eq!(result["status"], "ok");

    // Verify edge in graph
    let storage = brain.storage.read().await;
    let neighbors = storage.graph.neighbors(&MemoryId(a_id));
    assert_eq!(neighbors.len(), 1);
    assert_eq!(neighbors[0], &MemoryId(b_id));
}

#[tokio::test]
async fn dispatch_isolates_handler_panic_and_keeps_serving() {
    let (brain, _dir) = make_brain().await;

    // A handler that panics must NOT unwind the daemon — it must come back
    // as a JSON-RPC internal error (-32603).
    let panic_msg = json!({
        "jsonrpc":"2.0","id":99,"method":"tools/call",
        "params":{"name":"__panic_test__","arguments":{}}
    });
    let resp = dispatch_tool(panic_msg, Arc::clone(&brain)).await;
    assert_eq!(resp["id"], 99, "id must still be echoed after a panic");
    assert_eq!(
        resp["error"]["code"], -32603,
        "panic should map to internal error"
    );

    // The brain is still usable for the very next call (no poisoning).
    let next = json!({
        "jsonrpc":"2.0","id":100,"method":"tools/call",
        "params":{"name":"remember","arguments":{
            "content":"the daemon survived a panicking handler and still serves"
        }}
    });
    let resp2 = dispatch_tool(next, brain).await;
    assert!(
        resp2["error"].is_null(),
        "post-panic call should succeed: {}",
        resp2["error"]
    );
}

#[tokio::test]
async fn wire_view_drops_bookkeeping_and_rounds() {
    // The wire-view contract: memory-returning tools must NOT serde-dump
    // the storage model into the context window. access_times (ns
    // timestamps) and FSRS strength internals stay out; salience is 2dp;
    // timestamps are second-precision. export_memories stays raw.
    let (brain, _dir) = make_brain().await;
    let store = json!({
        "jsonrpc":"2.0","id":50,"method":"tools/call",
        "params":{"name":"remember","arguments":{
            "content":"wire view calibration memory — long enough to pass the thalamus gate",
            "salience": 0.8500000238418579, "tags":["wire-test"]
        }}
    });
    let resp = dispatch_tool(store, Arc::clone(&brain)).await;
    assert!(
        resp["error"].is_null(),
        "remember failed: {}",
        resp["error"]
    );
    let node: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();

    assert!(
        node.get("access_times").is_none(),
        "access_times must not reach the wire"
    );
    assert!(
        node.get("strength").is_none(),
        "FSRS strength internals must not reach the wire"
    );
    assert_eq!(
        node["salience"], 0.85,
        "salience rounds to 2dp: {}",
        node["salience"]
    );
    let ts = node["created_at"].as_str().unwrap();
    assert!(!ts.contains('.'), "timestamps are second-precision: {ts}");
    assert!(
        node["content"].as_str().unwrap().starts_with("wire view"),
        "content intact"
    );

    // recall hits carry the same view, with a rounded score.
    let recall = json!({
        "jsonrpc":"2.0","id":51,"method":"tools/call",
        "params":{"name":"recall","arguments":{"query":"wire view calibration"}}
    });
    let resp = dispatch_tool(recall, Arc::clone(&brain)).await;
    let hits: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(
        !hits.as_array().unwrap().is_empty(),
        "recall finds the memory"
    );
    assert!(
        hits[0]["memory"].get("access_times").is_none(),
        "hit memories use the wire view"
    );

    // export_memories is the deliberate exception — full fidelity.
    let export = json!({
        "jsonrpc":"2.0","id":52,"method":"tools/call",
        "params":{"name":"export_memories","arguments":{}}
    });
    let resp = dispatch_tool(export, Arc::clone(&brain)).await;
    let dump: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(
        dump[0].get("access_times").is_some(),
        "export keeps the raw storage model"
    );
    assert!(dump[0].get("strength").is_some(), "export keeps FSRS state");
}

#[tokio::test]
async fn listing_tools_return_summaries_not_bodies() {
    // The listing contract (layer 3 of the token-efficiency arc): a
    // listing answers "what exists" — head + total length, never the full
    // text (a 50-procedure browse was 145k chars). Bodies stay one call
    // away: get_memory, or the task-matched fetchers which return full
    // texts on purpose. Truncation must be structurally visible
    // (content_head + content_chars), never a silent cut.
    let (brain, _dir) = make_brain().await;

    // Multibyte chars up front so the 200-char head cut would panic if it
    // were a byte slice; body well past the window.
    let body = format!(
        "Sécurité déploiement — étape par étape: {}",
        "x".repeat(400)
    );
    let store = json!({
        "jsonrpc":"2.0","id":60,"method":"tools/call",
        "params":{"name":"store_procedure","arguments":{
            "content": body, "tags":["deploy-ops"], "agent_id":"FORGE"
        }}
    });
    let resp = dispatch_tool(store, Arc::clone(&brain)).await;
    assert!(
        resp["error"].is_null(),
        "store_procedure failed: {}",
        resp["error"]
    );
    let stored: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let proc_id = stored["id"].as_str().unwrap().to_string();

    // list_procedures → summary rows, no bodies.
    let listing = json!({
        "jsonrpc":"2.0","id":61,"method":"tools/call",
        "params":{"name":"list_procedures","arguments":{"agent_id":"FORGE"}}
    });
    let resp = dispatch_tool(listing, Arc::clone(&brain)).await;
    let rows: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    let row = &rows.as_array().expect("array of summaries")[0];
    assert!(
        row.get("content").is_none(),
        "a listing must not carry the body"
    );
    assert_eq!(
        row["content_head"].as_str().unwrap().chars().count(),
        200,
        "head is exactly the summary window"
    );
    assert_eq!(
        row["content_chars"].as_u64().unwrap() as usize,
        body.chars().count(),
        "total length makes the truncation visible"
    );
    assert!(
        row.get("strength").is_none() && row.get("access_times").is_none(),
        "summaries carry no scheduler state"
    );

    // The full body is one get_memory away…
    let get = json!({
        "jsonrpc":"2.0","id":62,"method":"tools/call",
        "params":{"name":"get_memory","arguments":{
            "memory_id": proc_id, "agent_id":"FORGE"
        }}
    });
    let resp = dispatch_tool(get, Arc::clone(&brain)).await;
    let node: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(
        node["content"].as_str().unwrap(),
        body,
        "get_memory returns the full body"
    );

    // …and find_relevant_procedures stays a full-text fetcher by design.
    let frp = json!({
        "jsonrpc":"2.0","id":63,"method":"tools/call",
        "params":{"name":"find_relevant_procedures","arguments":{
            "tags":["deploy-ops"], "agent_id":"FORGE"
        }}
    });
    let resp = dispatch_tool(frp, Arc::clone(&brain)).await;
    let found: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(
        found["procedures"][0]["content"].as_str().unwrap(),
        body,
        "the task-matched fetcher returns full texts"
    );

    // Intentions, schemas, and find_by_tags share the summary shape.
    let long_intent = format!(
        "Remember to re-verify the relay after the merge — {}",
        "y".repeat(300)
    );
    let store = json!({
        "jsonrpc":"2.0","id":64,"method":"tools/call",
        "params":{"name":"store_intention","arguments":{
            "content": long_intent, "agent_id":"FORGE"
        }}
    });
    let resp = dispatch_tool(store, Arc::clone(&brain)).await;
    assert!(
        resp["error"].is_null(),
        "store_intention failed: {}",
        resp["error"]
    );
    let listing = json!({
        "jsonrpc":"2.0","id":65,"method":"tools/call",
        "params":{"name":"list_intentions","arguments":{"agent_id":"FORGE"}}
    });
    let resp = dispatch_tool(listing, Arc::clone(&brain)).await;
    let rows: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(
        rows[0].get("content").is_none() && rows[0].get("content_head").is_some(),
        "list_intentions uses the summary view: {rows}"
    );

    let store = json!({
        "jsonrpc":"2.0","id":66,"method":"tools/call",
        "params":{"name":"create_schema","arguments":{
            "content": format!("When a subsystem is swapped, verify the running commit — {}", "z".repeat(300)),
            "source_ids": [proc_id], "agent_id":"FORGE"
        }}
    });
    let resp = dispatch_tool(store, Arc::clone(&brain)).await;
    assert!(
        resp["error"].is_null(),
        "create_schema failed: {}",
        resp["error"]
    );
    let listing = json!({
        "jsonrpc":"2.0","id":67,"method":"tools/call",
        "params":{"name":"list_schemas","arguments":{"agent_id":"FORGE"}}
    });
    let resp = dispatch_tool(listing, Arc::clone(&brain)).await;
    let rows: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(
        rows[0].get("content").is_none() && rows[0].get("content_head").is_some(),
        "list_schemas uses the summary view: {rows}"
    );

    let find = json!({
        "jsonrpc":"2.0","id":68,"method":"tools/call",
        "params":{"name":"find_by_tags","arguments":{
            "tags":["deploy-ops"], "agent_id":"FORGE"
        }}
    });
    let resp = dispatch_tool(find, Arc::clone(&brain)).await;
    let rows: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert!(
        rows[0].get("content").is_none() && rows[0].get("content_head").is_some(),
        "find_by_tags rows are the same summary shape: {rows}"
    );
}

#[tokio::test]
async fn dispatch_missing_required_arg_is_invalid_params() {
    let (brain, _dir) = make_brain().await;
    // remember with no content → argument validation failure → -32602.
    let msg = json!({
        "jsonrpc":"2.0","id":11,"method":"tools/call",
        "params":{"name":"remember","arguments":{}}
    });
    let resp = dispatch_tool(msg, brain).await;
    assert_eq!(
        resp["error"]["code"], -32602,
        "missing required arg should be Invalid params, got {}",
        resp["error"]
    );
}

#[tokio::test]
async fn dispatch_unknown_tool_errors_not_success() {
    let (brain, _dir) = make_brain().await;
    // An unadvertised name must return an honest error, never a success stub
    // (C-RS-007 — nothing is deferred anymore, so the probe is a fake name).
    let msg = json!({
        "jsonrpc":"2.0","id":12,"method":"tools/call",
        "params":{"name":"definitely_not_a_tool","arguments":{}}
    });
    let resp = dispatch_tool(msg, brain).await;
    assert!(
        resp["result"].is_null(),
        "unknown tool must not return a success result"
    );
    assert_eq!(
        resp["error"]["code"], -32601,
        "unknown tool should map to method-not-found, got {}",
        resp["error"]
    );
}

// ---- ingest_file: the last Tier-7 stub, now real ------------------------

#[tokio::test]
async fn dispatch_ingest_file_markdown_sections_end_to_end() {
    let (brain, _dir) = make_brain().await;
    let tmp = tempfile::TempDir::new().unwrap();
    let md_path = tmp.path().join("deploy-notes.md");
    std::fs::write(
        &md_path,
        "---\ntype: procedural\ntags: [ops]\n---\n\
             ## Hot Swap\nStop the service, copy the binary over, start it again.\n\n\
             ## Verify\nTail the journal for the first twenty lines after restart.\n",
    )
    .unwrap();

    let msg = json!({
        "jsonrpc":"2.0","id":30,"method":"tools/call",
        "params":{"name":"ingest_file","arguments":{
            "file_path": md_path.to_str().unwrap(),
            "tags": "imported",
            "agent_id": "FORGE"
        }}
    });
    let resp = dispatch_tool(msg, Arc::clone(&brain)).await;
    assert!(resp["error"].is_null(), "ingest error: {}", resp["error"]);
    let report: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(report["kind"], "markdown");
    assert_eq!(report["memories_imported"], 2, "two ## sections: {report}");
    assert_eq!(report["memory_ids"].as_array().unwrap().len(), 2);

    // The whole import is addressable via its source tag…
    let find = json!({
        "jsonrpc":"2.0","id":31,"method":"tools/call",
        "params":{"name":"find_by_tags","arguments":{
            "tags":["source:deploy-notes.md","imported"], "agent_id":"FORGE"
        }}
    });
    let resp = dispatch_tool(find, Arc::clone(&brain)).await;
    let hits: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(
        hits.as_array().unwrap().len(),
        2,
        "source tag finds the import"
    );
    // …frontmatter type + section-slug tags landed…
    assert_eq!(
        hits[0]["memory_type"], "procedural",
        "frontmatter type applies"
    );
    let all_tags: Vec<String> = hits
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|h| {
            h["tags"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| t.as_str().unwrap().to_string())
        })
        .collect();
    assert!(
        all_tags.iter().any(|t| t == "hot_swap"),
        "section slug tag: {all_tags:?}"
    );
    assert!(
        all_tags.iter().any(|t| t == "ops"),
        "frontmatter tag: {all_tags:?}"
    );

    // …and the mutation left an audit row (52ed3dd whitelist).
    let audit = json!({
        "jsonrpc":"2.0","id":32,"method":"tools/call",
        "params":{"name":"query_audit","arguments":{"action":"ingest_file"}}
    });
    let resp = dispatch_tool(audit, Arc::clone(&brain)).await;
    let rows: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(
        rows.as_array().unwrap().len(),
        1,
        "ingest_file must be audited"
    );
}

#[tokio::test]
async fn dispatch_ingest_file_json_records() {
    let (brain, _dir) = make_brain().await;
    let tmp = tempfile::TempDir::new().unwrap();
    let json_path = tmp.path().join("memories.json");
    std::fs::write(
        &json_path,
        r#"[
            "a bare string memory imported from json",
            {"content": "how to rotate the relay token safely", "type": "procedural",
             "tags": ["relay"], "salience": 0.9}
        ]"#,
    )
    .unwrap();

    let msg = json!({
        "jsonrpc":"2.0","id":33,"method":"tools/call",
        "params":{"name":"ingest_file","arguments":{
            "file_path": json_path.to_str().unwrap()
        }}
    });
    let resp = dispatch_tool(msg, Arc::clone(&brain)).await;
    assert!(resp["error"].is_null(), "ingest error: {}", resp["error"]);
    let report: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(report["kind"], "json");
    assert_eq!(report["memories_imported"], 2, "{report}");

    // The record's own type/tags/salience land on its memory.
    let find = json!({
        "jsonrpc":"2.0","id":34,"method":"tools/call",
        "params":{"name":"find_by_tags","arguments":{ "tags":["relay"] }}
    });
    let resp = dispatch_tool(find, Arc::clone(&brain)).await;
    let hits: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(hits.as_array().unwrap().len(), 1);
    assert_eq!(hits[0]["memory_type"], "procedural");
    assert!((hits[0]["salience"].as_f64().unwrap() - 0.9).abs() < 1e-6);
}

#[tokio::test]
async fn dispatch_ingest_file_honest_errors() {
    let (brain, _dir) = make_brain().await;
    // Missing file_path → Invalid params.
    let msg = json!({
        "jsonrpc":"2.0","id":35,"method":"tools/call",
        "params":{"name":"ingest_file","arguments":{}}
    });
    let resp = dispatch_tool(msg, Arc::clone(&brain)).await;
    assert_eq!(resp["error"]["code"], -32602, "{}", resp["error"]);

    // Nonexistent file → an error, not a success.
    let msg = json!({
        "jsonrpc":"2.0","id":36,"method":"tools/call",
        "params":{"name":"ingest_file","arguments":{"file_path":"/nope/missing.txt"}}
    });
    let resp = dispatch_tool(msg, Arc::clone(&brain)).await;
    assert!(!resp["error"].is_null(), "missing file must error");

    // Unsupported extension → an honest no-handler error.
    let tmp = tempfile::TempDir::new().unwrap();
    let bin = tmp.path().join("blob.bin");
    std::fs::write(&bin, [0u8; 32]).unwrap();
    let msg = json!({
        "jsonrpc":"2.0","id":37,"method":"tools/call",
        "params":{"name":"ingest_file","arguments":{"file_path": bin.to_str().unwrap()}}
    });
    let resp = dispatch_tool(msg, Arc::clone(&brain)).await;
    let err = resp["error"]["message"].as_str().unwrap_or_default();
    assert!(err.contains("no handler"), "got: {err}");
}

#[tokio::test]
async fn dispatch_describe_image_requires_an_image() {
    let (brain, _dir) = make_brain().await;
    // describe_image is now implemented (not a deferred stub): with neither
    // path nor b64 it must be Invalid params (-32602), NOT method-not-found.
    let msg = json!({
        "jsonrpc":"2.0","id":13,"method":"tools/call",
        "params":{"name":"describe_image","arguments":{}}
    });
    let resp = dispatch_tool(msg, brain).await;
    assert!(resp["result"].is_null());
    assert_eq!(
        resp["error"]["code"], -32602,
        "missing image should be Invalid params, got {}",
        resp["error"]
    );
}

#[test]
fn handshake_guards_on_initialize_method() {
    // A non-initialize first message must get method_not_found, not an init reply.
    let bad = json!({"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}});
    assert_eq!(bad["method"].as_str(), Some("tools/list"));
    // (The guard itself lives in main.rs; here we assert method_not_found shape.)
    let resp = method_not_found(&bad);
    assert_eq!(resp["error"]["code"], -32601);
    assert_eq!(resp["id"], 1);
}

#[tokio::test]
async fn dispatch_dream_run_returns_report() {
    let (brain, _dir) = make_brain().await;
    let msg = json!({
        "jsonrpc":"2.0","id":8,"method":"tools/call",
        "params":{"name":"dream_run","arguments":{"max_llm_calls":0}}
    });
    let resp = dispatch_tool(msg, brain).await;
    assert!(
        resp["error"].is_null(),
        "dream_run should not produce a protocol error: {}",
        resp["error"]
    );
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let result: Value = serde_json::from_str(text).unwrap();
    // Report always has phases array (8 phases since the exo-evolution port:
    // the original 6 plus `variation` and `skill_competition`) and success field
    assert!(
        result["phases"].is_array(),
        "dream report should have phases: {result}"
    );
    assert_eq!(result["phases"].as_array().unwrap().len(), 8);
    assert!(result["success"].is_boolean());
}

#[test]
fn normalize_priority_is_case_insensitive() {
    assert_eq!(normalize_priority("medium"), "MEDIUM");
    assert_eq!(normalize_priority("Medium"), "MEDIUM");
    assert_eq!(normalize_priority("MEDIUM"), "MEDIUM");
    assert_eq!(normalize_priority("high"), "HIGH");
}

// CB-011: anyOf[array,string] coercion — a bare string is a single-element
// vec, an array keeps its strings, other shapes are empty.
#[test]
fn coerce_str_list_accepts_array_and_bare_string() {
    assert_eq!(coerce_str_list(&json!(["a", "b"])), vec!["a", "b"]);
    assert_eq!(coerce_str_list(&json!("urgent")), vec!["urgent"]);
    assert!(coerce_str_list(&Value::Null).is_empty());
    assert!(coerce_str_list(&json!(42)).is_empty());
    // mixed array drops non-strings
    assert_eq!(coerce_str_list(&json!(["a", 1, "b"])), vec!["a", "b"]);
}

// CB-010: parse_error is a well-formed JSON-RPC -32700 with a null id.
#[test]
fn parse_error_is_jsonrpc_minus_32700_with_null_id() {
    let e = parse_error();
    assert_eq!(e["jsonrpc"], "2.0");
    assert_eq!(e["error"]["code"], -32700);
    assert!(e["id"].is_null());
}

// CB-011: remember with a bare-string `tags` must actually store the tag,
// not silently drop it (the schema advertises anyOf[array,string]).
#[tokio::test]
async fn dispatch_remember_accepts_bare_string_tag() {
    let (brain, _dir) = make_brain().await;
    let msg = json!({
        "jsonrpc":"2.0","id":20,"method":"tools/call",
        "params":{"name":"remember","arguments":{
            "content":"a memory tagged with a single bare-string tag value",
            "tags":"urgent"
        }}
    });
    let resp = dispatch_tool(msg, brain).await;
    assert!(
        resp["error"].is_null(),
        "unexpected error: {}",
        resp["error"]
    );
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let node: Value = serde_json::from_str(text).unwrap();
    let tags = node["tags"].as_array().unwrap();
    assert!(
        tags.iter().any(|t| t == "urgent"),
        "bare-string tag must be stored, got {:?}",
        tags
    );
}

// CB-025: store_procedure must persist `derived_from` provenance (mirrors
// create_schema), accepting a bare string too (CB-011).
#[tokio::test]
async fn dispatch_store_procedure_persists_derived_from() {
    let (brain, _dir) = make_brain().await;
    let msg = json!({
        "jsonrpc":"2.0","id":21,"method":"tools/call",
        "params":{"name":"store_procedure","arguments":{
            "content":"how to safely hot-swap the cerebro-mcp binary on the Pi",
            "derived_from":"mem-123"
        }}
    });
    let resp = dispatch_tool(msg, Arc::clone(&brain)).await;
    assert!(
        resp["error"].is_null(),
        "unexpected error: {}",
        resp["error"]
    );
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let result: Value = serde_json::from_str(text).unwrap();
    let id = result["id"].as_str().unwrap();

    // Read the stored node back and confirm provenance landed in metadata.
    let scope = VisibilityScope::global();
    let node = brain
        .storage
        .read()
        .await
        .sqlite
        .get_memory(&MemoryId(id.to_string()), &scope)
        .await
        .unwrap()
        .unwrap();
    let sources = node.metadata["derived_from"].as_array().unwrap();
    assert!(
        sources.iter().any(|s| s == "mem-123"),
        "derived_from must be persisted, got {:?}",
        node.metadata
    );
}

// C1 residue: memory_store is a TRUE alias of remember — its documented
// memory_type / tags / salience args must land, not be silently dropped.
#[tokio::test]
async fn dispatch_memory_store_honors_documented_args() {
    let (brain, _dir) = make_brain().await;
    let msg = json!({
        "jsonrpc":"2.0","id":22,"method":"tools/call",
        "params":{"name":"memory_store","arguments":{
            "content":"undo snapshot of the previous soul kernel before rewrite",
            "memory_type":"episodic",
            "tags":"undo_snapshot",
            "salience":0.25
        }}
    });
    let resp = dispatch_tool(msg, brain).await;
    assert!(
        resp["error"].is_null(),
        "unexpected error: {}",
        resp["error"]
    );
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let node: Value = serde_json::from_str(text).unwrap();
    assert_eq!(node["memory_type"], "episodic", "memory_type must land");
    assert!(
        node["tags"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t == "undo_snapshot"),
        "tags must land, got {:?}",
        node["tags"]
    );
    assert!(
        (node["salience"].as_f64().unwrap() - 0.25).abs() < 1e-6,
        "salience must land, got {}",
        node["salience"]
    );
}

// C1 residue: update_memory's orphan guard — privatizing an owner-less
// memory is refused (it would be visible to no one) until set_agent_id
// attributes it, after which the same call succeeds.
#[tokio::test]
async fn update_memory_orphan_guard_refuses_ownerless_privatize() {
    let (brain, _dir) = make_brain().await;
    let store = json!({
        "jsonrpc":"2.0","id":23,"method":"tools/call",
        "params":{"name":"remember","arguments":{
            "content":"an owner-less shared memory that someone tries to privatize"
        }}
    });
    let resp = dispatch_tool(store, Arc::clone(&brain)).await;
    let text = resp["result"]["content"][0]["text"].as_str().unwrap();
    let id = serde_json::from_str::<Value>(text).unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();

    let privatize = json!({
        "jsonrpc":"2.0","id":24,"method":"tools/call",
        "params":{"name":"update_memory","arguments":{
            "memory_id": id, "visibility":"private"
        }}
    });
    let resp = dispatch_tool(privatize, Arc::clone(&brain)).await;
    assert!(
        !resp["error"].is_null(),
        "privatizing an owner-less memory must be refused"
    );

    let unscoped_heal = json!({
        "jsonrpc":"2.0","id":245,"method":"tools/call",
        "params":{"name":"update_memory","arguments":{
            "memory_id": id, "visibility":"private", "set_agent_id":"FORGE"
        }}
    });
    let resp = dispatch_tool(unscoped_heal, Arc::clone(&brain)).await;
    assert!(
        !resp["error"].is_null(),
        "set_agent_id without caller agent_id must be refused"
    );

    let heal = json!({
        "jsonrpc":"2.0","id":25,"method":"tools/call",
        "params":{"name":"update_memory","arguments":{
            "memory_id": id, "visibility":"private", "set_agent_id":"FORGE", "agent_id":"FORGE"
        }}
    });
    let resp = dispatch_tool(heal, Arc::clone(&brain)).await;
    assert!(
        resp["error"].is_null(),
        "attributed privatize must succeed: {}",
        resp["error"]
    );
    let node: Value =
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(node["visibility"], "private");
    assert_eq!(node["agent_id"], "FORGE");
}

#[tokio::test]
async fn session_save_recall_priority_casing_matches() {
    let (brain, _dir) = make_brain().await;

    // Save with lowercase priority — the store path must canonicalize it.
    let save_msg = json!({
        "jsonrpc":"2.0","id":10,"method":"tools/call",
        "params":{"name":"session_save","arguments":{
            "content": "FORGE session: wired constant-time token compare and char-safe truncation",
            "priority": "high"
        }}
    });
    let save_resp = dispatch_tool(save_msg, Arc::clone(&brain)).await;
    assert!(
        save_resp["error"].is_null(),
        "session_save error: {}",
        save_resp["error"]
    );

    // Recall with uppercase filter — must still match the lowercase save.
    let recall_msg = json!({
        "jsonrpc":"2.0","id":11,"method":"tools/call",
        "params":{"name":"session_recall","arguments":{
            "query": "FORGE session constant-time token truncation",
            "priority": "HIGH",
            "top_k": 5
        }}
    });
    let recall_resp = dispatch_tool(recall_msg, Arc::clone(&brain)).await;
    assert!(
        recall_resp["error"].is_null(),
        "session_recall error: {}",
        recall_resp["error"]
    );
    let text = recall_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    let results: Vec<Value> = serde_json::from_str(text).unwrap();
    assert!(
        !results.is_empty(),
        "uppercase priority filter must match the lowercase-saved note"
    );
}

#[tokio::test]
async fn agy_discover_fallback_and_ping_handshake() {
    let (brain, _dir) = make_brain().await;
    let mut initialized = false;

    // 1. Pre-initialize `server/discover` probe (AGY CLI) -> -32601, stays uninitialized.
    let disc = handle_frame(
        &mut initialized,
        json!({
            "jsonrpc": "2.0", "id": 0, "method": "server/discover", "params": {}
        }),
        Arc::clone(&brain),
    )
    .await
    .expect("must reply to discover probe");
    assert!(!initialized);
    assert_eq!(disc["error"]["code"], -32601);

    // 2. Pre-initialize `tools/list` is rejected until `initialize` completes.
    let premature = handle_frame(
        &mut initialized,
        json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/list"
        }),
        Arc::clone(&brain),
    )
    .await
    .unwrap();
    assert_eq!(premature["error"]["code"], -32601);

    // 3. `ping` succeeds pre- and post-initialize.
    let ping = handle_frame(
        &mut initialized,
        json!({
            "jsonrpc": "2.0", "id": 2, "method": "ping"
        }),
        Arc::clone(&brain),
    )
    .await
    .unwrap();
    assert_eq!(ping["result"], json!({}));

    // 4. Fallback `initialize` succeeds and unlocks `tools/list`.
    let init = handle_frame(
        &mut initialized,
        json!({
            "jsonrpc": "2.0", "id": 3, "method": "initialize", "params": {}
        }),
        Arc::clone(&brain),
    )
    .await
    .unwrap();
    assert!(initialized);
    assert_eq!(init["result"]["protocolVersion"], "2024-11-05");

    let tools = handle_frame(
        &mut initialized,
        json!({
            "jsonrpc": "2.0", "id": 4, "method": "tools/list"
        }),
        Arc::clone(&brain),
    )
    .await
    .unwrap();
    assert_eq!(tools["result"]["tools"].as_array().unwrap().len(), 67);
}

#[tokio::test]
async fn frame_router_distinguishes_notifications_null_id_and_non_objects() {
    let (brain, _dir) = make_brain().await;
    let mut initialized = true;

    // Omitted "id" = JSON-RPC notification -> None.
    assert!(handle_frame(
        &mut initialized,
        json!({
            "jsonrpc": "2.0", "method": "notifications/initialized"
        }),
        Arc::clone(&brain)
    )
    .await
    .is_none());
    assert!(handle_frame(
        &mut initialized,
        json!({
            "jsonrpc": "2.0", "method": "custom/event"
        }),
        Arc::clone(&brain)
    )
    .await
    .is_none());

    // Explicit `"id": null` on a request must NOT be silently dropped (H-02).
    let null_id_ping = handle_frame(
        &mut initialized,
        json!({
            "jsonrpc": "2.0", "id": null, "method": "ping"
        }),
        Arc::clone(&brain),
    )
    .await
    .expect("explicit null id must receive response");
    assert!(null_id_ping["id"].is_null());
    assert_eq!(null_id_ping["result"], json!({}));

    // Non-object JSON frames return -32600 Invalid Request instead of vanishing.
    let batch_err = handle_frame(&mut initialized, json!([1, 2]), Arc::clone(&brain))
        .await
        .expect("non-object frame must return -32600");
    assert_eq!(batch_err["error"]["code"], -32600);
}

#[tokio::test]
async fn s2a_scope_ownership_private_versions_single_restore_snapshot_and_salience_bounds() {
    let (brain, _dir) = make_brain().await;
    let call = |name: &str, args: Value| {
        json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": { "name": name, "arguments": args }
        })
    };

    // 1. Out-of-range salience rejected at MCP boundary with -32602 (`H-05`).
    let bad_sal = dispatch_tool(
        call(
            "remember",
            json!({
                "content": "valid length content with negative salience",
                "salience": -0.5
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert_eq!(bad_sal["error"]["code"], -32602);

    // 2. Alice stores a private memory and edits it once -> 1 version snapshot.
    let r1 = dispatch_tool(
        call(
            "remember",
            json!({
                "content": "alice private draft one for version gating",
                "agent_id": "alice",
                "visibility": "private"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    let mem_id =
        serde_json::from_str::<Value>(r1["result"]["content"][0]["text"].as_str().unwrap())
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();

    let r2 = dispatch_tool(
        call(
            "update_memory",
            json!({
                "memory_id": mem_id,
                "content": "alice private draft two for version gating",
                "agent_id": "alice"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert!(r2["error"].is_null(), "{}", r2["error"]);

    // Bob cannot read Alice's private version history (`H-12`).
    let bob_vers = dispatch_tool(
        call(
            "get_memory_versions",
            json!({ "memory_id": mem_id, "agent_id": "bob" }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert!(!bob_vers["error"].is_null());

    // Alice sees 1 version; restoring it creates exactly 1 pre-restore snapshot (not 2, `H-15`).
    let alice_vers = dispatch_tool(
        call(
            "get_memory_versions",
            json!({ "memory_id": mem_id, "agent_id": "alice" }),
        ),
        Arc::clone(&brain),
    )
    .await;
    let vers: Vec<Value> =
        serde_json::from_str(alice_vers["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(vers.len(), 1);
    let vid = vers[0]["id"].as_i64().unwrap();

    let restored = dispatch_tool(
        call(
            "restore_version",
            json!({ "version_id": vid, "agent_id": "alice" }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert!(restored["error"].is_null(), "{}", restored["error"]);

    let after_vers = dispatch_tool(
        call(
            "get_memory_versions",
            json!({ "memory_id": mem_id, "agent_id": "alice" }),
        ),
        Arc::clone(&brain),
    )
    .await;
    let vers_after: Vec<Value> =
        serde_json::from_str(after_vers["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(
        vers_after.len(),
        2,
        "restore_version must create exactly 1 snapshot, not double-snapshot"
    );

    // 3. Alice shares a memory; Bob can read it, but Bob's scoped `update_memory` is refused (`C-06`).
    let s1 = dispatch_tool(
        call(
            "remember",
            json!({
                "content": "alice shared design contract across the colony",
                "agent_id": "alice"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    let shared_id =
        serde_json::from_str::<Value>(s1["result"]["content"][0]["text"].as_str().unwrap())
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();

    let hijack = dispatch_tool(
        call(
            "update_memory",
            json!({
                "memory_id": shared_id,
                "content": "bob overwrote alice shared contract",
                "agent_id": "bob"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert!(
        !hijack["error"].is_null(),
        "scoped foreign agent must not overwrite another agent's shared memory"
    );
}

// S2b: session_save accepts session_summary alias and formats structured sections (`R-16` / `M-14`).
#[tokio::test]
async fn session_save_accepts_alias_and_structured_sections() {
    let (brain, _dir) = make_brain().await;
    let call = |name: &str, args: Value| {
        json!({
            "jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name": name, "arguments": args}
        })
    };
    let read = |resp: &Value| -> Value {
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    };

    let saved = read(
        &dispatch_tool(
            call(
                "session_save",
                json!({
                    "session_summary": "Shipped S2b lifted engines and Gemini SSE client",
                    "key_discoveries": ["v1beta thought parts must be skipped", "bootstrap stays read-only"],
                    "unfinished_business": ["S2c Lucida UI fixes"],
                    "if_disoriented": "Read docs/CHARTER.md and BACKLOG.md",
                    "agent_id": "FORGE",
                    "priority": "high"
                }),
            ),
            Arc::clone(&brain),
        )
        .await,
    );
    let mid = saved["id"].as_str().unwrap();

    let fetched = read(
        &dispatch_tool(
            call(
                "get_memory",
                json!({ "memory_id": mid, "agent_id": "FORGE" }),
            ),
            Arc::clone(&brain),
        )
        .await,
    );
    let body = fetched["content"].as_str().unwrap();
    assert!(body.contains("Shipped S2b lifted engines and Gemini SSE client"));
    assert!(body.contains("## Key Discoveries"));
    assert!(body.contains("- v1beta thought parts must be skipped"));
    assert!(body.contains("## Unfinished Business"));
    assert!(body.contains("- S2c Lucida UI fixes"));
    assert!(body.contains("## If Disoriented"));
    assert!(body.contains("Read docs/CHARTER.md and BACKLOG.md"));
}

// S2b: check_near_duplicates honestly reports no vectors in FTS5-only mode and
// detects exact-cosine near-duplicates once embeddings are stored (`M-02` / `L4-15`).
#[tokio::test]
async fn check_near_duplicates_reports_honestly_and_detects_cosine_pairs() {
    let (brain, _dir) = make_brain().await;
    let call = |name: &str, args: Value| {
        json!({
            "jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name": name, "arguments": args}
        })
    };
    let read = |resp: &Value| -> Value {
        serde_json::from_str(resp["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    };

    let m1 = read(
        &dispatch_tool(
            call(
                "remember",
                json!({
                    "content": "sqlite-vec cosine distance metric keeps similarity monotonic",
                    "agent_id": "FORGE"
                }),
            ),
            Arc::clone(&brain),
        )
        .await,
    )["id"]
        .as_str()
        .unwrap()
        .to_string();

    let m2 = read(
        &dispatch_tool(
            call(
                "remember",
                json!({
                    "content": "sqlite-vec cosine distance keeps similarity strictly monotonic",
                    "agent_id": "FORGE"
                }),
            ),
            Arc::clone(&brain),
        )
        .await,
    )["id"]
        .as_str()
        .unwrap()
        .to_string();

    // Without embeddings, check_near_duplicates returns 0 embeddings_checked + honest note.
    let empty_res = read(
        &dispatch_tool(
            call(
                "check_near_duplicates",
                json!({ "threshold": 0.90, "agent_id": "FORGE" }),
            ),
            Arc::clone(&brain),
        )
        .await,
    );
    assert_eq!(empty_res["embedded_scanned"].as_u64(), Some(0));
    assert!(empty_res["note"].as_str().is_some());

    // Store two near-parallel 384-dim vectors and re-check.
    let mut v1 = vec![0.0_f32; 384];
    v1[0] = 1.0;
    let mut v2 = vec![0.0_f32; 384];
    v2[0] = 0.995;
    v2[1] = (1.0_f32 - 0.995_f32 * 0.995_f32).sqrt();
    {
        let storage = brain.storage.read().await;
        storage
            .vector
            .store_raw_embedding(&cerebro::types::MemoryId(m1.clone()), &v1)
            .await
            .unwrap();
        storage
            .vector
            .store_raw_embedding(&cerebro::types::MemoryId(m2.clone()), &v2)
            .await
            .unwrap();
    }

    let dup_res = read(
        &dispatch_tool(
            call(
                "check_near_duplicates",
                json!({ "threshold": 0.95, "agent_id": "FORGE" }),
            ),
            Arc::clone(&brain),
        )
        .await,
    );
    assert_eq!(dup_res["embedded_scanned"].as_u64(), Some(2));
    assert_eq!(dup_res["duplicates"].as_array().map(|a| a.len()), Some(1));
}

// S2b: invalid memory_type and link_type values return -32602 Invalid params (`M-14`).
#[tokio::test]
async fn strict_enum_validation_rejects_bogus_memory_and_link_types() {
    let (brain, _dir) = make_brain().await;
    let call = |name: &str, args: Value| {
        json!({
            "jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name": name, "arguments": args}
        })
    };

    let bad_mem = dispatch_tool(
        call(
            "remember",
            json!({
                "content": "valid length content with bogus memory type",
                "memory_type": "hallucinated_type"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert_eq!(bad_mem["error"]["code"].as_i64(), Some(-32602));

    let bad_link = dispatch_tool(
        call(
            "associate",
            json!({
                "source_id": "mem_a",
                "target_id": "mem_b",
                "link_type": "not_a_real_link_type"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert_eq!(bad_link["error"]["code"].as_i64(), Some(-32602));
}

// SA-5 (`eaebc9d` parity): `set_agent_id` is strictly orphan-claim-only to the stamped caller,
// `send_message` ignores forged `from_agent_id`, and `export_memories(since=...)` filters strictly after cutoff.
#[tokio::test]
async fn sa5_caller_alias_guards_and_export_since_filter() {
    let (brain, _dir) = make_brain().await;
    let call = |name: &str, args: Value| {
        json!({
            "jsonrpc":"2.0","id":1,"method":"tools/call",
            "params":{"name": name, "arguments": args}
        })
    };

    // 1. Owned memory refuses set_agent_id even when equal to caller.
    let owned_resp = dispatch_tool(
        call(
            "remember",
            json!({
                "content": "owned memory that must not accept set_agent_id again",
                "agent_id": "FORGE"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    let owned_id =
        serde_json::from_str::<Value>(owned_resp["result"]["content"][0]["text"].as_str().unwrap())
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();

    let repeat_claim = dispatch_tool(
        call(
            "update_memory",
            json!({
                "memory_id": owned_id,
                "agent_id": "FORGE",
                "set_agent_id": "FORGE"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert!(
        !repeat_claim["error"].is_null(),
        "set_agent_id on already-owned memory must fail"
    );

    // 2. send_message requires agent_id and ignores forged from_agent_id.
    let no_caller = dispatch_tool(
        call(
            "send_message",
            json!({
                "content": "forged message without stamped caller",
                "to_agent_id": "APEX",
                "from_agent_id": "CASTOR"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert!(
        !no_caller["error"].is_null(),
        "send_message without agent_id must fail"
    );

    let stamped_msg = dispatch_tool(
        call(
            "send_message",
            json!({
                "content": "authentic message from FORGE despite spoofed from_agent_id",
                "to_agent_id": "APEX",
                "from_agent_id": "SPOOFED",
                "agent_id": "FORGE"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert!(stamped_msg["error"].is_null(), "{}", stamped_msg["error"]);
    let msg_node: Value = serde_json::from_str(
        stamped_msg["result"]["content"][0]["text"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    let tags: Vec<&str> = msg_node["tags"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(tags.contains(&"from:FORGE"), "tags={tags:?}");
    assert!(!tags.contains(&"from:SPOOFED"), "tags={tags:?}");

    // 3. export_memories(since=...) returns only memories created strictly after cutoff.
    let cutoff = chrono::Utc::now();
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    let fresh_resp = dispatch_tool(
        call(
            "remember",
            json!({
                "content": "newly consolidated schematic memory after dream start",
                "memory_type": "schematic",
                "salience": 0.4,
                "agent_id": "FORGE"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    let fresh_id =
        serde_json::from_str::<Value>(fresh_resp["result"]["content"][0]["text"].as_str().unwrap())
            .unwrap()["id"]
            .as_str()
            .unwrap()
            .to_string();

    let exported = dispatch_tool(
        call(
            "export_memories",
            json!({
                "since": cutoff.to_rfc3339(),
                "agent_id": "FORGE"
            }),
        ),
        Arc::clone(&brain),
    )
    .await;
    assert!(exported["error"].is_null(), "{}", exported["error"]);
    let arr: Vec<Value> =
        serde_json::from_str(exported["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(arr.len(), 1);
    assert_eq!(arr[0]["id"].as_str(), Some(fresh_id.as_str()));
}
