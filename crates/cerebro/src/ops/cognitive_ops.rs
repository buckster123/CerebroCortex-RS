use std::sync::Arc;

use serde_json::{json, Value};

use crate::{types::MemoryType, CerebroCortex, VisionQuery};

use super::{
    agent_scope, coerce_str_list, parse_memory_type_opt, parse_salience_opt, wire_nodes,
    wire_summaries, ExecMode,
};

pub(super) async fn try_route(
    name: &str,
    args: &Value,
    brain: &Arc<CerebroCortex>,
    mode: ExecMode,
) -> Option<anyhow::Result<Value>> {
    let res = match name {
        // ------------------------------------------------------------------ //
        // Intentions — delegated to `cerebro::engines::ExecutiveEngine` (`PF-01`)
        // ------------------------------------------------------------------ //
        "store_intention" => {
            async {
                let content = args["content"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("content required"))?;
                let salience = parse_salience_opt(args)?.unwrap_or(0.7);
                let scope = agent_scope(args);
                let tags = coerce_str_list(&args["tags"]);
                let node = brain
                    .prefrontal
                    .store_intention(brain, content, tags, salience, scope)
                    .await?;
                Ok(json!({ "id": node.id, "status": "ok", "salience": node.salience }))
            }
            .await
        }

        "list_intentions" => {
            async {
                let min_salience = args["min_salience"].as_f64().unwrap_or(0.3) as f32;
                let limit = args["limit"].as_u64().unwrap_or(50) as usize;
                let scope = agent_scope(args);
                let nodes = brain
                    .prefrontal
                    .list_intentions(brain, min_salience, limit, &scope)
                    .await?;
                Ok(wire_summaries(&nodes))
            }
            .await
        }

        "resolve_intention" => {
            async {
                let memory_id = args["memory_id"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("memory_id required"))?;
                let scope = agent_scope(args);
                brain
                    .prefrontal
                    .resolve_intention(brain, memory_id, &scope)
                    .await?;
                Ok(json!({ "status": "ok", "resolved": memory_id }))
            }
            .await
        }

        // ------------------------------------------------------------------ //
        // Procedures — delegated to `cerebro::engines::ProceduralEngine` (`PF-01`)
        // ------------------------------------------------------------------ //
        "store_procedure" => {
            async {
                let content = args["content"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("content required"))?;
                let salience = parse_salience_opt(args)?.unwrap_or(0.8);
                let scope = agent_scope(args);
                let tags = coerce_str_list(&args["tags"]);
                let mut derived_from = coerce_str_list(&args["derived_from"]);
                derived_from.extend(coerce_str_list(&args["source_ids"]));
                let node = brain
                    .cerebellum
                    .store_procedure(brain, content, tags, salience, derived_from, scope)
                    .await?;
                Ok(json!({ "id": node.id, "status": "ok" }))
            }
            .await
        }

        "list_procedures" => {
            async {
                let min_salience = args["min_salience"].as_f64().unwrap_or(0.0) as f32;
                let limit = args["limit"].as_u64().unwrap_or(50) as usize;
                let scope = agent_scope(args);
                let nodes = brain
                    .cerebellum
                    .list_procedures(brain, min_salience, limit, &scope)
                    .await?;
                Ok(wire_summaries(&nodes))
            }
            .await
        }

        "find_relevant_procedures" => {
            async {
                let tags = coerce_str_list(&args["tags"]);
                let concepts = coerce_str_list(&args["concepts"]);
                let query = args["query"].as_str().unwrap_or("");
                let max_results = args["limit"].as_u64().unwrap_or(5) as usize;
                let scope = agent_scope(args);

                let report = brain
                    .cerebellum
                    .find_relevant_procedures(brain, &tags, &concepts, query, max_results, scope)
                    .await?;
                if tags.is_empty() && concepts.is_empty() && query.trim().is_empty() {
                    return Ok(json!({
                        "procedures": [],
                        "note": report.note,
                    }));
                }

                let mut out = json!({
                    "procedures": wire_nodes(&report.procedures),
                    "matched": {
                        "exact": report.exact_hits,
                        "semantic": report.semantic_hits,
                    },
                    "procedures_in_scope": report.procedures_in_scope,
                });
                if let Some(note) = report.note {
                    out["note"] = json!(note);
                }
                Ok(out)
            }
            .await
        }

        "record_procedure_outcome" => {
            async {
                let procedure_id = args["procedure_id"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("procedure_id required"))?;
                let success = args["success"]
                    .as_bool()
                    .ok_or_else(|| anyhow::anyhow!("success (bool) required"))?;
                let scope = agent_scope(args);
                let report = brain
                    .cerebellum
                    .record_outcome(brain, procedure_id, success, &scope)
                    .await?;
                Ok(json!({
                    "status":          "ok",
                    "procedure_id":    report.procedure_id,
                    "success":         report.success,
                    "new_salience":    report.new_salience,
                    "new_difficulty":  report.new_difficulty,
                    "prune_candidate": report.prune_candidate,
                    "outcomes":        report.outcomes,
                }))
            }
            .await
        }

        // ------------------------------------------------------------------ //
        // Schemas — delegated to `cerebro::engines::SchemaEngine` (`PF-01`)
        // ------------------------------------------------------------------ //
        "create_schema" => {
            async {
                let content = args["content"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("content required"))?;
                let source_ids = coerce_str_list(&args["source_ids"]);
                let salience = parse_salience_opt(args)?.unwrap_or(0.7);
                let scope = agent_scope(args);
                let tags = coerce_str_list(&args["tags"]);
                let node = brain
                    .neocortex
                    .create_schema(brain, content, source_ids, tags, salience, scope)
                    .await?;
                Ok(json!({ "id": node.id, "status": "ok" }))
            }
            .await
        }

        "list_schemas" => {
            async {
                let limit = args["limit"].as_u64().unwrap_or(50) as usize;
                let scope = agent_scope(args);
                let nodes = brain.neocortex.list_schemas(brain, limit, &scope).await?;
                Ok(wire_summaries(&nodes))
            }
            .await
        }

        "find_matching_schemas" => {
            async {
                let tags = coerce_str_list(&args["tags"]);
                let concepts = coerce_str_list(&args["concepts"]);
                let max_results = args["limit"].as_u64().unwrap_or(5) as usize;
                let scope = agent_scope(args);
                let nodes = brain
                    .neocortex
                    .find_matching_schemas(brain, &tags, &concepts, max_results, &scope)
                    .await?;
                Ok(wire_nodes(&nodes))
            }
            .await
        }

        "get_schema_sources" => {
            async {
                let schema_id = args["schema_id"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("schema_id required"))?;
                let scope = agent_scope(args);
                let sources = brain
                    .neocortex
                    .get_schema_sources(brain, schema_id, &scope)
                    .await?;
                Ok(json!({ "schema_id": schema_id, "source_ids": sources }))
            }
            .await
        }

        // ------------------------------------------------------------------ //
        // Dream, CCBS Bootstrap, Ingest & Vision
        // ------------------------------------------------------------------ //
        "dream_run" => {
            async {
                let max_llm_calls = args["max_llm_calls"].as_u64().unwrap_or(20) as usize;
                let scope = agent_scope(args);
                let report = brain
                    .dream
                    .run_cycle(scope, Arc::clone(brain), max_llm_calls)
                    .await?;
                Ok(serde_json::to_value(&report)?)
            }
            .await
        }

        "dream_status" => {
            async {
                let report = brain
                    .storage
                    .read()
                    .await
                    .sqlite
                    .get_last_dream_report()
                    .await?;
                Ok(report.unwrap_or(json!({ "status": "no_cycles_run" })))
            }
            .await
        }

        "cognitive_bootstrap" => {
            async {
                let query = args["query"].as_str().unwrap_or("");
                let mode = args["mode"].as_str().unwrap_or("standard");
                let max_tokens = args["max_tokens"].as_u64().unwrap_or(2000) as usize;
                let scope = agent_scope(args);
                crate::bootstrap::assemble_bootstrap(brain, query, mode, max_tokens, scope).await
            }
            .await
        }

        "ingest_file" => {
            async {
                let file_path = args["file_path"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("file_path is required"))?;
                let tags = coerce_str_list(&args["tags"]);
                let scope = agent_scope(args);
                let report =
                    crate::ingest::ingest_file(brain, std::path::Path::new(file_path), tags, scope)
                        .await?;
                Ok(serde_json::to_value(&report)?)
            }
            .await
        }

        "describe_image" => {
            async {
                let path = args["path"].as_str().filter(|p| !p.is_empty());
                let b64 = args["b64"].as_str().filter(|b| !b.is_empty());
                let prompt = args["prompt"].as_str();
                let media_type = args["media_type"].as_str();

                let image = match (path, b64) {
                    (Some(p), _) => {
                        let p_owned = p.to_string();
                        tokio::task::spawn_blocking(move || {
                            crate::vision::prepare_from_path(&p_owned)
                        })
                        .await??
                    }
                    (_, Some(b)) => crate::vision::prepare_from_b64(b, media_type)?,
                    (None, None) => {
                        return Err(anyhow::anyhow!(
                            "describe_image: `path` or `b64` is required"
                        ))
                    }
                };

                let cfg = crate::vision::VisionConfig::from_env();
                let caption = crate::vision::describe(&cfg, &image, prompt).await?;

                let memory_id = if args["remember"].as_bool().unwrap_or(false) {
                    let memory_type = parse_memory_type_opt(args)?.unwrap_or(MemoryType::Episodic);
                    let mut tags = coerce_str_list(&args["tags"]);
                    if !tags.iter().any(|t| t == "vision") {
                        tags.push("vision".to_string());
                    }
                    let scope = agent_scope(args);
                    let node = brain
                        .remember(
                            caption.text.clone(),
                            Some(memory_type),
                            Some(tags),
                            None,
                            scope,
                        )
                        .await?;
                    if let Ok(bytes) = image.decoded() {
                        let path_owned = path.map(|p| p.to_string());
                        if let Err(e) = brain.index_image(&node.id, bytes, path_owned).await {
                            tracing::warn!(
                                "describe_image: visual index failed (caption kept): {e}"
                            );
                        }
                    }
                    Some(node.id.0)
                } else {
                    None
                };

                Ok(json!({
                    "caption":   caption.text,
                    "backend":   caption.backend,
                    "model":     caption.model,
                    "source":    if path.is_some() { "path" } else { "b64" },
                    "memory_id": memory_id,
                }))
            }
            .await
        }

        "search_vision" => {
            async {
                let k = args["k"].as_u64().unwrap_or(5).clamp(1, 50) as usize;
                let scope = agent_scope(args);
                let query = args["query"].as_str().filter(|s| !s.trim().is_empty());
                let path = args["path"].as_str().filter(|s| !s.is_empty());
                let b64 = args["b64"].as_str().filter(|s| !s.is_empty());
                let media_type = args["media_type"].as_str();

                if mode == ExecMode::RelayReadOnly && (path.is_some() || b64.is_some()) {
                    anyhow::bail!(
                        "blast-radius firewall: read-only search_vision accepts text `query` only"
                    );
                }

                let vquery = if let Some(p) = path {
                    let p_owned = p.to_string();
                    let img = tokio::task::spawn_blocking(move || {
                        crate::vision::prepare_from_path(&p_owned)
                    })
                    .await??;
                    VisionQuery::Image(img.decoded()?)
                } else if let Some(b) = b64 {
                    VisionQuery::Image(crate::vision::prepare_from_b64(b, media_type)?.decoded()?)
                } else if let Some(q) = query {
                    VisionQuery::Text(q.to_string())
                } else {
                    return Err(anyhow::anyhow!(
                        "search_vision: provide `query` (text) or `path`/`b64` (an image)"
                    ));
                };

                let hits = brain.search_vision(vquery, k, scope).await?;
                let results: Vec<Value> = hits
                    .into_iter()
                    .map(|h| {
                        json!({
                            "memory_id":  h.memory.id.0,
                            "caption":    h.memory.content,
                            "score":      h.score,
                            "image_path": h.image_path,
                            "tags":       h.memory.tags,
                        })
                    })
                    .collect();
                let count = results.len();
                Ok(json!({ "results": results, "count": count }))
            }
            .await
        }

        _ => return None,
    };
    Some(res)
}
