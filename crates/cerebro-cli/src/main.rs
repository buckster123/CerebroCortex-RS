use std::sync::Arc;

use anyhow::Result;
use cerebro::{
    models::AssociativeLink,
    types::{AgentId, LinkType, MemoryId, MemoryType, VisibilityScope},
    CerebroCortex,
};
use chrono::Utc;
use clap::{Parser, Subcommand};
use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// CLI root
// ---------------------------------------------------------------------------

/// cerebro — CerebroCortex command-line interface
#[derive(Parser)]
#[command(name = "cerebro", version, about)]
struct Cli {
    /// Agent ID scope (empty = global)
    #[arg(long, global = true, env = "CEREBRO_AGENT")]
    agent: Option<String>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show system statistics
    Stats {
        #[arg(long)]
        json: bool,
    },
    /// Store a new memory
    Remember {
        content: String,
        #[arg(long, default_value = "semantic")]
        memory_type: String,
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        #[arg(long)]
        salience: Option<f64>,
        #[arg(long)]
        visibility: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Search memories
    Recall {
        query: String,
        #[arg(short = 'n', long, default_value = "10")]
        top: usize,
        #[arg(long)]
        json: bool,
    },
    /// Get a memory by ID
    Get {
        id: String,
        #[arg(long)]
        json: bool,
    },
    /// Soft-delete a memory (reversible from trash; use `cerebro purge <id>` for permanent deletion)
    Delete {
        id: String,
        /// Retained for backward CLI script compatibility; still soft-deletes (`H-14` / `R-01`).
        #[arg(long)]
        force: bool,
    },
    /// Permanently hard-delete a memory and its links/versions (`H-14` / `R-01`)
    Purge { id: String },
    /// Update a memory's content / tags / salience
    Update {
        id: String,
        #[arg(long)]
        content: Option<String>,
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        #[arg(long)]
        salience: Option<f64>,
        #[arg(long)]
        json: bool,
    },
    /// Create an associative link between two memories
    Associate {
        source_id: String,
        target_id: String,
        #[arg(long, default_value = "semantic")]
        link_type: String,
        #[arg(long, default_value_t = 0.5)]
        weight: f64,
    },
    /// Show memory health diagnostics
    Health {
        #[arg(long)]
        json: bool,
    },
    /// Backfill missing embedding vectors (memories stored before embeddings were enabled)
    Backfill {
        /// Max memories to process this run
        #[arg(long, default_value_t = 10_000)]
        limit: usize,
        /// Only report how many memories lack a vector
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        json: bool,
    },
    /// Create encoding links for memories that have none (stored before auto-link existed)
    Autolink {
        /// Max memories to process this run
        #[arg(long, default_value_t = 10_000)]
        limit: usize,
        /// Only report how many memories are link-less
        #[arg(long)]
        dry_run: bool,
        #[arg(long)]
        json: bool,
    },
    /// Show emotional state summary
    Emotions {
        #[arg(long)]
        json: bool,
    },
    /// Episode management
    Episode {
        #[command(subcommand)]
        cmd: EpisodeCmd,
    },
    /// Session note management
    Session {
        #[command(subcommand)]
        cmd: SessionCmd,
    },
    /// Agent registry
    Agents {
        #[command(subcommand)]
        cmd: AgentsCmd,
    },
    /// Intention / goal tracking
    Intention {
        #[command(subcommand)]
        cmd: IntentionCmd,
    },
    /// Memory graph operations
    Graph {
        #[command(subcommand)]
        cmd: GraphCmd,
    },
    /// Schema (abstract principle) management
    Schema {
        #[command(subcommand)]
        cmd: SchemaCmd,
    },
    /// Procedural memory management
    Procedure {
        #[command(subcommand)]
        cmd: ProcedureCmd,
    },
    /// Dream consolidation
    Dream {
        #[command(subcommand)]
        cmd: DreamCmd,
    },
    /// Run real-time sub-cortical robotics MPC daemon over `/dev/shm` SpinalShm (`D25`)
    SpinalMpc {
        #[arg(long, default_value = "bdx-blue-01")]
        node_id: String,
        #[arg(long, default_value = "/dev/shm/cerebro_spinal_bdx.shm")]
        shm: std::path::PathBuf,
        #[arg(long)]
        pulvinar: Option<std::path::PathBuf>,
        #[arg(long)]
        cerebellum: Option<std::path::PathBuf>,
        #[arg(long)]
        purkinje: Option<std::path::PathBuf>,
        #[arg(long)]
        mts_spinor: Option<std::path::PathBuf>,
        #[arg(long)]
        soma_bridge: Option<std::path::PathBuf>,
        #[arg(long)]
        goal: Option<String>,
        #[arg(long, default_value_t = 100)]
        hz: u32,
        #[arg(long, default_value_t = 2)]
        pulvinar_stride: usize,
        #[arg(long)]
        purkinje_think_ticks: Option<usize>,
        #[arg(long)]
        max_ticks: Option<usize>,
        #[arg(long, default_value_t = 2500)]
        idle_timeout_ms: u64,
        #[arg(long, default_value_t = 12)]
        btsp_lookback_ticks: usize,
        #[arg(long)]
        no_btsp_write: bool,
        #[arg(long)]
        summary_json: Option<std::path::PathBuf>,
    },
    /// Bake zero-drift `Cerebellum-MF` & `Purkinje-WM` `.safetensors` shards from raw MuJoCo episodes (`D25`)
    SpinalBakeShards {
        #[arg(long)]
        raw_shard: std::path::PathBuf,
        #[arg(long)]
        pulvinar: std::path::PathBuf,
        #[arg(long)]
        mts_spinor: Option<std::path::PathBuf>,
        #[arg(long)]
        soma_bridge: Option<std::path::PathBuf>,
        #[arg(long)]
        out_cerebellum: std::path::PathBuf,
        #[arg(long)]
        out_purkinje: std::path::PathBuf,
    },
}

// ---------------------------------------------------------------------------
// Subcommand enums
// ---------------------------------------------------------------------------

#[derive(Subcommand)]
enum EpisodeCmd {
    /// Start a new episode
    Start {
        title: String,
        #[arg(long)]
        json: bool,
    },
    /// Add a memory to an episode
    Step {
        episode_id: String,
        memory_id: String,
        #[arg(long, default_value = "memory")]
        role: String,
    },
    /// End an episode
    End {
        episode_id: String,
        #[arg(long)]
        summary: Option<String>,
    },
    /// List episodes
    List {
        #[arg(short = 'n', long, default_value = "20")]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Get episode details
    Get {
        episode_id: String,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum SessionCmd {
    /// Save a session note
    Save {
        summary: String,
        #[arg(long, default_value = "MEDIUM")]
        priority: String,
        #[arg(long, default_value = "general")]
        session_type: String,
        #[arg(long)]
        json: bool,
    },
    /// Recall recent session notes
    Recall {
        query: String,
        #[arg(short = 'n', long, default_value = "10")]
        top: usize,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum AgentsCmd {
    /// List registered agents
    List {
        #[arg(long)]
        json: bool,
    },
    /// Register a new agent
    Register {
        agent_id: String,
        display_name: String,
        #[arg(long, default_value = "🤖")]
        symbol: String,
        #[arg(long, default_value = "#888888")]
        color: String,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum IntentionCmd {
    /// Add an intention / goal
    Add {
        content: String,
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// List active intentions
    List {
        #[arg(long)]
        json: bool,
    },
    /// Mark an intention as resolved
    Resolve { id: String },
}

#[derive(Subcommand)]
enum GraphCmd {
    /// Find shortest path between two memories
    Path {
        source_id: String,
        target_id: String,
        #[arg(long)]
        json: bool,
    },
    /// Find common neighbors of two memories
    Common {
        id_a: String,
        id_b: String,
        #[arg(long)]
        json: bool,
    },
    /// List graph stats
    Stats {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum SchemaCmd {
    /// Create a new schema (abstract principle)
    Create {
        content: String,
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        #[arg(long, value_delimiter = ',')]
        sources: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// List schemas
    List {
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum ProcedureCmd {
    /// Add a procedural memory
    Add {
        content: String,
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// List procedures
    List {
        #[arg(long)]
        json: bool,
    },
    /// Record an outcome for a procedure
    Outcome { id: String, outcome: String },
}

#[derive(Subcommand)]
enum DreamCmd {
    /// Run a consolidation cycle
    Run {
        #[arg(long, default_value = "20")]
        max_llm_calls: usize,
        #[arg(long)]
        json: bool,
    },
    /// Show the last dream report
    Status {
        #[arg(long)]
        json: bool,
    },
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn scope(agent: Option<&str>) -> VisibilityScope {
    match agent.map(str::trim).filter(|a| !a.is_empty()) {
        Some(a) => VisibilityScope::for_agent(AgentId(a.to_string())),
        None => VisibilityScope::global(),
    }
}

fn out(v: &Value, as_json: bool) {
    if as_json {
        println!("{}", serde_json::to_string_pretty(v).unwrap_or_default());
    } else {
        match v {
            Value::String(s) => println!("{s}"),
            Value::Array(a) => a.iter().for_each(|x| out(x, false)),
            Value::Object(_) => {
                for (k, val) in v.as_object().unwrap() {
                    let display = match val {
                        Value::String(s) => s.clone(),
                        Value::Number(n) => n.to_string(),
                        Value::Bool(b) => b.to_string(),
                        Value::Null => "-".into(),
                        other => serde_json::to_string(other).unwrap_or_default(),
                    };
                    println!("  {k:<22} {display}");
                }
            }
            other => println!("{other}"),
        }
    }
}

fn parse_link_type(s: &str) -> Result<LinkType> {
    match s.trim().to_ascii_lowercase().as_str() {
        "semantic" => Ok(LinkType::Semantic),
        "causal" => Ok(LinkType::Causal),
        "temporal" => Ok(LinkType::Temporal),
        "supports" => Ok(LinkType::Supports),
        "contradicts" => Ok(LinkType::Contradicts),
        "affective" => Ok(LinkType::Affective),
        "contextual" => Ok(LinkType::Contextual),
        "derived_from" => Ok(LinkType::DerivedFrom),
        "part_of" => Ok(LinkType::PartOf),
        other => anyhow::bail!(
            "unknown link_type '{other}' (expected semantic|causal|temporal|supports|contradicts|affective|contextual|derived_from|part_of)"
        ),
    }
}

fn parse_memory_type(s: &str) -> Result<MemoryType> {
    match s.trim().to_ascii_lowercase().as_str() {
        "episodic" => Ok(MemoryType::Episodic),
        "semantic" => Ok(MemoryType::Semantic),
        "procedural" => Ok(MemoryType::Procedural),
        "affective" => Ok(MemoryType::Affective),
        "prospective" => Ok(MemoryType::Prospective),
        "schematic" => Ok(MemoryType::Schematic),
        other => anyhow::bail!(
            "unknown memory_type '{other}' (expected episodic|semantic|procedural|affective|prospective|schematic)"
        ),
    }
}

fn parse_visibility_opt(v: Option<&str>) -> Result<Option<cerebro::types::Visibility>> {
    use cerebro::types::Visibility;
    match v.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(None),
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "private" => Ok(Some(Visibility::Private)),
            "shared" => Ok(Some(Visibility::Shared)),
            "thread" => Ok(Some(Visibility::Thread)),
            other => anyhow::bail!("unknown visibility '{other}' (private|shared|thread)"),
        },
    }
}

fn format_agent_row(a: &Value) -> (String, String, String) {
    let id = a["id"]
        .as_str()
        .or_else(|| a["agent_id"].as_str())
        .unwrap_or("?")
        .to_string();
    let name = a["name"]
        .as_str()
        .or_else(|| a["display_name"].as_str())
        .unwrap_or("?")
        .to_string();
    let sym = a["metadata"]["symbol"]
        .as_str()
        .or_else(|| a["symbol"].as_str())
        .unwrap_or("")
        .to_string();
    (id, name, sym)
}

async fn cli_audit(
    brain: &Arc<CerebroCortex>,
    agent: Option<&str>,
    action: &str,
    memory_id: Option<&str>,
    details: Option<&str>,
) {
    if let Err(e) = brain
        .storage
        .read()
        .await
        .sqlite
        .log_audit_event(agent, action, memory_id, details)
        .await
    {
        tracing::warn!("cli audit write failed for {action}: {e}");
    }
}

// ---------------------------------------------------------------------------
// Main + Testable Executor
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let config = cerebro::config::Config::from_env()?;
    let brain = Arc::new(CerebroCortex::new(config).await?);
    execute_cli(cli, brain).await
}

async fn execute_cli(cli: Cli, brain: Arc<CerebroCortex>) -> Result<()> {
    let ag = cli
        .agent
        .as_deref()
        .map(str::trim)
        .filter(|a| !a.is_empty());

    match cli.command {
        Command::Stats { json } => {
            let v = brain.storage.read().await.sqlite.memory_stats().await?;
            out(&v, json);
        }

        Command::Backfill {
            limit,
            dry_run,
            json,
        } => {
            if dry_run {
                let missing = brain
                    .storage
                    .read()
                    .await
                    .sqlite
                    .list_missing_embeddings(limit)
                    .await?;
                out(
                    &json!({ "dry_run": true, "missing_embeddings": missing.len() }),
                    json,
                );
            } else {
                let (embedded, found) = brain.backfill_embeddings(limit).await?;
                out(
                    &json!({ "embedded": embedded, "missing_found": found }),
                    json,
                );
            }
        }

        Command::Autolink {
            limit,
            dry_run,
            json,
        } => {
            let linkless = brain
                .storage
                .read()
                .await
                .sqlite
                .list_linkless_memory_ids(limit)
                .await?;
            if dry_run {
                out(
                    &json!({ "dry_run": true, "linkless_memories": linkless.len() }),
                    json,
                );
            } else {
                let found = linkless.len();
                let mut processed = 0usize;
                let mut links_created = 0usize;
                for id in linkless {
                    let node = brain
                        .storage
                        .read()
                        .await
                        .sqlite
                        .get_memory(&id, &VisibilityScope::global())
                        .await?;
                    if let Some(node) = node {
                        links_created += brain.auto_link(&node).await?;
                        processed += 1;
                    }
                }
                out(
                    &json!({
                        "linkless_found": found,
                        "processed": processed,
                        "links_created": links_created,
                    }),
                    json,
                );
            }
        }

        Command::Remember {
            content,
            memory_type,
            tags,
            salience,
            visibility,
            json,
        } => {
            let mt = Some(parse_memory_type(&memory_type)?);
            let vis = parse_visibility_opt(visibility.as_deref())?;
            let t = if tags.is_empty() { None } else { Some(tags) };
            let s = salience.map(|f| f as f32);
            let node = brain
                .remember_with_visibility(content, mt, t, s, scope(ag), vis)
                .await?;
            let details = if node.visibility == cerebro::types::Visibility::Private {
                Some("[private]")
            } else {
                None
            };
            cli_audit(&brain, ag, "remember", Some(&node.id.0), details).await;
            if json {
                out(&serde_json::to_value(&node)?, true);
            } else {
                println!("stored  {}", node.id.0);
                println!("type    {:?}", node.memory_type);
                println!("salience {:.3}", node.salience);
            }
        }

        Command::Recall { query, top, json } => {
            let results = brain.recall(&query, top, scope(ag)).await?;
            if json {
                let arr: Vec<Value> = results
                    .iter()
                    .map(|(n, s)| json!({ "score": s, "memory": n }))
                    .collect();
                out(&Value::Array(arr), true);
            } else if results.is_empty() {
                eprintln!("no results");
            } else {
                for (node, score) in &results {
                    println!("[{score:.3}] {} — {}", node.id.0, node.content);
                }
            }
        }

        Command::Get { id, json } => {
            let mid = MemoryId(id.clone());
            let node = brain
                .storage
                .read()
                .await
                .sqlite
                .get_memory(&mid, &scope(ag))
                .await?
                .ok_or_else(|| anyhow::anyhow!("not found: {id}"))?;
            out(&serde_json::to_value(&node)?, json);
        }

        Command::Delete { id, force } => {
            if force {
                eprintln!(
                    "note: `cerebro delete --force` performs a reversible soft-delete; \
                     use `cerebro purge {id}` for permanent deletion"
                );
            }
            let mid = MemoryId(id.clone());
            let ok = brain
                .storage
                .write()
                .await
                .delete_memory(&mid, &scope(ag))
                .await?;
            if !ok {
                anyhow::bail!("not found (or not owned by caller): {id}");
            }
            cli_audit(&brain, ag, "delete_memory", Some(&id), None).await;
            println!("deleted {id}");
        }

        Command::Purge { id } => {
            let mid = MemoryId(id.clone());
            let ok = brain
                .storage
                .write()
                .await
                .purge_memory(&mid, &scope(ag))
                .await?;
            if !ok {
                anyhow::bail!("not found (or not owned by caller): {id}");
            }
            cli_audit(&brain, ag, "purge_memory", Some(&id), None).await;
            println!("purged {id}");
        }

        Command::Update {
            id,
            content,
            tags,
            salience,
            json,
        } => {
            let mid = MemoryId(id.clone());
            let sc = scope(ag);
            let content_changed = content.is_some();
            let node = {
                let storage = brain.storage.read().await;
                let mut node = storage
                    .sqlite
                    .get_memory(&mid, &sc)
                    .await?
                    .ok_or_else(|| anyhow::anyhow!("not found: {id}"))?;
                if !sc.can_write(node.agent_id.as_ref()) {
                    anyhow::bail!("update_memory refused: {id} is not owned by caller");
                }
                if let Some(c) = content {
                    let trimmed_len = c.trim().len();
                    if !(10..=65_536).contains(&trimmed_len) {
                        anyhow::bail!("content must be between 10 bytes and 64 KiB");
                    }
                    node.content = c;
                }
                if !tags.is_empty() {
                    node.tags = tags;
                }
                if let Some(s) = salience {
                    let sf = s as f32;
                    if !sf.is_finite() || !(0.0..=1.0).contains(&sf) {
                        anyhow::bail!("salience must be in [0.0, 1.0]");
                    }
                    node.salience = sf;
                }
                storage.sqlite.update_memory_noted(&node, ag, None).await?;
                node
            };
            if content_changed {
                brain
                    .storage
                    .read()
                    .await
                    .vector
                    .embed_and_store(&node.id, &node.content)
                    .await?;
            }
            cli_audit(&brain, ag, "update_memory", Some(&id), None).await;
            if json {
                out(&serde_json::to_value(&node)?, true);
            } else {
                println!("updated {id}");
            }
        }

        Command::Associate {
            source_id,
            target_id,
            link_type,
            weight,
        } => {
            let src = MemoryId(source_id.clone());
            let tgt = MemoryId(target_id.clone());
            let sc = scope(ag);
            {
                let storage = brain.storage.read().await;
                storage
                    .sqlite
                    .get_memory(&src, &sc)
                    .await?
                    .ok_or_else(|| anyhow::anyhow!("source memory not found: {source_id}"))?;
                storage
                    .sqlite
                    .get_memory(&tgt, &sc)
                    .await?
                    .ok_or_else(|| anyhow::anyhow!("target memory not found: {target_id}"))?;
            }
            let link = AssociativeLink {
                source_id: src.clone(),
                target_id: tgt.clone(),
                link_type: parse_link_type(&link_type)?,
                weight: (weight as f32).clamp(0.0, 1.0),
                created_at: Utc::now(),
                last_traversed: None,
                traversal_count: 0,
            };
            brain.associate(src, tgt, link).await?;
            cli_audit(
                &brain,
                ag,
                "associate",
                Some(&source_id),
                Some(&format!("-> {target_id}")),
            )
            .await;
            println!("linked {} → {}", source_id, target_id);
        }

        Command::Health { json } => {
            let v = brain
                .storage
                .read()
                .await
                .sqlite
                .memory_health(&scope(ag))
                .await?;
            out(&v, json);
        }

        Command::Emotions { json } => {
            let v = brain
                .storage
                .read()
                .await
                .sqlite
                .emotional_summary(&scope(ag))
                .await?;
            out(&v, json);
        }

        Command::Episode { cmd } => match cmd {
            EpisodeCmd::Start { title, json } => {
                let ep_id = format!("ep_{}", uuid::Uuid::new_v4().simple());
                brain
                    .storage
                    .read()
                    .await
                    .sqlite
                    .create_episode(&ep_id, Some(&title), ag, None)
                    .await?;
                cli_audit(&brain, ag, "episode_start", Some(&ep_id), Some(&title)).await;
                if json {
                    out(&json!({ "id": ep_id, "title": title }), true);
                } else {
                    println!("episode {ep_id}");
                }
            }
            EpisodeCmd::Step {
                episode_id,
                memory_id,
                role,
            } => {
                let idx = brain
                    .storage
                    .read()
                    .await
                    .sqlite
                    .add_episode_step(&episode_id, None, &role, Some(&memory_id))
                    .await?;
                cli_audit(
                    &brain,
                    ag,
                    "episode_add_step",
                    Some(&memory_id),
                    Some(&episode_id),
                )
                .await;
                println!("step {idx} added to {episode_id}");
            }
            EpisodeCmd::End {
                episode_id,
                summary,
            } => {
                let ok = brain
                    .storage
                    .read()
                    .await
                    .sqlite
                    .end_episode(&episode_id, summary.as_deref())
                    .await?;
                if !ok {
                    anyhow::bail!("not found: {episode_id}");
                }
                cli_audit(&brain, ag, "episode_end", Some(&episode_id), None).await;
                println!("ended {episode_id}");
            }
            EpisodeCmd::List { limit, json } => {
                let eps = brain
                    .storage
                    .read()
                    .await
                    .sqlite
                    .list_episodes(ag, limit)
                    .await?;
                if json {
                    out(&Value::Array(eps), true);
                } else {
                    for ep in &eps {
                        let id = ep["id"].as_str().unwrap_or("?");
                        let title = ep["title"].as_str().unwrap_or("?");
                        println!("  {id}  {title}");
                    }
                }
            }
            EpisodeCmd::Get { episode_id, json } => {
                let ep = brain
                    .storage
                    .read()
                    .await
                    .sqlite
                    .get_episode_raw(&episode_id)
                    .await?
                    .ok_or_else(|| anyhow::anyhow!("not found: {episode_id}"))?;
                out(&ep, json);
            }
        },

        Command::Session { cmd } => match cmd {
            SessionCmd::Save {
                summary,
                priority,
                session_type,
                json,
            } => {
                let canon_priority = priority.trim().to_uppercase();
                let mut tags = vec![
                    "session_note".to_string(),
                    format!("priority:{canon_priority}"),
                    format!("session_type:{session_type}"),
                ];
                if let Some(a) = ag {
                    tags.push(format!("agent:{a}"));
                }
                let node = brain
                    .remember(
                        summary,
                        Some(MemoryType::Episodic),
                        Some(tags),
                        Some(0.8),
                        scope(ag),
                    )
                    .await?;
                cli_audit(
                    &brain,
                    ag,
                    "session_save",
                    Some(&node.id.0),
                    Some(&canon_priority),
                )
                .await;
                if json {
                    out(&serde_json::to_value(&node)?, true);
                } else {
                    println!("session note {}", node.id.0);
                }
            }
            SessionCmd::Recall { query, top, json } => {
                let results = brain
                    .recall_readonly(&query, top.saturating_mul(5).min(200), scope(ag))
                    .await?;
                let mut filtered: Vec<_> = results
                    .into_iter()
                    .filter(|(n, _, _)| n.tags.iter().any(|t| t == "session_note"))
                    .take(top)
                    .map(|(n, s, _)| (n, s))
                    .collect();
                if !filtered.is_empty() {
                    let mut refs: Vec<&mut cerebro::models::MemoryNode> =
                        filtered.iter_mut().map(|(n, _)| n).collect();
                    brain.reinforce_nodes_mut(&mut refs).await?;
                }
                if json {
                    let arr: Vec<Value> = filtered
                        .iter()
                        .map(|(n, s)| json!({ "score": s, "memory": n }))
                        .collect();
                    out(&Value::Array(arr), true);
                } else {
                    for (node, score) in &filtered {
                        println!("[{score:.3}] {} — {}", node.id.0, node.content);
                    }
                }
            }
        },

        Command::Agents { cmd } => match cmd {
            AgentsCmd::List { json } => {
                let agents = brain.storage.read().await.sqlite.list_agents().await?;
                if json {
                    out(&Value::Array(agents), true);
                } else {
                    for a in &agents {
                        let (id, name, sym) = format_agent_row(a);
                        println!("  {sym} {id:<20} {name}");
                    }
                }
            }
            AgentsCmd::Register {
                agent_id,
                display_name,
                symbol,
                color,
                json,
            } => {
                let metadata = serde_json::json!({ "symbol": symbol, "color": color });
                brain
                    .storage
                    .read()
                    .await
                    .sqlite
                    .register_agent(&agent_id, &display_name, None, &metadata)
                    .await?;
                cli_audit(
                    &brain,
                    Some(&agent_id),
                    "register_agent",
                    None,
                    Some(&display_name),
                )
                .await;
                if json {
                    out(
                        &serde_json::json!({ "agent_id": agent_id, "display_name": display_name }),
                        true,
                    );
                } else {
                    println!("registered {agent_id}");
                }
            }
        },

        Command::Intention { cmd } => match cmd {
            IntentionCmd::Add {
                content,
                tags,
                json,
            } => {
                let node = brain
                    .prefrontal
                    .store_intention(&brain, content, tags, 0.7, scope(ag))
                    .await?;
                cli_audit(&brain, ag, "store_intention", Some(&node.id.0), None).await;
                if json {
                    out(&serde_json::to_value(&node)?, true);
                } else {
                    println!("intention {}", node.id.0);
                }
            }
            IntentionCmd::List { json } => {
                let active = brain
                    .prefrontal
                    .list_intentions(&brain, 0.0, 100, &scope(ag))
                    .await?;
                if json {
                    let arr: Vec<Value> = active
                        .iter()
                        .map(|n| serde_json::to_value(n).unwrap_or_default())
                        .collect();
                    out(&Value::Array(arr), true);
                } else {
                    for n in &active {
                        println!("  {} — {}", n.id.0, n.content);
                    }
                }
            }
            IntentionCmd::Resolve { id } => {
                brain
                    .prefrontal
                    .resolve_intention(&brain, &id, &scope(ag))
                    .await?;
                cli_audit(&brain, ag, "resolve_intention", Some(&id), None).await;
                println!("resolved {id}");
            }
        },

        Command::Graph { cmd } => match cmd {
            GraphCmd::Path {
                source_id,
                target_id,
                json,
            } => {
                brain.refresh_graph_if_stale().await?;
                let sc = scope(ag);
                let storage = brain.storage.read().await;
                let path = brain.association.find_path(
                    &storage.graph,
                    &MemoryId(source_id.clone()),
                    &MemoryId(target_id.clone()),
                );
                let ids: Vec<Value> = match path {
                    None => Vec::new(),
                    Some(ref p) => {
                        let vis = storage.sqlite.get_memories_by_ids(p, &sc).await?;
                        if vis.len() == p.len() {
                            p.iter().map(|id| serde_json::json!(id.0)).collect()
                        } else {
                            Vec::new()
                        }
                    }
                };
                if json {
                    out(&Value::Array(ids), true);
                } else if ids.is_empty() {
                    println!("no path found");
                } else {
                    println!(
                        "{}",
                        ids.iter()
                            .map(|v| v.as_str().unwrap_or("?"))
                            .collect::<Vec<_>>()
                            .join(" → ")
                    );
                }
            }
            GraphCmd::Common { id_a, id_b, json } => {
                brain.refresh_graph_if_stale().await?;
                let sc = scope(ag);
                let storage = brain.storage.read().await;
                let common = brain.association.get_common_neighbors(
                    &storage.graph,
                    &MemoryId(id_a),
                    &MemoryId(id_b),
                );
                let vis = storage.sqlite.get_memories_by_ids(&common, &sc).await?;
                let ids: Vec<Value> = vis.into_iter().map(|n| serde_json::json!(n.id.0)).collect();
                if json {
                    out(&Value::Array(ids), true);
                } else if ids.is_empty() {
                    println!("no common neighbors");
                } else {
                    for id in &ids {
                        println!("  {}", id.as_str().unwrap_or("?"));
                    }
                }
            }
            GraphCmd::Stats { json } => {
                let storage = brain.storage.read().await;
                let links = storage.sqlite.list_all_links().await?;
                let ids = storage.sqlite.list_all_memory_ids().await?;
                let v = json!({ "nodes": ids.len(), "edges": links.len() });
                out(&v, json);
            }
        },

        Command::Schema { cmd } => match cmd {
            SchemaCmd::Create {
                content,
                tags,
                sources,
                json,
            } => {
                let node = brain
                    .neocortex
                    .create_schema(&brain, content, sources, tags, 0.7, scope(ag))
                    .await?;
                cli_audit(&brain, ag, "create_schema", Some(&node.id.0), None).await;
                if json {
                    out(&serde_json::to_value(&node)?, true);
                } else {
                    println!("schema {}", node.id.0);
                }
            }
            SchemaCmd::List { json } => {
                let nodes = brain
                    .neocortex
                    .list_schemas(&brain, 100, &scope(ag))
                    .await?;
                if json {
                    let arr: Vec<Value> = nodes
                        .iter()
                        .map(|n| serde_json::to_value(n).unwrap_or_default())
                        .collect();
                    out(&Value::Array(arr), true);
                } else {
                    for n in &nodes {
                        println!("  {} — {}", n.id.0, n.content);
                    }
                }
            }
        },

        Command::Procedure { cmd } => match cmd {
            ProcedureCmd::Add {
                content,
                tags,
                json,
            } => {
                let node = brain
                    .cerebellum
                    .store_procedure(&brain, content, tags, 0.8, vec![], scope(ag))
                    .await?;
                cli_audit(&brain, ag, "store_procedure", Some(&node.id.0), None).await;
                if json {
                    out(&serde_json::to_value(&node)?, true);
                } else {
                    println!("procedure {}", node.id.0);
                }
            }
            ProcedureCmd::List { json } => {
                let nodes = brain
                    .cerebellum
                    .list_procedures(&brain, 0.0, 100, &scope(ag))
                    .await?;
                if json {
                    let arr: Vec<Value> = nodes
                        .iter()
                        .map(|n| serde_json::to_value(n).unwrap_or_default())
                        .collect();
                    out(&Value::Array(arr), true);
                } else {
                    for n in &nodes {
                        println!("  {} — {}", n.id.0, n.content);
                    }
                }
            }
            ProcedureCmd::Outcome { id, outcome } => {
                let success = match outcome.trim().to_ascii_lowercase().as_str() {
                    "success" | "ok" | "pass" | "true" | "1" | "yes" => true,
                    "failure" | "fail" | "error" | "false" | "0" | "no" => false,
                    other => anyhow::bail!(
                        "unknown outcome '{other}' (expected success|failure or true|false)"
                    ),
                };
                let report = brain
                    .cerebellum
                    .record_outcome(&brain, &id, success, &scope(ag))
                    .await?;
                cli_audit(
                    &brain,
                    ag,
                    "record_procedure_outcome",
                    Some(&id),
                    Some(if success { "success" } else { "failure" }),
                )
                .await;
                println!(
                    "outcome recorded for {} (success={}, salience={:.2}, outcomes={})",
                    report.procedure_id, report.success, report.new_salience, report.outcomes
                );
            }
        },

        Command::Dream { cmd } => match cmd {
            DreamCmd::Run {
                max_llm_calls,
                json,
            } => {
                let report = brain
                    .dream
                    .run_cycle(scope(ag), Arc::clone(&brain), max_llm_calls)
                    .await?;
                cli_audit(
                    &brain,
                    ag,
                    "dream_run",
                    None,
                    Some(&format!(
                        "{} phases, success={}",
                        report.phases.len(),
                        report.success
                    )),
                )
                .await;
                let v = serde_json::to_value(&report)?;
                if json {
                    out(&v, true);
                } else {
                    println!("dream cycle complete");
                    println!("  phases     {}", report.phases.len());
                    println!("  llm_calls  {}", report.total_llm_calls);
                    println!("  duration   {:.2}s", report.total_duration_secs);
                    println!("  success    {}", report.success);
                }
            }
            DreamCmd::Status { json } => {
                let v = brain
                    .storage
                    .read()
                    .await
                    .sqlite
                    .get_last_dream_report()
                    .await?
                    .unwrap_or(json!({ "status": "no_cycles_run" }));
                out(&v, json);
            }
        },

        Command::SpinalMpc {
            node_id,
            shm,
            pulvinar,
            cerebellum,
            purkinje,
            mts_spinor,
            soma_bridge,
            goal,
            hz,
            pulvinar_stride,
            purkinje_think_ticks,
            max_ticks,
            idle_timeout_ms,
            btsp_lookback_ticks,
            no_btsp_write,
            summary_json,
        } => {
            let cfg = cerebro::robotics::SpinalMpcConfig {
                node_id,
                shm_path: shm,
                pulvinar_path: pulvinar,
                cerebellum_path: cerebellum,
                purkinje_path: purkinje,
                mts_spinor_path: mts_spinor,
                soma_bridge_path: soma_bridge,
                goal_text: goal,
                target_hz: hz,
                pulvinar_stride,
                purkinje_think_ticks,
                max_ticks,
                idle_timeout_ms,
                btsp_eligibility_lookback_ticks: btsp_lookback_ticks,
                enable_btsp_wal_write: !no_btsp_write,
            };
            let rep = cerebro::robotics::run_spinal_mpc_loop(&brain, &cfg).await?;
            let val = serde_json::to_value(&rep)?;
            if let Some(p) = summary_json {
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(&p, serde_json::to_string_pretty(&val)?)?;
            }
            out(&val, true);
        }

        Command::SpinalBakeShards {
            raw_shard,
            pulvinar,
            mts_spinor,
            soma_bridge,
            out_cerebellum,
            out_purkinje,
        } => {
            let val = cerebro::robotics::bake_robotics_organ_shards(
                &brain,
                &raw_shard,
                &pulvinar,
                mts_spinor.as_deref(),
                soma_bridge.as_deref(),
                &out_cerebellum,
                &out_purkinje,
            )
            .await?;
            out(&val, true);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    async fn make_brain() -> (Arc<CerebroCortex>, TempDir) {
        let dir = TempDir::new().unwrap();
        let brain = Arc::new(
            CerebroCortex::new(cerebro::config::Config {
                db_path: dir.path().join("cli_test.db"),
                anthropic_key: None,
                embed_model: "".into(),
            })
            .await
            .unwrap(),
        );
        (brain, dir)
    }

    #[tokio::test]
    async fn delete_force_stays_soft_delete_and_purge_hard_deletes() {
        let (brain, _dir) = make_brain().await;
        let node = brain
            .remember(
                "reversible CLI delete contract check",
                Some(MemoryType::Semantic),
                None,
                None,
                scope(Some("FORGE")),
            )
            .await
            .unwrap();

        // H-14 / R-01: `delete --force` must soft-delete (leaving row restorable in trash).
        let del_cli = Cli::try_parse_from([
            "cerebro", "--agent", "FORGE", "delete", "--force", &node.id.0,
        ])
        .unwrap();
        execute_cli(del_cli, Arc::clone(&brain)).await.unwrap();

        let trash = brain
            .storage
            .read()
            .await
            .sqlite
            .list_deleted_memories(&scope(Some("FORGE")), 10)
            .await
            .unwrap();
        assert_eq!(trash.len(), 1, "delete --force must leave memory in trash");

        // `cerebro purge <id>` permanently removes it.
        let purge_cli =
            Cli::try_parse_from(["cerebro", "--agent", "FORGE", "purge", &node.id.0]).unwrap();
        execute_cli(purge_cli, Arc::clone(&brain)).await.unwrap();
        let trash_after = brain
            .storage
            .read()
            .await
            .sqlite
            .list_deleted_memories(&scope(Some("FORGE")), 10)
            .await
            .unwrap();
        assert!(trash_after.is_empty(), "purge must permanently delete row");
    }

    #[tokio::test]
    async fn session_save_uppercases_priority_and_update_enforces_ownership() {
        let (brain, _dir) = make_brain().await;

        let save_cli = Cli::try_parse_from([
            "cerebro",
            "--agent",
            "FORGE",
            "session",
            "save",
            "Finished S2c CLI test coverage",
            "--priority",
            "high",
        ])
        .unwrap();
        execute_cli(save_cli, Arc::clone(&brain)).await.unwrap();

        let notes = brain
            .storage
            .read()
            .await
            .sqlite
            .list_memories_scoped(
                &scope(Some("FORGE")),
                &cerebro::storage::ListFilter {
                    limit: 10,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(notes.len(), 1);
        assert!(
            notes[0].tags.iter().any(|t| t == "priority:HIGH"),
            "CLI session save must canonicalize priority to uppercase"
        );

        // Foreign agent cannot overwrite FORGE's memory via CLI `update`.
        let hijack = Cli::try_parse_from([
            "cerebro",
            "--agent",
            "BOB",
            "update",
            &notes[0].id.0,
            "--content",
            "bob attempted overwrite of forge note",
        ])
        .unwrap();
        assert!(execute_cli(hijack, Arc::clone(&brain)).await.is_err());

        // Owner update creates version snapshot and updates content.
        let owner_upd = Cli::try_parse_from([
            "cerebro",
            "--agent",
            "FORGE",
            "update",
            &notes[0].id.0,
            "--content",
            "Finished S2c CLI test coverage and verified version snapshot",
        ])
        .unwrap();
        execute_cli(owner_upd, Arc::clone(&brain)).await.unwrap();
        let versions = brain
            .storage
            .read()
            .await
            .sqlite
            .get_memory_versions_raw(&notes[0].id.0, 5)
            .await
            .unwrap();
        assert_eq!(versions.len(), 1);
    }

    #[tokio::test]
    async fn agents_register_and_format_row_reads_sqlite_keys() {
        let (brain, _dir) = make_brain().await;
        let reg = Cli::try_parse_from([
            "cerebro",
            "agents",
            "register",
            "FORGE",
            "Cerebro Substrate Agent",
            "--symbol",
            "⚒",
        ])
        .unwrap();
        execute_cli(reg, Arc::clone(&brain)).await.unwrap();

        let agents = brain
            .storage
            .read()
            .await
            .sqlite
            .list_agents()
            .await
            .unwrap();
        assert_eq!(agents.len(), 1);
        let (id, name, sym) = format_agent_row(&agents[0]);
        assert_eq!(id, "FORGE");
        assert_eq!(name, "Cerebro Substrate Agent");
        assert_eq!(sym, "⚒");
    }
}
