use std::{collections::HashMap, sync::Arc};

use anyhow::Result;
use chrono::Utc;
use petgraph::graph::NodeIndex;
use tokio::sync::RwLock;

use crate::{
    activation::spread_events,
    config::Config,
    engines::{
        AffectEngine, DreamEngine, EpisodicEngine, ExecutiveEngine, GatingEngine, LinkEngine,
        ProceduralEngine, SchemaEngine, SemanticEngine,
    },
    models::{AssociativeLink, MemoryNode},
    storage::StorageCoordinator,
    types::{MemoryId, MemoryType, Visibility, VisibilityScope},
};

/// The observable anatomy of one recall — what the Thought lens animates
/// (Lucida U2). Seeds are hop 0 (vector/FTS similarity); events are every
/// contributing spread walk in firing order (raw amounts, an edge may
/// repeat); `activated` is the post-spread normalized activation per touched
/// memory. Ids serialize as plain strings.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct RecallTrace {
    pub seeds: Vec<(MemoryId, f32)>,
    /// Additive sibling list of Micro-JEPA Channel B phantom-hop seeds (`J-S5`:
    /// keeps `seeds` and `activated` strictly 2-tuples for `ui-slint` compatibility).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub jepa_seeds: Vec<(MemoryId, f32)>,
    /// Additive sibling list of Layer-5 apical-basal coincidence burst multipliers
    /// (`g_l5 > 1.05`) applied to returned top-k memories (`L1`, `J-S5`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub apical_bursts: Vec<(MemoryId, f32)>,
    /// Additive active-subgraph directed simplicial & mod-2 homology summary (`T2`, `D17`, `J-S5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology: Option<crate::topology::ActiveTopologySummary>,
    pub events: Vec<RecallTraceEvent>,
    pub activated: Vec<(MemoryId, f32)>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct RecallTraceEvent {
    pub hop: u8,
    pub source: MemoryId,
    pub target: MemoryId,
    pub amount: f32,
}

/// What to search the visual memory with (search_vision).
pub enum VisionQuery {
    /// A text description → CLIP text tower → ranks images by visual content.
    Text(String),
    /// Raw image bytes → CLIP image tower → finds visually-similar images.
    Image(Vec<u8>),
}

/// One search_vision result: the caption memory, its CLIP similarity, and the
/// source image path (present when CLIP-indexed; None on the caption/FTS fallback).
pub struct VisionHit {
    pub memory: MemoryNode,
    pub score: f32,
    pub image_path: Option<String>,
}

/// CerebroCortex — top-level coordinator.
/// Owns all 9 engines + the storage coordinator.
/// This is what `cerebro-mcp` and `cerebro-api` construct and share via Arc.
pub struct CerebroCortex {
    pub storage: Arc<RwLock<StorageCoordinator>>,
    /// Whether CLIP visual embedding is active (tier-gated on text-embeddings, env
    /// `CEREBRO_VISION_EMBED` override). Off → search_vision uses caption/FTS recall.
    pub vision_embed: bool,
    /// Micro-JEPA runtime configuration (`RFC-JEPA-04` §3).
    pub jepa_config: crate::config::JepaConfig,
    /// Layer-5 pyramidal cortical integration configuration (`L0..L4`, `D16`).
    pub l5_config: crate::config::L5Config,
    /// Directed simplicial & cavity topology configuration (`T0..T3`, `D17`).
    pub topo_config: crate::config::TopoConfig,
    /// Opt-in Spinor-Cybernetics & `Striatum-TRM` runtime configuration (`SP1..SP5`, `D21`).
    pub spinor_config: crate::config::SpinorConfig,
    /// Adaptive hardware brain tier (`nano | edge | workstation | foundry`, `P2`, `D19`).
    pub brain_tier: crate::config::BrainTier,
    /// Lock-free Micro-JEPA model snapshot (`PF-07` — nanosecond `Arc::clone`, never held across `.await`).
    pub jepa: std::sync::RwLock<Arc<crate::jepa::JepaRegistry>>,
    /// Per-agent $W=4$ working trajectory ring buffer for predictive-coding surprise & lookahead (`J3`, `J-M5`).
    pub trajectory: std::sync::Mutex<crate::jepa::TrajectoryBuffer>,
    /// Multi-agent-isolated SLM relay session & `PendingGuardedPlan` register store (`B0`, `D20`).
    pub relay_sessions: crate::relay::RelaySessionStore,
    /// Lazy / test-injectable onboard `Wernicke-1.5M` (+ `B2` `Broca-32M`) handle (`B1`, `D20`).
    pub language_center: crate::relay::LanguageCenterHandle,
    /// Lock-free multi-rate nervous bus, L2 `Q8_0` `HotHazardSlab` & `/dev/shm` bridge (`K3`, `D23`).
    pub spinal: Arc<crate::spinal::SpinalBus>,
    // Engines
    pub thalamus: GatingEngine,
    pub amygdala: AffectEngine,
    pub temporal: SemanticEngine,
    pub hippocampus: EpisodicEngine,
    pub association: LinkEngine,
    pub cerebellum: ProceduralEngine,
    pub prefrontal: ExecutiveEngine,
    pub neocortex: SchemaEngine,
    pub dream: DreamEngine,
}

impl CerebroCortex {
    pub async fn new(config: Config) -> Result<Self> {
        let jepa_config = crate::config::JepaConfig::from_env(&config.embed_model);
        let l5_config = crate::config::L5Config::from_env(&config.embed_model);
        let topo_config = crate::config::TopoConfig::from_env();
        Self::new_with_jepa_l5_and_topo(config, jepa_config, l5_config, topo_config).await
    }

    pub async fn new_with_jepa(
        config: Config,
        jepa_config: crate::config::JepaConfig,
    ) -> Result<Self> {
        let l5_config = crate::config::L5Config {
            enabled: jepa_config.enabled,
            ..crate::config::L5Config::default()
        };
        Self::new_with_jepa_l5_and_topo(
            config,
            jepa_config,
            l5_config,
            crate::config::TopoConfig::default(),
        )
        .await
    }

    pub async fn new_with_jepa_and_l5(
        config: Config,
        jepa_config: crate::config::JepaConfig,
        l5_config: crate::config::L5Config,
    ) -> Result<Self> {
        Self::new_with_jepa_l5_and_topo(
            config,
            jepa_config,
            l5_config,
            crate::config::TopoConfig::default(),
        )
        .await
    }

    pub async fn new_with_jepa_l5_and_topo(
        config: Config,
        jepa_config: crate::config::JepaConfig,
        l5_config: crate::config::L5Config,
        topo_config: crate::config::TopoConfig,
    ) -> Result<Self> {
        let vision_embed = vision_embed_enabled(&config);
        let brain_tier = crate::config::BrainTier::from_env(&config.embed_model);
        let spinor_config = crate::config::SpinorConfig::from_env(&config.embed_model);
        let storage = StorageCoordinator::new(&config).await?;
        let initial_jepa = load_jepa_registry_from_sqlite(&storage.sqlite, &jepa_config).await;
        let spinal = crate::spinal::SpinalBus::new(&storage.sqlite, &config.embed_model).await?;
        let storage = Arc::new(RwLock::new(storage));
        spinal.spawn_background_drainer(&storage);
        Ok(Self {
            storage,
            vision_embed,
            jepa_config,
            l5_config,
            topo_config,
            spinor_config,
            brain_tier,
            jepa: std::sync::RwLock::new(Arc::new(initial_jepa)),
            trajectory: std::sync::Mutex::new(crate::jepa::TrajectoryBuffer::new()),
            relay_sessions: crate::relay::RelaySessionStore::new(),
            language_center: crate::relay::LanguageCenterHandle::for_tier(brain_tier),
            spinal,
            thalamus: GatingEngine::new(),
            amygdala: AffectEngine::new(),
            temporal: SemanticEngine::new(),
            hippocampus: EpisodicEngine::new(),
            association: LinkEngine::new(),
            cerebellum: ProceduralEngine::new(),
            prefrontal: ExecutiveEngine::new(),
            neocortex: SchemaEngine::new(),
            dream: DreamEngine::from_env_with_anthropic(config.anthropic_key),
        })
    }

    /// Nanosecond lock-free clone of the current Micro-JEPA registry (`PF-07`).
    pub fn jepa_snapshot(&self) -> Arc<crate::jepa::JepaRegistry> {
        self.jepa.read().expect("jepa registry poisoned").clone()
    }

    /// Builder override for `SpinorConfig` (`D21` integration tests & runtime benchmarking).
    pub fn with_spinor_config(mut self, spinor_config: crate::config::SpinorConfig) -> Self {
        self.spinor_config = spinor_config;
        self
    }

    /// Resolve the `384d` Platonic hub cone mean (`StiefelBridge.mean_out` when calibrated, `MSG-002` §B.1).
    pub fn calibrated_hub_cone_mean_384(&self) -> Option<Vec<f32>> {
        let snap = self.jepa_snapshot();
        for st in [&snap.soma_bridge, &snap.audio_bridge]
            .into_iter()
            .flatten()
        {
            if st.bridge.is_centered() && st.bridge.mean_out.len() >= crate::config::EMBEDDING_DIM {
                return Some(st.bridge.mean_out[..crate::config::EMBEDDING_DIM].to_vec());
            }
        }
        None
    }

    /// Bundle an episode's ordered step embeddings with split-subspace $SO(4)$ temporal precession
    /// (`CHARTER.md` `D21`, `Slice SP2`) and persist `precession_vec_b64` in `episodes.metadata`.
    pub async fn bundle_and_persist_episode_precession(
        &self,
        episode_id: &str,
        scope: &VisibilityScope,
    ) -> Result<Option<Vec<f32>>> {
        use base64::Engine as _;

        let storage = self.storage.read().await;
        let Some(ep) = storage.sqlite.get_episode_raw(episode_id).await? else {
            return Ok(None);
        };

        let mut ordered_ids: Vec<MemoryId> = ep
            .get("steps")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|s| s.get("memory_id").and_then(|m| m.as_str()))
                    .filter(|s| !s.is_empty())
                    .map(|s| MemoryId(s.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        if ordered_ids.is_empty() {
            if let Some(arr) = ep.get("memory_ids").and_then(|v| v.as_array()) {
                ordered_ids = arr
                    .iter()
                    .filter_map(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(|s| MemoryId(s.to_string()))
                    .collect();
            }
        }
        if ordered_ids.is_empty() {
            return Ok(None);
        }

        let mut unique_ids: Vec<MemoryId> = Vec::with_capacity(ordered_ids.len());
        for id in &ordered_ids {
            if !unique_ids.contains(id) {
                unique_ids.push(id.clone());
            }
        }

        let embs = storage
            .sqlite
            .get_embeddings_by_ids(&unique_ids, crate::config::EMBEDDING_DIM)
            .await?;
        if embs.is_empty() {
            return Ok(None);
        }

        let mut saliences: HashMap<MemoryId, f32> = HashMap::with_capacity(unique_ids.len());
        if let Ok(nodes) = storage.sqlite.get_memories_by_ids(&unique_ids, scope).await {
            for nd in nodes {
                saliences.insert(nd.id, nd.salience);
            }
        }

        let step_refs: Vec<(&[f32], f32)> = ordered_ids
            .iter()
            .filter_map(|id| {
                embs.get(id).map(|v| {
                    let sal = saliences.get(id).copied().unwrap_or(0.5);
                    (v.as_slice(), sal)
                })
            })
            .collect();
        if step_refs.is_empty() {
            return Ok(None);
        }

        let cone = self.calibrated_hub_cone_mean_384();
        let Some(bundled) = crate::jepa::bundle_episode(&step_refs, cone.as_deref()) else {
            return Ok(None);
        };

        let mut raw_le = Vec::with_capacity(bundled.len() * 4);
        for &f in &bundled {
            raw_le.extend_from_slice(&f.to_le_bytes());
        }
        let b64 = base64::engine::general_purpose::STANDARD.encode(&raw_le);

        let mut patch = serde_json::Map::new();
        patch.insert("precession_v1".to_string(), serde_json::json!(true));
        patch.insert(
            "precession_steps".to_string(),
            serde_json::json!(step_refs.len()),
        );
        patch.insert("precession_vec_b64".to_string(), serde_json::json!(b64));
        storage
            .sqlite
            .merge_episode_metadata(episode_id, &patch)
            .await?;

        Ok(Some(bundled))
    }

    async fn run_frontier_spread(
        &self,
        storage: &StorageCoordinator,
        scope: &VisibilityScope,
        seeds: &[(NodeIndex, f32)],
        frontier: &std::collections::HashSet<NodeIndex>,
        visible_nodes: &HashMap<NodeIndex, bool>,
        query_vec: Option<&[f32]>,
    ) -> (HashMap<NodeIndex, f32>, Vec<crate::activation::TraceEvent>) {
        if self.spinor_config.spreading {
            if let Some(qv) = query_vec.filter(|q| q.len() == crate::config::EMBEDDING_DIM) {
                let vis_ids: Vec<MemoryId> = frontier
                    .iter()
                    .filter(|idx| visible_nodes.get(idx).copied().unwrap_or(false))
                    .filter_map(|&idx| storage.graph.graph.node_weight(idx).cloned())
                    .collect();
                if let Ok(embs) = storage
                    .sqlite
                    .get_embeddings_by_ids(&vis_ids, crate::config::EMBEDDING_DIM)
                    .await
                {
                    if embs.len() >= 2 {
                        let mut saliences = HashMap::with_capacity(vis_ids.len());
                        if let Ok(nodes) = storage.sqlite.get_memories_by_ids(&vis_ids, scope).await
                        {
                            for nd in nodes {
                                saliences.insert(nd.id, nd.salience);
                            }
                        }
                        let cone = self.calibrated_hub_cone_mean_384();
                        let params = crate::activation::SpinGlassParams {
                            ticks: self.spinor_config.ticks,
                            mu: self.spinor_config.mu,
                            dt: self.spinor_config.dt,
                            ..crate::activation::SpinGlassParams::default()
                        };
                        if let Some(spin_out) = crate::activation::spread_spin_glass_events(
                            &storage.graph.graph,
                            seeds,
                            visible_nodes,
                            &embs,
                            &saliences,
                            qv,
                            cone.as_deref(),
                            params,
                            Utc::now(),
                        ) {
                            return spin_out;
                        }
                    }
                }
            }
        }
        spread_events(&storage.graph.graph, seeds, visible_nodes)
    }

    /// Swap a freshly-trained `AssociativeJepaState` into memory after persisting to SQLite.
    pub async fn publish_associative_jepa(&self, state: crate::jepa::AssociativeJepaState) {
        let step_count = state.step_count;
        self.storage
            .write()
            .await
            .note_jepa_step(crate::jepa::MODEL_KEY_ASSOCIATIVE, step_count);
        let mut guard = self.jepa.write().expect("jepa registry poisoned");
        let mut next = (**guard).clone();
        next.enabled = self.jepa_config.enabled;
        next.associative = Some(Arc::new(state));
        *guard = Arc::new(next);
    }

    /// Swap a freshly-trained `CerebellumJepaState` into memory after persisting to SQLite (`J4`).
    pub async fn publish_cerebellum_jepa(&self, state: crate::jepa::CerebellumJepaState) {
        let step_count = state.step_count;
        self.storage
            .write()
            .await
            .note_jepa_step(crate::jepa::MODEL_KEY_CEREBELLUM, step_count);
        let mut guard = self.jepa.write().expect("jepa registry poisoned");
        let mut next = (**guard).clone();
        next.enabled = self.jepa_config.enabled;
        next.cerebellum = Some(Arc::new(state));
        *guard = Arc::new(next);
    }

    /// Swap a freshly-trained `VisionBridgeJepaState` into memory after persisting to SQLite (`J4`, `PF-09`).
    pub async fn publish_vision_bridge_jepa(&self, state: crate::jepa::VisionBridgeJepaState) {
        let step_count = state.step_count;
        self.storage
            .write()
            .await
            .note_jepa_step(crate::jepa::MODEL_KEY_VISION_BRIDGE, step_count);
        let mut guard = self.jepa.write().expect("jepa registry poisoned");
        let mut next = (**guard).clone();
        next.enabled = self.jepa_config.enabled;
        next.vision_bridge = Some(Arc::new(state));
        *guard = Arc::new(next);
    }

    pub async fn publish_audio_bridge_jepa(&self, state: crate::jepa::StiefelBridgeJepaState) {
        let step_count = state.step_count;
        self.storage
            .write()
            .await
            .note_jepa_step(crate::jepa::MODEL_KEY_AUDIO_BRIDGE, step_count);
        let mut guard = self.jepa.write().expect("jepa registry poisoned");
        let mut next = (**guard).clone();
        next.enabled = self.jepa_config.enabled;
        next.audio_bridge = Some(Arc::new(state));
        *guard = Arc::new(next);
    }

    pub async fn publish_soma_bridge_jepa(&self, state: crate::jepa::StiefelBridgeJepaState) {
        let step_count = state.step_count;
        self.storage
            .write()
            .await
            .note_jepa_step(crate::jepa::MODEL_KEY_SOMA_BRIDGE, step_count);
        let mut guard = self.jepa.write().expect("jepa registry poisoned");
        let mut next = (**guard).clone();
        next.enabled = self.jepa_config.enabled;
        next.soma_bridge = Some(Arc::new(state));
        *guard = Arc::new(next);
    }

    /// Unified aggregate store telemetry (`T3.3`, `J-S5`):
    /// enriches `SqliteStore::memory_stats()` with live runtime `"jepa"` (`enabled`,
    /// `maturity_gamma`, `last_surprise_z`), `"l5"` (`enabled`), and `GraphStore::generation`-cached
    /// top-level `"topology"`, keeping `"by_type"` strictly `i64` for `ui-slint`.
    pub async fn stats_with_telemetry(&self, scope: &VisibilityScope) -> Result<serde_json::Value> {
        let round3 = |x: f32| -> f32 { (x * 1000.0).round() / 1000.0 };
        self.refresh_graph_if_stale().await?;
        let storage = self.storage.read().await;
        let mut v = storage.sqlite.memory_stats().await?;

        let snap = self.jepa_snapshot();
        let gamma = snap
            .associative
            .as_ref()
            .map(|st| round3(st.maturity_gamma()))
            .unwrap_or(0.0);
        let last_surprise = self
            .trajectory
            .lock()
            .expect("trajectory mutex poisoned")
            .last_surprise_z()
            .map(round3);
        if let Some(jepa_obj) = v.get_mut("jepa").and_then(serde_json::Value::as_object_mut) {
            jepa_obj.insert(
                "enabled".into(),
                serde_json::json!(self.jepa_config.enabled),
            );
            jepa_obj.insert("maturity_gamma".into(), serde_json::json!(gamma));
            jepa_obj.insert("last_surprise_z".into(), serde_json::json!(last_surprise));
        }
        if let Some(l5_obj) = v.get_mut("l5").and_then(serde_json::Value::as_object_mut) {
            l5_obj.insert("enabled".into(), serde_json::json!(self.l5_config.enabled));
        }

        let topo = storage
            .cached_topology_stats(scope, self.topo_config.enabled)
            .await?;
        let platonic = self.build_platonic_telemetry(&snap, round3);
        let language_center = self.build_language_center_telemetry();
        let ann = storage.vector.ann_telemetry_json();
        let spinal = self.spinal.telemetry_json();
        if let Some(root) = v.as_object_mut() {
            root.insert("topology".into(), topo);
            root.insert("platonic".into(), platonic);
            root.insert("language_center".into(), language_center);
            root.insert("ann".into(), ann);
            root.insert("spinal".into(), spinal);
        }
        Ok(v)
    }

    fn build_language_center_telemetry(&self) -> serde_json::Value {
        let (wernicke_loaded, broca_loaded, decode_permits) = self.language_center.loaded_flags();
        let active_engine = if broca_loaded {
            "broca_32m"
        } else if wernicke_loaded {
            "wernicke_1.5m"
        } else {
            "rule_lite"
        };
        serde_json::json!({
            "active_engine": active_engine,
            "wernicke_loaded": wernicke_loaded,
            "broca_loaded": broca_loaded,
            "decode_permits": decode_permits,
            "active_sessions": self.relay_sessions.active_count(),
        })
    }

    fn build_platonic_telemetry(
        &self,
        snap: &crate::jepa::JepaRegistry,
        round3: fn(f32) -> f32,
    ) -> serde_json::Value {
        let mut bridges_loaded: Vec<&'static str> = Vec::new();
        let mut vision_arch: Option<u32> = None;
        let mut vision_mod_dim: Option<usize> = None;
        let mut vision_cos: Option<f32> = None;
        let mut decoder_sigma: Option<f32> = None;

        if let Some(ref vb) = snap.vision_bridge {
            bridges_loaded.push(crate::jepa::MODEL_KEY_VISION_BRIDGE);
            vision_arch = Some(vb.model.arch_version());
            vision_mod_dim = Some(vb.model.modality_dim());
            vision_cos = vb.model.heldout_cosine().map(round3);
            decoder_sigma = vb.model.matched_decoder_sigma().map(round3);
        }
        if snap.audio_bridge.is_some() {
            bridges_loaded.push(crate::jepa::MODEL_KEY_AUDIO_BRIDGE);
        }
        if snap.soma_bridge.is_some() {
            bridges_loaded.push(crate::jepa::MODEL_KEY_SOMA_BRIDGE);
        }

        #[cfg(feature = "embeddings")]
        let (compute_backend, gpu_adapter) = {
            let backend = match cerebro_infer::active_gpu_backend_kind() {
                Some(cerebro_infer::GpuBackendKind::CudaDiscrete) => "cuda_discrete",
                Some(cerebro_infer::GpuBackendKind::CudaUnified) => "cuda_unified",
                Some(cerebro_infer::GpuBackendKind::Vulkan) => "vulkan_uma",
                None if self.brain_tier == crate::config::BrainTier::Nano => "fts5_nano",
                None => "cpu_simd",
            };
            let adapter = cerebro_infer::active_gpu_adapter().map(|a| a.name);
            (backend, adapter)
        };
        #[cfg(not(feature = "embeddings"))]
        let (compute_backend, gpu_adapter): (&str, Option<String>) = ("fts5_nano", None);

        serde_json::json!({
            "tier": self.brain_tier.as_str(),
            "compute_backend": compute_backend,
            "gpu_adapter": gpu_adapter,
            "bridges_loaded": bridges_loaded,
            "vision_arch_version": vision_arch,
            "vision_modality_dim": vision_mod_dim,
            "vision_heldout_cosine": vision_cos,
            "matched_decoder_sigma": decoder_sigma,
        })
    }

    // -----------------------------------------------------------------------
    // Core operations (build-order step 7)
    // -----------------------------------------------------------------------

    /// Store a new memory through the full cognitive pipeline.
    ///
    /// Pipeline: thalamus gate → amygdala emotion → temporal concepts
    ///           → SQLite insert → vector embed → graph node → auto-link
    ///
    /// Returns Err if thalamus rejects the content (too short / filtered).
    pub async fn remember(
        &self,
        content: impl Into<String>,
        memory_type: Option<MemoryType>,
        tags: Option<Vec<String>>,
        salience: Option<f32>,
        scope: VisibilityScope,
    ) -> Result<MemoryNode> {
        self.remember_with_visibility(content, memory_type, tags, salience, scope, None)
            .await
    }

    /// `remember` with an explicit visibility. `None` defaults to **Shared**
    /// (Python parity — cortex.py's `visibility=Visibility.SHARED` default,
    /// regardless of agent scope; the port used to force agent-scoped stores
    /// Private, silently breaking cross-agent sharing — R-05). Private without
    /// an owner is refused, mirroring update_memory's orphan guard: such a row
    /// would be visible to no one.
    pub async fn remember_with_visibility(
        &self,
        content: impl Into<String>,
        memory_type: Option<MemoryType>,
        tags: Option<Vec<String>>,
        salience: Option<f32>,
        scope: VisibilityScope,
        visibility: Option<Visibility>,
    ) -> Result<MemoryNode> {
        self.remember_inner(
            content.into(),
            memory_type,
            tags,
            salience,
            scope,
            (visibility, None),
        )
        .await
    }

    /// `remember` with a caller-supplied embedding (offline / deterministic synthetic tests).
    /// Runs the exact same predictive-coding trajectory & surprise pipeline as live `fastembed`.
    pub async fn remember_with_embedding(
        &self,
        content: impl Into<String>,
        memory_type: Option<MemoryType>,
        tags: Option<Vec<String>>,
        salience: Option<f32>,
        scope: VisibilityScope,
        embedding: Vec<f32>,
    ) -> Result<MemoryNode> {
        self.remember_inner(
            content.into(),
            memory_type,
            tags,
            salience,
            scope,
            (None, Some(embedding)),
        )
        .await
    }

    /// Observe `raw_emb` in the agent's $W=4$ working trajectory ring buffer and, when
    /// `associative_v1` is mature, apply predictive-coding surprise modulation (`PF-06`, `J-M5`).
    pub fn observe_trajectory_and_apply_surprise(
        &self,
        node: &mut MemoryNode,
        raw_emb: &[f32],
        explicit_salience: Option<f32>,
        now: chrono::DateTime<Utc>,
    ) -> Option<f32> {
        if !self.jepa_config.enabled {
            return None;
        }
        let dim = crate::config::EMBEDDING_DIM;
        let (s_ctx, s_t) = {
            let mut traj = self.trajectory.lock().expect("trajectory mutex poisoned");
            let ctx = traj.context_vector(&node.agent_id, now, dim);
            let st = traj.push(node.agent_id.clone(), now, raw_emb);
            (ctx, st)
        };

        let jepa_state = self
            .jepa_snapshot()
            .ready_associative(self.jepa_config.min_steps)?;
        let (ctx_vec, cur_vec) = (s_ctx?, s_t?);
        let (err, z) = crate::jepa::compute_surprise_z(&jepa_state, &ctx_vec, &cur_vec)?;

        self.trajectory
            .lock()
            .expect("trajectory mutex poisoned")
            .note_surprise(z);

        // PF-06: preserve explicit caller salience verbatim; otherwise modulate salience
        // and re-derive initial layer + FSRS stability.
        if explicit_salience.is_none() {
            node.salience = self.thalamus.modulate_salience_with_surprise(
                node.salience,
                z,
                self.jepa_config.surprise_gain,
            );
            node.layer = self.thalamus.assign_layer(node.salience, node.memory_type);
            node.strength.stability = self.thalamus.initial_stability(node.salience);
        }
        node.emotional_intensity = self
            .amygdala
            .modulate_arousal_with_surprise(node.emotional_intensity, z);

        // L3 (`D16`): one-shot BTSP plateau consolidation when super-threshold surprise
        // and high physiological arousal co-occur on auto-salience memories.
        if self.l5_config.enabled
            && explicit_salience.is_none()
            && z >= self.l5_config.btsp_surprise_z
            && node.emotional_intensity >= self.l5_config.btsp_arousal
        {
            self.thalamus.apply_btsp_plateau(node);
        }

        if !node.metadata.is_object() {
            node.metadata = serde_json::json!({});
        }
        if let serde_json::Value::Object(ref mut map) = node.metadata {
            let z_round = (z * 1000.0).round() / 1000.0;
            let e_round = (err * 1000.0).round() / 1000.0;
            map.insert("jepa_surprise_z".to_string(), serde_json::json!(z_round));
            map.insert(
                "jepa_prediction_error".to_string(),
                serde_json::json!(e_round),
            );
        }
        Some(z)
    }

    async fn remember_inner(
        &self,
        content: String,
        memory_type: Option<MemoryType>,
        tags: Option<Vec<String>>,
        salience: Option<f32>,
        scope: VisibilityScope,
        opts: (Option<Visibility>, Option<Vec<f32>>),
    ) -> Result<MemoryNode> {
        let (visibility, precomputed_embedding) = opts;

        // Thalamus: gate and initialize parameters
        let visibility = visibility.unwrap_or(Visibility::Shared);
        if visibility == Visibility::Private && scope.agent_id.is_none() {
            anyhow::bail!(
                "refusing to store a private memory with no owner (it would be \
                 visible to no one) — pass agent_id alongside visibility:\"private\""
            );
        }
        let mut node = self
            .thalamus
            .evaluate_input(
                &content,
                memory_type,
                tags,
                salience,
                scope.agent_id.clone(),
                visibility,
            )
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "content rejected by thalamus (under 10 chars, or over the 64 KiB \
                 single-memory cap — one memory is a note, not a document dump; \
                 split it or ingest_file it)"
                )
            })?;

        // Thalamus gate 2 — exact-content dedup (the Python step the port
        // dropped; found via the colony's "install prewarm" fossil islands,
        // 2026-07-28). An identical body in the SAME owner space is a
        // re-encounter, not a new memory: reinforce the existing node's
        // access history and hand it back. Messages are exempt (Python:
        // "messages are always stored") — a repeated "ping" is two events.
        let is_message = node.tags.iter().any(|t| t == "message");
        if !is_message {
            let storage = self.storage.read().await;
            if let Some(id) = storage
                .sqlite
                .find_exact_content(
                    &content,
                    node.agent_id.as_ref().map(|a| a.0.as_str()),
                    visibility,
                )
                .await?
            {
                if let Some(mut existing) = storage.sqlite.get_memory(&id, &scope).await? {
                    let now = Utc::now();
                    existing.record_access(now);
                    existing.record_recall_review(now);
                    let times = serde_json::to_string(&existing.access_times)
                        .unwrap_or_else(|_| "[]".to_string());
                    storage
                        .sqlite
                        .record_accesses(&[(
                            existing.id.clone(),
                            existing.access_count,
                            times,
                            existing.strength.stability,
                            existing.strength.difficulty,
                            existing.strength.last_review.map(|dt| dt.to_rfc3339()),
                        )])
                        .await?;
                    return Ok(existing);
                }
            }
        }

        // Amygdala: emotional classification and salience modulation (`M-08` / `PF-06`).
        // Explicit caller `salience` is respected verbatim, while auto-estimated
        // salience re-derives `layer` and initial FSRS `stability` after modulation.
        let explicit_salience = salience.map(|s| s.clamp(0.0, 1.0));
        node = self.amygdala.apply_emotion(node);
        if let Some(caller_sal) = explicit_salience {
            node.salience = caller_sal;
        }
        node.layer = self.thalamus.assign_layer(node.salience, node.memory_type);
        node.strength.stability = self.thalamus.initial_stability(node.salience);

        // Temporal: extract and store semantic concepts in metadata
        node = self.temporal.enrich_node(node);

        // Embed OUTSIDE any storage lock (CB-007): inference is CPU-bound and
        // needs only the embedder Arc — holding the write guard across it
        // serialized every concurrent reader/writer on the embed latency.
        // Failure is non-fatal by design (CB-009): the memory still lands in
        // sqlite + FTS5 + graph, just without a vector.
        let embedding = match precomputed_embedding {
            Some(v) => Some(v),
            None => self.embed_lockfree(&node.content).await,
        };

        // Micro-JEPA predictive-coding trajectory update & surprise modulation (`RFC-JEPA-03` §1, `PF-06`, `J-M5`).
        if let Some(ref vec) = embedding {
            self.observe_trajectory_and_apply_surprise(
                &mut node,
                vec,
                explicit_salience,
                Utc::now(),
            );
        }

        // Persist across all three storage backends. Graph node BEFORE the
        // vector persist (CB-009): add_node is infallible, so a vector-store
        // error can no longer orphan the memory out of spreading activation
        // until the next restart.
        let mut storage = self.storage.write().await;
        storage.sqlite.insert_memory(&node).await?;
        storage.graph.add_node(node.id.clone());
        let mut stored_vec_ok = false;
        if let Some(vec) = embedding {
            match storage.vector.store_raw_embedding(&node.id, &vec).await {
                Ok(()) => stored_vec_ok = true,
                Err(e) => tracing::warn!(id = %node.id.0,
                    "embedding persist failed — memory stored without a vector (FTS5 still finds it): {e}"),
            }
        }
        if stored_vec_ok && crate::spinal::is_hot_reflex_candidate(&node) {
            let _ = self.spinal.refresh_hot_slab(&storage.sqlite, "").await;
        }

        // Python remember() step 5, restored: without it every new memory is
        // born isolated and spreading activation can never reach it (the topo
        // exploration found 23% of the store stranded this way). Non-fatal by
        // the same rule as the vector persist.
        let auto_links = match Self::auto_link_locked(&mut storage, &node).await {
            Ok(n) => n,
            Err(e) => {
                tracing::warn!("auto-link failed (non-fatal): {e}");
                0
            }
        };

        tracing::info!(id = %node.id.0, memory_type = ?node.memory_type,
            salience = node.salience, auto_links, "memory stored");
        Ok(node)
    }

    /// Encoding-time auto-link (own write guard) — the retrofit entry point
    /// for memories stored before the pass existed (`cerebro autolink`).
    pub async fn auto_link(&self, node: &MemoryNode) -> Result<usize> {
        let mut storage = self.storage.write().await;
        Self::auto_link_locked(&mut storage, node).await
    }

    /// Port of Python's encoding-time link passes (`auto_link_on_store` tag
    /// links + `create_semantic_links` concept links + `create_affective_links`),
    /// folded into one call under the caller's write guard. Scope is derived
    /// from the node's owner exactly like Python (`_scope_sql(agent_id)`), so
    /// another agent's private memories never become link partners.
    ///
    /// Deliberate deviations, both documented in FINDINGS-1: bookkeeping tags
    /// (`session_note`, `priority:*`, …) never link — Python linked on ALL
    /// tags, which is how its 269 session notes inter-linked into a hairball;
    /// and concept candidates come from one combined query taking the
    /// strongest overlaps instead of Python's per-concept LIMIT loop (same
    /// weight formula, deterministic). Weights are Python's exactly:
    /// tags min(0.3 + 0.1·overlap, 0.8); concepts min(0.3 + 0.15·overlap, 0.9);
    /// affect max(0.3, 0.7 − |Δintensity|·0.5), top-salience partners, ≤3.
    async fn auto_link_locked(
        storage: &mut StorageCoordinator,
        node: &MemoryNode,
    ) -> Result<usize> {
        use crate::engines::dream::is_structural_tag;

        // H-11: an ownerless `Shared` memory must link only to `Shared` memories,
        // never to any agent's `Private` or `Thread` rows.
        let scope = match &node.agent_id {
            Some(a) => VisibilityScope::for_agent(a.clone()),
            None => VisibilityScope::shared_only(),
        };
        let now = Utc::now();
        let mut created = 0usize;
        let mut semantic_partners: std::collections::HashSet<MemoryId> =
            std::collections::HashSet::new();

        let push_link = |storage_links: &mut Vec<AssociativeLink>,
                         target: MemoryId,
                         link_type: crate::types::LinkType,
                         weight: f32| {
            storage_links.push(AssociativeLink {
                source_id: node.id.clone(),
                target_id: target,
                link_type,
                weight,
                created_at: now,
                last_traversed: None,
                traversal_count: 0,
            });
        };
        let mut links: Vec<AssociativeLink> = Vec::new();

        // Pass 1 — shared topical tags → semantic (Python weight formula).
        let topical: Vec<String> = node
            .tags
            .iter()
            .filter(|t| !is_structural_tag(t))
            .cloned()
            .collect();
        if !topical.is_empty() {
            let tag_set: std::collections::HashSet<&str> =
                topical.iter().map(String::as_str).collect();
            for (id, other_tags) in storage
                .sqlite
                .find_by_any_tag(&node.id, &topical, &scope, 5)
                .await?
            {
                let overlap = other_tags
                    .iter()
                    .filter(|t| tag_set.contains(t.as_str()))
                    .count();
                if overlap > 0 && semantic_partners.insert(id.clone()) {
                    let weight = (0.3 + 0.1 * overlap as f32).min(0.8);
                    push_link(&mut links, id, crate::types::LinkType::Semantic, weight);
                }
            }
        }

        // Pass 2 — shared concepts → semantic; strongest overlaps win the
        // (bounded) slots, pairs already tag-linked are skipped (Python's
        // ensure_link first-wins).
        let concepts: Vec<String> = node
            .metadata
            .get("concepts")
            .and_then(|c| serde_json::from_value(c.clone()).ok())
            .unwrap_or_default();
        if !concepts.is_empty() {
            let concept_set: std::collections::HashSet<&str> =
                concepts.iter().map(String::as_str).collect();
            let mut scored: Vec<(MemoryId, usize)> = storage
                .sqlite
                .find_by_any_concept(&node.id, &concepts, &scope, 15)
                .await?
                .into_iter()
                .filter(|(id, _)| !semantic_partners.contains(id))
                .map(|(id, other)| {
                    let overlap = other
                        .iter()
                        .filter(|c| concept_set.contains(c.as_str()))
                        .count();
                    (id, overlap)
                })
                .filter(|(_, overlap)| *overlap > 0)
                .collect();
            scored.sort_by_key(|(_, overlap)| std::cmp::Reverse(*overlap));
            for (id, overlap) in scored.into_iter().take(5) {
                if semantic_partners.insert(id.clone()) {
                    let weight = (0.3 + 0.15 * overlap as f32).min(0.9);
                    push_link(&mut links, id, crate::types::LinkType::Semantic, weight);
                }
            }
        }

        // Pass 3 — same emotional valence → affective, top-salience partners.
        if let Some(valence) = &node.emotional_valence {
            let valence_str = serde_json::to_value(valence)?
                .as_str()
                .map(str::to_string)
                .unwrap_or_default();
            for (id, intensity) in storage
                .sqlite
                .find_same_valence(&node.id, &valence_str, &scope, 3)
                .await?
            {
                let weight = (0.7 - (node.emotional_intensity - intensity).abs() * 0.5).max(0.3);
                push_link(&mut links, id, crate::types::LinkType::Affective, weight);
            }
        }

        for link in links {
            storage.sqlite.insert_link(&link).await?;
            if let Err(e) = storage.graph.add_edge(link.clone()) {
                tracing::warn!("auto-link graph mirror failed (rebuild heals): {e}");
            }
            created += 1;
        }
        Ok(created)
    }

    /// Compute an embedding with NO storage lock held (CB-007/CB-019): clone
    /// the embedder handle under a brief read guard, run inference lock-free.
    /// `None` = no embedder (Nano tier) or a failed embed — logged, non-fatal;
    /// callers degrade to FTS5/vector-less behaviour.
    pub(crate) async fn embed_lockfree(&self, text: &str) -> Option<Vec<f32>> {
        let embedder = self.storage.read().await.vector.embedder_handle()?;
        match embedder.embed_one(text.to_string()).await {
            Ok(v) => Some(v),
            Err(e) => {
                tracing::warn!("embedding failed (non-fatal): {e}");
                None
            }
        }
    }

    /// Refresh the in-memory graph if ANOTHER process committed to the shared
    /// database since it was last built (CB-003 — cerebro-mcp and cerebro-api
    /// each hold their own graph over one SQLite file). Two-phase: a cheap
    /// `PRAGMA data_version` check under the read guard; only when stale do we
    /// take the write guard and rebuild (which re-checks, so a racing caller
    /// that already refreshed makes it a no-op). Own-process writes never
    /// trigger this — the pragma only moves on foreign commits, and own writes
    /// maintain the graph incrementally.
    pub async fn refresh_graph_if_stale(&self) -> Result<()> {
        let stale = self.storage.read().await.graph_is_stale().await?;
        if stale {
            let pending_jepa = {
                let mut storage = self.storage.write().await;
                storage.refresh_graph().await?;
                storage.take_pending_jepa_reload()
            };
            if self.jepa_config.enabled && !pending_jepa.is_empty() {
                let fresh = {
                    let storage = self.storage.read().await;
                    load_jepa_registry_from_sqlite(&storage.sqlite, &self.jepa_config).await
                };
                *self.jepa.write().expect("jepa registry poisoned") = Arc::new(fresh);
            }
            let storage = self.storage.read().await;
            let _ = self.spinal.refresh_hot_slab(&storage.sqlite, "").await;
        }
        Ok(())
    }

    /// Recall memories matching a query string.
    ///
    /// Pipeline: vector/FTS5 search → spreading activation → bulk SQLite load
    ///           → prefrontal ranking → top-k return
    pub async fn recall(
        &self,
        query: &str,
        k: usize,
        scope: VisibilityScope,
    ) -> Result<Vec<(MemoryNode, f32)>> {
        Ok(self.recall_traced(query, k, scope).await?.0)
    }

    /// `recall` plus the observable anatomy of the act (Lucida U2, the
    /// Thought lens): the search seeds with their similarities, every
    /// contributing spread walk in firing order, and the post-spread
    /// activation map. The trace is a RECORDING, not a different pipeline —
    /// same math, same reinforcement writes (watching a thought is still
    /// thinking it: the top-k are ACT-R/FSRS-reinforced and walked links are
    /// stamped, exactly as in a plain recall).
    pub async fn recall_traced(
        &self,
        query: &str,
        k: usize,
        scope: VisibilityScope,
    ) -> Result<(Vec<(MemoryNode, f32)>, RecallTrace)> {
        if k == 0 {
            return Ok((vec![], RecallTrace::default()));
        }
        self.refresh_graph_if_stale().await?;
        let query_vec = self.embed_lockfree(query).await;
        self.recall_with_embedding(query, query_vec.as_deref(), k, scope)
            .await
    }

    /// Dual-channel recall given an optional pre-computed query vector (`RFC-JEPA-02` §1).
    ///
    /// Combines Channel A (direct vector/FTS5 seeds) with Channel B (Micro-JEPA
    /// multi-head `CausalLink` phantom-hop seeds discounted by $\gamma_{\text{mat}}$,
    /// `J-S2`/`J-S3`) under the exact same `VisibilityScope` SQL & spreading gates (`D5`).
    pub async fn recall_with_embedding(
        &self,
        query: &str,
        query_vec: Option<&[f32]>,
        k: usize,
        scope: VisibilityScope,
    ) -> Result<(Vec<(MemoryNode, f32)>, RecallTrace)> {
        if k == 0 {
            return Ok((vec![], RecallTrace::default()));
        }
        let k = k.min(200);
        self.refresh_graph_if_stale().await?;

        // Lock-free Micro-JEPA forward pass before acquiring `storage.read()` (`PF-07`).
        let qv_norm = query_vec.and_then(crate::jepa::l2_normalize_checked);
        let jepa_pred = qv_norm.as_ref().and_then(|qv| {
            let st = self
                .jepa_snapshot()
                .ready_associative(self.jepa_config.min_steps)?;
            if st.predictor.embed_dim != qv.len() {
                return None;
            }
            let gamma = st.maturity_gamma();
            if gamma <= 0.0 {
                return None;
            }
            let heads = st
                .predictor
                .predict(qv, crate::jepa::TransitionCondition::CausalLink);
            Some((heads, gamma, st.predictor.embed_dim))
        });

        let storage = self.storage.read().await;
        let (scope_sql, scope_params) = scope.sql_filter();

        // 1a. Channel A — direct semantic / FTS5 candidates
        let candidates = storage
            .vector
            .search_seeded(
                query,
                k.saturating_mul(5),
                scope_sql,
                &scope_params,
                query_vec,
            )
            .await?;

        // 1b. Channel B — JEPA phantom-hop seeds (`PF-05`, `J-S2`)
        let mut jepa_seed_map: HashMap<MemoryId, f32> = HashMap::new();
        if storage.vector.is_vec_available() {
            if let Some((ref pred_heads, gamma, _)) = jepa_pred {
                let per_head = self.jepa_config.recall_seeds_per_head;
                for head_vec in pred_heads {
                    let hits = storage
                        .vector
                        .search_by_vector(head_vec, per_head, scope_sql, &scope_params)
                        .await?;
                    for (mid, sim) in hits {
                        let discounted = (gamma * sim).clamp(0.0, 1.0);
                        if discounted >= crate::config::SPREADING_ACTIVATION_THRESHOLD {
                            let entry = jepa_seed_map.entry(mid).or_insert(0.0);
                            if discounted > *entry {
                                *entry = discounted;
                            }
                        }
                    }
                }
            }
        }

        if candidates.is_empty() && jepa_seed_map.is_empty() {
            return Ok((vec![], RecallTrace::default()));
        }

        // 2. Unified spreading activation frontier (Channel A + gamma-discounted Channel B, `J-S2`).
        // Exclude sub-threshold (`< 0.05`) `vec0` KNN tail entries from `seeds` so `0.0`-similarity
        // neighbors don't pre-occupy `activated` as Hop-0 seeds and block Hop-2 `next_frontier` spread!
        let mut seed_weights_by_idx: HashMap<NodeIndex, f32> = HashMap::new();
        for (id, sim) in &candidates {
            if *sim < crate::config::SPREADING_ACTIVATION_THRESHOLD {
                continue;
            }
            if let Some(&idx) = storage.graph.index.get(id) {
                let e = seed_weights_by_idx.entry(idx).or_insert(0.0);
                if *sim > *e {
                    *e = *sim;
                }
            }
        }
        for (id, disc_sim) in &jepa_seed_map {
            if let Some(&idx) = storage.graph.index.get(id) {
                let e = seed_weights_by_idx.entry(idx).or_insert(0.0);
                if *disc_sim > *e {
                    *e = *disc_sim;
                }
            }
        }
        let mut seeds: Vec<(NodeIndex, f32)> = seed_weights_by_idx.into_iter().collect();
        seeds.sort_by_key(|&(idx, _)| idx.index());

        // Scope-visibility map (C-RS-003 / H-11), bounded to the reachable frontier (CB-008).
        let frontier = crate::activation::reachable_frontier(&storage.graph.graph, &seeds);
        let visible_nodes: HashMap<NodeIndex, bool> =
            if scope.agent_id.is_none() && !scope.shared_only {
                frontier.iter().map(|&idx| (idx, true)).collect()
            } else {
                let frontier_ids: Vec<MemoryId> = frontier
                    .iter()
                    .filter_map(|&idx| storage.graph.graph.node_weight(idx).cloned())
                    .collect();
                let vis_meta = storage.sqlite.get_visibility_meta(&frontier_ids).await?;
                frontier
                    .iter()
                    .map(|&idx| {
                        let visible = match storage
                            .graph
                            .graph
                            .node_weight(idx)
                            .and_then(|id| vis_meta.get(id))
                        {
                            Some((vis, owner)) => scope.can_access(*vis, owner.as_ref()),
                            None => false,
                        };
                        (idx, visible)
                    })
                    .collect()
            };
        let (activated, events) = self
            .run_frontier_spread(
                &storage,
                &scope,
                &seeds,
                &frontier,
                &visible_nodes,
                qv_norm.as_deref(),
            )
            .await;
        let active_verts_for_topo = if self.topo_config.enabled
            && self.topo_config.mode != crate::config::TopologyMode::Off
        {
            Some(collect_visible_active_vertices(
                &seeds,
                &activated,
                &visible_nodes,
            ))
        } else {
            None
        };

        // Wire-ready trace filtered strictly to `visible_nodes` (`H-11`, `J-S5`).
        // Note (`L2`, `MSG-003` #1): traversal stamping & waking spine-head LTP are deferred
        // until AFTER `top-k` selection below so 2-hop BFS splash never prematurely increments
        // `traversal_count` on non-contributing nascent REM spines!
        let is_vis = |idx: NodeIndex| visible_nodes.get(&idx).copied().unwrap_or(false);
        let id_of = |idx: NodeIndex| storage.graph.graph.node_weight(idx).cloned();
        let trace_events: Vec<RecallTraceEvent> = events
            .iter()
            .filter(|e| is_vis(e.source) && is_vis(e.target))
            .filter_map(|e| {
                Some(RecallTraceEvent {
                    hop: e.hop,
                    source: id_of(e.source)?,
                    target: id_of(e.target)?,
                    amount: e.amount,
                })
            })
            .collect();

        // 3. Build score maps and union ID set
        let trace_seeds: Vec<(MemoryId, f32)> = candidates.clone();
        let mut trace_jepa_seeds: Vec<(MemoryId, f32)> = jepa_seed_map
            .iter()
            .map(|(id, &s)| (id.clone(), s))
            .collect();
        trace_jepa_seeds.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0 .0.cmp(&b.0 .0)));

        let mut sims_map: HashMap<MemoryId, f32> = candidates.into_iter().collect();
        for (id, disc_sim) in jepa_seed_map {
            let e = sims_map.entry(id).or_insert(0.0);
            if disc_sim > *e {
                *e = disc_sim;
            }
        }
        let assoc_map: HashMap<MemoryId, f32> = activated
            .into_iter()
            .filter(|&(idx, _)| is_vis(idx))
            .filter_map(|(idx, score)| {
                storage
                    .graph
                    .graph
                    .node_weight(idx)
                    .map(|id| (id.clone(), score))
            })
            .collect();
        let mut trace = RecallTrace {
            seeds: trace_seeds,
            jepa_seeds: trace_jepa_seeds,
            apical_bursts: Vec::new(),
            topology: None,
            events: trace_events,
            activated: assoc_map.iter().map(|(id, s)| (id.clone(), *s)).collect(),
        };

        let mut all_ids: Vec<MemoryId> = sims_map.keys().cloned().collect();
        for id in assoc_map.keys() {
            if !sims_map.contains_key(id) {
                all_ids.push(id.clone());
            }
        }

        let apical_tuft = self.assemble_apical_tuft(&storage.sqlite, &scope).await?;
        let emb_map = if qv_norm.is_some() || apical_tuft.is_some() {
            storage
                .sqlite
                .get_embeddings_by_ids(&all_ids, crate::config::EMBEDDING_DIM)
                .await?
        } else {
            HashMap::new()
        };

        // Confidence-discounted `effective_vector_sim` across all candidates (`RFC-JEPA-02` §1, `PF-05`).
        if let Some(ref qv) = qv_norm {
            for id in &all_ids {
                if let Some(raw_m) = emb_map.get(id) {
                    if let Some(sm) = crate::jepa::l2_normalize_checked(raw_m) {
                        let base = sims_map.get(id).copied().unwrap_or(0.0);
                        let direct = crate::storage::vector::cosine(qv, &sm)
                            .clamp(0.0, 1.0)
                            .max(base);
                        let eff = if let Some((ref pred_heads, gamma, _)) = jepa_pred {
                            let jepa_best = pred_heads
                                .iter()
                                .map(|h| crate::storage::vector::cosine(h, &sm))
                                .fold(0.0f32, f32::max)
                                .clamp(0.0, 1.0);
                            direct.max(gamma * jepa_best)
                        } else {
                            direct
                        };
                        sims_map.insert(id.clone(), eff);
                    }
                }
            }
        }

        // 4. Bulk-load full nodes
        let nodes = storage.sqlite.get_memories_by_ids(&all_ids, &scope).await?;
        let mut topo_analysis = active_verts_for_topo.map(|active_verts| {
            let hints: HashMap<MemoryId, crate::topology::NodeContextHint> = nodes
                .iter()
                .map(|n| {
                    (
                        n.id.clone(),
                        crate::topology::NodeContextHint::from_memory_node(n),
                    )
                })
                .collect();
            crate::topology::analyze_active_subgraph_with_mode(
                &storage.graph.graph,
                &active_verts,
                Some(&hints),
                Utc::now(),
                self.topo_config.gain,
                self.topo_config.mode,
            )
        });

        // 5. Base prefrontal ranking + Layer-5 apical-basal coincidence (`L1`, `D16`)
        //    + waking simplicial coherence gain (`T2`, `D17`).
        let base_ranked = self
            .prefrontal
            .rank_results(&nodes, Some(&sims_map), Some(&assoc_map));
        let (ranked_l5, bursts) = self.apply_l5_apical_ranking(
            base_ranked,
            &sims_map,
            &emb_map,
            apical_tuft.as_ref(),
            topo_analysis.as_ref().map(|a| &a.multipliers),
        );
        let node_map: HashMap<MemoryId, MemoryNode> =
            nodes.into_iter().map(|n| (n.id.clone(), n)).collect();

        let mut results: Vec<(MemoryNode, f32)> = Vec::with_capacity(k.min(ranked_l5.len()));
        for (id, wire_score) in ranked_l5.into_iter().take(k) {
            if let Some(n) = node_map.get(&id) {
                if let Some(&g_l5) = bursts.get(&id) {
                    if g_l5 > 1.05 {
                        trace.apical_bursts.push((id.clone(), g_l5));
                    }
                }
                if let Some(ref mut topo) = topo_analysis {
                    if let Some(&g_topo) = topo.multipliers.get(&id) {
                        if g_topo > 1.02 {
                            let g_round = (g_topo * 1000.0).round() / 1000.0;
                            topo.summary.simplex_boosts.push((id.clone(), g_round));
                        }
                    }
                }
                results.push((n.clone(), wire_score));
            }
        }
        trace.topology = topo_analysis.map(|a| a.summary);

        // Reinforcement (ACT-R + FSRS) on returned top-k.
        let now = Utc::now();
        for (node, _) in results.iter_mut() {
            node.record_access(now);
            node.record_recall_review(now);
        }
        let reinforcements: Vec<(MemoryId, u32, String, f32, f32, Option<String>)> = results
            .iter()
            .map(|(n, _)| {
                let times =
                    serde_json::to_string(&n.access_times).unwrap_or_else(|_| "[]".to_string());
                (
                    n.id.clone(),
                    n.access_count,
                    times,
                    n.strength.stability,
                    n.strength.difficulty,
                    n.strength.last_review.map(|dt| dt.to_rfc3339()),
                )
            })
            .collect();
        storage.sqlite.record_accesses(&reinforcements).await?;

        // 6. Layer-5 Waking Spine-Head Maturation (LTP) & BFS-Splash-Safe Traversal Stamping
        // (`L2`, `MSG-003` #1, `MSG-004` Guard #1):
        // - Up to 4 walked edges that directly reach `top-k` OR act as a Hop-1 bridge into a
        //   Hop-2 `top-k` hit (`seed --e1--> mid --e2--> hit`) receive LTP maturation.
        // - Non-`top-k` nascent REM spines (`is_nascent_spine()`) are NOT traversal-bumped by
        //   incidental BFS splash so unused bridges remain eligible for 7-day pruning.
        let (ltp_updates, plain_traversals) = {
            let top_k_scores: HashMap<MemoryId, f32> =
                results.iter().map(|(n, s)| (n.id.clone(), *s)).collect();

            // Map `mid` NodeIndex -> best downstream top-k score reached on Hop 2.
            let mut hop2_assist_scores: HashMap<NodeIndex, f32> = HashMap::new();
            for e in &events {
                if e.hop == 2 && is_vis(e.source) && is_vis(e.target) {
                    if let Some(tid) = id_of(e.target) {
                        if let Some(&sc) = top_k_scores.get(&tid) {
                            let entry = hop2_assist_scores.entry(e.source).or_insert(0.0);
                            if sc > *entry {
                                *entry = sc;
                            }
                        }
                    }
                }
            }

            // Collect best `(tier, score)` per contributing walked EdgeIndex (`tier 0` = direct, `tier 1` = hop-1 assist).
            let mut contrib_by_edge: HashMap<petgraph::graph::EdgeIndex, (u8, f32)> =
                HashMap::new();
            if self.l5_config.enabled {
                for e in &events {
                    if !is_vis(e.source) || !is_vis(e.target) {
                        continue;
                    }
                    let direct_hit = id_of(e.target)
                        .and_then(|tid| top_k_scores.get(&tid).copied())
                        .map(|sc| (0u8, sc));
                    let hop1_assist = if e.hop == 1 {
                        hop2_assist_scores
                            .get(&e.target)
                            .copied()
                            .map(|sc| (1u8, sc))
                    } else {
                        None
                    };
                    let candidate = match (direct_hit, hop1_assist) {
                        (Some(d), _) => Some(d),
                        (None, Some(a)) => Some(a),
                        (None, None) => None,
                    };
                    if let Some((tier, sc)) = candidate {
                        let cur = contrib_by_edge.entry(e.edge).or_insert((u8::MAX, -1.0));
                        if tier < cur.0 || (tier == cur.0 && sc > cur.1) {
                            *cur = (tier, sc);
                        }
                    }
                }
            }

            let mut ranked_edges: Vec<(petgraph::graph::EdgeIndex, u8, f32)> = contrib_by_edge
                .into_iter()
                .map(|(eidx, (tier, sc))| (eidx, tier, sc))
                .collect();
            ranked_edges.sort_by(|a, b| {
                a.1.cmp(&b.1)
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| a.0.index().cmp(&b.0.index()))
            });
            let ltp_set: std::collections::HashSet<petgraph::graph::EdgeIndex> = ranked_edges
                .into_iter()
                .take(4)
                .map(|(eidx, _, _)| eidx)
                .collect();

            let mut seen_edges: std::collections::HashSet<petgraph::graph::EdgeIndex> =
                std::collections::HashSet::new();
            let mut ltp_out = Vec::new();
            let mut plain_out = Vec::new();
            for e in &events {
                if !seen_edges.insert(e.edge) {
                    continue;
                }
                let Some(link) = storage.graph.graph.edge_weight(e.edge) else {
                    continue;
                };
                if self.l5_config.enabled && ltp_set.contains(&e.edge) {
                    let nascent = link.is_nascent_spine();
                    let new_weight = if nascent {
                        (link.weight + self.l5_config.spine_ltp_delta).min(0.85)
                    } else {
                        (link.weight + 0.02).min(0.95)
                    };
                    ltp_out.push(crate::storage::WakingLtpUpdate {
                        source_id: link.source_id.clone(),
                        target_id: link.target_id.clone(),
                        link_type: link.link_type,
                        new_weight,
                        graduated_nascent: nascent,
                    });
                } else if self.l5_config.enabled && link.is_nascent_spine() {
                    // BFS-splash guard: non-top-k nascent REM spine stays `traversal_count == 0`.
                    continue;
                } else {
                    plain_out.push((
                        link.source_id.clone(),
                        link.target_id.clone(),
                        link.link_type,
                    ));
                }
            }
            (ltp_out, plain_out)
        };
        drop(storage);

        if !ltp_updates.is_empty() || !plain_traversals.is_empty() {
            let mut storage_w = self.storage.write().await;
            storage_w
                .apply_waking_edge_updates(
                    &ltp_updates,
                    &plain_traversals,
                    scope.agent_id.as_ref().map(|a| a.0.as_str()),
                    now,
                )
                .await?;
        }

        Ok((results, trace))
    }

    /// Read-only recall candidate ranking (`H-13`, `M-11`).
    ///
    /// Runs the exact same vector/FTS5 + spreading activation + prefrontal ranking
    /// pipeline as `recall()`, returning `(node, combined_score, raw_seed_similarity)`
    /// **without** mutating ACT-R `access_count`, FSRS `stability`/`last_review`,
    /// or `links.last_traversed`. Used by `cognitive_bootstrap` (so session boots
    /// don't create a reinforcement loop) and by filtered over-fetch callers
    /// (`session_recall`, `find_relevant_procedures`, `search_vision` fallback)
    /// which reinforce only their surviving post-filter top-`k`.
    pub async fn recall_readonly(
        &self,
        query: &str,
        k: usize,
        scope: VisibilityScope,
    ) -> Result<Vec<(MemoryNode, f32, f32)>> {
        self.recall_readonly_with_embedding(None, query, k, scope)
            .await
    }

    /// Non-rehearsing `recall_readonly` accepting an already-computed `[CLS]` query vector
    /// from `BertJepaEncoder::encode_tokens_and_cls` so `Wernicke` / `Broca` run zero
    /// duplicate 12-layer BGE passes (`Slice B1`, `RFC-BROCA-01` §1.2).
    pub async fn recall_readonly_with_embedding(
        &self,
        precomputed_query_vec: Option<Vec<f32>>,
        query: &str,
        k: usize,
        scope: VisibilityScope,
    ) -> Result<Vec<(MemoryNode, f32, f32)>> {
        if k == 0 {
            return Ok(vec![]);
        }
        let k = k.min(200);
        self.refresh_graph_if_stale().await?;
        let query_vec = match precomputed_query_vec {
            Some(v) if !v.is_empty() => Some(v),
            _ => self.embed_lockfree(query).await,
        };
        let qv_norm = query_vec
            .as_deref()
            .and_then(crate::jepa::l2_normalize_checked);
        let jepa_pred = qv_norm.as_ref().and_then(|qv| {
            let st = self
                .jepa_snapshot()
                .ready_associative(self.jepa_config.min_steps)?;
            if st.predictor.embed_dim != qv.len() {
                return None;
            }
            let gamma = st.maturity_gamma();
            (gamma > 0.0).then(|| {
                (
                    st.predictor
                        .predict(qv, crate::jepa::TransitionCondition::CausalLink),
                    gamma,
                    st.predictor.embed_dim,
                )
            })
        });

        let storage = self.storage.read().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let candidates = storage
            .vector
            .search_seeded(
                query,
                k.saturating_mul(5),
                scope_sql,
                &scope_params,
                query_vec.as_deref(),
            )
            .await?;

        let mut jepa_seed_map: HashMap<MemoryId, f32> = HashMap::new();
        if storage.vector.is_vec_available() {
            if let Some((ref pred_heads, gamma, _)) = jepa_pred {
                let per_head = self.jepa_config.recall_seeds_per_head;
                for head_vec in pred_heads {
                    let hits = storage
                        .vector
                        .search_by_vector(head_vec, per_head, scope_sql, &scope_params)
                        .await?;
                    for (mid, sim) in hits {
                        let disc = (gamma * sim).clamp(0.0, 1.0);
                        if disc >= crate::config::SPREADING_ACTIVATION_THRESHOLD {
                            let e = jepa_seed_map.entry(mid).or_insert(0.0);
                            if disc > *e {
                                *e = disc;
                            }
                        }
                    }
                }
            }
        }

        if candidates.is_empty() && jepa_seed_map.is_empty() {
            return Ok(vec![]);
        }

        // Exclude sub-threshold (`< 0.05`) `vec0` KNN tail entries from `seeds` so `0.0`-similarity
        // neighbors don't pre-occupy `activated` as Hop-0 seeds and block Hop-2 `next_frontier` spread!
        let mut seed_weights_by_idx: HashMap<NodeIndex, f32> = HashMap::new();
        for (id, sim) in &candidates {
            if *sim < crate::config::SPREADING_ACTIVATION_THRESHOLD {
                continue;
            }
            if let Some(&idx) = storage.graph.index.get(id) {
                let e = seed_weights_by_idx.entry(idx).or_insert(0.0);
                if *sim > *e {
                    *e = *sim;
                }
            }
        }
        for (id, disc_sim) in &jepa_seed_map {
            if let Some(&idx) = storage.graph.index.get(id) {
                let e = seed_weights_by_idx.entry(idx).or_insert(0.0);
                if *disc_sim > *e {
                    *e = *disc_sim;
                }
            }
        }
        let mut seeds: Vec<(NodeIndex, f32)> = seed_weights_by_idx.into_iter().collect();
        seeds.sort_by_key(|&(idx, _)| idx.index());

        let frontier = crate::activation::reachable_frontier(&storage.graph.graph, &seeds);
        let visible_nodes: HashMap<NodeIndex, bool> =
            if scope.agent_id.is_none() && !scope.shared_only {
                frontier.iter().map(|&idx| (idx, true)).collect()
            } else {
                let frontier_ids: Vec<MemoryId> = frontier
                    .iter()
                    .filter_map(|&idx| storage.graph.graph.node_weight(idx).cloned())
                    .collect();
                let vis_meta = storage.sqlite.get_visibility_meta(&frontier_ids).await?;
                frontier
                    .iter()
                    .map(|&idx| {
                        let visible = match storage
                            .graph
                            .graph
                            .node_weight(idx)
                            .and_then(|id| vis_meta.get(id))
                        {
                            Some((vis, owner)) => scope.can_access(*vis, owner.as_ref()),
                            None => false,
                        };
                        (idx, visible)
                    })
                    .collect()
            };
        let (activated, _events) = self
            .run_frontier_spread(
                &storage,
                &scope,
                &seeds,
                &frontier,
                &visible_nodes,
                query_vec.as_deref(),
            )
            .await;
        let active_verts_for_topo = if self.topo_config.enabled
            && self.topo_config.mode != crate::config::TopologyMode::Off
        {
            Some(collect_visible_active_vertices(
                &seeds,
                &activated,
                &visible_nodes,
            ))
        } else {
            None
        };
        let is_vis = |idx: NodeIndex| visible_nodes.get(&idx).copied().unwrap_or(false);

        let mut sims_map: HashMap<MemoryId, f32> = candidates.into_iter().collect();
        for (id, disc_sim) in jepa_seed_map {
            let e = sims_map.entry(id).or_insert(0.0);
            if disc_sim > *e {
                *e = disc_sim;
            }
        }
        let assoc_map: HashMap<MemoryId, f32> = activated
            .into_iter()
            .filter(|&(idx, _)| is_vis(idx))
            .filter_map(|(idx, score)| {
                storage
                    .graph
                    .graph
                    .node_weight(idx)
                    .map(|id| (id.clone(), score))
            })
            .collect();

        let mut all_ids: Vec<MemoryId> = sims_map.keys().cloned().collect();
        for id in assoc_map.keys() {
            if !sims_map.contains_key(id) {
                all_ids.push(id.clone());
            }
        }

        let apical_tuft = self.assemble_apical_tuft(&storage.sqlite, &scope).await?;
        let emb_map = if qv_norm.is_some() || apical_tuft.is_some() {
            storage
                .sqlite
                .get_embeddings_by_ids(&all_ids, crate::config::EMBEDDING_DIM)
                .await?
        } else {
            HashMap::new()
        };

        if let Some(ref qv) = qv_norm {
            for id in &all_ids {
                if let Some(raw_m) = emb_map.get(id) {
                    if let Some(sm) = crate::jepa::l2_normalize_checked(raw_m) {
                        let base = sims_map.get(id).copied().unwrap_or(0.0);
                        let direct = crate::storage::vector::cosine(qv, &sm)
                            .clamp(0.0, 1.0)
                            .max(base);
                        let eff = if let Some((ref pred_heads, gamma, _)) = jepa_pred {
                            let jepa_best = pred_heads
                                .iter()
                                .map(|h| crate::storage::vector::cosine(h, &sm))
                                .fold(0.0f32, f32::max)
                                .clamp(0.0, 1.0);
                            direct.max(gamma * jepa_best)
                        } else {
                            direct
                        };
                        sims_map.insert(id.clone(), eff);
                    }
                }
            }
        }

        let nodes = storage.sqlite.get_memories_by_ids(&all_ids, &scope).await?;
        let topo_analysis = active_verts_for_topo.map(|active_verts| {
            let hints: HashMap<MemoryId, crate::topology::NodeContextHint> = nodes
                .iter()
                .map(|n| {
                    (
                        n.id.clone(),
                        crate::topology::NodeContextHint::from_memory_node(n),
                    )
                })
                .collect();
            crate::topology::analyze_active_subgraph_with_mode(
                &storage.graph.graph,
                &active_verts,
                Some(&hints),
                Utc::now(),
                self.topo_config.gain,
                self.topo_config.mode,
            )
        });
        let base_ranked = self
            .prefrontal
            .rank_results(&nodes, Some(&sims_map), Some(&assoc_map));
        let (ranked_l5, _bursts) = self.apply_l5_apical_ranking(
            base_ranked,
            &sims_map,
            &emb_map,
            apical_tuft.as_ref(),
            topo_analysis.as_ref().map(|a| &a.multipliers),
        );
        let node_map: HashMap<MemoryId, MemoryNode> =
            nodes.into_iter().map(|n| (n.id.clone(), n)).collect();

        Ok(ranked_l5
            .into_iter()
            .take(k)
            .filter_map(|(id, score)| {
                let raw_sim = sims_map.get(&id).copied().unwrap_or(0.0);
                node_map.get(&id).map(|n| (n.clone(), score, raw_sim))
            })
            .collect())
    }

    /// Assemble the Layer-5 apical tuft context bundle (`L1`, `D16`):
    /// - Agent's live working trajectory $\bar{s}_{\text{ctx}}$ (scoped `agent_id.is_some()` calls only!)
    ///   plus 1-step `TemporalNext` JEPA lookahead when `associative_v1` has $\gamma_{\text{mat}} > 0$.
    /// - Up to 4 active unresolved `Prospective` intention embeddings in `scope`.
    async fn assemble_apical_tuft(
        &self,
        sqlite: &crate::storage::SqliteStore,
        scope: &VisibilityScope,
    ) -> Result<Option<crate::activation::ApicalTuftContext>> {
        if !self.l5_config.enabled || self.l5_config.apical_gain <= 0.0 {
            return Ok(None);
        }
        let dim = crate::config::EMBEDDING_DIM;

        // Multi-agent guard (`MSG-002` §1 L1): never share an anonymous trajectory bucket across
        // unscoped (`agent_id == None`) calls or global tests.
        let traj_ctx = if scope.agent_id.is_some() {
            self.trajectory
                .lock()
                .expect("trajectory mutex poisoned")
                .peek_context_vector(&scope.agent_id, Utc::now(), dim)
        } else {
            None
        };

        let (traj_pred_heads, gamma_mat) = match traj_ctx {
            Some(ref ctx) if self.jepa_config.enabled => {
                if let Some(st) = self
                    .jepa_snapshot()
                    .ready_associative(self.jepa_config.min_steps)
                {
                    let g = st.maturity_gamma();
                    if g > 0.0 && st.predictor.embed_dim == ctx.len() {
                        let heads = st
                            .predictor
                            .predict(ctx, crate::jepa::TransitionCondition::TemporalNext);
                        (heads, g)
                    } else {
                        (Vec::new(), 0.0)
                    }
                } else {
                    (Vec::new(), 0.0)
                }
            }
            _ => (Vec::new(), 0.0),
        };

        let goal_vecs = if scope.agent_id.is_some() {
            sqlite.get_open_intention_embeddings(scope, dim, 4).await?
        } else {
            Vec::new()
        };

        let tuft = crate::activation::ApicalTuftContext {
            traj_ctx,
            traj_pred_heads,
            gamma_mat,
            goal_vecs,
        };
        if tuft.is_active() {
            Ok(Some(tuft))
        } else {
            Ok(None)
        }
    }

    /// Multiply `base_ranked` scores by $g_{\text{L5}}(B_m, A_m) \cdot g_{\text{topo}}(m)$,
    /// sort by the unclamped product so tie-breaking stays strictly monotonic above `1.0`,
    /// and clamp emitted wire scores to `[0.0, 1.0]` (`MSG-003` Refinement #2, `T2`).
    fn apply_l5_apical_ranking(
        &self,
        base_ranked: Vec<(MemoryId, f32)>,
        sims_map: &HashMap<MemoryId, f32>,
        emb_map: &HashMap<MemoryId, Vec<f32>>,
        apical_tuft: Option<&crate::activation::ApicalTuftContext>,
        topo_multipliers: Option<&HashMap<MemoryId, f32>>,
    ) -> (Vec<(MemoryId, f32)>, HashMap<MemoryId, f32>) {
        if apical_tuft.is_none() && topo_multipliers.is_none() {
            return (base_ranked, HashMap::new());
        }
        let gain = self.l5_config.apical_gain;
        let floor = self.l5_config.basal_floor;
        let mut bursts: HashMap<MemoryId, f32> = HashMap::new();
        let mut rescored: Vec<(usize, MemoryId, f32, f32)> = base_ranked
            .into_iter()
            .enumerate()
            .map(|(orig_idx, (id, base_score))| {
                let g_l5 = if let Some(tuft) = apical_tuft {
                    let basal = sims_map.get(&id).copied().unwrap_or(0.0);
                    let mult = emb_map
                        .get(&id)
                        .and_then(|raw| crate::jepa::l2_normalize_checked(raw))
                        .map(|sm| {
                            let apical = tuft.apical_signal(&sm);
                            crate::activation::apical_burst_multiplier(basal, apical, gain, floor)
                        })
                        .unwrap_or(1.0);
                    if mult > 1.0 {
                        bursts.insert(id.clone(), mult);
                    }
                    mult
                } else {
                    1.0
                };
                let g_topo = topo_multipliers
                    .and_then(|m| m.get(&id).copied())
                    .unwrap_or(1.0);
                let raw_score = base_score * g_l5 * g_topo;
                (orig_idx, id, raw_score, raw_score.clamp(0.0, 1.0))
            })
            .collect();

        rescored.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        let ranked = rescored
            .into_iter()
            .map(|(_, id, _, wire)| (id, wire))
            .collect();
        (ranked, bursts)
    }

    /// Apply ACT-R + FSRS recall reinforcement to a chosen slice of mutable `MemoryNode`s
    /// and persist in one batched SQLite transaction (`M-11`).
    pub async fn reinforce_nodes_mut(&self, nodes: &mut [&mut MemoryNode]) -> Result<()> {
        if nodes.is_empty() {
            return Ok(());
        }
        let now = Utc::now();
        let mut updates = Vec::with_capacity(nodes.len());
        for node in nodes.iter_mut() {
            node.record_access(now);
            node.record_recall_review(now);
            let times =
                serde_json::to_string(&node.access_times).unwrap_or_else(|_| "[]".to_string());
            updates.push((
                node.id.clone(),
                node.access_count,
                times,
                node.strength.stability,
                node.strength.difficulty,
                node.strength.last_review.map(|dt| dt.to_rfc3339()),
            ));
        }
        self.storage
            .read()
            .await
            .sqlite
            .record_accesses(&updates)
            .await
    }

    // -----------------------------------------------------------------------
    // Visual recall (search_vision) — CLIP image/text shared embedding space
    // -----------------------------------------------------------------------

    /// Index an image's visual embedding (`384d` `VL-JEPA` or `512d` `CLIP`) against its
    /// `memory_id`, so visual recall can rank it later. When `VL-JEPA` produces a `384d`
    /// BGE-space vector and the memory lacks a text embedding (`CEREBRO_LLM_PROVIDER=off`),
    /// also seeds `memories.embedding` + `memory_vectors` (`vec0`) directly (`Slice I4`, `D18`)!
    pub async fn index_image(
        &self,
        memory_id: &MemoryId,
        image_bytes: Vec<u8>,
        image_path: Option<String>,
    ) -> Result<bool> {
        if !self.vision_embed {
            return Ok(false);
        }
        let vec = match crate::vision::embed_image_for_memory(image_bytes).await {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(
                    "index_image: visual embed failed ({e}) — caption stored, image not indexed"
                );
                return Ok(false);
            }
        };
        let storage = self.storage.read().await;
        storage
            .vector
            .store_vision_embedding(memory_id, &vec, image_path.as_deref())
            .await?;
        if vec.len() == crate::config::EMBEDDING_DIM {
            let existing = storage
                .sqlite
                .get_embeddings_by_ids(
                    std::slice::from_ref(memory_id),
                    crate::config::EMBEDDING_DIM,
                )
                .await
                .unwrap_or_default();
            if !existing.contains_key(memory_id) {
                let _ = storage.vector.store_raw_embedding(memory_id, &vec).await;
            }
        }
        Ok(true)
    }

    /// Visual recall: rank stored images by a text or image query in `384d` `VL-JEPA` BGE space
    /// (or `512d` `CLIP` shared space), scope-filtered. Falls back to caption/FTS recall over
    /// `vision`-tagged memories when visual embedding is off or no images are indexed yet.
    pub async fn search_vision(
        &self,
        query: VisionQuery,
        k: usize,
        scope: VisibilityScope,
    ) -> Result<Vec<VisionHit>> {
        if k == 0 {
            return Ok(vec![]);
        }
        let k = k.min(200);
        if self.vision_embed {
            // I4 (`D18`): when `384d` `VL-JEPA` is active on a text query, query `vision_embeddings`
            // directly with the `384d` BGE text vector first (zero second `CLIP` text-tower pass!).
            if let VisionQuery::Text(ref t) = query {
                if crate::vision::is_vl_jepa_active().await {
                    if let Some(bge_q) = self.embed_lockfree(t).await {
                        let storage = self.storage.read().await;
                        let (scope_sql, scope_params) = scope.sql_filter();
                        let cands = storage
                            .vector
                            .vision_search(&bge_q, k.saturating_mul(3), scope_sql, &scope_params)
                            .await?;
                        if !cands.is_empty() {
                            let ids: Vec<MemoryId> =
                                cands.iter().map(|(id, _, _)| id.clone()).collect();
                            let nodes = storage.sqlite.get_memories_by_ids(&ids, &scope).await?;
                            let node_map: HashMap<MemoryId, MemoryNode> =
                                nodes.into_iter().map(|n| (n.id.clone(), n)).collect();
                            let mut hits: Vec<VisionHit> = cands
                                .into_iter()
                                .filter_map(|(id, sim, path)| {
                                    node_map.get(&id).map(|n| VisionHit {
                                        memory: n.clone(),
                                        score: sim,
                                        image_path: path,
                                    })
                                })
                                .collect();
                            hits.truncate(k);
                            if !hits.is_empty() {
                                return Ok(hits);
                            }
                        }
                    }
                }
            }

            let qvec = match &query {
                VisionQuery::Text(t) => crate::vision::clip_embed_text(t.clone()).await,
                VisionQuery::Image(b) => crate::vision::embed_image_for_memory(b.clone()).await,
            };
            match qvec {
                Ok(qvec) => {
                    let storage = self.storage.read().await;
                    let (scope_sql, scope_params) = scope.sql_filter();
                    let cands = storage
                        .vector
                        .vision_search(&qvec, k.saturating_mul(3), scope_sql, &scope_params)
                        .await?;
                    if !cands.is_empty() {
                        let ids: Vec<MemoryId> =
                            cands.iter().map(|(id, _, _)| id.clone()).collect();
                        let nodes = storage.sqlite.get_memories_by_ids(&ids, &scope).await?;
                        let node_map: HashMap<MemoryId, MemoryNode> =
                            nodes.into_iter().map(|n| (n.id.clone(), n)).collect();
                        // cands are already similarity-sorted; keep that order, drop
                        // out-of-scope ids, take k.
                        let mut hits: Vec<VisionHit> = cands
                            .into_iter()
                            .filter_map(|(id, sim, path)| {
                                node_map.get(&id).map(|n| VisionHit {
                                    memory: n.clone(),
                                    score: sim,
                                    image_path: path,
                                })
                            })
                            .collect();
                        hits.truncate(k);
                        return Ok(hits);
                    }
                    // No images indexed yet → fall through to caption recall.
                }
                Err(e) => {
                    tracing::warn!("search_vision: CLIP embed failed ({e}) — caption fallback")
                }
            }
        }

        // PF-09 (`J4`): when CLIP text ONNX is disabled or unavailable, project the
        // 384-dim BGE text query embedding into 512-dim CLIP space via `vision_bridge_v1`.
        if let VisionQuery::Text(ref t) = query {
            if let Some(text_emb) = self.embed_lockfree(t).await {
                let bridged = self
                    .search_vision_with_text_embedding(&text_emb, k, &scope)
                    .await?;
                if !bridged.is_empty() {
                    return Ok(bridged);
                }
            }
        }

        // Fallback: semantic recall over vision-tagged captions (text query only).
        // M-11: use `recall_readonly` for the over-fetch and reinforce ONLY the
        // `vision`-tagged hits actually returned.
        let qtext = match query {
            VisionQuery::Text(t) => t,
            VisionQuery::Image(_) => return Ok(vec![]),
        };
        let recalled = self
            .recall_readonly(&qtext, k.saturating_mul(3), scope)
            .await?;
        let mut hits: Vec<VisionHit> = recalled
            .into_iter()
            .filter(|(n, _, _)| n.tags.iter().any(|t| t == "vision"))
            .take(k)
            .map(|(n, score, _)| VisionHit {
                memory: n,
                score,
                image_path: None,
            })
            .collect();
        if !hits.is_empty() {
            let mut refs: Vec<&mut MemoryNode> = hits.iter_mut().map(|h| &mut h.memory).collect();
            self.reinforce_nodes_mut(&mut refs).await?;
        }
        Ok(hits)
    }

    /// Project a 384-dim BGE text vector into visual modality space (`512d` CLIP or
    /// `1536d` `[CLS ; mean_patch]`) via `vision_bridge_v1` and rank stored `vision_embeddings`
    /// within `scope` (`PF-09`, `J4`, `P0`, `D19`).
    pub async fn search_vision_with_text_embedding(
        &self,
        raw_text_emb: &[f32],
        k: usize,
        scope: &VisibilityScope,
    ) -> Result<Vec<VisionHit>> {
        if k == 0 || !self.jepa_config.enabled {
            return Ok(vec![]);
        }
        let Some(bridge_st) = self.jepa_snapshot().ready_vision_bridge(4) else {
            return Ok(vec![]);
        };
        if raw_text_emb.len() != bridge_st.model.hub_dim() {
            return Ok(vec![]);
        }
        let Some(unit_text) = crate::jepa::l2_normalize_checked(raw_text_emb) else {
            return Ok(vec![]);
        };
        let clip_query = bridge_st.model.project_from_hub(&unit_text);

        let storage = self.storage.read().await;
        let (scope_sql, scope_params) = scope.sql_filter();
        let cands = storage
            .vector
            .vision_search(&clip_query, k.saturating_mul(3), scope_sql, &scope_params)
            .await?;
        if cands.is_empty() {
            return Ok(vec![]);
        }
        let ids: Vec<MemoryId> = cands.iter().map(|(id, _, _)| id.clone()).collect();
        let nodes = storage.sqlite.get_memories_by_ids(&ids, scope).await?;
        let node_map: HashMap<MemoryId, MemoryNode> =
            nodes.into_iter().map(|n| (n.id.clone(), n)).collect();
        let mut hits: Vec<VisionHit> = cands
            .into_iter()
            .filter_map(|(id, sim, path)| {
                node_map.get(&id).map(|n| VisionHit {
                    memory: n.clone(),
                    score: sim,
                    image_path: path,
                })
            })
            .collect();
        hits.truncate(k);
        Ok(hits)
    }

    /// Lock-free bidirectional forward projection `Vision -> Semantic Hub` (`384d`) via
    /// the orthonormal `StiefelBridge` in `vision_bridge_v1` (`Slice P0`, `CHARTER.md` `D19`).
    pub fn project_vision_to_hub(&self, raw_vision_emb: &[f32]) -> Option<Vec<f32>> {
        if !self.jepa_config.enabled {
            return None;
        }
        let bridge_st = self.jepa_snapshot().ready_vision_bridge(1)?;
        if raw_vision_emb.len() != bridge_st.model.modality_dim() {
            return None;
        }
        let unit_vis = crate::jepa::l2_normalize_checked(raw_vision_emb)?;
        bridge_st.model.project_to_hub(&unit_vis)
    }

    /// Lock-free forward projection `Audio-JEPA -> Semantic Hub` (`384d`, `Slice P3`, `D19`).
    pub fn project_audio_to_hub(&self, raw_audio_emb: &[f32]) -> Option<Vec<f32>> {
        if !self.jepa_config.enabled {
            return None;
        }
        let st = self.jepa_snapshot().ready_audio_bridge()?;
        if raw_audio_emb.len() != st.bridge.in_dim {
            return None;
        }
        let unit = crate::jepa::l2_normalize_checked(raw_audio_emb)?;
        Some(st.bridge.project_to_hub(&unit))
    }

    /// Lock-free forward projection `MTS-JEPA -> Semantic Hub` (`384d`, `Slice P3`, `D19`).
    pub fn project_soma_to_hub(&self, raw_soma_emb: &[f32]) -> Option<Vec<f32>> {
        if !self.jepa_config.enabled {
            return None;
        }
        let st = self.jepa_snapshot().ready_soma_bridge()?;
        if raw_soma_emb.len() != st.bridge.in_dim {
            return None;
        }
        let unit = crate::jepa::l2_normalize_checked(raw_soma_emb)?;
        Some(st.bridge.project_to_hub(&unit))
    }

    /// Backfill vector embeddings for memories that have none (`M-02` lock-free).
    ///
    /// Releases `storage.read()` before running ONNX batch inference on `spawn_blocking`
    /// so concurrent writers are never starved across a multi-thousand-row backfill.
    pub async fn backfill_embeddings(&self, limit: usize) -> Result<(usize, usize)> {
        let (embedder, missing) = {
            let storage = self.storage.read().await;
            let Some(emb) = storage.vector.embedder_handle() else {
                anyhow::bail!(
                    "no embedder loaded — backfill requires embeddings enabled \
                     (CEREBRO_EMBED_MODEL must not be empty)"
                );
            };
            let list = storage.sqlite.list_missing_embeddings(limit).await?;
            (emb, list)
        };

        let found = missing.len();
        let mut embedded = 0usize;
        let batch_size = self.brain_tier.ingest_micro_batch().max(1);
        let yield_batches = self.brain_tier.yield_between_batches();

        for chunk in missing.chunks(batch_size) {
            let texts: Vec<String> = chunk.iter().map(|(_, c)| c.clone()).collect();
            let vectors = match embedder.embed_batch(texts).await {
                Ok(v) => v,
                Err(e) => {
                    tracing::warn!("backfill batch embed failed: {e}");
                    continue;
                }
            };

            let storage = self.storage.read().await;
            for ((id, _), vec) in chunk.iter().zip(vectors) {
                if vec.is_empty() {
                    tracing::warn!("backfill: empty vector produced for {}", id.0);
                    continue;
                }
                match storage.vector.store_raw_embedding(id, &vec).await {
                    Ok(()) => {
                        embedded += 1;
                        if embedded.is_multiple_of(50) {
                            tracing::info!("backfill: {embedded}/{found} embedded");
                        }
                    }
                    Err(e) => tracing::warn!("backfill: persist failed for {}: {e}", id.0),
                }
            }
            drop(storage);
            if yield_batches {
                tokio::task::yield_now().await;
            }
        }
        Ok((embedded, found))
    }

    /// Associate two existing memories with a typed link.
    ///
    /// Writes to SQLite first (source of truth), then mirrors into the graph.
    pub async fn associate(
        &self,
        _source: MemoryId,
        _target: MemoryId,
        link: AssociativeLink,
    ) -> Result<()> {
        if link.source_id == link.target_id {
            anyhow::bail!("associate: self-loop refused ({})", link.source_id.0);
        }
        let mut storage = self.storage.write().await;
        // Cross-process graph freshness (CB-003): without this, an id the
        // OTHER front-end just committed fails the existence guard below with
        // a false "memory does not exist". Already under the write guard, so
        // refresh directly (no-op when nothing foreign was committed).
        storage.refresh_graph().await?;

        // C-RS-010: validate both endpoints exist (and are live) BEFORE writing,
        // so a typo'd/nonexistent id can't leave a dangling orphan row in `links`
        // that the graph silently skips. The graph index is rebuilt from
        // non-deleted memories, so membership there == exists & not soft-deleted.
        if !storage.graph.index.contains_key(&link.source_id) {
            anyhow::bail!(
                "associate: source memory does not exist: {}",
                link.source_id.0
            );
        }
        if !storage.graph.index.contains_key(&link.target_id) {
            anyhow::bail!(
                "associate: target memory does not exist: {}",
                link.target_id.0
            );
        }

        storage.sqlite.insert_link(&link).await?;
        if let Err(e) = storage.graph.add_edge(link) {
            tracing::warn!("associate: graph edge not added — {e}");
        }
        Ok(())
    }
}

/// Whether CLIP visual embedding is active. Default (env unset / `auto`): follow
/// text-embeddings — on for Micro+ (`CEREBRO_EMBED_MODEL` set), off for Nano
/// (empty), keeping the tier ladder automatic and CLIP's ~350 MB model off the
/// smallest boards. `CEREBRO_VISION_EMBED=off` force-disables; any other value
/// (`on` / a model name) force-enables. The model itself lazy-loads on first use,
/// so an enabled node that never does visual recall pays nothing.
fn vision_embed_enabled(config: &Config) -> bool {
    match std::env::var("CEREBRO_VISION_EMBED") {
        Err(_) => !config.embed_model.is_empty(),
        Ok(v) => match v.trim().to_lowercase().as_str() {
            "" | "off" | "0" | "false" | "no" => false,
            "auto" => !config.embed_model.is_empty(),
            _ => true,
        },
    }
}

async fn load_jepa_registry_from_sqlite(
    sqlite: &crate::storage::SqliteStore,
    jepa_config: &crate::config::JepaConfig,
) -> crate::jepa::JepaRegistry {
    if !jepa_config.enabled {
        return crate::jepa::JepaRegistry::disabled();
    }
    let mut reg = crate::jepa::JepaRegistry {
        enabled: true,
        associative: None,
        cerebellum: None,
        vision_bridge: None,
        audio_bridge: None,
        soma_bridge: None,
    };
    match sqlite
        .load_jepa_model(crate::jepa::MODEL_KEY_ASSOCIATIVE)
        .await
    {
        Ok(Some(rec)) => {
            if rec.embed_model_id != jepa_config.embed_model_id {
                tracing::warn!(
                    "jepa_models '{}' embed_model_id '{}' != active '{}' — ignoring stale weights until next Dream training",
                    rec.model_key,
                    rec.embed_model_id,
                    jepa_config.embed_model_id
                );
            } else {
                match crate::jepa::AssociativeJepaState::from_record(&rec) {
                    Ok(state) => reg.associative = Some(Arc::new(state)),
                    Err(e) => {
                        tracing::warn!("failed to decode jepa_models '{}': {e}", rec.model_key)
                    }
                }
            }
        }
        Ok(None) => {}
        Err(e) => tracing::warn!("failed to query jepa_models: {e}"),
    }

    if let Ok(Some(rec)) = sqlite
        .load_jepa_model(crate::jepa::MODEL_KEY_CEREBELLUM)
        .await
    {
        if rec.embed_model_id == jepa_config.embed_model_id {
            match crate::jepa::CerebellumJepaState::from_record(&rec) {
                Ok(state) => reg.cerebellum = Some(Arc::new(state)),
                Err(e) => tracing::warn!("failed to decode jepa_models '{}': {e}", rec.model_key),
            }
        }
    }

    if let Ok(Some(rec)) = sqlite
        .load_jepa_model(crate::jepa::MODEL_KEY_VISION_BRIDGE)
        .await
    {
        if rec.embed_model_id == jepa_config.embed_model_id {
            match crate::jepa::VisionBridgeJepaState::from_record(&rec) {
                Ok(state) => reg.vision_bridge = Some(Arc::new(state)),
                Err(e) => tracing::warn!("failed to decode jepa_models '{}': {e}", rec.model_key),
            }
        }
    }

    if let Ok(Some(rec)) = sqlite
        .load_jepa_model(crate::jepa::MODEL_KEY_AUDIO_BRIDGE)
        .await
    {
        if rec.embed_model_id == jepa_config.embed_model_id {
            match crate::jepa::StiefelBridgeJepaState::from_record(&rec) {
                Ok(state) => reg.audio_bridge = Some(Arc::new(state)),
                Err(e) => tracing::warn!("failed to decode jepa_models '{}': {e}", rec.model_key),
            }
        }
    }

    if let Ok(Some(rec)) = sqlite
        .load_jepa_model(crate::jepa::MODEL_KEY_SOMA_BRIDGE)
        .await
    {
        if rec.embed_model_id == jepa_config.embed_model_id {
            match crate::jepa::StiefelBridgeJepaState::from_record(&rec) {
                Ok(state) => reg.soma_bridge = Some(Arc::new(state)),
                Err(e) => tracing::warn!("failed to decode jepa_models '{}': {e}", rec.model_key),
            }
        }
    }
    reg
}

/// Union of scope-visible Hop-0 seeds and post-spread activated vertices (`T2`, `D5`),
/// retaining `max(seed_sim, spread_act)` per `NodeIndex` with zero SQLite I/O.
fn collect_visible_active_vertices(
    seeds: &[(NodeIndex, f32)],
    activated: &HashMap<NodeIndex, f32>,
    visible_nodes: &HashMap<NodeIndex, bool>,
) -> Vec<(NodeIndex, f32)> {
    let mut map: HashMap<NodeIndex, f32> = HashMap::with_capacity(activated.len() + seeds.len());
    for &(idx, sim) in seeds {
        if visible_nodes.get(&idx).copied().unwrap_or(false) {
            let e = map.entry(idx).or_insert(0.0);
            if sim > *e {
                *e = sim;
            }
        }
    }
    for (&idx, &act) in activated {
        if visible_nodes.get(&idx).copied().unwrap_or(false) {
            let e = map.entry(idx).or_insert(0.0);
            if act > *e {
                *e = act;
            }
        }
    }
    map.into_iter().collect()
}

#[cfg(test)]
mod sp2_tests {
    use super::*;
    use base64::Engine as _;

    #[tokio::test]
    async fn bundle_and_persist_episode_precession_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Config {
            db_path: dir.path().join("sp2.db"),
            embed_model: String::new(),
            anthropic_key: None,
        };
        let spinor_cfg = crate::config::SpinorConfig {
            precession: true,
            ..crate::config::SpinorConfig::default()
        };
        let cortex = CerebroCortex::new(cfg)
            .await
            .unwrap()
            .with_spinor_config(spinor_cfg);
        let scope = VisibilityScope::global();

        let node_a = cortex
            .remember_with_visibility(
                "Step A: compile Rust crate".to_string(),
                Some(crate::types::MemoryType::Episodic),
                None,
                Some(0.8),
                scope.clone(),
                Some(crate::types::Visibility::Shared),
            )
            .await
            .unwrap();
        let node_b = cortex
            .remember_with_visibility(
                "Step B: deploy release binary".to_string(),
                Some(crate::types::MemoryType::Episodic),
                None,
                Some(0.8),
                scope.clone(),
                Some(crate::types::Visibility::Shared),
            )
            .await
            .unwrap();
        let id_a = node_a.id.clone();
        let id_b = node_b.id.clone();
        let mut emb_a: Vec<f32> = (0..crate::config::EMBEDDING_DIM)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let mut emb_b: Vec<f32> = (0..crate::config::EMBEDDING_DIM)
            .map(|i| ((i as f32) * 0.29 + 1.1).cos())
            .collect();
        let na: f32 = emb_a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = emb_b.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut emb_a {
            *x /= na;
        }
        for x in &mut emb_b {
            *x /= nb;
        }

        {
            let storage = cortex.storage.read().await;
            storage
                .vector
                .store_raw_embedding(&id_a, &emb_a)
                .await
                .unwrap();
            storage
                .vector
                .store_raw_embedding(&id_b, &emb_b)
                .await
                .unwrap();
            storage
                .sqlite
                .create_episode("ep-ab", Some("A then B"), None, None)
                .await
                .unwrap();
            storage
                .sqlite
                .add_episode_step("ep-ab", 0, "first A", Some(&id_a.0))
                .await
                .unwrap();
            storage
                .sqlite
                .add_episode_step("ep-ab", 1, "then B", Some(&id_b.0))
                .await
                .unwrap();
            storage.sqlite.end_episode("ep-ab", None).await.unwrap();

            storage
                .sqlite
                .create_episode("ep-ba", Some("B then A"), None, None)
                .await
                .unwrap();
            storage
                .sqlite
                .add_episode_step("ep-ba", 0, "first B", Some(&id_b.0))
                .await
                .unwrap();
            storage
                .sqlite
                .add_episode_step("ep-ba", 1, "then A", Some(&id_a.0))
                .await
                .unwrap();
            storage.sqlite.end_episode("ep-ba", None).await.unwrap();
        }

        let z_ab = cortex
            .bundle_and_persist_episode_precession("ep-ab", &scope)
            .await
            .unwrap()
            .expect("bundled ep-ab");
        let z_ba = cortex
            .bundle_and_persist_episode_precession("ep-ba", &scope)
            .await
            .unwrap()
            .expect("bundled ep-ba");

        let cos = crate::storage::vector::cosine(&z_ab, &z_ba);
        assert!(
            cos < 0.86,
            "expected persisted AB vs BA cosine < 0.86, got {cos}"
        );

        let storage = cortex.storage.read().await;
        let ep_raw = storage
            .sqlite
            .get_episode_raw("ep-ab")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ep_raw["metadata"]["precession_v1"], true);
        assert_eq!(ep_raw["metadata"]["precession_steps"], 2);
        let b64 = ep_raw["metadata"]["precession_vec_b64"].as_str().unwrap();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .unwrap();
        assert_eq!(bytes.len(), crate::config::EMBEDDING_DIM * 4);
    }
}
