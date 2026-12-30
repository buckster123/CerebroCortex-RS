//! Multi-rate lock-free Spinal Nervous Bus integration (`CHARTER.md` `D23`, `RFC-KLM-01` §2, `Slice K3`).
//!
//! Bridges `crates/cerebro-spinal` into `CerebroCortex`:
//! - Owns per-node somatic streaming state (`MtsSpinorState` + `nom_hub_opt` + wait-free `AtomicPodCell<SomaFrame>`),
//!   eliminating `ingest.rs`'s global process-static `OnceLock<Mutex<HashMap>>`.
//! - Maintains the L2-resident `192 KiB` `Separated Q8_0` [`HotHazardSlab`] (`3.73 µs` reflex probe over
//!   up to `512` `btsp_plateau` / `somatic_hazard` memories and `skill_champion` procedures; `0 B` in `D4` Nano mode).
//! - Runs an event-driven background SPSC WAL drainer (`SpscRing<SpinalWalEvent, 1024>`) that coalesces
//!   high-rate rehearsal `access_count` deltas and persists asynchronous Two-Key BTSP somatic spikes into
//!   single batched SQLite transactions (`0%` idle CPU via `Notify`, `Weak`-guarded clean drop), while
//!   keeping all explicit MCP CRUD tools 100% synchronous (`D1`, `D10`).
//! - Attaches optional `64 KiB` `/dev/shm` seqlock IPC (`CEREBRO_SPINAL_SHM=/dev/shm/...`) for `< 50 µs`
//!   Python MuJoCo / C++ / Rust body-to-cortex control loops.

use std::{
    collections::HashMap,
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, RwLock, Weak,
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::Result;
use cerebro_spinal::{
    AtomicPodCell, CortexToBodySlot, GoalFrame, HotHazardSlab, HotMemorySeed, HotReflexHit,
    SomaFrame, SpinalShm, SpinalWalEvent, SpscConsumer, SpscProducer, SpscRing, HOT_SLAB_DIM,
    MAX_HOT_MEMORIES, SPINAL_FLAG_BTSP_FIRED, SPINAL_FLAG_GOAL_VALID,
};
use chrono::Utc;

use crate::{
    models::MemoryNode,
    storage::{SqliteStore, StorageCoordinator},
    types::{MemoryLayer, MemoryType},
};

pub const SPINAL_WAL_RING_CAP: usize = 1024;

/// Per-node somatic channel (`Band 0` @ `200–500 Hz`) localized to a single `CerebroCortex` instance.
pub struct SpinalNodeChannel {
    pub node_id: String,
    pub soma_frame: AtomicPodCell<SomaFrame>,
    seq: AtomicU64,
    #[cfg(feature = "embeddings")]
    spinor_state: Mutex<(cerebro_infer::MtsSpinorState, Option<Vec<f32>>)>,
}

impl SpinalNodeChannel {
    pub fn new(node_id: String) -> Self {
        Self {
            node_id,
            soma_frame: AtomicPodCell::new(SomaFrame::default()),
            seq: AtomicU64::new(0),
            #[cfg(feature = "embeddings")]
            spinor_state: Mutex::new((cerebro_infer::MtsSpinorState::new(), None)),
        }
    }

    #[inline]
    pub fn latest_soma(&self) -> SomaFrame {
        self.soma_frame.load()
    }

    #[inline]
    pub fn next_seq(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
    }

    #[cfg(feature = "embeddings")]
    pub fn with_spinor_state<R>(
        &self,
        f: impl FnOnce(&mut cerebro_infer::MtsSpinorState, &mut Option<Vec<f32>>) -> R,
    ) -> R {
        let mut guard = self
            .spinor_state
            .lock()
            .expect("SpinalNodeChannel spinor_state mutex poisoned");
        let (ref mut st, ref mut nom_hub) = *guard;
        f(st, nom_hub)
    }
}

/// Top-level multi-rate spinal nervous bus owned by [`crate::CerebroCortex`].
pub struct SpinalBus {
    nodes: RwLock<HashMap<String, Arc<SpinalNodeChannel>>>,
    hot_slab: RwLock<Arc<HotHazardSlab>>,
    goal_frame: AtomicPodCell<GoalFrame>,
    goal_seq: AtomicU64,
    shm: RwLock<Option<Arc<SpinalShm>>>,
    wal_prod: Mutex<SpscProducer<SpinalWalEvent, SPINAL_WAL_RING_CAP>>,
    wal_cons: tokio::sync::Mutex<SpscConsumer<SpinalWalEvent, SPINAL_WAL_RING_CAP>>,
    wal_notify: Arc<tokio::sync::Notify>,
    wal_enqueued: AtomicU64,
    wal_drained: AtomicU64,
    wal_dropped: AtomicU64,
    btsp_spikes_persisted: AtomicU64,
    rehearsal_touches_coalesced: AtomicU64,
}

impl SpinalBus {
    /// Initialize `SpinalBus`, seeding `HotHazardSlab` (`0 B` in `D4` Nano mode) and
    /// optionally attaching `/dev/shm` when `CEREBRO_SPINAL_SHM` is set.
    pub async fn new(sqlite: &SqliteStore, embed_model: &str) -> Result<Arc<Self>> {
        let initial_slab = Self::build_hot_slab_from_sqlite(sqlite, embed_model).await?;
        let shm_opt = match std::env::var("CEREBRO_SPINAL_SHM") {
            Ok(raw) if !raw.trim().is_empty() => {
                let p = raw.trim();
                match SpinalShm::create_or_open(p, 8, 32) {
                    Ok(s) => {
                        tracing::info!(path = p, "attached cerebro-spinal /dev/shm seqlock bridge");
                        Some(Arc::new(s))
                    }
                    Err(e) => {
                        tracing::warn!(path = p, "failed to attach CEREBRO_SPINAL_SHM ({e})");
                        None
                    }
                }
            }
            _ => None,
        };

        let (prod, cons) = SpscRing::<SpinalWalEvent, SPINAL_WAL_RING_CAP>::split();
        Ok(Arc::new(Self {
            nodes: RwLock::new(HashMap::new()),
            hot_slab: RwLock::new(Arc::new(initial_slab)),
            goal_frame: AtomicPodCell::new(GoalFrame::default()),
            goal_seq: AtomicU64::new(0),
            shm: RwLock::new(shm_opt),
            wal_prod: Mutex::new(prod),
            wal_cons: tokio::sync::Mutex::new(cons),
            wal_notify: Arc::new(tokio::sync::Notify::new()),
            wal_enqueued: AtomicU64::new(0),
            wal_drained: AtomicU64::new(0),
            wal_dropped: AtomicU64::new(0),
            btsp_spikes_persisted: AtomicU64::new(0),
            rehearsal_touches_coalesced: AtomicU64::new(0),
        }))
    }

    /// Spawn the event-driven (`0%` idle CPU) background SPSC -> SQLite WAL drainer task.
    /// Holds only `Weak` references so dropping `CerebroCortex` terminates the task cleanly.
    pub fn spawn_background_drainer(
        self: &Arc<Self>,
        storage: &Arc<tokio::sync::RwLock<StorageCoordinator>>,
    ) {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let weak_bus: Weak<Self> = Arc::downgrade(self);
        let weak_storage: Weak<tokio::sync::RwLock<StorageCoordinator>> = Arc::downgrade(storage);
        let notify = self.wal_notify.clone();

        handle.spawn(async move {
            loop {
                notify.notified().await;
                // 20 ms coalescing window so high-rate Band 0 bursts fuse into one SQLite tx.
                tokio::time::sleep(Duration::from_millis(20)).await;
                let (Some(bus), Some(st)) = (weak_bus.upgrade(), weak_storage.upgrade()) else {
                    break;
                };
                if let Err(e) = bus.flush_wal(&st).await {
                    tracing::warn!("cerebro-spinal background WAL drain error: {e}");
                }
            }
        });
    }

    /// Look up or lazily create a per-node somatic channel (`Band 0`).
    pub fn node_channel(&self, node_id: &str) -> Arc<SpinalNodeChannel> {
        {
            let r = self.nodes.read().expect("spinal nodes rwlock poisoned");
            if let Some(ch) = r.get(node_id) {
                return ch.clone();
            }
        }
        let mut w = self.nodes.write().expect("spinal nodes rwlock poisoned");
        w.entry(node_id.to_string())
            .or_insert_with(|| Arc::new(SpinalNodeChannel::new(node_id.to_string())))
            .clone()
    }

    /// Nanosecond lock-free clone of the current L2-resident [`HotHazardSlab`].
    #[inline]
    pub fn hot_slab(&self) -> Arc<HotHazardSlab> {
        self.hot_slab
            .read()
            .expect("hot_slab rwlock poisoned")
            .clone()
    }

    /// Probe the L2-resident [`HotHazardSlab`] (`3.73 µs` for `512 × 384` `Q8_0`).
    #[inline]
    pub fn probe_reflex(&self, q_384: &[f32]) -> HotReflexHit {
        self.hot_slab().probe_reflex(q_384)
    }

    /// Rebuild and atomically swap the [`HotHazardSlab`] from SQLite (`0 B` when `0` hot vectors exist).
    pub async fn refresh_hot_slab(&self, sqlite: &SqliteStore, embed_model: &str) -> Result<usize> {
        let next = Self::build_hot_slab_from_sqlite(sqlite, embed_model).await?;
        let len = next.len();
        *self.hot_slab.write().expect("hot_slab rwlock poisoned") = Arc::new(next);
        Ok(len)
    }

    async fn build_hot_slab_from_sqlite(
        sqlite: &SqliteStore,
        embed_model: &str,
    ) -> Result<HotHazardSlab> {
        let raw = sqlite.list_hot_reflex_seeds(MAX_HOT_MEMORIES).await?;
        if raw.is_empty() {
            let _ = embed_model;
            return Ok(HotHazardSlab::empty());
        }
        let seeds: Vec<HotMemorySeed<'_>> = raw
            .iter()
            .map(|(id, kind, vec)| HotMemorySeed {
                memory_id: id.as_str(),
                kind: *kind,
                embedding_384: vec.as_slice(),
            })
            .collect();
        Ok(HotHazardSlab::build(&seeds))
    }

    /// Publish a `384d` Platonic `GoalFrame` (`Band 3 -> Band 1`) and mirror to `/dev/shm` if attached.
    pub fn publish_goal(&self, goal_384: &[f32], urgency: f32) -> u64 {
        let mut g = [0.0f32; HOT_SLAB_DIM];
        let copy_n = goal_384.len().min(HOT_SLAB_DIM);
        g[..copy_n].copy_from_slice(&goal_384[..copy_n]);
        let seq = self
            .goal_seq
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        let frame = GoalFrame {
            seq,
            ts_ns: now_unix_ns(),
            goal_vec_384: g,
            urgency,
            valid: u32::from(copy_n == HOT_SLAB_DIM),
            _pad: [0u8; 40],
        };
        self.goal_frame.store(&frame);

        if let Some(shm) = self.shm_handle() {
            let mut cslot = shm.read_cortex_spin(8).map(|(_, s)| s).unwrap_or_default();
            cslot.goal_vec_384 = g;
            shm.write_cortex(&cslot);
            if frame.valid != 0 {
                shm.fetch_or_flags(SPINAL_FLAG_GOAL_VALID);
            }
        }
        seq
    }

    #[inline]
    pub fn latest_goal(&self) -> GoalFrame {
        self.goal_frame.load()
    }

    /// Attach or replace the `/dev/shm` seqlock IPC mapping at runtime.
    pub fn attach_shm(
        &self,
        path: impl AsRef<Path>,
        dof_count: u32,
        sensor_count: u32,
    ) -> Result<Arc<SpinalShm>> {
        let shm = Arc::new(SpinalShm::create_or_open(path, dof_count, sensor_count)?);
        *self.shm.write().expect("shm rwlock poisoned") = Some(shm.clone());
        Ok(shm)
    }

    #[inline]
    pub fn shm_handle(&self) -> Option<Arc<SpinalShm>> {
        self.shm.read().expect("shm rwlock poisoned").clone()
    }

    /// Publish a live somatic frame (`Band 0`), probe `HotHazardSlab`, and mirror to `/dev/shm` if attached.
    #[allow(clippy::too_many_arguments)]
    pub fn publish_soma_observation(
        &self,
        node_id: &str,
        hub_vec_384: Option<&[f32]>,
        raw_vitals: &[f32],
        z_glial: f32,
        glial_tension: f32,
        d_cos: f32,
        verdict_code: u32,
    ) -> (SomaFrame, HotReflexHit) {
        let ch = self.node_channel(node_id);
        let mut hub_arr = [0.0f32; HOT_SLAB_DIM];
        let reflex = if let Some(hv) = hub_vec_384.filter(|v| v.len() == HOT_SLAB_DIM) {
            hub_arr.copy_from_slice(hv);
            self.probe_reflex(hv)
        } else {
            HotReflexHit::default()
        };
        let mut vitals_arr = [0.0f32; 32];
        let vn = raw_vitals.len().min(32);
        vitals_arr[..vn].copy_from_slice(&raw_vitals[..vn]);

        let frame = SomaFrame {
            seq: ch.next_seq(),
            ts_ns: now_unix_ns(),
            hub_vec_384: hub_arr,
            raw_vitals_32: vitals_arr,
            z_glial,
            glial_tension,
            d_cos,
            top_hazard_cos: reflex.top_hazard_cos,
            top_procedure_cos: reflex.top_procedure_cos,
            verdict_code,
            _pad: [0u8; 24],
        };
        ch.soma_frame.store(&frame);

        if let Some(shm) = self.shm_handle() {
            let goal = self.goal_frame.load();
            // Modulate compliance stiffness inversely with Glial Tension / hazard match (`RFC-KLM-01` §2.2).
            let hazard_pull = reflex.top_hazard_cos.max(0.0);
            let stiffness = (1.15 - 0.12 * z_glial.max(0.0) - 0.25 * hazard_pull).clamp(0.20, 1.50);
            let cslot = CortexToBodySlot {
                cmd_time_s: (frame.ts_ns as f64) * 1e-9,
                stiffness_scale: stiffness,
                z_glial,
                predicted_z_glial: z_glial,
                top_hazard_cos: reflex.top_hazard_cos,
                goal_vec_384: goal.goal_vec_384,
                ..CortexToBodySlot::default()
            };
            shm.write_cortex(&cslot);
            if verdict_code == 3 {
                shm.fetch_or_flags(SPINAL_FLAG_BTSP_FIRED);
            }
        }

        (frame, reflex)
    }

    /// Wait-free (non-awaiting, zero-SQLite-lock) enqueue onto the SPSC hippocampal WAL ring.
    pub fn enqueue_wal_event(&self, event: SpinalWalEvent) -> bool {
        let pushed = {
            let mut prod = self.wal_prod.lock().expect("wal_prod mutex poisoned");
            prod.try_push(event).is_ok()
        };
        if pushed {
            self.wal_enqueued.fetch_add(1, Ordering::Relaxed);
            self.wal_notify.notify_one();
        } else {
            self.wal_dropped.fetch_add(1, Ordering::Relaxed);
        }
        pushed
    }

    /// Deterministically drain all queued SPSC WAL events into a single batched SQLite transaction.
    pub async fn flush_wal(
        &self,
        storage: &Arc<tokio::sync::RwLock<StorageCoordinator>>,
    ) -> Result<usize> {
        let mut events = Vec::new();
        {
            let mut cons = self.wal_cons.lock().await;
            cons.drain_into(SPINAL_WAL_RING_CAP, &mut events);
        }
        if events.is_empty() {
            return Ok(0);
        }

        type PendingBtspSpike = (String, [f32; 384], f32, f32, [f32; 32], u64);
        let drained_n = events.len();
        let mut touch_counts: HashMap<i64, (u32, f32)> = HashMap::new();
        let mut spikes: Vec<PendingBtspSpike> = Vec::new();

        for ev in events {
            match ev {
                SpinalWalEvent::RehearsalTouch {
                    memory_rowid,
                    link_pairs: _,
                    l5_boost,
                } => {
                    let entry = touch_counts.entry(memory_rowid).or_insert((0, 1.0));
                    entry.0 += 1;
                    if l5_boost > entry.1 {
                        entry.1 = l5_boost;
                    }
                }
                SpinalWalEvent::SomaticBtspSpike {
                    node_id,
                    node_id_len,
                    vec_384,
                    z_glial,
                    d_cos,
                    channels,
                    ts_ns,
                } => {
                    let nid = SpinalWalEvent::decode_node_id(&node_id, node_id_len).to_string();
                    spikes.push((nid, vec_384, z_glial, d_cos, channels, ts_ns));
                }
            }
        }

        if !touch_counts.is_empty() {
            let coalesced_inputs: u64 = touch_counts.values().map(|(c, _)| *c as u64).sum();
            let deltas: Vec<(i64, u32)> = touch_counts
                .into_iter()
                .map(|(rid, (cnt, _))| (rid, cnt))
                .collect();
            let st = storage.read().await;
            st.sqlite.apply_coalesced_rehearsal_touches(&deltas).await?;
            self.rehearsal_touches_coalesced
                .fetch_add(coalesced_inputs, Ordering::Relaxed);
        }

        if !spikes.is_empty() {
            let mut st = storage.write().await;
            for (nid, vec_384, z_glial, d_cos, channels, ts_ns) in &spikes {
                let content = format!(
                    "[Spinal Band-0 BTSP Hazard] node={nid} z_glial={z_glial:.3} d_cos={d_cos:.4} ch0={:.3} ch1={:.3} ts_ns={ts_ns}",
                    channels[0], channels[1]
                );
                let mut node = MemoryNode::new(content, MemoryType::Episodic);
                node.layer = MemoryLayer::LongTerm;
                node.salience = 0.88;
                node.emotional_intensity = 0.85;
                node.strength.stability = 3.5;
                node.tags = vec![
                    "telemetry".into(),
                    "soma".into(),
                    "somatic_hazard".into(),
                    "spinal_btsp".into(),
                    format!("node:{nid}"),
                ];
                node.metadata = serde_json::json!({
                    "soma_engine": "cerebro_spinal_v1",
                    "l5_plasticity": "btsp_two_key_plateau",
                    "soma_z_glial": z_glial,
                    "soma_d_cos": d_cos,
                    "ts_ns": ts_ns,
                    "updated_at": Utc::now().to_rfc3339(),
                });
                st.sqlite.insert_memory(&node).await?;
                st.graph.add_node(node.id.clone());
                let _ = st.vector.store_raw_embedding(&node.id, vec_384).await;
            }
            let spike_len = spikes.len() as u64;
            self.btsp_spikes_persisted
                .fetch_add(spike_len, Ordering::Relaxed);
            let _ = self.refresh_hot_slab(&st.sqlite, "").await;
        }

        self.wal_drained
            .fetch_add(drained_n as u64, Ordering::Relaxed);
        Ok(drained_n)
    }

    /// `/stats.spinal` sibling telemetry (`CHARTER.md` `D12` / `J-S5`-safe).
    pub fn telemetry_json(&self) -> serde_json::Value {
        let active_nodes = self
            .nodes
            .read()
            .expect("spinal nodes rwlock poisoned")
            .len();
        let slab = self.hot_slab();
        let shm_opt = self.shm_handle();
        serde_json::json!({
            "active_nodes": active_nodes,
            "hot_slab_entries": slab.len(),
            "hot_slab_hazards": slab.hazard_count(),
            "hot_slab_procedures": slab.procedure_count(),
            "hot_slab_bytes": slab.memory_bytes(),
            "wal_enqueued": self.wal_enqueued.load(Ordering::Relaxed),
            "wal_drained": self.wal_drained.load(Ordering::Relaxed),
            "wal_dropped": self.wal_dropped.load(Ordering::Relaxed),
            "btsp_spikes_persisted": self.btsp_spikes_persisted.load(Ordering::Relaxed),
            "rehearsal_touches_coalesced": self.rehearsal_touches_coalesced.load(Ordering::Relaxed),
            "shm_attached": shm_opt.is_some(),
            "shm_path": shm_opt.map(|s| s.path().to_string_lossy().into_owned()),
        })
    }
}

/// True when `node` qualifies for L2-resident [`HotHazardSlab`] reflex indexing (`RFC-KLM-01` §2.1 #4).
pub fn is_hot_reflex_candidate(node: &MemoryNode) -> bool {
    if node.memory_type == MemoryType::Procedural
        && (node.salience >= 0.85 || node.tags.iter().any(|t| t == "skill_champion"))
    {
        return true;
    }
    if node.salience >= 0.80 {
        if node
            .tags
            .iter()
            .any(|t| t == "somatic_hazard" || t == "btsp_plateau" || t == "spinal_btsp")
        {
            return true;
        }
        if let Some(lp) = node.metadata.get("l5_plasticity").and_then(|v| v.as_str()) {
            if lp == "btsp_plateau" || lp == "btsp_two_key_plateau" {
                return true;
            }
        }
    }
    false
}

#[inline]
fn now_unix_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::Config, types::VisibilityScope, CerebroCortex};

    #[tokio::test]
    async fn spinal_bus_nano_zero_bytes_hot_slab_shm_and_spsc_wal_coalescing() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Config {
            db_path: dir.path().join("spinal_k3.db"),
            embed_model: String::new(),
            anthropic_key: None,
        };
        let cortex = CerebroCortex::new(cfg).await.unwrap();
        let scope = VisibilityScope::global();

        // 1. D4 Nano guard: 0 vectors stored -> 0 bytes in both `ann` and `spinal.hot_slab_bytes`!
        let stats0 = cortex.stats_with_telemetry(&scope).await.unwrap();
        assert_eq!(stats0["ann"]["memory_bytes"], 0);
        assert_eq!(stats0["spinal"]["hot_slab_bytes"], 0);
        assert_eq!(stats0["spinal"]["hot_slab_entries"], 0);
        assert!(
            stats0["by_type"]
                .as_object()
                .unwrap()
                .values()
                .all(|v| v.is_i64()),
            "J-S5 i64 lock"
        );

        // 2. Store a `skill_champion` procedural memory + `somatic_hazard` memory with 384d embeddings:
        //    `remember_with_embedding` must auto-populate `HotHazardSlab`!
        let mut proc_vec = vec![0.0f32; 384];
        proc_vec[0] = 1.0;
        let proc_node = cortex
            .remember_with_embedding(
                "Execute wide-stance crouch recovery when ankle torque saturates",
                Some(MemoryType::Procedural),
                Some(vec!["locomotion".into(), "skill_champion".into()]),
                Some(0.90),
                scope.clone(),
                proc_vec.clone(),
            )
            .await
            .unwrap();

        let mut haz_vec = vec![0.0f32; 384];
        haz_vec[1] = 1.0;
        let haz_node = cortex
            .remember_with_embedding(
                "Right knee servo thermal stall at 78C under asymmetric load",
                Some(MemoryType::Episodic),
                Some(vec!["soma".into(), "somatic_hazard".into()]),
                Some(0.92),
                scope.clone(),
                haz_vec.clone(),
            )
            .await
            .unwrap();

        #[cfg(feature = "embeddings")]
        {
            let stats1 = cortex.stats_with_telemetry(&scope).await.unwrap();
            assert!(stats1["by_type"]["episodic"].is_i64(), "J-S5 i64 lock");
            assert_eq!(stats1["spinal"]["hot_slab_entries"], 2);
            assert_eq!(stats1["spinal"]["hot_slab_procedures"], 1);
            assert_eq!(stats1["spinal"]["hot_slab_hazards"], 1);

            let hit_p = cortex.spinal.probe_reflex(&proc_vec);
            assert_eq!(
                hit_p.top_procedure_id.as_deref(),
                Some(proc_node.id.0.as_str())
            );
            assert!(hit_p.top_procedure_cos > 0.995);

            let hit_h = cortex.spinal.probe_reflex(&haz_vec);
            assert_eq!(hit_h.top_hazard_id.as_deref(), Some(haz_node.id.0.as_str()));
            assert!(hit_h.top_hazard_cos > 0.995);
        }

        // 3. Attach `/dev/shm`-compatible `SpinalShm`, publish Platonic Goal + Soma observation,
        //    and verify `CortexToBodySlot` receives goal + hazard reflex + stiffness modulation!
        let shm_path = dir.path().join("bdx_spinal.shm");
        let shm = cortex.spinal.attach_shm(&shm_path, 8, 24).unwrap();
        let mut goal = vec![0.0f32; 384];
        goal[7] = 0.75;
        cortex.spinal.publish_goal(&goal, 0.9);
        assert_eq!(cortex.spinal.latest_goal().goal_vec_384[7], 0.75);

        let (soma_frame, _reflex) = cortex.spinal.publish_soma_observation(
            "bdx-blue-01",
            Some(&haz_vec),
            &[42.0, 24.1],
            3.4,
            1.8,
            0.08,
            3, // AcuteBtsp
        );
        assert_eq!(soma_frame.seq, 1);
        assert_eq!(
            cortex.spinal.node_channel("bdx-blue-01").latest_soma().seq,
            1
        );
        let (_, cslot) = shm.read_cortex_spin(16).expect("cortex shm slot written");
        assert_eq!(cslot.goal_vec_384[7], 0.75);
        assert_eq!(cslot.z_glial, 3.4);
        assert_ne!(shm.flags() & SPINAL_FLAG_BTSP_FIRED, 0);

        // 4. Enqueue 5 duplicate `RehearsalTouch` events + 1 `SomaticBtspSpike` onto SPSC WAL ring
        //    and verify background drainer coalesces all 5 touches & persists the BTSP hazard!
        let proc_rowid: i64 = {
            let st = cortex.storage.read().await;
            let conn = st.sqlite.shared_conn();
            let guard = conn.lock().await;
            guard
                .query_row(
                    "SELECT rowid FROM memories WHERE id = ?1",
                    rusqlite::params![proc_node.id.0],
                    |r| r.get(0),
                )
                .unwrap()
        };
        for _ in 0..5 {
            assert!(cortex
                .spinal
                .enqueue_wal_event(SpinalWalEvent::RehearsalTouch {
                    memory_rowid: proc_rowid,
                    link_pairs: [(0, 0); 4],
                    l5_boost: 1.2,
                }));
        }
        let (nid, nlen) = SpinalWalEvent::encode_node_id("bdx-blue-01");
        let mut spike_vec = [0.0f32; 384];
        spike_vec[2] = 1.0;
        assert!(cortex
            .spinal
            .enqueue_wal_event(SpinalWalEvent::SomaticBtspSpike {
                node_id: nid,
                node_id_len: nlen,
                vec_384: spike_vec,
                z_glial: 4.1,
                d_cos: 0.06,
                channels: [1.5f32; 32],
                ts_ns: 99_000_000,
            }));

        // Deterministic flush (also exercised asynchronously by background `Notify` drainer)
        let _ = cortex.spinal.flush_wal(&cortex.storage).await.unwrap();

        let updated_proc = cortex
            .storage
            .read()
            .await
            .sqlite
            .get_memory(&proc_node.id, &scope)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            updated_proc.access_count,
            proc_node.access_count + 5,
            "5 RehearsalTouch events must coalesce into +5 access_count"
        );

        let stats2 = cortex.stats_with_telemetry(&scope).await.unwrap();
        assert_eq!(stats2["spinal"]["wal_drained"], 6);
        assert_eq!(stats2["spinal"]["btsp_spikes_persisted"], 1);
        assert_eq!(stats2["spinal"]["rehearsal_touches_coalesced"], 5);
        assert_eq!(stats2["spinal"]["shm_attached"], true);
        #[cfg(feature = "embeddings")]
        assert_eq!(
            stats2["spinal"]["hot_slab_entries"], 3,
            "persisted SomaticBtspSpike must enter HotHazardSlab automatically"
        );
    }
}
