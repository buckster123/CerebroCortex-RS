//! Lock-free `RabitqIndex` snapshot & SQLite `memories_ann` persistence bridge
//! (`CHARTER.md` `D1`, `D4`, `D5`, `D10`, `D23`; `RFC-KLM-01` §1.3).
//!
//! - Shared between [`crate::storage::SqliteStore`] and [`crate::storage::VectorStore`] via
//!   `Arc<std::sync::RwLock<Arc<ScopedAnnState>>>`.
//! - Vector search clones the `Arc<ScopedAnnState>` in nanoseconds and executes completely
//!   outside `tokio::sync::Mutex<rusqlite::Connection>`, applying `VisibilityScope` (`D5`)
//!   directly as a bitwise Stage-1a slot mask so out-of-scope private memories never starve `k`.
//! - In `D4` Nano tier (`--no-default-features`, or `CEREBRO_EMBED_MODEL=""` with `0` stored
//!   embeddings), allocates `0` index slab bytes.

#[cfg(feature = "embeddings")]
use std::{
    collections::HashMap,
    sync::{Arc, RwLock},
};

use anyhow::Result;
use rusqlite::Connection;
#[cfg(feature = "embeddings")]
use rusqlite::{params, OptionalExtension};

use crate::types::{AgentId, MemoryId, Visibility, VisibilityScope};

#[cfg(feature = "embeddings")]
const ANN_SCHEMA_VERSION: u32 = 1;
#[cfg(feature = "embeddings")]
const ANN_EMBED_BYTES: i64 = (cerebro_ann::DEFAULT_ANN_DIM * 4) as i64;

#[cfg(feature = "embeddings")]
#[derive(Clone, Debug)]
pub struct ScopedAnnState {
    pub index: cerebro_ann::RabitqIndex,
    /// `1` bit per slot iff `visibility == Visibility::Shared` (`0 B` in Nano empty mode).
    pub shared_bitmap: Vec<u64>,
    /// Per-slot `(Visibility, Option<String> agent_id)` (`0 B` in Nano empty mode).
    pub slot_meta: Vec<(Visibility, Option<String>)>,
    /// Per-owner slot list for `Private | Thread` rows so `for_agent` bitmap assembly is $O(P_{\text{agent}})$.
    pub owner_private_slots: HashMap<String, Vec<u32>>,
}

#[cfg(feature = "embeddings")]
impl ScopedAnnState {
    /// Zero-byte `D4` Nano-tier snapshot (`0` embeddings stored).
    pub fn nano_empty(data_version: i64) -> Self {
        let mut index = cerebro_ann::RabitqIndex::empty();
        index.set_data_version(data_version);
        Self {
            index,
            shared_bitmap: Vec::new(),
            slot_meta: Vec::new(),
            owner_private_slots: HashMap::new(),
        }
    }

    pub fn ensure_initialized(&mut self) -> Result<bool> {
        if !self.index.is_nano_empty() {
            return Ok(false);
        }
        let dv = self.index.data_version();
        let mut idx = cerebro_ann::RabitqIndex::new(cerebro_ann::DEFAULT_ANN_DIM)?;
        idx.set_data_version(dv);
        self.index = idx;
        Ok(true)
    }

    pub fn set_slot_scope(&mut self, slot: u32, visibility: Visibility, agent_id: Option<String>) {
        let s = slot as usize;
        if s >= self.slot_meta.len() {
            self.slot_meta.resize(s + 1, (Visibility::Shared, None));
        } else {
            let (old_vis, ref old_owner) = self.slot_meta[s];
            if matches!(old_vis, Visibility::Private | Visibility::Thread) {
                if let Some(ref owner) = old_owner {
                    if let Some(list) = self.owner_private_slots.get_mut(owner) {
                        list.retain(|&x| x != slot);
                    }
                }
            }
        }

        let w = s >> 6;
        if w >= self.shared_bitmap.len() {
            self.shared_bitmap.resize(w + 1, 0);
        }
        let mask = 1u64 << (s & 63);
        if visibility == Visibility::Shared {
            self.shared_bitmap[w] |= mask;
        } else {
            self.shared_bitmap[w] &= !mask;
            if let Some(ref owner) = agent_id {
                let list = self.owner_private_slots.entry(owner.clone()).or_default();
                if !list.contains(&slot) {
                    list.push(slot);
                }
            }
        }
        self.slot_meta[s] = (visibility, agent_id);
    }

    /// Search top-$k$ strictly within `scope` with `0` SQLite locks.
    pub fn search_scoped(
        &self,
        query_vec: &[f32],
        k: usize,
        scope: &VisibilityScope,
    ) -> Vec<(MemoryId, f32)> {
        if k == 0 || self.index.is_nano_empty() || self.index.live_count() == 0 {
            return Vec::new();
        }
        let hits = if !scope.shared_only && scope.agent_id.is_none() {
            // Unrestricted `global()` scope: scan `live_bitmap` directly!
            self.index.search(query_vec, k)
        } else {
            let live = self.index.live_bitmap();
            let mut mask = vec![0u64; live.len()];
            for (w, out_w) in mask.iter_mut().enumerate() {
                let sw = self.shared_bitmap.get(w).copied().unwrap_or(0);
                *out_w = live[w] & sw;
            }
            if !scope.shared_only {
                if let Some(ref caller) = scope.agent_id {
                    if let Some(priv_slots) = self.owner_private_slots.get(&caller.0) {
                        for &slot in priv_slots {
                            let w = (slot as usize) >> 6;
                            let bit = 1u64 << ((slot as usize) & 63);
                            if w < live.len() && (live[w] & bit) != 0 {
                                mask[w] |= bit;
                            }
                        }
                    }
                }
            }
            self.index.search_with_bitmap(query_vec, k, Some(&mask))
        };

        hits.into_iter()
            .map(|h| (MemoryId(h.memory_id), h.similarity.clamp(0.0, 1.0)))
            .collect()
    }
}

/// Thread-safe lock-free-read handle to the pure-Rust `RaBitQ + Separated Q8_0` index.
#[derive(Clone)]
pub struct AnnIndexHandle {
    #[cfg(feature = "embeddings")]
    state: Arc<RwLock<Arc<ScopedAnnState>>>,
}

impl AnnIndexHandle {
    /// Load persisted `memories_ann` rows or backfill from `memories.embedding` on open (`< 5 ms`).
    /// When `0` live `384d` embeddings exist, returns a `0`-byte Nano snapshot (`D4`).
    pub fn load_or_backfill_sync(conn: &mut Connection) -> Result<Self> {
        #[cfg(feature = "embeddings")]
        {
            let snap = load_or_backfill_state_from_conn(conn)?;
            Ok(Self {
                state: Arc::new(RwLock::new(Arc::new(snap))),
            })
        }
        #[cfg(not(feature = "embeddings"))]
        {
            let _ = conn;
            Ok(Self {})
        }
    }

    /// Reload snapshot from SQLite after a sibling process bumped `PRAGMA data_version` (`D10`).
    pub fn reload_from_conn(&self, conn: &mut Connection) -> Result<()> {
        #[cfg(feature = "embeddings")]
        {
            let snap = load_or_backfill_state_from_conn(conn)?;
            let mut guard = self.state.write().expect("ann rwlock poisoned");
            *guard = Arc::new(snap);
        }
        #[cfg(not(feature = "embeddings"))]
        {
            let _ = conn;
        }
        Ok(())
    }

    pub fn is_available(&self) -> bool {
        cfg!(feature = "embeddings")
    }

    pub fn telemetry_json(&self) -> serde_json::Value {
        #[cfg(feature = "embeddings")]
        {
            let snap = self.state.read().expect("ann rwlock poisoned").clone();
            let mut tel = snap.index.telemetry();
            if !snap.index.is_nano_empty() {
                tel.memory_bytes += snap.shared_bitmap.capacity() * 8
                    + snap.slot_meta.capacity()
                        * std::mem::size_of::<(Visibility, Option<String>)>();
            }
            serde_json::to_value(&tel).unwrap_or_else(|_| serde_json::json!({}))
        }
        #[cfg(not(feature = "embeddings"))]
        {
            serde_json::json!({
                "engine": "nano_disabled",
                "dim": 0,
                "live_vectors": 0,
                "total_slots": 0,
                "memory_bytes": 0,
                "data_version": 0,
                "simd_backend": "Scalar",
            })
        }
    }

    /// Search top-$k$ within `scope` completely outside SQLite connection locks.
    pub fn search_scoped(
        &self,
        query_vec: &[f32],
        k: usize,
        scope: &VisibilityScope,
    ) -> Vec<(MemoryId, f32)> {
        #[cfg(feature = "embeddings")]
        {
            let snap = self.state.read().expect("ann rwlock poisoned").clone();
            snap.search_scoped(query_vec, k, scope)
        }
        #[cfg(not(feature = "embeddings"))]
        {
            let _ = (query_vec, k, scope);
            Vec::new()
        }
    }

    /// Unfiltered top-$k$ search (used only as fallback if an external caller passes custom SQL).
    pub fn search_unfiltered(&self, query_vec: &[f32], k: usize) -> Vec<(MemoryId, f32)> {
        self.search_scoped(query_vec, k, &VisibilityScope::global())
    }

    /// Encode `embedding` (`384d`) and persist `(code_64b, q8_row)` into `memories_ann` inside `tx`,
    /// returning the pending delta to commit to in-memory `ScopedAnnState` right after `tx.commit()`.
    #[cfg(feature = "embeddings")]
    pub fn persist_in_tx(
        &self,
        tx: &rusqlite::Transaction<'_>,
        rowid: i64,
        memory_id: &str,
        visibility: Visibility,
        agent_id: Option<String>,
        embedding: &[f32],
    ) -> Result<Option<PendingAnnUpsert>> {
        if embedding.len() != cerebro_ann::DEFAULT_ANN_DIM {
            tx.execute(
                "DELETE FROM memories_ann WHERE memory_rowid = ?1",
                params![rowid],
            )?;
            return Ok(None);
        }

        let cur = self.state.read().expect("ann rwlock poisoned").clone();
        let (code, q8_wire, wrote_meta) = if cur.index.is_nano_empty() {
            let tmp = cerebro_ann::RabitqIndex::new(cerebro_ann::DEFAULT_ANN_DIM)?;
            write_ann_meta_tx(tx, tmp.seed(), tmp.centroid())?;
            let (c, q, _) = tmp.encode_vector(rowid, embedding)?;
            (c, q, true)
        } else {
            let (c, q, _) = cur.index.encode_vector(rowid, embedding)?;
            (c, q, false)
        };

        let code_bytes = code.to_le_bytes();
        tx.execute(
            "INSERT OR REPLACE INTO memories_ann (memory_rowid, code_64b, q8_row) \
             VALUES (?1, ?2, ?3)",
            params![rowid, code_bytes.as_slice(), q8_wire.as_slice()],
        )?;

        Ok(Some(PendingAnnUpsert {
            rowid,
            memory_id: memory_id.to_string(),
            visibility,
            agent_id,
            code,
            q8_wire,
            was_nano_init: wrote_meta,
        }))
    }

    /// Apply a committed [`PendingAnnUpsert`] to the lock-free snapshot.
    #[cfg(feature = "embeddings")]
    pub fn apply_committed_upsert(&self, pending: PendingAnnUpsert) -> Result<()> {
        let mut guard = self.state.write().expect("ann rwlock poisoned");
        let next = Arc::make_mut(&mut *guard);
        let _ = next.ensure_initialized()?;
        let _ = pending.was_nano_init;
        next.index.upsert_encoded(
            pending.rowid,
            pending.memory_id,
            pending.code,
            &pending.q8_wire,
        )?;
        if let Some(slot) = next.index.slot_for_rowid(pending.rowid) {
            next.set_slot_scope(slot, pending.visibility, pending.agent_id);
        }
        Ok(())
    }

    /// Soft-delete (`tombstone`) rowids in $O(1)$ after SQLite commit.
    pub fn tombstone_rowids(&self, rowids: &[i64]) {
        #[cfg(feature = "embeddings")]
        {
            if rowids.is_empty() {
                return;
            }
            let cur_empty = self
                .state
                .read()
                .expect("ann rwlock poisoned")
                .index
                .is_nano_empty();
            if cur_empty {
                return;
            }
            let mut guard = self.state.write().expect("ann rwlock poisoned");
            let next = Arc::make_mut(&mut *guard);
            for &rid in rowids {
                let _ = next.index.tombstone_rowid(rid);
            }
        }
        #[cfg(not(feature = "embeddings"))]
        {
            let _ = rowids;
        }
    }

    /// Hard-purge rowids in $O(1)$ after SQLite commit.
    pub fn remove_rowids(&self, rowids: &[i64]) {
        #[cfg(feature = "embeddings")]
        {
            if rowids.is_empty() {
                return;
            }
            let cur_empty = self
                .state
                .read()
                .expect("ann rwlock poisoned")
                .index
                .is_nano_empty();
            if cur_empty {
                return;
            }
            let mut guard = self.state.write().expect("ann rwlock poisoned");
            let next = Arc::make_mut(&mut *guard);
            for &rid in rowids {
                let _ = next.index.remove_rowid(rid);
            }
        }
        #[cfg(not(feature = "embeddings"))]
        {
            let _ = rowids;
        }
    }

    /// Update `(visibility, agent_id)` scope metadata for a live rowid after `update_memory` / `share_memory`.
    pub fn rescope_rowid(&self, rowid: i64, visibility: Visibility, agent_id: Option<String>) {
        #[cfg(feature = "embeddings")]
        {
            let has_slot = self
                .state
                .read()
                .expect("ann rwlock poisoned")
                .index
                .slot_for_rowid(rowid)
                .is_some();
            if !has_slot {
                return;
            }
            let mut guard = self.state.write().expect("ann rwlock poisoned");
            let next = Arc::make_mut(&mut *guard);
            if let Some(slot) = next.index.slot_for_rowid(rowid) {
                next.set_slot_scope(slot, visibility, agent_id);
            }
        }
        #[cfg(not(feature = "embeddings"))]
        {
            let _ = (rowid, visibility, agent_id);
        }
    }
}

#[cfg(feature = "embeddings")]
pub struct PendingAnnUpsert {
    pub rowid: i64,
    pub memory_id: String,
    pub visibility: Visibility,
    pub agent_id: Option<String>,
    pub code: cerebro_ann::RabitqCodeBlock,
    pub q8_wire: Vec<u8>,
    pub was_nano_init: bool,
}

/// Parse the 3 canonical `(scope_sql, scope_params)` outputs of [`VisibilityScope::sql_filter`]
/// so `VectorStore` executes scoped ANN search 100% in lock-free RAM (`0` SQLite queries).
pub fn parse_canonical_scope_sql(
    scope_sql: &str,
    scope_params: &[String],
) -> Option<VisibilityScope> {
    if scope_sql == "1=1" && scope_params.is_empty() {
        Some(VisibilityScope::global())
    } else if scope_sql == "visibility='shared'" && scope_params.is_empty() {
        Some(VisibilityScope::shared_only())
    } else if scope_sql
        == "(visibility='shared' OR (visibility IN ('private','thread') AND agent_id=?))"
        && scope_params.len() == 1
    {
        Some(VisibilityScope::for_agent(AgentId(scope_params[0].clone())))
    } else {
        None
    }
}

#[cfg(feature = "embeddings")]
pub(crate) fn parse_visibility_str(s: &str) -> Visibility {
    match s {
        "private" => Visibility::Private,
        "thread" => Visibility::Thread,
        _ => Visibility::Shared,
    }
}

#[cfg(feature = "embeddings")]
fn write_ann_meta_tx(
    tx: &rusqlite::Transaction<'_>,
    seed: u64,
    centroid: &[f32],
) -> rusqlite::Result<()> {
    let ver_bytes = ANN_SCHEMA_VERSION.to_le_bytes();
    let seed_bytes = seed.to_le_bytes();
    let centroid_bytes = crate::storage::vector::vec_to_blob(centroid);
    tx.execute(
        "INSERT OR REPLACE INTO memories_ann_meta (key, value) VALUES ('schema_ver', ?1)",
        params![ver_bytes.as_slice()],
    )?;
    tx.execute(
        "INSERT OR REPLACE INTO memories_ann_meta (key, value) VALUES ('seed_u64', ?1)",
        params![seed_bytes.as_slice()],
    )?;
    tx.execute(
        "INSERT OR REPLACE INTO memories_ann_meta (key, value) VALUES ('centroid_f32', ?1)",
        params![centroid_bytes.as_slice()],
    )?;
    Ok(())
}

#[cfg(feature = "embeddings")]
fn read_ann_meta(conn: &Connection) -> Result<Option<(u64, Vec<f32>)>> {
    let ver_blob: Option<Vec<u8>> = conn
        .query_row(
            "SELECT value FROM memories_ann_meta WHERE key = 'schema_ver'",
            [],
            |r| r.get(0),
        )
        .optional()?;
    let Some(vb) = ver_blob else {
        return Ok(None);
    };
    if vb.len() != 4 || u32::from_le_bytes([vb[0], vb[1], vb[2], vb[3]]) != ANN_SCHEMA_VERSION {
        return Ok(None);
    }

    let seed_blob: Option<Vec<u8>> = conn
        .query_row(
            "SELECT value FROM memories_ann_meta WHERE key = 'seed_u64'",
            [],
            |r| r.get(0),
        )
        .optional()?;
    let cent_blob: Option<Vec<u8>> = conn
        .query_row(
            "SELECT value FROM memories_ann_meta WHERE key = 'centroid_f32'",
            [],
            |r| r.get(0),
        )
        .optional()?;
    let (Some(sb), Some(cb)) = (seed_blob, cent_blob) else {
        return Ok(None);
    };
    if sb.len() != 8 || cb.len() != ANN_EMBED_BYTES as usize {
        return Ok(None);
    }
    let mut s_arr = [0u8; 8];
    s_arr.copy_from_slice(&sb);
    let seed = u64::from_le_bytes(s_arr);
    let centroid = crate::storage::vector::blob_to_vec(&cb);
    Ok(Some((seed, centroid)))
}

#[cfg(feature = "embeddings")]
fn load_or_backfill_state_from_conn(conn: &mut Connection) -> Result<ScopedAnnState> {
    let data_version: i64 = conn.query_row("PRAGMA data_version", [], |r| r.get(0))?;

    // Prune any orphan/soft-deleted rows in `memories_ann` first.
    conn.execute(
        "DELETE FROM memories_ann WHERE memory_rowid NOT IN (
            SELECT rowid FROM memories
            WHERE deleted_at IS NULL AND embedding IS NOT NULL AND length(embedding) = ?1
        )",
        params![ANN_EMBED_BYTES],
    )?;

    let live_emb_count: i64 = conn.query_row(
        "SELECT COUNT(*) FROM memories
         WHERE deleted_at IS NULL AND embedding IS NOT NULL AND length(embedding) = ?1",
        params![ANN_EMBED_BYTES],
        |r| r.get(0),
    )?;
    if live_emb_count == 0 {
        return Ok(ScopedAnnState::nano_empty(data_version));
    }

    let meta_opt = read_ann_meta(conn)?;
    let persisted_count: i64 =
        conn.query_row("SELECT COUNT(*) FROM memories_ann", [], |r| r.get(0))?;

    // Case 1: First boot after `vec0` eviction (no valid `memories_ann_meta` yet) —
    // compute empirical dataset centroid, build `RabitqIndex`, and persist all rows in 1 tx!
    if meta_opt.is_none() {
        let mut raw_rows: Vec<(i64, String, Vec<f32>)> =
            Vec::with_capacity(live_emb_count as usize);
        let mut scopes: Vec<(i64, Visibility, Option<String>)> =
            Vec::with_capacity(live_emb_count as usize);
        {
            let mut stmt = conn.prepare(
                "SELECT rowid, id, visibility, agent_id, embedding
                 FROM memories
                 WHERE deleted_at IS NULL AND embedding IS NOT NULL AND length(embedding) = ?1
                 ORDER BY rowid ASC",
            )?;
            let iter = stmt.query_map(params![ANN_EMBED_BYTES], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    r.get::<_, Vec<u8>>(4)?,
                ))
            })?;
            for item in iter {
                let (rowid, id, vis_s, agent_opt, blob) = item?;
                raw_rows.push((rowid, id, crate::storage::vector::blob_to_vec(&blob)));
                scopes.push((rowid, parse_visibility_str(&vis_s), agent_opt));
            }
        }

        let index = cerebro_ann::RabitqIndex::build_from_f32_rows(
            cerebro_ann::DEFAULT_ANN_DIM,
            cerebro_ann::DEFAULT_RABITQ_SEED,
            data_version,
            &raw_rows,
        )?;

        {
            let tx = conn.transaction()?;
            tx.execute("DELETE FROM memories_ann", [])?;
            write_ann_meta_tx(&tx, index.seed(), index.centroid())?;
            {
                let mut ins = tx.prepare(
                    "INSERT INTO memories_ann (memory_rowid, code_64b, q8_row) VALUES (?1, ?2, ?3)",
                )?;
                for (rowid, _, emb) in &raw_rows {
                    let (code, q8_wire, _) = index.encode_vector(*rowid, emb)?;
                    let code_bytes = code.to_le_bytes();
                    ins.execute(params![rowid, code_bytes.as_slice(), q8_wire.as_slice()])?;
                }
            }
            tx.commit()?;
        }

        let mut state = ScopedAnnState {
            index,
            shared_bitmap: Vec::new(),
            slot_meta: Vec::new(),
            owner_private_slots: HashMap::new(),
        };
        for (rowid, vis, agent_opt) in scopes {
            if let Some(slot) = state.index.slot_for_rowid(rowid) {
                state.set_slot_scope(slot, vis, agent_opt);
            }
        }
        tracing::info!(
            live_vectors = state.index.live_count(),
            memory_bytes = state.index.memory_bytes(),
            "cerebro-ann RaBitQ + Q8_0 index backfilled from memories.embedding"
        );
        return Ok(state);
    }

    let (seed, centroid) = meta_opt.expect("checked is_some");

    // Case 2: `memories_ann_meta` exists, backfill only missing live rows (if any).
    if persisted_count < live_emb_count {
        let encoder = cerebro_ann::RabitqIndex::with_seed_and_centroid(
            cerebro_ann::DEFAULT_ANN_DIM,
            seed,
            centroid.clone(),
            data_version,
        )?;
        let mut missing: Vec<(i64, Vec<f32>)> = Vec::new();
        {
            let mut stmt = conn.prepare(
                "SELECT m.rowid, m.embedding
                 FROM memories m
                 LEFT JOIN memories_ann a ON a.memory_rowid = m.rowid
                 WHERE m.deleted_at IS NULL
                   AND m.embedding IS NOT NULL
                   AND length(m.embedding) = ?1
                   AND a.memory_rowid IS NULL
                 ORDER BY m.rowid ASC",
            )?;
            let iter = stmt.query_map(params![ANN_EMBED_BYTES], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, Vec<u8>>(1)?))
            })?;
            for item in iter {
                let (rowid, blob) = item?;
                missing.push((rowid, crate::storage::vector::blob_to_vec(&blob)));
            }
        }
        if !missing.is_empty() {
            let tx = conn.transaction()?;
            {
                let mut ins = tx.prepare(
                    "INSERT OR REPLACE INTO memories_ann (memory_rowid, code_64b, q8_row) \
                     VALUES (?1, ?2, ?3)",
                )?;
                for (rowid, emb) in &missing {
                    let (code, q8_wire, _) = encoder.encode_vector(*rowid, emb)?;
                    let code_bytes = code.to_le_bytes();
                    ins.execute(params![rowid, code_bytes.as_slice(), q8_wire.as_slice()])?;
                }
            }
            tx.commit()?;
        }
    }

    // Case 3: Fast startup hydration straight from persisted `memories_ann` BLOBs (`< 2 ms`).
    type RawPersistedRow = (i64, String, Visibility, Option<String>, Vec<u8>, Vec<u8>);
    let mut raw_persisted: Vec<RawPersistedRow> = Vec::with_capacity(live_emb_count as usize);
    {
        let mut stmt = conn.prepare(
            "SELECT m.rowid, m.id, m.visibility, m.agent_id, a.code_64b, a.q8_row
             FROM memories_ann a
             JOIN memories m ON m.rowid = a.memory_rowid
             WHERE m.deleted_at IS NULL
               AND m.embedding IS NOT NULL
               AND length(m.embedding) = ?1
             ORDER BY m.rowid ASC",
        )?;
        let iter = stmt.query_map(params![ANN_EMBED_BYTES], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, Vec<u8>>(4)?,
                r.get::<_, Vec<u8>>(5)?,
            ))
        })?;
        for item in iter {
            let (rowid, id, vis_s, agent_opt, code_b, q8_b) = item?;
            raw_persisted.push((
                rowid,
                id,
                parse_visibility_str(&vis_s),
                agent_opt,
                code_b,
                q8_b,
            ));
        }
    }

    let borrowed: Vec<cerebro_ann::PersistedAnnRow<'_>> = raw_persisted
        .iter()
        .map(|(rowid, id, _, _, cb, qb)| cerebro_ann::PersistedAnnRow {
            rowid: *rowid,
            memory_id: id.clone(),
            code_64b: cb.as_slice(),
            q8_row: qb.as_slice(),
        })
        .collect();

    let index = cerebro_ann::RabitqIndex::from_persisted_rows(
        cerebro_ann::DEFAULT_ANN_DIM,
        seed,
        centroid,
        data_version,
        &borrowed,
    )?;

    let mut state = ScopedAnnState {
        index,
        shared_bitmap: Vec::new(),
        slot_meta: Vec::new(),
        owner_private_slots: HashMap::new(),
    };
    for (rowid, _, vis, agent_opt, _, _) in raw_persisted {
        if let Some(slot) = state.index.slot_for_rowid(rowid) {
            state.set_slot_scope(slot, vis, agent_opt);
        }
    }
    Ok(state)
}
