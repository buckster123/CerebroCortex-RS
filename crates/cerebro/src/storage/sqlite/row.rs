use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{de::DeserializeOwned, Serialize};

use crate::{
    models::{AssociativeLink, MemoryNode, StrengthState},
    types::{AgentId, LinkType, MemoryId},
};

// ---------------------------------------------------------------------------
// Enum helpers — store as plain snake_case strings (no JSON quotes) matching
// the Python schema storage format and the SQL filter literals.
// ---------------------------------------------------------------------------

pub(super) fn enum_to_str<T: Serialize>(val: &T) -> Result<String> {
    let json = serde_json::to_string(val)?;
    Ok(json.trim_matches('"').to_string())
}

pub(super) fn str_to_enum<T: DeserializeOwned>(s: &str) -> Result<T> {
    Ok(serde_json::from_str(&format!("\"{}\"", s))?)
}

// ---------------------------------------------------------------------------
// Raw row extractors — pull primitive values from `rusqlite::Row` first, then
// fallibly decode enums/timestamps/JSON outside the `rusqlite` closure.
// ---------------------------------------------------------------------------

pub(super) struct RawMemoryRow {
    id: String,
    content: String,
    memory_type_str: String,
    layer_str: String,
    salience: f32,
    tags_json: String,
    agent_id: Option<String>,
    visibility_str: String,
    thread_id: Option<String>,
    emotional_valence_str: Option<String>,
    emotional_intensity: f32,
    created_at_str: String,
    updated_at_str: String,
    access_count: i64,
    access_times_json: String,
    fsrs_stability: f32,
    fsrs_difficulty: f32,
    fsrs_last_review_str: Option<String>,
    metadata_json: String,
}

pub(super) fn row_to_raw(row: &rusqlite::Row<'_>) -> rusqlite::Result<RawMemoryRow> {
    Ok(RawMemoryRow {
        id: row.get(0)?,
        content: row.get(1)?,
        memory_type_str: row.get(2)?,
        layer_str: row.get(3)?,
        salience: row.get::<_, f64>(4)? as f32,
        tags_json: row.get(5)?,
        agent_id: row.get(6)?,
        visibility_str: row.get(7)?,
        thread_id: row.get(8)?,
        emotional_valence_str: row.get(9)?,
        emotional_intensity: row.get::<_, f64>(10)? as f32,
        created_at_str: row.get(11)?,
        updated_at_str: row.get(12)?,
        access_count: row.get(13)?,
        access_times_json: row.get(14)?,
        fsrs_stability: row.get::<_, f64>(15)? as f32,
        fsrs_difficulty: row.get::<_, f64>(16)? as f32,
        fsrs_last_review_str: row.get(17)?,
        metadata_json: row.get(18)?,
    })
}

impl RawMemoryRow {
    pub(super) fn into_memory_node(self) -> Result<MemoryNode> {
        Ok(MemoryNode {
            id: MemoryId(self.id),
            content: self.content,
            memory_type: str_to_enum(&self.memory_type_str)?,
            layer: str_to_enum(&self.layer_str)?,
            salience: self.salience,
            tags: serde_json::from_str(&self.tags_json)?,
            agent_id: self.agent_id.map(AgentId),
            visibility: str_to_enum(&self.visibility_str)?,
            thread_id: self.thread_id,
            emotional_valence: self
                .emotional_valence_str
                .as_deref()
                .map(str_to_enum)
                .transpose()?,
            emotional_intensity: self.emotional_intensity,
            created_at: DateTime::parse_from_rfc3339(&self.created_at_str)?.with_timezone(&Utc),
            updated_at: DateTime::parse_from_rfc3339(&self.updated_at_str)?.with_timezone(&Utc),
            access_count: self.access_count as u32,
            access_times: serde_json::from_str(&self.access_times_json)?,
            strength: StrengthState {
                stability: self.fsrs_stability,
                difficulty: self.fsrs_difficulty,
                last_review: self
                    .fsrs_last_review_str
                    .as_deref()
                    .map(|s| DateTime::parse_from_rfc3339(s).map(|dt| dt.with_timezone(&Utc)))
                    .transpose()?,
            },
            metadata: serde_json::from_str(&self.metadata_json)?,
        })
    }
}

pub(super) struct RawLinkRow {
    source_id: String,
    target_id: String,
    link_type_str: String,
    weight: f32,
    created_at_str: String,
    last_traversed: Option<String>,
    traversal_count: i64,
}

pub(super) fn row_to_raw_link(row: &rusqlite::Row<'_>) -> rusqlite::Result<RawLinkRow> {
    Ok(RawLinkRow {
        source_id: row.get(0)?,
        target_id: row.get(1)?,
        link_type_str: row.get(2)?,
        weight: row.get::<_, f64>(3)? as f32,
        created_at_str: row.get(4)?,
        last_traversed: row.get(5)?,
        traversal_count: row.get(6)?,
    })
}

impl RawLinkRow {
    pub(super) fn into_link(self) -> Result<AssociativeLink> {
        let link_type: LinkType = str_to_enum(&self.link_type_str)?;
        let created_at = DateTime::parse_from_rfc3339(&self.created_at_str)?.with_timezone(&Utc);
        let last_traversed = self
            .last_traversed
            .as_deref()
            .map(|s| DateTime::parse_from_rfc3339(s).map(|dt| dt.with_timezone(&Utc)))
            .transpose()?;
        let mut link = AssociativeLink::new(
            MemoryId(self.source_id),
            MemoryId(self.target_id),
            link_type,
            self.weight,
        );
        link.created_at = created_at;
        link.last_traversed = last_traversed;
        link.traversal_count = self.traversal_count as u32;
        Ok(link)
    }
}

/// Canonical column order used across all `memories` `SELECT` queries.
pub(super) const SELECT_COLS: &str =
    "id, content, memory_type, layer, salience, tags, agent_id, visibility, \
     thread_id, emotional_valence, emotional_intensity, created_at, updated_at, \
     access_count, access_times, fsrs_stability, fsrs_difficulty, fsrs_last_review, metadata";
