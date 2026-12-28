//! Compile-Time Rust FSM Bytecode Grammar & `30,656`-Token Vocabulary Contract for `Broca-32M`
//! (`Slice B2`, `CHARTER.md` `D20`, `RFC-BROCA-01` §3.1 & §3.3).
//!
//! ### Exact `64`-Aligned Vocabulary Map (`V = 30,656 = 479 * 64`)
//! - `0 .. 30,522`: `BAAI/bge-small-en-v1.5` WordPiece IDs (`[PAD]=0, [UNK]=100, [CLS]=101, [SEP]=102`).
//! - `30,522 .. 30,538` (`16` IDs): Framing & citation tokens (`<BOS_PLAN>`, `<BOS_CHAT>`, `<EOS>`,
//!   `<ABSTAIN_NO_MATCH>`, `<CITE_0>..<CITE_7>`, `<SCHEMATIC>`, `<BTSP>`, `<STATS>`, `<END_OP>`).
//! - `30,538 .. 30,605` (`67` IDs): Canonical 67 tool opcodes (`<OP:remember> .. <OP:restore_version>`).
//! - `30,605 .. 30,621` (`16` IDs): Typed argument tags (`<ARG:query> .. <ARG:success>`).
//! - `30,621 .. 30,636` (`15` IDs): Coreference registers (`<REG:$LAST_SAVED>`, `<REG:$RECALL_0..7>`,
//!   `<REG:$ACTIVE_EPISODE>`, `<REG:$INTENT_0..3>`, `<REG:$LITERAL>`).
//! - `30,636 .. 30,656` (`20` IDs): Typed enums (`6` `MemoryType`s, `9` `LinkType`s, `3` `Visibility`s,
//!   `2` booleans).
//!
//! By finite-horizon induction on `(tokens_remaining, remaining_required_args)`, every walk masked
//! by [`PlanFsm::mask_logits`] terminates cleanly at [`TOK_EOS`] with all required arguments
//! populated, `0` non-`Read` tools under `AskReadOnly`, and `0` dangling coreference registers.

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::{tokenizer::WordPieceTokenizer, InferError, Result};

pub const BGE_WORDPIECE_VOCAB_SIZE: usize = 30_522;
pub const BROCA_VOCAB_SIZE: usize = 30_656; // 479 * 64

// ── Framing & Grounded Citation Tokens (`30522 .. 30538`, 16 tokens) ─────────
pub const TOK_BOS_PLAN: u32 = 30_522;
pub const TOK_BOS_CHAT: u32 = 30_523;
pub const TOK_EOS: u32 = 30_524;
pub const TOK_ABSTAIN_NO_MATCH: u32 = 30_525;
pub const TOK_CITE_BASE: u32 = 30_526; // 30526..=30533 (`<CITE_0>..<CITE_7>`)
pub const BROCA_MAX_CITATIONS: usize = 8;
pub const TOK_SCHEMATIC: u32 = 30_534;
pub const TOK_BTSP: u32 = 30_535;
pub const TOK_STATS: u32 = 30_536;
pub const TOK_END_OP: u32 = 30_537;

// ── Canonical 67 Tool Opcode Tokens (`30538 .. 30605`, 67 tokens) ────────────
pub const TOK_OP_BASE: u32 = 30_538;
pub const BROCA_NUM_TOOLS: usize = 67;

// ── Typed Argument Slot Tokens (`30605 .. 30621`, 16 tokens) ─────────────────
pub const TOK_ARG_BASE: u32 = 30_605;
pub const BROCA_NUM_ARGS: usize = 16;

// ── Session Coreference Register Tokens (`30621 .. 30636`, 15 tokens) ────────
pub const TOK_REG_BASE: u32 = 30_621;
pub const TOK_REG_LAST_SAVED: u32 = 30_621;
pub const TOK_REG_RECALL_BASE: u32 = 30_622; // 30622..=30629 (`$RECALL_0..7`)
pub const TOK_REG_ACTIVE_EPISODE: u32 = 30_630;
pub const TOK_REG_INTENT_BASE: u32 = 30_631; // 30631..=30634 (`$INTENT_0..3`)
pub const TOK_REG_LITERAL: u32 = 30_635;

// ── Typed Enum & Boolean Value Tokens (`30636 .. 30656`, 20 tokens) ──────────
pub const TOK_MEMTYPE_BASE: u32 = 30_636; // 6 tokens: 30636..30642
pub const TOK_LINKTYPE_BASE: u32 = 30_642; // 9 tokens: 30642..30651
pub const TOK_VIS_BASE: u32 = 30_651; // 3 tokens: 30651..30654
pub const TOK_BOOL_BASE: u32 = 30_654; // 2 tokens: 30654..30656

pub const BROCA_MAX_PLAN_OPS: u8 = 4;
pub const BROCA_MAX_TEXT_ARG_TOKENS: u8 = 20;

pub const BROCA_MEM_TYPES: [&str; 6] = [
    "episodic",
    "semantic",
    "procedural",
    "affective",
    "prospective",
    "schematic",
];

pub const BROCA_LINK_TYPES: [&str; 9] = [
    "temporal",
    "causal",
    "semantic",
    "affective",
    "contextual",
    "contradicts",
    "supports",
    "derived_from",
    "part_of",
];

pub const BROCA_VISIBILITIES: [&str; 3] = ["shared", "private", "thread"];

/// Canonical 67 tool names in exact `ALL_67_TOOL_NAMES` index order (`0..67`).
pub const BROCA_TOOL_NAMES: [&str; BROCA_NUM_TOOLS] = [
    "remember",
    "recall",
    "get_memory",
    "update_memory",
    "delete_memory",
    "associate",
    "memory_search",
    "memory_store",
    "memory_neighbors",
    "common_neighbors",
    "find_path",
    "check_near_duplicates",
    "session_save",
    "session_recall",
    "get_thread_memories",
    "prune_thread",
    "episode_start",
    "episode_add_step",
    "episode_end",
    "get_episode",
    "get_episode_memories",
    "list_episodes",
    "dream_run",
    "dream_status",
    "store_intention",
    "list_intentions",
    "resolve_intention",
    "store_procedure",
    "list_procedures",
    "find_relevant_procedures",
    "record_procedure_outcome",
    "emotional_summary",
    "activation_curve",
    "activation_heatmap",
    "activation_at_risk",
    "memory_health",
    "cortex_stats",
    "memory_graph_stats",
    "audit_summary",
    "query_audit",
    "list_tags",
    "find_by_tags",
    "delete_tag",
    "rename_tag",
    "merge_tags",
    "create_schema",
    "list_schemas",
    "find_matching_schemas",
    "get_schema_sources",
    "register_agent",
    "list_agents",
    "share_memory",
    "send_message",
    "check_inbox",
    "list_threads",
    "cognitive_bootstrap",
    "ingest_file",
    "describe_image",
    "search_vision",
    "export_memories",
    "list_deleted",
    "restore_memory",
    "purge_memory",
    "bulk_delete",
    "purge_all_deleted",
    "get_memory_versions",
    "restore_version",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum BrocaArgSlot {
    Query = 0,
    Content = 1,
    Src = 2,
    Dst = 3,
    MemoryId = 4,
    LinkType = 5,
    MemoryType = 6,
    Tag = 7,
    FilePath = 8,
    EpisodeId = 9,
    Title = 10,
    Salience = 11,
    Visibility = 12,
    MaxLlmCalls = 13,
    Limit = 14,
    Success = 15,
}

impl BrocaArgSlot {
    #[inline]
    pub const fn bit(self) -> u16 {
        1u16 << (self as u16)
    }

    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Query),
            1 => Some(Self::Content),
            2 => Some(Self::Src),
            3 => Some(Self::Dst),
            4 => Some(Self::MemoryId),
            5 => Some(Self::LinkType),
            6 => Some(Self::MemoryType),
            7 => Some(Self::Tag),
            8 => Some(Self::FilePath),
            9 => Some(Self::EpisodeId),
            10 => Some(Self::Title),
            11 => Some(Self::Salience),
            12 => Some(Self::Visibility),
            13 => Some(Self::MaxLlmCalls),
            14 => Some(Self::Limit),
            15 => Some(Self::Success),
            _ => None,
        }
    }

    pub const fn token_id(self) -> u32 {
        TOK_ARG_BASE + (self as u32)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Query => "query",
            Self::Content => "content",
            Self::Src => "src",
            Self::Dst => "dst",
            Self::MemoryId => "memory_id",
            Self::LinkType => "link_type",
            Self::MemoryType => "memory_type",
            Self::Tag => "tag",
            Self::FilePath => "file_path",
            Self::EpisodeId => "episode_id",
            Self::Title => "title",
            Self::Salience => "salience",
            Self::Visibility => "visibility",
            Self::MaxLlmCalls => "max_llm_calls",
            Self::Limit => "limit",
            Self::Success => "success",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArgValueKind {
    ProseText,
    CompactText,
    EntityRef,
    EpisodeRef,
    EnumMemType,
    EnumLinkType,
    EnumVisibility,
    EnumBool,
}

impl BrocaArgSlot {
    pub(crate) const fn value_kind(self) -> ArgValueKind {
        match self {
            Self::Query | Self::Content | Self::Title => ArgValueKind::ProseText,
            Self::Tag | Self::FilePath | Self::Salience | Self::MaxLlmCalls | Self::Limit => {
                ArgValueKind::CompactText
            }
            Self::Src | Self::Dst | Self::MemoryId => ArgValueKind::EntityRef,
            Self::EpisodeId => ArgValueKind::EpisodeRef,
            Self::MemoryType => ArgValueKind::EnumMemType,
            Self::LinkType => ArgValueKind::EnumLinkType,
            Self::Visibility => ArgValueKind::EnumVisibility,
            Self::Success => ArgValueKind::EnumBool,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BrocaSafetyClass {
    Read,
    Write,
    Guarded,
}

/// Verb profile enforced directly inside [`PlanFsm::mask_logits`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BrocaVerbProfile {
    /// `cerebro_ask` & Lucida `Ask (Read-Only)`: strictly masks out all non-`Read` opcodes.
    AskReadOnly,
    /// `cerebro_save`: permits only `Read` and unguarded `Write` opcodes.
    SaveReadWrite,
    /// `cerebro_act` & Lucida `Command`: permits all 67 opcodes (`Guarded` hits `confirm_id` preview wall).
    ActAll,
}

/// Bitmask of currently populated session coreference registers (`MSG-034` dangling-register guard).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveRegisterMask {
    pub has_last_saved: bool,
    /// Bit `k` (`0..8`) set when `$RECALL_k` is populated.
    pub recall_mask: u8,
    pub has_active_episode: bool,
    /// Bit `k` (`0..4`) set when `$INTENT_k` is populated.
    pub intent_mask: u8,
}

impl ActiveRegisterMask {
    pub const fn has_any_memory_reg(self) -> bool {
        self.has_last_saved || self.recall_mask != 0 || self.intent_mask != 0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ToolArgSpec {
    pub safety: BrocaSafetyClass,
    pub required_mask: u16,
    pub optional_mask: u16,
}

const fn b(slot: BrocaArgSlot) -> u16 {
    slot.bit()
}

/// Compile-time table of safety classes and required/optional argument masks for all 67 tools.
pub const BROCA_TOOL_SPECS: [ToolArgSpec; BROCA_NUM_TOOLS] = [
    // 0: remember
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::Content),
        optional_mask: b(BrocaArgSlot::MemoryType)
            | b(BrocaArgSlot::Tag)
            | b(BrocaArgSlot::Salience)
            | b(BrocaArgSlot::Visibility),
    },
    // 1: recall
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::Query),
        optional_mask: b(BrocaArgSlot::Limit) | b(BrocaArgSlot::Visibility),
    },
    // 2: get_memory
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::MemoryId),
        optional_mask: 0,
    },
    // 3: update_memory (visibility omitted from SaveReadWrite so it cannot escalate to Guarded!)
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::MemoryId),
        optional_mask: b(BrocaArgSlot::Content) | b(BrocaArgSlot::Tag) | b(BrocaArgSlot::Salience),
    },
    // 4: delete_memory
    ToolArgSpec {
        safety: BrocaSafetyClass::Guarded,
        required_mask: b(BrocaArgSlot::MemoryId),
        optional_mask: 0,
    },
    // 5: associate
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::Src) | b(BrocaArgSlot::Dst) | b(BrocaArgSlot::LinkType),
        optional_mask: b(BrocaArgSlot::Salience),
    },
    // 6: memory_search
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::Query),
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 7: memory_store
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::Content),
        optional_mask: b(BrocaArgSlot::MemoryType)
            | b(BrocaArgSlot::Tag)
            | b(BrocaArgSlot::Salience)
            | b(BrocaArgSlot::Visibility),
    },
    // 8: memory_neighbors
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::MemoryId),
        optional_mask: 0,
    },
    // 9: common_neighbors
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::Src) | b(BrocaArgSlot::Dst),
        optional_mask: 0,
    },
    // 10: find_path
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::Src) | b(BrocaArgSlot::Dst),
        optional_mask: 0,
    },
    // 11: check_near_duplicates
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 12: session_save
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::Content),
        optional_mask: b(BrocaArgSlot::Salience),
    },
    // 13: session_recall
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::Query),
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 14: get_thread_memories
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::Title),
        optional_mask: 0,
    },
    // 15: prune_thread
    ToolArgSpec {
        safety: BrocaSafetyClass::Guarded,
        required_mask: b(BrocaArgSlot::Title),
        optional_mask: 0,
    },
    // 16: episode_start
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: 0,
        optional_mask: b(BrocaArgSlot::Title),
    },
    // 17: episode_add_step
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::EpisodeId) | b(BrocaArgSlot::Content),
        optional_mask: b(BrocaArgSlot::MemoryId),
    },
    // 18: episode_end
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::EpisodeId),
        optional_mask: b(BrocaArgSlot::Title),
    },
    // 19: get_episode
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::EpisodeId),
        optional_mask: 0,
    },
    // 20: get_episode_memories
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::EpisodeId),
        optional_mask: 0,
    },
    // 21: list_episodes
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 22: dream_run
    ToolArgSpec {
        safety: BrocaSafetyClass::Guarded,
        required_mask: 0,
        optional_mask: b(BrocaArgSlot::MaxLlmCalls),
    },
    // 23: dream_status
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: 0,
    },
    // 24: store_intention
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::Content),
        optional_mask: b(BrocaArgSlot::Tag) | b(BrocaArgSlot::Salience),
    },
    // 25: list_intentions
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 26: resolve_intention
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::MemoryId),
        optional_mask: 0,
    },
    // 27: store_procedure
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::Content),
        optional_mask: b(BrocaArgSlot::Tag) | b(BrocaArgSlot::Salience),
    },
    // 28: list_procedures
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 29: find_relevant_procedures
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::Query),
        optional_mask: b(BrocaArgSlot::Tag) | b(BrocaArgSlot::Limit),
    },
    // 30: record_procedure_outcome
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::MemoryId) | b(BrocaArgSlot::Success),
        optional_mask: 0,
    },
    // 31: emotional_summary
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: 0,
    },
    // 32: activation_curve
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::MemoryId),
        optional_mask: 0,
    },
    // 33: activation_heatmap
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: 0,
    },
    // 34: activation_at_risk
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 35: memory_health
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: 0,
    },
    // 36: cortex_stats
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: 0,
    },
    // 37: memory_graph_stats
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: 0,
    },
    // 38: audit_summary
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: 0,
    },
    // 39: query_audit
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 40: list_tags
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: 0,
    },
    // 41: find_by_tags
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::Tag),
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 42: delete_tag
    ToolArgSpec {
        safety: BrocaSafetyClass::Guarded,
        required_mask: b(BrocaArgSlot::Tag),
        optional_mask: 0,
    },
    // 43: rename_tag
    ToolArgSpec {
        safety: BrocaSafetyClass::Guarded,
        required_mask: b(BrocaArgSlot::Tag) | b(BrocaArgSlot::Title),
        optional_mask: 0,
    },
    // 44: merge_tags
    ToolArgSpec {
        safety: BrocaSafetyClass::Guarded,
        required_mask: b(BrocaArgSlot::Tag) | b(BrocaArgSlot::Title),
        optional_mask: 0,
    },
    // 45: create_schema
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::Content),
        optional_mask: b(BrocaArgSlot::Tag) | b(BrocaArgSlot::Salience),
    },
    // 46: list_schemas
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 47: find_matching_schemas
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::Query),
        optional_mask: b(BrocaArgSlot::Tag) | b(BrocaArgSlot::Limit),
    },
    // 48: get_schema_sources
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::MemoryId),
        optional_mask: 0,
    },
    // 49: register_agent
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::Title),
        optional_mask: b(BrocaArgSlot::Content),
    },
    // 50: list_agents
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: 0,
    },
    // 51: share_memory
    ToolArgSpec {
        safety: BrocaSafetyClass::Guarded,
        required_mask: b(BrocaArgSlot::MemoryId),
        optional_mask: b(BrocaArgSlot::Title),
    },
    // 52: send_message
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::Content) | b(BrocaArgSlot::Title),
        optional_mask: 0,
    },
    // 53: check_inbox
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 54: list_threads
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: 0,
    },
    // 55: cognitive_bootstrap
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: b(BrocaArgSlot::Query),
    },
    // 56: ingest_file
    ToolArgSpec {
        safety: BrocaSafetyClass::Guarded,
        required_mask: b(BrocaArgSlot::FilePath),
        optional_mask: b(BrocaArgSlot::Tag),
    },
    // 57: describe_image
    ToolArgSpec {
        safety: BrocaSafetyClass::Guarded,
        required_mask: b(BrocaArgSlot::FilePath),
        optional_mask: b(BrocaArgSlot::Query),
    },
    // 58: search_vision (text-only `query` so `AskReadOnly` firewall is never tripped!)
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::Query),
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 59: export_memories
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: b(BrocaArgSlot::Limit) | b(BrocaArgSlot::MemoryType),
    },
    // 60: list_deleted
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: 0,
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 61: restore_memory
    ToolArgSpec {
        safety: BrocaSafetyClass::Write,
        required_mask: b(BrocaArgSlot::MemoryId),
        optional_mask: 0,
    },
    // 62: purge_memory
    ToolArgSpec {
        safety: BrocaSafetyClass::Guarded,
        required_mask: b(BrocaArgSlot::MemoryId),
        optional_mask: 0,
    },
    // 63: bulk_delete
    ToolArgSpec {
        safety: BrocaSafetyClass::Guarded,
        required_mask: b(BrocaArgSlot::MemoryId),
        optional_mask: 0,
    },
    // 64: purge_all_deleted
    ToolArgSpec {
        safety: BrocaSafetyClass::Guarded,
        required_mask: 0,
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 65: get_memory_versions
    ToolArgSpec {
        safety: BrocaSafetyClass::Read,
        required_mask: b(BrocaArgSlot::MemoryId),
        optional_mask: b(BrocaArgSlot::Limit),
    },
    // 66: restore_version
    ToolArgSpec {
        safety: BrocaSafetyClass::Guarded,
        required_mask: b(BrocaArgSlot::Limit),
        optional_mask: 0,
    },
];

/// Grammar state for `<BOS_PLAN>` constrained bytecode decoding (`RFC-BROCA-01` §3.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanFsmState {
    ExpectOpOrEos {
        ops_emitted: u8,
    },
    ExpectArgOrEndOp {
        op_idx: u8,
        filled_mask: u16,
    },
    ExpectEnumValue {
        op_idx: u8,
        filled_mask: u16,
        slot: BrocaArgSlot,
    },
    ExpectEntityRef {
        op_idx: u8,
        filled_mask: u16,
        slot: BrocaArgSlot,
        episode_only: bool,
    },
    InTextArgument {
        op_idx: u8,
        filled_mask: u16,
        slot: BrocaArgSlot,
        tok_len: u8,
    },
    Done,
}

/// Compile-time bytecode grammar engine with finite-horizon termination & register masking.
#[derive(Debug, Clone)]
pub struct PlanFsm {
    state: PlanFsmState,
    completed_ops: u8,
    verb: BrocaVerbProfile,
    regs: ActiveRegisterMask,
    wordpiece_limit: usize,
    pad_id: u32,
    cls_id: u32,
    sep_id: u32,
    max_ops: u8,
}

impl PlanFsm {
    pub fn new(
        verb: BrocaVerbProfile,
        regs: ActiveRegisterMask,
        tokenizer: &WordPieceTokenizer,
    ) -> Self {
        let wp_limit = tokenizer.vocab_size().clamp(5, BGE_WORDPIECE_VOCAB_SIZE);
        Self {
            state: PlanFsmState::ExpectOpOrEos { ops_emitted: 0 },
            completed_ops: 0,
            verb,
            regs,
            wordpiece_limit: wp_limit,
            pad_id: tokenizer.pad_id,
            cls_id: tokenizer.cls_id,
            sep_id: tokenizer.sep_id,
            max_ops: BROCA_MAX_PLAN_OPS,
        }
    }

    #[inline]
    pub fn state(&self) -> PlanFsmState {
        self.state
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.state == PlanFsmState::Done
    }

    #[inline]
    fn op_allowed_for_verb(&self, op_idx: usize) -> bool {
        let safety = BROCA_TOOL_SPECS[op_idx].safety;
        match self.verb {
            BrocaVerbProfile::AskReadOnly => safety == BrocaSafetyClass::Read,
            BrocaVerbProfile::SaveReadWrite => {
                matches!(safety, BrocaSafetyClass::Read | BrocaSafetyClass::Write)
            }
            BrocaVerbProfile::ActAll => true,
        }
    }

    #[inline]
    fn unmask_wordpiece_content(&self, allow: &mut [bool]) {
        for (id, slot) in allow.iter_mut().enumerate().take(self.wordpiece_limit) {
            let u = id as u32;
            if u != self.pad_id && u != self.cls_id && u != self.sep_id {
                *slot = true;
            }
        }
    }

    fn unmask_arg_transitions(
        &self,
        op_idx: u8,
        filled_mask: u16,
        tokens_remaining: usize,
        allow: &mut [bool],
    ) {
        let spec = BROCA_TOOL_SPECS[op_idx as usize];
        let unfilled_req = spec.required_mask & !filled_mask;
        if unfilled_req != 0 {
            for idx in 0..BROCA_NUM_ARGS {
                if (unfilled_req & (1u16 << idx)) != 0 {
                    allow[TOK_ARG_BASE as usize + idx] = true;
                }
            }
        } else {
            allow[TOK_END_OP as usize] = true;
            // Optional args require at least 5 remaining tokens (`<ARG>` + `<LITERAL>` + `wp` + `<END_OP>` + `<EOS>`).
            if tokens_remaining >= 5 {
                let unfilled_opt = spec.optional_mask & !filled_mask;
                for idx in 0..BROCA_NUM_ARGS {
                    if (unfilled_opt & (1u16 << idx)) != 0 {
                        allow[TOK_ARG_BASE as usize + idx] = true;
                    }
                }
            }
        }
    }

    /// Mask all grammar-invalid logits in `logits[..BROCA_VOCAB_SIZE]` to `f32::NEG_INFINITY`.
    pub fn mask_logits(&self, tokens_remaining: usize, logits: &mut [f32]) {
        assert!(
            logits.len() >= BROCA_VOCAB_SIZE,
            "Broca logits len {} < {BROCA_VOCAB_SIZE}",
            logits.len()
        );
        let mut allow = [false; BROCA_VOCAB_SIZE];

        match self.state {
            PlanFsmState::Done => {
                allow[TOK_EOS as usize] = true;
            }
            PlanFsmState::ExpectOpOrEos { ops_emitted } => {
                // Allow `<EOS>` after >= 1 op, OR when the remaining token horizon cannot fit any op.
                if ops_emitted > 0 || tokens_remaining < 3 {
                    allow[TOK_EOS as usize] = true;
                }
                if ops_emitted < self.max_ops && tokens_remaining >= 3 {
                    let mut any_op_fits = false;
                    for (op_idx, spec) in BROCA_TOOL_SPECS.iter().enumerate() {
                        if !self.op_allowed_for_verb(op_idx) {
                            continue;
                        }
                        let req_count = spec.required_mask.count_ones() as usize;
                        // Finite-horizon inductive bound: `<OP>`(1) + `3 * req_count` + `<END_OP>`(1) + `<EOS>`(1).
                        let min_needed = 3 * req_count + 3;
                        if tokens_remaining >= min_needed {
                            allow[TOK_OP_BASE as usize + op_idx] = true;
                            any_op_fits = true;
                        }
                    }
                    if !any_op_fits {
                        allow[TOK_EOS as usize] = true;
                    }
                }
            }
            PlanFsmState::ExpectArgOrEndOp {
                op_idx,
                filled_mask,
            } => {
                self.unmask_arg_transitions(op_idx, filled_mask, tokens_remaining, &mut allow);
            }
            PlanFsmState::ExpectEnumValue { slot, .. } => match slot.value_kind() {
                ArgValueKind::EnumMemType => {
                    for i in 0..6 {
                        allow[TOK_MEMTYPE_BASE as usize + i] = true;
                    }
                }
                ArgValueKind::EnumLinkType => {
                    for i in 0..9 {
                        allow[TOK_LINKTYPE_BASE as usize + i] = true;
                    }
                }
                ArgValueKind::EnumVisibility => {
                    for i in 0..3 {
                        allow[TOK_VIS_BASE as usize + i] = true;
                    }
                }
                ArgValueKind::EnumBool => {
                    allow[TOK_BOOL_BASE as usize] = true;
                    allow[TOK_BOOL_BASE as usize + 1] = true;
                }
                _ => unreachable!("non-enum slot in ExpectEnumValue"),
            },
            PlanFsmState::ExpectEntityRef { episode_only, .. } => {
                // `<REG:$LITERAL>` is always permitted because `3` tokens were budgeted per required arg.
                allow[TOK_REG_LITERAL as usize] = true;
                if episode_only {
                    if self.regs.has_active_episode {
                        allow[TOK_REG_ACTIVE_EPISODE as usize] = true;
                    }
                } else {
                    if self.regs.has_last_saved {
                        allow[TOK_REG_LAST_SAVED as usize] = true;
                    }
                    for k in 0..8 {
                        if (self.regs.recall_mask & (1u8 << k)) != 0 {
                            allow[TOK_REG_RECALL_BASE as usize + k] = true;
                        }
                    }
                    for k in 0..4 {
                        if (self.regs.intent_mask & (1u8 << k)) != 0 {
                            allow[TOK_REG_INTENT_BASE as usize + k] = true;
                        }
                    }
                }
            }
            PlanFsmState::InTextArgument {
                op_idx,
                filled_mask,
                slot,
                tok_len,
            } => {
                if tok_len == 0 {
                    // Must emit >= 1 WordPiece token so no text/literal argument is ever empty!
                    self.unmask_wordpiece_content(&mut allow);
                } else {
                    let filled_with_this = filled_mask | slot.bit();
                    let spec = BROCA_TOOL_SPECS[op_idx as usize];
                    let rem_req = (spec.required_mask & !filled_with_this).count_ones() as usize;
                    if tok_len < BROCA_MAX_TEXT_ARG_TOKENS && tokens_remaining >= 3 * rem_req + 3 {
                        self.unmask_wordpiece_content(&mut allow);
                    }
                    self.unmask_arg_transitions(
                        op_idx,
                        filled_with_this,
                        tokens_remaining,
                        &mut allow,
                    );
                }
            }
        }

        for (idx, val) in logits.iter_mut().enumerate() {
            if idx >= BROCA_VOCAB_SIZE || !allow[idx] {
                *val = f32::NEG_INFINITY;
            }
        }
    }

    fn enter_arg_slot(&mut self, op_idx: u8, filled_mask: u16, slot: BrocaArgSlot) {
        self.state = match slot.value_kind() {
            ArgValueKind::ProseText | ArgValueKind::CompactText => PlanFsmState::InTextArgument {
                op_idx,
                filled_mask,
                slot,
                tok_len: 0,
            },
            ArgValueKind::EntityRef => PlanFsmState::ExpectEntityRef {
                op_idx,
                filled_mask,
                slot,
                episode_only: false,
            },
            ArgValueKind::EpisodeRef => PlanFsmState::ExpectEntityRef {
                op_idx,
                filled_mask,
                slot,
                episode_only: true,
            },
            ArgValueKind::EnumMemType
            | ArgValueKind::EnumLinkType
            | ArgValueKind::EnumVisibility
            | ArgValueKind::EnumBool => PlanFsmState::ExpectEnumValue {
                op_idx,
                filled_mask,
                slot,
            },
        };
    }

    fn on_op_closed(&mut self, op_idx: u8) {
        // Update virtual registers for subsequent steps in a multi-op compound plan!
        match BROCA_TOOL_NAMES[op_idx as usize] {
            "remember" | "memory_store" | "session_save" | "store_intention"
            | "store_procedure" | "create_schema" => {
                self.regs.has_last_saved = true;
                if BROCA_TOOL_NAMES[op_idx as usize] == "store_intention" {
                    self.regs.intent_mask |= 1;
                }
            }
            "recall" | "memory_search" | "session_recall" => {
                self.regs.recall_mask |= 1;
            }
            "episode_start" => {
                self.regs.has_active_episode = true;
            }
            "episode_end" => {
                self.regs.has_active_episode = false;
            }
            "list_intentions" => {
                self.regs.intent_mask |= 1;
            }
            _ => {}
        }
    }

    /// Advance the grammar state after emitting `tok_id`.
    pub fn advance(&mut self, tok_id: u32) -> Result<()> {
        match self.state {
            PlanFsmState::Done => {
                if tok_id == TOK_EOS {
                    Ok(())
                } else {
                    Err(InferError::InvalidConfig(format!(
                        "PlanFsm received token {tok_id} after <EOS>"
                    )))
                }
            }
            PlanFsmState::ExpectOpOrEos { ops_emitted } => {
                if tok_id == TOK_EOS {
                    self.state = PlanFsmState::Done;
                    return Ok(());
                }
                if tok_id >= TOK_OP_BASE && tok_id < TOK_OP_BASE + BROCA_NUM_TOOLS as u32 {
                    let op_idx = (tok_id - TOK_OP_BASE) as usize;
                    if !self.op_allowed_for_verb(op_idx) {
                        return Err(InferError::InvalidConfig(format!(
                            "PlanFsm verb {:?} forbids opcode '{}'",
                            self.verb, BROCA_TOOL_NAMES[op_idx]
                        )));
                    }
                    self.state = PlanFsmState::ExpectArgOrEndOp {
                        op_idx: op_idx as u8,
                        filled_mask: 0,
                    };
                    let _ = ops_emitted;
                    return Ok(());
                }
                Err(InferError::InvalidConfig(format!(
                    "PlanFsm expected <OP:*> or <EOS>, got {tok_id}"
                )))
            }
            PlanFsmState::ExpectArgOrEndOp {
                op_idx,
                filled_mask,
            } => self.advance_from_arg_or_end(op_idx, filled_mask, tok_id),
            PlanFsmState::ExpectEnumValue {
                op_idx,
                filled_mask,
                slot,
            } => {
                let valid = match slot.value_kind() {
                    ArgValueKind::EnumMemType => {
                        (TOK_MEMTYPE_BASE..TOK_MEMTYPE_BASE + 6).contains(&tok_id)
                    }
                    ArgValueKind::EnumLinkType => {
                        (TOK_LINKTYPE_BASE..TOK_LINKTYPE_BASE + 9).contains(&tok_id)
                    }
                    ArgValueKind::EnumVisibility => {
                        (TOK_VIS_BASE..TOK_VIS_BASE + 3).contains(&tok_id)
                    }
                    ArgValueKind::EnumBool => (TOK_BOOL_BASE..TOK_BOOL_BASE + 2).contains(&tok_id),
                    _ => false,
                };
                if !valid {
                    return Err(InferError::InvalidConfig(format!(
                        "PlanFsm invalid enum token {tok_id} for slot {:?}",
                        slot
                    )));
                }
                self.state = PlanFsmState::ExpectArgOrEndOp {
                    op_idx,
                    filled_mask: filled_mask | slot.bit(),
                };
                Ok(())
            }
            PlanFsmState::ExpectEntityRef {
                op_idx,
                filled_mask,
                slot,
                episode_only,
            } => {
                if tok_id == TOK_REG_LITERAL {
                    self.state = PlanFsmState::InTextArgument {
                        op_idx,
                        filled_mask,
                        slot,
                        tok_len: 0,
                    };
                    return Ok(());
                }
                let ok = if episode_only {
                    tok_id == TOK_REG_ACTIVE_EPISODE && self.regs.has_active_episode
                } else {
                    (tok_id == TOK_REG_LAST_SAVED && self.regs.has_last_saved)
                        || ((TOK_REG_RECALL_BASE..TOK_REG_RECALL_BASE + 8).contains(&tok_id)
                            && (self.regs.recall_mask & (1u8 << (tok_id - TOK_REG_RECALL_BASE)))
                                != 0)
                        || ((TOK_REG_INTENT_BASE..TOK_REG_INTENT_BASE + 4).contains(&tok_id)
                            && (self.regs.intent_mask & (1u8 << (tok_id - TOK_REG_INTENT_BASE)))
                                != 0)
                };
                if !ok {
                    return Err(InferError::InvalidConfig(format!(
                        "PlanFsm invalid/inactive register token {tok_id} for slot {:?}",
                        slot
                    )));
                }
                self.state = PlanFsmState::ExpectArgOrEndOp {
                    op_idx,
                    filled_mask: filled_mask | slot.bit(),
                };
                Ok(())
            }
            PlanFsmState::InTextArgument {
                op_idx,
                filled_mask,
                slot,
                tok_len,
            } => {
                if (tok_id as usize) < self.wordpiece_limit
                    && tok_id != self.pad_id
                    && tok_id != self.cls_id
                    && tok_id != self.sep_id
                {
                    self.state = PlanFsmState::InTextArgument {
                        op_idx,
                        filled_mask,
                        slot,
                        tok_len: tok_len.saturating_add(1),
                    };
                    return Ok(());
                }
                if tok_len == 0 {
                    return Err(InferError::InvalidConfig(format!(
                        "PlanFsm empty text argument for slot {:?}",
                        slot
                    )));
                }
                self.advance_from_arg_or_end(op_idx, filled_mask | slot.bit(), tok_id)
            }
        }
    }

    fn advance_from_arg_or_end(&mut self, op_idx: u8, filled_mask: u16, tok_id: u32) -> Result<()> {
        let spec = BROCA_TOOL_SPECS[op_idx as usize];
        if tok_id == TOK_END_OP {
            if (spec.required_mask & !filled_mask) != 0 {
                return Err(InferError::InvalidConfig(format!(
                    "PlanFsm premature <END_OP> for '{}' (missing required slots)",
                    BROCA_TOOL_NAMES[op_idx as usize]
                )));
            }
            self.on_op_closed(op_idx);
            self.completed_ops = self.completed_ops.saturating_add(1);
            self.state = PlanFsmState::ExpectOpOrEos {
                ops_emitted: self.completed_ops,
            };
            return Ok(());
        }
        if tok_id >= TOK_ARG_BASE && tok_id < TOK_ARG_BASE + BROCA_NUM_ARGS as u32 {
            let slot_idx = (tok_id - TOK_ARG_BASE) as usize;
            let slot = BrocaArgSlot::from_index(slot_idx).unwrap();
            let allowed = (spec.required_mask | spec.optional_mask) & !filled_mask;
            if (allowed & slot.bit()) == 0 {
                return Err(InferError::InvalidConfig(format!(
                    "PlanFsm disallowed/duplicate slot {:?} on '{}'",
                    slot, BROCA_TOOL_NAMES[op_idx as usize]
                )));
            }
            self.enter_arg_slot(op_idx, filled_mask, slot);
            return Ok(());
        }
        Err(InferError::InvalidConfig(format!(
            "PlanFsm expected <ARG:*> or <END_OP>, got {tok_id}"
        )))
    }
}

/// Parsed bytecode operation emitted by `<BOS_PLAN>` decoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedBrocaOp {
    pub op_idx: usize,
    pub tool: &'static str,
    pub args: Value,
}

#[derive(Debug, Clone)]
pub(crate) enum RawSlotVal {
    Str(String),
    Bool(bool),
}

impl RawSlotVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            Self::Bool(_) => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            Self::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
                "true" | "1" | "yes" => Some(true),
                "false" | "0" | "no" => Some(false),
                _ => None,
            },
        }
    }
}

fn reg_token_to_placeholder(tok_id: u32) -> Option<&'static str> {
    match tok_id {
        TOK_REG_LAST_SAVED => Some("$LAST_SAVED"),
        30_622 => Some("$RECALL_0"),
        30_623 => Some("$RECALL_1"),
        30_624 => Some("$RECALL_2"),
        30_625 => Some("$RECALL_3"),
        30_626 => Some("$RECALL_4"),
        30_627 => Some("$RECALL_5"),
        30_628 => Some("$RECALL_6"),
        30_629 => Some("$RECALL_7"),
        TOK_REG_ACTIVE_EPISODE => Some("$ACTIVE_EPISODE"),
        30_631 => Some("$INTENT_0"),
        30_632 => Some("$INTENT_1"),
        30_633 => Some("$INTENT_2"),
        30_634 => Some("$INTENT_3"),
        _ => None,
    }
}

/// Deterministically parse a `<BOS_PLAN>` token sequence (with or without leading `TOK_BOS_PLAN`)
/// into canonical `(op_idx, tool_name, json_args)` steps (`0` ambiguity, `0` regexes).
pub fn parse_plan_tokens(
    tokens: &[u32],
    tokenizer: &WordPieceTokenizer,
) -> Result<Vec<ParsedBrocaOp>> {
    let mut i = 0usize;
    if tokens.first().copied() == Some(TOK_BOS_PLAN) {
        i += 1;
    }

    let mut ops = Vec::new();
    while i < tokens.len() {
        let tok = tokens[i];
        i += 1;
        if tok == TOK_EOS {
            return Ok(ops);
        }
        if !(TOK_OP_BASE..TOK_OP_BASE + BROCA_NUM_TOOLS as u32).contains(&tok) {
            return Err(InferError::InvalidConfig(format!(
                "parse_plan_tokens: expected <OP:*> or <EOS>, got token {tok} at pos {}",
                i - 1
            )));
        }
        let op_idx = (tok - TOK_OP_BASE) as usize;
        let spec = BROCA_TOOL_SPECS[op_idx];
        let mut filled_mask = 0u16;
        let mut slots: [Option<RawSlotVal>; BROCA_NUM_ARGS] = Default::default();

        loop {
            if i >= tokens.len() {
                return Err(InferError::InvalidConfig(format!(
                    "parse_plan_tokens: truncated op '{}' before <END_OP>",
                    BROCA_TOOL_NAMES[op_idx]
                )));
            }
            let atok = tokens[i];
            i += 1;
            if atok == TOK_END_OP {
                if (spec.required_mask & !filled_mask) != 0 {
                    return Err(InferError::InvalidConfig(format!(
                        "parse_plan_tokens: op '{}' missing required slots (filled=0x{filled_mask:04x}, req=0x{:04x})",
                        BROCA_TOOL_NAMES[op_idx], spec.required_mask
                    )));
                }
                break;
            }
            if !(TOK_ARG_BASE..TOK_ARG_BASE + BROCA_NUM_ARGS as u32).contains(&atok) {
                return Err(InferError::InvalidConfig(format!(
                    "parse_plan_tokens: expected <ARG:*> or <END_OP>, got {atok}"
                )));
            }
            let slot_idx = (atok - TOK_ARG_BASE) as usize;
            let slot = BrocaArgSlot::from_index(slot_idx).unwrap();
            if i >= tokens.len() {
                return Err(InferError::InvalidConfig(format!(
                    "parse_plan_tokens: truncated value for slot {:?}",
                    slot
                )));
            }

            let val = match slot.value_kind() {
                ArgValueKind::EnumMemType => {
                    let vtok = tokens[i];
                    i += 1;
                    if !(TOK_MEMTYPE_BASE..TOK_MEMTYPE_BASE + 6).contains(&vtok) {
                        return Err(InferError::InvalidConfig(format!(
                            "parse_plan_tokens: invalid MemoryType token {vtok}"
                        )));
                    }
                    RawSlotVal::Str(BROCA_MEM_TYPES[(vtok - TOK_MEMTYPE_BASE) as usize].to_string())
                }
                ArgValueKind::EnumLinkType => {
                    let vtok = tokens[i];
                    i += 1;
                    if !(TOK_LINKTYPE_BASE..TOK_LINKTYPE_BASE + 9).contains(&vtok) {
                        return Err(InferError::InvalidConfig(format!(
                            "parse_plan_tokens: invalid LinkType token {vtok}"
                        )));
                    }
                    RawSlotVal::Str(
                        BROCA_LINK_TYPES[(vtok - TOK_LINKTYPE_BASE) as usize].to_string(),
                    )
                }
                ArgValueKind::EnumVisibility => {
                    let vtok = tokens[i];
                    i += 1;
                    if !(TOK_VIS_BASE..TOK_VIS_BASE + 3).contains(&vtok) {
                        return Err(InferError::InvalidConfig(format!(
                            "parse_plan_tokens: invalid Visibility token {vtok}"
                        )));
                    }
                    RawSlotVal::Str(BROCA_VISIBILITIES[(vtok - TOK_VIS_BASE) as usize].to_string())
                }
                ArgValueKind::EnumBool => {
                    let vtok = tokens[i];
                    i += 1;
                    if !(TOK_BOOL_BASE..TOK_BOOL_BASE + 2).contains(&vtok) {
                        return Err(InferError::InvalidConfig(format!(
                            "parse_plan_tokens: invalid Bool token {vtok}"
                        )));
                    }
                    RawSlotVal::Bool(vtok == TOK_BOOL_BASE)
                }
                ArgValueKind::EntityRef | ArgValueKind::EpisodeRef => {
                    let rtok = tokens[i];
                    i += 1;
                    if rtok == TOK_REG_LITERAL {
                        let start = i;
                        while i < tokens.len() && (tokens[i] as usize) < BGE_WORDPIECE_VOCAB_SIZE {
                            i += 1;
                        }
                        if i == start {
                            return Err(InferError::InvalidConfig(
                                "parse_plan_tokens: empty <REG:$LITERAL> span".into(),
                            ));
                        }
                        let txt = tokenizer.decode_arg_text(&tokens[start..i], true);
                        RawSlotVal::Str(txt)
                    } else if let Some(sym) = reg_token_to_placeholder(rtok) {
                        RawSlotVal::Str(sym.to_string())
                    } else {
                        return Err(InferError::InvalidConfig(format!(
                            "parse_plan_tokens: invalid register token {rtok}"
                        )));
                    }
                }
                ArgValueKind::ProseText | ArgValueKind::CompactText => {
                    let compact = slot.value_kind() == ArgValueKind::CompactText;
                    let start = i;
                    while i < tokens.len() && (tokens[i] as usize) < BGE_WORDPIECE_VOCAB_SIZE {
                        i += 1;
                    }
                    if i == start {
                        return Err(InferError::InvalidConfig(format!(
                            "parse_plan_tokens: empty text span for {:?}",
                            slot
                        )));
                    }
                    let txt = tokenizer.decode_arg_text(&tokens[start..i], compact);
                    RawSlotVal::Str(txt)
                }
            };

            filled_mask |= slot.bit();
            slots[slot_idx] = Some(val);
        }

        let args = assemble_op_json(op_idx, &slots);
        ops.push(ParsedBrocaOp {
            op_idx,
            tool: BROCA_TOOL_NAMES[op_idx],
            args,
        });
    }

    Err(InferError::InvalidConfig(
        "parse_plan_tokens: missing terminating <EOS>".into(),
    ))
}

fn split_tag_list(raw: &str) -> Vec<String> {
    raw.split(|c: char| c.is_whitespace() || c == ',')
        .map(|w| w.trim().trim_start_matches('#'))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

fn parse_positive_u64(raw: Option<&str>, default: u64, min: u64, max: u64) -> u64 {
    raw.and_then(|s| {
        s.chars()
            .filter(|c| c.is_ascii_digit())
            .collect::<String>()
            .parse::<u64>()
            .ok()
    })
    .unwrap_or(default)
    .clamp(min, max)
}

fn parse_salience_f64(raw: Option<&str>, default: f64) -> f64 {
    raw.and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
        .clamp(0.1, 1.0)
}

pub(crate) fn assemble_op_json(
    op_idx: usize,
    slots: &[Option<RawSlotVal>; BROCA_NUM_ARGS],
) -> Value {
    let get_s = |s: BrocaArgSlot| -> Option<&str> { slots[s as usize].as_ref()?.as_str() };
    let tool = BROCA_TOOL_NAMES[op_idx];
    let mut m = Map::new();

    match tool {
        "remember" | "memory_store" | "session_save" | "store_intention" | "store_procedure"
        | "create_schema" => {
            if let Some(c) = get_s(BrocaArgSlot::Content) {
                m.insert("content".into(), json!(c));
            }
            if let Some(mt) = get_s(BrocaArgSlot::MemoryType) {
                m.insert("memory_type".into(), json!(mt));
            }
            if let Some(ts) = get_s(BrocaArgSlot::Tag) {
                let tags = split_tag_list(ts);
                if !tags.is_empty() {
                    m.insert("tags".into(), json!(tags));
                }
            }
            if get_s(BrocaArgSlot::Salience).is_some() {
                m.insert(
                    "salience".into(),
                    json!(parse_salience_f64(get_s(BrocaArgSlot::Salience), 0.6)),
                );
            }
            if let Some(vis) = get_s(BrocaArgSlot::Visibility) {
                m.insert("visibility".into(), json!(vis));
            }
        }
        "recall" | "memory_search" | "session_recall" => {
            m.insert(
                "query".into(),
                json!(get_s(BrocaArgSlot::Query).unwrap_or("")),
            );
            m.insert(
                "top_k".into(),
                json!(parse_positive_u64(get_s(BrocaArgSlot::Limit), 5, 1, 200)),
            );
            if let Some(vis) = get_s(BrocaArgSlot::Visibility) {
                m.insert("visibility".into(), json!(vis));
            }
        }
        "search_vision" => {
            m.insert(
                "query".into(),
                json!(get_s(BrocaArgSlot::Query).unwrap_or("")),
            );
            m.insert(
                "k".into(),
                json!(parse_positive_u64(get_s(BrocaArgSlot::Limit), 5, 1, 50)),
            );
        }
        "get_memory" | "delete_memory" | "memory_neighbors" | "resolve_intention"
        | "activation_curve" | "restore_memory" | "purge_memory" => {
            m.insert(
                "memory_id".into(),
                json!(get_s(BrocaArgSlot::MemoryId).unwrap_or("$LAST_SAVED")),
            );
        }
        "get_memory_versions" => {
            m.insert(
                "memory_id".into(),
                json!(get_s(BrocaArgSlot::MemoryId).unwrap_or("$LAST_SAVED")),
            );
            if get_s(BrocaArgSlot::Limit).is_some() {
                m.insert(
                    "limit".into(),
                    json!(parse_positive_u64(get_s(BrocaArgSlot::Limit), 10, 1, 100)),
                );
            }
        }
        "get_schema_sources" => {
            m.insert(
                "schema_id".into(),
                json!(get_s(BrocaArgSlot::MemoryId).unwrap_or("$LAST_SAVED")),
            );
        }
        "bulk_delete" => {
            let id = get_s(BrocaArgSlot::MemoryId).unwrap_or("$LAST_SAVED");
            m.insert("memory_ids".into(), json!([id]));
        }
        "share_memory" => {
            m.insert(
                "memory_id".into(),
                json!(get_s(BrocaArgSlot::MemoryId).unwrap_or("$LAST_SAVED")),
            );
            if let Some(target) = get_s(BrocaArgSlot::Title) {
                m.insert("target_agent_id".into(), json!(target));
            }
        }
        "update_memory" => {
            m.insert(
                "memory_id".into(),
                json!(get_s(BrocaArgSlot::MemoryId).unwrap_or("$LAST_SAVED")),
            );
            if let Some(c) = get_s(BrocaArgSlot::Content) {
                m.insert("content".into(), json!(c));
            }
            if let Some(ts) = get_s(BrocaArgSlot::Tag) {
                let tags = split_tag_list(ts);
                if !tags.is_empty() {
                    m.insert("tags".into(), json!(tags));
                }
            }
            if get_s(BrocaArgSlot::Salience).is_some() {
                m.insert(
                    "salience".into(),
                    json!(parse_salience_f64(get_s(BrocaArgSlot::Salience), 0.5)),
                );
            }
        }
        "associate" => {
            m.insert(
                "source_id".into(),
                json!(get_s(BrocaArgSlot::Src).unwrap_or("$RECALL_0")),
            );
            m.insert(
                "target_id".into(),
                json!(get_s(BrocaArgSlot::Dst).unwrap_or("$LAST_SAVED")),
            );
            m.insert(
                "link_type".into(),
                json!(get_s(BrocaArgSlot::LinkType).unwrap_or("semantic")),
            );
            if get_s(BrocaArgSlot::Salience).is_some() {
                m.insert(
                    "weight".into(),
                    json!(parse_salience_f64(get_s(BrocaArgSlot::Salience), 0.6)),
                );
            }
        }
        "common_neighbors" => {
            m.insert(
                "memory_id_a".into(),
                json!(get_s(BrocaArgSlot::Src).unwrap_or("$RECALL_0")),
            );
            m.insert(
                "memory_id_b".into(),
                json!(get_s(BrocaArgSlot::Dst).unwrap_or("$LAST_SAVED")),
            );
        }
        "find_path" => {
            m.insert(
                "source_id".into(),
                json!(get_s(BrocaArgSlot::Src).unwrap_or("$RECALL_0")),
            );
            m.insert(
                "target_id".into(),
                json!(get_s(BrocaArgSlot::Dst).unwrap_or("$LAST_SAVED")),
            );
        }
        "get_thread_memories" | "prune_thread" => {
            m.insert(
                "thread_id".into(),
                json!(get_s(BrocaArgSlot::Title).unwrap_or("default")),
            );
        }
        "episode_start" => {
            if let Some(t) = get_s(BrocaArgSlot::Title) {
                m.insert("title".into(), json!(t));
            }
        }
        "episode_add_step" => {
            m.insert(
                "episode_id".into(),
                json!(get_s(BrocaArgSlot::EpisodeId).unwrap_or("$ACTIVE_EPISODE")),
            );
            m.insert(
                "description".into(),
                json!(get_s(BrocaArgSlot::Content).unwrap_or("step")),
            );
            if let Some(mid) = get_s(BrocaArgSlot::MemoryId) {
                m.insert("memory_id".into(), json!(mid));
            }
        }
        "episode_end" => {
            m.insert(
                "episode_id".into(),
                json!(get_s(BrocaArgSlot::EpisodeId).unwrap_or("$ACTIVE_EPISODE")),
            );
            if let Some(s) = get_s(BrocaArgSlot::Title) {
                m.insert("summary".into(), json!(s));
            }
        }
        "get_episode" | "get_episode_memories" => {
            m.insert(
                "episode_id".into(),
                json!(get_s(BrocaArgSlot::EpisodeId).unwrap_or("$ACTIVE_EPISODE")),
            );
        }
        "dream_run" => {
            let max_llm = get_s(BrocaArgSlot::MaxLlmCalls)
                .and_then(|s| {
                    s.chars()
                        .filter(|c| c.is_ascii_digit())
                        .collect::<String>()
                        .parse::<u64>()
                        .ok()
                })
                .unwrap_or(0)
                .min(100);
            m.insert("max_llm_calls".into(), json!(max_llm));
        }
        "find_relevant_procedures" => {
            m.insert(
                "query".into(),
                json!(get_s(BrocaArgSlot::Query).unwrap_or("")),
            );
            if let Some(ts) = get_s(BrocaArgSlot::Tag) {
                let tags = split_tag_list(ts);
                if !tags.is_empty() {
                    m.insert("tags".into(), json!(tags));
                }
            }
            m.insert(
                "limit".into(),
                json!(parse_positive_u64(get_s(BrocaArgSlot::Limit), 5, 1, 50)),
            );
        }
        "find_matching_schemas" => {
            if let Some(q) = get_s(BrocaArgSlot::Query) {
                m.insert("concepts".into(), json!([q]));
            }
            if let Some(ts) = get_s(BrocaArgSlot::Tag) {
                let tags = split_tag_list(ts);
                if !tags.is_empty() {
                    m.insert("tags".into(), json!(tags));
                }
            }
            m.insert(
                "limit".into(),
                json!(parse_positive_u64(get_s(BrocaArgSlot::Limit), 5, 1, 50)),
            );
        }
        "record_procedure_outcome" => {
            m.insert(
                "procedure_id".into(),
                json!(get_s(BrocaArgSlot::MemoryId).unwrap_or("$LAST_SAVED")),
            );
            let ok = slots[BrocaArgSlot::Success as usize]
                .as_ref()
                .and_then(RawSlotVal::as_bool)
                .unwrap_or(true);
            m.insert("success".into(), json!(ok));
        }
        "find_by_tags" => {
            let mut tags = get_s(BrocaArgSlot::Tag)
                .map(split_tag_list)
                .unwrap_or_default();
            if tags.is_empty() {
                tags.push(get_s(BrocaArgSlot::Tag).unwrap_or("general").to_string());
            }
            m.insert("tags".into(), json!(tags));
            m.insert(
                "limit".into(),
                json!(parse_positive_u64(get_s(BrocaArgSlot::Limit), 20, 1, 200)),
            );
        }
        "delete_tag" => {
            m.insert(
                "tag".into(),
                json!(get_s(BrocaArgSlot::Tag)
                    .unwrap_or("tag")
                    .trim_start_matches('#')),
            );
        }
        "rename_tag" => {
            m.insert(
                "old_tag".into(),
                json!(get_s(BrocaArgSlot::Tag)
                    .unwrap_or("old")
                    .trim_start_matches('#')),
            );
            m.insert(
                "new_tag".into(),
                json!(get_s(BrocaArgSlot::Title)
                    .unwrap_or("new")
                    .trim_start_matches('#')),
            );
        }
        "merge_tags" => {
            m.insert(
                "source_tag".into(),
                json!(get_s(BrocaArgSlot::Tag)
                    .unwrap_or("src")
                    .trim_start_matches('#')),
            );
            m.insert(
                "target_tag".into(),
                json!(get_s(BrocaArgSlot::Title)
                    .unwrap_or("dst")
                    .trim_start_matches('#')),
            );
        }
        "register_agent" => {
            m.insert(
                "name".into(),
                json!(get_s(BrocaArgSlot::Title).unwrap_or("agent")),
            );
            if let Some(desc) = get_s(BrocaArgSlot::Content) {
                m.insert("description".into(), json!(desc));
            }
        }
        "send_message" => {
            m.insert(
                "content".into(),
                json!(get_s(BrocaArgSlot::Content).unwrap_or("")),
            );
            m.insert(
                "to_agent_id".into(),
                json!(get_s(BrocaArgSlot::Title).unwrap_or("FORGE")),
            );
        }
        "cognitive_bootstrap" => {
            if let Some(q) = get_s(BrocaArgSlot::Query) {
                m.insert("query".into(), json!(q));
            }
            m.insert("mode".into(), json!("standard"));
        }
        "ingest_file" => {
            m.insert(
                "file_path".into(),
                json!(get_s(BrocaArgSlot::FilePath).unwrap_or("")),
            );
            if let Some(ts) = get_s(BrocaArgSlot::Tag) {
                let tags = split_tag_list(ts);
                if !tags.is_empty() {
                    m.insert("tags".into(), json!(tags));
                }
            }
        }
        "describe_image" => {
            m.insert(
                "path".into(),
                json!(get_s(BrocaArgSlot::FilePath).unwrap_or("")),
            );
            if let Some(p) = get_s(BrocaArgSlot::Query) {
                m.insert("prompt".into(), json!(p));
            }
        }
        "export_memories" => {
            if get_s(BrocaArgSlot::Limit).is_some() {
                m.insert(
                    "limit".into(),
                    json!(parse_positive_u64(get_s(BrocaArgSlot::Limit), 100, 1, 1000)),
                );
            }
            if let Some(mt) = get_s(BrocaArgSlot::MemoryType) {
                m.insert("memory_type".into(), json!(mt));
            }
        }
        "restore_version" => {
            let vid = parse_positive_u64(get_s(BrocaArgSlot::Limit), 1, 1, 1_000_000) as i64;
            m.insert("version_id".into(), json!(vid));
        }
        _ => {
            if get_s(BrocaArgSlot::Limit).is_some() {
                m.insert(
                    "limit".into(),
                    json!(parse_positive_u64(get_s(BrocaArgSlot::Limit), 20, 1, 200)),
                );
            }
        }
    }

    Value::Object(m)
}

/// Human-readable debug formatter for any token in `0..BROCA_VOCAB_SIZE`.
pub fn format_broca_token(tok_id: u32, tokenizer: Option<&WordPieceTokenizer>) -> String {
    match tok_id {
        id if (id as usize) < BGE_WORDPIECE_VOCAB_SIZE => tokenizer
            .and_then(|t| t.id_to_token(id))
            .map(str::to_string)
            .unwrap_or_else(|| format!("wp#{id}")),
        TOK_BOS_PLAN => "<BOS_PLAN>".into(),
        TOK_BOS_CHAT => "<BOS_CHAT>".into(),
        TOK_EOS => "<EOS>".into(),
        TOK_ABSTAIN_NO_MATCH => "<ABSTAIN_NO_MATCH>".into(),
        id if (TOK_CITE_BASE..TOK_CITE_BASE + BROCA_MAX_CITATIONS as u32).contains(&id) => {
            format!("<CITE_{}>", id - TOK_CITE_BASE)
        }
        TOK_SCHEMATIC => "<SCHEMATIC>".into(),
        TOK_BTSP => "<BTSP>".into(),
        TOK_STATS => "<STATS>".into(),
        TOK_END_OP => "<END_OP>".into(),
        id if (TOK_OP_BASE..TOK_OP_BASE + BROCA_NUM_TOOLS as u32).contains(&id) => {
            format!("<OP:{}>", BROCA_TOOL_NAMES[(id - TOK_OP_BASE) as usize])
        }
        id if (TOK_ARG_BASE..TOK_ARG_BASE + BROCA_NUM_ARGS as u32).contains(&id) => {
            let slot = BrocaArgSlot::from_index((id - TOK_ARG_BASE) as usize).unwrap();
            format!("<ARG:{}>", slot.name())
        }
        TOK_REG_LITERAL => "<REG:$LITERAL>".into(),
        id if reg_token_to_placeholder(id).is_some() => {
            format!("<REG:{}>", reg_token_to_placeholder(id).unwrap())
        }
        id if (TOK_MEMTYPE_BASE..TOK_MEMTYPE_BASE + 6).contains(&id) => {
            format!(
                "<MEM:{}>",
                BROCA_MEM_TYPES[(id - TOK_MEMTYPE_BASE) as usize]
            )
        }
        id if (TOK_LINKTYPE_BASE..TOK_LINKTYPE_BASE + 9).contains(&id) => {
            format!(
                "<LINK:{}>",
                BROCA_LINK_TYPES[(id - TOK_LINKTYPE_BASE) as usize]
            )
        }
        id if (TOK_VIS_BASE..TOK_VIS_BASE + 3).contains(&id) => {
            format!("<VIS:{}>", BROCA_VISIBILITIES[(id - TOK_VIS_BASE) as usize])
        }
        TOK_BOOL_BASE => "<BOOL:true>".into(),
        id if id == TOK_BOOL_BASE + 1 => "<BOOL:false>".into(),
        other => format!("<UNK:{other}>"),
    }
}
