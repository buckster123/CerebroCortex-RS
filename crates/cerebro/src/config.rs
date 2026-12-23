use std::{env, path::PathBuf};

// ---------------------------------------------------------------------------
// Paths
// ---------------------------------------------------------------------------

pub fn data_dir() -> PathBuf {
    if let Ok(v) = env::var("CEREBRO_DATA_DIR") {
        PathBuf::from(v)
    } else {
        dirs_next::home_dir()
            .unwrap_or_else(|| PathBuf::from("/tmp"))
            .join(".cerebro-cortex")
    }
}

pub fn sqlite_db() -> PathBuf {
    data_dir().join("cerebro.db")
}
pub fn export_dir() -> PathBuf {
    data_dir().join("exports")
}

// ---------------------------------------------------------------------------
// Embedding
// ---------------------------------------------------------------------------
pub const EMBED_MODEL: &str = "BAAI/bge-small-en-v1.5"; // 384-dim, ~33MB
pub const EMBEDDING_DIM: usize = 384;

// ---------------------------------------------------------------------------
// ACT-R parameters — mirrors Python config.py exactly
// ---------------------------------------------------------------------------
pub const ACTR_DECAY_RATE: f32 = 0.5;
pub const ACTR_MIN_TIME_SECONDS: f32 = 1.0;
pub const ACTR_RETRIEVAL_THRESHOLD: f32 = 0.0;
pub const ACTR_NOISE: f32 = 0.4;
pub const MAX_STORED_TIMESTAMPS: usize = 50;

// ---------------------------------------------------------------------------
// FSRS parameters
// ---------------------------------------------------------------------------
pub const FSRS_INITIAL_STABILITY: f32 = 1.0;
pub const FSRS_INITIAL_DIFFICULTY: f32 = 5.0;
pub const FSRS_MIN_STABILITY: f32 = 0.1;
pub const FSRS_MAX_STABILITY: f32 = 365.0;

// ---------------------------------------------------------------------------
// Recall scoring weights
// ---------------------------------------------------------------------------
pub const SCORE_WEIGHT_VECTOR: f32 = 0.35;
pub const SCORE_WEIGHT_ACTIVATION: f32 = 0.30;
pub const SCORE_WEIGHT_RETRIEVABILITY: f32 = 0.20;
pub const SCORE_WEIGHT_SALIENCE: f32 = 0.15;

// ---------------------------------------------------------------------------
// Spreading activation
// ---------------------------------------------------------------------------
pub const SPREADING_MAX_HOPS: u8 = 2;
pub const SPREADING_DECAY_PER_HOP: f32 = 0.6;
pub const SPREADING_ACTIVATION_THRESHOLD: f32 = 0.05;
pub const SPREADING_MAX_ACTIVATED: usize = 50;
pub const LINK_DECAY_HALFLIFE_DAYS: f32 = 30.0;

// ---------------------------------------------------------------------------
// Dream engine
// ---------------------------------------------------------------------------
pub const DREAM_MAX_LLM_CALLS: usize = 20;

// ---------------------------------------------------------------------------
// Exo-evolution — competence selection (docs/evolutionary-layer.md)
// ---------------------------------------------------------------------------
/// A procedure whose salience decays to (or below) this floor is tagged
/// `prune_candidate` — selection pressure made concrete, so dream's pruning
/// phase can retire it. Reached by repeated failure (`record_procedure_outcome`,
/// −0.15 each) or by repeatedly losing a niche competition (the new
/// `skill_competition` dream phase). Shared by `cerebro-mcp`'s dispatch and the
/// dream engine so the demote floor can't drift between the two writers.
pub const PRUNE_CANDIDATE_SALIENCE: f32 = 0.25;

// ---------------------------------------------------------------------------
// Runtime config (from env)
// ---------------------------------------------------------------------------
#[derive(Debug, Clone)]
pub struct Config {
    pub db_path: PathBuf,
    pub anthropic_key: Option<String>,
    pub embed_model: String,
}

impl Config {
    pub fn from_env() -> anyhow::Result<Self> {
        Ok(Self {
            db_path: sqlite_db(),
            anthropic_key: env::var("ANTHROPIC_API_KEY")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            embed_model: env::var("CEREBRO_EMBED_MODEL")
                .unwrap_or_else(|_| EMBED_MODEL.to_string()),
        })
    }
}

// ---------------------------------------------------------------------------
// Micro-JEPA predictive layer config (`RFC-JEPA-04` §3, `docs/jepa/GROUNDING_MAP.md`)
// ---------------------------------------------------------------------------
#[derive(Debug, Clone)]
pub struct JepaConfig {
    /// Master toggle (`CEREBRO_JEPA_ENABLED`, default `true` when embeddings active).
    pub enabled: bool,
    /// Minimum training steps before JEPA predictions modulate recall/REM (`CEREBRO_JEPA_MIN_STEPS`, default `32`).
    pub min_steps: u64,
    /// Phantom-hop `VectorStore` seeds per head (`CEREBRO_JEPA_RECALL_SEEDS`, default `2`).
    pub recall_seeds_per_head: usize,
    /// Predictive-coding salience modulation gain $\kappa_{\text{sal}}$ (`CEREBRO_JEPA_SURPRISE_GAIN`, default `0.18`).
    pub surprise_gain: f32,
    /// Zero-LLM Dream Phase 8 REM latent rollouts (`CEREBRO_JEPA_OFFLINE_REM`, default `true`).
    pub offline_rem: bool,
    /// Active text embedding model ID (`embed_model`, empty -> FTS5-only).
    pub embed_model_id: String,
}

impl Default for JepaConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_steps: 32,
            recall_seeds_per_head: 2,
            surprise_gain: 0.18,
            offline_rem: true,
            embed_model_id: EMBED_MODEL.to_string(),
        }
    }
}

impl JepaConfig {
    pub fn from_env(embed_model: &str) -> Self {
        let parse_bool = |key: &str, default: bool| -> bool {
            match env::var(key).ok().as_deref().map(str::trim) {
                Some(v)
                    if v.eq_ignore_ascii_case("0")
                        || v.eq_ignore_ascii_case("false")
                        || v.eq_ignore_ascii_case("off")
                        || v.eq_ignore_ascii_case("no") =>
                {
                    false
                }
                Some(v)
                    if v.eq_ignore_ascii_case("1")
                        || v.eq_ignore_ascii_case("true")
                        || v.eq_ignore_ascii_case("on")
                        || v.eq_ignore_ascii_case("yes") =>
                {
                    true
                }
                _ => default,
            }
        };

        let enabled = !embed_model.trim().is_empty() && parse_bool("CEREBRO_JEPA_ENABLED", true);
        let min_steps = env::var("CEREBRO_JEPA_MIN_STEPS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(32)
            .max(1);
        let recall_seeds_per_head = env::var("CEREBRO_JEPA_RECALL_SEEDS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, 16);
        let surprise_gain = env::var("CEREBRO_JEPA_SURPRISE_GAIN")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.18)
            .clamp(0.0, 0.5);
        let offline_rem = parse_bool("CEREBRO_JEPA_OFFLINE_REM", true);

        Self {
            enabled,
            min_steps,
            recall_seeds_per_head,
            surprise_gain,
            offline_rem,
            embed_model_id: if embed_model.trim().is_empty() {
                EMBED_MODEL.to_string()
            } else {
                embed_model.trim().to_string()
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Layer-5 (L5) pyramidal cortical integration config (`L0..L4`, `D16`)
// ---------------------------------------------------------------------------
#[derive(Debug, Clone)]
pub struct L5Config {
    /// Master toggle (`CEREBRO_L5_ENABLED`, default `true` when embeddings active).
    pub enabled: bool,
    /// Top-down apical coincidence gain $\gamma_{\text{apical}}$ (`CEREBRO_L5_APICAL_GAIN`, default `0.30`).
    pub apical_gain: f32,
    /// Bottom-up basal evidence floor $\theta_B$ (`CEREBRO_L5_BASAL_FLOOR`, default `0.22`).
    pub basal_floor: f32,
    /// Nascent REM spine TTL in days before pruning (`CEREBRO_L5_NASCENT_TTL_DAYS`, default `7.0`).
    pub nascent_ttl_days: f32,
    /// Waking spine-head LTP maturation delta (`CEREBRO_L5_SPINE_LTP_DELTA`, default `0.22`).
    pub spine_ltp_delta: f32,
    /// Minimum JEPA surprise $z$-score for one-shot BTSP plateau (`CEREBRO_L5_BTSP_SURPRISE_Z`, default `2.5`).
    pub btsp_surprise_z: f32,
    /// Minimum amygdala arousal for one-shot BTSP plateau (`CEREBRO_L5_BTSP_AROUSAL`, default `0.65`).
    pub btsp_arousal: f32,
}

impl Default for L5Config {
    fn default() -> Self {
        Self {
            enabled: true,
            apical_gain: 0.30,
            basal_floor: 0.22,
            nascent_ttl_days: 7.0,
            spine_ltp_delta: 0.22,
            btsp_surprise_z: 2.5,
            btsp_arousal: 0.65,
        }
    }
}

impl L5Config {
    pub fn from_env(embed_model: &str) -> Self {
        let parse_bool = |key: &str, default: bool| -> bool {
            match env::var(key).ok().as_deref().map(str::trim) {
                Some(v)
                    if v.eq_ignore_ascii_case("0")
                        || v.eq_ignore_ascii_case("false")
                        || v.eq_ignore_ascii_case("off")
                        || v.eq_ignore_ascii_case("no") =>
                {
                    false
                }
                Some(v)
                    if v.eq_ignore_ascii_case("1")
                        || v.eq_ignore_ascii_case("true")
                        || v.eq_ignore_ascii_case("on")
                        || v.eq_ignore_ascii_case("yes") =>
                {
                    true
                }
                _ => default,
            }
        };
        let parse_f32 = |key: &str, default: f32, lo: f32, hi: f32| -> f32 {
            env::var(key)
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(default)
                .clamp(lo, hi)
        };

        Self {
            enabled: !embed_model.trim().is_empty() && parse_bool("CEREBRO_L5_ENABLED", true),
            apical_gain: parse_f32("CEREBRO_L5_APICAL_GAIN", 0.30, 0.0, 1.0),
            basal_floor: parse_f32("CEREBRO_L5_BASAL_FLOOR", 0.22, 0.05, 0.60),
            nascent_ttl_days: parse_f32("CEREBRO_L5_NASCENT_TTL_DAYS", 7.0, 0.1, 365.0),
            spine_ltp_delta: parse_f32("CEREBRO_L5_SPINE_LTP_DELTA", 0.22, 0.0, 0.75),
            btsp_surprise_z: parse_f32("CEREBRO_L5_BTSP_SURPRISE_Z", 2.5, 0.5, 3.0),
            btsp_arousal: parse_f32("CEREBRO_L5_BTSP_AROUSAL", 0.65, 0.1, 1.0),
        }
    }
}

/// Directed Simplicial & Cavity Topology configuration (`T0..T3`, `D17`).
///
/// Pure-Rust link-graph topology operates with zero embedding/ONNX requirement,
/// so `enabled` defaults to `true` even in `CEREBRO_EMBED_MODEL=""` Nano tier (`D4`).
#[derive(Debug, Clone)]
pub struct TopoConfig {
    pub enabled: bool,
    pub gain: f32,
    pub max_cavity_schemas: usize,
    pub max_1simplex_ttl_days: f32,
    pub max_1simplex_max_weight: f32,
}

impl Default for TopoConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            gain: 0.15,
            max_cavity_schemas: 3,
            max_1simplex_ttl_days: 30.0,
            max_1simplex_max_weight: 0.40,
        }
    }
}

impl TopoConfig {
    pub fn from_env() -> Self {
        let parse_bool = |key: &str, default: bool| -> bool {
            match env::var(key).ok().as_deref().map(str::trim) {
                Some(v)
                    if v.eq_ignore_ascii_case("0")
                        || v.eq_ignore_ascii_case("false")
                        || v.eq_ignore_ascii_case("off")
                        || v.eq_ignore_ascii_case("no") =>
                {
                    false
                }
                Some(v)
                    if v.eq_ignore_ascii_case("1")
                        || v.eq_ignore_ascii_case("true")
                        || v.eq_ignore_ascii_case("on")
                        || v.eq_ignore_ascii_case("yes") =>
                {
                    true
                }
                _ => default,
            }
        };
        let parse_f32 = |key: &str, default: f32, lo: f32, hi: f32| -> f32 {
            env::var(key)
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite())
                .unwrap_or(default)
                .clamp(lo, hi)
        };
        let parse_usize = |key: &str, default: usize, lo: usize, hi: usize| -> usize {
            env::var(key)
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(default)
                .clamp(lo, hi)
        };

        Self {
            enabled: parse_bool("CEREBRO_TOPO_ENABLED", true),
            gain: parse_f32("CEREBRO_TOPO_GAIN", 0.15, 0.0, 0.50),
            max_cavity_schemas: parse_usize("CEREBRO_TOPO_MAX_CAVITY_SCHEMAS", 3, 0, 10),
            max_1simplex_ttl_days: parse_f32(
                "CEREBRO_TOPO_MAX_1SIMPLEX_TTL_DAYS",
                30.0,
                1.0,
                365.0,
            ),
            max_1simplex_max_weight: parse_f32(
                "CEREBRO_TOPO_MAX_1SIMPLEX_MAX_WEIGHT",
                0.40,
                0.05,
                0.90,
            ),
        }
    }
}
