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

/// Waking active-subgraph topological reranking policy (`D17`, `D22` Slice `E2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TopologyMode {
    /// Disable waking active-subgraph simplicial reranking (`g_topo == 1.0`, `RecallTrace.topology == None`).
    Off,
    /// Unconditionally apply `D17` directed flag-complex coherence multipliers (`g_topo`).
    Always,
    /// Automatically gate `g_topo` on cyclic homology (`betti_1 >= 1`) and cross-context edge diversity
    /// (`cross_context_ratio >= 0.20`), preventing contractible single-session filler cliques from
    /// distorting needle-in-a-haystack retrieval while engaging smoothly on cyclic multi-session brains (`D22`).
    #[default]
    AutoDensity,
}

impl TopologyMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "off" | "no" | "disabled" => Some(Self::Off),
            "1" | "true" | "on" | "yes" | "always" => Some(Self::Always),
            "auto" | "auto_density" | "autodensity" => Some(Self::AutoDensity),
            _ => None,
        }
    }
}

/// Directed Simplicial & Cavity Topology configuration (`T0..T3`, `D17`, `D22` Slice `E2`).
///
/// Pure-Rust link-graph topology operates with zero embedding/ONNX requirement,
/// so `enabled` defaults to `true` (`mode = AutoDensity`) even in `CEREBRO_EMBED_MODEL=""` Nano tier (`D4`).
#[derive(Debug, Clone)]
pub struct TopoConfig {
    pub enabled: bool,
    pub mode: TopologyMode,
    pub gain: f32,
    pub max_cavity_schemas: usize,
    pub max_1simplex_ttl_days: f32,
    pub max_1simplex_max_weight: f32,
}

impl Default for TopoConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            mode: TopologyMode::AutoDensity,
            gain: 0.15,
            max_cavity_schemas: 3,
            max_1simplex_ttl_days: 30.0,
            max_1simplex_max_weight: 0.40,
        }
    }
}

impl TopoConfig {
    pub fn from_env() -> Self {
        let parse_opt_bool = |key: &str| -> Option<bool> {
            match env::var(key).ok().as_deref().map(str::trim) {
                Some(v)
                    if v.eq_ignore_ascii_case("0")
                        || v.eq_ignore_ascii_case("false")
                        || v.eq_ignore_ascii_case("off")
                        || v.eq_ignore_ascii_case("no") =>
                {
                    Some(false)
                }
                Some(v)
                    if v.eq_ignore_ascii_case("1")
                        || v.eq_ignore_ascii_case("true")
                        || v.eq_ignore_ascii_case("on")
                        || v.eq_ignore_ascii_case("yes") =>
                {
                    Some(true)
                }
                _ => None,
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

        let explicit_mode = env::var("CEREBRO_TOPO_MODE")
            .ok()
            .or_else(|| env::var("CEREBRO_TOPOLOGY_MODE").ok())
            .and_then(|v| TopologyMode::parse(&v));
        let explicit_enabled = parse_opt_bool("CEREBRO_TOPO_ENABLED");

        let (enabled, mode) = match (explicit_enabled, explicit_mode) {
            (Some(false), _) | (_, Some(TopologyMode::Off)) => (false, TopologyMode::Off),
            (_, Some(m)) => (true, m),
            (Some(true), None) | (None, None) => (true, TopologyMode::AutoDensity),
        };

        Self {
            enabled,
            mode,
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

// ---------------------------------------------------------------------------
// Opt-In Spinor-Cybernetics & `Striatum-TRM` Sub-Cortex (`SP1..SP5`, `D21`)
// ---------------------------------------------------------------------------
/// Runtime configuration for `D21` Spinor-Cybernetics extensions.
///
/// Every feature flag defaults to `false` so Python `activation_fixtures` (`1e-4`),
/// the 67-tool MCP contract (`D3`), and Nano-tier behavior (`D4`) remain bit-identical
/// unless opted in via `CEREBRO_SPINOR_*` / `CEREBRO_MTS_SPINOR` / `CEREBRO_STRIATUM_TRM`.
#[derive(Debug, Clone)]
pub struct SpinorConfig {
    /// Replace 2-hop scalar BFS with $\tilde{S}^{383}$ Riemannian `BAOAB` spin-glass spreading (`CEREBRO_SPINOR_SPREADING`).
    pub spreading: bool,
    /// `BAOAB` relaxation tick count $K$ (`CEREBRO_SPINOR_TICKS`, default `5`).
    pub ticks: usize,
    /// Geodesic stiffness $\mu$ (`CEREBRO_SPINOR_MU`, default `6.0`).
    pub mu: f32,
    /// Geodesic step size $\Delta t$ (`CEREBRO_SPINOR_DT`, default `0.25`).
    pub dt: f32,
    /// Enable Dream bond-frustration contradiction sensing & contested-cluster ranking (`CEREBRO_SPINOR_DREAM_TENSION`).
    pub dream_tension: bool,
    /// Rectified bond-frustration threshold $\theta_{\text{frust}}$ (`CEREBRO_SPINOR_FRUSTRATION_THRESH`, default `0.65`).
    pub frustration_threshold: f32,
    /// Enable split-subspace (`75%` static + `25%` $SO(4)$ quaternion) episode precession (`CEREBRO_SPINOR_PRECESSION`).
    pub precession: bool,
    /// Enable Column 4 `mts-spinor-v1` streaming somatic organ & Two-Key Glial BTSP gate (`CEREBRO_MTS_SPINOR`).
    pub mts_spinor: bool,
    /// Enable `striatum-trm-v1` Spinor-TRM sub-cortex between `Wernicke-1.5M` and `Broca-32M` (`CEREBRO_STRIATUM_TRM`).
    pub striatum_trm: bool,
}

impl Default for SpinorConfig {
    fn default() -> Self {
        Self {
            spreading: false,
            ticks: 5,
            mu: 6.0,
            dt: 0.25,
            dream_tension: false,
            frustration_threshold: 0.65,
            precession: false,
            mts_spinor: false,
            striatum_trm: false,
        }
    }
}

impl SpinorConfig {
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
        let parse_usize = |key: &str, default: usize, lo: usize, hi: usize| -> usize {
            env::var(key)
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(default)
                .clamp(lo, hi)
        };

        let has_emb = !embed_model.trim().is_empty();
        Self {
            spreading: has_emb && parse_bool("CEREBRO_SPINOR_SPREADING", false),
            ticks: parse_usize("CEREBRO_SPINOR_TICKS", 5, 1, 32),
            mu: parse_f32("CEREBRO_SPINOR_MU", 6.0, 0.25, 64.0),
            dt: parse_f32("CEREBRO_SPINOR_DT", 0.25, 0.01, 1.0),
            dream_tension: has_emb && parse_bool("CEREBRO_SPINOR_DREAM_TENSION", false),
            frustration_threshold: parse_f32("CEREBRO_SPINOR_FRUSTRATION_THRESH", 0.65, 0.05, 2.0),
            precession: has_emb && parse_bool("CEREBRO_SPINOR_PRECESSION", false),
            mts_spinor: has_emb && parse_bool("CEREBRO_MTS_SPINOR", false),
            striatum_trm: has_emb && parse_bool("CEREBRO_STRIATUM_TRM", false),
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware BrainTier (`CEREBRO_BRAIN_TIER=auto|nano|edge|workstation|foundry`, `P2`, `D19`)
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrainTier {
    /// Tier 0 (`<= 2 GB` RAM or `CEREBRO_EMBED_MODEL=""`): FTS5 + graph + topology (~23 MB RSS).
    Nano,
    /// Tier 1 (`Pi 5` / low-RAM edge `<= 9 GB`): micro-batches with cooperative `yield_now()` pacing.
    Edge,
    /// Tier 2 (`16–64 GB` dev workstation / laptop iGPU UMA): standard multi-column batches.
    Workstation,
    /// Tier 3 (`RTX 5090` / `DGX Spark` / `Jetson Thor` CUDA Foundry): high-throughput GPU saturation.
    Foundry,
}

impl BrainTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nano => "nano",
            Self::Edge => "edge",
            Self::Workstation => "workstation",
            Self::Foundry => "foundry",
        }
    }

    pub fn parse_explicit(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nano" | "tier0" | "tier_0" | "0" => Some(Self::Nano),
            "edge" | "pi" | "pi5" | "tier1" | "tier_1" | "1" => Some(Self::Edge),
            "workstation" | "desktop" | "laptop" | "tier2" | "tier_2" | "2" => {
                Some(Self::Workstation)
            }
            "foundry" | "cuda" | "blackwell" | "dgx" | "tier3" | "tier_3" | "3" => {
                Some(Self::Foundry)
            }
            _ => None,
        }
    }

    pub fn from_env(embed_model: &str) -> Self {
        if let Ok(raw) = env::var("CEREBRO_BRAIN_TIER") {
            if let Some(explicit) = Self::parse_explicit(&raw) {
                return explicit;
            }
        }
        Self::auto_detect(embed_model)
    }

    pub fn auto_detect(embed_model: &str) -> Self {
        if embed_model.trim().is_empty() {
            return Self::Nano;
        }
        #[cfg(not(feature = "embeddings"))]
        {
            return Self::Nano;
        }
        #[cfg(feature = "embeddings")]
        {
            if cerebro_infer::has_hardware_cuda_gpu() {
                return Self::Foundry;
            }
            match detect_system_ram_mib() {
                Some(mib) if mib < 2_048 => Self::Nano,
                Some(mib) if mib <= 9_216 => Self::Edge,
                Some(_) => Self::Workstation,
                None => {
                    if cfg!(target_arch = "aarch64") {
                        Self::Edge
                    } else {
                        Self::Workstation
                    }
                }
            }
        }
    }

    /// Ingestion & backfill micro-batch size (`RFC-PLATONIC-00` §4).
    #[inline]
    pub const fn ingest_micro_batch(self) -> usize {
        match self {
            Self::Nano | Self::Edge => 4,
            Self::Workstation => 16,
            Self::Foundry => 64,
        }
    }

    /// Whether bulk `ingest_file` and `backfill_embeddings` yield between micro-batches
    /// so Pi 5 / edge daemons remain responsive to concurrent recall requests.
    #[inline]
    pub const fn yield_between_batches(self) -> bool {
        matches!(self, Self::Nano | Self::Edge)
    }

    /// Maximum harvested pair count per Dream JEPA / Stiefel consolidation pass.
    #[inline]
    pub const fn dream_jepa_max_pairs(self) -> usize {
        match self {
            Self::Nano | Self::Edge => 256,
            Self::Workstation => 1_024,
            Self::Foundry => 4_096,
        }
    }

    /// Mini-batch size for Dream SGD trainers (`associative_v1`, `cerebellum_v1`).
    #[inline]
    pub const fn dream_jepa_batch_size(self) -> usize {
        match self {
            Self::Nano | Self::Edge => 16,
            Self::Workstation => 32,
            Self::Foundry => 128,
        }
    }

    /// Maximum concurrent `Broca-32M` decode permits (`MSG-034` #5 `BrainTier` backpressure guard).
    #[inline]
    pub const fn broca_decode_permits(self) -> usize {
        match self {
            Self::Nano | Self::Edge => 1,
            Self::Workstation => 2,
            Self::Foundry => 4,
        }
    }
}

#[cfg(feature = "embeddings")]
fn detect_system_ram_mib() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kib / 1_024);
        }
    }
    None
}
