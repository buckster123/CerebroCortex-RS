//! Pure-Rust inference substrate for `CerebroCortex-RS` (`CHARTER.md` `D18`).
//!
//! Replaces C++ ONNX Runtime (`ort-sys`), `tokenizers`/`esaxx-rs`, and `onig_sys` with:
//! - **64-byte cache-line-aligned `mmap` `.safetensors`** (`Separated Q8_0` + `i16` block sums & `F16` tables),
//! - **Pre-allocated `ScratchArena` pool** (zero per-call heap allocations on hot inference paths),
//! - **Pure-Rust `WordPieceTokenizer` (BERT/BGE) & `ClipBpeTokenizer` (OpenAI CLIP)**,
//! - **Runtime-dispatched SIMD kernels** (`AVX512_VNNI` `VPDPBUSD`, `AVX2+FMA`, ARM64 `NEON` `SDOT`, scalar)
//!   and const-generic online-softmax `flash_attention_cpu<HEAD_DIM>`.

pub mod arena;
pub mod gpu;
pub mod kernels;
pub mod models;
pub mod pack;
pub mod tokenizer;

use std::fmt;

pub use arena::{ArenaLease, ArenaPool, QuantizedInput, ScratchArena};
pub use gpu::{
    active_dispatch_policy, active_gpu_adapter, active_gpu_backend_kind, has_hardware_cuda_gpu,
    has_hardware_gpu, has_hardware_vulkan_gpu, is_software_rasterizer_name,
    set_dispatch_policy_override, ComputeTarget, DispatchPolicy, GpuAdapterSummary, GpuBackendKind,
    WorkloadKind,
};
pub use kernels::{active_simd_backend, SimdBackend};
pub use models::{
    build_unit_rms_cls_plus_mean_patch, compute_log_mel_patches_16x16, decode_wav_mono_16khz,
    extract_revin_multiscale_patches, preprocess_clip_patches, AudioJepaConfig, AudioJepaEncoder,
    AudioJepaOutput, BertActKind, BertConfig, BertJepaEncoder, BertNormKind, BgeSmallEncoder,
    ChannelVitals, ClipConfig, ClipTextConfig, ClipVisionConfig, ClipVitB32Encoder, DecodedAudio,
    EncodedTextSequence, MtsJepaConfig, MtsJepaEncoder, MtsJepaOutput, MtsWindow,
    PlatonicVisionFeatures, VlJepaConfig, VlJepaOutput, VlJepaPredictor, WernickeConfig,
    WernickeFamily, WernickeOpcode, WernickePrediction, WernickeRegCode, WernickeRouter,
    WernickeSlotRole, WernickeSpan, AUDIO_MEL_BINS, AUDIO_PATCH_DIM, AUDIO_SAMPLE_RATE,
    DEFAULT_FRAME_BURST_MAX, MTS_PATCH_DIM, MTS_TOKENS_PER_CHANNEL, MTS_WINDOW_LEN,
    WERNICKE_NUM_FAMILIES, WERNICKE_NUM_LINK_TYPES, WERNICKE_NUM_MEM_TYPES, WERNICKE_NUM_OPCODES,
    WERNICKE_NUM_PTR_SLOTS, WERNICKE_NUM_REG_CODES, WERNICKE_TRUNK_IN_DIM,
};
pub use pack::{
    pack_safetensors_bytes_to_q8, pack_safetensors_file_to_q8, F16MatrixView, F32MatrixView,
    LinearWeightView, MmapWeights, Q8MatrixView, Q8_BLOCK_SIZE,
};
pub use tokenizer::{
    BatchEncoding, ClipBatchEncoding, ClipBpeTokenizer, TokenizedSequence, WordPieceTokenizer,
};

/// Execution weight precision mode (`CEREBRO_INFER_PRECISION`, default `q8_0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrecisionMode {
    #[default]
    Q8_0,
    F16,
    F32,
}

impl PrecisionMode {
    pub fn from_env() -> Self {
        match std::env::var("CEREBRO_INFER_PRECISION")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some(v) if v.eq_ignore_ascii_case("f16") || v.eq_ignore_ascii_case("fp16") => Self::F16,
            Some(v) if v.eq_ignore_ascii_case("f32") || v.eq_ignore_ascii_case("fp32") => Self::F32,
            _ => Self::Q8_0,
        }
    }
}

/// Lightweight zero-proc-macro inference error type (`D7`, `S2c` no-`thiserror` diet).
#[derive(Debug)]
pub enum InferError {
    Io(std::io::Error),
    SafeTensors(String),
    Json(serde_json::Error),
    Image(String),
    MissingTensor(String),
    ShapeMismatch(String),
    InvalidConfig(String),
}

impl fmt::Display for InferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::SafeTensors(msg) => write!(f, "safetensors error: {msg}"),
            Self::Json(e) => write!(f, "JSON parse error: {e}"),
            Self::Image(msg) => write!(f, "image decode error: {msg}"),
            Self::MissingTensor(name) => write!(f, "missing required tensor: {name}"),
            Self::ShapeMismatch(msg) => write!(f, "tensor shape mismatch: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid inference config: {msg}"),
        }
    }
}

impl std::error::Error for InferError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Json(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for InferError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for InferError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

impl From<safetensors::SafeTensorError> for InferError {
    fn from(e: safetensors::SafeTensorError) -> Self {
        Self::SafeTensors(e.to_string())
    }
}

impl From<image::ImageError> for InferError {
    fn from(e: image::ImageError) -> Self {
        Self::Image(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, InferError>;
