//! Pure-Rust encoder & predictor architectures (`I1`, `I2`, `I4`, `P1`, `P3`).

pub mod audio_jepa;
pub mod bert;
pub mod clip;
pub mod mts_jepa;
pub mod vl_jepa;
pub mod wernicke;

pub use audio_jepa::{
    compute_log_mel_patches_16x16, decode_wav_mono_16khz, AudioJepaConfig, AudioJepaEncoder,
    AudioJepaOutput, DecodedAudio, AUDIO_FFT_SIZE, AUDIO_HOP_SAMPLES, AUDIO_MEL_BINS,
    AUDIO_PATCH_DIM, AUDIO_SAMPLE_RATE, AUDIO_TILE_FREQ, AUDIO_TILE_TIME, AUDIO_WIN_SAMPLES,
};
pub use bert::{
    BertActKind, BertConfig, BertJepaEncoder, BertNormKind, BgeSmallEncoder, EncodedTextSequence,
};
pub use clip::{
    build_unit_rms_cls_plus_mean_patch, preprocess_clip_patches, ClipConfig, ClipTextConfig,
    ClipVisionConfig, ClipVitB32Encoder, PlatonicVisionFeatures, DEFAULT_FRAME_BURST_MAX,
};
pub use mts_jepa::{
    extract_revin_multiscale_patches, ChannelVitals, MtsJepaConfig, MtsJepaEncoder, MtsJepaOutput,
    MtsWindow, MTS_PATCH_DIM, MTS_TOKENS_PER_CHANNEL, MTS_WINDOW_LEN,
};
pub use vl_jepa::{VlJepaConfig, VlJepaOutput, VlJepaPredictor};
pub use wernicke::{
    WernickeConfig, WernickeFamily, WernickeOpcode, WernickePrediction, WernickeRegCode,
    WernickeRouter, WernickeSlotRole, WernickeSpan, WERNICKE_NUM_FAMILIES, WERNICKE_NUM_LINK_TYPES,
    WERNICKE_NUM_MEM_TYPES, WERNICKE_NUM_OPCODES, WERNICKE_NUM_PTR_SLOTS, WERNICKE_NUM_REG_CODES,
    WERNICKE_TRUNK_IN_DIM,
};
