//! Pure-Rust encoder & predictor architectures (`I1`, `I2`, `I4`, `P1`).

pub mod bert;
pub mod clip;
pub mod vl_jepa;

pub use bert::{BertActKind, BertConfig, BertJepaEncoder, BertNormKind, BgeSmallEncoder};
pub use clip::{
    build_unit_rms_cls_plus_mean_patch, preprocess_clip_patches, ClipConfig, ClipTextConfig,
    ClipVisionConfig, ClipVitB32Encoder, PlatonicVisionFeatures, DEFAULT_FRAME_BURST_MAX,
};
pub use vl_jepa::{VlJepaConfig, VlJepaOutput, VlJepaPredictor};
