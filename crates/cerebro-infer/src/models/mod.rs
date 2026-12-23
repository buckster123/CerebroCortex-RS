//! Pure-Rust encoder & predictor architectures (`I1`, `I2`, `I4`).

pub mod bert;
pub mod clip;
pub mod vl_jepa;

pub use bert::{BertConfig, BgeSmallEncoder};
pub use clip::{
    preprocess_clip_patches, ClipConfig, ClipTextConfig, ClipVisionConfig, ClipVitB32Encoder,
};
pub use vl_jepa::{VlJepaConfig, VlJepaOutput, VlJepaPredictor};
