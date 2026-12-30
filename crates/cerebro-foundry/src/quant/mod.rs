//! Quantization-aware training & `S3R-EC` block-stochastic `INT8` backprop (`CHARTER.md` `D24`).

pub mod s3r_ec;

pub use s3r_ec::{
    quantize_grad_s3r_ec, s3r_ec_backward_dx, s3r_uncompensated_backward_dx, S3rEcQuantizedGrad,
    S3rWeightBackwardView,
};
