//! Analytical forward, dual-number `forward_jvp`, and reverse-mode `backward` operators (`CHARTER.md` `D24`).

pub mod activation;
pub mod attention;
pub mod ewald_delta;
pub mod linear;
pub mod loss;
pub mod norm;
pub mod spinor_grad;

pub use activation::{SwiGluBlock, SwiGluCache};
pub use attention::{FlashAttentionBlock, FlashAttentionCache, RoPeGqaAttentionBlock};
pub use ewald_delta::{HouseholderEwaldDeltaBlock, HouseholderEwaldDeltaCache};
pub use linear::{
    fake_quantize_q8_block32_in_place, fake_quantize_q8_weight_block32_in_place,
    fake_quantize_s2_127_in_place, LinearBlock, LinearCache, LinearQatMode,
};
pub use loss::{
    bce_with_logits_loss_and_grad, bce_with_logits_loss_and_grad_f64,
    cosine_distance_loss_and_grad, cosine_distance_loss_and_grad_f64, cross_entropy_loss_and_grad,
    cross_entropy_loss_and_grad_f64, huber_loss_and_grad, huber_loss_and_grad_f64,
    sigreg_epps_pulley_loss_and_grad, sigreg_epps_pulley_loss_and_grad_f64, DEFAULT_SIGREG_SLICES,
};
pub use norm::{RmsNormBlock, RmsNormCache, S2TripletNormBlock, S2TripletNormCache};
pub use spinor_grad::{
    cayley_forward3, cayley_jvp3, cayley_resolvent3, cayley_vjp3, CayleyBaoabBlock,
    CayleyBaoabCache, GlialBallSquashBlock, GlialBallSquashCache, ImplicitCayleyBlock,
    ImplicitCayleyCache,
};
