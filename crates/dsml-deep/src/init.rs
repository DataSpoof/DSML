//! Weight initialisation.

use dsml_core::Rng;
use dsml_tensor::Tensor;

/// Glorot/Xavier uniform: U(−a, a), a = sqrt(6 / (fan_in + fan_out)).
pub fn xavier_uniform(shape: &[usize], fan_in: usize, fan_out: usize, rng: &mut Rng) -> Tensor {
    let a = (6.0 / (fan_in + fan_out) as f32).sqrt();
    Tensor::uniform(shape, -a, a, rng)
}
/// He/Kaiming normal for ReLU: N(0, 2 / fan_in).
pub fn kaiming_normal(shape: &[usize], fan_in: usize, rng: &mut Rng) -> Tensor {
    Tensor::randn(shape, (2.0 / fan_in as f32).sqrt(), rng)
}
/// N(0, std) as used by GPT-style models.
pub fn normal(shape: &[usize], std: f32, rng: &mut Rng) -> Tensor {
    Tensor::randn(shape, std, rng)
}
