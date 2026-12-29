//! # dsml-tensor
//!
//! N-dimensional `f32` tensors with broadcasting ([`Tensor`]) and a tape-based
//! reverse-mode autodiff engine ([`Tape`], [`Var`]). Supported differentiable ops:
//! arithmetic with broadcasting, matmul (batched), reshape/permute/narrow/cat,
//! reductions, exp/log/sqrt/abs/pow, ReLU/LeakyReLU/GELU/SiLU/sigmoid/tanh,
//! softmax/log-softmax, layer/RMS norm, cross-entropy, MSE, BCE-with-logits,
//! embedding lookup, dropout, conv2d (im2col), max-pool, global average pool.
//!
//! Every op is verified against finite differences in the test-suite.
//! CPU only; there is no GPU backend (see ROADMAP.md).

pub mod autograd;
mod fused;
pub mod tensor;

pub use autograd::{CsrF32, Grads, Tape, Var};
pub use fused::Activation;
pub use tensor::Tensor;
