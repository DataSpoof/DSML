//! # dsml-optimization
//!
//! Making models smaller and faster:
//!
//! * [`quant`] — symmetric per-channel int8 and packed int4 weight quantisation,
//!   quantised matmul, error reports
//! * [`half`] — IEEE f16 and bfloat16 conversion (bit-exact round-to-nearest-even)
//! * [`prune`] — unstructured magnitude pruning and structured (row / channel) pruning
//! * [`distill`] — knowledge-distillation loss (Hinton et al. 2015) on the autograd tape
//! * [`fusion`] — an elementwise expression IR whose chains are fused into one pass
//!
//! What is *not* here (see ROADMAP.md): quantisation-aware training, GPTQ/AWQ,
//! sparse kernels, and code generation for accelerators.

pub mod distill;
pub mod fusion;
pub mod half;
pub mod prune;
pub mod quant;
