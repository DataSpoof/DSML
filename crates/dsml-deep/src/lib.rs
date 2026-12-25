//! # dsml-deep
//!
//! Neural networks on top of [`dsml_tensor`]'s autograd.
//!
//! Parameters live in a [`ParamStore`] (plain tensors, `Send + Sync`, serialisable to
//! safetensors). Each training step binds them onto a fresh [`dsml_tensor::Tape`],
//! runs the forward pass, back-propagates, and lets an [`optim::Optimizer`] update
//! the store.
//!
//! ```
//! use dsml_deep::{layers::Linear, optim::{Adam, Optimizer}, ParamStore};
//! use dsml_tensor::{Tape, Tensor};
//! use dsml_core::Rng;
//! let mut ps = ParamStore::new();
//! let lin = Linear::new(&mut ps, "fc", 1, 1, &mut Rng::new(0));
//! let mut opt = Adam::new(0.1);
//! let x = Tensor::new(&[4, 1], vec![0., 1., 2., 3.]).unwrap();
//! let y = Tensor::new(&[4, 1], vec![1., 3., 5., 7.]).unwrap(); // y = 2x + 1
//! for _ in 0..300 {
//!     let tape = Tape::new();
//!     let p = ps.bind(&tape);
//!     let loss = lin.forward(&p, tape.constant(x.clone())).mse(&y);
//!     let g = p.grads(&tape.backward(loss));
//!     opt.step(&mut ps, &g);
//! }
//! assert!((ps.get("fc.weight").unwrap().data[0] - 2.0).abs() < 0.05);
//! ```

pub mod adversarial;
pub mod init;
pub mod layers;
pub mod mlp;
pub mod optim;
pub mod params;
pub mod private;
pub mod schedule;
pub mod train;

pub use params::{Bound, ParamStore};
