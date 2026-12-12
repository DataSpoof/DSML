//! # dsml-generative
//!
//! * [`vae`] — variational autoencoder (Gaussian encoder, reparameterisation, ELBO with β weighting)
//! * [`gan`] — generative adversarial network (non-saturating loss, MLP generator/discriminator)
//! * [`diffusion`] — DDPM (Ho et al. 2020): linear β schedule, ε-prediction network, ancestral sampling
//! * [`ngram`] — interpolated Kneser–Ney-style n-gram language model with sampling and perplexity
//!
//! All neural models operate on flat feature vectors (`n × d`, row-major `f32`).

pub mod diffusion;
pub mod gan;
pub mod ngram;
pub mod vae;

use dsml_core::Rng;
use dsml_deep::layers::Linear;
use dsml_deep::params::{Bound, ParamStore};
use dsml_tensor::Var;

/// Simple MLP used by the generative models (ReLU hidden layers, linear output).
#[derive(Clone, dsml_derive::State)]
pub(crate) struct Net {
    layers: Vec<Linear>,
}
impl Net {
    pub(crate) fn new(ps: &mut ParamStore, name: &str, sizes: &[usize], rng: &mut Rng) -> Self {
        Net {
            layers: sizes
                .windows(2)
                .enumerate()
                .map(|(i, w)| Linear::new(ps, &format!("{name}.{i}"), w[0], w[1], rng))
                .collect(),
        }
    }
    pub(crate) fn forward<'t>(&self, p: &Bound<'t>, mut x: Var<'t>) -> Var<'t> {
        let n = self.layers.len();
        for (i, l) in self.layers.iter().enumerate() {
            x = l.forward(p, x);
            if i + 1 < n {
                x = x.silu();
            }
        }
        x
    }
}
