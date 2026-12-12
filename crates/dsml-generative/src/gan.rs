//! Generative adversarial network (Goodfellow et al. 2014) with the non-saturating generator loss.

use crate::Net;
use dsml_core::{DsmlError, Result, Rng};
use dsml_deep::optim::{Adam, Optimizer};
use dsml_deep::params::ParamStore;
use dsml_tensor::{Tape, Tensor};

pub struct Gan {
    pub g_ps: ParamStore,
    pub d_ps: ParamStore,
    gen: Net,
    disc: Net,
    pub dim: usize,
    pub noise_dim: usize,
}

#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct GanHistory {
    pub d_loss: Vec<f32>,
    pub g_loss: Vec<f32>,
}

impl Gan {
    pub fn new(dim: usize, noise_dim: usize, hidden: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let (mut g_ps, mut d_ps) = (ParamStore::new(), ParamStore::new());
        let gen = Net::new(
            &mut g_ps,
            "gen",
            &[noise_dim, hidden, hidden, dim],
            &mut rng,
        );
        let disc = Net::new(&mut d_ps, "disc", &[dim, hidden, hidden, 1], &mut rng);
        Gan {
            g_ps,
            d_ps,
            gen,
            disc,
            dim,
            noise_dim,
        }
    }
    fn generate_tensor(&self, z: Tensor) -> Tensor {
        let tape = Tape::new();
        let p = self.g_ps.bind(&tape);
        self.gen.forward(&p, tape.constant(z)).value()
    }
    pub fn sample(&self, n: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        self.generate_tensor(Tensor::randn(&[n, self.noise_dim], 1.0, &mut rng))
            .data
    }
    /// Alternating updates: one discriminator step and one generator step per iteration.
    pub fn fit(
        &mut self,
        real: &[f32],
        iters: usize,
        batch: usize,
        lr: f32,
        seed: u64,
    ) -> Result<GanHistory> {
        if real.is_empty() || real.len() % self.dim != 0 {
            return Err(DsmlError::invalid("data length must be a multiple of dim"));
        }
        let n = real.len() / self.dim;
        let mut rng = Rng::new(seed);
        let mut d_opt = Adam::new(lr);
        let mut g_opt = Adam::new(lr);
        d_opt.beta1 = 0.5;
        g_opt.beta1 = 0.5;
        let mut h = GanHistory::default();
        for _ in 0..iters {
            // discriminator
            let idx: Vec<usize> = (0..batch).map(|_| rng.gen_range(n)).collect();
            let xr = Tensor::new(
                &[batch, self.dim],
                idx.iter()
                    .flat_map(|&i| real[i * self.dim..(i + 1) * self.dim].to_vec())
                    .collect(),
            )?;
            let xf = self.generate_tensor(Tensor::randn(&[batch, self.noise_dim], 1.0, &mut rng));
            let x = Tensor::cat(&[&xr, &xf], 0)?;
            let y = Tensor::new(
                &[2 * batch, 1],
                (0..2 * batch)
                    .map(|i| if i < batch { 1.0 } else { 0.0 })
                    .collect(),
            )?;
            let tape = Tape::new();
            let p = self.d_ps.bind(&tape);
            let dl = self.disc.forward(&p, tape.constant(x)).bce_with_logits(&y);
            h.d_loss.push(dl.item());
            let g = p.grads(&tape.backward(dl));
            d_opt.step(&mut self.d_ps, &g);
            // generator: maximise log D(G(z))
            let tape = Tape::new();
            let gp = self.g_ps.bind(&tape);
            let dp = self.d_ps.bind(&tape);
            let z = tape.constant(Tensor::randn(&[batch, self.noise_dim], 1.0, &mut rng));
            let logits = self.disc.forward(&dp, self.gen.forward(&gp, z));
            let gl = logits.bce_with_logits(&Tensor::ones(&[batch, 1]));
            h.g_loss.push(gl.item());
            let grads = tape.backward(gl);
            g_opt.step(&mut self.g_ps, &gp.grads(&grads));
        }
        Ok(h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gan_matches_gaussian_moments() {
        let mut rng = Rng::new(0);
        let real: Vec<f32> = (0..2000).map(|_| 3.0 + 0.5 * rng.normal() as f32).collect();
        let mut gan = Gan::new(1, 4, 32, 1);
        gan.fit(&real, 1500, 64, 2e-3, 2).unwrap();
        let s = gan.sample(2000, 3);
        let m = s.iter().sum::<f32>() / s.len() as f32;
        let sd = (s.iter().map(|v| (v - m).powi(2)).sum::<f32>() / s.len() as f32).sqrt();
        assert!(
            (m - 3.0).abs() < 0.3 && sd > 0.2 && sd < 1.0,
            "mean {m} sd {sd}"
        );
    }
}
