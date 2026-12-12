//! Denoising diffusion probabilistic model (Ho, Jain & Abbeel 2020) for vector data.

use crate::Net;
use dsml_core::{DsmlError, Result, Rng};
use dsml_deep::optim::{Adam, Optimizer};
use dsml_deep::params::ParamStore;
use dsml_tensor::{Tape, Tensor};

const TIME_FEATS: usize = 16;

pub struct Ddpm {
    pub ps: ParamStore,
    net: Net,
    pub dim: usize,
    pub steps: usize,
    betas: Vec<f32>,
    alphas: Vec<f32>,
    alpha_bar: Vec<f32>,
}

fn time_embedding(t: usize, steps: usize) -> [f32; TIME_FEATS] {
    let mut e = [0.0; TIME_FEATS];
    let x = t as f32 / steps as f32;
    for k in 0..TIME_FEATS / 2 {
        let f = (k as f32 + 1.0) * std::f32::consts::PI;
        e[2 * k] = (f * x).sin();
        e[2 * k + 1] = (f * x).cos();
    }
    e
}

impl Ddpm {
    /// Linear β schedule from 1e-4 to 0.02 (scaled to `steps`).
    pub fn new(dim: usize, hidden: usize, steps: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut ps = ParamStore::new();
        let net = Net::new(
            &mut ps,
            "eps",
            &[dim + TIME_FEATS, hidden, hidden, hidden, dim],
            &mut rng,
        );
        let scale = 1000.0 / steps as f32;
        let betas: Vec<f32> = (0..steps)
            .map(|i| scale * (1e-4 + (0.02 - 1e-4) * i as f32 / (steps - 1).max(1) as f32))
            .map(|b| b.min(0.999))
            .collect();
        let alphas: Vec<f32> = betas.iter().map(|b| 1.0 - b).collect();
        let mut alpha_bar = vec![];
        let mut acc = 1.0;
        for a in &alphas {
            acc *= a;
            alpha_bar.push(acc);
        }
        Ddpm {
            ps,
            net,
            dim,
            steps,
            betas,
            alphas,
            alpha_bar,
        }
    }
    fn net_input(&self, x: &[f32], ts: &[usize]) -> Tensor {
        let n = ts.len();
        let mut v = Vec::with_capacity(n * (self.dim + TIME_FEATS));
        for i in 0..n {
            v.extend_from_slice(&x[i * self.dim..(i + 1) * self.dim]);
            v.extend_from_slice(&time_embedding(ts[i], self.steps));
        }
        Tensor::new(&[n, self.dim + TIME_FEATS], v).expect("shape")
    }
    /// Train the ε-prediction network with the simple loss ‖ε − ε_θ(√ᾱ x₀ + √(1−ᾱ) ε, t)‖².
    pub fn fit(
        &mut self,
        data: &[f32],
        iters: usize,
        batch: usize,
        lr: f32,
        seed: u64,
    ) -> Result<Vec<f32>> {
        if data.is_empty() || data.len() % self.dim != 0 {
            return Err(DsmlError::invalid("data length must be a multiple of dim"));
        }
        let n = data.len() / self.dim;
        let mut rng = Rng::new(seed);
        let mut opt = Adam::new(lr);
        let mut hist = vec![];
        for _ in 0..iters {
            let ts: Vec<usize> = (0..batch).map(|_| rng.gen_range(self.steps)).collect();
            let eps: Vec<f32> = (0..batch * self.dim).map(|_| rng.normal() as f32).collect();
            let mut xt = vec![0.0; batch * self.dim];
            for b in 0..batch {
                let i = rng.gen_range(n);
                let ab = self.alpha_bar[ts[b]];
                for d in 0..self.dim {
                    xt[b * self.dim + d] = ab.sqrt() * data[i * self.dim + d]
                        + (1.0 - ab).sqrt() * eps[b * self.dim + d];
                }
            }
            let tape = Tape::new();
            let p = self.ps.bind(&tape);
            let pred = self
                .net
                .forward(&p, tape.constant(self.net_input(&xt, &ts)));
            let loss = pred.mse(&Tensor::new(&[batch, self.dim], eps)?);
            hist.push(loss.item());
            let g = p.grads(&tape.backward(loss));
            opt.step(&mut self.ps, &g);
        }
        Ok(hist)
    }
    /// Ancestral sampling from x_T ~ N(0, I).
    pub fn sample(&self, n: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        let mut x: Vec<f32> = (0..n * self.dim).map(|_| rng.normal() as f32).collect();
        for t in (0..self.steps).rev() {
            let tape = Tape::new();
            let p = self.ps.bind(&tape);
            let eps = self
                .net
                .forward(&p, tape.constant(self.net_input(&x, &vec![t; n])))
                .value()
                .data;
            let (a, ab, b) = (self.alphas[t], self.alpha_bar[t], self.betas[t]);
            for i in 0..x.len() {
                let mean = (x[i] - b / (1.0 - ab).sqrt() * eps[i]) / a.sqrt();
                x[i] = mean
                    + if t > 0 {
                        b.sqrt() * rng.normal() as f32
                    } else {
                        0.0
                    };
            }
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ddpm_learns_bimodal_mixture() {
        let mut rng = Rng::new(0);
        let data: Vec<f32> = (0..2000)
            .flat_map(|i| {
                let c = if i % 2 == 0 { -2.0 } else { 2.0 };
                [c + 0.2 * rng.normal() as f32, 0.2 * rng.normal() as f32]
            })
            .collect();
        let mut m = Ddpm::new(2, 64, 50, 1);
        let h = m.fit(&data, 2500, 128, 2e-3, 2).unwrap();
        let early: f32 = h[..50].iter().sum::<f32>() / 50.0;
        let late: f32 = h[h.len() - 50..].iter().sum::<f32>() / 50.0;
        assert!(late < early);
        let s = m.sample(400, 3);
        let xs: Vec<f32> = s.chunks(2).map(|p| p[0]).collect();
        let left = xs.iter().filter(|&&x| x < -1.0).count();
        let right = xs.iter().filter(|&&x| x > 1.0).count();
        assert!(
            left > 100 && right > 100 && left + right > 320,
            "left {left} right {right}"
        );
    }
}
