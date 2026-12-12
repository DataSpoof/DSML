//! Variational autoencoder (Kingma & Welling 2014).

use crate::Net;
use dsml_core::{DsmlError, Result, Rng};
use dsml_deep::optim::{Adam, Optimizer};
use dsml_deep::params::ParamStore;
use dsml_deep::train::batches;
use dsml_tensor::{Tape, Tensor};

pub struct Vae {
    pub ps: ParamStore,
    enc: Net,
    dec: Net,
    pub dim: usize,
    pub latent: usize,
    /// KL weight (β-VAE when ≠ 1).
    pub beta: f32,
}

impl Vae {
    pub fn new(dim: usize, hidden: usize, latent: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut ps = ParamStore::new();
        let enc = Net::new(&mut ps, "enc", &[dim, hidden, hidden, 2 * latent], &mut rng);
        let dec = Net::new(&mut ps, "dec", &[latent, hidden, hidden, dim], &mut rng);
        Vae {
            ps,
            enc,
            dec,
            dim,
            latent,
            beta: 1.0,
        }
    }
    /// Train on `x` (n × dim). Returns per-epoch mean negative ELBO.
    pub fn fit(
        &mut self,
        x: &[f32],
        epochs: usize,
        batch_size: usize,
        lr: f32,
        seed: u64,
    ) -> Result<Vec<f32>> {
        if x.is_empty() || x.len() % self.dim != 0 {
            return Err(DsmlError::invalid("data length must be a multiple of dim"));
        }
        let n = x.len() / self.dim;
        let mut rng = Rng::new(seed);
        let mut opt = Adam::new(lr);
        let mut hist = vec![];
        for _ in 0..epochs {
            let mut tot = 0.0;
            let bs = batches(n, batch_size, true, &mut rng);
            for b in &bs {
                let m = b.len();
                let xb: Vec<f32> = b
                    .iter()
                    .flat_map(|&i| x[i * self.dim..(i + 1) * self.dim].to_vec())
                    .collect();
                let xt = Tensor::new(&[m, self.dim], xb)?;
                let tape = Tape::new();
                let p = self.ps.bind(&tape);
                let h = self.enc.forward(&p, tape.constant(xt.clone()));
                let mu = h.narrow(1, 0, self.latent);
                let logvar = h.narrow(1, self.latent, self.latent);
                let eps = tape.constant(Tensor::randn(&[m, self.latent], 1.0, &mut rng));
                let z = mu.add(logvar.mul_scalar(0.5).exp().mul(eps));
                let recon = self.dec.forward(&p, z);
                // Gaussian likelihood with unit variance → 0.5·SSE per sample
                let rec = recon
                    .sub(tape.constant(xt))
                    .pow_scalar(2.0)
                    .sum()
                    .mul_scalar(0.5 / m as f32);
                // KL(q||p) = -0.5 Σ (1 + logvar − μ² − e^logvar)
                let kl = logvar
                    .add_scalar(1.0)
                    .sub(mu.pow_scalar(2.0))
                    .sub(logvar.exp())
                    .sum()
                    .mul_scalar(-0.5 / m as f32);
                let loss = rec.add(kl.mul_scalar(self.beta));
                tot += loss.item();
                let g = p.grads(&tape.backward(loss));
                opt.step(&mut self.ps, &g);
            }
            hist.push(tot / bs.len() as f32);
        }
        Ok(hist)
    }
    /// Posterior means of the latent code (n × latent).
    pub fn encode(&self, x: &[f32]) -> Result<Vec<f32>> {
        let n = x.len() / self.dim;
        let tape = Tape::new();
        let p = self.ps.bind(&tape);
        let h = self
            .enc
            .forward(&p, tape.constant(Tensor::new(&[n, self.dim], x.to_vec())?));
        Ok(h.narrow(1, 0, self.latent).value().data)
    }
    pub fn decode(&self, z: &[f32]) -> Result<Vec<f32>> {
        let n = z.len() / self.latent;
        let tape = Tape::new();
        let p = self.ps.bind(&tape);
        Ok(self
            .dec
            .forward(
                &p,
                tape.constant(Tensor::new(&[n, self.latent], z.to_vec())?),
            )
            .value()
            .data)
    }
    /// Draw `n` samples by decoding z ~ N(0, I).
    pub fn sample(&self, n: usize, seed: u64) -> Result<Vec<f32>> {
        let mut rng = Rng::new(seed);
        self.decode(&Tensor::randn(&[n, self.latent], 1.0, &mut rng).data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vae_learns_a_line_manifold() {
        // 3-D data on a 1-D line: x = t·(1, 2, -1) + small noise
        let mut rng = Rng::new(0);
        let mut x = vec![];
        for _ in 0..512 {
            let t = rng.normal() as f32;
            x.extend(
                [t, 2.0 * t, -t]
                    .iter()
                    .map(|v| v + 0.05 * rng.normal() as f32),
            );
        }
        let mut vae = Vae::new(3, 32, 1, 1);
        let h = vae.fit(&x, 60, 64, 3e-3, 2).unwrap();
        assert!(h.last().unwrap() < &(h[0] * 0.6), "{h:?}"); // floor ≈ 1.3 nats with a unit-variance decoder
        let s = vae.sample(500, 3).unwrap();
        // samples should lie near the line: residual from projection small relative to spread
        let mut resid = 0.0;
        let mut spread = 0.0;
        for r in s.chunks(3) {
            let t = (r[0] + 2.0 * r[1] - r[2]) / 6.0;
            resid += (r[0] - t).powi(2) + (r[1] - 2.0 * t).powi(2) + (r[2] + t).powi(2);
            spread += r.iter().map(|v| v * v).sum::<f32>();
        }
        assert!(resid / spread < 0.05, "{}", resid / spread);
        assert_eq!(vae.encode(&x[..6]).unwrap().len(), 2);
    }
}
