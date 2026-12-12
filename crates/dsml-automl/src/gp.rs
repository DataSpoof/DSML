//! Gaussian-process regression on the unit hypercube.

use dsml_core::{Matrix, Result};
use dsml_numerical::linalg;

#[derive(Clone, Copy, Debug, PartialEq, Eq, dsml_derive::State)]
pub enum Kernel {
    Rbf,
    Matern52,
}

/// Solve L v = b for lower-triangular L.
fn forward(l: &Matrix, b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut v = vec![0.0; n];
    for i in 0..n {
        let s: f64 = (0..i).map(|j| l.get(i, j) * v[j]).sum();
        v[i] = (b[i] - s) / l.get(i, i);
    }
    v
}

/// Zero-mean GP on standardised targets with a fitted length scale.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct GaussianProcess {
    pub kernel: Kernel,
    pub length_scale: f64,
    pub noise: f64,
    x: Vec<Vec<f64>>,
    l: Matrix,
    alpha: Vec<f64>,
    y_mean: f64,
    y_std: f64,
}
impl GaussianProcess {
    pub fn new(kernel: Kernel) -> Self {
        GaussianProcess {
            kernel,
            length_scale: 0.3,
            noise: 1e-6,
            x: vec![],
            l: Matrix::zeros(0, 0),
            alpha: vec![],
            y_mean: 0.0,
            y_std: 1.0,
        }
    }
    pub fn k(&self, a: &[f64], b: &[f64]) -> f64 {
        let r = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt()
            / self.length_scale;
        match self.kernel {
            Kernel::Rbf => (-0.5 * r * r).exp(),
            Kernel::Matern52 => {
                let s = 5f64.sqrt() * r;
                (1.0 + s + s * s / 3.0) * (-s).exp()
            }
        }
    }
    fn factor(&self, x: &[Vec<f64>], y: &[f64]) -> Result<(Matrix, Vec<f64>, f64)> {
        let n = x.len();
        let mut kmat = Matrix::from_fn(n, n, |i, j| self.k(&x[i], &x[j]));
        for i in 0..n {
            kmat.set(i, i, kmat.get(i, i) + self.noise);
        }
        let l = linalg::cholesky(&kmat)?;
        let alpha = linalg::cholesky_solve(&l, y);
        // log marginal likelihood
        let fit: f64 = y.iter().zip(&alpha).map(|(a, b)| a * b).sum();
        let logdet: f64 = (0..n).map(|i| l.get(i, i).ln()).sum::<f64>();
        let lml = -0.5 * fit - logdet - 0.5 * n as f64 * (2.0 * std::f64::consts::PI).ln();
        Ok((l, alpha, lml))
    }
    /// Fit; chooses the length scale (grid) maximising the marginal likelihood.
    pub fn fit(&mut self, x: &[Vec<f64>], y: &[f64]) -> Result<()> {
        self.y_mean = y.iter().sum::<f64>() / y.len() as f64;
        let var = y.iter().map(|v| (v - self.y_mean).powi(2)).sum::<f64>() / y.len() as f64;
        self.y_std = if var > 0.0 { var.sqrt() } else { 1.0 };
        let ys: Vec<f64> = y.iter().map(|v| (v - self.y_mean) / self.y_std).collect();
        let mut best: Option<(f64, f64, Matrix, Vec<f64>)> = None;
        for &ls in &[0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0] {
            for &nz in &[1e-6, 1e-3, 1e-2, 0.1] {
                let mut g = self.clone();
                g.length_scale = ls;
                g.noise = nz;
                if let Ok((l, a, lml)) = g.factor(x, &ys) {
                    if best.as_ref().map(|b| lml > b.0).unwrap_or(true) {
                        best = Some((lml, ls * 1000.0 + nz, l, a));
                        self.length_scale = ls;
                        self.noise = nz;
                    }
                }
            }
        }
        let (_, _, l, a) =
            best.ok_or_else(|| dsml_core::DsmlError::numerical("GP factorisation failed"))?;
        self.l = l;
        self.alpha = a;
        self.x = x.to_vec();
        Ok(())
    }
    /// Posterior mean and standard deviation (original target units).
    pub fn predict(&self, q: &[f64]) -> (f64, f64) {
        let ks: Vec<f64> = self.x.iter().map(|xi| self.k(xi, q)).collect();
        let mu: f64 = ks.iter().zip(&self.alpha).map(|(a, b)| a * b).sum();
        let v = forward(&self.l, &ks);
        let var = (1.0 + self.noise - v.iter().map(|a| a * a).sum::<f64>()).max(1e-12);
        (mu * self.y_std + self.y_mean, var.sqrt() * self.y_std)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interpolates() {
        let x: Vec<Vec<f64>> = (0..8).map(|i| vec![i as f64 / 7.0]).collect();
        let y: Vec<f64> = x.iter().map(|v| (6.0 * v[0]).sin()).collect();
        let mut gp = GaussianProcess::new(Kernel::Matern52);
        gp.fit(&x, &y).unwrap();
        let (m, s) = gp.predict(&[3.0 / 7.0]);
        assert!((m - y[3]).abs() < 1e-2 && s < 0.1);
        let (m2, _) = gp.predict(&[0.5]);
        assert!((m2 - 3f64.sin()).abs() < 0.2);
    }
}
