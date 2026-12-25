//! Gaussian-process regression with an RBF kernel.

use dsml_core::{validation::check_xy, DsmlError, Estimator, Matrix, Result};
use dsml_numerical::linalg;

#[derive(Clone, Debug, dsml_derive::State)]
pub struct GaussianProcessRegressor {
    pub length_scale: f64,
    pub signal_var: f64,
    pub noise: f64,
    /// Choose the length scale by maximising the log marginal likelihood over a grid.
    pub optimize: bool,
    x_: Option<Matrix>,
    l_: Option<Matrix>,
    alpha_: Vec<f64>,
    y_mean: f64,
    pub log_marginal_likelihood_: f64,
}
impl GaussianProcessRegressor {
    pub fn new(length_scale: f64, noise: f64) -> Self {
        GaussianProcessRegressor {
            length_scale,
            signal_var: 1.0,
            noise,
            optimize: true,
            x_: None,
            l_: None,
            alpha_: vec![],
            y_mean: 0.0,
            log_marginal_likelihood_: f64::NAN,
        }
    }
    fn k(&self, a: &[f64], b: &[f64], ls: f64) -> f64 {
        let d: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum();
        self.signal_var * (-0.5 * d / (ls * ls)).exp()
    }
    /// Pairwise squared distances `n × n`, rows in parallel.
    fn sq_dists(x: &Matrix) -> Vec<f64> {
        let n = x.nrows();
        let threads = if n * n * x.ncols() >= 1 << 18 {
            dsml_core::parallel::default_threads()
        } else {
            1
        };
        dsml_core::parallel::par_range(n, threads, |i| {
            (0..n)
                .map(|j| {
                    x.row(i)
                        .iter()
                        .zip(x.row(j))
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                })
                .collect::<Vec<f64>>()
        })
        .concat()
    }
    fn fit_ls(&self, d2: &[f64], yc: &[f64], ls: f64) -> Result<(Matrix, Vec<f64>, f64)> {
        let n = yc.len();
        let kmat = Matrix::from_fn(n, n, |i, j| {
            self.signal_var * (-0.5 * d2[i * n + j] / (ls * ls)).exp()
                + if i == j { self.noise + 1e-10 } else { 0.0 }
        });
        let l = linalg::cholesky(&kmat)?;
        let alpha = linalg::cholesky_solve(&l, yc);
        let lml = -0.5 * yc.iter().zip(&alpha).map(|(a, b)| a * b).sum::<f64>()
            - (0..n).map(|i| l.get(i, i).ln()).sum::<f64>()
            - 0.5 * n as f64 * (2.0 * std::f64::consts::PI).ln();
        Ok((l, alpha, lml))
    }
    /// Predictive mean and standard deviation (latent function, without noise).
    pub fn predict_dist(&self, x: &Matrix) -> Result<(Vec<f64>, Vec<f64>)> {
        let (xt, l) = match (&self.x_, &self.l_) {
            (Some(a), Some(b)) => (a, b),
            _ => return Err(DsmlError::not_fitted("GaussianProcessRegressor")),
        };
        // test points are independent: rows in parallel; v = L⁻¹ k by forward substitution
        let threads = if x.nrows() * xt.nrows() * xt.nrows() >= 1 << 20 {
            dsml_core::parallel::default_threads()
        } else {
            1
        };
        let out = dsml_core::parallel::par_range(x.nrows(), threads, |r| {
            let ks: Vec<f64> = (0..xt.nrows())
                .map(|i| self.k(x.row(r), xt.row(i), self.length_scale))
                .collect();
            let mu = self.y_mean + ks.iter().zip(&self.alpha_).map(|(a, b)| a * b).sum::<f64>();
            let n = ks.len();
            let mut v = vec![0.0; n];
            for i in 0..n {
                let row = l.row(i);
                v[i] = (ks[i] - dsml_core::simd::dot(&row[..i], &v[..i])) / row[i];
            }
            let sd = (self.signal_var - v.iter().map(|a| a * a).sum::<f64>())
                .max(1e-12)
                .sqrt();
            (mu, sd)
        });
        Ok(out.into_iter().unzip())
    }
}
impl Estimator for GaussianProcessRegressor {
    fn name(&self) -> &'static str {
        "GaussianProcessRegressor"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        check_xy(x, y)?;
        if x.nrows() > 5000 {
            return Err(DsmlError::resource(
                "exact GP limited to 5000 samples (O(n^3))",
            ));
        }
        self.y_mean = y.iter().sum::<f64>() / y.len() as f64;
        let yc: Vec<f64> = y.iter().map(|v| v - self.y_mean).collect();
        let cands: Vec<f64> = if self.optimize {
            (0..20).map(|i| 0.05 * 1.35f64.powi(i)).collect()
        } else {
            vec![self.length_scale]
        };
        let d2 = Self::sq_dists(x);
        // candidates are independent: score them in parallel, keeping only the likelihood
        // (the factor of the winner is recomputed below, so memory stays at one factor per
        // thread); the first best candidate wins, as in a sequential scan
        // each running candidate holds a kernel matrix and its factor (16·n² bytes): stay
        // within about 2 GB of them
        let per_task = 16 * x.nrows() * x.nrows();
        let threads = dsml_core::parallel::default_threads()
            .min((2usize << 30) / per_task.max(1))
            .max(1);
        let scores = dsml_core::parallel::par_map(&cands, threads, |&ls| {
            self.fit_ls(&d2, &yc, ls).ok().map(|r| r.2)
        });
        let mut best: Option<(f64, f64)> = None;
        for (&ls, lml) in cands.iter().zip(scores) {
            if let Some(lml) = lml {
                if best.map(|b| lml > b.1).unwrap_or(true) {
                    best = Some((ls, lml));
                }
            }
        }
        let (ls, _) =
            best.ok_or_else(|| DsmlError::numerical("kernel matrix not positive definite"))?;
        let (l, a, lml) = self.fit_ls(&d2, &yc, ls)?;
        self.length_scale = ls;
        self.l_ = Some(l);
        self.alpha_ = a;
        self.log_marginal_likelihood_ = lml;
        self.x_ = Some(x.clone());
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        Ok(self.predict_dist(x)?.0)
    }
    fn box_clone(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }
    dsml_core::state_methods!();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gp_interpolates_sine() {
        let x = Matrix::from_fn(30, 1, |r, _| r as f64 * 0.2);
        let y: Vec<f64> = (0..30).map(|r| (r as f64 * 0.2).sin()).collect();
        let mut gp = GaussianProcessRegressor::new(1.0, 1e-4);
        gp.fit(&x, &y).unwrap();
        let q = Matrix::from_vec(2, 1, vec![2.5, 20.0]).unwrap();
        let (mu, sd) = gp.predict_dist(&q).unwrap();
        assert!((mu[0] - 2.5f64.sin()).abs() < 0.01, "{mu:?}");
        assert!(sd[1] > 0.5 && sd[0] < 0.05, "{sd:?}");
    }
}
