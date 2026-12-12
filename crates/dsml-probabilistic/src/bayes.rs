//! Conjugate Bayesian models.

use dsml_core::{validation::check_xy, DsmlError, Estimator, Matrix, Result, Rng};
use dsml_numerical::linalg;

/// Bayesian linear regression with Gaussian prior w ~ N(0, α⁻¹ I) and noise precision β.
/// Gives a full posterior over weights and predictive standard deviations.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct BayesianLinearRegression {
    pub alpha: f64,
    pub beta: f64,
    pub mean_: Vec<f64>,
    pub cov_: Option<Matrix>,
}
impl BayesianLinearRegression {
    pub fn new(alpha: f64, beta: f64) -> Self {
        BayesianLinearRegression {
            alpha,
            beta,
            mean_: vec![],
            cov_: None,
        }
    }
    fn design(x: &Matrix) -> Matrix {
        Matrix::from_fn(x.nrows(), x.ncols() + 1, |r, c| {
            if c == 0 {
                1.0
            } else {
                x.get(r, c - 1)
            }
        })
    }
    /// Predictive mean and standard deviation.
    pub fn predict_dist(&self, x: &Matrix) -> Result<(Vec<f64>, Vec<f64>)> {
        let cov = self
            .cov_
            .as_ref()
            .ok_or_else(|| DsmlError::not_fitted("BayesianLinearRegression"))?;
        let phi = Self::design(x);
        let mut mu = vec![];
        let mut sd = vec![];
        for r in 0..phi.nrows() {
            let row = phi.row(r);
            mu.push(row.iter().zip(&self.mean_).map(|(a, b)| a * b).sum());
            let s = cov.matvec(row)?;
            sd.push((1.0 / self.beta + row.iter().zip(&s).map(|(a, b)| a * b).sum::<f64>()).sqrt());
        }
        Ok((mu, sd))
    }
}
impl Estimator for BayesianLinearRegression {
    fn name(&self) -> &'static str {
        "BayesianLinearRegression"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        check_xy(x, y)?;
        let phi = Self::design(x);
        let mut a = phi.gram().scale(self.beta);
        for i in 0..a.nrows() {
            a.set(i, i, a.get(i, i) + self.alpha);
        }
        let cov = linalg::inverse(&a)?;
        let pty = phi.transpose().matvec(y)?;
        self.mean_ = cov.matvec(&pty)?.iter().map(|v| v * self.beta).collect();
        self.cov_ = Some(cov);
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

/// Result of a Bayesian A/B test with Beta(1,1) priors on conversion rates.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct AbTestResult {
    /// P(rate_B > rate_A | data).
    pub prob_b_better: f64,
    /// Posterior expected relative lift (B − A) / A.
    pub expected_lift: f64,
    /// 95 % credible interval of the absolute difference B − A.
    pub diff_ci: (f64, f64),
}

/// Monte-Carlo Beta–Binomial A/B test.
pub fn ab_test(
    conv_a: u64,
    n_a: u64,
    conv_b: u64,
    n_b: u64,
    draws: usize,
    seed: u64,
) -> AbTestResult {
    let mut rng = Rng::new(seed);
    let draws = draws.max(2);
    let mut diffs = Vec::with_capacity(draws);
    let mut wins = 0usize;
    let mut lift = 0.0;
    for _ in 0..draws {
        let a = rng.beta(1.0 + conv_a as f64, 1.0 + n_a.saturating_sub(conv_a) as f64);
        let b = rng.beta(1.0 + conv_b as f64, 1.0 + n_b.saturating_sub(conv_b) as f64);
        if b > a {
            wins += 1;
        }
        lift += (b - a) / a.max(1e-12);
        diffs.push(b - a);
    }
    diffs.sort_by(f64::total_cmp);
    let q = |p: f64| diffs[((draws - 1) as f64 * p) as usize];
    AbTestResult {
        prob_b_better: wins as f64 / draws as f64,
        expected_lift: lift / draws as f64,
        diff_ci: (q(0.025), q(0.975)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn blr_and_ab() {
        let mut rng = Rng::new(0);
        let x = Matrix::from_fn(200, 1, |_, _| rng.uniform(-2.0, 2.0));
        let y: Vec<f64> = (0..200)
            .map(|r| 1.0 + 3.0 * x.get(r, 0) + 0.1 * rng.normal())
            .collect();
        let mut m = BayesianLinearRegression::new(1e-3, 100.0);
        m.fit(&x, &y).unwrap();
        assert!((m.mean_[1] - 3.0).abs() < 0.05);
        let (_, sd_in) = m
            .predict_dist(&Matrix::from_vec(1, 1, vec![0.0]).unwrap())
            .unwrap();
        let (_, sd_out) = m
            .predict_dist(&Matrix::from_vec(1, 1, vec![50.0]).unwrap())
            .unwrap();
        assert!(sd_out[0] > sd_in[0]);
        let r = ab_test(100, 1000, 140, 1000, 20000, 1);
        assert!(r.prob_b_better > 0.99 && r.diff_ci.0 > 0.0);
    }
}
