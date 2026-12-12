//! Split-conformal prediction: finite-sample, distribution-free coverage guarantees.

use dsml_core::{DsmlError, Estimator, Matrix, Result};

fn conformal_quantile(mut scores: Vec<f64>, alpha: f64) -> f64 {
    scores.sort_by(f64::total_cmp);
    let n = scores.len();
    let k = (((n + 1) as f64) * (1.0 - alpha)).ceil() as usize;
    if k > n || n == 0 {
        f64::INFINITY
    } else {
        scores[k.max(1) - 1]
    }
}

/// Wraps a fitted regressor; calibrates absolute residuals on held-out data.
#[derive(Clone, dsml_derive::State)]
pub struct ConformalRegressor {
    pub model: Box<dyn Estimator>,
    pub alpha: f64,
    q: Option<f64>,
}
impl ConformalRegressor {
    pub fn new(model: Box<dyn Estimator>, alpha: f64) -> Self {
        ConformalRegressor {
            model,
            alpha,
            q: None,
        }
    }
    pub fn calibrate(&mut self, x_cal: &Matrix, y_cal: &[f64]) -> Result<()> {
        let p = self.model.predict(x_cal)?;
        self.q = Some(conformal_quantile(
            p.iter().zip(y_cal).map(|(a, b)| (a - b).abs()).collect(),
            self.alpha,
        ));
        Ok(())
    }
    /// (lower, upper) intervals with ≥ 1 − α marginal coverage.
    pub fn predict_interval(&self, x: &Matrix) -> Result<Vec<(f64, f64)>> {
        let q = self
            .q
            .ok_or_else(|| DsmlError::not_fitted("ConformalRegressor (call calibrate)"))?;
        Ok(self
            .model
            .predict(x)?
            .into_iter()
            .map(|p| (p - q, p + q))
            .collect())
    }
}

/// Wraps a fitted probabilistic classifier; score = 1 − p(true class) (LAC).
#[derive(Clone, dsml_derive::State)]
pub struct ConformalClassifier {
    pub model: Box<dyn Estimator>,
    pub alpha: f64,
    q: Option<f64>,
}
impl ConformalClassifier {
    pub fn new(model: Box<dyn Estimator>, alpha: f64) -> Self {
        ConformalClassifier {
            model,
            alpha,
            q: None,
        }
    }
    fn classes(&self) -> Result<Vec<f64>> {
        let c = self.model.classes();
        if c.is_empty() {
            return Err(DsmlError::invalid("model exposes no classes"));
        }
        Ok(c.to_vec())
    }
    pub fn calibrate(&mut self, x_cal: &Matrix, y_cal: &[f64]) -> Result<()> {
        let proba = self.model.predict_proba(x_cal)?;
        let classes = self.classes()?;
        let scores = (0..proba.nrows())
            .map(|r| match classes.iter().position(|c| *c == y_cal[r]) {
                Some(c) => 1.0 - proba.get(r, c),
                None => 1.0,
            })
            .collect();
        self.q = Some(conformal_quantile(scores, self.alpha));
        Ok(())
    }
    /// Prediction sets (class labels) with ≥ 1 − α coverage.
    pub fn predict_set(&self, x: &Matrix) -> Result<Vec<Vec<f64>>> {
        let q = self
            .q
            .ok_or_else(|| DsmlError::not_fitted("ConformalClassifier (call calibrate)"))?;
        let proba = self.model.predict_proba(x)?;
        let classes = self.classes()?;
        Ok((0..proba.nrows())
            .map(|r| {
                classes
                    .iter()
                    .enumerate()
                    .filter(|(c, _)| 1.0 - proba.get(r, *c) <= q)
                    .map(|(_, l)| *l)
                    .collect()
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bayes::BayesianLinearRegression;
    use dsml_core::Rng;
    #[test]
    fn coverage_holds() {
        let mut rng = Rng::new(5);
        let gen = |rng: &mut Rng, n: usize| {
            let x = Matrix::from_fn(n, 1, |_, _| rng.uniform(0.0, 1.0));
            let y: Vec<f64> = (0..n).map(|r| 2.0 * x.get(r, 0) + rng.normal()).collect();
            (x, y)
        };
        let (xt, yt) = gen(&mut rng, 300);
        let (xc, yc) = gen(&mut rng, 500);
        let (xe, ye) = gen(&mut rng, 2000);
        let mut m = BayesianLinearRegression::new(1e-3, 1.0);
        m.fit(&xt, &yt).unwrap();
        let mut c = ConformalRegressor::new(Box::new(m), 0.1);
        c.calibrate(&xc, &yc).unwrap();
        let iv = c.predict_interval(&xe).unwrap();
        let cov = iv
            .iter()
            .zip(&ye)
            .filter(|((l, h), y)| l <= *y && **y <= *h)
            .count() as f64
            / 2000.0;
        assert!((cov - 0.9).abs() < 0.03, "{cov}");
    }
}
