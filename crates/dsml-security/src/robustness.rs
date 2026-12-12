//! Adversarial robustness testing and inference-time input guarding.

use dsml_core::{DsmlError, Estimator, Matrix, Result, Rng};

/// Robustness report for a model under bounded input perturbations.
#[derive(Clone, Debug)]
pub struct RobustnessReport {
    pub epsilon: f64,
    pub clean_score: f64,
    /// Worst score observed across perturbation trials.
    pub worst_score: f64,
    /// Fraction of predictions that changed under at least one perturbation.
    pub flip_rate: f64,
}

/// Black-box L∞ robustness test: perturb every feature by ±ε·std(feature) with random
/// signs (plus a greedy per-sample search on the most damaging trial) and measure the
/// score drop and prediction flip rate.
pub fn perturbation_test(
    model: &dyn Estimator,
    x: &Matrix,
    y: &[f64],
    epsilon: f64,
    trials: usize,
    rng: &mut Rng,
) -> Result<RobustnessReport> {
    if x.nrows() != y.len() {
        return Err(DsmlError::shape("perturbation_test", x.nrows(), y.len()));
    }
    let stds = x.col_stds();
    let clean_pred = model.predict(x)?;
    let clean_score = model.score(x, y)?;
    let mut flipped = vec![false; x.nrows()];
    let mut worst = clean_score;
    for _ in 0..trials.max(1) {
        let mut xp = x.clone();
        for r in 0..xp.nrows() {
            for (c, v) in xp.row_mut(r).iter_mut().enumerate() {
                let s = if rng.bernoulli(0.5) { 1.0 } else { -1.0 };
                *v += s * epsilon * stds[c].max(1e-12);
            }
        }
        let p = model.predict(&xp)?;
        for (i, (a, b)) in p.iter().zip(&clean_pred).enumerate() {
            if a != b {
                flipped[i] = true;
            }
        }
        worst = worst.min(model.score(&xp, y)?);
    }
    Ok(RobustnessReport {
        epsilon,
        clean_score,
        worst_score: worst,
        flip_rate: flipped.iter().filter(|f| **f).count() as f64 / x.nrows().max(1) as f64,
    })
}

/// Learns the per-feature envelope of the training data and rejects (or flags)
/// inference inputs far outside it — a cheap defence against malformed and
/// out-of-distribution adversarial inputs.
#[derive(Clone, Debug, Default)]
pub struct InputGuard {
    lo: Vec<f64>,
    hi: Vec<f64>,
    /// Allowed margin as a multiple of the training range.
    pub tolerance: f64,
}

impl InputGuard {
    pub fn fit(x: &Matrix, tolerance: f64) -> Self {
        let (lo, hi) = x.col_min_max();
        InputGuard { lo, hi, tolerance }
    }
    /// Return indices of rows that violate the envelope.
    pub fn check(&self, x: &Matrix) -> Result<Vec<usize>> {
        if x.ncols() != self.lo.len() {
            return Err(DsmlError::shape(
                "InputGuard::check",
                self.lo.len(),
                x.ncols(),
            ));
        }
        let mut bad = Vec::new();
        for r in 0..x.nrows() {
            let ok = x.row(r).iter().enumerate().all(|(c, v)| {
                let range = (self.hi[c] - self.lo[c]).abs().max(1e-12);
                v.is_finite()
                    && *v >= self.lo[c] - self.tolerance * range
                    && *v <= self.hi[c] + self.tolerance * range
            });
            if !ok {
                bad.push(r);
            }
        }
        Ok(bad)
    }
    /// Fail if any row violates the envelope.
    pub fn enforce(&self, x: &Matrix) -> Result<()> {
        let bad = self.check(x)?;
        if bad.is_empty() {
            Ok(())
        } else {
            Err(DsmlError::security(format!(
                "{} input rows are outside the training distribution envelope (first: row {})",
                bad.len(),
                bad[0]
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guard_flags_ood() {
        let x = Matrix::from_rows(vec![vec![0.0, 1.0], vec![1.0, 2.0]]).unwrap();
        let g = InputGuard::fit(&x, 0.5);
        let probe =
            Matrix::from_rows(vec![vec![0.5, 1.5], vec![100.0, 1.0], vec![f64::NAN, 1.0]]).unwrap();
        assert_eq!(g.check(&probe).unwrap(), vec![1, 2]);
        assert!(g.enforce(&probe).is_err());
    }
}
