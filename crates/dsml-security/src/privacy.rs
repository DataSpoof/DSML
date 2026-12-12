//! Privacy: differential-privacy mechanisms with a budget accountant, k-anonymity
//! checks and membership-inference risk assessment.

use dsml_core::{DsmlError, Result, Rng};
use std::collections::HashMap;

/// Laplace mechanism: value + Lap(sensitivity / ε).
pub fn laplace_mechanism(value: f64, sensitivity: f64, epsilon: f64, rng: &mut Rng) -> f64 {
    value + rng.laplace(sensitivity / epsilon)
}

/// Gaussian mechanism for (ε, δ)-DP (classic calibration, ε < 1).
pub fn gaussian_mechanism(
    value: f64,
    sensitivity: f64,
    epsilon: f64,
    delta: f64,
    rng: &mut Rng,
) -> f64 {
    let sigma = sensitivity * (2.0 * (1.25 / delta).ln()).sqrt() / epsilon;
    value + rng.gaussian(0.0, sigma)
}

/// Tracks cumulative privacy loss (basic sequential composition).
#[derive(Clone, Debug)]
pub struct PrivacyBudget {
    total: f64,
    spent: f64,
}

impl PrivacyBudget {
    pub fn new(total_epsilon: f64) -> Self {
        PrivacyBudget {
            total: total_epsilon,
            spent: 0.0,
        }
    }
    pub fn spend(&mut self, epsilon: f64) -> Result<()> {
        if self.spent + epsilon > self.total + 1e-12 {
            return Err(DsmlError::security(format!(
                "privacy budget exhausted: spent {:.3} of {:.3}, requested {epsilon:.3}",
                self.spent, self.total
            )));
        }
        self.spent += epsilon;
        Ok(())
    }
    pub fn remaining(&self) -> f64 {
        self.total - self.spent
    }
}

/// ε-DP mean of values clipped to [lo, hi].
pub fn dp_mean(
    values: &[f64],
    lo: f64,
    hi: f64,
    epsilon: f64,
    budget: &mut PrivacyBudget,
    rng: &mut Rng,
) -> Result<f64> {
    if values.is_empty() {
        return Err(DsmlError::invalid("dp_mean of empty data"));
    }
    budget.spend(epsilon)?;
    let n = values.len() as f64;
    let sum: f64 = values.iter().map(|v| v.clamp(lo, hi)).sum();
    // sensitivity of the mean with known n
    Ok(laplace_mechanism(sum / n, (hi - lo) / n, epsilon, rng))
}

/// ε-DP count.
pub fn dp_count(
    count: usize,
    epsilon: f64,
    budget: &mut PrivacyBudget,
    rng: &mut Rng,
) -> Result<f64> {
    budget.spend(epsilon)?;
    Ok(laplace_mechanism(count as f64, 1.0, epsilon, rng).max(0.0))
}

/// ε-DP histogram (each record contributes to one bin → sensitivity 1).
pub fn dp_histogram(
    counts: &[usize],
    epsilon: f64,
    budget: &mut PrivacyBudget,
    rng: &mut Rng,
) -> Result<Vec<f64>> {
    budget.spend(epsilon)?;
    Ok(counts
        .iter()
        .map(|&c| laplace_mechanism(c as f64, 1.0, epsilon, rng).max(0.0))
        .collect())
}

/// Smallest equivalence-class size over the quasi-identifier columns (k in k-anonymity).
pub fn k_anonymity(records: &[Vec<String>], quasi_identifiers: &[usize]) -> usize {
    let mut groups: HashMap<Vec<&str>, usize> = HashMap::new();
    for r in records {
        let key: Vec<&str> = quasi_identifiers.iter().map(|&i| r[i].as_str()).collect();
        *groups.entry(key).or_insert(0) += 1;
    }
    groups.values().copied().min().unwrap_or(0)
}

/// Membership-inference risk: how well a simple confidence-threshold attacker can tell
/// training members from non-members. Returns the attack AUC (0.5 = no leakage,
/// 1.0 = complete leakage) given the model's confidence on the true label for
/// training samples and for held-out samples.
pub fn membership_inference_risk(train_confidence: &[f64], holdout_confidence: &[f64]) -> f64 {
    let mut pairs = 0.0;
    let mut wins = 0.0;
    for &a in train_confidence {
        for &b in holdout_confidence {
            pairs += 1.0;
            if a > b {
                wins += 1.0;
            } else if a == b {
                wins += 0.5;
            }
        }
    }
    if pairs == 0.0 {
        0.5
    } else {
        wins / pairs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dp_and_risk() {
        let mut rng = Rng::new(5);
        let mut b = PrivacyBudget::new(1.0);
        let data: Vec<f64> = (0..10_000).map(|i| (i % 100) as f64).collect();
        let m = dp_mean(&data, 0.0, 100.0, 0.5, &mut b, &mut rng).unwrap();
        assert!((m - 49.5).abs() < 1.0);
        assert!(
            dp_count(10, 0.6, &mut b, &mut rng).is_err(),
            "budget enforced"
        );
        assert!((b.remaining() - 0.5).abs() < 1e-12);
        let recs = vec![
            vec!["30".to_string(), "NY".into()],
            vec!["30".into(), "NY".into()],
            vec!["40".into(), "LA".into()],
        ];
        assert_eq!(k_anonymity(&recs, &[0, 1]), 1);
        assert_eq!(membership_inference_risk(&[0.99, 0.98], &[0.5, 0.6]), 1.0);
        assert_eq!(membership_inference_risk(&[0.5], &[0.5]), 0.5);
    }
}
