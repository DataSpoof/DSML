//! Production monitoring: data drift (PSI, KS, χ²), prediction-distribution drift and
//! concept drift / model degradation detection.

use dsml_core::{Matrix, Result};
use dsml_numerical::{hypothesis, stats};
use std::collections::BTreeMap;

/// Population Stability Index between a reference and a current sample using
/// quantile bins of the reference. < 0.1 stable, 0.1–0.25 moderate, > 0.25 major shift.
pub fn population_stability_index(reference: &[f64], current: &[f64], bins: usize) -> f64 {
    let bins = bins.max(2);
    let mut r: Vec<f64> = reference
        .iter()
        .cloned()
        .filter(|v| v.is_finite())
        .collect();
    r.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let mut edges: Vec<f64> = (1..bins)
        .map(|i| stats::quantile_sorted(&r, i as f64 / bins as f64))
        .collect();
    edges.dedup();
    let hist = |v: &[f64]| {
        let mut h = vec![0.0; edges.len() + 1];
        for x in v.iter().filter(|x| x.is_finite()) {
            let b = edges.partition_point(|e| e < x);
            h[b] += 1.0;
        }
        let n: f64 = h.iter().sum::<f64>().max(1.0);
        h.into_iter().map(|c| (c / n).max(1e-6)).collect::<Vec<_>>()
    };
    let (pr, pc) = (hist(&r), hist(current));
    pr.iter()
        .zip(&pc)
        .map(|(a, b)| (b - a) * (b / a).ln())
        .sum()
}

/// Drift status for one feature.
#[derive(Clone, Debug, PartialEq)]
pub struct FeatureDrift {
    pub feature: usize,
    pub psi: f64,
    pub ks_statistic: f64,
    pub ks_p_value: f64,
    pub drifted: bool,
}

/// Monitors feature and prediction drift against a reference window.
#[derive(Clone, Debug)]
pub struct DriftMonitor {
    reference: Matrix,
    reference_predictions: Option<Vec<f64>>,
    pub psi_threshold: f64,
    pub p_value_threshold: f64,
}

impl DriftMonitor {
    pub fn new(reference: Matrix) -> Self {
        DriftMonitor {
            reference,
            reference_predictions: None,
            psi_threshold: 0.25,
            p_value_threshold: 0.01,
        }
    }
    pub fn with_reference_predictions(mut self, p: Vec<f64>) -> Self {
        self.reference_predictions = Some(p);
        self
    }
    /// Per-feature drift report.
    pub fn check(&self, current: &Matrix) -> Result<Vec<FeatureDrift>> {
        if current.ncols() != self.reference.ncols() {
            return Err(dsml_core::DsmlError::shape(
                "DriftMonitor::check",
                self.reference.ncols(),
                current.ncols(),
            ));
        }
        (0..current.ncols())
            .map(|c| {
                let (r, x) = (self.reference.col(c), current.col(c));
                let psi = population_stability_index(&r, &x, 10);
                let ks = hypothesis::ks_2samp(&r, &x)?;
                Ok(FeatureDrift {
                    feature: c,
                    psi,
                    ks_statistic: ks.statistic,
                    ks_p_value: ks.p_value,
                    drifted: psi > self.psi_threshold || ks.p_value < self.p_value_threshold,
                })
            })
            .collect()
    }
    /// PSI of the prediction distribution (prediction-distribution monitoring).
    pub fn prediction_drift(&self, current_predictions: &[f64]) -> Option<f64> {
        self.reference_predictions
            .as_ref()
            .map(|r| population_stability_index(r, current_predictions, 10))
    }
}

/// χ² drift test for a categorical feature (category → counts).
pub fn categorical_drift(
    reference: &[String],
    current: &[String],
) -> Result<hypothesis::TestResult> {
    let mut cats: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
    for r in reference {
        cats.entry(r.as_str()).or_insert((0.0, 0.0)).0 += 1.0;
    }
    for c in current {
        cats.entry(c.as_str()).or_insert((0.0, 0.0)).1 += 1.0;
    }
    let table = vec![
        cats.values().map(|v| v.0).collect(),
        cats.values().map(|v| v.1).collect(),
    ];
    hypothesis::chi2_contingency(&table)
}

/// Page–Hinkley test for concept drift / model degradation on a stream of losses or
/// errors. Raises an alarm when the cumulative increase exceeds `threshold`.
#[derive(Clone, Debug)]
pub struct PageHinkley {
    pub delta: f64,
    pub threshold: f64,
    mean: f64,
    n: f64,
    cum: f64,
    min_cum: f64,
}

impl PageHinkley {
    pub fn new(delta: f64, threshold: f64) -> Self {
        PageHinkley {
            delta,
            threshold,
            mean: 0.0,
            n: 0.0,
            cum: 0.0,
            min_cum: 0.0,
        }
    }
    /// Feed one observation; returns true when drift is detected (and resets).
    pub fn update(&mut self, x: f64) -> bool {
        self.n += 1.0;
        self.mean += (x - self.mean) / self.n;
        self.cum += x - self.mean - self.delta;
        self.min_cum = self.min_cum.min(self.cum);
        if self.cum - self.min_cum > self.threshold {
            *self = PageHinkley::new(self.delta, self.threshold);
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;
    #[test]
    fn detects_shift() {
        let mut rng = Rng::new(1);
        let a: Vec<f64> = (0..2000).map(|_| rng.normal()).collect();
        let b: Vec<f64> = (0..2000).map(|_| rng.normal()).collect();
        let c: Vec<f64> = (0..2000).map(|_| rng.normal() + 1.5).collect();
        assert!(population_stability_index(&a, &b, 10) < 0.05);
        assert!(population_stability_index(&a, &c, 10) > 0.5);
        let m = DriftMonitor::new(Matrix::from_vec(2000, 1, a.clone()).unwrap());
        assert!(!m.check(&Matrix::from_vec(2000, 1, b).unwrap()).unwrap()[0].drifted);
        assert!(m.check(&Matrix::from_vec(2000, 1, c).unwrap()).unwrap()[0].drifted);
        let mut ph = PageHinkley::new(0.005, 5.0);
        let stable = (0..200).any(|_| ph.update(0.1 + 0.01 * rng.normal()));
        assert!(!stable);
        assert!((0..200).any(|_| ph.update(0.6)));
        let r: Vec<String> = (0..100)
            .map(|i| if i % 2 == 0 { "a".into() } else { "b".into() })
            .collect();
        let cur: Vec<String> = (0..100)
            .map(|i| if i % 10 == 0 { "a".into() } else { "b".into() })
            .collect();
        assert!(categorical_drift(&r, &cur).unwrap().p_value < 0.01);
    }
}
