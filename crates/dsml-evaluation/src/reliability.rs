//! Model Reliability Score: one number (0–100) that summarises calibration,
//! robustness to input noise, stability across data resamples and the
//! generalisation gap — the "Model Reliability Engine" from the specification.

use crate::calibration::expected_calibration_error;
use dsml_core::{Estimator, Matrix, Result, Rng};

/// Component scores, each in [0, 1] (higher is better).
#[derive(Clone, Debug)]
pub struct ReliabilityReport {
    pub generalization: f64,
    pub robustness: f64,
    pub stability: f64,
    pub calibration: Option<f64>,
    pub score: f64,
    pub notes: Vec<String>,
}

/// Compute the reliability report.
///
/// `factory` builds a fresh, unfitted model (used for stability resampling).
pub fn reliability_score<F>(
    factory: F,
    x_train: &Matrix,
    y_train: &[f64],
    x_test: &Matrix,
    y_test: &[f64],
    rng: &mut Rng,
) -> Result<ReliabilityReport>
where
    F: Fn() -> Box<dyn Estimator>,
{
    let mut notes = Vec::new();
    let mut model = factory();
    model.fit(x_train, y_train)?;
    let train = model.score(x_train, y_train)?;
    let test = model.score(x_test, y_test)?;
    let gap = (train - test).max(0.0);
    let generalization = (1.0 - 2.0 * gap).clamp(0.0, 1.0);
    if gap > 0.1 {
        notes.push(format!("train/test score gap {gap:.3}: likely overfitting"));
    }
    // robustness: score retained under 5% std Gaussian noise
    let stds = x_test.col_stds();
    let mut noisy = x_test.clone();
    for r in 0..noisy.nrows() {
        for (c, v) in noisy.row_mut(r).iter_mut().enumerate() {
            *v += 0.05 * stds[c] * rng.normal();
        }
    }
    let noisy_score = model.score(&noisy, y_test)?;
    let robustness = if test.abs() < 1e-12 {
        0.0
    } else {
        (noisy_score / test).clamp(0.0, 1.0)
    };
    if robustness < 0.9 {
        notes.push(format!(
            "score drops to {noisy_score:.3} under 5% input noise"
        ));
    }
    // stability: agreement of predictions from models trained on bootstrap resamples
    let base_pred = model.predict(x_test)?;
    let mut agreement = 0.0;
    let reps = 3;
    for _ in 0..reps {
        let idx = rng.bootstrap(x_train.nrows());
        let ys: Vec<f64> = idx.iter().map(|&i| y_train[i]).collect();
        let mut m = factory();
        m.fit(&x_train.select_rows(&idx), &ys)?;
        let p = m.predict(x_test)?;
        agreement += if model.is_classifier() {
            p.iter().zip(&base_pred).filter(|(a, b)| a == b).count() as f64 / p.len() as f64
        } else {
            let scale = dsml_numerical::stats::std_dev(y_test, 0).max(1e-12);
            let rmse = (p
                .iter()
                .zip(&base_pred)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                / p.len() as f64)
                .sqrt();
            (1.0 - rmse / scale).clamp(0.0, 1.0)
        };
    }
    let stability = agreement / reps as f64;
    // calibration (binary classifiers with probabilities)
    let calibration = if model.is_classifier() && model.classes().len() == 2 {
        model.predict_proba(x_test).ok().map(|p| {
            1.0 - expected_calibration_error(y_test, &p.col(1), model.classes()[1], 10).min(1.0)
        })
    } else {
        None
    };
    let parts: Vec<f64> = [
        Some(generalization),
        Some(robustness),
        Some(stability),
        calibration,
    ]
    .into_iter()
    .flatten()
    .collect();
    let score = 100.0 * parts.iter().sum::<f64>() / parts.len() as f64;
    Ok(ReliabilityReport {
        generalization,
        robustness,
        stability,
        calibration,
        score,
        notes,
    })
}
