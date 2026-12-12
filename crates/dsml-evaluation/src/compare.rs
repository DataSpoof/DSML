//! Model comparison: McNemar's test for paired classifiers and a comparison table
//! across accuracy, latency and model size ("Universal Benchmark Engine").

use dsml_core::{DsmlError, Estimator, Matrix, Result};
use dsml_numerical::distributions::{ChiSquared, Continuous};
use std::time::Instant;

/// McNemar's test (with continuity correction) on two classifiers' predictions.
/// Returns (statistic, p_value).
pub fn mcnemar(y_true: &[f64], pred_a: &[f64], pred_b: &[f64]) -> Result<(f64, f64)> {
    if y_true.len() != pred_a.len() || y_true.len() != pred_b.len() {
        return Err(DsmlError::invalid(
            "mcnemar: all inputs must have the same length",
        ));
    }
    let (mut b, mut c) = (0.0f64, 0.0f64);
    for ((t, a), p) in y_true.iter().zip(pred_a).zip(pred_b) {
        match (a == t, p == t) {
            (true, false) => b += 1.0,
            (false, true) => c += 1.0,
            _ => {}
        }
    }
    if b + c == 0.0 {
        return Ok((0.0, 1.0));
    }
    let stat = ((b - c).abs() - 1.0).max(0.0).powi(2) / (b + c);
    Ok((stat, 1.0 - ChiSquared { df: 1.0 }.cdf(stat)))
}

/// One row of a comparison table.
#[derive(Clone, Debug)]
pub struct ComparisonRow {
    pub name: String,
    pub score: f64,
    pub fit_ms: f64,
    pub predict_ms: f64,
    pub predict_rows_per_sec: f64,
}

/// Fit and evaluate several models on the same split.
pub fn compare_models(
    models: Vec<(String, Box<dyn Estimator>)>,
    x_train: &Matrix,
    y_train: &[f64],
    x_test: &Matrix,
    y_test: &[f64],
) -> Result<Vec<ComparisonRow>> {
    let mut rows = Vec::new();
    for (name, mut m) in models {
        let t = Instant::now();
        m.fit(x_train, y_train)?;
        let fit_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let _ = m.predict(x_test)?;
        let predict_ms = t.elapsed().as_secs_f64() * 1e3;
        rows.push(ComparisonRow {
            name,
            score: m.score(x_test, y_test)?,
            fit_ms,
            predict_ms,
            predict_rows_per_sec: x_test.nrows() as f64 / (predict_ms / 1e3).max(1e-9),
        });
    }
    rows.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(rows)
}

/// Render a comparison table.
pub fn render_table(rows: &[ComparisonRow]) -> String {
    let mut s = format!(
        "{:<34} {:>9} {:>11} {:>12} {:>14}\n",
        "model", "score", "fit ms", "predict ms", "rows/sec"
    );
    for r in rows {
        s.push_str(&format!(
            "{:<34} {:>9.4} {:>11.2} {:>12.3} {:>14.0}\n",
            r.name, r.score, r.fit_ms, r.predict_ms, r.predict_rows_per_sec
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mcnemar_values() {
        let t = vec![1.0; 30];
        let a: Vec<f64> = (0..30).map(|i| if i < 25 { 1.0 } else { 0.0 }).collect();
        let b: Vec<f64> = (0..30).map(|i| if i < 10 { 1.0 } else { 0.0 }).collect();
        let (s, p) = mcnemar(&t, &a, &b).unwrap();
        assert!((s - 13.066_666_666_666_666).abs() < 1e-9);
        assert!(p < 0.001);
    }
}
