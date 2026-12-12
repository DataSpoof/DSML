//! Forecast accuracy metrics and rolling-origin evaluation.

/// Mean absolute scaled error (seasonal naive scaling with period `m`).
pub fn mase(y_train: &[f64], y_true: &[f64], y_pred: &[f64], m: usize) -> f64 {
    let m = m.max(1);
    let scale = (m..y_train.len())
        .map(|t| (y_train[t] - y_train[t - m]).abs())
        .sum::<f64>()
        / (y_train.len() - m).max(1) as f64;
    let mae = y_true
        .iter()
        .zip(y_pred)
        .map(|(a, b)| (a - b).abs())
        .sum::<f64>()
        / y_true.len().max(1) as f64;
    mae / scale.max(1e-12)
}

/// Symmetric MAPE in percent.
pub fn smape(y_true: &[f64], y_pred: &[f64]) -> f64 {
    100.0
        * y_true
            .iter()
            .zip(y_pred)
            .map(|(a, b)| {
                let d = a.abs() + b.abs();
                if d == 0.0 {
                    0.0
                } else {
                    2.0 * (a - b).abs() / d
                }
            })
            .sum::<f64>()
        / y_true.len().max(1) as f64
}

/// Rolling-origin backtest: for each origin, fit on y[..origin] and forecast `h` steps.
/// Returns the mean absolute error per origin.
pub fn backtest<F: FnMut(&[f64], usize) -> Vec<f64>>(
    y: &[f64],
    initial: usize,
    h: usize,
    step: usize,
    mut fit_forecast: F,
) -> Vec<f64> {
    let mut out = vec![];
    let mut origin = initial;
    while origin + h <= y.len() {
        let fc = fit_forecast(&y[..origin], h);
        out.push(
            fc.iter()
                .zip(&y[origin..origin + h])
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
                / h as f64,
        );
        origin += step.max(1);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn metrics() {
        assert_eq!(smape(&[100.0], &[100.0]), 0.0);
        let y: Vec<f64> = (0..20).map(|t| t as f64).collect();
        assert!((mase(&y[..10], &[10.0, 11.0], &[10.0, 11.0], 1)).abs() < 1e-12);
        let errs = backtest(&y, 10, 2, 2, |h, k| {
            let l = *h.last().unwrap();
            (1..=k).map(|i| l + i as f64).collect()
        });
        assert_eq!(errs.len(), 5);
        assert!(errs.iter().all(|e| *e < 1e-12));
    }
}
