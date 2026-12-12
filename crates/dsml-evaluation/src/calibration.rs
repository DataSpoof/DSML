//! Probability calibration metrics.

/// Brier score for binary probabilities of the positive class.
pub fn brier_score(y_true: &[f64], prob_pos: &[f64], pos_label: f64) -> f64 {
    y_true
        .iter()
        .zip(prob_pos)
        .map(|(y, p)| (p - if *y == pos_label { 1.0 } else { 0.0 }).powi(2))
        .sum::<f64>()
        / y_true.len().max(1) as f64
}

/// Reliability curve: (mean predicted probability, observed frequency, count) per bin.
pub fn calibration_curve(
    y_true: &[f64],
    prob_pos: &[f64],
    pos_label: f64,
    n_bins: usize,
) -> Vec<(f64, f64, usize)> {
    let n_bins = n_bins.max(1);
    let mut sum_p = vec![0.0; n_bins];
    let mut sum_y = vec![0.0; n_bins];
    let mut cnt = vec![0usize; n_bins];
    for (y, p) in y_true.iter().zip(prob_pos) {
        let b = ((p * n_bins as f64) as usize).min(n_bins - 1);
        sum_p[b] += p;
        sum_y[b] += if *y == pos_label { 1.0 } else { 0.0 };
        cnt[b] += 1;
    }
    (0..n_bins)
        .filter(|&b| cnt[b] > 0)
        .map(|b| (sum_p[b] / cnt[b] as f64, sum_y[b] / cnt[b] as f64, cnt[b]))
        .collect()
}

/// Expected calibration error.
pub fn expected_calibration_error(
    y_true: &[f64],
    prob_pos: &[f64],
    pos_label: f64,
    n_bins: usize,
) -> f64 {
    let n = y_true.len().max(1) as f64;
    calibration_curve(y_true, prob_pos, pos_label, n_bins)
        .iter()
        .map(|(p, f, c)| (*c as f64 / n) * (p - f).abs())
        .sum()
}

/// Maximum calibration error.
pub fn max_calibration_error(
    y_true: &[f64],
    prob_pos: &[f64],
    pos_label: f64,
    n_bins: usize,
) -> f64 {
    calibration_curve(y_true, prob_pos, pos_label, n_bins)
        .iter()
        .map(|(p, f, _)| (p - f).abs())
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn values() {
        let y = [0.0, 1.0, 1.0, 0.0];
        let p = [0.1, 0.9, 0.8, 0.3];
        assert!((brier_score(&y, &p, 1.0) - 0.0375).abs() < 1e-12);
        let perfect_y = [0.0, 0.0, 1.0, 1.0];
        let perfect_p = [0.0, 0.0, 1.0, 1.0];
        assert!(expected_calibration_error(&perfect_y, &perfect_p, 1.0, 10) < 1e-12);
        assert!(max_calibration_error(&y, &p, 1.0, 5) > 0.0);
    }
}
