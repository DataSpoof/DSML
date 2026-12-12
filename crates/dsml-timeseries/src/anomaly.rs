//! Time-series anomaly and change-point detection.

/// Indices whose value deviates more than `z` rolling standard deviations from the trailing mean.
pub fn rolling_zscore_anomalies(y: &[f64], window: usize, z: f64) -> Vec<usize> {
    (window..y.len())
        .filter(|&t| {
            let w = &y[t - window..t];
            let m = w.iter().sum::<f64>() / window as f64;
            let s = (w.iter().map(|v| (v - m).powi(2)).sum::<f64>() / window as f64).sqrt();
            s > 0.0 && ((y[t] - m) / s).abs() > z
        })
        .collect()
}

/// Two-sided CUSUM change-point detection (Page 1954). Returns alarm indices.
pub fn cusum(y: &[f64], target: f64, k: f64, h: f64) -> Vec<usize> {
    let (mut sp, mut sn) = (0.0f64, 0.0f64);
    let mut alarms = vec![];
    for (t, &v) in y.iter().enumerate() {
        sp = (sp + v - target - k).max(0.0);
        sn = (sn + target - v - k).max(0.0);
        if sp > h || sn > h {
            alarms.push(t);
            sp = 0.0;
            sn = 0.0;
        }
    }
    alarms
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;
    #[test]
    fn detects() {
        let mut rng = Rng::new(0);
        let mut y: Vec<f64> = (0..300).map(|_| rng.normal()).collect();
        y[200] = 12.0;
        assert!(rolling_zscore_anomalies(&y, 30, 5.0).contains(&200));
        let shift: Vec<f64> = (0..200)
            .map(|t| {
                if t < 100 {
                    rng.normal() * 0.5
                } else {
                    3.0 + rng.normal() * 0.5
                }
            })
            .collect();
        let a = cusum(&shift, 0.0, 0.5, 5.0);
        assert!(!a.is_empty() && a[0] >= 100 && a[0] < 106, "{a:?}");
    }
}
