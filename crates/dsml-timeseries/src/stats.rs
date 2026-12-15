//! Autocorrelation and stationarity.

use dsml_core::{Matrix, Result};
use dsml_numerical::linalg;

pub fn diff(x: &[f64], d: usize) -> Vec<f64> {
    let mut v = x.to_vec();
    for _ in 0..d {
        v = v.windows(2).map(|w| w[1] - w[0]).collect();
    }
    v
}

/// Seasonal difference `x[t] - x[t-m]`.
pub fn seasonal_diff(x: &[f64], m: usize) -> Vec<f64> {
    (m..x.len()).map(|t| x[t] - x[t - m]).collect()
}

/// Sample autocorrelation for lags 0..=nlags.
pub fn acf(x: &[f64], nlags: usize) -> Vec<f64> {
    let n = x.len();
    let m = x.iter().sum::<f64>() / n as f64;
    let c0: f64 = x.iter().map(|v| (v - m).powi(2)).sum();
    (0..=nlags.min(n - 1))
        .map(|k| (0..n - k).map(|t| (x[t] - m) * (x[t + k] - m)).sum::<f64>() / c0.max(1e-300))
        .collect()
}

/// Partial autocorrelation via Durbin–Levinson.
pub fn pacf(x: &[f64], nlags: usize) -> Vec<f64> {
    let r = acf(x, nlags);
    let mut out = vec![1.0];
    let mut phi_prev: Vec<f64> = vec![];
    for k in 1..r.len() {
        let num = r[k] - (0..k - 1).map(|j| phi_prev[j] * r[k - 1 - j]).sum::<f64>();
        let den = 1.0 - (0..k - 1).map(|j| phi_prev[j] * r[j + 1]).sum::<f64>();
        let pkk = num / den;
        let mut phi = vec![0.0; k];
        for j in 0..k - 1 {
            phi[j] = phi_prev[j] - pkk * phi_prev[k - 2 - j];
        }
        phi[k - 1] = pkk;
        out.push(pkk);
        phi_prev = phi;
    }
    out
}

/// Augmented Dickey–Fuller result (model with constant).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct AdfResult {
    pub statistic: f64,
    /// MacKinnon asymptotic critical values at 1 %, 5 %, 10 %.
    pub critical: [f64; 3],
    pub lags: usize,
}
impl AdfResult {
    /// Reject the unit root (series looks stationary) at 5 %.
    pub fn is_stationary(&self) -> bool {
        self.statistic < self.critical[1]
    }
}

/// ADF test: Δy_t = α + γ y_{t−1} + Σ β_i Δy_{t−i} + ε; statistic = γ̂ / se(γ̂).
pub fn adf(y: &[f64], lags: usize) -> Result<AdfResult> {
    let dy = diff(y, 1);
    let n = dy.len();
    let rows = n - lags;
    let k = 2 + lags;
    let x = Matrix::from_fn(rows, k, |r, c| {
        let t = r + lags;
        match c {
            0 => 1.0,
            1 => y[t],
            _ => dy[t - (c - 1)],
        }
    });
    let target: Vec<f64> = (lags..n).map(|t| dy[t]).collect();
    let beta = linalg::lstsq(&x, &target)?;
    let resid: Vec<f64> = (0..rows)
        .map(|r| target[r] - (0..k).map(|c| x.get(r, c) * beta[c]).sum::<f64>())
        .collect();
    let s2 = resid.iter().map(|e| e * e).sum::<f64>() / (rows - k) as f64;
    let xtx_inv = linalg::inverse(&x.gram())?;
    let se = (s2 * xtx_inv.get(1, 1)).sqrt();
    Ok(AdfResult {
        statistic: beta[1] / se,
        critical: [-3.43, -2.86, -2.57],
        lags,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;
    #[test]
    fn acf_pacf_adf() {
        let mut rng = Rng::new(0);
        let mut ar = vec![0.0];
        for _ in 0..2000 {
            let l = *ar.last().unwrap();
            ar.push(0.7 * l + rng.normal());
        }
        let r = acf(&ar, 3);
        assert!((r[1] - 0.7).abs() < 0.05);
        let p = pacf(&ar, 3);
        assert!((p[1] - 0.7).abs() < 0.05 && p[2].abs() < 0.07);
        assert!(adf(&ar, 1).unwrap().is_stationary());
        let mut rw = vec![0.0];
        for _ in 0..500 {
            let l = *rw.last().unwrap();
            rw.push(l + rng.normal());
        }
        assert!(!adf(&rw, 1).unwrap().is_stationary());
        assert_eq!(diff(&[1.0, 4.0, 9.0], 2), vec![2.0]);
    }
}
