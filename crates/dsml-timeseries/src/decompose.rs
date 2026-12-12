//! Classical additive decomposition: y = trend + seasonal + residual.

use dsml_core::{DsmlError, Result};

#[derive(Clone, Debug, dsml_derive::State)]
pub struct Decomposition {
    pub trend: Vec<f64>,
    pub seasonal: Vec<f64>,
    pub resid: Vec<f64>,
}

pub fn seasonal_decompose(y: &[f64], period: usize) -> Result<Decomposition> {
    let n = y.len();
    if period < 2 || n < 2 * period {
        return Err(DsmlError::invalid("need at least two full periods"));
    }
    // centred moving average (2×m MA for even periods)
    let mut trend = vec![f64::NAN; n];
    let half = period / 2;
    for t in half..n - half {
        trend[t] = if period % 2 == 0 {
            (0.5 * y[t - half] + y[t - half + 1..t + half].iter().sum::<f64>() + 0.5 * y[t + half])
                / period as f64
        } else {
            y[t - half..=t + half].iter().sum::<f64>() / period as f64
        };
    }
    let mut avg = vec![0.0f64; period];
    let mut cnt = vec![0.0f64; period];
    for t in 0..n {
        if trend[t].is_finite() {
            avg[t % period] += y[t] - trend[t];
            cnt[t % period] += 1.0;
        }
    }
    let mut s: Vec<f64> = avg
        .iter()
        .zip(&cnt)
        .map(|(a, c)| a / (*c).max(1.0))
        .collect();
    let mean = s.iter().sum::<f64>() / period as f64;
    s.iter_mut().for_each(|v| *v -= mean);
    let seasonal: Vec<f64> = (0..n).map(|t| s[t % period]).collect();
    let resid = (0..n).map(|t| y[t] - trend[t] - seasonal[t]).collect();
    Ok(Decomposition {
        trend,
        seasonal,
        resid,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recovers_seasonality() {
        let pat = [3.0, -1.0, -2.0, 0.0];
        let y: Vec<f64> = (0..40).map(|t| t as f64 + pat[t % 4]).collect();
        let d = seasonal_decompose(&y, 4).unwrap();
        for t in 0..4 {
            assert!((d.seasonal[t] - pat[t]).abs() < 1e-9);
        }
        assert!(d.resid[10].abs() < 1e-9);
    }
}
