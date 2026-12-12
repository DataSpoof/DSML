//! Regression metrics.

use dsml_core::{DsmlError, Result};
use dsml_numerical::stats;

fn check(t: &[f64], p: &[f64]) -> Result<()> {
    if t.len() != p.len() {
        return Err(DsmlError::shape("regression metric", t.len(), p.len()));
    }
    if t.is_empty() {
        return Err(DsmlError::invalid("metrics need at least one sample"));
    }
    Ok(())
}

pub fn mean_absolute_error(t: &[f64], p: &[f64]) -> Result<f64> {
    check(t, p)?;
    Ok(t.iter().zip(p).map(|(a, b)| (a - b).abs()).sum::<f64>() / t.len() as f64)
}
pub fn mean_squared_error(t: &[f64], p: &[f64]) -> Result<f64> {
    check(t, p)?;
    Ok(t.iter().zip(p).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / t.len() as f64)
}
pub fn root_mean_squared_error(t: &[f64], p: &[f64]) -> Result<f64> {
    Ok(mean_squared_error(t, p)?.sqrt())
}
pub fn r2_score(t: &[f64], p: &[f64]) -> Result<f64> {
    check(t, p)?;
    let m = stats::mean(t);
    let ss_tot: f64 = t.iter().map(|v| (v - m).powi(2)).sum();
    let ss_res: f64 = t.iter().zip(p).map(|(a, b)| (a - b).powi(2)).sum();
    Ok(if ss_tot == 0.0 {
        if ss_res == 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        1.0 - ss_res / ss_tot
    })
}
/// Adjusted R² for `n_features` predictors.
pub fn adjusted_r2_score(t: &[f64], p: &[f64], n_features: usize) -> Result<f64> {
    let r2 = r2_score(t, p)?;
    let n = t.len() as f64;
    let k = n_features as f64;
    if n - k - 1.0 <= 0.0 {
        return Err(DsmlError::invalid("adjusted R² needs n > n_features + 1"));
    }
    Ok(1.0 - (1.0 - r2) * (n - 1.0) / (n - k - 1.0))
}
/// Mean absolute percentage error (as a fraction; zero targets use machine epsilon like sklearn).
pub fn mean_absolute_percentage_error(t: &[f64], p: &[f64]) -> Result<f64> {
    check(t, p)?;
    Ok(t.iter()
        .zip(p)
        .map(|(a, b)| (a - b).abs() / a.abs().max(f64::EPSILON))
        .sum::<f64>()
        / t.len() as f64)
}
/// Symmetric MAPE (fraction).
pub fn symmetric_mape(t: &[f64], p: &[f64]) -> Result<f64> {
    check(t, p)?;
    Ok(t.iter()
        .zip(p)
        .map(|(a, b)| {
            let d = a.abs() + b.abs();
            if d == 0.0 {
                0.0
            } else {
                2.0 * (a - b).abs() / d
            }
        })
        .sum::<f64>()
        / t.len() as f64)
}
pub fn median_absolute_error(t: &[f64], p: &[f64]) -> Result<f64> {
    check(t, p)?;
    let e: Vec<f64> = t.iter().zip(p).map(|(a, b)| (a - b).abs()).collect();
    Ok(stats::median(&e))
}
pub fn explained_variance_score(t: &[f64], p: &[f64]) -> Result<f64> {
    check(t, p)?;
    let r: Vec<f64> = t.iter().zip(p).map(|(a, b)| a - b).collect();
    let vt = stats::variance(t, 0);
    Ok(if vt == 0.0 {
        0.0
    } else {
        1.0 - stats::variance(&r, 0) / vt
    })
}
pub fn max_error(t: &[f64], p: &[f64]) -> Result<f64> {
    check(t, p)?;
    Ok(t.iter()
        .zip(p)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max))
}
pub fn mean_squared_log_error(t: &[f64], p: &[f64]) -> Result<f64> {
    check(t, p)?;
    if t.iter().chain(p).any(|v| *v <= -1.0) {
        return Err(DsmlError::invalid("MSLE requires values > -1"));
    }
    Ok(t.iter()
        .zip(p)
        .map(|(a, b)| (a.ln_1p() - b.ln_1p()).powi(2))
        .sum::<f64>()
        / t.len() as f64)
}
/// Mean Poisson deviance (predictions must be > 0).
pub fn mean_poisson_deviance(t: &[f64], p: &[f64]) -> Result<f64> {
    check(t, p)?;
    if p.iter().any(|v| *v <= 0.0) || t.iter().any(|v| *v < 0.0) {
        return Err(DsmlError::invalid(
            "Poisson deviance needs y_true >= 0 and y_pred > 0",
        ));
    }
    Ok(t.iter()
        .zip(p)
        .map(|(y, mu)| 2.0 * (if *y > 0.0 { y * (y / mu).ln() } else { 0.0 } - y + mu))
        .sum::<f64>()
        / t.len() as f64)
}
/// Mean Gamma deviance.
pub fn mean_gamma_deviance(t: &[f64], p: &[f64]) -> Result<f64> {
    check(t, p)?;
    if p.iter().chain(t).any(|v| *v <= 0.0) {
        return Err(DsmlError::invalid("Gamma deviance needs positive values"));
    }
    Ok(t.iter()
        .zip(p)
        .map(|(y, mu)| 2.0 * ((mu / y).ln() + y / mu - 1.0))
        .sum::<f64>()
        / t.len() as f64)
}
/// Pinball (quantile) loss.
pub fn mean_pinball_loss(t: &[f64], p: &[f64], alpha: f64) -> Result<f64> {
    check(t, p)?;
    Ok(t.iter()
        .zip(p)
        .map(|(y, q)| {
            let d = y - q;
            if d >= 0.0 {
                alpha * d
            } else {
                (alpha - 1.0) * d
            }
        })
        .sum::<f64>()
        / t.len() as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_values() {
        let t = [3.0, -0.5, 2.0, 7.0];
        let p = [2.5, 0.0, 2.0, 8.0];
        assert!((mean_absolute_error(&t, &p).unwrap() - 0.5).abs() < 1e-12);
        assert!((mean_squared_error(&t, &p).unwrap() - 0.375).abs() < 1e-12);
        assert!((r2_score(&t, &p).unwrap() - 0.948_608_137_044_967_9).abs() < 1e-12);
        assert!(
            (explained_variance_score(&t, &p).unwrap() - 0.957_173_447_537_473_2).abs() < 1e-12
        );
        assert!((median_absolute_error(&t, &p).unwrap() - 0.5).abs() < 1e-12);
        assert_eq!(max_error(&t, &p).unwrap(), 1.0);
        assert!(
            (mean_poisson_deviance(&[2.0, 0.0, 1.0, 4.0], &[0.5, 0.5, 2.0, 2.0]).unwrap() - 1.4260)
                .abs()
                < 1e-3
        );
    }
}
