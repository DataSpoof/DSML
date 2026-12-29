//! Input validation with precise, actionable error messages
//! (fixes the "cryptic error" pain point of existing libraries).

use crate::error::{DsmlError, Result};
use crate::matrix::Matrix;

/// Reject NaN / ±inf, reporting the exact location and a remedy.
pub fn check_finite(x: &Matrix, what: &str) -> Result<()> {
    if all_finite(x.as_slice()) {
        return Ok(());
    }
    for r in 0..x.nrows() {
        for (c, v) in x.row(r).iter().enumerate() {
            if !v.is_finite() {
                let kind = if v.is_nan() {
                    "NaN (missing value)"
                } else {
                    "infinity"
                };
                return Err(DsmlError::invalid(format!(
                    "{what} contains {kind} at row {r}, column {c}. Impute missing values first \
                     (e.g. SimpleImputer) or clean the data; DSML never silently ignores invalid values."
                )));
            }
        }
    }
    Ok(())
}

/// Whether no value is NaN or infinite (large inputs in parallel).
fn all_finite(v: &[f64]) -> bool {
    const PART: usize = 1 << 16;
    let threads = if v.len() > 1 << 20 {
        crate::parallel::default_threads()
    } else {
        1
    };
    let parts = crate::parallel::par_range(v.len().div_ceil(PART), threads, |i| {
        let part = &v[i * PART..((i + 1) * PART).min(v.len())];
        crate::simd::vectorize(|| part.iter().fold(true, |ok, v| ok & v.is_finite()))
    });
    parts.into_iter().all(|ok| ok)
}

/// Reject NaN / ±inf in a target vector.
pub fn check_finite_vec(y: &[f64], what: &str) -> Result<()> {
    if let Some((i, v)) = y.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(DsmlError::invalid(format!(
            "{what} contains a non-finite value ({v}) at index {i}"
        )));
    }
    Ok(())
}

/// Validate a training pair: non-empty, finite, consistent lengths.
pub fn check_xy(x: &Matrix, y: &[f64]) -> Result<()> {
    if x.nrows() == 0 {
        return Err(DsmlError::invalid(
            "X has 0 samples; at least one sample is required",
        ));
    }
    if x.ncols() == 0 {
        return Err(DsmlError::invalid(
            "X has 0 features; at least one feature is required",
        ));
    }
    if x.nrows() != y.len() {
        return Err(DsmlError::shape(
            "fit (X rows vs y length)",
            format!("y of length {}", x.nrows()),
            format!("y of length {}", y.len()),
        ));
    }
    check_finite(x, "X")?;
    check_finite_vec(y, "y")
}

/// Validate a prediction matrix against the number of features seen in fit.
pub fn check_predict(x: &Matrix, n_features: usize, estimator: &str) -> Result<()> {
    if x.ncols() != n_features {
        return Err(DsmlError::shape(
            format!("{estimator}.predict"),
            format!("{n_features} features (as seen during fit)"),
            format!("{} features", x.ncols()),
        ));
    }
    check_finite(x, "X")
}

/// Sorted unique class labels.
pub fn unique_labels(y: &[f64]) -> Vec<f64> {
    let mut u: Vec<f64> = y.to_vec();
    u.sort_by(|a, b| a.partial_cmp(b).expect("finite labels"));
    u.dedup();
    u
}

/// Encode labels to 0..k indices given the sorted classes.
pub fn encode_labels(y: &[f64], classes: &[f64]) -> Result<Vec<usize>> {
    y.iter()
        .map(|v| {
            classes
                .binary_search_by(|c| c.partial_cmp(v).expect("finite"))
                .map_err(|_| DsmlError::invalid(format!("label {v} was not seen during fit")))
        })
        .collect()
}

/// Require at least two classes for classification.
pub fn check_classification_targets(y: &[f64]) -> Result<Vec<f64>> {
    let classes = unique_labels(y);
    if classes.len() < 2 {
        return Err(DsmlError::invalid(format!(
            "classification needs at least 2 classes in y, found {} ({:?})",
            classes.len(),
            classes
        )));
    }
    Ok(classes)
}

/// Check that a parameter lies in a range.
pub fn check_range(name: &str, v: f64, lo: f64, hi: f64) -> Result<()> {
    if !(lo..=hi).contains(&v) || v.is_nan() {
        return Err(DsmlError::param(
            name,
            format!("must be in [{lo}, {hi}], got {v}"),
        ));
    }
    Ok(())
}

/// Check that a parameter is strictly positive.
pub fn check_positive(name: &str, v: f64) -> Result<()> {
    if !(v > 0.0) {
        return Err(DsmlError::param(name, format!("must be > 0, got {v}")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nan_location_reported() {
        let x = Matrix::from_rows(vec![vec![1.0, 2.0], vec![3.0, f64::NAN]]).unwrap();
        let e = check_finite(&x, "X").unwrap_err().to_string();
        assert!(e.contains("row 1, column 1"), "{e}");
        assert!(check_classification_targets(&[1.0, 1.0]).is_err());
        assert_eq!(encode_labels(&[3.0, 1.0], &[1.0, 3.0]).unwrap(), vec![1, 0]);
    }
}
