//! Shared helpers for estimators.

use dsml_core::validation::{check_classification_targets, check_predict, check_xy, encode_labels};
use dsml_core::{DsmlError, Matrix, Result};

/// Validate a classification fit: returns (classes, encoded labels).
pub fn prepare_classification(x: &Matrix, y: &[f64]) -> Result<(Vec<f64>, Vec<usize>)> {
    check_xy(x, y)?;
    let classes = check_classification_targets(y)?;
    let enc = encode_labels(y, &classes)?;
    Ok((classes, enc))
}

/// Validate a regression fit.
pub fn prepare_regression(x: &Matrix, y: &[f64]) -> Result<()> {
    check_xy(x, y)?;
    dsml_core::validation::check_finite_vec(y, "y")
}

/// Ensure fitted and feature count matches.
pub fn check_fitted_predict(x: &Matrix, n_features: Option<usize>, name: &str) -> Result<usize> {
    let n = n_features.ok_or_else(|| DsmlError::not_fitted(name))?;
    check_predict(x, n, name)?;
    Ok(n)
}

/// Index of the max element.
pub fn argmax(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

/// Row-wise softmax in place.
pub fn softmax_rows(m: &mut Matrix) {
    for r in 0..m.nrows() {
        dsml_numerical::special::softmax_inplace(m.row_mut(r));
    }
}

/// Map probabilities to class labels via argmax.
pub fn proba_to_labels(p: &Matrix, classes: &[f64]) -> Vec<f64> {
    (0..p.nrows()).map(|r| classes[argmax(p.row(r))]).collect()
}

/// Dot product.
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    dsml_core::simd::dot(a, b)
}

/// Weighted least squares with optional intercept and L2 penalty (not applied to the
/// intercept). Returns (coef, intercept).
pub fn weighted_least_squares(
    x: &Matrix,
    y: &[f64],
    w: Option<&[f64]>,
    l2: f64,
    fit_intercept: bool,
) -> Result<(Vec<f64>, f64)> {
    let (n, d) = x.shape();
    let ones = vec![1.0; n];
    let w = w.unwrap_or(&ones);
    let sw: f64 = w.iter().sum();
    if sw <= 0.0 {
        return Err(DsmlError::invalid(
            "sample weights must have a positive sum",
        ));
    }
    let (xm, ym) = if fit_intercept {
        let mut xm = vec![0.0; d];
        let mut ym = 0.0;
        for i in 0..n {
            for (j, v) in x.row(i).iter().enumerate() {
                xm[j] += w[i] * v;
            }
            ym += w[i] * y[i];
        }
        xm.iter_mut().for_each(|v| *v /= sw);
        (xm, ym / sw)
    } else {
        (vec![0.0; d], 0.0)
    };
    let mut a = Matrix::zeros(d, d);
    let mut b = vec![0.0; d];
    let mut xc = vec![0.0; d];
    for i in 0..n {
        for j in 0..d {
            xc[j] = x.get(i, j) - xm[j];
        }
        let wi = w[i];
        let yc = y[i] - ym;
        for j in 0..d {
            let v = wi * xc[j];
            b[j] += v * yc;
            let row = a.row_mut(j);
            for k in j..d {
                row[k] += v * xc[k];
            }
        }
    }
    for j in 0..d {
        for k in 0..j {
            let v = a.get(k, j);
            a.set(j, k, v);
        }
        a.set(j, j, a.get(j, j) + l2);
    }
    let coef = match dsml_numerical::linalg::cholesky(&a) {
        Ok(l) => dsml_numerical::linalg::cholesky_solve(&l, &b),
        Err(_) => dsml_numerical::linalg::lstsq(&a, &b)?,
    };
    let intercept = if fit_intercept {
        ym - dot(&coef, &xm)
    } else {
        0.0
    };
    Ok((coef, intercept))
}

/// Linear predictions X·w + b.
pub fn linear_predict(x: &Matrix, coef: &[f64], intercept: f64) -> Vec<f64> {
    x.rows_iter().map(|r| dot(r, coef) + intercept).collect()
}

/// Like `check_xy` but allows NaN in X (models with native missing-value support);
/// infinities are still rejected.
pub fn check_xy_allow_nan(x: &Matrix, y: &[f64]) -> Result<()> {
    if x.nrows() == 0 || x.ncols() == 0 {
        return Err(DsmlError::invalid(
            "X must have at least one sample and one feature",
        ));
    }
    if x.nrows() != y.len() {
        return Err(DsmlError::shape(
            "fit (X rows vs y length)",
            x.nrows(),
            y.len(),
        ));
    }
    if let Some(p) = x.as_slice().iter().position(|v| v.is_infinite()) {
        return Err(DsmlError::invalid(format!(
            "X contains infinity at row {}, column {}",
            p / x.ncols(),
            p % x.ncols()
        )));
    }
    dsml_core::validation::check_finite_vec(y, "y")
}

/// Classification preparation allowing NaN features.
pub fn prepare_classification_allow_nan(x: &Matrix, y: &[f64]) -> Result<(Vec<f64>, Vec<usize>)> {
    check_xy_allow_nan(x, y)?;
    let classes = check_classification_targets(y)?;
    let enc = encode_labels(y, &classes)?;
    Ok((classes, enc))
}

/// Predict-time check allowing NaN features.
pub fn check_fitted_predict_allow_nan(
    x: &Matrix,
    n_features: Option<usize>,
    name: &str,
) -> Result<usize> {
    let n = n_features.ok_or_else(|| DsmlError::not_fitted(name))?;
    if x.ncols() != n {
        return Err(DsmlError::shape(
            format!("{name}.predict"),
            format!("{n} features"),
            format!("{} features", x.ncols()),
        ));
    }
    if x.as_slice().iter().any(|v| v.is_infinite()) {
        return Err(DsmlError::invalid("X contains infinity"));
    }
    Ok(n)
}
