//! Shared helpers for estimators.

use dsml_core::matrix::PackedB;
use dsml_core::parallel::{default_threads, in_worker, par_chunks_mut, par_range};
use dsml_core::validation::{check_classification_targets, check_predict, check_xy, encode_labels};
use dsml_core::{simd, DsmlError, Matrix, Result};

/// Rows handled together in sums over all samples; fixed, so that results do not depend on the
/// number of threads.
pub(crate) const BLOCK: usize = 1024;

/// Threads for `work` multiplications: one if that is little or this already is a worker thread.
pub(crate) fn threads_for(work: usize) -> usize {
    if work < 1_000_000 || in_worker() {
        1
    } else {
        default_threads()
    }
}

/// `Σ f(block)` over the blocks of `BLOCK` rows; `f(rows, sums)` adds to `len` sums.
pub(crate) fn sum_blocks(
    n: usize,
    len: usize,
    work: usize,
    f: impl Fn(std::ops::Range<usize>, &mut [f64]) + Sync,
) -> Vec<f64> {
    let parts = par_range(n.div_ceil(BLOCK), threads_for(work), |b| {
        let mut sums = vec![0.0; len];
        f(b * BLOCK..((b + 1) * BLOCK).min(n), &mut sums);
        sums
    });
    sum_vectors(parts, len)
}

/// The sum of equally long vectors.
pub(crate) fn sum_vectors(parts: Vec<Vec<f64>>, len: usize) -> Vec<f64> {
    let mut total = vec![0.0; len];
    for p in &parts {
        simd::axpy(1.0, p, &mut total);
    }
    total
}

/// `AᵀB` for matrices with the same number of rows.
pub(crate) fn cross_product(a: &Matrix, b: &Matrix) -> Matrix {
    let (n, p, q) = (a.nrows(), a.ncols(), b.ncols());
    let data = sum_blocks(n, p * q, n * p * q, |rows, sums| {
        let m = rows.len();
        let at = transposed(&a.as_slice()[rows.start * p..rows.end * p], p);
        PackedB::new(&b.as_slice()[rows.start * q..], q, m, q).add_product(&at, m, p, q, sums, q);
    });
    Matrix::from_vec(p, q, data).expect("p × q values")
}

/// Transpose of row-major `a` with `cols` columns.
pub(crate) fn transposed(a: &[f64], cols: usize) -> Vec<f64> {
    let rows = a.len() / cols.max(1);
    let mut out = vec![0.0; a.len()];
    for (i, row) in a.chunks_exact(cols.max(1)).enumerate() {
        for (j, v) in row.iter().enumerate() {
            out[j * rows + i] = *v;
        }
    }
    out
}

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
    let weight = |i: usize| w.map_or(1.0, |w| w[i]);
    let sw: f64 = w.map_or(n as f64, |w| w.iter().sum());
    if sw <= 0.0 {
        return Err(DsmlError::invalid(
            "sample weights must have a positive sum",
        ));
    }
    // weighted means of the features and, last, of y
    let mut mean = vec![0.0; d + 1];
    if fit_intercept {
        mean = sum_blocks(n, d + 1, 4 * n * d, |rows, sums| {
            for i in rows {
                simd::axpy(weight(i), x.row(i), &mut sums[..d]);
                sums[d] += weight(i) * y[i];
            }
        });
        mean.iter_mut().for_each(|v| *v /= sw);
    }
    let (xm, ym) = (&mean[..d], mean[d]);
    // Σ w (x, y)(x, y)ᵀ of the centred data
    let p = d + 1;
    let gram = sum_blocks(n, p * p, n * p * p, |rows, sums| {
        let m = rows.len();
        let mut centred = vec![0.0; m * p];
        for (o, i) in centred.chunks_exact_mut(p).zip(rows.clone()) {
            for ((o, v), mean) in o.iter_mut().zip(x.row(i)).zip(xm) {
                *o = v - mean;
            }
            o[d] = y[i] - ym;
        }
        let mut weighted = transposed(&centred, p);
        if w.is_some() {
            for row in weighted.chunks_exact_mut(m) {
                row.iter_mut()
                    .zip(rows.clone())
                    .for_each(|(v, i)| *v *= weight(i));
            }
        }
        PackedB::new(&centred, p, m, p).add_product(&weighted, m, p, p, sums, p);
    });
    let b: Vec<f64> = (0..d).map(|j| gram[j * p + d]).collect();
    let a = Matrix::from_fn(d, d, |j, k| {
        let v = gram[j.min(k) * p + j.max(k)];
        v + if j == k { l2 } else { 0.0 }
    });
    let coef = solve_normal_equations(&a, &b)?;
    let intercept = if fit_intercept {
        ym - dot(&coef, xm)
    } else {
        0.0
    };
    Ok((coef, intercept))
}

/// Solve `A x = b` for a symmetric positive (semi)definite `A`.
pub(crate) fn solve_normal_equations(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    match dsml_numerical::linalg::cholesky(a) {
        Ok(l) => Ok(dsml_numerical::linalg::cholesky_solve(&l, b)),
        Err(_) => dsml_numerical::linalg::lstsq(a, b),
    }
}

/// Linear predictions X·w + b.
pub fn linear_predict(x: &Matrix, coef: &[f64], intercept: f64) -> Vec<f64> {
    let mut out = vec![intercept; x.nrows()];
    let threads = threads_for(x.nrows() * x.ncols());
    let chunk = if threads > 1 { 4 * BLOCK } else { x.nrows() };
    par_chunks_mut(&mut out, chunk, |c, out| {
        for (i, v) in out.iter_mut().enumerate() {
            *v = dot(x.row(c * chunk + i), coef) + intercept;
        }
    });
    out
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
