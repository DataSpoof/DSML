//! Linear models: ordinary least squares, Ridge, Lasso, ElasticNet, logistic
//! regression, SGD (online) classifiers/regressors, Bayesian ridge, Huber, quantile,
//! RANSAC and Theil–Sen robust regression, and GLMs (Poisson, Gamma, Tweedie).

use crate::common::*;
use dsml_core::{DsmlError, Estimator, Matrix, Result, Rng};
use dsml_numerical::optimize::{lbfgs, soft_threshold};

// ---------------------------------------------------------------- OLS
/// Ordinary least squares.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct LinearRegression {
    pub fit_intercept: bool,
    pub coef_: Vec<f64>,
    pub intercept_: f64,
    n_features: Option<usize>,
}
impl Default for LinearRegression {
    fn default() -> Self {
        LinearRegression {
            fit_intercept: true,
            coef_: vec![],
            intercept_: 0.0,
            n_features: None,
        }
    }
}
impl LinearRegression {
    pub fn new() -> Self {
        Self::default()
    }
    pub(crate) fn from_parts(coef: Vec<f64>, intercept: f64) -> Self {
        let n = coef.len();
        LinearRegression {
            fit_intercept: true,
            coef_: coef,
            intercept_: intercept,
            n_features: Some(n),
        }
    }
}
hyper_params!(LinearRegression, "LinearRegression"; fit_intercept: bool);
impl Estimator for LinearRegression {
    fn name(&self) -> &'static str {
        "LinearRegression"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        prepare_regression(x, y)?;
        // centred least squares via QR/pseudo-inverse for numerical stability
        let (xm, ym) = if self.fit_intercept {
            (x.col_means(), y.iter().sum::<f64>() / y.len() as f64)
        } else {
            (vec![0.0; x.ncols()], 0.0)
        };
        let mut xc = x.clone();
        for r in 0..xc.nrows() {
            for (v, m) in xc.row_mut(r).iter_mut().zip(&xm) {
                *v -= m;
            }
        }
        let yc: Vec<f64> = y.iter().map(|v| v - ym).collect();
        self.coef_ = match normal_equations(&xc, &yc) {
            Some(c) => c,
            None => dsml_numerical::linalg::lstsq(&xc, &yc)?,
        };
        self.intercept_ = ym - dot(&self.coef_, &xm);
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(linear_predict(x, &self.coef_, self.intercept_))
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    fn feature_importances(&self) -> Option<Vec<f64>> {
        Some(self.coef_.iter().map(|c| c.abs()).collect())
    }
    estimator_common!(Estimator);
}

/// Rows per block of the parallel Gram / gradient passes. Blocks are reduced in
/// order, so results do not depend on the thread count.
const ROW_BLOCK: usize = 8192;

/// Least squares through the normal equations `XᵀX w = Xᵀy` with a Cholesky solve,
/// for tall, well-conditioned problems: one parallel pass over the data instead of
/// a QR factorisation. Returns `None` (the caller falls back to QR) when the data is
/// not tall enough or `XᵀX` is ill-conditioned — the normal equations square the
/// condition number, so they are used only while `cond(XᵀX) < 1e8`.
fn normal_equations(x: &Matrix, y: &[f64]) -> Option<Vec<f64>> {
    let (n, d) = x.shape();
    if d == 0 || n < 4 * d || n < 2 * ROW_BLOCK {
        return None;
    }
    let blocks = n.div_ceil(ROW_BLOCK);
    let parts =
        dsml_core::parallel::par_range(blocks, dsml_core::parallel::default_threads(), |b| {
            let mut g = vec![0.0; d * d];
            let mut v = vec![0.0; d];
            for r in b * ROW_BLOCK..((b + 1) * ROW_BLOCK).min(n) {
                let row = x.row(r);
                for i in 0..d {
                    if row[i] != 0.0 {
                        dsml_core::simd::axpy(row[i], &row[i..], &mut g[i * d + i..(i + 1) * d]);
                    }
                }
                dsml_core::simd::axpy(y[r], row, &mut v);
            }
            (g, v)
        });
    let (mut g, mut v) = (vec![0.0; d * d], vec![0.0; d]);
    for (pg, pv) in parts {
        g.iter_mut().zip(&pg).for_each(|(a, b)| *a += b);
        v.iter_mut().zip(&pv).for_each(|(a, b)| *a += b);
    }
    let gm = Matrix::from_fn(
        d,
        d,
        |i, j| if i <= j { g[i * d + j] } else { g[j * d + i] },
    );
    let l = dsml_numerical::linalg::cholesky(&gm).ok()?;
    let diag: Vec<f64> = (0..d).map(|i| l.get(i, i)).collect();
    let (lo, hi) = diag
        .iter()
        .fold((f64::INFINITY, 0.0f64), |(a, b), &v| (a.min(v), b.max(v)));
    // cond(XᵀX) ≥ (max Lᵢᵢ / min Lᵢᵢ)²; require a comfortable margin below 1e8
    if !(lo > 0.0) || (hi / lo).powi(2) > 1e6 {
        return None;
    }
    let w = dsml_numerical::linalg::cholesky_solve(&l, &v);
    w.iter().all(|c| c.is_finite()).then_some(w)
}

// ---------------------------------------------------------------- Ridge
/// L2-regularised least squares.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Ridge {
    pub alpha: f64,
    pub fit_intercept: bool,
    pub coef_: Vec<f64>,
    pub intercept_: f64,
    n_features: Option<usize>,
}
impl Ridge {
    pub fn new(alpha: f64) -> Self {
        Ridge {
            alpha,
            fit_intercept: true,
            coef_: vec![],
            intercept_: 0.0,
            n_features: None,
        }
    }
}
impl Default for Ridge {
    fn default() -> Self {
        Ridge::new(1.0)
    }
}
hyper_params!(Ridge, "Ridge"; alpha: f64, fit_intercept: bool);
impl Estimator for Ridge {
    fn name(&self) -> &'static str {
        "Ridge"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        prepare_regression(x, y)?;
        dsml_core::validation::check_range("alpha", self.alpha, 0.0, f64::INFINITY)?;
        let (c, b) = weighted_least_squares(x, y, None, self.alpha.max(1e-12), self.fit_intercept)?;
        self.coef_ = c;
        self.intercept_ = b;
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(linear_predict(x, &self.coef_, self.intercept_))
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    fn feature_importances(&self) -> Option<Vec<f64>> {
        Some(self.coef_.iter().map(|c| c.abs()).collect())
    }
    estimator_common!(Estimator);
}

// ---------------------------------------------------------------- ElasticNet / Lasso
/// ElasticNet (and Lasso when `l1_ratio = 1`) fitted by cyclic coordinate descent on
/// `1/(2n)||y − Xw||² + α·l1_ratio·||w||₁ + α(1−l1_ratio)/2·||w||²`.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct ElasticNet {
    pub alpha: f64,
    pub l1_ratio: f64,
    pub fit_intercept: bool,
    pub max_iter: usize,
    pub tol: f64,
    pub coef_: Vec<f64>,
    pub intercept_: f64,
    pub n_iter_: usize,
    lasso: bool,
    n_features: Option<usize>,
}
impl ElasticNet {
    pub fn new(alpha: f64, l1_ratio: f64) -> Self {
        ElasticNet {
            alpha,
            l1_ratio,
            fit_intercept: true,
            max_iter: 1000,
            tol: 1e-4,
            coef_: vec![],
            intercept_: 0.0,
            n_iter_: 0,
            lasso: false,
            n_features: None,
        }
    }
}
impl Default for ElasticNet {
    fn default() -> Self {
        ElasticNet::new(1.0, 0.5)
    }
}
/// Lasso regression (ElasticNet with l1_ratio = 1).
#[allow(non_snake_case)]
pub fn Lasso(alpha: f64) -> ElasticNet {
    let mut e = ElasticNet::new(alpha, 1.0);
    e.lasso = true;
    e
}
hyper_params!(ElasticNet, "ElasticNet"; alpha: f64, l1_ratio: f64, fit_intercept: bool, max_iter: usize, tol: f64);
impl Estimator for ElasticNet {
    fn name(&self) -> &'static str {
        if self.lasso {
            "Lasso"
        } else {
            "ElasticNet"
        }
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        prepare_regression(x, y)?;
        dsml_core::validation::check_range("l1_ratio", self.l1_ratio, 0.0, 1.0)?;
        let (n, d) = x.shape();
        let (xm, ym) = if self.fit_intercept {
            (x.col_means(), y.iter().sum::<f64>() / n as f64)
        } else {
            (vec![0.0; d], 0.0)
        };
        // column-major centred copy for fast coordinate updates
        let cols: Vec<Vec<f64>> = (0..d)
            .map(|j| x.col(j).iter().map(|v| v - xm[j]).collect())
            .collect();
        let norms: Vec<f64> = cols.iter().map(|c| dot(c, c) / n as f64).collect();
        let mut w = if self.coef_.len() == d {
            self.coef_.clone()
        } else {
            vec![0.0; d]
        }; // warm start
        let mut r: Vec<f64> = (0..n)
            .map(|i| y[i] - ym - (0..d).map(|j| cols[j][i] * w[j]).sum::<f64>())
            .collect();
        let l1 = self.alpha * self.l1_ratio;
        let l2 = self.alpha * (1.0 - self.l1_ratio);
        let mut it = 0;
        while it < self.max_iter {
            it += 1;
            let mut max_change: f64 = 0.0;
            let mut max_w: f64 = 0.0;
            for j in 0..d {
                if norms[j] == 0.0 {
                    continue;
                }
                let old = w[j];
                let rho = dot(&cols[j], &r) / n as f64 + norms[j] * old;
                let new = soft_threshold(rho, l1) / (norms[j] + l2);
                if new != old {
                    let delta = new - old;
                    for (ri, xi) in r.iter_mut().zip(&cols[j]) {
                        *ri -= delta * xi;
                    }
                    w[j] = new;
                }
                max_change = max_change.max((new - old).abs());
                max_w = max_w.max(new.abs());
            }
            if max_w == 0.0 || max_change / max_w < self.tol {
                break;
            }
        }
        self.n_iter_ = it;
        self.intercept_ = ym - dot(&w, &xm);
        self.coef_ = w;
        self.n_features = Some(d);
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(linear_predict(x, &self.coef_, self.intercept_))
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    fn feature_importances(&self) -> Option<Vec<f64>> {
        Some(self.coef_.iter().map(|c| c.abs()).collect())
    }
    estimator_common!(Estimator);
}

// ---------------------------------------------------------------- Logistic regression
/// Rows per parallel task of [`LogisticRegression`].
const LOGISTIC_BLOCK: usize = 2048;

/// Turn decision values (`z.len() / k` per class, one class after the other) into gradients of the
/// weighted log loss; returns the loss. Only the first `labels.len()` values of a class are used.
fn softmax_gradient(z: &mut [f64], labels: &[usize], weights: &[f64]) -> f64 {
    const L: usize = 64;
    let n = labels.len();
    let (mut most, mut total, mut own) = ([f64::NEG_INFINITY; L], [0.0; L], [0.0; L]);
    let (most, total, own) = (&mut most[..n], &mut total[..n], &mut own[..n]);
    for ((o, &c), i) in own.iter_mut().zip(labels).zip(0..) {
        *o = z[c * L + i];
    }
    dsml_core::simd::vectorize(|| {
        for z in z.chunks_exact(L) {
            for (m, z) in most.iter_mut().zip(z) {
                *m = if *z > *m { *z } else { *m };
            }
        }
        for z in z.chunks_exact_mut(L) {
            for ((z, m), t) in z.iter_mut().zip(most.iter()).zip(total.iter_mut()) {
                *z = dsml_core::vmath::exp_f64(*z - m);
                *t += *z;
            }
        }
        for z in z.chunks_exact_mut(L) {
            for ((z, t), w) in z.iter_mut().zip(total.iter()).zip(weights) {
                *z = *z / t * w;
            }
        }
    });
    let mut loss = 0.0;
    for (i, &c) in labels.iter().enumerate() {
        z[c * L + i] -= weights[i];
        loss += weights[i] * (most[i] + total[i].ln() - own[i]);
    }
    loss
}

/// Multinomial logistic regression with L2 penalty (`C` = inverse strength), fitted by L-BFGS.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct LogisticRegression {
    pub c: f64,
    pub fit_intercept: bool,
    pub max_iter: usize,
    pub tol: f64,
    pub class_weight_balanced: bool,
    /// (n_classes × n_features) coefficients.
    pub coef_: Matrix,
    pub intercept_: Vec<f64>,
    classes: Vec<f64>,
    n_features: Option<usize>,
}
impl LogisticRegression {
    pub fn new() -> Self {
        LogisticRegression {
            c: 1.0,
            fit_intercept: true,
            max_iter: 200,
            tol: 1e-6,
            class_weight_balanced: false,
            coef_: Matrix::zeros(0, 0),
            intercept_: vec![],
            classes: vec![],
            n_features: None,
        }
    }
    pub fn with_c(mut self, c: f64) -> Self {
        self.c = c;
        self
    }
    pub(crate) fn from_parts(coef: Matrix, intercept: Vec<f64>, classes: Vec<f64>) -> Self {
        let mut m = LogisticRegression::new();
        m.n_features = Some(coef.ncols());
        m.coef_ = coef;
        m.intercept_ = intercept;
        m.classes = classes;
        m
    }
    fn logits(&self, x: &Matrix) -> Matrix {
        let mut z = x.matmul(&self.coef_.transpose()).expect("shapes checked");
        for r in 0..z.nrows() {
            for (v, b) in z.row_mut(r).iter_mut().zip(&self.intercept_) {
                *v += b;
            }
        }
        z
    }
}
impl Default for LogisticRegression {
    fn default() -> Self {
        Self::new()
    }
}
hyper_params!(LogisticRegression, "LogisticRegression"; c: f64, fit_intercept: bool, max_iter: usize, tol: f64, class_weight_balanced: bool);
impl Estimator for LogisticRegression {
    fn name(&self) -> &'static str {
        "LogisticRegression"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let (classes, enc) = prepare_classification(x, y)?;
        dsml_core::validation::check_positive("C", self.c)?;
        let (n, d) = x.shape();
        let k = classes.len();
        let counts: Vec<f64> = (0..k)
            .map(|c| enc.iter().filter(|v| **v == c).count() as f64)
            .collect();
        let sw: Vec<f64> = enc
            .iter()
            .map(|&c| {
                if self.class_weight_balanced {
                    n as f64 / (k as f64 * counts[c])
                } else {
                    1.0
                }
            })
            .collect();
        let swsum: f64 = sw.iter().sum();
        let p = d + 1;
        let reg = 1.0 / (self.c * swsum);
        let fit_b = self.fit_intercept;
        let blocks = n.div_ceil(LOGISTIC_BLOCK);
        let threads = if n * d * k > 200_000 {
            dsml_core::parallel::default_threads()
        } else {
            1
        };
        // mostly-zero inputs (TF-IDF, one-hot) are visited through a CSR copy of their
        // non-zeros, which skips only exact zeros and so computes the same objective
        let nnz = x.as_slice().iter().filter(|v| **v != 0.0).count();
        let csr: Option<(Vec<usize>, Vec<u32>, Vec<f64>)> =
            (d >= 64 && nnz * 4 < n * d).then(|| {
                let (mut ptr, mut idx, mut val) = (
                    vec![0usize],
                    Vec::with_capacity(nnz),
                    Vec::with_capacity(nnz),
                );
                for i in 0..n {
                    for (j, &v) in x.row(i).iter().enumerate() {
                        if v != 0.0 {
                            idx.push(j as u32);
                            val.push(v);
                        }
                    }
                    ptr.push(idx.len());
                }
                (ptr, idx, val)
            });
        // loss and gradient of one row block. With two classes the rows of `w` stay exactly
        // opposite to each other (they start at zero and their gradients are opposite), so
        // one of them is enough.
        let work = |(w, mirrored, b): (std::sync::Arc<Vec<f64>>, bool, usize)| {
            let first = usize::from(mirrored);
            let mut loss = 0.0;
            let mut grad = vec![0.0; k * p];
            // decision values, then loss gradients, class by class for a few rows at a time
            const ROWS: usize = 64;
            let mut z = vec![0.0; k * ROWS];
            let end = ((b + 1) * LOGISTIC_BLOCK).min(n);
            for start in (b * LOGISTIC_BLOCK..end).step_by(ROWS) {
                let rows = start..(start + ROWS).min(end);
                let nonzeros = |i: usize| {
                    csr.as_ref()
                        .map(|(ptr, idx, val)| (&idx[ptr[i]..ptr[i + 1]], &val[ptr[i]..ptr[i + 1]]))
                };
                for c in first..k {
                    let row = &w[c * p..(c + 1) * p];
                    for (z, i) in z[c * ROWS..].iter_mut().zip(rows.clone()) {
                        let lin = match nonzeros(i) {
                            Some((ix, vs)) => {
                                ix.iter().zip(vs).map(|(&j, v)| row[j as usize] * v).sum()
                            }
                            None => dot(&row[..d], x.row(i)),
                        };
                        *z = lin + if fit_b { row[d] } else { 0.0 };
                    }
                }
                if mirrored {
                    let (zero, one) = z.split_at_mut(ROWS);
                    zero.iter_mut().zip(one).for_each(|(a, b)| *a = -*b);
                }
                loss += softmax_gradient(&mut z, &enc[rows.clone()], &sw[rows.clone()]);
                for c in first..k {
                    let gr = &mut grad[c * p..(c + 1) * p];
                    for (&g, i) in z[c * ROWS..].iter().zip(rows.clone()) {
                        match nonzeros(i) {
                            Some((ix, vs)) => ix
                                .iter()
                                .zip(vs)
                                .for_each(|(&j, v)| gr[j as usize] += g * v),
                            None => dsml_core::simd::axpy(g, x.row(i), &mut gr[..d]),
                        }
                        if fit_b {
                            gr[d] += g;
                        }
                    }
                }
            }
            if mirrored {
                let (zero, one) = grad.split_at_mut(p);
                zero.iter_mut().zip(one).for_each(|(a, b)| *a = -*b);
            }
            (loss, grad)
        };
        let res = dsml_core::parallel::scoped_pool(threads, work, |pool| {
            let obj = |w: &[f64]| -> (f64, Vec<f64>) {
                let mirrored = k == 2 && w[..p].iter().zip(&w[p..]).all(|(a, b)| *a == -b);
                let shared = std::sync::Arc::new(w.to_vec());
                // summed in block order
                let parts = pool.run((0..blocks).map(|b| (shared.clone(), mirrored, b)).collect());
                let mut loss = 0.0;
                let mut grad = vec![0.0; k * p];
                for (l, g) in parts {
                    loss += l;
                    grad.iter_mut().zip(&g).for_each(|(a, b)| *a += b);
                }
                loss /= swsum;
                grad.iter_mut().for_each(|g| *g /= swsum);
                for c in 0..k {
                    for j in 0..d {
                        let wv = w[c * p + j];
                        loss += 0.5 * reg * wv * wv;
                        grad[c * p + j] += reg * wv;
                    }
                }
                (loss, grad)
            };
            lbfgs(obj, &vec![0.0; k * p], 10, self.tol, self.max_iter)
        });
        let wm = Matrix::from_vec(k, p, res.x)?;
        self.coef_ = Matrix::from_fn(k, d, |c, j| wm.get(c, j));
        self.intercept_ = (0..k).map(|c| wm.get(c, d)).collect();
        self.classes = classes;
        self.n_features = Some(d);
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        Ok(proba_to_labels(&self.predict_proba(x)?, &self.classes))
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted_predict(x, self.n_features, self.name())?;
        let mut z = self.logits(x);
        softmax_rows(&mut z);
        Ok(z)
    }
    fn decision_function(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        let z = self.logits(x);
        Ok((0..z.nrows())
            .map(|r| {
                if z.ncols() == 2 {
                    z.get(r, 1) - z.get(r, 0)
                } else {
                    z.row(r).iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                }
            })
            .collect())
    }
    fn classes(&self) -> &[f64] {
        &self.classes
    }
    fn is_classifier(&self) -> bool {
        true
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    fn feature_importances(&self) -> Option<Vec<f64>> {
        Some(
            (0..self.coef_.ncols())
                .map(|j| {
                    (0..self.coef_.nrows())
                        .map(|c| self.coef_.get(c, j).abs())
                        .sum::<f64>()
                })
                .collect(),
        )
    }
    estimator_common!(Estimator);
}

// ---------------------------------------------------------------- SGD
/// Linear model trained by stochastic gradient descent; supports `partial_fit`
/// (online / incremental learning). Losses: `hinge` (linear SVM), `log_loss`
/// (logistic), `modified_huber`, `squared_error`, `huber`, `epsilon_insensitive`.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct SgdModel {
    pub loss: String,
    pub alpha: f64,
    pub l1_ratio: f64,
    pub eta0: f64,
    pub max_iter: usize,
    /// Early stopping as in scikit-learn: stop once the summed training loss of an
    /// epoch has failed to beat the best so far by `tol · n_samples` for
    /// `n_iter_no_change` epochs in a row. `n_iter_no_change = 0` always runs
    /// `max_iter` epochs.
    #[state(default)]
    pub tol: f64,
    #[state(default)]
    pub n_iter_no_change: usize,
    pub epsilon: f64,
    pub random_state: Option<u64>,
    pub coef_: Matrix,
    pub intercept_: Vec<f64>,
    classes: Vec<f64>,
    classifier: bool,
    t: f64,
    n_features: Option<usize>,
}
impl SgdModel {
    pub fn classifier(loss: &str) -> Self {
        SgdModel {
            loss: loss.into(),
            alpha: 1e-4,
            l1_ratio: 0.0,
            eta0: 0.01,
            max_iter: 20,
            tol: 1e-3,
            n_iter_no_change: 5,
            epsilon: 0.1,
            random_state: Some(0),
            coef_: Matrix::zeros(0, 0),
            intercept_: vec![],
            classes: vec![],
            classifier: true,
            t: 1.0,
            n_features: None,
        }
    }
    pub fn regressor(loss: &str) -> Self {
        SgdModel {
            classifier: false,
            ..SgdModel::classifier(loss)
        }
    }
    fn dloss(&self, p: f64, y: f64) -> f64 {
        match self.loss.as_str() {
            "hinge" => {
                if y * p < 1.0 {
                    -y
                } else {
                    0.0
                }
            }
            "log_loss" | "log" => -y / (1.0 + (y * p).exp()),
            "modified_huber" => {
                let z = y * p;
                if z >= 1.0 {
                    0.0
                } else if z >= -1.0 {
                    -2.0 * y * (1.0 - z)
                } else {
                    -4.0 * y
                }
            }
            "huber" => {
                let r = p - y;
                if r.abs() <= self.epsilon {
                    r
                } else {
                    self.epsilon * r.signum()
                }
            }
            "epsilon_insensitive" => {
                let r = p - y;
                if r.abs() <= self.epsilon {
                    0.0
                } else {
                    r.signum()
                }
            }
            _ => p - y, // squared_error
        }
    }
    fn loss_value(&self, p: f64, y: f64) -> f64 {
        match self.loss.as_str() {
            "hinge" => (1.0 - y * p).max(0.0),
            "log_loss" | "log" => {
                let z = y * p;
                if z > 18.0 {
                    (-z).exp()
                } else if z < -18.0 {
                    -z
                } else {
                    (1.0 + (-z).exp()).ln()
                }
            }
            "modified_huber" => {
                let z = y * p;
                if z >= 1.0 {
                    0.0
                } else if z >= -1.0 {
                    (1.0 - z).powi(2)
                } else {
                    -4.0 * z
                }
            }
            "huber" => {
                let r = (p - y).abs();
                if r <= self.epsilon {
                    0.5 * r * r
                } else {
                    self.epsilon * (r - 0.5 * self.epsilon)
                }
            }
            "epsilon_insensitive" => ((p - y).abs() - self.epsilon).max(0.0),
            _ => 0.5 * (p - y).powi(2),
        }
    }
    /// One pass over `order`; returns the summed loss of each sample, measured just
    /// before its update (as scikit-learn does).
    fn epoch(&mut self, x: &Matrix, targets: &[Vec<f64>], order: &[usize]) -> f64 {
        let d = x.ncols();
        let mut sum_loss = 0.0;
        for &i in order {
            let xi = x.row(i);
            let eta = self.eta0 / self.t.sqrt().sqrt();
            self.t += 1.0;
            for c in 0..self.coef_.nrows() {
                let p = dot(self.coef_.row(c), xi) + self.intercept_[c];
                sum_loss += self.loss_value(p, targets[c][i]);
                let g = self.dloss(p, targets[c][i]);
                let row = self.coef_.row_mut(c);
                for j in 0..d {
                    let w = row[j];
                    let mut nw = w - eta * (g * xi[j] + self.alpha * (1.0 - self.l1_ratio) * w);
                    if self.l1_ratio > 0.0 {
                        nw = soft_threshold(nw, eta * self.alpha * self.l1_ratio);
                    }
                    row[j] = nw;
                }
                self.intercept_[c] -= eta * g;
            }
        }
        sum_loss
    }
    fn init(&mut self, x: &Matrix, y: &[f64]) -> Result<Vec<Vec<f64>>> {
        let d = x.ncols();
        if self.classifier {
            if self.classes.is_empty() {
                self.classes = dsml_core::validation::check_classification_targets(y)?;
            }
            let k = if self.classes.len() == 2 {
                1
            } else {
                self.classes.len()
            };
            if self.coef_.nrows() != k || self.coef_.ncols() != d {
                self.coef_ = Matrix::zeros(k, d);
                self.intercept_ = vec![0.0; k];
            }
            let pos = |c: usize| {
                if self.classes.len() == 2 {
                    self.classes[1]
                } else {
                    self.classes[c]
                }
            };
            Ok((0..k)
                .map(|c| {
                    y.iter()
                        .map(|v| if *v == pos(c) { 1.0 } else { -1.0 })
                        .collect()
                })
                .collect())
        } else {
            if self.coef_.nrows() != 1 || self.coef_.ncols() != d {
                self.coef_ = Matrix::zeros(1, d);
                self.intercept_ = vec![0.0];
            }
            Ok(vec![y.to_vec()])
        }
    }
    fn scores(&self, x: &Matrix) -> Matrix {
        let mut z = x.matmul(&self.coef_.transpose()).expect("shape");
        for r in 0..z.nrows() {
            for (v, b) in z.row_mut(r).iter_mut().zip(&self.intercept_) {
                *v += b;
            }
        }
        z
    }
}
hyper_params!(SgdModel, "SGD"; loss: string, alpha: f64, l1_ratio: f64, eta0: f64, max_iter: usize, tol: f64, n_iter_no_change: usize, epsilon: f64, random_state: opt_u64);
impl Estimator for SgdModel {
    fn name(&self) -> &'static str {
        if self.classifier {
            "SGDClassifier"
        } else {
            "SGDRegressor"
        }
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        dsml_core::validation::check_xy(x, y)?;
        self.coef_ = Matrix::zeros(0, 0);
        self.classes.clear();
        self.t = 1.0;
        let targets = self.init(x, y)?;
        let mut rng = Rng::from_option(self.random_state);
        let (mut best, mut stale) = (f64::INFINITY, 0usize);
        for _ in 0..self.max_iter {
            let order = rng.permutation(x.nrows());
            let loss = self.epoch(x, &targets, &order);
            if self.n_iter_no_change > 0 {
                stale = if loss > best - self.tol * x.nrows() as f64 {
                    stale + 1
                } else {
                    0
                };
                best = best.min(loss);
                if stale >= self.n_iter_no_change {
                    break;
                }
            }
        }
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn partial_fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        dsml_core::validation::check_xy(x, y)?;
        if let Some(n) = self.n_features {
            dsml_core::validation::check_predict(x, n, self.name())?;
        }
        if self.classifier && !self.classes.is_empty() {
            if let Some(v) = y.iter().find(|v| !self.classes.contains(v)) {
                return Err(DsmlError::invalid(format!(
                    "partial_fit: unseen class {v}; classes are fixed after the first call"
                )));
            }
        }
        let targets = self.init(x, y)?;
        let order: Vec<usize> = (0..x.nrows()).collect();
        self.epoch(x, &targets, &order);
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        let z = self.scores(x);
        if !self.classifier {
            return Ok(z.col(0));
        }
        Ok((0..z.nrows())
            .map(|r| {
                if self.classes.len() == 2 {
                    if z.get(r, 0) > 0.0 {
                        self.classes[1]
                    } else {
                        self.classes[0]
                    }
                } else {
                    self.classes[argmax(z.row(r))]
                }
            })
            .collect())
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        if !self.classifier || !matches!(self.loss.as_str(), "log_loss" | "log" | "modified_huber")
        {
            return Err(DsmlError::unsupported(
                "predict_proba requires loss='log_loss' or 'modified_huber'",
            ));
        }
        check_fitted_predict(x, self.n_features, self.name())?;
        let z = self.scores(x);
        let sig = dsml_numerical::special::sigmoid;
        if self.classes.len() == 2 {
            Ok(Matrix::from_fn(z.nrows(), 2, |r, c| {
                let p = sig(z.get(r, 0));
                if c == 1 {
                    p
                } else {
                    1.0 - p
                }
            }))
        } else {
            let mut p = Matrix::from_fn(z.nrows(), z.ncols(), |r, c| sig(z.get(r, c)));
            for r in 0..p.nrows() {
                let s: f64 = p.row(r).iter().sum();
                p.row_mut(r).iter_mut().for_each(|v| *v /= s.max(1e-300));
            }
            Ok(p)
        }
    }
    fn decision_function(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(self.scores(x).col(0))
    }
    fn classes(&self) -> &[f64] {
        &self.classes
    }
    fn is_classifier(&self) -> bool {
        self.classifier
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    estimator_common!(Estimator);
}

/// Linear SVM classifier – scikit-learn `LinearSVC` (dual coordinate descent, see
/// [`crate::svm::LinearSVC`]).
pub fn linear_svc(c: f64) -> crate::svm::LinearSVC {
    crate::svm::LinearSVC::new(c)
}

// ---------------------------------------------------------------- Bayesian ridge
/// Bayesian ridge regression with evidence maximisation of the noise (alpha) and
/// weight (lambda) precisions; provides predictive standard deviations.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct BayesianRidge {
    pub max_iter: usize,
    pub tol: f64,
    pub alpha_: f64,
    pub lambda_: f64,
    pub coef_: Vec<f64>,
    pub intercept_: f64,
    sigma: Matrix,
    xm: Vec<f64>,
    n_features: Option<usize>,
}
impl Default for BayesianRidge {
    fn default() -> Self {
        BayesianRidge {
            max_iter: 300,
            tol: 1e-6,
            alpha_: 1.0,
            lambda_: 1.0,
            coef_: vec![],
            intercept_: 0.0,
            sigma: Matrix::zeros(0, 0),
            xm: vec![],
            n_features: None,
        }
    }
}
impl BayesianRidge {
    pub fn new() -> Self {
        Self::default()
    }
    /// Predictive mean and standard deviation.
    pub fn predict_with_std(&self, x: &Matrix) -> Result<(Vec<f64>, Vec<f64>)> {
        check_fitted_predict(x, self.n_features, "BayesianRidge")?;
        let mean = linear_predict(x, &self.coef_, self.intercept_);
        let std = x
            .rows_iter()
            .map(|r| {
                let xc: Vec<f64> = r.iter().zip(&self.xm).map(|(a, b)| a - b).collect();
                let s = self.sigma.matvec(&xc).expect("shape");
                (1.0 / self.alpha_ + dot(&xc, &s)).sqrt()
            })
            .collect();
        Ok((mean, std))
    }
}
hyper_params!(BayesianRidge, "BayesianRidge"; max_iter: usize, tol: f64);
impl Estimator for BayesianRidge {
    fn name(&self) -> &'static str {
        "BayesianRidge"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        prepare_regression(x, y)?;
        let (n, d) = x.shape();
        let xm = x.col_means();
        let ym = y.iter().sum::<f64>() / n as f64;
        let xc = Matrix::from_fn(n, d, |i, j| x.get(i, j) - xm[j]);
        let yc: Vec<f64> = y.iter().map(|v| v - ym).collect();
        let xtx = xc.gram();
        let xty = xc.t_matvec(&yc)?;
        let (eig, _) = dsml_numerical::linalg::eigh(&xtx)?;
        let var = dsml_numerical::stats::variance(&yc, 0).max(1e-12);
        let (mut alpha, mut lambda) = (1.0 / var, 1.0);
        let mut w = vec![0.0; d];
        for _ in 0..self.max_iter {
            let mut a = xtx.scale(alpha);
            for j in 0..d {
                a.set(j, j, a.get(j, j) + lambda);
            }
            let l = dsml_numerical::linalg::cholesky(&a)?;
            let nw: Vec<f64> = dsml_numerical::linalg::cholesky_solve(&l, &xty)
                .into_iter()
                .map(|v| v * alpha)
                .collect();
            let gamma: f64 = eig
                .iter()
                .map(|e| alpha * e.max(0.0) / (lambda + alpha * e.max(0.0)))
                .sum();
            let rss: f64 = (0..n).map(|i| (yc[i] - dot(xc.row(i), &nw)).powi(2)).sum();
            let ww = dot(&nw, &nw);
            let new_lambda = gamma / ww.max(1e-300);
            let new_alpha = (n as f64 - gamma) / rss.max(1e-300);
            let change = nw.iter().zip(&w).map(|(a, b)| (a - b).abs()).sum::<f64>();
            w = nw;
            alpha = new_alpha;
            lambda = new_lambda;
            if change < self.tol {
                break;
            }
        }
        let mut a = xtx.scale(alpha);
        for j in 0..d {
            a.set(j, j, a.get(j, j) + lambda);
        }
        self.sigma = dsml_numerical::linalg::inverse(&a)?;
        self.alpha_ = alpha;
        self.lambda_ = lambda;
        self.intercept_ = ym - dot(&w, &xm);
        self.coef_ = w;
        self.xm = xm;
        self.n_features = Some(d);
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(linear_predict(x, &self.coef_, self.intercept_))
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    estimator_common!(Estimator);
}

// ---------------------------------------------------------------- Robust: Huber, Quantile
/// Huber regression (robust to outliers) via iteratively re-weighted least squares
/// with a MAD-based scale estimate.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct HuberRegressor {
    pub epsilon: f64,
    pub alpha: f64,
    pub max_iter: usize,
    pub coef_: Vec<f64>,
    pub intercept_: f64,
    pub scale_: f64,
    n_features: Option<usize>,
}
impl Default for HuberRegressor {
    fn default() -> Self {
        HuberRegressor {
            epsilon: 1.35,
            alpha: 1e-4,
            max_iter: 100,
            coef_: vec![],
            intercept_: 0.0,
            scale_: 1.0,
            n_features: None,
        }
    }
}
hyper_params!(HuberRegressor, "HuberRegressor"; epsilon: f64, alpha: f64, max_iter: usize);
impl Estimator for HuberRegressor {
    fn name(&self) -> &'static str {
        "HuberRegressor"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        prepare_regression(x, y)?;
        use crate::common::{solve_normal_equations, sum_vectors, threads_for, transposed, BLOCK};
        let l2 = self.alpha.max(1e-10);
        let (mut c, mut b) = weighted_least_squares(x, y, None, l2, true)?;
        let mut scale = 1.0;
        let ((n, d), epsilon) = (x.shape(), self.epsilon);
        let p = d + 2;
        // Iteratively reweighted least squares. The data is centred once, on the plain means,
        // and a column of ones accounts for the weighted means.
        let xm = x.col_means();
        let ym = y.iter().sum::<f64>() / n as f64;
        /// One block of rows of a step.
        enum Task {
            /// Residuals for these coefficients.
            Residuals(std::sync::Arc<(Vec<f64>, f64)>, usize),
            /// Σ w z zᵀ with z = (x, y, 1) for the weights of the block.
            Gram(Vec<f64>, usize),
        }
        let work = |task: Task| match task {
            Task::Residuals(model, start) => {
                let rows = start..(start + BLOCK).min(n);
                rows.map(|i| y[i] - (dot(x.row(i), &model.0) + model.1))
                    .collect()
            }
            Task::Gram(w, start) => {
                let m = w.len();
                let mut z = vec![1.0; m * p];
                for (i, z) in z.chunks_exact_mut(p).enumerate() {
                    for ((o, v), mean) in z.iter_mut().zip(x.row(start + i)).zip(&xm) {
                        *o = v - mean;
                    }
                    z[d] = y[start + i] - ym;
                }
                let mut weighted = transposed(&z, p);
                for row in weighted.chunks_exact_mut(m) {
                    row.iter_mut().zip(&w).for_each(|(v, w)| *v *= w);
                }
                let mut sums = vec![0.0; p * p];
                dsml_core::matrix::PackedB::new(&z, p, m, p)
                    .add_product(&weighted, m, p, p, &mut sums, p);
                sums
            }
        };
        dsml_core::parallel::scoped_pool(threads_for(n * p * p), work, |pool| -> Result<()> {
            for _ in 0..self.max_iter {
                let model = std::sync::Arc::new((c.clone(), b));
                let starts = || (0..n).step_by(BLOCK);
                let tasks = starts().map(|s| Task::Residuals(model.clone(), s));
                let residuals: Vec<Vec<f64>> = pool.run(tasks.collect());
                let abs: Vec<f64> = residuals.iter().flatten().map(|v| v.abs()).collect();
                scale = (dsml_numerical::stats::median(&abs) / 0.6745).max(1e-12);
                let tasks = starts().zip(abs.chunks(BLOCK)).map(|(start, r)| {
                    let w = r.iter().map(|r| {
                        let z = r / scale;
                        if z <= epsilon {
                            1.0
                        } else {
                            epsilon / z
                        }
                    });
                    Task::Gram(w.collect(), start)
                });
                let g = sum_vectors(pool.run(tasks.collect()), p * p);
                let sw = g[p * p - 1];
                let mean = |j: usize| g[j * p + d + 1] / sw;
                let centred = |j: usize, k: usize| {
                    g[j.min(k) * p + j.max(k)] - g[j * p + d + 1] * g[k * p + d + 1] / sw
                };
                let gram =
                    Matrix::from_fn(d, d, |j, k| centred(j, k) + if j == k { l2 } else { 0.0 });
                let rhs: Vec<f64> = (0..d).map(|j| centred(j, d)).collect();
                let nc = solve_normal_equations(&gram, &rhs)?;
                let shift: f64 = (0..d).map(|j| nc[j] * (xm[j] + mean(j))).sum();
                let nb = ym + mean(d) - shift;
                let delta = nc
                    .iter()
                    .zip(&c)
                    .map(|(a, b)| (a - b).abs())
                    .fold((nb - b).abs(), f64::max);
                c = nc;
                b = nb;
                if delta < 1e-8 {
                    break;
                }
            }
            Ok(())
        })?;
        self.coef_ = c;
        self.intercept_ = b;
        self.scale_ = scale;
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(linear_predict(x, &self.coef_, self.intercept_))
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    estimator_common!(Estimator);
}

/// Linear quantile regression (pinball loss) via IRLS.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct QuantileRegressor {
    pub quantile: f64,
    pub alpha: f64,
    pub max_iter: usize,
    pub coef_: Vec<f64>,
    pub intercept_: f64,
    n_features: Option<usize>,
}
impl QuantileRegressor {
    pub fn new(quantile: f64) -> Self {
        QuantileRegressor {
            quantile,
            alpha: 1e-6,
            max_iter: 200,
            coef_: vec![],
            intercept_: 0.0,
            n_features: None,
        }
    }
}
impl Default for QuantileRegressor {
    fn default() -> Self {
        QuantileRegressor::new(0.5)
    }
}
hyper_params!(QuantileRegressor, "QuantileRegressor"; quantile: f64, alpha: f64, max_iter: usize);
impl Estimator for QuantileRegressor {
    fn name(&self) -> &'static str {
        "QuantileRegressor"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        prepare_regression(x, y)?;
        dsml_core::validation::check_range("quantile", self.quantile, 1e-6, 1.0 - 1e-6)?;
        let (mut c, mut b) = weighted_least_squares(x, y, None, self.alpha.max(1e-10), true)?;
        let scale = dsml_numerical::stats::std_dev(y, 0).max(1e-12);
        for _ in 0..self.max_iter {
            let w: Vec<f64> = linear_predict(x, &c, b)
                .iter()
                .zip(y)
                .map(|(p, t)| {
                    let r = t - p;
                    let tau = if r >= 0.0 {
                        self.quantile
                    } else {
                        1.0 - self.quantile
                    };
                    tau / r.abs().max(1e-6 * scale)
                })
                .collect();
            let (nc, nb) = weighted_least_squares(x, y, Some(&w), self.alpha.max(1e-10), true)?;
            let delta = nc
                .iter()
                .zip(&c)
                .map(|(a, b)| (a - b).abs())
                .fold((nb - b).abs(), f64::max);
            c = nc;
            b = nb;
            if delta < 1e-9 * scale {
                break;
            }
        }
        self.coef_ = c;
        self.intercept_ = b;
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(linear_predict(x, &self.coef_, self.intercept_))
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    estimator_common!(Estimator);
}

// ---------------------------------------------------------------- RANSAC, Theil-Sen
/// RANSAC robust regression around a least-squares base model.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct RansacRegressor {
    pub min_samples: Option<usize>,
    pub residual_threshold: Option<f64>,
    pub max_trials: usize,
    pub random_state: Option<u64>,
    pub inlier_mask_: Vec<bool>,
    model: LinearRegression,
    n_features: Option<usize>,
}
impl Default for RansacRegressor {
    fn default() -> Self {
        RansacRegressor {
            min_samples: None,
            residual_threshold: None,
            max_trials: 100,
            random_state: Some(0),
            inlier_mask_: vec![],
            model: LinearRegression::new(),
            n_features: None,
        }
    }
}
hyper_params!(RansacRegressor, "RANSACRegressor"; min_samples: opt_usize, residual_threshold: opt_f64, max_trials: usize, random_state: opt_u64);
impl Estimator for RansacRegressor {
    fn name(&self) -> &'static str {
        "RANSACRegressor"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        prepare_regression(x, y)?;
        let n = x.nrows();
        let m = self.min_samples.unwrap_or(x.ncols() + 1).min(n);
        let thr = self.residual_threshold.unwrap_or_else(|| {
            let med = dsml_numerical::stats::median(y);
            dsml_numerical::stats::median(&y.iter().map(|v| (v - med).abs()).collect::<Vec<_>>())
                .max(1e-12)
        });
        let mut rng = Rng::from_option(self.random_state);
        let mut best: Option<(usize, f64, Vec<bool>)> = None;
        for _ in 0..self.max_trials {
            let idx = rng.sample_without_replacement(n, m);
            let mut lr = LinearRegression::new();
            if lr
                .fit(
                    &x.select_rows(&idx),
                    &idx.iter().map(|&i| y[i]).collect::<Vec<_>>(),
                )
                .is_err()
            {
                continue;
            }
            let p = lr.predict(x)?;
            let mask: Vec<bool> = p.iter().zip(y).map(|(a, b)| (a - b).abs() <= thr).collect();
            let cnt = mask.iter().filter(|v| **v).count();
            let err: f64 = p
                .iter()
                .zip(y)
                .zip(&mask)
                .filter(|(_, m)| **m)
                .map(|((a, b), _)| (a - b).powi(2))
                .sum();
            if best
                .as_ref()
                .map(|b| cnt > b.0 || (cnt == b.0 && err < b.1))
                .unwrap_or(true)
            {
                best = Some((cnt, err, mask));
            }
        }
        let (_, _, mask) = best.ok_or_else(|| {
            DsmlError::Convergence("RANSAC could not find a valid consensus set".into())
        })?;
        let inl: Vec<usize> = (0..n).filter(|&i| mask[i]).collect();
        self.model.fit(
            &x.select_rows(&inl),
            &inl.iter().map(|&i| y[i]).collect::<Vec<_>>(),
        )?;
        self.inlier_mask_ = mask;
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        self.model.predict(x)
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    estimator_common!(Estimator);
}

/// Theil–Sen estimator: spatial median of least-squares fits on random minimal subsets.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct TheilSenRegressor {
    pub n_subsamples: usize,
    pub random_state: Option<u64>,
    pub coef_: Vec<f64>,
    pub intercept_: f64,
    n_features: Option<usize>,
}
impl Default for TheilSenRegressor {
    fn default() -> Self {
        TheilSenRegressor {
            n_subsamples: 500,
            random_state: Some(0),
            coef_: vec![],
            intercept_: 0.0,
            n_features: None,
        }
    }
}
hyper_params!(TheilSenRegressor, "TheilSenRegressor"; n_subsamples: usize, random_state: opt_u64);
impl Estimator for TheilSenRegressor {
    fn name(&self) -> &'static str {
        "TheilSenRegressor"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        prepare_regression(x, y)?;
        let (n, d) = x.shape();
        let m = (d + 1).min(n);
        let mut rng = Rng::from_option(self.random_state);
        let mut sols: Vec<Vec<f64>> = Vec::new();
        for _ in 0..self.n_subsamples {
            let idx = rng.sample_without_replacement(n, m);
            let a = Matrix::from_fn(
                m,
                d + 1,
                |r, c| if c == 0 { 1.0 } else { x.get(idx[r], c - 1) },
            );
            let b: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
            if let Ok(s) = dsml_numerical::linalg::lstsq(&a, &b) {
                if s.iter().all(|v| v.is_finite()) {
                    sols.push(s);
                }
            }
        }
        if sols.is_empty() {
            return Err(DsmlError::Convergence(
                "Theil-Sen: no valid subset solutions".into(),
            ));
        }
        // spatial median (Weiszfeld)
        let mut med: Vec<f64> = (0..=d)
            .map(|j| dsml_numerical::stats::median(&sols.iter().map(|s| s[j]).collect::<Vec<_>>()))
            .collect();
        for _ in 0..300 {
            let mut num = vec![0.0; d + 1];
            let mut den = 0.0;
            for s in &sols {
                let dist = dsml_core::matrix::euclidean(s, &med).max(1e-12);
                for j in 0..=d {
                    num[j] += s[j] / dist;
                }
                den += 1.0 / dist;
            }
            let new: Vec<f64> = num.iter().map(|v| v / den).collect();
            let ch = dsml_core::matrix::euclidean(&new, &med);
            med = new;
            if ch < 1e-10 {
                break;
            }
        }
        self.intercept_ = med[0];
        self.coef_ = med[1..].to_vec();
        self.n_features = Some(d);
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(linear_predict(x, &self.coef_, self.intercept_))
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    estimator_common!(Estimator);
}

// ---------------------------------------------------------------- GLMs
/// Generalised linear model with log link: Poisson, Gamma or Tweedie(power) family.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct GlmRegressor {
    /// Tweedie power: 1 = Poisson, 2 = Gamma, (1,2) = compound Poisson–Gamma.
    pub power: f64,
    pub alpha: f64,
    pub max_iter: usize,
    pub coef_: Vec<f64>,
    pub intercept_: f64,
    n_features: Option<usize>,
}
impl GlmRegressor {
    pub fn tweedie(power: f64, alpha: f64) -> Self {
        GlmRegressor {
            power,
            alpha,
            max_iter: 300,
            coef_: vec![],
            intercept_: 0.0,
            n_features: None,
        }
    }
}
#[allow(non_snake_case)]
pub fn PoissonRegressor(alpha: f64) -> GlmRegressor {
    GlmRegressor::tweedie(1.0, alpha)
}
#[allow(non_snake_case)]
pub fn GammaRegressor(alpha: f64) -> GlmRegressor {
    GlmRegressor::tweedie(2.0, alpha)
}
hyper_params!(GlmRegressor, "TweedieRegressor"; power: f64, alpha: f64, max_iter: usize);
impl Estimator for GlmRegressor {
    fn name(&self) -> &'static str {
        match self.power {
            1.0 => "PoissonRegressor",
            2.0 => "GammaRegressor",
            _ => "TweedieRegressor",
        }
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        prepare_regression(x, y)?;
        if y.iter().any(|v| *v < 0.0) || (self.power >= 2.0 && y.iter().any(|v| *v <= 0.0)) {
            return Err(DsmlError::invalid(format!(
                "{} requires {} targets",
                self.name(),
                if self.power >= 2.0 {
                    "positive"
                } else {
                    "non-negative"
                }
            )));
        }
        let (n, d) = x.shape();
        let p = self.power;
        let alpha = self.alpha;
        let ymean = (y.iter().sum::<f64>() / n as f64).max(1e-12);
        // rows in fixed blocks, summed in block order: parallel but deterministic
        const BLOCK: usize = 16_384;
        let threads = dsml_core::parallel::default_threads();
        let obj = |w: &[f64]| -> (f64, Vec<f64>) {
            let parts = dsml_core::parallel::par_range(n.div_ceil(BLOCK), threads, |b| {
                tweedie_block(x, y, p, w, b * BLOCK..((b + 1) * BLOCK).min(n))
            });
            let mut loss = 0.0;
            let mut g = vec![0.0; d + 1];
            for (l, pg) in &parts {
                loss += l;
                g.iter_mut().zip(pg).for_each(|(a, b)| *a += b);
            }
            loss /= n as f64;
            g.iter_mut().for_each(|v| *v /= n as f64);
            for j in 0..d {
                loss += 0.5 * alpha * w[j] * w[j];
                g[j] += alpha * w[j];
            }
            (loss, g)
        };
        let mut w0 = vec![0.0; d + 1];
        w0[d] = ymean.ln();
        let r = lbfgs(obj, &w0, 10, 1e-9, self.max_iter);
        self.coef_ = r.x[..d].to_vec();
        self.intercept_ = r.x[d];
        self.n_features = Some(d);
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(linear_predict(x, &self.coef_, self.intercept_)
            .into_iter()
            .map(|e| e.clamp(-50.0, 50.0).exp())
            .collect())
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    estimator_common!(Estimator);
}

/// Unnormalised Tweedie loss and gradient (log link) over a block of rows:
/// `(Σ loss, [Σ dl·x, Σ dl])`.
fn tweedie_block(
    x: &Matrix,
    y: &[f64],
    p: f64,
    w: &[f64],
    rows: std::ops::Range<usize>,
) -> (f64, Vec<f64>) {
    let d = x.ncols();
    let mut loss = 0.0;
    let mut g = vec![0.0; d + 1];
    for i in rows {
        let eta = dot(&w[..d], x.row(i)) + w[d];
        let mu = eta.clamp(-50.0, 50.0).exp();
        // Tweedie unit deviance gradient wrt eta (log link): (mu − y)·mu^(1−p)
        let (l, dl) = if p == 1.0 {
            (mu - y[i] * eta, mu - y[i])
        } else if p == 2.0 {
            (y[i] / mu + eta, 1.0 - y[i] / mu)
        } else {
            let a = mu.powf(2.0 - p) / (2.0 - p);
            let b = y[i] * mu.powf(1.0 - p) / (1.0 - p);
            (a - b, mu.powf(2.0 - p) - y[i] * mu.powf(1.0 - p))
        };
        loss += l;
        for (gj, xj) in g[..d].iter_mut().zip(x.row(i)) {
            *gj += dl * xj;
        }
        g[d] += dl;
    }
    (loss, g)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::params;

    fn data() -> (Matrix, Vec<f64>) {
        let mut rng = Rng::new(0);
        let x = Matrix::from_fn(200, 3, |_, _| rng.normal());
        let y = x
            .rows_iter()
            .map(|r| 2.0 * r[0] - 3.0 * r[1] + 0.5 + 0.01 * rng.normal())
            .collect();
        (x, y)
    }

    #[test]
    fn linear_family_recovers_coefficients() {
        let (x, y) = data();
        let mut lr = LinearRegression::new();
        lr.fit(&x, &y).unwrap();
        assert!(
            (lr.coef_[0] - 2.0).abs() < 0.01
                && (lr.coef_[1] + 3.0).abs() < 0.01
                && lr.coef_[2].abs() < 0.01
        );
        assert!((lr.intercept_ - 0.5).abs() < 0.01);
        assert!(lr.score(&x, &y).unwrap() > 0.999);
        let mut r = Ridge::new(1.0);
        r.fit(&x, &y).unwrap();
        assert!(r.coef_[0] < lr.coef_[0] && r.coef_[0] > 1.9);
        let mut l = Lasso(0.1);
        l.fit(&x, &y).unwrap();
        assert_eq!(l.coef_[2], 0.0, "lasso should zero the irrelevant feature");
        assert!((l.coef_[0] - 1.9).abs() < 0.02);
        let mut e = ElasticNet::new(0.1, 0.5);
        e.set_params(&params! { "max_iter" => 500usize }).unwrap();
        e.fit(&x, &y).unwrap();
        assert!(e.score(&x, &y).unwrap() > 0.98);
        let mut b = BayesianRidge::new();
        b.fit(&x, &y).unwrap();
        let (_, s) = b.predict_with_std(&x).unwrap();
        assert!(s[0] > 0.0 && s[0] < 0.1);
        assert!(Ridge::new(1.0).set_param("nope", 1.0.into()).is_err());
    }

    #[test]
    fn robust_regressors_resist_outliers() {
        let (x, mut y) = data();
        for i in 0..20 {
            y[i] += 100.0;
        }
        let mut h = HuberRegressor::default();
        h.fit(&x, &y).unwrap();
        assert!((h.coef_[0] - 2.0).abs() < 0.1, "{:?}", h.coef_);
        let mut r = RansacRegressor::default();
        r.fit(&x, &y).unwrap();
        assert!((r.model.coef_[0] - 2.0).abs() < 0.05);
        let mut t = TheilSenRegressor::default();
        t.fit(&x, &y).unwrap();
        assert!((t.coef_[0] - 2.0).abs() < 0.3, "{:?}", t.coef_);
        let mut q = QuantileRegressor::new(0.5);
        q.fit(&x, &y).unwrap();
        assert!((q.coef_[0] - 2.0).abs() < 0.1, "{:?}", q.coef_);
    }

    #[test]
    fn logistic_and_sgd() {
        let mut rng = Rng::new(1);
        let x = Matrix::from_fn(300, 2, |_, _| rng.normal());
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| if r[0] + r[1] > 0.0 { 1.0 } else { 0.0 })
            .collect();
        let mut lr = LogisticRegression::new();
        lr.fit(&x, &y).unwrap();
        assert!(lr.score(&x, &y).unwrap() > 0.97);
        let p = lr.predict_proba(&x).unwrap();
        assert!((p.row(0).iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let y3: Vec<f64> = x
            .rows_iter()
            .map(|r| {
                if r[0] > 0.5 {
                    2.0
                } else if r[0] < -0.5 {
                    0.0
                } else {
                    1.0
                }
            })
            .collect();
        let mut m = LogisticRegression::new().with_c(100.0);
        m.fit(&x, &y3).unwrap();
        assert!(m.score(&x, &y3).unwrap() > 0.95);
        let mut s = SgdModel::classifier("hinge");
        s.fit(&x, &y).unwrap();
        assert!(s.score(&x, &y).unwrap() > 0.95);
        let mut on = SgdModel::classifier("log_loss");
        for chunk in 0..3 {
            let idx: Vec<usize> = (chunk * 100..(chunk + 1) * 100).collect();
            for _ in 0..5 {
                on.partial_fit(
                    &x.select_rows(&idx),
                    &idx.iter().map(|&i| y[i]).collect::<Vec<_>>(),
                )
                .unwrap();
            }
        }
        assert!(on.score(&x, &y).unwrap() > 0.93);
        assert!(on.predict_proba(&x).is_ok());
    }

    #[test]
    fn glm_poisson() {
        let mut rng = Rng::new(4);
        let x = Matrix::from_fn(500, 1, |_, _| rng.uniform(0.0, 2.0));
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| (0.5 + 0.8 * r[0]).exp().round())
            .collect();
        let mut g = PoissonRegressor(0.0);
        g.fit(&x, &y).unwrap();
        assert!((g.coef_[0] - 0.8).abs() < 0.1, "{:?}", g.coef_);
        let mut gm = GammaRegressor(0.0);
        gm.fit(&x, &y.iter().map(|v| v + 1.0).collect::<Vec<_>>())
            .unwrap();
        assert!(gm.predict(&x).unwrap().iter().all(|v| *v > 0.0));
    }
}
