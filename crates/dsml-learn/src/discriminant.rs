//! Linear and quadratic discriminant analysis. LDA also works as a supervised
//! dimensionality reducer (`transform`).

use crate::common::*;
use dsml_core::{Estimator, Matrix, Result, Transformer};
use dsml_numerical::linalg;

/// Linear discriminant analysis (shared covariance, optional shrinkage).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct LinearDiscriminantAnalysis {
    pub shrinkage: f64,
    pub n_components: Option<usize>,
    pub priors_: Vec<f64>,
    pub means_: Matrix,
    coef: Matrix,
    intercept: Vec<f64>,
    scalings: Matrix,
    xbar: Vec<f64>,
    classes: Vec<f64>,
    n_features: Option<usize>,
}
impl Default for LinearDiscriminantAnalysis {
    fn default() -> Self {
        LinearDiscriminantAnalysis {
            shrinkage: 0.0,
            n_components: None,
            priors_: vec![],
            means_: Matrix::zeros(0, 0),
            coef: Matrix::zeros(0, 0),
            intercept: vec![],
            scalings: Matrix::zeros(0, 0),
            xbar: vec![],
            classes: vec![],
            n_features: None,
        }
    }
}
hyper_params!(LinearDiscriminantAnalysis, "LinearDiscriminantAnalysis"; shrinkage: f64, n_components: opt_usize);
impl LinearDiscriminantAnalysis {
    fn fit_inner(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let (classes, enc) = prepare_classification(x, y)?;
        let (n, d) = x.shape();
        let k = classes.len();
        let mut means = Matrix::zeros(k, d);
        let mut cnt = vec![0.0; k];
        for i in 0..n {
            cnt[enc[i]] += 1.0;
            for j in 0..d {
                means.set(enc[i], j, means.get(enc[i], j) + x.get(i, j));
            }
        }
        for c in 0..k {
            means.row_mut(c).iter_mut().for_each(|v| *v /= cnt[c]);
        }
        let mut sw = Matrix::zeros(d, d);
        for i in 0..n {
            let diff: Vec<f64> = (0..d).map(|j| x.get(i, j) - means.get(enc[i], j)).collect();
            for a in 0..d {
                for b in 0..d {
                    sw.set(a, b, sw.get(a, b) + diff[a] * diff[b]);
                }
            }
        }
        let mut cov = sw.scale(1.0 / (n - k).max(1) as f64);
        if self.shrinkage > 0.0 {
            let mu = cov.diag().iter().sum::<f64>() / d as f64;
            cov = Matrix::from_fn(d, d, |a, b| {
                (1.0 - self.shrinkage) * cov.get(a, b)
                    + if a == b { self.shrinkage * mu } else { 0.0 }
            });
        }
        for j in 0..d {
            cov.set(j, j, cov.get(j, j) + 1e-10);
        }
        let inv = linalg::pinv(&cov, None)?;
        let priors: Vec<f64> = cnt.iter().map(|c| c / n as f64).collect();
        let coef = means.matmul(&inv)?; // k × d
        let intercept: Vec<f64> = (0..k)
            .map(|c| -0.5 * dot(coef.row(c), means.row(c)) + priors[c].ln())
            .collect();
        // discriminant directions: eig of Sw^-1 Sb
        let xbar = x.col_means();
        let mut sb = Matrix::zeros(d, d);
        for c in 0..k {
            let diff: Vec<f64> = (0..d).map(|j| means.get(c, j) - xbar[j]).collect();
            for a in 0..d {
                for b in 0..d {
                    sb.set(a, b, sb.get(a, b) + cnt[c] * diff[a] * diff[b]);
                }
            }
        }
        // symmetric form: L^-1 Sb L^-T with cov = L L^T
        let l = linalg::cholesky(&cov)?;
        let linv = linalg::inverse(&l)?;
        let m = linv.matmul(&sb)?.matmul(&linv.transpose())?;
        let (_, vecs) = linalg::eigh(&m)?;
        let scal = linv.transpose().matmul(&vecs)?;
        let nc = self.n_components.unwrap_or(k - 1).min(k - 1).min(d).max(1);
        self.scalings = scal.select_cols(&(0..nc).collect::<Vec<_>>());
        self.xbar = xbar;
        self.coef = coef;
        self.intercept = intercept;
        self.priors_ = priors;
        self.means_ = means;
        self.classes = classes;
        self.n_features = Some(d);
        Ok(())
    }
    fn scores(&self, x: &Matrix) -> Result<Matrix> {
        let mut z = x.matmul(&self.coef.transpose())?;
        for r in 0..z.nrows() {
            for (v, b) in z.row_mut(r).iter_mut().zip(&self.intercept) {
                *v += b;
            }
        }
        Ok(z)
    }
}
impl Estimator for LinearDiscriminantAnalysis {
    fn name(&self) -> &'static str {
        "LinearDiscriminantAnalysis"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        self.fit_inner(x, y)
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, "LinearDiscriminantAnalysis")?;
        Ok(proba_to_labels(&self.scores(x)?, &self.classes))
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted_predict(x, self.n_features, "LinearDiscriminantAnalysis")?;
        let mut z = self.scores(x)?;
        softmax_rows(&mut z);
        Ok(z)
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
    estimator_common!(Estimator);
}
impl Transformer for LinearDiscriminantAnalysis {
    fn name(&self) -> &'static str {
        "LinearDiscriminantAnalysis"
    }
    fn fit(&mut self, x: &Matrix, y: Option<&[f64]>) -> Result<()> {
        let y =
            y.ok_or_else(|| dsml_core::DsmlError::invalid("LDA transform needs y during fit"))?;
        self.fit_inner(x, y)
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted_predict(x, self.n_features, "LinearDiscriminantAnalysis")?;
        let xc = Matrix::from_fn(x.nrows(), x.ncols(), |r, c| x.get(r, c) - self.xbar[c]);
        xc.matmul(&self.scalings)
    }
    fn feature_names_out(&self, _input: &[String]) -> Vec<String> {
        (0..self.scalings.ncols())
            .map(|i| format!("lda{i}"))
            .collect()
    }
    estimator_common!(Transformer);
}

/// Quadratic discriminant analysis (per-class covariance with regularisation).
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct QuadraticDiscriminantAnalysis {
    pub reg_param: f64,
    means: Matrix,
    inv_covs: Vec<Matrix>,
    log_dets: Vec<f64>,
    priors: Vec<f64>,
    classes: Vec<f64>,
    n_features: Option<usize>,
}
hyper_params!(QuadraticDiscriminantAnalysis, "QuadraticDiscriminantAnalysis"; reg_param: f64);
impl QuadraticDiscriminantAnalysis {
    fn jll(&self, x: &Matrix) -> Matrix {
        let d = x.ncols();
        Matrix::from_fn(x.nrows(), self.classes.len(), |r, c| {
            let diff: Vec<f64> = (0..d).map(|j| x.get(r, j) - self.means.get(c, j)).collect();
            let q = dot(&diff, &self.inv_covs[c].matvec(&diff).expect("shape"));
            -0.5 * q - 0.5 * self.log_dets[c] + self.priors[c].ln()
        })
    }
}
impl Estimator for QuadraticDiscriminantAnalysis {
    fn name(&self) -> &'static str {
        "QuadraticDiscriminantAnalysis"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let (classes, enc) = prepare_classification(x, y)?;
        let (n, d) = x.shape();
        let k = classes.len();
        self.means = Matrix::zeros(k, d);
        self.inv_covs.clear();
        self.log_dets.clear();
        self.priors.clear();
        for c in 0..k {
            let idx: Vec<usize> = (0..n).filter(|&i| enc[i] == c).collect();
            let xs = x.select_rows(&idx);
            let m = xs.col_means();
            self.means.row_mut(c).copy_from_slice(&m);
            let mut cov = if idx.len() > 1 {
                dsml_numerical::stats::covariance_matrix(&xs)?
            } else {
                Matrix::identity(d)
            };
            for a in 0..d {
                for b in 0..d {
                    let v = (1.0 - self.reg_param) * cov.get(a, b)
                        + if a == b { self.reg_param + 1e-9 } else { 0.0 };
                    cov.set(a, b, v);
                }
            }
            let (vals, _) = linalg::eigh(&cov)?;
            self.log_dets
                .push(vals.iter().map(|v| v.max(1e-300).ln()).sum());
            self.inv_covs.push(linalg::pinv(&cov, None)?);
            self.priors.push(idx.len() as f64 / n as f64);
        }
        self.classes = classes;
        self.n_features = Some(d);
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(proba_to_labels(&self.jll(x), &self.classes))
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted_predict(x, self.n_features, self.name())?;
        let mut z = self.jll(x);
        softmax_rows(&mut z);
        Ok(z)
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
    estimator_common!(Estimator);
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;
    #[test]
    fn lda_qda() {
        let mut rng = Rng::new(0);
        let x = Matrix::from_fn(300, 3, |r, c| {
            rng.normal() + if c == 0 { (r % 3) as f64 * 3.0 } else { 0.0 }
        });
        let y: Vec<f64> = (0..300).map(|r| (r % 3) as f64).collect();
        let mut lda = LinearDiscriminantAnalysis::default();
        Estimator::fit(&mut lda, &x, &y).unwrap();
        assert!(lda.score(&x, &y).unwrap() > 0.85);
        let z = Transformer::transform(&lda, &x).unwrap();
        assert_eq!(z.ncols(), 2);
        let mut qda = QuadraticDiscriminantAnalysis::default();
        qda.fit(&x, &y).unwrap();
        assert!(qda.score(&x, &y).unwrap() > 0.85);
        // QDA separates classes that differ only in variance
        let xv = Matrix::from_fn(400, 2, |r, _| {
            rng.normal() * if r % 2 == 0 { 0.3 } else { 3.0 }
        });
        let yv: Vec<f64> = (0..400).map(|r| (r % 2) as f64).collect();
        qda.fit(&xv, &yv).unwrap();
        assert!(qda.score(&xv, &yv).unwrap() > 0.85);
    }
}
