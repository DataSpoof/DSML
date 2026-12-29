//! Naive Bayes: Gaussian, Multinomial, Complement, Bernoulli and Categorical.
//! All support `partial_fit` (online updates of sufficient statistics).

use crate::common::*;
use dsml_core::{DsmlError, Estimator, Matrix, Result};
use dsml_numerical::special::logsumexp;

fn proba_from_joint(jll: Matrix) -> Matrix {
    let mut p = jll;
    for r in 0..p.nrows() {
        let lse = logsumexp(p.row(r));
        p.row_mut(r).iter_mut().for_each(|v| *v = (*v - lse).exp());
    }
    p
}

/// Gaussian naive Bayes with running (Welford-style) mean / variance updates.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct GaussianNB {
    pub var_smoothing: f64,
    pub theta_: Matrix,
    pub var_: Matrix,
    pub class_count_: Vec<f64>,
    classes: Vec<f64>,
    epsilon: f64,
    n_features: Option<usize>,
}
impl Default for GaussianNB {
    fn default() -> Self {
        GaussianNB {
            var_smoothing: 1e-9,
            theta_: Matrix::zeros(0, 0),
            var_: Matrix::zeros(0, 0),
            class_count_: vec![],
            classes: vec![],
            epsilon: 0.0,
            n_features: None,
        }
    }
}
hyper_params!(GaussianNB, "GaussianNB"; var_smoothing: f64);
impl GaussianNB {
    fn update(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let d = x.ncols();
        let max_var = (0..d)
            .map(|j| dsml_numerical::stats::variance(&x.col(j), 0))
            .fold(0.0, f64::max);
        self.epsilon = self.epsilon.max(self.var_smoothing * max_var);
        for (ci, c) in self.classes.clone().iter().enumerate() {
            let idx: Vec<usize> = (0..y.len()).filter(|&i| y[i] == *c).collect();
            if idx.is_empty() {
                continue;
            }
            let nb = idx.len() as f64;
            let na = self.class_count_[ci];
            for j in 0..d {
                let vals: Vec<f64> = idx.iter().map(|&i| x.get(i, j)).collect();
                let mb = vals.iter().sum::<f64>() / nb;
                let vb = vals.iter().map(|v| (v - mb).powi(2)).sum::<f64>() / nb;
                let ma = self.theta_.get(ci, j);
                // stored var_ excludes epsilon
                let va = self.var_.get(ci, j);
                let n = na + nb;
                let m = (na * ma + nb * mb) / n;
                let ssd = na * va + nb * vb + na * nb / n * (ma - mb).powi(2);
                self.theta_.set(ci, j, m);
                self.var_.set(ci, j, ssd / n);
            }
            self.class_count_[ci] += nb;
        }
        Ok(())
    }
    fn jll(&self, x: &Matrix) -> Matrix {
        let total: f64 = self.class_count_.iter().sum();
        let prior = |c: usize| (self.class_count_[c] / total).max(1e-300).ln();
        // mean, 2 × variance and log normaliser of a feature in a class
        let feature = |c: usize, j: usize| {
            let var = self.var_.get(c, j) + self.epsilon;
            let norm = -0.5 * (2.0 * std::f64::consts::PI * var).ln();
            [self.theta_.get(c, j), 2.0 * var, norm]
        };
        let add = |sum: f64, v: f64, [mean, var2, norm]: [f64; 3]| {
            sum + (norm - (v - mean).powi(2) / var2)
        };
        let (k, d) = (self.classes.len(), x.ncols());
        if x.nrows() < 4 {
            // too few rows for a table to pay off
            return Matrix::from_fn(x.nrows(), k, |r, c| {
                let row = x.row(r).iter().enumerate();
                row.fold(prior(c), |s, (j, v)| add(s, *v, feature(c, j)))
            });
        }
        let table: Vec<(f64, Vec<[f64; 3]>)> = (0..k)
            .map(|c| (prior(c), (0..d).map(|j| feature(c, j)).collect()))
            .collect();
        Matrix::from_row_fn(x.nrows(), k, |r, out| {
            for (o, (prior, features)) in out.iter_mut().zip(&table) {
                let row = x.row(r).iter().zip(features);
                *o = row.fold(*prior, |s, (v, f)| add(s, *v, *f));
            }
        })
    }
}
impl Estimator for GaussianNB {
    fn name(&self) -> &'static str {
        "GaussianNB"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let (classes, _) = prepare_classification(x, y)?;
        let k = classes.len();
        self.classes = classes;
        self.theta_ = Matrix::zeros(k, x.ncols());
        self.var_ = Matrix::zeros(k, x.ncols());
        self.class_count_ = vec![0.0; k];
        self.epsilon = 0.0;
        self.n_features = Some(x.ncols());
        self.update(x, y)
    }
    fn partial_fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        if self.n_features.is_none() {
            return self.fit(x, y);
        }
        dsml_core::validation::check_xy(x, y)?;
        check_fitted_predict(x, self.n_features, self.name())?;
        if let Some(v) = y.iter().find(|v| !self.classes.contains(v)) {
            return Err(DsmlError::invalid(format!("partial_fit: unseen class {v}")));
        }
        self.update(x, y)
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(proba_to_labels(&self.jll(x), &self.classes))
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(proba_from_joint(self.jll(x)))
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

/// Discrete naive Bayes family over count / binary / categorical features.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct DiscreteNB {
    /// "multinomial", "complement", "bernoulli" or "categorical".
    pub kind: String,
    pub alpha: f64,
    pub binarize: Option<f64>,
    pub fit_prior: bool,
    counts: Matrix,
    class_count: Vec<f64>,
    /// categorical: per feature, per class, per category count
    cat_counts: Vec<Matrix>,
    classes: Vec<f64>,
    n_features: Option<usize>,
}
impl DiscreteNB {
    pub fn new(kind: &str) -> Self {
        DiscreteNB {
            kind: kind.into(),
            alpha: 1.0,
            binarize: if kind == "bernoulli" { Some(0.0) } else { None },
            fit_prior: true,
            counts: Matrix::zeros(0, 0),
            class_count: vec![],
            cat_counts: vec![],
            classes: vec![],
            n_features: None,
        }
    }
    fn prep(&self, x: &Matrix) -> Result<Matrix> {
        if matches!(self.kind.as_str(), "multinomial" | "complement")
            && x.as_slice().iter().any(|v| *v < 0.0)
        {
            return Err(DsmlError::invalid(format!(
                "{}NB requires non-negative feature values (counts / tf-idf)",
                self.kind
            )));
        }
        if self.kind == "categorical" && x.as_slice().iter().any(|v| *v < 0.0 || v.fract() != 0.0) {
            return Err(DsmlError::invalid(
                "CategoricalNB requires non-negative integer category codes (use OrdinalEncoder)",
            ));
        }
        Ok(match (self.kind.as_str(), self.binarize) {
            ("bernoulli", Some(t)) => x.map(|v| if v > t { 1.0 } else { 0.0 }),
            _ => x.clone(),
        })
    }
    fn update(&mut self, x: &Matrix, enc: &[usize]) {
        let d = x.ncols();
        for (i, &c) in enc.iter().enumerate() {
            self.class_count[c] += 1.0;
            for j in 0..d {
                let v = x.get(i, j);
                self.counts.set(c, j, self.counts.get(c, j) + v);
                if self.kind == "categorical" {
                    let cat = v as usize;
                    let m = &mut self.cat_counts[j];
                    if cat >= m.ncols() {
                        let mut grown = Matrix::zeros(m.nrows(), cat + 1);
                        for r in 0..m.nrows() {
                            grown.row_mut(r)[..m.ncols()].copy_from_slice(m.row(r));
                        }
                        *m = grown;
                    }
                    m.set(c, cat, m.get(c, cat) + 1.0);
                }
            }
        }
    }
    fn jll(&self, x: &Matrix) -> Matrix {
        let k = self.classes.len();
        let d = x.ncols();
        let total: f64 = self.class_count.iter().sum();
        let prior: Vec<f64> = (0..k)
            .map(|c| {
                if self.fit_prior {
                    (self.class_count[c] / total).ln()
                } else {
                    -(k as f64).ln()
                }
            })
            .collect();
        let a = self.alpha;
        match self.kind.as_str() {
            "bernoulli" => {
                let logp: Vec<Vec<(f64, f64)>> = (0..k)
                    .map(|c| {
                        (0..d)
                            .map(|j| {
                                let p =
                                    (self.counts.get(c, j) + a) / (self.class_count[c] + 2.0 * a);
                                (p.ln(), (1.0 - p).ln())
                            })
                            .collect()
                    })
                    .collect();
                Matrix::from_fn(x.nrows(), k, |r, c| {
                    prior[c]
                        + x.row(r)
                            .iter()
                            .zip(&logp[c])
                            .map(|(v, (lp, lq))| if *v > 0.0 { lp } else { lq })
                            .sum::<f64>()
                })
            }
            "categorical" => Matrix::from_fn(x.nrows(), k, |r, c| {
                prior[c]
                    + x.row(r)
                        .iter()
                        .enumerate()
                        .map(|(j, v)| {
                            let m = &self.cat_counts[j];
                            let n_cat = m.ncols() as f64;
                            let cat = *v as usize;
                            let cnt = if cat < m.ncols() { m.get(c, cat) } else { 0.0 };
                            ((cnt + a) / (self.class_count[c] + a * n_cat)).ln()
                        })
                        .sum::<f64>()
            }),
            "complement" => {
                let total_f: Vec<f64> = (0..d)
                    .map(|j| (0..k).map(|c| self.counts.get(c, j)).sum())
                    .collect();
                let w: Vec<Vec<f64>> = (0..k)
                    .map(|c| {
                        let comp: Vec<f64> = (0..d)
                            .map(|j| total_f[j] - self.counts.get(c, j) + a)
                            .collect();
                        let s: f64 = comp.iter().sum();
                        // no weight normalisation, as with scikit-learn's default `norm=False`:
                        // dividing by the sum over all features flattens every probability to 1/k
                        comp.iter().map(|v| (v / s).ln()).collect()
                    })
                    .collect();
                Matrix::from_fn(x.nrows(), k, |r, c| -dot(x.row(r), &w[c]))
            }
            _ => {
                let logp: Vec<Vec<f64>> = (0..k)
                    .map(|c| {
                        let s: f64 = self.counts.row(c).iter().sum::<f64>() + a * d as f64;
                        (0..d)
                            .map(|j| ((self.counts.get(c, j) + a) / s).ln())
                            .collect()
                    })
                    .collect();
                Matrix::from_fn(x.nrows(), k, |r, c| prior[c] + dot(x.row(r), &logp[c]))
            }
        }
    }
}
hyper_params!(DiscreteNB, "NaiveBayes"; kind: string, alpha: f64, binarize: opt_f64, fit_prior: bool);
impl Estimator for DiscreteNB {
    fn name(&self) -> &'static str {
        match self.kind.as_str() {
            "complement" => "ComplementNB",
            "bernoulli" => "BernoulliNB",
            "categorical" => "CategoricalNB",
            _ => "MultinomialNB",
        }
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let (classes, enc) = prepare_classification(x, y)?;
        let xp = self.prep(x)?;
        let k = classes.len();
        self.counts = Matrix::zeros(k, x.ncols());
        self.class_count = vec![0.0; k];
        self.cat_counts = vec![Matrix::zeros(k, 0); x.ncols()];
        self.classes = classes;
        self.update(&xp, &enc);
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn partial_fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        if self.n_features.is_none() {
            return self.fit(x, y);
        }
        check_fitted_predict(x, self.n_features, self.name())?;
        let enc = dsml_core::validation::encode_labels(y, &self.classes)?;
        let xp = self.prep(x)?;
        self.update(&xp, &enc);
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(proba_to_labels(&self.jll(&self.prep(x)?), &self.classes))
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(proba_from_joint(self.jll(&self.prep(x)?)))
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

#[allow(non_snake_case)]
pub fn MultinomialNB(alpha: f64) -> DiscreteNB {
    DiscreteNB {
        alpha,
        ..DiscreteNB::new("multinomial")
    }
}
#[allow(non_snake_case)]
pub fn ComplementNB(alpha: f64) -> DiscreteNB {
    DiscreteNB {
        alpha,
        ..DiscreteNB::new("complement")
    }
}
#[allow(non_snake_case)]
pub fn BernoulliNB(alpha: f64) -> DiscreteNB {
    DiscreteNB {
        alpha,
        ..DiscreteNB::new("bernoulli")
    }
}
#[allow(non_snake_case)]
pub fn CategoricalNB(alpha: f64) -> DiscreteNB {
    DiscreteNB {
        alpha,
        ..DiscreteNB::new("categorical")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;
    #[test]
    fn naive_bayes_variants() {
        let mut rng = Rng::new(0);
        let x = Matrix::from_fn(200, 2, |r, _| {
            rng.normal() + if r % 2 == 0 { 3.0 } else { -3.0 }
        });
        let y: Vec<f64> = (0..200).map(|r| (r % 2) as f64).collect();
        let mut g = GaussianNB::default();
        g.fit(&x, &y).unwrap();
        assert!(g.score(&x, &y).unwrap() > 0.98);
        // partial_fit in two halves matches full fit statistics
        let mut gp = GaussianNB::default();
        let a: Vec<usize> = (0..100).collect();
        let b: Vec<usize> = (100..200).collect();
        gp.partial_fit(&x.select_rows(&a), &y[..100]).unwrap();
        gp.partial_fit(&x.select_rows(&b), &y[100..]).unwrap();
        assert!(gp.theta_.approx_eq(&g.theta_, 1e-9) && gp.var_.approx_eq(&g.var_, 1e-9));
        // count data
        let xc = Matrix::from_rows(vec![
            vec![3.0, 0.0, 1.0],
            vec![4.0, 1.0, 0.0],
            vec![0.0, 3.0, 2.0],
            vec![1.0, 4.0, 3.0],
        ])
        .unwrap();
        let yc = vec![0.0, 0.0, 1.0, 1.0];
        for mut m in [
            MultinomialNB(1.0),
            ComplementNB(1.0),
            BernoulliNB(1.0),
            CategoricalNB(1.0),
        ] {
            if m.kind == "bernoulli" {
                m.binarize = Some(1.5);
            }
            m.fit(&xc, &yc).unwrap();
            assert_eq!(m.predict(&xc).unwrap(), yc, "{}", m.name());
            let p = m.predict_proba(&xc).unwrap();
            assert!((p.row(0).iter().sum::<f64>() - 1.0).abs() < 1e-9);
        }
        assert!(MultinomialNB(1.0).fit(&x, &y).is_err());
    }
    #[test]
    fn complement_nb_probabilities_match_sklearn() {
        let x = Matrix::from_rows(vec![
            vec![2.0, 1.0, 0.0],
            vec![0.0, 1.0, 3.0],
            vec![1.0, 0.0, 0.0],
            vec![0.0, 0.0, 2.0],
        ])
        .unwrap();
        let mut m = ComplementNB(1.0);
        m.fit(&x, &[0.0, 1.0, 0.0, 1.0]).unwrap();
        let q = Matrix::from_rows(vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 2.0]]).unwrap();
        let p = m.predict_proba(&q).unwrap();
        // scikit-learn 1.10: ComplementNB().fit(x, y).predict_proba(q)
        assert!((p.get(0, 0) - 0.837_209_302).abs() < 1e-8);
        assert!((p.get(1, 0) - 0.055_746_730_9).abs() < 1e-8);
    }

    #[test]
    fn gaussian_nb_predicts_single_rows_like_batches() {
        let mut rng = dsml_core::Rng::new(4);
        let x = Matrix::from_fn(60, 5, |_, _| rng.normal());
        let y: Vec<f64> = (0..60).map(|i| (i % 3) as f64).collect();
        let mut m = GaussianNB::default();
        m.fit(&x, &y).unwrap();
        let batch = m.jll(&x);
        for (r, row) in x.rows_iter().enumerate() {
            assert_eq!(m.jll(&Matrix::row_vector(row)).as_slice(), batch.row(r));
        }
    }
}
