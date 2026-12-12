//! Probability calibration and wrappers: IsotonicRegression (PAV),
//! CalibratedClassifierCV (sigmoid / isotonic, cross-fitted), multiclass
//! meta-estimators OneVsRest / OneVsOne, and MultiOutputRegressor.

use crate::common::{argmax, proba_to_labels};
use crate::model_selection::{CvSplitter, StratifiedKFold};
use dsml_core::{DsmlError, Estimator, Matrix, Result};

// ---------------------------------------------------------------- Isotonic
/// Monotone (non-decreasing or non-increasing) regression via pool-adjacent-violators.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct IsotonicRegression {
    pub increasing: bool,
    pub y_min: Option<f64>,
    pub y_max: Option<f64>,
    pub x_: Vec<f64>,
    pub y_: Vec<f64>,
}
impl Default for IsotonicRegression {
    fn default() -> Self {
        IsotonicRegression {
            increasing: true,
            y_min: None,
            y_max: None,
            x_: vec![],
            y_: vec![],
        }
    }
}
impl IsotonicRegression {
    /// Fit on a 1-D input with optional weights.
    pub fn fit_1d(&mut self, x: &[f64], y: &[f64], w: Option<&[f64]>) -> Result<()> {
        if x.len() != y.len() || x.is_empty() {
            return Err(DsmlError::shape("IsotonicRegression", x.len(), y.len()));
        }
        let mut idx: Vec<usize> = (0..x.len()).collect();
        idx.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).expect("finite"));
        let sign = if self.increasing { 1.0 } else { -1.0 };
        // blocks: (sum_wy, sum_w, x_lo, x_hi)
        let mut blocks: Vec<(f64, f64, f64, f64)> = vec![];
        for &i in &idx {
            let wi = w.map(|w| w[i]).unwrap_or(1.0);
            blocks.push((sign * y[i] * wi, wi, x[i], x[i]));
            while blocks.len() > 1 {
                let l = blocks.len();
                let (a, b) = (blocks[l - 2], blocks[l - 1]);
                if a.0 / a.1 >= b.0 / b.1 {
                    blocks.pop();
                    blocks[l - 2] = (a.0 + b.0, a.1 + b.1, a.2, b.3);
                } else {
                    break;
                }
            }
        }
        self.x_.clear();
        self.y_.clear();
        for (s, w, lo, hi) in blocks {
            let mut v = sign * s / w;
            if let Some(m) = self.y_min {
                v = v.max(m);
            }
            if let Some(m) = self.y_max {
                v = v.min(m);
            }
            self.x_.push(lo);
            self.y_.push(v);
            if hi > lo {
                self.x_.push(hi);
                self.y_.push(v);
            }
        }
        Ok(())
    }
    /// Piecewise-linear interpolation (clipped at the ends).
    pub fn predict_1d(&self, x: &[f64]) -> Vec<f64> {
        x.iter()
            .map(|&v| {
                let n = self.x_.len();
                if n == 0 {
                    return f64::NAN;
                }
                if v <= self.x_[0] {
                    return self.y_[0];
                }
                if v >= self.x_[n - 1] {
                    return self.y_[n - 1];
                }
                let i = self.x_.partition_point(|a| *a <= v);
                let (x0, x1, y0, y1) = (self.x_[i - 1], self.x_[i], self.y_[i - 1], self.y_[i]);
                if x1 > x0 {
                    y0 + (y1 - y0) * (v - x0) / (x1 - x0)
                } else {
                    y1
                }
            })
            .collect()
    }
}
impl Estimator for IsotonicRegression {
    fn name(&self) -> &'static str {
        "IsotonicRegression"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        dsml_core::validation::check_xy(x, y)?;
        if x.ncols() != 1 {
            return Err(DsmlError::invalid(
                "IsotonicRegression expects a single feature",
            ));
        }
        self.fit_1d(&x.col(0), y, None)
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        Ok(self.predict_1d(&x.col(0)))
    }
    fn box_clone(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }
    dsml_core::state_methods!();
}

// ---------------------------------------------------------------- Platt
/// Platt sigmoid fit: P(y=1|f) = 1 / (1 + exp(a f + b)). Returns (a, b).
pub fn sigmoid_calibration(f: &[f64], y: &[bool]) -> (f64, f64) {
    let n1 = y.iter().filter(|v| **v).count() as f64;
    let n0 = y.len() as f64 - n1;
    let (hi, lo) = ((n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0));
    let t: Vec<f64> = y.iter().map(|v| if *v { hi } else { lo }).collect();
    let obj = |p: &[f64]| -> (f64, Vec<f64>) {
        let (a, b) = (p[0], p[1]);
        let mut l = 0.0;
        let mut g = vec![0.0; 2];
        for (fi, ti) in f.iter().zip(&t) {
            let z = a * fi + b;
            // log(1+e^z) - (1-t) z  is the NLL of p = 1/(1+e^z)
            let lz = if z > 0.0 {
                z + (-z).exp().ln_1p()
            } else {
                z.exp().ln_1p()
            };
            l += lz - (1.0 - ti) * z;
            let s = 1.0 / (1.0 + (-z).exp());
            let d = s - (1.0 - ti);
            g[0] += d * fi;
            g[1] += d;
        }
        (l, g)
    };
    let r = dsml_numerical::optimize::lbfgs(
        obj,
        &[0.0, (n0 + 1.0).ln() - (n1 + 1.0).ln()],
        10,
        1e-10,
        500,
    );
    (r.x[0], r.x[1])
}

/// Cross-fitted probability calibration of any classifier.
#[derive(Clone, dsml_derive::State)]
pub struct CalibratedClassifierCV {
    pub estimator: Box<dyn Estimator>,
    /// "sigmoid" or "isotonic".
    pub method: String,
    pub cv: usize,
    /// (fitted base model, per-class calibrators)
    calibrated: Vec<(Box<dyn Estimator>, Vec<Calib>)>,
    classes_: Vec<f64>,
}
#[derive(Clone, Debug, dsml_derive::State)]
enum Calib {
    Sigmoid(f64, f64),
    Iso(IsotonicRegression),
}
impl Calib {
    fn apply(&self, f: f64) -> f64 {
        match self {
            Calib::Sigmoid(a, b) => 1.0 / (1.0 + (a * f + b).exp()),
            Calib::Iso(i) => i.predict_1d(&[f])[0],
        }
    }
}
impl CalibratedClassifierCV {
    pub fn new(estimator: Box<dyn Estimator>, method: &str, cv: usize) -> Self {
        CalibratedClassifierCV {
            estimator,
            method: method.into(),
            cv,
            calibrated: vec![],
            classes_: vec![],
        }
    }
    /// Per-class scores used for calibration: probabilities if available, else decision function.
    fn scores(m: &dyn Estimator, x: &Matrix, k: usize) -> Result<Matrix> {
        match m.predict_proba(x) {
            Ok(p) => Ok(p),
            Err(_) => {
                let d = m.decision_function(x)?;
                if k == 2 {
                    Ok(Matrix::from_fn(x.nrows(), 2, |r, c| {
                        if c == 1 {
                            d[r]
                        } else {
                            -d[r]
                        }
                    }))
                } else {
                    Err(DsmlError::unsupported(
                        "multiclass calibration needs predict_proba",
                    ))
                }
            }
        }
    }
}
impl Estimator for CalibratedClassifierCV {
    fn name(&self) -> &'static str {
        "CalibratedClassifierCV"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        dsml_core::validation::check_xy(x, y)?;
        self.classes_ = dsml_core::validation::check_classification_targets(y)?;
        let k = self.classes_.len();
        let folds = StratifiedKFold::new(self.cv.max(2)).split(x.nrows(), Some(y), None)?;
        self.calibrated.clear();
        for (tr, te) in folds {
            let mut m = self.estimator.box_clone();
            m.fit(
                &x.select_rows(&tr),
                &tr.iter().map(|&i| y[i]).collect::<Vec<_>>(),
            )?;
            if m.classes().len() != k {
                return Err(DsmlError::invalid(
                    "a CV fold is missing a class; reduce cv",
                ));
            }
            let s = Self::scores(m.as_ref(), &x.select_rows(&te), k)?;
            let yte: Vec<f64> = te.iter().map(|&i| y[i]).collect();
            let classes_to_fit: Vec<usize> = if k == 2 { vec![1] } else { (0..k).collect() };
            let mut cals = vec![];
            for c in classes_to_fit {
                let f = s.col(c);
                let t: Vec<bool> = yte.iter().map(|v| *v == self.classes_[c]).collect();
                cals.push(if self.method == "isotonic" {
                    let mut iso = IsotonicRegression {
                        y_min: Some(0.0),
                        y_max: Some(1.0),
                        ..Default::default()
                    };
                    iso.fit_1d(
                        &f,
                        &t.iter()
                            .map(|b| f64::from(u8::from(*b)))
                            .collect::<Vec<_>>(),
                        None,
                    )?;
                    Calib::Iso(iso)
                } else {
                    let (a, b) = sigmoid_calibration(&f, &t);
                    Calib::Sigmoid(a, b)
                });
            }
            self.calibrated.push((m, cals));
        }
        Ok(())
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        if self.calibrated.is_empty() {
            return Err(DsmlError::not_fitted("CalibratedClassifierCV"));
        }
        let k = self.classes_.len();
        let mut acc = Matrix::zeros(x.nrows(), k);
        for (m, cals) in &self.calibrated {
            let s = Self::scores(m.as_ref(), x, k)?;
            for r in 0..x.nrows() {
                if k == 2 {
                    let p = cals[0].apply(s.get(r, 1)).clamp(0.0, 1.0);
                    acc.set(r, 0, acc.get(r, 0) + 1.0 - p);
                    acc.set(r, 1, acc.get(r, 1) + p);
                } else {
                    let ps: Vec<f64> = (0..k)
                        .map(|c| cals[c].apply(s.get(r, c)).max(0.0))
                        .collect();
                    let z: f64 = ps.iter().sum::<f64>();
                    for c in 0..k {
                        acc.set(
                            r,
                            c,
                            acc.get(r, c) + if z > 0.0 { ps[c] / z } else { 1.0 / k as f64 },
                        );
                    }
                }
            }
        }
        Ok(acc.scale(1.0 / self.calibrated.len() as f64))
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        Ok(proba_to_labels(&self.predict_proba(x)?, &self.classes_))
    }
    fn classes(&self) -> &[f64] {
        &self.classes_
    }
    fn is_classifier(&self) -> bool {
        true
    }
    fn box_clone(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }
    dsml_core::state_methods!();
}

// ---------------------------------------------------------------- multiclass
/// One-vs-rest: one binary classifier per class.
#[derive(Clone, dsml_derive::State)]
pub struct OneVsRestClassifier {
    pub estimator: Box<dyn Estimator>,
    models: Vec<Box<dyn Estimator>>,
    classes_: Vec<f64>,
}
impl OneVsRestClassifier {
    pub fn new(estimator: Box<dyn Estimator>) -> Self {
        OneVsRestClassifier {
            estimator,
            models: vec![],
            classes_: vec![],
        }
    }
    fn score_pos(m: &dyn Estimator, x: &Matrix) -> Result<Vec<f64>> {
        match m.predict_proba(x) {
            Ok(p) => {
                let pos = m
                    .classes()
                    .iter()
                    .position(|c| *c == 1.0)
                    .unwrap_or(p.ncols() - 1);
                Ok(p.col(pos))
            }
            Err(_) => m.decision_function(x),
        }
    }
}
impl Estimator for OneVsRestClassifier {
    fn name(&self) -> &'static str {
        "OneVsRestClassifier"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        self.classes_ = dsml_core::validation::check_classification_targets(y)?;
        self.models = self
            .classes_
            .iter()
            .map(|c| {
                let yb: Vec<f64> = y.iter().map(|v| f64::from(u8::from(v == c))).collect();
                let mut m = self.estimator.box_clone();
                m.fit(x, &yb)?;
                Ok(m)
            })
            .collect::<Result<_>>()?;
        Ok(())
    }
    fn decision_function(&self, x: &Matrix) -> Result<Vec<f64>> {
        Self::score_pos(
            self.models
                .first()
                .ok_or_else(|| DsmlError::not_fitted("OneVsRestClassifier"))?
                .as_ref(),
            x,
        )
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        if self.models.is_empty() {
            return Err(DsmlError::not_fitted("OneVsRestClassifier"));
        }
        let cols: Vec<Vec<f64>> = self
            .models
            .iter()
            .map(|m| Self::score_pos(m.as_ref(), x))
            .collect::<Result<_>>()?;
        let k = cols.len();
        Ok(Matrix::from_fn(x.nrows(), k, |r, c| {
            let mn = (0..k)
                .map(|j| cols[j][r])
                .fold(f64::INFINITY, f64::min)
                .min(0.0);
            let z: f64 = (0..k).map(|j| cols[j][r] - mn).sum();
            if z > 0.0 {
                (cols[c][r] - mn) / z
            } else {
                1.0 / k as f64
            }
        }))
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        let p = self.predict_proba(x)?;
        Ok((0..p.nrows())
            .map(|r| self.classes_[argmax(p.row(r))])
            .collect())
    }
    fn classes(&self) -> &[f64] {
        &self.classes_
    }
    fn is_classifier(&self) -> bool {
        true
    }
    fn box_clone(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }
    dsml_core::state_methods!();
}

/// One-vs-one: one classifier per pair of classes, majority vote.
#[derive(Clone, dsml_derive::State)]
pub struct OneVsOneClassifier {
    pub estimator: Box<dyn Estimator>,
    models: Vec<(usize, usize, Box<dyn Estimator>)>,
    classes_: Vec<f64>,
}
impl OneVsOneClassifier {
    pub fn new(estimator: Box<dyn Estimator>) -> Self {
        OneVsOneClassifier {
            estimator,
            models: vec![],
            classes_: vec![],
        }
    }
}
impl Estimator for OneVsOneClassifier {
    fn name(&self) -> &'static str {
        "OneVsOneClassifier"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        self.classes_ = dsml_core::validation::check_classification_targets(y)?;
        let k = self.classes_.len();
        self.models.clear();
        for a in 0..k {
            for b in a + 1..k {
                let idx: Vec<usize> = (0..y.len())
                    .filter(|&i| y[i] == self.classes_[a] || y[i] == self.classes_[b])
                    .collect();
                let yb: Vec<f64> = idx
                    .iter()
                    .map(|&i| f64::from(u8::from(y[i] == self.classes_[b])))
                    .collect();
                let mut m = self.estimator.box_clone();
                m.fit(&x.select_rows(&idx), &yb)?;
                self.models.push((a, b, m));
            }
        }
        Ok(())
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        let k = self.classes_.len();
        let mut votes = Matrix::zeros(x.nrows(), k);
        for (a, b, m) in &self.models {
            for (r, p) in m.predict(x)?.into_iter().enumerate() {
                let w = if p == 1.0 { *b } else { *a };
                votes.set(r, w, votes.get(r, w) + 1.0);
            }
        }
        let total = self.models.len().max(1) as f64;
        Ok(votes.scale(1.0 / total))
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        let p = self.predict_proba(x)?;
        Ok((0..p.nrows())
            .map(|r| self.classes_[argmax(p.row(r))])
            .collect())
    }
    fn classes(&self) -> &[f64] {
        &self.classes_
    }
    fn is_classifier(&self) -> bool {
        true
    }
    fn box_clone(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }
    dsml_core::state_methods!();
}

/// Fit one regressor per output column (`Y` is a matrix).
#[derive(Clone, dsml_derive::State)]
pub struct MultiOutputRegressor {
    pub estimator: Box<dyn Estimator>,
    pub models: Vec<Box<dyn Estimator>>,
}
impl MultiOutputRegressor {
    pub fn new(estimator: Box<dyn Estimator>) -> Self {
        MultiOutputRegressor {
            estimator,
            models: vec![],
        }
    }
    pub fn fit_multi(&mut self, x: &Matrix, y: &Matrix) -> Result<()> {
        self.models = (0..y.ncols())
            .map(|j| {
                let mut m = self.estimator.box_clone();
                m.fit(x, &y.col(j))?;
                Ok(m)
            })
            .collect::<Result<_>>()?;
        Ok(())
    }
    pub fn predict_multi(&self, x: &Matrix) -> Result<Matrix> {
        let cols: Vec<Vec<f64>> = self
            .models
            .iter()
            .map(|m| m.predict(x))
            .collect::<Result<_>>()?;
        Ok(Matrix::from_fn(x.nrows(), cols.len(), |r, c| cols[c][r]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::{LinearRegression, LogisticRegression};
    use crate::naive_bayes::GaussianNB;
    use dsml_core::Rng;
    use dsml_evaluation::calibration::brier_score;
    #[test]
    fn isotonic_pav() {
        let mut iso = IsotonicRegression::default();
        iso.fit_1d(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1.0, 3.0, 2.0, 4.0, 5.0], None)
            .unwrap();
        let p = iso.predict_1d(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(p, vec![1.0, 2.5, 2.5, 4.0, 5.0]);
        assert!(p.windows(2).all(|w| w[0] <= w[1]));
    }
    #[test]
    fn calibration_and_multiclass() {
        // GaussianNB is over-confident on correlated duplicated features
        let mut rng = Rng::new(0);
        let n = 1500;
        let z: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        let x = Matrix::from_fn(n, 6, |r, _| z[r] + 0.8 * rng.normal());
        let y: Vec<f64> = (0..n)
            .map(|i| f64::from(u8::from(z[i] + 0.5 * rng.normal() > 0.0)))
            .collect();
        let (tr, te): (Vec<usize>, Vec<usize>) = ((0..1000).collect(), (1000..n).collect());
        let (xtr, ytr) = (
            x.select_rows(&tr),
            tr.iter().map(|&i| y[i]).collect::<Vec<_>>(),
        );
        let (xte, yte) = (
            x.select_rows(&te),
            te.iter().map(|&i| y[i]).collect::<Vec<_>>(),
        );
        let mut nb = GaussianNB::default();
        nb.fit(&xtr, &ytr).unwrap();
        let raw = brier_score(&yte, &nb.predict_proba(&xte).unwrap().col(1), 1.0);
        for method in ["sigmoid", "isotonic"] {
            let mut cal = CalibratedClassifierCV::new(Box::new(GaussianNB::default()), method, 3);
            cal.fit(&xtr, &ytr).unwrap();
            let b = brier_score(&yte, &cal.predict_proba(&xte).unwrap().col(1), 1.0);
            assert!(b < raw, "{method}: {b} vs {raw}");
        }
        let (x3, y3) = dsml_data_like(&mut rng);
        let mut ovr = OneVsRestClassifier::new(Box::new(LogisticRegression::default()));
        ovr.fit(&x3, &y3).unwrap();
        assert!(ovr.score(&x3, &y3).unwrap() > 0.9);
        let mut ovo = OneVsOneClassifier::new(Box::new(LogisticRegression::default()));
        ovo.fit(&x3, &y3).unwrap();
        assert!(ovo.score(&x3, &y3).unwrap() > 0.9);
        let ym = Matrix::from_fn(x3.nrows(), 2, |r, c| x3.get(r, 0) * (c + 1) as f64);
        let mut mo = MultiOutputRegressor::new(Box::new(LinearRegression::default()));
        mo.fit_multi(&x3, &ym).unwrap();
        assert!(mo.predict_multi(&x3).unwrap().approx_eq(&ym, 1e-8));
    }
    fn dsml_data_like(rng: &mut Rng) -> (Matrix, Vec<f64>) {
        let centers = [(0.0, 0.0), (5.0, 0.0), (0.0, 5.0)];
        let x = Matrix::from_fn(300, 2, |r, c| {
            let ce = centers[r % 3];
            (if c == 0 { ce.0 } else { ce.1 }) + rng.normal() * 0.7
        });
        (x, (0..300).map(|i| (i % 3) as f64).collect())
    }
}
