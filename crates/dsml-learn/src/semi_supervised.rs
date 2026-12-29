//! Semi-supervised learning. Unlabelled samples carry the label `-1.0`.
//!
//! * `LabelPropagation` — hard clamping (Zhu & Ghahramani 2002)
//! * `LabelSpreading` — soft clamping with α and normalised graph Laplacian (Zhou et al. 2004)
//! * `SelfTrainingClassifier` — iterative pseudo-labelling with any probabilistic classifier

use crate::common::argmax;
use crate::neighbors::NearestNeighbors;
use dsml_core::{DsmlError, Estimator, Matrix, Result};

/// Marker for unlabelled samples.
pub const UNLABELED: f64 = -1.0;

#[derive(Clone, Debug, dsml_derive::State)]
pub struct LabelPropagation {
    /// "rbf" or "knn".
    pub kernel: String,
    pub gamma: f64,
    pub n_neighbors: usize,
    /// Soft clamping factor (0 = LabelPropagation hard clamping).
    pub alpha: f64,
    pub max_iter: usize,
    pub tol: f64,
    x_: Matrix,
    pub label_distributions_: Matrix,
    pub transduction_: Vec<f64>,
    classes_: Vec<f64>,
}
impl LabelPropagation {
    pub fn new() -> Self {
        LabelPropagation {
            kernel: "rbf".into(),
            gamma: 20.0,
            n_neighbors: 7,
            alpha: 0.0,
            max_iter: 1000,
            tol: 1e-3,
            x_: Matrix::zeros(0, 0),
            label_distributions_: Matrix::zeros(0, 0),
            transduction_: vec![],
            classes_: vec![],
        }
    }
}
impl Default for LabelPropagation {
    fn default() -> Self {
        Self::new()
    }
}
/// Label spreading = propagation with soft clamping (α = 0.2 by default).
pub fn label_spreading() -> LabelPropagation {
    LabelPropagation {
        alpha: 0.2,
        ..LabelPropagation::new()
    }
}

/// Fill the rows of a matrix in parallel.
fn par_rows(m: &mut Matrix, f: impl Fn(usize, &mut [f64]) + Sync) {
    let (n, d) = m.shape();
    // whole blocks of rows per task
    let rows = n
        .div_ceil(4 * dsml_core::parallel::default_threads())
        .max(1);
    dsml_core::parallel::par_chunks_mut(m.as_mut_slice(), (rows * d).max(1), |b, out| {
        for (i, row) in out.chunks_mut(d.max(1)).enumerate() {
            f(b * rows + i, row);
        }
    });
}

impl LabelPropagation {
    fn affinity(&self, a: &Matrix, b: &Matrix) -> Result<Matrix> {
        if self.kernel == "knn" {
            let mut nn = NearestNeighbors::new("euclidean");
            nn.fit(b)?;
            let k = self.n_neighbors.min(b.nrows());
            let mut w = Matrix::zeros(a.nrows(), b.nrows());
            for (r, nb) in nn.kneighbors(a, k, false)?.into_iter().enumerate() {
                for (_, j) in nb {
                    w.set(r, j, 1.0);
                }
            }
            Ok(w)
        } else {
            let mut w = Matrix::zeros(a.nrows(), b.nrows());
            par_rows(&mut w, |i, row| {
                for (o, b) in row.iter_mut().zip(b.rows_iter()) {
                    *o = -self.gamma * dsml_core::matrix::sq_euclidean(a.row(i), b);
                }
                dsml_core::vmath::exp_slice_f64(row);
            });
            Ok(w)
        }
    }
}
hyper_params!(LabelPropagation, "LabelPropagation"; kernel: string, gamma: f64, n_neighbors: usize, alpha: f64, max_iter: usize, tol: f64);
impl Estimator for LabelPropagation {
    fn name(&self) -> &'static str {
        "LabelPropagation"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        dsml_core::validation::check_xy(x, y)?;
        let labelled: Vec<f64> = y.iter().copied().filter(|v| *v != UNLABELED).collect();
        if labelled.is_empty() {
            return Err(DsmlError::invalid("no labelled samples (all y == -1)"));
        }
        self.classes_ = dsml_core::validation::unique_labels(&labelled);
        let (n, k) = (x.nrows(), self.classes_.len());
        let mut w = self.affinity(x, x)?;
        if self.kernel == "knn" {
            // symmetrise
            for i in 0..n {
                for j in 0..n {
                    let v = w.get(i, j).max(w.get(j, i));
                    w.set(i, j, v);
                }
            }
        }
        for i in 0..n {
            w.set(i, i, 0.0);
        }
        let deg: Vec<f64> = (0..n)
            .map(|i| w.row(i).iter().sum::<f64>().max(1e-12))
            .collect();
        // transition matrix: row-normalised (propagation) or symmetric-normalised (spreading)
        let spreading = self.alpha > 0.0;
        par_rows(&mut w, |i, row| {
            for (v, dj) in row.iter_mut().zip(&deg) {
                *v /= if spreading {
                    (deg[i] * dj).sqrt()
                } else {
                    deg[i]
                };
            }
        });
        let s = w;
        let y0 = Matrix::from_fn(n, k, |i, c| f64::from(u8::from(y[i] == self.classes_[c])));
        let mut f = y0.clone();
        for _ in 0..self.max_iter {
            let ft = f.transpose();
            let mut sf = Matrix::zeros(n, k);
            par_rows(&mut sf, |i, row| {
                for (o, f) in row.iter_mut().zip(ft.rows_iter()) {
                    *o = dsml_core::simd::dot(s.row(i), f);
                }
            });
            let new = if self.alpha > 0.0 {
                Matrix::from_fn(n, k, |i, c| {
                    self.alpha * sf.get(i, c) + (1.0 - self.alpha) * y0.get(i, c)
                })
            } else {
                Matrix::from_fn(n, k, |i, c| {
                    if y[i] != UNLABELED {
                        y0.get(i, c)
                    } else {
                        sf.get(i, c)
                    }
                })
            };
            let delta: f64 = new
                .as_slice()
                .iter()
                .zip(f.as_slice())
                .map(|(a, b)| (a - b).abs())
                .sum();
            f = new;
            if delta < self.tol {
                break;
            }
        }
        for i in 0..n {
            let z: f64 = f.row(i).iter().sum();
            if z > 0.0 {
                f.row_mut(i).iter_mut().for_each(|v| *v /= z);
            } else {
                f.row_mut(i).iter_mut().for_each(|v| *v = 1.0 / k as f64);
            }
        }
        self.transduction_ = (0..n).map(|i| self.classes_[argmax(f.row(i))]).collect();
        self.label_distributions_ = f;
        self.x_ = x.clone();
        Ok(())
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        if self.classes_.is_empty() {
            return Err(DsmlError::not_fitted("LabelPropagation"));
        }
        let w = self.affinity(x, &self.x_)?;
        let mut p = w.matmul(&self.label_distributions_)?;
        for i in 0..p.nrows() {
            let z: f64 = p.row(i).iter().sum();
            let k = p.ncols();
            p.row_mut(i)
                .iter_mut()
                .for_each(|v| *v = if z > 0.0 { *v / z } else { 1.0 / k as f64 });
        }
        Ok(p)
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        let p = self.predict_proba(x)?;
        Ok((0..p.nrows())
            .map(|i| self.classes_[argmax(p.row(i))])
            .collect())
    }
    fn classes(&self) -> &[f64] {
        &self.classes_
    }
    fn is_classifier(&self) -> bool {
        true
    }
    estimator_common!(Estimator);
}

/// Self-training: repeatedly fit on labelled data and adopt confident pseudo-labels.
#[derive(Clone, dsml_derive::State)]
pub struct SelfTrainingClassifier {
    pub estimator: Box<dyn Estimator>,
    pub threshold: f64,
    pub max_iter: usize,
    /// Iteration at which each sample got its label (0 = originally labelled, −1 = never).
    pub labeled_iter_: Vec<i64>,
    pub transduction_: Vec<f64>,
    model: Option<Box<dyn Estimator>>,
}
impl SelfTrainingClassifier {
    pub fn new(estimator: Box<dyn Estimator>, threshold: f64) -> Self {
        SelfTrainingClassifier {
            estimator,
            threshold,
            max_iter: 10,
            labeled_iter_: vec![],
            transduction_: vec![],
            model: None,
        }
    }
}
impl Estimator for SelfTrainingClassifier {
    fn name(&self) -> &'static str {
        "SelfTrainingClassifier"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        dsml_core::validation::check_xy(x, y)?;
        let mut lab = y.to_vec();
        self.labeled_iter_ = y
            .iter()
            .map(|v| if *v == UNLABELED { -1 } else { 0 })
            .collect();
        let mut model = self.estimator.box_clone();
        for it in 1..=self.max_iter + 1 {
            let idx: Vec<usize> = (0..lab.len()).filter(|&i| lab[i] != UNLABELED).collect();
            if idx.is_empty() {
                return Err(DsmlError::invalid("no labelled samples"));
            }
            model = self.estimator.box_clone();
            model.fit(
                &x.select_rows(&idx),
                &idx.iter().map(|&i| lab[i]).collect::<Vec<_>>(),
            )?;
            let un: Vec<usize> = (0..lab.len()).filter(|&i| lab[i] == UNLABELED).collect();
            if un.is_empty() || it > self.max_iter {
                break;
            }
            let p = model.predict_proba(&x.select_rows(&un))?;
            let mut added = 0;
            for (r, &i) in un.iter().enumerate() {
                let j = argmax(p.row(r));
                if p.get(r, j) >= self.threshold {
                    lab[i] = model.classes()[j];
                    self.labeled_iter_[i] = it as i64;
                    added += 1;
                }
            }
            if added == 0 {
                break;
            }
        }
        self.transduction_ = lab;
        self.model = Some(model);
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        self.model
            .as_ref()
            .ok_or_else(|| DsmlError::not_fitted("SelfTrainingClassifier"))?
            .predict(x)
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.model
            .as_ref()
            .ok_or_else(|| DsmlError::not_fitted("SelfTrainingClassifier"))?
            .predict_proba(x)
    }
    fn classes(&self) -> &[f64] {
        self.model.as_deref().map(|m| m.classes()).unwrap_or(&[])
    }
    fn is_classifier(&self) -> bool {
        true
    }
    fn box_clone(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }
    dsml_core::state_methods!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::LogisticRegression;
    use dsml_core::Rng;
    #[test]
    fn semi_supervised_two_moons_like() {
        // two well separated blobs, only 2 labels each
        let mut rng = Rng::new(0);
        let x = Matrix::from_fn(100, 2, |r, c| {
            if (r < 50) == (c == 0) {
                rng.normal() * 0.3
            } else {
                3.0 + rng.normal() * 0.3
            }
        });
        let truth: Vec<f64> = (0..100).map(|i| f64::from(u8::from(i >= 50))).collect();
        let mut y = vec![UNLABELED; 100];
        for i in [0, 1, 50, 51] {
            y[i] = truth[i];
        }
        for mut m in [
            LabelPropagation::new(),
            label_spreading(),
            LabelPropagation {
                kernel: "knn".into(),
                ..LabelPropagation::new()
            },
        ] {
            m.gamma = 1.0;
            m.fit(&x, &y).unwrap();
            let acc = m
                .transduction_
                .iter()
                .zip(&truth)
                .filter(|(a, b)| a == b)
                .count();
            assert!(acc >= 98, "{} {acc}", m.kernel);
            assert_eq!(m.predict(&x.select_rows(&[0, 99])).unwrap(), vec![0.0, 1.0]);
        }
        let mut st = SelfTrainingClassifier::new(Box::new(LogisticRegression::default()), 0.8);
        st.fit(&x, &y).unwrap();
        assert!(st.labeled_iter_.iter().filter(|v| **v > 0).count() > 50);
        assert!(st.score(&x, &truth).unwrap() > 0.97);
    }
}
