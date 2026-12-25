//! Kernel support vector machines: C-SVC (one-vs-one multi-class, Platt-scaled
//! probabilities), ε-SVR and One-Class SVM, all solved by a LIBSVM-style SMO solver
//! with second-order working-set selection and a bounded kernel-row cache.

use crate::common::*;
use dsml_core::{DsmlError, Estimator, Matrix, Result};
use std::collections::{HashMap, VecDeque};

/// Kernel rows at least this long are computed on all cores.
const PAR_ROW_MIN: usize = 4096;

/// Kernel specification.
#[derive(Clone, Debug, PartialEq, dsml_derive::State)]
pub struct Kernel {
    pub kind: String,
    pub gamma: f64,
    pub degree: f64,
    pub coef0: f64,
}
impl Kernel {
    pub fn eval(&self, a: &[f64], b: &[f64]) -> f64 {
        match self.kind.as_str() {
            "linear" => dot(a, b),
            "poly" => (self.gamma * dot(a, b) + self.coef0).powf(self.degree),
            "sigmoid" => (self.gamma * dot(a, b) + self.coef0).tanh(),
            "laplacian" => {
                (-self.gamma * a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>()).exp()
            }
            _ => (-self.gamma * dsml_core::matrix::sq_euclidean(a, b)).exp(),
        }
    }
}

/// Resolve gamma: "scale" = 1/(d·Var(X)), "auto" = 1/d, else numeric.
fn resolve_gamma(spec: &str, x: &Matrix) -> Result<f64> {
    match spec {
        "scale" => {
            let v = dsml_numerical::stats::variance(x.as_slice(), 0);
            Ok(1.0 / (x.ncols() as f64 * if v > 0.0 { v } else { 1.0 }))
        }
        "auto" => Ok(1.0 / x.ncols() as f64),
        s => s
            .parse::<f64>()
            .map_err(|_| DsmlError::param("gamma", "must be 'scale', 'auto' or a positive number")),
    }
}

struct QMatrix<'a> {
    x: &'a Matrix,
    // for SVR the 2l problem maps index t -> sample t % l
    l: usize,
    y: &'a [f64],
    kernel: &'a Kernel,
    cache: HashMap<usize, Vec<f64>>,
    cache_cap: usize,
    order: VecDeque<usize>,
}
impl<'a> QMatrix<'a> {
    fn row(&mut self, i: usize) -> &[f64] {
        if !self.cache.contains_key(&i) {
            if self.cache.len() >= self.cache_cap {
                if let Some(old) = self.order.pop_front() {
                    self.cache.remove(&old);
                }
            }
            let n = self.y.len();
            let (x, l, y, kernel) = (self.x, self.l, self.y, self.kernel);
            let xi = x.row(i % l);
            let yi = y[i];
            let fill = |start: usize, out: &mut [f64]| {
                for (k, v) in out.iter_mut().enumerate() {
                    let t = start + k;
                    *v = yi * y[t] * kernel.eval(xi, x.row(t % l));
                }
            };
            let mut row = vec![0.0; n];
            if n >= PAR_ROW_MIN {
                let chunk = n.div_ceil(dsml_core::parallel::default_threads().max(1));
                dsml_core::parallel::par_chunks_mut(&mut row, chunk, |c, out| fill(c * chunk, out));
            } else {
                fill(0, &mut row);
            }
            self.cache.insert(i, row);
            self.order.push_back(i);
        }
        &self.cache[&i]
    }
}

/// Solve min ½αᵀQα + pᵀα s.t. yᵀα = const, 0 ≤ α ≤ C. Returns (α, ρ).
fn smo(
    x: &Matrix,
    l: usize,
    y: &[f64],
    p: &[f64],
    c: &[f64],
    kernel: &Kernel,
    mut alpha: Vec<f64>,
    eps: f64,
    max_iter: usize,
) -> (Vec<f64>, f64) {
    let n = y.len();
    let qd: Vec<f64> = (0..n)
        .map(|i| kernel.eval(x.row(i % l), x.row(i % l)))
        .collect();
    let cache_cap = (200_000_000 / (8 * n.max(1))).clamp(2, n.max(2));
    let mut q = QMatrix {
        x,
        l,
        y,
        kernel,
        cache: HashMap::new(),
        cache_cap,
        order: VecDeque::new(),
    };
    let mut g = p.to_vec();
    for i in 0..n {
        if alpha[i] != 0.0 {
            let a = alpha[i];
            let qi = q.row(i).to_vec();
            for t in 0..n {
                g[t] += a * qi[t];
            }
        }
    }
    const TAU: f64 = 1e-12;
    let upper = |a: &[f64], i: usize| a[i] >= c[i];
    let lower = |a: &[f64], i: usize| a[i] <= 0.0;
    for _ in 0..max_iter {
        // select i
        let mut gmax = f64::NEG_INFINITY;
        let mut gmax2 = f64::NEG_INFINITY;
        let mut ii = usize::MAX;
        for t in 0..n {
            if y[t] > 0.0 {
                if !upper(&alpha, t) && -g[t] >= gmax {
                    gmax = -g[t];
                    ii = t;
                }
            } else if !lower(&alpha, t) && g[t] >= gmax {
                gmax = g[t];
                ii = t;
            }
        }
        if ii == usize::MAX {
            break;
        }
        let qi = q.row(ii).to_vec();
        let mut jj = usize::MAX;
        let mut obj_min = f64::INFINITY;
        for t in 0..n {
            if y[t] > 0.0 {
                if !lower(&alpha, t) {
                    let gd = gmax + g[t];
                    gmax2 = gmax2.max(g[t]);
                    if gd > 0.0 {
                        let quad = qd[ii] + qd[t] - 2.0 * y[ii] * qi[t];
                        let od = -(gd * gd) / if quad > 0.0 { quad } else { TAU };
                        if od <= obj_min {
                            jj = t;
                            obj_min = od;
                        }
                    }
                }
            } else if !upper(&alpha, t) {
                let gd = gmax - g[t];
                gmax2 = gmax2.max(-g[t]);
                if gd > 0.0 {
                    let quad = qd[ii] + qd[t] + 2.0 * y[ii] * qi[t];
                    let od = -(gd * gd) / if quad > 0.0 { quad } else { TAU };
                    if od <= obj_min {
                        jj = t;
                        obj_min = od;
                    }
                }
            }
        }
        if gmax + gmax2 < eps || jj == usize::MAX {
            break;
        }
        let (i, j) = (ii, jj);
        let qj = q.row(j).to_vec();
        let (ci, cj) = (c[i], c[j]);
        let (oi, oj) = (alpha[i], alpha[j]);
        if y[i] != y[j] {
            let quad = (qd[i] + qd[j] + 2.0 * qi[j]).max(TAU);
            let delta = (-g[i] - g[j]) / quad;
            let diff = alpha[i] - alpha[j];
            alpha[i] += delta;
            alpha[j] += delta;
            if diff > 0.0 {
                if alpha[j] < 0.0 {
                    alpha[j] = 0.0;
                    alpha[i] = diff;
                }
            } else if alpha[i] < 0.0 {
                alpha[i] = 0.0;
                alpha[j] = -diff;
            }
            if diff > ci - cj {
                if alpha[i] > ci {
                    alpha[i] = ci;
                    alpha[j] = ci - diff;
                }
            } else if alpha[j] > cj {
                alpha[j] = cj;
                alpha[i] = cj + diff;
            }
        } else {
            let quad = (qd[i] + qd[j] - 2.0 * qi[j]).max(TAU);
            let delta = (g[i] - g[j]) / quad;
            let sum = alpha[i] + alpha[j];
            alpha[i] -= delta;
            alpha[j] += delta;
            if sum > ci {
                if alpha[i] > ci {
                    alpha[i] = ci;
                    alpha[j] = sum - ci;
                }
            } else if alpha[j] < 0.0 {
                alpha[j] = 0.0;
                alpha[i] = sum;
            }
            if sum > cj {
                if alpha[j] > cj {
                    alpha[j] = cj;
                    alpha[i] = sum - cj;
                }
            } else if alpha[i] < 0.0 {
                alpha[i] = 0.0;
                alpha[j] = sum;
            }
        }
        let (di, dj) = (alpha[i] - oi, alpha[j] - oj);
        for t in 0..n {
            g[t] += qi[t] * di + qj[t] * dj;
        }
    }
    // rho
    let (mut ub, mut lb, mut sum_free, mut nfree) = (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0.0);
    for i in 0..n {
        let yg = y[i] * g[i];
        if upper(&alpha, i) {
            if y[i] < 0.0 {
                ub = ub.min(yg)
            } else {
                lb = lb.max(yg)
            }
        } else if lower(&alpha, i) {
            if y[i] > 0.0 {
                ub = ub.min(yg)
            } else {
                lb = lb.max(yg)
            }
        } else {
            nfree += 1.0;
            sum_free += yg;
        }
    }
    let rho = if nfree > 0.0 {
        sum_free / nfree
    } else {
        (ub + lb) / 2.0
    };
    (alpha, rho)
}

/// One trained binary machine: support vectors, coefficients (αᵢyᵢ), bias.
#[derive(Clone, Debug, PartialEq, dsml_derive::State)]
pub struct BinarySvm {
    pub support: Matrix,
    pub dual_coef: Vec<f64>,
    pub rho: f64,
    /// Platt scaling (A, B): P(y=+1|f) = 1/(1+exp(A f + B)).
    pub platt: (f64, f64),
}
impl BinarySvm {
    fn decision(&self, k: &Kernel, x: &[f64]) -> f64 {
        self.support
            .rows_iter()
            .zip(&self.dual_coef)
            .map(|(s, c)| c * k.eval(s, x))
            .sum::<f64>()
            - self.rho
    }
}

/// Platt's sigmoid fit (Lin, Lin & Weng 2007 Newton method).
fn platt_fit(dec: &[f64], y: &[f64]) -> (f64, f64) {
    let prior1 = y.iter().filter(|v| **v > 0.0).count() as f64;
    let prior0 = y.len() as f64 - prior1;
    let (hi, lo) = ((prior1 + 1.0) / (prior1 + 2.0), 1.0 / (prior0 + 2.0));
    let t: Vec<f64> = y.iter().map(|v| if *v > 0.0 { hi } else { lo }).collect();
    let (mut a, mut b) = (0.0, ((prior0 + 1.0) / (prior1 + 1.0)).ln());
    let fval = |a: f64, b: f64| -> f64 {
        dec.iter()
            .zip(&t)
            .map(|(f, ti)| {
                let fa = f * a + b;
                if fa >= 0.0 {
                    ti * fa + (1.0 + (-fa).exp()).ln()
                } else {
                    (ti - 1.0) * fa + (1.0 + fa.exp()).ln()
                }
            })
            .sum()
    };
    let mut fv = fval(a, b);
    for _ in 0..100 {
        let (mut h11, mut h22, mut h21, mut g1, mut g2) = (1e-12, 1e-12, 0.0, 0.0, 0.0);
        for (f, ti) in dec.iter().zip(&t) {
            let fa = f * a + b;
            let (p, q) = if fa >= 0.0 {
                ((-fa).exp() / (1.0 + (-fa).exp()), 1.0 / (1.0 + (-fa).exp()))
            } else {
                (1.0 / (1.0 + fa.exp()), fa.exp() / (1.0 + fa.exp()))
            };
            let d2 = p * q;
            h11 += f * f * d2;
            h22 += d2;
            h21 += f * d2;
            let d1 = ti - p;
            g1 += f * d1;
            g2 += d1;
        }
        if g1.abs() < 1e-5 && g2.abs() < 1e-5 {
            break;
        }
        let det = h11 * h22 - h21 * h21;
        let (da, db) = (-(h22 * g1 - h21 * g2) / det, -(-h21 * g1 + h11 * g2) / det);
        let gd = g1 * da + g2 * db;
        let mut step = 1.0;
        while step >= 1e-10 {
            let (na, nb) = (a + step * da, b + step * db);
            let nf = fval(na, nb);
            if nf < fv + 1e-4 * step * gd {
                a = na;
                b = nb;
                fv = nf;
                break;
            }
            step /= 2.0;
        }
        if step < 1e-10 {
            break;
        }
    }
    (a, b)
}

/// Pairwise coupling of r[i][j] = P(i | i or j) into class probabilities
/// (Wu, Lin & Weng 2004, method 2; as in LIBSVM).
fn couple(r: &Matrix) -> Vec<f64> {
    let k = r.nrows();
    let mut q = Matrix::zeros(k, k);
    for t in 0..k {
        for j in 0..k {
            if j != t {
                q.set(t, t, q.get(t, t) + r.get(j, t) * r.get(j, t));
                q.set(t, j, -r.get(j, t) * r.get(t, j));
            }
        }
    }
    let mut p = vec![1.0 / k as f64; k];
    let mut qp = vec![0.0; k];
    for _ in 0..100.max(k) {
        let mut pqp = 0.0;
        for t in 0..k {
            qp[t] = (0..k).map(|j| q.get(t, j) * p[j]).sum();
            pqp += p[t] * qp[t];
        }
        if qp.iter().map(|v| (v - pqp).abs()).fold(0.0, f64::max) < 0.005 / k as f64 {
            break;
        }
        for t in 0..k {
            let diff = (-qp[t] + pqp) / q.get(t, t);
            p[t] += diff;
            pqp = (pqp + diff * (diff * q.get(t, t) + 2.0 * qp[t])) / (1.0 + diff) / (1.0 + diff);
            for j in 0..k {
                qp[j] = (qp[j] + diff * q.get(t, j)) / (1.0 + diff);
                p[j] /= 1.0 + diff;
            }
        }
    }
    p
}

/// C-support vector classifier.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct SVC {
    pub c: f64,
    pub kernel: String,
    pub gamma: String,
    pub degree: f64,
    pub coef0: f64,
    pub tol: f64,
    pub max_iter: usize,
    pub probability: bool,
    pub class_weight_balanced: bool,
    /// One machine per class pair (i < j).
    pub machines: Vec<((usize, usize), BinarySvm)>,
    k: Option<Kernel>,
    classes: Vec<f64>,
    n_features: Option<usize>,
}
impl Default for SVC {
    fn default() -> Self {
        SVC {
            c: 1.0,
            kernel: "rbf".into(),
            gamma: "scale".into(),
            degree: 3.0,
            coef0: 0.0,
            tol: 1e-3,
            max_iter: 1_000_000,
            probability: true,
            class_weight_balanced: false,
            machines: vec![],
            k: None,
            classes: vec![],
            n_features: None,
        }
    }
}
hyper_params!(SVC, "SVC"; c: f64, kernel: string, gamma: string, degree: f64, coef0: f64, tol: f64, max_iter: usize, probability: bool, class_weight_balanced: bool);
impl SVC {
    pub fn new(kernel: &str, c: f64) -> Self {
        SVC {
            kernel: kernel.into(),
            c,
            ..Default::default()
        }
    }
    pub fn n_support(&self) -> usize {
        self.machines.iter().map(|(_, m)| m.support.nrows()).sum()
    }
    fn pair_decisions(&self, x: &Matrix) -> Vec<Vec<f64>> {
        let k = self.k.as_ref().expect("fitted");
        x.rows_iter()
            .map(|r| {
                self.machines
                    .iter()
                    .map(|(_, m)| m.decision(k, r))
                    .collect()
            })
            .collect()
    }
}
impl Estimator for SVC {
    fn name(&self) -> &'static str {
        "SVC"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let (classes, enc) = prepare_classification(x, y)?;
        dsml_core::validation::check_positive("C", self.c)?;
        let kernel = Kernel {
            kind: self.kernel.clone(),
            gamma: resolve_gamma(&self.gamma, x)?,
            degree: self.degree,
            coef0: self.coef0,
        };
        let kc = classes.len();
        let counts: Vec<f64> = (0..kc)
            .map(|c| enc.iter().filter(|v| **v == c).count() as f64)
            .collect();
        let mut machines = Vec::new();
        for a in 0..kc {
            for b in a + 1..kc {
                let idx: Vec<usize> = (0..y.len())
                    .filter(|&i| enc[i] == a || enc[i] == b)
                    .collect();
                let xs = x.select_rows(&idx);
                // +1 for class a (LIBSVM convention), −1 for b
                let ys: Vec<f64> = idx
                    .iter()
                    .map(|&i| if enc[i] == a { 1.0 } else { -1.0 })
                    .collect();
                let cw = |cls: usize| {
                    if self.class_weight_balanced {
                        y.len() as f64 / (kc as f64 * counts[cls])
                    } else {
                        1.0
                    }
                };
                let cs: Vec<f64> = idx.iter().map(|&i| self.c * cw(enc[i])).collect();
                let l = idx.len();
                let (alpha, rho) = smo(
                    &xs,
                    l,
                    &ys,
                    &vec![-1.0; l],
                    &cs,
                    &kernel,
                    vec![0.0; l],
                    self.tol,
                    self.max_iter,
                );
                let sv: Vec<usize> = (0..l).filter(|&i| alpha[i] > 0.0).collect();
                let mut m = BinarySvm {
                    support: xs.select_rows(&sv),
                    dual_coef: sv.iter().map(|&i| alpha[i] * ys[i]).collect(),
                    rho,
                    platt: (-1.0, 0.0),
                };
                if self.probability {
                    let dec: Vec<f64> = xs.rows_iter().map(|r| m.decision(&kernel, r)).collect();
                    m.platt = platt_fit(&dec, &ys);
                }
                machines.push(((a, b), m));
            }
        }
        self.machines = machines;
        self.k = Some(kernel);
        self.classes = classes;
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        let k = self.classes.len();
        Ok(self
            .pair_decisions(x)
            .iter()
            .map(|d| {
                let mut votes = vec![0.0; k];
                for (((a, b), _), v) in self.machines.iter().zip(d) {
                    if *v > 0.0 {
                        votes[*a] += 1.0
                    } else {
                        votes[*b] += 1.0
                    }
                }
                self.classes[argmax(&votes)]
            })
            .collect())
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted_predict(x, self.n_features, self.name())?;
        if !self.probability {
            return Err(DsmlError::unsupported(
                "SVC was fitted with probability=false",
            ));
        }
        let k = self.classes.len();
        let decs = self.pair_decisions(x);
        let mut out = Matrix::zeros(x.nrows(), k);
        for (r, d) in decs.iter().enumerate() {
            // pairwise probabilities r_ab, then coupling (Wu, Lin & Weng method 2) via iteration
            let mut rp = Matrix::zeros(k, k);
            for (((a, b), m), v) in self.machines.iter().zip(d) {
                let pab = (1.0 / (1.0 + (m.platt.0 * v + m.platt.1).exp())).clamp(1e-7, 1.0 - 1e-7);
                rp.set(*a, *b, pab);
                rp.set(*b, *a, 1.0 - pab);
            }
            if k == 2 {
                out.set(r, 0, rp.get(0, 1));
                out.set(r, 1, rp.get(1, 0));
                continue;
            }
            out.row_mut(r).copy_from_slice(&couple(&rp));
        }
        Ok(out)
    }
    fn decision_function(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        // binary: positive = second class (sklearn convention)
        Ok(self.pair_decisions(x).iter().map(|d| -d[0]).collect())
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

/// ε-support vector regression.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct SVR {
    pub c: f64,
    pub epsilon: f64,
    pub kernel: String,
    pub gamma: String,
    pub degree: f64,
    pub coef0: f64,
    pub tol: f64,
    pub max_iter: usize,
    machine: Option<BinarySvm>,
    k: Option<Kernel>,
    n_features: Option<usize>,
}
impl Default for SVR {
    fn default() -> Self {
        SVR {
            c: 1.0,
            epsilon: 0.1,
            kernel: "rbf".into(),
            gamma: "scale".into(),
            degree: 3.0,
            coef0: 0.0,
            tol: 1e-3,
            max_iter: 1_000_000,
            machine: None,
            k: None,
            n_features: None,
        }
    }
}
hyper_params!(SVR, "SVR"; c: f64, epsilon: f64, kernel: string, gamma: string, degree: f64, coef0: f64, tol: f64, max_iter: usize);
impl Estimator for SVR {
    fn name(&self) -> &'static str {
        "SVR"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        prepare_regression(x, y)?;
        let kernel = Kernel {
            kind: self.kernel.clone(),
            gamma: resolve_gamma(&self.gamma, x)?,
            degree: self.degree,
            coef0: self.coef0,
        };
        let l = y.len();
        let mut ys = vec![1.0; l];
        ys.extend(vec![-1.0; l]);
        let mut p: Vec<f64> = y.iter().map(|v| self.epsilon - v).collect();
        p.extend(y.iter().map(|v| self.epsilon + v));
        let (alpha, rho) = smo(
            x,
            l,
            &ys,
            &p,
            &vec![self.c; 2 * l],
            &kernel,
            vec![0.0; 2 * l],
            self.tol,
            self.max_iter,
        );
        let coef: Vec<f64> = (0..l).map(|i| alpha[i] - alpha[i + l]).collect();
        let sv: Vec<usize> = (0..l).filter(|&i| coef[i] != 0.0).collect();
        self.machine = Some(BinarySvm {
            support: x.select_rows(&sv),
            dual_coef: sv.iter().map(|&i| coef[i]).collect(),
            rho,
            platt: (0.0, 0.0),
        });
        self.k = Some(kernel);
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        let (m, k) = (
            self.machine.as_ref().expect("fitted"),
            self.k.as_ref().expect("fitted"),
        );
        Ok(x.rows_iter().map(|r| m.decision(k, r)).collect())
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    estimator_common!(Estimator);
}

/// One-class SVM for novelty / outlier detection. `predict` returns +1 (inlier) / −1 (outlier).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct OneClassSVM {
    pub nu: f64,
    pub kernel: String,
    pub gamma: String,
    pub tol: f64,
    machine: Option<BinarySvm>,
    k: Option<Kernel>,
    n_features: Option<usize>,
}
impl Default for OneClassSVM {
    fn default() -> Self {
        OneClassSVM {
            nu: 0.5,
            kernel: "rbf".into(),
            gamma: "scale".into(),
            tol: 1e-3,
            machine: None,
            k: None,
            n_features: None,
        }
    }
}
hyper_params!(OneClassSVM, "OneClassSVM"; nu: f64, kernel: string, gamma: string, tol: f64);
impl OneClassSVM {
    pub fn fit_unsupervised(&mut self, x: &Matrix) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        dsml_core::validation::check_range("nu", self.nu, 1e-6, 1.0)?;
        let kernel = Kernel {
            kind: self.kernel.clone(),
            gamma: resolve_gamma(&self.gamma, x)?,
            degree: 3.0,
            coef0: 0.0,
        };
        let l = x.nrows();
        let nl = self.nu * l as f64;
        let mut alpha = vec![0.0; l];
        let full = nl.floor() as usize;
        for a in alpha.iter_mut().take(full.min(l)) {
            *a = 1.0;
        }
        if full < l {
            alpha[full] = nl - full as f64;
        }
        let (alpha, rho) = smo(
            x,
            l,
            &vec![1.0; l],
            &vec![0.0; l],
            &vec![1.0; l],
            &kernel,
            alpha,
            self.tol,
            1_000_000,
        );
        let sv: Vec<usize> = (0..l).filter(|&i| alpha[i] > 0.0).collect();
        self.machine = Some(BinarySvm {
            support: x.select_rows(&sv),
            dual_coef: sv.iter().map(|&i| alpha[i]).collect(),
            rho,
            platt: (0.0, 0.0),
        });
        self.k = Some(kernel);
        self.n_features = Some(x.ncols());
        Ok(())
    }
    /// Signed distance to the boundary (positive = inlier).
    pub fn score_samples(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, "OneClassSVM")?;
        let (m, k) = (
            self.machine.as_ref().expect("fitted"),
            self.k.as_ref().expect("fitted"),
        );
        Ok(x.rows_iter().map(|r| m.decision(k, r)).collect())
    }
}
impl Estimator for OneClassSVM {
    fn name(&self) -> &'static str {
        "OneClassSVM"
    }
    /// `y` is ignored (unsupervised).
    fn fit(&mut self, x: &Matrix, _y: &[f64]) -> Result<()> {
        self.fit_unsupervised(x)
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        Ok(self
            .score_samples(x)?
            .into_iter()
            .map(|s| if s >= 0.0 { 1.0 } else { -1.0 })
            .collect())
    }
    fn decision_function(&self, x: &Matrix) -> Result<Vec<f64>> {
        self.score_samples(x)
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    estimator_common!(Estimator);
}

// ================================================================ LinearSVC
/// Linear support-vector classifier (scikit-learn `LinearSVC`), solved by dual
/// coordinate descent with shrinking — the liblinear algorithm (Hsieh et al., 2008).
/// Each pass costs one sweep over the data and the method converges in far fewer
/// passes than SGD. `loss` is `"squared_hinge"` (default, as scikit-learn) or
/// `"hinge"`. With `dual = "auto"` (default) the squared-hinge problem is solved in
/// the primal by a truncated-Newton method when there are more samples than
/// features, as scikit-learn does; `"true"` / `"false"` force a solver. Multiclass problems are one-vs-rest, trained in parallel. As in
/// liblinear the intercept is learned as the weight of a constant feature of value
/// `intercept_scaling` (so it is regularised too).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct LinearSVC {
    pub c: f64,
    pub loss: String,
    pub tol: f64,
    pub max_iter: usize,
    pub fit_intercept: bool,
    pub intercept_scaling: f64,
    pub random_state: Option<u64>,
    /// `"auto"`, `"true"` (dual coordinate descent) or `"false"` (primal Newton).
    #[state(default)]
    pub dual: String,
    /// One row per one-vs-rest machine (a single row for binary problems).
    pub coef_: Matrix,
    pub intercept_: Vec<f64>,
    pub classes: Vec<f64>,
    /// Largest number of passes any machine needed.
    pub n_iter_: usize,
    n_features: Option<usize>,
}
impl Default for LinearSVC {
    fn default() -> Self {
        LinearSVC {
            c: 1.0,
            loss: "squared_hinge".into(),
            tol: 1e-4,
            max_iter: 1000,
            fit_intercept: true,
            intercept_scaling: 1.0,
            random_state: Some(0),
            dual: "auto".into(),
            coef_: Matrix::zeros(0, 0),
            intercept_: vec![],
            classes: vec![],
            n_iter_: 0,
            n_features: None,
        }
    }
}
hyper_params!(LinearSVC, "LinearSVC"; c: f64, loss: string, tol: f64, max_iter: usize, fit_intercept: bool, intercept_scaling: f64, random_state: opt_u64, dual: string);

/// Dual coordinate descent for one binary L2-regularised SVM (`y` = ±1). Returns
/// the weights, the bias weight and the number of passes.
#[allow(clippy::too_many_arguments)]
fn dcd_binary(
    x: &Matrix,
    y: &[f64],
    c: f64,
    squared: bool,
    tol: f64,
    max_iter: usize,
    bias: f64,
    rng: &mut dsml_core::Rng,
) -> (Vec<f64>, f64, usize) {
    use dsml_core::simd;
    let (n, d) = (x.nrows(), x.ncols());
    // squared hinge: unbounded alphas with a diagonal term; hinge: box [0, C]
    let (diag, upper) = if squared {
        (0.5 / c, f64::INFINITY)
    } else {
        (0.0, c)
    };
    let qd: Vec<f64> = (0..n)
        .map(|i| simd::dot(x.row(i), x.row(i)) + bias * bias + diag)
        .collect();
    let mut w = vec![0.0; d];
    let mut wb = 0.0;
    let mut alpha = vec![0.0; n];
    let mut index: Vec<usize> = (0..n).collect();
    let mut active = n;
    let (mut pg_max_old, mut pg_min_old) = (f64::INFINITY, f64::NEG_INFINITY);
    let mut iter = 0;
    while iter < max_iter {
        iter += 1;
        let (mut pg_max, mut pg_min) = (f64::NEG_INFINITY, f64::INFINITY);
        rng.shuffle(&mut index[..active]);
        let mut s = 0;
        while s < active {
            let i = index[s];
            let yi = y[i];
            let row = x.row(i);
            let g = yi * (simd::dot(&w, row) + wb * bias) - 1.0 + alpha[i] * diag;
            let mut pg = 0.0;
            if alpha[i] == 0.0 {
                if g > pg_max_old {
                    // shrink: at the lower bound and not about to move
                    active -= 1;
                    index.swap(s, active);
                    continue;
                } else if g < 0.0 {
                    pg = g;
                }
            } else if alpha[i] == upper {
                if g < pg_min_old {
                    active -= 1;
                    index.swap(s, active);
                    continue;
                } else if g > 0.0 {
                    pg = g;
                }
            } else {
                pg = g;
            }
            pg_max = pg_max.max(pg);
            pg_min = pg_min.min(pg);
            if pg.abs() > 1e-12 {
                let old = alpha[i];
                alpha[i] = (alpha[i] - g / qd[i]).max(0.0).min(upper);
                let delta = (alpha[i] - old) * yi;
                simd::axpy(delta, row, &mut w);
                wb += delta * bias;
            }
            s += 1;
        }
        if pg_max - pg_min <= tol {
            if active == n {
                break;
            }
            // converged on the active set: re-check every point before stopping
            active = n;
            pg_max_old = f64::INFINITY;
            pg_min_old = f64::NEG_INFINITY;
            continue;
        }
        pg_max_old = if pg_max <= 0.0 { f64::INFINITY } else { pg_max };
        pg_min_old = if pg_min >= 0.0 {
            f64::NEG_INFINITY
        } else {
            pg_min
        };
    }
    (w, wb, iter)
}

/// Rows per block in the primal solver's parallel passes (fixed, so results do not
/// depend on the thread count).
const SVM_BLOCK: usize = 8192;

/// Sum `f(block_start, block_end)` over fixed row blocks, in parallel for large `n`,
/// adding the per-block vectors in block order.
fn block_sum(n: usize, len: usize, f: &(dyn Fn(usize, usize) -> Vec<f64> + Sync)) -> Vec<f64> {
    let blocks = n.div_ceil(SVM_BLOCK);
    let threads = if n * len > 200_000 {
        dsml_core::parallel::default_threads()
    } else {
        1
    };
    let parts = dsml_core::parallel::par_range(blocks, threads, |b| {
        f(b * SVM_BLOCK, ((b + 1) * SVM_BLOCK).min(n))
    });
    let mut out = vec![0.0; len];
    for p in parts {
        for (o, v) in out.iter_mut().zip(&p) {
            *o += v;
        }
    }
    out
}

/// Primal truncated-Newton solver for the squared-hinge L2-SVM (as liblinear's
/// primal solver): minimise `½‖w‖² + C Σ max(0, 1 − yᵢ w·x̃ᵢ)²`, where `x̃` appends
/// the constant `bias` feature. Each Newton step solves `H s = −g` by conjugate
/// gradients using Hessian-vector products (`H = I + 2C X̃ᵢᵀ X̃ᵢ` over margin
/// violators), then backtracks along `s`. Returns the weights, bias weight and steps.
fn primal_l2svm(
    x: &Matrix,
    y: &[f64],
    c: f64,
    tol: f64,
    max_iter: usize,
    bias: f64,
) -> (Vec<f64>, f64, usize) {
    use dsml_core::simd;
    let (n, d) = (x.nrows(), x.ncols());
    let d1 = d + 1;
    let margin = |w: &[f64], i: usize| y[i] * (simd::dot(&w[..d], x.row(i)) + w[d] * bias);
    // objective at w: [f]
    let objective = |w: &[f64]| {
        let loss = block_sum(n, 1, &|a, b| {
            vec![(a..b)
                .map(|i| {
                    let m = 1.0 - margin(w, i);
                    if m > 0.0 {
                        m * m
                    } else {
                        0.0
                    }
                })
                .sum::<f64>()]
        })[0];
        0.5 * simd::dot(w, w) + c * loss
    };
    let mut w = vec![0.0; d1];
    let mut g0_norm = None;
    let mut f = objective(&w);
    let mut it = 0;
    while it < max_iter {
        it += 1;
        // active set (margin violators) and gradient g = w − 2C Σ yᵢ(1 − mᵢ) x̃ᵢ
        let wr = &w;
        let active: Vec<usize> = (0..n).filter(|&i| margin(wr, i) < 1.0).collect();
        let act = &active;
        let mut g = block_sum(act.len(), d1, &|a, b| {
            let mut acc = vec![0.0; d1];
            for &i in &act[a..b] {
                let coef = -2.0 * c * y[i] * (1.0 - margin(wr, i));
                simd::axpy(coef, x.row(i), &mut acc[..d]);
                acc[d] += coef * bias;
            }
            acc
        });
        for (gj, wj) in g.iter_mut().zip(&w) {
            *gj += wj;
        }
        let g_norm = simd::dot(&g, &g).sqrt();
        let g0 = *g0_norm.get_or_insert(g_norm);
        if g_norm <= tol * g0.max(1e-300) || g_norm < 1e-12 {
            break;
        }
        // Hessian-vector product over the active set
        let hv = |v: &[f64]| {
            let mut out = block_sum(act.len(), d1, &|a, b| {
                let mut acc = vec![0.0; d1];
                for &i in &act[a..b] {
                    let t = 2.0 * c * (simd::dot(&v[..d], x.row(i)) + v[d] * bias);
                    simd::axpy(t, x.row(i), &mut acc[..d]);
                    acc[d] += t * bias;
                }
                acc
            });
            for (o, vj) in out.iter_mut().zip(v) {
                *o += vj;
            }
            out
        };
        // conjugate gradients for H s = −g
        let mut s = vec![0.0; d1];
        let mut r: Vec<f64> = g.iter().map(|v| -v).collect();
        let mut p = r.clone();
        let mut rr = simd::dot(&r, &r);
        for _ in 0..d1.min(100) {
            if rr.sqrt() <= 0.1 * g_norm {
                break;
            }
            let hp = hv(&p);
            let alpha = rr / simd::dot(&p, &hp).max(1e-300);
            simd::axpy(alpha, &p, &mut s);
            simd::axpy(-alpha, &hp, &mut r);
            let rr_new = simd::dot(&r, &r);
            let beta = rr_new / rr;
            for (pj, rj) in p.iter_mut().zip(&r) {
                *pj = rj + beta * *pj;
            }
            rr = rr_new;
        }
        // backtracking (Armijo) line search along s
        let gs = simd::dot(&g, &s);
        let mut step = 1.0;
        let mut accepted = false;
        for _ in 0..30 {
            let trial: Vec<f64> = w.iter().zip(&s).map(|(a, b)| a + step * b).collect();
            let ft = objective(&trial);
            if ft <= f + 0.01 * step * gs {
                w = trial;
                f = ft;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    let wb = w[d];
    w.truncate(d);
    (w, wb, it)
}

impl LinearSVC {
    pub fn new(c: f64) -> Self {
        LinearSVC {
            c,
            ..Default::default()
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

impl Estimator for LinearSVC {
    fn name(&self) -> &'static str {
        "LinearSVC"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let (classes, enc) = prepare_classification(x, y)?;
        dsml_core::validation::check_positive("C", self.c)?;
        let squared = match self.loss.as_str() {
            "squared_hinge" => true,
            "hinge" => false,
            other => {
                return Err(DsmlError::param(
                    "loss",
                    format!("unknown '{other}' (squared_hinge, hinge)"),
                ))
            }
        };
        let dual = match self.dual.as_str() {
            "" | "auto" => !(squared && x.nrows() > x.ncols()),
            "true" => true,
            "false" if squared => false,
            "false" => {
                return Err(DsmlError::param(
                    "dual",
                    "the primal solver needs loss='squared_hinge'",
                ))
            }
            other => {
                return Err(DsmlError::param(
                    "dual",
                    format!("unknown '{other}' (auto, true, false)"),
                ))
            }
        };
        let bias = if self.fit_intercept {
            self.intercept_scaling
        } else {
            0.0
        };
        // binary: one machine for classes[1]; otherwise one per class
        let machines: Vec<usize> = if classes.len() == 2 {
            vec![1]
        } else {
            (0..classes.len()).collect()
        };
        let base = dsml_core::Rng::from_option(self.random_state);
        let threads = dsml_core::parallel::default_threads().min(machines.len());
        let fits = dsml_core::parallel::par_map(&machines, threads, |&cls| {
            let ys: Vec<f64> = enc
                .iter()
                .map(|&e| if e == cls { 1.0 } else { -1.0 })
                .collect();
            if dual {
                let mut rng = base.fork(cls as u64);
                dcd_binary(
                    x,
                    &ys,
                    self.c,
                    squared,
                    self.tol,
                    self.max_iter,
                    bias,
                    &mut rng,
                )
            } else {
                primal_l2svm(x, &ys, self.c, self.tol, self.max_iter, bias)
            }
        });
        let d = x.ncols();
        let mut coef = Matrix::zeros(machines.len(), d);
        self.intercept_ = Vec::with_capacity(machines.len());
        self.n_iter_ = 0;
        for (r, (w, wb, it)) in fits.into_iter().enumerate() {
            coef.row_mut(r).copy_from_slice(&w);
            self.intercept_.push(wb * bias);
            self.n_iter_ = self.n_iter_.max(it);
        }
        self.coef_ = coef;
        self.classes = classes;
        self.n_features = Some(d);
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, "LinearSVC")?;
        let z = self.scores(x);
        Ok((0..z.nrows())
            .map(|r| {
                if self.classes.len() == 2 {
                    self.classes[usize::from(z.get(r, 0) > 0.0)]
                } else {
                    self.classes[argmax(z.row(r))]
                }
            })
            .collect())
    }
    fn decision_function(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, "LinearSVC")?;
        Ok(self.scores(x).col(0))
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
    #[test]
    fn linear_svc_primal_and_dual_agree() {
        let mut rng = dsml_core::Rng::new(4);
        let x = Matrix::from_fn(3000, 5, |_, _| rng.normal());
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| {
                if r[0] - 0.7 * r[3] + 0.3 > 0.0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let mut accs = vec![];
        for dual in ["true", "false"] {
            let mut m = LinearSVC::new(1.0);
            m.dual = dual.into();
            m.fit(&x, &y).unwrap();
            accs.push(m.score(&x, &y).unwrap());
        }
        assert!(accs.iter().all(|a| *a > 0.97), "{accs:?}");
        assert!((accs[0] - accs[1]).abs() < 0.01);
        let mut h = LinearSVC::new(1.0);
        h.loss = "hinge".into();
        h.fit(&x, &y).unwrap();
        assert!(h.score(&x, &y).unwrap() > 0.97);
        h.dual = "false".into();
        assert!(h.fit(&x, &y).is_err());
        // multiclass one-vs-rest
        let y3: Vec<f64> = x
            .rows_iter()
            .map(|r| {
                if r[0] < -0.5 {
                    0.0
                } else if r[0] < 0.5 {
                    1.0
                } else {
                    2.0
                }
            })
            .collect();
        let mut m3 = LinearSVC::new(10.0);
        m3.fit(&x, &y3).unwrap();
        assert_eq!(m3.coef_.nrows(), 3);
        assert!(m3.score(&x, &y3).unwrap() > 0.9);
    }
    use dsml_core::Rng;
    #[test]
    fn svc_svr_oneclass() {
        let mut rng = Rng::new(0);
        // circles: not linearly separable
        let x = Matrix::from_fn(200, 2, |_, _| rng.uniform(-2.0, 2.0));
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| {
                if r[0] * r[0] + r[1] * r[1] < 1.5 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let mut svc = SVC::new("rbf", 10.0);
        svc.fit(&x, &y).unwrap();
        assert!(
            svc.score(&x, &y).unwrap() > 0.95,
            "{}",
            svc.score(&x, &y).unwrap()
        );
        let p = svc.predict_proba(&x).unwrap();
        let agree = (0..200)
            .filter(|&i| (p.get(i, 1) > 0.5) == (svc.predict(&x).unwrap()[i] == 1.0))
            .count();
        assert!(agree > 185);
        let mut lin = SVC::new("linear", 1.0);
        let yl: Vec<f64> = x
            .rows_iter()
            .map(|r| if r[0] > r[1] { 1.0 } else { 0.0 })
            .collect();
        lin.fit(&x, &yl).unwrap();
        assert!(lin.score(&x, &yl).unwrap() > 0.97);
        // 3 classes (one-vs-one)
        let y3: Vec<f64> = x
            .rows_iter()
            .map(|r| {
                if r[0] < -0.7 {
                    0.0
                } else if r[0] < 0.7 {
                    1.0
                } else {
                    2.0
                }
            })
            .collect();
        let mut m3 = SVC::new("rbf", 10.0);
        m3.fit(&x, &y3).unwrap();
        assert!(m3.score(&x, &y3).unwrap() > 0.95);
        let p3 = m3.predict_proba(&x).unwrap();
        assert!((p3.row(0).iter().sum::<f64>() - 1.0).abs() < 1e-9);
        let yr: Vec<f64> = x.rows_iter().map(|r| r[0].sin()).collect();
        let mut svr = SVR {
            epsilon: 0.05,
            c: 10.0,
            ..Default::default()
        };
        svr.fit(&x, &yr).unwrap();
        assert!(svr.score(&x, &yr).unwrap() > 0.95);
        let mut oc = OneClassSVM {
            nu: 0.1,
            ..Default::default()
        };
        let normal = Matrix::from_fn(200, 2, |_, _| rng.normal() * 0.5);
        oc.fit_unsupervised(&normal).unwrap();
        let out = oc
            .predict(&Matrix::from_rows(vec![vec![0.0, 0.0], vec![6.0, 6.0]]).unwrap())
            .unwrap();
        assert_eq!(out, vec![1.0, -1.0]);
        let frac_out = oc
            .predict(&normal)
            .unwrap()
            .iter()
            .filter(|v| **v < 0.0)
            .count() as f64
            / 200.0;
        assert!(frac_out < 0.2, "{frac_out}");
    }
}
