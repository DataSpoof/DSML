//! Ensembles: random forests, extra trees, bagging, AdaBoost (SAMME / R2), gradient
//! boosting (with early stopping), voting and stacking.

use crate::common::*;
use crate::tree::{Target, Tree, TreeParams};
use dsml_core::parallel::{par_range, resolve_n_jobs};
use dsml_core::{DsmlError, Estimator, Matrix, Result, Rng};

// ================================================================ Forests
macro_rules! forest {
    ($ty:ident, $name:expr, $classifier:expr, $extra:expr) => {
        /// Tree ensemble (random forest / extremely randomised trees).
        #[derive(Clone, Debug, dsml_derive::State)]
        pub struct $ty {
            pub n_estimators: usize,
            pub criterion: String,
            pub max_depth: Option<usize>,
            pub min_samples_split: usize,
            pub min_samples_leaf: usize,
            pub max_features: String,
            pub max_leaf_nodes: Option<usize>,
            pub bootstrap: bool,
            pub max_samples: Option<f64>,
            pub oob_score: bool,
            pub n_jobs: i64,
            pub random_state: Option<u64>,
            /// `"auto"` (histograms from 10,000 rows), `"hist"` or `"exact"`.
            #[state(default)]
            pub tree_method: String,
            /// Bins per feature in histogram mode (2–255; 0 means 255).
            #[state(default)]
            pub max_bins: usize,
            pub trees: Vec<Tree>,
            pub oob_score_: Option<f64>,
            classes: Vec<f64>,
            n_features: Option<usize>,
        }
        impl Default for $ty {
            fn default() -> Self {
                $ty {
                    n_estimators: 100,
                    criterion: if $classifier { "gini".into() } else { "squared_error".into() },
                    max_depth: None,
                    min_samples_split: 2,
                    min_samples_leaf: 1,
                    max_features: if $classifier { "sqrt".into() } else { "all".into() },
                    max_leaf_nodes: None,
                    bootstrap: !$extra,
                    max_samples: None,
                    oob_score: false,
                    n_jobs: -1,
                    random_state: Some(0),
                    tree_method: "auto".into(),
                    max_bins: crate::binning::MAX_BINS,
                    trees: vec![],
                    oob_score_: None,
                    classes: vec![],
                    n_features: None,
                }
            }
        }
        impl $ty {
            pub fn new(n_estimators: usize) -> Self {
                $ty { n_estimators, ..Default::default() }
            }
            fn tree_params(&self) -> TreeParams {
                TreeParams {
                    criterion: self.criterion.clone(),
                    splitter: if $extra { "random".into() } else { "best".into() },
                    max_depth: self.max_depth,
                    min_samples_split: self.min_samples_split,
                    min_samples_leaf: self.min_samples_leaf,
                    max_features: self.max_features.clone(),
                    min_impurity_decrease: 0.0,
                    max_leaf_nodes: self.max_leaf_nodes,
                    ccp_alpha: 0.0,
                }
            }
            pub(crate) fn from_trees(trees: Vec<Tree>, classes: Vec<f64>, n_features: usize) -> Self {
                $ty { trees, classes, n_features: Some(n_features), ..Default::default() }
            }
            /// Row-by-row reference for `raw_batch` (kept for tests).
            #[allow(dead_code)]
            fn raw(&self, row: &[f64]) -> Vec<f64> {
                let mut acc = vec![0.0; self.trees[0].nodes[0].value.len()];
                for t in &self.trees {
                    for (a, v) in acc.iter_mut().zip(t.predict_row(row)) {
                        *a += v;
                    }
                }
                acc.iter_mut().for_each(|a| *a /= self.trees.len() as f64);
                acc
            }
            /// Batched `raw` for every row of `x` (row-major `[n, k]`). Row blocks run in
            /// parallel; inside a block the loop is tree-major so each tree's nodes stay in
            /// cache. Per-row summation order matches `raw`, so results are identical.
            fn raw_batch(&self, x: &Matrix) -> Vec<f64> {
                const BLOCK: usize = 256;
                let k = self.trees[0].nodes[0].value.len();
                let n = x.nrows();
                let threads = if n * self.trees.len() > 50_000 {
                    resolve_n_jobs(self.n_jobs)
                } else {
                    1
                };
                let inv = self.trees.len() as f64;
                par_range(n.div_ceil(BLOCK), threads, |b| {
                    let (s, e) = (b * BLOCK, ((b + 1) * BLOCK).min(n));
                    let mut acc = vec![0.0; (e - s) * k];
                    for t in &self.trees {
                        for r in s..e {
                            let v = t.predict_row(x.row(r));
                            acc[(r - s) * k..(r - s + 1) * k]
                                .iter_mut()
                                .zip(v)
                                .for_each(|(a, b)| *a += b);
                        }
                    }
                    acc.iter_mut().for_each(|a| *a /= inv);
                    acc
                })
                .concat()
            }
        }
        hyper_params!($ty, $name; n_estimators: usize, criterion: string, max_depth: opt_usize, min_samples_split: usize, min_samples_leaf: usize, max_features: string, max_leaf_nodes: opt_usize, bootstrap: bool, max_samples: opt_f64, oob_score: bool, n_jobs: i64, random_state: opt_u64, tree_method: string, max_bins: usize);
        impl Estimator for $ty {
            fn name(&self) -> &'static str {
                $name
            }
            fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
                let n = x.nrows();
                let (classes, enc) = if $classifier { prepare_classification_allow_nan(x, y)? } else { check_xy_allow_nan(x, y)?; (vec![], vec![]) };
                let target = if $classifier { Target::Class { y: &enc, k: classes.len() } } else { Target::Reg { y } };
                let params = self.tree_params();
                let base = Rng::from_option(self.random_state);
                let n_draw = self.max_samples.map(|f| ((f * n as f64).round() as usize).clamp(1, n)).unwrap_or(n);
                let bootstrap = self.bootstrap;
                // bin once; every tree reads the same 1-byte columns
                let max_bins = crate::binning::resolve_max_bins(self.max_bins)?;
                let hist = crate::binning::resolve_tree_method(&self.tree_method, n, params.splitter != "random" && params.criterion != "absolute_error")?;
                let binned = hist.then(|| crate::binning::BinnedMatrix::new(x, max_bins));
                // random thresholds: every tree reads the same column-by-column copy
                let random = params.splitter == "random" && params.criterion != "absolute_error";
                let columns = random.then(|| x.transpose());
                let jobs = resolve_n_jobs(self.n_jobs);
                // spare threads (fewer trees than cores) go to histogram building inside each tree
                let inner = (jobs / self.n_estimators.max(1)).max(1);
                let results: Vec<Result<(Tree, Vec<bool>)>> = par_range(self.n_estimators, jobs, |t| {
                    let mut rng = base.fork(t as u64 + 1);
                    let mut w = vec![0.0; n];
                    if bootstrap {
                        for _ in 0..n_draw {
                            w[rng.gen_range(n)] += 1.0;
                        }
                    } else {
                        w.iter_mut().for_each(|v| *v = 1.0);
                    }
                    let in_bag: Vec<bool> = w.iter().map(|v| *v > 0.0).collect();
                    let idx: Vec<usize> = (0..n).filter(|&i| in_bag[i]).collect();
                    let tree = match &columns {
                        Some(c) => Tree::grow_random(x, c, &target, &w, idx, &params, &mut rng),
                        None => Tree::build_with(x, binned.as_ref(), inner, &target, &w, idx, &params, &mut rng)?,
                    };
                    Ok((tree, in_bag))
                });
                let mut trees = Vec::with_capacity(self.n_estimators);
                let mut bags = Vec::with_capacity(self.n_estimators);
                for r in results {
                    let (t, b) = r?;
                    trees.push(t);
                    bags.push(b);
                }
                self.trees = trees;
                self.classes = classes;
                self.n_features = Some(x.ncols());
                self.oob_score_ = None;
                if self.oob_score && self.bootstrap {
                    let (mut correct, mut sse, mut cnt) = (0.0, 0.0, 0.0);
                    let mean_y = y.iter().sum::<f64>() / n as f64;
                    let mut sst = 0.0;
                    for i in 0..n {
                        let mut acc: Option<Vec<f64>> = None;
                        let mut m = 0.0;
                        for (t, b) in self.trees.iter().zip(&bags) {
                            if !b[i] {
                                let v = t.predict_row(x.row(i));
                                let a = acc.get_or_insert_with(|| vec![0.0; v.len()]);
                                a.iter_mut().zip(v).for_each(|(p, q)| *p += q);
                                m += 1.0;
                            }
                        }
                        if let Some(a) = acc {
                            cnt += 1.0;
                            if $classifier {
                                correct += f64::from(argmax(&a) == enc[i]);
                            } else {
                                sse += (a[0] / m - y[i]).powi(2);
                                sst += (y[i] - mean_y).powi(2);
                            }
                        }
                    }
                    if cnt > 0.0 {
                        self.oob_score_ = Some(if $classifier { correct / cnt } else { 1.0 - sse / sst.max(1e-300) });
                    }
                }
                Ok(())
            }
            fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
                check_fitted_predict_allow_nan(x, self.n_features, $name)?;
                let k = self.trees[0].nodes[0].value.len();
                Ok(self
                    .raw_batch(x)
                    .chunks(k)
                    .map(|v| if $classifier { self.classes[argmax(v)] } else { v[0] })
                    .collect())
            }
            fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
                if !$classifier {
                    return Err(DsmlError::unsupported("regressors have no predict_proba"));
                }
                check_fitted_predict_allow_nan(x, self.n_features, $name)?;
                let k = self.trees[0].nodes[0].value.len();
                Matrix::from_vec(x.nrows(), k, self.raw_batch(x))
            }
            fn classes(&self) -> &[f64] {
                &self.classes
            }
            fn is_classifier(&self) -> bool {
                $classifier
            }
            fn feature_importances(&self) -> Option<Vec<f64>> {
                let d = self.n_features?;
                let mut imp = vec![0.0; d];
                for t in &self.trees {
                    imp.iter_mut().zip(&t.importances).for_each(|(a, b)| *a += b);
                }
                let s: f64 = imp.iter().sum();
                if s > 0.0 {
                    imp.iter_mut().for_each(|v| *v /= s);
                }
                Some(imp)
            }
            fn n_features_in(&self) -> Option<usize> {
                self.n_features
            }
            estimator_common!(Estimator);
        }
    };
}

forest!(
    RandomForestClassifier,
    "RandomForestClassifier",
    true,
    false
);
forest!(RandomForestRegressor, "RandomForestRegressor", false, false);
forest!(ExtraTreesClassifier, "ExtraTreesClassifier", true, true);
forest!(ExtraTreesRegressor, "ExtraTreesRegressor", false, true);

// ================================================================ Bagging
/// Bagging meta-estimator around any base estimator (row bootstrap + feature subsampling).
#[derive(Clone, dsml_derive::State)]
pub struct BaggingModel {
    pub base: Box<dyn Estimator>,
    pub n_estimators: usize,
    pub max_samples: f64,
    pub max_features: f64,
    pub bootstrap: bool,
    pub random_state: Option<u64>,
    pub n_jobs: i64,
    members: Vec<(Box<dyn Estimator>, Vec<usize>)>,
    classes: Vec<f64>,
    n_features: Option<usize>,
}
impl BaggingModel {
    pub fn new(base: Box<dyn Estimator>, n_estimators: usize) -> Self {
        BaggingModel {
            base,
            n_estimators,
            max_samples: 1.0,
            max_features: 1.0,
            bootstrap: true,
            random_state: Some(0),
            n_jobs: -1,
            members: vec![],
            classes: vec![],
            n_features: None,
        }
    }
}
hyper_params!(BaggingModel, "Bagging"; n_estimators: usize, max_samples: f64, max_features: f64, bootstrap: bool, random_state: opt_u64, n_jobs: i64);
impl Estimator for BaggingModel {
    fn name(&self) -> &'static str {
        if self.base.is_classifier() {
            "BaggingClassifier"
        } else {
            "BaggingRegressor"
        }
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        dsml_core::validation::check_xy(x, y)?;
        let (n, d) = x.shape();
        if self.base.is_classifier() {
            self.classes = dsml_core::validation::check_classification_targets(y)?;
        }
        let ns = ((self.max_samples * n as f64).round() as usize).clamp(1, n);
        let nf = ((self.max_features * d as f64).round() as usize).clamp(1, d);
        let rng0 = Rng::from_option(self.random_state);
        let base = &self.base;
        let bootstrap = self.bootstrap;
        let res: Vec<Result<(Box<dyn Estimator>, Vec<usize>)>> =
            par_range(self.n_estimators, resolve_n_jobs(self.n_jobs), |t| {
                let mut rng = rng0.fork(t as u64 + 7);
                let rows: Vec<usize> = if bootstrap {
                    (0..ns).map(|_| rng.gen_range(n)).collect()
                } else {
                    rng.sample_without_replacement(n, ns)
                };
                let mut feats = if nf < d {
                    rng.sample_without_replacement(d, nf)
                } else {
                    (0..d).collect()
                };
                feats.sort_unstable();
                let xs = x.select_rows(&rows).select_cols(&feats);
                let ys: Vec<f64> = rows.iter().map(|&i| y[i]).collect();
                let mut m = base.box_clone();
                m.fit(&xs, &ys)?;
                Ok((m, feats))
            });
        self.members = res.into_iter().collect::<Result<_>>()?;
        self.n_features = Some(d);
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        if self.base.is_classifier() {
            return Ok(proba_to_labels(&self.predict_proba(x)?, &self.classes));
        }
        let mut acc = vec![0.0; x.nrows()];
        for (m, f) in &self.members {
            for (a, p) in acc.iter_mut().zip(m.predict(&x.select_cols(f))?) {
                *a += p;
            }
        }
        Ok(acc
            .into_iter()
            .map(|v| v / self.members.len() as f64)
            .collect())
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted_predict(x, self.n_features, self.name())?;
        let k = self.classes.len();
        let mut acc = Matrix::zeros(x.nrows(), k);
        for (m, f) in &self.members {
            let xs = x.select_cols(f);
            match m.predict_proba(&xs) {
                Ok(p) => {
                    for (j, c) in m.classes().iter().enumerate() {
                        let col = self
                            .classes
                            .iter()
                            .position(|v| v == c)
                            .expect("class subset");
                        for r in 0..x.nrows() {
                            acc.set(r, col, acc.get(r, col) + p.get(r, j));
                        }
                    }
                }
                Err(_) => {
                    for (r, p) in m.predict(&xs)?.into_iter().enumerate() {
                        let col = self
                            .classes
                            .iter()
                            .position(|v| *v == p)
                            .expect("known class");
                        acc.set(r, col, acc.get(r, col) + 1.0);
                    }
                }
            }
        }
        Ok(acc.scale(1.0 / self.members.len() as f64))
    }
    fn classes(&self) -> &[f64] {
        &self.classes
    }
    fn is_classifier(&self) -> bool {
        self.base.is_classifier()
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    estimator_common!(Estimator);
}

// ================================================================ AdaBoost
/// Bins `X` once for AdaBoost's base trees when it is large enough for histogram
/// splits to pay off (the `tree_method="auto"` rule of the decision trees).
fn boosting_bins(x: &Matrix) -> Result<(Option<crate::binning::BinnedMatrix>, usize)> {
    let hist = crate::binning::resolve_tree_method("auto", x.nrows(), true)?;
    Ok((
        hist.then(|| crate::binning::BinnedMatrix::new(x, crate::binning::MAX_BINS)),
        dsml_core::parallel::default_threads(),
    ))
}

/// AdaBoost classifier (SAMME) over weighted decision trees (stumps by default).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct AdaBoostClassifier {
    pub n_estimators: usize,
    pub learning_rate: f64,
    pub max_depth: usize,
    pub random_state: Option<u64>,
    pub estimators: Vec<Tree>,
    pub estimator_weights: Vec<f64>,
    classes: Vec<f64>,
    n_features: Option<usize>,
}
impl Default for AdaBoostClassifier {
    fn default() -> Self {
        AdaBoostClassifier {
            n_estimators: 50,
            learning_rate: 1.0,
            max_depth: 1,
            random_state: Some(0),
            estimators: vec![],
            estimator_weights: vec![],
            classes: vec![],
            n_features: None,
        }
    }
}
hyper_params!(AdaBoostClassifier, "AdaBoostClassifier"; n_estimators: usize, learning_rate: f64, max_depth: usize, random_state: opt_u64);
impl AdaBoostClassifier {
    fn votes(&self, x: &Matrix) -> Matrix {
        let k = self.classes.len();
        let mut v = Matrix::zeros(x.nrows(), k);
        for (t, a) in self.estimators.iter().zip(&self.estimator_weights) {
            for (r, row) in x.rows_iter().enumerate() {
                let c = argmax(t.predict_row(row));
                v.set(r, c, v.get(r, c) + a);
            }
        }
        v
    }
}
impl Estimator for AdaBoostClassifier {
    fn name(&self) -> &'static str {
        "AdaBoostClassifier"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let (classes, enc) = prepare_classification(x, y)?;
        let n = x.nrows();
        let k = classes.len() as f64;
        let mut w = vec![1.0 / n as f64; n];
        let mut rng = Rng::from_option(self.random_state);
        let params = TreeParams {
            max_depth: Some(self.max_depth),
            ..crate::tree::DecisionTreeClassifier::new().params()
        };
        // bin X once; large nodes then split from histograms (tree_method="auto")
        let (binned, threads) = boosting_bins(x)?;
        self.estimators.clear();
        self.estimator_weights.clear();
        for _ in 0..self.n_estimators {
            let t = Tree::build_with(
                x,
                binned.as_ref(),
                threads,
                &Target::Class {
                    y: &enc,
                    k: classes.len(),
                },
                &w,
                (0..n).collect(),
                &params,
                &mut rng,
            )?;
            let pred: Vec<usize> = x.rows_iter().map(|r| argmax(t.predict_row(r))).collect();
            let err: f64 = (0..n)
                .filter(|&i| pred[i] != enc[i])
                .map(|i| w[i])
                .sum::<f64>()
                / w.iter().sum::<f64>();
            if err <= 1e-12 {
                self.estimators.push(t);
                self.estimator_weights.push(1.0);
                break;
            }
            if err >= 1.0 - 1.0 / k {
                if self.estimators.is_empty() {
                    return Err(DsmlError::Convergence(
                        "AdaBoost: base estimator is no better than chance".into(),
                    ));
                }
                break;
            }
            let alpha = self.learning_rate * (((1.0 - err) / err).ln() + (k - 1.0).ln());
            for i in 0..n {
                if pred[i] != enc[i] {
                    w[i] *= alpha.exp();
                }
            }
            let s: f64 = w.iter().sum();
            w.iter_mut().for_each(|v| *v /= s);
            self.estimators.push(t);
            self.estimator_weights.push(alpha);
        }
        self.classes = classes;
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(proba_to_labels(&self.votes(x), &self.classes))
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted_predict(x, self.n_features, self.name())?;
        let total: f64 = self.estimator_weights.iter().sum();
        let mut v = self
            .votes(x)
            .scale(1.0 / total.max(1e-300) / (self.classes.len() as f64 - 1.0).max(1.0));
        softmax_rows(&mut v);
        Ok(v)
    }
    fn classes(&self) -> &[f64] {
        &self.classes
    }
    fn is_classifier(&self) -> bool {
        true
    }
    fn feature_importances(&self) -> Option<Vec<f64>> {
        let d = self.n_features?;
        let mut imp = vec![0.0; d];
        let tot: f64 = self.estimator_weights.iter().sum();
        for (t, a) in self.estimators.iter().zip(&self.estimator_weights) {
            imp.iter_mut()
                .zip(&t.importances)
                .for_each(|(p, q)| *p += a * q / tot);
        }
        Some(imp)
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    estimator_common!(Estimator);
}

/// AdaBoost.R2 regressor (linear loss) over weighted regression trees.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct AdaBoostRegressor {
    pub n_estimators: usize,
    pub learning_rate: f64,
    pub max_depth: usize,
    pub random_state: Option<u64>,
    estimators: Vec<Tree>,
    weights: Vec<f64>,
    n_features: Option<usize>,
}
impl Default for AdaBoostRegressor {
    fn default() -> Self {
        AdaBoostRegressor {
            n_estimators: 50,
            learning_rate: 1.0,
            max_depth: 3,
            random_state: Some(0),
            estimators: vec![],
            weights: vec![],
            n_features: None,
        }
    }
}
hyper_params!(AdaBoostRegressor, "AdaBoostRegressor"; n_estimators: usize, learning_rate: f64, max_depth: usize, random_state: opt_u64);
impl Estimator for AdaBoostRegressor {
    fn name(&self) -> &'static str {
        "AdaBoostRegressor"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        prepare_regression(x, y)?;
        let n = x.nrows();
        let mut w = vec![1.0 / n as f64; n];
        let mut rng = Rng::from_option(self.random_state);
        let params = TreeParams {
            max_depth: Some(self.max_depth),
            ..crate::tree::DecisionTreeRegressor::new().params()
        };
        let (binned, threads) = boosting_bins(x)?;
        self.estimators.clear();
        self.weights.clear();
        for _ in 0..self.n_estimators {
            // weighted bootstrap sample (as in the original R2 algorithm)
            let mut cnt = vec![0.0; n];
            for i in rng.weighted_indices(&w, n) {
                cnt[i] += 1.0;
            }
            let idx: Vec<usize> = (0..n).filter(|&i| cnt[i] > 0.0).collect();
            let t = Tree::build_with(
                x,
                binned.as_ref(),
                threads,
                &Target::Reg { y },
                &cnt,
                idx,
                &params,
                &mut rng,
            )?;
            let err: Vec<f64> = x
                .rows_iter()
                .zip(y)
                .map(|(r, t_)| (t.predict_row(r)[0] - t_).abs())
                .collect();
            let mx = err.iter().cloned().fold(0.0, f64::max);
            if mx == 0.0 {
                self.estimators.push(t);
                self.weights.push(1.0);
                break;
            }
            let l: Vec<f64> = err.iter().map(|e| e / mx).collect();
            let lbar: f64 = l.iter().zip(&w).map(|(a, b)| a * b).sum();
            if lbar >= 0.5 {
                if self.estimators.is_empty() {
                    self.estimators.push(t);
                    self.weights.push(1.0);
                }
                break;
            }
            let beta = lbar / (1.0 - lbar);
            for i in 0..n {
                w[i] *= beta.powf((1.0 - l[i]) * self.learning_rate);
            }
            let s: f64 = w.iter().sum();
            w.iter_mut().for_each(|v| *v /= s);
            self.estimators.push(t);
            self.weights.push(self.learning_rate * (1.0 / beta).ln());
        }
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        let half: f64 = self.weights.iter().sum::<f64>() / 2.0;
        Ok(x.rows_iter()
            .map(|r| {
                let mut p: Vec<(f64, f64)> = self
                    .estimators
                    .iter()
                    .zip(&self.weights)
                    .map(|(t, w)| (t.predict_row(r)[0], *w))
                    .collect();
                p.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite"));
                let mut acc = 0.0;
                for (v, w) in &p {
                    acc += w;
                    if acc >= half {
                        return *v;
                    }
                }
                p.last().map(|v| v.0).unwrap_or(0.0)
            })
            .collect())
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    estimator_common!(Estimator);
}

// ================================================================ Gradient boosting
/// Below this many rows, flattening the trees costs more than it saves.
const FLATTEN_MIN_ROWS: usize = 16;

/// A tree with one output, packed for predicting many rows: every row takes as many steps as the
/// tree is deep (leaves lead to themselves), so there are no branches to mispredict.
struct FlatTree {
    nodes: Vec<FlatStep>,
    values: Vec<f64>,
    depth: usize,
}

struct FlatStep {
    threshold: f64,
    feature: u32,
    /// Where `x <= threshold` or NaN goes, then where `x > threshold` goes.
    next: [u32; 2],
}

impl FlatTree {
    fn new(t: &Tree) -> Self {
        let step = |(i, n): (usize, &crate::tree::Node)| {
            let leaf = n.is_leaf();
            FlatStep {
                threshold: n.threshold,
                feature: if leaf { 0 } else { n.feature as u32 },
                next: if leaf {
                    [i as u32; 2]
                } else {
                    [n.left as u32, n.right as u32]
                },
            }
        };
        FlatTree {
            nodes: t.nodes.iter().enumerate().map(step).collect(),
            values: t.nodes.iter().map(|n| n.value[0]).collect(),
            depth: t.depth(),
        }
    }
    #[inline]
    fn predict(&self, x: &[f64]) -> f64 {
        let mut i = 0;
        for _ in 0..self.depth {
            let n = &self.nodes[i];
            i = n.next[usize::from(x[n.feature as usize] > n.threshold)] as usize;
        }
        self.values[i]
    }
}

macro_rules! gbm {
    ($ty:ident, $name:expr, $classifier:expr, $loss:expr) => {
        /// Gradient boosted regression trees (Friedman), with optional subsampling
        /// (stochastic GB) and validation-based early stopping.
        #[derive(Clone, Debug, dsml_derive::State)]
        pub struct $ty {
            pub loss: String,
            pub n_estimators: usize,
            pub learning_rate: f64,
            pub max_depth: usize,
            pub min_samples_leaf: usize,
            pub subsample: f64,
            pub max_features: String,
            pub alpha: f64,
            pub n_iter_no_change: Option<usize>,
            pub validation_fraction: f64,
            pub random_state: Option<u64>,
            /// `"auto"` (histograms from 10,000 rows), `"hist"` or `"exact"`.
            #[state(default)]
            pub tree_method: String,
            /// Bins per feature in histogram mode (2–255; 0 means 255).
            #[state(default)]
            pub max_bins: usize,
            /// stages × trees-per-stage
            pub stages: Vec<Vec<Tree>>,
            pub init_: Vec<f64>,
            pub train_score_: Vec<f64>,
            classes: Vec<f64>,
            n_features: Option<usize>,
        }
        impl Default for $ty {
            fn default() -> Self {
                $ty {
                    loss: $loss.into(),
                    n_estimators: 100,
                    learning_rate: 0.1,
                    max_depth: 3,
                    min_samples_leaf: 1,
                    subsample: 1.0,
                    max_features: "all".into(),
                    alpha: 0.9,
                    n_iter_no_change: None,
                    validation_fraction: 0.1,
                    random_state: Some(0),
                    tree_method: "auto".into(),
                    max_bins: crate::binning::MAX_BINS,
                    stages: vec![],
                    init_: vec![],
                    train_score_: vec![],
                    classes: vec![],
                    n_features: None,
                }
            }
        }
        hyper_params!($ty, $name; loss: string, n_estimators: usize, learning_rate: f64, max_depth: usize, min_samples_leaf: usize, subsample: f64, max_features: string, alpha: f64, n_iter_no_change: opt_usize, validation_fraction: f64, random_state: opt_u64, tree_method: string, max_bins: usize);
        impl $ty {
            pub fn new(n_estimators: usize, learning_rate: f64) -> Self {
                $ty { n_estimators, learning_rate, ..Default::default() }
            }
            /// Raw additive scores F(x) (one column per tree-per-stage).
            pub fn raw_predict(&self, x: &Matrix) -> Matrix {
                let k = self.init_.len();
                let n = x.nrows();
                if n < FLATTEN_MIN_ROWS {
                    let mut f = Matrix::from_fn(n, k, |_, c| self.init_[c]);
                    for (c, t) in self.stages.iter().flat_map(|st| st.iter().enumerate()) {
                        for (r, row) in x.rows_iter().enumerate() {
                            f[(r, c)] += self.learning_rate * t.predict_row(row)[0];
                        }
                    }
                    return f;
                }
                // blocks of rows in parallel; every row adds the trees in order
                const BLOCK: usize = 256;
                let trees: Vec<(usize, FlatTree)> = self.stages.iter().flat_map(|st| st.iter().map(FlatTree::new).enumerate()).collect();
                let block = |b: usize| {
                    let rows = b * BLOCK..((b + 1) * BLOCK).min(n);
                    let mut f: Vec<f64> = rows.clone().flat_map(|_| self.init_.iter().copied()).collect();
                    for (c, t) in &trees {
                        for (r, f) in rows.clone().zip(f.chunks_exact_mut(k)) {
                            f[*c] += self.learning_rate * t.predict(x.row(r));
                        }
                    }
                    f
                };
                // starting a thread must pay for itself
                let threads = dsml_core::parallel::default_threads().min(n * trees.len() / 100_000);
                let blocks = dsml_core::parallel::par_range(n.div_ceil(BLOCK), threads, block);
                Matrix::from_vec(n, k, blocks.concat()).expect("one value per row and output")
            }
            /// Predictions after each boosting stage (`staged_predict`).
            pub fn n_stages(&self) -> usize {
                self.stages.len()
            }
        }
        impl Estimator for $ty {
            fn name(&self) -> &'static str {
                $name
            }
            fn fit(&mut self, x_all: &Matrix, y_all: &[f64]) -> Result<()> {
                let (classes, enc_all) = if $classifier { prepare_classification_allow_nan(x_all, y_all)? } else { check_xy_allow_nan(x_all, y_all)?; (vec![], vec![]) };
                let mut rng = Rng::from_option(self.random_state);
                // optional validation split for early stopping
                let n_all = x_all.nrows();
                let (tr, va): (Vec<usize>, Vec<usize>) = if self.n_iter_no_change.is_some() {
                    let p = rng.permutation(n_all);
                    let nv = ((self.validation_fraction * n_all as f64) as usize).clamp(1, n_all - 1);
                    (p[nv..].to_vec(), p[..nv].to_vec())
                } else {
                    ((0..n_all).collect(), vec![])
                };
                let x = x_all.select_rows(&tr);
                let y: Vec<f64> = tr.iter().map(|&i| y_all[i]).collect();
                let enc: Vec<usize> = if $classifier { tr.iter().map(|&i| enc_all[i]).collect() } else { vec![] };
                let n = x.nrows();
                let k = if $classifier { if classes.len() == 2 { 1 } else { classes.len() } } else { 1 };
                // initial raw predictions
                self.init_ = if $classifier {
                    if k == 1 {
                        let p = (enc.iter().filter(|v| **v == 1).count() as f64 / n as f64).clamp(1e-6, 1.0 - 1e-6);
                        vec![(p / (1.0 - p)).ln()]
                    } else {
                        (0..k).map(|c| (enc.iter().filter(|v| **v == c).count() as f64 / n as f64).max(1e-6).ln()).collect()
                    }
                } else {
                    match self.loss.as_str() {
                        "absolute_error" | "huber" => vec![dsml_numerical::stats::median(&y)],
                        "quantile" => vec![dsml_numerical::stats::quantile(&y, self.alpha)],
                        _ => vec![y.iter().sum::<f64>() / n as f64],
                    }
                };
                self.classes = classes.clone();
                self.stages.clear();
                self.train_score_.clear();
                let mut f = Matrix::from_fn(n, k, |_, c| self.init_[c]);
                let tp = TreeParams { criterion: "friedman_mse".into(), max_depth: Some(self.max_depth), min_samples_leaf: self.min_samples_leaf, max_features: self.max_features.clone(), ..crate::tree::DecisionTreeRegressor::new().params() };
                let max_bins = crate::binning::resolve_max_bins(self.max_bins)?;
                let binned = crate::binning::resolve_tree_method(&self.tree_method, n, true)?.then(|| crate::binning::BinnedMatrix::new(&x, max_bins));
                let threads = dsml_core::parallel::default_threads();
                let xv = x_all.select_rows(&va);
                let yv: Vec<f64> = va.iter().map(|&i| y_all[i]).collect();
                let mut best_val = f64::INFINITY;
                let mut since_best = 0;
                for _ in 0..self.n_estimators {
                    let sample: Vec<usize> = if self.subsample < 1.0 { let m = ((self.subsample * n as f64) as usize).max(1); let mut s = rng.sample_without_replacement(n, m); s.sort_unstable(); s } else { (0..n).collect() };
                    let mut w = vec![0.0; n];
                    sample.iter().for_each(|&i| w[i] = 1.0);
                    // probabilities for classification
                    let probs: Option<Matrix> = if $classifier {
                        let mut p = f.clone();
                        if k == 1 {
                            p.map_inplace(dsml_numerical::special::sigmoid);
                        } else {
                            softmax_rows(&mut p);
                        }
                        Some(p)
                    } else {
                        None
                    };
                    // huber delta from residual quantile
                    let huber_delta = if self.loss == "huber" { dsml_numerical::stats::quantile(&(0..n).map(|i| (y[i] - f.get(i, 0)).abs()).collect::<Vec<_>>(), self.alpha) } else { 0.0 };
                    let mut stage = Vec::with_capacity(k);
                    for c in 0..k {
                        let resid: Vec<f64> = (0..n)
                            .map(|i| {
                                if let Some(p) = &probs {
                                    let yi = if k == 1 { enc[i] as f64 } else { f64::from(enc[i] == c) };
                                    yi - p.get(i, c)
                                } else {
                                    let r = y[i] - f.get(i, 0);
                                    match self.loss.as_str() {
                                        "absolute_error" => r.signum(),
                                        "huber" => if r.abs() <= huber_delta { r } else { huber_delta * r.signum() },
                                        "quantile" => if r > 0.0 { self.alpha } else { self.alpha - 1.0 },
                                        _ => r,
                                    }
                                }
                            })
                            .collect();
                        let mut t = Tree::build_with(&x, binned.as_ref(), threads, &Target::Reg { y: &resid }, &w, sample.clone(), &tp, &mut rng)?;
                        // line search: optimal leaf values per loss
                        let mut members: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
                        for &i in &sample {
                            members.entry(t.apply_row(x.row(i))).or_default().push(i);
                        }
                        for (leaf, idx) in members {
                            let v = if let Some(p) = &probs {
                                let num: f64 = idx.iter().map(|&i| resid[i]).sum();
                                let den: f64 = idx.iter().map(|&i| { let pi = p.get(i, c); pi * (1.0 - pi) }).sum();
                                let scale = if k == 1 { 1.0 } else { (k as f64 - 1.0) / k as f64 };
                                if den.abs() < 1e-150 { 0.0 } else { scale * num / den }
                            } else {
                                let raw: Vec<f64> = idx.iter().map(|&i| y[i] - f.get(i, 0)).collect();
                                match self.loss.as_str() {
                                    "absolute_error" => dsml_numerical::stats::median(&raw),
                                    "quantile" => dsml_numerical::stats::quantile(&raw, self.alpha),
                                    "huber" => {
                                        let med = dsml_numerical::stats::median(&raw);
                                        med + raw.iter().map(|r| { let d = r - med; d.signum() * d.abs().min(huber_delta) }).sum::<f64>() / raw.len() as f64
                                    }
                                    _ => t.nodes[leaf].value[0],
                                }
                            };
                            t.nodes[leaf].value[0] = v;
                        }
                        for i in 0..n {
                            f.set(i, c, f.get(i, c) + self.learning_rate * t.predict_row(x.row(i))[0]);
                        }
                        stage.push(t);
                    }
                    self.stages.push(stage);
                    // training loss
                    let loss = (0..n)
                        .map(|i| if $classifier { if k == 1 { let p = dsml_numerical::special::sigmoid(f.get(i, 0)).clamp(1e-15, 1.0 - 1e-15); -(enc[i] as f64 * p.ln() + (1.0 - enc[i] as f64) * (1.0 - p).ln()) } else { dsml_numerical::special::logsumexp(f.row(i)) - f.get(i, enc[i]) } } else { (y[i] - f.get(i, 0)).powi(2) })
                        .sum::<f64>()
                        / n as f64;
                    self.train_score_.push(loss);
                    if let Some(patience) = self.n_iter_no_change {
                        let fv = self.raw_predict(&xv);
                        let vl = if $classifier {
                            let mut s = 0.0;
                            for (i, yv_i) in yv.iter().enumerate() {
                                let ci = self.classes.iter().position(|c| c == yv_i).unwrap_or(0);
                                s += if k == 1 { let p = dsml_numerical::special::sigmoid(fv.get(i, 0)).clamp(1e-15, 1.0 - 1e-15); -(if ci == 1 { p.ln() } else { (1.0 - p).ln() }) } else { dsml_numerical::special::logsumexp(fv.row(i)) - fv.get(i, ci) };
                            }
                            s / yv.len() as f64
                        } else {
                            yv.iter().enumerate().map(|(i, t)| (t - fv.get(i, 0)).powi(2)).sum::<f64>() / yv.len() as f64
                        };
                        if vl < best_val - 1e-7 {
                            best_val = vl;
                            since_best = 0;
                        } else {
                            since_best += 1;
                            if since_best >= patience {
                                let keep = self.stages.len() - since_best;
                                self.stages.truncate(keep.max(1));
                                break;
                            }
                        }
                    }
                }
                self.n_features = Some(x_all.ncols());
                Ok(())
            }
            fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
                check_fitted_predict_allow_nan(x, self.n_features, $name)?;
                if $classifier {
                    return Ok(proba_to_labels(&self.predict_proba(x)?, &self.classes));
                }
                Ok(self.raw_predict(x).col(0))
            }
            fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
                if !$classifier {
                    return Err(DsmlError::unsupported("regressors have no predict_proba"));
                }
                check_fitted_predict_allow_nan(x, self.n_features, $name)?;
                let f = self.raw_predict(x);
                if self.init_.len() == 1 {
                    Ok(Matrix::from_fn(x.nrows(), 2, |r, c| { let p = dsml_numerical::special::sigmoid(f.get(r, 0)); if c == 1 { p } else { 1.0 - p } }))
                } else {
                    let mut p = f;
                    softmax_rows(&mut p);
                    Ok(p)
                }
            }
            fn decision_function(&self, x: &Matrix) -> Result<Vec<f64>> {
                check_fitted_predict_allow_nan(x, self.n_features, $name)?;
                Ok(self.raw_predict(x).col(0))
            }
            fn classes(&self) -> &[f64] {
                &self.classes
            }
            fn is_classifier(&self) -> bool {
                $classifier
            }
            fn feature_importances(&self) -> Option<Vec<f64>> {
                let d = self.n_features?;
                let mut imp = vec![0.0; d];
                for st in &self.stages {
                    for t in st {
                        imp.iter_mut().zip(&t.importances).for_each(|(a, b)| *a += b);
                    }
                }
                let s: f64 = imp.iter().sum();
                if s > 0.0 {
                    imp.iter_mut().for_each(|v| *v /= s);
                }
                Some(imp)
            }
            fn n_features_in(&self) -> Option<usize> {
                self.n_features
            }
            estimator_common!(Estimator);
        }
    };
}

gbm!(
    GradientBoostingClassifier,
    "GradientBoostingClassifier",
    true,
    "log_loss"
);
gbm!(
    GradientBoostingRegressor,
    "GradientBoostingRegressor",
    false,
    "squared_error"
);

// ================================================================ Voting
/// Voting ensemble over heterogeneous estimators (hard or soft voting / averaging).
#[derive(Clone, dsml_derive::State)]
pub struct VotingModel {
    pub estimators: Vec<(String, Box<dyn Estimator>)>,
    pub voting: String,
    pub weights: Option<Vec<f64>>,
    classes: Vec<f64>,
    classifier: bool,
    n_features: Option<usize>,
}
impl VotingModel {
    pub fn classifier(estimators: Vec<(String, Box<dyn Estimator>)>, voting: &str) -> Self {
        VotingModel {
            estimators,
            voting: voting.into(),
            weights: None,
            classes: vec![],
            classifier: true,
            n_features: None,
        }
    }
    pub fn regressor(estimators: Vec<(String, Box<dyn Estimator>)>) -> Self {
        VotingModel {
            estimators,
            voting: "mean".into(),
            weights: None,
            classes: vec![],
            classifier: false,
            n_features: None,
        }
    }
    fn w(&self) -> Vec<f64> {
        self.weights
            .clone()
            .unwrap_or_else(|| vec![1.0; self.estimators.len()])
    }
}
hyper_params!(VotingModel, "Voting"; voting: string);
impl Estimator for VotingModel {
    fn name(&self) -> &'static str {
        if self.classifier {
            "VotingClassifier"
        } else {
            "VotingRegressor"
        }
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        if self.estimators.is_empty() {
            return Err(DsmlError::invalid(
                "voting ensemble needs at least one estimator",
            ));
        }
        if self.classifier {
            self.classes = dsml_core::validation::check_classification_targets(y)?;
        }
        for (_, e) in self.estimators.iter_mut() {
            e.fit(x, y)?;
        }
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        let w = self.w();
        if !self.classifier {
            let tot: f64 = w.iter().sum();
            let mut acc = vec![0.0; x.nrows()];
            for ((_, e), wi) in self.estimators.iter().zip(&w) {
                acc.iter_mut()
                    .zip(e.predict(x)?)
                    .for_each(|(a, p)| *a += wi * p / tot);
            }
            return Ok(acc);
        }
        if self.voting == "soft" {
            return Ok(proba_to_labels(&self.predict_proba(x)?, &self.classes));
        }
        let mut votes = Matrix::zeros(x.nrows(), self.classes.len());
        for ((_, e), wi) in self.estimators.iter().zip(&w) {
            for (r, p) in e.predict(x)?.into_iter().enumerate() {
                let c = self
                    .classes
                    .iter()
                    .position(|v| *v == p)
                    .expect("known class");
                votes.set(r, c, votes.get(r, c) + wi);
            }
        }
        Ok(proba_to_labels(&votes, &self.classes))
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted_predict(x, self.n_features, self.name())?;
        let w = self.w();
        let tot: f64 = w.iter().sum();
        let mut acc = Matrix::zeros(x.nrows(), self.classes.len());
        for ((_, e), wi) in self.estimators.iter().zip(&w) {
            acc = acc.add(&e.predict_proba(x)?.scale(wi / tot))?;
        }
        Ok(acc)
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

// ================================================================ Stacking
/// Stacked generalisation: out-of-fold base predictions feed a final estimator.
#[derive(Clone, dsml_derive::State)]
pub struct StackingModel {
    pub estimators: Vec<(String, Box<dyn Estimator>)>,
    pub final_estimator: Box<dyn Estimator>,
    pub cv: usize,
    pub passthrough: bool,
    pub random_state: Option<u64>,
    classifier: bool,
    classes: Vec<f64>,
    n_features: Option<usize>,
}
impl StackingModel {
    pub fn new(
        estimators: Vec<(String, Box<dyn Estimator>)>,
        final_estimator: Box<dyn Estimator>,
    ) -> Self {
        let classifier = final_estimator.is_classifier();
        StackingModel {
            estimators,
            final_estimator,
            cv: 5,
            passthrough: false,
            random_state: Some(0),
            classifier,
            classes: vec![],
            n_features: None,
        }
    }
    fn meta_features(&self, models: &[&dyn Estimator], x: &Matrix) -> Result<Matrix> {
        let mut cols: Vec<Vec<f64>> = Vec::new();
        for m in models {
            if self.classifier {
                match m.predict_proba(x) {
                    Ok(p) => {
                        let start = if p.ncols() == 2 { 1 } else { 0 };
                        for c in start..p.ncols() {
                            cols.push(p.col(c));
                        }
                    }
                    Err(_) => cols.push(m.predict(x)?),
                }
            } else {
                cols.push(m.predict(x)?);
            }
        }
        if self.passthrough {
            for c in 0..x.ncols() {
                cols.push(x.col(c));
            }
        }
        let mut out = Matrix::zeros(x.nrows(), cols.len());
        for (j, c) in cols.iter().enumerate() {
            out.set_col(j, c);
        }
        Ok(out)
    }
}
hyper_params!(StackingModel, "Stacking"; cv: usize, passthrough: bool, random_state: opt_u64);
impl Estimator for StackingModel {
    fn name(&self) -> &'static str {
        if self.classifier {
            "StackingClassifier"
        } else {
            "StackingRegressor"
        }
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        dsml_core::validation::check_xy(x, y)?;
        if self.classifier {
            self.classes = dsml_core::validation::check_classification_targets(y)?;
        }
        let n = x.nrows();
        let k = self.cv.clamp(2, n);
        let perm = Rng::from_option(self.random_state).permutation(n);
        let mut meta: Option<Matrix> = None;
        for f in 0..k {
            let test: Vec<usize> = perm
                .iter()
                .enumerate()
                .filter(|(i, _)| i % k == f)
                .map(|(_, v)| *v)
                .collect();
            let train: Vec<usize> = perm
                .iter()
                .enumerate()
                .filter(|(i, _)| i % k != f)
                .map(|(_, v)| *v)
                .collect();
            let (xtr, xte) = (x.select_rows(&train), x.select_rows(&test));
            let ytr: Vec<f64> = train.iter().map(|&i| y[i]).collect();
            let mut fold_models: Vec<Box<dyn Estimator>> = Vec::new();
            for (_, e) in &self.estimators {
                let mut m = e.box_clone();
                m.fit(&xtr, &ytr)?;
                fold_models.push(m);
            }
            let refs: Vec<&dyn Estimator> = fold_models.iter().map(|m| m.as_ref()).collect();
            let mf = self.meta_features(&refs, &xte)?;
            let mm = meta.get_or_insert_with(|| Matrix::zeros(n, mf.ncols()));
            for (r, &i) in test.iter().enumerate() {
                mm.row_mut(i).copy_from_slice(mf.row(r));
            }
        }
        for (_, e) in self.estimators.iter_mut() {
            e.fit(x, y)?;
        }
        self.final_estimator.fit(&meta.expect("k >= 2"), y)?;
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        let refs: Vec<&dyn Estimator> = self.estimators.iter().map(|(_, m)| m.as_ref()).collect();
        self.final_estimator.predict(&self.meta_features(&refs, x)?)
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted_predict(x, self.n_features, self.name())?;
        let refs: Vec<&dyn Estimator> = self.estimators.iter().map(|(_, m)| m.as_ref()).collect();
        self.final_estimator
            .predict_proba(&self.meta_features(&refs, x)?)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::{LinearRegression, LogisticRegression};
    use crate::tree::DecisionTreeClassifier;

    fn clf_data(seed: u64) -> (Matrix, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let x = Matrix::from_fn(400, 4, |_, _| rng.normal());
        let y = x
            .rows_iter()
            .map(|r| {
                if r[0] * r[1] + 0.5 * r[2] > 0.0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        (x, y)
    }
    fn split(x: &Matrix, y: &[f64]) -> (Matrix, Vec<f64>, Matrix, Vec<f64>) {
        let tr: Vec<usize> = (0..300).collect();
        let te: Vec<usize> = (300..x.nrows()).collect();
        (
            x.select_rows(&tr),
            y[..300].to_vec(),
            x.select_rows(&te),
            y[300..].to_vec(),
        )
    }

    #[test]
    fn batched_forest_prediction_matches_row_by_row() {
        let (x, y) = clf_data(9);
        let big = Matrix::from_fn(3000, 4, |i, j| x.get(i % 400, j) + 0.01 * (i / 400) as f64);
        let mut rf = RandomForestClassifier {
            n_estimators: 30,
            random_state: Some(1),
            n_jobs: -1,
            ..Default::default()
        };
        rf.fit(&x, &y).unwrap();
        let proba = rf.predict_proba(&big).unwrap();
        for r in [0, 255, 256, 1999, 2999] {
            assert_eq!(proba.row(r), rf.raw(big.row(r)).as_slice());
        }
        let pred = rf.predict(&big).unwrap();
        assert!(pred
            .iter()
            .zip(proba.rows_iter())
            .all(|(p, pr)| *p == rf.classes[argmax(pr)]));
        let mut rr = RandomForestRegressor {
            n_estimators: 20,
            random_state: Some(2),
            ..Default::default()
        };
        rr.fit(&x, &y).unwrap();
        let p = rr.predict(&big).unwrap();
        for r in [0, 300, 2999] {
            assert_eq!(p[r], rr.raw(big.row(r))[0]);
        }
    }

    #[test]
    fn forests_and_boosting_classify_nonlinear_data() {
        let (x, y) = clf_data(0);
        let (xtr, ytr, xte, yte) = split(&x, &y);
        let mut rf = RandomForestClassifier::new(100);
        rf.oob_score = true;
        rf.fit(&xtr, &ytr).unwrap();
        let acc_rf = rf.score(&xte, &yte).unwrap();
        assert!(acc_rf > 0.8, "rf {acc_rf}");
        assert!(rf.oob_score_.unwrap() > 0.75);
        let imp = rf.feature_importances().unwrap();
        assert!(imp[3] < imp[0] && imp[3] < imp[1], "{imp:?}");
        let mut et = ExtraTreesClassifier::new(100);
        et.fit(&xtr, &ytr).unwrap();
        assert!(et.score(&xte, &yte).unwrap() > 0.8);
        let mut gb = GradientBoostingClassifier::new(150, 0.1);
        gb.fit(&xtr, &ytr).unwrap();
        let acc_gb = gb.score(&xte, &yte).unwrap();
        assert!(acc_gb > 0.82, "gb {acc_gb}");
        assert!(gb.train_score_.first() > gb.train_score_.last());
        let mut ada = AdaBoostClassifier {
            max_depth: 2,
            n_estimators: 100,
            ..Default::default()
        };
        ada.fit(&xtr, &ytr).unwrap();
        assert!(ada.score(&xte, &yte).unwrap() > 0.75);
        let mut bag = BaggingModel::new(Box::new(DecisionTreeClassifier::new()), 30);
        bag.fit(&xtr, &ytr).unwrap();
        assert!(bag.score(&xte, &yte).unwrap() > 0.78);
        let mut vote = VotingModel::classifier(
            vec![
                ("rf".into(), Box::new(RandomForestClassifier::new(30))),
                (
                    "gb".into(),
                    Box::new(GradientBoostingClassifier::new(50, 0.1)),
                ),
                ("lr".into(), Box::new(LogisticRegression::new())),
            ],
            "soft",
        );
        vote.fit(&xtr, &ytr).unwrap();
        assert!(vote.score(&xte, &yte).unwrap() > 0.78);
        let mut st = StackingModel::new(
            vec![
                ("rf".into(), Box::new(RandomForestClassifier::new(30))),
                (
                    "gb".into(),
                    Box::new(GradientBoostingClassifier::new(50, 0.1)),
                ),
            ],
            Box::new(LogisticRegression::new()),
        );
        st.fit(&xtr, &ytr).unwrap();
        assert!(st.score(&xte, &yte).unwrap() > 0.8);
    }

    #[test]
    fn multiclass_boosting_and_regression() {
        let mut rng = Rng::new(2);
        let x = Matrix::from_fn(450, 2, |_, _| rng.uniform(-3.0, 3.0));
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| {
                if r[0] < -1.0 {
                    0.0
                } else if r[0] < 1.0 {
                    1.0
                } else {
                    2.0
                }
            })
            .collect();
        let mut gb = GradientBoostingClassifier::new(60, 0.2);
        gb.fit(&x, &y).unwrap();
        assert!(gb.score(&x, &y).unwrap() > 0.97);
        let p = gb.predict_proba(&x).unwrap();
        assert_eq!(p.ncols(), 3);
        let yr: Vec<f64> = x
            .rows_iter()
            .map(|r| r[0].sin() * 2.0 + r[1] * r[1] * 0.3)
            .collect();
        for loss in ["squared_error", "absolute_error", "huber", "quantile"] {
            let mut g = GradientBoostingRegressor::new(200, 0.1);
            g.loss = loss.into();
            if loss == "quantile" {
                g.alpha = 0.5;
            }
            g.fit(&x, &yr).unwrap();
            let s = g.score(&x, &yr).unwrap();
            assert!(s > 0.9, "{loss}: {s}");
        }
        let mut es = GradientBoostingRegressor::new(5000, 0.1);
        es.n_iter_no_change = Some(10);
        es.fit(&x, &yr).unwrap();
        assert!(es.n_stages() < 5000);
        let mut rf = RandomForestRegressor::new(50);
        rf.fit(&x, &yr).unwrap();
        assert!(rf.score(&x, &yr).unwrap() > 0.9);
        let mut ar = AdaBoostRegressor::default();
        ar.fit(&x, &yr).unwrap();
        assert!(ar.score(&x, &yr).unwrap() > 0.8);
        let mut vr = VotingModel::regressor(vec![
            ("lr".into(), Box::new(LinearRegression::new())),
            ("rf".into(), Box::new(RandomForestRegressor::new(20))),
        ]);
        vr.fit(&x, &yr).unwrap();
        assert!(vr.score(&x, &yr).unwrap() > 0.7);
    }

    #[test]
    fn hist_forest_and_gbm() {
        let mut rng = Rng::new(3);
        let x = Matrix::from_fn(6000, 4, |_, _| rng.normal());
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| {
                if r[0] * r[1] + 0.5 * r[2] > 0.0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let tr: Vec<usize> = (0..5000).collect();
        let te: Vec<usize> = (5000..6000).collect();
        let (xtr, xte) = (x.select_rows(&tr), x.select_rows(&te));
        let (ytr, yte) = (&y[..5000], &y[5000..]);
        let mut rf = RandomForestClassifier::new(30);
        rf.tree_method = "hist".into();
        rf.random_state = Some(1);
        rf.fit(&xtr, ytr).unwrap();
        assert!(rf.score(&xte, yte).unwrap() > 0.85);
        let mut gb = GradientBoostingClassifier::new(80, 0.2);
        gb.tree_method = "hist".into();
        gb.fit(&xtr, ytr).unwrap();
        assert!(gb.score(&xte, yte).unwrap() > 0.85);
    }

    #[test]
    fn gradient_boosting_predicts_single_rows_like_batches() {
        let mut rng = Rng::new(5);
        let mut x = Matrix::from_fn(700, 4, |_, _| rng.normal());
        let y: Vec<f64> = (0..700)
            .map(|i| f64::from(x.get(i, 0) + x.get(i, 1) > 0.0) + f64::from(x.get(i, 2) > 1.0))
            .collect();
        (0..700).step_by(9).for_each(|i| x.set(i, i % 4, f64::NAN));
        let mut m = GradientBoostingClassifier::new(12, 0.2);
        m.fit(&x, &y).unwrap();
        let batch = m.raw_predict(&x);
        assert_eq!(batch.shape(), (700, 3));
        for (r, row) in x.rows_iter().enumerate() {
            let one = m.raw_predict(&Matrix::row_vector(row));
            assert_eq!(one.as_slice(), batch.row(r));
        }
    }
}
