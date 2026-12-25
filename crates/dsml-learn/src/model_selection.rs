//! Model selection: cross-validation splitters, scorers, `cross_val_score`,
//! `cross_validate`, `cross_val_predict`, `GridSearchCV`, `RandomizedSearchCV`,
//! `HalvingGridSearchCV` (successive halving), `learning_curve`,
//! `validation_curve` and `permutation_test_score`.
//!
//! All searches are deterministic given a seed and evaluate folds in parallel.

use dsml_core::parallel::{par_map, resolve_n_jobs};
use dsml_core::{DsmlError, Estimator, Matrix, ParamValue, Params, Result, Rng};
use dsml_evaluation as ev;
use std::sync::Arc;
use std::time::Instant;

/// (train indices, test indices)
pub type Fold = (Vec<usize>, Vec<usize>);

/// A cross-validation strategy.
pub trait CvSplitter: Send + Sync {
    fn split(&self, n: usize, y: Option<&[f64]>, groups: Option<&[f64]>) -> Result<Vec<Fold>>;
    fn name(&self) -> &'static str;
}

fn complement(n: usize, test: &[usize]) -> Vec<usize> {
    let mut mask = vec![false; n];
    test.iter().for_each(|&i| mask[i] = true);
    (0..n).filter(|&i| !mask[i]).collect()
}

/// K-fold (optionally shuffled).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct KFold {
    pub n_splits: usize,
    pub shuffle: bool,
    pub seed: u64,
}
impl KFold {
    pub fn new(n_splits: usize) -> Self {
        KFold {
            n_splits,
            shuffle: false,
            seed: 0,
        }
    }
    pub fn shuffled(n_splits: usize, seed: u64) -> Self {
        KFold {
            n_splits,
            shuffle: true,
            seed,
        }
    }
}
impl CvSplitter for KFold {
    fn name(&self) -> &'static str {
        "KFold"
    }
    fn split(&self, n: usize, _y: Option<&[f64]>, _g: Option<&[f64]>) -> Result<Vec<Fold>> {
        let k = self.n_splits;
        if k < 2 || k > n {
            return Err(DsmlError::invalid(format!(
                "KFold: n_splits={k} must be in [2, n_samples={n}]"
            )));
        }
        let idx: Vec<usize> = if self.shuffle {
            Rng::new(self.seed).permutation(n)
        } else {
            (0..n).collect()
        };
        let mut start = 0;
        Ok((0..k)
            .map(|f| {
                let size = n / k + usize::from(f < n % k);
                let test: Vec<usize> = idx[start..start + size].to_vec();
                start += size;
                (complement(n, &test), test)
            })
            .collect())
    }
}

/// Stratified K-fold: preserves class proportions in each fold.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct StratifiedKFold {
    pub n_splits: usize,
    pub shuffle: bool,
    pub seed: u64,
}
impl StratifiedKFold {
    pub fn new(n_splits: usize) -> Self {
        StratifiedKFold {
            n_splits,
            shuffle: true,
            seed: 0,
        }
    }
}
impl CvSplitter for StratifiedKFold {
    fn name(&self) -> &'static str {
        "StratifiedKFold"
    }
    fn split(&self, n: usize, y: Option<&[f64]>, _g: Option<&[f64]>) -> Result<Vec<Fold>> {
        let y = y.ok_or_else(|| DsmlError::invalid("StratifiedKFold requires y"))?;
        let k = self.n_splits;
        if k < 2 || k > n {
            return Err(DsmlError::invalid(format!(
                "StratifiedKFold: n_splits={k} must be in [2, n_samples={n}]"
            )));
        }
        let classes = dsml_core::validation::unique_labels(y);
        let mut rng = Rng::new(self.seed);
        let mut tests: Vec<Vec<usize>> = vec![vec![]; k];
        for (offset, c) in classes.into_iter().enumerate() {
            let mut idx: Vec<usize> = (0..n).filter(|&i| y[i] == c).collect();
            if self.shuffle {
                rng.shuffle(&mut idx);
            }
            for (j, i) in idx.into_iter().enumerate() {
                tests[(j + offset) % k].push(i);
            }
        }
        Ok(tests
            .into_iter()
            .map(|mut t| {
                t.sort_unstable();
                (complement(n, &t), t)
            })
            .collect())
    }
}

/// Group K-fold: the same group never appears in both train and test.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct GroupKFold {
    pub n_splits: usize,
}
impl CvSplitter for GroupKFold {
    fn name(&self) -> &'static str {
        "GroupKFold"
    }
    fn split(&self, n: usize, _y: Option<&[f64]>, groups: Option<&[f64]>) -> Result<Vec<Fold>> {
        let g = groups.ok_or_else(|| DsmlError::invalid("GroupKFold requires groups"))?;
        let ug = dsml_core::validation::unique_labels(g);
        if ug.len() < self.n_splits {
            return Err(DsmlError::invalid(format!(
                "GroupKFold: {} groups < n_splits={}",
                ug.len(),
                self.n_splits
            )));
        }
        // greedy balancing: largest groups first into the lightest fold
        let mut sizes: Vec<(usize, f64)> = ug
            .iter()
            .map(|u| (g.iter().filter(|v| *v == u).count(), *u))
            .collect();
        sizes.sort_by_key(|e| std::cmp::Reverse(e.0));
        let mut load = vec![0usize; self.n_splits];
        let mut assign = std::collections::HashMap::new();
        for (s, u) in sizes {
            let f = (0..self.n_splits).min_by_key(|&f| load[f]).expect("k>0");
            load[f] += s;
            assign.insert(u.to_bits(), f);
        }
        Ok((0..self.n_splits)
            .map(|f| {
                let t: Vec<usize> = (0..n).filter(|&i| assign[&g[i].to_bits()] == f).collect();
                (complement(n, &t), t)
            })
            .collect())
    }
}

/// Expanding-window time-series split with optional gap and max train size.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct TimeSeriesSplit {
    pub n_splits: usize,
    pub max_train_size: Option<usize>,
    pub gap: usize,
    pub test_size: Option<usize>,
}
impl TimeSeriesSplit {
    pub fn new(n_splits: usize) -> Self {
        TimeSeriesSplit {
            n_splits,
            max_train_size: None,
            gap: 0,
            test_size: None,
        }
    }
}
impl CvSplitter for TimeSeriesSplit {
    fn name(&self) -> &'static str {
        "TimeSeriesSplit"
    }
    fn split(&self, n: usize, _y: Option<&[f64]>, _g: Option<&[f64]>) -> Result<Vec<Fold>> {
        let ts = self.test_size.unwrap_or(n / (self.n_splits + 1));
        if ts == 0 || ts * self.n_splits + self.gap >= n {
            return Err(DsmlError::invalid(
                "TimeSeriesSplit: too many splits for the number of samples",
            ));
        }
        Ok((0..self.n_splits)
            .map(|f| {
                let test_start = n - (self.n_splits - f) * ts;
                let train_end = test_start.saturating_sub(self.gap);
                let train_start = self
                    .max_train_size
                    .map(|m| train_end.saturating_sub(m))
                    .unwrap_or(0);
                (
                    (train_start..train_end).collect(),
                    (test_start..test_start + ts).collect(),
                )
            })
            .collect())
    }
}

/// Random permutation splits (optionally stratified).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct ShuffleSplit {
    pub n_splits: usize,
    pub test_size: f64,
    pub stratify: bool,
    pub seed: u64,
}
impl ShuffleSplit {
    pub fn new(n_splits: usize, test_size: f64, seed: u64) -> Self {
        ShuffleSplit {
            n_splits,
            test_size,
            stratify: false,
            seed,
        }
    }
}
impl CvSplitter for ShuffleSplit {
    fn name(&self) -> &'static str {
        "ShuffleSplit"
    }
    fn split(&self, n: usize, y: Option<&[f64]>, _g: Option<&[f64]>) -> Result<Vec<Fold>> {
        let mut rng = Rng::new(self.seed);
        (0..self.n_splits)
            .map(|_| {
                let test: Vec<usize> = if self.stratify {
                    let y =
                        y.ok_or_else(|| DsmlError::invalid("stratified ShuffleSplit requires y"))?;
                    let mut t = vec![];
                    for c in dsml_core::validation::unique_labels(y) {
                        let mut idx: Vec<usize> = (0..n).filter(|&i| y[i] == c).collect();
                        rng.shuffle(&mut idx);
                        let k = ((idx.len() as f64 * self.test_size).round() as usize)
                            .max(1)
                            .min(idx.len() - 1);
                        t.extend_from_slice(&idx[..k]);
                    }
                    t
                } else {
                    let k = ((n as f64 * self.test_size).round() as usize).clamp(1, n - 1);
                    rng.permutation(n)[..k].to_vec()
                };
                let mut test = test;
                test.sort_unstable();
                Ok((complement(n, &test), test))
            })
            .collect()
    }
}

/// Leave-one-out.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct LeaveOneOut;
impl CvSplitter for LeaveOneOut {
    fn name(&self) -> &'static str {
        "LeaveOneOut"
    }
    fn split(&self, n: usize, _y: Option<&[f64]>, _g: Option<&[f64]>) -> Result<Vec<Fold>> {
        Ok((0..n).map(|i| (complement(n, &[i]), vec![i])).collect())
    }
}

/// Leave-one-group-out.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct LeaveOneGroupOut;
impl CvSplitter for LeaveOneGroupOut {
    fn name(&self) -> &'static str {
        "LeaveOneGroupOut"
    }
    fn split(&self, n: usize, _y: Option<&[f64]>, groups: Option<&[f64]>) -> Result<Vec<Fold>> {
        let g = groups.ok_or_else(|| DsmlError::invalid("LeaveOneGroupOut requires groups"))?;
        Ok(dsml_core::validation::unique_labels(g)
            .into_iter()
            .map(|u| {
                let t: Vec<usize> = (0..n).filter(|&i| g[i] == u).collect();
                (complement(n, &t), t)
            })
            .collect())
    }
}

/// Repeated (stratified) K-fold with different shuffles.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct RepeatedKFold {
    pub n_splits: usize,
    pub n_repeats: usize,
    pub stratified: bool,
    pub seed: u64,
}
impl CvSplitter for RepeatedKFold {
    fn name(&self) -> &'static str {
        "RepeatedKFold"
    }
    fn split(&self, n: usize, y: Option<&[f64]>, g: Option<&[f64]>) -> Result<Vec<Fold>> {
        let mut out = vec![];
        for r in 0..self.n_repeats {
            let s = self.seed.wrapping_add(r as u64 * 7919);
            if self.stratified {
                out.extend(
                    StratifiedKFold {
                        n_splits: self.n_splits,
                        shuffle: true,
                        seed: s,
                    }
                    .split(n, y, g)?,
                );
            } else {
                out.extend(KFold::shuffled(self.n_splits, s).split(n, y, g)?);
            }
        }
        Ok(out)
    }
}

/// Default CV: stratified for classifiers, plain K-fold otherwise (as in scikit-learn).
pub fn default_cv(est: &dyn Estimator, k: usize) -> Arc<dyn CvSplitter> {
    if est.is_classifier() {
        Arc::new(StratifiedKFold {
            n_splits: k,
            shuffle: false,
            seed: 0,
        })
    } else {
        Arc::new(KFold::new(k))
    }
}

// ---------------------------------------------------------------- scoring
/// Score an already-fitted estimator: higher is always better ("neg_*" for losses).
pub fn score(name: &str, est: &dyn Estimator, x: &Matrix, y: &[f64]) -> Result<f64> {
    use ev::classification::Average;
    let pred = || est.predict(x);
    Ok(match name {
        "accuracy" => ev::accuracy_score(y, &pred()?)?,
        "balanced_accuracy" => ev::classification::balanced_accuracy_score(y, &pred()?)?,
        "f1" => ev::f1_score(y, &pred()?, Average::Binary { pos_label: 1.0 })?,
        "f1_macro" => ev::f1_score(y, &pred()?, Average::Macro)?,
        "f1_micro" => ev::f1_score(y, &pred()?, Average::Micro)?,
        "f1_weighted" => ev::f1_score(y, &pred()?, Average::Weighted)?,
        "precision_macro" => ev::precision_score(y, &pred()?, Average::Macro)?,
        "recall_macro" => ev::recall_score(y, &pred()?, Average::Macro)?,
        "matthews_corrcoef" => ev::classification::matthews_corrcoef(y, &pred()?)?,
        "roc_auc" => {
            let p = est.predict_proba(x)?;
            let cls = est.classes();
            if cls.len() == 2 { ev::roc_auc_score(y, &p.col(1), cls[1])? } else { ev::classification::roc_auc_ovr(y, &p, cls)? }
        }
        "neg_log_loss" => -ev::classification::log_loss(y, &est.predict_proba(x)?, est.classes())?,
        "r2" => ev::r2_score(y, &pred()?)?,
        "neg_mean_squared_error" => -ev::mean_squared_error(y, &pred()?)?,
        "neg_root_mean_squared_error" => -ev::root_mean_squared_error(y, &pred()?)?,
        "neg_mean_absolute_error" => -ev::mean_absolute_error(y, &pred()?)?,
        "neg_median_absolute_error" => -ev::regression::median_absolute_error(y, &pred()?)?,
        "explained_variance" => ev::regression::explained_variance_score(y, &pred()?)?,
        "default" | "" => est.score(x, y)?,
        other => return Err(DsmlError::invalid(format!("unknown scoring '{other}'; try accuracy, f1_macro, roc_auc, neg_log_loss, r2, neg_mean_squared_error, neg_mean_absolute_error"))),
    })
}

/// Results of [`cross_validate`].
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct CvResults {
    pub test_scores: Vec<f64>,
    pub train_scores: Vec<f64>,
    pub fit_times: Vec<f64>,
    pub score_times: Vec<f64>,
}
impl CvResults {
    pub fn mean(&self) -> f64 {
        dsml_numerical::stats::mean(&self.test_scores)
    }
    pub fn std(&self) -> f64 {
        dsml_numerical::stats::variance(&self.test_scores, 0).sqrt()
    }
}

/// Cross-validation options.
#[derive(Clone, dsml_derive::State)]
pub struct CvOptions {
    /// Custom splitters are search-time configuration and are not persisted.
    #[state(skip)]
    pub cv: Option<Arc<dyn CvSplitter>>,
    pub n_folds: usize,
    pub scoring: String,
    pub groups: Option<Vec<f64>>,
    pub n_jobs: i64,
    pub return_train_score: bool,
}
impl Default for CvOptions {
    fn default() -> Self {
        CvOptions {
            cv: None,
            n_folds: 5,
            scoring: "default".into(),
            groups: None,
            n_jobs: -1,
            return_train_score: false,
        }
    }
}
impl CvOptions {
    pub fn scoring(mut self, s: &str) -> Self {
        self.scoring = s.into();
        self
    }
    pub fn folds(mut self, k: usize) -> Self {
        self.n_folds = k;
        self
    }
    pub fn splitter(mut self, s: Arc<dyn CvSplitter>) -> Self {
        self.cv = Some(s);
        self
    }
}

/// Full cross-validation (parallel over folds).
pub fn cross_validate(
    est: &dyn Estimator,
    x: &Matrix,
    y: &[f64],
    opts: &CvOptions,
) -> Result<CvResults> {
    // X is validated by the estimator itself (a pipeline may legitimately impute NaN)
    if x.nrows() != y.len() {
        return Err(DsmlError::shape("cross_validate", x.nrows(), y.len()));
    }
    dsml_core::validation::check_finite_vec(y, "y")?;
    let cv = opts
        .cv
        .clone()
        .unwrap_or_else(|| default_cv(est, opts.n_folds));
    let folds = cv.split(x.nrows(), Some(y), opts.groups.as_deref())?;
    let res: Vec<Result<(f64, f64, f64, f64)>> =
        par_map(&folds, resolve_n_jobs(opts.n_jobs), |(tr, te)| {
            let mut m = est.box_clone();
            let (xtr, ytr) = (
                x.select_rows(tr),
                tr.iter().map(|&i| y[i]).collect::<Vec<_>>(),
            );
            let t0 = Instant::now();
            m.fit(&xtr, &ytr)?;
            let ft = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let s = score(
                &opts.scoring,
                m.as_ref(),
                &x.select_rows(te),
                &te.iter().map(|&i| y[i]).collect::<Vec<_>>(),
            )?;
            let st = t1.elapsed().as_secs_f64();
            let trs = if opts.return_train_score {
                score(&opts.scoring, m.as_ref(), &xtr, &ytr)?
            } else {
                f64::NAN
            };
            Ok((s, trs, ft, st))
        });
    let mut out = CvResults::default();
    for r in res {
        let (s, t, f, st) = r?;
        out.test_scores.push(s);
        out.train_scores.push(t);
        out.fit_times.push(f);
        out.score_times.push(st);
    }
    Ok(out)
}

/// Test-fold scores.
pub fn cross_val_score(
    est: &dyn Estimator,
    x: &Matrix,
    y: &[f64],
    k: usize,
    scoring: &str,
) -> Result<Vec<f64>> {
    Ok(cross_validate(est, x, y, &CvOptions::default().folds(k).scoring(scoring))?.test_scores)
}

/// Out-of-fold predictions (labels, or class probabilities with `proba=true` → returned as matrix).
pub fn cross_val_predict(est: &dyn Estimator, x: &Matrix, y: &[f64], k: usize) -> Result<Vec<f64>> {
    let folds = default_cv(est, k).split(x.nrows(), Some(y), None)?;
    let mut out = vec![0.0; x.nrows()];
    for (tr, te) in folds {
        let mut m = est.box_clone();
        m.fit(
            &x.select_rows(&tr),
            &tr.iter().map(|&i| y[i]).collect::<Vec<_>>(),
        )?;
        for (i, p) in te.iter().zip(m.predict(&x.select_rows(&te))?) {
            out[*i] = p;
        }
    }
    Ok(out)
}

/// Out-of-fold class probabilities.
pub fn cross_val_predict_proba(
    est: &dyn Estimator,
    x: &Matrix,
    y: &[f64],
    k: usize,
) -> Result<Matrix> {
    let classes = dsml_core::validation::unique_labels(y);
    let folds = default_cv(est, k).split(x.nrows(), Some(y), None)?;
    let mut out = Matrix::zeros(x.nrows(), classes.len());
    for (tr, te) in folds {
        let mut m = est.box_clone();
        m.fit(
            &x.select_rows(&tr),
            &tr.iter().map(|&i| y[i]).collect::<Vec<_>>(),
        )?;
        let p = m.predict_proba(&x.select_rows(&te))?;
        for (r, &i) in te.iter().enumerate() {
            for (c, cl) in m.classes().iter().enumerate() {
                let j = classes.iter().position(|v| v == cl).expect("class seen");
                out.set(i, j, p.get(r, c));
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------- searches
/// One row of a search's results table.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct SearchRow {
    pub params: Params,
    pub mean_test_score: f64,
    pub std_test_score: f64,
    pub mean_fit_time: f64,
    pub rank: usize,
    pub n_samples: usize,
}

/// Shared search machinery.
#[derive(Clone, dsml_derive::State)]
pub struct SearchCore {
    pub estimator: Box<dyn Estimator>,
    pub cv: CvOptions,
    pub refit: bool,
    pub best_params_: Params,
    pub best_score_: f64,
    pub best_estimator_: Option<Box<dyn Estimator>>,
    pub cv_results_: Vec<SearchRow>,
}
impl SearchCore {
    fn new(estimator: Box<dyn Estimator>) -> Self {
        SearchCore {
            estimator,
            cv: CvOptions::default(),
            refit: true,
            best_params_: Params::new(),
            best_score_: f64::NEG_INFINITY,
            best_estimator_: None,
            cv_results_: vec![],
        }
    }
    fn evaluate(&self, candidates: &[Params], x: &Matrix, y: &[f64]) -> Result<Vec<SearchRow>> {
        let mut inner = self.cv.clone();
        // parallelise over candidates instead of folds
        inner.n_jobs = 1;
        let rows: Vec<Result<SearchRow>> =
            par_map(candidates, resolve_n_jobs(self.cv.n_jobs), |p| {
                let mut m = self.estimator.box_clone();
                m.set_params(p)?;
                let r = cross_validate(m.as_ref(), x, y, &inner)?;
                Ok(SearchRow {
                    params: p.clone(),
                    mean_test_score: r.mean(),
                    std_test_score: r.std(),
                    mean_fit_time: dsml_numerical::stats::mean(&r.fit_times),
                    rank: 0,
                    n_samples: x.nrows(),
                })
            });
        rows.into_iter().collect()
    }
    fn finish(&mut self, mut rows: Vec<SearchRow>, x: &Matrix, y: &[f64]) -> Result<()> {
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by(|&a, &b| {
            rows[b]
                .mean_test_score
                .partial_cmp(&rows[a].mean_test_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for (r, &i) in order.iter().enumerate() {
            rows[i].rank = r + 1;
        }
        let best = &rows[*order
            .first()
            .ok_or_else(|| DsmlError::invalid("empty parameter search space"))?];
        self.best_params_ = best.params.clone();
        self.best_score_ = best.mean_test_score;
        self.cv_results_ = rows;
        if self.refit {
            let mut m = self.estimator.box_clone();
            m.set_params(&self.best_params_)?;
            m.fit(x, y)?;
            self.best_estimator_ = Some(m);
        }
        Ok(())
    }
    fn best(&self) -> Result<&dyn Estimator> {
        self.best_estimator_
            .as_deref()
            .ok_or_else(|| DsmlError::not_fitted("search (refit=false or not fitted)"))
    }
    /// Text table of the results, best first.
    pub fn report(&self) -> String {
        let mut rows = self.cv_results_.clone();
        rows.sort_by_key(|r| r.rank);
        let mut s = String::from("rank  mean_score  std     params\n");
        for r in rows {
            let p: Vec<String> = r.params.iter().map(|(k, v)| format!("{k}={v:?}")).collect();
            s.push_str(&format!(
                "{:<5} {:<11.5} {:<7.4} {}\n",
                r.rank,
                r.mean_test_score,
                r.std_test_score,
                p.join(", ")
            ));
        }
        s
    }
}

macro_rules! search_estimator {
    ($ty:ident, $name:expr) => {
        impl Estimator for $ty {
            fn name(&self) -> &'static str {
                $name
            }
            fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
                self.run(x, y)
            }
            fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
                self.core.best()?.predict(x)
            }
            fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
                self.core.best()?.predict_proba(x)
            }
            fn decision_function(&self, x: &Matrix) -> Result<Vec<f64>> {
                self.core.best()?.decision_function(x)
            }
            fn classes(&self) -> &[f64] {
                self.core
                    .best_estimator_
                    .as_deref()
                    .map(|e| e.classes())
                    .unwrap_or(&[])
            }
            fn is_classifier(&self) -> bool {
                self.core.estimator.is_classifier()
            }
            fn box_clone(&self) -> Box<dyn Estimator> {
                Box::new(self.clone())
            }
            dsml_core::state_methods!();
        }
    };
}

/// Exhaustive search over a parameter grid.
#[derive(Clone, dsml_derive::State)]
pub struct GridSearchCV {
    pub core: SearchCore,
    pub grid: Vec<Params>,
}
impl GridSearchCV {
    /// `grid` from [`dsml_core::params::param_grid`].
    pub fn new(estimator: Box<dyn Estimator>, grid: Vec<Params>) -> Self {
        GridSearchCV {
            core: SearchCore::new(estimator),
            grid,
        }
    }
    pub fn cv(mut self, opts: CvOptions) -> Self {
        self.core.cv = opts;
        self
    }
    fn run(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let rows = self.core.evaluate(&self.grid, x, y)?;
        self.core.finish(rows, x, y)
    }
}
search_estimator!(GridSearchCV, "GridSearchCV");

/// A sampling distribution for one hyper-parameter.
#[derive(Clone, Debug, dsml_derive::State)]
pub enum ParamDist {
    Choice(Vec<ParamValue>),
    Uniform(f64, f64),
    LogUniform(f64, f64),
    IntRange(i64, i64),
}
impl ParamDist {
    pub fn sample(&self, rng: &mut Rng) -> ParamValue {
        match self {
            ParamDist::Choice(v) => v[rng.gen_range(v.len())].clone(),
            ParamDist::Uniform(a, b) => ParamValue::Float(rng.uniform(*a, *b)),
            ParamDist::LogUniform(a, b) => ParamValue::Float(rng.uniform(a.ln(), b.ln()).exp()),
            ParamDist::IntRange(a, b) => {
                ParamValue::Int(a + rng.gen_range((b - a + 1).max(1) as usize) as i64)
            }
        }
    }
}

/// Random search with `n_iter` samples.
#[derive(Clone, dsml_derive::State)]
pub struct RandomizedSearchCV {
    pub core: SearchCore,
    pub space: Vec<(String, ParamDist)>,
    pub n_iter: usize,
    pub seed: u64,
}
impl RandomizedSearchCV {
    pub fn new(
        estimator: Box<dyn Estimator>,
        space: Vec<(&str, ParamDist)>,
        n_iter: usize,
        seed: u64,
    ) -> Self {
        RandomizedSearchCV {
            core: SearchCore::new(estimator),
            space: space.into_iter().map(|(k, d)| (k.to_string(), d)).collect(),
            n_iter,
            seed,
        }
    }
    pub fn cv(mut self, opts: CvOptions) -> Self {
        self.core.cv = opts;
        self
    }
    pub fn sample_candidates(&self) -> Vec<Params> {
        let mut rng = Rng::new(self.seed);
        (0..self.n_iter)
            .map(|_| {
                self.space
                    .iter()
                    .map(|(k, d)| (k.clone(), d.sample(&mut rng)))
                    .collect()
            })
            .collect()
    }
    fn run(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let c = self.sample_candidates();
        let rows = self.core.evaluate(&c, x, y)?;
        self.core.finish(rows, x, y)
    }
}
search_estimator!(RandomizedSearchCV, "RandomizedSearchCV");

/// Successive halving: evaluate all candidates on few samples, keep the best
/// 1/`factor`, multiply the budget by `factor`, repeat.
#[derive(Clone, dsml_derive::State)]
pub struct HalvingGridSearchCV {
    pub core: SearchCore,
    pub grid: Vec<Params>,
    pub factor: usize,
    pub min_resources: usize,
    pub seed: u64,
}
impl HalvingGridSearchCV {
    pub fn new(estimator: Box<dyn Estimator>, grid: Vec<Params>) -> Self {
        HalvingGridSearchCV {
            core: SearchCore::new(estimator),
            grid,
            factor: 3,
            min_resources: 0,
            seed: 0,
        }
    }
    fn run(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let n = x.nrows();
        let f = self.factor.max(2);
        let rounds = ((self.grid.len() as f64).ln() / (f as f64).ln()).ceil() as u32;
        let mut budget = if self.min_resources > 0 {
            self.min_resources
        } else {
            (n / f.pow(rounds).max(1))
                .max(self.core.cv.n_folds * 4)
                .min(n)
        };
        let perm = Rng::new(self.seed).permutation(n);
        let mut cands = self.grid.clone();
        let mut all_rows = vec![];
        loop {
            let mut idx: Vec<usize> = perm[..budget.min(n)].to_vec();
            idx.sort_unstable();
            let (xs, ys) = (
                x.select_rows(&idx),
                idx.iter().map(|&i| y[i]).collect::<Vec<_>>(),
            );
            let mut rows = self.core.evaluate(&cands, &xs, &ys)?;
            rows.sort_by(|a, b| {
                b.mean_test_score
                    .partial_cmp(&a.mean_test_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let keep = cands.len().div_ceil(f).max(1);
            cands = rows.iter().take(keep).map(|r| r.params.clone()).collect();
            let last = cands.len() == 1 || budget >= n;
            all_rows.extend(rows.clone());
            if last {
                // final ranking uses only the last (largest-budget) round
                self.core
                    .finish(rows.into_iter().take(keep).collect(), x, y)?;
                // but the report keeps every round (`n_samples` tells them apart)
                self.core.cv_results_ = all_rows;
                break;
            }
            budget = (budget * f).min(n);
        }
        Ok(())
    }
}
search_estimator!(HalvingGridSearchCV, "HalvingGridSearchCV");

// ---------------------------------------------------------------- curves
/// Learning curve: (train sizes, mean train scores, mean test scores).
pub fn learning_curve(
    est: &dyn Estimator,
    x: &Matrix,
    y: &[f64],
    fractions: &[f64],
    k: usize,
    scoring: &str,
) -> Result<(Vec<usize>, Vec<f64>, Vec<f64>)> {
    let folds = default_cv(est, k).split(x.nrows(), Some(y), None)?;
    let mut sizes = vec![];
    let mut tr_s = vec![];
    let mut te_s = vec![];
    for &f in fractions {
        let mut a = vec![];
        let mut b = vec![];
        let mut sz = 0;
        for (tr, te) in &folds {
            let m_n = ((tr.len() as f64 * f).round() as usize).clamp(2, tr.len());
            let sub = &tr[..m_n];
            sz = m_n;
            let mut m = est.box_clone();
            let (xs, ys) = (
                x.select_rows(sub),
                sub.iter().map(|&i| y[i]).collect::<Vec<_>>(),
            );
            if m.fit(&xs, &ys).is_err() {
                continue;
            }
            a.push(score(scoring, m.as_ref(), &xs, &ys)?);
            b.push(score(
                scoring,
                m.as_ref(),
                &x.select_rows(te),
                &te.iter().map(|&i| y[i]).collect::<Vec<_>>(),
            )?);
        }
        sizes.push(sz);
        tr_s.push(dsml_numerical::stats::mean(&a));
        te_s.push(dsml_numerical::stats::mean(&b));
    }
    Ok((sizes, tr_s, te_s))
}

/// Validation curve over one parameter: (mean train scores, mean test scores).
pub fn validation_curve(
    est: &dyn Estimator,
    x: &Matrix,
    y: &[f64],
    param: &str,
    values: &[ParamValue],
    k: usize,
    scoring: &str,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut tr = vec![];
    let mut te = vec![];
    for v in values {
        let mut m = est.box_clone();
        m.set_param(param, v.clone())?;
        let mut o = CvOptions::default().folds(k).scoring(scoring);
        o.return_train_score = true;
        let r = cross_validate(m.as_ref(), x, y, &o)?;
        tr.push(dsml_numerical::stats::mean(&r.train_scores));
        te.push(r.mean());
    }
    Ok((tr, te))
}

/// Permutation test: (score, permuted scores, p-value).
pub fn permutation_test_score(
    est: &dyn Estimator,
    x: &Matrix,
    y: &[f64],
    k: usize,
    scoring: &str,
    n_permutations: usize,
    seed: u64,
) -> Result<(f64, Vec<f64>, f64)> {
    let opts = CvOptions::default().folds(k).scoring(scoring);
    let base = cross_validate(est, x, y, &opts)?.mean();
    let mut rng = Rng::new(seed);
    let mut perm = vec![];
    for _ in 0..n_permutations {
        let mut yp = y.to_vec();
        rng.shuffle(&mut yp);
        perm.push(cross_validate(est, x, &yp, &opts)?.mean());
    }
    let p =
        (perm.iter().filter(|s| **s >= base).count() as f64 + 1.0) / (n_permutations as f64 + 1.0);
    Ok((base, perm, p))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::{LogisticRegression, Ridge};
    use crate::neighbors::KNeighborsClassifier;
    use dsml_core::params::param_grid;
    use dsml_data::datasets;
    #[test]
    fn splitters() {
        let y: Vec<f64> = (0..20).map(|i| (i % 4 == 0) as u8 as f64).collect();
        for f in StratifiedKFold::new(5).split(20, Some(&y), None).unwrap() {
            assert_eq!(f.1.iter().filter(|&&i| y[i] == 1.0).count(), 1);
            assert_eq!(f.0.len() + f.1.len(), 20);
        }
        let kf = KFold::new(3).split(10, None, None).unwrap();
        assert_eq!(
            kf.iter().map(|f| f.1.len()).collect::<Vec<_>>(),
            vec![4, 3, 3]
        );
        let ts = TimeSeriesSplit::new(3).split(12, None, None).unwrap();
        assert!(ts
            .iter()
            .all(|(tr, te)| tr.iter().max().unwrap() < te.iter().min().unwrap()));
        let g: Vec<f64> = (0..12).map(|i| (i / 3) as f64).collect();
        for (tr, te) in (GroupKFold { n_splits: 2 })
            .split(12, None, Some(&g))
            .unwrap()
        {
            assert!(te.iter().all(|i| tr.iter().all(|j| g[*i] != g[*j])));
        }
        assert_eq!(LeaveOneOut.split(5, None, None).unwrap().len(), 5);
    }
    #[test]
    fn searches() {
        let (x, y) = datasets::make_classification(300, 5, 3, 2, 1.0, 1);
        let lr = LogisticRegression::default();
        let s = cross_val_score(&lr, &x, &y, 5, "accuracy").unwrap();
        assert_eq!(s.len(), 5);
        assert!(dsml_numerical::stats::mean(&s) > 0.7);
        let grid = param_grid(&[(
            "n_neighbors",
            vec![1usize.into(), 5usize.into(), 15usize.into()],
        )]);
        let mut gs = GridSearchCV::new(Box::new(KNeighborsClassifier::new(3)), grid);
        gs.fit(&x, &y).unwrap();
        assert_eq!(gs.core.cv_results_.len(), 3);
        assert_ne!(
            gs.core.best_params_["n_neighbors"],
            ParamValue::from(1usize)
        );
        assert!(gs.score(&x, &y).unwrap() > 0.7);
        let (xr, yr, _) = datasets::make_regression(200, 5, 3, 0.1, 2);
        let mut rs = RandomizedSearchCV::new(
            Box::new(Ridge::default()),
            vec![("alpha", ParamDist::LogUniform(1e-3, 1e3))],
            8,
            0,
        )
        .cv(CvOptions::default().scoring("r2"));
        rs.fit(&xr, &yr).unwrap();
        assert!(rs.core.best_score_ > 0.9);
        let grid = param_grid(&[(
            "alpha",
            vec![
                0.01.into(),
                0.1.into(),
                1.0.into(),
                10.0.into(),
                100.0.into(),
                1e4.into(),
            ],
        )]);
        let mut hs = HalvingGridSearchCV::new(Box::new(Ridge::default()), grid);
        hs.fit(&xr, &yr).unwrap();
        assert!(hs.core.best_score_ > 0.9);
        // every round is reported: all six candidates first, then the survivors on more rows
        let rows = &hs.core.cv_results_;
        let first = rows[0].n_samples;
        assert_eq!(rows.iter().filter(|r| r.n_samples == first).count(), 6);
        assert!(rows.last().unwrap().n_samples > first);
        let (sz, _tr, te) = learning_curve(&lr, &x, &y, &[0.2, 1.0], 3, "accuracy").unwrap();
        assert!(sz[0] < sz[1] && te[1] > 0.6);
        let (_, p_scores, p) = permutation_test_score(&lr, &x, &y, 3, "accuracy", 5, 0).unwrap();
        assert_eq!(p_scores.len(), 5);
        assert!(p < 0.2);
        let oof = cross_val_predict_proba(&lr, &x, &y, 3).unwrap();
        assert!((oof.row(0).iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
}
