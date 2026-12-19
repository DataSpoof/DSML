//! End-to-end AutoML.
//!
//! 1. infer the task and validate the data (NaN → imputation, constant columns, class counts)
//! 2. build a pipeline per model family (imputer + scaler where the model needs it)
//! 3. tune every family with Bayesian optimisation on cross-validated score,
//!    sharing a wall-clock budget fairly between families
//! 4. rank families on a leaderboard, refit the winner on all data, and optionally
//!    build a soft-voting / averaging ensemble of the top-k
//!
//! The leaderboard reports mean ± std of CV scores so differences can be judged honestly.

use crate::bayes::BayesianOptimizer;
use crate::space::{Dim, SearchSpace};
use dsml_core::{DsmlError, Estimator, Matrix, ParamValue, Params, Result};
use dsml_learn::model_selection::{cross_validate, CvOptions};
use dsml_learn::pipeline::Pipeline;
use dsml_learn::preprocessing::{SimpleImputer, StandardScaler};
use dsml_learn::registry::make_estimator;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, dsml_derive::State)]
pub enum Task {
    Auto,
    Classification,
    Regression,
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct LeaderboardRow {
    pub model: String,
    pub params: Params,
    pub cv_score: f64,
    pub cv_std: f64,
    pub n_evals: usize,
    pub seconds: f64,
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct AutoMLReport {
    pub task: Task,
    pub scoring: String,
    pub leaderboard: Vec<LeaderboardRow>,
    pub warnings: Vec<String>,
    pub elapsed_secs: f64,
}
impl AutoMLReport {
    pub fn render(&self) -> String {
        let mut s = format!(
            "AutoML ({:?}, scoring = {}, {:.1}s)\n",
            self.task, self.scoring, self.elapsed_secs
        );
        for w in &self.warnings {
            s.push_str(&format!("  ! {w}\n"));
        }
        s.push_str(&format!(
            "{:<4} {:<32} {:>10} {:>8} {:>6}\n",
            "rank", "model", "cv_score", "std", "evals"
        ));
        for (i, r) in self.leaderboard.iter().enumerate() {
            s.push_str(&format!(
                "{:<4} {:<32} {:>10.5} {:>8.4} {:>6}\n",
                i + 1,
                r.model,
                r.cv_score,
                r.cv_std,
                r.n_evals
            ));
        }
        s
    }
}

/// A model family: registry name, whether it needs scaling, and its search space.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Family {
    pub name: String,
    pub scale: bool,
    pub space: SearchSpace,
}

fn fam(name: &str, scale: bool, dims: Vec<Dim>) -> Family {
    Family {
        name: name.into(),
        scale,
        space: SearchSpace::new(dims),
    }
}
fn strs(v: &[&str]) -> Vec<ParamValue> {
    v.iter().map(|s| ParamValue::from(*s)).collect()
}

/// Default model families per task.
pub fn default_families(task: Task, n_samples: usize) -> Vec<Family> {
    let mut v = if task == Task::Classification {
        vec![
            fam("LogisticRegression", true, vec![Dim::log("c", 1e-3, 1e3)]),
            fam(
                "RandomForestClassifier",
                false,
                vec![
                    Dim::uint("n_estimators", 50, 300),
                    Dim::uint("min_samples_leaf", 1, 10),
                    Dim::cat("max_features", strs(&["sqrt", "log2", "0.5"])),
                ],
            ),
            fam(
                "ExtraTreesClassifier",
                false,
                vec![
                    Dim::uint("n_estimators", 50, 300),
                    Dim::uint("min_samples_leaf", 1, 10),
                ],
            ),
            fam(
                "HistGradientBoostingClassifier",
                false,
                vec![
                    Dim::log("learning_rate", 0.01, 0.3),
                    Dim::uint("max_iter", 50, 300),
                    Dim::uint("max_leaf_nodes", 8, 63),
                    Dim::log("l2_regularization", 1e-6, 10.0),
                ],
            ),
            fam(
                "KNeighborsClassifier",
                true,
                vec![
                    Dim::uint("n_neighbors", 1, 50),
                    Dim::cat("weights", strs(&["uniform", "distance"])),
                ],
            ),
            fam(
                "GaussianNB",
                false,
                vec![Dim::log("var_smoothing", 1e-12, 1e-3)],
            ),
        ]
    } else {
        vec![
            fam("Ridge", true, vec![Dim::log("alpha", 1e-4, 1e3)]),
            fam(
                "ElasticNet",
                true,
                vec![
                    Dim::log("alpha", 1e-4, 10.0),
                    Dim::float("l1_ratio", 0.05, 1.0),
                ],
            ),
            fam(
                "RandomForestRegressor",
                false,
                vec![
                    Dim::uint("n_estimators", 50, 300),
                    Dim::uint("min_samples_leaf", 1, 10),
                    Dim::cat("max_features", strs(&["all", "sqrt", "0.5"])),
                ],
            ),
            fam(
                "ExtraTreesRegressor",
                false,
                vec![
                    Dim::uint("n_estimators", 50, 300),
                    Dim::uint("min_samples_leaf", 1, 10),
                ],
            ),
            fam(
                "HistGradientBoostingRegressor",
                false,
                vec![
                    Dim::log("learning_rate", 0.01, 0.3),
                    Dim::uint("max_iter", 50, 300),
                    Dim::uint("max_leaf_nodes", 8, 63),
                    Dim::log("l2_regularization", 1e-6, 10.0),
                ],
            ),
            fam(
                "KNeighborsRegressor",
                true,
                vec![
                    Dim::uint("n_neighbors", 1, 50),
                    Dim::cat("weights", strs(&["uniform", "distance"])),
                ],
            ),
        ]
    };
    if n_samples <= 3000 {
        let name = if task == Task::Classification {
            "SVC"
        } else {
            "SVR"
        };
        v.push(fam(
            name,
            true,
            vec![
                Dim::log("c", 1e-2, 1e3),
                Dim::cat("gamma", strs(&["scale", "auto"])),
            ],
        ));
    }
    v
}

/// The per-family optimiser.
enum Opt {
    Bayes(Box<BayesianOptimizer>),
    Tpe(Box<crate::tpe::TpeOptimizer>),
}

impl Opt {
    fn new(tpe: bool, space: SearchSpace, seed: u64) -> Self {
        if tpe {
            Opt::Tpe(Box::new(crate::tpe::TpeOptimizer::new(space, seed)))
        } else {
            Opt::Bayes(Box::new(BayesianOptimizer::new(space, seed)))
        }
    }
    fn ask(&mut self) -> (Vec<f64>, Params) {
        match self {
            Opt::Bayes(b) => b.ask(),
            Opt::Tpe(t) => t.ask(),
        }
    }
    fn tell(&mut self, u: Vec<f64>, y: f64) {
        match self {
            Opt::Bayes(b) => b.tell(u, y),
            Opt::Tpe(t) => t.tell(u, y),
        }
    }
}

#[derive(Clone, dsml_derive::State)]
pub struct AutoML {
    pub task: Task,
    pub scoring: Option<String>,
    pub time_budget_secs: f64,
    pub max_evals_per_model: usize,
    pub cv_folds: usize,
    /// Restrict to these registry names (None = defaults).
    pub include: Option<Vec<String>>,
    pub ensemble_size: usize,
    pub seed: u64,
    /// Hyper-parameter optimiser per family: `"bayes"` (Gaussian process, the
    /// default; strongest with few evaluations) or `"tpe"` (Tree-structured Parzen
    /// Estimator; scales to many evaluations and dimensions).
    #[state(default)]
    pub optimizer: String,
    pub report_: Option<AutoMLReport>,
    best_: Option<Box<dyn Estimator>>,
    ensemble_: Vec<Box<dyn Estimator>>,
    classes_: Vec<f64>,
}
impl Default for AutoML {
    fn default() -> Self {
        AutoML {
            task: Task::Auto,
            scoring: None,
            time_budget_secs: 60.0,
            max_evals_per_model: 15,
            cv_folds: 5,
            include: None,
            ensemble_size: 3,
            seed: 0,
            optimizer: String::new(),
            report_: None,
            best_: None,
            ensemble_: vec![],
            classes_: vec![],
        }
    }
}

/// Heuristic task inference: integer-valued target with ≤ 20 distinct values → classification.
pub fn infer_task(y: &[f64]) -> Task {
    let u = dsml_core::validation::unique_labels(y);
    if u.len() <= 20 && y.iter().all(|v| v.fract() == 0.0) {
        Task::Classification
    } else {
        Task::Regression
    }
}

impl AutoML {
    pub fn new(time_budget_secs: f64) -> Self {
        AutoML {
            time_budget_secs,
            ..Default::default()
        }
    }
    fn build(f: &Family, params: &Params, has_nan: bool) -> Result<Box<dyn Estimator>> {
        let model = make_estimator(&f.name, params)?;
        let mut p = Pipeline::new(model);
        if has_nan {
            p = p.step("impute", Box::new(SimpleImputer::new("median")));
        }
        if f.scale {
            p = p.step("scale", Box::new(StandardScaler::new()));
        }
        Ok(Box::new(p))
    }
    pub fn leaderboard(&self) -> &[LeaderboardRow] {
        self.report_
            .as_ref()
            .map(|r| r.leaderboard.as_slice())
            .unwrap_or(&[])
    }
    pub fn best_model(&self) -> Option<&dyn Estimator> {
        self.best_.as_deref()
    }
}

impl Estimator for AutoML {
    fn name(&self) -> &'static str {
        "AutoML"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let t0 = Instant::now();
        if x.nrows() != y.len() {
            return Err(DsmlError::shape("AutoML", x.nrows(), y.len()));
        }
        dsml_core::validation::check_finite_vec(y, "y")?;
        if x.as_slice().iter().any(|v| v.is_infinite()) {
            return Err(DsmlError::invalid(
                "X contains infinity; replace or clip it before AutoML",
            ));
        }
        let has_nan = x.as_slice().iter().any(|v| v.is_nan());
        let task = if self.task == Task::Auto {
            infer_task(y)
        } else {
            self.task
        };
        let scoring = self.scoring.clone().unwrap_or_else(|| {
            if task == Task::Classification {
                "accuracy".into()
            } else {
                "r2".into()
            }
        });
        let mut warnings = vec![];
        if has_nan {
            warnings
                .push("X has missing values: a median imputer is added to every pipeline".into());
        }
        let consts = (0..x.ncols())
            .filter(|&j| {
                let c = x.col(j);
                c.iter().all(|v| *v == c[0])
            })
            .count();
        if consts > 0 {
            warnings.push(format!("{consts} constant feature(s) carry no signal"));
        }
        let mut folds = self.cv_folds;
        if task == Task::Classification {
            self.classes_ = dsml_core::validation::unique_labels(y);
            let min_count = self
                .classes_
                .iter()
                .map(|c| y.iter().filter(|v| *v == c).count())
                .min()
                .unwrap_or(0);
            if min_count < 2 {
                return Err(DsmlError::invalid(
                    "a class has fewer than 2 samples; cannot cross-validate",
                ));
            }
            if min_count < folds {
                warnings.push(format!(
                    "smallest class has {min_count} samples: using {min_count}-fold CV"
                ));
                folds = min_count;
            }
            let max_count = self
                .classes_
                .iter()
                .map(|c| y.iter().filter(|v| *v == c).count())
                .max()
                .unwrap_or(0);
            if max_count as f64 > 10.0 * min_count as f64 {
                warnings.push(
                    "strong class imbalance: consider scoring='balanced_accuracy' or 'f1_macro'"
                        .into(),
                );
            }
        }
        let mut fams = default_families(task, x.nrows());
        if let Some(inc) = &self.include {
            fams.retain(|f| inc.iter().any(|n| n.eq_ignore_ascii_case(&f.name)));
            if fams.is_empty() {
                return Err(DsmlError::invalid("`include` matched no model family"));
            }
        }
        let use_tpe = match self.optimizer.as_str() {
            "" | "bayes" => false,
            "tpe" => true,
            other => {
                return Err(DsmlError::param(
                    "optimizer",
                    format!("`{other}`: use \"bayes\" or \"tpe\""),
                ))
            }
        };
        let opts = CvOptions::default().folds(folds).scoring(&scoring);
        let per_family = self.time_budget_secs / fams.len() as f64;
        let mut rows: Vec<LeaderboardRow> = vec![];
        for (fi, f) in fams.iter().enumerate() {
            let tf = Instant::now();
            let mut bo = Opt::new(use_tpe, f.space.clone(), self.seed.wrapping_add(fi as u64));
            let mut best: Option<(Params, f64, f64)> = None;
            let mut evals = 0;
            let mut last_err: Option<String> = None;
            while evals < self.max_evals_per_model
                && (evals == 0 || tf.elapsed().as_secs_f64() < per_family)
            {
                let (u, p) = bo.ask();
                evals += 1;
                let r = Self::build(f, &p, has_nan)
                    .and_then(|m| cross_validate(m.as_ref(), x, y, &opts));
                match r {
                    Ok(r) if r.mean().is_finite() => {
                        bo.tell(u, r.mean());
                        if best.as_ref().map(|b| r.mean() > b.1).unwrap_or(true) {
                            best = Some((p, r.mean(), r.std()));
                        }
                    }
                    other => {
                        if let Err(e) = &other {
                            last_err = Some(e.to_string());
                        }
                        bo.tell(u, f64::NEG_INFINITY)
                    }
                }
                if f.space.is_empty() {
                    break;
                }
            }
            if let Some((p, s, sd)) = best {
                rows.push(LeaderboardRow {
                    model: f.name.clone(),
                    params: p,
                    cv_score: s,
                    cv_std: sd,
                    n_evals: evals,
                    seconds: tf.elapsed().as_secs_f64(),
                });
            } else {
                warnings.push(format!(
                    "{} failed on every configuration: {}",
                    f.name,
                    last_err.unwrap_or_default()
                ));
            }
        }
        rows.sort_by(|a, b| {
            b.cv_score
                .partial_cmp(&a.cv_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let top = rows.first().ok_or_else(|| {
            DsmlError::invalid(format!(
                "every model family failed: {}",
                warnings.join("; ")
            ))
        })?;
        let find = |n: &str| {
            fams.iter()
                .find(|f| f.name == n)
                .expect("family exists")
                .clone()
        };
        let mut best = Self::build(&find(&top.model), &top.params, has_nan)?;
        best.fit(x, y)?;
        self.best_ = Some(best);
        self.ensemble_.clear();
        if self.ensemble_size > 1 {
            for r in rows.iter().take(self.ensemble_size) {
                let mut m = Self::build(&find(&r.model), &r.params, has_nan)?;
                m.fit(x, y)?;
                if task == Task::Classification && m.predict_proba(&x.select_rows(&[0])).is_err() {
                    continue;
                }
                self.ensemble_.push(m);
            }
            if self.ensemble_.len() < 2 {
                self.ensemble_.clear();
            }
        }
        self.task = task;
        self.report_ = Some(AutoMLReport {
            task,
            scoring,
            leaderboard: rows,
            warnings,
            elapsed_secs: t0.elapsed().as_secs_f64(),
        });
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        let best = self
            .best_
            .as_ref()
            .ok_or_else(|| DsmlError::not_fitted("AutoML"))?;
        best.predict(x)
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.best_
            .as_ref()
            .ok_or_else(|| DsmlError::not_fitted("AutoML"))?
            .predict_proba(x)
    }
    fn classes(&self) -> &[f64] {
        &self.classes_
    }
    fn is_classifier(&self) -> bool {
        self.task == Task::Classification
    }
    fn box_clone(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }
    dsml_core::state_methods!();
}

impl AutoML {
    /// Prediction from the top-k ensemble (soft voting / averaging); falls back to the best model.
    pub fn predict_ensemble(&self, x: &Matrix) -> Result<Vec<f64>> {
        if self.ensemble_.is_empty() {
            return self.predict(x);
        }
        if self.task == Task::Classification {
            let k = self.classes_.len();
            let mut acc = Matrix::zeros(x.nrows(), k);
            for m in &self.ensemble_ {
                let p = m.predict_proba(x)?;
                for (ci, c) in m.classes().iter().enumerate() {
                    let j = self
                        .classes_
                        .iter()
                        .position(|v| v == c)
                        .expect("seen class");
                    for r in 0..x.nrows() {
                        acc.set(r, j, acc.get(r, j) + p.get(r, ci));
                    }
                }
            }
            Ok((0..x.nrows())
                .map(|r| self.classes_[dsml_learn::common::argmax(acc.row(r))])
                .collect())
        } else {
            let preds: Vec<Vec<f64>> = self
                .ensemble_
                .iter()
                .map(|m| m.predict(x))
                .collect::<Result<_>>()?;
            Ok((0..x.nrows())
                .map(|r| preds.iter().map(|p| p[r]).sum::<f64>() / preds.len() as f64)
                .collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_data::datasets;
    #[test]
    fn automl_classification_and_regression() {
        let (x, y) = datasets::make_classification(300, 6, 4, 3, 1.5, 0);
        let mut a = AutoML {
            max_evals_per_model: 4,
            cv_folds: 3,
            time_budget_secs: 30.0,
            ..Default::default()
        };
        a.fit(&x, &y).unwrap();
        let rep = a.report_.clone().unwrap();
        assert_eq!(rep.task, Task::Classification);
        assert!(rep.leaderboard.len() >= 6);
        assert!(rep.leaderboard[0].cv_score > 0.8, "{}", rep.render());
        assert!(a.score(&x, &y).unwrap() > 0.85);
        assert_eq!(a.predict_ensemble(&x).unwrap().len(), 300);
        let (xr, yr, _) = datasets::make_regression(200, 5, 3, 0.5, 1);
        let mut mut_x = xr.clone();
        mut_x.set(3, 1, f64::NAN);
        let mut r = AutoML {
            max_evals_per_model: 3,
            cv_folds: 3,
            include: Some(vec!["Ridge".into(), "HistGradientBoostingRegressor".into()]),
            ..Default::default()
        };
        r.fit(&mut_x, &yr).unwrap();
        let rep = r.report_.clone().unwrap();
        assert_eq!(rep.task, Task::Regression);
        assert_eq!(rep.leaderboard[0].model, "Ridge");
        assert!(rep.warnings.iter().any(|w| w.contains("missing")));
        assert!(rep.render().contains("Ridge"));
    }

    #[test]
    fn automl_with_tpe_optimizer() {
        let (x, y) = datasets::make_classification(300, 6, 4, 3, 1.5, 0);
        let mut a = AutoML {
            max_evals_per_model: 12,
            cv_folds: 3,
            optimizer: "tpe".into(),
            include: Some(vec![
                "HistGradientBoostingClassifier".into(),
                "LogisticRegression".into(),
            ]),
            ..Default::default()
        };
        a.fit(&x, &y).unwrap();
        let rep = a.report_.clone().unwrap();
        assert!(rep.leaderboard[0].cv_score > 0.8, "{}", rep.render());
        assert!(rep.leaderboard.iter().any(|r| r.n_evals > 8));
        a.optimizer = "grid".into();
        assert!(a.fit(&x, &y).is_err());
    }
}
