//! Feature selection: VarianceThreshold, univariate selection (SelectKBest,
//! SelectPercentile, SelectFpr) with f_classif / f_regression / chi2 /
//! mutual information, RFE, RFECV, SelectFromModel, SequentialFeatureSelector.

use crate::model_selection::{cross_validate, CvOptions};
use dsml_core::{DsmlError, Estimator, Matrix, Result, Transformer};
use dsml_numerical::distributions::{ChiSquared, Continuous, FDist};
use dsml_numerical::stats;

/// ANOVA F-statistic and p-value per feature (classification).
pub fn f_classif(x: &Matrix, y: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    dsml_core::validation::check_xy(x, y)?;
    let classes = dsml_core::validation::unique_labels(y);
    let labels = dsml_core::validation::encode_labels(y, &classes)?;
    let d = x.ncols();
    let mut counts = vec![0.0; classes.len()];
    labels.iter().for_each(|&c| counts[c] += 1.0);
    // for every class and feature the sum of `(value - offset)^power`, over row blocks in parallel
    let class_sums = |offset: &[f64], squared: bool| {
        const ROWS: usize = 8192;
        let threads = if x.len() > 100_000 {
            dsml_core::parallel::default_threads()
        } else {
            1
        };
        let parts = dsml_core::parallel::par_range(x.nrows().div_ceil(ROWS), threads, |b| {
            let mut sums = vec![0.0; classes.len() * d];
            for (i, &c) in labels.iter().enumerate().skip(b * ROWS).take(ROWS) {
                let at = c * d..(c + 1) * d;
                let sums = sums[at.clone()].iter_mut();
                for ((s, v), m) in sums.zip(x.row(i)).zip(&offset[at]) {
                    let v = v - m;
                    *s += if squared { v * v } else { v };
                }
            }
            sums
        });
        let mut total = vec![0.0; classes.len() * d];
        for part in parts {
            total.iter_mut().zip(part).for_each(|(a, b)| *a += b);
        }
        total
    };
    let sums = class_sums(&vec![0.0; classes.len() * d], false);
    let mut means = sums.clone();
    for (row, count) in means.chunks_mut(d.max(1)).zip(&counts) {
        row.iter_mut().for_each(|v| *v /= count);
    }
    let within = class_sums(&means, true);
    let (n, k) = (x.nrows() as f64, classes.len() as f64);
    let mut f = vec![];
    let mut p = vec![];
    for j in 0..d {
        let column = |m: &[f64]| -> f64 { m.iter().skip(j).step_by(d).sum() };
        let gm = column(&sums) / n;
        let ssw = column(&within);
        let ssb: f64 = (0..classes.len())
            .map(|c| counts[c] * (means[c * d + j] - gm).powi(2))
            .sum();
        let (d1, d2) = (k - 1.0, n - k);
        let fv = if ssw > 0.0 {
            (ssb / d1) / (ssw / d2)
        } else if ssb > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        f.push(fv);
        p.push(if fv.is_finite() {
            1.0 - FDist { d1, d2 }.cdf(fv)
        } else {
            0.0
        });
    }
    Ok((f, p))
}

/// Univariate linear-regression F-test per feature.
pub fn f_regression(x: &Matrix, y: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    dsml_core::validation::check_xy(x, y)?;
    let n = x.nrows() as f64;
    let mut f = vec![];
    let mut p = vec![];
    for j in 0..x.ncols() {
        let r = stats::pearson(&x.col(j), y);
        let r2 = (r * r).min(1.0 - 1e-15);
        let fv = r2 / (1.0 - r2) * (n - 2.0);
        f.push(fv);
        p.push(
            1.0 - FDist {
                d1: 1.0,
                d2: n - 2.0,
            }
            .cdf(fv),
        );
    }
    Ok((f, p))
}

/// Chi-squared statistic between non-negative features and class.
pub fn chi2(x: &Matrix, y: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    dsml_core::validation::check_xy(x, y)?;
    if x.as_slice().iter().any(|v| *v < 0.0) {
        return Err(DsmlError::invalid(
            "chi2 requires non-negative features (counts / frequencies)",
        ));
    }
    let classes = dsml_core::validation::unique_labels(y);
    let mut s = vec![];
    let mut p = vec![];
    let n_class: Vec<f64> = classes
        .iter()
        .map(|c| y.iter().filter(|v| *v == c).count() as f64 / y.len() as f64)
        .collect();
    for j in 0..x.ncols() {
        let col = x.col(j);
        let total: f64 = col.iter().sum();
        let mut stat = 0.0;
        for (ci, c) in classes.iter().enumerate() {
            let obs: f64 = col
                .iter()
                .zip(y)
                .filter(|(_, t)| *t == c)
                .map(|(v, _)| *v)
                .sum();
            let exp = total * n_class[ci];
            if exp > 0.0 {
                stat += (obs - exp).powi(2) / exp;
            }
        }
        s.push(stat);
        p.push(
            1.0 - ChiSquared {
                df: (classes.len() - 1).max(1) as f64,
            }
            .cdf(stat),
        );
    }
    Ok((s, p))
}

fn discretize(v: &[f64], bins: usize) -> Vec<i64> {
    let uniq = dsml_core::validation::unique_labels(v);
    if uniq.len() <= bins {
        return v
            .iter()
            .map(|x| uniq.iter().position(|u| u == x).expect("seen") as i64)
            .collect();
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let edges: Vec<f64> = (1..bins)
        .map(|i| stats::quantile_sorted(&s, i as f64 / bins as f64))
        .collect();
    v.iter()
        .map(|x| edges.partition_point(|e| e < x) as i64)
        .collect()
}

/// Mutual information between each (quantile-binned) feature and a discrete target.
pub fn mutual_info_classif(x: &Matrix, y: &[f64]) -> Result<Vec<f64>> {
    dsml_core::validation::check_xy(x, y)?;
    let yc: Vec<i64> = discretize(y, usize::MAX);
    Ok((0..x.ncols())
        .map(|j| dsml_evaluation::clustering::mutual_info_score(&discretize(&x.col(j), 10), &yc))
        .collect())
}

/// Mutual information with a continuous target (both binned).
pub fn mutual_info_regression(x: &Matrix, y: &[f64]) -> Result<Vec<f64>> {
    dsml_core::validation::check_xy(x, y)?;
    let yc = discretize(y, 10);
    Ok((0..x.ncols())
        .map(|j| dsml_evaluation::clustering::mutual_info_score(&discretize(&x.col(j), 10), &yc))
        .collect())
}

fn univariate(func: &str, x: &Matrix, y: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    match func {
        "f_classif" => f_classif(x, y),
        "f_regression" => f_regression(x, y),
        "chi2" => chi2(x, y),
        "mutual_info_classif" => mutual_info_classif(x, y).map(|s| {
            let n = s.len();
            (s, vec![f64::NAN; n])
        }),
        "mutual_info_regression" => mutual_info_regression(x, y).map(|s| {
            let n = s.len();
            (s, vec![f64::NAN; n])
        }),
        o => Err(DsmlError::invalid(format!("unknown score_func '{o}'"))),
    }
}

fn select_cols(x: &Matrix, support: &[usize], n_in: Option<usize>, name: &str) -> Result<Matrix> {
    let n = n_in.ok_or_else(|| DsmlError::not_fitted(name))?;
    if x.ncols() != n {
        return Err(DsmlError::shape(name, n, x.ncols()));
    }
    Ok(x.select_cols(support))
}

fn names(support: &[usize], input: &[String]) -> Vec<String> {
    support
        .iter()
        .map(|&j| input.get(j).cloned().unwrap_or_else(|| format!("x{j}")))
        .collect()
}

/// Remove features with variance ≤ threshold.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct VarianceThreshold {
    pub threshold: f64,
    pub variances_: Vec<f64>,
    pub support_: Vec<usize>,
    n_in: Option<usize>,
}
hyper_params!(VarianceThreshold, "VarianceThreshold"; threshold: f64);
impl Transformer for VarianceThreshold {
    fn name(&self) -> &'static str {
        "VarianceThreshold"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        self.variances_ = (0..x.ncols())
            .map(|j| stats::variance(&x.col(j), 0))
            .collect();
        self.support_ = (0..x.ncols())
            .filter(|&j| self.variances_[j] > self.threshold)
            .collect();
        if self.support_.is_empty() {
            return Err(DsmlError::invalid(
                "VarianceThreshold removed every feature",
            ));
        }
        self.n_in = Some(x.ncols());
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        select_cols(x, &self.support_, self.n_in, "VarianceThreshold")
    }
    fn feature_names_out(&self, input: &[String]) -> Vec<String> {
        names(&self.support_, input)
    }
    estimator_common!(Transformer);
}

/// Keep the k highest-scoring features (`k=0` → keep `percentile` %, or `alpha` p-value filter in "fpr" mode).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct SelectKBest {
    pub score_func: String,
    pub k: usize,
    pub percentile: f64,
    /// "k_best", "percentile" or "fpr" (p < alpha).
    pub mode: String,
    pub alpha: f64,
    pub scores_: Vec<f64>,
    pub pvalues_: Vec<f64>,
    pub support_: Vec<usize>,
    n_in: Option<usize>,
}
impl SelectKBest {
    pub fn new(score_func: &str, k: usize) -> Self {
        SelectKBest {
            score_func: score_func.into(),
            k,
            percentile: 10.0,
            mode: "k_best".into(),
            alpha: 0.05,
            scores_: vec![],
            pvalues_: vec![],
            support_: vec![],
            n_in: None,
        }
    }
    pub fn percentile(score_func: &str, percentile: f64) -> Self {
        SelectKBest {
            mode: "percentile".into(),
            percentile,
            ..Self::new(score_func, 0)
        }
    }
    pub fn fpr(score_func: &str, alpha: f64) -> Self {
        SelectKBest {
            mode: "fpr".into(),
            alpha,
            ..Self::new(score_func, 0)
        }
    }
}
/// Alias matching scikit-learn naming.
pub type SelectPercentile = SelectKBest;
hyper_params!(SelectKBest, "SelectKBest"; score_func: string, k: usize, percentile: f64, mode: string, alpha: f64);
impl Transformer for SelectKBest {
    fn name(&self) -> &'static str {
        "SelectKBest"
    }
    fn fit(&mut self, x: &Matrix, y: Option<&[f64]>) -> Result<()> {
        let y = y.ok_or_else(|| DsmlError::invalid("SelectKBest requires y"))?;
        let (s, p) = univariate(&self.score_func, x, y)?;
        let d = x.ncols();
        let mut order: Vec<usize> = (0..d).collect();
        order.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap_or(std::cmp::Ordering::Equal));
        let mut sup: Vec<usize> = match self.mode.as_str() {
            "percentile" => order
                .into_iter()
                .take(((d as f64 * self.percentile / 100.0).ceil() as usize).max(1))
                .collect(),
            "fpr" => (0..d).filter(|&j| p[j] < self.alpha).collect(),
            _ => order.into_iter().take(self.k.clamp(1, d)).collect(),
        };
        sup.sort_unstable();
        self.scores_ = s;
        self.pvalues_ = p;
        self.support_ = sup;
        self.n_in = Some(d);
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        select_cols(x, &self.support_, self.n_in, "SelectKBest")
    }
    fn feature_names_out(&self, input: &[String]) -> Vec<String> {
        names(&self.support_, input)
    }
    estimator_common!(Transformer);
}

fn importances(est: &dyn Estimator) -> Result<Vec<f64>> {
    est.feature_importances().ok_or_else(|| {
        DsmlError::unsupported(format!(
            "{} exposes no coef_/feature_importances_; use a linear model or tree ensemble",
            est.name()
        ))
    })
}

/// Recursive feature elimination (drops `step` least-important features per round).
#[derive(Clone, dsml_derive::State)]
pub struct RFE {
    pub estimator: Box<dyn Estimator>,
    pub n_features_to_select: usize,
    pub step: usize,
    pub support_: Vec<usize>,
    /// 1 = selected; larger = eliminated earlier.
    pub ranking_: Vec<usize>,
    n_in: Option<usize>,
}
impl RFE {
    pub fn new(estimator: Box<dyn Estimator>, n_features_to_select: usize) -> Self {
        RFE {
            estimator,
            n_features_to_select,
            step: 1,
            support_: vec![],
            ranking_: vec![],
            n_in: None,
        }
    }
    /// Elimination order: returns ranking for all features.
    fn eliminate(&self, x: &Matrix, y: &[f64], target: usize) -> Result<(Vec<usize>, Vec<usize>)> {
        let d = x.ncols();
        let mut alive: Vec<usize> = (0..d).collect();
        let mut rank = vec![1usize; d];
        let mut round = 0;
        let mut drops: Vec<Vec<usize>> = vec![];
        while alive.len() > target.max(1) {
            let mut m = self.estimator.box_clone();
            m.fit(&x.select_cols(&alive), y)?;
            let imp = importances(m.as_ref())?;
            let mut order: Vec<usize> = (0..alive.len()).collect();
            order.sort_by(|&a, &b| {
                imp[a]
                    .abs()
                    .partial_cmp(&imp[b].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let k = self.step.max(1).min(alive.len() - target.max(1));
            let gone: Vec<usize> = order[..k].iter().map(|&i| alive[i]).collect();
            alive.retain(|f| !gone.contains(f));
            drops.push(gone);
            round += 1;
        }
        for (r, g) in drops.iter().enumerate() {
            for &f in g {
                rank[f] = round - r + 1;
            }
        }
        Ok((alive, rank))
    }
}
hyper_params!(RFE, "RFE"; n_features_to_select: usize, step: usize);
impl Transformer for RFE {
    fn name(&self) -> &'static str {
        "RFE"
    }
    fn fit(&mut self, x: &Matrix, y: Option<&[f64]>) -> Result<()> {
        let y = y.ok_or_else(|| DsmlError::invalid("RFE requires y"))?;
        let (s, r) = self.eliminate(x, y, self.n_features_to_select)?;
        self.support_ = s;
        self.ranking_ = r;
        self.n_in = Some(x.ncols());
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        select_cols(x, &self.support_, self.n_in, "RFE")
    }
    fn feature_names_out(&self, input: &[String]) -> Vec<String> {
        names(&self.support_, input)
    }
    estimator_common!(Transformer);
}

/// RFE with the number of features chosen by cross-validation.
#[derive(Clone, dsml_derive::State)]
pub struct RFECV {
    pub rfe: RFE,
    pub cv: CvOptions,
    pub min_features_to_select: usize,
    pub cv_scores_: Vec<(usize, f64)>,
    pub n_features_: usize,
}
impl RFECV {
    pub fn new(estimator: Box<dyn Estimator>, cv: CvOptions) -> Self {
        RFECV {
            rfe: RFE::new(estimator, 1),
            cv,
            min_features_to_select: 1,
            cv_scores_: vec![],
            n_features_: 0,
        }
    }
}
hyper_params!(RFECV, "RFECV"; min_features_to_select: usize);
impl Transformer for RFECV {
    fn name(&self) -> &'static str {
        "RFECV"
    }
    fn fit(&mut self, x: &Matrix, y: Option<&[f64]>) -> Result<()> {
        let y = y.ok_or_else(|| DsmlError::invalid("RFECV requires y"))?;
        let (_, rank) = self.rfe.eliminate(x, y, self.min_features_to_select)?;
        let d = x.ncols();
        self.cv_scores_.clear();
        let max_rank = *rank.iter().max().unwrap_or(&1);
        let mut best = (f64::NEG_INFINITY, d);
        for r in 1..=max_rank {
            let feats: Vec<usize> = (0..d).filter(|&j| rank[j] <= r).collect();
            let s = cross_validate(
                self.rfe.estimator.as_ref(),
                &x.select_cols(&feats),
                y,
                &self.cv,
            )?
            .mean();
            self.cv_scores_.push((feats.len(), s));
            if s > best.0 + 1e-12 || (s >= best.0 - 1e-12 && feats.len() < best.1) {
                best = (s, feats.len());
            }
        }
        self.n_features_ = best.1;
        self.rfe.support_ = {
            let thr = (1..=max_rank)
                .find(|&r| (0..d).filter(|&j| rank[j] <= r).count() == best.1)
                .unwrap_or(max_rank);
            (0..d).filter(|&j| rank[j] <= thr).collect()
        };
        self.rfe.ranking_ = rank;
        self.rfe.n_in = Some(d);
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        self.rfe.transform(x)
    }
    fn feature_names_out(&self, input: &[String]) -> Vec<String> {
        names(&self.rfe.support_, input)
    }
    estimator_common!(Transformer);
}

/// Keep features whose importance ≥ threshold ("mean", "median", or a number given as string).
#[derive(Clone, dsml_derive::State)]
pub struct SelectFromModel {
    pub estimator: Box<dyn Estimator>,
    pub threshold: String,
    pub max_features: Option<usize>,
    pub support_: Vec<usize>,
    pub importances_: Vec<f64>,
    n_in: Option<usize>,
}
impl SelectFromModel {
    pub fn new(estimator: Box<dyn Estimator>, threshold: &str) -> Self {
        SelectFromModel {
            estimator,
            threshold: threshold.into(),
            max_features: None,
            support_: vec![],
            importances_: vec![],
            n_in: None,
        }
    }
}
hyper_params!(SelectFromModel, "SelectFromModel"; threshold: string, max_features: opt_usize);
impl Transformer for SelectFromModel {
    fn name(&self) -> &'static str {
        "SelectFromModel"
    }
    fn fit(&mut self, x: &Matrix, y: Option<&[f64]>) -> Result<()> {
        let y = y.ok_or_else(|| DsmlError::invalid("SelectFromModel requires y"))?;
        let mut m = self.estimator.box_clone();
        m.fit(x, y)?;
        let imp: Vec<f64> = importances(m.as_ref())?.iter().map(|v| v.abs()).collect();
        let thr = match self.threshold.as_str() {
            "mean" => stats::mean(&imp),
            "median" => stats::median(&imp),
            s => s
                .parse::<f64>()
                .map_err(|_| DsmlError::param("threshold", "use 'mean', 'median' or a number"))?,
        };
        let mut order: Vec<usize> = (0..imp.len()).filter(|&j| imp[j] >= thr).collect();
        order.sort_by(|&a, &b| {
            imp[b]
                .partial_cmp(&imp[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if let Some(k) = self.max_features {
            order.truncate(k);
        }
        order.sort_unstable();
        self.support_ = order;
        self.importances_ = imp;
        self.n_in = Some(x.ncols());
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        select_cols(x, &self.support_, self.n_in, "SelectFromModel")
    }
    fn feature_names_out(&self, input: &[String]) -> Vec<String> {
        names(&self.support_, input)
    }
    estimator_common!(Transformer);
}

/// Greedy forward (or backward) selection by cross-validated score.
#[derive(Clone, dsml_derive::State)]
pub struct SequentialFeatureSelector {
    pub estimator: Box<dyn Estimator>,
    pub n_features_to_select: usize,
    pub forward: bool,
    pub cv: CvOptions,
    pub support_: Vec<usize>,
    n_in: Option<usize>,
}
impl SequentialFeatureSelector {
    pub fn new(estimator: Box<dyn Estimator>, n_features_to_select: usize, forward: bool) -> Self {
        SequentialFeatureSelector {
            estimator,
            n_features_to_select,
            forward,
            cv: CvOptions::default().folds(3),
            support_: vec![],
            n_in: None,
        }
    }
}
hyper_params!(SequentialFeatureSelector, "SequentialFeatureSelector"; n_features_to_select: usize, forward: bool);
impl Transformer for SequentialFeatureSelector {
    fn name(&self) -> &'static str {
        "SequentialFeatureSelector"
    }
    fn fit(&mut self, x: &Matrix, y: Option<&[f64]>) -> Result<()> {
        let y = y.ok_or_else(|| DsmlError::invalid("SequentialFeatureSelector requires y"))?;
        let d = x.ncols();
        let target = self.n_features_to_select.clamp(1, d);
        let mut cur: Vec<usize> = if self.forward {
            vec![]
        } else {
            (0..d).collect()
        };
        while cur.len() != target {
            let cands: Vec<usize> = if self.forward {
                (0..d).filter(|j| !cur.contains(j)).collect()
            } else {
                cur.clone()
            };
            let mut best = (f64::NEG_INFINITY, cands[0]);
            for &c in &cands {
                let mut f = cur.clone();
                if self.forward {
                    f.push(c)
                } else {
                    f.retain(|v| *v != c)
                }
                f.sort_unstable();
                let s = cross_validate(self.estimator.as_ref(), &x.select_cols(&f), y, &self.cv)?
                    .mean();
                if s > best.0 {
                    best = (s, c);
                }
            }
            if self.forward {
                cur.push(best.1)
            } else {
                cur.retain(|v| *v != best.1)
            }
        }
        cur.sort_unstable();
        self.support_ = cur;
        self.n_in = Some(d);
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        select_cols(x, &self.support_, self.n_in, "SequentialFeatureSelector")
    }
    fn feature_names_out(&self, input: &[String]) -> Vec<String> {
        names(&self.support_, input)
    }
    estimator_common!(Transformer);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::{LinearRegression, LogisticRegression};
    use dsml_core::Rng;
    fn data() -> (Matrix, Vec<f64>) {
        // features 0 and 1 informative, 2..6 noise
        let mut rng = Rng::new(3);
        let x = Matrix::from_fn(300, 6, |_, _| rng.normal());
        let y: Vec<f64> = (0..300)
            .map(|i| {
                f64::from(u8::from(
                    2.0 * x.get(i, 0) - 1.5 * x.get(i, 1) + 0.3 * rng.normal() > 0.0,
                ))
            })
            .collect();
        (x, y)
    }
    #[test]
    fn univariate_and_wrappers() {
        let (x, y) = data();
        let mut kb = SelectKBest::new("f_classif", 2);
        kb.fit(&x, Some(&y)).unwrap();
        assert_eq!(kb.support_, vec![0, 1]);
        let mut mi = SelectKBest::new("mutual_info_classif", 2);
        mi.fit(&x, Some(&y)).unwrap();
        assert_eq!(mi.support_, vec![0, 1]);
        let mut fp = SelectKBest::fpr("f_classif", 0.001);
        fp.fit(&x, Some(&y)).unwrap();
        assert!(fp.support_.contains(&0) && fp.support_.len() <= 3);
        let counts = x.map(f64::abs);
        assert!(chi2(&counts, &y).is_ok());
        let mut rfe = RFE::new(Box::new(LogisticRegression::default()), 2);
        rfe.fit(&x, Some(&y)).unwrap();
        assert_eq!(rfe.support_, vec![0, 1]);
        assert_eq!(rfe.ranking_[0], 1);
        let mut sfm = SelectFromModel::new(Box::new(LogisticRegression::default()), "mean");
        sfm.fit(&x, Some(&y)).unwrap();
        assert_eq!(sfm.support_, vec![0, 1]);
        let mut rcv = RFECV::new(
            Box::new(LogisticRegression::default()),
            CvOptions::default().folds(3).scoring("accuracy"),
        );
        rcv.fit(&x, Some(&y)).unwrap();
        assert!(
            rcv.n_features_ >= 2 && rcv.n_features_ <= 4,
            "{}",
            rcv.n_features_
        );
        let mut sfs =
            SequentialFeatureSelector::new(Box::new(LogisticRegression::default()), 2, true);
        sfs.fit(&x, Some(&y)).unwrap();
        assert_eq!(sfs.support_, vec![0, 1]);
        let yr: Vec<f64> = (0..300).map(|i| 3.0 * x.get(i, 4)).collect();
        let (f, _) = f_regression(&x, &yr).unwrap();
        assert!(f[4] > f[0]);
        let _ = LinearRegression::default();
        let mut vt = VarianceThreshold::default();
        let mut xc = x.clone();
        for r in 0..300 {
            xc.set(r, 5, 1.0);
        }
        assert_eq!(vt.fit_transform(&xc, None).unwrap().ncols(), 5);
    }

    #[test]
    fn f_classif_matches_the_definition() {
        let mut rng = dsml_core::Rng::new(3);
        let (n, d) = (20_000, 7);
        let y: Vec<f64> = (0..n).map(|i| (i * i % 3) as f64 * 2.0 - 1.0).collect();
        let x = Matrix::from_fn(n, d, |i, j| 50.0 + rng.normal() + y[i] * j as f64 * 0.02);
        let (f, p) = f_classif(&x, &y).unwrap();
        for j in 0..d {
            let col = x.col(j);
            let gm = stats::mean(&col);
            let (mut between, mut within) = (0.0, 0.0);
            let mut k = 0.0;
            for c in dsml_core::validation::unique_labels(&y) {
                let group: Vec<f64> = (0..n).filter(|&i| y[i] == c).map(|i| col[i]).collect();
                let m = stats::mean(&group);
                between += group.len() as f64 * (m - gm).powi(2);
                within += group.iter().map(|v| (v - m).powi(2)).sum::<f64>();
                k += 1.0;
            }
            let want = (between / (k - 1.0)) / (within / (n as f64 - k));
            assert!(
                (f[j] - want).abs() < 1e-8 * want.max(1.0),
                "{} {want}",
                f[j]
            );
            assert!((0.0..=1.0).contains(&p[j]));
        }
    }
}
