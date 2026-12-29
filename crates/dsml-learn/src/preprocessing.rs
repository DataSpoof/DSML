//! Preprocessing transformers: scalers (Standard, MinMax, Robust, MaxAbs), Normalizer,
//! Binarizer, encoders (OneHot, Ordinal, Label, Target), imputers (Simple, KNN,
//! Iterative), MissingIndicator, PowerTransformer (Yeo-Johnson / Box-Cox),
//! QuantileTransformer, PolynomialFeatures, SplineTransformer-free KBinsDiscretizer,
//! FunctionTransformer.
//!
//! Imputers and MissingIndicator accept NaN; every other transformer rejects
//! non-finite input with an actionable error.

use dsml_core::{DsmlError, Matrix, Result, Transformer};
use dsml_numerical::stats;

fn fitted(n: Option<usize>, x: &Matrix, name: &str) -> Result<()> {
    let n = n.ok_or_else(|| DsmlError::not_fitted(name))?;
    if x.ncols() != n {
        return Err(DsmlError::shape(format!("{name}.transform"), n, x.ncols()));
    }
    Ok(())
}

fn finite_cols(x: &Matrix, j: usize) -> Vec<f64> {
    x.col(j).into_iter().filter(|v| !v.is_nan()).collect()
}

// ---------------------------------------------------------------- StandardScaler
/// Standardise features to zero mean / unit variance.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct StandardScaler {
    pub with_mean: bool,
    pub with_std: bool,
    pub mean_: Vec<f64>,
    pub scale_: Vec<f64>,
    n_seen: f64,
    m2: Vec<f64>,
    n_features: Option<usize>,
}
impl Default for StandardScaler {
    fn default() -> Self {
        StandardScaler {
            with_mean: true,
            with_std: true,
            mean_: vec![],
            scale_: vec![],
            n_seen: 0.0,
            m2: vec![],
            n_features: None,
        }
    }
}
impl StandardScaler {
    pub fn new() -> Self {
        Self::default()
    }
    pub(crate) fn from_stats(
        mean: Vec<f64>,
        scale: Vec<f64>,
        with_mean: bool,
        with_std: bool,
    ) -> Self {
        let d = mean.len();
        StandardScaler {
            with_mean,
            with_std,
            mean_: mean,
            scale_: scale,
            n_seen: 0.0,
            m2: vec![0.0; d],
            n_features: Some(d),
        }
    }
    /// Incremental update (Chan et al. parallel variance).
    pub fn partial_fit(&mut self, x: &Matrix) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let d = x.ncols();
        if self.n_features.is_none() {
            self.mean_ = vec![0.0; d];
            self.m2 = vec![0.0; d];
            self.n_seen = 0.0;
        } else {
            fitted(self.n_features, x, "StandardScaler")?;
        }
        let nb = x.nrows() as f64;
        let bm = x.col_means();
        for j in 0..d {
            let bm2: f64 = x.col(j).iter().map(|v| (v - bm[j]).powi(2)).sum();
            let delta = bm[j] - self.mean_[j];
            let n = self.n_seen + nb;
            self.m2[j] += bm2 + delta * delta * self.n_seen * nb / n;
            self.mean_[j] += delta * nb / n;
        }
        self.n_seen += nb;
        self.scale_ = self
            .m2
            .iter()
            .map(|m| {
                let s = (m / self.n_seen).sqrt();
                if s > 0.0 {
                    s
                } else {
                    1.0
                }
            })
            .collect();
        self.n_features = Some(d);
        Ok(())
    }
}
hyper_params!(StandardScaler, "StandardScaler"; with_mean: bool, with_std: bool);
impl Transformer for StandardScaler {
    fn name(&self) -> &'static str {
        "StandardScaler"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        self.n_features = None;
        self.partial_fit(x)
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "StandardScaler")?;
        dsml_core::validation::check_finite(x, "X")?;
        Ok(Matrix::from_fn(x.nrows(), x.ncols(), |r, c| {
            let v = x.get(r, c) - if self.with_mean { self.mean_[c] } else { 0.0 };
            if self.with_std {
                v / self.scale_[c]
            } else {
                v
            }
        }))
    }
    fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "StandardScaler")?;
        Ok(Matrix::from_fn(x.nrows(), x.ncols(), |r, c| {
            let v = if self.with_std {
                x.get(r, c) * self.scale_[c]
            } else {
                x.get(r, c)
            };
            v + if self.with_mean { self.mean_[c] } else { 0.0 }
        }))
    }
    estimator_common!(Transformer);
}

// ---------------------------------------------------------------- MinMax / MaxAbs / Robust
/// Scale each feature to `[min, max]` (default [0, 1]).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct MinMaxScaler {
    pub feature_min: f64,
    pub feature_max: f64,
    pub clip: bool,
    pub data_min_: Vec<f64>,
    pub data_max_: Vec<f64>,
    n_features: Option<usize>,
}
impl Default for MinMaxScaler {
    fn default() -> Self {
        MinMaxScaler {
            feature_min: 0.0,
            feature_max: 1.0,
            clip: false,
            data_min_: vec![],
            data_max_: vec![],
            n_features: None,
        }
    }
}
hyper_params!(MinMaxScaler, "MinMaxScaler"; feature_min: f64, feature_max: f64, clip: bool);
impl Transformer for MinMaxScaler {
    fn name(&self) -> &'static str {
        "MinMaxScaler"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let (mn, mx) = x.col_min_max();
        self.data_min_ = mn;
        self.data_max_ = mx;
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "MinMaxScaler")?;
        let (a, b) = (self.feature_min, self.feature_max);
        Ok(Matrix::from_fn(x.nrows(), x.ncols(), |r, c| {
            let range = self.data_max_[c] - self.data_min_[c];
            let s = if range > 0.0 {
                (x.get(r, c) - self.data_min_[c]) / range
            } else {
                0.0
            };
            let v = a + s * (b - a);
            if self.clip {
                v.clamp(a, b)
            } else {
                v
            }
        }))
    }
    fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "MinMaxScaler")?;
        let (a, b) = (self.feature_min, self.feature_max);
        Ok(Matrix::from_fn(x.nrows(), x.ncols(), |r, c| {
            self.data_min_[c]
                + (x.get(r, c) - a) / (b - a) * (self.data_max_[c] - self.data_min_[c])
        }))
    }
    estimator_common!(Transformer);
}

/// `f` of consecutive parts of the rows of `x`, in parallel if there are many.
fn row_parts<R: Send>(x: &Matrix, f: impl Fn(&[f64]) -> R + Sync) -> Vec<R> {
    const ROWS: usize = 8192;
    let threads = if x.len() > 1 << 18 {
        dsml_core::parallel::default_threads()
    } else {
        1
    };
    dsml_core::parallel::par_range(x.nrows().div_ceil(ROWS), threads, |b| {
        let end = ((b + 1) * ROWS).min(x.nrows());
        f(&x.as_slice()[b * ROWS * x.ncols()..end * x.ncols()])
    })
}

/// Scale by the maximum absolute value (preserves sparsity / sign).
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct MaxAbsScaler {
    pub max_abs_: Vec<f64>,
    n_features: Option<usize>,
}
hyper_params!(MaxAbsScaler, "MaxAbsScaler";);
impl Transformer for MaxAbsScaler {
    fn name(&self) -> &'static str {
        "MaxAbsScaler"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let part = |rows: &[f64]| {
            let mut most = vec![0.0f64; x.ncols()];
            dsml_core::simd::vectorize(|| {
                for row in rows.chunks_exact(x.ncols()) {
                    for (m, v) in most.iter_mut().zip(row) {
                        *m = if v.abs() > *m { v.abs() } else { *m };
                    }
                }
            });
            most
        };
        let parts = row_parts(x, part);
        self.max_abs_ = (0..x.ncols())
            .map(|j| parts.iter().fold(0.0f64, |a, p| a.max(p[j])))
            .map(|m| if m > 0.0 { m } else { 1.0 })
            .collect();
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "MaxAbsScaler")?;
        Ok(Matrix::from_row_fn(x.nrows(), x.ncols(), |r, out| {
            for ((o, v), m) in out.iter_mut().zip(x.row(r)).zip(&self.max_abs_) {
                *o = v / m;
            }
        }))
    }
    fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        Ok(Matrix::from_fn(x.nrows(), x.ncols(), |r, c| {
            x.get(r, c) * self.max_abs_[c]
        }))
    }
    estimator_common!(Transformer);
}

/// Robust scaling with median and inter-quantile range (outlier resistant).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct RobustScaler {
    pub q_low: f64,
    pub q_high: f64,
    pub center_: Vec<f64>,
    pub scale_: Vec<f64>,
    n_features: Option<usize>,
}
impl Default for RobustScaler {
    fn default() -> Self {
        RobustScaler {
            q_low: 0.25,
            q_high: 0.75,
            center_: vec![],
            scale_: vec![],
            n_features: None,
        }
    }
}
hyper_params!(RobustScaler, "RobustScaler"; q_low: f64, q_high: f64);
impl Transformer for RobustScaler {
    fn name(&self) -> &'static str {
        "RobustScaler"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        // one sort per column (columns in parallel) serves all three quantiles
        let threads = dsml_core::parallel::default_threads();
        let (q_low, q_high) = (self.q_low, self.q_high);
        let per_col = dsml_core::parallel::par_range(x.ncols(), threads, |j| {
            let c = stats::sorted(&x.col(j));
            let s = stats::quantile_sorted(&c, q_high) - stats::quantile_sorted(&c, q_low);
            (
                stats::quantile_sorted(&c, 0.5),
                if s > 0.0 { s } else { 1.0 },
            )
        });
        self.center_ = per_col.iter().map(|p| p.0).collect();
        self.scale_ = per_col.iter().map(|p| p.1).collect();
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "RobustScaler")?;
        Ok(Matrix::from_fn(x.nrows(), x.ncols(), |r, c| {
            (x.get(r, c) - self.center_[c]) / self.scale_[c]
        }))
    }
    fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        Ok(Matrix::from_fn(x.nrows(), x.ncols(), |r, c| {
            x.get(r, c) * self.scale_[c] + self.center_[c]
        }))
    }
    estimator_common!(Transformer);
}

// ---------------------------------------------------------------- Normalizer / Binarizer
/// Row-wise normalisation to unit "l1", "l2" or "max" norm.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Normalizer {
    pub norm: String,
}
impl Default for Normalizer {
    fn default() -> Self {
        Normalizer { norm: "l2".into() }
    }
}
hyper_params!(Normalizer, "Normalizer"; norm: string);
impl Transformer for Normalizer {
    fn name(&self) -> &'static str {
        "Normalizer"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut out = x.clone();
        for r in 0..out.nrows() {
            let row = out.row_mut(r);
            let n = match self.norm.as_str() {
                "l1" => row.iter().map(|v| v.abs()).sum::<f64>(),
                "max" => row.iter().fold(0.0f64, |a, v| a.max(v.abs())),
                _ => row.iter().map(|v| v * v).sum::<f64>().sqrt(),
            };
            if n > 0.0 {
                row.iter_mut().for_each(|v| *v /= n);
            }
        }
        Ok(out)
    }
    estimator_common!(Transformer);
}

/// Threshold features to {0, 1}.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct Binarizer {
    pub threshold: f64,
}
hyper_params!(Binarizer, "Binarizer"; threshold: f64);
impl Transformer for Binarizer {
    fn name(&self) -> &'static str {
        "Binarizer"
    }
    fn fit(&mut self, _x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        Ok(x.map(|v| if v > self.threshold { 1.0 } else { 0.0 }))
    }
    estimator_common!(Transformer);
}

// ---------------------------------------------------------------- Encoders
/// One-hot encoding of numeric category codes (use `OrdinalEncoder::fit_strings`
/// for text categories). Unknown categories → all zeros (`handle_unknown="ignore"`)
/// or an error. Optional `drop_first` and `min_frequency` (rare → "infrequent" column).
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct OneHotEncoder {
    pub handle_unknown_ignore: bool,
    pub drop_first: bool,
    pub min_frequency: usize,
    pub categories_: Vec<Vec<f64>>,
    infrequent: Vec<bool>,
    n_features: Option<usize>,
}
impl OneHotEncoder {
    pub fn new() -> Self {
        OneHotEncoder {
            handle_unknown_ignore: true,
            ..Default::default()
        }
    }
}
hyper_params!(OneHotEncoder, "OneHotEncoder"; handle_unknown_ignore: bool, drop_first: bool, min_frequency: usize);
impl Transformer for OneHotEncoder {
    fn name(&self) -> &'static str {
        "OneHotEncoder"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        self.categories_.clear();
        self.infrequent.clear();
        for j in 0..x.ncols() {
            let col = x.col(j);
            let mut cats = dsml_core::validation::unique_labels(&col);
            let mut has_inf = false;
            if self.min_frequency > 1 {
                let before = cats.len();
                cats.retain(|c| col.iter().filter(|v| *v == c).count() >= self.min_frequency);
                has_inf = cats.len() < before;
            }
            self.categories_.push(cats);
            self.infrequent.push(has_inf);
        }
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "OneHotEncoder")?;
        let widths: Vec<usize> = self
            .categories_
            .iter()
            .zip(&self.infrequent)
            .map(|(c, i)| c.len() + usize::from(*i) - usize::from(self.drop_first))
            .collect();
        let total: usize = widths.iter().sum();
        let mut out = Matrix::zeros(x.nrows(), total);
        for r in 0..x.nrows() {
            let mut off = 0;
            for j in 0..x.ncols() {
                let v = x.get(r, j);
                let pos = self.categories_[j].iter().position(|c| *c == v);
                let slot = match pos {
                    Some(p) => Some(p),
                    None if self.infrequent[j] => Some(self.categories_[j].len()),
                    None if self.handle_unknown_ignore => None,
                    None => return Err(DsmlError::invalid(format!("OneHotEncoder: unknown category {v} in column {j} (set handle_unknown_ignore=true)"))),
                };
                if let Some(s) = slot {
                    if !(self.drop_first && s == 0) {
                        out.set(r, off + s - usize::from(self.drop_first), 1.0);
                    }
                }
                off += widths[j];
            }
        }
        Ok(out)
    }
    fn feature_names_out(&self, input: &[String]) -> Vec<String> {
        let mut names = vec![];
        for (j, cats) in self.categories_.iter().enumerate() {
            let base = input.get(j).cloned().unwrap_or_else(|| format!("x{j}"));
            for (k, c) in cats.iter().enumerate() {
                if self.drop_first && k == 0 {
                    continue;
                }
                names.push(format!("{base}_{c}"));
            }
            if self.infrequent[j] {
                names.push(format!("{base}_infrequent"));
            }
        }
        names
    }
    estimator_common!(Transformer);
}

/// Ordinal encoding: string categories → integer codes (unknown → `unknown_value`).
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct OrdinalEncoder {
    pub categories_: Vec<Vec<String>>,
    pub unknown_value: f64,
}
impl OrdinalEncoder {
    /// Fit on string columns (outer vec = columns).
    pub fn fit_strings(&mut self, cols: &[Vec<String>]) {
        self.categories_ = cols
            .iter()
            .map(|c| {
                let mut u: Vec<String> = c.clone();
                u.sort();
                u.dedup();
                u
            })
            .collect();
    }
    pub fn transform_strings(&self, cols: &[Vec<String>]) -> Result<Matrix> {
        if cols.len() != self.categories_.len() {
            return Err(DsmlError::shape(
                "OrdinalEncoder",
                self.categories_.len(),
                cols.len(),
            ));
        }
        let n = cols.first().map(|c| c.len()).unwrap_or(0);
        Ok(Matrix::from_fn(n, cols.len(), |r, j| {
            self.categories_[j]
                .binary_search(&cols[j][r])
                .map(|p| p as f64)
                .unwrap_or(self.unknown_value)
        }))
    }
    pub fn inverse_strings(&self, m: &Matrix) -> Vec<Vec<String>> {
        (0..m.ncols())
            .map(|j| {
                (0..m.nrows())
                    .map(|r| {
                        self.categories_[j]
                            .get(m.get(r, j) as usize)
                            .cloned()
                            .unwrap_or_default()
                    })
                    .collect()
            })
            .collect()
    }
}

/// Label encoder: string labels ↔ 0..k codes.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct LabelEncoder {
    pub classes_: Vec<String>,
}
impl LabelEncoder {
    pub fn fit_transform(&mut self, y: &[String]) -> Vec<f64> {
        let mut c = y.to_vec();
        c.sort();
        c.dedup();
        self.classes_ = c;
        self.transform(y).expect("seen")
    }
    pub fn transform(&self, y: &[String]) -> Result<Vec<f64>> {
        y.iter()
            .map(|s| {
                self.classes_
                    .binary_search(s)
                    .map(|p| p as f64)
                    .map_err(|_| DsmlError::invalid(format!("unseen label '{s}'")))
            })
            .collect()
    }
    pub fn inverse_transform(&self, y: &[f64]) -> Vec<String> {
        y.iter()
            .map(|v| self.classes_.get(*v as usize).cloned().unwrap_or_default())
            .collect()
    }
}

/// Target (mean) encoding of category codes with smoothing towards the global mean.
/// Fit with `fit_cv` to get out-of-fold encodings for the training data (avoids leakage).
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct TargetEncoder {
    pub smoothing: f64,
    maps: Vec<Vec<(f64, f64)>>,
    global: f64,
    n_features: Option<usize>,
}
impl TargetEncoder {
    pub fn new(smoothing: f64) -> Self {
        TargetEncoder {
            smoothing,
            ..Default::default()
        }
    }
    fn build(&self, x: &Matrix, y: &[f64]) -> (Vec<Vec<(f64, f64)>>, f64) {
        let g = y.iter().sum::<f64>() / y.len().max(1) as f64;
        let maps = (0..x.ncols())
            .map(|j| {
                let col = x.col(j);
                dsml_core::validation::unique_labels(&col)
                    .into_iter()
                    .map(|c| {
                        let vals: Vec<f64> = col
                            .iter()
                            .zip(y)
                            .filter(|(v, _)| **v == c)
                            .map(|(_, t)| *t)
                            .collect();
                        let n = vals.len() as f64;
                        (
                            c,
                            (vals.iter().sum::<f64>() + self.smoothing * g) / (n + self.smoothing),
                        )
                    })
                    .collect()
            })
            .collect();
        (maps, g)
    }
    /// Out-of-fold encoded training matrix (k folds) and fitted full-data mapping.
    pub fn fit_cv(&mut self, x: &Matrix, y: &[f64], k: usize) -> Result<Matrix> {
        dsml_core::validation::check_xy(x, y)?;
        let n = x.nrows();
        let mut out = Matrix::zeros(n, x.ncols());
        for f in 0..k.max(2) {
            let tr: Vec<usize> = (0..n).filter(|i| i % k.max(2) != f).collect();
            let te: Vec<usize> = (0..n).filter(|i| i % k.max(2) == f).collect();
            let (maps, g) = self.build(
                &x.select_rows(&tr),
                &tr.iter().map(|&i| y[i]).collect::<Vec<_>>(),
            );
            for &i in &te {
                for j in 0..x.ncols() {
                    let v = maps[j]
                        .iter()
                        .find(|(c, _)| *c == x.get(i, j))
                        .map(|p| p.1)
                        .unwrap_or(g);
                    out.set(i, j, v);
                }
            }
        }
        let (maps, g) = self.build(x, y);
        self.maps = maps;
        self.global = g;
        self.n_features = Some(x.ncols());
        Ok(out)
    }
}
hyper_params!(TargetEncoder, "TargetEncoder"; smoothing: f64);
impl Transformer for TargetEncoder {
    fn name(&self) -> &'static str {
        "TargetEncoder"
    }
    fn fit(&mut self, x: &Matrix, y: Option<&[f64]>) -> Result<()> {
        let y = y.ok_or_else(|| DsmlError::invalid("TargetEncoder requires y"))?;
        dsml_core::validation::check_xy(x, y)?;
        let (m, g) = self.build(x, y);
        self.maps = m;
        self.global = g;
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "TargetEncoder")?;
        Ok(Matrix::from_fn(x.nrows(), x.ncols(), |r, j| {
            self.maps[j]
                .iter()
                .find(|(c, _)| *c == x.get(r, j))
                .map(|p| p.1)
                .unwrap_or(self.global)
        }))
    }
    estimator_common!(Transformer);
}

// ---------------------------------------------------------------- Imputers
/// Simple imputation by "mean", "median", "most_frequent" or "constant".
#[derive(Clone, Debug, dsml_derive::State)]
pub struct SimpleImputer {
    pub strategy: String,
    pub fill_value: f64,
    pub statistics_: Vec<f64>,
    n_features: Option<usize>,
}
impl SimpleImputer {
    pub fn new(strategy: &str) -> Self {
        SimpleImputer {
            strategy: strategy.into(),
            fill_value: 0.0,
            statistics_: vec![],
            n_features: None,
        }
    }
}
impl Default for SimpleImputer {
    fn default() -> Self {
        SimpleImputer::new("mean")
    }
}
hyper_params!(SimpleImputer, "SimpleImputer"; strategy: string, fill_value: f64);
impl Transformer for SimpleImputer {
    fn name(&self) -> &'static str {
        "SimpleImputer"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        if x.as_slice().iter().any(|v| v.is_infinite()) {
            return Err(DsmlError::invalid("SimpleImputer: X contains infinity"));
        }
        self.statistics_ = (0..x.ncols())
            .map(|j| {
                let c = finite_cols(x, j);
                if c.is_empty() {
                    return self.fill_value;
                }
                match self.strategy.as_str() {
                    "median" => stats::median(&c),
                    "most_frequent" => stats::mode(&c),
                    "constant" => self.fill_value,
                    _ => stats::mean(&c),
                }
            })
            .collect();
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "SimpleImputer")?;
        Ok(Matrix::from_fn(x.nrows(), x.ncols(), |r, c| {
            let v = x.get(r, c);
            if v.is_nan() {
                self.statistics_[c]
            } else {
                v
            }
        }))
    }
    estimator_common!(Transformer);
}

/// Binary indicator columns for missing values (only for columns with NaN at fit time).
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct MissingIndicator {
    pub features_: Vec<usize>,
    n_features: Option<usize>,
}
hyper_params!(MissingIndicator, "MissingIndicator";);
impl Transformer for MissingIndicator {
    fn name(&self) -> &'static str {
        "MissingIndicator"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        let part = |rows: &[f64]| {
            let mut missing = vec![0u64; x.ncols()];
            dsml_core::simd::vectorize(|| {
                for row in rows.chunks_exact(x.ncols()) {
                    for (m, v) in missing.iter_mut().zip(row) {
                        *m |= u64::from(v.is_nan());
                    }
                }
            });
            missing
        };
        let parts = row_parts(x, part);
        self.features_ = (0..x.ncols())
            .filter(|&j| parts.iter().any(|p| p[j] != 0))
            .collect();
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "MissingIndicator")?;
        let all = self.features_.len() == x.ncols();
        Ok(Matrix::from_row_fn(
            x.nrows(),
            self.features_.len(),
            |r, out| {
                let row = x.row(r);
                if all {
                    for (o, v) in out.iter_mut().zip(row) {
                        *o = if v.is_nan() { 1.0 } else { 0.0 };
                    }
                } else {
                    for (o, &j) in out.iter_mut().zip(&self.features_) {
                        *o = f64::from(u8::from(row[j].is_nan()));
                    }
                }
            },
        ))
    }
    fn feature_names_out(&self, input: &[String]) -> Vec<String> {
        self.features_
            .iter()
            .map(|&j| {
                format!(
                    "missing_{}",
                    input.get(j).cloned().unwrap_or_else(|| format!("x{j}"))
                )
            })
            .collect()
    }
    estimator_common!(Transformer);
}

/// k-NN imputation: missing entries replaced by the mean of the k nearest rows,
/// measured with a NaN-aware Euclidean distance over jointly observed features.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct KNNImputer {
    pub n_neighbors: usize,
    data: Matrix,
    n_features: Option<usize>,
}
impl KNNImputer {
    pub fn new(n_neighbors: usize) -> Self {
        KNNImputer {
            n_neighbors,
            data: Matrix::zeros(0, 0),
            n_features: None,
        }
    }
}
/// Squared differences over the jointly observed features, and how many there are, between one
/// row and up to [`NAN_TILE`] others, whose values come feature by feature.
#[inline(always)]
fn nan_distances(row: &[f64], tile: &[f64], len: usize, out: &mut [f64]) {
    let mut sum = [0.0f64; NAN_TILE];
    let mut seen = [0.0f64; NAN_TILE];
    let (sum, seen) = (&mut sum[..len], &mut seen[..len]);
    for (x, column) in row.iter().zip(tile.chunks_exact(len)) {
        if x.is_nan() {
            continue;
        }
        for ((s, n), y) in sum.iter_mut().zip(seen.iter_mut()).zip(column) {
            let (add, one) = if y.is_nan() {
                (0.0, 0.0)
            } else {
                ((x - y) * (x - y), 1.0)
            };
            *s += add;
            *n += one;
        }
    }
    let d = row.len() as f64;
    for ((o, s), n) in out.iter_mut().zip(sum).zip(seen) {
        // infinite if no feature is observed in both
        let v = (*s * d / *n).sqrt();
        *o = if *n > 0.0 { v } else { f64::INFINITY };
    }
}
/// Update the `k` nearest rows with a value in `column`, sorted by distance, then row.
#[inline(always)]
fn nearest_donors(
    best: &mut Vec<(f64, usize)>,
    k: usize,
    base: usize,
    dist: &[f64],
    column: &[f64],
) {
    const L: usize = 16;
    for (b, dists) in dist.chunks(L).enumerate() {
        let limit = match best.last() {
            Some(last) if best.len() == k => last.0,
            _ => f64::INFINITY,
        };
        // later rows lose ties, so only smaller distances matter
        if !dists.iter().fold(false, |any, d| any | (*d < limit)) {
            continue;
        }
        for (i, d) in dists.iter().enumerate() {
            let i = b * L + i;
            if !d.is_finite() || column[i].is_nan() || (best.len() == k && *d >= best[k - 1].0) {
                continue;
            }
            let at = best.partition_point(|b| b.0 <= *d);
            best.insert(at, (*d, base + i));
            best.truncate(k);
        }
    }
}
/// Rows per tile of [`nan_distances`].
const NAN_TILE: usize = 128;

hyper_params!(KNNImputer, "KNNImputer"; n_neighbors: usize);
impl Transformer for KNNImputer {
    fn name(&self) -> &'static str {
        "KNNImputer"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        self.data = x.clone();
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "KNNImputer")?;
        let mut out = x.clone();
        let col_means: Vec<f64> = (0..x.ncols())
            .map(|j| {
                let c = finite_cols(&self.data, j);
                if c.is_empty() {
                    0.0
                } else {
                    stats::mean(&c)
                }
            })
            .collect();
        let (n, d) = self.data.shape();
        let incomplete: Vec<usize> = (0..x.nrows())
            .filter(|&r| x.row(r).iter().any(|v| v.is_nan()))
            .collect();
        if n == 0 || self.n_neighbors == 0 {
            for r in incomplete {
                for (v, m) in out.row_mut(r).iter_mut().zip(&col_means) {
                    *v = if v.is_nan() { *m } else { *v };
                }
            }
            return Ok(out);
        }
        let mut tiles = vec![0.0; n * d];
        for (t, tile) in tiles.chunks_mut(NAN_TILE * d).enumerate() {
            let len = tile.len() / d;
            for (j, column) in tile.chunks_exact_mut(len).enumerate() {
                for (i, v) in column.iter_mut().enumerate() {
                    *v = self.data.get(t * NAN_TILE + i, j);
                }
            }
        }
        let threads = if incomplete.len() * n * d > 1 << 18 {
            dsml_core::parallel::default_threads()
        } else {
            1
        };
        // the nearest donors (distance, row) of every missing value, in order; ties by row
        const ROWS: usize = 16;
        let parts = dsml_core::parallel::par_range(incomplete.len().div_ceil(ROWS), threads, |b| {
            let rows = &incomplete[b * ROWS..((b + 1) * ROWS).min(incomplete.len())];
            let mut values = vec![];
            for &r in rows {
                for c in 0..d {
                    if x.get(r, c).is_nan() {
                        values.push((r, c, Vec::with_capacity(self.n_neighbors.min(n) + 1)));
                    }
                }
            }
            let mut dist = [0.0; NAN_TILE];
            for (t, tile) in tiles.chunks(NAN_TILE * d).enumerate() {
                let len = tile.len() / d;
                let mut current = usize::MAX;
                for (r, c, donors) in &mut values {
                    if *r != current {
                        current = *r;
                        dsml_core::simd::vectorize(|| {
                            nan_distances(x.row(*r), tile, len, &mut dist[..len]);
                        });
                    }
                    let column = &tile[*c * len..(*c + 1) * len];
                    nearest_donors(donors, self.n_neighbors, t * NAN_TILE, &dist[..len], column);
                }
            }
            values
        });
        for (r, c, donors) in parts.into_iter().flatten() {
            let donors: Vec<f64> = donors.iter().map(|(_, i)| self.data.get(*i, c)).collect();
            let v = if donors.is_empty() {
                col_means[c]
            } else {
                stats::mean(&donors)
            };
            out.set(r, c, v);
        }
        Ok(out)
    }
    estimator_common!(Transformer);
}

/// Iterative (MICE-style) imputation: each feature with missing values is regressed
/// on the others with ridge regression, cycling `max_iter` times.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct IterativeImputer {
    pub max_iter: usize,
    pub alpha: f64,
    models: Vec<Option<(Vec<f64>, f64)>>,
    init: Vec<f64>,
    n_features: Option<usize>,
}
impl Default for IterativeImputer {
    fn default() -> Self {
        IterativeImputer {
            max_iter: 10,
            alpha: 1.0,
            models: vec![],
            init: vec![],
            n_features: None,
        }
    }
}
impl IterativeImputer {
    /// Fit one ridge regression per column on the rows where it is known, and replace the missing
    /// values by its predictions, `max_iter` times.
    fn fit_models(&mut self, x: &Matrix) -> Result<()> {
        use crate::common::{solve_normal_equations, sum_vectors, threads_for, transposed, BLOCK};
        use dsml_core::matrix::PackedB;
        use std::sync::{Arc, RwLock};
        /// A part of a sum over rows z of the data.
        enum Task {
            /// Σ z zᵀ over some of the listed rows.
            Gram(Arc<Vec<u32>>, std::ops::Range<usize>),
            /// Σ z[j] z over a range of rows.
            Column(usize, std::ops::Range<usize>),
        }
        let (n, d) = x.shape();
        let p = d + 1;
        let missing: Vec<Vec<u32>> = (0..d)
            .map(|j| {
                let rows = (0..n).filter(|&r| x.get(r, j).is_nan());
                rows.map(|r| r as u32).collect()
            })
            .collect();
        self.init = (0..d)
            .map(|j| {
                let c = finite_cols(x, j);
                if c.is_empty() {
                    0.0
                } else {
                    stats::mean(&c)
                }
            })
            .collect();
        self.models = vec![None; d];
        let (models, alpha, max_iter) = (&mut self.models, self.alpha, self.max_iter);
        // the data with imputed values, minus the initial means, and a column of ones
        let init = &self.init;
        let cur = RwLock::new(Matrix::from_fn(n, p, |r, c| match c {
            c if c == d => 1.0,
            c if x.get(r, c).is_nan() => 0.0,
            c => x.get(r, c) - init[c],
        }));
        let work = |task: Task| {
            let cur = cur.read().expect("no panic while writing");
            match task {
                Task::Gram(rows, at) => {
                    let mut z = Vec::with_capacity(at.len() * p);
                    for &r in &rows[at] {
                        z.extend_from_slice(cur.row(r as usize));
                    }
                    let (m, zt) = (z.len() / p, transposed(&z, p));
                    let mut sums = vec![0.0; p * p];
                    PackedB::new(&z, p, m, p).add_product(&zt, m, p, p, &mut sums, p);
                    sums
                }
                Task::Column(j, rows) => {
                    let mut sums = vec![0.0; p];
                    for r in rows {
                        let row = cur.row(r);
                        dsml_core::simd::axpy(row[j], row, &mut sums);
                    }
                    sums
                }
            }
        };
        let blocks = |n: usize, size: usize| {
            let starts = (0..n).step_by(size);
            starts.map(move |a| a..(a + size).min(n))
        };
        let threads = threads_for(n * p * p);
        dsml_core::parallel::scoped_pool(threads, work, |pool| -> Result<()> {
            let gram = |rows: Vec<u32>| {
                let rows = Arc::new(rows);
                let tasks = blocks(rows.len(), BLOCK).map(|at| Task::Gram(Arc::clone(&rows), at));
                sum_vectors(pool.run(tasks.collect()), p * p)
            };
            // over all rows, kept up to date; the regressions subtract the rows they do not use
            let mut total = gram((0..n as u32).collect());
            for _ in 0..max_iter.max(1) {
                for (j, miss) in missing.iter().enumerate() {
                    let known = n - miss.len();
                    if (miss.is_empty() && models[j].is_some()) || known < 2 {
                        continue;
                    }
                    let g = if miss.is_empty() {
                        total.clone()
                    } else if miss.len() <= known {
                        let without = gram(miss.clone());
                        total.iter().zip(&without).map(|(a, b)| a - b).collect()
                    } else {
                        let mut skip = miss.iter().peekable();
                        let rows = 0..n as u32;
                        gram(rows.filter(|r| skip.next_if_eq(&r).is_none()).collect())
                    };
                    // ridge regression of column j on the others, all centred on their means
                    let others: Vec<usize> = (0..d).filter(|&c| c != j).collect();
                    let mean = |c: usize| g[c * p + d] / known as f64;
                    let centred = |a: usize, b: usize| {
                        g[a.min(b) * p + a.max(b)] - g[a * p + d] * g[b * p + d] / known as f64
                    };
                    let a = Matrix::from_fn(d - 1, d - 1, |i, k| {
                        let v = centred(others[i], others[k]);
                        v + if i == k { alpha } else { 0.0 }
                    });
                    let b: Vec<f64> = others.iter().map(|&c| centred(c, j)).collect();
                    let coef = solve_normal_equations(&a, &b)?;
                    let terms = || others.iter().zip(&coef);
                    let shifted = mean(j) - terms().map(|(&c, w)| w * mean(c)).sum::<f64>();
                    let b = init[j] + shifted - terms().map(|(&c, w)| w * init[c]).sum::<f64>();
                    // predictions for the missing values
                    if !miss.is_empty() {
                        let mut full = vec![0.0; p];
                        terms().for_each(|(&c, w)| full[c] = *w);
                        full[d] = shifted;
                        let mut cur = cur.write().expect("no panic while reading");
                        for &r in miss {
                            let v = dsml_core::simd::dot(cur.row(r as usize), &full);
                            cur.set(r as usize, j, v);
                        }
                        drop(cur);
                        let tasks = blocks(n, 4 * BLOCK).map(|rows| Task::Column(j, rows));
                        let column = sum_vectors(pool.run(tasks.collect()), p);
                        for (c, v) in column.into_iter().enumerate() {
                            total[j * p + c] = v;
                            total[c * p + j] = v;
                        }
                    }
                    models[j] = Some((coef, b));
                }
            }
            Ok(())
        })
    }
}

hyper_params!(IterativeImputer, "IterativeImputer"; max_iter: usize, alpha: f64);
impl Transformer for IterativeImputer {
    fn name(&self) -> &'static str {
        "IterativeImputer"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        self.fit_models(x)?;
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "IterativeImputer")?;
        // Every sweep predicts the missing values from the current ones; the extra sweeps let
        // them propagate between columns.
        let sweeps = self.max_iter.max(1) + self.max_iter.min(5).saturating_sub(1);
        let d = x.ncols();
        // coefficients for all columns, with zero for the predicted one
        let models: Vec<Option<(Vec<f64>, f64)>> = self
            .models
            .iter()
            .enumerate()
            .map(|(j, m)| {
                m.as_ref().map(|(coef, b)| {
                    let mut full = coef.clone();
                    full.insert(j, 0.0);
                    (full, *b)
                })
            })
            .collect();
        let mut out = x.clone();
        let chunk = crate::common::BLOCK * d.max(1);
        dsml_core::parallel::par_chunks_mut(out.as_mut_slice(), chunk, |_, rows| {
            let mut missing = Vec::with_capacity(d);
            for row in rows.chunks_exact_mut(d) {
                missing.clear();
                missing.extend((0..d).filter(|&j| row[j].is_nan()));
                missing.iter().for_each(|&j| row[j] = self.init[j]);
                for _ in 0..if missing.is_empty() { 0 } else { sweeps } {
                    for &j in &missing {
                        if let Some((coef, b)) = &models[j] {
                            row[j] = dsml_core::simd::dot(row, coef) + b;
                        }
                    }
                }
            }
        });
        Ok(out)
    }
    estimator_common!(Transformer);
}

// ---------------------------------------------------------------- Power / Quantile
/// Yeo-Johnson (default) or Box-Cox power transform with MLE lambda, then standardise.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct PowerTransformer {
    pub method: String,
    pub standardize: bool,
    pub lambdas_: Vec<f64>,
    scaler: Option<StandardScaler>,
    n_features: Option<usize>,
}
impl Default for PowerTransformer {
    fn default() -> Self {
        PowerTransformer {
            method: "yeo-johnson".into(),
            standardize: true,
            lambdas_: vec![],
            scaler: None,
            n_features: None,
        }
    }
}
fn yeo_johnson(v: f64, l: f64) -> f64 {
    if v >= 0.0 {
        if l.abs() < 1e-10 {
            v.ln_1p()
        } else {
            ((v + 1.0).powf(l) - 1.0) / l
        }
    } else if (l - 2.0).abs() < 1e-10 {
        -(-v).ln_1p()
    } else {
        -((1.0 - v).powf(2.0 - l) - 1.0) / (2.0 - l)
    }
}
fn yeo_johnson_inv(z: f64, l: f64) -> f64 {
    if z >= 0.0 {
        if l.abs() < 1e-10 {
            z.exp() - 1.0
        } else {
            (z * l + 1.0).powf(1.0 / l) - 1.0
        }
    } else if (l - 2.0).abs() < 1e-10 {
        1.0 - (-z).exp()
    } else {
        1.0 - (1.0 - (2.0 - l) * z).powf(1.0 / (2.0 - l))
    }
}
fn box_cox(v: f64, l: f64) -> f64 {
    if l.abs() < 1e-10 {
        v.ln()
    } else {
        (v.powf(l) - 1.0) / l
    }
}
impl PowerTransformer {
    fn tf(&self, v: f64, l: f64) -> f64 {
        if self.method == "box-cox" {
            box_cox(v, l)
        } else {
            yeo_johnson(v, l)
        }
    }
    fn loglik(&self, col: &[f64], l: f64) -> f64 {
        let n = col.len() as f64;
        let t: Vec<f64> = col.iter().map(|v| self.tf(*v, l)).collect();
        let var = stats::variance(&t, 0).max(1e-300);
        let jac: f64 = if self.method == "box-cox" {
            (l - 1.0) * col.iter().map(|v| v.ln()).sum::<f64>()
        } else {
            (l - 1.0)
                * col
                    .iter()
                    .map(|v| v.signum() * v.abs().ln_1p())
                    .sum::<f64>()
        };
        -n / 2.0 * var.ln() + jac
    }
}
hyper_params!(PowerTransformer, "PowerTransformer"; method: string, standardize: bool);
impl Transformer for PowerTransformer {
    fn name(&self) -> &'static str {
        "PowerTransformer"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        if self.method == "box-cox" && x.as_slice().iter().any(|v| *v <= 0.0) {
            return Err(DsmlError::invalid(
                "Box-Cox requires strictly positive data; use method='yeo-johnson'",
            ));
        }
        // each column's λ search is independent: run them on all cores
        let threads = dsml_core::parallel::default_threads();
        self.lambdas_ = dsml_core::parallel::par_range(x.ncols(), threads, |j| {
            let c = x.col(j);
            dsml_numerical::optimize::golden_section(|l| -self.loglik(&c, l), -3.0, 5.0, 1e-6)
        });
        self.n_features = Some(x.ncols());
        if self.standardize {
            let t = Matrix::from_fn(x.nrows(), x.ncols(), |r, c| {
                self.tf(x.get(r, c), self.lambdas_[c])
            });
            let mut s = StandardScaler::new();
            s.fit(&t, None)?;
            self.scaler = Some(s);
        }
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "PowerTransformer")?;
        let t = Matrix::from_fn(x.nrows(), x.ncols(), |r, c| {
            self.tf(x.get(r, c), self.lambdas_[c])
        });
        match &self.scaler {
            Some(s) => s.transform(&t),
            None => Ok(t),
        }
    }
    fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        let t = match &self.scaler {
            Some(s) => s.inverse_transform(z)?,
            None => z.clone(),
        };
        Ok(Matrix::from_fn(t.nrows(), t.ncols(), |r, c| {
            let l = self.lambdas_[c];
            let v = t.get(r, c);
            if self.method == "box-cox" {
                if l.abs() < 1e-10 {
                    v.exp()
                } else {
                    (v * l + 1.0).powf(1.0 / l)
                }
            } else {
                yeo_johnson_inv(v, l)
            }
        }))
    }
    estimator_common!(Transformer);
}

/// Map features to a uniform or normal distribution via empirical quantiles.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct QuantileTransformer {
    pub n_quantiles: usize,
    pub output_distribution: String,
    pub quantiles_: Vec<Vec<f64>>,
    n_features: Option<usize>,
}
impl Default for QuantileTransformer {
    fn default() -> Self {
        QuantileTransformer {
            n_quantiles: 1000,
            output_distribution: "uniform".into(),
            quantiles_: vec![],
            n_features: None,
        }
    }
}
hyper_params!(QuantileTransformer, "QuantileTransformer"; n_quantiles: usize, output_distribution: string);
impl Transformer for QuantileTransformer {
    fn name(&self) -> &'static str {
        "QuantileTransformer"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let q = self.n_quantiles.min(x.nrows()).max(2);
        self.quantiles_ = (0..x.ncols())
            .map(|j| {
                let mut c = x.col(j);
                c.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
                (0..q)
                    .map(|i| stats::quantile_sorted(&c, i as f64 / (q - 1) as f64))
                    .collect()
            })
            .collect();
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "QuantileTransformer")?;
        Ok(Matrix::from_fn(x.nrows(), x.ncols(), |r, c| {
            let qs = &self.quantiles_[c];
            let v = x.get(r, c);
            let q = qs.len();
            let u = if v <= qs[0] {
                0.0
            } else if v >= qs[q - 1] {
                1.0
            } else {
                // average of left/right interpolation handles ties symmetrically
                let hi = qs.partition_point(|a| *a <= v);
                let lo = qs.partition_point(|a| *a < v);
                let interp = |i: usize| {
                    let i = i.clamp(1, q - 1);
                    let (a, b) = (qs[i - 1], qs[i]);
                    let f = if b > a { (v - a) / (b - a) } else { 0.5 };
                    ((i - 1) as f64 + f) / (q - 1) as f64
                };
                0.5 * (interp(hi) + interp(lo.max(1)))
            };
            if self.output_distribution == "normal" {
                dsml_numerical::distributions::norm_ppf(u.clamp(1e-7, 1.0 - 1e-7))
            } else {
                u
            }
        }))
    }
    estimator_common!(Transformer);
}

// ---------------------------------------------------------------- Polynomial / KBins / Function
/// Polynomial and interaction features up to `degree`.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct PolynomialFeatures {
    pub degree: usize,
    pub interaction_only: bool,
    pub include_bias: bool,
    powers: Vec<Vec<usize>>,
    n_features: Option<usize>,
}
impl PolynomialFeatures {
    pub fn new(degree: usize) -> Self {
        PolynomialFeatures {
            degree,
            interaction_only: false,
            include_bias: true,
            powers: vec![],
            n_features: None,
        }
    }
}
hyper_params!(PolynomialFeatures, "PolynomialFeatures"; degree: usize, interaction_only: bool, include_bias: bool);
impl Transformer for PolynomialFeatures {
    fn name(&self) -> &'static str {
        "PolynomialFeatures"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        let d = x.ncols();
        let mut out: Vec<Vec<usize>> = Vec::new();
        fn rec(
            start: usize,
            d: usize,
            left: usize,
            cur: &mut Vec<usize>,
            out: &mut Vec<Vec<usize>>,
            inter: bool,
        ) {
            out.push(cur.clone());
            if left == 0 {
                return;
            }
            for j in start..d {
                if inter && cur.contains(&j) {
                    continue;
                }
                cur.push(j);
                rec(if inter { j + 1 } else { j }, d, left - 1, cur, out, inter);
                cur.pop();
            }
        }
        rec(
            0,
            d,
            self.degree,
            &mut vec![],
            &mut out,
            self.interaction_only,
        );
        if !self.include_bias {
            out.retain(|p| !p.is_empty());
        }
        out.sort_by_key(|p| p.len());
        if out.len() > 1_000_000 {
            return Err(DsmlError::resource(
                "PolynomialFeatures would create more than 1e6 features",
            ));
        }
        self.powers = out;
        self.n_features = Some(d);
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "PolynomialFeatures")?;
        Ok(Matrix::from_fn(x.nrows(), self.powers.len(), |r, k| {
            self.powers[k].iter().map(|&j| x.get(r, j)).product()
        }))
    }
    fn feature_names_out(&self, input: &[String]) -> Vec<String> {
        self.powers
            .iter()
            .map(|p| {
                if p.is_empty() {
                    "1".into()
                } else {
                    p.iter()
                        .map(|&j| input.get(j).cloned().unwrap_or_else(|| format!("x{j}")))
                        .collect::<Vec<_>>()
                        .join(" ")
                }
            })
            .collect()
    }
    estimator_common!(Transformer);
}

/// Discretise features into bins ("uniform", "quantile" or "kmeans"), ordinal or one-hot output.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct KBinsDiscretizer {
    pub n_bins: usize,
    pub strategy: String,
    pub onehot: bool,
    pub bin_edges_: Vec<Vec<f64>>,
    n_features: Option<usize>,
}
impl KBinsDiscretizer {
    pub fn new(n_bins: usize, strategy: &str) -> Self {
        KBinsDiscretizer {
            n_bins,
            strategy: strategy.into(),
            onehot: false,
            bin_edges_: vec![],
            n_features: None,
        }
    }
}
hyper_params!(KBinsDiscretizer, "KBinsDiscretizer"; n_bins: usize, strategy: string, onehot: bool);
impl Transformer for KBinsDiscretizer {
    fn name(&self) -> &'static str {
        "KBinsDiscretizer"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let k = self.n_bins.max(2);
        self.bin_edges_ = (0..x.ncols())
            .map(|j| -> Result<Vec<f64>> {
                let c = x.col(j);
                let (lo, hi) = (stats::min(&c), stats::max(&c));
                Ok(match self.strategy.as_str() {
                    "quantile" => {
                        let sorted = stats::sorted(&c);
                        let mut e: Vec<f64> = (1..k)
                            .map(|i| stats::quantile_sorted(&sorted, i as f64 / k as f64))
                            .collect();
                        e.dedup();
                        e
                    }
                    "kmeans" => {
                        let mut km = crate::cluster::KMeans::new(k.min(c.len()));
                        km.n_init = 3;
                        km.fit(&Matrix::from_vec(c.len(), 1, c.clone())?)?;
                        let mut cs = km.cluster_centers_.col(0);
                        cs.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
                        cs.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect()
                    }
                    _ => (1..k)
                        .map(|i| lo + (hi - lo) * i as f64 / k as f64)
                        .collect(),
                })
            })
            .collect::<Result<_>>()?;
        self.n_features = Some(x.ncols());
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        fitted(self.n_features, x, "KBinsDiscretizer")?;
        let ord = Matrix::from_fn(x.nrows(), x.ncols(), |r, c| {
            self.bin_edges_[c].partition_point(|e| *e <= x.get(r, c)) as f64
        });
        if !self.onehot {
            return Ok(ord);
        }
        let widths: Vec<usize> = self.bin_edges_.iter().map(|e| e.len() + 1).collect();
        let mut out = Matrix::zeros(x.nrows(), widths.iter().sum());
        for r in 0..x.nrows() {
            let mut off = 0;
            for c in 0..x.ncols() {
                out.set(r, off + ord.get(r, c) as usize, 1.0);
                off += widths[c];
            }
        }
        Ok(out)
    }
    estimator_common!(Transformer);
}

/// Apply a stateless function (with optional inverse) as a transformer.
#[derive(Clone, dsml_derive::State)]
pub struct FunctionTransformer {
    pub func: fn(f64) -> f64,
    pub inverse_func: Option<fn(f64) -> f64>,
}
impl FunctionTransformer {
    pub fn new(func: fn(f64) -> f64, inverse_func: Option<fn(f64) -> f64>) -> Self {
        FunctionTransformer { func, inverse_func }
    }
    /// log1p / expm1 pair.
    pub fn log1p() -> Self {
        FunctionTransformer::new(f64::ln_1p, Some(f64::exp_m1))
    }
}
hyper_params!(FunctionTransformer, "FunctionTransformer";);
impl Transformer for FunctionTransformer {
    fn name(&self) -> &'static str {
        "FunctionTransformer"
    }
    fn fit(&mut self, _x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        Ok(x.map(self.func))
    }
    fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        match self.inverse_func {
            Some(f) => Ok(x.map(f)),
            None => Err(DsmlError::unsupported("no inverse_func given")),
        }
    }
    estimator_common!(Transformer);
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;
    /// The regressions fitted directly on the rows where each column is known.
    #[test]
    fn iterative_imputer_matches_direct_regressions() {
        let mut rng = dsml_core::Rng::new(9);
        let (n, d, alpha) = (3000, 5, 1.0);
        let mut x = Matrix::zeros(n, d);
        for i in 0..n {
            let (a, b) = (rng.normal(), rng.normal());
            let row = [100.0 + a, a - b, 3.0 * b, a + b, b - 2.0 * a];
            for (j, v) in row.into_iter().enumerate() {
                // column 3 is missing in most rows, column 4 never
                let p = [0.1, 0.3, 0.05, 0.7, 0.0][j];
                let v = v + 0.3 * rng.normal();
                x.set(
                    i,
                    j,
                    if rng.uniform(0.0, 1.0) < p {
                        f64::NAN
                    } else {
                        v
                    },
                );
            }
        }
        let mut imp = IterativeImputer {
            max_iter: 4,
            ..Default::default()
        };
        let got = imp.fit_transform(&x, None).unwrap();

        let means: Vec<f64> = (0..d).map(|j| stats::mean(&finite_cols(&x, j))).collect();
        let start = Matrix::from_fn(n, d, |r, c| match x.get(r, c) {
            v if v.is_nan() => means[c],
            v => v,
        });
        let mut models = vec![(vec![], 0.0); d];
        let sweep = |cur: &mut Matrix, models: &mut Vec<(Vec<f64>, f64)>, fit: bool| {
            for j in 0..d {
                let others: Vec<usize> = (0..d).filter(|&c| c != j).collect();
                if fit {
                    let known: Vec<usize> = (0..n).filter(|&r| !x.get(r, j).is_nan()).collect();
                    if known.len() == n && !models[j].0.is_empty() {
                        continue;
                    }
                    let xs = cur.select_rows(&known).select_cols(&others);
                    let ys: Vec<f64> = known.iter().map(|&r| cur.get(r, j)).collect();
                    models[j] =
                        crate::common::weighted_least_squares(&xs, &ys, None, alpha, true).unwrap();
                }
                for r in (0..n).filter(|&r| x.get(r, j).is_nan()) {
                    let terms = others.iter().zip(&models[j].0);
                    let v = terms.map(|(&c, w)| w * cur.get(r, c)).sum::<f64>();
                    cur.set(r, j, v + models[j].1);
                }
            }
        };
        let mut cur = start.clone();
        for _ in 0..4 {
            sweep(&mut cur, &mut models, true);
        }
        // transform: 4 sweeps and 3 more
        let mut want = start;
        for _ in 0..7 {
            sweep(&mut want, &mut models, false);
        }
        for (a, b) in got.as_slice().iter().zip(want.as_slice()) {
            assert!((a - b).abs() < 1e-8, "{a} vs {b}");
        }
    }
    #[test]
    fn scalers_roundtrip() {
        let mut rng = Rng::new(0);
        let x = Matrix::from_fn(100, 3, |_, c| rng.normal() * (c + 1) as f64 + 5.0);
        let mut ts: Vec<Box<dyn Transformer>> = vec![
            Box::new(StandardScaler::new()),
            Box::new(MinMaxScaler::default()),
            Box::new(MaxAbsScaler::default()),
            Box::new(RobustScaler::default()),
            Box::new(PowerTransformer::default()),
        ];
        for t in ts.iter_mut() {
            let z = t.fit_transform(&x, None).unwrap();
            assert!(
                t.inverse_transform(&z).unwrap().approx_eq(&x, 1e-6),
                "{}",
                t.name()
            );
        }
        let z = StandardScaler::new().fit_transform(&x, None).unwrap();
        assert!(z.col_means().iter().all(|m| m.abs() < 1e-12));
        let mut inc = StandardScaler::new();
        inc.partial_fit(&x.select_rows(&(0..50).collect::<Vec<_>>()))
            .unwrap();
        inc.partial_fit(&x.select_rows(&(50..100).collect::<Vec<_>>()))
            .unwrap();
        let mut full = StandardScaler::new();
        full.fit(&x, None).unwrap();
        assert!(inc
            .scale_
            .iter()
            .zip(&full.scale_)
            .all(|(a, b)| (a - b).abs() < 1e-10));
        let n = Normalizer::default().transform(&x).unwrap();
        assert!((n.row(0).iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-12);
        let mut q = QuantileTransformer {
            output_distribution: "normal".into(),
            ..Default::default()
        };
        let qz = q.fit_transform(&x, None).unwrap();
        assert!(stats::mean(&qz.col(0)).abs() < 0.1);
        let skew = Matrix::from_fn(200, 1, |_, _| rng.exponential(1.0));
        let pt = PowerTransformer::default()
            .fit_transform(&skew, None)
            .unwrap();
        assert!(stats::skewness(&pt.col(0)).abs() < stats::skewness(&skew.col(0)).abs() / 3.0);
    }
    #[test]
    fn encoders_and_features() {
        let x = Matrix::from_rows(vec![vec![0.0, 1.0], vec![1.0, 1.0], vec![2.0, 0.0]]).unwrap();
        let mut oh = OneHotEncoder::new();
        let z = oh.fit_transform(&x, None).unwrap();
        assert_eq!(z.shape(), (3, 5));
        assert_eq!(oh.feature_names_out(&["a".into(), "b".into()])[0], "a_0");
        let unk = oh
            .transform(&Matrix::from_rows(vec![vec![9.0, 0.0]]).unwrap())
            .unwrap();
        assert_eq!(unk.row(0).iter().sum::<f64>(), 1.0);
        let mut le = LabelEncoder::default();
        assert_eq!(
            le.fit_transform(&["b".into(), "a".into(), "b".into()]),
            vec![1.0, 0.0, 1.0]
        );
        let mut oe = OrdinalEncoder {
            unknown_value: -1.0,
            ..Default::default()
        };
        oe.fit_strings(&[vec!["x".into(), "y".into()]]);
        assert_eq!(
            oe.transform_strings(&[vec!["y".into(), "z".into()]])
                .unwrap()
                .col(0),
            vec![1.0, -1.0]
        );
        let mut te = TargetEncoder::new(1.0);
        let oof = te.fit_cv(&x, &[1.0, 0.0, 1.0], 3).unwrap();
        assert_eq!(oof.shape(), (3, 2));
        let mut pf = PolynomialFeatures::new(2);
        let p = pf.fit_transform(&x, None).unwrap();
        assert_eq!(p.ncols(), 6); // 1, a, b, a², ab, b²
        let mut kb = KBinsDiscretizer::new(3, "uniform");
        assert_eq!(
            kb.fit_transform(&x, None).unwrap().col(0),
            vec![0.0, 1.0, 2.0]
        );
        assert!(
            (FunctionTransformer::log1p()
                .inverse_transform(&FunctionTransformer::log1p().transform(&x).unwrap())
                .unwrap()
                .get(2, 0)
                - 2.0)
                .abs()
                < 1e-12
        );
    }
    #[test]
    fn imputers() {
        let nan = f64::NAN;
        let mut rng = Rng::new(1);
        let base = Matrix::from_fn(200, 3, |_, _| rng.normal());
        let full = Matrix::from_fn(200, 3, |r, c| {
            if c == 2 {
                base.get(r, 0) * 2.0 + base.get(r, 1)
            } else {
                base.get(r, c)
            }
        });
        let mut x = full.clone();
        for r in (0..200).step_by(7) {
            x.set(r, 2, nan);
        }
        let err = |m: &Matrix| {
            (0..200)
                .step_by(7)
                .map(|r| (m.get(r, 2) - full.get(r, 2)).powi(2))
                .sum::<f64>()
        };
        let simple = SimpleImputer::new("mean").fit_transform(&x, None).unwrap();
        let knn = KNNImputer::new(5).fit_transform(&x, None).unwrap();
        let mut it = IterativeImputer::default();
        let iter = it.fit_transform(&x, None).unwrap();
        assert!(
            err(&iter) < 0.05 && err(&iter) < err(&simple) / 100.0,
            "{}",
            err(&iter)
        );
        assert!(err(&knn) < err(&simple));
        let mi = MissingIndicator::default().fit_transform(&x, None).unwrap();
        assert_eq!(mi.ncols(), 1);
        assert_eq!(
            SimpleImputer::new("median")
                .fit_transform(
                    &Matrix::from_rows(vec![vec![nan], vec![1.0], vec![3.0], vec![100.0]]).unwrap(),
                    None
                )
                .unwrap()
                .get(0, 0),
            3.0
        );
    }

    fn nan_euclidean(a: &[f64], b: &[f64]) -> f64 {
        let (mut s, mut n) = (0.0, 0usize);
        for (x, y) in a.iter().zip(b) {
            if !x.is_nan() && !y.is_nan() {
                s += (x - y).powi(2);
                n += 1;
            }
        }
        if n == 0 {
            f64::INFINITY
        } else {
            (s * a.len() as f64 / n as f64).sqrt()
        }
    }

    #[test]
    fn knn_imputer_equals_sorting_every_distance() {
        let mut rng = dsml_core::Rng::new(11);
        // few distinct values, so that many distances are tied
        let x = Matrix::from_fn(400, 6, |r, _| {
            if rng.next_f64() < 0.15 || r == 17 {
                f64::NAN
            } else {
                (rng.next_f64() * 4.0).floor() + if r % 2 == 0 { 0.1 } else { 0.0 }
            }
        });
        for k in [1, 5, 500] {
            let got = KNNImputer::new(k).fit_transform(&x, None).unwrap();
            for r in 0..x.nrows() {
                let mut d: Vec<(f64, usize)> = (0..x.nrows())
                    .map(|i| (nan_euclidean(x.row(r), x.row(i)), i))
                    .filter(|d| d.0.is_finite())
                    .collect();
                d.sort_by(|a, b| a.0.total_cmp(&b.0));
                for c in 0..x.ncols() {
                    let donors = d.iter().map(|(_, i)| x.get(*i, c)).filter(|v| !v.is_nan());
                    let donors: Vec<f64> = donors.take(k).collect();
                    let want = match x.get(r, c) {
                        v if !v.is_nan() => v,
                        _ if donors.is_empty() => stats::mean(&finite_cols(&x, c)),
                        _ => stats::mean(&donors),
                    };
                    assert_eq!(got.get(r, c), want, "row {r}, column {c}, k {k}");
                }
            }
        }
    }

    #[test]
    fn indicator_and_max_abs_on_many_rows() {
        let mut x = Matrix::from_fn(100_000, 5, |r, c| ((r * 7 + c) % 101) as f64 - 60.0);
        let scaled = MaxAbsScaler::default().fit_transform(&x, None).unwrap();
        assert!((0..500).all(|r| scaled.get(r, 2) == x.get(r, 2) / 60.0));
        x.set(99_999, 1, f64::NAN);
        x.set(3, 4, f64::NAN);
        let mut m = MissingIndicator::default();
        let z = m.fit_transform(&x, None).unwrap();
        assert_eq!((m.features_.clone(), z.sum()), (vec![1, 4], 2.0));
        assert_eq!((z.get(99_999, 0), z.get(3, 1)), (1.0, 1.0));
        assert!(MaxAbsScaler::default().fit(&x, None).is_err());
    }
}
