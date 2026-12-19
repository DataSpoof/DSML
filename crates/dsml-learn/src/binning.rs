//! Feature binning shared by every histogram-based learner (decision trees, random forests,
//! gradient boosting and histogram gradient boosting).
//!
//! Each feature is mapped to at most 255 ordered bins stored as one byte per value, column by
//! column, plus a reserved [`MISSING`] bin for NaN. A dataset is binned once and then reused by
//! every tree, so a forest of 100 trees reads 1 byte per value instead of 8 and never sorts.
//!
//! Bin edges are midpoints between distinct values when a feature has at most `max_bins` of
//! them (the split thresholds are then exactly those of an exhaustive search), and quantiles
//! otherwise. For large inputs the edges are computed from a fixed random sample of rows
//! ([`EDGE_SAMPLE`]), as LightGBM and scikit-learn do, so binning stays linear in `n`.

use dsml_core::parallel::{default_threads, par_range};
use dsml_core::{Matrix, Rng};

/// Bin code of a missing (NaN) value.
pub const MISSING: u8 = u8::MAX;
/// Largest supported number of bins per feature (codes `0..=254`; 255 is [`MISSING`]).
pub const MAX_BINS: usize = 255;
/// Rows sampled to compute bin edges on large inputs.
pub const EDGE_SAMPLE: usize = 200_000;

/// Per-feature bin edges: value `v` goes to bin `#edges < v`; NaN goes to [`MISSING`].
#[derive(Clone, Debug, PartialEq, Default, dsml_derive::State)]
pub struct Binner {
    pub edges: Vec<Vec<f64>>,
    /// Per feature: whether it is categorical. A categorical feature with `m`
    /// categories has edges `0.5, 1.5, …, m - 1.5`, so category `c` lands in bin `c`;
    /// values that are not one of the training categories bin as [`MISSING`].
    /// Empty means no categorical features.
    #[state(default)]
    pub categorical: Vec<bool>,
}

/// Bin edges from a feature's sorted distinct values: midpoints when there are at
/// most `max_bins` of them, quantiles otherwise.
pub(crate) fn edges_from_distinct(v: &[f64], max_bins: usize) -> Vec<f64> {
    if v.len() <= max_bins {
        v.windows(2).map(|w| w[0] + (w[1] - w[0]) / 2.0).collect()
    } else {
        let mut e: Vec<f64> = (1..max_bins)
            .map(|i| dsml_numerical::stats::quantile_sorted(v, i as f64 / max_bins as f64))
            .collect();
        e.dedup();
        // an edge equal to the largest value would leave its upper bin empty
        if e.last() == v.last() {
            e.pop();
        }
        e
    }
}

impl Binner {
    /// Edges for sparse data (columns of `x`, implicit entries are 0): the same edges
    /// as [`Binner::fit`] on the dense matrix, computed from the stored values.
    pub fn fit_sparse(x: &dsml_core::sparse::CscMatrix, max_bins: usize) -> Self {
        let max_bins = max_bins.clamp(2, MAX_BINS);
        let threads = if x.data.len() > 100_000 {
            default_threads()
        } else {
            1
        };
        let edges = par_range(x.cols, threads, |j| {
            let (a, b) = (x.indptr[j], x.indptr[j + 1]);
            let mut v: Vec<f64> = x.data[a..b]
                .iter()
                .copied()
                .filter(|a| !a.is_nan())
                .collect();
            if b - a < x.rows {
                v.push(0.0);
            }
            v.sort_unstable_by(f64::total_cmp);
            v.dedup();
            edges_from_distinct(&v, max_bins)
        });
        Binner {
            edges,
            categorical: vec![],
        }
    }

    /// Learn the edges of every column of `x` (at most `max_bins` bins per feature).
    pub fn fit(x: &Matrix, max_bins: usize) -> Self {
        let max_bins = max_bins.clamp(2, MAX_BINS);
        let n = x.nrows();
        let rows: Option<Vec<usize>> = (n > EDGE_SAMPLE).then(|| {
            let mut r = Rng::new(0x5eed_b175).sample_without_replacement(n, EDGE_SAMPLE);
            r.sort_unstable();
            r
        });
        let threads = if n * x.ncols() > 100_000 {
            default_threads()
        } else {
            1
        };
        let edges = par_range(x.ncols(), threads, |j| {
            let mut v: Vec<f64> = match &rows {
                Some(r) => r
                    .iter()
                    .map(|&i| x.get(i, j))
                    .filter(|a| !a.is_nan())
                    .collect(),
                None => (0..n)
                    .map(|i| x.get(i, j))
                    .filter(|a| !a.is_nan())
                    .collect(),
            };
            v.sort_unstable_by(f64::total_cmp);
            v.dedup();
            edges_from_distinct(&v, max_bins)
        });
        Binner {
            edges,
            categorical: vec![],
        }
    }

    /// Like [`Binner::fit`], with the features flagged in `categorical` binned one bin
    /// per category. Category values must be integers in `0..max_bins - 1` (NaN for
    /// missing), as in scikit-learn.
    pub fn fit_categorical(
        x: &Matrix,
        max_bins: usize,
        categorical: &[bool],
    ) -> dsml_core::Result<Self> {
        let mut b = Binner::fit(x, max_bins);
        if !categorical.iter().any(|&c| c) {
            return Ok(b);
        }
        if categorical.len() != x.ncols() {
            return Err(dsml_core::DsmlError::shape(
                "categorical feature mask",
                x.ncols(),
                categorical.len(),
            ));
        }
        let limit = max_bins.clamp(2, MAX_BINS) - 1;
        for (f, _) in categorical.iter().enumerate().filter(|(_, &c)| c) {
            let mut m = 0usize;
            for i in 0..x.nrows() {
                let v = x.get(i, f);
                if v.is_nan() {
                    continue;
                }
                if v < 0.0 || v.fract() != 0.0 || v >= limit as f64 {
                    return Err(dsml_core::DsmlError::invalid(format!(
                        "categorical feature {f}: value {v} is not an integer category in 0..{limit}"
                    )));
                }
                m = m.max(v as usize + 1);
            }
            b.edges[f] = (0..m.saturating_sub(1)).map(|c| c as f64 + 0.5).collect();
        }
        b.categorical = categorical.to_vec();
        Ok(b)
    }

    /// Whether feature `f` is categorical.
    #[inline]
    pub fn is_categorical(&self, f: usize) -> bool {
        self.categorical.get(f).copied().unwrap_or(false)
    }

    /// Number of non-missing bins of feature `f`.
    pub fn n_bins(&self, f: usize) -> usize {
        self.edges[f].len() + 1
    }

    #[inline]
    pub fn bin(&self, f: usize, v: f64) -> u8 {
        if v.is_nan() {
            return MISSING;
        }
        if self.is_categorical(f) {
            let m = self.edges[f].len() + 1;
            return if v >= 0.0 && v.fract() == 0.0 && v < m as f64 {
                v as u8
            } else {
                MISSING
            };
        }
        self.edges[f].partition_point(|e| *e < v) as u8
    }

    /// Bin every value of `x`, column-major.
    pub fn transform(&self, x: &Matrix) -> Vec<Vec<u8>> {
        let n = x.nrows();
        let threads = if n * x.ncols() > 100_000 {
            default_threads()
        } else {
            1
        };
        par_range(x.ncols(), threads, |f| {
            (0..n).map(|i| self.bin(f, x.get(i, f))).collect()
        })
    }
}

/// A dataset binned once for histogram split finding.
#[derive(Clone, Debug)]
pub struct BinnedMatrix {
    pub binner: Binner,
    /// `cols[f][i]`: bin of row `i`, feature `f`.
    pub cols: Vec<Vec<u8>>,
    pub nbins: Vec<usize>,
}

impl BinnedMatrix {
    pub fn new(x: &Matrix, max_bins: usize) -> Self {
        let binner = Binner::fit(x, max_bins);
        let cols = binner.transform(x);
        let nbins = (0..x.ncols()).map(|f| binner.n_bins(f)).collect();
        BinnedMatrix {
            binner,
            cols,
            nbins,
        }
    }
    pub fn ncols(&self) -> usize {
        self.cols.len()
    }
    /// Split threshold that sends bins `0..=bin` (and missing values) left.
    pub fn threshold(&self, f: usize, bin: usize) -> f64 {
        self.binner.edges[f][bin]
    }
}

/// How a tree learner finds splits, from the `tree_method` hyper-parameter.
///
/// * `"auto"` (default, also the empty string of artifacts saved before the parameter
///   existed): histograms for `n_samples >= HIST_AUTO_MIN_ROWS`, exact search otherwise;
/// * `"hist"`: always histograms;
/// * `"exact"`: always the exhaustive sorted search.
pub fn resolve_tree_method(method: &str, n: usize, supported: bool) -> dsml_core::Result<bool> {
    match method {
        "" | "auto" => Ok(supported && n >= HIST_AUTO_MIN_ROWS),
        "hist" if supported => Ok(true),
        "hist" => Err(dsml_core::DsmlError::param(
            "tree_method",
            "\"hist\" needs splitter=\"best\" and a criterion other than absolute_error",
        )),
        "exact" => Ok(false),
        other => Err(dsml_core::DsmlError::param(
            "tree_method",
            format!("unknown value {other:?} (use \"auto\", \"hist\" or \"exact\")"),
        )),
    }
}

/// Training-set size from which `tree_method="auto"` switches to histograms.
pub const HIST_AUTO_MIN_ROWS: usize = 10_000;

/// `max_bins` hyper-parameter (0 = the default, 255) validated to `2..=255`.
pub fn resolve_max_bins(max_bins: usize) -> dsml_core::Result<usize> {
    match max_bins {
        0 => Ok(MAX_BINS),
        2..=MAX_BINS => Ok(max_bins),
        _ => Err(dsml_core::DsmlError::param(
            "max_bins",
            "must be in [2, 255]",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bins_match_thresholds_and_missing() {
        let x = Matrix::from_rows(vec![
            vec![1.0],
            vec![2.0],
            vec![f64::NAN],
            vec![3.0],
            vec![2.0],
        ])
        .unwrap();
        let b = BinnedMatrix::new(&x, 255);
        assert_eq!(b.cols[0], vec![0, 1, MISSING, 2, 1]);
        assert_eq!(b.binner.edges[0], vec![1.5, 2.5]);
        // "bin <= k" is exactly "value <= threshold(k)"
        for k in 0..2 {
            let t = b.threshold(0, k);
            for i in [0usize, 1, 3, 4] {
                assert_eq!(b.cols[0][i] as usize <= k, x.get(i, 0) <= t);
            }
        }
        let many = Matrix::from_fn(10_000, 1, |i, _| i as f64);
        let bm = BinnedMatrix::new(&many, 16);
        assert_eq!(bm.nbins[0], 16);
        assert!(bm.cols[0].iter().all(|&c| c < 16));
        assert!(resolve_max_bins(300).is_err() && resolve_max_bins(0).unwrap() == 255);
        assert!(resolve_tree_method("bogus", 10, true).is_err());
        assert!(!resolve_tree_method("auto", 100, true).unwrap());
        assert!(resolve_tree_method("", HIST_AUTO_MIN_ROWS, true).unwrap());
    }
}
