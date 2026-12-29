//! Descriptive statistics.

use dsml_core::{DsmlError, Matrix, Result};

pub fn mean(x: &[f64]) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    x.iter().sum::<f64>() / x.len() as f64
}

/// Variance with `ddof` delta degrees of freedom (0 = population, 1 = sample).
pub fn variance(x: &[f64], ddof: usize) -> f64 {
    if x.len() <= ddof {
        return f64::NAN;
    }
    let m = mean(x);
    x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (x.len() - ddof) as f64
}

pub fn std_dev(x: &[f64], ddof: usize) -> f64 {
    variance(x, ddof).sqrt()
}

pub fn min(x: &[f64]) -> f64 {
    x.iter().cloned().fold(f64::INFINITY, f64::min)
}

pub fn max(x: &[f64]) -> f64 {
    x.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
}

/// The non-NaN values of `x`, sorted ascending — sort once, then call
/// [`quantile_sorted`] for as many quantiles as needed.
pub fn sorted(x: &[f64]) -> Vec<f64> {
    let mut v: Vec<f64> = x.iter().cloned().filter(|v| !v.is_nan()).collect();
    v.sort_unstable_by(|a, b| a.partial_cmp(b).expect("no NaN after filter"));
    v
}

/// Quantile with linear interpolation (NumPy's default "linear" method). `q` in `[0, 1]`.
pub fn quantile(x: &[f64], q: f64) -> f64 {
    // selecting the two values around the quantile is much cheaper than sorting
    let mut v: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    if v.is_empty() {
        return f64::NAN;
    }
    let pos = q.clamp(0.0, 1.0) * (v.len() - 1) as f64;
    let (_, lo, above) = v.select_nth_unstable_by(pos.floor() as usize, f64::total_cmp);
    let lo = *lo;
    let hi = if pos.fract() > 0.0 {
        above.iter().copied().fold(f64::INFINITY, f64::min)
    } else {
        lo
    };
    lo + (hi - lo) * pos.fract()
}

/// Quantile of already-sorted data.
pub fn quantile_sorted(v: &[f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let pos = q.clamp(0.0, 1.0) * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

pub fn median(x: &[f64]) -> f64 {
    quantile(x, 0.5)
}

/// Most frequent value (smallest on ties).
pub fn mode(x: &[f64]) -> f64 {
    let v = sorted(x);
    let (mut best, mut best_n, mut i) = (f64::NAN, 0, 0);
    while i < v.len() {
        let mut j = i;
        while j < v.len() && v[j] == v[i] {
            j += 1;
        }
        if j - i > best_n {
            best_n = j - i;
            best = v[i];
        }
        i = j;
    }
    best
}

/// Sample skewness (Fisher–Pearson, biased).
pub fn skewness(x: &[f64]) -> f64 {
    let m = mean(x);
    let s = std_dev(x, 0);
    if s == 0.0 {
        return 0.0;
    }
    x.iter().map(|v| ((v - m) / s).powi(3)).sum::<f64>() / x.len() as f64
}

/// Excess kurtosis (biased).
pub fn kurtosis(x: &[f64]) -> f64 {
    let m = mean(x);
    let s = std_dev(x, 0);
    if s == 0.0 {
        return 0.0;
    }
    x.iter().map(|v| ((v - m) / s).powi(4)).sum::<f64>() / x.len() as f64 - 3.0
}

/// Sample covariance (ddof = 1).
pub fn covariance(x: &[f64], y: &[f64]) -> f64 {
    let (mx, my) = (mean(x), mean(y));
    x.iter()
        .zip(y)
        .map(|(a, b)| (a - mx) * (b - my))
        .sum::<f64>()
        / (x.len() as f64 - 1.0)
}

/// Pearson correlation.
pub fn pearson(x: &[f64], y: &[f64]) -> f64 {
    let (mx, my) = (mean(x), mean(y));
    let mut sxy = 0.0;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    for (a, b) in x.iter().zip(y) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx) * (a - mx);
        syy += (b - my) * (b - my);
    }
    if sxx == 0.0 || syy == 0.0 {
        0.0
    } else {
        sxy / (sxx * syy).sqrt()
    }
}

/// Ranks (1-based) with ties receiving the average rank.
pub fn rank(x: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut ranks = vec![0.0; x.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && x[idx[j + 1]] == x[idx[i]] {
            j += 1;
        }
        let r = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            ranks[idx[k]] = r;
        }
        i = j + 1;
    }
    ranks
}

/// Spearman rank correlation.
pub fn spearman(x: &[f64], y: &[f64]) -> f64 {
    pearson(&rank(x), &rank(y))
}

/// Standard scores.
pub fn zscore(x: &[f64]) -> Vec<f64> {
    let m = mean(x);
    let s = std_dev(x, 0);
    x.iter()
        .map(|v| if s == 0.0 { 0.0 } else { (v - m) / s })
        .collect()
}

/// Sample covariance matrix of the columns of `x` (ddof = 1).
pub fn covariance_matrix(x: &Matrix) -> Result<Matrix> {
    if x.nrows() < 2 {
        return Err(DsmlError::invalid("covariance needs at least 2 samples"));
    }
    let means = x.col_means();
    let mut c = Matrix::zeros(x.nrows(), x.ncols());
    for r in 0..x.nrows() {
        for (j, v) in x.row(r).iter().enumerate() {
            c.set(r, j, v - means[j]);
        }
    }
    Ok(c.gram().scale(1.0 / (x.nrows() as f64 - 1.0)))
}

/// Correlation matrix of the columns of `x`.
pub fn correlation_matrix(x: &Matrix) -> Result<Matrix> {
    let c = covariance_matrix(x)?;
    let d: Vec<f64> = c.diag().iter().map(|v| v.sqrt()).collect();
    Ok(Matrix::from_fn(c.nrows(), c.ncols(), |i, j| {
        if d[i] == 0.0 || d[j] == 0.0 {
            if i == j {
                1.0
            } else {
                0.0
            }
        } else {
            c.get(i, j) / (d[i] * d[j])
        }
    }))
}

/// Summary statistics (like pandas `describe`).
#[derive(Clone, Debug, PartialEq)]
pub struct Describe {
    pub count: usize,
    pub missing: usize,
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub q25: f64,
    pub median: f64,
    pub q75: f64,
    pub max: f64,
    pub skewness: f64,
    pub kurtosis: f64,
}

pub fn describe(x: &[f64]) -> Describe {
    let clean: Vec<f64> = x.iter().cloned().filter(|v| !v.is_nan()).collect();
    let s = sorted(&clean);
    Describe {
        count: clean.len(),
        missing: x.len() - clean.len(),
        mean: mean(&clean),
        std: std_dev(&clean, 1),
        min: s.first().copied().unwrap_or(f64::NAN),
        q25: quantile_sorted(&s, 0.25),
        median: quantile_sorted(&s, 0.5),
        q75: quantile_sorted(&s, 0.75),
        max: s.last().copied().unwrap_or(f64::NAN),
        skewness: skewness(&clean),
        kurtosis: kurtosis(&clean),
    }
}

/// Histogram with `bins` equal-width bins: (edges, counts).
pub fn histogram(x: &[f64], bins: usize) -> (Vec<f64>, Vec<usize>) {
    let (lo, hi) = (min(x), max(x));
    let bins = bins.max(1);
    let width = if hi > lo {
        (hi - lo) / bins as f64
    } else {
        1.0
    };
    let edges: Vec<f64> = (0..=bins).map(|i| lo + i as f64 * width).collect();
    let mut counts = vec![0; bins];
    for &v in x {
        if v.is_nan() {
            continue;
        }
        let b = (((v - lo) / width) as usize).min(bins - 1);
        counts[b] += 1;
    }
    (edges, counts)
}

/// Weighted mean.
pub fn weighted_mean(x: &[f64], w: &[f64]) -> f64 {
    let sw: f64 = w.iter().sum();
    x.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() / sw
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn basics() {
        let x = [1.0, 2.0, 3.0, 4.0, 10.0];
        assert_eq!(mean(&x), 4.0);
        assert_eq!(median(&x), 3.0);
        assert!((variance(&x, 1) - 12.5).abs() < 1e-12);
        assert_eq!(quantile(&x, 0.25), 2.0);
        assert_eq!(rank(&[10.0, 20.0, 20.0, 5.0]), vec![2.0, 3.5, 3.5, 1.0]);
        assert!((pearson(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]) - 1.0).abs() < 1e-12);
        assert_eq!(mode(&[1.0, 2.0, 2.0, 3.0]), 2.0);
        let d = describe(&[1.0, f64::NAN, 3.0]);
        assert_eq!(d.missing, 1);
        let m = Matrix::from_rows(vec![vec![1.0, 2.0], vec![2.0, 4.0], vec![3.0, 6.5]]).unwrap();
        let c = correlation_matrix(&m).unwrap();
        assert!((c.get(0, 0) - 1.0).abs() < 1e-12 && c.get(0, 1) > 0.99);
    }
}
