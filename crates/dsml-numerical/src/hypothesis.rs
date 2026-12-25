//! Statistical hypothesis tests (inferential statistics).

use crate::special::{beta_inc, erfc, gamma_q};
use crate::stats::{mean, rank, variance};
use dsml_core::{DsmlError, Result};

/// Result of a hypothesis test (two-sided p-values unless stated otherwise).
#[derive(Clone, Debug, PartialEq)]
pub struct TestResult {
    pub statistic: f64,
    pub p_value: f64,
    pub df: Option<f64>,
}

impl TestResult {
    pub fn significant(&self, alpha: f64) -> bool {
        self.p_value < alpha
    }
}

// Upper tails are computed directly. `1 - cdf` cannot go below about 1e-16, so every
// strong result would be reported as exactly 0.

fn two_sided_t(t: f64, df: f64) -> f64 {
    if t.is_infinite() {
        return 0.0;
    }
    beta_inc(df / 2.0, 0.5, df / (df + t * t))
}

fn chi2_upper(stat: f64, df: f64) -> f64 {
    if stat <= 0.0 {
        return 1.0;
    }
    gamma_q(df / 2.0, stat / 2.0)
}

fn f_upper(f: f64, d1: f64, d2: f64) -> f64 {
    beta_inc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * f))
}

/// One-sample t-test of H0: mean(x) = mu.
pub fn ttest_1samp(x: &[f64], mu: f64) -> Result<TestResult> {
    if x.len() < 2 {
        return Err(DsmlError::invalid("t-test needs at least 2 observations"));
    }
    let n = x.len() as f64;
    let t = (mean(x) - mu) / (variance(x, 1) / n).sqrt();
    Ok(TestResult {
        statistic: t,
        p_value: two_sided_t(t, n - 1.0),
        df: Some(n - 1.0),
    })
}

/// Welch's two-sample t-test (unequal variances).
pub fn ttest_ind(a: &[f64], b: &[f64]) -> Result<TestResult> {
    if a.len() < 2 || b.len() < 2 {
        return Err(DsmlError::invalid(
            "t-test needs at least 2 observations per group",
        ));
    }
    let (na, nb) = (a.len() as f64, b.len() as f64);
    let (va, vb) = (variance(a, 1) / na, variance(b, 1) / nb);
    let t = (mean(a) - mean(b)) / (va + vb).sqrt();
    let df = (va + vb).powi(2) / (va * va / (na - 1.0) + vb * vb / (nb - 1.0));
    Ok(TestResult {
        statistic: t,
        p_value: two_sided_t(t, df),
        df: Some(df),
    })
}

/// Paired t-test.
pub fn ttest_rel(a: &[f64], b: &[f64]) -> Result<TestResult> {
    if a.len() != b.len() {
        return Err(DsmlError::shape("ttest_rel", a.len(), b.len()));
    }
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    ttest_1samp(&d, 0.0)
}

/// χ² goodness-of-fit test.
pub fn chisquare(observed: &[f64], expected: &[f64]) -> Result<TestResult> {
    if observed.len() != expected.len() || observed.len() < 2 {
        return Err(DsmlError::invalid(
            "chisquare needs equal-length observed/expected with >= 2 categories",
        ));
    }
    let stat: f64 = observed
        .iter()
        .zip(expected)
        .map(|(o, e)| (o - e).powi(2) / e)
        .sum();
    let df = observed.len() as f64 - 1.0;
    Ok(TestResult {
        statistic: stat,
        p_value: chi2_upper(stat, df),
        df: Some(df),
    })
}

/// χ² test of independence on a contingency table (rows x cols).
pub fn chi2_contingency(table: &[Vec<f64>]) -> Result<TestResult> {
    let r = table.len();
    let c = table.first().map(|t| t.len()).unwrap_or(0);
    if r < 2 || c < 2 {
        return Err(DsmlError::invalid("contingency table must be at least 2x2"));
    }
    let total: f64 = table.iter().flatten().sum();
    let row_sums: Vec<f64> = table.iter().map(|row| row.iter().sum()).collect();
    let col_sums: Vec<f64> = (0..c)
        .map(|j| table.iter().map(|row| row[j]).sum())
        .collect();
    let mut stat = 0.0;
    for i in 0..r {
        for j in 0..c {
            let e = row_sums[i] * col_sums[j] / total;
            if e > 0.0 {
                stat += (table[i][j] - e).powi(2) / e;
            }
        }
    }
    let df = ((r - 1) * (c - 1)) as f64;
    Ok(TestResult {
        statistic: stat,
        p_value: chi2_upper(stat, df),
        df: Some(df),
    })
}

/// One-way ANOVA F-test across groups.
pub fn f_oneway(groups: &[&[f64]]) -> Result<TestResult> {
    let k = groups.len();
    let n: usize = groups.iter().map(|g| g.len()).sum();
    if k < 2 || n <= k {
        return Err(DsmlError::invalid(
            "ANOVA needs >= 2 groups and more samples than groups",
        ));
    }
    let grand = groups.iter().flat_map(|g| g.iter()).sum::<f64>() / n as f64;
    let ssb: f64 = groups
        .iter()
        .map(|g| g.len() as f64 * (mean(g) - grand).powi(2))
        .sum();
    let ssw: f64 = groups
        .iter()
        .map(|g| {
            let m = mean(g);
            g.iter().map(|v| (v - m).powi(2)).sum::<f64>()
        })
        .sum();
    let (dfb, dfw) = ((k - 1) as f64, (n - k) as f64);
    let f = if ssw == 0.0 {
        f64::INFINITY
    } else {
        (ssb / dfb) / (ssw / dfw)
    };
    let p = if f.is_infinite() {
        0.0
    } else {
        f_upper(f, dfb, dfw)
    };
    Ok(TestResult {
        statistic: f,
        p_value: p,
        df: Some(dfb),
    })
}

/// Test for non-zero Pearson correlation.
pub fn pearson_test(x: &[f64], y: &[f64]) -> Result<TestResult> {
    let n = x.len() as f64;
    if n < 3.0 {
        return Err(DsmlError::invalid("correlation test needs >= 3 pairs"));
    }
    let r = crate::stats::pearson(x, y);
    let t = r * ((n - 2.0) / (1.0 - r * r).max(1e-300)).sqrt();
    Ok(TestResult {
        statistic: r,
        p_value: two_sided_t(t, n - 2.0),
        df: Some(n - 2.0),
    })
}

/// Two-sample Kolmogorov–Smirnov test (asymptotic p-value). Used for drift detection.
pub fn ks_2samp(a: &[f64], b: &[f64]) -> Result<TestResult> {
    if a.is_empty() || b.is_empty() {
        return Err(DsmlError::invalid("KS test needs non-empty samples"));
    }
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    sb.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let (na, nb) = (sa.len(), sb.len());
    let (mut i, mut j, mut d) = (0, 0, 0.0f64);
    while i < na && j < nb {
        let v = sa[i].min(sb[j]);
        while i < na && sa[i] <= v {
            i += 1;
        }
        while j < nb && sb[j] <= v {
            j += 1;
        }
        d = d.max((i as f64 / na as f64 - j as f64 / nb as f64).abs());
    }
    let en = ((na * nb) as f64 / (na + nb) as f64).sqrt();
    let lambda = (en + 0.12 + 0.11 / en) * d;
    // The alternating series only converges for lambda > 0: at 0 its partial sums are 0 or 2,
    // and below 0.2 the true value is 1 to more than 12 digits.
    let mut p = if lambda < 0.2 { 1.0 } else { 0.0 };
    if lambda >= 0.2 {
        for k in 1..=100 {
            let k = k as f64;
            p += 2.0 * (-1f64).powf(k - 1.0) * (-2.0 * k * k * lambda * lambda).exp();
        }
    }
    Ok(TestResult {
        statistic: d,
        p_value: p.clamp(0.0, 1.0),
        df: None,
    })
}

/// Mann–Whitney U test (normal approximation with tie correction).
pub fn mann_whitney_u(a: &[f64], b: &[f64]) -> Result<TestResult> {
    let (n1, n2) = (a.len() as f64, b.len() as f64);
    if n1 == 0.0 || n2 == 0.0 {
        return Err(DsmlError::invalid("Mann–Whitney needs non-empty samples"));
    }
    let all: Vec<f64> = a.iter().chain(b).cloned().collect();
    let ranks = rank(&all);
    let r1: f64 = ranks[..a.len()].iter().sum();
    let u1 = r1 - n1 * (n1 + 1.0) / 2.0;
    let mu = n1 * n2 / 2.0;
    let n = n1 + n2;
    let mut sorted = all.clone();
    sorted.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let mut tie = 0.0;
    let mut i = 0;
    while i < sorted.len() {
        let mut j = i;
        while j + 1 < sorted.len() && sorted[j + 1] == sorted[i] {
            j += 1;
        }
        let t = (j - i + 1) as f64;
        tie += t * t * t - t;
        i = j + 1;
    }
    let sigma = (n1 * n2 / 12.0 * ((n + 1.0) - tie / (n * (n - 1.0)))).sqrt();
    let z = if sigma == 0.0 { 0.0 } else { (u1 - mu) / sigma };
    Ok(TestResult {
        statistic: u1,
        p_value: erfc(z.abs() / std::f64::consts::SQRT_2),
        df: None,
    })
}

/// Shapiro–Francia style normality check via the correlation of sorted data with
/// normal quantiles (returns r² as statistic; p-value not computed).
pub fn normality_r2(x: &[f64]) -> f64 {
    let mut s = x.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len() as f64;
    let q: Vec<f64> = (0..s.len())
        .map(|i| crate::distributions::norm_ppf((i as f64 + 1.0 - 0.375) / (n + 0.25)))
        .collect();
    crate::stats::pearson(&s, &q).powi(2)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ks_of_identical_samples_is_not_significant() {
        let a: Vec<f64> = (0..50).map(|i| i as f64).collect();
        let r = ks_2samp(&a, &a).unwrap();
        assert_eq!((r.statistic, r.p_value), (0.0, 1.0));
        let b: Vec<f64> = a.iter().map(|v| v + 1.0).collect();
        assert!(ks_2samp(&a, &b).unwrap().p_value > 0.99);
        let c: Vec<f64> = a.iter().map(|v| v + 40.0).collect();
        assert!(ks_2samp(&a, &c).unwrap().p_value < 1e-6);
    }
    #[test]
    fn tail_probabilities_keep_their_precision() {
        // reference values: scipy.stats sf()
        let close = |a: f64, b: f64| assert!((a / b - 1.0).abs() < 1e-6, "{a:e} vs {b:e}");
        close(two_sided_t(20.0, 30.0), 6.749_083_665_771_29e-19);
        close(two_sided_t(-0.5, 7.0), 0.632_407_135_689_284_4);
        close(chi2_upper(200.0, 5.0), 2.840_622_898_641_553e-41);
        close(chi2_upper(3.0, 4.0), 0.557_825_400_371_074_8);
        close(f_upper(1180.16, 2.0, 147.0), 2.856_974_630_988_681e-91);
        close(erfc(12.0 / 2f64.sqrt()), 3.552_964_224_155_306e-33);
        assert_eq!(chi2_upper(0.0, 3.0), 1.0);
    }
    #[test]
    fn known_results() {
        let a = [5.1, 4.9, 5.6, 5.8, 6.0, 5.5, 5.3];
        let r = ttest_1samp(&a, 5.0).unwrap();
        assert!(r.statistic > 2.0 && r.p_value < 0.05);
        let g1 = [1.0, 2.0, 3.0];
        let g2 = [4.0, 5.0, 6.0];
        let f = f_oneway(&[&g1, &g2]).unwrap();
        assert!((f.statistic - 13.5).abs() < 1e-9);
        assert!((f.p_value - 0.021_311_641_128_756_2).abs() < 1e-6);
        let c = chi2_contingency(&[vec![10.0, 20.0], vec![20.0, 10.0]]).unwrap();
        assert!((c.statistic - 6.666_666_666_666_667).abs() < 1e-9);
        let ks = ks_2samp(&[1.0, 2.0, 3.0, 4.0], &[10.0, 11.0, 12.0, 13.0]).unwrap();
        assert_eq!(ks.statistic, 1.0);
        assert!(mann_whitney_u(&g1, &g2).unwrap().statistic == 0.0);
    }
}
