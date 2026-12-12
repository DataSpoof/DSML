//! Clustering metrics (internal and external).

use dsml_core::matrix::euclidean;
use dsml_core::{DsmlError, Matrix, Result};
use std::collections::HashMap;

fn groups(labels: &[i64]) -> HashMap<i64, Vec<usize>> {
    let mut g: HashMap<i64, Vec<usize>> = HashMap::new();
    for (i, l) in labels.iter().enumerate() {
        g.entry(*l).or_default().push(i);
    }
    g
}

/// Mean silhouette coefficient.
pub fn silhouette_score(x: &Matrix, labels: &[i64]) -> Result<f64> {
    if x.nrows() != labels.len() {
        return Err(DsmlError::shape(
            "silhouette_score",
            x.nrows(),
            labels.len(),
        ));
    }
    let g = groups(labels);
    if g.len() < 2 || g.len() >= x.nrows() {
        return Err(DsmlError::invalid(
            "silhouette needs 2 <= n_clusters < n_samples",
        ));
    }
    let mut total = 0.0;
    for i in 0..x.nrows() {
        let own = &g[&labels[i]];
        if own.len() == 1 {
            continue; // silhouette of singleton = 0
        }
        let a = own
            .iter()
            .filter(|&&j| j != i)
            .map(|&j| euclidean(x.row(i), x.row(j)))
            .sum::<f64>()
            / (own.len() - 1) as f64;
        let b = g
            .iter()
            .filter(|(l, _)| **l != labels[i])
            .map(|(_, m)| {
                m.iter()
                    .map(|&j| euclidean(x.row(i), x.row(j)))
                    .sum::<f64>()
                    / m.len() as f64
            })
            .fold(f64::INFINITY, f64::min);
        total += (b - a) / a.max(b);
    }
    Ok(total / x.nrows() as f64)
}

/// Calinski–Harabasz index.
pub fn calinski_harabasz_score(x: &Matrix, labels: &[i64]) -> Result<f64> {
    let g = groups(labels);
    let (n, k) = (x.nrows() as f64, g.len() as f64);
    if k < 2.0 {
        return Err(DsmlError::invalid("needs at least 2 clusters"));
    }
    let mean = x.col_means();
    let (mut b, mut w) = (0.0, 0.0);
    for idx in g.values() {
        let c = x.select_rows(idx).col_means();
        b += idx.len() as f64 * dsml_core::matrix::sq_euclidean(&c, &mean);
        w += idx
            .iter()
            .map(|&i| dsml_core::matrix::sq_euclidean(x.row(i), &c))
            .sum::<f64>();
    }
    Ok(if w == 0.0 {
        1.0
    } else {
        b * (n - k) / (w * (k - 1.0))
    })
}

/// Davies–Bouldin index (lower is better).
pub fn davies_bouldin_score(x: &Matrix, labels: &[i64]) -> Result<f64> {
    let g: Vec<Vec<usize>> = groups(labels).into_values().collect();
    if g.len() < 2 {
        return Err(DsmlError::invalid("needs at least 2 clusters"));
    }
    let cents: Vec<Vec<f64>> = g.iter().map(|idx| x.select_rows(idx).col_means()).collect();
    let s: Vec<f64> = g
        .iter()
        .zip(&cents)
        .map(|(idx, c)| idx.iter().map(|&i| euclidean(x.row(i), c)).sum::<f64>() / idx.len() as f64)
        .collect();
    let k = g.len();
    let mut tot = 0.0;
    for i in 0..k {
        let mut worst: f64 = 0.0;
        for j in 0..k {
            if i != j {
                let d = euclidean(&cents[i], &cents[j]);
                worst = worst.max(if d == 0.0 {
                    f64::INFINITY
                } else {
                    (s[i] + s[j]) / d
                });
            }
        }
        tot += worst;
    }
    Ok(tot / k as f64)
}

fn contingency(a: &[i64], b: &[i64]) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
    let mut la: Vec<i64> = a.to_vec();
    la.sort_unstable();
    la.dedup();
    let mut lb: Vec<i64> = b.to_vec();
    lb.sort_unstable();
    lb.dedup();
    let mut t = vec![vec![0.0; lb.len()]; la.len()];
    for (x, y) in a.iter().zip(b) {
        let i = la.binary_search(x).expect("present");
        let j = lb.binary_search(y).expect("present");
        t[i][j] += 1.0;
    }
    let ra: Vec<f64> = t.iter().map(|r| r.iter().sum()).collect();
    let cb: Vec<f64> = (0..lb.len())
        .map(|j| t.iter().map(|r| r[j]).sum())
        .collect();
    (t, ra, cb)
}

fn comb2(n: f64) -> f64 {
    n * (n - 1.0) / 2.0
}

/// Adjusted Rand index.
pub fn adjusted_rand_score(truth: &[i64], pred: &[i64]) -> Result<f64> {
    if truth.len() != pred.len() {
        return Err(DsmlError::shape(
            "adjusted_rand_score",
            truth.len(),
            pred.len(),
        ));
    }
    let (t, a, b) = contingency(truth, pred);
    let sum_comb: f64 = t.iter().flatten().map(|v| comb2(*v)).sum();
    let sa: f64 = a.iter().map(|v| comb2(*v)).sum();
    let sb: f64 = b.iter().map(|v| comb2(*v)).sum();
    let total = comb2(truth.len() as f64);
    let expected = sa * sb / total;
    let max = 0.5 * (sa + sb);
    Ok(if max == expected {
        1.0
    } else {
        (sum_comb - expected) / (max - expected)
    })
}

fn entropy(c: &[f64], n: f64) -> f64 {
    -c.iter()
        .filter(|v| **v > 0.0)
        .map(|v| (v / n) * (v / n).ln())
        .sum::<f64>()
}

/// Mutual information (nats).
pub fn mutual_info_score(a: &[i64], b: &[i64]) -> f64 {
    let (t, ra, cb) = contingency(a, b);
    let n = a.len() as f64;
    let mut mi = 0.0;
    for (i, row) in t.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            if *v > 0.0 {
                mi += v / n * (n * v / (ra[i] * cb[j])).ln();
            }
        }
    }
    mi
}

/// Normalised mutual information (arithmetic mean normalisation).
pub fn normalized_mutual_info_score(a: &[i64], b: &[i64]) -> f64 {
    let (_, ra, cb) = contingency(a, b);
    let n = a.len() as f64;
    let (ha, hb) = (entropy(&ra, n), entropy(&cb, n));
    if ha == 0.0 && hb == 0.0 {
        return 1.0;
    }
    mutual_info_score(a, b) / (0.5 * (ha + hb)).max(1e-300)
}

/// (homogeneity, completeness, v-measure).
pub fn homogeneity_completeness_v_measure(truth: &[i64], pred: &[i64]) -> (f64, f64, f64) {
    let (_, ra, cb) = contingency(truth, pred);
    let n = truth.len() as f64;
    let (hc, hk) = (entropy(&ra, n), entropy(&cb, n));
    let mi = mutual_info_score(truth, pred);
    let h = if hc == 0.0 { 1.0 } else { mi / hc };
    let c = if hk == 0.0 { 1.0 } else { mi / hk };
    let v = if h + c == 0.0 {
        0.0
    } else {
        2.0 * h * c / (h + c)
    };
    (h, c, v)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_values() {
        let t = [0, 0, 1, 1];
        assert!((adjusted_rand_score(&t, &[1, 1, 0, 0]).unwrap() - 1.0).abs() < 1e-12);
        assert!(
            (adjusted_rand_score(&[0, 0, 1, 2], &[0, 0, 1, 1]).unwrap() - 0.571_428_571_428_571_4)
                .abs()
                < 1e-9
        );
        assert!((normalized_mutual_info_score(&t, &[1, 1, 0, 0]) - 1.0).abs() < 1e-12);
        let (h, c, v) = homogeneity_completeness_v_measure(&[0, 0, 1, 1], &[0, 0, 1, 2]);
        assert!(
            (h - 1.0).abs() < 1e-12
                && (c - 0.666_666_666_666_666_6).abs() < 1e-9
                && (v - 0.8).abs() < 1e-9
        );
        let x = Matrix::from_rows(vec![vec![0.0], vec![0.1], vec![5.0], vec![5.1]]).unwrap();
        let l = [0, 0, 1, 1];
        assert!(silhouette_score(&x, &l).unwrap() > 0.95);
        assert!(calinski_harabasz_score(&x, &l).unwrap() > 1000.0);
        assert!(davies_bouldin_score(&x, &l).unwrap() < 0.05);
    }
}
