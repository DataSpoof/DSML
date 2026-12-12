//! Leakage detection: features that (almost) determine the target, and train/test
//! contamination (identical rows appearing in both splits).

use crate::frame::{Column, DataFrame};
use dsml_core::Matrix;
use std::collections::{HashMap, HashSet};

/// Features whose single-feature predictive score for the target exceeds `threshold`.
/// Numeric targets with ≤ 20 unique values (or categorical targets) are scored by
/// the accuracy of a per-value majority mapping (with unseen-value fallback on a
/// held-out half); continuous targets by |Pearson r|.
pub fn target_leakage(df: &DataFrame, target: &str, threshold: f64) -> Vec<(String, f64)> {
    let tcol = match df.column(target) {
        Ok(c) => c,
        Err(_) => return vec![],
    };
    let n = df.nrows();
    let y: Vec<String> = match tcol {
        Column::Numeric(v) => v.iter().map(|x| x.to_string()).collect(),
        Column::Categorical(v) => v.iter().map(|x| x.clone().unwrap_or_default()).collect(),
    };
    let classification = !tcol.is_numeric() || tcol.n_unique() <= 20;
    let mut out = Vec::new();
    for (name, col) in df.names().iter().zip(df.columns()) {
        if name == target || col.n_unique() <= 1 {
            continue;
        }
        let score = if classification {
            // evaluate a value→majority-label lookup trained on even rows, tested on odd rows
            let key = |i: usize| match col {
                Column::Numeric(v) => v[i].to_bits().to_string(),
                Column::Categorical(v) => v[i].clone().unwrap_or_default(),
            };
            if col.n_unique() as f64 > 0.5 * n as f64 {
                continue; // too many unique values — lookup can't generalise; ID-like handled elsewhere
            }
            let mut table: HashMap<String, HashMap<&str, usize>> = HashMap::new();
            for i in (0..n).step_by(2) {
                *table.entry(key(i)).or_default().entry(&y[i]).or_insert(0) += 1;
            }
            let (mut hit, mut tot) = (0, 0);
            for i in (1..n).step_by(2) {
                if let Some(m) = table.get(&key(i)) {
                    let best = m
                        .iter()
                        .max_by_key(|(_, c)| **c)
                        .map(|(k, _)| *k)
                        .unwrap_or("");
                    if best == y[i] {
                        hit += 1;
                    }
                }
                tot += 1;
            }
            // compare with the majority-class baseline: leakage only if far above it
            let mut counts: HashMap<&str, usize> = HashMap::new();
            y.iter().for_each(|v| *counts.entry(v).or_insert(0) += 1);
            let base = *counts.values().max().unwrap_or(&0) as f64 / n as f64;
            let acc = hit as f64 / tot.max(1) as f64;
            if base >= 0.999 {
                0.0
            } else {
                ((acc - base) / (1.0 - base)).max(0.0)
            }
        } else {
            match (col, tcol) {
                (Column::Numeric(a), Column::Numeric(b)) => {
                    let pairs: Vec<(f64, f64)> = a
                        .iter()
                        .zip(b)
                        .filter(|(x, y)| x.is_finite() && y.is_finite())
                        .map(|(x, y)| (*x, *y))
                        .collect();
                    let (xa, xb): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();
                    dsml_numerical::stats::pearson(&xa, &xb).abs()
                }
                _ => 0.0,
            }
        };
        if score >= threshold {
            out.push((name.clone(), score));
        }
    }
    out
}

/// Count test rows that also appear (exactly) in the training set.
pub fn train_test_overlap(train: &Matrix, test: &Matrix) -> usize {
    let key = |r: &[f64]| r.iter().map(|v| v.to_bits()).collect::<Vec<u64>>();
    let set: HashSet<Vec<u64>> = train.rows_iter().map(key).collect();
    test.rows_iter().filter(|r| set.contains(&key(r))).count()
}

/// Detect temporal leakage: any training timestamp later than the earliest test timestamp.
pub fn temporal_leakage(train_times: &[f64], test_times: &[f64]) -> bool {
    let max_train = train_times
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let min_test = test_times.iter().cloned().fold(f64::INFINITY, f64::min);
    max_train > min_test
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlap_and_temporal() {
        let a = Matrix::from_rows(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        let b = Matrix::from_rows(vec![vec![3.0, 4.0], vec![5.0, 6.0]]).unwrap();
        assert_eq!(train_test_overlap(&a, &b), 1);
        assert!(temporal_leakage(&[1.0, 5.0], &[3.0]));
        assert!(!temporal_leakage(&[1.0, 2.0], &[3.0]));
    }
}
