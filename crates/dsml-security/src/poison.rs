//! Finding poisoned or mislabelled training rows.
//!
//! Both methods rank rows for a person to review; neither proves an attack. Rare but genuine rows are
//! flagged as well, so do not delete the suggestions blindly.

use dsml_core::parallel::{default_threads, par_range};
use dsml_core::{DsmlError, Matrix, Result, Rng};

/// A row worth reviewing. Higher scores are more suspicious.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Suspect {
    pub row: usize,
    pub score: f64,
}

fn check(x: &Matrix, y: &[f64]) -> Result<()> {
    if x.nrows() != y.len() {
        return Err(DsmlError::shape("poison scan", x.nrows(), y.len()));
    }
    if x.as_slice().iter().chain(y).any(|v| !v.is_finite()) {
        return Err(DsmlError::invalid("the data must be finite"));
    }
    Ok(())
}

fn ranked(mut s: Vec<Suspect>) -> Vec<Suspect> {
    s.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.row.cmp(&b.row)));
    s
}

/// Rows whose label disagrees with most of their `k` nearest neighbours (features are standardised):
/// the trace of a label-flipping attack. The score is the share of neighbours that disagree;
/// rows below `min_score` are left out. Time grows with the square of the number of rows.
pub fn label_conflicts(x: &Matrix, y: &[f64], k: usize, min_score: f64) -> Result<Vec<Suspect>> {
    check(x, y)?;
    let n = x.nrows();
    if k == 0 || k >= n {
        return Err(DsmlError::invalid(
            "k must be between 1 and the number of rows",
        ));
    }
    let (means, stds) = (x.col_means(), x.col_stds());
    let z = Matrix::from_fn(n, x.ncols(), |i, j| {
        (x.get(i, j) - means[j]) / if stds[j] > 0.0 { stds[j] } else { 1.0 }
    });
    let share = par_range(n, default_threads(), |i| {
        let mut d: Vec<(f64, usize)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| {
                let sq = z
                    .row(i)
                    .iter()
                    .zip(z.row(j))
                    .map(|(a, b)| (a - b) * (a - b));
                (sq.sum(), j)
            })
            .collect();
        d.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
        d[..k].iter().filter(|(_, j)| y[*j] != y[i]).count() as f64 / k as f64
    });
    Ok(ranked(
        share
            .into_iter()
            .enumerate()
            .filter(|(_, s)| *s >= min_score)
            .map(|(row, score)| Suspect { row, score })
            .collect(),
    ))
}

/// Spectral signatures (Tran, Li and Madry 2018): rows of one class that stand out along the direction
/// in which that class varies most. Backdoored examples share a trait the clean ones lack, which
/// creates such a direction.
///
/// `features` should be the activations of a network's last hidden layer; raw inputs work when
/// the trigger is strong. Returns the most outlying `fraction` of every class; the score is the
/// squared projection divided by the class average.
pub fn spectral_signatures(features: &Matrix, y: &[f64], fraction: f64) -> Result<Vec<Suspect>> {
    check(features, y)?;
    if !(fraction > 0.0 && fraction <= 0.5) {
        return Err(DsmlError::invalid("the fraction must be in (0, 0.5]"));
    }
    let mut classes = y.to_vec();
    classes.sort_by(f64::total_cmp);
    classes.dedup();
    let d = features.ncols();
    let mut out = vec![];
    for c in classes {
        let rows: Vec<usize> = (0..y.len()).filter(|&i| y[i] == c).collect();
        let mut mean = vec![0.0; d];
        for &r in &rows {
            let row = features.row(r).iter();
            mean.iter_mut()
                .zip(row)
                .for_each(|(m, v)| *m += v / rows.len() as f64);
        }
        let project = |r: usize, v: &[f64]| -> f64 {
            let row = features.row(r).iter().zip(&mean).zip(v);
            row.map(|((x, m), v)| (x - m) * v).sum()
        };
        // power iteration for the top singular vector of the centred rows
        let mut rng = Rng::new(0);
        let mut v: Vec<f64> = (0..d).map(|_| rng.normal()).collect();
        for _ in 0..100 {
            let mut next = vec![0.0; d];
            for &r in &rows {
                let p = project(r, &v);
                for ((n, x), m) in next.iter_mut().zip(features.row(r)).zip(&mean) {
                    *n += p * (x - m);
                }
            }
            let norm = next.iter().map(|a| a * a).sum::<f64>().sqrt();
            if norm == 0.0 {
                break;
            }
            v = next.into_iter().map(|a| a / norm).collect();
        }
        let sq: Vec<f64> = rows.iter().map(|&r| project(r, &v).powi(2)).collect();
        let avg = sq.iter().sum::<f64>() / sq.len() as f64;
        if avg == 0.0 {
            continue;
        }
        let suspects = rows
            .iter()
            .zip(&sq)
            .map(|(&row, s)| Suspect {
                row,
                score: s / avg,
            })
            .collect();
        let keep = (rows.len() as f64 * fraction).ceil() as usize;
        out.extend(ranked(suspects).into_iter().take(keep));
    }
    Ok(ranked(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blobs(n: usize) -> (Matrix, Vec<f64>) {
        let mut r = Rng::new(3);
        let x = Matrix::from_fn(n, 6, |i, _| (i % 2) as f64 * 3.0 + r.normal());
        (x, (0..n).map(|i| (i % 2) as f64).collect())
    }

    #[test]
    fn finds_flipped_labels() {
        let (x, mut y) = blobs(400);
        let flipped = [4, 77, 150, 233, 390];
        flipped.iter().for_each(|&i| y[i] = 1.0 - y[i]);
        let s = label_conflicts(&x, &y, 10, 0.8).unwrap();
        assert!(
            flipped.iter().all(|i| s.iter().any(|x| x.row == *i)),
            "{s:?}"
        );
        assert!(s.len() <= 7, "{s:?}");
        assert!(label_conflicts(&x, &y, 400, 0.5).is_err());
    }

    #[test]
    fn finds_rows_with_a_shared_trigger() {
        let (mut x, mut y) = blobs(600);
        // 20 rows of class 0 get a trigger and the label 1
        let poisoned: Vec<usize> = (0..40).step_by(2).collect();
        for &i in &poisoned {
            x.set(i, 5, 12.0);
            y[i] = 1.0;
        }
        let s = spectral_signatures(&x, &y, 0.1).unwrap();
        let top: Vec<usize> = s[..20].iter().map(|x| x.row).collect();
        let hits = poisoned.iter().filter(|i| top.contains(i)).count();
        assert!(hits >= 19, "{hits}");
    }
}
