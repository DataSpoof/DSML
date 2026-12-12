//! Imbalanced-data resampling: SMOTE, random over-sampling, random under-sampling.

use dsml_core::matrix::sq_euclidean;
use dsml_core::validation::unique_labels;
use dsml_core::{DsmlError, Matrix, Result, Rng};

fn class_counts(y: &[f64]) -> Vec<(f64, usize)> {
    unique_labels(y)
        .into_iter()
        .map(|c| (c, y.iter().filter(|v| **v == c).count()))
        .collect()
}

/// SMOTE: synthesise minority samples by interpolating towards one of the k nearest
/// same-class neighbours until every class matches the majority count.
pub fn smote(x: &Matrix, y: &[f64], k: usize, rng: &mut Rng) -> Result<(Matrix, Vec<f64>)> {
    if x.nrows() != y.len() {
        return Err(DsmlError::shape("smote", x.nrows(), y.len()));
    }
    let counts = class_counts(y);
    let target = counts.iter().map(|c| c.1).max().unwrap_or(0);
    let mut out_x = x.clone();
    let mut out_y = y.to_vec();
    for (c, cnt) in counts {
        if cnt >= target {
            continue;
        }
        let idx: Vec<usize> = (0..y.len()).filter(|&i| y[i] == c).collect();
        if idx.len() < 2 {
            return Err(DsmlError::invalid(format!(
                "SMOTE: class {c} has fewer than 2 samples"
            )));
        }
        let kk = k.min(idx.len() - 1).max(1);
        // neighbour lists within the class
        let neigh: Vec<Vec<usize>> = idx
            .iter()
            .map(|&i| {
                let mut d: Vec<(f64, usize)> = idx
                    .iter()
                    .filter(|&&j| j != i)
                    .map(|&j| (sq_euclidean(x.row(i), x.row(j)), j))
                    .collect();
                d.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite"));
                d.into_iter().take(kk).map(|p| p.1).collect()
            })
            .collect();
        for _ in 0..target - cnt {
            let a = rng.gen_range(idx.len());
            let b = neigh[a][rng.gen_range(kk)];
            let gap = rng.next_f64();
            let s: Vec<f64> = x
                .row(idx[a])
                .iter()
                .zip(x.row(b))
                .map(|(p, q)| p + gap * (q - p))
                .collect();
            out_x.push_row(&s)?;
            out_y.push(c);
        }
    }
    Ok((out_x, out_y))
}

/// Random over-sampling (duplicate minority rows) to balance classes.
pub fn random_oversample(x: &Matrix, y: &[f64], rng: &mut Rng) -> Result<(Matrix, Vec<f64>)> {
    let counts = class_counts(y);
    let target = counts.iter().map(|c| c.1).max().unwrap_or(0);
    let mut idx: Vec<usize> = (0..y.len()).collect();
    for (c, cnt) in counts {
        let members: Vec<usize> = (0..y.len()).filter(|&i| y[i] == c).collect();
        for _ in cnt..target {
            idx.push(members[rng.gen_range(members.len())]);
        }
    }
    Ok((x.select_rows(&idx), idx.iter().map(|&i| y[i]).collect()))
}

/// Random under-sampling of every class down to the minority count.
pub fn random_undersample(x: &Matrix, y: &[f64], rng: &mut Rng) -> Result<(Matrix, Vec<f64>)> {
    let counts = class_counts(y);
    let target = counts.iter().map(|c| c.1).min().unwrap_or(0);
    let mut idx = Vec::new();
    for (c, _) in counts {
        let mut members: Vec<usize> = (0..y.len()).filter(|&i| y[i] == c).collect();
        rng.shuffle(&mut members);
        idx.extend(members.into_iter().take(target));
    }
    idx.sort_unstable();
    Ok((x.select_rows(&idx), idx.iter().map(|&i| y[i]).collect()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn balances() {
        let mut rng = Rng::new(3);
        let x = Matrix::from_fn(30, 2, |r, c| (r * 2 + c) as f64);
        let y: Vec<f64> = (0..30).map(|i| if i < 25 { 0.0 } else { 1.0 }).collect();
        let (xs, ys) = smote(&x, &y, 3, &mut rng).unwrap();
        assert_eq!(ys.iter().filter(|v| **v == 1.0).count(), 25);
        assert_eq!(xs.nrows(), 50);
        // synthetic minority points lie inside the minority bounding box
        for r in 30..50 {
            assert!(xs.get(r, 0) >= 50.0 && xs.get(r, 0) <= 58.0);
        }
        let (_, yo) = random_oversample(&x, &y, &mut rng).unwrap();
        assert_eq!(yo.len(), 50);
        let (_, yu) = random_undersample(&x, &y, &mut rng).unwrap();
        assert_eq!(yu.len(), 10);
    }
}
