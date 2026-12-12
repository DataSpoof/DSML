//! Train/test splitting (random, stratified, by group, temporal).

use dsml_core::validation::unique_labels;
use dsml_core::{DsmlError, Matrix, Result, Rng};

/// Result of a split.
#[derive(Clone, Debug)]
pub struct Split {
    pub x_train: Matrix,
    pub x_test: Matrix,
    pub y_train: Vec<f64>,
    pub y_test: Vec<f64>,
    pub train_idx: Vec<usize>,
    pub test_idx: Vec<usize>,
}

fn n_test(n: usize, test_size: f64) -> Result<usize> {
    if !(test_size > 0.0 && test_size < 1.0) {
        return Err(DsmlError::param("test_size", "must be in (0, 1)"));
    }
    let t = ((n as f64) * test_size).ceil() as usize;
    if t == 0 || t >= n {
        return Err(DsmlError::invalid(format!(
            "test_size {test_size} leaves an empty split for {n} samples"
        )));
    }
    Ok(t)
}

fn make(
    x: &Matrix,
    y: &[f64],
    mut train_idx: Vec<usize>,
    mut test_idx: Vec<usize>,
    keep_order: bool,
) -> Split {
    if keep_order {
        train_idx.sort_unstable();
        test_idx.sort_unstable();
    }
    Split {
        x_train: x.select_rows(&train_idx),
        x_test: x.select_rows(&test_idx),
        y_train: train_idx.iter().map(|&i| y[i]).collect(),
        y_test: test_idx.iter().map(|&i| y[i]).collect(),
        train_idx,
        test_idx,
    }
}

/// Random (optionally stratified) train/test split, like sklearn's `train_test_split`.
pub fn train_test_split(
    x: &Matrix,
    y: &[f64],
    test_size: f64,
    stratify: bool,
    seed: Option<u64>,
) -> Result<Split> {
    if x.nrows() != y.len() {
        return Err(DsmlError::shape("train_test_split", x.nrows(), y.len()));
    }
    let n = y.len();
    let t = n_test(n, test_size)?;
    let mut rng = Rng::from_option(seed);
    if !stratify {
        let perm = rng.permutation(n);
        return Ok(make(x, y, perm[t..].to_vec(), perm[..t].to_vec(), false));
    }
    let mut train = Vec::new();
    let mut test = Vec::new();
    let classes = unique_labels(y);
    // allocate test counts per class proportionally (largest remainder)
    let members: Vec<Vec<usize>> = classes
        .iter()
        .map(|c| (0..n).filter(|&i| y[i] == *c).collect())
        .collect();
    let exact: Vec<f64> = members
        .iter()
        .map(|m| m.len() as f64 * t as f64 / n as f64)
        .collect();
    let mut alloc: Vec<usize> = exact.iter().map(|e| e.floor() as usize).collect();
    let mut rem: Vec<(f64, usize)> = exact
        .iter()
        .enumerate()
        .map(|(i, e)| (e - e.floor(), i))
        .collect();
    rem.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("finite"));
    let mut left = t - alloc.iter().sum::<usize>();
    for (_, i) in rem {
        if left == 0 {
            break;
        }
        if alloc[i] < members[i].len() {
            alloc[i] += 1;
            left -= 1;
        }
    }
    for (m, k) in members.into_iter().zip(alloc) {
        let mut m = m;
        rng.shuffle(&mut m);
        test.extend_from_slice(&m[..k]);
        train.extend_from_slice(&m[k..]);
    }
    rng.shuffle(&mut train);
    rng.shuffle(&mut test);
    Ok(make(x, y, train, test, false))
}

/// Group split: no group appears in both train and test.
pub fn group_split(
    x: &Matrix,
    y: &[f64],
    groups: &[f64],
    test_size: f64,
    seed: Option<u64>,
) -> Result<Split> {
    let mut g = unique_labels(groups);
    let mut rng = Rng::from_option(seed);
    rng.shuffle(&mut g);
    let t = n_test(g.len(), test_size)?;
    let test_groups = &g[..t];
    let (test, train): (Vec<usize>, Vec<usize>) =
        (0..y.len()).partition(|&i| test_groups.contains(&groups[i]));
    Ok(make(x, y, train, test, true))
}

/// Temporal split: the last `test_size` fraction (in row order) is the test set.
pub fn temporal_split(x: &Matrix, y: &[f64], test_size: f64) -> Result<Split> {
    let n = y.len();
    let t = n_test(n, test_size)?;
    Ok(make(x, y, (0..n - t).collect(), (n - t..n).collect(), true))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stratified_keeps_proportions() {
        let x = Matrix::from_fn(100, 1, |r, _| r as f64);
        let y: Vec<f64> = (0..100).map(|i| if i < 90 { 0.0 } else { 1.0 }).collect();
        let s = train_test_split(&x, &y, 0.2, true, Some(1)).unwrap();
        assert_eq!(s.y_test.len(), 20);
        assert_eq!(s.y_test.iter().filter(|v| **v == 1.0).count(), 2);
        let g: Vec<f64> = (0..100).map(|i| (i / 10) as f64).collect();
        let gs = group_split(&x, &y, &g, 0.3, Some(0)).unwrap();
        for i in &gs.test_idx {
            assert!(!gs.train_idx.iter().any(|j| g[*j] == g[*i]));
        }
        let ts = temporal_split(&x, &y, 0.25).unwrap();
        assert_eq!(ts.test_idx[0], 75);
    }
}
