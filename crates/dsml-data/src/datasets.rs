//! Synthetic dataset generators (sklearn `make_*` equivalents) and small built-in
//! toy datasets for tests and examples.

use dsml_core::{Matrix, Rng};

/// Classification data: `n_informative` features carry signal from Gaussian class
/// clusters placed on hypercube vertices; the rest are noise. Returns (X, y).
pub fn make_classification(
    n_samples: usize,
    n_features: usize,
    n_informative: usize,
    n_classes: usize,
    class_sep: f64,
    seed: u64,
) -> (Matrix, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let inf = n_informative.clamp(1, n_features);
    let k = n_classes.max(2);
    let centroids: Vec<Vec<f64>> = (0..k)
        .map(|c| (0..inf).map(|j| if (c >> (j % 16)) & 1 == 1 { class_sep } else { -class_sep } + 0.5 * class_sep * rng.normal() * if j >= 16 { 1.0 } else { 0.0 }).collect())
        .collect();
    // ensure distinct centroids when k > 2^inf by jittering
    let centroids: Vec<Vec<f64>> = centroids
        .into_iter()
        .enumerate()
        .map(|(c, v)| {
            v.into_iter()
                .map(|x| {
                    x + if c >= (1 << inf.min(16)) {
                        rng.normal() * class_sep
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect();
    let mut x = Matrix::zeros(n_samples, n_features);
    let mut y = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let c = i % k;
        for j in 0..n_features {
            let v = if j < inf {
                centroids[c][j] + rng.normal()
            } else {
                rng.normal()
            };
            x.set(i, j, v);
        }
        y.push(c as f64);
    }
    // shuffle rows
    let p = rng.permutation(n_samples);
    let x = x.select_rows(&p);
    let y = p.iter().map(|&i| y[i]).collect();
    (x, y)
}

/// Linear regression data y = X·w + noise with `n_informative` non-zero weights.
/// Returns (X, y, true coefficients).
pub fn make_regression(
    n_samples: usize,
    n_features: usize,
    n_informative: usize,
    noise: f64,
    seed: u64,
) -> (Matrix, Vec<f64>, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let mut w = vec![0.0; n_features];
    for wj in w.iter_mut().take(n_informative.min(n_features)) {
        *wj = 100.0 * rng.next_f64();
    }
    let x = Matrix::from_fn(n_samples, n_features, |_, _| rng.normal());
    let y = x
        .rows_iter()
        .map(|r| r.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>() + noise * rng.normal())
        .collect();
    (x, y, w)
}

/// Isotropic Gaussian blobs. Returns (X, labels, centers).
pub fn make_blobs(
    n_samples: usize,
    n_features: usize,
    centers: usize,
    cluster_std: f64,
    seed: u64,
) -> (Matrix, Vec<f64>, Matrix) {
    let mut rng = Rng::new(seed);
    let c = Matrix::from_fn(centers, n_features, |_, _| rng.uniform(-10.0, 10.0));
    let mut x = Matrix::zeros(n_samples, n_features);
    let mut y = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let k = i % centers;
        for j in 0..n_features {
            x.set(i, j, c.get(k, j) + cluster_std * rng.normal());
        }
        y.push(k as f64);
    }
    (x, y, c)
}

/// Two interleaving half circles.
pub fn make_moons(n_samples: usize, noise: f64, seed: u64) -> (Matrix, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let mut x = Matrix::zeros(n_samples, 2);
    let mut y = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let outer = i % 2 == 0;
        let t = std::f64::consts::PI * rng.next_f64();
        let (a, b) = if outer {
            (t.cos(), t.sin())
        } else {
            (1.0 - t.cos(), 0.5 - t.sin())
        };
        x.set(i, 0, a + noise * rng.normal());
        x.set(i, 1, b + noise * rng.normal());
        y.push(if outer { 0.0 } else { 1.0 });
    }
    (x, y)
}

/// Concentric circles (inner circle radius = `factor`).
pub fn make_circles(n_samples: usize, noise: f64, factor: f64, seed: u64) -> (Matrix, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let mut x = Matrix::zeros(n_samples, 2);
    let mut y = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let inner = i % 2 == 1;
        let t = 2.0 * std::f64::consts::PI * rng.next_f64();
        let r = if inner { factor } else { 1.0 };
        x.set(i, 0, r * t.cos() + noise * rng.normal());
        x.set(i, 1, r * t.sin() + noise * rng.normal());
        y.push(if inner { 1.0 } else { 0.0 });
    }
    (x, y)
}

/// Friedman #1 nonlinear regression benchmark.
pub fn make_friedman1(
    n_samples: usize,
    n_features: usize,
    noise: f64,
    seed: u64,
) -> (Matrix, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let d = n_features.max(5);
    let x = Matrix::from_fn(n_samples, d, |_, _| rng.next_f64());
    let y = x
        .rows_iter()
        .map(|r| {
            10.0 * (std::f64::consts::PI * r[0] * r[1]).sin()
                + 20.0 * (r[2] - 0.5).powi(2)
                + 10.0 * r[3]
                + 5.0 * r[4]
                + noise * rng.normal()
        })
        .collect();
    (x, y)
}

/// Swiss roll manifold (3-D) with its 1-D position parameter.
pub fn make_swiss_roll(n_samples: usize, noise: f64, seed: u64) -> (Matrix, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let mut x = Matrix::zeros(n_samples, 3);
    let mut t = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let ti = 1.5 * std::f64::consts::PI * (1.0 + 2.0 * rng.next_f64());
        x.set(i, 0, ti * ti.cos() + noise * rng.normal());
        x.set(i, 1, 21.0 * rng.next_f64() + noise * rng.normal());
        x.set(i, 2, ti * ti.sin() + noise * rng.normal());
        t.push(ti);
    }
    (x, t)
}

/// Sparse low-rank-ish non-negative "document–term" count matrix for topic models.
pub fn make_topic_counts(
    n_docs: usize,
    vocab: usize,
    n_topics: usize,
    doc_len: usize,
    seed: u64,
) -> Matrix {
    let mut rng = Rng::new(seed);
    let topics: Vec<Vec<f64>> = (0..n_topics)
        .map(|k| {
            (0..vocab)
                .map(|w| if w % n_topics == k { 1.0 } else { 0.02 })
                .collect()
        })
        .collect();
    let mut m = Matrix::zeros(n_docs, vocab);
    for d in 0..n_docs {
        let k = d % n_topics;
        for _ in 0..doc_len {
            let w = rng.weighted_index(&topics[k]);
            m.set(d, w, m.get(d, w) + 1.0);
        }
    }
    m
}

/// The classic 150-sample, 4-feature, 3-class Iris-like dataset generated from the
/// published per-class feature means and standard deviations (synthetic, not the
/// original measurements).
pub fn iris_like(seed: u64) -> (Matrix, Vec<f64>) {
    let means = [
        [5.006, 3.428, 1.462, 0.246],
        [5.936, 2.770, 4.260, 1.326],
        [6.588, 2.974, 5.552, 2.026],
    ];
    let stds = [
        [0.352, 0.379, 0.174, 0.105],
        [0.516, 0.314, 0.470, 0.198],
        [0.636, 0.322, 0.552, 0.275],
    ];
    let mut rng = Rng::new(seed);
    let mut x = Matrix::zeros(150, 4);
    let mut y = Vec::with_capacity(150);
    for i in 0..150 {
        let c = i / 50;
        for j in 0..4 {
            x.set(i, j, (means[c][j] + stds[c][j] * rng.normal()).max(0.1));
        }
        y.push(c as f64);
    }
    (x, y)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shapes() {
        let (x, y) = make_classification(200, 10, 4, 3, 2.0, 0);
        assert_eq!(x.shape(), (200, 10));
        assert_eq!(dsml_core::validation::unique_labels(&y).len(), 3);
        let (x, y, w) = make_regression(50, 5, 2, 0.0, 0);
        let pred: Vec<f64> = x
            .rows_iter()
            .map(|r| r.iter().zip(&w).map(|(a, b)| a * b).sum())
            .collect();
        assert!(pred.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-9));
        assert_eq!(make_blobs(30, 2, 3, 1.0, 0).0.shape(), (30, 2));
        assert_eq!(make_moons(20, 0.1, 0).0.nrows(), 20);
        assert_eq!(make_circles(20, 0.1, 0.5, 0).1.len(), 20);
        assert_eq!(make_friedman1(20, 5, 0.0, 0).0.ncols(), 5);
        assert_eq!(make_swiss_roll(20, 0.0, 0).0.ncols(), 3);
        assert_eq!(make_topic_counts(10, 20, 2, 30, 0).sum(), 300.0);
        assert_eq!(iris_like(0).0.nrows(), 150);
    }
}
