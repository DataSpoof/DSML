//! Nearest-neighbour models: k-NN / radius classifiers and regressors, nearest
//! centroid, and the `NearestNeighbors` index (KD-tree for low-dimensional Euclidean
//! data, ball tree for higher dimensions and other true metrics, parallel brute force
//! otherwise) used across DSML.

use crate::common::*;
use dsml_core::parallel::{default_threads, par_range};
use dsml_core::{DsmlError, Estimator, Matrix, Result};

/// Distance metric.
pub fn distance(metric: &str, p: f64, a: &[f64], b: &[f64]) -> f64 {
    match metric {
        "manhattan" | "cityblock" | "l1" => a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum(),
        "chebyshev" => a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max),
        "cosine" => 1.0 - dsml_core::matrix::cosine_similarity(a, b),
        "minkowski" if p != 2.0 => a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs().powf(p))
            .sum::<f64>()
            .powf(1.0 / p),
        _ => dsml_core::matrix::euclidean(a, b),
    }
}

/// KD-tree over the rows of a matrix (Euclidean metric).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct KdTree {
    data: Matrix,
    // nodes: (point index, split dim, left, right) with usize::MAX = none
    nodes: Vec<(usize, usize, usize, usize)>,
    root: usize,
}

impl KdTree {
    pub fn new(data: Matrix) -> Self {
        let mut idx: Vec<usize> = (0..data.nrows()).collect();
        let mut nodes = Vec::with_capacity(data.nrows());
        let root = Self::build(&data, &mut idx[..], 0, &mut nodes);
        KdTree { data, nodes, root }
    }
    fn build(
        data: &Matrix,
        idx: &mut [usize],
        depth: usize,
        nodes: &mut Vec<(usize, usize, usize, usize)>,
    ) -> usize {
        if idx.is_empty() {
            return usize::MAX;
        }
        // split on the dimension of largest spread
        let d = data.ncols();
        let dim = (0..d)
            .max_by(|&a, &b| {
                let spread = |c: usize| {
                    idx.iter()
                        .map(|&i| data.get(i, c))
                        .fold(f64::NEG_INFINITY, f64::max)
                        - idx
                            .iter()
                            .map(|&i| data.get(i, c))
                            .fold(f64::INFINITY, f64::min)
                };
                spread(a).partial_cmp(&spread(b)).expect("finite")
            })
            .unwrap_or(depth % d.max(1));
        idx.sort_by(|&a, &b| {
            data.get(a, dim)
                .partial_cmp(&data.get(b, dim))
                .expect("finite")
        });
        let mid = idx.len() / 2;
        let id = nodes.len();
        nodes.push((idx[mid], dim, usize::MAX, usize::MAX));
        let (l, r) = idx.split_at_mut(mid);
        let left = Self::build(data, l, depth + 1, nodes);
        let right = Self::build(data, &mut r[1..], depth + 1, nodes);
        nodes[id].2 = left;
        nodes[id].3 = right;
        id
    }
    /// k nearest neighbours: (squared distance, index) sorted ascending.
    pub fn query(&self, q: &[f64], k: usize) -> Vec<(f64, usize)> {
        let mut heap: Vec<(f64, usize)> = Vec::with_capacity(k + 1);
        self.search(self.root, q, k, &mut heap);
        heap.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite"));
        heap
    }
    fn search(&self, node: usize, q: &[f64], k: usize, best: &mut Vec<(f64, usize)>) {
        if node == usize::MAX {
            return;
        }
        let (pi, dim, l, r) = self.nodes[node];
        let d2 = dsml_core::matrix::sq_euclidean(q, self.data.row(pi));
        let worst = |b: &Vec<(f64, usize)>| b.iter().map(|v| v.0).fold(f64::NEG_INFINITY, f64::max);
        if best.len() < k {
            best.push((d2, pi));
        } else if d2 < worst(best) {
            let wi = best
                .iter()
                .enumerate()
                .max_by(|a, b| a.1 .0.partial_cmp(&b.1 .0).expect("finite"))
                .map(|v| v.0)
                .expect("non-empty");
            best[wi] = (d2, pi);
        }
        let diff = q[dim] - self.data.get(pi, dim);
        let (near, far) = if diff <= 0.0 { (l, r) } else { (r, l) };
        self.search(near, q, k, best);
        if best.len() < k || diff * diff < worst(best) {
            self.search(far, q, k, best);
        }
    }
    /// All points within `radius` (Euclidean).
    pub fn query_radius(&self, q: &[f64], radius: f64) -> Vec<(f64, usize)> {
        let mut out = Vec::new();
        let r2 = radius * radius;
        let mut st = vec![self.root];
        while let Some(n) = st.pop() {
            if n == usize::MAX {
                continue;
            }
            let (pi, dim, l, r) = self.nodes[n];
            let d2 = dsml_core::matrix::sq_euclidean(q, self.data.row(pi));
            if d2 <= r2 {
                out.push((d2.sqrt(), pi));
            }
            let diff = q[dim] - self.data.get(pi, dim);
            if diff <= radius {
                st.push(l);
            }
            if diff >= -radius {
                st.push(r);
            }
        }
        out.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite"));
        out
    }
}

/// Ball tree over the rows of a matrix for any metric that obeys the triangle inequality
/// (Euclidean, Manhattan, Chebyshev, Minkowski with `p ≥ 1`).
///
/// Each node stores the centroid of its points and the largest distance from the centroid
/// to any of them. A node is skipped when `d(q, centroid) − radius` exceeds the current
/// k-th best distance. Ball trees keep pruning in higher dimensions when the data has low
/// intrinsic dimension (clusters, manifolds). On uniformly spread high-dimensional data no
/// index beats brute force, and the tree then degrades to roughly brute-force cost.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct BallTree {
    data: Matrix,
    pub metric: String,
    pub p: f64,
    /// Row indices permuted so that every node covers a contiguous range.
    idx: Vec<usize>,
    /// Per node: (start, end, left child, right child); children are usize::MAX in leaves.
    nodes: Vec<(usize, usize, usize, usize)>,
    radius: Vec<f64>,
    /// Node centroids, one row per node.
    centroids: Vec<Vec<f64>>,
    pub leaf_size: usize,
}

impl BallTree {
    /// Metrics for which the ball-tree bound is valid.
    pub fn supports(metric: &str, p: f64) -> bool {
        match metric {
            "euclidean" | "l2" | "manhattan" | "cityblock" | "l1" | "chebyshev" => true,
            "minkowski" => p >= 1.0,
            _ => false,
        }
    }
    pub fn new(data: Matrix, metric: &str, p: f64, leaf_size: usize) -> Result<Self> {
        if !Self::supports(metric, p) {
            return Err(DsmlError::invalid(format!(
                "ball tree needs a true metric, got `{metric}`"
            )));
        }
        let mut t = BallTree {
            idx: (0..data.nrows()).collect(),
            data,
            metric: metric.into(),
            p,
            nodes: vec![],
            radius: vec![],
            centroids: vec![],
            leaf_size: leaf_size.max(1),
        };
        if t.data.nrows() > 0 {
            t.build(0, t.data.nrows());
        }
        Ok(t)
    }
    fn dist(&self, a: &[f64], b: &[f64]) -> f64 {
        distance(&self.metric, self.p, a, b)
    }
    fn build(&mut self, start: usize, end: usize) -> usize {
        let d = self.data.ncols();
        let n = (end - start) as f64;
        let mut c = vec![0.0; d];
        for &i in &self.idx[start..end] {
            for (cj, v) in c.iter_mut().zip(self.data.row(i)) {
                *cj += v / n;
            }
        }
        let r = self.idx[start..end]
            .iter()
            .map(|&i| self.dist(&c, self.data.row(i)))
            .fold(0.0, f64::max);
        let id = self.nodes.len();
        self.nodes.push((start, end, usize::MAX, usize::MAX));
        self.radius.push(r);
        self.centroids.push(c);
        if end - start > self.leaf_size {
            // split at the median of the dimension with the largest spread
            let dim = (0..d)
                .max_by(|&a, &b| {
                    let spread = |col: usize| {
                        let it = self.idx[start..end].iter().map(|&i| self.data.get(i, col));
                        let (lo, hi) = it.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| {
                            (l.min(v), h.max(v))
                        });
                        hi - lo
                    };
                    spread(a).total_cmp(&spread(b))
                })
                .unwrap_or(0);
            let mid = start + (end - start) / 2;
            let data = &self.data;
            self.idx[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
                data.get(a, dim).total_cmp(&data.get(b, dim))
            });
            let l = self.build(start, mid);
            let rr = self.build(mid, end);
            self.nodes[id].2 = l;
            self.nodes[id].3 = rr;
        }
        id
    }
    /// k nearest neighbours as (distance, index), ascending, and the number of point
    /// distances evaluated.
    pub fn query_with_stats(&self, q: &[f64], k: usize) -> (Vec<(f64, usize)>, usize) {
        let mut best: Vec<(f64, usize)> = Vec::with_capacity(k + 1);
        let mut evals = 0;
        if k > 0 && !self.nodes.is_empty() {
            let d0 = self.dist(q, &self.centroids[0]);
            self.search(0, d0, q, k, &mut best, &mut evals);
        }
        best.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        (best, evals)
    }
    pub fn query(&self, q: &[f64], k: usize) -> Vec<(f64, usize)> {
        self.query_with_stats(q, k).0
    }
    fn kth(best: &[(f64, usize)], k: usize) -> f64 {
        if best.len() < k {
            f64::INFINITY
        } else {
            best.iter().map(|v| v.0).fold(f64::NEG_INFINITY, f64::max)
        }
    }
    fn search(
        &self,
        node: usize,
        d_centroid: f64,
        q: &[f64],
        k: usize,
        best: &mut Vec<(f64, usize)>,
        evals: &mut usize,
    ) {
        if d_centroid - self.radius[node] > Self::kth(best, k) {
            return;
        }
        let (s, e, l, r) = self.nodes[node];
        if l == usize::MAX {
            for &i in &self.idx[s..e] {
                *evals += 1;
                let d = self.dist(q, self.data.row(i));
                if best.len() < k {
                    best.push((d, i));
                } else if d < Self::kth(best, k) {
                    let wi = (0..best.len())
                        .max_by(|&a, &b| best[a].0.total_cmp(&best[b].0))
                        .expect("non-empty");
                    best[wi] = (d, i);
                }
            }
            return;
        }
        let (dl, dr) = (
            self.dist(q, &self.centroids[l]),
            self.dist(q, &self.centroids[r]),
        );
        if dl <= dr {
            self.search(l, dl, q, k, best, evals);
            self.search(r, dr, q, k, best, evals);
        } else {
            self.search(r, dr, q, k, best, evals);
            self.search(l, dl, q, k, best, evals);
        }
    }
    /// All points within `radius`, ascending by distance.
    pub fn query_radius(&self, q: &[f64], radius: f64) -> Vec<(f64, usize)> {
        let mut out = vec![];
        if self.nodes.is_empty() {
            return out;
        }
        let mut st = vec![0usize];
        while let Some(n) = st.pop() {
            if self.dist(q, &self.centroids[n]) - self.radius[n] > radius {
                continue;
            }
            let (s, e, l, r) = self.nodes[n];
            if l == usize::MAX {
                for &i in &self.idx[s..e] {
                    let d = self.dist(q, self.data.row(i));
                    if d <= radius {
                        out.push((d, i));
                    }
                }
            } else {
                st.push(l);
                st.push(r);
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        out
    }
}

/// Unsupervised neighbour search.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct NearestNeighbors {
    pub metric: String,
    pub p: f64,
    data: Matrix,
    kd: Option<KdTree>,
    ball: Option<BallTree>,
}

impl NearestNeighbors {
    pub fn new(metric: &str) -> Self {
        NearestNeighbors {
            metric: metric.into(),
            p: 2.0,
            data: Matrix::zeros(0, 0),
            kd: None,
            ball: None,
        }
    }
    pub fn fit(&mut self, x: &Matrix) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let euclid = matches!(self.metric.as_str(), "euclidean" | "l2")
            || (self.metric == "minkowski" && self.p == 2.0);
        // KD-tree for low-dimensional Euclidean data; ball tree for higher dimensions and
        // the other true metrics; brute force for small sets and non-metrics (cosine)
        self.kd = (euclid && x.ncols() <= 16 && x.nrows() > 64).then(|| KdTree::new(x.clone()));
        self.ball =
            if self.kd.is_none() && x.nrows() > 64 && BallTree::supports(&self.metric, self.p) {
                Some(BallTree::new(x.clone(), &self.metric, self.p, 32)?)
            } else {
                None
            };
        self.data = x.clone();
        Ok(())
    }
    pub fn n_samples(&self) -> usize {
        self.data.nrows()
    }
    pub fn data(&self) -> &Matrix {
        &self.data
    }
    /// For each query row: k (distance, index) pairs, ascending. `skip_self` drops an
    /// exact self-match (when querying the training set).
    pub fn kneighbors(
        &self,
        q: &Matrix,
        k: usize,
        skip_self: bool,
    ) -> Result<Vec<Vec<(f64, usize)>>> {
        if self.data.nrows() == 0 {
            return Err(DsmlError::not_fitted("NearestNeighbors"));
        }
        if q.ncols() != self.data.ncols() {
            return Err(DsmlError::shape("kneighbors", self.data.ncols(), q.ncols()));
        }
        let kk = (k + usize::from(skip_self)).min(self.data.nrows());
        let threads = if q.nrows() * self.data.nrows() > 20_000 {
            default_threads()
        } else {
            1
        };
        Ok(par_range(q.nrows(), threads, |r| {
            let row = q.row(r);
            let mut res: Vec<(f64, usize)> = if let Some(kd) = &self.kd {
                kd.query(row, kk)
                    .into_iter()
                    .map(|(d2, i)| (d2.sqrt(), i))
                    .collect()
            } else if let Some(bt) = &self.ball {
                bt.query(row, kk)
            } else {
                let mut all: Vec<(f64, usize)> = (0..self.data.nrows())
                    .map(|i| (distance(&self.metric, self.p, row, self.data.row(i)), i))
                    .collect();
                if kk < all.len() {
                    all.select_nth_unstable_by(kk - 1, |a, b| {
                        a.0.partial_cmp(&b.0).expect("finite")
                    });
                    all.truncate(kk);
                }
                all.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite"));
                all
            };
            if skip_self {
                if let Some(pos) = res.iter().position(|(d, _)| *d == 0.0) {
                    res.remove(pos);
                } else {
                    res.pop();
                }
            }
            res.truncate(k);
            res
        }))
    }
    /// Neighbours within a radius.
    pub fn radius_neighbors(&self, q: &Matrix, radius: f64) -> Vec<Vec<(f64, usize)>> {
        let threads = if q.nrows() * self.data.nrows() > 20_000 {
            default_threads()
        } else {
            1
        };
        par_range(q.nrows(), threads, |r| {
            let row = q.row(r);
            if let Some(kd) = &self.kd {
                return kd.query_radius(row, radius);
            }
            if let Some(bt) = &self.ball {
                return bt.query_radius(row, radius);
            }
            let mut v: Vec<(f64, usize)> = (0..self.data.nrows())
                .map(|i| (distance(&self.metric, self.p, row, self.data.row(i)), i))
                .filter(|(d, _)| *d <= radius)
                .collect();
            v.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite"));
            v
        })
    }
}

macro_rules! knn {
    ($ty:ident, $name:expr, $classifier:expr) => {
        /// k-nearest-neighbours model.
        #[derive(Clone, Debug, dsml_derive::State)]
        pub struct $ty {
            pub n_neighbors: usize,
            pub weights: String,
            pub metric: String,
            pub p: f64,
            /// When set, use all neighbours within this radius instead of k.
            pub radius: Option<f64>,
            index: NearestNeighbors,
            y: Vec<f64>,
            enc: Vec<usize>,
            classes: Vec<f64>,
            n_features: Option<usize>,
        }
        impl Default for $ty {
            fn default() -> Self {
                $ty { n_neighbors: 5, weights: "uniform".into(), metric: "euclidean".into(), p: 2.0, radius: None, index: NearestNeighbors::new("euclidean"), y: vec![], enc: vec![], classes: vec![], n_features: None }
            }
        }
        impl $ty {
            pub fn new(n_neighbors: usize) -> Self {
                $ty { n_neighbors, ..Default::default() }
            }
            /// Radius-based variant (RadiusNeighbors*).
            pub fn radius(radius: f64) -> Self {
                $ty { radius: Some(radius), ..Default::default() }
            }
            fn neigh(&self, x: &Matrix) -> Result<Vec<Vec<(f64, usize)>>> {
                check_fitted_predict(x, self.n_features, $name)?;
                match self.radius {
                    Some(r) => Ok(self.index.radius_neighbors(x, r)),
                    None => self.index.kneighbors(x, self.n_neighbors, false),
                }
            }
            fn weights_of(&self, nb: &[(f64, usize)]) -> Vec<f64> {
                if self.weights == "distance" {
                    if nb.iter().any(|(d, _)| *d == 0.0) {
                        return nb.iter().map(|(d, _)| if *d == 0.0 { 1.0 } else { 0.0 }).collect();
                    }
                    nb.iter().map(|(d, _)| 1.0 / d).collect()
                } else {
                    vec![1.0; nb.len()]
                }
            }
        }
        hyper_params!($ty, $name; n_neighbors: usize, weights: string, metric: string, p: f64, radius: opt_f64);
        impl Estimator for $ty {
            fn name(&self) -> &'static str {
                $name
            }
            fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
                if $classifier {
                    let (c, e) = prepare_classification(x, y)?;
                    self.classes = c;
                    self.enc = e;
                } else {
                    prepare_regression(x, y)?;
                }
                if self.radius.is_none() && self.n_neighbors == 0 {
                    return Err(DsmlError::param("n_neighbors", "must be >= 1"));
                }
                self.index = NearestNeighbors::new(&self.metric);
                self.index.p = self.p;
                self.index.fit(x)?;
                self.y = y.to_vec();
                self.n_features = Some(x.ncols());
                Ok(())
            }
            fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
                if $classifier {
                    return Ok(proba_to_labels(&self.predict_proba(x)?, &self.classes));
                }
                let nb = self.neigh(x)?;
                Ok(nb.iter().map(|n| {
                    let w = self.weights_of(n);
                    let s: f64 = w.iter().sum();
                    if s == 0.0 { f64::NAN } else { n.iter().zip(&w).map(|((_, i), wi)| self.y[*i] * wi).sum::<f64>() / s }
                }).collect())
            }
            fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
                if !$classifier {
                    return Err(DsmlError::unsupported("regressors have no predict_proba"));
                }
                let nb = self.neigh(x)?;
                let k = self.classes.len();
                let mut p = Matrix::zeros(x.nrows(), k);
                for (r, n) in nb.iter().enumerate() {
                    let w = self.weights_of(n);
                    let s: f64 = w.iter().sum();
                    if s == 0.0 {
                        p.row_mut(r).iter_mut().for_each(|v| *v = 1.0 / k as f64); // outlier: no neighbours in radius
                        continue;
                    }
                    for ((_, i), wi) in n.iter().zip(&w) {
                        let c = self.enc[*i];
                        p.set(r, c, p.get(r, c) + wi / s);
                    }
                }
                Ok(p)
            }
            fn classes(&self) -> &[f64] {
                &self.classes
            }
            fn is_classifier(&self) -> bool {
                $classifier
            }
            fn n_features_in(&self) -> Option<usize> {
                self.n_features
            }
            estimator_common!(Estimator);
        }
    };
}

knn!(KNeighborsClassifier, "KNeighborsClassifier", true);
knn!(KNeighborsRegressor, "KNeighborsRegressor", false);

/// Nearest centroid classifier (optionally with shrunken centroids).
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct NearestCentroid {
    pub shrink_threshold: Option<f64>,
    pub centroids_: Matrix,
    classes: Vec<f64>,
    n_features: Option<usize>,
}
hyper_params!(NearestCentroid, "NearestCentroid"; shrink_threshold: opt_f64);
impl Estimator for NearestCentroid {
    fn name(&self) -> &'static str {
        "NearestCentroid"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let (classes, enc) = prepare_classification(x, y)?;
        let (n, d) = x.shape();
        let k = classes.len();
        let mut c = Matrix::zeros(k, d);
        let mut cnt = vec![0.0; k];
        for i in 0..n {
            cnt[enc[i]] += 1.0;
            for j in 0..d {
                c.set(enc[i], j, c.get(enc[i], j) + x.get(i, j));
            }
        }
        for ci in 0..k {
            c.row_mut(ci).iter_mut().for_each(|v| *v /= cnt[ci]);
        }
        if let Some(t) = self.shrink_threshold {
            let mean = x.col_means();
            let mut s = vec![0.0; d];
            for i in 0..n {
                for j in 0..d {
                    s[j] += (x.get(i, j) - c.get(enc[i], j)).powi(2);
                }
            }
            let s: Vec<f64> = s
                .iter()
                .map(|v| (v / (n - k).max(1) as f64).sqrt())
                .collect();
            let s0 = dsml_numerical::stats::median(&s);
            for ci in 0..k {
                let m = (1.0 / cnt[ci] - 1.0 / n as f64).sqrt();
                for j in 0..d {
                    let sj = s[j] + s0;
                    let dev = (c.get(ci, j) - mean[j]) / (m * sj);
                    let shr = dev.signum() * (dev.abs() - t).max(0.0);
                    c.set(ci, j, mean[j] + m * sj * shr);
                }
            }
        }
        self.centroids_ = c;
        self.classes = classes;
        self.n_features = Some(d);
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        check_fitted_predict(x, self.n_features, self.name())?;
        Ok(x.rows_iter()
            .map(|r| {
                let i = (0..self.centroids_.nrows())
                    .min_by(|&a, &b| {
                        dsml_core::matrix::sq_euclidean(r, self.centroids_.row(a))
                            .partial_cmp(&dsml_core::matrix::sq_euclidean(
                                r,
                                self.centroids_.row(b),
                            ))
                            .expect("finite")
                    })
                    .expect("non-empty");
                self.classes[i]
            })
            .collect())
    }
    fn classes(&self) -> &[f64] {
        &self.classes
    }
    fn is_classifier(&self) -> bool {
        true
    }
    fn n_features_in(&self) -> Option<usize> {
        self.n_features
    }
    estimator_common!(Estimator);
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;
    #[test]
    fn kd_tree_matches_brute_force() {
        let mut rng = Rng::new(0);
        let x = Matrix::from_fn(500, 3, |_, _| rng.normal());
        let q = Matrix::from_fn(20, 3, |_, _| rng.normal());
        let mut nn = NearestNeighbors::new("euclidean");
        nn.fit(&x).unwrap();
        let fast = nn.kneighbors(&q, 5, false).unwrap();
        let mut brute = NearestNeighbors::new("manhattan_off");
        brute.metric = "l2_brute".into();
        brute.fit(&x).unwrap();
        let slow = brute.kneighbors(&q, 5, false).unwrap();
        for (a, b) in fast.iter().zip(&slow) {
            assert_eq!(
                a.iter().map(|v| v.1).collect::<Vec<_>>(),
                b.iter().map(|v| v.1).collect::<Vec<_>>()
            );
        }
        let rad = nn.radius_neighbors(&q, 0.5);
        let rad_b = brute.radius_neighbors(&q, 0.5);
        assert_eq!(
            rad.iter().map(|v| v.len()).collect::<Vec<_>>(),
            rad_b.iter().map(|v| v.len()).collect::<Vec<_>>()
        );
    }
    #[test]
    fn ball_tree_matches_brute_force_in_high_dimensions() {
        let mut rng = Rng::new(3);
        // 40-D points near a 3-D subspace in 8 clusters: low intrinsic dimension
        let basis = Matrix::from_fn(3, 40, |_, _| rng.normal());
        let centers = Matrix::from_fn(8, 3, |_, _| 6.0 * rng.normal());
        let sample = |rng: &mut Rng| -> Vec<f64> {
            let c = rng.gen_range(8);
            let z: Vec<f64> = (0..3).map(|j| centers.get(c, j) + rng.normal()).collect();
            (0..40)
                .map(|d| (0..3).map(|j| z[j] * basis.get(j, d)).sum::<f64>() + 0.05 * rng.normal())
                .collect()
        };
        let rows: Vec<Vec<f64>> = (0..3000).map(|_| sample(&mut rng)).collect();
        let x = Matrix::from_fn(3000, 40, |i, j| rows[i][j]);
        let qs: Vec<Vec<f64>> = (0..25).map(|_| sample(&mut rng)).collect();
        let q = Matrix::from_fn(25, 40, |i, j| qs[i][j]);
        for (metric, p) in [
            ("euclidean", 2.0),
            ("manhattan", 2.0),
            ("chebyshev", 2.0),
            ("minkowski", 3.0),
        ] {
            let mut nn = NearestNeighbors::new(metric);
            nn.p = p;
            nn.fit(&x).unwrap();
            assert!(nn.ball.is_some() && nn.kd.is_none(), "{metric}");
            let fast = nn.kneighbors(&q, 7, false).unwrap();
            let brute: Vec<Vec<(f64, usize)>> = (0..q.nrows())
                .map(|r| {
                    let mut all: Vec<(f64, usize)> = (0..x.nrows())
                        .map(|i| (distance(metric, p, q.row(r), x.row(i)), i))
                        .collect();
                    all.sort_by(|a, b| a.0.total_cmp(&b.0));
                    all.truncate(7);
                    all
                })
                .collect();
            for (a, b) in fast.iter().zip(&brute) {
                for (u, v) in a.iter().zip(b) {
                    assert!((u.0 - v.0).abs() < 1e-9, "{metric}: {u:?} vs {v:?}");
                }
            }
            let radius = fast[0][3].0;
            let rad = nn.radius_neighbors(&q.select_rows(&[0]), radius);
            assert_eq!(
                rad[0].len(),
                (0..x.nrows())
                    .filter(|&i| distance(metric, p, q.row(0), x.row(i)) <= radius)
                    .count()
            );
        }
        // pruning: far fewer distance evaluations than brute force on clustered data
        let bt = BallTree::new(x.clone(), "euclidean", 2.0, 32).unwrap();
        let evals: usize = (0..q.nrows())
            .map(|r| bt.query_with_stats(q.row(r), 5).1)
            .sum();
        assert!(evals * 4 < q.nrows() * x.nrows(), "{evals} evaluations");
        assert!(BallTree::new(x, "cosine", 2.0, 32).is_err());
    }
    #[test]
    fn knn_models() {
        let mut rng = Rng::new(1);
        let x = Matrix::from_fn(300, 2, |_, _| rng.normal());
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| if r[0] > 0.0 { 1.0 } else { 0.0 })
            .collect();
        let mut k = KNeighborsClassifier::new(5);
        k.weights = "distance".into();
        k.fit(&x, &y).unwrap();
        assert_eq!(k.score(&x, &y).unwrap(), 1.0);
        let mut r = KNeighborsClassifier::radius(0.8);
        r.fit(&x, &y).unwrap();
        assert!(r.score(&x, &y).unwrap() > 0.9);
        let yr: Vec<f64> = x.rows_iter().map(|r| r[0] * 2.0).collect();
        let mut kr = KNeighborsRegressor::new(3);
        kr.fit(&x, &yr).unwrap();
        assert!(kr.score(&x, &yr).unwrap() > 0.95);
        let mut nc = NearestCentroid::default();
        nc.fit(&x, &y).unwrap();
        assert!(nc.score(&x, &y).unwrap() > 0.9);
        nc.shrink_threshold = Some(0.2);
        nc.fit(&x, &y).unwrap();
        assert!(nc.score(&x, &y).unwrap() > 0.9);
    }
}
