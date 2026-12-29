//! Nearest-neighbour models: k-NN / radius classifiers and regressors, nearest
//! centroid, and the `NearestNeighbors` index (KD-tree for low-dimensional Euclidean
//! data, ball tree for higher dimensions and other true metrics, parallel brute force
//! otherwise) used across DSML.

use crate::common::*;
use dsml_core::matrix::{PackedF32, View};
use dsml_core::parallel::{default_threads, par_range};
use dsml_core::simd;
use dsml_core::{DsmlError, Estimator, Matrix, Result};

fn euclidean(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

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

/// Points per leaf of a [`KdTree`].
const LEAF: usize = 24;
/// Points of a leaf stored together, one coordinate after the other, so that their distances
/// are computed at the same time.
const LANES: usize = 8;

/// KD-tree for Euclidean nearest-neighbour queries. Leaves hold up to 24 points. Every node
/// knows the bounding box of its points and is skipped when the box is farther away than the
/// neighbours found so far.
#[derive(Clone, Debug)]
pub struct KdTree {
    data: Matrix,
    /// Row numbers in tree order.
    idx: Vec<u32>,
    /// The rows in tree order, in groups of [`LANES`] with all values of one coordinate together.
    /// Every leaf starts a new group.
    points: Vec<f64>,
    nodes: Vec<KdNode>,
    /// Lower, then upper corner of the box of every node.
    boxes: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
struct KdNode {
    start: u32,
    end: u32,
    /// The children are `child` and `child + 1`; 0 marks a leaf.
    child: u32,
    /// First group of a leaf in `points`.
    group: u32,
}

/// Only the data is saved; loading builds the tree again.
impl dsml_core::state::Stateful for KdTree {
    fn to_state(&self) -> Result<dsml_core::state::State> {
        let data = dsml_core::state::Stateful::to_state(&self.data)?;
        Ok(dsml_core::state::State::Map(vec![("data".into(), data)]))
    }
    fn from_state(s: &dsml_core::state::State) -> Result<Self> {
        Ok(KdTree::new(dsml_core::state::get_field(s, "data")?))
    }
}

impl KdTree {
    pub fn new(data: Matrix) -> Self {
        let (n, d) = data.shape();
        let mut t = KdTree {
            idx: (0..n as u32).collect(),
            points: Vec::with_capacity(n * d * 5 / 4),
            nodes: vec![KdNode {
                start: 0,
                end: n as u32,
                child: 0,
                group: 0,
            }],
            boxes: vec![],
            data,
        };
        let mut next = 0;
        while next < t.nodes.len() {
            t.split(next);
            next += 1;
        }
        t
    }
    /// Compute the box of a node and give it two children or, if it is small, its points.
    fn split(&mut self, node: usize) {
        let d = self.data.ncols();
        let (start, end) = (
            self.nodes[node].start as usize,
            self.nodes[node].end as usize,
        );
        let idx = &mut self.idx[start..end];
        let (mut lo, mut hi) = (vec![f64::INFINITY; d], vec![f64::NEG_INFINITY; d]);
        for &i in &*idx {
            let row = self.data.row(i as usize);
            for ((lo, hi), v) in lo.iter_mut().zip(&mut hi).zip(row) {
                *lo = lo.min(*v);
                *hi = hi.max(*v);
            }
        }
        let widest = (0..d).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])));
        let flat = widest.map_or(true, |c| hi[c] <= lo[c]);
        self.boxes.extend(&lo);
        self.boxes.extend(&hi);
        if idx.len() > LEAF && !flat {
            let (dim, mid) = (widest.unwrap_or(0), idx.len() / 2);
            let data = &self.data;
            idx.select_nth_unstable_by(mid, |&a, &b| {
                let (va, vb) = (data.get(a as usize, dim), data.get(b as usize, dim));
                va.total_cmp(&vb).then(a.cmp(&b))
            });
            let child = self.nodes.len() as u32;
            let mid = (start + mid) as u32;
            self.nodes[node].child = child;
            for (start, end) in [(start as u32, mid), (mid, end as u32)] {
                self.nodes.push(KdNode {
                    start,
                    end,
                    child: 0,
                    group: 0,
                });
            }
            return;
        }
        self.nodes[node].group = self.points.len().checked_div(d * LANES).unwrap_or(0) as u32;
        for group in idx.chunks(LANES) {
            for c in 0..d {
                for l in 0..LANES {
                    // missing points are infinitely far away
                    let v = group.get(l).map(|&i| self.data.get(i as usize, c));
                    self.points.push(v.unwrap_or(f64::INFINITY));
                }
            }
        }
    }
    /// Squared distance from `q` to the box of a node.
    #[inline(always)]
    fn box_distance(&self, node: u32, q: &[f64]) -> f64 {
        let d = q.len();
        let (lo, hi) = self.boxes[node as usize * 2 * d..][..2 * d].split_at(d);
        let mut s = 0.0;
        for ((q, lo), hi) in q.iter().zip(lo).zip(hi) {
            let below = if *lo > *q { *lo - *q } else { 0.0 };
            let above = if *q > *hi { *q - *hi } else { 0.0 };
            s += (below + above) * (below + above);
        }
        s
    }
    /// Call `found(squared distance, row)` for the points of a leaf.
    #[inline(always)]
    fn scan(&self, node: KdNode, q: &[f64], mut found: impl FnMut(f64, usize)) {
        let size = q.len() * LANES;
        let idx = &self.idx[node.start as usize..node.end as usize];
        let points = &self.points[node.group as usize * size..];
        for (rows, group) in idx.chunks(LANES).zip(points.chunks_exact(size.max(1))) {
            let mut dist = [0.0f64; LANES];
            for (q, c) in q.iter().zip(group.chunks_exact(LANES)) {
                for (s, v) in dist.iter_mut().zip(c) {
                    let diff = q - v;
                    *s += diff * diff;
                }
            }
            for (d, i) in dist.iter().zip(rows) {
                found(*d, *i as usize);
            }
        }
    }
    /// k nearest neighbours: (squared distance, index) sorted ascending.
    pub fn query(&self, q: &[f64], k: usize) -> Vec<(f64, usize)> {
        if k == 0 || self.idx.is_empty() {
            return vec![];
        }
        let mut best: Vec<(f64, usize)> = Vec::with_capacity(k + 1);
        // nodes still to visit with their distance, nearest on top
        let mut open: Vec<(f64, u32)> = vec![(0.0, 0)];
        simd::vectorize(|| {
            let mut worst = f64::INFINITY;
            while let Some((dist, id)) = open.pop() {
                if dist > worst {
                    continue;
                }
                let node = self.nodes[id as usize];
                if node.child > 0 {
                    let (a, b) = (node.child, node.child + 1);
                    let (da, db) = (self.box_distance(a, q), self.box_distance(b, q));
                    let (near, far) = if da <= db {
                        ((da, a), (db, b))
                    } else {
                        ((db, b), (da, a))
                    };
                    if far.0 <= worst {
                        open.push(far);
                    }
                    open.push(near);
                    continue;
                }
                self.scan(node, q, |d2, i| {
                    if d2 < worst || best.len() < k {
                        let at = best.partition_point(|b| b.0 <= d2);
                        best.insert(at, (d2, i));
                        best.truncate(k);
                        if best.len() == k {
                            worst = best[k - 1].0;
                        }
                    }
                });
            }
        });
        // the same rounding as everywhere else
        for b in &mut best {
            b.0 = dsml_core::matrix::sq_euclidean(q, self.data.row(b.1));
        }
        best.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        best
    }
    /// All points within `radius` (Euclidean).
    pub fn query_radius(&self, q: &[f64], radius: f64) -> Vec<(f64, usize)> {
        let mut out = Vec::new();
        let r2 = radius * radius;
        // candidates with some slack for rounding, then an exact check
        let limit = r2 * (1.0 + 1e-9) + 1e-300;
        let mut open = vec![0u32];
        simd::vectorize(|| {
            while let Some(id) = open.pop() {
                if self.idx.is_empty() || self.box_distance(id, q) > limit {
                    continue;
                }
                let node = self.nodes[id as usize];
                if node.child > 0 {
                    open.extend([node.child, node.child + 1]);
                    continue;
                }
                self.scan(node, q, |d2, i| {
                    if d2 <= limit {
                        let d2 = dsml_core::matrix::sq_euclidean(q, self.data.row(i));
                        if d2 <= r2 {
                            out.push((d2.sqrt(), i));
                        }
                    }
                });
            }
        });
        out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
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

/// Training rows per tile in the matrix-multiply neighbour search.
const GEMM_TILE: usize = 512;

/// The training data in single precision, for a first scan that is twice as fast as one in double
/// precision and still never loses a neighbour: a rounding-error bound tells which points could be
/// among the nearest, and their distances are then computed in double precision.
///
/// The data are centred and scaled to norms of at most 1. For a query `q` and a point `x` with
/// `d` coordinates, the computed `|x|² - 2 q·x` is within `(d + 4) u (|q| + |x|)²` of the true
/// value (`u = 2⁻²⁴`), which is at most `slack (|q|² + |x|²)` with some room to spare.
struct SingleScan {
    mean: Vec<f64>,
    scale: f64,
    slack: f32,
    /// Transposed tiles of [`GEMM_TILE`] rows.
    tiles: Vec<PackedF32>,
    /// `|x|² (1 - slack)` and `|x|² (1 + slack)`.
    low: Vec<f32>,
    high: Vec<f32>,
}

/// Squared norms of (centred, scaled) queries up to this keep the scan far from overflow.
const MAX_QUERY_NORM2: f32 = 1e12;

impl SingleScan {
    fn new(x: &Matrix) -> Self {
        let d = x.ncols();
        let mean = x.col_means();
        let norm2 = |row: &[f64]| row.iter().zip(&mean).map(|(v, m)| (v - m) * (v - m)).sum();
        let largest = x.rows_iter().map(norm2).fold(0.0, f64::max).sqrt();
        let scale = if largest > 0.0 { 1.0 / largest } else { 1.0 };
        let mut scan = SingleScan {
            mean,
            scale,
            slack: 2.0 * (d as f32 + 16.0) * (f32::EPSILON / 2.0),
            tiles: vec![],
            low: Vec::with_capacity(x.nrows()),
            high: Vec::with_capacity(x.nrows()),
        };
        for start in (0..x.nrows()).step_by(GEMM_TILE) {
            let end = (start + GEMM_TILE).min(x.nrows());
            let (rows, norms) = scan.convert(x, start, end);
            let view = View::transposed(&rows, d);
            scan.tiles.push(PackedF32::new(view, d, end - start));
            for n in norms {
                scan.low.push(n * (1.0 - scan.slack));
                scan.high.push(n * (1.0 + scan.slack));
            }
        }
        scan
    }
    /// Rows `start..end` centred and scaled, and their squared norms.
    fn convert(&self, x: &Matrix, start: usize, end: usize) -> (Vec<f32>, Vec<f32>) {
        let mut rows = Vec::with_capacity((end - start) * x.ncols());
        let mut norms = Vec::with_capacity(end - start);
        for i in start..end {
            let mut norm = 0.0;
            for (v, m) in x.row(i).iter().zip(&self.mean) {
                let v = (v - m) * self.scale;
                norm += v * v;
                rows.push(v as f32);
            }
            norms.push(norm as f32);
        }
        (rows, norms)
    }
    /// For each of the rows `start..end` of `q`: the indices of all points that can be among the
    /// `k` nearest. `None` if a query is too far out for single precision.
    fn candidates(&self, q: &Matrix, start: usize, end: usize, k: usize) -> Option<Vec<Vec<u32>>> {
        let (rows, norms) = self.convert(q, start, end);
        if !norms.iter().all(|n| *n <= MAX_QUERY_NORM2) {
            return None;
        }
        let m = end - start;
        let mut found: Vec<Candidates> =
            norms.iter().map(|n| Candidates::new(k, self, *n)).collect();
        let mut dots = vec![0.0f32; m * GEMM_TILE];
        for (t, tile) in self.tiles.iter().enumerate() {
            let base = t * GEMM_TILE;
            let len = (self.low.len() - base).min(GEMM_TILE);
            let dots = &mut dots[..m * len];
            dots.fill(0.0);
            tile.add_product(&rows, dots, m);
            let (low, high) = (&self.low[base..base + len], &self.high[base..base + len]);
            simd::vectorize(|| {
                for (dots, found) in dots.chunks_exact(len).zip(&mut found) {
                    found.scan(base, dots, low, high);
                }
            });
        }
        Some(found.into_iter().map(Candidates::finish).collect())
    }
}

/// Points that can be among the `k` nearest to one query: upper bound, lower bound and index.
struct Candidates {
    k: usize,
    /// Points whose lower bound exceeds this are farther than `k` others.
    limit: f32,
    margin: f32,
    capacity: usize,
    best: Vec<(f32, f32, u32)>,
}

impl Candidates {
    fn new(k: usize, scan: &SingleScan, norm: f32) -> Self {
        let capacity = 2 * k + 64;
        Candidates {
            k,
            limit: f32::INFINITY,
            // the query's share of the errors of two distances, and underflow
            margin: 2.0 * scan.slack * norm + 1e-30,
            capacity,
            best: Vec::with_capacity(capacity),
        }
    }
    #[inline(always)]
    fn scan(&mut self, base: usize, dots: &[f32], low: &[f32], high: &[f32]) {
        const L: usize = 16;
        for (b, ((dots, low), high)) in dots
            .chunks(L)
            .zip(low.chunks(L))
            .zip(high.chunks(L))
            .enumerate()
        {
            let limit = self.limit;
            let any = dots
                .iter()
                .zip(low)
                .fold(false, |any, (g, l)| any | (l - 2.0 * g <= limit));
            if !any {
                continue;
            }
            for (j, ((g, l), h)) in dots.iter().zip(low).zip(high).enumerate() {
                let lower = l - 2.0 * g;
                if lower <= self.limit {
                    self.best
                        .push((h - 2.0 * g, lower, (base + b * L + j) as u32));
                    if self.best.len() >= self.capacity {
                        self.prune();
                    }
                }
            }
        }
    }
    #[inline(never)]
    fn prune(&mut self) {
        if self.best.len() <= self.k {
            return;
        }
        let kth = self
            .best
            .select_nth_unstable_by(self.k - 1, |a, b| a.0.total_cmp(&b.0))
            .1
             .0;
        self.limit = kth + self.margin;
        let limit = self.limit;
        self.best.retain(|b| b.1 <= limit);
        // many points at nearly the same distance: do not prune after every one of them
        self.capacity = self.capacity.max(2 * self.best.len());
    }
    fn finish(mut self) -> Vec<u32> {
        self.prune();
        self.best.into_iter().map(|b| b.2).collect()
    }
}

/// A [`SingleScan`] built on first use.
#[derive(Clone, Default)]
struct ScanCache(std::sync::OnceLock<std::sync::Arc<SingleScan>>);

impl std::fmt::Debug for ScanCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ScanCache")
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
    /// Transposed training data in tiles of [`GEMM_TILE`] rows, plus squared row norms,
    /// for the matrix-multiply search; built on first use (not saved; rebuilt after
    /// loading).
    #[state(skip)]
    gemm_cache: std::sync::OnceLock<(Vec<Matrix>, Vec<f64>)>,
    #[state(skip)]
    scan: ScanCache,
}

impl NearestNeighbors {
    pub fn new(metric: &str) -> Self {
        NearestNeighbors {
            metric: metric.into(),
            p: 2.0,
            data: Matrix::zeros(0, 0),
            kd: None,
            ball: None,
            gemm_cache: std::sync::OnceLock::new(),
            scan: ScanCache::default(),
        }
    }
    pub fn fit(&mut self, x: &Matrix) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let euclid = matches!(self.metric.as_str(), "euclidean" | "l2")
            || (self.metric == "minkowski" && self.p == 2.0);
        // KD-tree for low-dimensional Euclidean data; matrix-multiply brute force for
        // higher-dimensional Euclidean data (trees lose to it there, as in scikit-learn);
        // ball tree for the other true metrics; plain brute force for small sets and
        // non-metrics (cosine)
        self.kd = (euclid && x.ncols() <= 16 && x.nrows() > 64).then(|| KdTree::new(x.clone()));
        self.ball = if !euclid && x.nrows() > 64 && BallTree::supports(&self.metric, self.p) {
            Some(BallTree::new(x.clone(), &self.metric, self.p, 32)?)
        } else {
            None
        };
        self.data = x.clone();
        self.gemm_cache = std::sync::OnceLock::new();
        self.scan = ScanCache::default();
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
        if kk == 0 {
            return Ok(vec![vec![]; q.nrows()]);
        }
        let threads = if q.nrows() * self.data.nrows() > 20_000 {
            default_threads()
        } else {
            1
        };
        let finish = |mut res: Vec<(f64, usize)>| {
            if skip_self {
                if let Some(pos) = res.iter().position(|(d, _)| *d == 0.0) {
                    res.remove(pos);
                } else {
                    res.pop();
                }
            }
            res.truncate(k);
            res
        };
        if self.uses_gemm() {
            let scan = self
                .scan
                .0
                .get_or_init(|| std::sync::Arc::new(SingleScan::new(&self.data)));
            // large chunks: every chunk streams the whole training set once
            let chunk = q.nrows().div_ceil(threads).clamp(32, 256);
            let parts = par_range(q.nrows().div_ceil(chunk), threads, |c| {
                let (start, end) = (c * chunk, ((c + 1) * chunk).min(q.nrows()));
                let found = scan.candidates(q, start, end, kk);
                let all = || (0..self.data.nrows() as u32).collect::<Vec<u32>>();
                let nearest = |r: usize| {
                    let row = q.row(r);
                    let ids = found.as_ref().map_or_else(all, |f| f[r - start].clone());
                    let exact = ids.into_iter().map(|i| {
                        let i = i as usize;
                        (euclidean(row, self.data.row(i)), i)
                    });
                    let mut exact: Vec<(f64, usize)> = exact.collect();
                    let order = |a: &(f64, usize), b: &(f64, usize)| {
                        a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
                    };
                    if kk < exact.len() {
                        exact.select_nth_unstable_by(kk - 1, order);
                        exact.truncate(kk);
                    }
                    exact.sort_by(order);
                    finish(exact)
                };
                (start..end).map(nearest).collect::<Vec<_>>()
            });
            let out = parts.into_iter().flatten().collect();
            return Ok(out);
        }
        Ok(par_range(q.nrows(), threads, |r| {
            let row = q.row(r);
            let res: Vec<(f64, usize)> = if let Some(kd) = &self.kd {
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
            finish(res)
        }))
    }

    /// Euclidean data with more than 16 features and enough rows: distances come from one
    /// matrix product per block of queries.
    fn uses_gemm(&self) -> bool {
        let euclid = matches!(self.metric.as_str(), "euclidean" | "l2")
            || (self.metric == "minkowski" && self.p == 2.0);
        euclid
            && self.kd.is_none()
            && self.ball.is_none()
            && self.data.nrows() > 64
            && self.data.nrows() <= u32::MAX as usize
    }

    /// Tiled matrix-multiply scan. For every query row, `visit(state, i, d2)` sees the
    /// squared distance `d2 = ‖q‖² + ‖x_i‖² − 2 q·x_i` to every training row `i` (in index
    /// order), computed from products of 64-query chunks with 2048-row training tiles, so
    /// the working set stays around a megabyte however large the training set is. Query
    /// chunks run in parallel; `done(query_row, state)` produces each row's result.
    fn gemm_scan<S, R>(
        &self,
        q: &Matrix,
        threads: usize,
        init: impl Fn() -> S + Sync,
        bound: impl Fn(&S) -> f64 + Sync,
        visit: impl Fn(&mut S, usize, f64) + Sync,
        done: impl Fn(&[f64], S) -> R + Sync,
    ) -> Vec<R>
    where
        R: Send,
    {
        // Large query chunks: every chunk streams the whole training set once, so fewer
        // chunks means less memory traffic; still at least one chunk per thread.
        let query_chunk = q.nrows().div_ceil(threads.max(1)).clamp(32, 256);
        let (tiles, xn) = self.gemm_cache.get_or_init(|| {
            let xn = self.data.rows_iter().map(|r| simd::dot(r, r)).collect();
            let tiles = (0..self.data.nrows())
                .step_by(GEMM_TILE)
                .map(|t0| {
                    let idx: Vec<usize> = (t0..(t0 + GEMM_TILE).min(self.data.nrows())).collect();
                    self.data.select_rows(&idx).transpose()
                })
                .collect();
            (tiles, xn)
        });
        let parts = par_range(q.nrows().div_ceil(query_chunk), threads, |c| {
            let idx: Vec<usize> =
                (c * query_chunk..((c + 1) * query_chunk).min(q.nrows())).collect();
            let chunk = q.select_rows(&idx);
            let qn: Vec<f64> = chunk.rows_iter().map(|r| simd::dot(r, r)).collect();
            let mut states: Vec<S> = (0..idx.len()).map(|_| init()).collect();
            for (t, tile) in tiles.iter().enumerate() {
                let g = chunk.matmul_serial(tile).expect("shapes match");
                let base = t * GEMM_TILE;
                for (r, st) in states.iter_mut().enumerate() {
                    // cheap pre-filter on `xn - 2g` against the state's current bound (with
                    // slack for rounding); `visit` still applies its own exact test
                    let limit = |st: &S| {
                        let b = bound(st);
                        b - qn[r] + 1e-9 * (b.abs() + qn[r].abs()) + 1e-300
                    };
                    let mut lim = limit(st);
                    let xs = &xn[base..base + tile.ncols()];
                    for (j, (gv, xv)) in g.row(r).iter().zip(xs).enumerate() {
                        let v = xv - 2.0 * gv;
                        if v <= lim {
                            visit(st, base + j, (qn[r] + v).max(0.0));
                            lim = limit(st);
                        }
                    }
                }
            }
            states
                .into_iter()
                .enumerate()
                .map(|(r, st)| done(chunk.row(r), st))
                .collect::<Vec<R>>()
        });
        parts.into_iter().flatten().collect()
    }
    /// Neighbours within a radius.
    pub fn radius_neighbors(&self, q: &Matrix, radius: f64) -> Vec<Vec<(f64, usize)>> {
        let threads = if q.nrows() * self.data.nrows() > 20_000 {
            default_threads()
        } else {
            1
        };
        if self.uses_gemm() {
            // a small slack so rounding in the matrix-multiply distance never drops a point
            // that is exactly within the radius; candidates are then checked exactly
            let r2 = radius * radius * (1.0 + 1e-9) + 1e-12;
            return self.gemm_scan(
                q,
                threads,
                Vec::new,
                |_: &Vec<usize>| r2,
                |cand: &mut Vec<usize>, i, d| {
                    if d <= r2 {
                        cand.push(i)
                    }
                },
                |row, cand| {
                    let mut v: Vec<(f64, usize)> = cand
                        .into_iter()
                        .map(|i| (euclidean(row, self.data.row(i)), i))
                        .filter(|(d, _)| *d <= radius)
                        .collect();
                    v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    v
                },
            );
        }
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
    fn matmul_search_matches_brute_force_in_high_dimensions() {
        let mut rng = dsml_core::Rng::new(3);
        let x = Matrix::from_fn(700, 24, |_, _| rng.normal());
        let q = Matrix::from_fn(300, 24, |_, _| rng.normal());
        let mut fast = NearestNeighbors::new("euclidean");
        fast.fit(&x).unwrap();
        assert!(fast.uses_gemm());
        for r in 0..q.nrows() {
            let mut all: Vec<(f64, usize)> = (0..x.nrows())
                .map(|i| (euclidean(q.row(r), x.row(i)), i))
                .collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let got = &fast.kneighbors(&q.select_rows(&[r]), 7, false).unwrap()[0];
            assert_eq!(
                got.iter().map(|p| p.1).collect::<Vec<_>>(),
                all[..7].iter().map(|p| p.1).collect::<Vec<_>>()
            );
            let radius = all[10].0;
            let within = &fast.radius_neighbors(&q.select_rows(&[r]), radius)[0];
            assert_eq!(within.len(), all.iter().filter(|p| p.0 <= radius).count());
        }
        // querying the training set with skip_self drops each point itself
        let self_nb = fast.kneighbors(&x, 3, true).unwrap();
        assert!(self_nb
            .iter()
            .enumerate()
            .all(|(i, nb)| nb.len() == 3 && nb.iter().all(|p| p.1 != i)));
        // several chunks of queries give the same answers as one at a time
        let batch = fast.kneighbors(&q, 5, false).unwrap();
        assert_eq!(
            batch[299],
            fast.kneighbors(&q.select_rows(&[299]), 5, false).unwrap()[0]
        );
    }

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
            if metric == "euclidean" {
                assert!(
                    nn.uses_gemm(),
                    "high-dimensional Euclidean uses matrix-multiply search"
                );
            } else {
                assert!(nn.ball.is_some() && nn.kd.is_none(), "{metric}");
            }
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

    /// The scan in single precision must return exactly what computing every distance in double
    /// precision does, also for data chosen to defeat it.
    #[test]
    fn single_precision_scan_never_loses_a_neighbour() {
        let mut rng = dsml_core::Rng::new(9);
        let (n, d) = (3000, 24);
        for case in 0..7 {
            let x = Matrix::from_fn(n, d, |i, j| match case {
                0 => rng.normal(),
                // far from the origin
                1 => 1e9 + rng.normal(),
                // one huge outlier, which costs the others their precision
                2 if i == 7 => 1e8,
                2 => rng.normal(),
                // distances that differ by less than single precision resolves
                3 => f64::from(u8::from(i % d == j)) + 1e-9 * rng.normal(),
                // duplicates
                4 => ((i / 50) * (j + 1) % 13) as f64,
                5 => 1e-200 * rng.normal(),
                _ => 1e150 * rng.normal(),
            });
            let q = Matrix::from_fn(70, d, |i, j| match i % 3 {
                0 => x.get(i * 11, j),
                1 => 0.5 * (x.get(i, j) + x.get(2 * i + 1, j)),
                _ => x.get(i, j) * if i == 5 { 1e9 } else { 1.0 },
            });
            let mut nn = NearestNeighbors::new("euclidean");
            nn.fit(&x).unwrap();
            assert!(nn.uses_gemm());
            for k in [1, 10, 200] {
                let got = nn.kneighbors(&q, k, false).unwrap();
                for (r, got) in got.iter().enumerate() {
                    let mut want: Vec<(f64, usize)> =
                        (0..n).map(|i| (euclidean(q.row(r), x.row(i)), i)).collect();
                    want.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    want.truncate(k);
                    assert_eq!(got, &want, "case {case}, query {r}, k {k}");
                }
            }
        }
    }
}
