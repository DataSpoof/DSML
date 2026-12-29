//! Clustering: KMeans (k-means++ / Hamerly or Lloyd, parallel), MiniBatchKMeans, DBSCAN,
//! HDBSCAN, OPTICS, MeanShift, Agglomerative (ward / complete / average / single),
//! Spectral clustering, Birch, Gaussian mixtures (EM) and Affinity Propagation.

use crate::neighbors::NearestNeighbors;
use dsml_core::matrix::{euclidean, sq_euclidean};
use dsml_core::parallel::{default_threads, par_chunks_mut, par_range};
use dsml_core::simd;
use dsml_core::{Clusterer, DsmlError, Matrix, Result, Rng};

fn check(x: &Matrix) -> Result<()> {
    if x.nrows() == 0 {
        return Err(DsmlError::invalid("clustering needs at least one sample"));
    }
    dsml_core::validation::check_finite(x, "X")
}

fn nearest(c: &Matrix, row: &[f64]) -> (usize, f64) {
    let mut best = (0, f64::INFINITY);
    for k in 0..c.nrows() {
        let d = simd::sq_dist(row, c.row(k));
        if d < best.1 {
            best = (k, d);
        }
    }
    best
}

/// Rows per parallel block in KMeans passes. Blocks are fixed-size and reduced in
/// order, so results do not depend on the thread count.
const KM_BLOCK: usize = 8192;

fn km_parallel(n: usize, k: usize, d: usize) -> bool {
    n * k.max(1) * d.max(1) > 400_000 && default_threads() > 1
}

/// `d2[i] = min(d2[i], ‖x_i − center‖²)`, in parallel blocks for large inputs.
fn lower_d2(x: &Matrix, center: &[f64], d2: &mut [f64], parallel: bool) {
    let upd = |b: usize, chunk: &mut [f64]| {
        for (j, v) in chunk.iter_mut().enumerate() {
            *v = v.min(simd::sq_dist(x.row(b * KM_BLOCK + j), center));
        }
    };
    if parallel && km_parallel(x.nrows(), 1, x.ncols()) {
        par_chunks_mut(d2, KM_BLOCK, upd);
    } else {
        for (b, chunk) in d2.chunks_mut(KM_BLOCK).enumerate() {
            upd(b, chunk);
        }
    }
}

/// Greedy k-means++ seeding (Arthur & Vassilvitskii, 2007, as in scikit-learn):
/// each new centre is the best of `2 + ⌊ln k⌋` candidates drawn ∝ D², the one that
/// lowers the total squared distance most. Far less likely than single-draw
/// k-means++ to put two seeds in one cluster. Distance passes run in parallel blocks.
fn kmeans_pp(x: &Matrix, k: usize, rng: &mut Rng, parallel: bool) -> Matrix {
    let n = x.nrows();
    let mut c = Matrix::zeros(k, x.ncols());
    c.row_mut(0).copy_from_slice(x.row(rng.gen_range(n)));
    let mut d2 = vec![f64::INFINITY; n];
    lower_d2(x, c.row(0), &mut d2, parallel);
    let trials = 2 + (k as f64).ln().floor() as usize;
    let mut cand_d2 = vec![0.0; n];
    let mut best_d2 = vec![0.0; n];
    for i in 1..k {
        let s: f64 = d2.iter().sum();
        let picks = if s > 0.0 {
            rng.weighted_indices(&d2, trials)
        } else {
            (0..trials).map(|_| rng.gen_range(n)).collect()
        };
        let mut best = (f64::INFINITY, picks[0]);
        for &p in &picks {
            cand_d2.copy_from_slice(&d2);
            lower_d2(x, x.row(p), &mut cand_d2, parallel);
            let pot: f64 = cand_d2.iter().sum();
            if pot < best.0 {
                best = (pot, p);
                std::mem::swap(&mut best_d2, &mut cand_d2);
            }
        }
        c.row_mut(i).copy_from_slice(x.row(best.1));
        std::mem::swap(&mut d2, &mut best_d2);
    }
    c
}

/// Per-point state of Hamerly's algorithm: an upper bound on the distance to the
/// assigned centre, a lower bound on the distance to every other centre, and the label.
#[derive(Clone, Copy)]
struct KmPoint {
    upper: f64,
    lower: f64,
    label: usize,
}

/// Distances from `row` to its nearest and second-nearest centre (not squared).
fn two_nearest(c: &Matrix, row: &[f64]) -> (usize, f64, f64) {
    let (mut a, mut d1, mut d2) = (0, f64::INFINITY, f64::INFINITY);
    for k in 0..c.nrows() {
        let d = simd::sq_dist(row, c.row(k));
        if d < d1 {
            d2 = d1;
            d1 = d;
            a = k;
        } else if d < d2 {
            d2 = d;
        }
    }
    (a, d1.sqrt(), d2.sqrt())
}

/// One run of exact k-means from `c`: Lloyd's algorithm, or Hamerly's, which keeps a
/// pair of distance bounds per point and skips points whose assignment provably
/// cannot change (most of them after the first few iterations). Both produce the
/// same clustering, whatever the number of threads. Returns (centres, iterations).
fn kmeans_run(
    x: &Matrix,
    mut c: Matrix,
    max_iter: usize,
    tol: f64,
    hamerly: bool,
    threads: usize,
) -> (Matrix, usize) {
    let (n, d, k) = (x.nrows(), x.ncols(), c.nrows());
    let par = threads > 1;
    let for_blocks = |pts: &mut [KmPoint], f: &(dyn Fn(usize, &mut KmPoint) + Sync)| {
        let body = |b: usize, chunk: &mut [KmPoint]| {
            for (j, p) in chunk.iter_mut().enumerate() {
                f(b * KM_BLOCK + j, p);
            }
        };
        if par {
            par_chunks_mut(pts, KM_BLOCK, body);
        } else {
            for (b, chunk) in pts.chunks_mut(KM_BLOCK).enumerate() {
                body(b, chunk);
            }
        }
    };
    let mut pts = vec![
        KmPoint {
            upper: 0.0,
            lower: 0.0,
            label: 0
        };
        n
    ];
    {
        let c0 = &c;
        for_blocks(&mut pts, &|i, p| {
            let (a, d1, d2) = two_nearest(c0, x.row(i));
            *p = KmPoint {
                upper: d1,
                lower: d2,
                label: a,
            };
        });
    }
    let mut it = 0;
    while it < max_iter {
        it += 1;
        // centre update: per-block sums reduced in block order
        let n_blocks = n.div_ceil(KM_BLOCK);
        let pts_ref = &pts;
        let parts = par_range(n_blocks, threads, |b| {
            let mut sums = vec![0.0; k * d];
            let mut cnt = vec![0usize; k];
            for i in b * KM_BLOCK..((b + 1) * KM_BLOCK).min(n) {
                let a = pts_ref[i].label;
                cnt[a] += 1;
                for (s, v) in sums[a * d..(a + 1) * d].iter_mut().zip(x.row(i)) {
                    *s += v;
                }
            }
            (sums, cnt)
        });
        let mut sums = vec![0.0; k * d];
        let mut cnt = vec![0usize; k];
        for (s, ct) in parts {
            for (a, b) in sums.iter_mut().zip(&s) {
                *a += b;
            }
            for (a, b) in cnt.iter_mut().zip(&ct) {
                *a += b;
            }
        }
        let mut nc = Matrix::zeros(k, d);
        for j in 0..k {
            if cnt[j] > 0 {
                for (v, s) in nc.row_mut(j).iter_mut().zip(&sums[j * d..(j + 1) * d]) {
                    *v = s / cnt[j] as f64;
                }
            } else {
                // empty cluster: re-seed at the point farthest from its centre
                let far = (0..n)
                    .max_by(|&a, &b| pts[a].upper.total_cmp(&pts[b].upper))
                    .expect("non-empty");
                nc.row_mut(j).copy_from_slice(x.row(far));
            }
        }
        let moved: Vec<f64> = (0..k)
            .map(|j| simd::sq_dist(c.row(j), nc.row(j)).sqrt())
            .collect();
        c = nc;
        if moved.iter().map(|m| m * m).sum::<f64>() <= tol {
            break;
        }
        // half the distance from each centre to its nearest other centre
        let half_gap: Vec<f64> = (0..k)
            .map(|j| {
                (0..k)
                    .filter(|&o| o != j)
                    .map(|o| simd::sq_dist(c.row(j), c.row(o)))
                    .fold(f64::INFINITY, f64::min)
                    .sqrt()
                    * 0.5
            })
            .collect();
        let (mut m1, mut m2, mut r) = (0.0, 0.0, 0);
        for (j, &m) in moved.iter().enumerate() {
            if m > m1 {
                m2 = m1;
                m1 = m;
                r = j;
            } else if m > m2 {
                m2 = m;
            }
        }
        let cr = &c;
        let (moved, half_gap) = (&moved, &half_gap);
        for_blocks(&mut pts, &|i, p| {
            let row = x.row(i);
            if hamerly {
                p.upper += moved[p.label];
                p.lower -= if p.label == r { m2 } else { m1 };
                let bound = half_gap[p.label].max(p.lower);
                if p.upper <= bound {
                    return;
                }
                p.upper = simd::sq_dist(row, cr.row(p.label)).sqrt();
                if p.upper <= bound {
                    return;
                }
            }
            let (a, d1, d2) = two_nearest(cr, row);
            *p = KmPoint {
                upper: d1,
                lower: d2,
                label: a,
            };
        });
    }
    (c, it)
}

// ================================================================ KMeans
/// K-means clustering.
///
/// Lloyd's algorithm in single precision: distances of blocks of points to all centres come from
/// matrix products.
struct SingleKMeans {
    mean: Vec<f64>,
    /// Centred data.
    x: Vec<f32>,
    d: usize,
}

impl SingleKMeans {
    const BLOCK: usize = 512;

    fn new(x: &Matrix) -> Self {
        let (mean, d) = (x.col_means(), x.ncols());
        let mut data = vec![0.0f32; x.nrows() * d];
        par_chunks_mut(&mut data, KM_BLOCK * d, |b, out| {
            for (i, out) in (b * KM_BLOCK..).zip(out.chunks_exact_mut(d)) {
                for ((o, v), m) in out.iter_mut().zip(x.row(i)).zip(&mean) {
                    *o = (v - m) as f32;
                }
            }
        });
        SingleKMeans { mean, x: data, d }
    }

    fn run(&self, mut c: Matrix, max_iter: usize, tol: f64, threads: usize) -> (Matrix, usize) {
        use dsml_core::matrix::{PackedF32, View};
        let (d, k) = (self.d, c.nrows());
        let n = self.x.len() / d;
        for j in 0..k {
            c.row_mut(j)
                .iter_mut()
                .zip(&self.mean)
                .for_each(|(v, m)| *v -= m);
        }
        type Centres = std::sync::Arc<(PackedF32, Vec<f32>)>;
        // sums and counts of the points of every cluster, and the point farthest from its centre
        let work = |(centres, block): (Centres, usize)| {
            let (packed, norms) = &*centres;
            let mut sums = vec![0.0f64; k * d];
            let mut counts = vec![0usize; k];
            let mut far = (f32::NEG_INFINITY, 0);
            let mut dots = vec![0.0f32; Self::BLOCK * k];
            let rows = block * KM_BLOCK..((block + 1) * KM_BLOCK).min(n);
            for start in rows.clone().step_by(Self::BLOCK) {
                let m = Self::BLOCK.min(rows.end - start);
                let x = &self.x[start * d..(start + m) * d];
                let dots = &mut dots[..m * k];
                dots.fill(0.0);
                packed.add_product(x, dots, m);
                simd::vectorize(|| {
                    for (i, (x, dots)) in x.chunks_exact(d).zip(dots.chunks_exact(k)).enumerate() {
                        let mut best = (f32::INFINITY, 0);
                        for (j, (g, norm)) in dots.iter().zip(norms).enumerate() {
                            let v = norm - 2.0 * g;
                            if v < best.0 {
                                best = (v, j);
                            }
                        }
                        let j = best.1;
                        counts[j] += 1;
                        for (s, v) in sums[j * d..(j + 1) * d].iter_mut().zip(x) {
                            *s += *v as f64;
                        }
                        let d2 = best.0 + x.iter().map(|v| v * v).sum::<f32>();
                        if d2 > far.0 {
                            far = (d2, start + i);
                        }
                    }
                });
            }
            (sums, counts, far)
        };
        let mut iterations = 0;
        dsml_core::parallel::scoped_pool(threads, work, |pool| {
            while iterations < max_iter {
                iterations += 1;
                let single: Vec<f32> = c.as_slice().iter().map(|v| *v as f32).collect();
                let norms = c.rows_iter().map(|r| simd::dot(r, r) as f32).collect();
                let packed = PackedF32::new(View::transposed(&single, d), d, k);
                let centres = std::sync::Arc::new((packed, norms));
                let blocks = 0..n.div_ceil(KM_BLOCK);
                let parts = pool.run(blocks.map(|b| (centres.clone(), b)).collect());
                let mut sums = vec![0.0; k * d];
                let mut counts = vec![0usize; k];
                let mut far = (f32::NEG_INFINITY, 0);
                for (s, ct, f) in parts {
                    sums.iter_mut().zip(&s).for_each(|(a, b)| *a += b);
                    counts.iter_mut().zip(&ct).for_each(|(a, b)| *a += b);
                    if f.0 > far.0 {
                        far = f;
                    }
                }
                let mut moved = 0.0;
                for j in 0..k {
                    let new: Vec<f64> = if counts[j] > 0 {
                        let sum = &sums[j * d..(j + 1) * d];
                        sum.iter().map(|s| s / counts[j] as f64).collect()
                    } else {
                        // empty cluster: re-seed at the point farthest from its centre
                        let at = far.1 * d;
                        self.x[at..at + d].iter().map(|v| *v as f64).collect()
                    };
                    moved += simd::sq_dist(c.row(j), &new);
                    c.row_mut(j).copy_from_slice(&new);
                }
                if moved <= tol {
                    break;
                }
            }
        });
        for j in 0..k {
            c.row_mut(j)
                .iter_mut()
                .zip(&self.mean)
                .for_each(|(v, m)| *v += m);
        }
        (c, iterations)
    }
}

/// Exact k-means with k-means++ seeding. `algorithm` selects the solver: `"lloyd"`
/// (full distance scan each iteration) or `"hamerly"` (the default for `"auto"`;
/// `"elkan"` is accepted as an alias), which gives the same clustering while
/// skipping most distance computations once the centres settle. Distance passes and
/// centre updates run in parallel blocks.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct KMeans {
    pub n_clusters: usize,
    pub n_init: usize,
    pub max_iter: usize,
    pub tol: f64,
    pub random_state: Option<u64>,
    /// `"auto"` (= `"hamerly"`), `"hamerly"`, `"elkan"` (alias of `"hamerly"`) or `"lloyd"`.
    #[state(default)]
    pub algorithm: String,
    /// Compute the iterations in single precision (off by default). Points almost equally close
    /// to two centres may then go to the other one, so the result can differ slightly; the inertia
    /// is still computed in double precision. `algorithm` is ignored.
    #[state(default)]
    pub single_precision: bool,
    pub cluster_centers_: Matrix,
    pub inertia_: f64,
    pub n_iter_: usize,
}
impl KMeans {
    pub fn new(n_clusters: usize) -> Self {
        KMeans {
            n_clusters,
            n_init: 10,
            max_iter: 300,
            tol: 1e-4,
            random_state: Some(0),
            algorithm: "auto".into(),
            single_precision: false,
            cluster_centers_: Matrix::zeros(0, 0),
            inertia_: 0.0,
            n_iter_: 0,
        }
    }
    pub fn fit(&mut self, x: &Matrix) -> Result<()> {
        check(x)?;
        if self.n_clusters == 0 || self.n_clusters > x.nrows() {
            return Err(DsmlError::param(
                "n_clusters",
                format!("must be in [1, n_samples={}]", x.nrows()),
            ));
        }
        let hamerly = match self.algorithm.as_str() {
            "" | "auto" | "hamerly" | "elkan" => true,
            "lloyd" => false,
            other => {
                return Err(DsmlError::param(
                    "algorithm",
                    format!("unknown '{other}' (auto, hamerly, elkan, lloyd)"),
                ))
            }
        };
        // tolerance relative to the mean feature variance (as scikit-learn)
        let tol = self.tol * x.col_stds().iter().map(|s| s * s).sum::<f64>() / x.ncols() as f64;
        let base = Rng::from_option(self.random_state);
        let threads = if km_parallel(x.nrows(), self.n_clusters, x.ncols()) {
            default_threads()
        } else {
            1
        };
        let single = self.single_precision.then(|| SingleKMeans::new(x));
        let runs = self.n_init.max(1);
        // With too few row blocks to occupy every thread, the restarts run side by side, each on
        // one thread. They are independent, so the result is the same either way.
        let side_by_side = threads > 1 && runs > 1 && x.nrows().div_ceil(KM_BLOCK) < threads;
        let (outer, threads) = if side_by_side {
            (threads, 1)
        } else {
            (1, threads)
        };
        let results = par_range(runs, outer, |run| {
            let mut rng = base.fork(run as u64);
            let c0 = kmeans_pp(x, self.n_clusters, &mut rng, !side_by_side);
            let (c, it) = match &single {
                Some(single) => single.run(c0, self.max_iter, tol, threads),
                None => kmeans_run(x, c0, self.max_iter, tol, hamerly, threads),
            };
            let cr = &c;
            let inertia: f64 = par_range(x.nrows().div_ceil(KM_BLOCK), threads, |b| {
                (b * KM_BLOCK..((b + 1) * KM_BLOCK).min(x.nrows()))
                    .map(|i| nearest(cr, x.row(i)).1)
                    .sum::<f64>()
            })
            .into_iter()
            .sum();
            (c, inertia, it)
        });
        // the first of the runs with the lowest inertia
        let (c, i, it) = results
            .into_iter()
            .reduce(|best, r| if r.1 < best.1 { r } else { best })
            .expect("n_init >= 1");
        self.cluster_centers_ = c;
        self.inertia_ = i;
        self.n_iter_ = it;
        Ok(())
    }
    /// Distances to every centre (the `transform` of sklearn).
    pub fn transform(&self, x: &Matrix) -> Matrix {
        Matrix::from_fn(x.nrows(), self.cluster_centers_.nrows(), |r, k| {
            euclidean(x.row(r), self.cluster_centers_.row(k))
        })
    }
}
impl Clusterer for KMeans {
    dsml_core::state_methods!();
    fn name(&self) -> &'static str {
        "KMeans"
    }
    fn fit_predict(&mut self, x: &Matrix) -> Result<Vec<i64>> {
        self.fit(x)?;
        self.predict(x)
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<i64>> {
        if self.cluster_centers_.nrows() == 0 {
            return Err(DsmlError::not_fitted("KMeans"));
        }
        if x.ncols() != self.cluster_centers_.ncols() {
            return Err(DsmlError::shape(
                "KMeans.predict",
                self.cluster_centers_.ncols(),
                x.ncols(),
            ));
        }
        Ok(x.rows_iter()
            .map(|r| nearest(&self.cluster_centers_, r).0 as i64)
            .collect())
    }
}

/// Mini-batch K-means (scales to large / streaming data; supports `partial_fit`).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct MiniBatchKMeans {
    pub n_clusters: usize,
    pub batch_size: usize,
    pub max_iter: usize,
    pub random_state: Option<u64>,
    pub cluster_centers_: Matrix,
    counts: Vec<f64>,
    rng: Rng,
}
impl MiniBatchKMeans {
    pub fn new(n_clusters: usize) -> Self {
        MiniBatchKMeans {
            n_clusters,
            batch_size: 1024,
            max_iter: 100,
            random_state: Some(0),
            cluster_centers_: Matrix::zeros(0, 0),
            counts: vec![],
            rng: Rng::new(0),
        }
    }
    pub fn partial_fit(&mut self, batch: &Matrix) -> Result<()> {
        check(batch)?;
        if self.cluster_centers_.nrows() == 0 {
            self.rng = Rng::from_option(self.random_state);
            if batch.nrows() < self.n_clusters {
                return Err(DsmlError::invalid(
                    "first batch must contain at least n_clusters samples",
                ));
            }
            self.cluster_centers_ = kmeans_pp(batch, self.n_clusters, &mut self.rng, true);
            self.counts = vec![0.0; self.n_clusters];
        }
        for r in batch.rows_iter() {
            let (k, _) = nearest(&self.cluster_centers_, r);
            self.counts[k] += 1.0;
            let eta = 1.0 / self.counts[k];
            for (c, v) in self.cluster_centers_.row_mut(k).iter_mut().zip(r) {
                *c += eta * (v - *c);
            }
        }
        Ok(())
    }
    pub fn fit(&mut self, x: &Matrix) -> Result<()> {
        self.cluster_centers_ = Matrix::zeros(0, 0);
        let mut rng = Rng::from_option(self.random_state);
        for _ in 0..self.max_iter {
            let idx = rng.sample_without_replacement(x.nrows(), self.batch_size.min(x.nrows()));
            self.partial_fit(&x.select_rows(&idx))?;
        }
        Ok(())
    }
}
impl Clusterer for MiniBatchKMeans {
    dsml_core::state_methods!();
    fn name(&self) -> &'static str {
        "MiniBatchKMeans"
    }
    fn fit_predict(&mut self, x: &Matrix) -> Result<Vec<i64>> {
        self.fit(x)?;
        self.predict(x)
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<i64>> {
        if self.cluster_centers_.nrows() == 0 {
            return Err(DsmlError::not_fitted("MiniBatchKMeans"));
        }
        Ok(x.rows_iter()
            .map(|r| nearest(&self.cluster_centers_, r).0 as i64)
            .collect())
    }
}

// ================================================================ DBSCAN
/// Density-based clustering; label −1 = noise.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Dbscan {
    pub eps: f64,
    pub min_samples: usize,
    pub metric: String,
    pub core_sample_indices_: Vec<usize>,
}
impl Dbscan {
    pub fn new(eps: f64, min_samples: usize) -> Self {
        Dbscan {
            eps,
            min_samples,
            metric: "euclidean".into(),
            core_sample_indices_: vec![],
        }
    }
}
impl Clusterer for Dbscan {
    dsml_core::state_methods!();
    fn name(&self) -> &'static str {
        "DBSCAN"
    }
    fn fit_predict(&mut self, x: &Matrix) -> Result<Vec<i64>> {
        check(x)?;
        let mut nn = NearestNeighbors::new(&self.metric);
        nn.fit(x)?;
        let neigh: Vec<Vec<usize>> = nn
            .radius_neighbors(x, self.eps)
            .into_iter()
            .map(|v| v.into_iter().map(|p| p.1).collect())
            .collect();
        let core: Vec<bool> = neigh.iter().map(|v| v.len() >= self.min_samples).collect();
        let n = x.nrows();
        let mut labels = vec![-1i64; n];
        let mut cid = 0i64;
        for i in 0..n {
            if labels[i] != -1 || !core[i] {
                continue;
            }
            labels[i] = cid;
            let mut stack = vec![i];
            while let Some(p) = stack.pop() {
                if !core[p] {
                    continue;
                }
                for &q in &neigh[p] {
                    if labels[q] == -1 {
                        labels[q] = cid;
                        stack.push(q);
                    }
                }
            }
            cid += 1;
        }
        self.core_sample_indices_ = (0..n).filter(|&i| core[i]).collect();
        Ok(labels)
    }
}

// ================================================================ OPTICS
/// OPTICS ordering with DBSCAN-style cluster extraction at `eps_extract`
/// (or automatic xi-free extraction using the median reachability when None).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Optics {
    pub min_samples: usize,
    pub max_eps: f64,
    pub eps_extract: Option<f64>,
    pub reachability_: Vec<f64>,
    pub ordering_: Vec<usize>,
    pub core_distances_: Vec<f64>,
}
impl Optics {
    pub fn new(min_samples: usize) -> Self {
        Optics {
            min_samples,
            max_eps: f64::INFINITY,
            eps_extract: None,
            reachability_: vec![],
            ordering_: vec![],
            core_distances_: vec![],
        }
    }
}
impl Clusterer for Optics {
    dsml_core::state_methods!();
    fn name(&self) -> &'static str {
        "OPTICS"
    }
    fn fit_predict(&mut self, x: &Matrix) -> Result<Vec<i64>> {
        check(x)?;
        let n = x.nrows();
        let mut nn = NearestNeighbors::new("euclidean");
        nn.fit(x)?;
        let k = self.min_samples.clamp(1, n);
        let core: Vec<f64> = nn
            .kneighbors(x, k, false)?
            .iter()
            .map(|v| v.last().map(|p| p.0).unwrap_or(0.0))
            .map(|d| if d <= self.max_eps { d } else { f64::INFINITY })
            .collect();
        let mut reach = vec![f64::INFINITY; n];
        let mut done = vec![false; n];
        let mut order = Vec::with_capacity(n);
        for start in 0..n {
            if done[start] {
                continue;
            }
            // seeds as a simple priority list (O(n²) overall, fine for moderate n)
            let mut seeds: Vec<usize> = vec![start];
            while !seeds.is_empty() {
                let (pos, _) = seeds
                    .iter()
                    .enumerate()
                    .min_by(|a, b| reach[*a.1].partial_cmp(&reach[*b.1]).expect("comparable"))
                    .expect("non-empty");
                let p = seeds.swap_remove(pos);
                if done[p] {
                    continue;
                }
                done[p] = true;
                order.push(p);
                if core[p].is_infinite() {
                    continue;
                }
                for q in 0..n {
                    if done[q] {
                        continue;
                    }
                    let d = euclidean(x.row(p), x.row(q));
                    if d > self.max_eps {
                        continue;
                    }
                    let nr = core[p].max(d);
                    if nr < reach[q] {
                        reach[q] = nr;
                        if !seeds.contains(&q) {
                            seeds.push(q);
                        }
                    }
                }
            }
        }
        let eps = self.eps_extract.unwrap_or_else(|| {
            let mut finite: Vec<f64> = reach.iter().cloned().filter(|v| v.is_finite()).collect();
            if finite.is_empty() {
                0.0
            } else {
                finite.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
                finite[(finite.len() * 9 / 10).min(finite.len() - 1)]
            }
        });
        let mut labels = vec![-1i64; n];
        let mut cid = -1i64;
        for &p in &order {
            if reach[p] > eps {
                if core[p] <= eps {
                    cid += 1;
                    labels[p] = cid;
                }
            } else if cid >= 0 {
                labels[p] = cid;
            }
        }
        self.reachability_ = reach;
        self.ordering_ = order;
        self.core_distances_ = core;
        Ok(labels)
    }
}

// ================================================================ HDBSCAN
/// Hierarchical DBSCAN: mutual-reachability MST → condensed tree → excess-of-mass
/// cluster selection. Label −1 = noise.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Hdbscan {
    pub min_cluster_size: usize,
    pub min_samples: Option<usize>,
    pub probabilities_: Vec<f64>,
}
impl Hdbscan {
    pub fn new(min_cluster_size: usize) -> Self {
        Hdbscan {
            min_cluster_size,
            min_samples: None,
            probabilities_: vec![],
        }
    }
}
impl Clusterer for Hdbscan {
    dsml_core::state_methods!();
    fn name(&self) -> &'static str {
        "HDBSCAN"
    }
    fn fit_predict(&mut self, x: &Matrix) -> Result<Vec<i64>> {
        check(x)?;
        let n = x.nrows();
        let mcs = self.min_cluster_size.max(2);
        if n < mcs {
            self.probabilities_ = vec![0.0; n];
            return Ok(vec![-1; n]);
        }
        let ms = self.min_samples.unwrap_or(mcs).clamp(1, n);
        let mut nn = NearestNeighbors::new("euclidean");
        nn.fit(x)?;
        let core: Vec<f64> = nn
            .kneighbors(x, ms, false)?
            .iter()
            .map(|v| v.last().map(|p| p.0).unwrap_or(0.0))
            .collect();
        let mreach = |a: usize, b: usize| core[a].max(core[b]).max(euclidean(x.row(a), x.row(b)));
        // Prim's MST on the dense mutual-reachability graph
        let mut in_tree = vec![false; n];
        let mut dist = vec![f64::INFINITY; n];
        let mut parent = vec![0usize; n];
        let mut edges: Vec<(f64, usize, usize)> = Vec::with_capacity(n - 1);
        let mut cur = 0;
        in_tree[0] = true;
        for _ in 1..n {
            for j in 0..n {
                if !in_tree[j] {
                    let d = mreach(cur, j);
                    if d < dist[j] {
                        dist[j] = d;
                        parent[j] = cur;
                    }
                }
            }
            let (nxt, _) = (0..n)
                .filter(|&j| !in_tree[j])
                .map(|j| (j, dist[j]))
                .min_by(|a, b| a.1.partial_cmp(&b.1).expect("finite"))
                .expect("remaining");
            in_tree[nxt] = true;
            edges.push((dist[nxt], parent[nxt], nxt));
            cur = nxt;
        }
        edges.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite"));
        // single-linkage dendrogram via union-find: nodes n.. are merges
        let mut uf: Vec<usize> = (0..2 * n).collect();
        fn find(uf: &mut [usize], mut i: usize) -> usize {
            while uf[i] != i {
                uf[i] = uf[uf[i]];
                i = uf[i];
            }
            i
        }
        let mut children: Vec<(usize, usize, f64)> = Vec::with_capacity(n - 1); // for node n+i
        let mut size = vec![1usize; 2 * n];
        for (i, (d, a, b)) in edges.iter().enumerate() {
            let (ra, rb) = (find(&mut uf, *a), find(&mut uf, *b));
            let node = n + i;
            uf[ra] = node;
            uf[rb] = node;
            size[node] = size[ra] + size[rb];
            children.push((ra, rb, *d));
        }
        let root = 2 * n - 2;
        // condensed tree: walk top-down; lambda = 1/distance
        #[derive(Clone, dsml_derive::State)]
        #[allow(dead_code)]
        struct Cl {
            parent: Option<usize>,
            birth: f64,
            stability: f64,
            children: Vec<usize>,
            points: Vec<(usize, f64)>,
        }
        let mut clusters: Vec<Cl> = vec![Cl {
            parent: None,
            birth: 0.0,
            stability: 0.0,
            children: vec![],
            points: vec![],
        }];
        let leaves_of = |node: usize, children: &[(usize, usize, f64)]| -> Vec<usize> {
            let mut out = vec![];
            let mut st = vec![node];
            while let Some(v) = st.pop() {
                if v < n {
                    out.push(v)
                } else {
                    let (a, b, _) = children[v - n];
                    st.push(a);
                    st.push(b)
                }
            }
            out
        };
        let mut stack: Vec<(usize, usize)> = vec![(root, 0)]; // (dendrogram node, cluster id)
        while let Some((node, cid)) = stack.pop() {
            if node < n {
                clusters[cid].points.push((node, f64::INFINITY));
                continue;
            }
            let (a, b, d) = children[node - n];
            let lambda = if d > 0.0 { 1.0 / d } else { f64::INFINITY };
            let (sa, sb) = (size[a], size[b]);
            match (sa >= mcs, sb >= mcs) {
                (true, true) => {
                    for child in [a, b] {
                        let id = clusters.len();
                        clusters.push(Cl {
                            parent: Some(cid),
                            birth: lambda,
                            stability: 0.0,
                            children: vec![],
                            points: vec![],
                        });
                        clusters[cid].children.push(id);
                        stack.push((child, id));
                    }
                }
                (true, false) | (false, true) => {
                    let (big, small) = if sa >= mcs { (a, b) } else { (b, a) };
                    for p in leaves_of(small, &children) {
                        clusters[cid].points.push((p, lambda));
                    }
                    stack.push((big, cid));
                }
                (false, false) => {
                    for p in leaves_of(node, &children) {
                        clusters[cid].points.push((p, lambda));
                    }
                }
            }
        }
        // stability = Σ (λ_p − λ_birth) for points; children births also count
        for c in 0..clusters.len() {
            let birth = clusters[c].birth;
            let mut s: f64 = clusters[c]
                .points
                .iter()
                .map(|(_, l)| (l.min(1e12) - birth).max(0.0))
                .sum();
            for &ch in &clusters[c].children.clone() {
                s +=
                    size_of(&clusters, ch) as f64 * (clusters[ch].birth.min(1e12) - birth).max(0.0);
            }
            clusters[c].stability = s;
        }
        fn size_of<C: HasPoints>(cl: &[C], c: usize) -> usize {
            cl[c].n_points() + cl[c].kids().iter().map(|&k| size_of(cl, k)).sum::<usize>()
        }
        trait HasPoints {
            fn n_points(&self) -> usize;
            fn kids(&self) -> &[usize];
        }
        impl HasPoints for Cl {
            fn n_points(&self) -> usize {
                self.points.len()
            }
            fn kids(&self) -> &[usize] {
                &self.children
            }
        }
        // EOM selection bottom-up (root excluded unless it is the only cluster)
        let m = clusters.len();
        let mut selected = vec![false; m];
        let mut best_stab = vec![0.0; m];
        for c in (0..m).rev() {
            let child_sum: f64 = clusters[c].children.iter().map(|&k| best_stab[k]).sum();
            if clusters[c].children.is_empty() || clusters[c].stability >= child_sum {
                best_stab[c] = clusters[c].stability;
                selected[c] = true;
                let mut st = clusters[c].children.clone();
                while let Some(k) = st.pop() {
                    selected[k] = false;
                    st.extend(clusters[k].children.iter().cloned());
                }
            } else {
                best_stab[c] = child_sum;
            }
        }
        if m > 1 {
            selected[0] = false;
            if !selected.iter().any(|s| *s) {
                for &k in &clusters[0].children {
                    selected[k] = true;
                }
            }
        }
        let mut labels = vec![-1i64; n];
        let mut probs = vec![0.0; n];
        let mut next = 0i64;
        for c in 0..m {
            if !selected[c] {
                continue;
            }
            let mut members: Vec<(usize, f64)> = Vec::new();
            let mut st = vec![c];
            while let Some(k) = st.pop() {
                members.extend(clusters[k].points.iter().cloned());
                st.extend(clusters[k].children.iter().cloned());
            }
            let maxl = members.iter().map(|p| p.1.min(1e12)).fold(0.0, f64::max);
            for (p, l) in members {
                labels[p] = next;
                probs[p] = if maxl > 0.0 {
                    (l.min(1e12) / maxl).min(1.0)
                } else {
                    1.0
                };
            }
            next += 1;
        }
        self.probabilities_ = probs;
        Ok(labels)
    }
}

// ================================================================ MeanShift
/// Mean shift with a flat kernel; bandwidth estimated from the 30% neighbour quantile.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct MeanShift {
    pub bandwidth: Option<f64>,
    pub max_iter: usize,
    pub cluster_centers_: Matrix,
}
impl Default for MeanShift {
    fn default() -> Self {
        MeanShift {
            bandwidth: None,
            max_iter: 300,
            cluster_centers_: Matrix::zeros(0, 0),
        }
    }
}
/// Bandwidth estimate (mean distance to the quantile·n-th neighbour).
pub fn estimate_bandwidth(x: &Matrix, quantile: f64) -> Result<f64> {
    let mut nn = NearestNeighbors::new("euclidean");
    nn.fit(x)?;
    let k = ((x.nrows() as f64 * quantile) as usize).clamp(1, x.nrows());
    let d = nn.kneighbors(x, k, false)?;
    Ok(d.iter()
        .map(|v| v.last().map(|p| p.0).unwrap_or(0.0))
        .sum::<f64>()
        / x.nrows() as f64)
}
impl Clusterer for MeanShift {
    dsml_core::state_methods!();
    fn name(&self) -> &'static str {
        "MeanShift"
    }
    fn fit_predict(&mut self, x: &Matrix) -> Result<Vec<i64>> {
        check(x)?;
        let bw = match self.bandwidth {
            Some(b) => b,
            None => estimate_bandwidth(x, 0.3)?.max(1e-12),
        };
        let mut nn = NearestNeighbors::new("euclidean");
        nn.fit(x)?;
        let threads = default_threads();
        let modes: Vec<(Vec<f64>, usize)> = par_range(x.nrows(), threads, |i| {
            let mut c = x.row(i).to_vec();
            let mut cnt = 0;
            for _ in 0..self.max_iter {
                let nb = nn.radius_neighbors(&Matrix::row_vector(&c), bw).remove(0);
                if nb.is_empty() {
                    break;
                }
                cnt = nb.len();
                let mut m = vec![0.0; c.len()];
                for (_, j) in &nb {
                    for (a, b) in m.iter_mut().zip(x.row(*j)) {
                        *a += b;
                    }
                }
                m.iter_mut().for_each(|v| *v /= nb.len() as f64);
                let shift = euclidean(&m, &c);
                c = m;
                if shift < 1e-3 * bw {
                    break;
                }
            }
            (c, cnt)
        });
        let mut sorted = modes;
        sorted.sort_by_key(|e| std::cmp::Reverse(e.1));
        let mut centers: Vec<Vec<f64>> = Vec::new();
        for (m, _) in sorted {
            if !centers.iter().any(|c| euclidean(c, &m) < bw) {
                centers.push(m);
            }
        }
        self.cluster_centers_ = Matrix::from_rows(centers)?;
        Ok(x.rows_iter()
            .map(|r| nearest(&self.cluster_centers_, r).0 as i64)
            .collect())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<i64>> {
        if self.cluster_centers_.nrows() == 0 {
            return Err(DsmlError::not_fitted("MeanShift"));
        }
        Ok(x.rows_iter()
            .map(|r| nearest(&self.cluster_centers_, r).0 as i64)
            .collect())
    }
}

// ================================================================ Agglomerative
/// Hierarchical agglomerative clustering via the Lance–Williams update.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct AgglomerativeClustering {
    pub n_clusters: Option<usize>,
    pub distance_threshold: Option<f64>,
    pub linkage: String,
    /// (cluster a, cluster b, distance, size) merges — SciPy-style linkage matrix.
    pub children_: Vec<(usize, usize, f64, usize)>,
}
impl AgglomerativeClustering {
    pub fn new(n_clusters: usize, linkage: &str) -> Self {
        AgglomerativeClustering {
            n_clusters: Some(n_clusters),
            distance_threshold: None,
            linkage: linkage.into(),
            children_: vec![],
        }
    }
}
impl Clusterer for AgglomerativeClustering {
    dsml_core::state_methods!();
    fn name(&self) -> &'static str {
        "AgglomerativeClustering"
    }
    /// Nearest-neighbour-chain algorithm: O(n²) time and n(n−1)/2 distances of memory.
    /// Every supported linkage (ward, complete, average, single) is reducible, so the
    /// chain finds exactly the merges of the greedy closest-pair algorithm; they are
    /// sorted by distance afterwards, as SciPy does.
    fn fit_predict(&mut self, x: &Matrix) -> Result<Vec<i64>> {
        check(x)?;
        let n = x.nrows();
        if n > 30_000 {
            return Err(DsmlError::resource("AgglomerativeClustering stores n(n-1)/2 distances; n > 30000 — use Birch or MiniBatchKMeans"));
        }
        let linkage = match self.linkage.as_str() {
            l @ ("ward" | "complete" | "average" | "single") => l,
            other => {
                return Err(DsmlError::invalid(format!(
                    "unknown linkage '{other}' (use ward, complete, average or single)"
                )))
            }
        };
        let ward = linkage == "ward";
        let d = condensed_distances(x, ward)?;
        let at = |i: usize, j: usize| -> usize {
            let (i, j) = if i < j { (i, j) } else { (j, i) };
            i * n - i * (i + 1) / 2 + (j - i - 1)
        };
        let mut d = d;
        let mut active = vec![true; n];
        let mut size = vec![1usize; n];
        // (kept slot, removed slot, linkage distance); a slot's index is always the
        // smallest point index of the cluster it holds
        let mut merges: Vec<(usize, usize, f64)> = Vec::with_capacity(n.saturating_sub(1));
        let mut chain: Vec<usize> = Vec::new();
        let mut first_active = 0usize;
        while merges.len() + 1 < n {
            if chain.is_empty() {
                while !active[first_active] {
                    first_active += 1;
                }
                chain.push(first_active);
            }
            let (a, b) = loop {
                let a = chain[chain.len() - 1];
                let prev = (chain.len() >= 2).then(|| chain[chain.len() - 2]);
                // ties go to the previous chain element, which guarantees termination
                let (mut best, mut bd) = match prev {
                    Some(p) => (p, d[at(a, p)]),
                    None => (usize::MAX, f64::INFINITY),
                };
                for k in 0..n {
                    if k != a && active[k] {
                        let v = d[at(a, k)];
                        if v < bd {
                            bd = v;
                            best = k;
                        }
                    }
                }
                if Some(best) == prev {
                    chain.truncate(chain.len() - 2);
                    break (a, best);
                }
                chain.push(best);
            };
            let dab = d[at(a, b)];
            let (keep, gone) = (a.min(b), a.max(b));
            let (na, nb) = (size[keep] as f64, size[gone] as f64);
            for k in 0..n {
                if !active[k] || k == keep || k == gone {
                    continue;
                }
                let (dk, dg) = (d[at(keep, k)], d[at(gone, k)]);
                let nk = size[k] as f64;
                d[at(keep, k)] = match linkage {
                    "single" => dk.min(dg),
                    "complete" => dk.max(dg),
                    "average" => (na * dk + nb * dg) / (na + nb),
                    _ => ((na + nk) * dk + (nb + nk) * dg - nk * dab) / (na + nb + nk),
                };
            }
            active[gone] = false;
            size[keep] += size[gone];
            merges.push((keep, gone, dab));
        }
        drop(d);
        merges.sort_by(|p, q| p.2.total_cmp(&q.2));
        let merge_dist = |raw: f64| if ward { raw.max(0.0).sqrt() } else { raw };
        let target = self.n_clusters.unwrap_or(1).max(1);
        let n_cut = match self.distance_threshold {
            Some(t) => merges.iter().take_while(|m| merge_dist(m.2) <= t).count(),
            None => n.saturating_sub(target),
        };
        // replay the first n_cut merges with union-find to get dendrogram ids and labels
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        let mut node = (0..n).collect::<Vec<usize>>();
        let mut csize = vec![1usize; n];
        self.children_.clear();
        for &(a, b, raw) in &merges[..n_cut] {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            let (lo, hi) = (ra.min(rb), ra.max(rb));
            csize[lo] += csize[hi];
            self.children_
                .push((node[ra], node[rb], merge_dist(raw), csize[lo]));
            parent[hi] = lo;
            node[lo] = n + self.children_.len() - 1;
        }
        // label clusters in order of their smallest point index
        let mut label_of = vec![-1i64; n];
        let mut next = 0i64;
        let mut labels = vec![0i64; n];
        for (i, l) in labels.iter_mut().enumerate() {
            let r = find(&mut parent, i);
            if label_of[r] < 0 {
                label_of[r] = next;
                next += 1;
            }
            *l = label_of[r];
        }
        Ok(labels)
    }
}

/// Upper-triangle pairwise distances (squared for Ward) in condensed order, computed
/// in parallel over balanced blocks of rows.
fn condensed_distances(x: &Matrix, squared: bool) -> Result<Vec<f64>> {
    let n = x.nrows();
    let len = n * n.saturating_sub(1) / 2;
    let mut d: Vec<f64> = Vec::new();
    d.try_reserve_exact(len).map_err(|_| {
        DsmlError::resource(format!(
            "AgglomerativeClustering: cannot allocate {} MB of pairwise distances",
            (len * 8) >> 20
        ))
    })?;
    d.resize(len, 0.0);
    let threads = default_threads().max(1);
    let per = len.div_ceil(threads).max(1);
    let mut blocks: Vec<(usize, &mut [f64])> = Vec::new();
    let mut rest: &mut [f64] = &mut d;
    let mut row = 0;
    while row + 1 < n {
        let (start, mut take) = (row, 0usize);
        while row + 1 < n && take < per {
            take += n - row - 1;
            row += 1;
        }
        let (blk, tail) = std::mem::take(&mut rest).split_at_mut(take);
        blocks.push((start, blk));
        rest = tail;
    }
    std::thread::scope(|s| {
        for (start, blk) in blocks {
            s.spawn(move || {
                let mut off = 0;
                let mut i = start;
                while off < blk.len() {
                    let xi = x.row(i);
                    for j in i + 1..n {
                        let v = sq_euclidean(xi, x.row(j));
                        blk[off] = if squared { v } else { v.sqrt() };
                        off += 1;
                    }
                    i += 1;
                }
            });
        }
    });
    Ok(d)
}

// ================================================================ Spectral
/// Spectral clustering: RBF (or kNN) affinity → normalised Laplacian eigenvectors → k-means.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct SpectralClustering {
    pub n_clusters: usize,
    pub affinity: String,
    pub gamma: f64,
    pub n_neighbors: usize,
    pub random_state: Option<u64>,
}
impl SpectralClustering {
    pub fn new(n_clusters: usize) -> Self {
        SpectralClustering {
            n_clusters,
            affinity: "rbf".into(),
            gamma: 1.0,
            n_neighbors: 10,
            random_state: Some(0),
        }
    }
}
impl Clusterer for SpectralClustering {
    dsml_core::state_methods!();
    fn name(&self) -> &'static str {
        "SpectralClustering"
    }
    fn fit_predict(&mut self, x: &Matrix) -> Result<Vec<i64>> {
        check(x)?;
        let n = x.nrows();
        let mut w = Matrix::zeros(n, n);
        if self.affinity == "nearest_neighbors" {
            let mut nn = NearestNeighbors::new("euclidean");
            nn.fit(x)?;
            for (i, nb) in nn.kneighbors(x, self.n_neighbors, true)?.iter().enumerate() {
                for (_, j) in nb {
                    w.set(i, *j, 1.0);
                    w.set(*j, i, 1.0);
                }
            }
        } else {
            let g = self.gamma;
            par_chunks_mut(w.as_mut_slice(), n, |i, row| {
                for (j, v) in row.iter_mut().enumerate() {
                    if j != i {
                        *v = (-g * sq_euclidean(x.row(i), x.row(j))).exp();
                    }
                }
            });
        }
        let deg: Vec<f64> = (0..n)
            .map(|i| w.row(i).iter().sum::<f64>().max(1e-12))
            .collect();
        // M = D^-1/2 W D^-1/2 has eigenvalues in [-1, 1]; M + I is PSD with the same
        // eigenvectors, so its top-k eigenvectors are the ones wanted
        let m = Matrix::from_fn(n, n, |i, j| {
            w.get(i, j) / (deg[i] * deg[j]).sqrt() + if i == j { 1.0 } else { 0.0 }
        });
        let k = self.n_clusters.min(n);
        // only the dominant subspace matters (k-means on normalised rows is invariant
        // to rotations within it), so an approximate eigenspace is enough
        let (_, mut emb) = dsml_numerical::linalg::eigh_largest_psd_approx(&m, k, 100)?;
        for r in 0..n {
            let norm = emb
                .row(r)
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt()
                .max(1e-12);
            emb.row_mut(r).iter_mut().for_each(|v| *v /= norm);
        }
        let mut km = KMeans::new(k);
        km.random_state = self.random_state;
        km.fit_predict(&emb)
    }
}

// ================================================================ Birch
/// BIRCH: builds clustering-feature (CF) subclusters with a radius `threshold`,
/// then groups subcluster centroids with agglomerative clustering.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Birch {
    pub threshold: f64,
    pub n_clusters: Option<usize>,
    pub subcluster_centers_: Matrix,
    subcluster_labels: Vec<i64>,
}
impl Birch {
    pub fn new(threshold: f64, n_clusters: Option<usize>) -> Self {
        Birch {
            threshold,
            n_clusters,
            subcluster_centers_: Matrix::zeros(0, 0),
            subcluster_labels: vec![],
        }
    }
}
impl Clusterer for Birch {
    dsml_core::state_methods!();
    fn name(&self) -> &'static str {
        "Birch"
    }
    fn fit_predict(&mut self, x: &Matrix) -> Result<Vec<i64>> {
        check(x)?;
        let d = x.ncols();
        // clustering features (count, linear sum, squared norm sum), with each
        // subcluster's centroid kept in one contiguous array for the nearest search
        let (mut cnt, mut sq): (Vec<f64>, Vec<f64>) = (vec![], vec![]);
        let (mut ls, mut cent): (Vec<f64>, Vec<f64>) = (vec![], vec![]);
        let mut ls2 = vec![0.0; d];
        for r in x.rows_iter() {
            let ss: f64 = r.iter().map(|v| v * v).sum();
            let mut best: Option<(usize, f64)> = None;
            for (i, c) in cent.chunks_exact(d).enumerate() {
                let d2 = sq_euclidean(c, r);
                if best.map(|b| d2 < b.1).unwrap_or(true) {
                    best = Some((i, d2));
                }
            }
            let absorbed = best.is_some_and(|(i, _)| {
                let (n2, s2) = (cnt[i] + 1.0, sq[i] + ss);
                for ((o, a), b) in ls2.iter_mut().zip(&ls[i * d..(i + 1) * d]).zip(r) {
                    *o = a + b;
                }
                let radius = (s2 / n2 - ls2.iter().map(|v| (v / n2).powi(2)).sum::<f64>())
                    .max(0.0)
                    .sqrt();
                if radius > self.threshold {
                    return false;
                }
                cnt[i] = n2;
                sq[i] = s2;
                ls[i * d..(i + 1) * d].copy_from_slice(&ls2);
                for (c, l) in cent[i * d..(i + 1) * d].iter_mut().zip(&ls2) {
                    *c = l / n2;
                }
                true
            });
            if !absorbed {
                cnt.push(1.0);
                sq.push(ss);
                ls.extend_from_slice(r);
                cent.extend_from_slice(r);
            }
        }
        let centers = Matrix::from_vec(cnt.len(), d, cent)?;
        self.subcluster_labels = match self.n_clusters {
            Some(k) if k < centers.nrows() => {
                AgglomerativeClustering::new(k, "ward").fit_predict(&centers)?
            }
            _ => (0..centers.nrows() as i64).collect(),
        };
        self.subcluster_centers_ = centers;
        self.predict(x)
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<i64>> {
        if self.subcluster_centers_.nrows() == 0 {
            return Err(DsmlError::not_fitted("Birch"));
        }
        let threads = if x.len() * self.subcluster_centers_.nrows() > 1_000_000 {
            default_threads()
        } else {
            1
        };
        Ok(par_range(x.nrows(), threads, |i| {
            self.subcluster_labels[nearest(&self.subcluster_centers_, x.row(i)).0]
        }))
    }
}

// ================================================================ Gaussian mixture
/// Gaussian mixture model fitted by EM ("full", "tied", "diag" or "spherical" covariances), with
/// k-means initialisation, BIC/AIC and soft assignments.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct GaussianMixture {
    pub n_components: usize,
    pub covariance_type: String,
    pub max_iter: usize,
    pub tol: f64,
    pub reg_covar: f64,
    pub random_state: Option<u64>,
    pub weights_: Vec<f64>,
    pub means_: Matrix,
    pub covariances_: Vec<Matrix>,
    pub converged_: bool,
    pub lower_bound_: f64,
    chol_inv: Vec<Matrix>,
    log_det: Vec<f64>,
}
/// Sums over the samples for the M step of a mixture with `k` components in `d` dimensions, with
/// δ = x − current mean of the component.
struct MixtureSums {
    log_likelihood: f64,
    /// Σ r per component.
    weight: Vec<f64>,
    /// Σ r δ, `k × d`.
    sx: Vec<f64>,
    /// Σ r δ δᵀ, `k × d × d`.
    sxx: Vec<f64>,
}
impl MixtureSums {
    fn zeros(k: usize, d: usize) -> Self {
        MixtureSums {
            log_likelihood: 0.0,
            weight: vec![0.0; k],
            sx: vec![0.0; k * d],
            sxx: vec![0.0; k * d * d],
        }
    }
    fn add(&mut self, o: &MixtureSums) {
        self.log_likelihood += o.log_likelihood;
        for (a, b) in [
            (&mut self.weight, &o.weight),
            (&mut self.sx, &o.sx),
            (&mut self.sxx, &o.sxx),
        ] {
            a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
        }
    }
}
impl GaussianMixture {
    pub fn new(n_components: usize) -> Self {
        GaussianMixture {
            n_components,
            covariance_type: "full".into(),
            max_iter: 200,
            tol: 1e-4,
            reg_covar: 1e-6,
            random_state: Some(0),
            weights_: vec![],
            means_: Matrix::zeros(0, 0),
            covariances_: vec![],
            converged_: false,
            lower_bound_: f64::NEG_INFINITY,
            chol_inv: vec![],
            log_det: vec![],
        }
    }
    fn prepare(&mut self) -> Result<()> {
        self.chol_inv.clear();
        self.log_det.clear();
        for c in &self.covariances_ {
            let l = dsml_numerical::linalg::cholesky(c)?;
            self.log_det
                .push(2.0 * l.diag().iter().map(|v| v.ln()).sum::<f64>());
            self.chol_inv.push(dsml_numerical::linalg::inverse(&l)?);
        }
        Ok(())
    }
    /// Rows handled together; fixed, so that sums do not depend on the number of threads.
    const BLOCK: usize = 2048;

    /// log p(x, component) for the rows `x` (row-major) into `out`, one row per sample. `diffs`
    /// receives x − mean for every component, one after the other.
    fn log_joint_block(&self, x: &[f64], out: &mut [f64], diffs: &mut [f64]) {
        use dsml_core::matrix::PackedB;
        let (k, d) = (self.n_components, self.means_.ncols());
        let rows = x.len() / d;
        let mut z = vec![0.0; rows * d];
        for (c, diff) in diffs.chunks_mut(rows * d).enumerate() {
            let mean = self.means_.row(c);
            dsml_core::simd::vectorize(|| {
                for (o, x) in diff.chunks_exact_mut(d).zip(x.chunks_exact(d)) {
                    for ((o, x), m) in o.iter_mut().zip(x).zip(mean) {
                        *o = x - m;
                    }
                }
            });
            // z = L⁻¹ (x − mean) for all rows
            z.fill(0.0);
            let linv_t = self.chol_inv[c].transpose();
            PackedB::new(linv_t.as_slice(), d, d, d).add_product(diff, d, rows, d, &mut z, d);
            let constant = self.weights_[c].max(1e-300).ln()
                - 0.5 * (d as f64 * (2.0 * std::f64::consts::PI).ln() + self.log_det[c]);
            dsml_core::simd::vectorize(|| {
                for (o, z) in out.chunks_exact_mut(k).zip(z.chunks_exact(d)) {
                    let mut s = [0.0; 4];
                    for c in z.chunks(4) {
                        s.iter_mut().zip(c).for_each(|(s, v)| *s += v * v);
                    }
                    o[c] = constant - 0.5 * s.iter().sum::<f64>();
                }
            });
        }
    }
    /// log p(x, component) per sample/component.
    fn log_joint(&self, x: &Matrix) -> Matrix {
        let (k, d) = (self.n_components, x.ncols());
        let mut out = Matrix::zeros(x.nrows(), k);
        par_chunks_mut(out.as_mut_slice(), Self::BLOCK * k, |b, out| {
            let rows = out.len() / k;
            let x = &x.as_slice()[b * Self::BLOCK * d..][..rows * d];
            self.log_joint_block(x, out, &mut vec![0.0; rows * d * k]);
        });
        out
    }
    /// One pass over the data: the E step, or the given labels as hard responsibilities, and the
    /// sums for the M step, relative to the current means.
    fn accumulate(&self, x: &Matrix, labels: Option<&[i64]>) -> MixtureSums {
        use dsml_core::matrix::PackedB;
        let (n, d) = x.shape();
        let k = self.n_components;
        let diagonal = matches!(self.covariance_type.as_str(), "diag" | "spherical");
        let threads = if n * d * k > 100_000 {
            dsml_core::parallel::default_threads()
        } else {
            1
        };
        let parts = dsml_core::parallel::par_range(n.div_ceil(Self::BLOCK), threads, |b| {
            let from = b * Self::BLOCK;
            let rows = Self::BLOCK.min(n - from);
            let x = &x.as_slice()[from * d..(from + rows) * d];
            let mut resp = vec![0.0; rows * k];
            let mut diffs = vec![0.0; rows * d * k];
            let mut sums = MixtureSums::zeros(k, d);
            match labels {
                Some(labels) => {
                    for (r, l) in resp.chunks_mut(k).zip(&labels[from..]) {
                        r[*l as usize] = 1.0;
                    }
                    for (c, diff) in diffs.chunks_mut(rows * d).enumerate() {
                        for (o, x) in diff.chunks_mut(d).zip(x.chunks(d)) {
                            let m = self.means_.row(c);
                            (0..d).for_each(|j| o[j] = x[j] - m[j]);
                        }
                    }
                }
                None => {
                    self.log_joint_block(x, &mut resp, &mut diffs);
                    dsml_core::simd::vectorize(|| {
                        for r in resp.chunks_exact_mut(k) {
                            let mx = r.iter().fold(f64::NEG_INFINITY, |a, v| a.max(*v));
                            let mut z = 0.0;
                            for v in r.iter_mut() {
                                *v = dsml_core::vmath::exp_f64(*v - mx);
                                z += *v;
                            }
                            r.iter_mut().for_each(|v| *v /= z);
                            sums.log_likelihood += mx + z.ln();
                        }
                    });
                }
            }
            let mut weighted = vec![0.0; d * rows];
            for (c, diff) in diffs.chunks(rows * d).enumerate() {
                let sxx = &mut sums.sxx[c * d * d..(c + 1) * d * d];
                let sx = &mut sums.sx[c * d..(c + 1) * d];
                dsml_core::simd::vectorize(|| {
                    for (i, diff) in diff.chunks_exact(d).enumerate() {
                        let r = resp[i * k + c];
                        sums.weight[c] += r;
                        for (s, v) in sx.iter_mut().zip(diff) {
                            *s += r * v;
                        }
                        if diagonal {
                            for (j, v) in diff.iter().enumerate() {
                                sxx[j * d + j] += r * v * v;
                            }
                        }
                    }
                });
                if !diagonal {
                    // Σ r (x − m)(x − m)ᵀ as a matrix product
                    for (i, diff) in diff.chunks_exact(d).enumerate() {
                        let r = resp[i * k + c];
                        diff.iter()
                            .enumerate()
                            .for_each(|(j, v)| weighted[j * rows + i] = r * v);
                    }
                    PackedB::new(diff, d, rows, d).add_product(&weighted, rows, d, d, sxx, d);
                }
            }
            sums
        });
        let mut total = MixtureSums::zeros(k, d);
        for p in &parts {
            total.add(p);
        }
        total
    }
    pub fn fit(&mut self, x: &Matrix) -> Result<()> {
        check(x)?;
        let (n, d) = x.shape();
        let k = self.n_components;
        if k == 0 || k > n {
            return Err(DsmlError::param(
                "n_components",
                "must be in [1, n_samples]",
            ));
        }
        if !matches!(
            self.covariance_type.as_str(),
            "full" | "tied" | "diag" | "spherical"
        ) {
            return Err(DsmlError::param(
                "covariance_type",
                format!(
                    "unknown '{}' (full, tied, diag, spherical)",
                    self.covariance_type
                ),
            ));
        }
        let mut km = KMeans::new(k);
        km.random_state = self.random_state;
        // EM only climbs to the nearest optimum, so a poor start is never repaired. Several
        // k-means starts are cheap on small data; on large data they would dominate the fit.
        km.n_init = if n <= 20_000 { 10 } else { 1 };
        let lab = km.fit_predict(x)?;
        let diagonal = matches!(self.covariance_type.as_str(), "diag" | "spherical");
        self.means_ = Matrix::from_fn(k, d, |c, j| km.cluster_centers_.get(c, j));
        let mut sums = self.accumulate(x, Some(&lab));
        let mut prev = f64::NEG_INFINITY;
        self.converged_ = false;
        for _ in 0..self.max_iter {
            // M step
            let nk: Vec<f64> = sums.weight.iter().map(|v| v + 1e-10).collect();
            self.weights_ = nk.iter().map(|v| v / n as f64).collect();
            // the sums are relative to the old means: how far each mean moves
            let step = Matrix::from_fn(k, d, |c, j| {
                // the small constant in nk pulls an empty component to the origin
                (sums.sx[c * d + j] - 1e-10 * self.means_.get(c, j)) / nk[c]
            });
            self.covariances_ = (0..k)
                .map(|c| {
                    let move_ = step.row(c);
                    let mut cov = Matrix::from_fn(d, d, |a, b| {
                        let (lo, hi) = (a.min(b), a.max(b));
                        let v = sums.sxx[(c * d + lo) * d + hi];
                        if diagonal && a != b {
                            return 0.0;
                        }
                        let (ma, mb) = (move_[lo], move_[hi]);
                        // Σ r (δ − m)(δ − m)ᵀ from the sums over δ = x − old mean
                        let (sa, sb) = (sums.sx[c * d + lo], sums.sx[c * d + hi]);
                        let v = v - ma * sb - sa * mb + sums.weight[c] * ma * mb;
                        v / nk[c] + if a == b { self.reg_covar } else { 0.0 }
                    });
                    if self.covariance_type == "spherical" {
                        let v = cov.diag().iter().sum::<f64>() / d as f64;
                        (0..d).for_each(|a| cov.set(a, a, v));
                    }
                    cov
                })
                .collect();
            self.means_ = self.means_.add(&step)?;
            if self.covariance_type == "tied" {
                let shared = Matrix::from_fn(d, d, |a, b| {
                    (0..k)
                        .map(|c| self.weights_[c] * self.covariances_[c].get(a, b))
                        .sum()
                });
                self.covariances_ = vec![shared; k];
            }
            self.prepare()?;
            // E step, and the sums for the next M step
            sums = self.accumulate(x, None);
            let lb = sums.log_likelihood / n as f64;
            self.lower_bound_ = lb;
            if (lb - prev).abs() < self.tol {
                self.converged_ = true;
                break;
            }
            prev = lb;
        }
        Ok(())
    }
    pub fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        if self.chol_inv.is_empty() {
            return Err(DsmlError::not_fitted("GaussianMixture"));
        }
        let mut lj = self.log_joint(x);
        crate::common::softmax_rows(&mut lj);
        Ok(lj)
    }
    /// Per-sample log-likelihood.
    pub fn score_samples(&self, x: &Matrix) -> Result<Vec<f64>> {
        if self.chol_inv.is_empty() {
            return Err(DsmlError::not_fitted("GaussianMixture"));
        }
        let lj = self.log_joint(x);
        Ok((0..x.nrows())
            .map(|i| dsml_numerical::special::logsumexp(lj.row(i)))
            .collect())
    }
    fn n_parameters(&self) -> f64 {
        let d = self.means_.ncols() as f64;
        let k = self.n_components as f64;
        let cov = match self.covariance_type.as_str() {
            "diag" => k * d,
            "spherical" => k,
            "tied" => d * (d + 1.0) / 2.0,
            _ => k * d * (d + 1.0) / 2.0,
        };
        cov + k * d + k - 1.0
    }
    pub fn bic(&self, x: &Matrix) -> Result<f64> {
        let ll: f64 = self.score_samples(x)?.iter().sum();
        Ok(-2.0 * ll + self.n_parameters() * (x.nrows() as f64).ln())
    }
    pub fn aic(&self, x: &Matrix) -> Result<f64> {
        let ll: f64 = self.score_samples(x)?.iter().sum();
        Ok(-2.0 * ll + 2.0 * self.n_parameters())
    }
    /// Draw samples from the fitted mixture.
    pub fn sample(&self, n: usize, rng: &mut Rng) -> Result<Matrix> {
        let d = self.means_.ncols();
        let mut out = Matrix::zeros(n, d);
        for i in 0..n {
            let c = rng.weighted_index(&self.weights_);
            let l = dsml_numerical::linalg::cholesky(&self.covariances_[c])?;
            let z: Vec<f64> = (0..d).map(|_| rng.normal()).collect();
            let v = l.matvec(&z)?;
            for j in 0..d {
                out.set(i, j, self.means_.get(c, j) + v[j]);
            }
        }
        Ok(out)
    }
}
impl Clusterer for GaussianMixture {
    dsml_core::state_methods!();
    fn name(&self) -> &'static str {
        "GaussianMixture"
    }
    fn fit_predict(&mut self, x: &Matrix) -> Result<Vec<i64>> {
        self.fit(x)?;
        self.predict(x)
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<i64>> {
        let p = self.predict_proba(x)?;
        Ok((0..p.nrows())
            .map(|r| crate::common::argmax(p.row(r)) as i64)
            .collect())
    }
}

// ================================================================ Affinity propagation
/// Affinity propagation (exemplar-based; number of clusters chosen automatically).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct AffinityPropagation {
    pub damping: f64,
    pub max_iter: usize,
    /// Stop once the set of exemplars has not changed for this many iterations
    /// (scikit-learn's `convergence_iter`); 0 always runs `max_iter` iterations.
    #[state(default)]
    pub convergence_iter: usize,
    pub preference: Option<f64>,
    pub cluster_centers_indices_: Vec<usize>,
}
impl Default for AffinityPropagation {
    fn default() -> Self {
        AffinityPropagation {
            damping: 0.5,
            max_iter: 200,
            convergence_iter: 15,
            preference: None,
            cluster_centers_indices_: vec![],
        }
    }
}
impl Clusterer for AffinityPropagation {
    dsml_core::state_methods!();
    fn name(&self) -> &'static str {
        "AffinityPropagation"
    }
    fn fit_predict(&mut self, x: &Matrix) -> Result<Vec<i64>> {
        check(x)?;
        let n = x.nrows();
        if n > 12_000 {
            return Err(DsmlError::resource(
                "AffinityPropagation keeps three n×n matrices; n > 12000 — subsample, or use KMeans or Birch",
            ));
        }
        let mut s = Matrix::zeros(n, n);
        par_chunks_mut(s.as_mut_slice(), n, |i, row| {
            for (j, v) in row.iter_mut().enumerate() {
                *v = -sq_euclidean(x.row(i), x.row(j));
            }
        });
        let pref = self.preference.unwrap_or_else(|| {
            let v: Vec<f64> = (0..n)
                .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
                .map(|(i, j)| s.get(i, j))
                .collect();
            if v.is_empty() {
                0.0
            } else {
                dsml_numerical::stats::median(&v)
            }
        });
        for i in 0..n {
            s.set(i, i, pref);
        }
        let mut r = Matrix::zeros(n, n);
        let mut a = Matrix::zeros(n, n);
        let lam = self.damping;
        let threads = default_threads().max(1);
        let mut last: Vec<bool> = vec![];
        let mut unchanged = 0usize;
        for _ in 0..self.max_iter {
            // responsibilities, one row per task
            {
                let (sv, av) = (s.as_slice(), a.as_slice());
                par_chunks_mut(r.as_mut_slice(), n, |i, rrow| {
                    let (srow, arow) = (&sv[i * n..(i + 1) * n], &av[i * n..(i + 1) * n]);
                    let (mut m1, mut m2, mut arg) = (f64::NEG_INFINITY, f64::NEG_INFINITY, 0);
                    for (k, (sa, aa)) in srow.iter().zip(arow).enumerate() {
                        let v = aa + sa;
                        if v > m1 {
                            m2 = m1;
                            m1 = v;
                            arg = k;
                        } else if v > m2 {
                            m2 = v;
                        }
                    }
                    for (k, (rv, sa)) in rrow.iter_mut().zip(srow).enumerate() {
                        let nr = sa - if k == arg { m2 } else { m1 };
                        *rv = lam * *rv + (1.0 - lam) * nr;
                    }
                });
            }
            // column sums of max(r, 0) off the diagonal, from per-block partial sums
            let rv = r.as_slice();
            let rows_per = n.div_ceil(threads);
            let partial = par_range(threads, threads, |t| {
                let mut acc = vec![0.0; n];
                for i in t * rows_per..((t + 1) * rows_per).min(n) {
                    for (k, (acc_k, v)) in acc.iter_mut().zip(&rv[i * n..(i + 1) * n]).enumerate() {
                        if k != i {
                            *acc_k += v.max(0.0);
                        }
                    }
                }
                acc
            });
            let mut sp = vec![0.0; n];
            for p in &partial {
                for (a, b) in sp.iter_mut().zip(p) {
                    *a += b;
                }
            }
            let rdiag: Vec<f64> = (0..n).map(|k| rv[k * n + k]).collect();
            // availabilities, one row per task
            par_chunks_mut(a.as_mut_slice(), n, |i, arow| {
                let rrow = &rv[i * n..(i + 1) * n];
                for (k, av) in arow.iter_mut().enumerate() {
                    let na = if i == k {
                        sp[k]
                    } else {
                        (rdiag[k] + sp[k] - rrow[k].max(0.0)).min(0.0)
                    };
                    *av = lam * *av + (1.0 - lam) * na;
                }
            });
            let mask: Vec<bool> = (0..n).map(|k| r.get(k, k) + a.get(k, k) > 0.0).collect();
            unchanged = if mask == last { unchanged + 1 } else { 1 };
            let any = mask.iter().any(|&e| e);
            last = mask;
            if self.convergence_iter > 0 && unchanged >= self.convergence_iter && any {
                break;
            }
        }
        let ex: Vec<usize> = (0..n)
            .filter(|&k| r.get(k, k) + a.get(k, k) > 0.0)
            .collect();
        if ex.is_empty() {
            self.cluster_centers_indices_ = vec![];
            return Ok(vec![-1; n]);
        }
        let labels = (0..n)
            .map(|i| {
                if let Some(p) = ex.iter().position(|&e| e == i) {
                    p as i64
                } else {
                    ex.iter()
                        .enumerate()
                        .max_by(|a, b| s.get(i, *a.1).partial_cmp(&s.get(i, *b.1)).expect("finite"))
                        .map(|v| v.0 as i64)
                        .expect("non-empty")
                }
            })
            .collect();
        self.cluster_centers_indices_ = ex;
        Ok(labels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_evaluation::clustering::adjusted_rand_score;

    #[test]
    fn gaussian_mixture_covariance_types() {
        let mut rng = Rng::new(3);
        let x = Matrix::from_fn(300, 3, |i, j| {
            (i % 3) as f64 * 6.0 + rng.normal() * (j + 1) as f64
        });
        let fit = |kind: &str| {
            let mut m = GaussianMixture::new(3);
            m.covariance_type = kind.into();
            m.fit(&x).map(|_| m)
        };
        let (full, tied) = (fit("full").unwrap(), fit("tied").unwrap());
        let (diag, sph) = (fit("diag").unwrap(), fit("spherical").unwrap());
        // the more freedom, the better the fit
        assert!(full.lower_bound_ >= diag.lower_bound_ && full.lower_bound_ >= tied.lower_bound_);
        assert!(diag.lower_bound_ > sph.lower_bound_);
        assert!(tied.covariances_[0].approx_eq(&tied.covariances_[2], 0.0));
        for c in &sph.covariances_ {
            assert!(c.get(0, 0) == c.get(2, 2) && c.get(0, 1) == 0.0);
        }
        let n: Vec<f64> = [&full, &tied, &diag, &sph]
            .iter()
            .map(|m| m.n_parameters())
            .collect();
        assert_eq!(n, [29.0, 17.0, 20.0, 14.0]);
        assert!(fit("round").is_err());
    }

    #[test]
    fn hamerly_matches_lloyd() {
        let mut rng = Rng::new(11);
        // overlapping clusters, many points, enough work for the parallel path
        let x = Matrix::from_fn(30_000, 6, |i, _| (i % 5) as f64 * 1.5 + rng.normal());
        let mut fits = vec![];
        for algo in ["lloyd", "hamerly"] {
            let mut km = KMeans::new(7);
            km.n_init = 2;
            km.algorithm = algo.into();
            let labels = km.fit_predict(&x).unwrap();
            fits.push((labels, km.inertia_, km.n_iter_));
        }
        assert_eq!(fits[0].0, fits[1].0);
        assert!((fits[0].1 - fits[1].1).abs() <= 1e-9 * fits[0].1);
        assert_eq!(fits[0].2, fits[1].2);
        let mut bad = KMeans::new(2);
        bad.algorithm = "fast".into();
        assert!(bad.fit(&x).is_err());
    }

    fn blobs(seed: u64) -> (Matrix, Vec<i64>) {
        let mut rng = Rng::new(seed);
        let centers = [(0.0, 0.0), (6.0, 6.0), (0.0, 8.0)];
        let mut rows = vec![];
        let mut y = vec![];
        for i in 0..150 {
            let c = i % 3;
            rows.push(vec![
                centers[c].0 + 0.6 * rng.normal(),
                centers[c].1 + 0.6 * rng.normal(),
            ]);
            y.push(c as i64);
        }
        (Matrix::from_rows(rows).unwrap(), y)
    }

    #[test]
    fn all_clusterers_recover_blobs() {
        let (x, y) = blobs(0);
        let mut algos: Vec<Box<dyn Clusterer>> = vec![
            Box::new(KMeans::new(3)),
            Box::new(MiniBatchKMeans {
                batch_size: 64,
                ..MiniBatchKMeans::new(3)
            }),
            Box::new(Dbscan::new(1.2, 5)),
            Box::new(Hdbscan::new(10)),
            Box::new(Optics {
                eps_extract: Some(1.5),
                ..Optics::new(5)
            }),
            Box::new(MeanShift {
                bandwidth: Some(2.5),
                ..Default::default()
            }),
            Box::new(AgglomerativeClustering::new(3, "ward")),
            Box::new(AgglomerativeClustering::new(3, "average")),
            Box::new(AgglomerativeClustering::new(3, "complete")),
            Box::new(SpectralClustering {
                gamma: 0.5,
                ..SpectralClustering::new(3)
            }),
            Box::new(Birch::new(1.0, Some(3))),
            Box::new(GaussianMixture::new(3)),
            Box::new(AffinityPropagation {
                preference: Some(-50.0),
                ..Default::default()
            }),
        ];
        for a in algos.iter_mut() {
            let l = a.fit_predict(&x).unwrap();
            let ari = adjusted_rand_score(&y, &l).unwrap();
            assert!(ari > 0.9, "{} ARI {ari}", a.name());
        }
        let mut gm = GaussianMixture::new(3);
        gm.fit(&x).unwrap();
        assert!(gm.bic(&x).unwrap() < GaussianMixture::new(1).tap_fit(&x).bic(&x).unwrap());
        let s = gm.sample(10, &mut Rng::new(1)).unwrap();
        assert_eq!(s.shape(), (10, 2));
        let mut single = AgglomerativeClustering::new(3, "single");
        assert!(adjusted_rand_score(&y, &single.fit_predict(&x).unwrap()).unwrap() > 0.5);
        let mut thr = AgglomerativeClustering {
            n_clusters: None,
            distance_threshold: Some(20.0),
            linkage: "ward".into(),
            children_: vec![],
        };
        let l = thr.fit_predict(&x).unwrap();
        assert_eq!(l.iter().max().copied().unwrap() + 1, 3);
    }

    /// The original O(n³) greedy closest-pair algorithm: (merge distances in order, labels).
    fn greedy_reference(x: &Matrix, k: usize, linkage: &str) -> (Vec<f64>, Vec<usize>) {
        let n = x.nrows();
        let ward = linkage == "ward";
        let mut d = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..n {
                let v = sq_euclidean(x.row(i), x.row(j));
                d[i][j] = if ward { v } else { v.sqrt() };
            }
        }
        let mut active = vec![true; n];
        let mut size = vec![1usize; n];
        let mut owner: Vec<usize> = (0..n).collect();
        let mut dists = vec![];
        for _ in 0..n - k {
            let mut best = (f64::INFINITY, 0, 0);
            for i in 0..n {
                for j in i + 1..n {
                    if active[i] && active[j] && d[i][j] < best.0 {
                        best = (d[i][j], i, j);
                    }
                }
            }
            let (dab, a, b) = best;
            for c in 0..n {
                if !active[c] || c == a || c == b {
                    continue;
                }
                let (na, nb, nc) = (size[a] as f64, size[b] as f64, size[c] as f64);
                let v = match linkage {
                    "single" => d[a][c].min(d[b][c]),
                    "complete" => d[a][c].max(d[b][c]),
                    "average" => (na * d[a][c] + nb * d[b][c]) / (na + nb),
                    _ => ((na + nc) * d[a][c] + (nb + nc) * d[b][c] - nc * dab) / (na + nb + nc),
                };
                d[a][c] = v;
                d[c][a] = v;
            }
            active[b] = false;
            size[a] += size[b];
            owner.iter_mut().filter(|o| **o == b).for_each(|o| *o = a);
            dists.push(if ward { dab.sqrt() } else { dab });
        }
        (dists, owner)
    }

    #[test]
    fn nn_chain_matches_greedy_agglomerative() {
        let mut rng = Rng::new(5);
        let x = Matrix::from_fn(80, 3, |_, _| rng.uniform(0.0, 10.0));
        for linkage in ["ward", "complete", "average", "single"] {
            let (want_d, want_owner) = greedy_reference(&x, 4, linkage);
            let mut m = AgglomerativeClustering::new(4, linkage);
            let labels = m.fit_predict(&x).unwrap();
            let got_d: Vec<f64> = m.children_.iter().map(|c| c.2).collect();
            assert_eq!(got_d.len(), want_d.len(), "{linkage}");
            for (g, w) in got_d.iter().zip(&want_d) {
                assert!((g - w).abs() < 1e-9 * (1.0 + w), "{linkage}: {g} vs {w}");
            }
            let want: Vec<i64> = want_owner.iter().map(|&o| o as i64).collect();
            assert!(
                (adjusted_rand_score(&want, &labels).unwrap() - 1.0).abs() < 1e-12,
                "{linkage}"
            );
            // the final merge's size is the size of the cluster it creates
            assert!(m.children_.iter().all(|c| c.3 >= 2));
        }
        assert!(AgglomerativeClustering::new(2, "median")
            .fit_predict(&x)
            .is_err());
        let one = Matrix::from_fn(1, 3, |_, _| 1.0);
        assert_eq!(
            AgglomerativeClustering::new(1, "ward")
                .fit_predict(&one)
                .unwrap(),
            vec![0]
        );
    }

    trait TapFit {
        fn tap_fit(self, x: &Matrix) -> Self;
    }
    impl TapFit for GaussianMixture {
        fn tap_fit(mut self, x: &Matrix) -> Self {
            self.fit(x).unwrap();
            self
        }
    }

    #[test]
    fn single_precision_kmeans_matches_double() {
        let mut rng = Rng::new(4);
        let x = Matrix::from_fn(20_000, 12, |i, j| {
            1e4 + rng.normal() + if i % 6 == j { 6.0 } else { 0.0 }
        });
        let mut a = KMeans::new(6);
        a.n_init = 2;
        a.algorithm = "lloyd".into();
        let mut b = a.clone();
        b.single_precision = true;
        a.fit(&x).unwrap();
        b.fit(&x).unwrap();
        assert!((a.inertia_ - b.inertia_).abs() < 1e-5 * a.inertia_);
        let (p, q) = (a.predict(&x).unwrap(), b.predict(&x).unwrap());
        let same = p.iter().zip(&q).filter(|(p, q)| p == q).count();
        assert!(same > 19_950, "{same}");
    }

    #[test]
    fn restarts_side_by_side_give_the_same_clustering() {
        let mut rng = Rng::new(1);
        let x = Matrix::from_fn(9000, 8, |_, _| rng.normal());
        for single_precision in [false, true] {
            let fit = || {
                let mut m = KMeans::new(7);
                (m.n_init, m.max_iter, m.single_precision) = (4, 20, single_precision);
                let labels = m.fit_predict(&x).unwrap();
                (labels, m.cluster_centers_, m.inertia_, m.n_iter_)
            };
            let side_by_side = fit();
            // other tests may run meanwhile: the thread count never changes a result
            dsml_core::parallel::set_num_threads(1);
            let one_by_one = fit();
            dsml_core::parallel::set_num_threads(0);
            assert_eq!(side_by_side, one_by_one);
        }
    }
}
