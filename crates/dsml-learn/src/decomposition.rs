//! Matrix decomposition / dimensionality reduction: PCA (with whitening and
//! explained variance), IncrementalPCA, TruncatedSVD (randomised), KernelPCA,
//! FastICA, NMF, FactorAnalysis — plus manifold learning: t-SNE, classical MDS,
//! Isomap and locally linear embedding.

use crate::neighbors::NearestNeighbors;
use dsml_core::{DsmlError, Matrix, Result, Rng, Transformer};
use dsml_numerical::linalg;

fn center(x: &Matrix, mean: &[f64]) -> Matrix {
    Matrix::from_fn(x.nrows(), x.ncols(), |r, c| x.get(r, c) - mean[c])
}

fn check_fitted(c: &Matrix, x: &Matrix, name: &str) -> Result<()> {
    if c.nrows() == 0 {
        return Err(DsmlError::not_fitted(name));
    }
    dsml_core::validation::check_predict(x, c.ncols(), name)
}

// ================================================================ PCA
/// Principal component analysis via SVD of the centred data.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct PCA {
    /// Number of components, or None for all; `variance_ratio` keeps the smallest
    /// number reaching that explained-variance fraction.
    pub n_components: Option<usize>,
    pub variance_ratio: Option<f64>,
    pub whiten: bool,
    pub components_: Matrix,
    pub explained_variance_: Vec<f64>,
    pub explained_variance_ratio_: Vec<f64>,
    pub singular_values_: Vec<f64>,
    pub mean_: Vec<f64>,
}
impl PCA {
    pub fn new(n_components: usize) -> Self {
        PCA {
            n_components: Some(n_components),
            variance_ratio: None,
            whiten: false,
            components_: Matrix::zeros(0, 0),
            explained_variance_: vec![],
            explained_variance_ratio_: vec![],
            singular_values_: vec![],
            mean_: vec![],
        }
    }
    pub fn with_variance(ratio: f64) -> Self {
        PCA {
            n_components: None,
            variance_ratio: Some(ratio),
            ..PCA::new(0)
        }
    }
}
hyper_params!(PCA, "PCA"; n_components: opt_usize, variance_ratio: opt_f64, whiten: bool);
impl Transformer for PCA {
    fn name(&self) -> &'static str {
        "PCA"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let (n, d) = x.shape();
        if n < 2 {
            return Err(DsmlError::invalid("PCA needs at least 2 samples"));
        }
        self.mean_ = x.col_means();
        let xc = center(x, &self.mean_);
        // SVD on the smaller side for speed: d ≤ n → eig of covariance
        let (vals, vecs) = if d <= n {
            linalg::eigh(&xc.gram().scale(1.0 / (n - 1) as f64))?
        } else {
            let k = xc.matmul(&xc.transpose())?.scale(1.0 / (n - 1) as f64);
            let (v, u) = linalg::eigh(&k)?;
            // V = Xᵀ U / sqrt(λ (n-1))
            let mut comps = xc.transpose().matmul(&u)?;
            for (j, lam) in v.iter().enumerate() {
                let s = (lam.max(1e-300) * (n - 1) as f64).sqrt();
                for r in 0..d {
                    comps.set(r, j, comps.get(r, j) / s);
                }
            }
            (v, comps)
        };
        let total: f64 = vals.iter().map(|v| v.max(0.0)).sum();
        let max_k = d.min(n);
        let k = match (self.n_components, self.variance_ratio) {
            (Some(k), _) => k.min(max_k).max(1),
            (None, Some(r)) => {
                let mut acc = 0.0;
                let mut k = max_k;
                for (i, v) in vals.iter().enumerate() {
                    acc += v.max(0.0) / total.max(1e-300);
                    if acc >= r {
                        k = i + 1;
                        break;
                    }
                }
                k
            }
            _ => max_k,
        };
        let mut comps = Matrix::zeros(k, d);
        for j in 0..k {
            // sign flip: largest absolute loading positive (deterministic output)
            let col: Vec<f64> = (0..d).map(|r| vecs.get(r, j)).collect();
            let big = col
                .iter()
                .cloned()
                .fold(0.0f64, |a, b| if b.abs() > a.abs() { b } else { a });
            let s = if big < 0.0 { -1.0 } else { 1.0 };
            for r in 0..d {
                comps.set(j, r, s * col[r]);
            }
        }
        self.components_ = comps;
        self.explained_variance_ = vals[..k].iter().map(|v| v.max(0.0)).collect();
        self.explained_variance_ratio_ = self
            .explained_variance_
            .iter()
            .map(|v| v / total.max(1e-300))
            .collect();
        self.singular_values_ = self
            .explained_variance_
            .iter()
            .map(|v| (v * (n - 1) as f64).sqrt())
            .collect();
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted(&self.components_, x, "PCA")?;
        let mut z = center(x, &self.mean_).matmul(&self.components_.transpose())?;
        if self.whiten {
            for r in 0..z.nrows() {
                for (v, e) in z.row_mut(r).iter_mut().zip(&self.explained_variance_) {
                    *v /= e.sqrt().max(1e-12);
                }
            }
        }
        Ok(z)
    }
    fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        let mut z = z.clone();
        if self.whiten {
            for r in 0..z.nrows() {
                for (v, e) in z.row_mut(r).iter_mut().zip(&self.explained_variance_) {
                    *v *= e.sqrt();
                }
            }
        }
        z.matmul(&self.components_)?.add_row_vector(&self.mean_)
    }
    fn feature_names_out(&self, _input: &[String]) -> Vec<String> {
        (0..self.components_.nrows())
            .map(|i| format!("pca{i}"))
            .collect()
    }
    estimator_common!(Transformer);
}

/// Incremental PCA: processes data in batches (out-of-core) by merging SVDs.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct IncrementalPCA {
    pub n_components: usize,
    pub batch_size: usize,
    pub components_: Matrix,
    pub singular_values_: Vec<f64>,
    pub mean_: Vec<f64>,
    pub n_samples_seen_: usize,
    pub explained_variance_: Vec<f64>,
}
impl IncrementalPCA {
    pub fn new(n_components: usize) -> Self {
        IncrementalPCA {
            n_components,
            batch_size: 1000,
            components_: Matrix::zeros(0, 0),
            singular_values_: vec![],
            mean_: vec![],
            n_samples_seen_: 0,
            explained_variance_: vec![],
        }
    }
    pub fn partial_fit(&mut self, x: &Matrix) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let (m, d) = x.shape();
        let n = self.n_samples_seen_;
        let bm = x.col_means();
        let new_mean: Vec<f64> = if n == 0 {
            bm.clone()
        } else {
            self.mean_
                .iter()
                .zip(&bm)
                .map(|(a, b)| (a * n as f64 + b * m as f64) / (n + m) as f64)
                .collect()
        };
        let mut rows: Vec<Vec<f64>> = Vec::new();
        if n > 0 {
            for (k, s) in self.singular_values_.iter().enumerate() {
                rows.push(self.components_.row(k).iter().map(|v| v * s).collect());
            }
        }
        for r in x.rows_iter() {
            rows.push(r.iter().zip(&bm).map(|(a, b)| a - b).collect());
        }
        if n > 0 {
            let f = ((n * m) as f64 / (n + m) as f64).sqrt();
            rows.push(
                self.mean_
                    .iter()
                    .zip(&bm)
                    .map(|(a, b)| f * (a - b))
                    .collect(),
            );
        }
        let stacked = Matrix::from_rows(rows)?;
        let svd = linalg::svd(&stacked)?;
        let k = self.n_components.min(d).min(svd.s.len());
        self.components_ = Matrix::from_fn(k, d, |i, j| svd.vt.get(i, j));
        self.singular_values_ = svd.s[..k].to_vec();
        self.mean_ = new_mean;
        self.n_samples_seen_ = n + m;
        self.explained_variance_ = self
            .singular_values_
            .iter()
            .map(|s| s * s / (self.n_samples_seen_ - 1).max(1) as f64)
            .collect();
        Ok(())
    }
}
hyper_params!(IncrementalPCA, "IncrementalPCA"; n_components: usize, batch_size: usize);
impl Transformer for IncrementalPCA {
    fn name(&self) -> &'static str {
        "IncrementalPCA"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        self.n_samples_seen_ = 0;
        let bs = self.batch_size.max(self.n_components + 1);
        let mut start = 0;
        while start < x.nrows() {
            let end = (start + bs).min(x.nrows());
            self.partial_fit(&x.select_rows(&(start..end).collect::<Vec<_>>()))?;
            start = end;
        }
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted(&self.components_, x, "IncrementalPCA")?;
        center(x, &self.mean_).matmul(&self.components_.transpose())
    }
    fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        z.matmul(&self.components_)?.add_row_vector(&self.mean_)
    }
    estimator_common!(Transformer);
}

/// Truncated SVD (no centring; works on TF-IDF / sparse-like data). Uses the
/// randomised range finder (Halko et al.) with power iterations.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct TruncatedSVD {
    pub n_components: usize,
    pub n_iter: usize,
    pub random_state: Option<u64>,
    pub components_: Matrix,
    pub singular_values_: Vec<f64>,
    pub explained_variance_ratio_: Vec<f64>,
}
impl TruncatedSVD {
    pub fn new(n_components: usize) -> Self {
        TruncatedSVD {
            n_components,
            n_iter: 5,
            random_state: Some(0),
            components_: Matrix::zeros(0, 0),
            singular_values_: vec![],
            explained_variance_ratio_: vec![],
        }
    }
}
/// Randomised SVD: returns (U, s, Vᵀ) truncated to k.
pub fn randomized_svd(
    a: &Matrix,
    k: usize,
    n_oversamples: usize,
    n_iter: usize,
    rng: &mut Rng,
) -> Result<(Matrix, Vec<f64>, Matrix)> {
    let (_, n) = a.shape();
    let l = (k + n_oversamples).min(n).min(a.nrows());
    let omega = Matrix::from_fn(n, l, |_, _| rng.normal());
    let mut y = a.matmul(&omega)?;
    let at = if n_iter > 0 {
        a.transpose()
    } else {
        Matrix::zeros(0, 0)
    };
    for _ in 0..n_iter {
        let (q, _) = linalg::qr(&y)?;
        let z = at.matmul(&q)?;
        let (qz, _) = linalg::qr(&z)?;
        y = a.matmul(&qz)?;
    }
    let (q, _) = linalg::qr(&y)?;
    let b = q.transpose().matmul(a)?;
    let svd = linalg::svd(&b)?;
    let kk = k.min(svd.s.len());
    let u = q.matmul(&svd.u)?.select_cols(&(0..kk).collect::<Vec<_>>());
    let vt = Matrix::from_fn(kk, n, |i, j| svd.vt.get(i, j));
    Ok((u, svd.s[..kk].to_vec(), vt))
}
hyper_params!(TruncatedSVD, "TruncatedSVD"; n_components: usize, n_iter: usize, random_state: opt_u64);
impl Transformer for TruncatedSVD {
    fn name(&self) -> &'static str {
        "TruncatedSVD"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let mut rng = Rng::from_option(self.random_state);
        let (u, s, vt) = randomized_svd(x, self.n_components, 10, self.n_iter, &mut rng)?;
        let z = u.matmul(&Matrix::from_fn(s.len(), s.len(), |i, j| {
            if i == j {
                s[i]
            } else {
                0.0
            }
        }))?;
        let total_var: f64 = (0..x.ncols())
            .map(|j| dsml_numerical::stats::variance(&x.col(j), 0))
            .sum();
        self.explained_variance_ratio_ = (0..z.ncols())
            .map(|j| dsml_numerical::stats::variance(&z.col(j), 0) / total_var.max(1e-300))
            .collect();
        self.components_ = vt;
        self.singular_values_ = s;
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted(&self.components_, x, "TruncatedSVD")?;
        x.matmul(&self.components_.transpose())
    }
    fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        z.matmul(&self.components_)
    }
    estimator_common!(Transformer);
}

/// Kernel PCA (rbf / poly / sigmoid / linear / cosine).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct KernelPCA {
    pub n_components: usize,
    pub kernel: String,
    pub gamma: Option<f64>,
    pub degree: f64,
    pub coef0: f64,
    x_fit: Matrix,
    alphas: Matrix,
    lambdas: Vec<f64>,
    k_col_means: Vec<f64>,
    k_mean: f64,
}
impl KernelPCA {
    pub fn new(n_components: usize, kernel: &str) -> Self {
        KernelPCA {
            n_components,
            kernel: kernel.into(),
            gamma: None,
            degree: 3.0,
            coef0: 1.0,
            x_fit: Matrix::zeros(0, 0),
            alphas: Matrix::zeros(0, 0),
            lambdas: vec![],
            k_col_means: vec![],
            k_mean: 0.0,
        }
    }
    fn k(&self, a: &[f64], b: &[f64]) -> f64 {
        let g = self.gamma.unwrap_or(1.0 / a.len() as f64);
        let dot = dsml_core::simd::dot(a, b);
        match self.kernel.as_str() {
            "linear" => dot,
            "poly" => (g * dot + self.coef0).powf(self.degree),
            "sigmoid" => (g * dot + self.coef0).tanh(),
            "cosine" => dsml_core::matrix::cosine_similarity(a, b),
            _ => (-g * dsml_core::matrix::sq_euclidean(a, b)).exp(),
        }
    }
}
hyper_params!(KernelPCA, "KernelPCA"; n_components: usize, kernel: string, gamma: opt_f64, degree: f64, coef0: f64);
impl Transformer for KernelPCA {
    fn name(&self) -> &'static str {
        "KernelPCA"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let n = x.nrows();
        if n > 10_000 {
            return Err(DsmlError::resource("KernelPCA builds an n×n kernel; n > 10000 — subsample or use Nystroem-style approximation"));
        }
        let mut k = Matrix::zeros(n, n);
        dsml_core::parallel::par_chunks_mut(k.as_mut_slice(), n, |i, row| {
            for (j, v) in row.iter_mut().enumerate() {
                *v = self.k(x.row(i), x.row(j));
            }
        });
        // the kernel is symmetric, so column means equal row means
        let cm: Vec<f64> = (0..n)
            .map(|i| k.row(i).iter().sum::<f64>() / n as f64)
            .collect();
        let tm = cm.iter().sum::<f64>() / n as f64;
        for i in 0..n {
            for j in 0..n {
                k.set(i, j, k.get(i, j) - cm[i] - cm[j] + tm);
            }
        }
        let m = self.n_components.min(n);
        // rbf, linear and cosine kernels are positive semi-definite (and stay so once
        // centred), so only the top m eigenpairs need computing; poly and sigmoid
        // kernels can be indefinite and take the full decomposition
        let (vals, vecs) = if !matches!(self.kernel.as_str(), "poly" | "sigmoid") {
            linalg::eigh_largest_psd(&k, m)?
        } else {
            linalg::eigh(&k)?
        };
        self.lambdas = vals[..m].to_vec();
        self.alphas = Matrix::from_fn(n, m, |i, j| vecs.get(i, j) / vals[j].max(1e-12).sqrt());
        self.x_fit = x.clone();
        self.k_col_means = cm;
        self.k_mean = tm;
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        if self.x_fit.nrows() == 0 {
            return Err(DsmlError::not_fitted("KernelPCA"));
        }
        let n = self.x_fit.nrows();
        let mut kx = Matrix::from_fn(x.nrows(), n, |i, j| self.k(x.row(i), self.x_fit.row(j)));
        for i in 0..x.nrows() {
            let rm = kx.row(i).iter().sum::<f64>() / n as f64;
            for j in 0..n {
                kx.set(i, j, kx.get(i, j) - self.k_col_means[j] - rm + self.k_mean);
            }
        }
        kx.matmul(&self.alphas)
    }
    estimator_common!(Transformer);
}

/// FastICA (parallel, logcosh non-linearity) with whitening.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct FastICA {
    pub n_components: usize,
    pub max_iter: usize,
    pub tol: f64,
    pub random_state: Option<u64>,
    pub mixing_: Matrix,
    unmixing: Matrix,
    mean: Vec<f64>,
}
impl FastICA {
    pub fn new(n_components: usize) -> Self {
        FastICA {
            n_components,
            max_iter: 400,
            tol: 1e-5,
            random_state: Some(0),
            mixing_: Matrix::zeros(0, 0),
            unmixing: Matrix::zeros(0, 0),
            mean: vec![],
        }
    }
}
fn sym_decorrelate(w: &Matrix) -> Result<Matrix> {
    // W ← (W Wᵀ)^{-1/2} W
    let (vals, vecs) = linalg::eigh(&w.matmul(&w.transpose())?)?;
    let d = Matrix::from_fn(vals.len(), vals.len(), |i, j| {
        if i == j {
            1.0 / vals[i].max(1e-15).sqrt()
        } else {
            0.0
        }
    });
    vecs.matmul(&d)?.matmul(&vecs.transpose())?.matmul(w)
}
hyper_params!(FastICA, "FastICA"; n_components: usize, max_iter: usize, tol: f64, random_state: opt_u64);
impl Transformer for FastICA {
    fn name(&self) -> &'static str {
        "FastICA"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        let mut pca = PCA::new(self.n_components);
        pca.whiten = true;
        pca.fit(x, None)?;
        let z = pca.transform(x)?; // n × k whitened
        let (n, k) = z.shape();
        let mut rng = Rng::from_option(self.random_state);
        let mut w = sym_decorrelate(&Matrix::from_fn(k, k, |_, _| rng.normal()))?;
        // one fused pass over fixed row blocks (parallel, deterministic): for each
        // row g = tanh(W z), accumulating Σ g zᵀ and Σ (1 − g²)
        const BLOCK: usize = 8192;
        let threads = dsml_core::parallel::default_threads();
        let zs = z.as_slice();
        for _ in 0..self.max_iter {
            let parts = dsml_core::parallel::par_range(n.div_ceil(BLOCK), threads, |b| {
                let mut gz = vec![0.0; k * k];
                let mut gp = vec![0.0; k];
                for i in b * BLOCK..((b + 1) * BLOCK).min(n) {
                    let zi = &zs[i * k..(i + 1) * k];
                    for c in 0..k {
                        let g = dsml_core::simd::dot(w.row(c), zi).tanh();
                        gp[c] += 1.0 - g * g;
                        for (acc, zj) in gz[c * k..(c + 1) * k].iter_mut().zip(zi) {
                            *acc += g * zj;
                        }
                    }
                }
                (gz, gp)
            });
            let (mut gz, mut gp) = (vec![0.0; k * k], vec![0.0; k]);
            for (pz, pp) in &parts {
                gz.iter_mut().zip(pz).for_each(|(a, b)| *a += b);
                gp.iter_mut().zip(pp).for_each(|(a, b)| *a += b);
            }
            let inv_n = 1.0 / n as f64;
            let nw = Matrix::from_fn(k, k, |c, j| {
                gz[c * k + j] * inv_n - gp[c] * inv_n * w.get(c, j)
            });
            let nw = sym_decorrelate(&nw)?;
            let lim = (0..k)
                .map(|c| (dsml_core::simd::dot(nw.row(c), w.row(c)).abs() - 1.0).abs())
                .fold(0.0, f64::max);
            w = nw;
            if lim < self.tol {
                break;
            }
        }
        // full unmixing: W · whitening
        let mut white = pca.components_.clone();
        for (r, e) in pca.explained_variance_.iter().enumerate() {
            white
                .row_mut(r)
                .iter_mut()
                .for_each(|v| *v /= e.sqrt().max(1e-12));
        }
        self.unmixing = w.matmul(&white)?;
        self.mixing_ = linalg::pinv(&self.unmixing, None)?;
        self.mean = pca.mean_;
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted(&self.unmixing, x, "FastICA")?;
        center(x, &self.mean).matmul(&self.unmixing.transpose())
    }
    fn inverse_transform(&self, s: &Matrix) -> Result<Matrix> {
        s.matmul(&self.mixing_.transpose())?
            .add_row_vector(&self.mean)
    }
    estimator_common!(Transformer);
}

/// Non-negative matrix factorisation X ≈ W H (HALS coordinate descent, Frobenius loss).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct NMF {
    pub n_components: usize,
    pub max_iter: usize,
    pub tol: f64,
    pub random_state: Option<u64>,
    pub components_: Matrix,
    pub reconstruction_err_: f64,
}
impl NMF {
    pub fn new(n_components: usize) -> Self {
        NMF {
            n_components,
            max_iter: 200,
            tol: 1e-4,
            random_state: Some(0),
            components_: Matrix::zeros(0, 0),
            reconstruction_err_: 0.0,
        }
    }
    /// `W` for fixed `H` (non-negative least squares by HALS sweeps on `Wᵀ`).
    fn solve_w(&self, x: &Matrix, h: &Matrix, rng: &mut Rng) -> Result<Matrix> {
        let k = h.nrows();
        let scale = (x.as_slice().iter().sum::<f64>() / x.len().max(1) as f64 / k.max(1) as f64)
            .sqrt()
            .max(1e-6);
        let w0 = Matrix::from_fn(x.nrows(), k, |_, _| scale * rng.next_f64() + 1e-3);
        let mut wt = w0.transpose();
        let hht = gram_rows(h);
        let hxt = h.matmul(&x.transpose())?; // k × n
        for _ in 0..200 {
            if hals_rows(&mut wt, &hht, &hxt) < 1e-8 {
                break;
            }
        }
        Ok(wt.transpose())
    }
}
hyper_params!(NMF, "NMF"; n_components: usize, max_iter: usize, tol: f64, random_state: opt_u64);

/// `F Fᵀ` for a short, wide `F` (k × m): k² contiguous dot products.
fn gram_rows(f: &Matrix) -> Matrix {
    let k = f.nrows();
    let mut g = Matrix::zeros(k, k);
    for r in 0..k {
        for q in r..k {
            let v = dsml_core::simd::dot(f.row(r), f.row(q));
            g.set(r, q, v);
            g.set(q, r, v);
        }
    }
    g
}

/// One HALS sweep (Cichocki & Phan, 2009) over the rows of the factor `f` (k × m),
/// minimising ½‖X − AᵀF‖² for fixed A, given `g = AAᵀ` (k × k) and `b = AX` (k × m):
/// `f[r] = max(0, f[r] + (b[r] − Σ_q g[r,q] f[q]) / g[r,r])`, rows updated in place.
/// Returns the largest change relative to the largest entry.
fn hals_rows(f: &mut Matrix, g: &Matrix, b: &Matrix) -> f64 {
    let (k, m) = f.shape();
    let mut num = vec![0.0; m];
    let (mut max_change, mut max_val) = (0.0f64, 0.0f64);
    for r in 0..k {
        let grr = g.get(r, r);
        if grr <= 1e-12 {
            continue;
        }
        num.copy_from_slice(b.row(r));
        for q in 0..k {
            let grq = g.get(r, q);
            if grq != 0.0 {
                for (nv, fv) in num.iter_mut().zip(f.row(q)) {
                    *nv -= grq * fv;
                }
            }
        }
        for (fv, nv) in f.row_mut(r).iter_mut().zip(&num) {
            let new = (*fv + nv / grr).max(0.0);
            max_change = max_change.max((new - *fv).abs());
            max_val = max_val.max(new);
            *fv = new;
        }
    }
    max_change / max_val.max(1e-300)
}

impl Transformer for NMF {
    fn name(&self) -> &'static str {
        "NMF"
    }
    /// HALS coordinate descent — scikit-learn's default `cd` solver is the same
    /// family; it converges in far fewer passes than multiplicative updates.
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        if x.as_slice().iter().any(|v| *v < 0.0) {
            return Err(DsmlError::invalid("NMF requires non-negative input"));
        }
        let mut rng = Rng::from_option(self.random_state);
        let k = self.n_components;
        let scale = (x.as_slice().iter().sum::<f64>() / x.len() as f64 / k as f64)
            .sqrt()
            .max(1e-6);
        let w = Matrix::from_fn(x.nrows(), k, |_, _| scale * rng.next_f64() + 1e-3);
        let mut h = Matrix::from_fn(k, x.ncols(), |_, _| scale * rng.next_f64() + 1e-3);
        let mut wt = w.transpose(); // k × n: W kept transposed so its rows are contiguous
        let xt = x.transpose();
        let x_norm2 = x.as_slice().iter().map(|v| v * v).sum::<f64>();
        // stop as scikit-learn does: when ten iterations improve the error by less than
        // `tol` relative to the error at the first check
        let (mut prev, mut first) = (f64::INFINITY, None::<f64>);
        for it in 0..self.max_iter {
            // H given W: g = WᵀW, b = WᵀX
            let wtx = wt.matmul(x)?;
            hals_rows(&mut h, &gram_rows(&wt), &wtx);
            // W given H, on Wᵀ: g = HHᵀ, b = HXᵀ
            let hht = gram_rows(&h);
            hals_rows(&mut wt, &hht, &h.matmul(&xt)?);
            if it % 10 == 0 || it + 1 == self.max_iter {
                // ‖X − WH‖² = ‖X‖² − 2⟨WᵀX, H⟩ + ⟨WᵀW, HHᵀ⟩, without forming WH
                let wtx = wt.matmul(x)?;
                let cross: f64 = wtx
                    .as_slice()
                    .iter()
                    .zip(h.as_slice())
                    .map(|(a, b)| a * b)
                    .sum();
                let quad: f64 = gram_rows(&wt)
                    .as_slice()
                    .iter()
                    .zip(hht.as_slice())
                    .map(|(a, b)| a * b)
                    .sum();
                let err = (x_norm2 - 2.0 * cross + quad).max(0.0).sqrt();
                let err0 = *first.get_or_insert(err);
                let done = it > 0 && (prev - err) / err0.max(1e-12) < self.tol;
                prev = err;
                if done {
                    break;
                }
            }
        }
        self.components_ = h;
        self.reconstruction_err_ = prev;
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted(&self.components_, x, "NMF")?;
        let mut rng = Rng::from_option(self.random_state);
        self.solve_w(x, &self.components_, &mut rng)
    }
    fn inverse_transform(&self, w: &Matrix) -> Result<Matrix> {
        w.matmul(&self.components_)
    }
    estimator_common!(Transformer);
}

/// Factor analysis (EM / iterated principal factors) with per-feature noise variances.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct FactorAnalysis {
    pub n_components: usize,
    pub max_iter: usize,
    pub components_: Matrix,
    pub noise_variance_: Vec<f64>,
    mean: Vec<f64>,
}
impl FactorAnalysis {
    pub fn new(n_components: usize) -> Self {
        FactorAnalysis {
            n_components,
            max_iter: 200,
            components_: Matrix::zeros(0, 0),
            noise_variance_: vec![],
            mean: vec![],
        }
    }
}
hyper_params!(FactorAnalysis, "FactorAnalysis"; n_components: usize, max_iter: usize);
impl Transformer for FactorAnalysis {
    fn name(&self) -> &'static str {
        "FactorAnalysis"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let d = x.ncols();
        let k = self.n_components.min(d);
        self.mean = x.col_means();
        let s = dsml_numerical::stats::covariance_matrix(x)?;
        let mut psi: Vec<f64> = (0..d).map(|i| s.get(i, i) * 0.5 + 1e-6).collect();
        let mut l = Matrix::zeros(d, k);
        for _ in 0..self.max_iter {
            // reduced correlation: Ψ^{-1/2} S Ψ^{-1/2}
            let sq: Vec<f64> = psi.iter().map(|p| p.sqrt()).collect();
            let m = Matrix::from_fn(d, d, |i, j| s.get(i, j) / (sq[i] * sq[j]));
            let (vals, vecs) = linalg::eigh(&m)?;
            l = Matrix::from_fn(d, k, |i, j| {
                sq[i] * vecs.get(i, j) * (vals[j] - 1.0).max(0.0).sqrt()
            });
            let new_psi: Vec<f64> = (0..d)
                .map(|i| (s.get(i, i) - (0..k).map(|j| l.get(i, j).powi(2)).sum::<f64>()).max(1e-6))
                .collect();
            let ch = new_psi
                .iter()
                .zip(&psi)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            psi = new_psi;
            if ch < 1e-8 {
                break;
            }
        }
        self.components_ = l.transpose();
        self.noise_variance_ = psi;
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted(&self.components_, x, "FactorAnalysis")?;
        // posterior mean of factors: (I + Lᵀ Ψ⁻¹ L)⁻¹ Lᵀ Ψ⁻¹ (x − μ)
        let k = self.components_.nrows();
        let d = self.components_.ncols();
        let lt_pinv = Matrix::from_fn(k, d, |i, j| {
            self.components_.get(i, j) / self.noise_variance_[j]
        });
        let mut m = lt_pinv.matmul(&self.components_.transpose())?;
        for i in 0..k {
            m.set(i, i, m.get(i, i) + 1.0);
        }
        let proj = linalg::inverse(&m)?.matmul(&lt_pinv)?;
        center(x, &self.mean).matmul(&proj.transpose())
    }
    estimator_common!(Transformer);
}

// ================================================================ Manifold learning
/// Exact t-SNE (O(n²)); suitable for up to a few thousand points.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct TSNE {
    pub n_components: usize,
    pub perplexity: f64,
    pub learning_rate: f64,
    pub max_iter: usize,
    pub early_exaggeration: f64,
    pub random_state: Option<u64>,
    pub kl_divergence_: f64,
}
impl Default for TSNE {
    fn default() -> Self {
        TSNE {
            n_components: 2,
            perplexity: 30.0,
            learning_rate: 200.0,
            max_iter: 1000,
            early_exaggeration: 12.0,
            random_state: Some(0),
            kl_divergence_: 0.0,
        }
    }
}
impl TSNE {
    pub fn fit_transform(&mut self, x: &Matrix) -> Result<Matrix> {
        dsml_core::validation::check_finite(x, "X")?;
        let n = x.nrows();
        if n > 5000 {
            return Err(DsmlError::resource(
                "exact t-SNE is O(n²); n > 5000 — reduce with PCA / subsample first",
            ));
        }
        let perp = self.perplexity.min((n - 1) as f64 / 3.0).max(1.0);
        use dsml_core::parallel::par_chunks_mut;
        let mut d2 = Matrix::zeros(n, n);
        par_chunks_mut(d2.as_mut_slice(), n, |i, row| {
            for (j, v) in row.iter_mut().enumerate() {
                *v = dsml_core::matrix::sq_euclidean(x.row(i), x.row(j));
            }
        });
        // conditional P with binary search on beta for target entropy (rows in parallel)
        let target = perp.ln();
        let mut p = Matrix::zeros(n, n);
        par_chunks_mut(p.as_mut_slice(), n, |i, prow| {
            let (mut lo, mut hi, mut beta) = (0.0, f64::INFINITY, 1.0);
            for _ in 0..100 {
                let mut sum = 0.0;
                let mut h = 0.0;
                for j in 0..n {
                    if i != j {
                        let v = (-d2.get(i, j) * beta).exp();
                        sum += v;
                        h += beta * d2.get(i, j) * v;
                    }
                }
                let entropy = sum.max(1e-300).ln() + h / sum.max(1e-300);
                if (entropy - target).abs() < 1e-5 {
                    break;
                }
                if entropy > target {
                    lo = beta;
                    beta = if hi.is_infinite() {
                        beta * 2.0
                    } else {
                        (beta + hi) / 2.0
                    };
                } else {
                    hi = beta;
                    beta = (beta + lo) / 2.0;
                }
            }
            let row: Vec<f64> = (0..n)
                .map(|j| {
                    if i == j {
                        0.0
                    } else {
                        (-d2.get(i, j) * beta).exp()
                    }
                })
                .collect();
            let s: f64 = row.iter().sum::<f64>().max(1e-300);
            for (pv, rv) in prow.iter_mut().zip(&row) {
                *pv = rv / s;
            }
        });
        let p = Matrix::from_fn(n, n, |i, j| {
            ((p.get(i, j) + p.get(j, i)) / (2.0 * n as f64)).max(1e-12)
        });
        let mut rng = Rng::from_option(self.random_state);
        let dim = self.n_components;
        let mut y = Matrix::from_fn(n, dim, |_, _| 1e-4 * rng.normal());
        let mut upd = Matrix::zeros(n, dim);
        let mut gains = Matrix::filled(n, dim, 1.0);
        // Student-t kernel rows, reused every iteration; slot n of each row holds its sum
        let w = n + 1;
        let mut num = vec![0.0; n * w];
        for it in 0..self.max_iter {
            let exag = if it < 250 {
                self.early_exaggeration
            } else {
                1.0
            };
            let mom = if it < 250 { 0.5 } else { 0.8 };
            let ys = y.as_slice();
            par_chunks_mut(&mut num, w, |i, row| {
                let yi = &ys[i * dim..(i + 1) * dim];
                let mut sum = 0.0;
                for (j, v) in row[..n].iter_mut().enumerate() {
                    *v = if j == i {
                        0.0
                    } else {
                        1.0 / (1.0
                            + dsml_core::matrix::sq_euclidean(yi, &ys[j * dim..(j + 1) * dim]))
                    };
                    sum += *v;
                }
                row[n] = sum;
            });
            let qsum: f64 = (0..n).map(|i| num[i * w + n]).sum();
            let mut grad = Matrix::zeros(n, dim);
            let (num_ref, p_ref) = (&num, &p);
            par_chunks_mut(grad.as_mut_slice(), dim, |i, gi| {
                let (nrow, prow) = (&num_ref[i * w..i * w + n], p_ref.row(i));
                let yi = &ys[i * dim..(i + 1) * dim];
                for j in 0..n {
                    if j == i {
                        continue;
                    }
                    let q = (nrow[j] / qsum).max(1e-12);
                    let m = 4.0 * (exag * prow[j] - q) * nrow[j];
                    for (c, g) in gi.iter_mut().enumerate() {
                        *g += m * (yi[c] - ys[j * dim + c]);
                    }
                }
            });
            for i in 0..n {
                for c in 0..dim {
                    let g = grad.get(i, c);
                    let same = (g > 0.0) == (upd.get(i, c) > 0.0);
                    let ng = if same {
                        (gains.get(i, c) * 0.8).max(0.01)
                    } else {
                        gains.get(i, c) + 0.2
                    };
                    gains.set(i, c, ng);
                    let u = mom * upd.get(i, c) - self.learning_rate * ng * g;
                    upd.set(i, c, u);
                    y.set(i, c, y.get(i, c) + u);
                }
            }
            let mean = y.col_means();
            y = center(&y, &mean);
            if it == self.max_iter - 1 {
                self.kl_divergence_ = (0..n)
                    .flat_map(|i| (0..n).map(move |j| (i, j)))
                    .filter(|(i, j)| i != j)
                    .map(|(i, j)| {
                        p.get(i, j) * (p.get(i, j) / (num[i * w + j] / qsum).max(1e-12)).ln()
                    })
                    .sum();
            }
        }
        Ok(y)
    }
}

/// Classical (Torgerson) multidimensional scaling from a distance matrix.
pub fn classical_mds(dist: &Matrix, n_components: usize) -> Result<Matrix> {
    let n = dist.nrows();
    let d2 = dist.map(|v| v * v);
    let rm: Vec<f64> = (0..n)
        .map(|i| d2.row(i).iter().sum::<f64>() / n as f64)
        .collect();
    let tm = rm.iter().sum::<f64>() / n as f64;
    let b = Matrix::from_fn(n, n, |i, j| -0.5 * (d2.get(i, j) - rm[i] - rm[j] + tm));
    let (vals, vecs) = linalg::eigh(&b)?;
    Ok(Matrix::from_fn(n, n_components.min(n), |i, j| {
        vecs.get(i, j) * vals[j].max(0.0).sqrt()
    }))
}

/// Isomap: geodesic distances on a kNN graph (Floyd–Warshall) + classical MDS.
pub fn isomap(x: &Matrix, n_neighbors: usize, n_components: usize) -> Result<Matrix> {
    let n = x.nrows();
    if n > 3000 {
        return Err(DsmlError::resource(
            "Isomap uses O(n³) shortest paths; n > 3000",
        ));
    }
    let mut nn = NearestNeighbors::new("euclidean");
    nn.fit(x)?;
    let mut g = Matrix::filled(n, n, f64::INFINITY);
    for i in 0..n {
        g.set(i, i, 0.0);
    }
    for (i, nb) in nn.kneighbors(x, n_neighbors, true)?.iter().enumerate() {
        for (d, j) in nb {
            g.set(i, *j, *d);
            g.set(*j, i, *d);
        }
    }
    for k in 0..n {
        for i in 0..n {
            let gik = g.get(i, k);
            if gik.is_infinite() {
                continue;
            }
            for j in 0..n {
                let v = gik + g.get(k, j);
                if v < g.get(i, j) {
                    g.set(i, j, v);
                }
            }
        }
    }
    if g.as_slice().iter().any(|v| v.is_infinite()) {
        return Err(DsmlError::invalid(
            "Isomap: the neighbourhood graph is disconnected; increase n_neighbors",
        ));
    }
    classical_mds(&g, n_components)
}

/// Locally linear embedding (standard LLE).
pub fn locally_linear_embedding(
    x: &Matrix,
    n_neighbors: usize,
    n_components: usize,
    reg: f64,
) -> Result<Matrix> {
    let n = x.nrows();
    let mut nn = NearestNeighbors::new("euclidean");
    nn.fit(x)?;
    let nb = nn.kneighbors(x, n_neighbors, true)?;
    let mut w = Matrix::zeros(n, n);
    for i in 0..n {
        let idx: Vec<usize> = nb[i].iter().map(|p| p.1).collect();
        let k = idx.len();
        let z = Matrix::from_fn(k, x.ncols(), |a, c| x.get(idx[a], c) - x.get(i, c));
        let mut c = z.matmul(&z.transpose())?;
        let tr: f64 = c.diag().iter().sum();
        for a in 0..k {
            c.set(a, a, c.get(a, a) + reg * tr.max(1e-12));
        }
        let wv = linalg::solve(&c, &vec![1.0; k])?;
        let s: f64 = wv.iter().sum();
        for (a, &j) in idx.iter().enumerate() {
            w.set(i, j, wv[a] / s);
        }
    }
    let iw = Matrix::from_fn(n, n, |i, j| f64::from(i == j) - w.get(i, j));
    let m = iw.transpose().matmul(&iw)?;
    let (vals, vecs) = linalg::eigh(&m)?;
    // smallest eigenvalues are at the end (descending order); skip the constant one
    let order: Vec<usize> = (0..n).rev().collect();
    let _ = vals;
    Ok(Matrix::from_fn(n, n_components, |i, j| {
        vecs.get(i, order[j + 1])
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pca_family() {
        let mut rng = Rng::new(0);
        // data on a 2D plane embedded in 5D
        let base = Matrix::from_fn(200, 2, |_, _| rng.normal());
        let mix = Matrix::from_fn(2, 5, |_, _| rng.normal());
        let x = base
            .matmul(&mix)
            .unwrap()
            .add_row_vector(&[1.0, 2.0, 3.0, 4.0, 5.0])
            .unwrap();
        let mut p = PCA::with_variance(0.999);
        let z = p.fit_transform(&x, None).unwrap();
        assert_eq!(z.ncols(), 2);
        assert!(p.inverse_transform(&z).unwrap().approx_eq(&x, 1e-8));
        let mut ip = IncrementalPCA::new(2);
        ip.batch_size = 50;
        ip.fit(&x, None).unwrap();
        assert!(ip
            .inverse_transform(&ip.transform(&x).unwrap())
            .unwrap()
            .approx_eq(&x, 1e-6));
        let mut t = TruncatedSVD::new(3);
        t.fit(&x, None).unwrap();
        assert!(t.explained_variance_ratio_.iter().sum::<f64>() > 0.9);
        let mut w = PCA::new(2);
        w.whiten = true;
        let zw = w.fit_transform(&x, None).unwrap();
        assert!((dsml_numerical::stats::variance(&zw.col(0), 1) - 1.0).abs() < 1e-9);
        let mut kp = KernelPCA::new(2, "rbf");
        assert_eq!(kp.fit_transform(&x, None).unwrap().shape(), (200, 2));
        let fa = FactorAnalysis::new(2).box_clone();
        assert_eq!(fa.name(), "FactorAnalysis");
    }
    #[test]
    fn ica_unmixes_and_nmf_factorises() {
        let n = 2000;
        let s1: Vec<f64> = (0..n).map(|i| (i as f64 * 0.05).sin()).collect();
        let s2: Vec<f64> = (0..n)
            .map(|i| if (i / 37) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let x = Matrix::from_fn(n, 2, |i, c| {
            if c == 0 {
                s1[i] + 0.5 * s2[i]
            } else {
                0.3 * s1[i] + s2[i]
            }
        });
        let mut ica = FastICA::new(2);
        let s = ica.fit_transform(&x, None).unwrap();
        let corr = |a: &[f64], b: &[f64]| dsml_numerical::stats::pearson(a, b).abs();
        let c0 = corr(&s.col(0), &s1).max(corr(&s.col(1), &s1));
        let c1 = corr(&s.col(0), &s2).max(corr(&s.col(1), &s2));
        assert!(c0 > 0.95 && c1 > 0.95, "{c0} {c1}");
        let mut rng = Rng::new(1);
        let w = Matrix::from_fn(50, 3, |_, _| rng.next_f64());
        let h = Matrix::from_fn(3, 8, |_, _| rng.next_f64());
        let v = w.matmul(&h).unwrap();
        let mut nmf = NMF::new(3);
        nmf.fit(&v, None).unwrap();
        assert!(
            nmf.reconstruction_err_ / v.frobenius_norm() < 0.05,
            "{}",
            nmf.reconstruction_err_
        );
        let mut fa = FactorAnalysis::new(1);
        assert_eq!(fa.fit_transform(&v, None).unwrap().ncols(), 1);
    }
    #[test]
    fn manifold() {
        let mut rng = Rng::new(3);
        let x = Matrix::from_fn(90, 5, |r, _| rng.normal() * 0.3 + (r % 3) as f64 * 5.0);
        let mut t = TSNE {
            max_iter: 300,
            perplexity: 10.0,
            ..Default::default()
        };
        let y = t.fit_transform(&x).unwrap();
        // clusters remain separated in the embedding
        let mean = |c: usize| {
            let idx: Vec<usize> = (0..90).filter(|i| i % 3 == c).collect();
            y.select_rows(&idx).col_means()
        };
        let (m0, m1) = (mean(0), mean(1));
        assert!(dsml_core::matrix::euclidean(&m0, &m1) > 1.0);
        let iso = isomap(
            &x.select_rows(&(0..30).map(|i| i * 3).collect::<Vec<_>>()),
            8,
            2,
        )
        .unwrap();
        assert_eq!(iso.shape(), (30, 2));
        let swiss = Matrix::from_fn(100, 3, |r, c| {
            let t = r as f64 * 0.1;
            match c {
                0 => t.cos() * t,
                1 => t.sin() * t,
                _ => (r % 5) as f64 * 0.1,
            }
        });
        assert_eq!(
            locally_linear_embedding(&swiss, 10, 2, 1e-3)
                .unwrap()
                .shape(),
            (100, 2)
        );
    }
}
