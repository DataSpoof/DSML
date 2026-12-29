//! Matrix decomposition / dimensionality reduction: PCA (with whitening and
//! explained variance), IncrementalPCA, TruncatedSVD (randomised), KernelPCA,
//! FastICA, NMF, FactorAnalysis — plus manifold learning: t-SNE, classical MDS,
//! Isomap and locally linear embedding.

use crate::neighbors::NearestNeighbors;
use dsml_core::{DsmlError, Matrix, Result, Rng, Transformer};
use dsml_numerical::linalg;

fn center(x: &Matrix, mean: &[f64]) -> Matrix {
    let mut out = x.clone();
    dsml_core::simd::vectorize(|| {
        for row in out.as_mut_slice().chunks_exact_mut(mean.len().max(1)) {
            for (v, m) in row.iter_mut().zip(mean) {
                *v -= m;
            }
        }
    });
    out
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
impl PCA {
    /// Fit and return the centred data.
    fn fit_centred(&mut self, x: &Matrix) -> Result<Matrix> {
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
        Ok(xc)
    }
    /// Project centred data onto the components.
    fn project(&self, xc: &Matrix) -> Result<Matrix> {
        let mut z = xc.matmul(&self.components_.transpose())?;
        if self.whiten {
            for r in 0..z.nrows() {
                for (v, e) in z.row_mut(r).iter_mut().zip(&self.explained_variance_) {
                    *v /= e.sqrt().max(1e-12);
                }
            }
        }
        Ok(z)
    }
}
impl Transformer for PCA {
    fn name(&self) -> &'static str {
        "PCA"
    }
    fn fit(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<()> {
        self.fit_centred(x).map(|_| ())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check_fitted(&self.components_, x, "PCA")?;
        self.project(&center(x, &self.mean_))
    }
    fn fit_transform(&mut self, x: &Matrix, _y: Option<&[f64]>) -> Result<Matrix> {
        let xc = self.fit_centred(x)?;
        self.project(&xc)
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
        self.merge(&Self::reduce(x))
    }
    /// The number of rows and the means of a batch, and the triangular factor of its centred
    /// rows, which stands in for them in the SVD.
    fn reduce(x: &Matrix) -> (usize, Vec<f64>, Matrix) {
        let means = x.col_means();
        let r = linalg::qr_r(&center(x, &means));
        (x.nrows(), means, r)
    }
    fn merge(&mut self, (m, bm, r): &(usize, Vec<f64>, Matrix)) -> Result<()> {
        let (m, d) = (*m, bm.len());
        let n = self.n_samples_seen_;
        let new_mean: Vec<f64> = if n == 0 {
            bm.clone()
        } else {
            self.mean_
                .iter()
                .zip(bm)
                .map(|(a, b)| (a * n as f64 + b * m as f64) / (n + m) as f64)
                .collect()
        };
        let mut rows: Vec<Vec<f64>> = Vec::new();
        if n > 0 {
            for (k, s) in self.singular_values_.iter().enumerate() {
                rows.push(self.components_.row(k).iter().map(|v| v * s).collect());
            }
        }
        rows.extend(r.rows_iter().map(<[f64]>::to_vec));
        if n > 0 {
            let f = ((n * m) as f64 / (n + m) as f64).sqrt();
            let shift = self.mean_.iter().zip(bm);
            rows.push(shift.map(|(a, b)| f * (a - b)).collect());
        }
        let svd = linalg::svd(&Matrix::from_rows(rows)?)?;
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
        dsml_core::validation::check_finite(x, "X")?;
        // the batches are reduced in parallel and merged in order
        let threads = dsml_core::parallel::default_threads();
        let batches = dsml_core::parallel::par_range(x.nrows().div_ceil(bs), threads, |b| {
            let rows: Vec<usize> = (b * bs..((b + 1) * bs).min(x.nrows())).collect();
            Self::reduce(&x.select_rows(&rows))
        });
        for b in &batches {
            self.merge(b)?;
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
    if l == n {
        // the sample would span all columns: compute the exact decomposition instead
        let svd = linalg::svd(&tall_r(a))?;
        let kk = k.min(svd.s.len());
        let vt = Matrix::from_fn(kk, n, |i, j| svd.vt.get(i, j));
        // u = A v / s, orthonormalised again for the directions with tiny singular values
        let (mut u, r) = tall_qr(&a.matmul(&vt.transpose())?)?;
        for i in 0..u.nrows() {
            for (j, v) in u.row_mut(i).iter_mut().enumerate() {
                *v *= if r.get(j, j) < 0.0 { -1.0 } else { 1.0 };
            }
        }
        return Ok((u, svd.s[..kk].to_vec(), vt));
    }
    let omega = Matrix::from_fn(n, l, |_, _| rng.normal());
    let mut y = a.matmul(&omega)?;
    for _ in 0..n_iter {
        let (q, _) = tall_qr(&y)?;
        let z = crate::common::cross_product(a, &q);
        let (qz, _) = linalg::qr(&z)?;
        y = a.matmul(&qz)?;
    }
    let (q, _) = tall_qr(&y)?;
    let b = crate::common::cross_product(&q, a);
    let svd = linalg::svd(&b)?;
    let kk = k.min(svd.s.len());
    let u = q.matmul(&svd.u)?.select_cols(&(0..kk).collect::<Vec<_>>());
    let vt = Matrix::from_fn(kk, n, |i, j| svd.vt.get(i, j));
    Ok((u, svd.s[..kk].to_vec(), vt))
}

/// Rows per block for the QR of a tall matrix with `n` columns.
fn tall_block(n: usize) -> usize {
    (8 * n).max(4096)
}
/// The triangular factors of blocks of rows, stacked: the same `AᵀA`, singular values and right
/// singular vectors as `A`, with far fewer rows.
fn tall_r(a: &Matrix) -> Matrix {
    let (m, n) = a.shape();
    let block = tall_block(n);
    if m <= 2 * block {
        return linalg::qr_r(a);
    }
    let threads = crate::common::threads_for(m * n);
    let parts = dsml_core::parallel::par_range(m.div_ceil(block), threads, |b| {
        let rows: Vec<usize> = (b * block..((b + 1) * block).min(m)).collect();
        linalg::qr_r(&a.select_rows(&rows))
    });
    let rows = parts
        .iter()
        .flat_map(|r| r.rows_iter().map(<[f64]>::to_vec));
    tall_r(&Matrix::from_rows(rows.collect()).expect("equal row lengths"))
}
/// Thin QR; tall matrices are factored in blocks of rows on all cores, then the stacked
/// triangular factors.
fn tall_qr(a: &Matrix) -> Result<(Matrix, Matrix)> {
    let (m, n) = a.shape();
    let block = tall_block(n);
    if m <= 2 * block || n == 0 {
        return linalg::qr(a);
    }
    let threads = crate::common::threads_for(m * n);
    // equal blocks, so that each has at least n rows
    let blocks = m / block;
    let start = |b: usize| b * m / blocks;
    let parts = dsml_core::parallel::par_range(blocks, threads, |b| {
        let rows: Vec<usize> = (start(b)..start(b + 1)).collect();
        linalg::qr(&a.select_rows(&rows))
    });
    let parts: Vec<(Matrix, Matrix)> = parts.into_iter().collect::<Result<_>>()?;
    let rows = parts
        .iter()
        .flat_map(|(_, r)| r.rows_iter().map(<[f64]>::to_vec));
    let (q, r) = tall_qr(&Matrix::from_rows(rows.collect())?)?;
    let qs = dsml_core::parallel::par_range(blocks, threads, |b| {
        let rows: Vec<usize> = (b * n..(b + 1) * n).collect();
        parts[b].0.matmul_serial(&q.select_rows(&rows))
    });
    let mut data = Vec::with_capacity(m * n);
    for q in qs {
        data.extend_from_slice(q?.as_slice());
    }
    Ok((Matrix::from_vec(m, n, data)?, r))
}

/// Population variance of every column.
fn column_variances(x: &Matrix) -> Vec<f64> {
    let (n, d) = x.shape();
    let sums = |mean: &[f64], power: i32| {
        crate::common::sum_blocks(n, d, 4 * n * d, |rows, sums| {
            for i in rows {
                for ((s, v), m) in sums.iter_mut().zip(x.row(i)).zip(mean) {
                    *s += (v - m).powi(power);
                }
            }
        })
        .into_iter()
        .map(|s| s / n as f64)
        .collect::<Vec<f64>>()
    };
    let mean = sums(&vec![0.0; d], 1);
    sums(&mean, 2)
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
        // the variances of the projected data u · diag(s)
        let total_var: f64 = column_variances(x).iter().sum();
        self.explained_variance_ratio_ = column_variances(&u)
            .iter()
            .zip(&s)
            .map(|(v, s)| v * s * s / total_var.max(1e-300))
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
#[inline(always)]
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

/// Some rows of `X` and `W` (both transposed), small enough to stay in the cache while they are
/// updated: given `H`, the rows of `W` do not depend on each other.
struct NmfTile {
    xt: Matrix,
    wt: Matrix,
    wtw: Matrix,
    /// `XᵀW` of these rows (d × k).
    xtw: Matrix,
}

impl NmfTile {
    const ROWS: usize = 256;

    fn new(x: &Matrix, w: &Matrix, start: usize) -> Self {
        let len = Self::ROWS.min(x.nrows() - start);
        let part = |m: &Matrix| Matrix::from_fn(m.ncols(), len, |c, r| m.get(start + r, c));
        let mut tile = NmfTile {
            xt: part(x),
            wt: part(w),
            wtw: Matrix::zeros(0, 0),
            xtw: Matrix::zeros(0, 0),
        };
        tile.products();
        tile
    }
    fn products(&mut self) {
        self.wtw = gram_rows(&self.wt);
        let xtw = self.xt.matmul_serial(&self.wt.transpose());
        self.xtw = xtw.expect("same number of rows");
    }
    /// One sweep over these rows of `W` for fixed `H`.
    fn update(&mut self, h: &Matrix, hht: &Matrix) {
        let hxt = h.matmul_serial(&self.xt).expect("same number of features");
        dsml_core::simd::vectorize(|| hals_rows(&mut self.wt, hht, &hxt));
        self.products();
    }
    /// `WᵀW` and `WᵀX`.
    fn totals(tiles: &[NmfTile], k: usize, d: usize) -> (Matrix, Matrix) {
        let (mut wtw, mut xtw) = (Matrix::zeros(k, k), Matrix::zeros(d, k));
        for t in tiles {
            for (sum, part) in [(&mut wtw, &t.wtw), (&mut xtw, &t.xtw)] {
                let sum = sum.as_mut_slice().iter_mut();
                sum.zip(part.as_slice()).for_each(|(a, b)| *a += b);
            }
        }
        (wtw, xtw.transpose())
    }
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
        let mut tiles: Vec<NmfTile> = (0..x.nrows())
            .step_by(NmfTile::ROWS)
            .map(|start| NmfTile::new(x, &w, start))
            .collect();
        drop(w);
        let (mut wtw, mut wtx) = NmfTile::totals(&tiles, k, x.ncols());
        let x_norm2 = x.as_slice().iter().map(|v| v * v).sum::<f64>();
        // stop as scikit-learn does: when ten iterations improve the error by less than
        // `tol` relative to the error at the first check
        let (mut prev, mut first) = (f64::INFINITY, None::<f64>);
        for it in 0..self.max_iter {
            // H given W: g = WᵀW, b = WᵀX
            hals_rows(&mut h, &wtw, &wtx);
            // W given H: g = HHᵀ, b = HXᵀ
            let hht = gram_rows(&h);
            if x.len() < 100_000 {
                tiles.iter_mut().for_each(|t| t.update(&h, &hht));
            } else {
                dsml_core::parallel::par_chunks_mut_dynamic(&mut tiles, 4, |_, tiles| {
                    tiles.iter_mut().for_each(|t| t.update(&h, &hht));
                });
            }
            (wtw, wtx) = NmfTile::totals(&tiles, k, x.ncols());
            if it % 10 == 0 || it + 1 == self.max_iter {
                // ‖X − WH‖² = ‖X‖² − 2⟨WᵀX, H⟩ + ⟨WᵀW, HHᵀ⟩, without forming WH
                let cross: f64 = wtx
                    .as_slice()
                    .iter()
                    .zip(h.as_slice())
                    .map(|(a, b)| a * b)
                    .sum();
                let quad: f64 = wtw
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
/// t-SNE. By default the gradient is exact, which takes O(n²) time and memory and suits up to
/// 5,000 points. With `method = "barnes_hut"` (1 to 3 components) distant points are
/// summarised as groups, which is O(n log n): much faster for many points, slightly approximate.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct TSNE {
    pub n_components: usize,
    pub perplexity: f64,
    pub learning_rate: f64,
    pub max_iter: usize,
    pub early_exaggeration: f64,
    pub random_state: Option<u64>,
    pub kl_divergence_: f64,
    /// `"exact"` (the default) or `"barnes_hut"`.
    #[state(default)]
    pub method: String,
    /// Barnes–Hut accuracy: a group of points counts as one when its width is below `angle` times
    /// its distance. Smaller is more accurate and slower; the default is 0.5.
    #[state(default)]
    pub angle: f64,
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
            method: "exact".into(),
            angle: 0.5,
        }
    }
}

/// `exp(-beta d2)`, normalised to sum 1, with `beta` such that the entropy is `target`. `skip` is
/// left out.
fn perplexity_row(d2: &[f64], skip: Option<usize>, target: f64) -> Vec<f64> {
    let (mut lo, mut hi, mut beta) = (0.0, f64::INFINITY, 1.0);
    for _ in 0..100 {
        let (mut sum, mut h) = (0.0, 0.0);
        for (j, d) in d2.iter().enumerate() {
            if skip != Some(j) {
                let v = (-d * beta).exp();
                sum += v;
                h += beta * d * v;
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
    let mut row: Vec<f64> = d2.iter().map(|d| (-d * beta).exp()).collect();
    if let Some(i) = skip {
        row[i] = 0.0;
    }
    let s = row.iter().sum::<f64>().max(1e-300);
    row.iter_mut().for_each(|v| *v /= s);
    row
}

const TSNE_LANES: usize = 8;

/// Exact forces on point `i`. `y` holds the coordinates one dimension after the other, each padded
/// to `m` values; `mask` is 0 for the padding. Writes `Σ p w (yᵢ - yⱼ)` to `attr` and
/// `Σ w² (yᵢ - yⱼ)` to `rep` with `w = 1 / (1 + |yᵢ - yⱼ|²)`, and returns `Σ w` over `j ≠ i`.
#[inline(always)]
fn exact_forces(
    i: usize,
    y: &[f64],
    p: &[f64],
    mask: &[f64],
    attr: &mut [f64],
    rep: &mut [f64],
) -> f64 {
    const L: usize = TSNE_LANES;
    let m = mask.len();
    let dim = attr.len();
    let mut total = [0.0f64; L];
    // sums per dimension and lane; four dimensions at a time
    for (d0, (attr, rep)) in attr.chunks_mut(4).zip(rep.chunks_mut(4)).enumerate() {
        let (mut sa, mut sr) = ([[0.0f64; L]; 4], [[0.0f64; L]; 4]);
        for j in (0..m).step_by(L) {
            let mut w = [1.0f64; L];
            for col in y.chunks_exact(m).take(dim) {
                let yi = col[i];
                for (w, v) in w.iter_mut().zip(&col[j..j + L]) {
                    *w += (yi - v) * (yi - v);
                }
            }
            for (w, k) in w.iter_mut().zip(&mask[j..j + L]) {
                *w = k / *w;
            }
            if d0 == 0 {
                for (t, w) in total.iter_mut().zip(&w) {
                    *t += w;
                }
            }
            let p = &p[j..j + L];
            for k in 0..attr.len() {
                let col = &y[(4 * d0 + k) * m..][..m];
                let (yi, col) = (col[i], &col[j..j + L]);
                for l in 0..L {
                    let f = w[l] * (yi - col[l]);
                    sa[k][l] += p[l] * f;
                    sr[k][l] += w[l] * f;
                }
            }
        }
        for k in 0..attr.len() {
            attr[k] = sa[k].iter().sum();
            rep[k] = sr[k].iter().sum();
        }
    }
    total.iter().sum::<f64>() - 1.0
}

/// A group of nearby points of [`CellTree`].
struct TreeCell {
    centre: [f64; 3],
    /// Points `start..end` in tree order.
    start: usize,
    end: usize,
    width: f64,
    /// Children are consecutive; none for a leaf.
    first_child: usize,
    children: usize,
}

/// A quadtree (octree in three dimensions) over the embedding, rebuilt in every iteration.
struct CellTree {
    cells: Vec<TreeCell>,
    /// Original index of every point, in tree order.
    order: Vec<usize>,
    points: Vec<[f64; 3]>,
}

impl CellTree {
    const LEAF: usize = 8;

    fn new(points: Vec<[f64; 3]>) -> Self {
        let n = points.len();
        let mut tree = CellTree {
            cells: vec![],
            order: (0..n).collect(),
            points,
        };
        let root = tree.cell(0, n);
        tree.cells.push(root);
        let mut scratch = Vec::with_capacity(n);
        let mut at = 0;
        while at < tree.cells.len() {
            tree.split(at, &mut scratch);
            at += 1;
        }
        tree
    }
    fn cell(&self, start: usize, end: usize) -> TreeCell {
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        let mut centre = [0.0; 3];
        for p in &self.points[start..end] {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
                centre[k] += p[k];
            }
        }
        centre.iter_mut().for_each(|c| *c /= (end - start) as f64);
        TreeCell {
            centre,
            start,
            end,
            width: (0..3).map(|k| hi[k] - lo[k]).fold(0.0, f64::max),
            first_child: 0,
            children: 0,
        }
    }
    fn split(&mut self, at: usize, scratch: &mut Vec<(usize, usize, [f64; 3])>) {
        let (start, end) = (self.cells[at].start, self.cells[at].end);
        if end - start <= Self::LEAF {
            return;
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in &self.points[start..end] {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let mid: [f64; 3] = std::array::from_fn(|k| lo[k] + (hi[k] - lo[k]) / 2.0);
        let part = |p: &[f64; 3]| {
            (0..3)
                .map(|k| usize::from(p[k] > mid[k]) << k)
                .sum::<usize>()
        };
        let mut counts = [0usize; 8];
        scratch.clear();
        for (o, p) in self.order[start..end].iter().zip(&self.points[start..end]) {
            let k = part(p);
            counts[k] += 1;
            scratch.push((k, *o, *p));
        }
        if counts.contains(&(end - start)) {
            return; // coinciding points
        }
        let mut offsets = [start; 8];
        for k in 1..8 {
            offsets[k] = offsets[k - 1] + counts[k - 1];
        }
        let mut next = offsets;
        for &(k, o, p) in scratch.iter() {
            self.order[next[k]] = o;
            self.points[next[k]] = p;
            next[k] += 1;
        }
        self.cells[at].first_child = self.cells.len();
        for k in 0..8 {
            if counts[k] > 0 {
                let child = self.cell(offsets[k], next[k]);
                self.cells.push(child);
                self.cells[at].children += 1;
            }
        }
    }
    /// `Σ w² (y - yⱼ)` and `Σ w` over the other points, for the point at position `t`.
    fn repulsion(&self, t: usize, angle: f64, stack: &mut Vec<usize>) -> ([f64; 3], f64) {
        let y = self.points[t];
        let (mut force, mut total) = ([0.0; 3], 0.0);
        let mut add = |c: &[f64; 3], count: f64| {
            let d: [f64; 3] = std::array::from_fn(|k| y[k] - c[k]);
            let w = 1.0 / (1.0 + d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            total += count * w;
            for k in 0..3 {
                force[k] += count * w * w * d[k];
            }
        };
        stack.clear();
        stack.push(0);
        while let Some(at) = stack.pop() {
            let c = &self.cells[at];
            let own = (c.start..c.end).contains(&t);
            let d2: f64 = (0..3).map(|k| (y[k] - c.centre[k]).powi(2)).sum();
            if !own && c.width * c.width < angle * angle * d2 {
                add(&c.centre, (c.end - c.start) as f64);
            } else if c.children > 0 {
                stack.extend(c.first_child..c.first_child + c.children);
            } else {
                for (j, p) in (c.start..c.end).zip(&self.points[c.start..c.end]) {
                    if j != t {
                        add(p, 1.0);
                    }
                }
            }
        }
        (force, total)
    }
}

/// Sparse symmetric affinities: neighbours and values of every point.
type SparseRows = Vec<Vec<(usize, f64)>>;

impl TSNE {
    pub fn fit_transform(&mut self, x: &Matrix) -> Result<Matrix> {
        dsml_core::validation::check_finite(x, "X")?;
        let n = x.nrows();
        if n < 2 || self.n_components == 0 {
            return Err(DsmlError::invalid(
                "t-SNE needs at least two points and one component",
            ));
        }
        match self.method.as_str() {
            "" | "exact" => self.fit_exact(x),
            "barnes_hut" => self.fit_barnes_hut(x),
            other => Err(DsmlError::param(
                "method",
                format!("unknown '{other}' (exact, barnes_hut)"),
            )),
        }
    }

    fn fit_exact(&mut self, x: &Matrix) -> Result<Matrix> {
        use dsml_core::parallel::{par_chunks_mut, scoped_pool};
        use std::sync::Arc;
        let n = x.nrows();
        if n > 5000 {
            return Err(DsmlError::resource(
                "exact t-SNE is O(n²); for n > 5000 set method = \"barnes_hut\", or reduce with PCA / subsample first",
            ));
        }
        let target = self.target_entropy(n);
        // conditional P (rows in parallel), then the symmetric one with rows padded to `m`
        let mut cond = Matrix::zeros(n, n);
        par_chunks_mut(cond.as_mut_slice(), n, |i, row| {
            let d2: Vec<f64> = (0..n)
                .map(|j| dsml_core::matrix::sq_euclidean(x.row(i), x.row(j)))
                .collect();
            row.copy_from_slice(&perplexity_row(&d2, Some(i), target));
        });
        let m = n.next_multiple_of(TSNE_LANES);
        let mut p = Matrix::zeros(n, m);
        par_chunks_mut(p.as_mut_slice(), m, |i, row| {
            for (j, v) in row[..n].iter_mut().enumerate() {
                *v = ((cond.get(i, j) + cond.get(j, i)) / (2.0 * n as f64)).max(1e-12);
            }
        });
        drop(cond);
        let mask: Vec<f64> = (0..m).map(|j| f64::from(u8::from(j < n))).collect();
        let dim = self.n_components;
        let threads = crate::common::threads_for(n * n * dim);
        let tasks = (4 * threads).min(n);
        let part = n.div_ceil(tasks);
        let work = |(y, start): (Arc<Vec<f64>>, usize)| {
            let rows = part.min(n - start);
            // per point: attraction, repulsion, sum
            let mut out = vec![0.0; rows * (2 * dim + 1)];
            dsml_core::simd::vectorize(|| {
                for (i, out) in (start..).zip(out.chunks_exact_mut(2 * dim + 1)) {
                    let (attr, rest) = out.split_at_mut(dim);
                    let (rep, sum) = rest.split_at_mut(dim);
                    sum[0] = exact_forces(i, &y, p.row(i), &mask, attr, rep);
                }
            });
            out
        };
        let y = scoped_pool(threads, work, |pool| {
            self.descend(n, |y, exag, grad| {
                let mut columns = vec![0.0; dim * m];
                for (i, row) in y.rows_iter().enumerate() {
                    for (c, v) in row.iter().enumerate() {
                        columns[c * m + i] = *v;
                    }
                }
                let columns = Arc::new(columns);
                let starts = (0..n).step_by(part);
                let out = pool.run(starts.map(|s| (columns.clone(), s)).collect());
                let points = || out.iter().flat_map(|o| o.chunks_exact(2 * dim + 1));
                let total: f64 = points().map(|o| o[2 * dim]).sum();
                for (i, o) in points().enumerate() {
                    for (c, g) in grad.row_mut(i).iter_mut().enumerate() {
                        *g = 4.0 * (exag * o[c] - o[dim + c] / total);
                    }
                }
                total
            })
        });
        let (y, total) = y;
        let kl = dsml_core::parallel::par_range(n, threads, |i| {
            (0..n)
                .filter(|&j| j != i)
                .map(|j| {
                    let d2 = dsml_core::matrix::sq_euclidean(y.row(i), y.row(j));
                    let q = (1.0 / (1.0 + d2) / total).max(1e-12);
                    p.get(i, j) * (p.get(i, j) / q).ln()
                })
                .sum::<f64>()
        });
        self.kl_divergence_ = kl.into_iter().sum();
        Ok(y)
    }

    fn fit_barnes_hut(&mut self, x: &Matrix) -> Result<Matrix> {
        use std::sync::Arc;
        let (n, dim) = (x.nrows(), self.n_components);
        if dim > 3 {
            return Err(DsmlError::param(
                "n_components",
                "Barnes–Hut t-SNE supports up to 3 components",
            ));
        }
        if !(self.angle > 0.0 && self.angle <= 1.0) {
            return Err(DsmlError::param("angle", "must be in (0, 1]"));
        }
        let p = self.sparse_affinities(x)?;
        let threads = crate::common::threads_for(n * 1000);
        let part = n.div_ceil((8 * threads).min(n));
        let angle = self.angle;
        let work = |(tree, start): (Arc<(CellTree, Matrix)>, usize)| {
            let (tree, y) = &*tree;
            let mut stack = vec![];
            let mut out = Vec::with_capacity(part);
            for t in start..(start + part).min(n) {
                let i = tree.order[t];
                let (rep, sum) = tree.repulsion(t, angle, &mut stack);
                let mut attr = [0.0; 3];
                for &(j, p) in &p[i] {
                    let w = p / (1.0 + dsml_core::matrix::sq_euclidean(y.row(i), y.row(j)));
                    for c in 0..dim {
                        attr[c] += w * (y.get(i, c) - y.get(j, c));
                    }
                }
                out.push((i, attr, rep, sum));
            }
            out
        };
        let (y, total) = dsml_core::parallel::scoped_pool(threads, work, |pool| {
            self.descend(n, |y, exag, grad| {
                let point = |r: &[f64]| std::array::from_fn(|k| r.get(k).copied().unwrap_or(0.0));
                let tree = CellTree::new(y.rows_iter().map(point).collect());
                let shared = Arc::new((tree, y.clone()));
                let starts = (0..n).step_by(part);
                let out = pool.run(starts.map(|s| (shared.clone(), s)).collect());
                let total: f64 = out.iter().flatten().map(|o| o.3).sum();
                for (i, attr, rep, _) in out.iter().flatten() {
                    for (c, g) in grad.row_mut(*i).iter_mut().enumerate() {
                        *g = 4.0 * (exag * attr[c] - rep[c] / total);
                    }
                }
                total
            })
        });
        let kl = p.iter().enumerate().map(|(i, row)| {
            row.iter()
                .map(|&(j, p)| {
                    let d2 = dsml_core::matrix::sq_euclidean(y.row(i), y.row(j));
                    p * (p / (1.0 / (1.0 + d2) / total).max(1e-12)).ln()
                })
                .sum::<f64>()
        });
        self.kl_divergence_ = kl.sum();
        Ok(y)
    }

    fn target_entropy(&self, n: usize) -> f64 {
        self.perplexity.min((n - 1) as f64 / 3.0).max(1.0).ln()
    }

    /// Affinities between every point and its `3 · perplexity` nearest neighbours, symmetrised.
    fn sparse_affinities(&self, x: &Matrix) -> Result<SparseRows> {
        let n = x.nrows();
        let target = self.target_entropy(n);
        let k = ((3.0 * target.exp()) as usize).clamp(1, n - 1);
        let mut nn = NearestNeighbors::new("euclidean");
        nn.fit(x)?;
        // one more than needed: the point itself, wherever duplicates put it
        let near = nn.kneighbors(x, k + 1, false)?;
        let threads = crate::common::threads_for(n * k * 100);
        let rows = dsml_core::parallel::par_range(n, threads, |i| {
            let others = near[i].iter().filter(|(_, j)| *j != i).take(k);
            let (d2, ids): (Vec<f64>, Vec<usize>) = others.map(|(d, j)| (d * d, *j)).unzip();
            let p = perplexity_row(&d2, None, target);
            ids.into_iter().zip(p).collect::<Vec<_>>()
        });
        let mut sym: SparseRows = vec![Vec::with_capacity(2 * k); n];
        for (i, row) in rows.iter().enumerate() {
            for &(j, p) in row {
                sym[i].push((j, p / (2.0 * n as f64)));
                sym[j].push((i, p / (2.0 * n as f64)));
            }
        }
        for row in &mut sym {
            row.sort_by_key(|e| e.0);
            row.dedup_by(|b, a| {
                let same = a.0 == b.0;
                if same {
                    a.1 += b.1;
                }
                same
            });
        }
        Ok(sym)
    }

    /// Gradient descent with momentum and adaptive gains from a small random start.
    /// `gradient(y, exaggeration, out)` returns the normaliser of the low-dimensional affinities.
    fn descend(
        &self,
        n: usize,
        mut gradient: impl FnMut(&Matrix, f64, &mut Matrix) -> f64,
    ) -> (Matrix, f64) {
        let mut rng = Rng::from_option(self.random_state);
        let dim = self.n_components;
        let mut y = Matrix::from_fn(n, dim, |_, _| 1e-4 * rng.normal());
        let mut upd = Matrix::zeros(n, dim);
        let mut gains = Matrix::filled(n, dim, 1.0);
        let mut grad = Matrix::zeros(n, dim);
        for it in 0..self.max_iter {
            let (exag, mom) = if it < 250 {
                (self.early_exaggeration, 0.5)
            } else {
                (1.0, 0.8)
            };
            gradient(&y, exag, &mut grad);
            let state = upd.as_mut_slice().iter_mut().zip(gains.as_mut_slice());
            let values = y.as_mut_slice().iter_mut().zip(grad.as_slice());
            for ((y, &g), (u, gain)) in values.zip(state) {
                *gain = if (g > 0.0) == (*u > 0.0) {
                    (*gain * 0.8).max(0.01)
                } else {
                    *gain + 0.2
                };
                *u = mom * *u - self.learning_rate * *gain * g;
                *y += *u;
            }
            let mean = y.col_means();
            for row in y.as_mut_slice().chunks_exact_mut(dim) {
                row.iter_mut().zip(&mean).for_each(|(v, m)| *v -= m);
            }
        }
        // the normaliser of the final positions
        let total = gradient(&y, 1.0, &mut grad);
        (y, total)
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
    fn blocked_qr_and_exact_svd() {
        let mut rng = Rng::new(3);
        let x = Matrix::from_fn(20_000, 12, |i, j| {
            rng.normal() * (j + 1) as f64 + (i % 7) as f64
        });
        let (q, r) = tall_qr(&x).unwrap();
        let close = |a: &Matrix, b: &Matrix, tol: f64| {
            a.as_slice()
                .iter()
                .zip(b.as_slice())
                .all(|(a, b)| (a - b).abs() < tol)
        };
        assert!(close(&q.matmul(&r).unwrap(), &x, 1e-9));
        let id = Matrix::from_fn(12, 12, |i, j| f64::from(u8::from(i == j)));
        assert!(close(&crate::common::cross_product(&q, &q), &id, 1e-12));
        // the sample covers all 12 columns: exact singular values, with u s vt = x
        let (u, s, vt) = randomized_svd(&x, 12, 10, 5, &mut rng).unwrap();
        let want = linalg::svd(&x).unwrap().s;
        assert!(s.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-8));
        let us = Matrix::from_fn(20_000, 12, |i, j| u.get(i, j) * s[j]);
        assert!(close(&us.matmul(&vt).unwrap(), &x, 1e-8));
    }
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

    #[test]
    fn tsne_forces_match_the_definition() {
        let mut rng = Rng::new(5);
        for (n, dim) in [(2, 1), (37, 2), (64, 3), (41, 6)] {
            let y = Matrix::from_fn(n, dim, |_, _| 5.0 * rng.normal());
            let m = n.next_multiple_of(TSNE_LANES);
            let p: Vec<f64> = (0..m)
                .map(|j| if j < n { rng.next_f64() } else { 0.0 })
                .collect();
            let mask: Vec<f64> = (0..m).map(|j| f64::from(u8::from(j < n))).collect();
            let mut columns = vec![0.0; dim * m];
            for i in 0..n {
                (0..dim).for_each(|c| columns[c * m + i] = y.get(i, c));
            }
            for i in [0, n / 2, n - 1] {
                let (mut attr, mut rep) = (vec![0.0; dim], vec![0.0; dim]);
                let total = exact_forces(i, &columns, &p, &mask, &mut attr, &mut rep);
                let w =
                    |j: usize| 1.0 / (1.0 + dsml_core::matrix::sq_euclidean(y.row(i), y.row(j)));
                let others = || (0..n).filter(|&j| j != i);
                assert!((total - others().map(w).sum::<f64>()).abs() < 1e-12);
                for c in 0..dim {
                    let d = |j: usize| y.get(i, c) - y.get(j, c);
                    let a: f64 = others().map(|j| p[j] * w(j) * d(j)).sum();
                    let r: f64 = others().map(|j| w(j) * w(j) * d(j)).sum();
                    assert!((attr[c] - a).abs() < 1e-12 && (rep[c] - r).abs() < 1e-12);
                }
            }
        }
        // the tree: nearly exact for a tiny angle, close for the default; duplicates are fine
        let points: Vec<[f64; 3]> = (0..600)
            .map(|i| match i % 20 {
                0 => [1.0, 2.0, 0.0],
                _ => [9.0 * rng.normal(), 9.0 * rng.normal(), 0.0],
            })
            .collect();
        let tree = CellTree::new(points.clone());
        let mut seen = tree.order.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..600).collect::<Vec<_>>());
        for (angle, tol) in [(1e-6, 1e-12), (0.5, 0.03)] {
            let (mut error, mut size) = (0.0, 0.0);
            for t in 0..600 {
                let y = points[tree.order[t]];
                let (force, total) = tree.repulsion(t, angle, &mut vec![]);
                let (mut want, mut sum) = ([0.0; 3], -1.0);
                for q in &points {
                    let d: [f64; 3] = std::array::from_fn(|k| y[k] - q[k]);
                    let w = 1.0 / (1.0 + d.iter().map(|d| d * d).sum::<f64>());
                    sum += w;
                    (0..3).for_each(|k| want[k] += w * w * d[k]);
                }
                assert!((total - sum).abs() <= 2.0 * tol * sum, "{total} vs {sum}");
                for k in 0..3 {
                    error += (force[k] - want[k]).powi(2);
                    size += want[k].powi(2);
                }
            }
            assert!(error.sqrt() <= tol * size.sqrt(), "{error} of {size}");
        }
    }

    #[test]
    fn barnes_hut_tsne_separates_clusters_like_the_exact_method() {
        let mut rng = Rng::new(2);
        let n = 600;
        let x = Matrix::from_fn(n, 10, |i, j| {
            rng.normal() + if j == i % 3 { 12.0 } else { 0.0 }
        });
        let mut kl = vec![];
        for method in ["exact", "barnes_hut"] {
            let mut t = TSNE {
                method: method.into(),
                max_iter: 500,
                ..Default::default()
            };
            let y = t.fit_transform(&x).unwrap();
            let mut nn = NearestNeighbors::new("euclidean");
            nn.fit(&y).unwrap();
            let near = nn.kneighbors(&y, 1, true).unwrap();
            let same = (0..n).filter(|&i| near[i][0].1 % 3 == i % 3).count();
            assert!(same >= n - 3, "{method}: {same}");
            kl.push(t.kl_divergence_);
        }
        assert!((kl[0] - kl[1]).abs() < 0.15 * kl[0], "{kl:?}");
        let mut t = TSNE {
            method: "barnes_hut".into(),
            n_components: 4,
            ..Default::default()
        };
        assert!(t.fit_transform(&x).is_err());
    }
}
