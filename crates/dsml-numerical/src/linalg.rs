//! Dense linear algebra: LU, Cholesky, QR (Householder), symmetric eigen-decomposition
//! (cyclic Jacobi), SVD (one-sided Jacobi), least squares, inverse, determinant, pinv.

use dsml_core::{DsmlError, Matrix, Result};

const EPS: f64 = 1e-12;

/// LU decomposition with partial pivoting: returns (LU packed, permutation, sign).
pub fn lu(a: &Matrix) -> Result<(Matrix, Vec<usize>, f64)> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err(DsmlError::shape(
            "lu (square matrix)",
            format!("{n}x{n}"),
            format!("{n}x{}", a.ncols()),
        ));
    }
    let mut m = a.clone();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut sign = 1.0;
    let threads = dsml_core::parallel::default_threads();
    let d = m.as_mut_slice();
    for k in 0..n {
        let (mut p, mut best) = (k, d[k * n + k].abs());
        for i in k + 1..n {
            if d[i * n + k].abs() > best {
                best = d[i * n + k].abs();
                p = i;
            }
        }
        if best < EPS {
            return Err(DsmlError::numerical(
                "matrix is singular (or nearly singular) in LU decomposition",
            ));
        }
        if p != k {
            let (top, bottom) = d.split_at_mut(p * n);
            top[k * n..(k + 1) * n].swap_with_slice(&mut bottom[..n]);
            perm.swap(k, p);
            sign = -sign;
        }
        // eliminate below the pivot: each row below k is an independent axpy with row k
        let (head, rest) = d.split_at_mut((k + 1) * n);
        let pivot_row = &head[k * n..];
        let pivot = pivot_row[k];
        let update = |row: &mut [f64]| {
            let f = row[k] / pivot;
            row[k] = f;
            if f != 0.0 {
                dsml_core::simd::axpy(-f, &pivot_row[k + 1..], &mut row[k + 1..]);
            }
        };
        let below = n - k - 1;
        if threads > 1 && below * below >= 1 << 16 {
            let per = below.div_ceil(threads).max(1);
            dsml_core::parallel::par_chunks_mut(rest, per * n, |_, block| {
                block.chunks_mut(n).for_each(update)
            });
        } else {
            rest.chunks_mut(n).for_each(update);
        }
    }
    Ok((m, perm, sign))
}

fn lu_solve(lu: &Matrix, perm: &[usize], b: &[f64]) -> Vec<f64> {
    let n = lu.nrows();
    let mut y: Vec<f64> = perm.iter().map(|&p| b[p]).collect();
    for i in 0..n {
        let row = lu.row(i);
        y[i] -= dsml_core::simd::dot(&row[..i], &y[..i]);
    }
    for i in (0..n).rev() {
        let row = lu.row(i);
        y[i] = (y[i] - dsml_core::simd::dot(&row[i + 1..], &y[i + 1..])) / row[i];
    }
    y
}

/// Solve `A x = b`.
pub fn solve(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    if b.len() != a.nrows() {
        return Err(DsmlError::shape("solve", a.nrows(), b.len()));
    }
    let (m, p, _) = lu(a)?;
    Ok(lu_solve(&m, &p, b))
}

/// Solve `A X = B` for a matrix right-hand side.
pub fn solve_matrix(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    let (m, p, _) = lu(a)?;
    // right-hand sides are independent
    let threads = if b.ncols() > 1 && b.nrows() * b.nrows() * b.ncols() >= 1 << 20 {
        dsml_core::parallel::default_threads()
    } else {
        1
    };
    let cols = dsml_core::parallel::par_range(b.ncols(), threads, |c| lu_solve(&m, &p, &b.col(c)));
    let mut out = Matrix::zeros(b.nrows(), b.ncols());
    for (c, x) in cols.iter().enumerate() {
        out.set_col(c, x);
    }
    Ok(out)
}

/// Matrix inverse.
pub fn inverse(a: &Matrix) -> Result<Matrix> {
    solve_matrix(a, &Matrix::identity(a.nrows()))
}

/// Determinant (0 for singular matrices).
pub fn det(a: &Matrix) -> Result<f64> {
    match lu(a) {
        Ok((m, _, s)) => Ok(s * m.diag().iter().product::<f64>()),
        Err(DsmlError::Numerical(_)) => Ok(0.0),
        Err(e) => Err(e),
    }
}

/// Cholesky factor `L` with `A = L Lᵀ` for symmetric positive definite `A`.
pub fn cholesky(a: &Matrix) -> Result<Matrix> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err(DsmlError::shape("cholesky (square)", n, a.ncols()));
    }
    let mut l = Matrix::zeros(n, n);
    let d = l.as_mut_slice();
    for i in 0..n {
        // row i of L from the finished rows above it: every inner sum is a contiguous dot
        let (prev, cur) = d.split_at_mut(i * n);
        let ri = &mut cur[..n];
        for j in 0..=i {
            if j == i {
                let s = a.get(i, i) - dsml_core::simd::dot(&ri[..i], &ri[..i]);
                if s <= 0.0 {
                    return Err(DsmlError::numerical(format!(
                        "matrix is not positive definite (pivot {i} = {s:.3e}); add regularisation"
                    )));
                }
                ri[i] = s.sqrt();
            } else {
                let rj = &prev[j * n..j * n + j + 1];
                ri[j] = (a.get(i, j) - dsml_core::simd::dot(&ri[..j], &rj[..j])) / rj[j];
            }
        }
    }
    Ok(l)
}

/// Solve `A x = b` given the Cholesky factor `L` of `A`.
pub fn cholesky_solve(l: &Matrix, b: &[f64]) -> Vec<f64> {
    let n = l.nrows();
    let mut y = b.to_vec();
    for i in 0..n {
        let row = l.row(i);
        y[i] = (y[i] - dsml_core::simd::dot(&row[..i], &y[..i])) / row[i];
    }
    // Lᵀ x = y, by rows of L: once x[i] is known, remove its share from the earlier entries
    for i in (0..n).rev() {
        let row = l.row(i);
        y[i] /= row[i];
        let xi = y[i];
        dsml_core::simd::axpy(-xi, &row[..i], &mut y[..i]);
    }
    y
}

/// Householder QR of an m x n matrix (m >= n): returns thin (Q m x n, R n x n).
///
/// Works on the transpose so that every column is a contiguous slice: reflector
/// dot products use SIMD, and for large matrices each reflector is applied to the
/// remaining columns in parallel.
pub fn qr(a: &Matrix) -> Result<(Matrix, Matrix)> {
    let (m, n) = a.shape();
    if m < n {
        return Err(DsmlError::invalid(format!(
            "qr requires rows >= cols, got {m}x{n}"
        )));
    }
    let parallel = m * n >= 1 << 16;
    // rt row j = column j of the working matrix
    let mut rt = a.transpose();
    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(n);
    for k in 0..n {
        let col = &rt.row(k)[k..];
        let norm = dot(col, col).sqrt();
        if norm < EPS {
            vs.push(vec![0.0; m - k]);
            continue;
        }
        let mut v = col.to_vec();
        let alpha = if v[0] > 0.0 { -norm } else { norm };
        v[0] -= alpha;
        let vn = dot(&v, &v).sqrt();
        v.iter_mut().for_each(|x| *x /= vn);
        apply_reflector(&mut rt.as_mut_slice()[k * m..], m, k, &v, parallel);
        vs.push(v);
    }
    // thin Q: apply the reflectors in reverse to the first n columns of I
    let mut qt = Matrix::zeros(n, m);
    for j in 0..n {
        qt.set(j, j, 1.0);
    }
    for k in (0..n).rev() {
        apply_reflector(qt.as_mut_slice(), m, k, &vs[k], parallel);
    }
    let rr = Matrix::from_fn(n, n, |i, j| if i <= j { rt.get(j, i) } else { 0.0 });
    Ok((qt.transpose(), rr))
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    dsml_core::simd::dot(a, b)
}

/// `col[k..] -= 2 v (v · col[k..])` for every length-`m` column stored as a row of
/// `cols` (zero dot products are skipped).
fn apply_reflector(cols: &mut [f64], m: usize, k: usize, v: &[f64], parallel: bool) {
    let reflect = |col: &mut [f64]| {
        let seg = &mut col[k..];
        let d = dot(v, seg);
        if d != 0.0 {
            let f = 2.0 * d;
            for (c, vi) in seg.iter_mut().zip(v) {
                *c -= f * vi;
            }
        }
    };
    if parallel && cols.len() > m {
        let per = (cols.len() / m).div_ceil(dsml_core::parallel::default_threads().max(1));
        dsml_core::parallel::par_chunks_mut(cols, per * m, |_, block| {
            block.chunks_mut(m).for_each(reflect)
        });
    } else {
        cols.chunks_mut(m).for_each(reflect);
    }
}

/// Least squares `min ||A x - b||`, with the minimum-norm solution for rank-deficient `A`.
///
/// For tall `A` (m ≥ n) a Householder QR reduces the problem to the n×n factor `R` in one
/// pass over the data, and the SVD pseudo-inverse is applied only to `R`: since `A = QR`
/// with orthonormal `Q`, `A⁺ b = R⁺ (Qᵀ b)`. `R` has the same singular values as `A`, so the
/// rank cutoff (`max(m,n) · eps · s_max`) is the same as a full SVD of `A`, at a fraction of
/// the cost. Wide matrices use the SVD of `A` directly.
pub fn lstsq(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    if b.len() != a.nrows() {
        return Err(DsmlError::shape("lstsq", a.nrows(), b.len()));
    }
    let (m, n) = a.shape();
    if n == 0 || m < n {
        return pinv(a, None)?.matvec(b);
    }
    // Columns of A as contiguous rows, so each reflector works on contiguous memory.
    let mut at = a.transpose();
    let mut c = b.to_vec();
    let mut v = vec![0.0; m];
    for k in 0..n {
        let col = &at.row(k)[k..];
        let norm = col.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        let alpha = if col[0] > 0.0 { -norm } else { norm };
        let v = &mut v[..m - k];
        v.copy_from_slice(col);
        v[0] -= alpha;
        let vn2: f64 = v.iter().map(|x| x * x).sum();
        if vn2 == 0.0 {
            continue;
        }
        let reflect = |target: &mut [f64]| {
            let d = 2.0 * dsml_core::simd::dot(v, target) / vn2;
            dsml_core::simd::axpy(-d, v, target);
        };
        for j in k..n {
            reflect(&mut at.row_mut(j)[k..]);
        }
        reflect(&mut c[k..]);
    }
    let r = Matrix::from_fn(n, n, |i, j| if i <= j { at.get(j, i) } else { 0.0 });
    let rcond = m.max(n) as f64 * f64::EPSILON;
    pinv(&r, Some(rcond))?.matvec(&c[..n])
}

/// Symmetric eigen-decomposition. Returns eigenvalues sorted in descending order and
/// the matching eigenvectors as matrix columns.
///
/// Householder reduction to tridiagonal form followed by the implicit QL algorithm
/// (EISPACK `tred2` / `tql2`): about 9n³ flops once, instead of O(n³) per Jacobi sweep.
/// The eigenvector matrix is stored transposed so every inner loop reads contiguous
/// memory. Only the lower triangle of `a` is read.
pub fn eigh(a: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err(DsmlError::shape("eigh (square)", n, a.ncols()));
    }
    if n == 0 {
        return Ok((vec![], Matrix::zeros(0, 0)));
    }
    if a.as_slice().iter().any(|v| !v.is_finite()) {
        return Err(DsmlError::invalid(
            "eigh: matrix has NaN or infinite entries",
        ));
    }
    // vt[c * n + r] holds V[r][c]; start from the lower triangle mirrored (V = A)
    let mut vt = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..=r {
            let x = a.get(r, c);
            vt[c * n + r] = x;
            vt[r * n + c] = x;
        }
    }
    let mut d = vec![0.0; n];
    let mut e = vec![0.0; n];
    tred2(n, &mut vt, &mut d, &mut e);
    tql2(n, &mut vt, &mut d, &mut e)?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[j].total_cmp(&d[i]));
    let vals: Vec<f64> = order.iter().map(|&i| d[i]).collect();
    let vecs = Matrix::from_fn(n, n, |r, j| vt[order[j] * n + r]);
    Ok((vals, vecs))
}

/// The `k` largest eigenvalues (descending) and their eigenvectors of a symmetric
/// **positive semi-definite** matrix — kernel and Gram matrices, or a normalised
/// affinity matrix shifted by `+I`.
///
/// Block subspace iteration with a Rayleigh–Ritz step each round: every round costs
/// one `n×n · n×b` product (parallel) with `b ≈ 2k`, instead of the ~9n³ of a full
/// [`eigh`]. It stops when every wanted Ritz pair has residual
/// `‖A v − λ v‖ ≤ 1e-10·‖A‖_F`, so results agree with [`eigh`] to that tolerance (up
/// to the sign of each vector). Small matrices, and the rare case that has not
/// converged after 500 rounds, use [`eigh`] instead.
///
/// On an indefinite matrix subspace iteration finds the largest-*magnitude*
/// eigenvalues, so the PSD precondition matters; use [`eigh`] otherwise.
pub fn eigh_largest_psd(a: &Matrix, k: usize) -> Result<(Vec<f64>, Matrix)> {
    match subspace_iteration(a, k, 500, Stop::Residual(1e-10))? {
        Some(r) => Ok(r),
        None => eigh_top_full(a, k),
    }
}

/// An approximate dominant `k`-dimensional eigenspace of a symmetric PSD matrix, for
/// uses that only need the subspace — spectral embeddings, where row-normalised
/// k-means is unaffected by rotations within it.
///
/// Same block subspace iteration as [`eigh_largest_psd`], but it stops once every one
/// of the top `k` Ritz values changes by less than `1e-10` (relative) over a round, or
/// after `max_rounds`, and never falls back to a full decomposition. When eigenvalues
/// are tightly clustered (λ_k ≈ λ_{k+1}) the individual vectors are ill-conditioned and
/// would need hundreds of rounds to meet a residual test, while the Ritz values — and
/// the clustering built on the subspace — settle within a few dozen.
pub fn eigh_largest_psd_approx(
    a: &Matrix,
    k: usize,
    max_rounds: usize,
) -> Result<(Vec<f64>, Matrix)> {
    match subspace_iteration(a, k, max_rounds.max(1), Stop::RitzValues(1e-10))? {
        Some(r) => Ok(r),
        None => eigh_top_full(a, k),
    }
}

enum Stop {
    /// every wanted Ritz pair has `‖A v − λ v‖ ≤ tol·‖A‖_F`; `None` if not reached
    Residual(f64),
    /// the wanted Ritz values moved less than `tol` (relative) in a round; the last
    /// Ritz pairs are returned when the round budget runs out
    RitzValues(f64),
}

fn eigh_top_full(a: &Matrix, k: usize) -> Result<(Vec<f64>, Matrix)> {
    let k = k.min(a.nrows());
    let (vals, vecs) = eigh(a)?;
    Ok((
        vals[..k].to_vec(),
        vecs.select_cols(&(0..k).collect::<Vec<_>>()),
    ))
}

/// Block subspace iteration with Rayleigh–Ritz; `Ok(None)` means "use the full
/// decomposition" (small or degenerate input, or a residual target not met).
fn subspace_iteration(
    a: &Matrix,
    k: usize,
    max_rounds: usize,
    stop: Stop,
) -> Result<Option<(Vec<f64>, Matrix)>> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err(DsmlError::shape("eigh_largest_psd (square)", n, a.ncols()));
    }
    let k = k.min(n);
    let b = (2 * k).max(k + 8).min(n);
    if k == 0 || n <= 64 || n <= 4 * b {
        return Ok(None);
    }
    if a.as_slice().iter().any(|v| !v.is_finite()) {
        return Err(DsmlError::invalid(
            "eigh_largest_psd: matrix has NaN or infinite entries",
        ));
    }
    let scale = a.frobenius_norm();
    if scale == 0.0 {
        return Ok(None);
    }
    // deterministic start: a fixed-seed uniform block, orthonormalised
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let start = Matrix::from_fn(n, b, |_, _| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    });
    let mut q = qr(&start)?.0;
    let cols: Vec<usize> = (0..k).collect();
    let mut prev_vals: Option<Vec<f64>> = None;
    for round in 0..max_rounds {
        let z = tall_product(a, &q);
        let mut t = q.transpose().matmul(&z)?;
        for i in 0..b {
            for j in 0..i {
                let m = 0.5 * (t.get(i, j) + t.get(j, i));
                t.set(i, j, m);
                t.set(j, i, m);
            }
        }
        let (vals, w) = eigh(&t)?;
        let v = q.matmul(&w)?; // Ritz vectors
        let av = z.matmul(&w)?; // A · Ritz vectors
        let done = match stop {
            Stop::Residual(tol) => {
                let worst = (0..k)
                    .map(|j| {
                        (0..n)
                            .map(|r| (av.get(r, j) - vals[j] * v.get(r, j)).powi(2))
                            .sum::<f64>()
                            .sqrt()
                    })
                    .fold(0.0f64, f64::max);
                worst <= tol * scale
            }
            Stop::RitzValues(tol) => {
                let settled = prev_vals.as_ref().is_some_and(|p| {
                    p.iter()
                        .zip(&vals[..k])
                        .all(|(a, b)| (a - b).abs() <= tol * b.abs().max(1e-300))
                });
                prev_vals = Some(vals[..k].to_vec());
                settled || round + 1 == max_rounds
            }
        };
        if done {
            return Ok(Some((vals[..k].to_vec(), v.select_cols(&cols))));
        }
        q = qr(&av)?.0;
    }
    Ok(None)
}

/// `A · Q` for square `A` (n×n) and thin `Q` (n×b): each output row is `b` dot
/// products of a row of `A` with the rows of `Qᵀ`, so `A` streams through once and
/// `Qᵀ` stays in cache. Rows run in parallel.
fn tall_product(a: &Matrix, q: &Matrix) -> Matrix {
    let (n, b) = q.shape();
    let qt = q.transpose();
    let mut z = Matrix::zeros(n, b);
    dsml_core::parallel::par_chunks_mut(z.as_mut_slice(), b * 16, |c, block| {
        for (r, zrow) in block.chunks_mut(b).enumerate() {
            let arow = a.row(c * 16 + r);
            for (j, out) in zrow.iter_mut().enumerate() {
                *out = dsml_core::simd::dot(arow, qt.row(j));
            }
        }
    });
    z
}

/// Householder tridiagonalisation; `vt` (V transposed) becomes the accumulated
/// orthogonal transform, `d` the diagonal and `e` the sub-diagonal.
fn tred2(n: usize, vt: &mut [f64], d: &mut [f64], e: &mut [f64]) {
    // V[r][c] == vt[c * n + r]
    macro_rules! v {
        ($r:expr, $c:expr) => {
            vt[($c) * n + ($r)]
        };
    }
    for j in 0..n {
        d[j] = v!(n - 1, j);
    }
    for i in (1..n).rev() {
        let mut scale = 0.0;
        let mut h = 0.0;
        for k in 0..i {
            scale += d[k].abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = v!(i - 1, j);
                v!(i, j) = 0.0;
                v!(j, i) = 0.0;
            }
        } else {
            for k in 0..i {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            for x in e.iter_mut().take(i) {
                *x = 0.0;
            }
            for j in 0..i {
                f = d[j];
                v!(j, i) = f;
                g = e[j] + v!(j, j) * f;
                let col = &vt[j * n..j * n + i];
                for k in j + 1..i {
                    g += col[k] * d[k];
                    e[k] += col[k] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                f = d[j];
                g = e[j];
                let col = &mut vt[j * n..j * n + i];
                for k in j..i {
                    col[k] -= f * e[k] + g * d[k];
                }
                d[j] = v!(i - 1, j);
                v!(i, j) = 0.0;
            }
        }
        d[i] = h;
    }
    // accumulate the transformations
    for i in 0..n - 1 {
        v!(n - 1, i) = v!(i, i);
        v!(i, i) = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = v!(k, i + 1) / h;
            }
            // columns j <= i of V are rows of vt before column i + 1
            let (lo, hi) = vt.split_at_mut((i + 1) * n);
            let src = &hi[..=i];
            for j in 0..=i {
                let dst = &mut lo[j * n..j * n + i + 1];
                let g: f64 = src.iter().zip(dst.iter()).map(|(a, b)| a * b).sum();
                for k in 0..=i {
                    dst[k] -= g * d[k];
                }
            }
        }
        for k in 0..=i {
            v!(k, i + 1) = 0.0;
        }
    }
    for j in 0..n {
        d[j] = v!(n - 1, j);
        v!(n - 1, j) = 0.0;
    }
    v!(n - 1, n - 1) = 1.0;
    e[0] = 0.0;
}

/// Implicit QL iteration on the tridiagonal (`d`, `e`), rotating the columns of V.
fn tql2(n: usize, vt: &mut [f64], d: &mut [f64], e: &mut [f64]) -> Result<()> {
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let mut f = 0.0;
    let mut tst1: f64 = 0.0;
    let eps = f64::EPSILON;
    for l in 0..n {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n {
            if e[m].abs() <= eps * tst1 {
                break;
            }
            m += 1;
        }
        if m == n {
            m = n - 1;
        }
        if m > l {
            let mut iter = 0;
            loop {
                iter += 1;
                if iter > 60 {
                    return Err(DsmlError::numerical("eigh: QL iteration did not converge"));
                }
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for x in d.iter_mut().take(n).skip(l + 2) {
                    *x -= h;
                }
                f += h;
                p = d[m];
                let mut c = 1.0;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = 0.0;
                let mut s2 = 0.0;
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    // rotate columns i and i + 1 of V (rows i, i + 1 of vt)
                    let (a, b) = vt.split_at_mut((i + 1) * n);
                    let (ci, ci1) = (&mut a[i * n..i * n + n], &mut b[..n]);
                    for (x, y) in ci.iter_mut().zip(ci1.iter_mut()) {
                        let hv = *y;
                        *y = s * *x + c * hv;
                        *x = c * *x - s * hv;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= eps * tst1 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
    }
    Ok(())
}

/// Thin singular value decomposition `A = U diag(S) Vᵀ`.
#[derive(Clone, Debug)]
pub struct Svd {
    pub u: Matrix,
    pub s: Vec<f64>,
    pub vt: Matrix,
}

/// SVD by one-sided (Hestenes) Jacobi. Singular values sorted descending.
///
/// Tall matrices (`m ≥ 2n`) are reduced first: with `A = QR`, `R` has the same singular
/// values and right vectors, and `U = Q · U_R`, so the Jacobi sweeps work on `n × n` instead
/// of `m × n`.
pub fn svd(a: &Matrix) -> Result<Svd> {
    let (m, n) = a.shape();
    if m < n {
        let t = svd(&a.transpose())?;
        return Ok(Svd {
            u: t.vt.transpose(),
            s: t.s,
            vt: t.u.transpose(),
        });
    }
    if n >= 32 && m >= 2 * n {
        let (q, r) = qr(a)?;
        let inner = svd_jacobi(&r);
        return Ok(Svd {
            u: q.matmul(&inner.u)?,
            s: inner.s,
            vt: inner.vt,
        });
    }
    Ok(svd_jacobi(a))
}

/// One-sided Jacobi on `m × n` (`m ≥ n`): columns of `A` are kept as rows of `W` and the
/// right rotations as rows of `Vᵀ`, so every rotation works on contiguous slices.
fn svd_jacobi(a: &Matrix) -> Svd {
    let (m, n) = a.shape();
    let mut w = a.transpose();
    let mut vt_w = Matrix::identity(n);
    let rotate = |data: &mut [f64], len: usize, p: usize, q: usize, c: f64, s: f64| {
        let (lo, hi) = data.split_at_mut(q * len);
        let (rp, rq) = (&mut lo[p * len..(p + 1) * len], &mut hi[..len]);
        for (x, y) in rp.iter_mut().zip(rq.iter_mut()) {
            let (a, b) = (*x, *y);
            *x = c * a - s * b;
            *y = s * a + c * b;
        }
    };
    for _sweep in 0..60 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (alpha, beta, gamma) = {
                    let (wp, wq) = (w.row(p), w.row(q));
                    (
                        dsml_core::simd::dot(wp, wp),
                        dsml_core::simd::dot(wq, wq),
                        dsml_core::simd::dot(wp, wq),
                    )
                };
                if gamma.abs() <= 1e-15 * (alpha * beta).sqrt() || gamma == 0.0 {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let t = if zeta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                rotate(w.as_mut_slice(), m, p, q, c, s);
                rotate(vt_w.as_mut_slice(), n, p, q, c, s);
            }
        }
        if !rotated {
            break;
        }
    }
    let mut sv: Vec<(f64, usize)> = (0..n)
        .map(|p| (dsml_core::simd::dot(w.row(p), w.row(p)).sqrt(), p))
        .collect();
    sv.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut u = Matrix::zeros(m, n);
    let mut vt = Matrix::zeros(n, n);
    let mut s = Vec::with_capacity(n);
    for (k, &(sigma, p)) in sv.iter().enumerate() {
        s.push(sigma);
        let wp = w.row(p);
        for i in 0..m {
            u.set(i, k, if sigma > EPS { wp[i] / sigma } else { 0.0 });
        }
        vt.row_mut(k).copy_from_slice(vt_w.row(p));
    }
    Svd { u, s, vt }
}

/// Moore–Penrose pseudo-inverse. `rcond` defaults to `max(m,n) * eps * s_max`.
pub fn pinv(a: &Matrix, rcond: Option<f64>) -> Result<Matrix> {
    let d = svd(a)?;
    let smax = d.s.first().copied().unwrap_or(0.0);
    let tol = rcond.unwrap_or(a.nrows().max(a.ncols()) as f64 * f64::EPSILON) * smax;
    // pinv = V diag(1/s) Uᵀ
    let (m, n) = a.shape();
    let k = d.s.len();
    let mut out = Matrix::zeros(n, m);
    for j in 0..k {
        if d.s[j] <= tol {
            continue;
        }
        let inv = 1.0 / d.s[j];
        for r in 0..n {
            let vr = d.vt.get(j, r) * inv;
            if vr == 0.0 {
                continue;
            }
            for c in 0..m {
                let val = out.get(r, c) + vr * d.u.get(c, j);
                out.set(r, c, val);
            }
        }
    }
    Ok(out)
}

/// Numerical rank.
pub fn rank(a: &Matrix) -> Result<usize> {
    let d = svd(a)?;
    let smax = d.s.first().copied().unwrap_or(0.0);
    let tol = a.nrows().max(a.ncols()) as f64 * f64::EPSILON * smax;
    Ok(d.s.iter().filter(|&&s| s > tol).count())
}

/// Condition number (ratio of largest to smallest singular value).
pub fn condition_number(a: &Matrix) -> Result<f64> {
    let d = svd(a)?;
    let mn = d.s.last().copied().unwrap_or(0.0);
    Ok(if mn == 0.0 {
        f64::INFINITY
    } else {
        d.s[0] / mn
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_eigh(a: &Matrix) {
        let n = a.nrows();
        let (vals, v) = eigh(a).unwrap();
        assert_eq!(vals.len(), n);
        assert!(
            vals.windows(2).all(|w| w[0] >= w[1]),
            "descending: {vals:?}"
        );
        let scale = 1.0 + a.as_slice().iter().fold(0.0f64, |m, x| m.max(x.abs()));
        for j in 0..n {
            for r in 0..n {
                let av: f64 = (0..n).map(|k| a.get(r, k) * v.get(k, j)).sum();
                assert!(
                    (av - vals[j] * v.get(r, j)).abs() < 1e-9 * scale * n as f64,
                    "A v = lambda v"
                );
            }
            for k in 0..n {
                let dot: f64 = (0..n).map(|r| v.get(r, j) * v.get(r, k)).sum();
                let want = if j == k { 1.0 } else { 0.0 };
                assert!(
                    (dot - want).abs() < 1e-9,
                    "orthonormal columns {j},{k}: {dot}"
                );
            }
        }
    }

    #[test]
    fn eigh_random_and_degenerate_matrices() {
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        for n in [1, 2, 3, 7, 60] {
            let b = Matrix::from_fn(n, n, |_, _| rnd());
            let sym = Matrix::from_fn(n, n, |i, j| b.get(i, j) + b.get(j, i));
            check_eigh(&sym);
        }
        check_eigh(&Matrix::zeros(5, 5));
        check_eigh(&Matrix::identity(6));
        // repeated eigenvalues and an already-diagonal matrix
        check_eigh(&Matrix::from_fn(6, 6, |i, j| {
            if i == j {
                [3.0, 3.0, 1.0, -2.0, 3.0, 0.0][i]
            } else {
                0.0
            }
        }));
        // rank-one (Gram) matrix, as in kernel methods
        let x: Vec<f64> = (0..40).map(|_| rnd()).collect();
        check_eigh(&Matrix::from_fn(40, 40, |i, j| x[i] * x[j]));
        let (vals, _) = eigh(&Matrix::from_fn(3, 3, |i, j| {
            [[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 5.0]][i][j]
        }))
        .unwrap();
        for (got, want) in vals.iter().zip([5.0, 3.0, 1.0]) {
            assert!((got - want).abs() < 1e-12, "{vals:?}");
        }
        assert!(eigh(&Matrix::from_fn(2, 2, |_, _| f64::NAN)).is_err());
        assert!(eigh(&Matrix::zeros(2, 3)).is_err());
    }

    #[test]
    fn eigh_largest_psd_matches_full_eigh() {
        // RBF kernel on random points: PSD, smoothly decaying spectrum
        let mut seed = 99u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let n = 300;
        let pts: Vec<[f64; 3]> = (0..n)
            .map(|_| [rnd() * 4.0, rnd() * 4.0, rnd() * 4.0])
            .collect();
        let kern = Matrix::from_fn(n, n, |i, j| {
            let d2: f64 = (0..3).map(|c| (pts[i][c] - pts[j][c]).powi(2)).sum();
            (-0.5 * d2).exp()
        });
        let (full_vals, full_vecs) = eigh(&kern).unwrap();
        for k in [1, 5, 12] {
            let (vals, vecs) = eigh_largest_psd(&kern, k).unwrap();
            assert_eq!(vals.len(), k);
            assert_eq!(vecs.shape(), (n, k));
            for j in 0..k {
                assert!(
                    (vals[j] - full_vals[j]).abs() < 1e-8 * full_vals[0],
                    "k={k} j={j}"
                );
                // same vector up to sign
                let dot: f64 = (0..n).map(|r| vecs.get(r, j) * full_vecs.get(r, j)).sum();
                assert!(
                    (dot.abs() - 1.0).abs() < 1e-6,
                    "k={k} j={j} |dot|={}",
                    dot.abs()
                );
            }
        }
        // small and degenerate inputs take the full-decomposition path
        let (v, _) = eigh_largest_psd(&Matrix::identity(10), 3).unwrap();
        assert_eq!(v, vec![1.0, 1.0, 1.0]);
        let (v, m) = eigh_largest_psd(&Matrix::zeros(200, 200), 2).unwrap();
        assert_eq!((v.len(), m.shape()), (2, (200, 2)));
        assert_eq!(eigh_largest_psd(&kern, 0).unwrap().0.len(), 0);
    }

    #[test]
    fn qr_lstsq_matches_full_svd_including_rank_deficient() {
        let mut rng = dsml_core::Rng::new(11);
        // well-conditioned tall system
        let a = Matrix::from_fn(400, 6, |_, _| rng.normal());
        let b: Vec<f64> = (0..400).map(|_| rng.normal()).collect();
        let fast = lstsq(&a, &b).unwrap();
        let reference = pinv(&a, None).unwrap().matvec(&b).unwrap();
        for (x, y) in fast.iter().zip(&reference) {
            assert!((x - y).abs() < 1e-10, "{x} vs {y}");
        }
        // duplicated column: the minimum-norm solution splits the weight evenly
        let d = Matrix::from_fn(
            300,
            3,
            |i, j| if j == 2 { a.get(i, 0) } else { a.get(i, j) },
        );
        let y: Vec<f64> = (0..300).map(|i| 2.0 * d.get(i, 0) - d.get(i, 1)).collect();
        let x = lstsq(&d, &y).unwrap();
        assert!(
            (x[0] - 1.0).abs() < 1e-9 && (x[2] - 1.0).abs() < 1e-9 && (x[1] + 1.0).abs() < 1e-9,
            "{x:?}"
        );
        let reference = pinv(&d, None).unwrap().matvec(&y).unwrap();
        for (p, q) in x.iter().zip(&reference) {
            assert!((p - q).abs() < 1e-9);
        }
        // a zero column and a wide system still work
        let z = Matrix::from_fn(
            50,
            3,
            |i, j| if j == 1 { 0.0 } else { (i * (j + 1)) as f64 },
        );
        let yz: Vec<f64> = (0..50).map(|i| i as f64).collect();
        assert_eq!(lstsq(&z, &yz).unwrap()[1], 0.0);
        let w = Matrix::from_fn(2, 5, |i, j| (i + j) as f64);
        assert_eq!(lstsq(&w, &[1.0, 2.0]).unwrap().len(), 5);
    }

    /// Tall matrices take the QR-first path: same singular values as direct Jacobi, and
    /// U·S·Vᵀ reconstructs A with orthonormal U, also when A is rank deficient.
    #[test]
    fn tall_svd_via_qr_matches_direct_jacobi() {
        let mut rng = dsml_core::Rng::new(8);
        for rank_deficient in [false, true] {
            let (m, n) = (200, 40);
            let mut a = Matrix::from_fn(m, n, |_, _| rng.next_f64() - 0.5);
            if rank_deficient {
                for i in 0..m {
                    let v = a.get(i, 0) + a.get(i, 1);
                    a.set(i, 5, v);
                }
            }
            let d = svd(&a).unwrap();
            let direct = svd_jacobi(&a);
            for (x, y) in d.s.iter().zip(&direct.s) {
                assert!((x - y).abs() < 1e-9 * (1.0 + y), "{x} vs {y}");
            }
            let mut err: f64 = 0.0;
            for i in 0..m {
                for j in 0..n {
                    let r: f64 = (0..n)
                        .map(|k| d.u.get(i, k) * d.s[k] * d.vt.get(k, j))
                        .sum();
                    err = err.max((r - a.get(i, j)).abs());
                }
            }
            assert!(err < 1e-9, "reconstruction error {err}");
            let rank = d.s.iter().filter(|&&v| v > 1e-9).count();
            for p in 0..rank {
                for q in 0..rank {
                    let dotv: f64 = (0..m).map(|i| d.u.get(i, p) * d.u.get(i, q)).sum();
                    assert!((dotv - f64::from(u8::from(p == q))).abs() < 1e-9);
                }
            }
        }
    }
    /// Sizes that take the SIMD and parallel paths of LU, Cholesky and the solves.
    #[test]
    fn large_lu_cholesky_inverse_residuals() {
        let n = 300;
        let mut rng = dsml_core::Rng::new(5);
        let a = Matrix::from_fn(n, n, |_, _| rng.next_f64() - 0.5);
        let b: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let x = solve(&a, &b).unwrap();
        let r = (0..n)
            .map(|i| (dsml_core::simd::dot(a.row(i), &x) - b[i]).abs())
            .fold(0.0, f64::max);
        assert!(r < 1e-9, "solve residual {r}");
        let inv = inverse(&a).unwrap();
        let p = a.matmul(&inv).unwrap();
        let e = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| (p.get(i, j) - f64::from(u8::from(i == j))).abs())
            .fold(0.0, f64::max);
        assert!(e < 1e-9, "A·A⁻¹ error {e}");
        // SPD: AᵀA + n·I
        let spd = Matrix::from_fn(n, n, |i, j| {
            (0..n).map(|k| a.get(k, i) * a.get(k, j)).sum::<f64>()
                + if i == j { n as f64 } else { 0.0 }
        });
        let l = cholesky(&spd).unwrap();
        let e = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| {
                (dsml_core::simd::dot(&l.row(i)[..=i.min(j)], &l.row(j)[..=i.min(j)])
                    - spd.get(i, j))
                .abs()
            })
            .fold(0.0, f64::max);
        assert!(e < 1e-9, "L·Lᵀ error {e}");
        let y = cholesky_solve(&l, &b);
        let r = (0..n)
            .map(|i| (dsml_core::simd::dot(spd.row(i), &y) - b[i]).abs())
            .fold(0.0, f64::max);
        assert!(r < 1e-9, "cholesky_solve residual {r}");
        // determinants on a copy scaled by 1/n, so that they stay in floating-point range
        let small = Matrix::from_fn(n, n, |i, j| spd.get(i, j) / n as f64);
        let ls = cholesky(&small).unwrap();
        let lu_det = det(&small).unwrap();
        let chol_det: f64 = (0..n).map(|i| ls.get(i, i) * ls.get(i, i)).product();
        assert!(lu_det.is_finite() && lu_det > 0.0, "det {lu_det}");
        assert!((lu_det / chol_det - 1.0).abs() < 1e-8);
    }
    fn m(rows: Vec<Vec<f64>>) -> Matrix {
        Matrix::from_rows(rows).unwrap()
    }

    #[test]
    fn solve_inverse_det() {
        let a = m(vec![vec![4.0, 3.0], vec![6.0, 3.0]]);
        let x = solve(&a, &[10.0, 12.0]).unwrap();
        assert!((x[0] - 1.0).abs() < 1e-10 && (x[1] - 2.0).abs() < 1e-10);
        let inv = inverse(&a).unwrap();
        assert!(a
            .matmul(&inv)
            .unwrap()
            .approx_eq(&Matrix::identity(2), 1e-10));
        assert!((det(&a).unwrap() + 6.0).abs() < 1e-10);
        assert_eq!(det(&m(vec![vec![1.0, 2.0], vec![2.0, 4.0]])).unwrap(), 0.0);
    }

    #[test]
    fn cholesky_qr() {
        let a = m(vec![
            vec![4.0, 2.0, 0.6],
            vec![2.0, 5.0, 1.0],
            vec![0.6, 1.0, 3.0],
        ]);
        let l = cholesky(&a).unwrap();
        assert!(l.matmul(&l.transpose()).unwrap().approx_eq(&a, 1e-10));
        let x = cholesky_solve(&l, &[1.0, 2.0, 3.0]);
        let ax = a.matvec(&x).unwrap();
        assert!((ax[2] - 3.0).abs() < 1e-10);
        let b = m(vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]]);
        let (q, r) = qr(&b).unwrap();
        assert!(q.matmul(&r).unwrap().approx_eq(&b, 1e-10));
        assert!(q
            .transpose()
            .matmul(&q)
            .unwrap()
            .approx_eq(&Matrix::identity(2), 1e-10));
    }

    #[test]
    fn eigen_and_svd() {
        let a = m(vec![vec![2.0, 1.0], vec![1.0, 2.0]]);
        let (vals, vecs) = eigh(&a).unwrap();
        assert!((vals[0] - 3.0).abs() < 1e-10 && (vals[1] - 1.0).abs() < 1e-10);
        let v0 = vecs.col(0);
        let av = a.matvec(&v0).unwrap();
        assert!((av[0] - 3.0 * v0[0]).abs() < 1e-9);

        let b = m(vec![vec![3.0, 2.0, 2.0], vec![2.0, 3.0, -2.0]]);
        let d = svd(&b).unwrap();
        assert!((d.s[0] - 5.0).abs() < 1e-9 && (d.s[1] - 3.0).abs() < 1e-9);
        let mut us = d.u.clone();
        for j in 0..d.s.len() {
            for i in 0..us.nrows() {
                let v = us.get(i, j) * d.s[j];
                us.set(i, j, v);
            }
        }
        let rec = us
            .matmul(&d.vt.select_rows(&(0..d.s.len()).collect::<Vec<_>>()))
            .unwrap();
        assert!(rec.approx_eq(&b, 1e-9));
        let x = lstsq(
            &m(vec![vec![1.0, 1.0], vec![1.0, 2.0], vec![1.0, 3.0]]),
            &[1.0, 2.0, 3.0],
        )
        .unwrap();
        assert!((x[0]).abs() < 1e-9 && (x[1] - 1.0).abs() < 1e-9);
        assert_eq!(rank(&m(vec![vec![1.0, 2.0], vec![2.0, 4.0]])).unwrap(), 1);
    }
}
