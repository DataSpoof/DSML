//! Dense linear algebra: LU, Cholesky, QR (Householder), symmetric eigen-decomposition
//! (cyclic Jacobi), SVD (one-sided Jacobi), least squares, inverse, determinant, pinv.

use dsml_core::matrix::PackedB;
use dsml_core::simd::Rotation;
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
    let d = m.as_mut_slice();
    let mut panel = Vec::new();
    for k0 in (0..n).step_by(NB) {
        let k1 = (k0 + NB).min(n);
        let w = k1 - k0;
        // factor columns k0..k1 in a compact copy, swapping whole rows of the matrix as we go
        panel.clear();
        for row in d[k0 * n..].chunks(n) {
            panel.extend_from_slice(&row[k0..k1]);
        }
        for k in 0..w {
            let (mut p, mut best) = (k, 0.0);
            for i in k..n - k0 {
                let v = panel[i * w + k].abs();
                if v > best {
                    (p, best) = (i, v);
                }
            }
            if best < EPS {
                return Err(DsmlError::numerical(
                    "matrix is singular (or nearly singular) in LU decomposition",
                ));
            }
            if p != k {
                swap_rows(&mut panel, w, k, p);
                swap_rows(d, n, k0 + k, k0 + p);
                perm.swap(k0 + k, k0 + p);
                sign = -sign;
            }
            let (head, rest) = panel.split_at_mut((k + 1) * w);
            let pivot_row = &head[k * w..];
            dsml_core::simd::vectorize(|| {
                for row in rest.chunks_exact_mut(w) {
                    let f = row[k] / pivot_row[k];
                    row[k] = f;
                    for (x, p) in row[k + 1..].iter_mut().zip(&pivot_row[k + 1..]) {
                        *x -= f * p;
                    }
                }
            });
        }
        for (row, p) in d[k0 * n..].chunks_mut(n).zip(panel.chunks(w)) {
            row[k0..k1].copy_from_slice(p);
        }
        if k1 == n {
            break;
        }
        // the rows of U right of the panel, then one matrix product for everything below them
        let (top, below) = d.split_at_mut(k1 * n);
        for i in k0 + 1..k1 {
            let (done, cur) = top.split_at_mut(i * n);
            for j in k0..i {
                let f = panel[(i - k0) * w + j - k0];
                dsml_core::simd::axpy(-f, &done[j * n + k1..(j + 1) * n], &mut cur[k1..n]);
            }
        }
        let u: Vec<f64> = top[k0 * n..]
            .chunks(n)
            .flat_map(|r| r[k1..].iter().map(|v| -v))
            .collect();
        let u = PackedB::new(&u, n - k1, w, n - k1);
        let l = &panel[w * w..];
        update_rows(below, n, w * (n - k1), |r0, block| {
            let rows = block.len() / n;
            u.add_product(&l[r0 * w..], w, rows, n - k1, &mut block[k1..], n);
        });
    }
    Ok((m, perm, sign))
}

/// Columns factored at a time by the blocked decompositions.
const NB: usize = 64;

fn swap_rows(d: &mut [f64], width: usize, a: usize, b: usize) {
    let (top, bottom) = d.split_at_mut(b * width);
    top[a * width..(a + 1) * width].swap_with_slice(&mut bottom[..width]);
}

/// Call `f(first_row, rows)` on blocks of rows of `d`, in parallel when `flops_per_row` makes it
/// worthwhile.
fn update_rows(
    d: &mut [f64],
    width: usize,
    flops_per_row: usize,
    f: impl Fn(usize, &mut [f64]) + Sync,
) {
    const ROWS: usize = 48;
    if d.len() / width.max(1) * flops_per_row < 2_000_000 {
        f(0, d);
    } else {
        dsml_core::parallel::par_chunks_mut_dynamic(d, ROWS * width, |i, block| f(i * ROWS, block));
    }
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
    let mut l = Matrix::from_fn(n, n, |i, j| if j <= i { a.get(i, j) } else { 0.0 });
    let d = l.as_mut_slice();
    for k0 in (0..n).step_by(NB) {
        let k1 = (k0 + NB).min(n);
        let (top, below) = d.split_at_mut(k1 * n);
        // the diagonal block; earlier columns have already been subtracted
        for i in k0..k1 {
            let (prev, cur) = top.split_at_mut(i * n);
            let ri = &mut cur[k0..=i];
            chol_row(ri, prev, n, k0);
            let s = ri[i - k0];
            // `!(s > 0)` also catches NaN
            if s.is_nan() || s <= 0.0 {
                return Err(DsmlError::numerical(format!(
                    "matrix is not positive definite (pivot {i} = {s:.3e}); add regularisation"
                )));
            }
            ri[i - k0] = s.sqrt();
        }
        if k1 == n {
            break;
        }
        // the columns below it, row by row
        let w = k1 - k0;
        let diag = &top[..];
        update_rows(below, n, w * w, |_, block| {
            for row in block.chunks_mut(n) {
                let ri = &mut row[k0..k1];
                for j in 0..w {
                    let rj = &diag[(k0 + j) * n + k0..];
                    ri[j] = (ri[j] - dot(&ri[..j], &rj[..j])) / rj[j];
                }
            }
        });
        // and the product of that panel with itself, lower triangle only
        let panel: Vec<f64> = below
            .chunks(n)
            .flat_map(|r| r[k0..k1].iter().copied())
            .collect();
        let rest = n - k1;
        let mut neg_t = vec![0.0; w * rest];
        for (r, row) in panel.chunks(w).enumerate() {
            for (j, v) in row.iter().enumerate() {
                neg_t[j * rest + r] = -v;
            }
        }
        let neg_t = PackedB::new(&neg_t, rest, w, rest);
        update_rows(below, n, w * rest / 2, |r0, block| {
            // in small steps, to do little work above the diagonal
            for (s, part) in block.chunks_mut(24 * n).enumerate() {
                let (first, rows) = (r0 + s * 24, part.len() / n);
                let cols = first + rows;
                neg_t.add_product(&panel[first * w..], w, rows, cols, &mut part[k1..], n);
                for (r, row) in part.chunks_mut(n).enumerate() {
                    row[k1 + first + r + 1..k1 + cols].fill(0.0);
                }
            }
        });
    }
    Ok(l)
}

/// Row `i` of a Cholesky block that starts at column `k0`: `ri` holds columns `k0..=i` and `prev`
/// the finished rows above. The last entry is left as the pivot before its square root.
fn chol_row(ri: &mut [f64], prev: &[f64], n: usize, k0: usize) {
    let w = ri.len() - 1;
    for j in 0..w {
        let rj = &prev[(k0 + j) * n + k0..];
        ri[j] = (ri[j] - dot(&ri[..j], &rj[..j])) / rj[j];
    }
    ri[w] -= dot(&ri[..w], &ri[..w]);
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
    // (first column, reflectors as an m x w matrix, their triangular factor)
    let mut panels: Vec<(usize, Vec<f64>, Vec<f64>)> = Vec::new();
    for k0 in (0..n).step_by(NB_QR) {
        let k1 = (k0 + NB_QR).min(n);
        let w = k1 - k0;
        let mut v = vec![0.0; m * w];
        let mut t = vec![0.0; w * w];
        for k in k0..k1 {
            let col = &rt.row(k)[k..];
            let norm = dot(col, col).sqrt();
            if norm < EPS {
                continue; // this reflector is the identity: its column of T stays zero
            }
            let mut h = col.to_vec();
            h[0] -= if h[0] > 0.0 { -norm } else { norm };
            let hn = dot(&h, &h).sqrt();
            h.iter_mut().for_each(|x| *x /= hn);
            apply_reflector(&mut rt.as_mut_slice()[k * m..k1 * m], m, k, &h, parallel);
            // H_1 ... H_j = I - V T Vᵀ, where T grows by one column per reflector
            let j = k - k0;
            let mut vh = vec![0.0; j];
            for (row, x) in v[k * w..].chunks(w).zip(&h) {
                for (a, b) in vh.iter_mut().zip(row) {
                    *a += b * x;
                }
            }
            for i in 0..j {
                t[i * w + j] = -2.0 * dot(&t[i * w..i * w + j], &vh);
            }
            t[j * w + j] = 2.0;
            for (row, x) in v[k * w..].chunks_mut(w).zip(&h) {
                row[j] = *x;
            }
        }
        if k1 < n {
            apply_block(&mut rt.as_mut_slice()[k1 * m..], m, k0, &v, &t, false);
        }
        panels.push((k0, v, t));
    }
    // thin Q: apply the reflectors in reverse to the first n columns of I
    let mut qt = Matrix::zeros(n, m);
    for j in 0..n {
        qt.set(j, j, 1.0);
    }
    for (k0, v, t) in panels.iter().rev() {
        // columns before k0 are still columns of I, which these reflectors do not touch
        apply_block(&mut qt.as_mut_slice()[k0 * m..], m, *k0, v, t, true);
    }
    let rr = Matrix::from_fn(n, n, |i, j| if i <= j { rt.get(j, i) } else { 0.0 });
    Ok((qt.transpose(), rr))
}

/// The triangular factor `R` of [`qr`] alone, on this thread. `A` may have fewer rows than columns.
///
/// `R` has the same singular values and right singular vectors as `A`, so long matrices can be
/// reduced block by block (and the blocks in parallel) before an SVD that needs no `U`.
pub fn qr_r(a: &Matrix) -> Matrix {
    let (m, n) = a.shape();
    let mut rt = a.transpose();
    let steps = m.min(n);
    for k in 0..steps {
        let col = &rt.row(k)[k..];
        let norm = dot(col, col).sqrt();
        if norm < EPS {
            continue;
        }
        let mut h = col.to_vec();
        h[0] -= if h[0] > 0.0 { -norm } else { norm };
        let hn = dot(&h, &h).sqrt();
        h.iter_mut().for_each(|x| *x /= hn);
        apply_reflector(&mut rt.as_mut_slice()[k * m..], m, k, &h, false);
    }
    Matrix::from_fn(steps, n, |i, j| if i <= j { rt.get(j, i) } else { 0.0 })
}

/// Reflectors applied together by [`qr`].
const NB_QR: usize = 32;

/// `C -= C V S Vᵀ` for the rows of `C` (`m` values each), where `S` is `T` or its transpose and
/// `V` (`m x w`) is zero above row `k0`.
fn apply_block(c: &mut [f64], m: usize, k0: usize, v: &[f64], t: &[f64], transposed: bool) {
    let w = v.len() / m;
    let len = m - k0;
    let v = &v[k0 * w..];
    let mut vt = vec![0.0; w * len];
    for (r, row) in v.chunks(w).enumerate() {
        for (j, x) in row.iter().enumerate() {
            vt[j * len + r] = *x;
        }
    }
    // S Vᵀ, negated
    let mut svt = vec![0.0; w * len];
    for (i, out) in svt.chunks_mut(len).enumerate() {
        for j in 0..w {
            let s = if transposed {
                t[j * w + i]
            } else {
                t[i * w + j]
            };
            if s != 0.0 {
                dsml_core::simd::axpy(-s, &vt[j * len..(j + 1) * len], out);
            }
        }
    }
    let (v, svt) = (PackedB::new(v, w, len, w), PackedB::new(&svt, len, w, len));
    update_rows(c, m, 2 * w * len, |_, block| {
        let rows = block.len() / m;
        let mut cv = vec![0.0; rows * w];
        v.add_product(&block[k0..], m, rows, w, &mut cv, w);
        svt.add_product(&cv, w, rows, len, &mut block[k0..], m);
    });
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
/// Householder reduction to tridiagonal form, in blocks as in LAPACK's `dsytrd`, followed by the
/// implicit QL algorithm (EISPACK `tql2`), whose rotations are applied to the eigenvectors in
/// batches and in parallel. Only the lower triangle of `a` is read.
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
    let mut m = Matrix::from_fn(n, n, |r, c| a.get(r.max(c), r.min(c)));
    let (mut d, mut e, reflectors) = tridiagonalize(&mut m);
    drop(m);
    let q = form_q(n, &reflectors);
    // Rows of Q split into narrow blocks, each stored by columns. A rotation of two columns of Q then
    // combines two short neighbouring slices, and the blocks are independent of each other.
    let width = (160 * 1024 / (8 * n)).clamp(8, 64) / 8 * 8;
    let mut blocks: Vec<Vec<f64>> = (0..n.div_ceil(width))
        .map(|b| {
            let r0 = b * width;
            let w = (n - r0).min(width);
            let mut out = vec![0.0; w * n];
            for r in 0..w {
                for (c, v) in q.row(r0 + r).iter().enumerate() {
                    out[c * w + r] = *v;
                }
            }
            out
        })
        .collect();
    drop(q);
    tridiagonal_ql(&mut d, &mut e, |rotations| {
        let work = |b: &mut Vec<f64>| {
            let w = b.len() / n;
            dsml_core::simd::rotate_rows(b, w, rotations);
        };
        if rotations.len() * n < 200_000 {
            blocks.iter_mut().for_each(work);
        } else {
            dsml_core::parallel::par_chunks_mut_dynamic(&mut blocks, 1, |_, b| work(&mut b[0]));
        }
    })?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[j].total_cmp(&d[i]));
    let vals: Vec<f64> = order.iter().map(|&i| d[i]).collect();
    let vecs = Matrix::from_fn(n, n, |r, j| {
        let b = &blocks[r / width];
        b[order[j] * (b.len() / n) + r % width]
    });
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

/// Reflectors combined by [`form_q`]: first row, `V` (`(n - first) x w`) and `T` with
/// `H_1 ... H_w = I - V T Vᵀ`.
type Reflectors = Vec<(usize, Vec<f64>, Vec<f64>)>;

/// Reduce the symmetric matrix `m` (overwritten) to tridiagonal form: returns the diagonal, the
/// sub-diagonal (`e[i]` couples `i` and `i + 1`; the last entry is 0) and the reflectors.
fn tridiagonalize(m: &mut Matrix) -> (Vec<f64>, Vec<f64>, Reflectors) {
    let n = m.nrows();
    let (mut d, mut e) = (vec![0.0; n], vec![0.0; n]);
    let mut out = Vec::new();
    let last = n.saturating_sub(2); // columns that need a reflector: 0..last
    for k0 in (0..last).step_by(NB_QR) {
        let k1 = (k0 + NB_QR).min(last);
        let w = k1 - k0;
        // column p of V and W, stored as rows and indexed from row k0 + 1 of the matrix
        let len = n - k0 - 1;
        let (mut v, mut u) = (vec![0.0; w * len], vec![0.0; w * len]);
        let mut t = vec![0.0; w * w];
        for k in k0..k1 {
            let p = k - k0;
            // row k of the matrix with the pending updates V Wᵀ + W Vᵀ applied
            let mut x = m.row(k)[k..].to_vec();
            for q in 0..p {
                let (vq, uq) = (&v[q * len..(q + 1) * len], &u[q * len..(q + 1) * len]);
                let at = p - 1; // position of row k
                dsml_core::simd::axpy(-uq[at], &vq[at..], &mut x);
                dsml_core::simd::axpy(-vq[at], &uq[at..], &mut x);
            }
            d[k] = x[0];
            let h = &mut x[1..];
            // scaled, so that squaring cannot overflow or underflow
            let scale = h.iter().fold(0.0f64, |s, v| s.max(v.abs()));
            if scale == 0.0 {
                continue; // already tridiagonal here: the reflector is the identity
            }
            h.iter_mut().for_each(|v| *v /= scale);
            let norm = dot(h, h).sqrt();
            let alpha = if h[0] > 0.0 { -norm } else { norm };
            e[k] = alpha * scale;
            h[0] -= alpha;
            let hn = dot(h, h).sqrt();
            h.iter_mut().for_each(|v| *v /= hn); // H = I - 2 h hᵀ
            let h = &*h;
            // y = 2 (A - V Wᵀ - W Vᵀ) h on the rows below k, then w = y - h (hᵀ y)
            let mut y = vec![0.0; h.len()];
            let row = |i: usize| &m.row(k + 1 + i)[k + 1..];
            if h.len() >= 1200 {
                let threads = dsml_core::parallel::default_threads();
                let per = h.len().div_ceil(threads.max(1));
                dsml_core::parallel::par_chunks_mut(&mut y, per, |c, part| {
                    for (i, o) in part.iter_mut().enumerate() {
                        *o = dot(row(c * per + i), h);
                    }
                });
            } else {
                for (i, o) in y.iter_mut().enumerate() {
                    *o = dot(row(i), h);
                }
            }
            let mut vh = vec![0.0; p];
            for q in 0..p {
                let (vq, uq) = (
                    &v[q * len + p..(q + 1) * len],
                    &u[q * len + p..(q + 1) * len],
                );
                let (a, b) = (dot(vq, h), dot(uq, h));
                dsml_core::simd::axpy(-b, vq, &mut y);
                dsml_core::simd::axpy(-a, uq, &mut y);
                vh[q] = a;
            }
            y.iter_mut().for_each(|v| *v *= 2.0);
            dsml_core::simd::axpy(-dot(h, &y), h, &mut y);
            for i in 0..p {
                t[i * w + p] = -2.0 * dot(&t[i * w..i * w + p], &vh);
            }
            t[p * w + p] = 2.0;
            v[p * len + p..(p + 1) * len].copy_from_slice(h);
            u[p * len + p..(p + 1) * len].copy_from_slice(&y);
        }
        // trailing part: A -= V Wᵀ + W Vᵀ
        let rest = n - k1;
        let mut right = vec![0.0; 2 * w * rest];
        let mut left = vec![0.0; 2 * w * rest];
        for p in 0..w {
            let (vp, up) = (&v[p * len + w - 1..], &u[p * len + w - 1..]);
            for r in 0..rest {
                left[r * 2 * w + p] = vp[r];
                left[r * 2 * w + w + p] = up[r];
                right[p * rest + r] = -up[r];
                right[(w + p) * rest + r] = -vp[r];
            }
        }
        let right = PackedB::new(&right, rest, 2 * w, rest);
        update_rows(
            &mut m.as_mut_slice()[k1 * n..],
            n,
            2 * w * rest,
            |r0, block| {
                let rows = block.len() / n;
                right.add_product(&left[r0 * 2 * w..], 2 * w, rows, rest, &mut block[k1..], n);
            },
        );
        let mut by_row = vec![0.0; w * len];
        for (p, col) in v.chunks(len).enumerate() {
            for (r, x) in col.iter().enumerate() {
                by_row[r * w + p] = *x;
            }
        }
        out.push((k0 + 1, by_row, t));
    }
    if n >= 2 {
        d[n - 2] = m.get(n - 2, n - 2);
        e[n - 2] = m.get(n - 1, n - 2);
    }
    d[n - 1] = m.get(n - 1, n - 1);
    (d, e, out)
}

/// The product of all reflectors.
fn form_q(n: usize, reflectors: &Reflectors) -> Matrix {
    let mut q = Matrix::identity(n);
    for (first, v, t) in reflectors.iter().rev() {
        let (first, len) = (*first, n - *first);
        let w = v.len() / len;
        // Q -= V (T (Vᵀ Q)); rows and columns before `first` are still those of I
        let mut vt = vec![0.0; w * len];
        for (r, row) in v.chunks(w).enumerate() {
            for (j, x) in row.iter().enumerate() {
                vt[j * len + r] = *x;
            }
        }
        let rows: Vec<f64> = q.as_slice()[first * n..]
            .chunks(n)
            .flat_map(|r| r[first..].iter().copied())
            .collect();
        let vt = Matrix::from_vec(w, len, vt).expect("w x len");
        let rows = Matrix::from_vec(len, len, rows).expect("len x len");
        let tv = Matrix::from_vec(w, w, t.iter().map(|x| -x).collect())
            .and_then(|t| t.matmul(&vt.matmul(&rows)?))
            .expect("shapes agree");
        let tv = PackedB::new(tv.as_slice(), len, w, len);
        update_rows(
            &mut q.as_mut_slice()[first * n..],
            n,
            w * len,
            |r0, block| {
                let k = block.len() / n;
                tv.add_product(&v[r0 * w..], w, k, len, &mut block[first..], n);
            },
        );
    }
    q
}

/// Implicit QL iteration on the tridiagonal (`d`, `e`). The rotations of the eigenvector columns are
/// handed to `apply` in batches, in order.
fn tridiagonal_ql(d: &mut [f64], e: &mut [f64], mut apply: impl FnMut(&[Rotation])) -> Result<()> {
    let n = d.len();
    let mut rotations: Vec<Rotation> = Vec::new();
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
                    rotations.push(Rotation {
                        row: i as u32,
                        c,
                        s,
                    });
                }
                if rotations.len() >= 100_000 {
                    apply(&rotations);
                    rotations.clear();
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
    apply(&rotations);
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

/// Columns `W` of the working matrix and the matching columns of `V`, one after the other: column
/// `i` is `data[i * (m + n)..]`, its first `m` values belong to `W`.
struct JacobiBlock {
    data: Vec<f64>,
    /// Squared length of the `W` part of every column.
    norms: Vec<f64>,
}

/// Orthogonalise columns `p` and `q` (`m` values, then the part of `V`). True if they were not yet.
#[inline]
fn jacobi_pair(p: &mut [f64], q: &mut [f64], np: &mut f64, nq: &mut f64, m: usize) -> bool {
    let gamma = dot(&p[..m], &q[..m]);
    if gamma.abs() <= 1e-15 * (*np * *nq).sqrt() || gamma == 0.0 {
        return false;
    }
    let zeta = (*nq - *np) / (2.0 * gamma);
    let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
    let t = if zeta == 0.0 { 1.0 } else { t };
    let c = 1.0 / (1.0 + t * t).sqrt();
    dsml_core::simd::rotate_pair(p, q, c, c * t);
    *np = dot(&p[..m], &p[..m]);
    *nq = dot(&q[..m], &q[..m]);
    true
}

/// All pairs within a block.
fn jacobi_inside(b: &mut JacobiBlock, len: usize, m: usize) -> bool {
    let mut rotated = false;
    for q in 1..b.norms.len() {
        let (lo, hi) = b.data.split_at_mut(q * len);
        let (nlo, nhi) = b.norms.split_at_mut(q);
        for (p, np) in lo.chunks_exact_mut(len).zip(nlo) {
            rotated |= jacobi_pair(p, &mut hi[..len], np, &mut nhi[0], m);
        }
    }
    rotated
}

/// All pairs of one column of `a` and one of `b`.
fn jacobi_between(a: &mut JacobiBlock, b: &mut JacobiBlock, len: usize, m: usize) -> bool {
    let mut rotated = false;
    for (p, np) in a.data.chunks_exact_mut(len).zip(&mut a.norms) {
        for (q, nq) in b.data.chunks_exact_mut(len).zip(&mut b.norms) {
            rotated |= jacobi_pair(p, q, np, nq, m);
        }
    }
    rotated
}

/// One-sided Jacobi on `m × n` (`m ≥ n`). The columns are split into blocks. In every step of a
/// sweep each block meets one other block, so the pairs of blocks can be handled in parallel, and
/// after a sweep every two columns have met once. The number of blocks depends on `n` only, so
/// the result does not depend on the number of threads.
fn svd_jacobi(a: &Matrix) -> Svd {
    let (m, n) = a.shape();
    let len = m + n;
    let count = if n < 64 {
        1
    } else {
        (n / 16).clamp(4, 24) / 2 * 2
    };
    let starts: Vec<usize> = (0..=count).map(|i| i * n / count).collect();
    let mut blocks: Vec<Option<JacobiBlock>> = starts
        .windows(2)
        .map(|r| {
            let mut data = vec![0.0; (r[1] - r[0]) * len];
            for (col, j) in data.chunks_exact_mut(len).zip(r[0]..) {
                (0..m).for_each(|i| col[i] = a.get(i, j));
                col[m + j] = 1.0;
            }
            let norms = data.chunks_exact(len).map(|c| dot(&c[..m], &c[..m]));
            let norms = norms.collect();
            Some(JacobiBlock { data, norms })
        })
        .collect();
    for _sweep in 0..60 {
        let mut rotated = false;
        if count == 1 {
            rotated = jacobi_inside(blocks[0].as_mut().expect("one block"), len, m);
        }
        // round-robin tournament: block 0 stays, the others move one seat per step
        for step in 0..count.max(1) - 1 {
            let seat = |i: usize| match i {
                0 => 0,
                _ => 1 + (i - 1 + step) % (count - 1),
            };
            let pairs: Vec<(usize, usize)> = (0..count / 2)
                .map(|i| (seat(i), seat(count - 1 - i)))
                .collect();
            let tasks: Vec<(JacobiBlock, JacobiBlock)> = pairs
                .iter()
                .map(|&(i, j)| {
                    let mut take = |x: usize| blocks[x].take().expect("each block sits once");
                    (take(i), take(j))
                })
                .collect();
            let done = dsml_core::parallel::pool_map(tasks, move |(mut p, mut q)| {
                let mut any = false;
                if step == 0 {
                    any |= jacobi_inside(&mut p, len, m);
                    any |= jacobi_inside(&mut q, len, m);
                }
                any |= jacobi_between(&mut p, &mut q, len, m);
                (p, q, any)
            });
            for ((i, j), (p, q, any)) in pairs.into_iter().zip(done) {
                blocks[i] = Some(p);
                blocks[j] = Some(q);
                rotated |= any;
            }
        }
        if !rotated {
            break;
        }
    }
    let columns: Vec<&[f64]> = blocks
        .iter()
        .flat_map(|b| b.as_ref().expect("all are back").data.chunks_exact(len))
        .collect();
    let mut sv: Vec<(f64, usize)> = (0..n)
        .map(|p| (dot(&columns[p][..m], &columns[p][..m]).sqrt(), p))
        .collect();
    sv.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut u = Matrix::zeros(m, n);
    let mut vt = Matrix::zeros(n, n);
    let mut s = Vec::with_capacity(n);
    for (k, &(sigma, p)) in sv.iter().enumerate() {
        s.push(sigma);
        let (wp, vp) = columns[p].split_at(m);
        for i in 0..m {
            u.set(i, k, if sigma > EPS { wp[i] / sigma } else { 0.0 });
        }
        vt.row_mut(k).copy_from_slice(vp);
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

    /// Sizes around the block borders, and one with many blocks.
    #[test]
    fn blocked_factorisations_reconstruct_their_input() {
        let mut rng = dsml_core::Rng::new(3);
        for n in [1usize, 2, 3, 31, 33, 63, 64, 65, 130, 257] {
            let a = Matrix::from_fn(n, n, |_, _| rng.normal());
            let scale = a.frobenius_norm();
            let (f, perm, _) = lu(&a).unwrap();
            let l = Matrix::from_fn(n, n, |i, j| match i.cmp(&j) {
                std::cmp::Ordering::Greater => f.get(i, j),
                std::cmp::Ordering::Equal => 1.0,
                std::cmp::Ordering::Less => 0.0,
            });
            let u = Matrix::from_fn(n, n, |i, j| if i <= j { f.get(i, j) } else { 0.0 });
            let pa = a.select_rows(&perm);
            assert!(
                l.matmul(&u).unwrap().approx_eq(&pa, 1e-12 * scale),
                "lu {n}"
            );

            let mut spd = a.matmul(&a.transpose()).unwrap();
            (0..n).for_each(|i| spd.set(i, i, spd.get(i, i) + 1.0));
            // only the lower triangle may be read
            let mut lower = spd.clone();
            (0..n).for_each(|i| lower.row_mut(i)[i + 1..].fill(f64::NAN));
            let l = cholesky(&lower).unwrap();
            let back = l.matmul(&l.transpose()).unwrap();
            assert!(back.approx_eq(&spd, 1e-12 * scale * scale), "cholesky {n}");
            assert!((0..n).all(|i| l.row(i)[i + 1..].iter().all(|v| *v == 0.0)));

            let sym = Matrix::from_fn(n, n, |i, j| a.get(i, j) + a.get(j, i));
            let (vals, vecs) = eigh(&sym).unwrap();
            let av = sym.matmul(&vecs).unwrap();
            let vd = Matrix::from_fn(n, n, |i, j| vecs.get(i, j) * vals[j]);
            assert!(av.approx_eq(&vd, 1e-12 * scale), "eigh {n}");
            let eye = Matrix::identity(n);
            let vtv = vecs.transpose().matmul(&vecs).unwrap();
            assert!(vtv.approx_eq(&eye, 1e-12), "eigenvectors {n}");

            for m in [n, 2 * n + 1] {
                let b = Matrix::from_fn(m, n, |_, _| rng.normal());
                let (q, r) = qr(&b).unwrap();
                assert!(q.matmul(&r).unwrap().approx_eq(&b, 1e-12 * scale), "qr {n}");
                let qtq = q.transpose().matmul(&q).unwrap();
                assert!(qtq.approx_eq(&eye, 1e-12), "Q {n}");
                let d = svd(&b).unwrap();
                let us = Matrix::from_fn(m, n, |i, j| d.u.get(i, j) * d.s[j]);
                assert!(
                    us.matmul(&d.vt).unwrap().approx_eq(&b, 1e-12 * scale),
                    "svd {n}"
                );
                let utu = d.u.transpose().matmul(&d.u).unwrap();
                assert!(utu.approx_eq(&eye, 1e-11), "U {n}");
                assert!(d.s.windows(2).all(|w| w[0] >= w[1]));
            }
        }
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
