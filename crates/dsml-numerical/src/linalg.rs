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
    for k in 0..n {
        let (mut p, mut best) = (k, m.get(k, k).abs());
        for i in k + 1..n {
            if m.get(i, k).abs() > best {
                best = m.get(i, k).abs();
                p = i;
            }
        }
        if best < EPS {
            return Err(DsmlError::numerical(
                "matrix is singular (or nearly singular) in LU decomposition",
            ));
        }
        if p != k {
            for j in 0..n {
                let t = m.get(k, j);
                m.set(k, j, m.get(p, j));
                m.set(p, j, t);
            }
            perm.swap(k, p);
            sign = -sign;
        }
        let pivot = m.get(k, k);
        for i in k + 1..n {
            let f = m.get(i, k) / pivot;
            m.set(i, k, f);
            if f != 0.0 {
                for j in k + 1..n {
                    let v = m.get(i, j) - f * m.get(k, j);
                    m.set(i, j, v);
                }
            }
        }
    }
    Ok((m, perm, sign))
}

fn lu_solve(lu: &Matrix, perm: &[usize], b: &[f64]) -> Vec<f64> {
    let n = lu.nrows();
    let mut y: Vec<f64> = perm.iter().map(|&p| b[p]).collect();
    for i in 0..n {
        for k in 0..i {
            y[i] -= lu.get(i, k) * y[k];
        }
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            y[i] -= lu.get(i, k) * y[k];
        }
        y[i] /= lu.get(i, i);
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
    let mut out = Matrix::zeros(b.nrows(), b.ncols());
    for c in 0..b.ncols() {
        let x = lu_solve(&m, &p, &b.col(c));
        out.set_col(c, &x);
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
    for i in 0..n {
        for j in 0..=i {
            let mut s = a.get(i, j);
            for k in 0..j {
                s -= l.get(i, k) * l.get(j, k);
            }
            if i == j {
                if s <= 0.0 {
                    return Err(DsmlError::numerical(format!(
                        "matrix is not positive definite (pivot {i} = {s:.3e}); add regularisation"
                    )));
                }
                l.set(i, i, s.sqrt());
            } else {
                l.set(i, j, s / l.get(j, j));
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
        for k in 0..i {
            y[i] -= l.get(i, k) * y[k];
        }
        y[i] /= l.get(i, i);
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            y[i] -= l.get(k, i) * y[k];
        }
        y[i] /= l.get(i, i);
    }
    y
}

/// Householder QR of an m x n matrix (m >= n): returns thin (Q m x n, R n x n).
pub fn qr(a: &Matrix) -> Result<(Matrix, Matrix)> {
    let (m, n) = a.shape();
    if m < n {
        return Err(DsmlError::invalid(format!(
            "qr requires rows >= cols, got {m}x{n}"
        )));
    }
    let mut r = a.clone();
    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(n);
    for k in 0..n {
        let mut v: Vec<f64> = (k..m).map(|i| r.get(i, k)).collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm < EPS {
            vs.push(vec![0.0; m - k]);
            continue;
        }
        let alpha = if v[0] > 0.0 { -norm } else { norm };
        v[0] -= alpha;
        let vn = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.iter_mut().for_each(|x| *x /= vn);
        for j in k..n {
            let d: f64 = (k..m).map(|i| v[i - k] * r.get(i, j)).sum();
            for i in k..m {
                let val = r.get(i, j) - 2.0 * v[i - k] * d;
                r.set(i, j, val);
            }
        }
        vs.push(v);
    }
    // Build thin Q by applying reflectors to the first n columns of I.
    let mut q = Matrix::zeros(m, n);
    for j in 0..n {
        q.set(j, j, 1.0);
    }
    for k in (0..n).rev() {
        let v = &vs[k];
        for j in 0..n {
            let d: f64 = (k..m).map(|i| v[i - k] * q.get(i, j)).sum();
            if d != 0.0 {
                for i in k..m {
                    let val = q.get(i, j) - 2.0 * v[i - k] * d;
                    q.set(i, j, val);
                }
            }
        }
    }
    let mut rr = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            rr.set(i, j, r.get(i, j));
        }
    }
    Ok((q, rr))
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

/// Symmetric eigen-decomposition via cyclic Jacobi. Returns eigenvalues sorted in
/// descending order and the matching eigenvectors as matrix columns.
pub fn eigh(a: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err(DsmlError::shape("eigh (square)", n, a.ncols()));
    }
    let mut m = a.clone();
    let mut v = Matrix::identity(n);
    for _sweep in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| m.get(i, j).powi(2))
            .sum();
        if off < 1e-22 * (1.0 + m.frobenius_norm().powi(2)) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = m.get(p, q);
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (m.get(q, q) - m.get(p, p)) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let mkp = m.get(k, p);
                    let mkq = m.get(k, q);
                    m.set(k, p, c * mkp - s * mkq);
                    m.set(k, q, s * mkp + c * mkq);
                }
                for k in 0..n {
                    let mpk = m.get(p, k);
                    let mqk = m.get(q, k);
                    m.set(p, k, c * mpk - s * mqk);
                    m.set(q, k, s * mpk + c * mqk);
                }
                for k in 0..n {
                    let vkp = v.get(k, p);
                    let vkq = v.get(k, q);
                    v.set(k, p, c * vkp - s * vkq);
                    v.set(k, q, s * vkp + c * vkq);
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    let vals = m.diag();
    order.sort_by(|&i, &j| {
        vals[j]
            .partial_cmp(&vals[i])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let sorted_vals: Vec<f64> = order.iter().map(|&i| vals[i]).collect();
    Ok((sorted_vals, v.select_cols(&order)))
}

/// Thin singular value decomposition `A = U diag(S) Vᵀ`.
#[derive(Clone, Debug)]
pub struct Svd {
    pub u: Matrix,
    pub s: Vec<f64>,
    pub vt: Matrix,
}

/// SVD by one-sided (Hestenes) Jacobi. Singular values sorted descending.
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
    // Work on columns of A stored as rows of W (n x m) for contiguous access.
    let mut w = a.transpose();
    let mut v = Matrix::identity(n);
    for _sweep in 0..60 {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (alpha, beta, gamma) = {
                    let wp = w.row(p);
                    let wq = w.row(q);
                    let mut al = 0.0;
                    let mut be = 0.0;
                    let mut ga = 0.0;
                    for i in 0..m {
                        al += wp[i] * wp[i];
                        be += wq[i] * wq[i];
                        ga += wp[i] * wq[i];
                    }
                    (al, be, ga)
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
                for i in 0..m {
                    let x = w.get(p, i);
                    let y = w.get(q, i);
                    w.set(p, i, c * x - s * y);
                    w.set(q, i, s * x + c * y);
                }
                for i in 0..n {
                    let x = v.get(i, p);
                    let y = v.get(i, q);
                    v.set(i, p, c * x - s * y);
                    v.set(i, q, s * x + c * y);
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let mut sv: Vec<(f64, usize)> = (0..n)
        .map(|p| (w.row(p).iter().map(|x| x * x).sum::<f64>().sqrt(), p))
        .collect();
    sv.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut u = Matrix::zeros(m, n);
    let mut vt = Matrix::zeros(n, n);
    let mut s = Vec::with_capacity(n);
    for (k, &(sigma, p)) in sv.iter().enumerate() {
        s.push(sigma);
        for i in 0..m {
            u.set(
                i,
                k,
                if sigma > EPS {
                    w.get(p, i) / sigma
                } else {
                    0.0
                },
            );
        }
        for i in 0..n {
            vt.set(k, i, v.get(i, p));
        }
    }
    Ok(Svd { u, s, vt })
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
