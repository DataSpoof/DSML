//! Row-major dense matrix of `f64`.

use crate::error::{DsmlError, Result};
use crate::parallel;
use crate::simd;
use std::fmt;
use std::ops::{Index, IndexMut};

/// A contiguous, row-major dense matrix.
#[derive(Clone, PartialEq, Default)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl fmt::Debug for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Matrix {}x{} [", self.rows, self.cols)?;
        for r in 0..self.rows.min(8) {
            let row: Vec<String> = self
                .row(r)
                .iter()
                .take(8)
                .map(|v| format!("{v:.4}"))
                .collect();
            writeln!(
                f,
                "  [{}{}]",
                row.join(", "),
                if self.cols > 8 { ", ..." } else { "" }
            )?;
        }
        if self.rows > 8 {
            writeln!(f, "  ...")?;
        }
        write!(f, "]")
    }
}

impl Matrix {
    /// All-zero matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Matrix {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }
    /// Matrix filled with `value`.
    pub fn filled(rows: usize, cols: usize, value: f64) -> Self {
        Matrix {
            rows,
            cols,
            data: vec![value; rows * cols],
        }
    }
    /// Identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Matrix::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }
    /// Build from a flat row-major buffer.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if rows * cols != data.len() {
            return Err(DsmlError::shape(
                "Matrix::from_vec",
                rows * cols,
                data.len(),
            ));
        }
        Ok(Matrix { rows, cols, data })
    }
    /// Build from nested rows. All rows must have equal length.
    pub fn from_rows(rows: Vec<Vec<f64>>) -> Result<Self> {
        let n = rows.len();
        if n == 0 {
            return Ok(Matrix::zeros(0, 0));
        }
        let cols = rows[0].len();
        let mut data = Vec::with_capacity(n * cols);
        for (i, r) in rows.into_iter().enumerate() {
            if r.len() != cols {
                return Err(DsmlError::shape(
                    format!("Matrix::from_rows row {i}"),
                    cols,
                    r.len(),
                ));
            }
            data.extend(r);
        }
        Ok(Matrix {
            rows: n,
            cols,
            data,
        })
    }
    /// Build from row slices.
    pub fn from_slices(rows: &[&[f64]]) -> Result<Self> {
        Matrix::from_rows(rows.iter().map(|r| r.to_vec()).collect())
    }
    /// Column vector (n x 1).
    pub fn column(values: &[f64]) -> Self {
        Matrix {
            rows: values.len(),
            cols: 1,
            data: values.to_vec(),
        }
    }
    /// Row vector (1 x n).
    pub fn row_vector(values: &[f64]) -> Self {
        Matrix {
            rows: 1,
            cols: values.len(),
            data: values.to_vec(),
        }
    }
    /// Build with a generator function.
    pub fn from_fn(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> f64) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                data.push(f(r, c));
            }
        }
        Matrix { rows, cols, data }
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.rows
    }
    #[inline]
    pub fn ncols(&self) -> usize {
        self.cols
    }
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }
    pub fn into_vec(self) -> Vec<f64> {
        self.data
    }
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f64) {
        self.data[r * self.cols + c] = v;
    }
    #[inline]
    pub fn row(&self, r: usize) -> &[f64] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f64] {
        let c = self.cols;
        &mut self.data[r * c..(r + 1) * c]
    }
    pub fn rows_iter(&self) -> impl Iterator<Item = &[f64]> {
        (0..self.rows).map(move |r| self.row(r))
    }
    pub fn col(&self, c: usize) -> Vec<f64> {
        (0..self.rows)
            .map(|r| self.data[r * self.cols + c])
            .collect()
    }
    pub fn set_col(&mut self, c: usize, values: &[f64]) {
        for (r, v) in values.iter().enumerate() {
            self.data[r * self.cols + c] = *v;
        }
    }
    pub fn to_rows(&self) -> Vec<Vec<f64>> {
        self.rows_iter().map(|r| r.to_vec()).collect()
    }

    /// Transpose (cache-blocked).
    pub fn transpose(&self) -> Matrix {
        let mut out = Matrix::zeros(self.cols, self.rows);
        const B: usize = 32;
        for rb in (0..self.rows).step_by(B) {
            for cb in (0..self.cols).step_by(B) {
                for r in rb..(rb + B).min(self.rows) {
                    for c in cb..(cb + B).min(self.cols) {
                        out.data[c * self.rows + r] = self.data[r * self.cols + c];
                    }
                }
            }
        }
        out
    }

    /// Matrix product `self * other`. Uses an i-k-j loop with SIMD axpy and
    /// parallelises over rows for large products.
    pub fn matmul(&self, other: &Matrix) -> Result<Matrix> {
        if self.cols != other.rows {
            return Err(DsmlError::shape(
                "matmul (A.cols must equal B.rows)",
                format!("{}x{} * {}x?", self.rows, self.cols, self.cols),
                format!(
                    "{}x{} * {}x{}",
                    self.rows, self.cols, other.rows, other.cols
                ),
            ));
        }
        let (n, k, m) = (self.rows, self.cols, other.cols);
        let mut out = vec![0.0; n * m];
        if n == 0 || m == 0 {
            return Ok(Matrix {
                rows: n,
                cols: m,
                data: out,
            });
        }
        // Cache blocking: a block of MC rows of A is multiplied by a KC×NC panel of B that
        // stays in L2 while every row of the block uses it. For each output element the
        // terms are still added in increasing p, so results equal the unblocked loop.
        const MC: usize = 32;
        const KC: usize = 128;
        const NC: usize = 256;
        let block = |bi: usize, oblk: &mut [f64]| {
            let r0 = bi * MC;
            let rows = oblk.len() / m;
            for j0 in (0..m).step_by(NC) {
                let j1 = (j0 + NC).min(m);
                for p0 in (0..k).step_by(KC) {
                    let p1 = (p0 + KC).min(k);
                    for ii in 0..rows {
                        let arow = &self.data[(r0 + ii) * k..(r0 + ii + 1) * k];
                        let orow = &mut oblk[ii * m + j0..ii * m + j1];
                        for p in p0..p1 {
                            let a = arow[p];
                            if a != 0.0 {
                                simd::axpy(a, &other.data[p * m + j0..p * m + j1], orow);
                            }
                        }
                    }
                }
            }
        };
        if n * k * m > 2_000_000 && n > 1 {
            parallel::par_chunks_mut(&mut out, MC * m, block);
        } else {
            for (bi, oblk) in out.chunks_mut(MC * m).enumerate() {
                block(bi, oblk);
            }
        }
        Ok(Matrix {
            rows: n,
            cols: m,
            data: out,
        })
    }

    /// `self * v` for a vector `v`.
    pub fn matvec(&self, v: &[f64]) -> Result<Vec<f64>> {
        if v.len() != self.cols {
            return Err(DsmlError::shape("matvec", self.cols, v.len()));
        }
        Ok((0..self.rows).map(|r| simd::dot(self.row(r), v)).collect())
    }

    /// `selfᵀ * v`.
    pub fn t_matvec(&self, v: &[f64]) -> Result<Vec<f64>> {
        if v.len() != self.rows {
            return Err(DsmlError::shape("t_matvec", self.rows, v.len()));
        }
        let mut out = vec![0.0; self.cols];
        for (r, &w) in v.iter().enumerate() {
            if w != 0.0 {
                simd::axpy(w, self.row(r), &mut out);
            }
        }
        Ok(out)
    }

    /// Gram matrix `selfᵀ self`.
    pub fn gram(&self) -> Matrix {
        let mut g = Matrix::zeros(self.cols, self.cols);
        for r in 0..self.rows {
            let row = self.row(r);
            for i in 0..self.cols {
                let a = row[i];
                if a == 0.0 {
                    continue;
                }
                for j in i..self.cols {
                    g.data[i * self.cols + j] += a * row[j];
                }
            }
        }
        for i in 0..self.cols {
            for j in 0..i {
                g.data[i * self.cols + j] = g.data[j * self.cols + i];
            }
        }
        g
    }

    fn zip_with(&self, other: &Matrix, op: &str, f: impl Fn(f64, f64) -> f64) -> Result<Matrix> {
        if self.shape() != other.shape() {
            return Err(DsmlError::shape(
                op,
                format!("{:?}", self.shape()),
                format!("{:?}", other.shape()),
            ));
        }
        Ok(Matrix {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(a, b)| f(*a, *b))
                .collect(),
        })
    }
    pub fn add(&self, other: &Matrix) -> Result<Matrix> {
        self.zip_with(other, "add", |a, b| a + b)
    }
    pub fn sub(&self, other: &Matrix) -> Result<Matrix> {
        self.zip_with(other, "sub", |a, b| a - b)
    }
    pub fn hadamard(&self, other: &Matrix) -> Result<Matrix> {
        self.zip_with(other, "hadamard", |a, b| a * b)
    }
    pub fn scale(&self, s: f64) -> Matrix {
        self.map(|v| v * s)
    }
    pub fn map(&self, f: impl Fn(f64) -> f64) -> Matrix {
        Matrix {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|v| f(*v)).collect(),
        }
    }
    pub fn map_inplace(&mut self, f: impl Fn(f64) -> f64) {
        for v in &mut self.data {
            *v = f(*v);
        }
    }
    /// Add a row vector to every row (broadcast).
    pub fn add_row_vector(&self, v: &[f64]) -> Result<Matrix> {
        if v.len() != self.cols {
            return Err(DsmlError::shape("add_row_vector", self.cols, v.len()));
        }
        let mut out = self.clone();
        for r in 0..self.rows {
            for (x, b) in out.row_mut(r).iter_mut().zip(v) {
                *x += b;
            }
        }
        Ok(out)
    }

    /// Select a subset of rows (in the given order; duplicates allowed).
    pub fn select_rows(&self, idx: &[usize]) -> Matrix {
        let mut data = Vec::with_capacity(idx.len() * self.cols);
        for &i in idx {
            data.extend_from_slice(self.row(i));
        }
        Matrix {
            rows: idx.len(),
            cols: self.cols,
            data,
        }
    }
    /// Select a subset of columns.
    pub fn select_cols(&self, idx: &[usize]) -> Matrix {
        let mut data = Vec::with_capacity(idx.len() * self.rows);
        for r in 0..self.rows {
            let row = self.row(r);
            for &c in idx {
                data.push(row[c]);
            }
        }
        Matrix {
            rows: self.rows,
            cols: idx.len(),
            data,
        }
    }
    /// Horizontal concatenation.
    pub fn hstack(&self, other: &Matrix) -> Result<Matrix> {
        if self.rows != other.rows {
            return Err(DsmlError::shape("hstack", self.rows, other.rows));
        }
        let mut data = Vec::with_capacity(self.len() + other.len());
        for r in 0..self.rows {
            data.extend_from_slice(self.row(r));
            data.extend_from_slice(other.row(r));
        }
        Ok(Matrix {
            rows: self.rows,
            cols: self.cols + other.cols,
            data,
        })
    }
    /// Vertical concatenation.
    pub fn vstack(&self, other: &Matrix) -> Result<Matrix> {
        if self.rows > 0 && other.rows > 0 && self.cols != other.cols {
            return Err(DsmlError::shape("vstack", self.cols, other.cols));
        }
        let cols = if self.rows > 0 { self.cols } else { other.cols };
        let mut data = self.data.clone();
        data.extend_from_slice(&other.data);
        Ok(Matrix {
            rows: self.rows + other.rows,
            cols,
            data,
        })
    }
    /// Append a single row.
    pub fn push_row(&mut self, row: &[f64]) -> Result<()> {
        if self.rows == 0 && self.cols == 0 {
            self.cols = row.len();
        }
        if row.len() != self.cols {
            return Err(DsmlError::shape("push_row", self.cols, row.len()));
        }
        self.data.extend_from_slice(row);
        self.rows += 1;
        Ok(())
    }

    /// Per-column mean.
    pub fn col_means(&self) -> Vec<f64> {
        let mut m = vec![0.0; self.cols];
        for r in 0..self.rows {
            for (a, v) in m.iter_mut().zip(self.row(r)) {
                *a += v;
            }
        }
        let n = self.rows.max(1) as f64;
        m.iter_mut().for_each(|v| *v /= n);
        m
    }
    /// Per-column population standard deviation.
    pub fn col_stds(&self) -> Vec<f64> {
        let means = self.col_means();
        let mut s = vec![0.0; self.cols];
        for r in 0..self.rows {
            for ((a, v), m) in s.iter_mut().zip(self.row(r)).zip(&means) {
                *a += (v - m) * (v - m);
            }
        }
        let n = self.rows.max(1) as f64;
        s.iter().map(|v| (v / n).sqrt()).collect()
    }
    pub fn col_min_max(&self) -> (Vec<f64>, Vec<f64>) {
        let mut mn = vec![f64::INFINITY; self.cols];
        let mut mx = vec![f64::NEG_INFINITY; self.cols];
        for r in 0..self.rows {
            for (c, v) in self.row(r).iter().enumerate() {
                if *v < mn[c] {
                    mn[c] = *v;
                }
                if *v > mx[c] {
                    mx[c] = *v;
                }
            }
        }
        (mn, mx)
    }
    pub fn sum(&self) -> f64 {
        simd::sum(&self.data)
    }
    pub fn frobenius_norm(&self) -> f64 {
        simd::dot(&self.data, &self.data).sqrt()
    }
    /// Main diagonal.
    pub fn diag(&self) -> Vec<f64> {
        (0..self.rows.min(self.cols))
            .map(|i| self.get(i, i))
            .collect()
    }
    /// Element-wise approximate equality.
    pub fn approx_eq(&self, other: &Matrix, tol: f64) -> bool {
        self.shape() == other.shape()
            && self
                .data
                .iter()
                .zip(&other.data)
                .all(|(a, b)| (a - b).abs() <= tol)
    }
    /// Reshape without copying (row-major order is preserved).
    pub fn reshape(mut self, rows: usize, cols: usize) -> Result<Matrix> {
        if rows * cols != self.data.len() {
            return Err(DsmlError::shape("reshape", self.data.len(), rows * cols));
        }
        self.rows = rows;
        self.cols = cols;
        Ok(self)
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;
    fn index(&self, (r, c): (usize, usize)) -> &f64 {
        &self.data[r * self.cols + c]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut f64 {
        &mut self.data[r * self.cols + c]
    }
}

/// Euclidean squared distance.
#[inline]
pub fn sq_euclidean(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// Euclidean distance.
#[inline]
pub fn euclidean(a: &[f64], b: &[f64]) -> f64 {
    sq_euclidean(a, b).sqrt()
}

/// Manhattan distance.
#[inline]
pub fn manhattan(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum()
}

/// Cosine similarity (0 if either vector is zero).
pub fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    let d = simd::dot(a, b);
    let na = simd::dot(a, a).sqrt();
    let nb = simd::dot(b, b).sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        d / (na * nb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_and_transpose() {
        let a = Matrix::from_rows(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        let b = Matrix::identity(2);
        assert_eq!(a.matmul(&b).unwrap(), a);
        let at = a.transpose();
        assert_eq!(at.get(0, 1), 3.0);
        let p = a.matmul(&at).unwrap();
        assert_eq!(p.as_slice(), &[5.0, 11.0, 11.0, 25.0]);
        assert!(a.gram().approx_eq(&at.matmul(&a).unwrap(), 1e-12));
    }

    #[test]
    fn blocked_matmul_matches_naive_on_ragged_shapes() {
        for &(n, k, m) in &[
            (1, 1, 1),
            (3, 300, 5),
            (33, 129, 257),
            (70, 260, 600),
            (5, 0, 4),
        ] {
            let a = Matrix::from_fn(n, k, |i, j| ((i * 31 + j * 7) % 17) as f64 - 8.0);
            let b = Matrix::from_fn(k, m, |i, j| ((i * 13 + j * 3) % 11) as f64 * 0.25);
            let c = a.matmul(&b).unwrap();
            for i in 0..n {
                for j in 0..m {
                    let mut e = 0.0;
                    for p in 0..k {
                        let av = a.get(i, p);
                        if av != 0.0 {
                            e += av * b.get(p, j);
                        }
                    }
                    assert!(
                        (c.get(i, j) - e).abs() <= 1e-9 * (1.0 + e.abs()),
                        "{n}x{k}x{m}"
                    );
                }
            }
        }
    }

    #[test]
    fn large_parallel_matmul_matches() {
        let a = Matrix::from_fn(200, 150, |i, j| ((i * 7 + j * 3) % 11) as f64 - 5.0);
        let b = Matrix::from_fn(150, 120, |i, j| ((i * 5 + j) % 13) as f64 * 0.1);
        let c = a.matmul(&b).unwrap();
        let mut expect = 0.0;
        for k in 0..150 {
            expect += a.get(17, k) * b.get(k, 33);
        }
        assert!((c.get(17, 33) - expect).abs() < 1e-9);
    }

    #[test]
    fn shape_errors_are_descriptive() {
        let a = Matrix::zeros(2, 3);
        let e = a.matmul(&Matrix::zeros(2, 2)).unwrap_err();
        assert!(e.to_string().contains("matmul"));
    }
}
