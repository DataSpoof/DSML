//! Row-major dense matrix of `f64`.

use crate::error::{DsmlError, Result};
use crate::parallel;
use crate::scratch;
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
    /// Build a matrix row by row: `f(r, row)` fills row `r`, which starts as zeros. Rows of large
    /// matrices are filled in parallel.
    pub fn from_row_fn(rows: usize, cols: usize, f: impl Fn(usize, &mut [f64]) + Sync) -> Self {
        const ROWS: usize = 4096;
        let mut m = Matrix::zeros(rows, cols);
        if cols == 0 {
            return m;
        }
        let fill = |b: usize, part: &mut [f64]| {
            simd::vectorize(|| {
                for (i, row) in part.chunks_exact_mut(cols).enumerate() {
                    f(b * ROWS + i, row);
                }
            });
        };
        if rows * cols < 1 << 18 {
            for (b, part) in m.data.chunks_mut(ROWS * cols).enumerate() {
                fill(b, part);
            }
        } else {
            crate::parallel::par_chunks_mut(&mut m.data, ROWS * cols, fill);
        }
        m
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
        self.matmul_impl(other, true)
    }

    /// [`Matrix::matmul`] on the calling thread only — for callers that already run
    /// many products in parallel and must not oversubscribe the cores.
    pub fn matmul_serial(&self, other: &Matrix) -> Result<Matrix> {
        self.matmul_impl(other, false)
    }

    fn matmul_impl(&self, other: &Matrix, allow_parallel: bool) -> Result<Matrix> {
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
        if n >= simd::MR && m >= 8 && k >= 8 {
            self.matmul_packed(other, &mut out, allow_parallel);
        } else {
            // Small or thin products: row-wise axpy (packing would cost more than it saves).
            for (i, orow) in out.chunks_mut(m).enumerate() {
                let arow = &self.data[i * k..(i + 1) * k];
                for (p, &a) in arow.iter().enumerate() {
                    if a != 0.0 {
                        simd::axpy(a, &other.data[p * m..(p + 1) * m], orow);
                    }
                }
            }
        }
        Ok(Matrix {
            rows: n,
            cols: m,
            data: out,
        })
    }

    /// GotoBLAS-style product into `out` (n×m, zeroed). B is packed once into
    /// 8-column strips; each block of up to `MC` rows of A is packed per `KC`-deep
    /// slice into 6-row panels. For each B strip (which then stays in L1) the 6×8
    /// kernel ([`simd::kernel_6x8`]) sweeps every A panel of the block (which stays in
    /// L2). Row blocks run in parallel; products with too few rows to share out but a
    /// long inner dimension are split along `k` into fixed-size chunks whose partial
    /// products are summed in order (so the result does not depend on the thread
    /// count).
    fn matmul_packed(&self, other: &Matrix, out: &mut [f64], allow_parallel: bool) {
        let (n, k, m) = (self.rows, self.cols, other.cols);
        let threads = parallel::default_threads().max(1);
        let big = allow_parallel && n * k * m > 2_000_000;
        if big && n.div_ceil(2 * simd::MR) < threads && k >= 2 * KSPLIT {
            let chunks = k.div_ceil(KSPLIT);
            let partials = parallel::par_range(chunks, threads, |c| {
                let (p0, p1) = (c * KSPLIT, ((c + 1) * KSPLIT).min(k));
                let bp = pack_b(&other.data[p0 * m..], m, p1 - p0, m);
                let mut part = vec![0.0; n * m];
                gemm_rows(&self.data[p0..], k, &bp, p1 - p0, m, n, &mut part, m);
                part
            });
            for part in partials {
                for (o, v) in out.iter_mut().zip(&part) {
                    *o += v;
                }
            }
            return;
        }
        // starting a thread must pay for itself
        let threads = threads.min(n * k * m / WORK_PER_THREAD);
        if big && n > 2 * simd::MR && threads > 1 {
            self.matmul_shared(other, out, threads);
            return;
        }
        let bp = pack_b(&other.data, m, k, m);
        for (bi, oblk) in out.chunks_mut(MC * m).enumerate() {
            let rows = oblk.len() / m;
            gemm_rows(&self.data[bi * MC * k..], k, &bp, k, m, rows, oblk, m);
        }
    }

    /// [`Matrix::matmul_packed`] on `threads` threads, this one included. They share the packing
    /// of B and then the row blocks of A, taking the next piece when they are free: a thread that
    /// the system starts late, or interrupts, holds nobody up for long. The arithmetic is that of
    /// the serial product, so the result is bit-identical.
    fn matmul_shared(&self, other: &Matrix, out: &mut [f64], threads: usize) {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        let (n, k, m) = (self.rows, self.cols, other.cols);
        // B in groups of whole strips, each packed by the first thread to get there
        let per_group = m.div_ceil(simd::NR).div_ceil(threads);
        let width = per_group * simd::NR;
        let groups: Vec<std::sync::OnceLock<Vec<f64>>> =
            (0..m.div_ceil(width)).map(|_| Default::default()).collect();
        let group = |g: usize| {
            groups[g].get_or_init(|| {
                let j0 = g * width;
                pack_b(&other.data[j0..], m, k, width.min(m - j0))
            })
        };
        let next_group = AtomicUsize::new(0);
        // at most MC rows, and about two blocks per thread
        let mc = n
            .div_ceil(2 * threads)
            .div_ceil(simd::MR)
            .clamp(1, MC / simd::MR)
            * simd::MR;
        let blocks = std::sync::Mutex::new(out.chunks_mut(mc * m).enumerate());
        let work = || {
            loop {
                let g = next_group.fetch_add(1, Relaxed);
                if g >= groups.len() {
                    break;
                }
                group(g);
            }
            let packed: Vec<&[f64]> = (0..groups.len()).map(|g| group(g).as_slice()).collect();
            let strip = |s: usize| {
                let at = s % per_group * k * simd::NR;
                &packed[s / per_group][at..at + k * simd::NR]
            };
            loop {
                // bound to a name first, so that the lock is free during the product
                let next = blocks.lock().expect("no panic holds this lock").next();
                let Some((bi, oblk)) = next else { return };
                let rows = oblk.len() / m;
                gemm_strips(&self.data[bi * mc * k..], k, strip, k, m, rows, oblk, m);
            }
        };
        std::thread::scope(|s| {
            for _ in 1..threads {
                s.spawn(|| {
                    parallel::mark_worker();
                    work()
                });
            }
            work()
        });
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
        const CHUNK: usize = 8192;
        let d = self.cols;
        // Upper triangle of one chunk's XᵀX, in 6×8 tiles of the matrix-product kernel.
        let partial = |c: usize| {
            use simd::{MR, NR};
            let mut g = vec![0.0; d * d];
            let (panels, strips) = (d.div_ceil(MR), d.div_ceil(NR));
            let mut left = vec![0.0; panels * MR * KC];
            let mut right = vec![0.0; strips * NR * KC];
            let end = ((c + 1) * CHUNK).min(self.rows);
            for r0 in (c * CHUNK..end).step_by(KC) {
                let kc = KC.min(end - r0);
                let rows = &self.data[r0 * d..(r0 + kc) * d];
                pack_columns::<MR>(rows, d, &mut left);
                pack_columns::<NR>(rows, d, &mut right);
                for s in 0..strips {
                    let strip = &right[s * KC * NR..];
                    let cols = s * NR..((s + 1) * NR).min(d);
                    // panels that reach the upper triangle in these columns
                    for q in 0..cols.end.div_ceil(MR) {
                        let mut tile = [0.0; MR * NR];
                        simd::kernel_6x8(kc, &left[q * KC * MR..], strip, &mut tile, NR);
                        for i in q * MR..((q + 1) * MR).min(cols.end) {
                            let from = cols.start.max(i);
                            let tile = &tile[(i - q * MR) * NR + from - cols.start..];
                            for (o, v) in g[i * d + from..i * d + cols.end].iter_mut().zip(tile) {
                                *o += v;
                            }
                        }
                    }
                }
            }
            g
        };
        let chunks = self.rows.div_ceil(CHUNK);
        let threads = if self.rows * d * d > 8_000_000 {
            parallel::default_threads()
        } else {
            1
        };
        // fixed chunks summed in order: identical results for any thread count
        let mut data = vec![0.0; d * d];
        for part in parallel::par_range(chunks, threads, partial) {
            for (o, v) in data.iter_mut().zip(&part) {
                *o += v;
            }
        }
        for i in 0..d {
            for j in 0..i {
                data[i * d + j] = data[j * d + i];
            }
        }
        Matrix {
            rows: d,
            cols: d,
            data,
        }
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

/// Depth of one packed panel (A panel 6×KC and B strip KC×8 fit in L1 together).
const KC: usize = 256;
/// Rows of A packed per block (MC×KC doubles ≈ 192 KB, sized for L2).
const MC: usize = 96;
/// Multiply-adds worth one more thread (about 0.2 ms of work).
const WORK_PER_THREAD: usize = 3_000_000;
/// Inner-dimension chunk for split-K products.
const KSPLIT: usize = 4096;

/// A right-hand factor packed once for many [`PackedB::add_product`] calls. Blocked
/// factorisations use it to update parts of a larger matrix in place.
pub struct PackedB {
    data: Vec<f64>,
    k: usize,
    m: usize,
}

impl PackedB {
    /// Pack the `k × m` matrix `B[p][j] = b[p * ldb + j]`.
    pub fn new(b: &[f64], ldb: usize, k: usize, m: usize) -> Self {
        PackedB {
            data: pack_b(b, ldb, k, m),
            k,
            m,
        }
    }

    /// `out[i][j] += Σ_p a[i][p] · B[p][j]` for `i < rows` and `j < cols` on this thread.
    /// Rows of `a` and `out` start every `lda` and `ldo` values; `cols` may be less than the
    /// packed width.
    pub fn add_product(
        &self,
        a: &[f64],
        lda: usize,
        rows: usize,
        cols: usize,
        out: &mut [f64],
        ldo: usize,
    ) {
        assert!(cols <= self.m, "add_product: more columns than packed");
        if rows == 0 || cols == 0 || self.k == 0 {
            return;
        }
        for r0 in (0..rows).step_by(MC) {
            gemm_rows(
                &a[r0 * lda..],
                lda,
                &self.data,
                self.k,
                cols,
                (rows - r0).min(MC),
                &mut out[r0 * ldo..],
                ldo,
            );
        }
    }
}

/// Copy rows of `d` values (at most [`KC`] of them) into panels of `W` columns, `KC * W` values
/// each. Values of the last panel past column `d` are left as they are.
fn pack_columns<const W: usize>(rows: &[f64], d: usize, out: &mut [f64]) {
    for (q, panel) in out.chunks_exact_mut(KC * W).enumerate() {
        let from = q * W;
        for (row, to) in rows.chunks_exact(d).zip(panel.chunks_exact_mut(W)) {
            match row.get(from..from + W) {
                // `W` is known to the compiler: a few moves instead of a call per row
                Some(v) => to.copy_from_slice(&v[..W]),
                None => to.iter_mut().zip(&row[from..]).for_each(|(t, v)| *t = *v),
            }
        }
    }
}

/// Pack the `k × m` matrix `B[p][j] = b[p * ldb + j]` into 8-column strips:
/// `out[(s * k + p) * 8 + j] = B[p][s * 8 + j]`, zero-padded past column `m`.
fn pack_b(b: &[f64], ldb: usize, k: usize, m: usize) -> Vec<f64> {
    use simd::NR;
    let strips = m.div_ceil(NR);
    let mut bp = vec![0.0; strips * k * NR];
    for p in 0..k {
        let row = &b[p * ldb..p * ldb + m];
        for s in 0..strips {
            let j0 = s * NR;
            let w = (m - j0).min(NR);
            let at = (s * k + p) * NR;
            bp[at..at + w].copy_from_slice(&row[j0..j0 + w]);
        }
    }
    bp
}

/// `out[i][j] += Σ_p A[i][p] · B[p][j]` for `i < rows`, where `A[i][p] = a[i * lda + p]`
/// and `bp` is `B` (`k × m`, or wider) packed by [`pack_b`]; row `i` of `out` starts at `i * ldo`.
#[allow(clippy::too_many_arguments)]
fn gemm_rows(
    a: &[f64],
    lda: usize,
    bp: &[f64],
    k: usize,
    m: usize,
    rows: usize,
    out: &mut [f64],
    ldo: usize,
) {
    let len = k * simd::NR;
    let strip = |s: usize| &bp[s * len..(s + 1) * len];
    gemm_strips(a, lda, strip, k, m, rows, out, ldo);
}

/// [`gemm_rows`] with `strip(s)` giving the `s`-th packed 8-column strip of B.
#[allow(clippy::too_many_arguments)]
fn gemm_strips<'b>(
    a: &[f64],
    lda: usize,
    strip: impl Fn(usize) -> &'b [f64],
    k: usize,
    m: usize,
    rows: usize,
    out: &mut [f64],
    ldo: usize,
) {
    use simd::{MR, NR};
    let strips = m.div_ceil(NR);
    let panels = rows.div_ceil(MR);
    let mut ap = vec![0.0; panels * MR * KC.min(k)];
    let mut tile = [0.0; MR * NR];
    for p0 in (0..k).step_by(KC) {
        let kc = (k - p0).min(KC);
        // pack this k-slice of the row block into 6-row panels: ap[(q*kc + p)*6 + r]
        for q in 0..panels {
            let qr = (rows - q * MR).min(MR);
            let dst = &mut ap[q * kc * MR..(q + 1) * kc * MR];
            for r in 0..MR {
                if r < qr {
                    let src = &a[(q * MR + r) * lda + p0..(q * MR + r) * lda + p0 + kc];
                    for (p, &v) in src.iter().enumerate() {
                        dst[p * MR + r] = v;
                    }
                } else {
                    for p in 0..kc {
                        dst[p * MR + r] = 0.0;
                    }
                }
            }
        }
        for s in 0..strips {
            let j0 = s * NR;
            let w = (m - j0).min(NR);
            let panel = &strip(s)[p0 * NR..(p0 + kc) * NR];
            for q in 0..panels {
                let qr = (rows - q * MR).min(MR);
                let apanel = &ap[q * kc * MR..(q + 1) * kc * MR];
                if qr == MR && w == NR {
                    simd::kernel_6x8(kc, apanel, panel, &mut out[q * MR * ldo + j0..], ldo);
                } else {
                    tile.fill(0.0);
                    simd::kernel_6x8(kc, apanel, panel, &mut tile, NR);
                    for r in 0..qr {
                        for j in 0..w {
                            out[(q * MR + r) * ldo + j0 + j] += tile[r * NR + j];
                        }
                    }
                }
            }
        }
    }
}

/// Single-precision matrix product `out += A · B` for row-major `A` (`m × k`), `B`
/// (`k × n`) and `out` (`m × n`): the same packed, cache-blocked scheme as
/// [`Matrix::matmul`] with the 6×16 [`simd::kernel_6x16_f32`] kernel, parallel over
/// row blocks for large products. Used by `dsml-tensor` for neural-network layers.
///
/// # Panics
/// If a slice is shorter than its shape requires.
pub fn sgemm(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    assert!(
        a.len() >= m * k && b.len() >= k * n && out.len() >= m * n,
        "sgemm: slice too short"
    );
    sgemm_view(View::rows(a, k), View::rows(b, n), out, n, (m, k, n));
}

/// Elements `(i, j)` of a matrix at `data[i * rs + j * cs]`: a row-major matrix, its transpose or
/// a block of either.
#[derive(Clone, Copy, Debug)]
pub struct View<'a> {
    pub data: &'a [f32],
    pub rs: usize,
    pub cs: usize,
}
impl<'a> View<'a> {
    /// Row-major with `width` values from one row to the next.
    pub fn rows(data: &'a [f32], width: usize) -> Self {
        View {
            data,
            rs: width,
            cs: 1,
        }
    }
    /// The transpose of a row-major matrix with `width` values from one row to the next.
    pub fn transposed(data: &'a [f32], width: usize) -> Self {
        View {
            data,
            rs: 1,
            cs: width,
        }
    }
}

/// [`sgemm`] on views, so that transposed factors and blocks of larger arrays need no copy first:
/// `out += A · B` for `(m, k, n)` = rows of `A`, inner dimension, columns of `B`. Row `i` of `out`
/// starts at `i * ldo`. Only products with `ldo == n` run in parallel.
///
/// # Panics
/// If a slice is shorter than its shape requires.
pub fn sgemm_view(a: View, b: View, out: &mut [f32], ldo: usize, (m, k, n): (usize, usize, usize)) {
    use simd::MR;
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let out = &mut out[..(m - 1) * ldo + n];
    let bp = pack_f32(b, k, n);
    let threads = parallel::default_threads().max(1);
    let parallel = m * k * n > 2_000_000 && m > 2 * MR && ldo == n && !parallel::in_worker();
    if parallel {
        let mc = m.div_ceil(threads).div_ceil(MR).clamp(1, MC / MR) * MR;
        // row blocks run on the process-wide pool: A is shared through an Arc, each job
        // updates its own copy of its output block, which is copied back (bit-identical to
        // the sequential loop, without starting threads for every product)
        let (rs, cs) = (a.rs, a.cs);
        let used = (m - 1) * rs + (k - 1) * cs + 1;
        let a = std::sync::Arc::new(scratch::Scratch(scratch::copy_of(&a.data[..used])));
        let bp = std::sync::Arc::new(scratch::Scratch(bp));
        let blocks: Vec<(usize, Vec<f32>)> = out
            .chunks(mc * n)
            .map(scratch::copy_of)
            .enumerate()
            .collect();
        let done = parallel::pool_map(blocks, move |(bi, mut oblk)| {
            let a = View { data: &a, rs, cs };
            sgemm_block(a, &bp, k, n, bi * mc, &mut oblk, n);
            oblk
        });
        for (dst, src) in out.chunks_mut(mc * n).zip(done) {
            dst.copy_from_slice(&src);
            scratch::give(src);
        }
    } else {
        for (bi, oblk) in out.chunks_mut(MC * ldo).enumerate() {
            sgemm_block(a, &bp, k, n, bi * MC, oblk, ldo);
        }
        scratch::give(bp);
    }
}

/// `bp[(s * k + p) * 16 + j] = B[p][s * 16 + j]`, zero-padded past column `n`.
fn pack_f32(b: View, k: usize, n: usize) -> Vec<f32> {
    use simd::NR_F32 as NR;
    let mut bp = scratch::take(n.div_ceil(NR) * k * NR);
    for (s, strip) in bp.chunks_exact_mut(k * NR).enumerate() {
        let j0 = s * NR;
        let w = (n - j0).min(NR);
        if w < NR {
            strip.fill(0.0);
        }
        if b.cs == 1 {
            for (p, dst) in strip.chunks_exact_mut(NR).enumerate() {
                let at = p * b.rs + j0;
                dst[..w].copy_from_slice(&b.data[at..at + w]);
            }
        } else {
            for j in 0..w {
                let src = b.data[(j0 + j) * b.cs..].iter().step_by(b.rs);
                for (dst, v) in strip.chunks_exact_mut(NR).zip(src) {
                    dst[j] = *v;
                }
            }
        }
    }
    bp
}

/// A right-hand factor packed once for many small products (the recurrent weights of an LSTM,
/// say).
pub struct PackedF32 {
    data: scratch::Scratch,
    k: usize,
    n: usize,
}
impl PackedF32 {
    /// Pack the `k × n` matrix `b`.
    pub fn new(b: View, k: usize, n: usize) -> Self {
        PackedF32 {
            data: scratch::Scratch(pack_f32(b, k, n)),
            k,
            n,
        }
    }
    /// `out += A · B` on this thread for row-major `a` (`m × k`) and `out` (`m × n`).
    pub fn add_product(&self, a: &[f32], out: &mut [f32], m: usize) {
        self.add_product_view(View::rows(a, self.k), out, m);
    }
    /// [`add_product`](Self::add_product) for any layout of `a`; transposed views are the
    /// fastest.
    pub fn add_product_view(&self, a: View, out: &mut [f32], m: usize) {
        if m * self.k * self.n > 0 {
            let out = &mut out[..m * self.n];
            for (bi, oblk) in out.chunks_mut(MC * self.n).enumerate() {
                sgemm_block(a, &self.data, self.k, self.n, bi * MC, oblk, self.n);
            }
        }
    }
}

/// One row block of [`sgemm_view`]: `oblk += A[r0.., :] · B` with `B` packed into 16-column strips.
fn sgemm_block(a: View, bp: &[f32], k: usize, n: usize, r0: usize, oblk: &mut [f32], ldo: usize) {
    use simd::{MR, NR_F32 as NR};
    let rows = (oblk.len() - n) / ldo + 1;
    let strips = n.div_ceil(NR);
    let panels = rows.div_ceil(MR);
    let mut ap = scratch::take(panels * MR * KC.min(k));
    let mut tile = [0.0f32; MR * NR];
    for p0 in (0..k).step_by(KC) {
        let kc = (k - p0).min(KC);
        for q in 0..panels {
            let qr = (rows - q * MR).min(MR);
            let dst = &mut ap[q * kc * MR..(q + 1) * kc * MR];
            if qr < MR {
                dst.fill(0.0);
            }
            let at = (r0 + q * MR) * a.rs + p0 * a.cs;
            if a.rs == 1 {
                for (p, d) in dst.chunks_exact_mut(MR).enumerate() {
                    let from = at + p * a.cs;
                    d[..qr].copy_from_slice(&a.data[from..from + qr]);
                }
            } else {
                for r in 0..qr {
                    let src = a.data[at + r * a.rs..].iter().step_by(a.cs);
                    for (d, v) in dst.chunks_exact_mut(MR).zip(src) {
                        d[r] = *v;
                    }
                }
            }
        }
        for s in 0..strips {
            let j0 = s * NR;
            let w = (n - j0).min(NR);
            let panel = &bp[(s * k + p0) * NR..(s * k + p0 + kc) * NR];
            for q in 0..panels {
                let qr = (rows - q * MR).min(MR);
                let apanel = &ap[q * kc * MR..(q + 1) * kc * MR];
                if qr == MR && w == NR {
                    simd::kernel_6x16_f32(kc, apanel, panel, &mut oblk[q * MR * ldo + j0..], ldo);
                } else {
                    tile.fill(0.0);
                    simd::kernel_6x16_f32(kc, apanel, panel, &mut tile, NR);
                    for r in 0..qr {
                        let at = (q * MR + r) * ldo + j0;
                        for (o, t) in oblk[at..at + w].iter_mut().zip(&tile[r * NR..]) {
                            *o += t;
                        }
                    }
                }
            }
        }
    }
    scratch::give(ap);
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
            (4, 8, 8),
            (5, 17, 9),
            (7, 300, 15),
            (130, 513, 70),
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
    fn split_k_and_parallel_gram_match_naive() {
        // few rows, long inner dimension: the split-K path
        let a = Matrix::from_fn(12, 20_000, |i, j| ((i * 7 + j * 3) % 11) as f64 - 5.0);
        let b = Matrix::from_fn(20_000, 16, |i, j| ((i * 5 + j) % 13) as f64 * 0.1);
        let c = a.matmul(&b).unwrap();
        for &(i, j) in &[(0, 0), (11, 15), (5, 9)] {
            let e: f64 = (0..20_000).map(|p| a.get(i, p) * b.get(p, j)).sum();
            assert!(
                (c.get(i, j) - e).abs() < 1e-6 * (1.0 + e.abs()),
                "({i},{j})"
            );
        }
        let x = Matrix::from_fn(30_000, 9, |i, j| ((i * 3 + j * 11) % 7) as f64 - 3.0);
        let g = x.gram();
        for i in 0..9 {
            for j in 0..9 {
                let e: f64 = (0..30_000).map(|r| x.get(r, i) * x.get(r, j)).sum();
                assert!((g.get(i, j) - e).abs() < 1e-6 * (1.0 + e.abs()));
            }
        }
    }

    #[test]
    fn sgemm_views_match_plain_products() {
        for (m, k, n) in [(1, 1, 1), (7, 13, 17), (130, 257, 90)] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i * 7) % 11) as f32 - 5.0).collect();
            let b: Vec<f32> = (0..k * n).map(|i| ((i * 5) % 13) as f32 * 0.25).collect();
            let t = |x: &[f32], r: usize, c: usize| -> Vec<f32> {
                (0..r * c).map(|i| x[(i % r) * c + i / r]).collect()
            };
            let mut want = vec![1.0f32; m * n];
            sgemm(&a, &b, &mut want, m, k, n);
            let (at, bt) = (t(&a, m, k), t(&b, k, n));
            let mut c = vec![1.0f32; m * n];
            let (va, vb) = (View::transposed(&at, m), View::transposed(&bt, k));
            sgemm_view(va, vb, &mut c, n, (m, k, n));
            assert_eq!(c, want);
            // into a wider array, whose other columns stay as they are
            let mut wide = vec![1.0f32; m * (n + 3)];
            sgemm_view(va, View::rows(&b, n), &mut wide, n + 3, (m, k, n));
            for (i, row) in wide.chunks(n + 3).enumerate() {
                assert_eq!(row[..n], want[i * n..(i + 1) * n]);
                assert_eq!(row[n..], [1.0; 3]);
            }
        }
    }

    #[test]
    fn sgemm_matches_naive() {
        for &(m, k, n) in &[(1, 1, 1), (7, 13, 17), (64, 300, 50), (130, 257, 33)] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i * 7) % 11) as f32 - 5.0).collect();
            let b: Vec<f32> = (0..k * n).map(|i| ((i * 5) % 13) as f32 * 0.25).collect();
            let mut c = vec![1.0f32; m * n];
            sgemm(&a, &b, &mut c, m, k, n);
            for i in 0..m {
                for j in 0..n {
                    let e: f32 = 1.0 + (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum::<f32>();
                    assert!(
                        (c[i * n + j] - e).abs() <= 1e-3 * (1.0 + e.abs()),
                        "{m}x{k}x{n}"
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

    #[test]
    fn shared_product_is_bit_identical_and_gram_handles_every_width() {
        let mut rng = crate::random::Rng::new(3);
        for (n, k, m) in [(97, 210, 341), (301, 199, 130), (640, 64, 200)] {
            let a = Matrix::from_fn(n, k, |_, _| rng.normal());
            let b = Matrix::from_fn(k, m, |_, _| rng.normal());
            let serial = a.matmul_serial(&b).unwrap();
            for threads in [2, 5, 12] {
                let mut out = vec![0.0; n * m];
                a.matmul_shared(&b, &mut out, threads);
                assert_eq!(out, serial.as_slice(), "{n}x{k}x{m} on {threads}");
            }
        }
        for (n, d) in [
            (1, 1),
            (5, 6),
            (300, 7),
            (257, 8),
            (600, 13),
            (520, 48),
            (9000, 3),
        ] {
            let x = Matrix::from_fn(n, d, |_, _| rng.normal());
            let naive = x.transpose().matmul_serial(&x).unwrap();
            assert!(x.gram().approx_eq(&naive, 1e-9), "{n}x{d}");
        }
        assert_eq!(Matrix::zeros(4, 0).gram().shape(), (0, 0));
        assert_eq!(Matrix::zeros(0, 3).gram(), Matrix::zeros(3, 3));
    }
}
