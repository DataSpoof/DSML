//! Sparse matrices: COO (construction), CSR (row ops / matvec) and CSC (column ops).

use crate::error::{DsmlError, Result};
use crate::matrix::Matrix;

/// Coordinate-format sparse matrix (good for incremental construction).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CooMatrix {
    pub rows: usize,
    pub cols: usize,
    pub row_idx: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub values: Vec<f64>,
}

impl CooMatrix {
    pub fn new(rows: usize, cols: usize) -> Self {
        CooMatrix {
            rows,
            cols,
            ..Default::default()
        }
    }
    pub fn push(&mut self, r: usize, c: usize, v: f64) -> Result<()> {
        if r >= self.rows || c >= self.cols {
            return Err(DsmlError::invalid(format!(
                "COO entry ({r},{c}) out of bounds for {}x{} matrix",
                self.rows, self.cols
            )));
        }
        self.row_idx.push(r);
        self.col_idx.push(c);
        self.values.push(v);
        Ok(())
    }
    /// Convert to CSR, summing duplicate entries.
    pub fn to_csr(&self) -> CsrMatrix {
        let mut order: Vec<usize> = (0..self.values.len()).collect();
        order.sort_by_key(|&i| (self.row_idx[i], self.col_idx[i]));
        let mut indptr = vec![0usize; self.rows + 1];
        let mut indices = Vec::with_capacity(order.len());
        let mut data: Vec<f64> = Vec::with_capacity(order.len());
        let mut last: Option<(usize, usize)> = None;
        for i in order {
            let key = (self.row_idx[i], self.col_idx[i]);
            if last == Some(key) {
                *data.last_mut().expect("non-empty") += self.values[i];
            } else {
                indices.push(key.1);
                data.push(self.values[i]);
                indptr[key.0 + 1] += 1;
                last = Some(key);
            }
        }
        for r in 0..self.rows {
            indptr[r + 1] += indptr[r];
        }
        CsrMatrix {
            rows: self.rows,
            cols: self.cols,
            indptr,
            indices,
            data,
        }
    }
}

/// Compressed sparse row matrix.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CsrMatrix {
    pub rows: usize,
    pub cols: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<f64>,
}

impl CsrMatrix {
    /// Validate the internal structure (used when loading untrusted data).
    pub fn validate(&self) -> Result<()> {
        if self.indptr.len() != self.rows + 1 || self.indices.len() != self.data.len() {
            return Err(DsmlError::invalid("CSR arrays have inconsistent lengths"));
        }
        if self.indptr.windows(2).any(|w| w[0] > w[1])
            || *self.indptr.last().unwrap_or(&0) != self.data.len()
        {
            return Err(DsmlError::invalid(
                "CSR indptr must be non-decreasing and end at nnz",
            ));
        }
        if self.indices.iter().any(|&c| c >= self.cols) {
            return Err(DsmlError::invalid("CSR column index out of bounds"));
        }
        Ok(())
    }
    pub fn from_dense(m: &Matrix) -> Self {
        let mut indptr = vec![0];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for r in 0..m.nrows() {
            for (c, &v) in m.row(r).iter().enumerate() {
                if v != 0.0 {
                    indices.push(c);
                    data.push(v);
                }
            }
            indptr.push(data.len());
        }
        CsrMatrix {
            rows: m.nrows(),
            cols: m.ncols(),
            indptr,
            indices,
            data,
        }
    }
    pub fn from_triplets(
        rows: usize,
        cols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self> {
        let mut coo = CooMatrix::new(rows, cols);
        for &(r, c, v) in triplets {
            coo.push(r, c, v)?;
        }
        Ok(coo.to_csr())
    }
    pub fn to_dense(&self) -> Matrix {
        let mut m = Matrix::zeros(self.rows, self.cols);
        for r in 0..self.rows {
            for k in self.indptr[r]..self.indptr[r + 1] {
                m.set(r, self.indices[k], self.data[k]);
            }
        }
        m
    }
    pub fn nnz(&self) -> usize {
        self.data.len()
    }
    pub fn density(&self) -> f64 {
        if self.rows * self.cols == 0 {
            0.0
        } else {
            self.nnz() as f64 / (self.rows * self.cols) as f64
        }
    }
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    /// Iterate `(col, value)` pairs of a row.
    pub fn row(&self, r: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        (self.indptr[r]..self.indptr[r + 1]).map(move |k| (self.indices[k], self.data[k]))
    }
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.row(r)
            .find(|(cc, _)| *cc == c)
            .map(|(_, v)| v)
            .unwrap_or(0.0)
    }
    pub fn matvec(&self, v: &[f64]) -> Result<Vec<f64>> {
        if v.len() != self.cols {
            return Err(DsmlError::shape("CsrMatrix::matvec", self.cols, v.len()));
        }
        Ok((0..self.rows)
            .map(|r| self.row(r).map(|(c, x)| x * v[c]).sum())
            .collect())
    }
    /// Sparse × dense.
    pub fn matmul_dense(&self, b: &Matrix) -> Result<Matrix> {
        if b.nrows() != self.cols {
            return Err(DsmlError::shape(
                "CsrMatrix::matmul_dense",
                self.cols,
                b.nrows(),
            ));
        }
        let mut out = Matrix::zeros(self.rows, b.ncols());
        for r in 0..self.rows {
            for (c, v) in self.row(r) {
                crate::simd::axpy(v, b.row(c), out.row_mut(r));
            }
        }
        Ok(out)
    }
    pub fn transpose(&self) -> CsrMatrix {
        self.to_csc().transpose_view()
    }
    pub fn to_csc(&self) -> CscMatrix {
        let mut counts = vec![0usize; self.cols + 1];
        for &c in &self.indices {
            counts[c + 1] += 1;
        }
        for c in 0..self.cols {
            counts[c + 1] += counts[c];
        }
        let mut next = counts.clone();
        let mut indices = vec![0usize; self.nnz()];
        let mut data = vec![0.0; self.nnz()];
        for r in 0..self.rows {
            for k in self.indptr[r]..self.indptr[r + 1] {
                let c = self.indices[k];
                let dst = next[c];
                indices[dst] = r;
                data[dst] = self.data[k];
                next[c] += 1;
            }
        }
        CscMatrix {
            rows: self.rows,
            cols: self.cols,
            indptr: counts,
            indices,
            data,
        }
    }
    pub fn select_rows(&self, idx: &[usize]) -> CsrMatrix {
        let mut indptr = vec![0];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for &r in idx {
            for (c, v) in self.row(r) {
                indices.push(c);
                data.push(v);
            }
            indptr.push(data.len());
        }
        CsrMatrix {
            rows: idx.len(),
            cols: self.cols,
            indptr,
            indices,
            data,
        }
    }
    /// Scale each row to unit L2 norm (used by TF-IDF).
    pub fn l2_normalize_rows(&mut self) {
        for r in 0..self.rows {
            let (a, b) = (self.indptr[r], self.indptr[r + 1]);
            let n: f64 = self.data[a..b].iter().map(|v| v * v).sum::<f64>().sqrt();
            if n > 0.0 {
                self.data[a..b].iter_mut().for_each(|v| *v /= n);
            }
        }
    }
    /// Bytes used by the sparse representation.
    pub fn memory_bytes(&self) -> usize {
        self.data.len() * 8
            + self.indices.len() * std::mem::size_of::<usize>()
            + self.indptr.len() * std::mem::size_of::<usize>()
    }
}

/// Compressed sparse column matrix.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CscMatrix {
    pub rows: usize,
    pub cols: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<f64>,
}

impl CscMatrix {
    /// Iterate `(row, value)` pairs of a column.
    pub fn col(&self, c: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        (self.indptr[c]..self.indptr[c + 1]).map(move |k| (self.indices[k], self.data[k]))
    }
    pub fn to_dense(&self) -> Matrix {
        let mut m = Matrix::zeros(self.rows, self.cols);
        for c in 0..self.cols {
            for (r, v) in self.col(c) {
                m.set(r, c, v);
            }
        }
        m
    }
    /// Reinterpret as the CSR matrix of the transpose (zero-copy).
    pub fn transpose_view(self) -> CsrMatrix {
        CsrMatrix {
            rows: self.cols,
            cols: self.rows,
            indptr: self.indptr,
            indices: self.indices,
            data: self.data,
        }
    }
    pub fn nnz(&self) -> usize {
        self.data.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrips() {
        let d = Matrix::from_rows(vec![vec![0.0, 2.0, 0.0], vec![1.0, 0.0, 3.0]]).unwrap();
        let s = CsrMatrix::from_dense(&d);
        s.validate().unwrap();
        assert_eq!(s.nnz(), 3);
        assert_eq!(s.to_dense(), d);
        assert_eq!(s.to_csc().to_dense(), d);
        assert_eq!(s.transpose().to_dense(), d.transpose());
        assert_eq!(s.matvec(&[1.0, 1.0, 1.0]).unwrap(), vec![2.0, 4.0]);
        let t = CsrMatrix::from_triplets(2, 2, &[(0, 0, 1.0), (0, 0, 2.0), (1, 1, 5.0)]).unwrap();
        assert_eq!(t.get(0, 0), 3.0);
    }
}
