//! Dense, contiguous, row-major `f32` n-dimensional arrays with NumPy-style broadcasting.

use dsml_core::{DsmlError, Matrix, Result, Rng};

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl dsml_core::state::Stateful for Tensor {
    fn to_state(&self) -> Result<dsml_core::state::State> {
        use dsml_core::state::State;
        Ok(State::Map(vec![
            ("shape".into(), self.shape.to_state()?),
            ("data".into(), self.data.to_state()?),
        ]))
    }
    fn from_state(s: &dsml_core::state::State) -> Result<Self> {
        let shape: Vec<usize> = dsml_core::state::get_field(s, "shape")?;
        let data: Vec<f32> = dsml_core::state::get_field(s, "data")?;
        let n = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d));
        if n != Some(data.len()) {
            return Err(DsmlError::invalid(format!(
                "corrupt tensor state: shape {shape:?} does not match {} values",
                data.len()
            )));
        }
        Ok(Tensor { shape, data })
    }
}

pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

pub fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

/// Broadcast two shapes (NumPy rules).
pub fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![0; n];
    for i in 0..n {
        let da = if i + a.len() >= n {
            a[i + a.len() - n]
        } else {
            1
        };
        let db = if i + b.len() >= n {
            b[i + b.len() - n]
        } else {
            1
        };
        out[i] = if da == db || db == 1 {
            da
        } else if da == 1 {
            db
        } else {
            return Err(DsmlError::invalid(format!(
                "cannot broadcast shapes {a:?} and {b:?}"
            )));
        };
    }
    Ok(out)
}

/// For each flat index of `out_shape`, the flat index into a tensor of `in_shape` broadcast to it.
/// A broadcast that needs no index map: `small` (left-padded with 1s) equals `big` on one
/// contiguous run of axes and is 1 elsewhere, so `big` is `outer × mid × inner` and element
/// `(o, m, i)` pairs with `small[m]`. Covers biases (`[C]` against `[N, C]`), per-row values
/// (`[N, 1]`) and per-channel values (`[1, C, 1, 1]` against `[N, C, H, W]`).
#[derive(Clone, Copy)]
struct Bcast {
    outer: usize,
    mid: usize,
    inner: usize,
}
impl Bcast {
    fn of(small: &[usize], big: &[usize]) -> Option<Bcast> {
        if small == big || small.len() > big.len() || numel(big) == 0 {
            return None;
        }
        let off = big.len() - small.len();
        let s = |d: usize| if d < off { 1 } else { small[d - off] };
        let run: Vec<usize> = (0..big.len()).filter(|&d| s(d) != 1).collect();
        let (first, last) = match (run.first(), run.last()) {
            (Some(&f), Some(&l)) => (f, l),
            _ => (big.len(), big.len() - 1), // all ones: a scalar
        };
        if (first..=last).any(|d| s(d) != big[d]) {
            return None;
        }
        let outer = big[..first].iter().product();
        let mid = if first > last {
            1
        } else {
            big[first..=last].iter().product()
        };
        Some(Bcast {
            outer,
            mid,
            inner: big[last + 1..].iter().product(),
        })
    }
}

pub fn broadcast_map(in_shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
    let n = out_shape.len();
    let off = n - in_shape.len();
    let ins = strides(in_shape);
    let total = numel(out_shape);
    if in_shape == out_shape {
        return (0..total).collect();
    }
    let outs = strides(out_shape);
    (0..total)
        .map(|flat| {
            let mut idx = 0;
            for d in off..n {
                let c = (flat / outs[d]) % out_shape[d];
                if in_shape[d - off] != 1 {
                    idx += c * ins[d - off];
                }
            }
            idx
        })
        .collect()
}

/// `out[m×n] += a[m×k] · b[k×n]` via [`dsml_core::matrix::sgemm`]: packed panels, a
/// register-blocked 6×16 SIMD kernel (AVX2+FMA / NEON) and parallel row blocks for large
/// products. Results do not depend on the thread count.
pub fn gemm_f32(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    dsml_core::matrix::sgemm(a, b, out, m, k, n);
}

impl Tensor {
    pub fn new(shape: &[usize], data: Vec<f32>) -> Result<Self> {
        if numel(shape) != data.len() {
            return Err(DsmlError::shape("Tensor::new", numel(shape), data.len()));
        }
        Ok(Tensor {
            shape: shape.to_vec(),
            data,
        })
    }
    pub fn zeros(shape: &[usize]) -> Self {
        Tensor {
            shape: shape.to_vec(),
            data: vec![0.0; numel(shape)],
        }
    }
    pub fn ones(shape: &[usize]) -> Self {
        Self::full(shape, 1.0)
    }
    pub fn full(shape: &[usize], v: f32) -> Self {
        Tensor {
            shape: shape.to_vec(),
            data: vec![v; numel(shape)],
        }
    }
    pub fn scalar(v: f32) -> Self {
        Tensor {
            shape: vec![],
            data: vec![v],
        }
    }
    pub fn arange(n: usize) -> Self {
        Tensor {
            shape: vec![n],
            data: (0..n).map(|i| i as f32).collect(),
        }
    }
    pub fn randn(shape: &[usize], std: f32, rng: &mut Rng) -> Self {
        Tensor {
            shape: shape.to_vec(),
            data: (0..numel(shape))
                .map(|_| rng.normal() as f32 * std)
                .collect(),
        }
    }
    pub fn uniform(shape: &[usize], lo: f32, hi: f32, rng: &mut Rng) -> Self {
        Tensor {
            shape: shape.to_vec(),
            data: (0..numel(shape))
                .map(|_| rng.uniform(lo as f64, hi as f64) as f32)
                .collect(),
        }
    }
    pub fn from_matrix(m: &Matrix) -> Self {
        Tensor {
            shape: vec![m.nrows(), m.ncols()],
            data: m.as_slice().iter().map(|v| *v as f32).collect(),
        }
    }
    pub fn to_matrix(&self) -> Result<Matrix> {
        let (r, c) = match self.shape.len() {
            1 => (self.shape[0], 1),
            2 => (self.shape[0], self.shape[1]),
            _ => return Err(DsmlError::invalid("to_matrix needs a 1-D or 2-D tensor")),
        };
        Matrix::from_vec(r, c, self.data.iter().map(|v| *v as f64).collect())
    }
    pub fn numel(&self) -> usize {
        self.data.len()
    }
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }
    pub fn item(&self) -> f32 {
        self.data[0]
    }
    pub fn reshape(&self, shape: &[usize]) -> Result<Tensor> {
        Tensor::new(shape, self.data.clone())
    }
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Tensor {
        Tensor {
            shape: self.shape.clone(),
            data: self.data.iter().map(|v| f(*v)).collect(),
        }
    }
    /// Elementwise binary op with broadcasting.
    pub fn zip(&self, o: &Tensor, f: impl Fn(f32, f32) -> f32) -> Result<Tensor> {
        if self.shape == o.shape {
            return Ok(Tensor {
                shape: self.shape.clone(),
                data: self
                    .data
                    .iter()
                    .zip(&o.data)
                    .map(|(a, b)| f(*a, *b))
                    .collect(),
            });
        }
        // common broadcasts without index maps (see `Bcast`)
        let fast = |big: &Tensor, small: &Tensor, big_first: bool| -> Option<Tensor> {
            let b = Bcast::of(&small.shape, &big.shape)?;
            let mut data = Vec::with_capacity(big.data.len());
            for o in 0..b.outer {
                for (m, &sv) in small.data.iter().enumerate().take(b.mid) {
                    let at = (o * b.mid + m) * b.inner;
                    let src = &big.data[at..at + b.inner];
                    if big_first {
                        data.extend(src.iter().map(|&x| f(x, sv)));
                    } else {
                        data.extend(src.iter().map(|&x| f(sv, x)));
                    }
                }
            }
            Some(Tensor {
                shape: big.shape.clone(),
                data,
            })
        };
        if let Some(t) = fast(self, o, true).or_else(|| fast(o, self, false)) {
            return Ok(t);
        }
        let s = broadcast_shape(&self.shape, &o.shape)?;
        let (ma, mb) = (broadcast_map(&self.shape, &s), broadcast_map(&o.shape, &s));
        Ok(Tensor {
            data: ma
                .iter()
                .zip(&mb)
                .map(|(i, j)| f(self.data[*i], o.data[*j]))
                .collect(),
            shape: s,
        })
    }
    /// Sum a broadcast gradient back down to `shape`.
    pub fn reduce_to(&self, shape: &[usize]) -> Tensor {
        if self.shape == shape {
            return self.clone();
        }
        let mut out = Tensor::zeros(shape);
        if let Some(b) = Bcast::of(shape, &self.shape) {
            // same summation order as the index-map loop below (flat order)
            for o in 0..b.outer {
                for (m, acc) in out.data.iter_mut().enumerate().take(b.mid) {
                    let at = (o * b.mid + m) * b.inner;
                    for g in &self.data[at..at + b.inner] {
                        *acc += g;
                    }
                }
            }
            return out;
        }
        let map = broadcast_map(shape, &self.shape);
        for (g, i) in self.data.iter().zip(map) {
            out.data[i] += g;
        }
        out
    }
    pub fn add(&self, o: &Tensor) -> Result<Tensor> {
        self.zip(o, |a, b| a + b)
    }
    pub fn mul(&self, o: &Tensor) -> Result<Tensor> {
        self.zip(o, |a, b| a * b)
    }
    pub fn scale(&self, s: f32) -> Tensor {
        self.map(|v| v * s)
    }
    pub fn sum(&self) -> f32 {
        self.data.iter().sum()
    }
    pub fn mean(&self) -> f32 {
        self.sum() / self.numel().max(1) as f32
    }
    /// Sum over one axis (keeping it as size 1 if `keepdim`).
    pub fn sum_axis(&self, axis: usize, keepdim: bool) -> Tensor {
        let (outer, d, inner) = self.split_axis(axis);
        let mut out = vec![0.0; outer * inner];
        for o in 0..outer {
            for k in 0..d {
                let base = (o * d + k) * inner;
                for i in 0..inner {
                    out[o * inner + i] += self.data[base + i];
                }
            }
        }
        let mut shape = self.shape.clone();
        if keepdim {
            shape[axis] = 1
        } else {
            shape.remove(axis);
        }
        Tensor { shape, data: out }
    }
    /// (product of dims before axis, axis size, product after).
    pub fn split_axis(&self, axis: usize) -> (usize, usize, usize) {
        (
            self.shape[..axis].iter().product(),
            self.shape[axis],
            self.shape[axis + 1..].iter().product(),
        )
    }
    /// Index of the max along the last axis.
    pub fn argmax_last(&self) -> Vec<usize> {
        let d = *self.shape.last().unwrap_or(&1);
        self.data
            .chunks(d.max(1))
            .map(|r| {
                r.iter()
                    .enumerate()
                    .fold(
                        (0, f32::NEG_INFINITY),
                        |b, (i, v)| if *v > b.1 { (i, *v) } else { b },
                    )
                    .0
            })
            .collect()
    }
    /// General axis permutation.
    pub fn permute(&self, perm: &[usize]) -> Result<Tensor> {
        if perm.len() != self.ndim() {
            return Err(DsmlError::invalid("permute: wrong number of axes"));
        }
        let new_shape: Vec<usize> = perm.iter().map(|&p| self.shape[p]).collect();
        let nd = perm.len();
        let total = self.numel();
        let mut out = vec![0.0; total];
        if total == 0 || nd == 0 {
            out.copy_from_slice(&self.data);
            return Ok(Tensor {
                shape: new_shape,
                data: out,
            });
        }
        let os = strides(&self.shape);
        // source stride of each output axis
        let ps: Vec<usize> = perm.iter().map(|&p| os[p]).collect();
        let swap_last_two = nd >= 2
            && perm[nd - 1] == nd - 2
            && perm[nd - 2] == nd - 1
            && perm[..nd - 2].iter().enumerate().all(|(i, &p)| p == i);
        if swap_last_two {
            // batched 2-D transpose in 32 × 32 tiles
            let (r, c) = (self.shape[nd - 2], self.shape[nd - 1]);
            const T: usize = 32;
            for (src, dst) in self.data.chunks(r * c).zip(out.chunks_mut(r * c)) {
                for i0 in (0..r).step_by(T) {
                    for j0 in (0..c).step_by(T) {
                        for i in i0..(i0 + T).min(r) {
                            for j in j0..(j0 + T).min(c) {
                                dst[j * r + i] = src[i * c + j];
                            }
                        }
                    }
                }
            }
            return Ok(Tensor {
                shape: new_shape,
                data: out,
            });
        }
        // walk the output in order, advancing the source offset like an odometer
        let (inner, istride) = (new_shape[nd - 1], ps[nd - 1]);
        let mut idx = vec![0usize; nd];
        let mut base = 0usize;
        for chunk in out.chunks_mut(inner) {
            for (j, o) in chunk.iter_mut().enumerate() {
                *o = self.data[base + j * istride];
            }
            let mut d = nd - 1;
            while d > 0 {
                d -= 1;
                idx[d] += 1;
                base += ps[d];
                if idx[d] < new_shape[d] {
                    break;
                }
                base -= ps[d] * new_shape[d];
                idx[d] = 0;
            }
        }
        Ok(Tensor {
            shape: new_shape,
            data: out,
        })
    }
    /// Swap the last two axes.
    pub fn t(&self) -> Result<Tensor> {
        let n = self.ndim();
        if n < 2 {
            return Err(DsmlError::invalid("t() needs >= 2 dims"));
        }
        let mut p: Vec<usize> = (0..n).collect();
        p.swap(n - 1, n - 2);
        self.permute(&p)
    }
    /// Batched matmul: [.., m, k] x [.., k, n] (batch dims broadcast; 2-D rhs shared).
    pub fn matmul(&self, o: &Tensor) -> Result<Tensor> {
        let (a, b) = (self, o);
        if a.ndim() < 2 || b.ndim() < 2 {
            return Err(DsmlError::invalid("matmul needs >= 2-D tensors"));
        }
        let (m, k) = (a.shape[a.ndim() - 2], a.shape[a.ndim() - 1]);
        let (k2, n) = (b.shape[b.ndim() - 2], b.shape[b.ndim() - 1]);
        if k != k2 {
            return Err(DsmlError::shape("matmul inner dim", k, k2));
        }
        let ba = &a.shape[..a.ndim() - 2];
        let bb = &b.shape[..b.ndim() - 2];
        let bs = broadcast_shape(ba, bb)?;
        let nb = numel(&bs);
        let (ma, mb) = (broadcast_map(ba, &bs), broadcast_map(bb, &bs));
        let mut out = vec![0.0f32; nb * m * n];
        // many small products (attention heads, per-sample convolutions): one per pool job,
        // since each is too small for sgemm's own parallelism; every product is independent
        if nb > 1 && m * k * n < 2_000_000 && nb * m * k * n >= 1 << 18 && m * n > 0 {
            let (ad, bd) = (
                std::sync::Arc::new(a.data.clone()),
                std::sync::Arc::new(b.data.clone()),
            );
            let (ma, mb) = (std::sync::Arc::new(ma), std::sync::Arc::new(mb));
            let per = nb.div_ceil(dsml_core::parallel::default_threads().max(1));
            let groups: Vec<usize> = (0..nb).step_by(per.max(1)).collect();
            let parts = dsml_core::parallel::pool_map(groups, move |g0| {
                let g1 = (g0 + per).min(nb);
                let mut o = vec![0.0f32; (g1 - g0) * m * n];
                for (bi, ob) in (g0..g1).zip(o.chunks_mut(m * n)) {
                    let (ao, bo) = (ma[bi] * m * k, mb[bi] * k * n);
                    gemm_f32(&ad[ao..ao + m * k], &bd[bo..bo + k * n], ob, m, k, n);
                }
                o
            });
            for (dst, src) in out.chunks_mut(per.max(1) * m * n).zip(parts) {
                dst.copy_from_slice(&src);
            }
        } else if m * n > 0 {
            for (bi, o) in out.chunks_mut(m * n).enumerate() {
                let (ao, bo) = (ma[bi] * m * k, mb[bi] * k * n);
                gemm_f32(&a.data[ao..ao + m * k], &b.data[bo..bo + k * n], o, m, k, n);
            }
        }
        let mut shape = bs;
        shape.push(m);
        shape.push(n);
        Ok(Tensor { shape, data: out })
    }
    /// Softmax over the last axis (numerically stable).
    pub fn softmax_last(&self) -> Tensor {
        let d = *self.shape.last().unwrap_or(&1);
        let mut out = self.clone();
        for r in out.data.chunks_mut(d.max(1)) {
            let mx = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut z = 0.0;
            for v in r.iter_mut() {
                *v = (*v - mx).exp();
                z += *v;
            }
            r.iter_mut().for_each(|v| *v /= z);
        }
        out
    }
    /// Contiguous slice along `axis`.
    pub fn narrow(&self, axis: usize, start: usize, len: usize) -> Result<Tensor> {
        if start + len > self.shape[axis] {
            return Err(DsmlError::invalid("narrow out of range"));
        }
        let (outer, d, inner) = self.split_axis(axis);
        let mut data = Vec::with_capacity(outer * len * inner);
        for o in 0..outer {
            data.extend_from_slice(
                &self.data[(o * d + start) * inner..(o * d + start + len) * inner],
            );
        }
        let mut shape = self.shape.clone();
        shape[axis] = len;
        Ok(Tensor { shape, data })
    }
    /// Concatenate along `axis`.
    pub fn cat(ts: &[&Tensor], axis: usize) -> Result<Tensor> {
        let first = ts
            .first()
            .ok_or_else(|| DsmlError::invalid("cat of nothing"))?;
        for t in ts {
            if t.ndim() != first.ndim()
                || (0..t.ndim()).any(|d| d != axis && t.shape[d] != first.shape[d])
            {
                return Err(DsmlError::invalid("cat: incompatible shapes"));
            }
        }
        let outer: usize = first.shape[..axis].iter().product();
        let inner: usize = first.shape[axis + 1..].iter().product();
        let total: usize = ts.iter().map(|t| t.shape[axis]).sum();
        let mut data = Vec::with_capacity(outer * total * inner);
        for o in 0..outer {
            for t in ts {
                let d = t.shape[axis];
                data.extend_from_slice(&t.data[o * d * inner..(o + 1) * d * inner]);
            }
        }
        let mut shape = first.shape.clone();
        shape[axis] = total;
        Ok(Tensor { shape, data })
    }
    pub fn all_finite(&self) -> bool {
        self.data.iter().all(|v| v.is_finite())
    }
    pub fn approx_eq(&self, o: &Tensor, tol: f32) -> bool {
        self.shape == o.shape
            && self
                .data
                .iter()
                .zip(&o.data)
                .all(|(a, b)| (a - b).abs() <= tol)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The index-map-free broadcast paths agree exactly with the general path.
    #[test]
    fn fast_broadcasts_match_index_maps() {
        let mut rng = Rng::new(4);
        let cases: [(&[usize], &[usize]); 7] = [
            (&[4, 3, 5, 6], &[1, 3, 1, 1]),
            (&[4, 3, 5], &[5]),
            (&[4, 3, 5], &[3, 5]),
            (&[4, 3, 5], &[4, 3, 1]),
            (&[4, 3, 5], &[1]),
            (&[2, 3, 1, 5], &[3, 1, 5]),
            (&[6, 7], &[6, 1]),
        ];
        for (big, small) in cases {
            let a = Tensor::randn(big, 1.0, &mut rng);
            let b = Tensor::randn(small, 1.0, &mut rng);
            let s = broadcast_shape(&a.shape, &b.shape).unwrap();
            let (ma, mb) = (broadcast_map(&a.shape, &s), broadcast_map(&b.shape, &s));
            let want: Vec<f32> = ma
                .iter()
                .zip(&mb)
                .map(|(&i, &j)| a.data[i] - 2.0 * b.data[j])
                .collect();
            assert_eq!(
                a.zip(&b, |x, y| x - 2.0 * y).unwrap().data,
                want,
                "{big:?} vs {small:?}"
            );
            let want_rev: Vec<f32> = ma
                .iter()
                .zip(&mb)
                .map(|(&i, &j)| b.data[j] - 2.0 * a.data[i])
                .collect();
            assert_eq!(b.zip(&a, |x, y| x - 2.0 * y).unwrap().data, want_rev);
            let mut red = vec![0.0f32; b.numel()];
            for (g, j) in a.data.iter().zip(broadcast_map(small, big)) {
                red[j] += g;
            }
            assert_eq!(a.reduce_to(small).data, red, "reduce {big:?} -> {small:?}");
        }
    }

    #[test]
    fn blocked_gemm_matches_naive() {
        // includes a shape large enough for the multi-threaded path
        for &(m, k, n) in &[
            (1, 1, 1),
            (3, 300, 5),
            (33, 257, 513),
            (200, 150, 160),
            (4, 0, 3),
        ] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i * 31) % 17) as f32 - 8.0).collect();
            let b: Vec<f32> = (0..k * n).map(|i| ((i * 13) % 11) as f32 * 0.25).collect();
            let mut out = vec![0.0f32; m * n];
            gemm_f32(&a, &b, &mut out, m, k, n);
            for i in 0..m {
                for j in 0..n {
                    let mut e = 0.0f32;
                    for p in 0..k {
                        if a[i * k + p] != 0.0 {
                            e += a[i * k + p] * b[p * n + j];
                        }
                    }
                    assert_eq!(out[i * n + j], e, "{m}x{k}x{n} at {i},{j}");
                }
            }
        }
    }
    #[test]
    fn broadcasting_and_matmul() {
        let a = Tensor::new(&[2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap();
        let b = Tensor::new(&[3], vec![10., 20., 30.]).unwrap();
        assert_eq!(a.add(&b).unwrap().data, vec![11., 22., 33., 14., 25., 36.]);
        let g = a.add(&b).unwrap().reduce_to(&[3]);
        assert_eq!(g.data, vec![25., 47., 69.]);
        let i = Tensor::new(&[3, 2], vec![1., 0., 0., 1., 1., 1.]).unwrap();
        assert_eq!(a.matmul(&i).unwrap().data, vec![4., 5., 10., 11.]);
        let batch = Tensor::cat(
            &[
                &a.reshape(&[1, 2, 3]).unwrap(),
                &a.reshape(&[1, 2, 3]).unwrap(),
            ],
            0,
        )
        .unwrap();
        assert_eq!(batch.matmul(&i).unwrap().shape, vec![2, 2, 2]);
        assert_eq!(a.t().unwrap().data, vec![1., 4., 2., 5., 3., 6.]);
        assert_eq!(a.sum_axis(0, false).data, vec![5., 7., 9.]);
        assert_eq!(a.narrow(1, 1, 2).unwrap().data, vec![2., 3., 5., 6.]);
        assert!((a.softmax_last().data[..3].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }
}
