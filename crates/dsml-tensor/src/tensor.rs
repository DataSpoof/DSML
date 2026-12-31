//! Dense, contiguous, row-major `f32` n-dimensional arrays with NumPy-style broadcasting.

use dsml_core::matrix::{sgemm_view, View};
use dsml_core::scratch::{self, Scratch};
use dsml_core::simd::vectorize;
use dsml_core::vmath;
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
        let mid = if first > last {
            1
        } else {
            big[first..=last].iter().product()
        };
        Some(Bcast {
            mid,
            inner: big[last + 1..].iter().product(),
        })
    }
}

/// Index into the input for every element of the broadcast output.
pub fn broadcast_map(in_shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
    let off = out_shape.len() - in_shape.len();
    let ins = strides(in_shape);
    // grown one axis at a time, which needs no division per element
    let mut map = vec![0];
    for (d, &size) in out_shape.iter().enumerate() {
        let step = if d < off || in_shape[d - off] == 1 {
            0
        } else {
            ins[d - off]
        };
        let mut next = Vec::with_capacity(map.len() * size);
        for &i in &map {
            next.extend((0..size).map(|c| i + c * step));
        }
        map = next;
    }
    map
}

/// Where every row (last axis) of the broadcast output starts in the input, and the step along
/// it: 1, or 0 where the input repeats one value.
fn broadcast_rows(in_shape: &[usize], out_shape: &[usize]) -> (Vec<usize>, usize) {
    let (width, outer) = match in_shape.split_last() {
        Some((w, outer)) => (*w, outer),
        None => (1, in_shape),
    };
    let rows = &out_shape[..out_shape.len().saturating_sub(1)];
    let mut starts = broadcast_map(outer, rows);
    starts.iter_mut().for_each(|s| *s *= width);
    (starts, usize::from(width != 1))
}

/// `out[m×n] += a[m×k] · b[k×n]` via [`dsml_core::matrix::sgemm`]: packed panels, a
/// register-blocked 6×16 SIMD kernel (AVX2+FMA / NEON) and parallel row blocks for large
/// products. Results do not depend on the thread count.
pub fn gemm_f32(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    dsml_core::matrix::sgemm(a, b, out, m, k, n);
}

/// The `r × c` matrix in `d`, which holds its transpose if `swapped`.
fn view(d: &[f32], r: usize, c: usize, swapped: bool) -> View<'_> {
    if swapped {
        View::transposed(d, r)
    } else {
        View::rows(d, c)
    }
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
        let mut data = scratch::take(self.data.len());
        vectorize(|| {
            for (o, v) in data.iter_mut().zip(&self.data) {
                *o = f(*v);
            }
        });
        Tensor {
            shape: self.shape.clone(),
            data,
        }
    }
    /// A clone whose memory comes from (and may go back to) the buffers kept for reuse.
    pub(crate) fn copy(&self) -> Tensor {
        Tensor {
            shape: self.shape.clone(),
            data: scratch::copy_of(&self.data),
        }
    }
    /// Elementwise binary op with broadcasting.
    pub fn zip(&self, o: &Tensor, f: impl Fn(f32, f32) -> f32) -> Result<Tensor> {
        if self.shape == o.shape {
            let mut data = scratch::take(self.data.len());
            vectorize(|| {
                for ((o, a), b) in data.iter_mut().zip(&self.data).zip(&o.data) {
                    *o = f(*a, *b);
                }
            });
            return Ok(Tensor {
                shape: self.shape.clone(),
                data,
            });
        }
        // common broadcasts without index maps (see `Bcast`)
        let fast = |big: &Tensor, small: &Tensor, big_first: bool| -> Option<Tensor> {
            let b = Bcast::of(&small.shape, &big.shape)?;
            let mut data = scratch::take(big.data.len());
            let block = b.mid * b.inner;
            vectorize(|| {
                let blocks = data
                    .chunks_exact_mut(block)
                    .zip(big.data.chunks_exact(block));
                for (dst, src) in blocks {
                    if b.inner == 1 {
                        for ((o, x), sv) in dst.iter_mut().zip(src).zip(&small.data) {
                            *o = if big_first { f(*x, *sv) } else { f(*sv, *x) };
                        }
                        continue;
                    }
                    let rows = dst.chunks_exact_mut(b.inner).zip(src.chunks_exact(b.inner));
                    for ((dst, src), &sv) in rows.zip(&small.data) {
                        if big_first {
                            dst.iter_mut().zip(src).for_each(|(o, x)| *o = f(*x, sv));
                        } else {
                            dst.iter_mut().zip(src).for_each(|(o, x)| *o = f(sv, *x));
                        }
                    }
                }
            });
            Some(Tensor {
                shape: big.shape.clone(),
                data,
            })
        };
        if let Some(t) = fast(self, o, true).or_else(|| fast(o, self, false)) {
            return Ok(t);
        }
        let s = broadcast_shape(&self.shape, &o.shape)?;
        let mut data = scratch::take(numel(&s));
        let width = s.last().copied().unwrap_or(1);
        if !data.is_empty() {
            let ((ma, sa), (mb, sb)) = (
                broadcast_rows(&self.shape, &s),
                broadcast_rows(&o.shape, &s),
            );
            vectorize(|| {
                for ((dst, &i), &j) in data.chunks_exact_mut(width).zip(&ma).zip(&mb) {
                    let (a, b) = (&self.data[i..], &o.data[j..]);
                    match (sa, sb) {
                        (0, 0) => dst.fill(f(a[0], b[0])),
                        (0, _) => dst.iter_mut().zip(b).for_each(|(o, y)| *o = f(a[0], *y)),
                        (_, 0) => dst.iter_mut().zip(a).for_each(|(o, x)| *o = f(*x, b[0])),
                        _ => {
                            for ((o, x), y) in dst.iter_mut().zip(a).zip(b) {
                                *o = f(*x, *y);
                            }
                        }
                    }
                }
            });
        }
        Ok(Tensor { data, shape: s })
    }
    /// Sum a broadcast gradient back down to `shape`.
    pub fn reduce_to(&self, shape: &[usize]) -> Tensor {
        if self.shape == shape {
            return self.clone();
        }
        let mut out = Tensor::zeros(shape);
        if let Some(b) = Bcast::of(shape, &self.shape) {
            // same summation order as the index-map loop below (flat order)
            let block = b.mid * b.inner;
            vectorize(|| {
                for src in self.data.chunks_exact(block) {
                    if b.inner == 1 {
                        out.data.iter_mut().zip(src).for_each(|(a, g)| *a += g);
                        continue;
                    }
                    for (acc, row) in out.data.iter_mut().zip(src.chunks_exact(b.inner)) {
                        for g in row {
                            *acc += g;
                        }
                    }
                }
            });
            return out;
        }
        if self.data.is_empty() {
            return out;
        }
        let width = self.shape.last().copied().unwrap_or(1);
        let (starts, step) = broadcast_rows(shape, &self.shape);
        vectorize(|| {
            for (src, &i) in self.data.chunks_exact(width).zip(&starts) {
                if step == 0 {
                    src.iter().for_each(|g| out.data[i] += g);
                } else {
                    let dst = out.data[i..].iter_mut();
                    dst.zip(src).for_each(|(a, g)| *a += g);
                }
            }
        });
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
        vectorize(|| vmath::sum_slice(&self.data))
    }
    pub fn mean(&self) -> f32 {
        self.sum() / self.numel().max(1) as f32
    }
    /// Sum over one axis (keeping it as size 1 if `keepdim`).
    pub fn sum_axis(&self, axis: usize, keepdim: bool) -> Tensor {
        let (outer, d, inner) = self.split_axis(axis);
        let mut out = vec![0.0; outer * inner];
        vectorize(|| {
            for o in 0..outer {
                let dst = &mut out[o * inner..(o + 1) * inner];
                for k in 0..d {
                    let base = (o * d + k) * inner;
                    let src = &self.data[base..base + inner];
                    dst.iter_mut().zip(src).for_each(|(a, b)| *a += b);
                }
            }
        });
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
        let mut out = scratch::take(total);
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
        self.matmul_t(o, false, false)
    }
    /// [`Tensor::matmul`] with the last two axes of either factor swapped, without a copy.
    pub fn matmul_t(&self, o: &Tensor, swap_self: bool, swap_o: bool) -> Result<Tensor> {
        let (a, b) = (self, o);
        if a.ndim() < 2 || b.ndim() < 2 {
            return Err(DsmlError::invalid("matmul needs >= 2-D tensors"));
        }
        let dims = |t: &Tensor, swap: bool| {
            let (r, c) = (t.shape[t.ndim() - 2], t.shape[t.ndim() - 1]);
            if swap {
                (c, r)
            } else {
                (r, c)
            }
        };
        let ((m, k), (k2, n)) = (dims(a, swap_self), dims(b, swap_o));
        if k != k2 {
            return Err(DsmlError::shape("matmul inner dim", k, k2));
        }
        let ba = &a.shape[..a.ndim() - 2];
        let bb = &b.shape[..b.ndim() - 2];
        let bs = broadcast_shape(ba, bb)?;
        let nb = numel(&bs);
        let mut out = scratch::zeroed(nb * m * n);
        let mut shape = bs.clone();
        shape.extend([m, n]);
        if b.ndim() == 2 && !swap_self && m * k > 0 {
            // one right-hand factor for all batches: a single product with more rows
            let b = view(&b.data, k, n, swap_o);
            sgemm_view(View::rows(&a.data, k), b, &mut out, n, (nb * m, k, n));
            return Ok(Tensor { shape, data: out });
        }
        let (ma, mb) = (broadcast_map(ba, &bs), broadcast_map(bb, &bs));
        let one = move |ad: &[f32], bd: &[f32], ia: usize, ib: usize, ob: &mut [f32]| {
            let (av, bv) = (&ad[ia * m * k..(ia + 1) * m * k], &bd[ib * k * n..]);
            let bv = view(&bv[..k * n], k, n, swap_o);
            sgemm_view(view(av, m, k, swap_self), bv, ob, n, (m, k, n));
        };
        // many small products (attention heads, per-sample convolutions): one per pool job,
        // since each is too small for sgemm's own parallelism; every product is independent
        if nb > 1 && m * k * n < 2_000_000 && nb * m * k * n >= 1 << 18 && m * n > 0 {
            let ad = std::sync::Arc::new(Scratch(scratch::copy_of(&a.data)));
            let bd = std::sync::Arc::new(Scratch(scratch::copy_of(&b.data)));
            let (ma, mb) = (std::sync::Arc::new(ma), std::sync::Arc::new(mb));
            let per = nb
                .div_ceil(dsml_core::parallel::default_threads().max(1))
                .max(1);
            let groups: Vec<(usize, Vec<f32>)> = (0..nb)
                .step_by(per)
                .map(|g0| (g0, scratch::zeroed(((g0 + per).min(nb) - g0) * m * n)))
                .collect();
            let parts = dsml_core::parallel::pool_map(groups, move |(g0, mut o)| {
                for (bi, ob) in (g0..).zip(o.chunks_mut(m * n)) {
                    one(&ad, &bd, ma[bi], mb[bi], ob);
                }
                o
            });
            for (dst, src) in out.chunks_mut(per * m * n).zip(parts) {
                dst.copy_from_slice(&src);
                scratch::give(src);
            }
        } else if m * n > 0 && k > 0 {
            for (bi, o) in out.chunks_mut(m * n).enumerate() {
                one(&a.data, &b.data, ma[bi], mb[bi], o);
            }
        }
        Ok(Tensor { shape, data: out })
    }
    /// Softmax over the last axis (numerically stable).
    pub fn softmax_last(&self) -> Tensor {
        let d = *self.shape.last().unwrap_or(&1);
        let mut out = self.copy();
        vectorize(|| {
            for r in out.data.chunks_mut(d.max(1)) {
                vmath::softmax_row(r);
            }
        });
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
        // v · 0 is 0 for finite values and NaN otherwise
        vectorize(|| {
            let blocks = self.data.chunks(1024);
            let mut sums = blocks.map(|c| c.iter().fold(0u32, |a, v| a | (v * 0.0).to_bits() << 1));
            sums.all(|bits| bits == 0)
        })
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
    fn all_finite_sees_every_position() {
        for at in [0, 5, 1023, 1024, 2999] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut t = Tensor::full(&[3000], -1.5);
                assert!(t.all_finite());
                t.data[at] = bad;
                assert!(!t.all_finite());
            }
        }
    }

    #[test]
    fn swapped_products_match_explicit_transposes() {
        let mut rng = Rng::new(9);
        for batch in [&[][..], &[3], &[2, 40]] {
            let shape = |r, c| [batch, &[r, c][..]].concat();
            let a = Tensor::randn(&shape(17, 40), 1.0, &mut rng);
            let b = Tensor::randn(&shape(40, 23), 1.0, &mut rng);
            let want = a.matmul(&b).unwrap();
            let (at, bt) = (a.t().unwrap(), b.t().unwrap());
            assert!(at.matmul_t(&b, true, false).unwrap().approx_eq(&want, 1e-4));
            assert!(a.matmul_t(&bt, false, true).unwrap().approx_eq(&want, 1e-4));
            assert!(at.matmul_t(&bt, true, true).unwrap().approx_eq(&want, 1e-4));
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
    fn broadcast_maps_repeat_the_unit_axes() {
        let map = |a: &[usize], b: &[usize]| broadcast_map(a, b);
        assert_eq!(map(&[2, 1], &[2, 3]), [0, 0, 0, 1, 1, 1]);
        assert_eq!(map(&[3], &[2, 3]), [0, 1, 2, 0, 1, 2]);
        assert_eq!(map(&[2, 1, 2], &[2, 2, 2]), [0, 1, 0, 1, 2, 3, 2, 3]);
        assert_eq!(map(&[], &[2, 2]), [0; 4]);
        assert_eq!(map(&[2, 2], &[2, 2]), [0, 1, 2, 3]);
        assert!(map(&[1, 2], &[0, 2]).is_empty());
    }
    #[test]
    fn broadcasting_matches_an_index_map() {
        let make = |shape: &[usize], k: f32| Tensor {
            shape: shape.to_vec(),
            data: (0..numel(shape)).map(|i| (i as f32 * k).sin()).collect(),
        };
        let cases: [(&[usize], &[usize]); 7] = [
            (&[2, 1, 3], &[2, 4, 3]),
            (&[2, 4, 1], &[1, 4, 3]),
            (&[4, 1], &[1, 3]),
            (&[2, 1, 1], &[4, 3]),
            (&[2, 1, 3], &[1, 4, 1]),
            (&[1, 1], &[3, 1, 1]),
            (&[1, 3], &[0, 3]),
        ];
        for (a, b) in cases {
            let (x, y) = (make(a, 1.3), make(b, 0.7));
            for (x, y) in [(&x, &y), (&y, &x)] {
                let z = x.zip(y, |a, b| a - 2.0 * b).unwrap();
                let (mx, my) = (
                    broadcast_map(&x.shape, &z.shape),
                    broadcast_map(&y.shape, &z.shape),
                );
                let want: Vec<f32> = mx
                    .iter()
                    .zip(&my)
                    .map(|(i, j)| x.data[*i] - 2.0 * y.data[*j])
                    .collect();
                assert_eq!(z.data, want, "{a:?} {b:?}");
                let mut sum = vec![0.0; x.data.len()];
                z.data.iter().zip(&mx).for_each(|(g, i)| sum[*i] += g);
                assert_eq!(z.reduce_to(&x.shape).data, sum, "{a:?} {b:?}");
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
