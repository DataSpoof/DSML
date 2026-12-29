//! Whole layers as single operations: layer normalisation, multi-head attention, LSTM and GRU.
//!
//! The same results can be composed from the elementary operations of [`Var`], but then every
//! intermediate array is stored and read back from memory. Here the forward pass and the
//! hand-written gradient work on rows that stay in the cache, and independent parts (attention
//! heads, groups of sequences) run on the process-wide pool. How the work is split depends on
//! the shapes only, so results do not depend on the number of threads.

use crate::autograd::{add_into, weight_grad, Var};
use crate::tensor::Tensor;
use dsml_core::matrix::{sgemm_view, PackedF32, View};
use dsml_core::parallel::{default_threads, pool_map};
use dsml_core::scratch::{self, Scratch};
use dsml_core::simd::vectorize;
use dsml_core::vmath::{self, dot_f32, sum_slice};
use std::sync::Arc;

fn shared(v: Var) -> Arc<Scratch> {
    v.val(|t| Arc::new(Scratch(scratch::copy_of(&t.data))))
}

/// What [`Var::dense`] applies to its result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Identity,
    Relu,
    /// The tanh approximation, as in [`Var::gelu`].
    Gelu,
}

/// GELU and its derivative.
#[inline(always)]
pub(crate) fn gelu(x: f32) -> (f32, f32) {
    const C: f32 = 0.797_884_6; // sqrt(2/pi)
    let t = vmath::tanh(C * (x + 0.044715 * x * x * x));
    let d = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * C * (1.0 + 3.0 * 0.044715 * x * x);
    (0.5 * x * (1.0 + t), d)
}

fn tensor(shape: &[usize], data: Vec<f32>) -> Tensor {
    Tensor {
        shape: shape.to_vec(),
        data,
    }
}

impl<'t> Var<'t> {
    /// Layer normalisation over the last axis with scale `gamma` and shift `beta`, both `[D]`.
    pub fn layer_norm_affine(self, gamma: Var<'t>, beta: Var<'t>, eps: f32) -> Var<'t> {
        self.layer_norm_with(Some((gamma, beta)), eps)
    }

    pub(crate) fn layer_norm_with(self, affine: Option<(Var<'t>, Var<'t>)>, eps: f32) -> Var<'t> {
        let shape = self.shape();
        let d = *shape.last().expect("dim");
        let n = d as f32;
        let mut xhat = Scratch(self.val(|x| scratch::copy_of(&x.data)));
        let mut inv_sd = vec![0.0f32; xhat.len().checked_div(d).unwrap_or(0)];
        vectorize(|| {
            for (r, inv) in xhat.chunks_exact_mut(d.max(1)).zip(&mut inv_sd) {
                let mean = sum_slice(r) / n;
                r.iter_mut().for_each(|v| *v -= mean);
                *inv = 1.0 / (dot_f32(r, r) / n + eps).sqrt();
                r.iter_mut().for_each(|v| *v *= *inv);
            }
        });
        let mut out = scratch::copy_of(&xhat);
        if let Some((gamma, beta)) = affine {
            gamma.val(|g| {
                beta.val(|b| {
                    assert!(g.shape == [d] && b.shape == [d], "layer_norm: γ, β shape");
                    vectorize(|| {
                        for r in out.chunks_exact_mut(d.max(1)) {
                            for ((v, g), b) in r.iter_mut().zip(&g.data).zip(&b.data) {
                                *v = *v * g + b;
                            }
                        }
                    });
                })
            });
        }
        let has_affine = affine.is_some();
        let parents: Vec<Var> = [Some(self), affine.map(|a| a.0), affine.map(|a| a.1)]
            .into_iter()
            .flatten()
            .collect();
        self.tape().op(
            &parents,
            tensor(&shape, out),
            Box::new(move |mut g, p, _| {
                let mut dg = vec![0.0f32; if has_affine { d } else { 0 }];
                let mut db = dg.clone();
                vectorize(|| {
                    let rows = g.data.chunks_exact_mut(d.max(1));
                    for ((r, xh), inv) in rows.zip(xhat.chunks_exact(d.max(1))).zip(&inv_sd) {
                        if has_affine {
                            dg.iter_mut()
                                .zip(&*r)
                                .zip(xh)
                                .for_each(|((s, g), x)| *s += g * x);
                            db.iter_mut().zip(&*r).for_each(|(s, g)| *s += g);
                            r.iter_mut().zip(&p[1].data).for_each(|(g, c)| *g *= c);
                        }
                        let mean = sum_slice(r) / n;
                        let along = dot_f32(r, xh) / n;
                        for (v, x) in r.iter_mut().zip(xh) {
                            *v = (*v - mean - x * along) * inv;
                        }
                    }
                });
                if has_affine {
                    vec![Some(g), Some(tensor(&[d], dg)), Some(tensor(&[d], db))]
                } else {
                    vec![Some(g)]
                }
            }),
        )
    }

    /// `activation(self · w + b)`: `self` is `[.., k]`, `w` is `[k, n]` and `b` is `[n]`.
    ///
    /// The rows are split into at most 16 parts. Each part goes through the product, the bias
    /// and the activation (and back through all three) while it is in the cache.
    pub fn dense(self, w: Var<'t>, b: Option<Var<'t>>, act: Activation) -> Var<'t> {
        const PARTS: usize = 16;
        let mut shape = self.shape();
        let (k, n) = w.val(|w| (w.shape[0], w.shape[1]));
        assert!(
            w.val(|w| w.ndim()) == 2 && shape.last() == Some(&k),
            "matmul shapes: {shape:?} x [{k}, {n}]"
        );
        assert!(
            b.map_or(true, |b| b.shape() == [n]),
            "dense layer: bias shape"
        );
        *shape.last_mut().expect("dim") = n;
        let rows: usize = shape[..shape.len() - 1].iter().product();
        let small = rows * k * n < 1 << 18;
        let per = if small {
            rows.max(1)
        } else {
            rows.div_ceil(PARTS).max(24)
        };
        let starts = move || (0..rows).step_by(per);
        let w_packed = w.val(|w| PackedF32::new(View::rows(&w.data, n), k, n));
        let bias = b.map(|b| b.val(|b| b.data.clone()));
        let x = shared(self);
        let jobs: Vec<_> = starts()
            .map(|r0| {
                let r = per.min(rows - r0);
                let len = if act == Activation::Gelu { r * n } else { 0 };
                let out = scratch::take(r * n);
                (r0, r, out, Scratch(scratch::take(len)))
            })
            .collect();
        let parts = pool_map(jobs, move |(r0, r, mut out, mut slope)| {
            out.fill(0.0);
            w_packed.add_product(&x[r0 * k..(r0 + r) * k], &mut out, r);
            vectorize(|| {
                if let Some(b) = &bias {
                    for r in out.chunks_exact_mut(n.max(1)) {
                        r.iter_mut().zip(b).for_each(|(v, b)| *v += b);
                    }
                }
                match act {
                    Activation::Identity => {}
                    Activation::Relu => out.iter_mut().for_each(|v| *v = v.max(0.0)),
                    Activation::Gelu => {
                        for (v, d) in out.iter_mut().zip(&mut slope.0) {
                            (*v, *d) = gelu(*v);
                        }
                    }
                }
            });
            (out, slope)
        });
        let mut out = scratch::take(rows * n);
        let mut slopes = Vec::with_capacity(parts.len());
        for (dst, (part, slope)) in out.chunks_mut((per * n).max(1)).zip(parts) {
            dst.copy_from_slice(&part);
            scratch::give(part);
            slopes.push(Arc::new(slope));
        }
        let mut parents = vec![self, w];
        parents.extend(b);
        let (nx, nw, nb) = (self.needs_grad(), w.needs_grad(), b.is_some());
        // Every part has its own sum for the gradient of w. With few rows and a large w it is
        // cheaper to form that gradient in one product.
        let split_w = nw && PARTS * k * n <= 4 * rows * (k + n);
        self.tape().op(
            &parents,
            tensor(&shape, out),
            Box::new(move |mut g, p, y| {
                if act == Activation::Relu {
                    vectorize(|| {
                        for (g, y) in g.data.iter_mut().zip(&y.data) {
                            *g = if *y > 0.0 { *g } else { 0.0 };
                        }
                    });
                }
                let whole_gw = (nw && !split_w).then(|| {
                    if act == Activation::Gelu {
                        let slopes = slopes.iter().flat_map(|s| s.chunks(n));
                        for (g, d) in g.data.chunks_mut(n).zip(slopes) {
                            vectorize(|| g.iter_mut().zip(d).for_each(|(g, d)| *g *= d));
                        }
                    }
                    weight_grad(p[0], &g, p[1])
                });
                let slope_left = act == Activation::Gelu && whole_gw.is_none();
                let ga = Arc::new(Scratch(g.data));
                let x = split_w.then(|| Arc::new(Scratch(scratch::copy_of(&p[0].data))));
                let jobs: Vec<_> = starts()
                    .zip(&slopes)
                    .map(|(r0, slope)| {
                        let r = per.min(rows - r0);
                        let gx = scratch::take(if nx { r * k } else { 0 });
                        let gw = scratch::take(if split_w { k * n } else { 0 });
                        (r0, r, Arc::clone(slope), gx, gw)
                    })
                    .collect();
                let wt = PackedF32::new(View::transposed(&p[1].data, n), n, k);
                let parts = pool_map(jobs, move |(r0, r, slope, mut gx, mut gw)| {
                    let mut scaled = Scratch(vec![]);
                    let mut g = &ga[r0 * n..(r0 + r) * n];
                    if slope_left {
                        scaled.0 = scratch::take(r * n);
                        vectorize(|| {
                            for ((o, g), d) in scaled.0.iter_mut().zip(g).zip(&slope.0) {
                                *o = g * d;
                            }
                        });
                        g = &scaled;
                    }
                    if let Some(x) = &x {
                        gw.fill(0.0);
                        let xt = View::transposed(&x[r0 * k..(r0 + r) * k], k);
                        sgemm_view(xt, View::rows(g, n), &mut gw, n, (k, r, n));
                    }
                    let mut gb = vec![0.0f32; if nb { n } else { 0 }];
                    if nb {
                        for r in g.chunks_exact(n.max(1)) {
                            add_into(&mut gb, r);
                        }
                    }
                    if nx {
                        gx.fill(0.0);
                        wt.add_product(g, &mut gx, r);
                    }
                    (gx, gw, gb)
                });
                let mut gx = nx.then(|| tensor(&p[0].shape, scratch::take(rows * k)));
                let mut gw = split_w.then(|| tensor(&p[1].shape, scratch::zeroed(k * n)));
                let mut gb = nb.then(|| Tensor::zeros(&[n]));
                for (i, (px, pw, pb)) in parts.into_iter().enumerate() {
                    if let Some(gx) = &mut gx {
                        gx.data[i * per * k..][..px.len()].copy_from_slice(&px);
                    }
                    if let Some(gw) = &mut gw {
                        add_into(&mut gw.data, &pw);
                    }
                    if let Some(gb) = &mut gb {
                        add_into(&mut gb.data, &pb);
                    }
                    [px, pw].into_iter().for_each(scratch::give);
                }
                let mut all = vec![gx, gw.or(whole_gw)];
                if nb {
                    all.push(gb);
                }
                all
            }),
        )
    }

    /// Scaled dot-product attention with `heads` heads. The queries `self` are `[B, Tq, D]`, keys
    /// and values `[B, Tk, D]`; head `h` uses columns `h·D/heads ..` of each. `mask` (`[Tq, Tk]`)
    /// is added to the scores before the softmax.
    pub fn attention(self, k: Var<'t>, v: Var<'t>, heads: usize, mask: Option<&Tensor>) -> Var<'t> {
        let (qs, ks) = (self.shape(), k.shape());
        let (nb, tq, d, tk) = (qs[0], qs[1], qs[2], ks[1]);
        assert!(
            ks == [nb, tk, d] && v.shape() == ks && heads > 0 && d % heads == 0,
            "attention: queries {qs:?}, keys {ks:?}, {heads} heads"
        );
        if let Some(m) = mask {
            assert_eq!(m.shape, [tq, tk], "attention: mask shape");
        }
        let dh = d / heads;
        let scale = 1.0 / (dh as f32).sqrt();
        let (qa, ka, va) = (shared(self), shared(k), shared(v));
        let mask = mask.map(|m| Arc::new(m.data.clone()));
        // one unit of work is one head of one sequence
        let units = nb * heads;
        let small = units * tq * tk * dh < 1 << 17;
        let per = if small {
            units.max(1)
        } else {
            units.div_ceil(default_threads().max(1)).max(1)
        };
        let jobs: Vec<(usize, Vec<f32>, Vec<f32>)> = (0..units)
            .step_by(per)
            .map(|u| {
                let c = per.min(units - u);
                (
                    u,
                    scratch::zeroed(c * tq * tk),
                    scratch::zeroed(c * tq * dh),
                )
            })
            .collect();
        // where unit u starts in an array of sequences of length t
        let at = move |u: usize, t: usize| (u / heads) * t * d + (u % heads) * dh;
        let (q2, k2, v2) = (Arc::clone(&qa), Arc::clone(&ka), Arc::clone(&va));
        let parts = pool_map(jobs, move |(u0, mut att, mut out)| {
            let units = att
                .chunks_mut((tq * tk).max(1))
                .zip(out.chunks_mut((tq * dh).max(1)));
            for (u, (att, out)) in (u0..).zip(units) {
                let q = View::rows(&q2[at(u, tq)..], d);
                let k = View::transposed(&k2[at(u, tk)..], d);
                sgemm_view(q, k, att, tk, (tq, dh, tk));
                vectorize(|| {
                    for (i, row) in att.chunks_mut(tk).enumerate() {
                        match &mask {
                            Some(m) => row
                                .iter_mut()
                                .zip(&m[i * tk..])
                                .for_each(|(s, m)| *s = *s * scale + m),
                            None => row.iter_mut().for_each(|s| *s *= scale),
                        }
                        vmath::softmax_row(row);
                    }
                });
                let v = View::rows(&v2[at(u, tk)..], d);
                sgemm_view(View::rows(att, tk), v, out, dh, (tq, tk, dh));
            }
            (att, out)
        });
        let mut out = scratch::take(nb * tq * d);
        let mut atts = Vec::with_capacity(parts.len());
        for (i, (att, o)) in parts.into_iter().enumerate() {
            scatter(&o, &mut out, i * per, tq, dh, |u| at(u, tq), d);
            scratch::give(o);
            atts.push(Arc::new(Scratch(att)));
        }
        self.tape().op(
            &[self, k, v],
            tensor(&[nb, tq, d], out),
            Box::new(move |g, _, _| {
                let ga = Arc::new(Scratch(g.data));
                let jobs: Vec<_> = (0..units)
                    .step_by(per)
                    .zip(&atts)
                    .map(|(u, att)| {
                        let c = per.min(units - u);
                        let part = |t: usize| scratch::zeroed(c * t * dh);
                        (u, Arc::clone(att), [part(tq), part(tk), part(tk)])
                    })
                    .collect();
                let (qa, ka, va) = (Arc::clone(&qa), Arc::clone(&ka), Arc::clone(&va));
                let parts = pool_map(jobs, move |(u0, att, [mut gq, mut gk, mut gv])| {
                    let mut gs = Scratch(scratch::take(tq * tk));
                    for (i, att) in att.chunks((tq * tk).max(1)).enumerate() {
                        let u = u0 + i;
                        let g = View::rows(&ga[at(u, tq)..], d);
                        let (oq, ok) = (i * tq * dh, i * tk * dh);
                        let att_t = View::transposed(att, tk);
                        sgemm_view(att_t, g, &mut gv[ok..], dh, (tk, tq, dh));
                        gs.fill(0.0);
                        let vt = View::transposed(&va[at(u, tk)..], d);
                        sgemm_view(g, vt, &mut gs, tk, (tq, dh, tk));
                        vectorize(|| {
                            for (g, a) in gs.chunks_mut(tk).zip(att.chunks(tk)) {
                                let dot = dot_f32(g, a);
                                for (g, a) in g.iter_mut().zip(a) {
                                    *g = a * (*g - dot) * scale;
                                }
                            }
                        });
                        let k = View::rows(&ka[at(u, tk)..], d);
                        sgemm_view(View::rows(&gs, tk), k, &mut gq[oq..], dh, (tq, tk, dh));
                        let q = View::rows(&qa[at(u, tq)..], d);
                        let gst = View::transposed(&gs, tk);
                        sgemm_view(gst, q, &mut gk[ok..], dh, (tk, tq, dh));
                    }
                    [gq, gk, gv]
                });
                let lens = [tq, tk, tk];
                let mut grads = lens.map(|t| scratch::take(nb * t * d));
                for (i, part) in parts.into_iter().enumerate() {
                    for ((part, grad), t) in part.into_iter().zip(&mut grads).zip(lens) {
                        scatter(&part, grad, i * per, t, dh, |u| at(u, t), d);
                        scratch::give(part);
                    }
                }
                let [gq, gk, gv] = grads;
                vec![
                    Some(tensor(&[nb, tq, d], gq)),
                    Some(tensor(&[nb, tk, d], gk)),
                    Some(tensor(&[nb, tk, d], gv)),
                ]
            }),
        )
    }

    /// LSTM over `self` = `[B, T, I]` with zero initial state: hidden states `[B, T, H]`. `wi` is
    /// `[I, 4H]`, `wh` is `[H, 4H]` and `b` is `[4H]`, with the input, forget, cell and output
    /// gates in this order.
    pub fn lstm(self, wi: Var<'t>, wh: Var<'t>, b: Var<'t>) -> Var<'t> {
        self.recurrent(Cell::Lstm, wi, wh, &[b])
    }

    /// GRU over `self` = `[B, T, I]` with zero initial state: hidden states `[B, T, H]`. `wi` is
    /// `[I, 3H]`, `wh` is `[H, 3H]`, `bi` and `bh` are `[3H]`, with the reset, update and new
    /// gates in this order. The reset gate is applied after the recurrent product, as in PyTorch.
    pub fn gru(self, wi: Var<'t>, wh: Var<'t>, bi: Var<'t>, bh: Var<'t>) -> Var<'t> {
        self.recurrent(Cell::Gru, wi, wh, &[bi, bh])
    }

    fn recurrent(self, cell: Cell, wi: Var<'t>, wh: Var<'t>, bias: &[Var<'t>]) -> Var<'t> {
        const GROUP: usize = 16;
        let s = self.shape();
        let (nb, t, inp) = (s[0], s[1], s[2]);
        let (h, gh) = (wh.shape()[0], wh.shape()[1]);
        assert!(
            gh == cell.gates() * h && wi.shape() == [inp, gh],
            "recurrent layer: weight shapes"
        );
        let x = shared(self);
        let net = Arc::new(Net {
            cell,
            t,
            inp,
            h,
            wi: shared(wi),
            wh: shared(wh),
            bias: bias.iter().map(|b| shared(*b)).collect(),
        });
        let starts: Vec<usize> = (0..nb).step_by(GROUP).collect();
        let (n2, x2) = (Arc::clone(&net), Arc::clone(&x));
        let wh_packed = PackedF32::new(View::rows(&net.wh, gh), h, gh);
        let runs = pool_map(starts, move |b0| {
            let rows = GROUP.min(nb - b0);
            Arc::new(n2.forward(&x2[b0 * t * inp..(b0 + rows) * t * inp], rows, &wh_packed))
        });
        let mut out = scratch::take(nb * t * h);
        for (part, run) in out.chunks_mut((GROUP * t * h).max(1)).zip(&runs) {
            swap_leading(&run.hidden[run.rows * h..], part, t, run.rows, h);
        }
        let need_x = self.needs_grad();
        let mut parents = vec![self, wi, wh];
        parents.extend(bias);
        self.tape().op(
            &parents,
            tensor(&[nb, t, h], out),
            Box::new(move |g, p, _| {
                let ga = Arc::new(Scratch(g.data));
                let jobs: Vec<_> = runs.iter().cloned().enumerate().collect();
                let n2 = Arc::clone(&net);
                let wht = PackedF32::new(View::transposed(&net.wh, gh), gh, h);
                let parts = pool_map(jobs, move |(i, run)| {
                    let at = i * GROUP * t * h;
                    n2.backward(&run, &ga[at..at + run.rows * t * h], &wht, need_x)
                });
                let mut grads: Vec<Option<Tensor>> =
                    p.iter().map(|p| Some(Tensor::zeros(&p.shape))).collect();
                for (i, (gx, rest)) in parts.into_iter().enumerate() {
                    if let Some(Some(all)) = grads.first_mut() {
                        let at = i * GROUP * t * inp;
                        all.data[at..at + gx.len()].copy_from_slice(&gx);
                    }
                    for (sum, part) in grads[1..].iter_mut().flatten().zip(rest) {
                        sum.data.iter_mut().zip(&part).for_each(|(a, b)| *a += b);
                    }
                }
                grads
            }),
        )
    }
}

/// Write rows of width `dh`, `t` per unit, to `out`, where unit `u` starts at `start(u)` and its rows
/// are `d` apart.
fn scatter(
    part: &[f32],
    out: &mut [f32],
    u0: usize,
    t: usize,
    dh: usize,
    start: impl Fn(usize) -> usize,
    d: usize,
) {
    for (u, unit) in (u0..).zip(part.chunks((t * dh).max(1))) {
        for (i, row) in unit.chunks(dh).enumerate() {
            let at = start(u) + i * d;
            out[at..at + dh].copy_from_slice(row);
        }
    }
}

/// `[a, b, w]` to `[b, a, w]`.
fn swap_leading(src: &[f32], dst: &mut [f32], a: usize, b: usize, w: usize) {
    for i in 0..a {
        for j in 0..b {
            let (from, to) = ((i * b + j) * w, (j * a + i) * w);
            dst[to..to + w].copy_from_slice(&src[from..from + w]);
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Cell {
    Lstm,
    Gru,
}
impl Cell {
    fn gates(self) -> usize {
        match self {
            Cell::Lstm => 4,
            Cell::Gru => 3,
        }
    }
}

/// A recurrent layer with `t` steps, `inp` inputs and `h` hidden units.
struct Net {
    cell: Cell,
    t: usize,
    inp: usize,
    h: usize,
    wi: Arc<Scratch>,
    wh: Arc<Scratch>,
    bias: Vec<Arc<Scratch>>,
}

/// What the backward pass needs from the forward pass of `rows` sequences. The first axis of every
/// array is the time step.
struct Run {
    rows: usize,
    x: Scratch,
    /// Gate values after their activation.
    gates: Scratch,
    /// `t + 1` hidden states; the first is zero.
    hidden: Scratch,
    /// LSTM: `t + 1` cell states. GRU: the recurrent part of the new gate.
    extra: Scratch,
}

/// The `N` gates of one row, each a slice of `h` values.
#[inline(always)]
fn split<const N: usize>(row: &[f32], h: usize) -> [&[f32]; N] {
    std::array::from_fn(|i| &row[i * h..(i + 1) * h])
}

impl Net {
    fn forward(&self, x: &[f32], rows: usize, wh: &PackedF32) -> Run {
        let (t, h, gh) = (self.t, self.h, self.cell.gates() * self.h);
        let mut xt = Scratch(scratch::take(x.len()));
        swap_leading(x, &mut xt, rows, t, self.inp);
        // the input part of all steps in one product
        let mut gates = Scratch(scratch::zeroed(t * rows * gh));
        let (xv, wi) = (View::rows(&xt, self.inp), View::rows(&self.wi, gh));
        sgemm_view(xv, wi, &mut gates, gh, (t * rows, self.inp, gh));
        let mut hidden = Scratch(scratch::zeroed((t + 1) * rows * h));
        let mut extra = Scratch(scratch::zeroed((t + 1) * rows * h));
        let mut rec = vec![0.0f32; rows * gh];
        for step in 0..t {
            let (prev, next) = hidden[step * rows * h..].split_at_mut(rows * h);
            let g = &mut gates[step * rows * gh..(step + 1) * rows * gh];
            match self.cell {
                Cell::Lstm => {
                    wh.add_product(prev, g, rows);
                    let (c0, c1) = extra[step * rows * h..].split_at_mut(rows * h);
                    vectorize(|| {
                        for r in 0..rows {
                            let g = &mut g[r * gh..(r + 1) * gh];
                            g.iter_mut().zip(&**self.bias[0]).for_each(|(v, b)| *v += b);
                            for (i, part) in g.chunks_exact_mut(h).enumerate() {
                                if i == 2 {
                                    part.iter_mut().for_each(|v| *v = vmath::tanh(*v));
                                } else {
                                    part.iter_mut().for_each(|v| *v = vmath::sigmoid(*v));
                                }
                            }
                            let [i, f, n, o] = split::<4>(g, h);
                            let at = r * h..(r + 1) * h;
                            let (c0, c1) = (&c0[at.clone()], &mut c1[at.clone()]);
                            let out = &mut next[at];
                            for j in 0..h {
                                c1[j] = f[j] * c0[j] + i[j] * n[j];
                                out[j] = o[j] * vmath::tanh(c1[j]);
                            }
                        }
                    });
                }
                Cell::Gru => {
                    rec.fill(0.0);
                    wh.add_product(prev, &mut rec, rows);
                    let keep = &mut extra[step * rows * h..(step + 1) * rows * h];
                    vectorize(|| {
                        for r in 0..rows {
                            let g = &mut g[r * gh..(r + 1) * gh];
                            let rec = &mut rec[r * gh..(r + 1) * gh];
                            g.iter_mut().zip(&**self.bias[0]).for_each(|(v, b)| *v += b);
                            rec.iter_mut()
                                .zip(&**self.bias[1])
                                .for_each(|(v, b)| *v += b);
                            let (gates, n) = g.split_at_mut(2 * h);
                            for (v, r) in gates.iter_mut().zip(&*rec) {
                                *v = vmath::sigmoid(*v + r);
                            }
                            let (reset, z) = gates.split_at(h);
                            let at = r * h..(r + 1) * h;
                            let (keep, prev) = (&mut keep[at.clone()], &prev[at.clone()]);
                            keep.copy_from_slice(&rec[2 * h..]);
                            let out = &mut next[at];
                            for j in 0..h {
                                n[j] = vmath::tanh(n[j] + reset[j] * keep[j]);
                                out[j] = n[j] - z[j] * n[j] + z[j] * prev[j];
                            }
                        }
                    });
                }
            }
        }
        Run {
            rows,
            x: xt,
            gates,
            hidden,
            extra,
        }
    }

    /// Gradients of the inputs (empty unless `need_x`) and of the weights and biases, given the
    /// gradient `g` (`[rows, t, h]`) of the hidden states.
    fn backward(
        &self,
        run: &Run,
        g: &[f32],
        wht: &PackedF32,
        need_x: bool,
    ) -> (Vec<f32>, Vec<Vec<f32>>) {
        let (t, h, rows, gh) = (self.t, self.h, run.rows, self.cell.gates() * self.h);
        let gru = self.cell == Cell::Gru;
        // gradients of the gates before their activation: input part and recurrent part, which
        // are the same for the LSTM
        let mut di = Scratch(scratch::take(t * rows * gh));
        let mut dr = Scratch(scratch::take(if gru { t * rows * gh } else { 0 }));
        let (mut dh, mut dc) = (vec![0.0f32; rows * h], vec![0.0f32; rows * h]);
        for step in (0..t).rev() {
            let span = step * rows * gh..(step + 1) * rows * gh;
            vectorize(|| {
                for r in 0..rows {
                    let at = r * h..(r + 1) * h;
                    let dh = &mut dh[at.clone()];
                    let from = (r * t + step) * h;
                    dh.iter_mut()
                        .zip(&g[from..from + h])
                        .for_each(|(a, b)| *a += b);
                    let row = (step * rows + r) * gh..(step * rows + r + 1) * gh;
                    let gates = &run.gates[row.clone()];
                    let d = &mut di[row.clone()];
                    let state = (step * rows + r) * h..(step * rows + r + 1) * h;
                    if gru {
                        let [reset, z, n] = split::<3>(gates, h);
                        let (rec, prev) = (&run.extra[state.clone()], &run.hidden[state]);
                        let dr = &mut dr[row];
                        let (d0, rest) = d.split_at_mut(h);
                        let (d1, d2) = rest.split_at_mut(h);
                        for j in 0..h {
                            d1[j] = dh[j] * (prev[j] - n[j]) * z[j] * (1.0 - z[j]);
                            d2[j] = dh[j] * (1.0 - z[j]) * (1.0 - n[j] * n[j]);
                            d0[j] = d2[j] * rec[j] * reset[j] * (1.0 - reset[j]);
                            dh[j] *= z[j];
                        }
                        dr[..h].copy_from_slice(d0);
                        dr[h..2 * h].copy_from_slice(d1);
                        for (o, (d, r)) in dr[2 * h..].iter_mut().zip(d2.iter().zip(reset)) {
                            *o = d * r;
                        }
                    } else {
                        let [i, f, n, o] = split::<4>(gates, h);
                        let c0 = &run.extra[state.clone()];
                        let c1 = &run.extra[state.start + rows * h..state.end + rows * h];
                        let dc = &mut dc[at];
                        let (d0, rest) = d.split_at_mut(h);
                        let (d1, rest) = rest.split_at_mut(h);
                        let (d2, d3) = rest.split_at_mut(h);
                        for j in 0..h {
                            let tc = vmath::tanh(c1[j]);
                            d3[j] = dh[j] * tc * o[j] * (1.0 - o[j]);
                            let c = dc[j] + dh[j] * o[j] * (1.0 - tc * tc);
                            d0[j] = c * n[j] * i[j] * (1.0 - i[j]);
                            d1[j] = c * c0[j] * f[j] * (1.0 - f[j]);
                            d2[j] = c * i[j] * (1.0 - n[j] * n[j]);
                            dc[j] = c * f[j];
                            dh[j] = 0.0;
                        }
                    }
                }
            });
            wht.add_product(if gru { &dr[span] } else { &di[span] }, &mut dh, rows);
        }
        let rec: &[f32] = if gru { &dr } else { &di };
        let n = t * rows;
        let mut gwi = vec![0.0f32; self.inp * gh];
        let xt = View::transposed(&run.x, self.inp);
        sgemm_view(xt, View::rows(&di, gh), &mut gwi, gh, (self.inp, n, gh));
        let mut gwh = vec![0.0f32; h * gh];
        let ht = View::transposed(&run.hidden, h);
        sgemm_view(ht, View::rows(rec, gh), &mut gwh, gh, (h, n, gh));
        let sum = |d: &[f32]| {
            let mut s = vec![0.0f32; gh];
            vectorize(|| {
                for r in d.chunks_exact(gh.max(1)) {
                    s.iter_mut().zip(r).for_each(|(a, b)| *a += b);
                }
            });
            s
        };
        let mut rest = vec![gwi, gwh, sum(&di)];
        if gru {
            rest.push(sum(&dr));
        }
        let mut gx = vec![];
        if need_x {
            let mut by_time = vec![0.0f32; n * self.inp];
            let wit = View::transposed(&self.wi, gh);
            sgemm_view(
                View::rows(&di, gh),
                wit,
                &mut by_time,
                self.inp,
                (n, gh, self.inp),
            );
            gx = vec![0.0f32; n * self.inp];
            swap_leading(&by_time, &mut gx, t, rows, self.inp);
        }
        (gx, rest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tape;
    use dsml_core::Rng;

    /// The fused operation and its composition from elementary ones have the same values and
    /// gradients.
    fn same(
        shapes: &[&[usize]],
        fused: impl for<'a> Fn(&[Var<'a>]) -> Var<'a>,
        composed: impl for<'a> Fn(&[Var<'a>]) -> Var<'a>,
    ) {
        let mut rng = Rng::new(11);
        let inputs: Vec<Tensor> = shapes
            .iter()
            .map(|s| Tensor::randn(s, 0.7, &mut rng))
            .collect();
        let mut weights = None;
        let mut run = |f: &dyn for<'a> Fn(&[Var<'a>]) -> Var<'a>| {
            let tape = Tape::new();
            let vars: Vec<Var> = inputs.iter().map(|t| tape.leaf(t.clone())).collect();
            let y = f(&vars);
            let w = weights
                .get_or_insert_with(|| Tensor::randn(&y.shape(), 1.0, &mut rng))
                .clone();
            let g = tape.backward(y.mul(tape.constant(w)).sum());
            let grads = vars.iter().map(|v| g.get(*v).unwrap().clone());
            (y.value(), grads.collect::<Vec<_>>())
        };
        let (a, ga) = run(&fused);
        let (b, gb) = run(&composed);
        assert!(a.approx_eq(&b, 1e-5), "values");
        for (i, (x, y)) in ga.iter().zip(&gb).enumerate() {
            let size = y.data.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            assert!(x.approx_eq(y, 2e-5 * size), "gradient of input {i}");
        }
    }

    #[test]
    fn layer_norm_matches_its_definition() {
        same(
            &[&[3, 4, 21], &[21], &[21]],
            |v| v[0].layer_norm_affine(v[1], v[2], 1e-5),
            |v| {
                let xc = v[0].sub(v[0].mean_axis(2, true));
                let var = xc.mul(xc).mean_axis(2, true);
                xc.div(var.add_scalar(1e-5).sqrt()).mul(v[1]).add(v[2])
            },
        );
    }

    #[test]
    fn linear_matches_matmul_and_add() {
        same(
            &[&[2, 5, 7], &[7, 19], &[19]],
            |v| v[0].linear(v[1], Some(v[2])),
            |v| v[0].matmul(v[1]).add(v[2]),
        );
        // several parts, with and without a separate sum for the weights
        for (rows, k, n) in [(700, 20, 40), (60, 90, 70)] {
            let shapes: [&[usize]; 3] = [&[rows, k], &[k, n], &[n]];
            same(
                &shapes,
                |v| v[0].dense(v[1], Some(v[2]), Activation::Gelu),
                |v| v[0].matmul(v[1]).add(v[2]).gelu(),
            );
            same(
                &shapes,
                |v| v[0].dense(v[1], Some(v[2]), Activation::Relu),
                |v| v[0].matmul(v[1]).add(v[2]).relu(),
            );
        }
    }

    #[test]
    fn attention_matches_its_definition() {
        // the second shape is large enough for the pool
        for (b, tq, tk) in [(2, 5, 3), (3, 40, 50)] {
            let mask = Tensor::randn(&[tq, tk], 1.0, &mut Rng::new(5));
            let (d, heads) = (24, 4);
            same(
                &[&[b, tq, d], &[b, tk, d], &[b, tk, d]],
                |v| v[0].attention(v[1], v[2], heads, Some(&mask)),
                |v| {
                    let q = v[0]
                        .reshape(&[b, tq, heads, d / heads])
                        .permute(&[0, 2, 1, 3]);
                    let k = v[1]
                        .reshape(&[b, tk, heads, d / heads])
                        .permute(&[0, 2, 1, 3]);
                    let w = v[2]
                        .reshape(&[b, tk, heads, d / heads])
                        .permute(&[0, 2, 1, 3]);
                    let s = q.matmul(k.t()).mul_scalar(1.0 / 6f32.sqrt());
                    let a = s.add(v[0].tape().constant(mask.clone())).softmax();
                    a.matmul(w).permute(&[0, 2, 1, 3]).reshape(&[b, tq, d])
                },
            );
        }
    }

    #[test]
    fn recurrent_layers_match_their_definitions() {
        let (b, t, i, h) = (19, 4, 5, 9); // two groups of sequences
        same(
            &[&[b, t, i], &[i, 4 * h], &[h, 4 * h], &[4 * h]],
            |v| v[0].lstm(v[1], v[2], v[3]),
            |v| {
                let zero = v[0].tape().constant(Tensor::zeros(&[b, h]));
                let (mut hs, mut c, mut outs) = (zero, zero, vec![]);
                for step in 0..t {
                    let x = v[0].narrow(1, step, 1).reshape(&[b, i]);
                    let g = x.matmul(v[1]).add(hs.matmul(v[2])).add(v[3]);
                    let part = |k: usize| g.narrow(1, k * h, h);
                    c = part(1).sigmoid().mul(c);
                    c = c.add(part(0).sigmoid().mul(part(2).tanh()));
                    hs = part(3).sigmoid().mul(c.tanh());
                    outs.push(hs.reshape(&[b, 1, h]));
                }
                Var::cat(&outs, 1)
            },
        );
        same(
            &[&[b, t, i], &[i, 3 * h], &[h, 3 * h], &[3 * h], &[3 * h]],
            |v| v[0].gru(v[1], v[2], v[3], v[4]),
            |v| {
                let mut hs = v[0].tape().constant(Tensor::zeros(&[b, h]));
                let mut outs = vec![];
                for step in 0..t {
                    let x = v[0].narrow(1, step, 1).reshape(&[b, i]);
                    let gi = x.matmul(v[1]).add(v[3]);
                    let gh = hs.matmul(v[2]).add(v[4]);
                    let r = gi.narrow(1, 0, h).add(gh.narrow(1, 0, h)).sigmoid();
                    let z = gi.narrow(1, h, h).add(gh.narrow(1, h, h)).sigmoid();
                    let n = r.mul(gh.narrow(1, 2 * h, h));
                    let n = gi.narrow(1, 2 * h, h).add(n).tanh();
                    hs = n.sub(z.mul(n)).add(z.mul(hs));
                    outs.push(hs.reshape(&[b, 1, h]));
                }
                Var::cat(&outs, 1)
            },
        );
    }
}
