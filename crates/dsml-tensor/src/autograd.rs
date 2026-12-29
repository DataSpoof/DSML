//! Tape-based reverse-mode automatic differentiation.
//!
//! ```
//! use dsml_tensor::{Tape, Tensor};
//! let tape = Tape::new();
//! let x = tape.leaf(Tensor::new(&[2], vec![1.0, 2.0]).unwrap());
//! let y = x.mul(x).sum();            // y = Σ x²
//! let g = tape.backward(y);
//! assert_eq!(g.get(x).unwrap().data, vec![2.0, 4.0]);
//! ```
//!
//! Nodes are appended in execution order, so reverse id order is a valid topological
//! order for the backward pass. A `Tape` is single-threaded and lives for one step;
//! model parameters live outside as plain [`Tensor`]s (see `ParamStore` in dsml-deep).

use crate::fused::Activation;
use crate::tensor::{broadcast_shape, Tensor};
use dsml_core::matrix::{sgemm_view, View};
use dsml_core::scratch::{self, Scratch};
use dsml_core::simd::vectorize;
use dsml_core::{vmath, Rng};
use std::cell::RefCell;

/// (gradient of the output, inputs, output) → gradient of every input that needs one.
pub(crate) type GradFn = Box<dyn Fn(Tensor, &[&Tensor], &Tensor) -> Vec<Option<Tensor>>>;

struct Node {
    value: Tensor,
    parents: Vec<usize>,
    grad_fn: Option<GradFn>,
    /// Whether a leaf that wants a gradient feeds into this value.
    needs_grad: bool,
}

pub(crate) fn recycle(t: Tensor) {
    scratch::give(t.data);
}

/// Records operations for differentiation.
#[derive(Default)]
pub struct Tape {
    nodes: RefCell<Vec<Node>>,
}

impl Drop for Tape {
    fn drop(&mut self) {
        for n in self.nodes.get_mut().drain(..) {
            recycle(n.value);
        }
    }
}

/// A handle to a value on a tape.
#[derive(Clone, Copy)]
pub struct Var<'t> {
    pub id: usize,
    tape: &'t Tape,
}

/// Gradients produced by [`Tape::backward`].
pub struct Grads {
    grads: Vec<Option<Tensor>>,
}
impl Drop for Grads {
    fn drop(&mut self) {
        self.grads.drain(..).flatten().for_each(recycle);
    }
}
impl Grads {
    pub fn get(&self, v: Var) -> Option<&Tensor> {
        self.grads.get(v.id).and_then(|g| g.as_ref())
    }
    pub fn get_id(&self, id: usize) -> Option<&Tensor> {
        self.grads.get(id).and_then(|g| g.as_ref())
    }
}

impl Tape {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.nodes.borrow().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn push(
        &self,
        value: Tensor,
        parents: Vec<usize>,
        grad_fn: Option<GradFn>,
        needs_grad: bool,
    ) -> Var<'_> {
        let mut n = self.nodes.borrow_mut();
        n.push(Node {
            value,
            parents,
            grad_fn,
            needs_grad,
        });
        Var {
            id: n.len() - 1,
            tape: self,
        }
    }
    /// A leaf (input or parameter). Gradients are available for every leaf.
    pub fn leaf(&self, t: Tensor) -> Var<'_> {
        self.push(t, vec![], None, true)
    }
    /// A constant: no gradient is computed for it, nor for anything that depends on constants only.
    pub fn constant(&self, t: Tensor) -> Var<'_> {
        self.push(t, vec![], None, false)
    }
    pub fn value(&self, v: Var) -> Tensor {
        self.nodes.borrow()[v.id].value.copy()
    }
    pub(crate) fn op<'t>(&'t self, parents: &[Var<'t>], value: Tensor, f: GradFn) -> Var<'t> {
        let needs = parents.iter().any(|p| p.needs_grad());
        let ids = parents.iter().map(|p| p.id).collect();
        self.push(value, ids, needs.then_some(f), needs)
    }
    /// Reverse pass from a scalar (or any tensor, seeded with ones). The result holds the
    /// gradients of the leaves; those of intermediate values are freed on the way (see
    /// [`Tape::backward_retain`]).
    pub fn backward(&self, root: Var) -> Grads {
        self.run_backward(root, false)
    }
    /// [`Tape::backward`] that keeps the gradient of every intermediate value as well.
    pub fn backward_retain(&self, root: Var) -> Grads {
        self.run_backward(root, true)
    }
    fn run_backward(&self, root: Var, retain: bool) -> Grads {
        let nodes = self.nodes.borrow();
        let mut grads: Vec<Option<Tensor>> = (0..nodes.len()).map(|_| None).collect();
        grads[root.id] = Some(Tensor::ones(&nodes[root.id].value.shape));
        for id in (0..=root.id).rev() {
            let node = &nodes[id];
            let Some(f) = &node.grad_fn else { continue };
            let Some(g) = grads[id].take() else { continue };
            if retain {
                grads[id] = Some(g.copy());
            }
            let pv: Vec<&Tensor> = node.parents.iter().map(|&p| &nodes[p].value).collect();
            let pg = f(g, &pv, &node.value);
            for (&p, gp) in node.parents.iter().zip(pg) {
                let Some(gp) = gp else { continue };
                if !nodes[p].needs_grad {
                    recycle(gp);
                    continue;
                }
                match &mut grads[p] {
                    Some(acc) => {
                        add_into(&mut acc.data, &gp.data);
                        recycle(gp);
                    }
                    slot @ None => *slot = Some(gp),
                }
            }
        }
        Grads { grads }
    }
}

pub(crate) fn add_into(acc: &mut [f32], v: &[f32]) {
    vectorize(|| acc.iter_mut().zip(v).for_each(|(a, b)| *a += b));
}

/// Gradient of an operation with one input.
fn one(t: Tensor) -> Vec<Option<Tensor>> {
    vec![Some(t)]
}

/// Bring a broadcast gradient back to `shape`.
fn reduce_owned(g: Tensor, shape: &[usize]) -> Tensor {
    if g.shape == shape {
        return g;
    }
    let r = g.reduce_to(shape);
    recycle(g);
    r
}

fn unary<'t>(x: Var<'t>, value: Tensor, d: impl Fn(f32, f32) -> f32 + 'static) -> Var<'t> {
    // d(input, output) = local derivative
    x.tape.op(
        &[x],
        value,
        Box::new(move |mut g, p, out| {
            vectorize(|| {
                for ((g, i), o) in g.data.iter_mut().zip(&p[0].data).zip(&out.data) {
                    *g *= d(*i, *o);
                }
            });
            one(g)
        }),
    )
}

/// An elementwise function that yields its value and derivative together.
fn unary_with<'t>(x: Var<'t>, f: impl Fn(f32) -> (f32, f32)) -> Var<'t> {
    let (value, slope) = x.val(|a| {
        let mut y = scratch::take(a.data.len());
        let mut d = Scratch(scratch::take(a.data.len()));
        vectorize(|| {
            for ((x, y), d) in a.data.iter().zip(&mut y).zip(&mut d.0) {
                (*y, *d) = f(*x);
            }
        });
        let value = Tensor {
            shape: a.shape.clone(),
            data: y,
        };
        (value, d)
    });
    x.tape.op(
        &[x],
        value,
        Box::new(move |mut g, _, _| {
            vectorize(|| g.data.iter_mut().zip(&slope.0).for_each(|(g, d)| *g *= d));
            one(g)
        }),
    )
}

/// A constant sparse matrix in CSR form, for [`Var::spmm`] (graph adjacency, say).
#[derive(Clone, Debug, PartialEq)]
pub struct CsrF32 {
    pub rows: usize,
    pub cols: usize,
    /// Row `r` holds entries `indptr[r]..indptr[r + 1]`.
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub values: Vec<f32>,
}
impl CsrF32 {
    /// The non-zeros of a row-major `rows × cols` matrix.
    pub fn from_dense(rows: usize, cols: usize, data: &[f32]) -> CsrF32 {
        assert_eq!(data.len(), rows * cols, "CsrF32::from_dense: data length");
        let (mut indptr, mut indices, mut values) = (vec![0], vec![], vec![]);
        for r in 0..rows {
            for (c, &v) in data[r * cols..(r + 1) * cols].iter().enumerate() {
                if v != 0.0 {
                    indices.push(c);
                    values.push(v);
                }
            }
            indptr.push(indices.len());
        }
        CsrF32 {
            rows,
            cols,
            indptr,
            indices,
            values,
        }
    }
    /// `self · x` for row-major `x` of shape `[cols, k]`.
    pub fn matmul_dense(&self, x: &[f32], k: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * k];
        if k == 0 {
            return out;
        }
        let rows_per = if self.values.len() * k >= 1 << 18 {
            64
        } else {
            self.rows.max(1)
        };
        dsml_core::parallel::par_chunks_mut(&mut out, rows_per * k, |b, block| {
            for (i, o) in block.chunks_mut(k).enumerate() {
                let r = b * rows_per + i;
                for e in self.indptr[r]..self.indptr[r + 1] {
                    let (c, v) = (self.indices[e], self.values[e]);
                    o.iter_mut()
                        .zip(&x[c * k..(c + 1) * k])
                        .for_each(|(a, b)| *a += v * b);
                }
            }
        });
        out
    }
}

impl<'t> Var<'t> {
    /// `a · self` for a constant sparse `a` (`[r, c]`) and `self` of shape `[c, k]`. Only `self`
    /// receives a gradient (`aᵀ · g`), so no dense `r × c` gradient is ever formed.
    pub fn spmm(self, a: &std::sync::Arc<CsrF32>) -> Var<'t> {
        let s = self.shape();
        assert!(
            s.len() == 2 && s[0] == a.cols,
            "spmm: need [{}, k], got {s:?}",
            a.cols
        );
        let k = s[1];
        let out = self.val(|x| Tensor {
            shape: vec![a.rows, k],
            data: a.matmul_dense(&x.data, k),
        });
        let a = std::sync::Arc::clone(a);
        self.tape.op(
            &[self],
            out,
            Box::new(move |g, p, _| {
                let mut gx = Tensor::zeros(&p[0].shape);
                for r in 0..a.rows {
                    let gr = &g.data[r * k..(r + 1) * k];
                    for e in a.indptr[r]..a.indptr[r + 1] {
                        let (c, v) = (a.indices[e], a.values[e]);
                        gx.data[c * k..(c + 1) * k]
                            .iter_mut()
                            .zip(gr)
                            .for_each(|(o, b)| *o += v * b);
                    }
                }
                one(gx)
            }),
        )
    }
    pub fn tape(&self) -> &'t Tape {
        self.tape
    }
    pub fn value(&self) -> Tensor {
        self.tape.value(*self)
    }
    pub fn shape(&self) -> Vec<usize> {
        self.tape.nodes.borrow()[self.id].value.shape.clone()
    }
    pub(crate) fn needs_grad(&self) -> bool {
        self.tape.nodes.borrow()[self.id].needs_grad
    }
    pub fn item(&self) -> f32 {
        self.tape.nodes.borrow()[self.id].value.data[0]
    }
    pub(crate) fn val<R>(&self, f: impl FnOnce(&Tensor) -> R) -> R {
        f(&self.tape.nodes.borrow()[self.id].value)
    }
    /// Stop gradients.
    pub fn detach(&self) -> Var<'t> {
        self.tape.constant(self.value())
    }

    // ------------------------------------------------ elementwise binary (broadcast)
    pub fn add(self, o: Var<'t>) -> Var<'t> {
        let v = self
            .val(|a| o.val(|b| a.add(b)))
            .expect("add: shapes must broadcast");
        self.tape.op(
            &[self, o],
            v,
            Box::new(|g, p, _| {
                let ga = if g.shape == p[0].shape {
                    g.copy()
                } else {
                    g.reduce_to(&p[0].shape)
                };
                vec![Some(ga), Some(reduce_owned(g, &p[1].shape))]
            }),
        )
    }
    pub fn sub(self, o: Var<'t>) -> Var<'t> {
        let v = self
            .val(|a| o.val(|b| a.zip(b, |x, y| x - y)))
            .expect("sub: shapes must broadcast");
        self.tape.op(
            &[self, o],
            v,
            Box::new(|g, p, _| {
                let gb = reduce_owned(g.scale(-1.0), &p[1].shape);
                vec![Some(reduce_owned(g, &p[0].shape)), Some(gb)]
            }),
        )
    }
    pub fn mul(self, o: Var<'t>) -> Var<'t> {
        let v = self
            .val(|a| o.val(|b| a.mul(b)))
            .expect("mul: shapes must broadcast");
        let (na, nb) = (self.needs_grad(), o.needs_grad());
        self.tape.op(
            &[self, o],
            v,
            Box::new(move |g, p, _| {
                let part = |other: &Tensor, shape: &[usize]| {
                    reduce_owned(g.mul(other).expect("bcast"), shape)
                };
                let ga = na.then(|| part(p[1], &p[0].shape));
                let gb = nb.then(|| part(p[0], &p[1].shape));
                recycle(g);
                vec![ga, gb]
            }),
        )
    }
    pub fn div(self, o: Var<'t>) -> Var<'t> {
        let v = self
            .val(|a| o.val(|b| a.zip(b, |x, y| x / y)))
            .expect("div: shapes must broadcast");
        self.tape.op(
            &[self, o],
            v,
            Box::new(|g, p, _| {
                let ga = g
                    .zip(p[1], |g, b| g / b)
                    .expect("bcast")
                    .reduce_to(&p[0].shape);
                let s = broadcast_shape(&p[0].shape, &p[1].shape).expect("bcast");
                let a_b = p[0].zip(p[1], |a, b| -a / (b * b)).expect("bcast");
                let gb = Tensor {
                    shape: s,
                    data: g.data.iter().zip(&a_b.data).map(|(x, y)| x * y).collect(),
                }
                .reduce_to(&p[1].shape);
                vec![Some(ga), Some(gb)]
            }),
        )
    }
    pub fn neg(self) -> Var<'t> {
        self.mul_scalar(-1.0)
    }
    pub fn add_scalar(self, s: f32) -> Var<'t> {
        let v = self.val(|a| a.map(|x| x + s));
        unary(self, v, |_, _| 1.0)
    }
    pub fn mul_scalar(self, s: f32) -> Var<'t> {
        let v = self.val(|a| a.map(|x| x * s));
        unary(self, v, move |_, _| s)
    }
    pub fn pow_scalar(self, e: f32) -> Var<'t> {
        let v = self.val(|a| a.map(|x| x.powf(e)));
        unary(self, v, move |i, _| e * i.powf(e - 1.0))
    }
    // ------------------------------------------------ elementwise unary
    pub fn exp(self) -> Var<'t> {
        let v = self.val(|a| a.map(vmath::exp));
        unary(self, v, |_, o| o)
    }
    pub fn log(self) -> Var<'t> {
        let v = self.val(|a| a.map(|x| x.max(1e-30).ln()));
        unary(self, v, |i, _| 1.0 / i.max(1e-30))
    }
    pub fn sqrt(self) -> Var<'t> {
        let v = self.val(|a| a.map(f32::sqrt));
        unary(self, v, |_, o| 0.5 / o.max(1e-12))
    }
    pub fn abs(self) -> Var<'t> {
        let v = self.val(|a| a.map(f32::abs));
        unary(self, v, |i, _| i.signum())
    }
    pub fn relu(self) -> Var<'t> {
        let v = self.val(|a| a.map(|x| x.max(0.0)));
        unary(self, v, |i, _| if i > 0.0 { 1.0 } else { 0.0 })
    }
    pub fn leaky_relu(self, slope: f32) -> Var<'t> {
        let v = self.val(|a| a.map(|x| if x > 0.0 { x } else { slope * x }));
        unary(self, v, move |i, _| if i > 0.0 { 1.0 } else { slope })
    }
    pub fn sigmoid(self) -> Var<'t> {
        let v = self.val(|a| a.map(vmath::sigmoid));
        unary(self, v, |_, o| o * (1.0 - o))
    }
    pub fn tanh(self) -> Var<'t> {
        let v = self.val(|a| a.map(vmath::tanh));
        unary(self, v, |_, o| 1.0 - o * o)
    }
    /// GELU (tanh approximation, as in GPT-2 / BERT).
    pub fn gelu(self) -> Var<'t> {
        unary_with(self, crate::fused::gelu)
    }
    /// SiLU / swish: x·σ(x).
    pub fn silu(self) -> Var<'t> {
        unary_with(self, |x| {
            let s = vmath::sigmoid(x);
            (x * s, s * (1.0 + x * (1.0 - s)))
        })
    }
    // ------------------------------------------------ reductions
    pub fn sum(self) -> Var<'t> {
        let v = Tensor::scalar(self.val(|a| a.sum()));
        self.tape.op(
            &[self],
            v,
            Box::new(|g, p, _| one(Tensor::full(&p[0].shape, g.data[0]))),
        )
    }
    pub fn mean(self) -> Var<'t> {
        let n = self.val(|a| a.numel()) as f32;
        self.sum().mul_scalar(1.0 / n)
    }
    pub fn sum_axis(self, axis: usize, keepdim: bool) -> Var<'t> {
        let v = self.val(|a| a.sum_axis(axis, keepdim));
        self.tape.op(
            &[self],
            v,
            Box::new(move |g, p, _| {
                // every input element along `axis` receives the gradient of its output cell
                let (outer, d, inner) = p[0].split_axis(axis);
                let mut gx = Tensor::zeros(&p[0].shape);
                for o in 0..outer {
                    let src = &g.data[o * inner..(o + 1) * inner];
                    for k in 0..d {
                        let base = (o * d + k) * inner;
                        gx.data[base..base + inner].copy_from_slice(src);
                    }
                }
                one(gx)
            }),
        )
    }
    pub fn mean_axis(self, axis: usize, keepdim: bool) -> Var<'t> {
        let d = self.shape()[axis] as f32;
        self.sum_axis(axis, keepdim).mul_scalar(1.0 / d)
    }
    // ------------------------------------------------ shape
    pub fn reshape(self, shape: &[usize]) -> Var<'t> {
        let v = self
            .val(|a| Tensor::new(shape, scratch::copy_of(&a.data)))
            .expect("reshape: element count must match");
        self.tape.op(
            &[self],
            v,
            Box::new(|g, p, _| {
                one(Tensor {
                    shape: p[0].shape.clone(),
                    data: g.data,
                })
            }),
        )
    }
    pub fn permute(self, perm: &[usize]) -> Var<'t> {
        let v = self.val(|a| a.permute(perm)).expect("permute");
        let mut inv = vec![0; perm.len()];
        for (i, &p) in perm.iter().enumerate() {
            inv[p] = i;
        }
        self.tape.op(
            &[self],
            v,
            Box::new(move |g, _, _| {
                let r = g.permute(&inv).expect("permute");
                recycle(g);
                one(r)
            }),
        )
    }
    /// Swap the last two axes.
    pub fn t(self) -> Var<'t> {
        let n = self.shape().len();
        let mut p: Vec<usize> = (0..n).collect();
        p.swap(n - 1, n - 2);
        self.permute(&p)
    }
    pub fn matmul(self, o: Var<'t>) -> Var<'t> {
        if o.val(|w| w.ndim() == 2) && self.val(|x| x.ndim() >= 2) {
            return self.dense(o, None, Activation::Identity);
        }
        let v = self.val(|a| o.val(|b| a.matmul(b))).expect("matmul shapes");
        let (na, nb) = (self.needs_grad(), o.needs_grad());
        self.tape.op(
            &[self, o],
            v,
            Box::new(move |g, p, _| {
                let ga = na.then(|| {
                    let ga = g.matmul_t(p[1], false, true).expect("mm");
                    reduce_batch(ga, &p[0].shape)
                });
                let gb = nb.then(|| weight_grad(p[0], &g, p[1]));
                recycle(g);
                vec![ga, gb]
            }),
        )
    }
    /// `self · w + b`, a dense layer: `self` is `[.., k]`, `w` is `[k, n]` and `b` is `[n]`.
    pub fn linear(self, w: Var<'t>, b: Option<Var<'t>>) -> Var<'t> {
        self.dense(w, b, Activation::Identity)
    }
    pub fn narrow(self, axis: usize, start: usize, len: usize) -> Var<'t> {
        let v = self.val(|a| a.narrow(axis, start, len)).expect("narrow");
        self.tape.op(
            &[self],
            v,
            Box::new(move |g, p, _| {
                let (outer, d, inner) = p[0].split_axis(axis);
                let mut out = Tensor::zeros(&p[0].shape);
                for o in 0..outer {
                    for k in 0..len {
                        let dst = (o * d + start + k) * inner;
                        let src = (o * len + k) * inner;
                        out.data[dst..dst + inner].copy_from_slice(&g.data[src..src + inner]);
                    }
                }
                recycle(g);
                one(out)
            }),
        )
    }
    /// Concatenate several vars along `axis`.
    pub fn cat(vars: &[Var<'t>], axis: usize) -> Var<'t> {
        let tape = vars[0].tape;
        let (v, sizes) = {
            let nodes = tape.nodes.borrow();
            let refs: Vec<&Tensor> = vars.iter().map(|v| &nodes[v.id].value).collect();
            let sizes: Vec<usize> = refs.iter().map(|t| t.shape[axis]).collect();
            (Tensor::cat(&refs, axis).expect("cat"), sizes)
        };
        tape.op(
            vars,
            v,
            Box::new(move |g, _, _| {
                let mut off = 0;
                sizes
                    .iter()
                    .map(|&s| {
                        let r = g.narrow(axis, off, s).expect("narrow");
                        off += s;
                        Some(r)
                    })
                    .collect()
            }),
        )
    }
    // ------------------------------------------------ NN primitives
    /// Softmax over the last axis.
    pub fn softmax(self) -> Var<'t> {
        let v = self.val(|a| a.softmax_last());
        self.tape.op(
            &[self],
            v,
            Box::new(|mut g, _, out| {
                let d = *out.shape.last().expect("dim");
                vectorize(|| {
                    for (gr, sr) in g.data.chunks_mut(d).zip(out.data.chunks(d)) {
                        let dot = vmath::dot_f32(gr, sr);
                        gr.iter_mut().zip(sr).for_each(|(g, s)| *g = s * (*g - dot));
                    }
                });
                one(g)
            }),
        )
    }
    /// Log-softmax over the last axis.
    pub fn log_softmax(self) -> Var<'t> {
        let v = self.val(|a| {
            let d = *a.shape.last().expect("dim");
            let mut out = a.copy();
            let mut e = vec![0.0; d];
            vectorize(|| {
                for r in out.data.chunks_mut(d) {
                    e[..r.len()].copy_from_slice(r);
                    let lse = vmath::softmax_row(&mut e[..r.len()]);
                    r.iter_mut().for_each(|v| *v -= lse);
                }
            });
            out
        });
        self.tape.op(
            &[self],
            v,
            Box::new(|mut g, _, out| {
                let d = *out.shape.last().expect("dim");
                vectorize(|| {
                    for (gr, lr) in g.data.chunks_mut(d).zip(out.data.chunks(d)) {
                        let s = vmath::sum_slice(gr);
                        for (g, l) in gr.iter_mut().zip(lr) {
                            *g -= vmath::exp(*l) * s;
                        }
                    }
                });
                one(g)
            }),
        )
    }
    /// Mean cross-entropy of logits `[n, c]` against class indices; `ignore` skips a label (e.g. padding).
    pub fn cross_entropy(self, targets: &[usize], ignore: Option<usize>) -> Var<'t> {
        let valid = targets.iter().filter(|t| Some(**t) != ignore).count();
        let cnt = valid.max(1) as f32;
        // the probabilities minus the one-hot targets: the gradient, up to a factor
        let (loss, slope) = self.val(|x| {
            let c = *x.shape.last().expect("dim");
            assert_eq!(x.data.len(), targets.len() * c, "cross_entropy: rows");
            let mut p = Scratch(scratch::copy_of(&x.data));
            let mut loss = 0.0f32;
            vectorize(|| {
                for ((row, &t), x) in p.chunks_mut(c).zip(targets).zip(x.data.chunks(c)) {
                    if Some(t) == ignore {
                        row.fill(0.0);
                        continue;
                    }
                    let lse = vmath::softmax_row(row);
                    loss -= x[t] - lse;
                    row[t] -= 1.0;
                }
            });
            (loss / cnt, p)
        });
        self.tape.op(
            &[self],
            Tensor::scalar(loss),
            Box::new(move |g, p, _| {
                let s = g.data[0] / cnt;
                let mut data = scratch::take(slope.len());
                vectorize(|| data.iter_mut().zip(&*slope).for_each(|(o, d)| *o = d * s));
                one(Tensor {
                    shape: p[0].shape.clone(),
                    data,
                })
            }),
        )
    }
    /// Mean squared error against a constant target.
    pub fn mse(self, target: &Tensor) -> Var<'t> {
        let t = self.tape.constant(target.clone());
        let d = self.sub(t);
        d.mul(d).mean()
    }
    /// Mean binary cross-entropy with logits (numerically stable).
    pub fn bce_with_logits(self, target: &Tensor) -> Var<'t> {
        let n = target.numel() as f32;
        let tgt = target.clone();
        let loss = self.val(|z| {
            z.data
                .iter()
                .zip(&tgt.data)
                .map(|(z, y)| z.max(0.0) - z * y + (-z.abs()).exp().ln_1p())
                .sum::<f32>()
                / n
        });
        self.tape.op(
            &[self],
            Tensor::scalar(loss),
            Box::new(move |g, p, _| {
                one(Tensor {
                    shape: p[0].shape.clone(),
                    data: p[0]
                        .data
                        .iter()
                        .zip(&tgt.data)
                        .map(|(z, y)| g.data[0] * (1.0 / (1.0 + (-z).exp()) - y) / n)
                        .collect(),
                })
            }),
        )
    }
    /// Gather rows of a `[V, D]` weight: output `[ids.len(), D]` (embedding lookup).
    pub fn embedding(self, ids: &[usize]) -> Var<'t> {
        let (v, d) = self.val(|w| (w.shape[0], w.shape[1]));
        assert!(ids.iter().all(|&i| i < v), "embedding id out of range");
        let ids = ids.to_vec();
        let out = self.val(|w| {
            let mut data = scratch::take(ids.len() * d);
            for (o, &i) in data.chunks_mut(d.max(1)).zip(&ids) {
                o.copy_from_slice(&w.data[i * d..(i + 1) * d]);
            }
            Tensor {
                shape: vec![ids.len(), d],
                data,
            }
        });
        self.tape.op(
            &[self],
            out,
            Box::new(move |g, p, _| {
                let mut gw = Tensor::zeros(&p[0].shape);
                for (r, &i) in ids.iter().enumerate() {
                    add_into(
                        &mut gw.data[i * d..(i + 1) * d],
                        &g.data[r * d..(r + 1) * d],
                    );
                }
                one(gw)
            }),
        )
    }
    /// Inverted dropout (identity when `p == 0`).
    pub fn dropout(self, p: f32, rng: &mut Rng) -> Var<'t> {
        if p <= 0.0 {
            return self;
        }
        let shape = self.shape();
        let keep = 1.0 / (1.0 - p);
        let mask = Tensor {
            data: (0..crate::tensor::numel(&shape))
                .map(|_| {
                    if rng.next_f64() as f32 >= p {
                        keep
                    } else {
                        0.0
                    }
                })
                .collect(),
            shape,
        };
        let m = self.tape.constant(mask);
        self.mul(m)
    }
    /// Layer normalisation over the last axis (no affine; see [`Var::layer_norm_affine`]).
    pub fn layer_norm(self, eps: f32) -> Var<'t> {
        self.layer_norm_with(None, eps)
    }
    /// RMS normalisation over the last axis (LLaMA-style).
    pub fn rms_norm(self, eps: f32) -> Var<'t> {
        let n = self.shape().len();
        let ms = self.mul(self).mean_axis(n - 1, true);
        self.div(ms.add_scalar(eps).sqrt())
    }
    /// 2-D convolution: input `[N, C, H, W]`, weight `[O, C, KH, KW]` → `[N, O, OH, OW]`.
    pub fn conv2d(self, weight: Var<'t>, stride: usize, padding: usize) -> Var<'t> {
        self.conv2d_bias(weight, None, stride, padding)
    }
    /// [`Var::conv2d`] plus a bias `[O]` for every output channel.
    pub fn conv2d_bias(
        self,
        weight: Var<'t>,
        bias: Option<Var<'t>>,
        stride: usize,
        padding: usize,
    ) -> Var<'t> {
        let (xs, ws) = (self.shape(), weight.shape());
        let (n, c, h, w) = (xs[0], xs[1], xs[2], xs[3]);
        let (o, c2, kh, kw) = (ws[0], ws[1], ws[2], ws[3]);
        assert_eq!(c, c2, "conv2d channel mismatch");
        let oh = (h + 2 * padding - kh) / stride + 1;
        let ow = (w + 2 * padding - kw) / stride + 1;
        let geom = ConvGeom {
            c,
            h,
            w,
            kh,
            kw,
            stride,
            padding,
            oh,
            ow,
        };
        // Samples are independent and each product is small, so groups of samples run on the
        // process-wide pool. The group size is fixed: the sums over a group must not depend on the
        // number of threads.
        const GROUP: usize = 4;
        let (per, per_out, ckk) = (c * h * w, o * oh * ow, c * kh * kw);
        let shared = |d: &[f32]| std::sync::Arc::new(Scratch(scratch::copy_of(d)));
        let mut out = Tensor {
            shape: vec![n, o, oh, ow],
            data: scratch::take(n * per_out),
        };
        let (xa, wa) = (
            self.val(|x| shared(&x.data)),
            weight.val(|w| shared(&w.data)),
        );
        let jobs: Vec<(usize, Vec<f32>)> = (0..n)
            .step_by(GROUP)
            .map(|b0| (b0, scratch::zeroed(GROUP.min(n - b0) * per_out)))
            .collect();
        let (xj, wj) = (std::sync::Arc::clone(&xa), std::sync::Arc::clone(&wa));
        let bj = bias.map(|b| b.val(|b| b.data.clone()));
        assert!(bj.as_ref().map_or(true, |b| b.len() == o), "conv2d: bias");
        let parts = dsml_core::parallel::pool_map(jobs, move |(b0, mut out)| {
            let mut cols = Scratch(scratch::take(ckk * oh * ow));
            for (b, out) in (b0..).zip(out.chunks_mut(per_out)) {
                geom.im2col(&xj[b * per..(b + 1) * per], &mut cols);
                let (w, cols) = (View::rows(&wj, ckk), View::rows(&cols, oh * ow));
                sgemm_view(w, cols, out, oh * ow, (o, ckk, oh * ow));
                if let Some(b) = &bj {
                    for (ch, b) in out.chunks_mut(oh * ow).zip(b) {
                        vectorize(|| ch.iter_mut().for_each(|v| *v += b));
                    }
                }
            }
            out
        });
        for (dst, src) in out.data.chunks_mut(GROUP * per_out).zip(parts) {
            dst.copy_from_slice(&src);
            scratch::give(src);
        }
        let (nx, nw) = (self.needs_grad(), weight.needs_grad());
        let has_bias = bias.is_some();
        let parents: Vec<Var> = [Some(self), Some(weight), bias]
            .into_iter()
            .flatten()
            .collect();
        self.tape.op(
            &parents,
            out,
            Box::new(move |g, p, _| {
                let gb = has_bias.then(|| {
                    let mut gb = Tensor::zeros(&[o]);
                    for (i, ch) in g.data.chunks_exact(oh * ow).enumerate() {
                        gb.data[i % o] += vectorize(|| vmath::sum_slice(ch));
                    }
                    gb
                });
                let ga = std::sync::Arc::new(Scratch(g.data));
                let (xa, wa) = (std::sync::Arc::clone(&xa), std::sync::Arc::clone(&wa));
                let jobs: Vec<(usize, Vec<f32>)> = (0..n)
                    .step_by(GROUP)
                    .map(|b0| {
                        let len = if nx { GROUP.min(n - b0) * per } else { 0 };
                        (b0, scratch::zeroed(len))
                    })
                    .collect();
                let parts = dsml_core::parallel::pool_map(jobs, move |(b0, mut gx)| {
                    let l = oh * ow;
                    let mut cols = Scratch(scratch::take(ckk * l));
                    let mut dw = vec![0.0f32; if nw { o * ckk } else { 0 }];
                    for b in b0..(b0 + GROUP).min(n) {
                        let gb = View::rows(&ga[b * per_out..(b + 1) * per_out], l);
                        if nw {
                            geom.im2col(&xa[b * per..(b + 1) * per], &mut cols);
                            let ct = View::transposed(&cols, l);
                            sgemm_view(gb, ct, &mut dw, ckk, (o, l, ckk));
                        }
                        if nx {
                            cols.fill(0.0);
                            sgemm_view(View::transposed(&wa, ckk), gb, &mut cols, l, (ckk, o, l));
                            geom.col2im(&cols, &mut gx[(b - b0) * per..(b - b0 + 1) * per]);
                        }
                    }
                    (gx, dw)
                });
                let mut gx = nx.then(|| Tensor {
                    shape: p[0].shape.clone(),
                    data: scratch::take(n * per),
                });
                let mut gw = nw.then(|| Tensor::zeros(&p[1].shape));
                for (i, (part, dw)) in parts.into_iter().enumerate() {
                    if let Some(gx) = &mut gx {
                        let at = i * GROUP * per;
                        gx.data[at..at + part.len()].copy_from_slice(&part);
                        scratch::give(part);
                    }
                    if let Some(gw) = &mut gw {
                        add_into(&mut gw.data, &dw);
                    }
                }
                let mut all = vec![gx, gw];
                if has_bias {
                    all.push(gb);
                }
                all
            }),
        )
    }
    /// 2-D max pooling with square kernel `k` and stride `s` on `[N, C, H, W]`.
    pub fn max_pool2d(self, k: usize, s: usize) -> Var<'t> {
        let xs = self.shape();
        let (n, c, h, w) = (xs[0], xs[1], xs[2], xs[3]);
        let (oh, ow) = ((h - k) / s + 1, (w - k) / s + 1);
        let mut arg = vec![0usize; n * c * oh * ow];
        let out = self.val(|x| {
            let mut out = Tensor {
                shape: vec![n, c, oh, ow],
                data: scratch::take(n * c * oh * ow),
            };
            for nc in 0..n * c {
                for i in 0..oh {
                    let row = nc * h * w + i * s * w;
                    let at = (nc * oh + i) * ow;
                    let outs = out.data[at..at + ow].iter_mut().zip(&mut arg[at..at + ow]);
                    if k == 2 {
                        // no branches: which of the four is largest is unpredictable
                        let (r0, r1) = (&x.data[row..row + w], &x.data[row + w..row + 2 * w]);
                        for (j, (o, a)) in outs.enumerate() {
                            let j = j * s;
                            let (p, q) = (r0[j], r0[j + 1]);
                            let (top, ti) = if q > p { (q, j + 1) } else { (p, j) };
                            let (p, q) = (r1[j], r1[j + 1]);
                            let (low, li) = if q > p { (q, j + 1) } else { (p, j) };
                            let (v, i) = if low > top { (low, li + w) } else { (top, ti) };
                            (*o, *a) = (v, row + i);
                        }
                        continue;
                    }
                    for (j, (o, a)) in outs.enumerate() {
                        let mut best = (0, f32::NEG_INFINITY);
                        for di in 0..k {
                            let from = row + di * w + j * s;
                            for (dj, v) in x.data[from..from + k].iter().enumerate() {
                                if *v > best.1 {
                                    best = (from + dj, *v);
                                }
                            }
                        }
                        (*a, *o) = best;
                    }
                }
            }
            out
        });
        self.tape.op(
            &[self],
            out,
            Box::new(move |g, p, _| {
                let mut gx = Tensor::zeros(&p[0].shape);
                for (o, &i) in arg.iter().enumerate() {
                    gx.data[i] += g.data[o];
                }
                recycle(g);
                one(gx)
            }),
        )
    }
    /// Average over spatial dims: `[N, C, H, W]` → `[N, C]`.
    pub fn global_avg_pool2d(self) -> Var<'t> {
        let s = self.shape();
        self.reshape(&[s[0], s[1], s[2] * s[3]]).mean_axis(2, false)
    }
}

#[derive(Clone, Copy)]
struct ConvGeom {
    c: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    padding: usize,
    oh: usize,
    ow: usize,
}
impl ConvGeom {
    /// Output columns `j0..j1` whose input column `j * stride + kj - padding` exists, and that
    /// input column for `j0`.
    fn span(&self, kj: usize) -> (usize, usize, usize) {
        let j0 = self.padding.saturating_sub(kj).div_ceil(self.stride);
        let end = (self.w + self.padding).saturating_sub(kj);
        let j1 = end.div_ceil(self.stride).min(self.ow);
        (
            j0,
            j1.max(j0),
            j0 * self.stride + kj - self.padding.min(j0 * self.stride + kj),
        )
    }
    fn im2col(&self, x: &[f32], out: &mut [f32]) {
        let cols = self.oh * self.ow;
        out.fill(0.0);
        for ci in 0..self.c {
            for ki in 0..self.kh {
                for kj in 0..self.kw {
                    let r = (ci * self.kh + ki) * self.kw + kj;
                    let (j0, j1, x0) = self.span(kj);
                    for i in 0..self.oh {
                        let y = (i * self.stride + ki).wrapping_sub(self.padding);
                        if y >= self.h || j0 == j1 {
                            continue;
                        }
                        let dst = &mut out[r * cols + i * self.ow..][j0..j1];
                        let src = &x[(ci * self.h + y) * self.w..][x0..self.w];
                        if self.stride == 1 {
                            dst.copy_from_slice(&src[..j1 - j0]);
                        } else {
                            let src = src.iter().step_by(self.stride);
                            dst.iter_mut().zip(src).for_each(|(o, v)| *o = *v);
                        }
                    }
                }
            }
        }
    }
    fn col2im(&self, cols_data: &[f32], gx: &mut [f32]) {
        let cols = self.oh * self.ow;
        for ci in 0..self.c {
            for ki in 0..self.kh {
                for kj in 0..self.kw {
                    let r = (ci * self.kh + ki) * self.kw + kj;
                    let (j0, j1, x0) = self.span(kj);
                    for i in 0..self.oh {
                        let y = (i * self.stride + ki).wrapping_sub(self.padding);
                        if y >= self.h || j0 == j1 {
                            continue;
                        }
                        let src = &cols_data[r * cols + i * self.ow..][j0..j1];
                        let dst = &mut gx[(ci * self.h + y) * self.w..][x0..self.w];
                        if self.stride == 1 {
                            add_into(&mut dst[..j1 - j0], src);
                        } else {
                            let dst = dst.iter_mut().step_by(self.stride);
                            dst.zip(src).for_each(|(o, v)| *o += v);
                        }
                    }
                }
            }
        }
    }
}

/// Gradient of `w` in `x · w`, where `g` is the gradient of the product.
pub(crate) fn weight_grad(x: &Tensor, g: &Tensor, w: &Tensor) -> Tensor {
    if w.ndim() == 2 {
        // one weight for all batches: a single product instead of one per batch and a sum
        let (k, n) = (w.shape[0], w.shape[1]);
        let rows = g.data.len().checked_div(n).unwrap_or(0);
        if rows * k == x.data.len() {
            let mut data = scratch::zeroed(k * n);
            let (xt, gv) = (View::transposed(&x.data, k), View::rows(&g.data, n));
            sgemm_view(xt, gv, &mut data, n, (k, rows, n));
            return Tensor {
                shape: w.shape.clone(),
                data,
            };
        }
    }
    reduce_batch(x.matmul_t(g, true, false).expect("mm"), &w.shape)
}

/// Sum leading batch dims of a matmul gradient down to the operand's shape.
fn reduce_batch(g: Tensor, shape: &[usize]) -> Tensor {
    if g.shape == shape {
        return g;
    }
    let tail: usize = shape.iter().product();
    let lead = g.numel() / tail;
    // operand had fewer (or size-1) batch dims: sum over the broadcast copies
    if lead >= 1 && shape.len() <= g.shape.len() {
        return g.reduce_to(shape);
    }
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Finite-difference check of d(sum(f(x)·w))/dx for random w.
    fn check(shape: &[usize], f: impl for<'a> Fn(Var<'a>) -> Var<'a>) {
        let mut rng = Rng::new(7);
        let x0 = Tensor::randn(shape, 1.0, &mut rng).map(|v| v + 0.1 * v.signum());
        let tape = Tape::new();
        let x = tape.leaf(x0.clone());
        let y = f(x);
        let w = Tensor::randn(&y.shape(), 1.0, &mut rng);
        let loss = y.mul(tape.constant(w.clone())).sum();
        let g = tape.backward(loss).get(x).unwrap().clone();
        let eps = 1e-2f32;
        for i in 0..x0.numel() {
            let eval = |d: f32| {
                let t = Tape::new();
                let mut xp = x0.clone();
                xp.data[i] += d;
                let y = f(t.leaf(xp));
                y.mul(t.constant(w.clone())).sum().item()
            };
            let num = (eval(eps) - eval(-eps)) / (2.0 * eps);
            assert!(
                (num - g.data[i]).abs() < 2e-2 * (1.0 + num.abs()),
                "i={i} num={num} ana={}",
                g.data[i]
            );
        }
    }
    #[test]
    fn spmm_matches_dense_and_gradient() {
        let dense = [0.5, 0.0, 2.0, 0.0, 0.0, -1.0, 0.0, 0.0, 3.0, 0.25, 0.0, 1.5];
        let a = std::sync::Arc::new(CsrF32::from_dense(3, 4, &dense));
        assert_eq!(a.values.len(), 6);
        let x = Tensor::randn(&[4, 2], 1.0, &mut Rng::new(1));
        let want = Tensor::new(&[3, 4], dense.to_vec())
            .unwrap()
            .matmul(&x)
            .unwrap();
        let tape = Tape::new();
        let got = tape.leaf(x).spmm(&a).value();
        assert!(got
            .data
            .iter()
            .zip(&want.data)
            .all(|(p, q)| (p - q).abs() < 1e-6));
        check(&[4, 2], |v| v.spmm(&a));
    }
    #[test]
    fn gradients_match_finite_differences() {
        check(&[2, 3], |x| x.exp());
        check(&[2, 3], |x| x.tanh().sigmoid());
        check(&[2, 3], |x| x.gelu());
        check(&[2, 3], |x| x.silu());
        check(&[2, 3], |x| x.abs().add_scalar(1.0).log());
        check(&[2, 3], |x| x.softmax());
        check(&[2, 3], |x| x.log_softmax());
        check(&[2, 3], |x| x.layer_norm(1e-5));
        check(&[2, 3], |x| x.rms_norm(1e-5));
        check(&[2, 3], |x| x.sum_axis(0, false));
        check(&[2, 3], |x| x.mean_axis(1, true).mul(x));
        check(&[2, 3], |x| x.t().matmul(x));
        check(&[2, 2, 3], |x| x.matmul(x.t()));
        check(&[2, 3], |x| x.div(x.abs().add_scalar(1.0)));
        check(&[2, 3], |x| x.narrow(1, 1, 2).pow_scalar(2.0));
        check(&[2, 3], |x| Var::cat(&[x, x.mul_scalar(2.0)], 0));
        check(&[2, 3], |x| x.permute(&[1, 0]).reshape(&[6]));
        check(&[1, 2, 5, 5], |x| {
            let w = x
                .tape()
                .constant(Tensor::randn(&[3, 2, 3, 3], 0.5, &mut Rng::new(1)));
            x.conv2d(w, 1, 1)
        });
        check(&[1, 1, 4, 4], |x| x.max_pool2d(2, 2));
        check(&[3, 4], |x| x.embedding(&[0, 2, 2]));
    }
    #[test]
    fn losses() {
        let tape = Tape::new();
        let z = tape.leaf(Tensor::new(&[2, 3], vec![2.0, 0.0, 0.0, 0.0, 0.0, 3.0]).unwrap());
        let l = z.cross_entropy(&[0, 2], None);
        assert!(l.item() < 0.2);
        let g = tape.backward(l);
        let gz = g.get(z).unwrap();
        assert!(gz.data[0] < 0.0 && gz.data[1] > 0.0);
        let t2 = Tape::new();
        let w = t2.leaf(Tensor::new(&[1, 1, 3, 3], vec![0.0; 9]).unwrap());
        let x = t2.constant(Tensor::ones(&[1, 1, 3, 3]));
        let y = x.conv2d(w, 1, 0);
        assert_eq!(y.shape(), vec![1, 1, 1, 1]);
        let b = t2.leaf(Tensor::new(&[2], vec![0.0, 10.0]).unwrap());
        let lb = b.bce_with_logits(&Tensor::new(&[2], vec![1.0, 1.0]).unwrap());
        assert!((lb.item() - (2f32.ln() / 2.0)).abs() < 1e-3);
    }
}
