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

use crate::tensor::{broadcast_shape, Tensor};
use dsml_core::Rng;
use std::cell::RefCell;

type GradFn = Box<dyn Fn(&Tensor, &[&Tensor], &Tensor) -> Vec<Tensor>>;

struct Node {
    value: Tensor,
    parents: Vec<usize>,
    grad_fn: Option<GradFn>,
}

/// Records operations for differentiation.
#[derive(Default)]
pub struct Tape {
    nodes: RefCell<Vec<Node>>,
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
    fn push(&self, value: Tensor, parents: Vec<usize>, grad_fn: Option<GradFn>) -> Var<'_> {
        let mut n = self.nodes.borrow_mut();
        n.push(Node {
            value,
            parents,
            grad_fn,
        });
        Var {
            id: n.len() - 1,
            tape: self,
        }
    }
    /// A leaf (input or parameter). Gradients are available for every leaf.
    pub fn leaf(&self, t: Tensor) -> Var<'_> {
        self.push(t, vec![], None)
    }
    /// A constant: like a leaf, but conventionally never optimised.
    pub fn constant(&self, t: Tensor) -> Var<'_> {
        self.leaf(t)
    }
    pub fn value(&self, v: Var) -> Tensor {
        self.nodes.borrow()[v.id].value.clone()
    }
    fn op<'t>(&'t self, parents: &[Var<'t>], value: Tensor, f: GradFn) -> Var<'t> {
        self.push(value, parents.iter().map(|p| p.id).collect(), Some(f))
    }
    /// Reverse pass from a scalar (or any tensor, seeded with ones).
    pub fn backward(&self, root: Var) -> Grads {
        let nodes = self.nodes.borrow();
        let mut grads: Vec<Option<Tensor>> = (0..nodes.len()).map(|_| None).collect();
        grads[root.id] = Some(Tensor::ones(&nodes[root.id].value.shape));
        for id in (0..=root.id).rev() {
            let g = match grads[id].take() {
                Some(g) => g,
                None => continue,
            };
            let node = &nodes[id];
            if let Some(f) = &node.grad_fn {
                let pv: Vec<&Tensor> = node.parents.iter().map(|&p| &nodes[p].value).collect();
                let pg = f(&g, &pv, &node.value);
                for (p, gp) in node.parents.iter().zip(pg) {
                    match &mut grads[*p] {
                        Some(acc) => acc.data.iter_mut().zip(&gp.data).for_each(|(a, b)| *a += b),
                        slot @ None => *slot = Some(gp),
                    }
                }
            }
            grads[id] = Some(g);
        }
        Grads { grads }
    }
}

fn unary<'t>(x: Var<'t>, value: Tensor, d: impl Fn(f32, f32) -> f32 + 'static) -> Var<'t> {
    // d(input, output) = local derivative
    x.tape.op(
        &[x],
        value,
        Box::new(move |g, p, out| {
            vec![Tensor {
                shape: g.shape.clone(),
                data: g
                    .data
                    .iter()
                    .zip(&p[0].data)
                    .zip(&out.data)
                    .map(|((g, i), o)| g * d(*i, *o))
                    .collect(),
            }]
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
                vec![gx]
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
    pub fn item(&self) -> f32 {
        self.tape.nodes.borrow()[self.id].value.data[0]
    }
    fn val<R>(&self, f: impl FnOnce(&Tensor) -> R) -> R {
        f(&self.tape.nodes.borrow()[self.id].value)
    }
    /// Stop gradients.
    pub fn detach(&self) -> Var<'t> {
        self.tape.leaf(self.value())
    }

    // ------------------------------------------------ elementwise binary (broadcast)
    pub fn add(self, o: Var<'t>) -> Var<'t> {
        let v = self
            .val(|a| o.val(|b| a.add(b)))
            .expect("add: shapes must broadcast");
        self.tape.op(
            &[self, o],
            v,
            Box::new(|g, p, _| vec![g.reduce_to(&p[0].shape), g.reduce_to(&p[1].shape)]),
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
                vec![
                    g.reduce_to(&p[0].shape),
                    g.scale(-1.0).reduce_to(&p[1].shape),
                ]
            }),
        )
    }
    pub fn mul(self, o: Var<'t>) -> Var<'t> {
        let v = self
            .val(|a| o.val(|b| a.mul(b)))
            .expect("mul: shapes must broadcast");
        self.tape.op(
            &[self, o],
            v,
            Box::new(|g, p, _| {
                let ga = g.mul(p[1]).expect("bcast").reduce_to(&p[0].shape);
                let gb = g.mul(p[0]).expect("bcast").reduce_to(&p[1].shape);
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
                vec![ga, gb]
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
        let v = self.val(|a| a.map(f32::exp));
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
        let v = self.val(|a| a.map(|x| 1.0 / (1.0 + (-x).exp())));
        unary(self, v, |_, o| o * (1.0 - o))
    }
    pub fn tanh(self) -> Var<'t> {
        let v = self.val(|a| a.map(f32::tanh));
        unary(self, v, |_, o| 1.0 - o * o)
    }
    /// GELU (tanh approximation, as in GPT-2 / BERT).
    pub fn gelu(self) -> Var<'t> {
        const C: f32 = 0.797_884_6; // sqrt(2/pi)
        let f = |x: f32| 0.5 * x * (1.0 + (C * (x + 0.044715 * x * x * x)).tanh());
        let v = self.val(|a| a.map(f));
        unary(self, v, |x, _| {
            let u = C * (x + 0.044715 * x * x * x);
            let t = u.tanh();
            0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * C * (1.0 + 3.0 * 0.044715 * x * x)
        })
    }
    /// SiLU / swish: x·σ(x).
    pub fn silu(self) -> Var<'t> {
        let v = self.val(|a| a.map(|x| x / (1.0 + (-x).exp())));
        unary(self, v, |x, _| {
            let s = 1.0 / (1.0 + (-x).exp());
            s * (1.0 + x * (1.0 - s))
        })
    }
    // ------------------------------------------------ reductions
    pub fn sum(self) -> Var<'t> {
        let v = Tensor::scalar(self.val(|a| a.sum()));
        self.tape.op(
            &[self],
            v,
            Box::new(|g, p, _| vec![Tensor::full(&p[0].shape, g.data[0])]),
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
                vec![gx]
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
            .val(|a| a.reshape(shape))
            .expect("reshape: element count must match");
        self.tape.op(
            &[self],
            v,
            Box::new(|g, p, _| {
                vec![Tensor {
                    shape: p[0].shape.clone(),
                    data: g.data.clone(),
                }]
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
            Box::new(move |g, _, _| vec![g.permute(&inv).expect("permute")]),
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
        let v = self.val(|a| o.val(|b| a.matmul(b))).expect("matmul shapes");
        self.tape.op(
            &[self, o],
            v,
            Box::new(|g, p, _| {
                let ga = g.matmul(&p[1].t().expect("t")).expect("mm");
                let gb = p[0].t().expect("t").matmul(g).expect("mm");
                vec![reduce_batch(ga, &p[0].shape), reduce_batch(gb, &p[1].shape)]
            }),
        )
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
                vec![out]
            }),
        )
    }
    /// Concatenate several vars along `axis`.
    pub fn cat(vars: &[Var<'t>], axis: usize) -> Var<'t> {
        let tape = vars[0].tape;
        let vals: Vec<Tensor> = vars.iter().map(|v| v.value()).collect();
        let refs: Vec<&Tensor> = vals.iter().collect();
        let v = Tensor::cat(&refs, axis).expect("cat");
        let sizes: Vec<usize> = vals.iter().map(|t| t.shape[axis]).collect();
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
                        r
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
            Box::new(|g, _, out| {
                let d = *out.shape.last().expect("dim");
                let mut gi = Tensor::zeros(&out.shape);
                for ((gr, sr), o) in g
                    .data
                    .chunks(d)
                    .zip(out.data.chunks(d))
                    .zip(gi.data.chunks_mut(d))
                {
                    let dot: f32 = gr.iter().zip(sr).map(|(a, b)| a * b).sum();
                    for k in 0..d {
                        o[k] = sr[k] * (gr[k] - dot);
                    }
                }
                vec![gi]
            }),
        )
    }
    /// Log-softmax over the last axis.
    pub fn log_softmax(self) -> Var<'t> {
        let v = self.val(|a| {
            let d = *a.shape.last().expect("dim");
            let mut out = a.clone();
            for r in out.data.chunks_mut(d) {
                let mx = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lse = mx + r.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
                r.iter_mut().for_each(|v| *v -= lse);
            }
            out
        });
        self.tape.op(
            &[self],
            v,
            Box::new(|g, _, out| {
                let d = *out.shape.last().expect("dim");
                let mut gi = Tensor::zeros(&out.shape);
                for ((gr, lr), o) in g
                    .data
                    .chunks(d)
                    .zip(out.data.chunks(d))
                    .zip(gi.data.chunks_mut(d))
                {
                    let s: f32 = gr.iter().sum();
                    for k in 0..d {
                        o[k] = gr[k] - lr[k].exp() * s;
                    }
                }
                vec![gi]
            }),
        )
    }
    /// Mean cross-entropy of logits `[n, c]` against class indices; `ignore` skips a label (e.g. padding).
    pub fn cross_entropy(self, targets: &[usize], ignore: Option<usize>) -> Var<'t> {
        let ls = self.log_softmax();
        let shape = ls.shape();
        let c = *shape.last().expect("dim");
        let n = targets.len();
        let valid: Vec<bool> = targets.iter().map(|t| Some(*t) != ignore).collect();
        let cnt = valid.iter().filter(|v| **v).count().max(1) as f32;
        let tg = targets.to_vec();
        let loss = ls.val(|l| {
            -(0..n)
                .filter(|&i| valid[i])
                .map(|i| l.data[i * c + tg[i]])
                .sum::<f32>()
                / cnt
        });
        self.tape.op(
            &[ls],
            Tensor::scalar(loss),
            Box::new(move |g, p, _| {
                let mut gi = Tensor::zeros(&p[0].shape);
                for i in 0..n {
                    if valid[i] {
                        gi.data[i * c + tg[i]] = -g.data[0] / cnt;
                    }
                }
                vec![gi]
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
                vec![Tensor {
                    shape: p[0].shape.clone(),
                    data: p[0]
                        .data
                        .iter()
                        .zip(&tgt.data)
                        .map(|(z, y)| g.data[0] * (1.0 / (1.0 + (-z).exp()) - y) / n)
                        .collect(),
                }]
            }),
        )
    }
    /// Gather rows of a `[V, D]` weight: output `[ids.len(), D]` (embedding lookup).
    pub fn embedding(self, ids: &[usize]) -> Var<'t> {
        let (v, d) = self.val(|w| (w.shape[0], w.shape[1]));
        assert!(ids.iter().all(|&i| i < v), "embedding id out of range");
        let ids = ids.to_vec();
        let out = self.val(|w| Tensor {
            shape: vec![ids.len(), d],
            data: ids
                .iter()
                .flat_map(|&i| w.data[i * d..(i + 1) * d].to_vec())
                .collect(),
        });
        self.tape.op(
            &[self],
            out,
            Box::new(move |g, p, _| {
                let mut gw = Tensor::zeros(&p[0].shape);
                for (r, &i) in ids.iter().enumerate() {
                    for k in 0..d {
                        gw.data[i * d + k] += g.data[r * d + k];
                    }
                }
                vec![gw]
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
    /// Layer normalisation over the last axis (no affine; compose with mul/add for γ, β).
    pub fn layer_norm(self, eps: f32) -> Var<'t> {
        let n = self.shape().len();
        let mu = self.mean_axis(n - 1, true);
        let xc = self.sub(mu);
        let var = xc.mul(xc).mean_axis(n - 1, true);
        xc.div(var.add_scalar(eps).sqrt())
    }
    /// RMS normalisation over the last axis (LLaMA-style).
    pub fn rms_norm(self, eps: f32) -> Var<'t> {
        let n = self.shape().len();
        let ms = self.mul(self).mean_axis(n - 1, true);
        self.div(ms.add_scalar(eps).sqrt())
    }
    /// 2-D convolution: input `[N, C, H, W]`, weight `[O, C, KH, KW]` → `[N, O, OH, OW]`.
    pub fn conv2d(self, weight: Var<'t>, stride: usize, padding: usize) -> Var<'t> {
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
        let out = self.val(|x| {
            weight.val(|wt| {
                let mut out = Tensor::zeros(&[n, o, oh, ow]);
                let wm = Tensor {
                    shape: vec![o, c * kh * kw],
                    data: wt.data.clone(),
                };
                // samples are independent and each product is small: groups of samples run
                // on the process-wide pool (inputs shared through Arc, outputs returned)
                let per = c * h * w;
                let group = n
                    .div_ceil(dsml_core::parallel::default_threads().max(1))
                    .max(1);
                let (xa, wa) = (std::sync::Arc::new(x.data.clone()), std::sync::Arc::new(wm));
                let starts: Vec<usize> = (0..n).step_by(group).collect();
                let parts = dsml_core::parallel::pool_map(starts, move |b0| {
                    let mut o_blk = Vec::with_capacity(group * o * oh * ow);
                    for b in b0..(b0 + group).min(n) {
                        let cols = geom.im2col(&xa[b * per..(b + 1) * per]);
                        o_blk.extend_from_slice(&wa.matmul(&cols).expect("mm").data);
                    }
                    o_blk
                });
                for (dst, src) in out.data.chunks_mut(group * o * oh * ow).zip(parts) {
                    dst.copy_from_slice(&src);
                }
                out
            })
        });
        self.tape.op(
            &[self, weight],
            out,
            Box::new(move |g, p, _| {
                let (x, wt) = (p[0], p[1]);
                let mut gx = Tensor::zeros(&x.shape);
                let mut gw = Tensor::zeros(&wt.shape);
                let wm = Tensor {
                    shape: vec![o, c * kh * kw],
                    data: wt.data.clone(),
                };
                let wmt = wm.t().expect("t");
                // per-sample gradients on the pool; the weight gradients are summed in sample
                // order afterwards, so the result does not depend on the thread count
                let per = c * h * w;
                let group = n
                    .div_ceil(dsml_core::parallel::default_threads().max(1))
                    .max(1);
                let (xa, ga, wa) = (
                    std::sync::Arc::new(x.data.clone()),
                    std::sync::Arc::new(g.data.clone()),
                    std::sync::Arc::new(wmt),
                );
                let starts: Vec<usize> = (0..n).step_by(group).collect();
                let parts = dsml_core::parallel::pool_map(starts, move |b0| {
                    let b1 = (b0 + group).min(n);
                    let mut gx_blk = vec![0.0f32; (b1 - b0) * per];
                    let mut dws = Vec::with_capacity(b1 - b0);
                    for (b, gxs) in (b0..b1).zip(gx_blk.chunks_mut(per)) {
                        let cols = geom.im2col(&xa[b * per..(b + 1) * per]);
                        let gb = Tensor {
                            shape: vec![o, oh * ow],
                            data: ga[b * o * oh * ow..(b + 1) * o * oh * ow].to_vec(),
                        };
                        dws.push(gb.matmul(&cols.t().expect("t")).expect("mm").data);
                        geom.col2im(&wa.matmul(&gb).expect("mm").data, gxs);
                    }
                    (gx_blk, dws)
                });
                for ((gx_blk, dws), dst) in parts.into_iter().zip(gx.data.chunks_mut(group * per)) {
                    dst.copy_from_slice(&gx_blk);
                    for dw in &dws {
                        gw.data.iter_mut().zip(dw).for_each(|(a, b)| *a += b);
                    }
                }
                vec![gx, gw]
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
            let mut out = Tensor::zeros(&[n, c, oh, ow]);
            for nc in 0..n * c {
                for i in 0..oh {
                    for j in 0..ow {
                        let mut best = (0, f32::NEG_INFINITY);
                        for di in 0..k {
                            for dj in 0..k {
                                let idx = nc * h * w + (i * s + di) * w + j * s + dj;
                                if x.data[idx] > best.1 {
                                    best = (idx, x.data[idx]);
                                }
                            }
                        }
                        let o = nc * oh * ow + i * ow + j;
                        out.data[o] = best.1;
                        arg[o] = best.0;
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
                vec![gx]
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
    fn im2col(&self, x: &[f32]) -> Tensor {
        let rows = self.c * self.kh * self.kw;
        let cols = self.oh * self.ow;
        let mut out = vec![0.0; rows * cols];
        for ci in 0..self.c {
            for ki in 0..self.kh {
                for kj in 0..self.kw {
                    let r = (ci * self.kh + ki) * self.kw + kj;
                    for i in 0..self.oh {
                        let y = (i * self.stride + ki) as isize - self.padding as isize;
                        if y < 0 || y >= self.h as isize {
                            continue;
                        }
                        for j in 0..self.ow {
                            let xx = (j * self.stride + kj) as isize - self.padding as isize;
                            if xx >= 0 && xx < self.w as isize {
                                out[r * cols + i * self.ow + j] =
                                    x[ci * self.h * self.w + y as usize * self.w + xx as usize];
                            }
                        }
                    }
                }
            }
        }
        Tensor {
            shape: vec![rows, cols],
            data: out,
        }
    }
    fn col2im(&self, cols_data: &[f32], gx: &mut [f32]) {
        let cols = self.oh * self.ow;
        for ci in 0..self.c {
            for ki in 0..self.kh {
                for kj in 0..self.kw {
                    let r = (ci * self.kh + ki) * self.kw + kj;
                    for i in 0..self.oh {
                        let y = (i * self.stride + ki) as isize - self.padding as isize;
                        if y < 0 || y >= self.h as isize {
                            continue;
                        }
                        for j in 0..self.ow {
                            let xx = (j * self.stride + kj) as isize - self.padding as isize;
                            if xx >= 0 && xx < self.w as isize {
                                gx[ci * self.h * self.w + y as usize * self.w + xx as usize] +=
                                    cols_data[r * cols + i * self.ow + j];
                            }
                        }
                    }
                }
            }
        }
    }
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
