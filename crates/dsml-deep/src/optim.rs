//! Optimisers and gradient utilities.

use crate::params::ParamStore;
use dsml_core::simd::vectorize;
use dsml_core::vmath::dot_f32;
use dsml_tensor::Tensor;

/// Updates parameters in place from per-parameter gradients.
pub trait Optimizer {
    fn step(&mut self, ps: &mut ParamStore, grads: &[Tensor]);
    fn lr(&self) -> f32;
    fn set_lr(&mut self, lr: f32);
}

/// Global-norm gradient clipping; returns the norm before clipping.
pub fn clip_grad_norm(grads: &mut [Tensor], max_norm: f32) -> f32 {
    let squares = |g: &Tensor| vectorize(|| dot_f32(&g.data, &g.data));
    let norm = grads.iter().map(squares).sum::<f32>().sqrt();
    if norm > max_norm && norm > 0.0 {
        let s = max_norm / norm;
        grads
            .iter_mut()
            .for_each(|g| vectorize(|| g.data.iter_mut().for_each(|v| *v *= s)));
    }
    norm
}

fn ensure(state: &mut Vec<Tensor>, ps: &ParamStore) {
    if state.len() != ps.len() {
        *state = ps.tensors.iter().map(|t| Tensor::zeros(&t.shape)).collect();
    }
}

/// SGD with momentum, Nesterov and (coupled) L2 weight decay.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Sgd {
    pub lr: f32,
    pub momentum: f32,
    pub nesterov: bool,
    pub weight_decay: f32,
    vel: Vec<Tensor>,
}
impl Sgd {
    pub fn new(lr: f32, momentum: f32) -> Self {
        Sgd {
            lr,
            momentum,
            nesterov: false,
            weight_decay: 0.0,
            vel: vec![],
        }
    }
}
impl Optimizer for Sgd {
    fn step(&mut self, ps: &mut ParamStore, grads: &[Tensor]) {
        ensure(&mut self.vel, ps);
        for (i, (p, g)) in ps.tensors.iter_mut().zip(grads).enumerate() {
            if ps.frozen[i] {
                continue;
            }
            let wd = if ps.no_decay[i] {
                0.0
            } else {
                self.weight_decay
            };
            for ((w, gv), v) in p
                .data
                .iter_mut()
                .zip(&g.data)
                .zip(self.vel[i].data.iter_mut())
            {
                let gr = gv + wd * *w;
                *v = self.momentum * *v + gr;
                let upd = if self.nesterov {
                    gr + self.momentum * *v
                } else {
                    *v
                };
                *w -= self.lr * upd;
            }
        }
    }
    fn lr(&self) -> f32 {
        self.lr
    }
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

/// Adam / AdamW (decoupled weight decay when `decoupled = true`).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Adam {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub decoupled: bool,
    pub amsgrad: bool,
    t: i32,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    vmax: Vec<Tensor>,
}
impl Adam {
    pub fn new(lr: f32) -> Self {
        Adam {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            decoupled: false,
            amsgrad: false,
            t: 0,
            m: vec![],
            v: vec![],
            vmax: vec![],
        }
    }
    /// AdamW (Loshchilov & Hutter 2019).
    pub fn adamw(lr: f32, weight_decay: f32) -> Self {
        Adam {
            weight_decay,
            decoupled: true,
            ..Adam::new(lr)
        }
    }
}
impl Optimizer for Adam {
    fn step(&mut self, ps: &mut ParamStore, grads: &[Tensor]) {
        ensure(&mut self.m, ps);
        ensure(&mut self.v, ps);
        if self.amsgrad {
            ensure(&mut self.vmax, ps);
        }
        self.t += 1;
        let (b1t, b2t) = (1.0 - self.beta1.powi(self.t), 1.0 - self.beta2.powi(self.t));
        for i in 0..ps.len() {
            if ps.frozen[i] {
                continue;
            }
            let wd = if ps.no_decay[i] {
                0.0
            } else {
                self.weight_decay
            };
            let (lr, b1, b2, eps) = (self.lr, self.beta1, self.beta2, self.eps);
            let (coupled, shrink) = if self.decoupled {
                (0.0, lr * wd)
            } else {
                (wd, 0.0)
            };
            let state = self.m[i].data.iter_mut().zip(&mut self.v[i].data);
            let weights = ps.tensors[i].data.iter_mut().zip(&grads[i].data);
            // new value of a weight from its moments; `cap` replaces the corrected second moment
            let step =
                |p: &mut f32, g: f32, m: &mut f32, v: &mut f32, cap: &mut dyn FnMut(f32) -> f32| {
                    let g = g + coupled * *p;
                    *m = b1 * *m + (1.0 - b1) * g;
                    *v = b2 * *v + (1.0 - b2) * g * g;
                    let vh = cap(*v / b2t);
                    *p -= shrink * *p;
                    *p -= lr * (*m / b1t) / (vh.sqrt() + eps);
                };
            if self.amsgrad {
                for (((p, g), (m, v)), vm) in weights.zip(state).zip(&mut self.vmax[i].data) {
                    step(p, *g, m, v, &mut |vh| {
                        *vm = vm.max(vh);
                        *vm
                    });
                }
            } else {
                vectorize(|| {
                    for ((p, g), (m, v)) in weights.zip(state) {
                        step(p, *g, m, v, &mut |vh| vh);
                    }
                });
            }
        }
    }
    fn lr(&self) -> f32 {
        self.lr
    }
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

/// RMSprop.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct RmsProp {
    pub lr: f32,
    pub alpha: f32,
    pub eps: f32,
    sq: Vec<Tensor>,
}
impl RmsProp {
    pub fn new(lr: f32) -> Self {
        RmsProp {
            lr,
            alpha: 0.99,
            eps: 1e-8,
            sq: vec![],
        }
    }
}
impl Optimizer for RmsProp {
    fn step(&mut self, ps: &mut ParamStore, grads: &[Tensor]) {
        ensure(&mut self.sq, ps);
        for i in 0..ps.len() {
            if ps.frozen[i] {
                continue;
            }
            for k in 0..ps.tensors[i].data.len() {
                let g = grads[i].data[k];
                let s = &mut self.sq[i].data[k];
                *s = self.alpha * *s + (1.0 - self.alpha) * g * g;
                ps.tensors[i].data[k] -= self.lr * g / (s.sqrt() + self.eps);
            }
        }
    }
    fn lr(&self) -> f32 {
        self.lr
    }
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}

/// Adagrad.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Adagrad {
    pub lr: f32,
    pub eps: f32,
    acc: Vec<Tensor>,
}
impl Adagrad {
    pub fn new(lr: f32) -> Self {
        Adagrad {
            lr,
            eps: 1e-10,
            acc: vec![],
        }
    }
}
impl Optimizer for Adagrad {
    fn step(&mut self, ps: &mut ParamStore, grads: &[Tensor]) {
        ensure(&mut self.acc, ps);
        for i in 0..ps.len() {
            if ps.frozen[i] {
                continue;
            }
            for k in 0..ps.tensors[i].data.len() {
                let g = grads[i].data[k];
                let a = &mut self.acc[i].data[k];
                *a += g * g;
                ps.tensors[i].data[k] -= self.lr * g / (a.sqrt() + self.eps);
            }
        }
    }
    fn lr(&self) -> f32 {
        self.lr
    }
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
}
