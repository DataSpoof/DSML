//! Elementwise operator fusion.
//!
//! An [`Expr`] describes a computation over input tensors. Evaluating it naively
//! materialises an intermediate tensor per node; [`compile`] lowers the tree to a
//! single register program executed once per element ("kernel fusion"), removing
//! intermediates and memory traffic. Common sub-expressions are de-duplicated.

use dsml_core::{DsmlError, Result};
use dsml_tensor::Tensor;
use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq, dsml_derive::State)]
pub enum Expr {
    Input(usize),
    Const(f32),
    Add(Box<Expr>, Box<Expr>),
    Sub(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Div(Box<Expr>, Box<Expr>),
    Max(Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    Exp(Box<Expr>),
    Log(Box<Expr>),
    Tanh(Box<Expr>),
    Sigmoid(Box<Expr>),
    Relu(Box<Expr>),
}
use Expr::*;

pub fn input(i: usize) -> Expr {
    Input(i)
}
pub fn c(v: f32) -> Expr {
    Const(v)
}
impl std::ops::Add for Expr {
    type Output = Expr;
    fn add(self, o: Expr) -> Expr {
        Add(Box::new(self), Box::new(o))
    }
}
impl std::ops::Sub for Expr {
    type Output = Expr;
    fn sub(self, o: Expr) -> Expr {
        Sub(Box::new(self), Box::new(o))
    }
}
impl std::ops::Mul for Expr {
    type Output = Expr;
    fn mul(self, o: Expr) -> Expr {
        Mul(Box::new(self), Box::new(o))
    }
}
impl std::ops::Div for Expr {
    type Output = Expr;
    fn div(self, o: Expr) -> Expr {
        Div(Box::new(self), Box::new(o))
    }
}
impl Expr {
    pub fn exp(self) -> Expr {
        Exp(Box::new(self))
    }
    pub fn log(self) -> Expr {
        Log(Box::new(self))
    }
    pub fn tanh(self) -> Expr {
        Tanh(Box::new(self))
    }
    pub fn sigmoid(self) -> Expr {
        Sigmoid(Box::new(self))
    }
    pub fn relu(self) -> Expr {
        Relu(Box::new(self))
    }
    pub fn max(self, o: Expr) -> Expr {
        Max(Box::new(self), Box::new(o))
    }
    /// Unfused reference: one full tensor per node.
    pub fn eval_naive(&self, inputs: &[&Tensor]) -> Result<Tensor> {
        let un =
            |e: &Expr, f: fn(f32) -> f32| -> Result<Tensor> { Ok(e.eval_naive(inputs)?.map(f)) };
        let bin = |a: &Expr, b: &Expr, f: fn(f32, f32) -> f32| -> Result<Tensor> {
            a.eval_naive(inputs)?.zip(&b.eval_naive(inputs)?, f)
        };
        match self {
            Input(i) => inputs
                .get(*i)
                .map(|t| (*t).clone())
                .ok_or_else(|| DsmlError::invalid(format!("missing input {i}"))),
            Const(v) => Ok(Tensor::scalar(*v)),
            Add(a, b) => bin(a, b, |x, y| x + y),
            Sub(a, b) => bin(a, b, |x, y| x - y),
            Mul(a, b) => bin(a, b, |x, y| x * y),
            Div(a, b) => bin(a, b, |x, y| x / y),
            Max(a, b) => bin(a, b, f32::max),
            Neg(a) => un(a, |x| -x),
            Exp(a) => un(a, f32::exp),
            Log(a) => un(a, f32::ln),
            Tanh(a) => un(a, f32::tanh),
            Sigmoid(a) => un(a, |x| 1.0 / (1.0 + (-x).exp())),
            Relu(a) => un(a, |x| x.max(0.0)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, dsml_derive::State)]
enum Op {
    Load(usize),
    Const(f32),
    Bin(u8, usize, usize),
    Un(u8, usize),
}

/// A fused elementwise kernel.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Kernel {
    ops: Vec<Op>,
    pub n_inputs: usize,
}

/// Lower an expression to a fused register program (with CSE).
pub fn compile(e: &Expr) -> Kernel {
    fn go(
        e: &Expr,
        ops: &mut Vec<Op>,
        memo: &mut HashMap<String, usize>,
        n_in: &mut usize,
    ) -> usize {
        let key = format!("{e:?}");
        if let Some(&r) = memo.get(&key) {
            return r;
        }
        let op = match e {
            Input(i) => {
                *n_in = (*n_in).max(i + 1);
                Op::Load(*i)
            }
            Const(v) => Op::Const(*v),
            Add(a, b) | Sub(a, b) | Mul(a, b) | Div(a, b) | Max(a, b) => {
                let code = match e {
                    Add(..) => 0,
                    Sub(..) => 1,
                    Mul(..) => 2,
                    Div(..) => 3,
                    _ => 4,
                };
                let (x, y) = (go(a, ops, memo, n_in), go(b, ops, memo, n_in));
                Op::Bin(code, x, y)
            }
            Neg(a) | Exp(a) | Log(a) | Tanh(a) | Sigmoid(a) | Relu(a) => {
                let code = match e {
                    Neg(_) => 0,
                    Exp(_) => 1,
                    Log(_) => 2,
                    Tanh(_) => 3,
                    Sigmoid(_) => 4,
                    _ => 5,
                };
                Op::Un(code, go(a, ops, memo, n_in))
            }
        };
        ops.push(op);
        memo.insert(key, ops.len() - 1);
        ops.len() - 1
    }
    let mut ops = vec![];
    let mut n = 0;
    go(e, &mut ops, &mut HashMap::new(), &mut n);
    Kernel { ops, n_inputs: n }
}

impl Kernel {
    pub fn n_ops(&self) -> usize {
        self.ops.len()
    }
    /// Run over same-shaped inputs (scalars broadcast) in one pass.
    pub fn run(&self, inputs: &[&Tensor]) -> Result<Tensor> {
        let shape = inputs
            .iter()
            .find(|t| t.numel() > 1)
            .map(|t| t.shape.clone())
            .unwrap_or_default();
        let n = dsml_tensor::tensor::numel(&shape);
        for t in inputs {
            if t.numel() != 1 && t.shape != shape {
                return Err(DsmlError::invalid(
                    "fused kernel inputs must share a shape (or be scalars)",
                ));
            }
        }
        if inputs.len() < self.n_inputs {
            return Err(DsmlError::invalid("too few inputs for kernel"));
        }
        // Evaluate block by block: each op runs over BLOCK elements at a time, so the inner
        // loops are tight (and vectorisable) while the temporaries stay small and in cache.
        const BLOCK: usize = 256;
        let n_ops = self.ops.len();
        let mut regs = vec![0.0f32; n_ops * BLOCK];
        let mut out = Vec::with_capacity(n);
        let mut start = 0;
        while start < n {
            let len = BLOCK.min(n - start);
            for (r, op) in self.ops.iter().enumerate() {
                let (before, rest) = regs.split_at_mut(r * BLOCK);
                let dst = &mut rest[..len];
                let reg = |k: usize| &before[k * BLOCK..k * BLOCK + len];
                match *op {
                    Op::Load(k) => {
                        let t = inputs[k];
                        if t.numel() == 1 {
                            dst.fill(t.data[0]);
                        } else {
                            dst.copy_from_slice(&t.data[start..start + len]);
                        }
                    }
                    Op::Const(v) => dst.fill(v),
                    Op::Bin(c, a, b) => {
                        let (x, y) = (reg(a), reg(b));
                        let it = dst.iter_mut().zip(x.iter().zip(y));
                        match c {
                            0 => it.for_each(|(d, (x, y))| *d = x + y),
                            1 => it.for_each(|(d, (x, y))| *d = x - y),
                            2 => it.for_each(|(d, (x, y))| *d = x * y),
                            3 => it.for_each(|(d, (x, y))| *d = x / y),
                            _ => it.for_each(|(d, (x, y))| *d = x.max(*y)),
                        }
                    }
                    Op::Un(c, a) => {
                        let it = dst.iter_mut().zip(reg(a));
                        match c {
                            0 => it.for_each(|(d, x)| *d = -x),
                            1 => it.for_each(|(d, x)| *d = x.exp()),
                            2 => it.for_each(|(d, x)| *d = x.ln()),
                            3 => it.for_each(|(d, x)| *d = x.tanh()),
                            4 => it.for_each(|(d, x)| *d = 1.0 / (1.0 + (-x).exp())),
                            _ => it.for_each(|(d, x)| *d = x.max(0.0)),
                        }
                    }
                }
            }
            let last = (n_ops - 1) * BLOCK;
            out.extend_from_slice(&regs[last..last + len]);
            start += len;
        }
        Tensor::new(&shape, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;
    #[test]
    fn fused_handles_partial_blocks_and_scalars() {
        let mut rng = Rng::new(1);
        let a = Tensor::randn(&[1000], 1.0, &mut rng); // 3 full blocks of 256 and a partial one
        let s = Tensor::scalar(0.5);
        let e = (input(0) * input(1)).sigmoid().max(input(0).relu()) - input(0).exp().log();
        let k = compile(&e);
        assert!(k
            .run(&[&a, &s])
            .unwrap()
            .approx_eq(&e.eval_naive(&[&a, &s]).unwrap(), 1e-5));
    }

    #[test]
    fn fused_equals_naive() {
        let mut rng = Rng::new(0);
        let a = Tensor::randn(&[4, 5], 1.0, &mut rng);
        let b = Tensor::randn(&[4, 5], 1.0, &mut rng);
        // GELU-ish + residual: 0.5*x*(1+tanh(0.79*(x + 0.044*x*x*x))) + b
        let x = input(0);
        let e = c(0.5)
            * x.clone()
            * (c(1.0)
                + (c(0.79) * (x.clone() + c(0.044) * x.clone() * x.clone() * x.clone())).tanh())
            + input(1);
        let k = compile(&e);
        assert!(k
            .run(&[&a, &b])
            .unwrap()
            .approx_eq(&e.eval_naive(&[&a, &b]).unwrap(), 1e-5));
        // CSE: x appears 5 times but is loaded once
        fn size(e: &Expr) -> usize {
            match e {
                Input(_) | Const(_) => 1,
                Add(a, b) | Sub(a, b) | Mul(a, b) | Div(a, b) | Max(a, b) => 1 + size(a) + size(b),
                Neg(a) | Exp(a) | Log(a) | Tanh(a) | Sigmoid(a) | Relu(a) => 1 + size(a),
            }
        }
        assert!(k.n_ops() < size(&e), "{} vs {}", k.n_ops(), size(&e));
        let s = compile(&(input(0).relu().max(c(0.1)) / (input(0).exp() + c(1.0)).log()));
        assert!(s.run(&[&a]).unwrap().all_finite());
    }
}
