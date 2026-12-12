//! Layers. Each layer registers its parameters in a [`ParamStore`] at construction
//! and reads them from a [`Bound`] during the forward pass.

use crate::init;
use crate::params::{Bound, ParamId, ParamStore};
use dsml_core::Rng;
use dsml_tensor::{Tensor, Var};

/// y = x W + b, with W stored as `[in, out]`.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Linear {
    pub w: ParamId,
    pub b: Option<ParamId>,
    pub in_features: usize,
    pub out_features: usize,
}
impl Linear {
    pub fn new(ps: &mut ParamStore, name: &str, i: usize, o: usize, rng: &mut Rng) -> Self {
        let w = ps.add(
            &format!("{name}.weight"),
            init::xavier_uniform(&[i, o], i, o, rng),
        );
        let b = Some(ps.add(&format!("{name}.bias"), Tensor::zeros(&[o])));
        Linear {
            w,
            b,
            in_features: i,
            out_features: o,
        }
    }
    pub fn no_bias(ps: &mut ParamStore, name: &str, i: usize, o: usize, rng: &mut Rng) -> Self {
        let w = ps.add(
            &format!("{name}.weight"),
            init::xavier_uniform(&[i, o], i, o, rng),
        );
        Linear {
            w,
            b: None,
            in_features: i,
            out_features: o,
        }
    }
    pub fn forward<'t>(&self, p: &Bound<'t>, x: Var<'t>) -> Var<'t> {
        let y = x.matmul(p.v(self.w));
        match self.b {
            Some(b) => y.add(p.v(b)),
            None => y,
        }
    }
}

/// Token embedding table `[vocab, dim]`.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Embedding {
    pub w: ParamId,
    pub dim: usize,
}
impl Embedding {
    pub fn new(ps: &mut ParamStore, name: &str, vocab: usize, dim: usize, rng: &mut Rng) -> Self {
        Embedding {
            w: ps.add(
                &format!("{name}.weight"),
                init::normal(&[vocab, dim], 0.02, rng),
            ),
            dim,
        }
    }
    pub fn forward<'t>(&self, p: &Bound<'t>, ids: &[usize]) -> Var<'t> {
        p.v(self.w).embedding(ids)
    }
}

/// Layer normalisation with learnable γ, β over the last axis.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct LayerNorm {
    pub gamma: ParamId,
    pub beta: ParamId,
    pub eps: f32,
}
impl LayerNorm {
    pub fn new(ps: &mut ParamStore, name: &str, dim: usize) -> Self {
        LayerNorm {
            gamma: ps.add(&format!("{name}.norm.weight"), Tensor::ones(&[dim])),
            beta: ps.add(&format!("{name}.norm.bias"), Tensor::zeros(&[dim])),
            eps: 1e-5,
        }
    }
    pub fn forward<'t>(&self, p: &Bound<'t>, x: Var<'t>) -> Var<'t> {
        x.layer_norm(self.eps)
            .mul(p.v(self.gamma))
            .add(p.v(self.beta))
    }
}

/// Batch normalisation over the batch axis of `[N, F]` inputs.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct BatchNorm1d {
    pub gamma: ParamId,
    pub beta: ParamId,
    pub running_mean: Tensor,
    pub running_var: Tensor,
    pub momentum: f32,
    pub eps: f32,
}
impl BatchNorm1d {
    pub fn new(ps: &mut ParamStore, name: &str, f: usize) -> Self {
        BatchNorm1d {
            gamma: ps.add(&format!("{name}.norm.weight"), Tensor::ones(&[f])),
            beta: ps.add(&format!("{name}.norm.bias"), Tensor::zeros(&[f])),
            running_mean: Tensor::zeros(&[f]),
            running_var: Tensor::ones(&[f]),
            momentum: 0.1,
            eps: 1e-5,
        }
    }
    /// Training forward: normalise with batch statistics and update running stats.
    pub fn forward_train<'t>(&mut self, p: &Bound<'t>, x: Var<'t>) -> Var<'t> {
        let mu = x.mean_axis(0, true);
        let xc = x.sub(mu);
        let var = xc.mul(xc).mean_axis(0, true);
        let (m, v) = (mu.value(), var.value());
        for j in 0..self.running_mean.numel() {
            self.running_mean.data[j] =
                (1.0 - self.momentum) * self.running_mean.data[j] + self.momentum * m.data[j];
            self.running_var.data[j] =
                (1.0 - self.momentum) * self.running_var.data[j] + self.momentum * v.data[j];
        }
        xc.div(var.add_scalar(self.eps).sqrt())
            .mul(p.v(self.gamma))
            .add(p.v(self.beta))
    }
    /// Inference forward with running statistics.
    pub fn forward_eval<'t>(&self, p: &Bound<'t>, x: Var<'t>) -> Var<'t> {
        let t = x.tape();
        let m = t.constant(self.running_mean.clone());
        let sd = t.constant(self.running_var.map(|v| (v + self.eps).sqrt()));
        x.sub(m).div(sd).mul(p.v(self.gamma)).add(p.v(self.beta))
    }
}

/// 2-D convolution layer with bias.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Conv2d {
    pub w: ParamId,
    pub b: ParamId,
    pub out_channels: usize,
    pub stride: usize,
    pub padding: usize,
}
impl Conv2d {
    pub fn new(
        ps: &mut ParamStore,
        name: &str,
        cin: usize,
        cout: usize,
        k: usize,
        stride: usize,
        padding: usize,
        rng: &mut Rng,
    ) -> Self {
        let w = ps.add(
            &format!("{name}.weight"),
            init::kaiming_normal(&[cout, cin, k, k], cin * k * k, rng),
        );
        let b = ps.add(&format!("{name}.bias"), Tensor::zeros(&[cout]));
        Conv2d {
            w,
            b,
            out_channels: cout,
            stride,
            padding,
        }
    }
    pub fn forward<'t>(&self, p: &Bound<'t>, x: Var<'t>) -> Var<'t> {
        let y = x.conv2d(p.v(self.w), self.stride, self.padding);
        y.add(p.v(self.b).reshape(&[1, self.out_channels, 1, 1]))
    }
}

/// Activation functions by name.
pub fn activate<'t>(x: Var<'t>, name: &str) -> Var<'t> {
    match name {
        "tanh" => x.tanh(),
        "sigmoid" | "logistic" => x.sigmoid(),
        "gelu" => x.gelu(),
        "silu" | "swish" => x.silu(),
        "identity" | "linear" => x,
        "leaky_relu" => x.leaky_relu(0.01),
        _ => x.relu(),
    }
}

/// Multi-layer perceptron.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Mlp {
    pub layers: Vec<Linear>,
    pub activation: String,
    pub dropout: f32,
}
impl Mlp {
    pub fn new(
        ps: &mut ParamStore,
        name: &str,
        sizes: &[usize],
        activation: &str,
        rng: &mut Rng,
    ) -> Self {
        let layers = sizes
            .windows(2)
            .enumerate()
            .map(|(i, w)| Linear::new(ps, &format!("{name}.{i}"), w[0], w[1], rng))
            .collect();
        Mlp {
            layers,
            activation: activation.into(),
            dropout: 0.0,
        }
    }
    /// Forward; `rng = Some` enables dropout (training).
    pub fn forward<'t>(&self, p: &Bound<'t>, mut x: Var<'t>, mut rng: Option<&mut Rng>) -> Var<'t> {
        let n = self.layers.len();
        for (i, l) in self.layers.iter().enumerate() {
            x = l.forward(p, x);
            if i + 1 < n {
                x = activate(x, &self.activation);
                if let Some(r) = rng.as_deref_mut() {
                    x = x.dropout(self.dropout, r);
                }
            }
        }
        x
    }
}

/// LSTM layer over `[B, T, in]` sequences.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Lstm {
    pub wi: ParamId,
    pub wh: ParamId,
    pub b: ParamId,
    pub hidden: usize,
}
impl Lstm {
    pub fn new(
        ps: &mut ParamStore,
        name: &str,
        input: usize,
        hidden: usize,
        rng: &mut Rng,
    ) -> Self {
        let wi = ps.add(
            &format!("{name}.weight_ih"),
            init::xavier_uniform(&[input, 4 * hidden], input, hidden, rng),
        );
        let wh = ps.add(
            &format!("{name}.weight_hh"),
            init::xavier_uniform(&[hidden, 4 * hidden], hidden, hidden, rng),
        );
        // forget-gate bias = 1 (Jozefowicz et al. 2015)
        let mut b = Tensor::zeros(&[4 * hidden]);
        b.data[hidden..2 * hidden].iter_mut().for_each(|v| *v = 1.0);
        Lstm {
            wi,
            wh,
            b: ps.add(&format!("{name}.bias"), b),
            hidden,
        }
    }
    /// Returns (all hidden states `[B, T, H]`, last hidden `[B, H]`).
    pub fn forward<'t>(&self, p: &Bound<'t>, x: Var<'t>) -> (Var<'t>, Var<'t>) {
        let s = x.shape();
        let (bsz, t, inp) = (s[0], s[1], s[2]);
        let h0 = x.tape().constant(Tensor::zeros(&[bsz, self.hidden]));
        let (mut h, mut c) = (h0, h0);
        let mut outs = vec![];
        let hd = self.hidden;
        for step in 0..t {
            let xt = x.narrow(1, step, 1).reshape(&[bsz, inp]);
            let g = xt
                .matmul(p.v(self.wi))
                .add(h.matmul(p.v(self.wh)))
                .add(p.v(self.b));
            let i = g.narrow(1, 0, hd).sigmoid();
            let f = g.narrow(1, hd, hd).sigmoid();
            let gg = g.narrow(1, 2 * hd, hd).tanh();
            let o = g.narrow(1, 3 * hd, hd).sigmoid();
            c = f.mul(c).add(i.mul(gg));
            h = o.mul(c.tanh());
            outs.push(h.reshape(&[bsz, 1, hd]));
        }
        (Var::cat(&outs, 1), h)
    }
}

/// GRU layer over `[B, T, in]` sequences.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Gru {
    pub wi: ParamId,
    pub wh: ParamId,
    pub bi: ParamId,
    pub bh: ParamId,
    pub hidden: usize,
}
impl Gru {
    pub fn new(
        ps: &mut ParamStore,
        name: &str,
        input: usize,
        hidden: usize,
        rng: &mut Rng,
    ) -> Self {
        Gru {
            wi: ps.add(
                &format!("{name}.weight_ih"),
                init::xavier_uniform(&[input, 3 * hidden], input, hidden, rng),
            ),
            wh: ps.add(
                &format!("{name}.weight_hh"),
                init::xavier_uniform(&[hidden, 3 * hidden], hidden, hidden, rng),
            ),
            bi: ps.add(&format!("{name}.bias_ih"), Tensor::zeros(&[3 * hidden])),
            bh: ps.add(&format!("{name}.bias_hh"), Tensor::zeros(&[3 * hidden])),
            hidden,
        }
    }
    pub fn forward<'t>(&self, p: &Bound<'t>, x: Var<'t>) -> (Var<'t>, Var<'t>) {
        let s = x.shape();
        let (bsz, t, inp) = (s[0], s[1], s[2]);
        let hd = self.hidden;
        let mut h = x.tape().constant(Tensor::zeros(&[bsz, hd]));
        let mut outs = vec![];
        for step in 0..t {
            let xt = x.narrow(1, step, 1).reshape(&[bsz, inp]);
            let gi = xt.matmul(p.v(self.wi)).add(p.v(self.bi));
            let gh = h.matmul(p.v(self.wh)).add(p.v(self.bh));
            let r = gi.narrow(1, 0, hd).add(gh.narrow(1, 0, hd)).sigmoid();
            let z = gi.narrow(1, hd, hd).add(gh.narrow(1, hd, hd)).sigmoid();
            let n = gi
                .narrow(1, 2 * hd, hd)
                .add(r.mul(gh.narrow(1, 2 * hd, hd)))
                .tanh();
            // h = (1 - z) * n + z * h
            h = n.sub(z.mul(n)).add(z.mul(h));
            outs.push(h.reshape(&[bsz, 1, hd]));
        }
        (Var::cat(&outs, 1), h)
    }
}

/// Upper-triangular −∞ mask `[T, T]` for causal attention.
pub fn causal_mask(t: usize) -> Tensor {
    let mut m = Tensor::zeros(&[t, t]);
    for i in 0..t {
        for j in i + 1..t {
            m.data[i * t + j] = -1e9;
        }
    }
    m
}

/// Sinusoidal positional encodings `[T, D]` (Vaswani et al. 2017).
pub fn sinusoidal_positions(t: usize, d: usize) -> Tensor {
    let mut out = Tensor::zeros(&[t, d]);
    for pos in 0..t {
        for i in 0..d {
            let angle = pos as f32 / 10000f32.powf((2 * (i / 2)) as f32 / d as f32);
            out.data[pos * d + i] = if i % 2 == 0 { angle.sin() } else { angle.cos() };
        }
    }
    out
}

/// Multi-head (self- or cross-) attention.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct MultiHeadAttention {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
    pub heads: usize,
    pub dim: usize,
}
impl MultiHeadAttention {
    pub fn new(ps: &mut ParamStore, name: &str, dim: usize, heads: usize, rng: &mut Rng) -> Self {
        assert!(dim % heads == 0, "dim must be divisible by heads");
        MultiHeadAttention {
            q: Linear::new(ps, &format!("{name}.q"), dim, dim, rng),
            k: Linear::new(ps, &format!("{name}.k"), dim, dim, rng),
            v: Linear::new(ps, &format!("{name}.v"), dim, dim, rng),
            o: Linear::new(ps, &format!("{name}.o"), dim, dim, rng),
            heads,
            dim,
        }
    }
    fn split<'t>(&self, x: Var<'t>) -> Var<'t> {
        let s = x.shape();
        x.reshape(&[s[0], s[1], self.heads, self.dim / self.heads])
            .permute(&[0, 2, 1, 3])
    }
    /// `x` queries `[B, Tq, D]`, `ctx` keys/values `[B, Tk, D]`; `mask` is added to scores `[Tq, Tk]`.
    pub fn forward<'t>(
        &self,
        p: &Bound<'t>,
        x: Var<'t>,
        ctx: Var<'t>,
        mask: Option<&Tensor>,
    ) -> Var<'t> {
        let s = x.shape();
        let (b, tq) = (s[0], s[1]);
        let dh = self.dim / self.heads;
        let q = self.split(self.q.forward(p, x));
        let k = self.split(self.k.forward(p, ctx));
        let v = self.split(self.v.forward(p, ctx));
        let mut scores = q.matmul(k.t()).mul_scalar(1.0 / (dh as f32).sqrt());
        if let Some(m) = mask {
            scores = scores.add(x.tape().constant(m.clone()));
        }
        let att = scores.softmax();
        let out = att
            .matmul(v)
            .permute(&[0, 2, 1, 3])
            .reshape(&[b, tq, self.dim]);
        self.o.forward(p, out)
    }
}

/// Pre-norm Transformer block: x + MHA(LN(x)); x + FFN(LN(x)).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct TransformerBlock {
    pub ln1: LayerNorm,
    pub attn: MultiHeadAttention,
    pub ln2: LayerNorm,
    pub ff1: Linear,
    pub ff2: Linear,
    pub dropout: f32,
}
impl TransformerBlock {
    pub fn new(
        ps: &mut ParamStore,
        name: &str,
        dim: usize,
        heads: usize,
        ff_mult: usize,
        rng: &mut Rng,
    ) -> Self {
        TransformerBlock {
            ln1: LayerNorm::new(ps, &format!("{name}.ln1"), dim),
            attn: MultiHeadAttention::new(ps, &format!("{name}.attn"), dim, heads, rng),
            ln2: LayerNorm::new(ps, &format!("{name}.ln2"), dim),
            ff1: Linear::new(ps, &format!("{name}.ff1"), dim, dim * ff_mult, rng),
            ff2: Linear::new(ps, &format!("{name}.ff2"), dim * ff_mult, dim, rng),
            dropout: 0.0,
        }
    }
    pub fn forward<'t>(
        &self,
        p: &Bound<'t>,
        x: Var<'t>,
        mask: Option<&Tensor>,
        mut rng: Option<&mut Rng>,
    ) -> Var<'t> {
        let h = self.ln1.forward(p, x);
        let mut a = self.attn.forward(p, h, h, mask);
        if let Some(r) = rng.as_deref_mut() {
            a = a.dropout(self.dropout, r);
        }
        let x = x.add(a);
        let h = self.ln2.forward(p, x);
        let mut f = self.ff2.forward(p, self.ff1.forward(p, h).gelu());
        if let Some(r) = rng {
            f = f.dropout(self.dropout, r);
        }
        x.add(f)
    }
}
