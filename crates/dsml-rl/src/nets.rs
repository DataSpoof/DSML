//! Small networks and tensor helpers shared by the agents.

use dsml_core::Rng;
use dsml_deep::layers::Mlp;
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::{Bound, ParamStore};
use dsml_tensor::{Tape, Tensor, Var};

/// A constant on the tape.
pub(crate) fn constant<'t>(tape: &'t Tape, shape: &[usize], data: Vec<f32>) -> Var<'t> {
    tape.constant(Tensor::new(shape, data).expect("data fits the shape"))
}

/// Index of the largest value (0 for an empty slice).
pub(crate) fn argmax(v: &[f32]) -> usize {
    (0..v.len())
        .max_by(|&a, &b| v[a].total_cmp(&v[b]))
        .unwrap_or(0)
}

/// Largest value.
pub(crate) fn max(v: &[f32]) -> f32 {
    v.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

/// Softmax of one row.
pub(crate) fn softmax(v: &[f32]) -> Vec<f32> {
    let m = max(v);
    let e: Vec<f32> = v.iter().map(|x| (x - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|x| x / s).collect()
}

/// Draw an index from probabilities.
pub(crate) fn sample(p: &[f32], rng: &mut Rng) -> usize {
    let p: Vec<f64> = p.iter().map(|&x| x as f64).collect();
    rng.weighted_index(&p)
}

/// `[n, classes]` one-hot rows.
pub(crate) fn one_hot(ids: &[usize], classes: usize) -> Vec<f32> {
    let mut v = vec![0.0; ids.len() * classes];
    for (row, &i) in v.chunks_exact_mut(classes).zip(ids) {
        row[i] = 1.0;
    }
    v
}

/// The entry `ids[i]` of every row of `x` (`[n, classes]`), as `[n]`.
pub(crate) fn pick<'t>(x: Var<'t>, ids: &[usize]) -> Var<'t> {
    let s = x.shape();
    x.mul(constant(x.tape(), &s, one_hot(ids, s[1])))
        .sum_axis(1, false)
}

/// Element-wise minimum.
pub(crate) fn minimum<'t>(a: Var<'t>, b: Var<'t>) -> Var<'t> {
    let (av, bv) = (a.value(), b.value());
    let first: Vec<f32> = av
        .data
        .iter()
        .zip(&bv.data)
        .map(|(x, y)| f32::from(x <= y))
        .collect();
    let second = first.iter().map(|m| 1.0 - m).collect();
    a.mul(constant(a.tape(), &av.shape, first))
        .add(b.mul(constant(a.tape(), &av.shape, second)))
}

/// Sum of `x · g`: its gradient with respect to `x` is exactly `g`. This lets a loss be
/// differentiated by hand where that is simpler than recording it.
pub(crate) fn with_gradient<'t>(x: Var<'t>, g: Vec<f32>) -> Var<'t> {
    let s = x.shape();
    x.mul(constant(x.tape(), &s, g)).sum()
}

/// Mean 0 and standard deviation 1.
pub(crate) fn normalise(v: &mut [f32]) {
    let n = v.len().max(1) as f32;
    let m = v.iter().sum::<f32>() / n;
    let s = (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / n)
        .sqrt()
        .max(1e-6);
    v.iter_mut().for_each(|x| *x = (*x - m) / s);
}

/// Exponential moving average of parameters: `target ← (1 − tau)·target + tau·source`.
pub(crate) fn track(target: &mut ParamStore, source: &ParamStore, tau: f32) {
    for (t, s) in target.tensors.iter_mut().zip(&source.tensors) {
        for (a, b) in t.data.iter_mut().zip(&s.data) {
            *a += tau * (b - *a);
        }
    }
}

/// Generalised advantage estimation. `next_values[t]` is the value of the state that step `t`
/// reached: it is dropped where `terminal[t]`, and `ends[t]` stops the recursion.
pub(crate) fn gae(
    rewards: &[f32],
    values: &[f32],
    next_values: &[f32],
    terminal: &[bool],
    ends: &[bool],
    gamma: f32,
    lambda: f32,
) -> Vec<f32> {
    let mut adv = vec![0.0; rewards.len()];
    let mut acc = 0.0;
    for t in (0..rewards.len()).rev() {
        let next = if terminal[t] { 0.0 } else { next_values[t] };
        let delta = rewards[t] + gamma * next - values[t];
        acc = delta + if ends[t] { 0.0 } else { gamma * lambda * acc };
        adv[t] = acc;
    }
    adv
}

/// A multi-layer perceptron with its own Adam optimiser.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Net {
    pub ps: ParamStore,
    mlp: Mlp,
    opt: Adam,
    pub max_grad_norm: f32,
}

impl Net {
    /// `sizes` are the layer widths from input to output; hidden layers use ReLU.
    pub fn new(sizes: &[usize], lr: f32, rng: &mut Rng) -> Self {
        let mut ps = ParamStore::new();
        let mlp = Mlp::new(&mut ps, "net", sizes, "relu", rng);
        Net {
            ps,
            mlp,
            opt: Adam::new(lr),
            max_grad_norm: 10.0,
        }
    }
    /// Scale the last layer, so that a new policy starts close to uniform.
    pub fn scale_output(mut self, scale: f32) -> Self {
        if let Some(l) = self.mlp.layers.last() {
            self.ps.tensors[l.w]
                .data
                .iter_mut()
                .for_each(|v| *v *= scale);
        }
        self
    }
    pub fn n_inputs(&self) -> usize {
        self.mlp.layers[0].in_features
    }
    pub fn n_outputs(&self) -> usize {
        self.mlp.layers[self.mlp.layers.len() - 1].out_features
    }
    pub fn forward<'t>(&self, p: &Bound<'t>, x: Var<'t>) -> Var<'t> {
        self.mlp.forward(p, x, None)
    }
    /// The outputs for one or more concatenated input rows.
    pub fn predict(&self, x: &[f32]) -> Vec<f32> {
        let mut x = x.to_vec();
        let n = x.len() / self.n_inputs();
        let last = self.mlp.layers.len() - 1;
        for (i, l) in self.mlp.layers.iter().enumerate() {
            let mut out = vec![0.0; n * l.out_features];
            let w = &self.ps.tensors[l.w].data;
            dsml_tensor::tensor::gemm_f32(&x, w, &mut out, n, l.in_features, l.out_features);
            if let Some(b) = l.b {
                let b = &self.ps.tensors[b].data;
                for row in out.chunks_exact_mut(l.out_features) {
                    row.iter_mut().zip(b).for_each(|(o, b)| *o += b);
                }
            }
            if i < last {
                out.iter_mut().for_each(|v| *v = v.max(0.0));
            }
            x = out;
        }
        x
    }
    /// The change of the outputs along `direction` (laid out as [`Net::parameters`]): an exact
    /// Jacobian-vector product, carried forward with the values.
    pub(crate) fn directional_derivative(&self, x: &[f32], direction: &[f32]) -> Vec<f32> {
        let n = x.len() / self.n_inputs();
        let mut at = 0;
        let parts: Vec<&[f32]> = self
            .ps
            .tensors
            .iter()
            .map(|t| {
                at += t.data.len();
                &direction[at - t.data.len()..at]
            })
            .collect();
        let (mut x, mut dx) = (x.to_vec(), vec![0.0; x.len()]);
        let last = self.mlp.layers.len() - 1;
        for (i, l) in self.mlp.layers.iter().enumerate() {
            let (rows, cols) = (l.in_features, l.out_features);
            let w = &self.ps.tensors[l.w].data;
            let (mut y, mut dy) = (vec![0.0; n * cols], vec![0.0; n * cols]);
            dsml_tensor::tensor::gemm_f32(&x, w, &mut y, n, rows, cols);
            dsml_tensor::tensor::gemm_f32(&dx, w, &mut dy, n, rows, cols);
            dsml_tensor::tensor::gemm_f32(&x, parts[l.w], &mut dy, n, rows, cols);
            if let Some(b) = l.b {
                for (v, d) in y.chunks_exact_mut(cols).zip(dy.chunks_exact_mut(cols)) {
                    v.iter_mut()
                        .zip(&self.ps.tensors[b].data)
                        .for_each(|(v, b)| *v += b);
                    d.iter_mut().zip(parts[b]).for_each(|(d, b)| *d += b);
                }
            }
            if i < last {
                for (v, d) in y.iter_mut().zip(&mut dy).filter(|(v, _)| **v <= 0.0) {
                    (*v, *d) = (0.0, 0.0);
                }
            }
            (x, dx) = (y, dy);
        }
        dx
    }
    /// One optimiser step on the loss that `loss` records. Returns the loss.
    pub fn train<F>(&mut self, loss: F) -> f32
    where
        F: for<'t> FnOnce(&'t Tape, &Bound<'t>, &Net) -> Var<'t>,
    {
        let tape = Tape::new();
        let p = self.ps.bind(&tape);
        let l = loss(&tape, &p, self);
        let value = l.item();
        let mut g = p.grads(&tape.backward(l));
        self.apply(&mut g);
        value
    }
    /// Clip the gradients and take an optimiser step.
    pub fn apply(&mut self, grads: &mut [Tensor]) {
        clip_grad_norm(grads, self.max_grad_norm);
        self.opt.step(&mut self.ps, grads);
    }
    /// Regress the outputs on `y` (same layout as [`Net::predict`]). Returns the loss.
    pub fn fit_mse(&mut self, x: &[f32], y: &[f32]) -> f32 {
        let (i, o) = (self.n_inputs(), self.n_outputs());
        let n = x.len() / i;
        self.train(|tape, p, net| {
            net.forward(p, constant(tape, &[n, i], x.to_vec()))
                .mse(&Tensor::new(&[n, o], y.to_vec()).expect("one row per input"))
        })
    }
    /// All parameters as one vector.
    pub fn parameters(&self) -> Vec<f32> {
        let all = self.ps.tensors.iter();
        all.flat_map(|t| t.data.iter().copied()).collect()
    }
    /// Replace all parameters, in the order of [`Net::parameters`].
    pub fn set_parameters(&mut self, values: &[f32]) {
        let all = self.ps.tensors.iter_mut().flat_map(|t| t.data.iter_mut());
        all.zip(values).for_each(|(p, v)| *p = *v);
    }
    /// `self ← (1 − tau)·self + tau·source`.
    pub fn track(&mut self, source: &Net, tau: f32) {
        track(&mut self.ps, &source.ps, tau);
    }
}

/// Gaussian policy with a state-independent standard deviation; the mean is `tanh` of a network.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct GaussianPolicy {
    pub net: Net,
    log_std: usize,
    n_actions: usize,
}

const HALF_LOG_2PI: f32 = 0.918_938_5;

impl GaussianPolicy {
    pub fn new(sizes: &[usize], lr: f32, rng: &mut Rng) -> Self {
        let mut net = Net::new(sizes, lr, rng).scale_output(0.1);
        let n_actions = net.n_outputs();
        let log_std = net.ps.add("log_std", Tensor::full(&[1, n_actions], -0.5));
        GaussianPolicy {
            net,
            log_std,
            n_actions,
        }
    }
    /// The mean actions of one or more observations.
    pub fn mean(&self, obs: &[f32]) -> Vec<f32> {
        self.net.predict(obs).iter().map(|v| v.tanh()).collect()
    }
    fn stds(&self) -> Vec<f32> {
        let s = &self.net.ps.tensors[self.log_std].data;
        s.iter().map(|v| v.clamp(-4.0, 1.0).exp()).collect()
    }
    /// Sampled actions of one or more observations.
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> Vec<f32> {
        let std = self.stds();
        let mut a = self.mean(obs);
        for (i, v) in a.iter_mut().enumerate() {
            *v += std[i % self.n_actions] * rng.normal() as f32;
        }
        a
    }
    /// Log-density of each action row.
    pub fn log_prob(&self, obs: &[f32], actions: &[f32]) -> Vec<f32> {
        let std = self.stds();
        let mean = self.mean(obs);
        actions
            .chunks_exact(self.n_actions)
            .zip(mean.chunks_exact(self.n_actions))
            .map(|(a, m)| {
                let term =
                    |i: usize| -0.5 * ((a[i] - m[i]) / std[i]).powi(2) - std[i].ln() - HALF_LOG_2PI;
                (0..a.len()).map(term).sum()
            })
            .collect()
    }
    /// [`GaussianPolicy::log_prob`] on the tape, `[n]`. `p` is this policy's bound network.
    pub(crate) fn log_prob_var<'t>(&self, p: &Bound<'t>, obs: Var<'t>, a: &[f32]) -> Var<'t> {
        let n = a.len() / self.n_actions;
        let mean = self.net.forward(p, obs).tanh();
        // outside this range `stds` clips too
        let log_std = p.v(self.log_std);
        let z = constant(obs.tape(), &[n, self.n_actions], a.to_vec())
            .sub(mean)
            .mul(log_std.neg().exp());
        z.mul(z)
            .mul_scalar(-0.5)
            .sub(log_std)
            .add_scalar(-HALF_LOG_2PI)
            .sum_axis(1, false)
    }
    /// Keep the standard deviation inside the range used by [`GaussianPolicy::act`].
    pub(crate) fn clamp_std(&mut self) {
        let s = &mut self.net.ps.tensors[self.log_std].data;
        s.iter_mut().for_each(|v| *v = v.clamp(-4.0, 1.0));
    }
}

/// `tanh`-squashed Gaussian policy whose standard deviation depends on the state, as in SAC.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct SquashedPolicy {
    pub net: Net,
    n_actions: usize,
}

impl SquashedPolicy {
    pub fn new(obs_dim: usize, n_actions: usize, hidden: usize, lr: f32, rng: &mut Rng) -> Self {
        SquashedPolicy {
            net: Net::new(&[obs_dim, hidden, hidden, 2 * n_actions], lr, rng),
            n_actions,
        }
    }
    /// Turn network outputs `[n, 2A]` into (action `[n, A]`, log-density `[n]`), reparameterised.
    pub(crate) fn squash<'t>(&self, out: Var<'t>, rng: &mut Rng) -> (Var<'t>, Var<'t>) {
        let (n, k) = (out.shape()[0], self.n_actions);
        let mean = out.narrow(1, 0, k);
        // log standard deviation in [-5, 2]
        let log_std = out.narrow(1, k, k).tanh().mul_scalar(3.5).add_scalar(-1.5);
        let eps: Vec<f32> = (0..n * k).map(|_| rng.normal() as f32).collect();
        let density = eps.iter().map(|e| -0.5 * e * e - HALF_LOG_2PI).collect();
        let noise = constant(out.tape(), &[n, k], eps);
        let a = mean.add(log_std.exp().mul(noise)).tanh();
        let logp = constant(out.tape(), &[n, k], density)
            .sub(log_std)
            .sub(a.mul(a).neg().add_scalar(1.0 + 1e-6).log())
            .sum_axis(1, false);
        (a, logp)
    }
    /// Sampled actions and their log-densities for one or more observations.
    pub fn sample(&self, obs: &[f32], rng: &mut Rng) -> (Vec<f32>, Vec<f32>) {
        let out = self.net.predict(obs);
        let n = out.len() / (2 * self.n_actions);
        let tape = Tape::new();
        let (a, lp) = self.squash(constant(&tape, &[n, 2 * self.n_actions], out), rng);
        (a.value().data, lp.value().data)
    }
    /// The most likely action, `tanh(mean)`, of one observation.
    pub fn mean(&self, obs: &[f32]) -> Vec<f32> {
        let out = self.net.predict(obs);
        out[..self.n_actions].iter().map(|v| v.tanh()).collect()
    }
}

/// A learned temperature `exp(log_alpha)` that holds the policy's entropy at a target.
#[derive(Clone, Debug, dsml_derive::State)]
pub(crate) struct Temperature {
    ps: ParamStore,
    opt: Adam,
    target_entropy: f32,
}

impl Temperature {
    pub fn new(init: f32, target_entropy: f32, lr: f32) -> Self {
        let mut ps = ParamStore::new();
        ps.add("log_alpha", Tensor::full(&[1], init.ln()));
        Temperature {
            ps,
            opt: Adam::new(lr),
            target_entropy,
        }
    }
    pub fn alpha(&self) -> f32 {
        self.ps.tensors[0].data[0].exp()
    }
    /// Raise the temperature when the entropy is below its target, and lower it otherwise.
    pub fn update(&mut self, entropy: f32) {
        let g = Tensor::full(&[1], entropy - self.target_entropy);
        self.opt.step(&mut self.ps, &[g]);
        let v = &mut self.ps.tensors[0].data[0];
        *v = v.clamp(-10.0, 2.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prediction_matches_the_recorded_forward_pass() {
        let mut rng = Rng::new(1);
        let net = Net::new(&[3, 16, 8, 2], 1e-3, &mut rng);
        let x: Vec<f32> = (0..15).map(|_| rng.normal() as f32).collect();
        let tape = Tape::new();
        let p = net.ps.bind(&tape);
        let y = net.forward(&p, constant(&tape, &[5, 3], x.clone())).value();
        for (a, b) in net.predict(&x).iter().zip(&y.data) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn gaussian_density_agrees_on_and_off_the_tape() {
        let mut rng = Rng::new(2);
        let pi = GaussianPolicy::new(&[2, 8, 3], 1e-3, &mut rng);
        let obs = [0.3, -0.7, 1.0, 0.1];
        let a = pi.act(&obs, &mut rng);
        let tape = Tape::new();
        let p = pi.net.ps.bind(&tape);
        let v = pi.log_prob_var(&p, constant(&tape, &[2, 2], obs.to_vec()), &a);
        for (x, y) in pi.log_prob(&obs, &a).iter().zip(&v.value().data) {
            assert!((x - y).abs() < 1e-4, "{x} {y}");
        }
    }

    #[test]
    fn gae_with_lambda_one_is_the_discounted_return() {
        let adv = gae(
            &[1.0, 2.0, 3.0],
            &[0.5, 0.5, 0.5],
            &[0.5, 0.5, 9.0],
            &[false, false, true],
            &[false, false, true],
            0.5,
            1.0,
        );
        assert!((adv[0] - (1.0 + 1.0 + 0.75 - 0.5)).abs() < 1e-6);
    }
}
