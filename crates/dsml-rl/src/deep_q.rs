//! The deep Q-learning family as one agent whose improvements can be combined freely.
//!
//! | Preset | Idea |
//! |---|---|
//! | [`DeepQConfig::double`] | choose the next action with the online network, value it with the target one (van Hasselt et al. 2016) |
//! | [`DeepQConfig::dueling`] | separate state-value and advantage streams (Wang et al. 2016) |
//! | [`DeepQConfig::prioritized`] | replay surprising steps more often (Schaul et al. 2016) |
//! | [`DeepQConfig::multi_step`] | n-step returns |
//! | [`DeepQConfig::noisy`] | explore with learned parameter noise instead of ε (Fortunato et al. 2018) |
//! | [`DeepQConfig::c51`] | learn the return distribution on fixed atoms (Bellemare et al. 2017) |
//! | [`DeepQConfig::qr_dqn`] | learn fixed quantiles of the return (Dabney et al. 2018) |
//! | [`DeepQConfig::iqn`] | learn any quantile, given as an input (Dabney et al. 2018) |
//! | [`DeepQConfig::rainbow`] | all of the above with C51 (Hessel et al. 2018) |
//!
//! The recurrent variant (DRQN) is in [`crate::recurrent`].

use crate::env::Env;
use crate::nets::{argmax, constant, max, softmax, with_gradient};
use dsml_core::Rng;
use dsml_deep::layers::Linear;
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::{Bound, ParamId, ParamStore};
use dsml_tensor::{Tape, Tensor, Var};

/// What the network predicts for every action.
#[derive(Clone, Copy, Debug, PartialEq, dsml_derive::State)]
pub enum Head {
    /// The expected return.
    Mean,
    /// Probabilities of `atoms` evenly spaced returns between the two limits: (atoms, low, high).
    Categorical(usize, f32, f32),
    /// This many quantiles of the return.
    Quantile(usize),
    /// This many randomly drawn quantile levels per update.
    Implicit(usize),
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct DeepQConfig {
    pub hidden: usize,
    pub lr: f32,
    pub gamma: f32,
    pub batch: usize,
    pub capacity: usize,
    pub warmup: usize,
    /// Copy the online network to the target network after this many steps.
    pub target_sync: usize,
    pub eps_start: f64,
    pub eps_end: f64,
    pub eps_decay_steps: usize,
    pub double: bool,
    pub dueling: bool,
    pub noisy: bool,
    pub n_step: usize,
    /// Exponent of the replay priorities; 0 replays uniformly.
    pub priority: f64,
    /// Starting exponent of the importance weights, which grows to 1 over `beta_steps`.
    pub beta: f64,
    pub beta_steps: usize,
    pub head: Head,
}

impl Default for DeepQConfig {
    fn default() -> Self {
        DeepQConfig {
            hidden: 64,
            lr: 1e-3,
            gamma: 0.99,
            batch: 64,
            capacity: 20_000,
            warmup: 500,
            target_sync: 200,
            eps_start: 1.0,
            eps_end: 0.05,
            eps_decay_steps: 5000,
            double: false,
            dueling: false,
            noisy: false,
            n_step: 1,
            priority: 0.0,
            beta: 0.4,
            beta_steps: 20_000,
            head: Head::Mean,
        }
    }
}

impl DeepQConfig {
    pub fn double() -> Self {
        DeepQConfig {
            double: true,
            ..Default::default()
        }
    }
    pub fn dueling() -> Self {
        DeepQConfig {
            dueling: true,
            ..Default::default()
        }
    }
    pub fn prioritized() -> Self {
        DeepQConfig {
            priority: 0.6,
            ..Default::default()
        }
    }
    pub fn multi_step(n: usize) -> Self {
        DeepQConfig {
            n_step: n,
            ..Default::default()
        }
    }
    pub fn noisy() -> Self {
        DeepQConfig {
            noisy: true,
            ..Default::default()
        }
    }
    /// `low` and `high` have to enclose the possible discounted returns.
    pub fn c51(low: f32, high: f32) -> Self {
        DeepQConfig {
            head: Head::Categorical(51, low, high),
            ..Default::default()
        }
    }
    pub fn qr_dqn() -> Self {
        DeepQConfig {
            head: Head::Quantile(32),
            ..Default::default()
        }
    }
    pub fn iqn() -> Self {
        DeepQConfig {
            head: Head::Implicit(8),
            ..Default::default()
        }
    }
    /// `low` and `high` have to enclose the possible discounted returns.
    pub fn rainbow(low: f32, high: f32) -> Self {
        DeepQConfig {
            double: true,
            dueling: true,
            noisy: true,
            n_step: 3,
            priority: 0.5,
            head: Head::Categorical(51, low, high),
            ..Default::default()
        }
    }
}

/// A linear layer whose weights can carry learned, factorised Gaussian noise.
#[derive(Clone, Debug, dsml_derive::State)]
struct QLayer {
    mean: Linear,
    sigma: Option<(ParamId, ParamId)>,
}

impl QLayer {
    fn new(
        ps: &mut ParamStore,
        name: &str,
        (i, o): (usize, usize),
        noisy: bool,
        rng: &mut Rng,
    ) -> Self {
        let mean = Linear::new(ps, name, i, o, rng);
        let s = 0.5 / (i as f32).sqrt();
        let sigma = noisy.then(|| {
            (
                ps.add(&format!("{name}.sigma"), Tensor::full(&[i, o], s)),
                ps.add(&format!("{name}.sigma_bias"), Tensor::full(&[o], s)),
            )
        });
        QLayer { mean, sigma }
    }
    fn forward<'t>(&self, p: &Bound<'t>, x: Var<'t>, noise: Option<&mut Rng>) -> Var<'t> {
        let (Some((w, b)), Some(rng)) = (self.sigma, noise) else {
            return self.mean.forward(p, x);
        };
        let (i, o) = (self.mean.in_features, self.mean.out_features);
        let mut draw = |n: usize| -> Vec<f32> {
            let f = |e: f32| e.signum() * e.abs().sqrt();
            (0..n).map(|_| f(rng.normal() as f32)).collect()
        };
        let (ei, eo) = (draw(i), draw(o));
        let outer = ei
            .iter()
            .flat_map(|a| eo.iter().map(move |b| a * b))
            .collect();
        let tape = x.tape();
        let weight = p
            .v(self.mean.w)
            .add(p.v(w).mul(constant(tape, &[i, o], outer)));
        let bias = p.v(b).mul(constant(tape, &[o], eo));
        let bias = match self.mean.b {
            Some(m) => p.v(m).add(bias),
            None => bias,
        };
        x.linear(weight, Some(bias))
    }
}

/// Number of cosines that describe a quantile level to an implicit head.
const COSINES: usize = 32;
/// Quantile levels used by an implicit head when it only has to rank actions.
const EVAL_LEVELS: usize = 16;

#[derive(Clone, Debug, dsml_derive::State)]
struct QNet {
    ps: ParamStore,
    l1: QLayer,
    l2: QLayer,
    advantage: QLayer,
    value: Option<QLayer>,
    levels: Option<Linear>,
    head: Head,
    n_actions: usize,
}

impl QNet {
    fn new(obs_dim: usize, n_actions: usize, cfg: &DeepQConfig, rng: &mut Rng) -> Self {
        let mut ps = ParamStore::new();
        let h = cfg.hidden;
        let k = match cfg.head {
            Head::Categorical(k, ..) | Head::Quantile(k) => k,
            Head::Mean | Head::Implicit(_) => 1,
        };
        let l1 = QLayer::new(&mut ps, "body1", (obs_dim, h), false, rng);
        let l2 = QLayer::new(&mut ps, "body2", (h, h), cfg.noisy, rng);
        let advantage = QLayer::new(&mut ps, "advantage", (h, n_actions * k), cfg.noisy, rng);
        let value = cfg
            .dueling
            .then(|| QLayer::new(&mut ps, "value", (h, k), cfg.noisy, rng));
        let levels = matches!(cfg.head, Head::Implicit(_))
            .then(|| Linear::new(&mut ps, "levels", COSINES, h, rng));
        if let Some(b) = levels.as_ref().and_then(|l| l.b) {
            // the level multiplies the features, so start close to a factor of 1
            ps.tensors[b] = Tensor::ones(&[h]);
        }
        QNet {
            ps,
            l1,
            l2,
            advantage,
            value,
            levels,
            head: cfg.head,
            n_actions,
        }
    }
    /// Outputs `[n, actions, k]`. For an implicit head, `levels` holds `k` quantile levels per row.
    fn forward<'t>(
        &self,
        p: &Bound<'t>,
        x: Var<'t>,
        levels: &[f32],
        mut noise: Option<&mut Rng>,
    ) -> Var<'t> {
        let n = x.shape()[0];
        let h = self.l1.forward(p, x, None).relu();
        let mut h = self.l2.forward(p, h, noise.as_deref_mut()).relu();
        let mut rows = n;
        if let Some(l) = &self.levels {
            let k = levels.len() / n;
            let cosines = levels
                .iter()
                .flat_map(|t| {
                    (0..COSINES).map(move |i| (std::f32::consts::PI * i as f32 * t).cos())
                })
                .collect();
            let width = h.shape()[1];
            let phi = l
                .forward(p, constant(x.tape(), &[n * k, COSINES], cosines))
                .relu()
                .reshape(&[n, k, width]);
            rows = n * k;
            h = h.reshape(&[n, 1, width]).mul(phi).reshape(&[rows, width]);
        }
        let a = self.advantage.forward(p, h, noise.as_deref_mut());
        let k = a.shape()[1] / self.n_actions;
        let mut out = a.reshape(&[rows, self.n_actions, k]);
        if let Some(v) = &self.value {
            let v = v.forward(p, h, noise).reshape(&[rows, 1, k]);
            out = out.sub(out.mean_axis(1, true)).add(v);
        }
        if self.levels.is_some() {
            // [n · levels, actions, 1] → [n, actions, levels]
            out = out
                .reshape(&[n, rows / n, self.n_actions])
                .permute(&[0, 2, 1]);
        }
        out
    }
    fn outputs(&self, obs: &[f32], n: usize, levels: &[f32], noise: Option<&mut Rng>) -> Vec<f32> {
        let tape = Tape::new();
        let p = self.ps.bind_frozen(&tape);
        let x = constant(&tape, &[n, obs.len() / n], obs.to_vec());
        self.forward(&p, x, levels, noise).value().data
    }
    /// Expected return of every action, `[n, actions]`, from [`QNet::outputs`].
    fn means(&self, out: &[f32], n: usize) -> Vec<f32> {
        let k = out.len() / (n * self.n_actions);
        out.chunks_exact(k)
            .map(|o| match self.head {
                Head::Categorical(_, low, high) => {
                    let step = (high - low) / (k - 1) as f32;
                    let p = softmax(o);
                    p.iter()
                        .enumerate()
                        .map(|(i, p)| p * (low + step * i as f32))
                        .sum()
                }
                _ => o.iter().sum::<f32>() / k as f32,
            })
            .collect()
    }
    fn q(&self, obs: &[f32], n: usize, noise: Option<&mut Rng>) -> Vec<f32> {
        let levels = if self.levels.is_some() {
            midpoints(EVAL_LEVELS, n)
        } else {
            vec![]
        };
        self.means(&self.outputs(obs, n, &levels, noise), n)
    }
}

/// The centres of `k` equal parts of `[0, 1]`, repeated for `n` rows.
fn midpoints(k: usize, n: usize) -> Vec<f32> {
    (0..n * k)
        .map(|i| ((i % k) as f32 + 0.5) / k as f32)
        .collect()
}

/// One replayed step, already summed over `n_step` rewards.
#[derive(Clone, Debug, dsml_derive::State)]
struct QStep {
    obs: Vec<f32>,
    action: usize,
    reward: f32,
    next_obs: Vec<f32>,
    /// Factor on the value of `next_obs`; 0 after a terminal step.
    discount: f32,
}

/// Replay memory with a sum tree over priorities.
#[derive(Clone, Debug, dsml_derive::State)]
struct Replay {
    steps: Vec<QStep>,
    next: usize,
    /// Leaves start at `capacity`; the sum of all priorities is at index 1.
    tree: Vec<f64>,
    capacity: usize,
    highest: f64,
}

impl Replay {
    fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1).next_power_of_two();
        Replay {
            steps: vec![],
            next: 0,
            tree: vec![0.0; 2 * capacity],
            capacity,
            highest: 1.0,
        }
    }
    fn set(&mut self, i: usize, priority: f64) {
        let mut at = i + self.capacity;
        self.tree[at] = priority;
        while at > 1 {
            at /= 2;
            self.tree[at] = self.tree[2 * at] + self.tree[2 * at + 1];
        }
    }
    fn push(&mut self, s: QStep) {
        let i = self.next;
        if self.steps.len() < self.capacity {
            self.steps.push(s);
        } else {
            self.steps[i] = s;
        }
        // new steps get the highest priority, so that each is replayed at least once
        self.set(i, self.highest);
        self.next = (i + 1) % self.capacity;
    }
    /// Draw an index with probability proportional to its priority.
    fn draw(&self, rng: &mut Rng) -> usize {
        let mut u = rng.next_f64() * self.tree[1];
        let mut at = 1;
        while at < self.capacity {
            at *= 2;
            if u >= self.tree[at] && self.tree[at + 1] > 0.0 {
                u -= self.tree[at];
                at += 1;
            }
        }
        (at - self.capacity).min(self.steps.len() - 1)
    }
}

/// Deep Q-learning agent; see the [module documentation](self).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct DeepQ {
    pub cfg: DeepQConfig,
    online: QNet,
    target: QNet,
    opt: Adam,
    replay: Replay,
    /// Steps that still wait for their n-step return.
    pending: Vec<(Vec<f32>, usize, f32)>,
    pub steps: usize,
}

impl DeepQ {
    pub fn new(obs_dim: usize, n_actions: usize, cfg: DeepQConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let online = QNet::new(obs_dim, n_actions, &cfg, &mut rng);
        DeepQ {
            target: online.clone(),
            online,
            opt: Adam::new(cfg.lr),
            replay: Replay::new(cfg.capacity),
            pending: vec![],
            steps: 0,
            cfg,
        }
    }
    /// The parameters of the online network.
    pub fn params(&self) -> &ParamStore {
        &self.online.ps
    }
    pub fn epsilon(&self) -> f64 {
        if self.cfg.noisy {
            // random actions fill the replay memory; after that the noise explores
            return f64::from(u8::from(self.steps < self.cfg.warmup));
        }
        let f = (self.steps as f64 / self.cfg.eps_decay_steps.max(1) as f64).min(1.0);
        self.cfg.eps_start + (self.cfg.eps_end - self.cfg.eps_start) * f
    }
    /// Expected return of every action.
    pub fn q_values(&self, obs: &[f32]) -> Vec<f32> {
        self.online.q(obs, 1, None)
    }
    pub fn act_greedy(&self, obs: &[f32]) -> usize {
        argmax(&self.q_values(obs))
    }
    /// An exploring action: ε-greedy, or greedy with parameter noise.
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> usize {
        if rng.next_f64() < self.epsilon() {
            rng.gen_range(self.online.n_actions)
        } else {
            argmax(&self.online.q(obs, 1, self.cfg.noisy.then_some(rng)))
        }
    }
    /// Store a step. `terminal` means that no reward can follow; `end` that the episode stops,
    /// also because of a time limit.
    pub fn store(
        &mut self,
        obs: &[f32],
        action: usize,
        reward: f32,
        next_obs: &[f32],
        terminal: bool,
        end: bool,
    ) {
        self.pending.push((obs.to_vec(), action, reward));
        let n = self.cfg.n_step.max(1);
        while !self.pending.is_empty() && (end || self.pending.len() >= n) {
            let g = self.cfg.gamma;
            let reward = self.pending.iter().rev().fold(0.0, |r, s| s.2 + g * r);
            let discount = if terminal {
                0.0
            } else {
                g.powi(self.pending.len() as i32)
            };
            let (obs, action, _) = self.pending.remove(0);
            self.replay.push(QStep {
                obs,
                action,
                reward,
                next_obs: next_obs.to_vec(),
                discount,
            });
        }
    }
    /// Count one environment step and learn from a batch once enough steps are stored.
    pub fn update(&mut self, rng: &mut Rng) {
        self.steps += 1;
        if self.replay.steps.len() >= self.cfg.warmup.max(1) {
            self.train_batch(rng);
        }
        if self.steps % self.cfg.target_sync.max(1) == 0 {
            self.target = self.online.clone();
        }
    }
    /// One gradient step. Returns the mean loss.
    pub fn train_batch(&mut self, rng: &mut Rng) -> f32 {
        let (n, na) = (self.cfg.batch, self.online.n_actions);
        let len = self.replay.steps.len();
        let uniform = self.cfg.priority == 0.0;
        let idx: Vec<usize> = (0..n)
            .map(|_| {
                if uniform {
                    rng.gen_range(len)
                } else {
                    self.replay.draw(rng)
                }
            })
            .collect();
        // importance weights undo the bias of prioritized sampling
        let mut weights = vec![1.0f32; n];
        if !uniform {
            let f = (self.steps as f64 / self.cfg.beta_steps.max(1) as f64).min(1.0);
            let beta = self.cfg.beta + (1.0 - self.cfg.beta) * f;
            let r = &self.replay;
            for (w, &i) in weights.iter_mut().zip(&idx) {
                let p = r.tree[i + r.capacity] / r.tree[1];
                *w = (len as f64 * p).powf(-beta) as f32;
            }
            let top = max(&weights);
            weights.iter_mut().for_each(|w| *w /= top);
        }
        let batch: Vec<&QStep> = idx.iter().map(|&i| &self.replay.steps[i]).collect();
        let obs: Vec<f32> = batch.iter().flat_map(|s| s.obs.iter().copied()).collect();
        let next: Vec<f32> = batch
            .iter()
            .flat_map(|s| s.next_obs.iter().copied())
            .collect();
        let noisy = self.cfg.noisy;
        let k = match self.cfg.head {
            Head::Mean => 1,
            Head::Categorical(k, ..) | Head::Quantile(k) | Head::Implicit(k) => k,
        };
        let implicit = matches!(self.cfg.head, Head::Implicit(_));
        let draw = |rng: &mut Rng| -> Vec<f32> {
            let count = if implicit { n * k } else { 0 };
            (0..count).map(|_| rng.next_f64() as f32).collect()
        };

        // the return distribution of the best next action, from the target network
        let levels = draw(rng);
        let all = self
            .target
            .outputs(&next, n, &levels, noisy.then_some(&mut *rng));
        let ranking = if self.cfg.double {
            self.online.q(&next, n, noisy.then_some(&mut *rng))
        } else {
            self.target.means(&all, n)
        };
        let future: Vec<&[f32]> = (0..n)
            .map(|i| {
                let best = argmax(&ranking[i * na..(i + 1) * na]);
                &all[(i * na + best) * k..(i * na + best + 1) * k]
            })
            .collect();

        let tape = Tape::new();
        let p = self.online.ps.bind(&tape);
        let x = constant(&tape, &[n, obs.len() / n], obs);
        let mut levels = draw(rng);
        let out = self
            .online
            .forward(&p, x, &levels, noisy.then_some(&mut *rng));
        let mut mask = vec![0.0; n * na];
        for (i, s) in batch.iter().enumerate() {
            mask[i * na + s.action] = 1.0;
        }
        let mut chosen = out
            .mul(constant(&tape, &[n, na, 1], mask))
            .sum_axis(1, false);
        if let Head::Categorical(..) = self.cfg.head {
            chosen = chosen.log_softmax();
        }
        if let Head::Quantile(_) = self.cfg.head {
            levels = midpoints(k, n);
        }
        // the gradient of each row's loss with respect to its `k` outputs
        let values = chosen.value().data;
        let mut grad = vec![0.0; n * k];
        let mut losses = vec![0.0f32; n];
        for i in 0..n {
            let (v, g) = (&values[i * k..(i + 1) * k], &mut grad[i * k..(i + 1) * k]);
            let s = batch[i];
            losses[i] = match self.cfg.head {
                Head::Categorical(_, low, high) => {
                    let p = project(&softmax(future[i]), low, high, s.reward, s.discount);
                    g.iter_mut().zip(&p).for_each(|(g, p)| *g = -p);
                    p.iter().zip(v).map(|(p, l)| -p * l).sum()
                }
                Head::Mean => {
                    let d = v[0] - (s.reward + s.discount * future[i][0]);
                    g[0] = d.clamp(-1.0, 1.0);
                    d.abs()
                }
                Head::Quantile(_) | Head::Implicit(_) => {
                    let goal: Vec<f32> = future[i]
                        .iter()
                        .map(|z| s.reward + s.discount * z)
                        .collect();
                    quantile_huber(v, &levels[i * k..(i + 1) * k], &goal, g)
                }
            };
            g.iter_mut().for_each(|g| *g *= weights[i] / n as f32);
        }
        let mut grads = p.grads(&tape.backward(with_gradient(chosen, grad)));
        clip_grad_norm(&mut grads, 10.0);
        self.opt.step(&mut self.online.ps, &grads);
        if !uniform {
            for (&i, l) in idx.iter().zip(&losses) {
                let p = (*l as f64 + 1e-3).powf(self.cfg.priority);
                self.replay.highest = self.replay.highest.max(p);
                self.replay.set(i, p);
            }
        }
        losses.iter().sum::<f32>() / n as f32
    }
    /// Interact with `env` for `steps` steps and learn. Returns the finished episodes' returns.
    pub fn learn<E: Env>(&mut self, env: &mut E, steps: usize, rng: &mut Rng) -> Vec<f32> {
        let mut returns = vec![];
        let (mut obs, mut total) = (env.reset(rng), 0.0);
        for _ in 0..steps {
            let a = self.act(&obs, rng);
            let st = env.step(a, rng);
            total += st.reward;
            let terminal = st.done && !env.truncated();
            self.store(&obs, a, st.reward, &st.obs, terminal, st.done);
            self.update(rng);
            obs = if st.done {
                returns.push(total);
                total = 0.0;
                env.reset(rng)
            } else {
                st.obs
            };
        }
        self.pending.clear();
        returns
    }
}

/// Move a distribution by `reward + discount · z` and share it between the fixed atoms.
fn project(p: &[f32], low: f32, high: f32, reward: f32, discount: f32) -> Vec<f32> {
    let step = (high - low) / (p.len() - 1) as f32;
    let mut out = vec![0.0; p.len()];
    for (j, p) in p.iter().enumerate() {
        let z = (reward + discount * (low + step * j as f32)).clamp(low, high);
        let at = ((z - low) / step).clamp(0.0, (out.len() - 1) as f32);
        let below = at.floor() as usize;
        let share = at - below as f32;
        out[below] += p * (1.0 - share);
        if share > 0.0 {
            out[below + 1] += p * share;
        }
    }
    out
}

/// Quantile regression with a Huber loss: adds up over the predicted quantiles `v` and averages
/// over the target samples. Writes the gradient and returns the loss.
pub(crate) fn quantile_huber(v: &[f32], levels: &[f32], goal: &[f32], grad: &mut [f32]) -> f32 {
    let mut loss = 0.0;
    for ((v, tau), g) in v.iter().zip(levels).zip(grad) {
        for t in goal {
            let u = t - v;
            let w = if u < 0.0 { 1.0 - tau } else { *tau } / goal.len() as f32;
            *g -= w * u.clamp(-1.0, 1.0);
            loss += w * if u.abs() <= 1.0 {
                0.5 * u * u
            } else {
                u.abs() - 0.5
            };
        }
    }
    loss
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{rollout, GridWorld};

    #[test]
    fn projection_keeps_mass_and_mean() {
        let p = [0.1, 0.2, 0.3, 0.4];
        let q = project(&p, -1.0, 2.0, 0.25, 0.5);
        assert!((q.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let mean = |p: &[f32]| -> f32 { (0..4).map(|i| p[i] * (i as f32 - 1.0)).sum() };
        assert!((mean(&q) - (0.25 + 0.5 * mean(&p))).abs() < 1e-6);
    }

    #[test]
    fn quantile_loss_gradient_is_right() {
        let (v, levels) = ([0.3f32, -0.8, 2.0], [0.1, 0.5, 0.9]);
        let goal = [0.0, 0.5, 4.0];
        let mut g = [0.0; 3];
        quantile_huber(&v, &levels, &goal, &mut g);
        for i in 0..3 {
            let at = |d: f32| {
                let mut w = v;
                w[i] += d;
                quantile_huber(&w, &levels, &goal, &mut [0.0; 3])
            };
            let slope = (at(1e-2) - at(-1e-2)) / 2e-2;
            assert!((slope - g[i]).abs() < 1e-2, "{slope} {}", g[i]);
        }
    }

    #[test]
    fn priorities_steer_replay() {
        let mut r = Replay::new(8);
        for i in 0..8 {
            r.push(QStep {
                obs: vec![],
                action: i,
                reward: 0.0,
                next_obs: vec![],
                discount: 0.0,
            });
        }
        (0..8).for_each(|i| r.set(i, if i == 3 { 7.0 } else { 1.0 }));
        let mut rng = Rng::new(0);
        let hits = (0..4000).filter(|_| r.draw(&mut rng) == 3).count();
        assert!((1850..2150).contains(&hits), "{hits}");
    }

    #[test]
    fn n_step_returns_are_flushed_at_the_end() {
        let cfg = DeepQConfig {
            gamma: 0.5,
            ..DeepQConfig::multi_step(3)
        };
        let mut q = DeepQ::new(1, 2, cfg, 0);
        for t in 0..4 {
            q.store(&[t as f32], 0, 1.0, &[t as f32 + 1.0], t == 3, t == 3);
        }
        let got: Vec<(f32, f32)> = q
            .replay
            .steps
            .iter()
            .map(|s| (s.reward, s.discount))
            .collect();
        assert_eq!(got, [(1.75, 0.125), (1.75, 0.0), (1.5, 0.0), (1.0, 0.0)]);
    }

    #[test]
    fn every_variant_solves_a_grid_world() {
        let all = [
            ("dqn", DeepQConfig::default()),
            ("double", DeepQConfig::double()),
            ("dueling", DeepQConfig::dueling()),
            ("prioritized", DeepQConfig::prioritized()),
            ("n-step", DeepQConfig::multi_step(3)),
            ("noisy", DeepQConfig::noisy()),
            ("c51", DeepQConfig::c51(-1.5, 1.5)),
            ("qr-dqn", DeepQConfig::qr_dqn()),
            ("iqn", DeepQConfig::iqn()),
            ("rainbow", DeepQConfig::rainbow(-1.5, 1.5)),
        ];
        let solved = dsml_core::parallel::pool_map(all.to_vec(), |(name, cfg)| {
            let wins = (0..5u64).filter(|&seed| {
                let mut env = GridWorld::new(3, 3, vec![4]);
                let cfg = DeepQConfig {
                    hidden: 32,
                    batch: 32,
                    target_sync: 100,
                    eps_decay_steps: 1000,
                    // a short horizon separates the actions' values clearly
                    gamma: 0.9,
                    ..cfg.clone()
                };
                let mut agent = DeepQ::new(9, 4, cfg, seed);
                agent.learn(&mut env, 3000, &mut Rng::new(seed));
                let score = rollout(&mut env, |o| agent.act_greedy(o), &mut Rng::new(0));
                (score - 0.97).abs() < 1e-4
            });
            (name, wins.count())
        });
        // the shortest path; the worst variant misses it for about one seed in six
        assert!(solved.iter().all(|s| s.1 >= 2), "{solved:?}");
    }
}
