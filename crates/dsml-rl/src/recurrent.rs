//! Agents with memory for problems whose observations do not show the whole state: deep
//! recurrent Q-learning (DRQN, Hausknecht & Stone 2015) and recurrent PPO.
//!
//! Both read the last `window` observations of the episode with a GRU that starts from zero, in
//! training exactly as when acting.

use crate::env::Env;
use crate::nets::{argmax, constant, gae, normalise, sample, softmax, with_gradient};
use dsml_core::Rng;
use dsml_deep::layers::{Gru, Linear};
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::{Bound, ParamStore};
use dsml_tensor::{Tape, Var};

/// A GRU with one linear output layer.
#[derive(Clone, Debug, dsml_derive::State)]
struct GruNet {
    ps: ParamStore,
    gru: Gru,
    out: Linear,
    obs_dim: usize,
}

impl GruNet {
    fn new(obs_dim: usize, hidden: usize, outputs: usize, rng: &mut Rng) -> Self {
        let mut ps = ParamStore::new();
        let gru = Gru::new(&mut ps, "gru", obs_dim, hidden, rng);
        let out = Linear::new(&mut ps, "out", hidden, outputs, rng);
        GruNet {
            ps,
            gru,
            out,
            obs_dim,
        }
    }
    /// `[n, steps, obs]` → `[n · steps, outputs]`.
    fn forward<'t>(&self, p: &Bound<'t>, x: Var<'t>) -> Var<'t> {
        let s = x.shape();
        let h = self.gru.forward(p, x).0;
        self.out
            .forward(p, h.reshape(&[s[0] * s[1], self.gru.hidden]))
    }
    fn predict(&self, seqs: &[f32], n: usize) -> Vec<f32> {
        let tape = Tape::new();
        let p = self.ps.bind_frozen(&tape);
        let t = seqs.len() / (n * self.obs_dim);
        let x = constant(&tape, &[n, t, self.obs_dim], seqs.to_vec());
        self.forward(&p, x).value().data
    }
    /// The outputs after the last observation of one history.
    fn last(&self, history: &[f32]) -> Vec<f32> {
        let out = self.predict(history, 1);
        out[out.len() - self.out.out_features..].to_vec()
    }
}

/// Append an observation to a history that keeps the last `window` ones.
fn remember(history: &mut Vec<f32>, obs: &[f32], window: usize) {
    if history.len() >= window * obs.len() {
        history.drain(..obs.len());
    }
    history.extend_from_slice(obs);
}

/// Run one episode with a policy that sees the history of observations.
pub fn rollout_with_history<E: Env>(
    env: &mut E,
    window: usize,
    mut policy: impl FnMut(&[f32]) -> usize,
    rng: &mut Rng,
) -> f32 {
    let (mut history, mut total) = (vec![], 0.0);
    remember(&mut history, &env.reset(rng), window);
    loop {
        let st = env.step(policy(&history), rng);
        total += st.reward;
        if st.done {
            return total;
        }
        remember(&mut history, &st.obs, window);
    }
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct DrqnConfig {
    pub hidden: usize,
    pub lr: f32,
    pub gamma: f32,
    /// Longest history the agent looks back on.
    pub window: usize,
    /// Sequences per update.
    pub batch: usize,
    /// Episodes kept for replay.
    pub capacity: usize,
    /// Learn after this many steps.
    pub train_every: usize,
    /// Copy the target network after this many updates.
    pub target_sync: usize,
    pub eps_start: f64,
    pub eps_end: f64,
    pub eps_decay_steps: usize,
}

impl Default for DrqnConfig {
    fn default() -> Self {
        DrqnConfig {
            hidden: 32,
            lr: 3e-3,
            gamma: 0.99,
            window: 16,
            batch: 16,
            capacity: 1000,
            train_every: 4,
            target_sync: 50,
            eps_start: 1.0,
            eps_end: 0.05,
            eps_decay_steps: 3000,
        }
    }
}

#[derive(Clone, Debug, Default, dsml_derive::State)]
struct Episode {
    /// One more observation than actions.
    obs: Vec<Vec<f32>>,
    actions: Vec<usize>,
    rewards: Vec<f32>,
    terminal: bool,
}

/// Deep recurrent Q-network with double Q-learning targets.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Drqn {
    pub cfg: DrqnConfig,
    online: GruNet,
    target: GruNet,
    opt: Adam,
    episodes: Vec<Episode>,
    next: usize,
    pub steps: usize,
    updates: usize,
}

impl Drqn {
    pub fn new(obs_dim: usize, n_actions: usize, cfg: DrqnConfig, seed: u64) -> Self {
        let online = GruNet::new(obs_dim, cfg.hidden, n_actions, &mut Rng::new(seed));
        Drqn {
            target: online.clone(),
            online,
            opt: Adam::new(cfg.lr),
            episodes: vec![],
            next: 0,
            steps: 0,
            updates: 0,
            cfg,
        }
    }
    /// The best action after a history of observations (concatenated, oldest first).
    pub fn act_greedy(&self, history: &[f32]) -> usize {
        argmax(&self.online.last(history))
    }
    fn update(&mut self, rng: &mut Rng) {
        let (n, t, d) = (self.cfg.batch, self.cfg.window, self.online.obs_dim);
        let na = self.online.out.out_features;
        // windows of t steps and the observation after them; short episodes are padded
        let mut x = vec![0.0; n * (t + 1) * d];
        let mut steps = vec![None; n * (t + 1)];
        for i in 0..n {
            let e = &self.episodes[rng.gen_range(self.episodes.len())];
            let len = e.actions.len();
            let start = rng.gen_range(len.saturating_sub(t) + 1);
            for k in 0..=t.min(len - start) {
                let at = i * (t + 1) + k;
                x[at * d..(at + 1) * d].copy_from_slice(&e.obs[start + k]);
                if k < t && start + k < len {
                    let last = start + k + 1 == len && e.terminal;
                    steps[at] = Some((e.actions[start + k], e.rewards[start + k], last));
                }
            }
        }
        let (rank, value) = (self.online.predict(&x, n), self.target.predict(&x, n));
        let tape = Tape::new();
        let p = self.online.ps.bind(&tape);
        let q = self.online.forward(&p, constant(&tape, &[n, t + 1, d], x));
        let now = q.value().data;
        let mut g = vec![0.0; now.len()];
        let count = steps.iter().flatten().count().max(1) as f32;
        for (i, s) in steps.iter().enumerate() {
            if let Some((a, r, terminal)) = *s {
                let next = (i + 1) * na..(i + 2) * na;
                let best = argmax(&rank[next.clone()]);
                let future = if terminal { 0.0 } else { value[next][best] };
                let error = now[i * na + a] - (r + self.cfg.gamma * future);
                g[i * na + a] = error.clamp(-1.0, 1.0) / count;
            }
        }
        let mut grads = p.grads(&tape.backward(with_gradient(q, g)));
        clip_grad_norm(&mut grads, 10.0);
        self.opt.step(&mut self.online.ps, &grads);
        self.updates += 1;
        if self.updates % self.cfg.target_sync.max(1) == 0 {
            self.target = self.online.clone();
        }
    }
    /// Interact with `env` for `steps` steps and learn. Returns the finished episodes' returns.
    pub fn learn<E: Env>(&mut self, env: &mut E, steps: usize, rng: &mut Rng) -> Vec<f32> {
        let mut returns = vec![];
        let mut e = Episode::default();
        let mut history = vec![];
        for _ in 0..steps {
            if e.obs.is_empty() {
                e.obs.push(env.reset(rng));
                history.clear();
                remember(&mut history, &e.obs[0], self.cfg.window);
            }
            let f = (self.steps as f64 / self.cfg.eps_decay_steps.max(1) as f64).min(1.0);
            let eps = self.cfg.eps_start + (self.cfg.eps_end - self.cfg.eps_start) * f;
            let a = if rng.next_f64() < eps {
                rng.gen_range(env.n_actions())
            } else {
                self.act_greedy(&history)
            };
            let st = env.step(a, rng);
            remember(&mut history, &st.obs, self.cfg.window);
            e.obs.push(st.obs);
            e.actions.push(a);
            e.rewards.push(st.reward);
            self.steps += 1;
            if st.done {
                e.terminal = !env.truncated();
                returns.push(e.rewards.iter().sum());
                let done = std::mem::take(&mut e);
                if self.episodes.len() < self.cfg.capacity.max(1) {
                    self.episodes.push(done);
                } else {
                    self.episodes[self.next] = done;
                }
                self.next = (self.next + 1) % self.cfg.capacity.max(1);
            }
            let ready = self.episodes.len() >= self.cfg.batch;
            if ready && self.steps % self.cfg.train_every.max(1) == 0 {
                self.update(rng);
            }
        }
        returns
    }
}

/// PPO with a recurrent policy and value network.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct RecurrentPpo {
    net: GruNet,
    opt: Adam,
    n_actions: usize,
    pub gamma: f32,
    pub lambda: f32,
    pub clip: f32,
    pub entropy_coef: f32,
    pub value_coef: f32,
    pub epochs: usize,
    /// Sequences collected per update, and sequences per gradient step.
    pub sequences: usize,
    pub minibatch: usize,
    /// Steps per sequence; the memory starts from zero at the beginning of each.
    pub window: usize,
}

/// Up to `window` consecutive steps of one episode.
#[derive(Clone, Debug, Default)]
struct Sequence {
    obs: Vec<f32>,
    actions: Vec<usize>,
    logp: Vec<f32>,
    adv: Vec<f32>,
    ret: Vec<f32>,
}

impl RecurrentPpo {
    pub fn new(obs_dim: usize, n_actions: usize, hidden: usize, lr: f32, seed: u64) -> Self {
        RecurrentPpo {
            net: GruNet::new(obs_dim, hidden, n_actions + 1, &mut Rng::new(seed)),
            opt: Adam::new(lr),
            n_actions,
            gamma: 0.99,
            lambda: 0.95,
            clip: 0.2,
            entropy_coef: 0.01,
            value_coef: 0.5,
            epochs: 4,
            sequences: 32,
            minibatch: 8,
            window: 16,
        }
    }
    /// Action probabilities after a history of observations (concatenated, oldest first).
    pub fn probs(&self, history: &[f32]) -> Vec<f32> {
        softmax(&self.net.last(history)[..self.n_actions])
    }
    pub fn act_greedy(&self, history: &[f32]) -> usize {
        argmax(&self.probs(history))
    }
    fn update(&mut self, batch: &[&Sequence]) {
        let (n, d, na) = (batch.len(), self.net.obs_dim, self.n_actions);
        let t = batch.iter().map(|s| s.actions.len()).max().unwrap_or(0);
        let mut x = vec![0.0; n * t * d];
        for (row, s) in x.chunks_exact_mut(t * d).zip(batch) {
            row[..s.obs.len()].copy_from_slice(&s.obs);
        }
        let tape = Tape::new();
        let p = self.net.ps.bind(&tape);
        let out = self.net.forward(&p, constant(&tape, &[n, t, d], x));
        let logp = out.narrow(1, 0, na).log_softmax();
        let value = out.narrow(1, na, 1);
        let (lp, v) = (logp.value().data, value.value().data);
        let count: usize = batch.iter().map(|s| s.actions.len()).sum();
        // gradients of the loss with respect to log-probabilities and values; padding gets none
        let mut g_logp = vec![0.0; n * t * na];
        let mut g_value = vec![0.0; n * t];
        for (i, s) in batch.iter().enumerate() {
            for k in 0..s.actions.len() {
                let at = i * t + k;
                let row = &lp[at * na..(at + 1) * na];
                let ratio = (row[s.actions[k]] - s.logp[k]).exp();
                let adv = s.adv[k];
                let clipped = (adv > 0.0 && ratio > 1.0 + self.clip)
                    || (adv < 0.0 && ratio < 1.0 - self.clip);
                for (g, l) in g_logp[at * na..].iter_mut().zip(row) {
                    // of Σ p log p with respect to log p
                    *g = self.entropy_coef * l.exp() * (l + 1.0) / count as f32;
                }
                if !clipped {
                    g_logp[at * na + s.actions[k]] -= ratio * adv / count as f32;
                }
                g_value[at] = self.value_coef * 2.0 * (v[at] - s.ret[k]) / count as f32;
            }
        }
        let loss = with_gradient(logp, g_logp).add(with_gradient(value, g_value));
        let mut grads = p.grads(&tape.backward(loss));
        clip_grad_norm(&mut grads, 0.5);
        self.opt.step(&mut self.net.ps, &grads);
    }
    /// Train for about `total_steps` environment steps. Returns the finished episodes' returns.
    pub fn learn<E: Env>(&mut self, env: &mut E, total_steps: usize, rng: &mut Rng) -> Vec<f32> {
        let mut returns = vec![];
        let (mut obs, mut total, mut done) = (env.reset(rng), 0.0, 0);
        while done < total_steps {
            let mut all = vec![];
            for _ in 0..self.sequences.max(1) {
                let mut s = Sequence::default();
                let (mut rewards, mut values) = (vec![], vec![]);
                let (mut ended, mut terminal) = (false, false);
                while s.actions.len() < self.window && !ended {
                    s.obs.extend_from_slice(&obs);
                    let out = self.net.last(&s.obs);
                    let pi = softmax(&out[..self.n_actions]);
                    let a = sample(&pi, rng);
                    let st = env.step(a, rng);
                    s.actions.push(a);
                    s.logp.push(pi[a].max(1e-12).ln());
                    values.push(out[self.n_actions]);
                    rewards.push(st.reward);
                    total += st.reward;
                    obs = st.obs;
                    ended = st.done;
                    terminal = ended && !env.truncated();
                }
                let len = rewards.len();
                done += len;
                // the value after the last step, from the same memory
                let mut longer = s.obs.clone();
                longer.extend_from_slice(&obs);
                let mut next = values[1..].to_vec();
                next.push(self.net.last(&longer)[self.n_actions]);
                let mut stop = vec![false; len];
                stop[len - 1] = terminal;
                s.adv = gae(
                    &rewards,
                    &values,
                    &next,
                    &stop,
                    &stop,
                    self.gamma,
                    self.lambda,
                );
                s.ret = s.adv.iter().zip(&values).map(|(a, v)| a + v).collect();
                all.push(s);
                if ended {
                    returns.push(total);
                    total = 0.0;
                    obs = env.reset(rng);
                }
            }
            let mut adv: Vec<f32> = all.iter().flat_map(|s| s.adv.iter().copied()).collect();
            normalise(&mut adv);
            let mut rest = &adv[..];
            for s in &mut all {
                let (now, later) = rest.split_at(s.adv.len());
                s.adv.copy_from_slice(now);
                rest = later;
            }
            let mut order: Vec<usize> = (0..all.len()).collect();
            for _ in 0..self.epochs {
                rng.shuffle(&mut order);
                for ids in order.chunks(self.minibatch.max(1)) {
                    let batch: Vec<&Sequence> = ids.iter().map(|&i| &all[i]).collect();
                    self.update(&batch);
                }
            }
        }
        returns
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deep_q::{DeepQ, DeepQConfig};
    use crate::envs::MemoryCorridor;

    fn score(window: usize, mut policy: impl FnMut(&[f32]) -> usize) -> f32 {
        let mut rng = Rng::new(99);
        let mut env = MemoryCorridor::new(5);
        (0..200)
            .map(|_| rollout_with_history(&mut env, window, &mut policy, &mut rng))
            .sum::<f32>()
            / 200.0
    }

    #[test]
    fn memory_solves_what_a_memoryless_agent_cannot() {
        let mut rng = Rng::new(1);
        let mut env = MemoryCorridor::new(5);
        let mut plain = DeepQ::new(3, 2, DeepQConfig::default(), 1);
        plain.learn(&mut env, 4000, &mut rng);
        assert!(score(1, |o| plain.act_greedy(o)).abs() < 0.3);

        let mut drqn = Drqn::new(3, 2, DrqnConfig::default(), 1);
        drqn.learn(&mut env, 6000, &mut rng);
        let s = score(16, |h| drqn.act_greedy(h));
        assert!(s > 0.95, "drqn {s}");

        let mut ppo = RecurrentPpo::new(3, 2, 32, 3e-3, 1);
        ppo.learn(&mut env, 12_000, &mut rng);
        let s = score(16, |h| ppo.act_greedy(h));
        assert!(s > 0.95, "ppo {s}");
    }
}
