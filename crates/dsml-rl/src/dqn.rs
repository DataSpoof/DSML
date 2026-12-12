//! Deep Q-Network (Mnih et al. 2015): experience replay, target network, MSE TD loss, gradient clipping.

use crate::env::Env;
use dsml_core::Rng;
use dsml_deep::layers::Linear;
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::ParamStore;
use dsml_tensor::{Tape, Tensor};

/// A single transition.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Transition {
    pub obs: Vec<f32>,
    pub action: usize,
    pub reward: f32,
    pub next_obs: Vec<f32>,
    pub done: bool,
}

/// Fixed-capacity ring-buffer replay memory.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct ReplayBuffer {
    pub capacity: usize,
    data: Vec<Transition>,
    next: usize,
}
impl ReplayBuffer {
    pub fn new(capacity: usize) -> Self {
        ReplayBuffer {
            capacity: capacity.max(1),
            data: vec![],
            next: 0,
        }
    }
    pub fn push(&mut self, t: Transition) {
        if self.data.len() < self.capacity {
            self.data.push(t);
        } else {
            self.data[self.next] = t;
        }
        self.next = (self.next + 1) % self.capacity;
    }
    pub fn len(&self) -> usize {
        self.data.len()
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    pub fn sample(&self, n: usize, rng: &mut Rng) -> Vec<&Transition> {
        (0..n)
            .map(|_| &self.data[rng.gen_range(self.data.len())])
            .collect()
    }
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct DqnConfig {
    pub hidden: usize,
    pub lr: f32,
    pub gamma: f32,
    pub batch_size: usize,
    pub buffer: usize,
    pub warmup: usize,
    pub target_sync: usize,
    pub eps_start: f64,
    pub eps_end: f64,
    pub eps_decay_steps: usize,
}
impl Default for DqnConfig {
    fn default() -> Self {
        DqnConfig {
            hidden: 64,
            lr: 1e-3,
            gamma: 0.99,
            batch_size: 64,
            buffer: 20_000,
            warmup: 500,
            target_sync: 200,
            eps_start: 1.0,
            eps_end: 0.05,
            eps_decay_steps: 5000,
        }
    }
}

pub struct Dqn {
    pub cfg: DqnConfig,
    pub online: ParamStore,
    target: ParamStore,
    l1: Linear,
    l2: Linear,
    l3: Linear,
    opt: Adam,
    pub buffer: ReplayBuffer,
    steps: usize,
    obs_dim: usize,
    n_actions: usize,
}

impl Dqn {
    pub fn new(obs_dim: usize, n_actions: usize, cfg: DqnConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut ps = ParamStore::new();
        let l1 = Linear::new(&mut ps, "q1", obs_dim, cfg.hidden, &mut rng);
        let l2 = Linear::new(&mut ps, "q2", cfg.hidden, cfg.hidden, &mut rng);
        let l3 = Linear::new(&mut ps, "q3", cfg.hidden, n_actions, &mut rng);
        let opt = Adam::new(cfg.lr);
        let buffer = ReplayBuffer::new(cfg.buffer);
        Dqn {
            target: ps.clone(),
            online: ps,
            l1,
            l2,
            l3,
            opt,
            buffer,
            steps: 0,
            obs_dim,
            n_actions,
            cfg,
        }
    }
    fn q_values(&self, ps: &ParamStore, obs: &[f32], n: usize) -> Vec<f32> {
        let tape = Tape::new();
        let p = ps.bind(&tape);
        let x = tape.constant(Tensor::new(&[n, self.obs_dim], obs.to_vec()).expect("obs"));
        let h = self.l2.forward(&p, self.l1.forward(&p, x).relu()).relu();
        self.l3.forward(&p, h).value().data
    }
    pub fn epsilon(&self) -> f64 {
        let f = (self.steps as f64 / self.cfg.eps_decay_steps.max(1) as f64).min(1.0);
        self.cfg.eps_start + (self.cfg.eps_end - self.cfg.eps_start) * f
    }
    pub fn act_greedy(&self, obs: &[f32]) -> usize {
        let q = self.q_values(&self.online, obs, 1);
        (0..q.len())
            .max_by(|&a, &b| q[a].total_cmp(&q[b]))
            .unwrap_or(0)
    }
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> usize {
        if rng.next_f64() < self.epsilon() {
            rng.gen_range(self.n_actions)
        } else {
            self.act_greedy(obs)
        }
    }
    fn learn(&mut self, rng: &mut Rng) {
        let batch: Vec<Transition> = self
            .buffer
            .sample(self.cfg.batch_size, rng)
            .into_iter()
            .cloned()
            .collect();
        let n = batch.len();
        let next: Vec<f32> = batch.iter().flat_map(|t| t.next_obs.clone()).collect();
        let qn = self.q_values(&self.target, &next, n);
        let mut targets = vec![0.0f32; n];
        for (i, t) in batch.iter().enumerate() {
            let m = qn[i * self.n_actions..(i + 1) * self.n_actions]
                .iter()
                .cloned()
                .fold(f32::MIN, f32::max);
            targets[i] = t.reward + if t.done { 0.0 } else { self.cfg.gamma * m };
        }
        let obs: Vec<f32> = batch.iter().flat_map(|t| t.obs.clone()).collect();
        let mut sel = vec![0.0f32; n * self.n_actions];
        for (i, t) in batch.iter().enumerate() {
            sel[i * self.n_actions + t.action] = 1.0;
        }
        let tape = Tape::new();
        let p = self.online.bind(&tape);
        let x = tape.constant(Tensor::new(&[n, self.obs_dim], obs).expect("obs"));
        let h = self.l2.forward(&p, self.l1.forward(&p, x).relu()).relu();
        let q = self
            .l3
            .forward(&p, h)
            .mul(tape.constant(Tensor::new(&[n, self.n_actions], sel).expect("sel")))
            .sum_axis(1, false);
        let loss = q.reshape(&[n]).mse(&Tensor::new(&[n], targets).expect("t"));
        let mut g = p.grads(&tape.backward(loss));
        clip_grad_norm(&mut g, 10.0);
        self.opt.step(&mut self.online, &g);
    }
    /// One episode of interaction and learning. Returns total reward.
    pub fn train_episode<E: Env>(&mut self, env: &mut E, rng: &mut Rng) -> f32 {
        let mut obs = env.reset(rng);
        let mut total = 0.0;
        loop {
            let a = self.act(&obs, rng);
            let st = env.step(a, rng);
            total += st.reward;
            self.buffer.push(Transition {
                obs: obs.clone(),
                action: a,
                reward: st.reward,
                next_obs: st.obs.clone(),
                done: st.done,
            });
            self.steps += 1;
            if self.buffer.len() >= self.cfg.warmup {
                self.learn(rng);
            }
            if self.steps % self.cfg.target_sync == 0 {
                self.target = self.online.clone();
            }
            if st.done {
                return total;
            }
            obs = st.obs;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{rollout, CartPole};
    #[test]
    fn replay_buffer_ring() {
        let mut b = ReplayBuffer::new(3);
        for i in 0..5 {
            b.push(Transition {
                obs: vec![i as f32],
                action: 0,
                reward: 0.0,
                next_obs: vec![],
                done: false,
            });
        }
        assert_eq!(b.len(), 3);
        let mut rng = Rng::new(0);
        assert!(b.sample(10, &mut rng).iter().all(|t| t.obs[0] >= 2.0));
    }
    #[test]
    fn dqn_learns_cartpole() {
        let mut env = CartPole::default();
        let mut rng = Rng::new(0);
        let mut agent = Dqn::new(4, 2, DqnConfig::default(), 2);
        for _ in 0..120 {
            agent.train_episode(&mut env, &mut rng);
        }
        let score: f32 = (0..5)
            .map(|_| rollout(&mut env, |o| agent.act_greedy(o), &mut rng))
            .sum::<f32>()
            / 5.0;
        assert!(score > 60.0, "{score}");
    }
}
