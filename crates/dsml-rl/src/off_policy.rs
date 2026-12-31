//! Off-policy learning with replay: DDPG (Lillicrap et al. 2016), TD3 (Fujimoto et al. 2018),
//! TQC (Kuznetsov et al. 2020) and REDQ (Chen et al. 2021) for continuous actions, and SAC for
//! discrete ones (Christodoulou 2019).

use crate::continuous::{ContTransition, ContinuousEnv};
use crate::deep_q::quantile_huber;
use crate::env::Env;
use crate::nets::{
    argmax, constant, minimum, sample, softmax, with_gradient, Net, SquashedPolicy, Temperature,
};
use crate::policy::{indices, Discrete};
use dsml_core::Rng;
use dsml_tensor::{Tape, Var};

/// Replay memory of `capacity` steps; the oldest is overwritten first.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Memory {
    pub capacity: usize,
    pub data: Vec<ContTransition>,
    next: usize,
}

/// Rows drawn from a [`Memory`].
#[derive(Clone, Debug, Default)]
pub struct MiniBatch {
    pub obs: Vec<f32>,
    pub actions: Vec<f32>,
    pub rewards: Vec<f32>,
    pub next_obs: Vec<f32>,
    /// 0 after a terminal step and 1 otherwise.
    pub live: Vec<f32>,
}

impl MiniBatch {
    pub fn push(&mut self, t: &ContTransition) {
        self.obs.extend_from_slice(&t.obs);
        self.actions.extend_from_slice(&t.action);
        self.rewards.push(t.reward);
        self.next_obs.extend_from_slice(&t.next_obs);
        self.live.push(if t.done { 0.0 } else { 1.0 });
    }
    pub fn len(&self) -> usize {
        self.rewards.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rewards.is_empty()
    }
}

impl Memory {
    pub fn new(capacity: usize) -> Self {
        Memory {
            capacity: capacity.max(1),
            data: vec![],
            next: 0,
        }
    }
    pub fn push(&mut self, t: ContTransition) {
        if self.data.len() < self.capacity {
            self.data.push(t);
        } else {
            self.data[self.next] = t;
        }
        self.next = (self.next + 1) % self.capacity;
    }
    pub fn sample(&self, n: usize, rng: &mut Rng) -> MiniBatch {
        let mut b = MiniBatch::default();
        (0..n).for_each(|_| b.push(&self.data[rng.gen_range(self.data.len())]));
        b
    }
}

/// Interact for `steps` steps, calling `after` with every recorded step. `done` in the record
/// means a real end, not a time limit. Returns the finished episodes' returns.
pub(crate) fn interact<E: ContinuousEnv, A>(
    agent: &mut A,
    env: &mut E,
    steps: usize,
    act: impl Fn(&A, &[f32], &mut Rng) -> Vec<f32>,
    mut after: impl FnMut(&mut A, ContTransition, &mut Rng),
    rng: &mut Rng,
) -> Vec<f32> {
    let mut returns = vec![];
    let (mut obs, mut total) = (env.reset(rng), 0.0);
    for _ in 0..steps {
        let action = act(agent, &obs, rng);
        let st = env.step(&action, rng);
        total += st.reward;
        let step = ContTransition {
            obs,
            action,
            reward: st.reward,
            next_obs: st.obs.clone(),
            done: st.done && !env.truncated(),
        };
        after(agent, step, rng);
        obs = if st.done {
            returns.push(total);
            total = 0.0;
            env.reset(rng)
        } else {
            st.obs
        };
    }
    returns
}

/// Observations and actions side by side, row by row.
pub(crate) fn join(obs: &[f32], actions: &[f32], n: usize) -> Vec<f32> {
    let (d, k) = (obs.len() / n, actions.len() / n);
    let both = obs.chunks_exact(d).zip(actions.chunks_exact(k));
    both.flat_map(|(o, a)| o.iter().chain(a).copied()).collect()
}

fn random_action(k: usize, rng: &mut Rng) -> Vec<f32> {
    (0..k).map(|_| rng.uniform(-1.0, 1.0) as f32).collect()
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct Td3Config {
    pub hidden: usize,
    pub lr: f32,
    pub gamma: f32,
    pub tau: f32,
    pub batch: usize,
    pub capacity: usize,
    /// Random steps before learning starts.
    pub warmup: usize,
    /// Standard deviation of the exploration noise.
    pub noise: f32,
    /// Use the smaller of two critics as the target.
    pub twin: bool,
    /// Standard deviation and limit of the noise on target actions.
    pub target_noise: f32,
    pub noise_clip: f32,
    /// Critic updates per actor update.
    pub policy_delay: usize,
    /// Weight of the value term against behaviour cloning, for learning from fixed data (TD3+BC).
    pub bc_alpha: Option<f32>,
}

impl Default for Td3Config {
    fn default() -> Self {
        Td3Config {
            hidden: 64,
            lr: 1e-3,
            gamma: 0.99,
            tau: 0.01,
            batch: 64,
            capacity: 50_000,
            warmup: 500,
            noise: 0.1,
            twin: true,
            target_noise: 0.2,
            noise_clip: 0.5,
            policy_delay: 2,
            bc_alpha: None,
        }
    }
}

impl Td3Config {
    /// DDPG: one critic, no target noise and an actor update after every critic update.
    pub fn ddpg() -> Self {
        Td3Config {
            twin: false,
            target_noise: 0.0,
            policy_delay: 1,
            ..Default::default()
        }
    }
}

/// Twin delayed deep deterministic policy gradient, and DDPG with [`Td3Config::ddpg`].
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Td3 {
    pub cfg: Td3Config,
    pub actor: Net,
    actor_target: Net,
    critics: Vec<Net>,
    critic_targets: Vec<Net>,
    memory: Memory,
    updates: usize,
    pub steps: usize,
}

impl Td3 {
    pub fn new(obs_dim: usize, action_dim: usize, cfg: Td3Config, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let h = cfg.hidden;
        let actor = Net::new(&[obs_dim, h, h, action_dim], cfg.lr, &mut rng).scale_output(0.1);
        let critics: Vec<Net> = (0..if cfg.twin { 2 } else { 1 })
            .map(|_| Net::new(&[obs_dim + action_dim, h, h, 1], cfg.lr, &mut rng))
            .collect();
        Td3 {
            actor_target: actor.clone(),
            actor,
            critic_targets: critics.clone(),
            critics,
            memory: Memory::new(cfg.capacity),
            updates: 0,
            steps: 0,
            cfg,
        }
    }
    pub fn act_deterministic(&self, obs: &[f32]) -> Vec<f32> {
        self.actor.predict(obs).iter().map(|v| v.tanh()).collect()
    }
    /// An action with exploration noise; random during warm-up.
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> Vec<f32> {
        if self.steps < self.cfg.warmup {
            return random_action(self.actor.n_outputs(), rng);
        }
        let mut a = self.act_deterministic(obs);
        for v in &mut a {
            *v = (*v + self.cfg.noise * rng.normal() as f32).clamp(-1.0, 1.0);
        }
        a
    }
    /// One update of the critics, and of the actor when it is due.
    pub fn update(&mut self, b: &MiniBatch, rng: &mut Rng) {
        let (n, c) = (b.len(), &self.cfg);
        let mut next = self.actor_target.predict(&b.next_obs);
        for v in &mut next {
            let e = (c.target_noise * rng.normal() as f32).clamp(-c.noise_clip, c.noise_clip);
            *v = (v.tanh() + e).clamp(-1.0, 1.0);
        }
        let x = join(&b.next_obs, &next, n);
        let mut future = vec![f32::INFINITY; n];
        for t in &self.critic_targets {
            let q = t.predict(&x);
            future.iter_mut().zip(q).for_each(|(f, q)| *f = f.min(q));
        }
        let y: Vec<f32> = (0..n)
            .map(|i| b.rewards[i] + c.gamma * b.live[i] * future[i])
            .collect();
        let x = join(&b.obs, &b.actions, n);
        for q in &mut self.critics {
            q.fit_mse(&x, &y);
        }
        self.updates += 1;
        if self.updates % self.cfg.policy_delay.max(1) != 0 {
            return;
        }
        let (critic, bc) = (&self.critics[0], self.cfg.bc_alpha);
        self.actor.train(|tape, p, net| {
            let s = constant(tape, &[n, b.obs.len() / n], b.obs.clone());
            let a = net.forward(p, s).tanh();
            let q = critic.forward(&critic.ps.bind_frozen(tape), Var::cat(&[s, a], 1));
            match bc {
                None => q.mean().neg(),
                Some(alpha) => {
                    let size = q.value().data.iter().map(|v| v.abs()).sum::<f32>() / n as f32;
                    let d = a.sub(constant(tape, &a.shape(), b.actions.clone()));
                    let weight = alpha / size.max(1e-6);
                    d.mul(d).mean().sub(q.mean().mul_scalar(weight))
                }
            }
        });
        self.actor_target.track(&self.actor, self.cfg.tau);
        for (t, q) in self.critic_targets.iter_mut().zip(&self.critics) {
            t.track(q, self.cfg.tau);
        }
    }
    /// Interact with `env` for `steps` steps and learn. Returns the finished episodes' returns.
    pub fn learn<E: ContinuousEnv>(
        &mut self,
        env: &mut E,
        steps: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let after = |me: &mut Self, t: ContTransition, rng: &mut Rng| {
            me.memory.push(t);
            me.steps += 1;
            if me.steps >= me.cfg.warmup.max(1) {
                let b = me.memory.sample(me.cfg.batch, rng);
                me.update(&b, rng);
            }
        };
        interact(self, env, steps, Self::act, after, rng)
    }
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct EnsembleSacConfig {
    pub hidden: usize,
    pub lr: f32,
    pub gamma: f32,
    pub tau: f32,
    pub batch: usize,
    pub capacity: usize,
    pub warmup: usize,
    pub critics: usize,
    /// Quantiles per critic; with 1 a critic predicts the expected return.
    pub quantiles: usize,
    /// The largest quantiles dropped from the target, per critic.
    pub drop: usize,
    /// Critics drawn for each target, whose minimum is used; only without quantiles.
    pub subset: usize,
    pub updates_per_step: usize,
}

impl Default for EnsembleSacConfig {
    /// Two critics and their minimum: plain SAC.
    fn default() -> Self {
        EnsembleSacConfig {
            hidden: 64,
            lr: 1e-3,
            gamma: 0.99,
            tau: 0.01,
            batch: 64,
            capacity: 50_000,
            warmup: 500,
            critics: 2,
            quantiles: 1,
            drop: 0,
            subset: 2,
            updates_per_step: 1,
        }
    }
}

impl EnsembleSacConfig {
    /// Truncated quantile critics: the most optimistic quantiles never enter the target.
    pub fn tqc() -> Self {
        EnsembleSacConfig {
            critics: 3,
            quantiles: 25,
            drop: 2,
            ..Default::default()
        }
    }
    /// Randomised ensembled double Q-learning: many updates per step, kept stable by targets
    /// from two random members of a large ensemble.
    pub fn redq() -> Self {
        EnsembleSacConfig {
            critics: 10,
            updates_per_step: 20,
            ..Default::default()
        }
    }
}

/// Soft actor-critic with an ensemble of critics: TQC and REDQ.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct EnsembleSac {
    pub cfg: EnsembleSacConfig,
    pub policy: SquashedPolicy,
    critics: Vec<Net>,
    targets: Vec<Net>,
    temperature: Temperature,
    pub memory: Memory,
    action_dim: usize,
    pub steps: usize,
}

impl EnsembleSac {
    pub fn new(obs_dim: usize, action_dim: usize, cfg: EnsembleSacConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let h = cfg.hidden;
        let sizes = [obs_dim + action_dim, h, h, cfg.quantiles.max(1)];
        let critics: Vec<Net> = (0..cfg.critics.max(1))
            .map(|_| Net::new(&sizes, cfg.lr, &mut rng))
            .collect();
        EnsembleSac {
            policy: SquashedPolicy::new(obs_dim, action_dim, h, cfg.lr, &mut rng),
            targets: critics.clone(),
            critics,
            temperature: Temperature::new(0.2, -(action_dim as f32), cfg.lr),
            memory: Memory::new(cfg.capacity),
            action_dim,
            steps: 0,
            cfg,
        }
    }
    pub fn alpha(&self) -> f32 {
        self.temperature.alpha()
    }
    /// A sampled action; uniform during warm-up.
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> Vec<f32> {
        if self.steps < self.cfg.warmup {
            return random_action(self.action_dim, rng);
        }
        self.policy.sample(obs, rng).0
    }
    pub fn act_deterministic(&self, obs: &[f32]) -> Vec<f32> {
        self.policy.mean(obs)
    }
    /// One update of the critics; with `actor` also of the policy and the temperature.
    pub fn update(&mut self, b: &MiniBatch, actor: bool, rng: &mut Rng) {
        let (n, k, alpha) = (b.len(), self.cfg.quantiles.max(1), self.alpha());
        let (next, logp) = self.policy.sample(&b.next_obs, rng);
        let x = join(&b.next_obs, &next, n);
        // `m` target samples per row
        let (m, mut future) = if k == 1 {
            let mut future = vec![f32::INFINITY; n];
            let order = rng.permutation(self.targets.len());
            for &i in order.iter().take(self.cfg.subset.max(1)) {
                let q = self.targets[i].predict(&x);
                future.iter_mut().zip(q).for_each(|(f, q)| *f = f.min(q));
            }
            (1, future)
        } else {
            let all: Vec<Vec<f32>> = self.targets.iter().map(|t| t.predict(&x)).collect();
            let keep = (k - self.cfg.drop.min(k - 1)) * all.len();
            let mut future = Vec::with_capacity(n * keep);
            for i in 0..n {
                let row = all.iter().flat_map(|q| &q[i * k..(i + 1) * k]);
                let mut z: Vec<f32> = row.copied().collect();
                z.sort_by(f32::total_cmp);
                future.extend_from_slice(&z[..keep]);
            }
            (keep, future)
        };
        for (i, row) in future.chunks_exact_mut(m).enumerate() {
            let g = self.cfg.gamma * b.live[i];
            row.iter_mut()
                .for_each(|z| *z = b.rewards[i] + g * (*z - alpha * logp[i]));
        }
        let x = join(&b.obs, &b.actions, n);
        let levels: Vec<f32> = (0..k).map(|i| (i as f32 + 0.5) / k as f32).collect();
        for q in &mut self.critics {
            if k == 1 {
                q.fit_mse(&x, &future);
                continue;
            }
            q.train(|tape, p, net| {
                let out = net.forward(p, constant(tape, &[n, x.len() / n], x.clone()));
                let v = out.value().data;
                let mut g = vec![0.0; v.len()];
                for i in 0..n {
                    let at = i * k..(i + 1) * k;
                    let goal = &future[i * m..(i + 1) * m];
                    quantile_huber(&v[at.clone()], &levels, goal, &mut g[at]);
                }
                g.iter_mut().for_each(|g| *g /= n as f32);
                with_gradient(out, g)
            });
        }
        if actor {
            self.update_policy(&b.obs, n, rng);
        }
        for (t, q) in self.targets.iter_mut().zip(&self.critics) {
            t.track(q, self.cfg.tau);
        }
    }
    fn update_policy(&mut self, obs: &[f32], n: usize, rng: &mut Rng) {
        let alpha = self.alpha();
        let tape = Tape::new();
        let p = self.policy.net.ps.bind(&tape);
        let s = constant(&tape, &[n, obs.len() / n], obs.to_vec());
        let (a, logp) = self.policy.squash(self.policy.net.forward(&p, s), rng);
        let x = Var::cat(&[s, a], 1);
        let q: Vec<Var> = self
            .critics
            .iter()
            .map(|c| c.forward(&c.ps.bind_frozen(&tape), x))
            .collect();
        let value = if q.len() == 2 && self.cfg.quantiles <= 1 {
            minimum(q[0], q[1]).mean()
        } else {
            Var::cat(&q, 1).mean()
        };
        let entropy = -logp.value().data.iter().sum::<f32>() / n as f32;
        let loss = logp.mean().mul_scalar(alpha).sub(value);
        let mut g = p.grads(&tape.backward(loss));
        self.policy.net.apply(&mut g);
        self.temperature.update(entropy);
    }
    /// Interact with `env` for `steps` steps and learn. Returns the finished episodes' returns.
    pub fn learn<E: ContinuousEnv>(
        &mut self,
        env: &mut E,
        steps: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let after = |me: &mut Self, t: ContTransition, rng: &mut Rng| {
            me.memory.push(t);
            me.steps += 1;
            if me.steps < me.cfg.warmup.max(1) {
                return;
            }
            let updates = me.cfg.updates_per_step;
            for i in 0..updates {
                let b = me.memory.sample(me.cfg.batch, rng);
                me.update(&b, i + 1 == updates, rng);
            }
        };
        interact(self, env, steps, Self::act, after, rng)
    }
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct DiscreteSacConfig {
    pub hidden: usize,
    pub lr: f32,
    pub gamma: f32,
    pub tau: f32,
    pub batch: usize,
    pub capacity: usize,
    pub warmup: usize,
    /// Entropy to hold, as a share of that of uniform play.
    pub entropy_share: f32,
}

impl Default for DiscreteSacConfig {
    fn default() -> Self {
        DiscreteSacConfig {
            hidden: 64,
            lr: 1e-3,
            gamma: 0.99,
            tau: 0.01,
            batch: 64,
            capacity: 50_000,
            warmup: 500,
            entropy_share: 0.3,
        }
    }
}

/// Soft actor-critic for discrete actions, with exact expectations over them.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct DiscreteSac {
    pub cfg: DiscreteSacConfig,
    pub policy: Net,
    critics: Vec<Net>,
    targets: Vec<Net>,
    temperature: Temperature,
    memory: Memory,
    pub steps: usize,
}

impl DiscreteSac {
    pub fn new(obs_dim: usize, n_actions: usize, cfg: DiscreteSacConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let sizes = [obs_dim, cfg.hidden, cfg.hidden, n_actions];
        let mut net = || Net::new(&sizes, cfg.lr, &mut rng);
        let critics = vec![net(), net()];
        let entropy = cfg.entropy_share * (n_actions as f32).ln();
        DiscreteSac {
            policy: net().scale_output(0.1),
            targets: critics.clone(),
            critics,
            temperature: Temperature::new(0.2, entropy, cfg.lr),
            memory: Memory::new(cfg.capacity),
            steps: 0,
            cfg,
        }
    }
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> usize {
        if self.steps < self.cfg.warmup {
            return rng.gen_range(self.policy.n_outputs());
        }
        sample(&softmax(&self.policy.predict(obs)), rng)
    }
    pub fn act_greedy(&self, obs: &[f32]) -> usize {
        argmax(&self.policy.predict(obs))
    }
    fn lowest(nets: &[Net], obs: &[f32]) -> Vec<f32> {
        let (a, b) = (nets[0].predict(obs), nets[1].predict(obs));
        a.iter().zip(&b).map(|(x, y)| x.min(*y)).collect()
    }
    pub fn update(&mut self, b: &MiniBatch) {
        let (n, k) = (b.len(), self.policy.n_outputs());
        let alpha = self.temperature.alpha();
        let q = Self::lowest(&self.targets, &b.next_obs);
        let logits = self.policy.predict(&b.next_obs);
        let y: Vec<f32> = (0..n)
            .map(|i| {
                let pi = softmax(&logits[i * k..(i + 1) * k]);
                let soft = |(p, q): (&f32, &f32)| p * (q - alpha * p.max(1e-12).ln());
                let v: f32 = pi.iter().zip(&q[i * k..]).map(soft).sum();
                b.rewards[i] + self.cfg.gamma * b.live[i] * v
            })
            .collect();
        let actions = indices(&b.actions);
        let shape = [n, b.obs.len() / n];
        for q in &mut self.critics {
            q.train(|tape, p, net| {
                let out = net.forward(p, constant(tape, &shape, b.obs.clone()));
                let v = out.value().data;
                let mut g = vec![0.0; v.len()];
                for (i, &a) in actions.iter().enumerate() {
                    g[i * k + a] = 2.0 * (v[i * k + a] - y[i]) / n as f32;
                }
                with_gradient(out, g)
            });
        }
        let q = Self::lowest(&self.critics, &b.obs);
        let mut entropy = 0.0;
        let tape = Tape::new();
        let p = self.policy.ps.bind(&tape);
        let logp = self
            .policy
            .forward(&p, constant(&tape, &shape, b.obs.clone()))
            .log_softmax();
        for l in &logp.value().data {
            entropy -= l.exp() * l / n as f32;
        }
        let cost = logp.mul_scalar(alpha).sub(constant(&tape, &[n, k], q));
        let loss = logp.exp().mul(cost).sum().mul_scalar(1.0 / n as f32);
        let mut g = p.grads(&tape.backward(loss));
        self.policy.apply(&mut g);
        self.temperature.update(entropy);
        for (t, q) in self.targets.iter_mut().zip(&self.critics) {
            t.track(q, self.cfg.tau);
        }
    }
    /// Interact with `env` for `steps` steps and learn. Returns the finished episodes' returns.
    pub fn learn<E: Env>(&mut self, env: &mut E, steps: usize, rng: &mut Rng) -> Vec<f32> {
        let act = |me: &Self, o: &[f32], rng: &mut Rng| vec![me.act(o, rng) as f32];
        let after = |me: &mut Self, t: ContTransition, rng: &mut Rng| {
            me.memory.push(t);
            me.steps += 1;
            if me.steps >= me.cfg.warmup.max(1) {
                let b = me.memory.sample(me.cfg.batch, rng);
                me.update(&b);
            }
        };
        interact(self, &mut Discrete(env), steps, act, after, rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuous::{rollout_continuous, PointMass};
    use crate::env::{rollout, GridWorld};

    fn score(policy: impl Fn(&[f32]) -> Vec<f32>) -> f32 {
        let (mut env, mut rng) = (PointMass::default(), Rng::new(9));
        let mut run = |_| rollout_continuous(&mut env, &policy, &mut rng);
        (0..20).map(&mut run).sum::<f32>() / 20.0
    }

    #[test]
    fn deterministic_policies_reach_the_origin() {
        let jobs: Vec<_> = (0..3u64)
            .flat_map(|s| {
                [
                    ("ddpg", Td3Config::ddpg(), s),
                    ("td3", Td3Config::default(), s),
                ]
            })
            .collect();
        let scores = dsml_core::parallel::pool_map(jobs, |(name, cfg, seed)| {
            let cfg = Td3Config {
                hidden: 32,
                gamma: 0.9,
                ..cfg
            };
            let mut agent = Td3::new(1, 1, cfg, seed);
            agent.learn(&mut PointMass::default(), 2500, &mut Rng::new(seed));
            (name, score(|o| agent.act_deterministic(o)))
        });
        // random play earns about −13, and the best possible is about −1.2
        assert!(scores.iter().all(|s| s.1 > -2.5), "{scores:?}");
    }

    #[test]
    fn ensembles_reach_the_origin() {
        let redq = EnsembleSacConfig {
            critics: 4,
            updates_per_step: 4,
            ..EnsembleSacConfig::redq()
        };
        let jobs: Vec<_> = (0..2u64)
            .flat_map(|s| {
                [
                    ("sac", EnsembleSacConfig::default(), s, 2500),
                    ("tqc", EnsembleSacConfig::tqc(), s, 2500),
                    // more updates per step need fewer steps
                    ("redq", redq.clone(), s, 1200),
                ]
            })
            .collect();
        let scores = dsml_core::parallel::pool_map(jobs, |(name, cfg, seed, steps)| {
            let cfg = EnsembleSacConfig {
                hidden: 32,
                gamma: 0.9,
                ..cfg
            };
            let mut agent = EnsembleSac::new(1, 1, cfg, seed);
            agent.learn(&mut PointMass::default(), steps, &mut Rng::new(seed));
            (name, score(|o| agent.act_deterministic(o)))
        });
        assert!(scores.iter().all(|s| s.1 > -2.5), "{scores:?}");
    }

    #[test]
    fn discrete_sac_finds_a_shortest_path() {
        let scores = dsml_core::parallel::pool_map(vec![0u64, 1, 2], |seed| {
            let mut env = GridWorld::new(3, 3, vec![4]);
            let cfg = DiscreteSacConfig {
                hidden: 32,
                gamma: 0.9,
                ..Default::default()
            };
            let mut agent = DiscreteSac::new(9, 4, cfg, seed);
            agent.learn(&mut env, 3000, &mut Rng::new(seed));
            rollout(&mut env, |o| agent.act_greedy(o), &mut Rng::new(0))
        });
        assert!(scores.iter().all(|s| (s - 0.97).abs() < 1e-4), "{scores:?}");
    }
}
