//! Learning from recorded data alone, without playing: BCQ (Fujimoto et al. 2019) and CQL
//! (Kumar et al. 2020) for discrete actions, and TD3+BC (Fujimoto & Gu 2021), AWAC (Nair et al.
//! 2020) and IQL (Kostrikov et al. 2022) for continuous ones.
//!
//! What they share is a remedy for the same problem: a plain off-policy learner trusts its value
//! estimates for actions that the data never shows, and nothing corrects them.

use crate::continuous::{ContTransition, ContinuousEnv};
use crate::env::Env;
use crate::nets::{argmax, constant, max, pick, softmax, with_gradient, GaussianPolicy, Net};
use crate::off_policy::{interact, join, Memory, Td3, Td3Config};
use crate::policy::{indices, Discrete};
use dsml_core::Rng;

/// Record `steps` steps of a policy in a discrete environment.
pub fn record<E: Env>(
    env: &mut E,
    steps: usize,
    mut policy: impl FnMut(&[f32], &mut Rng) -> usize,
    rng: &mut Rng,
) -> Memory {
    record_continuous(
        &mut Discrete(env),
        steps,
        |o, rng| vec![policy(o, rng) as f32],
        rng,
    )
}

/// Record `steps` steps of a policy in a continuous environment.
pub fn record_continuous<E: ContinuousEnv>(
    env: &mut E,
    steps: usize,
    policy: impl FnMut(&[f32], &mut Rng) -> Vec<f32>,
    rng: &mut Rng,
) -> Memory {
    let policy = std::cell::RefCell::new(policy);
    let mut data = Memory::new(steps);
    let act = |_: &Memory, o: &[f32], rng: &mut Rng| (policy.borrow_mut())(o, rng);
    let push = |m: &mut Memory, t: ContTransition, _: &mut Rng| m.push(t);
    interact(&mut data, env, steps, act, push, rng);
    data
}

/// How a [`DiscreteOffline`] agent stays close to its data.
#[derive(Clone, Copy, Debug, PartialEq, dsml_derive::State)]
pub enum Constraint {
    /// Batch-constrained Q-learning: only actions at least this likely, relative to the most
    /// likely one, are considered.
    Bcq(f32),
    /// Conservative Q-learning: push down the values of actions the data does not show, with
    /// this weight.
    Cql(f32),
}

/// Double Q-learning from recorded data with a [`Constraint`].
#[derive(Clone, Debug, dsml_derive::State)]
pub struct DiscreteOffline {
    pub constraint: Constraint,
    q: Net,
    target: Net,
    /// Imitates the data (BCQ only).
    behaviour: Net,
    pub gamma: f32,
    pub tau: f32,
    pub batch: usize,
}

impl DiscreteOffline {
    pub fn new(
        obs_dim: usize,
        n_actions: usize,
        hidden: usize,
        lr: f32,
        constraint: Constraint,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let sizes = [obs_dim, hidden, hidden, n_actions];
        let q = Net::new(&sizes, lr, &mut rng);
        DiscreteOffline {
            constraint,
            target: q.clone(),
            q,
            behaviour: Net::new(&sizes, lr, &mut rng),
            gamma: 0.99,
            tau: 0.01,
            batch: 64,
        }
    }
    /// The best allowed action of every row.
    fn best(&self, obs: &[f32]) -> Vec<usize> {
        let k = self.q.n_outputs();
        let mut q = self.q.predict(obs);
        if let Constraint::Bcq(threshold) = self.constraint {
            let logits = self.behaviour.predict(obs);
            for (q, l) in q.chunks_exact_mut(k).zip(logits.chunks_exact(k)) {
                let p = softmax(l);
                let floor = threshold * max(&p);
                let rare = q.iter_mut().zip(&p).filter(|(_, p)| **p < floor);
                rare.for_each(|(q, _)| *q = f32::NEG_INFINITY);
            }
        }
        q.chunks_exact(k).map(argmax).collect()
    }
    pub fn act_greedy(&self, obs: &[f32]) -> usize {
        self.best(obs)[0]
    }
    /// Take `updates` gradient steps on recorded data.
    pub fn fit(&mut self, data: &Memory, updates: usize, rng: &mut Rng) {
        let k = self.q.n_outputs();
        for _ in 0..updates {
            let b = data.sample(self.batch, rng);
            let n = b.len();
            let actions = indices(&b.actions);
            let shape = [n, b.obs.len() / n];
            if let Constraint::Bcq(_) = self.constraint {
                self.behaviour.train(|tape, p, net| {
                    let out = net.forward(p, constant(tape, &shape, b.obs.clone()));
                    pick(out.log_softmax(), &actions).mean().neg()
                });
            }
            let next = self.best(&b.next_obs);
            let value = self.target.predict(&b.next_obs);
            let weight = match self.constraint {
                Constraint::Cql(w) => w,
                Constraint::Bcq(_) => 0.0,
            };
            let gamma = self.gamma;
            self.q.train(|tape, p, net| {
                let out = net.forward(p, constant(tape, &shape, b.obs.clone()));
                let q = out.value().data;
                let mut g = vec![0.0; q.len()];
                for i in 0..n {
                    let (row, a) = (&q[i * k..(i + 1) * k], actions[i]);
                    let y = b.rewards[i] + gamma * b.live[i] * value[i * k + next[i]];
                    // of log Σ exp Q − Q(data), which lowers unseen and raises seen actions
                    for (j, p) in softmax(row).iter().enumerate() {
                        g[i * k + j] = weight * p / n as f32;
                    }
                    let error = (row[a] - y).clamp(-1.0, 1.0);
                    g[i * k + a] += (error - weight) / n as f32;
                }
                with_gradient(out, g)
            });
            self.target.track(&self.q, self.tau);
        }
    }
}

/// TD3+BC: TD3 on recorded data with a behaviour-cloning term in the actor's loss.
pub fn td3_bc(
    data: &Memory,
    obs_dim: usize,
    action_dim: usize,
    cfg: Td3Config,
    updates: usize,
    seed: u64,
) -> Td3 {
    let cfg = Td3Config {
        bc_alpha: cfg.bc_alpha.or(Some(2.5)),
        ..cfg
    };
    let batch = cfg.batch;
    let mut agent = Td3::new(obs_dim, action_dim, cfg, seed);
    let mut rng = Rng::new(seed);
    for _ in 0..updates {
        agent.update(&data.sample(batch, &mut rng), &mut rng);
    }
    agent
}

/// How a [`WeightedActor`] judges actions.
#[derive(Clone, Copy, Debug, PartialEq, dsml_derive::State)]
pub enum Judge {
    /// Advantage-weighted actor-critic: the value of a state is that of the policy's own actions.
    Awac,
    /// Implicit Q-learning: the value of a state is this expectile (above 0.5) of the values of
    /// the recorded actions, so no unseen action is ever valued.
    Iql(f32),
}

/// AWAC and IQL: imitate the recorded actions, weighted by the exponential of their advantage.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct WeightedActor {
    pub judge: Judge,
    pub policy: GaussianPolicy,
    critics: Vec<Net>,
    targets: Vec<Net>,
    /// State values (IQL only).
    value: Net,
    pub gamma: f32,
    pub tau: f32,
    pub batch: usize,
    /// Advantages are multiplied by this before the exponential.
    pub inverse_temperature: f32,
}

impl WeightedActor {
    pub fn new(
        obs_dim: usize,
        action_dim: usize,
        hidden: usize,
        lr: f32,
        judge: Judge,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let policy = GaussianPolicy::new(&[obs_dim, hidden, hidden, action_dim], lr, &mut rng);
        let critics: Vec<Net> = (0..2)
            .map(|_| Net::new(&[obs_dim + action_dim, hidden, hidden, 1], lr, &mut rng))
            .collect();
        WeightedActor {
            judge,
            policy,
            targets: critics.clone(),
            critics,
            value: Net::new(&[obs_dim, hidden, hidden, 1], lr, &mut rng),
            gamma: 0.99,
            tau: 0.01,
            batch: 64,
            inverse_temperature: 3.0,
        }
    }
    pub fn act_deterministic(&self, obs: &[f32]) -> Vec<f32> {
        self.policy.mean(obs)
    }
    fn lowest(nets: &[Net], x: &[f32]) -> Vec<f32> {
        let (a, b) = (nets[0].predict(x), nets[1].predict(x));
        a.iter().zip(&b).map(|(x, y)| x.min(*y)).collect()
    }
    /// The value of each state under the policy, from one sampled action.
    fn policy_value(&self, nets: &[Net], obs: &[f32], n: usize, rng: &mut Rng) -> Vec<f32> {
        let mut a = self.policy.act(obs, rng);
        a.iter_mut().for_each(|v| *v = v.clamp(-1.0, 1.0));
        Self::lowest(nets, &join(obs, &a, n))
    }
    /// Take `updates` gradient steps on recorded data.
    pub fn fit(&mut self, data: &Memory, updates: usize, rng: &mut Rng) {
        for _ in 0..updates {
            let b = data.sample(self.batch, rng);
            let n = b.len();
            let x = join(&b.obs, &b.actions, n);
            let shape = [n, b.obs.len() / n];
            let next = match self.judge {
                Judge::Awac => self.policy_value(&self.targets, &b.next_obs, n, rng),
                Judge::Iql(expectile) => {
                    let q = Self::lowest(&self.targets, &x);
                    self.value.train(|tape, p, net| {
                        let v = net.forward(p, constant(tape, &shape, b.obs.clone()));
                        let now = v.value().data;
                        let slope = |(v, q): (&f32, &f32)| {
                            let w = if q > v { expectile } else { 1.0 - expectile };
                            2.0 * w * (v - q) / n as f32
                        };
                        let g = now.iter().zip(&q).map(slope).collect();
                        with_gradient(v, g)
                    });
                    self.value.predict(&b.next_obs)
                }
            };
            let y: Vec<f32> = (0..n)
                .map(|i| b.rewards[i] + self.gamma * b.live[i] * next[i])
                .collect();
            for q in &mut self.critics {
                q.fit_mse(&x, &y);
            }
            let q = Self::lowest(&self.targets, &x);
            let v = match self.judge {
                Judge::Awac => self.policy_value(&self.targets, &b.obs, n, rng),
                Judge::Iql(_) => self.value.predict(&b.obs),
            };
            let w: Vec<f32> = q
                .iter()
                .zip(&v)
                .map(|(q, v)| (self.inverse_temperature * (q - v)).exp().min(100.0))
                .collect();
            let tape = dsml_tensor::Tape::new();
            let p = self.policy.net.ps.bind(&tape);
            let s = constant(&tape, &shape, b.obs.clone());
            let logp = self.policy.log_prob_var(&p, s, &b.actions);
            let loss = logp.mul(constant(&tape, &[n], w)).mean().neg();
            let mut g = p.grads(&tape.backward(loss));
            self.policy.net.apply(&mut g);
            self.policy.clamp_std();
            for (t, q) in self.targets.iter_mut().zip(&self.critics) {
                t.track(q, self.tau);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuous::{rollout_continuous, PointMass};
    use crate::env::{rollout, GridWorld};

    #[test]
    fn discrete_agents_beat_the_player_they_learn_from() {
        let jobs: Vec<_> = (0..4u64)
            .flat_map(|s| [(Constraint::Bcq(0.3), s), (Constraint::Cql(0.1), s)])
            .collect();
        let scores = dsml_core::parallel::pool_map(jobs, |(constraint, seed)| {
            let mut rng = Rng::new(seed);
            let mut env = GridWorld::new(4, 4, vec![5, 7]);
            // a random player, who rarely reaches the goal
            let data = record(&mut env, 5000, |_, rng| rng.gen_range(4), &mut rng);
            let mut agent = DiscreteOffline::new(16, 4, 32, 1e-3, constraint, seed);
            agent.gamma = 0.9;
            agent.fit(&data, 3000, &mut rng);
            let s = rollout(&mut env, |o| agent.act_greedy(o), &mut Rng::new(0));
            (constraint, s)
        });
        // a seed in twelve or so misses the shortest path
        for kind in [Constraint::Bcq(0.3), Constraint::Cql(0.1)] {
            let own = scores.iter().filter(|s| s.0 == kind);
            let solved = own.filter(|s| (s.1 - 0.95).abs() < 1e-4).count();
            assert!(solved >= 2, "{scores:?}");
        }
    }

    #[test]
    fn continuous_agents_beat_the_player_they_learn_from() {
        // moves towards the origin, but slowly and with much noise
        let player = |o: &[f32], rng: &mut Rng| {
            vec![(-0.5 * o[0] + 0.6 * rng.normal() as f32).clamp(-1.0, 1.0)]
        };
        let score = |policy: &dyn Fn(&[f32]) -> Vec<f32>| {
            let (mut env, mut rng) = (PointMass::default(), Rng::new(9));
            let mut run = |_| rollout_continuous(&mut env, policy, &mut rng);
            (0..20).map(&mut run).sum::<f32>() / 20.0
        };
        let jobs: Vec<_> = (0..2u64)
            .flat_map(|s| [("td3+bc", s), ("awac", s), ("iql", s)])
            .collect();
        let scores = dsml_core::parallel::pool_map(jobs, move |(name, seed)| {
            let mut rng = Rng::new(seed);
            let mut env = PointMass::default();
            let data = record_continuous(&mut env, 4000, player, &mut rng);
            let episodes = data.data.len() as f32 / 25.0;
            let before = data.data.iter().map(|t| t.reward).sum::<f32>() / episodes;
            let after = if name == "td3+bc" {
                let cfg = Td3Config {
                    hidden: 32,
                    gamma: 0.9,
                    ..Default::default()
                };
                let agent = td3_bc(&data, 1, 1, cfg, 3000, seed);
                score(&|o| agent.act_deterministic(o))
            } else {
                let judge = if name == "awac" {
                    Judge::Awac
                } else {
                    Judge::Iql(0.8)
                };
                let mut agent = WeightedActor::new(1, 1, 32, 1e-3, judge, seed);
                agent.gamma = 0.9;
                agent.inverse_temperature = 10.0;
                agent.fit(&data, 3000, &mut rng);
                score(&|o| agent.act_deterministic(o))
            };
            (name, before, after)
        });
        assert!(scores.iter().all(|s| s.2 > 0.5 * s.1), "{scores:?}");
    }
}
