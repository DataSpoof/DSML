//! Learning with a probabilistic model of the environment: PETS (Chua et al. 2018) plans with
//! it, and MBPO (Janner et al. 2019) trains soft actor-critic on short imagined rollouts.

use crate::continuous::{ContTransition, ContinuousEnv};
use crate::nets::{constant, with_gradient, Net};
use crate::off_policy::{interact, EnsembleSac, EnsembleSacConfig, Memory};
use dsml_core::Rng;

/// An ensemble of networks that each predict a Gaussian over the change of the observation and
/// the reward.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct ProbabilisticEnsemble {
    nets: Vec<Net>,
    obs_dim: usize,
    /// Mean and standard deviation of every input, then of every output.
    input: Vec<(f32, f32)>,
    output: Vec<(f32, f32)>,
}

fn moments(x: &[f32], d: usize) -> Vec<(f32, f32)> {
    let n = (x.len() / d).max(1) as f32;
    (0..d)
        .map(|i| {
            let col = || x.iter().skip(i).step_by(d);
            let m = col().sum::<f32>() / n;
            let v = col().map(|v| (v - m).powi(2)).sum::<f32>() / n;
            let s = v.sqrt();
            (m, if s < 1e-6 { 1.0 } else { s })
        })
        .collect()
}

fn log_std(raw: f32) -> f32 {
    // between -4 and 1, in units of the output's standard deviation
    2.5 * raw.tanh() - 1.5
}

impl ProbabilisticEnsemble {
    pub fn new(
        obs_dim: usize,
        action_dim: usize,
        hidden: usize,
        members: usize,
        lr: f32,
        rng: &mut Rng,
    ) -> Self {
        let sizes = [obs_dim + action_dim, hidden, hidden, 2 * (obs_dim + 1)];
        ProbabilisticEnsemble {
            nets: (0..members.max(1))
                .map(|_| Net::new(&sizes, lr, rng))
                .collect(),
            obs_dim,
            input: vec![(0.0, 1.0); obs_dim + action_dim],
            output: vec![(0.0, 1.0); obs_dim + 1],
        }
    }
    pub fn members(&self) -> usize {
        self.nets.len()
    }
    fn inputs(&self, obs: &[f32], actions: &[f32], n: usize) -> Vec<f32> {
        let mut x = crate::off_policy::join(obs, actions, n);
        let stats = self.input.iter().cycle();
        x.iter_mut()
            .zip(stats)
            .for_each(|(v, (m, s))| *v = (*v - m) / s);
        x
    }
    /// Gaussian maximum likelihood on `data`, `epochs` passes over a bootstrap sample per member.
    /// Returns the mean negative log-likelihood of the last pass.
    pub fn fit(
        &mut self,
        data: &[ContTransition],
        epochs: usize,
        batch: usize,
        rng: &mut Rng,
    ) -> f32 {
        let (n, k) = (data.len(), self.obs_dim + 1);
        if n == 0 {
            return 0.0;
        }
        let raw: Vec<f32> = data
            .iter()
            .flat_map(|t| t.obs.iter().chain(&t.action).copied())
            .collect();
        let mut y: Vec<f32> = data
            .iter()
            .flat_map(|t| {
                let change = t.next_obs.iter().zip(&t.obs).map(|(a, b)| a - b);
                change.chain([t.reward])
            })
            .collect();
        let d = self.input.len();
        self.input = moments(&raw, d);
        self.output = moments(&y, k);
        let mut x = raw;
        for (v, (m, s)) in x.iter_mut().zip(self.input.iter().cycle()) {
            *v = (*v - m) / s;
        }
        for (v, (m, s)) in y.iter_mut().zip(self.output.iter().cycle()) {
            *v = (*v - m) / s;
        }
        let (mut total, mut count) = (0.0, 0);
        for net in &mut self.nets {
            let own: Vec<usize> = (0..n).map(|_| rng.gen_range(n)).collect();
            for epoch in 0..epochs {
                for ids in own.chunks(batch.max(1)) {
                    let bx = crate::policy::rows(&x, d, ids);
                    let by = crate::policy::rows(&y, k, ids);
                    let mut loss = 0.0;
                    net.train(|tape, p, net| {
                        let out = net.forward(p, constant(tape, &[ids.len(), d], bx));
                        let v = out.value().data;
                        let mut g = vec![0.0; v.len()];
                        let scale = 1.0 / ids.len() as f32;
                        for (i, by) in by.chunks_exact(k).enumerate() {
                            for j in 0..k {
                                let (m, r) = (i * 2 * k + j, i * 2 * k + k + j);
                                let ls = log_std(v[r]);
                                let e = (v[m] - by[j]) * (-ls).exp();
                                loss += scale * (0.5 * e * e + ls);
                                // weighted by the standard deviation (β-NLL, Seitzer et al.
                                // 2022), or outputs without noise would drown the others
                                g[m] = scale * e;
                                let slope = 2.5 * (1.0 - v[r].tanh().powi(2));
                                g[r] = scale * ls.exp() * (1.0 - e * e) * slope;
                            }
                        }
                        with_gradient(out, g)
                    });
                    if epoch + 1 == epochs {
                        total += loss;
                        count += 1;
                    }
                }
            }
        }
        total / count.max(1) as f32
    }
    /// Sample the next observations and rewards of `n` rows from one member.
    pub fn step(
        &self,
        member: usize,
        obs: &[f32],
        actions: &[f32],
        rng: &mut Rng,
    ) -> (Vec<f32>, Vec<f32>) {
        let (d, k) = (self.obs_dim, self.obs_dim + 1);
        let n = obs.len() / d;
        let out = self.nets[member].predict(&self.inputs(obs, actions, n));
        let mut next = obs.to_vec();
        let mut rewards = vec![0.0; n];
        for (i, o) in out.chunks_exact(2 * k).enumerate() {
            for j in 0..k {
                let (m, s) = self.output[j];
                let v = m + s * (o[j] + log_std(o[k + j]).exp() * rng.normal() as f32);
                if j < d {
                    next[i * d + j] += v;
                } else {
                    rewards[i] = v;
                }
            }
        }
        (next, rewards)
    }
}

/// Probabilistic ensembles with trajectory sampling: plan every action with the cross-entropy
/// method, scoring each candidate plan by simulating it with all members of the ensemble.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Pets {
    pub model: ProbabilisticEnsemble,
    pub data: Vec<ContTransition>,
    action_dim: usize,
    pub horizon: usize,
    pub candidates: usize,
    pub elites: usize,
    pub iterations: usize,
    /// Simulations per member and candidate.
    pub particles: usize,
    pub epochs: usize,
    /// The previous plan, shifted by one step.
    plan: Vec<f32>,
}

impl Pets {
    pub fn new(obs_dim: usize, action_dim: usize, hidden: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        Pets {
            model: ProbabilisticEnsemble::new(obs_dim, action_dim, hidden, 4, 3e-3, &mut rng),
            data: vec![],
            action_dim,
            horizon: 12,
            candidates: 100,
            elites: 10,
            iterations: 3,
            particles: 1,
            epochs: 60,
            plan: vec![],
        }
    }
    /// Forget the plan, at the start of an episode.
    pub fn reset(&mut self) {
        self.plan.clear();
    }
    fn scores(&self, obs: &[f32], plans: &[f32], rng: &mut Rng) -> Vec<f32> {
        let len = self.horizon * self.action_dim;
        let n = plans.len() / len;
        let copies = self.particles.max(1);
        let mut score = vec![0.0; n];
        for member in 0..self.model.members() {
            let mut state = obs.repeat(n * copies);
            for t in 0..self.horizon {
                let at = t * self.action_dim;
                let actions: Vec<f32> = (0..n * copies)
                    .flat_map(|i| {
                        let p = &plans[(i / copies) * len..];
                        p[at..at + self.action_dim].iter().copied()
                    })
                    .collect();
                let (next, r) = self.model.step(member, &state, &actions, rng);
                r.iter()
                    .enumerate()
                    .for_each(|(i, r)| score[i / copies] += r);
                state = next;
            }
        }
        score
    }
    /// The first action of the best plan found.
    pub fn act(&mut self, obs: &[f32], rng: &mut Rng) -> Vec<f32> {
        let len = self.horizon * self.action_dim;
        let mut mean = std::mem::take(&mut self.plan);
        mean.resize(len, 0.0);
        let mut std = vec![0.5f32; len];
        for _ in 0..self.iterations {
            let plans: Vec<f32> = (0..self.candidates * len)
                .map(|i| {
                    let noise = std[i % len] * rng.normal() as f32;
                    (mean[i % len] + noise).clamp(-1.0, 1.0)
                })
                .collect();
            let score = self.scores(obs, &plans, rng);
            let mut order: Vec<usize> = (0..self.candidates).collect();
            order.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
            order.truncate(self.elites.max(1));
            let n = order.len() as f32;
            for i in 0..len {
                let m = order.iter().map(|&c| plans[c * len + i]).sum::<f32>() / n;
                let v = order.iter().map(|&c| (plans[c * len + i] - m).powi(2));
                std[i] = (v.sum::<f32>() / n).sqrt().max(0.02);
                mean[i] = m;
            }
        }
        self.plan = mean[self.action_dim..].to_vec();
        mean.truncate(self.action_dim);
        mean
    }
    /// Play `episodes` episodes, the first with random actions, and refit the model after each.
    /// Returns the episodes' returns.
    pub fn learn<E: ContinuousEnv>(
        &mut self,
        env: &mut E,
        episodes: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let mut returns = vec![];
        for _ in 0..episodes {
            let random = self.data.is_empty();
            self.reset();
            let (mut obs, mut total) = (env.reset(rng), 0.0);
            loop {
                let action = if random {
                    (0..self.action_dim)
                        .map(|_| rng.uniform(-1.0, 1.0) as f32)
                        .collect()
                } else {
                    self.act(&obs, rng)
                };
                let st = env.step(&action, rng);
                total += st.reward;
                self.data.push(ContTransition {
                    obs,
                    action,
                    reward: st.reward,
                    next_obs: st.obs.clone(),
                    done: st.done && !env.truncated(),
                });
                obs = st.obs;
                if st.done {
                    break;
                }
            }
            returns.push(total);
            self.model.fit(&self.data, self.epochs, 32, rng);
        }
        returns
    }
}

/// Model-based policy optimisation: soft actor-critic that learns mostly from short rollouts of
/// a learned model, started at states that were really visited.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Mbpo {
    pub model: ProbabilisticEnsemble,
    pub agent: EnsembleSac,
    imagined: Memory,
    /// Steps of each imagined rollout.
    pub rollout: usize,
    /// Rollouts started after every refit.
    pub starts: usize,
    /// Environment steps between refits.
    pub refit_every: usize,
    pub epochs: usize,
    /// Agent updates per environment step.
    pub updates: usize,
}

impl Mbpo {
    pub fn new(obs_dim: usize, action_dim: usize, cfg: EnsembleSacConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let h = cfg.hidden;
        Mbpo {
            model: ProbabilisticEnsemble::new(obs_dim, action_dim, h, 4, 3e-3, &mut rng),
            agent: EnsembleSac::new(obs_dim, action_dim, cfg, seed),
            imagined: Memory::new(10_000),
            rollout: 2,
            starts: 400,
            refit_every: 100,
            epochs: 20,
            updates: 5,
        }
    }
    pub fn act_deterministic(&self, obs: &[f32]) -> Vec<f32> {
        self.agent.act_deterministic(obs)
    }
    fn imagine(&mut self, terminal: &impl Fn(&[f32]) -> bool, rng: &mut Rng) {
        let real = &self.agent.memory.data;
        let mut obs: Vec<f32> = vec![];
        for _ in 0..self.starts {
            obs.extend_from_slice(&real[rng.gen_range(real.len())].obs);
        }
        let d = self.model.obs_dim;
        for _ in 0..self.rollout {
            if obs.is_empty() {
                break;
            }
            let (actions, _) = self.agent.policy.sample(&obs, rng);
            let member = rng.gen_range(self.model.members());
            let (next, rewards) = self.model.step(member, &obs, &actions, rng);
            let k = actions.len() / rewards.len();
            let mut live = vec![];
            for i in 0..rewards.len() {
                let next_obs = next[i * d..(i + 1) * d].to_vec();
                let done = terminal(&next_obs);
                if !done {
                    live.extend_from_slice(&next_obs);
                }
                self.imagined.push(ContTransition {
                    obs: obs[i * d..(i + 1) * d].to_vec(),
                    action: actions[i * k..(i + 1) * k].to_vec(),
                    reward: rewards[i],
                    next_obs,
                    done,
                });
            }
            obs = live;
        }
    }
    /// Interact for `steps` steps and learn. `terminal` tells whether an observation ends the
    /// task, which imagined rollouts need to know. Returns the finished episodes' returns.
    pub fn learn<E: ContinuousEnv>(
        &mut self,
        env: &mut E,
        steps: usize,
        terminal: impl Fn(&[f32]) -> bool,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let act = |me: &Self, o: &[f32], rng: &mut Rng| me.agent.act(o, rng);
        let after = |me: &mut Self, t: ContTransition, rng: &mut Rng| {
            me.agent.memory.push(t);
            me.agent.steps += 1;
            let warm = me.agent.cfg.warmup.max(1);
            if me.agent.steps < warm {
                return;
            }
            if (me.agent.steps - warm) % me.refit_every.max(1) == 0 {
                me.model.fit(&me.agent.memory.data, me.epochs, 64, rng);
                me.imagine(&terminal, rng);
            }
            let n = me.agent.cfg.batch;
            for _ in 0..me.updates {
                let mut b = me.imagined.sample(n - n / 10, rng);
                let real = &me.agent.memory.data;
                (0..n / 10).for_each(|_| b.push(&real[rng.gen_range(real.len())]));
                me.agent.update(&b, true, rng);
            }
        };
        interact(self, env, steps, act, after, rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuous::{rollout_continuous, PointMass};

    #[test]
    fn the_ensemble_learns_means_and_noise() {
        let mut rng = Rng::new(0);
        let data: Vec<ContTransition> = (0..2000)
            .map(|_| {
                let (x, a) = (rng.uniform(-1.0, 1.0) as f32, rng.uniform(-1.0, 1.0) as f32);
                ContTransition {
                    obs: vec![x],
                    action: vec![a],
                    reward: x * a,
                    next_obs: vec![x + 0.5 * a + 0.1 * rng.normal() as f32],
                    done: false,
                }
            })
            .collect();
        let mut m = ProbabilisticEnsemble::new(1, 1, 32, 2, 3e-3, &mut rng);
        m.fit(&data, 20, 32, &mut rng);
        for member in 0..2 {
            let (next, r) = m.step(member, &[0.5; 4000], &[-0.4; 4000], &mut rng);
            let mean = next.iter().sum::<f32>() / 4000.0;
            let std = (next.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 4000.0).sqrt();
            assert!((mean - 0.3).abs() < 0.08, "{mean}");
            assert!((std - 0.1).abs() < 0.03, "{std}");
            assert!((r.iter().sum::<f32>() / 4000.0 + 0.2).abs() < 0.08);
        }
    }

    #[test]
    fn pets_plans_after_a_few_episodes() {
        let scores = dsml_core::parallel::pool_map(vec![0u64, 1, 2], |seed| {
            let mut agent = Pets::new(1, 1, 32, seed);
            agent.horizon = 8;
            let returns = agent.learn(&mut PointMass::default(), 8, &mut Rng::new(seed));
            returns[4..].iter().sum::<f32>() / 4.0
        });
        // random play earns about −13, and the best possible is about −1.2
        assert!(scores.iter().sum::<f32>() / 3.0 > -3.0, "{scores:?}");
    }

    #[test]
    fn mbpo_learns_from_few_real_steps() {
        let scores = dsml_core::parallel::pool_map(vec![0u64, 1, 2], |seed| {
            let cfg = EnsembleSacConfig {
                hidden: 32,
                gamma: 0.9,
                warmup: 200,
                ..Default::default()
            };
            let mut agent = Mbpo::new(1, 1, cfg, seed);
            agent.learn(
                &mut PointMass::default(),
                700,
                |_| false,
                &mut Rng::new(seed),
            );
            let mut rng = Rng::new(9);
            let mut run = |_| {
                rollout_continuous(
                    &mut PointMass::default(),
                    |o| agent.act_deterministic(o),
                    &mut rng,
                )
            };
            (0..20).map(&mut run).sum::<f32>() / 20.0
        });
        assert!(scores.iter().sum::<f32>() / 3.0 > -2.5, "{scores:?}");
    }
}
