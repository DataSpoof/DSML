//! Actor-critic learning with several environments at once: A3C (Mnih et al. 2016), whose
//! threads update shared parameters without waiting for each other, and IMPALA (Espeholt et al.
//! 2018), whose actors play with slightly old policies that V-trace corrects for.

use crate::env::Env;
use crate::nets::{argmax, normalise, sample, softmax, Net};
use crate::policy::{actor_critic_grads, collect, indices, Discrete, Progress};
use dsml_core::Rng;
use std::sync::{Arc, Mutex};

/// A discrete policy and a value function.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct PolicyValue {
    pub policy: Net,
    pub value: Net,
}

impl PolicyValue {
    pub fn new(obs_dim: usize, n_actions: usize, hidden: usize, lr: f32, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        PolicyValue {
            policy: Net::new(&[obs_dim, hidden, n_actions], lr, &mut rng).scale_output(0.1),
            value: Net::new(&[obs_dim, hidden, 1], lr, &mut rng),
        }
    }
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> usize {
        sample(&softmax(&self.policy.predict(obs)), rng)
    }
    pub fn act_greedy(&self, obs: &[f32]) -> usize {
        argmax(&self.policy.predict(obs))
    }
}

/// Asynchronous advantage actor-critic. The threads race by design, so results differ slightly
/// between runs even with the same seed.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct A3c {
    pub net: PolicyValue,
    pub n_steps: usize,
    pub gamma: f32,
    pub entropy_coef: f32,
}

impl A3c {
    pub fn new(obs_dim: usize, n_actions: usize, hidden: usize, lr: f32, seed: u64) -> Self {
        A3c {
            net: PolicyValue::new(obs_dim, n_actions, hidden, lr, seed),
            n_steps: 20,
            gamma: 0.99,
            entropy_coef: 0.01,
        }
    }
    /// One thread per environment, each taking `steps` steps. Returns the finished episodes'
    /// returns of every thread.
    pub fn learn<E: Env + Send>(&mut self, envs: Vec<E>, steps: usize, seed: u64) -> Vec<Vec<f32>> {
        let shared = Mutex::new(self.net.clone());
        let lock = || shared.lock().unwrap_or_else(|e| e.into_inner());
        let (n, gamma, entropy) = (self.n_steps.max(1), self.gamma, self.entropy_coef);
        let worker = |i: usize, mut env: E| {
            let mut rng = Rng::new(seed.wrapping_add(i as u64));
            let mut at = Progress::default();
            for _ in 0..steps.div_ceil(n) {
                let net = lock().clone();
                let act = |o: &[f32], rng: &mut Rng| vec![net.act(o, rng) as f32];
                let b = collect(&mut Discrete(&mut env), &mut at, n, act, &mut rng);
                let v = net.value.predict(&b.obs);
                let next = net.value.predict(&b.next_obs);
                let ones = vec![1.0; n];
                let (ret, adv) = vtrace(
                    &b.rewards,
                    &v,
                    &next,
                    &b.terminal,
                    &b.ends,
                    &ones,
                    gamma,
                    1.0,
                );
                let a = indices(&b.actions);
                let (mut gp, mut gv) = actor_critic_grads(
                    &net.policy,
                    Some(&net.value),
                    &b.obs,
                    &a,
                    &adv,
                    &ret,
                    entropy,
                );
                let mut net = lock();
                net.policy.apply(&mut gp);
                net.value.apply(&mut gv);
            }
            at.returns
        };
        let returns = std::thread::scope(|s| {
            let started: Vec<_> = envs
                .into_iter()
                .enumerate()
                .map(|(i, env)| {
                    let worker = &worker;
                    s.spawn(move || worker(i, env))
                })
                .collect();
            let joined = started.into_iter().map(|h| h.join());
            joined
                .map(|r| r.unwrap_or_else(|p| std::panic::resume_unwind(p)))
                .collect()
        });
        self.net = lock().clone();
        returns
    }
}

/// V-trace targets for the values, and advantages for the policy gradient. `ratios` are
/// `π(a|s) / μ(a|s)`, the learner's probability over the actor's; they are cut at 1.
/// With ratios of 1 the targets are plain n-step returns (`lambda` = 1).
pub fn vtrace(
    rewards: &[f32],
    values: &[f32],
    next_values: &[f32],
    terminal: &[bool],
    ends: &[bool],
    ratios: &[f32],
    gamma: f32,
    lambda: f32,
) -> (Vec<f32>, Vec<f32>) {
    let n = rewards.len();
    let (mut targets, mut adv) = (vec![0.0; n], vec![0.0; n]);
    // correction of the next state's value; none after the last step of an episode or batch
    let mut later = 0.0;
    for t in (0..n).rev() {
        let next = if terminal[t] { 0.0 } else { next_values[t] };
        if ends[t] {
            later = 0.0;
        }
        let rho = ratios[t].min(1.0);
        let correction =
            rho * (rewards[t] + gamma * next - values[t]) + gamma * lambda * rho * later;
        targets[t] = values[t] + correction;
        adv[t] = rho * (rewards[t] + gamma * (next + later) - values[t]);
        later = correction;
    }
    (targets, adv)
}

/// IMPALA: actors play in parallel with the policy of the previous update while the learner
/// moves on. Results depend only on the seed, not on the number of threads.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Impala {
    pub net: PolicyValue,
    /// Steps per actor and update.
    pub n_steps: usize,
    pub gamma: f32,
    pub entropy_coef: f32,
}

struct Actor<E> {
    env: E,
    at: Progress,
    rng: Rng,
}

impl Impala {
    pub fn new(obs_dim: usize, n_actions: usize, hidden: usize, lr: f32, seed: u64) -> Self {
        Impala {
            net: PolicyValue::new(obs_dim, n_actions, hidden, lr, seed),
            n_steps: 32,
            gamma: 0.99,
            entropy_coef: 0.01,
        }
    }
    /// One actor per environment. Returns the finished episodes' returns of every actor.
    pub fn learn<E: Env + Send + 'static>(
        &mut self,
        envs: Vec<E>,
        updates: usize,
        seed: u64,
    ) -> Vec<Vec<f32>> {
        let rng = Rng::new(seed);
        let mut actors: Vec<Actor<E>> = envs
            .into_iter()
            .enumerate()
            .map(|(i, env)| Actor {
                env,
                at: Progress::default(),
                rng: rng.fork(i as u64),
            })
            .collect();
        let mut behaviour = Arc::new(self.net.clone());
        let n = self.n_steps.max(1);
        for _ in 0..updates {
            let mu = Arc::clone(&behaviour);
            // the learner's current policy reaches the actors one update later
            behaviour = Arc::new(self.net.clone());
            let played = dsml_core::parallel::pool_map(actors, move |mut a| {
                let act = |o: &[f32], rng: &mut Rng| vec![mu.act(o, rng) as f32];
                let b = collect(&mut Discrete(&mut a.env), &mut a.at, n, act, &mut a.rng);
                let k = mu.policy.n_outputs();
                let logits = mu.policy.predict(&b.obs);
                let prob: Vec<f32> = logits
                    .chunks_exact(k)
                    .zip(&b.actions)
                    .map(|(l, &a)| softmax(l)[a as usize])
                    .collect();
                (a, b, prob)
            });
            actors = vec![];
            let (mut obs, mut actions, mut targets, mut adv) = (vec![], vec![], vec![], vec![]);
            for (actor, b, prob) in played {
                let k = self.net.policy.n_outputs();
                let logits = self.net.policy.predict(&b.obs);
                let a = indices(&b.actions);
                let ratio: Vec<f32> = logits
                    .chunks_exact(k)
                    .zip(a.iter().zip(&prob))
                    .map(|(l, (&a, mu))| softmax(l)[a] / mu.max(1e-8))
                    .collect();
                let v = self.net.value.predict(&b.obs);
                let next = self.net.value.predict(&b.next_obs);
                let (g, w) = vtrace(
                    &b.rewards,
                    &v,
                    &next,
                    &b.terminal,
                    &b.ends,
                    &ratio,
                    self.gamma,
                    1.0,
                );
                obs.extend(b.obs);
                actions.extend(a);
                targets.extend(g);
                adv.extend(w);
                actors.push(actor);
            }
            normalise(&mut adv);
            let net = &mut self.net;
            let (mut gp, mut gv) = actor_critic_grads(
                &net.policy,
                Some(&net.value),
                &obs,
                &actions,
                &adv,
                &targets,
                self.entropy_coef,
            );
            net.policy.apply(&mut gp);
            net.value.apply(&mut gv);
        }
        actors.into_iter().map(|a| a.at.returns).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{rollout, CartPole};

    #[test]
    fn vtrace_without_correction_is_the_n_step_return() {
        let (r, v, next) = ([1.0, 2.0, 3.0], [0.5, 0.1, 0.2], [0.1, 0.2, 4.0]);
        let (no, ends) = ([false; 3], [false; 3]);
        let (g, adv) = vtrace(&r, &v, &next, &no, &ends, &[1.0; 3], 0.5, 1.0);
        let want = 1.0 + 0.5 * (2.0 + 0.5 * (3.0 + 0.5 * 4.0));
        assert!((g[0] - want).abs() < 1e-6);
        assert!((adv[0] - (want - 0.5)).abs() < 1e-6);
        // an action the learner never takes leaves the value alone
        let (g, _) = vtrace(&r, &v, &next, &no, &ends, &[0.0, 1.0, 1.0], 0.5, 1.0);
        assert_eq!(g[0], 0.5);
    }

    fn score(net: &PolicyValue) -> f32 {
        let run = |s| {
            let mut env = CartPole::default();
            rollout(&mut env, |o| net.act_greedy(o), &mut Rng::new(s))
        };
        (0..10).map(run).sum::<f32>() / 10.0
    }

    #[test]
    fn a3c_balances_the_pole() {
        // The threads race, so every run differs: single scores spread from about 35 to the
        // full 200, with a mean of 150. Random play lasts about 20 steps.
        let run = |seed| {
            let mut agent = A3c::new(4, 2, 32, 3e-3, seed);
            agent.learn(vec![CartPole::default(); 4], 25_000, seed);
            score(&agent.net)
        };
        let scores: Vec<f32> = (0..8).map(run).collect();
        assert!(scores.iter().sum::<f32>() > 8.0 * 60.0, "{scores:?}");
    }

    #[test]
    fn impala_balances_the_pole_and_is_reproducible() {
        let train = || {
            let mut agent = Impala::new(4, 2, 32, 5e-3, 0);
            agent.learn(vec![CartPole::default(); 8], 300, 0);
            agent.net
        };
        let (a, b) = (train(), train());
        assert_eq!(a.policy.ps.tensors[0].data, b.policy.ps.tensors[0].data);
        let s = score(&a);
        assert!(s > 100.0, "{s}");
    }
}
