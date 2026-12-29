//! On-policy actor-critic methods for discrete action spaces:
//!
//! * **A2C**: synchronous advantage actor-critic (Mnih et al. 2016) with n-step rollouts.
//! * **PPO**: proximal policy optimisation with the clipped surrogate objective
//!   (Schulman et al. 2017), multiple epochs over mini-batches.
//!
//! Both methods use:
//! * generalised advantage estimation (GAE, Schulman et al. 2016);
//! * a shared-body policy/value network;
//! * an entropy bonus and gradient-norm clipping.
//!
//! PPO's clipped objective `min(r·A, clip(r, 1−ε, 1+ε)·A)` has gradient `A·∇r` where the
//! unclipped branch is active and zero elsewhere. It is implemented with exactly that mask.

use crate::env::Env;
use dsml_core::Rng;
use dsml_deep::layers::Linear;
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::{Bound, ParamStore};
use dsml_tensor::{Tape, Tensor, Var};

/// Shared-body policy/value network.
#[derive(Clone, dsml_derive::State)]
pub struct ActorCritic {
    pub ps: ParamStore,
    l1: Linear,
    l2: Linear,
    pi: Linear,
    v: Linear,
    pub obs_dim: usize,
    pub n_actions: usize,
}

impl ActorCritic {
    pub fn new(obs_dim: usize, n_actions: usize, hidden: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut ps = ParamStore::new();
        let l1 = Linear::new(&mut ps, "body1", obs_dim, hidden, &mut rng);
        let l2 = Linear::new(&mut ps, "body2", hidden, hidden, &mut rng);
        let pi = Linear::new(&mut ps, "policy", hidden, n_actions, &mut rng);
        let v = Linear::new(&mut ps, "value", hidden, 1, &mut rng);
        ActorCritic {
            ps,
            l1,
            l2,
            pi,
            v,
            obs_dim,
            n_actions,
        }
    }
    /// (log-probabilities `[n, A]`, values `[n]`).
    fn forward<'t>(&self, p: &Bound<'t>, x: Var<'t>, n: usize) -> (Var<'t>, Var<'t>) {
        let h = self.l2.forward(p, self.l1.forward(p, x).tanh()).tanh();
        (
            self.pi.forward(p, h).log_softmax(),
            self.v.forward(p, h).reshape(&[n]),
        )
    }
    /// Action probabilities and the state value for one observation.
    pub fn evaluate(&self, obs: &[f32]) -> (Vec<f32>, f32) {
        let tape = Tape::new();
        let p = self.ps.bind(&tape);
        let x =
            tape.constant(Tensor::new(&[1, self.obs_dim], obs.to_vec()).expect("observation size"));
        let (lp, v) = self.forward(&p, x, 1);
        (lp.exp().value().data, v.value().data[0])
    }
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> (usize, f32, f32) {
        let (probs, v) = self.evaluate(obs);
        let p64: Vec<f64> = probs.iter().map(|&x| x as f64).collect();
        let a = rng.weighted_index(&p64);
        (a, probs[a].max(1e-12).ln(), v)
    }
    pub fn act_greedy(&self, obs: &[f32]) -> usize {
        let (p, _) = self.evaluate(obs);
        (0..p.len())
            .max_by(|&a, &b| p[a].total_cmp(&p[b]))
            .unwrap_or(0)
    }
}

/// A batch of on-policy experience with GAE advantages.
#[derive(Clone, Debug, Default)]
pub struct Rollout {
    pub obs: Vec<f32>,
    pub actions: Vec<usize>,
    pub logp: Vec<f32>,
    pub advantages: Vec<f32>,
    pub returns: Vec<f32>,
    /// Total rewards of episodes that finished during this rollout.
    pub episode_returns: Vec<f32>,
}

impl Rollout {
    pub fn len(&self) -> usize {
        self.actions.len()
    }
    pub fn is_empty(&self) -> bool {
        self.actions.is_empty()
    }
}

/// Collects rollouts from one environment, carrying the episode across calls.
pub struct Collector<E: Env> {
    pub env: E,
    obs: Vec<f32>,
    ep_return: f32,
}

impl<E: Env> Collector<E> {
    pub fn new(mut env: E, rng: &mut Rng) -> Self {
        let obs = env.reset(rng);
        Collector {
            env,
            obs,
            ep_return: 0.0,
        }
    }
    /// Run `n_steps` with the current policy and compute GAE(γ, λ) advantages.
    pub fn collect(
        &mut self,
        net: &ActorCritic,
        n_steps: usize,
        gamma: f32,
        lambda: f32,
        rng: &mut Rng,
    ) -> Rollout {
        let mut r = Rollout::default();
        let (mut rewards, mut dones, mut values) = (vec![], vec![], vec![]);
        for _ in 0..n_steps {
            let (a, lp, v) = net.act(&self.obs, rng);
            let st = self.env.step(a, rng);
            r.obs.extend_from_slice(&self.obs);
            r.actions.push(a);
            r.logp.push(lp);
            values.push(v);
            rewards.push(st.reward);
            dones.push(st.done);
            self.ep_return += st.reward;
            if st.done {
                r.episode_returns.push(self.ep_return);
                self.ep_return = 0.0;
                self.obs = self.env.reset(rng);
            } else {
                self.obs = st.obs;
            }
        }
        let last_v = net.evaluate(&self.obs).1;
        let n = r.actions.len();
        r.advantages = vec![0.0; n];
        let mut gae = 0.0f32;
        for t in (0..n).rev() {
            let next_v = if t + 1 < n { values[t + 1] } else { last_v };
            let nonterminal = if dones[t] { 0.0 } else { 1.0 };
            let delta = rewards[t] + gamma * next_v * nonterminal - values[t];
            gae = delta + gamma * lambda * nonterminal * gae;
            r.advantages[t] = gae;
        }
        r.returns = r
            .advantages
            .iter()
            .zip(&values)
            .map(|(a, v)| a + v)
            .collect();
        r
    }
}

fn normalise(v: &mut [f32]) {
    let n = v.len().max(1) as f32;
    let m = v.iter().sum::<f32>() / n;
    let s = (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / n)
        .sqrt()
        .max(1e-6);
    v.iter_mut().for_each(|x| *x = (*x - m) / s);
}

/// One policy-gradient step on the given sample indices.
/// `ppo_clip = None` gives the A2C loss, and `Some(ε)` gives PPO's clipped surrogate.
fn update(
    net: &mut ActorCritic,
    opt: &mut Adam,
    r: &Rollout,
    adv: &[f32],
    idx: &[usize],
    ppo_clip: Option<f32>,
    value_coef: f32,
    entropy_coef: f32,
    max_grad_norm: f32,
) -> (f32, f32) {
    let n = idx.len();
    let (d, na) = (net.obs_dim, net.n_actions);
    let mut xs = Vec::with_capacity(n * d);
    for &i in idx {
        xs.extend_from_slice(&r.obs[i * d..(i + 1) * d]);
    }
    let tape = Tape::new();
    let p = net.ps.bind(&tape);
    let x = tape.constant(Tensor::new(&[n, d], xs).expect("batch"));
    let (logp, values) = net.forward(&p, x, n);
    let mut onehot = vec![0.0f32; n * na];
    for (k, &i) in idx.iter().enumerate() {
        onehot[k * na + r.actions[i]] = 1.0;
    }
    let logp_a = logp
        .mul(tape.constant(Tensor::new(&[n, na], onehot).expect("onehot")))
        .sum_axis(1, false);
    let adv_b: Vec<f32> = idx.iter().map(|&i| adv[i]).collect();
    let mut clip_frac = 0.0;
    let pg = match ppo_clip {
        None => logp_a
            .mul(tape.constant(Tensor::new(&[n], adv_b).expect("adv")))
            .mean()
            .neg(),
        Some(eps) => {
            let old: Vec<f32> = idx.iter().map(|&i| -r.logp[i]).collect();
            let ratio = logp_a
                .add(tape.constant(Tensor::new(&[n], old).expect("old logp")))
                .exp();
            let rv = ratio.value().data;
            // gradient flows only where the unclipped term is the minimum
            let w: Vec<f32> = rv
                .iter()
                .zip(&adv_b)
                .map(|(&rt, &a)| {
                    let clipped = (a > 0.0 && rt > 1.0 + eps) || (a < 0.0 && rt < 1.0 - eps);
                    if clipped {
                        clip_frac += 1.0;
                        0.0
                    } else {
                        a
                    }
                })
                .collect();
            ratio
                .mul(tape.constant(Tensor::new(&[n], w).expect("weights")))
                .mean()
                .neg()
        }
    };
    let ret_b: Vec<f32> = idx.iter().map(|&i| r.returns[i]).collect();
    let v_loss = values.mse(&Tensor::new(&[n], ret_b).expect("returns"));
    let neg_entropy = logp.exp().mul(logp).sum().mul_scalar(1.0 / n as f32);
    let loss = pg
        .add(v_loss.mul_scalar(value_coef))
        .add(neg_entropy.mul_scalar(entropy_coef));
    let lv = loss.item();
    let mut grads = p.grads(&tape.backward(loss));
    clip_grad_norm(&mut grads, max_grad_norm);
    opt.step(&mut net.ps, &grads);
    (lv, clip_frac / n as f32)
}

/// Synchronous advantage actor-critic (A2C).
pub struct A2c {
    pub net: ActorCritic,
    opt: Adam,
    pub n_steps: usize,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub value_coef: f32,
    pub entropy_coef: f32,
    pub max_grad_norm: f32,
}

impl A2c {
    pub fn new(obs_dim: usize, n_actions: usize, hidden: usize, lr: f32, seed: u64) -> Self {
        A2c {
            net: ActorCritic::new(obs_dim, n_actions, hidden, seed),
            opt: Adam::new(lr),
            n_steps: 32,
            gamma: 0.99,
            gae_lambda: 0.95,
            value_coef: 0.5,
            entropy_coef: 0.01,
            max_grad_norm: 0.5,
        }
    }
    /// Train for `total_steps` environment steps; returns finished-episode returns in order.
    pub fn learn<E: Env>(
        &mut self,
        collector: &mut Collector<E>,
        total_steps: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let mut out = vec![];
        let mut done = 0;
        while done < total_steps {
            let r = collector.collect(&self.net, self.n_steps, self.gamma, self.gae_lambda, rng);
            done += r.len();
            let idx: Vec<usize> = (0..r.len()).collect();
            let mut adv = r.advantages.clone();
            normalise(&mut adv);
            update(
                &mut self.net,
                &mut self.opt,
                &r,
                &adv,
                &idx,
                None,
                self.value_coef,
                self.entropy_coef,
                self.max_grad_norm,
            );
            out.extend(r.episode_returns);
        }
        out
    }
}

/// Proximal policy optimisation (clipped surrogate).
pub struct Ppo {
    pub net: ActorCritic,
    opt: Adam,
    pub n_steps: usize,
    pub epochs: usize,
    pub minibatch: usize,
    pub clip: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub value_coef: f32,
    pub entropy_coef: f32,
    pub max_grad_norm: f32,
    /// Fraction of samples clipped in the last update (diagnostic).
    pub last_clip_fraction: f32,
}

impl Ppo {
    pub fn new(obs_dim: usize, n_actions: usize, hidden: usize, lr: f32, seed: u64) -> Self {
        Ppo {
            net: ActorCritic::new(obs_dim, n_actions, hidden, seed),
            opt: Adam::new(lr),
            n_steps: 512,
            epochs: 4,
            minibatch: 64,
            clip: 0.2,
            gamma: 0.99,
            gae_lambda: 0.95,
            value_coef: 0.5,
            entropy_coef: 0.0,
            max_grad_norm: 0.5,
            last_clip_fraction: 0.0,
        }
    }
    /// Train for `total_steps` environment steps; returns finished-episode returns in order.
    pub fn learn<E: Env>(
        &mut self,
        collector: &mut Collector<E>,
        total_steps: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let mut out = vec![];
        let mut done = 0;
        while done < total_steps {
            let r = collector.collect(&self.net, self.n_steps, self.gamma, self.gae_lambda, rng);
            done += r.len();
            let mut adv = r.advantages.clone();
            normalise(&mut adv);
            let mut idx: Vec<usize> = (0..r.len()).collect();
            for _ in 0..self.epochs {
                rng.shuffle(&mut idx);
                for chunk in idx.chunks(self.minibatch.max(1)) {
                    let (_, cf) = update(
                        &mut self.net,
                        &mut self.opt,
                        &r,
                        &adv,
                        chunk,
                        Some(self.clip),
                        self.value_coef,
                        self.entropy_coef,
                        self.max_grad_norm,
                    );
                    self.last_clip_fraction = cf;
                }
            }
            out.extend(r.episode_returns);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{rollout, CartPole};

    fn greedy_score(net: &ActorCritic, rng: &mut Rng) -> f32 {
        let mut env = CartPole::default();
        (0..10)
            .map(|_| rollout(&mut env, |o| net.act_greedy(o), rng))
            .sum::<f32>()
            / 10.0
    }

    #[test]
    fn ppo_solves_cartpole() {
        // PPO on CartPole is chaotic: rounding differences change single trajectories, and about
        // 1 seed in 4 is still below 150 of 200 after 25k steps. The mean over seeds is stable: 168
        // with a standard deviation of about 40 per seed (measured over 500 seeds); untrained
        // agents mostly score 10 to 40, now and then over 100.
        let scores = dsml_core::parallel::par_range(8, 4, |i| {
            let seed = i as u64 + 1;
            let mut rng = Rng::new(seed);
            let mut agent = Ppo::new(4, 2, 64, 3e-3, seed + 4);
            let before = greedy_score(&agent.net, &mut rng);
            let mut col = Collector::new(CartPole::default(), &mut rng);
            agent.learn(&mut col, 25_000, &mut rng);
            let after = greedy_score(&agent.net, &mut rng);
            (before, after)
        });
        // single seeds can start lucky or end badly, so only the means are compared
        let n = scores.len() as f32;
        let before = scores.iter().map(|s| s.0).sum::<f32>() / n;
        let after = scores.iter().map(|s| s.1).sum::<f32>() / n;
        assert!(
            after > 100.0 && after > before,
            "greedy scores (before, after) training: {scores:?}"
        );
    }

    #[test]
    fn a2c_improves_cartpole() {
        // One of three seeds must reach the bar (see `reinforce_improves_cartpole`).
        let mut results = vec![];
        for (seed, init) in [(5u64, 11u64), (6, 12), (7, 13)] {
            let mut rng = Rng::new(seed);
            let mut agent = A2c::new(4, 2, 64, 3e-3, init);
            let mut col = Collector::new(CartPole::default(), &mut rng);
            let eps = agent.learn(&mut col, 100_000, &mut rng);
            let early = eps.iter().take(20).sum::<f32>() / 20.0;
            let after = greedy_score(&agent.net, &mut rng);
            if after > 150.0 && after > 2.0 * early {
                return;
            }
            results.push((early, after));
        }
        panic!("A2C did not reach 150 on any seed: (early, greedy after) = {results:?}");
    }

    #[test]
    fn gae_matches_discounted_returns_when_lambda_is_one() {
        // with λ = 1 and a zero value function, advantages are plain discounted returns
        struct Fixed(usize);
        impl Env for Fixed {
            fn reset(&mut self, _: &mut Rng) -> Vec<f32> {
                self.0 = 0;
                vec![0.0]
            }
            fn step(&mut self, _: usize, _: &mut Rng) -> crate::env::Step {
                self.0 += 1;
                crate::env::Step {
                    obs: vec![0.0],
                    reward: 1.0,
                    done: self.0 == 3,
                }
            }
            fn n_actions(&self) -> usize {
                2
            }
            fn obs_dim(&self) -> usize {
                1
            }
        }
        let mut net = ActorCritic::new(1, 2, 4, 0);
        for t in net.ps.tensors.iter_mut() {
            t.data.iter_mut().for_each(|v| *v = 0.0);
        }
        let mut rng = Rng::new(0);
        let mut col = Collector::new(Fixed(0), &mut rng);
        let r = col.collect(&net, 3, 0.5, 1.0, &mut rng);
        let expect = [1.0 + 0.5 + 0.25, 1.0 + 0.5, 1.0];
        for (a, e) in r.advantages.iter().zip(expect) {
            assert!((a - e).abs() < 1e-6, "{:?}", r.advantages);
        }
        assert_eq!(r.episode_returns, vec![3.0]);
    }
}
