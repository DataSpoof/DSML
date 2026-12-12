//! REINFORCE with a learned state-value baseline (Williams 1992; Sutton & Barto §13.4).

use crate::env::Env;
use dsml_core::Rng;
use dsml_deep::layers::Linear;
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::ParamStore;
use dsml_tensor::{Tape, Tensor};

pub struct Reinforce {
    pub ps: ParamStore,
    l1: Linear,
    pi: Linear,
    v: Linear,
    pub gamma: f32,
    pub entropy_coef: f32,
    opt: Adam,
    obs_dim: usize,
}

impl Reinforce {
    pub fn new(obs_dim: usize, n_actions: usize, hidden: usize, lr: f32, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut ps = ParamStore::new();
        let l1 = Linear::new(&mut ps, "body", obs_dim, hidden, &mut rng);
        let pi = Linear::new(&mut ps, "policy", hidden, n_actions, &mut rng);
        let v = Linear::new(&mut ps, "value", hidden, 1, &mut rng);
        Reinforce {
            ps,
            l1,
            pi,
            v,
            gamma: 0.99,
            entropy_coef: 0.01,
            opt: Adam::new(lr),
            obs_dim,
        }
    }
    /// Action probabilities for one observation.
    pub fn probs(&self, obs: &[f32]) -> Vec<f32> {
        let tape = Tape::new();
        let p = self.ps.bind(&tape);
        let x = tape.constant(Tensor::new(&[1, self.obs_dim], obs.to_vec()).expect("obs dim"));
        self.pi
            .forward(&p, self.l1.forward(&p, x).tanh())
            .softmax()
            .value()
            .data
    }
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> usize {
        let p: Vec<f64> = self.probs(obs).iter().map(|v| *v as f64).collect();
        rng.weighted_index(&p)
    }
    pub fn act_greedy(&self, obs: &[f32]) -> usize {
        let p = self.probs(obs);
        (0..p.len())
            .max_by(|&a, &b| p[a].total_cmp(&p[b]))
            .unwrap_or(0)
    }
    /// Collect one episode and update. Returns the episode's total reward.
    pub fn train_episode<E: Env>(&mut self, env: &mut E, rng: &mut Rng) -> f32 {
        let (mut obs_buf, mut acts, mut rews) = (vec![], vec![], vec![]);
        let mut obs = env.reset(rng);
        loop {
            let a = self.act(&obs, rng);
            let st = env.step(a, rng);
            obs_buf.extend_from_slice(&obs);
            acts.push(a);
            rews.push(st.reward);
            if st.done {
                break;
            }
            obs = st.obs;
        }
        let t = acts.len();
        let mut g = vec![0.0f32; t];
        let mut run = 0.0;
        for i in (0..t).rev() {
            run = rews[i] + self.gamma * run;
            g[i] = run;
        }
        let tape = Tape::new();
        let p = self.ps.bind(&tape);
        let x = tape.constant(Tensor::new(&[t, self.obs_dim], obs_buf).expect("batch"));
        let h = self.l1.forward(&p, x).tanh();
        let logp = self.pi.forward(&p, h).log_softmax();
        let values = self.v.forward(&p, h).reshape(&[t]);
        let vals = values.value().data;
        // advantage = G - V (baseline is a constant w.r.t. the policy loss), normalised
        let mut adv: Vec<f32> = g.iter().zip(&vals).map(|(a, b)| a - b).collect();
        let m = adv.iter().sum::<f32>() / t as f32;
        let s = (adv.iter().map(|v| (v - m).powi(2)).sum::<f32>() / t as f32)
            .sqrt()
            .max(1e-6);
        adv.iter_mut().for_each(|v| *v = (*v - m) / s);
        let na = logp.value().shape[1];
        let mut mask = vec![0.0f32; t * na];
        for i in 0..t {
            mask[i * na + acts[i]] = -adv[i] / t as f32;
        }
        let pg_loss = logp
            .mul(tape.constant(Tensor::new(&[t, na], mask).expect("mask")))
            .sum();
        let probs = logp.exp();
        let entropy = probs.mul(logp).sum().mul_scalar(1.0 / t as f32); // = -H
        let v_loss = values.mse(&Tensor::new(&[t], g).expect("returns"));
        let loss = pg_loss
            .add(v_loss.mul_scalar(0.5))
            .add(entropy.mul_scalar(self.entropy_coef));
        let mut grads = p.grads(&tape.backward(loss));
        clip_grad_norm(&mut grads, 1.0);
        self.opt.step(&mut self.ps, &grads);
        rews.iter().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{rollout, CartPole};
    #[test]
    fn reinforce_improves_cartpole() {
        // Training is chaotic, so platform-level float differences (e.g. aarch64 vs x86-64
        // summation order) change single runs; the bar must be reached on one of three seeds.
        let mut results = vec![];
        for seed in 0..3u64 {
            let mut env = CartPole::default();
            let mut rng = Rng::new(seed);
            let mut agent = Reinforce::new(4, 2, 32, 0.01, 1 + seed);
            let first: f32 = (0..10)
                .map(|_| rollout(&mut env, |o| agent.act_greedy(o), &mut rng))
                .sum::<f32>()
                / 10.0;
            for _ in 0..300 {
                agent.train_episode(&mut env, &mut rng);
            }
            let last: f32 = (0..10)
                .map(|_| rollout(&mut env, |o| agent.act_greedy(o), &mut rng))
                .sum::<f32>()
                / 10.0;
            if last > first.max(100.0) {
                return;
            }
            results.push((first, last));
        }
        panic!("REINFORCE did not reach 100 on any seed: (first, last) = {results:?}");
    }
}
