//! Learning from an expert: behaviour cloning, DAgger (Ross et al. 2011) and generative
//! adversarial imitation learning (GAIL, Ho & Ermon 2016).

use crate::env::Env;
use crate::nets::{argmax, constant, normalise, one_hot, pick, sample, softmax, Net};
use crate::off_policy::{join, Memory};
use crate::policy::{
    actor_critic_grads, clipped_weights, collect, fit_value, indices, rows, Discrete, Progress,
};
use dsml_core::Rng;
use dsml_tensor::Tensor;

/// A policy that copies recorded actions.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Imitator {
    pub net: Net,
    pub batch: usize,
}

impl Imitator {
    pub fn new(obs_dim: usize, n_actions: usize, hidden: usize, lr: f32, seed: u64) -> Self {
        Imitator {
            net: Net::new(
                &[obs_dim, hidden, hidden, n_actions],
                lr,
                &mut Rng::new(seed),
            ),
            batch: 64,
        }
    }
    pub fn act_greedy(&self, obs: &[f32]) -> usize {
        argmax(&self.net.predict(obs))
    }
    /// Behaviour cloning: predict the recorded action of each observation. Returns the loss of
    /// the last pass.
    pub fn fit(&mut self, obs: &[f32], actions: &[usize], epochs: usize, rng: &mut Rng) -> f32 {
        let d = self.net.n_inputs();
        let mut order: Vec<usize> = (0..actions.len()).collect();
        let mut loss = 0.0;
        for _ in 0..epochs {
            rng.shuffle(&mut order);
            loss = 0.0;
            for ids in order.chunks(self.batch.max(1)) {
                let a: Vec<usize> = ids.iter().map(|&i| actions[i]).collect();
                let l = self.net.train(|tape, p, net| {
                    let x = constant(tape, &[ids.len(), d], rows(obs, d, ids));
                    pick(net.forward(p, x).log_softmax(), &a).mean().neg()
                });
                loss += l * ids.len() as f32 / order.len() as f32;
            }
        }
        loss
    }
    /// Behaviour cloning on the steps in `data`.
    pub fn fit_memory(&mut self, data: &Memory, epochs: usize, rng: &mut Rng) -> f32 {
        let obs: Vec<f32> = data
            .data
            .iter()
            .flat_map(|t| t.obs.iter().copied())
            .collect();
        let a: Vec<usize> = data.data.iter().map(|t| t.action[0] as usize).collect();
        self.fit(&obs, &a, epochs, rng)
    }
    /// DAgger: play with the current policy, ask the expert what it would have done in every
    /// visited state, and train on everything collected so far. The first round follows the
    /// expert. Returns the number of questions asked.
    pub fn dagger<E: Env>(
        &mut self,
        env: &mut E,
        mut expert: impl FnMut(&[f32]) -> usize,
        rounds: usize,
        steps: usize,
        epochs: usize,
        rng: &mut Rng,
    ) -> usize {
        let (mut obs, mut answers) = (vec![], vec![]);
        for round in 0..rounds {
            let mut at = Progress::default();
            let act = |o: &[f32], _: &mut Rng| {
                let advice = expert(o);
                answers.push(advice);
                let a = if round == 0 {
                    advice
                } else {
                    self.act_greedy(o)
                };
                vec![a as f32]
            };
            let b = collect(&mut Discrete(env), &mut at, steps, act, rng);
            obs.extend(b.obs);
            self.fit(&obs, &answers, epochs, rng);
        }
        answers.len()
    }
}

/// Generative adversarial imitation: a discriminator learns to tell the expert's steps from the
/// policy's, and the policy is rewarded for fooling it. The environment's rewards are not used.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Gail {
    pub policy: Net,
    value: Net,
    discriminator: Net,
    pub gamma: f32,
    pub lambda: f32,
    pub entropy_coef: f32,
    /// Environment steps per update.
    pub batch: usize,
    /// Policy passes over each batch, with the ratio clipped as in PPO.
    pub epochs: usize,
    pub clip: f32,
}

impl Gail {
    pub fn new(obs_dim: usize, n_actions: usize, hidden: usize, lr: f32, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        Gail {
            policy: Net::new(&[obs_dim, hidden, n_actions], lr, &mut rng).scale_output(0.1),
            value: Net::new(&[obs_dim, hidden, 1], lr, &mut rng),
            discriminator: Net::new(&[obs_dim + n_actions, hidden, 1], lr, &mut rng),
            gamma: 0.97,
            lambda: 0.95,
            entropy_coef: 0.01,
            batch: 512,
            epochs: 4,
            clip: 0.2,
        }
    }
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> usize {
        sample(&softmax(&self.policy.predict(obs)), rng)
    }
    pub fn act_greedy(&self, obs: &[f32]) -> usize {
        argmax(&self.policy.predict(obs))
    }
    fn train_discriminator(&mut self, own: &[f32], expert: &[f32], rng: &mut Rng) {
        let d = self.discriminator.n_inputs();
        let half = 64;
        for _ in 0..(own.len() / d / half).max(1) {
            let mut draw = |x: &[f32]| {
                let ids: Vec<usize> = (0..half).map(|_| rng.gen_range(x.len() / d)).collect();
                rows(x, d, &ids)
            };
            let mut x = draw(expert);
            x.extend(draw(own));
            // the expert is 1; soft labels keep the reward informative
            let label = (0..2 * half).map(|i| if i < half { 0.9 } else { 0.1 });
            let label = Tensor::new(&[2 * half, 1], label.collect()).expect("one label per row");
            self.discriminator.train(|tape, p, net| {
                net.forward(p, constant(tape, &[2 * half, d], x))
                    .bce_with_logits(&label)
            });
        }
    }
    /// Imitate the expert's steps for about `total_steps` environment steps. Returns the
    /// environment's returns of the finished episodes, which the agent never sees.
    pub fn learn<E: Env>(
        &mut self,
        env: &mut E,
        expert: &Memory,
        total_steps: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let k = self.policy.n_outputs();
        let pairs = |obs: &[f32], a: &[usize]| join(obs, &one_hot(a, k), a.len());
        let (mut obs, mut actions) = (vec![], vec![]);
        for t in &expert.data {
            obs.extend_from_slice(&t.obs);
            actions.push(t.action[0] as usize);
        }
        let expert = pairs(&obs, &actions);
        let mut at = Progress::default();
        for _ in 0..total_steps.div_ceil(self.batch.max(1)) {
            let act = |o: &[f32], rng: &mut Rng| vec![self.act(o, rng) as f32];
            let mut b = collect(&mut Discrete(env), &mut at, self.batch.max(1), act, rng);
            let a = indices(&b.actions);
            let own = pairs(&b.obs, &a);
            self.train_discriminator(&own, &expert, rng);
            // log D − log(1 − D) is the discriminator's output itself. An episode's end carries
            // no reward, so ending early is neither good nor bad by itself.
            b.rewards = self.discriminator.predict(&own);
            normalise(&mut b.rewards);
            b.terminal.fill(false);
            let (adv, ret) = b.advantages(&self.value, self.gamma, self.lambda);
            let old = self.policy.predict(&b.obs);
            for _ in 0..self.epochs {
                let now = self.policy.predict(&b.obs);
                let w = clipped_weights(&now, &old, &a, &adv, self.clip);
                let e = self.entropy_coef;
                let mut g = actor_critic_grads(&self.policy, None, &b.obs, &a, &w, &ret, e).0;
                self.policy.apply(&mut g);
            }
            fit_value(&mut self.value, &b.obs, &ret, 2, 64, rng);
        }
        at.returns
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{rollout, CartPole};
    use crate::offline::record;

    /// Balances the pole for the whole episode.
    fn expert(o: &[f32]) -> usize {
        usize::from(0.1 * o[0] + 0.3 * o[1] + 3.0 * o[2] + o[3] > 0.0)
    }

    fn score(act: &dyn Fn(&[f32]) -> usize) -> f32 {
        let run = |s| rollout(&mut CartPole::default(), act, &mut Rng::new(s));
        (100..110).map(run).sum::<f32>() / 10.0
    }

    #[test]
    fn imitators_balance_the_pole_like_the_expert() {
        let full = CartPole::default().max_steps as f32;
        assert_eq!(score(&expert), full);
        let mut rng = Rng::new(0);
        let data = record(&mut CartPole::default(), 1000, |o, _| expert(o), &mut rng);
        let mut bc = Imitator::new(4, 2, 32, 3e-3, 0);
        bc.fit_memory(&data, 40, &mut rng);
        let s = score(&|o| bc.act_greedy(o));
        assert!(s > 0.8 * full, "cloning {s}");

        let mut dagger = Imitator::new(4, 2, 32, 3e-3, 0);
        dagger.dagger(&mut CartPole::default(), expert, 5, 200, 40, &mut rng);
        let s = score(&|o| dagger.act_greedy(o));
        assert!(s > 0.8 * full, "dagger {s}");
    }

    #[test]
    fn gail_learns_without_rewards() {
        let full = CartPole::default().max_steps as f32;
        let scores = dsml_core::parallel::pool_map(vec![0u64, 1], |seed| {
            let mut rng = Rng::new(seed);
            let data = record(&mut CartPole::default(), 1000, |o, _| expert(o), &mut rng);
            let mut agent = Gail::new(4, 2, 32, 5e-3, seed);
            agent.learn(&mut CartPole::default(), &data, 40_000, &mut rng);
            score(&|o| agent.act_greedy(o))
        });
        assert!(scores.iter().all(|&s| s > 0.6 * full), "{scores:?}");
    }
}
