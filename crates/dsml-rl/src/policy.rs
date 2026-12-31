//! Policy-gradient methods beyond A2C and PPO: natural policy gradient (Kakade 2002), trust
//! region policy optimisation (TRPO, Schulman et al. 2015) and PPO for continuous actions.

use crate::continuous::ContinuousEnv;
use crate::env::{Env, Step};
use crate::nets::{
    argmax, constant, gae, minimum, normalise, pick, sample, softmax, with_gradient,
    GaussianPolicy, Net,
};
use dsml_core::Rng;
use dsml_deep::params::ParamStore;
use dsml_tensor::{Tape, Tensor};

/// A discrete environment seen as a continuous one: the first action entry is the index.
pub(crate) struct Discrete<'a, E>(pub &'a mut E);

impl<E: Env> ContinuousEnv for Discrete<'_, E> {
    fn reset(&mut self, rng: &mut Rng) -> Vec<f32> {
        self.0.reset(rng)
    }
    fn step(&mut self, action: &[f32], rng: &mut Rng) -> Step {
        self.0.step(action[0] as usize, rng)
    }
    fn obs_dim(&self) -> usize {
        self.0.obs_dim()
    }
    fn action_dim(&self) -> usize {
        1
    }
    fn truncated(&self) -> bool {
        self.0.truncated()
    }
}

/// Consecutive steps of a policy.
#[derive(Clone, Debug, Default)]
pub(crate) struct Batch {
    pub obs: Vec<f32>,
    pub actions: Vec<f32>,
    pub rewards: Vec<f32>,
    pub next_obs: Vec<f32>,
    /// No reward can follow.
    pub terminal: Vec<bool>,
    /// The episode stops here, also because of a time limit.
    pub ends: Vec<bool>,
}

impl Batch {
    pub fn len(&self) -> usize {
        self.rewards.len()
    }
    /// Normalised advantages and the returns that the value network should learn.
    pub fn advantages(&self, value: &Net, gamma: f32, lambda: f32) -> (Vec<f32>, Vec<f32>) {
        let v = value.predict(&self.obs);
        let next = value.predict(&self.next_obs);
        let mut adv = gae(
            &self.rewards,
            &v,
            &next,
            &self.terminal,
            &self.ends,
            gamma,
            lambda,
        );
        let ret = adv.iter().zip(&v).map(|(a, v)| a + v).collect();
        normalise(&mut adv);
        (adv, ret)
    }
}

/// The unfinished episode of an environment between two calls of [`collect`].
#[derive(Clone, Debug, Default)]
pub(crate) struct Progress {
    obs: Option<Vec<f32>>,
    total: f32,
    /// Returns of the finished episodes.
    pub returns: Vec<f32>,
}

/// Take `steps` steps with the policy `act`, across episode ends.
pub(crate) fn collect<E: ContinuousEnv>(
    env: &mut E,
    at: &mut Progress,
    steps: usize,
    mut act: impl FnMut(&[f32], &mut Rng) -> Vec<f32>,
    rng: &mut Rng,
) -> Batch {
    let mut b = Batch::default();
    for _ in 0..steps {
        let obs = match at.obs.take() {
            Some(o) => o,
            None => env.reset(rng),
        };
        let a = act(&obs, rng);
        let st = env.step(&a, rng);
        at.total += st.reward;
        b.obs.extend_from_slice(&obs);
        b.actions.extend_from_slice(&a);
        b.rewards.push(st.reward);
        b.next_obs.extend_from_slice(&st.obs);
        b.terminal.push(st.done && !env.truncated());
        b.ends.push(st.done);
        if st.done {
            at.returns.push(std::mem::take(&mut at.total));
        } else {
            at.obs = Some(st.obs);
        }
    }
    b
}

/// Actions stored as numbers, as indices.
pub(crate) fn indices(actions: &[f32]) -> Vec<usize> {
    actions.iter().map(|&a| a as usize).collect()
}

/// Selected rows of a flat `[n, width]` table.
pub(crate) fn rows(x: &[f32], width: usize, ids: &[usize]) -> Vec<f32> {
    ids.iter()
        .flat_map(|&i| x[i * width..(i + 1) * width].iter().copied())
        .collect()
}

/// Fit a value network on `ret` for `epochs` passes in shuffled minibatches.
pub(crate) fn fit_value(
    value: &mut Net,
    obs: &[f32],
    ret: &[f32],
    epochs: usize,
    minibatch: usize,
    rng: &mut Rng,
) {
    let d = value.n_inputs();
    let mut order: Vec<usize> = (0..ret.len()).collect();
    for _ in 0..epochs {
        rng.shuffle(&mut order);
        for ids in order.chunks(minibatch.max(1)) {
            value.fit_mse(&rows(obs, d, ids), &rows(ret, 1, ids));
        }
    }
}

/// Natural policy gradient and TRPO for discrete actions.
///
/// Both follow the gradient in the geometry of the policy's distributions: the step solves
/// `F x = g` with the Fisher matrix `F` by conjugate gradients, and its length is chosen so that
/// the policy moves by a KL divergence of `max_kl`. TRPO then shortens the step until the measured
/// divergence respects that limit and the objective improves.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct TrustRegion {
    pub policy: Net,
    pub value: Net,
    /// Check every step and shorten it if needed (TRPO), or trust it (natural gradient).
    pub line_search: bool,
    pub max_kl: f32,
    pub damping: f32,
    pub cg_iters: usize,
    pub gamma: f32,
    pub lambda: f32,
    /// Environment steps per update.
    pub batch: usize,
    pub value_epochs: usize,
}

pub(crate) fn flat(g: &[Tensor]) -> Vec<f32> {
    g.iter().flat_map(|t| t.data.iter().copied()).collect()
}

fn add_flat(ps: &mut ParamStore, v: &[f32], scale: f32) {
    let all = ps.tensors.iter_mut().flat_map(|t| t.data.iter_mut());
    all.zip(v).for_each(|(p, d)| *p += scale * d);
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| *x as f64 * *y as f64)
        .sum::<f64>() as f32
}

/// Solve `apply(x) = b` for a positive definite operator by conjugate gradients.
fn conjugate_gradient(apply: impl Fn(&[f32]) -> Vec<f32>, b: &[f32], iters: usize) -> Vec<f32> {
    let mut x = vec![0.0; b.len()];
    let (mut r, mut d) = (b.to_vec(), b.to_vec());
    let mut rr = dot(&r, &r);
    let enough = 1e-10 * rr;
    for _ in 0..iters {
        let ad = apply(&d);
        let curvature = dot(&d, &ad);
        if rr <= enough || curvature <= 0.0 {
            break;
        }
        let step = rr / curvature;
        for i in 0..x.len() {
            x[i] += step * d[i];
            r[i] -= step * ad[i];
        }
        let next = dot(&r, &r);
        let beta = next / rr;
        rr = next;
        d.iter_mut().zip(&r).for_each(|(d, r)| *d = r + beta * *d);
    }
    x
}

impl TrustRegion {
    /// Trust region policy optimisation.
    pub fn trpo(obs_dim: usize, n_actions: usize, hidden: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        TrustRegion {
            policy: Net::new(&[obs_dim, hidden, n_actions], 0.0, &mut rng).scale_output(0.1),
            value: Net::new(&[obs_dim, hidden, hidden, 1], 3e-3, &mut rng),
            line_search: true,
            max_kl: 0.01,
            damping: 0.1,
            cg_iters: 10,
            gamma: 0.99,
            lambda: 0.95,
            batch: 1024,
            value_epochs: 5,
        }
    }
    /// Natural policy gradient.
    pub fn natural_gradient(obs_dim: usize, n_actions: usize, hidden: usize, seed: u64) -> Self {
        TrustRegion {
            line_search: false,
            ..Self::trpo(obs_dim, n_actions, hidden, seed)
        }
    }
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> usize {
        sample(&softmax(&self.policy.predict(obs)), rng)
    }
    pub fn act_greedy(&self, obs: &[f32]) -> usize {
        argmax(&self.policy.predict(obs))
    }
    /// `Jᵀ g`: the gradient for the parameters, given the one for the logits.
    fn pull_back(&self, obs: &[f32], g: Vec<f32>) -> Vec<f32> {
        let tape = Tape::new();
        let p = self.policy.ps.bind(&tape);
        let d = self.policy.n_inputs();
        let x = constant(&tape, &[obs.len() / d, d], obs.to_vec());
        let loss = with_gradient(self.policy.forward(&p, x), g);
        flat(&p.grads(&tape.backward(loss)))
    }
    /// The Fisher matrix times `v`, as `Jᵀ (diag(π) − π πᵀ) J v`.
    fn fisher(&self, obs: &[f32], probs: &[f32], v: &[f32]) -> Vec<f32> {
        let k = self.policy.n_outputs();
        let n = (probs.len() / k) as f32;
        let mut g = self.policy.directional_derivative(obs, v);
        for (g, p) in g.chunks_exact_mut(k).zip(probs.chunks_exact(k)) {
            let mean: f32 = g.iter().zip(p).map(|(g, p)| g * p).sum();
            g.iter_mut()
                .zip(p)
                .for_each(|(g, p)| *g = p * (*g - mean) / n);
        }
        let mut out = self.pull_back(obs, g);
        out.iter_mut()
            .zip(v)
            .for_each(|(o, v)| *o += self.damping * v);
        out
    }
    fn probs(&self, obs: &[f32]) -> Vec<f32> {
        let k = self.policy.n_outputs();
        let out = self.policy.predict(obs);
        out.chunks_exact(k).flat_map(softmax).collect()
    }
    /// One policy step. Returns the KL divergence between the old and the new policy.
    fn update(&mut self, obs: &[f32], actions: &[usize], adv: &[f32]) -> f32 {
        let k = self.policy.n_outputs();
        let n = actions.len() as f32;
        let old = self.probs(obs);
        // of the mean of log π(a) · advantage, with respect to the logits
        let mut g = vec![0.0; old.len()];
        for (i, (&a, &w)) in actions.iter().zip(adv).enumerate() {
            for j in 0..k {
                let hit = f32::from(u8::from(j == a));
                g[i * k + j] = (hit - old[i * k + j]) * w / n;
            }
        }
        let g = self.pull_back(obs, g);
        let x = conjugate_gradient(|v| self.fisher(obs, &old, v), &g, self.cg_iters);
        // twice the divergence of the whole step x
        let gain = dot(&x, &self.fisher(obs, &old, &x));
        if !gain.is_finite() || gain <= 0.0 {
            return 0.0;
        }
        let length = (2.0 * self.max_kl / gain).sqrt();
        let start = self.policy.ps.clone();
        let attempts = if self.line_search { 10 } else { 1 };
        for t in 0..attempts {
            self.policy.ps = start.clone();
            add_flat(&mut self.policy.ps, &x, length * 0.5f32.powi(t));
            let new = self.probs(obs);
            let pairs = old.iter().zip(&new).filter(|(o, _)| **o > 0.0);
            let kl = pairs.map(|(o, p)| o * (o / p.max(1e-12)).ln()).sum::<f32>() / n;
            let better = actions
                .iter()
                .zip(adv)
                .enumerate()
                .map(|(i, (&a, w))| (new[i * k + a] / old[i * k + a].max(1e-12) - 1.0) * w)
                .sum::<f32>();
            if !self.line_search || (kl <= 1.5 * self.max_kl && better > 0.0) {
                return kl;
            }
        }
        self.policy.ps = start;
        0.0
    }
    /// Train for about `total_steps` environment steps. Returns the finished episodes' returns.
    pub fn learn<E: Env>(&mut self, env: &mut E, total_steps: usize, rng: &mut Rng) -> Vec<f32> {
        let mut at = Progress::default();
        for _ in 0..total_steps.div_ceil(self.batch.max(1)) {
            let act = |o: &[f32], rng: &mut Rng| vec![self.act(o, rng) as f32];
            let b = collect(&mut Discrete(env), &mut at, self.batch.max(1), act, rng);
            let (adv, ret) = b.advantages(&self.value, self.gamma, self.lambda);
            self.update(&b.obs, &indices(&b.actions), &adv);
            fit_value(&mut self.value, &b.obs, &ret, self.value_epochs, 64, rng);
        }
        at.returns
    }
}

/// PPO with a Gaussian policy for continuous actions.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct PpoContinuous {
    pub policy: GaussianPolicy,
    pub value: Net,
    pub gamma: f32,
    pub lambda: f32,
    pub clip: f32,
    /// Environment steps per update.
    pub batch: usize,
    pub minibatch: usize,
    pub epochs: usize,
    /// Rewards are divided by this before learning, so that values stay of moderate size.
    pub reward_scale: f32,
}

impl PpoContinuous {
    pub fn new(obs_dim: usize, action_dim: usize, hidden: usize, lr: f32, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut policy = GaussianPolicy::new(&[obs_dim, hidden, hidden, action_dim], lr, &mut rng);
        policy.net.max_grad_norm = 0.5;
        PpoContinuous {
            policy,
            value: Net::new(&[obs_dim, hidden, hidden, 1], lr, &mut rng),
            gamma: 0.99,
            lambda: 0.95,
            clip: 0.2,
            batch: 1024,
            minibatch: 64,
            epochs: 10,
            reward_scale: 1.0,
        }
    }
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> Vec<f32> {
        self.policy.act(obs, rng)
    }
    pub fn act_deterministic(&self, obs: &[f32]) -> Vec<f32> {
        self.policy.mean(obs)
    }
    /// Train for about `total_steps` environment steps. Returns the finished episodes' returns.
    pub fn learn<E: ContinuousEnv>(
        &mut self,
        env: &mut E,
        total_steps: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let (od, ad) = (env.obs_dim(), env.action_dim());
        let mut at = Progress::default();
        for _ in 0..total_steps.div_ceil(self.batch.max(1)) {
            let act = |o: &[f32], rng: &mut Rng| self.act(o, rng);
            let mut b = collect(env, &mut at, self.batch.max(1), act, rng);
            b.rewards.iter_mut().for_each(|r| *r /= self.reward_scale);
            let (adv, ret) = b.advantages(&self.value, self.gamma, self.lambda);
            let old = self.policy.log_prob(&b.obs, &b.actions);
            let mut order: Vec<usize> = (0..b.len()).collect();
            for _ in 0..self.epochs {
                rng.shuffle(&mut order);
                for ids in order.chunks(self.minibatch.max(1)) {
                    self.update(
                        &rows(&b.obs, od, ids),
                        &rows(&b.actions, ad, ids),
                        &rows(&old, 1, ids),
                        &rows(&adv, 1, ids),
                    );
                }
            }
            fit_value(
                &mut self.value,
                &b.obs,
                &ret,
                self.epochs,
                self.minibatch,
                rng,
            );
        }
        at.returns
    }
    /// One step on the clipped objective.
    pub(crate) fn update(&mut self, obs: &[f32], actions: &[f32], old: &[f32], adv: &[f32]) {
        let n = adv.len();
        let tape = Tape::new();
        let p = self.policy.net.ps.bind(&tape);
        let x = constant(&tape, &[n, obs.len() / n], obs.to_vec());
        let logp = self.policy.log_prob_var(&p, x, actions);
        let ratio = logp.sub(constant(&tape, &[n], old.to_vec())).exp();
        let limit: Vec<f32> = ratio
            .value()
            .data
            .iter()
            .zip(adv)
            .map(|(r, a)| r.clamp(1.0 - self.clip, 1.0 + self.clip) * a)
            .collect();
        let gain = ratio.mul(constant(&tape, &[n], adv.to_vec()));
        let loss = minimum(gain, constant(&tape, &[n], limit)).mean().neg();
        let mut g = p.grads(&tape.backward(loss));
        self.policy.net.apply(&mut g);
        self.policy.clamp_std();
    }
}

/// Advantages times the probability ratio of new over old policy, and 0 where the ratio has
/// left the clip range in the direction of the advantage. As weights of a policy gradient they
/// give the gradient of PPO's objective. Both policies are given as action scores per row.
pub(crate) fn clipped_weights(
    logits: &[f32],
    old: &[f32],
    actions: &[usize],
    adv: &[f32],
    clip: f32,
) -> Vec<f32> {
    let k = logits.len() / actions.len();
    let rows = logits.chunks_exact(k).zip(old.chunks_exact(k));
    rows.zip(actions.iter().zip(adv))
        .map(|((new, old), (&a, &adv))| {
            let r = softmax(new)[a] / softmax(old)[a].max(1e-8);
            let out = (adv > 0.0 && r > 1.0 + clip) || (adv < 0.0 && r < 1.0 - clip);
            if out {
                0.0
            } else {
                r * adv
            }
        })
        .collect()
}

/// Gradients of the actor-critic loss of a discrete policy: (policy, value). The second is
/// empty without a value network.
pub(crate) fn actor_critic_grads(
    policy: &Net,
    value: Option<&Net>,
    obs: &[f32],
    actions: &[usize],
    adv: &[f32],
    ret: &[f32],
    entropy_coef: f32,
) -> (Vec<Tensor>, Vec<Tensor>) {
    let n = actions.len();
    let shape = [n, policy.n_inputs()];
    let tape = Tape::new();
    let p = policy.ps.bind(&tape);
    let out = policy.forward(&p, constant(&tape, &shape, obs.to_vec()));
    let logp = out.log_softmax();
    let gain = pick(logp, actions).mul(constant(&tape, &[n], adv.to_vec()));
    let neg_entropy = logp.exp().mul(logp).sum().mul_scalar(1.0 / n as f32);
    let loss = neg_entropy.mul_scalar(entropy_coef).sub(gain.mean());
    let gp = p.grads(&tape.backward(loss));
    let Some(value) = value else {
        return (gp, vec![]);
    };
    let tape = Tape::new();
    let p = value.ps.bind(&tape);
    let v = value.forward(&p, constant(&tape, &shape, obs.to_vec()));
    let goal = Tensor::new(&[n, 1], ret.to_vec()).expect("one return per step");
    let gv = p.grads(&tape.backward(v.mse(&goal)));
    (gp, gv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuous::{rollout_continuous, PointMass};
    use crate::env::{rollout, CartPole};

    #[test]
    fn conjugate_gradient_solves_a_system() {
        let apply = |v: &[f32]| vec![4.0 * v[0] + v[1], v[0] + 3.0 * v[1]];
        let x = conjugate_gradient(apply, &[1.0, 2.0], 5);
        assert!((x[0] - 1.0 / 11.0).abs() < 1e-5 && (x[1] - 7.0 / 11.0).abs() < 1e-5);
    }

    #[test]
    fn a_step_has_the_requested_divergence() {
        let mut rng = Rng::new(0);
        let mut agent = TrustRegion::natural_gradient(3, 4, 16, 0);
        agent.policy = Net::new(&[3, 16, 4], 0.0, &mut rng);
        // small, because the step length comes from a quadratic model of the divergence
        agent.max_kl = 1e-4;
        agent.damping = 1e-3;
        let obs: Vec<f32> = (0..600).map(|_| rng.normal() as f32).collect();
        let actions: Vec<usize> = (0..200).map(|_| rng.gen_range(4)).collect();
        let adv: Vec<f32> = (0..200).map(|_| rng.normal() as f32).collect();
        let kl = agent.update(&obs, &actions, &adv);
        assert!((0.5e-4..2e-4).contains(&kl), "{kl}");
    }

    #[test]
    fn trust_region_methods_balance_the_pole() {
        let agents = vec![
            ("npg", TrustRegion::natural_gradient(4, 2, 32, 1)),
            ("trpo", TrustRegion::trpo(4, 2, 32, 1)),
        ];
        let scores = dsml_core::parallel::pool_map(agents, |(name, mut agent)| {
            let mut env = CartPole::default();
            agent.learn(&mut env, 25_000, &mut Rng::new(1));
            let run = |s| rollout(&mut env.clone(), |o| agent.act_greedy(o), &mut Rng::new(s));
            (name, (0..10).map(run).sum::<f32>() / 10.0)
        });
        assert!(scores.iter().all(|s| s.1 > 150.0), "{scores:?}");
    }

    #[test]
    fn continuous_ppo_reaches_the_origin() {
        let scores = dsml_core::parallel::pool_map(vec![0u64, 1, 2], |seed| {
            let mut agent = PpoContinuous::new(1, 1, 32, 3e-3, seed);
            agent.batch = 500;
            let mut env = PointMass::default();
            agent.learn(&mut env, 10_000, &mut Rng::new(seed));
            let mut rng = Rng::new(9);
            let mut run =
                |_| rollout_continuous(&mut env, |o| agent.act_deterministic(o), &mut rng);
            (0..20).map(&mut run).sum::<f32>() / 20.0
        });
        // random play earns about −13, and the best possible is about −1.2
        assert!(scores.iter().all(|&s| s > -2.5), "{scores:?}");
    }
}
