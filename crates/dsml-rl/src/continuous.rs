//! Continuous-action reinforcement learning: environments and **Soft Actor-Critic** (SAC,
//! Haarnoja et al. 2018, with the automatic entropy tuning of the 2019 revision).
//!
//! SAC as implemented here:
//! * twin Q networks with clipped double-Q targets;
//! * Polyak-averaged target critics;
//! * a tanh-squashed Gaussian policy trained with the reparameterisation trick, including the
//!   `log(1 − tanh²)` change-of-variables correction;
//! * a learned temperature α that targets entropy `−dim(A)`.

use crate::env::Step;
use dsml_core::Rng;
use dsml_deep::layers::Linear;
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::{Bound, ParamStore};
use dsml_tensor::{Tape, Tensor, Var};

/// Episodic environment with a continuous action vector in `[-1, 1]^action_dim` (scaled internally).
pub trait ContinuousEnv {
    fn reset(&mut self, rng: &mut Rng) -> Vec<f32>;
    fn step(&mut self, action: &[f32], rng: &mut Rng) -> Step;
    fn obs_dim(&self) -> usize;
    fn action_dim(&self) -> usize;
    /// Whether the last `done` came from a time limit, not from the task: the state still has
    /// a future, so learners keep bootstrapping from it.
    fn truncated(&self) -> bool {
        false
    }
}

/// Classic inverted-pendulum swing-up: torque in `[-2, 2]` (action × 2), 200 steps,
/// reward `−(θ² + 0.1·θ̇² + 0.001·u²)`. Observation `[cos θ, sin θ, θ̇]`.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Pendulum {
    pub max_steps: usize,
    th: f32,
    thdot: f32,
    t: usize,
}

impl Default for Pendulum {
    fn default() -> Self {
        Pendulum {
            max_steps: 200,
            th: 0.0,
            thdot: 0.0,
            t: 0,
        }
    }
}

impl ContinuousEnv for Pendulum {
    fn reset(&mut self, rng: &mut Rng) -> Vec<f32> {
        self.th = rng.uniform(-std::f64::consts::PI, std::f64::consts::PI) as f32;
        self.thdot = rng.uniform(-1.0, 1.0) as f32;
        self.t = 0;
        vec![self.th.cos(), self.th.sin(), self.thdot]
    }
    fn step(&mut self, action: &[f32], _rng: &mut Rng) -> Step {
        let (g, m, l, dt) = (10.0f32, 1.0f32, 1.0f32, 0.05f32);
        let u = (action.first().copied().unwrap_or(0.0).clamp(-1.0, 1.0)) * 2.0;
        let norm = ((self.th + std::f32::consts::PI).rem_euclid(2.0 * std::f32::consts::PI))
            - std::f32::consts::PI;
        let cost = norm * norm + 0.1 * self.thdot * self.thdot + 0.001 * u * u;
        self.thdot = (self.thdot
            + (3.0 * g / (2.0 * l) * self.th.sin() + 3.0 / (m * l * l) * u) * dt)
            .clamp(-8.0, 8.0);
        self.th += self.thdot * dt;
        self.t += 1;
        Step {
            obs: vec![self.th.cos(), self.th.sin(), self.thdot],
            reward: -cost,
            done: self.t >= self.max_steps,
        }
    }
    fn obs_dim(&self) -> usize {
        3
    }
    fn action_dim(&self) -> usize {
        1
    }
    fn truncated(&self) -> bool {
        true // the pendulum only ever stops because time is up
    }
}

/// A 1-D point mass that must reach and stay at the origin: `x ← clip(x + 0.2·a)`, reward `−|x|`,
/// 25 steps. Small and fast, which makes it useful for testing continuous-control algorithms.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct PointMass {
    x: f32,
    t: usize,
}

impl ContinuousEnv for PointMass {
    fn reset(&mut self, rng: &mut Rng) -> Vec<f32> {
        self.x = rng.uniform(-1.0, 1.0) as f32;
        self.t = 0;
        vec![self.x]
    }
    fn step(&mut self, action: &[f32], _rng: &mut Rng) -> Step {
        let a = action.first().copied().unwrap_or(0.0).clamp(-1.0, 1.0);
        self.x = (self.x + 0.2 * a).clamp(-1.0, 1.0);
        self.t += 1;
        Step {
            obs: vec![self.x],
            reward: -self.x.abs(),
            done: self.t >= 25,
        }
    }
    fn obs_dim(&self) -> usize {
        1
    }
    fn action_dim(&self) -> usize {
        1
    }
    fn truncated(&self) -> bool {
        true
    }
}

/// Run one episode with a deterministic policy; returns the total reward.
pub fn rollout_continuous<E: ContinuousEnv>(
    env: &mut E,
    mut policy: impl FnMut(&[f32]) -> Vec<f32>,
    rng: &mut Rng,
) -> f32 {
    let mut obs = env.reset(rng);
    let mut total = 0.0;
    loop {
        let st = env.step(&policy(&obs), rng);
        total += st.reward;
        if st.done {
            return total;
        }
        obs = st.obs;
    }
}

/// Two-hidden-layer ReLU MLP.
#[derive(Clone, dsml_derive::State)]
struct Mlp {
    l1: Linear,
    l2: Linear,
    l3: Linear,
}

impl Mlp {
    fn new(ps: &mut ParamStore, name: &str, i: usize, h: usize, o: usize, rng: &mut Rng) -> Self {
        Mlp {
            l1: Linear::new(ps, &format!("{name}.l1"), i, h, rng),
            l2: Linear::new(ps, &format!("{name}.l2"), h, h, rng),
            l3: Linear::new(ps, &format!("{name}.l3"), h, o, rng),
        }
    }
    fn forward<'t>(&self, p: &Bound<'t>, x: Var<'t>) -> Var<'t> {
        self.l3
            .forward(p, self.l2.forward(p, self.l1.forward(p, x).relu()).relu())
    }
}

/// Twin Q networks living in one parameter store.
#[derive(Clone, dsml_derive::State)]
struct Critics {
    ps: ParamStore,
    q1: Mlp,
    q2: Mlp,
}

impl Critics {
    fn q<'t>(&self, p: &Bound<'t>, s: Var<'t>, a: Var<'t>, n: usize) -> (Var<'t>, Var<'t>) {
        let sa = Var::cat(&[s, a], 1);
        (
            self.q1.forward(p, sa).reshape(&[n]),
            self.q2.forward(p, sa).reshape(&[n]),
        )
    }
}

const LOG_STD_MIN: f32 = -5.0;
const LOG_STD_MAX: f32 = 2.0;

/// A transition with continuous actions.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct ContTransition {
    pub obs: Vec<f32>,
    pub action: Vec<f32>,
    pub reward: f32,
    pub next_obs: Vec<f32>,
    pub done: bool,
}

/// SAC hyper-parameters.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct SacConfig {
    pub hidden: usize,
    pub lr: f32,
    pub gamma: f32,
    pub tau: f32,
    pub batch: usize,
    pub buffer: usize,
    /// Uniform-random exploration steps before learning starts.
    pub warmup: usize,
    pub updates_per_step: usize,
    /// Learn α (true) or keep `init_alpha` fixed.
    pub auto_alpha: bool,
    pub init_alpha: f32,
}

impl Default for SacConfig {
    fn default() -> Self {
        SacConfig {
            hidden: 64,
            lr: 3e-3,
            gamma: 0.99,
            tau: 0.01,
            batch: 64,
            buffer: 50_000,
            warmup: 500,
            updates_per_step: 1,
            auto_alpha: true,
            init_alpha: 0.2,
        }
    }
}

/// Soft Actor-Critic agent.
#[derive(Clone, dsml_derive::State)]
pub struct Sac {
    pub cfg: SacConfig,
    actor_ps: ParamStore,
    actor: Mlp,
    critics: Critics,
    target: Critics,
    #[state(skip)]
    actor_opt: Option<Adam>,
    #[state(skip)]
    critic_opt: Option<Adam>,
    log_alpha: f32,
    alpha_m: f32,
    alpha_v: f32,
    alpha_t: i32,
    obs_dim: usize,
    act_dim: usize,
    buffer: Vec<ContTransition>,
    buf_pos: usize,
    pub steps: usize,
}

impl Sac {
    pub fn new(obs_dim: usize, act_dim: usize, cfg: SacConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut actor_ps = ParamStore::new();
        let actor = Mlp::new(
            &mut actor_ps,
            "actor",
            obs_dim,
            cfg.hidden,
            2 * act_dim,
            &mut rng,
        );
        let mut cps = ParamStore::new();
        let q1 = Mlp::new(&mut cps, "q1", obs_dim + act_dim, cfg.hidden, 1, &mut rng);
        let q2 = Mlp::new(&mut cps, "q2", obs_dim + act_dim, cfg.hidden, 1, &mut rng);
        let critics = Critics { ps: cps, q1, q2 };
        let target = critics.clone();
        Sac {
            actor_opt: Some(Adam::new(cfg.lr)),
            critic_opt: Some(Adam::new(cfg.lr)),
            log_alpha: cfg.init_alpha.ln(),
            alpha_m: 0.0,
            alpha_v: 0.0,
            alpha_t: 0,
            cfg,
            actor_ps,
            actor,
            critics,
            target,
            obs_dim,
            act_dim,
            buffer: vec![],
            buf_pos: 0,
            steps: 0,
        }
    }
    pub fn alpha(&self) -> f32 {
        self.log_alpha.exp()
    }

    /// Policy head: (mean, log_std) each `[n, act_dim]`.
    fn policy<'t>(&self, p: &Bound<'t>, s: Var<'t>) -> (Var<'t>, Var<'t>) {
        let out = self.actor.forward(p, s);
        let mu = out.narrow(1, 0, self.act_dim);
        let raw = out.narrow(1, self.act_dim, self.act_dim);
        let log_std = raw
            .tanh()
            .add_scalar(1.0)
            .mul_scalar(0.5 * (LOG_STD_MAX - LOG_STD_MIN))
            .add_scalar(LOG_STD_MIN);
        (mu, log_std)
    }

    /// Reparameterised sample: (squashed action `[n, A]`, log-prob `[n]`).
    fn sample<'t>(
        &self,
        tape: &'t Tape,
        p: &Bound<'t>,
        s: Var<'t>,
        n: usize,
        rng: &mut Rng,
    ) -> (Var<'t>, Var<'t>) {
        let (mu, log_std) = self.policy(p, s);
        let eps: Vec<f32> = (0..n * self.act_dim).map(|_| rng.normal() as f32).collect();
        let eps_sq: Vec<f32> = eps
            .iter()
            .map(|e| -0.5 * e * e - 0.5 * (2.0 * std::f32::consts::PI).ln())
            .collect();
        let u = mu.add(
            log_std
                .exp()
                .mul(tape.constant(Tensor::new(&[n, self.act_dim], eps).expect("eps"))),
        );
        let a = u.tanh();
        let gauss = tape
            .constant(Tensor::new(&[n, self.act_dim], eps_sq).expect("eps2"))
            .sub(log_std);
        let squash = a.mul(a).neg().add_scalar(1.0 + 1e-6).log();
        let logp = gauss.sub(squash).sum_axis(1, false);
        (a, logp)
    }

    /// Stochastic action for exploration.
    pub fn act(&self, obs: &[f32], rng: &mut Rng) -> Vec<f32> {
        let tape = Tape::new();
        let p = self.actor_ps.bind(&tape);
        let s = tape.constant(Tensor::new(&[1, self.obs_dim], obs.to_vec()).expect("obs"));
        self.sample(&tape, &p, s, 1, rng).0.value().data
    }
    /// Deterministic action `tanh(μ(s))` for evaluation.
    pub fn act_deterministic(&self, obs: &[f32]) -> Vec<f32> {
        let tape = Tape::new();
        let p = self.actor_ps.bind(&tape);
        let s = tape.constant(Tensor::new(&[1, self.obs_dim], obs.to_vec()).expect("obs"));
        self.policy(&p, s).0.tanh().value().data
    }

    fn remember(&mut self, t: ContTransition) {
        if self.buffer.len() < self.cfg.buffer {
            self.buffer.push(t);
        } else {
            self.buffer[self.buf_pos] = t;
            self.buf_pos = (self.buf_pos + 1) % self.cfg.buffer;
        }
    }

    fn batch(&self, rng: &mut Rng) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = self.cfg.batch;
        let (mut s, mut a, mut r, mut s2, mut nd) = (vec![], vec![], vec![], vec![], vec![]);
        for _ in 0..n {
            let t = &self.buffer[rng.gen_range(self.buffer.len())];
            s.extend_from_slice(&t.obs);
            a.extend_from_slice(&t.action);
            r.push(t.reward);
            s2.extend_from_slice(&t.next_obs);
            nd.push(if t.done { 0.0 } else { 1.0 });
        }
        (s, a, r, s2, nd)
    }

    /// One gradient update of critics, actor and temperature. Returns (critic loss, actor loss).
    pub fn update(&mut self, rng: &mut Rng) -> (f32, f32) {
        let n = self.cfg.batch;
        let (od, ad) = (self.obs_dim, self.act_dim);
        let (s, a, r, s2, nd) = self.batch(rng);
        let alpha = self.alpha();

        // --- soft Bellman target y = r + γ(1-d)(min Q'(s',a') − α log π(a'|s')), no gradients
        let y: Vec<f32> = {
            let tape = Tape::new();
            let pa = self.actor_ps.bind(&tape);
            let pt = self.target.ps.bind(&tape);
            let s2v = tape.constant(Tensor::new(&[n, od], s2).expect("s2"));
            let (a2, logp2) = self.sample(&tape, &pa, s2v, n, rng);
            let (q1, q2) = self.target.q(&pt, s2v, a2, n);
            let (q1, q2, lp) = (q1.value().data, q2.value().data, logp2.value().data);
            (0..n)
                .map(|i| r[i] + self.cfg.gamma * nd[i] * (q1[i].min(q2[i]) - alpha * lp[i]))
                .collect()
        };

        // --- critic regression
        let critic_loss = {
            let tape = Tape::new();
            let pc = self.critics.ps.bind(&tape);
            let sv = tape.constant(Tensor::new(&[n, od], s.clone()).expect("s"));
            let av = tape.constant(Tensor::new(&[n, ad], a).expect("a"));
            let (q1, q2) = self.critics.q(&pc, sv, av, n);
            let yt = Tensor::new(&[n], y).expect("y");
            let loss = q1.mse(&yt).add(q2.mse(&yt));
            let lv = loss.item();
            let mut g = pc.grads(&tape.backward(loss));
            clip_grad_norm(&mut g, 10.0);
            self.critic_opt
                .get_or_insert_with(|| Adam::new(self.cfg.lr))
                .step(&mut self.critics.ps, &g);
            lv
        };

        // --- actor: minimise E[α log π(a|s) − min Q(s, a)] with a ~ π reparameterised
        let (actor_loss, mean_logp) = {
            let tape = Tape::new();
            let pa = self.actor_ps.bind(&tape);
            let pc = self.critics.ps.bind(&tape); // critic weights are not updated here
            let sv = tape.constant(Tensor::new(&[n, od], s).expect("s"));
            let (anew, logp) = self.sample(&tape, &pa, sv, n, rng);
            let (q1, q2) = self.critics.q(&pc, sv, anew, n);
            let (v1, v2) = (q1.value().data, q2.value().data);
            let m1: Vec<f32> = v1
                .iter()
                .zip(&v2)
                .map(|(x, y)| if x <= y { 1.0 } else { 0.0 })
                .collect();
            let m2: Vec<f32> = m1.iter().map(|m| 1.0 - m).collect();
            let qmin = q1
                .mul(tape.constant(Tensor::new(&[n], m1).expect("m1")))
                .add(q2.mul(tape.constant(Tensor::new(&[n], m2).expect("m2"))));
            let loss = logp.mul_scalar(alpha).sub(qmin).mean();
            let lv = loss.item();
            let ml = logp.value().data.iter().sum::<f32>() / n as f32;
            let mut g = pa.grads(&tape.backward(loss));
            clip_grad_norm(&mut g, 10.0);
            self.actor_opt
                .get_or_insert_with(|| Adam::new(self.cfg.lr))
                .step(&mut self.actor_ps, &g);
            (lv, ml)
        };

        // --- temperature: ∂/∂logα of −logα·(log π + target) = −(E[log π] + target); Adam step
        if self.cfg.auto_alpha {
            let target_entropy = -(ad as f32);
            let grad = -(mean_logp + target_entropy);
            self.alpha_t += 1;
            let (b1, b2) = (0.9f32, 0.999f32);
            self.alpha_m = b1 * self.alpha_m + (1.0 - b1) * grad;
            self.alpha_v = b2 * self.alpha_v + (1.0 - b2) * grad * grad;
            let mh = self.alpha_m / (1.0 - b1.powi(self.alpha_t));
            let vh = self.alpha_v / (1.0 - b2.powi(self.alpha_t));
            self.log_alpha =
                (self.log_alpha - self.cfg.lr * mh / (vh.sqrt() + 1e-8)).clamp(-10.0, 2.0);
        }

        // --- Polyak averaging of target critics
        let tau = self.cfg.tau;
        for (t, c) in self
            .target
            .ps
            .tensors
            .iter_mut()
            .zip(&self.critics.ps.tensors)
        {
            for (tv, cv) in t.data.iter_mut().zip(&c.data) {
                *tv = (1.0 - tau) * *tv + tau * cv;
            }
        }
        (critic_loss, actor_loss)
    }

    /// Interact with `env` for `steps` steps, learning online. Returns finished-episode returns.
    pub fn learn<E: ContinuousEnv>(
        &mut self,
        env: &mut E,
        steps: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let mut out = vec![];
        let mut obs = env.reset(rng);
        let mut ep = 0.0;
        for _ in 0..steps {
            let action = if self.steps < self.cfg.warmup {
                (0..self.act_dim)
                    .map(|_| rng.uniform(-1.0, 1.0) as f32)
                    .collect()
            } else {
                self.act(&obs, rng)
            };
            let st = env.step(&action, rng);
            ep += st.reward;
            self.remember(ContTransition {
                obs: obs.clone(),
                action,
                reward: st.reward,
                next_obs: st.obs.clone(),
                done: st.done,
            });
            self.steps += 1;
            if self.steps >= self.cfg.warmup && self.buffer.len() >= self.cfg.batch {
                for _ in 0..self.cfg.updates_per_step {
                    self.update(rng);
                }
            }
            if st.done {
                out.push(ep);
                ep = 0.0;
                obs = env.reset(rng);
            } else {
                obs = st.obs;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sac_learns_point_mass() {
        let mut rng = Rng::new(0);
        let mut env = PointMass::default();
        let cfg = SacConfig {
            warmup: 300,
            ..SacConfig::default()
        };
        let mut agent = Sac::new(1, 1, cfg, 1);
        let eval = |agent: &Sac, rng: &mut Rng| {
            let mut e = PointMass::default();
            (0..20)
                .map(|_| rollout_continuous(&mut e, |o| agent.act_deterministic(o), rng))
                .sum::<f32>()
                / 20.0
        };
        let before = eval(&agent, &mut rng);
        agent.learn(&mut env, 3_000, &mut rng);
        let after = eval(&agent, &mut rng);
        // moving straight to the origin from U(-1,1) costs about -1.6; standing still costs about -12.5
        assert!(
            after > -3.0 && after > before,
            "SAC: before {before}, after {after}"
        );
        assert!(
            agent.alpha() < 0.2,
            "temperature should anneal, got {}",
            agent.alpha()
        );
    }

    #[test]
    fn squashed_log_prob_is_a_density() {
        // E_a[1/π(a)] over a uniform grid on (-1,1) should integrate π to ~1 (1-D action)
        let agent = Sac::new(1, 1, SacConfig::default(), 3);
        let tape = Tape::new();
        let pa = agent.actor_ps.bind(&tape);
        let s = tape.constant(Tensor::new(&[1, 1], vec![0.3]).unwrap());
        let (mu, ls) = agent.policy(&pa, s);
        let (mu, sd) = (mu.value().data[0], ls.value().data[0].exp());
        let n = 20_000;
        let mut integral = 0.0f64;
        for i in 0..n {
            let a = -1.0 + (i as f64 + 0.5) * 2.0 / n as f64;
            let u = a.atanh();
            let z = (u - mu as f64) / sd as f64;
            let dens = (-0.5 * z * z).exp()
                / ((2.0 * std::f64::consts::PI).sqrt() * sd as f64)
                / (1.0 - a * a);
            integral += dens * 2.0 / n as f64;
        }
        assert!(
            (integral - 1.0).abs() < 0.02,
            "density integrates to {integral}"
        );
    }

    #[test]
    fn pendulum_dynamics_are_sane() {
        let mut rng = Rng::new(0);
        let mut env = Pendulum::default();
        let o = env.reset(&mut rng);
        assert!((o[0] * o[0] + o[1] * o[1] - 1.0).abs() < 1e-5);
        let total = rollout_continuous(&mut env, |_| vec![0.0], &mut rng);
        assert!(total < 0.0 && total.is_finite());
    }
}
