//! Model-based reinforcement learning.
//!
//! * [`dyna_q`] — Dyna-Q (Sutton 1990): tabular Q-learning plus `n` planning updates per real
//!   step, replayed from a learned deterministic model of the grid world.
//! * [`DynamicsModel`] — learned one-step models `(obs, action) → (next obs, reward)`.
//!   [`PolyDynamics`] is a ridge regression on quadratic features of `(obs, action)` that
//!   predicts the change in observation and the reward. Any other model (for example an MLP)
//!   can implement the trait.
//! * [`CemPlanner`] — model-predictive control with the cross-entropy method: at each step,
//!   sample action sequences, roll them out in the model, refit a Gaussian to the elites, run
//!   the first action, and warm-start the next step with the shifted plan.
//! * [`mbrl`] — the usual loop: collect random episodes, fit the model, act with MPC
//!   (plus exploration noise), add the new data, refit.

use crate::continuous::ContinuousEnv;
use crate::env::{Env, GridWorld};
use dsml_core::Rng;

// ---------------------------------------------------------------- Dyna-Q

/// Dyna-Q settings.
#[derive(Clone, Debug)]
pub struct DynaConfig {
    pub alpha: f32,
    pub gamma: f32,
    pub epsilon: f64,
    pub episodes: usize,
    /// Planning updates per real step (0 gives plain Q-learning).
    pub planning_steps: usize,
}

impl Default for DynaConfig {
    fn default() -> Self {
        DynaConfig {
            alpha: 0.5,
            gamma: 0.95,
            epsilon: 0.1,
            episodes: 50,
            planning_steps: 20,
        }
    }
}

fn argmax_random(q: &[f32], rng: &mut Rng) -> usize {
    let m = q.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let best: Vec<usize> = (0..q.len()).filter(|&i| q[i] == m).collect();
    best[rng.gen_range(best.len())]
}

/// Train with Dyna-Q; returns the Q-table and the return of each episode.
pub fn dyna_q(env: &mut GridWorld, cfg: &DynaConfig, seed: u64) -> (Vec<Vec<f32>>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let na = env.n_actions();
    let ns = env.n_states();
    let mut q = vec![vec![0f32; na]; ns];
    // model[s][a] = (reward, next state, terminal)
    let mut model: Vec<Vec<Option<(f32, usize, bool)>>> = vec![vec![None; na]; ns];
    let mut seen: Vec<(usize, usize)> = vec![];
    let mut returns = Vec::with_capacity(cfg.episodes);
    for _ in 0..cfg.episodes {
        env.reset(&mut rng);
        let mut s = env.state();
        let mut total = 0f32;
        loop {
            let a = if rng.next_f64() < cfg.epsilon {
                rng.gen_range(na)
            } else {
                argmax_random(&q[s], &mut rng)
            };
            let st = env.step(a, &mut rng);
            let s2 = env.state();
            let terminal = env.is_terminal(s2);
            total += st.reward;
            let target = st.reward
                + if terminal {
                    0.0
                } else {
                    cfg.gamma * q[s2].iter().copied().fold(f32::NEG_INFINITY, f32::max)
                };
            q[s][a] += cfg.alpha * (target - q[s][a]);
            if model[s][a].is_none() {
                seen.push((s, a));
            }
            model[s][a] = Some((st.reward, s2, terminal));
            for _ in 0..cfg.planning_steps {
                let (ps, pa) = seen[rng.gen_range(seen.len())];
                let (r, n2, t) = model[ps][pa].expect("seen");
                let tgt = r + if t {
                    0.0
                } else {
                    cfg.gamma * q[n2].iter().copied().fold(f32::NEG_INFINITY, f32::max)
                };
                q[ps][pa] += cfg.alpha * (tgt - q[ps][pa]);
            }
            s = s2;
            if st.done {
                break;
            }
        }
        returns.push(total);
    }
    (q, returns)
}

// ---------------------------------------------------------------- learned dynamics

/// One recorded transition.
#[derive(Clone, Debug)]
pub struct Transition {
    pub obs: Vec<f32>,
    pub action: Vec<f32>,
    pub reward: f32,
    pub next_obs: Vec<f32>,
    pub done: bool,
}

/// A learned one-step model.
pub trait DynamicsModel {
    /// Fit on all transitions collected so far.
    fn fit(&mut self, data: &[Transition]);
    /// Predict `(next observation, reward)`.
    fn predict(&self, obs: &[f32], action: &[f32]) -> (Vec<f32>, f32);
}

/// Ridge regression on quadratic features of `(obs, action)`, predicting `next_obs − obs`
/// and the reward.
#[derive(Clone, Debug)]
pub struct PolyDynamics {
    pub ridge: f64,
    /// Weights, one row per output (obs_dim deltas, then reward), each of length n_features.
    weights: Vec<Vec<f64>>,
    obs_dim: usize,
}

impl PolyDynamics {
    pub fn new(ridge: f64) -> Self {
        PolyDynamics {
            ridge,
            weights: vec![],
            obs_dim: 0,
        }
    }

    /// `[1, z, z_i z_j (i ≤ j)]` with `z = (obs, action)`.
    fn features(obs: &[f32], action: &[f32]) -> Vec<f64> {
        let z: Vec<f64> = obs.iter().chain(action).map(|&v| v as f64).collect();
        let mut f = Vec::with_capacity(1 + z.len() + z.len() * (z.len() + 1) / 2);
        f.push(1.0);
        f.extend_from_slice(&z);
        for i in 0..z.len() {
            for j in i..z.len() {
                f.push(z[i] * z[j]);
            }
        }
        f
    }

    /// Mean squared one-step error of the predicted next observation over `data`.
    pub fn obs_mse(&self, data: &[Transition]) -> f64 {
        let mut s = 0.0;
        let mut n = 0usize;
        for t in data {
            let (p, _) = self.predict(&t.obs, &t.action);
            for (a, b) in p.iter().zip(&t.next_obs) {
                s += ((a - b) as f64).powi(2);
                n += 1;
            }
        }
        s / n.max(1) as f64
    }
}

/// Solve `(A + λI) x = b` for symmetric positive-definite `A` by Cholesky.
fn ridge_solve(a: &[f64], b: &[f64], n: usize, lambda: f64) -> Vec<f64> {
    let mut l = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j] + if i == j { lambda } else { 0.0 };
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = if i == j {
                s.max(1e-12).sqrt()
            } else {
                s / l[j * n + j]
            };
        }
    }
    let mut y = vec![0f64; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * y[k];
        }
        y[i] = s / l[i * n + i];
    }
    let mut x = vec![0f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in i + 1..n {
            s -= l[k * n + i] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

impl DynamicsModel for PolyDynamics {
    fn fit(&mut self, data: &[Transition]) {
        let Some(first) = data.first() else {
            return;
        };
        self.obs_dim = first.obs.len();
        let nf = Self::features(&first.obs, &first.action).len();
        let n_out = self.obs_dim + 1;
        let mut ata = vec![0f64; nf * nf];
        let mut atb = vec![vec![0f64; nf]; n_out];
        for t in data {
            let f = Self::features(&t.obs, &t.action);
            for i in 0..nf {
                for j in 0..=i {
                    ata[i * nf + j] += f[i] * f[j];
                }
            }
            for o in 0..n_out {
                let target = if o < self.obs_dim {
                    (t.next_obs[o] - t.obs[o]) as f64
                } else {
                    t.reward as f64
                };
                for i in 0..nf {
                    atb[o][i] += f[i] * target;
                }
            }
        }
        for i in 0..nf {
            for j in 0..i {
                ata[j * nf + i] = ata[i * nf + j];
            }
        }
        self.weights = atb
            .iter()
            .map(|b| ridge_solve(&ata, b, nf, self.ridge))
            .collect();
    }

    fn predict(&self, obs: &[f32], action: &[f32]) -> (Vec<f32>, f32) {
        if self.weights.is_empty() {
            return (obs.to_vec(), 0.0);
        }
        let f = Self::features(obs, action);
        let out: Vec<f64> = self
            .weights
            .iter()
            .map(|w| w.iter().zip(&f).map(|(a, b)| a * b).sum())
            .collect();
        let next = (0..self.obs_dim).map(|i| obs[i] + out[i] as f32).collect();
        (next, out[self.obs_dim] as f32)
    }
}

// ---------------------------------------------------------------- CEM model-predictive control

/// Cross-entropy-method MPC settings.
#[derive(Clone, Debug)]
pub struct CemPlanner {
    pub horizon: usize,
    pub population: usize,
    pub elites: usize,
    pub iterations: usize,
    pub gamma: f32,
    pub init_std: f32,
    plan: Vec<f32>,
}

impl Default for CemPlanner {
    fn default() -> Self {
        CemPlanner {
            horizon: 12,
            population: 200,
            elites: 20,
            iterations: 4,
            gamma: 0.99,
            init_std: 0.6,
            plan: vec![],
        }
    }
}

fn normal(rng: &mut Rng) -> f32 {
    let u1 = rng.next_f64().max(1e-12);
    let u2 = rng.next_f64();
    ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
}

impl CemPlanner {
    /// Forget the warm-start plan (call at the start of an episode).
    pub fn reset(&mut self) {
        self.plan.clear();
    }

    /// Plan from `obs` with `model` and return the first action (in `[-1, 1]^act_dim`).
    /// `reward`, when given, replaces the model's reward prediction.
    pub fn act(
        &mut self,
        model: &dyn DynamicsModel,
        obs: &[f32],
        act_dim: usize,
        reward: Option<&dyn Fn(&[f32], &[f32], &[f32]) -> f32>,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let len = self.horizon * act_dim;
        let mut mean = if self.plan.len() == len {
            // shift the previous plan by one step
            let mut m = self.plan[act_dim..].to_vec();
            m.extend(std::iter::repeat(0.0).take(act_dim));
            m
        } else {
            vec![0f32; len]
        };
        let mut std = vec![self.init_std; len];
        let elites = self.elites.clamp(1, self.population.max(1));
        for _ in 0..self.iterations.max(1) {
            let mut scored: Vec<(f32, Vec<f32>)> = (0..self.population.max(1))
                .map(|_| {
                    let seq: Vec<f32> = (0..len)
                        .map(|i| (mean[i] + std[i] * normal(rng)).clamp(-1.0, 1.0))
                        .collect();
                    let mut o = obs.to_vec();
                    let mut ret = 0f32;
                    let mut disc = 1f32;
                    for h in 0..self.horizon {
                        let a = &seq[h * act_dim..(h + 1) * act_dim];
                        let (n, r) = model.predict(&o, a);
                        let r = match reward {
                            Some(f) => f(&o, a, &n),
                            None => r,
                        };
                        ret += disc * r;
                        disc *= self.gamma;
                        o = n;
                    }
                    (ret, seq)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            for i in 0..len {
                let m = scored[..elites].iter().map(|e| e.1[i]).sum::<f32>() / elites as f32;
                let v = scored[..elites]
                    .iter()
                    .map(|e| (e.1[i] - m).powi(2))
                    .sum::<f32>()
                    / elites as f32;
                mean[i] = m;
                std[i] = v.sqrt().max(0.02);
            }
        }
        self.plan = mean.clone();
        mean[..act_dim].to_vec()
    }
}

// ---------------------------------------------------------------- MBRL loop

/// Settings of the model-based training loop.
#[derive(Clone, Debug)]
pub struct MbrlConfig {
    pub random_episodes: usize,
    pub mpc_episodes: usize,
    /// Gaussian noise added to MPC actions while collecting data.
    pub explore_std: f32,
    pub planner: CemPlanner,
}

impl Default for MbrlConfig {
    fn default() -> Self {
        MbrlConfig {
            random_episodes: 10,
            mpc_episodes: 5,
            explore_std: 0.1,
            planner: CemPlanner::default(),
        }
    }
}

/// Collect random episodes, fit `model`, then alternate MPC episodes and refits. Returns the
/// return of every MPC episode and the collected data.
pub fn mbrl<E: ContinuousEnv, M: DynamicsModel>(
    env: &mut E,
    model: &mut M,
    cfg: &MbrlConfig,
    reward: Option<&dyn Fn(&[f32], &[f32], &[f32]) -> f32>,
    seed: u64,
) -> (Vec<f32>, Vec<Transition>) {
    let mut rng = Rng::new(seed);
    let ad = env.action_dim();
    let mut data = vec![];
    for _ in 0..cfg.random_episodes {
        let mut o = env.reset(&mut rng);
        loop {
            let a: Vec<f32> = (0..ad).map(|_| rng.uniform(-1.0, 1.0) as f32).collect();
            let st = env.step(&a, &mut rng);
            data.push(Transition {
                obs: o,
                action: a,
                reward: st.reward,
                next_obs: st.obs.clone(),
                done: st.done,
            });
            o = st.obs;
            if st.done {
                break;
            }
        }
    }
    model.fit(&data);
    let mut planner = cfg.planner.clone();
    let mut returns = vec![];
    for _ in 0..cfg.mpc_episodes {
        planner.reset();
        let mut o = env.reset(&mut rng);
        let mut total = 0f32;
        loop {
            let mut a = planner.act(model, &o, ad, reward, &mut rng);
            for v in a.iter_mut() {
                *v = (*v + cfg.explore_std * normal(&mut rng)).clamp(-1.0, 1.0);
            }
            let st = env.step(&a, &mut rng);
            total += st.reward;
            data.push(Transition {
                obs: o,
                action: a,
                reward: st.reward,
                next_obs: st.obs.clone(),
                done: st.done,
            });
            o = st.obs;
            if st.done {
                break;
            }
        }
        returns.push(total);
        model.fit(&data);
    }
    (returns, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuous::{Pendulum, PointMass};

    #[test]
    fn dyna_planning_speeds_up_learning() {
        let cfg = DynaConfig {
            episodes: 25,
            ..Default::default()
        };
        let mut sum_dyna = 0.0;
        let mut sum_q = 0.0;
        for seed in 0..5 {
            let mut env = GridWorld::new(6, 6, vec![14, 15, 21]);
            let (_, r) = dyna_q(&mut env, &cfg, seed);
            sum_dyna += r.iter().sum::<f32>();
            let mut env = GridWorld::new(6, 6, vec![14, 15, 21]);
            let (_, r) = dyna_q(
                &mut env,
                &DynaConfig {
                    planning_steps: 0,
                    ..cfg.clone()
                },
                seed,
            );
            sum_q += r.iter().sum::<f32>();
        }
        assert!(sum_dyna > sum_q, "dyna {sum_dyna} vs q-learning {sum_q}");
        // the greedy Dyna policy reaches the goal by a shortest path (10 moves on 6x6)
        let mut env = GridWorld::new(6, 6, vec![14, 15, 21]);
        let (q, _) = dyna_q(&mut env, &cfg, 1);
        let mut rng = Rng::new(0);
        env.reset(&mut rng);
        let mut steps = 0;
        loop {
            let s = env.state();
            let a = (0..4).max_by(|&a, &b| q[s][a].total_cmp(&q[s][b])).unwrap();
            let st = env.step(a, &mut rng);
            steps += 1;
            if st.done {
                assert_eq!(env.state(), env.goal());
                break;
            }
        }
        assert_eq!(steps, 10);
    }

    #[test]
    fn poly_dynamics_fits_pendulum_and_mpc_solves_point_mass() {
        // the pendulum's one-step dynamics are close to quadratic in (cos, sin, θ̇, u)
        let mut env = Pendulum::default();
        let mut rng = Rng::new(5);
        let mut data = vec![];
        for _ in 0..20 {
            let mut o = env.reset(&mut rng);
            loop {
                let a = vec![rng.uniform(-1.0, 1.0) as f32];
                let st = env.step(&a, &mut rng);
                data.push(Transition {
                    obs: o,
                    action: a,
                    reward: st.reward,
                    next_obs: st.obs.clone(),
                    done: st.done,
                });
                o = st.obs;
                if st.done {
                    break;
                }
            }
        }
        let (train, test) = data.split_at(3000);
        let mut m = PolyDynamics::new(1e-3);
        m.fit(train);
        let mse = m.obs_mse(test);
        let var: f64 = {
            let n = test.len() as f64 * 3.0;
            let mean: f64 = test
                .iter()
                .flat_map(|t| t.next_obs.iter().zip(&t.obs).map(|(a, b)| (a - b) as f64))
                .sum::<f64>()
                / n;
            test.iter()
                .flat_map(|t| t.next_obs.iter().zip(&t.obs).map(|(a, b)| (a - b) as f64))
                .map(|d| (d - mean).powi(2))
                .sum::<f64>()
                / n
        };
        assert!(
            mse < 0.05 * var,
            "one-step mse {mse} vs delta variance {var}"
        );

        // point mass: MPC on the learned model drives x to 0 and keeps it there
        let mut env = PointMass::default();
        let mut model = PolyDynamics::new(1e-4);
        let reward = |_: &[f32], _: &[f32], n: &[f32]| -n[0].abs();
        let cfg = MbrlConfig {
            random_episodes: 8,
            mpc_episodes: 6,
            explore_std: 0.0,
            planner: CemPlanner {
                horizon: 8,
                population: 100,
                ..Default::default()
            },
        };
        let (returns, _) = mbrl(&mut env, &mut model, &cfg, Some(&reward), 3);
        // random actions score about -12; a policy that heads straight to 0 scores about -1.5
        let mut rng = Rng::new(11);
        let mut random_total = 0.0;
        for _ in 0..20 {
            env.reset(&mut rng);
            loop {
                let st = env.step(&[rng.uniform(-1.0, 1.0) as f32], &mut rng);
                random_total += st.reward;
                if st.done {
                    break;
                }
            }
        }
        let random_mean = random_total / 20.0;
        let mpc_mean = returns.iter().sum::<f32>() / returns.len() as f32;
        assert!(
            mpc_mean > 0.3 * random_mean && mpc_mean > -3.0,
            "mpc {mpc_mean} vs random {random_mean} ({returns:?})"
        );
    }
}
