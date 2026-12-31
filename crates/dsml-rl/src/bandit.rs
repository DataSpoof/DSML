//! Multi-armed bandit algorithms.

use crate::env::Bandit;
use crate::envs::ContextualBandit;
use dsml_core::Rng;

#[derive(Clone, Copy, Debug, dsml_derive::State)]
pub enum Strategy {
    EpsilonGreedy(f64),
    Ucb1,
    Thompson,
    /// Boltzmann exploration: arms are drawn with probability ∝ `exp(mean / temperature)`.
    Softmax(f64),
    /// Gradient bandit with a running-average baseline; the value is the step size.
    Gradient(f64),
    /// Upper confidence bound from the Bernoulli KL divergence (Garivier & Cappé 2011).
    KlUcb,
    /// EXP3 for adversarial rewards in `[0, 1]`; the value is the exploration rate γ.
    Exp3(f64),
}

/// Bernoulli KL divergence.
fn kl(p: f64, q: f64) -> f64 {
    let (p, q) = (p.clamp(1e-12, 1.0 - 1e-12), q.clamp(1e-12, 1.0 - 1e-12));
    p * (p / q).ln() + (1.0 - p) * ((1.0 - p) / (1.0 - q)).ln()
}

/// The largest mean that `n` pulls with average `mean` do not rule out at the given level.
fn kl_bound(mean: f64, n: f64, level: f64) -> f64 {
    let (mut lo, mut hi) = (mean, 1.0);
    for _ in 0..30 {
        let mid = 0.5 * (lo + hi);
        if n * kl(mean, mid) <= level {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// `exp(v)` normalised to add up to 1.
fn boltzmann(v: &[f64]) -> Vec<f64> {
    let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = v.iter().map(|x| (x - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|x| x / s).collect()
}

/// Run `steps` pulls; returns cumulative regret after each step.
pub fn run_bandit(b: &Bandit, strategy: Strategy, steps: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    let k = b.probs.len();
    let (mut counts, mut sums) = (vec![0.0f64; k], vec![0.0f64; k]);
    let (mut alpha, mut beta) = (vec![1.0f64; k], vec![1.0f64; k]);
    // log-weights of the gradient bandit and of EXP3, and the last arm probabilities
    let (mut prefs, mut probs) = (vec![0.0f64; k], vec![1.0 / k as f64; k]);
    let best = b.best();
    let mut regret = 0.0;
    let mut out = Vec::with_capacity(steps);
    for t in 0..steps {
        let arm = match strategy {
            Strategy::EpsilonGreedy(eps) => {
                if rng.next_f64() < eps || t < k {
                    if t < k {
                        t
                    } else {
                        rng.gen_range(k)
                    }
                } else {
                    (0..k)
                        .max_by(|&a, &c| (sums[a] / counts[a]).total_cmp(&(sums[c] / counts[c])))
                        .unwrap_or(0)
                }
            }
            Strategy::Ucb1 => {
                if t < k {
                    t
                } else {
                    (0..k)
                        .max_by(|&a, &c| {
                            let u = |i: usize| {
                                sums[i] / counts[i] + (2.0 * (t as f64).ln() / counts[i]).sqrt()
                            };
                            u(a).total_cmp(&u(c))
                        })
                        .unwrap_or(0)
                }
            }
            Strategy::Thompson => {
                let draws: Vec<f64> = (0..k).map(|i| rng.beta(alpha[i], beta[i])).collect();
                (0..k)
                    .max_by(|&a, &c| draws[a].total_cmp(&draws[c]))
                    .unwrap_or(0)
            }
            Strategy::Softmax(_) | Strategy::KlUcb if t < k => t,
            Strategy::Softmax(temperature) => {
                let v: Vec<f64> = (0..k).map(|i| sums[i] / counts[i] / temperature).collect();
                rng.weighted_index(&boltzmann(&v))
            }
            Strategy::KlUcb => {
                let l = (t as f64).ln();
                let level = l + 3.0 * l.max(1.0).ln();
                let u: Vec<f64> = (0..k)
                    .map(|i| kl_bound(sums[i] / counts[i], counts[i], level))
                    .collect();
                (0..k).max_by(|&a, &c| u[a].total_cmp(&u[c])).unwrap_or(0)
            }
            Strategy::Gradient(_) => {
                probs = boltzmann(&prefs);
                rng.weighted_index(&probs)
            }
            Strategy::Exp3(gamma) => {
                probs = boltzmann(&prefs);
                let mix = |p: &mut f64| *p = (1.0 - gamma) * *p + gamma / k as f64;
                probs.iter_mut().for_each(mix);
                rng.weighted_index(&probs)
            }
        };
        let r = b.pull(arm, &mut rng);
        match strategy {
            Strategy::Gradient(step) => {
                let baseline = sums.iter().sum::<f64>() / t.max(1) as f64;
                for i in 0..k {
                    let chosen = f64::from(u8::from(i == arm));
                    prefs[i] += step * (r - baseline) * (chosen - probs[i]);
                }
            }
            Strategy::Exp3(gamma) => prefs[arm] += gamma * r / probs[arm] / k as f64,
            _ => {}
        }
        counts[arm] += 1.0;
        sums[arm] += r;
        alpha[arm] += r;
        beta[arm] += 1.0 - r;
        regret += best - b.probs[arm];
        out.push(regret);
    }
    out
}

/// How a [`LinearBandit`] turns its uncertainty into exploration.
#[derive(Clone, Copy, Debug, dsml_derive::State)]
pub enum LinearStrategy {
    /// LinUCB (Li et al. 2010): mean plus α standard deviations.
    Ucb(f64),
    /// Linear Thompson sampling (Agrawal & Goyal 2013): weights drawn from the posterior, whose
    /// standard deviation is scaled by the value.
    Thompson(f64),
}

/// Contextual bandit with one ridge regression per arm.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct LinearBandit {
    pub strategy: LinearStrategy,
    dim: usize,
    /// Per arm: inverse of `I + Σ x xᵀ` (row-major) and `Σ reward · x`.
    inverse: Vec<Vec<f64>>,
    b: Vec<Vec<f64>>,
}

impl LinearBandit {
    pub fn new(arms: usize, dim: usize, strategy: LinearStrategy) -> Self {
        let mut eye = vec![0.0; dim * dim];
        (0..dim).for_each(|i| eye[i * dim + i] = 1.0);
        LinearBandit {
            strategy,
            dim,
            inverse: vec![eye; arms],
            b: vec![vec![0.0; dim]; arms],
        }
    }
    fn apply(&self, arm: usize, x: &[f64]) -> Vec<f64> {
        let dot = |r: &[f64]| r.iter().zip(x).map(|(a, b)| a * b).sum();
        self.inverse[arm].chunks_exact(self.dim).map(dot).collect()
    }
    /// The estimated weights of an arm.
    pub fn weights(&self, arm: usize) -> Vec<f64> {
        self.apply(arm, &self.b[arm])
    }
    /// Choose an arm for a context.
    pub fn select(&self, context: &[f64], rng: &mut Rng) -> usize {
        let score = |arm: usize, rng: &mut Rng| {
            let dot = |v: &[f64]| v.iter().zip(context).map(|(a, b)| a * b).sum::<f64>();
            let mean = dot(&self.weights(arm));
            let sd = dot(&self.apply(arm, context)).max(0.0).sqrt();
            match self.strategy {
                LinearStrategy::Ucb(alpha) => mean + alpha * sd,
                // context · w for w ~ N(ŵ, v² A⁻¹) is N(mean, v² sd²)
                LinearStrategy::Thompson(v) => mean + v * sd * rng.normal(),
            }
        };
        let s: Vec<f64> = (0..self.b.len()).map(|a| score(a, rng)).collect();
        (0..s.len())
            .max_by(|&a, &c| s[a].total_cmp(&s[c]))
            .unwrap_or(0)
    }
    /// Learn from the reward of a chosen arm (Sherman–Morrison update).
    pub fn update(&mut self, arm: usize, context: &[f64], reward: f64) {
        let ax = self.apply(arm, context);
        let denom = 1.0 + ax.iter().zip(context).map(|(a, b)| a * b).sum::<f64>();
        for (row, l) in self.inverse[arm].chunks_exact_mut(self.dim).zip(&ax) {
            row.iter_mut()
                .zip(&ax)
                .for_each(|(v, r)| *v -= l * r / denom);
        }
        let b = self.b[arm].iter_mut().zip(context);
        b.for_each(|(b, x)| *b += reward * x);
    }
    /// Run on standard-normal contexts; returns the cumulative regret after each step.
    pub fn run(&mut self, env: &ContextualBandit, steps: usize, rng: &mut Rng) -> Vec<f64> {
        let mut regret = 0.0;
        (0..steps)
            .map(|_| {
                let x: Vec<f64> = (0..self.dim).map(|_| rng.normal()).collect();
                let arm = self.select(&x, rng);
                let r = env.pull(arm, &x, rng);
                self.update(arm, &x, r);
                let means = (0..self.b.len()).map(|a| env.mean(a, &x));
                regret += means.fold(f64::NEG_INFINITY, f64::max) - env.mean(arm, &x);
                regret
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_bandits_learn_the_weights() {
        let mut rng = Rng::new(5);
        let env = ContextualBandit::random(5, 6, 0.3, &mut rng);
        let run = |s: Option<LinearStrategy>, rng: &mut Rng| {
            let mut b = LinearBandit::new(5, 6, s.unwrap_or(LinearStrategy::Ucb(0.0)));
            if s.is_none() {
                // choose at random
                let mut regret = 0.0;
                for _ in 0..2000 {
                    let x: Vec<f64> = (0..6).map(|_| rng.normal()).collect();
                    let best = (0..5).map(|a| env.mean(a, &x)).fold(f64::MIN, f64::max);
                    regret += best - env.mean(rng.gen_range(5), &x);
                }
                return regret;
            }
            let regret = *b.run(&env, 2000, rng).last().unwrap();
            let w = b.weights(0);
            let err = w.iter().zip(&env.weights[0]).map(|(a, b)| (a - b).abs());
            assert!(err.fold(0.0, f64::max) < 0.15);
            regret
        };
        let random = run(None, &mut rng);
        for s in [LinearStrategy::Ucb(1.0), LinearStrategy::Thompson(0.3)] {
            let regret = run(Some(s), &mut rng);
            assert!(regret < 0.05 * random, "{s:?}: {regret} vs {random}");
        }
    }
    #[test]
    fn sublinear_regret() {
        let b = Bandit {
            probs: vec![0.1, 0.3, 0.5, 0.7],
        };
        for s in [
            Strategy::Ucb1,
            Strategy::Thompson,
            Strategy::EpsilonGreedy(0.05),
            Strategy::Softmax(0.1),
            Strategy::Gradient(0.2),
            Strategy::KlUcb,
            Strategy::Exp3(0.05),
        ] {
            // single runs can settle on the second-best arm, so ten are averaged
            let last = |seed| *run_bandit(&b, s, 5000, seed).last().unwrap();
            let regret = (0..10).map(last).sum::<f64>() / 10.0;
            let random_regret = 5000.0 * (0.7 - 0.4);
            // EXP3 also has to cope with adversarial rewards, and Boltzmann exploration never
            // stops, which costs regret here
            let limit = if matches!(s, Strategy::Exp3(_) | Strategy::Softmax(_)) {
                0.25
            } else {
                0.15
            };
            assert!(regret < limit * random_regret, "{s:?}: {regret}");
        }
    }
}
