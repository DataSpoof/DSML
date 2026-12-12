//! Multi-armed bandit algorithms.

use crate::env::Bandit;
use dsml_core::Rng;

#[derive(Clone, Copy, Debug, dsml_derive::State)]
pub enum Strategy {
    EpsilonGreedy(f64),
    Ucb1,
    Thompson,
}

/// Run `steps` pulls; returns cumulative regret after each step.
pub fn run_bandit(b: &Bandit, strategy: Strategy, steps: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    let k = b.probs.len();
    let (mut counts, mut sums) = (vec![0.0f64; k], vec![0.0f64; k]);
    let (mut alpha, mut beta) = (vec![1.0f64; k], vec![1.0f64; k]);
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
        };
        let r = b.pull(arm, &mut rng);
        counts[arm] += 1.0;
        sums[arm] += r;
        alpha[arm] += r;
        beta[arm] += 1.0 - r;
        regret += best - b.probs[arm];
        out.push(regret);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sublinear_regret() {
        let b = Bandit {
            probs: vec![0.1, 0.3, 0.5, 0.7],
        };
        for s in [
            Strategy::Ucb1,
            Strategy::Thompson,
            Strategy::EpsilonGreedy(0.05),
        ] {
            let r = run_bandit(&b, s, 5000, 1);
            let random_regret = 5000.0 * (0.7 - 0.4);
            assert!(
                *r.last().unwrap() < 0.15 * random_regret,
                "{s:?}: {}",
                r.last().unwrap()
            );
        }
    }
}
