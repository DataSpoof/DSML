//! Tabular temporal-difference control.

use crate::env::{Env, GridWorld};
use dsml_core::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq, dsml_derive::State)]
pub enum TdAlgo {
    QLearning,
    Sarsa,
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct TdConfig {
    pub alpha: f32,
    pub gamma: f32,
    pub eps_start: f64,
    pub eps_end: f64,
    pub episodes: usize,
}
impl Default for TdConfig {
    fn default() -> Self {
        TdConfig {
            alpha: 0.5,
            gamma: 0.95,
            eps_start: 1.0,
            eps_end: 0.05,
            episodes: 500,
        }
    }
}

impl TdConfig {
    /// Exploration rate in episode `ep`: a line from `eps_start` to `eps_end`.
    pub(crate) fn epsilon(&self, ep: usize) -> f64 {
        let frac = ep as f64 / self.episodes.max(1) as f64;
        self.eps_start + (self.eps_end - self.eps_start) * frac
    }
}

pub(crate) fn eps_greedy(q: &[f32], eps: f64, rng: &mut Rng) -> usize {
    if rng.next_f64() < eps {
        rng.gen_range(q.len())
    } else {
        (0..q.len())
            .max_by(|&a, &b| q[a].total_cmp(&q[b]))
            .unwrap_or(0)
    }
}

/// Train a Q-table on a grid world; returns (Q [states × actions], episode returns).
pub fn train_td(
    env: &mut GridWorld,
    algo: TdAlgo,
    cfg: &TdConfig,
    seed: u64,
) -> (Vec<Vec<f32>>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let na = env.n_actions();
    let mut q = vec![vec![0.0f32; na]; env.n_states()];
    let mut returns = vec![];
    for ep in 0..cfg.episodes {
        let eps = cfg.epsilon(ep);
        env.reset(&mut rng);
        let mut s = env.state();
        let mut a = eps_greedy(&q[s], eps, &mut rng);
        let mut total = 0.0;
        loop {
            let st = env.step(a, &mut rng);
            let ns = env.state();
            total += st.reward;
            let na_ = eps_greedy(&q[ns], eps, &mut rng);
            let next = if st.done && env.is_terminal(ns) {
                0.0
            } else {
                match algo {
                    TdAlgo::QLearning => q[ns].iter().cloned().fold(f32::MIN, f32::max),
                    TdAlgo::Sarsa => q[ns][na_],
                }
            };
            q[s][a] += cfg.alpha * (st.reward + cfg.gamma * next - q[s][a]);
            if st.done {
                break;
            }
            s = ns;
            a = na_;
        }
        returns.push(total);
    }
    (q, returns)
}

/// Greedy policy from a Q-table.
pub fn greedy_policy(q: &[Vec<f32>]) -> Vec<usize> {
    q.iter()
        .map(|r| {
            (0..r.len())
                .max_by(|&a, &b| r[a].total_cmp(&r[b]))
                .unwrap_or(0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q_learning_and_sarsa_solve_gridworld() {
        for algo in [TdAlgo::QLearning, TdAlgo::Sarsa] {
            let mut env = GridWorld::new(4, 4, vec![5, 7]);
            let (q, rets) = train_td(&mut env, algo, &TdConfig::default(), 3);
            let pi = greedy_policy(&q);
            let (mut s, mut steps) = (0, 0);
            while !env.is_terminal(s) && steps < 30 {
                s = env.transition(s, pi[s]).0;
                steps += 1;
            }
            assert_eq!(s, env.goal(), "{algo:?}");
            let late: f32 = rets[rets.len() - 50..].iter().sum::<f32>() / 50.0;
            assert!(late > 0.5, "{algo:?}: {late}");
        }
    }
}
