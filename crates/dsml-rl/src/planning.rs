//! Planning in finite MDPs: modified policy iteration on a known model, and prioritized sweeping
//! on a model learned from experience.

use crate::envs::Mdp;
use crate::nets::{argmax, max};
use crate::tabular::{eps_greedy, TdConfig};
use dsml_core::Rng;

/// Expected return of every action in `s` when `v` holds the value of each next state.
fn action_values<M: Mdp>(m: &M, s: usize, v: &[f32], gamma: f32) -> Vec<f32> {
    let value = |a: usize| {
        let all = m.outcomes(s, a);
        let q = all.iter().map(|o| {
            let next = if o.terminal { 0.0 } else { v[o.next] };
            o.prob * (o.reward + gamma * next)
        });
        q.sum()
    };
    (0..m.n_actions()).map(value).collect()
}

/// Modified policy iteration (Puterman & Shin 1978): after each greedy improvement the policy is
/// evaluated with only `sweeps` backups. One sweep is value iteration, and many sweeps are policy
/// iteration. Returns the state values and the greedy policy.
pub fn modified_policy_iteration<M: Mdp>(
    m: &M,
    gamma: f32,
    sweeps: usize,
    tol: f32,
    max_iter: usize,
) -> (Vec<f32>, Vec<usize>) {
    let n = m.n_states();
    let mut v = vec![0.0f32; n];
    let mut policy = vec![0; n];
    for _ in 0..max_iter {
        let mut delta = 0.0f32;
        let old = v.clone();
        for s in 0..n {
            let q = action_values(m, s, &old, gamma);
            policy[s] = argmax(&q);
            v[s] = q[policy[s]];
            delta = delta.max((v[s] - old[s]).abs());
        }
        if delta < tol {
            break;
        }
        for _ in 1..sweeps {
            for s in 0..n {
                v[s] = action_values(m, s, &v, gamma)[policy[s]];
            }
        }
    }
    (v, policy)
}

/// Prioritized sweeping (Moore & Atkeson 1993): learn a model from experience, and after each
/// real step back up the state-action pairs whose value would change most, working backwards from
/// surprising outcomes. `planning_steps` limits the backups per step.
/// Returns the Q-table and the return of every episode.
pub fn prioritized_sweeping<M: Mdp>(
    m: &M,
    cfg: &TdConfig,
    planning_steps: usize,
    seed: u64,
) -> (Vec<Vec<f32>>, Vec<f32>) {
    const THRESHOLD: f32 = 1e-4;
    let mut rng = Rng::new(seed);
    let (n, k) = (m.n_states(), m.n_actions());
    let mut q = vec![vec![0.0f32; k]; n];
    // visits of (next state, ends) with the summed reward, per state-action pair
    let mut seen: Vec<Vec<(usize, bool, f32, f32)>> = vec![vec![]; n * k];
    let mut before: Vec<Vec<usize>> = vec![vec![]; n];
    let mut priority = vec![0.0f32; n * k];
    let mut returns = vec![];
    let backup = |q: &[Vec<f32>], outcomes: &[(usize, bool, f32, f32)]| {
        let count: f32 = outcomes.iter().map(|o| o.2).sum();
        let total = outcomes.iter().map(|&(next, ends, c, r)| {
            let future = if ends { 0.0 } else { max(&q[next]) };
            r + c * cfg.gamma * future
        });
        total.sum::<f32>() / count
    };
    for ep in 0..cfg.episodes {
        let eps = cfg.epsilon(ep);
        let (mut s, mut total) = (m.start(), 0.0);
        for _ in 0..m.horizon() {
            let a = eps_greedy(&q[s], eps, &mut rng);
            let o = m.sample(s, a, &mut rng);
            total += o.reward;
            let sa = s * k + a;
            let known = seen[sa].iter_mut();
            match known
                .into_iter()
                .find(|e| (e.0, e.1) == (o.next, o.terminal))
            {
                Some(e) => {
                    e.2 += 1.0;
                    e.3 += o.reward;
                }
                None => {
                    seen[sa].push((o.next, o.terminal, 1.0, o.reward));
                    before[o.next].push(sa);
                }
            }
            priority[sa] = (backup(&q, &seen[sa]) - q[s][a]).abs();
            for _ in 0..planning_steps {
                let top = argmax(&priority);
                if priority[top] < THRESHOLD {
                    break;
                }
                priority[top] = 0.0;
                let (ps, pa) = (top / k, top % k);
                q[ps][pa] = backup(&q, &seen[top]);
                for &b in &before[ps] {
                    let change = (backup(&q, &seen[b]) - q[b / k][b % k]).abs();
                    priority[b] = priority[b].max(change);
                }
            }
            s = o.next;
            if o.terminal {
                break;
            }
        }
        returns.push(total);
    }
    (q, returns)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dp::value_iteration;
    use crate::env::GridWorld;
    use crate::envs::{evaluate_policy, FrozenLake};
    use crate::tabular::greedy_policy;

    #[test]
    fn modified_policy_iteration_finds_the_optimal_values() {
        let grid = GridWorld::new(4, 4, vec![5, 7]);
        let (v, _) = value_iteration(&grid, 0.95, 1e-8, 1000);
        for sweeps in [1, 5, 50] {
            let (w, _) = modified_policy_iteration(&grid, 0.95, sweeps, 1e-6, 1000);
            for s in (0..16).filter(|&s| !grid.is_terminal(s)) {
                assert!((v[s] - w[s]).abs() < 1e-3, "{sweeps} sweeps, state {s}");
            }
        }
        // the known optimum on slippery ice is a success rate of about 0.74 within 100 steps
        let lake = FrozenLake { slippery: true };
        let (_, pi) = modified_policy_iteration(&lake, 0.99, 5, 1e-7, 5000);
        let score = evaluate_policy(&lake, &pi, 4000, &mut Rng::new(0));
        assert!((0.70..0.78).contains(&score), "{score}");
    }

    #[test]
    fn prioritized_sweeping_learns_faster_than_q_learning() {
        let grid = GridWorld::new(8, 8, vec![9, 18, 27, 36, 45]);
        let cfg = TdConfig {
            episodes: 30,
            eps_start: 0.1,
            ..Default::default()
        };
        let (mut planned, mut plain) = (0.0, 0.0);
        for seed in 0..5 {
            let (q, r) = prioritized_sweeping(&grid, &cfg, 20, seed);
            planned += r.iter().sum::<f32>();
            // the shortest path is 14 steps
            let score = evaluate_policy(&grid, &greedy_policy(&q), 1, &mut Rng::new(0));
            assert!((score - 0.87).abs() < 1e-4, "{score}");
            let mut env = grid.clone();
            let algo = crate::tabular::TdAlgo::QLearning;
            let (_, r) = crate::tabular::train_td(&mut env, algo, &cfg, seed);
            plain += r.iter().sum::<f32>();
        }
        assert!(planned > plain, "{planned} vs {plain}");
    }
}
