//! Dynamic programming for MDPs with a known deterministic model.

use crate::env::GridWorld;

/// Value iteration: (state values, greedy policy).
pub fn value_iteration(
    env: &GridWorld,
    gamma: f32,
    tol: f32,
    max_iter: usize,
) -> (Vec<f32>, Vec<usize>) {
    let n = env.n_states();
    let mut v = vec![0.0f32; n];
    for _ in 0..max_iter {
        let mut delta = 0.0f32;
        for s in 0..n {
            if env.is_terminal(s) {
                continue;
            }
            let best = (0..4)
                .map(|a| {
                    let (ns, r) = env.transition(s, a);
                    r + gamma * v[ns]
                })
                .fold(f32::MIN, f32::max);
            delta = delta.max((best - v[s]).abs());
            v[s] = best;
        }
        if delta < tol {
            break;
        }
    }
    let pi = greedy(env, &v, gamma);
    (v, pi)
}

fn greedy(env: &GridWorld, v: &[f32], gamma: f32) -> Vec<usize> {
    (0..env.n_states())
        .map(|s| {
            (0..4)
                .max_by(|&a, &b| {
                    let q = |a: usize| {
                        let (ns, r) = env.transition(s, a);
                        r + gamma * v[ns]
                    };
                    q(a).total_cmp(&q(b))
                })
                .unwrap_or(0)
        })
        .collect()
}

/// Policy iteration: alternate iterative policy evaluation and greedy improvement.
pub fn policy_iteration(env: &GridWorld, gamma: f32, max_iter: usize) -> (Vec<f32>, Vec<usize>) {
    let n = env.n_states();
    let mut pi = vec![0usize; n];
    let mut v = vec![0.0f32; n];
    for _ in 0..max_iter {
        for _ in 0..500 {
            let mut delta = 0.0f32;
            for s in 0..n {
                if env.is_terminal(s) {
                    continue;
                }
                let (ns, r) = env.transition(s, pi[s]);
                let nv = r + gamma * v[ns];
                delta = delta.max((nv - v[s]).abs());
                v[s] = nv;
            }
            if delta < 1e-6 {
                break;
            }
        }
        let np = greedy(env, &v, gamma);
        if np == pi {
            break;
        }
        pi = np;
    }
    (v, pi)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vi_and_pi_agree() {
        let env = GridWorld::new(4, 4, vec![5, 7]);
        let (v1, p1) = value_iteration(&env, 0.95, 1e-8, 1000);
        let (v2, _) = policy_iteration(&env, 0.95, 100);
        assert!(v1.iter().zip(&v2).all(|(a, b)| (a - b).abs() < 1e-3));
        // following the greedy policy from start reaches the goal
        let (mut s, mut steps) = (0, 0);
        while !env.is_terminal(s) && steps < 20 {
            s = env.transition(s, p1[s]).0;
            steps += 1;
        }
        assert_eq!(s, env.goal());
        assert_eq!(steps, 6);
    }
}
