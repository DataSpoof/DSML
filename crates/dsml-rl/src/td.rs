//! More tabular learning on any [`Mdp`]: Monte Carlo control, TD(λ), Expected SARSA, Double
//! Q-learning, n-step SARSA, SARSA(λ), Watkins's Q(λ) and least-squares policy iteration.
//!
//! The control methods use [`TdConfig`] and return the Q-table and the return of every episode.

use crate::envs::{Mdp, Outcome};
use crate::nets::{argmax, max};
use crate::tabular::{eps_greedy, TdConfig};
use dsml_core::Rng;

type QTable = Vec<Vec<f32>>;

fn table<M: Mdp>(m: &M) -> QTable {
    vec![vec![0.0; m.n_actions()]; m.n_states()]
}

/// Every-visit Monte Carlo control with an ε-greedy policy: values move towards complete returns.
pub fn monte_carlo_control<M: Mdp>(m: &M, cfg: &TdConfig, seed: u64) -> (QTable, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let mut q = table(m);
    let mut visits = table(m);
    let mut returns = vec![];
    for ep in 0..cfg.episodes {
        let eps = cfg.epsilon(ep);
        let mut s = m.start();
        let mut path = vec![];
        for _ in 0..m.horizon() {
            let a = eps_greedy(&q[s], eps, &mut rng);
            let o = m.sample(s, a, &mut rng);
            path.push((s, a, o.reward));
            s = o.next;
            if o.terminal {
                break;
            }
        }
        returns.push(path.iter().map(|p| p.2).sum());
        let mut g = 0.0;
        for &(s, a, r) in path.iter().rev() {
            g = r + cfg.gamma * g;
            visits[s][a] += 1.0;
            // sample average at first, later a constant step, because the policy keeps changing
            let step = (1.0 / visits[s][a]).max(0.1 * cfg.alpha);
            q[s][a] += step * (g - q[s][a]);
        }
    }
    (q, returns)
}

/// TD(λ) prediction with accumulating traces: the state values of a fixed policy.
/// `lambda = 0` is TD(0), and `lambda = 1` is Monte Carlo.
pub fn td_lambda<M: Mdp>(
    m: &M,
    policy: &[usize],
    lambda: f32,
    cfg: &TdConfig,
    seed: u64,
) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut v = vec![0.0f32; m.n_states()];
    for ep in 0..cfg.episodes {
        // a decaying step removes the noise that a constant one leaves behind
        let alpha = cfg.alpha / (1.0 + 20.0 * ep as f32 / cfg.episodes as f32);
        let mut trace = vec![0.0f32; v.len()];
        let mut s = m.start();
        for _ in 0..m.horizon() {
            let o = m.sample(s, policy[s], &mut rng);
            let next = if o.terminal { 0.0 } else { v[o.next] };
            let delta = o.reward + cfg.gamma * next - v[s];
            trace[s] += 1.0;
            for (v, e) in v.iter_mut().zip(trace.iter_mut()) {
                *v += alpha * delta * *e;
                *e *= cfg.gamma * lambda;
            }
            s = o.next;
            if o.terminal {
                break;
            }
        }
    }
    v
}

/// Expected SARSA: bootstraps from the average value under the ε-greedy policy, which removes the
/// noise of SARSA's sampled next action.
pub fn expected_sarsa<M: Mdp>(m: &M, cfg: &TdConfig, seed: u64) -> (QTable, Vec<f32>) {
    one_step(m, cfg, seed, |q, next, eps, _| {
        let mean = q[next].iter().sum::<f32>() / q[next].len() as f32;
        eps * mean + (1.0 - eps) * max(&q[next])
    })
}

/// One-step control where `target` gives the value of the next state.
fn one_step<M: Mdp>(
    m: &M,
    cfg: &TdConfig,
    seed: u64,
    target: impl Fn(&QTable, usize, f32, &mut Rng) -> f32,
) -> (QTable, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let mut q = table(m);
    let mut returns = vec![];
    for ep in 0..cfg.episodes {
        let eps = cfg.epsilon(ep);
        let (mut s, mut total) = (m.start(), 0.0);
        for _ in 0..m.horizon() {
            let a = eps_greedy(&q[s], eps, &mut rng);
            let o = m.sample(s, a, &mut rng);
            total += o.reward;
            let next = if o.terminal {
                0.0
            } else {
                target(&q, o.next, eps as f32, &mut rng)
            };
            q[s][a] += cfg.alpha * (o.reward + cfg.gamma * next - q[s][a]);
            s = o.next;
            if o.terminal {
                break;
            }
        }
        returns.push(total);
    }
    (q, returns)
}

/// Double Q-learning (van Hasselt 2010): one table chooses the best next action and the other
/// one values it, which removes the upward bias of the maximum. Returns the mean of both tables.
pub fn double_q_learning<M: Mdp>(m: &M, cfg: &TdConfig, seed: u64) -> (QTable, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let mut q = [table(m), table(m)];
    let mean = |q: &[QTable; 2], s: usize| -> Vec<f32> {
        let both = q[0][s].iter().zip(&q[1][s]);
        both.map(|(a, b)| 0.5 * (a + b)).collect()
    };
    let mut returns = vec![];
    for ep in 0..cfg.episodes {
        let eps = cfg.epsilon(ep);
        let (mut s, mut total) = (m.start(), 0.0);
        for _ in 0..m.horizon() {
            let a = eps_greedy(&mean(&q, s), eps, &mut rng);
            let o = m.sample(s, a, &mut rng);
            total += o.reward;
            let learner = rng.gen_range(2);
            let next = if o.terminal {
                0.0
            } else {
                q[1 - learner][o.next][argmax(&q[learner][o.next])]
            };
            let old = q[learner][s][a];
            q[learner][s][a] += cfg.alpha * (o.reward + cfg.gamma * next - old);
            s = o.next;
            if o.terminal {
                break;
            }
        }
        returns.push(total);
    }
    ((0..m.n_states()).map(|s| mean(&q, s)).collect(), returns)
}

/// n-step SARSA: the target is `n` sampled rewards plus the value of the state-action pair after
/// them.
pub fn n_step_sarsa<M: Mdp>(m: &M, n: usize, cfg: &TdConfig, seed: u64) -> (QTable, Vec<f32>) {
    let n = n.max(1);
    let mut rng = Rng::new(seed);
    let mut q = table(m);
    let mut returns = vec![];
    for ep in 0..cfg.episodes {
        let eps = cfg.epsilon(ep);
        let mut s = m.start();
        let mut a = eps_greedy(&q[s], eps, &mut rng);
        let mut path: Vec<(usize, usize, f32)> = vec![];
        // update the pair at `t` from the rewards after it, and `tail` beyond the last one
        let update = |q: &mut QTable, path: &[(usize, usize, f32)], t: usize, tail: f32| {
            let g = path[t..]
                .iter()
                .rev()
                .fold(tail, |g, p| p.2 + cfg.gamma * g);
            let (s, a, _) = path[t];
            q[s][a] += cfg.alpha * (g - q[s][a]);
        };
        let mut tail = 0.0;
        for _ in 0..m.horizon() {
            let o = m.sample(s, a, &mut rng);
            path.push((s, a, o.reward));
            let next = eps_greedy(&q[o.next], eps, &mut rng);
            tail = if o.terminal { 0.0 } else { q[o.next][next] };
            if path.len() >= n {
                let t = path.len() - n;
                update(&mut q, &path, t, tail);
            }
            (s, a) = (o.next, next);
            if o.terminal {
                break;
            }
        }
        for t in (path.len() + 1).saturating_sub(n)..path.len() {
            update(&mut q, &path, t, tail);
        }
        returns.push(path.iter().map(|p| p.2).sum());
    }
    (q, returns)
}

/// SARSA(λ) with replacing traces.
pub fn sarsa_lambda<M: Mdp>(m: &M, lambda: f32, cfg: &TdConfig, seed: u64) -> (QTable, Vec<f32>) {
    with_traces(m, lambda, cfg, seed, false)
}

/// Watkins's Q(λ): Q-learning with traces that are cut after every exploratory action.
pub fn watkins_q_lambda<M: Mdp>(
    m: &M,
    lambda: f32,
    cfg: &TdConfig,
    seed: u64,
) -> (QTable, Vec<f32>) {
    with_traces(m, lambda, cfg, seed, true)
}

fn with_traces<M: Mdp>(
    m: &M,
    lambda: f32,
    cfg: &TdConfig,
    seed: u64,
    greedy_target: bool,
) -> (QTable, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let mut q = table(m);
    let mut returns = vec![];
    for ep in 0..cfg.episodes {
        let eps = cfg.epsilon(ep);
        let mut s = m.start();
        let mut a = eps_greedy(&q[s], eps, &mut rng);
        // the pairs with a trace that still matters
        let mut traces: Vec<(usize, usize, f32)> = vec![];
        let mut total = 0.0;
        for _ in 0..m.horizon() {
            let o = m.sample(s, a, &mut rng);
            total += o.reward;
            let next = eps_greedy(&q[o.next], eps, &mut rng);
            let best = max(&q[o.next]);
            let value = match (o.terminal, greedy_target) {
                (true, _) => 0.0,
                (false, true) => best,
                (false, false) => q[o.next][next],
            };
            let delta = o.reward + cfg.gamma * value - q[s][a];
            traces.retain(|e| (e.0, e.1) != (s, a) && e.2 > 1e-4);
            traces.push((s, a, 1.0));
            for (s, a, e) in traces.iter_mut() {
                q[*s][*a] += cfg.alpha * delta * *e;
                *e *= cfg.gamma * lambda;
            }
            // compared before the update: did the policy follow the greedy action?
            if greedy_target && q[o.next][next] < max(&q[o.next]) {
                traces.clear();
            }
            (s, a) = (o.next, next);
            if o.terminal {
                break;
            }
        }
        returns.push(total);
    }
    (q, returns)
}

/// A recorded step of a finite MDP: state, action and what followed.
pub type Sampled = (usize, usize, Outcome);

/// Collect steps with uniformly random actions.
pub fn random_steps<M: Mdp>(m: &M, steps: usize, rng: &mut Rng) -> Vec<Sampled> {
    let (mut s, mut t) = (m.start(), 0);
    (0..steps)
        .map(|_| {
            let a = rng.gen_range(m.n_actions());
            let o = m.sample(s, a, rng);
            let step = (s, a, o);
            t += 1;
            let end = o.terminal || t >= m.horizon();
            (s, t) = if end { (m.start(), 0) } else { (o.next, t) };
            step
        })
        .collect()
}

/// Least-squares policy iteration (Lagoudakis & Parr 2003) with linear action values
/// `Q(s, a) = features(s, a) · w`. It learns from recorded steps alone, without a step size.
/// Returns the weights.
pub fn lspi(
    data: &[Sampled],
    n_actions: usize,
    dim: usize,
    features: impl Fn(usize, usize) -> Vec<f64>,
    gamma: f64,
    max_iter: usize,
) -> Vec<f64> {
    let mut w = vec![0.0; dim];
    let dot = |x: &[f64], w: &[f64]| x.iter().zip(w).map(|(a, b)| a * b).sum::<f64>();
    for _ in 0..max_iter {
        // LSTDQ: solve Σ φ (φ − γ φ')ᵀ w = Σ φ r, slightly regularised
        let mut a = vec![0.0; dim * dim];
        (0..dim).for_each(|i| a[i * dim + i] = 1e-4);
        let mut b = vec![0.0; dim];
        for (s, act, o) in data {
            let phi = features(*s, *act);
            let mut diff = phi.clone();
            if !o.terminal {
                let next = (0..n_actions).map(|a| features(o.next, a));
                let best = next.max_by(|x, y| dot(x, &w).total_cmp(&dot(y, &w)));
                for (d, n) in diff.iter_mut().zip(best.unwrap_or_default()) {
                    *d -= gamma * n;
                }
            }
            for (i, p) in phi.iter().enumerate().filter(|(_, p)| **p != 0.0) {
                let row = a[i * dim..(i + 1) * dim].iter_mut();
                row.zip(&diff).for_each(|(v, d)| *v += p * d);
                b[i] += p * o.reward as f64;
            }
        }
        let next = solve(a, b);
        let change = next.iter().zip(&w).map(|(x, y)| (x - y).abs());
        let done = change.fold(0.0, f64::max) < 1e-6;
        w = next;
        if done {
            break;
        }
    }
    w
}

/// Solve a dense system by elimination with row pivoting.
fn solve(mut a: Vec<f64>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n)
            .max_by(|&i, &j| a[i * n + c].abs().total_cmp(&a[j * n + c].abs()))
            .unwrap_or(c);
        if a[p * n + c] == 0.0 {
            continue;
        }
        if p != c {
            (0..n).for_each(|k| a.swap(p * n + k, c * n + k));
            b.swap(p, c);
        }
        let (top, rest) = a.split_at_mut((c + 1) * n);
        let pivot = &top[c * n..];
        for (r, row) in rest.chunks_exact_mut(n).enumerate() {
            let f = row[c] / pivot[c];
            if f != 0.0 {
                (c..n).for_each(|k| row[k] -= f * pivot[k]);
                b[c + 1 + r] -= f * b[c];
            }
        }
    }
    for c in (0..n).rev() {
        let known: f64 = (c + 1..n).map(|k| a[c * n + k] * b[k]).sum();
        let d = a[c * n + c];
        b[c] = if d == 0.0 { 0.0 } else { (b[c] - known) / d };
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::GridWorld;
    use crate::envs::{evaluate_policy, CliffWalking, FrozenLake};
    use crate::planning::modified_policy_iteration;
    use crate::tabular::greedy_policy;

    #[test]
    fn every_control_method_finds_a_shortest_path() {
        let grid = GridWorld::new(4, 4, vec![5, 7]);
        let cfg = TdConfig {
            alpha: 0.3,
            ..Default::default()
        };
        type Learn = fn(&GridWorld, &TdConfig, u64) -> (QTable, Vec<f32>);
        let all: [(&str, Learn); 6] = [
            ("monte carlo", monte_carlo_control),
            ("expected sarsa", expected_sarsa),
            ("double q", double_q_learning),
            ("n-step sarsa", |m, c, s| n_step_sarsa(m, 4, c, s)),
            ("sarsa(λ)", |m, c, s| sarsa_lambda(m, 0.8, c, s)),
            ("q(λ)", |m, c, s| watkins_q_lambda(m, 0.8, c, s)),
        ];
        for (name, learn) in all {
            let solved = (0..5).filter(|&seed| {
                let (q, _) = learn(&grid, &cfg, seed);
                let score = evaluate_policy(&grid, &greedy_policy(&q), 1, &mut Rng::new(0));
                // six steps: five cost 0.01, and the last one pays 1
                (score - 0.95).abs() < 1e-4
            });
            // exploration sometimes ends with a detour
            let solved = solved.count();
            assert!(solved >= 3, "{name}: {solved} of 5");
        }
    }

    #[test]
    fn on_policy_learning_avoids_the_cliff() {
        // Sutton & Barto, example 6.6: with ε = 0.1 the on-policy method earns more while
        // learning, and the off-policy one learns the shortest path along the edge
        let cfg = TdConfig {
            alpha: 0.5,
            gamma: 1.0,
            eps_start: 0.1,
            eps_end: 0.1,
            episodes: 500,
        };
        let late = |r: Vec<f32>| r[250..].iter().sum::<f32>() / 250.0;
        let (_, on) = expected_sarsa(&CliffWalking {}, &cfg, 1);
        let (q, off) = watkins_q_lambda(&CliffWalking {}, 0.0, &cfg, 1);
        let (on, off) = (late(on), late(off));
        assert!(on > off + 5.0, "{on} vs {off}");
        let path = evaluate_policy(&CliffWalking {}, &greedy_policy(&q), 1, &mut Rng::new(0));
        assert_eq!(path, -13.0);
    }

    #[test]
    fn td_lambda_matches_the_true_values() {
        let lake = FrozenLake { slippery: true };
        let (v, pi) = modified_policy_iteration(&lake, 0.95, 5, 1e-7, 5000);
        for lambda in [0.0, 0.5, 0.9] {
            let cfg = TdConfig {
                alpha: 0.1,
                episodes: 20_000,
                ..Default::default()
            };
            let w = td_lambda(&lake, &pi, lambda, &cfg, 0);
            assert!((v[0] - w[0]).abs() < 0.03, "λ {lambda}: {} {}", v[0], w[0]);
        }
    }

    #[test]
    fn lspi_learns_from_random_steps() {
        let lake = FrozenLake { slippery: true };
        let mut rng = Rng::new(3);
        let data = random_steps(&lake, 20_000, &mut rng);
        let one_hot = |s: usize, a: usize| {
            let mut v = vec![0.0; 64];
            v[s * 4 + a] = 1.0;
            v
        };
        let w = lspi(&data, 4, 64, one_hot, 0.99, 30);
        let q: Vec<f32> = w.iter().map(|&v| v as f32).collect();
        let pi: Vec<usize> = q.chunks_exact(4).map(argmax).collect();
        let score = evaluate_policy(&lake, &pi, 2000, &mut rng);
        // the best possible is about 0.74, and random play earns about 0.02
        assert!(score > 0.5, "{score}");
    }
}
