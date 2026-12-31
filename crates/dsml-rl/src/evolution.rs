//! Gradient-free policy search: evolution strategies (Salimans et al. 2017), CMA-ES (Hansen &
//! Ostermeier 2001) and augmented random search (Mania et al. 2018).
//!
//! ES and CMA-ES maximise any function of a parameter vector. To search for a policy, let the
//! function run episodes with [`crate::nets::Net::set_parameters`].

use dsml_core::parallel::{default_threads, par_map};
use dsml_core::Rng;
use dsml_deep::optim::{Adam, Optimizer};
use dsml_deep::params::ParamStore;
use dsml_tensor::Tensor;

#[derive(Clone, Debug, dsml_derive::State)]
pub struct EsConfig {
    /// Pairs of mirrored perturbations per iteration.
    pub pairs: usize,
    pub sigma: f32,
    pub lr: f32,
    pub iterations: usize,
}

impl Default for EsConfig {
    fn default() -> Self {
        EsConfig {
            pairs: 32,
            sigma: 0.1,
            lr: 0.05,
            iterations: 100,
        }
    }
}

/// Ranks scaled to `[-0.5, 0.5]`, which makes the search immune to outliers. Ties share a rank.
fn centred_ranks(v: &[f32]) -> Vec<f32> {
    let n = v.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut out = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let same = order[i..].iter().take_while(|&&k| v[k] == v[order[i]]);
        let end = i + same.count().max(1);
        let rank = (i + end - 1) as f32 / 2.0;
        for &k in &order[i..end] {
            out[k] = rank / (n - 1).max(1) as f32 - 0.5;
        }
        i = end;
    }
    out
}

/// Maximise `f(parameters, episode seed)` with mirrored sampling and rank shaping. Candidates
/// are scored in parallel, and one iteration uses the same seed for all of them. Returns the
/// final parameters and the mean score of every iteration.
pub fn evolution_strategies(
    f: impl Fn(&[f32], u64) -> f32 + Sync,
    start: &[f32],
    cfg: &EsConfig,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let d = start.len();
    let mut ps = ParamStore::new();
    let id = ps.add(
        "theta",
        Tensor::new(&[d], start.to_vec()).expect("a vector"),
    );
    let mut opt = Adam::new(cfg.lr);
    let mut history = vec![];
    for it in 0..cfg.iterations {
        let noise: Vec<Vec<f32>> = (0..cfg.pairs)
            .map(|_| (0..d).map(|_| rng.normal() as f32).collect())
            .collect();
        let theta = &ps.tensors[id].data;
        let jobs: Vec<(usize, f32)> = (0..cfg.pairs)
            .flat_map(|i| [(i, cfg.sigma), (i, -cfg.sigma)])
            .collect();
        let scores = par_map(&jobs, default_threads(), |&(i, s)| {
            let x: Vec<f32> = theta
                .iter()
                .zip(&noise[i])
                .map(|(t, e)| t + s * e)
                .collect();
            f(&x, seed.wrapping_add(it as u64))
        });
        history.push(scores.iter().sum::<f32>() / scores.len() as f32);
        let rank = centred_ranks(&scores);
        let mut g = vec![0.0; d];
        for (i, e) in noise.iter().enumerate() {
            let w = rank[2 * i] - rank[2 * i + 1];
            g.iter_mut().zip(e).for_each(|(g, e)| *g -= w * e);
        }
        let scale = 1.0 / (2.0 * cfg.pairs as f32 * cfg.sigma);
        g.iter_mut().for_each(|g| *g *= scale);
        opt.step(&mut ps, &[Tensor::new(&[d], g).expect("a vector")]);
    }
    (ps.tensors[id].data.clone(), history)
}

/// Lower Cholesky factor of a symmetric `d × d` matrix, or `None` if it is not positive definite.
fn cholesky(c: &[f64], d: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[i * d + k] * l[j * d + k]).sum();
            let v = c[i * d + j] - s;
            if i == j {
                if v <= 0.0 || !v.is_finite() {
                    return None;
                }
                l[i * d + i] = v.sqrt();
            } else {
                l[i * d + j] = v / l[j * d + j];
            }
        }
    }
    Some(l)
}

/// Covariance matrix adaptation evolution strategy: maximise `f(parameters, episode seed)`.
///
/// The step-size path is measured in the coordinates of the covariance's Cholesky factor, where
/// samples are standard normal, so no eigenvalues are needed. `population` 0 picks the usual
/// `4 + 3 ln d`. Returns the best parameters seen and the best score of every iteration.
pub fn cma_es(
    f: impl Fn(&[f64], u64) -> f64 + Sync,
    start: &[f64],
    sigma: f64,
    population: usize,
    iterations: usize,
    seed: u64,
) -> (Vec<f64>, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let d = start.len();
    let df = d as f64;
    let lambda = match population {
        0 => 4 + (3.0 * df.ln()).floor() as usize,
        p => p.max(4),
    };
    let mu = lambda / 2;
    let raw: Vec<f64> = (0..mu)
        .map(|i| (mu as f64 + 0.5).ln() - (i as f64 + 1.0).ln())
        .collect();
    let total: f64 = raw.iter().sum();
    let w: Vec<f64> = raw.iter().map(|v| v / total).collect();
    let mu_eff = 1.0 / w.iter().map(|v| v * v).sum::<f64>();
    let cs = (mu_eff + 2.0) / (df + mu_eff + 5.0);
    let damp = 1.0 + 2.0 * (((mu_eff - 1.0) / (df + 1.0)).sqrt() - 1.0).max(0.0) + cs;
    let cc = (4.0 + mu_eff / df) / (df + 4.0 + 2.0 * mu_eff / df);
    let c1 = 2.0 / ((df + 1.3).powi(2) + mu_eff);
    let cmu = (2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((df + 2.0).powi(2) + mu_eff)).min(1.0 - c1);
    // expected length of a standard normal vector
    let expected = df.sqrt() * (1.0 - 1.0 / (4.0 * df) + 1.0 / (21.0 * df * df));

    let identity = || -> Vec<f64> {
        (0..d * d)
            .map(|i| if i % (d + 1) == 0 { 1.0 } else { 0.0 })
            .collect()
    };
    let (mut mean, mut sigma) = (start.to_vec(), sigma);
    let (mut cov, mut factor) = (identity(), identity());
    let (mut path_s, mut path_c) = (vec![0.0; d], vec![0.0; d]);
    let mut best = (f64::NEG_INFINITY, start.to_vec());
    let mut history = vec![];
    for it in 0..iterations {
        let z: Vec<Vec<f64>> = (0..lambda)
            .map(|_| (0..d).map(|_| rng.normal()).collect())
            .collect();
        let y: Vec<Vec<f64>> = z
            .iter()
            .map(|z| {
                let row = |i: usize| (0..=i).map(|k| factor[i * d + k] * z[k]).sum();
                (0..d).map(row).collect()
            })
            .collect();
        let x: Vec<Vec<f64>> = y
            .iter()
            .map(|y| mean.iter().zip(y).map(|(m, y)| m + sigma * y).collect())
            .collect();
        let episode = seed.wrapping_add(it as u64);
        let scores = par_map(&x, default_threads(), |x| f(x, episode));
        let mut order: Vec<usize> = (0..lambda).collect();
        // a score that is not a number counts as the worst
        let key = |i: usize| {
            if scores[i].is_nan() {
                f64::NEG_INFINITY
            } else {
                scores[i]
            }
        };
        order.sort_by(|&a, &b| key(b).total_cmp(&key(a)));
        history.push(scores[order[0]]);
        if key(order[0]) > best.0 {
            best = (scores[order[0]], x[order[0]].clone());
        }
        let average = |v: &[Vec<f64>], i: usize| -> f64 {
            order.iter().zip(&w).map(|(&k, w)| w * v[k][i]).sum()
        };
        let step: Vec<f64> = (0..d).map(|i| average(&y, i)).collect();
        for i in 0..d {
            mean[i] += sigma * step[i];
            path_s[i] = (1.0 - cs) * path_s[i] + (cs * (2.0 - cs) * mu_eff).sqrt() * average(&z, i);
        }
        let norm = path_s.iter().map(|v| v * v).sum::<f64>().sqrt();
        let fade = (1.0 - (1.0 - cs).powi(2 * (it as i32 + 1))).sqrt();
        let moving = norm / fade < (1.4 + 2.0 / (df + 1.0)) * expected;
        let push = if moving {
            (cc * (2.0 - cc) * mu_eff).sqrt()
        } else {
            0.0
        };
        for i in 0..d {
            path_c[i] = (1.0 - cc) * path_c[i] + push * step[i];
        }
        let keep = 1.0 - c1 - cmu + if moving { 0.0 } else { c1 * cc * (2.0 - cc) };
        for i in 0..d {
            for j in 0..=i {
                let spread: f64 = order
                    .iter()
                    .zip(&w)
                    .map(|(&k, w)| w * y[k][i] * y[k][j])
                    .sum();
                let v = keep * cov[i * d + j] + c1 * path_c[i] * path_c[j] + cmu * spread;
                cov[i * d + j] = v;
                cov[j * d + i] = v;
            }
        }
        sigma *= ((cs / damp) * (norm / expected - 1.0)).min(1.0).exp();
        match cholesky(&cov, d) {
            Some(l) => factor = l,
            // rounding broke the matrix: start its shape again
            None => (cov, factor) = (identity(), identity()),
        }
    }
    (best.1, history)
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct ArsConfig {
    /// Random directions per iteration.
    pub directions: usize,
    /// How many of the best directions move the policy.
    pub top: usize,
    pub step: f32,
    pub noise: f32,
    pub iterations: usize,
}

impl Default for ArsConfig {
    fn default() -> Self {
        ArsConfig {
            directions: 16,
            top: 8,
            step: 0.05,
            noise: 0.1,
            iterations: 100,
        }
    }
}

/// A linear policy on normalised observations.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct LinearPolicy {
    /// `[outputs, inputs]`, row by row.
    pub weights: Vec<f32>,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

impl LinearPolicy {
    pub fn act(&self, obs: &[f32]) -> Vec<f32> {
        let row = |w: &[f32]| {
            let x = obs.iter().zip(&self.mean).zip(&self.std);
            x.zip(w).map(|(((o, m), s), w)| w * (o - m) / s).sum()
        };
        self.weights.chunks_exact(obs.len()).map(row).collect()
    }
}

/// Count, means and squared deviations of observations.
#[derive(Clone, Debug)]
struct Moments {
    n: f64,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl Moments {
    fn new(d: usize) -> Self {
        Moments {
            n: 0.0,
            mean: vec![0.0; d],
            m2: vec![0.0; d],
        }
    }
    fn add(&mut self, x: &[f32]) {
        self.n += 1.0;
        for ((m, s), &x) in self.mean.iter_mut().zip(&mut self.m2).zip(x) {
            let delta = x as f64 - *m;
            *m += delta / self.n;
            *s += delta * (x as f64 - *m);
        }
    }
    fn merge(&mut self, o: &Moments) {
        let n = self.n + o.n;
        if o.n == 0.0 {
            return;
        }
        for i in 0..self.mean.len() {
            let delta = o.mean[i] - self.mean[i];
            self.m2[i] += o.m2[i] + delta * delta * self.n * o.n / n;
            self.mean[i] += delta * o.n / n;
        }
        self.n = n;
    }
}

/// Augmented random search (version 2, with normalised observations) for a linear policy.
/// `episode` plays one episode with the given policy and returns its score. Returns the policy
/// and the mean score of every iteration.
pub fn augmented_random_search(
    episode: impl Fn(&mut dyn FnMut(&[f32]) -> Vec<f32>, &mut Rng) -> f32 + Sync,
    obs_dim: usize,
    outputs: usize,
    cfg: &ArsConfig,
    seed: u64,
) -> (LinearPolicy, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let d = obs_dim * outputs;
    let mut policy = LinearPolicy {
        weights: vec![0.0; d],
        mean: vec![0.0; obs_dim],
        std: vec![1.0; obs_dim],
    };
    let mut seen = Moments::new(obs_dim);
    let mut history = vec![];
    for it in 0..cfg.iterations {
        let noise: Vec<Vec<f32>> = (0..cfg.directions)
            .map(|_| (0..d).map(|_| rng.normal() as f32).collect())
            .collect();
        let jobs: Vec<(usize, f32)> = (0..cfg.directions)
            .flat_map(|i| [(i, cfg.noise), (i, -cfg.noise)])
            .collect();
        let results = par_map(&jobs, default_threads(), |&(i, s)| {
            let mut p = policy.clone();
            p.weights
                .iter_mut()
                .zip(&noise[i])
                .for_each(|(w, e)| *w += s * e);
            let mut moments = Moments::new(obs_dim);
            let mut act = |o: &[f32]| {
                moments.add(o);
                p.act(o)
            };
            let mut rng = Rng::new(seed.wrapping_add(it as u64));
            let score = episode(&mut act, &mut rng);
            (score, moments)
        });
        history.push(results.iter().map(|r| r.0).sum::<f32>() / results.len() as f32);
        let pair = |i: usize| (results[2 * i].0, results[2 * i + 1].0);
        let mut order: Vec<usize> = (0..cfg.directions).collect();
        order.sort_by(|&a, &b| {
            let best = |i: usize| pair(i).0.max(pair(i).1);
            best(b).total_cmp(&best(a))
        });
        order.truncate(cfg.top.max(1));
        let used: Vec<f32> = order.iter().flat_map(|&i| [pair(i).0, pair(i).1]).collect();
        let m = used.iter().sum::<f32>() / used.len() as f32;
        let var = used.iter().map(|v| (v - m).powi(2)).sum::<f32>() / used.len() as f32;
        let scale = cfg.step / (order.len() as f32 * var.sqrt().max(1e-6));
        for &i in &order {
            let w = scale * (pair(i).0 - pair(i).1);
            let all = policy.weights.iter_mut().zip(&noise[i]);
            all.for_each(|(p, e)| *p += w * e);
        }
        results.iter().for_each(|r| seen.merge(&r.1));
        for i in 0..obs_dim {
            policy.mean[i] = seen.mean[i] as f32;
            let std = (seen.m2[i] / seen.n.max(1.0)).sqrt() as f32;
            policy.std[i] = if std < 1e-6 { 1.0 } else { std };
        }
    }
    (policy, history)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{rollout, CartPole};
    use crate::nets::{argmax, Net};

    #[test]
    fn ranks_are_centred_and_ties_are_shared() {
        assert_eq!(centred_ranks(&[3.0, 1.0, 2.0]), [0.5, -0.5, 0.0]);
        assert_eq!(centred_ranks(&[1.0, 1.0, 1.0]), [0.0; 3]);
    }

    #[test]
    fn cma_es_minimises_the_rosenbrock_valley() {
        let f = |x: &[f64], _| {
            let term = |w: &[f64]| 100.0 * (w[1] - w[0] * w[0]).powi(2) + (1.0 - w[0]).powi(2);
            -x.windows(2).map(term).sum::<f64>()
        };
        // there is a second, worse optimum near x₀ = −1, where a run can end
        let found = (0..5).filter(|&seed| {
            let (x, _) = cma_es(f, &[0.0; 5], 0.3, 0, 600, seed);
            x.iter().all(|v| (v - 1.0).abs() < 1e-3)
        });
        assert!(found.count() >= 3);
    }

    #[test]
    fn evolved_policies_balance_the_pole() {
        // random play lasts about 20 steps, and 200 is the best possible
        let score = |act: &mut dyn FnMut(&[f32]) -> usize| -> f32 {
            let run = |s| rollout(&mut CartPole::default(), &mut *act, &mut Rng::new(s));
            (100..110).map(run).sum::<f32>() / 10.0
        };
        let (mut es, mut ars) = (0.0, 0.0);
        for seed in 0..3 {
            let net = Net::new(&[4, 8, 2], 0.0, &mut Rng::new(seed));
            let f = |x: &[f32], s: u64| {
                let mut net = net.clone();
                net.set_parameters(x);
                let act = |o: &[f32]| argmax(&net.predict(o));
                rollout(&mut CartPole::default(), act, &mut Rng::new(s))
            };
            let cfg = EsConfig {
                iterations: 60,
                ..Default::default()
            };
            let (x, _) = evolution_strategies(f, &net.parameters(), &cfg, seed);
            let mut best = net.clone();
            best.set_parameters(&x);
            es += score(&mut |o| argmax(&best.predict(o))) / 3.0;

            let episode = |p: &mut dyn FnMut(&[f32]) -> Vec<f32>, rng: &mut Rng| {
                let act = |o: &[f32]| usize::from(p(o)[0] > 0.0);
                rollout(&mut CartPole::default(), act, rng)
            };
            let cfg = ArsConfig {
                iterations: 60,
                ..Default::default()
            };
            let (p, _) = augmented_random_search(episode, 4, 1, &cfg, seed);
            ars += score(&mut |o| usize::from(p.act(o)[0] > 0.0)) / 3.0;
        }
        assert!(es > 80.0 && ars > 80.0, "es {es}, ars {ars}");
    }
}
