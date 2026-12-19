//! Tree-structured Parzen Estimator (Bergstra et al. 2011) and BOHB-style search
//! (Falkner et al. 2018): TPE proposes configurations, successive halving spends the
//! budget on the promising ones.
//!
//! TPE models the search space (unit cube coordinates, decoded by [`SearchSpace`])
//! with two densities per dimension: `l(x)` over the best `gamma` fraction of the
//! observations and `g(x)` over the rest, each a mixture of truncated Gaussians around
//! the observations plus a uniform prior. Candidates are drawn from `l` and the one
//! with the largest `l(x) / g(x)` is evaluated next. Unlike a Gaussian process its
//! cost grows linearly with the number of trials, so it suits long searches and
//! many dimensions.

use crate::hyperband::Trial;
use crate::space::SearchSpace;
use dsml_core::{DsmlError, Params, Result, Rng};

/// TPE optimiser with an ask–tell interface (higher scores are better).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct TpeOptimizer {
    pub space: SearchSpace,
    /// Random (Latin-hypercube) trials before the model is used.
    pub n_startup: usize,
    /// Candidates drawn from `l(x)` per proposal.
    pub n_candidates: usize,
    /// Fraction of observations treated as "good" (at most 25 of them, as in Optuna).
    pub gamma: f64,
    rng: Rng,
    pending: Vec<Vec<f64>>,
    pub x_: Vec<Vec<f64>>,
    pub y_: Vec<f64>,
}

/// Parzen density over [0, 1]: truncated Gaussians at `pts` plus a uniform prior
/// weighted like one observation.
struct Parzen {
    pts: Vec<f64>,
    bw: Vec<f64>,
}

fn phi(z: f64) -> f64 {
    0.5 * (1.0 + dsml_numerical::special::erf(z / std::f64::consts::SQRT_2))
}

impl Parzen {
    fn new(mut pts: Vec<f64>) -> Self {
        pts.sort_by(f64::total_cmp);
        let n = pts.len();
        // bandwidth: distance to the farther neighbour (with the cube's ends as
        // neighbours), clipped to a sensible range
        let lo_bw = 1.0 / (10.0 * (n as f64 + 1.0)).min(100.0);
        let bw = (0..n)
            .map(|i| {
                let left = if i == 0 { pts[0] } else { pts[i] - pts[i - 1] };
                let right = if i + 1 == n {
                    1.0 - pts[i]
                } else {
                    pts[i + 1] - pts[i]
                };
                left.max(right).clamp(lo_bw, 1.0)
            })
            .collect();
        Parzen { pts, bw }
    }
    fn pdf(&self, x: f64) -> f64 {
        let w = 1.0 / (self.pts.len() as f64 + 1.0);
        let mut p = w; // uniform prior on [0, 1]
        for (&m, &s) in self.pts.iter().zip(&self.bw) {
            let z = (x - m) / s;
            let mass = phi((1.0 - m) / s) - phi(-m / s);
            p += w * (-0.5 * z * z).exp()
                / (s * (2.0 * std::f64::consts::PI).sqrt() * mass.max(1e-12));
        }
        p
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        let k = rng.gen_range(self.pts.len() + 1);
        if k == self.pts.len() {
            return rng.next_f64();
        }
        for _ in 0..64 {
            let v = self.pts[k] + self.bw[k] * rng.normal();
            if (0.0..=1.0).contains(&v) {
                return v;
            }
        }
        self.pts[k]
    }
}

impl TpeOptimizer {
    pub fn new(space: SearchSpace, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let n_startup = (space.len() * 2 + 2).max(8);
        let pending = space.latin_hypercube(n_startup, &mut rng);
        TpeOptimizer {
            space,
            n_startup,
            n_candidates: 32,
            gamma: 0.1,
            rng,
            pending,
            x_: vec![],
            y_: vec![],
        }
    }

    /// Next point to evaluate (unit-cube coordinates and decoded params).
    pub fn ask(&mut self) -> (Vec<f64>, Params) {
        let u = match self.pending.pop() {
            Some(u) => u,
            None if self.y_.len() < 2 => self.space.sample_unit(&mut self.rng),
            None => self.propose(),
        };
        let p = self.space.decode(&u);
        (u, p)
    }

    fn propose(&mut self) -> Vec<f64> {
        let mut order: Vec<usize> = (0..self.y_.len()).collect();
        order.sort_by(|&a, &b| self.y_[b].total_cmp(&self.y_[a]));
        let n_good = ((self.gamma * order.len() as f64).ceil() as usize)
            .min(25)
            .clamp(1, order.len() - 1);
        let (good, bad) = order.split_at(n_good);
        let d = self.space.len();
        let model =
            |idx: &[usize], j: usize| Parzen::new(idx.iter().map(|&i| self.x_[i][j]).collect());
        let l: Vec<Parzen> = (0..d).map(|j| model(good, j)).collect();
        let g: Vec<Parzen> = (0..d).map(|j| model(bad, j)).collect();
        let mut best = (f64::NEG_INFINITY, vec![0.5; d]);
        for _ in 0..self.n_candidates {
            let c: Vec<f64> = l.iter().map(|p| p.sample(&mut self.rng)).collect();
            let score: f64 = c
                .iter()
                .enumerate()
                .map(|(j, &v)| l[j].pdf(v).ln() - g[j].pdf(v).ln())
                .sum();
            if score > best.0 {
                best = (score, c);
            }
        }
        best.1
    }

    /// Record the score of a point returned by [`ask`](Self::ask).
    pub fn tell(&mut self, u: Vec<f64>, y: f64) {
        if y.is_finite() {
            self.x_.push(u);
            self.y_.push(y);
        }
    }

    /// Best (params, score) so far.
    pub fn best(&self) -> Option<(Params, f64)> {
        let i = (0..self.y_.len()).max_by(|&a, &b| self.y_[a].total_cmp(&self.y_[b]))?;
        Some((self.space.decode(&self.x_[i]), self.y_[i]))
    }

    /// Run `n_trials` evaluations of `f` and return the best (params, score).
    pub fn maximize<F: FnMut(&Params) -> Result<f64>>(
        &mut self,
        n_trials: usize,
        mut f: F,
    ) -> Result<(Params, f64)> {
        for _ in 0..n_trials {
            let (u, p) = self.ask();
            let y = f(&p).unwrap_or(f64::NEG_INFINITY);
            self.tell(u, y);
        }
        self.best()
            .ok_or_else(|| DsmlError::invalid("TPE: every trial failed"))
    }
}

/// BOHB-style search: successive-halving brackets (as in Hyperband) whose
/// configurations come from a TPE model fitted to the results at the largest budget
/// with enough observations, instead of uniform sampling. `eval(params, budget)`
/// returns a score (higher is better) for a budget fraction in `(0, 1]`.
pub fn tpe_halving<F: FnMut(&Params, f64) -> Result<f64>>(
    space: &SearchSpace,
    eta: f64,
    min_budget: f64,
    n_brackets: usize,
    seed: u64,
    mut eval: F,
) -> Result<(Params, f64, Vec<Trial>)> {
    if !(eta > 1.0) || !(min_budget > 0.0 && min_budget <= 1.0) {
        return Err(DsmlError::invalid(
            "tpe_halving: need eta > 1 and min_budget in (0, 1]",
        ));
    }
    let rungs = ((1.0 / min_budget).ln() / eta.ln()).floor() as i32;
    // one TPE model per rung, fed with every result at that budget
    let mut models: Vec<TpeOptimizer> = (0..=rungs)
        .map(|r| TpeOptimizer::new(space.clone(), seed ^ (r as u64) << 32))
        .collect();
    let mut trials = vec![];
    let mut best: Option<(Params, f64)> = None;
    for b in 0..n_brackets {
        let s = rungs - (b as i32 % (rungs + 1));
        let n = (((rungs + 1) as f64 / (s + 1) as f64) * eta.powi(s)).ceil() as usize;
        // propose from the highest rung whose model has enough data
        let src = (0..=rungs as usize)
            .rev()
            .find(|&r| models[r].y_.len() >= models[r].n_startup)
            .unwrap_or(0);
        let mut configs: Vec<Vec<f64>> = (0..n).map(|_| models[src].ask().0).collect();
        for i in 0..=s {
            let rung = (rungs - s + i) as usize;
            let budget = eta.powi(i - s);
            let mut scored: Vec<(f64, Vec<f64>)> = configs
                .into_iter()
                .map(|u| {
                    let p = space.decode(&u);
                    (eval(&p, budget).unwrap_or(f64::NEG_INFINITY), u)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (sc, u) in &scored {
                models[rung].tell(u.clone(), *sc);
                let p = space.decode(u);
                trials.push(Trial {
                    params: p.clone(),
                    budget,
                    score: *sc,
                });
                if (budget - 1.0).abs() < 1e-9 && best.as_ref().map_or(true, |b| *sc > b.1) {
                    best = Some((p, *sc));
                }
            }
            let keep = ((scored.len() as f64 / eta).floor() as usize).max(1);
            configs = scored.into_iter().take(keep).map(|x| x.1).collect();
        }
    }
    let (p, s) =
        best.ok_or_else(|| DsmlError::invalid("tpe_halving evaluated nothing at full budget"))?;
    Ok((p, s, trials))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::Dim;

    fn branin(p: &Params) -> f64 {
        let (x, y) = (p["x"].as_f64().unwrap(), p["y"].as_f64().unwrap());
        let (a, b, c, r, s, t) = (
            1.0,
            5.1 / (4.0 * std::f64::consts::PI.powi(2)),
            5.0 / std::f64::consts::PI,
            6.0,
            10.0,
            1.0 / (8.0 * std::f64::consts::PI),
        );
        -(a * (y - b * x * x + c * x - r).powi(2) + s * (1.0 - t) * x.cos() + s)
    }

    #[test]
    fn tpe_beats_random_search() {
        let space = SearchSpace::new(vec![
            Dim::float("x", -5.0, 10.0),
            Dim::float("y", 0.0, 15.0),
        ]);
        let (mut tpe_wins, mut tpe_total, mut rnd_total) = (0, 0.0, 0.0);
        for seed in 0..10 {
            let (_, t) = TpeOptimizer::new(space.clone(), seed)
                .maximize(60, |p| Ok(branin(p)))
                .unwrap();
            let mut rng = Rng::new(seed + 100);
            let r = (0..60)
                .map(|_| branin(&space.decode(&space.sample_unit(&mut rng))))
                .fold(f64::NEG_INFINITY, f64::max);
            tpe_wins += usize::from(t >= r);
            tpe_total += t;
            rnd_total += r;
        }
        // optimum is -0.398
        assert!(tpe_wins >= 7, "TPE won {tpe_wins}/10");
        assert!(tpe_total / 10.0 > -0.7, "mean best {}", tpe_total / 10.0);
        assert!(tpe_total > rnd_total);
    }

    #[test]
    fn bohb_style_search_finds_optimum() {
        let space = SearchSpace::new(vec![Dim::float("x", 0.0, 1.0), Dim::log("lr", 1e-4, 1.0)]);
        let mut evals = 0.0;
        let (p, s, trials) = tpe_halving(&space, 3.0, 1.0 / 9.0, 9, 1, |p, b| {
            evals += b;
            let (x, lr) = (p["x"].as_f64()?, p["lr"].as_f64()?);
            Ok(-(x - 0.3).powi(2) - (lr.log10() + 2.0).powi(2) * 0.05 - 0.2 * (1.0 - b))
        })
        .unwrap();
        assert!(s > -0.02, "best {s} at {p:?}");
        assert!(trials.iter().any(|t| t.budget < 0.5));
        assert!(
            evals < trials.len() as f64,
            "low-budget trials must be cheap"
        );
    }
}
