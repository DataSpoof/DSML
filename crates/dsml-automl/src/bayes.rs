//! Bayesian optimisation (maximisation) with an ask–tell interface.

use crate::gp::{GaussianProcess, Kernel};
use crate::space::SearchSpace;
use dsml_core::{Params, Result, Rng};
use dsml_numerical::distributions::{norm_cdf, Continuous, Normal};

#[derive(Clone, Copy, Debug, PartialEq, dsml_derive::State)]
pub enum Acquisition {
    /// Expected improvement with exploration margin ξ.
    ExpectedImprovement(f64),
    /// Upper confidence bound with κ.
    Ucb(f64),
    /// Probability of improvement with margin ξ.
    ProbabilityOfImprovement(f64),
}

fn pdf(z: f64) -> f64 {
    Normal::standard().pdf(z)
}

/// Gaussian-process Bayesian optimiser.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct BayesianOptimizer {
    pub space: SearchSpace,
    pub acquisition: Acquisition,
    pub n_initial: usize,
    pub n_candidates: usize,
    rng: Rng,
    pending_init: Vec<Vec<f64>>,
    pub x_: Vec<Vec<f64>>,
    pub y_: Vec<f64>,
}
impl BayesianOptimizer {
    pub fn new(space: SearchSpace, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let n_initial = (space.len() * 2 + 2).max(5);
        let pending_init = space.latin_hypercube(n_initial, &mut rng);
        BayesianOptimizer {
            space,
            acquisition: Acquisition::ExpectedImprovement(0.01),
            n_initial,
            n_candidates: 2000,
            rng,
            pending_init,
            x_: vec![],
            y_: vec![],
        }
    }
    fn acq(&self, gp: &GaussianProcess, u: &[f64], best: f64) -> f64 {
        let (m, s) = gp.predict(u);
        match self.acquisition {
            Acquisition::ExpectedImprovement(xi) => {
                let imp = m - best - xi;
                let z = imp / s;
                imp * norm_cdf(z) + s * pdf(z)
            }
            Acquisition::Ucb(k) => m + k * s,
            Acquisition::ProbabilityOfImprovement(xi) => norm_cdf((m - best - xi) / s),
        }
    }
    /// Next point to evaluate (unit-cube coordinates and decoded params).
    pub fn ask(&mut self) -> (Vec<f64>, Params) {
        if let Some(u) = self.pending_init.pop() {
            let p = self.space.decode(&u);
            return (u, p);
        }
        let mut gp = GaussianProcess::new(Kernel::Matern52);
        if gp.fit(&self.x_, &self.y_).is_err() {
            let u = self.space.sample_unit(&mut self.rng);
            let p = self.space.decode(&u);
            return (u, p);
        }
        let best = self.y_.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        // random candidates + local perturbations of the incumbent
        let inc = self.x_[self
            .y_
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).expect("finite"))
            .map(|p| p.0)
            .unwrap_or(0)]
        .clone();
        let mut bu = self.space.sample_unit(&mut self.rng);
        let mut ba = f64::NEG_INFINITY;
        for i in 0..self.n_candidates {
            let u: Vec<f64> = if i % 4 == 0 {
                inc.iter()
                    .map(|v| (v + 0.05 * self.rng.normal()).clamp(0.0, 1.0))
                    .collect()
            } else {
                self.space.sample_unit(&mut self.rng)
            };
            let a = self.acq(&gp, &u, best);
            if a > ba {
                ba = a;
                bu = u;
            }
        }
        let p = self.space.decode(&bu);
        (bu, p)
    }
    /// Report the objective (higher is better) for a point returned by `ask`.
    pub fn tell(&mut self, u: Vec<f64>, y: f64) {
        let y = if y.is_finite() {
            y
        } else {
            self.y_
                .iter()
                .cloned()
                .fold(f64::INFINITY, f64::min)
                .min(-1e6)
        };
        self.x_.push(u);
        self.y_.push(y);
    }
    pub fn best(&self) -> Option<(Params, f64)> {
        let (i, y) = self
            .y_
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).expect("finite"))?;
        Some((self.space.decode(&self.x_[i]), *y))
    }
    /// Convenience loop.
    pub fn maximize<F: FnMut(&Params) -> Result<f64>>(
        &mut self,
        n_iter: usize,
        mut f: F,
    ) -> Result<(Params, f64)> {
        for _ in 0..n_iter {
            let (u, p) = self.ask();
            let y = f(&p).unwrap_or(f64::NEG_INFINITY);
            self.tell(u, y);
        }
        self.best()
            .ok_or_else(|| dsml_core::DsmlError::invalid("no evaluations"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::Dim;
    #[test]
    fn beats_random_on_branin_like() {
        // maximise -( (x-0.3)^2 + (y-0.7)^2 )
        let space = SearchSpace::new(vec![Dim::float("x", 0.0, 1.0), Dim::float("y", 0.0, 1.0)]);
        let f = |p: &Params| -> Result<f64> {
            let x = p["x"].as_f64()?;
            let y = p["y"].as_f64()?;
            Ok(-((x - 0.3).powi(2) + (y - 0.7).powi(2)))
        };
        let mut bo = BayesianOptimizer::new(space.clone(), 1);
        let (_, best) = bo.maximize(30, f).unwrap();
        assert!(best > -5e-3, "{best}");
        let mut rng = Rng::new(1);
        let rand_best = (0..30)
            .map(|_| f(&space.decode(&space.sample_unit(&mut rng))).unwrap())
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(best >= rand_best);
    }
}
