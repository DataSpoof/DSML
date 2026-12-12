//! Hyperband (Li et al. 2017): several successive-halving brackets trading off
//! number of configurations against budget per configuration.

use crate::space::SearchSpace;
use dsml_core::{Params, Result, Rng};

/// One evaluated configuration.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Trial {
    pub params: Params,
    pub budget: f64,
    pub score: f64,
}

/// Run Hyperband. `eval(params, budget_fraction)` returns a score (higher is better);
/// `max_budget = 1.0` means the full resource (e.g. all samples / all iterations).
pub fn hyperband<F: FnMut(&Params, f64) -> Result<f64>>(
    space: &SearchSpace,
    eta: f64,
    min_budget: f64,
    seed: u64,
    mut eval: F,
) -> Result<(Params, f64, Vec<Trial>)> {
    let mut rng = Rng::new(seed);
    let s_max = ((1.0 / min_budget).ln() / eta.ln()).floor() as i32;
    let mut trials = vec![];
    let mut best: Option<(Params, f64)> = None;
    for s in (0..=s_max).rev() {
        let n = (((s_max + 1) as f64 / (s + 1) as f64) * eta.powi(s)).ceil() as usize;
        let mut configs: Vec<Params> = (0..n)
            .map(|_| space.decode(&space.sample_unit(&mut rng)))
            .collect();
        for i in 0..=s {
            let budget = eta.powi(i - s);
            let mut scored: Vec<(f64, Params)> = configs
                .iter()
                .map(|c| (eval(c, budget).unwrap_or(f64::NEG_INFINITY), c.clone()))
                .collect();
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            for (sc, p) in &scored {
                trials.push(Trial {
                    params: p.clone(),
                    budget,
                    score: *sc,
                });
                if (budget - 1.0).abs() < 1e-9 && best.as_ref().map(|b| *sc > b.1).unwrap_or(true) {
                    best = Some((p.clone(), *sc));
                }
            }
            let keep = ((scored.len() as f64 / eta).floor() as usize).max(1);
            configs = scored.into_iter().take(keep).map(|x| x.1).collect();
        }
    }
    let (p, s) = best.ok_or_else(|| {
        dsml_core::DsmlError::invalid("hyperband evaluated nothing at full budget")
    })?;
    Ok((p, s, trials))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::Dim;
    #[test]
    fn finds_good_region() {
        let space = SearchSpace::new(vec![Dim::float("x", 0.0, 1.0)]);
        let (p, s, trials) = hyperband(&space, 3.0, 1.0 / 27.0, 0, |p, b| {
            Ok(-(p["x"].as_f64()? - 0.6).powi(2) - 0.1 * (1.0 - b))
        })
        .unwrap();
        assert!(s > -0.01, "{s}");
        assert!((p["x"].as_f64().unwrap() - 0.6).abs() < 0.1);
        assert!(trials.len() > 20);
    }
}
