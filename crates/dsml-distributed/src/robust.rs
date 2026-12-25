//! Aggregation rules that tolerate malicious or broken clients.
//!
//! A plain mean has no defence: one client that sends a huge update decides the result. These rules
//! bound the influence of `f` bad clients among `n`. They look at individual updates, so they
//! cannot be combined with secure aggregation, which hides exactly those.
//!
//! They stop crude attacks, not every subtle one: an attacker who stays within the normal spread of
//! honest updates can still bias the model a little, especially when the clients' data differ a lot.

use dsml_core::{DsmlError, Result};

/// How client updates are combined.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Aggregator {
    /// Weighted mean (no protection).
    #[default]
    Mean,
    /// Median of every coordinate. Tolerates just under half of the clients.
    Median,
    /// Mean of every coordinate without its `f` largest and `f` smallest values; needs n > 2f.
    TrimmedMean { f: usize },
    /// The update closest to its neighbours (Blanchard et al., 2017); needs n > 2f + 2.
    Krum { f: usize },
    /// Mean of the n − f updates with the best Krum scores; needs n > 2f + 2.
    MultiKrum { f: usize },
}

impl Aggregator {
    /// Combine the updates. `weights` are used by [`Aggregator::Mean`] only: a client's claim about its
    /// amount of data is not trustworthy when the client is not.
    pub fn combine(self, updates: &[Vec<f64>], weights: &[f64]) -> Result<Vec<f64>> {
        let n = updates.len();
        let dim = updates.first().map_or(0, Vec::len);
        if n == 0 || weights.len() != n || updates.iter().any(|u| u.len() != dim) {
            return Err(DsmlError::invalid(
                "updates must exist and have equal sizes",
            ));
        }
        let need = match self {
            Aggregator::Mean | Aggregator::Median => 1,
            Aggregator::TrimmedMean { f } => f.saturating_mul(2).saturating_add(1),
            Aggregator::Krum { f } | Aggregator::MultiKrum { f } => {
                f.saturating_mul(2).saturating_add(3)
            }
        };
        if n < need {
            return Err(DsmlError::invalid(format!(
                "{self:?} needs at least {need} clients, got {n}"
            )));
        }
        if self == Aggregator::Mean {
            let total: f64 = weights.iter().sum();
            return Ok(mean(
                updates.iter().zip(weights.iter().map(|w| w / total)),
                dim,
            ));
        }
        // a NaN or infinite update is certainly bad: move it out of the way, so that it sorts last
        let clean: Vec<Vec<f64>> = updates
            .iter()
            .map(|u| match u.iter().all(|v| v.is_finite()) {
                true => u.clone(),
                false => vec![f64::MAX; dim],
            })
            .collect();
        let by_coordinate = |f: &dyn Fn(&[f64]) -> f64| -> Vec<f64> {
            let mut col = vec![0.0; n];
            (0..dim)
                .map(|d| {
                    col.iter_mut().zip(&clean).for_each(|(c, u)| *c = u[d]);
                    col.sort_by(f64::total_cmp);
                    f(&col)
                })
                .collect()
        };
        match self {
            Aggregator::Mean => unreachable!("handled above"),
            Aggregator::Median => Ok(by_coordinate(&|c| (c[(n - 1) / 2] + c[n / 2]) / 2.0)),
            Aggregator::TrimmedMean { f } => Ok(by_coordinate(&|c| {
                let kept = &c[f..n - f];
                kept.iter().sum::<f64>() / kept.len() as f64
            })),
            Aggregator::Krum { f } => {
                let best = krum_order(&clean, f)[0];
                Ok(clean[best].clone())
            }
            Aggregator::MultiKrum { f } => {
                let keep = &krum_order(&clean, f)[..n - f];
                let w = 1.0 / keep.len() as f64;
                Ok(mean(keep.iter().map(|&i| (&clean[i], w)), dim))
            }
        }
    }
}

fn mean<'a>(items: impl Iterator<Item = (&'a Vec<f64>, f64)>, dim: usize) -> Vec<f64> {
    let mut out = vec![0.0; dim];
    for (u, w) in items {
        out.iter_mut().zip(u).for_each(|(o, x)| *o += w * x);
    }
    out
}

/// Client indices from most to least trustworthy: the score is the sum of the squared distances to the
/// n − f − 2 nearest other updates.
fn krum_order(u: &[Vec<f64>], f: usize) -> Vec<usize> {
    let n = u.len();
    let dist =
        |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum() };
    let score = |i: usize| -> f64 {
        let mut d: Vec<f64> = (0..n)
            .filter(|&j| j != i)
            .map(|j| dist(&u[i], &u[j]))
            .collect();
        d.sort_by(f64::total_cmp);
        d[..n - f - 2].iter().sum()
    };
    let scores: Vec<f64> = (0..n).map(score).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn robust_rules_survive_attackers() {
        // seven honest updates near (1, -2), two attackers
        let mut u: Vec<Vec<f64>> = (0..7)
            .map(|i| vec![1.0 + 0.01 * i as f64, -2.0 - 0.01 * i as f64])
            .collect();
        let w = vec![1.0; 9];
        for attack in [vec![1e6, 1e6], vec![f64::NAN, 0.0], vec![-50.0, 50.0]] {
            u.truncate(7);
            u.push(attack.clone());
            u.push(attack);
            for a in [
                Aggregator::Median,
                Aggregator::TrimmedMean { f: 2 },
                Aggregator::Krum { f: 2 },
                Aggregator::MultiKrum { f: 2 },
            ] {
                let r = a.combine(&u, &w).unwrap();
                assert!(
                    (r[0] - 1.03).abs() < 0.05 && (r[1] + 2.03).abs() < 0.05,
                    "{a:?} {r:?}"
                );
            }
        }
        let r = Aggregator::Mean.combine(&u, &w).unwrap();
        assert!((r[0] - 1.0).abs() > 5.0, "a plain mean is dragged away");
        assert!(Aggregator::Krum { f: 4 }.combine(&u, &w).is_err());
        assert!(Aggregator::TrimmedMean { f: 5 }.combine(&u, &w).is_err());
    }
}
