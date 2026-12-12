//! Synchronous data-parallel SGD: each worker computes gradients on its shard, gradients are
//! averaged with ring all-reduce, and every replica applies the identical update.

use crate::allreduce::ring;
use crate::sharding::shard_ranges;
use dsml_core::{DsmlError, Result};
use std::sync::Arc;
use std::thread;

/// Gradient function: (params, sample indices) → (gradient, loss sum).
pub type GradFn = dyn Fn(&[f64], &[usize]) -> (Vec<f64>, f64) + Send + Sync;

/// Run `epochs` of full-shard gradient steps on `workers` threads. Returns (params, loss per epoch).
pub fn data_parallel_sgd(
    init: Vec<f64>,
    n_samples: usize,
    workers: usize,
    epochs: usize,
    lr: f64,
    grad: Arc<GradFn>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if workers == 0 || n_samples < workers {
        return Err(DsmlError::invalid("need at least one sample per worker"));
    }
    let shards = shard_ranges(n_samples, workers);
    let members = ring(workers);
    let handles: Vec<_> = members
        .into_iter()
        .zip(shards)
        .map(|(m, (s, e))| {
            let grad = Arc::clone(&grad);
            let mut w = init.clone();
            thread::spawn(move || {
                let idx: Vec<usize> = (s..e).collect();
                let mut losses = vec![];
                for _ in 0..epochs {
                    let (mut g, loss) = grad(&w, &idx);
                    let mut buf = g.clone();
                    buf.push(loss);
                    m.all_reduce_sum(&mut buf);
                    let total_loss = buf.pop().unwrap_or(0.0);
                    g.copy_from_slice(&buf);
                    for (wi, gi) in w.iter_mut().zip(&g) {
                        *wi -= lr * gi / n_samples as f64;
                    }
                    losses.push(total_loss / n_samples as f64);
                }
                (w, losses)
            })
        })
        .collect();
    let results: Vec<(Vec<f64>, Vec<f64>)> = handles
        .into_iter()
        .map(|h| {
            h.join()
                .map_err(|_| DsmlError::numerical("worker panicked"))
        })
        .collect::<Result<_>>()?;
    // replicas must be bit-identical (same reduced gradient everywhere)
    if results.windows(2).any(|w| w[0].0 != w[1].0) {
        return Err(DsmlError::numerical("replica divergence detected"));
    }
    Ok(results.into_iter().next().expect("≥1 worker"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;
    #[test]
    fn data_parallel_linear_regression() {
        let mut rng = Rng::new(0);
        let x: Vec<[f64; 2]> = (0..400).map(|_| [rng.normal(), rng.normal()]).collect();
        let y: Vec<f64> = x.iter().map(|v| 3.0 * v[0] - 2.0 * v[1] + 1.0).collect();
        let (x, y) = (Arc::new(x), Arc::new(y));
        let grad: Arc<GradFn> = Arc::new(move |w: &[f64], idx: &[usize]| {
            let mut g = vec![0.0; 3];
            let mut l = 0.0;
            for &i in idx {
                let e = w[0] * x[i][0] + w[1] * x[i][1] + w[2] - y[i];
                g[0] += 2.0 * e * x[i][0];
                g[1] += 2.0 * e * x[i][1];
                g[2] += 2.0 * e;
                l += e * e;
            }
            (g, l)
        });
        let (w, losses) = data_parallel_sgd(vec![0.0; 3], 400, 4, 300, 0.1, grad).unwrap();
        assert!(
            (w[0] - 3.0).abs() < 1e-3 && (w[1] + 2.0).abs() < 1e-3 && (w[2] - 1.0).abs() < 1e-3,
            "{w:?}"
        );
        assert!(losses.last().unwrap() < &1e-6);
    }
}
