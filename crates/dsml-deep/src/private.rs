//! Private training: DP-SGD (Abadi et al., 2016).
//!
//! The gradient of every example is clipped, so that nobody has much influence, and noise hides what is
//! left. The [`Accountant`] turns the noise, batch size and number of steps into one guarantee: the
//! trained weights are (ε, δ)-differentially private for every training example.
//!
//! The guarantee covers the weights only. Scores computed on the training data, hyper-parameters tuned on
//! it, or normalisation statistics taken from it are not covered. That is why
//! [`train`] does not report the training loss.

use crate::optim::Optimizer;
use crate::params::{Bound, ParamStore};
use dsml_core::parallel::{default_threads, par_map};
use dsml_core::{DsmlError, Result};
use dsml_security::accountant::{noise_for, Accountant};
use dsml_security::{dpnoise, SecureRng};
use dsml_tensor::{Tape, Tensor, Var};

/// Settings for [`train`].
#[derive(Clone, Debug)]
pub struct DpSgdConfig {
    /// Largest influence (L2 norm of the gradient) of one example.
    pub clip_norm: f64,
    /// Noise standard deviation as a multiple of `clip_norm`.
    pub noise_multiplier: f64,
    /// Average batch size. The real size varies, because every example is drawn independently: the
    /// privacy analysis needs that.
    pub batch_size: usize,
    pub steps: usize,
    /// Accepted failure probability of the guarantee; well below 1 / number of examples.
    pub delta: f64,
}

impl DpSgdConfig {
    /// Choose the noise so that training on `n` examples stays within `epsilon`.
    pub fn for_epsilon(
        epsilon: f64,
        delta: f64,
        n: usize,
        batch_size: usize,
        steps: usize,
    ) -> Result<Self> {
        let q = sample_rate(batch_size, n)?;
        Ok(DpSgdConfig {
            clip_norm: 1.0,
            noise_multiplier: noise_for(epsilon, delta, q, steps)?,
            batch_size,
            steps,
            delta,
        })
    }
}

/// The guarantee of a finished training run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DpReport {
    pub epsilon: f64,
    pub delta: f64,
    pub noise_multiplier: f64,
    pub steps: usize,
}

fn sample_rate(batch: usize, n: usize) -> Result<f64> {
    if batch == 0 || batch > n {
        return Err(DsmlError::invalid(
            "the batch size must be between 1 and the number of examples",
        ));
    }
    Ok(batch as f64 / n as f64)
}

/// Train on `n` examples. `loss(tape, params, i)` returns the loss of example `i` alone; it must not
/// look at other examples (so no batch normalisation).
pub fn train<F>(
    ps: &mut ParamStore,
    opt: &mut dyn Optimizer,
    n: usize,
    cfg: &DpSgdConfig,
    loss: F,
) -> Result<DpReport>
where
    F: for<'t> Fn(&'t Tape, &Bound<'t>, usize) -> Var<'t> + Sync,
{
    let q = sample_rate(cfg.batch_size, n)?;
    if !(cfg.clip_norm > 0.0 && cfg.clip_norm.is_finite()) {
        return Err(DsmlError::invalid("clip_norm must be positive"));
    }
    let mut acc = Accountant::new();
    acc.record(q, cfg.noise_multiplier, cfg.steps)?;
    let epsilon = acc.epsilon(cfg.delta)?;
    let mut rng = SecureRng::new();
    let threads = default_threads();
    for _ in 0..cfg.steps {
        // every example takes part with probability batch_size / n, independently
        let chosen: Vec<usize> = (0..n)
            .filter(|_| rng.below(n as u128) < cfg.batch_size as u128)
            .collect();
        let size = chosen.len().div_ceil(threads).max(1);
        let chunks: Vec<&[usize]> = chosen.chunks(size).collect();
        let model: &ParamStore = ps;
        let parts = par_map(&chunks, threads, |ids| {
            let mut sum = vec![0.0f64; model.num_parameters()];
            for &i in *ids {
                add_clipped(model, &loss, i, cfg.clip_norm, &mut sum);
            }
            sum
        });
        let mut sum = vec![0.0f64; ps.num_parameters()];
        for p in parts {
            sum.iter_mut().zip(p).for_each(|(s, v)| *s += v);
        }
        let sigma = cfg.noise_multiplier * cfg.clip_norm;
        dpnoise::gaussian_vec(&mut sum, cfg.clip_norm, sigma, &mut rng)?;
        let mut rest = sum.iter().map(|v| (v / cfg.batch_size as f64) as f32);
        let grads: Vec<Tensor> = ps
            .tensors
            .iter()
            .map(|t| Tensor {
                shape: t.shape.clone(),
                data: rest.by_ref().take(t.numel()).collect(),
            })
            .collect();
        opt.step(ps, &grads);
        if !ps.all_finite() {
            return Err(DsmlError::numerical(
                "private training diverged; lower the learning rate",
            ));
        }
    }
    Ok(DpReport {
        epsilon,
        delta: cfg.delta,
        noise_multiplier: cfg.noise_multiplier,
        steps: cfg.steps,
    })
}

fn add_clipped<F>(ps: &ParamStore, loss: &F, i: usize, clip: f64, sum: &mut [f64])
where
    F: for<'t> Fn(&'t Tape, &Bound<'t>, usize) -> Var<'t>,
{
    let tape = Tape::new();
    let p = ps.bind(&tape);
    let g = p.grads(&tape.backward(loss(&tape, &p, i)));
    let values = || {
        g.iter().zip(&ps.frozen).flat_map(|(t, &frozen)| {
            t.data
                .iter()
                .map(move |&v| if frozen { 0.0 } else { f64::from(v) })
        })
    };
    let norm = values().map(|v| v * v).sum::<f64>().sqrt();
    // an example whose gradient is not finite is left out: it must not be able to stop the training
    if !norm.is_finite() {
        return;
    }
    // slightly below the limit, so that rounding cannot push the norm over it
    let scale = (clip * (1.0 - 1e-9) / norm.max(1e-300)).min(1.0);
    sum.iter_mut()
        .zip(values())
        .for_each(|(s, v)| *s += scale * v);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::Mlp;
    use crate::optim::Sgd;
    use dsml_core::Rng;

    #[test]
    fn learns_within_the_budget() {
        let n = 2000;
        let mut r = Rng::new(0);
        let x: Vec<f32> = (0..2 * n).map(|_| r.uniform(-1.0, 1.0) as f32).collect();
        let y: Vec<usize> = (0..n)
            .map(|i| usize::from(x[2 * i].powi(2) + x[2 * i + 1].powi(2) < 0.6))
            .collect();
        let mut ps = ParamStore::new();
        let net = Mlp::new(&mut ps, "net", &[2, 24, 2], "tanh", &mut r);
        let cfg = DpSgdConfig::for_epsilon(3.0, 1e-5, n, 200, 300).unwrap();
        let mut opt = Sgd::new(1.0, 0.0);
        let rep = train(&mut ps, &mut opt, n, &cfg, |tape, p, i| {
            let row = Tensor::new(&[1, 2], x[2 * i..2 * i + 2].to_vec()).unwrap();
            net.forward(p, tape.constant(row), None)
                .cross_entropy(&[y[i]], None)
        })
        .unwrap();
        assert!(rep.epsilon <= 3.0 && rep.epsilon > 2.9, "{rep:?}");
        let tape = Tape::new();
        let p = ps.bind(&tape);
        let all = tape.constant(Tensor::new(&[n, 2], x).unwrap());
        let pred = net.forward(&p, all, None).value().argmax_last();
        let acc = pred.iter().zip(&y).filter(|(a, b)| a == b).count() as f64 / n as f64;
        // the noise differs in every run: 120 runs gave 0.79 to 0.96, and guessing gives about 0.53
        assert!(acc > 0.65, "{acc}");
        assert!(DpSgdConfig::for_epsilon(1.0, 1e-5, 10, 11, 1).is_err());
    }

    #[test]
    fn one_example_moves_the_sum_by_at_most_the_clip_norm() {
        let mut ps = ParamStore::new();
        ps.add("w.weight", Tensor::zeros(&[3]));
        for scale in [1e-3f32, 1.0, 1e6, f32::NAN] {
            let mut sum = vec![0.0; 3];
            call(&ps, |_, p, _| p.v(0).mul_scalar(scale).sum(), &mut sum);
            assert!(
                sum.iter().map(|v| v * v).sum::<f64>().sqrt() <= 0.5,
                "{sum:?}"
            );
        }
    }
    /// Gives the closure above the right lifetimes.
    fn call<F>(ps: &ParamStore, loss: F, sum: &mut [f64])
    where
        F: for<'t> Fn(&'t Tape, &Bound<'t>, usize) -> Var<'t>,
    {
        add_clipped(ps, &loss, 0, 0.5, sum);
    }
}
