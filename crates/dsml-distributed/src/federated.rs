//! Federated averaging (McMahan et al. 2017) with optional client-level differential privacy
//! (clip + Gaussian noise, DP-FedAvg), [secure aggregation](crate::secagg) and
//! [robust aggregation](crate::robust) against malicious clients.
//!
//! This is a simulation in one process. In a deployment, run the steps of [`crate::secagg`] on the
//! clients themselves.

use crate::robust::Aggregator;
use crate::secagg;
use dsml_core::{DsmlError, Result, Rng};
use dsml_security::{dpnoise, SecureRng};

/// A federated client: trains locally from the global model and returns its new weights.
pub trait Client: Send {
    fn n_samples(&self) -> usize;
    fn local_train(&mut self, global: &[f64], epochs: usize, lr: f64, rng: &mut Rng) -> Vec<f64>;
}

#[derive(Clone, Debug)]
pub struct FedConfig {
    pub rounds: usize,
    pub clients_per_round: usize,
    pub local_epochs: usize,
    pub lr: f64,
    /// L2 clip on each client's model delta (None = no clipping).
    pub clip_norm: Option<f64>,
    /// Gaussian noise multiplier σ (std = σ · clip / m); requires `clip_norm`. The noise is
    /// cryptographically secure, so runs with noise are not reproducible from `seed`.
    pub noise_multiplier: f64,
    /// Hide the individual updates from the server; needs at least 2 clients per round.
    pub secure_aggregation: bool,
    /// How updates are combined. Anything but the mean excludes `secure_aggregation`.
    pub aggregator: Aggregator,
    pub seed: u64,
}
impl Default for FedConfig {
    fn default() -> Self {
        FedConfig {
            rounds: 20,
            clients_per_round: 5,
            local_epochs: 1,
            lr: 0.1,
            clip_norm: None,
            noise_multiplier: 0.0,
            secure_aggregation: false,
            aggregator: Aggregator::Mean,
            seed: 0,
        }
    }
}

impl<C: Client + ?Sized> Client for Box<C> {
    fn n_samples(&self) -> usize {
        (**self).n_samples()
    }
    fn local_train(&mut self, global: &[f64], epochs: usize, lr: f64, rng: &mut Rng) -> Vec<f64> {
        (**self).local_train(global, epochs, lr, rng)
    }
}

/// Run FedAvg; returns (global model, per-round mean client delta norm).
pub fn fed_avg<C: Client>(
    clients: &mut [C],
    init: Vec<f64>,
    cfg: &FedConfig,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if clients.is_empty() {
        return Err(DsmlError::invalid("no clients"));
    }
    if cfg.noise_multiplier > 0.0 && cfg.clip_norm.is_none() {
        return Err(DsmlError::invalid("DP noise requires clip_norm"));
    }
    if cfg.secure_aggregation && cfg.aggregator != Aggregator::Mean {
        return Err(DsmlError::invalid(
            "robust aggregation must see individual updates, which secure aggregation hides",
        ));
    }
    if cfg.noise_multiplier > 0.0 && cfg.aggregator != Aggregator::Mean {
        return Err(DsmlError::invalid(
            "the privacy guarantee of the noise holds for the mean only",
        ));
    }
    let mut rng = Rng::new(cfg.seed);
    let mut global = init;
    let mut norms = vec![];
    for round in 0..cfg.rounds {
        let k = cfg.clients_per_round.clamp(1, clients.len());
        let chosen = rng.sample_without_replacement(clients.len(), k);
        // with DP the weights must not depend on private sample counts → uniform weighting
        let weights: Vec<f64> = if cfg.clip_norm.is_some() {
            vec![1.0; k]
        } else {
            chosen
                .iter()
                .map(|&c| clients[c].n_samples() as f64)
                .collect()
        };
        let wsum: f64 = weights.iter().sum();
        let mut updates = Vec::with_capacity(k);
        let mut norm_acc = 0.0;
        for &c in &chosen {
            let mut local_rng = rng.fork(round as u64 * 1_000_003 + c as u64);
            let w = clients[c].local_train(&global, cfg.local_epochs, cfg.lr, &mut local_rng);
            let mut delta: Vec<f64> = w.iter().zip(&global).map(|(a, b)| a - b).collect();
            let nrm = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
            norm_acc += nrm;
            if let Some(cn) = cfg.clip_norm {
                let s = (cn / nrm.max(1e-12)).min(1.0);
                delta.iter_mut().for_each(|v| *v *= s);
            }
            updates.push(delta);
        }
        let mut agg = if cfg.secure_aggregation {
            for (u, w) in updates.iter_mut().zip(&weights) {
                u.iter_mut().for_each(|v| *v *= w / wsum);
            }
            let id = [cfg.seed.to_le_bytes(), (round as u64).to_le_bytes()].concat();
            secagg::simulate(&id, &updates)?
        } else {
            cfg.aggregator.combine(&updates, &weights)?
        };
        if let (Some(clip), true) = (cfg.clip_norm, cfg.noise_multiplier > 0.0) {
            // one client changes the mean by at most clip / k
            let sensitivity = clip / k as f64;
            let sigma = cfg.noise_multiplier * sensitivity;
            dpnoise::gaussian_vec(&mut agg, sensitivity, sigma, &mut SecureRng::new())?;
        }
        global.iter_mut().zip(&agg).for_each(|(g, a)| *g += a);
        norms.push(norm_acc / k as f64);
    }
    Ok((global, norms))
}

#[cfg(test)]
mod tests {
    use super::*;
    struct LinClient {
        x: Vec<f64>,
        y: Vec<f64>,
    }
    impl Client for LinClient {
        fn n_samples(&self) -> usize {
            self.x.len()
        }
        fn local_train(
            &mut self,
            global: &[f64],
            epochs: usize,
            lr: f64,
            _rng: &mut Rng,
        ) -> Vec<f64> {
            let mut w = global.to_vec();
            for _ in 0..epochs {
                let n = self.x.len() as f64;
                let (mut g0, mut g1) = (0.0, 0.0);
                for (x, y) in self.x.iter().zip(&self.y) {
                    let e = w[0] * x + w[1] - y;
                    g0 += 2.0 * e * x / n;
                    g1 += 2.0 * e / n;
                }
                w[0] -= lr * g0;
                w[1] -= lr * g1;
            }
            w
        }
    }
    fn clients(seed: u64) -> Vec<LinClient> {
        let mut rng = Rng::new(seed);
        (0..10)
            .map(|c| {
                // non-IID: each client sees a different x range
                let x: Vec<f64> = (0..50).map(|_| c as f64 * 0.3 + rng.normal()).collect();
                let y = x
                    .iter()
                    .map(|v| 2.0 * v - 1.0 + 0.1 * rng.normal())
                    .collect();
                LinClient { x, y }
            })
            .collect()
    }
    #[test]
    fn fedavg_variants_converge() {
        let base = FedConfig {
            rounds: 60,
            clients_per_round: 5,
            local_epochs: 5,
            lr: 0.05,
            ..Default::default()
        };
        let (w, _) = fed_avg(&mut clients(1), vec![0.0, 0.0], &base).unwrap();
        assert!(
            (w[0] - 2.0).abs() < 0.05 && (w[1] + 1.0).abs() < 0.05,
            "{w:?}"
        );
        let sa = FedConfig {
            secure_aggregation: true,
            ..base.clone()
        };
        let (w2, _) = fed_avg(&mut clients(1), vec![0.0, 0.0], &sa).unwrap();
        assert!(
            w.iter().zip(&w2).all(|(a, b)| (a - b).abs() < 1e-6),
            "masks must cancel: {w:?} vs {w2:?}"
        );
        let dp = FedConfig {
            clip_norm: Some(1.0),
            noise_multiplier: 0.1,
            rounds: 120,
            ..base
        };
        let (w3, _) = fed_avg(&mut clients(1), vec![0.0, 0.0], &dp).unwrap();
        assert!((w3[0] - 2.0).abs() < 0.3, "{w3:?}");
    }

    /// A client that pushes the model away as hard as it can.
    struct Attacker;
    impl Client for Attacker {
        fn n_samples(&self) -> usize {
            1_000_000
        }
        fn local_train(&mut self, g: &[f64], _: usize, _: f64, _: &mut Rng) -> Vec<f64> {
            g.iter().map(|v| v - 100.0).collect()
        }
    }
    #[test]
    fn robust_aggregation_and_invalid_combinations() {
        let team = || -> Vec<Box<dyn Client>> {
            let mut v: Vec<Box<dyn Client>> = vec![Box::new(Attacker)];
            v.extend(
                clients(1)
                    .into_iter()
                    .map(|c| Box::new(c) as Box<dyn Client>),
            );
            v
        };
        let cfg = |aggregator| FedConfig {
            rounds: 60,
            clients_per_round: 11,
            local_epochs: 5,
            lr: 0.05,
            aggregator,
            ..Default::default()
        };
        let error = |c: &FedConfig| {
            let (w, _) = fed_avg(&mut team(), vec![0.0, 0.0], c).unwrap();
            (w[0] - 2.0).abs() + (w[1] + 1.0).abs()
        };
        assert!(error(&cfg(Aggregator::Mean)) > 1000.0);
        let e = error(&cfg(Aggregator::TrimmedMean { f: 1 }));
        assert!(e < 0.2, "{e}");
        let bad = FedConfig {
            secure_aggregation: true,
            ..cfg(Aggregator::Median)
        };
        assert!(fed_avg(&mut team(), vec![0.0, 0.0], &bad).is_err());
    }
}
