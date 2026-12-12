//! Federated averaging (McMahan et al. 2017) with optional client-level differential privacy
//! (clip + Gaussian noise, DP-FedAvg) and pairwise-mask secure aggregation (Bonawitz et al. 2017, simplified:
//! no dropout recovery).

use dsml_core::{DsmlError, Result, Rng};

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
    /// Gaussian noise multiplier σ (std = σ · clip / m); requires `clip_norm`.
    pub noise_multiplier: f64,
    pub secure_aggregation: bool,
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
            seed: 0,
        }
    }
}

/// Pairwise cancelling masks: client i adds Σ_{j>i} PRG(s_ij) − Σ_{j<i} PRG(s_ji).
/// Their sum over all participating clients is exactly zero, so the server learns only the aggregate.
pub fn pairwise_masks(n_clients: usize, dim: usize, round_seed: u64) -> Vec<Vec<f64>> {
    let mut masks = vec![vec![0.0; dim]; n_clients];
    for i in 0..n_clients {
        for j in i + 1..n_clients {
            let mut prg = Rng::new(
                round_seed ^ ((i as u64) << 32 | j as u64).wrapping_mul(0x9E3779B97F4A7C15),
            );
            for d in 0..dim {
                let m = prg.uniform(-1e3, 1e3);
                masks[i][d] += m;
                masks[j][d] -= m;
            }
        }
    }
    masks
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
    let mut rng = Rng::new(cfg.seed);
    let mut global = init;
    let dim = global.len();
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
        let masks = if cfg.secure_aggregation {
            pairwise_masks(k, dim, cfg.seed.wrapping_add(round as u64))
        } else {
            vec![vec![0.0; dim]; k]
        };
        let mut agg = vec![0.0; dim];
        let mut norm_acc = 0.0;
        for (slot, &c) in chosen.iter().enumerate() {
            let mut local_rng = rng.fork(round as u64 * 1_000_003 + c as u64);
            let w = clients[c].local_train(&global, cfg.local_epochs, cfg.lr, &mut local_rng);
            let mut delta: Vec<f64> = w.iter().zip(&global).map(|(a, b)| a - b).collect();
            let nrm = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
            norm_acc += nrm;
            if let Some(cn) = cfg.clip_norm {
                let s = (cn / nrm.max(1e-12)).min(1.0);
                delta.iter_mut().for_each(|v| *v *= s);
            }
            // what the client actually uploads: weighted delta + mask (looks random to the server)
            for d in 0..dim {
                agg[d] += weights[slot] / wsum * delta[d] + masks[slot][d];
            }
        }
        // masks cancel in the sum, leaving the weighted mean delta
        for d in 0..dim {
            let mut v = agg[d];
            if let Some(cn) = cfg.clip_norm {
                v += rng.gaussian(0.0, cfg.noise_multiplier * cn / k as f64);
            }
            global[d] += v;
        }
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
        let m = pairwise_masks(4, 3, 9);
        for d in 0..3 {
            assert!(m.iter().map(|v| v[d]).sum::<f64>().abs() < 1e-9);
        }
    }
}
