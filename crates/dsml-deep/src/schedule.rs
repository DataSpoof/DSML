//! Learning-rate schedules: `lr(step)` given a base learning rate.

use std::f32::consts::PI;

#[derive(Clone, Debug, dsml_derive::State)]
pub enum Schedule {
    Constant,
    /// Multiply by `gamma` every `step_size` steps.
    Step {
        step_size: usize,
        gamma: f32,
    },
    /// Exponential decay per step.
    Exponential {
        gamma: f32,
    },
    /// Cosine annealing to `min_lr` over `t_max` steps.
    Cosine {
        t_max: usize,
        min_lr: f32,
    },
    /// Linear warm-up then cosine decay (Transformer / LLM default).
    WarmupCosine {
        warmup: usize,
        total: usize,
        min_lr: f32,
    },
    /// One-cycle policy (Smith 2018): ramp up to `max_lr` then anneal.
    OneCycle {
        total: usize,
        max_lr: f32,
        pct_start: f32,
    },
}
impl Schedule {
    pub fn lr(&self, base: f32, step: usize) -> f32 {
        let s = step as f32;
        match *self {
            Schedule::Constant => base,
            Schedule::Step { step_size, gamma } => {
                base * gamma.powi((step / step_size.max(1)) as i32)
            }
            Schedule::Exponential { gamma } => base * gamma.powf(s),
            Schedule::Cosine { t_max, min_lr } => {
                min_lr
                    + 0.5
                        * (base - min_lr)
                        * (1.0 + (PI * (s / t_max.max(1) as f32).min(1.0)).cos())
            }
            Schedule::WarmupCosine {
                warmup,
                total,
                min_lr,
            } => {
                if step < warmup {
                    base * (s + 1.0) / warmup as f32
                } else {
                    let p = ((s - warmup as f32) / (total.saturating_sub(warmup)).max(1) as f32)
                        .min(1.0);
                    min_lr + 0.5 * (base - min_lr) * (1.0 + (PI * p).cos())
                }
            }
            Schedule::OneCycle {
                total,
                max_lr,
                pct_start,
            } => {
                let up = (total as f32 * pct_start).max(1.0);
                if s < up {
                    base + (max_lr - base) * s / up
                } else {
                    let p = ((s - up) / (total as f32 - up).max(1.0)).min(1.0);
                    base / 1e4 + 0.5 * (max_lr - base / 1e4) * (1.0 + (PI * p).cos())
                }
            }
        }
    }
}

/// Reduce the LR by `factor` when a monitored loss stops improving for `patience` epochs.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct ReduceOnPlateau {
    pub factor: f32,
    pub patience: usize,
    pub min_lr: f32,
    best: f32,
    bad: usize,
}
impl ReduceOnPlateau {
    pub fn new(factor: f32, patience: usize) -> Self {
        ReduceOnPlateau {
            factor,
            patience,
            min_lr: 1e-7,
            best: f32::INFINITY,
            bad: 0,
        }
    }
    /// Returns the new learning rate.
    pub fn step(&mut self, loss: f32, lr: f32) -> f32 {
        if loss < self.best - 1e-6 {
            self.best = loss;
            self.bad = 0;
            lr
        } else {
            self.bad += 1;
            if self.bad > self.patience {
                self.bad = 0;
                (lr * self.factor).max(self.min_lr)
            } else {
                lr
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn schedules() {
        let w = Schedule::WarmupCosine {
            warmup: 10,
            total: 110,
            min_lr: 0.0,
        };
        assert!(w.lr(1.0, 0) < 0.2 && (w.lr(1.0, 9) - 1.0).abs() < 1e-6);
        assert!(w.lr(1.0, 110) < 1e-6);
        assert_eq!(
            Schedule::Step {
                step_size: 10,
                gamma: 0.5
            }
            .lr(1.0, 25),
            0.25
        );
        let oc = Schedule::OneCycle {
            total: 100,
            max_lr: 1.0,
            pct_start: 0.3,
        };
        assert!((oc.lr(0.04, 30) - 1.0).abs() < 1e-3 && oc.lr(0.04, 100) < 0.01);
        let mut r = ReduceOnPlateau::new(0.5, 1);
        let mut lr = 1.0;
        for l in [1.0, 0.9, 0.95, 0.96, 0.97] {
            lr = r.step(l, lr);
        }
        assert_eq!(lr, 0.5);
    }
}
