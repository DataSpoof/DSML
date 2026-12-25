//! Privacy accounting for noisy gradient descent (DP-SGD).
//!
//! Adding up the ε of every step gives useless numbers after a few hundred steps. The Rényi accountant
//! (Mironov, Talwar and Zhang 2019) tracks a whole curve of privacy losses for the
//! Gaussian mechanism on random subsamples, and converts it to one (ε, δ) at the end.

use dsml_core::{DsmlError, Result};

/// Rényi orders that are tracked.
fn orders() -> impl Iterator<Item = u32> {
    (2..=64)
        .chain((68..=256).step_by(4))
        .chain((288..=1024).step_by(32))
}

/// ln(eᵃ + eᵇ)
fn ln_add(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    if lo == f64::NEG_INFINITY {
        hi
    } else {
        hi + (lo - hi).exp().ln_1p()
    }
}

/// Rényi divergence of order `alpha` of one step.
///
/// RDP(α) = ln( Σᵢ C(α,i) (1−q)^(α−i) qⁱ exp((i² − i) / 2σ²) ) / (α − 1)
fn step_rdp(alpha: u32, q: f64, sigma: f64) -> f64 {
    let a = f64::from(alpha);
    if q == 1.0 {
        return a / (2.0 * sigma * sigma);
    }
    let mut ln_binomial = 0.0;
    let mut sum = f64::NEG_INFINITY;
    for i in 0..=alpha {
        let k = f64::from(i);
        let term =
            ln_binomial + (a - k) * (-q).ln_1p() + k * q.ln() + (k * k - k) / (2.0 * sigma * sigma);
        sum = ln_add(sum, term);
        ln_binomial += ((a - k) / (k + 1.0)).ln();
    }
    sum.max(0.0) / (a - 1.0)
}

/// Accumulates the privacy loss of training steps.
#[derive(Clone, Debug)]
pub struct Accountant {
    rdp: Vec<(u32, f64)>,
}

impl Default for Accountant {
    fn default() -> Self {
        Self::new()
    }
}

impl Accountant {
    pub fn new() -> Self {
        Accountant {
            rdp: orders().map(|a| (a, 0.0)).collect(),
        }
    }
    /// Record `steps` steps in which every record took part independently with probability
    /// `sample_rate`, and Gaussian noise of `noise_multiplier` times the clipping norm was added
    /// to the sum of the gradients.
    pub fn record(&mut self, sample_rate: f64, noise_multiplier: f64, steps: usize) -> Result<()> {
        if !(sample_rate > 0.0 && sample_rate <= 1.0)
            || !(noise_multiplier > 0.0 && noise_multiplier.is_finite())
        {
            return Err(DsmlError::invalid(
                "the sample rate must be in (0, 1] and the noise multiplier positive",
            ));
        }
        for (a, total) in &mut self.rdp {
            *total += steps as f64 * step_rdp(*a, sample_rate, noise_multiplier);
        }
        Ok(())
    }
    /// The ε for which everything recorded so far is (ε, δ)-differentially private.
    pub fn epsilon(&self, delta: f64) -> Result<f64> {
        if !(delta > 0.0 && delta < 1.0) {
            return Err(DsmlError::invalid("delta must be between 0 and 1"));
        }
        if self.rdp.iter().all(|r| r.1 == 0.0) {
            return Ok(0.0);
        }
        let best = self
            .rdp
            .iter()
            .map(|&(a, r)| {
                let a = f64::from(a);
                r + (-1.0 / a).ln_1p() - (delta.ln() + a.ln()) / (a - 1.0)
            })
            .fold(f64::INFINITY, f64::min);
        Ok(best.max(0.0))
    }
}

/// The smallest noise multiplier (to 0.1%) that keeps `steps` steps within (`epsilon`, `delta`).
pub fn noise_for(epsilon: f64, delta: f64, sample_rate: f64, steps: usize) -> Result<f64> {
    if !(epsilon > 0.0) {
        return Err(DsmlError::invalid("epsilon must be positive"));
    }
    let spent = |sigma: f64| {
        let mut a = Accountant::new();
        a.record(sample_rate, sigma, steps)?;
        a.epsilon(delta)
    };
    let (mut lo, mut hi) = (0.0, 1.0);
    while spent(hi)? > epsilon {
        (lo, hi) = (hi, hi * 2.0);
        if hi > 1e6 {
            return Err(DsmlError::invalid(
                "no amount of noise reaches this epsilon",
            ));
        }
    }
    while hi - lo > 1e-3 * hi {
        let mid = (lo + hi) / 2.0;
        if spent(mid)? > epsilon {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The closed form against direct numerical integration of the divergence.
    #[test]
    fn matches_numerical_integration() {
        for (alpha, q, s) in [
            (2, 0.01, 1.0),
            (5, 0.1, 1.5),
            (16, 0.02, 2.0),
            (8, 1.0, 3.0),
        ] {
            let (lo, hi, n) = (-20.0 * s, 60.0 * s, 400_000);
            let h = (hi - lo) / f64::from(n);
            let integral: f64 = (0..=n)
                .map(|i| {
                    let z = lo + h * f64::from(i);
                    let base = (-z * z / (2.0 * s * s)).exp();
                    let ratio: f64 = 1.0 - q + q * ((2.0 * z - 1.0) / (2.0 * s * s)).exp();
                    base * ratio.powi(alpha as i32)
                })
                .sum::<f64>()
                * h
                / (s * (2.0 * std::f64::consts::PI).sqrt());
            let want = integral.ln() / f64::from(alpha - 1);
            let got = step_rdp(alpha, q, s);
            assert!(
                (got / want - 1.0).abs() < 1e-3,
                "{alpha} {q} {s}: {got} vs {want}"
            );
        }
    }

    #[test]
    fn epsilon_behaves_and_noise_inverts_it() {
        let eps = |q, s, n| {
            let mut a = Accountant::new();
            a.record(q, s, n).unwrap();
            a.epsilon(1e-5).unwrap()
        };
        assert_eq!(Accountant::new().epsilon(1e-5).unwrap(), 0.0);
        assert!(eps(0.01, 1.1, 1000) < eps(0.01, 1.1, 5000));
        assert!(eps(0.01, 1.1, 1000) < eps(0.02, 1.1, 1000));
        assert!(eps(0.01, 2.0, 1000) < eps(0.01, 1.1, 1000));
        let s = noise_for(3.0, 1e-5, 0.02, 2000).unwrap();
        let e = eps(0.02, s, 2000);
        assert!(e <= 3.0 && e > 2.95, "{s} {e}");
        assert!(Accountant::new().record(0.0, 1.0, 1).is_err());
        assert!(Accountant::new().record(0.1, 0.0, 1).is_err());
    }
}
