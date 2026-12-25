//! Differential-privacy noise that is safe to publish.
//!
//! Two classic mistakes break the privacy promise of textbook noise: a predictable generator
//! (the noise can be subtracted again) and floating-point sampling (the low bits of the result
//! reveal the true value; Mironov 2012). Here the noise comes from [`SecureRng`], is sampled
//! exactly in integer arithmetic (Canonne, Kamath and Steinke 2020), and is added on a fixed
//! grid, so every published value is a multiple of the grid step whatever the input was.

use crate::rng::SecureRng;
use dsml_core::{DsmlError, Result};

/// `true` with probability `num / den` (which must be at most 1).
fn bernoulli(num: u128, den: u128, r: &mut SecureRng) -> bool {
    r.below(den) < num
}

/// `true` with probability exp(-num/den), exactly.
fn bernoulli_exp(num: u128, den: u128, r: &mut SecureRng) -> bool {
    for _ in 0..num / den {
        if !bernoulli_exp_unit(1, 1, r) {
            return false;
        }
    }
    bernoulli_exp_unit(num % den, den, r)
}

fn bernoulli_exp_unit(num: u128, den: u128, r: &mut SecureRng) -> bool {
    let mut k = 1u128;
    while bernoulli(num, den * k, r) {
        k += 1;
    }
    k % 2 == 1
}

/// Integer `x` with probability proportional to exp(-|x| · den / num): Laplace noise of scale num/den.
fn discrete_laplace(num: u128, den: u128, r: &mut SecureRng) -> i128 {
    loop {
        let u = r.below(num);
        if !bernoulli_exp(u, num, r) {
            continue;
        }
        let mut v = 0u128;
        while bernoulli_exp(1, 1, r) {
            v += 1;
        }
        let y = ((u + num * v) / den) as i128;
        let negative = bernoulli(1, 2, r);
        if negative && y == 0 {
            continue;
        }
        return if negative { -y } else { y };
    }
}

/// Integer `x` with probability proportional to exp(-x² / 2σ²).
fn discrete_gaussian(sigma: u128, r: &mut SecureRng) -> i128 {
    let t = sigma + 1;
    let var = sigma * sigma;
    loop {
        let y = discrete_laplace(t, 1, r);
        let d = (y.unsigned_abs() * t).abs_diff(var);
        if bernoulli_exp(d * d, 2 * var * t * t, r) {
            return y;
        }
    }
}

/// Resolution: the noise scale spans 2^20 to 2^21 grid steps.
const RESOLUTION: i32 = 20;

/// The largest power of two that is at most `x`.
fn pow2_floor(x: f64) -> f64 {
    let mut e = x.log2().floor();
    while 2f64.powf(e) > x {
        e -= 1.0;
    }
    2f64.powf(e)
}

fn check(value: f64, sensitivity: f64, epsilon: f64) -> Result<()> {
    if !value.is_finite() {
        return Err(DsmlError::invalid("the value must be finite"));
    }
    let sane = |v: f64| (1e-150..1e150).contains(&v);
    if !sane(sensitivity) || !sane(epsilon) {
        return Err(DsmlError::invalid(
            "sensitivity and epsilon must be positive and finite",
        ));
    }
    Ok(())
}

/// Add integer noise on the grid. The value is rounded first; that can add up to one step to the
/// sensitivity, which the callers have accounted for.
fn on_grid(value: f64, grid: f64, noise: i128) -> f64 {
    let steps = (value / grid).round_ties_even_compat();
    (steps + noise as f64) * grid
}

trait RoundTies {
    fn round_ties_even_compat(self) -> f64;
}
impl RoundTies for f64 {
    /// `f64::round_ties_even` (stable since Rust 1.77; the minimum here is 1.75).
    fn round_ties_even_compat(self) -> f64 {
        let r = self.round();
        if (self - self.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
            r - self.signum()
        } else {
            r
        }
    }
}

/// `value` + Laplace noise of scale sensitivity/ε: ε-differentially private.
pub fn laplace(value: f64, sensitivity: f64, epsilon: f64, r: &mut SecureRng) -> Result<f64> {
    check(value, sensitivity, epsilon)?;
    let grid = pow2_floor(sensitivity / epsilon) / 2f64.powi(RESOLUTION);
    // scale in grid steps, always rounded up (more noise, never less); +1 covers the rounding of the value
    let scale = ((sensitivity / grid + 1.0) / epsilon).ceil() + 1.0;
    if !(1.0..1e30).contains(&scale) {
        return Err(DsmlError::invalid(
            "epsilon is out of the supported range for this sensitivity",
        ));
    }
    Ok(on_grid(value, grid, discrete_laplace(scale as u128, 1, r)))
}

/// `value` + Gaussian noise of standard deviation `sigma`, for a statistic with the given sensitivity.
pub fn gaussian(value: f64, sensitivity: f64, sigma: f64, r: &mut SecureRng) -> Result<f64> {
    let mut v = [value];
    gaussian_vec(&mut v, sensitivity, sigma, r)?;
    Ok(v[0])
}

/// Add independent Gaussian noise to every value of a vector whose **L2** sensitivity is
/// `sensitivity`. Rounding a vector to the grid can add √d steps to that sensitivity, so σ is
/// raised by the same proportion.
pub fn gaussian_vec(
    values: &mut [f64],
    sensitivity: f64,
    sigma: f64,
    r: &mut SecureRng,
) -> Result<()> {
    check(0.0, sensitivity, sigma)?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(DsmlError::invalid("the values must be finite"));
    }
    let grid = pow2_floor(sigma) / 2f64.powi(RESOLUTION);
    let steps = (sigma / grid * (1.0 + grid * (values.len() as f64).sqrt() / sensitivity)).ceil();
    // above this, squares in the sampler would overflow; the sensitivity is far below the noise
    if !(1.0..1e8).contains(&steps) {
        return Err(DsmlError::invalid(
            "sigma is out of the supported range for this sensitivity",
        ));
    }
    for v in values {
        *v = on_grid(*v, grid, discrete_gaussian(steps as u128, r));
    }
    Ok(())
}

/// The smallest σ this module can prove (ε, δ)-private for one release.
///
/// It uses the better of the classic bound (valid only for ε ≤ 1) and the zero-concentrated
/// bound ρ + 2·√(ρ·ln(1/δ)) = ε with ρ = Δ²/2σ², which holds for every ε.
pub fn gaussian_sigma(sensitivity: f64, epsilon: f64, delta: f64) -> Result<f64> {
    check(0.0, sensitivity, epsilon)?;
    if !(delta > 0.0 && delta < 1.0) {
        return Err(DsmlError::invalid("delta must be between 0 and 1"));
    }
    let l = (1.0 / delta).ln();
    // stable form of √(l + ε) − √l
    let root = epsilon / ((l + epsilon).sqrt() + l.sqrt());
    let zcdp = sensitivity / (2f64.sqrt() * root);
    if epsilon <= 1.0 {
        let classic = sensitivity * (2.0 * (1.25 / delta).ln()).sqrt() / epsilon;
        return Ok(classic.min(zcdp));
    }
    Ok(zcdp)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moments(v: &[f64]) -> (f64, f64) {
        let n = v.len() as f64;
        let m = v.iter().sum::<f64>() / n;
        (
            m,
            (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt(),
        )
    }

    #[test]
    fn noise_has_the_right_shape() {
        let mut r = SecureRng::new();
        let n = 40_000;
        let l: Vec<f64> = (0..n)
            .map(|_| laplace(10.0, 2.0, 0.5, &mut r).unwrap())
            .collect();
        let (m, s) = moments(&l);
        let want = 4.0 * 2f64.sqrt();
        assert!(
            (m - 10.0).abs() < 0.15 && (s / want - 1.0).abs() < 0.05,
            "{m} {s}"
        );
        let g: Vec<f64> = (0..n)
            .map(|_| gaussian(-3.0, 1.0, 1.5, &mut r).unwrap())
            .collect();
        let (m, s) = moments(&g);
        assert!(
            (m + 3.0).abs() < 0.04 && (s / 1.5 - 1.0).abs() < 0.03,
            "{m} {s}"
        );
        // tails: 4.55% of a normal lies beyond two sigma, e^-2 = 13.5% of a Laplace beyond two scales
        let far = g.iter().filter(|v| (*v + 3.0).abs() > 3.0).count() as f64 / n as f64;
        assert!((far - 0.0455).abs() < 0.006, "{far}");
        let far = l.iter().filter(|v| (*v - 10.0).abs() > 8.0).count() as f64 / n as f64;
        assert!((far - 0.1353).abs() < 0.01, "{far}");
    }

    /// Whatever the input, results lie on the same grid: the low bits cannot leak it.
    #[test]
    fn results_lie_on_a_fixed_grid() {
        let mut r = SecureRng::new();
        let grid = 1.0 / 2f64.powi(RESOLUTION);
        for v in [0.0, 1e-9, 0.1, 1.0 / 3.0, 12345.678] {
            for _ in 0..50 {
                let x = laplace(v, 1.0, 1.0, &mut r).unwrap() / grid;
                assert_eq!(x, x.round());
            }
        }
    }

    /// The defining inequality, checked on small discrete Laplace noise.
    #[test]
    fn discrete_laplace_is_private() {
        let mut r = SecureRng::new();
        let mut c = [0f64; 7];
        for _ in 0..200_000 {
            let x = discrete_laplace(2, 1, &mut r);
            if x.abs() <= 3 {
                c[(x + 3) as usize] += 1.0;
            }
        }
        for w in c.windows(2) {
            let ratio = (w[0] / w[1]).ln().abs();
            assert!((ratio - 0.5).abs() < 0.05, "{ratio}");
        }
    }

    #[test]
    fn sigma_and_bad_input() {
        let s = gaussian_sigma(1.0, 0.5, 1e-5).unwrap();
        assert!(s <= (2.0 * (1.25e5f64).ln()).sqrt() / 0.5 + 1e-12);
        assert!(gaussian_sigma(1.0, 8.0, 1e-5).unwrap() < gaussian_sigma(1.0, 1.0, 1e-5).unwrap());
        let mut r = SecureRng::new();
        assert!(laplace(f64::NAN, 1.0, 1.0, &mut r).is_err());
        assert!(laplace(1.0, 1.0, 0.0, &mut r).is_err());
        assert!(laplace(1.0, 0.0, 1.0, &mut r).is_err());
        assert!(gaussian(1.0, 1.0, -1.0, &mut r).is_err());
        assert!(gaussian_sigma(1.0, 1.0, 0.0).is_err());
    }
}
