//! Probability distributions.

use crate::special::{beta_inc, erf, erfc, gamma_p, ln_beta, ln_gamma};
use dsml_core::Rng;
use std::f64::consts::{PI, SQRT_2};

/// Common interface of continuous distributions.
pub trait Continuous {
    fn pdf(&self, x: f64) -> f64;
    fn cdf(&self, x: f64) -> f64;
    fn mean(&self) -> f64;
    fn variance(&self) -> f64;
    fn sample(&self, rng: &mut Rng) -> f64;
    fn ln_pdf(&self, x: f64) -> f64 {
        self.pdf(x).ln()
    }
    /// Inverse CDF; default uses bracketed bisection.
    fn ppf(&self, p: f64) -> f64 {
        let (mut lo, mut hi) = (-1.0, 1.0);
        while self.cdf(lo) > p {
            lo *= 2.0;
            if lo < -1e300 {
                break;
            }
        }
        while self.cdf(hi) < p {
            hi *= 2.0;
            if hi > 1e300 {
                break;
            }
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if self.cdf(mid) < p {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

/// Normal(μ, σ).
#[derive(Clone, Copy, Debug)]
pub struct Normal {
    pub mu: f64,
    pub sigma: f64,
}

impl Normal {
    pub fn new(mu: f64, sigma: f64) -> Self {
        Normal { mu, sigma }
    }
    pub fn standard() -> Self {
        Normal {
            mu: 0.0,
            sigma: 1.0,
        }
    }
}

/// Standard normal inverse CDF (Acklam's rational approximation + Newton refinement).
pub fn norm_ppf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    let pl = 0.02425;
    let x = if p < pl {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - pl {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    // One Halley step.
    let e = 0.5 * erfc(-x / SQRT_2) - p;
    let u = e * (2.0 * PI).sqrt() * (x * x / 2.0).exp();
    x - u / (1.0 + x * u / 2.0)
}

/// Standard normal CDF.
pub fn norm_cdf(x: f64) -> f64 {
    0.5 * erfc(-x / SQRT_2)
}

impl Continuous for Normal {
    fn pdf(&self, x: f64) -> f64 {
        let z = (x - self.mu) / self.sigma;
        (-0.5 * z * z).exp() / (self.sigma * (2.0 * PI).sqrt())
    }
    fn ln_pdf(&self, x: f64) -> f64 {
        let z = (x - self.mu) / self.sigma;
        -0.5 * z * z - self.sigma.ln() - 0.5 * (2.0 * PI).ln()
    }
    fn cdf(&self, x: f64) -> f64 {
        let z = (x - self.mu) / self.sigma;
        if z.abs() < 2.0 {
            0.5 * (1.0 + erf(z / SQRT_2))
        } else {
            norm_cdf(z)
        }
    }
    fn mean(&self) -> f64 {
        self.mu
    }
    fn variance(&self) -> f64 {
        self.sigma * self.sigma
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        rng.gaussian(self.mu, self.sigma)
    }
    fn ppf(&self, p: f64) -> f64 {
        self.mu + self.sigma * norm_ppf(p)
    }
}

/// Student's t with ν degrees of freedom.
#[derive(Clone, Copy, Debug)]
pub struct StudentT {
    pub df: f64,
}

impl Continuous for StudentT {
    fn pdf(&self, x: f64) -> f64 {
        let v = self.df;
        (ln_gamma((v + 1.0) / 2.0)
            - ln_gamma(v / 2.0)
            - 0.5 * (v * PI).ln()
            - (v + 1.0) / 2.0 * (1.0 + x * x / v).ln())
        .exp()
    }
    fn cdf(&self, x: f64) -> f64 {
        let v = self.df;
        let ib = beta_inc(v / 2.0, 0.5, v / (v + x * x));
        if x >= 0.0 {
            1.0 - 0.5 * ib
        } else {
            0.5 * ib
        }
    }
    fn mean(&self) -> f64 {
        if self.df > 1.0 {
            0.0
        } else {
            f64::NAN
        }
    }
    fn variance(&self) -> f64 {
        if self.df > 2.0 {
            self.df / (self.df - 2.0)
        } else {
            f64::INFINITY
        }
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        let z = rng.normal();
        let c = 2.0 * rng.gamma(self.df / 2.0);
        z / (c / self.df).sqrt()
    }
}

/// χ² distribution.
#[derive(Clone, Copy, Debug)]
pub struct ChiSquared {
    pub df: f64,
}

impl Continuous for ChiSquared {
    fn pdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let k = self.df / 2.0;
        ((k - 1.0) * x.ln() - x / 2.0 - k * 2f64.ln() - ln_gamma(k)).exp()
    }
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            0.0
        } else {
            gamma_p(self.df / 2.0, x / 2.0)
        }
    }
    fn mean(&self) -> f64 {
        self.df
    }
    fn variance(&self) -> f64 {
        2.0 * self.df
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        2.0 * rng.gamma(self.df / 2.0)
    }
}

/// F distribution.
#[derive(Clone, Copy, Debug)]
pub struct FDist {
    pub d1: f64,
    pub d2: f64,
}

impl Continuous for FDist {
    fn pdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let (a, b) = (self.d1, self.d2);
        (0.5 * (a * (a * x).ln() + b * b.ln() - (a + b) * (a * x + b).ln())
            - x.ln()
            - ln_beta(a / 2.0, b / 2.0))
        .exp()
    }
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            0.0
        } else {
            beta_inc(
                self.d1 / 2.0,
                self.d2 / 2.0,
                self.d1 * x / (self.d1 * x + self.d2),
            )
        }
    }
    fn mean(&self) -> f64 {
        if self.d2 > 2.0 {
            self.d2 / (self.d2 - 2.0)
        } else {
            f64::NAN
        }
    }
    fn variance(&self) -> f64 {
        let (a, b) = (self.d1, self.d2);
        if b > 4.0 {
            2.0 * b * b * (a + b - 2.0) / (a * (b - 2.0).powi(2) * (b - 4.0))
        } else {
            f64::NAN
        }
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        (2.0 * rng.gamma(self.d1 / 2.0) / self.d1) / (2.0 * rng.gamma(self.d2 / 2.0) / self.d2)
    }
}

/// Gamma(shape k, scale θ).
#[derive(Clone, Copy, Debug)]
pub struct GammaDist {
    pub shape: f64,
    pub scale: f64,
}

impl Continuous for GammaDist {
    fn pdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        ((self.shape - 1.0) * x.ln()
            - x / self.scale
            - ln_gamma(self.shape)
            - self.shape * self.scale.ln())
        .exp()
    }
    fn cdf(&self, x: f64) -> f64 {
        if x <= 0.0 {
            0.0
        } else {
            gamma_p(self.shape, x / self.scale)
        }
    }
    fn mean(&self) -> f64 {
        self.shape * self.scale
    }
    fn variance(&self) -> f64 {
        self.shape * self.scale * self.scale
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        rng.gamma(self.shape) * self.scale
    }
}

/// Beta(α, β).
#[derive(Clone, Copy, Debug)]
pub struct BetaDist {
    pub alpha: f64,
    pub beta: f64,
}

impl Continuous for BetaDist {
    fn pdf(&self, x: f64) -> f64 {
        if !(0.0..=1.0).contains(&x) {
            return 0.0;
        }
        ((self.alpha - 1.0) * x.ln() + (self.beta - 1.0) * (1.0 - x).ln()
            - ln_beta(self.alpha, self.beta))
        .exp()
    }
    fn cdf(&self, x: f64) -> f64 {
        beta_inc(self.alpha, self.beta, x)
    }
    fn mean(&self) -> f64 {
        self.alpha / (self.alpha + self.beta)
    }
    fn variance(&self) -> f64 {
        let s = self.alpha + self.beta;
        self.alpha * self.beta / (s * s * (s + 1.0))
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        rng.beta(self.alpha, self.beta)
    }
}

/// Exponential(λ).
#[derive(Clone, Copy, Debug)]
pub struct Exponential {
    pub lambda: f64,
}

impl Continuous for Exponential {
    fn pdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            0.0
        } else {
            self.lambda * (-self.lambda * x).exp()
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        if x < 0.0 {
            0.0
        } else {
            1.0 - (-self.lambda * x).exp()
        }
    }
    fn mean(&self) -> f64 {
        1.0 / self.lambda
    }
    fn variance(&self) -> f64 {
        1.0 / (self.lambda * self.lambda)
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        rng.exponential(self.lambda)
    }
    fn ppf(&self, p: f64) -> f64 {
        -(1.0 - p).ln() / self.lambda
    }
}

/// Uniform(a, b).
#[derive(Clone, Copy, Debug)]
pub struct Uniform {
    pub a: f64,
    pub b: f64,
}

impl Continuous for Uniform {
    fn pdf(&self, x: f64) -> f64 {
        if x < self.a || x > self.b {
            0.0
        } else {
            1.0 / (self.b - self.a)
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        ((x - self.a) / (self.b - self.a)).clamp(0.0, 1.0)
    }
    fn mean(&self) -> f64 {
        0.5 * (self.a + self.b)
    }
    fn variance(&self) -> f64 {
        (self.b - self.a).powi(2) / 12.0
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        rng.uniform(self.a, self.b)
    }
    fn ppf(&self, p: f64) -> f64 {
        self.a + p * (self.b - self.a)
    }
}

/// Laplace(μ, b).
#[derive(Clone, Copy, Debug)]
pub struct Laplace {
    pub mu: f64,
    pub b: f64,
}

impl Continuous for Laplace {
    fn pdf(&self, x: f64) -> f64 {
        (-(x - self.mu).abs() / self.b).exp() / (2.0 * self.b)
    }
    fn cdf(&self, x: f64) -> f64 {
        if x < self.mu {
            0.5 * ((x - self.mu) / self.b).exp()
        } else {
            1.0 - 0.5 * (-(x - self.mu) / self.b).exp()
        }
    }
    fn mean(&self) -> f64 {
        self.mu
    }
    fn variance(&self) -> f64 {
        2.0 * self.b * self.b
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        self.mu + rng.laplace(self.b)
    }
}

/// Poisson pmf.
pub fn poisson_pmf(k: u64, lambda: f64) -> f64 {
    (k as f64 * lambda.ln() - lambda - ln_gamma(k as f64 + 1.0)).exp()
}

/// Poisson cdf.
pub fn poisson_cdf(k: u64, lambda: f64) -> f64 {
    1.0 - gamma_p(k as f64 + 1.0, lambda)
}

/// Binomial pmf.
pub fn binomial_pmf(k: u64, n: u64, p: f64) -> f64 {
    if k > n {
        return 0.0;
    }
    let lc = ln_gamma(n as f64 + 1.0) - ln_gamma(k as f64 + 1.0) - ln_gamma((n - k) as f64 + 1.0);
    (lc + k as f64 * p.ln() + (n - k) as f64 * (1.0 - p).ln()).exp()
}

/// Binomial cdf.
pub fn binomial_cdf(k: u64, n: u64, p: f64) -> f64 {
    if k >= n {
        return 1.0;
    }
    1.0 - beta_inc(k as f64 + 1.0, (n - k) as f64, p)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn known_values() {
        let n = Normal::standard();
        assert!((n.cdf(1.96) - 0.975_002_104_851_78).abs() < 1e-9);
        assert!((norm_ppf(0.975) - 1.959_963_984_540_054).abs() < 1e-9);
        assert!((n.ppf(0.001) + 3.090_232_306_167_813_5).abs() < 1e-8);
        let t = StudentT { df: 10.0 };
        assert!((t.cdf(2.228_138_851_964_938) - 0.975).abs() < 1e-8);
        assert!((t.ppf(0.975) - 2.228_138_851_964_938).abs() < 1e-6);
        let c = ChiSquared { df: 3.0 };
        assert!((c.cdf(7.814_727_903_251_178) - 0.95).abs() < 1e-8);
        let f = FDist { d1: 5.0, d2: 10.0 };
        assert!((f.cdf(3.325_834_530_413_011) - 0.95).abs() < 1e-7);
        assert!((poisson_pmf(2, 3.0) - 0.224_041_807_655_388_6).abs() < 1e-12);
        assert!((binomial_cdf(3, 10, 0.5) - 0.171_875).abs() < 1e-10);
    }
}
