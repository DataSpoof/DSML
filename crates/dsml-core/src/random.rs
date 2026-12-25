//! Reproducible random number generation (xoshiro256** seeded by SplitMix64).
//!
//! The same seed always gives the same stream on every platform, which is what makes
//! DSML experiments reproducible. `fork` derives independent streams for parallel
//! workers deterministically.

/// Seedable PRNG.
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
    cached_normal: Option<f64>,
}

impl crate::state::Stateful for Rng {
    fn to_state(&self) -> crate::Result<crate::state::State> {
        crate::state::Stateful::to_state(&(self.s, self.cached_normal))
    }
    fn from_state(st: &crate::state::State) -> crate::Result<Self> {
        let (s, cached_normal) =
            <([u64; 4], Option<f64>) as crate::state::Stateful>::from_state(st)?;
        if s == [0; 4] {
            return Err(crate::DsmlError::invalid(
                "corrupt model state: all-zero RNG state",
            ));
        }
        Ok(Rng { s, cached_normal })
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Rng {
    /// Create from a seed.
    pub fn new(seed: u64) -> Self {
        let mut st = seed;
        let s = [
            splitmix64(&mut st),
            splitmix64(&mut st),
            splitmix64(&mut st),
            splitmix64(&mut st),
        ];
        Rng {
            s,
            cached_normal: None,
        }
    }
    /// Seed from `Some(seed)` or from the system clock when `None`.
    pub fn from_option(seed: Option<u64>) -> Self {
        match seed {
            Some(s) => Rng::new(s),
            None => {
                let t = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0x1234_5678);
                Rng::new(t)
            }
        }
    }
    /// Deterministically derive an independent stream (e.g. one per tree / worker).
    pub fn fork(&self, stream: u64) -> Rng {
        let mut st =
            self.s[0] ^ stream.wrapping_mul(0xA24B_AED4_963E_E407) ^ self.s[3].rotate_left(17);
        Rng::new(splitmix64(&mut st))
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }
    /// Uniform in [0, 1).
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
    /// Uniform in [lo, hi).
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
    /// Uniform integer in [0, n). Unbiased (rejection sampling).
    pub fn gen_range(&mut self, n: usize) -> usize {
        assert!(n > 0, "gen_range requires n > 0");
        let n = n as u64;
        let zone = u64::MAX - (u64::MAX % n);
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % n) as usize;
            }
        }
    }
    /// Bernoulli trial.
    pub fn bernoulli(&mut self, p: f64) -> bool {
        self.next_f64() < p
    }
    /// Standard normal (Box–Muller, caches the second value).
    pub fn normal(&mut self) -> f64 {
        if let Some(v) = self.cached_normal.take() {
            return v;
        }
        let mut u1 = self.next_f64();
        while u1 <= f64::MIN_POSITIVE {
            u1 = self.next_f64();
        }
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        self.cached_normal = Some(r * th.sin());
        r * th.cos()
    }
    /// Normal with mean and std.
    pub fn gaussian(&mut self, mean: f64, std: f64) -> f64 {
        mean + std * self.normal()
    }
    /// Exponential with rate λ.
    pub fn exponential(&mut self, lambda: f64) -> f64 {
        -(1.0 - self.next_f64()).ln() / lambda
    }
    /// Gamma(shape, 1) via Marsaglia–Tsang.
    pub fn gamma(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let u = self.next_f64().max(f64::MIN_POSITIVE);
            return self.gamma(shape + 1.0) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = self.next_f64();
            if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                return d * v;
            }
        }
    }
    /// Beta(a, b).
    pub fn beta(&mut self, a: f64, b: f64) -> f64 {
        let x = self.gamma(a);
        let y = self.gamma(b);
        x / (x + y)
    }
    /// Laplace(0, b).
    pub fn laplace(&mut self, b: f64) -> f64 {
        let u = self.next_f64() - 0.5;
        -b * u.signum() * (1.0 - 2.0 * u.abs()).max(f64::MIN_POSITIVE).ln()
    }
    /// Fisher–Yates shuffle.
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.gen_range(i + 1);
            v.swap(i, j);
        }
    }
    /// A random permutation of 0..n.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..n).collect();
        self.shuffle(&mut v);
        v
    }
    /// `k` distinct indices from 0..n.
    pub fn sample_without_replacement(&mut self, n: usize, k: usize) -> Vec<usize> {
        let k = k.min(n);
        let mut v: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = i + self.gen_range(n - i);
            v.swap(i, j);
        }
        v.truncate(k);
        v
    }
    /// Bootstrap sample (n draws with replacement).
    pub fn bootstrap(&mut self, n: usize) -> Vec<usize> {
        (0..n).map(|_| self.gen_range(n)).collect()
    }
    /// Sample an index proportionally to non-negative weights.
    pub fn weighted_index(&mut self, weights: &[f64]) -> usize {
        let total: f64 = weights.iter().sum();
        if total <= 0.0 {
            return self.gen_range(weights.len());
        }
        let mut t = self.next_f64() * total;
        for (i, w) in weights.iter().enumerate() {
            t -= w;
            if t <= 0.0 {
                return i;
            }
        }
        weights.len() - 1
    }

    /// `count` independent draws from the distribution of [`Rng::weighted_index`], in
    /// O((n + count) log n) rather than O(n · count): the cumulative weights are built
    /// once and each draw is a binary search.
    pub fn weighted_indices(&mut self, weights: &[f64], count: usize) -> Vec<usize> {
        let total: f64 = weights.iter().sum();
        if total <= 0.0 || total.is_nan() {
            return (0..count).map(|_| self.gen_range(weights.len())).collect();
        }
        let mut acc = 0.0;
        let cum: Vec<f64> = weights
            .iter()
            .map(|w| {
                acc += w;
                acc
            })
            .collect();
        let last = weights.len() - 1;
        (0..count)
            .map(|_| {
                let t = self.next_f64() * total;
                cum.partition_point(|&c| c < t).min(last)
            })
            .collect()
    }
}

impl Default for Rng {
    fn default() -> Self {
        Rng::new(42)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_indices_match_weighted_index_distribution() {
        let w = [0.0, 3.0, 0.0, 1.0, 6.0];
        let mut rng = Rng::new(3);
        let draws = rng.weighted_indices(&w, 100_000);
        let mut counts = [0usize; 5];
        draws.iter().for_each(|&i| counts[i] += 1);
        assert_eq!(
            (counts[0], counts[2]),
            (0, 0),
            "zero weights are never drawn"
        );
        for (i, want) in [(1, 0.3), (3, 0.1), (4, 0.6)] {
            let got = counts[i] as f64 / 1e5;
            assert!((got - want).abs() < 0.01, "index {i}: {got} vs {want}");
        }
        // same uniform stream, same answers as the one-at-a-time sampler
        let (mut a, mut b) = (Rng::new(9), Rng::new(9));
        let one: Vec<usize> = (0..500).map(|_| a.weighted_index(&w)).collect();
        assert_eq!(one, b.weighted_indices(&w, 500));
        assert!(Rng::new(1)
            .weighted_indices(&[0.0, 0.0], 10)
            .iter()
            .all(|&i| i < 2));
    }
    #[test]
    fn deterministic_and_well_distributed() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        for _ in 0..10 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
        let mut r = Rng::new(1);
        let n = 20000;
        let mean: f64 = (0..n).map(|_| r.normal()).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.05);
        let u: f64 = (0..n).map(|_| r.next_f64()).sum::<f64>() / n as f64;
        assert!((u - 0.5).abs() < 0.02);
        let g: f64 = (0..n).map(|_| r.gamma(3.0)).sum::<f64>() / n as f64;
        assert!((g - 3.0).abs() < 0.1);
    }
}
