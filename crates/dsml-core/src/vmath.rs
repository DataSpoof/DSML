//! `exp`, `tanh` and the logistic function as straight-line arithmetic.
//!
//! The functions here have no branches and no library calls, so a loop over them inside
//! [`simd::vectorize`](crate::simd::vectorize) handles 8 `f32` or 4 `f64` values at once. The
//! polynomials are those of the Cephes library. The error is below 2 units in the last place, and
//! the results are bit-identical on every processor.

use crate::simd::vectorize;

const ROUND_F32: f32 = 12_582_912.0; // 1.5 · 2^23: adding it rounds to an integer
const ROUND_F64: f64 = 6_755_399_441_055_744.0; // 1.5 · 2^52

/// `eˣ`. Overflows to infinity and underflows to zero like [`f32::exp`]; NaN stays NaN.
#[inline(always)]
#[allow(clippy::excessive_precision)]
pub fn exp(x: f32) -> f32 {
    // comparisons written so that NaN falls through
    let x = if x > 89.0 { 89.0 } else { x };
    let x = if x < -104.0 { -104.0 } else { x };
    let t = x * std::f32::consts::LOG2_E + ROUND_F32;
    let n = (t.to_bits() as i32).wrapping_sub(ROUND_F32.to_bits() as i32);
    let nf = t - ROUND_F32;
    let r = x - nf * 0.693_359_375 + nf * 2.121_944_4e-4;
    let p = 1.987_569_15e-4;
    let p = p * r + 1.398_199_950_7e-3;
    let p = p * r + 8.333_451_907_3e-3;
    let p = p * r + 4.166_579_589_4e-2;
    let p = p * r + 1.666_666_545_9e-1;
    let p = p * r + 5.000_000_120_1e-1;
    let y = p * (r * r) + r + 1.0;
    // 2ⁿ in two factors, because n may lie outside the range of one exponent
    let half = n >> 1;
    let pow2 = |e: i32| f32::from_bits((e.wrapping_add(127) << 23) as u32);
    y * pow2(half) * pow2(n.wrapping_sub(half))
}

/// Hyperbolic tangent.
#[inline(always)]
#[allow(clippy::excessive_precision)]
pub fn tanh(x: f32) -> f32 {
    let a = x.abs();
    let z = x * x;
    let p = -5.704_988_727_45e-3;
    let p = p * z + 2.063_908_879_54e-2;
    let p = p * z - 5.373_971_555_31e-2;
    let p = p * z + 1.333_144_220_36e-1;
    let p = p * z - 3.333_328_194_22e-1;
    let small = p * z * x + x;
    let large = (1.0 - 2.0 / (exp(2.0 * a) + 1.0)).copysign(x);
    if a < 0.625 {
        small
    } else {
        large
    }
}

/// `1 / (1 + e⁻ˣ)`.
#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// `eˣ` in double precision. Results below about 1e-307 are flushed to zero.
#[inline(always)]
#[allow(clippy::excessive_precision)]
pub fn exp_f64(x: f64) -> f64 {
    let c = if x > 710.0 { 710.0 } else { x };
    let c = if c < -708.0 { -708.0 } else { c };
    let t = c * std::f64::consts::LOG2_E + ROUND_F64;
    let n = t.to_bits().wrapping_sub(ROUND_F64.to_bits());
    let nf = t - ROUND_F64;
    let r = c - nf * 6.931_457_519_531_25e-1 - nf * 1.428_606_820_309_417_232_12e-6;
    let z = r * r;
    let p = 1.261_771_930_748_105_908_78e-4;
    let p = p * z + 3.029_944_077_074_419_613_00e-2;
    let p = (p * z + 9.999_999_999_999_999_999_10e-1) * r;
    let q = 3.001_985_051_386_644_550_42e-6;
    let q = q * z + 2.524_483_403_496_841_041_92e-3;
    let q = q * z + 2.272_655_482_081_550_287_66e-1;
    let q = q * z + 2.0;
    let y = 1.0 + 2.0 * (p / (q - p));
    let scale = f64::from_bits(n.wrapping_add(1022) << 52); // 2ⁿ⁻¹
    let y = y * 2.0 * scale;
    if x < -708.0 {
        0.0
    } else {
        y
    }
}

/// Replace every value by its exponential.
pub fn exp_slice(v: &mut [f32]) {
    vectorize(|| v.iter_mut().for_each(|x| *x = exp(*x)));
}

/// Replace every value by its exponential, in double precision.
pub fn exp_slice_f64(v: &mut [f64]) {
    vectorize(|| v.iter_mut().for_each(|x| *x = exp_f64(*x)));
}

/// Dot product in single precision.
#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = (ca.remainder().iter().zip(cb.remainder()))
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..16 {
            lanes[i] += x[i] * y[i];
        }
    }
    lanes.iter().sum::<f32>() + tail
}

/// Softmax of one row in place. Returns the logarithm of the sum of the exponentials.
#[inline(always)]
pub fn softmax_row(r: &mut [f32]) -> f32 {
    let mut lanes = [f32::NEG_INFINITY; 16];
    let chunks = r.chunks_exact(16);
    let tail = chunks.remainder();
    for c in chunks {
        for (l, v) in lanes.iter_mut().zip(c) {
            *l = if *v > *l { *v } else { *l };
        }
    }
    let mx = lanes.iter().chain(tail).copied();
    let mx = mx.fold(f32::NEG_INFINITY, f32::max);
    r.iter_mut().for_each(|v| *v = exp(*v - mx));
    let z = sum_slice(r);
    r.iter_mut().for_each(|v| *v /= z);
    mx + z.ln()
}

#[inline(always)]
pub fn sum_slice(v: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 16];
    let chunks = v.chunks_exact(16);
    let tail: f32 = chunks.remainder().iter().sum();
    for c in chunks {
        for (l, x) in lanes.iter_mut().zip(c) {
            *l += x;
        }
    }
    lanes.iter().sum::<f32>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulps(got: f32, want: f64) -> f64 {
        let w = want as f32;
        if got == w || (got.is_nan() && w.is_nan()) {
            return 0.0;
        }
        let ulp = f32::from_bits(w.abs().to_bits() + 1) as f64 - w.abs() as f64;
        (got as f64 - want).abs() / ulp
    }

    #[test]
    fn single_precision_is_accurate_to_two_ulps() {
        let step = if cfg!(miri) { 40_000_001 } else { 1_001 };
        for bits in (0..0x4300_0000u32).step_by(step) {
            for x in [f32::from_bits(bits), -f32::from_bits(bits)] {
                let e = (x as f64).exp();
                if e < 3.4e38 && e > 1.2e-38 {
                    assert!(ulps(exp(x), e) < 2.0, "exp({x}) = {}", exp(x));
                }
                assert!(ulps(tanh(x), (x as f64).tanh()) < 2.0, "tanh({x})");
            }
        }
        for (x, want) in [
            (f32::INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, 0.0),
            (100.0, f32::INFINITY),
            (-200.0, 0.0),
            (0.0, 1.0),
        ] {
            assert_eq!(exp(x), want);
        }
        assert!(exp(f32::NAN).is_nan() && tanh(f32::NAN).is_nan());
        assert_eq!(tanh(f32::INFINITY), 1.0);
        assert_eq!(tanh(-50.0), -1.0);
        assert!(exp(-100.0) > 0.0, "subnormal results are kept");
    }

    #[test]
    fn double_precision_matches_the_standard_library() {
        let mut v: Vec<f64> = (-7079..7097).map(|i| i as f64 * 0.1 + 0.0123).collect();
        let want: Vec<f64> = v.iter().map(|x| x.exp()).collect();
        exp_slice_f64(&mut v);
        for (a, b) in v.iter().zip(&want) {
            assert!((a - b).abs() <= 5e-16 * b, "{a} vs {b}");
        }
        assert_eq!(exp_f64(-1e9), 0.0);
        assert_eq!(exp_f64(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp_f64(711.0), f64::INFINITY);
        assert_eq!(exp_f64(0.0), 1.0);
        assert!(exp_f64(f64::NAN).is_nan());
    }

    #[test]
    fn softmax_row_matches_the_definition() {
        for n in [1usize, 7, 16, 40] {
            let x: Vec<f32> = (0..n).map(|i| ((i * 7) % 11) as f32 * 0.7 - 2.0).collect();
            let z: f64 = x.iter().map(|v| (*v as f64).exp()).sum();
            let mut p = x.clone();
            let lse = softmax_row(&mut p);
            assert!((lse as f64 - z.ln()).abs() < 1e-6);
            for (a, b) in p.iter().zip(&x) {
                assert!((*a as f64 - (*b as f64).exp() / z).abs() < 1e-7);
            }
        }
    }
}
