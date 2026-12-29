//! Fast Fourier transform: radix-4 passes for powers of two and
//! Bluestein's chirp-z algorithm for arbitrary lengths. Plus convolution and
//! power spectra (signal processing).

use dsml_core::fft::{Fft, RealFft};
use std::f64::consts::PI;
use std::ops::{Add, Mul, Sub};

/// Complex number.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    pub const fn new(re: f64, im: f64) -> Self {
        Complex { re, im }
    }
    pub fn from_polar(r: f64, theta: f64) -> Self {
        Complex {
            re: r * theta.cos(),
            im: r * theta.sin(),
        }
    }
    pub fn conj(self) -> Self {
        Complex {
            re: self.re,
            im: -self.im,
        }
    }
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    pub fn abs(self) -> f64 {
        self.norm_sqr().sqrt()
    }
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }
    pub fn scale(self, s: f64) -> Self {
        Complex {
            re: self.re * s,
            im: self.im * s,
        }
    }
}

impl Add for Complex {
    type Output = Complex;
    fn add(self, o: Complex) -> Complex {
        Complex {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }
}
impl Sub for Complex {
    type Output = Complex;
    fn sub(self, o: Complex) -> Complex {
        Complex {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
}
impl Mul for Complex {
    type Output = Complex;
    fn mul(self, o: Complex) -> Complex {
        Complex {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}

fn fft_pow2(buf: &mut [Complex], inverse: bool) {
    let mut re: Vec<f64> = buf.iter().map(|c| c.re).collect();
    let mut im: Vec<f64> = buf.iter().map(|c| c.im).collect();
    let fft = Fft::new(buf.len());
    if inverse {
        fft.forward(&mut im, &mut re);
    } else {
        fft.forward(&mut re, &mut im);
    }
    for ((c, re), im) in buf.iter_mut().zip(re).zip(im) {
        *c = Complex { re, im };
    }
}

fn bluestein(x: &[Complex], inverse: bool) -> Vec<Complex> {
    let n = x.len();
    let m = (2 * n - 1).next_power_of_two();
    let sign = if inverse { 1.0 } else { -1.0 };
    let chirp: Vec<Complex> = (0..n)
        .map(|k| Complex::from_polar(1.0, sign * PI * ((k * k) % (2 * n)) as f64 / n as f64))
        .collect();
    let mut a = vec![Complex::default(); m];
    for k in 0..n {
        a[k] = x[k] * chirp[k];
    }
    let mut b = vec![Complex::default(); m];
    b[0] = chirp[0].conj();
    for k in 1..n {
        b[k] = chirp[k].conj();
        b[m - k] = chirp[k].conj();
    }
    fft_pow2(&mut a, false);
    fft_pow2(&mut b, false);
    for k in 0..m {
        a[k] = a[k] * b[k];
    }
    fft_pow2(&mut a, true);
    (0..n)
        .map(|k| a[k].scale(1.0 / m as f64) * chirp[k])
        .collect()
}

/// Forward DFT of arbitrary length.
pub fn fft(x: &[Complex]) -> Vec<Complex> {
    if x.is_empty() {
        return vec![];
    }
    if x.len().is_power_of_two() {
        let mut v = x.to_vec();
        fft_pow2(&mut v, false);
        v
    } else {
        bluestein(x, false)
    }
}

/// Inverse DFT (normalised by 1/n).
pub fn ifft(x: &[Complex]) -> Vec<Complex> {
    let n = x.len();
    if n == 0 {
        return vec![];
    }
    let out = if n.is_power_of_two() {
        let mut v = x.to_vec();
        fft_pow2(&mut v, true);
        v
    } else {
        bluestein(x, true)
    };
    out.into_iter().map(|c| c.scale(1.0 / n as f64)).collect()
}

/// FFT of a real signal (full spectrum).
pub fn rfft(x: &[f64]) -> Vec<Complex> {
    let n = x.len();
    if n >= 2 && n.is_power_of_two() {
        let half = n / 2 + 1;
        let (mut re, mut im) = (vec![0.0; half], vec![0.0; half]);
        RealFft::new(n).forward(|i| x[i], &mut re, &mut im, &mut vec![0.0; n]);
        let mut out = Vec::with_capacity(n);
        out.extend(re.iter().zip(&im).map(|(&re, &im)| Complex { re, im }));
        // the other half mirrors the first
        out.extend((1..n / 2).rev().map(|k| Complex::new(re[k], -im[k])));
        return out;
    }
    fft(&x.iter().map(|&v| Complex::new(v, 0.0)).collect::<Vec<_>>())
}

/// Power spectrum |X_k|² of the first n/2+1 bins.
pub fn power_spectrum(x: &[f64]) -> Vec<f64> {
    let s = rfft(x);
    s[..x.len() / 2 + 1].iter().map(|c| c.norm_sqr()).collect()
}

/// Full linear convolution via FFT.
pub fn convolve(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return vec![];
    }
    let n = a.len() + b.len() - 1;
    let m = n.next_power_of_two();
    let mut fa = vec![Complex::default(); m];
    let mut fb = vec![Complex::default(); m];
    for (i, v) in a.iter().enumerate() {
        fa[i].re = *v;
    }
    for (i, v) in b.iter().enumerate() {
        fb[i].re = *v;
    }
    fft_pow2(&mut fa, false);
    fft_pow2(&mut fb, false);
    for k in 0..m {
        fa[k] = fa[k] * fb[k];
    }
    fft_pow2(&mut fa, true);
    fa[..n].iter().map(|c| c.re / m as f64).collect()
}

/// Naive O(n²) DFT (reference implementation for testing).
pub fn dft(x: &[Complex]) -> Vec<Complex> {
    let n = x.len();
    (0..n)
        .map(|k| {
            x.iter()
                .enumerate()
                .fold(Complex::default(), |acc, (t, v)| {
                    acc + *v * Complex::from_polar(1.0, -2.0 * PI * (k * t) as f64 / n as f64)
                })
        })
        .collect()
}

/// Sample frequencies for an n-point FFT at sample rate `fs` (first n/2+1 bins).
pub fn rfft_freqs(n: usize, fs: f64) -> Vec<f64> {
    (0..=n / 2).map(|k| k as f64 * fs / n as f64).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fft_matches_dft_any_length() {
        for n in [8usize, 12, 17] {
            let x: Vec<Complex> = (0..n)
                .map(|i| Complex::new((i as f64 * 0.7).sin(), (i % 3) as f64))
                .collect();
            let a = fft(&x);
            let b = dft(&x);
            for (p, q) in a.iter().zip(&b) {
                assert!(
                    (p.re - q.re).abs() < 1e-9 && (p.im - q.im).abs() < 1e-9,
                    "n={n}"
                );
            }
            let back = ifft(&a);
            for (p, q) in back.iter().zip(&x) {
                assert!((p.re - q.re).abs() < 1e-9);
            }
        }
        let c = convolve(&[1.0, 2.0, 3.0], &[0.0, 1.0, 0.5]);
        let expect = [0.0, 1.0, 2.5, 4.0, 1.5];
        for (a, b) in c.iter().zip(expect) {
            assert!((a - b).abs() < 1e-9);
        }
    }
}
