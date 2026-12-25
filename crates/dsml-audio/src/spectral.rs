//! FFT, windows and short-time Fourier transform.

use std::f64::consts::PI;

/// Complex number (re, im).
#[derive(Clone, Copy, Debug, Default, PartialEq, dsml_derive::State)]
pub struct C {
    pub re: f64,
    pub im: f64,
}
impl C {
    pub fn new(re: f64, im: f64) -> Self {
        C { re, im }
    }
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    pub fn abs(self) -> f64 {
        self.norm_sqr().sqrt()
    }
    fn mul(self, o: C) -> C {
        C::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

/// In-place iterative radix-2 Cooley–Tukey FFT. Length must be a power of two.
pub fn fft_in_place(x: &mut [C], inverse: bool) {
    let n = x.len();
    assert!(n.is_power_of_two(), "FFT length must be a power of two");
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            x.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = 2.0 * PI / len as f64 * if inverse { 1.0 } else { -1.0 };
        let wl = C::new(ang.cos(), ang.sin());
        for start in (0..n).step_by(len) {
            let mut w = C::new(1.0, 0.0);
            for k in 0..len / 2 {
                let u = x[start + k];
                let v = x[start + k + len / 2].mul(w);
                x[start + k] = C::new(u.re + v.re, u.im + v.im);
                x[start + k + len / 2] = C::new(u.re - v.re, u.im - v.im);
                w = w.mul(wl);
            }
        }
        len <<= 1;
    }
    if inverse {
        for v in x.iter_mut() {
            v.re /= n as f64;
            v.im /= n as f64;
        }
    }
}

/// FFT of a real signal, zero-padded to the next power of two. Returns all n bins.
pub fn fft_real(x: &[f32]) -> Vec<C> {
    let n = x.len().next_power_of_two().max(1);
    let mut buf: Vec<C> = (0..n)
        .map(|i| C::new(x.get(i).copied().unwrap_or(0.0) as f64, 0.0))
        .collect();
    fft_in_place(&mut buf, false);
    buf
}

/// Inverse FFT returning the real part.
pub fn ifft_real(x: &[C]) -> Vec<f32> {
    let mut b = x.to_vec();
    fft_in_place(&mut b, true);
    b.iter().map(|c| c.re as f32).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, dsml_derive::State)]
pub enum Window {
    Rectangular,
    Hann,
    Hamming,
    Blackman,
}
pub fn window(kind: Window, n: usize) -> Vec<f32> {
    let d = (n.max(2) - 1) as f64;
    (0..n)
        .map(|i| {
            let t = 2.0 * PI * i as f64 / d;
            (match kind {
                Window::Rectangular => 1.0,
                Window::Hann => 0.5 - 0.5 * t.cos(),
                Window::Hamming => 0.54 - 0.46 * t.cos(),
                Window::Blackman => 0.42 - 0.5 * t.cos() + 0.08 * (2.0 * t).cos(),
            }) as f32
        })
        .collect()
}

/// STFT power spectrogram: frames × (n_fft/2 + 1). `n_fft` must be a power of two.
pub fn power_spectrogram(x: &[f32], n_fft: usize, hop: usize, win: Window) -> Vec<Vec<f32>> {
    let w = window(win, n_fft);
    let hop = hop.max(1);
    // frames start at 0, hop, 2·hop, … while they fit; a signal shorter than one frame gives
    // one zero-padded frame. Frames are independent, so they are transformed in parallel.
    let n_frames = if x.len() <= n_fft {
        1
    } else {
        (x.len() - n_fft) / hop + 1
    };
    let threads = if n_frames * n_fft >= 1 << 16 {
        dsml_core::parallel::default_threads()
    } else {
        1
    };
    dsml_core::parallel::par_range(n_frames, threads, |f| {
        let start = f * hop;
        let mut buf: Vec<C> = (0..n_fft)
            .map(|i| {
                C::new(
                    (x.get(start + i).copied().unwrap_or(0.0) * w[i]) as f64,
                    0.0,
                )
            })
            .collect();
        fft_in_place(&mut buf, false);
        buf[..n_fft / 2 + 1]
            .iter()
            .map(|c| c.norm_sqr() as f32)
            .collect()
    })
}

/// Frequency (Hz) of each STFT bin.
pub fn bin_frequencies(n_fft: usize, sample_rate: u32) -> Vec<f32> {
    (0..=n_fft / 2)
        .map(|k| k as f32 * sample_rate as f32 / n_fft as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fft_finds_tone_and_inverts() {
        let sr = 1024.0;
        let x: Vec<f32> = (0..1024)
            .map(|i| (2.0 * std::f32::consts::PI * 100.0 * i as f32 / sr).sin())
            .collect();
        let f = fft_real(&x);
        let peak = (0..512)
            .max_by(|&a, &b| f[a].abs().total_cmp(&f[b].abs()))
            .unwrap();
        assert_eq!(peak, 100);
        let back = ifft_real(&f);
        assert!(x.iter().zip(&back).all(|(a, b)| (a - b).abs() < 1e-4));
        let s = power_spectrogram(&x, 256, 128, Window::Hann);
        assert_eq!(s[0].len(), 129);
        assert_eq!(s.len(), 7);
        assert!((window(Window::Hann, 5)[2] - 1.0).abs() < 1e-6);
    }
}
