//! FFT, windows and short-time Fourier transform.

use dsml_core::fft::{Fft, RealFft};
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
}

/// In-place FFT. Length must be a power of two.
pub fn fft_in_place(x: &mut [C], inverse: bool) {
    let n = x.len();
    let mut re: Vec<f64> = x.iter().map(|c| c.re).collect();
    let mut im: Vec<f64> = x.iter().map(|c| c.im).collect();
    let fft = Fft::new(n);
    if inverse {
        fft.forward(&mut im, &mut re);
    } else {
        fft.forward(&mut re, &mut im);
    }
    let scale = if inverse { n as f64 } else { 1.0 };
    for ((c, re), im) in x.iter_mut().zip(re).zip(im) {
        *c = C::new(re / scale, im / scale);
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
    map_power_frames(x, n_fft, hop, win, <[f32]>::to_vec)
}

/// `f` of the power spectrum of every frame, in order.
pub(crate) fn map_power_frames<R: Send>(
    x: &[f32],
    n_fft: usize,
    hop: usize,
    win: Window,
    f: impl Fn(&[f32]) -> R + Sync,
) -> Vec<R> {
    /// Frames per task.
    const BLOCK: usize = 64;
    let w = window(win, n_fft);
    let hop = hop.max(1);
    // frames start at 0, hop, 2·hop, … while they fit; a signal shorter than one frame gives
    // one zero-padded frame. Frames are independent, so they are transformed in parallel.
    let n_frames = if x.len() <= n_fft {
        1
    } else {
        (x.len() - n_fft) / hop + 1
    };
    let threads = if n_frames * n_fft >= 1 << 18 {
        dsml_core::parallel::default_threads()
    } else {
        1
    };
    if n_fft < 2 {
        assert!(n_fft == 1, "FFT length must be a power of two");
        let power = |i: usize| (x.get(i * hop).copied().unwrap_or(0.0) * w[0]).powi(2);
        return (0..n_frames).map(|i| f(&[power(i)])).collect();
    }
    let fft = RealFft::new(n_fft);
    let bins = n_fft / 2 + 1;
    let blocks = dsml_core::parallel::par_range(n_frames.div_ceil(BLOCK), threads, |b| {
        let (mut re, mut im) = (vec![0.0; bins], vec![0.0; bins]);
        let mut scratch = vec![0.0; n_fft];
        let mut power = vec![0.0f32; bins];
        let frames = b * BLOCK..((b + 1) * BLOCK).min(n_frames);
        let frame = |i: usize| {
            let x = x.get(i * hop..).unwrap_or(&[]);
            let sample = |j: usize| (x.get(j).copied().unwrap_or(0.0) * w[j]) as f64;
            fft.forward(sample, &mut re, &mut im, &mut scratch);
            for ((p, re), im) in power.iter_mut().zip(&re).zip(&im) {
                *p = (re * re + im * im) as f32;
            }
            f(&power)
        };
        frames.map(frame).collect::<Vec<R>>()
    });
    blocks.into_iter().flatten().collect()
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
