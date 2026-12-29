//! Mel filterbanks, log-mel spectrograms and MFCCs.

use crate::spectral::{map_power_frames, Window};

pub fn hz_to_mel(f: f32) -> f32 {
    2595.0 * (1.0 + f / 700.0).log10()
}
pub fn mel_to_hz(m: f32) -> f32 {
    700.0 * (10f32.powf(m / 2595.0) - 1.0)
}

/// Triangular mel filterbank: n_mels × (n_fft/2 + 1).
pub fn mel_filterbank(
    n_mels: usize,
    n_fft: usize,
    sample_rate: u32,
    fmin: f32,
    fmax: f32,
) -> Vec<Vec<f32>> {
    let n_bins = n_fft / 2 + 1;
    let (lo, hi) = (
        hz_to_mel(fmin),
        hz_to_mel(fmax.min(sample_rate as f32 / 2.0)),
    );
    let pts: Vec<f32> = (0..n_mels + 2)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f32 / (n_mels + 1) as f32))
        .collect();
    let bin_hz = sample_rate as f32 / n_fft as f32;
    (0..n_mels)
        .map(|m| {
            let (l, c, r) = (pts[m], pts[m + 1], pts[m + 2]);
            (0..n_bins)
                .map(|k| {
                    let f = k as f32 * bin_hz;
                    if f <= l || f >= r {
                        0.0
                    } else if f <= c {
                        (f - l) / (c - l).max(1e-9)
                    } else {
                        (r - f) / (r - c).max(1e-9)
                    }
                })
                .collect()
        })
        .collect()
}

/// Feature-extraction configuration.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct MelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop: usize,
    pub n_mels: usize,
    pub fmin: f32,
    pub fmax: f32,
}
impl MelConfig {
    pub fn speech(sample_rate: u32) -> Self {
        MelConfig {
            sample_rate,
            n_fft: 512,
            hop: 160,
            n_mels: 40,
            fmin: 20.0,
            fmax: sample_rate as f32 / 2.0,
        }
    }
}

/// Log-mel spectrogram: frames × n_mels (natural log with floor 1e-10).
pub fn log_mel_spectrogram(x: &[f32], cfg: &MelConfig) -> Vec<Vec<f32>> {
    let bank = Bank::new(cfg);
    map_power_frames(x, cfg.n_fft, cfg.hop, Window::Hann, |p| bank.log_mel(p))
}

/// The mel filters without their zeros: (first bin, weights).
struct Bank(Vec<(usize, Vec<f32>)>);
impl Bank {
    fn new(cfg: &MelConfig) -> Self {
        let full = mel_filterbank(cfg.n_mels, cfg.n_fft, cfg.sample_rate, cfg.fmin, cfg.fmax);
        let trim = |f: Vec<f32>| {
            let first = f.iter().position(|w| *w != 0.0).unwrap_or(0);
            let end = f.iter().rposition(|w| *w != 0.0).map_or(0, |e| e + 1);
            (first, f[first..end.max(first)].to_vec())
        };
        Bank(full.into_iter().map(trim).collect())
    }
    /// Log-mel energies of a power spectrum.
    fn log_mel(&self, power: &[f32]) -> Vec<f32> {
        let energy = |(first, w): &(usize, Vec<f32>)| {
            let terms = w.iter().zip(&power[*first..]);
            terms.map(|(a, b)| a * b).sum::<f32>()
        };
        self.0.iter().map(|f| energy(f).max(1e-10).ln()).collect()
    }
}

/// Rows of the orthonormal DCT-II of length `n`, for the first `k` coefficients.
fn dct_rows(n: usize, k: usize) -> Vec<Vec<f32>> {
    let len = n as f32;
    let row = |i: usize| {
        (0..n)
            .map(|j| (std::f32::consts::PI * i as f32 * (j as f32 + 0.5) / len).cos())
            .collect()
    };
    (0..k.min(n)).map(row).collect()
}
fn dct_with(rows: &[Vec<f32>], x: &[f32]) -> Vec<f32> {
    let n = x.len() as f32;
    let value = |(i, row): (usize, &Vec<f32>)| {
        let s: f32 = x.iter().zip(row).map(|(v, c)| v * c).sum();
        s * if i == 0 {
            (1.0 / n).sqrt()
        } else {
            (2.0 / n).sqrt()
        }
    };
    rows.iter().enumerate().map(value).collect()
}

/// Orthonormal DCT-II of a vector, keeping the first `k` coefficients.
pub fn dct2(x: &[f32], k: usize) -> Vec<f32> {
    dct_with(&dct_rows(x.len(), k), x)
}

/// MFCCs: frames × n_mfcc.
pub fn mfcc(x: &[f32], cfg: &MelConfig, n_mfcc: usize) -> Vec<Vec<f32>> {
    let (bank, rows) = (Bank::new(cfg), dct_rows(cfg.n_mels, n_mfcc));
    map_power_frames(x, cfg.n_fft, cfg.hop, Window::Hann, |p| {
        dct_with(&rows, &bank.log_mel(p))
    })
}

/// Delta (first-order regression) features over ±`width` frames.
pub fn deltas(feats: &[Vec<f32>], width: usize) -> Vec<Vec<f32>> {
    let t = feats.len();
    let denom: f32 = 2.0 * (1..=width).map(|n| (n * n) as f32).sum::<f32>();
    (0..t)
        .map(|i| {
            (0..feats[i].len())
                .map(|d| {
                    (1..=width)
                        .map(|n| {
                            n as f32
                                * (feats[(i + n).min(t - 1)][d] - feats[i.saturating_sub(n)][d])
                        })
                        .sum::<f32>()
                        / denom.max(1e-9)
                })
                .collect()
        })
        .collect()
}

/// Per-coefficient mean/variance normalisation (CMVN), in place.
pub fn cmvn(feats: &mut [Vec<f32>]) {
    if feats.is_empty() {
        return;
    }
    let d = feats[0].len();
    let t = feats.len() as f32;
    for j in 0..d {
        let m = feats.iter().map(|f| f[j]).sum::<f32>() / t;
        let s = (feats.iter().map(|f| (f[j] - m).powi(2)).sum::<f32>() / t)
            .sqrt()
            .max(1e-8);
        feats.iter_mut().for_each(|f| f[j] = (f[j] - m) / s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mel_and_mfcc() {
        assert!((mel_to_hz(hz_to_mel(1000.0)) - 1000.0).abs() < 0.01);
        let fb = mel_filterbank(10, 512, 16000, 0.0, 8000.0);
        assert_eq!((fb.len(), fb[0].len()), (10, 257));
        let x: Vec<f32> = (0..16000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin())
            .collect();
        let cfg = MelConfig::speech(16000);
        let m = mfcc(&x, &cfg, 13);
        assert_eq!(m[0].len(), 13);
        assert!(m.len() > 90);
        let mut d = deltas(&m, 2);
        let mean_abs = |v: &[f32]| v.iter().map(|a| a.abs()).sum::<f32>() / v.len() as f32;
        assert!(
            mean_abs(&d[50]) < 0.05 * mean_abs(&m[50]),
            "steady tone has small deltas"
        );
        cmvn(&mut d);
        // DCT of a constant concentrates energy in c0
        let c = dct2(&[1.0; 8], 3);
        assert!(c[0] > 2.8 && c[1].abs() < 1e-5);
    }
}
