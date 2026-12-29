//! Signal processing utilities.

/// Linear-interpolation resampler with a windowed-sinc anti-alias low-pass when downsampling.
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let filter = (to < from).then(|| LowPass::new(0.5 * to as f32 / from as f32 * 0.9, 31));
    let src = |i: usize| match &filter {
        Some(f) => f.at(x, i),
        None => x[i],
    };
    let ratio = from as f64 / to as f64;
    let n_out = ((x.len() as f64) / ratio).floor() as usize;
    // the low-pass is computed only where a sample is taken
    parallel_samples(n_out, 31, |i| {
        let t = i as f64 * ratio;
        let k = t.floor() as usize;
        let f = (t - k as f64) as f32;
        let a = src(k.min(x.len() - 1));
        if f == 0.0 {
            return a;
        }
        let b = src((k + 1).min(x.len() - 1));
        a + (b - a) * f
    })
}

/// `f(0), f(1), …`, computed in parallel blocks if that is much work.
fn parallel_samples(n: usize, cost: usize, f: impl Fn(usize) -> f32 + Sync) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    let threads = dsml_core::parallel::default_threads();
    let block = if n * cost >= 1 << 21 {
        n.div_ceil(threads)
    } else {
        n.max(1)
    };
    dsml_core::parallel::par_chunks_mut(&mut out, block, |b, o| {
        for (i, v) in o.iter_mut().enumerate() {
            *v = f(b * block + i);
        }
    });
    out
}

/// Windowed-sinc FIR low-pass (cutoff as a fraction of the sample rate, < 0.5).
pub fn lowpass(x: &[f32], cutoff: f32, taps: usize) -> Vec<f32> {
    let filter = LowPass::new(cutoff, taps);
    parallel_samples(x.len(), taps | 1, |i| filter.at(x, i))
}

struct LowPass {
    h: Vec<f32>,
    sum: f32,
}
impl LowPass {
    fn new(cutoff: f32, taps: usize) -> Self {
        let m = taps | 1;
        let h: Vec<f32> = (0..m)
            .map(|i| {
                let n = i as f32 - (m / 2) as f32;
                let sinc = if n == 0.0 {
                    2.0 * cutoff
                } else {
                    (2.0 * std::f32::consts::PI * cutoff * n).sin() / (std::f32::consts::PI * n)
                };
                let angle = 2.0 * std::f32::consts::PI * i as f32 / (m - 1) as f32;
                sinc * (0.54 - 0.46 * angle.cos())
            })
            .collect();
        LowPass {
            sum: h.iter().sum(),
            h,
        }
    }
    /// The filtered signal at `i`; the signal is zero outside of `x`.
    fn at(&self, x: &[f32], i: usize) -> f32 {
        let half = self.h.len() / 2;
        let skip = half.saturating_sub(i);
        let h = &self.h[skip..];
        let x = &x[i + skip - half..];
        // eight running sums, so that the compiler can use vector instructions
        let mut s = [0.0f32; 8];
        for (h, x) in h.chunks(8).zip(x.chunks(8)) {
            for ((s, h), x) in s.iter_mut().zip(h).zip(x) {
                *s += h * x;
            }
        }
        s.iter().sum::<f32>() / self.sum
    }
}

pub fn pre_emphasis(x: &[f32], coef: f32) -> Vec<f32> {
    (0..x.len())
        .map(|i| x[i] - if i > 0 { coef * x[i - 1] } else { 0.0 })
        .collect()
}

/// Frame-wise RMS energy.
pub fn rms(x: &[f32], frame: usize, hop: usize) -> Vec<f32> {
    frames(x, frame, hop)
        .map(|f| (f.iter().map(|v| v * v).sum::<f32>() / f.len() as f32).sqrt())
        .collect()
}

/// Frame-wise zero-crossing rate.
pub fn zero_crossing_rate(x: &[f32], frame: usize, hop: usize) -> Vec<f32> {
    frames(x, frame, hop)
        .map(|f| {
            f.windows(2)
                .filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0))
                .count() as f32
                / f.len() as f32
        })
        .collect()
}

fn frames(x: &[f32], frame: usize, hop: usize) -> impl Iterator<Item = &[f32]> {
    let (frame, hop) = (frame.max(1), hop.max(1));
    (0..)
        .map(move |i| i * hop)
        .take_while(move |s| s + frame <= x.len())
        .map(move |s| &x[s..s + frame])
}

/// Autocorrelation pitch estimate (Hz) within [fmin, fmax]; `None` if unvoiced.
pub fn estimate_pitch(x: &[f32], sample_rate: u32, fmin: f32, fmax: f32) -> Option<f32> {
    let sr = sample_rate as f32;
    let (lo, hi) = ((sr / fmax) as usize, (sr / fmin) as usize);
    if hi >= x.len() || lo == 0 {
        return None;
    }
    let e0: f32 = x.iter().map(|v| v * v).sum();
    if e0 < 1e-8 {
        return None;
    }
    let ac = |lag: usize| {
        x[..x.len() - lag]
            .iter()
            .zip(&x[lag..])
            .map(|(a, b)| a * b)
            .sum::<f32>()
    };
    let (best, val) = (lo..=hi)
        .map(|l| (l, ac(l)))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    if val / e0 < 0.3 {
        return None;
    }
    // parabolic interpolation around the peak
    let (y0, y2) = (ac(best - 1), ac((best + 1).min(x.len() - 1)));
    let denom = y0 - 2.0 * val + y2;
    let shift = if denom.abs() > 1e-12 {
        0.5 * (y0 - y2) / denom
    } else {
        0.0
    };
    Some(sr / (best as f32 + shift))
}

/// Energy-based voice-activity detection: true per frame where RMS exceeds `threshold_db` above the noise floor.
pub fn voice_activity(x: &[f32], frame: usize, hop: usize, threshold_db: f32) -> Vec<bool> {
    let e = rms(x, frame, hop);
    let mut sorted = e.clone();
    sorted.sort_by(f32::total_cmp);
    let floor = sorted
        .get(sorted.len() / 10)
        .copied()
        .unwrap_or(0.0)
        .max(1e-6);
    e.iter()
        .map(|v| 20.0 * (v / floor).log10() > threshold_db)
        .collect()
}

/// Synthesize a sine tone.
pub fn tone(freq: f32, secs: f32, sample_rate: u32, amp: f32) -> Vec<f32> {
    let n = (secs * sample_rate as f32) as usize;
    (0..n)
        .map(|i| amp * (2.0 * std::f32::consts::PI * freq * i as f32 / sample_rate as f32).sin())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;
    #[test]
    fn pitch_vad_resample() {
        let x = tone(220.0, 0.1, 16000, 0.5);
        let p = estimate_pitch(&x[..1024], 16000, 60.0, 500.0).unwrap();
        assert!((p - 220.0).abs() < 2.0, "{p}");
        let mut rng = Rng::new(0);
        let mut sig: Vec<f32> = (0..16000).map(|_| 0.001 * rng.normal() as f32).collect();
        sig.extend(tone(300.0, 0.5, 16000, 0.5));
        let v = voice_activity(&sig, 400, 160, 20.0);
        assert!(!v[10] && v[v.len() - 5]);
        let r = resample(&x, 16000, 8000);
        assert_eq!(r.len(), 800);
        let p2 = estimate_pitch(&r[..512], 8000, 60.0, 500.0).unwrap();
        assert!((p2 - 220.0).abs() < 3.0, "{p2}");
        let z = zero_crossing_rate(&x, 1600, 1600);
        assert!((z[0] - 2.0 * 220.0 / 16000.0).abs() < 0.003);
        assert_eq!(pre_emphasis(&[1.0, 1.0], 0.97)[1], 1.0 - 0.97);
    }
}
