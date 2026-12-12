//! MP3 and Ogg Vorbis decoding checked against a reference decoder.
//!
//! Set `DSML_AUDIO_REF_DIR` to a directory of `*.mp3` / `*.ogg` files, each next to a
//! `<file>.ref` holding the reference decoder's output: little-endian `f32` values, first the
//! channel count, then the sample rate, then each channel's samples one channel after the other
//! (planar). `scripts/audio_ref.html` produces these files with the browser's own decoder (FFmpeg
//! in Chromium). Without the variable these tests do nothing.

use dsml_audio::wav::Audio;

fn load_ref(path: &std::path::Path) -> (usize, u32, Vec<Vec<f32>>) {
    let b = std::fs::read(path).unwrap();
    let v: Vec<f32> = b
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let ch = v[0] as usize;
    let sr = v[1] as u32;
    let n = (v.len() - 2) / ch;
    let chans = (0..ch)
        .map(|c| v[2 + c * n..2 + (c + 1) * n].to_vec())
        .collect();
    (ch, sr, chans)
}

/// SNR in dB of `got` shifted by `lag` against `want`, with the number of overlapping samples.
fn snr_at(got: &[f32], want: &[f32], lag: isize, range: std::ops::Range<usize>) -> (f64, usize) {
    let mut sig = 0f64;
    let mut err = 0f64;
    let mut n = 0usize;
    for i in range {
        let j = i as isize + lag;
        if j < 0 || j as usize >= got.len() || i >= want.len() {
            continue;
        }
        let w = want[i] as f64;
        sig += w * w;
        err += (w - got[j as usize] as f64).powi(2);
        n += 1;
    }
    (10.0 * (sig / err.max(1e-30)).log10(), n)
}

/// Best alignment (lag of `got` relative to `want`), searched on a window of at most 8192
/// samples, then the SNR over the whole overlap at that lag.
fn compare(got: &[f32], want: &[f32], max_lag: isize) -> (isize, f64, usize) {
    let mid = want.len() / 2;
    let win = mid.saturating_sub(4096)..(mid + 4096).min(want.len());
    let lag = (-max_lag..=max_lag)
        .max_by(|&a, &b| {
            snr_at(got, want, a, win.clone())
                .0
                .total_cmp(&snr_at(got, want, b, win.clone()).0)
        })
        .unwrap_or(0);
    let (snr, n) = snr_at(got, want, lag, 0..want.len());
    (lag, snr, n)
}

fn check(name: &str, a: &Audio, min_snr: f64) {
    let dir = std::path::PathBuf::from(std::env::var("DSML_AUDIO_REF_DIR").unwrap());
    let (ch, sr, want) = load_ref(&dir.join(format!("{name}.ref")));
    assert_eq!(a.channels as usize, ch, "{name}: channels");
    assert_eq!(a.sample_rate, sr, "{name}: sample rate");
    let frames = a.samples.len() / ch;
    for (c, w) in want.iter().enumerate() {
        let got: Vec<f32> = (0..frames).map(|i| a.samples[i * ch + c]).collect();
        let (lag, snr, n) = compare(&got, w, 2400);
        eprintln!(
            "{name} ch{c}: dsml {} samples, reference {}, lag {lag}, overlap {n}, SNR {snr:.1} dB",
            got.len(),
            w.len()
        );
        assert!(
            snr >= min_snr,
            "{name} ch{c}: SNR {snr:.1} dB below {min_snr} dB"
        );
    }
}

fn files(ext: &str) -> Vec<String> {
    let Ok(dir) = std::env::var("DSML_AUDIO_REF_DIR") else {
        eprintln!("DSML_AUDIO_REF_DIR not set; skipping");
        return vec![];
    };
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.to_lowercase().ends_with(ext))
        .collect();
    v.sort();
    v
}

#[test]
fn mp3_matches_reference_decoder() {
    for f in files(".mp3") {
        let dir = std::path::PathBuf::from(std::env::var("DSML_AUDIO_REF_DIR").unwrap());
        let a = dsml_audio::mp3::read_mp3(&std::fs::read(dir.join(&f)).unwrap())
            .unwrap_or_else(|e| panic!("{f}: {e}"));
        check(&f, &a, 60.0);
    }
}

#[test]
fn vorbis_matches_reference_decoder() {
    for f in files(".ogg") {
        let dir = std::path::PathBuf::from(std::env::var("DSML_AUDIO_REF_DIR").unwrap());
        let a = dsml_audio::vorbis::read_vorbis(&std::fs::read(dir.join(&f)).unwrap())
            .unwrap_or_else(|e| panic!("{f}: {e}"));
        check(&f, &a, 60.0);
    }
}
