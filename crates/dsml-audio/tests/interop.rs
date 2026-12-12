//! FLAC interop with libsndfile (via Python `soundfile`, see `scripts/interop.py`).
//! `DSML_INTEROP_DIR`: write DSML-encoded files. `DSML_INTEROP_REF_DIR`: read reference files.
//! Without the variables these tests do nothing.

use dsml_audio::flac::{read_flac, write_flac};
use dsml_audio::wav::Audio;

fn reference(ch: usize) -> Vec<f32> {
    let sr = 16000.0;
    (0..4000)
        .flat_map(|i| {
            let t = i as f64 / sr;
            let l = 0.5 * (2.0 * std::f64::consts::PI * 440.0 * t).sin();
            let r = 0.3 * (2.0 * std::f64::consts::PI * 660.0 * t).sin();
            [l as f32, r as f32].into_iter().take(ch)
        })
        .collect()
}

#[test]
fn export_for_external_decoders() {
    let Ok(dir) = std::env::var("DSML_INTEROP_DIR") else {
        return;
    };
    let dir = std::path::Path::new(&dir);
    let st = Audio {
        sample_rate: 16000,
        channels: 2,
        samples: reference(2),
    };
    std::fs::write(dir.join("dsml_stereo16.flac"), write_flac(&st, 16).unwrap()).unwrap();
    let mono = Audio {
        sample_rate: 16000,
        channels: 1,
        samples: reference(1),
    };
    std::fs::write(dir.join("dsml_mono24.flac"), write_flac(&mono, 24).unwrap()).unwrap();
}

#[test]
fn import_reference_files() {
    let Ok(dir) = std::env::var("DSML_INTEROP_REF_DIR") else {
        return;
    };
    let dir = std::path::Path::new(&dir);
    for (name, ch, bits) in [
        ("ref_stereo16.flac", 2usize, 16),
        ("ref_mono24.flac", 1, 24),
    ] {
        let a = read_flac(&std::fs::read(dir.join(name)).unwrap())
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!((a.sample_rate, a.channels as usize), (16000, ch));
        let want = reference(ch);
        assert_eq!(a.samples.len(), want.len());
        let tol = 1.0 / (1u64 << (bits - 1)) as f32 * 1.01 + 1e-7;
        for (x, y) in a.samples.iter().zip(&want) {
            assert!((x - y).abs() <= tol, "{name}: {x} vs {y}");
        }
    }
}
