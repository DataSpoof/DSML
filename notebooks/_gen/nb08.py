from nblib import md, py, rs, main

cells = [
    md("## 1. Signals, spectrograms and MFCCs"),
    rs(r'''
use dsml::audio::{dsp, features::{MelConfig, log_mel_spectrogram, mfcc}, spectral::{power_spectrogram, Window}};

let sr = 16000;
// a chirp-like signal: 300 Hz, then 600 Hz, then 1200 Hz, with a silent gap
let mut x = dsp::tone(300.0, 0.3, sr, 0.5);
x.extend(vec![0.0; 1600]);
x.extend(dsp::tone(600.0, 0.3, sr, 0.5));
x.extend(dsp::tone(1200.0, 0.3, sr, 0.5));
println!("{} samples ({:.2} s)", x.len(), x.len() as f32 / sr as f32);
for (name, seg) in [("first", &x[..2048]), ("last", &x[x.len() - 2048..])] {
    println!("pitch of the {name} segment: {:.1} Hz", dsp::estimate_pitch(seg, sr, 60.0, 2000.0).unwrap_or(0.0));
}
let vad = dsp::voice_activity(&x, 400, 160, -30.0);
println!("voice activity: {} of {} frames active", vad.iter().filter(|&&v| v).count(), vad.len());
let cfg = MelConfig::speech(sr);
let mel = log_mel_spectrogram(&x, &cfg);
let mf = mfcc(&x, &cfg, 13);
println!("log-mel: {} frames x {} bands; MFCC: {} x {}", mel.len(), mel[0].len(), mf.len(), mf[0].len());
let spec = power_spectrogram(&x, 512, 160, Window::Hann);
nb::emit("x", &x);
nb::emit("mel", &mel);
nb::emit("spec_bins", &spec[0].len());
'''),
    py(r'''
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].plot(np.arange(len(rs["x"])) / 16000, rs["x"], lw=0.3); ax[0].set_xlabel("seconds"); ax[0].set_title("waveform")
ax[1].imshow(np.array(rs["mel"]).T, origin="lower", aspect="auto", cmap="magma"); ax[1].set_title("log-mel spectrogram (Rust)")
ax[1].set_xlabel("frame"); ax[1].set_ylabel("mel band"); plt.tight_layout(); plt.show()
'''),
    md("""## 2. Audio files: WAV, FLAC, MP3 and Ogg Vorbis
DSML reads WAV, FLAC, MP3 and Vorbis and writes WAV and FLAC, all in plain Rust. Here Rust writes
WAV and FLAC; if the `soundfile` package is installed, Python writes FLAC, MP3 and Ogg Vorbis files
of the same signal and DSML decodes them."""),
    rs(r'''
use dsml::audio::{dsp, wav::{Audio, write_wav_pcm16, read_wav}, flac::{write_flac, read_flac}};

let sr = 22050;
let samples: Vec<f32> = dsp::tone(440.0, 0.5, sr, 0.4).iter().zip(dsp::tone(660.0, 0.5, sr, 0.2)).map(|(a, b)| a + b).collect();
let audio = Audio::mono(sr, samples);
std::fs::create_dir_all(".nbdata")?;
let w = write_wav_pcm16(&audio);
let f = write_flac(&audio, 16)?;
std::fs::write(".nbdata/chord.wav", &w)?;
std::fs::write(".nbdata/chord.flac", &f)?;
let back = read_flac(&f)?;
let err = audio.samples.iter().zip(&back.samples).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
println!("WAV {} bytes, FLAC {} bytes ({:.0}% of WAV), FLAC round-trip max error {err:.1e}", w.len(), f.len(), 100.0 * f.len() as f32 / w.len() as f32);
println!("WAV: {:.2} s, {} Hz", read_wav(&w)?.duration_secs(), read_wav(&w)?.sample_rate);
'''),
    py(r'''
try:
    import soundfile as sf
    data, rate = sf.read(".nbdata/chord.flac")
    print("soundfile reads DSML's FLAC:", data.shape, rate)
    written = []
    for ext, fmt, sub in [("flac", "FLAC", "PCM_16"), ("ogg", "OGG", "VORBIS"), ("mp3", "MP3", "MPEG_LAYER_III")]:
        try:
            sf.write(f".nbdata/ref.{ext}", data, rate, format=fmt, subtype=sub)
            written.append(ext)
        except Exception as e:
            print(f"this libsndfile cannot write {ext}: {e}")
    print("written by soundfile:", written)
except ImportError:
    print("soundfile not installed; the next cell will skip")
'''),
    rs(r'''
use dsml::audio::{flac::read_flac, mp3::read_mp3, vorbis::read_vorbis, wav::read_wav};

let reference = read_wav(&std::fs::read(".nbdata/chord.wav")?)?.samples;
for (path, name) in [(".nbdata/ref.flac", "FLAC"), (".nbdata/ref.ogg", "Vorbis"), (".nbdata/ref.mp3", "MP3")] {
    let Ok(bytes) = std::fs::read(path) else { continue };
    let a = match name { "FLAC" => read_flac(&bytes)?, "Vorbis" => read_vorbis(&bytes)?, _ => read_mp3(&bytes)? };
    // lossy codecs add an encoder delay, so report the best-aligned correlation
    let s = a.to_mono();
    let best = (0..3000usize).step_by(1).map(|lag| {
        let n = reference.len().min(s.len().saturating_sub(lag));
        let dot: f32 = (0..n).map(|i| reference[i] * s[i + lag]).sum();
        let (ea, eb): (f32, f32) = ((0..n).map(|i| reference[i].powi(2)).sum(), (0..n).map(|i| s[i + lag].powi(2)).sum());
        dot / (ea * eb).sqrt().max(1e-9)
    }).fold(0.0f32, f32::max);
    println!("{name:<7} {:>6} bytes -> {} samples at {} Hz, correlation with the original {best:.4}", bytes.len(), s.len(), a.sample_rate);
}
'''),
    md("""## 3. Speech recognition with CTC
A small recurrent acoustic model trained with the CTC loss on synthetic "words" made of tones
(three tone frequencies play the role of phonemes). Decoding uses greedy search or a prefix beam
search."""),
    rs(r'''
use dsml::core::Rng;
use dsml::audio::features::MelConfig;
use dsml::audio::ctc::{recognizer_features, CtcRecognizer, label_error_rate};

fn utterance(rng: &mut Rng, cfg: &MelConfig) -> (Vec<Vec<f32>>, Vec<usize>) {
    let freqs = [500.0f32, 1200.0, 2600.0];
    let sr = cfg.sample_rate as f32;
    let labels: Vec<usize> = (0..2 + rng.gen_range(3)).map(|_| rng.gen_range(3)).collect();
    let mut x = vec![];
    let pause = |x: &mut Vec<f32>, rng: &mut Rng| { let len = (0.02 + 0.03 * rng.next_f64() as f32) * sr; for _ in 0..len as usize { x.push(0.01 * rng.normal() as f32); } };
    pause(&mut x, rng);
    for &l in &labels {
        let len = ((0.06 + 0.05 * rng.next_f64() as f32) * sr) as usize;
        let f = freqs[l] * (1.0 + 0.03 * rng.normal() as f32);
        for i in 0..len { x.push(0.5 * (2.0 * std::f32::consts::PI * f * i as f32 / sr).sin() + 0.01 * rng.normal() as f32); }
        pause(&mut x, rng);
    }
    (recognizer_features(&x, cfg), labels)
}
let cfg = MelConfig { sample_rate: 8000, n_fft: 256, hop: 80, n_mels: 20, fmin: 50.0, fmax: 4000.0 };
let mut rng = Rng::new(5);
let (utts, labels): (Vec<_>, Vec<_>) = (0..180).map(|_| utterance(&mut rng, &cfg)).unzip();
let mut rec = CtcRecognizer::new(20, 3, 32, 0)?;
let t = std::time::Instant::now();
let h = rec.fit(&utts[..150], &labels[..150], 12, 8, 1e-2, 1)?;
println!("trained in {:.1}s, CTC loss {:.2} -> {:.2}", t.elapsed().as_secs_f32(), h[0], h.last().unwrap());
let greedy: Vec<Vec<usize>> = utts[150..].iter().map(|u| rec.transcribe(u, 1)).collect::<Result<_, _>>()?;
let beam: Vec<Vec<usize>> = utts[150..].iter().map(|u| rec.transcribe(u, 4)).collect::<Result<_, _>>()?;
println!("label error rate: greedy {:.3}, beam search {:.3}", label_error_rate(&greedy, &labels[150..]), label_error_rate(&beam, &labels[150..]));
for i in 0..4 { println!("  truth {:?} -> heard {:?}", labels[150 + i], beam[i]); }
nb::emit("ctc_loss", &h);
'''),
    py('plt.plot(rs["ctc_loss"]); plt.xlabel("epoch"); plt.ylabel("CTC loss"); plt.show()'),
]

main("08_audio", "Audio and speech",
     """`dsml::audio`: DSP (resampling, filters, pitch, voice activity), FFT spectrograms, mel features and
MFCCs, WAV/FLAC/MP3/Vorbis codecs, and CTC speech recognition with beam search.""", cells)
