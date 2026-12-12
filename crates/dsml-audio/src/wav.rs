//! WAV (RIFF/WAVE) reading and writing with strict bounds checking.
//!
//! Untrusted files are parsed defensively: every chunk size is validated against the buffer,
//! and the decoded sample count is capped (default 1 billion samples) to prevent memory exhaustion.

use dsml_core::{DsmlError, Result};

/// Decoded audio: interleaved channels converted to mono-or-multichannel `f32` in [-1, 1].
#[derive(Clone, Debug, PartialEq, dsml_derive::State)]
pub struct Audio {
    pub sample_rate: u32,
    pub channels: u16,
    /// Interleaved samples.
    pub samples: Vec<f32>,
}

impl Audio {
    pub fn mono(sample_rate: u32, samples: Vec<f32>) -> Self {
        Audio {
            sample_rate,
            channels: 1,
            samples,
        }
    }
    pub fn n_frames(&self) -> usize {
        self.samples.len() / self.channels.max(1) as usize
    }
    pub fn duration_secs(&self) -> f64 {
        self.n_frames() as f64 / self.sample_rate.max(1) as f64
    }
    /// Average channels to mono.
    pub fn to_mono(&self) -> Vec<f32> {
        let c = self.channels.max(1) as usize;
        self.samples
            .chunks(c)
            .map(|f| f.iter().sum::<f32>() / c as f32)
            .collect()
    }
}

const MAX_SAMPLES: usize = 1_000_000_000;

fn u16le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Parse a WAV file from bytes.
pub fn read_wav(bytes: &[u8]) -> Result<Audio> {
    let bad = |m: &str| DsmlError::invalid(format!("invalid WAV: {m}"));
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(bad("missing RIFF/WAVE header"));
    }
    let mut pos = 12;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32le(bytes, pos + 4) as usize;
        let body = pos + 8;
        let end = body
            .checked_add(size)
            .ok_or_else(|| bad("chunk size overflow"))?;
        if end > bytes.len() {
            return Err(bad("chunk extends past end of file"));
        }
        if id == b"fmt " {
            if size < 16 {
                return Err(bad("fmt chunk too small"));
            }
            let mut format = u16le(bytes, body);
            let channels = u16le(bytes, body + 2);
            let rate = u32le(bytes, body + 4);
            let bits = u16le(bytes, body + 14);
            if format == 0xFFFE && size >= 26 {
                format = u16le(bytes, body + 24); // WAVE_FORMAT_EXTENSIBLE sub-format
            }
            if channels == 0 || channels > 64 || rate == 0 || rate > 1_000_000 {
                return Err(bad("unsupported channel count or sample rate"));
            }
            fmt = Some((format, channels, rate, bits));
        } else if id == b"data" {
            let (format, channels, rate, bits) =
                fmt.ok_or_else(|| bad("data chunk before fmt chunk"))?;
            let data = &bytes[body..end];
            let samples: Vec<f32> = match (format, bits) {
                (1, 8) => data.iter().map(|&b| (b as f32 - 128.0) / 128.0).collect(),
                (1, 16) => data
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                    .collect(),
                (1, 24) => data
                    .chunks_exact(3)
                    .map(|c| {
                        (((c[2] as i32) << 24 | (c[1] as i32) << 16 | (c[0] as i32) << 8) >> 8)
                            as f32
                            / 8_388_608.0
                    })
                    .collect(),
                (1, 32) => data
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0)
                    .collect(),
                (3, 32) => data
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
                _ => {
                    return Err(DsmlError::unsupported(format!(
                        "WAV format {format} with {bits} bits"
                    )))
                }
            };
            if samples.len() > MAX_SAMPLES {
                return Err(DsmlError::resource("WAV exceeds sample limit"));
            }
            if samples.iter().any(|v| !v.is_finite()) {
                return Err(bad("non-finite float samples"));
            }
            return Ok(Audio {
                sample_rate: rate,
                channels,
                samples,
            });
        }
        pos = end + (size & 1); // chunks are word-aligned
    }
    Err(bad("no data chunk"))
}

/// Encode as 16-bit PCM WAV (samples clipped to [-1, 1]).
pub fn write_wav_pcm16(a: &Audio) -> Vec<u8> {
    let data_len = a.samples.len() * 2;
    let mut out = Vec::with_capacity(44 + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&a.channels.to_le_bytes());
    out.extend_from_slice(&a.sample_rate.to_le_bytes());
    out.extend_from_slice(&(a.sample_rate * a.channels as u32 * 2).to_le_bytes());
    out.extend_from_slice(&(a.channels * 2).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    for s in &a.samples {
        out.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_and_rejects_malformed() {
        let a = Audio::mono(
            8000,
            (0..800).map(|i| (i as f32 * 0.05).sin() * 0.5).collect(),
        );
        let bytes = write_wav_pcm16(&a);
        let b = read_wav(&bytes).unwrap();
        assert_eq!((b.sample_rate, b.channels, b.samples.len()), (8000, 1, 800));
        assert!(a
            .samples
            .iter()
            .zip(&b.samples)
            .all(|(x, y)| (x - y).abs() < 1e-4));
        // truncated / lying chunk sizes must error, never panic
        assert!(read_wav(&bytes[..30]).is_err());
        let mut evil = bytes.clone();
        evil[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(read_wav(&evil).is_err());
        assert!(read_wav(b"not a wav file at all").is_err());
        assert!((b.duration_secs() - 0.1).abs() < 1e-9);
    }
}
