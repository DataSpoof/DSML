//! # dsml-audio
//!
//! * [`wav`] — bounds-checked RIFF/WAVE PCM 8/16/24/32-bit and float32 reader, PCM16 writer
//! * [`mp3`] — MP3 (MPEG-1/2/2.5 Layer III) decoder with gapless trimming
//! * [`vorbis`] — Ogg Vorbis decoder
//! * [`flac`] — FLAC decoder (all subframe types, stereo modes, CRC-checked) and lossless encoder
//! * [`spectral`] — radix-2 FFT, real FFT, inverse FFT, window functions, STFT / power spectrogram
//! * [`features`] — mel scale, mel filterbank, log-mel spectrogram, MFCC (DCT-II), deltas
//! * [`ctc`] — CTC loss and gradient, greedy and prefix-beam decoding, GRU CTC recogniser, label error rate
//! * [`dsp`] — resampling, pre-emphasis, RMS / ZCR, autocorrelation pitch, energy VAD, synthesis

pub mod ctc;
pub mod dsp;
pub mod features;
pub mod flac;
pub mod mp3;
pub mod spectral;
pub mod vorbis;
pub mod wav;
