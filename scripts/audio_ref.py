"""Write MP3 and Ogg Vorbis test files plus reference decodes for `crates/dsml-audio/tests/codecs.rs`.

Uses libsndfile through the `soundfile` package (libvorbis for Vorbis, LAME/mpg123 for MP3):

    pip install soundfile numpy
    python scripts/audio_ref.py <dir>
    DSML_AUDIO_REF_DIR=<dir> cargo test -p dsml-audio --test codecs

Each `<file>.ref` holds little-endian float32 values: channel count, sample rate, then each
channel's samples (planar), as decoded by libsndfile.
"""
import io
import os
import sys

import numpy as np
import soundfile as sf


def signal(sr, seconds, channels):
    t = np.arange(int(sr * seconds)) / sr
    rng = np.random.default_rng(0)
    chans = []
    for c in range(channels):
        f0 = 220.0 * (c + 1)
        x = 0.4 * np.sin(2 * np.pi * f0 * t) + 0.2 * np.sin(2 * np.pi * 3.1 * f0 * t * (1 + 0.1 * t))
        x += 0.05 * rng.standard_normal(len(t))  # broadband content exercises all bands
        x[int(len(t) * 0.5):int(len(t) * 0.52)] *= 4  # transient -> short blocks
        chans.append(np.clip(x, -1, 1))
    return np.stack(chans, axis=1).astype(np.float32)


def write_ref(path):
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    ch = data.shape[1]
    out = np.concatenate([np.array([ch, sr], dtype=np.float32), data.T.reshape(-1)])
    out.astype("<f4").tofile(path + ".ref")


def main(d):
    os.makedirs(d, exist_ok=True)
    cases = [
        ("vorbis_stereo_44k.ogg", 44100, 2, dict(format="OGG", subtype="VORBIS")),
        ("vorbis_mono_22k.ogg", 22050, 1, dict(format="OGG", subtype="VORBIS")),
        ("vorbis_stereo_48k_q9.ogg", 48000, 2, dict(format="OGG", subtype="VORBIS", compression_level=0.0)),
        ("vorbis_stereo_lowq.ogg", 32000, 2, dict(format="OGG", subtype="VORBIS", compression_level=1.0)),
        ("mp3_stereo_44k.mp3", 44100, 2, dict(format="MP3", subtype="MPEG_LAYER_III")),
        ("mp3_mono_22k.mp3", 22050, 1, dict(format="MP3", subtype="MPEG_LAYER_III")),
        ("mp3_stereo_16k_lowq.mp3", 16000, 2, dict(format="MP3", subtype="MPEG_LAYER_III", compression_level=1.0)),
        ("mp3_stereo_11k.mp3", 11025, 2, dict(format="MP3", subtype="MPEG_LAYER_III")),
    ]
    for name, sr, ch, kw in cases:
        path = os.path.join(d, name)
        try:
            # encode in memory so a failed encode never leaves a partial file behind
            buf = io.BytesIO()
            sf.write(buf, signal(sr, 1.5, ch), sr, **kw)
        except Exception as e:  # older libsndfile builds lack MP3 or compression_level
            print("skip", name, e)
            continue
        with open(path, "wb") as fh:
            fh.write(buf.getvalue())
        write_ref(path)
        print("wrote", name)


if __name__ == "__main__":
    main(sys.argv[1])
