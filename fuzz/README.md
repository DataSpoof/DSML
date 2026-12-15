# Fuzzing DSML

Every parser that reads untrusted bytes has a fuzz target. The list lives in
[`crates/dsml/src/fuzz.rs`](../crates/dsml/src/fuzz.rs). It covers:

* decompressors: DEFLATE, zlib, gzip, Snappy, LZ4, Zstd and Brotli;
* data files: JSON, CSV, JSONL, Parquet, Arrow, ORC and NumPy;
* model files: safetensors, GGUF, PyTorch, ONNX, DSMF and Hugging Face tokenizers;
* media: PNG, JPEG, WAV, FLAC, MP3 and Ogg Vorbis.

A target may return an error for bad input. It must never panic, hang, or allocate without bound.

There are two layers:

1. **Mutation smoke test on stable Rust.** It runs in every CI build:
   ```bash
   cargo test --release -p dsml --test fuzz_smoke
   DSML_FUZZ_ITERS=20000 DSML_FUZZ_TARGET=parquet cargo test --release -p dsml --test fuzz_smoke
   ```
2. **Coverage-guided fuzzing with libFuzzer.** This needs nightly Rust and `cargo install cargo-fuzz`.
   It runs from this directory, which is a standalone workspace so that `libfuzzer-sys` stays out of
   the dependency-free core:
   ```bash
   cd fuzz
   cargo +nightly fuzz run parquet -- -max_total_time=600 -rss_limit_mb=2048
   ```
   The scheduled `fuzz` workflow runs every target for a few minutes each night. It uploads any
   crashing inputs as artifacts.

After adding a target to `TARGETS` and `seeds()` in `fuzz.rs`, run `python fuzz/gen_targets.py`.

Findings so far:
* An Arrow IPC batch could claim 2^40 rows and abort the process with a 1 TB allocation. Fixed;
  there is a regression test in `arrow_ipc.rs`.

To submit DSML to [OSS-Fuzz](https://github.com/google/oss-fuzz) for continuous fuzzing, a project
maintainer has to apply. These targets work unchanged as the build script's fuzzers.
