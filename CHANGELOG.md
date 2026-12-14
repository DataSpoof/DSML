# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
* A DSML vs scikit-learn benchmark (`scripts/bench_vs_sklearn.py` with the `bench_vs_sklearn`
  example): same data and hyper-parameters; results in BENCHMARKS.md and the README.
* Example notebooks (`notebooks/`, 19 Jupyter notebooks covering every domain) with a `%%rust`
  cell magic (`notebooks/dsml_nb.py`) that compiles and runs Rust cells against the workspace and
  passes values to Python for plotting.
* Vision: a DETR-style set-prediction detector (`dsml-vision::detr`) with a Hungarian
  `linear_sum_assignment`, L1 + GIoU box losses and no NMS; centre/offset instance segmentation
  (`dsml-vision::instance`) with `mask_average_precision`.
* Interop: ONNX import with a reference interpreter (`dsml-serialization::onnx_runtime`, about 90
  operators plus `ai.onnx.ml`), checked against onnxruntime on 113 operator cases; ONNX export
  extended to about 45 model kinds, including GLMs, robust regressors, SGD, GaussianNB, LDA,
  scalers, PCA and pipelines.
* Distributed: ChaCha20-Poly1305 encryption of ring traffic (`dsml-security::aead`) and elastic,
  fault-tolerant training with checkpoint/restart (`dsml-distributed::elastic`).
* RL: Dyna-Q, learned dynamics models and CEM model-predictive control (`dsml-rl::model_based`);
  a Gym-compatible HTTP environment server (`dsml gym-serve`) and Python client (`dsml_gym`).
* LLM: sequential (layer-by-layer) GPTQ calibration (`Gpt::quantize_weights_sequential`).
* Audio: MP3 and Ogg Vorbis decoders; CTC prefix beam search fused with an n-gram language model.
* Data: ORC and HDF5 readers; Parquet DELTA/BYTE_STREAM_SPLIT encodings, Brotli/LZ4/ZSTD codecs
  and one level of nesting; progressive JPEG decoding.
* GPU: the optional `bindings/dsml-gpu` crate (wgpu) with matmul, element-wise, softmax and fused
  FlashAttention-style attention kernels and a CPU fallback.
* Python: NumPy buffer-protocol `fit_buffer` / `predict_buffer` / `predict_proba_buffer` in the
  native bindings, used automatically by `dsml_mlpilot`.
* File formats, all std-only and bounds-checked:
  * `dsml-core::compress`: CRC-32, Adler-32, DEFLATE (inflate and fixed-Huffman deflate), zlib, gzip, Snappy;
  * `dsml-data`: Parquet and Arrow IPC (file and stream) read/write for flat tables;
  * `dsml-vision`: PNG (all colour types and bit depths, Adam7) and baseline JPEG codecs;
  * `dsml-audio`: FLAC decoder and lossless encoder.
* Interop:
  * ONNX export (`dsml::onnx`, `dsml export-onnx`) for linear, logistic, tree, forest, gradient-boosting and MLP models;
  * GGUF read/write (F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0);
  * safe PyTorch checkpoint loading with an allow-listed unpickler;
  * Hugging Face `tokenizer.json` import (BPE, WordPiece, Unigram);
  * GPT-2 checkpoints in Hugging Face safetensors layout (`Gpt::from_gpt2_safetensors` / `to_gpt2_safetensors`);
  * CI `interop` job and `scripts/interop.py`, which check every format against pyarrow, Pillow,
    soundfile, onnxruntime, gguf, tokenizers, torch and transformers in both directions.
* LLM: RTN, GPTQ and AWQ low-bit weight quantisation (`dsml-llm::quant`, `Gpt::quantize_weights`),
  quantisation-aware training (`Gpt::train_qat`), and tiled online-softmax attention for KV-cached decoding
  (`dsml-llm::attention`).
* Vision: a YOLO-style single-shot grid detector with mAP evaluation (`dsml-vision::yolo`) and a U-Net
  (`dsml-vision::unet`).
* Audio: CTC loss with exact gradients, greedy and prefix-beam decoding, and a GRU-CTC recogniser (`dsml-audio::ctc`).
* RL: Soft Actor-Critic and continuous-control environments (`dsml-rl::continuous`).
* Distributed: `dsml-distributed::net`, a multi-process TCP ring (all-reduce, broadcast, barrier) with
  HMAC-SHA256 mutual authentication and authenticated, sequence-numbered frames, plus the
  `dsml-ring-worker` binary.
* Performance:
  * cache-blocked GEMM for `Matrix` (f64) and `Tensor` (f32, multi-threaded), 2.5–6× faster than the
    previous loop on 256³–1024³ products;
  * a ball tree for neighbour search above 16 features and for non-Euclidean metrics;
  * batched, multi-threaded random-forest and extra-trees prediction.
* Release: `.github/workflows/release.yml` builds wheels, sdists, CLI binaries and checksums (no publishing);
  see `RELEASING.md`.

### Fixed
* `redact_secrets` now redacts card numbers written in space-separated groups
  (`4111 1111 1111 1111`, Luhn-checked); `redact_pii` in `dsml-llm` now redacts multi-word phone
  numbers (`+1 415 555 0100`, `(415) 555-0199`, `415 555 0123`) without touching ordinary numbers.
* `dsml-optimization::fusion::Kernel::run` evaluated one element at a time through every op and
  was slower than unfused evaluation; it now runs each op over blocks of 256 elements (about 2x
  faster than unfused on a 7-op expression).
* MP3: MPEG-1 granule 1 reused zeros instead of granule 0's scalefactors when its `scfsi`
  bits were set, because the scalefactor store was reset every granule. Affected frames decoded
  with audible errors (SNR 34.7 dB against libsndfile, now 129.7 dB).
* Arrow IPC writer: 8-byte table fields (`RecordBatch.length`, `Message.bodyLength`) were
  4-byte aligned. pyarrow 26's FlatBuffers verifier rejected DSML's `.arrow`/`.arrows` files with
  "Invalid flatbuffers message"; they now read cleanly.
* Interop scripts: `audio_ref.py` no longer leaves a partial file when libsndfile cannot encode a
  case, `gguf_ref.py` skips block types the installed gguf-py cannot dequantise, and the f32 GGUF
  checks allow the one-ulp difference between numpy's and Rust's float32 `sin`.
* CLI: `--sign`, `--verify` and `--proba` now reject a following value. Previously
  `dsml predict --verify key.seed` parsed `key.seed` as the flag's value, skipped signature
  verification and still reported success (and `fit --sign key.seed` wrote an unsigned artifact).
* `.github/workflows/ci.yml` was invalid YAML: an unquoted `: ` in a step name. GitHub would have refused to run it.
* `scripts/interop.py` had literal line breaks inside two string literals, which was a syntax error.
* `IterativeImputer::transform` now runs `max_iter` refinement rounds with the fitted models, as `fit` does. Before, it always ran one round (found by clippy's `min_max` lint).

### Changed
* The workspace is now clean under `cargo clippy --all-targets -D warnings` and formatted with `cargo fmt`.
  The explicit clippy allow-list is in the root `Cargo.toml`.

## [0.1.0] — 2026-12-07

### Added
* The five-layer workspace: 24 library crates plus the `dsml` umbrella crate. See [docs/architecture.md](docs/architecture.md).
* Foundation:
  * `dsml-core`, `dsml-numerical`, `dsml-security`, `dsml-serialization` (the signed DSMF artifact format, safetensors and npy) and `dsml-observability`.
* Data and evaluation:
  * `dsml-data`: a hardened CSV/JSONL reader, `DataFrame`, generators, splitting, a doctor and leakage checks;
  * `dsml-evaluation`: metrics, drift, fairness, explainability and model comparison.
* `dsml-learn`:
  * about 42 scikit-learn-style estimators, 18 transformers;
  * pipelines, model selection and search, feature selection;
  * calibration, anomaly detection, semi-supervised learning, persistence and a registry.
* `dsml-automl`: GP Bayesian optimisation, Hyperband, AutoML with leaderboard and ensembling.
* `dsml-tensor` (autograd) and `dsml-deep`:
  * layers, including LSTM, GRU and Transformer;
  * optimisers, schedules, MLP estimators.
* Domain crates:
  * `dsml-nlp`, `dsml-llm`, `dsml-vision`, `dsml-audio`, `dsml-generative`, `dsml-rl`;
  * `dsml-timeseries`, `dsml-graph`, `dsml-probabilistic`, `dsml-multimodal`;
  * `dsml-distributed`, `dsml-optimization`.
* MLPilot integration:
  * the `MLBackend` trait and `RustBackend`;
  * the `mlpilot.yaml` parser and the `dsml` CLI (JSON I/O);
  * the Python `dsml_mlpilot` package (`RustBackend`, `SklearnBackend`);
  * the pyo3 `dsml_native` bindings source.
* Repository: README, docs, examples, a benchmark harness, CI workflow, issue and PR templates, security policy.

### Known limitations
* See [ROADMAP.md](ROADMAP.md) → "Not yet implemented".
