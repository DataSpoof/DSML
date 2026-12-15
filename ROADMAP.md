# Roadmap

This roadmap is deliberately honest. Everything listed under **Implemented** exists in this
repository and has automated tests. Everything under **Not yet implemented** was part of the DSML
vision but is not built yet. Nothing in this repository should be read as claiming otherwise.

## Implemented

* **Foundation**: matrices and sparse matrices, cache-blocked multi-threaded GEMM, linear algebra,
  optimisation, distributions, hypothesis tests, FFT, special functions, security primitives,
  the DSMF artifact format, safetensors and `.npy`, observability.
  * Codecs: CRC-32/Adler-32, DEFLATE/zlib/gzip, Snappy, LZ4 (block and frame), Zstandard and
    Brotli (decoder only), all with output limits against decompression bombs.
* **Data**: a hardened CSV/JSONL reader, `DataFrame`, schema inference, dataset generators, splitting,
  resampling, a data doctor, leakage checks.
  * Parquet read/write: v1/v2 pages; PLAIN, dictionary, RLE, DELTA and BYTE_STREAM_SPLIT encodings;
    Snappy, gzip, Brotli, LZ4 and ZSTD; structs flattened and one level of lists.
  * Arrow IPC file and stream formats read/write: numeric, boolean and string columns, structs
    flattened, lists of primitives, LZ4/ZSTD body compression.
  * ORC reader (flat schemas, RLE v1/v2, dictionary, zlib/Snappy/LZ4/ZSTD).
  * HDF5 reader for numeric datasets (superblocks 0–3, compact/contiguous/chunked layouts,
    deflate/shuffle/Fletcher-32).
* **Evaluation**: classification, regression, ranking, clustering, calibration, NLP and generative metrics;
  drift, fairness, explainability and model comparison.
* **Classical ML (`dsml-learn`)**:
  * about 42 estimators and 18 transformers;
  * pipelines and column transformers;
  * CV and search (grid, random, halving), feature selection;
  * calibration, anomaly detection, semi-supervised learning;
  * persistence of every registered estimator through the declarative state format;
  * neighbour search with a KD-tree (low-dimensional Euclidean) and a ball tree (higher
    dimensions; Euclidean, Manhattan, Chebyshev, Minkowski p ≥ 1);
  * batched, multi-threaded forest prediction.
* **AutoML**: Gaussian-process Bayesian optimisation, Hyperband, a model-family search with leaderboard and ensembling.
* **Deep learning**:
  * n-d tensors with reverse-mode autograd;
  * layers: Linear, Embedding, LayerNorm, BatchNorm, Conv2d, LSTM, GRU, multi-head attention, Transformer blocks;
  * optimisers and learning-rate schedules, MLP estimators, safetensors checkpoints.
* **NLP**: tokenisation, Porter stemmer, BPE and WordPiece, Word2Vec, a perceptron POS tagger, LDA, BM25,
  keyword extraction and summarisation, sentiment, text classification. Hugging Face `tokenizer.json`
  import (BPE, WordPiece, Unigram).
* **LLM**:
  * GPT-style decoder: training, KV-cache inference with tiled online-softmax attention, LoRA, int8;
  * low-bit weight quantisation: RTN, GPTQ (one-shot and sequential layer-by-layer calibration)
    and AWQ (2–8 bits, grouped), plus quantisation-aware training;
  * GPT-2 checkpoint import/export in Hugging Face safetensors layout;
  * sampling and beam search; RAG with hybrid retrieval, guardrails, ChatML.
* **Vision**: images, PNM, PNG (all colour types, Adam7) and JPEG (baseline, extended and progressive
  decoding; baseline encoding) codecs, transforms, filters, Sobel, Otsu, HOG, Harris, IoU/NMS/mAP,
  connected components, augmentation, a CNN classifier, and these models trained from scratch:
  * a YOLO-style single-shot grid detector;
  * a DETR-style set-prediction detector (Transformer encoder–decoder with object queries,
    Hungarian matching, L1 + GIoU box loss, no NMS);
  * a U-Net for semantic segmentation;
  * centre/offset (Panoptic-DeepLab-style) instance segmentation with mask AP.
* **Audio**: WAV, FLAC, MP3 (MPEG-1/2/2.5 Layer III) and Ogg Vorbis decoding, FLAC encoding, FFT and STFT,
  mel filterbanks, MFCC, resampling, pitch estimation, VAD, CTC loss/decoding (greedy, prefix beam and
  beam search fused with an n-gram language model) and a GRU-CTC recogniser.
* **Generative**: VAE, GAN, DDPM, n-gram language model.
* **RL**:
  * environments: GridWorld, CartPole, bandits, Pendulum, PointMass;
  * bandit algorithms, value and policy iteration, Q-learning and SARSA;
  * REINFORCE with baseline, DQN, A2C, PPO, SAC;
  * model-based RL: Dyna-Q, learned dynamics models and CEM model-predictive control;
  * a Gym-compatible HTTP environment server (`dsml gym-serve`) and a Python client (`dsml_gym`).
* **Time series**: ACF/PACF, ADF test, Holt-Winters, ARIMA with auto-ARIMA, decomposition,
  lag-feature forecasting, CUSUM, MASE, backtesting.
* **Graph**: BFS/DFS, shortest paths, MST; PageRank and centralities; Louvain and label propagation;
  DeepWalk, GCN, link prediction.
* **Probabilistic**: Metropolis-Hastings and HMC (with ESS and R̂), Bayesian linear regression, GP regression,
  HMM, Kalman filter and RTS smoother, Bayesian A/B testing, conformal prediction.
* **Multimodal**: a CLIP-style dual encoder, zero-shot classification, retrieval metrics, fusion.
* **Distributed**: ring all-reduce, data-parallel SGD, a parameter server, FedAvg with DP and secure
  aggregation, consistent hashing, a retrying scheduler, and:
  * a multi-process TCP ring (all-reduce, broadcast, barrier) with HMAC-SHA256 mutual authentication
    and ChaCha20-Poly1305 encrypted frames;
  * elastic, fault-tolerant data-parallel training: workers join and leave at any time, a dropped
    worker's shard is reassigned within the step, and runs resume from atomic checkpoints.
* **Hardware**: an optional GPU backend (`bindings/dsml-gpu`, wgpu: Vulkan, Metal, DirectX 12, OpenGL)
  with tiled matmul, element-wise ops, softmax and fused FlashAttention-style attention, falling
  back to the CPU when no GPU is present. It is a separate workspace, so the main crates stay
  free of third-party dependencies.
* **Optimisation**: int8/int4 quantisation, f16/bf16, pruning, distillation loss, an expression-fusion compiler.
* **Interop**:
  * ONNX export for about 45 model kinds: linear and generalised linear models, robust regressors,
    SGD, naive Bayes, LDA, trees, forests, gradient boosting, MLPs, scalers, PCA and pipelines;
  * ONNX import with a reference interpreter (about 90 default-domain operators plus the
    `ai.onnx.ml` tree, linear and preprocessing operators);
  * GGUF read/write, including K-quants and I-quants;
  * safe PyTorch checkpoint loading (allow-listed unpickler; zip, zip64 and legacy formats).
  * These and the data, image, audio, tokenizer and GPT-2 formats are checked against the
    reference Python libraries in the CI `interop` job, and the full suite also passes locally.
* **Security**: HMAC-SHA256 and Ed25519 signing of artifacts, ChaCha20-Poly1305 encryption,
  SBOMs in CycloneDX and SPDX formats.
* **Integration**:
  * the `dsml` umbrella crate, registry, the `MLBackend` trait and `RustBackend`;
  * the `mlpilot.yaml` parser and the `dsml` CLI;
  * the Python `dsml_mlpilot` package with Rust and sklearn backends;
  * pyo3 bindings with NumPy buffer-protocol input and output;
  * a release workflow that builds wheels, binaries and the container image, with SBOMs,
    Sigstore signatures and SLSA provenance (publishing is opt-in);
  * the scikit-learn-compatible Python `dsml` package, plus Java (JNI) and Node.js (N-API) bindings.
* **Enterprise operations**:
  * `dsml-serve`: a governed registry and an inference server (metrics, A/B, shadow, drift, hot reload);
  * a signed model hub;
  * Docker, Compose and Helm;
  * data and model cards, explanations, reproducibility manifests, and SIEM export;
  * streaming out-of-core training, GPU MLP training, and nightly fuzzing of 27 parsers;
  * optional integrations: cloud storage, OIDC, Vault, MLflow/W&B, SQL warehouses, gRPC, Kafka,
    Airflow and Kubeflow.

## Not yet implemented

| Area | Missing piece | Notes |
|---|---|---|
| Data formats | ORC writer, HDF5 writer; Parquet lists of lists; Arrow dictionary, map, union and temporal types; lossless, arithmetic-coded, 12-bit and CMYK JPEG | Unsupported inputs return an `Unsupported` error rather than being misread. |
| Hardware | Device-resident GPU tensors and general autograd on the GPU; CUDA/ROCm-specific kernels | Each GPU call uploads its inputs and reads the result back. `GpuMlp` trains on the GPU through explicit backward passes. |
| Distributed | MPI and NCCL backends | These need native libraries (and `unsafe` FFI), which the project rules exclude. |
| Pretrained models | Weights shipped with DSML: language models, vision backbones, speech models | GPT-2, ONNX, GGUF and PyTorch checkpoints can be imported; all built-in models train from scratch. |
| Security | An external audit of the cryptography | ChaCha20-Poly1305, Ed25519 and SHA-256 are checked against the RFC vectors and the `cryptography` package, but not audited. |
| Release | crates.io, PyPI and GHCR publishing | The pipeline is ready, but it needs the maintainers' accounts and the `PUBLISH` variable; see RELEASING.md. |
| Assurance | Commercial support/SLA, SOC 2 or ISO certification, OSS-Fuzz enrollment | These need an organisation or an external party. docs/compliance.md maps the controls, and the fuzz harnesses are OSS-Fuzz-ready. |

## Milestones

* **v0.2**: publish wheels and crates; device-resident GPU tensors.
* **v0.3**: pretrained weights published to the signed model hub; an HDF5 and ORC writer.
* **v1.0**: API stability guarantee, scikit-learn compatibility suite at ≥ 90 % of the covered estimators.
