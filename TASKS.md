# DSML task breakdown

This file tracks the work items from the DSML design discussion and where each one stands.
✅ means done and tested. 🟡 means partly done (the limits are described in the notes). ⬜ means not started.
Planned work is described in [ROADMAP.md](ROADMAP.md).

## Phase 1 — Foundation

| Task | Status | Where |
|---|---|---|
| Cargo workspace, five-layer crate layout, shared lints (`unsafe` denied) | ✅ | `Cargo.toml` |
| Matrix, sparse CSR, `Estimator`/`Transformer`/`Clusterer` traits, typed params, error taxonomy | ✅ | `dsml-core` |
| Seeded RNG, validation, JSON parser with limits, thread pool, SIMD kernels | ✅ | `dsml-core` |
| Linear algebra, optimisers, distributions, statistical tests, FFT | ✅ | `dsml-numerical` |
| SHA-256/HMAC, signing, differential privacy, PII redaction, access control, audit log, sandbox | ✅ | `dsml-security` |
| DSMF artifacts, safetensors, `.npy` | ✅ | `dsml-serialization` |
| ONNX export (about 45 model kinds) and import (reference interpreter), GGUF read/write with K- and I-quants, safe PyTorch checkpoint loading (zip, zip64, legacy) | ✅ | `dsml::onnx`, `dsml-serialization::{onnx, onnx_runtime, gguf, torch}`; verified locally: ONNX against onnxruntime (45 exports, 113 operator cases), 21 GGUF block types bit-exact against gguf-py, PyTorch checkpoints against torch |
| Model encryption, ML-DSA-65, releases with rollback protection, provenance | ✅ | `dsml-security::{envelope, mldsa, release, provenance}` |
| API keys with scopes and expiry, extraction monitoring, TLS | ✅ | `dsml-security::{apikeys, extraction}`, `dsml-serve`, `integrations/dsml-tls` |
| DP-SGD, adversarial attacks and training, poisoning checks, robust federated averaging | ✅ | `dsml-deep::{private, adversarial}`, `dsml-security::poison`, `dsml-distributed::{robust, secagg}` |
| Tool permissions, leak detection, red-team suite | ✅ | `dsml-llm::{tools, leak, redteam}` |
| Operating-system sandbox | 🟡 | `integrations/dsml-sandbox`: complete on Linux, resources only on Windows, no macOS |
| Ed25519 signing, ChaCha20-Poly1305 AEAD, CycloneDX/SPDX SBOM | ✅ | `dsml-security::{ed25519, aead, supply_chain}`, `dsml keygen`, `dsml sbom` |
| Logging, metrics, tracing, profiler, experiment tracking, lineage | ✅ | `dsml-observability` |

## Phase 2 — Data and evaluation

| Task | Status | Where |
|---|---|---|
| Hardened CSV/JSONL reader, `DataFrame`, schema inference | ✅ | `dsml-data` |
| Parquet and Arrow IPC read/write (structs flattened, one level of lists, all common codecs) | ✅ | `dsml-data::parquet`, `dsml-data::arrow_ipc`; both directions verified against pyarrow 26 locally |
| ORC and HDF5 readers | ✅ | `dsml-data::{orc, hdf5}`; checked against pyarrow and h5py; no writers |
| Generators, splitting, resampling, data doctor, leakage checks | ✅ | `dsml-data` |
| Metrics for every task family, drift, fairness, explainability | ✅ | `dsml-evaluation` |

## Phase 3 — Classical ML (scikit-learn replacement)

| Task | Status | Where |
|---|---|---|
| About 42 estimators, 18 transformers, pipelines, column transformer | ✅ | `dsml-learn` |
| Model selection: CV splitters, grid, random and halving search | ✅ | `dsml-learn` |
| Persistence | ✅ | every registered estimator round-trips through the declarative DSMF state format (`registry::every_model_roundtrips_through_dsmf`) |
| scikit-learn compatibility tests | 🟡 | `python/tests/test_sklearn_compat.py`; run in CI, not locally (sklearn not installed) |

## Phase 4 — AI domains

| Task | Status | Where |
|---|---|---|
| Tensors and reverse-mode autograd checked against finite differences | ✅ | `dsml-tensor` |
| Layers, optimisers, schedulers, MLP estimators, checkpoints | ✅ | `dsml-deep` |
| NLP: tokenisers, BPE/WordPiece, Word2Vec, POS, LDA, BM25, sentiment | ✅ | `dsml-nlp` |
| LLM: GPT training, KV cache, LoRA, int8, sampling, RAG, guardrails | ✅ | `dsml-llm` |
| HF tokenizer import, GPT-2 checkpoint import/export, GPTQ (one-shot and sequential)/AWQ/RTN, QAT, tiled attention | ✅ | `dsml-nlp::hf_tokenizer`, `dsml-llm::{hf, quant, attention, model}` |
| Pretrained weights shipped with DSML | ⬜ | out of scope for now; GPT-2 checkpoints can be imported |
| Vision: image ops, filters, HOG, Harris, NMS/mAP, augmentation, CNN | ✅ | `dsml-vision` |
| YOLO-style detector, U-Net, PNG and JPEG (baseline/progressive) codecs | ✅ | `dsml-vision::{yolo, unet, png, jpeg}` |
| DETR-style detector (Hungarian matching, GIoU, no NMS) and instance segmentation (centre/offset, mask AP) | ✅ | `dsml-vision::{detr, instance}` |
| Pretrained vision backbones and speech models | ⬜ | out of scope for now; models train from scratch |
| Audio: WAV, FLAC, MP3, Ogg Vorbis, STFT, mel, MFCC, resampling, pitch, VAD, CTC recogniser with n-gram LM beam search | ✅ | `dsml-audio`; MP3 and Vorbis match libsndfile decodes at 128–132 dB SNR (verified locally) |
| Generative: VAE, GAN, DDPM, n-gram LM | ✅ | `dsml-generative` |
| RL: environments, bandits, DP, Q-learning and SARSA, REINFORCE, DQN | ✅ | `dsml-rl` |
| A2C / PPO / SAC | ✅ | `dsml-rl::{actor_critic, continuous}` |
| Model-based RL (Dyna-Q, CEM-MPC) and a Gym-compatible HTTP server with a Python client | ✅ | `dsml-rl::{model_based, gym_server}`, `dsml gym-serve`, `python/dsml_gym.py` |
| Time series: ACF/PACF, ADF, Holt-Winters, ARIMA, decomposition, backtesting | ✅ | `dsml-timeseries` |
| Graph: paths, centrality, communities, DeepWalk, GCN, link prediction | ✅ | `dsml-graph` |
| Probabilistic: MH, HMC, Bayesian LR, GP, HMM, Kalman, conformal | ✅ | `dsml-probabilistic` |
| Multimodal: dual encoder, zero-shot, retrieval, fusion | ✅ | `dsml-multimodal` |

## Phase 5 — Systems and integration

| Task | Status | Where |
|---|---|---|
| AutoML: GP Bayesian optimisation, Hyperband, AutoML estimator | ✅ | `dsml-automl` |
| Quantisation, pruning, distillation, fusion compiler | ✅ | `dsml-optimization` |
| Distributed algorithms (all-reduce, parameter server, FedAvg, sharding) | ✅ | `dsml-distributed` |
| Multi-process transport | ✅ | `dsml-distributed::net`: authenticated, ChaCha20-Poly1305-encrypted TCP ring, tested across OS processes |
| Elastic, fault-tolerant training with checkpoint/restart | ✅ | `dsml-distributed::elastic` |
| MPI / NCCL | ⬜ | needs native libraries and `unsafe` FFI, which the project rules exclude |
| GPU execution | 🟡 | `bindings/dsml-gpu` (wgpu): matmul, element-wise, softmax, fused attention; tested on an NVIDIA GTX 1650 (Vulkan); no device-resident tensors or GPU autograd |
| Umbrella crate, registry, `MLBackend`, `RustBackend` | ✅ | `crates/dsml` |
| `mlpilot.yaml` parser (safe YAML subset) and `dsml` CLI | ✅ | `crates/dsml` |
| Python `dsml_mlpilot` with Rust and sklearn backends | ✅ | `python/` |
| pyo3 native bindings with NumPy buffers | ✅ | `bindings/dsml-python`; built and tested locally with cargo (maturin is not installed locally; CI builds the wheel) |
| Release builds (wheels, sdists, CLI binaries, checksums) | ✅ | `.github/workflows/release.yml`, `RELEASING.md` |
| Publishing to PyPI / crates.io | ⬜ | needs the maintainers' accounts |

## Repository and process

| Task | Status | Where |
|---|---|---|
| README, LICENSE (MIT), SECURITY, CONTRIBUTING, CODE_OF_CONDUCT, CHANGELOG, CITATION | ✅ | repository root |
| Architecture document | ✅ | `docs/architecture.md` |
| CI: test matrix, clippy, fmt, Python, bindings, interop and security gates | 🟡 | `.github/workflows/ci.yml`; written and YAML-validated, but it has not run on GitHub yet |
| Issue and PR templates | ✅ | `.github/` |
| Examples and benchmarks with measured numbers | ✅ | `crates/dsml/examples`, `BENCHMARKS.md` |
