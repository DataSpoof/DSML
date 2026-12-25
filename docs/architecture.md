# DSML architecture

DSML (DataSpoof Machine Learning) is a Cargo workspace of 24 library crates plus the `dsml`
umbrella crate. Crates are arranged in five layers. A crate may depend only on crates in its own
layer or the layers below it.

```
Layer 5  Systems & integration   dsml (umbrella, registry, MLBackend, mlpilot.yaml, CLI)
                                 dsml-automl · dsml-distributed · dsml-optimization
Layer 4  AI domains              dsml-deep · dsml-nlp · dsml-llm · dsml-vision · dsml-audio
                                 dsml-generative · dsml-rl · dsml-timeseries · dsml-graph
                                 dsml-probabilistic · dsml-multimodal
Layer 3  Classical ML            dsml-learn
         Differentiable compute  dsml-tensor (n-d f32 tensors + tape autograd)
Layer 2  Data & evaluation       dsml-data · dsml-evaluation
Layer 1  Foundation              dsml-core · dsml-numerical · dsml-security
                                 dsml-serialization · dsml-observability
```

## Layer 1 — Foundation

| Crate | Responsibility |
|---|---|
| `dsml-core` | `Matrix` (row-major f64), sparse CSR, the `Estimator`/`Transformer`/`Clusterer` traits, typed `Params`, the `DsmlError` taxonomy, a seeded PCG `Rng`, input validation, a JSON parser with limits, thread-pool helpers and the audited SIMD kernels. |
| `dsml-numerical` | Linear algebra (LU, Cholesky, QR, symmetric eigensolver, SVD, least squares, pseudo-inverse), optimisers (L-BFGS, Nelder–Mead, golden section), probability distributions, hypothesis tests, special functions, FFT, quadrature and root finding. |
| `dsml-security` | SHA-256/HMAC, artifact signing, differential privacy (Laplace/Gaussian mechanisms, privacy budget), PII redaction, access control, audit log, a resource sandbox, adversarial-robustness checks and supply-chain manifests. |
| `dsml-serialization` | The DSMF model-artifact format (declarative, versioned, size-limited, optionally signed), safetensors and `.npy` codecs. |
| `dsml-observability` | Structured logging, metrics, tracing spans, a profiler, experiment tracking and data lineage. |

## Layer 2 — Data and evaluation

`dsml-data` provides the `DataFrame`, a hardened CSV/JSONL reader with row, column and byte limits, schema
inference, dataset generators, train/test splitting, resampling, a data "doctor" and leakage detection.
It also reads and writes flat Parquet and Arrow IPC files, using the codecs in `dsml-core::compress`.
`dsml-evaluation` provides classification, regression, ranking, clustering, calibration, NLP and
generative metrics, plus drift, fairness, explainability (permutation importance, PDP) and
statistical model comparison.

## Layer 3 — Classical ML and tensors

`dsml-learn` is the scikit-learn replacement. It has about 42 estimators and 18 transformers, pipelines,
column transformers, model selection (CV splitters, grid/random/halving search), feature
selection, calibration, anomaly detection, semi-supervised learning, persistence and a name-based
registry. `dsml-tensor` is the differentiable compute substrate. It provides broadcasting n-d tensors and a
tape-based reverse-mode autograd, and every op is checked against finite differences.

## Layer 4 — AI domains

Every domain crate builds on `dsml-tensor`/`dsml-deep` (neural parts) and `dsml-core`/`dsml-numerical`
(classical parts). Each domain crate has its own README section in its `lib.rs` documentation.

## Layer 5 — Systems and integration

* `dsml-automl` covers search spaces, Gaussian-process Bayesian optimisation, Hyperband and an `AutoML` estimator.
* `dsml-optimization` covers int8/int4 quantisation, f16/bf16, pruning, distillation and an expression-fusion compiler.
* `dsml-distributed` covers ring all-reduce, data-parallel SGD, a parameter server, FedAvg with DP and secure
  aggregation, consistent hashing and a retrying scheduler. These run in-process on threads. `net` runs the
  ring collectives across processes over TCP with mutual authentication and ChaCha20-Poly1305 encrypted
  frames. `robust` averages updates of untrusted clients, `secagg` hides them from the server.
* `dsml` re-exports everything and adds:
  * the unified registry;
  * ONNX export (`dsml::onnx`);
  * the `MLBackend` contract and `RustBackend`;
  * the `mlpilot.yaml` parser;
  * the `dsml` CLI.

## MLPilot integration

```
mlpilot.yaml ──► python/dsml_mlpilot ──► MLBackend
                                          ├─ RustBackend ─► dsml_native (pyo3, in-process)
                                          │              └► dsml CLI (JSON over stdout) ← fallback
                                          └─ SklearnBackend (optional scikit-learn)
```

The Rust `dsml::backend::MLBackend` trait and the Python `MLBackend` ABC have the same methods:

* `fit`
* `predict`
* `predict_proba`
* `evaluate`
* `save`
* `info`

## Security model (summary)

* `unsafe_code = "deny"` is set workspace-wide. The only exceptions are two audited ones: the AVX2 kernels and the tracking allocator.
* No third-party crates are used in the main workspace, so the supply-chain surface is the Rust toolchain only.
* Model files are declarative data, never code. Loading validates shapes, structure and limits; for example,
  tree child pointers must point forward, which rules out cyclic trees.
* All parsers enforce size limits and return errors on malformed input: CSV, JSON, YAML, WAV, PNM, DSMF and safetensors.
* Artifacts can be signed (Ed25519, hybrid ML-DSA-65, HMAC-SHA256) and encrypted, with `load_verified` on load.
* LLM inputs go through guardrails: prompt-injection heuristics, PII redaction and ChatML control-token neutralisation.
  RAG retrieval drops documents that look like injection attempts or that the user may not read; `ToolGate` decides every tool call.

See [SECURITY.md](../SECURITY.md) for the threat model and reporting process.
