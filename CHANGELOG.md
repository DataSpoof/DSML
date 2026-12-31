# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Security
* **Fixed:** `AccessControl::issue_api_key` derived keys from a caller-supplied reproducible generator, so keys
  could be predicted. Keys, tokens, nonces and privacy noise now come from `SecureRng`.
* **Fixed:** secure-aggregation masks all came from one shared seed, which the server could use to remove them.
  `secagg` now agrees on a key per pair of clients (signed X25519) and survives dropouts.
* **Fixed:** differential-privacy noise was reproducible from a seed.
* **Fixed:** an audit log could be rewritten completely by anyone able to write the file; checkpoints can
  now be signed and anchored.
* **Fixed:** `dsml-secrets` accepted `http://localhost.evil.com` as a local address.
* **Fixed:** the inference server accepted requests with duplicate `Content-Length` headers and had no total
  deadline per request; admin endpoints without authentication now answer only to the local machine.

### Added (security)
* Model files: encryption at rest (`envelope`, `fit --encrypt`, `dsml encrypt|decrypt`, `VaultKey`), releases with
  rollback protection (`dsml release|accept-release`, `hub pull --state`), signed SLSA provenance
  (`dsml provenance|verify-provenance`), and hybrid Ed25519 + ML-DSA-65 signatures.
* `dsml-serve`: API keys with expiry, scopes, models and rate limits (`keys issue|revoke|list`, `--api-keys`,
  `--rows-per-sec`), detection of model copying (`--watch-extraction`, `--block-extraction`), encrypted registries.
* `dsml-deep`: `private` (DP-SGD with a Rényi accountant) and `adversarial` (FGSM, PGD, adversarial training,
  backdoor search). `dsml_security::poison` finds suspicious training rows.
* `dsml-distributed`: median, trimmed-mean, Krum and Multi-Krum averaging (`FedConfig::aggregator`).
* `dsml-llm`: `tools::ToolGate`, `leak::LeakDetector`, `redteam`, and `retrieve_for` with per-document readers.
* Integrations: `dsml-tls` (TLS and mutual TLS, `dsml-serve-tls`) and `dsml-sandbox` (Landlock, seccomp, Job Objects).
* CI: actions pinned to commits, CodeQL, Dependabot, CODEOWNERS, Miri, advisory checks, ML-DSA against
  OpenSSL, and a reproducible-build check.

### Changed (breaking)
* `issue_api_key(id)`, `laplace_mechanism`, `gaussian_mechanism`, `dp_mean`, `dp_count` and `dp_histogram` no longer
  take a random generator. `pairwise_masks` is gone; use `secagg`. `FedConfig` has a new field.
* `dsml-serve` rejects options it does not know instead of ignoring them.

### Added (reinforcement learning)
* 63 algorithms in `dsml-rl`, 77 in total:
  * Bandits: softmax, gradient, KL-UCB, EXP3, LinUCB, linear Thompson sampling.
  * Planning: modified policy iteration, prioritized sweeping, Monte Carlo tree search.
  * Tabular and linear: Monte Carlo control, TD(λ), expected and n-step SARSA, SARSA(λ), double Q-learning,
    Watkins's Q(λ), LSPI.
  * Deep Q-learning: double, dueling, prioritized, n-step, noisy, C51, QR-DQN, IQN, Rainbow, DRQN.
  * Policies: natural policy gradient, TRPO, A3C, IMPALA, PPO for continuous actions, recurrent PPO, discrete SAC.
  * Continuous control: DDPG, TD3, TQC, REDQ. Evolution: evolution strategies, CMA-ES, augmented random search.
  * Model-based: PETS, MBPO, Dreamer, AlphaZero, MuZero (the last three in compact versions for small problems).
  * Offline and imitation: BCQ, CQL, IQL, TD3+BC, AWAC, Decision Transformer, behaviour cloning, DAgger, GAIL.
  * Exploration: hindsight experience replay, random network distillation, curiosity (ICM).
  * Multi-agent: independent Q-learning, VDN, QMIX, MAPPO, MADDPG.
* Environments: FrozenLake, CliffWalking, MountainCar, a contextual bandit, a memory task, a chain with a hidden
  reward, bit flipping, tic-tac-toe, a two-step team game and a covering task for two agents.
* `Env` and `ContinuousEnv` have a new method `truncated` (default: false), so agents can tell time limits from
  real ends.

### Performance
Results are the same as before up to rounding, except where noted. Timings are in BENCHMARKS.md.
* **Linear algebra:** Cholesky, LU, solve, inverse, determinant, QR, `eigh` and SVD work in blocks on top of the
  packed matrix product. Real FFTs use a half-length complex transform.
* **Neural networks:** vectorized `exp`, `tanh`, softmax and GELU (`dsml_core::vmath`), buffers reused between steps
  (`dsml_core::scratch`), and fused layer normalisation, attention, LSTM and GRU steps.
* **SVC, SVR, OneClassSVM:** new SMO solver with shrinking, second-order working sets and a single-precision
  kernel cache. On one benchmark the accuracy of SVC moved from 0.7855 to 0.7850 (one row in 2,000).
* **Classical algorithms:** ExtraTrees, IncrementalPCA, TruncatedSVD, GaussianMixture, LocalOutlierFactor, NMF,
  HuberRegressor, LogisticRegression, LabelPropagation, LabelSpreading, IterativeImputer, SelectKBest and exact
  t-SNE.
* **Nearest neighbours:** scan in single precision, then check every point that could be among the nearest in
  double precision. The answers are the same.
* **Files and audio:** JPEG, PNG and FLAC decoding, JPEG encoding, CSV reading, spectrograms, MFCC, resampling,
  Word2Vec, non-maximum suppression and exact vector search.
* **Fourth round:** KNNImputer (37×), MissingIndicator, MaxAbsScaler, WordPiece and BPE training, BPE encoding,
  multi-class LogisticRegression (and with it self-training, one-vs-rest, stacking and grid search), attention with
  many queries (1.9×; it now copies its inputs for the length of the call), and CSV files of numbers, which are
  read and parsed piece by piece without holding the text in memory.
* **Fifth round, small data:** at 10,000 rows KMeans (6×), HistGradientBoosting (2.3×; 16× for one row),
  LinearRegression (2.8×), PCA (2×), medium matrix products, and batch predictions of GaussianNB and
  GradientBoosting. LinearRegression now uses the normal equations from 2,048 rows instead of 16,384.
* **CI:** the benchmark check never failed, because a pipe hid its exit code. It now fails on slowdowns of more than 2×
  that show in three measurements in a row, and leaves out timings too short to compare.
* **GPU:** `GpuMlp` keeps data, weights and optimizer state in GPU memory. `GpuTensor` and the `*_resident`
  operations let kernels be chained without copying results back.

* **Tensors:** operations on two tensors of different shapes (broadcasting) no longer compute divisions for every
  element. The results are bit-identical.

### Added (performance options, off by default)
* `TSNE::method = "barnes_hut"` with `angle`: approximate forces, for tens of thousands of points.
* `KMeans::single_precision`: iterations in single precision.
* `dsml_llm::rag::IvfIndex`: approximate vector search that looks into `n_probe` groups only.
* `dsml-core` feature `avx512`: AVX-512 kernels, used when the processor has them (needs Rust 1.89).

### Changed (automatic differentiation)
* Values made with `Tape::constant` no longer get a gradient, and `backward` keeps the gradients of leaves only.
  Use `leaf` for inputs whose gradient you need, or `backward_retain` to keep all gradients.

### Fixed
* Opening the GPU from several threads at once could hang.

### Added (a notebook for every algorithm)
* `examples/notebooks/`: 245 executed notebooks, one per algorithm, each on a small real dataset that
  ships with the repository. `_gen/build.py` checks, executes and indexes them.
* `GaussianMixture` supports the `tied` and `spherical` covariance types; unknown types are an error.

### Fixed (found while writing those notebooks)
* `ComplementNB` normalised its weights, which made every predicted probability equal to 1/k. It now
  matches scikit-learn's default (`norm=False`).
* `ks_2samp` returned p = 0 for identical samples, so `DriftMonitor` reported drift between a dataset
  and itself. p-values of the t, chi-square, F and normal tests are now computed from the upper tail
  and no longer round to exactly 0.
* `HalvingGridSearchCV::cv_results_` holds every round instead of only the last one.
* `counterfactual` no longer misses a successful change when another candidate was tried first.
* `GaussianMixture` treated `tied` and `spherical` as `full`, and started from a single k-means run;
  it now uses the best of 10 (1 above 20,000 rows).
* `SamplerConfig::repetition_penalty` applies once per distinct token instead of once per occurrence,
  which compounded in long texts.
* `QWeight::pack` and `size_bytes` use exactly `bits` bits per weight; 2- and 3-bit weights took 4.
  Codes packed by earlier versions at 2, 3, 5, 6 or 7 bits have a different layout.
* `redact_pii` recognises unformatted national phone numbers such as `09071512433`.

### Added (benchmarks of the other domains)
* `scripts/bench_domains.py` and the `bench_domains` example (crate `dsml`) benchmark 104 workloads
  outside classical machine learning against the specialist library for each: PyTorch (deep
  learning, attention), statsmodels (time series), scikit-image and torchvision (vision), gensim,
  rank_bm25 and Hugging Face tokenizers (NLP), FAISS (vector search), librosa and SciPy (audio),
  networkx (graphs), gymnasium and Stable-Baselines3 (RL), hmmlearn, scikit-learn and NumPy/SciPy
  (probabilistic and numerical), Optuna (AutoML), MAPIE and scikit-learn (meta-estimators, text
  vectorizers, metrics). Results are in BENCHMARKS.md and ALGORITHMS.md.
* `dsml_tensor::CsrF32` and `Var::spmm`: sparse × dense products with gradients (used by `Gcn`).
* `VectorStore::search_batch` (blocked matrix-product scoring for many queries) and
  `Bpe::encode_batch`.
* `Word2Vec::workers` (Hogwild training on several threads; 0 or 1 keeps the deterministic
  sequential path) and `Word2Vec::sample` (frequent-word subsampling). Older models load with both
  at 0, which is the previous behaviour.
* `dsml_core::parallel::pool_map`: a process-wide pool of worker threads for short parallel steps
  that repeat many times, and `in_worker` / `mark_worker`, so nested parallel code runs inline
  instead of oversubscribing the machine.

### Changed (performance found while benchmarking the other domains)
* `Bpe::train` keeps pair counts incrementally with a lazy max-heap (the merges are identical);
  `encode` caches merge ranks. Training on the benchmark corpus: 48 s → 0.25 s.
* `WordPiece::train` tokenises each distinct word once; `BM25` scores through an inverted index;
  `CountVectorizer` and `TfidfVectorizer` analyse documents once, in parallel.
* Tensors: broadcasts of biases, per-row and per-channel values need no index map; `permute`
  transposes in tiles; small batched products and `conv2d` (forward and backward) run per sample
  on the worker pool; `sgemm` row blocks run on the pool instead of starting threads for every
  product. Benchmark training times: CNN 45 s → 8.4 s, Transformer 202 s → 54 s, GPT 443 s → 122 s.
* `flash_attention` is parallel over query blocks.
* `linalg`: LU, Cholesky and their solves use SIMD rows and parallel updates; tall `svd` is
  QR-first, and the Jacobi rotations work on contiguous rows.
* `GaussianProcessRegressor` computes squared distances once and scores length-scale candidates
  in parallel; `predict_dist` is row-parallel. HMM Viterbi works on precomputed log tables.
* `gaussian_blur` is separable and row-parallel; `power_spectrogram` is parallel over frames;
  `lowpass` filters blocks in parallel. `LogisticRegression` skips zero entries of sparse-looking
  dense input.
* `scripts/bench_large.py`: worker output goes to temporary files instead of pipes, so a worker that
  writes a lot to stderr (warning floods) can no longer deadlock the driver.

### Added (benchmarks of the remaining classical algorithms)
* `scripts/bench_algos.py` and the `bench_algos` example benchmark 68 `dsml-learn` algorithms against
  scikit-learn, each in its own process, with fit time, peak memory, score and background CPU load.
  Results are in BENCHMARKS.md and ALGORITHMS.md.
* `dsml_numerical::linalg::eigh_largest_psd` (top-k eigenpairs by block subspace iteration) and
  `eigh_largest_psd_approx` (dominant eigenspace, stopped on Ritz values).
* `Rng::weighted_indices`: many weighted draws in O((n + k) log n).
* `SGDRegressor` / `SGDClassifier`: `tol` and `n_iter_no_change` early stopping (scikit-learn
  defaults); `AffinityPropagation::convergence_iter` (default 15). Models saved before these fields
  existed load with them at 0, which turns early stopping off, as before.

### Changed (performance and quality found while benchmarking)
* `eigh` is Householder tridiagonalisation plus implicit QL instead of cyclic Jacobi (KernelPCA at
  1,000 rows: over 300 s → under 0.3 s). It rejects NaN/inf input and reports non-convergence.
* `qr` works on contiguous columns with SIMD and parallel reflectors (TruncatedSVD 68 s → 4.8 s).
* `AgglomerativeClustering` uses the nearest-neighbour chain on condensed distances: O(n²) time
  instead of O(n³), with a resource error above 30,000 rows.
* `SpectralClustering` and `KernelPCA` compute only the eigenpairs they need, with parallel affinity
  and kernel matrices.
* `NMF` uses HALS coordinate descent with scikit-learn's stopping rule (`max_iter` 200, `tol` 1e-4)
  instead of multiplicative updates.
* `AdaBoost*` base trees share one binned matrix and use histogram splits; the regressor's bootstrap
  no longer costs O(n²).
* k-means++ seeding (KMeans, GaussianMixture, …) is the greedy variant: best of 2 + ⌊ln k⌋
  candidates. GaussianMixture ARI on the benchmark blobs: 0.787 → 0.963.
* Parallel: SVM kernel rows, t-SNE affinities and gradient, FastICA, the GLM objective,
  `AffinityPropagation`, `RobustScaler`, `PowerTransformer`. `RobustScaler` and `KBinsDiscretizer`
  sort each column once. `Birch` keeps its centroids in one array. Random splits (`ExtraTrees*`)
  compute both sides' statistics in one pass.

### Added (boosting features and AutoML)
* **Native categorical splits** in `HistGradientBoosting*` (`categorical_features`): one bin per
  category and splits on category subsets ordered by gradient statistics, as in LightGBM and
  scikit-learn. Unseen categories follow the missing-value branch.
* **Constraints:** `monotonic_cst` (per-feature +1 / -1 / 0, with midpoint value bounds) and
  `interaction_cst` (feature groups).
* **Objectives:** `loss = "absolute_error"` and `"quantile"` (with `quantile`), with leaf values
  re-fitted to residual quantiles; `"poisson"`, `"gamma"` and `"tweedie"` (with `tweedie_power`)
  on a log link; and LambdaMART ranking through `fit_ranking` with `loss = "lambdarank"`.
* **Sparse input:** `fit_sparse`, `predict_sparse` and `predict_proba_sparse` take a
  `CsrMatrix`. Exclusive feature bundling packs features that are never non-zero together
  into shared columns; the fitted trees are ordinary per-feature trees.
* **Public-dataset benchmarks:** `scripts/fetch_datasets.py` (Higgs, Airline, Epsilon, Criteo),
  `bench_large.py --data <dir> [--categorical]`, `bench_sparse <dir>` and
  `scripts/bench_sparse_libs.py`. Results are in BENCHMARKS.md.
* **`quantized_grad`:** 8-bit stochastically rounded gradients and hessians, packed with the
  count into one integer per row.
* **Histogram backends:** the `HistBackend` trait and `fit_with_backend`, with a CPU reference
  backend and `dsml_gpu::GpuHistBackend` (wgpu). GPU trees match the CPU reference exactly. On
  a GTX 1650 against 12 CPU threads the GPU is not faster yet, because per-node transfers dominate.
* **AutoML:** `dsml_automl::tpe::TpeOptimizer` (Tree-structured Parzen Estimator), the
  BOHB-style `tpe_halving`, and `AutoML.optimizer = "tpe"`.

### Added (large datasets)
* **Histogram trees.** `DecisionTree*`, `RandomForest*` and `GradientBoosting*` take
  `tree_method` (`"auto"`, `"exact"`, `"hist"`) and `max_bins`; `"auto"` bins features into at
  most 255 quantile bins from 10,000 rows upwards. Bins are shared by every tree in an ensemble.
  Random splits (`ExtraTrees*`) and the absolute-error criterion keep the exact path.
* **`HistGradientBoosting*`** was rewritten: row-major bin histograms with the sibling
  subtraction trick, a persistent thread pool, parallel stable partitioning, O(n) score
  updates from leaf ranges, and a constant-hessian shortcut for squared error. New options are
  `subsample` (row bagging) and `goss` (gradient-based one-side sampling).
* **Out-of-core and distributed boosting.** `fit_stream` trains `HistGradientBoosting*` from
  re-openable `(X, y)` chunk iterators, for example CSV chunks or Parquet row groups, and keeps
  only 1 byte per cell. `fit_distributed` trains on row shards across workers: every worker
  grows identical trees, and per node the workers exchange one histogram through any
  all-reduce, such as `dsml_distributed::allreduce` or the authenticated TCP ring.
* **`LinearSVC`** with liblinear-style dual coordinate descent (with shrinking) and a primal
  Newton-CG solver for squared hinge loss (`dual = "auto"` picks the faster one).
  `linear::linear_svc` now returns it, and ONNX export supports it.
* **KMeans** `algorithm` (`"auto"`, `"lloyd"`, `"elkan"`, `"hamerly"`); the default uses
  Hamerly's bounds. k-means++ seeding, assignment and centre updates run in parallel.
* **`dsml_core::parallel::scoped_pool`**, a persistent scoped worker pool built from safe Rust.
  `par_map` now schedules dynamically.
* **GEMM:** a packed, cache-blocked 6×8 (f64) and 6×16 (f32) micro-kernel for AVX2 and NEON,
  with split-K for tall-skinny products, parallel `gram`, `matmul_serial` and
  `matrix::sgemm`. `Tensor` f32 matmul uses `sgemm`.
* **Fast readers.** `read_csv` parses at the byte level and borrows unquoted cells instead of
  allocating them; quote-free files are split at line boundaries and parsed on all cores, and
  type inference runs per column in parallel. Parquet columns are decoded in parallel.
* `#[state(default)]` lets new estimator fields load from older model artifacts.
* `scripts/bench_large.py`: 1M+ row benchmarks against scikit-learn, LightGBM and XGBoost
  (whichever are installed).

### Fixed
* `fit_sparse` returns a resource-limit error, instead of aborting the process, when the bundled bin
  columns cannot be allocated.
* `scripts/fetch_datasets.py` builds each dataset in a staging folder and checks its file sizes before
  using it. It checks free disk space, retries with exponential backoff, writes downloads to `.part`
  files, rejects truncated or short sources, and skips datasets that are already complete.
* `scripts/bench_large.py` warns, and records in its JSON output, when other processes are using the
  CPU during a timing. It checks `--data` files against `meta.json`, and shows the standard error of
  each accuracy.
* CI compiles the Python scripts.
* `fit_sparse` no longer runs out of memory with very many sparse features (for example 1M hashed
  Criteo columns). Feature bundling reuses the slot of a full bundle instead of giving every later
  feature its own column, and it leaves out features active in fewer rows than `min_samples_leaf`.
  Leaving them out is exact, because they cannot produce a valid split.

### Changed
* `HistGradientBoosting*` fits 1.6× faster at 1M rows and now trains faster than LightGBM and
  XGBoost on dense data. The gains come from:
  * `f32` partial histograms (merged in `f64`);
  * software prefetch for sparse leaves;
  * double-buffered row partitioning;
  * lock-free in-place gradient and score updates.
  Results stay deterministic and independent of the thread count.
* `scoped_pool` workers spin briefly before sleeping, and OS wake-ups go only to sleeping workers.
* `dsml_core::simd::prefetch`, a safe software-prefetch hint.
* `LogisticRegression` computes its loss and gradient over row blocks in parallel (5× faster
  at 1M rows). `LinearRegression` solves the normal equations with Cholesky when the data is tall
  and well conditioned, and falls back to QR otherwise (5× faster).
* `read_csv` parses numbers during the parallel chunk pass and reads large files with parallel
  positioned reads (2.5× faster). `DataFrame::to_matrix` fills row blocks in parallel.
* `HistGradientBoosting*` prediction walks a flattened forest with raw-value thresholds, so
  there is no binning step (1.3× faster, bit-identical). On wide data, histogram tasks span
  several row blocks per feature group and split search runs on the pool (200k × 200: 1.45×
  faster).
* KNN brute-force search pre-filters candidates against the current k-th distance and uses
  larger query chunks (1.8× faster, results unchanged).
* KNN brute-force search streams 2,048-row reference tiles per query chunk instead of
  materialising the whole distance matrix (~8× less memory).

### Added (enterprise readiness)
* **Serving:** the new `dsml-serve` crate and binary. It provides:
  * a governed model registry with stages, approvals with separation of duties, SHA-256 pinning,
    optional signature enforcement, rollback and an audit history;
  * a REST inference server with micro-batching, Prometheus metrics, health and readiness
    probes, bearer-token or pluggable (SSO) auth, request limits, live drift monitoring,
    weighted A/B splits, shadow deployments, hot reload and JSON access logs.
* **Signed model hub:** `dsml-serve hub keygen|publish|verify|pull`. The index is signed with
  Ed25519, and `pull` verifies the signature and file hash before installing.
* **Deployment:** a distroless non-root `Dockerfile`, Docker Compose with Prometheus, and a
  hardened Helm chart (HPA, PDB, NetworkPolicy, ServiceMonitor).
* **Governance:**
  * `dsml data-card` covers statistics, quality and a PII scan without copying values;
  * `dsml model-card` covers metrics, importance, fairness by group, limitations and risk;
  * `dsml explain` gives per-prediction Shapley attributions;
  * `dsml manifest` / `verify-manifest` record and check reproducibility.
* **Out-of-core training:** `dsml fit-stream` (CSV, or Parquet streamed one row group at a time),
  with sharding for distributed workers. Also added `ParquetRowGroups` and
  `write_parquet_grouped`.
* **SIEM export:** `dsml_security::siem` writes CEF, OCSF and RFC 5424 syslog over UDP or TCP.
* **Python:** the `dsml` package gives scikit-learn-compatible estimators
  (`from dsml import RandomForestClassifier`). They work with `Pipeline`, `GridSearchCV`,
  `cross_val_score`, `clone` and pickle, and accept string labels.
* **Java and Node.js bindings:** `bindings/dsml-java` (JNI, `ai.dataspoof.dsml.Model`) and
  `bindings/dsml-node` (N-API, sync and async predict). Neither has `unsafe` blocks.
* **GPU training:** `dsml_gpu::train::GpuMlp` trains a multi-layer perceptron with Adam. Every
  forward and backward matrix multiply runs on the GPU, with a CPU fallback.
* **Integrations** (an optional separate workspace in `integrations/`):
  * cloud storage (S3, Azure, GCS);
  * OIDC SSO with role mapping;
  * HashiCorp Vault (KV, Transit, AppRole and Kubernetes auth);
  * MLflow and Weights & Biases;
  * PostgreSQL, Snowflake and BigQuery;
  * a gRPC inference service;
  * Kafka streaming inference;
  * Airflow and Kubeflow pipeline templates.
* **Fuzzing:** harnesses for 27 parsers and decompressors (`fuzz/`, cargo-fuzz) and an in-tree
  mutation fuzzer, run nightly in CI.
* **Release pipeline:**
  * builds the `dsml-serve` image, with a Trivy scan;
  * produces SPDX SBOMs, Sigstore-signed checksums and SLSA build provenance;
  * runs a publish dry run;
  * has opt-in PyPI, GHCR and crates.io publishing.
* **Benchmark gate:** CI compares DSML/scikit-learn speed ratios against
  `benchmarks/baseline.json` and fails on regressions.
* **Docs:** an mdBook site (`docs/`) covering serving, scikit-learn migration, API stability
  and support, and compliance mapping (SOC 2, ISO 27001, EU AI Act, GDPR and HIPAA).

### Changed
* Faster k-nearest neighbours (GEMM distances with cached norms), an AVX2 4×8 matmul
  micro-kernel, parallel histogram-gradient-boosting prediction, and QR-based least squares.
* `SOURCE_DATE_EPOCH` makes model artifacts byte-reproducible.

### Security
* The nightly fuzzer found an integer overflow in the Parquet footer's Thrift field-id
  decoding; malformed footers now return an error instead of panicking.
* Fuzzing found two crashes, both now fixed with regression tests:
  * the Arrow IPC reader could be made to allocate unbounded memory from a forged field length;
  * the Parquet reader overflowed on negative or huge header counts.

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
