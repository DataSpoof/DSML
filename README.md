<p align="center">
  <img src="docs/assets/logo.png" alt="DSML: Rust-native, secure machine learning" width="640">
</p>

# DSML — Rust Based Machine Learning

**A Rust-native, security-first machine-learning library that replaces scikit-learn and extends it to every major AI domain.**

* **Language and dependencies**: written in Rust with **zero third-party crates** in the main workspace, and `unsafe` is denied workspace-wide.
* **Scope**: 24 crates in five layers:
  * classical ML;
  * deep learning with autograd;
  * the domains: NLP, LLMs, vision, audio, generative models, reinforcement learning, time series, graphs,
    probabilistic programming and multimodal learning;
  * the systems side: distributed training, AutoML and model optimisation.
* **Python integration**: a CLI and a Python package let **MLPilot** switch between the DSML and scikit-learn engines with one line of `mlpilot.yaml`.

> **Status: v0.1, pre-release.** Everything described here exists and is tested. Read
> [ROADMAP.md](ROADMAP.md) for what is **not** built yet, such as shipped pretrained weights, MPI/NCCL,
> device-resident GPU tensors and HDF5/ORC writers. Measured performance is in [BENCHMARKS.md](BENCHMARKS.md).

## Benefits

* **Safe model files.** Loading a scikit-learn pickle can run arbitrary code. DSML model files hold
  only numbers and JSON, are validated on load and can be signed (Ed25519 or HMAC), so a tampered
  file is rejected. PyTorch checkpoints load without ever running pickle code.
* **Memory-safe and dependency-free.** Safe Rust with two reviewed `unsafe` blocks, and no
  third-party crates in the core, so there is no supply chain to attack.
* **Fast predictions.** One prediction takes microseconds instead of milliseconds, which suits
  real-time services. The speed holds when DSML is called from Python.
* **One library for every domain.** Classical ML, deep learning, NLP, LLMs, vision, audio, RL, time series, graphs,
  probabilistic models, AutoML and distributed training share one API, instead of scikit-learn plus
  PyTorch plus transformers plus several more.
* **Security built in.** It includes:
  * access control, rate limiting and tamper-evident audit logs;
  * differential privacy and PII redaction;
  * encrypted distributed training and SBOM generation.
* **Works with existing tools.** It reads and writes ONNX, GGUF, safetensors, PyTorch checkpoints, Hugging Face
  tokenizers, Parquet, Arrow and HDF5, and is tested against the reference Python libraries.
* **Easy to deploy.** Models ship as one native binary with no Python runtime, on Windows, Linux and macOS.
* **Drop-in for MLPilot.** One line in `mlpilot.yaml` switches between DSML and scikit-learn.

## Speed compared with scikit-learn

The same data, the same hyper-parameters and the same machine were used for both libraries:
* Data: 10,000 training rows, 2,000 test rows and 20 features; SVC uses 2,000 training rows.
* Machine: Intel Core i7-10750H, 6 cores.
* Versions: scikit-learn 1.10.0 and DSML 0.1.

Both libraries use all cores. Each figure is the median of several runs, and run-to-run noise is about ±30%, so
treat ratios under 1.5× as a tie. Accuracy is the same in both libraries, which shows the models are
equivalent. Reproduce with `python scripts/bench_vs_sklearn.py`. Full numbers are in
[BENCHMARKS.md](BENCHMARKS.md).

| Model | Training | Predict 1 row | Predict 2,000 rows | Accuracy or R² (DSML / sklearn) |
|---|---|---|---|---|
| LogisticRegression | 1.6× slower | **351× faster** | 1.3× faster | 0.844 / 0.844 |
| GaussianNB | 1.9× faster | **363× faster** | about equal | 0.839 / 0.839 |
| KNeighborsClassifier | 1.9× faster | **12× faster** | 2.0× slower | 0.802 / 0.802 |
| DecisionTreeClassifier | 1.3× faster | **over 1,000× faster** | **8.3× faster** | 0.768 / 0.763 |
| RandomForestClassifier | 1.3× faster | **563× faster** | **8.6× faster** | 0.843 / 0.840 |
| GradientBoostingClassifier | 1.1× faster | **172× faster** | about equal | 0.843 / 0.843 |
| HistGradientBoostingClassifier | about equal | **562× faster** | 1.3× faster | 0.839 / 0.841 |
| SVC (RBF) | 1.2× slower | **9× faster** | **4.4× faster** | 0.834 / 0.834 |
| LinearRegression | 1.3× slower | **426× faster** | **3.7× faster** | 1.000 / 1.000 |
| Ridge | 1.3× slower | **420× faster** | 1.8× faster | 1.000 / 1.000 |
| RandomForestRegressor | 1.1× faster | **657× faster** | **2.0× faster** | 0.848 / 0.846 |
| KMeans (k=8) | 3.1× slower* | – | – | – |
| PCA (10 components) | 1.8× slower | – | – | – |
| StandardScaler | 2.4× faster | – | – | – |
| 512×512 matrix multiply | 2.0× slower | – | – | – |

\* Measured while the machine was compiling; the previous quiet run gave 1.7× slower.

**What this means:**

* **Faster: predicting one row at a time.** This is DSML's clear win. A prediction takes 0.1–25 µs in DSML and
  120–9,700 µs in scikit-learn, where most of the time goes on Python-level input checks.
  Called from Python through DSML's bindings, a single prediction still takes only 1–16 µs.
* **Faster: tree models, SVMs and linear models.** These predict 2–9× faster on batches. Tree
  ensembles also train 1.1–1.3× faster.
* **Slower: some algorithms.**
  * k-nearest neighbours now trains faster and predicts single rows 12× faster, but predicts large
    batches 2× slower: distances use a blocked GEMM, but there is no ball tree above 16 features.
  * At 10,000 rows, K-means, PCA and small matrix multiplies are slower than NumPy's BLAS. At 1M rows,
    K-means is 1.7× faster and PCA is a tie (see below).
  * Small linear-model training (a few milliseconds) is 1.3–1.6× slower; at that size it is a tie in practice.

### At 1 million rows

1,000,000 training rows × 20 features, with the same data and settings for both libraries. Full table, peak memory and
method are in [BENCHMARKS.md](BENCHMARKS.md#large-datasets).

| Model | DSML fit | scikit-learn fit | DSML is |
|---|---|---|---|
| DecisionTreeClassifier | 8.7 s | 45.4 s | **5.2× faster** |
| RandomForestClassifier | 25.7 s | 70.8 s | **2.8× faster** |
| RandomForestRegressor | 22.4 s | 96.5 s | **4.3× faster** |
| HistGradientBoostingClassifier | 4.2 s | 7.7 s | **1.8× faster** (and faster than LightGBM / XGBoost) |
| LogisticRegression | 0.24 s | 0.40 s | **1.7× faster** |
| LinearRegression | 0.12 s | 0.54 s | **4.5× faster** |
| LinearSVC | 0.29 s | 1.71 s | **5.9× faster** |
| KMeans / MiniBatchKMeans | 1.8 s / 0.27 s | 3.1 s / 4.2 s | **1.7× / 15× faster** |

Accuracy matches scikit-learn to the third decimal, and DSML uses less peak memory in nearly every job.
Against the specialised boosting libraries, DSML's histogram gradient boosting trains 1.2–1.4× faster than
LightGBM and XGBoost on this data (4.2 s vs 5.1–5.5 s for the classifier in the latest run; 7.9 s vs 11.0–15.4 s
at 200 features), with the same accuracy and the
least memory.
For data larger than RAM, `HistGradientBoosting*::fit_stream` trains from CSV or Parquet chunks. For
multiple machines, `fit_distributed` shards rows and all-reduces one histogram per tree node.

## Why DSML

| | scikit-learn + pickle | DSML |
|---|---|---|
| Model files | pickle/joblib can **execute code on load** | DSMF: typed tensors and JSON only, validated on load, optional Ed25519 or HMAC signature. PyTorch checkpoints load through an allow-listed unpickler that never runs code |
| Memory safety | C/C++/Cython extensions | Safe Rust; two audited `unsafe` sites (AVX2 kernels, tracking allocator) |
| Supply chain | Large transitive dependency tree | No third-party crates in the core workspace |
| Untrusted input | Varies by parser | Every parser has size limits and returns `Err`, never panics |
| Scope | Classical ML | Classical ML plus deep learning, NLP, LLMs, vision, audio, RL, time series, graphs and probabilistic models |
| Interop | ONNX via skl2onnx | ONNX export and import, GGUF, safetensors, PyTorch checkpoints, HF `tokenizer.json`, GPT-2 weights, Parquet, Arrow, ORC, HDF5, PNG, JPEG, FLAC, MP3, Ogg Vorbis; each is checked against the reference Python library |

## Quick start (Rust)

```toml
[dependencies]
dsml = { path = "crates/dsml" }   # not yet published to crates.io
```

```rust
use dsml::learn::ensemble::RandomForestClassifier;
use dsml::learn::preprocessing::StandardScaler;
use dsml::prelude::*;

fn main() -> Result<()> {
    let (x, y) = dsml::data::datasets::make_classification(1000, 10, 6, 3, 1.2, 42);
    let split = train_test_split(&x, &y, 0.25, true, Some(0))?;

    let mut pipe = Pipeline::new(Box::new(RandomForestClassifier::default()))
        .step("scale", Box::new(StandardScaler::new()));
    pipe.set_params(&params! { "model__n_estimators" => 100usize })?;
    let cv = cross_val_score(&pipe, &split.x_train, &split.y_train, 5, "accuracy")?;

    pipe.fit(&split.x_train, &split.y_train)?;
    println!("held-out accuracy: {:.3}", pipe.score(&split.x_test, &split.y_test)?);
    Ok(())
}
```

You can also create a model by name, the way MLPilot does:

```rust
let mut model = dsml::make_estimator("GradientBoostingClassifier", &dsml::core::Params::new())?;
```

To list every registered estimator, run `cargo run -p dsml --bin dsml -- models`.

### Examples

```bash
cargo run --release -p dsml --example quickstart    # pipeline, CV, signed artifact
cargo run --release -p dsml --example automl        # Bayesian-optimised model search
cargo run --release -p dsml --example tiny_gpt      # train a tiny GPT, guardrails
cargo run --release -p dsml --example domains_tour  # one call into every AI domain
cargo run --release -p dsml --example bench         # micro-benchmarks
```

## Command-line interface

`dsml` prints JSON, which makes it easy to call from any language.

```bash
cargo build --release -p dsml --bin dsml
dsml info
dsml models
dsml validate-config --config mlpilot.yaml
dsml train --config mlpilot.yaml
dsml fit --model RandomForestClassifier --params '{"n_estimators":200}' \
         --train train.csv --target churned --out model.dsmf [--sign]
dsml predict --artifact model.dsmf --data new.csv [--proba] [--verify]
dsml export-onnx --artifact model.dsmf --out model.onnx [--verify]
dsml keygen --out publisher.seed          # Ed25519
dsml sbom --lock Cargo.lock --format spdx
dsml gym-serve --port 5000 [--token-env DSML_GYM_TOKEN]   # Gym-compatible env server
```

`--sign` and `--verify` take the key from the environment: `DSML_ED25519_SEED_FILE` (Ed25519 seed,
signs and verifies), `DSML_ED25519_PUBLIC` (verify only) or `DSML_SIGNING_KEY` (shared HMAC key,
at least 32 bytes).

Multi-process all-reduce runs with `dsml-ring-worker` (one process per rank, key in `DSML_RING_KEY`);
see `dsml_distributed::net`.

## MLPilot integration (Python)

```yaml
# mlpilot.yaml: switch engines by changing one line
project: churn-demo
backend: dsml            # or: sklearn
task: classification
data: { path: train.csv, target: churned }
model:
  name: RandomForestClassifier
  params: { n_estimators: 100, max_depth: 8 }
evaluation: { cv_folds: 5, scoring: accuracy }
output: { model_path: artifacts/model.dsmf, sign: false }
```

```bash
PYTHONPATH=python python -m dsml_mlpilot examples/mlpilot-churn/mlpilot.yaml
```

```python
from dsml_mlpilot import get_backend
model = get_backend("dsml", "GradientBoostingClassifier", {"n_estimators": 200})
print(model.evaluate(X, y, folds=5))  # per-fold CV scores; same MLBackend API for "sklearn"
model.fit(X_train, y_train)
preds = model.predict(X_test)
```

`RustBackend` uses the in-process `dsml_native` extension when it is installed (see
`bindings/dsml-python`, built with `maturin`). Otherwise it falls back to the `dsml` CLI. `SklearnBackend` saves
models only through `skops`, never through pickle.

## scikit-learn-compatible Python API

```python
from dsml import RandomForestClassifier, LogisticRegression   # any DSML estimator
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

clf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_train, y_train)
clf.predict(X_test); clf.predict_proba(X_test); clf.score(X_test, y_test)
cross_val_score(make_pipeline(StandardScaler(), LogisticRegression()), X, y, cv=5)
clf.save("model.dsmf", key=signing_key)        # signed, code-free model file (no pickle)
```

See [docs/migrating-from-sklearn.md](docs/migrating-from-sklearn.md). Java (`bindings/dsml-java`,
JNI) and Node.js (`bindings/dsml-node`, N-API) bindings expose the same models.

## Enterprise features

| Area | What you get |
|---|---|
| **Serving** | `dsml-serve`: a REST inference server with micro-batching, Prometheus `/metrics`, health and readiness probes, request limits, A/B splits, shadow deployments, hot reload, live drift monitoring and JSON access logs. gRPC (`dsml-grpc`) and Kafka (`dsml-kafka`) are available as integrations. |
| **Governance** | A model registry with stages, required approvals with separation of duties, SHA-256 pinning, signature enforcement, rollback and an audit history. Also data cards (with a PII scan), model cards (with fairness by group), per-prediction explanations and reproducibility manifests. |
| **Supply chain** | No third-party crates in the core. Ed25519-signed models and a signed model hub. Releases come with SBOMs, Sigstore signatures and SLSA provenance. 27 parsers are fuzzed nightly. |
| **Deployment** | A distroless non-root container, Docker Compose with Prometheus, and a hardened Helm chart (HPA, PDB, NetworkPolicy, ServiceMonitor). |
| **Security integrations** | OIDC SSO with role mapping, HashiCorp Vault (KV and Transit), and SIEM export (CEF, OCSF, syslog). |
| **Data and MLOps** | S3, Azure and GCS storage; PostgreSQL, Snowflake and BigQuery; MLflow and W&B tracking; Airflow and Kubeflow templates; out-of-core training (`dsml fit-stream`). |
| **Scale** | Streaming training over Parquet row groups, sharding, encrypted ring all-reduce, and GPU training (`dsml_gpu::train`). |

```bash
dsml-serve registry register --root registry --name churn --artifact model.dsmf --by alice --reference ref.csv
dsml-serve registry approve  --root registry --name churn --version 1 --by bob
dsml-serve registry promote  --root registry --name churn --version 1 --stage production --by bob
dsml-serve serve --root registry --model churn --port 8080 --token-env DSML_TOKEN
helm install churn deploy/helm/dsml-serve --set registry.existingClaim=dsml-registry
```

Read [docs/serving.md](docs/serving.md), [integrations/README.md](integrations/README.md),
[docs/stability.md](docs/stability.md) and [docs/compliance.md](docs/compliance.md).

## Example notebooks

[`notebooks/`](notebooks/README.md) holds 19 Jupyter notebooks, from a first tour to classical ML,
deep learning, NLP, LLMs, vision, audio, generative models, reinforcement learning, time series,
graphs, probabilistic methods, multimodal models, distributed training, AutoML, interop and
security, and the optional GPU backend. Rust code runs in `%%rust` cells (`%load_ext dsml_nb`);
results come back to Python for plotting.

## Architecture

```
Layer 5  Systems        dsml · dsml-automl · dsml-distributed · dsml-optimization
Layer 4  AI domains     deep · nlp · llm · vision · audio · generative · rl
                        timeseries · graph · probabilistic · multimodal
Layer 3  Learning       dsml-learn (scikit-learn API) · dsml-tensor (autograd)
Layer 2  Data & eval    dsml-data · dsml-evaluation
Layer 1  Foundation     core · numerical · security · serialization · observability
```

See [docs/architecture.md](docs/architecture.md) for what each crate contains.

## Building and testing

```bash
cargo build --workspace            # works offline: no third-party crates
cargo test --workspace --release   # release mode keeps the RL/deep tests fast
python -m unittest discover -s python/tests
```

Cross-library checks (pyarrow, Pillow, soundfile, onnxruntime, gguf, tokenizers, torch,
transformers) run in the CI `interop` job; see `scripts/interop.py` for running them locally.

The minimum supported Rust version is 1.75.

## Project documents

| Document | Contents |
|---|---|
| [SECURITY.md](SECURITY.md) | Threat model, controls and how to report vulnerabilities |
| [ROADMAP.md](ROADMAP.md) | What is implemented and what is **not** yet |
| [BENCHMARKS.md](BENCHMARKS.md) | Measured timings and the machine they were measured on |
| [TASKS.md](TASKS.md) | Work breakdown and status |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Ground rules and workflow |
| [CHANGELOG.md](CHANGELOG.md) | Release notes |
| [RELEASING.md](RELEASING.md) | How release artifacts are built, signed and (optionally) published |
| [docs/serving.md](docs/serving.md) | Registry, serving, deployment, model hub and audit evidence |
| [docs/migrating-from-sklearn.md](docs/migrating-from-sklearn.md) | Moving scikit-learn code and models to DSML |
| [docs/stability.md](docs/stability.md) | API stability, deprecation and support windows |
| [docs/compliance.md](docs/compliance.md) | SOC 2, ISO 27001, EU AI Act, GDPR and HIPAA control mapping |

## License

Licensed under the [MIT License](LICENSE).
