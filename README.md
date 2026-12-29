<p align="center">
  <img src="docs/assets/logo.png" alt="DSML: Rust-native, secure machine learning" width="640">
</p>

<h3 align="center">A Rust-native, security-first machine-learning library:<br>scikit-learn's workflow, extended to every major AI domain</h3>

<p align="center">
  <a href="https://github.com/DataSpoof/DSML/actions/workflows/ci.yml"><img src="https://github.com/DataSpoof/DSML/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="https://github.com/DataSpoof/DSML/actions/workflows/fuzz.yml"><img src="https://github.com/DataSpoof/DSML/actions/workflows/fuzz.yml/badge.svg?branch=main" alt="Nightly fuzzing status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-f97316" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/version-0.1_pre--release-64748b" alt="Version 0.1, pre-release">
  <img src="https://img.shields.io/badge/core_dependencies-0-16a34a" alt="Zero third-party dependencies in the core">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-1.75+-1e293b?logo=rust&logoColor=white" alt="Rust 1.75 or newer">
  <img src="https://img.shields.io/badge/Python-3.9+-1e293b?logo=python&logoColor=white" alt="Python 3.9 or newer">
  <img src="https://img.shields.io/badge/Node.js-bindings-1e293b?logo=nodedotjs&logoColor=white" alt="Node.js bindings">
  <img src="https://img.shields.io/badge/Java-bindings-1e293b?logo=openjdk&logoColor=white" alt="Java bindings">
  <img src="https://img.shields.io/badge/ONNX-import_and_export-1e293b?logo=onnx&logoColor=white" alt="ONNX import and export">
  <img src="https://img.shields.io/badge/Docker-distroless-1e293b?logo=docker&logoColor=white" alt="Distroless Docker image">
  <img src="https://img.shields.io/badge/Kubernetes-Helm_chart-1e293b?logo=kubernetes&logoColor=white" alt="Helm chart for Kubernetes">
</p>

<p align="center">
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-whats-inside">What's inside</a> ·
  <a href="#-performance">Performance</a> ·
  <a href="#-python">Python</a> ·
  <a href="#-serving-and-enterprise">Serving</a> ·
  <a href="#-documentation">Documentation</a> ·
  <a href="ROADMAP.md">Roadmap</a>
</p>

---

DSML (DataSpoof Machine Learning) puts classical ML, deep learning, NLP, LLMs, vision, audio, reinforcement
learning, time series, graphs and probabilistic models behind one API. It is written in Rust with **no
third-party crates** in its core, and its model files **cannot run code when you load them**. Use it from Rust,
Python, Node.js, Java or the command line.

> [!NOTE]
> **Status: v0.1, pre-release.** Everything described here exists and is tested, but the packages are not yet on
> crates.io or PyPI, so you build from source. [ROADMAP.md](ROADMAP.md) lists what is **not** built yet, such as
> shipped pretrained weights, MPI/NCCL, general autograd on the GPU and HDF5/ORC writers.

<details>
<summary><b>Table of contents</b></summary>

- [Why DSML](#-why-dsml)
- [Quick start](#-quick-start)
- [What's inside](#-whats-inside)
- [A tour in code](#-a-tour-in-code)
- [Performance](#-performance)
- [Python](#-python)
- [Command line](#-command-line)
- [Serving and enterprise](#-serving-and-enterprise)
- [Security](#-security)
- [Architecture](#-architecture)
- [Build and test](#-build-and-test)
- [Documentation](#-documentation)
- [Contributing, citing and license](#-contributing-citing-and-license)

</details>

## ✨ Why DSML

- **Safe model files.** Loading a scikit-learn pickle can run arbitrary code. DSML files hold only typed numbers
  and JSON, are validated on load, and can be signed so that a tampered file is rejected.
- **Fast predictions.** A single prediction takes microseconds instead of milliseconds, including when called
  from Python.
- **Strong at scale.** On public datasets of 2 to 10 million rows, its gradient boosting trained faster than
  LightGBM, XGBoost and scikit-learn.
- **One library for every domain.** The same `fit` / `predict` / `score` style covers 15 areas of AI.
- **Easy to ship.** Models deploy as one native binary on Windows, Linux and macOS, with no Python runtime.

| | scikit-learn + pickle | DSML |
|---|---|---|
| **Model files** | Can execute code on load | Typed tensors and JSON only, with optional Ed25519 or HMAC signature |
| **Memory safety** | C, C++ and Cython extensions | Safe Rust; `unsafe` is confined to two audited files |
| **Supply chain** | NumPy, SciPy, joblib and others | No third-party crates in the core workspace |
| **Untrusted input** | Varies by parser | Size limits on every parser; 27 fuzz targets run nightly |
| **Scope** | Classical ML | Classical ML plus deep learning, NLP, LLMs, vision, audio, RL, time series, graphs and more |

## 🚀 Quick start

### 1. Add DSML to a Rust project

You need Rust 1.75 or newer.

```toml
[dependencies]
dsml = { git = "https://github.com/DataSpoof/DSML" }
```

### 2. Train a model

```rust
use dsml::learn::ensemble::RandomForestClassifier;
use dsml::learn::preprocessing::StandardScaler;
use dsml::prelude::*;

fn main() -> Result<()> {
    let (x, y) = dsml::data::datasets::make_classification(1000, 10, 6, 3, 1.2, 42);
    let split = train_test_split(&x, &y, 0.25, true, Some(0))?;

    // scaler -> model; hyper-parameters are addressed as step__param
    let mut pipe = Pipeline::new(Box::new(RandomForestClassifier::default()))
        .step("scale", Box::new(StandardScaler::new()));
    pipe.set_params(&params! { "model__n_estimators" => 100usize })?;

    let cv = cross_val_score(&pipe, &split.x_train, &split.y_train, 5, "accuracy")?;
    println!("cross-validation: {cv:.3?}");

    pipe.fit(&split.x_train, &split.y_train)?;
    println!("held-out accuracy: {:.3}", pipe.score(&split.x_test, &split.y_test)?);
    Ok(())
}
```

```text
cross-validation: [0.847, 0.840, 0.813, 0.860, 0.893]
held-out accuracy: 0.852
```

### 3. Try the examples

```bash
git clone https://github.com/DataSpoof/DSML && cd DSML
cargo run --release -p dsml --example quickstart    # pipeline, cross-validation, signed model file
cargo run --release -p dsml --example automl        # Bayesian-optimised model search
cargo run --release -p dsml --example tiny_gpt      # train a tiny GPT, retrieval, guardrails
cargo run --release -p dsml --example domains_tour  # one call into each AI domain
```

Prefer notebooks?

- 📓 [**Learn one algorithm at a time**](examples/notebooks/README.md): 245 notebooks, one per algorithm, each on real data and with plain explanations. You can read them on GitHub, results included.
- [`notebooks/`](notebooks/README.md): 19 tours by topic, from a first look to GPU training.

## 🧩 What's inside

| Area | Crate | Highlights |
|---|---|---|
| **Classical ML** | `dsml-learn` | 47 registered estimators, transformers, pipelines, clustering, decomposition, feature selection, CV and search |
| **Gradient boosting** | `dsml-learn` | Histogram trees with native categories, monotonic and interaction constraints, ranking, sparse input, out-of-core and distributed training |
| **Deep learning** | `dsml-deep`, `dsml-tensor` | Autograd tensors, Conv2d, LSTM, GRU, attention, Transformer blocks, optimisers and schedules |
| **LLMs** | `dsml-llm` | GPT training, KV-cache generation, LoRA, GPTQ and AWQ quantisation, RAG, guardrails |
| **NLP** | `dsml-nlp` | BPE and WordPiece, Word2Vec, BM25, LDA, tagging, sentiment, text classification |
| **Vision** | `dsml-vision` | Filters, HOG, PNG and JPEG codecs, CNN, U-Net, YOLO-style and DETR-style detectors |
| **Audio** | `dsml-audio` | WAV, FLAC, MP3 and Ogg Vorbis decoding, mel spectrograms, MFCC, CTC speech recognition |
| **Generative** | `dsml-generative` | VAE, GAN, DDPM diffusion, n-gram language model |
| **Reinforcement learning** | `dsml-rl` | DQN, PPO, A2C, SAC, REINFORCE, bandits, model-based RL, built-in environments |
| **Time series** | `dsml-timeseries` | ARIMA and auto-ARIMA, Holt-Winters, decomposition, ADF, ACF, PACF, anomaly detection |
| **Graphs** | `dsml-graph` | PageRank, shortest paths, centrality, Louvain, GCN |
| **Probabilistic** | `dsml-probabilistic` | Gaussian processes, HMM, Kalman filter, conformal prediction, A/B testing |
| **Multimodal** | `dsml-multimodal` | CLIP-style dual encoder |
| **AutoML** | `dsml-automl` | GP and TPE optimisation, Hyperband, model search with a leaderboard |
| **Scale and size** | `dsml-distributed`, `dsml-optimization` | Ring all-reduce, federated averaging, INT8 and INT4 quantisation, pruning, distillation |

[ALGORITHMS.md](ALGORITHMS.md) lists every algorithm next to its scikit-learn, LightGBM, XGBoost and specialist
equivalents.

<details>
<summary><b>File formats DSML reads and writes</b></summary>

| Kind | Read and write | Read only |
|---|---|---|
| **Models** | DSMF (native), ONNX, safetensors, GPT-2 weights, GGUF | PyTorch checkpoints (never runs pickle code), Hugging Face `tokenizer.json` |
| **Data** | CSV, JSONL, Parquet, Arrow IPC, `.npy` | ORC, HDF5 |
| **Media** | PNG, JPEG, WAV, FLAC | MP3, Ogg Vorbis |

Formats are cross-checked in CI against reference libraries, including pyarrow, Pillow, onnxruntime, gguf,
tokenizers and PyTorch.

</details>

## 💡 A tour in code

Create any estimator by name, here a small neural network:

```rust
let (x, y) = dsml::data::datasets::make_moons(600, 0.25, 7);
let mut model = dsml::make_estimator("MLPClassifier", &params! { "hidden_layer_sizes" => "32,32" })?;
model.fit(&x, &y)?;
println!("accuracy: {:.3}", model.score(&x, &y)?);
```

<details>
<summary><b>Time series: forecast with ARIMA</b></summary>

```rust
use dsml::timeseries::arima::Arima;

let sales: Vec<f64> = (0..120).map(|t| 10.0 + 0.3 * t as f64 + (t as f64 * 0.5).sin()).collect();
let model = Arima::fit(&sales, 1, 1, 0)?;
println!("next 3: {:.2?}", model.forecast(3));
```

</details>

<details>
<summary><b>NLP: search documents with BM25</b></summary>

```rust
use dsml::nlp::retrieval::Bm25;

let docs = ["rust is a memory safe language", "python is popular for data science", "safe machine learning in rust"];
let index = Bm25::new(&docs.map(String::from));
println!("best match: {:?}", index.search("safe rust ml", 1));   // (document index, score)
```

</details>

<details>
<summary><b>Graphs: communities and PageRank</b></summary>

```rust
use dsml::graph::{algo::pagerank, community::louvain, Graph};

let edges = [(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0), (3, 4, 1.0), (4, 5, 1.0), (3, 5, 1.0), (2, 3, 1.0)];
let g = Graph::from_edges(6, false, &edges)?;
println!("communities: {:?}", louvain(&g, 0));                  // [0, 0, 0, 1, 1, 1]
println!("pagerank: {:.3?}", pagerank(&g, 0.85, 1e-10, 100));
```

</details>

<details>
<summary><b>Security: save a signed model and verify it on load</b></summary>

```rust
use dsml::security::Signer;

let signer = Signer::new("team-key", b"use-a-random-key-of-32-bytes-or-more")?;
model.save_signed(&path, &signer)?;                              // model: RandomForestClassifier
let restored = RandomForestClassifier::load_verified(&path, &signer)?;   // error if tampered with
```

</details>

## 📊 Performance

All figures come from one laptop (Intel Core i7-10750H, 6 cores, 16 GB RAM), with the same data and matching
settings for both sides. Treat ratios under 1.5× as a tie. [BENCHMARKS.md](BENCHMARKS.md) has the method, scores,
memory use and caveats.

| Compared with | Comparisons | Faster | About equal | Slower |
|---|---|---|---|---|
| Classical ML and data loading (mostly scikit-learn) | 87 | **74** | 9 | 4 |
| Other domains (PyTorch, statsmodels, networkx, SciPy and others) | 99 | **68** | 28 | 3 |

### Gradient boosting on public datasets

Training time in seconds for 100 trees with 31 leaves:

| Dataset | Rows × features | DSML | LightGBM | XGBoost | scikit-learn |
|---|---|---|---|---|---|
| Higgs | 10.5M × 28 | **57.8** | 95.6 | 69.6 | 98.8 |
| Airline (native categories) | 10M × 8 | **27.5** | 43.4 | – | 51.7 |
| Criteo (sparse) | 2M × ~1M | **112.8** | 904.3 | 217.7 | – |
| Epsilon | 100k × 2,000 | **59.0** | 70.0 | 116.3 | 77.7 |

Accuracy is the same or better on Higgs and Criteo, and level on Airline. On Epsilon, DSML is fastest but has the
lowest accuracy (0.828 against 0.832 for scikit-learn).

### Classical models against scikit-learn

| Model | Training, 1M rows × 20 | Predicting one row (10k-row model) |
|---|---|---|
| DecisionTreeClassifier | **5.2× faster** | **over 1,000× faster** |
| RandomForestClassifier | **2.8× faster** | **563× faster** |
| HistGradientBoostingClassifier | **1.8× faster** | **562× faster** |
| LogisticRegression | **1.7× faster** | **351× faster** |
| LinearRegression | **4.5× faster** | **426× faster** |
| KMeans / MiniBatchKMeans | **1.7× / 15× faster** | – |

Single-row gains are largest because scikit-learn spends most of each call on Python-level input checks.

### Other domains

| Domain | Compared with | Result |
|---|---|---|
| Time series | statsmodels | 🟢 Up to 129× faster; seasonal decomposition is level |
| Reinforcement learning | Stable-Baselines3 | 🟢 8–51× faster |
| Graph algorithms | networkx | 🟢 2.4–33× faster |
| Image filters and features | scikit-image | 🟢 2.9–36× faster |
| Tokenizers | Hugging Face | 🟡 About equal |
| Image and audio codecs | Pillow, soundfile | 🟡 About equal; decoding JPEG and reading WAV are faster |
| Neural-network training | PyTorch (CPU) | 🟢 Level or faster on seven small networks |
| Dense linear algebra | NumPy (LAPACK) | 🟢 Level, or up to 2.7× faster |

**When to use something else:** for large neural networks, use PyTorch: its attention kernel is still about twice as
fast, and it trains any model on a GPU, while DSML trains only multi-layer perceptrons there. Reading CSV files is
faster with pyarrow.

## 🐍 Python

### scikit-learn-compatible estimators

Build the native extension from a clone of this repository:

```bash
pip install maturin numpy
cd bindings/dsml-python && maturin build --release --out dist && pip install dist/*.whl && cd ../..
pip install ./python
```

```python
from dsml import RandomForestClassifier, LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

clf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_train, y_train)
clf.score(X_test, y_test)
cross_val_score(make_pipeline(StandardScaler(), LogisticRegression()), X, y, cv=5)

clf.save("model.dsmf", key=signing_key)   # signed, code-free model file
```

DSML estimators work inside scikit-learn pipelines and searches. The
[migration guide](docs/migrating-from-sklearn.md) covers what stays the same and what differs.

### MLPilot

Switch engines by changing one line of `mlpilot.yaml`:

```yaml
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
cargo build --release -p dsml --bin dsml      # used when the native extension is not installed
PYTHONPATH=python python -m dsml_mlpilot examples/mlpilot-churn/mlpilot.yaml
```

### Other languages

| Language | Location | Technology |
|---|---|---|
| Python | [`bindings/dsml-python`](bindings/dsml-python) | pyo3 |
| Node.js | [`bindings/dsml-node`](bindings/dsml-node) | N-API, with TypeScript types |
| Java | [`bindings/dsml-java`](bindings/dsml-java) | JNI |

## 💻 Command line

The `dsml` tool prints JSON, so any language can call it.

```bash
cargo build --release -p dsml --bin dsml      # binary: target/release/dsml

dsml keygen --out publisher.seed              # Ed25519 signing key; keep it secret
export DSML_ED25519_SEED_FILE=publisher.seed

dsml fit --model RandomForestClassifier --params '{"n_estimators":200}' \
         --train train.csv --target churned --out model.dsmf --sign
dsml predict --artifact model.dsmf --data new.csv --verify
dsml export-onnx --artifact model.dsmf --out model.onnx --verify
```

<details>
<summary><b>All commands and signing keys</b></summary>

| Command | Purpose |
|---|---|
| `info`, `models` | Library details; every registered estimator |
| `fit`, `predict`, `fit-predict` | Train and predict from CSV |
| `fit-stream` | Train on data larger than memory |
| `train`, `validate-config` | Run or check an `mlpilot.yaml` |
| `export-onnx` | Convert a model to ONNX |
| `explain` | Attribute one prediction to its features |
| `data-card`, `model-card` | Generate documentation, including a PII scan and fairness by group |
| `manifest`, `verify-manifest` | Record and check reproducibility |
| `keygen`, `sbom` | Create a signing key; write an SBOM |
| `gym-serve` | Serve environments over a Gym-compatible API |

`--sign` and `--verify` read the key from the environment:

| Variable | Use |
|---|---|
| `DSML_ED25519_SEED_FILE` | Ed25519 seed file; signs and verifies |
| `DSML_ED25519_PUBLIC` | Ed25519 public key; verifies only |
| `DSML_SIGNING_KEY` | Shared HMAC key of at least 32 bytes |

</details>

## 🏢 Serving and enterprise

`dsml-serve` is a model registry and REST inference server in one binary. The person who registers a version
cannot approve it.

```bash
cargo build --release -p dsml-serve           # binary: target/release/dsml-serve

dsml-serve registry init     --root registry
dsml-serve registry register --root registry --name churn --artifact model.dsmf --by alice
dsml-serve registry approve  --root registry --name churn --version 1 --by bob
dsml-serve registry promote  --root registry --name churn --version 1 --stage production --by bob

export DSML_TOKEN=$(openssl rand -hex 24)
dsml-serve serve --root registry --model churn --port 8080 --token-env DSML_TOKEN
```

```bash
curl -X POST localhost:8080/v1/models/churn/predict \
     -H "Authorization: Bearer $DSML_TOKEN" \
     -d '{"instances": [[42.0, 130.5]], "proba": true}'
# {"model":"churn","predictions":[1],"proba":[[0.06,0.94]],"version":1}
```

| Area | What you get |
|---|---|
| **Serving** | Micro-batching, Prometheus metrics, health probes, A/B splits, shadow deployments, hot reload, live drift monitoring |
| **Governance** | Staged registry, required approvals, SHA-256 pinning, rollback, audit history, model and data cards |
| **Deployment** | Distroless non-root container, Docker Compose with Prometheus, hardened Helm chart |
| **Identity and secrets** | OIDC single sign-on with role mapping, HashiCorp Vault, SIEM export (CEF, OCSF, syslog) |
| **Data and MLOps** | S3, Azure and GCS; PostgreSQL, Snowflake and BigQuery; MLflow and W&B; Airflow and Kubeflow; gRPC and Kafka |

The connectors live in a separate workspace, [`integrations/`](integrations/README.md), so the core stays free of
dependencies. See the [serving guide](docs/serving.md) for the full lifecycle.

## 🔒 Security

- **Code-free models:** loading a DSML model never runs pickle code. PyTorch checkpoints go through an
  allow-listed reader that never runs code either.
- **Signed and encrypted models:** Ed25519, post-quantum hybrid (ML-DSA-65) or HMAC signatures, encryption with keys
  that can stay in Vault or a cloud KMS, rollback protection and signed provenance.
- **Protected server:** API keys with expiry, scopes and rate limits, detection of model copying, and
  TLS with client certificates ([`dsml-tls`](integrations/README.md)).
- **Hardened parsers:** size limits throughout, guards against decompression bombs, and nightly fuzzing.
- **Small `unsafe` surface:** only the SIMD kernels and the tracking allocator use it, and CI enforces the list.
- **Privacy tools:** private training (DP-SGD) with a proven bound, secure aggregation, PII redaction, access control
  and audit logs with signed checkpoints.
- **Attack testing:** FGSM and PGD attacks, adversarial training, poisoning and backdoor checks, and robust
  federated averaging.
- **Safer language-model apps:** permission checks for every tool call and retrieved document, leak detection, and a
  red-team suite.
- **Verifiable releases:** the release workflow produces SBOMs, Sigstore signatures and SLSA provenance, and CI checks
  that builds are reproducible.

The cryptography is checked against official test vectors but has not been audited by an outside party.

Please report vulnerabilities privately, as described in [SECURITY.md](SECURITY.md).

## 🏗 Architecture

The workspace has 26 crates. Each layer depends only on itself and the layers below it.

```mermaid
flowchart TB
    L5["<b>Systems</b><br>dsml · dsml-serve · automl · distributed · optimization"]
    L4["<b>AI domains</b><br>deep · nlp · llm · vision · audio · generative<br>rl · timeseries · graph · probabilistic · multimodal"]
    L3["<b>Learning</b><br>learn (scikit-learn style) · tensor (autograd)"]
    L2["<b>Data and evaluation</b><br>data · evaluation"]
    L1["<b>Foundation</b><br>core · derive · numerical · security · serialization · observability"]
    L5 --> L4 --> L3 --> L2 --> L1
```

[docs/architecture.md](docs/architecture.md) describes what each crate contains.

## 🛠 Build and test

```bash
cargo build --workspace                    # works offline: no third-party crates
cargo test --workspace --release           # release mode keeps the RL and deep-learning tests fast
python -m unittest discover -s python/tests
```

To reproduce the benchmarks:

| Script | Compares |
|---|---|
| `scripts/bench_vs_sklearn.py` | Core estimators at 10,000 rows |
| `scripts/bench_large.py` | Large datasets, with LightGBM and XGBoost |
| `scripts/bench_algos.py` | 68 more classical algorithms |
| `scripts/bench_domains.py` | 99 workloads against specialist libraries |

## 📚 Documentation

| Guide | Reference | Project |
|---|---|---|
| [Migrating from scikit-learn](docs/migrating-from-sklearn.md) | [Algorithms](ALGORITHMS.md) | [Roadmap](ROADMAP.md) |
| [Serving models](docs/serving.md) | [Benchmarks](BENCHMARKS.md) | [Changelog](CHANGELOG.md) |
| [Integrations](integrations/README.md) | [Architecture](docs/architecture.md) | [Tasks and status](TASKS.md) |
| [Notebook per algorithm](examples/notebooks/README.md) · [Tours](notebooks/README.md) | [API stability](docs/stability.md) | [Releasing](RELEASING.md) |
| [Security policy](SECURITY.md) | [Compliance mapping](docs/compliance.md) | [Contributing](CONTRIBUTING.md) |

For the Rust API reference, run `cargo doc --workspace --no-deps --open`.

## 🤝 Contributing, citing and license

Contributions are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md). If you use DSML in research, cite it with [CITATION.cff](CITATION.cff).

DSML is released under the [MIT License](LICENSE).
