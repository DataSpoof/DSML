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
| [RELEASING.md](RELEASING.md) | How release artifacts are built and published |

## License

Licensed under the [MIT License](LICENSE).
