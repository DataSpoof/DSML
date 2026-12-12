from nblib import md, py, rs, main

cells = [
    md("""## How these notebooks run Rust
DSML is a Rust library. These notebooks use the normal **Python 3** kernel plus a small helper,
`dsml_nb.py` (in this folder), that adds a `%%rust` cell magic:

* every `%%rust` cell is compiled as its own small program against this repository's `dsml` crate
  (in release mode, in `notebooks/.rust_runner`) and run; its printed output appears below the cell;
* the **first** `%%rust` cell compiles the whole library and takes a minute or two; later cells
  rebuild only the cell (about 1–2 s);
* cells do **not** share Rust variables: each cell is a complete program;
* `nb::emit("name", &value)` sends a value (numbers, strings, vectors, nested vectors, tuples) to
  Python, where it shows up as `rs["name"]`, ready for NumPy and matplotlib;
* without an `fn main`, the cell body runs inside `fn main() -> Result<…>`, so `?` works.

Requirements: a Rust toolchain (`cargo`) and, for the plots, `matplotlib` and `numpy`.

The setup cell below (`%load_ext dsml_nb`) is at the top of every notebook."""),
    rs(r'''
println!("DSML version {}", dsml::VERSION);
println!("domains: {:?}", dsml::domains());
println!("registered estimators: {}", dsml::estimator_names().len());
'''),
    md("## Sending results to Python"),
    rs(r'''
// A noisy sine wave and its moving average, computed in Rust
let mut rng = dsml::core::Rng::new(0);
let x: Vec<f64> = (0..200).map(|i| i as f64 * 0.05).collect();
let y: Vec<f64> = x.iter().map(|t| t.sin() + 0.2 * rng.normal()).collect();
let smooth: Vec<f64> = (0..y.len())
    .map(|i| { let lo = i.saturating_sub(5); let hi = (i + 6).min(y.len());
               y[lo..hi].iter().sum::<f64>() / (hi - lo) as f64 })
    .collect();
nb::emit("x", &x);
nb::emit("y", &y);
nb::emit("smooth", &smooth);
println!("sent {} points", x.len());
'''),
    py('''
plt.plot(rs["x"], rs["y"], ".", ms=3, alpha=0.5, label="noisy")
plt.plot(rs["x"], rs["smooth"], lw=2, label="moving average (Rust)")
plt.legend(); plt.show()
'''),
    md("""## A tour of every domain
One small task from each AI domain crate (the same code as
`cargo run --release -p dsml --example domains_tour`)."""),
    rs(r'''
use dsml::core::Rng;

let y: Vec<f64> = (0..120).map(|t| 10.0 + 0.3 * t as f64 + (t as f64 * 0.5).sin()).collect();
let m = dsml::timeseries::arima::Arima::fit(&y, 1, 1, 0)?;
println!("[time series]   ARIMA(1,1,0) next 3: {:?}", m.forecast(3).iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>());

let g = dsml::graph::Graph::from_edges(6, false, &[(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0), (3, 4, 1.0), (4, 5, 1.0), (3, 5, 1.0), (2, 3, 1.0)])?;
println!("[graph]         communities: {:?}", dsml::graph::community::louvain(&g, 0));

let hmm = dsml::probabilistic::hmm::Hmm::new(vec![0.5, 0.5], vec![vec![0.9, 0.1], vec![0.1, 0.9]], vec![vec![0.9, 0.1], vec![0.1, 0.9]])?;
println!("[probabilistic] HMM Viterbi path: {:?}", hmm.viterbi(&[0, 0, 1, 1, 1, 0])?);

let tone = dsml::audio::dsp::tone(440.0, 0.1, 16000, 0.5);
println!("[audio]         pitch of a 440 Hz tone: {:.1} Hz", dsml::audio::dsp::estimate_pitch(&tone[..1024], 16000, 60.0, 1000.0).unwrap_or(0.0));

let img = dsml::vision::Image::from_fn(16, 16, 1, |x, y, _| if (x < 5 && y < 5) || (x > 10 && y > 10) { 0.9 } else { 0.1 });
let bin = dsml::vision::filter::threshold(&img, dsml::vision::filter::otsu_threshold(&img));
println!("[vision]        objects found: {}", dsml::vision::detect::connected_components(&bin).1);

let env = dsml::rl::env::GridWorld::new(4, 4, vec![5]);
let (v, _) = dsml::rl::dp::value_iteration(&env, 0.9, 1e-6, 500);
println!("[rl]            value of the start state: {:.3}", v[0]);

let out = dsml::distributed::allreduce::all_reduce((0..4).map(|r| vec![r as f64; 3]).collect());
println!("[distributed]   ring all-reduce over 4 workers: {:?}", out[0]);

let docs: Vec<String> = ["rust is a memory safe language", "python is popular for data science", "safe machine learning in rust"].iter().map(|s| s.to_string()).collect();
println!("[nlp]           BM25 best match: {:?}", dsml::nlp::retrieval::Bm25::new(&docs).search("safe rust ml", 1));

let corpus: Vec<Vec<String>> = ["the cat sat", "the dog sat", "a cat ran"].iter().map(|s| s.split(' ').map(String::from).collect()).collect();
let mut lm = dsml::generative::ngram::NGramLm::new(2);
lm.fit(&corpus);
println!("[generative]    n-gram sample: {:?}", lm.generate(&["the".to_string()], 5, 1.0, 3)?);
'''),
    md("""## The other notebooks

| Notebook | Topic |
|---|---|
| `01_classical_ml` | estimators, pipelines, grid search, metrics, clustering, signed models |
| `02_python_and_cli` | the Python package, NumPy buffers, MLPilot, the `dsml` CLI, ONNX |
| `03_data` | CSV, DataFrame, data doctor, Parquet, Arrow, ORC, HDF5 |
| `04_deep_learning` | tensors, autograd, layers, MLP and CNN training |
| `05_nlp` | tokenisers, BPE, Word2Vec, topic models, search, sentiment |
| `06_llm` | a tiny GPT, sampling, LoRA, quantisation, RAG and guardrails |
| `07_vision` | images, filters, features, YOLO- and DETR-style detection, U-Net, instance segmentation |
| `08_audio` | signals, spectrograms, MFCC, pitch, codecs, CTC speech recognition |
| `09_generative` | VAE, GAN, diffusion, n-gram models |
| `10_reinforcement_learning` | dynamic programming, Q-learning, DQN, PPO, SAC, model-based RL, the Gym server |
| `11_time_series` | ARIMA, Holt-Winters, decomposition, backtesting, change detection |
| `12_graphs` | paths, centrality, communities, node embeddings, GCN |
| `13_probabilistic` | MCMC, Gaussian processes, HMM, Kalman filter, conformal prediction |
| `14_multimodal` | CLIP-style dual encoders and zero-shot classification |
| `15_distributed` | all-reduce, federated learning, encrypted multi-process and elastic training |
| `16_automl_and_optimization` | AutoML, Bayesian optimisation, quantisation, pruning, distillation |
| `17_interop_and_security` | ONNX, GGUF, safetensors, PyTorch checkpoints, signing, encryption, SBOM |
| `18_gpu` | the optional wgpu backend |
"""),
]

main("00_getting_started", "Getting started with DSML in Jupyter",
     """DSML (DataSpoof Machine Intelligence) is a Rust-native, secure machine-learning and AI library.
This notebook shows how the notebooks in this folder run Rust code and gives a one-cell tour of
every domain.""", cells)
