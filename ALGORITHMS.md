# DSML algorithms and how they compare

This file lists the algorithms in the code as of commit `d73f069`. The estimator registry
(`crates/dsml-learn/src/registry.rs`) and each crate's public types were the sources.

The availability columns say whether the library has an equivalent built in. Speed figures are measured
fit times from [BENCHMARKS.md](BENCHMARKS.md): 1,000,000 rows × 20 features on 12 CPU threads, unless a cell
gives another row count. "Not benchmarked" means the comparison has not been measured. It does not mean DSML is slower.

Key: ✅ built in · ➖ not built in · – not applicable

## 1. Classical machine learning (`dsml-learn`)

### Linear models

| Algorithm | Task | DSML | scikit-learn | LightGBM | XGBoost | Measured (DSML vs scikit-learn) |
|---|---|---|---|---|---|---|
| LinearRegression | regression | ✅ | ✅ | ➖ | ➖ | **0.12 s vs 0.54 s (4.5× faster)**, same R² |
| Ridge | regression | ✅ | ✅ | ➖ | ➖ | 0.21 s vs 0.27 s (1.3× faster) |
| Lasso | regression | ✅ | ✅ | ➖ | ➖ | 0.305 s vs 0.307 s (about equal) |
| ElasticNet | regression | ✅ | ✅ | ➖ | ➖ | 0.299 s vs 0.336 s (about equal) |
| BayesianRidge | regression | ✅ | ✅ | ➖ | ➖ | **0.157 s vs 0.787 s (5.0× faster)** |
| HuberRegressor | robust regression | ✅ | ✅ | ➖ | ➖ | 0.610 s vs 0.340 s (1.8× slower) at 200,000 rows |
| QuantileRegressor | quantile regression | ✅ | ✅ | ➖ | ➖ | **0.699 s vs 29.6 s (42.4× faster)** at 20,000 rows |
| RANSACRegressor | robust regression | ✅ | ✅ | ➖ | ➖ | **0.706 s vs 0.852 s (1.2× faster)** at 200,000 rows; R² 0.675 vs 0.703 (random subsets) |
| TheilSenRegressor | robust regression | ✅ | ✅ | ➖ | ➖ | **0.090 s vs 3.07 s (34.2× faster)** at 10,000 rows; R² 0.774 vs 0.786 |
| PoissonRegressor / GammaRegressor / TweedieRegressor | GLM | ✅ | ✅ | ➖ | ➖ | Poisson: **0.091 s vs 0.199 s (2.2× faster)**; Gamma: **0.115 s vs 0.202 s (1.8× faster)** |
| SGDRegressor / SGDClassifier | online linear | ✅ | ✅ | ➖ | ➖ | regressor: **1.15 s vs 1.71 s (1.5× faster)**; classifier: **0.969 s vs 2.16 s (2.2× faster)** |
| LogisticRegression | classification | ✅ | ✅ | ➖ | ➖ | **0.24 s vs 0.40 s (1.7× faster)**, same accuracy |
| LinearSVC | classification | ✅ | ✅ | ➖ | ➖ | **0.29 s vs 1.71 s (5.9× faster)** |

### Trees and ensembles

| Algorithm | Task | DSML | scikit-learn | LightGBM | XGBoost | Measured |
|---|---|---|---|---|---|---|
| DecisionTreeClassifier / Regressor | both | ✅ (exact + histogram) | ✅ | ➖ | ➖ | **8.7 s vs 45.4 s (5.2× faster)** |
| RandomForestClassifier | classification | ✅ | ✅ | ✅ (rf mode) | ✅ (rf mode) | **25.7 s vs 70.8 s (2.8×)** vs scikit-learn |
| RandomForestRegressor | regression | ✅ | ✅ | ✅ | ✅ | **22.4 s vs 96.5 s (4.3×)** vs scikit-learn |
| ExtraTreesClassifier / Regressor | both | ✅ | ✅ | ✅ (extra_trees) | ➖ | classifier: 6.29 s vs 2.89 s (2.2× slower) at 200,000 rows; regressor: 5.94 s vs 3.26 s (1.8× slower) at 200,000 rows |
| AdaBoostClassifier / Regressor | both | ✅ | ✅ | ➖ | ➖ | classifier: **0.632 s vs 28.3 s (44.7× faster)** at 200,000 rows; regressor: **1.65 s vs 40.5 s (24.5× faster)** at 200,000 rows |
| GradientBoostingClassifier / Regressor | both | ✅ | ✅ | – | – | 200k rows: **3.3 s vs 120.5 s (37×)** |
| HistGradientBoostingClassifier | classification | ✅ | ✅ | ✅ | ✅ | **4.23 s** vs scikit-learn 7.73, LightGBM 5.47, XGBoost 5.12 |
| HistGradientBoostingRegressor | regression | ✅ | ✅ | ✅ | ✅ | **3.57 s** vs 5.05 / 4.51 / 4.84 |
| Bagging, Voting, Stacking (classifier + regressor) | meta | ✅ | ✅ | ➖ | ➖ | Bagging **1.9× faster**, soft Voting **3.7× faster**, Stacking **3.1× faster** (37,500 rows) |

### Gradient boosting features

| Feature | DSML | scikit-learn | LightGBM | XGBoost |
|---|---|---|---|---|
| Histogram training, leaf-wise growth | ✅ | ✅ | ✅ | ✅ |
| Native categorical splits | ✅ | ✅ | ✅ | ✅ (needs pandas) |
| Monotonic constraints | ✅ | ✅ | ✅ | ✅ |
| Interaction constraints | ✅ | ✅ | ✅ | ✅ |
| Losses: log-loss, squared, absolute, quantile | ✅ | ✅ | ✅ | ✅ |
| Losses: Poisson, gamma, Tweedie | ✅ | ✅ (Poisson, gamma) | ✅ | ✅ |
| LambdaMART ranking | ✅ | ➖ | ✅ | ✅ |
| Sparse CSR input with exclusive feature bundling | ✅ | ➖ (dense only) | ✅ | ✅ (sparse, no bundling) |
| GOSS / row subsampling | ✅ | ➖ / ➖ | ✅ | ➖ / ✅ |
| Quantized gradients | ✅ | ➖ | ✅ | ➖ |
| Out-of-core (`fit_stream`) | ✅ | ➖ | ➖ (needs a file dataset) | ✅ (external memory) |
| Distributed training (`fit_distributed`) | ✅ | ➖ | ✅ | ✅ |
| GPU histograms | ✅ (wgpu, exact, not faster yet) | ➖ | ✅ | ✅ (CUDA, fast) |
| ONNX export | ✅ | via skl2onnx | via onnxmltools | via onnxmltools |

### Gradient boosting on public datasets (fit time, 100 trees, 31 leaves)

| Dataset | DSML | LightGBM | XGBoost | scikit-learn | Accuracy |
|---|---|---|---|---|---|
| Higgs (10.5M × 28) | **57.8 s** | 95.6 s | 69.6 s | 98.8 s | DSML best (0.7318) |
| Airline (10M; codes as numbers) | **23–31 s** | 45.1 s | 49.9 s | 44.6 s | DSML best (0.7991) |
| Airline (native categories) | **27.5 s** | 43.4 s | – | 51.7 s | tie (0.8025 vs 0.8026) |
| Epsilon (100k × 2,000) | **59.0 s** | 70.0 s | 116.3 s | 77.7 s | within variance; the published note still says "not a win" until the pending edit lands |
| Criteo (2M rows × 1M sparse) | **112.8 s** | 904.3 s | 217.7 s | – (no sparse) | tie (log-loss 0.4755) |

### Neighbors, Naive Bayes, discriminant analysis, SVM

| Algorithm | Task | DSML | scikit-learn | Measured |
|---|---|---|---|---|
| KNeighborsClassifier / Regressor | both | ✅ (GEMM brute force, KD-tree, ball tree) | ✅ | predict for 2,000 queries: **1.25 s vs 2.07 s (1.7×)** |
| NearestNeighbors, NearestCentroid | search / classification | ✅ | ✅ | NearestCentroid: **0.055 s vs 0.384 s (7.0× faster)**; NearestNeighbors not benchmarked |
| GaussianNB | classification | ✅ | ✅ | 0.48 s vs 0.46 s (about equal) |
| MultinomialNB, ComplementNB, BernoulliNB, CategoricalNB | classification | ✅ | ✅ | Multinomial: **0.117 s vs 0.172 s (1.5× faster)**; Complement: **0.096 s vs 0.185 s (1.9× faster)**; Bernoulli: **0.093 s vs 0.484 s (5.2× faster)**; Categorical: **0.182 s vs 0.687 s (3.8× faster)** |
| LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis | classification | ✅ | ✅ | LDA: **0.342 s vs 1.24 s (3.6× faster)**; QDA: **0.204 s vs 1.16 s (5.7× faster)** |
| SVC, SVR (kernel SVM) | both | ✅ | ✅ | SVC: 23.1 s vs 10.2 s (2.3× slower) at 20,000 rows; SVR: 74.4 s vs 24.1 s (3.1× slower) at 20,000 rows (no shrinking yet) |
| OneClassSVM | novelty detection | ✅ | ✅ | 1.92 s vs 1.14 s (1.7× slower) at 20,000 rows |

### Clustering

| Algorithm | DSML | scikit-learn | Measured |
|---|---|---|---|
| KMeans (Lloyd, Elkan, Hamerly) | ✅ | ✅ (Lloyd, Elkan) | **1.79 s vs 3.09 s (1.7×)** |
| MiniBatchKMeans | ✅ | ✅ | **0.27 s vs 4.15 s (15×)** |
| DBSCAN, HDBSCAN, OPTICS | ✅ | ✅ | DBSCAN: **0.401 s vs 0.520 s (1.3× faster)** at 20,000 rows; HDBSCAN: 4.72 s vs 4.83 s (about equal) at 20,000 rows; OPTICS: **0.036 s vs 32.9 s (912.7× faster)** at 2,000 rows |
| AgglomerativeClustering, BIRCH | ✅ | ✅ | Agglomerative: **11.8 s vs 14.6 s (1.2× faster)** at 20,000 rows; Birch: **90.7 s vs 269.4 s (3.0× faster)** at 200,000 rows |
| MeanShift, AffinityPropagation, SpectralClustering | ✅ | ✅ | MeanShift: **0.091 s vs 6.83 s (75.1× faster)** at 3,000 rows; AffinityPropagation: **2.40 s vs 9.87 s (4.1× faster)** at 3,000 rows; Spectral: **2.09 s vs 3.30 s (1.6× faster)** at 5,000 rows |
| GaussianMixture | ✅ | ✅ | 13.2 s vs 9.63 s (1.4× slower), same ARI |

### Decomposition and manifold learning

| Algorithm | DSML | scikit-learn | Measured |
|---|---|---|---|
| PCA | ✅ | ✅ | 0.19 s vs 0.18 s (about equal) |
| IncrementalPCA, KernelPCA, TruncatedSVD | ✅ | ✅ | IncrementalPCA: 2.99 s vs 0.761 s (3.9× slower); KernelPCA: **6.48 s vs 8.51 s (1.3× faster)** at 5,000 rows; TruncatedSVD: 4.78 s vs 3.17 s (1.5× slower) |
| NMF, FastICA, FactorAnalysis | ✅ | ✅ | NMF: 3.70 s vs 4.08 s (about equal) at 200,000 rows; FastICA: **5.28 s vs 8.22 s (1.6× faster)** at 200,000 rows; FactorAnalysis: **0.043 s vs 22.4 s (521.7× faster)** at 200,000 rows |
| t-SNE | ✅ | ✅ | 22.1 s vs 11.4 s (1.9× slower) at 3,000 rows (exact, against Barnes–Hut) |

### Anomaly detection, semi-supervised learning, calibration

| Algorithm | DSML | scikit-learn | Measured |
|---|---|---|---|
| IsolationForest, LocalOutlierFactor, EllipticEnvelope | ✅ | ✅ | IsolationForest: **0.015 s vs 0.305 s (19.8× faster)** at 200,000 rows; LOF: 4.80 s vs 1.39 s (3.5× slower) at 50,000 rows; EllipticEnvelope: **26.2 s vs 40.2 s (1.5× faster)** at 200,000 rows |
| LabelPropagation, LabelSpreading, SelfTrainingClassifier | ✅ | ✅ | LabelPropagation: 1.21 s vs 0.870 s (1.4× slower) at 5,000 rows; LabelSpreading: 1.38 s vs 1.26 s (about equal) at 5,000 rows; SelfTraining: 1.14 s vs 0.83 s (about equal) |
| CalibratedClassifierCV, IsotonicRegression | ✅ | ✅ | IsotonicRegression: 0.140 s vs 0.158 s (about equal); CalibratedClassifierCV: 0.196 s vs 0.238 s (about equal) |
| OneVsRest, OneVsOne, MultiOutputRegressor | ✅ | ✅ | OneVsRest and OneVsOne about equal; MultiOutputRegressor not benchmarked |

### Preprocessing, feature engineering and text

| Group | DSML | scikit-learn | Measured |
|---|---|---|---|
| Scalers: Standard, MinMax, MaxAbs, Robust, Normalizer | ✅ | ✅ | Standard 0.34 s vs 0.36 s (about equal); MinMax: **0.124 s vs 0.201 s (1.6× faster)**; MaxAbs: 0.271 s vs 0.192 s (1.4× slower); Robust: **0.318 s vs 0.988 s (3.1× faster)**; Normalizer: **0.081 s vs 0.152 s (1.9× faster)** |
| Encoders: OneHot, Ordinal, Label, Target | ✅ | ✅ | OneHot: **0.966 s vs 1.53 s (1.6× faster)**; Target: **1.11 s vs 1.89 s (1.7× faster)** |
| Imputers: Simple, KNN, Iterative; MissingIndicator | ✅ | ✅ | Simple: **0.229 s vs 0.456 s (2.0× faster)**; KNN: 23.5 s vs 21.3 s (about equal) at 20,000 rows; Iterative: 10.4 s vs 6.36 s (1.6× slower) at 200,000 rows; MissingIndicator: 0.200 s vs 0.121 s (1.7× slower) |
| Power, Quantile, Polynomial, KBinsDiscretizer, Binarizer, FunctionTransformer | ✅ | ✅ | Power: **6.58 s vs 19.0 s (2.9× faster)**; Quantile: **1.68 s vs 2.65 s (1.6× faster)**; Polynomial: **0.123 s vs 0.371 s (3.0× faster)** at 200,000 rows; KBins: **0.793 s vs 1.36 s (1.7× faster)**; Binarizer: **0.031 s vs 0.405 s (13.2× faster)** |
| Feature selection: VarianceThreshold, SelectKBest, RFE, RFECV, SelectFromModel, SequentialFeatureSelector | ✅ | ✅ | VarianceThreshold: **0.247 s vs 0.481 s (1.9× faster)**; SelectKBest: 0.499 s vs 0.369 s (1.4× slower); RFE: **0.222 s vs 0.287 s (1.3× faster)** at 50,000 rows |
| Text: CountVectorizer, TfidfVectorizer, HashingVectorizer | ✅ | ✅ | **2.3×, 1.8× and 2.8× faster** (20,000 documents) |
| Pipeline, ColumnTransformer, FeatureUnion, TransformedTargetRegressor | ✅ | ✅ | – |

### Model selection and AutoML

| Algorithm | DSML | scikit-learn | Optuna / others |
|---|---|---|---|
| KFold, StratifiedKFold, GroupKFold, RepeatedKFold, ShuffleSplit, TimeSeriesSplit, LeaveOneOut, LeaveOneGroupOut | ✅ | ✅ | – |
| GridSearchCV, RandomizedSearchCV, HalvingGridSearchCV | ✅ | ✅ | – (GridSearchCV **2.2× faster**, cross_val_score **2.9× faster**) |
| Bayesian optimisation (Gaussian process) | ✅ | ➖ | Optuna GPSampler: DSML **43.7× faster**, same optimum |
| TPE optimiser, BOHB-style TPE with successive halving | ✅ | ➖ | Optuna TPE: DSML **1.8× faster**, same optimum |
| AutoML (search, leaderboard, report) | ✅ | ➖ | auto-sklearn, FLAML |

### Data I/O (DSML vs pyarrow)

| Operation | DSML | pyarrow |
|---|---|---|
| read_csv + to_matrix, 1M rows | 0.90 s | **0.72 s** |
| read_parquet + to_matrix, 1M rows | **0.49 s** | 0.60 s |

## 2. Beyond scikit-learn: the other crates

Measured against the specialist libraries in
[BENCHMARKS.md](BENCHMARKS.md#beyond-scikit-learn-every-other-domain-2026-12-22) (one run each,
`release` build, 12 threads). "Faster" and "slower" are wall-time ratios; ratios under 1.5× count as about
equal. Scores match unless the benchmark notes explain a different definition.

| Crate | Algorithms | Compared with | Measured (DSML vs reference) |
|---|---|---|---|
| `dsml-deep` | MLP classifier and regressor, Linear, Conv2d, LSTM, GRU, multi-head attention, Transformer block, Embedding, BatchNorm, LayerNorm; SGD, Adam, Adagrad, RMSprop optimisers; LR schedules, early stopping | PyTorch, Keras | MLP 1.6× slower, CNN 2.5× slower, LSTM 4.2× slower, GRU 1.7× slower, Transformer 6.8× slower; VAE and `MLPClassifier` (vs scikit-learn) about equal |
| `dsml-tensor` | Tensor with tape-based automatic differentiation, sparse × dense products | PyTorch autograd, JAX | 1024² matmul + backward 1.8× slower |
| `dsml-vision` | CNN classifier, U-Net, DETR detector, grid detector, instance segmenter, augmentation; filters, HOG, Harris, Otsu, connected components; PNG and JPEG codecs | scikit-image, torchvision, Pillow | filters and features **2.8–34× faster**; NMS 2× slower; PNG/JPEG decode about 3× slower, JPEG encode 4.1× slower |
| `dsml-nlp` | BPE and WordPiece tokenizers, Word2Vec, BM25, LDA topic model, perceptron POS tagger, sentiment, text classifier | Hugging Face tokenizers, gensim, rank_bm25, scikit-learn | tokenizer training and encoding about equal; BM25 **11.8× faster**; LDA **4.9× faster**; Word2Vec 1.8× slower; TF-IDF text classifier about equal |
| `dsml-llm` | GPT model with training, KV cache, LoRA, weight quantisation, sampling, guardrails, retriever and vector store (RAG), hashing embedder, flash attention | Hugging Face Transformers, PyTorch, FAISS | generation with KV cache **4.5× faster**; GPT training 6.1× slower; attention 7× slower; flat vector search 3.1× slower |
| `dsml-generative` | GAN, VAE, DDPM diffusion, n-gram language model | PyTorch ecosystems | VAE about equal (see `dsml-deep`) |
| `dsml-audio` | Mel spectrograms, MFCC, resampling, WAV and FLAC readers, CTC speech recognizer, n-gram LM | librosa, soundfile, SciPy | power spectrogram **1.9× faster**, WAV read **162× faster**; log-mel 2.5×, MFCC 3.9×, resampling 2.3×, FLAC 1.6× slower |
| `dsml-multimodal` | Dual encoder (CLIP-style) | OpenCLIP | not benchmarked |
| `dsml-graph` | GCN; PageRank, Dijkstra, MST, betweenness and closeness centrality, clustering coefficient, Louvain, label propagation, Floyd–Warshall | networkx, PyTorch Geometric | **1.8–51× faster** than networkx; Louvain 3.1 s where networkx did not finish in 600 s; GCN about equal to dense PyTorch |
| `dsml-rl` | DQN, PPO, A2C, SAC, REINFORCE, tabular TD, bandits, CEM planner, Dyna and model-based RL; CartPole, Pendulum, GridWorld and PointMass environments | Stable-Baselines3, Gymnasium | DQN **6.1×**, PPO **36×**, A2C **57× faster** on CartPole, with equal or higher returns |
| `dsml-timeseries` | ARIMA, auto-ARIMA, Holt-Winters, seasonal decomposition, ADF test, ACF, PACF, lag forecaster | statsmodels, sktime | **2.1–163× faster**; ARIMA **94×**, Holt-Winters **163×**, auto-ARIMA **39×** |
| `dsml-probabilistic` | Gaussian process regression, Bayesian linear regression, HMM, Kalman filter, conformal prediction (classifier and regressor), A/B testing | scikit-learn, hmmlearn, MAPIE | HMM fit **4.1×**, Viterbi **2.3×**, conformal regression **6.8× faster**; Gaussian processes 2–3.9× slower |
| `dsml-numerical` | Distributions (normal, Student t, χ², F, gamma, beta, …), statistical tests, linear algebra (LU, QR, Cholesky, SVD, eigh), FFT, optimisers, dual numbers | NumPy, SciPy | tests **3.8–9.4× faster**; L-BFGS **4.7×** and Nelder–Mead **73× faster**; QR, lstsq, FFT about equal; Solve 14×, Inverse 7.4×, Cholesky 4.7×, Eigh 4×, SVD 2.5× slower (LAPACK) |
| `dsml-optimization` | INT8 / INT4 quantisation, expression simplification, kernels | ONNX Runtime, TensorRT | not benchmarked |
| `dsml-evaluation` | Metrics, drift monitoring (PSI and per-feature drift, Page-Hinkley), fairness group rates, calibration reliability | scikit-learn, Evidently, Fairlearn | metrics **1.6–12× faster** (ROC AUC, log loss, F1, ARI, silhouette) |

## 3. Enterprise features that most ML libraries leave to other tools

| Feature | DSML | scikit-learn | LightGBM / XGBoost |
|---|---|---|---|
| Memory-safe Rust core, `unsafe` only in two audited modules | ✅ | ➖ (C/Cython) | ➖ (C++) |
| Signed model artifacts and a signed model hub (Ed25519, SHA-256) | ✅ | ➖ (pickle) | ➖ |
| Model registry with stages, approvals and audit trail | ✅ (`dsml-serve`) | ➖ (MLflow) | ➖ |
| REST inference server: micro-batching, metrics, auth, A/B tests, shadow deployments | ✅ | ➖ | ➖ |
| Live drift monitoring | ✅ | ➖ | ➖ |
| Bindings: Python, Node.js, Java | ✅ | Python only | many languages |

## Summary

* **Coverage:** DSML has an equivalent of nearly every scikit-learn estimator and transformer: 42 registered
  estimators, more than 50 transformers and meta-estimators, plus 11 clustering, 8 decomposition and 3 anomaly
  detection algorithms. It also has deep learning, reinforcement learning, LLM, time-series and probabilistic
  crates that scikit-learn does not.
* **Speed:** of the 86 measured classical comparisons, DSML is faster in 59, about equal in 10 and slower
  in 17. The slower ones are SVR and SVC (no shrinking yet), LocalOutlierFactor, IncrementalPCA,
  ExtraTrees, t-SNE (exact rather than Barnes–Hut), HuberRegressor, OneClassSVM, IterativeImputer,
  TruncatedSVD, GaussianMixture, LabelPropagation, three sub-second transformers, and CSV reading against
  pyarrow. See [BENCHMARKS.md](BENCHMARKS.md#every-other-classical-algorithm-2026-12-22). Of the 99
  workloads in the other domains, DSML is faster in 54, about equal in 18 and slower in 27: faster on
  time series, graphs, RL, image filters, search, metrics, meta-estimators and AutoML; slower on
  neural-network training, dense LAPACK-style linear algebra and codecs. See
  [BENCHMARKS.md](BENCHMARKS.md#beyond-scikit-learn-every-other-domain-2026-12-22).
* **Accuracy:** in almost every measured case DSML matches its competitors to the third decimal, or is within
  run-to-run variance. The exceptions draw different random subsets or bins: RANSAC (R² 0.675 vs 0.703),
  Theil-Sen (0.774 vs 0.786) and GradientBoostingRegressor (0.770 vs 0.778, histogram splits).
* **Not yet measured:** MultiOutputRegressor, NearestNeighbors as a search index, the multimodal dual
  encoder and the quantisation kernels. GPU histograms work but are not faster than 12 CPU threads yet.
