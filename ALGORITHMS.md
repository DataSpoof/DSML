# DSML algorithms and how they compare

This file lists the algorithms in the code as of commit `d73f069`. The estimator registry
(`crates/dsml-learn/src/registry.rs`) and each crate's public types were the sources.

The availability columns say whether the library has an equivalent built in. Speed figures are measured
fit times from [BENCHMARKS.md](BENCHMARKS.md): 1,000,000 rows × 20 features on 12 CPU threads, unless a row
says otherwise. "Not benchmarked" means the comparison has not been measured. It does not mean DSML is slower.

Key: ✅ built in · ➖ not built in · – not applicable

## 1. Classical machine learning (`dsml-learn`)

### Linear models

| Algorithm | Task | DSML | scikit-learn | LightGBM | XGBoost | Measured (DSML vs scikit-learn) |
|---|---|---|---|---|---|---|
| LinearRegression | regression | ✅ | ✅ | ➖ | ➖ | **0.12 s vs 0.54 s (4.5× faster)**, same R² |
| Ridge | regression | ✅ | ✅ | ➖ | ➖ | 0.21 s vs 0.27 s (1.3× faster) |
| Lasso | regression | ✅ | ✅ | ➖ | ➖ | not benchmarked |
| ElasticNet | regression | ✅ | ✅ | ➖ | ➖ | not benchmarked |
| BayesianRidge | regression | ✅ | ✅ | ➖ | ➖ | not benchmarked |
| HuberRegressor | robust regression | ✅ | ✅ | ➖ | ➖ | not benchmarked |
| QuantileRegressor | quantile regression | ✅ | ✅ | ➖ | ➖ | not benchmarked |
| RANSACRegressor | robust regression | ✅ | ✅ | ➖ | ➖ | not benchmarked |
| TheilSenRegressor | robust regression | ✅ | ✅ | ➖ | ➖ | not benchmarked |
| PoissonRegressor / GammaRegressor / TweedieRegressor | GLM | ✅ | ✅ | ➖ | ➖ | not benchmarked |
| SGDRegressor / SGDClassifier | online linear | ✅ | ✅ | ➖ | ➖ | not benchmarked |
| LogisticRegression | classification | ✅ | ✅ | ➖ | ➖ | **0.24 s vs 0.40 s (1.7× faster)**, same accuracy |
| LinearSVC | classification | ✅ | ✅ | ➖ | ➖ | **0.29 s vs 1.71 s (5.9× faster)** |

### Trees and ensembles

| Algorithm | Task | DSML | scikit-learn | LightGBM | XGBoost | Measured |
|---|---|---|---|---|---|---|
| DecisionTreeClassifier / Regressor | both | ✅ (exact + histogram) | ✅ | ➖ | ➖ | **8.7 s vs 45.4 s (5.2× faster)** |
| RandomForestClassifier | classification | ✅ | ✅ | ✅ (rf mode) | ✅ (rf mode) | **25.7 s vs 70.8 s (2.8×)** vs scikit-learn |
| RandomForestRegressor | regression | ✅ | ✅ | ✅ | ✅ | **22.4 s vs 96.5 s (4.3×)** vs scikit-learn |
| ExtraTreesClassifier / Regressor | both | ✅ | ✅ | ✅ (extra_trees) | ➖ | not benchmarked |
| AdaBoostClassifier / Regressor | both | ✅ | ✅ | ➖ | ➖ | not benchmarked |
| GradientBoostingClassifier / Regressor | both | ✅ | ✅ | – | – | 200k rows: **3.3 s vs 120.5 s (37×)** |
| HistGradientBoostingClassifier | classification | ✅ | ✅ | ✅ | ✅ | **4.23 s** vs scikit-learn 7.73, LightGBM 5.47, XGBoost 5.12 |
| HistGradientBoostingRegressor | regression | ✅ | ✅ | ✅ | ✅ | **3.57 s** vs 5.05 / 4.51 / 4.84 |
| Bagging, Voting, Stacking (classifier + regressor) | meta | ✅ | ✅ | ➖ | ➖ | not benchmarked |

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
| NearestNeighbors, NearestCentroid | search / classification | ✅ | ✅ | not benchmarked |
| GaussianNB | classification | ✅ | ✅ | 0.48 s vs 0.46 s (about equal) |
| MultinomialNB, ComplementNB, BernoulliNB, CategoricalNB | classification | ✅ | ✅ | not benchmarked |
| LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis | classification | ✅ | ✅ | not benchmarked |
| SVC, SVR (kernel SVM) | both | ✅ | ✅ | not benchmarked |
| OneClassSVM | novelty detection | ✅ | ✅ | not benchmarked |

### Clustering

| Algorithm | DSML | scikit-learn | Measured |
|---|---|---|---|
| KMeans (Lloyd, Elkan, Hamerly) | ✅ | ✅ (Lloyd, Elkan) | **1.79 s vs 3.09 s (1.7×)** |
| MiniBatchKMeans | ✅ | ✅ | **0.27 s vs 4.15 s (15×)** |
| DBSCAN, HDBSCAN, OPTICS | ✅ | ✅ | not benchmarked |
| AgglomerativeClustering, BIRCH | ✅ | ✅ | not benchmarked |
| MeanShift, AffinityPropagation, SpectralClustering | ✅ | ✅ | not benchmarked |
| GaussianMixture | ✅ | ✅ | not benchmarked |

### Decomposition and manifold learning

| Algorithm | DSML | scikit-learn | Measured |
|---|---|---|---|
| PCA | ✅ | ✅ | 0.19 s vs 0.18 s (about equal) |
| IncrementalPCA, KernelPCA, TruncatedSVD | ✅ | ✅ | not benchmarked |
| NMF, FastICA, FactorAnalysis | ✅ | ✅ | not benchmarked |
| t-SNE | ✅ | ✅ | not benchmarked |

### Anomaly detection, semi-supervised learning, calibration

| Algorithm | DSML | scikit-learn |
|---|---|---|
| IsolationForest, LocalOutlierFactor, EllipticEnvelope | ✅ | ✅ |
| LabelPropagation, LabelSpreading, SelfTrainingClassifier | ✅ | ✅ |
| CalibratedClassifierCV, IsotonicRegression | ✅ | ✅ |
| OneVsRest, OneVsOne, MultiOutputRegressor | ✅ | ✅ |

### Preprocessing, feature engineering and text

| Group | DSML | scikit-learn | Measured |
|---|---|---|---|
| Scalers: Standard, MinMax, MaxAbs, Robust, Normalizer | ✅ | ✅ | StandardScaler 0.34 s vs 0.36 s (about equal) |
| Encoders: OneHot, Ordinal, Label, Target | ✅ | ✅ | not benchmarked |
| Imputers: Simple, KNN, Iterative; MissingIndicator | ✅ | ✅ | not benchmarked |
| Power, Quantile, Polynomial, KBinsDiscretizer, Binarizer, FunctionTransformer | ✅ | ✅ | not benchmarked |
| Feature selection: VarianceThreshold, SelectKBest, RFE, RFECV, SelectFromModel, SequentialFeatureSelector | ✅ | ✅ | not benchmarked |
| Text: CountVectorizer, TfidfVectorizer, HashingVectorizer | ✅ | ✅ | not benchmarked |
| Pipeline, ColumnTransformer, FeatureUnion, TransformedTargetRegressor | ✅ | ✅ | – |

### Model selection and AutoML

| Algorithm | DSML | scikit-learn | Optuna / others |
|---|---|---|---|
| KFold, StratifiedKFold, GroupKFold, RepeatedKFold, ShuffleSplit, TimeSeriesSplit, LeaveOneOut, LeaveOneGroupOut | ✅ | ✅ | – |
| GridSearchCV, RandomizedSearchCV, HalvingGridSearchCV | ✅ | ✅ | – |
| Bayesian optimisation (Gaussian process) | ✅ | ➖ | scikit-optimize |
| TPE optimiser, BOHB-style TPE with successive halving | ✅ | ➖ | Optuna |
| AutoML (search, leaderboard, report) | ✅ | ➖ | auto-sklearn, FLAML |

### Data I/O (DSML vs pyarrow)

| Operation | DSML | pyarrow |
|---|---|---|
| read_csv + to_matrix, 1M rows | 0.90 s | **0.72 s** |
| read_parquet + to_matrix, 1M rows | **0.49 s** | 0.60 s |

## 2. Beyond scikit-learn: the other crates

None of these have been benchmarked against the specialist libraries listed.

| Crate | Algorithms | Closest established libraries |
|---|---|---|
| `dsml-deep` | MLP classifier and regressor, Linear, Conv2d, LSTM, GRU, multi-head attention, Transformer block, Embedding, BatchNorm, LayerNorm; SGD, Adam, Adagrad, RMSprop optimisers; LR schedules, early stopping | PyTorch, Keras |
| `dsml-tensor` | Tensor with tape-based automatic differentiation | PyTorch autograd, JAX |
| `dsml-vision` | CNN classifier, U-Net, DETR detector, grid detector, instance segmenter, augmentation | torchvision |
| `dsml-nlp` | BPE and WordPiece tokenizers, Word2Vec, BM25, LDA topic model, perceptron POS tagger, sentiment, text classifier | Hugging Face tokenizers, gensim, spaCy |
| `dsml-llm` | GPT model with training, KV cache, LoRA, weight quantisation, sampling, guardrails, retriever and vector store (RAG), hashing embedder | Hugging Face Transformers, llama.cpp, FAISS |
| `dsml-generative` | GAN, VAE, DDPM diffusion, n-gram language model | PyTorch ecosystems |
| `dsml-audio` | Mel spectrograms, CTC speech recognizer, n-gram LM | librosa, torchaudio |
| `dsml-multimodal` | Dual encoder (CLIP-style) | OpenCLIP |
| `dsml-graph` | GCN (graph convolutional network) | PyTorch Geometric, DGL |
| `dsml-rl` | DQN, PPO, A2C, SAC, REINFORCE, tabular TD, bandits, CEM planner, Dyna and model-based RL; CartPole, Pendulum, GridWorld and PointMass environments | Stable-Baselines3, Gymnasium |
| `dsml-timeseries` | ARIMA, Holt-Winters, seasonal decomposition, ADF test, lag forecaster | statsmodels, sktime |
| `dsml-probabilistic` | Gaussian process regression, Bayesian linear regression, HMM, Kalman filter, conformal prediction (classifier and regressor), A/B testing | GPyTorch, hmmlearn, MAPIE, statsmodels |
| `dsml-numerical` | Distributions (normal, Student t, χ², F, gamma, beta, …), statistical tests, SVD, optimisers, dual numbers | SciPy |
| `dsml-optimization` | INT8 / INT4 quantisation, expression simplification, kernels | ONNX Runtime, TensorRT |
| `dsml-evaluation` | Metrics, drift monitoring (PSI and per-feature drift, Page-Hinkley), fairness group rates, calibration reliability | Evidently, Fairlearn |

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
* **Speed:** of the 18 measured comparisons, DSML is faster in 14. It is about equal in 3 (GaussianNB, PCA,
  StandardScaler) and slower in 1 (CSV reading against pyarrow, by 1.25×).
* **Accuracy:** in every measured case DSML matches its competitors to the third decimal, or is within
  run-to-run variance.
* **Not yet measured:** most of the classic estimators and all of the deep-learning, vision, NLP, LLM and RL
  crates have no benchmark against PyTorch, Hugging Face or Stable-Baselines3. GPU histograms work but are
  not faster than 12 CPU threads yet.
