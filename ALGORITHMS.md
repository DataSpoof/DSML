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
| Lasso | regression | ✅ | ✅ | ➖ | ➖ | 0.343 s vs 0.307 s (about equal) |
| ElasticNet | regression | ✅ | ✅ | ➖ | ➖ | 0.308 s vs 0.334 s (about equal) |
| BayesianRidge | regression | ✅ | ✅ | ➖ | ➖ | **0.193 s vs 0.787 s (4.1× faster)** |
| HuberRegressor | robust regression | ✅ | ✅ | ➖ | ➖ | 0.377 s vs 0.340 s (about equal) at 200,000 rows |
| QuantileRegressor | quantile regression | ✅ | ✅ | ➖ | ➖ | **0.828 s vs 29.6 s (35.8× faster)** at 20,000 rows |
| RANSACRegressor | robust regression | ✅ | ✅ | ➖ | ➖ | **0.691 s vs 0.852 s (1.2× faster)** at 200,000 rows; R² 0.675 vs 0.703 (random subsets) |
| TheilSenRegressor | robust regression | ✅ | ✅ | ➖ | ➖ | **0.081 s vs 3.07 s (37.8× faster)** at 10,000 rows; R² 0.774 vs 0.786 |
| PoissonRegressor / GammaRegressor / TweedieRegressor | GLM | ✅ | ✅ | ➖ | ➖ | Poisson: **0.096 s vs 0.199 s (2.1× faster)**; Gamma: **0.115 s vs 0.202 s (1.8× faster)** |
| SGDRegressor / SGDClassifier | online linear | ✅ | ✅ | ➖ | ➖ | regressor: **0.979 s vs 1.71 s (1.7× faster)**; classifier: **0.981 s vs 2.16 s (2.2× faster)** |
| LogisticRegression | classification | ✅ | ✅ | ➖ | ➖ | **0.24 s vs 0.40 s (1.7× faster)**, same accuracy |
| LinearSVC | classification | ✅ | ✅ | ➖ | ➖ | **0.29 s vs 1.71 s (5.9× faster)** |

### Trees and ensembles

| Algorithm | Task | DSML | scikit-learn | LightGBM | XGBoost | Measured |
|---|---|---|---|---|---|---|
| DecisionTreeClassifier / Regressor | both | ✅ (exact + histogram) | ✅ | ➖ | ➖ | **8.7 s vs 45.4 s (5.2× faster)** |
| RandomForestClassifier | classification | ✅ | ✅ | ✅ (rf mode) | ✅ (rf mode) | **25.7 s vs 70.8 s (2.8×)** vs scikit-learn |
| RandomForestRegressor | regression | ✅ | ✅ | ✅ | ✅ | **22.4 s vs 96.5 s (4.3×)** vs scikit-learn |
| ExtraTreesClassifier / Regressor | both | ✅ | ✅ | ✅ (extra_trees) | ➖ | classifier: **2.37 s vs 2.89 s (1.2× faster)** at 200,000 rows; regressor: **2.11 s vs 3.26 s (1.5× faster)** at 200,000 rows |
| AdaBoostClassifier / Regressor | both | ✅ | ✅ | ➖ | ➖ | classifier: **0.745 s vs 28.3 s (37.9× faster)** at 200,000 rows; regressor: **1.91 s vs 40.5 s (21.2× faster)** at 200,000 rows |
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
| NearestNeighbors, NearestCentroid | search / classification | ✅ | ✅ | NearestCentroid: **0.063 s vs 0.384 s (6.1× faster)**; NearestNeighbors not benchmarked |
| GaussianNB | classification | ✅ | ✅ | 0.48 s vs 0.46 s (about equal) |
| MultinomialNB, ComplementNB, BernoulliNB, CategoricalNB | classification | ✅ | ✅ | Multinomial: **0.137 s vs 0.172 s (1.3× faster)**; Complement: **0.108 s vs 0.185 s (1.7× faster)**; Bernoulli: **0.103 s vs 0.484 s (4.7× faster)**; Categorical: **0.191 s vs 0.603 s (3.2× faster)** |
| LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis | classification | ✅ | ✅ | LDA: **0.361 s vs 1.24 s (3.4× faster)**; QDA: **0.207 s vs 1.16 s (5.6× faster)** |
| SVC, SVR (kernel SVM) | both | ✅ | ✅ | SVC: **3.29 s vs 9.75 s (3.0× faster)** at 20,000 rows; SVR: **8.24 s vs 24.1 s (2.9× faster)** at 20,000 rows |
| OneClassSVM | novelty detection | ✅ | ✅ | **0.492 s vs 1.14 s (2.3× faster)** at 20,000 rows |

### Clustering

| Algorithm | DSML | scikit-learn | Measured |
|---|---|---|---|
| KMeans (Lloyd, Elkan, Hamerly) | ✅ | ✅ (Lloyd, Elkan) | **1.79 s vs 3.09 s (1.7×)** |
| MiniBatchKMeans | ✅ | ✅ | **0.27 s vs 4.15 s (15×)** |
| DBSCAN, HDBSCAN, OPTICS | ✅ | ✅ | DBSCAN: **0.268 s vs 0.520 s (1.9× faster)** at 20,000 rows; HDBSCAN: 4.52 s vs 4.83 s (about equal) at 20,000 rows; OPTICS: **0.036 s vs 32.9 s (904.2× faster)** at 2,000 rows |
| AgglomerativeClustering, BIRCH | ✅ | ✅ | Agglomerative: 14.7 s vs 14.6 s (about equal) at 20,000 rows; Birch: **59.8 s vs 269.4 s (4.5× faster)** at 200,000 rows |
| MeanShift, AffinityPropagation, SpectralClustering | ✅ | ✅ | MeanShift: **0.095 s vs 6.83 s (71.6× faster)** at 3,000 rows; AffinityPropagation: **2.41 s vs 9.87 s (4.1× faster)** at 3,000 rows; Spectral: **2.33 s vs 3.30 s (1.4× faster)** at 5,000 rows |
| GaussianMixture | ✅ | ✅ | **1.59 s vs 9.63 s (6.0× faster)**, same ARI |

### Decomposition and manifold learning

| Algorithm | DSML | scikit-learn | Measured |
|---|---|---|---|
| PCA | ✅ | ✅ | 0.14 s vs 0.18 s (1.3× faster) |
| IncrementalPCA, KernelPCA, TruncatedSVD | ✅ | ✅ | IncrementalPCA: **0.239 s vs 0.761 s (3.2× faster)**; KernelPCA: **6.11 s vs 8.51 s (1.4× faster)** at 5,000 rows; TruncatedSVD: **0.562 s vs 3.17 s (5.6× faster)** |
| NMF, FastICA, FactorAnalysis | ✅ | ✅ | NMF: **0.766 s vs 4.08 s (5.3× faster)** at 200,000 rows; FastICA: **5.70 s vs 8.22 s (1.4× faster)** at 200,000 rows; FactorAnalysis: **0.045 s vs 22.3 s (500.5× faster)** at 200,000 rows |
| t-SNE (exact, Barnes–Hut) | ✅ | ✅ | **4.85 s vs 10.7 s (2.2× faster)** at 3,000 rows (exact); Barnes–Hut on both sides: **22.0 s vs 93.2 s (4.2× faster)** at 20,000 rows |

### Anomaly detection, semi-supervised learning, calibration

| Algorithm | DSML | scikit-learn | Measured |
|---|---|---|---|
| IsolationForest, LocalOutlierFactor, EllipticEnvelope | ✅ | ✅ | IsolationForest: **0.016 s vs 0.305 s (19.1× faster)** at 200,000 rows; LOF: **0.513 s vs 1.39 s (2.7× faster)** at 50,000 rows; EllipticEnvelope: **33.3 s vs 40.2 s (1.2× faster)** at 200,000 rows |
| LabelPropagation, LabelSpreading, SelfTrainingClassifier | ✅ | ✅ | LabelPropagation: **0.152 s vs 0.870 s (5.7× faster)** at 5,000 rows; LabelSpreading: **0.159 s vs 1.26 s (8.0× faster)** at 5,000 rows; SelfTraining: **0.333 s vs 0.571 s (1.7× faster)** |
| CalibratedClassifierCV, IsotonicRegression | ✅ | ✅ | IsotonicRegression: 0.169 s vs 0.158 s (about equal); CalibratedClassifierCV: 0.196 s vs 0.238 s (about equal) |
| OneVsRest, OneVsOne, MultiOutputRegressor | ✅ | ✅ | OneVsRest **3.9× faster**; OneVsOne **3.8× faster**; MultiOutputRegressor not benchmarked |

### Preprocessing, feature engineering and text

| Group | DSML | scikit-learn | Measured |
|---|---|---|---|
| Scalers: Standard, MinMax, MaxAbs, Robust, Normalizer | ✅ | ✅ | Standard 0.34 s vs 0.36 s (about equal); MinMax: **0.113 s vs 0.201 s (1.8× faster)**; MaxAbs: **0.028 s vs 0.174 s (6.2× faster)**; Robust: **0.278 s vs 0.988 s (3.6× faster)**; Normalizer: **0.063 s vs 0.152 s (2.4× faster)** |
| Encoders: OneHot, Ordinal, Label, Target | ✅ | ✅ | OneHot: **1.22 s vs 1.53 s (1.3× faster)**; Target: **1.22 s vs 1.89 s (1.5× faster)** |
| Imputers: Simple, KNN, Iterative; MissingIndicator | ✅ | ✅ | Simple: **0.263 s vs 0.456 s (1.7× faster)**; KNN: **0.622 s vs 21.3 s (34× faster)** at 20,000 rows; Iterative: **1.19 s vs 6.36 s (5.3× faster)** at 200,000 rows; MissingIndicator: **0.023 s vs 0.121 s (5.3× faster)** |
| Power, Quantile, Polynomial, KBinsDiscretizer, Binarizer, FunctionTransformer | ✅ | ✅ | Power: **7.11 s vs 19.0 s (2.7× faster)**; Quantile: **2.15 s vs 2.65 s (1.2× faster)**; Polynomial: **0.149 s vs 0.371 s (2.5× faster)** at 200,000 rows; KBins: **1.05 s vs 1.36 s (1.3× faster)**; Binarizer: **0.033 s vs 0.405 s (12.1× faster)** |
| Feature selection: VarianceThreshold, SelectKBest, RFE, RFECV, SelectFromModel, SequentialFeatureSelector | ✅ | ✅ | VarianceThreshold: **0.275 s vs 0.481 s (1.7× faster)**; SelectKBest: **0.072 s vs 0.369 s (5.1× faster)**; RFE: **0.165 s vs 0.287 s (1.7× faster)** at 50,000 rows |
| Text: CountVectorizer, TfidfVectorizer, HashingVectorizer | ✅ | ✅ | **2.3×, 1.8× and 2.8× faster** (20,000 documents) |
| Pipeline, ColumnTransformer, FeatureUnion, TransformedTargetRegressor | ✅ | ✅ | – |

### Model selection and AutoML

| Algorithm | DSML | scikit-learn | Optuna / others |
|---|---|---|---|
| KFold, StratifiedKFold, GroupKFold, RepeatedKFold, ShuffleSplit, TimeSeriesSplit, LeaveOneOut, LeaveOneGroupOut | ✅ | ✅ | – |
| GridSearchCV, RandomizedSearchCV, HalvingGridSearchCV | ✅ | ✅ | – (GridSearchCV **4.0× faster**, cross_val_score **4.3× faster**) |
| Bayesian optimisation (Gaussian process) | ✅ | ➖ | Optuna GPSampler: DSML **43.7× faster**, same optimum |
| TPE optimiser, BOHB-style TPE with successive halving | ✅ | ➖ | Optuna TPE: DSML **1.8× faster**, same optimum |
| AutoML (search, leaderboard, report) | ✅ | ➖ | auto-sklearn, FLAML |

### Data I/O (DSML vs pyarrow)

| Operation | DSML | pyarrow |
|---|---|---|
| read_csv, 1M rows | 0.27 s | 0.31 s (about equal) |
| read_csv + to_matrix, 1M rows | **0.30 s** | 0.63 s |
| read_parquet + to_matrix, 1M rows | **0.49 s** | 0.60 s |

## 2. Beyond scikit-learn: the other crates

Measured against the specialist libraries in
[BENCHMARKS.md](BENCHMARKS.md#beyond-scikit-learn-every-other-domain-2026-12-29) (`release`
build, 12 threads). "Faster" and "slower" are wall-time ratios; ratios under 1.5× count as about
equal. Scores match unless the benchmark notes explain a different definition.

| Crate | Algorithms | Compared with | Measured (DSML vs reference) |
|---|---|---|---|
| `dsml-deep` | MLP classifier and regressor, Linear, Conv2d, LSTM, GRU, multi-head attention, Transformer block, Embedding, BatchNorm, LayerNorm; SGD, Adam, Adagrad, RMSprop optimisers; LR schedules, early stopping | PyTorch, Keras | MLP **1.5× faster**; CNN about equal; LSTM about equal; GRU **5.3× faster**; Transformer about equal; VAE **2.3× faster**; `MLPClassifier` (vs scikit-learn) **1.9× faster** |
| `dsml-tensor` | Tensor with tape-based automatic differentiation, sparse × dense products | PyTorch autograd, JAX | 1024² matmul + backward about equal |
| `dsml-vision` | CNN classifier, U-Net, DETR detector, grid detector, instance segmenter, augmentation; filters, HOG, Harris, Otsu, connected components; PNG and JPEG codecs | scikit-image, torchvision, Pillow | filters and features **2.9–36× faster**; NMS **2.9× faster**; PNG decode about equal; JPEG decode **1.8× faster**; PNG encode about equal; JPEG encode about equal |
| `dsml-nlp` | BPE and WordPiece tokenizers, Word2Vec, BM25, LDA topic model, perceptron POS tagger, sentiment, text classifier | Hugging Face tokenizers, gensim, rank_bm25, scikit-learn | BPE training **2.2× faster**; BPE encoding **2.4× faster**; WordPiece training **2.3× faster**; BM25 **13.9× faster**; LDA **4.8× faster**; Word2Vec about equal; TF-IDF text classifier about equal |
| `dsml-llm` | GPT model with training, KV cache, LoRA, weight quantisation, sampling, guardrails, retriever and vector store (RAG), hashing embedder, flash attention | Hugging Face Transformers, PyTorch, FAISS | generation with KV cache **8.1× faster**; GPT training about equal; attention about equal; flat vector search about equal |
| `dsml-generative` | GAN, VAE, DDPM diffusion, n-gram language model | PyTorch ecosystems | VAE **2.3× faster** (see `dsml-deep`) |
| `dsml-audio` | Mel spectrograms, MFCC, resampling, WAV and FLAC readers, CTC speech recognizer, n-gram LM | librosa, soundfile, SciPy | power spectrogram **3.3× faster**; WAV read **185.0× faster**; log-mel **4.3× faster**; MFCC **4.6× faster**; resampling about equal; FLAC read about equal |
| `dsml-multimodal` | Dual encoder (CLIP-style) | OpenCLIP | not benchmarked |
| `dsml-graph` | GCN; PageRank, Dijkstra, MST, betweenness and closeness centrality, clustering coefficient, Louvain, label propagation, Floyd–Warshall | networkx, PyTorch Geometric | **2.4–33× faster** than networkx; Louvain 5.2 s where networkx did not finish in 600 s; GCN about equal to dense PyTorch |
| `dsml-rl` | 77 algorithms, [listed below](#reinforcement-learning-algorithms); CartPole, MountainCar, Pendulum, FrozenLake, CliffWalking and other environments | Stable-Baselines3, Gymnasium | DQN **7.6×**, PPO **37×**, A2C **51× faster** on CartPole; DDPG **6.4×**, TD3 **6.9× faster** on Pendulum; averaged over many seeds, DQN returns 182 (one reference run: 195), A2C 133 (10) |
| `dsml-timeseries` | ARIMA, auto-ARIMA, Holt-Winters, seasonal decomposition, ADF test, ACF, PACF, lag forecaster | statsmodels, sktime | up to **129× faster**: ARIMA **59×**, Holt-Winters **129×**, auto-ARIMA **20×** |
| `dsml-probabilistic` | Gaussian process regression, Bayesian linear regression, HMM, Kalman filter, conformal prediction (classifier and regressor), A/B testing | scikit-learn, hmmlearn, MAPIE | HMM fit **4.0× faster**; Viterbi **2.4× faster**; conformal regression **4.2× faster**; Gaussian process about equal; with fitted length scale about equal |
| `dsml-numerical` | Distributions (normal, Student t, χ², F, gamma, beta, …), statistical tests, linear algebra (LU, QR, Cholesky, SVD, eigh), FFT, optimisers, dual numbers | NumPy, SciPy | t-test **2.6× faster**; KS test **11.4× faster**; L-BFGS **4.7× faster**; Nelder–Mead **81.5× faster**; Solve about equal; Inverse about equal; Cholesky **1.5× faster**; Eigh about equal; SVD **1.8× faster**; QR **2.7× faster**; FFT **1.6× faster** |
| `dsml-optimization` | INT8 / INT4 quantisation, expression simplification, kernels | ONNX Runtime, TensorRT | not benchmarked |
| `dsml-evaluation` | Metrics, drift monitoring (PSI and per-feature drift, Page-Hinkley), fairness group rates, calibration reliability | scikit-learn, Evidently, Fairlearn | metrics **1.6–12× faster** (ROC AUC, log loss, F1, ARI, silhouette) |

### Reinforcement learning algorithms

| Family | Algorithms |
|---|---|
| Bandits | ε-greedy, UCB1, Thompson sampling, softmax, gradient bandit, KL-UCB, EXP3, LinUCB, linear Thompson sampling |
| Planning | value iteration, policy iteration, modified policy iteration, prioritized sweeping, Monte Carlo tree search |
| Tabular and linear | Q-learning, SARSA, Monte Carlo control, TD(λ), expected SARSA, double Q-learning, n-step SARSA, SARSA(λ), Watkins's Q(λ), LSPI |
| Deep Q-learning | DQN; double, dueling, prioritized, n-step and noisy DQN; C51, QR-DQN, IQN, Rainbow, DRQN |
| Policy gradient | REINFORCE, A2C, PPO, natural policy gradient, TRPO, A3C, PPO for continuous actions, recurrent PPO, IMPALA, discrete SAC |
| Continuous control | SAC, DDPG, TD3, TQC, REDQ |
| Evolutionary | evolution strategies, CMA-ES, augmented random search |
| Model-based | Dyna-Q, cross-entropy planning with learned dynamics, PETS, MBPO, Dreamer, AlphaZero, MuZero |
| Offline and imitation | BCQ, CQL, IQL, TD3+BC, AWAC, Decision Transformer, behaviour cloning, DAgger, GAIL |
| Exploration and goals | hindsight experience replay, random network distillation, curiosity (ICM) |
| Multi-agent | independent Q-learning, VDN, QMIX, MADDPG, MAPPO |

Every one has a test that it solves a small problem or clearly beats random play. Only DQN, PPO, A2C, DDPG and TD3
have been timed against another library, and none has been tried on large tasks such as Atari or MuJoCo.
Dreamer, AlphaZero and MuZero are compact versions for small problems with vector observations.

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
* **Speed:** of the 87 measured classical comparisons, DSML is faster in 79, about equal in 8 and slower
  in none. See
  [BENCHMARKS.md](BENCHMARKS.md#every-other-classical-algorithm-2026-12-29). Of the 101 workloads in the other
  domains, DSML is faster in 75, about equal in 26 and slower in none. See
  [BENCHMARKS.md](BENCHMARKS.md#beyond-scikit-learn-every-other-domain-2026-12-29).
* **Accuracy:** in almost every measured case DSML matches its competitors to the third decimal, or is within
  run-to-run variance. The exceptions draw different random subsets or bins: RANSAC (R² 0.675 vs 0.703),
  Theil-Sen (0.774 vs 0.786) and GradientBoostingRegressor (0.770 vs 0.778, histogram splits).
* **Not yet measured:** MultiOutputRegressor, NearestNeighbors as a search index, the multimodal dual
  encoder, the quantisation kernels, and all reinforcement learning except DQN, PPO, A2C, DDPG and TD3. GPU histograms work but are not faster than 12 CPU threads yet.
