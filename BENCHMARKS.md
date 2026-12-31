# Benchmarks

These numbers are **measured, not projected**. There are two benchmarks:

* **DSML compared with scikit-learn.** Run `python scripts/bench_vs_sklearn.py`. It runs the Rust example
  `bench_vs_sklearn`, which writes the datasets as `.npy` and times DSML, then times scikit-learn on the
  same files with the same hyper-parameters.
* **DSML alone.** Run `cargo run --release -p dsml --example bench`.

Both report medians: 3 fits, 5 batch predictions, and 201 single-row predictions. Timing uses
`std::time::Instant` in Rust and `time.perf_counter` in Python.

## Machine

| | |
|---|---|
| CPU | Intel Core i7-10750H @ 2.60 GHz (6 cores / 12 threads) |
| RAM | 16 GB |
| OS | Windows 11 Home (10.0.26200) |
| Toolchain | rustc 1.97.0, `--release` (opt-level 3), no `target-cpu=native` |
| Python side | scikit-learn 1.10.0, NumPy 2.5.4, Python 3.13.14 |
| Date | 2026-12-29 for the comparison with scikit-learn below; 2026-12-15 for the tables "from Python" and "DSML alone" |

## DSML compared with scikit-learn

Both libraries use the same data:
* classification and regression sets with 10,000 training rows, 2,000 test rows and 20 features;
* for SVC, 2,000 training rows and 500 test rows.

Settings:
* **scikit-learn:** uses all cores where it can (`n_jobs=-1`; OpenMP in HistGradientBoosting and KMeans; multithreaded
  BLAS). For single-row predictions it uses `n_jobs=1`, which is its fastest setting for one row.
* **DSML:** uses all cores in its parallel estimators.

Times are in milliseconds (ms) or microseconds (µs), and the score is accuracy or R² on the test set.

| task | DSML fit (ms) | sklearn fit (ms) | DSML fit is | DSML 1-row predict (µs) | sklearn 1-row predict (µs) | DSML 1-row predict is | DSML batch predict (ms) | sklearn batch predict (ms) | DSML batch predict is | score DSML / sklearn |
|---|---|---|---|---|---|---|---|---|---|---|
| LogisticRegression | 4.2 | 10.7 | **2.5× faster** | 0.50 | 163 | **326.2× faster** | 0.19 | 0.23 | **1.2× faster** | 0.844 / 0.844 |
| GaussianNB | 1.9 | 2.9 | **1.5× faster** | 0.50 | 151 | **302.0× faster** | 0.10 | 0.52 | **5.2× faster** | 0.839 / 0.839 |
| KNeighborsClassifier | 0.59 | 0.89 | **1.5× faster** | 54.1 | 717 | **13.3× faster** | 9.6 | 28.3 | **2.9× faster** | 0.802 / 0.802 |
| DecisionTreeClassifier | 60.7 | 212 | **3.5× faster** | 0.10 | 113 | **1129.0× faster** | 0.19 | 0.55 | **2.9× faster** | 0.779 / 0.763 |
| RandomForestClassifier | 222 | 670 | **3.0× faster** | 11.2 | 6413 | **572.6× faster** | 5.3 | 26.6 | **5.1× faster** | 0.841 / 0.840 |
| GradientBoostingClassifier | 334 | 4810 | **14.4× faster** | 1.6 | 252 | **157.6× faster** | 1.1 | 2.7 | **2.4× faster** | 0.843 / 0.843 |
| HistGradientBoostingClassifier | 146 | 317 | **2.2× faster** | 4.9 | 1714 | **349.9× faster** | 1.8 | 3.7 | **2.1× faster** | 0.839 / 0.841 |
| SVC | 48.2 | 74.5 | **1.5× faster** | 13.0 | 244 | **18.8× faster** | 1.7 | 48.8 | **28.5× faster** | 0.834 / 0.834 |
| LinearRegression | 1.2 | 4.1 | **3.5× faster** | 0.20 | 84.3 | **421.5× faster** | 0.03 | 0.13 | **4.4× faster** | 1.000 / 1.000 |
| Ridge | 1.1 | 2.1 | **2.0× faster** | 0.20 | 85.3 | **426.5× faster** | 0.03 | 0.14 | **4.5× faster** | 1.000 / 1.000 |
| RandomForestRegressor | 958 | 1845 | **1.9× faster** | 12.6 | 6929 | **549.9× faster** | 8.2 | 37.1 | **4.5× faster** | 0.849 / 0.846 |
| KMeans | 139 | 400 | **2.9× faster** | – | – | – | – | – | – | – |
| PCA | 1.5 | 1.9 | **1.2× faster** | – | – | – | – | – | – | – |
| StandardScaler | 1.3 | 3.0 | **2.4× faster** | – | – | – | – | – | – | – |
| matmul 512x512 | 2.4 | 2.3 | about equal | – | – | – | – | – | – | – |

Each value is the fastest of four runs of the script. The machine was in normal use (15–35% load from other
programs), so treat ratios under 1.5× as a tie: PCA ranged from 1.51 to 2.88 ms (scikit-learn 1.89 to 2.84), and the
512 × 512 product from 2.4 to 4.2 ms (NumPy 2.35 to 2.53).

In the first version of this table (2026-12-15) eight fits were slower than scikit-learn. Work on large datasets had
already fixed LogisticRegression, SVC and Ridge. The [fifth round](#fifth-optimisation-round-2026-12-29) fixed the rest.

DSML called **from Python** through `dsml_native` (`predict_buffer` on one NumPy row) takes the following time per
single-row prediction, compared with scikit-learn's time per row (both measured on 2026-12-15):

| model | DSML from Python (µs) | scikit-learn (µs) |
|---|---|---|
| LogisticRegression | 1.0 | 157 |
| RandomForestClassifier | 16.1 | 9712 |
| HistGradientBoostingClassifier | 4.4 | 2085 |
| Ridge | 0.6 | 166 |

## DSML alone (v0.1.0)

Prediction is timed on the full 10,000-row training matrix.

| task                               | data         | fit (ms)   | predict (ms) |
|------------------------------------|--------------|------------|--------------|
| LogisticRegression                 |  10000 × 20  |       19.2 |       1.02 |
| DecisionTreeClassifier             |  10000 × 20  |      213.2 |       1.00 |
| RandomForestClassifier             |  10000 × 20  |      587.1 |      21.78 |
| HistGradientBoostingClassifier     |  10000 × 20  |      514.4 |      42.42 |
| GaussianNB                         |  10000 × 20  |        1.9 |       3.31 |
| KNeighborsClassifier               |  10000 × 20  |       18.4 |     789.88 |
| LinearRegression                   |  10000 × 20  |       40.3 |       0.21 |
| Ridge                              |  10000 × 20  |        1.8 |       0.24 |
| RandomForestRegressor              |  10000 × 20  |     1836.7 |      55.36 |
| matmul f64                         | 512 × 512    |        8.3 |            – |
| KMeans (k=8)                       | 10000 × 10   |      108.4 |            – |

## Large datasets

Run `python scripts/bench_large.py --rows 1000000 --libs dsml,sklearn`. It generates 1,000,000 training rows
× 20 features and 100,000 test rows, then runs each job in its own process and records wall time and peak
memory. LightGBM and XGBoost are included when they are installed (see the boosting table below).
Measured on 2026-12-18 on the machine above, with the `dev-opt` profile, while the machine was under other load.
`GradientBoostingClassifier` was left out because scikit-learn takes about 10 minutes for it at this size.
At 200,000 rows DSML fitted it in 3.3 s and scikit-learn in 120.5 s.

| model | DSML fit (s) | sklearn fit (s) | DSML fit is | DSML / sklearn predict (s) | score DSML / sklearn | peak MB DSML / sklearn |
|---|---|---|---|---|---|---|
| DecisionTreeClassifier | 8.68 | 45.41 | **5.2× faster** | 0.027 / 0.047 | 0.719 / 0.722 | 309 / 443 |
| RandomForestClassifier (50 trees) | 25.67 | 70.80 | **2.8× faster** | 0.446 / 0.395 | 0.797 / 0.798 | 1066 / 1726 |
| HistGradientBoostingClassifier | 5.13 | 9.04 | **1.8× faster** | 0.113 / 0.182 | 0.813 / 0.812 | 309 / 371 |
| HistGradientBoostingRegressor | 4.25 | 5.62 | **1.3× faster** | 0.100 / 0.178 | 0.965 / 0.965 | 309 / 359 |
| RandomForestRegressor (20 trees) | 22.42 | 96.48 | **4.3× faster** | 0.112 / 0.115 | 0.910 / 0.910 | 639 / 889 |
| LinearSVC | 0.29 | 1.71 | **5.9× faster** | 0.011 / 0.005 | 0.786 / 0.786 | 309 / 746 |
| LogisticRegression | 1.12 | 0.65 | 1.7× slower | 0.015 / 0.004 | 0.786 / 0.786 | 309 / 338 |
| GaussianNB | 0.48 | 0.46 | about equal | 0.043 / 0.046 | 0.787 / 0.787 | 309 / 476 |
| KNeighborsClassifier (2,000 queries) | 0.08 | 0.09 | about equal | 2.49 / 2.38 | 0.727 / 0.727 | 515 / 351 |
| LinearRegression | 0.61 | 0.48 | 1.3× slower | 0.004 / 0.003 | 0.788 / 0.788 | 509 / 631 |
| Ridge | 0.21 | 0.27 | 1.3× faster | 0.003 / 0.003 | 0.788 / 0.788 | 309 / 464 |
| KMeans (k=8) | 1.79 | 3.09 | **1.7× faster** | – | – | 309 / 550 |
| MiniBatchKMeans | 0.27 | 4.15 | **15× faster** | – | – | 309 / 338 |
| StandardScaler | 0.34 | 0.36 | about equal | – | – | 309 / 476 |
| PCA (10 components) | 0.19 | 0.18 | about equal | – | – | 410 / 459 |
| read_csv (vs pyarrow) | 2.49 | 0.78 | 3.2× slower | – | – | 1094 / 1003 |
| read_parquet (vs pyarrow) | 0.68 | 0.67 | about equal | – | – | 406 / 675 |

At 200,000 rows, changes in this release moved DSML as follows:
* HistGradientBoostingClassifier fit: 6.99 s → about 2 s.
* KMeans: 1.80 s → 0.45 s.
* LinearSVC: 1.60 s → 0.07 s.
* KNN predict: 1.29 s and 916 MB → about 0.8 s and 120 MB.
* read_csv: 6.36 s → 0.43 s.
* read_parquet: 0.33 s → 0.12 s.

Large f64 GEMM went from 74 to 141 GFLOP/s, and f32 from 40 to 256 GFLOP/s.

### Gradient boosting against LightGBM and XGBoost

Same 1M-row data and comparable settings: 100 trees, 31 leaves, learning rate 0.1, histogram method, all
cores. DSML was built in `release`. Versions: LightGBM 4.7.0, XGBoost 3.4.1, scikit-learn 1.10.0.
Measured on 2026-12-18 on a quiet machine.

| model | library | fit (s) | predict 100k rows (s) | score | peak MB |
|---|---|---|---|---|---|
| HistGradientBoostingClassifier | **DSML** | **5.13** | 0.113 | 0.8127 | **309** |
| | scikit-learn | 9.04 | 0.182 | 0.8124 | 371 |
| | LightGBM | 6.69 | 0.235 | 0.8128 | 396 |
| | XGBoost | 5.82 | 0.082 | 0.8123 | 408 |
| HistGradientBoostingRegressor | **DSML** | **4.25** | 0.100 | 0.9650 | **309** |
| | scikit-learn | 5.62 | 0.178 | 0.9653 | 359 |
| | LightGBM | 5.46 | 0.200 | 0.9659 | 388 |
| | XGBoost | 6.11 | 0.078 | 0.9671 | 408 |

A repeat run gave the following fit times:

| model | DSML (s) | scikit-learn (s) | LightGBM (s) | XGBoost (s) |
|---|---|---|---|---|
| HistGradientBoostingClassifier | 4.83 | 8.50 | 6.18 | 6.30 |
| HistGradientBoostingRegressor | 4.01 | 5.78 | 5.49 | 5.78 |

Conclusions:
* **Training:** DSML is the fastest of the four on this dense data, 1.2–1.4× faster than LightGBM and XGBoost.
  Before this round of optimisation DSML took 8.1 s and 7.1 s, and was the slowest.
* **Prediction:** DSML is about 2× faster than LightGBM; XGBoost is fastest.
* **Memory:** DSML uses the least.
* **Accuracy:** all four agree to the third decimal.

This benchmark does not exercise LightGBM's strengths on sparse, one-hot or categorical data (exclusive feature
bundling, native categorical splits). The training speed-up came from these changes:
* `f32` partial histograms (one vector add per update);
* software prefetch for sparse leaves;
* double-buffered row partitioning;
* lock-free in-place updates of gradients and scores;
* a worker pool that spins briefly instead of sleeping between rounds.

For data that does not fit in memory as `f64`, `HistGradientBoosting*::fit_stream` trains from re-openable
chunk iterators and keeps 1 byte per cell. `fit_distributed` trains on row shards across processes or
machines, with a histogram all-reduce per tree node.

### Second optimisation round (2026-12-19)

All runs below use the `release` build on the machine above while it was quiet. Library versions are the
same as in the boosting table.

**1,000,000 rows × 20 features: the models where DSML trailed before.** The "before" column is from the
table above.

| model | DSML before (s) | DSML now (s) | scikit-learn / pyarrow (s) | LightGBM (s) | XGBoost (s) |
|---|---|---|---|---|---|
| LogisticRegression fit | 1.12 | **0.24** | 0.40 | – | – |
| LinearRegression fit | 0.61 | **0.12** | 0.54 | – | – |
| KNeighborsClassifier predict (2,000 queries) | 2.49 | **1.25** | 2.07 | – | – |
| read_csv + to_matrix | 2.49 | 0.90 | **0.72** (pyarrow) | – | – |
| read_parquet + to_matrix | 0.68 | **0.49** | 0.60 (pyarrow) | – | – |
| HistGradientBoostingClassifier fit | 5.13 | **4.23** | 7.73 | 5.47 | 5.12 |
| HistGradientBoostingClassifier predict (100k rows) | 0.113 | 0.076 | 0.162 | 0.180 | **0.051** |
| HistGradientBoostingRegressor fit | 4.25 | **3.57** | 5.05 | 4.51 | 4.84 |

Scores are unchanged: LogisticRegression 0.7858, LinearRegression 0.7877, KNN 0.7265, boosting
0.8127 / 0.9650. DSML still trails pyarrow's CSV reader by about 1.25× and XGBoost's boosting prediction by
about 1.5×. (The CSV reader has since caught up; see the [fourth round](#fourth-optimisation-round-2026-12-29).)

**Wide data: 200,000 rows × 200 features**, HistGradientBoostingClassifier, 100 trees:

| library | fit (s) | predict 100k rows (s) | score | peak MB |
|---|---|---|---|---|
| **DSML** | **7.85** | 0.104 | 0.8227 | **616** |
| scikit-learn | 12.23 | 0.520 | 0.8240 | 669 |
| LightGBM | 10.99 | 0.196 | 0.8233 | 1115 |
| XGBoost | 15.35 | **0.083** | 0.8242 | 805 |

Before this round DSML took 13.4 s here, slower than LightGBM. The fix had two parts: histogram tasks now cover
several row blocks per feature group, so there is little serial merging, and split search runs on the worker pool.

**Sparse one-hot data:** 250,000 rows (200,000 for training), 50 categorical columns × 100 levels, which makes
5,000 sparse features. The commands are `cargo run --release -p dsml-learn --example bench_sparse -- 250000 50 100`
and the matching LightGBM script on a `scipy.sparse` CSR matrix.

| library | fit (s) | predict 50k rows (s) | accuracy |
|---|---|---|---|
| DSML `fit_sparse` (exclusive feature bundling) | 4.9–7.2 | **0.16** | **0.9260** |
| LightGBM (CSR input) | 6.9–7.2 | 0.20 | 0.9252 |

**GPU histograms** (`fit_with_backend` with `dsml_gpu::GpuHistBackend`, NVIDIA GTX 1650 over Vulkan). These
trees are identical to the CPU quantized path, but they are not faster on this machine:

| data | CPU, 12 threads (s) | GPU (s) |
|---|---|---|
| 1M × 20 | 5.3–6.5 | 6.5–7.3 |
| 200k × 200 | 7.7–11.8 | 11.9–12.9 |

The row lists and readbacks for each node cost more than the GPU saves in histogram work. Getting a real
speed-up needs row partitioning on the device as well. `bindings/dsml-gpu/examples/hist_bench.rs` measures
other hardware.

### Public datasets (2026-12-19)

`HistGradientBoostingClassifier` with 100 trees, 31 leaves, learning rate 0.1, histogram method and all cores. DSML
was built in `release`. The other libraries use the versions above. One core was busy with a background dataset
download during these runs. Fetch and convert the data with `scripts/fetch_datasets.py`, then run
`python scripts/bench_large.py --data target/datasets/<name> [--categorical]`.

**Higgs:** 10,500,000 training rows × 28 features; test set is the standard last 500,000 rows.

| library | fit (s) | predict 500k rows (s) | accuracy | peak MB |
|---|---|---|---|---|
| **DSML** | **57.8** | 0.65 | **0.7318** | 4489 |
| XGBoost | 69.6 | **0.36** | 0.7314 | 3691 |
| LightGBM | 95.6 | 1.09 | 0.7316 | 3473 |
| scikit-learn | 98.8 | 0.77 | 0.7311 | **3244** |

**Epsilon:** the first 100,000 rows of the LIBSVM `epsilon_normalized` training set × 2,000 dense features. The test
set is the first 25,000 rows of its test file.

| library | fit (s) | predict 25k rows (s) | accuracy | peak MB |
|---|---|---|---|---|
| **DSML** | **59.0** | **0.11** | 0.8283 | 3055 |
| LightGBM | 70.0 | 0.42 | 0.8303 | 5479 |
| scikit-learn | 77.7 | 0.24 | **0.8322** | **2540** |
| XGBoost | 116.3 | 0.13 | 0.8289 | 3412 |

DSML trains fastest here but has the lowest accuracy. The gap to scikit-learn (0.0039) is about 1.6 standard
errors on 25,000 test rows, so it may be noise, but it is not a win.

**Airline:** the 10M-row `train-10m.csv` and `test.csv` (100,000 rows) from the szilard/benchm-ml benchmark, predicting
departure delays over 15 minutes. The 8 features are month, day of month, day of week, departure time, carrier,
origin, destination and distance. Carrier, origin and destination are ranked by training frequency; ranks of 253
and above share one code.

| encoding | library | fit (s) | predict 100k rows (s) | accuracy |
|---|---|---|---|---|
| codes as numbers | **DSML** | **23.1–31.2** | **0.055** | **0.7991** |
| | scikit-learn | 44.6 | 0.104 | 0.7982 |
| | LightGBM | 45.1 | 0.214 | 0.7983 |
| | XGBoost | 49.9 | 0.071 | 0.7985 |
| native categories | **DSML** | **27.5** | **0.089** | 0.8025 |
| | LightGBM | 43.4 | 0.304 | 0.8018 |
| | scikit-learn | 51.7 | 0.145 | **0.8026** |

**Criteo (sparse):** the first 2,000,000 rows of the Kaggle 2014 Criteo training set, from the LIBSVM copy
(`criteo.kaggle2014.svm`), for training; the next 500,000 rows for testing. About 1M hashed sparse features, 39
non-zeros per row, all three libraries given CSR input. Run with `bench_sparse target/datasets/criteo 100` and
`python scripts/bench_sparse_libs.py target/datasets/criteo`.

| library | fit (s) | predict 500k rows (s) | accuracy | log-loss |
|---|---|---|---|---|
| **DSML** `fit_sparse` | **112.8** | **2.25** | **0.78058** | **0.47553** |
| XGBoost | 217.7 | 109.2 | 0.78048 | 0.47555 |
| LightGBM | 904.3 | 3.55 | 0.78050 | 0.47564 |

LightGBM's time includes building its dataset over the 1M sparse columns. Before the fix in this round, DSML ran
out of memory on this data. Its feature bundling gave each feature its own bin column once 128 bundles were open.
Now a full bundle is retired and its slot reused. Features active in fewer rows than `min_samples_leaf` are left
out, which is exact, because they cannot produce a valid split.

XGBoost is missing from the categorical rows because its native categorical input needs pandas category dtypes,
and pandas was not installed. On Higgs, Airline and Criteo DSML trains 1.2–8× faster than the others with the same or
better accuracy. On Epsilon it is fastest but slightly less accurate. It uses the most peak memory on Higgs, because its input is a dense `f64` matrix.

**Accuracy features.** New this round: native categorical splits, monotonic and interaction constraints,
quantile / absolute / Poisson / gamma / Tweedie losses, and LambdaMART ranking. They are tested for
correctness: monotonicity holds on a grid, interaction paths stay within a group, category subsets are
learned in a single split, quantile coverage is within 0.05, and NDCG@10 exceeds 0.95. The public-dataset
results are above.

### Third optimisation round (2026-12-29)

What changed is listed in the [changelog](CHANGELOG.md). Workloads that became at least twice as fast:

| workload | DSML 2026-12-22 (s) | DSML 2026-12-29 (s) | speed-up | reference library (s) |
|---|---|---|---|---|
| Det | 0.557 | 0.0247 | 22.6× | 0.13 |
| MFCC | 0.107 | 0.00514 | 20.8× | 0.0237 |
| Solve | 2.05 | 0.109 | 18.8× | 0.144 |
| LogMel | 0.0721 | 0.00528 | 13.7× | 0.0225 |
| IncrementalPCA | 2.99 | 0.239 | 12.5× | 0.761 |
| GRUTrain | 10.4 | 0.922 | 11.3× | 4.88 |
| LocalOutlierFactor | 4.8 | 0.513 | 9.3× | 1.39 |
| Inverse | 0.638 | 0.0694 | 9.2× | 0.0862 |
| SVR | 74.4 | 8.24 | 9.0× | 24.1 |
| LSTMTrain | 11.1 | 1.23 | 9.0× | 1.51 |
| TransformerTrain | 53.6 | 6.03 | 8.9× | 6.09 |
| LabelSpreading | 1.38 | 0.159 | 8.7× | 1.26 |
| IterativeImputer | 10.4 | 1.19 | 8.7× | 6.36 |
| TruncatedSVD | 4.78 | 0.562 | 8.5× | 3.17 |
| GPTTrain | 118 | 14.2 | 8.3× | 15.5 |
| GaussianMixture | 13.2 | 1.59 | 8.3× | 9.63 |
| LabelPropagation | 1.21 | 0.152 | 8.0× | 0.87 |
| Cholesky | 0.537 | 0.0765 | 7.0× | 0.115 |
| SVC | 23.1 | 3.29 | 7.0× | 9.75 |
| SelectKBest | 0.499 | 0.0721 | 6.9× | 0.369 |
| NMS | 0.344 | 0.0523 | 6.6× | 0.151 |
| JPEGDecode | 0.201 | 0.0363 | 5.5× | 0.0641 |
| FlashAttention | 0.0844 | 0.0158 | 5.3× | 0.00816 |
| Eigh | 1.84 | 0.365 | 5.0× | 0.456 |
| NMF | 3.7 | 0.766 | 4.8× | 4.08 |
| TSNE | 22.1 | 4.85 | 4.6× | 10.7 |
| SVD | 1.96 | 0.43 | 4.6× | 0.79 |
| PNGDecode | 0.318 | 0.0763 | 4.2× | 0.0908 |
| JPEGEncode | 0.309 | 0.0748 | 4.1× | 0.0649 |
| VectorSearch | 0.465 | 0.113 | 4.1× | 0.102 |
| OneClassSVM | 1.92 | 0.492 | 3.9× | 1.14 |
| GaussianProcess | 1.24 | 0.35 | 3.6× | 0.318 |
| QR | 0.737 | 0.253 | 2.9× | 0.684 |
| MLPTrain | 8.52 | 2.95 | 2.9× | 4.51 |
| ExtraTreesRegressor | 5.94 | 2.11 | 2.8× | 3.26 |
| ExtraTreesClassifier | 6.29 | 2.37 | 2.7× | 2.89 |
| RFFT | 0.0574 | 0.022 | 2.6× | 0.0268 |
| GaussianProcessOpt | 7.7 | 3.16 | 2.4× | 3.92 |
| VAETrain | 4.3 | 1.82 | 2.4× | 4.24 |
| CNNTrain | 7.85 | 3.41 | 2.3× | 2.82 |
| AutogradMatmul | 0.571 | 0.253 | 2.3× | 0.262 |
| FFT | 0.0686 | 0.0308 | 2.2× | 0.0491 |
| OneVsRest | 0.242 | 0.112 | 2.2× | 0.184 |

Scores are the same as before up to rounding or, for networks and random trees, within the variation between
seeds. SVC changed from 0.7855 to 0.7850, one test row in 2,000.

**Training on the GPU** (`GpuMlp`, GTX 1650, 3 layers; `cargo run --release --example train_bench` in
`bindings/dsml-gpu`). Data, weights and optimizer state now stay in GPU memory:

| batch × hidden units | before (s) | now (s) | CPU, 12 threads (s) |
|---|---|---|---|
| 128 × 64 | 1.19 | **0.13** | 0.165 |
| 512 × 512 | 3.33 | **0.49** | 2.19 |
| 4,096 × 1,024 | 6.84 | **1.52** | 4.84 |

**Options that trade a little accuracy for speed**, all off by default:

| option | default (s) | with the option (s) | effect on the result |
|---|---|---|---|
| `TSNE::method = "barnes_hut"`, 20,000 points | not measured | 22.0 (scikit-learn: 93.2) | KL divergence 4.904 (scikit-learn: 4.845) |
| `KMeans::single_precision`, 200,000 × 20, 100 clusters | 3.21 | 1.78 | same inertia to 7 digits |
| `IvfIndex`, 200,000 clustered vectors × 128, one query | 0.0106 | 0.00014 (4 groups) | found all true neighbours here; expect fewer on data without clusters |

The AVX-512 kernels (feature `avx512`) were not measured, because this processor has no AVX-512.

### Fourth optimisation round (2026-12-29)

This round took on the seven workloads that were still slower than their reference. Old and new programs ran
alternately; the table shows the fastest run of each.

| workload | DSML before (s) | DSML now (s) | speed-up | reference (s) | against the reference |
|---|---|---|---|---|---|
| KNNImputer, 20,000 rows | 23.1 | 0.622 | 37× | 21.3 | **34× faster** |
| MissingIndicator, 1M rows | 0.178 | 0.0228 | 7.8× | 0.121 | **5.3× faster** |
| MaxAbsScaler, 1M rows | 0.212 | 0.0281 | 7.6× | 0.174 | **6.2× faster** |
| WordPieceTrain | 0.461 | 0.127 | 3.6× | 0.289 | **2.3× faster** |
| SelfTraining | 0.893 | 0.333 | 2.7× | 0.571 | **1.7× faster** |
| FlashAttention | 0.0150 | 0.0078 | 1.9× | 0.0077 | about equal |
| read_csv, 1M rows × 20 (395 MB) | 0.37 | 0.27 | 1.4× | 0.31 (pyarrow) | about equal |
| read_csv + to_matrix, same file | 0.42 | 0.30 | 1.4× | 0.63 (pyarrow) | **2.1× faster** |

pyarrow's time with the matrix is for repeated reads in one process; the first read took 1.0 s. An earlier
version of ALGORITHMS.md gave 0.72 s against 0.44 s for "read_csv + to_matrix". Those figures were for reading
alone, on a busy machine.

The scores did not change. Tests check that KNNImputer, WordPiece vocabularies, BPE encoding and CSV parsing give
exactly the results of the previous procedures.

### Fifth optimisation round (2026-12-29)

This round took on small data: the 10,000-row table [above](#dsml-compared-with-scikit-learn). Old and new programs
ran on the same machine on the same day; the table shows the fastest run of each.

| workload, 10,000 rows × 20 | DSML before (ms) | DSML now (ms) | speed-up | cause and fix |
|---|---|---|---|---|
| KMeans fit (10 restarts) | 867 | 139 | 6.2× | started threads at every iteration for two blocks of rows; the restarts now run side by side |
| HistGradientBoostingClassifier fit | 329 | 146 | 2.3× | one thread did nearly all the work; each thread now builds, subtracts and scans the histograms of its own features, in reused buffers |
| HistGradientBoostingClassifier, one row | 0.077 | 0.0049 | 16× | flattened all trees at every call; few rows now walk the trees directly |
| LinearRegression fit | 3.4 | 1.2 | 2.8× | QR below 16,384 rows; now normal equations from 2,048 rows, still with QR for ill-conditioned data |
| PCA fit + transform | 3.1 | 1.5 | 2.0× | centred the data twice; Gram matrix now in tiles of the matrix-product kernel |
| Matrix product 512 × 512 | 3.1 | 2.4 | 1.3× | one thread packed the right-hand matrix; the threads now share the packing |
| GaussianNB, 2,000 predictions | 0.54 | 0.10 | 5× | took a logarithm per value; now once per class and feature |
| GradientBoostingClassifier, 2,000 predictions | 2.9 | 1.1 | 2.6× | branch-free trees, rows in parallel |

The results of the matrix product, KMeans, GaussianNB and both kinds of boosting are bit-identical to those of the
previous version. For boosting and KMeans that was checked on 93 models with missing values, categories, constraints, row
sampling and up to 100 features. PCA, LinearRegression and other methods that use `Matrix::gram` differ in the last digits,
from summing in a different order.

At 1,000,000 rows, old and new programs were compared on six models: PCA went from 0.18 to 0.10 s, and
HistGradientBoosting (both kinds), KMeans, LinearRegression and GaussianNB trained as fast as before or slightly faster.

### Every other classical algorithm (2026-12-29)

`python scripts/bench_algos.py` covers the 69 `dsml-learn` algorithms that the sections above do not. Each runs at a size that suits its complexity: 1,000,000 rows for linear-time methods, down to a few thousand for O(n²) ones (t-SNE, affinity propagation, OPTICS). Both libraries read the same files and use matching hyper-parameters (listed in the script). Every fit runs in its own process; the table shows wall time of `fit` (`fit_transform` for t-SNE and clustering). Data: the 20-feature synthetic sets of `bench_large.py`, and for clustering and anomaly detection five Gaussian blobs in 10 dimensions plus 3% uniform outliers. Held-out rows are a tenth of the training size (2,000 to 100,000).

**Result: DSML is faster on 63, about equal on 6, slower on none** ("about equal" here means within 15%). Scores match scikit-learn to three or four decimals except where noted below. DSML was built in `release`.

The machine was in normal use during the measurements: other programs used a median 22% of the CPU, at times
more than 80%. Heavy load slows the multi-threaded reference libraries more than DSML, so ratios from a
single run would flatter DSML. The tables therefore show the fastest of several runs for each side, and for
the reference library they also count the run of 2026-12-22, which had a quieter machine. Single
ratios are still uncertain; treat ratios under 1.5× as a tie.

**Linear models** (score: R² on held-out rows)

| algorithm | train rows | DSML fit (s) | scikit-learn fit (s) | DSML vs scikit-learn | score DSML / scikit-learn |
|---|---|---|---|---|---|
| Lasso | 1,000,000 | 0.343 | 0.307 | about equal | 0.7876 / 0.7876 |
| ElasticNet | 1,000,000 | 0.308 | 0.334 | about equal | 0.7876 / 0.7876 |
| BayesianRidge | 1,000,000 | 0.193 | 0.787 | **4.1× faster** | 0.7877 / 0.7877 |
| SGDRegressor | 1,000,000 | 0.979 | 1.71 | **1.7× faster** | 0.7873 / 0.7873 |
| SGDClassifier | 1,000,000 | 0.981 | 2.16 | **2.2× faster** | 0.7861 / 0.7852 |
| PoissonRegressor | 1,000,000 | 0.096 | 0.199 | **2.1× faster** | 0.5718 / 0.5718 |
| GammaRegressor | 1,000,000 | 0.115 | 0.202 | **1.8× faster** | 0.5046 / 0.5046 |
| HuberRegressor | 200,000 | 0.377 | 0.340 | about equal | 0.7891 / 0.7891 |
| RANSACRegressor | 200,000 | 0.691 | 0.852 | **1.2× faster** | 0.6751 / 0.7033 |
| QuantileRegressor | 20,000 | 0.828 | 29.6 | **35.8× faster** | 0.7906 / 0.7906 |
| TheilSenRegressor | 10,000 | 0.081 | 3.07 | **37.8× faster** | 0.7743 / 0.7863 |
| IsotonicRegression | 1,000,000 | 0.169 | 0.158 | about equal | 0.0177 / 0.0177 |

**Trees and ensembles** (score: R² or accuracy)

| algorithm | train rows | DSML fit (s) | scikit-learn fit (s) | DSML vs scikit-learn | score DSML / scikit-learn |
|---|---|---|---|---|---|
| DecisionTreeRegressor | 1,000,000 | 10.2 | 33.4 | **3.3× faster** | 0.8152 / 0.8127 |
| ExtraTreesClassifier | 200,000 | 2.37 | 2.89 | **1.2× faster** | 0.7833 / 0.7837 |
| ExtraTreesRegressor | 200,000 | 2.11 | 3.26 | **1.5× faster** | 0.8605 / 0.8645 |
| AdaBoostClassifier | 200,000 | 0.745 | 28.3 | **37.9× faster** | 0.7665 / 0.7679 |
| AdaBoostRegressor | 200,000 | 1.91 | 40.5 | **21.2× faster** | 0.7476 / 0.7492 |
| GradientBoostingRegressor | 200,000 | 1.98 | 68.7 | **34.7× faster** | 0.7695 / 0.7779 |

**Neighbors, naive Bayes, discriminant analysis, SVM, semi-supervised** (score: accuracy or R²)

| algorithm | train rows | DSML fit (s) | scikit-learn fit (s) | DSML vs scikit-learn | score DSML / scikit-learn |
|---|---|---|---|---|---|
| KNeighborsRegressor | 200,000 | 0.012 | 0.039 | **3.3× faster** | 0.7076 / 0.7076 |
| NearestCentroid | 1,000,000 | 0.063 | 0.384 | **6.1× faster** | 0.7842 / 0.7842 |
| MultinomialNB | 1,000,000 | 0.137 | 0.172 | **1.3× faster** | 0.5394 / 0.5394 |
| ComplementNB | 1,000,000 | 0.108 | 0.185 | **1.7× faster** | 0.5187 / 0.5187 |
| BernoulliNB | 1,000,000 | 0.103 | 0.484 | **4.7× faster** | 0.7198 / 0.7198 |
| CategoricalNB | 1,000,000 | 0.191 | 0.603 | **3.2× faster** | 0.7839 / 0.7839 |
| LinearDiscriminantAnalysis | 1,000,000 | 0.361 | 1.24 | **3.4× faster** | 0.7857 / 0.7857 |
| QuadraticDiscriminantAnalysis | 1,000,000 | 0.207 | 1.16 | **5.6× faster** | 0.7909 / 0.7909 |
| SVC | 20,000 | 3.29 | 9.75 | **3.0× faster** | 0.7850 / 0.7855 |
| SVR | 20,000 | 8.24 | 24.1 | **2.9× faster** | 0.8227 / 0.8227 |
| LabelPropagation | 5,000 | 0.152 | 0.870 | **5.7× faster** | 0.6500 / 0.6500 |
| LabelSpreading | 5,000 | 0.159 | 1.26 | **8.0× faster** | 0.6500 / 0.6510 |

**Preprocessing and feature selection** (score: output columns (same output shape))

| algorithm | train rows | DSML fit (s) | scikit-learn fit (s) | DSML vs scikit-learn | score DSML / scikit-learn |
|---|---|---|---|---|---|
| MinMaxScaler | 1,000,000 | 0.113 | 0.201 | **1.8× faster** | 20 / 20 columns |
| MaxAbsScaler | 1,000,000 | 0.0281 | 0.174 | **6.2× faster** | 20 / 20 columns |
| RobustScaler | 1,000,000 | 0.278 | 0.988 | **3.6× faster** | 20 / 20 columns |
| Normalizer | 1,000,000 | 0.063 | 0.152 | **2.4× faster** | 20 / 20 columns |
| Binarizer | 1,000,000 | 0.033 | 0.405 | **12.1× faster** | 20 / 20 columns |
| OneHotEncoder | 1,000,000 | 1.22 | 1.53 | **1.3× faster** | 240 / 240 columns |
| TargetEncoder | 1,000,000 | 1.22 | 1.89 | **1.5× faster** | 20 / 20 columns |
| PowerTransformer | 1,000,000 | 7.11 | 19.0 | **2.7× faster** | 20 / 20 columns |
| QuantileTransformer | 1,000,000 | 2.15 | 2.65 | **1.2× faster** | 20 / 20 columns |
| PolynomialFeatures | 200,000 | 0.149 | 0.371 | **2.5× faster** | 231 / 231 columns |
| KBinsDiscretizer | 1,000,000 | 1.05 | 1.36 | **1.3× faster** | 20 / 20 columns |
| SimpleImputer | 1,000,000 | 0.263 | 0.456 | **1.7× faster** | 20 / 20 columns |
| MissingIndicator | 1,000,000 | 0.0228 | 0.121 | **5.3× faster** | 20 / 20 columns |
| KNNImputer | 20,000 | 0.622 | 21.3 | **34.2× faster** | 20 / 20 columns |
| IterativeImputer | 200,000 | 1.19 | 6.36 | **5.3× faster** | 20 / 20 columns |
| VarianceThreshold | 1,000,000 | 0.275 | 0.481 | **1.7× faster** | 20 / 20 columns |
| SelectKBest | 1,000,000 | 0.072 | 0.369 | **5.1× faster** | 10 / 10 columns |
| RFE | 50,000 | 0.165 | 0.287 | **1.7× faster** | 10 / 10 columns |

**Decomposition and manifold learning** (score: output columns; t-SNE: final KL divergence (lower is better))

| algorithm | train rows | DSML fit (s) | scikit-learn fit (s) | DSML vs scikit-learn | score DSML / scikit-learn |
|---|---|---|---|---|---|
| TruncatedSVD | 1,000,000 | 0.562 | 3.17 | **5.6× faster** | 10 / 10 columns |
| IncrementalPCA | 1,000,000 | 0.239 | 0.761 | **3.2× faster** | 10 / 10 columns |
| KernelPCA | 5,000 | 6.11 | 8.51 | **1.4× faster** | 10 / 10 columns |
| FastICA | 200,000 | 5.70 | 8.22 | **1.4× faster** | 10 / 10 columns |
| NMF | 200,000 | 0.766 | 4.08 | **5.3× faster** | 10 / 10 columns |
| FactorAnalysis | 200,000 | 0.045 | 22.3 | **500.5× faster** | 10 / 10 columns |
| TSNE | 3,000 | 4.85 | 10.7 | **2.2× faster** | 3.0654 / 3.2760 |
| TSNE (`method = "barnes_hut"`) | 20,000 | 22.0 | 93.2 | **4.2× faster** | 4.9042 / 4.8453 |

**Clustering** (score: adjusted Rand index against the generating blobs)

| algorithm | train rows | DSML fit (s) | scikit-learn fit (s) | DSML vs scikit-learn | score DSML / scikit-learn |
|---|---|---|---|---|---|
| DBSCAN | 20,000 | 0.268 | 0.520 | **1.9× faster** | 0.9976 / 0.9976 |
| OPTICS | 2,000 | 0.036 | 32.9 | **904.2× faster** | 0.9652 / 0.9652 |
| HDBSCAN | 20,000 | 4.52 | 4.83 | about equal | 0.9992 / 0.9992 |
| MeanShift | 3,000 | 0.095 | 6.83 | **71.6× faster** | 0.9971 / 0.9971 |
| AgglomerativeClustering | 20,000 | 14.7 | 14.6 | about equal | 0.9618 / 0.9618 |
| SpectralClustering | 5,000 | 2.33 | 3.30 | **1.4× faster** | 0.9608 / 0.9605 |
| Birch | 200,000 | 59.8 | 269.4 | **4.5× faster** | 0.9619 / 0.9627 |
| GaussianMixture | 1,000,000 | 1.59 | 9.63 | **6.0× faster** | 0.9629 / 0.9629 |
| AffinityPropagation | 3,000 | 2.41 | 9.87 | **4.1× faster** | 0.5519 / 0.5231 |

**Anomaly detection** (score: ROC AUC of the outlier score on held-out rows)

| algorithm | train rows | DSML fit (s) | scikit-learn fit (s) | DSML vs scikit-learn | score DSML / scikit-learn |
|---|---|---|---|---|---|
| IsolationForest | 200,000 | 0.016 | 0.305 | **19.1× faster** | 1.0000 / 1.0000 |
| LocalOutlierFactor | 50,000 | 0.513 | 1.39 | **2.7× faster** | 0.7874 / 0.7874 |
| EllipticEnvelope | 200,000 | 33.3 | 40.2 | **1.2× faster** | 0.9018 / 0.8947 |
| OneClassSVM | 20,000 | 0.492 | 1.14 | **2.3× faster** | 0.9995 / 0.9995 |

**Score differences.** Where the scores differ, the cause is randomness or a different but valid
optimum rather than a defect:
* RANSAC (0.675 vs 0.703) and Theil-Sen (0.774 vs 0.786) draw different random subsets.
* ExtraTrees and AdaBoost draw different random thresholds and samples.
* GradientBoostingRegressor (0.770 vs 0.778) bins features into 255 histogram bins from 10,000 rows
  upwards (`tree_method="auto"`).
* Affinity propagation (0.552 vs 0.523) breaks ties differently; scikit-learn adds random noise to
  the similarity matrix.

For DSML, PoissonRegressor and GammaRegressor are scored with R² on both sides, because scikit-learn's
`.score()` returns D² for GLMs.

**Fixed while benchmarking.** The first full run exposed algorithms that were far slower than they
should be. In the table below, "before" and "on 2026-12-22" each compare DSML with scikit-learn *in the same run*.
The first run had 75–98% background load, so compare its ratios, not its seconds.

| algorithm | before: DSML vs scikit-learn | on 2026-12-22 | cause and fix |
|---|---|---|---|
| AdaBoostClassifier | 446.7 s vs 142.7 s (3.1× slower) | **45× faster** | base trees sorted every node on one thread; they now share one binned matrix and use the histogram path |
| AdaBoostRegressor | timed out (> 1800 s) vs 225.8 s | **24× faster** | also its weighted bootstrap was O(n²) per tree; new `Rng::weighted_indices` (binary search) |
| KernelPCA | 1,000 rows: > 300 s vs 1.5 s | **1.3× faster** at 5,000 rows | `eigh` was cyclic Jacobi; now Householder + implicit QL, and the top-k pairs come from block subspace iteration (`eigh_largest_psd`) |
| SpectralClustering | 293.6 s vs 5.8 s (51× slower) | **1.6× faster** | same; its spectrum is tightly clustered (λ₅ ≈ λ₆), so it uses an approximate dominant eigenspace (`eigh_largest_psd_approx`); the ARI is unchanged |
| AgglomerativeClustering | 1,000 rows: 3.7 s vs 0.56 s | **1.2× faster** at 20,000 rows, half the memory | O(n³) closest-pair search; now the nearest-neighbour chain, O(n²), on condensed distances |
| AffinityPropagation | 1,000 rows: 14.8 s vs 4.6 s | **4.1× faster** | always ran 200 iterations single-threaded; now row-parallel with scikit-learn's `convergence_iter` stop |
| Birch | 529.5 s vs 587.1 s | **3.0× faster** | allocated a centroid per subcluster for every row; centroids are now one contiguous array |
| TruncatedSVD | 68.0 s vs 4.1 s (17× slower) | 1.5× slower | Householder QR walked a row-major matrix column-wise; QR now runs on contiguous columns with SIMD and parallel reflectors |
| NMF | 38.6 s vs 6.2 s (6.2× slower) | about equal | multiplicative updates replaced by HALS coordinate descent with scikit-learn's stopping rule |
| GammaRegressor | 8.4 s vs 1.4 s (6.0× slower) | **1.8× faster** | serial objective; now evaluated over row blocks in parallel (deterministic order) |
| t-SNE | 197.5 s vs 25.1 s (7.9× slower) | 1.9× slower | allocated a 72 MB matrix per iteration and ran serially; now row-parallel with one reused buffer (still exact O(n²), against scikit-learn's Barnes–Hut) |
| FastICA | 32.3 s vs 14.0 s (2.3× slower) | **1.6× faster** | five serial passes per iteration fused into one parallel pass |
| PowerTransformer | 59.8 s vs 37.3 s (1.6× slower) | **2.9× faster** | per-column λ searches now run in parallel |
| RobustScaler / KBinsDiscretizer | 3.5× / 3.6× slower | **3.1× / 1.7× faster** | one sort per column instead of one per quantile |
| SGDRegressor / SGDClassifier | 2.0× / 1.7× slower | **1.5× / 2.2× faster** | always ran 20 epochs; now stops early (`tol`, `n_iter_no_change`) as scikit-learn does |
| GaussianMixture | ARI 0.787 vs 0.963 | ARI 0.963 vs 0.963 | single-draw k-means++ seeding put two seeds in one blob; seeding is now greedy k-means++ (best of 2 + ln k candidates), as in scikit-learn |

MaxAbsScaler, MissingIndicator and KNNImputer were slower than scikit-learn until the [fourth round](#fourth-optimisation-round-2026-12-29).

### Beyond scikit-learn: every other domain (2026-12-29)

`python scripts/bench_domains.py` runs 101 workloads from the crates beyond classical machine learning,
plus the meta-estimators, text vectorizers and metrics, against the specialist library for each:
PyTorch 2.15 (CPU), statsmodels, scikit-image, Pillow, torchvision, Hugging Face tokenizers and
transformers, gensim, rank_bm25, FAISS, librosa, soundfile, SciPy, NumPy, networkx,
Stable-Baselines3 on gymnasium, hmmlearn, MAPIE, Optuna and scikit-learn. Both sides read the same
files from `target/bench_domains/data`, with matching architectures, hyper-parameters, epochs and
seeds (all listed in the script). Each workload runs in its own process, and the time covers
the work only: training, transform or query, not loading data or starting the interpreter. DSML was
built in `release`.

The machine was in normal use during the measurements: other programs used a median 19% of the CPU, at times
more than 80%. Heavy load slows the multi-threaded reference libraries more than DSML, so ratios from a
single run would flatter DSML. The tables therefore show the fastest of several runs for each side, and for
the reference library they also count the run of 2026-12-22, which had a quieter machine. Single
ratios are still uncertain; treat ratios under 1.5× as a tie.

**Result: DSML is faster on 75, about equal on 26 and slower on none** ("about equal" here means within
1.5×). The networkx Louvain reference did not finish in 600 s and counts as faster.

**Time series (statsmodels)**

| workload | reference | DSML (s) | reference (s) | DSML vs reference | metric | score DSML / reference |
|---|---|---|---|---|---|---|
| ARIMA: ARIMA(2,1,1), 19,900 points, forecast 100 | statsmodels | 0.039 | 2.29 | **58.7× faster** | sMAPE % (lower is better) | 1.351 / 1.309 |
| AutoARIMA: p ≤ 3, q ≤ 2, d = 1 by AIC, 19,900 points | statsmodels grid | 1.01 | 20.4 | **20.3× faster** | sMAPE % | 1.351 / 1.309 |
| HoltWinters: additive, season 24, 19,952 points, forecast 48 | statsmodels | 0.0356 | 4.59 | **128.9× faster** | sMAPE % | 0.331 / 0.3171 |
| SeasonalDecompose: 1,000,000 points, period 24 | statsmodels | 0.0388 | 0.0444 | about equal | max |seasonal| | 10.01 / 10.01 |
| ADF: 100,000 points, 10 lags | statsmodels | 0.036 | 0.0693 | **1.9× faster** | ADF statistic | -156.3 / -156.3 |
| ACF: 1,000,000 points, 50 lags | statsmodels | 0.0773 | 0.201 | **2.6× faster** | lag-1 autocorrelation | 0.9572 / 0.9572 |
| PACF: 100,000 points, 20 lags | statsmodels | 0.00329 | 0.0197 | **6.0× faster** | lag-2 partial autocorrelation | -0.7392 / -0.7392 |

**Deep learning (PyTorch 2.15, CPU)**

| workload | reference | DSML (s) | reference (s) | DSML vs reference | metric | score DSML / reference |
|---|---|---|---|---|---|---|
| MLPTrain: 20-256-256-2 MLP, 200k rows, 3 epochs, batch 256, Adam | PyTorch | 2.95 | 4.51 | **1.5× faster** | test accuracy | 0.9241 / 0.9251 |
| MLPClassifier: hidden 100, 100k rows, 10 epochs, batch 200 | scikit-learn | 1.35 | 2.63 | **1.9× faster** | test accuracy | 0.9232 / 0.9224 |
| CNNTrain: 2 conv layers, 10k 28×28 images, 2 epochs, batch 64 | PyTorch | 3.41 | 2.82 | about equal | test accuracy | 0.9995 / 0.9995 |
| LSTMTrain: LSTM(8→64), 5k sequences × 50 steps, 3 epochs | PyTorch | 1.23 | 1.51 | about equal | test accuracy | 0.739 / 0.631 |
| GRUTrain: GRU(8→64), 5k sequences × 50 steps, 3 epochs | PyTorch | 0.922 | 4.88 | **5.3× faster** | test accuracy | 0.606 / 0.639 |
| TransformerTrain: 2 pre-norm blocks, d 64, 4 heads, 5k × 50, 3 epochs | PyTorch | 6.03 | 6.09 | about equal | test accuracy | 0.914 / 0.875 |
| AutogradMatmul: 10 × (1024² matmul, tanh, sum, backward) | PyTorch | 0.253 | 0.262 | about equal | iterations | 10 / 10 |
| VAETrain: 32-128-128-8 VAE, 20k rows, 10 epochs | PyTorch | 1.82 | 4.24 | **2.3× faster** | final epoch loss | 21.62 / 21.57 |

**LLM tooling**

| workload | reference | DSML (s) | reference (s) | DSML vs reference | metric | score DSML / reference |
|---|---|---|---|---|---|---|
| GPTTrain: 4 layers, d 128, ctx 64, 300 steps × 16, AdamW | PyTorch | 14.2 | 15.5 | about equal | final train loss | 0.2377 / 0.2351 |
| GPTGenerate: 4 layers, d 128, greedy 256 tokens with KV cache | transformers | 0.112 | 0.906 | **8.1× faster** | tokens | 256 / 256 |
| FlashAttention: 1,024 × 1,024 causal, 8 heads × 64 | PyTorch SDPA | 0.0078 | 0.0077 | about equal | mean output | 0.003815 / 0.003815 |
| VectorSearch: 1,000 queries over 100k × 128, top 10 | FAISS (flat) | 0.113 | 0.102 | about equal | k | 10 / 10 |

**NLP**

| workload | reference | DSML (s) | reference (s) | DSML vs reference | metric | score DSML / reference |
|---|---|---|---|---|---|---|
| BPETrain: 20k documents, vocabulary 5,000 | HF tokenizers | 0.115 | 0.252 | **2.2× faster** | vocabulary size | 5,000 / 5,000 |
| WordPieceTrain: 20k documents, vocabulary 5,000 | HF tokenizers | 0.127 | 0.289 | **2.3× faster** | vocabulary size | 5,552 / 5,000 |
| BPEEncode: encode 100k documents (3M words) | HF tokenizers | 0.374 | 0.899 | **2.4× faster** | tokens | 3,301,455 / 3,308,534 |
| Word2Vec: skip-gram, 100k documents, dim 100, 1 epoch | gensim | 4.26 | 2.96 | about equal | vocabulary size | 19,936 / 19,936 |
| BM25: index 100k documents + 200 queries | rank_bm25 | 1.05 | 14.7 | **13.9× faster** | queries | 200 / 200 |
| LDA: 5k documents, 10 topics | scikit-learn | 1.72 | 8.17 | **4.8× faster** | topics | 10 / 10 |
| CountVectorizer: 20k documents, 2,000 features | scikit-learn | 0.157 | 0.415 | **2.6× faster** | features | 2,000 / 2,000 |
| TfidfVectorizer: 20k documents, 2,000 features | scikit-learn | 0.241 | 0.466 | **1.9× faster** | features | 2,000 / 2,000 |
| HashingVectorizer: 20k documents, 1,024 features | scikit-learn | 0.155 | 0.383 | **2.5× faster** | features | 1,024 / 1,024 |
| TextClassifier: TF-IDF (1–2-grams, 5,000) + logistic regression, 20k docs | scikit-learn | 1.52 | 1.96 | about equal | test accuracy | 0.9946 / 0.9944 |

**Computer vision**

| workload | reference | DSML (s) | reference (s) | DSML vs reference | metric | score DSML / reference |
|---|---|---|---|---|---|---|
| GaussianBlur: 2048² gray, σ = 2 | scikit-image | 0.024 | 0.479 | **19.9× faster** | mean | 0.6 / 0.6 |
| Sobel: 2048² gray | scikit-image | 0.16 | 0.482 | **3.0× faster** | mean magnitude | 0.2268 / 0.0401 |
| Otsu: 2048² gray | scikit-image | 0.011 | 0.4 | **36.2× faster** | threshold | 0.598 / 0.5972 |
| ConnectedComponents: 2048² binary, 4-connected | scikit-image | 0.167 | 0.48 | **2.9× faster** | components | 83,304 / 83,304 |
| HOG: 2048², 8×8 cells, 9 bins | scikit-image | 0.386 | 1.14 | **3.0× faster** | feature length | 2,340,900 / 589,824 |
| Harris: 2048², k 0.05, σ 1 | scikit-image | 0.243 | 1.45 | **6.0× faster** | corners | 54,845 / 380 |
| EqualizeHist: 2048² gray | scikit-image | 0.0319 | 0.192 | **6.0× faster** | mean | 0.5032 / 0.5031 |
| Resize: 2048² → 1024², bilinear | scikit-image | 0.0162 | 0.421 | **26.0× faster** | mean | 0.6 / 0.6 |
| NMS: 10,000 boxes, IoU 0.5 | torchvision | 0.0523 | 0.151 | **2.9× faster** | boxes kept | 7,478 / 7,478 |
| PNGDecode: 2048² RGB PNG → float | Pillow | 0.0763 | 0.0908 | about equal | pixels | 4,194,304 / 4,194,304 |
| JPEGDecode: 2048² RGB JPEG → float | Pillow | 0.0363 | 0.0641 | **1.8× faster** | pixels | 4,194,304 / 4,194,304 |
| PNGEncode: 2048² RGB | Pillow | 0.533 | 0.497 | about equal | bytes | 13,028,491 / 9,869,800 |
| JPEGEncode: 2048² RGB, quality 90 | Pillow | 0.0748 | 0.0649 | about equal | bytes | 3,300,803 / 1,628,257 |

**Audio**

| workload | reference | DSML (s) | reference (s) | DSML vs reference | metric | score DSML / reference |
|---|---|---|---|---|---|---|
| LogMel: 60 s at 16 kHz, n_fft 512, hop 160, 40 mels | librosa | 0.00528 | 0.0225 | **4.3× faster** | frames | 5,997 / 5,997 |
| MFCC: 60 s, 13 coefficients | librosa | 0.00514 | 0.0237 | **4.6× faster** | frames | 5,997 / 5,997 |
| PowerSpectrogram: 60 s, n_fft 512, hop 160 | librosa | 0.00633 | 0.021 | **3.3× faster** | frames | 5,997 / 5,997 |
| Resample: 60 s, 16 → 8 kHz | librosa (soxr) | 0.00371 | 0.00552 | about equal | samples | 480,000 / 480,000 |
| WAVRead: 60 s 16-bit WAV → float | SciPy | 0.00141 | 0.261 | **185.0× faster** | samples | 960,000 / 960,000 |
| FLACRead: 60 s 16-bit FLAC → float | soundfile | 0.0221 | 0.0206 | about equal | samples | 960,000 / 960,000 |

**Graphs (networkx)**

| workload | reference | DSML (s) | reference (s) | DSML vs reference | metric | score DSML / reference |
|---|---|---|---|---|---|---|
| PageRank: 100k nodes, 500k edges | NetworkX | 0.596 | 1.41 | **2.4× faster** | max rank | 2.35e-05 / 2.35e-05 |
| Dijkstra: single source, 100k nodes, 500k edges | NetworkX | 0.101 | 1.07 | **10.6× faster** | sum of distances | 1.84e+06 / 1.84e+06 |
| MST: 100k nodes, 500k edges | NetworkX | 0.0799 | 2.64 | **33.0× faster** | total weight | 2.081e+05 / 2.081e+05 |
| Betweenness: 2k nodes, 10k edges | NetworkX | 1.18 | 12.6 | **10.7× faster** | max centrality | 0.005648 / 0.005648 |
| Closeness: 2k nodes, 10k edges | NetworkX | 0.202 | 3 | **14.8× faster** | max centrality | 0.313 / 0.313 |
| Clustering: 100k nodes, 500k edges | NetworkX | 0.263 | 3.22 | **12.2× faster** | mean coefficient | 1.06e-04 / 1.06e-04 |
| Louvain: 100k nodes, 500k edges | NetworkX | 5.19 | timeout after 600s | **reference timed out** | modularity | 0.3388 / – |
| LabelPropagationGraph: 100k nodes, 500k edges | NetworkX | 0.429 | 2.64 | **6.2× faster** | modularity | 0.2392 / 0.1375 |
| FloydWarshall: 400 nodes, 4k edges | NetworkX | 0.0331 | 0.0811 | **2.5× faster** | sum of distances | 1.14e+06 / 1.14e+06 |
| GCN: 2k nodes, 2 layers, 200 epochs | PyTorch (dense) | 0.451 | 1.04 | **2.3× faster** | test accuracy | 1 / 1 |

**Reinforcement learning**

| workload | reference | DSML (s) | reference (s) | DSML vs reference | metric | score DSML / reference |
|---|---|---|---|---|---|---|
| DQN: CartPole (200 steps), 30k env steps | Stable-Baselines3 | 8.32 | 63.1 | **7.6× faster** | greedy return (max 200) | 135.7 / 194.9 |
| PPO: CartPole, 25k env steps | Stable-Baselines3 | 0.755 | 27.7 | **36.7× faster** | greedy return | 200 / 200 |
| A2C: CartPole, 50k env steps | Stable-Baselines3 | 1.33 | 67.3 | **50.6× faster** | greedy return | 109 / 9.6 |
| DDPG: Pendulum, 10k env steps (2026-12-31) | Stable-Baselines3 | 7.95 | 50.6 | **6.4× faster** | greedy return (0 is perfect) | -191.2 / -178.5 |
| TD3: Pendulum, 10k env steps (2026-12-31) | Stable-Baselines3 | 7.05 | 48.7 | **6.9× faster** | greedy return (0 is perfect) | -189.5 / -182.2 |

**Probabilistic**

| workload | reference | DSML (s) | reference (s) | DSML vs reference | metric | score DSML / reference |
|---|---|---|---|---|---|---|
| GaussianProcess: 2,000 rows × 5, fixed length scale | scikit-learn | 0.35 | 0.318 | about equal | test R² | 0.9729 / 0.9729 |
| GaussianProcessOpt: 2,000 rows, length scale fitted | scikit-learn | 3.16 | 3.92 | about equal | test R² | 0.9875 / 0.9878 |
| HMMFit: 3 states, 10 symbols, 100 × 1,000, 20 EM iterations | hmmlearn | 0.519 | 2.1 | **4.0× faster** | log-likelihood per symbol | -2.092 / -2.092 |
| HMMViterbi: 1,000,000 symbols | hmmlearn | 0.0372 | 0.0904 | **2.4× faster** | sum of states | 817,589 / 817,589 |
| ConformalRegressor: Ridge, 30k train / 10k calibration, α 0.1 | MAPIE | 0.0105 | 0.0439 | **4.2× faster** | coverage | 0.8971 / 0.8971 |
| ConformalClassifier: logistic, 4 classes, α 0.1 | MAPIE | 0.139 | 0.19 | about equal | coverage | 0.8966 / 0.8966 |

**Numerical (NumPy / SciPy)**

| workload | reference | DSML (s) | reference (s) | DSML vs reference | metric | score DSML / reference |
|---|---|---|---|---|---|---|
| SVD: 2,000 × 500 | NumPy | 0.43 | 0.79 | **1.8× faster** | largest σ | 67.12 / 67.12 |
| Eigh: 1,000 × 1,000 symmetric | NumPy | 0.365 | 0.456 | about equal | largest λ | 3.884 / 3.884 |
| QR: 2,000 × 500 | NumPy | 0.253 | 0.684 | **2.7× faster** | |R₀₀| | 44.81 / 44.81 |
| Cholesky: 2,000 × 2,000 | NumPy | 0.0765 | 0.115 | **1.5× faster** | L₀₀ | 1.427 / 1.427 |
| Solve: 2,000 × 2,000 | NumPy | 0.109 | 0.144 | about equal | x₀ | -0.809 / -0.809 |
| Inverse: 1,000 × 1,000 | NumPy | 0.0694 | 0.0862 | about equal | A⁻¹₀₀ | 0.5542 / 0.5542 |
| Lstsq: 100,000 × 50 | NumPy | 0.141 | 0.176 | about equal | β₀ | 0.005353 / 0.005353 |
| Det: 1,000 × 1,000 | SciPy | 0.0247 | 0.13 | **5.2× faster** | determinant | 1.55e+275 / 1.55e+275 |
| LBFGS: Rosenbrock, 1,000 dimensions | SciPy | 0.279 | 1.3 | **4.7× faster** | final f | 4.00e-04 / 4.86e-16 |
| NelderMead: Rosenbrock, 8 dimensions | SciPy | 0.00126 | 0.102 | **81.5× faster** | final f | 0 / 1.67e-20 |
| FFT: 2²⁰ complex | NumPy | 0.0308 | 0.0491 | **1.6× faster** | |X₁| | 292.8 / 292.8 |
| RFFT: 2²⁰ real | NumPy | 0.022 | 0.0268 | about equal | |X₁| | 338.8 / 338.8 |
| TTestInd: 2 × 1,000,000 | SciPy | 0.00605 | 0.0155 | **2.6× faster** | t | -5.803 / -5.803 |
| KS2Samp: 2 × 1,000,000 | SciPy | 0.0778 | 0.889 | **11.4× faster** | D | 0.003978 / 0.003978 |
| Spearman: 1,000,000 pairs | SciPy | 0.236 | 0.331 | about equal | ρ | 0.6897 / 0.6897 |
| NormPPF: 1,000,000 evaluations | SciPy | 0.0596 | 0.0427 | about equal | sum | 1.00e-09 / 2.33e-10 |

**AutoML and model selection**

| workload | reference | DSML (s) | reference (s) | DSML vs reference | metric | score DSML / reference |
|---|---|---|---|---|---|---|
| TPE: Branin, 200 trials | Optuna | 0.197 | 0.375 | **1.9× faster** | best value (optimum 0.398) | 0.3979 / 0.3987 |
| GPBayesOpt: Branin, 50 trials | Optuna GPSampler | 0.129 | 7.94 | **61.7× faster** | best value | 0.4007 / 0.398 |

**Meta-estimators (scikit-learn)**

| workload | reference | DSML (s) | reference (s) | DSML vs reference | metric | score DSML / reference |
|---|---|---|---|---|---|---|
| Bagging: 10 trees, 37.5k rows, 4 classes | scikit-learn | 0.526 | 1.24 | **2.4× faster** | test accuracy | 0.8269 / 0.8251 |
| VotingSoft: logistic + Gaussian NB + tree | scikit-learn | 0.19 | 0.786 | **4.1× faster** | test accuracy | 0.6614 / 0.6618 |
| Stacking: logistic + tree → logistic, 5-fold | scikit-learn | 0.647 | 3.92 | **6.1× faster** | test accuracy | 0.695 / 0.6957 |
| OneVsRest: logistic, 4 classes | scikit-learn | 0.0457 | 0.18 | **3.9× faster** | test accuracy | 0.5733 / 0.5732 |
| OneVsOne: logistic, 4 classes | scikit-learn | 0.0479 | 0.181 | **3.8× faster** | test accuracy | 0.609 / 0.6099 |
| CalibratedCV: Gaussian NB, sigmoid, 3-fold | scikit-learn | 0.151 | 0.174 | about equal | test accuracy | 0.5645 / 0.5638 |
| SelfTraining: logistic, 90% unlabelled, threshold 0.9 | scikit-learn | 0.333 | 0.571 | **1.7× faster** | test accuracy | 0.5666 / 0.5666 |
| GridSearchCV: logistic, 5 C values, 5-fold | scikit-learn | 1.06 | 4.19 | **4.0× faster** | test accuracy | 0.5718 / 0.5718 |
| CrossValScore: logistic, 5-fold | scikit-learn | 0.188 | 0.817 | **4.3× faster** | mean CV accuracy | 0.5655 / 0.5661 |

**Metrics (scikit-learn)**

| workload | reference | DSML (s) | reference (s) | DSML vs reference | metric | score DSML / reference |
|---|---|---|---|---|---|---|
| ROCAUC: 1,000,000 scores | scikit-learn | 0.138 | 0.316 | **2.3× faster** | AUC | 0.8365 / 0.8365 |
| LogLoss: 1,000,000 rows | scikit-learn | 0.0227 | 0.204 | **9.0× faster** | log loss | 0.4841 / 0.4841 |
| F1: 1,000,000 rows | scikit-learn | 0.0468 | 0.116 | **2.5× faster** | F1 | 0.5995 / 0.5995 |
| ARI: 1,000,000 labels, 20 clusters | scikit-learn | 0.0239 | 0.224 | **9.4× faster** | ARI | 4.20e-08 / 4.24e-08 |
| Silhouette: 10,000 × 10, 5 clusters | scikit-learn | 0.893 | 1.64 | **1.8× faster** | silhouette | 0.6051 / 0.6051 |

**Score differences.** Where scores differ, the cause is a different definition, not a bug:
* *Sobel*: DSML returns the unscaled magnitude `hypot(gx, gy)`; scikit-image divides each kernel by
  4 and takes the root mean square of the two directions, a factor of 4·√2 = 5.66 (0.2268 / 0.0401).
* *HOG*: DSML always normalises overlapping 2×2-cell blocks (255² blocks × 36 = 2,340,900 values);
  the reference was called with `cells_per_block=(1, 1)` (256² × 9 = 589,824), so DSML did more work.
* *Harris*: both keep 3×3 local maxima above 1% of the strongest response, but scikit-image treats
  pixels outside the image as black. That creates false corners along the border, whose response is
  14 times the strongest real one here, so the 1% threshold removes nearly all real corners (380 left).
  DSML repeats the border pixels. With `mode="nearest"`, scikit-image finds 55,233 corners on this
  image, and on four real photos every DSML corner is also a scikit-image corner (115 of 115, 340
  of 341, 256 of 256, 36 of 36).
* *WordPiece*: DSML adds every character and its `##` continuation form to the 5,000 BPE entries,
  giving 5,552.
* *JPEG encode*: DSML writes 4:4:4 with the Annex K tables; Pillow subsamples chroma 4:2:0 by default,
  hence half the size. *PNG encode*: both pick a filter per row; DSML's own deflate compresses less
  (1.3× larger). Decoding gives identical pixels.
* *L-BFGS*: DSML's line search is Armijo backtracking, so it stops at f = 4·10⁻⁴ on the 1,000-D
  Rosenbrock where SciPy's Wolfe search reaches 5·10⁻¹⁶. Nelder–Mead reaches 0 on both.
* *A2C*: Stable-Baselines3 A2C with default settings did not learn CartPole in 50k steps (return 9.6);
  DSML reaches 109 with this seed. Single seeds vary a lot, so DSML's agents were also trained with many:
  A2C averages 133 ± 4 over 200 seeds, DQN 182 ± 5 over 40 (135.7 is an unlucky one) and PPO 168 ± 2 over 500.
* *DDPG and TD3*: the scores are averages over 20 random starting positions, which differ between the two
  sides. Over 12 training seeds DSML's DDPG averages -172 (worst -182) and its TD3 -175 (worst -192). Other
  programs used 15–57% of the processor meanwhile; the times are the fastest of three runs.
* *LSTM and GRU*: same architecture and data; with 3 epochs the accuracies differ by initialisation
  (0.74 vs 0.63 and 0.61 vs 0.64).
* *Label propagation (graph)*: networkx uses asynchronous label propagation, DSML the semi-synchronous
  variant; DSML's partition has higher modularity (0.239 vs 0.138).
* *Sum of `norm.ppf`*: both sums are rounding noise around zero.

**Fixed while benchmarking.** The first (smoke) run found these. "Before" is from that run, built in
the `dev-opt` profile; "on 2026-12-22" is a `release` run. Release is only 5–15% faster than `dev-opt` on
these jobs (CNN: 8.4 s against 7.85 s), so nearly all of each gain is the fix:

| workload | before | on 2026-12-22 | cause and fix |
|---|---|---|---|
| BPETrain | 48.2 s (135× slower than HF) | 0.24 s | recounted every pair after each merge; now integer symbols, incremental pair counts and a lazy max-heap (identical merges) |
| WordPieceTrain | 51.6 s | 0.53 s | trained BPE, then re-tokenised every occurrence of every word; now each distinct word once |
| BPEEncode | 20.9 s | 0.84 s | string merges per word; now merge ranks on integer ids and `encode_batch` over documents in parallel |
| VectorSearch | timed out (> 600 s) | 0.47 s | both sides timed out. The reference hung because scikit-learn and FAISS loaded two OpenMP runtimes (fixed in the script); DSML scored one query at a time and now has `search_batch`: blocked matrix products and a parallel top-k |
| TransformerTrain / GPTTrain | 202 s / 443 s | 54 s / 118 s | broadcasts went through index maps, `permute` was element by element, and small batched products ran serially; now direct broadcast loops, tiled transposes and per-head products on a persistent worker pool |
| CNNTrain | 45.2 s | 7.9 s | `conv2d` forward and backward ran one sample at a time; now per sample on the worker pool, with weight gradients summed in sample order |
| Word2Vec | 46.9 s | 6.2 s | single-threaded; now Hogwild over 12 workers with frequent-word subsampling (`workers`, `sample`) |
| BM25 | 54.1 s | 1.26 s | scored every document per query; now an inverted index (identical scores) |
| Cholesky / Inverse / SVD | 1.73 s / 2.83 s / 10.2 s | 0.54 s / 0.64 s / 1.96 s | scalar loops; now SIMD rows, parallel trailing updates, and QR-first Jacobi on contiguous rows for tall SVD |
| GaussianProcessOpt | 43.9 s | 7.7 s | distances recomputed for every length-scale candidate; now once, with candidates scored in parallel |
| GaussianBlur | 1.07 s | 0.031 s | full 2-D kernel; now separable and row-parallel |
| PageRank | score mismatch | matches | the benchmark used edge weights on the DSML side only |
| TPE / GPBayesOpt | wrong optimum | matches | the benchmark minimised a function the DSML optimisers maximise |
| GridSearchCV reference | timed out | 5.25 s | the driver read worker output through pipes; scikit-learn's warning flood filled them and deadlocked |

No workload is slower than its reference any more. Attention is level with PyTorch, not ahead of it: over 40 calls in
a row the median was about 8 ms for DSML and 8.4 ms for PyTorch, whose best call took 5.4 ms.

## Reading these numbers honestly

* **Noise.** Run-to-run noise is about ±30%, so treat ratios under 1.5× as a tie.
* **Single-row predictions** are where DSML gains most. scikit-learn spends 0.1–10 ms per call on Python-level
  input checks and dispatch, while DSML takes microseconds, even when called from Python.
* **Clear weak spots**:
  * `KNeighborsClassifier`: DSML builds a KD-tree only for Euclidean data with **≤ 16 features**. With 20
    features it falls back to parallel brute force. A ball tree is not implemented.
  * `matmul` on small inputs: DSML starts threads for each product, while OpenBLAS keeps its own running. At
    512 × 512 the two are level at best and NumPy's fastest calls are faster (1.4 ms against 2.1 ms over 101 calls);
    at 128 × 128 and 256 × 256 NumPy is 2–3× faster. At 1024 × 1024 they are level.

To reproduce, run:

```bash
python scripts/bench_vs_sklearn.py          # needs scikit-learn and NumPy
cargo run --release -p dsml --example bench   # DSML alone
```
