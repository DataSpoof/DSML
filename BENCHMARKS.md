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
| Date | 2026-12-15 (after the KNN GEMM, AVX2 matmul, parallel HGB predict and QR least-squares changes; the machine was also running builds, so KMeans and matmul timings are pessimistic) |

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
| LogisticRegression | 18.1 | 11.6 | 1.6× slower | 0.50 | 175 | **350.6× faster** | 0.22 | 0.29 | **1.3× faster** | 0.844 / 0.844 |
| GaussianNB | 2.1 | 4.0 | **1.9× faster** | 0.50 | 182 | **363.4× faster** | 0.68 | 0.71 | **1.1× faster** | 0.839 / 0.839 |
| KNeighborsClassifier | 0.83 | 1.6 | **1.9× faster** | 85.0 | 995 | **11.7× faster** | 61.3 | 30.2 | 2.0× slower | 0.802 / 0.802 |
| DecisionTreeClassifier | 198 | 256 | **1.3× faster** | 0.10 | 235 | **2351.0× faster** | 0.17 | 1.4 | **8.3× faster** | 0.768 / 0.763 |
| RandomForestClassifier | 579 | 780 | **1.3× faster** | 13.3 | 7489 | **563.1× faster** | 4.5 | 38.2 | **8.6× faster** | 0.843 / 0.840 |
| GradientBoostingClassifier | 5241 | 5762 | **1.1× faster** | 1.7 | 293 | **172.4× faster** | 3.1 | 2.8 | 1.1× slower | 0.843 / 0.843 |
| HistGradientBoostingClassifier | 493 | 448 | 1.1× slower | 3.7 | 2081 | **562.3× faster** | 3.3 | 4.4 | **1.3× faster** | 0.839 / 0.841 |
| SVC | 103 | 87.6 | 1.2× slower | 27.3 | 257 | **9.4× faster** | 13.2 | 58.6 | **4.4× faster** | 0.834 / 0.834 |
| LinearRegression | 5.1 | 3.8 | 1.3× slower | 0.20 | 85.2 | **426.0× faster** | 0.04 | 0.15 | **3.7× faster** | 1.000 / 1.000 |
| Ridge | 2.8 | 2.1 | 1.3× slower | 0.20 | 84.0 | **420.0× faster** | 0.07 | 0.13 | **1.8× faster** | 1.000 / 1.000 |
| RandomForestRegressor | 1922 | 2022 | **1.1× faster** | 13.1 | 8600 | **656.5× faster** | 18.8 | 38.4 | **2.0× faster** | 0.848 / 0.846 |
| KMeans | 1924 | 628 | 3.1× slower | – | – | – | – | – | – | – |
| PCA | 4.6 | 2.6 | 1.8× slower | – | – | – | – | – | – | – |
| StandardScaler | 1.9 | 4.5 | **2.4× faster** | – | – | – | – | – | – | – |
| matmul 512x512 | 5.0 | 2.5 | 2.0× slower | – | – | – | – | – | – | – |

DSML called **from Python** through `dsml_native` (`predict_buffer` on one NumPy row) takes the following time per
single-row prediction, compared with scikit-learn's time per row from the table above:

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
about 1.5×.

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

## Reading these numbers honestly

* **Noise.** Run-to-run noise is about ±30%, so treat ratios under 1.5× as a tie.
* **Single-row predictions** are where DSML gains most. scikit-learn spends 0.1–10 ms per call on Python-level
  input checks and dispatch, while DSML takes microseconds, even when called from Python.
* **Clear weak spots**:
  * `KNeighborsClassifier`: DSML builds a KD-tree only for Euclidean data with **≤ 16 features**. With 20
    features it falls back to parallel brute force. A ball tree is not implemented.
  * `LinearRegression` solves least squares through an SVD pseudo-inverse. That is robust to collinear features,
    but slower than scikit-learn and than DSML's own `Ridge`.
  * `matmul` and PCA on small inputs: DSML's packed, cache-blocked 6×8 kernel (AVX2/NEON) reaches about
    140 GFLOP/s on large products on this machine, but OpenBLAS/MKL is still ahead on small matrices,
    where packing overhead dominates.
  * The table above was measured before the large-dataset work (histogram trees, the HGB rewrite, Hamerly
    KMeans). See [Large datasets](#large-datasets) for current numbers.

To reproduce, run:

```bash
python scripts/bench_vs_sklearn.py          # needs scikit-learn and NumPy
cargo run --release -p dsml --example bench   # DSML alone
```
