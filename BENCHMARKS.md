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
| Date | 2026-12-14 |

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
| LogisticRegression | 19.7 | 8.9 | 2.2× slower | 0.50 | 157 | **314.2× faster** | 0.21 | 0.19 | 1.1× slower | 0.844 / 0.844 |
| GaussianNB | 2.1 | 3.2 | **1.5× faster** | 0.50 | 143 | **286.2× faster** | 0.69 | 0.47 | 1.5× slower | 0.839 / 0.839 |
| KNeighborsClassifier | 22.1 | 1.1 | 19.6× slower | 395 | 956 | **2.4× faster** | 190 | 30.9 | 6.2× slower | 0.802 / 0.802 |
| DecisionTreeClassifier | 184 | 238 | **1.3× faster** | 0.10 | 119 | **1194.0× faster** | 0.17 | 0.72 | **4.3× faster** | 0.768 / 0.763 |
| RandomForestClassifier | 701 | 809 | **1.2× faster** | 19.6 | 9712 | **495.5× faster** | 9.7 | 52.8 | **5.4× faster** | 0.843 / 0.840 |
| GradientBoostingClassifier | 4748 | 6850 | **1.4× faster** | 1.7 | 429 | **252.4× faster** | 2.9 | 3.9 | **1.4× faster** | 0.843 / 0.843 |
| HistGradientBoostingClassifier | 389 | 397 | about equal | 3.4 | 2085 | **613.1× faster** | 10.0 | 4.1 | 2.5× slower | 0.839 / 0.841 |
| SVC | 103 | 118 | **1.1× faster** | 24.5 | 343 | **14.0× faster** | 11.1 | 69.8 | **6.3× faster** | 0.834 / 0.834 |
| LinearRegression | 34.2 | 6.0 | 5.7× slower | 0.10 | 175 | **1747.0× faster** | 0.05 | 0.27 | **5.4× faster** | 1.000 / 1.000 |
| Ridge | 1.8 | 3.2 | **1.8× faster** | 0.10 | 166 | **1658.0× faster** | 0.04 | 0.14 | **3.5× faster** | 1.000 / 1.000 |
| RandomForestRegressor | 1954 | 2314 | **1.2× faster** | 15.1 | 8332 | **551.8× faster** | 13.4 | 41.2 | **3.1× faster** | 0.848 / 0.846 |
| KMeans | 1473 | 873 | 1.7× slower | – | – | – | – | – | – | – |
| PCA | 4.5 | 2.8 | 1.6× slower | – | – | – | – | – | – | – |
| StandardScaler | 1.8 | 4.6 | **2.6× faster** | – | – | – | – | – | – | – |
| matmul 512x512 | 7.3 | 2.8 | 2.6× slower | – | – | – | – | – | – | – |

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

## Reading these numbers honestly

* **Noise.** Run-to-run noise is about ±30%, so treat ratios under 1.5× as a tie.
* **Single-row predictions** are where DSML gains most. scikit-learn spends 0.1–10 ms per call on Python-level
  input checks and dispatch, while DSML takes microseconds, even when called from Python.
* **Clear weak spots**:
  * `KNeighborsClassifier`: DSML builds a KD-tree only for Euclidean data with **≤ 16 features**. With 20
    features it falls back to parallel brute force. A ball tree is not implemented.
  * `LinearRegression` solves least squares through an SVD pseudo-inverse. That is robust to collinear features,
    but slower than scikit-learn and than DSML's own `Ridge`.
  * `matmul`, PCA and KMeans: DSML's matrix kernel is a row-wise AVX2 `axpy` with runtime CPU detection,
    threaded for large products. It is **not** cache-blocked or BLAS-tuned, while NumPy uses OpenBLAS or MKL.
    See the [roadmap](ROADMAP.md).
  * `HistGradientBoostingClassifier` batch prediction is about 2.5× slower than scikit-learn.

To reproduce, run:

```bash
python scripts/bench_vs_sklearn.py          # needs scikit-learn and NumPy
cargo run --release -p dsml --example bench   # DSML alone
```
