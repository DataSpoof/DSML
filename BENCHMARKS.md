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
