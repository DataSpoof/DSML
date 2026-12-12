# Benchmarks

These numbers are **measured, not projected**. They come from
`cargo run --release -p dsml --example bench`, which reports the median of 3 fit runs and 5 predict runs
using only `std::time::Instant`. No comparison with scikit-learn was run on this machine, because
scikit-learn and NumPy are not installed there. The CI `python` job runs `python/tests/test_sklearn_compat.py`,
which compares **accuracy and R²** against scikit-learn rather than speed.

## Machine

| | |
|---|---|
| CPU | Intel Core i7-10750H @ 2.60 GHz (6 cores / 12 threads) |
| RAM | 16 GB |
| OS | Windows 11 Home (10.0.26200) |
| Toolchain | rustc 1.97.0, `--release` (opt-level 3), no `target-cpu=native` |
| Date | 2026-12-07 |

## Results (DSML v0.1.0)

Prediction is timed on the full training matrix.

| task                               | data         | fit (ms)   | predict (ms) |
|------------------------------------|--------------|------------|--------------|
| LogisticRegression                 |  10000 × 20  |       32.3 |       2.42 |
| DecisionTreeClassifier             |  10000 × 20  |      433.4 |       1.97 |
| RandomForestClassifier             |  10000 × 20  |      886.1 |    1071.21 |
| HistGradientBoostingClassifier     |  10000 × 20  |     2419.8 |     129.32 |
| GaussianNB                         |  10000 × 20  |        4.8 |       9.73 |
| KNeighborsClassifier               |  10000 × 20  |        1.8 |    3027.27 |
| LinearRegression                   |  10000 × 20  |      153.3 |       0.44 |
| Ridge                              |  10000 × 20  |        6.3 |       0.57 |
| RandomForestRegressor              |  10000 × 20  |     5064.1 |    2046.09 |
| matmul f64                         | 512 × 512    |       17.3 |            – |
| KMeans (k=8)                       | 10000 × 10   |      830.0 |            – |

## Reading these numbers honestly

* **Clear weak spots**:
  * `KNeighborsClassifier` predict: DSML builds a KD-tree only for Euclidean data with **≤ 16 features**. This
    benchmark has 20 features, so prediction falls back to parallel brute force, which is O(n²) here. A ball tree is not implemented.
  * Random-forest **fit** is parallel, but **predict** walks each tree row by row with no batching.
* `LinearRegression` solves least squares through an SVD pseudo-inverse. That is robust to collinear features,
  but much slower than `Ridge`, which solves the regularised normal equations.
* `matmul` is a row-wise AVX2 `axpy` kernel (with runtime CPU detection) that runs on threads for large products. It is
  **not** cache-blocked or BLAS-tuned; see the [roadmap](ROADMAP.md).

To reproduce, run:

```bash
cargo run --release -p dsml --example bench
```
