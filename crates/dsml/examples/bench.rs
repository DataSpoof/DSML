//! Reproducible micro-benchmarks (std-only timing; median of N runs).
//! Run: `cargo run --release -p dsml --example bench`
//! Results are recorded in BENCHMARKS.md together with the machine they were measured on.

use dsml::core::{Estimator, Matrix, Rng};
use std::time::Instant;

fn median_ms<F: FnMut()>(runs: usize, mut f: F) -> f64 {
    let mut t: Vec<f64> = (0..runs)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[t.len() / 2]
}

fn bench_est(name: &str, mut m: Box<dyn Estimator>, x: &Matrix, y: &[f64]) {
    let fit = median_ms(3, || {
        m.fit(x, y).expect("fit");
    });
    let pred = median_ms(5, || {
        m.predict(x).expect("predict");
    });
    println!(
        "| {name:<34} | {:>6} × {:<3} | {fit:>10.1} | {pred:>10.2} |",
        x.nrows(),
        x.ncols()
    );
}

fn main() {
    println!("| task                               | data         | fit (ms)   | predict (ms) |");
    println!("|------------------------------------|--------------|------------|--------------|");
    let (x, y) = dsml::data::datasets::make_classification(10_000, 20, 10, 2, 1.0, 0);
    let p = dsml::core::Params::new();
    for name in [
        "LogisticRegression",
        "DecisionTreeClassifier",
        "RandomForestClassifier",
        "HistGradientBoostingClassifier",
        "GaussianNB",
        "KNeighborsClassifier",
    ] {
        bench_est(name, dsml::make_estimator(name, &p).expect("model"), &x, &y);
    }
    let (xr, yr, _) = dsml::data::datasets::make_regression(10_000, 20, 10, 1.0, 0);
    for name in ["LinearRegression", "Ridge", "RandomForestRegressor"] {
        bench_est(
            name,
            dsml::make_estimator(name, &p).expect("model"),
            &xr,
            &yr,
        );
    }
    let mut rng = Rng::new(0);
    let a = Matrix::from_fn(512, 512, |_, _| rng.normal());
    let b = Matrix::from_fn(512, 512, |_, _| rng.normal());
    let mm = median_ms(5, || {
        a.matmul(&b).expect("matmul");
    });
    println!("| matmul f64                         | 512 × 512    | {mm:>10.1} |            – |");
    let (xb, _, _) = dsml::data::datasets::make_blobs(10_000, 10, 8, 1.0, 0);
    let mut km = dsml::learn::cluster::KMeans::new(8);
    let kt = median_ms(3, || {
        dsml::core::Clusterer::fit_predict(&mut km, &xb).expect("kmeans");
    });
    println!("| KMeans (k=8)                       | 10000 × 10   | {kt:>10.1} |            – |");
}
