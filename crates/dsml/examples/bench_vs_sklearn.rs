//! DSML side of the DSML-vs-scikit-learn benchmark. Run through `scripts/bench_vs_sklearn.py`,
//! which runs scikit-learn on the same `.npy` files with the same hyper-parameters.
//!
//! Usage: `cargo run --release -p dsml --example bench_vs_sklearn -- <data-dir>`
//! Writes the datasets to `<data-dir>` and prints one tab-separated line per task:
//! `task  fit_ms  predict_ms  single_row_us  score`.

use dsml::core::{Clusterer, Estimator, Matrix, ParamValue, Params, Rng, Transformer};
use dsml::learn::cluster::KMeans;
use dsml::learn::decomposition::PCA;
use dsml::learn::preprocessing::StandardScaler;
use std::time::Instant;

fn median<F: FnMut()>(runs: usize, mut f: F) -> f64 {
    let mut t: Vec<f64> = (0..runs)
        .map(|_| {
            let s = Instant::now();
            f();
            s.elapsed().as_secs_f64()
        })
        .collect();
    t.sort_by(f64::total_cmp);
    t[t.len() / 2]
}

fn save(dir: &str, name: &str, m: &Matrix) {
    let bytes = dsml::serialization::npy::to_npy(m);
    std::fs::write(format!("{dir}/{name}.npy"), bytes).expect("write npy");
}

fn column(v: &[f64]) -> Matrix {
    Matrix::from_vec(v.len(), 1, v.to_vec()).expect("column")
}

struct Split {
    xtr: Matrix,
    ytr: Vec<f64>,
    xte: Matrix,
    yte: Vec<f64>,
}

fn split(x: &Matrix, y: &[f64], n_train: usize) -> Split {
    let tr: Vec<usize> = (0..n_train).collect();
    let te: Vec<usize> = (n_train..x.nrows()).collect();
    Split {
        xtr: x.select_rows(&tr),
        ytr: y[..n_train].to_vec(),
        xte: x.select_rows(&te),
        yte: y[n_train..].to_vec(),
    }
}

fn accuracy(p: &[f64], y: &[f64]) -> f64 {
    p.iter().zip(y).filter(|(a, b)| a == b).count() as f64 / y.len() as f64
}

fn r2(p: &[f64], y: &[f64]) -> f64 {
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let ss_res: f64 = p.iter().zip(y).map(|(a, b)| (a - b).powi(2)).sum();
    let ss_tot: f64 = y.iter().map(|b| (b - mean).powi(2)).sum();
    1.0 - ss_res / ss_tot
}

fn bench(name: &str, params: &[(&str, &str)], s: &Split, regression: bool) {
    let mut p = Params::new();
    for (k, v) in params {
        let value: ParamValue = if let Ok(i) = v.parse::<i64>() {
            ParamValue::Int(i)
        } else if let Ok(f) = v.parse::<f64>() {
            ParamValue::Float(f)
        } else if let Ok(b) = v.parse::<bool>() {
            ParamValue::Bool(b)
        } else {
            ParamValue::Str(v.to_string())
        };
        p.insert(k.to_string(), value);
    }
    let mut m: Box<dyn Estimator> = dsml::make_estimator(name, &p).expect("model");
    let fit = median(3, || m.fit(&s.xtr, &s.ytr).expect("fit"));
    let pred = median(5, || {
        m.predict(&s.xte).expect("predict");
    });
    let one = Matrix::row_vector(s.xte.row(0));
    let single = median(201, || {
        m.predict(&one).expect("predict one");
    });
    let yhat = m.predict(&s.xte).expect("predict");
    let score = if regression {
        r2(&yhat, &s.yte)
    } else {
        accuracy(&yhat, &s.yte)
    };
    println!(
        "{name}\t{:.2}\t{:.2}\t{:.1}\t{score:.4}",
        fit * 1e3,
        pred * 1e3,
        single * 1e6
    );
}

fn main() {
    let dir = std::env::args()
        .nth(1)
        .expect("usage: bench_vs_sklearn <data-dir>");
    std::fs::create_dir_all(&dir).expect("data dir");

    let (x, y) = dsml::data::datasets::make_classification(12_000, 20, 10, 2, 1.0, 0);
    let c = split(&x, &y, 10_000);
    let (xr, yr, _) = dsml::data::datasets::make_regression(12_000, 20, 10, 1.0, 0);
    let r = split(&xr, &yr, 10_000);
    let small = split(
        &c.xtr.select_rows(&(0..2_500).collect::<Vec<_>>()),
        &c.ytr[..2_500],
        2_000,
    );
    for (n, s) in [("cls", &c), ("reg", &r), ("svc", &small)] {
        save(&dir, &format!("{n}_xtr"), &s.xtr);
        save(&dir, &format!("{n}_ytr"), &column(&s.ytr));
        save(&dir, &format!("{n}_xte"), &s.xte);
        save(&dir, &format!("{n}_yte"), &column(&s.yte));
    }

    bench("LogisticRegression", &[("max_iter", "200")], &c, false);
    bench("GaussianNB", &[], &c, false);
    bench("KNeighborsClassifier", &[("n_neighbors", "5")], &c, false);
    bench("DecisionTreeClassifier", &[], &c, false);
    bench(
        "RandomForestClassifier",
        &[("n_estimators", "100")],
        &c,
        false,
    );
    bench(
        "GradientBoostingClassifier",
        &[("n_estimators", "100"), ("max_depth", "3")],
        &c,
        false,
    );
    bench(
        "HistGradientBoostingClassifier",
        &[("max_iter", "100")],
        &c,
        false,
    );
    bench("SVC", &[("probability", "false")], &small, false);
    bench("LinearRegression", &[], &r, true);
    bench("Ridge", &[("alpha", "1.0")], &r, true);
    bench(
        "RandomForestRegressor",
        &[("n_estimators", "100")],
        &r,
        true,
    );

    // unsupervised / preprocessing (time = fit + transform on the training set)
    let km = median(3, || {
        KMeans::new(8).fit_predict(&c.xtr).expect("kmeans");
    });
    println!("KMeans\t{:.2}\t-\t-\t-", km * 1e3);
    let pca = median(5, || {
        PCA::new(10).fit_transform(&c.xtr, None).expect("pca");
    });
    println!("PCA\t{:.2}\t-\t-\t-", pca * 1e3);
    let sc = median(5, || {
        StandardScaler::new()
            .fit_transform(&c.xtr, None)
            .expect("scaler");
    });
    println!("StandardScaler\t{:.2}\t-\t-\t-", sc * 1e3);
    let mut rng = Rng::new(0);
    let a = Matrix::from_fn(512, 512, |_, _| rng.normal());
    let b = Matrix::from_fn(512, 512, |_, _| rng.normal());
    let mm = median(5, || {
        a.matmul(&b).expect("matmul");
    });
    println!("matmul 512x512\t{:.2}\t-\t-\t-", mm * 1e3);
}
