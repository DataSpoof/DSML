//! DSML side of the large-dataset benchmark (`scripts/bench_large.py`): one job per process,
//! so the driver can record each job's peak memory.
//!
//! ```text
//! bench_large <data-dir> <kind> <name> <params-json> [predict-rows]
//! ```
//!
//! `<data-dir>` holds `Xtr.f64`, `ytr.f64`, `Xte.f64`, `yte.f64` (little-endian f64, row-major)
//! and `meta.json` (`n_train`, `n_test`, `d`). Kinds:
//!
//! * `estimator`: fit on the training set, predict the test set (or its first `predict-rows`
//!   rows), score;
//! * `transformer`: fit + transform the training set;
//! * `kmeans` / `minibatch_kmeans`: fit, then predict the test set;
//! * `csv` / `parquet`: read the file named by `params.path` into a DataFrame and a matrix.
//!
//! Prints one JSON line: `{"fit_s": .., "predict_s": .., "score": ..}`.

use dsml_core::json::Json;
use dsml_core::{Clusterer, Matrix, ParamValue, Params};
use dsml_learn::cluster::{KMeans, MiniBatchKMeans};
use dsml_learn::registry::{make_estimator, make_transformer};
use std::time::Instant;

fn read_f64(path: &str) -> Vec<f64> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect()
}

fn params(text: &str) -> Params {
    let mut p = Params::new();
    let j = Json::parse(text).expect("params JSON");
    for (k, v) in j.as_object().expect("params object") {
        let pv = match v {
            Json::Null => ParamValue::None,
            Json::Bool(b) => ParamValue::Bool(*b),
            Json::Number(n) if n.fract() == 0.0 => ParamValue::Int(*n as i64),
            Json::Number(n) => ParamValue::Float(*n),
            Json::String(s) => ParamValue::Str(s.clone()),
            _ => panic!("unsupported param {k}"),
        };
        p.insert(k.clone(), pv);
    }
    p
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if let Some(t) = std::env::var("DSML_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        dsml_core::parallel::set_num_threads(t);
    }
    let (dir, kind, name, ptext) = (&a[0], &a[1], &a[2], &a[3]);
    let predict_rows: Option<usize> = a.get(4).map(|v| v.parse().expect("predict-rows"));
    let p = params(ptext);
    let out = |fit: f64, pred: f64, score: f64| {
        println!(
            "{{\"fit_s\": {fit:.6}, \"predict_s\": {pred:.6}, \"score\": {}}}",
            if score.is_finite() {
                format!("{score:.6}")
            } else {
                "null".into()
            }
        );
    };
    if kind == "csv" || kind == "parquet" {
        let path = match p.get("path") {
            Some(ParamValue::Str(s)) => s.clone(),
            _ => panic!("params.path is required"),
        };
        let t = Instant::now();
        let df = if kind == "csv" {
            dsml_data::read_csv(&path, &dsml_data::CsvOptions::default()).expect("read_csv")
        } else {
            dsml_data::read_parquet_file(&path).expect("read_parquet")
        };
        let m = df.to_matrix(None).expect("to_matrix");
        out(t.elapsed().as_secs_f64(), 0.0, m.nrows() as f64);
        return;
    }
    let meta =
        Json::parse(&std::fs::read_to_string(format!("{dir}/meta.json")).expect("meta.json"))
            .expect("meta");
    let d = meta.req_f64("d").expect("d") as usize;
    let load = |f: &str| {
        let v = read_f64(&format!("{dir}/{f}"));
        Matrix::from_vec(v.len() / d, d, v).expect("shape")
    };
    let xtr = load("Xtr.f64");
    let ytr = read_f64(&format!("{dir}/ytr.f64"));
    let mut xte = load("Xte.f64");
    let mut yte = read_f64(&format!("{dir}/yte.f64"));
    if let Some(r) = predict_rows {
        let r = r.min(xte.nrows());
        xte = xte.select_rows(&(0..r).collect::<Vec<_>>());
        yte.truncate(r);
    }
    match kind.as_str() {
        "estimator" => {
            // "categorical_features": "4,5,6" — native categorical splits (boosting)
            let mut p = p.clone();
            let cats: Option<Vec<usize>> = match p.remove("categorical_features") {
                Some(ParamValue::Str(s)) => Some(
                    s.split(',')
                        .map(|v| v.trim().parse().expect("feature index"))
                        .collect(),
                ),
                _ => None,
            };
            let mut m: Box<dyn dsml_core::Estimator> = match (cats, name.as_str()) {
                (Some(c), "HistGradientBoostingClassifier") => {
                    let mut h = dsml_learn::hist_gb::HistGradientBoostingClassifier::default();
                    h.categorical_features = c;
                    dsml_core::Estimator::set_params(&mut h, &p).expect("params");
                    Box::new(h)
                }
                (Some(_), _) => {
                    panic!("categorical_features is only wired for HistGradientBoostingClassifier")
                }
                (None, _) => make_estimator(name, &p).expect("estimator"),
            };
            let t = Instant::now();
            m.fit(&xtr, &ytr).expect("fit");
            let fit = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let _ = m.predict(&xte).expect("predict");
            let pred = t.elapsed().as_secs_f64();
            out(fit, pred, m.score(&xte, &yte).expect("score"));
        }
        "transformer" => {
            let mut m = make_transformer(name, &p).expect("transformer");
            let t = Instant::now();
            let z = m.fit_transform(&xtr, None).expect("fit_transform");
            out(t.elapsed().as_secs_f64(), 0.0, z.ncols() as f64);
        }
        "kmeans" | "minibatch_kmeans" => {
            let get = |k: &str, dflt: usize| match p.get(k) {
                Some(ParamValue::Int(v)) => *v as usize,
                _ => dflt,
            };
            let mut m: Box<dyn Clusterer> = if kind == "kmeans" {
                let mut km = KMeans::new(get("n_clusters", 8));
                km.n_init = get("n_init", 1);
                km.max_iter = get("max_iter", 100);
                if let Some(ParamValue::Str(a)) = p.get("algorithm") {
                    km.algorithm = a.clone();
                }
                Box::new(km)
            } else {
                let mut km = MiniBatchKMeans::new(get("n_clusters", 8));
                km.batch_size = get("batch_size", 1024);
                km.max_iter = get("max_iter", 100);
                Box::new(km)
            };
            let t = Instant::now();
            m.fit_predict(&xtr).expect("fit");
            let fit = t.elapsed().as_secs_f64();
            let t = Instant::now();
            m.predict(&xte).expect("predict");
            out(fit, t.elapsed().as_secs_f64(), f64::NAN);
        }
        other => panic!("unknown kind {other}"),
    }
}
