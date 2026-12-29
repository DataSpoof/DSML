//! Worker for `scripts/bench_algos.py`: fits one DSML algorithm on a dataset written by that script
//! and prints `{"fit_s", "predict_s", "score"}` as JSON.
//!
//! `bench_algos <dir> <kind> <name> <params-json> <prep>`
//!
//! * kind `estimator`: score is accuracy (classifiers) or R² (regressors) on the test rows.
//! * kind `transformer`: score is the number of output columns.
//! * kind `cluster`: fit_predict on the training rows; score is the adjusted Rand index against the
//!   generating blob (outliers are their own label).
//! * kind `anomaly`: fit on the training rows; score is the ROC AUC of the test rows' outlier scores.
//! * kind `tsne`: score is the final KL divergence.
//!
//! `prep` transforms the data identically to the Python side: `none`, `abs` (|X|), `bin`
//! (integers 0..11), `nan` (10% of cells missing), `pos` (y = exp(y / 2σ)) or `x1` (first column).
use dsml_core::json::Json;
use dsml_core::{Clusterer, Matrix, ParamValue, Params, Transformer};
use dsml_learn::{anomaly, cluster, decomposition, feature_selection, linear, preprocessing, svm};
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

fn num(p: &Params, k: &str, d: f64) -> f64 {
    match p.get(k) {
        Some(ParamValue::Int(v)) => *v as f64,
        Some(ParamValue::Float(v)) => *v,
        None => d,
        Some(v) => panic!("{k}: not a number: {v:?}"),
    }
}

fn int(p: &Params, k: &str, d: usize) -> usize {
    num(p, k, d as f64) as usize
}

fn prep(kind: &str, xtr: &mut Matrix, xte: &mut Matrix, ytr: &mut [f64], yte: &mut [f64]) {
    match kind {
        "none" => {}
        "abs" | "bin" | "nan" => {
            for x in [&mut *xtr, &mut *xte] {
                for i in 0..x.nrows() {
                    for j in 0..x.ncols() {
                        let v = x.get(i, j);
                        let w = match kind {
                            "abs" => v.abs(),
                            "bin" => (v * 2.0 + 6.0).floor().clamp(0.0, 11.0),
                            _ if (i * 7 + j * 13) % 10 == 0 => f64::NAN,
                            _ => v,
                        };
                        x.set(i, j, w);
                    }
                }
            }
        }
        "pos" => {
            let n = ytr.len() as f64;
            let mean = ytr.iter().sum::<f64>() / n;
            let sd = (ytr.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
            for y in ytr.iter_mut().chain(yte.iter_mut()) {
                *y = (*y / (2.0 * sd)).exp();
            }
        }
        "x1" => {
            *xtr = xtr.select_cols(&[0]);
            *xte = xte.select_cols(&[0]);
        }
        _ => panic!("unknown prep {kind}"),
    }
}

fn transformer(name: &str, p: &Params) -> Box<dyn Transformer> {
    let n = int(p, "n_components", 10);
    match name {
        "IncrementalPCA" => {
            let mut t = decomposition::IncrementalPCA::new(n);
            t.batch_size = int(p, "batch_size", t.batch_size);
            Box::new(t)
        }
        "KernelPCA" => {
            let mut t = decomposition::KernelPCA::new(n, "rbf");
            t.gamma = Some(num(p, "gamma", 0.05));
            Box::new(t)
        }
        "FastICA" => {
            let mut t = decomposition::FastICA::new(n);
            t.max_iter = int(p, "max_iter", t.max_iter);
            t.tol = num(p, "tol", t.tol);
            Box::new(t)
        }
        "NMF" => {
            let mut t = decomposition::NMF::new(n);
            t.max_iter = int(p, "max_iter", t.max_iter);
            t.tol = num(p, "tol", t.tol);
            Box::new(t)
        }
        "FactorAnalysis" => Box::new(decomposition::FactorAnalysis::new(n)),
        "TargetEncoder" => Box::new(preprocessing::TargetEncoder::new(num(p, "smooth", 1.0))),
        "SelectKBest" => Box::new(feature_selection::SelectKBest::new(
            "f_classif",
            int(p, "k", 10),
        )),
        "RFE" => Box::new(feature_selection::RFE::new(
            Box::new(linear::LogisticRegression::default()),
            int(p, "n_features_to_select", 10),
        )),
        _ => dsml_learn::registry::make_transformer(name, p).expect("transformer"),
    }
}

fn clusterer(name: &str, p: &Params) -> Box<dyn Clusterer> {
    let k = int(p, "n_clusters", 5);
    match name {
        "DBSCAN" => Box::new(cluster::Dbscan::new(
            num(p, "eps", 3.0),
            int(p, "min_samples", 5),
        )),
        "OPTICS" => {
            let mut c = cluster::Optics::new(int(p, "min_samples", 5));
            c.eps_extract = Some(num(p, "eps", 3.0));
            Box::new(c)
        }
        "HDBSCAN" => Box::new(cluster::Hdbscan::new(int(p, "min_cluster_size", 50))),
        "MeanShift" => Box::new(cluster::MeanShift {
            bandwidth: Some(num(p, "bandwidth", 4.0)),
            ..Default::default()
        }),
        "AgglomerativeClustering" => Box::new(cluster::AgglomerativeClustering::new(k, "ward")),
        "SpectralClustering" => {
            let mut c = cluster::SpectralClustering::new(k);
            c.gamma = num(p, "gamma", 0.05);
            Box::new(c)
        }
        "Birch" => Box::new(cluster::Birch::new(num(p, "threshold", 1.5), Some(k))),
        "GaussianMixture" => Box::new(cluster::GaussianMixture::new(int(p, "n_components", 5))),
        "AffinityPropagation" => Box::new(cluster::AffinityPropagation::default()),
        _ => panic!("unknown clusterer {name}"),
    }
}

/// Outlier scores (higher = more anomalous) for `xte` after fitting on `xtr`.
fn anomaly_scores(name: &str, p: &Params, xtr: &Matrix, xte: &Matrix) -> (f64, f64, Vec<f64>) {
    let t = Instant::now();
    let neg = |v: Vec<f64>| v.into_iter().map(|s| -s).collect::<Vec<_>>();
    match name {
        "IsolationForest" => {
            let mut m = anomaly::IsolationForest::default();
            m.fit(xtr).expect("fit");
            let fit = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let s = neg(m.score_samples(xte).expect("score"));
            (fit, t.elapsed().as_secs_f64(), s)
        }
        "LocalOutlierFactor" => {
            let mut m = anomaly::LocalOutlierFactor::new(int(p, "n_neighbors", 20));
            m.novelty = true;
            m.fit(xtr).expect("fit");
            let fit = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let s = neg(m.score_samples(xte).expect("score"));
            (fit, t.elapsed().as_secs_f64(), s)
        }
        "EllipticEnvelope" => {
            let mut m = anomaly::EllipticEnvelope::default();
            m.fit(xtr).expect("fit");
            let fit = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let s = neg(m.score_samples(xte).expect("score"));
            (fit, t.elapsed().as_secs_f64(), s)
        }
        "OneClassSVM" => {
            let mut m = svm::OneClassSVM::default();
            m.nu = num(p, "nu", 0.05);
            m.fit_unsupervised(xtr).expect("fit");
            let fit = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let s = neg(m.score_samples(xte).expect("score"));
            (fit, t.elapsed().as_secs_f64(), s)
        }
        _ => panic!("unknown anomaly detector {name}"),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (dir, kind, name, prep_kind) = (&a[0], a[1].as_str(), a[2].as_str(), a[4].as_str());
    let mut p = params(&a[3]);
    let supervised = matches!(p.remove("supervised"), Some(ParamValue::Bool(true)));
    let meta = Json::parse(&std::fs::read_to_string(format!("{dir}/meta.json")).expect("meta"))
        .expect("meta.json");
    let d = meta.req_f64("d").expect("d") as usize;
    let load = |f: &str| {
        let v = read_f64(&format!("{dir}/{f}"));
        Matrix::from_vec(v.len() / d, d, v).expect("shape")
    };
    let (mut xtr, mut xte) = (load("Xtr.f64"), load("Xte.f64"));
    let mut ytr = read_f64(&format!("{dir}/ytr.f64"));
    let mut yte = read_f64(&format!("{dir}/yte.f64"));
    prep(prep_kind, &mut xtr, &mut xte, &mut ytr, &mut yte);
    let out = |fit: f64, pred: f64, score: f64| {
        let s = if score.is_finite() {
            format!("{score:.6}")
        } else {
            "null".into()
        };
        println!("{{\"fit_s\": {fit:.6}, \"predict_s\": {pred:.6}, \"score\": {s}}}");
    };
    match kind {
        "estimator" => {
            let mut m = dsml_learn::registry::make_estimator(name, &p).expect("estimator");
            let t = Instant::now();
            m.fit(&xtr, &ytr).expect("fit");
            let fit = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let _ = m.predict(&xte).expect("predict");
            let pred = t.elapsed().as_secs_f64();
            out(fit, pred, m.score(&xte, &yte).expect("score"));
        }
        "transformer" => {
            let mut m = transformer(name, &p);
            let t = Instant::now();
            let z = m
                .fit_transform(&xtr, supervised.then_some(&ytr[..]))
                .expect("fit_transform");
            let fit = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let _ = m.transform(&xte).expect("transform");
            out(fit, t.elapsed().as_secs_f64(), z.ncols() as f64);
        }
        "cluster" => {
            let mut m = clusterer(name, &p);
            let t = Instant::now();
            let labels = m.fit_predict(&xtr).expect("fit_predict");
            let fit = t.elapsed().as_secs_f64();
            let truth: Vec<i64> = ytr.iter().map(|&v| v as i64).collect();
            let ari =
                dsml_evaluation::clustering::adjusted_rand_score(&truth, &labels).expect("ari");
            out(fit, 0.0, ari);
        }
        "anomaly" => {
            let (fit, pred, scores) = anomaly_scores(name, &p, &xtr, &xte);
            let truth: Vec<f64> = yte.iter().map(|&v| f64::from(u8::from(v < 0.0))).collect();
            let auc =
                dsml_evaluation::classification::roc_auc_score(&truth, &scores, 1.0).expect("auc");
            out(fit, pred, auc);
        }
        "tsne" => {
            let mut m = decomposition::TSNE {
                learning_rate: num(&p, "learning_rate", 200.0),
                ..Default::default()
            };
            if num(&p, "barnes_hut", 0.0) > 0.0 {
                m.method = "barnes_hut".into();
            }
            let t = Instant::now();
            let _ = m.fit_transform(&xtr).expect("tsne");
            out(t.elapsed().as_secs_f64(), 0.0, m.kl_divergence_);
        }
        _ => panic!("unknown kind {kind}"),
    }
}
