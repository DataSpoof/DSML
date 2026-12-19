//! Sparse one-hot boosting benchmark: `bench_sparse <rows> <groups> <levels>`.
//! Rows have one active level per group; the label depends on a few levels.
//!
//! `bench_sparse <dir> [max_iter]` instead loads a CSR dataset written as
//! `{tr,te}_indptr.u64`, `{tr,te}_indices.u32`, `{tr,te}_data.f32`, `y{tr,te}.f64` and `meta.json`
//! (field `d`), and also reports test log-loss.
use dsml_core::json::Json;
use dsml_core::{CooMatrix, CsrMatrix, Estimator, Rng};
use dsml_learn::hist_gb::HistGradientBoostingClassifier;
use std::time::Instant;

fn read<T: Copy>(path: &str, conv: fn(&[u8]) -> T, width: usize) -> Vec<T> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    b.chunks_exact(width).map(conv).collect()
}

fn load_csr(dir: &str, split: &str, cols: usize) -> (CsrMatrix, Vec<f64>) {
    let indptr: Vec<usize> = read(
        &format!("{dir}/{split}_indptr.u64"),
        |c| u64::from_le_bytes(c.try_into().unwrap()) as usize,
        8,
    );
    let indices: Vec<usize> = read(
        &format!("{dir}/{split}_indices.u32"),
        |c| u32::from_le_bytes(c.try_into().unwrap()) as usize,
        4,
    );
    let data: Vec<f64> = read(
        &format!("{dir}/{split}_data.f32"),
        |c| f64::from(f32::from_le_bytes(c.try_into().unwrap())),
        4,
    );
    let y: Vec<f64> = read(
        &format!("{dir}/y{split}.f64"),
        |c| f64::from_le_bytes(c.try_into().unwrap()),
        8,
    );
    let rows = indptr.len() - 1;
    assert_eq!(rows, y.len(), "{split}: rows vs labels");
    let x = CsrMatrix {
        rows,
        cols,
        indptr,
        indices,
        data,
    };
    (x, y)
}

fn from_dir(dir: &str, max_iter: usize) {
    let meta =
        Json::parse(&std::fs::read_to_string(format!("{dir}/meta.json")).expect("meta.json"))
            .expect("json");
    let cols = meta
        .as_object()
        .expect("object")
        .iter()
        .find(|(k, _)| k.as_str() == "d")
        .map(|(_, v)| match v {
            Json::Number(n) => *n as usize,
            _ => panic!("d"),
        })
        .expect("d");
    let (xtr, ytr) = load_csr(dir, "tr", cols);
    let (xte, yte) = load_csr(dir, "te", cols);
    let mut m = HistGradientBoostingClassifier::new(max_iter, 0.1);
    let t = Instant::now();
    m.fit_sparse(&xtr, &ytr).expect("fit");
    let fit = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let p = m.predict_proba_sparse(&xte).expect("predict");
    let pred = t.elapsed().as_secs_f64();
    let (mut acc, mut ll) = (0.0, 0.0);
    for (i, &y) in yte.iter().enumerate() {
        let p1 = p[(i, 1)].clamp(1e-15, 1.0 - 1e-15);
        acc += f64::from(u8::from((p1 > 0.5) == (y > 0.5)));
        ll -= if y > 0.5 { p1.ln() } else { (1.0 - p1).ln() };
    }
    let n = yte.len() as f64;
    println!(
        "{{\"fit_s\": {fit:.3}, \"predict_s\": {pred:.3}, \"accuracy\": {:.5}, \"logloss\": {:.5}, \"n_iter\": {}}}",
        acc / n,
        ll / n,
        m.n_iter()
    );
}

fn main() {
    let first = std::env::args().nth(1).expect("arguments");
    if std::path::Path::new(&first).is_dir() {
        let it = std::env::args()
            .nth(2)
            .map_or(100, |v| v.parse().expect("max_iter"));
        return from_dir(&first, it);
    }
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().expect("integer"))
        .collect();
    let (n, groups, levels) = (a[0], a[1], a[2]);
    let mut rng = Rng::new(1);
    let mut coo = CooMatrix::new(n, groups * levels);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let mut s = 0.0;
        for g in 0..groups {
            let c = rng.gen_range(levels);
            coo.push(i, g * levels + c, 1.0).expect("in range");
            if c % 7 == g % 7 {
                s += 1.0 / (1.0 + g as f64 * 0.1);
            }
        }
        y.push(f64::from(u8::from(
            s + 0.5 * rng.normal() > groups as f64 / 7.0 * 0.6,
        )));
    }
    let x = coo.to_csr();
    let ntr = n * 4 / 5;
    let tr: Vec<usize> = (0..ntr).collect();
    let te: Vec<usize> = (ntr..n).collect();
    let (xtr, xte) = (x.select_rows(&tr), x.select_rows(&te));
    let mut m = HistGradientBoostingClassifier::new(100, 0.1);
    let t = Instant::now();
    m.fit_sparse(&xtr, &y[..ntr]).expect("fit");
    let fit = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let p = m.predict_sparse(&xte).expect("predict");
    let pred = t.elapsed().as_secs_f64();
    let acc = p.iter().zip(&y[ntr..]).filter(|(a, b)| a == b).count() as f64 / te.len() as f64;
    println!(
        "{{\"fit_s\": {fit:.3}, \"predict_s\": {pred:.3}, \"accuracy\": {acc:.4}, \"n_iter\": {}}}",
        m.n_iter()
    );
    let _ = m.name();
}
