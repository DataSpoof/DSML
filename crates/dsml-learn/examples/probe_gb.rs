//! Temporary accuracy probe: `probe_gb <dir> <skip_lo> <skip_hi> [key=value ...]`.
//! Fits HistGradientBoostingClassifier on training rows outside [skip_lo, skip_hi) and
//! prints train / test log-loss and test accuracy as JSON.
use dsml_core::{Estimator, Matrix, ParamValue, Params};
use dsml_learn::hist_gb::HistGradientBoostingClassifier;
use std::time::Instant;

fn read_f64(path: &str) -> Vec<f64> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    b.chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn logloss(p: &Matrix, y: &[f64]) -> (f64, f64) {
    let (mut ll, mut acc) = (0.0, 0.0);
    for (i, &t) in y.iter().enumerate() {
        let p1 = p.get(i, 1).clamp(1e-15, 1.0 - 1e-15);
        ll -= if t > 0.5 { p1.ln() } else { (1.0 - p1).ln() };
        acc += f64::from(u8::from((p1 > 0.5) == (t > 0.5)));
    }
    (ll / y.len() as f64, acc / y.len() as f64)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = &a[0];
    let (lo, hi): (usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    let d = {
        let m = std::fs::read_to_string(format!("{dir}/meta.json")).unwrap();
        let k = m.find("\"d\":").unwrap() + 4;
        m[k..]
            .trim_start()
            .split(|c: char| !c.is_ascii_digit())
            .next()
            .unwrap()
            .parse::<usize>()
            .unwrap()
    };
    let xall = read_f64(&format!("{dir}/Xtr.f64"));
    let yall = read_f64(&format!("{dir}/ytr.f64"));
    let keep: Vec<usize> = (0..yall.len()).filter(|&i| i < lo || i >= hi).collect();
    let mut x = Matrix::zeros(keep.len(), d);
    for (r, &i) in keep.iter().enumerate() {
        for j in 0..d {
            x.set(r, j, xall[i * d + j]);
        }
    }
    let y: Vec<f64> = keep.iter().map(|&i| yall[i]).collect();
    drop(xall);
    let xte_v = read_f64(&format!("{dir}/Xte.f64"));
    let yte = read_f64(&format!("{dir}/yte.f64"));
    let xte = Matrix::from_vec(yte.len(), d, xte_v).unwrap();
    let mut m = HistGradientBoostingClassifier::new(100, 0.1);
    let mut p = Params::new();
    for kv in &a[3..] {
        let (k, v) = kv.split_once('=').unwrap();
        let pv = if let Ok(i) = v.parse::<i64>() {
            ParamValue::Int(i)
        } else if let Ok(f) = v.parse::<f64>() {
            ParamValue::Float(f)
        } else if v == "true" || v == "false" {
            ParamValue::Bool(v == "true")
        } else {
            ParamValue::Str(v.to_string())
        };
        p.insert(k.to_string(), pv);
    }
    m.set_params(&p).unwrap();
    let t = Instant::now();
    m.fit(&x, &y).unwrap();
    let fit = t.elapsed().as_secs_f64();
    let (trl, _) = logloss(&m.predict_proba(&x).unwrap(), &y);
    let (tel, acc) = logloss(&m.predict_proba(&xte).unwrap(), &yte);
    println!("{{\"lib\": \"dsml\", \"fit_s\": {fit:.1}, \"train_ll\": {trl:.5}, \"test_ll\": {tel:.5}, \"acc\": {acc:.5}}}");
}
