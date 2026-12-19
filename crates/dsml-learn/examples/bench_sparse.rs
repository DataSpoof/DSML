//! Sparse one-hot boosting benchmark: `bench_sparse <rows> <groups> <levels>`.
//! Rows have one active level per group; the label depends on a few levels.
use dsml_core::{CooMatrix, Estimator, Rng};
use dsml_learn::hist_gb::HistGradientBoostingClassifier;
use std::time::Instant;

fn main() {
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
