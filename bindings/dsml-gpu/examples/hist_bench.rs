//! `hist_bench <bench_large dir> <d>`: HistGradientBoostingClassifier fit with CPU
//! quantized histograms vs GPU histograms.
use dsml_core::{Estimator, Matrix};
use dsml_gpu::GpuHistBackend;
use dsml_learn::hist_gb::HistGradientBoostingClassifier;
use std::time::Instant;

fn read(p: &str) -> Vec<f64> {
    std::fs::read(p)
        .expect("read")
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let d: usize = a[1].parse().unwrap();
    let xv = read(&format!("{}/Xtr.f64", a[0]));
    let x = Matrix::from_vec(xv.len() / d, d, xv).unwrap();
    let y = read(&format!("{}/ytr.f64", a[0]));
    let xt = {
        let v = read(&format!("{}/Xte.f64", a[0]));
        Matrix::from_vec(v.len() / d, d, v).unwrap()
    };
    let yt = read(&format!("{}/yte.f64", a[0]));
    let mut gpu = GpuHistBackend::new(false).expect("GPU");
    for round in 0..2 {
        let mut c = HistGradientBoostingClassifier::new(100, 0.1);
        c.quantized_grad = true;
        let t = Instant::now();
        c.fit(&x, &y).unwrap();
        let tc = t.elapsed().as_secs_f64();
        let mut g = HistGradientBoostingClassifier::new(100, 0.1);
        let t = Instant::now();
        g.fit_with_backend(&x, &y, &mut gpu).unwrap();
        let tg = t.elapsed().as_secs_f64();
        println!(
            "round {round}: cpu {tc:.2}s acc {:.4} | gpu ({}) {tg:.2}s acc {:.4} fallback {:?}",
            c.score(&xt, &yt).unwrap(),
            gpu.name(),
            g.score(&xt, &yt).unwrap(),
            g.backend_error
        );
    }
}
