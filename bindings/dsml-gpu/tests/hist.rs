//! GPU histograms must give the same model as the CPU reference backend.
use dsml_core::{Estimator, Matrix, Rng};
use dsml_gpu::GpuHistBackend;
use dsml_learn::hist_gb::{
    CpuHistBackend, HistGradientBoostingClassifier, HistGradientBoostingRegressor,
};

#[test]
fn gpu_histograms_match_cpu_reference() {
    let Ok(mut gpu) = GpuHistBackend::new(true) else {
        eprintln!("no GPU adapter; skipping");
        return;
    };
    eprintln!("adapter: {}", gpu.name());
    let mut rng = Rng::new(3);
    let mut x = Matrix::from_fn(20_000, 9, |_, _| rng.normal());
    for i in (0..20_000).step_by(31) {
        x.set(i, 4, f64::NAN);
    }
    let y: Vec<f64> = x
        .rows_iter()
        .map(|r| f64::from(u8::from(r[0] + r[1] * r[2] > 0.2)))
        .collect();
    let mut a = HistGradientBoostingClassifier::new(30, 0.2);
    a.fit_with_backend(&x, &y, &mut CpuHistBackend::default())
        .unwrap();
    let mut b = HistGradientBoostingClassifier::new(30, 0.2);
    b.fit_with_backend(&x, &y, &mut gpu).unwrap();
    assert!(b.backend_error.is_none(), "{:?}", b.backend_error);
    assert_eq!(
        a.trees, b.trees,
        "integer histograms make the trees identical"
    );
    let yr: Vec<f64> = x.rows_iter().map(|r| r[0] * 2.0 - r[3]).collect();
    let mut r = HistGradientBoostingRegressor::new(20, 0.2);
    r.fit_with_backend(&x, &yr, &mut gpu).unwrap();
    assert!(r.backend_error.is_none());
    assert!(r.score(&x, &yr).unwrap() > 0.9);
}
