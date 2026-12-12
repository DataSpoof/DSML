//! Timing of the blocked GEMM against the unblocked i-p-j loop it replaced.
//! Run with `cargo test --release -p dsml-tensor --test gemm_bench -- --ignored --nocapture`.

use dsml_tensor::tensor::gemm_f32;
use std::time::Instant;

fn naive(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let orow = &mut out[i * n..(i + 1) * n];
        for p in 0..k {
            let av = a[i * k + p];
            for (o, bv) in orow.iter_mut().zip(&b[p * n..(p + 1) * n]) {
                *o += av * bv;
            }
        }
    }
}

#[test]
#[ignore]
fn gemm_speed() {
    for &s in &[256usize, 512, 1024] {
        let a: Vec<f32> = (0..s * s).map(|i| (i % 7) as f32 - 3.0).collect();
        let b: Vec<f32> = (0..s * s).map(|i| (i % 5) as f32 * 0.5).collect();
        let mut o1 = vec![0.0; s * s];
        let mut o2 = vec![0.0; s * s];
        let t = Instant::now();
        naive(&a, &b, &mut o1, s, s, s);
        let tn = t.elapsed().as_secs_f64();
        let t = Instant::now();
        gemm_f32(&a, &b, &mut o2, s, s, s);
        let tb = t.elapsed().as_secs_f64();
        assert_eq!(o1, o2);
        let gf = |t: f64| 2.0 * (s as f64).powi(3) / t / 1e9;
        println!(
            "{s}³: unblocked {:.3}s ({:.1} GFLOP/s), blocked+threads {:.3}s ({:.1} GFLOP/s), ×{:.1}",
            tn,
            gf(tn),
            tb,
            gf(tb),
            tn / tb
        );
    }
}
