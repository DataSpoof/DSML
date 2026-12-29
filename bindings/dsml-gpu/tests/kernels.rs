//! GPU kernels against the CPU reference. Uses a hardware GPU when present, otherwise a
//! software adapter; the tests are skipped (with a message) when wgpu finds no adapter.

use dsml_gpu::{cpu_attention, cpu_binary, cpu_softmax, cpu_unary, Binary, Device, Gpu, Unary};
use dsml_tensor::Tensor;

fn gpu() -> Option<Gpu> {
    match Gpu::new(true) {
        Ok(g) => {
            eprintln!("using {}", g.name());
            Some(g)
        }
        Err(e) => {
            eprintln!("skipping: no wgpu adapter ({e})");
            None
        }
    }
}

fn rand(shape: &[usize], seed: u64) -> Tensor {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let n: usize = shape.iter().product();
    let data = (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
        })
        .collect();
    Tensor::new(shape, data).unwrap()
}

fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).abs() <= tol * (1.0 + y.abs()),
            "index {i}: gpu {x} vs cpu {y}"
        );
    }
}

#[test]
fn matmul_matches_cpu_on_ragged_shapes() {
    let Some(g) = gpu() else { return };
    for &(m, k, n) in &[
        (1, 1, 1),
        (3, 5, 7),
        (16, 16, 16),
        (33, 17, 65),
        (128, 300, 96),
    ] {
        let a = rand(&[m, k], (m * 31 + k) as u64);
        let b = rand(&[k, n], (k * 17 + n) as u64);
        let got = g.matmul(&a, &b).unwrap();
        assert_eq!(got.shape, vec![m, n]);
        close(&got.data, &a.matmul(&b).unwrap().data, 1e-4);
    }
    assert!(g.matmul(&rand(&[2, 3], 1), &rand(&[4, 2], 2)).is_err());
    assert!(g.matmul(&rand(&[2, 3, 1], 1), &rand(&[1, 2], 2)).is_err());
    let empty = g.matmul(&rand(&[0, 3], 1), &rand(&[3, 4], 2)).unwrap();
    assert_eq!(empty.shape, vec![0, 4]);
}

#[test]
fn elementwise_and_softmax_match_cpu() {
    let Some(g) = gpu() else { return };
    let x = rand(&[7, 129], 3);
    let y = rand(&[7, 129], 4);
    for op in [
        Unary::Relu,
        Unary::Sigmoid,
        Unary::Tanh,
        Unary::Exp,
        Unary::Neg,
    ] {
        close(
            &g.unary(&x, op).unwrap().data,
            &cpu_unary(&x, op).data,
            1e-5,
        );
    }
    for op in [Binary::Add, Binary::Sub, Binary::Mul, Binary::Div] {
        close(
            &g.binary(&x, &y, op).unwrap().data,
            &cpu_binary(&x, &y, op).unwrap().data,
            1e-5,
        );
    }
    assert!(g.binary(&x, &rand(&[129, 7], 5), Binary::Add).is_err());
    let s = g.softmax(&x).unwrap();
    close(&s.data, &cpu_softmax(&x).unwrap().data, 1e-5);
    for row in s.data.chunks(129) {
        assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-4);
    }
}

#[test]
fn large_elementwise_uses_two_dimensional_grid() {
    let Some(g) = gpu() else { return };
    // 65 535 × 256 + extra elements forces a second grid row.
    let n = 65_535 * 256 + 1000;
    let x = Tensor::new(&[n], (0..n).map(|i| (i % 97) as f32 - 48.0).collect()).unwrap();
    let r = g.unary(&x, Unary::Relu).unwrap();
    assert_eq!(r.data, cpu_unary(&x, Unary::Relu).data);
}

#[test]
fn cpu_device_fallback_agrees() {
    let cpu = Device::Cpu;
    assert!(!cpu.is_gpu());
    let a = rand(&[5, 4], 1);
    let b = rand(&[4, 3], 2);
    close(
        &cpu.matmul(&a, &b).unwrap().data,
        &a.matmul(&b).unwrap().data,
        0.0,
    );
    let s = cpu.softmax(&a).unwrap();
    for row in s.data.chunks(4) {
        assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }
    let _ = Device::auto().name();
}

#[test]
fn fused_attention_matches_cpu() {
    let Some(g) = gpu() else { return };
    for &(h, t, s, d, causal) in &[
        (1, 1, 1, 1, false),
        (2, 5, 5, 8, true),
        (3, 17, 40, 32, false),
        (2, 33, 50, 64, true), // K/V longer than Q (cached prefix)
        (4, 64, 64, 128, true),
    ] {
        let q = rand(&[h, t, d], (h * 7 + t) as u64);
        let k = rand(&[h, s, d], (s * 3 + d) as u64);
        let v = rand(&[h, s, d], (s * 5 + 1) as u64);
        let got = g.attention(&q, &k, &v, causal).unwrap();
        let want = cpu_attention(&q, &k, &v, causal).unwrap();
        assert_eq!(got.shape, vec![h, t, d]);
        close(&got.data, &want.data, 2e-4);
    }
    // head dimension above 128 is refused by the kernel; Device falls back to the CPU
    let big = rand(&[1, 2, 130], 9);
    assert!(g.attention(&big, &big, &big, false).is_err());
    assert!(cpu_attention(&big, &big, &big, true).is_ok());
    assert!(g
        .attention(
            &rand(&[1, 4, 8], 1),
            &rand(&[1, 2, 8], 2),
            &rand(&[1, 2, 8], 3),
            true
        )
        .is_err());
}

#[test]
fn resident_operations_chain_without_downloads() {
    let Ok(g) = Gpu::new(true) else {
        eprintln!("no wgpu adapter; skipped");
        return;
    };
    let t = |shape: &[usize], f: f32| {
        let n = shape.iter().product::<usize>();
        Tensor::new(shape, (0..n).map(|i| (i as f32 * f).sin()).collect()).unwrap()
    };
    let (a, b) = (t(&[37, 20], 0.7), t(&[20, 33], 1.3));
    let (ga, gb) = (g.upload(&a).unwrap(), g.upload(&b).unwrap());
    assert_eq!(g.download(&ga).unwrap().data, a.data);
    let z = g.matmul_resident(&ga, &gb).unwrap();
    let z = g.unary_resident(&z, Unary::Relu).unwrap();
    let z = g.binary_resident(&z, &z, Binary::Add).unwrap();
    let z = g.softmax_resident(&z).unwrap();
    assert_eq!(z.shape(), [37, 33]);
    let got = g.download(&z).unwrap();
    let want = cpu_unary(&a.matmul(&b).unwrap(), Unary::Relu);
    let want = cpu_softmax(&cpu_binary(&want, &want, Binary::Add).unwrap()).unwrap();
    for (x, y) in got.data.iter().zip(&want.data) {
        assert!((x - y).abs() < 1e-5, "{x} vs {y}");
    }
    let empty = g.upload(&Tensor::new(&[0, 20], vec![]).unwrap()).unwrap();
    assert_eq!(g.matmul_resident(&empty, &gb).unwrap().shape(), [0, 33]);
}
