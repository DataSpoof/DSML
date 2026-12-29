//! GPU training: the MLP learns a non-linear problem on the device (GPU when present,
//! software adapter otherwise, CPU kernels as a last resort) and matches the CPU path.

use dsml_core::Matrix;
use dsml_gpu::train::{GpuMlp, MlpConfig, Task};
use dsml_gpu::{Device, Gpu};

fn device() -> Device {
    match Gpu::new(true) {
        Ok(g) => Device::Gpu(Box::new(g)),
        Err(e) => {
            eprintln!("no wgpu adapter ({e}); training on the CPU device");
            Device::Cpu
        }
    }
}

fn circles(n: usize) -> (Matrix, Vec<f64>) {
    let mut s = 12345u64;
    let mut r = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let pts: Vec<(f64, f64)> = (0..n).map(|_| (r() * 1.5, r() * 1.5)).collect();
    let x = Matrix::from_fn(n, 2, |i, j| if j == 0 { pts[i].0 } else { pts[i].1 });
    let y = pts
        .iter()
        .map(|(a, b)| f64::from(a * a + b * b < 1.0))
        .collect();
    (x, y)
}

#[test]
fn mlp_learns_circles_on_the_device_and_agrees_with_cpu() {
    let (x, y) = circles(1200);
    let cfg = MlpConfig {
        hidden: vec![32, 32],
        task: Task::Classification,
        epochs: 60,
        batch_size: 64,
        learning_rate: 5e-3,
        ..Default::default()
    };
    let dev = device();
    let mut net = GpuMlp::new(cfg.clone());
    let rep = net.fit(&dev, &x, &y).unwrap();
    eprintln!(
        "{}: loss {:.3} -> {:.3} in {:.2}s",
        rep.device,
        rep.epoch_loss[0],
        rep.epoch_loss.last().unwrap(),
        rep.seconds
    );
    assert!(rep.epoch_loss.last().unwrap() < &(rep.epoch_loss[0] * 0.5));
    let p = net.predict(&dev, &x).unwrap();
    let acc = p.iter().zip(&y).filter(|(a, b)| a == b).count() as f64 / y.len() as f64;
    assert!(acc > 0.93, "accuracy {acc}");
    // the same weights give the same answers through the CPU kernels
    let pc = net.predict(&Device::Cpu, &x).unwrap();
    let agree = p.iter().zip(&pc).filter(|(a, b)| a == b).count() as f64 / p.len() as f64;
    assert!(
        agree > 0.99,
        "device and CPU disagree on {:.1}% of rows",
        100.0 * (1.0 - agree)
    );
    assert!(net.predict(&dev, &Matrix::zeros(2, 3)).is_err());
}

/// The training step on the device is the same computation as on the CPU: after a few epochs,
/// including one with a smaller last batch, losses and predictions still agree closely.
#[test]
fn device_training_follows_the_cpu() {
    let (x, y) = circles(1000);
    for task in [Task::Classification, Task::Regression] {
        let cfg = MlpConfig {
            hidden: vec![40, 24],
            task,
            epochs: 4,
            batch_size: 96,
            weight_decay: 1e-3,
            ..Default::default()
        };
        let (mut a, mut b) = (GpuMlp::new(cfg.clone()), GpuMlp::new(cfg));
        let ra = a.fit(&device(), &x, &y).unwrap();
        let rb = b.fit(&Device::Cpu, &x, &y).unwrap();
        for (u, v) in ra.epoch_loss.iter().zip(&rb.epoch_loss) {
            assert!((u - v).abs() < 1e-3 * v.abs(), "{task:?}: {u} vs {v}");
        }
        let (pa, pb) = (
            a.predict_raw(&Device::Cpu, &x).unwrap(),
            b.predict_raw(&Device::Cpu, &x).unwrap(),
        );
        for i in 0..x.nrows() {
            let (u, v) = (pa.get(i, 0), pb.get(i, 0));
            assert!((u - v).abs() < 5e-3, "{task:?} row {i}: {u} vs {v}");
        }
    }
}

#[test]
fn mlp_regression_fits_a_curve() {
    let n = 600;
    let x = Matrix::from_fn(n, 1, |i, _| i as f64 / n as f64 * 6.0 - 3.0);
    let y: Vec<f64> = (0..n).map(|i| (x.get(i, 0)).sin()).collect();
    let mut net = GpuMlp::new(MlpConfig {
        hidden: vec![32],
        task: Task::Regression,
        epochs: 200,
        batch_size: 32,
        learning_rate: 1e-2,
        ..Default::default()
    });
    let rep = net.fit(&Device::Cpu, &x, &y).unwrap();
    assert!(
        *rep.epoch_loss.last().unwrap() < 0.01,
        "{:?}",
        rep.epoch_loss.last()
    );
}
