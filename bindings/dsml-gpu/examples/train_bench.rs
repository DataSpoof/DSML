//! Time [`GpuMlp`] training: `cargo run --release --example train_bench [rows] [batch] [hidden]`.
use dsml_core::{Matrix, Rng};
use dsml_gpu::train::{GpuMlp, MlpConfig, Task};
use dsml_gpu::Device;

fn main() {
    let arg = |i, default| {
        std::env::args()
            .nth(i)
            .map_or(default, |v| v.parse().expect("a number"))
    };
    let (n, batch, hidden) = (arg(1, 20_000), arg(2, 512), arg(3, 512));
    let (d, k) = (64, 4);
    let mut rng = Rng::new(1);
    let x = Matrix::from_fn(n, d, |_, _| rng.normal());
    let class = |i: usize| {
        let pair = |a: usize| x.get(i, a) * x.get(i, a + 1) > 0.0;
        2.0 * f64::from(u8::from(pair(0))) + f64::from(u8::from(pair(2)))
    };
    let y: Vec<f64> = (0..n).map(class).collect();
    assert!(y.iter().all(|&c| c < k as f64));
    for dev in [Device::auto(), Device::Cpu] {
        let mut net = GpuMlp::new(MlpConfig {
            hidden: vec![hidden, hidden],
            task: Task::Classification,
            epochs: 3,
            batch_size: batch,
            ..Default::default()
        });
        let r = net.fit(&dev, &x, &y).expect("training");
        let t = std::time::Instant::now();
        let p = net.predict(&dev, &x).expect("prediction");
        let ok = p.iter().zip(&y).filter(|(a, b)| a == b).count();
        println!(
            "{}: fit {:.3} s, predict {:.3} s, loss {:?}, accuracy {:.4}",
            r.device,
            r.seconds,
            t.elapsed().as_secs_f64(),
            r.epoch_loss,
            ok as f64 / n as f64
        );
    }
}
