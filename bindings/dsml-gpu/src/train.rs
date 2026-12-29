//! GPU training: a multi-layer perceptron trained with mini-batch Adam. On a GPU the data, weights
//! and optimiser state stay in its memory, and the whole step (forward, backward and update) runs
//! there; only the losses come back after every epoch. Without one, DSML's CPU kernels are used.
//!
//! ```no_run
//! use dsml_gpu::{train::{GpuMlp, MlpConfig, Task}, Device};
//! # let (x, y) = (dsml_core::Matrix::zeros(4, 2), vec![0.0, 1.0, 0.0, 1.0]);
//! let dev = Device::auto();
//! let mut net = GpuMlp::new(MlpConfig { hidden: vec![64, 64], task: Task::Classification, ..Default::default() });
//! let report = net.fit(&dev, &x, &y).unwrap();
//! let classes = net.predict(&dev, &x).unwrap();
//! ```

use crate::resident::{forward, Kernels, Problem, Trainer};
use crate::{Device, Gpu, Unary};
use dsml_core::{DsmlError, Matrix, Result, Rng};
use dsml_tensor::Tensor;

/// What the network predicts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    /// Softmax output, cross-entropy loss; labels are class indices `0..k`.
    Classification,
    /// Linear output, mean squared error.
    Regression,
}

/// Training settings.
#[derive(Clone, Debug)]
pub struct MlpConfig {
    pub hidden: Vec<usize>,
    pub task: Task,
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f32,
    pub weight_decay: f32,
    pub seed: u64,
}

impl Default for MlpConfig {
    fn default() -> Self {
        MlpConfig {
            hidden: vec![64],
            task: Task::Classification,
            epochs: 50,
            batch_size: 256,
            learning_rate: 1e-3,
            weight_decay: 0.0,
            seed: 0,
        }
    }
}

/// What happened during [`GpuMlp::fit`].
#[derive(Clone, Debug)]
pub struct TrainReport {
    pub device: String,
    pub epoch_loss: Vec<f32>,
    pub seconds: f64,
}

struct Layer {
    w: Tensor, // [in, out]
    b: Vec<f32>,
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
}

/// A fully connected network trained on a [`Device`].
pub struct GpuMlp {
    pub config: MlpConfig,
    layers: Vec<Layer>,
    n_outputs: usize,
    mean: Vec<f32>,
    std: Vec<f32>,
    step: i32,
}

fn add_bias(z: &mut Tensor, b: &[f32]) {
    for row in z.data.chunks_mut(b.len()) {
        for (v, bb) in row.iter_mut().zip(b) {
            *v += bb;
        }
    }
}

fn mean_loss(total: f64, n: usize) -> Result<f32> {
    let loss = (total / n as f64) as f32;
    if loss.is_finite() {
        return Ok(loss);
    }
    Err(DsmlError::numerical(
        "training diverged (non-finite loss); lower the learning rate",
    ))
}

impl GpuMlp {
    pub fn new(config: MlpConfig) -> Self {
        GpuMlp {
            config,
            layers: vec![],
            n_outputs: 0,
            mean: vec![],
            std: vec![],
            step: 0,
        }
    }

    fn init(&mut self, d: usize, k: usize) {
        let mut rng = Rng::new(self.config.seed);
        let mut sizes = vec![d];
        sizes.extend(&self.config.hidden);
        sizes.push(k);
        self.layers = sizes
            .windows(2)
            .map(|w| {
                let (i, o) = (w[0], w[1]);
                let std = (2.0 / i as f32).sqrt(); // He initialisation for ReLU
                let n = i * o;
                Layer {
                    w: Tensor {
                        shape: vec![i, o],
                        data: (0..n).map(|_| rng.normal() as f32 * std).collect(),
                    },
                    b: vec![0.0; o],
                    mw: vec![0.0; n],
                    vw: vec![0.0; n],
                    mb: vec![0.0; o],
                    vb: vec![0.0; o],
                }
            })
            .collect();
        self.n_outputs = k;
        self.step = 0;
    }

    fn standardise(&self, x: &Matrix) -> Tensor {
        let (n, d) = (x.nrows(), x.ncols());
        let mut data = Vec::with_capacity(n * d);
        for i in 0..n {
            for j in 0..d {
                let v = x.get(i, j);
                data.push(if v.is_finite() {
                    (v as f32 - self.mean[j]) / self.std[j]
                } else {
                    0.0
                });
            }
        }
        Tensor {
            shape: vec![n, d],
            data,
        }
    }

    /// Forward pass; returns the activations of every layer (input first) and the output.
    fn forward(&self, dev: &Device, x: &Tensor) -> Result<(Vec<Tensor>, Tensor)> {
        let mut acts = vec![x.clone()];
        let mut h = x.clone();
        for (li, l) in self.layers.iter().enumerate() {
            let mut z = dev.matmul(&h, &l.w)?;
            add_bias(&mut z, &l.b);
            h = if li + 1 < self.layers.len() {
                let a = dev.unary(&z, Unary::Relu)?;
                acts.push(a.clone());
                a
            } else if self.config.task == Task::Classification {
                dev.softmax(&z)?
            } else {
                z
            };
        }
        Ok((acts, h))
    }

    /// Train from scratch on `x` (rows = samples) and `y`.
    pub fn fit(&mut self, dev: &Device, x: &Matrix, y: &[f64]) -> Result<TrainReport> {
        let (n, d) = (x.nrows(), x.ncols());
        if n == 0 || y.len() != n {
            return Err(DsmlError::invalid(
                "x and y must have the same, non-zero number of rows",
            ));
        }
        let cfg = self.config.clone();
        let k = match cfg.task {
            Task::Classification => {
                if y.iter()
                    .any(|&v| v < 0.0 || v.fract() != 0.0 || !v.is_finite())
                {
                    return Err(DsmlError::invalid(
                        "classification labels must be class indices 0..k",
                    ));
                }
                y.iter().fold(0.0f64, |a, &b| a.max(b)) as usize + 1
            }
            Task::Regression => 1,
        };
        // feature scaling, kept for prediction
        self.mean = (0..d)
            .map(|j| {
                (0..n)
                    .map(|i| x.get(i, j))
                    .filter(|v| v.is_finite())
                    .sum::<f64>() as f32
                    / n as f32
            })
            .collect();
        self.std = (0..d)
            .map(|j| {
                let m = self.mean[j] as f64;
                let var = (0..n)
                    .map(|i| x.get(i, j))
                    .filter(|v| v.is_finite())
                    .map(|v| (v - m).powi(2))
                    .sum::<f64>()
                    / n as f64;
                (var.sqrt() as f32).max(1e-6)
            })
            .collect();
        self.init(d, k);
        let xs = self.standardise(x);
        let start = std::time::Instant::now();
        let mut rng = Rng::new(cfg.seed ^ 0x9e37);
        let mut order: Vec<usize> = (0..n).collect();
        let mut losses = vec![];
        let bs = cfg.batch_size.clamp(1, n);
        if let Device::Gpu(gpu) = dev {
            let mut sizes = vec![d];
            sizes.extend(&cfg.hidden);
            sizes.push(k);
            if sizes.iter().all(|&s| s > 0) && Trainer::supports(gpu, &sizes, n, bs) {
                let epoch_loss = self.fit_resident(gpu, &xs.data, y, &sizes, bs, &mut rng)?;
                return Ok(TrainReport {
                    device: dev.name(),
                    epoch_loss,
                    seconds: start.elapsed().as_secs_f64(),
                });
            }
        }
        for _ in 0..cfg.epochs {
            for i in (1..n).rev() {
                order.swap(i, rng.gen_range(i + 1));
            }
            let mut total = 0.0f64;
            for chunk in order.chunks(bs) {
                let m = chunk.len();
                let mut xb = Vec::with_capacity(m * d);
                for &i in chunk {
                    xb.extend_from_slice(&xs.data[i * d..(i + 1) * d]);
                }
                let xb = Tensor {
                    shape: vec![m, d],
                    data: xb,
                };
                let (acts, out) = self.forward(dev, &xb)?;
                // dL/dz for the output layer (softmax+CE and linear+MSE share the form out - target)
                let mut delta = out.clone();
                for (r, &i) in chunk.iter().enumerate() {
                    match cfg.task {
                        Task::Classification => {
                            let c = y[i] as usize;
                            total -= (out.data[r * k + c].max(1e-12) as f64).ln();
                            delta.data[r * k + c] -= 1.0;
                        }
                        Task::Regression => {
                            let e = out.data[r] - y[i] as f32;
                            total += (e * e) as f64;
                            delta.data[r] = 2.0 * e;
                        }
                    }
                }
                for v in &mut delta.data {
                    *v /= m as f32;
                }
                self.step += 1;
                for li in (0..self.layers.len()).rev() {
                    let a_prev = &acts[li];
                    let gw = dev.matmul(&a_prev.t()?, &delta)?; // [in, out]
                    let gb: Vec<f32> = (0..delta.shape[1])
                        .map(|j| delta.data.chunks(delta.shape[1]).map(|r| r[j]).sum())
                        .collect();
                    let next_delta = if li > 0 {
                        let mut dh = dev.matmul(&delta, &self.layers[li].w.t()?)?; // [m, in]
                        for (g, &a) in dh.data.iter_mut().zip(&a_prev.data) {
                            if a <= 0.0 {
                                *g = 0.0; // ReLU derivative
                            }
                        }
                        Some(dh)
                    } else {
                        None
                    };
                    self.adam(li, &gw.data, &gb);
                    if let Some(dh) = next_delta {
                        delta = dh;
                    }
                }
            }
            losses.push(mean_loss(total, n)?);
        }
        Ok(TrainReport {
            device: dev.name(),
            epoch_loss: losses,
            seconds: start.elapsed().as_secs_f64(),
        })
    }

    /// Train the initialised layers with everything in GPU memory; returns the loss per epoch.
    fn fit_resident(
        &mut self,
        gpu: &Gpu,
        x: &[f32],
        y: &[f64],
        sizes: &[usize],
        batch: usize,
        rng: &mut Rng,
    ) -> Result<Vec<f32>> {
        let n = y.len();
        let y: Vec<f32> = y.iter().map(|&v| v as f32).collect();
        let kernels = Kernels::new(gpu);
        let layers: Vec<(&[f32], &[f32])> = self
            .layers
            .iter()
            .map(|l| (&l.w.data[..], &l.b[..]))
            .collect();
        let trainer = Trainer::new(
            gpu,
            &kernels,
            &Problem {
                x,
                y: &y,
                sizes,
                layers: &layers,
                classify: self.config.task == Task::Classification,
                batch,
                learning_rate: self.config.learning_rate,
                weight_decay: self.config.weight_decay,
            },
        );
        let mut order: Vec<usize> = (0..n).collect();
        let mut losses = vec![];
        for _ in 0..self.config.epochs {
            for i in (1..n).rev() {
                order.swap(i, rng.gen_range(i + 1));
            }
            let rows = trainer.epoch(&order, &mut self.step)?;
            losses.push(mean_loss(rows.iter().map(|&v| v as f64).sum(), n)?);
        }
        let weights = trainer.weights()?;
        for (l, (w, b)) in self.layers.iter_mut().zip(weights) {
            (l.w.data, l.b) = (w, b);
        }
        Ok(losses)
    }

    fn adam(&mut self, li: usize, gw: &[f32], gb: &[f32]) {
        let (lr, wd) = (self.config.learning_rate, self.config.weight_decay);
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let c1 = 1.0 - b1.powi(self.step);
        let c2 = 1.0 - b2.powi(self.step);
        let l = &mut self.layers[li];
        let upd = |p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], decay: f32| {
            for i in 0..p.len() {
                let gi = g[i] + decay * p[i];
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                p[i] -= lr * (m[i] / c1) / ((v[i] / c2).sqrt() + eps);
            }
        };
        upd(&mut l.w.data, gw, &mut l.mw, &mut l.vw, wd);
        upd(&mut l.b, gb, &mut l.mb, &mut l.vb, 0.0);
    }

    fn check_fitted(&self, x: &Matrix) -> Result<()> {
        if self.layers.is_empty() {
            return Err(DsmlError::NotFitted("GpuMlp".into()));
        }
        if x.ncols() != self.mean.len() {
            return Err(DsmlError::invalid(format!(
                "x has {} features, the network expects {}",
                x.ncols(),
                self.mean.len()
            )));
        }
        Ok(())
    }

    /// Class probabilities (classification) or a `[n, 1]` matrix of values (regression).
    pub fn predict_raw(&self, dev: &Device, x: &Matrix) -> Result<Matrix> {
        self.check_fitted(x)?;
        let xs = self.standardise(x);
        let widest = self.layers.iter().map(|l| l.b.len()).max().unwrap_or(0);
        let out = match dev {
            Device::Gpu(gpu) if gpu.check_len(x.nrows().saturating_mul(widest)).is_ok() => {
                let layers: Vec<_> = self.layers.iter().map(|l| (&l.w, &l.b[..])).collect();
                forward(gpu, &xs, &layers, self.config.task == Task::Classification)?
            }
            _ => self.forward(dev, &xs)?.1,
        };
        Ok(Matrix::from_fn(x.nrows(), self.n_outputs, |i, j| {
            out.data[i * self.n_outputs + j] as f64
        }))
    }

    /// Class index (classification) or value (regression) per row.
    pub fn predict(&self, dev: &Device, x: &Matrix) -> Result<Vec<f64>> {
        let p = self.predict_raw(dev, x)?;
        Ok(match self.config.task {
            Task::Regression => (0..p.nrows()).map(|i| p.get(i, 0)).collect(),
            Task::Classification => (0..p.nrows())
                .map(|i| {
                    (0..p.ncols()).fold(0, |b, j| if p.get(i, j) > p.get(i, b) { j } else { b })
                        as f64
                })
                .collect(),
        })
    }
}
