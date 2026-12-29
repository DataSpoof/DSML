//! The forward and backward pass of [`crate::train::GpuMlp`] with everything in GPU memory: the
//! host uploads the data once, sends the row order at the start of an epoch, and reads back the
//! losses at its end and the weights at the end of training.

use crate::{compile, shaders, Gpu, Pass, MAX_GROUPS};
use dsml_core::Result;
use dsml_tensor::Tensor;

/// Largest data set kept in GPU memory; the rows of larger ones are sent batch by batch.
const MAX_RESIDENT_BYTES: u64 = 1 << 30;

fn bytes(v: impl Iterator<Item = u32>) -> Vec<u8> {
    v.flat_map(u32::to_le_bytes).collect()
}

/// The training kernels.
pub(crate) struct Kernels {
    gather: wgpu::ComputePipeline,
    loss: wgpu::ComputePipeline,
    relu_grad: wgpu::ComputePipeline,
    column_sums: wgpu::ComputePipeline,
    adam: wgpu::ComputePipeline,
}

impl Kernels {
    pub(crate) fn new(gpu: &Gpu) -> Self {
        let pipe = |src: &str, name: &str| compile(&gpu.device, src, name);
        Kernels {
            gather: pipe(shaders::GATHER, "gather"),
            loss: pipe(shaders::LOSS, "loss"),
            relu_grad: pipe(shaders::RELU_GRAD, "relu_grad"),
            column_sums: pipe(shaders::COLUMN_SUMS, "column_sums"),
            adam: pipe(shaders::ADAM, "adam"),
        }
    }
}

/// The network's output for the rows of `x` (`[rows, sizes[0]]`), computed without copies between
/// the layers.
pub(crate) fn forward(
    gpu: &Gpu,
    x: &Tensor,
    layers: &[(&Tensor, &[f32])],
    softmax: bool,
) -> Result<Tensor> {
    let mut h = gpu.upload(x)?;
    for (l, (w, b)) in layers.iter().enumerate() {
        h = gpu.matmul_resident(&h, &gpu.upload(w)?)?;
        let (rows, cols) = (h.shape[0], h.shape[1]);
        let groups = Gpu::grid((rows * cols).div_ceil(256) as u32);
        let relu = u32::from(l + 1 < layers.len());
        let u = gpu.uniform([rows as u32, cols as u32, groups.0 * 256, relu]);
        gpu.submit(&[gpu.pass(&gpu.bias, &[&h.buf, &gpu.input(b), &u], groups)]);
    }
    if softmax {
        h = gpu.softmax_resident(&h)?;
    }
    gpu.download(&h)
}

/// Buffers of a parameter: value, gradient and Adam's two averages.
struct Param {
    len: usize,
    value: wgpu::Buffer,
    grad: wgpu::Buffer,
    m: wgpu::Buffer,
    v: wgpu::Buffer,
}

impl Param {
    fn new(gpu: &Gpu, value: &[f32]) -> Self {
        let n = value.len();
        // new buffers are zero
        Param {
            len: n,
            value: gpu.input(value),
            grad: gpu.output(n),
            m: gpu.output(n),
            v: gpu.output(n),
        }
    }
}

/// What a [`Trainer`] is built from.
pub(crate) struct Problem<'a> {
    /// `n × sizes[0]`, one row per sample.
    pub x: &'a [f32],
    pub y: &'a [f32],
    /// Width of every layer, input first.
    pub sizes: &'a [usize],
    /// Weights (`[in, out]`) and biases of every layer.
    pub layers: &'a [(&'a [f32], &'a [f32])],
    pub classify: bool,
    pub batch: usize,
    pub learning_rate: f32,
    pub weight_decay: f32,
}

/// A network and its training data in GPU memory.
pub(crate) struct Trainer<'a> {
    gpu: &'a Gpu,
    x: &'a [f32],
    /// The rows are sent with every batch.
    streaming: bool,
    n: usize,
    d: usize,
    batch: usize,
    order: wgpu::Buffer,
    step: wgpu::Buffer,
    losses: wgpu::Buffer,
    input: wgpu::Buffer,
    params: Vec<(Param, Param)>,
    full: Vec<Pass<'a>>,
    /// For the last batch of an epoch if it is smaller.
    last: Vec<Pass<'a>>,
}

impl<'a> Trainer<'a> {
    /// Whether the network and one batch of rows fit the device's limits.
    pub(crate) fn supports(gpu: &Gpu, sizes: &[usize], n: usize, batch: usize) -> bool {
        let widest = sizes.iter().copied().max().unwrap_or(0);
        let fits = |n: usize| gpu.check_len(n).is_ok();
        fits(n)
            && fits(batch.saturating_mul(widest))
            && sizes.windows(2).all(|w| fits(w[0].saturating_mul(w[1])))
            && batch.max(widest).div_ceil(shaders::MATMUL_TILE) <= MAX_GROUPS as usize
    }

    pub(crate) fn new(gpu: &'a Gpu, kernels: &'a Kernels, p: &Problem<'a>) -> Self {
        let (n, d, batch) = (p.y.len(), p.sizes[0], p.batch);
        let size = (p.x.len() * 4) as u64;
        let limit = gpu.max_binding.min(gpu.device.limits().max_buffer_size);
        let streaming = size > MAX_RESIDENT_BYTES.min(limit);
        let data = gpu.input(if streaming { &[] } else { p.x });
        let targets = gpu.input(p.y);
        let (order, losses) = (gpu.output(n), gpu.output(n));
        let step = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params: Vec<(Param, Param)> = p
            .layers
            .iter()
            .map(|(w, b)| (Param::new(gpu, w), Param::new(gpu, b)))
            .collect();
        // activations of every layer (input first), and the gradients of the loss with respect to
        // the layers' outputs; the last activation is turned into its gradient in place
        let acts: Vec<wgpu::Buffer> = p.sizes.iter().map(|w| gpu.output(batch * w)).collect();
        let deltas: Vec<wgpu::Buffer> = p.sizes[1..p.sizes.len() - 1]
            .iter()
            .map(|w| gpu.output(batch * w))
            .collect();
        let plan = |m: usize| {
            let rows = m as u32;
            let mut plan = vec![];
            let grid = |n: usize, size: usize| {
                let g = Gpu::grid(n.div_ceil(size) as u32);
                (g, g.0 * size as u32)
            };
            let tiles = |n: usize| n.div_ceil(shaders::MATMUL_TILE) as u32;
            let matmul = |a: &wgpu::Buffer, b, c, [m, k, n]: [usize; 3], flags| {
                let dims = gpu.uniform([m as u32, k as u32, n as u32, flags]);
                let groups = (tiles(n), tiles(m));
                gpu.pass(&gpu.matmul, &[a, b, c, &dims], groups)
            };
            if !streaming {
                let (g, stride) = grid(m * d, 256);
                let u = gpu.uniform([rows, d as u32, stride, 0]);
                let bind = [&data, &order, &acts[0], &u, &step];
                plan.push(gpu.pass(&kernels.gather, &bind, g));
            }
            let count = params.len();
            for (l, (w, b)) in params.iter().enumerate() {
                let (i, o) = (p.sizes[l], p.sizes[l + 1]);
                plan.push(matmul(&acts[l], &w.value, &acts[l + 1], [m, i, o], 0));
                let (g, stride) = grid(m * o, 256);
                let u = gpu.uniform([rows, o as u32, stride, u32::from(l + 1 < count)]);
                plan.push(gpu.pass(&gpu.bias, &[&acts[l + 1], &b.value, &u], g));
            }
            let (g, stride) = grid(m, 64);
            let k = p.sizes[count] as u32;
            let u = gpu.uniform([rows, k, stride, u32::from(!p.classify)]);
            let bind = [&acts[count], &targets, &order, &losses, &u, &step];
            plan.push(gpu.pass(&kernels.loss, &bind, g));
            for (l, (w, b)) in params.iter().enumerate().rev() {
                let (i, o) = (p.sizes[l], p.sizes[l + 1]);
                let delta = if l + 1 == count {
                    &acts[count]
                } else {
                    &deltas[l]
                };
                // Xᵀ · delta
                plan.push(matmul(&acts[l], delta, &w.grad, [i, m, o], 1));
                let (g, stride) = grid(o, 64);
                let u = gpu.uniform([rows, o as u32, stride, 0]);
                plan.push(gpu.pass(&kernels.column_sums, &[delta, &b.grad, &u], g));
                if l > 0 {
                    // delta · Wᵀ, with the weights from before the update
                    plan.push(matmul(delta, &w.value, &deltas[l - 1], [m, o, i], 2));
                    let (g, stride) = grid(m * i, 256);
                    let u = gpu.uniform([(m * i) as u32, stride, 0, 0]);
                    let bind = [&deltas[l - 1], &acts[l], &u];
                    plan.push(gpu.pass(&kernels.relu_grad, &bind, g));
                }
                for (q, decay) in [(w, p.weight_decay), (b, 0.0)] {
                    let (g, stride) = grid(q.len, 256);
                    let lr = p.learning_rate.to_bits();
                    let u = gpu.uniform([q.len as u32, stride, lr, decay.to_bits()]);
                    let bind = [&q.value, &q.grad, &q.m, &q.v, &u, &step];
                    plan.push(gpu.pass(&kernels.adam, &bind, g));
                }
            }
            plan
        };
        let full = plan(batch);
        let last = if n % batch == 0 {
            vec![]
        } else {
            plan(n % batch)
        };
        let input = acts.into_iter().next().expect("an input layer");
        Trainer {
            gpu,
            x: p.x,
            streaming,
            n,
            d,
            batch,
            order,
            step,
            losses,
            input,
            params,
            full,
            last,
        }
    }

    /// One pass over the data in the given order; `t` counts the Adam steps. Returns the loss of
    /// every row, in that order.
    pub(crate) fn epoch(&self, order: &[usize], t: &mut i32) -> Result<Vec<f32>> {
        let queue = &self.gpu.queue;
        queue.write_buffer(&self.order, 0, &bytes(order.iter().map(|&i| i as u32)));
        for (i, rows) in order.chunks(self.batch).enumerate() {
            *t += 1;
            let (c1, c2) = (1.0 - 0.9f32.powi(*t), 1.0 - 0.999f32.powi(*t));
            let step = [(i * self.batch) as u32, c1.to_bits(), c2.to_bits(), 0];
            // takes effect before the passes submitted below, after those submitted above
            queue.write_buffer(&self.step, 0, &bytes(step.into_iter()));
            if self.streaming {
                let row = |&r: &usize| self.x[r * self.d..(r + 1) * self.d].iter();
                let rows = rows.iter().flat_map(row).map(|v| v.to_bits());
                queue.write_buffer(&self.input, 0, &bytes(rows));
            }
            let full = rows.len() == self.batch;
            self.gpu.submit(if full { &self.full } else { &self.last });
            if i % 64 == 63 {
                // free what finished work used
                let poll = self.gpu.device.poll(wgpu::PollType::Poll);
                poll.map_err(|e| crate::gpu_err("poll", e))?;
            }
        }
        self.gpu.read(&self.losses, self.n)
    }

    /// Weights and biases of every layer.
    pub(crate) fn weights(&self) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let read = |p: &Param| self.gpu.read(&p.value, p.len);
        let layers = self.params.iter();
        layers.map(|(w, b)| Ok((read(w)?, read(b)?))).collect()
    }
}
