//! Optional GPU compute backend for DSML, built on [wgpu](https://wgpu.rs).
//!
//! wgpu runs on Vulkan, Metal, DirectX 12 and OpenGL, so one set of WGSL kernels covers
//! NVIDIA, AMD, Intel and Apple GPUs. This crate is a separate workspace: the main DSML
//! workspace stays free of third-party dependencies, and only users who opt in pull wgpu.
//!
//! [`Device::auto`] picks a GPU when one is available and otherwise falls back to the CPU
//! kernels in `dsml-tensor`, so code written against [`Device`] runs everywhere.
//!
//! ```no_run
//! use dsml_gpu::Device;
//! use dsml_tensor::Tensor;
//! let dev = Device::auto();
//! let a = Tensor::new(&[2, 3], vec![1.0; 6]).unwrap();
//! let b = Tensor::new(&[3, 2], vec![1.0; 6]).unwrap();
//! let c = dev.matmul(&a, &b).unwrap();
//! assert_eq!(c.data, vec![3.0; 4]);
//! ```
//!
//! Covered kernels: matrix multiply (32×32 tiled), element-wise unary (relu, sigmoid,
//! tanh, exp, neg) and binary (add, sub, mul, div) ops, row softmax, and fused
//! FlashAttention-style scaled-dot-product attention (tiled K/V in workgroup memory with an
//! online softmax; optional causal mask; head dimension ≤ 128).
//!
//! The [`Device`] calls upload their inputs and read the result back. To chain operations without
//! copying, [`Gpu::upload`] a tensor once and use the `_resident` operations, which take and
//! return [`GpuTensor`]s. [`train::GpuMlp`] keeps its data, weights and optimiser state on the
//! GPU for the whole training run. There is no general autograd on the GPU yet.

pub mod hist;
mod resident;
mod shaders;
pub mod train;

pub use hist::GpuHistBackend;

use dsml_core::{DsmlError, Result};
use dsml_tensor::Tensor;
use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};
use wgpu::util::DeviceExt;

/// Element-wise unary operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unary {
    Relu = 0,
    Sigmoid = 1,
    Tanh = 2,
    Exp = 3,
    Neg = 4,
}

/// Element-wise binary operations on equal-shape tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
}

fn block_on<F: Future>(f: F) -> F::Output {
    let mut f = pin!(f);
    let mut cx = Context::from_waker(Waker::noop());
    loop {
        if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

fn gpu_err(what: &str, e: impl std::fmt::Display) -> DsmlError {
    DsmlError::resource(format!("GPU {what}: {e}"))
}

fn compile(device: &wgpu::Device, src: &str, name: &str) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(name),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// A wgpu device with compiled DSML kernels.
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    matmul: wgpu::ComputePipeline,
    unary: wgpu::ComputePipeline,
    binary: wgpu::ComputePipeline,
    softmax: wgpu::ComputePipeline,
    attention: wgpu::ComputePipeline,
    bias: wgpu::ComputePipeline,
    max_binding: u64,
}

const MAX_GROUPS: u32 = 65_535;

/// A tensor in GPU memory, for the `_resident` operations of the [`Gpu`] that made it.
pub struct GpuTensor {
    buf: wgpu::Buffer,
    shape: Vec<usize>,
}

impl GpuTensor {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// One recorded kernel call.
struct Pass<'a> {
    pipeline: &'a wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    groups: (u32, u32),
}

impl Gpu {
    /// Open the highest-performance adapter. With `allow_software`, a software rasteriser
    /// (WARP, llvmpipe, SwiftShader) is accepted when no hardware GPU is present.
    pub fn new(allow_software: bool) -> Result<Gpu> {
        // drivers can deadlock when several threads open the GPU at once
        static OPENING: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one_at_a_time = OPENING.lock().unwrap_or_else(|e| e.into_inner());
        let instance = wgpu::Instance::default();
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .or_else(|e| {
            if allow_software {
                block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: true,
                    ..Default::default()
                }))
            } else {
                Err(e)
            }
        })
        .map_err(|e| gpu_err("adapter", e))?;
        let info = adapter.get_info();
        if !allow_software && info.device_type == wgpu::DeviceType::Cpu {
            return Err(DsmlError::resource(
                "only a software GPU adapter is available",
            ));
        }
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("dsml"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| gpu_err("device", e))?;
        let max_binding = device.limits().max_storage_buffer_binding_size;
        let pipe = |src: &str, name: &str| compile(&device, src, name);
        Ok(Gpu {
            matmul: pipe(shaders::MATMUL, "matmul"),
            unary: pipe(shaders::UNARY, "unary"),
            binary: pipe(shaders::BINARY, "binary"),
            softmax: pipe(shaders::SOFTMAX_ROWS, "softmax"),
            attention: pipe(shaders::ATTENTION, "attention"),
            bias: pipe(shaders::BIAS, "bias"),
            device,
            queue,
            info,
            max_binding,
        })
    }

    /// Adapter name and backend, e.g. `"NVIDIA GeForce RTX 4070 (Vulkan)"`.
    pub fn name(&self) -> String {
        format!("{} ({:?})", self.info.name, self.info.backend)
    }
    /// True when the adapter is a software rasteriser rather than a hardware GPU.
    pub fn is_software(&self) -> bool {
        self.info.device_type == wgpu::DeviceType::Cpu
    }

    fn check_len(&self, n: usize) -> Result<()> {
        let bytes = (n as u64).saturating_mul(4);
        if bytes > self.max_binding || n > u32::MAX as usize {
            return Err(DsmlError::resource(format!(
                "tensor of {n} elements exceeds the GPU buffer limit of {} bytes",
                self.max_binding
            )));
        }
        Ok(())
    }
    fn input(&self, data: &[f32]) -> wgpu::Buffer {
        // wgpu rejects zero-sized bindings; pad empty inputs to one element.
        let bytes: Vec<u8> = if data.is_empty() {
            vec![0; 4]
        } else {
            data.iter().flat_map(|v| v.to_le_bytes()).collect()
        };
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            })
    }
    fn output(&self, n: usize) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n.max(1) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }
    fn uniform(&self, v: [u32; 4]) -> wgpu::Buffer {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            })
    }
    fn uniform8(&self, v: [u32; 8]) -> wgpu::Buffer {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            })
    }
    /// Split `groups` into an `(x, y)` grid within the per-dimension limit.
    fn grid(groups: u32) -> (u32, u32) {
        if groups <= MAX_GROUPS {
            (groups.max(1), 1)
        } else {
            (MAX_GROUPS, groups.div_ceil(MAX_GROUPS))
        }
    }

    /// Bind `buffers` in order for a call of `pipeline`.
    fn pass<'a>(
        &self,
        pipeline: &'a wgpu::ComputePipeline,
        buffers: &[&wgpu::Buffer],
        groups: (u32, u32),
    ) -> Pass<'a> {
        let entries: Vec<wgpu::BindGroupEntry> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Pass {
            pipeline,
            bind,
            groups,
        }
    }

    /// Queue `passes` in order, without waiting for them.
    fn submit(&self, passes: &[Pass]) {
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            for p in passes {
                pass.set_pipeline(p.pipeline);
                pass.set_bind_group(0, &p.bind, &[]);
                pass.dispatch_workgroups(p.groups.0, p.groups.1, 1);
            }
        }
        self.queue.submit([enc.finish()]);
    }

    /// Wait for the queued work and copy the first `len` floats of `buf` to the host.
    fn read(&self, buf: &wgpu::Buffer, len: usize) -> Result<Vec<f32>> {
        let size = (len.max(1) * 4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size);
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| gpu_err("poll", e))?;
        rx.recv()
            .map_err(|e| gpu_err("readback", e))?
            .map_err(|e| gpu_err("map", e))?;
        let data = slice
            .get_mapped_range()
            .map_err(|e| gpu_err("map range", e))?;
        let v: Vec<f32> = data
            .chunks_exact(4)
            .take(len)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        drop(data);
        staging.unmap();
        Ok(v)
    }

    /// Copy a tensor to GPU memory.
    pub fn upload(&self, x: &Tensor) -> Result<GpuTensor> {
        self.check_len(x.data.len())?;
        Ok(GpuTensor {
            buf: self.input(&x.data),
            shape: x.shape.clone(),
        })
    }
    /// Wait for the operations that produce `x` and copy it back.
    pub fn download(&self, x: &GpuTensor) -> Result<Tensor> {
        Tensor::new(&x.shape, self.read(&x.buf, x.numel())?)
    }

    /// `[m, k] · [k, n]` matrix product.
    pub fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.download(&self.matmul_resident(&self.upload(a)?, &self.upload(b)?)?)
    }
    /// [`Gpu::matmul`] on tensors in GPU memory.
    pub fn matmul_resident(&self, a: &GpuTensor, b: &GpuTensor) -> Result<GpuTensor> {
        if a.shape.len() != 2 || b.shape.len() != 2 {
            return Err(DsmlError::invalid("GPU matmul takes 2-D tensors"));
        }
        let (m, k, n) = (a.shape[0], a.shape[1], b.shape[1]);
        if b.shape[0] != k {
            return Err(DsmlError::shape("matmul inner dim", k, b.shape[0]));
        }
        for len in [m * k, k * n, m * n] {
            self.check_len(len)?;
        }
        let gx = n.div_ceil(shaders::MATMUL_TILE) as u32;
        let gy = m.div_ceil(shaders::MATMUL_TILE) as u32;
        if gx > MAX_GROUPS || gy > MAX_GROUPS {
            return Err(DsmlError::resource("matrix too large for one GPU dispatch"));
        }
        let buf = self.output(m * n);
        if m > 0 && n > 0 {
            let dims = self.uniform([m as u32, k as u32, n as u32, 0]);
            self.submit(&[self.pass(&self.matmul, &[&a.buf, &b.buf, &buf, &dims], (gx, gy))]);
        }
        Ok(GpuTensor {
            buf,
            shape: vec![m, n],
        })
    }

    /// Element-wise unary op.
    pub fn unary(&self, x: &Tensor, op: Unary) -> Result<Tensor> {
        self.download(&self.unary_resident(&self.upload(x)?, op)?)
    }
    /// [`Gpu::unary`] on a tensor in GPU memory.
    pub fn unary_resident(&self, x: &GpuTensor, op: Unary) -> Result<GpuTensor> {
        let n = x.numel();
        let (gx, gy) = Self::grid(n.div_ceil(256) as u32);
        let p = self.uniform([n as u32, op as u32, gx * 256, 0]);
        Ok(self.apply(&self.unary, &[&x.buf], &p, (gx, gy), &x.shape))
    }

    /// Element-wise binary op on tensors of identical shape.
    pub fn binary(&self, a: &Tensor, b: &Tensor, op: Binary) -> Result<Tensor> {
        self.download(&self.binary_resident(&self.upload(a)?, &self.upload(b)?, op)?)
    }
    /// [`Gpu::binary`] on tensors in GPU memory.
    pub fn binary_resident(&self, a: &GpuTensor, b: &GpuTensor, op: Binary) -> Result<GpuTensor> {
        if a.shape != b.shape {
            return Err(DsmlError::shape(
                "GPU element-wise operands",
                format!("{:?}", a.shape),
                format!("{:?}", b.shape),
            ));
        }
        let n = a.numel();
        let (gx, gy) = Self::grid(n.div_ceil(256) as u32);
        let p = self.uniform([n as u32, op as u32, gx * 256, 0]);
        Ok(self.apply(&self.binary, &[&a.buf, &b.buf], &p, (gx, gy), &a.shape))
    }

    /// Softmax over the last dimension.
    pub fn softmax(&self, x: &Tensor) -> Result<Tensor> {
        self.download(&self.softmax_resident(&self.upload(x)?)?)
    }
    /// [`Gpu::softmax`] on a tensor in GPU memory.
    pub fn softmax_resident(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let cols = *x
            .shape
            .last()
            .ok_or_else(|| DsmlError::invalid("softmax of a scalar"))?;
        let rows = x.numel() / cols.max(1);
        let (gx, gy) = Self::grid(rows.div_ceil(64) as u32);
        let p = self.uniform([rows as u32, cols as u32, gx * 64, 0]);
        Ok(self.apply(&self.softmax, &[&x.buf], &p, (gx, gy), &x.shape))
    }

    /// Run a kernel whose bindings are its inputs, one output of the given shape, and `params`.
    fn apply(
        &self,
        pipeline: &wgpu::ComputePipeline,
        inputs: &[&wgpu::Buffer],
        params: &wgpu::Buffer,
        groups: (u32, u32),
        shape: &[usize],
    ) -> GpuTensor {
        let n = shape.iter().product();
        let buf = self.output(n);
        if n > 0 {
            let mut all = inputs.to_vec();
            all.extend([&buf, params]);
            self.submit(&[self.pass(pipeline, &all, groups)]);
        }
        GpuTensor {
            buf,
            shape: shape.to_vec(),
        }
    }
}

impl Gpu {
    /// Fused attention `softmax(Q Kᵀ / √d) V` per head. `q: [heads, T, d]`,
    /// `k, v: [heads, S, d]`; returns `[heads, T, d]`. See [`cpu_attention`] for the reference.
    pub fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Tensor> {
        let (q, k, v) = (self.upload(q)?, self.upload(k)?, self.upload(v)?);
        self.download(&self.attention_resident(&q, &k, &v, causal)?)
    }
    /// [`Gpu::attention`] on tensors in GPU memory.
    pub fn attention_resident(
        &self,
        q: &GpuTensor,
        k: &GpuTensor,
        v: &GpuTensor,
        causal: bool,
    ) -> Result<GpuTensor> {
        let (h, t, d, s) = attention_dims(&q.shape, &k.shape, &v.shape, causal)?;
        if d > 128 {
            return Err(DsmlError::unsupported(
                "GPU attention supports head dimensions up to 128",
            ));
        }
        for len in [h * t * d, h * s * d] {
            self.check_len(len)?;
        }
        let gx = t.div_ceil(16) as u32;
        if gx > MAX_GROUPS || h as u64 > MAX_GROUPS as u64 {
            return Err(DsmlError::resource(
                "attention too large for one GPU dispatch",
            ));
        }
        let scale = 1.0f32 / (d as f32).sqrt();
        let p = self.uniform8([
            t as u32,
            s as u32,
            d as u32,
            causal as u32,
            scale.to_bits(),
            0,
            0,
            0,
        ]);
        Ok(self.apply(
            &self.attention,
            &[&q.buf, &k.buf, &v.buf],
            &p,
            (gx, h as u32),
            &[h, t, d],
        ))
    }
}

fn attention_dims(
    q: &[usize],
    k: &[usize],
    v: &[usize],
    causal: bool,
) -> Result<(usize, usize, usize, usize)> {
    if q.len() != 3 || k.len() != 3 || v.len() != 3 {
        return Err(DsmlError::invalid(
            "attention takes [heads, len, dim] tensors",
        ));
    }
    let (h, t, d) = (q[0], q[1], q[2]);
    let s = k[1];
    if k != [h, s, d] || v != [h, s, d] {
        return Err(DsmlError::shape(
            "attention K/V",
            format!("[{h}, S, {d}]"),
            format!("{k:?} / {v:?}"),
        ));
    }
    if causal && s < t {
        return Err(DsmlError::invalid(
            "causal attention needs at least as many keys as queries",
        ));
    }
    Ok((h, t, d, s))
}

/// CPU reference for [`Gpu::attention`] (materialises the scores).
pub fn cpu_attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Tensor> {
    let (h, t, d, s) = attention_dims(&q.shape, &k.shape, &v.shape, causal)?;
    let scale = 1.0 / (d as f32).sqrt();
    let mut out = vec![0f32; h * t * d];
    for hh in 0..h {
        for i in 0..t {
            let last = if causal { i + (s - t) + 1 } else { s };
            let qi = &q.data[(hh * t + i) * d..(hh * t + i + 1) * d];
            let sc: Vec<f32> = (0..last)
                .map(|j| {
                    let kj = &k.data[(hh * s + j) * d..(hh * s + j + 1) * d];
                    qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|x| (x - m).exp()).collect();
            let z: f32 = e.iter().sum();
            let o = &mut out[(hh * t + i) * d..(hh * t + i + 1) * d];
            for (j, w) in e.iter().enumerate() {
                let vj = &v.data[(hh * s + j) * d..(hh * s + j + 1) * d];
                for (x, y) in o.iter_mut().zip(vj) {
                    *x += w / z * y;
                }
            }
        }
    }
    Tensor::new(&[h, t, d], out)
}

/// Where computation runs: a GPU, or DSML's CPU kernels.
pub enum Device {
    Gpu(Box<Gpu>),
    Cpu,
}

impl Device {
    /// A hardware GPU if one is available, otherwise the CPU. Set `DSML_GPU=0` to force the
    /// CPU, or `DSML_GPU=software` to accept a software adapter.
    pub fn auto() -> Device {
        match std::env::var("DSML_GPU").as_deref() {
            Ok("0") | Ok("off") | Ok("cpu") => Device::Cpu,
            Ok("software") => Gpu::new(true).map_or(Device::Cpu, |g| Device::Gpu(Box::new(g))),
            _ => Gpu::new(false).map_or(Device::Cpu, |g| Device::Gpu(Box::new(g))),
        }
    }
    pub fn is_gpu(&self) -> bool {
        matches!(self, Device::Gpu(_))
    }
    pub fn name(&self) -> String {
        match self {
            Device::Gpu(g) => g.name(),
            Device::Cpu => "CPU".into(),
        }
    }
    pub fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        match self {
            Device::Gpu(g) => g.matmul(a, b),
            Device::Cpu => {
                if a.shape.len() != 2 || b.shape.len() != 2 {
                    return Err(DsmlError::invalid("matmul takes 2-D tensors"));
                }
                a.matmul(b)
            }
        }
    }
    pub fn unary(&self, x: &Tensor, op: Unary) -> Result<Tensor> {
        match self {
            Device::Gpu(g) => g.unary(x, op),
            Device::Cpu => Ok(cpu_unary(x, op)),
        }
    }
    pub fn binary(&self, a: &Tensor, b: &Tensor, op: Binary) -> Result<Tensor> {
        match self {
            Device::Gpu(g) => g.binary(a, b, op),
            Device::Cpu => cpu_binary(a, b, op),
        }
    }
    pub fn softmax(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Device::Gpu(g) => g.softmax(x),
            Device::Cpu => cpu_softmax(x),
        }
    }
    /// Fused attention (see [`Gpu::attention`]); the CPU path, and head dimensions over 128,
    /// use [`cpu_attention`].
    pub fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Tensor> {
        match self {
            Device::Gpu(g) if q.shape.get(2).is_some_and(|&d| d <= 128) => {
                g.attention(q, k, v, causal)
            }
            _ => cpu_attention(q, k, v, causal),
        }
    }
}

/// CPU reference for [`Unary`].
pub fn cpu_unary(x: &Tensor, op: Unary) -> Tensor {
    let f = |v: f32| match op {
        Unary::Relu => v.max(0.0),
        Unary::Sigmoid => 1.0 / (1.0 + (-v).exp()),
        Unary::Tanh => v.tanh(),
        Unary::Exp => v.exp(),
        Unary::Neg => -v,
    };
    Tensor {
        shape: x.shape.clone(),
        data: x.data.iter().map(|&v| f(v)).collect(),
    }
}

/// CPU reference for [`Binary`].
pub fn cpu_binary(a: &Tensor, b: &Tensor, op: Binary) -> Result<Tensor> {
    if a.shape != b.shape {
        return Err(DsmlError::shape(
            "element-wise operands",
            format!("{:?}", a.shape),
            format!("{:?}", b.shape),
        ));
    }
    let data = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(&u, &v)| match op {
            Binary::Add => u + v,
            Binary::Sub => u - v,
            Binary::Mul => u * v,
            Binary::Div => u / v,
        })
        .collect();
    Tensor::new(&a.shape, data)
}

/// CPU reference for row softmax.
pub fn cpu_softmax(x: &Tensor) -> Result<Tensor> {
    let cols = *x
        .shape
        .last()
        .ok_or_else(|| DsmlError::invalid("softmax of a scalar"))?;
    let mut data = x.data.clone();
    if cols > 0 {
        for row in data.chunks_mut(cols) {
            let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut s = 0.0;
            for v in row.iter_mut() {
                *v = (*v - m).exp();
                s += *v;
            }
            for v in row.iter_mut() {
                *v /= s;
            }
        }
    }
    Tensor::new(&x.shape, data)
}
