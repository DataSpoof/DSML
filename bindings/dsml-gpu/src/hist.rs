//! GPU histograms for `HistGradientBoosting*::fit_with_backend`.
//!
//! The binned training rows stay on the device for the whole fit; per tree only the
//! quantized gradients are uploaded and per node only the row list. Each workgroup
//! adds a block of rows for a group of features into workgroup-shared integer
//! atomics, then flushes them into the global histogram, so the sums are exact and
//! independent of scheduling.

use crate::{gpu_err, Gpu};
use dsml_core::{DsmlError, Result};
use dsml_learn::hist_gb::HistBackend;
use wgpu::util::DeviceExt;

/// Features per workgroup (shared memory: `FC × 256 × 3` u32 = 12 KiB).
const FC: u32 = 4;
/// Rows per workgroup.
const ROWS_PER_GROUP: u32 = 4096;

const HIST: &str = r#"
struct P { n_rows: u32, d: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<storage, read> bins: array<u32>;
@group(0) @binding(1) var<storage, read> gh: array<u32>;
@group(0) @binding(2) var<storage, read> rows: array<u32>;
@group(0) @binding(3) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> sh: array<atomic<u32>, 3072>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) l: u32) {
    for (var i = l; i < 3072u; i = i + 256u) { atomicStore(&sh[i], 0u); }
    workgroupBarrier();
    let f0 = wg.y * 4u;
    let nf = min(4u, p.d - f0);
    let r0 = wg.x * 4096u;
    let r1 = min(r0 + 4096u, p.n_rows);
    for (var j = r0 + l; j < r1; j = j + 256u) {
        let r = rows[j];
        let v = gh[r];
        // sign-extend the 8-bit gradient; two's complement adds work on u32
        let g = bitcast<u32>((bitcast<i32>(v << 16u)) >> 24u);
        let h = v & 0xffu;
        for (var k = 0u; k < nf; k = k + 1u) {
            let idx = r * p.d + f0 + k;
            let b = (bins[idx >> 2u] >> ((idx & 3u) * 8u)) & 0xffu;
            let s = (k * 256u + b) * 3u;
            atomicAdd(&sh[s], g);
            atomicAdd(&sh[s + 1u], h);
            atomicAdd(&sh[s + 2u], 1u);
        }
    }
    workgroupBarrier();
    for (var i = l; i < nf * 768u; i = i + 256u) {
        let c = atomicLoad(&sh[i]);
        if (c != 0u) {
            let k = i / 768u;
            atomicAdd(&hist[(f0 + k) * 768u + (i % 768u)], c);
        }
    }
}
"#;

/// [`HistBackend`] on a wgpu device.
pub struct GpuHistBackend {
    gpu: Gpu,
    pipeline: wgpu::ComputePipeline,
    bins: Option<wgpu::Buffer>,
    gh: Option<wgpu::Buffer>,
    n: usize,
    d: usize,
}

impl GpuHistBackend {
    /// Open a device (see [`Gpu::new`]) and compile the histogram kernel.
    pub fn new(allow_software: bool) -> Result<Self> {
        let gpu = Gpu::new(allow_software)?;
        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("hist"),
                source: wgpu::ShaderSource::Wgsl(HIST.into()),
            });
        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("hist"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        Ok(GpuHistBackend {
            gpu,
            pipeline,
            bins: None,
            gh: None,
            n: 0,
            d: 0,
        })
    }

    /// Adapter name and backend.
    pub fn name(&self) -> String {
        self.gpu.name()
    }

    fn storage(&self, bytes: &[u8]) -> Result<wgpu::Buffer> {
        if bytes.len() as u64 > self.gpu.max_binding {
            return Err(DsmlError::resource(format!(
                "{} bytes exceed the GPU buffer limit of {} bytes",
                bytes.len(),
                self.gpu.max_binding
            )));
        }
        let mut b = bytes.to_vec();
        b.resize(b.len().max(4).next_multiple_of(4), 0);
        Ok(self
            .gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &b,
                usage: wgpu::BufferUsages::STORAGE,
            }))
    }
}

impl HistBackend for GpuHistBackend {
    fn load_bins(&mut self, rowbins: &[u8], n: usize, d: usize) -> Result<()> {
        if n > u32::MAX as usize / d.max(1) || d == 0 {
            return Err(DsmlError::resource("GPU histograms: too many cells"));
        }
        self.bins = Some(self.storage(rowbins)?);
        self.n = n;
        self.d = d;
        Ok(())
    }

    fn load_gradients(&mut self, gh: &[u16]) -> Result<()> {
        let bytes: Vec<u8> = gh
            .iter()
            .flat_map(|&v| u32::from(v).to_le_bytes())
            .collect();
        self.gh = Some(self.storage(&bytes)?);
        Ok(())
    }

    fn histogram(&mut self, rows: &[u32]) -> Result<Vec<[i64; 3]>> {
        let (Some(bins), Some(gh)) = (&self.bins, &self.gh) else {
            return Err(DsmlError::invalid(
                "GPU histograms: bins and gradients must be loaded first",
            ));
        };
        let d = self.d;
        let out_len = d * 256 * 3;
        let rows_bytes: Vec<u8> = rows.iter().flat_map(|r| r.to_le_bytes()).collect();
        let rows_buf = self.storage(&rows_bytes)?;
        let dev = &self.gpu.device;
        let hist = dev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (out_len * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params: Vec<u8> = [rows.len() as u32, d as u32, 0, 0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let uni = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &params,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let layout = self.pipeline.get_bind_group_layout(0);
        let bind = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bins.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gh.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: rows_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: hist.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: uni.as_entire_binding(),
                },
            ],
        });
        let staging = dev.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (out_len * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let groups_x = (rows.len() as u32).div_ceil(ROWS_PER_GROUP).max(1);
        let groups_y = (d as u32).div_ceil(FC);
        if groups_x > 65_535 || groups_y > 65_535 {
            return Err(DsmlError::resource("GPU histograms: dispatch too large"));
        }
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.clear_buffer(&hist, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        enc.copy_buffer_to_buffer(&hist, 0, &staging, 0, (out_len * 4) as u64);
        self.gpu.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        dev.poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| gpu_err("poll", e))?;
        rx.recv()
            .map_err(|e| gpu_err("readback", e))?
            .map_err(|e| gpu_err("map", e))?;
        let data = slice
            .get_mapped_range()
            .map_err(|e| gpu_err("map range", e))?;
        let words: Vec<u32> = data
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        drop(data);
        staging.unmap();
        Ok(words
            .chunks_exact(3)
            .map(|e| [i64::from(e[0] as i32), i64::from(e[1]), i64::from(e[2])])
            .collect())
    }
}
