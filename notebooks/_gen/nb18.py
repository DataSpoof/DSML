from nblib import md, py, rs, main

cells = [
    md("""The GPU backend lives in `bindings/dsml-gpu`, outside the main workspace, because it depends on
`wgpu` (the main workspace has no third-party dependencies). It runs WGSL compute shaders on
Vulkan, Metal, DX12 or OpenGL, and falls back to the CPU when no GPU is available.

`%%rust --gpu` cells build against it. The first such cell compiles wgpu, which takes several
minutes and needs its crates in the local cargo cache (or network access).

Scope: these are individual GPU kernels (matmul, element-wise ops, softmax, fused attention).
Tensors are copied to and from the device for every call; there are no device-resident tensors and
autograd/training still run on the CPU."""),
    rs(r'''
use dsml_gpu::Device;
let dev = Device::auto();
println!("device: {} (GPU: {})", dev.name(), dev.is_gpu());
println!("set DSML_GPU=0 to force the CPU, or DSML_GPU=software to allow a software adapter");
''', "--gpu"),
    md("## Correctness against the CPU reference, and timing"),
    rs(r'''
use dsml::core::Rng;
use dsml::tensor::Tensor;
use dsml_gpu::{Device, Unary, Binary, cpu_attention, cpu_softmax, cpu_unary, cpu_binary};

let dev = Device::auto();
let mut rng = Rng::new(0);
let max_diff = |a: &Tensor, b: &Tensor| a.data.iter().zip(&b.data).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);

let x = Tensor::randn(&[1 << 18], 1.0, &mut rng);
let y = Tensor::randn(&[1 << 18], 1.0, &mut rng);
println!("tanh       max |device - cpu| = {:.2e}", max_diff(&dev.unary(&x, Unary::Tanh)?, &cpu_unary(&x, Unary::Tanh)));
println!("mul        max |device - cpu| = {:.2e}", max_diff(&dev.binary(&x, &y, Binary::Mul)?, &cpu_binary(&x, &y, Binary::Mul)?));
let s = Tensor::randn(&[64, 1000], 3.0, &mut rng);
println!("softmax    max |device - cpu| = {:.2e}", max_diff(&dev.softmax(&s)?, &cpu_softmax(&s)?));
let (q, k, v) = (Tensor::randn(&[4, 128, 64], 1.0, &mut rng), Tensor::randn(&[4, 128, 64], 1.0, &mut rng), Tensor::randn(&[4, 128, 64], 1.0, &mut rng));
println!("attention  max |device - cpu| = {:.2e}", max_diff(&dev.attention(&q, &k, &v, true)?, &cpu_attention(&q, &k, &v, true)?));

let mut sizes = vec![];
let mut t_cpu = vec![];
let mut t_dev = vec![];
for n in [128usize, 256, 512, 1024] {
    let a = Tensor::randn(&[n, n], 1.0, &mut rng);
    let b = Tensor::randn(&[n, n], 1.0, &mut rng);
    let _ = dev.matmul(&a, &b)?; // warm-up (shader compilation)
    let t0 = std::time::Instant::now(); let c_dev = dev.matmul(&a, &b)?; let td = t0.elapsed().as_secs_f64();
    let t0 = std::time::Instant::now(); let c_cpu = a.matmul(&b)?; let tc = t0.elapsed().as_secs_f64();
    let rel = max_diff(&c_dev, &c_cpu) / c_cpu.data.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    println!("matmul {n:>4}x{n:<4} cpu {:>8.2} ms   {} {:>8.2} ms   (includes transfers)   max rel. diff {rel:.1e}",
             tc * 1e3, if dev.is_gpu() { "gpu" } else { "cpu*" }, td * 1e3);
    sizes.push(n); t_cpu.push(tc * 1e3); t_dev.push(td * 1e3);
}
nb::emit("sizes", &sizes); nb::emit("t_cpu", &t_cpu); nb::emit("t_dev", &t_dev); nb::emit("is_gpu", &dev.is_gpu());
''', "--gpu"),
    py(r'''
plt.plot(rs["sizes"], rs["t_cpu"], "o-", label="CPU (dsml-tensor)")
plt.plot(rs["sizes"], rs["t_dev"], "o-", label="GPU (wgpu)" if rs["is_gpu"] else "device = CPU fallback")
plt.xscale("log", base=2); plt.yscale("log"); plt.xlabel("matrix size n"); plt.ylabel("ms per n×n matmul")
plt.legend(); plt.show()
'''),
]

main("18_gpu", "GPU compute (optional wgpu backend)",
     """`bindings/dsml-gpu`: matmul, element-wise ops, softmax and fused attention as WGSL compute shaders,
checked against the CPU implementations.""", cells)
