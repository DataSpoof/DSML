from nblib import md, py, rs, main

cells = [
    md("""## 1. Tensors and automatic differentiation
A `Tape` records operations on `Var`s; `tape.backward(loss)` returns the gradients.
Here: the gradient of f(x) = sum(x² · tanh x) compared with the analytic formula."""),
    rs(r'''
use dsml::tensor::{Tape, Tensor};

let tape = Tape::new();
let x = tape.leaf(Tensor::new(&[4], vec![0.5, 1.0, 2.0, -1.5])?);
// f(x) = sum(x² · tanh x)
let f = x.mul(x).mul(x.tanh()).sum();
let g = tape.backward(f);
let grad = g.get(x).unwrap();
let xs = [0.5f32, 1.0, 2.0, -1.5];
let analytic: Vec<f32> = xs.iter().map(|&v| 2.0 * v * v.tanh() + v * v * (1.0 - v.tanh().powi(2))).collect();
println!("f(x)      = {:.5}", f.item());
println!("autograd  = {:?}", grad.data);
println!("analytic  = {:?}", analytic);
'''),
    md("""## 2. Training an MLP by hand
Parameters live in a `ParamStore`; each step binds them to a new tape, runs the forward pass,
back-propagates and lets the optimiser update them. The decision boundary is sent to Python."""),
    rs(r'''
use dsml::core::Rng;
use dsml::deep::{layers::Mlp, optim::{Adam, Optimizer}, train::batches, ParamStore};
use dsml::tensor::{Tape, Tensor};

let (x, y) = dsml::data::datasets::make_moons(400, 0.15, 0);
let mut rng = Rng::new(0);
let mut ps = ParamStore::new();
let net = Mlp::new(&mut ps, "mlp", &[2, 32, 32, 2], "relu", &mut rng);
let mut opt = Adam::new(0.01);
let xt = Tensor::from_matrix(&x);
let labels: Vec<usize> = y.iter().map(|&v| v as usize).collect();
let mut losses = vec![];
for epoch in 0..60 {
    let mut total = 0.0;
    for b in batches(x.nrows(), 64, true, &mut rng) {
        let xb = Tensor::from_matrix(&x.select_rows(&b));
        let yb: Vec<usize> = b.iter().map(|&i| labels[i]).collect();
        let tape = Tape::new();
        let p = ps.bind(&tape);
        let loss = net.forward(&p, tape.constant(xb), None).cross_entropy(&yb, None);
        total += loss.item();
        let grads = p.grads(&tape.backward(loss));
        opt.step(&mut ps, &grads);
    }
    losses.push(total);
}
let tape = Tape::new();
let p = ps.bind(&tape);
let pred = net.forward(&p, tape.constant(xt), None).value().argmax_last();
let acc = pred.iter().zip(&labels).filter(|(a, b)| a == b).count() as f64 / labels.len() as f64;
println!("{} parameters, training accuracy {:.3}", ps.num_parameters(), acc);

// probability of class 1 on a grid, for the plot
let grid: Vec<Vec<f64>> = (0..60).flat_map(|i| (0..60).map(move |j| vec![-1.5 + 4.0 * j as f64 / 59.0, -1.0 + 2.5 * i as f64 / 59.0])).collect();
let g = dsml::core::Matrix::from_rows(grid)?;
let tape = Tape::new();
let p = ps.bind(&tape);
let probs = net.forward(&p, tape.constant(Tensor::from_matrix(&g)), None).softmax().value();
let p1: Vec<f32> = probs.data.chunks(2).map(|c| c[1]).collect();
nb::emit("p1", &p1);
nb::emit("x", &x.to_rows());
nb::emit("y", &y);
nb::emit("losses", &losses);
'''),
    py(r'''
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(rs["losses"]); ax[0].set_title("training loss per epoch"); ax[0].set_xlabel("epoch")
P = np.array(rs["p1"]).reshape(60, 60); X = np.array(rs["x"])
ax[1].contourf(np.linspace(-1.5, 2.5, 60), np.linspace(-1, 1.5, 60), P, levels=20, cmap="RdBu_r", alpha=0.6)
ax[1].scatter(X[:, 0], X[:, 1], c=rs["y"], s=6, cmap="RdBu_r", edgecolors="k", linewidths=0.2)
ax[1].set_title("MLP decision surface"); plt.tight_layout(); plt.show()
'''),
    md("""## 3. A small CNN
Conv2d → ReLU → max-pool → Conv2d → global average pool → Linear, trained to tell horizontal
from vertical stripes in noisy 12×12 images."""),
    rs(r'''
use dsml::core::Rng;
use dsml::deep::{layers::{Conv2d, Linear}, optim::{Adam, Optimizer}, ParamStore};
use dsml::tensor::{Tape, Tensor};

let mut rng = Rng::new(1);
let make = |n: usize, rng: &mut Rng| {
    let mut data = vec![];
    let mut labels = vec![];
    for i in 0..n {
        let vertical = i % 2;
        let off = rng.gen_range(3);
        for r in 0..12 { for c in 0..12 {
            let k = if vertical == 1 { c } else { r };
            data.push(if (k + off) % 3 == 0 { 1.0 } else { 0.0 } + 0.3 * rng.normal() as f32);
        }}
        labels.push(vertical);
    }
    (Tensor::new(&[n, 1, 12, 12], data).unwrap(), labels)
};
let (xtr, ytr) = make(256, &mut rng);
let (xte, yte) = make(128, &mut rng);
let mut ps = ParamStore::new();
let c1 = Conv2d::new(&mut ps, "c1", 1, 8, 3, 1, 1, &mut rng);
let c2 = Conv2d::new(&mut ps, "c2", 8, 16, 3, 1, 1, &mut rng);
let fc = Linear::new(&mut ps, "fc", 16, 2, &mut rng);
let mut opt = Adam::new(0.01);
fn forward<'t>(c1: &Conv2d, c2: &Conv2d, fc: &Linear, p: &dsml::deep::Bound<'t>, x: dsml::tensor::Var<'t>) -> dsml::tensor::Var<'t> {
    let h = c1.forward(p, x).relu().max_pool2d(2, 2);
    let h = c2.forward(p, h).relu().global_avg_pool2d();
    fc.forward(p, h)
}
for step in 0..40 {
    let tape = Tape::new();
    let p = ps.bind(&tape);
    let loss = forward(&c1, &c2, &fc, &p, tape.constant(xtr.clone())).cross_entropy(&ytr, None);
    if step % 10 == 0 { println!("step {step:>2} loss {:.4}", loss.item()); }
    let g = p.grads(&tape.backward(loss));
    opt.step(&mut ps, &g);
}
let tape = Tape::new();
let p = ps.bind(&tape);
let pred = forward(&c1, &c2, &fc, &p, tape.constant(xte)).value().argmax_last();
let acc = pred.iter().zip(&yte).filter(|(a, b)| a == b).count() as f32 / yte.len() as f32;
println!("CNN test accuracy {acc:.3} with {} parameters", ps.num_parameters());
'''),
    md("""## 4. Recurrent networks
A GRU reads a sequence of numbers and predicts whether their running sum ends up positive."""),
    rs(r'''
use dsml::core::Rng;
use dsml::deep::{layers::{Gru, Linear}, optim::{Adam, Optimizer}, ParamStore};
use dsml::tensor::{Tape, Tensor};

let mut rng = Rng::new(2);
let (n, t) = (256, 10);
let mut data = vec![];
let mut labels = vec![];
for _ in 0..n {
    let seq: Vec<f32> = (0..t).map(|_| rng.normal() as f32).collect();
    labels.push((seq.iter().sum::<f32>() > 0.0) as usize);
    data.extend(seq);
}
let x = Tensor::new(&[n, t, 1], data)?;
let mut ps = ParamStore::new();
let gru = Gru::new(&mut ps, "gru", 1, 16, &mut rng);
let head = Linear::new(&mut ps, "head", 16, 2, &mut rng);
let mut opt = Adam::new(0.02);
let mut acc = 0.0;
for step in 0..80 {
    let tape = Tape::new();
    let p = ps.bind(&tape);
    let (_, h_last) = gru.forward(&p, tape.constant(x.clone()));
    let logits = head.forward(&p, h_last);
    let pred = logits.value().argmax_last();
    acc = pred.iter().zip(&labels).filter(|(a, b)| a == b).count() as f32 / n as f32;
    let loss = logits.cross_entropy(&labels, None);
    if step % 20 == 0 { println!("step {step:>2} loss {:.4} accuracy {acc:.3}", loss.item()); }
    let g = p.grads(&tape.backward(loss));
    opt.step(&mut ps, &g);
}
println!("final training accuracy {acc:.3}");
'''),
    md("## 5. Learning-rate schedules"),
    rs(r'''
use dsml::deep::schedule::Schedule;

let scheds = [
    ("step", Schedule::Step { step_size: 30, gamma: 0.5 }),
    ("cosine", Schedule::Cosine { t_max: 100, min_lr: 0.0 }),
    ("warmup_cosine", Schedule::WarmupCosine { warmup: 10, total: 100, min_lr: 0.0 }),
    ("one_cycle", Schedule::OneCycle { total: 100, max_lr: 1.0, pct_start: 0.3 }),
];
for (name, s) in &scheds {
    let curve: Vec<f32> = (0..100).map(|i| s.lr(0.1, i)).collect();
    nb::emit(name, &curve);
}
println!("computed {} schedules", scheds.len());
'''),
    py(r'''
for name in ["step", "cosine", "warmup_cosine", "one_cycle"]:
    plt.plot(rs[name], label=name)
plt.xlabel("step"); plt.ylabel("learning rate"); plt.legend(); plt.show()
'''),
    md("""## 6. Saving weights as safetensors
`ParamStore::to_safetensors` writes the standard format (readable by PyTorch and Hugging Face tools);
`load_safetensors` reads it back with bounds checks."""),
    rs(r'''
use std::collections::BTreeMap;
use dsml::core::Rng;
use dsml::deep::{layers::Mlp, ParamStore};

let mut ps = ParamStore::new();
let _net = Mlp::new(&mut ps, "mlp", &[4, 8, 3], "relu", &mut Rng::new(0));
let mut meta = BTreeMap::new();
meta.insert("framework".to_string(), "dsml".to_string());
let bytes = ps.to_safetensors(&meta);
std::fs::create_dir_all(".nbdata")?;
std::fs::write(".nbdata/mlp.safetensors", &bytes)?;
let mut fresh = ParamStore::new();
let _net2 = Mlp::new(&mut fresh, "mlp", &[4, 8, 3], "relu", &mut Rng::new(99));
let m = fresh.load_safetensors(&bytes)?;
println!("{} bytes, metadata {:?}", bytes.len(), m);
println!("weights restored: {}", fresh.get("mlp.0.weight").unwrap().data == ps.get("mlp.0.weight").unwrap().data);
'''),
    py(r'''
try:
    from safetensors.numpy import load_file
    t = load_file(".nbdata/mlp.safetensors")
except ImportError:
    try:
        import torch, json, struct
        from safetensors.torch import load_file
        t = {k: v.numpy() for k, v in load_file(".nbdata/mlp.safetensors").items()}
    except ImportError:
        t = None
print({k: v.shape for k, v in t.items()} if t else "safetensors package not installed; skipped")
'''),
]

main("04_deep_learning", "Deep learning",
     """`dsml::tensor` (tensors and reverse-mode autograd) and `dsml::deep` (layers, optimisers,
schedules, training utilities). Everything runs on the CPU in plain Rust.""", cells)
