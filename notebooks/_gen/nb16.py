from nblib import md, py, rs, main

cells = [
    md("""## 1. AutoML
`AutoML` detects the task, searches several model families with Bayesian optimisation inside a
time budget, ranks them by cross-validation and can ensemble the best ones."""),
    rs(r'''
use dsml::prelude::*;
use dsml::automl::AutoML;

let (x, y) = dsml::data::datasets::make_moons(600, 0.25, 7);
let s = train_test_split(&x, &y, 0.25, true, Some(0))?;
let mut auto = AutoML::new(20.0);
auto.fit(&s.x_train, &s.y_train)?;
let report = auto.report_.as_ref().unwrap();
println!("{}", report.render());
println!("held-out accuracy of the best model: {:.3}", auto.score(&s.x_test, &s.y_test)?);
let ens = auto.predict_ensemble(&s.x_test)?;
println!("held-out accuracy of the ensemble:   {:.3}", ens.iter().zip(&s.y_test).filter(|(a, b)| a == b).count() as f64 / s.y_test.len() as f64);
nb::emit("models", &report.leaderboard.iter().map(|r| r.model.clone()).collect::<Vec<_>>());
nb::emit("scores", &report.leaderboard.iter().map(|r| r.cv_score).collect::<Vec<_>>());
'''),
    py(r'''
plt.barh(rs["models"][::-1], rs["scores"][::-1]); plt.xlim(min(rs["scores"]) - 0.05, 1.0)
plt.xlabel("CV accuracy"); plt.title("AutoML leaderboard"); plt.tight_layout(); plt.show()
'''),
    md("""## 2. Bayesian optimisation and Hyperband
`BayesianOptimizer` (a Gaussian-process surrogate with expected improvement) tunes any function of
the parameters. Hyperband spends small budgets on many configurations and large budgets only on
promising ones."""),
    rs(r'''
use dsml::prelude::*;
use dsml::automl::{bayes::BayesianOptimizer, space::{Dim, SearchSpace}, hyperband::hyperband};
use dsml::learn::ensemble::GradientBoostingClassifier;

// a known function first: the maximum of -(x-0.3)^2 - (log10(y)+2)^2 is at x=0.3, y=0.01
let space = SearchSpace::new(vec![Dim::float("x", -2.0, 2.0), Dim::log("y", 1e-4, 1.0)]);
let mut bo = BayesianOptimizer::new(space, 0);
let mut trace = vec![];
let (best, val) = bo.maximize(30, |p| {
    let (x, y) = (p["x"].as_f64().unwrap(), p["y"].as_f64().unwrap());
    let v = -(x - 0.3).powi(2) - (y.log10() + 2.0).powi(2);
    trace.push(v);
    Ok(v)
})?;
println!("BO on a test function: best {:?} value {val:.4} after 30 evaluations", best);
nb::emit("trace", &trace);

// tune gradient boosting with Hyperband; the budget is the fraction of training rows used
let (x, y) = dsml::data::datasets::make_classification(1500, 10, 6, 2, 0.8, 4);
let s = train_test_split(&x, &y, 0.3, true, Some(0))?;
let space = SearchSpace::new(vec![Dim::uint("n_estimators", 10, 200), Dim::log("learning_rate", 0.01, 0.5), Dim::uint("max_depth", 1, 6)]);
let t = std::time::Instant::now();
let (bp, bs, trials) = hyperband(&space, 3.0, 1.0 / 9.0, 0, |p, budget| {
    let n = ((s.x_train.nrows() as f64) * budget) as usize;
    let idx: Vec<usize> = (0..n).collect();
    let mut m = GradientBoostingClassifier::default();
    m.set_params(p)?;
    m.fit(&s.x_train.select_rows(&idx), &s.y_train[..n])?;
    m.score(&s.x_test, &s.y_test)
})?;
println!("Hyperband: {} trials in {:.1}s; best accuracy {bs:.3} with {:?}", trials.len(), t.elapsed().as_secs_f32(), bp);
let mut levels: Vec<u32> = trials.iter().map(|t| (t.budget * 100.0).round() as u32).collect();
levels.sort_unstable();
levels.dedup();
println!("budget levels used (% of training rows): {:?}", levels);
'''),
    py(r'''
t = np.array(rs["trace"]); plt.plot(t, "o", ms=3, label="evaluation"); plt.plot(np.maximum.accumulate(t), label="best so far")
plt.xlabel("evaluation"); plt.ylabel("objective"); plt.legend(); plt.title("Bayesian optimisation"); plt.show()
'''),
    md("""## 3. Model compression: quantisation, half precision, pruning and fused kernels"""),
    rs(r'''
use dsml::core::Rng;
use dsml::tensor::Tensor;
use dsml::optimization::{quant::{quantize_i8, quantize_i4, report}, half::{f32_to_f16, f16_to_f32, f32_to_bf16, bf16_to_f32},
                         prune::{magnitude_prune, sparsity}, fusion::{input, c, compile}};

let mut rng = Rng::new(0);
let w = Tensor::randn(&[256, 256], 0.05, &mut rng);
let fp32_bytes = w.numel() * 4;
let q8 = quantize_i8(&w)?;
let r8 = report(&w, &q8.dequantize(), q8.size_bytes());
let q4 = quantize_i4(&w, 32);
let r4 = report(&w, &q4.dequantize(), q4.size_bytes());
println!("int8: {:.1}x smaller, RMSE {:.2e} | int4 (groups of 32): {:.1}x smaller, RMSE {:.2e}  (fp32 = {fp32_bytes} bytes)",
         r8.compression_ratio, r8.rmse, r4.compression_ratio, r4.rmse);
let x = Tensor::randn(&[8, 256], 1.0, &mut rng);
let exact = x.matmul(&w)?;
let approx = q8.matmul_left(&x)?;
let rel = exact.data.iter().zip(&approx.data).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt() / exact.data.iter().map(|a| a * a).sum::<f32>().sqrt();
println!("int8 matmul relative error {rel:.2e}");
let v = 3.14159f32;
println!("f16({v}) = {}, bf16({v}) = {}", f16_to_f32(f32_to_f16(v)), bf16_to_f32(f32_to_bf16(v)));

let mut pruned = w.clone();
magnitude_prune(&mut pruned, 0.8);
println!("magnitude pruning: sparsity {:.2}", sparsity(&pruned));

// kernel fusion: gelu-like expression evaluated in one pass instead of one tensor per op
let e = (input(0) * input(1) + c(1.0)).tanh() * input(0);
let k = compile(&e);
let a = Tensor::randn(&[1 << 16], 1.0, &mut rng);
let b = Tensor::randn(&[1 << 16], 1.0, &mut rng);
let median = |f: &dyn Fn() -> dsml::core::Result<Tensor>| -> dsml::core::Result<f64> {
    let mut t = vec![];
    for _ in 0..15 { let t0 = std::time::Instant::now(); f()?; t.push(t0.elapsed().as_secs_f64() * 1e3); }
    t.sort_by(|a, b| a.total_cmp(b));
    Ok(t[7])
};
let same = e.eval_naive(&[&a, &b])?.approx_eq(&k.run(&[&a, &b])?, 1e-6);
let (tn, tf) = (median(&|| e.eval_naive(&[&a, &b]))?, median(&|| k.run(&[&a, &b]))?);
println!("fused kernel ({} ops): same result {same}; median of 15 runs: one op at a time {tn:.2} ms, fused {tf:.2} ms", k.n_ops());
'''),
    rs(r'''
use dsml::core::Rng;
use dsml::deep::{layers::Mlp, optim::{Adam, Optimizer}, ParamStore};
use dsml::tensor::{Tape, Tensor};
use dsml::optimization::distill::distillation_loss;

// knowledge distillation: the teacher was trained on 600 labelled points; the student sees
// only 80 labelled points, plus the teacher's soft predictions on those same 80 points
let (x, y) = dsml::data::datasets::make_moons(600, 0.3, 1);
let (xv, yv) = dsml::data::datasets::make_moons(2000, 0.3, 9); // held-out evaluation set
let few: Vec<usize> = (0..80).collect();
let xs = Tensor::from_matrix(&x.select_rows(&few));
let ls: Vec<usize> = few.iter().map(|&i| y[i] as usize).collect();
let (xa, la) = (Tensor::from_matrix(&x), y.iter().map(|&v| v as usize).collect::<Vec<_>>());
let (xvt, lv) = (Tensor::from_matrix(&xv), yv.iter().map(|&v| v as usize).collect::<Vec<_>>());
let train = |sizes: &[usize], xt: &Tensor, labels: &[usize], teacher: Option<&Tensor>, seed: u64, steps: usize| -> (ParamStore, Mlp) {
    let mut ps = ParamStore::new();
    let net = Mlp::new(&mut ps, "m", sizes, "relu", &mut Rng::new(seed));
    let mut opt = Adam::new(0.01);
    for _ in 0..steps {
        let tape = Tape::new();
        let p = ps.bind(&tape);
        let out = net.forward(&p, tape.constant(xt.clone()), None);
        let loss = match teacher { Some(t) => distillation_loss(out, t, labels, 4.0, 0.9), None => out.cross_entropy(labels, None) };
        let g = p.grads(&tape.backward(loss));
        opt.step(&mut ps, &g);
    }
    (ps, net)
};
let acc = |ps: &ParamStore, net: &Mlp| { let tape = Tape::new(); let p = ps.bind(&tape);
    let pred = net.forward(&p, tape.constant(xvt.clone()), None).value().argmax_last();
    pred.iter().zip(&lv).filter(|(a, b)| a == b).count() as f32 / lv.len() as f32 };
let (tps, tnet) = train(&[2, 64, 64, 2], &xa, &la, None, 0, 300);
let soft = { let tape = Tape::new(); let p = tps.bind(&tape); tnet.forward(&p, tape.constant(xs.clone()), None).value() };
println!("teacher ({} parameters, 600 labels): held-out accuracy {:.3}", tps.num_parameters(), acc(&tps, &tnet));
for seed in 0..3 {
    let (bps, bnet) = train(&[2, 16, 16, 2], &xs, &ls, None, seed, 400);
    let (dps, dnet) = train(&[2, 16, 16, 2], &xs, &ls, Some(&soft), seed, 400);
    println!("student ({} parameters, 80 labels), seed {seed}: trained alone {:.3}, distilled (T=4, alpha=0.9) {:.3}",
             bps.num_parameters(), acc(&bps, &bnet), acc(&dps, &dnet));
}
'''),
]

main("16_automl_and_optimization", "AutoML, hyper-parameter search and model compression",
     """`dsml::automl` (AutoML, Bayesian optimisation, Hyperband) and `dsml::optimization` (int8/int4
quantisation, f16/bf16, pruning, fused element-wise kernels, knowledge distillation).""", cells)
