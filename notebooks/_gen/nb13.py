from nblib import md, py, rs, main

cells = [
    md("""## 1. Gaussian processes and Bayesian linear regression
Both give a predictive mean *and* a standard deviation. The GP is fit on a few noisy points of a
sine curve; its uncertainty grows away from the data."""),
    rs(r'''
use dsml::core::{Matrix, Estimator};
use dsml::probabilistic::{gp::GaussianProcessRegressor, bayes::BayesianLinearRegression};

let mut rng = dsml::core::Rng::new(0);
let xs: Vec<f64> = vec![-4.0, -3.0, -2.2, -1.0, 0.3, 1.0, 1.4, 4.0];
let ys: Vec<f64> = xs.iter().map(|x: &f64| x.sin() + 0.1 * rng.normal()).collect();
let x = Matrix::column(&xs);
let grid: Vec<f64> = (0..200).map(|i| -6.0 + 12.0 * i as f64 / 199.0).collect();
let mut gp = GaussianProcessRegressor::new(1.0, 0.01);
gp.fit(&x, &ys)?;
let (mu, sd) = gp.predict_dist(&Matrix::column(&grid))?;
println!("GP at x=0.3 (observed): {:.3} ± {:.3};  at x=5.5 (far from data): {:.3} ± {:.3}", mu[105], sd[105], mu[191], sd[191]);

let xl = Matrix::from_fn(50, 1, |i, _| i as f64 / 10.0);
let yl: Vec<f64> = (0..50).map(|i| 2.0 * i as f64 / 10.0 + 1.0 + 0.3 * rng.normal()).collect();
let mut blr = BayesianLinearRegression::new(1e-2, 10.0);
blr.fit(&xl, &yl)?;
let (m, s) = blr.predict_dist(&Matrix::column(&[2.0, 10.0]))?;
println!("Bayesian linear regression: y(2) = {:.2} ± {:.2}, y(10) = {:.2} ± {:.2} (extrapolation is less certain)", m[0], s[0], m[1], s[1]);
nb::emit("xs", &xs); nb::emit("ys", &ys); nb::emit("grid", &grid); nb::emit("mu", &mu); nb::emit("sd", &sd);
'''),
    py(r'''
g, mu, sd = np.array(rs["grid"]), np.array(rs["mu"]), np.array(rs["sd"])
plt.fill_between(g, mu - 2 * sd, mu + 2 * sd, alpha=0.25, label="±2 sd")
plt.plot(g, mu, label="GP mean"); plt.plot(g, np.sin(g), "k--", lw=0.8, label="true function")
plt.scatter(rs["xs"], rs["ys"], c="r", zorder=3, label="observations"); plt.legend(); plt.show()
'''),
    md("""## 2. MCMC: Metropolis-Hastings and Hamiltonian Monte Carlo
Sampling a correlated 2-D Gaussian. HMC uses the gradient and mixes much faster, which shows in
the effective sample size."""),
    rs(r'''
use dsml::probabilistic::mcmc::{metropolis_hastings, hmc, effective_sample_size, r_hat};

// log-density of N(0, [[1, 0.9], [0.9, 1]])
let rho = 0.9;
let logp = |x: &[f64]| -(x[0] * x[0] - 2.0 * rho * x[0] * x[1] + x[1] * x[1]) / (2.0 * (1.0 - rho * rho));
let grad = |x: &[f64]| vec![-(x[0] - rho * x[1]) / (1.0 - rho * rho), -(x[1] - rho * x[0]) / (1.0 - rho * rho)];
let (mh, acc_mh) = metropolis_hastings(logp, &[2.0, -2.0], 0.5, 4000, 500, 0);
let (hm, acc_h) = hmc(logp, grad, &[2.0, -2.0], 0.2, 10, 4000, 500, 0);
for (name, chain, acc) in [("Metropolis-Hastings", &mh, acc_mh), ("HMC", &hm, acc_h)] {
    let x0: Vec<f64> = chain.iter().map(|s| s[0]).collect();
    let corr = chain.iter().map(|s| s[0] * s[1]).sum::<f64>() / chain.len() as f64;
    println!("{name:<20} acceptance {acc:.2}, E[x0 x1] = {corr:.3} (true 0.9), effective sample size of x0: {:.0} of {}",
             effective_sample_size(&x0), x0.len());
}
let chains: Vec<Vec<f64>> = (0..4).map(|s| hmc(logp, grad, &[3.0 - 2.0 * s as f64, 1.0], 0.2, 10, 1000, 200, s).0.iter().map(|v| v[0]).collect()).collect();
println!("R-hat over 4 HMC chains: {:.3} (close to 1 means converged)", r_hat(&chains));
nb::emit("mh", &mh[..1000]);
nb::emit("hmc", &hm[..1000]);
'''),
    py(r'''
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True, sharey=True)
for a, k in zip(ax, ["mh", "hmc"]):
    c = np.array(rs[k]); a.plot(c[:, 0], c[:, 1], lw=0.3, alpha=0.6); a.set_title(k.upper() + " (first 1000 draws)")
plt.show()
'''),
    md("## 3. Hidden Markov models, Kalman filtering and Bayesian A/B tests"),
    rs(r'''
use dsml::probabilistic::{hmm::Hmm, kalman::KalmanFilter, bayes::ab_test};

// HMM: a "fair/loaded die" style model with 2 hidden states and 3 symbols
let truth = Hmm::new(vec![0.8, 0.2], vec![vec![0.95, 0.05], vec![0.1, 0.9]], vec![vec![0.6, 0.3, 0.1], vec![0.1, 0.2, 0.7]])?;
let seqs: Vec<Vec<usize>> = (0..40).map(|s| truth.sample(100, s).1).collect();
// Baum-Welch (EM) can stall at a symmetric saddle point, so use several random restarts
// and keep the model with the highest likelihood
let mut best: Option<(f64, Hmm)> = None;
for seed in 0..5 {
    let mut m = Hmm::random(2, 3, seed);
    let ll = *m.fit(&seqs, 100)?.last().unwrap();
    println!("restart {seed}: log-likelihood {ll:.1}");
    if best.as_ref().map_or(true, |(b, _)| ll > *b) { best = Some((ll, m)); }
}
let (best_ll, model) = best.unwrap();
let true_ll: f64 = seqs.iter().map(|s| truth.log_likelihood(s)).sum::<Result<f64, _>>()?;
println!("best restart {best_ll:.1}; the true model scores {true_ll:.1}");
let (states, obs) = truth.sample(60, 99);
let score = |p: &[usize]| { let a = p.iter().zip(&states).filter(|(a, b)| a == b).count(); a.max(60 - a) };
println!("Viterbi recovers {} of 60 hidden states (up to relabelling); with the true model: {}",
         score(&model.viterbi(&obs)?), score(&truth.viterbi(&obs)?));

// Kalman filter: track a moving object from noisy positions
let mut rng = dsml::core::Rng::new(0);
let true_pos: Vec<f64> = (0..80).map(|t| 0.5 * t as f64 + 3.0 * (t as f64 / 10.0).sin()).collect();
let zs: Vec<Vec<f64>> = true_pos.iter().map(|p| vec![p + 2.0 * rng.normal()]).collect();
let kf = KalmanFilter::constant_velocity(1.0, 0.05, 4.0);
let filt = kf.filter(&zs)?;
let smooth = kf.smooth(&zs)?;
let rmse = |est: &[f64]| (est.iter().zip(&true_pos).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / 80.0).sqrt();
let raw: Vec<f64> = zs.iter().map(|z| z[0]).collect();
let fpos: Vec<f64> = filt.means.iter().map(|m| m[0]).collect();
let spos: Vec<f64> = smooth.means.iter().map(|m| m[0]).collect();
println!("position RMSE: measurements {:.2}, Kalman filter {:.2}, RTS smoother {:.2}", rmse(&raw), rmse(&fpos), rmse(&spos));
nb::emit("kf", &(true_pos, raw, fpos, spos));

let r = ab_test(120, 2400, 156, 2400, 100_000, 0);
println!("A/B test (5.0% vs 6.5% conversion): P(B better) = {:.3}, expected lift {:+.1}%, 95% interval of the difference ({:+.4}, {:+.4})",
         r.prob_b_better, 100.0 * r.expected_lift, r.diff_ci.0, r.diff_ci.1);
'''),
    py(r'''
t, z, f, s = [np.array(v) for v in rs["kf"]]
plt.plot(t, "k", label="true position"); plt.plot(z, ".", ms=3, alpha=0.5, label="measurements")
plt.plot(f, label="Kalman filter"); plt.plot(s, label="RTS smoother"); plt.legend(); plt.show()
'''),
    md("""## 4. Conformal prediction
Distribution-free prediction intervals and sets with a guaranteed coverage of 1 − α, on top of any
model."""),
    rs(r'''
use dsml::core::{Estimator, Matrix};
use dsml::probabilistic::conformal::{ConformalRegressor, ConformalClassifier};
use dsml::learn::ensemble::{RandomForestRegressor, RandomForestClassifier};

let (x, y) = dsml::data::datasets::make_friedman1(1500, 5, 1.0, 0);
let idx = |a: usize, b: usize| (a..b).collect::<Vec<_>>();
let (xtr, xcal, xte) = (x.select_rows(&idx(0, 700)), x.select_rows(&idx(700, 1100)), x.select_rows(&idx(1100, 1500)));
let (ytr, ycal, yte) = (&y[..700], &y[700..1100], &y[1100..]);
let mut rf = RandomForestRegressor::default();
rf.fit(&xtr, ytr)?;
let mut cr = ConformalRegressor::new(Box::new(rf), 0.1);
cr.calibrate(&xcal, ycal)?;
let iv = cr.predict_interval(&xte)?;
let cover = iv.iter().zip(yte).filter(|((lo, hi), y)| lo <= *y && *y <= hi).count() as f64 / yte.len() as f64;
println!("regression: target coverage 90%, observed {:.1}%, mean interval width {:.2}", 100.0 * cover, iv.iter().map(|(a, b)| b - a).sum::<f64>() / iv.len() as f64);

let (xc, yc) = dsml::data::datasets::make_classification(1500, 6, 4, 3, 0.8, 1);
let (xtr, xcal, xte) = (xc.select_rows(&idx(0, 700)), xc.select_rows(&idx(700, 1100)), xc.select_rows(&idx(1100, 1500)));
let mut rfc = RandomForestClassifier::default();
rfc.fit(&xtr, &yc[..700])?;
let mut cc = ConformalClassifier::new(Box::new(rfc), 0.1);
cc.calibrate(&xcal, &yc[700..1100])?;
let sets = cc.predict_set(&xte)?;
let cover = sets.iter().zip(&yc[1100..]).filter(|(s, y)| s.contains(y)).count() as f64 / 400.0;
println!("classification: target coverage 90%, observed {:.1}%, mean set size {:.2} (of 3 classes)", 100.0 * cover, sets.iter().map(|s| s.len()).sum::<usize>() as f64 / 400.0);
'''),
]

main("13_probabilistic", "Probabilistic modelling and uncertainty",
     """`dsml::probabilistic`: Gaussian processes, Bayesian linear regression, MCMC (Metropolis-Hastings and
HMC with convergence diagnostics), hidden Markov models, Kalman filtering and smoothing, Bayesian A/B
tests and conformal prediction.""", cells)
