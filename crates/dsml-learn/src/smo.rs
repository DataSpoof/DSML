//! The SMO solver behind the kernel SVMs, after LIBSVM: second-order working-set selection
//! (Fan, Chen & Lin 2005), a cache of kernel rows and shrinking.
//!
//! The solver minimises ½αᵀQα + pᵀα subject to yᵀα = const and 0 ≤ α ≤ C, with
//! Q[s][t] = y[s] y[t] K(s, t). It stores F[t] = y[t] · gradient[t] instead of the gradient, so
//! that no signs appear in the loops over all variables and they vectorise.
//!
//! *Shrinking*: most variables that reach 0 or C stay there. The solver leaves them out of its loops
//! (and out of the cached rows). Before it stops, it computes their gradient again and continues
//! if one of them violates the optimality conditions, so the result has the same tolerance.

use crate::svm::Kernel;
use dsml_core::parallel::{default_threads, pool_map};
use dsml_core::simd::vectorize;
use dsml_core::Matrix;
use std::collections::HashMap;
use std::sync::Arc;

/// Memory for cached kernel rows, as in LIBSVM and scikit-learn. Like theirs, the cached values are in
/// single precision.
const CACHE_BYTES: usize = 200_000_000;
/// Kernel evaluations worth handing to the worker pool.
const PAR_EVALS: usize = 4096;
const TAU: f64 = 1e-12;

/// The problem. Variable `t` belongs to sample `t % x.nrows()` (ε-SVR has two per sample).
pub(crate) struct Problem<'a> {
    pub x: &'a Matrix,
    pub y: &'a [f64],
    pub p: &'a [f64],
    pub c: &'a [f64],
    pub kernel: &'a Kernel,
    pub alpha: Vec<f64>,
    pub eps: f64,
    pub max_iter: usize,
}

pub(crate) struct Solution {
    pub alpha: Vec<f64>,
    pub rho: f64,
    /// Σ y[s] α[s] K(s, t) for every variable `t`: the decision value plus ρ.
    pub kernel_sum: Vec<f64>,
}

/// What the pool needs to evaluate kernels.
struct Data {
    x: Matrix,
    kernel: Kernel,
}

struct Solver<'a> {
    prob: &'a Problem<'a>,
    data: Arc<Data>,
    /// The variables still in the loops, ascending, and their values in this order.
    active: Arc<Vec<u32>>,
    /// The distinct samples of `active`, and the position of every active variable among them.
    samples: Arc<Vec<u32>>,
    position: Option<Vec<u32>>,
    f: Vec<f64>,
    alpha: Vec<f64>,
    diag: Vec<f64>,
    /// 0 where α may grow in the direction of y (`up`) or against it (`low`), −∞ elsewhere.
    up: Vec<f64>,
    low: Vec<f64>,
    /// Values of the variables that are not active.
    all_alpha: Vec<f64>,
    cache: HashMap<u32, (Arc<Vec<f32>>, u64)>,
    clock: u64,
}

/// Index and value of the maximum of `value(t)`, `t < n` (`None` if all are −∞ or `n` is 0).
#[inline(always)]
fn arg_max(n: usize, value: impl Fn(usize) -> f64) -> Option<(usize, f64)> {
    const BLOCK: usize = 128;
    let (mut best, mut at) = (f64::NEG_INFINITY, 0);
    let mut buf = [0.0f64; BLOCK];
    for start in (0..n).step_by(BLOCK) {
        let len = BLOCK.min(n - start);
        for (i, b) in buf[..len].iter_mut().enumerate() {
            *b = value(start + i);
        }
        let mut lanes = [f64::NEG_INFINITY; 8];
        for c in buf[..len].chunks(8) {
            for (l, v) in lanes.iter_mut().zip(c) {
                *l = if *v > *l { *v } else { *l };
            }
        }
        let m = lanes.iter().fold(f64::NEG_INFINITY, |a, v| a.max(*v));
        if m > best {
            best = m;
            at = start + buf[..len].iter().position(|v| *v == m).unwrap_or(0);
        }
    }
    (best > f64::NEG_INFINITY).then_some((at, best))
}

impl<'a> Solver<'a> {
    fn new(prob: &'a Problem<'a>) -> Self {
        let n = prob.y.len();
        let mut s = Solver {
            prob,
            data: Arc::new(Data {
                x: prob.x.clone(),
                kernel: prob.kernel.clone(),
            }),
            active: Arc::default(),
            samples: Arc::default(),
            position: None,
            f: (0..n).map(|t| prob.y[t] * prob.p[t]).collect(),
            alpha: vec![],
            diag: vec![],
            up: vec![],
            low: vec![],
            all_alpha: prob.alpha.clone(),
            cache: HashMap::new(),
            clock: 0,
        };
        s.set_active((0..n as u32).collect());
        let everything: Vec<u32> = (0..n as u32).collect();
        let start = s.kernel_sums(everything);
        for (f, k) in s.f.iter_mut().zip(start) {
            *f += k;
        }
        s
    }

    /// Use these variables; `f` must already belong to them. Rows cached for another set are
    /// wrong afterwards.
    fn set_active(&mut self, active: Vec<u32>) {
        let l = self.prob.x.nrows() as u32;
        let kernel = &self.data.kernel;
        self.alpha = active.iter().map(|&t| self.all_alpha[t as usize]).collect();
        self.diag = active
            .iter()
            .map(|t| {
                let r = self.prob.x.row((t % l) as usize);
                kernel.eval(r, r)
            })
            .collect();
        if self.prob.y.len() > l as usize {
            let mut place = vec![u32::MAX; l as usize];
            for t in &active {
                place[(t % l) as usize] = 0;
            }
            let samples: Vec<u32> = (0..l).filter(|s| place[*s as usize] == 0).collect();
            for (i, s) in samples.iter().enumerate() {
                place[*s as usize] = i as u32;
            }
            self.position = Some(active.iter().map(|t| place[(t % l) as usize]).collect());
            self.samples = Arc::new(samples);
        } else {
            self.samples = Arc::new(active.clone());
        }
        self.active = Arc::new(active);
        self.up = vec![0.0; self.alpha.len()];
        self.low = vec![0.0; self.alpha.len()];
        (0..self.alpha.len()).for_each(|t| self.update_status(t));
    }

    fn update_status(&mut self, t: usize) {
        let v = self.active[t] as usize;
        let (below, above) = (self.alpha[t] < self.prob.c[v], self.alpha[t] > 0.0);
        let positive = self.prob.y[v] > 0.0;
        let open = |b: bool| if b { 0.0 } else { f64::NEG_INFINITY };
        self.up[t] = open(if positive { below } else { above });
        self.low[t] = open(if positive { above } else { below });
    }

    /// Σ y[s] α[s] K(s, t) for each of the variables `t`, with the current α of all variables.
    fn kernel_sums(&self, targets: Vec<u32>) -> Vec<f64> {
        let l = self.prob.x.nrows();
        let mut coef = vec![0.0; l];
        for (t, a) in self.all_alpha.iter().enumerate() {
            coef[t % l] += self.prob.y[t] * a;
        }
        let sv: Vec<u32> = (0..l as u32).filter(|s| coef[*s as usize] != 0.0).collect();
        let mut wanted: Vec<u32> = targets.iter().map(|t| t % l as u32).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let coef: Vec<f64> = sv.iter().map(|&s| coef[s as usize]).collect();
        let data = Arc::clone(&self.data);
        let per = (PAR_EVALS / sv.len().max(1)).max(8);
        let jobs: Vec<Vec<u32>> = wanted.chunks(per).map(<[u32]>::to_vec).collect();
        let sums = pool_map(jobs, move |targets| {
            let mut row = vec![0.0; sv.len()];
            targets
                .iter()
                .map(|&t| {
                    let rows = sv.iter().map(|&s| data.x.row(s as usize));
                    data.kernel
                        .eval_rows(data.x.row(t as usize), rows, &mut row);
                    dsml_core::simd::dot(&row, &coef)
                })
                .collect::<Vec<f64>>()
        })
        .concat();
        let mut by_sample = vec![0.0; l];
        for (s, v) in wanted.iter().zip(sums) {
            by_sample[*s as usize] = v;
        }
        targets.iter().map(|t| by_sample[*t as usize % l]).collect()
    }

    /// K(active variable `i`, every active variable).
    fn row(&mut self, i: usize) -> Arc<Vec<f32>> {
        self.clock += 1;
        let sample = self.active[i] % self.prob.x.nrows() as u32;
        if let Some((row, used)) = self.cache.get_mut(&sample) {
            *used = self.clock;
            return Arc::clone(row);
        }
        let n = self.samples.len();
        let evaluate = move |data: &Data, samples: &[u32]| {
            let mut out = vec![0.0; samples.len()];
            let rows = samples.iter().map(|&s| data.x.row(s as usize));
            data.kernel
                .eval_rows(data.x.row(sample as usize), rows, &mut out);
            out.iter().map(|v| *v as f32).collect::<Vec<f32>>()
        };
        let mut row = if n >= PAR_EVALS {
            let per = n.div_ceil(default_threads().max(1));
            let (data, samples) = (Arc::clone(&self.data), Arc::clone(&self.samples));
            let starts: Vec<usize> = (0..n).step_by(per).collect();
            pool_map(starts, move |a| {
                evaluate(&data, &samples[a..(a + per).min(samples.len())])
            })
            .concat()
        } else {
            evaluate(&self.data, &self.samples)
        };
        if let Some(position) = &self.position {
            row = position.iter().map(|&p| row[p as usize]).collect();
        }
        let capacity = (CACHE_BYTES / (4 * row.len().max(1))).max(2);
        if self.cache.len() >= capacity {
            let oldest = self.cache.iter().min_by_key(|(_, (_, used))| *used);
            if let Some(s) = oldest.map(|(s, _)| *s) {
                self.cache.remove(&s);
            }
        }
        let row = Arc::new(row);
        self.cache.insert(sample, (Arc::clone(&row), self.clock));
        row
    }

    /// The most violating pair, with the kernel row of its first member. `None` at the optimum.
    fn select(&mut self) -> Option<(usize, usize, Arc<Vec<f32>>)> {
        let n = self.f.len();
        let (f, up) = (&self.f, &self.up);
        let (i, g_up) = vectorize(|| arg_max(n, |t| up[t] - f[t]))?;
        let ki = self.row(i);
        let (f, low, diag) = (&self.f[..n], &self.low[..n], &self.diag[..n]);
        let (k, kii) = (&ki[..n], diag[i]);
        let (j, g_low) = vectorize(|| {
            let g_low = arg_max(n, |t| low[t] + f[t]);
            let gain = arg_max(n, |t| {
                let d = g_up + f[t] + low[t];
                let quad = kii + diag[t] - 2.0 * k[t] as f64;
                let quad = if quad > 0.0 { quad } else { TAU };
                if d > 0.0 {
                    d * d / quad
                } else {
                    f64::NEG_INFINITY
                }
            });
            Some((gain?.0, g_low?.1))
        })?;
        (g_up + g_low >= self.prob.eps).then_some((i, j, ki))
    }

    /// Optimise α[i] and α[j] and update F.
    fn step(&mut self, i: usize, j: usize, ki: &[f32]) {
        let kj = self.row(j);
        let (vi, vj) = (self.active[i] as usize, self.active[j] as usize);
        let (yi, yj) = (self.prob.y[vi], self.prob.y[vj]);
        let (ci, cj) = (self.prob.c[vi], self.prob.c[vj]);
        let quad = (self.diag[i] + self.diag[j] - 2.0 * ki[j] as f64).max(TAU);
        // move y[i] α[i] up and y[j] α[j] down by d, as far as the box allows
        let (oi, oj) = (self.alpha[i], self.alpha[j]);
        let room_i = if yi > 0.0 { ci - oi } else { oi };
        let room_j = if yj > 0.0 { oj } else { cj - oj };
        let d = ((self.f[j] - self.f[i]) / quad).min(room_i).min(room_j);
        // (exactly onto the bound if the step reaches it)
        self.alpha[i] = if d >= room_i {
            if yi > 0.0 {
                ci
            } else {
                0.0
            }
        } else {
            oi + yi * d
        };
        self.alpha[j] = if d >= room_j {
            if yj > 0.0 {
                0.0
            } else {
                cj
            }
        } else {
            oj - yj * d
        };
        let di = yi * (self.alpha[i] - oi);
        let dj = yj * (self.alpha[j] - oj);
        vectorize(|| {
            for ((f, a), b) in self.f.iter_mut().zip(ki).zip(&*kj) {
                *f += di * *a as f64 + dj * *b as f64;
            }
        });
        self.update_status(i);
        self.update_status(j);
    }

    fn save_alpha(&mut self) {
        for (t, a) in self.active.iter().zip(&self.alpha) {
            self.all_alpha[*t as usize] = *a;
        }
    }

    /// Leave out the variables at a bound that point away from the feasible region by more than
    /// the current violation.
    fn shrink(&mut self) {
        let n = self.f.len();
        let best = |pen: &[f64], sign: f64| {
            let f = &self.f;
            vectorize(|| arg_max(n, |t| pen[t] + sign * f[t])).map_or(f64::NEG_INFINITY, |b| b.1)
        };
        let (g_up, g_low) = (best(&self.up, -1.0), best(&self.low, 1.0));
        let keep: Vec<bool> = (0..n)
            .map(|t| {
                // a variable that can only move up (down) with F above (below) all candidates
                let only_up = self.low[t] < 0.0 && self.f[t] > g_low;
                let only_down = self.up[t] < 0.0 && -self.f[t] > g_up;
                !(only_up || only_down)
            })
            .collect();
        let kept = keep.iter().filter(|k| **k).count();
        // rewriting the cached rows costs time: wait until it pays
        if kept * 10 > n * 9 || kept < 2 {
            return;
        }
        self.save_alpha();
        let pick = |v: &[u32]| -> Vec<u32> {
            let kept = v.iter().zip(&keep).filter(|(_, k)| **k);
            kept.map(|(v, _)| *v).collect()
        };
        let active = pick(&self.active);
        let mut k = keep.iter();
        self.f.retain(|_| *k.next().unwrap_or(&true));
        for (row, _) in self.cache.values_mut() {
            let short = row.iter().zip(&keep).filter(|(_, k)| **k);
            *row = Arc::new(short.map(|(v, _)| *v).collect());
        }
        self.set_active(active);
    }

    /// Take all variables back in.
    fn restore(&mut self) {
        let n = self.prob.y.len();
        if self.active.len() == n {
            return;
        }
        self.save_alpha();
        let mut f = vec![f64::NAN; n];
        for (t, v) in self.active.iter().zip(&self.f) {
            f[*t as usize] = *v;
        }
        let missing: Vec<u32> = (0..n as u32).filter(|t| f[*t as usize].is_nan()).collect();
        for (t, s) in missing.iter().zip(self.kernel_sums(missing.clone())) {
            let t = *t as usize;
            f[t] = self.prob.y[t] * self.prob.p[t] + s;
        }
        self.f = f;
        self.cache.clear();
        self.set_active((0..n as u32).collect());
    }
}

/// Solve the problem; see the module documentation.
pub(crate) fn solve(prob: &Problem) -> Solution {
    let n = prob.y.len();
    let mut s = Solver::new(prob);
    let period = n.min(1000);
    let mut countdown = period;
    let mut near_end = false;
    for _ in 0..prob.max_iter {
        countdown -= 1;
        if countdown == 0 {
            countdown = period;
            s.shrink();
        }
        let next = match s.select() {
            Some(pair) => Some(pair),
            None if s.active.len() < n => {
                // optimal for the active variables: check the others
                s.restore();
                if !near_end {
                    near_end = true;
                    countdown = period;
                }
                s.select()
            }
            None => None,
        };
        let Some((i, j, ki)) = next else { break };
        s.step(i, j, &ki);
    }
    s.restore();
    s.save_alpha();
    let (mut ub, mut lb, mut sum_free, mut free) = (f64::INFINITY, f64::NEG_INFINITY, 0.0, 0.0);
    for t in 0..n {
        match (s.up[t] == 0.0, s.low[t] == 0.0) {
            (true, true) => {
                free += 1.0;
                sum_free += s.f[t];
            }
            (true, false) => ub = ub.min(s.f[t]),
            (false, true) => lb = lb.max(s.f[t]),
            (false, false) => {}
        }
    }
    let rho = if free > 0.0 {
        sum_free / free
    } else {
        (ub + lb) / 2.0
    };
    let kernel_sum = (0..n).map(|t| s.f[t] - prob.y[t] * prob.p[t]).collect();
    Solution {
        alpha: s.all_alpha,
        rho,
        kernel_sum,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;

    /// The optimality conditions hold for all variables, also those left out on the way.
    #[test]
    fn solution_is_optimal_and_feasible() {
        let mut rng = Rng::new(2);
        let l = 1500;
        let x = Matrix::from_fn(l, 3, |_, _| rng.normal());
        let label = |i: usize| x.get(i, 0) + x.get(i, 1) * x.get(i, 2);
        let kernel = Kernel {
            kind: "rbf".into(),
            gamma: 0.5,
            degree: 3.0,
            coef0: 0.0,
        };
        // a classifier with noisy labels and a regression with two variables per sample
        let noisy: Vec<f64> = (0..l).map(|i| label(i) + rng.normal() * 0.5).collect();
        let class: Vec<f64> = noisy.iter().map(|v| v.signum()).collect();
        let sign: Vec<f64> = (0..2 * l).map(|t| if t < l { 1.0 } else { -1.0 }).collect();
        let reg: Vec<f64> = (0..2 * l).map(|t| 0.1 - sign[t] * noisy[t % l]).collect();
        for (y, p, c) in [(&class, vec![-1.0; l], 2.0), (&sign, reg, 5.0)] {
            let n = y.len();
            let eps = 1e-3;
            let sol = solve(&Problem {
                x: &x,
                y,
                p: &p,
                c: &vec![c; n],
                kernel: &kernel,
                alpha: vec![0.0; n],
                eps,
                max_iter: 1_000_000,
            });
            assert!(sol.alpha.iter().all(|a| (0.0..=c).contains(a)));
            let balance: f64 = sol.alpha.iter().zip(y).map(|(a, y)| a * y).sum();
            assert!(balance.abs() < 1e-9, "{balance}");
            let (mut up, mut low) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
            for t in 0..n {
                let sum: f64 = (0..n)
                    .filter(|s| sol.alpha[*s] > 0.0)
                    .map(|s| sol.alpha[s] * y[s] * kernel.eval(x.row(s % l), x.row(t % l)))
                    .sum();
                assert!((sum - sol.kernel_sum[t]).abs() < 1e-4);
                let f = sum + y[t] * p[t];
                let (below, above) = (sol.alpha[t] < c, sol.alpha[t] > 0.0);
                if (y[t] > 0.0 && below) || (y[t] < 0.0 && above) {
                    up = up.max(-f);
                }
                if (y[t] > 0.0 && above) || (y[t] < 0.0 && below) {
                    low = low.max(f);
                }
            }
            assert!(up + low < eps + 1e-4, "violation {}", up + low);
        }
    }
}
