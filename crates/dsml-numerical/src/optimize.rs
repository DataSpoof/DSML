//! Optimisation: gradient descent, L-BFGS, Newton, Nelder–Mead, projected gradient
//! (box constraints), proximal gradient / ISTA (L1 sparse), golden-section search.

use dsml_core::{DsmlError, Result};

/// Optimisation result.
#[derive(Clone, Debug)]
pub struct OptimResult {
    pub x: Vec<f64>,
    pub f: f64,
    pub iterations: usize,
    pub converged: bool,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Backtracking (Armijo) line search along `dir`.
fn line_search<F: Fn(&[f64]) -> (f64, Vec<f64>)>(
    f: &F,
    x: &[f64],
    fx: f64,
    g: &[f64],
    dir: &[f64],
) -> (f64, Vec<f64>, f64, Vec<f64>) {
    let slope = dot(g, dir);
    let mut t = 1.0;
    for _ in 0..60 {
        let xn: Vec<f64> = x.iter().zip(dir).map(|(a, d)| a + t * d).collect();
        let (fxn, gn) = f(&xn);
        if fxn.is_finite() && fxn <= fx + 1e-4 * t * slope {
            return (t, xn, fxn, gn);
        }
        t *= 0.5;
    }
    let (fxn, gn) = f(x);
    (0.0, x.to_vec(), fxn, gn)
}

/// Gradient descent with backtracking line search. `f` returns (value, gradient).
pub fn gradient_descent<F: Fn(&[f64]) -> (f64, Vec<f64>)>(
    f: F,
    x0: &[f64],
    tol: f64,
    max_iter: usize,
) -> OptimResult {
    let mut x = x0.to_vec();
    let (mut fx, mut g) = f(&x);
    for it in 0..max_iter {
        if norm(&g) < tol {
            return OptimResult {
                x,
                f: fx,
                iterations: it,
                converged: true,
            };
        }
        let dir: Vec<f64> = g.iter().map(|v| -v).collect();
        let (t, xn, fxn, gn) = line_search(&f, &x, fx, &g, &dir);
        if t == 0.0 {
            return OptimResult {
                x,
                f: fx,
                iterations: it,
                converged: false,
            };
        }
        x = xn;
        fx = fxn;
        g = gn;
    }
    OptimResult {
        x,
        f: fx,
        iterations: max_iter,
        converged: norm(&g) < tol,
    }
}

/// Limited-memory BFGS (two-loop recursion, memory `m`).
pub fn lbfgs<F: Fn(&[f64]) -> (f64, Vec<f64>)>(
    f: F,
    x0: &[f64],
    m: usize,
    tol: f64,
    max_iter: usize,
) -> OptimResult {
    let mut x = x0.to_vec();
    let (mut fx, mut g) = f(&x);
    let mut s_hist: Vec<Vec<f64>> = Vec::new();
    let mut y_hist: Vec<Vec<f64>> = Vec::new();
    for it in 0..max_iter {
        if norm(&g) < tol {
            return OptimResult {
                x,
                f: fx,
                iterations: it,
                converged: true,
            };
        }
        // two-loop recursion
        let mut q = g.clone();
        let k = s_hist.len();
        let mut alpha = vec![0.0; k];
        for i in (0..k).rev() {
            let rho = 1.0 / dot(&y_hist[i], &s_hist[i]);
            alpha[i] = rho * dot(&s_hist[i], &q);
            for (qj, yj) in q.iter_mut().zip(&y_hist[i]) {
                *qj -= alpha[i] * yj;
            }
        }
        let gamma = if k > 0 {
            dot(&s_hist[k - 1], &y_hist[k - 1]) / dot(&y_hist[k - 1], &y_hist[k - 1])
        } else {
            1.0 / norm(&g).max(1.0)
        };
        q.iter_mut().for_each(|v| *v *= gamma);
        for i in 0..k {
            let rho = 1.0 / dot(&y_hist[i], &s_hist[i]);
            let beta = rho * dot(&y_hist[i], &q);
            for (qj, sj) in q.iter_mut().zip(&s_hist[i]) {
                *qj += (alpha[i] - beta) * sj;
            }
        }
        let mut dir: Vec<f64> = q.iter().map(|v| -v).collect();
        if dot(&dir, &g) >= 0.0 {
            dir = g.iter().map(|v| -v).collect();
            s_hist.clear();
            y_hist.clear();
        }
        let (t, xn, fxn, gn) = line_search(&f, &x, fx, &g, &dir);
        if t == 0.0 {
            return OptimResult {
                x,
                f: fx,
                iterations: it,
                converged: norm(&g) < tol.sqrt(),
            };
        }
        let s: Vec<f64> = xn.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = gn.iter().zip(&g).map(|(a, b)| a - b).collect();
        if dot(&s, &y) > 1e-12 {
            s_hist.push(s);
            y_hist.push(y);
            if s_hist.len() > m {
                s_hist.remove(0);
                y_hist.remove(0);
            }
        }
        let improvement = (fx - fxn).abs();
        x = xn;
        fx = fxn;
        g = gn;
        if improvement < 1e-15 * (1.0 + fx.abs()) {
            return OptimResult {
                x,
                f: fx,
                iterations: it + 1,
                converged: true,
            };
        }
    }
    OptimResult {
        x,
        f: fx,
        iterations: max_iter,
        converged: norm(&g) < tol,
    }
}

/// Newton's method with a user-supplied Hessian (damped by line search).
pub fn newton_method<F, H>(
    f: F,
    hess: H,
    x0: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<OptimResult>
where
    F: Fn(&[f64]) -> (f64, Vec<f64>),
    H: Fn(&[f64]) -> dsml_core::Matrix,
{
    let mut x = x0.to_vec();
    let (mut fx, mut g) = f(&x);
    for it in 0..max_iter {
        if norm(&g) < tol {
            return Ok(OptimResult {
                x,
                f: fx,
                iterations: it,
                converged: true,
            });
        }
        let mut h = hess(&x);
        // Levenberg-style damping to keep the step a descent direction.
        let mut lambda = 0.0;
        let step = loop {
            let mut hh = h.clone();
            for i in 0..hh.nrows() {
                let v = hh.get(i, i) + lambda;
                hh.set(i, i, v);
            }
            match crate::linalg::solve(&hh, &g) {
                Ok(s) if dot(&s, &g) > 0.0 => break s,
                _ => {
                    lambda = if lambda == 0.0 { 1e-6 } else { lambda * 10.0 };
                    if lambda > 1e12 {
                        return Err(DsmlError::numerical(
                            "newton_method: Hessian could not be regularised",
                        ));
                    }
                }
            }
            h = hess(&x);
        };
        let dir: Vec<f64> = step.iter().map(|v| -v).collect();
        let (t, xn, fxn, gn) = line_search(&f, &x, fx, &g, &dir);
        if t == 0.0 {
            return Ok(OptimResult {
                x,
                f: fx,
                iterations: it,
                converged: false,
            });
        }
        x = xn;
        fx = fxn;
        g = gn;
    }
    Ok(OptimResult {
        x,
        f: fx,
        iterations: max_iter,
        converged: norm(&g) < tol,
    })
}

/// Nelder–Mead simplex (derivative-free; handles non-smooth objectives).
pub fn nelder_mead<F: Fn(&[f64]) -> f64>(
    f: F,
    x0: &[f64],
    step: f64,
    tol: f64,
    max_iter: usize,
) -> OptimResult {
    let n = x0.len();
    let mut simplex: Vec<Vec<f64>> = vec![x0.to_vec()];
    for i in 0..n {
        let mut p = x0.to_vec();
        p[i] += if p[i] != 0.0 {
            step * p[i].abs().max(1e-3)
        } else {
            step
        };
        simplex.push(p);
    }
    let mut vals: Vec<f64> = simplex.iter().map(|p| f(p)).collect();
    for it in 0..max_iter {
        let mut idx: Vec<usize> = (0..=n).collect();
        idx.sort_by(|&a, &b| {
            vals[a]
                .partial_cmp(&vals[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        simplex = idx.iter().map(|&i| simplex[i].clone()).collect();
        vals = idx.iter().map(|&i| vals[i]).collect();
        if (vals[n] - vals[0]).abs() < tol * (1.0 + vals[0].abs()) {
            return OptimResult {
                x: simplex[0].clone(),
                f: vals[0],
                iterations: it,
                converged: true,
            };
        }
        let centroid: Vec<f64> = (0..n)
            .map(|j| simplex[..n].iter().map(|p| p[j]).sum::<f64>() / n as f64)
            .collect();
        let point = |coef: f64| -> Vec<f64> {
            centroid
                .iter()
                .zip(&simplex[n])
                .map(|(c, w)| c + coef * (w - c))
                .collect()
        };
        let xr = point(-1.0);
        let fr = f(&xr);
        if fr < vals[0] {
            let xe = point(-2.0);
            let fe = f(&xe);
            if fe < fr {
                simplex[n] = xe;
                vals[n] = fe;
            } else {
                simplex[n] = xr;
                vals[n] = fr;
            }
        } else if fr < vals[n - 1] {
            simplex[n] = xr;
            vals[n] = fr;
        } else {
            let xc = if fr < vals[n] {
                point(-0.5)
            } else {
                point(0.5)
            };
            let fc = f(&xc);
            if fc < vals[n].min(fr) {
                simplex[n] = xc;
                vals[n] = fc;
            } else {
                for i in 1..=n {
                    simplex[i] = simplex[0]
                        .iter()
                        .zip(&simplex[i])
                        .map(|(b, p)| b + 0.5 * (p - b))
                        .collect();
                    vals[i] = f(&simplex[i]);
                }
            }
        }
    }
    let best = (0..=n)
        .min_by(|&a, &b| {
            vals[a]
                .partial_cmp(&vals[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);
    OptimResult {
        x: simplex[best].clone(),
        f: vals[best],
        iterations: max_iter,
        converged: false,
    }
}

/// Projected gradient descent with box constraints `lower <= x <= upper`.
pub fn projected_gradient<F: Fn(&[f64]) -> (f64, Vec<f64>)>(
    f: F,
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    lr: f64,
    tol: f64,
    max_iter: usize,
) -> OptimResult {
    let project = |x: &mut [f64]| {
        for (i, v) in x.iter_mut().enumerate() {
            *v = v.clamp(lower[i], upper[i]);
        }
    };
    let mut x = x0.to_vec();
    project(&mut x);
    let mut fx = f(&x).0;
    for it in 0..max_iter {
        let (_, g) = f(&x);
        let mut xn: Vec<f64> = x.iter().zip(&g).map(|(a, b)| a - lr * b).collect();
        project(&mut xn);
        let fxn = f(&xn).0;
        let moved = x
            .iter()
            .zip(&xn)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        x = xn;
        fx = fxn;
        if moved < tol {
            return OptimResult {
                x,
                f: fx,
                iterations: it,
                converged: true,
            };
        }
    }
    OptimResult {
        x,
        f: fx,
        iterations: max_iter,
        converged: false,
    }
}

/// Soft-thresholding operator (proximal operator of the L1 norm).
pub fn soft_threshold(v: f64, t: f64) -> f64 {
    if v > t {
        v - t
    } else if v < -t {
        v + t
    } else {
        0.0
    }
}

/// ISTA: minimise smooth(x) + l1 * ||x||₁ with step size `lr`.
pub fn ista<F: Fn(&[f64]) -> (f64, Vec<f64>)>(
    smooth: F,
    x0: &[f64],
    l1: f64,
    lr: f64,
    tol: f64,
    max_iter: usize,
) -> OptimResult {
    let mut x = x0.to_vec();
    for it in 0..max_iter {
        let (_, g) = smooth(&x);
        let xn: Vec<f64> = x
            .iter()
            .zip(&g)
            .map(|(a, b)| soft_threshold(a - lr * b, lr * l1))
            .collect();
        let moved = x
            .iter()
            .zip(&xn)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        x = xn;
        if moved < tol {
            let f = smooth(&x).0 + l1 * x.iter().map(|v| v.abs()).sum::<f64>();
            return OptimResult {
                x,
                f,
                iterations: it,
                converged: true,
            };
        }
    }
    let f = smooth(&x).0 + l1 * x.iter().map(|v| v.abs()).sum::<f64>();
    OptimResult {
        x,
        f,
        iterations: max_iter,
        converged: false,
    }
}

/// Golden-section search for a 1-D minimum on [a, b].
pub fn golden_section<F: Fn(f64) -> f64>(f: F, mut a: f64, mut b: f64, tol: f64) -> f64 {
    let gr = (5f64.sqrt() - 1.0) / 2.0;
    let mut c = b - gr * (b - a);
    let mut d = a + gr * (b - a);
    let (mut fc, mut fd) = (f(c), f(d));
    while (b - a).abs() > tol {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = f(d);
        }
    }
    0.5 * (a + b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rosen(x: &[f64]) -> (f64, Vec<f64>) {
        let (a, b) = (x[0], x[1]);
        let f = (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2);
        let g = vec![
            -2.0 * (1.0 - a) - 400.0 * a * (b - a * a),
            200.0 * (b - a * a),
        ];
        (f, g)
    }

    #[test]
    fn optimizers_find_minimum() {
        let r = lbfgs(rosen, &[-1.2, 1.0], 10, 1e-8, 500);
        assert!(
            (r.x[0] - 1.0).abs() < 1e-4 && (r.x[1] - 1.0).abs() < 1e-4,
            "{:?}",
            r
        );
        let q = |x: &[f64]| {
            (
                (x[0] - 3.0).powi(2) + (x[1] + 1.0).powi(2),
                vec![2.0 * (x[0] - 3.0), 2.0 * (x[1] + 1.0)],
            )
        };
        let g = gradient_descent(q, &[0.0, 0.0], 1e-8, 1000);
        assert!((g.x[0] - 3.0).abs() < 1e-6);
        let nm = nelder_mead(|x| rosen(x).0, &[-1.2, 1.0], 0.5, 1e-14, 5000);
        assert!((nm.x[0] - 1.0).abs() < 1e-3, "{:?}", nm);
        let n = newton_method(
            q,
            |_| dsml_core::Matrix::from_rows(vec![vec![2.0, 0.0], vec![0.0, 2.0]]).unwrap(),
            &[10.0, 10.0],
            1e-10,
            20,
        )
        .unwrap();
        assert!((n.x[1] + 1.0).abs() < 1e-8);
        let p = projected_gradient(q, &[0.0, 0.0], &[0.0, 0.0], &[2.0, 2.0], 0.1, 1e-10, 1000);
        assert!((p.x[0] - 2.0).abs() < 1e-9 && p.x[1].abs() < 1e-9);
        let s = ista(
            |x| ((x[0] - 1.0).powi(2), vec![2.0 * (x[0] - 1.0)]),
            &[0.0],
            4.0,
            0.1,
            1e-12,
            1000,
        );
        assert!(s.x[0].abs() < 1e-12, "L1 should zero the coefficient");
        assert!((golden_section(|x| (x - 2.0).powi(2), 0.0, 5.0, 1e-9) - 2.0).abs() < 1e-6);
    }
}
