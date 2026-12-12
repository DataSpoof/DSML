//! Numerical integration.

use dsml_core::Rng;

/// Trapezoidal rule over samples `y` at points `x`.
pub fn trapezoid(y: &[f64], x: &[f64]) -> f64 {
    y.windows(2)
        .zip(x.windows(2))
        .map(|(yy, xx)| 0.5 * (yy[0] + yy[1]) * (xx[1] - xx[0]))
        .sum()
}

/// Composite Simpson's rule of `f` on [a, b] with `n` (even) intervals.
pub fn simpson<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, n: usize) -> f64 {
    let n = if n % 2 == 1 { n + 1 } else { n.max(2) };
    let h = (b - a) / n as f64;
    let mut s = f(a) + f(b);
    for i in 1..n {
        let x = a + i as f64 * h;
        s += if i % 2 == 1 { 4.0 } else { 2.0 } * f(x);
    }
    s * h / 3.0
}

/// Adaptive Simpson quadrature to absolute tolerance `tol`.
pub fn adaptive_simpson<F: Fn(f64) -> f64>(f: &F, a: f64, b: f64, tol: f64) -> f64 {
    fn rec<F: Fn(f64) -> f64>(
        f: &F,
        a: f64,
        b: f64,
        fa: f64,
        fm: f64,
        fb: f64,
        whole: f64,
        tol: f64,
        depth: u32,
    ) -> f64 {
        let m = 0.5 * (a + b);
        let (lm, rm) = (0.5 * (a + m), 0.5 * (m + b));
        let (flm, frm) = (f(lm), f(rm));
        let left = (m - a) / 6.0 * (fa + 4.0 * flm + fm);
        let right = (b - m) / 6.0 * (fm + 4.0 * frm + fb);
        if depth == 0 || (left + right - whole).abs() <= 15.0 * tol {
            return left + right + (left + right - whole) / 15.0;
        }
        rec(f, a, m, fa, flm, fm, left, tol / 2.0, depth - 1)
            + rec(f, m, b, fm, frm, fb, right, tol / 2.0, depth - 1)
    }
    let (fa, fb, fm) = (f(a), f(b), f(0.5 * (a + b)));
    let whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb);
    rec(f, a, b, fa, fm, fb, whole, tol, 50)
}

/// 5-point Gauss–Legendre quadrature on [a, b].
pub fn gauss_legendre<F: Fn(f64) -> f64>(f: F, a: f64, b: f64) -> f64 {
    const X: [f64; 5] = [
        0.0,
        -0.538_469_310_105_683_1,
        0.538_469_310_105_683_1,
        -0.906_179_845_938_664,
        0.906_179_845_938_664,
    ];
    const W: [f64; 5] = [
        0.568_888_888_888_888_9,
        0.478_628_670_499_366_5,
        0.478_628_670_499_366_5,
        0.236_926_885_056_189_1,
        0.236_926_885_056_189_1,
    ];
    let (c, d) = (0.5 * (b - a), 0.5 * (b + a));
    c * X
        .iter()
        .zip(W.iter())
        .map(|(x, w)| w * f(c * x + d))
        .sum::<f64>()
}

/// Monte Carlo integration over a box. Returns (estimate, standard error).
pub fn monte_carlo<F: Fn(&[f64]) -> f64>(
    f: F,
    lower: &[f64],
    upper: &[f64],
    samples: usize,
    rng: &mut Rng,
) -> (f64, f64) {
    let vol: f64 = lower.iter().zip(upper).map(|(l, u)| u - l).product();
    let mut sum = 0.0;
    let mut sum2 = 0.0;
    let mut p = vec![0.0; lower.len()];
    for _ in 0..samples {
        for (i, v) in p.iter_mut().enumerate() {
            *v = rng.uniform(lower[i], upper[i]);
        }
        let y = f(&p);
        sum += y;
        sum2 += y * y;
    }
    let n = samples as f64;
    let m = sum / n;
    let var = (sum2 / n - m * m).max(0.0);
    (vol * m, vol * (var / n).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn integrals() {
        assert!((simpson(|x| x * x, 0.0, 3.0, 10) - 9.0).abs() < 1e-10);
        assert!(
            (adaptive_simpson(&|x: f64| x.sin(), 0.0, std::f64::consts::PI, 1e-10) - 2.0).abs()
                < 1e-8
        );
        assert!((gauss_legendre(|x| x.powi(4), -1.0, 1.0) - 0.4).abs() < 1e-12);
        let xs: Vec<f64> = (0..=100).map(|i| i as f64 / 100.0).collect();
        let ys: Vec<f64> = xs.iter().map(|x| 2.0 * x).collect();
        assert!((trapezoid(&ys, &xs) - 1.0).abs() < 1e-12);
        let mut r = Rng::new(3);
        let (est, _) = monte_carlo(
            |p| {
                if p[0] * p[0] + p[1] * p[1] <= 1.0 {
                    1.0
                } else {
                    0.0
                }
            },
            &[-1.0, -1.0],
            &[1.0, 1.0],
            200_000,
            &mut r,
        );
        assert!((est - std::f64::consts::PI).abs() < 0.03);
    }
}
