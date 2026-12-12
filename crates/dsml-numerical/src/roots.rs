//! Root finding.

use dsml_core::{DsmlError, Result};

/// Bisection on a sign-changing bracket.
pub fn bisection<F: Fn(f64) -> f64>(
    f: F,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64> {
    let (mut fa, fb) = (f(a), f(b));
    if fa * fb > 0.0 {
        return Err(DsmlError::numerical(
            "bisection: f(a) and f(b) must have opposite signs",
        ));
    }
    for _ in 0..max_iter {
        let m = 0.5 * (a + b);
        let fm = f(m);
        if fm == 0.0 || (b - a) / 2.0 < tol {
            return Ok(m);
        }
        if fa * fm < 0.0 {
            b = m;
        } else {
            a = m;
            fa = fm;
        }
    }
    Ok(0.5 * (a + b))
}

/// Newton–Raphson with derivative.
pub fn newton<F: Fn(f64) -> f64, D: Fn(f64) -> f64>(
    f: F,
    df: D,
    mut x: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64> {
    for _ in 0..max_iter {
        let d = df(x);
        if d == 0.0 {
            return Err(DsmlError::numerical("newton: zero derivative"));
        }
        let step = f(x) / d;
        x -= step;
        if step.abs() < tol {
            return Ok(x);
        }
    }
    Err(DsmlError::Convergence(format!(
        "newton did not converge in {max_iter} iterations"
    )))
}

/// Secant method.
pub fn secant<F: Fn(f64) -> f64>(
    f: F,
    mut x0: f64,
    mut x1: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64> {
    for _ in 0..max_iter {
        let (f0, f1) = (f(x0), f(x1));
        if f1 == f0 {
            return Ok(x1);
        }
        let x2 = x1 - f1 * (x1 - x0) / (f1 - f0);
        if (x2 - x1).abs() < tol {
            return Ok(x2);
        }
        x0 = x1;
        x1 = x2;
    }
    Err(DsmlError::Convergence("secant did not converge".into()))
}

/// Brent's method (robust bracketing root finder).
pub fn brent<F: Fn(f64) -> f64>(
    f: F,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<f64> {
    let (mut fa, mut fb) = (f(a), f(b));
    if fa * fb > 0.0 {
        return Err(DsmlError::numerical("brent: root not bracketed"));
    }
    if fa.abs() < fb.abs() {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }
    let (mut c, mut fc, mut mflag, mut d) = (a, fa, true, 0.0);
    for _ in 0..max_iter {
        if fb == 0.0 || (b - a).abs() < tol {
            return Ok(b);
        }
        let mut s = if fa != fc && fb != fc {
            a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
        } else {
            b - fb * (b - a) / (fb - fa)
        };
        let cond = !((s > (3.0 * a + b) / 4.0 && s < b) || (s < (3.0 * a + b) / 4.0 && s > b))
            || (mflag && (s - b).abs() >= (b - c).abs() / 2.0)
            || (!mflag && (s - b).abs() >= (c - d).abs() / 2.0)
            || (mflag && (b - c).abs() < tol)
            || (!mflag && (c - d).abs() < tol);
        if cond {
            s = 0.5 * (a + b);
            mflag = true;
        } else {
            mflag = false;
        }
        let fs = f(s);
        d = c;
        c = b;
        fc = fb;
        if fa * fs < 0.0 {
            b = s;
            fb = fs;
        } else {
            a = s;
            fa = fs;
        }
        if fa.abs() < fb.abs() {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut fa, &mut fb);
        }
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn find_sqrt2() {
        let f = |x: f64| x * x - 2.0;
        let r = std::f64::consts::SQRT_2;
        assert!((bisection(f, 0.0, 2.0, 1e-12, 200).unwrap() - r).abs() < 1e-10);
        assert!((newton(f, |x| 2.0 * x, 1.0, 1e-14, 50).unwrap() - r).abs() < 1e-12);
        assert!((secant(f, 1.0, 2.0, 1e-14, 50).unwrap() - r).abs() < 1e-12);
        assert!((brent(f, 0.0, 2.0, 1e-14, 100).unwrap() - r).abs() < 1e-10);
    }
}
