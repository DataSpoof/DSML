//! Numerical differentiation and forward-mode automatic differentiation (dual numbers).

use std::ops::{Add, Div, Mul, Neg, Sub};

/// Central-difference derivative.
pub fn derivative<F: Fn(f64) -> f64>(f: F, x: f64) -> f64 {
    let h = 1e-6 * x.abs().max(1.0);
    (f(x + h) - f(x - h)) / (2.0 * h)
}

/// Central-difference gradient.
pub fn gradient<F: Fn(&[f64]) -> f64>(f: F, x: &[f64]) -> Vec<f64> {
    let mut p = x.to_vec();
    (0..x.len())
        .map(|i| {
            let h = 1e-6 * x[i].abs().max(1.0);
            p[i] = x[i] + h;
            let fp = f(&p);
            p[i] = x[i] - h;
            let fm = f(&p);
            p[i] = x[i];
            (fp - fm) / (2.0 * h)
        })
        .collect()
}

/// Finite-difference Hessian.
pub fn hessian<F: Fn(&[f64]) -> f64>(f: F, x: &[f64]) -> Vec<Vec<f64>> {
    let n = x.len();
    let mut h = vec![vec![0.0; n]; n];
    let mut p = x.to_vec();
    let e = 1e-4;
    for i in 0..n {
        for j in i..n {
            let mut eval = |di: f64, dj: f64| {
                p[i] += di;
                p[j] += dj;
                let v = f(&p);
                p[i] = x[i];
                p[j] = x[j];
                v
            };
            let v = (eval(e, e) - eval(e, -e) - eval(-e, e) + eval(-e, -e)) / (4.0 * e * e);
            h[i][j] = v;
            h[j][i] = v;
        }
    }
    h
}

/// Dual number `a + b·ε` (ε² = 0) for exact forward-mode derivatives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dual {
    pub re: f64,
    pub eps: f64,
}

impl Dual {
    pub fn constant(v: f64) -> Self {
        Dual { re: v, eps: 0.0 }
    }
    pub fn variable(v: f64) -> Self {
        Dual { re: v, eps: 1.0 }
    }
    pub fn exp(self) -> Self {
        let e = self.re.exp();
        Dual {
            re: e,
            eps: self.eps * e,
        }
    }
    pub fn ln(self) -> Self {
        Dual {
            re: self.re.ln(),
            eps: self.eps / self.re,
        }
    }
    pub fn sin(self) -> Self {
        Dual {
            re: self.re.sin(),
            eps: self.eps * self.re.cos(),
        }
    }
    pub fn cos(self) -> Self {
        Dual {
            re: self.re.cos(),
            eps: -self.eps * self.re.sin(),
        }
    }
    pub fn tanh(self) -> Self {
        let t = self.re.tanh();
        Dual {
            re: t,
            eps: self.eps * (1.0 - t * t),
        }
    }
    pub fn sqrt(self) -> Self {
        let s = self.re.sqrt();
        Dual {
            re: s,
            eps: self.eps / (2.0 * s),
        }
    }
    pub fn powi(self, n: i32) -> Self {
        Dual {
            re: self.re.powi(n),
            eps: self.eps * n as f64 * self.re.powi(n - 1),
        }
    }
    pub fn powf(self, p: f64) -> Self {
        Dual {
            re: self.re.powf(p),
            eps: self.eps * p * self.re.powf(p - 1.0),
        }
    }
    pub fn sigmoid(self) -> Self {
        let s = crate::special::sigmoid(self.re);
        Dual {
            re: s,
            eps: self.eps * s * (1.0 - s),
        }
    }
}

impl Add for Dual {
    type Output = Dual;
    fn add(self, o: Dual) -> Dual {
        Dual {
            re: self.re + o.re,
            eps: self.eps + o.eps,
        }
    }
}
impl Sub for Dual {
    type Output = Dual;
    fn sub(self, o: Dual) -> Dual {
        Dual {
            re: self.re - o.re,
            eps: self.eps - o.eps,
        }
    }
}
impl Mul for Dual {
    type Output = Dual;
    fn mul(self, o: Dual) -> Dual {
        Dual {
            re: self.re * o.re,
            eps: self.re * o.eps + self.eps * o.re,
        }
    }
}
impl Div for Dual {
    type Output = Dual;
    fn div(self, o: Dual) -> Dual {
        Dual {
            re: self.re / o.re,
            eps: (self.eps * o.re - self.re * o.eps) / (o.re * o.re),
        }
    }
}
impl Neg for Dual {
    type Output = Dual;
    fn neg(self) -> Dual {
        Dual {
            re: -self.re,
            eps: -self.eps,
        }
    }
}
impl Add<f64> for Dual {
    type Output = Dual;
    fn add(self, o: f64) -> Dual {
        Dual {
            re: self.re + o,
            eps: self.eps,
        }
    }
}
impl Mul<f64> for Dual {
    type Output = Dual;
    fn mul(self, o: f64) -> Dual {
        Dual {
            re: self.re * o,
            eps: self.eps * o,
        }
    }
}

/// Exact derivative of `f` at `x` by forward-mode AD.
pub fn forward_derivative<F: Fn(Dual) -> Dual>(f: F, x: f64) -> f64 {
    f(Dual::variable(x)).eps
}

/// Exact gradient by forward-mode AD (one pass per input dimension).
pub fn forward_gradient<F: Fn(&[Dual]) -> Dual>(f: F, x: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|i| {
            let args: Vec<Dual> = x
                .iter()
                .enumerate()
                .map(|(j, &v)| {
                    if i == j {
                        Dual::variable(v)
                    } else {
                        Dual::constant(v)
                    }
                })
                .collect();
            f(&args).eps
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn forward_mode_exact() {
        // d/dx [x^2 sin x] at 1 = 2 sin 1 + cos 1
        let d = forward_derivative(|x| x * x * x.sin(), 1.0);
        assert!((d - (2.0 * 1f64.sin() + 1f64.cos())).abs() < 1e-14);
        let g = forward_gradient(|v| v[0] * v[1] + v[1].exp(), &[2.0, 0.0]);
        assert_eq!(g, vec![0.0, 3.0]);
        assert!((derivative(|x| x.powi(3), 2.0) - 12.0).abs() < 1e-6);
        let h = hessian(|v| v[0] * v[0] * v[1], &[1.0, 2.0]);
        assert!((h[0][1] - 2.0).abs() < 1e-5);
    }
}
