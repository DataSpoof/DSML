//! ARIMA(p, d, q) fitted by conditional sum of squares (CSS).

use crate::stats::diff;
use dsml_core::{DsmlError, Result};
use dsml_numerical::optimize::nelder_mead;

#[derive(Clone, Debug, dsml_derive::State)]
pub struct Arima {
    pub p: usize,
    pub d: usize,
    pub q: usize,
    pub constant: f64,
    pub ar: Vec<f64>,
    pub ma: Vec<f64>,
    pub sigma2: f64,
    history: Vec<f64>,
    resid: Vec<f64>,
}

fn css(z: &[f64], p: usize, q: usize, params: &[f64]) -> (f64, Vec<f64>) {
    let c = params[0];
    let (ar, ma) = (&params[1..1 + p], &params[1 + p..]);
    let mut e = vec![0.0; z.len()];
    let mut sse = 0.0;
    for t in p..z.len() {
        let mut pred = c;
        for i in 0..p {
            pred += ar[i] * z[t - 1 - i];
        }
        for j in 0..q {
            if t > j {
                pred += ma[j] * e[t - 1 - j];
            }
        }
        e[t] = z[t] - pred;
        sse += e[t] * e[t];
    }
    // penalise non-invertible / explosive regions
    let pen: f64 = ar
        .iter()
        .chain(ma)
        .map(|v| {
            if v.abs() > 0.999 {
                1e6 * (v.abs() - 0.999)
            } else {
                0.0
            }
        })
        .sum();
    (sse + pen, e)
}

impl Arima {
    pub fn fit(y: &[f64], p: usize, d: usize, q: usize) -> Result<Self> {
        let z = diff(y, d);
        if z.len() < p + q + 10 {
            return Err(DsmlError::invalid("series too short for this ARIMA order"));
        }
        let m = z.iter().sum::<f64>() / z.len() as f64;
        let mut x0 = vec![m];
        x0.extend(vec![0.1; p]);
        x0.extend(vec![0.1; q]);
        let r = nelder_mead(|v| css(&z, p, q, v).0, &x0, 0.2, 1e-12, 5000);
        let (sse, resid) = css(&z, p, q, &r.x);
        Ok(Arima {
            p,
            d,
            q,
            constant: r.x[0],
            ar: r.x[1..1 + p].to_vec(),
            ma: r.x[1 + p..].to_vec(),
            sigma2: sse / (z.len() - p) as f64,
            history: y.to_vec(),
            resid,
        })
    }
    /// h-step forecasts on the original scale.
    pub fn forecast(&self, h: usize) -> Vec<f64> {
        let mut z = diff(&self.history, self.d);
        let mut e = self.resid.clone();
        for _ in 0..h {
            let t = z.len();
            let mut pred = self.constant;
            for i in 0..self.p {
                pred += self.ar[i] * z[t - 1 - i];
            }
            for j in 0..self.q {
                pred += self.ma[j] * e[t - 1 - j];
            }
            z.push(pred);
            e.push(0.0);
        }
        // integrate back d times
        let mut fc: Vec<f64> = z[z.len() - h..].to_vec();
        for level in (0..self.d).rev() {
            let base = diff(&self.history, level);
            let mut last = *base.last().expect("non-empty");
            for v in fc.iter_mut() {
                last += *v;
                *v = last;
            }
        }
        fc
    }
    /// Akaike information criterion (Gaussian CSS likelihood).
    pub fn aic(&self) -> f64 {
        let n = (self.history.len() - self.d - self.p) as f64;
        n * self.sigma2.ln() + 2.0 * (self.p + self.q + 1) as f64
    }
}

/// Grid search over (p, q) ≤ max, choosing the lowest AIC.
pub fn auto_arima(y: &[f64], d: usize, max_p: usize, max_q: usize) -> Result<Arima> {
    let mut best: Option<Arima> = None;
    for p in 0..=max_p {
        for q in 0..=max_q {
            if let Ok(m) = Arima::fit(y, p, d, q) {
                if best.as_ref().map(|b| m.aic() < b.aic()).unwrap_or(true) {
                    best = Some(m);
                }
            }
        }
    }
    best.ok_or_else(|| DsmlError::invalid("no ARIMA model could be fitted"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;
    #[test]
    fn recovers_arma_and_forecasts_trend() {
        let mut rng = Rng::new(3);
        let mut y = vec![0.0, 0.0];
        let mut e_prev = 0.0;
        for _ in 0..1500 {
            let e = rng.normal();
            let v = 0.6 * y[y.len() - 1] + e + 0.3 * e_prev;
            e_prev = e;
            y.push(v);
        }
        let m = Arima::fit(&y, 1, 0, 1).unwrap();
        assert!(
            (m.ar[0] - 0.6).abs() < 0.08 && (m.ma[0] - 0.3).abs() < 0.1,
            "{:?} {:?}",
            m.ar,
            m.ma
        );
        let trend: Vec<f64> = (0..100)
            .map(|t| 2.0 * t as f64 + rng.normal() * 0.1)
            .collect();
        let m2 = Arima::fit(&trend, 0, 1, 0).unwrap();
        let f = m2.forecast(3);
        assert!((f[2] - 204.0).abs() < 1.0, "{f:?}");
        assert!(auto_arima(&y[..400], 0, 2, 1).is_ok());
    }
}
