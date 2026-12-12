//! Moving averages and exponential smoothing.

use dsml_core::{DsmlError, Result};
use dsml_numerical::optimize::nelder_mead;

pub fn sma(x: &[f64], w: usize) -> Vec<f64> {
    x.windows(w.max(1))
        .map(|v| v.iter().sum::<f64>() / v.len() as f64)
        .collect()
}

pub fn ema(x: &[f64], alpha: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    let mut s = x.first().copied().unwrap_or(0.0);
    for &v in x {
        s = alpha * v + (1.0 - alpha) * s;
        out.push(s);
    }
    out
}

/// Additive Holt–Winters (trend + optional seasonality); parameters fitted by SSE minimisation.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct HoltWinters {
    pub season: usize,
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
    level: f64,
    trend: f64,
    seasonal: Vec<f64>,
    pub sse: f64,
}

fn run(x: &[f64], m: usize, a: f64, b: f64, g: f64) -> (f64, f64, f64, Vec<f64>) {
    let seasonal_on = m > 1;
    let (mut level, mut trend, mut s) = if seasonal_on {
        let l0 = x[..m].iter().sum::<f64>() / m as f64;
        let l1 = x[m..2 * m].iter().sum::<f64>() / m as f64;
        (
            l0,
            (l1 - l0) / m as f64,
            x[..m].iter().map(|v| v - l0).collect::<Vec<_>>(),
        )
    } else {
        (x[0], x[1] - x[0], vec![0.0])
    };
    let start = if seasonal_on { m } else { 1 };
    let mut sse = 0.0;
    for t in start..x.len() {
        let si = if seasonal_on { s[t % m] } else { 0.0 };
        let pred = level + trend + si;
        sse += (x[t] - pred).powi(2);
        let prev = level;
        level = a * (x[t] - si) + (1.0 - a) * (level + trend);
        trend = b * (level - prev) + (1.0 - b) * trend;
        if seasonal_on {
            s[t % m] = g * (x[t] - level) + (1.0 - g) * si;
        }
    }
    (sse, level, trend, s)
}

impl HoltWinters {
    /// `season = 0/1` → Holt's linear trend only.
    pub fn fit(x: &[f64], season: usize) -> Result<Self> {
        if x.len() < 2 * season.max(2) + 1 {
            return Err(DsmlError::invalid("series too short for Holt-Winters"));
        }
        let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
        let obj = |p: &[f64]| run(x, season, sig(p[0]), sig(p[1]), sig(p[2])).0;
        let r = nelder_mead(obj, &[0.0, -2.0, -1.0], 1.0, 1e-10, 2000);
        let (a, b, g) = (sig(r.x[0]), sig(r.x[1]), sig(r.x[2]));
        let (sse, level, trend, seasonal) = run(x, season, a, b, g);
        Ok(HoltWinters {
            season,
            alpha: a,
            beta: b,
            gamma: g,
            level,
            trend,
            seasonal,
            sse,
        })
    }
    pub fn forecast(&self, h: usize, n_obs: usize) -> Vec<f64> {
        (1..=h)
            .map(|k| {
                self.level
                    + k as f64 * self.trend
                    + if self.season > 1 {
                        self.seasonal[(n_obs + k - 1) % self.season]
                    } else {
                        0.0
                    }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn holt_winters_seasonal() {
        let x: Vec<f64> = (0..96)
            .map(|t| {
                10.0 + 0.5 * t as f64 + 5.0 * (2.0 * std::f64::consts::PI * t as f64 / 12.0).sin()
            })
            .collect();
        let hw = HoltWinters::fit(&x, 12).unwrap();
        let f = hw.forecast(12, 96);
        let truth: Vec<f64> = (96..108)
            .map(|t| {
                10.0 + 0.5 * t as f64 + 5.0 * (2.0 * std::f64::consts::PI * t as f64 / 12.0).sin()
            })
            .collect();
        let mae = f
            .iter()
            .zip(&truth)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / 12.0;
        assert!(mae < 0.5, "{mae}");
        assert_eq!(sma(&[1.0, 2.0, 3.0, 4.0], 2), vec![1.5, 2.5, 3.5]);
        assert!(ema(&[0.0, 10.0], 0.5)[1] == 5.0);
    }
}
