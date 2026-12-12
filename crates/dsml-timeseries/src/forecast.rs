//! Machine-learning forecasting with lag and rolling-window features.

use dsml_core::{DsmlError, Estimator, Matrix, Result};

/// Supervised matrix from a series: row t = [y_{t-1}, …, y_{t-lags}, rolling mean, rolling std], target y_t.
pub fn lag_features(y: &[f64], lags: usize, window: usize) -> (Matrix, Vec<f64>) {
    let start = lags.max(window);
    let rows = y.len().saturating_sub(start);
    let x = Matrix::from_fn(rows, lags + 2, |r, c| {
        let t = r + start;
        if c < lags {
            y[t - 1 - c]
        } else {
            let w = &y[t - window..t];
            let m = w.iter().sum::<f64>() / window as f64;
            if c == lags {
                m
            } else {
                (w.iter().map(|v| (v - m).powi(2)).sum::<f64>() / window as f64).sqrt()
            }
        }
    });
    (x, y[start..].to_vec())
}

/// Recursive multi-step forecaster wrapping any regressor.
#[derive(Clone, dsml_derive::State)]
pub struct LagForecaster {
    pub model: Box<dyn Estimator>,
    pub lags: usize,
    pub window: usize,
    history: Vec<f64>,
}
impl LagForecaster {
    pub fn new(model: Box<dyn Estimator>, lags: usize, window: usize) -> Self {
        LagForecaster {
            model,
            lags,
            window: window.max(1),
            history: vec![],
        }
    }
    pub fn fit(&mut self, y: &[f64]) -> Result<()> {
        if y.len() < self.lags.max(self.window) + 5 {
            return Err(DsmlError::invalid("series too short for the chosen lags"));
        }
        let (x, t) = lag_features(y, self.lags, self.window);
        self.model.fit(&x, &t)?;
        self.history = y.to_vec();
        Ok(())
    }
    pub fn forecast(&self, h: usize) -> Result<Vec<f64>> {
        let mut hist = self.history.clone();
        let mut out = vec![];
        for _ in 0..h {
            let mut ext = hist.clone();
            ext.push(0.0);
            let (x, _) = lag_features(
                &ext[ext.len() - self.lags.max(self.window) - 1..],
                self.lags,
                self.window,
            );
            let p = self.model.predict(&x.select_rows(&[x.nrows() - 1]))?[0];
            hist.push(p);
            out.push(p);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Matrix as M;
    #[derive(Clone)]
    struct Ols(Vec<f64>);
    impl Estimator for Ols {
        fn name(&self) -> &'static str {
            "Ols"
        }
        fn fit(&mut self, x: &M, y: &[f64]) -> Result<()> {
            let xb = M::from_fn(x.nrows(), x.ncols() + 1, |r, c| {
                if c == 0 {
                    1.0
                } else {
                    x.get(r, c - 1)
                }
            });
            self.0 = dsml_numerical::linalg::lstsq(&xb, y)?;
            Ok(())
        }
        fn predict(&self, x: &M) -> Result<Vec<f64>> {
            Ok((0..x.nrows())
                .map(|r| {
                    self.0[0]
                        + (0..x.ncols())
                            .map(|c| x.get(r, c) * self.0[c + 1])
                            .sum::<f64>()
                })
                .collect())
        }
        fn box_clone(&self) -> Box<dyn Estimator> {
            Box::new(self.clone())
        }
    }
    #[test]
    fn forecasts_periodic_series() {
        let y: Vec<f64> = (0..120)
            .map(|t| (t as f64 * 0.5).sin() * 3.0 + 10.0)
            .collect();
        let mut f = LagForecaster::new(Box::new(Ols(vec![])), 4, 3);
        f.fit(&y).unwrap();
        let fc = f.forecast(5).unwrap();
        for (k, v) in fc.iter().enumerate() {
            let truth = ((120 + k) as f64 * 0.5).sin() * 3.0 + 10.0;
            assert!((v - truth).abs() < 0.05, "{v} vs {truth}");
        }
    }
}
