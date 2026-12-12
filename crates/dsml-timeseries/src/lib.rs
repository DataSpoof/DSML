//! # dsml-timeseries
//!
//! * [`stats`] — differencing, ACF, PACF (Durbin–Levinson), augmented Dickey–Fuller test
//! * [`smoothing`] — SMA, EMA, Holt's linear trend, additive Holt–Winters (fitted by optimisation)
//! * [`arima`] — ARIMA(p, d, q) by conditional sum of squares, forecasting
//! * [`decompose`] — classical additive seasonal decomposition
//! * [`forecast`] — lag/rolling features and recursive multi-step forecasting with any `Estimator`
//! * [`anomaly`] — rolling z-score anomalies and CUSUM change points
//! * [`metrics`] — MASE, sMAPE and rolling-origin backtesting

pub mod anomaly;
pub mod arima;
pub mod decompose;
pub mod forecast;
pub mod metrics;
pub mod smoothing;
pub mod stats;
