from nblib import md, py, rs, main

SERIES = r'''
// monthly-style series: trend + yearly seasonality (period 12) + noise
let mut rng = dsml::core::Rng::new(0);
let y: Vec<f64> = (0..144).map(|t| { let t = t as f64;
    100.0 + 0.8 * t + 12.0 * (2.0 * std::f64::consts::PI * t / 12.0).sin() + 3.0 * rng.normal() }).collect();
'''

cells = [
    md("## 1. Decomposition, autocorrelation and stationarity"),
    rs(SERIES + r'''
use dsml::timeseries::{decompose::seasonal_decompose, stats::{acf, adf, diff}};

let dec = seasonal_decompose(&y, 12)?;
println!("seasonal pattern (one period): {:?}", dec.seasonal[..12].iter().map(|v| v.round()).collect::<Vec<_>>());
let raw = adf(&y, 4)?;
let d1 = adf(&diff(&y, 1), 4)?;
println!("ADF on the raw series:         stat {:>7.2}, stationary = {}", raw.statistic, raw.is_stationary());
println!("ADF on the differenced series: stat {:>7.2}, stationary = {}", d1.statistic, d1.is_stationary());
nb::emit("y", &y);
nb::emit("trend", &dec.trend);
nb::emit("seasonal", &dec.seasonal);
nb::emit("acf", &acf(&diff(&y, 1), 30));
'''),
    py(r'''
fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
ax[0].plot(rs["y"], label="series"); ax[0].plot(rs["trend"], label="trend"); ax[0].legend(); ax[0].set_title("series and trend")
ax[1].plot(rs["seasonal"][:36]); ax[1].set_title("seasonal component")
ax[2].stem(rs["acf"]); ax[2].set_title("ACF of the differenced series (peak at lag 12)")
plt.tight_layout(); plt.show()
'''),
    md("""## 2. Forecasting: ARIMA, Holt-Winters and a lag-feature regressor
The last 24 points are held out; models are compared with sMAPE and MASE."""),
    rs(SERIES + r'''
use dsml::timeseries::{arima::auto_arima, smoothing::HoltWinters, forecast::LagForecaster, metrics::{smape, mase}};
use dsml::learn::ensemble::GradientBoostingRegressor;

let (train, test) = y.split_at(120);
let h = test.len();
let ar = auto_arima(train, 1, 3, 2)?;
let f_arima = ar.forecast(h);
let hw = HoltWinters::fit(train, 12)?;
let f_hw = hw.forecast(h, train.len());
let mut lf = LagForecaster::new(Box::new(GradientBoostingRegressor::default()), 12, 3);
lf.fit(&dsml::timeseries::stats::diff(train, 1))?;
// the regressor forecasts differences; add them back up
let mut last = *train.last().unwrap();
let f_gb: Vec<f64> = lf.forecast(h)?.into_iter().map(|d| { last += d; last }).collect();
let naive = vec![*train.last().unwrap(); h];
println!("auto-ARIMA chose order p={}, q={} (AIC {:.1})", ar.p, ar.q, ar.aic());
for (name, f) in [("naive (last value)", &naive), ("ARIMA", &f_arima), ("Holt-Winters", &f_hw), ("gradient boosting on lags", &f_gb)] {
    println!("{name:<28} sMAPE {:>5.2}%   MASE {:.2}", smape(test, f), mase(train, test, f, 12));
}
nb::emit("y", &y);
nb::emit("f_arima", &f_arima);
nb::emit("f_hw", &f_hw);
nb::emit("f_gb", &f_gb);
'''),
    py(r'''
t = np.arange(144)
plt.figure(figsize=(9, 3.5)); plt.plot(t, rs["y"], "k", lw=1, label="actual")
for k, lab in [("f_arima", "ARIMA"), ("f_hw", "Holt-Winters"), ("f_gb", "gradient boosting")]:
    plt.plot(t[120:], rs[k], label=lab)
plt.axvline(120, ls="--", c="gray"); plt.legend(); plt.title("24-step forecasts"); plt.show()
'''),
    md("""## 3. Backtesting and anomaly detection
`backtest` re-fits a forecaster on an expanding window and scores each fold. Rolling z-scores find
spikes; CUSUM detects a shift in the mean."""),
    rs(SERIES + r'''
use dsml::timeseries::{metrics::backtest, smoothing::HoltWinters, anomaly::{rolling_zscore_anomalies, cusum}};

let scores = backtest(&y, 96, 12, 4, |hist, h| HoltWinters::fit(hist, 12).map(|m| m.forecast(h, hist.len())).unwrap_or(vec![0.0; h]));
println!("Holt-Winters backtest, sMAPE per fold: {:?}", scores.iter().map(|s| (s * 100.0).round() / 100.0).collect::<Vec<_>>());

let mut z = y.clone();
z[40] += 40.0; z[90] -= 35.0;
// z-scores of the differenced series: a one-point spike shows up as a jump in and a jump out
println!("injected spikes at 40 and 90, rolling z-score flags: {:?}", rolling_zscore_anomalies(&dsml::timeseries::stats::diff(&z, 1), 24, 4.0).iter().map(|i| i + 1).collect::<Vec<_>>());
let mut rng = dsml::core::Rng::new(1);
let shift: Vec<f64> = (0..200).map(|t| if t < 120 { 0.0 } else { 1.5 } + rng.normal()).collect();
println!("mean shift at t=120, CUSUM alarms from t = {:?}", cusum(&shift, 0.0, 0.5, 5.0).first());
'''),
]

main("11_time_series", "Time series",
     """`dsml::timeseries`: decomposition, ACF/PACF and the ADF test, ARIMA with automatic order
selection, Holt-Winters, forecasting with any regressor on lag features, backtesting, forecast
metrics and anomaly detection.""", cells)
