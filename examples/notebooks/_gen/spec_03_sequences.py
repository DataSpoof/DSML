"""Time series, text, graphs, probabilistic models, statistics."""
from common import USES, book, fill, load, md, py, rs

TS, TX, GR, PR, ST = "11_time_series", "12_text", "19_graphs", "20_probabilistic", "23_statistics"


def col(ds, c, var="y"):
    return 'let %s = read_csv("../data/%s.csv", &CsvOptions::default())?.to_matrix(Some(&["%s"]))?.col(0);\n' % (var, ds, c)


ELNINO = '''let df = read_csv("../data/elnino.csv", &CsvOptions::default())?;
let table = df.to_matrix(Some(&["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]))?;
let y: Vec<f64> = table.rows_iter().flatten().cloned().collect(); // one long monthly series
'''
# ================================ 11 time series ================================
book(TS, "seasonal_decomposition", "Seasonal decomposition", "dsml::timeseries::decompose::seasonal_decompose", "Splits a series into a slow **trend**, a repeating **season** and whatever is **left over**.", "you want to understand a series before you model it.", "the seasonal pattern changes over time: this classic method assumes that it repeats exactly.", "co2",
     [md("## What is inside the CO2 curve?"), rs(USES + "use dsml::timeseries::decompose::seasonal_decompose;\n\n" + col("co2", "co2") + '''let d = seasonal_decompose(&y, 12)?;
let clean: Vec<f64> = d.trend.iter().cloned().filter(|v| v.is_finite()).collect();
println!("trend rises from {:.0} to {:.0} ppm", clean[0], clean[clean.len() - 1]);
let hi = (0..12).max_by(|&a, &b| d.seasonal[a].total_cmp(&d.seasonal[b])).unwrap();
println!("the season swings by {:.1} ppm within a year", d.seasonal[..12].iter().cloned().fold(f64::MIN, f64::max) - d.seasonal[..12].iter().cloned().fold(f64::MAX, f64::min));
println!("the yearly peak is {} months after March (the series starts in March)", hi);
let nums = |v: &[f64]| v.iter().map(|x| if x.is_finite() { *x } else { -999.0 }).collect::<Vec<_>>();
nb::emit("y", &y); nb::emit("trend", &nums(&d.trend)); nb::emit("seasonal", &d.seasonal); nb::emit("resid", &nums(&d.resid));'''), py('''
fig, ax = plt.subplots(4, 1, figsize=(10, 6), sharex=True)
for a, k in zip(ax, ["y", "trend", "seasonal", "resid"]):
    v = np.array(rs[k]); a.plot(np.where(v == -999, np.nan, v), lw=1); a.set_ylabel(k)
ax[-1].set_xlabel("months since March 1958"); plt.tight_layout(); plt.show()''')],
     ["The peak comes in spring, just before northern plants start growing. Zoom in on one year to see it.", "Is there still a pattern in `resid`? If so, the season is not perfectly constant."], [("period", "Steps per cycle: 12 for monthly data with a yearly season.")])
book(TS, "acf_pacf", "Autocorrelation (ACF and PACF)", "dsml::timeseries::stats::{acf, pacf}", "Measures how strongly a series resembles itself some steps earlier. ACF counts direct and indirect links; PACF removes the indirect ones.", "you look for cycles or choose the order of an ARIMA model.", "the series has a strong trend: remove it first, or everything looks correlated.", "sunspots",
     [md("## How long is the solar cycle?"), rs(USES + "use dsml::timeseries::stats::{acf, pacf};\n\n" + col("sunspots", "sunactivity") + '''let (a, p) = (acf(&y, 40), pacf(&y, 40));
let peak = (6..20).max_by(|&i, &j| a[i].total_cmp(&a[j])).unwrap();
println!("the series looks most like itself {peak} years earlier (correlation {:.2})", a[peak]);
println!("PACF is large at lags 1 and 2 ({:.2}, {:.2}): the last two years carry most of the information", p[1], p[2]);
nb::emit("acf", &a); nb::emit("pacf", &p); nb::emit("n", &y.len());'''), py('''
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True); b = 1.96 / np.sqrt(rs["n"])
for a, k in zip(ax, ["acf", "pacf"]): a.bar(range(len(rs[k])), rs[k], width=0.4); a.axhspan(-b, b, alpha=0.2); a.set_title(k.upper()); a.set_xlabel("years back")
plt.tight_layout(); plt.show()''')],
     ["Bars inside the shaded band could be chance. Which lags stand out?", "Plot the ACF of the CO2 series. Why does it decay so slowly?"], [("nlags", "How many steps back to look.")])
book(TS, "adf_stationarity_test", "Augmented Dickey–Fuller test", "dsml::timeseries::stats::adf", "Tests whether a series wanders like a random walk or keeps returning to a stable level (is *stationary*). Many models need the latter.", "before ARIMA, to decide how often to difference.", "the series is short, or has a sudden level shift: the test is easily fooled.", ["macrodata", "sunspots"],
     [md("## Which series are stationary?\n\nThe more negative the statistic, the stronger the evidence for stationarity."), rs(USES + "use dsml::timeseries::stats::{adf, diff};\n\n" + col("macrodata", "realgdp", "gdp") + col("sunspots", "sunactivity", "sun") + '''let growth: Vec<f64> = diff(&gdp.iter().map(|v| v.ln()).collect::<Vec<_>>(), 1).iter().map(|v| 100.0 * v).collect();
for (name, s) in [("real GDP", &gdp), ("GDP growth", &growth), ("sunspots", &sun)] {
    let r = adf(s, 4)?;
    println!("{name:<11} statistic {:>6.2}, 5% limit {:.2} -> {}", r.statistic, r.critical[1], if r.is_stationary() { "stationary" } else { "not stationary" });
}
nb::emit("gdp", &gdp); nb::emit("growth", &growth);'''), py('''
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2)); ax[0].plot(rs["gdp"]); ax[0].set_title("real GDP: keeps climbing"); ax[1].plot(rs["growth"]); ax[1].axhline(0, color="k", lw=0.8); ax[1].set_title("quarterly growth in %: returns to a level"); plt.tight_layout(); plt.show()''')],
     ["Test the CO2 series before and after differencing.", "Change the number of lags. Does the verdict for sunspots stay the same?"], [("lags", "Extra past steps to account for."), ("critical", "Limits at 1%, 5% and 10%.")])
FC = '''
let (train, test) = y.split_at(y.len() - @H@);
let mae = |p: &[f64]| p.iter().zip(test).map(|(a, b)| (a - b).abs()).sum::<f64>() / test.len() as f64;
'''
FPL = '''
y, f, b = rs["y"], rs["forecast"], rs["naive"]; n = len(y); h = len(f); s = max(0, n - @SHOW@)
plt.plot(range(s, n), y[s:], color="black", lw=1.2, label="actual"); plt.plot(range(n - h, n), f, color="#c44e52", lw=2, label="forecast"); plt.plot(range(n - h, n), b, "--", color="grey", label="simple guess"); plt.axvline(n - h, color="k", lw=0.6)
plt.legend(); plt.xlabel("time step"); plt.tight_layout(); plt.show()'''
book(TS, "arima", "ARIMA", "dsml::timeseries::arima::Arima", "Predicts the next value from the last few values (AR) and the last few surprises (MA), after differencing away a trend (I).", "you have one series without strong seasons and want a solid statistical forecast.", "the series is strongly seasonal, or driven by outside events.", "sunspots",
     [md("## Forecast the last 12 years"), rs(USES + "use dsml::timeseries::arima::Arima;\n\n" + col("sunspots", "sunactivity") + fill(FC, H=12) + '''let model = Arima::fit(train, 9, 0, 0)?;
let forecast = model.forecast(test.len());
let naive = vec![train.iter().sum::<f64>() / train.len() as f64; test.len()];
println!("weights of the last 9 years: {:?}", model.ar.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>());
println!("mean absolute error: ARIMA {:.1}, always predicting the average {:.1}", mae(&forecast), mae(&naive));
nb::emit("y", &y); nb::emit("forecast", &forecast); nb::emit("naive", &naive);'''), py(fill(FPL, SHOW=80))],
     ["Use p = 2. How quickly does the forecast go flat?", "Set d = 1. When is that a good idea?"], [("p", "Past values used."), ("d", "Times to difference."), ("q", "Past surprises used.")])
book(TS, "auto_arima", "Automatic ARIMA", "dsml::timeseries::arima::auto_arima", "Fits many ARIMA orders and keeps the one with the best AIC, a score that rewards fit and punishes extra parameters.", "you do not want to choose p and q by hand.", "you compare models with different `d`: their AIC values are not comparable.", "nile",
     [md("## Let AIC choose the order"), rs(USES + "use dsml::timeseries::arima::{auto_arima, Arima};\n\n" + col("nile", "volume") + fill(FC, H=10) + '''let best = auto_arima(train, 1, 3, 3)?;
println!("chosen order: p = {}, d = {}, q = {} with AIC {:.1}", best.p, best.d, best.q, best.aic());
let mut grid = vec![];
for p in 0..=3 { grid.push((0..=3).map(|q| Arima::fit(train, p, 1, q).map(|m| m.aic()).unwrap_or(f64::MAX.min(9e9))).collect::<Vec<f64>>()); }
let forecast = best.forecast(test.len());
let naive = vec![train.iter().sum::<f64>() / train.len() as f64; test.len()];
println!("mean absolute error: ARIMA {:.0}, average of all past years {:.0}", mae(&forecast), mae(&naive));
nb::emit("grid", &grid); nb::emit("y", &y); nb::emit("forecast", &forecast); nb::emit("naive", &naive);'''), py(fill(FPL, SHOW=100)), py('''
g = np.array(rs["grid"]); g[g > 1e9] = np.nan; plt.figure(figsize=(4.4, 3.3)); plt.imshow(g, cmap="viridis_r"); plt.colorbar(label="AIC (lower is better)"); plt.xlabel("q"); plt.ylabel("p"); plt.tight_layout(); plt.show()''')],
     ["Is the winner far ahead, or do several orders score almost the same?", "Repeat with d = 0. The Nile dropped suddenly around 1899: which `d` copes better?"], [("d", "Times to difference."), ("max_p / max_q", "Largest orders to try.")])
book(TS, "holt_winters", "Holt–Winters exponential smoothing", "dsml::timeseries::smoothing::HoltWinters", "Keeps running estimates of level, slope and season, and updates each a little with every new observation. Recent data counts most.", "a series has a trend and a regular season and you want a fast, sturdy forecast.", "there are several seasons at once, or outside causes matter.", "co2",
     [md("## Forecast five years of CO2"), rs(USES + "use dsml::timeseries::smoothing::HoltWinters;\n\n" + col("co2", "co2") + fill(FC, H=60) + '''let model = HoltWinters::fit(train, 12)?;
let forecast = model.forecast(test.len(), train.len());
let naive: Vec<f64> = (0..test.len()).map(|i| train[train.len() - 12 + i % 12]).collect(); // repeat the last year
println!("learned update speeds: level {:.2}, slope {:.2}, season {:.2}", model.alpha, model.beta, model.gamma);
println!("mean absolute error over 60 months: Holt-Winters {:.2} ppm, repeating last year {:.2} ppm", mae(&forecast), mae(&naive));
nb::emit("y", &y); nb::emit("forecast", &forecast); nb::emit("naive", &naive);'''), py(fill(FPL, SHOW=130))],
     ["Set the season to 6. What does the forecast look like?", "Forecast 20 years. Which assumption becomes doubtful?"], [("season", "Steps per cycle."), ("alpha, beta, gamma", "Update speeds, chosen by `fit`.")])
book(TS, "lag_forecaster", "Forecasting with machine learning (lag features)", "dsml::timeseries::forecast::LagForecaster", "Turns forecasting into ordinary regression: the last values become the columns, the next value the target. Then any regression model can forecast.", "you want to use trees or other learners on a series.", "the series keeps rising beyond past values: trees cannot predict higher than anything they have seen.", "elnino",
     [md("## Sea temperature with a random forest"), rs(USES + "use dsml::timeseries::{forecast::LagForecaster, metrics::backtest};\nuse dsml::learn::ensemble::RandomForestRegressor;\n\n" + ELNINO + fill(FC, H=24) + '''let mut forest = RandomForestRegressor::default();
forest.random_state = Some(0);
forest.min_samples_leaf = 3;
let mut model = LagForecaster::new(Box::new(forest), 24, 12); // 24 past months and a 12-month summary
model.fit(train)?;
let forecast = model.forecast(test.len())?;
let naive: Vec<f64> = (0..test.len()).map(|i| train[train.len() - 12 + i % 12]).collect();
println!("last 24 months: forest off by {:.2} °C, repeating last year {:.2} °C", mae(&forecast), mae(&naive));
// one period can mislead, so forecast 6 months from many different starting points
let forest6 = backtest(&y, 480, 6, 12, |past, h| { model.fit(past).unwrap(); model.forecast(h).unwrap() });
let naive6 = backtest(&y, 480, 6, 12, |past, h| (0..h).map(|i| past[past.len() - 12 + i]).collect());
let avg = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
println!("{} forecasts of 6 months: forest off by {:.2} °C, repeating last year {:.2} °C", forest6.len(), avg(&forest6), avg(&naive6));
nb::emit("y", &y); nb::emit("forecast", &forecast); nb::emit("naive", &naive);'''), py(fill(FPL, SHOW=96))],
     ["Use only 3 lags. Can the model still see the season?", "Replace the forest by `Ridge`."], [("lags", "Past values used as columns."), ("window", "Length of the rolling summary columns."), ("model", "Any regressor.")])
book(TS, "moving_averages", "Moving averages (SMA and EMA)", "dsml::timeseries::smoothing::{sma, ema}", "Smooths a noisy series. The simple average treats the last *w* values equally; the exponential one lets older values fade gradually.", "you want to see the trend through the noise.", "you need sharp turning points: smoothing always reacts late.", "nile",
     [md("## Calm the river down"), rs(USES + "use dsml::timeseries::smoothing::{ema, sma};\n\n" + col("nile", "volume") + '''let (s, e) = (sma(&y, 10), ema(&y, 0.2));
let wobble = |v: &[f64]| { let v: Vec<f64> = v.iter().cloned().filter(|x| x.is_finite()).collect(); v.windows(2).map(|w| (w[1] - w[0]).abs()).sum::<f64>() / (v.len() - 1) as f64 };
println!("average change from year to year: raw {:.0}, 10-year average {:.0}, exponential {:.0}", wobble(&y), wobble(&s), wobble(&e));
nb::emit("y", &y); nb::emit("s", &s.iter().map(|v| if v.is_finite() { *v } else { -1.0 }).collect::<Vec<_>>()); nb::emit("e", &e);'''), py('''
s = np.array(rs["s"]); s = np.where(s < 0, np.nan, s); x = 1871 + np.arange(len(rs["y"])); plt.plot(x, rs["y"], color="lightgrey", label="raw"); plt.plot(x[len(x) - len(s):], s, label="simple, 10 years"); plt.plot(x, rs["e"], label="exponential, 0.2")
plt.axvline(1899, ls="--", color="k", lw=0.8); plt.ylabel("flow"); plt.legend(); plt.tight_layout(); plt.show()''')],
     ["The level dropped around 1899. Which average notices first?", "Try windows of 3 and 30 years."], [("w", "Window length."), ("alpha", "Weight of the newest value (0 to 1).")])
book(TS, "cusum_change_detection", "CUSUM change detection", "dsml::timeseries::anomaly::cusum", "Adds up small deviations from a target. Random noise cancels out; a lasting shift accumulates until an alarm rings.", "you monitor a process for small but lasting changes.", "you look for single spikes (use a rolling z-score).", "nile",
     [md("## When did the Nile change?\n\nThe first 20 years define what is normal."), rs(USES + "use dsml::timeseries::anomaly::cusum;\nuse dsml::numerical::stats::{mean, std_dev};\n\n" + col("nile", "volume") + '''let (m, s) = (mean(&y[..20]), std_dev(&y[..20], 1));
let alarms = cusum(&y, m, 0.5 * s, 5.0 * s);
println!("normal flow {m:.0} ± {s:.0}");
println!("first alarm in {}", 1871 + alarms[0]);
let mut low = vec![0.0f64];
for v in &y { low.push((low[low.len() - 1] + (m - 0.5 * s - v)).max(0.0)); }
nb::emit("y", &y); nb::emit("low", &low[1..].to_vec()); nb::emit("limit", &(5.0 * s)); nb::emit("first", &(1871 + alarms[0]));'''), py('''
x = 1871 + np.arange(len(rs["y"])); fig, ax = plt.subplots(2, 1, figsize=(10, 4.4), sharex=True); ax[0].plot(x, rs["y"]); ax[0].set_ylabel("flow"); ax[1].plot(x, rs["low"], color="#c44e52"); ax[1].axhline(rs["limit"], ls="--", color="k"); ax[1].set_ylabel("accumulated shortfall")
for a in ax: a.axvline(rs["first"], color="grey", lw=1)
plt.tight_layout(); plt.show()''')],
     ["Lower the alarm limit to 3 standard deviations. Do false alarms appear?", "Historians link the drop to a real change around 1899. How late is the alarm?"], [("target", "The normal level."), ("k", "Slack: deviations smaller than this are ignored."), ("h", "Alarm limit.")])
book(TS, "rolling_zscore_anomalies", "Rolling z-score anomalies", "dsml::timeseries::anomaly::rolling_zscore_anomalies", "Compares each value with the average and spread of the values just before it and flags it when it is too far away.", "you want a simple alarm for spikes in a live series.", "the series is seasonal: remove the season first, as we do here.", "elnino",
     [md("## Find unusual sea temperatures\n\nWe subtract the usual temperature of each calendar month, then look for sudden departures."), rs(USES + "use dsml::timeseries::anomaly::rolling_zscore_anomalies;\n\n" + ELNINO + '''let usual = table.col_means();
let odd: Vec<f64> = y.iter().enumerate().map(|(i, v)| v - usual[i % 12]).collect();
let hits = rolling_zscore_anomalies(&odd, 24, 3.0);
let months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
for &i in &hits { println!("{} {}: {:+.1} °C from normal", months[i % 12], 1950 + i / 12, odd[i]); }
nb::emit("odd", &odd); nb::emit("hits", &hits);'''), py('''
o = np.array(rs["odd"]); x = 1950 + np.arange(len(o)) / 12; h = rs["hits"]; plt.plot(x, o, lw=0.9); plt.scatter(x[h], o[h], color="#c44e52", zorder=3); plt.axhline(0, color="k", lw=0.7); plt.ylabel("°C from normal"); plt.title("Tall peaks such as 1982–83 and 1997–98 are strong El Niño years"); plt.tight_layout(); plt.show()''')],
     ["Alarms ring when a warm spell *starts*. Why not at its peak?", "Skip the seasonal correction and look at the alarms again."], [("window", "Past values that define normal."), ("z", "How many standard deviations count as unusual.")])

# ================================ 12 text ================================
SMS = '''let raw = std::fs::read_to_string("../data/sms_spam.tsv")?;
let (labels, docs): (Vec<String>, Vec<String>) = raw.lines().filter_map(|l| l.split_once('\\t')).map(|(l, t)| (l.to_string(), t.to_string())).unzip();
'''
ALICE = 'let book = std::fs::read_to_string("../data/alice.txt")?;\n'
for slug, title, ty, what, good, bad, extra, st, tr in [
    ("count_vectorizer", "Bag of words (CountVectorizer)", "CountVectorizer", "Makes one column per word and counts how often each word occurs in each text. Word order is ignored.", "you need a simple, readable start for any text task.", "word order or meaning matters.", 'println!("columns for \\"free\\": {:?}", v.feature_names_out().iter().position(|w| w == "free"));\n', [("min_df", "Ignore words found in fewer texts than this."), ("max_features", "Keep only the most common words."), ("ngram_range", "(1, 2) also counts word pairs."), ("binary", "Only record whether a word occurs.")], ["Use word pairs. Which phrases appear among the top spam words?", "Set `min_df` to 1. How many columns do you get?"]),
    ("tfidf", "TF-IDF", "TfidfVectorizer", "Counts words, but turns down words that occur everywhere (*the*, *you*) and turns up words that are typical of a few texts.", "you search, compare or classify texts.", "texts are extremely short, or exact counts matter.", "", [("sublinear_tf", "Use the logarithm of the count."), ("norm", "Make every text vector the same length."), ("smooth_idf", "Avoid division by zero.")], ["Compare with plain counts. How large is the difference on these short messages?", "Print `idf_` for a common and a rare word."]),
    ("hashing_vectorizer", "Hashing vectorizer", "HashingVectorizer", "Skips the vocabulary: a hash function sends each word straight to one of a fixed number of columns. It needs no training and very little memory.", "texts arrive as an endless stream, or the vocabulary is huge.", "you need to know which word a column stands for: there is no way back.", "", [("n_features", "Number of columns. Too few makes different words collide."), ("signed", "Lets collisions partly cancel out.")], ["Try 64, 256 and 4096 columns. When do collisions hurt?", "Why is there no `fit` step?"]),
]:
    hashing = ty == "HashingVectorizer"
    vec = "let v = HashingVectorizer::new(1024);\nlet x = v.transform(&docs);" if hashing else ("let mut v = %s::new();\nv%s.min_df = 5;\nlet x = v.fit_transform(&docs)?;" % (ty, ".counter" if ty[0] == "T" else ""))
    show = "" if hashing else '''let words = v.feature_names_out();
// which words are far more common in spam than in ham?
let part = |want: f64| x.select_rows(&(0..y.len()).filter(|&i| y[i] == want).collect::<Vec<_>>()).col_means();
let (ham, spam) = (part(0.0), part(1.0));
let mut top: Vec<(String, f64)> = words.iter().enumerate().map(|(j, w)| (w.clone(), spam[j] - ham[j])).collect();
top.sort_by(|a, b| b.1.total_cmp(&a.1));
println!("typical spam words: {:?}", top[..10].iter().map(|t| t.0.as_str()).collect::<Vec<_>>());
nb::emit("top", &top[..12].to_vec());
'''
    book(TX, slug, title, "dsml::learn::text::" + ty, what, good, bad, "sms", [md("## Turn messages into numbers"), rs('''use dsml::prelude::*;
use dsml::learn::text::%s;

%slet y: Vec<f64> = labels.iter().map(|l| (l == "spam") as u8 as f64).collect();
%s
let full = x.rows_iter().flatten().filter(|c| **c != 0.0).count() as f64 / x.len() as f64;
println!("{} messages x {} columns, {:.1}%% of the cells are not zero", x.nrows(), x.ncols(), 100.0 * full);
%s%slet s = train_test_split(&x, &y, 0.25, true, Some(0))?;
let mut model = dsml::make_estimator("LogisticRegression", &params!{"c" => 10.0})?;
model.fit(&s.x_train, &s.y_train)?;
println!("spam filter on these columns: accuracy {:.3} (always answering ham: 0.866)", model.score(&s.x_test, &s.y_test)?);
nb::emit("row", &x.select_rows(&(0..60).collect::<Vec<_>>()).select_cols(&(0..200).collect::<Vec<_>>()).to_rows());''' % (ty, SMS, vec, extra, show)), py('''
plt.figure(figsize=(10, 3)); plt.imshow(np.array(rs["row"]) != 0, cmap="Greys", aspect="auto", interpolation="nearest"); plt.xlabel("first 200 columns"); plt.ylabel("message"); plt.title("Mostly empty: each message uses few words"); plt.tight_layout(); plt.show()''' if hashing else '''
w, v = zip(*rs["top"]); plt.barh(w, v); plt.gca().invert_yaxis(); plt.xlabel("how much more common in spam than in ham"); plt.tight_layout(); plt.show()''')], tr, st)
book(TX, "bpe_tokenizer", "Byte-pair encoding (BPE)", "dsml::nlp::subword::Bpe", "Starts with single characters and keeps merging the most frequent neighbouring pair. Common words become one token; rare words are spelled with a few pieces, so nothing is ever \"unknown\". GPT models use it.", "you prepare text for a language model.", "a plain word split is enough, as for a bag of words.", "alice",
     [md("## Learn a vocabulary from a novel"), rs("use dsml::prelude::*;\nuse dsml::nlp::subword::Bpe;\n\n" + ALICE + '''let corpus: Vec<String> = book.lines().map(|l| l.to_string()).collect();
let mut sizes = vec![];
for vocab in [100, 300, 1000, 3000] {
    let bpe = Bpe::train(&corpus, vocab);
    let n: usize = bpe.encode_batch(&corpus).iter().map(|t| t.len()).sum();
    println!("{:>5} tokens in the vocabulary -> the book needs {n} tokens", bpe.vocab_size());
    sizes.push((bpe.vocab_size(), n));
}
let bpe = Bpe::train(&corpus, 1000);
println!("first merges: {:?}", &bpe.merges[..8]);
for w in ["Alice", "rabbit", "curiouser", "electricity"] { println!("{w:<12} {:?}", bpe.tokenize_word(&w.to_lowercase())); }
let text = "Alice was beginning to get very tired";
println!("round trip: {:?}", bpe.decode(&bpe.encode(text)));
nb::emit("sizes", &sizes);'''), py('''
v, n = zip(*rs["sizes"]); plt.plot(v, n, "o-"); plt.xscale("log"); plt.xlabel("vocabulary size"); plt.ylabel("tokens needed for the book"); plt.title("Larger vocabulary, shorter text"); plt.tight_layout(); plt.show()''')],
     ["*electricity* never appears in the book, yet it can be encoded. How?", "Train on the SMS messages and look at the first merges."], [("vocab_size", "When to stop merging.")])
book(TX, "wordpiece_tokenizer", "WordPiece", "dsml::nlp::subword::WordPiece", "Splits a word greedily into the longest pieces it knows; continuing pieces start with `##`. BERT uses it.", "you work with BERT-style models.", "you need the exact original text back: spaces and case may be lost.", "alice",
     [md("## Longest match first"), rs("use dsml::prelude::*;\nuse dsml::nlp::subword::WordPiece;\n\n" + ALICE + '''let corpus: Vec<String> = book.lines().map(|l| l.to_lowercase()).collect();
let wp = WordPiece::train(&corpus, 1500);
println!("{} pieces learned", wp.vocab.len());
for w in ["alice", "rabbits", "wonderful", "unhappiness", "zebra"] { println!("{w:<12} {:?}", wp.tokenize_word(w)); }
println!("{:?}", wp.tokenize("the white rabbit hurried down the passage"));
let mut words: Vec<String> = dsml::nlp::text::words(&book.to_lowercase());
words.sort(); words.dedup();
let mut hist = vec![0usize; 9];
for w in &words { hist[wp.tokenize_word(w).len().min(8)] += 1; }
println!("{} different words in the book, {} of them are a single piece", words.len(), hist[1]);
nb::emit("hist", &hist);'''), py('''
plt.bar(range(1, 9), rs["hist"][1:]); plt.xticks(range(1, 9), [*range(1, 8), "8+"]); plt.xlabel("pieces per word"); plt.ylabel("different words"); plt.tight_layout(); plt.show()''')],
     ["Train with 300 and 5,000 pieces.", "Compare the pieces of *unhappiness* with those of BPE."], [("vocab_size", "Number of pieces to learn."), ("max_chars_per_word", "Longer words become `[UNK]`.")])
book(TX, "porter_stemmer", "Porter stemmer", "dsml::nlp::stem::porter_stem", "Cuts word endings with a fixed set of rules, so that *running*, *runs* and *run* count as the same word. The result need not be a real word.", "you search or count words in English.", "you need proper dictionary words, or a language other than English.", "alice",
     [md("## One stem, many forms"), rs("use dsml::prelude::*;\nuse dsml::nlp::{stem::porter_stem, text::words};\nuse std::collections::{BTreeMap, BTreeSet};\n\n" + ALICE + '''for w in ["running", "runs", "curiosity", "curious", "happily", "university", "universe"] { println!("{w:<12} -> {}", porter_stem(w)); }
let all = words(&book.to_lowercase());
let mut families: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
for w in &all { families.entry(porter_stem(w)).or_default().insert(w.clone()); }
let distinct: BTreeSet<&String> = all.iter().collect();
println!("{} different words shrink to {} stems", distinct.len(), families.len());
let mut big: Vec<_> = families.iter().map(|(s, f)| (s.clone(), f.len(), f.iter().cloned().collect::<Vec<_>>().join(", "))).collect();
big.sort_by(|a, b| b.1.cmp(&a.1));
for (s, _, f) in &big[..6] { println!("{s:<8} {f}"); }
nb::emit("big", &big[..10].iter().map(|b| (b.0.clone(), b.1)).collect::<Vec<_>>());'''), py('''
s, n = zip(*rs["big"]); plt.barh(s, n); plt.gca().invert_yaxis(); plt.xlabel("different words with this stem"); plt.tight_layout(); plt.show()''')],
     ["*university* and *universe* share a stem although their meanings differ. Can you find more such mistakes?", "Stem the SMS messages before the TF-IDF step. Does the spam filter improve?"])
book(TX, "word2vec", "Word2Vec", "dsml::nlp::embeddings::Word2Vec", "Learns a vector for every word by predicting its neighbours. Words used in similar surroundings end up close together.", "you want word similarity or compact text features and have plenty of text.", "the corpus is small, as here (a novel is tiny for Word2Vec): expect rough results.", "alice",
     [md("## Words that keep similar company"), rs("use dsml::prelude::*;\nuse dsml::nlp::{embeddings::Word2Vec, text::sentences};\n\n" + ALICE + '''let corpus: Vec<String> = sentences(&book).iter().map(|s| s.to_lowercase().replace('_', "")).collect();
let mut w2v = Word2Vec::default();
w2v.dim = 48;
w2v.window = 4;
w2v.epochs = 40;
w2v.min_count = 8;
w2v.workers = 1; // one worker makes the result repeatable
w2v.fit(&corpus)?;
println!("{} sentences, {} words learned", corpus.len(), w2v.words.len());
for w in ["alice", "queen", "hatter", "rabbit", "little"] {
    println!("{w:<8} {}", w2v.most_similar(w, 5).iter().map(|(n, s)| format!("{n} {s:.2}")).collect::<Vec<_>>().join(", "));
}
let show = ["king", "queen", "hatter", "hare", "dormouse", "gryphon", "turtle", "duchess", "cat", "rabbit", "she", "he", "her", "his", "said", "thought", "asked", "replied", "eyes", "head", "voice", "door", "garden", "table"];
let known: Vec<&str> = show.iter().cloned().filter(|w| w2v.vector(w).is_some()).collect();
let m = Matrix::from_rows(known.iter().map(|w| w2v.vector(w).unwrap().iter().map(|&v| v as f64).collect()).collect())?;
nb::emit("words", &known); nb::emit("z", &dsml::learn::decomposition::PCA::new(2).fit_transform(&m, None)?.to_rows());'''), py('''
z = np.array(rs["z"]); plt.figure(figsize=(7.5, 5)); plt.scatter(*z.T, s=12); [plt.text(x, y, " " + w) for (x, y), w in zip(z, rs["words"])]; plt.title("Word vectors squeezed into two dimensions"); plt.tight_layout(); plt.show()''')],
     ["The Hatter, the March Hare and the Dormouse share a tea party. Are they neighbours?", "Change the seed. With so little text, how stable are the neighbours?"], [("dim", "Length of the vectors."), ("window", "How many neighbours on each side."), ("epochs", "Passes over the text."), ("min_count", "Ignore rarer words."), ("negative", "Wrong examples per right one.")])
book(TX, "lda_topic_model", "Topic modelling (LDA)", "dsml::nlp::topics::Lda", "Assumes that each text mixes a few hidden topics and each topic prefers certain words, then works out both.", "you want an overview of a large pile of texts.", "texts are very short, or you need exact categories: topics are suggestions that a person has to interpret.", "alice",
     [md("## Topics across the chapters\n\nWe cut the novel into chunks of 150 words."), rs("use dsml::prelude::*;\nuse dsml::nlp::{text::{remove_stopwords, words}, topics::Lda};\n\n" + ALICE + '''let tokens: Vec<String> = remove_stopwords(&words(&book.to_lowercase().replace('_', ""))).into_iter().filter(|w| w.len() > 3 && !["said", "alice", "little", "went", "know", "like", "would", "could", "think", "thought"].contains(&w.as_str())).collect();
let chunks: Vec<String> = tokens.chunks(150).map(|c| c.join(" ")).collect();
let mut lda = Lda::new(5);
lda.iterations = 400;
lda.seed = 0;
lda.fit(&chunks);
for k in 0..5 { println!("topic {k}: {}", lda.top_words(k, 9).join(", ")); }
nb::emit("mix", &lda.doc_topics_);'''), py('''
m = np.array(rs["mix"]).T; plt.stackplot(range(m.shape[1]), m, labels=[f"topic {i}" for i in range(len(m))]); plt.xlabel("position in the book"); plt.ylabel("share"); plt.margins(0); plt.legend(loc="upper left", bbox_to_anchor=(1, 1)); plt.tight_layout(); plt.show()''')],
     ["Which topic belongs to the tea party, and which to the trial at the end?", "Ask for 3 and 12 topics."], [("n_topics", "Number of topics."), ("alpha", "Small: few topics per text."), ("beta", "Small: few words per topic."), ("iterations", "Sampling rounds.")])
book(TX, "bm25_search", "BM25 search", "dsml::nlp::retrieval::Bm25", "Ranks texts for a query. Rare words count more, repeated words count less and less, and long texts get no unfair advantage. It is the classic engine behind text search.", "you need fast keyword search or a baseline for semantic search.", "users describe things in different words than the texts do.", "alice",
     [md("## A search engine for Wonderland"), rs("use dsml::prelude::*;\nuse dsml::nlp::retrieval::Bm25;\n\n" + ALICE + '''let passages: Vec<String> = book.replace("\\r", "").split("\\n\\n").map(|p| p.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|p| p.len() > 60).collect();
let index = Bm25::new(&passages);
println!("{} passages indexed", passages.len());
let mut hits = vec![];
for q in ["white rabbit late watch", "why is a raven like a writing desk", "off with her head"] {
    println!("\\n? {q}");
    for (i, s) in index.search(q, 2) { println!("  [{s:.1}] {}...", passages[i].chars().take(95).collect::<String>()); }
    hits.push((q.to_string(), index.search(q, 10).iter().map(|h| h.1).collect::<Vec<_>>()));
}
nb::emit("hits", &hits);'''), py('''
for q, s in rs["hits"]: plt.plot(range(1, len(s) + 1), s, "o-", label=q)
plt.xlabel("rank"); plt.ylabel("BM25 score"); plt.legend(); plt.title("A steep drop means a clear winner"); plt.tight_layout(); plt.show()''')],
     ["Search for *rodent*. Why does nothing useful come back although the book is full of mice?", "Set `b` to 0 (ignore length). What changes?"], [("k1", "How quickly repeated words stop counting."), ("b", "How strongly long texts are held back.")])
PASSAGE = ALICE + '''let start = book.find("Alice was beginning to get very tired").unwrap();
let text: String = book[start..].chars().take(6000).collect::<String>().split_whitespace().collect::<Vec<_>>().join(" ");
'''
KPLOT = '''
w, v = zip(*rs["top"]); plt.barh(w, v); plt.gca().invert_yaxis(); plt.xlabel("score"); plt.tight_layout(); plt.show()'''
book(TX, "rake_keywords", "Keyword extraction with RAKE", "dsml::nlp::extract::rake", "Cuts a text at stop words and punctuation and scores the phrases in between. It needs no training and no other documents.", "you need quick key phrases from a single text.", "you want single, frequent words: RAKE prefers long phrases.", "alice",
     [md("## Key phrases of the opening pages"), rs("use dsml::prelude::*;\nuse dsml::nlp::extract::rake;\n\n" + PASSAGE + '''let top = rake(&text, 12);
for (p, s) in &top { println!("{s:>5.1}  {p}"); }
nb::emit("top", &top);'''), py(KPLOT)], ["Compare with TextRank on the same pages.", "Feed it one of your own reports."], [("top_k", "Number of phrases to return.")])
book(TX, "textrank_keywords", "Keyword extraction with TextRank", "dsml::nlp::extract::textrank_keywords", "Links words that occur near each other and runs PageRank on that network. Words with many important neighbours win.", "you want central single words from one text.", "the text is very short.", "alice",
     [md("## The most central words"), rs("use dsml::prelude::*;\nuse dsml::nlp::extract::textrank_keywords;\n\n" + PASSAGE + '''let top = textrank_keywords(&text, 4, 12);
for (p, s) in &top { println!("{s:>7.4}  {p}"); }
nb::emit("top", &top);'''), py(KPLOT)], ["Change the window from 4 to 2 and to 10.", "See `19_graphs/pagerank` for the algorithm underneath."], [("window", "How close two words must be to get linked."), ("top_k", "Number of words to return.")])
book(TX, "extractive_summarization", "Extractive summarisation", "dsml::nlp::extract::summarize", "Ranks the sentences of a text by how much they have in common with the others and returns the best ones, in their original order. It selects; it does not write.", "you need a quick gist that quotes the source exactly.", "a good summary would need rephrasing.", "alice",
     [md("## Three sentences for a chapter"), rs("use dsml::prelude::*;\nuse dsml::nlp::{extract::summarize, text::sentences};\n\n" + PASSAGE + '''let s = summarize(&text, 3);
for (i, line) in s.iter().enumerate() { println!("{}. {line}\\n", i + 1); }
let all = sentences(&text);
println!("{} sentences reduced to {}", all.len(), s.len());
nb::emit("len", &all.iter().map(|a| (a.split_whitespace().count(), s.contains(a))).collect::<Vec<_>>());'''), py('''
n, k = zip(*rs["len"]); plt.bar(range(len(n)), n, color=["#c44e52" if a else "lightgrey" for a in k]); plt.xlabel("sentence in the passage"); plt.ylabel("words"); plt.title("Red: chosen for the summary"); plt.tight_layout(); plt.show()''')],
     ["The method likes long sentences. Is that visible in the chart?", "Summarise the whole book in ten sentences."], [("n", "Number of sentences to keep.")])
book(TX, "sentiment_analysis", "Rule-based sentiment", "dsml::nlp::sentiment::polarity", "Looks up words in a list of positive and negative terms and handles simple negation and emphasis. No training needed.", "you need a rough mood signal at once.", "texts contain irony, slang or special vocabulary: train a classifier instead.", "sms",
     [md("## The mood of text messages"), rs("use dsml::prelude::*;\nuse dsml::nlp::sentiment::polarity;\n\n" + SMS + '''for t in ["I love this, thank you!", "This is not good at all", "The meeting is at five"] { println!("{:>6.2}  {t}", polarity(t).compound); }
let score: Vec<f64> = docs.iter().map(|d| polarity(d).compound).collect();
let mut order: Vec<usize> = (0..docs.len()).collect();
order.sort_by(|&a, &b| score[a].total_cmp(&score[b]));
println!("\\nmost negative: {}", docs[order[0]].chars().take(140).collect::<String>());
println!("most positive: {}", docs[order[order.len() - 1]].chars().take(140).collect::<String>());
let pick = |l: &str| (0..docs.len()).filter(|&i| labels[i] == l).map(|i| score[i]).collect::<Vec<f64>>();
nb::emit("ham", &pick("ham")); nb::emit("spam", &pick("spam"));'''), py('''
b = np.linspace(-1, 1, 21); plt.hist([rs["ham"], rs["spam"]], b, density=True, label=["ham", "spam"]); plt.xlabel("sentiment (-1 to 1)"); plt.legend(); plt.title("Advertising sounds cheerful"); plt.tight_layout(); plt.show()''')],
     ["Find three messages that the rules get wrong, and say why.", "Could sentiment alone detect spam?"])
book(TX, "sequence_tagging", "Sequence tagging (averaged perceptron)", "dsml::nlp::tagging::PerceptronTagger", "Gives every word a tag, using the word itself, its shape, its neighbours and the previous tag. It is used for parts of speech and for finding names, numbers or places.", "you need to mark things inside a text and have tagged examples.", "you have no tagged examples, or a simple pattern does the job.", "sms",
     [md("## Learn to spot phone numbers and prices\n\nThe data has no tags, so we **create the training tags with a simple rule** (long digit strings are phone numbers; words that start with £ are prices). The tagger therefore learns to imitate that rule. This shows the mechanics; for real use, tag examples by hand."),
      rs("use dsml::prelude::*;\nuse dsml::nlp::tagging::PerceptronTagger;\n\n" + SMS + '''let rule = |w: &str| -> String {
    let digits = w.chars().filter(|c| c.is_ascii_digit()).count();
    if w.starts_with('£') { "PRICE" } else if digits >= 8 { "PHONE" } else { "O" }.to_string()
};
let data: Vec<(Vec<String>, Vec<String>)> = docs.iter().zip(&labels).filter(|(_, l)| *l == "spam").map(|(d, _)| { let w: Vec<String> = d.split_whitespace().map(|s| s.to_string()).collect(); let t = w.iter().map(|x| rule(x)).collect(); (w, t) }).collect();
let (train, test) = data.split_at(500);
let mut tagger = PerceptronTagger::default();
tagger.train(train, 8, 0);
let mut count = std::collections::BTreeMap::new();
for (w, t) in test { for (p, q) in tagger.tag(w).into_iter().zip(t) { *count.entry((q.clone(), p)).or_insert(0usize) += 1; } }
for tag in ["PHONE", "PRICE"] {
    let get = |a: &str, b: &str| *count.get(&(a.to_string(), b.to_string())).unwrap_or(&0) as f64;
    let truth: f64 = count.iter().filter(|(k, _)| k.0 == tag).map(|(_, v)| *v as f64).sum();
    let said: f64 = count.iter().filter(|(k, _)| k.1 == tag).map(|(_, v)| *v as f64).sum();
    println!("{tag}: finds {:.0}% of them, {:.0}% of its answers are right", 100.0 * get(tag, tag) / truth, 100.0 * get(tag, tag) / said);
}
let words: Vec<String> = "Claim your £250 prize now, call 09061701461 before Friday".split_whitespace().map(|s| s.to_string()).collect();
let tags = tagger.tag(&words);
println!("{:?}", words.iter().zip(&tags).filter(|(_, t)| *t != "O").collect::<Vec<_>>());
nb::emit("words", &words); nb::emit("tags", &tags);'''), py('''
plt.figure(figsize=(11, 1.2)); plt.axis("off"); x = 0
for w, t in zip(rs["words"], rs["tags"]):
    plt.text(x, 0.5, w, fontsize=12, bbox=dict(facecolor={"O": "white", "PHONE": "#c6dbef", "PRICE": "#fdd0a2"}[t], edgecolor="none")); x += len(w) + 2
plt.xlim(0, x); plt.title("blue = phone number, orange = price"); plt.show()''')],
     ["Which prices does the tagger miss?", "Tag 30 messages by hand with a new label such as `DATE` and train on those."], [("epochs", "Passes over the training sentences."), ("seed", "Shuffling seed.")])
book(TX, "text_classifier", "Text classification pipeline", "dsml::nlp::classify::TextClassifier", "Text in, label out: TF-IDF and a linear model in one object. It is a strong baseline that is hard to beat on many tasks.", "you have some hundred labelled texts.", "labels depend on subtle meaning or long context.", "sms",
     [md("## A spam filter in a few lines"), rs("use dsml::prelude::*;\nuse dsml::nlp::classify::TextClassifier;\n\n" + SMS + '''let (train, test) = (4000, docs.len());
let mut clf = TextClassifier::default();
clf.fit(&docs[..train].to_vec(), &labels[..train].to_vec())?;
let pred = clf.predict(&docs[train..].to_vec())?;
let mut table = [[0usize; 2]; 2];
for (p, t) in pred.iter().zip(&labels[train..]) { table[(t == "spam") as usize][(p == "spam") as usize] += 1; }
println!("accuracy {:.3} on {} new messages", (table[0][0] + table[1][1]) as f64 / (test - train) as f64, test - train);
println!("spam caught: {} of {}; good messages blocked by mistake: {}", table[1][1], table[1][0] + table[1][1], table[0][1]);
let new = vec!["URGENT! You have won a £1000 prize, call now".to_string(), "Can you pick up milk on the way home?".to_string()];
for (t, p) in new.iter().zip(clf.predict_proba(&new)?) { println!("{p:?}  {t}"); }
nb::emit("table", &vec![table[0].to_vec(), table[1].to_vec()]);'''), py('''
t = np.array(rs["table"]); plt.figure(figsize=(3.6, 3.2)); plt.imshow(np.log1p(t), cmap="Blues")
for i in range(2):
    for j in range(2): plt.text(j, i, t[i, j], ha="center", va="center", color="white" if t[i, j] > 100 else "black")
plt.xticks([0, 1], ["ham", "spam"]); plt.yticks([0, 1], ["ham", "spam"]); plt.xlabel("predicted"); plt.ylabel("true"); plt.tight_layout(); plt.show()''')],
     ["Which mistake is worse for users: missed spam or a blocked message? Move the threshold accordingly.", "Train on only 100 messages."], [("vectorizer", "How text becomes numbers."), ("model", "Any classifier.")])
book(TX, "string_similarity", "String similarity", "dsml::nlp::retrieval::{levenshtein, jaccard, cosine_text}", "Three ways to compare texts: edits needed (Levenshtein), shared words (Jaccard), and shared words with counts (cosine).", "you clean names, find near-duplicates or correct typos.", "similar meaning is expressed in different words.", "sms",
     [md("## Correct typos and find near-duplicate spam"), rs("use dsml::prelude::*;\nuse dsml::nlp::{retrieval::{cosine_text, jaccard, levenshtein}, text::words};\n\n" + SMS + '''println!("edits from \\"tomorrow\\" to \\"tomoro\\": {}", levenshtein("tomorrow", "tomoro"));
let mut vocab: Vec<String> = words(&std::fs::read_to_string("../data/alice.txt")?.to_lowercase());
vocab.sort(); vocab.dedup();
for typo in ["thier", "rabit", "becuase"] {
    let best = vocab.iter().min_by_key(|w| levenshtein(typo, w)).unwrap();
    println!("{typo:<8} -> {best}");
}
let spam: Vec<&String> = docs.iter().zip(&labels).filter(|(_, l)| *l == "spam").map(|(d, _)| d).take(400).collect();
let (mut sims, mut pairs) = (vec![], vec![]);
for i in 0..spam.len() { for j in 0..i { let s = jaccard(spam[i], spam[j]); sims.push(s); if spam[i] != spam[j] { pairs.push((s, i, j)); } } }
pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
println!("{} pairs of spam messages share more than half of their words", sims.iter().filter(|s| **s > 0.5).count());
let (s, i, j) = *pairs.iter().find(|p| p.0 < 0.8).unwrap();
println!("example (Jaccard {s:.2}, cosine {:.2}):\\n  {}\\n  {}", cosine_text(spam[i], spam[j]), spam[i], spam[j]);
nb::emit("sims", &(0..20).map(|b| sims.iter().filter(|s| ((**s * 20.0) as usize).min(19) == b).count()).collect::<Vec<_>>());'''), py('''
plt.bar(np.arange(20) / 20 + 0.025, rs["sims"], width=0.045); plt.yscale("log"); plt.xlabel("Jaccard similarity"); plt.ylabel("pairs (log scale)"); plt.title("The bump on the right: spam sent from templates"); plt.tight_layout(); plt.show()''')],
     ["Which measure ignores word order? Which ignores spelling?", "Use a similarity above 0.6 to remove near-duplicates."])

# ================================ 19 graphs ================================
KARATE = '''let pairs = read_csv("../data/karate_edges.csv", &CsvOptions::default())?.to_matrix(None)?;
let edges: Vec<(usize, usize, f64)> = pairs.rows_iter().map(|r| (r[0] as usize, r[1] as usize, 1.0)).collect();
let g = Graph::from_edges(34, false, &edges)?;
'''
CLUB = '''let club: Vec<usize> = read_csv("../data/karate_nodes.csv", &CsvOptions::default())?.column("club")?.as_categorical().unwrap().iter().flatten().map(|c| (c != "Mr. Hi") as usize).collect();
'''
LESMIS = '''let names: Vec<String> = read_csv("../data/lesmis_nodes.csv", &CsvOptions::default())?.column("name")?.as_categorical().unwrap().iter().flatten().cloned().collect();
let table = read_csv("../data/lesmis_edges.csv", &CsvOptions::default())?.to_matrix(None)?;
let edges: Vec<(usize, usize, f64)> = table.rows_iter().map(|r| (r[0] as usize, r[1] as usize, @W@)).collect();
let g = Graph::from_edges(names.len(), false, &edges)?;
let id = |n: &str| names.iter().position(|x| x == n).unwrap();
'''
NET = '''
def layout(edges, n, rounds=300):
    """A small spring layout: links pull, everything else pushes."""
    pos = np.random.default_rng(4).normal(size=(n, 2)); a, b = np.array(edges).T[:2].astype(int); k = 1 / np.sqrt(n)
    for t in range(rounds):
        d = pos[:, None] - pos[None]; r = np.sqrt((d ** 2).sum(-1)) + 1e-2; move = (d * (k * k / r ** 2)[..., None]).sum(1)
        p = pos[a] - pos[b]; f = p * (np.sqrt((p ** 2).sum(1)) / k)[:, None]; np.add.at(move, a, -f); np.add.at(move, b, f); move -= pos * 0.5
        pos += move / (np.linalg.norm(move, axis=1, keepdims=True) + 1e-9) * np.minimum(np.linalg.norm(move, axis=1, keepdims=True), 0.1 * (1 - t / rounds))
    return pos

def draw(edges, n, color, size=120, labels=None, bold=(), cmap="viridis", title=""):
    p = layout(edges, n); plt.figure(figsize=(8, 5.6))
    for a, b in np.array(edges)[:, :2].astype(int): plt.plot(*p[[a, b]].T, color="lightgrey", lw=0.8, zorder=1)
    for a, b in bold: plt.plot(*p[[a, b]].T, color="#c44e52", lw=2.5, zorder=2)
    plt.scatter(*p.T, c=color, s=size, cmap=cmap, zorder=3, edgecolors="white")
    for i, s in (labels or {}).items(): plt.text(*p[i], s, fontsize=8, ha="center", va="bottom", zorder=4)
    plt.axis("off"); plt.title(title); plt.tight_layout(); plt.show()
'''
GU = USES + "use dsml::graph::@U@;\nuse dsml::graph::graph::Graph;\n\n"


def rank(slug, title, fn, call, what, good, bad, tries, st=None):
    book(GR, slug, title, "dsml::graph::algo::" + fn, what, good, bad, "lesmis", [md("## Who matters in Les Misérables?"), rs(fill(GU, U="algo::" + fn) + fill(LESMIS, W="r[2]") + '''let score = %s;
let mut order: Vec<usize> = (0..g.n()).collect();
order.sort_by(|&a, &b| score[b].total_cmp(&score[a]));
for &i in &order[..8] { println!("{:<14} {:.4}   ({} links)", names[i], score[i], g.degree(i)); }
nb::emit("score", &score); nb::emit("names", &names); nb::emit("top", &order[..12].to_vec());
nb::emit("edges", &edges);''' % call), py(NET + '''
s = np.array(rs["score"]); draw(rs["edges"], len(s), s, 30 + 500 * (s - s.min()) / (s.max() - s.min()), {i: rs["names"][i] for i in rs["top"]}, title="Larger = higher score")''')], tries, st)


rank("pagerank", "PageRank", "pagerank", "pagerank(&g, 0.85, 1e-10, 200)", "You are important if important nodes link to you. Imagine a visitor who follows random links and sometimes jumps anywhere: PageRank is how often each node gets visited.", "links are endorsements: web pages, citations, followers.", "links mean something else, such as roads.", ["Set the damping to 0.5. Do scores move closer together?", "Does the winner also have the most links?"], [("damping", "Chance of following a link instead of jumping."), ("tol", "Stop when scores change less than this.")])
rank("degree_centrality", "Degree centrality", "degree_centrality", "degree_centrality(&g)", "Counts links, as a share of all possible ones. It is the simplest measure of importance.", "direct contacts are what matters.", "you care about position in the whole network.", ["Who has few links but still seems central in the drawing?", "Our graph ignores `scenes` here. How would you use it?"])
rank("closeness_centrality", "Closeness centrality", "closeness_centrality", "closeness_centrality(&g)", "Asks how near a node is to everyone else. High closeness means news from here spreads quickly.", "you look for good starting points or locations.", "the network has separate parts: distances are then infinite.", ["Is the winner here also first in degree centrality?", "Why are the differences between characters so small?"])
rank("betweenness_centrality", "Betweenness centrality", "betweenness_centrality", "betweenness_centrality(&g)", "Counts how often a node lies on the shortest route between two others. It finds bridges and bottlenecks.", "you ask who connects groups, or whose loss would break the network.", "traffic does not follow shortest paths.", ["Some characters with few links score high. Find one and explain why.", "Remove the top character. How many separate parts remain?"])
rank("clustering_coefficient", "Clustering coefficient", "clustering_coefficient", "clustering_coefficient(&g)", "Checks how many of your friends know each other: 1 means all of them, 0 means none.", "you study how tightly knit a network is.", "nodes have only one or two links: the value is then 0 or 1 by accident.", ["Valjean's value is low although he knows everybody. Why?", "Compute the average over all characters and compare it with a random network that has the same number of links."])
PATHCELL = '''let (from, to) = (id("%s"), id("%s"));
'''
book(GR, "dijkstra", "Dijkstra's shortest paths", "dsml::graph::paths::dijkstra", "Expands outwards from the start, always continuing from the nearest unfinished node. Finds the cheapest route to every node.", "links have costs that are never negative.", "costs can be negative (Bellman–Ford), or you know the target and have a good distance guess (A*).", "lesmis",
     [md("## The closest chain of acquaintances\n\nCharacters who share many scenes are close, so a link costs `1 / scenes`."), rs(fill(GU, U="paths::{dijkstra, path_to}") + fill(LESMIS, W="1.0 / r[2]") + '''let (from, to) = (id("Napoleon"), id("Gavroche"));
let (dist, prev) = dijkstra(&g, from)?;
let path = path_to(&prev, from, to).unwrap();
println!("{}  (total cost {:.2})", path.iter().map(|&i| names[i].as_str()).collect::<Vec<_>>().join(" -> "), dist[to]);
let mut far: Vec<usize> = (0..g.n()).collect();
far.sort_by(|&a, &b| dist[b].total_cmp(&dist[a]));
println!("farthest from Napoleon: {} ({:.2})", names[far[0]], dist[far[0]]);
nb::emit("edges", &edges); nb::emit("dist", &dist); nb::emit("names", &names); nb::emit("path", &path);'''), py(NET + '''
p = rs["path"]; draw(rs["edges"], len(rs["names"]), rs["dist"], 90, {i: rs["names"][i] for i in p}, list(zip(p, p[1:])), "viridis_r", "Red: cheapest route. Colour: distance from Napoleon (yellow = near)")''')],
     ["Let every link cost 1. Is the route the same?", "Find the two characters who are farthest apart."], [("s", "Start node."), ("path_to", "Turns the `prev` table into a route.")])
book(GR, "bellman_ford", "Bellman–Ford", "dsml::graph::paths::bellman_ford", "Improves all distances again and again until nothing changes. Slower than Dijkstra, but it handles negative costs and notices impossible loops.", "some links have negative cost: discounts, energy gains, exchange rates.", "all costs are positive: Dijkstra is faster.", "nile",
     [md("## When did the river's level shift?\n\nA surprising use of shortest paths: cutting a series into calm stretches. Each year is a node. A link from year *i* to year *j* means \"treat *i…j* as one stretch\"; its cost is the variation inside that stretch **minus** a reward for covering it. Rewards make some costs negative, so Dijkstra is not allowed."),
      rs(fill(GU, U="paths::bellman_ford") + col("nile", "volume") + '''let n = y.len();
let var = dsml::numerical::stats::variance(&y, 0);
let cost = |i: usize, j: usize| { let s = &y[i..j]; let m = s.iter().sum::<f64>() / s.len() as f64; s.iter().map(|v| (v - m).powi(2)).sum::<f64>() / var - 2.0 * (j - i) as f64 + 10.0 };
let mut edges = vec![];
for i in 0..n { for j in i + 5..=n { edges.push((i, j, cost(i, j))); } }
let g = Graph::from_edges(n + 1, true, &edges)?;
println!("{} links, {} of them with negative cost", edges.len(), edges.iter().filter(|e| e.2 < 0.0).count());
let dist = bellman_ford(&g, 0)?;
// walk back along the links that explain the distances
let (mut at, mut cuts) = (n, vec![n]);
while at > 0 { at = (0..at).find(|&i| at >= i + 5 && (dist[i] + cost(i, at) - dist[at]).abs() < 1e-9).unwrap(); cuts.push(at); }
cuts.reverse();
for w in cuts.windows(2) { println!("{} to {}: average flow {:.0}", 1871 + w[0], 1870 + w[1], y[w[0]..w[1]].iter().sum::<f64>() / (w[1] - w[0]) as f64); }
nb::emit("y", &y); nb::emit("cuts", &cuts);
// a loop that keeps getting cheaper has no shortest path, and Bellman-Ford says so
println!("impossible loop: {}", bellman_ford(&Graph::from_edges(2, true, &[(0, 1, 1.0), (1, 0, -2.0)])?, 0).unwrap_err());'''), py('''
y, c = np.array(rs["y"]), rs["cuts"]; x = 1871 + np.arange(len(y)); plt.plot(x, y, color="grey")
for a, b in zip(c, c[1:]): plt.hlines(y[a:b].mean(), 1871 + a, 1870 + b, color="#c44e52", lw=3)
plt.ylabel("flow"); plt.title("Stretches found by the shortest path"); plt.tight_layout(); plt.show()''')],
     ["Change the fixed cost 10.0 per stretch to 3.0 and 30.0. What happens?", "Compare the break with the CUSUM notebook."], [("s", "Start node.")])
book(GR, "a_star", "A* search", "dsml::graph::paths::astar", "Dijkstra with a sense of direction: it adds an optimistic guess of the remaining distance, so it looks towards the target first.", "you search for one target and can estimate the remaining distance, as on maps.", "you have no guess that is guaranteed not to overestimate.", "coins",
     [md("## Find a way between the coins\n\nEvery pixel is a node. Bright pixels (coins) are expensive to cross, dark ones cheap. The cheapest route from corner to corner should wind between the coins."),
      rs('''use dsml::prelude::*;
use dsml::graph::{graph::Graph, paths::{astar, dijkstra}};
use dsml::vision::png::decode_png;

let img = decode_png(&std::fs::read("../data/coins.png")?)?.to_grayscale().resize(128, 101);
let (w, h) = (img.width, img.height);
let cost = |x: usize, y: usize| 1.0 + 60.0 * (img.get(x, y, 0) as f64 - 0.3).max(0.0);
let mut edges = vec![];
for y in 0..h { for x in 0..w {
    if x + 1 < w { edges.push((y * w + x, y * w + x + 1, 0.5 * (cost(x, y) + cost(x + 1, y)))); }
    if y + 1 < h { edges.push((y * w + x, (y + 1) * w + x, 0.5 * (cost(x, y) + cost(x, y + 1)))); }
} }
let g = Graph::from_edges(w * h, false, &edges)?;
let (start, goal) = (0, w * h - 1);
let looked = std::cell::RefCell::new(std::collections::HashSet::new());
// every step costs at least 1, so the number of steps left never overestimates
let guess = |i: usize| { looked.borrow_mut().insert(i); ((w - 1 - i % w) + (h - 1 - i / w)) as f64 };
let (total, path) = astar(&g, start, goal, guess).unwrap();
println!("cheapest route: {} steps, cost {total:.0}", path.len() - 1);
println!("same cost as Dijkstra: {}", (dijkstra(&g, start)?.0[goal] - total).abs() < 1e-6);
println!("A* looked at {} of {} pixels", looked.borrow().len(), w * h);
nb::emit("path", &path.iter().map(|&i| (i % w, i / w)).collect::<Vec<_>>());
nb::emit("img", &(0..h).map(|y| (0..w).map(|x| img.get(x, y, 0)).collect::<Vec<_>>()).collect::<Vec<_>>());'''), py('''
plt.figure(figsize=(8, 5.6)); plt.imshow(rs["img"], cmap="gray"); plt.plot(*zip(*rs["path"]), color="#c44e52", lw=2.5); plt.axis("off"); plt.tight_layout(); plt.show()''')],
     ["Lower the price of bright pixels from 60 to 2. Does the route cut across coins?", "Multiply the guess by 3. It searches less, but is the route still the cheapest?"], [("h", "The guess of the remaining cost. It must never be too high.")])
book(GR, "floyd_warshall", "Floyd–Warshall", "dsml::graph::paths::floyd_warshall", "Computes the distance between *every* pair of nodes at once, by allowing one more stop-over at a time.", "the network is small and you need all distances.", "there are more than a few thousand nodes: the work grows with the cube of the number.", "karate",
     [md("## How many handshakes apart are the club members?"), rs(fill(GU, U="paths::floyd_warshall") + KARATE + '''let d = floyd_warshall(&g)?;
let n = g.n();
let off: Vec<f64> = (0..n * n).filter(|i| i / n != i % n).map(|i| d[i]).collect();
println!("average distance {:.2}, largest distance {}", off.iter().sum::<f64>() / off.len() as f64, off.iter().cloned().fold(0.0, f64::max));
let ecc: Vec<f64> = (0..n).map(|i| d[i * n..(i + 1) * n].iter().cloned().fold(0.0, f64::max)).collect();
let min = ecc.iter().cloned().fold(f64::MAX, f64::min);
println!("members who reach everyone within {min} steps: {:?}", (0..n).filter(|&i| ecc[i] == min).collect::<Vec<_>>());
nb::emit("d", &d.chunks(n).map(|r| r.to_vec()).collect::<Vec<_>>());'''), py('''
plt.figure(figsize=(5.4, 4.6)); plt.imshow(rs["d"], cmap="viridis_r"); plt.colorbar(label="steps"); plt.xlabel("member"); plt.ylabel("member"); plt.tight_layout(); plt.show()''')],
     ["Check one row against `dijkstra`.", "Use the Les Misérables network with cost `1 / scenes`."])
book(GR, "minimum_spanning_tree", "Minimum spanning tree", "dsml::graph::algo::minimum_spanning_tree", "Connects all nodes with the cheapest possible set of links and no loops.", "you plan cables, pipes or roads, or want the skeleton of a similarity network.", "you need short routes or spare connections: a tree has exactly one route between two nodes.", "statecrime",
     [md("## The skeleton of similar states\n\nEvery pair of states is linked, with the difference between their profiles as cost. The tree keeps only the 50 links that matter."), rs(fill(GU, U="algo::minimum_spanning_tree") + '''let df = read_csv("../data/statecrime.csv", &CsvOptions::default())?;
let states: Vec<String> = df.column("state")?.as_categorical().unwrap().iter().flatten().cloned().collect();
let x = dsml::learn::preprocessing::StandardScaler::new().fit_transform(&df.to_matrix(Some(&["violent", "murder", "hs_grad", "poverty", "single", "urban"]))?, None)?;
let mut edges = vec![];
for i in 0..x.nrows() { for j in 0..i { edges.push((j, i, dsml::core::matrix::euclidean(x.row(i), x.row(j)))); } }
let g = Graph::from_edges(x.nrows(), false, &edges)?;
let (tree, total) = minimum_spanning_tree(&g);
println!("{} links reduced to {}, total length {total:.1} of {:.1}", edges.len(), tree.len(), edges.iter().map(|e| e.2).sum::<f64>());
let mut t = tree.clone();
t.sort_by(|a, b| a.2.total_cmp(&b.2));
for e in &t[..4] { println!("most alike: {} and {} ({:.2})", states[e.0], states[e.1], e.2); }
let last = t[t.len() - 1];
println!("weakest link: {} and {} ({:.2})", states[last.0], states[last.1], last.2);
nb::emit("tree", &tree); nb::emit("states", &states); nb::emit("murder", &df.to_matrix(Some(&["murder"]))?.col(0));'''), py(NET + '''
draw(rs["tree"], len(rs["states"]), np.minimum(rs["murder"], 12), 60, dict(enumerate(rs["states"])), title="Colour: murder rate")''')],
     ["Cut the three longest links. The tree falls into four clusters: this is single-linkage clustering.", "Standardisation matters here. Why?"])
for slug, title, fn, call, what, good, bad, st, tr in [
    ("louvain", "Louvain communities", "louvain", "louvain(&g, 0)", "Moves nodes between groups as long as that puts more links inside groups than chance would, then treats groups as nodes and repeats.", "you want communities in a large network without choosing their number.", "communities are very small: they may be swallowed by larger ones.", [("seed", "Order in which nodes are visited.")], ["Louvain finds more than two groups. Are they subgroups of the two real clubs?", "Try other seeds. Is the result stable?"]),
    ("label_propagation", "Label propagation communities", "label_propagation", "label_propagation(&g, 100, @SEED@)", "Everyone starts with their own label and keeps adopting the most common label among their neighbours, until the labels settle.", "the network is huge and speed matters most.", "you need stable results: ties are broken at random.", [("max_iter", "Round limit."), ("seed", "Order and tie-breaking.")], ["Run seeds 0 to 9 and count the groups each time.", "Compare the modularity with Louvain."]),
]:
    book(GR, slug, title, "dsml::graph::community::" + fn, what, good, bad, "karate", [md("## Can we predict how the club split?\n\nThe algorithm sees only friendships, not the later split."), rs(fill(GU, U="community::{%s, modularity}" % fn) + KARATE + CLUB + '''let labels = %s;
let groups = labels.iter().collect::<std::collections::BTreeSet<_>>().len();
println!("{groups} communities, modularity {:.3} (0 = no better than chance; the real split scores {:.3})", modularity(&g, &labels), modularity(&g, &club));
for k in labels.iter().collect::<std::collections::BTreeSet<_>>() {
    let m: Vec<usize> = (0..34).filter(|&i| labels[i] == *k).collect();
    println!("group {k}: {} members, {} of them stayed with Mr. Hi", m.len(), m.iter().filter(|&&i| club[i] == 0).count());
}
nb::emit("labels", &labels); nb::emit("club", &club); nb::emit("edges", &edges);''' % call.replace("@SEED@", "3")), py(NET + '''
draw(rs["edges"], 34, rs["labels"], 260, {i: "Hi" if c == 0 else "Off" for i, c in enumerate(rs["club"])}, cmap="tab10", title="Colour: community found. Text: the side each member really chose")''')], tr, st)
book(GR, "link_prediction", "Link prediction", "dsml::graph::link::{adamic_adar, jaccard, common_neighbors, predict_links}", "Scores pairs that are not linked yet by the friends they share. Adamic–Adar gives more credit for shared friends who have few other friends.", "you suggest friends, products or missing links.", "new nodes have no links yet.", "lesmis",
     [md("## Hide some links and guess them back"), rs(fill(GU, U="link::{adamic_adar, common_neighbors, jaccard, preferential_attachment}") + fill(LESMIS, W="1.0") + '''let mut order: Vec<usize> = (0..edges.len()).collect();
Rng::new(0).shuffle(&mut order);
let (hidden, kept) = order.split_at(50);
let part = Graph::from_edges(g.n(), false, &kept.iter().map(|&i| edges[i]).collect::<Vec<_>>())?;
let truth: std::collections::HashSet<(usize, usize)> = hidden.iter().map(|&i| (edges[i].0.min(edges[i].1), edges[i].0.max(edges[i].1))).collect();
let mut out = vec![];
let methods: [(&str, fn(&Graph, usize, usize) -> f64); 4] = [("common neighbours", common_neighbors), ("Jaccard", jaccard), ("Adamic-Adar", adamic_adar), ("preferential attachment", preferential_attachment)];
for (name, f) in methods {
    let guesses = dsml::graph::link::predict_links(&part, 50, f);
    let hits = guesses.iter().filter(|(u, v, _)| truth.contains(&(*u.min(v), *u.max(v)))).count();
    println!("{name:<24} {hits} of its top 50 guesses are hidden links");
    out.push((name.to_string(), hits));
}
println!("random guessing would find about {:.1}", 50.0 * 50.0 / (77.0 * 76.0 / 2.0 - 204.0));
for (u, v, s) in dsml::graph::link::predict_links(&g, 4, adamic_adar) { println!("never share a chapter, but should know each other: {} and {} ({s:.2})", names[u], names[v]); }
let _ = id;
nb::emit("out", &out);'''), py('''
n, h = zip(*rs["out"]); plt.barh(n, h); plt.gca().invert_yaxis(); plt.xlabel("hidden links found in the top 50"); plt.tight_layout(); plt.show()''')],
     ["Hide 150 links. Which method suffers most?", "Repeat with several shuffles before you declare a winner."], [("k", "Number of guesses."), ("score", "The scoring rule.")])
book(GR, "deepwalk", "DeepWalk embeddings", "dsml::graph::embed::deepwalk", "Takes random walks through the network, treats them as sentences, and runs Word2Vec on them. Every node gets a vector.", "you want to feed nodes to an ordinary model.", "the network is tiny, or node attributes matter more than links.", "karate",
     [md("## Members as points"), rs(fill(GU, U="embed::deepwalk") + KARATE + CLUB + '''let v = deepwalk(&g, 16, 40, 20, 0)?;
let m = Matrix::from_rows(v.iter().map(|r| r.iter().map(|&a| a as f64).collect()).collect())?;
let y: Vec<f64> = club.iter().map(|&c| c as f64).collect();
let cv = cross_val_score(dsml::make_estimator("LogisticRegression", &Params::new())?.as_ref(), &m, &y, 5, "accuracy")?;
println!("side of each member predicted from its vector: accuracy {:.2} (5-fold)", cv.iter().sum::<f64>() / 5.0);
nb::emit("z", &dsml::learn::decomposition::PCA::new(2).fit_transform(&m, None)?.to_rows()); nb::emit("club", &club);'''), py('''
z = np.array(rs["z"]); plt.scatter(*z.T, c=rs["club"], cmap="coolwarm", s=90); [plt.text(a, b, i, fontsize=8) for i, (a, b) in enumerate(z)]; plt.title("Colour: the side each member chose"); plt.tight_layout(); plt.show()''')],
     ["Which members sit between the two groups? Look them up in the network drawing.", "Use very short walks (length 3)."], [("dim", "Length of the vectors."), ("per_node", "Walks per node."), ("walk_len", "Steps per walk.")])
book(GR, "graph_convolutional_network", "Graph convolutional network (GCN)", "dsml::graph::embed::Gcn", "A neural network in which every node mixes its own features with those of its neighbours. Two layers let information travel two steps.", "nodes have features *and* links, and only some are labelled.", "links are noise, or neighbours tend to be different.", "karate",
     [md("## Two labels are enough\n\nWe reveal the side of only two people: the instructor (0) and the officer (33). The network must work out the other 32."), rs(fill(GU, U="embed::Gcn") + KARATE + CLUB + '''let features: Vec<f32> = (0..34 * 34).map(|i| (i / 34 == i % 34) as u8 as f32).collect(); // each member is only "itself"
let labels: Vec<Option<usize>> = (0..34).map(|i| if i == 0 || i == 33 { Some(club[i]) } else { None }).collect();
let mut gcn = Gcn::new(&g, &features, 34, 16, 2, 0)?;
let loss = gcn.fit(&labels, 200, 0.01);
let pred = gcn.predict();
let right = (0..34).filter(|&i| i != 0 && i != 33 && pred[i] == club[i]).count();
println!("loss {:.3} -> {:.3}; {right} of 32 unknown members predicted correctly", loss[0], loss[loss.len() - 1]);
println!("wrong about members {:?}", (0..34).filter(|&i| pred[i] != club[i]).collect::<Vec<_>>());
nb::emit("loss", &loss); nb::emit("pred", &pred); nb::emit("club", &club); nb::emit("edges", &edges);'''), py(NET + '''
wrong = {i: "wrong" for i in range(34) if rs["pred"][i] != rs["club"][i]}; draw(rs["edges"], 34, rs["pred"], 220, {**wrong, 0: "instructor", 33: "officer"}, cmap="coolwarm", title="Predicted sides, from two known members")''')],
     ["Reveal two more members. Which ones help most?", "Train for 1,000 epochs. Does it over-fit with two labels?"], [("hidden", "Size of the middle layer."), ("epochs", "Training steps."), ("lr", "Step size.")])
book(GR, "bfs_and_components", "Breadth-first search and connected components", "dsml::graph::graph::Graph::{bfs, dfs, hop_distances, connected_components}", "Breadth-first search visits a network ring by ring: first direct neighbours, then their neighbours. Repeated from every unvisited node, it finds the separate parts.", "all links count the same and you need the fewest steps.", "links have different costs (Dijkstra).", "lesmis",
     [md("## Rings around Valjean, and what happens without him"), rs(USES + "use dsml::graph::graph::Graph;\n\n" + fill(LESMIS, W="1.0") + '''let v = id("Valjean");
let hops = g.hop_distances(v);
for d in 0..=*hops.iter().filter(|h| **h != usize::MAX).max().unwrap() { println!("{d} steps away: {} characters", hops.iter().filter(|h| **h == d).count()); }
println!("first visited: {}", g.bfs(v)[1..7].iter().map(|&i| names[i].as_str()).collect::<Vec<_>>().join(", "));
let count = |g: &Graph| g.connected_components().iter().collect::<std::collections::BTreeSet<_>>().len();
println!("separate parts in the whole network: {}", count(&g));
let without = Graph::from_edges(g.n(), false, &edges.iter().filter(|e| e.0 != v && e.1 != v).cloned().collect::<Vec<_>>())?;
println!("separate parts when Valjean is removed: {}", count(&without) - 1); // Valjean himself is now one part
nb::emit("hops", &hops); nb::emit("names", &names); nb::emit("edges", &edges);'''), py(NET + '''
h = np.array(rs["hops"]); draw(rs["edges"], len(h), h, 120, {i: rs["names"][i] for i in np.where(h <= 0)[0]}, cmap="viridis_r", title="Colour: steps from Valjean (yellow = near)")''')],
     ["Use `dfs` instead of `bfs` and compare the order of visits.", "Which other character splits the network when removed?"])

# ================================ 20 probabilistic ================================
book(PR, "hidden_markov_model", "Hidden Markov model", "dsml::probabilistic::hmm::Hmm", "Assumes that a system switches between hidden states, and that each state produces typical observations. It learns both and recovers the most likely sequence of states.", "observations come in phases: speech sounds, machine states, market moods.", "the present depends on the distant past: the model remembers only the current state.", "macrodata",
     [md("## Hidden phases of the US economy\n\nWe reduce each quarter to one of three observations: unemployment fell, stayed about the same, or rose. The model never hears the word \"recession\"."), rs(USES + "use dsml::probabilistic::hmm::Hmm;\n\n" + col("macrodata", "unemp") + '''let obs: Vec<usize> = y.windows(2).map(|w| { let d = w[1] - w[0]; if d < -0.05 { 0 } else if d > 0.15 { 2 } else { 1 } }).collect();
// EM finds the nearest good solution, so try several starts and keep the best
let mut best: Option<(f64, Hmm)> = None;
for seed in 0..10 {
    let mut h = Hmm::random(2, 3, seed);
    let ll = *h.fit(&[obs.clone()], 200)?.last().unwrap();
    if best.as_ref().map(|b| ll > b.0).unwrap_or(true) { best = Some((ll, h)); }
}
let (ll, hmm) = best.unwrap();
println!("log-likelihood {ll:.1}");
let bad = if hmm.emit[0][2] > hmm.emit[1][2] { 0 } else { 1 }; // the state in which unemployment tends to rise
for (s, name) in [(1 - bad, "calm"), (bad, "trouble")] {
    println!("{name:<8} fell {:.0}%, steady {:.0}%, rose {:.0}%; lasts {:.0} quarters on average", 100.0 * hmm.emit[s][0], 100.0 * hmm.emit[s][1], 100.0 * hmm.emit[s][2], 1.0 / (1.0 - hmm.trans[s][s]));
}
let path = hmm.viterbi(&obs)?;
let p: Vec<f64> = hmm.posterior(&obs)?.iter().map(|r| r[bad]).collect();
nb::emit("y", &y[1..].to_vec()); nb::emit("state", &path.iter().map(|&s| (s == bad) as u8).collect::<Vec<_>>()); nb::emit("p", &p);'''), py('''
x = 1959.25 + np.arange(len(rs["y"])) / 4; plt.plot(x, rs["y"], color="black"); plt.fill_between(x, 0, 12, where=np.array(rs["state"]) == 1, step="mid", alpha=0.25, color="#c44e52", label="hidden state: trouble"); plt.ylim(3, 12); plt.ylabel("unemployment %"); plt.legend(); plt.tight_layout(); plt.show()''')],
     ["Compare the shaded phases with the official US recessions (1960, 1970, 1974, 1980–82, 1990, 2001, 2008).", "Allow three hidden states."], [("n", "Number of hidden states."), ("m", "Number of different observations."), ("iters", "Learning rounds.")])
book(PR, "kalman_filter", "Kalman filter", "dsml::probabilistic::kalman::KalmanFilter", "Tracks a hidden value through noisy measurements. At each step it predicts, compares with the new measurement, and settles in between, trusting whichever is more reliable.", "you follow something that moves: position, temperature, demand.", "the system is strongly non-linear or jumps.", "nile",
     [md("## The river's true level\n\nWe assume a hidden level that drifts slowly, measured with a lot of noise."), rs(USES + "use dsml::probabilistic::kalman::KalmanFilter;\n\n" + col("nile", "volume") + '''let one = |v: f64| Matrix::from_slices(&[&[v]]).unwrap();
let make = |drift: f64, noise: f64| KalmanFilter { f: one(1.0), h: one(1.0), q: one(drift), r: one(noise), x0: vec![y[0]], p0: one(1e7) };
let zs: Vec<Vec<f64>> = y.iter().map(|v| vec![*v]).collect();
// choose drift and noise by maximum likelihood on a grid
let mut best = (f64::MIN, 0.0, 0.0);
for i in 0..30 { for j in 0..30 {
    let (q, r) = (10f64.powf(1.0 + 0.1 * i as f64), 10f64.powf(3.0 + 0.05 * j as f64));
    let ll = make(q, r).filter(&zs)?.log_likelihood;
    if ll > best.0 { best = (ll, q, r); }
} }
println!("best fit: yearly drift {:.0}, measurement noise {:.0} (standard deviations)", best.1.sqrt(), best.2.sqrt());
let k = make(best.1, best.2);
let (f, s) = (k.filter(&zs)?, k.smooth(&zs)?);
nb::emit("y", &y); nb::emit("f", &f.means.iter().map(|m| m[0]).collect::<Vec<_>>()); nb::emit("s", &s.means.iter().map(|m| m[0]).collect::<Vec<_>>());
nb::emit("sd", &s.covs.iter().map(|c| c.get(0, 0).sqrt()).collect::<Vec<_>>());'''), py('''
x = 1871 + np.arange(len(rs["y"])); s, sd = np.array(rs["s"]), np.array(rs["sd"]); plt.scatter(x, rs["y"], s=12, color="grey", label="measurements"); plt.plot(x, rs["f"], label="filter (uses the past)"); plt.plot(x, s, lw=2, label="smoother (uses past and future)"); plt.fill_between(x, s - 2 * sd, s + 2 * sd, alpha=0.2); plt.ylabel("flow"); plt.legend(); plt.tight_layout(); plt.show()''')],
     ["Textbooks report a drift of about 38 and a noise of about 123 for this river. How close did we get?", "Make the drift ten times larger. Why does the filter now chase the noise?"], [("f", "How the hidden state moves."), ("h", "How it is measured."), ("q", "How much it drifts."), ("r", "How noisy the measurement is.")])
SPAM = SMS + '''let has = |d: &str, w: &str| d.to_lowercase().split(|c: char| !c.is_alphanumeric()).any(|t| t == w);
'''
book(PR, "bayesian_ab_test", "Bayesian A/B test", "dsml::probabilistic::bayes::ab_test", "Compares two success rates and answers directly: how likely is B better than A, and by how much?", "you compare two versions and want a statement people understand.", "groups were not chosen at random: no formula can repair that.", "sms",
     [md("## Do messages with the word \"free\" mention money more often?\n\nVersion A: messages without *free*. Version B: messages with *free*. \"Success\" means that the message contains a pound sign. This is found data and not an experiment, so we learn about association only."), rs("use dsml::prelude::*;\nuse dsml::probabilistic::bayes::ab_test;\n\n" + SPAM + '''let (mut a, mut b) = ((0u64, 0u64), (0u64, 0u64));
let mut path = vec![];
for d in &docs {
    let hit = d.contains('£') as u64;
    if has(d, "free") { b.0 += hit; b.1 += 1; } else { a.0 += hit; a.1 += 1; }
    if (a.1 + b.1) % 100 == 0 && a.1 > 0 && b.1 > 0 { path.push((a.1 + b.1, ab_test(a.0, a.1, b.0, b.1, 4000, 0).prob_b_better)); }
}
println!("A: {} of {} ({:.1}%)   B: {} of {} ({:.1}%)", a.0, a.1, 100.0 * a.0 as f64 / a.1 as f64, b.0, b.1, 100.0 * b.0 as f64 / b.1 as f64);
let r = ab_test(a.0, a.1, b.0, b.1, 50_000, 0);
println!("probability that B's rate is higher: {:.4}", r.prob_b_better);
println!("difference between {:.1} and {:.1} percentage points (95%)", 100.0 * r.diff_ci.0, 100.0 * r.diff_ci.1);
nb::emit("path", &path);'''), py('''
n, p = zip(*rs["path"]); plt.plot(n, p); plt.axhline(0.95, ls="--", color="k", lw=0.8); plt.xlabel("messages seen"); plt.ylabel("P(B better)"); plt.title("Certainty grows with data"); plt.tight_layout(); plt.show()''')],
     ["Compare two words that hardly differ, such as *call* and *text*.", "Why is it dangerous to stop an experiment the first time the line crosses 0.95?"], [("conv_a, n_a", "Successes and trials of A."), ("draws", "Random draws used to compute the answer.")])
POST = USES + "use dsml::probabilistic::mcmc::{effective_sample_size, r_hat, @FN@};\n\n" + col("nile", "volume") + '''// model: the flow has one average before a change year and another after it
let year = @YEAR@usize;
let (before, after) = y.split_at(year - 1871);
let ll = |v: &[f64], m: f64, ls: f64| -> f64 { v.iter().map(|x| -ls - 0.5 * ((x / 100.0 - m) / ls.exp()).powi(2)).sum() };
// unknowns: average before, average after (in hundreds), log of the noise; weak priors
let log_p = |p: &[f64]| ll(before, p[0], p[2]) + ll(after, p[1], p[2]) - 0.5 * ((p[0] - 9.0) / 5.0).powi(2) - 0.5 * ((p[1] - 9.0) / 5.0).powi(2) - 0.5 * p[2] * p[2];
'''
MPLOT = '''
c = np.array(rs["chain"]); fig, ax = plt.subplots(1, 2, figsize=(11, 3.4)); ax[0].plot(c[:, 0] * 100, lw=0.4, label="before"); ax[0].plot(c[:, 1] * 100, lw=0.4, label="after"); ax[0].set_xlabel("step"); ax[0].set_ylabel("average flow"); ax[0].legend()
ax[1].hist((c[:, 0] - c[:, 1]) * 100, 60, density=True); ax[1].set_xlabel("drop in average flow"); ax[1].set_title("What we believe after seeing the data"); plt.tight_layout(); plt.show()'''
DROP = '''let main = &chains[0];
let mut drop: Vec<f64> = main.iter().map(|p| 100.0 * (p[0] - p[1])).collect();
let ess = effective_sample_size(&drop);
let rh = r_hat(&chains.iter().map(|c| c.iter().map(|p| p[0] - p[1]).collect::<Vec<f64>>()).collect::<Vec<_>>());
nb::emit("chain", &main.iter().map(|p| (p[0], p[1])).collect::<Vec<_>>());
drop.sort_by(f64::total_cmp);
println!("the flow dropped by {:.0}, 95% sure between {:.0} and {:.0}", drop[drop.len() / 2], drop[drop.len() / 40], drop[drop.len() - drop.len() / 40]);
println!("acceptance rate {accept:.2}; {} draws are worth {ess:.0} independent ones; r-hat {rh:.3} (close to 1 = chains agree)", drop.len());'''
book(PR, "metropolis_hastings", "Metropolis–Hastings sampling", "dsml::probabilistic::mcmc::metropolis_hastings", "Explores a probability distribution by random steps: moves to more likely places are always accepted, moves to less likely ones sometimes. The visited points show what is plausible.", "you can write down how likely the parameters are but cannot solve the maths.", "there are many parameters: random steps become hopeless (use HMC).", "nile",
     [md("## By how much did the Nile drop?"), rs(fill(POST, FN="metropolis_hastings", YEAR="1899") + '''let mut chains = vec![];
let mut accept = 0.0;
for seed in 0..4 { let (c, a) = metropolis_hastings(log_p, &[9.0, 9.0, 0.0], 0.15, 20_000, 2_000, seed); accept = a; chains.push(c); }
''' + DROP), py(MPLOT)], ["Use a step of 0.01 and of 3.0. Watch the acceptance rate and the number of independent draws.", "Move the change year to 1920. Does the estimated drop shrink?"], [("step", "Size of the random steps. Aim for 20–50% acceptance."), ("n", "Number of steps."), ("burn", "Early steps to throw away.")])
book(PR, "hamiltonian_monte_carlo", "Hamiltonian Monte Carlo (HMC)", "dsml::probabilistic::mcmc::hmc", "Samples like a ball rolling over the landscape of probabilities. It uses the slope to travel far without being rejected, so each draw tells more.", "there are many continuous parameters and you can compute the gradient.", "parameters are discrete, or the gradient is unavailable.", "nile",
     [md("## The same question, with the slope as a guide"), rs(fill(POST, FN="hmc", YEAR="1899") + '''let grad = |p: &[f64]| {
    let s2 = (2.0 * p[2]).exp();
    let part = |v: &[f64], m: f64| v.iter().fold((0.0, 0.0), |a, x| { let d = x / 100.0 - m; (a.0 + d / s2, a.1 - 1.0 + d * d / s2) });
    let (a, b) = (part(before, p[0]), part(after, p[1]));
    vec![a.0 - (p[0] - 9.0) / 25.0, b.0 - (p[1] - 9.0) / 25.0, a.1 + b.1 - p[2]]
};
let mut chains = vec![];
let mut accept = 0.0;
for seed in 0..4 { let (c, a) = hmc(log_p, grad, &[9.0, 9.0, 0.0], 0.08, 12, 4_000, 500, seed); accept = a; chains.push(c); }
''' + DROP), py(MPLOT)], ["Compare \"independent draws per step\" with the Metropolis–Hastings notebook.", "Raise `eps` to 0.5. When does the acceptance rate collapse?"], [("eps", "Length of one rolling step."), ("leapfrog", "Rolling steps per draw."), ("n / burn", "Draws to make and to throw away.")])
book(PR, "conformal_classification", "Conformal prediction for classification", "dsml::probabilistic::conformal::ConformalClassifier", "Wraps any classifier and returns a *set* of answers that contains the true one with a chosen probability. Easy cases get one label, hard ones several.", "a wrong single answer is costly and \"it is 4 or 9\" is useful.", "new data differs from the calibration data: the promise then no longer holds.", "digits",
     [md("## Honest answers for unclear digits\n\nWe deliberately use a small, weak forest, so that some digits are unclear."), rs(USES + "use dsml::probabilistic::conformal::ConformalClassifier;\n\n" + load("digits", "digit") + '''let s = train_test_split(&x, &y, 0.6, true, Some(0))?;
let c = train_test_split(&s.x_test, &s.y_test, 0.5, true, Some(1))?; // half to calibrate, half to test
let mut rows = vec![];
for alpha in [0.01, 0.05, 0.1, 0.2] {
    let mut m = dsml::make_estimator("RandomForestClassifier", &params!{"n_estimators" => 30, "max_depth" => 4, "random_state" => 0})?;
    m.fit(&s.x_train, &s.y_train)?;
    if alpha == 0.01 { println!("the model alone is right {:.0}% of the time", 100.0 * m.score(&c.x_test, &c.y_test)?); }
    let mut conf = ConformalClassifier::new(m, alpha);
    conf.calibrate(&c.x_train, &c.y_train)?;
    let sets = conf.predict_set(&c.x_test)?;
    let cover = sets.iter().zip(&c.y_test).filter(|(s, t)| s.contains(t)).count() as f64 / sets.len() as f64;
    let size = sets.iter().map(|s| s.len()).sum::<usize>() as f64 / sets.len() as f64;
    println!("promised {:.0}%: the set contains the truth {:.1}% of the time, {size:.2} labels on average", 100.0 * (1.0 - alpha), 100.0 * cover);
    rows.push((1.0 - alpha, cover, size));
}
nb::emit("rows", &rows);'''), py('''
p, c, s = zip(*rs["rows"]); fig, ax = plt.subplots(1, 2, figsize=(10, 3.3)); ax[0].plot(p, c, "o-"); ax[0].plot([0.8, 1], [0.8, 1], "k--", lw=1); ax[0].set_xlabel("promised"); ax[0].set_ylabel("measured coverage"); ax[1].plot(p, s, "o-"); ax[1].set_xlabel("promised"); ax[1].set_ylabel("labels per answer"); plt.tight_layout(); plt.show()''')],
     ["Use 300 deep trees. The coverage stays; what happens to the size of the sets?", "What does an empty set tell you?"], [("alpha", "Accepted error rate."), ("calibrate", "Needs rows the model was not trained on.")])
book(PR, "conformal_regression", "Conformal prediction intervals", "dsml::probabilistic::conformal::ConformalRegressor", "Wraps any regression model and adds an interval that contains the true value with a chosen probability, whatever the model and the shape of the errors.", "you must report how wrong a prediction may be.", "you expect narrow intervals for easy cases and wide ones for hard cases: this simple version uses one width for all.", "diabetes",
     [md("## Predictions with a promise"), rs(USES + "use dsml::probabilistic::conformal::ConformalRegressor;\n\n" + load("diabetes", "progression") + '''// average over many random splits, since one test set is small
let mut out = vec![];
for alpha in [0.5, 0.2, 0.1, 0.05] {
    let (mut hit, mut total, mut width) = (0, 0, 0.0);
    for seed in 0..20 {
        let s = train_test_split(&x, &y, 0.5, false, Some(seed))?;
        let c = train_test_split(&s.x_test, &s.y_test, 0.5, false, Some(seed))?;
        let mut m = dsml::make_estimator("Ridge", &Params::new())?;
        m.fit(&s.x_train, &s.y_train)?;
        let mut conf = ConformalRegressor::new(m, alpha);
        conf.calibrate(&c.x_train, &c.y_train)?;
        let iv = conf.predict_interval(&c.x_test)?;
        hit += iv.iter().zip(&c.y_test).filter(|((lo, hi), t)| *lo <= **t && **t <= *hi).count();
        total += iv.len();
        width += (iv[0].1 - iv[0].0) / 20.0;
        if alpha == 0.1 && seed == 0 { nb::emit("iv", &iv); nb::emit("y", &c.y_test); }
    }
    println!("promised {:.0}%: true value inside {:.1}% of the time, interval width {width:.0}", 100.0 * (1.0 - alpha), 100.0 * hit as f64 / total as f64);
    out.push((1.0 - alpha, hit as f64 / total as f64));
}
nb::emit("out", &out);'''), py('''
iv, y = np.array(rs["iv"]), np.array(rs["y"]); o = np.argsort(iv.mean(1)); ok = (iv[:, 0] <= y) & (y <= iv[:, 1])
plt.vlines(range(len(o)), iv[o, 0], iv[o, 1], color="lightsteelblue"); plt.scatter(range(len(o)), y[o], s=14, c=np.where(ok[o], "#4c72b0", "#c44e52"), zorder=3); plt.xlabel("patient, sorted by prediction"); plt.ylabel("progression"); plt.title("90% intervals; red = outside"); plt.tight_layout(); plt.show()''')],
     ["Use a better model. The coverage stays the same: what improves?", "Calibrate on the training rows by mistake. Is the promise still kept?"], [("alpha", "Accepted error rate."), ("calibrate", "Needs rows the model was not trained on.")])

# ================================ 23 statistics ================================
HY = USES + "use dsml::numerical::hypothesis::@FN@;\nuse dsml::numerical::stats::mean;\n\n"
book(ST, "t_test", "t-test", "dsml::numerical::hypothesis::{ttest_ind, ttest_rel, ttest_1samp}", "Asks whether two averages differ by more than chance would explain.", "you compare the averages of two groups.", "groups are small *and* very skewed (use Mann–Whitney), or you run many tests at once.", "nile",
     [md("## Was the Nile lower after 1898?"), rs(fill(HY, FN="ttest_ind") + col("nile", "volume") + '''let (a, b) = y.split_at(1899 - 1871);
let r = ttest_ind(a, b)?;
println!("before: {:.0} ({} years)   after: {:.0} ({} years)", mean(a), a.len(), mean(b), b.len());
println!("t = {:.2}, p = {:.1e}", r.statistic, r.p_value);
println!("{}", if r.significant(0.05) { "chance alone is a poor explanation" } else { "could well be chance" });
// what does chance look like? shuffle the years 2000 times
let mut rng = Rng::new(0);
let mut z = y.clone();
let null: Vec<f64> = (0..2000).map(|_| { rng.shuffle(&mut z); mean(&z[..a.len()]) - mean(&z[a.len()..]) }).collect();
nb::emit("null", &null); nb::emit("real", &(mean(a) - mean(b)));'''), py('''
plt.hist(rs["null"], 50, label="differences in shuffled data"); plt.axvline(rs["real"], color="#c44e52", lw=2, label="real difference"); plt.xlabel("difference in average flow"); plt.legend(); plt.tight_layout(); plt.show()''')],
     ["We chose the year 1899 after looking at the data. Why does that make the p-value too optimistic?", "Use `ttest_rel` to compare January and July temperatures in the El Niño data."], [("p_value", "How often chance alone would give a difference this large."), ("significant(α)", "True when the p-value is below α.")])
book(ST, "anova", "One-way ANOVA", "dsml::numerical::hypothesis::f_oneway", "Compares the averages of three or more groups with a single test: is the spread *between* groups large compared with the spread *inside* them?", "you have several groups.", "you need to know *which* groups differ: ANOVA only says that some do.", "iris",
     [md("## Which petal and sepal measurements differ between species?"), rs(fill(HY, FN="f_oneway") + load("iris", "species") + '''let names = features.names();
let group = |j: usize, k: f64| (0..y.len()).filter(|&i| y[i] == k).map(|i| x.get(i, j)).collect::<Vec<f64>>();
let mut f = vec![];
for (j, n) in names.iter().enumerate() {
    let (a, b, c) = (group(j, 0.0), group(j, 1.0), group(j, 2.0));
    let r = f_oneway(&[&a, &b, &c])?;
    println!("{n:<13} averages {:.2} / {:.2} / {:.2}   F = {:>6.0}   p = {:.1e}", mean(&a), mean(&b), mean(&c), r.statistic, r.p_value);
    f.push((n.clone(), r.statistic));
}
nb::emit("f", &f);'''), py('''
fig, ax = plt.subplots(1, 4, figsize=(12, 3))
for a, (n, f) in zip(ax, rs["f"]): a.boxplot([df[df.species == s][n] for s in df.species.unique()], tick_labels=[s[:4] for s in df.species.unique()]); a.set_title(f"{n}\\nF = {f:.0f}")
plt.tight_layout(); plt.show()''')], ["Which single measurement would you use to tell species apart?", "F scores also drive `SelectKBest`. Check that the order agrees."])
book(ST, "chi_square_test", "Chi-square test", "dsml::numerical::hypothesis::{chi2_contingency, chisquare}", "Compares counts in a table with the counts you would expect if rows and columns had nothing to do with each other.", "both variables are categories.", "expected counts are below about 5.", "anes96",
     [md("## Is education related to the vote?"), rs(fill(HY, FN="chi2_contingency").replace("use dsml::numerical::stats::mean;\n", "") + load("anes96", "vote", ["educ"]) + '''let mut table = vec![vec![0.0; 7]; 2];
for i in 0..y.len() { table[y[i] as usize][x.get(i, 0) as usize - 1] += 1.0; }
let r = chi2_contingency(&table)?;
println!("chi-square {:.1} with {:.0} degrees of freedom, p = {:.1e}", r.statistic, r.df.unwrap_or_default(), r.p_value);
for k in 0..7 { let n = table[0][k] + table[1][k]; println!("education level {}: {:>3} voters, {:.0}% for Dole", k + 1, n, 100.0 * table[1][k] / n); }
nb::emit("table", &table);'''), py('''
t = np.array(rs["table"]); s = t / t.sum(0); plt.bar(range(1, 8), s[1], label="Dole"); plt.bar(range(1, 8), s[0], bottom=s[1], label="Clinton"); plt.axhline(t[1].sum() / t.sum(), ls="--", color="k", label="overall share"); plt.xlabel("education level (1 = grade school, 7 = master's degree)"); plt.ylabel("share"); plt.legend(loc="lower right"); plt.tight_layout(); plt.show()''')],
     ["The p-value lies above the usual 0.05, so chance remains a possible explanation. Does that prove that education does not matter?", "Test `PID` against the vote. How much larger is the statistic?"])
book(ST, "kolmogorov_smirnov_test", "Kolmogorov–Smirnov test", "dsml::numerical::hypothesis::ks_2samp", "Compares two whole distributions, not only their averages, by the largest gap between their cumulative curves.", "you ask \"do these samples come from the same source?\", for example when checking for data drift.", "you only care about the average, or the data has many equal values.", "macrodata",
     [md("## Did inflation behave differently before and after 1985?"), rs(fill(HY, FN="ks_2samp") + '''let m = read_csv("../data/macrodata.csv", &CsvOptions::default())?.to_matrix(Some(&["year", "infl"]))?;
let part = |f: &dyn Fn(f64) -> bool| (0..m.nrows()).filter(|&i| f(m.get(i, 0))).map(|i| m.get(i, 1)).collect::<Vec<f64>>();
let (a, b) = (part(&|y| y < 1985.0), part(&|y| y >= 1985.0));
let r = ks_2samp(&a, &b)?;
println!("average inflation {:.1}% before 1985, {:.1}% after", mean(&a), mean(&b));
println!("largest gap between the curves {:.2}, p = {:.1e}", r.statistic, r.p_value);
nb::emit("a", &a); nb::emit("b", &b);'''), py('''
for k, l in [("a", "before 1985"), ("b", "1985 and later")]: v = np.sort(rs[k]); plt.step(v, np.arange(1, len(v) + 1) / len(v), label=l)
plt.xlabel("inflation %"); plt.ylabel("share of quarters at or below"); plt.legend(); plt.tight_layout(); plt.show()''')],
     ["Neighbouring quarters resemble each other, so they are not independent. What does that do to the p-value?", "Find two decades with the same average but different curves."])
book(ST, "mann_whitney_test", "Mann–Whitney U test", "dsml::numerical::hypothesis::mann_whitney_u", "Compares two groups by *ranks*: if you pick one value from each, how often is the first larger? Outliers and odd shapes do not matter.", "data is skewed, has outliers, or is only an order.", "you need the size of the difference in the original unit.", "strikes",
     [md("## Do strikes last longer in bad times?\n\nStrike durations are very skewed: most are short and a few drag on for months."), rs(fill(HY, FN="{mann_whitney_u, ttest_ind}") + '''let m = read_csv("../data/strikes.csv", &CsvOptions::default())?.to_matrix(Some(&["duration", "iprod"]))?;
let part = |good: bool| (0..m.nrows()).filter(|&i| (m.get(i, 1) > 0.0) == good).map(|i| m.get(i, 0)).collect::<Vec<f64>>();
let (bad, good) = (part(false), part(true));
let r = mann_whitney_u(&bad, &good)?;
println!("average duration: {:.0} days when production was below trend, {:.0} days when above ({} and {} strikes)", mean(&bad), mean(&good), bad.len(), good.len());
let wins = bad.iter().map(|a| good.iter().map(|b| if a > b { 1.0 } else if a == b { 0.5 } else { 0.0 }).sum::<f64>()).sum::<f64>() / (bad.len() * good.len()) as f64;
println!("a strike in bad times is the longer one in {:.0}% of all pairs", 100.0 * wins);
println!("Mann-Whitney p = {:.3}, t-test p = {:.3}", r.p_value, ttest_ind(&bad, &good)?.p_value);
nb::emit("bad", &bad); nb::emit("good", &good);'''), py('''
plt.figure(figsize=(7, 2.8)); plt.boxplot([rs["bad"], rs["good"]], tick_labels=["below trend", "above trend"], orientation="horizontal"); plt.xlabel("strike duration (days)"); plt.tight_layout(); plt.show()''')],
     ["Multiply the longest strike by 100 and repeat both tests. Which one hardly reacts?", "Is the evidence here strong, weak or absent? Write one honest sentence."])
book(ST, "svd_image_compression", "Singular value decomposition (SVD)", "dsml::numerical::linalg::svd", "Splits any table into simple layers, ordered from most to least important. Keeping the first few layers gives the best possible approximation of that size.", "you compress, denoise or analyse a matrix. PCA and recommender systems are built on it.", "structure is not made of rows and columns (for photos, JPEG is far better).", "camera",
     [md("## A photograph from a few layers"), rs('''use dsml::prelude::*;
use dsml::{numerical::linalg::svd, vision::png::decode_png};

let img = decode_png(&std::fs::read("../data/camera.png")?)?.to_grayscale();
let a = Matrix::from_fn(img.height, img.width, |y, x| img.get(x, y, 0) as f64);
let d = svd(&a)?;
for k in [5, 20, 60] {
    let b = Matrix::from_fn(a.nrows(), a.ncols(), |i, j| (0..k).map(|l| d.u.get(i, l) * d.s[l] * d.vt.get(l, j)).sum());
    let err = Matrix::from_fn(a.nrows(), a.ncols(), |i, j| a.get(i, j) - b.get(i, j)).frobenius_norm() / a.frobenius_norm();
    println!("{k:>3} layers: {:.0}% of the numbers, error {:.1}%", 100.0 * (k * (a.nrows() + a.ncols() + 1)) as f64 / a.len() as f64, 100.0 * err);
    nb::emit(&format!("k{k}"), &b.to_rows());
}
nb::emit("a", &a.to_rows()); nb::emit("s", &d.s);'''), py('''
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
for x, k, t in zip(ax, ["a", "k5", "k20", "k60"], ["original", "5 layers", "20 layers", "60 layers"]): x.imshow(rs[k], cmap="gray", vmin=0, vmax=1); x.set_title(t); x.axis("off")
plt.figure(figsize=(6, 2.6)); plt.semilogy(rs["s"]); plt.xlabel("layer"); plt.ylabel("importance"); plt.tight_layout(); plt.show()''')],
     ["How many layers until you cannot see a difference?", "Try the `brick` texture. Regular patterns need fewer layers: why?"])
book(ST, "fast_fourier_transform", "Fast Fourier transform (FFT)", "dsml::numerical::fft::{fft, ifft, rfft, power_spectrum}", "Rewrites a signal as a sum of waves and tells you how strong each frequency is.", "you look for cycles or filter by frequency.", "the frequency changes over time (use a spectrogram).", "sunspots",
     [md("## The rhythm of the sun"), rs(USES + "use dsml::numerical::fft::{fft, ifft, Complex};\n\n" + col("sunspots", "sunactivity") + '''let n = y.len();
let m = y.iter().sum::<f64>() / n as f64;
let z: Vec<Complex> = y.iter().map(|v| Complex { re: v - m, im: 0.0 }).collect();
let f = fft(&z);
let power: Vec<f64> = f[..n / 2].iter().map(|c| c.norm_sqr()).collect();
let mut order: Vec<usize> = (1..n / 2).collect();
order.sort_by(|&a, &b| power[b].total_cmp(&power[a]));
println!("strongest cycles: {}", order[..4].iter().map(|&k| format!("{:.1} years", n as f64 / k as f64)).collect::<Vec<_>>().join(", "));
// rebuild the signal from its 12 strongest waves only
let mut g: Vec<Complex> = vec![Complex { re: 0.0, im: 0.0 }; n];
for &k in &order[..12] { g[k] = f[k]; g[n - k] = f[n - k]; }
let back: Vec<f64> = ifft(&g).iter().map(|c| c.re + m).collect();
println!("12 waves explain {:.0}% of the variation", 100.0 * dsml::evaluation::regression::r2_score(&y, &back)?);
nb::emit("power", &power); nb::emit("n", &n); nb::emit("y", &y); nb::emit("back", &back);'''), py('''
p = np.array(rs["power"]); per = rs["n"] / np.arange(1, len(p)); fig, ax = plt.subplots(1, 2, figsize=(12, 3.3)); ax[0].plot(per, p[1:]); ax[0].set_xlim(2, 40); ax[0].set_xlabel("length of the cycle (years)"); ax[0].set_ylabel("strength")
x = 1700 + np.arange(rs["n"]); ax[1].plot(x, rs["y"], color="lightgrey", label="data"); ax[1].plot(x, rs["back"], lw=1, label="12 strongest waves"); ax[1].legend(); plt.tight_layout(); plt.show()''')],
     ["Find the yearly cycle in the CO2 data. Remove the trend first.", "Compare the main cycle with the autocorrelation notebook."])
book(ST, "lbfgs_optimizer", "L-BFGS optimisation", "dsml::numerical::optimize::{lbfgs, gradient_descent}", "Finds the lowest point of a smooth function. It remembers its last few steps to guess the curvature, so it needs far fewer steps than plain gradient descent.", "the function is smooth and you can compute its gradient on all data at once.", "gradients are noisy, as in mini-batch deep learning (use Adam).", "engel",
     [md("## Fit a curve by hand\n\nEngel's law says that food spending grows more slowly than income. We fit `food = a · income^b` by minimising the squared error of the logarithms."), rs(USES + '''use dsml::numerical::optimize::{gradient_descent, lbfgs};

let m = read_csv("../data/engel.csv", &CsvOptions::default())?.to_matrix(Some(&["income", "foodexp"]))?;
let (lx, ly): (Vec<f64>, Vec<f64>) = m.rows_iter().map(|r| (r[0].ln(), r[1].ln())).unzip();
let n = lx.len() as f64;
let calls = std::cell::Cell::new(0);
// value and gradient
let f = |p: &[f64]| {
    calls.set(calls.get() + 1);
    let (mut v, mut g) = (0.0, vec![0.0, 0.0]);
    for (x, y) in lx.iter().zip(&ly) { let e = p[0] + p[1] * x - y; v += e * e / n; g[0] += 2.0 * e / n; g[1] += 2.0 * e * x / n; }
    (v, g)
};
let mut best = vec![];
for name in ["L-BFGS", "gradient descent"] {
    calls.set(0);
    let r = if name == "L-BFGS" { lbfgs(f, &[0.0, 0.0], 8, 1e-8, 5000) } else { gradient_descent(f, &[0.0, 0.0], 1e-8, 5000) };
    println!("{name:<17} error {:.6} after {} steps and {} evaluations", r.f, r.iterations, calls.get());
    if name == "L-BFGS" { best = r.x; }
}
println!("food = {:.2} * income^{:.3}: when income doubles, food spending grows by {:.0}%", best[0].exp(), best[1], 100.0 * (2f64.powf(best[1]) - 1.0));
nb::emit("p", &best);'''), py('''
a, b = rs["p"]; x = np.linspace(df.income.min(), df.income.max(), 200); plt.scatter(df.income, df.foodexp, s=10, alpha=0.5); plt.plot(x, np.exp(a) * x ** b, color="#c44e52", lw=2); plt.xlabel("income"); plt.ylabel("food spending"); plt.tight_layout(); plt.show()''')],
     ["Centre `lx` first. How many steps does gradient descent need now, and why?", "`nelder_mead` needs no gradient. Try it."], [("m", "Steps to remember."), ("tol", "Stop when the slope is this small."), ("max_iter", "Step limit.")])
