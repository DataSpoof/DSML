//! Worker for `scripts/bench_domains.py`: runs one DSML job on the data that script writes and prints
//! `{"time_s", "score"}` (plus `"ids"` for retrieval jobs) as JSON. Times cover the operation only.
//!
//! `bench_domains <data-dir> <job>`; the job names and what each score means are listed in the script.
use dsml::core::params::param_grid;
use dsml::core::{Estimator, Matrix, ParamValue, Params, Result, Rng};
use dsml::deep::layers::{sinusoidal_positions, Conv2d, Gru, Linear, Lstm, TransformerBlock};
use dsml::deep::optim::{Adam, Optimizer};
use dsml::deep::params::Bound;
use dsml::deep::train::batches;
use dsml::deep::ParamStore;
use dsml::tensor::{Tape, Tensor, Var};
use std::time::Instant;

struct Data(String);
impl Data {
    fn bytes(&self, name: &str) -> Vec<u8> {
        std::fs::read(format!("{}/{name}", self.0)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }
    fn f64s(&self, name: &str) -> Vec<f64> {
        self.bytes(name)
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")))
            .collect()
    }
    fn f32s(&self, name: &str) -> Vec<f32> {
        self.bytes(name)
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect()
    }
    fn u32s(&self, name: &str) -> Vec<u32> {
        self.bytes(name)
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect()
    }
    fn lines(&self, name: &str) -> Vec<String> {
        String::from_utf8(self.bytes(name))
            .expect("utf-8")
            .lines()
            .map(String::from)
            .collect()
    }
    fn matrix(&self, name: &str, cols: usize) -> Matrix {
        let v = self.f64s(name);
        Matrix::from_vec(v.len() / cols, cols, v).expect("matrix")
    }
    fn graph(&self, name: &str) -> dsml::graph::Graph {
        let raw = self.u32s(&format!("{name}.u32"));
        let w = self.f64s(&format!("{name}_w.f64"));
        let edges: Vec<(usize, usize, f64)> = raw[1..]
            .chunks_exact(2)
            .zip(&w)
            .map(|(e, &w)| (e[0] as usize, e[1] as usize, w))
            .collect();
        dsml::graph::Graph::from_edges(raw[0] as usize, false, &edges).expect("graph")
    }
}

fn rows(m: &Matrix, a: usize, b: usize) -> Matrix {
    m.select_rows(&(a..b).collect::<Vec<_>>())
}

fn emit(time_s: f64, score: f64, ids: Option<&[usize]>) {
    let ids = ids.map_or(String::new(), |v| {
        let s: Vec<String> = v.iter().map(|i| i.to_string()).collect();
        format!(", \"ids\": [{}]", s.join(","))
    });
    println!("{{\"time_s\": {time_s:.6}, \"score\": {score:.9}{ids}}}");
}

/// Run `f` once and return (seconds, result).
fn timed<T>(f: impl FnOnce() -> T) -> (f64, T) {
    let t = Instant::now();
    let r = f();
    (t.elapsed().as_secs_f64(), r)
}

fn mean(v: &[f32]) -> f64 {
    v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64
}

fn smape(a: &[f64], f: &[f64]) -> f64 {
    a.iter()
        .zip(f)
        .map(|(a, f)| 2.0 * (f - a).abs() / (a.abs() + f.abs()))
        .sum::<f64>()
        / a.len() as f64
        * 100.0
}

fn r2(y: &[f64], p: &[f64]) -> f64 {
    let m = y.iter().sum::<f64>() / y.len() as f64;
    let ss: f64 = y.iter().zip(p).map(|(a, b)| (a - b).powi(2)).sum();
    1.0 - ss / y.iter().map(|a| (a - m).powi(2)).sum::<f64>()
}

fn accuracy(y: &[f64], p: &[f64]) -> f64 {
    y.iter().zip(p).filter(|(a, b)| a == b).count() as f64 / y.len() as f64
}

fn branin(x: f64, y: f64) -> f64 {
    use std::f64::consts::PI;
    (y - 5.1 / (4.0 * PI * PI) * x * x + 5.0 / PI * x - 6.0).powi(2)
        + 10.0 * (1.0 - 1.0 / (8.0 * PI)) * x.cos()
        + 10.0
}

fn param_f64(p: &Params, k: &str) -> f64 {
    match p.get(k) {
        Some(ParamValue::Float(v)) => *v,
        Some(ParamValue::Int(v)) => *v as f64,
        v => panic!("{k}: {v:?}"),
    }
}

fn make(name: &str, params: &[(&str, ParamValue)]) -> Box<dyn Estimator> {
    let mut p = Params::new();
    for (k, v) in params {
        p.insert(k.to_string(), v.clone());
    }
    dsml::make_estimator(name, &p).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// Mini-batch Adam + cross-entropy on `[n, sample_shape...]` f32 data; returns (seconds, test accuracy).
#[allow(clippy::too_many_arguments)]
fn train_classifier<F>(
    ps: &mut ParamStore,
    sample_shape: &[usize],
    (xtr, ytr): (&[f32], &[u32]),
    (xte, yte): (&[f32], &[u32]),
    epochs: usize,
    batch: usize,
    lr: f32,
    forward: F,
) -> (f64, f64)
where
    F: for<'t> Fn(&Bound<'t>, Var<'t>) -> Var<'t>,
{
    let per: usize = sample_shape.iter().product();
    let shape = |m: usize| -> Vec<usize> {
        std::iter::once(m)
            .chain(sample_shape.iter().copied())
            .collect()
    };
    let mut rng = Rng::new(0);
    let mut opt = Adam::new(lr);
    let (secs, ()) = timed(|| {
        for _ in 0..epochs {
            for b in batches(ytr.len(), batch, true, &mut rng) {
                let xb: Vec<f32> = b
                    .iter()
                    .flat_map(|&i| xtr[i * per..(i + 1) * per].iter().copied())
                    .collect();
                let yb: Vec<usize> = b.iter().map(|&i| ytr[i] as usize).collect();
                let g = {
                    let tape = Tape::new();
                    let p = ps.bind(&tape);
                    let x = tape.constant(Tensor::new(&shape(b.len()), xb).expect("batch"));
                    let loss = forward(&p, x).cross_entropy(&yb, None);
                    p.grads(&tape.backward(loss))
                };
                opt.step(ps, &g);
            }
        }
    });
    let mut correct = 0;
    for (c, ys) in xte.chunks(1000 * per).zip(yte.chunks(1000)) {
        let tape = Tape::new();
        let p = ps.bind(&tape);
        let logits = forward(
            &p,
            tape.constant(Tensor::new(&shape(ys.len()), c.to_vec()).expect("test")),
        )
        .value();
        let k = logits.data.len() / ys.len();
        for (row, &y) in logits.data.chunks(k).zip(ys) {
            let arg = (0..k)
                .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                .unwrap_or(0);
            correct += usize::from(arg == y as usize);
        }
    }
    (secs, correct as f64 / yte.len() as f64)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let (d, job) = (Data(args[1].clone()), args[2].as_str());
    match job {
        // ------------------------------------------------------------------ time series
        "ARIMA" | "AutoARIMA" => {
            use dsml::timeseries::arima::{auto_arima, Arima};
            let y = d.f64s("ts_arima.f64");
            let (tr, te) = y.split_at(y.len() - 100);
            let (s, m) = timed(|| {
                if job == "ARIMA" {
                    Arima::fit(tr, 2, 1, 1)
                } else {
                    auto_arima(tr, 1, 3, 2)
                }
            });
            emit(s, smape(te, &m?.forecast(100)), None);
        }
        "HoltWinters" => {
            let y = d.f64s("ts_season.f64");
            let (tr, te) = y.split_at(y.len() - 48);
            let (s, m) = timed(|| dsml::timeseries::smoothing::HoltWinters::fit(tr, 24));
            emit(s, smape(te, &m?.forecast(48, tr.len())), None);
        }
        "SeasonalDecompose" => {
            let y = d.f64s("ts_long.f64");
            let (s, dec) = timed(|| dsml::timeseries::decompose::seasonal_decompose(&y, 24));
            let m = dec?
                .seasonal
                .iter()
                .filter(|v| v.is_finite())
                .fold(0.0f64, |a, v| a.max(v.abs()));
            emit(s, m, None);
        }
        "ADF" => {
            let y = d.f64s("ts_long.f64");
            let (s, r) = timed(|| dsml::timeseries::stats::adf(&y[..100_000], 10));
            emit(s, r?.statistic, None);
        }
        "ACF" => {
            let y = d.f64s("ts_long.f64");
            let (s, v) = timed(|| dsml::timeseries::stats::acf(&y, 50));
            emit(s, v[1], None);
        }
        "PACF" => {
            let y = d.f64s("ts_long.f64");
            let (s, v) = timed(|| dsml::timeseries::stats::pacf(&y[..100_000], 20));
            emit(s, v[2], None);
        }
        // ---------------------------------------------------------------- deep learning
        "MLPTrain" => {
            let mut ps = ParamStore::new();
            let mut rng = Rng::new(0);
            let l1 = Linear::new(&mut ps, "l1", 20, 256, &mut rng);
            let l2 = Linear::new(&mut ps, "l2", 256, 256, &mut rng);
            let l3 = Linear::new(&mut ps, "l3", 256, 2, &mut rng);
            let (xtr, ytr, xte, yte) = (
                d.f32s("deep_xtr.f32"),
                d.u32s("deep_ytr.u32"),
                d.f32s("deep_xte.f32"),
                d.u32s("deep_yte.u32"),
            );
            let (s, acc) = train_classifier(
                &mut ps,
                &[20],
                (&xtr, &ytr),
                (&xte, &yte),
                3,
                256,
                1e-3,
                |p, x| l3.forward(p, l2.forward(p, l1.forward(p, x).relu()).relu()),
            );
            emit(s, acc, None);
        }
        "MLPClassifier" => {
            let to_m = |v: Vec<f32>| {
                let n = v.len() / 20;
                Matrix::from_vec(n, 20, v.into_iter().map(f64::from).collect()).expect("matrix")
            };
            let mut xtr = to_m(d.f32s("deep_xtr.f32"));
            xtr = rows(&xtr, 0, 100_000);
            let ytr: Vec<f64> = d.u32s("deep_ytr.u32")[..100_000]
                .iter()
                .map(|&v| v as f64)
                .collect();
            let mut m = dsml::deep::mlp::MLPClassifier::new("100");
            m.config.max_iter = 10;
            m.config.batch_size = 200;
            let (s, r) = timed(|| m.fit(&xtr, &ytr));
            r?;
            let yte: Vec<f64> = d.u32s("deep_yte.u32").iter().map(|&v| v as f64).collect();
            emit(
                s,
                accuracy(&yte, &m.predict(&to_m(d.f32s("deep_xte.f32")))?),
                None,
            );
        }
        "CNNTrain" => {
            let mut ps = ParamStore::new();
            let mut rng = Rng::new(0);
            let c1 = Conv2d::new(&mut ps, "c1", 1, 16, 3, 1, 1, &mut rng);
            let c2 = Conv2d::new(&mut ps, "c2", 16, 32, 3, 1, 1, &mut rng);
            let out = Linear::new(&mut ps, "out", 32, 10, &mut rng);
            let (xtr, ytr, xte, yte) = (
                d.f32s("img_xtr.f32"),
                d.u32s("img_ytr.u32"),
                d.f32s("img_xte.f32"),
                d.u32s("img_yte.u32"),
            );
            let (s, acc) = train_classifier(
                &mut ps,
                &[1, 28, 28],
                (&xtr, &ytr),
                (&xte, &yte),
                2,
                64,
                2e-3,
                |p, x| {
                    let b = x.shape()[0];
                    let h = c1.forward(p, x).relu().max_pool2d(2, 2);
                    let h = c2
                        .forward(p, h)
                        .relu()
                        .global_avg_pool2d()
                        .reshape(&[b, 32]);
                    out.forward(p, h)
                },
            );
            emit(s, acc, None);
        }
        "LSTMTrain" | "GRUTrain" => {
            let mut ps = ParamStore::new();
            let mut rng = Rng::new(0);
            let lstm = Lstm::new(&mut ps, "lstm", 8, 64, &mut rng);
            let gru = Gru::new(&mut ps, "gru", 8, 64, &mut rng);
            let out = Linear::new(&mut ps, "out", 64, 2, &mut rng);
            let is_lstm = job == "LSTMTrain";
            ps.freeze(if is_lstm { "gru" } else { "lstm" }, true);
            let (xtr, ytr, xte, yte) = (
                d.f32s("seq_xtr.f32"),
                d.u32s("seq_ytr.u32"),
                d.f32s("seq_xte.f32"),
                d.u32s("seq_yte.u32"),
            );
            let (s, acc) = train_classifier(
                &mut ps,
                &[50, 8],
                (&xtr, &ytr),
                (&xte, &yte),
                3,
                64,
                3e-3,
                |p, x| {
                    let h = if is_lstm {
                        lstm.forward(p, x).1
                    } else {
                        gru.forward(p, x).1
                    };
                    out.forward(p, h)
                },
            );
            emit(s, acc, None);
        }
        "TransformerTrain" => {
            let mut ps = ParamStore::new();
            let mut rng = Rng::new(0);
            let inp = Linear::new(&mut ps, "inp", 8, 64, &mut rng);
            let blocks: Vec<TransformerBlock> = (0..2)
                .map(|i| TransformerBlock::new(&mut ps, &format!("b{i}"), 64, 4, 4, &mut rng))
                .collect();
            let out = Linear::new(&mut ps, "out", 64, 2, &mut rng);
            let pos = sinusoidal_positions(50, 64);
            let (xtr, ytr, xte, yte) = (
                d.f32s("seq_xtr.f32"),
                d.u32s("seq_ytr.u32"),
                d.f32s("seq_xte.f32"),
                d.u32s("seq_yte.u32"),
            );
            let (s, acc) = train_classifier(
                &mut ps,
                &[50, 8],
                (&xtr, &ytr),
                (&xte, &yte),
                3,
                64,
                1e-3,
                |p, x| {
                    let mut h = inp.forward(p, x).add(x.tape().constant(pos.clone()));
                    for b in &blocks {
                        h = b.forward(p, h, None, None);
                    }
                    out.forward(p, h.mean_axis(1, false))
                },
            );
            emit(s, acc, None);
        }
        "AutogradMatmul" => {
            let mut rng = Rng::new(0);
            let (a, b) = (
                Tensor::randn(&[1024, 1024], 1.0, &mut rng),
                Tensor::randn(&[1024, 1024], 1.0, &mut rng),
            );
            let (s, ()) = timed(|| {
                for _ in 0..10 {
                    let tape = Tape::new();
                    let (va, vb) = (tape.leaf(a.clone()), tape.leaf(b.clone()));
                    let _ = tape.backward(va.matmul(vb).tanh().sum());
                }
            });
            emit(s, 10.0, None);
        }
        "VAETrain" => {
            let x = d.f32s("vae_x.f32");
            let mut m = dsml::generative::vae::Vae::new(32, 128, 8, 0);
            let (s, h) = timed(|| m.fit(&x, 10, 128, 1e-3, 0));
            emit(s, *h?.last().expect("epochs") as f64, None);
        }
        // -------------------------------------------------------------------------- LLM
        "GPTTrain" => {
            use dsml::llm::model::{Gpt, GptConfig, TrainConfig};
            let data: Vec<usize> = d.bytes("gpt.txt").iter().map(|&b| b as usize).collect();
            let cfg = GptConfig {
                vocab_size: 256,
                n_ctx: 64,
                d_model: 128,
                n_layer: 4,
                n_head: 4,
                ff_mult: 4,
                dropout: 0.0,
            };
            let mut m = Gpt::new(cfg, 0);
            let tc = TrainConfig {
                steps: 300,
                batch_size: 16,
                seq_len: 64,
                lr: 3e-3,
                warmup: 20,
                weight_decay: 0.01,
                grad_clip: 1.0,
                seed: 0,
            };
            let (s, losses) = timed(|| m.train(&data, &tc));
            let losses = losses?;
            emit(s, mean(&losses[losses.len() - 20..]), None);
        }
        "GPTGenerate" => {
            use dsml::llm::generate::{generate, SamplerConfig};
            use dsml::llm::model::{Gpt, GptConfig};
            let cfg = GptConfig {
                vocab_size: 256,
                n_ctx: 512,
                d_model: 128,
                n_layer: 4,
                n_head: 4,
                ff_mult: 4,
                dropout: 0.0,
            };
            let m = Gpt::new(cfg, 0);
            let prompt: Vec<usize> = (0..16).collect();
            let mut rng = Rng::new(0);
            let (s, out) = timed(|| generate(&m, &prompt, &SamplerConfig::greedy(256), &mut rng));
            emit(s, out?.len() as f64, None);
        }
        "FlashAttention" => {
            let (q, k, v) = (
                d.f32s("attn_q.f32"),
                d.f32s("attn_k.f32"),
                d.f32s("attn_v.f32"),
            );
            let (s, o) = timed(|| {
                let mut o = vec![];
                for _ in 0..10 {
                    o = dsml::llm::attention::flash_attention(
                        &q, &k, &v, 1024, 1024, 8, 64, true, 64,
                    );
                }
                o
            });
            emit(s / 10.0, mean(&o), None);
        }
        "VectorSearch" => {
            use dsml::llm::rag::{Doc, VectorStore};
            let (db, q) = (d.f32s("vec_db.f32"), d.f32s("vec_q.f32"));
            let mut store = VectorStore::default();
            for (i, v) in db.chunks(128).enumerate() {
                store.add(
                    Doc {
                        id: i.to_string(),
                        text: String::new(),
                        metadata: Default::default(),
                    },
                    v.to_vec(),
                );
            }
            let queries: Vec<Vec<f32>> = q.chunks(128).map(<[f32]>::to_vec).collect();
            let (s, ids) = timed(|| {
                store
                    .search_batch(&queries, 10)
                    .iter()
                    .map(|r| r[0].0)
                    .collect::<Vec<_>>()
            });
            emit(s, 10.0, Some(&ids));
        }
        // -------------------------------------------------------------------------- NLP
        "BPETrain" | "BPEEncode" => {
            let docs = d.lines("docs.txt");
            let (s, bpe) = timed(|| dsml::nlp::subword::Bpe::train(&docs[..20_000], 5000));
            if job == "BPETrain" {
                emit(s, bpe.vocab_size() as f64, None);
            } else {
                let (s, n) = timed(|| bpe.encode_batch(&docs).iter().map(Vec::len).sum::<usize>());
                emit(s, n as f64, None);
            }
        }
        "WordPieceTrain" => {
            let docs = d.lines("docs.txt");
            let (s, wp) = timed(|| dsml::nlp::subword::WordPiece::train(&docs[..20_000], 5000));
            emit(s, wp.vocab.len() as f64, None);
        }
        "Word2Vec" => {
            let docs = d.lines("docs.txt");
            let mut m = dsml::nlp::embeddings::Word2Vec::default();
            (m.dim, m.window, m.negative, m.epochs, m.min_count) = (100, 5, 5, 1, 5);
            // gensim's settings in the reference: 12 workers, default subsampling 1e-3
            (m.workers, m.sample) = (12, 1e-3);
            let (s, r) = timed(|| m.fit(&docs));
            r?;
            emit(s, m.words.len() as f64, None);
        }
        "BM25" => {
            let (docs, qs) = (d.lines("docs.txt"), d.lines("queries.txt"));
            let (s, ids) = timed(|| {
                let bm = dsml::nlp::retrieval::Bm25::new(&docs);
                qs.iter().map(|q| bm.search(q, 1)[0].0).collect::<Vec<_>>()
            });
            emit(s, qs.len() as f64, Some(&ids));
        }
        "LDA" => {
            let docs = d.lines("docs.txt");
            let mut m = dsml::nlp::topics::Lda::new(10);
            let (s, ()) = timed(|| m.fit(&docs[..5_000]));
            emit(s, 10.0, None);
        }
        "CountVectorizer" | "TfidfVectorizer" | "HashingVectorizer" => {
            use dsml::learn::text::{CountVectorizer, HashingVectorizer, TfidfVectorizer};
            let docs = d.lines("docs.txt")[..20_000].to_vec();
            let (s, cols) = match job {
                "CountVectorizer" => {
                    let mut v = CountVectorizer::new();
                    v.max_features = Some(2000);
                    timed(|| v.fit_transform(&docs).map(|m| m.ncols()))
                }
                "TfidfVectorizer" => {
                    let mut v = TfidfVectorizer::new();
                    v.counter.max_features = Some(2000);
                    timed(|| v.fit_transform(&docs).map(|m| m.ncols()))
                }
                _ => {
                    let v = HashingVectorizer::new(1024);
                    timed(|| Ok(v.transform(&docs).ncols()))
                }
            };
            emit(s, cols? as f64, None);
        }
        "TextClassifier" => {
            let (docs, y) = (d.lines("docs.txt"), d.u32s("docs_y.u32"));
            let labels: Vec<String> = y.iter().map(|v| v.to_string()).collect();
            let mut m = dsml::nlp::classify::TextClassifier::default();
            m.vectorizer.counter.max_features = Some(5000);
            let (s, r) = timed(|| m.fit(&docs[..20_000], &labels[..20_000]));
            r?;
            let p = m.predict(&docs[20_000..25_000])?;
            let acc = p
                .iter()
                .zip(&labels[20_000..25_000])
                .filter(|(a, b)| a == b)
                .count() as f64
                / 5000.0;
            emit(s, acc, None);
        }
        // ----------------------------------------------------------------------- vision
        "GaussianBlur"
        | "Sobel"
        | "Otsu"
        | "ConnectedComponents"
        | "HOG"
        | "Harris"
        | "EqualizeHist"
        | "Resize" => {
            use dsml::vision::{detect, features, filter};
            let img = dsml::vision::Image::from_data(2048, 2048, 1, d.f32s("img2k.f32"))?;
            let (s, score) = timed(|| match job {
                "GaussianBlur" => mean(&filter::gaussian_blur(&img, 2.0).data),
                "Sobel" => mean(&filter::sobel(&img).2.data),
                "Otsu" => filter::otsu_threshold(&img) as f64,
                "ConnectedComponents" => {
                    detect::connected_components(&filter::threshold(&img, 0.6)).1 as f64
                }
                "HOG" => features::hog(&img, 8, 9).len() as f64,
                "Harris" => features::harris_corners(&img, 0.05, 1.0, 0.01).len() as f64,
                "EqualizeHist" => mean(&filter::equalize_histogram(&img).data),
                _ => mean(&img.resize(1024, 1024).data),
            });
            emit(s, score, None);
        }
        "NMS" => {
            use dsml::vision::detect::{nms, BBox};
            let raw = d.f32s("boxes.f32");
            let boxes: Vec<BBox> = raw
                .chunks(5)
                .map(|b| BBox {
                    x1: b[0],
                    y1: b[1],
                    x2: b[2],
                    y2: b[3],
                    score: b[4],
                    class: 0,
                })
                .collect();
            let (s, keep) = timed(|| nms(&boxes, 0.5));
            emit(s, keep.len() as f64, None);
        }
        "PNGDecode" | "JPEGDecode" => {
            let bytes = d.bytes(if job == "PNGDecode" {
                "photo.png"
            } else {
                "photo.jpg"
            });
            let (s, img) = timed(|| {
                if job == "PNGDecode" {
                    dsml::vision::png::decode_png(&bytes)
                } else {
                    dsml::vision::jpeg::decode_jpeg(&bytes)
                }
            });
            let img = img?;
            emit(s, (img.width * img.height) as f64, None);
        }
        "PNGEncode" | "JPEGEncode" => {
            let img = dsml::vision::png::decode_png(&d.bytes("photo.png"))?;
            let (s, out) = timed(|| {
                if job == "PNGEncode" {
                    dsml::vision::png::encode_png(&img, 8)
                } else {
                    dsml::vision::jpeg::encode_jpeg(&img, 90)
                }
            });
            emit(s, out?.len() as f64, None);
        }
        // ------------------------------------------------------------------------ audio
        "LogMel" | "MFCC" | "PowerSpectrogram" | "Resample" => {
            use dsml::audio::{dsp, features, spectral};
            let x = d.f32s("audio.f32");
            let cfg = features::MelConfig {
                sample_rate: 16_000,
                n_fft: 512,
                hop: 160,
                n_mels: 40,
                fmin: 20.0,
                fmax: 8000.0,
            };
            let (s, n) = timed(|| match job {
                "LogMel" => features::log_mel_spectrogram(&x, &cfg).len(),
                "MFCC" => features::mfcc(&x, &cfg, 13).len(),
                "PowerSpectrogram" => {
                    spectral::power_spectrogram(&x, 512, 160, spectral::Window::Hann).len()
                }
                _ => dsp::resample(&x, 16_000, 8_000).len(),
            });
            emit(s, n as f64, None);
        }
        "WAVRead" | "FLACRead" => {
            let bytes = d.bytes(if job == "WAVRead" {
                "audio.wav"
            } else {
                "audio.flac"
            });
            let (s, a) = timed(|| {
                if job == "WAVRead" {
                    dsml::audio::wav::read_wav(&bytes)
                } else {
                    dsml::audio::flac::read_flac(&bytes)
                }
            });
            emit(s, a?.n_frames() as f64, None);
        }
        // ------------------------------------------------------------------------ graph
        "PageRank"
        | "Dijkstra"
        | "MST"
        | "Betweenness"
        | "Closeness"
        | "Clustering"
        | "Louvain"
        | "LabelPropagationGraph"
        | "FloydWarshall" => {
            use dsml::graph::{algo, community, paths};
            let name = match job {
                "Betweenness" | "Closeness" => "g_small",
                "FloydWarshall" => "g_fw",
                _ => "g_large",
            };
            let g = d.graph(name);
            let max = |v: Vec<f64>| v.into_iter().fold(f64::MIN, f64::max);
            let finite_sum = |v: Vec<f64>| v.into_iter().filter(|x| x.is_finite()).sum::<f64>();
            let (s, score) = timed(|| -> Result<f64> {
                Ok(match job {
                    "PageRank" => {
                        // the reference is unweighted (networkx weight=None)
                        let unit: Vec<(usize, usize, f64)> = (0..g.n())
                            .flat_map(|u| {
                                g.neighbors(u)
                                    .iter()
                                    .filter(move |e| e.0 >= u)
                                    .map(move |e| (u, e.0, 1.0))
                            })
                            .collect();
                        max(algo::pagerank(
                            &dsml::graph::Graph::from_edges(g.n(), false, &unit)?,
                            0.85,
                            1e-10,
                            100,
                        ))
                    }
                    "Dijkstra" => finite_sum(paths::dijkstra(&g, 0)?.0),
                    "MST" => algo::minimum_spanning_tree(&g).1,
                    "Betweenness" => max(algo::betweenness_centrality(&g)),
                    "Closeness" => max(algo::closeness_centrality(&g)),
                    "Clustering" => {
                        let c = algo::clustering_coefficient(&g);
                        c.iter().sum::<f64>() / c.len() as f64
                    }
                    "FloydWarshall" => finite_sum(paths::floyd_warshall(&g)?),
                    "Louvain" => community::modularity(&g, &community::louvain(&g, 0)),
                    _ => community::modularity(&g, &community::label_propagation(&g, 100, 0)),
                })
            });
            emit(s, score?, None);
        }
        "GCN" => {
            let g = d.graph("g_sbm");
            let (x, y, train) = (
                d.f32s("g_sbm_x.f32"),
                d.u32s("g_sbm_y.u32"),
                d.u32s("g_sbm_train.u32"),
            );
            let labels: Vec<Option<usize>> = y
                .iter()
                .zip(&train)
                .map(|(&y, &t)| (t == 1).then_some(y as usize))
                .collect();
            let mut m = dsml::graph::embed::Gcn::new(&g, &x, 32, 16, 4, 0)?;
            let (s, _) = timed(|| m.fit(&labels, 200, 0.01));
            let p = m.predict();
            let test: Vec<usize> = (0..y.len()).filter(|&i| train[i] == 0).collect();
            let acc =
                test.iter().filter(|&&i| p[i] == y[i] as usize).count() as f64 / test.len() as f64;
            emit(s, acc, None);
        }
        // ------------------------------------------------------------------------ RL
        "DQN" | "PPO" | "A2C" => {
            use dsml::rl::env::{rollout, CartPole};
            let mut rng = Rng::new(0);
            let mut env = CartPole::default();
            let eval = |policy: &dyn Fn(&[f32]) -> usize, rng: &mut Rng, env: &mut CartPole| {
                (0..10)
                    .map(|_| rollout(env, policy, rng) as f64)
                    .sum::<f64>()
                    / 10.0
            };
            match job {
                "DQN" => {
                    use dsml::rl::dqn::{Dqn, DqnConfig};
                    let cfg = DqnConfig {
                        eps_decay_steps: 5_000,
                        ..Default::default()
                    };
                    let mut agent = Dqn::new(4, 2, cfg, 0);
                    let (s, ()) = timed(|| {
                        let mut steps = 0.0f32;
                        while steps < 30_000.0 {
                            steps += agent.train_episode(&mut env, &mut rng);
                        }
                    });
                    let score = eval(&|o| agent.act_greedy(o), &mut rng, &mut env);
                    emit(s, score, None);
                }
                _ => {
                    use dsml::rl::actor_critic::{A2c, Collector, Ppo};
                    let mut col = Collector::new(CartPole::default(), &mut rng);
                    if job == "PPO" {
                        let mut agent = Ppo::new(4, 2, 64, 3e-3, 0);
                        let (s, _) = timed(|| agent.learn(&mut col, 25_000, &mut rng));
                        emit(
                            s,
                            eval(&|o| agent.net.act_greedy(o), &mut rng, &mut env),
                            None,
                        );
                    } else {
                        let mut agent = A2c::new(4, 2, 64, 3e-3, 0);
                        let (s, _) = timed(|| agent.learn(&mut col, 50_000, &mut rng));
                        emit(
                            s,
                            eval(&|o| agent.net.act_greedy(o), &mut rng, &mut env),
                            None,
                        );
                    }
                }
            }
        }
        "DDPG" | "TD3" => {
            use dsml::rl::continuous::{rollout_continuous, Pendulum};
            use dsml::rl::off_policy::{Td3, Td3Config};
            let base = if job == "DDPG" {
                Td3Config::ddpg()
            } else {
                Td3Config::default()
            };
            let cfg = Td3Config { batch: 128, ..base };
            let (mut env, mut rng) = (Pendulum::default(), Rng::new(0));
            let mut agent = Td3::new(3, 1, cfg, 0);
            let (s, _) = timed(|| agent.learn(&mut env, 10_000, &mut rng));
            let act = |o: &[f32]| agent.act_deterministic(o);
            let run = |_| rollout_continuous(&mut env, act, &mut rng) as f64;
            emit(s, (0..20).map(run).sum::<f64>() / 20.0, None);
        }
        // --------------------------------------------------------------- probabilistic
        "GaussianProcess" | "GaussianProcessOpt" => {
            let (x, y) = (d.matrix("gp_x.f64", 5), d.f64s("gp_y.f64"));
            let mut m = dsml::probabilistic::gp::GaussianProcessRegressor::new(1.0, 0.01);
            m.optimize = job == "GaussianProcessOpt";
            let (xtr, xte) = (rows(&x, 0, 2_000), rows(&x, 2_000, 2_500));
            let (s, r) = timed(|| m.fit(&xtr, &y[..2_000]));
            r?;
            emit(s, r2(&y[2_000..], &m.predict(&xte)?), None);
        }
        "HMMFit" => {
            let obs: Vec<usize> = d.u32s("hmm_obs.u32").iter().map(|&v| v as usize).collect();
            let seqs: Vec<Vec<usize>> = obs.chunks(1_000).map(|c| c.to_vec()).collect();
            let mut m = dsml::probabilistic::hmm::Hmm::random(3, 10, 0);
            let (s, r) = timed(|| m.fit(&seqs, 20));
            r?;
            let ll: f64 = seqs.iter().map(|q| m.log_likelihood(q).expect("ll")).sum();
            emit(s, ll / obs.len() as f64, None);
        }
        "HMMViterbi" => {
            let p = d.f64s("hmm_params.f64");
            let trans = p[3..12].chunks(3).map(|c| c.to_vec()).collect();
            let emit_p = p[12..].chunks(10).map(|c| c.to_vec()).collect();
            let m = dsml::probabilistic::hmm::Hmm::new(p[..3].to_vec(), trans, emit_p)?;
            let obs: Vec<usize> = d.u32s("hmm_long.u32").iter().map(|&v| v as usize).collect();
            let (s, path) = timed(|| m.viterbi(&obs));
            emit(s, path?.iter().sum::<usize>() as f64, None);
        }
        "ConformalRegressor" | "ConformalClassifier" => {
            use dsml::probabilistic::conformal::{ConformalClassifier, ConformalRegressor};
            let clf = job == "ConformalClassifier";
            let (x, y) = if clf {
                (d.matrix("meta_x.f64", 20), d.f64s("meta_y.f64"))
            } else {
                (d.matrix("reg_x.f64", 20), d.f64s("reg_y.f64"))
            };
            let (xtr, xcal, xte) = (
                rows(&x, 0, 30_000),
                rows(&x, 30_000, 40_000),
                rows(&x, 40_000, 50_000),
            );
            let (s, cover) = timed(|| -> Result<f64> {
                let mut base = if clf {
                    make("LogisticRegression", &[])
                } else {
                    make("Ridge", &[("alpha", ParamValue::Float(1.0))])
                };
                base.fit(&xtr, &y[..30_000])?;
                let yte = &y[40_000..];
                Ok(if clf {
                    let mut m = ConformalClassifier::new(base, 0.1);
                    m.calibrate(&xcal, &y[30_000..40_000])?;
                    let sets = m.predict_set(&xte)?;
                    sets.iter().zip(yte).filter(|(s, y)| s.contains(y)).count() as f64
                        / yte.len() as f64
                } else {
                    let mut m = ConformalRegressor::new(base, 0.1);
                    m.calibrate(&xcal, &y[30_000..40_000])?;
                    let iv = m.predict_interval(&xte)?;
                    iv.iter()
                        .zip(yte)
                        .filter(|(&(lo, hi), &y)| lo <= y && y <= hi)
                        .count() as f64
                        / yte.len() as f64
                })
            });
            emit(s, cover?, None);
        }
        // -------------------------------------------------------------------- numerical
        "SVD" | "Eigh" | "QR" | "Cholesky" | "Solve" | "Inverse" | "Lstsq" | "Det" => {
            use dsml::numerical::linalg;
            let spd = d.matrix("spd2000.f64", 2_000);
            let small = Matrix::from_fn(1_000, 1_000, |i, j| spd.get(i, j));
            let m = d.matrix("m2000x500.f64", 500);
            let (b, tall, btall) = (
                d.f64s("b2000.f64"),
                d.matrix("tall.f64", 50),
                d.f64s("btall.f64"),
            );
            let (s, v) = timed(|| -> Result<f64> {
                Ok(match job {
                    "SVD" => linalg::svd(&m)?.s[0],
                    "Eigh" => linalg::eigh(&small)?.0[0],
                    "QR" => linalg::qr(&m)?.1.get(0, 0).abs(),
                    "Cholesky" => linalg::cholesky(&spd)?.get(0, 0),
                    "Solve" => linalg::solve(&spd, &b)?[0],
                    "Inverse" => linalg::inverse(&small)?.get(0, 0),
                    "Lstsq" => linalg::lstsq(&tall, &btall)?[0],
                    _ => linalg::det(&small)?,
                })
            });
            emit(s, v?, None);
        }
        "LBFGS" | "NelderMead" => {
            use dsml::numerical::optimize::{lbfgs, nelder_mead};
            let rosen = |x: &[f64]| -> f64 {
                x.windows(2)
                    .map(|w| 100.0 * (w[1] - w[0] * w[0]).powi(2) + (1.0 - w[0]).powi(2))
                    .sum()
            };
            let (s, f) = if job == "LBFGS" {
                let fg = |x: &[f64]| {
                    let n = x.len();
                    let mut g = vec![0.0; n];
                    for i in 0..n - 1 {
                        let t = x[i + 1] - x[i] * x[i];
                        g[i] += -400.0 * x[i] * t - 2.0 * (1.0 - x[i]);
                        g[i + 1] += 200.0 * t;
                    }
                    (rosen(x), g)
                };
                timed(|| lbfgs(fg, &vec![-1.0; 1_000], 10, 1e-8, 5_000).f)
            } else {
                timed(|| nelder_mead(rosen, &[-1.0; 8], 0.05, 1e-12, 20_000).f)
            };
            emit(s, f, None);
        }
        "FFT" | "RFFT" => {
            use dsml::numerical::fft::{fft, rfft, Complex};
            let x = d.f64s("sig2p20.f64");
            let z: Vec<Complex> = (0..x.len())
                .map(|i| Complex {
                    re: x[i],
                    im: x[x.len() - 1 - i],
                })
                .collect();
            let (s, c) = timed(|| {
                if job == "FFT" {
                    fft(&z)[1]
                } else {
                    rfft(&x)[1]
                }
            });
            emit(s, (c.re * c.re + c.im * c.im).sqrt(), None);
        }
        "TTestInd" | "KS2Samp" | "Spearman" | "NormPPF" => {
            use dsml::numerical::{distributions, hypothesis, stats};
            let (a, b) = (d.f64s("sa.f64"), d.f64s("sb.f64"));
            let ab: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
            let (s, v) = timed(|| -> Result<f64> {
                Ok(match job {
                    "TTestInd" => hypothesis::ttest_ind(&a, &b)?.statistic,
                    "KS2Samp" => hypothesis::ks_2samp(&a, &b)?.statistic,
                    "Spearman" => stats::spearman(&a, &ab),
                    _ => (0..1_000_000)
                        .map(|i| {
                            distributions::norm_ppf(1e-6 + (1.0 - 2e-6) * i as f64 / 999_999.0)
                        })
                        .sum(),
                })
            });
            emit(s, v?, None);
        }
        // ------------------------------------------------------------------------ AutoML
        // DSML's optimisers maximise: they are given −Branin and the best value is negated back
        "TPE" | "GPBayesOpt" => {
            use dsml::automl::space::{Dim, SearchSpace};
            let space = SearchSpace::new(vec![
                Dim::float("x", -5.0, 10.0),
                Dim::float("y", 0.0, 15.0),
            ]);
            let (s, best) = if job == "TPE" {
                let mut o = dsml::automl::tpe::TpeOptimizer::new(space, 0);
                timed(|| {
                    for _ in 0..200 {
                        let (u, p) = o.ask();
                        o.tell(u, -branin(param_f64(&p, "x"), param_f64(&p, "y")));
                    }
                    -o.best().expect("trials").1
                })
            } else {
                let mut o = dsml::automl::bayes::BayesianOptimizer::new(space, 0);
                timed(|| {
                    for _ in 0..50 {
                        let (u, p) = o.ask();
                        o.tell(u, -branin(param_f64(&p, "x"), param_f64(&p, "y")));
                    }
                    -o.best().expect("trials").1
                })
            };
            emit(s, best, None);
        }
        // -------------------------------------------------------------- meta-estimators
        "Bagging" | "VotingSoft" | "Stacking" | "OneVsRest" | "OneVsOne" | "CalibratedCV"
        | "SelfTraining" | "GridSearchCV" | "CrossValScore" => {
            use dsml::learn::{calibration, ensemble, model_selection, semi_supervised};
            let (x, y) = (d.matrix("meta_x.f64", 20), d.f64s("meta_y.f64"));
            let (xtr, xte) = (rows(&x, 0, 37_500), rows(&x, 37_500, 50_000));
            let (ytr, yte) = (&y[..37_500], &y[37_500..]);
            let lr = || make("LogisticRegression", &[]);
            let dt8 = || {
                make(
                    "DecisionTreeClassifier",
                    &[("max_depth", ParamValue::Int(8))],
                )
            };
            if job == "CrossValScore" {
                let (s, sc) =
                    timed(|| model_selection::cross_val_score(&*lr(), &xtr, ytr, 5, "accuracy"));
                let sc = sc?;
                emit(s, sc.iter().sum::<f64>() / sc.len() as f64, None);
                return Ok(());
            }
            let mut m: Box<dyn Estimator> = match job {
                "Bagging" => Box::new(ensemble::BaggingModel::new(
                    make("DecisionTreeClassifier", &[]),
                    10,
                )),
                "VotingSoft" => Box::new(ensemble::VotingModel::classifier(
                    vec![
                        ("lr".into(), lr()),
                        ("nb".into(), make("GaussianNB", &[])),
                        ("dt".into(), dt8()),
                    ],
                    "soft",
                )),
                "Stacking" => Box::new(ensemble::StackingModel::new(
                    vec![("lr".into(), lr()), ("dt".into(), dt8())],
                    lr(),
                )),
                "OneVsRest" => Box::new(calibration::OneVsRestClassifier::new(lr())),
                "OneVsOne" => Box::new(calibration::OneVsOneClassifier::new(lr())),
                "CalibratedCV" => Box::new(calibration::CalibratedClassifierCV::new(
                    make("GaussianNB", &[]),
                    "sigmoid",
                    3,
                )),
                "SelfTraining" => Box::new(semi_supervised::SelfTrainingClassifier::new(lr(), 0.9)),
                _ => {
                    let grid: Vec<ParamValue> = [0.01, 0.1, 1.0, 10.0, 100.0]
                        .iter()
                        .map(|&c| ParamValue::Float(c))
                        .collect();
                    Box::new(model_selection::GridSearchCV::new(
                        lr(),
                        param_grid(&[("c", grid)]),
                    ))
                }
            };
            let yfit: Vec<f64> = if job == "SelfTraining" {
                ytr.iter()
                    .enumerate()
                    .map(|(i, &v)| if i % 10 == 0 { v } else { -1.0 })
                    .collect()
            } else {
                ytr.to_vec()
            };
            let (s, r) = timed(|| m.fit(&xtr, &yfit));
            r?;
            emit(s, accuracy(yte, &m.predict(&xte)?), None);
        }
        // ------------------------------------------------------------------------ metrics
        "ROCAUC" | "LogLoss" | "F1" | "ARI" | "Silhouette" => {
            use dsml::evaluation::{classification as c, clustering as cl};
            let (yt, sc) = (d.f64s("m_ytrue.f64"), d.f64s("m_score.f64"));
            let as_i64 = |v: Vec<f64>| v.into_iter().map(|x| x as i64).collect::<Vec<_>>();
            let (s, v) = match job {
                "ROCAUC" => timed(|| c::roc_auc_score(&yt, &sc, 1.0)),
                "LogLoss" => {
                    let proba =
                        Matrix::from_fn(
                            sc.len(),
                            2,
                            |i, j| if j == 1 { sc[i] } else { 1.0 - sc[i] },
                        );
                    timed(|| c::log_loss(&yt, &proba, &[0.0, 1.0]))
                }
                "F1" => {
                    let p: Vec<f64> = sc.iter().map(|&v| f64::from(u8::from(v > 0.5))).collect();
                    timed(|| c::f1_score(&yt, &p, c::Average::Binary { pos_label: 1.0 }))
                }
                "ARI" => {
                    let (a, b) = (as_i64(d.f64s("m_lab_a.f64")), as_i64(d.f64s("m_lab_b.f64")));
                    timed(|| cl::adjusted_rand_score(&a, &b))
                }
                _ => {
                    let (x, lab) = (d.matrix("sil_x.f64", 10), as_i64(d.f64s("sil_lab.f64")));
                    timed(|| cl::silhouette_score(&x, &lab))
                }
            };
            emit(s, v?, None);
        }
        other => panic!("unknown job {other}"),
    }
    Ok(())
}
