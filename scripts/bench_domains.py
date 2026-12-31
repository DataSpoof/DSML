"""Benchmark DSML's non-classical crates (and the classical meta-estimators) against the specialist
Python libraries.

    python scripts/bench_domains.py [--only ARIMA,BM25] [--group deep] [--json out.json] [--profile release]

Each job runs twice, in its own process: once in the Rust worker (`crates/dsml/examples/bench_domains.rs`)
and once here against the reference library, on identical data written to `target/bench_domains/data`.
Times cover the operation only: no imports, no file reading. Each job returns a score. The SCORE dict
says what the score is; a few jobs also return ids, and the table then shows how far the two libraries
agree on them.

The reference libraries are statsmodels, PyTorch, Hugging Face tokenizers and transformers, gensim,
rank_bm25, scikit-learn, scikit-image, torchvision, Pillow, librosa, soundfile, SciPy, NetworkX,
Stable-Baselines3 with Gymnasium, hmmlearn, MAPIE, Optuna and FAISS. PyTorch uses its default thread
count.
"""
import argparse, json, math, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_large import ROOT, other_cpu_load, run_job  # noqa: E402

DATA = os.path.join(ROOT, "target", "bench_domains", "data")
VERSION = 1  # bump to regenerate the data


# ----------------------------------------------------------------------------------- data
def _w(name, arr, dtype):
    np.ascontiguousarray(arr, dtype=dtype).tofile(os.path.join(DATA, name))


def _words(rng, n):
    syl = ["ka", "lo", "mi", "ra", "te", "su", "no", "vi", "pe", "da", "ri", "zo", "ha", "bu", "en", "ol"]
    out = set()
    while len(out) < n:
        out.add("".join(rng.choice(syl, rng.integers(2, 5))))
    return sorted(out)


def make_data():
    stamp = os.path.join(DATA, "version.txt")
    if os.path.exists(stamp) and open(stamp).read().strip() == str(VERSION):
        return
    os.makedirs(DATA, exist_ok=True)
    rng = np.random.default_rng(0)
    print("generating benchmark data ...", flush=True)

    # time series
    n = 20_000
    e = rng.standard_normal(n + 2)
    w = np.zeros(n + 2)
    for t in range(2, n + 2):
        w[t] = 0.5 * w[t - 1] - 0.2 * w[t - 2] + e[t] + 0.3 * e[t - 1]
    _w("ts_arima.f64", 100 + np.cumsum(w[2:]) * 0.1, "<f8")
    t = np.arange(n)
    _w("ts_season.f64", 50 + 0.01 * t + 10 * np.sin(2 * np.pi * t / 24) + rng.standard_normal(n), "<f8")
    t = np.arange(1_000_000)
    ar = np.zeros(t.size)
    noise = rng.standard_normal(t.size)
    for i in range(1, t.size):  # AR(1) noise, written as a loop once
        ar[i] = 0.8 * ar[i - 1] + noise[i]
    _w("ts_long.f64", 10 * np.sin(2 * np.pi * t / 24) + ar, "<f8")

    # deep learning: tabular, images, sequences, VAE
    def tab(m):
        x = rng.standard_normal((m, 20)).astype(np.float32)
        y = (np.sin(2 * x[:, 0]) + x[:, 1] * x[:, 2] + x[:, 3] ** 2 - 1 + 0.3 * rng.standard_normal(m) > 0)
        return x, y.astype(np.uint32)
    for s, m in (("tr", 200_000), ("te", 20_000)):
        x, y = tab(m)
        _w(f"deep_x{s}.f32", x, "<f4"); _w(f"deep_y{s}.u32", y, "<u4")

    yy, xx = np.mgrid[0:28, 0:28]
    def images(m):
        lab = rng.integers(0, 10, m)
        ang = lab * np.pi / 10
        cx, cy = 14 + rng.uniform(-4, 4, m), 14 + rng.uniform(-4, 4, m)
        d = (np.cos(ang)[:, None, None] * (xx - cx[:, None, None])
             + np.sin(ang)[:, None, None] * (yy - cy[:, None, None]))
        img = np.exp(-d ** 2 / 4) + 0.3 * rng.standard_normal((m, 28, 28))
        return img.astype(np.float32), lab.astype(np.uint32)
    for s, m in (("tr", 10_000), ("te", 2_000)):
        x, y = images(m)
        _w(f"img_x{s}.f32", x, "<f4"); _w(f"img_y{s}.u32", y, "<u4")

    def seqs(m):
        x = rng.standard_normal((m, 50, 8)).astype(np.float32)
        y = (x[:, :10, 0].mean(1) + 0.5 * x[:, 40:, 1].mean(1) > 0).astype(np.uint32)
        return x, y
    for s, m in (("tr", 5_000), ("te", 1_000)):
        x, y = seqs(m)
        _w(f"seq_x{s}.f32", x, "<f4"); _w(f"seq_y{s}.u32", y, "<u4")

    centres = rng.standard_normal((6, 32)) * 3
    _w("vae_x.f32", centres[rng.integers(0, 6, 20_000)] + rng.standard_normal((20_000, 32)), "<f4")

    # text: GPT corpus, documents with 4 topics, BM25 queries
    vocab = _words(rng, 20_000)
    zipf = 1.0 / np.arange(1, len(vocab) + 1)
    zipf /= zipf.sum()
    topic_words = [vocab[200 + 500 * k: 200 + 500 * (k + 1)] for k in range(4)]
    docs, labels = [], []
    for _ in range(100_000):
        k = int(rng.integers(0, 4))
        m = int(rng.integers(20, 41))
        common = rng.choice(len(vocab), m, p=zipf)
        words = [vocab[i] if rng.random() > 0.3 else topic_words[k][rng.integers(0, 500)] for i in common]
        docs.append(" ".join(words)); labels.append(k)
    open(os.path.join(DATA, "docs.txt"), "w", encoding="utf-8").write("\n".join(docs) + "\n")
    _w("docs_y.u32", labels, "<u4")
    queries = [" ".join(rng.choice(topic_words[k % 4], 3)) for k in range(200)]
    open(os.path.join(DATA, "queries.txt"), "w", encoding="utf-8").write("\n".join(queries) + "\n")
    subj, verb, obj = (["the cat", "a dog", "my friend", "the old man", "a small bird", "the teacher"],
                       ["sees", "likes", "follows", "finds", "watches", "helps"],
                       ["the ball", "a tree", "the river", "a red house", "the garden", "a book"])
    text = "".join(f"{subj[rng.integers(6)]} {verb[rng.integers(6)]} {obj[rng.integers(6)]}. "
                   for _ in range(20_000))
    open(os.path.join(DATA, "gpt.txt"), "w", encoding="ascii").write(text)

    # retrieval vectors, attention inputs, an int8 weight
    db = rng.standard_normal((100_000, 128)).astype(np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    q = db[rng.integers(0, 100_000, 1_000)] + 0.3 * rng.standard_normal((1_000, 128)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    _w("vec_db.f32", db, "<f4"); _w("vec_q.f32", q, "<f4")
    for nm in "qkv":
        _w(f"attn_{nm}.f32", rng.standard_normal((1024, 8 * 64)), "<f4")

    # vision
    yy, xx = np.mgrid[0:2048, 0:2048]
    img = (0.5 + 0.25 * np.sin(xx / 37.0) * np.cos(yy / 53.0) + 0.2 * ((xx // 256 + yy // 256) % 2)
           + 0.05 * rng.standard_normal((2048, 2048)))
    img = np.clip(img, 0, 1).astype(np.float32)
    _w("img2k.f32", img, "<f4")
    from PIL import Image
    rgb = (np.stack([img, img[::-1], img[:, ::-1]], axis=2) * 255).astype(np.uint8)
    Image.fromarray(rgb).save(os.path.join(DATA, "photo.png"))
    Image.fromarray(rgb).save(os.path.join(DATA, "photo.jpg"), quality=90)
    xy = rng.uniform(0, 1000, (10_000, 2))
    wh = rng.uniform(10, 60, (10_000, 2))
    _w("boxes.f32", np.column_stack([xy, xy + wh, rng.random(10_000)]), "<f4")

    # audio: 60 s at 16 kHz
    t = np.arange(60 * 16_000) / 16_000
    sig = sum(0.2 * np.sin(2 * np.pi * f * t) for f in (220, 440, 1000, 3000)) + 0.05 * rng.standard_normal(t.size)
    sig = (sig / np.abs(sig).max() * 0.9).astype(np.float32)
    _w("audio.f32", sig, "<f4")
    import scipy.io.wavfile
    import soundfile
    scipy.io.wavfile.write(os.path.join(DATA, "audio.wav"), 16_000, (sig * 32767).astype(np.int16))
    soundfile.write(os.path.join(DATA, "audio.flac"), sig, 16_000, subtype="PCM_16")

    # graphs: random weighted graphs, and a 4-community graph for the GCN
    def graph(name, n, m):
        e = rng.integers(0, n, (m, 2))
        e = e[e[:, 0] != e[:, 1]]
        e = np.unique(np.sort(e, axis=1), axis=0)
        _w(f"{name}.u32", np.concatenate([[n], e.ravel()]), "<u4")
        _w(f"{name}_w.f64", rng.uniform(1, 10, len(e)), "<f8")
    graph("g_large", 100_000, 500_000)
    graph("g_small", 2_000, 10_000)
    graph("g_fw", 400, 4_000)
    n, k = 2_000, 4
    lab = np.arange(n) % k
    same = rng.random((40_000,)) < 0.8
    a = rng.integers(0, n, 40_000)
    b = np.where(same, (a + k * rng.integers(1, n // k, 40_000)) % n, rng.integers(0, n, 40_000))
    e = np.unique(np.sort(np.column_stack([a, b])[a != b], axis=1), axis=0)
    _w("g_sbm.u32", np.concatenate([[n], e.ravel()]), "<u4")
    _w("g_sbm_w.f64", np.ones(len(e)), "<f8")
    _w("g_sbm_x.f32", np.eye(k)[lab] @ rng.standard_normal((k, 32)) * 0.5 + rng.standard_normal((n, 32)), "<f4")
    _w("g_sbm_y.u32", lab, "<u4")
    _w("g_sbm_train.u32", (rng.random(n) < 0.1).astype(np.uint32), "<u4")

    # probabilistic
    x = rng.uniform(-2, 2, (2_500, 5))
    y = np.sin(x[:, 0]) + 0.5 * x[:, 1] ** 2 - 0.5 + 0.1 * rng.standard_normal(2_500)
    _w("gp_x.f64", x, "<f8"); _w("gp_y.f64", y, "<f8")
    start, trans = np.array([0.6, 0.3, 0.1]), np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.05, 0.15, 0.8]])
    emit = rng.dirichlet(np.ones(10) * 0.5, 3)
    _w("hmm_params.f64", np.concatenate([start, trans.ravel(), emit.ravel()]), "<f8")
    def hmm_sample(m):
        s, out = rng.choice(3, p=start), np.empty(m, np.uint32)
        u, v = rng.random(m), rng.random(m)
        cs_t, cs_e = trans.cumsum(1), emit.cumsum(1)
        for i in range(m):
            out[i] = min(np.searchsorted(cs_e[s], v[i]), 9)
            s = min(np.searchsorted(cs_t[s], u[i]), 2)
        return out
    _w("hmm_obs.u32", hmm_sample(100_000), "<u4")
    _w("hmm_long.u32", hmm_sample(1_000_000), "<u4")

    # classical meta-estimators: 4-class and regression sets
    from sklearn.datasets import make_classification, make_regression
    x, y = make_classification(50_000, 20, n_informative=10, n_classes=4, random_state=0)
    _w("meta_x.f64", x, "<f8"); _w("meta_y.f64", y, "<f8")
    x, y = make_regression(50_000, 20, n_informative=10, noise=10.0, random_state=0)
    _w("reg_x.f64", x, "<f8"); _w("reg_y.f64", y, "<f8")

    # numerical
    m = rng.standard_normal((2_000, 2_000))
    _w("spd2000.f64", m @ m.T / 2_000 + np.eye(2_000), "<f8")
    _w("m2000x500.f64", rng.standard_normal((2_000, 500)), "<f8")
    _w("b2000.f64", rng.standard_normal(2_000), "<f8")
    _w("tall.f64", rng.standard_normal((100_000, 50)), "<f8")
    _w("btall.f64", rng.standard_normal(100_000), "<f8")
    _w("sa.f64", rng.standard_normal(1_000_000), "<f8")
    _w("sb.f64", 0.01 + rng.standard_normal(1_000_000), "<f8")
    _w("sig2p20.f64", rng.standard_normal(2 ** 20), "<f8")

    # metrics
    yt = (rng.random(1_000_000) < 0.3).astype(np.float64)
    sc = np.clip(0.3 * yt + 0.7 * rng.random(1_000_000), 1e-6, 1 - 1e-6)
    _w("m_ytrue.f64", yt, "<f8"); _w("m_score.f64", sc, "<f8")
    _w("m_lab_a.f64", rng.integers(0, 20, 1_000_000), "<f8")
    _w("m_lab_b.f64", rng.integers(0, 20, 1_000_000), "<f8")
    lab = rng.integers(0, 5, 10_000)
    _w("sil_x.f64", rng.standard_normal((5, 10))[lab] * 3 + rng.standard_normal((10_000, 10)), "<f8")
    _w("sil_lab.f64", lab, "<f8")
    open(stamp, "w").write(str(VERSION))


def r(name, dtype, shape=None):
    a = np.fromfile(os.path.join(DATA, name), dtype=dtype)
    return a.reshape(shape) if shape else a


def lines(name):
    return open(os.path.join(DATA, name), encoding="utf-8").read().splitlines()


def edges(name):
    raw = r(f"{name}.u32", "<u4")
    return int(raw[0]), raw[1:].reshape(-1, 2), r(f"{name}_w.f64", "<f8")


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t


# ------------------------------------------------------------------------- reference jobs
def torch_setup():
    import torch
    torch.manual_seed(0)
    return torch


def train_classifier(torch, model, xtr, ytr, xte, yte, epochs, batch, lr):
    """Adam + cross-entropy, shuffled mini-batches; returns (seconds, test accuracy)."""
    xtr, ytr = torch.from_numpy(xtr), torch.from_numpy(ytr.astype(np.int64))
    xte = torch.from_numpy(xte)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = torch.nn.CrossEntropyLoss()
    with Timer() as tm:
        for _ in range(epochs):
            perm = torch.randperm(len(xtr))
            for i in range(0, len(xtr), batch):
                idx = perm[i:i + batch]
                opt.zero_grad()
                loss = lossf(model(xtr[idx]), ytr[idx])
                loss.backward()
                opt.step()
    with torch.no_grad():
        acc = float((model(xte).argmax(1).numpy() == yte).mean())
    return tm.s, acc


def py_job(name):
    """Run the reference implementation of `name`; returns {"time_s", "score", optional "ids"}."""
    # ---- time series (statsmodels)
    if name in ("ARIMA", "AutoARIMA", "HoltWinters"):
        import warnings
        warnings.filterwarnings("ignore")
        if name == "HoltWinters":
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            y = r("ts_season.f64", "<f8"); h = 48
            with Timer() as tm:
                f = ExponentialSmoothing(y[:-h], trend="add", seasonal="add", seasonal_periods=24).fit().forecast(h)
        else:
            from statsmodels.tsa.arima.model import ARIMA
            y = r("ts_arima.f64", "<f8"); h = 100
            with Timer() as tm:
                if name == "ARIMA":
                    f = ARIMA(y[:-h], order=(2, 1, 1)).fit().forecast(h)
                else:
                    best = min((ARIMA(y[:-h], order=(p, 1, q)).fit() for p in range(4) for q in range(3)),
                               key=lambda m: m.aic)
                    f = best.forecast(h)
        return {"time_s": tm.s, "score": smape(y[-h:], f)}
    if name == "SeasonalDecompose":
        from statsmodels.tsa.seasonal import seasonal_decompose
        y = r("ts_long.f64", "<f8")
        with Timer() as tm:
            d = seasonal_decompose(y, period=24, model="additive")
        return {"time_s": tm.s, "score": float(np.nanmax(np.abs(d.seasonal)))}
    if name == "ADF":
        from statsmodels.tsa.stattools import adfuller
        y = r("ts_long.f64", "<f8")[:100_000]
        with Timer() as tm:
            s = adfuller(y, maxlag=10, autolag=None, regression="c")[0]
        return {"time_s": tm.s, "score": float(s)}
    if name in ("ACF", "PACF"):
        from statsmodels.tsa.stattools import acf, pacf
        y = r("ts_long.f64", "<f8")
        with Timer() as tm:
            v = acf(y, nlags=50, fft=True) if name == "ACF" else pacf(y[:100_000], nlags=20, method="ywm")
        return {"time_s": tm.s, "score": float(v[1] if name == "ACF" else v[2])}

    # ---- deep learning (PyTorch, scikit-learn)
    if name == "MLPTrain":
        torch = torch_setup(); nn = torch.nn
        model = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 2))
        s, acc = train_classifier(torch, model, r("deep_xtr.f32", "<f4", (-1, 20)), r("deep_ytr.u32", "<u4"),
                                  r("deep_xte.f32", "<f4", (-1, 20)), r("deep_yte.u32", "<u4"), 3, 256, 1e-3)
        return {"time_s": s, "score": acc}
    if name == "MLPClassifier":
        from sklearn.neural_network import MLPClassifier
        import warnings
        warnings.filterwarnings("ignore")
        x, y = r("deep_xtr.f32", "<f4", (-1, 20))[:100_000].astype(np.float64), r("deep_ytr.u32", "<u4")[:100_000]
        m = MLPClassifier((100,), max_iter=10, batch_size=200, random_state=0, tol=0)
        with Timer() as tm:
            m.fit(x, y)
        return {"time_s": tm.s, "score": float(m.score(r("deep_xte.f32", "<f4", (-1, 20)), r("deep_yte.u32", "<u4")))}
    if name == "CNNTrain":
        torch = torch_setup(); nn = torch.nn
        model = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                              nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                              nn.Linear(32, 10))
        s, acc = train_classifier(torch, model, r("img_xtr.f32", "<f4", (-1, 1, 28, 28)), r("img_ytr.u32", "<u4"),
                                  r("img_xte.f32", "<f4", (-1, 1, 28, 28)), r("img_yte.u32", "<u4"), 2, 64, 2e-3)
        return {"time_s": s, "score": acc}
    if name in ("LSTMTrain", "GRUTrain"):
        torch = torch_setup(); nn = torch.nn
        rnn_t = nn.LSTM if name == "LSTMTrain" else nn.GRU

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn, self.out = rnn_t(8, 64, batch_first=True), nn.Linear(64, 2)

            def forward(self, x):
                return self.out(self.rnn(x)[0][:, -1])
        s, acc = train_classifier(torch, M(), r("seq_xtr.f32", "<f4", (-1, 50, 8)), r("seq_ytr.u32", "<u4"),
                                  r("seq_xte.f32", "<f4", (-1, 50, 8)), r("seq_yte.u32", "<u4"), 3, 64, 3e-3)
        return {"time_s": s, "score": acc}
    if name == "TransformerTrain":
        torch = torch_setup(); nn = torch.nn
        pos = torch.from_numpy(sinusoidal(50, 64))

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.inp = nn.Linear(8, 64)
                self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(64, 4, 256, dropout=0.0, activation="gelu",
                                                                       batch_first=True, norm_first=True)
                                            for _ in range(2))
                self.out = nn.Linear(64, 2)

            def forward(self, x):
                h = self.inp(x) + pos
                for b in self.blocks:
                    h = b(h)
                return self.out(h.mean(1))
        s, acc = train_classifier(torch, M(), r("seq_xtr.f32", "<f4", (-1, 50, 8)), r("seq_ytr.u32", "<u4"),
                                  r("seq_xte.f32", "<f4", (-1, 50, 8)), r("seq_yte.u32", "<u4"), 3, 64, 1e-3)
        return {"time_s": s, "score": acc}
    if name == "AutogradMatmul":
        torch = torch_setup()
        a = torch.randn(1024, 1024, requires_grad=True); b = torch.randn(1024, 1024, requires_grad=True)
        with Timer() as tm:
            for _ in range(10):
                (a @ b).tanh().sum().backward()
        return {"time_s": tm.s, "score": 10}
    if name == "VAETrain":
        torch = torch_setup(); nn = torch.nn
        x = torch.from_numpy(r("vae_x.f32", "<f4", (-1, 32)))
        enc = nn.Sequential(nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 16))
        dec = nn.Sequential(nn.Linear(8, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 32))
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
        with Timer() as tm:
            for _ in range(10):
                perm, tot, nb = torch.randperm(len(x)), 0.0, 0
                for i in range(0, len(x), 128):
                    xb = x[perm[i:i + 128]]
                    h = enc(xb); mu, lv = h[:, :8], h[:, 8:]
                    z = mu + (0.5 * lv).exp() * torch.randn_like(mu)
                    m = len(xb)
                    loss = 0.5 * ((dec(z) - xb) ** 2).sum() / m - 0.5 * (1 + lv - mu ** 2 - lv.exp()).sum() / m
                    opt.zero_grad(); loss.backward(); opt.step()
                    tot += loss.item(); nb += 1
        return {"time_s": tm.s, "score": tot / nb}

    # ---- LLM (PyTorch, transformers, FAISS)
    if name == "GPTTrain":
        torch = torch_setup(); nn = torch.nn
        data = torch.tensor(list(open(os.path.join(DATA, "gpt.txt"), "rb").read()), dtype=torch.long)
        d, t, steps, bs = 128, 64, 300, 16

        class G(nn.Module):
            def __init__(self):
                super().__init__()
                self.tok, self.pos = nn.Embedding(256, d), nn.Embedding(t, d)
                self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, activation="gelu",
                                                                       batch_first=True, norm_first=True)
                                            for _ in range(4))
                self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, 256)
                self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(t))

            def forward(self, ids):
                h = self.tok(ids) + self.pos.weight[: ids.shape[1]]
                for b in self.blocks:
                    h = b(h, src_mask=self.mask, is_causal=True)
                return self.head(self.ln(h))
        model = G()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / 20 if s < 20 else 0.5 * (1 + math.cos(math.pi * (s - 20) / (steps - 20))))
        losses = []
        with Timer() as tm:
            for _ in range(steps):
                ix = torch.randint(0, len(data) - t - 1, (bs,))
                xb = torch.stack([data[i:i + t] for i in ix]); yb = torch.stack([data[i + 1:i + t + 1] for i in ix])
                loss = nn.functional.cross_entropy(model(xb).reshape(-1, 256), yb.reshape(-1))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); losses.append(loss.item())
        return {"time_s": tm.s, "score": float(np.mean(losses[-20:]))}
    if name == "GPTGenerate":
        torch = torch_setup()
        from transformers import GPT2Config, GPT2LMHeadModel
        from transformers.utils import logging
        logging.set_verbosity_error()
        m = GPT2LMHeadModel(GPT2Config(vocab_size=256, n_positions=512, n_embd=128, n_layer=4, n_head=4)).eval()
        ids = torch.arange(16).unsqueeze(0)
        with torch.no_grad(), Timer() as tm:
            out = m.generate(ids, max_new_tokens=256, min_new_tokens=256, do_sample=False, pad_token_id=0)
        return {"time_s": tm.s, "score": int(out.shape[1] - 16)}
    if name == "FlashAttention":
        torch = torch_setup()
        q, k, v = (torch.from_numpy(r(f"attn_{c}.f32", "<f4", (1024, 8, 64))).permute(1, 0, 2).unsqueeze(0)
                   for c in "qkv")
        with torch.no_grad(), Timer() as tm:
            for _ in range(10):
                o = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return {"time_s": tm.s / 10, "score": float(o.mean())}
    if name == "VectorSearch":
        import faiss
        db, q = r("vec_db.f32", "<f4", (-1, 128)), r("vec_q.f32", "<f4", (-1, 128))
        idx = faiss.IndexFlatIP(128); idx.add(db)
        with Timer() as tm:
            _, ids = idx.search(q, 10)
        return {"time_s": tm.s, "score": 10, "ids": ids[:, 0].tolist()}

    # ---- NLP (tokenizers, gensim, rank_bm25, scikit-learn)
    if name in ("BPETrain", "WordPieceTrain", "BPEEncode"):
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
        docs = lines("docs.txt")
        wp = name == "WordPieceTrain"
        tok = Tokenizer(models.WordPiece(unk_token="[UNK]") if wp else models.BPE(unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        tr = (trainers.WordPieceTrainer if wp else trainers.BpeTrainer)(vocab_size=5000, special_tokens=["[UNK]"],
                                                                        show_progress=False)
        with Timer() as tm:
            tok.train_from_iterator(docs[:20_000], tr)
        if name != "BPEEncode":
            return {"time_s": tm.s, "score": tok.get_vocab_size()}
        with Timer() as tm:
            enc = tok.encode_batch(docs)
        return {"time_s": tm.s, "score": sum(len(e.ids) for e in enc)}
    if name == "Word2Vec":
        from gensim.models import Word2Vec
        sents = [d.split() for d in lines("docs.txt")]
        with Timer() as tm:
            m = Word2Vec(sents, vector_size=100, window=5, negative=5, min_count=5, epochs=1, sg=1, workers=12, seed=0)
        return {"time_s": tm.s, "score": len(m.wv)}
    if name == "BM25":
        from rank_bm25 import BM25Okapi
        docs, qs = lines("docs.txt"), lines("queries.txt")
        with Timer() as tm:
            bm = BM25Okapi([d.split() for d in docs])
            ids = [int(np.argmax(bm.get_scores(q.split()))) for q in qs]
        return {"time_s": tm.s, "score": len(qs), "ids": ids}
    if name == "LDA":
        from sklearn.decomposition import LatentDirichletAllocation
        from sklearn.feature_extraction.text import CountVectorizer
        x = CountVectorizer().fit_transform(lines("docs.txt")[:5_000])
        with Timer() as tm:
            LatentDirichletAllocation(10, max_iter=10, learning_method="batch", random_state=0, n_jobs=-1).fit(x)
        return {"time_s": tm.s, "score": 10}
    if name in ("CountVectorizer", "TfidfVectorizer", "HashingVectorizer"):
        from sklearn.feature_extraction import text as ft
        docs = lines("docs.txt")[:20_000]
        v = {"CountVectorizer": lambda: ft.CountVectorizer(max_features=2000),
             "TfidfVectorizer": lambda: ft.TfidfVectorizer(max_features=2000),
             "HashingVectorizer": lambda: ft.HashingVectorizer(n_features=1024, alternate_sign=False)}[name]()
        with Timer() as tm:
            z = v.fit_transform(docs)
        return {"time_s": tm.s, "score": z.shape[1]}
    if name == "TextClassifier":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        docs, y = lines("docs.txt"), r("docs_y.u32", "<u4")
        m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=5000),
                          LogisticRegression(C=10.0, max_iter=200))
        with Timer() as tm:
            m.fit(docs[:20_000], y[:20_000])
        return {"time_s": tm.s, "score": float((m.predict(docs[20_000:25_000]) == y[20_000:25_000]).mean())}

    # ---- vision (scikit-image, torchvision, Pillow)
    if name in ("GaussianBlur", "Sobel", "Otsu", "ConnectedComponents", "HOG", "Harris", "EqualizeHist", "Resize"):
        from skimage import exposure, feature, filters, measure, transform
        img = r("img2k.f32", "<f4", (2048, 2048))
        with Timer() as tm:
            if name == "GaussianBlur":
                s = filters.gaussian(img, sigma=2.0, mode="nearest", truncate=3.0).mean()
            elif name == "Sobel":
                s = filters.sobel(img).mean()
            elif name == "Otsu":
                s = filters.threshold_otsu(img)
            elif name == "ConnectedComponents":
                s = measure.label(img > 0.6, connectivity=1).max()
            elif name == "HOG":
                s = feature.hog(img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(1, 1)).size
            elif name == "Harris":
                resp = feature.corner_harris(img, k=0.05, sigma=1.0)
                s = len(feature.corner_peaks(resp, min_distance=1, threshold_rel=0.01))
            elif name == "EqualizeHist":
                s = exposure.equalize_hist(img).mean()
            else:
                s = transform.resize(img, (1024, 1024), order=1, anti_aliasing=False).mean()
        return {"time_s": tm.s, "score": float(s)}
    if name == "NMS":
        torch = torch_setup()
        import torchvision
        b = torch.from_numpy(r("boxes.f32", "<f4", (-1, 5)))
        with Timer() as tm:
            keep = torchvision.ops.nms(b[:, :4], b[:, 4], 0.5)
        return {"time_s": tm.s, "score": len(keep)}
    if name in ("PNGDecode", "JPEGDecode", "PNGEncode", "JPEGEncode"):
        from PIL import Image
        import io
        path = os.path.join(DATA, "photo.png" if "PNG" in name else "photo.jpg")
        if "Decode" in name:
            with Timer() as tm:
                a = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
            return {"time_s": tm.s, "score": a.shape[0] * a.shape[1]}
        a = np.asarray(Image.open(os.path.join(DATA, "photo.png")).convert("RGB"), dtype=np.float32) / 255.0
        with Timer() as tm:
            buf = io.BytesIO()
            Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(buf, "PNG" if "PNG" in name else "JPEG",
                                                                    **({} if "PNG" in name else {"quality": 90}))
        return {"time_s": tm.s, "score": buf.tell()}

    # ---- audio (librosa, soundfile, SciPy)
    if name in ("LogMel", "MFCC", "PowerSpectrogram", "Resample"):
        import librosa
        y = r("audio.f32", "<f4")
        kw = dict(sr=16_000, n_fft=512, hop_length=160, center=False)
        librosa.feature.melspectrogram(y=y[:16_000], **kw)  # warm-up (numba / caches)
        with Timer() as tm:
            if name == "LogMel":
                s = np.log(np.maximum(librosa.feature.melspectrogram(y=y, n_mels=40, fmin=20, fmax=8000, **kw),
                                      1e-10)).shape[1]
            elif name == "MFCC":
                s = librosa.feature.mfcc(y=y, n_mfcc=13, n_mels=40, fmin=20, fmax=8000, **kw).shape[1]
            elif name == "PowerSpectrogram":
                s = (np.abs(librosa.stft(y, n_fft=512, hop_length=160, center=False)) ** 2).shape[1]
            else:
                s = len(librosa.resample(y, orig_sr=16_000, target_sr=8_000))
        return {"time_s": tm.s, "score": int(s)}
    if name in ("WAVRead", "FLACRead"):
        path = os.path.join(DATA, "audio.wav" if name == "WAVRead" else "audio.flac")
        with Timer() as tm:
            if name == "WAVRead":
                import scipy.io.wavfile
                a = scipy.io.wavfile.read(path)[1].astype(np.float32) / 32768.0
            else:
                import soundfile
                a = soundfile.read(path, dtype="float32")[0]
        return {"time_s": tm.s, "score": len(a)}

    # ---- graphs (NetworkX, PyTorch)
    if name in ("PageRank", "Dijkstra", "MST", "Betweenness", "Closeness", "Clustering", "Louvain",
                "LabelPropagationGraph", "FloydWarshall"):
        import networkx as nx
        gname = {"Betweenness": "g_small", "Closeness": "g_small", "FloydWarshall": "g_fw"}.get(name, "g_large")
        n, e, w = edges(gname)
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_weighted_edges_from((int(a), int(b), float(c)) for (a, b), c in zip(e, w))
        with Timer() as tm:
            if name == "PageRank":
                s = max(nx.pagerank(g, alpha=0.85, max_iter=100, tol=1e-10, weight=None).values())
            elif name == "Dijkstra":
                s = sum(nx.single_source_dijkstra_path_length(g, 0).values())
            elif name == "MST":
                s = nx.minimum_spanning_tree(g).size(weight="weight")
            elif name == "Betweenness":
                s = max(nx.betweenness_centrality(g).values())
            elif name == "Closeness":
                s = max(nx.closeness_centrality(g).values())
            elif name == "Clustering":
                s = float(np.mean(list(nx.clustering(g).values())))
            elif name == "FloydWarshall":
                d = nx.floyd_warshall_numpy(g)
                s = float(d[np.isfinite(d)].sum())
            else:
                comms = (nx.community.louvain_communities(g, seed=0, weight=None) if name == "Louvain"
                         else list(nx.community.asyn_lpa_communities(g, seed=0)))
        if name in ("Louvain", "LabelPropagationGraph"):
            s = nx.community.modularity(g, comms, weight=None)
        return {"time_s": tm.s, "score": float(s)}
    if name == "GCN":
        torch = torch_setup()
        n, e, _ = edges("g_sbm")
        a = np.eye(n, dtype=np.float32)
        a[e[:, 0], e[:, 1]] = a[e[:, 1], e[:, 0]] = 1
        dinv = 1 / np.sqrt(a.sum(1))
        ahat = torch.from_numpy(a * dinv[:, None] * dinv[None, :])
        x, y = torch.from_numpy(r("g_sbm_x.f32", "<f4", (n, 32))), r("g_sbm_y.u32", "<u4")
        train = r("g_sbm_train.u32", "<u4").astype(bool)
        w1, w2 = torch.nn.Linear(32, 16), torch.nn.Linear(16, 4)
        opt = torch.optim.Adam(list(w1.parameters()) + list(w2.parameters()), lr=0.01)
        yt = torch.from_numpy(y.astype(np.int64))
        with Timer() as tm:
            for _ in range(200):
                out = ahat @ w2(torch.relu(ahat @ w1(x)))
                loss = torch.nn.functional.cross_entropy(out[train], yt[train])
                opt.zero_grad(); loss.backward(); opt.step()
        pred = out.argmax(1).numpy()
        return {"time_s": tm.s, "score": float((pred[~train] == y[~train]).mean())}

    # ---- reinforcement learning (Stable-Baselines3 + Gymnasium)
    if name in ("DQN", "PPO", "A2C"):
        import gymnasium as gym
        import stable_baselines3 as sb3
        torch_setup()
        env = gym.make("CartPole-v1", max_episode_steps=200)
        if name == "DQN":
            m = sb3.DQN("MlpPolicy", env, learning_rate=1e-3, buffer_size=20_000, learning_starts=500, batch_size=64,
                        gamma=0.99, target_update_interval=200, exploration_fraction=5_000 / 30_000,
                        exploration_final_eps=0.05, train_freq=1, policy_kwargs={"net_arch": [64, 64]}, seed=0)
            steps = 30_000
        else:
            cls = sb3.PPO if name == "PPO" else sb3.A2C
            m = cls("MlpPolicy", env, learning_rate=3e-3, seed=0,
                    policy_kwargs={"net_arch": [64, 64], "activation_fn": __import__("torch").nn.Tanh})
            steps = 25_000 if name == "PPO" else 50_000
        with Timer() as tm:
            m.learn(steps)
        rets = []
        for ep in range(10):
            obs, _ = env.reset(seed=100 + ep); done, ret = False, 0.0
            while not done:
                obs, rew, term, trunc, _ = env.step(m.predict(obs, deterministic=True)[0])
                ret += rew; done = term or trunc
            rets.append(ret)
        return {"time_s": tm.s, "score": float(np.mean(rets))}
    if name in ("DDPG", "TD3"):
        import gymnasium as gym
        import stable_baselines3 as sb3
        from stable_baselines3.common.noise import NormalActionNoise
        torch_setup()
        env = gym.make("Pendulum-v1")
        noise = NormalActionNoise(np.zeros(1), 0.1 * np.ones(1))
        m = getattr(sb3, name)("MlpPolicy", env, learning_rate=1e-3, buffer_size=50_000, learning_starts=500,
                               batch_size=128, tau=0.01, gamma=0.99, train_freq=1, gradient_steps=1,
                               action_noise=noise, policy_kwargs={"net_arch": [64, 64]}, seed=0)
        with Timer() as tm:
            m.learn(10_000)
        rets = []
        for ep in range(20):
            obs, _ = env.reset(seed=100 + ep); done, ret = False, 0.0
            while not done:
                obs, rew, term, trunc, _ = env.step(m.predict(obs, deterministic=True)[0])
                ret += float(rew); done = term or trunc
            rets.append(ret)
        return {"time_s": tm.s, "score": float(np.mean(rets))}

    # ---- probabilistic (scikit-learn, hmmlearn, MAPIE)
    if name in ("GaussianProcess", "GaussianProcessOpt"):
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF
        x, y = r("gp_x.f64", "<f8", (-1, 5)), r("gp_y.f64", "<f8")
        opt = name == "GaussianProcessOpt"
        m = GaussianProcessRegressor(RBF(1.0, length_scale_bounds=(0.05, 100) if opt else "fixed"), alpha=0.01,
                                     optimizer="fmin_l_bfgs_b" if opt else None)
        with Timer() as tm:
            m.fit(x[:2_000], y[:2_000] - y[:2_000].mean())
        p = m.predict(x[2_000:]) + y[:2_000].mean()
        return {"time_s": tm.s, "score": r2(y[2_000:], p)}
    if name in ("HMMFit", "HMMViterbi"):
        from hmmlearn.hmm import CategoricalHMM
        if name == "HMMFit":
            obs = r("hmm_obs.u32", "<u4").reshape(-1, 1).astype(np.int64)
            m = CategoricalHMM(3, n_iter=20, tol=-1e18, random_state=0, n_features=10)
            with Timer() as tm:
                m.fit(obs, lengths=[1_000] * 100)
            return {"time_s": tm.s, "score": float(m.score(obs, lengths=[1_000] * 100) / len(obs))}
        p = r("hmm_params.f64", "<f8")
        m = CategoricalHMM(3, n_features=10)
        m.startprob_, m.transmat_, m.emissionprob_ = p[:3], p[3:12].reshape(3, 3), p[12:].reshape(3, 10)
        obs = r("hmm_long.u32", "<u4").reshape(-1, 1).astype(np.int64)
        with Timer() as tm:
            path = m.decode(obs, algorithm="viterbi")[1]
        return {"time_s": tm.s, "score": int(path.sum())}
    if name in ("ConformalRegressor", "ConformalClassifier"):
        from mapie.classification import SplitConformalClassifier
        from mapie.regression import SplitConformalRegressor
        from sklearn.linear_model import LogisticRegression, Ridge
        clf = name == "ConformalClassifier"
        x, y = (r("meta_x.f64", "<f8", (-1, 20)), r("meta_y.f64", "<f8")) if clf else \
               (r("reg_x.f64", "<f8", (-1, 20)), r("reg_y.f64", "<f8"))
        with Timer() as tm:
            base = (LogisticRegression(max_iter=200) if clf else Ridge(1.0)).fit(x[:30_000], y[:30_000])
            m = (SplitConformalClassifier if clf else SplitConformalRegressor)(base, confidence_level=0.9, prefit=True)
            m.conformalize(x[30_000:40_000], y[30_000:40_000])
            if clf:
                sets = m.predict_set(x[40_000:])[1][:, :, 0]
                cover = sets[np.arange(10_000), y[40_000:].astype(int)].mean()
            else:
                iv = m.predict_interval(x[40_000:])[1][:, :, 0]
                cover = ((y[40_000:] >= iv[:, 0]) & (y[40_000:] <= iv[:, 1])).mean()
        return {"time_s": tm.s, "score": float(cover)}

    # ---- numerical (NumPy, SciPy)
    if name in ("SVD", "Eigh", "QR", "Cholesky", "Solve", "Inverse", "Lstsq", "Det"):
        import scipy.linalg as sl
        spd, m = r("spd2000.f64", "<f8", (2_000, 2_000)), r("m2000x500.f64", "<f8", (2_000, 500))
        with Timer() as tm:
            s = {"SVD": lambda: np.linalg.svd(m, full_matrices=False)[1][0],
                 "Eigh": lambda: np.linalg.eigh(spd[:1_000, :1_000])[0][-1],
                 "QR": lambda: abs(np.linalg.qr(m)[1][0, 0]),
                 "Cholesky": lambda: np.linalg.cholesky(spd)[0, 0],
                 "Solve": lambda: np.linalg.solve(spd, r("b2000.f64", "<f8"))[0],
                 "Inverse": lambda: np.linalg.inv(spd[:1_000, :1_000])[0, 0],
                 "Lstsq": lambda: np.linalg.lstsq(r("tall.f64", "<f8", (-1, 50)), r("btall.f64", "<f8"), rcond=None)[0][0],
                 "Det": lambda: sl.det(spd[:1_000, :1_000] / 1.0)}[name]()
        return {"time_s": tm.s, "score": float(s)}
    if name in ("LBFGS", "NelderMead"):
        from scipy.optimize import minimize, rosen, rosen_der
        if name == "LBFGS":
            x0 = np.full(1_000, -1.0)
            with Timer() as tm:
                res = minimize(lambda x: (rosen(x), rosen_der(x)), x0, jac=True, method="L-BFGS-B",
                               options={"maxcor": 10, "maxiter": 5_000, "gtol": 1e-8, "ftol": 1e-15})
        else:
            x0 = np.full(8, -1.0)
            with Timer() as tm:
                res = minimize(rosen, x0, method="Nelder-Mead",
                               options={"maxiter": 20_000, "maxfev": 40_000, "xatol": 1e-10, "fatol": 1e-12})
        return {"time_s": tm.s, "score": float(res.fun)}
    if name in ("FFT", "RFFT"):
        x = r("sig2p20.f64", "<f8")
        z = x + 1j * x[::-1]
        with Timer() as tm:
            out = np.fft.fft(z) if name == "FFT" else np.fft.rfft(x)
        return {"time_s": tm.s, "score": float(abs(out[1]))}
    if name in ("TTestInd", "KS2Samp", "Spearman", "NormPPF"):
        from scipy import stats
        a, b = r("sa.f64", "<f8"), r("sb.f64", "<f8")
        with Timer() as tm:
            if name == "TTestInd":
                s = stats.ttest_ind(a, b).statistic
            elif name == "KS2Samp":
                s = stats.ks_2samp(a, b).statistic
            elif name == "Spearman":
                s = stats.spearmanr(a, a + b).statistic
            else:
                s = stats.norm.ppf(np.linspace(1e-6, 1 - 1e-6, 1_000_000)).sum()
        return {"time_s": tm.s, "score": float(s)}

    # ---- AutoML (Optuna)
    if name in ("TPE", "GPBayesOpt"):
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.TPESampler(seed=0) if name == "TPE" else optuna.samplers.GPSampler(seed=0)
        study = optuna.create_study(sampler=sampler)
        with Timer() as tm:
            study.optimize(lambda t: branin(t.suggest_float("x", -5, 10), t.suggest_float("y", 0, 15)),
                           n_trials=200 if name == "TPE" else 50)
        return {"time_s": tm.s, "score": float(study.best_value)}

    # ---- classical meta-estimators and model selection (scikit-learn)
    if name in META:
        x, y = r("meta_x.f64", "<f8", (-1, 20)), r("meta_y.f64", "<f8")
        xtr, ytr, xte, yte = x[:37_500], y[:37_500], x[37_500:], y[37_500:]
        m = META[name]()
        with Timer() as tm:
            if name == "CrossValScore":
                from sklearn.model_selection import cross_val_score
                s = cross_val_score(m, xtr, ytr, cv=5).mean()
            elif name == "SelfTraining":
                yl = ytr.copy(); yl[np.arange(len(yl)) % 10 != 0] = -1
                m.fit(xtr, yl)
            else:
                m.fit(xtr, ytr)
        if name != "CrossValScore":
            s = (m.predict(xte) == yte).mean()
        return {"time_s": tm.s, "score": float(s)}

    # ---- evaluation metrics (scikit-learn)
    if name in ("ROCAUC", "LogLoss", "F1", "ARI", "Silhouette"):
        from sklearn import metrics
        yt, sc = r("m_ytrue.f64", "<f8"), r("m_score.f64", "<f8")
        with Timer() as tm:
            if name == "ROCAUC":
                s = metrics.roc_auc_score(yt, sc)
            elif name == "LogLoss":
                s = metrics.log_loss(yt, np.column_stack([1 - sc, sc]))
            elif name == "F1":
                s = metrics.f1_score(yt, (sc > 0.5).astype(float))
            elif name == "ARI":
                s = metrics.adjusted_rand_score(r("m_lab_a.f64", "<f8"), r("m_lab_b.f64", "<f8"))
            else:
                s = metrics.silhouette_score(r("sil_x.f64", "<f8", (-1, 10)), r("sil_lab.f64", "<f8"))
        return {"time_s": tm.s, "score": float(s)}
    raise SystemExit(f"no reference implementation for {name}")


def _meta():
    from sklearn import calibration, ensemble, model_selection, multiclass, semi_supervised
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.tree import DecisionTreeClassifier
    lr = lambda: LogisticRegression(max_iter=200)
    return {
        "Bagging": lambda: ensemble.BaggingClassifier(DecisionTreeClassifier(), n_estimators=10, n_jobs=-1,
                                                      random_state=0),
        "VotingSoft": lambda: ensemble.VotingClassifier([("lr", lr()), ("nb", GaussianNB()),
                                                         ("dt", DecisionTreeClassifier(max_depth=8))], voting="soft"),
        "Stacking": lambda: ensemble.StackingClassifier([("lr", lr()), ("dt", DecisionTreeClassifier(max_depth=8))],
                                                        final_estimator=lr(), cv=5),
        "OneVsRest": lambda: multiclass.OneVsRestClassifier(lr()),
        "OneVsOne": lambda: multiclass.OneVsOneClassifier(lr()),
        "CalibratedCV": lambda: calibration.CalibratedClassifierCV(GaussianNB(), method="sigmoid", cv=3),
        "SelfTraining": lambda: semi_supervised.SelfTrainingClassifier(lr(), threshold=0.9),
        "GridSearchCV": lambda: model_selection.GridSearchCV(lr(), {"C": [0.01, 0.1, 1.0, 10.0, 100.0]}, cv=5),
        "CrossValScore": lr,
    }


META = {k: None for k in ("Bagging", "VotingSoft", "Stacking", "OneVsRest", "OneVsOne", "CalibratedCV",
                          "SelfTraining", "GridSearchCV", "CrossValScore")}


def smape(a, f):
    a, f = np.asarray(a), np.asarray(f)
    return float(np.mean(2 * np.abs(f - a) / (np.abs(a) + np.abs(f))) * 100)


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def branin(x, y):
    return (y - 5.1 / (4 * math.pi ** 2) * x ** 2 + 5 / math.pi * x - 6) ** 2 + 10 * (1 - 1 / (8 * math.pi)) * math.cos(x) + 10


def sinusoidal(t, d):
    pos = np.arange(t)[:, None] / np.power(10_000.0, np.arange(0, d, 2)[None, :] / d)
    out = np.zeros((t, d), np.float32)
    out[:, 0::2], out[:, 1::2] = np.sin(pos), np.cos(pos)
    return out


# --------------------------------------------------------------------------------- job list
# group, name, reference library, workload, what the score is
JOBS = [
    ("timeseries", "ARIMA", "statsmodels", "ARIMA(2,1,1), 19,900 points, forecast 100", "sMAPE % (lower is better)"),
    ("timeseries", "AutoARIMA", "statsmodels grid", "p ≤ 3, q ≤ 2, d = 1 by AIC, 19,900 points", "sMAPE %"),
    ("timeseries", "HoltWinters", "statsmodels", "additive, season 24, 19,952 points, forecast 48", "sMAPE %"),
    ("timeseries", "SeasonalDecompose", "statsmodels", "1,000,000 points, period 24", "max |seasonal|"),
    ("timeseries", "ADF", "statsmodels", "100,000 points, 10 lags", "ADF statistic"),
    ("timeseries", "ACF", "statsmodels", "1,000,000 points, 50 lags", "lag-1 autocorrelation"),
    ("timeseries", "PACF", "statsmodels", "100,000 points, 20 lags", "lag-2 partial autocorrelation"),
    ("deep", "MLPTrain", "PyTorch", "20-256-256-2 MLP, 200k rows, 3 epochs, batch 256, Adam", "test accuracy"),
    ("deep", "MLPClassifier", "scikit-learn", "hidden 100, 100k rows, 10 epochs, batch 200", "test accuracy"),
    ("deep", "CNNTrain", "PyTorch", "2 conv layers, 10k 28×28 images, 2 epochs, batch 64", "test accuracy"),
    ("deep", "LSTMTrain", "PyTorch", "LSTM(8→64), 5k sequences × 50 steps, 3 epochs", "test accuracy"),
    ("deep", "GRUTrain", "PyTorch", "GRU(8→64), 5k sequences × 50 steps, 3 epochs", "test accuracy"),
    ("deep", "TransformerTrain", "PyTorch", "2 pre-norm blocks, d 64, 4 heads, 5k × 50, 3 epochs", "test accuracy"),
    ("deep", "AutogradMatmul", "PyTorch", "10 × (1024² matmul, tanh, sum, backward)", "iterations"),
    ("deep", "VAETrain", "PyTorch", "32-128-128-8 VAE, 20k rows, 10 epochs", "final epoch loss"),
    ("llm", "GPTTrain", "PyTorch", "4 layers, d 128, ctx 64, 300 steps × 16, AdamW", "final train loss"),
    ("llm", "GPTGenerate", "transformers", "4 layers, d 128, greedy 256 tokens with KV cache", "tokens"),
    ("llm", "FlashAttention", "PyTorch SDPA", "1,024 × 1,024 causal, 8 heads × 64", "mean output"),
    ("llm", "VectorSearch", "FAISS (flat)", "1,000 queries over 100k × 128, top 10", "k"),
    ("nlp", "BPETrain", "HF tokenizers", "20k documents, vocabulary 5,000", "vocabulary size"),
    ("nlp", "WordPieceTrain", "HF tokenizers", "20k documents, vocabulary 5,000", "vocabulary size"),
    ("nlp", "BPEEncode", "HF tokenizers", "encode 100k documents (3M words)", "tokens"),
    ("nlp", "Word2Vec", "gensim", "skip-gram, 100k documents, dim 100, 1 epoch", "vocabulary size"),
    ("nlp", "BM25", "rank_bm25", "index 100k documents + 200 queries", "queries"),
    ("nlp", "LDA", "scikit-learn", "5k documents, 10 topics", "topics"),
    ("nlp", "CountVectorizer", "scikit-learn", "20k documents, 2,000 features", "features"),
    ("nlp", "TfidfVectorizer", "scikit-learn", "20k documents, 2,000 features", "features"),
    ("nlp", "HashingVectorizer", "scikit-learn", "20k documents, 1,024 features", "features"),
    ("nlp", "TextClassifier", "scikit-learn", "TF-IDF (1–2-grams, 5,000) + logistic regression, 20k docs",
     "test accuracy"),
    ("vision", "GaussianBlur", "scikit-image", "2048² gray, σ = 2", "mean"),
    ("vision", "Sobel", "scikit-image", "2048² gray", "mean magnitude"),
    ("vision", "Otsu", "scikit-image", "2048² gray", "threshold"),
    ("vision", "ConnectedComponents", "scikit-image", "2048² binary, 4-connected", "components"),
    ("vision", "HOG", "scikit-image", "2048², 8×8 cells, 9 bins", "feature length"),
    ("vision", "Harris", "scikit-image", "2048², k 0.05, σ 1", "corners"),
    ("vision", "EqualizeHist", "scikit-image", "2048² gray", "mean"),
    ("vision", "Resize", "scikit-image", "2048² → 1024², bilinear", "mean"),
    ("vision", "NMS", "torchvision", "10,000 boxes, IoU 0.5", "boxes kept"),
    ("vision", "PNGDecode", "Pillow", "2048² RGB PNG → float", "pixels"),
    ("vision", "JPEGDecode", "Pillow", "2048² RGB JPEG → float", "pixels"),
    ("vision", "PNGEncode", "Pillow", "2048² RGB", "bytes"),
    ("vision", "JPEGEncode", "Pillow", "2048² RGB, quality 90", "bytes"),
    ("audio", "LogMel", "librosa", "60 s at 16 kHz, n_fft 512, hop 160, 40 mels", "frames"),
    ("audio", "MFCC", "librosa", "60 s, 13 coefficients", "frames"),
    ("audio", "PowerSpectrogram", "librosa", "60 s, n_fft 512, hop 160", "frames"),
    ("audio", "Resample", "librosa (soxr)", "60 s, 16 → 8 kHz", "samples"),
    ("audio", "WAVRead", "SciPy", "60 s 16-bit WAV → float", "samples"),
    ("audio", "FLACRead", "soundfile", "60 s 16-bit FLAC → float", "samples"),
    ("graph", "PageRank", "NetworkX", "100k nodes, 500k edges", "max rank"),
    ("graph", "Dijkstra", "NetworkX", "single source, 100k nodes, 500k edges", "sum of distances"),
    ("graph", "MST", "NetworkX", "100k nodes, 500k edges", "total weight"),
    ("graph", "Betweenness", "NetworkX", "2k nodes, 10k edges", "max centrality"),
    ("graph", "Closeness", "NetworkX", "2k nodes, 10k edges", "max centrality"),
    ("graph", "Clustering", "NetworkX", "100k nodes, 500k edges", "mean coefficient"),
    ("graph", "Louvain", "NetworkX", "100k nodes, 500k edges", "modularity"),
    ("graph", "LabelPropagationGraph", "NetworkX", "100k nodes, 500k edges", "modularity"),
    ("graph", "FloydWarshall", "NetworkX", "400 nodes, 4k edges", "sum of distances"),
    ("graph", "GCN", "PyTorch (dense)", "2k nodes, 2 layers, 200 epochs", "test accuracy"),
    ("rl", "DQN", "Stable-Baselines3", "CartPole (200 steps), 30k env steps", "greedy return (max 200)"),
    ("rl", "PPO", "Stable-Baselines3", "CartPole, 25k env steps", "greedy return"),
    ("rl", "A2C", "Stable-Baselines3", "CartPole, 50k env steps", "greedy return"),
    ("rl", "DDPG", "Stable-Baselines3", "Pendulum, 10k env steps", "greedy return (0 is perfect)"),
    ("rl", "TD3", "Stable-Baselines3", "Pendulum, 10k env steps", "greedy return (0 is perfect)"),
    ("probabilistic", "GaussianProcess", "scikit-learn", "2,000 rows × 5, fixed length scale", "test R²"),
    ("probabilistic", "GaussianProcessOpt", "scikit-learn", "2,000 rows, length scale fitted", "test R²"),
    ("probabilistic", "HMMFit", "hmmlearn", "3 states, 10 symbols, 100 × 1,000, 20 EM iterations",
     "log-likelihood per symbol"),
    ("probabilistic", "HMMViterbi", "hmmlearn", "1,000,000 symbols", "sum of states"),
    ("probabilistic", "ConformalRegressor", "MAPIE", "Ridge, 30k train / 10k calibration, α 0.1", "coverage"),
    ("probabilistic", "ConformalClassifier", "MAPIE", "logistic, 4 classes, α 0.1", "coverage"),
    ("numerical", "SVD", "NumPy", "2,000 × 500", "largest σ"),
    ("numerical", "Eigh", "NumPy", "1,000 × 1,000 symmetric", "largest λ"),
    ("numerical", "QR", "NumPy", "2,000 × 500", "|R₀₀|"),
    ("numerical", "Cholesky", "NumPy", "2,000 × 2,000", "L₀₀"),
    ("numerical", "Solve", "NumPy", "2,000 × 2,000", "x₀"),
    ("numerical", "Inverse", "NumPy", "1,000 × 1,000", "A⁻¹₀₀"),
    ("numerical", "Lstsq", "NumPy", "100,000 × 50", "β₀"),
    ("numerical", "Det", "SciPy", "1,000 × 1,000", "determinant"),
    ("numerical", "LBFGS", "SciPy", "Rosenbrock, 1,000 dimensions", "final f"),
    ("numerical", "NelderMead", "SciPy", "Rosenbrock, 8 dimensions", "final f"),
    ("numerical", "FFT", "NumPy", "2²⁰ complex", "|X₁|"),
    ("numerical", "RFFT", "NumPy", "2²⁰ real", "|X₁|"),
    ("numerical", "TTestInd", "SciPy", "2 × 1,000,000", "t"),
    ("numerical", "KS2Samp", "SciPy", "2 × 1,000,000", "D"),
    ("numerical", "Spearman", "SciPy", "1,000,000 pairs", "ρ"),
    ("numerical", "NormPPF", "SciPy", "1,000,000 evaluations", "sum"),
    ("automl", "TPE", "Optuna", "Branin, 200 trials", "best value (optimum 0.398)"),
    ("automl", "GPBayesOpt", "Optuna GPSampler", "Branin, 50 trials", "best value"),
    ("meta", "Bagging", "scikit-learn", "10 trees, 37.5k rows, 4 classes", "test accuracy"),
    ("meta", "VotingSoft", "scikit-learn", "logistic + Gaussian NB + tree", "test accuracy"),
    ("meta", "Stacking", "scikit-learn", "logistic + tree → logistic, 5-fold", "test accuracy"),
    ("meta", "OneVsRest", "scikit-learn", "logistic, 4 classes", "test accuracy"),
    ("meta", "OneVsOne", "scikit-learn", "logistic, 4 classes", "test accuracy"),
    ("meta", "CalibratedCV", "scikit-learn", "Gaussian NB, sigmoid, 3-fold", "test accuracy"),
    ("meta", "SelfTraining", "scikit-learn", "logistic, 90% unlabelled, threshold 0.9", "test accuracy"),
    ("meta", "GridSearchCV", "scikit-learn", "logistic, 5 C values, 5-fold", "test accuracy"),
    ("meta", "CrossValScore", "scikit-learn", "logistic, 5-fold", "mean CV accuracy"),
    ("metrics", "ROCAUC", "scikit-learn", "1,000,000 scores", "AUC"),
    ("metrics", "LogLoss", "scikit-learn", "1,000,000 rows", "log loss"),
    ("metrics", "F1", "scikit-learn", "1,000,000 rows", "F1"),
    ("metrics", "ARI", "scikit-learn", "1,000,000 labels, 20 clusters", "ARI"),
    ("metrics", "Silhouette", "scikit-learn", "10,000 × 10, 5 clusters", "silhouette"),
]
BY_NAME = {j[1]: j for j in JOBS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated job names")
    ap.add_argument("--group", help="comma-separated groups: " + ", ".join(sorted({j[0] for j in JOBS})))
    ap.add_argument("--profile", default="release", help="cargo profile for the DSML worker")
    ap.add_argument("--timeout", type=int, default=1200, help="seconds per job")
    ap.add_argument("--json", help="write results to this file")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        global META
        if any(g == "meta" and n == args.worker for g, n, *_ in JOBS):
            # only these jobs need scikit-learn: importing it next to FAISS loads two OpenMP
            # runtimes into one process, which hangs FAISS on Windows
            META = _meta()
        print(json.dumps(py_job(args.worker)))
        return
    only = [s for s in (args.only or "").split(",") if s]
    groups = [s for s in (args.group or "").split(",") if s]
    unknown = [s for s in only if s not in BY_NAME]
    if unknown:
        raise SystemExit(f"unknown jobs: {', '.join(unknown)}")
    make_data()
    import subprocess
    subprocess.run(["cargo", "build", "--profile", args.profile, "-p", "dsml", "--example", "bench_domains"],
                   cwd=ROOT, check=True)
    exe = os.path.join(ROOT, "target", args.profile, "examples", "bench_domains" + (".exe" if os.name == "nt" else ""))
    results = []
    for group, name, lib, work, metric in JOBS:
        if (only and name not in only) or (groups and group not in groups):
            continue
        row = {"group": group, "name": name, "library": lib, "workload": work, "metric": metric}
        for side, cmd in (("dsml", [exe, DATA, name]),
                          ("ref", [sys.executable, "-P", os.path.abspath(__file__), "--worker", name])):
            load = other_cpu_load(0.5)
            res, peak, err = run_job(cmd, args.timeout)
            row[side] = {"error": err, "peak_mb": round(peak), "other_cpu_load_pct": round(load, 1), **(res or {})}
            msg = err or f"time {res['time_s']:.4f}s  score {res['score']:.6g}"
            print(f"{group:13s} {name:24s} {side:5s} {msg}  peak {peak:.0f} MB", flush=True)
        a, b = row["dsml"], row["ref"]
        if a.get("ids") is not None and b.get("ids") is not None:
            row["agreement"] = float(np.mean(np.asarray(a.pop("ids")) == np.asarray(b.pop("ids"))))
        results.append(row)
        if args.json:
            with open(args.json, "w") as f:
                json.dump(results, f, indent=1)

    print("\n| group | job | reference | DSML (s) | reference (s) | DSML is | score DSML / reference |")
    print("|---|---|---|---|---|---|---|")
    for row in results:
        a, b = row["dsml"], row["ref"]
        if a["error"] or b["error"]:
            print(f"| {row['group']} | {row['name']} | {row['library']} | {a['error'] or round(a['time_s'], 4)} | "
                  f"{b['error'] or round(b['time_s'], 4)} | – | |")
            continue
        q = b["time_s"] / max(a["time_s"], 1e-9)
        verdict = f"{q:.1f}× faster" if q >= 1.15 else f"{1 / q:.1f}× slower" if q <= 1 / 1.15 else "about equal"
        agree = f" (agree {row['agreement']:.0%})" if "agreement" in row else ""
        print(f"| {row['group']} | {row['name']} | {row['library']} | {a['time_s']:.4f} | {b['time_s']:.4f} | "
              f"{verdict} | {a['score']:.4g} / {b['score']:.4g}{agree} |")


if __name__ == "__main__":
    main()
