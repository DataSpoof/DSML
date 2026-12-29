"""Benchmark the DSML algorithms that `bench_large.py` does not cover, against scikit-learn.

    python scripts/bench_algos.py [--only Lasso,DBSCAN] [--json out.json] [--profile release]

Each algorithm runs at a size that suits its complexity: 1M rows for linear-time methods, down to a few
thousand for O(n²) ones such as t-SNE and AffinityPropagation. Both libraries get identical data and
matching settings (see SPECS). Each job runs in its own process; wall time and the score are recorded.

Scores: accuracy (classifiers) or R² (regressors) on held-out rows; output columns (transformers);
adjusted Rand index against the generating blobs (clustering); ROC AUC of outlier scores (anomaly
detection); final KL divergence (t-SNE, lower is better).
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_large import ROOT, generate, other_cpu_load, run_job  # noqa: E402

# name, kind, data, train rows, shared params, prep, scikit-learn constructor
# prep: none | abs (|X|) | bin (integers 0..11) | nan (10% missing) | pos (y = exp(y / 2σ)) | x1 (first column)
SPECS = [
    # ---- linear models
    ("Lasso", "estimator", "reg", 1_000_000, {"alpha": 0.01}, "none",
     lambda: __import__("sklearn.linear_model").linear_model.Lasso(alpha=0.01)),
    ("ElasticNet", "estimator", "reg", 1_000_000, {"alpha": 0.01, "l1_ratio": 0.5}, "none",
     lambda: __import__("sklearn.linear_model").linear_model.ElasticNet(alpha=0.01, l1_ratio=0.5)),
    ("BayesianRidge", "estimator", "reg", 1_000_000, {}, "none",
     lambda: __import__("sklearn.linear_model").linear_model.BayesianRidge()),
    ("SGDRegressor", "estimator", "reg", 1_000_000, {}, "none",
     lambda: __import__("sklearn.linear_model").linear_model.SGDRegressor(random_state=0)),
    ("SGDClassifier", "estimator", "clf", 1_000_000, {}, "none",
     lambda: __import__("sklearn.linear_model").linear_model.SGDClassifier(random_state=0)),
    ("PoissonRegressor", "estimator", "reg", 1_000_000, {}, "pos",
     lambda: __import__("sklearn.linear_model").linear_model.PoissonRegressor()),
    ("GammaRegressor", "estimator", "reg", 1_000_000, {}, "pos",
     lambda: __import__("sklearn.linear_model").linear_model.GammaRegressor()),
    ("HuberRegressor", "estimator", "reg", 200_000, {}, "none",
     lambda: __import__("sklearn.linear_model").linear_model.HuberRegressor()),
    ("RANSACRegressor", "estimator", "reg", 200_000, {}, "none",
     lambda: __import__("sklearn.linear_model").linear_model.RANSACRegressor(random_state=0)),
    ("QuantileRegressor", "estimator", "reg", 20_000, {"quantile": 0.5, "alpha": 0.0}, "none",
     lambda: __import__("sklearn.linear_model").linear_model.QuantileRegressor(quantile=0.5, alpha=0.0,
                                                                               solver="highs")),
    ("TheilSenRegressor", "estimator", "reg", 10_000, {}, "none",
     lambda: __import__("sklearn.linear_model").linear_model.TheilSenRegressor(random_state=0)),
    ("IsotonicRegression", "estimator", "reg", 1_000_000, {}, "x1",
     lambda: __import__("sklearn.isotonic").isotonic.IsotonicRegression(out_of_bounds="clip")),
    # ---- trees and ensembles
    ("DecisionTreeRegressor", "estimator", "reg", 1_000_000, {"max_depth": 20}, "none",
     lambda: __import__("sklearn.tree").tree.DecisionTreeRegressor(max_depth=20, random_state=0)),
    ("ExtraTreesClassifier", "estimator", "clf", 200_000, {"n_estimators": 50, "max_depth": 20}, "none",
     lambda: __import__("sklearn.ensemble").ensemble.ExtraTreesClassifier(
         n_estimators=50, max_depth=20, n_jobs=-1, random_state=0)),
    ("ExtraTreesRegressor", "estimator", "reg", 200_000, {"n_estimators": 20, "max_depth": 16}, "none",
     lambda: __import__("sklearn.ensemble").ensemble.ExtraTreesRegressor(
         n_estimators=20, max_depth=16, n_jobs=-1, random_state=0)),
    ("AdaBoostClassifier", "estimator", "clf", 200_000, {"n_estimators": 50}, "none",
     lambda: __import__("sklearn.ensemble").ensemble.AdaBoostClassifier(n_estimators=50, random_state=0)),
    ("AdaBoostRegressor", "estimator", "reg", 200_000, {"n_estimators": 50}, "none",
     lambda: __import__("sklearn.ensemble").ensemble.AdaBoostRegressor(n_estimators=50, random_state=0)),
    ("GradientBoostingRegressor", "estimator", "reg", 200_000, {"n_estimators": 50}, "none",
     lambda: __import__("sklearn.ensemble").ensemble.GradientBoostingRegressor(n_estimators=50, random_state=0)),
    # ---- neighbors, naive Bayes, discriminant analysis, SVM, semi-supervised
    ("KNeighborsRegressor", "estimator", "reg", 200_000, {"n_neighbors": 5}, "none",
     lambda: __import__("sklearn.neighbors").neighbors.KNeighborsRegressor(n_neighbors=5, n_jobs=-1)),
    ("NearestCentroid", "estimator", "clf", 1_000_000, {}, "none",
     lambda: __import__("sklearn.neighbors").neighbors.NearestCentroid()),
    ("MultinomialNB", "estimator", "clf", 1_000_000, {}, "abs",
     lambda: __import__("sklearn.naive_bayes").naive_bayes.MultinomialNB()),
    ("ComplementNB", "estimator", "clf", 1_000_000, {}, "abs",
     lambda: __import__("sklearn.naive_bayes").naive_bayes.ComplementNB()),
    ("BernoulliNB", "estimator", "clf", 1_000_000, {}, "none",
     lambda: __import__("sklearn.naive_bayes").naive_bayes.BernoulliNB()),
    ("CategoricalNB", "estimator", "clf", 1_000_000, {}, "bin",
     lambda: __import__("sklearn.naive_bayes").naive_bayes.CategoricalNB(min_categories=12)),
    ("LinearDiscriminantAnalysis", "estimator", "clf", 1_000_000, {}, "none",
     lambda: __import__("sklearn.discriminant_analysis").discriminant_analysis.LinearDiscriminantAnalysis()),
    ("QuadraticDiscriminantAnalysis", "estimator", "clf", 1_000_000, {}, "none",
     lambda: __import__("sklearn.discriminant_analysis").discriminant_analysis.QuadraticDiscriminantAnalysis()),
    ("SVC", "estimator", "clf", 20_000, {}, "none",
     lambda: __import__("sklearn.svm").svm.SVC()),
    ("SVR", "estimator", "reg", 20_000, {}, "none",
     lambda: __import__("sklearn.svm").svm.SVR()),
    ("LabelPropagation", "estimator", "clf", 5_000, {}, "none",
     lambda: __import__("sklearn.semi_supervised").semi_supervised.LabelPropagation()),
    ("LabelSpreading", "estimator", "clf", 5_000, {}, "none",
     lambda: __import__("sklearn.semi_supervised").semi_supervised.LabelSpreading()),
    # ---- preprocessing and feature selection
    ("MinMaxScaler", "transformer", "clf", 1_000_000, {}, "none",
     lambda: __import__("sklearn.preprocessing").preprocessing.MinMaxScaler()),
    ("MaxAbsScaler", "transformer", "clf", 1_000_000, {}, "none",
     lambda: __import__("sklearn.preprocessing").preprocessing.MaxAbsScaler()),
    ("RobustScaler", "transformer", "clf", 1_000_000, {}, "none",
     lambda: __import__("sklearn.preprocessing").preprocessing.RobustScaler()),
    ("Normalizer", "transformer", "clf", 1_000_000, {}, "none",
     lambda: __import__("sklearn.preprocessing").preprocessing.Normalizer()),
    ("Binarizer", "transformer", "clf", 1_000_000, {}, "none",
     lambda: __import__("sklearn.preprocessing").preprocessing.Binarizer()),
    ("OneHotEncoder", "transformer", "clf", 1_000_000, {}, "bin",
     lambda: __import__("sklearn.preprocessing").preprocessing.OneHotEncoder(sparse_output=False,
                                                                           handle_unknown="ignore")),
    ("TargetEncoder", "transformer", "clf", 1_000_000, {"supervised": True}, "bin",
     lambda: __import__("sklearn.preprocessing").preprocessing.TargetEncoder(target_type="binary", random_state=0)),
    ("PowerTransformer", "transformer", "clf", 1_000_000, {}, "none",
     lambda: __import__("sklearn.preprocessing").preprocessing.PowerTransformer()),
    ("QuantileTransformer", "transformer", "clf", 1_000_000, {}, "none",
     lambda: __import__("sklearn.preprocessing").preprocessing.QuantileTransformer(random_state=0)),
    ("PolynomialFeatures", "transformer", "clf", 200_000, {"degree": 2}, "none",
     lambda: __import__("sklearn.preprocessing").preprocessing.PolynomialFeatures(degree=2)),
    ("KBinsDiscretizer", "transformer", "clf", 1_000_000, {"n_bins": 5, "strategy": "quantile"}, "none",
     lambda: __import__("sklearn.preprocessing").preprocessing.KBinsDiscretizer(
         n_bins=5, strategy="quantile", encode="ordinal", subsample=None)),
    ("SimpleImputer", "transformer", "clf", 1_000_000, {}, "nan",
     lambda: __import__("sklearn.impute").impute.SimpleImputer()),
    ("MissingIndicator", "transformer", "clf", 1_000_000, {}, "nan",
     lambda: __import__("sklearn.impute").impute.MissingIndicator()),
    ("KNNImputer", "transformer", "clf", 20_000, {}, "nan",
     lambda: __import__("sklearn.impute").impute.KNNImputer()),
    ("IterativeImputer", "transformer", "clf", 200_000, {}, "nan",
     lambda: (__import__("sklearn.experimental.enable_iterative_imputer"),
              __import__("sklearn.impute").impute.IterativeImputer(random_state=0))[1]),
    ("VarianceThreshold", "transformer", "clf", 1_000_000, {}, "none",
     lambda: __import__("sklearn.feature_selection").feature_selection.VarianceThreshold()),
    ("SelectKBest", "transformer", "clf", 1_000_000, {"k": 10, "supervised": True}, "none",
     lambda: __import__("sklearn.feature_selection").feature_selection.SelectKBest(k=10)),
    ("RFE", "transformer", "clf", 50_000, {"n_features_to_select": 10, "supervised": True}, "none",
     lambda: __import__("sklearn.feature_selection").feature_selection.RFE(
         __import__("sklearn.linear_model").linear_model.LogisticRegression(), n_features_to_select=10)),
    # ---- decomposition and manifold learning
    ("TruncatedSVD", "transformer", "clf", 1_000_000, {"n_components": 10}, "none",
     lambda: __import__("sklearn.decomposition").decomposition.TruncatedSVD(n_components=10, random_state=0)),
    ("IncrementalPCA", "transformer", "clf", 1_000_000, {"n_components": 10, "batch_size": 10000}, "none",
     lambda: __import__("sklearn.decomposition").decomposition.IncrementalPCA(n_components=10, batch_size=10000)),
    ("KernelPCA", "transformer", "clf", 5_000, {"n_components": 10, "gamma": 0.05}, "none",
     lambda: __import__("sklearn.decomposition").decomposition.KernelPCA(
         n_components=10, kernel="rbf", gamma=0.05, random_state=0)),
    ("FastICA", "transformer", "clf", 200_000, {"n_components": 10}, "none",
     lambda: __import__("sklearn.decomposition").decomposition.FastICA(n_components=10, random_state=0)),
    ("NMF", "transformer", "clf", 200_000, {"n_components": 10}, "abs",
     lambda: __import__("sklearn.decomposition").decomposition.NMF(n_components=10, random_state=0)),
    ("FactorAnalysis", "transformer", "clf", 200_000, {"n_components": 10}, "none",
     lambda: __import__("sklearn.decomposition").decomposition.FactorAnalysis(n_components=10, random_state=0)),
    ("TSNE", "tsne", "clf", 3_000, {"learning_rate": 200.0}, "none",
     lambda: __import__("sklearn.manifold").manifold.TSNE(learning_rate=200.0, init="random", random_state=0)),
    ("TSNE Barnes-Hut", "tsne", "clf", 20_000, {"learning_rate": 200.0, "barnes_hut": 1}, "none",
     lambda: __import__("sklearn.manifold").manifold.TSNE(learning_rate=200.0, init="random", random_state=0,
                                                          n_jobs=-1)),
    # ---- clustering (5 Gaussian blobs in 10 dimensions plus 3% uniform outliers)
    ("DBSCAN", "cluster", "blobs", 20_000, {"eps": 3.0, "min_samples": 5}, "none",
     lambda: __import__("sklearn.cluster").cluster.DBSCAN(eps=3.0, min_samples=5, n_jobs=-1)),
    ("OPTICS", "cluster", "blobs", 2_000, {"eps": 3.0, "min_samples": 5}, "none",
     lambda: __import__("sklearn.cluster").cluster.OPTICS(min_samples=5, cluster_method="dbscan", eps=3.0,
                                                           n_jobs=-1)),
    ("HDBSCAN", "cluster", "blobs", 20_000, {"min_cluster_size": 50}, "none",
     lambda: __import__("sklearn.cluster").cluster.HDBSCAN(min_cluster_size=50)),
    ("MeanShift", "cluster", "blobs", 3_000, {"bandwidth": 4.0}, "none",
     lambda: __import__("sklearn.cluster").cluster.MeanShift(bandwidth=4.0, n_jobs=-1)),
    ("AgglomerativeClustering", "cluster", "blobs", 20_000, {"n_clusters": 5}, "none",
     lambda: __import__("sklearn.cluster").cluster.AgglomerativeClustering(n_clusters=5, linkage="ward")),
    ("SpectralClustering", "cluster", "blobs", 5_000, {"n_clusters": 5, "gamma": 0.05}, "none",
     lambda: __import__("sklearn.cluster").cluster.SpectralClustering(n_clusters=5, gamma=0.05, random_state=0)),
    ("Birch", "cluster", "blobs", 200_000, {"threshold": 1.5, "n_clusters": 5}, "none",
     lambda: __import__("sklearn.cluster").cluster.Birch(threshold=1.5, n_clusters=5)),
    ("GaussianMixture", "cluster", "blobs", 1_000_000, {"n_components": 5}, "none",
     lambda: __import__("sklearn.mixture").mixture.GaussianMixture(n_components=5, random_state=0)),
    ("AffinityPropagation", "cluster", "blobs", 3_000, {}, "none",
     lambda: __import__("sklearn.cluster").cluster.AffinityPropagation(random_state=0)),
    # ---- anomaly detection (outliers are the positive class)
    ("IsolationForest", "anomaly", "blobs", 200_000, {}, "none",
     lambda: __import__("sklearn.ensemble").ensemble.IsolationForest(random_state=0, n_jobs=-1)),
    ("LocalOutlierFactor", "anomaly", "blobs", 50_000, {"n_neighbors": 20}, "none",
     lambda: __import__("sklearn.neighbors").neighbors.LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1)),
    ("EllipticEnvelope", "anomaly", "blobs", 200_000, {}, "none",
     lambda: __import__("sklearn.covariance").covariance.EllipticEnvelope(random_state=0)),
    ("OneClassSVM", "anomaly", "blobs", 20_000, {"nu": 0.05}, "none",
     lambda: __import__("sklearn.svm").svm.OneClassSVM(nu=0.05)),
]
BY_NAME = {s[0]: s for s in SPECS}


def generate_blobs(dirname, rows, test_rows, seed=7, d=10, k=5, outlier_frac=0.03):
    """k Gaussian blobs (unit variance) with centres in [-8, 8]^d, plus uniform outliers in [-12, 12]^d.
    y is the blob index, or -1 for an outlier."""
    if os.path.exists(os.path.join(dirname, "meta.json")):
        return
    os.makedirs(dirname, exist_ok=True)
    rng = np.random.default_rng(seed)
    centres = rng.uniform(-8, 8, (k, d))
    for split, n in (("tr", rows), ("te", test_rows)):
        n_out = int(n * outlier_frac)
        lab = rng.integers(0, k, n - n_out)
        x = np.vstack([centres[lab] + rng.standard_normal((n - n_out, d)), rng.uniform(-12, 12, (n_out, d))])
        y = np.concatenate([lab, -np.ones(n_out)]).astype(np.float64)
        order = rng.permutation(n)
        x[order].astype("<f8").tofile(os.path.join(dirname, f"X{split}.f64"))
        y[order].astype("<f8").tofile(os.path.join(dirname, f"y{split}.f64"))
    with open(os.path.join(dirname, "meta.json"), "w") as f:
        json.dump({"n_train": rows, "n_test": test_rows, "d": d, "task": "blobs"}, f)


def dataset(data, rows):
    test_rows = min(100_000, max(2_000, rows // 10))
    d = os.path.join(ROOT, "target", "bench_algos", f"{data}_{rows}")
    if data == "blobs":
        generate_blobs(d, rows, test_rows)
    else:
        generate(d, rows, test_rows, 20, data, seed=0 if data == "clf" else 1)
    return d


def apply_prep(prep, xtr, xte, ytr, yte):
    if prep == "abs":
        xtr, xte = np.abs(xtr), np.abs(xte)
    elif prep == "bin":
        xtr, xte = (np.clip(np.floor(x * 2 + 6), 0, 11) for x in (xtr, xte))
    elif prep == "nan":
        def holes(x):
            x = x.copy()
            i, j = np.indices(x.shape)
            x[(i * 7 + j * 13) % 10 == 0] = np.nan
            return x
        xtr, xte = holes(xtr), holes(xte)
    elif prep == "pos":
        sd = ytr.std()
        ytr, yte = np.exp(ytr / (2 * sd)), np.exp(yte / (2 * sd))
    elif prep == "x1":
        xtr, xte = xtr[:, :1], xte[:, :1]
    return xtr, xte, ytr, yte


def data_task(dirname):
    return json.load(open(os.path.join(dirname, "meta.json")))["task"]


def python_worker(name, dirname):
    _, kind, _, _, params, prep, ctor = BY_NAME[name]
    meta = json.load(open(os.path.join(dirname, "meta.json")))
    f = lambda n: np.fromfile(os.path.join(dirname, n), dtype="<f8")
    xtr, ytr = f("Xtr.f64").reshape(-1, meta["d"]), f("ytr.f64")
    xte, yte = f("Xte.f64").reshape(-1, meta["d"]), f("yte.f64")
    xtr, xte, ytr, yte = apply_prep(prep, xtr, xte, ytr, yte)
    m = ctor()
    from sklearn import metrics
    t = time.perf_counter()
    if kind == "estimator":
        m.fit(xtr, ytr); fit = time.perf_counter() - t
        t = time.perf_counter(); p = m.predict(xte); pred = time.perf_counter() - t
        # explicit metrics: GLM .score() is D², not R², in scikit-learn
        score = metrics.accuracy_score(yte, p) if data_task(dirname) == "clf" else metrics.r2_score(yte, p)
    elif kind == "transformer":
        z = m.fit_transform(xtr, ytr) if params.get("supervised") else m.fit_transform(xtr)
        fit = time.perf_counter() - t
        t = time.perf_counter(); m.transform(xte); pred = time.perf_counter() - t
        score = z.shape[1]
    elif kind == "cluster":
        labels = m.fit_predict(xtr); fit = time.perf_counter() - t; pred = 0.0
        score = metrics.adjusted_rand_score(ytr.astype(int), labels)
    elif kind == "anomaly":
        m.fit(xtr); fit = time.perf_counter() - t
        t = time.perf_counter(); s = -m.score_samples(xte); pred = time.perf_counter() - t
        score = metrics.roc_auc_score(yte < 0, s)
    else:  # tsne
        m.fit_transform(xtr); fit = time.perf_counter() - t; pred = 0.0
        score = m.kl_divergence_
    return {"fit_s": fit, "predict_s": pred, "score": float(score)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated algorithm names")
    ap.add_argument("--profile", default="release", help="cargo profile for the DSML worker")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per job")
    ap.add_argument("--json", help="write results to this file")
    ap.add_argument("--max-load", type=float, default=10.0,
                    help="warn when other processes use more than this percent of all cores")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply every dataset size by this (at least 1,000 rows); for quick checks")
    ap.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        print(json.dumps(python_worker(*args.worker)))
        return

    only = [s for s in (args.only or "").split(",") if s]
    unknown = [s for s in only if s not in BY_NAME]
    if unknown:
        raise SystemExit(f"unknown algorithms: {', '.join(unknown)}")
    subprocess_build = ["cargo", "build", "--profile", args.profile, "-p", "dsml-learn", "--example", "bench_algos"]
    __import__("subprocess").run(subprocess_build, cwd=ROOT, check=True)
    prof = "release" if args.profile == "release" else args.profile
    exe = os.path.join(ROOT, "target", prof, "examples", "bench_algos" + (".exe" if os.name == "nt" else ""))

    results = []
    for name, kind, data, rows, params, prep, _ in SPECS:
        if only and name not in only:
            continue
        rows = max(1_000, int(rows * args.scale))
        d = dataset(data, rows)
        row = {"name": name, "kind": kind, "rows": rows}
        for lib, cmd in (("dsml", [exe, d, kind, name, json.dumps(params), prep]),
                         ("sklearn", [sys.executable, os.path.abspath(__file__), "--worker", name, d])):
            load = other_cpu_load()
            if load > args.max_load:
                print(f"warning: other processes are using {load:.0f}% of the CPU; timings will be inflated",
                      file=sys.stderr, flush=True)
            r, peak, err = run_job(cmd, args.timeout)
            row[lib] = {"error": err, "peak_mb": round(peak), "other_cpu_load_pct": round(load, 1), **(r or {})}
            msg = err or f"fit {r['fit_s']:.3f}s  predict {r['predict_s']:.3f}s  score {r['score']:.4f}"
            print(f"{name:30s} {lib:8s} {msg}  peak {peak:.0f} MB", flush=True)
        results.append(row)

    print("\n| algorithm | rows | DSML fit (s) | scikit-learn fit (s) | DSML is | score DSML / scikit-learn |")
    print("|---|---|---|---|---|---|")
    for r in results:
        a, b = r["dsml"], r["sklearn"]
        if a["error"] or b["error"]:
            print(f"| {r['name']} | {r['rows']:,} | {a['error'] or round(a['fit_s'], 3)} | "
                  f"{b['error'] or round(b['fit_s'], 3)} | – | |")
            continue
        ratio = b["fit_s"] / max(a["fit_s"], 1e-9)
        verdict = (f"{ratio:.1f}x faster" if ratio >= 1.15 else f"{1 / ratio:.1f}x slower" if ratio <= 1 / 1.15
                   else "about equal")
        print(f"| {r['name']} | {r['rows']:,} | {a['fit_s']:.3f} | {b['fit_s']:.3f} | {verdict} | "
              f"{a['score']:.4f} / {b['score']:.4f} |")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
