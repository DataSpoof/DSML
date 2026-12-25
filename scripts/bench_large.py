"""Large-dataset benchmark: DSML vs scikit-learn (and LightGBM / XGBoost when installed).

Every (model, library) pair runs in its own process, so each row reports that job's own
peak memory as well as fit time, predict time and test score. All libraries get the same
data and the same hyper-parameters.

    python scripts/bench_large.py                       # 1M training rows x 20 features
    python scripts/bench_large.py --rows 10000000       # 10M rows (needs ~8 GB free RAM)
    python scripts/bench_large.py --only Random,Hist --libs dsml,sklearn
    python scripts/bench_large.py --json benchmarks/large.json

DSML runs through the `bench_large` example of `dsml-learn` (built with --profile, default
release). Data is synthetic: a non-linear classification task and a regression task, plus a
CSV and a Parquet copy of the classification training set for the loading benchmarks.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# name, task, kind, dsml registry name, params (shared), sklearn ctor, lightgbm ctor, xgboost ctor
# predict_rows limits prediction to the first N test rows (for O(n) per-query methods).
SUITE = [
    ("DecisionTreeClassifier", "clf", "estimator", {"max_depth": 20}, None),
    ("RandomForestClassifier", "clf", "estimator", {"n_estimators": 50, "max_depth": 20}, None),
    ("GradientBoostingClassifier", "clf", "estimator", {"n_estimators": 50}, None),
    ("HistGradientBoostingClassifier", "clf", "estimator", {"max_iter": 100}, None),
    ("LogisticRegression", "clf", "estimator", {"max_iter": 100}, None),
    ("GaussianNB", "clf", "estimator", {}, None),
    ("LinearSVC", "clf", "estimator", {}, None),
    ("KNeighborsClassifier", "clf", "estimator", {"n_neighbors": 5}, 2000),
    ("LinearRegression", "reg", "estimator", {}, None),
    ("Ridge", "reg", "estimator", {"alpha": 1.0}, None),
    ("RandomForestRegressor", "reg", "estimator", {"n_estimators": 20, "max_depth": 16}, None),
    ("HistGradientBoostingRegressor", "reg", "estimator", {"max_iter": 100}, None),
    ("StandardScaler", "clf", "transformer", {}, None),
    ("PCA", "clf", "transformer", {"n_components": 10}, None),
    ("KMeans", "clf", "kmeans", {"n_clusters": 8, "n_init": 1, "max_iter": 100}, None),
    ("MiniBatchKMeans", "clf", "minibatch_kmeans", {"n_clusters": 8, "batch_size": 1024, "max_iter": 100}, None),
    ("read_csv", "clf", "csv", {}, None),
    ("read_parquet", "clf", "parquet", {}, None),
]


def sklearn_model(name, p):
    from sklearn import cluster, decomposition, ensemble, linear_model, naive_bayes, neighbors, preprocessing, svm, tree
    m = {
        "DecisionTreeClassifier": lambda: tree.DecisionTreeClassifier(random_state=0, **p),
        "RandomForestClassifier": lambda: ensemble.RandomForestClassifier(n_jobs=-1, random_state=0, **p),
        "GradientBoostingClassifier": lambda: ensemble.GradientBoostingClassifier(random_state=0, **p),
        "HistGradientBoostingClassifier": lambda: ensemble.HistGradientBoostingClassifier(early_stopping=False, random_state=0, **p),
        "LogisticRegression": lambda: linear_model.LogisticRegression(**p),
        "GaussianNB": lambda: naive_bayes.GaussianNB(),
        "LinearSVC": lambda: svm.LinearSVC(random_state=0),
        "KNeighborsClassifier": lambda: neighbors.KNeighborsClassifier(n_jobs=-1, **p),
        "LinearRegression": lambda: linear_model.LinearRegression(),
        "Ridge": lambda: linear_model.Ridge(**p),
        "RandomForestRegressor": lambda: ensemble.RandomForestRegressor(n_jobs=-1, random_state=0, **p),
        "HistGradientBoostingRegressor": lambda: ensemble.HistGradientBoostingRegressor(early_stopping=False, random_state=0, **p),
        "StandardScaler": lambda: preprocessing.StandardScaler(),
        "PCA": lambda: decomposition.PCA(random_state=0, **p),
        "KMeans": lambda: cluster.KMeans(random_state=0, **p),
        "MiniBatchKMeans": lambda: cluster.MiniBatchKMeans(random_state=0, n_init=1, **p),
    }
    return m[name]() if name in m else None


def lightgbm_model(name, p):
    import lightgbm as lgb
    common = dict(n_estimators=p.get("max_iter", 100), num_leaves=31, learning_rate=0.1,
                  min_child_samples=20, verbose=-1, random_state=0)
    return {"HistGradientBoostingClassifier": lambda: lgb.LGBMClassifier(**common),
            "HistGradientBoostingRegressor": lambda: lgb.LGBMRegressor(**common)}.get(name, lambda: None)()


def xgboost_model(name, p):
    import xgboost as xgb
    common = dict(n_estimators=p.get("max_iter", 100), tree_method="hist", grow_policy="lossguide",
                  max_leaves=31, max_depth=0, learning_rate=0.1, min_child_weight=1, random_state=0)
    return {"HistGradientBoostingClassifier": lambda: xgb.XGBClassifier(**common),
            "HistGradientBoostingRegressor": lambda: xgb.XGBRegressor(**common)}.get(name, lambda: None)()


# ------------------------------------------------------------------------------ data

def generate(dirname, rows, test_rows, d, task, seed):
    meta = os.path.join(dirname, "meta.json")
    if os.path.exists(meta):
        return
    os.makedirs(dirname, exist_ok=True)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(d) * (np.arange(d) < max(2, d // 2))
    for split, n in (("tr", rows), ("te", test_rows)):
        with open(os.path.join(dirname, f"X{split}.f64"), "wb") as fx, open(os.path.join(dirname, f"y{split}.f64"), "wb") as fy:
            for start in range(0, n, 500_000):
                m = min(500_000, n - start)
                x = rng.standard_normal((m, d))
                signal = x @ w + 1.5 * np.sin(2 * x[:, 0]) * x[:, 1] + (x[:, 2] > 0.5)
                if task == "clf":
                    y = (signal + rng.logistic(size=m) > 0).astype(np.float64)
                else:
                    y = signal + 0.3 * rng.standard_normal(m)
                x.astype("<f8").tofile(fx)
                y.astype("<f8").tofile(fy)
    with open(meta, "w") as f:
        json.dump({"n_train": rows, "n_test": test_rows, "d": d, "task": task}, f)


def write_tables(dirname, d):
    """CSV and Parquet copies of the classification training set (features + y)."""
    import pyarrow as pa
    import pyarrow.csv as pcsv
    import pyarrow.parquet as pq
    csv_path, pq_path = os.path.join(dirname, "train.csv"), os.path.join(dirname, "train.parquet")
    if os.path.exists(csv_path) and os.path.exists(pq_path):
        return csv_path, pq_path
    x = np.fromfile(os.path.join(dirname, "Xtr.f64"), dtype="<f8").reshape(-1, d)
    y = np.fromfile(os.path.join(dirname, "ytr.f64"), dtype="<f8")
    cols = {f"x{j}": x[:, j] for j in range(d)}
    cols["y"] = y
    table = pa.table(cols)
    pcsv.write_csv(table, csv_path)
    pq.write_table(table, pq_path, row_group_size=131072)
    return csv_path, pq_path


def load(dirname):
    meta = json.load(open(os.path.join(dirname, "meta.json")))
    d = meta["d"]
    f = lambda n: np.fromfile(os.path.join(dirname, n), dtype="<f8")
    return f("Xtr.f64").reshape(-1, d), f("ytr.f64"), f("Xte.f64").reshape(-1, d), f("yte.f64")


# ------------------------------------------------------------------------------ workers

def python_worker(lib, name, kind, dirname, params, predict_rows, path):
    if kind in ("csv", "parquet"):
        import pyarrow.csv as pcsv
        import pyarrow.parquet as pq
        t = time.perf_counter()
        table = pcsv.read_csv(path) if kind == "csv" else pq.read_table(path)
        m = np.column_stack([c.to_numpy() for c in table.columns])
        return {"fit_s": time.perf_counter() - t, "predict_s": 0.0, "score": float(m.shape[0])}
    xtr, ytr, xte, yte = load(dirname)
    if predict_rows:
        xte, yte = xte[:predict_rows], yte[:predict_rows]
    params = dict(params)
    cats = params.pop("categorical_features", None)
    cats = [int(c) for c in cats.split(",")] if cats else None
    model = {"sklearn": sklearn_model, "lightgbm": lightgbm_model, "xgboost": xgboost_model}[lib](name, params)
    if model is None:
        return None
    fit_kw = {}
    if cats and lib == "sklearn":
        model.set_params(categorical_features=cats)
    elif cats and lib == "lightgbm":
        fit_kw["categorical_feature"] = cats
    elif cats:
        return None  # XGBoost needs pandas category dtypes for native categories
    t = time.perf_counter()
    if kind == "transformer":
        model.fit_transform(xtr)
        return {"fit_s": time.perf_counter() - t, "predict_s": 0.0, "score": None}
    model.fit(xtr, ytr, **fit_kw) if kind == "estimator" else model.fit(xtr)
    fit = time.perf_counter() - t
    t = time.perf_counter()
    pred = model.predict(xte)
    p_s = time.perf_counter() - t
    if kind != "estimator":
        return {"fit_s": fit, "predict_s": p_s, "score": None}
    if name.endswith("Regressor") or name in ("LinearRegression", "Ridge"):
        score = 1 - ((pred - yte) ** 2).sum() / ((yte - yte.mean()) ** 2).sum()
    else:
        score = float((pred == yte).mean())
    return {"fit_s": fit, "predict_s": p_s, "score": float(score)}


def run_job(cmd, timeout):
    """Run a job, polling its memory; return (result dict | None, peak MB, error)."""
    import psutil
    import tempfile
    # output goes to temporary files, not pipes: a child that writes more than a pipe buffer
    # (warnings, progress logs) would otherwise block until the timeout, because the pipes
    # are only read after the child exits
    with tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as fo, \
            tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace") as fe:
        proc = subprocess.Popen(cmd, stdout=fo, stderr=fe, text=True)
        ps = psutil.Process(proc.pid)
        peak, start = 0, time.time()
        while proc.poll() is None:
            try:
                mi = ps.memory_info()
                peak = max(peak, getattr(mi, "peak_wset", 0) or mi.rss)
            except psutil.Error:
                pass
            if time.time() - start > timeout:
                proc.kill()
                proc.wait()
                return None, peak / 2**20, f"timeout after {timeout}s"
            time.sleep(0.05)
        fo.seek(0)
        fe.seek(0)
        out, err = fo.read(), fe.read()
    if proc.returncode != 0:
        return None, peak / 2**20, (err.strip().splitlines() or ["failed"])[-1][:200]
    lines = [l for l in out.splitlines() if l.startswith("{")]
    if not lines or lines[-1] == "null":
        return None, peak / 2**20, "not supported"
    return json.loads(lines[-1]), peak / 2**20, None


def other_cpu_load(seconds=1.0):
    """CPU use (percent of all cores) by processes other than this one and its children, sampled
    for `seconds`. Background jobs inflate timings, so the harness reports this with each result."""
    import psutil
    me = psutil.Process()
    mine = {me.pid} | {c.pid for c in me.children(recursive=True)}
    procs = [p for p in psutil.process_iter() if p.pid not in mine and p.pid != 0]
    for p in procs:
        try:
            p.cpu_percent(None)
        except psutil.Error:
            pass
    time.sleep(seconds)
    total = 0.0
    for p in procs:
        try:
            total += p.cpu_percent(None)
        except psutil.Error:
            pass
    return total / (os.cpu_count() or 1)


def check_dataset(d):
    """Fail early, with a clear message, when a --data directory is incomplete or truncated."""
    meta = json.load(open(os.path.join(d, "meta.json")))
    for s, n in (("tr", meta["n_train"]), ("te", meta["n_test"])):
        for name, want in ((f"X{s}.f64", 8 * n * meta["d"]), (f"y{s}.f64", 8 * n)):
            path = os.path.join(d, name)
            got = os.path.getsize(path) if os.path.exists(path) else None
            if got != want:
                raise SystemExit(f"{path}: {got} bytes, expected {want} from meta.json "
                                 "(incomplete download? rerun scripts/fetch_datasets.py)")
    return meta


def accuracy_se(score, n):
    """Standard error of an accuracy measured on n test rows."""
    return (score * (1 - score) / n) ** 0.5 if n else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--test-rows", type=int, default=100_000)
    ap.add_argument("--features", type=int, default=20)
    ap.add_argument("--libs", default="dsml,sklearn,lightgbm,xgboost")
    ap.add_argument("--only", help="comma-separated substrings of model names to run")
    ap.add_argument("--profile", default="release", help="cargo profile for the DSML binary")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per job")
    ap.add_argument("--json", help="write results to this file")
    ap.add_argument("--data", help="existing dataset directory (meta.json + Xtr/ytr/Xte/yte .f64); "
                    "runs only the boosting classifier on it")
    ap.add_argument("--max-iter", type=int, default=100, help="boosting rounds with --data")
    ap.add_argument("--categorical", action="store_true",
                    help="with --data: use meta.json's categorical feature list natively")
    ap.add_argument("--max-load", type=float, default=10.0,
                    help="warn when other processes use more than this percent of all cores")
    ap.add_argument("--worker", nargs=7, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        lib, name, kind, dirname, params, predict_rows, path = args.worker
        r = python_worker(lib, name, kind, dirname, json.loads(params), int(predict_rows) or None, path)
        print(json.dumps(r))
        return

    libs = [l for l in args.libs.split(",") if l]
    for lib in ("lightgbm", "xgboost"):
        if lib in libs:
            try:
                __import__(lib)
            except ImportError:
                print(f"note: {lib} is not installed; skipping it", file=sys.stderr)
                libs.remove(lib)
    suite = SUITE
    if args.data:
        dirs = {"clf": args.data, "reg": args.data}
        meta = check_dataset(args.data)
        p = {"max_iter": args.max_iter}
        if args.categorical:
            p["categorical_features"] = ",".join(str(c) for c in meta["categorical"])
        suite = [("HistGradientBoostingClassifier", "clf", "estimator", p, None)]
        csv_path = pq_path = ""
        args.rows, args.features, args.test_rows = meta["n_train"], meta["d"], meta["n_test"]
    else:
        base = os.path.join(ROOT, "target", "bench_large", f"{args.rows}x{args.features}")
        dirs = {t: os.path.join(base, t) for t in ("clf", "reg")}
        for i, (t, dname) in enumerate(dirs.items()):
            generate(dname, args.rows, args.test_rows, args.features, t, seed=i)
        csv_path, pq_path = write_tables(dirs["clf"], args.features)

    if "dsml" in libs:
        subprocess.run(["cargo", "build", "--profile", args.profile, "-p", "dsml-learn", "--example", "bench_large"],
                       cwd=ROOT, check=True)
        prof_dir = "release" if args.profile == "release" else args.profile
        exe = os.path.join(ROOT, "target", prof_dir, "examples", "bench_large" + (".exe" if os.name == "nt" else ""))

    only = [s for s in (args.only or "").split(",") if s]
    results = []
    for name, task, kind, params, predict_rows in suite:
        if only and not any(o in name for o in only):
            continue
        dname = dirs[task]
        path = csv_path if kind == "csv" else pq_path if kind == "parquet" else ""
        for lib in libs:
            if kind in ("csv", "parquet") and lib not in ("dsml", "sklearn"):
                continue  # loaders: DSML vs pyarrow (reported under "sklearn" = the Python stack)
            if lib == "dsml":
                p = dict(params, path=path) if path else params
                cmd = [exe, dname, kind, name, json.dumps(p)] + ([str(predict_rows)] if predict_rows else [])
            else:
                cmd = [sys.executable, os.path.abspath(__file__), "--worker", lib, name, kind, dname,
                       json.dumps(params), str(predict_rows or 0), path]
            load = other_cpu_load()
            if load > args.max_load:
                print(f"warning: other processes are using {load:.0f}% of the CPU; timings will be inflated",
                      file=sys.stderr, flush=True)
            r, peak, err = run_job(cmd, args.timeout)
            if err == "not supported":
                continue
            label = "pyarrow" if kind in ("csv", "parquet") and lib == "sklearn" else lib
            row = {"model": name, "lib": label, "peak_mb": round(peak), "error": err,
                   "accuracy": task == "clf" and kind == "estimator",
                   "other_cpu_load_pct": round(load, 1)}
            if r:
                row.update({k: r[k] for k in ("fit_s", "predict_s", "score")})
            results.append(row)
            msg = err or f"fit {r['fit_s']:.2f}s  predict {r['predict_s']:.3f}s  score {r['score']}"
            print(f"{name:32s} {label:9s} {msg}  peak {peak:.0f} MB", flush=True)

    print(f"\n{args.rows:,} training rows x {args.features} features, {args.test_rows:,} test rows; "
          f"{platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs\n")
    busy = [r for r in results if r["other_cpu_load_pct"] > args.max_load]
    if busy:
        print(f"warning: {len(busy)} of {len(results)} jobs ran while other processes used over "
              f"{args.max_load:.0f}% of the CPU; rerun them on a quiet machine before comparing timings\n")
    print("| model | library | fit (s) | predict (s) | score | peak memory (MB) |")
    print("|---|---|---|---|---|---|")
    for r in results:
        if r["error"]:
            print(f"| {r['model']} | {r['lib']} | {r['error']} | | | {r['peak_mb']} |")
        else:
            sc = "" if r["score"] is None else f"{r['score']:.4f}"
            if sc and r["accuracy"] and 0 < r["score"] < 1:
                # accuracy: show the standard error, so gaps smaller than ~2 SE read as noise
                sc += f" +/- {accuracy_se(r['score'], args.test_rows):.4f}"
            print(f"| {r['model']} | {r['lib']} | {r['fit_s']:.2f} | {r['predict_s']:.3f} | {sc} | {r['peak_mb']} |")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump({"rows": args.rows, "features": args.features, "test_rows": args.test_rows,
                       "results": results}, f, indent=1)


if __name__ == "__main__":
    main()
