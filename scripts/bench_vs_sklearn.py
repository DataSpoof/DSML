"""DSML vs scikit-learn on identical data and hyper-parameters.

Runs the Rust example `bench_vs_sklearn` (which writes the datasets as .npy and times DSML),
then times scikit-learn on the same files and prints a Markdown table.

    python scripts/bench_vs_sklearn.py
    python scripts/bench_vs_sklearn.py --json out.json --baseline benchmarks/baseline.json

With --baseline, the run fails if any DSML/scikit-learn time ratio is more than --tolerance
(default 2.0) times worse than the baseline's in three measurements in a row. Ratios are far more
stable across machines than raw times. Timings too short to compare (NOISE_FLOOR_MS) are left out.

Timings are medians: 3 fits, 5 batch predictions, 201 single-row predictions. Single-row
predictions use n_jobs=1 for scikit-learn (its fastest setting for one row).
scikit-learn uses all cores where it supports it (n_jobs=-1; OpenMP for HistGradientBoosting and
KMeans; multithreaded BLAS for linear algebra). DSML uses all cores in its parallel estimators.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (GradientBoostingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "target", "bench_vs_sklearn")


def median(runs, f):
    t = []
    for _ in range(runs):
        s = time.perf_counter()
        f()
        t.append(time.perf_counter() - s)
    return sorted(t)[len(t) // 2]


def load(name):
    d = {k: np.load(os.path.join(DATA, f"{name}_{k}.npy")) for k in ("xtr", "ytr", "xte", "yte")}
    d["ytr"] = d["ytr"].ravel()
    d["yte"] = d["yte"].ravel()
    return d


def bench(model, d, regression):
    fit = median(3, lambda: model.fit(d["xtr"], d["ytr"]))
    pred = median(5, lambda: model.predict(d["xte"]))
    one = d["xte"][:1]
    if "n_jobs" in model.get_params():
        # one row: a thread pool only adds overhead, so give scikit-learn its fastest setting
        model.set_params(n_jobs=1)
    single = median(201, lambda: model.predict(one))
    yhat = model.predict(d["xte"])
    if regression:
        score = 1 - ((yhat - d["yte"]) ** 2).sum() / ((d["yte"] - d["yte"].mean()) ** 2).sum()
    else:
        score = (yhat == d["yte"]).mean()
    return fit * 1e3, pred * 1e3, single * 1e6, score


# Timings below these change by 2x from run to run without any change to the code.
NOISE_FLOOR_MS = {"fit": 0.5, "batch_predict": 0.5, "single_row_predict": 0.001}
KINDS = ("fit", "batch_predict", "single_row_predict")


def measure():
    """Time both libraries once: ({task: DSML values}, {task: scikit-learn values})."""
    out = subprocess.run(
        ["cargo", "run", "--release", "-q", "-p", "dsml", "--example", "bench_vs_sklearn", "--", DATA],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout
    dsml = {}
    for line in out.strip().splitlines():
        name, *vals = line.split("\t")
        dsml[name] = [None if v == "-" else float(v) for v in vals]

    cls, reg, svc = load("cls"), load("reg"), load("svc")
    sk = {
        "LogisticRegression": bench(LogisticRegression(max_iter=200), cls, False),
        "GaussianNB": bench(GaussianNB(), cls, False),
        "KNeighborsClassifier": bench(KNeighborsClassifier(n_neighbors=5, n_jobs=-1), cls, False),
        "DecisionTreeClassifier": bench(DecisionTreeClassifier(random_state=0), cls, False),
        "RandomForestClassifier": bench(RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0), cls, False),
        "GradientBoostingClassifier": bench(GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=0), cls, False),
        "HistGradientBoostingClassifier": bench(HistGradientBoostingClassifier(max_iter=100, early_stopping=False, random_state=0), cls, False),
        "SVC": bench(SVC(C=1.0, gamma="scale"), svc, False),
        "LinearRegression": bench(LinearRegression(), reg, True),
        "Ridge": bench(Ridge(alpha=1.0), reg, True),
        "RandomForestRegressor": bench(RandomForestRegressor(n_estimators=100, max_features=1.0, n_jobs=-1, random_state=0), reg, True),
    }
    x = cls["xtr"]
    sk["KMeans"] = (median(3, lambda: KMeans(8, n_init=10, max_iter=300, tol=1e-4, random_state=0).fit_predict(x)) * 1e3, None, None, None)
    sk["PCA"] = (median(5, lambda: PCA(10).fit_transform(x)) * 1e3, None, None, None)
    sk["StandardScaler"] = (median(5, lambda: StandardScaler().fit_transform(x)) * 1e3, None, None, None)
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((512, 512)), rng.standard_normal((512, 512))
    sk["matmul 512x512"] = (median(5, lambda: a @ b) * 1e3, None, None, None)
    return dsml, sk


def ratios_of(dsml, sk):
    """DSML time / scikit-learn time per "task/measurement"; lower is better for DSML."""
    return {f"{name}/{kind}": dsml[name][i] / s[i] for name, s in sk.items()
            for i, kind in enumerate(KINDS) if s[i] and dsml[name][i] is not None}


def too_short(key, dsml):
    """Whether DSML's time for "task/measurement" is too short to compare."""
    name, kind = key.rsplit("/", 1)
    value = dsml[name][KINDS.index(kind)]
    return (value / 1e3 if kind == "single_row_predict" else value) < NOISE_FLOOR_MS[kind]


def regressions(dsml, sk, base, tolerance):
    """The measurements that got more than `tolerance` times worse: {key: ratio}."""
    return {k: r for k, r in ratios_of(dsml, sk).items()
            if k in base and r > base[k] * tolerance and not too_short(k, dsml)}


def check(dsml, sk, base, tolerance, again=measure, repeats=2):
    """Compare with the baseline and return the exit code. Only a slowdown that shows in
    every one of `repeats` further measurements counts."""
    ratios = ratios_of(dsml, sk)
    if set(ratios) != set(base):
        print("\nThe measurements and the baseline differ, so record a new baseline: "
              + ", ".join(sorted(set(ratios) ^ set(base))))
        return 1
    skipped = sum(too_short(k, dsml) for k in ratios)
    worse = regressions(dsml, sk, base, tolerance)
    for _ in range(repeats):
        if not worse:
            break
        print("\nMeasuring again, because these looked slower: " + ", ".join(worse), flush=True)
        now = regressions(*again(), base, tolerance)
        worse = {k: min(r, now[k]) for k, r in worse.items() if k in now}
    if worse:
        print(f"\nRegressions (DSML/sklearn time ratio more than {tolerance}x worse than the "
              f"baseline in all {repeats + 1} measurements):")
        for k, r in worse.items():
            print(f"  {k}: baseline {base[k]:.3g}, now {r:.3g}")
        return 1
    print(f"\nNo regressions ({len(ratios)} ratios, tolerance {tolerance}x; "
          f"{skipped} timings were too short to compare).")
    return 0


def print_table(dsml, sk):
    def ratio(sk_v, ds_v):
        if sk_v is None or ds_v is None:
            return "–"
        r = sk_v / ds_v
        return f"**{r:.1f}× faster**" if r >= 1.05 else (f"{1 / r:.1f}× slower" if r <= 0.95 else "about equal")

    def ms(v):
        return "–" if v is None else (f"{v:.0f}" if v >= 100 else f"{v:.1f}" if v >= 1 else f"{v:.2f}")

    print(f"scikit-learn {sklearn.__version__}, NumPy {np.__version__}, Python {platform.python_version()}, {platform.processor()}\n")
    print("| task | DSML fit (ms) | sklearn fit (ms) | DSML fit is | DSML 1-row predict (µs) | sklearn 1-row predict (µs) | DSML 1-row predict is | DSML batch predict (ms) | sklearn batch predict (ms) | DSML batch predict is | score DSML / sklearn |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, s in sk.items():
        d = dsml[name]
        score = "–" if s[3] is None else f"{d[3]:.3f} / {s[3]:.3f}"
        print(f"| {name} | {ms(d[0])} | {ms(s[0])} | {ratio(s[0], d[0])} | {ms(d[2])} | {ms(s[2])} | {ratio(s[2], d[2])} "
              f"| {ms(d[1])} | {ms(s[1])} | {ratio(s[1], d[1])} | {score} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", help="write the measurements to this file")
    ap.add_argument("--baseline", help="fail on regressions against this JSON file")
    ap.add_argument("--tolerance", type=float, default=2.0)
    args = ap.parse_args()
    dsml, sk = measure()
    print_table(dsml, sk)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"sklearn": sklearn.__version__, "dsml_ms": dsml, "sklearn_ms": sk,
                       "ratios": ratios_of(dsml, sk)}, f, indent=1)
    if args.baseline:
        with open(args.baseline, encoding="utf-8") as f:
            return check(dsml, sk, json.load(f)["ratios"], args.tolerance)
    return 0


if __name__ == "__main__":
    sys.exit(main())
