"""DSML vs scikit-learn on identical data and hyper-parameters.

Runs the Rust example `bench_vs_sklearn` (which writes the datasets as .npy and times DSML),
then times scikit-learn on the same files and prints a Markdown table.

    python scripts/bench_vs_sklearn.py

Timings are medians: 3 fits, 5 batch predictions, 201 single-row predictions. Single-row
predictions use n_jobs=1 for scikit-learn (its fastest setting for one row).
scikit-learn uses all cores where it supports it (n_jobs=-1; OpenMP for HistGradientBoosting and
KMeans; multithreaded BLAS for linear algebra). DSML uses all cores in its parallel estimators.
"""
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


def main():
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


if __name__ == "__main__":
    sys.exit(main())
