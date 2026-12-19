"""LightGBM / XGBoost on the same CSR dataset that `bench_sparse <dir>` reads.

    python scripts/bench_sparse_libs.py <dir> [lightgbm,xgboost] [max_iter]

Settings match DSML's defaults used in the benchmarks: 31 leaves, learning rate 0.1, all cores.
"""
import json, os, sys, time
import numpy as np
import scipy.sparse as sp


def load(d, split, cols):
    f = lambda name, dt: np.fromfile(os.path.join(d, name), dtype=dt)
    x = sp.csr_matrix((f(f"{split}_data.f32", "<f4"), f(f"{split}_indices.u32", "<u4"),
                       f(f"{split}_indptr.u64", "<u8").astype(np.int64)))
    return x, f(f"y{split}.f64", "<f8")


def main():
    d = sys.argv[1]
    libs = (sys.argv[2] if len(sys.argv) > 2 else "lightgbm,xgboost").split(",")
    it = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    cols = json.load(open(os.path.join(d, "meta.json")))["d"]
    xtr, ytr = load(d, "tr", cols)
    xte, yte = load(d, "te", cols)
    xtr.resize((xtr.shape[0], cols)); xte.resize((xte.shape[0], cols))
    for lib in libs:
        if lib == "lightgbm":
            import lightgbm as lgb
            m = lgb.LGBMClassifier(n_estimators=it, num_leaves=31, learning_rate=0.1, min_child_samples=20,
                                   verbose=-1, random_state=0)
        else:
            import xgboost as xgb
            m = xgb.XGBClassifier(n_estimators=it, tree_method="hist", grow_policy="lossguide", max_leaves=31,
                                  max_depth=0, learning_rate=0.1, random_state=0)
        t = time.perf_counter(); m.fit(xtr, ytr); fit = time.perf_counter() - t
        t = time.perf_counter(); p = m.predict_proba(xte)[:, 1]; pred = time.perf_counter() - t
        p = np.clip(p, 1e-15, 1 - 1e-15)
        ll = -np.mean(np.where(yte > 0.5, np.log(p), np.log(1 - p)))
        acc = np.mean((p > 0.5) == (yte > 0.5))
        print(json.dumps({"lib": lib, "fit_s": round(fit, 3), "predict_s": round(pred, 3),
                          "accuracy": round(float(acc), 5), "logloss": round(float(ll), 5)}), flush=True)


if __name__ == "__main__":
    main()
