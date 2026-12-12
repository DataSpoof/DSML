from nblib import md, py, main

SETUP = r'''
import os, sys, shutil, subprocess, json, tempfile, time
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.abspath("..")
sys.path.insert(0, os.path.join(ROOT, "python"))          # dsml_mlpilot, dsml_gym

# The in-process extension (bindings/dsml-python). Use an installed wheel if there is one;
# otherwise use a local cargo build of the bindings, copied next to this notebook as a .pyd/.so.
try:
    import dsml_native
except ImportError:
    ext = ".pyd" if sys.platform == "win32" else ".so"
    lib = {"win32": "dsml_native.dll", "darwin": "libdsml_native.dylib"}.get(sys.platform, "libdsml_native.so")
    built = os.path.join(ROOT, "bindings", "dsml-python", "target", "release", lib)
    if os.path.exists(built):
        os.makedirs(".pyext", exist_ok=True)
        shutil.copy(built, os.path.join(".pyext", "dsml_native" + ext))
        sys.path.insert(0, os.path.abspath(".pyext"))
    try:
        import dsml_native
    except ImportError:
        dsml_native = None
print("native extension:", "available" if dsml_native else "not built (cd bindings/dsml-python && maturin develop --release)")

# The dsml CLI (built on demand)
exe = os.path.join(ROOT, "target", "release", "dsml.exe" if sys.platform == "win32" else "dsml")
if not os.path.exists(exe):
    subprocess.run(["cargo", "build", "--release", "-p", "dsml", "--bin", "dsml"], cwd=ROOT, check=True)
os.environ["DSML_BIN"] = exe
print("CLI:", exe)
'''

cells = [
    py(SETUP),
    md("""## 1. `dsml_mlpilot`: one API, two engines
`get_backend("dsml", ...)` returns a `RustBackend`. It uses the in-process extension when it is
available and the `dsml` CLI otherwise. `get_backend("sklearn", ...)` gives the same interface
on top of scikit-learn, so a project can switch engines by changing one word."""),
    py(r'''
from dsml_mlpilot import get_backend

rng = np.random.default_rng(0)
X = rng.normal(size=(1000, 6))
y = ((X[:, 0] + 0.5 * X[:, 1] - X[:, 3]) > 0).astype(float)
X_train, X_test, y_train, y_test = X[:800], X[800:], y[:800], y[800:]

model = get_backend("dsml", "GradientBoostingClassifier", {"n_estimators": 100})
print("mode:", model.mode)
print("5-fold CV accuracy:", np.round(model.evaluate(X_train, y_train, folds=5), 3))
model.fit(X_train, y_train)
pred = np.array(model.predict(X_test))
print("test accuracy:", (pred == y_test).mean())
print("first probabilities:", np.round(model.predict_proba(X_test[:3]), 3).tolist())

try:
    sk = get_backend("sklearn", "GradientBoostingClassifier", {"n_estimators": 100})
    sk.fit(X_train, y_train)
    print("scikit-learn test accuracy:", (np.array(sk.predict(X_test)) == y_test).mean())
except Exception as e:
    print("scikit-learn backend not available here:", type(e).__name__)
'''),
    md("""## 2. The native extension and NumPy buffers
`dsml_native.Model` wraps every registered estimator. The `*_buffer` methods read NumPy arrays
through the buffer protocol (no Python lists) and return raw `float64` bytes."""),
    py(r'''
if dsml_native is None:
    print("skipped: build the extension first")
else:
    print(len(dsml_native.models()), "models, e.g.", dsml_native.models()[:6])
    X = rng.normal(size=(200_000, 8)); y = (X[:, 0] - X[:, 2] > 0).astype(np.float64)
    m = dsml_native.Model("LogisticRegression", {"max_iter": 50})
    t = time.time(); m.fit_buffer(X, y); t_fit = time.time() - t
    t = time.time(); p_buf = np.frombuffer(m.predict_buffer(X), dtype=np.float64); t_buf = time.time() - t
    t = time.time(); p_list = np.array(m.predict(X.tolist())); t_list = time.time() - t
    raw, r, c = m.predict_proba_buffer(X[:5])
    print(f"fit on 200k rows: {t_fit:.2f}s, predict via buffer {t_buf:.3f}s vs lists {t_list:.3f}s")
    print("same predictions:", np.array_equal(p_buf, p_list), " accuracy:", (p_buf == y).mean())
    print("probabilities:", np.frombuffer(raw, dtype=np.float64).reshape(r, c).round(3).tolist())
'''),
    md("""## 3. An MLPilot project from `mlpilot.yaml`
The project in `examples/mlpilot-churn` is copied to a temporary folder and run end to end:
cross-validation, training and a saved model artifact."""),
    py(r'''
from dsml_mlpilot.pilot import run_project

work = tempfile.mkdtemp(prefix="mlpilot_")
shutil.copytree(os.path.join(ROOT, "examples", "mlpilot-churn"), work, dirs_exist_ok=True)
print(open(os.path.join(work, "mlpilot.yaml")).read())
report = run_project(os.path.join(work, "mlpilot.yaml"))
print(json.dumps({k: report[k] for k in report if k != "features"}, indent=1)[:800])
'''),
    md("""## 4. The `dsml` command-line interface
Every command prints one JSON document. Signing keys come from environment variables
(`DSML_ED25519_SEED_FILE`, `DSML_ED25519_PUBLIC` or `DSML_SIGNING_KEY`), never from arguments."""),
    py(r'''
def dsml(*args, env=None):
    p = subprocess.run([exe, *args], capture_output=True, text=True, env={**os.environ, **(env or {})})
    out = json.loads(p.stdout)
    if "error" in out:
        print("error:", out["error"])
    return out

d = tempfile.mkdtemp(prefix="dsml_cli_")
cols = [f"f{i}" for i in range(6)]
with open(os.path.join(d, "train.csv"), "w") as f:
    f.write(",".join(cols + ["label"]) + "\n")
    for row, label in zip(X_train, y_train):
        f.write(",".join(f"{v:.6f}" for v in row) + f",{int(label)}\n")
with open(os.path.join(d, "test.csv"), "w") as f:
    f.write(",".join(cols) + "\n")
    for row in X_test:
        f.write(",".join(f"{v:.6f}" for v in row) + "\n")

key = dsml("keygen", "--out", os.path.join(d, "publisher.seed"))
print("public key:", key["public_key"][:16], "…")
signing = {"DSML_ED25519_SEED_FILE": os.path.join(d, "publisher.seed")}
fit = dsml("fit", "--model", "RandomForestClassifier", "--params", '{"n_estimators": 50}',
           "--train", os.path.join(d, "train.csv"), "--target", "label",
           "--out", os.path.join(d, "rf.dsmf"), "--sign", env=signing)
print("fit:", {k: fit[k] for k in ("ok", "model", "signed")})
pred = dsml("predict", "--artifact", os.path.join(d, "rf.dsmf"), "--data", os.path.join(d, "test.csv"),
            "--verify", env={"DSML_ED25519_PUBLIC": key["public_key"]})
cli_pred = np.array(pred["predictions"], dtype=float)
print("verified predict, accuracy:", (cli_pred == y_test).mean())
print("verify without a key fails:", dsml("predict", "--artifact", os.path.join(d, "rf.dsmf"),
                                          "--data", os.path.join(d, "test.csv"), "--verify")["ok"] is False)
'''),
    md("""## 5. Export to ONNX and run in onnxruntime
`dsml export-onnx` writes a standard ONNX model. If `onnxruntime` is installed, its predictions
are compared with DSML's."""),
    py(r'''
out = dsml("export-onnx", "--artifact", os.path.join(d, "rf.dsmf"), "--out", os.path.join(d, "rf.onnx"))
print("export:", out.get("ok"), os.path.getsize(os.path.join(d, "rf.onnx")), "bytes")
try:
    import onnxruntime as ort
    sess = ort.InferenceSession(os.path.join(d, "rf.onnx"))
    outs = sess.run(None, {sess.get_inputs()[0].name: X_test.astype(np.float32)})
    ort_pred = np.array(outs[0]).astype(float).ravel()
    print("onnxruntime outputs:", [o.name for o in sess.get_outputs()])
    print("onnxruntime agrees with DSML on", (ort_pred == cli_pred).mean() * 100, "% of rows")
except ImportError:
    print("onnxruntime not installed; skipped")
'''),
]

main("02_python_and_cli", "DSML from Python and the command line",
     """DSML can be used without writing Rust: the `dsml_mlpilot` Python package, the `dsml_native`
extension (pyo3, NumPy buffers) and the `dsml` CLI. This notebook uses only Python cells.""",
     cells, setup=False)
