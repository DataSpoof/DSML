"""Download public benchmark datasets and convert them to the bench_large binary format
(Xtr.f64 / ytr.f64 / Xte.f64 / yte.f64 / meta.json; Criteo as CSR files for `bench_sparse <dir>`).

    python -P scripts/fetch_datasets.py target/datasets airline higgs epsilon criteo

Needs curl, numpy and pyarrow. Sizes after conversion: airline 0.7 GB, higgs 2.5 GB, epsilon (100k / 25k rows)
2 GB, criteo (2M / 0.5M rows) about 0.8 GB. Higgs is fetched to <out>/_dl first (2.8 GB, deleted afterwards),
because its server does not support resuming; the others are streamed and never stored compressed."""
import bz2, faulthandler, gzip, io, json, lzma, os, re, subprocess, sys, tarfile, time, urllib.request
faulthandler.enable()
import numpy as np, pyarrow as pa, pyarrow.csv as pcsv, pyarrow.compute as pc

def stream(url):
    """curl's stdout as a byte stream (more robust here than urllib); a dropped
    connection shows up as a truncated, undecodable stream, not silent corruption."""
    p = subprocess.Popen(["curl", "-sSL", "-A", "dataset-fetch", url], stdout=subprocess.PIPE)
    return p.stdout

def meta(d, n_tr, n_te, dim, task="clf", **extra):
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"n_train": n_tr, "n_test": n_te, "d": dim, "task": task, **extra}, f)

def higgs_once(out):
    d = os.path.join(out, "higgs"); os.makedirs(d, exist_ok=True)
    gz = os.path.join(out, "_dl", "HIGGS.csv.gz")
    if not os.path.exists(gz):
        os.makedirs(os.path.dirname(gz), exist_ok=True)
        subprocess.run(["curl", "-sSL", "--retry", "6", "--retry-all-errors", "-A", "dataset-fetch", "-o", gz,
                        "https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz"], check=True)
    src = gzip.open(gz)
    n_train = 10_500_000  # standard split: last 500k rows are the test set
    files = {s: (open(f"{d}/X{s}.f64", "wb"), open(f"{d}/y{s}.f64", "wb")) for s in ("tr", "te")}
    seen = 0
    opts = dict(read_options=pcsv.ReadOptions(autogenerate_column_names=True),
                convert_options=pcsv.ConvertOptions(column_types={f"f{i}": pa.float64() for i in range(29)}))
    tail = b""
    while True:
        buf = src.read(64 << 20)
        data = tail + buf
        if not buf:
            if not data.strip(): break
            cut = len(data)
        else:
            cut = data.rfind(b"\n") + 1
        block, tail = data[:cut], data[cut:]
        t = pcsv.read_csv(io.BytesIO(block), **opts)
        a = np.column_stack([t.column(i).to_numpy() for i in range(29)])
        for s, lo, hi in (("tr", 0, n_train), ("te", n_train, 1 << 62)):
            part = a[max(lo - seen, 0):max(min(hi - seen, len(a)), 0)]
            if len(part):
                part[:, 1:].astype("<f8").tofile(files[s][0]); part[:, 0].astype("<f8").tofile(files[s][1])
        seen += len(a); print("higgs rows", seen, flush=True)
        if not buf: break
    for fx, fy in files.values(): fx.close(); fy.close()
    meta(d, n_train, seen - n_train, 28)
    src.close()
    os.remove(gz)

AIR = "https://s3.amazonaws.com/benchm-ml--main/"
def airline(out):
    d = os.path.join(out, "airline"); os.makedirs(d, exist_ok=True)
    tr = pcsv.read_csv(stream(AIR + "train-10m.csv")); te = pcsv.read_csv(stream(AIR + "test.csv"))
    def col(t, c):
        v = t.column(c)
        if c in ("Month", "DayofMonth", "DayOfWeek"):
            return np.array([float(x[2:]) for x in v.to_pylist()])
        return v.to_numpy().astype(float)
    # categorical codes ranked by training frequency; ranks >= 253 share code 253
    # (DSML and LightGBM both take these as native categories)
    rank = {}
    for c in ["UniqueCarrier", "Origin", "Dest"]:
        vc = pc.value_counts(tr.column(c)).to_pylist()
        vc.sort(key=lambda e: -e["counts"])
        rank[c] = {e["values"]: i for i, e in enumerate(vc)}
    cols = ["Month", "DayofMonth", "DayOfWeek", "DepTime", "UniqueCarrier", "Origin", "Dest", "Distance"]
    for s, t in (("tr", tr), ("te", te)):
        x = np.column_stack([
            np.array([min(rank[c].get(v, 253), 253) for v in t.column(c).to_pylist()], float) if c in rank else col(t, c)
            for c in cols])
        x.astype("<f8").tofile(f"{d}/X{s}.f64")
        np.array([v == "Y" for v in t.column("dep_delayed_15min").to_pylist()], "<f8").tofile(f"{d}/y{s}.f64")
    meta(d, tr.num_rows, te.num_rows, len(cols), categorical=[4, 5, 6])

def higgs(out, tries=4):
    for k in range(tries):
        try:
            return higgs_once(out)
        except Exception as e:  # dropped connections: UCI has no range support, so restart
            print("higgs attempt", k + 1, "failed:", repr(e)[:200], flush=True)
    raise RuntimeError("higgs: all attempts failed")

TOK = re.compile(rb"\d+:")
LIB = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/"
def epsilon(out, n_tr=100_000, n_te=25_000):
    d = os.path.join(out, "epsilon"); os.makedirs(d, exist_ok=True)
    for s, name, n in (("tr", "epsilon_normalized.bz2", n_tr), ("te", "epsilon_normalized.t.bz2", n_te)):
        src = bz2.BZ2File(stream(LIB + name))
        with open(f"{d}/X{s}.f64", "wb") as fx, open(f"{d}/y{s}.f64", "wb") as fy:
            ys = []
            for i, line in enumerate(src):
                if i == n: break
                lab, rest = line.split(b" ", 1)
                v = np.array(TOK.sub(b"", rest).split(), dtype="<f8")
                if len(v) != 2000: raise ValueError(f"line {i}: {len(v)} values")
                v.tofile(fx); ys.append(1.0 if float(lab) > 0 else 0.0)
                if i % 20000 == 0: print("epsilon", s, i, flush=True)
            np.array(ys, "<f8").tofile(fy)
        src.close()
    meta(d, n_tr, n_te, 2000)

def criteo(out, n_tr=2_000_000, n_te=500_000):
    """First rows of the Kaggle 2014 Criteo set (LIBSVM copy) as CSR: indptr (u64),
    indices (u32), data (f32), y (f64); the first n_tr rows train, the next n_te test."""
    d = os.path.join(out, "criteo"); os.makedirs(d, exist_ok=True)
    tf = tarfile.open(fileobj=lzma.LZMAFile(stream(LIB + "criteo.kaggle2014.svm.tar.xz")), mode="r|")
    max_col = 0
    for m in tf:
        print("member", m.name, m.size, flush=True)
        if not m.isfile() or "train" not in m.name: continue
        f = tf.extractfile(m)
        for s, n in (("tr", n_tr), ("te", n_te)):
            indptr, idx, val, ys = [0], [], [], []
            for i in range(n):
                line = f.readline()
                if not line: break
                parts = line.split()
                ys.append(1.0 if float(parts[0]) > 0 else 0.0)
                for t in parts[1:]:
                    k, v = t.split(b":"); idx.append(int(k)); val.append(float(v))
                indptr.append(len(idx))
                if i % 500000 == 0: print("criteo", s, i, flush=True)
            max_col = max(max_col, max(idx, default=0))
            np.array(indptr, "<u8").tofile(f"{d}/{s}_indptr.u64"); np.array(idx, "<u4").tofile(f"{d}/{s}_indices.u32")
            np.array(val, "<f4").tofile(f"{d}/{s}_data.f32"); np.array(ys, "<f8").tofile(f"{d}/y{s}.f64")
        with open(f"{d}/meta.json", "w") as g:
            json.dump({"n_train": n_tr, "n_test": n_te, "d": max_col + 1, "sparse": True, "source_member": m.name}, g)
        return
    raise ValueError("no train member found")

if __name__ == "__main__":
    out = sys.argv[1]
    for name in sys.argv[2:]:
        t = time.time()
        for k in range(5):
            try:
                globals()[name](out); break
            except Exception as e:
                print(name, "attempt", k + 1, "failed:", repr(e)[:200], flush=True); time.sleep(30)
        else:
            raise SystemExit(f"{name}: all attempts failed")
        print(name, "done in", round(time.time() - t), "s", flush=True)
