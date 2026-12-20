"""Download public benchmark datasets and convert them to the bench_large binary format
(Xtr.f64 / ytr.f64 / Xte.f64 / yte.f64 / meta.json; Criteo as CSR files for `bench_sparse <dir>`).

    python -P scripts/fetch_datasets.py target/datasets airline higgs epsilon criteo [--force]

Needs curl, numpy and pyarrow. Run with `python -P`, not `-I`, which hides user-installed packages.
Sizes after conversion: airline 0.7 GB, higgs 2.5 GB, epsilon (100k / 25k rows) 2 GB, criteo (2M / 0.5M rows)
about 0.8 GB. Higgs is fetched to <out>/_dl first (2.8 GB, deleted afterwards), because its server does not
support resuming. The others are streamed and never stored compressed.

Safeguards:
* Each dataset is built in `<out>/<name>.partial` and renamed only after its file sizes match its meta.json.
  An interrupted run never leaves a half-written dataset, and a rerun skips the ones that are complete.
* The script checks free disk space before each dataset.
* Each dataset is retried with exponential backoff (dropped connections, DNS outages). Downloads go to a
  `.part` file first, so a failed download is never mistaken for a complete one.
* Truncated or short source files are errors, not silently smaller datasets.
"""
import bz2, faulthandler, gzip, io, json, lzma, os, re, shutil, subprocess, sys, tarfile, threading, time

faulthandler.enable()
try:
    import numpy as np, pyarrow as pa, pyarrow.csv as pcsv, pyarrow.compute as pc
except ImportError as e:  # most often `python -I`, which hides user site-packages
    raise SystemExit(f"{e}. Install numpy and pyarrow, and run with `python -P` rather than `python -I`.")

# GB needed while building (output plus temporary download), before a 2 GB safety margin
NEED_GB = {"airline": 1.0, "higgs": 5.5, "epsilon": 2.2, "criteo": 1.2}
MARGIN_GB = 2.0


def stream(url):
    """curl's stdout as a byte stream (more robust here than urllib). `--fail` turns HTTP errors into a
    truncated stream, so the decoder raises instead of parsing an error page. curl's exit 23 (we stopped
    reading early on purpose) is not reported; other curl errors are."""
    p = subprocess.Popen(["curl", "-sSL", "--fail", "-A", "dataset-fetch", url],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def relay():
        for line in p.stderr:
            if b"(23)" not in line:
                sys.stderr.write(line.decode(errors="replace"))

    threading.Thread(target=relay, daemon=True).start()
    return p.stdout


def download(url, path):
    """curl to `path` via `path.part`, renamed only when curl reports success."""
    part = path + ".part"
    subprocess.run(["curl", "-sSL", "--fail", "--retry", "6", "--retry-all-errors", "-A", "dataset-fetch",
                    "-o", part, url], check=True)
    os.replace(part, path)


def meta(d, n_tr, n_te, dim, task="clf", **extra):
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"n_train": n_tr, "n_test": n_te, "d": dim, "task": task, **extra}, f)


def verify(d):
    """File sizes must match meta.json; raises ValueError otherwise."""
    m = json.load(open(os.path.join(d, "meta.json")))
    size = lambda n: os.path.getsize(os.path.join(d, n))
    for s, n in (("tr", m["n_train"]), ("te", m["n_test"])):
        if n <= 0:
            raise ValueError(f"{d}: no {s} rows")
        if size(f"y{s}.f64") != 8 * n:
            raise ValueError(f"{d}: y{s}.f64 has {size(f'y{s}.f64') // 8} rows, meta says {n}")
        if m.get("sparse"):
            if size(f"{s}_indptr.u64") != 8 * (n + 1):
                raise ValueError(f"{d}: {s}_indptr.u64 does not match {n} rows")
            nnz = int(np.fromfile(os.path.join(d, f"{s}_indptr.u64"), "<u8")[-1])
            if size(f"{s}_indices.u32") != 4 * nnz or size(f"{s}_data.f32") != 4 * nnz:
                raise ValueError(f"{d}: {s} indices/data do not match indptr ({nnz} non-zeros)")
        elif size(f"X{s}.f64") != 8 * n * m["d"]:
            raise ValueError(f"{d}: X{s}.f64 does not match {n} x {m['d']}")


def higgs(d, out):
    gz = os.path.join(out, "_dl", "HIGGS.csv.gz")
    if not os.path.exists(gz):
        os.makedirs(os.path.dirname(gz), exist_ok=True)
        download("https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz", gz)
    n_train = 10_500_000  # standard split: last 500k rows are the test set
    seen = 0
    opts = dict(read_options=pcsv.ReadOptions(autogenerate_column_names=True),
                convert_options=pcsv.ConvertOptions(column_types={f"f{i}": pa.float64() for i in range(29)}))
    try:
        with gzip.open(gz) as src:
            files = {s: (open(f"{d}/X{s}.f64", "wb"), open(f"{d}/y{s}.f64", "wb")) for s in ("tr", "te")}
            tail = b""
            while True:
                buf = src.read(64 << 20)
                data = tail + buf
                if not buf:
                    if not data.strip():
                        break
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
                if not buf:
                    break
            for fx, fy in files.values():
                fx.close(); fy.close()
    except (EOFError, OSError, pa.ArrowInvalid):
        os.remove(gz)  # corrupt or truncated archive: download it again on the next attempt
        raise
    if seen != 11_000_000:
        os.remove(gz)
        raise ValueError(f"higgs: expected 11,000,000 rows, got {seen}")
    meta(d, n_train, seen - n_train, 28)
    os.remove(gz)


AIR = "https://s3.amazonaws.com/benchm-ml--main/"


def airline(d, out):
    tr = pcsv.read_csv(stream(AIR + "train-10m.csv")); te = pcsv.read_csv(stream(AIR + "test.csv"))
    if tr.num_rows != 10_000_000 or te.num_rows != 100_000:
        raise ValueError(f"airline: got {tr.num_rows} / {te.num_rows} rows (truncated download?)")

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
            np.array([min(rank[c].get(v, 253), 253) for v in t.column(c).to_pylist()], float) if c in rank
            else col(t, c) for c in cols])
        x.astype("<f8").tofile(f"{d}/X{s}.f64")
        np.array([v == "Y" for v in t.column("dep_delayed_15min").to_pylist()], "<f8").tofile(f"{d}/y{s}.f64")
    meta(d, tr.num_rows, te.num_rows, len(cols), categorical=[4, 5, 6])


TOK = re.compile(rb"\d+:")
LIB = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/"


def epsilon(d, out, n_tr=100_000, n_te=25_000):
    for s, name, n in (("tr", "epsilon_normalized.bz2", n_tr), ("te", "epsilon_normalized.t.bz2", n_te)):
        src = bz2.BZ2File(stream(LIB + name))
        rows = 0
        with open(f"{d}/X{s}.f64", "wb") as fx, open(f"{d}/y{s}.f64", "wb") as fy:
            ys = []
            for i, line in enumerate(src):
                if i == n:
                    break
                lab, rest = line.split(b" ", 1)
                v = np.array(TOK.sub(b"", rest).split(), dtype="<f8")
                if len(v) != 2000:
                    raise ValueError(f"epsilon line {i}: {len(v)} values")
                v.tofile(fx); ys.append(1.0 if float(lab) > 0 else 0.0)
                rows += 1
                if i % 20000 == 0:
                    print("epsilon", s, i, flush=True)
            np.array(ys, "<f8").tofile(fy)
        src.close()
        if rows != n:
            raise ValueError(f"epsilon {s}: {rows} rows, wanted {n} (truncated download?)")
    meta(d, n_tr, n_te, 2000)


def criteo(d, out, n_tr=2_000_000, n_te=500_000):
    """First rows of the Kaggle 2014 Criteo set (LIBSVM copy) as CSR: indptr (u64),
    indices (u32), data (f32), y (f64); the first n_tr rows train, the next n_te test.
    The archive stores test.txt.svm first, so it is streamed past to reach train.txt.svm."""
    tf = tarfile.open(fileobj=lzma.LZMAFile(stream(LIB + "criteo.kaggle2014.svm.tar.xz")), mode="r|")
    max_col = 0
    for m in tf:
        print("member", m.name, m.size, flush=True)
        if not m.isfile() or "train" not in m.name:
            continue
        f = tf.extractfile(m)
        got = {}
        for s, n in (("tr", n_tr), ("te", n_te)):
            indptr, idx, val, ys = [0], [], [], []
            for i in range(n):
                line = f.readline()
                if not line:
                    break
                parts = line.split()
                ys.append(1.0 if float(parts[0]) > 0 else 0.0)
                for t in parts[1:]:
                    k, v = t.split(b":"); idx.append(int(k)); val.append(float(v))
                indptr.append(len(idx))
                if i % 500000 == 0:
                    print("criteo", s, i, flush=True)
            if len(ys) != n:
                raise ValueError(f"criteo {s}: {len(ys)} rows, wanted {n}")
            max_col = max(max_col, max(idx, default=0))  # over both splits
            got[s] = len(ys)
            np.array(indptr, "<u8").tofile(f"{d}/{s}_indptr.u64"); np.array(idx, "<u4").tofile(f"{d}/{s}_indices.u32")
            np.array(val, "<f4").tofile(f"{d}/{s}_data.f32"); np.array(ys, "<f8").tofile(f"{d}/y{s}.f64")
        with open(f"{d}/meta.json", "w") as g:
            json.dump({"n_train": got["tr"], "n_test": got["te"], "d": max_col + 1, "sparse": True,
                       "source_member": m.name}, g)
        return
    raise ValueError("criteo: no train member in the archive")


def build(name, out, force):
    final = os.path.join(out, name)
    if not force and os.path.exists(os.path.join(final, "meta.json")):
        try:
            verify(final)
            print(name, "already complete; skipping (use --force to rebuild)", flush=True)
            return
        except (ValueError, OSError, KeyError) as e:
            print(name, "is incomplete, rebuilding:", e, flush=True)
    free = shutil.disk_usage(out).free / 2**30
    need = NEED_GB[name] + MARGIN_GB
    if free < need:
        raise SystemExit(f"{name}: needs about {need:.1f} GB free on the output drive, {free:.1f} GB available")
    tmp = final + ".partial"
    for k in range(5):
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        try:
            globals()[name](tmp, out)
            verify(tmp)
            break
        except Exception as e:
            wait = min(30 * 2 ** k, 600)
            print(f"{name} attempt {k + 1} failed: {repr(e)[:200]}; retrying in {wait} s", flush=True)
            time.sleep(wait)
    else:
        shutil.rmtree(tmp, ignore_errors=True)
        raise SystemExit(f"{name}: all attempts failed")
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--force"]
    force = "--force" in sys.argv[1:]
    if len(args) < 2 or any(n not in NEED_GB for n in args[1:]):
        raise SystemExit(f"usage: fetch_datasets.py <out_dir> <{'|'.join(NEED_GB)}>... [--force]")
    out = args[0]
    os.makedirs(out, exist_ok=True)
    for name in args[1:]:
        t = time.time()
        build(name, out, force)
        print(name, "done in", round(time.time() - t), "s", flush=True)
