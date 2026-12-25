"""Build, check and execute the example notebooks.

    python build.py check [filter ...]   compile and run the Rust cells only
    python build.py exec  [filter ...]   write the notebooks and execute them
    python build.py index                write ../README.md
    python build.py list                 print every notebook

A filter is part of a notebook path, for example `04_clustering` or `kmeans`.
"""
import glob
import importlib
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(BASE))
sys.path[:0] = [HERE, os.path.join(ROOT, "notebooks"), os.path.join(ROOT, "notebooks", "_gen")]
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("CARGO_INCREMENTAL", "0")  # hundreds of small programs: keep the disk use low
import common  # noqa: E402
import dsml_nb  # noqa: E402

JOBS = int(os.environ.get("NB_JOBS", "4"))


def books(filters):
    for f in sorted(glob.glob(os.path.join(HERE, "spec_*.py"))):
        importlib.import_module(os.path.basename(f)[:-3])
    common.BOOKS.sort(key=lambda b: b["domain"])  # stable: keeps the order inside a domain
    return [b for b in common.BOOKS if not filters or any(f in b["path"] for f in filters)]


def compile_all(todo):
    """Compile every Rust cell in one parallel cargo build. Returns {binary: error text}."""
    cells = []
    for b in todo:
        for i, c in enumerate(b["cells"]):
            if c[0] == "rs":
                d, name, _ = dsml_nb.write_cell(c[1])
                cells.append((b, i, name, d))
    t = time.time()
    cmd = ["cargo", "build", "--release", "--offline", "--keep-going", "--message-format=short", "-j", "10"]
    for c in cells:
        cmd += ["--bin", c[2]]
    p = subprocess.run(cmd, cwd=cells[0][3], capture_output=True, text=True, encoding="utf-8", errors="replace")
    errors = {}
    for line in p.stderr.splitlines():
        if "error" in line and "cell_" in line:
            errors.setdefault(line[line.index("cell_"):][:21], []).append(line)
    print("compiled %d cells in %.0fs, %d failed" % (len(cells), time.time() - t, len(errors)), flush=True)
    if p.returncode and not errors:
        print(p.stderr[-3000:])
    return cells, errors


def run_cell(c):
    b, i, name, d = c
    exe = os.path.join(d, "target", "release", name + (".exe" if os.name == "nt" else ""))
    t = time.time()
    try:
        p = subprocess.run([exe], cwd=os.path.join(BASE, b["domain"]), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=400)
        out, ok = p.stdout + p.stderr, p.returncode == 0
    except subprocess.TimeoutExpired:
        out, ok = "TIMEOUT", False
    lines = [l[:170] for l in out.splitlines() if not l.startswith("@@DSML")]
    return c, ok, time.time() - t, lines


def check(todo, show):
    for b in todo:
        os.makedirs(os.path.join(BASE, b["domain"]), exist_ok=True)
    cells, errors = compile_all(todo)
    for c in cells:
        for e in errors.get(c[2], [])[:4]:
            print("COMPILE %s[%d] %s" % (c[0]["path"], c[1], e[:330]))
    bad = len(errors)
    with ThreadPoolExecutor(JOBS) as pool:
        for c, ok, secs, lines in pool.map(run_cell, [c for c in cells if c[2] not in errors]):
            bad += not ok
            print("%s %s[%d] %.1fs" % ("ok  " if ok else "FAIL", c[0]["path"], c[1], secs))
            for l in lines[:show] if ok else lines[-8:]:
                print("     " + l)
    print("ALL OK" if not bad else "%d PROBLEMS" % bad)
    return not bad


def write(b):
    import nbformat
    from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

    nb = new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    for i, c in enumerate(b["cells"]):
        nb.cells.append(new_markdown_cell(c[1]) if c[0] == "md" else new_code_cell(("%%rust\n" if c[0] == "rs" else "") + c[1]))
        nb.cells[-1]["id"] = "cell-%02d" % i  # stable ids keep diffs small
    path = os.path.join(BASE, b["path"] + ".ipynb")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return nb, path


def execute(b):
    import nbformat
    from nbclient import NotebookClient
    from nblib import scrub

    nb, path = write(b)
    t = time.time()
    err = ""
    try:
        NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(path)}}).execute()
    except Exception as e:  # keep going: report every broken notebook in one run
        err = str(e)[-1500:]
    scrub(nb)
    for c in nb.cells:
        c.get("metadata", {}).pop("execution", None)  # timestamps would change on every run
    nbformat.write(nb, path)
    print("%s %s %.0fs %s" % ("FAIL" if err else "ok  ", b["path"], time.time() - t, err), flush=True)
    return not err


START = [
    ("Predict a number", "01_regression/ridge", "01_regression/random_forest_regression"),
    ("Predict a category", "02_classification/logistic_regression", "02_classification/hist_gradient_boosting_classifier"),
    ("Find groups without labels", "04_clustering/kmeans", "04_clustering/dbscan"),
    ("Forecast a time series", "11_time_series/holt_winters", "11_time_series/arima"),
    ("Work with text", "12_text/tfidf", "13_language_models/gpt_transformer"),
    ("Work with images", "15_vision/connected_components", "15_vision/convolutional_neural_network"),
    ("Learn how neural networks work", "14_deep_learning/neural_network_from_layers", "14_deep_learning/attention"),
]


def index(todo):
    """Write ../README.md from the registered notebooks."""
    title = {b["path"]: b["title"] for b in common.BOOKS}
    link = lambda p: "[%s](%s.ipynb)" % (title[p], p)
    out = [open(os.path.join(HERE, "readme_intro.md"), encoding="utf-8").read().replace("@N@", str(len(todo))).strip(), "", "| I want to | Start here | Then try |", "|---|---|---|"]
    out += ["| %s | %s | %s |" % (t, link(a), link(b)) for t, a, b in START]
    out += ["", "## All notebooks", ""]
    n = {d: sum(b["domain"] == d for b in todo) for d in common.DOMAINS}
    out += ["- [%s](#%s) (%d)" % (t, d, n[d]) for d, t in common.DOMAINS.items()]
    for d, t in common.DOMAINS.items():
        out += ["", '<a id="%s"></a>' % d, "", "### " + t, "", "| Notebook | What the method does | Data |", "|---|---|---|"]
        for b in todo:
            if b["domain"] == d:
                first = re.split(r"(?<=[.!?])\s", b["what"].strip().replace("\n", " "))[0].replace("|", "\\|")
                out.append("| %s | %s | %s |" % (link(b["path"]), first, ", ".join(b["data"]).replace("_", " ")))
    with open(os.path.join(BASE, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")
    print("README.md:", len(todo), "notebooks")
    return True


def main():
    mode, filters = (sys.argv[1] if len(sys.argv) > 1 else "check"), sys.argv[2:]
    todo = books(filters)
    if mode == "list":
        for b in todo:
            print(b["path"], "|", b["title"])
        print(len(todo), "notebooks")
        return True
    if mode == "index":
        return index(todo)
    if mode == "check":
        return check(todo, int(os.environ.get("NB_SHOW", "12")))
    _, errors = compile_all(todo)
    if errors:
        print("fix the compile errors first (python build.py check)")
        return False
    with ThreadPoolExecutor(JOBS) as pool:
        res = list(pool.map(execute, todo))
    print("%d of %d notebooks ran cleanly" % (sum(res), len(res)))
    return all(res)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
