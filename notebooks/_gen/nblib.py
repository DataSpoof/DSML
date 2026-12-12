"""Notebook generator helpers: build .ipynb files from cell lists, check Rust cells, execute."""
import os
import re
import sys
import time

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")
NB = ROOT + "/notebooks"
sys.path.insert(0, NB)
import dsml_nb  # noqa: E402

SETUP = """%load_ext dsml_nb
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams["figure.figsize"] = (7, 3.5)"""


def md(s):
    return ("md", s.strip("\n"))


def py(s):
    return ("py", s.strip("\n"))


def rs(s, flags=""):
    return ("rs", s.strip("\n"), flags)


def build(name, title, intro, cells, setup=True):
    nb = new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.cells.append(new_markdown_cell("# " + title + "\n\n" + intro.strip()))
    if setup:
        nb.cells.append(new_code_cell(SETUP))
    for c in cells:
        if c[0] == "md":
            nb.cells.append(new_markdown_cell(c[1]))
        elif c[0] == "py":
            nb.cells.append(new_code_cell(c[1]))
        else:
            head = "%%rust" + ((" " + c[2]) if c[2] else "")
            nb.cells.append(new_code_cell(head + "\n" + c[1]))
    path = os.path.join(NB, name + ".ipynb")
    nbformat.write(nb, path)
    return path


def check(cells, only=None):
    """Compile and run the Rust cells only (fast feedback)."""
    ok = True
    for i, c in enumerate(cells):
        if c[0] != "rs" or (only is not None and i not in only):
            continue
        t = time.time()
        try:
            r = dsml_nb.run(c[1], gpu="--gpu" in c[2], echo=lambda l: print("   |", l))
            print("cell %d ok (%.1fs) emitted %s" % (i, time.time() - t, sorted(r)))
        except Exception as e:
            ok = False
            print("cell %d FAILED: %s" % (i, str(e)[:6000]))
    return ok


_HOME = re.compile(r"[A-Za-z]:(\\\\|\\|/)+Users(\\\\|\\|/)+[^\\/\s\"']+", re.I)


def scrub(nb):
    """Replace the local user's home directory in outputs with `~`, so notebooks can be shared."""
    for c in nb.cells:
        for o in c.get("outputs", []):
            if "text" in o:
                o["text"] = _HOME.sub("~", o["text"])
            for k, v in o.get("data", {}).items():
                if k.startswith("text/") and isinstance(v, str):
                    o["data"][k] = _HOME.sub("~", v)
            if "traceback" in o:
                o["traceback"] = [_HOME.sub("~", t) for t in o["traceback"]]


def execute(path, timeout=3600):
    from nbclient import NotebookClient

    nb = nbformat.read(path, as_version=4)
    t = time.time()
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": NB}})
    client.execute()
    scrub(nb)
    nbformat.write(nb, path)
    errs = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
    print("executed %s in %.0fs, errors: %d" % (os.path.basename(path), time.time() - t, len(errs)))
    return not errs


def main(name, title, intro, cells, setup=True):
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    only = None
    if len(sys.argv) > 2:
        only = {int(x) for x in sys.argv[2].split(",")}
    if mode == "check":
        ok = check(cells, only)
        print("ALL OK" if ok else "SOME FAILED")
    else:
        p = build(name, title, intro, cells, setup)
        if mode == "exec":
            try:
                ok = execute(p)
            except Exception as e:
                print("EXECUTION FAILED:", str(e)[-4000:])
                ok = False
            print("ALL OK" if ok else "SOME FAILED")
        else:
            print("wrote", p)
