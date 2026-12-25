"""Run Rust code that uses DSML from a normal Python Jupyter notebook.

Load it once per notebook::

    %load_ext dsml_nb

Then write Rust in a cell that starts with ``%%rust``::

    %%rust
    use dsml::timeseries::arima::Arima;
    let y: Vec<f64> = (0..100).map(|t| t as f64 + (t as f64).sin()).collect();
    let m = Arima::fit(&y, 1, 1, 0)?;
    println!("{:?}", m.forecast(3));
    nb::emit("forecast", &m.forecast(10));

How it works

* Each ``%%rust`` cell becomes a binary (``src/bin/cell_<hash>.rs``) of a small cargo project in
  ``notebooks/.rust_runner`` that depends on the ``dsml`` crate of this repository, and is built
  in release mode and run. Cells do not share Rust variables: each cell is its own program.
* Without an ``fn main``, the cell body is placed inside
  ``fn main() -> Result<(), Box<dyn std::error::Error>>``, so ``?`` works. Leading ``use`` lines
  stay at the top level.
* ``nb::emit("name", &value)`` sends any ``Debug`` value (numbers, strings, vectors, nested
  vectors) back to Python, where it appears as ``rs["name"]`` (the ``rs`` dict in the notebook).
  Use it to plot results with matplotlib.
* Programs run in the notebook's own folder, so relative file paths work as in Python cells.
* ``%%rust --gpu`` builds against ``bindings/dsml-gpu`` too (wgpu; needs its crates in the local
  cargo cache or network access).
* The first cell compiles the whole library (a few minutes); later cells rebuild only the cell.

Options: ``--gpu``, ``--quiet`` (hide cargo progress), ``--name NAME`` (keep the program as
``NAME`` in the runner's ``src/bin`` for later inspection).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NB_DIR = os.path.join(ROOT, "notebooks")

PRELUDE = """#![allow(unused_imports, unused_variables, unused_mut, dead_code, clippy::all)]
#[allow(unused)]
mod nb {
    /// Send a value to the notebook; it appears in Python as `rs[name]`.
    pub fn emit<T: std::fmt::Debug + ?Sized>(name: &str, value: &T) {
        println!("@@DSML {}\\t{:?}", name, value);
    }
}
"""

CARGO_TOML = """[package]
name = "{name}"
version = "0.0.0"
edition = "2021"
publish = false

# A stand-alone workspace, so the notebook runner never changes the main workspace.
[workspace]

[dependencies]
dsml = {{ path = "{root}/crates/dsml" }}
{extra}
[profile.release]
opt-level = 3
debug = false
lto = false
codegen-units = 16
incremental = true
"""


def _runner(gpu: bool) -> str:
    d = os.path.join(NB_DIR, ".rust_runner_gpu" if gpu else ".rust_runner")
    os.makedirs(os.path.join(d, "src"), exist_ok=True)
    root = ROOT.replace("\\", "/")
    extra = ""
    if gpu:
        extra = 'dsml-gpu = {{ path = "{}/bindings/dsml-gpu" }}\ndsml-tensor = {{ path = "{}/crates/dsml-tensor" }}\n'.format(root, root)
    toml = CARGO_TOML.format(name="dsml_nb_gpu" if gpu else "dsml_nb", root=root, extra=extra)
    path = os.path.join(d, "Cargo.toml")
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else None
    if old != toml:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(toml)
    lock = os.path.join(d, "Cargo.lock")
    src_lock = os.path.join(ROOT, "bindings", "dsml-gpu", "Cargo.lock")
    if gpu and not os.path.exists(lock) and os.path.exists(src_lock):
        # start from the GPU crate's lock file so the same (already downloaded) wgpu versions are used
        shutil.copy(src_lock, lock)
    return d


_FN_MAIN = re.compile(r"^\s*(pub\s+)?fn\s+main\s*\(", re.M)


def wrap(code: str) -> str:
    """Turn a cell into a complete `main.rs`."""
    if _FN_MAIN.search(code):
        return PRELUDE + code
    head, body = [], []
    lines = code.splitlines()
    i = 0
    # leading `use` items (possibly multi-line) and blank/comment lines stay at module level
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("use ") or s.startswith("extern crate"):
            stmt = [lines[i]]
            while not lines[i].rstrip().endswith(";") and i + 1 < len(lines):
                i += 1
                stmt.append(lines[i])
            head.extend(stmt)
            i += 1
        elif s == "" or s.startswith("//"):
            head.append(lines[i])
            i += 1
        else:
            break
    body = lines[i:]
    indented = "\n".join("    " + l if l.strip() else "" for l in body)
    return (
        PRELUDE
        + "\n".join(head)
        + "\n\nfn main() -> std::result::Result<(), Box<dyn std::error::Error>> {\n"
        + indented
        + "\n    Ok(())\n}\n"
    )


def _parse_value(text: str):
    t = text.strip()
    # Rust Debug output is close to JSON: fix infinities, NaN is accepted by json.loads
    t2 = re.sub(r"(?<![A-Za-z_])-?inf(?![A-Za-z_])", lambda m: "-Infinity" if m.group(0).startswith("-") else "Infinity", t)
    t2 = t2.replace("(", "[").replace(")", "]")  # tuples become lists
    try:
        return json.loads(t2)
    except ValueError:
        return t


def write_cell(code: str, gpu: bool = False) -> tuple[str, str, str]:
    """Write a cell as `src/bin/cell_<hash>.rs`; returns (runner folder, binary name, file)."""
    d = _runner(gpu)
    src = wrap(code)
    bins = os.path.join(d, "src", "bin")
    os.makedirs(bins, exist_ok=True)
    bin_name = "cell_" + hashlib.sha256(src.encode("utf-8")).hexdigest()[:16]
    path = os.path.join(bins, bin_name + ".rs")
    if not os.path.exists(path):
        tmp = path + ".%d.tmp" % os.getpid()
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(src)
        os.replace(tmp, path)
    else:
        os.utime(path)
    return d, bin_name, path


def build(code: str, gpu: bool = False, quiet: bool = True, name: str | None = None) -> str:
    """Write the cell, build it, and return the path of the executable.

    Each cell becomes its own binary, `src/bin/cell_<hash>.rs`, named after a hash of its
    source. Unchanged cells are not rebuilt, and several notebooks can run at the same time
    (cargo serialises the builds; no two cells share a source file or an executable).
    `name` additionally keeps a copy of the program as `src/bin/NAME.rs`.
    """
    d, bin_name, path = write_cell(code, gpu)
    src = wrap(code)
    bins = os.path.dirname(path)
    stale_main = os.path.join(d, "src", "main.rs")  # left by older versions of this helper
    if os.path.exists(stale_main):
        os.remove(stale_main)
    if name:
        with open(os.path.join(bins, name + ".rs"), "w", encoding="utf-8", newline="\n") as f:
            f.write(src)
    _prune(bins, keep=1000)
    cmd = ["cargo", "build", "--release", "--offline", "--bin", bin_name, "--message-format=short"]
    if quiet:
        cmd.append("--quiet")
    t0 = time.time()
    p = subprocess.run(cmd, cwd=d, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        first = code.strip().splitlines()[0] if code.strip() else ""
        offset = src.count("\n", 0, max(src.find(first), 0))
        raise RuntimeError(
            "Rust cell failed to compile (line numbers refer to %s; the cell starts near line %d):\n%s"
            % (os.path.relpath(path, NB_DIR), offset + 1, p.stderr)
        )
    if not quiet and time.time() - t0 > 5:
        print("[compiled in %.1fs]" % (time.time() - t0))
    exe = bin_name + (".exe" if sys.platform == "win32" else "")
    return os.path.join(d, "target", "release", exe)


def _prune(bins: str, keep: int) -> None:
    """Remove the least recently used cell programs beyond `keep`."""
    cells = [os.path.join(bins, f) for f in os.listdir(bins) if f.startswith("cell_") and f.endswith(".rs")]
    if len(cells) <= keep:
        return
    cells.sort(key=lambda f: os.path.getmtime(f))
    for f in cells[: len(cells) - keep]:
        try:
            os.remove(f)
        except OSError:
            pass


def run(code: str, gpu: bool = False, quiet: bool = True, name: str | None = None, results: dict | None = None, echo=print, cwd: str | None = None) -> dict:
    """Build and run a Rust snippet; printed lines are echoed, emitted values are returned.

    The program runs in `cwd` (default: the `notebooks` folder).
    """
    exe = build(code, gpu=gpu, quiet=quiet, name=name)
    results = {} if results is None else results
    env = dict(os.environ)
    env.setdefault("RUST_BACKTRACE", "1")
    proc = subprocess.Popen([exe], cwd=cwd or NB_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env)
    assert proc.stdout is not None
    for line in proc.stdout:
        if line.startswith("@@DSML "):
            key, _, val = line[len("@@DSML "):].rstrip("\n").partition("\t")
            results[key] = _parse_value(val)
        else:
            echo(line.rstrip("\n"))
    code_ = proc.wait()
    if code_ != 0:
        raise RuntimeError("Rust program exited with status %d" % code_)
    return results


def load_ipython_extension(ip):
    from IPython.core.magic import register_cell_magic

    ip.user_ns.setdefault("rs", {})

    @register_cell_magic
    def rust(line, cell):  # noqa: D401 - IPython magic
        args = shlex.split(line)
        gpu = "--gpu" in args
        quiet = "--verbose" not in args
        name = None
        if "--name" in args:
            name = args[args.index("--name") + 1]
        run(cell, gpu=gpu, quiet=quiet, name=name, results=ip.user_ns["rs"], cwd=os.getcwd())
