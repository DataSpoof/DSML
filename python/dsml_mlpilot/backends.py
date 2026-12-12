"""Backend implementations for MLPilot.

``MLBackend`` is the contract; ``RustBackend`` runs DSML and ``SklearnBackend`` runs scikit-learn.
Inputs ``X`` may be lists of rows or anything with ``.tolist()`` (NumPy, pandas ``.values``).
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

Rows = List[List[float]]



def _rows(x: Any) -> Rows:
    if hasattr(x, "tolist"):
        x = x.tolist()
    rows = [[float(v) for v in r] for r in x]
    if rows and any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("all rows of X must have the same length")
    return rows


def _f64_array(x: Any, ndim: int):
    """A C-contiguous float64 NumPy array for the native buffer path, or None (no NumPy / not numeric)."""
    try:
        import numpy as np
    except ImportError:
        return None
    try:
        a = np.ascontiguousarray(x, dtype=np.float64)  # no copy when x already is one
    except (TypeError, ValueError):
        return None
    return a if a.ndim == ndim else None


def _vec(y: Any) -> list:
    return list(y.tolist() if hasattr(y, "tolist") else y)


class MLBackend(ABC):
    """Contract shared by every MLPilot engine (mirrors the Rust ``MLBackend`` trait)."""

    name: str = "abstract"

    @abstractmethod
    def fit(self, X: Any, y: Sequence[Any]) -> "MLBackend": ...

    @abstractmethod
    def predict(self, X: Any) -> list: ...

    @abstractmethod
    def predict_proba(self, X: Any) -> Rows: ...

    @abstractmethod
    def evaluate(self, X: Any, y: Sequence[Any], folds: int = 5, scoring: Optional[str] = None) -> List[float]: ...

    @abstractmethod
    def save(self, path: str) -> None: ...

    @abstractmethod
    def info(self) -> Dict[str, Any]: ...


# --------------------------------------------------------------------------------------------- DSML


def find_dsml_cli() -> Optional[str]:
    """Locate the ``dsml`` executable: $DSML_BIN, PATH, then this repo's cargo target directories."""
    env = os.environ.get("DSML_BIN")
    if env and Path(env).is_file():
        return env
    found = shutil.which("dsml")
    if found:
        return found
    repo = Path(__file__).resolve().parents[2]
    for profile in ("release", "debug"):
        for name in ("dsml.exe", "dsml"):
            p = repo / "target" / profile / name
            if p.is_file():
                return str(p)
    return None


class RustBackend(MLBackend):
    """DSML backend. Uses the in-process ``dsml_native`` extension when installed, else the CLI.

    In CLI mode the model is trained once and saved to a private temporary DSMF artifact, and
    predictions are made from that artifact. Every DSML model can be persisted. Temporary files
    live in a private directory removed by :meth:`close`.
    """

    name = "dsml"

    def __init__(self, model: str = "RandomForestClassifier", params: Optional[Dict[str, Any]] = None, *, prefer_native: bool = True, cli: Optional[str] = None):
        self.model = model
        self.params = dict(params or {})
        self._native = None
        self._mod = None
        if prefer_native:
            try:
                import dsml_native  # type: ignore

                self._mod = dsml_native
                self._native = dsml_native.Model(model, self.params)
            except ImportError:
                self._native = None
        self._cli = None if self._native is not None else (cli or find_dsml_cli())
        if self._native is None and self._cli is None:
            raise RuntimeError("DSML not found: install dsml_native (maturin) or build the CLI (cargo build --release -p dsml) / set DSML_BIN")
        self._tmp: Optional[tempfile.TemporaryDirectory] = None
        self._train_csv: Optional[str] = None
        self._artifact: Optional[str] = None
        self._classes: Optional[List[str]] = None
        self._n_features: Optional[int] = None

    # ---- helpers
    @property
    def mode(self) -> str:
        return "native" if self._native is not None else "cli"

    def _dir(self) -> str:
        if self._tmp is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="dsml_mlpilot_")
        return self._tmp.name

    def _run(self, *args: str) -> Dict[str, Any]:
        proc = subprocess.run([self._cli, *args], capture_output=True, text=True, timeout=3600)
        try:
            out = json.loads(proc.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            raise RuntimeError(f"dsml CLI failed (exit {proc.returncode}): {proc.stderr.strip()[:500]}")
        if not out.get("ok", True):
            raise RuntimeError(f"dsml: {out.get('error')}")
        return out

    def _write_csv(self, path: str, X: Rows, y: Optional[list] = None) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([f"f{i}" for i in range(len(X[0]))] + (["__target__"] if y is not None else []))
            for i, r in enumerate(X):
                w.writerow([repr(v) for v in r] + ([y[i]] if y is not None else []))

    def _decode(self, preds: List[float]) -> list:
        if self._classes is None:
            return preds
        return [self._classes[int(p)] for p in preds]

    # ---- contract
    def fit(self, X: Any, y: Sequence[Any]) -> "RustBackend":
        # native + NumPy: hand the array over through the buffer protocol (no per-element lists)
        xa = _f64_array(X, 2) if self._native is not None and hasattr(self._native, "fit_buffer") else None
        X, y = (xa if xa is not None else _rows(X)), _vec(y)
        if len(X) != len(y) or not len(X):
            raise ValueError("X and y must be non-empty and have the same length")
        self._n_features = len(X[0])
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in y)
        if self._native is not None:
            if not numeric:
                self._classes = sorted({str(v) for v in y})
                y = [float(self._classes.index(str(v))) for v in y]
            yf = [float(v) for v in y]
            if xa is not None:
                self._native.fit_buffer(xa, _f64_array(yf, 1))
            else:
                self._native.fit(X, yf)
            return self
        self._train_csv = os.path.join(self._dir(), "train.csv")
        self._write_csv(self._train_csv, X, y)
        # every DSML model persists: train once into a private artifact, then predict from it
        art = os.path.join(self._dir(), "model.dsmf")
        out = self._run("fit", "--model", self.model, "--params", json.dumps(self.params), "--train", self._train_csv, "--target", "__target__", "--out", art)
        self._artifact = art
        self._classes = out.get("classes")
        return self

    def _predict(self, X: Any, proba: bool) -> Dict[str, Any]:
        X = _rows(X)
        if self._n_features is None:
            raise RuntimeError("call fit() first")
        if X and len(X[0]) != self._n_features:
            raise ValueError(f"expected {self._n_features} features, got {len(X[0])}")
        test = os.path.join(self._dir(), "test.csv")
        self._write_csv(test, X)
        flags = ["--proba"] if proba else []
        if self._artifact:
            return self._run("predict", "--artifact", self._artifact, "--data", test, *flags)
        out = self._run("fit-predict", "--model", self.model, "--params", json.dumps(self.params), "--train", self._train_csv, "--target", "__target__", "--test", test, *flags)
        self._classes = out.get("classes", self._classes)
        return out

    def predict(self, X: Any) -> list:
        if self._native is not None:
            xa = _f64_array(X, 2) if hasattr(self._native, "predict_buffer") else None
            if xa is not None:
                import numpy as np

                return self._decode(np.frombuffer(self._native.predict_buffer(xa), dtype=np.float64).tolist())
            return self._decode(self._native.predict(_rows(X)))
        return self._decode(self._predict(X, False)["predictions"])

    def predict_proba(self, X: Any) -> Rows:
        if self._native is not None:
            xa = _f64_array(X, 2) if hasattr(self._native, "predict_proba_buffer") else None
            if xa is not None:
                import numpy as np

                b, r, c = self._native.predict_proba_buffer(xa)
                return np.frombuffer(b, dtype=np.float64).reshape(r, c).tolist()
            return self._native.predict_proba(_rows(X))
        return self._predict(X, True)["proba"]

    def evaluate(self, X: Any, y: Sequence[Any], folds: int = 5, scoring: Optional[str] = None) -> List[float]:
        X, y = _rows(X), _vec(y)
        if not all(isinstance(v, (int, float)) for v in y):
            classes = sorted({str(v) for v in y})
            y = [float(classes.index(str(v))) for v in y]
        if self._native is not None:
            return self._native.evaluate(X, [float(v) for v in y], folds, scoring or "accuracy")
        # CLI path: run `dsml train` on a generated config
        d = self._dir()
        data = os.path.join(d, "eval.csv")
        self._write_csv(data, X, y)
        cfg = os.path.join(d, "eval.yaml")
        lines = ["backend: dsml", "data:", "  path: eval.csv", "  target: __target__", "model:", f"  name: {self.model}"]
        if self.params:
            lines.append("  params:")
            lines += [f"    {k}: {json.dumps(v) if isinstance(v, str) else v}" for k, v in self.params.items()]
        lines += ["evaluation:", f"  cv_folds: {int(folds)}"] + ([f"  scoring: {scoring}"] if scoring else [])
        with open(cfg, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return self._run("train", "--config", cfg)["cv_scores"]

    def save(self, path: str) -> None:
        if self._native is not None:
            self._native.save(path)
            return
        if not self._artifact:
            raise RuntimeError("call fit() first")
        shutil.copyfile(self._artifact, path)

    def info(self) -> Dict[str, Any]:
        base = {"backend": "dsml", "mode": self.mode, "model": self.model, "params": self.params}
        if self._native is not None:
            base.update(json.loads(self._native.info()))
        elif self._cli:
            base["dsml"] = self._run("info")
        return base

    def close(self) -> None:
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    def __del__(self):  # best effort
        try:
            self.close()
        except Exception:
            pass


# ------------------------------------------------------------------------------------------ sklearn

_SKLEARN = {
    "LinearRegression": "sklearn.linear_model", "Ridge": "sklearn.linear_model", "Lasso": "sklearn.linear_model",
    "ElasticNet": "sklearn.linear_model", "LogisticRegression": "sklearn.linear_model", "SGDClassifier": "sklearn.linear_model",
    "SGDRegressor": "sklearn.linear_model", "DecisionTreeClassifier": "sklearn.tree", "DecisionTreeRegressor": "sklearn.tree",
    "RandomForestClassifier": "sklearn.ensemble", "RandomForestRegressor": "sklearn.ensemble",
    "ExtraTreesClassifier": "sklearn.ensemble", "ExtraTreesRegressor": "sklearn.ensemble",
    "GradientBoostingClassifier": "sklearn.ensemble", "GradientBoostingRegressor": "sklearn.ensemble",
    "HistGradientBoostingClassifier": "sklearn.ensemble", "HistGradientBoostingRegressor": "sklearn.ensemble",
    "AdaBoostClassifier": "sklearn.ensemble", "AdaBoostRegressor": "sklearn.ensemble",
    "KNeighborsClassifier": "sklearn.neighbors", "KNeighborsRegressor": "sklearn.neighbors",
    "GaussianNB": "sklearn.naive_bayes", "MultinomialNB": "sklearn.naive_bayes", "SVC": "sklearn.svm", "SVR": "sklearn.svm",
    "MLPClassifier": "sklearn.neural_network", "MLPRegressor": "sklearn.neural_network",
}


class SklearnBackend(MLBackend):
    """scikit-learn backend (requires ``pip install scikit-learn``). Saves with ``skops`` when available,
    because pickle/joblib files can execute code when loaded."""

    name = "sklearn"

    def __init__(self, model: str = "RandomForestClassifier", params: Optional[Dict[str, Any]] = None):
        try:
            import importlib

            mod = _SKLEARN.get(model)
            if mod is None:
                raise ValueError(f"model {model!r} has no scikit-learn mapping")
            cls = getattr(importlib.import_module(mod), model)
        except ImportError as e:
            raise RuntimeError("SklearnBackend needs scikit-learn: pip install scikit-learn") from e
        self.model, self.params = model, dict(params or {})
        self.est = cls(**self.params)

    def fit(self, X, y):
        self.est.fit(_rows(X), _vec(y))
        return self

    def predict(self, X):
        return list(self.est.predict(_rows(X)))

    def predict_proba(self, X):
        return [list(r) for r in self.est.predict_proba(_rows(X))]

    def evaluate(self, X, y, folds=5, scoring=None):
        from sklearn.model_selection import cross_val_score

        return list(cross_val_score(self.est, _rows(X), _vec(y), cv=folds, scoring=scoring))

    def save(self, path):
        try:
            import skops.io as sio  # type: ignore
        except ImportError as e:
            raise RuntimeError("saving sklearn models safely needs skops (pip install skops); pickle is deliberately not used") from e
        sio.dump(self.est, path)

    def info(self):
        import sklearn

        return {"backend": "sklearn", "version": sklearn.__version__, "model": self.model, "params": self.params}


def get_backend(kind: str, model: str, params: Optional[Dict[str, Any]] = None) -> MLBackend:
    kind = kind.lower()
    if kind in ("dsml", "rust"):
        return RustBackend(model, params)
    if kind in ("sklearn", "scikit-learn"):
        return SklearnBackend(model, params)
    raise ValueError(f"unknown backend {kind!r}")
