"""Run an MLPilot project described by ``mlpilot.yaml``.

``python -m dsml_mlpilot path/to/mlpilot.yaml`` prints a JSON report.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from typing import Any, Dict

from .backends import RustBackend, find_dsml_cli, get_backend
from .config import MLPilotConfig


def _load_csv(path: str, target: str):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or target not in rows[0]:
        raise ValueError(f"{path}: missing target column {target!r}")
    feats = [c for c in rows[0] if c != target]
    X, y = [], []
    for r in rows:
        try:
            X.append([float(r[c]) for c in feats])
        except ValueError as e:
            raise ValueError(f"non-numeric feature value in {path}: {e}") from e
        v = r[target]
        try:
            y.append(float(v))
        except ValueError:
            y.append(v)
    return X, y, feats


def run_project(config_path: str) -> Dict[str, Any]:
    cfg = MLPilotConfig.load(config_path)
    base = os.path.dirname(os.path.abspath(config_path))
    if cfg.backend == "dsml" and find_dsml_cli() is not None:
        try:
            import dsml_native  # noqa: F401
        except ImportError:
            # Pure-CLI path: let the Rust side read the CSV and train end-to-end.
            return RustBackend(cfg.model, cfg.params)._run("train", "--config", os.path.abspath(config_path))
    X, y, feats = _load_csv(os.path.join(base, cfg.data_path), cfg.target)
    be = get_backend(cfg.backend, cfg.model, cfg.params)
    scores = be.evaluate(X, y, cfg.cv_folds, cfg.scoring) if cfg.cv_folds >= 2 else []
    be.fit(X, y)
    report: Dict[str, Any] = {"ok": True, "project": cfg.project, "backend": cfg.backend, "model": cfg.model, "features": feats, "n_samples": len(X), "cv_scores": scores}
    if scores:
        report["cv_mean"] = sum(scores) / len(scores)
    if cfg.model_path:
        out = os.path.join(base, cfg.model_path)
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        be.save(out)
        report["model_path"] = out
    return report


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m dsml_mlpilot mlpilot.yaml", file=sys.stderr)
        return 2
    try:
        print(json.dumps(run_project(argv[0])))
        return 0
    except Exception as e:  # report, do not traceback-dump into pipelines
        print(json.dumps({"ok": False, "error": str(e)}))
        return 1
