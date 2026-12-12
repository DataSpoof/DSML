"""Tests for dsml_mlpilot (stdlib unittest; run: python -m unittest discover -s python/tests)."""

import json
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dsml_mlpilot import MLPilotConfig, RustBackend, SklearnBackend, parse_yaml, run_project  # noqa: E402
from dsml_mlpilot.backends import find_dsml_cli  # noqa: E402
from dsml_mlpilot.config import ConfigError  # noqa: E402


def blobs(n=120, seed=0):
    rng = random.Random(seed)
    X, y = [], []
    for i in range(n):
        c = i % 2
        X.append([rng.gauss(2.0 * c, 0.6), rng.gauss(-1.5 * c, 0.6), rng.random()])
        y.append("churn" if c else "stay")
    return X, y


class ConfigTests(unittest.TestCase):
    SAMPLE = "project: p\nbackend: sklearn # alt\ndata:\n  path: d.csv\n  target: t\nmodel:\n  name: Ridge\n  params:\n    alpha: 0.5\n    fit_intercept: true\nevaluation:\n  cv_folds: 3\n"

    def test_parse(self):
        c = MLPilotConfig.from_yaml(self.SAMPLE)
        self.assertEqual((c.backend, c.model, c.cv_folds), ("sklearn", "Ridge", 3))
        self.assertEqual(c.params, {"alpha": 0.5, "fit_intercept": True})
        self.assertEqual(parse_yaml("xs: [1, a]\nys:\n  - 2\n"), {"xs": [1, "a"], "ys": [2]})

    def test_rejects(self):
        for bad in ["a: &x 1", "a: 1\na: 2", "a:\n  b: 1\n c: 2", "a: |\n  t", "backend: tf\ndata:\n  path: x\n  target: y"]:
            with self.assertRaises(ConfigError, msg=bad):
                MLPilotConfig.from_yaml(bad) if bad.startswith("backend") else parse_yaml(bad)


@unittest.skipIf(find_dsml_cli() is None, "dsml CLI not built (cargo build -p dsml)")
class RustBackendCliTests(unittest.TestCase):
    def test_persistable_model_with_string_labels(self):
        X, y = blobs()
        be = RustBackend("RandomForestClassifier", {"n_estimators": 20}, prefer_native=False)
        self.assertEqual(be.mode, "cli")
        be.fit(X[:90], y[:90])
        pred = be.predict(X[90:])
        acc = sum(p == t for p, t in zip(pred, y[90:])) / 30
        self.assertGreater(acc, 0.85)
        proba = be.predict_proba(X[90:93])
        self.assertAlmostEqual(sum(proba[0]), 1.0, places=6)
        with tempfile.TemporaryDirectory() as d:
            be.save(os.path.join(d, "m.dsmf"))
            self.assertTrue(os.path.getsize(os.path.join(d, "m.dsmf")) > 0)
        scores = be.evaluate(X, y, folds=3)
        self.assertEqual(len(scores), 3)
        self.assertEqual(be.info()["backend"], "dsml")
        be.close()

    def test_every_model_persists(self):
        X, _ = blobs()
        y = [2.0 * r[0] - r[1] for r in X]
        for name in ("KNeighborsRegressor", "SVR", "MLPRegressor", "HistGradientBoostingRegressor"):
            be = RustBackend(name, prefer_native=False)
            with self.assertRaises(RuntimeError):
                be.save("unused.dsmf")
            be.fit(X, y)
            p = be.predict(X[:5])
            self.assertEqual(len(p), 5, name)
            with tempfile.TemporaryDirectory() as d:
                be.save(os.path.join(d, "m.dsmf"))
                self.assertTrue(os.path.getsize(os.path.join(d, "m.dsmf")) > 0, name)
        with self.assertRaises(ValueError):
            be.predict([[1.0, 2.0]])

    def test_run_project(self):
        X, y = blobs()
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "train.csv"), "w", encoding="utf-8") as f:
                f.write("a,b,c,label\n" + "".join(f"{r[0]},{r[1]},{r[2]},{t}\n" for r, t in zip(X, y)))
            with open(os.path.join(d, "mlpilot.yaml"), "w", encoding="utf-8") as f:
                f.write("project: demo\nbackend: dsml\ndata:\n  path: train.csv\n  target: label\nmodel:\n  name: LogisticRegression\nevaluation:\n  cv_folds: 3\noutput:\n  model_path: out/model.dsmf\n")
            rep = run_project(os.path.join(d, "mlpilot.yaml"))
            self.assertTrue(rep["ok"], rep)
            self.assertGreater(rep["cv_mean"], 0.85)
            self.assertTrue(os.path.exists(os.path.join(d, "out", "model.dsmf")))


class SklearnBackendTests(unittest.TestCase):
    def test_missing_sklearn_is_reported(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            with self.assertRaises(RuntimeError):
                SklearnBackend("RandomForestClassifier")
            return
        X, y = blobs()
        be = SklearnBackend("RandomForestClassifier", {"n_estimators": 20})
        be.fit(X, y)
        self.assertEqual(len(be.predict(X[:3])), 3)


if __name__ == "__main__":
    unittest.main()
