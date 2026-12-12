"""scikit-learn compatibility tests: DSML and scikit-learn trained on the same data must reach
comparable quality. Skipped automatically when scikit-learn or the dsml CLI is unavailable.

Run: python -m unittest discover -s python/tests -p "test_sklearn_compat.py"
"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dsml_mlpilot import RustBackend, SklearnBackend  # noqa: E402
from dsml_mlpilot.backends import find_dsml_cli  # noqa: E402

try:
    import sklearn  # noqa: F401

    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False


def classification(n=600, seed=0):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        c = rng.randint(0, 2)
        X.append([rng.gauss(c * 1.5, 1.0), rng.gauss(-c, 1.0), rng.gauss(0, 1.0), rng.gauss(c * 0.5, 1.0)])
        y.append(c)
    return X, y


def regression(n=600, seed=1):
    rng = random.Random(seed)
    X = [[rng.uniform(-2, 2) for _ in range(4)] for _ in range(n)]
    y = [3 * r[0] - 2 * r[1] + r[2] * r[3] + rng.gauss(0, 0.3) for r in X]
    return X, y


def accuracy(p, t):
    return sum(a == b for a, b in zip(p, t)) / len(t)


def r2(p, t):
    m = sum(t) / len(t)
    return 1 - sum((a - b) ** 2 for a, b in zip(p, t)) / sum((b - m) ** 2 for b in t)


@unittest.skipUnless(HAVE_SKLEARN and find_dsml_cli() is not None, "needs scikit-learn and the dsml CLI")
class SklearnCompat(unittest.TestCase):
    CLF = ["LogisticRegression", "DecisionTreeClassifier", "RandomForestClassifier", "GaussianNB", "KNeighborsClassifier", "GradientBoostingClassifier"]
    REG = ["LinearRegression", "Ridge", "DecisionTreeRegressor", "RandomForestRegressor", "KNeighborsRegressor"]

    def _compare(self, models, data, metric, tol):
        X, y = data
        Xtr, ytr, Xte, yte = X[:450], y[:450], X[450:], y[450:]
        for name in models:
            with self.subTest(model=name):
                d = RustBackend(name, prefer_native=False).fit(Xtr, [float(v) for v in ytr])
                s = SklearnBackend(name).fit(Xtr, ytr)
                ds, ss = metric([float(v) for v in d.predict(Xte)], [float(v) for v in yte]), metric([float(v) for v in s.predict(Xte)], [float(v) for v in yte])
                self.assertGreaterEqual(ds, ss - tol, f"{name}: dsml={ds:.3f} sklearn={ss:.3f}")

    def test_classifiers(self):
        self._compare(self.CLF, classification(), accuracy, 0.05)

    def test_regressors(self):
        self._compare(self.REG, regression(), r2, 0.05)


if __name__ == "__main__":
    unittest.main()
