"""The scikit-learn-compatible `dsml` package (skipped when dsml_native or numpy is missing)."""

import os
import pickle
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import numpy as np
    import dsml
except ImportError:  # pragma: no cover
    dsml = None

try:
    import sklearn  # noqa: F401

    HAVE_SKLEARN = True
except ImportError:  # pragma: no cover
    HAVE_SKLEARN = False


@unittest.skipIf(dsml is None, "dsml_native and numpy not installed")
class SklearnApiTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(300, 4))
        self.y = np.where(self.X[:, 0] + 0.5 * self.X[:, 1] > 0, "yes", "no")
        self.yr = 3 * self.X[:, 0] - self.X[:, 2] + rng.normal(scale=0.1, size=300)

    def test_classifier_with_string_labels_params_and_persistence(self):
        from dsml import RandomForestClassifier

        clf = RandomForestClassifier(n_estimators=30, random_state=0)
        self.assertEqual(clf.get_params()["n_estimators"], 30)
        self.assertIs(clf.fit(self.X, self.y), clf)
        self.assertEqual(list(clf.classes_), ["no", "yes"])
        p = clf.predict(self.X)
        self.assertEqual(set(p), {"no", "yes"})
        self.assertGreater(clf.score(self.X, self.y), 0.9)
        P = clf.predict_proba(self.X)
        self.assertEqual(P.shape, (300, 2))
        np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-9)
        with self.assertRaises(ValueError):
            clf.predict(self.X[:, :3])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "rf.dsmf")
            key = b"k" * 32
            clf.save(path, key=key)
            back = dsml.load(path, key=key)
            self.assertEqual(type(back).__name__, "RandomForestClassifier")
            np.testing.assert_array_equal(back.predict(self.X), p)
            with self.assertRaises(Exception):
                dsml.load(path, key=b"x" * 32)  # wrong key
        again = pickle.loads(pickle.dumps(clf))
        np.testing.assert_array_equal(again.predict(self.X), p)

    def test_regressor_and_unknown_names(self):
        from dsml import Ridge

        r = Ridge(alpha=0.1).fit(self.X, self.yr)
        self.assertGreater(r.score(self.X, self.yr), 0.98)
        with self.assertRaises(AttributeError):
            dsml.NoSuchModel
        self.assertIn("LogisticRegression", dsml.available_estimators())

    @unittest.skipUnless(HAVE_SKLEARN, "scikit-learn not installed")
    def test_works_inside_sklearn_tooling(self):
        from sklearn.base import clone
        from sklearn.model_selection import GridSearchCV, cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        from dsml import LogisticRegression

        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
        scores = cross_val_score(pipe, self.X, self.y, cv=3)
        self.assertGreater(scores.mean(), 0.9)
        c = clone(LogisticRegression(C=0.5))
        self.assertEqual(c.get_params()["C"], 0.5)
        gs = GridSearchCV(LogisticRegression(), {"C": [0.1, 1.0]}, cv=3).fit(self.X, self.y)
        self.assertIn(gs.best_params_["C"], (0.1, 1.0))


if __name__ == "__main__":
    unittest.main()
