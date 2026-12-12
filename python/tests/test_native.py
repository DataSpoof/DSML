"""The in-process `dsml_native` extension: NumPy buffer path vs list path (skipped if not installed)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import numpy as np
    import dsml_native
except ImportError:  # pragma: no cover
    dsml_native = None


@unittest.skipIf(dsml_native is None, "dsml_native and numpy not installed")
class NativeBufferTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(500, 6))
        self.y = (self.X[:, 0] - self.X[:, 2] > 0).astype(np.float64)

    def test_buffer_and_list_paths_agree(self):
        a = dsml_native.Model("LogisticRegression", {"max_iter": 100})
        a.fit_buffer(self.X, self.y)
        b = dsml_native.Model("LogisticRegression", {"max_iter": 100})
        b.fit(self.X.tolist(), self.y.tolist())
        pa = np.frombuffer(a.predict_buffer(self.X), dtype=np.float64)
        pb = np.array(b.predict(self.X.tolist()))
        np.testing.assert_array_equal(pa, pb)
        raw, r, c = a.predict_proba_buffer(self.X)
        P = np.frombuffer(raw, dtype=np.float64).reshape(r, c)
        np.testing.assert_allclose(P, np.array(b.predict_proba(self.X.tolist())), rtol=0, atol=0)
        self.assertGreater((pa == self.y).mean(), 0.95)

    def test_rejects_wrong_layouts(self):
        m = dsml_native.Model("Ridge")
        for bad in (self.X.T, self.X.astype(np.float32), self.X[:, 0]):
            with self.assertRaises(ValueError):
                m.fit_buffer(bad, self.y)

    def test_mlpilot_backend_uses_native_mode(self):
        from dsml_mlpilot.backends import RustBackend

        b = RustBackend("RandomForestClassifier", {"n_estimators": 10})
        self.assertEqual(b.mode, "native")
        labels = np.where(self.y > 0, "pos", "neg")
        b.fit(self.X, labels)
        pred = b.predict(self.X[:50])
        self.assertTrue(set(pred) <= {"pos", "neg"})
        self.assertEqual(len(b.predict_proba(self.X[:3])), 3)


if __name__ == "__main__":
    unittest.main()
