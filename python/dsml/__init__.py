"""scikit-learn-compatible estimators backed by DSML (Rust).

    from dsml import RandomForestClassifier, StandardScaler   # any registered DSML estimator
    clf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_train, y_train)
    clf.predict(X_test); clf.predict_proba(X_test); clf.score(X_test, y_test)
    clf.save("model.dsmf", key=b"...32+ byte key...")    # signed, code-free model file
    clf = RandomForestClassifier.load("model.dsmf", key=b"...")

The estimators follow the scikit-learn API: ``get_params``/``set_params``, ``fit`` returns
``self``, fitted attributes end in ``_`` (``classes_``, ``n_features_in_``,
``feature_names_in_``), and they work inside ``sklearn.pipeline.Pipeline``,
``GridSearchCV``, ``cross_val_score`` and ``clone`` when scikit-learn is installed. Class
labels may be any hashable values (strings, ints); they are encoded for the Rust model and
decoded on the way out.

Needs the ``dsml-native`` extension (``pip install dsml-native``) and NumPy.
"""

from __future__ import annotations

import numpy as np

try:
    import dsml_native as _native
except ImportError as e:  # pragma: no cover
    raise ImportError("the dsml package needs the dsml-native extension: pip install dsml-native") from e

try:  # integrate with scikit-learn when present (mixins provide tags/score semantics)
    from sklearn.base import BaseEstimator as _SkBase, ClassifierMixin as _SkClf, RegressorMixin as _SkReg

    _HAVE_SKLEARN = True
except ImportError:  # pragma: no cover
    _SkBase, _SkClf, _SkReg = object, object, object
    _HAVE_SKLEARN = False

__version__ = _native.__version__
__all__ = ["DSMLEstimator", "available_estimators", "load"]


def _catalog():
    if hasattr(_native, "catalog"):
        return list(_native.catalog())
    out = []
    for n in _native.models():
        c = n.endswith(("Classifier", "NB")) or n in ("LogisticRegression", "SVC", "LinearSVC", "Perceptron")
        out.append((n, c, not c))
    return out


def _as_2d(X):
    names = None
    if hasattr(X, "columns"):  # pandas / polars
        names = np.asarray([str(c) for c in X.columns], dtype=object)
        X = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    if X.ndim == 1:
        raise ValueError("Expected a 2-D array; reshape single samples with X.reshape(1, -1)")
    if X.ndim != 2:
        raise ValueError(f"Expected a 2-D array, got {X.ndim}-D")
    return X, names


class DSMLEstimator(_SkBase):
    """Base class: a DSML estimator with the scikit-learn interface."""

    _dsml_name: str = ""
    _is_classifier = False
    _is_regressor = False

    def __init__(self, **params):
        self._params = dict(params)
        for k, v in params.items():
            setattr(self, k, v)

    # -- parameters ------------------------------------------------------------------
    def get_params(self, deep=True):
        return dict(self._params)

    def set_params(self, **params):
        for k, v in params.items():
            self._params[k] = v
            setattr(self, k, v)
        return self

    def __repr__(self):
        args = ", ".join(f"{k}={v!r}" for k, v in sorted(self._params.items()))
        return f"{type(self).__name__}({args})"

    def __sklearn_tags__(self):  # scikit-learn >= 1.6
        tags = super().__sklearn_tags__() if _HAVE_SKLEARN else None
        if tags is not None:
            tags.input_tags.allow_nan = True
        return tags

    # -- training / inference --------------------------------------------------------
    def _new_model(self):
        # DSML parameter names are snake_case; scikit-learn's `C` / `L1_ratio` style maps to lower case
        params = {k.lower(): v for k, v in self._params.items() if v is not None}
        return _native.Model(self._dsml_name, params)

    def fit(self, X, y=None):
        X, names = _as_2d(X)
        if y is None:
            y_enc = np.zeros(X.shape[0])
        else:
            y = np.asarray(y)
            if y.ndim != 1 or y.shape[0] != X.shape[0]:
                raise ValueError("y must be 1-D with one value per row of X")
            if self._is_classifier:
                self.classes_, y_enc = np.unique(y, return_inverse=True)
                y_enc = y_enc.astype(np.float64)
            else:
                y_enc = y.astype(np.float64)
        self._model = self._new_model()
        self._model.fit_buffer(X, np.ascontiguousarray(y_enc))
        self.n_features_in_ = X.shape[1]
        if names is not None:
            self.feature_names_in_ = names
        return self

    def _check(self, X):
        if not hasattr(self, "_model"):
            raise _not_fitted(self)
        X, _ = _as_2d(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, but {type(self).__name__} was fitted with {self.n_features_in_}")
        return X

    def predict(self, X):
        X = self._check(X)
        p = np.frombuffer(self._model.predict_buffer(X), dtype=np.float64).copy()
        if self._is_classifier and hasattr(self, "classes_"):
            return self.classes_[np.clip(np.rint(p).astype(np.int64), 0, len(self.classes_) - 1)]
        return p

    def predict_proba(self, X):
        X = self._check(X)
        raw, r, c = self._model.predict_proba_buffer(X)
        return np.frombuffer(raw, dtype=np.float64).reshape(r, c).copy()

    def predict_log_proba(self, X):
        with np.errstate(divide="ignore"):
            return np.log(self.predict_proba(X))

    def transform(self, X):
        """Transformers (scalers, PCA, ...): DSML returns the transformed rows via predict_proba."""
        return self.predict_proba(X)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def score(self, X, y, sample_weight=None):
        y = np.asarray(y)
        p = self.predict(X)
        w = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        if self._is_classifier:
            return float(np.average(p == y, weights=w))
        y = y.astype(np.float64)
        ss_res = np.average((y - p) ** 2, weights=w)
        ss_tot = np.average((y - np.average(y, weights=w)) ** 2, weights=w)
        return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    # -- persistence -----------------------------------------------------------------
    def save(self, path, key: bytes | None = None):
        """Write a DSMF artifact (signed with HMAC-SHA256 when ``key`` is given)."""
        if not hasattr(self, "_model"):
            raise _not_fitted(self)
        self._model.save(str(path), key)
        meta = {"classes": None if not hasattr(self, "classes_") else self.classes_.tolist(), "n_features": self.n_features_in_}
        import json

        with open(str(path) + ".sklearn.json", "w", encoding="utf-8") as f:
            json.dump(meta, f)

    @classmethod
    def load(cls, path, key: bytes | None = None):
        """Load an artifact written by :meth:`save` (verifying its signature when ``key`` is given)."""
        import json
        import os

        model = _native.Model.load(str(path), key)
        est = _class_for(json.loads(model.info()).get("model", cls._dsml_name))() if cls is DSMLEstimator else cls()
        est._model = model
        side = str(path) + ".sklearn.json"
        if os.path.exists(side):
            with open(side, encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("classes") is not None:
                est.classes_ = np.asarray(meta["classes"])
            est.n_features_in_ = meta.get("n_features")
        return est

    def __getstate__(self):  # pickling: store the model as a DSMF byte string, never code
        import os
        import tempfile

        state = {k: v for k, v in self.__dict__.items() if k != "_model"}
        if hasattr(self, "_model"):
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "m.dsmf")
                self._model.save(p, None)
                with open(p, "rb") as f:
                    state["_dsmf"] = f.read()
        return state

    def __setstate__(self, state):
        import os
        import tempfile

        blob = state.pop("_dsmf", None)
        self.__dict__.update(state)
        if blob is not None:
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "m.dsmf")
                with open(p, "wb") as f:
                    f.write(blob)
                self._model = _native.Model.load(p, None)


def _not_fitted(est):
    try:
        from sklearn.exceptions import NotFittedError

        return NotFittedError(f"This {type(est).__name__} instance is not fitted yet. Call 'fit' first.")
    except ImportError:  # pragma: no cover
        return AttributeError(f"{type(est).__name__} is not fitted")


_CLASSES: dict = {}


def _class_for(name: str):
    if name in _CLASSES:
        return _CLASSES[name]
    info = {n: (c, r) for n, c, r in _catalog()}
    if name not in info:
        raise AttributeError(f"DSML has no estimator named {name!r}")
    is_clf, is_reg = info[name]
    bases = (DSMLEstimator,) + ((_SkClf,) if is_clf and _HAVE_SKLEARN else (_SkReg,) if is_reg and _HAVE_SKLEARN else ())
    if _HAVE_SKLEARN:  # sklearn wants mixins before BaseEstimator in the MRO
        bases = bases[1:] + bases[:1]
    cls = type(name, bases, {"_dsml_name": name, "_is_classifier": is_clf, "_is_regressor": is_reg, "__module__": __name__,
                             "__doc__": f"DSML ``{name}`` with the scikit-learn estimator interface."})
    _CLASSES[name] = cls
    return cls


def available_estimators():
    """Names of every estimator importable from this package."""
    return [n for n, _, _ in _catalog()]


def load(path, key: bytes | None = None):
    """Load any saved DSML model as the matching estimator class."""
    return DSMLEstimator.load(path, key)


def __getattr__(name):  # `from dsml import RandomForestClassifier`
    if name[:1].isupper():
        return _class_for(name)
    raise AttributeError(name)


def __dir__():
    return sorted(list(globals()) + available_estimators())
