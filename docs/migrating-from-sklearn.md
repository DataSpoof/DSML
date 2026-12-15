# Migrating from scikit-learn

DSML's Python package exposes its estimators with the scikit-learn interface, so most code changes
only in its imports.

```python
# before
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# after
from dsml import RandomForestClassifier, LogisticRegression
```

Install `pip install dsml-native dsml-mlpilot`. The `dsml` package ships in `dsml-mlpilot` and needs
NumPy; scikit-learn is optional.

## What stays the same

* `fit(X, y)` returns `self`. You also get `predict`, `predict_proba`, `predict_log_proba`,
  `score`, `get_params` and `set_params`.
* Fitted attributes end in `_`: `classes_`, `n_features_in_`, and `feature_names_in_` when you
  fit on a DataFrame.
* Class labels can be strings or any other hashable values; predictions come back as the same labels.
* The estimators work inside `Pipeline`, `make_pipeline`, `GridSearchCV`, `RandomizedSearchCV`,
  `cross_val_score` and `clone`. You can mix them with scikit-learn transformers.
* `pickle` works, and pickling stores the model as a DSMF byte string rather than code.

## What is different

| Topic | scikit-learn | DSML |
|---|---|---|
| Saving models | `joblib.dump`, which uses pickle and runs code on load | `est.save("m.dsmf", key=...)` writes a typed, code-free format with an optional signature. Load it with `dsml.load("m.dsmf", key=...)`, which verifies the signature. |
| Missing values | most estimators raise an error | tree ensembles and histogram gradient boosting handle `NaN`; other estimators raise an error |
| Hyper-parameter names | sklearn names | the same names wherever the algorithm matches; `get_params()` lists what the DSML model accepts |
| `random_state` | `int` or `RandomState` | `int` only |
| Sparse input | `scipy.sparse` | convert with `.toarray()`; the native API has its own sparse types |
| Estimators | about 200 | `dsml.available_estimators()` lists them; missing ones raise `AttributeError` on import |

## Using the speed

Speed-ups versus scikit-learn are measured in [BENCHMARKS.md](../BENCHMARKS.md). The biggest gains
are in nearest neighbours, histogram gradient boosting and inference latency. Training a simple
linear model on small data runs at about the same speed as scikit-learn.

## Moving a deployed model

1. Retrain with the DSML estimator. Even when the algorithm is the same, a scikit-learn pickle
   cannot be converted safely.
2. Compare the two models on a holdout set (`score`, or `dsml model-card`).
3. Save a signed copy with `est.save(path, key=...)`, then register it in `dsml-serve` and promote
   it through approvals (see [serving.md](serving.md)).
4. Run the new model as a shadow (`--shadow`) next to the old one before you switch traffic.
