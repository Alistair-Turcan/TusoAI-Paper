# TusoSWING

Minimal source-only implementation of the TusoSWING supervised method:
relevance-weighted SVD, residual-based sample reweighting, and a
sigmoid-calibrated XGBoost cross-validation ensemble.

The trainer is unchanged from this project's verified full implementation;
only the NumPy import was added to make it standalone.

## Install

Use Python 3.11. From this repository's root:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Fit and predict

Provide prepared numeric embeddings in the **same embedding space and feature
order**: `X_train.npy` and `X_query.npy` are 2D arrays; `y_train.npy` is an
aligned 1D array. The example below expects both binary labels, 0 and 1.
Fit using training rows only, never held-out labels.

```python
from types import SimpleNamespace
import numpy as np
from threadpoolctl import threadpool_limits
from tusoswing import train_xgboost_model_tusoai

X_train = np.load("X_train.npy", allow_pickle=False)
y_train = np.load("y_train.npy", allow_pickle=False)
X_query = np.load("X_query.npy", allow_pickle=False)

# Requested Class I settings used in this project.
params = SimpleNamespace(
    n_estimators=232,
    max_depth=6,
    learning_rate=0.9402316101150048,
    random_state=42,
    n_jobs=2,
)

with threadpool_limits(2):
    model = train_xgboost_model_tusoai(X_train, y_train, params)
    probabilities = model.predict_proba(X_query)

# Probability columns follow model.classes_.
positive_column = np.flatnonzero(model.classes_ == 1).item()
np.save("scores.npy", probabilities[:, positive_column])
```

`model.predict(X_query)` returns class labels. Other requested context settings:

| Context | n_estimators | max_depth | learning_rate |
|---|---:|---:|---:|
| Class II | 341 | 9 | 0.6534638199102993 |
| Mixed | 269 | 9 | 0.6082359422582875 |
| Missense | 375 | 6 | 0.08966 |

The trainer adjusts requested capacity and regularization internally; pass
these requested values, not already-transformed settings.

## Scope

- Includes only the trainer, dependencies and this README.
- Sequence encoding, prepared features, datasets, pretrained weights,
  baselines and ablations are not included.
- New fits on supplied features are not historical benchmark reproductions.
- The returned model uses function-local classes; portable standard
  pickle/joblib serialization is not supported by this minimal release.
- No license is assigned here. Confirm ownership and applicable source and
  dependency terms before redistribution.
