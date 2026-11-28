# TusoPerturb

The **final Y02 method**: gene-symbol features, ridge + weighted kNN + binary-ridge
prediction heads, and cross-fitted per-output calibration. Includes all **8,700
feature columns** and their **29 reference-data files (~21 MB)**. CPU only; no
account, GPU, or external feature download is needed after installation.

This is a method you fit on **your own measured training responses**, not a
pretrained expression model. It does not include benchmark datasets or scores.

## Install

Python 3.11 recommended. From this directory:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -c requirements.txt .
python smoke_test.py
```

A normal install includes the feature data and final model configuration.
The smoke test checks feature construction and both prediction heads using
real bundled reference values as test targets. It is an installation check,
not a biological benchmark.

## Use your data

Create `genes.txt`: one perturbation per line, including training and prediction
perturbations in the desired order. Human gene symbols are expected. `TP53`,
`TP53+ctrl`, and pairs such as `TP53+MYC` are supported.

Build the features:

```bash
tusoperturb features --genes-file genes.txt --donor K562 --out E.npz
```

Prepare NumPy files:

- `Y_train.npy`: finite float array, shape `(n_train, n_outputs)`. Use measured
  responses with consistent preprocessing, units, and output-column order.
- `train_idx.npy`: zero-based integer row indices into `genes.txt`/`E`,
  shape `(n_train,)`. Row `i` of `Y_train` must match `train_idx[i]`.
- Optional `test_idx.npy`: zero-based indices of rows to predict.

Fit and predict with the final Y02 shared head:

```bash
tusoperturb predict --features E.npz --targets Y_train.npy \
  --train-idx train_idx.npy --slot cellsim --out P.npy
```

`P.npy` contains `(n_perturbations, n_outputs)` predictions in `genes.txt` order.
For prediction rows only, add `--test-idx test_idx.npy`; their input index order
is retained. Some predictor normalizations depend on the prediction batch:
keep that batch fixed when comparing results.

`cellsim`, `scperturb`, `perturbhd_reg`, and `systema` use the same shared-head
configuration; `perturbhd_hit` selects the discovery head for your own continuous
phenotype-score targets. The slot does **not** preprocess your targets:
expression-change targets require an appropriate control baseline upstream;
Systema used log1p post-expression targets and its test-only prediction batch.
You must supply consistent responses and perform any downstream hit scoring.

Inspect the exact default model with `tusoperturb resolve --json`.
`python -m tusoperturb_v3.run` accepts the same subcommands.

### Python

```python
import numpy as np
from tusoperturb import build_features
from tusoperturb_v3 import final_spec, spec

genes = [s.strip() for s in open("genes.txt") if s.strip()]
E, blocks, coverage = build_features(genes, "K562")
train_idx = np.load("train_idx.npy")
Y_train = np.load("Y_train.npy")
with spec.installed(final_spec()) as model:
    P = model.predict(E, train_idx, Y_train, slot="cellsim")
np.save("P.npy", P)
```

The context manager restores the original package defaults afterward. Use
`final_spec()` rather than bare `tusoperturb.head_predict`, which does not
automatically activate the Y02 overrides/calibration. Spec installation patches
process-global state; do not install different specs concurrently in threads.

## Included features

| Block | Columns |
|---|---:|
| Reactome | 1,816 |
| GO Biological Process | 5,406 |
| MSigDB Hallmark | 50 |
| PROGENy | 14 |
| CollecTRI | 1,185 |
| STRING v12 node2vec | 128 |
| DepMap essentiality | 5 |
| DepMap co-essentiality bases | 64 + 32 |

The DepMap essentiality tables cover `K562`, `RPE1`, `HepG2`, and `Jurkat`;
other donors fall back to K562. Missing gene/block lookups produce zeros: inspect
the reported coverage rather than assuming every gene is covered. `blocks`
provides the exact column bounds. Earlier experimental sources such as PrimeKG
and language-model embeddings are not part of final Y02 and are not included.

## Repository

```text
tusoperturb/                  # original feature builders and predictor
  data/embeddings/            # all required reference matrices and metadata
tusoperturb_v3/               # original spec resolver and calibration
  configs/final_Y02.json      # unchanged final model configuration
smoke_test.py                 # reference-data-only installation check
pyproject.toml
requirements.txt             # tested dependency versions
LICENSE
UPSTREAM_COMMIT.txt
SHA256SUMS
```

No optimization history, figures, ablation grids, checkpoints, or benchmark
runner is required. Legacy benchmark convenience APIs may still mention an
external `perturb_2026` loader; use the CLI or Python matrix interface above,
which does not depend on it. Packaging changes only move reference data inside
the installable package and select Y02 by default in the CLI; the predictor,
feature-building calculations, calibration, and final configuration are retained.

**Data provenance and terms:** Reactome/GO BP via Enrichr; Hallmark from MSigDB;
PROGENy/CollecTRI reference tables; STRING v12 network embeddings; and DepMap
essentiality/co-essentiality tables. Their existing manifests and row/column
names are retained alongside the matrices. The upstream construction of the
RPE1 essentiality table is incompletely documented. Code is MIT; third-party
data retain their own terms. **Check those terms before publishing the bundled
data in a public GitHub repository**, particularly MSigDB-derived assets.
