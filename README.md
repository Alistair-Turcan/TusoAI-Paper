# TusoAI methods

Fourteen standalone methods for prepared feature matrices and expression data.
Each folder has its own dependencies. These are not raw-data preprocessing
pipelines or pretrained models unless explicitly stated below.

## Installation

Python 3.11 on Linux was tested. Install only the method you need, in a separate
environment. For example, from the repository root:

```bash
cd rna-atac-integration
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

Use the same steps in any other method folder. For **TusoPerturb**, also run
`uv pip install .` to install its package and command. Keep **TusoVEP** in a
separate environment: its NumPy/SciPy versions differ from the other methods.
Requirements pin direct dependencies, not every transitive dependency.
RNA–protein integration uses the CPU PyTorch wheel; XGBoost methods use the CPU
wheel. GPU execution and cross-platform bitwise reproducibility are not guaranteed.

Commands and imports below run from the corresponding method folder with its
environment activated. For repeatable CPU execution:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
```

## TusoMissense

```bash
python score.py --dataset clinical --output output/clinical.parquet
python score.py --dataset dms --output output/dms.parquet
python score.py --dataset clinical --input prepared.parquet --output output/custom.csv
```

Clinical and DMS features are bundled. Inputs are prepared Parquet tables, not
raw sequences or VCFs. `score.py` defines the exact ordered feature schemas.
Clinical output contains `gene`, `mutant1`, and `tusomissense_score`; DMS output
contains `DMS_id`, `mutant`, and `tusomissense_score`.

The loader combines all seven DMS storage shards before scoring. Scores depend
on the supplied collection: do not score shards independently and concatenate
the results. Custom tables need unique, nonmissing variant keys and all schema
columns. Outputs must be new `.parquet` or `.csv` files. No hash manifest is used.

## TusoPerturb

The single `tusoperturb` package includes the final Y02 configuration,
postcalibration, and reference features.

```bash
tusoperturb resolve --json
tusoperturb features --genes-file genes.txt --donor K562 --out features.npz
tusoperturb predict --features features.npz --targets targets.npy \
  --train-idx train_idx.npy --test-idx test_idx.npy \
  --slot cellsim --out predictions.npy
```

`genes.txt` has one perturbation per line, covering training and query rows in
their intended order. Features have 8,700 columns. `train_idx.npy` and
`test_idx.npy` contain integer feature-row indices. `targets.npy` is
**training rows × outputs**, in `train_idx` order. Prediction fits the method
and returns **test rows × outputs**.

Slots: `cellsim`, `scperturb`, `perturbhd_reg`, `systema`, `perturbhd_hit`.
Reference donors: K562, RPE1, HepG2, Jurkat; unknown donors fall back to K562.
Check reported coverage for unrecognized perturbation names.

```python
from tusoperturb import build_features, spec, final_spec

E, offsets, coverage = build_features(genes, "K562")
with spec.installed(final_spec()) as model:
    prediction = model.predict(E, train_idx, Y_train, "cellsim", test_idx)
```

The matrix interfaces above use bundled assets. Benchmark-specific APIs using
`build_shared_features()` or AnnData shaping additionally require the external
`perturb_2026` loader. Hit benchmark integration also needs mean-effect tables
through `TUSOPERTURB_MEAN_EFFECT_DIR`; these are not bundled.

## TusoE2G

The full prepared feature table is available at
`tusoe2g/data/features.parquet` through Git LFS. If your checkout contains
only an LFS pointer, install Git LFS and run these commands from the
repository root:

```bash
git lfs install
git lfs pull --include="tusoe2g/data/features.parquet"
```

The table must contain the 55 predictors listed in `data/predictors_55.txt`,
plus `snp`, `gene`, `chr`, `positive`, and `train_include`. Keep training rows
on other chromosomes as well as query rows. From the `tusoe2g` folder:

```bash
python scripts/run_tusoe2g.py --chromosomes chr21 chr22 --seed 511 --out scores.tsv.gz
```

Omit `--chromosomes` to score every chromosome present. The existing
leave-one-chromosome-out method returns `snp`, `gene`, `pgBoost`, and
`pgBoost_percentile`. There is no demo or ablation mode.

## TusoSWING

Supply numeric training/query feature matrices with the same ordered columns,
and one class label per training row. Dense and SciPy sparse matrices are
accepted.

```python
from types import SimpleNamespace
from tusoswing import train_xgboost_model_tusoai

params = SimpleNamespace(n_estimators=232, max_depth=6,
                         learning_rate=0.9402316101150048,
                         random_state=42, n_jobs=1)
model = train_xgboost_model_tusoai(X_train, y_train, params)
probabilities = model.predict_proba(X_test)
labels = model.predict(X_test)
class_order = model.classes_
```

The example uses Class I settings. Class II uses
`n_estimators=341, max_depth=9, learning_rate=0.6534638199102993`;
Mixed uses `269, 9, 0.6082359422582875`, respectively.
The method applies its existing internal capacity adjustments and calibration;
the requested settings above are not the final estimator parameters.

## TusoVEP

The 19 bundled Parquet tables contain prepared prediction/target features,
not raw variants. List or run benchmarks from the `tusovep` folder:

```bash
python run_benchmark.py --list
TUSOVEP_OUT="$PWD/output" python run_benchmark.py clinvar_missense
```

Runs fit nested/cross-chromosome models and are not quick inference commands.
Set `TUSOVEP_OUT` **before importing or running** the model to place temporary
files and results outside the source tree; otherwise they go into `runs/`.
`TUSOVEP_DATA` overrides `data/features/`. Existing per-benchmark JSON results
are skipped, so use a new output directory for a fresh run.

## Single-cell and spatial methods

Each folder below contains `method.py` and `requirements.txt`. Change into the
selected folder, install its requirements, and import its entry point as shown.
Arrays are NumPy arrays or SciPy sparse matrices unless stated otherwise.
Keep paired cells aligned; keep feature order aligned unless names are used
explicitly. Examples use your own prepared input variables.

### bulk-rna-deconvolution

```python
from method import deconvolve
fractions, celltypes = deconvolve(bulk_counts, reference_counts, labels, gene_names)
```

`bulk_counts`: **genes × samples**; `reference_counts`: **genes × cells**;
`labels`: one type per reference cell; `gene_names`: reference gene order.
At least 100 shared genes are required. Use `bulk_gene_names=` if bulk gene
order differs. Returns **samples × cell types** fractions and the sorted types.

### rna-atac-integration

```python
from method import integrate
embedding = integrate(rna_counts, atac_counts, batch, seed=0)
```

Paired **cells × features** count matrices and one batch label per cell.
Returns a **cells × up-to-30** RNA-only embedding. This RNA-only output is
intentional. The existing Harmony helper retains its uncorrected input if
correction fails; the supplied dependency version takes that fallback.

### rna-protein-integration

```python
import torch
from method import embed
torch.set_num_threads(1)
embedding = embed(rna, adt, batch_key="batch", seed=0)
```

Paired RNA and ADT AnnData count objects with matching cell order and
`rna.obs["batch"]`. Returns **cells × 28** latent means. RNA must support
Seurat-v3 HVG fitting; tiny or degenerate inputs can fail. Training retains
the 160-epoch maximum and early stopping.

### rna-to-atac-prediction

```python
from method import predict_atac
predicted_atac = predict_atac(train_rna, train_atac, test_rna)
```

Training RNA/ATAC rows are paired. Training/test RNA columns have identical
gene order. Returns a nonnegative **test cells × peaks** matrix.

### rna-to-protein-prediction

```python
from method import fit_predict
predicted_protein = fit_predict(train, test)
```

RNA AnnData objects, with genes matched by `var_names`.
`train.obsm["protein_expression"]` contains **training cells × proteins**,
preferably a cell-indexed DataFrame. Returns a test-indexed protein DataFrame.

### spatial-clustering

```python
from method import fit_spatial_clusters
labels = fit_spatial_clusters(adata, k=3, seed=0)
```

AnnData count matrix with numeric `obsm["spatial"]` coordinates.
Returns one integer label per spot. Enough spots and genes are required for
the existing PCA/neighborhood settings; small-input behavior is unchanged.

### spatial-deconvolution

```python
from method import deconvolve_spots
fractions = deconvolve_spots(spots, reference_means, reference_variances, celltypes)
```

DataFrames: `spots` is **spots × genes**; both reference tables are
**genes × cell types**. Names align genes. Returns **spots × requested types**
fractions, preserving spot index and requested type order.

### spatial-transcript-prediction

```python
from method import predict_spatial_expression
predicted_expression = predict_spatial_expression(spatial_shared, reference_shared, reference_target)
```

Dense matrices: **spots × shared genes**, **reference cells × shared genes**,
and **reference cells × target genes**. Gene/cell orders must align.
Returns nonnegative **spots × target genes** expression. Optional name and
coordinate arguments do not realign inputs.

### spatially-variable-genes

```python
from method import score_spatial_variability
scores = score_spatial_variability(adata)
```

AnnData with `var["feature_id"]` and `obsm["spatial"]`. Expression priority:
`layers["counts"]`, `layers["raw_counts"]`, `layers["normalized"]`, then `.X`.
Count layers receive log1p transformation. Returns `feature_id` and
`pred_spatial_var_score`, preserving gene order.
