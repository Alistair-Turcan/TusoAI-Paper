# TusoAI RNA + ATAC joint embedding

Builds one batch-corrected joint embedding from paired single-cell RNA and ATAC.

## Install

```bash
pip install numpy scipy scikit-learn harmonypy
```

## Use

```python
from method import integrate

emb = integrate(
    rna,     # scipy sparse (cells x genes)
    atac,    # scipy sparse (cells x peaks), same cells in the same order
    batch,   # array of per-cell batch labels
    seed=0,
)            # ndarray: cells x latent dims
```

### Inputs

- `rna` - scipy sparse matrix, cells x genes, raw counts.
- `atac` - scipy sparse matrix, cells x peaks, same cell order as `rna`.
- `batch` - array of per-cell batch labels. Batch correction is skipped when there is only one batch.
- `seed` - int, random seed.

### Returns

numpy array, cells x latent dimensions (up to 30, set from the data).
