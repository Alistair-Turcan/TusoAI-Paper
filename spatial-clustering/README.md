# TusoAI Spatial domain clustering

Partitions spots or cells of a spatial transcriptomics slide into k spatial domains.

## Install

```bash
pip install numpy pandas scipy scikit-learn anndata scanpy squidpy
```

## Use

```python
from method import fit_spatial_clusters

# adata: AnnData with raw counts in .X, gene symbols in .var_names,
#        and spot coordinates in .obsm["spatial"]
labels = fit_spatial_clusters(adata, k=7, seed=0)   # ndarray of length n_obs
```

### Inputs

- `adata` - AnnData. Raw counts in `.X`, gene symbols in `.var_names`, coordinates in `.obsm["spatial"]`.
- `k` - int, the number of spatial domains to return.
- `seed` - int, random seed.

### Returns

numpy array of length `n_obs` with one cluster label per spot. A resolution bisection targets exactly `k` clusters.
