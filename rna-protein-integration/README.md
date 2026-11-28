# TusoAI RNA + protein joint embedding

Builds one batch-corrected joint embedding from paired CITE-seq RNA and surface protein.

## Install

```bash
pip install numpy pandas scipy scanpy anndata torch
```

## Use

```python
from method import embed

emb = embed(
    adata_rna,          # AnnData, raw RNA counts in .X, batch column in .obs
    adata_adt,          # AnnData, ADT counts in .X, same cells in the same order
    batch_key="batch",
    seed=0,
)                       # ndarray: cells x latent dims
```

### Inputs

- `adata_rna` - AnnData with raw RNA counts in `.X` and a batch column in `.obs[batch_key]`.
- `adata_adt` - AnnData with ADT counts in `.X`, cells aligned to `adata_rna`.
- `batch_key` - name of the batch column in `adata_rna.obs`.
- `seed` - int, random seed.

### Returns

numpy array, cells x latent dimensions.
