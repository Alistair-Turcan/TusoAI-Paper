# TusoAI Spatially variable gene detection

Ranks every gene on a spatial slide by how spatially structured its expression is.

## Install

```bash
pip install numpy pandas scipy anndata
```

## Use

```python
from method import score_spatial_variability

# adata: AnnData with coordinates in .obsm["spatial"], gene IDs in .var["feature_id"],
#        and counts in .layers["counts"] (or "raw_counts" / "normalized", else .X)
scores = score_spatial_variability(adata)
# DataFrame with columns ["feature_id", "pred_spatial_var_score"], higher = more spatially variable
```

### Inputs

- `adata` - AnnData. Requires `.obsm["spatial"]` and `.var["feature_id"]`.
- Expression is taken from `.layers["counts"]`, else `.layers["raw_counts"]`, else `.layers["normalized"]`, else `.X`.

### Returns

pandas DataFrame with `feature_id` and `pred_spatial_var_score`, one row per gene, in `.var` order. Higher score = more spatially variable. Scores are a ranking, not p-values.
