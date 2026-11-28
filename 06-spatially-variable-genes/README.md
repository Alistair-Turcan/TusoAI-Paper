# TusoAI Spatially variable gene detection

Ranks every gene on a spatial slide by how spatially structured its expression is.

Final method produced by **TusoAI** with the **GPT-5.4 Nano** backbone on the
*Spatially variable genes* benchmark task (run `openai`).

On the full benchmark it is **+4.7% vs SPARK-X (ratio 1.047, 95% CI 1.031-1.062, i.e. +3.1% to +6.2%) - improves on it**, and runs at **11.0x the speed of SPARK-X**.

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

## Notes

- Returns an all-zero score vector rather than failing when the slide has fewer than 3 spots or no `.obsm["spatial"]`.
- The archive also contains a second candidate (`method_rawbest.py`). The benchmark reads the `kendall_tau` column, which this file produces; the other file corresponds to an unused `kendall_tau_rawbest` column and is not shipped here.

---

Method code is byte-identical to the frozen benchmark archive; only this README was
added. Dependency versions are not pinned - the list above is the set of imported
packages, not a tested lockfile. The entry point was executed on small synthetic
inputs during packaging to confirm it runs and returns the documented shape; that is
a smoke test, not a re-run of the benchmark.
