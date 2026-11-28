# TusoAI Spatial spot deconvolution

Estimates the cell-type composition of each spatial spot using a multinomial-Dirichlet EM model, in the style of Cell2location.

Final method produced by **TusoAI** with the **GPT-5.4 Nano** backbone on the
*Spatial deconvolution* benchmark task (run `TusoAI_v10`).

On the full benchmark it is **-2.8% vs Cell2location (ratio 0.972, 95% CI 0.931-1.012, i.e. -6.9% to +1.2%) - statistically indistinguishable from it**, and runs at **59.8x the speed of Cell2location**.

## Install

```bash
pip install numpy pandas
```

## Use

```python
from method import deconvolve_spots

W = deconvolve_spots(
    spot_counts,       # DataFrame: spots x genes, raw counts
    sc_means,          # DataFrame: genes x cell types, reference mean expression
    sc_celltype_var,   # DataFrame: genes x cell types, reference variance
    celltypes,         # list of cell-type names, the output column order
)                      # DataFrame: spots x cell types, proportions
```

### Inputs

- `spot_counts` - DataFrame, spots x genes, raw counts. Gene names are matched against `sc_means.index`.
- `sc_means` - DataFrame, genes x cell types, reference mean expression.
- `sc_celltype_var` - DataFrame, genes x cell types, reference variance.
- `celltypes` - list of cell-type names; sets the output column order.

### Returns

pandas DataFrame, spots x cell types, with the spot index preserved. Falls back to a uniform composition when no genes overlap.

## Notes

- This is the run plotted in the main figure. The archive also contains an earlier revision (v7); on the same benchmark it scores slightly higher but lands in the same category (both match the Cell2location baseline rather than beating it), so the figure was not repointed.

---

Method code is byte-identical to the frozen benchmark archive; only this README was
added. Dependency versions are not pinned - the list above is the set of imported
packages, not a tested lockfile. The entry point was executed on small synthetic
inputs during packaging to confirm it runs and returns the documented shape; that is
a smoke test, not a re-run of the benchmark.
