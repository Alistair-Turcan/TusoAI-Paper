# TusoAI Spatial spot deconvolution (v7)

Estimates the cell-type composition of each spatial spot using a multinomial-Dirichlet EM model.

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
