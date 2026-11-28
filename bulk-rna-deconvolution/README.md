# TusoAI Bulk RNA-seq cell-type deconvolution

Estimates cell-type proportions in bulk RNA-seq samples from an annotated single-cell reference.

## Install

```bash
pip install numpy scipy
```

## Use

```python
from method import deconvolve

fractions, cell_types = deconvolve(
    bulk_counts,          # (genes x bulk samples)
    sc_counts,            # (genes x reference cells)
    sc_cell_types,        # length = reference cells, the cell-type label of each cell
    gene_names,           # length = rows of sc_counts
    bulk_gene_names=None, # length = rows of bulk_counts; defaults to gene_names
    top_k_genes=2000,
)                         # fractions: bulk samples x cell types
```

### Inputs

- `bulk_counts` - array, **genes x bulk samples** (note the orientation).
- `sc_counts` - array, **genes x reference cells**.
- `sc_cell_types` - array of per-cell labels for the reference.
- `gene_names` / `bulk_gene_names` - row labels of the reference and bulk matrices.

### Returns

`(fractions, cell_types)`. `fractions` is bulk samples x predicted cell types; `cell_types` gives the column order, which you should preserve.
