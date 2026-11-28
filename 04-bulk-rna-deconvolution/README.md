# TusoAI Bulk RNA-seq cell-type deconvolution

Estimates cell-type proportions in bulk RNA-seq samples from an annotated single-cell reference.

Final method produced by **TusoAI** with the **GPT-5.4 Nano** backbone on the
*Bulk RNA deconvolution* benchmark task (run `tusoai_v2`).

On the full benchmark it is **+9.8% vs scaden (ratio 1.098, 95% CI 1.010-1.172, i.e. +1.0% to +17.2%) - improves on it**, and runs at **4.9x the speed of bisque**.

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
    mrna_content_prior=None,
    top_k_genes=2000,
)                         # fractions: bulk samples x cell types
```

### Inputs

- `bulk_counts` - array, **genes x bulk samples** (note the orientation).
- `sc_counts` - array, **genes x reference cells**.
- `sc_cell_types` - array of per-cell labels for the reference.
- `gene_names` / `bulk_gene_names` - row labels of the reference and bulk matrices.
- `mrna_content_prior` - optional per-cell-type scaling, aligned to sorted cell types.

### Returns

`(fractions, cell_types)`. `fractions` is bulk samples x predicted cell types; `cell_types` gives the column order, which you should preserve.

## Notes

- Call `deconvolve` directly. `build_signature` and `add_mrna_content_prior` are internal steps that `deconvolve` already invokes; calling them first changes the method.

---

Method code is byte-identical to the frozen benchmark archive; only this README was
added. Dependency versions are not pinned - the list above is the set of imported
packages, not a tested lockfile. The entry point was executed on small synthetic
inputs during packaging to confirm it runs and returns the documented shape; that is
a smoke test, not a re-run of the benchmark.
