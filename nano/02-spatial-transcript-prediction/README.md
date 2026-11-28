# TusoAI Spatial transcript prediction (unmeasured gene imputation)

Imputes expression of genes that were not measured in a spatial assay, by transferring from a dissociated scRNA-seq reference through the shared genes.

Final method produced by **TusoAI** with the **GPT-5.4 Nano** backbone on the
*Spatial transcript prediction* benchmark task (run `tusoai_gpt`).

On the full benchmark it is **+9.0% vs Tangram (ratio 1.090, 95% CI 1.036-1.158, i.e. +3.6% to +15.8%) - improves on it**, and runs at **26.5x the speed of Tangram (GPU)**.

## Install

```bash
pip install numpy scikit-learn
```

## Use

```python
from best_method_pkg import predict_spatial_expression

pred = predict_spatial_expression(
    spatial_shared,              # (spots x shared genes)  measured spatial counts
    scrna_shared,                # (cells x shared genes)  reference counts, same gene order
    scrna_targets,               # (cells x target genes)  reference counts for genes to impute
    shared_gene_names=shared,    # optional, len == shared genes
    target_gene_names=targets,   # optional, len == target genes
    spatial_coords=coords,       # optional, (spots x 2)
)                                # ndarray: spots x target genes
```

### Inputs

- `spatial_shared` - array (spots x shared genes), raw spatial counts.
- `scrna_shared` - array (reference cells x shared genes), same column order as `spatial_shared`.
- `scrna_targets` - array (reference cells x target genes), the genes to impute.
- `shared_gene_names`, `target_gene_names`, `spatial_coords` - optional; the method degrades safely without them.

### Returns

numpy array, spots x target genes, non-negative, in the spatial count scale.

## Notes

- Two variants are shipped. `best_method_pkg` is the highest-scoring candidate; `selected_method_pkg` is the complexity-selected candidate. They expose the same function name, so swap the import to switch. The benchmark result is recorded under a single label (`TusoAI_R3`) that the archive does not map to a file, so which of the two produced the plotted number cannot be determined from the archive.
- The archive also contains flat single-file exports (`best_score.py`, `selected.py`). They are excerpts that call two private helpers which are not defined in them, so they raise `NameError` if run; the packages here are the runnable form and are function-for-function identical to those exports.

---

Method code is byte-identical to the frozen benchmark archive; only this README was
added. Dependency versions are not pinned - the list above is the set of imported
packages, not a tested lockfile. The entry point was executed on small synthetic
inputs during packaging to confirm it runs and returns the documented shape; that is
a smoke test, not a re-run of the benchmark.
