# TusoAI Spatial transcript prediction (unmeasured gene imputation)

Imputes expression of genes that were not measured in a spatial assay, by transferring from a dissociated scRNA-seq reference through the shared genes.

## Install

```bash
pip install numpy scikit-learn
```

## Use

```python
from selected_method_pkg import predict_spatial_expression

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

### Returns

numpy array, spots x target genes, non-negative, in the spatial count scale.
