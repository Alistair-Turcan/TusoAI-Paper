# TusoAI RNA to protein abundance prediction

Predicts surface-protein (ADT) abundance for cells that have RNA only, by fitting on cells with paired CITE-seq RNA + ADT.

## Install

```bash
pip install numpy pandas scipy scikit-learn anndata
```

## Use

```python
from method import fit_predict

# train_adata: AnnData with raw RNA counts in .X and paired raw ADT counts in
#              .obsm["protein_expression"] (DataFrame or array, cells x proteins)
# test_adata:  AnnData with raw RNA counts in .X, same .var_names as train_adata
pred = fit_predict(train_adata, test_adata)   # DataFrame: test cells x proteins
```

### Inputs

- `train_adata` - AnnData. Raw RNA counts in `.X`; paired raw ADT counts in `.obsm["protein_expression"]`.
- `test_adata` - AnnData. Raw RNA counts in `.X`, genes aligned to `train_adata.var_names`. Do **not** pass held-out ADT as a feature.

### Returns

pandas DataFrame, test cells x proteins, in raw ADT count space. Test-cell order and training-protein order are preserved.
