# TusoAI RNA to protein abundance prediction

Predicts surface-protein (ADT) abundance for cells that have RNA only, by fitting on cells with paired CITE-seq RNA + ADT.

Final method produced by **TusoAI** with the **GPT-5.4 Nano** backbone on the
*RNA→Protein prediction* benchmark task (run `TusoAI-v2`).

On the full benchmark it is **+33.7% vs totalVI (ratio 1.337, 95% CI 1.157-1.558, i.e. +15.7% to +55.8%) - improves on it**, and runs at **42.3x the speed of totalVI (GPU)**.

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

---

Method code is byte-identical to the frozen benchmark archive; only this README was
added. Dependency versions are not pinned - the list above is the set of imported
packages, not a tested lockfile. The entry point was executed on small synthetic
inputs during packaging to confirm it runs and returns the documented shape; that is
a smoke test, not a re-run of the benchmark.
