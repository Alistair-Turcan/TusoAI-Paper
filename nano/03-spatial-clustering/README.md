# TusoAI Spatial domain clustering

Partitions spots or cells of a spatial transcriptomics slide into k spatial domains.

Final method produced by **TusoAI** with the **GPT-5.4 Nano** backbone on the
*Spatial clustering* benchmark task (run `tusoai_v5_gpt`).

On the full benchmark it is **+5.8% vs SCAN-IT (ratio 1.058, 95% CI 1.031-1.084, i.e. +3.1% to +8.4%) - improves on it**, and runs at **31.7x the speed of SCAN-IT**.

## Install

```bash
pip install numpy pandas scipy scikit-learn anndata scanpy squidpy
```

## Use

```python
from method import fit_spatial_clusters

# adata: AnnData with raw counts in .X, gene symbols in .var_names,
#        and spot coordinates in .obsm["spatial"]
labels = fit_spatial_clusters(adata, k=7, seed=0)   # ndarray of length n_obs
```

### Inputs

- `adata` - AnnData. Raw counts in `.X`, gene symbols in `.var_names`, coordinates in `.obsm["spatial"]`.
- `k` - int, the number of spatial domains to return.
- `seed` - int, random seed.

### Returns

numpy array of length `n_obs` with one cluster label per spot. A resolution bisection targets exactly `k` clusters.

## Notes

- Species (human vs mouse) is inferred from the casing of `.var_names`.
- Three optional external-prior hooks are present (CellMarker2 markers, a BioGRID PPI prior at `data/biogrid/processed`, and a Human Protein Atlas brain-region prior at an absolute path from the original environment). Each returns the features unchanged when its resource files are absent, so the method runs correctly in a fresh clone with the priors inactive. The code is shipped unmodified.

---

Method code is byte-identical to the frozen benchmark archive; only this README was
added. Dependency versions are not pinned - the list above is the set of imported
packages, not a tested lockfile. The entry point was executed on small synthetic
inputs during packaging to confirm it runs and returns the documented shape; that is
a smoke test, not a re-run of the benchmark.
