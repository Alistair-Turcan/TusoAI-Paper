# TusoAI RNA + protein joint embedding

Builds one batch-corrected joint embedding from paired CITE-seq RNA and surface protein.

Final method produced by **TusoAI** with the **GPT-5.4 Nano** backbone on the
*RNA+Protein integration* benchmark task (run `tusoai_v4`).

On the full benchmark it is **-0.4% vs Multigrate (ratio 0.996, 95% CI 0.966-1.019, i.e. -3.4% to +1.9%) - statistically indistinguishable from it**, and runs at **10.3x the speed of Multigrate**.

## Install

```bash
pip install numpy pandas scipy scanpy anndata torch
```

## Use

```python
from method import embed

emb = embed(
    adata_rna,          # AnnData, raw RNA counts in .X, batch column in .obs
    adata_adt,          # AnnData, ADT counts in .X, same cells in the same order
    batch_key="batch",
    seed=0,
)                       # ndarray: cells x latent dims
```

### Inputs

- `adata_rna` - AnnData with raw RNA counts in `.X` and a batch column in `.obs[batch_key]`.
- `adata_adt` - AnnData with ADT counts in `.X`, cells aligned to `adata_rna`.
- `batch_key` - name of the batch column in `adata_rna.obs`.
- `seed` - int, random seed.

### Returns

numpy array, cells x latent dimensions.

## Notes

- Uses PyTorch and runs on CUDA when available, otherwise CPU. The benchmark numbers were produced on GPU.

---

Method code is byte-identical to the frozen benchmark archive; only this README was
added. Dependency versions are not pinned - the list above is the set of imported
packages, not a tested lockfile. The entry point was executed on small synthetic
inputs during packaging to confirm it runs and returns the documented shape; that is
a smoke test, not a re-run of the benchmark.
