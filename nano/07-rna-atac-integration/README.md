# TusoAI RNA + ATAC joint embedding

Builds one batch-corrected joint embedding from paired single-cell RNA and ATAC.

Final method produced by **TusoAI** with the **GPT-5.4 Nano** backbone on the
*RNA+ATAC integration* benchmark task (run `tusoai`).

On the full benchmark it is **+4.5% vs Multigrate (ratio 1.045, 95% CI 0.993-1.070, i.e. -0.7% to +7.0%) - statistically indistinguishable from it**, and runs at **7.7x the speed of UINMF**.

## Install

```bash
pip install numpy scipy scikit-learn harmonypy
```

## Use

```python
from method import integrate

emb = integrate(
    rna,     # scipy sparse (cells x genes)
    atac,    # scipy sparse (cells x peaks), same cells in the same order
    batch,   # array of per-cell batch labels
    seed=0,
)            # ndarray: cells x latent dims
```

### Inputs

- `rna` - scipy sparse matrix, cells x genes, raw counts.
- `atac` - scipy sparse matrix, cells x peaks, same cell order as `rna`.
- `batch` - array of per-cell batch labels. Batch correction is skipped when there is only one batch.
- `seed` - int, random seed.

### Returns

numpy array, cells x latent dimensions (up to 30, set from the data).

---

Method code is byte-identical to the frozen benchmark archive; only this README was
added. Dependency versions are not pinned - the list above is the set of imported
packages, not a tested lockfile. The entry point was executed on small synthetic
inputs during packaging to confirm it runs and returns the documented shape; that is
a smoke test, not a re-run of the benchmark.
