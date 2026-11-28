# TusoAI RNA to ATAC accessibility prediction

Predicts per-cell chromatin accessibility across peaks from gene expression, trained on cells with paired RNA + ATAC.

Final method produced by **TusoAI** with the **GPT-5.4 Nano** backbone on the
*RNA→ATAC prediction* benchmark task (run `tusoai_original`).

On the full benchmark it is **+4.6% vs LS_Lab (ratio 1.046, 95% CI 0.944-1.125, i.e. -5.6% to +12.5%) - statistically indistinguishable from it**, and runs at **0.59x (i.e. 1.7x slower) the speed of LS_Lab**.

## Install

```bash
pip install numpy scipy scikit-learn
```

## Use

```python
from method import predict_atac

pred = predict_atac(
    train_rna,    # (train cells x genes), sparse or dense
    train_atac,   # (train cells x peaks), sparse or dense
    test_rna,     # (test cells x genes), same gene order as train_rna
)                 # ndarray: test cells x peaks
```

### Inputs

- `train_rna` - (train cells x genes) counts; scipy sparse or dense.
- `train_atac` - (train cells x peaks) counts for the same cells.
- `test_rna` - (test cells x genes) counts, gene order matching `train_rna`.

### Returns

numpy array, test cells x peaks.

## Notes

- This is the one task in the benchmark where the method is **slower** than the best published baseline (0.59x, i.e. about 1.7x the runtime) while matching it on accuracy.

---

Method code is byte-identical to the frozen benchmark archive; only this README was
added. Dependency versions are not pinned - the list above is the set of imported
packages, not a tested lockfile. The entry point was executed on small synthetic
inputs during packaging to confirm it runs and returns the documented shape; that is
a smoke test, not a re-run of the benchmark.
