# TusoAI RNA to ATAC accessibility prediction

Predicts per-cell chromatin accessibility across peaks from gene expression, trained on cells with paired RNA + ATAC.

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
