# TusoE2G

TusoE2G scores candidate SNP–gene links from prepared genomic features
using a calibrated ensemble and leave-one-chromosome-out fitting.

## Install

```bash
python -m pip install -r requirements.txt
```

The full feature table is tracked with Git LFS. Run `git lfs pull` if your
checkout contains an LFS pointer in its place.

## Run

```bash
python scripts/run_tusoe2g.py --demo --out scores_demo.tsv.gz
python scripts/run_tusoe2g.py --chromosomes chr22 --out scores_chr22.tsv.gz
python scripts/run_tusoe2g.py --out scores_all.tsv.gz
```

The demo can score chr18, chr21, and chr22. Output contains `snp`, `gene`,
`pgBoost` (the link score), and `pgBoost_percentile` (the score percentile
within the output). See [feature definitions](docs/FEATURES.md) for the
input columns.

### Python

```python
import numpy as np
from tusoe2g import load_features, load_predictors, pgBoost_wrapper

features = load_features(demo=True)
scores = pgBoost_wrapper(
    features, np.array(["chr22"]), seed=511,
    LOO_colname="chr", predictors=load_predictors("55"),
    index_cols=["snp", "gene"],
)
```
