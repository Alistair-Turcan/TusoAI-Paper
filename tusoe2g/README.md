# TusoE2G

SNP-to-gene link prediction. TusoE2G is an LLM-engineered extension of
[pgBoost](https://github.com/bulik/pgboost): it keeps pgBoost's 32 published predictors, adds 23
engineered features, and replaces the single gradient-boosted model with a calibrated ensemble.

This repository contains the method, the data it consumes, and nothing else. Running
`scripts/run_tusoe2g.py` with no arguments reproduces the published per-link scores.

---

## Install

```bash
pip install -r requirements.txt
```

Five dependencies: numpy, pandas, pyarrow, scikit-learn, xgboost. No compilation, no R, no
reference genome. Developed on Python 3.11 with pandas 2.3, xgboost 3.2, scikit-learn 1.7.

## Quickstart

```bash
# ~25 s: chr18/chr21/chr22 from the demo slice
python scripts/run_tusoe2g.py --demo --out scores_demo.tsv.gz

# ~7 s: one held-out chromosome from the full table
python scripts/run_tusoe2g.py --chromosomes chr22 --out scores_chr22.tsv.gz

# ~160 s: the full published run, all 22 autosomes, 6,891,137 links
python scripts/run_tusoe2g.py --out scores_all.tsv.gz

# the 32-feature pgBoost baseline instead of TusoE2G
python scripts/run_tusoe2g.py --demo --predictors 32 --out baseline_demo.tsv.gz
```

Timings are from a 16-core machine. The method is cheap because the training mask is only
**49,820 links** (19.8 % positive) — leave-one-chromosome-out refits a 50k × 55 problem 22 times.
Peak memory for the full run is about 6 GB, almost all of it the feature table.

The demo slice is not a toy: it carries every link on chr18/chr21/chr22 **plus all 49,820 training
rows genome-wide**, so a demo fold trains on exactly the rows the published run used and reproduces
the published scores for those three chromosomes. Hold out only chr18, chr21 or chr22 from it —
other chromosomes are present as training rows only.

Output columns: `snp`, `gene`, `pgBoost` (the TusoE2G score, in [1e-6, 1-1e-6]), and
`pgBoost_percentile` (`dplyr::percent_rank` over the whole output, min-rank ties).

### As a library

```python
from tusoe2g import load_features, load_predictors, pgBoost_wrapper, auerc
import numpy as np

predictors = load_predictors("55")
df = load_features(demo=True)
scores = pgBoost_wrapper(df, np.array(["chr22"], dtype=object), seed=511,
                         LOO_colname="chr", predictors=predictors,
                         index_cols=["snp", "gene"])

# benchmark: merge scores onto an evaluation set, then
# auerc(eval_df, "pgBoost", min_recall=0.01, weight=True)
```

`pgBoost_method(X_train, y_train, X_pred, seed)` is the estimator itself if you want to drop it
into another harness.

## What is in the box

```
tusoe2g/
  README.md                     this file
  requirements.txt
  docs/FEATURES.md              all 55 features by group, plus three known defects
  MANIFEST.tsv                  path, bytes, md5 for every file
  tusoe2g/
    model.py                    the estimator (13 functions, lifted verbatim)
    loco.py                     leave-one-chromosome-out driver, percent_rank
    evaluate.py                 enrichment-recall curve and weighted AUERC
    data.py                     load_features(), load_predictors()
  scripts/run_tusoe2g.py        CLI
  data/
    features.parquet            6,891,137 x 63, zstd, float32 — the complete input
    features_demo.parquet       452,076 x 63 — the 405,951 links on chr18/chr21/chr22
                                plus all 49,820 training rows genome-wide
    predictors_55.txt           the TusoE2G predictor list, in model order
    predictors_32.txt           the published pgBoost predictor list
    evaluation_sets/            crispr (21,977), eqtl (34,259), gwas (1,043),
                                abc (53,701) — snp, gene, gold
    reference/
      tusoe2g_published_scores.tsv.gz   6,891,137 x (snp, gene, chr, tusoe2g)
```

`features.parquet` columns: `snp`, `gene`, `chr`, `positive`, `train_include`, `tss`, `tes`,
`snp_position`, then the 55 predictors. Missing values are **NaN**, not a `-1` sentinel; the model
maps non-finite values to 0 internally, so the float32 storage is numerically equivalent to the
float64 CSV it was built from.

## The method

55 predictors, trained leave-one-chromosome-out (train on `train_include == 1 AND chr != c`,
predict every link on chromosome `c`), repeated for all 22 autosomes.

Each fold:

0. **Prepare.** Labels binarised; matrix cast to float32; non-finite values set to 0.
1. **Infer column roles.** A binary grouping column and a distance column are picked from the
   matrix by heuristic. On this dataset they resolve to `closest_tss` and
   `re2g_epimap_tss_proximity`, stably across folds. No membership indicators are selected, so the
   optional interaction block never fires and the matrix stays at 55 columns.
2. **Class balance.** `scale_pos_weight = n_neg / n_pos` ≈ 4.0.
3. **XGBoost arm.** Three models, seeds 511/512/513; `max_depth 10, eta 0.05, gamma 10,
   min_child_weight 6, subsample 0.6, colsample_bytree 0.8, tree_method hist,
   objective binary:logistic, eval_metric auc`. Each uses a stratified 80/20 split and up to 3,000
   rounds with `early_stopping_rounds=50` to choose `best_iter`, then retrains on the full fold for
   exactly `best_iter` rounds. Combined by element-wise **median**.
4. **Logistic arm.** Four L2 logistic regressions. Candidates are ranked by variance then by
   |correlation|, excluding the grouping and distance columns, leaving 53; subset sizes
   {15, 19, 23, 27}, with 15 % of each subset randomly swapped from the candidate pool.
   Standardised on training statistics; `liblinear`, `C=1.0`, `class_weight="balanced"`. Averaged.
5. **Blend and calibrate.** `logit_mix = 0.7 · logit(median_XGB) + 0.3 · logit(mean_logistic)`,
   then Platt scaling `σ(a · logit + b)` fitted by Newton iteration. A global (a, b) is fitted, plus
   a per-stratum pair fitted on training rows **outside** that stratum (leave-one-stratum-out),
   falling back to global when a stratum has fewer than 5 rows on either side. Output clipped to
   [1e-6, 1 − 1e-6].

Seeds: `random.seed(42)`, `np.random.seed(42)`, `PYTHONHASHSEED=42`, model seed 511.

For contrast, the published pgBoost baseline (`--predictors 32`) is a single XGBoost model with the
same tree hyper-parameters, 1,000 fixed rounds, `scale_pos_weight=1`, NaN handled natively by
XGBoost, and no calibration or ensembling.

> **Note on the chromosome list.** The scripts originally used to generate these scores hardcode 11
> odd-numbered chromosomes. This repository takes the chromosome list from the data instead, which
> is what reproduces the published genome-wide scores.

## Reproduction evidence

A full 22-autosome rerun from this repository was compared against the delivered TusoE2G scores on
the 6,874,051 links whose (snp, gene) key is unique — 99.7521 % of the table:

| statistic | value |
|---|---|
| Pearson r | 1.0000000000 |
| Spearman r | 1.0000000000 |
| max abs. difference | 3.834e-07 |
| mean abs. difference | 8.915e-10 |
| fraction within 1e-6 | 1.00000000 |
| chromosomes within 1e-6 | 22 / 22 |

Worst per-chromosome deviations: chr2 3.834e-07, chr6 3.761e-07, chr18 3.693e-07, chr16 3.626e-07,
chr19 3.614e-07. The remaining 8,543 duplicated keys, compared as sorted score pairs, agree to
3.219e-07. The residual ~4e-07 is float32 / CSV-text round-trip precision, not a methodological
difference.

You can check a slice of this yourself in about 25 seconds. `--demo` writes the published scores
for chr18/chr21/chr22; merge them onto `data/reference/tusoe2g_published_scores.tsv.gz` by
(`snp`, `gene`) and the 404,599 unique-key links agree at Pearson and Spearman r = 1.0000000000,
max abs. difference 3.693e-07, 100 % within 1e-6 (chr18 3.693e-07, chr21 3.023e-07,
chr22 3.602e-07).

### Row counts

The feature table has **6,891,137** rows; the scoring table used in the downstream analyses has
**6,908,223**. Both contain the same 6,882,594 distinct (snp, gene) pairs. 6,874,051 of those are
unique; 8,543 appear **twice** in the feature table (genuinely different candidate rows that share
a key, carrying two distinct scores) and **four** times in the scoring table, because the
published-score merge joined on the key and squared them. 8,543 × 2 = 17,086 = the difference.
De-duplicating on (snp, gene) alone is therefore lossy; the reference file here is de-duplicated on
(snp, gene, score) and matches the feature table row for row.

## Limitations

**The 23 engineered features are shipped as memoised values.** The code that generated them from
the raw epigenomic corpus — GENCODE v49, Hi-C contact blocks, EpiMap, GraphReg-LR, phyloP, the P2
promoter class and ubiquitous-expression tables — was never delivered. This repository can
consume, ablate and retrain on those features, and it reproduces the published scores exactly, but
it **cannot rebuild the features from raw inputs**, and therefore cannot score a SNP-gene pair that
is not already in `features.parquet`.

**Three of the engineered features carry known defects** (details and evidence in
`docs/FEATURES.md`): `chip_snp_rpm` is bit-identical to `re2g_epimap_score_k562_tss_proximity`, so
the model really has 54 distinct columns; `is_intronic` is a TSS-overlap tier, not intron
membership; and several feature groups are near-collinear (|ρ| up to 0.99), which makes any
single-feature importance reading unreliable.

**Scope.** The multiome predictors are PBMC / SHARE-seq / NeurIPS / K562-specific and 0.4–33 %
complete; the engineered block is 94–100 % complete. This is a reproduction and reuse package for
this dataset, not a general-purpose library for new cohorts.

No license file is included — that choice is yours.
