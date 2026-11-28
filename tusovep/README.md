# TusoVEP

A post-hoc model that re-scores AlphaGenome variant-effect predictions. It takes
AlphaGenome's score for a variant and combines it with 45 other features --
conservation, allele frequency, the scores of neighbouring variants, pooled
statistics by tissue and by gene -- then fits a small supervised model per
benchmark under five-fold cross-validation by chromosome.

On the 19 benchmarks packaged here it improves the headline metric on
**15 and makes it worse on 4**, for a mean AlphaGenome Skill Score of
**0.19603** (median 0.11302). AGSS is the fraction of the
remaining headroom closed: `(ours - AlphaGenome) / (1 - AlphaGenome)`.

## Install

```bash
pip install -r requirements.txt
```

Python 3.11+. Six packages, all standard. No AlphaGenome installation is needed:
its scores are already in the packaged data.

## Run

```bash
python examples/run_benchmark.py --list                              # the 19 benchmarks
python examples/run_benchmark.py caqtl_smc_variant_coefficient_human # run one
```

The example prints the recorded numbers, runs the method, and tells you whether
your run reproduced them. Results land in `runs/run/`.

All 19:

```bash
cd src && python tusovep.py
```

Expect hours. Six benchmarks take the `pearson` route, a nested search over
roughly 3,000 configurations per fold per seed.

## Layout

```
src/
  tusovep.py    entry point: routing, model selection, scoring
  features.py   the feature bank and the gradient-boosting route
  evaluator.py  the 19 benchmarks and their metrics
  paths.py      all paths, overridable by environment variable
data/features/  19 parquets, 78 MB, one per benchmark
reference/      recorded per-benchmark results, and AlphaGenome's own metrics
examples/       run one benchmark and check it
```

Each parquet is self-contained: the AlphaGenome score (`prediction`), the label
(`target`), the chromosome used for the fold split, and the stored features.
Features that depend on other variants -- neighbourhood and pooled statistics --
are built in memory at fit time, so they are not columns in the file.

## How it works

For each benchmark, all chromosomes are partitioned into five folds. A model is
fitted on four and predicts the fifth, so no variant is ever scored by a model
that saw its chromosome. Three bagging seeds are averaged. Two routes:

- **gbm**, on 13 benchmarks: a residual gradient-boosting model on the full
  feature bank, with the blend weight chosen by inner cross-validation inside
  each outer fold's training chromosomes. Four benchmarks where boosting
  underperforms use ExtraTrees instead.
- **pearson**, on the 6 benchmarks scored by correlation: a nested search over
  heads -- identity, isotonic, ridge, LightGBM, and their pairwise blends --
  run entirely inside an inner five-fold chromosome-grouped CV over each outer
  fold's training chromosomes. The winner is refit there and applied to the
  held-out chromosomes, so no held-out row influences the choice.

The prediction is returned as the model produces it. It is never compared
against AlphaGenome's own score to pick the better of the two, which is why
four benchmarks come out worse.

## The features

46 features in 10 blocks, of which 42 reach a learner.

| block | n | what it is |
|---|---|---|
| AlphaGenome score | 1 | the prediction being re-scored |
| Neighbourhood | 15 | scores of other variants within a window, 100-800 bp by benchmark |
| Tissue pooling | 7 | per-variant statistics across tissues |
| Gene pooling | 5 | per-gene statistics, on the 6 benchmarks carrying a gene ID |
| Conservation | 4 | phyloP and phastCons, with coverage fractions |
| Variant descriptors | 4 | reference and alternate length, SNV and indel flags |
| Allele frequency | 3 | gnomAD v4.1 maximum MAF, log MAF, rare flag |
| Splicing sub-scores | 3 | AlphaGenome splice site, usage and junction heads |
| Magnitude transforms | 3 | absolute value, sign and square of the score |
| Polyadenylation | 1 | AlphaGenome paQTL head |

Four neighbourhood features are computed but never used by any fitted model.

## Results

Best five:

| benchmark | metric | n | AlphaGenome | TusoVEP | AGSS |
|---|---|---|---|---|---|
| ClinVar splice site region | auprc | 17,955 | 0.5699 | 0.8437 | +0.6366 |
| eQTL (supervised) | auroc | 43,896 | 0.7133 | 0.8808 | +0.5844 |
| caQTL (European, direction) | pearson | 2,618 | 0.5914 | 0.8109 | +0.5371 |
| caQTL (African, direction) | pearson | 2,219 | 0.7367 | 0.8389 | +0.3883 |
| dsQTL (Yoruba, direction) | pearson_abs | 165 | 0.8323 | 0.8921 | +0.3570 |

The four where it loses:

| benchmark | metric | n | AlphaGenome | TusoVEP | AGSS |
|---|---|---|---|---|---|
| eQTL (direction) | auroc | 35,350 | 0.8101 | 0.8049 | -0.0274 |
| eQTL (zero-shot) | spearman | 17,675 | 0.5006 | 0.4916 | -0.0179 |
| MFASS | auprc | 27,504 | 0.5124 | 0.5113 | -0.0023 |
| bQTL (SPI1, causality) | auprc | 19,131 | 0.4948 | 0.4948 | -0.0000 |

Full table with confidence intervals in `reference/expected_results.csv`.

## Limitations

1. **The numbers are upper bounds.** The architecture was chosen by a search of
   several hundred candidates scored on these same 19 benchmarks. There is no
   held-out benchmark set, so the reported improvement includes an unknown
   amount of selection on the evaluation.
2. **Feature construction is transductive.** Neighbourhood and pooled features
   are computed over all rows, including held-out ones. An audit found no label
   leakage -- corrupting the labels of held-out rows changed the output by
   exactly zero across 30 runs -- but information still crosses the fold
   boundary, and a deployment scoring one variant at a time would not have it.
3. **Per-fold model selection is unstable.** On the smallest benchmarks the
   nested search picks a different recipe in nearly every fold: six distinct
   recipes across five folds on dsQTL (Yoruba), five on caQTL (SMC).
4. **Four benchmarks get worse**, two of them substantially: eQTL direction and
   eQTL effect size.
5. **Small benchmarks dominate the variance.** Three have fewer than 300
   labelled variants, and their intervals are correspondingly wide.

## Scope

This repository reproduces TusoVEP on the 19 packaged benchmarks. It does not
score arbitrary new variants: that needs a running AlphaGenome installation and
the upstream pipeline that produced these parquets, neither of which is included.

No license has been chosen for this work.
