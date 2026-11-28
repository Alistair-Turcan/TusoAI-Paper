# TusoMissense

Minimal release of the frozen TusoMissense **contextual feature-fusion method**
and its complete prepared feature inputs. No training step or model download
is needed to score the bundled data.

## Run

Tested with Python 3.11. Install the dependencies in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python score.py --dataset clinical --output clinical_scores.parquet
python score.py --dataset dms --output dms_scores.parquet
```

Run these commands from this folder. On Windows, activate with
`.venv\Scripts\activate`. Output may also be CSV: use an output ending in `.csv`.
Existing output files are not overwritten. Allow approximately 3 GB of free RAM
for the full DMS run; actual usage depends on the environment.

Each output contains variant identifiers and `tusomissense_score`.
Scores are not calibrated pathogenicity probabilities.
Release check: the CLI reproduced every frozen clinical and DMS score exactly
(maximum absolute error 0); this is a numerical reproduction check.

## Contents

- `tusomissense.py`: unchanged final NumPy scoring rule.
- `score.py`: data loader and command-line interface.
- `data/clinical.parquet`: all 20,727 clinical variants, 12 feature columns.
- `data/dms-*.parquet`: all 2,465,767 DMS variants across 217 assays, 10 feature columns.
- `data/manifest.json`: ordered file list, schemas, counts, and SHA-256 checksums.

The DMS files are storage shards, **not independent scoring batches**.
The loader checks their hashes and combines them in original order.
Only identifiers, mutation counts, and prepared features are included:
outcome labels and historical/comparator predictions are omitted.

## Features

Clinical keys: `gene, mutant1`. Each row is a single substitution.

| Column | Prepared signal |
|---|---|
| `b15` | ESM2-15B preference |
| `m3b` | ESM2-3B preference |
| `esmc` | ESMC-600M preference |
| `phylop` | Mean codon phyloP conservation |
| `spliced` | Exon-edge proximity |
| `mutctx` | Codon/mutation-context proxy |
| `e1v` | Five-model ESM1v mean preference |
| `prosst` | ProSST structure-conditioned preference |
| `contacts10` | Structural contact feature |
| `phylop_site` | Variant-nucleotide phyloP |
| `phylop_max3` | Maximum codon phyloP |
| `esmc6b` | ESMC-6B preference |

DMS keys: `DMS_id, mutant`. `nmut` is the number of substitutions.
Multi-mutant identifiers use colon-separated substitutions.

| Column | Prepared signal |
|---|---|
| `site2w` | Weighted MSA site log odds |
| `15b` | ESM2-15B preference |
| `saprot` | SaProt sequence/structure preference |
| `prosst` | ProSST structure-conditioned preference |
| `if1` | ESM-IF1 inverse-folding preference |
| `e1v` | Five-model ESM1v mean preference |
| `af_sasa` | Relative solvent-accessible area |
| `af_contacts` | Structural contact count |
| `helixdelta` | Mutant-minus-WT helix-propensity sum |
| `sheetdelta` | Mutant-minus-WT sheet-propensity sum |

## Use another prepared collection

```bash
python score.py --dataset clinical --input my_features.parquet --output my_scores.csv
```

Supply all columns for the selected schema, with the same feature definitions,
orientation, and upstream normalization as the frozen data. Extra columns are
ignored. Clinical features are already within-gene min-max normalized and
centered; do not normalize the bundled data again. DMS preference tracks use
their frozen within-assay scaling; structural site features and the two raw
propensity sums have distinct preparation rules.

The core API is:

```python
from tusomissense import score
scores = score(features, groups, mutation_counts)
```

`features` is a variants-by-features numeric matrix; `groups` is one natural
gene/protein/assay identifier per row; `mutation_counts` contains positive
integers. Nonfinite feature entries become zero in the frozen rule.
The method estimates local/global weights from the supplied collection.
**Score the entire reference collection before filtering variants or splits.**
Scoring arbitrary subsets independently can change results.

## Scope

These are the complete **prepared feature values**, not raw-sequence inference.
Upstream feature-generation pipelines, pretrained checkpoints, MSAs, structures,
and genome annotations are not included. Some historical upstream generation
details were not fully recovered, so this repository does not claim exact
regeneration of every feature from raw inputs. Source identities are recorded
in `data/manifest.json`. The bundled inputs originate from the project's
ClinVar-derived clinical collection and ProteinGym substitution collection.

The method was selected using the historical benchmarks; reproducing its
scores is not independent validation. No redistribution license is assigned by
this package; confirm applicable code/data rights before making a public release.
