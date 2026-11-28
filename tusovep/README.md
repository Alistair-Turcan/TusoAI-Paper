# TusoVEP

TusoVEP combines AlphaGenome variant scores with variant annotations and
neighbourhood, gene, and tissue summaries. It fits supervised models and
writes out-of-fold variant scores using chromosome-grouped splits.

## Install

From this directory, using Python 3.11 or later:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python examples/run_benchmark.py --list
python examples/run_benchmark.py caqtl_smc_variant_coefficient_human
```

Run all bundled datasets with `python src/tusovep.py`. Input Parquet files
in `data/features/` contain coordinates, alleles, AlphaGenome predictions,
targets, and annotations. Outputs are written to `runs/run/` by default.
Set `TUSOVEP_DATA` to use another directory with the same input schema
or `TUSOVEP_OUT` to set the output directory.
