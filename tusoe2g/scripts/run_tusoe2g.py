#!/usr/bin/env python
"""Run TusoE2G leave-one-chromosome-out and write per-link scores.

Examples
    # fast first run: chr18/chr21/chr22 from the demo slice, which carries all
    # training rows and so reproduces the published scores for those chromosomes
    python scripts/run_tusoe2g.py --demo --out scores_demo.tsv.gz

    # one held-out chromosome from the full table
    python scripts/run_tusoe2g.py --chromosomes chr22 --out scores_chr22.tsv.gz

    # the full published run: all 22 autosomes
    python scripts/run_tusoe2g.py --out scores_all.tsv.gz

    # the 32-feature pgBoost baseline instead of TusoE2G
    python scripts/run_tusoe2g.py --demo --predictors 32 --out baseline_demo.tsv.gz
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from tusoe2g import load_features, load_predictors, percent_rank, pgBoost_wrapper
from tusoe2g.data import DEMO_CHROMOSOMES

SEED = 42
MODEL_SEED = 511
INDEX_COLS = ["snp", "gene"]
LOO_COLNAME = "chr"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true",
                    help="use the small three-chromosome slice")
    ap.add_argument("--chromosomes", nargs="*", default=None,
                    help="held-out chromosomes (default: every chromosome in the table)")
    ap.add_argument("--predictors", default="55", choices=["55", "32"],
                    help="55 = TusoE2G (default), 32 = published pgBoost baseline")
    ap.add_argument("--out", default="scores.tsv.gz", help="output path")
    ap.add_argument("--seed", type=int, default=MODEL_SEED, help="model seed")
    args = ap.parse_args()

    # global seeds, as in the published run
    random.seed(SEED)
    np.random.seed(SEED)
    os.environ["PYTHONHASHSEED"] = str(SEED)

    predictors = load_predictors(args.predictors)
    cols = INDEX_COLS + ["chr", "positive", "train_include"] + predictors
    all_data = load_features(demo=args.demo, columns=cols)
    print(f"loaded {len(all_data):,} links x {len(predictors)} predictors", flush=True)

    if args.chromosomes:
        chroms = args.chromosomes
    elif args.demo:
        # the demo slice only carries complete link sets for these chromosomes
        chroms = list(DEMO_CHROMOSOMES)
    else:
        chroms = list(pd.unique(all_data[LOO_COLNAME]))
    print(f"leave-one-chromosome-out over {len(chroms)} chromosome(s): "
          f"{', '.join(map(str, chroms))}", flush=True)

    t0 = time.time()
    predictions = pgBoost_wrapper(
        all_data=all_data,
        chromosomes=np.array(chroms, dtype=object),
        seed=args.seed,
        LOO_colname=LOO_COLNAME,
        predictors=predictors,
        index_cols=INDEX_COLS,
    )
    print(f"scored {len(predictions):,} links in {time.time()-t0:.1f}s", flush=True)

    predictions["pgBoost_percentile"] = percent_rank(predictions["pgBoost"])
    predictions.to_csv(args.out, sep="\t", index=False,
                       compression="gzip" if args.out.endswith(".gz") else None)
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
