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

SEED = 42
MODEL_SEED = 511
INDEX_COLS = ["snp", "gene"]
LOO_COLNAME = "chr"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chromosomes", nargs="*", default=None,
                    help="held-out chromosomes (default: every chromosome in the table)")
    ap.add_argument("--out", default="scores.tsv.gz", help="output path")
    ap.add_argument("--seed", type=int, default=MODEL_SEED, help="model seed")
    args = ap.parse_args()


    random.seed(SEED)
    np.random.seed(SEED)
    os.environ["PYTHONHASHSEED"] = str(SEED)

    predictors = load_predictors()
    cols = INDEX_COLS + ["chr", "positive", "train_include"] + predictors
    all_data = load_features(columns=cols)
    print(f"loaded {len(all_data):,} links x {len(predictors)} predictors", flush=True)

    if args.chromosomes:
        chroms = args.chromosomes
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
