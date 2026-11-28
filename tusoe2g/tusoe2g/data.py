"""Loading helpers for the packaged feature table and predictor lists."""
from __future__ import annotations

import pathlib
from typing import List, Optional, Sequence

import pandas as pd

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"

KEY_COLS = ["snp", "gene"]
META_COLS = ["chr", "positive", "train_include"]
COORD_COLS = ["tss", "tes", "snp_position"]

#: Chromosomes the demo slice can be held out on. The slice carries every link on
#: these three chromosomes plus *all* 49,820 training rows genome-wide, so a demo
#: fold trains on exactly the rows the published run used and reproduces its scores.
DEMO_CHROMOSOMES = ["chr18", "chr21", "chr22"]


def load_predictors(which: str = "55") -> List[str]:
    """Predictor names in the order the model consumes them.

    which="55" -> 32 published pgBoost predictors + 23 engineered features (TusoE2G)
    which="32" -> the published pgBoost predictors only (the baseline)
    """
    path = DATA / f"predictors_{which}.txt"
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def load_features(demo: bool = False,
                  columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Load the feature table.

    demo=True loads the small slice instead of the full table: every link on
    DEMO_CHROMOSOMES plus all training rows genome-wide. Hold out only a demo
    chromosome from it -- other chromosomes are present as training rows only.
    Missing values are NaN; the model maps them to 0 internally.
    """
    path = DATA / ("features_demo.parquet" if demo else "features.parquet")
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} is not in this copy of the repository. "
            "The full table is ~370 MB; see the README."
        )
    return pd.read_parquet(path, columns=list(columns) if columns else None)
