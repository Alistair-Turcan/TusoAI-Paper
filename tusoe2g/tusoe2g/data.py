from __future__ import annotations

import pathlib
from typing import List, Optional, Sequence

import pandas as pd

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"

KEY_COLS = ["snp", "gene"]
META_COLS = ["chr", "positive", "train_include"]
COORD_COLS = ["tss", "tes", "snp_position"]


def load_predictors() -> List[str]:


    path = DATA / "predictors_55.txt"
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def load_features(columns: Optional[Sequence[str]] = None) -> pd.DataFrame:


    path = DATA / "features.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} is not in this copy of the repository. "
            "Supply the external full features.parquet table."
        )
    return pd.read_parquet(path, columns=list(columns) if columns else None)
