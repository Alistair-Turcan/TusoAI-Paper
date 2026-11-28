"""Leave-one-chromosome-out driver.

`pgBoost_wrapper` is lifted verbatim. Unlike the delivered scripts, which hardcode a
list of 11 odd-numbered chromosomes, the chromosome list here comes from the data, so
all 22 autosomes are used -- which is what reproduces the published scores.
"""
from typing import List

import numpy as np
import pandas as pd

from .model import pgBoost_method


def pgBoost_wrapper(
    all_data: pd.DataFrame,
    chromosomes: np.ndarray,
    seed: int,
    LOO_colname: str,
    predictors: List[str],
    index_cols: List[str],
) -> pd.DataFrame:
    predictions_dfs = []

    for chrom in chromosomes:
        train_mask = (all_data["train_include"] == 1) & (all_data[LOO_colname] != chrom)
        X_train = all_data.loc[train_mask, predictors].values
        y_train = all_data.loc[train_mask, "positive"].values

        pred_mask = all_data[LOO_colname] == chrom
        X_pred = all_data.loc[pred_mask, predictors].values

        pred_prob = pgBoost_method(X_train=X_train, y_train=y_train, X_pred=X_pred, seed=seed)

        chrom_df = all_data.loc[pred_mask, index_cols].copy()
        chrom_df["pgBoost"] = pred_prob
        predictions_dfs.append(chrom_df)

    predictions = pd.concat(predictions_dfs, ignore_index=True)
    return predictions


def percent_rank(series: pd.Series) -> pd.Series:
    """Replicates dplyr::percent_rank (0–1 inclusive; ties use min rank)."""
    n = len(series)
    if n <= 1:
        return pd.Series([0.0] * n, index=series.index)
    ranks = series.rank(method="min")
    return (ranks - 1) / (n - 1)
