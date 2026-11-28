"""Enrichment-recall curve and the weighted AUERC statistic, lifted verbatim.

AUERC = mean enrichment over recall [min_recall, max_recall], weighted by (1 - recall)
when `weight=True`. A link counts as "linked" when it has a score that is not the -1
missing sentinel.
"""
import numpy as np
import pandas as pd


def enrichment_recall(
    df: pd.DataFrame,
    column: str,
    min_recall: float = 0.0,
    max_recall: float = 1.0,
    extrapolate: bool = False,
) -> pd.DataFrame:
    tmp = df[[column, "gold"]].copy()

    # NEW: treat "linked" as "has a score" (not "score > 0")
    # In your pipeline, missing predictions are encoded as -1.
    tmp["_scored"] = tmp[column].notna() & (tmp[column] != -1)

    # NEW: ensure missing/sentinel rows never interleave with real scores (even if scores are negative)
    tmp = tmp.sort_values(by=["_scored", column], ascending=[False, False]).reset_index(drop=True)

    # NEW: linked = scored indicator (robust to score sign/scale)
    tmp["linked"] = tmp["_scored"].astype(int)

    tmp["linked_cum"] = tmp["linked"].cumsum()
    tmp["gold_cum"] = tmp["gold"].cumsum()
    tmp["recall"] = tmp["gold_cum"] / tmp["gold_cum"].max()
    enrich_denom = tmp["gold_cum"].max() / len(tmp)
    tmp["enrichment"] = (tmp["gold_cum"] / tmp["linked_cum"]) / enrich_denom

    # NEW: unscored = sentinel/missing rows
    unscored = tmp[~tmp["_scored"]].reset_index(drop=True)

    # NEW: keep curve points only for scored rows (no >0 thresholding)
    tmp = tmp[tmp["_scored"]][["recall", "enrichment"]]

    if extrapolate and len(unscored) > 0 and unscored["gold"].sum() > 0:
        last_point = tmp.iloc[-1]
        last_recall, last_enrichment = float(last_point["recall"]), float(last_point["enrichment"])
        num_new_points = int(unscored["gold"].sum())
        recall_increment = (1 - last_recall) / num_new_points
        enrichment_increment = (last_enrichment - 1) / num_new_points

        new_recall = [last_recall + recall_increment * (i + 1) for i in range(num_new_points)]
        new_enrichment = [last_enrichment - enrichment_increment * i for i in range(num_new_points)]
        extrapolated_er = pd.DataFrame({"recall": new_recall, "enrichment": new_enrichment})
        tmp = pd.concat([tmp, extrapolated_er], ignore_index=True)

    tmp = tmp[(tmp["recall"] <= max_recall) & (tmp["recall"] >= min_recall)]
    return tmp[["recall", "enrichment"]].drop_duplicates(subset="recall", keep="first")


def auerc(df, column, min_recall=0.01, max_recall=1.0, extrapolate=False, weight=False):
    er = enrichment_recall(df, column, min_recall, max_recall, extrapolate=extrapolate)
    if weight:
        return np.average(er["enrichment"], weights=1 - er["recall"])
    else:
        return np.average(er["enrichment"])
