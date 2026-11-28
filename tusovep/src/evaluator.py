"""Dataset registry and scoring metrics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

# ------------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------------
def _calculate_tissue_weighted_metric(
    predictions_df: pd.DataFrame,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    prediction_col: str = "prediction",
    target_col: str = "target",
    tissue_col: str = "tissue",
) -> float:
    if predictions_df is None or predictions_df.empty:
        return float("nan")
    required_cols = [prediction_col, target_col, tissue_col]
    if not all(col in predictions_df.columns for col in required_cols):
        raise ValueError(f"DataFrame must contain columns: {required_cols}")
    tissue_results = []
    for tissue_name, group_df in predictions_df.groupby(tissue_col):
        clean = group_df.dropna(subset=[target_col, prediction_col])
        n = len(clean)
        if n < 2:
            continue
        try:
            v = metric_fn(clean[target_col], clean[prediction_col])
        except ValueError:
            continue
        if not np.isfinite(v):
            continue
        tissue_results.append({"tissue": tissue_name, "metric_value": v, "count": n})
    if not tissue_results:
        return float("nan")
    df = pd.DataFrame(tissue_results)
    total = df["count"].sum()
    if total == 0:
        return float("nan")
    return float((df["metric_value"] * df["count"]).sum() / total)


def _paqtl_auprc(df: pd.DataFrame) -> float:
    seed = 0
    pos = df[df["target"] == 1]
    neg = df[df["target"] == 0]
    matched = pd.merge(pos, neg, on="PI", how="inner", suffixes=("_pos", "_neg"))
    if matched.empty:
        return float("nan")
    sampled = matched.groupby("PI").sample(n=1, random_state=seed)
    df_s = pd.concat(
        [
            sampled[["prediction_pos", "target_pos"]].rename(
                columns={"prediction_pos": "prediction", "target_pos": "target"}
            ),
            sampled[["prediction_neg", "target_neg"]].rename(
                columns={"prediction_neg": "prediction", "target_neg": "target"}
            ),
        ]
    )
    return float(average_precision_score(df_s["target"], df_s["prediction"]))


_auroc = lambda y, p: float(roc_auc_score(y, p))
_auprc = lambda y, p: float(average_precision_score(y, p))
_pearson = lambda y, p: float(pearsonr(y, p).statistic)
_spearman = lambda y, p: float(spearmanr(y, p)[0])


def _simple_auprc(df):
    return float(average_precision_score(df["target"], df["prediction"]))


def _simple_pearson(df):
    return float(pearsonr(df["target"], df["prediction"]).statistic)


def _abs_pearson(df):
    return float(abs(pearsonr(df["target"], df["prediction"]).statistic))


def _tissue_auroc(df):
    return _calculate_tissue_weighted_metric(df, _auroc)


def _tissue_auprc(df):
    return _calculate_tissue_weighted_metric(df, _auprc)


def _tissue_spearman(df):
    return _calculate_tissue_weighted_metric(df, _spearman)


# ------------------------------------------------------------------------
# BENCHMARKS registry
# ------------------------------------------------------------------------
@dataclass(frozen=True)
class Benchmark:
    name: str
    metric_fn: Callable[[pd.DataFrame], float]
    metric_family: str  # 'auprc' | 'auroc' | 'pearson' | 'spearman' | 'permutation_auprc'


BENCHMARKS: List[Benchmark] = [
    Benchmark("clinvar_splice_site_region",  _simple_auprc,      "auprc"),
    Benchmark("clinvar_noncoding",           _simple_auprc,      "auprc"),
    Benchmark("clinvar_missense",            _simple_auprc,      "auprc"),
    Benchmark("sqtl_variant_causality_gene_human",              _tissue_auprc,   "auprc"),
    Benchmark("mfass_splicing",              _simple_auprc,      "auprc"),
    Benchmark("eqtl_variant_borzoi_sign_human",                 _tissue_auroc,   "auroc"),
    Benchmark("eqtl_variant_borzoi_coefficient_human",          _tissue_spearman,"spearman"),
    Benchmark("eqtl_variant_catalogue_causality_gene_balanced_human", _tissue_auroc, "auroc"),
    Benchmark("paqtl_variant_causality_human", _paqtl_auprc,     "permutation_auprc"),
    Benchmark("caqtl_african_variant_causality_human",   _simple_auprc, "auprc"),
    Benchmark("caqtl_european_variant_causality_human",  _simple_auprc, "auprc"),
    Benchmark("dsqtl_yoruba_variant_causality_human",    _simple_auprc, "auprc"),
    Benchmark("caqtl_african_variant_coefficient_human", _simple_pearson,"pearson"),
    Benchmark("caqtl_european_variant_coefficient_human",_simple_pearson,"pearson"),
    Benchmark("dsqtl_yoruba_variant_coefficient_human",  _abs_pearson,   "pearson_abs"),
    Benchmark("caqtl_microglia_variant_coefficient_human",_abs_pearson,  "pearson_abs"),
    Benchmark("caqtl_smc_variant_coefficient_human",     _simple_pearson,"pearson"),
    Benchmark("bqtl_spi1_variant_causality_human",       _simple_auprc,  "auprc"),
    Benchmark("bqtl_spi1_variant_coefficient_human",     _simple_pearson,"pearson"),
]
assert len(BENCHMARKS) == 19
