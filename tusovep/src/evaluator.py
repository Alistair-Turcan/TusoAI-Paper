"""The 19 benchmarks and the metric each one is scored with.

Every entry in BENCHMARKS carries the metric function used to score it, the
metric family, the value AlphaGenome reports, and whether the metric is
aggregated across tissues. agss() turns a set of per-benchmark metrics into
AlphaGenome Skill Scores: the fraction of remaining headroom closed.
"""
from __future__ import annotations

import functools
import os
import re
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn import metrics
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


# For 3 caQTL/dsQTL coefficient benchmarks the AG notebook itself notes
# 'The sign of the correlation flips depending on which allele is labelled
# REF vs. ALT.' Their reported number is |Pearson r|. We match that.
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
    reported_metric: float
    target_type: str  # 'binary' | 'signed_regression'
    task_kind: str  # 'classification' | 'regression'
    is_tissue_weighted: bool


BENCHMARKS: List[Benchmark] = [
    Benchmark("clinvar_splice_site_region",  _simple_auprc,      "auprc",             0.5699, "binary",            "classification", False),
    Benchmark("clinvar_noncoding",           _simple_auprc,      "auprc",             0.6588, "binary",            "classification", False),
    Benchmark("clinvar_missense",            _simple_auprc,      "auprc",             0.1792, "binary",            "classification", False),
    Benchmark("sqtl_variant_causality_gene_human",              _tissue_auprc,   "auprc",   0.7644, "binary", "classification", True),
    Benchmark("mfass_splicing",              _simple_auprc,      "auprc",             0.5120, "binary",            "classification", False),
    Benchmark("eqtl_variant_borzoi_sign_human",                 _tissue_auroc,   "auroc",   0.810077, "binary", "classification", True),
    Benchmark("eqtl_variant_borzoi_coefficient_human",          _tissue_spearman,"spearman",0.500588, "signed_regression", "regression", True),
    Benchmark("eqtl_variant_catalogue_causality_gene_balanced_human", _tissue_auroc, "auroc", 0.713255, "binary", "classification", True),
    Benchmark("paqtl_variant_causality_human", _paqtl_auprc,     "permutation_auprc", 0.6294, "binary",            "classification", False),
    Benchmark("caqtl_african_variant_causality_human",   _simple_auprc, "auprc",    0.5643, "binary", "classification", False),
    Benchmark("caqtl_european_variant_causality_human",  _simple_auprc, "auprc",    0.3638, "binary", "classification", False),
    Benchmark("dsqtl_yoruba_variant_causality_human",    _simple_auprc, "auprc",    0.6308, "binary", "classification", False),
    Benchmark("caqtl_african_variant_coefficient_human", _simple_pearson,"pearson", 0.7368, "signed_regression", "regression", False),
    Benchmark("caqtl_european_variant_coefficient_human",_simple_pearson,"pearson", 0.5916, "signed_regression", "regression", False),
    Benchmark("dsqtl_yoruba_variant_coefficient_human",  _abs_pearson,   "pearson_abs", 0.8323, "signed_regression", "regression", False),
    Benchmark("caqtl_microglia_variant_coefficient_human",_abs_pearson,  "pearson_abs", 0.6357, "signed_regression", "regression", False),
    Benchmark("caqtl_smc_variant_coefficient_human",     _simple_pearson,"pearson", 0.6870, "signed_regression", "regression", False),
    Benchmark("bqtl_spi1_variant_causality_human",       _simple_auprc,  "auprc",   0.4952, "binary",            "classification", False),
    Benchmark("bqtl_spi1_variant_coefficient_human",     _simple_pearson,"pearson", 0.549967, "signed_regression", "regression", False),
]
assert len(BENCHMARKS) == 19  # 18 variant benchmarks; scoring is applied to all
# Note: 19 is correct here — plan defines 18 in-scope + E2G excluded; we have
#       19 variant-level benchmarks total. The plan Table lists 19 rows already.


# ------------------------------------------------------------------------
# Skill score
# ------------------------------------------------------------------------
def agss(per_benchmark_ours: Dict[str, float],
         per_benchmark_ag: Dict[str, float],
         perfect: float = 1.0) -> Dict[str, float]:
    """Compute the AlphaGenome Skill Score.

    `per_benchmark_ag` must be computed the same way as `per_benchmark_ours`:
    use ag_recomputed_all, the all-chromosome recomputation. The
    paper-reported values are for reference only and must not be mixed with
    cross-validated metrics.

    Returns dict with:
        agss_mean, agss_median, per_benchmark_skill (dict),
        frac_match_or_beat, worst_regression,
        per_benchmark_gap (dict), n_benchmarks_scored.
    """
    skills: Dict[str, float] = {}
    gaps: Dict[str, float] = {}
    for b in BENCHMARKS:
        ours = per_benchmark_ours.get(b.name, np.nan)
        ag = per_benchmark_ag.get(b.name, np.nan)
        if not (np.isfinite(ours) and np.isfinite(ag)):
            skills[b.name] = np.nan
            gaps[b.name] = np.nan
            continue
        denom = perfect - ag
        if abs(denom) < 1e-9:
            # AG already at perfect on this benchmark; treat any match as 0
            skills[b.name] = 0.0 if abs(ours - ag) < 1e-6 else -np.inf
        else:
            skills[b.name] = (ours - ag) / denom
        gaps[b.name] = ours - ag  # positive = we beat AG
    finite_skills = np.array([v for v in skills.values() if np.isfinite(v)])
    finite_gaps = np.array([v for v in gaps.values() if np.isfinite(v)])
    frac_match = float(np.mean(finite_gaps >= -0.005))
    worst_reg = float(-min(0.0, finite_gaps.min()))  # positive number
    return {
        "agss_mean": float(finite_skills.mean()),
        "agss_median": float(np.median(finite_skills)),
        "per_benchmark_skill": skills,
        "per_benchmark_gap": gaps,
        "frac_match_or_beat": frac_match,
        "worst_regression": worst_reg,
        "n_benchmarks_scored": int(len(finite_skills)),
    }


def bootstrap_agss_ci(per_benchmark_ours: Dict[str, float],
                      per_benchmark_ag: Dict[str, float],
                      n: int = 1000, seed: int = 0) -> Tuple[float, float]:
    """1000-sample bootstrap over benchmarks (equal weight per benchmark)."""
    rng = np.random.default_rng(seed)
    names = [b.name for b in BENCHMARKS]
    perfect = 1.0
    skills = np.array([
        (per_benchmark_ours[nm] - per_benchmark_ag[nm]) / max(perfect - per_benchmark_ag[nm], 1e-9)
        if (np.isfinite(per_benchmark_ours.get(nm, np.nan)) and np.isfinite(per_benchmark_ag.get(nm, np.nan)))
        else np.nan
        for nm in names
    ])
    finite = skills[np.isfinite(skills)]
    if len(finite) == 0:
        return (float("nan"), float("nan"))
    boots = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(finite), len(finite))
        boots[i] = finite[idx].mean()
    return float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
