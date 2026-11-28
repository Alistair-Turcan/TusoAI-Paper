"""Feature construction and the gradient-boosting route.

Builds the feature bank TusoVEP learns on. Most features are columns in the
packaged parquets; the ones that depend on other variants are built here in
memory at fit time:

  _add_neighbor_features      scores of variants within a window of the target
  _add_variant_pooled_features per-variant statistics across tissues, and the
                               magnitude transforms of the AlphaGenome score

_base_feature_cols decides which of them a given benchmark can use, since not
every benchmark carries a gene ID, splicing sub-scores or a tissue column.
_cv_folds_all_chrom partitions all chromosomes into 5 deterministic folds, so
no variant is scored by a model that saw its chromosome. The remainder is the
gradient-boosting machinery: parameter sets, the alpha grids, and the inner
cross-validated choice of alpha.
"""
from typing import Dict, List, Tuple
import os
import sys
import json
import time
import platform

_SRC = os.path.dirname(os.path.abspath(__file__))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
import paths as PATHS

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression

FEAT_V3 = PATHS.FEATURE_DIR

# Benchmarks whose metric is aggregated across tissues
TISSUE_WEIGHTED_BENCHES = {
    "sqtl_variant_causality_gene_human",
    "eqtl_variant_borzoi_sign_human",
    "eqtl_variant_borzoi_coefficient_human",
    "eqtl_variant_catalogue_causality_gene_balanced_human",
}
EXTRA_FEATS_BY_BENCH = {
    "mfass_splicing":                ["ss", "ssu", "sj"],
    "paqtl_variant_causality_human": ["PD"],
}
GENE_AGG_COLS = ["max_pred_gene", "mean_pred_gene", "std_pred_gene", "n_var_gene", "rank_var_within_gene"]
CONSERVATION_COLS = ["phyloP_100w", "phastCons_100w", "phyloP_100w_covered_frac", "phastCons_100w_covered_frac"]
DBSNP_COLS = ["dbsnp_max_MAF", "dbsnp_is_rare", "dbsnp_log10_MAF"]
NEIGHBOR_COLS = ["mean_pred_neigh100", "max_pred_neigh100", "min_pred_neigh100",
                 "n_neigh100", "pred_minus_neigh100"]

_FULL_GRID = np.array([
    0.0, 0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0
], dtype=np.float64)

ALPHA_CAP_BY_BENCH = {
    "sqtl_variant_causality_gene_human":               0.15,
    "paqtl_variant_causality_human":                   0.15,
    "eqtl_variant_borzoi_sign_human":                  0.015,
    "eqtl_variant_borzoi_coefficient_human":           0.015,
    "eqtl_variant_catalogue_causality_gene_balanced_human": 0.45,
    "mfass_splicing":                                  0.60,
    "clinvar_splice_site_region":                      3.0,
    "clinvar_noncoding":                               3.0,
    "clinvar_missense":                                3.0,
    "caqtl_african_variant_causality_human":           3.0,
    "caqtl_european_variant_causality_human":          3.0,
    "dsqtl_yoruba_variant_causality_human":            3.0,
    "bqtl_spi1_variant_causality_human":               3.0,
}
_DEFAULT_CAP = 1.5
BAG_SEEDS = [0, 1, 2]
MIN_TRAIN_LABELED_GBM = 500
MIN_TRAIN_LABELED_ISO = 30
WINDOW_BP = 400  # default neighbourhood half-window, overridden per benchmark below

# per-benchmark neighbourhood window override
# clinvar_missense=200bp is the dominant driver (+0.01631 gap contribution on that bench)
# wider for MFASS splicing, narrower for dsQTL
WINDOW_BP_BY_BENCH = {
    "mfass_splicing": 800,
    "clinvar_missense": 200,
    "dsqtl_yoruba_variant_causality_human": 100,
}
K_OUTER = 5
K_INNER = 5


def _grid_for(name: str) -> np.ndarray:
    cap = ALPHA_CAP_BY_BENCH.get(name, _DEFAULT_CAP)
    return _FULL_GRID[_FULL_GRID <= cap + 1e-9].astype(np.float64)


def _xgb_params(seed: int) -> dict:
    return dict(
        objective="reg:squarederror",
        n_estimators=200,
        max_leaves=63,
        grow_policy="lossguide",
        learning_rate=0.02,
        min_child_weight=100,
        reg_lambda=1.0,
        colsample_bytree=0.8,
        subsample=0.8,
        tree_method="hist",
        random_state=seed,
        verbosity=0,
        n_jobs=-1,
    )

# --- ExtraTrees route, on the four benchmarks where boosting underperforms ---
_ET_BENCHES = {
    "eqtl_variant_borzoi_coefficient_human",   # +0.00776
    "mfass_splicing",                          # +0.00074
    "bqtl_spi1_variant_causality_human",       # +0.00060
    "dsqtl_yoruba_variant_causality_human",    # +0.00077
}

def _et_params(seed: int, bench_name: str = None) -> dict:
    """Per-benchmark ExtraTrees parameters.
    - bqtl_spi1: wide (n_est=500, min_leaf=50)
    - all others: defaults (n_est=300, min_leaf=20)
    """
    if bench_name == "bqtl_spi1_variant_causality_human":
        return dict(
            n_estimators=500, min_samples_leaf=50,
            max_features="sqrt", random_state=seed, n_jobs=-1, bootstrap=False,
        )
    return dict(
        n_estimators=300, min_samples_leaf=20,
        max_features="sqrt", random_state=seed, n_jobs=-1, bootstrap=False,
    )



# --- Feature engineering ---
def _add_variant_pooled_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    var_key = (df["chrom"].astype(str) + ":" + df["pos"].astype(str) + ":" +
               df["ref"].astype(str) + ":" + df["alt"].astype(str))
    df["_var_key"] = var_key.values
    g = df.groupby("_var_key")["prediction"]
    df["max_pred_var"] = g.transform("max").astype(np.float32)
    df["min_pred_var"] = g.transform("min").astype(np.float32)
    df["mean_pred_var"] = g.transform("mean").astype(np.float32)
    df["std_pred_var"] = g.transform("std").fillna(0).astype(np.float32)
    df["n_tissues_var"] = g.transform("size").astype(np.int32)
    df["rank_pred_within_var"] = g.transform(
        lambda x: (x.rank() - 1) / (len(x) - 1) if len(x) > 1 else 0.5
    ).astype(np.float32)
    df["pred_minus_mean_var"] = (df["prediction"] - df["mean_pred_var"]).astype(np.float32)
    return df


def _add_neighbor_features(df, window=WINDOW_BP):
    df = df.copy()
    var_pred_col = "max_pred_var" if "max_pred_var" in df.columns else "prediction"

    var_df = df[["chrom", "pos", "ref", "alt", var_pred_col]].drop_duplicates(
        subset=["chrom", "pos", "ref", "alt"]
    ).copy()
    var_df["var_key"] = (var_df["chrom"].astype(str) + ":" + var_df["pos"].astype(str) + ":"
                         + var_df["ref"].astype(str) + ":" + var_df["alt"].astype(str))
    var_df = var_df.rename(columns={var_pred_col: "_var_pred"})

    mean_map, max_map, min_map, n_map = {}, {}, {}, {}
    for chrom, chunk in var_df.groupby("chrom"):
        chunk = chunk.sort_values("pos").reset_index(drop=True)
        positions = chunk["pos"].values.astype(np.int64)
        preds = chunk["_var_pred"].values.astype(np.float32)
        var_keys = chunk["var_key"].values
        n = len(chunk)
        left = 0; right = 0
        for i in range(n):
            lo = positions[i] - window
            hi = positions[i] + window
            while left < i and positions[left] < lo:
                left += 1
            while right < n - 1 and positions[right + 1] <= hi:
                right += 1
            if right >= left:
                neigh_preds = np.concatenate([preds[left:i], preds[i+1:right+1]])
                if len(neigh_preds) > 0:
                    mean_map[var_keys[i]] = float(neigh_preds.mean())
                    max_map[var_keys[i]] = float(neigh_preds.max())
                    min_map[var_keys[i]] = float(neigh_preds.min())
                    n_map[var_keys[i]] = int(len(neigh_preds))
                else:
                    mean_map[var_keys[i]] = np.nan; max_map[var_keys[i]] = np.nan
                    min_map[var_keys[i]] = np.nan; n_map[var_keys[i]] = 0
            else:
                mean_map[var_keys[i]] = np.nan; max_map[var_keys[i]] = np.nan
                min_map[var_keys[i]] = np.nan; n_map[var_keys[i]] = 0

    df["_var_key_neigh"] = (df["chrom"].astype(str) + ":" + df["pos"].astype(str) + ":"
                            + df["ref"].astype(str) + ":" + df["alt"].astype(str))
    df["mean_pred_neigh100"] = df["_var_key_neigh"].map(mean_map).astype(np.float32)
    df["max_pred_neigh100"] = df["_var_key_neigh"].map(max_map).astype(np.float32)
    df["min_pred_neigh100"] = df["_var_key_neigh"].map(min_map).astype(np.float32)
    df["n_neigh100"] = df["_var_key_neigh"].map(n_map).fillna(0).astype(np.int32)
    df["pred_minus_neigh100"] = (df["prediction"] - df["mean_pred_neigh100"]).astype(np.float32)
    return df


def _base_feature_cols(name, tissue_weighted, cols_present):
    if tissue_weighted:
        cols = [
            "prediction",
            "max_pred_var", "min_pred_var", "mean_pred_var", "std_pred_var",
            "n_tissues_var", "rank_pred_within_var", "pred_minus_mean_var",
            "is_indel", "is_snv", "ref_len", "alt_len",
        ]
        for c in GENE_AGG_COLS:
            if c in cols_present:
                cols.append(c)
    else:
        cols = ["prediction", "is_indel", "is_snv", "ref_len", "alt_len"]
    for c in CONSERVATION_COLS:
        if c in cols_present:
            cols.append(c)
    for c in DBSNP_COLS:
        if c in cols_present:
            cols.append(c)
    for c in EXTRA_FEATS_BY_BENCH.get(name, []):
        if c in cols_present and c not in cols:
            cols.append(c)
    for c in NEIGHBOR_COLS:
        if c in cols_present:
            cols.append(c)
    return cols


# --- Fold utilities across ALL chromosomes ---
def _cv_folds_all_chrom(parq: pd.DataFrame, k: int, seed: int) -> List[List[str]]:
    """Partition chromosomes present in `parq` into k roughly-equal-count folds.

    Uses variant count per chromosome to greedy-balance the folds — otherwise
    tiny chromosomes drift into the same fold and inflate fold-metric variance
    on small benchmarks.
    """
    chroms = parq["chrom"].astype(str).unique().tolist()
    counts = parq["chrom"].astype(str).value_counts().to_dict()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(chroms))
    chroms = [chroms[i] for i in perm]
    # Greedy-balance by variant count: largest first, assign to smallest-load fold.
    chroms_sorted = sorted(chroms, key=lambda c: -counts[c])
    folds: List[List[str]] = [[] for _ in range(k)]
    loads = [0] * k
    for c in chroms_sorted:
        i = int(np.argmin(loads))
        folds[i].append(c)
        loads[i] += counts[c]
    # Preserve rng-based label but return sorted for reproducibility
    folds = [sorted(f) for f in folds]
    return folds


def _pick_best_alpha(b, parq_ext, base_cols, train_chroms, seed):
    """Inner CV within train_chroms. Returns best alpha* per benchmark's grid.
    Routes _ET_BENCHES through ExtraTrees with per-benchmark parameters."""
    from sklearn.ensemble import ExtraTreesRegressor as _ETR
    _use_et = b.name in _ET_BENCHES
    chrom_arr = parq_ext["chrom"].astype(str).values
    labeled_mask = parq_ext["target"].notna().values
    pred_ag = parq_ext["prediction"].values.astype(np.float64)
    target = parq_ext["target"].values.astype(np.float32)
    residual = target - pred_ag.astype(np.float32)
    X = parq_ext[base_cols].astype(np.float32).fillna(-1e9).reset_index(drop=True)

    # k_inner folds by chromosome within train_chroms
    rng = np.random.RandomState(seed)
    tc = sorted(train_chroms)
    perm = rng.permutation(len(tc))
    inner_chunks: List[List[str]] = [[] for _ in range(K_INNER)]
    for i, idx in enumerate(perm):
        inner_chunks[i % K_INNER].append(tc[idx])

    inner_oof_resid = np.zeros(len(parq_ext), dtype=np.float32)
    inner_oof_mask = np.zeros(len(parq_ext), dtype=bool)
    for val_chroms_inner in inner_chunks:
        val_mask_inner = np.isin(chrom_arr, val_chroms_inner) & labeled_mask
        train_chroms_inner = [c for c in train_chroms if c not in set(val_chroms_inner)]
        train_mask_inner = np.isin(chrom_arr, train_chroms_inner) & labeled_mask
        if train_mask_inner.sum() < MIN_TRAIN_LABELED_GBM or val_mask_inner.sum() == 0:
            continue
        if _use_et:
            m = _ETR(**_et_params(seed, b.name))
        else:
            m = xgb.XGBRegressor(**_xgb_params(seed))
        m.fit(X.loc[train_mask_inner].values, residual[train_mask_inner])
        inner_oof_resid[val_mask_inner] = m.predict(X.loc[val_mask_inner].values)
        inner_oof_mask |= val_mask_inner

    if not inner_oof_mask.any():
        return 0.005

    parq_inner = parq_ext.loc[inner_oof_mask].copy()
    best_alpha = 0.005
    best_metric = -np.inf
    alpha_grid = _grid_for(b.name)
    for alpha in alpha_grid:
        cand = (pred_ag[inner_oof_mask].astype(np.float32) + alpha * inner_oof_resid[inner_oof_mask])
        df_c = parq_inner.copy()
        df_c["prediction"] = cand.astype(np.float32)
        try:
            m_c = float(b.metric_fn(df_c))
        except Exception:
            continue
        if m_c > best_metric:
            best_metric = m_c
            best_alpha = float(alpha)
    return best_alpha
