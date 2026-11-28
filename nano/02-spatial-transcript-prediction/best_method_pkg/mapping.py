"""
spatial_map_v1/mapping.py  (FRESH SEED, from scratch)
=====================================================
A deliberately SIMPLE, correct baseline for predicting held-out spatial gene
expression from a matched scRNA reference, used as the TusoAI seed for a fresh
optimization run (NOT the round-2 OT method).

Core idea (kept minimal on purpose; TusoAI elaborates it):
  1. Put spatial (shared genes) and scRNA (shared + target genes) on a common
     CP10K-log scale.
  2. Compress the scRNA reference into K metacells (MiniBatchKMeans in a small
     random projection) so target-gene profiles are smooth and cheap.
  3. Map each spatial spot onto metacells by softmax over cosine similarity in
     shared-gene space (a simple kernel-smoothed nearest-metacell mixture -- no
     optimal transport, no iterative calibration).
  4. Predict target genes as the metacell mixture applied to metacell target
     profiles, then denormalize CP10K -> raw using each spot's shared-gene
     library size. Non-negative, finite, raw expression scale.

Extended signature (leakage-safe): the function additionally receives GENE NAMES
and spot COORDINATES so DataTasks can join orthogonal priors. Gene names and
coordinates are NOT held-out labels; only the spatial expression VALUES of the
target genes are protected, and those are never passed in.

    predict_spatial_expression(
        spatial_shared,      # (n_spots, n_shared)  observed spatial expr (shared genes)
        scrna_shared,        # (n_cells, n_shared)  scRNA expr (shared genes)
        scrna_targets,       # (n_cells, n_targets) scRNA expr (target genes)
        shared_gene_names,   # list[str] length n_shared
        target_gene_names,   # list[str] length n_targets
        spatial_coords,      # (n_spots, 2) spot xy coordinates (or None)
    ) -> np.ndarray of shape (n_spots, n_targets), finite, >= 0, raw (non-log) scale

The three DataTask placeholders below are EXACT no-ops in the baseline: they
return their primary input unchanged, perform no I/O, and preserve the baseline
output bit-for-bit. TusoAI may implement them to fold in prepared external data.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# DataTask placeholders -- baseline is an exact no-op (no I/O, no network,
# no persistent write). Each accepts enough context for a useful future
# implementation and returns a neutral object / unchanged value.
# --------------------------------------------------------------------------
def add_spatial_neighbor_prior(pred_cp10k_targets, spatial_coords, spatial_cp10k_log_shared):
    """TusoAI DataTask placeholder (spatial neighborhood prior).

    Intended to use spot xy coordinates (spatial_coords, shape (n_spots, 2)) to
    smooth / regularize the predicted target expression across spatially
    neighboring spots (spatial autocorrelation). Baseline: exact no-op, returns
    the input predictions unchanged.

    pred_cp10k_targets : (n_spots, n_targets) predicted target expr, CP10K scale.
    spatial_coords     : (n_spots, 2) or None.
    spatial_cp10k_log_shared : (n_spots, n_shared) observed shared-gene expr,
                               CP10K-log, available as a neighborhood signal.
    """
    return pred_cp10k_targets


def add_geneset_prior(metacell_cp10k_targets_lin, target_gene_names, shared_gene_names,
                      metacell_cp10k_shared_lin):
    """TusoAI DataTask placeholder (gene functional-similarity prior).

    Intended to borrow strength for each target gene from functionally related
    shared genes (e.g. scRNA co-expression and/or MSigDB gene-set co-membership
    joined by gene symbol), refining the per-metacell target profiles. Baseline:
    exact no-op, returns the metacell target profiles unchanged.

    metacell_cp10k_targets_lin : (K, n_targets) metacell target profiles (CP10K).
    target_gene_names          : list[str] length n_targets.
    shared_gene_names          : list[str] length n_shared.
    metacell_cp10k_shared_lin  : (K, n_shared) metacell shared-gene profiles (CP10K).
    """
    return metacell_cp10k_targets_lin


def add_gene_covariate_prior(pred_raw, target_gene_names, scrna_targets):
    """TusoAI DataTask placeholder (per-gene covariate calibration prior).

    Intended to calibrate per-target-gene predictions using gene-level
    covariates (mean / detection rate / dispersion from the scRNA reference, and
    optionally external gene properties joined by symbol). Baseline: exact no-op,
    returns the raw predictions unchanged.

    pred_raw          : (n_spots, n_targets) predicted target expr, raw scale.
    target_gene_names : list[str] length n_targets.
    scrna_targets     : (n_cells, n_targets) scRNA target expr (raw/log input).
    """
    return pred_raw
def _is_likely_log1p(M, rng):
    x = np.asarray(M, dtype=np.float64).ravel()
    if x.size == 0:
        return False
    if x.size > 20000:
        idx = rng.choice(x.size, size=20000, replace=False)
        s = x[idx]
    else:
        s = x
    s = s[np.isfinite(s)]
    if s.size == 0:
        return False
    maxv = float(np.max(s))
    frac_large = float(np.mean(s > 50.0))
    pos = s[s > 1e-6]
    frac_nonint = 0.0 if pos.size == 0 else float(np.mean(np.abs(pos - np.round(pos)) > 1e-3))
    meanv = float(np.mean(s))
    return (
        (maxv < 25.0 and frac_large < 0.01 and frac_nonint > 0.2)
        or (maxv < 15.0 and frac_nonint > 0.25)
        or (meanv < 6.0 and maxv < 20.0 and frac_nonint > 0.18)
    )


def _to_cp10k(M, rng, axis=1):
    """Return (cp10k_linear, cp10k_log, scale_to_raw) with scale_to_raw = lib/1e4."""
    M = np.asarray(M, dtype=np.float64)
    raw = M.copy()
    if _is_likely_log1p(M, rng):
        raw = np.expm1(M)
    raw = np.where(np.isfinite(raw), raw, 0.0)
    raw = np.maximum(raw, 0.0)
    lib = raw.sum(axis=axis, keepdims=True)
    scale_to_raw = lib / 1e4
    lib_safe = np.maximum(lib, 1.0)
    cp10k_lin = raw / lib_safe * 1e4
    cp10k_log = np.log1p(np.maximum(cp10k_lin, 0.0))
    return raw, cp10k_lin, cp10k_log, scale_to_raw


# --------------------------------------------------------------------------
# Main method
# --------------------------------------------------------------------------
import numpy as np

def predict_spatial_expression(spatial_shared, scrna_shared, scrna_targets,
                               shared_gene_names=None, target_gene_names=None,
                               spatial_coords=None):
    rng = np.random.RandomState(0)

    spatial_shared = np.asarray(spatial_shared, dtype=np.float64)
    scrna_shared = np.asarray(scrna_shared, dtype=np.float64)
    scrna_targets = np.asarray(scrna_targets, dtype=np.float64)

    n_spots, n_shared = spatial_shared.shape
    n_cells = scrna_shared.shape[0]
    n_targets = scrna_targets.shape[1]

    if n_spots == 0 or n_targets == 0:
        return np.zeros((n_spots, n_targets), dtype=np.float64)
    if n_shared == 0 or n_cells == 0:
        col_mean = scrna_targets.mean(axis=0) if n_cells > 0 else np.zeros(n_targets)
        out = np.tile(col_mean, (n_spots, 1)).astype(np.float64)
        return np.maximum(np.where(np.isfinite(out), out, 0.0), 0.0)

    # Safe, deterministic CP10K/log transforms.
    _, spatial_cp10k_lin, spatial_cp10k_log, spatial_scale_to_raw = _to_cp10k(spatial_shared, rng, axis=1)
    scrna_raw_shared, _, scrna_cp10k_log_shared, _ = _to_cp10k(scrna_shared, rng, axis=1)
    scrna_raw_targets, _, _, _ = _to_cp10k(scrna_targets, rng, axis=1)

    # Robust shared-gene weighting: downweight near-constant genes and noisy genes.
    # Use only always-available data; degrade safely if statistics become degenerate.
    try:
        g = np.asarray(scrna_cp10k_log_shared, dtype=np.float64)
        s = np.asarray(spatial_cp10k_log, dtype=np.float64)
        gene_var = np.var(g, axis=0) + 1e-8
        gene_mean = np.mean(g, axis=0)
        # Slightly favor informative genes while avoiding extreme weights.
        weights = gene_var / (np.sqrt(np.maximum(gene_mean * gene_mean, 0.0)) + 1e-6)
        weights = np.clip(weights, np.nanpercentile(weights, 5), np.nanpercentile(weights, 95))
        weights = np.where(np.isfinite(weights), weights, 1.0)
        weights = weights / (weights.mean() + 1e-12)
    except Exception:
        weights = np.ones(n_shared, dtype=np.float64)

    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (n_shared,) or not np.all(np.isfinite(weights)):
        weights = np.ones(n_shared, dtype=np.float64)

    # Weighted centering and normalization in shared-gene log space.
    wsum = np.sum(weights) + 1e-12
    sw_mean = np.sum(scrna_cp10k_log_shared * weights[None, :], axis=1, keepdims=True) / wsum
    sp_mean = np.sum(spatial_cp10k_log * weights[None, :], axis=1, keepdims=True) / wsum

    S_c = (scrna_cp10k_log_shared - sw_mean) * np.sqrt(weights[None, :])
    G_c = (spatial_cp10k_log - sp_mean) * np.sqrt(weights[None, :])

    S_n = np.sqrt(np.sum(S_c * S_c, axis=1, keepdims=True))
    G_n = np.sqrt(np.sum(G_c * G_c, axis=1, keepdims=True))
    S_n[S_n == 0] = 1.0
    G_n[G_n == 0] = 1.0

    # Direct cell-to-spot transfer: avoid coarse metacell blurring.
    # Use blockwise computation to reduce peak memory.
    block = int(min(2048, max(256, 131072 // max(1, n_cells))))
    temp = 0.12
    pred_cp10k_targets = np.zeros((n_spots, n_targets), dtype=np.float64)
    cell_targets = np.asarray(scrna_raw_targets, dtype=np.float64)
    cell_targets = np.where(np.isfinite(cell_targets), cell_targets, 0.0)
    cell_targets = np.maximum(cell_targets, 0.0)

    # Optional light target-side prior in CP10K space; safe fallback on any issue.
    try:
        cell_targets_prior = add_geneset_prior(
            cell_targets, target_gene_names, shared_gene_names, np.asarray(scrna_raw_shared, dtype=np.float64)
        )
        cell_targets_prior = np.asarray(cell_targets_prior, dtype=np.float64)
        if cell_targets_prior.shape == (n_cells, n_targets):
            cell_targets = np.maximum(np.where(np.isfinite(cell_targets_prior), cell_targets_prior, 0.0), 0.0)
    except Exception:
        pass

    scrna_norm = (S_c / S_n).T  # (n_shared, n_cells)

    for start in range(0, n_spots, block):
        end = min(n_spots, start + block)
        G_block = (G_c[start:end] / G_n[start:end])
        cos = np.clip(G_block @ scrna_norm, -1.0, 1.0)

        # Sharper but stable kernel; a small quadratic term improves separation.
        z = cos / max(temp, 1e-3)
        z = z + 0.15 * np.square(np.maximum(cos, 0.0))
        z = z - z.max(axis=1, keepdims=True)
        np.exp(z, out=z)
        z_sum = z.sum(axis=1, keepdims=True) + 1e-12
        W = z / z_sum

        pred_cp10k_targets[start:end] = W @ cell_targets

    # Optional spatial neighbor prior in CP10K space.
    try:
        pred_cp10k_targets_prior = add_spatial_neighbor_prior(
            pred_cp10k_targets, spatial_coords, spatial_cp10k_log
        )
        pred_cp10k_targets_prior = np.asarray(pred_cp10k_targets_prior, dtype=np.float64)
        if pred_cp10k_targets_prior.shape == (n_spots, n_targets):
            pred_cp10k_targets = np.maximum(
                np.where(np.isfinite(pred_cp10k_targets_prior), pred_cp10k_targets_prior, 0.0), 0.0
            )
    except Exception:
        pred_cp10k_targets = np.maximum(np.where(np.isfinite(pred_cp10k_targets), pred_cp10k_targets, 0.0), 0.0)

    # Raw-scale recovery using the spot library size proxy from the CP10K conversion.
    pred_raw = np.maximum(pred_cp10k_targets, 0.0) * spatial_scale_to_raw
    pred_raw = np.where(np.isfinite(pred_raw), pred_raw, 0.0)
    pred_raw = np.maximum(pred_raw, 0.0)

    # Optional gene covariate prior in raw space; strict fallback if malformed.
    try:
        pred_raw_prior = add_gene_covariate_prior(pred_raw, target_gene_names, scrna_targets)
        pred_raw_prior = np.asarray(pred_raw_prior, dtype=np.float64)
        if pred_raw_prior.shape == (n_spots, n_targets):
            pred_raw = np.maximum(np.where(np.isfinite(pred_raw_prior), pred_raw_prior, 0.0), 0.0)
    except Exception:
        pass

    pred_raw = np.where(np.isfinite(pred_raw), pred_raw, 0.0)
    pred_raw = np.maximum(pred_raw, 0.0)
    return pred_raw.astype(np.float64)
