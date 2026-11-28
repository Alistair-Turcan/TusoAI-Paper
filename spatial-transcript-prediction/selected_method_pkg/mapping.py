"""Predict unmeasured spatial expression using a single-cell RNA reference."""
from __future__ import annotations

import numpy as np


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
        col_mean = scrna_targets.mean(axis=0) if n_cells > 0 else np.zeros(n_targets, dtype=np.float64)
        out = np.tile(col_mean, (n_spots, 1)).astype(np.float64)
        return np.maximum(np.where(np.isfinite(out), out, 0.0), 0.0)

    EPS = 1e-12
    K_METACELLS = 96
    PROJ_DIM = 24
    CLUSTER_ITERS = 12
    TEMP = 0.16

    _, _, spatial_cp10k_log, spatial_scale_to_raw = _to_cp10k(spatial_shared, rng, axis=1)
    scrna_raw_shared, _, scrna_cp10k_log_shared, _ = _to_cp10k(scrna_shared, rng, axis=1)
    scrna_raw_targets, _, _, _ = _to_cp10k(scrna_targets, rng, axis=1)

    gene_mean = np.mean(scrna_cp10k_log_shared, axis=0)
    gene_var = np.var(scrna_cp10k_log_shared, axis=0)
    gene_disp = gene_var / (gene_mean + 0.25 + EPS)
    gene_disp = np.where(np.isfinite(gene_disp), gene_disp, 0.0)
    if gene_disp.size:
        lo = np.percentile(gene_disp, 20)
        hi = np.percentile(gene_disp, 90)
        gene_disp = np.clip(gene_disp, lo, hi)
        gene_w = np.sqrt(np.maximum(gene_disp, 0.0))
        gene_w /= (gene_w.mean() + EPS)
    else:
        gene_w = np.ones(n_shared, dtype=np.float64)

    X_log = scrna_cp10k_log_shared * gene_w
    proj_dim = int(min(PROJ_DIM, X_log.shape[1]))
    if proj_dim >= 1 and X_log.shape[1] > proj_dim:
        R = rng.randn(X_log.shape[1], proj_dim) / np.sqrt(proj_dim)
        Xp = X_log @ R
    else:
        Xp = X_log

    K = max(1, int(min(K_METACELLS, n_cells)))
    try:
        from sklearn.cluster import MiniBatchKMeans
        labels = MiniBatchKMeans(
            n_clusters=K, random_state=0, n_init=1, batch_size=1024, max_iter=CLUSTER_ITERS
        ).fit_predict(Xp)
    except Exception:
        labels = rng.randint(0, K, size=n_cells)
    K = max(1, int(labels.max()) + 1)

    def _agg(vals, lab, K_):
        vals = np.asarray(vals, dtype=np.float64)
        out = np.zeros((K_, vals.shape[1]), dtype=np.float64)
        np.add.at(out, lab, vals)
        return out

    agg_shared_raw = _agg(scrna_raw_shared, labels, K)
    agg_targets_raw = _agg(scrna_raw_targets, labels, K)

    metacell_lib_raw = np.maximum(agg_shared_raw.sum(axis=1, keepdims=True), 1.0)
    metacell_cp10k_shared_lin = agg_shared_raw / metacell_lib_raw * 1e4
    metacell_cp10k_shared_log = np.log1p(np.maximum(metacell_cp10k_shared_lin, 0.0))
    metacell_cp10k_targets_lin = agg_targets_raw / metacell_lib_raw * 1e4

    S = metacell_cp10k_shared_log * gene_w
    G = spatial_cp10k_log * gene_w
    S = S - S.mean(axis=1, keepdims=True)
    G = G - G.mean(axis=1, keepdims=True)

    S_n = np.sqrt(np.sum(S * S, axis=1, keepdims=True))
    G_n = np.sqrt(np.sum(G * G, axis=1, keepdims=True))
    S_n = np.where(S_n > 0, S_n, 1.0)
    G_n = np.where(G_n > 0, G_n, 1.0)

    cos = np.clip((G / G_n) @ (S / S_n).T, -1.0, 1.0)
    z = cos / max(TEMP, 1e-3)
    z -= np.max(z, axis=1, keepdims=True)
    np.exp(z, out=z)
    z /= (np.sum(z, axis=1, keepdims=True) + EPS)
    W = z

    pred_cp10k_targets = W @ metacell_cp10k_targets_lin
    pred_raw = np.maximum(pred_cp10k_targets, 0.0) * spatial_scale_to_raw
    pred_raw = np.where(np.isfinite(pred_raw), pred_raw, 0.0)
    pred_raw = np.maximum(pred_raw, 0.0)

    return pred_raw.astype(np.float64)
