import time
import numpy as np
import pandas as pd


# ============================================================================
# TusoAI DataTask placeholders (baseline = exact no-ops).
#
# Each function is wired into deconvolve_spots at a semantically meaningful
# point and, in the baseline, returns its input unchanged so the method is
# byte-equivalent to the v7-best seed. TusoAI may implement each body to read a
# prepared, leakage-safe prior staged under
#   /mnt/shared-workspace/tusoai/spatialbench_v10/data/<source>/processed/...
# joined on gene symbol or cell-type name. Candidates must NOT read ground-truth
# proportions, evaluator internals, or the network.
# ============================================================================


def deconvolve_spots(
    spot_counts: pd.DataFrame,
    sc_means: pd.DataFrame,
    sc_celltype_var: pd.DataFrame,
    celltypes: list,
) -> pd.DataFrame:
    """
    Multinomial-Dirichlet EM deconvolution (Cell2location-class).
    """
    _t0 = time.perf_counter()
    EPS = 1e-9

    spot_index = spot_counts.index
    ct_cols = list(celltypes)
    n_spots = int(spot_counts.shape[0])
    n_ct = len(ct_cols)

    if n_ct == 0:
        return pd.DataFrame(np.empty((n_spots, 0), dtype=np.float64), index=spot_index, columns=[])

    spot_genes = list(spot_counts.columns)
    sc_genes = set(sc_means.index)
    common = [g for g in spot_genes if g in sc_genes]
    n_common = len(common)

    if n_common == 0:
        W_out = np.full((n_spots, n_ct), 1.0 / n_ct, dtype=np.float64)
        return pd.DataFrame(W_out, index=spot_index, columns=ct_cols)

    G = n_common
    Y = np.asarray(spot_counts.loc[:, common].values, dtype=np.float64)
    Y = np.maximum(Y, 0.0)
    Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)

    X_raw = np.zeros((G, n_ct), dtype=np.float64)
    for j, ct in enumerate(ct_cols):
        if ct in sc_means.columns:
            col = np.asarray(sc_means.loc[common, ct].values, dtype=np.float64)
            col = np.nan_to_num(col, nan=0.0, posinf=0.0, neginf=0.0)
            X_raw[:, j] = np.maximum(col, 0.0)

    if not np.isfinite(X_raw).all() or np.all(X_raw <= 0):
        W_out = np.full((n_spots, n_ct), 1.0 / n_ct, dtype=np.float64)
        return pd.DataFrame(W_out, index=spot_index, columns=ct_cols)

    X_col_sum = X_raw.sum(axis=0, keepdims=True) + EPS
    X = X_raw / X_col_sum

    l_s = np.maximum(Y.sum(axis=1), EPS)
    Y_prob = Y / l_s[:, None]
    y_g = Y.sum(axis=0)

    gene_w = np.ones(G, dtype=np.float64)
    if isinstance(sc_celltype_var, pd.DataFrame) and len(sc_celltype_var) > 0 and n_common > 0:
        var_ok = False
        var_mat = np.full((G, n_ct), np.nan, dtype=np.float64)
        for j, ct in enumerate(ct_cols):
            if ct in sc_celltype_var.columns and all(g in sc_celltype_var.index for g in common):
                var_mat[:, j] = np.asarray(sc_celltype_var.loc[common, ct].values, dtype=np.float64)
                var_ok = True
        if var_ok and np.any(np.isfinite(var_mat)):
            var_mean = np.nanmean(var_mat, axis=1)
            if np.any(np.isfinite(var_mean)):
                med = float(np.nanmedian(var_mean))
                gene_w = 1.0 / (np.nan_to_num(var_mean, nan=med) + 1e-6)
                gene_w = np.clip(gene_w, 1e-6, 1e6)

    if n_ct >= 2:
        top2 = np.partition(X, kth=n_ct - 2, axis=1)[:, -2:]
        top1 = top2.max(axis=1)
        top2v = np.clip(top2.min(axis=1), 0.0, None)
        marker_score = np.log1p(top1 / (top2v + EPS))
        marker_score = np.clip(marker_score, 0.0, 10.0)
        marker_w = 1.0 + marker_score
    else:
        marker_w = np.ones(G, dtype=np.float64)

    if n_ct >= 2:
        X_gene_prob = X / (X.sum(axis=1, keepdims=True) + EPS)
        H = -(X_gene_prob * np.log(X_gene_prob + EPS)).sum(axis=1)
        H_norm = H / (np.log(float(n_ct)) + EPS)
        disc = np.clip(1.0 - H_norm, 0.0, 1.0)
        entropy_w = 1.0 + 8.0 * disc
    else:
        entropy_w = np.ones(G, dtype=np.float64)

    ct_strength = np.sum(X_raw, axis=0)
    ct_strength = np.maximum(ct_strength, EPS)
    ref_abund = ct_strength / (np.mean(ct_strength) + EPS)
    rare_prior = np.power(ref_abund + EPS, -0.5)
    rare_prior = np.clip(rare_prior, np.percentile(rare_prior, 10), np.percentile(rare_prior, 90) + EPS)
    rare_prior = rare_prior / (np.mean(rare_prior) + EPS)

    gene_best_ct = np.argmax(X, axis=1)
    gene_rare_w = rare_prior[gene_best_ct]

    gene_w_eff = gene_w * marker_w * entropy_w * gene_rare_w

    gene_marker_mass = (X_raw / (X_raw.sum(axis=1, keepdims=True) + EPS))
    gene_marker_mass = np.nan_to_num(gene_marker_mass, nan=0.0, posinf=0.0, neginf=0.0)
    gene_marker_mass = np.clip(gene_marker_mass, 0.0, 1.0)
    spot_marker_evidence = (Y_prob @ gene_marker_mass)  # (n_spots, n_ct)
    spot_marker_evidence = np.power(np.maximum(spot_marker_evidence, 0.0) + EPS, 0.5)
    spot_marker_evidence = spot_marker_evidence / (spot_marker_evidence.sum(axis=1, keepdims=True) + EPS)
    spot_rare_boost = 1.0 + 0.75 * (spot_marker_evidence * rare_prior[None, :])
    spot_rare_boost = spot_rare_boost / (spot_rare_boost.mean(axis=1, keepdims=True) + EPS)

    gene_w_eff = apply_housekeeping_prior(common, gene_w_eff, ct_cols)
    gene_w_eff = apply_marker_prior(common, gene_w_eff, ct_cols, X_raw)

    gene_w_eff = np.asarray(gene_w_eff, dtype=np.float64)
    gene_w_eff = np.clip(gene_w_eff, 1e-8, 1e8)
    gene_w_eff = gene_w_eff / (np.mean(gene_w_eff) + EPS)
    gene_w_sqrt = np.sqrt(gene_w_eff + EPS)

    EM_ITERS = 120
    TOL = 1e-4
    ALPHA = 1.0
    D_CLIP_LO, D_CLIP_HI = 1e-4, 100.0
    sharp_beta = 1.3

    Xw = X * gene_w_sqrt[:, None]
    Xw_col_sum = Xw.sum(axis=0, keepdims=True) + EPS
    Xw = Xw / Xw_col_sum
    Yw = Y_prob * gene_w_sqrt[None, :]
    W_A = np.maximum(Yw @ Xw, 0.0)
    W_A = np.maximum(W_A, 1e-12)
    W_A = W_A / (W_A.sum(axis=1, keepdims=True) + EPS)
    W_A = np.power(W_A, sharp_beta)
    W_A = W_A / (W_A.sum(axis=1, keepdims=True) + EPS)
    W_A = W_A * spot_rare_boost
    W_A = W_A / (W_A.sum(axis=1, keepdims=True) + EPS)

    HHt_A = Xw.T @ Xw
    NMF_ITERS = 30
    for _ in range(NMF_ITERS):
        denom = W_A @ HHt_A
        denom = np.maximum(denom, EPS)
        W_new = W_A * ((Yw @ Xw) / denom)
        W_new = np.maximum(W_new, 0.0)
        row_sum = W_new.sum(axis=1, keepdims=True) + EPS
        W_new = W_new / row_sum
        delta = float(np.max(np.abs(W_new - W_A)))
        W_A = W_new
        if delta < 1e-6:
            break

    logX = np.log(X + EPS)
    wlogX = gene_w_eff[:, None] * logX
    s = Y_prob @ wlogX
    tau = 0.55
    s_scaled = s / tau
    s_scaled = s_scaled - s_scaled.max(axis=1, keepdims=True)
    W_B = np.exp(s_scaled)
    W_B = W_B / (W_B.sum(axis=1, keepdims=True) + EPS)
    W_B = np.maximum(W_B, 1e-12)
    W_B = W_B / (W_B.sum(axis=1, keepdims=True) + EPS)
    W_B = np.power(W_B, sharp_beta)
    W_B = W_B / (W_B.sum(axis=1, keepdims=True) + EPS)
    W_B = W_B * spot_rare_boost
    W_B = W_B / (W_B.sum(axis=1, keepdims=True) + EPS)

    proj = (Y * gene_w_eff[None, :]) @ X
    proj = np.maximum(proj, 0.0)
    W_C = proj + 1e-12
    W_C = W_C / (W_C.sum(axis=1, keepdims=True) + EPS)
    W_C = np.power(W_C, sharp_beta)
    W_C = W_C / (W_C.sum(axis=1, keepdims=True) + EPS)
    W_C = W_C * spot_rare_boost
    W_C = W_C / (W_C.sum(axis=1, keepdims=True) + EPS)

    alpha0_per_ct = ALPHA / max(n_ct, 1)
    median_l = float(np.median(l_s))
    gamma = 0.6
    alpha_vec = alpha0_per_ct * np.power(l_s / (median_l + EPS), gamma)
    alpha_min = max(alpha0_per_ct * 0.05, 1e-4 / max(n_ct, 1))
    alpha_max = alpha0_per_ct * 20.0
    alpha_vec = np.clip(alpha_vec, alpha_min, alpha_max)

    X_T = X.T

    def refine_W(W_init: np.ndarray, steps: int = 10):
        W = np.asarray(W_init, dtype=np.float64).copy()
        denomT = np.empty((n_spots, G), dtype=np.float64)
        resp = np.empty((n_spots, n_ct), dtype=np.float64)
        diff = np.empty((n_spots, n_ct), dtype=np.float64)
        alpha = alpha_vec
        for _ in range(int(steps)):
            np.dot(W, X_T, out=denomT)
            np.maximum(denomT, EPS, out=denomT)
            np.divide(Y, denomT, out=denomT)
            np.dot(denomT, X, out=resp)
            np.multiply(resp, W, out=resp)
            resp += alpha[:, None]
            resp *= spot_rare_boost
            row_n = resp.sum(axis=1) + EPS
            resp /= row_n[:, None]
            np.subtract(resp, W, out=diff)
            np.abs(diff, out=diff)
            delta = float(diff.max())
            W, resp = resp, W
            if delta < 1e-5:
                break
        W = np.maximum(W, 0.0)
        W = W / (W.sum(axis=1, keepdims=True) + EPS)
        return W

    W_A = refine_W(W_A, steps=10)
    W_B = refine_W(W_B, steps=10)
    W_C = refine_W(W_C, steps=10)

    def run_em(W0: np.ndarray):
        W = np.asarray(W0, dtype=np.float64).copy()
        d = np.ones(G, dtype=np.float64)

        X_T_d = np.empty((n_ct, G), dtype=np.float64)
        denomT = np.empty((n_spots, G), dtype=np.float64)
        resp = np.empty((n_spots, n_ct), dtype=np.float64)
        diff = np.empty((n_spots, n_ct), dtype=np.float64)

        s_ct = np.empty((n_ct,), dtype=np.float64)
        mu_g = np.empty((G,), dtype=np.float64)
        d_new = np.empty((G,), dtype=np.float64)

        iter_count = 0
        delta_last = None
        alpha = alpha_vec

        for it in range(EM_ITERS):
            iter_count = it + 1
            np.multiply(X_T, d[None, :], out=X_T_d)
            np.dot(W, X_T_d, out=denomT)
            np.maximum(denomT, EPS, out=denomT)

            np.divide(Y, denomT, out=denomT)
            np.dot(denomT, X, out=resp)
            np.multiply(resp, W, out=resp)
            resp += alpha[:, None]
            resp *= spot_rare_boost
            row_n = resp.sum(axis=1) + EPS
            resp /= row_n[:, None]

            np.subtract(resp, W, out=diff)
            np.abs(diff, out=diff)
            delta_last = float(diff.max())

            np.dot(resp.T, l_s, out=s_ct)
            np.dot(X, s_ct, out=mu_g)
            np.divide(y_g + EPS, mu_g + EPS, out=d_new)
            np.clip(d_new, D_CLIP_LO, D_CLIP_HI, out=d_new)

            W, resp = resp, W
            d, d_new = d_new, d

            if delta_last < TOL:
                break
            denom_rel = float(np.mean(W) + EPS)
            if (delta_last / denom_rel) < (TOL * 0.1):
                break

        frac = W @ X_T
        pred_unnorm = d[None, :] * np.maximum(frac, 0.0)
        denom = pred_unnorm.sum(axis=1, keepdims=True) + EPS
        pred_prob = pred_unnorm / denom
        pred_prob = np.maximum(pred_prob, EPS)
        logpred = np.log(pred_prob)
        score = float((Y * logpred).sum() / (Y.sum() + EPS))
        info = {"iter_count": int(iter_count), "delta_last": delta_last}
        return W, d, score, info

    W_A, d_A, score_A, info_A = run_em(W_A)
    W_B, d_B, score_B, info_B = run_em(W_B)
    W_C, d_C, score_C, info_C = run_em(W_C)

    scores = np.array([score_A, score_B, score_C], dtype=np.float64)
    best_i = int(np.argmax(scores))

    if best_i == 0:
        W, d = W_A, d_A
    elif best_i == 1:
        W, d = W_B, d_B
    else:
        W, d = W_C, d_C

    W = np.maximum(W, 0.0)
    W = W / (W.sum(axis=1, keepdims=True) + EPS)

    # Gentle adaptive simplex shrinkage: downweight weak components more in low-depth, ambiguous spots.
    if n_ct >= 2:
        ct_support = np.maximum(X_raw.sum(axis=0), EPS)
        ct_support = ct_support / (np.mean(ct_support) + EPS)
        ct_penalty = np.power(ct_support + EPS, -0.25)
        ct_penalty = ct_penalty / (np.mean(ct_penalty) + EPS)

        frac = np.power(np.maximum(W, EPS), 0.85)
        frac = frac * ct_penalty[None, :]

        spot_depth = l_s / (np.median(l_s) + EPS)
        spot_depth = np.clip(spot_depth, 0.25, 4.0)
        gamma_spot = 0.25 + 0.35 / (1.0 + spot_depth)
        gamma_spot = np.clip(gamma_spot, 0.18, 0.55)

        mix_entropy = -(W * np.log(W + EPS)).sum(axis=1)
        mix_entropy = mix_entropy / (np.log(float(n_ct)) + EPS)
        adapt = (0.55 + 0.45 * mix_entropy) * gamma_spot
        frac = np.power(np.maximum(frac, EPS), 1.0 + adapt[:, None])

        frac = frac / (frac.sum(axis=1, keepdims=True) + EPS)
        W = 0.7 * W + 0.3 * frac
        W = np.maximum(W, 0.0)
        W = W / (W.sum(axis=1, keepdims=True) + EPS)

    W = apply_celltype_similarity_prior(W, ct_cols, X_raw)
    W = np.asarray(W, dtype=np.float64)
    W = np.maximum(W, 0.0)
    W = W / (W.sum(axis=1, keepdims=True) + EPS)

    if not np.isfinite(W).all():
        W_out = np.full((n_spots, n_ct), 1.0 / n_ct, dtype=np.float64)
        return pd.DataFrame(W_out, index=spot_index, columns=ct_cols)

    return pd.DataFrame(W, index=spot_index, columns=ct_cols)

def apply_marker_prior(gene_names, gene_weights, celltypes, sc_means_common):
    """TusoAI DataTask placeholder #1 (marker / specificity prior).

    Intended use: up-weight cell-type-discriminative genes using a precomputed
    per-gene x per-cell-type specificity table (Tau, log fold-change, expression
    entropy) derived ONLY from the reference sc_means. Prepared file:
      data/marker_prior/processed/marker_prior.parquet
    Keyed on (dataset-agnostic) gene symbol + cell-type name.

    Parameters
    ----------
    gene_names : list[str]         # the G common gene symbols, in matrix order
    gene_weights : np.ndarray      # (G,) current per-gene multiplicative weights
    celltypes : list[str]          # cell-type names, matrix column order
    sc_means_common : np.ndarray   # (G, n_ct) reference means on common genes

    Returns
    -------
    np.ndarray of shape (G,)       # possibly-reweighted gene weights.
    Baseline: returns gene_weights unchanged.
    """
    return gene_weights

def apply_celltype_similarity_prior(W, celltypes, sc_means_common):
    """TusoAI DataTask placeholder #2 (cell-type similarity / lineage prior).

    Intended use: regularize proportions across transcriptionally confusable
    cell types (e.g., shrink toward lineage groups, or redistribute mass among
    highly-correlated subtypes) using a precomputed K x K similarity matrix and
    Cell-Ontology lineage grouping. Prepared files:
      data/celltype_similarity/processed/celltype_similarity.npz
      data/celltype_similarity/processed/lineage_groups.json
    Both keyed on cell-type name.

    Parameters
    ----------
    W : np.ndarray                 # (n_spots, n_ct) predicted proportions (row simplex)
    celltypes : list[str]          # cell-type names, matrix column order
    sc_means_common : np.ndarray   # (G, n_ct) reference means on common genes

    Returns
    -------
    np.ndarray of shape (n_spots, n_ct)   # possibly-adjusted proportions.
    Baseline: returns W unchanged. Any implementation MUST return a finite,
    non-negative, row-normalized simplex of the same shape.
    """
    return W

def apply_housekeeping_prior(gene_names, gene_weights, celltypes):
    """TusoAI DataTask placeholder #3 (technical/housekeeping genes).

    Intended use: down-weight or exclude technical / non-informative genes
    (housekeeping, cell-cycle, mito/ribo) using a curated public gene set keyed
    on gene symbol (mouse + human). Prepared file:
      data/technical_genes/processed/technical_genes.parquet
    Columns: species, gene, category.

    Parameters
    ----------
    gene_names : list[str]      # the G common gene symbols, in matrix order
    gene_weights : np.ndarray   # (G,) current per-gene multiplicative weights
    celltypes : list[str]       # cell-type names (for species inference)

    Returns
    -------
    np.ndarray of shape (G,)    # possibly-reweighted gene weights.
    Baseline: returns gene_weights unchanged.
    """
    return gene_weights
