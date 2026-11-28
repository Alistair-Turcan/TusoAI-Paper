### deconvolve
import numpy as np
from scipy.optimize import nnls


def _to_dense(x):
    if hasattr(x, "toarray"):
        return x.toarray()
    if hasattr(x, "A"):
        return x.A
    return np.asarray(x)


def _normalize_rows(mat, eps=1e-12):
    mat = np.asarray(mat, dtype=np.float64)
    mat = np.maximum(mat, 0.0)
    s = mat.sum(axis=1, keepdims=True)
    s = np.maximum(s, eps)
    return mat / s


def _log1p(x):
    x = np.asarray(x, dtype=np.float64)
    return np.log1p(np.maximum(x, 0.0))


def _rank01(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        order = np.argsort(x, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.linspace(0.0, 1.0, x.size, endpoint=True)
        return ranks
    out = np.empty_like(x, dtype=np.float64)
    for j in range(x.shape[1]):
        out[:, j] = _rank01(x[:, j])
    return out


def _robust_scale_1d(x):
    x = np.asarray(x, dtype=np.float64)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-8
    return (x - med) / mad


def _robust_sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def _compute_type_stats(sc_log, sc_ct, cell_types):
    n_genes = sc_log.shape[0]
    n_types = len(cell_types)
    means = np.zeros((n_genes, n_types), dtype=np.float64)
    vars_ = np.zeros((n_genes, n_types), dtype=np.float64)
    counts = np.zeros(n_types, dtype=np.int64)

    for i, ct in enumerate(cell_types):
        idx = np.where(sc_ct == ct)[0]
        counts[i] = idx.size
        if idx.size == 0:
            continue
        sub = sc_log[:, idx]
        means[:, i] = np.mean(sub, axis=1)
        vars_[:, i] = np.var(sub, axis=1)

    return means, vars_, counts


def _select_genes(means, vars_, counts, top_k_genes):
    n_genes, n_types = means.shape
    if top_k_genes is None or top_k_genes <= 0 or top_k_genes >= n_genes:
        return np.arange(n_genes, dtype=int)

    within = np.median(vars_, axis=1) + 1e-8
    between = np.var(means, axis=1) + 1e-8
    max_mean = np.max(means, axis=1)
    min_mean = np.min(means, axis=1)
    spread = max_mean - min_mean
    detection = np.mean(means > np.percentile(means, 60, axis=0, keepdims=True), axis=1)

    score = (spread + 0.75 * np.sqrt(between)) / np.sqrt(within)
    score *= np.log1p(np.maximum(max_mean, 0.0))
    score *= (0.5 + 0.5 * detection)

    selected = []
    per_type = max(30, min(n_genes, int(np.ceil(top_k_genes / max(n_types, 1))) + 10))
    for t in range(n_types):
        m = means[:, t]
        other = (np.sum(means, axis=1) - m) / max(n_types - 1, 1)
        effect = (m - other) / np.sqrt(within)
        effect = np.maximum(effect, 0.0)
        type_bonus = 1.0 / np.sqrt(max(counts[t], 1))
        idx = np.argsort(-(effect * type_bonus))[:per_type]
        selected.append(idx)

    idx = np.unique(np.concatenate(selected)) if selected else np.array([], dtype=int)

    if idx.size < min(top_k_genes, n_genes):
        need = min(top_k_genes, n_genes) - idx.size
        extra = np.argsort(-score)
        idx = np.unique(np.concatenate([idx, extra[:need]]))

    if idx.size > top_k_genes:
        idx = idx[np.argsort(-score[idx])[:top_k_genes]]

    return np.sort(idx.astype(int))


def _build_signature(sc_counts, sc_ct, mrna_content_prior, top_k_genes):
    sc = _to_dense(sc_counts).astype(np.float64, copy=False)
    sc_ct = np.asarray(sc_ct)
    cell_types = sorted(list(set(sc_ct.tolist())))

    cell_sums = np.sum(sc, axis=0, keepdims=True)
    cell_sums = np.maximum(cell_sums, 1.0)
    sc_cpm = sc * (1e6 / cell_sums)
    sc_log = np.log1p(sc_cpm)

    means, vars_, counts = _compute_type_stats(sc_log, sc_ct, cell_types)

    gene_idx = _select_genes(means, vars_, counts, top_k_genes)
    sig = means[gene_idx, :].copy()
    sig_var = vars_[gene_idx, :].copy()

    if mrna_content_prior is not None:
        prior = np.asarray(mrna_content_prior, dtype=np.float64).reshape(-1)
        if prior.size == sig.shape[1]:
            prior = np.maximum(prior, 1e-8)
            prior = prior / np.exp(np.mean(np.log(prior)))
            sig = sig * np.power(prior[np.newaxis, :], 0.65)

    gene_center = np.median(sig, axis=1, keepdims=True)
    gene_scale = np.sqrt(np.maximum(np.median(sig_var, axis=1, keepdims=True), 1e-8))
    sig = (sig - gene_center) / gene_scale

    sig = np.maximum(sig, 0.0)
    row_sum = sig.sum(axis=1, keepdims=True)
    sig = sig + (row_sum <= 1e-12) * 1e-8

    return sig, gene_idx, cell_types, counts, sig_var


def _solve_constrained(A, b):
    x, _ = nnls(A, b)
    x = np.maximum(x, 0.0)
    s = x.sum()
    if s > 0:
        x /= s
    return x


def _solve_weighted(A, b, gene_weight=None):
    if gene_weight is None:
        gene_weight = np.ones(A.shape[0], dtype=np.float64)
    w = np.asarray(gene_weight, dtype=np.float64).reshape(-1)
    w = np.maximum(w, 1e-8)

    Aw = A * np.sqrt(w)[:, None]
    bw = b * np.sqrt(w)
    x = _solve_constrained(Aw, bw)
    return x


def _simplex_candidates(sig, bulk_vec, gene_weight):
    bulk_log = _log1p(bulk_vec)
    bulk_cpm = bulk_vec / max(np.sum(bulk_vec), 1.0) * 1e6
    bulk_cpm_log = np.log1p(bulk_cpm)
    bulk_rank = _rank01(bulk_vec)

    sig_rank = _rank01(sig)
    sig_log = _log1p(sig)

    cands = []
    cands.append(_solve_weighted(sig, bulk_vec, gene_weight=gene_weight))
    cands.append(_solve_weighted(sig, bulk_log, gene_weight=gene_weight))
    cands.append(_solve_weighted(sig_log, bulk_cpm_log, gene_weight=gene_weight))
    cands.append(_solve_weighted(sig_rank, bulk_rank, gene_weight=np.ones(sig.shape[0], dtype=np.float64)))

    bulk_z = _robust_scale_1d(bulk_log)
    bulk_z = bulk_z - np.min(bulk_z)
    cands.append(_solve_weighted(sig, bulk_z, gene_weight=gene_weight))

    center = np.ones(sig.shape[1], dtype=np.float64) / max(sig.shape[1], 1)
    for x in list(cands):
        cands.append(0.9 * x + 0.1 * center)

    return np.vstack(cands)


def deconvolve(bulk_counts, sc_counts, sc_cell_types, gene_names,
               bulk_gene_names=None, mrna_content_prior=None,
               top_k_genes=2000):
    bulk = _to_dense(bulk_counts).astype(np.float64, copy=False)
    sc_ct = np.asarray(sc_cell_types)

    if bulk_gene_names is None:
        bulk_gene_names = gene_names
    gref = np.asarray(gene_names)
    gbulk = np.asarray(bulk_gene_names)

    ref_idx = {g: i for i, g in enumerate(gref)}
    common = [g for g in gbulk if g in ref_idx]
    if len(common) < 100:
        raise ValueError(f"too few common genes: {len(common)}")

    bulk_gidx = np.array([int(np.where(gbulk == g)[0][0]) for g in common], dtype=int)
    ref_gidx = np.array([ref_idx[g] for g in common], dtype=int)

    bulk_a = bulk[bulk_gidx, :]
    sc_a = _to_dense(sc_counts).astype(np.float64, copy=False)[ref_gidx, :]

    sig, gene_idx, cell_types, counts, sig_var = _build_signature(
        sc_a, sc_ct, mrna_content_prior, top_k_genes
    )

    bulk_sel = bulk_a[gene_idx, :]
    bulk_log = _log1p(bulk_sel)

    within = np.maximum(np.median(sig_var, axis=1), 1e-8)
    between = np.maximum(np.var(_log1p(sig + 1e-8), axis=1), 1e-8)
    gene_weight = (between + 1e-8) / within
    lo, hi = np.percentile(gene_weight, [10, 90])
    gene_weight = np.clip(gene_weight, lo, hi)
    gene_weight = np.sqrt(gene_weight / np.maximum(np.median(gene_weight), 1e-8))
    gene_weight = np.clip(gene_weight, 0.25, 4.0)

    fractions = np.zeros((bulk_log.shape[1], sig.shape[1]), dtype=np.float64)

    for s in range(bulk_log.shape[1]):
        cand = _simplex_candidates(sig, bulk_sel[:, s], gene_weight)

        resid = []
        for x in cand:
            pred = sig @ x
            r1 = np.sqrt(np.mean((pred - bulk_sel[:, s]) ** 2))
            pred_log = _log1p(np.maximum(pred, 0.0))
            r2 = np.sqrt(np.mean((pred_log - bulk_log[:, s]) ** 2))
            resid.append(0.65 * r1 + 0.35 * r2)
        resid = np.asarray(resid, dtype=np.float64)

        temp = 2.0 * np.median(resid) + 1e-8
        w = np.exp(-(resid - np.min(resid)) / temp)
        w = w / np.sum(w)

        x = np.sum(cand * w[:, None], axis=0)
        x = np.maximum(x, 0.0)
        if x.sum() > 0:
            x /= x.sum()
        fractions[s] = x

    fractions = np.nan_to_num(fractions, nan=0.0, posinf=0.0, neginf=0.0)
    fractions = _normalize_rows(fractions)

    return fractions, cell_types

### build_signature
def build_signature(sc_counts, sc_cell_types, gene_names, mrna_content_prior=None):
    """Build a cell-type mean signature matrix (genes x cell_types).

    Uses CPM normalization of the single-cell counts, then averages per cell type.
    Optionally scales each cell type's profile by its mRNA content prior
    (the SimBu 'silver standard' correction).
    """
    # CPM normalize per cell
    sc = _to_dense(sc_counts)
    if sc.ndim != 2:
        raise ValueError("sc_counts must be 2D (genes x cells)")
    cell_sums = sc.sum(axis=0, keepdims=True)
    cell_sums[cell_sums == 0] = 1.0
    sc_cpm = sc * 1e6 / cell_sums  # genes x cells, CPM

    cell_types = sorted(set(sc_cell_types))
    n_types = len(cell_types)
    sig = np.zeros((sc_cpm.shape[0], n_types), dtype=np.float64)
    for j, ct in enumerate(cell_types):
        mask = np.asarray(sc_cell_types) == ct
        if mask.sum() == 0:
            continue
        sig[:, j] = sc_cpm[:, mask].mean(axis=1)

    # Optional mRNA content scaling (per cell type)
    if mrna_content_prior is not None:
        prior = np.asarray(mrna_content_prior, dtype=np.float64)
        if prior.shape[0] == n_types:
            sig = sig * prior[None, :]

    return sig, cell_types

### add_mrna_content_prior
import numpy as np


def add_mrna_content_prior(mrna_content_prior, cell_types=None):
    """Construct a refined per-cell-type scaling vector for mRNA-content bias correction.

    Uses a smooth inverse relationship in log-space so high-mRNA cell types are
    down-weighted, but with restrained magnitude to avoid overcorrection.
    """
    x = np.asarray(mrna_content_prior, dtype=float).reshape(-1)
    if x.size == 0:
        return x

    valid = np.isfinite(x) & (x > 0)
    if not np.any(valid):
        return np.ones_like(x, dtype=float)

    # Work on a compact copy to avoid mutating the input and to keep NaNs explicit.
    x = x.copy()
    x[~valid] = np.nan

    logx = np.log(x)
    center = np.nanmedian(logx)
    if not np.isfinite(center):
        center = np.nanmean(logx)
    if not np.isfinite(center):
        return np.ones_like(x, dtype=float)

    # Mild inverse-content correction in log space.
    # A sublinear exponent keeps the adjustment informative but not extreme.
    z = logx - center
    weights = np.exp(-0.58 * z)

    # Robust monotone compression to avoid outlier-driven weights.
    finite = np.isfinite(weights)
    if np.any(finite):
        med = np.nanmedian(weights[finite])
        if np.isfinite(med) and med > 0:
            # Compress toward the median while preserving rank order.
            weights = med + 0.80 * (weights - med)

        lo, hi = np.nanpercentile(weights[finite], [10, 90])
        if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
            weights = np.clip(weights, lo, hi)

    # Ensure stability for downstream multiplicative use.
    mean_val = np.nanmean(weights)
    if not np.isfinite(mean_val) or mean_val <= 0:
        return np.ones_like(weights, dtype=float)

    weights = weights / mean_val
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 1.0)
    return weights
