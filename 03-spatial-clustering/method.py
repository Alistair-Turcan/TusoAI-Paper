from __future__ import annotations
import anndata as ad
import numpy as np

def _gene_symbols(adata: ad.AnnData) -> list[str]:
    return [str(v) for v in adata.var_names]


def _species_of(adata: ad.AnnData) -> str:
    syms = _gene_symbols(adata)
    if not syms:
        return "unknown"
    upper = sum(1 for s in syms if s.isupper() and any(c.isalpha() for c in s))
    frac_upper = upper / max(1, len(syms))
    return "human" if frac_upper >= 0.5 else "mouse"


def _res_search_leiden(adata, target_k, seed, res_lo=0.05, res_hi=3.0, n_iter=28):
    """Bisection resolution search for Leiden to land on exactly target_k clusters.
    Returns the label array if exact-k is achieved, else None."""
    best_labels = None
    lo, hi = res_lo, res_hi
    for _ in range(n_iter):
        res = 0.5 * (lo + hi)
        sc.tl.leiden(adata, resolution=res, random_state=seed,
                     key_added="_leiden", flavor="igraph", n_iterations=2,
                     directed=False)
        nk = adata.obs["_leiden"].nunique()
        if nk == target_k:
            return adata.obs["_leiden"].astype(int).to_numpy()
        if nk < target_k:
            lo = res
        else:
            hi = res
    return best_labels


### fit_spatial_clusters
import numpy as np
import scipy.sparse as sp
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
import scanpy as sc

def _row_normalize_dense(X, eps=1e-12):
    X = np.asarray(X, dtype=np.float64)
    row = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(row, eps)

def _safe_unique_labels(labels):
    _, inv = np.unique(labels, return_inverse=True)
    return inv.astype(int)

def _coords_from_adata(adata):
    if "spatial" in adata.obsm:
        X = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    else:
        X = np.asarray(adata.obsm[next(iter(adata.obsm.keys()))], dtype=np.float64)
    if X.ndim != 2 or X.shape[1] < 2:
        raise ValueError("Need 2-D spatial coordinates")
    return X[:, :2]

def _adaptive_spatial_neighbors(coords, seed, n_obs):
    coords = np.asarray(coords, dtype=np.float64)
    nn = min(max(6, int(np.sqrt(n_obs))), max(6, n_obs - 1))
    nbrs = NearestNeighbors(n_neighbors=nn + 1, metric="euclidean")
    nbrs.fit(coords)
    dists, inds = nbrs.kneighbors(coords)
    local = dists[:, 1:]
    scale = np.median(local[:, min(local.shape[1] - 1, max(1, local.shape[1] // 2))])
    if not np.isfinite(scale) or scale <= 0:
        scale = np.median(local[local > 0]) if np.any(local > 0) else 1.0
    rows, cols, vals = [], [], []
    for i in range(n_obs):
        for j, d in zip(inds[i, 1:], dists[i, 1:]):
            w = np.exp(-(d * d) / (2.0 * (scale ** 2) + 1e-12))
            if w > 0:
                rows.append(i)
                cols.append(j)
                vals.append(w)
    W = sp.csr_matrix((vals, (rows, cols)), shape=(n_obs, n_obs))
    W = 0.5 * (W + W.T)
    W.setdiag(0)
    W.eliminate_zeros()
    return W

def _graph_diffuse_features(X, W, steps=2):
    X = np.asarray(X, dtype=np.float64)
    if W is None or W.nnz == 0:
        return X
    W = W.tocsr().astype(np.float64)
    d = np.asarray(W.sum(axis=1)).ravel()
    d[d == 0] = 1.0
    P = sparse.diags(1.0 / d) @ W
    Y = X.copy()
    for _ in range(steps):
        Y = 0.6 * Y + 0.4 * (P @ Y)
    return np.asarray(Y, dtype=np.float64)

def _spatial_neighbor_summary(X, W, order=1):
    X = np.asarray(X, dtype=np.float64)
    if W is None or W.nnz == 0:
        return X
    W = W.tocsr().astype(np.float64)
    d = np.asarray(W.sum(axis=1)).ravel()
    d[d == 0] = 1.0
    P = sparse.diags(1.0 / d) @ W
    Y = X.copy()
    acc = []
    for _ in range(order):
        Y = P @ Y
        acc.append(np.asarray(Y, dtype=np.float64))
    return np.concatenate(acc, axis=1) if len(acc) > 1 else acc[0]

def _adaptive_pca_dims(n_obs, n_genes, k):
    base = int(np.clip(np.sqrt(max(n_genes, 2)) * 3, 8, 50))
    if n_genes < 500:
        base = int(np.clip(max(8, n_genes // 5), 6, min(30, n_genes - 1 if n_genes > 1 else 1)))
    base = max(base, min(4 * k, 30))
    base = min(base, max(2, n_obs - 1))
    return int(max(2, base))

def _cluster_score(X, W, labels, k):
    labels = np.asarray(labels, dtype=int)
    score = 0.0
    for c in range(k):
        idx = np.where(labels == c)[0]
        if idx.size == 0:
            return -np.inf
        xc = X[idx]
        center = xc.mean(axis=0, keepdims=True)
        within = np.mean((xc - center) ** 2)
        score -= within
        if W is not None and W.nnz > 0:
            neigh = W[idx][:, labels == c].sum()
            total = W[idx].sum()
            if total > 0:
                score += 0.5 * float(neigh / total)
    return score

def _hmrf_refine(X, W, labels, k, seed, max_iter=10):
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels, dtype=int).copy()
    n = X.shape[0]
    if W is None or W.nnz == 0:
        return labels
    W = W.tocsr().astype(np.float64)
    alpha = 1.0
    beta = 0.8
    centers = np.zeros((k, X.shape[1]), dtype=np.float64)
    for _ in range(max_iter):
        for c in range(k):
            idx = np.where(labels == c)[0]
            if idx.size == 0:
                centers[c] = X[rng.randint(0, n)]
            else:
                centers[c] = X[idx].mean(axis=0)
        dist = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        neigh_counts = np.zeros((n, k), dtype=np.float64)
        for i in range(n):
            start, end = W.indptr[i], W.indptr[i + 1]
            js = W.indices[start:end]
            ws = W.data[start:end]
            if js.size:
                neigh_counts[i] = np.bincount(labels[js], weights=ws, minlength=k)
        new_labels = np.argmin(alpha * dist - beta * neigh_counts, axis=1).astype(int)
        for c in range(k):
            if np.sum(new_labels == c) == 0:
                j = np.argmax(np.min(dist, axis=1))
                new_labels[j] = c
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        alpha = max(0.7, alpha * 0.95)
    return labels

def _cleanup_small_components(labels, W, min_size=None):
    labels = np.asarray(labels, dtype=int).copy()
    n = labels.shape[0]
    if W is None or W.nnz == 0:
        return labels
    if min_size is None:
        min_size = max(3, int(0.005 * n))
    W = W.tocsr()
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if idx.size == 0:
            continue
        visited = np.zeros(n, dtype=bool)
        for s in idx:
            if visited[s]:
                continue
            stack = [s]
            visited[s] = True
            members = []
            while stack:
                i = stack.pop()
                members.append(i)
                start, end = W.indptr[i], W.indptr[i + 1]
                nbrs = W.indices[start:end]
                for j in nbrs:
                    if labels[j] == c and not visited[j]:
                        visited[j] = True
                        stack.append(j)
            members = np.array(members, dtype=int)
            if members.size < min_size:
                boundary = []
                for i in members:
                    start, end = W.indptr[i], W.indptr[i + 1]
                    nbrs = W.indices[start:end]
                    nbr_labels = labels[nbrs]
                    nbr_labels = nbr_labels[nbr_labels != c]
                    if nbr_labels.size:
                        boundary.extend(list(nbr_labels))
                if boundary:
                    vals, cnts = np.unique(boundary, return_counts=True)
                    labels[members] = vals[np.argmax(cnts)]
    return labels

def _gene_feature_scores(raw_X, lognorm_X):
    raw = raw_X.toarray() if sp.issparse(raw_X) else np.asarray(raw_X, dtype=np.float64)
    logx = lognorm_X.toarray() if sp.issparse(lognorm_X) else np.asarray(lognorm_X, dtype=np.float64)
    raw_mean = raw.mean(axis=0)
    raw_var = raw.var(axis=0)
    log_var = logx.var(axis=0)
    raw_disp = raw_var / (raw_mean + 1e-8)
    raw_disp = np.log1p(raw_disp)
    raw_disp = (raw_disp - np.nanmedian(raw_disp)) / (np.nanmedian(np.abs(raw_disp - np.nanmedian(raw_disp))) + 1e-8)
    log_var = (log_var - np.nanmedian(log_var)) / (np.nanmedian(np.abs(log_var - np.nanmedian(log_var))) + 1e-8)
    ubiq = (raw_mean > np.quantile(raw_mean, 0.9)).astype(float)
    score = 0.6 * raw_disp + 0.4 * log_var - 0.25 * ubiq
    score = np.nan_to_num(score, nan=-np.inf, posinf=np.max(score[np.isfinite(score)]) if np.any(np.isfinite(score)) else 0.0, neginf=-np.inf)
    return score

def fit_spatial_clusters(adata: "anndata.AnnData", k: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    k = int(k)
    n = adata.n_obs

    a = adata.copy()
    a.X = a.X.astype(np.float32)

    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    lognorm = a.copy()
    gene_symbols = _gene_symbols(a)
    species = _species_of(adata)

    n_genes = a.shape[1]
    raw_X = adata.X
    try:
        feat_scores = _gene_feature_scores(raw_X, lognorm.X)
        n_hvg = int(min(3000, max(200, n_genes)))
        n_hvg = min(n_hvg, n_genes)
        if n_hvg < n_genes and n_hvg >= 20:
            top_idx = np.argsort(-feat_scores)[:n_hvg]
            a = a[:, top_idx].copy()
    except Exception:
        n_hvg = int(min(3000, max(200, n_genes)))
        if n_hvg < n_genes and n_hvg >= 50:
            try:
                sc.pp.highly_variable_genes(a, n_top_genes=n_hvg, flavor="seurat_v3" if n_genes > 500 else "seurat")
                if "highly_variable" in a.var:
                    a = a[:, a.var["highly_variable"]].copy()
            except Exception:
                pass

    sc.pp.scale(a, max_value=10)
    n_comps = _adaptive_pca_dims(n, a.shape[1], k)
    sc.tl.pca(a, n_comps=n_comps, random_state=seed)
    feats = np.asarray(a.obsm["X_pca"], dtype=np.float64)

    try:
        feats2 = np.asarray(apply_celltype_marker_prior(feats, gene_symbols, species, k, lognorm=lognorm), dtype=np.float64)
        if feats2.shape == feats.shape:
            feats = feats2
    except Exception:
        pass
    try:
        feats2 = np.asarray(apply_ppi_network_prior(feats, gene_symbols, species, lognorm=lognorm), dtype=np.float64)
        if feats2.shape == feats.shape:
            feats = feats2
    except Exception:
        pass
    try:
        feats2 = np.asarray(apply_brain_region_prior(feats, gene_symbols, species, lognorm=lognorm), dtype=np.float64)
        if feats2.shape == feats.shape:
            feats = feats2
    except Exception:
        pass
    assert feats.shape[0] == n, "a DataTask hook changed the number of cells"

    feats = _row_normalize_dense(feats)
    coords = _coords_from_adata(adata)
    W_sp = _adaptive_spatial_neighbors(coords, seed, n)

    neigh1 = _spatial_neighbor_summary(feats, W_sp, order=1)
    neigh2 = _graph_diffuse_features(feats, W_sp, steps=2)
    feats_mix = np.concatenate([feats, neigh1, neigh2], axis=1)
    feats_mix = _row_normalize_dense(feats_mix)

    a.obsm["_feats"] = feats_mix
    sc.pp.neighbors(a, n_neighbors=min(15, max(5, n - 1)), use_rep="_feats", random_state=seed)
    try:
        import squidpy as sq
        a.obsm["spatial"] = np.asarray(coords, dtype=np.float64)
        sq.gr.spatial_neighbors(a, coord_type="generic", n_neighs=min(8, max(4, n - 1)))
        conn = a.obsp["connectivities"].tocsr()
        sp_conn = a.obsp["spatial_connectivities"].tocsr()
        blended = (0.55 * conn + 0.45 * sp_conn).tocsr()
        blended.setdiag(0)
        blended.eliminate_zeros()
        a.obsp["connectivities"] = blended
    except Exception:
        a.obsp["connectivities"] = W_sp.copy()

    X = feats_mix
    candidates = []
    for rep in range(4):
        km = KMeans(n_clusters=k, random_state=seed + rep, n_init=10, max_iter=300)
        lab = km.fit_predict(X)
        candidates.append(lab)

    labels = None
    best_score = -np.inf
    for lab in candidates:
        lab = _hmrf_refine(X, W_sp, lab, k, seed=seed, max_iter=12)
        lab = _cleanup_small_components(lab, W_sp)
        if len(np.unique(lab)) != k:
            continue
        scv = _cluster_score(X, W_sp, lab, k)
        if scv > best_score:
            best_score = scv
            labels = lab

    if labels is None or len(np.unique(labels)) != k:
        labels = _res_search_leiden(a, k, seed)

    if labels is None or len(np.unique(labels)) != k:
        km = KMeans(n_clusters=k, random_state=seed, n_init=20, max_iter=500)
        labels = km.fit_predict(X)

    labels = np.asarray(labels).ravel().astype(int)
    labels = _safe_unique_labels(labels)
    if len(np.unique(labels)) != k:
        km = KMeans(n_clusters=k, random_state=seed, n_init=50, max_iter=500)
        labels = km.fit_predict(X).astype(int)
        labels = _safe_unique_labels(labels)

    assert labels.shape[0] == n, "label/obs length mismatch"
    assert len(np.unique(labels)) == k, "failed to produce exactly k clusters"
    return labels

### apply_celltype_marker_prior
def apply_celltype_marker_prior(features, gene_symbols, species, k, lognorm=None):
    """DataTask #1 placeholder (CellMarker2 brain markers). Baseline: exact no-op.

    Intended future use: build cell-type-signature scores from a marker->celltype
    membership matrix (species-matched) and append/blend them with `features` so
    domain boundaries follow cell-type composition. Prepared artifact lives at
    data/cellmarker2/processed/. Baseline reads nothing and returns features."""
    return features

### apply_ppi_network_prior
import os
import numpy as np

def apply_ppi_network_prior(features, gene_symbols, species, lognorm=None):
    """Append weak PPI-derived cell features from a species-matched BioGRID prior.

    The method is intentionally conservative:
    - casefold joins panel genes to the prepared BioGRID edge list
    - restricts the graph to panel genes only
    - uses a small number of degree-normalized propagation steps
    - appends a few compact, standardized summaries to the input features

    On any failure or empty overlap, returns features unchanged.
    """
    try:
        if features is None or lognorm is None or gene_symbols is None:
            return features

        X = features
        if not isinstance(X, np.ndarray) or X.ndim != 2 or X.shape[0] == 0:
            return features

        species = str(species).lower()
        if species not in {"human", "mouse"}:
            return features

        base_dir = os.path.join("data", "biogrid", "processed")
        edge_path = os.path.join(base_dir, f"ppi_edges_{species}.parquet")
        degree_path = os.path.join(base_dir, f"ppi_degree_{species}.parquet")
        if not (os.path.exists(edge_path) and os.path.exists(degree_path)):
            return features

        # Lazy imports: keep the hook self-contained and robust.
        import pandas as pd
        from scipy import sparse

        # Panel genes: uppercase/casefold join target.
        genes = np.asarray(gene_symbols, dtype=object)
        if genes.ndim != 1 or genes.size == 0:
            return features
        panel_keys = pd.Index([str(g).casefold() for g in genes])

        # Load prepared priors.
        edges = pd.read_parquet(edge_path, columns=["gene_a", "gene_b"])
        deg_df = pd.read_parquet(degree_path, columns=["gene", "degree"])

        if edges.empty:
            return features

        # Casefold join.
        a = edges["gene_a"].astype(str).str.casefold()
        b = edges["gene_b"].astype(str).str.casefold()
        panel_set = set(panel_keys)
        mask = a.isin(panel_set) & b.isin(panel_set)
        if not bool(mask.any()):
            return features

        a = a[mask].to_numpy()
        b = b[mask].to_numpy()

        # Map panel genes to indices.
        key_to_idx = {k: i for i, k in enumerate(panel_keys)}
        idx_a = np.fromiter((key_to_idx.get(x, -1) for x in a), dtype=np.int64, count=len(a))
        idx_b = np.fromiter((key_to_idx.get(x, -1) for x in b), dtype=np.int64, count=len(b))
        ok = (idx_a >= 0) & (idx_b >= 0) & (idx_a != idx_b)
        if not bool(np.any(ok)):
            return features
        idx_a = idx_a[ok]
        idx_b = idx_b[ok]

        n_genes = len(genes)
        # Build symmetric adjacency on panel genes.
        row = np.concatenate([idx_a, idx_b])
        col = np.concatenate([idx_b, idx_a])
        data = np.ones(row.shape[0], dtype=np.float32)
        A = sparse.coo_matrix((data, (row, col)), shape=(n_genes, n_genes), dtype=np.float32).tocsr()
        A.sum_duplicates()
        if A.nnz == 0:
            return features

        # Degree information, aligned to panel order; fallback to graph degree.
        deg_map = pd.Series(deg_df["degree"].to_numpy(), index=deg_df["gene"].astype(str).str.casefold())
        panel_deg = deg_map.reindex(panel_keys).to_numpy(dtype=np.float32)
        graph_deg = np.asarray(A.sum(axis=1)).ravel().astype(np.float32)
        panel_deg = np.where(np.isfinite(panel_deg) & (panel_deg > 0), panel_deg, graph_deg)
        panel_deg = np.where(panel_deg > 0, panel_deg, 1.0).astype(np.float32)

        # Row-normalized propagation with self-retention.
        inv_deg = 1.0 / np.maximum(graph_deg, 1.0)
        P = sparse.diags(inv_deg.astype(np.float32), format="csr") @ A
        alpha = 0.65
        I = sparse.identity(n_genes, dtype=np.float32, format="csr")
        M = ((1.0 - alpha) * I + alpha * P).tocsr()

        # Extract log-normalized panel expression matrix.
        try:
            Xg = lognorm.X
            if hasattr(Xg, "toarray"):
                Xg = Xg.toarray()
            else:
                Xg = np.asarray(Xg)
        except Exception:
            return features

        if Xg.ndim != 2 or Xg.shape[1] != n_genes:
            return features

        Xg = np.asarray(Xg, dtype=np.float32)
        if not np.isfinite(Xg).all():
            Xg = np.nan_to_num(Xg, copy=False)

        # Conservative propagation: one and two hops only.
        S1 = Xg @ M.T
        S2 = S1 @ M.T

        # Hubness-aware weighting: downweight very high-degree genes gently.
        hub_w = 1.0 / np.sqrt(panel_deg)
        hub_w = hub_w / np.median(hub_w)

        # Derive compact cell-level summaries.
        orig_energy = np.sqrt(np.mean(Xg * Xg, axis=1) + 1e-8)
        smooth_energy1 = np.sqrt(np.mean(S1 * S1, axis=1) + 1e-8)
        smooth_energy2 = np.sqrt(np.mean(S2 * S2, axis=1) + 1e-8)
        residual1 = np.sqrt(np.mean((Xg - S1) ** 2, axis=1) + 1e-8)
        residual2 = np.sqrt(np.mean((S1 - S2) ** 2, axis=1) + 1e-8)

        weighted_activity = (Xg * hub_w[None, :]).sum(axis=1)
        weighted_smooth1 = (S1 * hub_w[None, :]).sum(axis=1)
        weighted_smooth2 = (S2 * hub_w[None, :]).sum(axis=1)

        # First-vs-second hop contrast helps retain boundary sensitivity.
        hop_contrast = np.mean(np.abs(S1 - S2), axis=1)

        new_feats = np.column_stack([
            orig_energy,
            smooth_energy1,
            smooth_energy2,
            residual1,
            residual2,
            weighted_activity,
            weighted_smooth1,
            weighted_smooth2,
            hop_contrast,
        ]).astype(np.float32)

        # Robust standardization and small down-weighting to preserve baseline embedding.
        med = np.median(new_feats, axis=0, keepdims=True)
        mad = np.median(np.abs(new_feats - med), axis=0, keepdims=True)
        scale = 1.4826 * mad
        scale = np.where(scale > 1e-6, scale, np.std(new_feats, axis=0, keepdims=True) + 1e-6)
        new_feats = (new_feats - med) / scale
        new_feats = np.clip(new_feats, -6.0, 6.0) * 0.20

        if not np.isfinite(new_feats).all():
            return features

        out = np.concatenate([X, new_feats], axis=1)
        return out
    except Exception:
        return features

### apply_brain_region_prior
import json
from pathlib import Path

import numpy as np


def apply_brain_region_prior(features, gene_symbols, species, lognorm=None):
    """
    Append weak Human Protein Atlas brain-region signature features to an
    existing embedding. Robustly matches gene symbols case-insensitively and
    returns the input features unchanged on any failure.
    """
    try:
        if features is None or gene_symbols is None or lognorm is None or not hasattr(lognorm, "X"):
            return features

        feats = np.asarray(features)
        if feats.ndim != 2 or feats.shape[0] == 0:
            return features

        n_cells, _ = feats.shape
        n_genes = len(gene_symbols)
        if n_genes == 0:
            return features

        species_norm = str(species).lower() if species is not None else ""
        if species_norm not in {"human", "mouse"}:
            return features

        base = Path("/mnt/shared-workspace/tusoai/sdmbench_spatial_clustering_v5/data/hpa/processed")
        species_file = base / f"brain_region_nTPM_{species_norm}.npz"
        genes_file = base / f"genes_{species_norm}.json"
        regions_file = base / f"regions_{species_norm}.json"

        if not (species_file.exists() and genes_file.exists() and regions_file.exists()):
            return features

        import scipy.sparse as sp

        prior = sp.load_npz(species_file)
        with open(genes_file, "r") as f:
            prior_genes = json.load(f)
        with open(regions_file, "r") as f:
            prior_regions = json.load(f)

        if prior.shape[0] != len(prior_genes) or prior.shape[1] != len(prior_regions):
            return features

        panel_upper = np.asarray([str(g).upper() for g in gene_symbols], dtype=object)
        prior_upper = np.asarray([str(g).upper() for g in prior_genes], dtype=object)

        prior_index = {}
        for i, g in enumerate(prior_upper):
            if g not in prior_index:
                prior_index[g] = i

        panel_to_prior = np.array([prior_index.get(g, -1) for g in panel_upper], dtype=np.int64)
        shared_mask = panel_to_prior >= 0
        if shared_mask.sum() < 10:
            return features

        X = lognorm.X
        if X is None:
            return features
        if hasattr(X, "tocsr"):
            X = X.tocsr()
        else:
            X = np.asarray(X)

        if X.shape[0] != n_cells or X.shape[1] != n_genes:
            return features

        shared_panel_idx = np.flatnonzero(shared_mask)
        shared_prior_idx = panel_to_prior[shared_panel_idx]
        if shared_panel_idx.size == 0:
            return features

        prior_mat = prior[shared_prior_idx, :].astype(np.float32, copy=False)

        region_gene_counts = np.asarray((prior_mat > 0).sum(axis=0)).ravel()
        min_genes_per_region = max(5, int(np.ceil(0.01 * shared_panel_idx.size)))
        keep_regions = region_gene_counts >= min_genes_per_region
        if keep_regions.sum() < 2:
            return features

        prior_mat = prior_mat[:, keep_regions]
        if prior_mat.shape[1] == 0:
            return features

        prior_dense = prior_mat.toarray().astype(np.float32, copy=False)

        # Center each gene across regions to emphasize region-enriched deviations
        # rather than broad brain-wide abundance shared across all regions.
        gene_means = prior_dense.mean(axis=1, keepdims=True)
        centered = prior_dense - gene_means
        centered = np.maximum(centered, 0.0)

        # Normalize each region by its effective matched weight mass so that regions
        # with fewer retained genes remain comparable to denser signatures.
        weight_mass = centered.sum(axis=0, keepdims=True)
        if np.all(weight_mass <= 0):
            return features
        sig = centered / np.maximum(weight_mass, 1e-8)

        # Mild gene-specific weighting from the retained matched profile, but keep the
        # prior weak and stable across panels.
        gene_strength = np.asarray(prior_mat.sum(axis=1)).ravel().astype(np.float32, copy=False)
        gene_w = np.log1p(gene_strength)
        gene_w /= (gene_w.mean() + 1e-8)
        gene_w = np.clip(gene_w, 0.5, 2.0).astype(np.float32, copy=False)
        sig *= gene_w[:, None]
        sig /= np.maximum(sig.sum(axis=0, keepdims=True), 1e-8)

        X_shared = X[:, shared_panel_idx]
        if sp.issparse(X_shared):
            region_scores = X_shared @ sig
            region_scores = region_scores.toarray() if sp.issparse(region_scores) else np.asarray(region_scores)
        else:
            region_scores = np.asarray(X_shared, dtype=np.float32) @ sig

        if region_scores.ndim != 2 or region_scores.shape[0] != n_cells:
            return features

        region_scores = np.log1p(np.maximum(region_scores, 0.0))

        med = np.median(region_scores, axis=0, keepdims=True)
        mad = np.median(np.abs(region_scores - med), axis=0, keepdims=True)
        region_scores = (region_scores - med) / (1.4826 * mad + 1e-6)
        region_scores = np.clip(region_scores, -3.5, 3.5).astype(feats.dtype, copy=False)

        # Keep the prior a weak orthogonal signal.
        region_scores *= 0.20

        if region_scores.shape[0] != feats.shape[0]:
            return features

        return np.concatenate([feats, region_scores], axis=1)

    except Exception:
        return features
