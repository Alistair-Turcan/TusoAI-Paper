from __future__ import annotations

from anndata import AnnData
import numpy as np
import scipy.sparse as sp
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
import scanpy as sc


def _res_search_leiden(adata, target_k, seed, res_lo=0.05, res_hi=3.0, n_iter=28):
    """Bisection resolution search for Leiden to land on exactly target_k clusters.
    Returns the label array if exact-k is achieved, else None."""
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
    return None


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

def fit_spatial_clusters(adata: AnnData, k: int, seed: int) -> np.ndarray:
    k = int(k)
    n = adata.n_obs

    a = adata.copy()
    a.X = a.X.astype(np.float32)

    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    lognorm = a.copy()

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
