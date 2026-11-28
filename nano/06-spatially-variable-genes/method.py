# TusoAI (OpenAI) SVG method -- convention (PRIMARY)
# extracted verbatim from tusoai_svg run history record with
# lineage=t1780714687_1024_TM1nuGtP56 accuracy=0.954359 runtime=3.275037985000381s
# (selection: complexity tie-break within min_improvement=0.01 close set;
#  this method produced scores_summary_tusoai.csv, mean Kendall tau 0.9261)
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree


def _build_symmetric_binary_knn_operator(coords, k=8, eps=1e-12):
    """
    Build symmetric kNN adjacency W (binary), then return normalized operator
    S = D^{-1/2} W D^{-1/2} as CSR.
    """
    coords = np.asarray(coords, dtype=float)
    n = coords.shape[0]
    if n <= 1:
        return sp.csr_matrix((n, n), dtype=np.float32)

    k_eff = int(min(k, max(1, n - 1)))

    tree = cKDTree(coords)
    # query includes self in first column
    _, nbrs = tree.query(coords, k=k_eff + 1)
    nbrs = np.asarray(nbrs, dtype=int)[:, 1:]  # (n, k_eff)

    rows = np.repeat(np.arange(n, dtype=int), k_eff)
    cols = nbrs.reshape(-1)

    # Directed binary adjacency
    W = sp.coo_matrix((np.ones(rows.shape[0], dtype=np.float32), (rows, cols)), shape=(n, n)).tocsr()

    # Symmetrize to enforce undirected binary edges
    W = (W + W.T).tocsr()
    if W.nnz > 0:
        W.data[:] = 1.0

    deg = np.asarray(W.sum(axis=1)).ravel().astype(np.float32)
    inv_sqrt_deg = 1.0 / np.sqrt(deg + eps)

    S = W.multiply(inv_sqrt_deg[:, None]).multiply(inv_sqrt_deg[None, :]).tocsr()
    return S


def score_spatial_variability(adata):
    """Score every gene for spatial variability (higher = more spatially variable)."""
    feature_id = np.asarray(adata.var["feature_id"]).astype(str)
    n_genes = int(getattr(adata, "n_vars", len(feature_id)))
    if n_genes == 0:
        return pd.DataFrame({"feature_id": feature_id, "pred_spatial_var_score": np.zeros(0, dtype=float)})

    n_spots = int(getattr(adata, "n_obs", 0))
    if n_spots < 3:
        return pd.DataFrame({"feature_id": feature_id, "pred_spatial_var_score": np.zeros(n_genes, dtype=float)})

    coords = adata.obsm.get("spatial", None)
    if coords is None:
        return pd.DataFrame({"feature_id": feature_id, "pred_spatial_var_score": np.zeros(n_genes, dtype=float)})
    coords = np.asarray(coords, dtype=float)

    # Spatial operator: sharp symmetric binary kNN with degree normalization
    S = _build_symmetric_binary_knn_operator(coords, k=8)
    S = S.astype(np.float32, copy=False)

    # Expression matrix
    layers = getattr(adata, "layers", {})
    expr_type = None
    if "counts" in layers:
        X = layers["counts"]
        expr_type = "counts"
    elif "raw_counts" in layers:
        X = layers["raw_counts"]
        expr_type = "counts"
    elif "normalized" in layers:
        X = layers["normalized"]
        expr_type = "normalized"
    else:
        X = adata.X
        expr_type = "other"

    is_sparse = sp.issparse(X)

    scores = np.zeros(n_genes, dtype=np.float32)
    eps = 1e-8
    batch_size = 384  # slightly larger for fewer matmuls; still safe for typical sizes

    for start in range(0, n_genes, batch_size):
        end = min(n_genes, start + batch_size)

        if is_sparse:
            y = X[:, start:end].toarray()
        else:
            y = np.asarray(X[:, start:end])

        y = y.astype(np.float32, copy=False)

        # Layer-aware transform: log1p for counts, leave normalized/other unchanged
        if expr_type == "counts":
            y = np.log1p(y, dtype=np.float32)

        # Center per gene
        r = y - y.mean(axis=0, keepdims=True)

        denom = (r * r).sum(axis=0)  # z^T z
        good = denom > (eps * float(n_spots))
        if not np.any(good):
            continue

        # 1-hop: r^T S r / r^T r
        Sr = S.dot(r)  # (n_spots, batch_genes)
        num1 = (r * Sr).sum(axis=0)

        # 2-hop: r^T S^2 r / r^T r = ||S r||^2 / r^T r (S symmetric)
        num2 = (Sr * Sr).sum(axis=0)

        ratio1 = np.zeros(end - start, dtype=np.float32)
        ratio2 = np.zeros(end - start, dtype=np.float32)
        ratio1[good] = (num1[good] / denom[good]).astype(np.float32)
        ratio2[good] = (num2[good] / denom[good]).astype(np.float32)

        # Max-magnitude fusion tends to sharpen rank ordering for Kendall
        scores[start:end] = np.maximum(np.abs(ratio1), np.abs(ratio2))

    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
    return pd.DataFrame({"feature_id": feature_id, "pred_spatial_var_score": scores.astype(float, copy=False)})

