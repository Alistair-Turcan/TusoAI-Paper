import numpy as np
import scipy.sparse as sps

def _l1_log_scale(rna_csr, scale: float = 1e4, eps: float = 1e-8):
    rna_csr = sps.csr_matrix(rna_csr)
    libsize = np.asarray(rna_csr.sum(axis=1)).reshape(-1) + eps
    inv = (scale / libsize).astype(np.float64)
    rna_csr = rna_csr.multiply(inv[:, None])
    rna_csr.data = np.log1p(rna_csr.data.astype(np.float64, copy=False))
    return rna_csr

def _svd_lsi_sparse(X: sps.spmatrix, n_comps: int, seed: int = 0):
    X = sps.csr_matrix(X)
    n_comps = int(n_comps)
    if X.shape[0] <= 1 or X.shape[1] <= 1:
        n_cells = X.shape[0]
        d = max(2, min(10, X.shape[1] if X.shape[1] > 0 else 2))
        out = np.zeros((n_cells, d), dtype=np.float64)
        rng = np.random.RandomState(seed)
        out += 1e-6 * rng.randn(n_cells, d)
        return out

    n_comps = max(2, n_comps)
    n_comps = min(n_comps, max(2, min(X.shape) - 1))
    try:
        from sklearn.decomposition import TruncatedSVD
        svd = TruncatedSVD(
            n_components=n_comps,
            random_state=seed,
            algorithm="randomized",
        )
        return svd.fit_transform(X)
    except Exception:
        import scipy.sparse.linalg as spla
        try:
            U, s, VT = spla.svds(X, k=n_comps, return_singular_vectors=True, random_state=seed)
            idx = np.argsort(s)[::-1]
            U = U[:, idx]
            s = s[idx]
            return U * s
        except Exception:
            if X.shape[0] * X.shape[1] <= 2_000_000:
                return _svd_dense_fallback(X.toarray(), n_comps=n_comps, seed=seed)
            n_cells = X.shape[0]
            out = np.zeros((n_cells, n_comps), dtype=np.float64)
            rng = np.random.RandomState(seed)
            out += 1e-6 * rng.randn(n_cells, n_comps)
            return out

def _svd_dense_fallback(X: np.ndarray, n_comps: int, seed: int = 0):
    n_comps = int(n_comps)
    try:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=n_comps, svd_solver="randomized", random_state=seed)
        return pca.fit_transform(X)
    except Exception:
        import scipy.linalg as la
        U, S, _ = la.svd(X, full_matrices=False)
        U = U[:, :n_comps]
        S = S[:n_comps]
        return U * S

def _zscore_rows_cols(X: np.ndarray, eps: float = 1e-8):
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    return (X - mu) / (sd + eps)

def _tfidf_sparse_inplace_bin_counts(binned_counts: sps.spmatrix, eps: float = 1e-8):
    """
    binned_counts: sparse counts (n_cells x n_bins)
    returns TF-IDF transformed sparse matrix (still CSR).
    """
    X = sps.csr_matrix(binned_counts, dtype=np.float64)  # ensure CSR for .indices/.indptr

    n_cells, n_bins = X.shape
    if n_cells == 0 or n_bins == 0 or X.nnz == 0:
        return X

    row_sum = np.asarray(X.sum(axis=1)).reshape(-1) + eps  # (n_cells,)
    inv = 1.0 / row_sum
    X = X.multiply(inv[:, None]).tocsr()  # keep CSR after multiply

    nz = (X.data > 0).astype(np.int8, copy=False)
    # Now X is CSR, so indices/indptr exist
    sign_act = sps.csr_matrix((nz, X.indices, X.indptr), shape=X.shape)
    df = np.asarray(sign_act.sum(axis=0)).reshape(-1).astype(np.float64)  # (n_bins,)
    idf = np.log1p(n_cells / (df + eps)).astype(np.float64)  # (n_bins,)

    X = X.multiply(idf[None, :]).tocsr()
    X.data = np.log1p(X.data.astype(np.float64, copy=False))
    return X.tocsr()

def _atac_bin_tfidf_sparse(atac_csr: sps.spmatrix, seed: int = 0, n_bins: int = 256, eps: float = 1e-8):
    """
    Deterministically bin-hashes peak columns into n_bins and computes sparse TF-IDF
    without densifying toarray().
    """
    atac_csr = sps.csr_matrix(atac_csr)
    n_cells, n_peaks = atac_csr.shape
    if n_peaks == 0 or n_bins <= 1:
        return sps.csr_matrix((n_cells, max(2, int(n_bins))), dtype=np.float64)

    n_bins = int(max(2, n_bins))

    cols = np.arange(n_peaks, dtype=np.uint64)
    z = cols + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    bin_id = (z % np.uint64(n_bins)).astype(np.int64)

    coo = atac_csr.tocoo(copy=False)
    new_cols = bin_id[coo.col]

    binned = sps.coo_matrix(
        (coo.data.astype(np.float64, copy=False), (coo.row, new_cols)),
        shape=(n_cells, n_bins),
    ).tocsr()

    return _tfidf_sparse_inplace_bin_counts(binned, eps=eps)

def _harmony(joint: np.ndarray, batch: np.ndarray, seed: int = 0) -> np.ndarray:
    try:
        import harmonypy as hm  # type: ignore
        batch = np.asarray(batch)
        meta_data = {"batch": batch}
        Z = joint.T
        ho = hm.run_harmony(Z, meta_data, ["batch"], random_state=seed)
        Zcorr = np.asarray(ho.Z_corr)
        if Zcorr.ndim != 2:
            raise ValueError("Harmony output is not 2D")
        if Zcorr.shape[0] == joint.shape[0]:
            return Zcorr.astype(np.float64, copy=False)
        if Zcorr.shape[1] == joint.shape[0]:
            return Zcorr.T.astype(np.float64, copy=False)
    except Exception:
        pass
    return joint

def _robust_batch_center_scale(emb: np.ndarray, batch: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    out = emb.copy()
    batch = np.asarray(batch)
    for lab in np.unique(batch):
        idx = batch == lab
        if not np.any(idx):
            continue
        Xb = out[idx]
        mu = Xb.mean(axis=0, keepdims=True)
        sd = Xb.std(axis=0, keepdims=True)
        sd = np.maximum(sd, eps)
        out[idx] = (Xb - mu) / sd
    return out

def _center_by_batch(emb: np.ndarray, batch: np.ndarray) -> np.ndarray:
    out = emb.copy()
    batch = np.asarray(batch)
    for lab in np.unique(batch):
        idx = batch == lab
        if not np.any(idx):
            continue
        mu = out[idx].mean(axis=0, keepdims=True)
        out[idx] = out[idx] - mu
    return out

def _l2_normalize_rows(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    sd = np.sqrt((X * X).sum(axis=1, keepdims=True))
    return X / (sd + eps)

def _ridge_fit(A: np.ndarray, B: np.ndarray, reg: float) -> np.ndarray:
    p = A.shape[1]
    AtA = A.T @ A
    AtB = A.T @ B
    return np.linalg.solve(AtA + reg * np.eye(p, dtype=AtA.dtype), AtB)

def _batch_balanced_diffusion(emb: np.ndarray, batch: np.ndarray, k: int = 20, max_chunk: int = 512):
    """
    One-step diffusion with batch-balanced neighbor selection.
    Uses cosine similarity in the current embedding space.
    """
    X = np.ascontiguousarray(emb, dtype=np.float64)
    X = _l2_normalize_rows(X)

    batch = np.asarray(batch)
    labs, counts = np.unique(batch, return_counts=True)
    n_batches = labs.size
    if n_batches <= 1:
        return emb

    n = X.shape[0]
    k = int(max(5, min(int(k), n - 1))) if n > 1 else 2

    # quota per batch: allow up to roughly ceil(k / n_batches) from each batch,
    # but still permit more from a large batch if others are too small.
    per = int(np.ceil(k / n_batches))
    max_take_total = int(k)

    out = np.zeros_like(X)
    # Deterministic chunking
    for start in range(0, n, max_chunk):
        end = min(n, start + max_chunk)
        Xi = X[start:end]  # (m, d)
        # cosine sim = Xi @ X.T
        S = Xi @ X.T  # (m, n)

        # exclude self
        if end - start == n:
            np.fill_diagonal(S, -np.inf)
        else:
            # self indices only for diagonal elements that exist
            for ii in range(start, end):
                S[ii - start, ii] = -np.inf

        # take more candidates then enforce batch quotas
        kk = min(max_take_total * 3, n - 1)
        # partial top-k for speed; deterministic for same S
        if kk < 1:
            kk = k
        cand_idx = np.argpartition(S, -kk, axis=1)[:, -kk:]  # (m, kk)
        cand_sim = np.take_along_axis(S, cand_idx, axis=1)  # (m, kk)

        m = end - start
        chosen = np.empty((m, k), dtype=np.int64)
        for i in range(m):
            bi = batch[start + i]
            # Sort candidates by similarity descending
            order = np.argsort(cand_sim[i])[::-1]
            idxs = cand_idx[i, order]
            sims = cand_sim[i, order]

            taken = 0
            per_batch_used = {lab: 0 for lab in labs.tolist()}
            selected = []

            # Softly ensure cross-batch coverage by taking best from each batch up to quota.
            for idx, sim in zip(idxs, sims):
                lb = batch[idx]
                # always skip very low similarity if all are low
                if not np.isfinite(sim):
                    continue
                if per_batch_used[lb] >= per:
                    continue
                selected.append(idx)
                per_batch_used[lb] += 1
                taken += 1
                if taken >= max_take_total:
                    break

            # If quotas too restrictive (rare), fill remaining with top candidates regardless of batch.
            if len(selected) < k:
                for idx in idxs:
                    if len(selected) >= k:
                        break
                    # avoid duplicates
                    if idx in set(selected):
                        continue
                    selected.append(idx)

            if len(selected) < k:
                # final safety: pad with self neighbors (first chosen) deterministically
                while len(selected) < k:
                    selected.append(selected[0])

            chosen[i, :] = np.array(selected[:k], dtype=np.int64)

        # diffusion: weighted average by similarity (ReLU)
        # Compute weights
        Wsim = (X[chosen.reshape(-1)]).reshape(m, k, -1)  # not used; keep below
        # weights from dot-product similarity using normalized X
        # We can recompute similarity to avoid storing S for selected indices.
        Xi_sel = X[chosen.reshape(-1)].reshape(m, k, X.shape[1])
        # similarity between Xi (normalized) and neighbor vectors
        sims_sel = np.einsum('md,mkd->mk', X[start:end], Xi_sel)
        sims_sel = np.maximum(sims_sel, 0.0)
        denom = sims_sel.sum(axis=1, keepdims=True) + 1e-12
        sims_sel = sims_sel / denom  # (m, k)

        out[start:end] = np.einsum('mk,mkd->md', sims_sel, Xi_sel)

    # combine with original (residual) to preserve structure
    out = 0.7 * emb + 0.3 * out
    return out

def integrate(rna: sps.spmatrix, atac: sps.spmatrix, batch: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)

    rna = sps.csr_matrix(rna)
    atac = sps.csr_matrix(atac)
    batch = np.asarray(batch)
    n_cells = rna.shape[0]

    Zr = _l1_log_scale(rna)
    n_rna_pc = min(30, max(8, int(min(25, rna.shape[1] - 1))))
    n_rna_pc = int(max(2, n_rna_pc))
    rna_lsi = _svd_lsi_sparse(Zr, n_comps=n_rna_pc, seed=seed + 11)
    rna_lsi = _zscore_rows_cols(rna_lsi)

    if int(np.unique(batch).size) >= 2:
        rna_lsi = _robust_batch_center_scale(rna_lsi, batch=batch)

    rna_pc_corr = _harmony(rna_lsi, batch, seed=seed)
    rna_pc_corr = _zscore_rows_cols(rna_pc_corr)
    rnaN = _l2_normalize_rows(rna_pc_corr)

    n_atac_bins = 256
    atac_tfidf = _atac_bin_tfidf_sparse(atac, seed=seed, n_bins=n_atac_bins, eps=1e-8)
    n_atac_pc = min(30, max(8, int(min(25, atac_tfidf.shape[1] - 1))))
    n_atac_pc = int(max(2, n_atac_pc))

    atac_pc = _svd_lsi_sparse(atac_tfidf, n_comps=n_atac_pc, seed=seed + 7)
    atacN = _l2_normalize_rows(_zscore_rows_cols(atac_pc))

    atacN_center = _center_by_batch(atacN, batch=batch) if int(np.unique(batch).size) >= 1 else atacN
    rnaN_center = _center_by_batch(rnaN, batch=batch) if int(np.unique(batch).size) >= 1 else rnaN

    reg = 1e-2 * float(np.median(np.var(atacN_center, axis=0)) + 1e-8)
    W = _ridge_fit(atacN_center, rnaN_center, reg=reg)

    atac_aligned_center = atacN_center @ W
    atac_aligned = atac_aligned_center + (rnaN - rnaN_center)
    resid = _zscore_rows_cols(atac_aligned - rnaN)

    d_rna = rna_pc_corr.shape[1]
    d_atac = resid.shape[1]
    d_joint = int(max(2, min(30, (d_rna + d_atac) // 2)))
    joint = np.hstack([rna_pc_corr, 0.5 * resid]).astype(np.float64, copy=False)
    if joint.shape[1] > d_joint:
        joint = joint[:, :d_joint]

    emb = _harmony(joint, batch, seed=seed + 3)

    if int(np.unique(batch).size) >= 2:
        emb = _robust_batch_center_scale(emb, batch)

    emb = np.ascontiguousarray(emb, dtype=np.float64)
    emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)

    # Neighborhood batch balancing diffusion step (aim: reduce dataset-dominated kNN neighborhoods)
    emb = _batch_balanced_diffusion(emb, batch=batch, k=20, max_chunk=512)
    emb = _zscore_rows_cols(emb)
    if int(np.unique(batch).size) >= 2:
        emb = _robust_batch_center_scale(emb, batch)

    if emb.shape[0] != n_cells:
        if emb.shape[1] == n_cells:
            emb = emb.T
        else:
            emb = emb[:n_cells, :]

    if emb.shape[1] < 2:
        emb = np.hstack([emb, rng.randn(n_cells, 2 - emb.shape[1]).astype(np.float64) * 1e-6])

    emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)

    # Keep stable output dimensionality
    if emb.shape[1] > 30:
        emb = emb[:, :30]

    # Safety: ensure non-degenerate variance per column
    col_sd = emb.std(axis=0)
    if np.any(col_sd < 1e-12):
        emb = emb + (rng.randn(*emb.shape).astype(np.float64) * 1e-6)

    emb = np.ascontiguousarray(emb, dtype=np.float64)
    return emb
