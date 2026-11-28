import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import KNeighborsRegressor


def _as_csr(x):
    if sp.issparse(x):
        return x.tocsr()
    return sp.csr_matrix(x)


def _row_normalize_log1p(x):
    x = x.tocsr().astype(np.float32)
    lib = np.asarray(x.sum(axis=1)).ravel()
    scale = np.divide(1e4, np.maximum(lib, 1e-8), dtype=np.float32)
    x = x.multiply(scale[:, None])
    x.data = np.log1p(x.data)
    return x


def _col_variance_sparse(x):
    x = x.tocsr().astype(np.float32)
    mean = np.asarray(x.mean(axis=0)).ravel()
    mean_sq = np.asarray(x.power(2).mean(axis=0)).ravel()
    return np.asarray(mean_sq - mean * mean, dtype=np.float32)


def _ridge_fit_predict(Xtr, Ytr, Xte, alpha=10.0):
    Xtr = np.asarray(Xtr, dtype=np.float64)
    Ytr = np.asarray(Ytr, dtype=np.float64)
    Xte = np.asarray(Xte, dtype=np.float64)

    x_mean = Xtr.mean(axis=0, keepdims=True)
    y_mean = Ytr.mean(axis=0, keepdims=True)
    Xc = Xtr - x_mean
    Yc = Ytr - y_mean
    d = Xc.shape[1]
    XtX = Xc.T @ Xc
    XtX.flat[:: d + 1] += alpha
    coef = np.linalg.solve(XtX, Xc.T @ Yc)
    return (Xte - x_mean) @ coef + y_mean


def _knn_fit_predict(Xtr, Ytr, Xte, n_neighbors=25):
    n_neighbors = int(max(1, min(n_neighbors, Xtr.shape[0])))
    knn = KNeighborsRegressor(
        n_neighbors=n_neighbors,
        weights="distance",
        metric="minkowski",
        p=2,
        algorithm="auto",
        n_jobs=1,
    )
    knn.fit(np.asarray(Xtr, dtype=np.float32), np.asarray(Ytr, dtype=np.float32))
    return knn.predict(np.asarray(Xte, dtype=np.float32))


def predict_atac(train_rna, train_atac, test_rna):
    train_rna = _as_csr(train_rna).astype(np.float32)
    train_atac = _as_csr(train_atac).astype(np.float32)
    test_rna = _as_csr(test_rna).astype(np.float32)

    n_train, n_genes = train_rna.shape
    n_test, _ = test_rna.shape
    n_peaks = train_atac.shape[1]

    rna_all = sp.vstack([_row_normalize_log1p(train_rna), _row_normalize_log1p(test_rna)]).tocsr()

    gene_var = _col_variance_sparse(train_rna)
    hvg_n = min(n_genes, max(512, min(2500, n_genes // 2)))
    hvg_idx = np.argsort(-gene_var, kind="mergesort")[:hvg_n]
    rna_hvg = rna_all[:, hvg_idx]

    n_comp_global = min(48, max(2, min(n_train - 1, n_genes - 1)))
    n_comp_hvg = min(24, max(2, min(n_train - 1, hvg_n - 1)))
    n_comp_target = min(48, max(2, min(n_train - 1, n_peaks - 1)))

    svd_global = TruncatedSVD(n_components=n_comp_global, random_state=0)
    Xg = svd_global.fit_transform(rna_all)

    svd_hvg = TruncatedSVD(n_components=n_comp_hvg, random_state=0)
    Xh = svd_hvg.fit_transform(rna_hvg)

    X = np.concatenate([Xg, 0.75 * Xh], axis=1).astype(np.float32, copy=False)
    Xtr = X[:n_train]
    Xte = X[n_train:]

    atac_log = np.log1p(train_atac.toarray().astype(np.float32, copy=False))
    peak_mean = atac_log.mean(axis=0, keepdims=True)

    svd_atac = TruncatedSVD(n_components=n_comp_target, random_state=0)
    Y = svd_atac.fit_transform(atac_log - peak_mean).astype(np.float32, copy=False)

    knn_preds = []
    for k in (15, 25, 40):
        knn_preds.append(_knn_fit_predict(Xtr, Y, Xte, n_neighbors=k))
    pred_knn = np.mean(knn_preds, axis=0)

    pred_ridge = _ridge_fit_predict(Xtr, Y, Xte, alpha=12.0)
    pred_latent = 0.7 * pred_knn + 0.3 * pred_ridge

    pred_log = pred_latent @ svd_atac.components_ + peak_mean
    pred = np.expm1(pred_log)
    pred = np.asarray(pred, dtype=np.float32)
    pred[~np.isfinite(pred)] = 0.0
    pred[pred < 0] = 0.0
    return pred
