from __future__ import annotations
from typing import Optional, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler, StandardScaler, normalize

from .heads import EMB_COLS, HeadConfig


def _apply_scaler(X_train: np.ndarray, X_all: np.ndarray, cfg: HeadConfig
                  ) -> Tuple[np.ndarray, np.ndarray]:

    if cfg.scaler == 'robust_25_75':
        sc = RobustScaler(quantile_range=(25, 75)).fit(X_train)
        return (sc.transform(X_train).astype(np.float32),
                sc.transform(X_all).astype(np.float32))
    elif cfg.scaler == 'standard':
        sc = StandardScaler().fit(X_train)
        scale = np.where(sc.scale_ > 0, sc.scale_, 1.0)
        return (((X_train - sc.mean_) / scale).astype(np.float32),
                ((X_all - sc.mean_) / scale).astype(np.float32))
    elif cfg.scaler == 'none':
        return X_train.astype(np.float32), X_all.astype(np.float32)
    raise ValueError(f"Unknown scaler: {cfg.scaler}")


def _apply_emb_weight(X: np.ndarray, cfg: HeadConfig) -> np.ndarray:

    w = float(cfg.emb_weight)
    if EMB_COLS <= 0 or w == 1.0:
        return X
    return np.concatenate([X[:, :-EMB_COLS], X[:, -EMB_COLS:] * np.float32(w)], axis=1)


def _zs(M: np.ndarray) -> np.ndarray:
    m = M.mean(axis=0, keepdims=True)
    s = M.std(axis=0, keepdims=True) + 1e-8
    return (M - m) / s


def _fit_ridge(X_train: np.ndarray, Y_train: np.ndarray, cfg: HeadConfig):

    if cfg.y_standardize:
        sy = StandardScaler().fit(Y_train)
        Y_target = sy.transform(Y_train)
    else:
        sy = None
        Y_target = Y_train

    if cfg.ridge_estimator == 'ridge_fixed':
        r = Ridge(alpha=cfg.ridge_fixed_alpha, random_state=1, fit_intercept=True)
    elif cfg.ridge_estimator == 'ridgecv':
        r = RidgeCV(alphas=list(cfg.ridge_alphas))
    else:
        raise ValueError(f"Unknown ridge_estimator: {cfg.ridge_estimator}")

    r.fit(X_train, Y_target)
    return r, sy


def _predict_ridge(r, sy, X_all: np.ndarray) -> np.ndarray:
    Y_pred = r.predict(X_all)
    if sy is not None:
        Y_pred = sy.inverse_transform(Y_pred)
    return Y_pred


def _feature_weights(X_train: np.ndarray, Y_train: np.ndarray,
                     cfg: HeadConfig) -> Optional[np.ndarray]:


    if cfg.knn_feat_weight == 'none':
        return None
    if cfg.knn_feat_weight != 'target_corr':
        raise ValueError(f"Unknown knn_feat_weight: {cfg.knn_feat_weight!r}")
    if min(Y_train.shape) < 2:
        return None
    k = int(min(cfg.knn_feat_rank, min(Y_train.shape) - 1))
    sv = TruncatedSVD(n_components=k, random_state=0).fit(Y_train)
    Yr = Y_train @ sv.components_.T
    Xc = X_train - X_train.mean(axis=0, keepdims=True)
    Yc = Yr - Yr.mean(axis=0, keepdims=True)
    xs = np.sqrt((Xc ** 2).sum(axis=0)) + 1e-12
    ys = np.sqrt((Yc ** 2).sum(axis=0)) + 1e-12
    C = (Xc.T @ Yc) / xs[:, None] / ys[None, :]
    wf = np.sqrt((C ** 2).sum(axis=1))
    wf = wf / (wf.mean() + 1e-12)
    return (wf ** cfg.knn_feat_pow).astype(np.float32)


def _knn_arm(X_train: np.ndarray, X_pred: np.ndarray, Y_train: np.ndarray,
             cfg: HeadConfig) -> np.ndarray:

    wf = _feature_weights(X_train, Y_train, cfg)
    if wf is not None:
        X_train = X_train * wf[None, :]
        X_pred = X_pred * wf[None, :]

    if cfg.knn_metric == 'cosine':
        Xtr_n = normalize(X_train, axis=1)
        Xpr_n = normalize(X_pred, axis=1)
    else:
        Xtr_n, Xpr_n = X_train, X_pred

    n_train = len(X_train)
    K_eff = min(cfg.knn_K, n_train)

    K_query = min(n_train, K_eff + (32 if cfg.knn_tie_break == 'expand' else 0))
    nn = NearestNeighbors(n_neighbors=K_query, metric=cfg.knn_metric).fit(Xtr_n)
    d, idx = nn.kneighbors(Xpr_n)

    d_k = d[:, K_eff - 1][:, None]
    if cfg.knn_tie_break == 'expand':


        mask = d <= (d_k + 1e-6 * np.maximum(d_k, 1.0))
    elif cfg.knn_tie_break == 'none':
        mask = np.zeros_like(d, dtype=bool)
        mask[:, :K_eff] = True
    else:
        raise ValueError(f"Unknown knn_tie_break: {cfg.knn_tie_break!r}")

    if cfg.knn_adaptive_bw == 'none':
        w = np.exp(-cfg.knn_tau * d)
    elif cfg.knn_adaptive_bw == 'mean':


        cnt = np.maximum(mask.sum(axis=1, keepdims=True), 1)
        scale = np.where(mask, d, 0.0).sum(axis=1, keepdims=True) / cnt
        scale = np.maximum(scale, 1e-8)
        scale = scale / max(float(np.median(scale)), 1e-8)
        w = np.exp(-cfg.knn_tau * (d / scale))
    else:
        raise ValueError(f"Unknown knn_adaptive_bw: {cfg.knn_adaptive_bw!r}")

    w = np.where(mask, w, 0.0)
    w = w / (w.sum(axis=1, keepdims=True) + 1e-12)
    return np.einsum("nk,nkp->np", w, Y_train[idx])


def _fit_binary_ridge(X_train, X_pred, Y_train, cfg: HeadConfig) -> np.ndarray:

    Y_bin = np.zeros_like(Y_train)
    p = cfg.top_p / 100.0
    for j in range(Y_train.shape[1]):
        col = Y_train[:, j]
        if cfg.signed_binary:
            thr = np.quantile(np.abs(col), 1 - p)
            Y_bin[:, j] = (np.abs(col) >= thr).astype(np.float32) * np.sign(col)
        else:
            thr = np.quantile(col, 1 - p)
            Y_bin[:, j] = (col >= thr).astype(np.float32)
    r = RidgeCV(alphas=list(cfg.bin_ridge_alphas)).fit(X_train, Y_bin)
    return r.predict(X_pred)


def _blend(Y_r, Y_k, Y_b, weights, z: bool) -> np.ndarray:
    wr, wk, wb = weights
    if wr > 0 and wk == 0 and wb == 0:
        return Y_r
    parts = []
    for w, Y in ((wr, Y_r), (wk, Y_k), (wb, Y_b)):
        if Y is not None:
            parts.append(w * (_zs(Y) if z else Y))
    return sum(parts)


def head_predict(E_full: np.ndarray,
                 train_idx: np.ndarray,
                 Y_train: np.ndarray,
                 cfg: HeadConfig,
                 test_idx: np.ndarray = None) -> np.ndarray:


    Xtr, Xal = _apply_scaler(E_full[train_idx], E_full, cfg)
    Xtr = _apply_emb_weight(Xtr, cfg)
    Xal = _apply_emb_weight(Xal, cfg)
    Xpred = Xal[test_idx] if test_idx is not None else Xal


    if cfg.target_shape == 'raw_delta':
        Y_target = Y_train.astype(np.float32)
        pert_mean = np.zeros(Y_train.shape[1], dtype=np.float32)
    elif cfg.target_shape == 'residual_pert_mean':
        pert_mean = Y_train.mean(axis=0).astype(np.float32)
        Y_target = (Y_train - pert_mean[None, :]).astype(np.float32)
    else:
        raise ValueError(f"Unknown target_shape: {cfg.target_shape}")


    wr, wk, wb = cfg.weights
    Y_r = _predict_ridge(*_fit_ridge(Xtr, Y_target, cfg), Xpred) if wr > 0 else None
    Y_k = _knn_arm(Xtr, Xpred, Y_target, cfg) if wk > 0 else None
    Y_b = _fit_binary_ridge(Xtr, Xpred, Y_target, cfg) if wb > 0 else None
    Y_pred = _blend(Y_r, Y_k, Y_b, (wr, wk, wb), cfg.y_z_score_arms)


    lam = float(cfg.shrink)
    if cfg.target_shape == 'residual_pert_mean':
        if cfg.y_z_score_arms:


            per_col_std_tr = (lam * Y_target.std(axis=0, keepdims=True)) + 1e-8
            per_col_std_pr = Y_pred.std(axis=0, keepdims=True) + 1e-8
            Y_pred = Y_pred * (per_col_std_tr / per_col_std_pr)
            per_col_mean_tr = Y_target.mean(axis=0, keepdims=True)
            Y_pred = Y_pred - Y_pred.mean(axis=0, keepdims=True) + per_col_mean_tr
        elif lam != 1.0:
            Y_pred = Y_pred * lam
        Y_out = Y_pred + pert_mean[None, :]
    else:
        Y_out = Y_pred if lam == 1.0 else Y_pred * lam
    return Y_out
