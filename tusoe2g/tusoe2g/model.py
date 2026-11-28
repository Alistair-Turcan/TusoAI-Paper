"""TusoE2G model — lifted verbatim from the delivered pgboost_final_method notebook.

Pipeline inside one leave-one-chromosome-out fold:
  0. labels binarised, feature matrix cast to float32 with non-finite values -> 0
  1. column roles inferred (grouping column, distance column, membership indicators)
  2. scale_pos_weight = n_neg / n_pos
  3. three XGBoost models (seeds 511/512/513), early stopping on a stratified 20%
     split, each retrained on the full fold for best_iter rounds, combined by
     element-wise median
  4. four L2 logistic regressions on correlation-ranked feature subsets, averaged
  5. logit blend 0.7 XGB + 0.3 linear, then leave-one-stratum-out Platt calibration

On this dataset the inferred grouping column is `closest_tss` (binary), the distance
column is `re2g_epimap_tss_proximity`, and no membership indicators are selected.
"""
from typing import List

import numpy as np
import pandas as pd
import xgboost as xgb


def _binarize_labels(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    y_safe = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)

    finite_mask = np.isfinite(y)
    finite_vals = y[finite_mask]
    if finite_vals.size > 0:
        uniq = np.unique(finite_vals)
        if uniq.size == 2:
            lo = float(np.min(uniq))
            hi = float(np.max(uniq))
            if hi != lo:
                thr = 0.5 * (lo + hi)
                return (y_safe > thr).astype(np.float32)

    return (y_safe > 0.0).astype(np.float32)


def _clip_proba(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(p, eps, 1.0 - eps)


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = _clip_proba(p, eps=eps)
    return np.log(p) - np.log1p(-p)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z)
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    expz = np.exp(z[~pos])
    out[~pos] = expz / (1.0 + expz)
    return out


def _platt_scale_fit(logit_x: np.ndarray, y01: np.ndarray, max_iter: int = 50, tol: float = 1e-7):
    x = np.asarray(logit_x, dtype=np.float64)
    y = np.asarray(y01, dtype=np.float64)

    if y.size == 0 or np.all(y <= 0.0) or np.all(y >= 1.0):
        return 1.0, 0.0

    a, b = 1.0, 0.0

    for _ in range(max_iter):
        z = a * x + b
        p = _sigmoid(z)
        r = p - y

        g_a = np.sum(r * x)
        g_b = np.sum(r)

        w = p * (1.0 - p)
        H_aa = np.sum(w * x * x)
        H_bb = np.sum(w)
        H_ab = np.sum(w * x)

        ridge = 1e-8 * (1.0 + H_bb)
        H_aa_r = H_aa + ridge
        H_bb_r = H_bb + ridge

        det = H_aa_r * H_bb_r - H_ab * H_ab
        if not np.isfinite(det) or abs(det) < 1e-18:
            break

        delta_a = (H_bb_r * g_a - H_ab * g_b) / det
        delta_b = (H_aa_r * g_b - H_ab * g_a) / det

        a_new = a - delta_a
        b_new = b - delta_b

        if not np.isfinite(a_new) or not np.isfinite(b_new):
            break

        if abs(a_new - a) < tol and abs(b_new - b) < tol:
            a, b = a_new, b_new
            break

        a, b = a_new, b_new

    return float(a), float(b)


def _median3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    b = np.asarray(b)
    c = np.asarray(c)
    mn = np.minimum(a, np.minimum(b, c))
    mx = np.maximum(a, np.maximum(b, c))
    return (a + b + c) - mn - mx


def _infer_chrom_group_column(X: np.ndarray):
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] == 0:
        return None

    _, m = X.shape
    best = None
    best_score = -np.inf

    max_candidates = min(m, 80)

    for j in range(max_candidates):
        col = X[:, j]
        if not np.all(np.isfinite(col)):
            col = np.nan_to_num(col, nan=0.0, posinf=0.0, neginf=0.0)

        rounded = np.rint(col)
        denom = np.abs(rounded) + 1.0
        int_like = np.abs(col - rounded) <= (1e-6 * denom)
        frac_int = float(np.mean(int_like))

        if np.sum(int_like) < max(20, 0.05 * X.shape[0]):
            continue

        groups = rounded[int_like].astype(np.int64)
        uniq = np.unique(groups)
        k = uniq.size

        if k < 2 or k > 60:
            continue

        # Prefer "chromosome-like": many discrete values but not too huge-magnitude.
        med_abs = float(np.median(np.abs(uniq)))
        if not np.isfinite(med_abs):
            continue
        if med_abs > 200:  # helps avoid selecting other numeric-but-discrete columns
            continue

        score = frac_int / (np.log1p(k) + 1e-6)
        if score > best_score:
            best_score = score
            best = j

    if best is None or best_score < 0.4:
        return None
    return best


def _clean_X(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if not np.all(np.isfinite(X)):
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


def _is_binary_like_col(col: np.ndarray, eps0: float = 1e-6, eps1: float = 1e-6, min_frac_each: float = 0.05):
    c = np.asarray(col)
    c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)

    close0 = np.abs(c) <= eps0
    close1 = np.abs(c - 1.0) <= eps1
    is01 = close0 | close1

    frac_is01 = float(np.mean(is01))
    if frac_is01 < 0.95:
        return False

    frac0 = float(np.mean(close0 & is01))
    frac1 = float(np.mean(close1 & is01))

    return (frac0 >= min_frac_each) and (frac1 >= min_frac_each)


def _infer_distance_col(X: np.ndarray, y_bin: np.ndarray, exclude_cols: set, max_candidates: int = 80):
    _, m = X.shape
    candidates = []
    for j in range(m):
        if j in exclude_cols:
            continue
        col = X[:, j]
        if not np.all(np.isfinite(col)):
            col = np.nan_to_num(col, nan=0.0, posinf=0.0, neginf=0.0)

        if _is_binary_like_col(col):
            continue

        cmin = float(np.min(col))
        cmax = float(np.max(col))
        if not np.isfinite(cmin) or not np.isfinite(cmax):
            continue
        if (cmax - cmin) < 1e-3:
            continue

        if np.std(col) < 1e-3:
            continue

        candidates.append(j)

    if not candidates:
        return None

    if len(candidates) > max_candidates:
        candidates = candidates[:max_candidates]

    best_j = None
    best_score = -np.inf

    y = y_bin.astype(np.float64)
    y_mean = float(np.mean(y))
    y_center = y - y_mean
    y_norm = float(np.sqrt(np.sum(y_center * y_center)) + 1e-12)

    for j in candidates:
        col = X[:, j].astype(np.float64)
        col_mean = float(np.mean(col))
        col_center = col - col_mean
        col_norm = float(np.sqrt(np.sum(col_center * col_center)) + 1e-12)
        corr = float(np.sum(col_center * y_center) / (col_norm * y_norm))  # Pearson

        score = abs(corr)
        if corr < 0:
            score *= 1.15

        p1 = float(np.percentile(np.abs(col), 90))
        if not np.isfinite(p1) or p1 < 0.5:
            score *= 0.5

        if score > best_score:
            best_score = score
            best_j = j

    if best_j is None or not np.isfinite(best_score) or best_score < 1e-3:
        return None
    return best_j


def _select_membership_indicator_cols(X: np.ndarray, y_bin: np.ndarray, exclude_cols: set, max_k: int = 3):
    n, m = X.shape
    y = y_bin.astype(np.float64)

    scores = []
    for j in range(m):
        if j in exclude_cols:
            continue
        col = X[:, j]
        if not _is_binary_like_col(col):
            continue

        mask1 = np.abs(col - 1.0) <= 1e-6
        mask0 = np.abs(col) <= 1e-6

        if np.sum(mask1) < max(20, 0.01 * n) or np.sum(mask0) < max(20, 0.01 * n):
            continue

        p1 = float(np.mean(y[mask1]))
        p0 = float(np.mean(y[mask0]))
        effect = p1 - p0

        if not np.isfinite(effect):
            continue
        score = abs(effect)
        score *= (0.8 + p1)

        scores.append((score, j))

    scores.sort(reverse=True, key=lambda t: t[0])
    top = [j for _, j in scores[:max_k] if _is_binary_like_col(X[:, j])]
    return top


def _logreg_best_subset_ensemble_predict(
    X_train_aug: np.ndarray,
    y_bin: np.ndarray,
    X_pred_aug: np.ndarray,
    seed: int,
    exclude_cols: set,
):
    """
    Trains multiple regularized logistic regressions on diverse best-subset feature selections.
    Returns (p_train_avg, p_pred_avg). If training fails, returns (None, None).
    """
    try:
        from sklearn.linear_model import LogisticRegression
    except Exception:
        return None, None

    Xtr = np.asarray(X_train_aug, dtype=np.float64)
    Xpr = np.asarray(X_pred_aug, dtype=np.float64)
    y = y_bin.astype(np.float64)

    n, m = Xtr.shape
    if m == 0 or n < 10:
        return None, None

    y_mean = float(np.mean(y))
    y_center = y - y_mean
    y_std = float(np.sqrt(np.sum(y_center * y_center) / max(n - 1, 1) + 1e-12))

    # Feature preselection: use highest variance columns to keep correlation computation cheap.
    Xtr_safe = np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0)
    var = np.var(Xtr_safe, axis=0)
    order = np.argsort(var)[::-1]

    # Limit to top-variance columns, excluding chrom/dist-like columns.
    max_var_candidates = min(m, 320)
    cand = []
    for j in order[:max_var_candidates]:
        if j in exclude_cols:
            continue
        if var[j] <= 1e-8:
            continue
        cand.append(int(j))
    if not cand:
        cand = [j for j in range(m) if j not in exclude_cols][:min(m, 50)]
    if not cand:
        return None, None

    # Rank candidates by absolute correlation with the label.
    corr_scores = []
    for j in cand:
        x = Xtr_safe[:, j]
        x_center = x - float(np.mean(x))
        x_std = float(np.sqrt(np.sum(x_center * x_center) / max(n - 1, 1) + 1e-12))
        corr = float(np.sum(x_center * y_center) / (x_std * y_std * (n - 1 if n > 1 else 1)))
        if not np.isfinite(corr):
            continue
        corr_scores.append((abs(corr), j))
    corr_scores.sort(reverse=True, key=lambda t: t[0])

    if not corr_scores:
        return None, None

    # Build diverse subsets around the best features.
    rng = np.random.RandomState(int(seed))
    n_subsets = 4
    # Subset sizes: keep modest to avoid overfitting / runtime.
    k_max = min(70, len(corr_scores))
    k_base = max(12, int(0.45 * k_max))
    top_pool = min(3 * k_base, len(corr_scores))

    top_js = [j for _, j in corr_scores[:top_pool]]

    models = []
    probs_tr = []
    probs_pr = []

    for s in range(n_subsets):
        # Slight random perturbation: replace a fraction of base set with random draws from the top pool.
        k = min(k_max, k_base + (s - (n_subsets // 2)) * 4)
        k = max(10, k)

        base = top_js[:k]
        if len(top_js) > k:
            n_replace = max(0, int(0.15 * k))
            if n_replace > 0:
                replace_idx = rng.choice(np.arange(k), size=n_replace, replace=False)
                available = top_js[k:top_pool]
                if available:
                    repl = rng.choice(available, size=n_replace, replace=False)
                    base = np.array(base, dtype=int)
                    base[replace_idx] = repl
                    base = base.tolist()

        feat_idx = np.array(base, dtype=int)
        Xtr_sub = Xtr_safe[:, feat_idx]
        Xpr_sub = np.nan_to_num(Xpr, nan=0.0, posinf=0.0, neginf=0.0)[:, feat_idx]

        # Standardize per subset (fit only on training).
        mu = np.mean(Xtr_sub, axis=0)
        sd = np.std(Xtr_sub, axis=0)
        sd = np.where(sd <= 1e-8, 1.0, sd)

        Xtr_std = (Xtr_sub - mu) / sd
        Xpr_std = (Xpr_sub - mu) / sd

        # Regularized logistic regression (stable, fast for small subset sizes).
        clf = LogisticRegression(
            solver="liblinear",
            penalty="l2",
            C=1.0,
            class_weight="balanced",
            max_iter=2000,
            tol=1e-4,
        )
        clf.fit(Xtr_std, y)
        p_tr = clf.predict_proba(Xtr_std)[:, 1]
        p_pr = clf.predict_proba(Xpr_std)[:, 1]

        probs_tr.append(p_tr.astype(np.float64, copy=False))
        probs_pr.append(p_pr.astype(np.float64, copy=False))
        models.append(clf)

    if not probs_tr:
        return None, None

    p_train_avg = np.mean(np.vstack(probs_tr), axis=0).astype(np.float64, copy=False)
    p_pred_avg = np.mean(np.vstack(probs_pr), axis=0).astype(np.float64, copy=False)
    return p_train_avg, p_pred_avg


def pgBoost_method(X_train: np.ndarray, y_train: np.ndarray, X_pred: np.ndarray, seed: int) -> np.ndarray:
    import numpy as _np
    from sklearn.model_selection import StratifiedShuffleSplit

    y_bin = _binarize_labels(y_train)

    X_train_c = _clean_X(X_train)
    X_pred_c = _clean_X(X_pred)

    n_train = int(X_train_c.shape[0])
    n_pred = int(X_pred_c.shape[0])

    chrom_col = _infer_chrom_group_column(X_train_c)
    need_calibration = chrom_col is not None

    exclude = set()
    if chrom_col is not None:
        exclude.add(int(chrom_col))

    dist_col = _infer_distance_col(X_train_c, y_bin, exclude_cols=exclude, max_candidates=80)

    exclude2 = set(exclude)
    if dist_col is not None:
        exclude2.add(int(dist_col))
    membership_cols = _select_membership_indicator_cols(X_train_c, y_bin, exclude_cols=exclude2, max_k=3)

    interaction_train = []
    interaction_pred = []
    if dist_col is not None and len(membership_cols) > 0:
        dist_train = _np.asarray(X_train_c[:, dist_col], dtype=_np.float64)
        dist_pred = _np.asarray(X_pred_c[:, dist_col], dtype=_np.float64)

        dist_inv_train = 1.0 / (_np.abs(dist_train) + 1.0)
        dist_inv_pred = 1.0 / (_np.abs(dist_pred) + 1.0)

        dist_inv_train = _np.clip(dist_inv_train, 0.0, 1.0)
        dist_inv_pred = _np.clip(dist_inv_pred, 0.0, 1.0)

        for j in membership_cols:
            m_train = (_np.abs(X_train_c[:, j] - 1.0) <= 1e-6).astype(_np.float32)
            m_pred = (_np.abs(X_pred_c[:, j] - 1.0) <= 1e-6).astype(_np.float32)
            interaction_train.append((m_train * dist_inv_train.astype(_np.float32))[:, None])
            interaction_pred.append((m_pred * dist_inv_pred.astype(_np.float32))[:, None])

    if interaction_train:
        X_train_aug = _np.concatenate([X_train_c] + interaction_train, axis=1)
        X_pred_aug = _np.concatenate([X_pred_c] + interaction_pred, axis=1)
    else:
        X_train_aug = X_train_c
        X_pred_aug = X_pred_c

    pos_rate = float(_np.mean(y_bin))
    n_pos = float(_np.sum(y_bin))
    n_neg = float(n_train - n_pos)
    if pos_rate <= 0.0 or pos_rate >= 1.0:
        scale_pos_weight = 1.0
    else:
        scale_pos_weight = max(1.0, n_neg / (n_pos + 1e-12))

    dtrain_full = xgb.DMatrix(X_train_aug, label=y_bin)
    dpred = xgb.DMatrix(X_pred_aug)

    base_params = {
        "max_depth": 10,
        "eta": 0.05,
        "gamma": 10,
        "min_child_weight": 6,
        "subsample": 0.6,
        "colsample_bytree": 0.8,
        "scale_pos_weight": float(scale_pos_weight),
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "nthread": 6,
        "tree_method": "hist",
    }

    # Logistic subset ensemble (variance reduction / complementary linear decision boundary).
    # Exclude the inferred chromosome-group and inferred distance-like column from the linear candidates.
    exclude_for_logreg = set()
    if chrom_col is not None:
        exclude_for_logreg.add(int(chrom_col))
    if dist_col is not None:
        exclude_for_logreg.add(int(dist_col))

    p_train_logreg, p_test_logreg = _logreg_best_subset_ensemble_predict(
        X_train_aug=X_train_aug,
        y_bin=y_bin,
        X_pred_aug=X_pred_aug,
        seed=seed,
        exclude_cols=exclude_for_logreg,
    )
    logreg_available = (p_train_logreg is not None) and (p_test_logreg is not None)

    n_models = 3
    p_test_models = [None, None, None]
    p_train_models = [None, None, None] if need_calibration else [None, None, None]

    idx_all = _np.arange(n_train)
    pos_count = int(_np.sum(y_bin))
    neg_count = n_train - pos_count
    can_early_stop = (pos_count >= 20 and neg_count >= 20)

    if can_early_stop:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=int(seed))
        train_idx, valid_idx = next(splitter.split(idx_all, y_bin))
        train_idx = _np.asarray(train_idx, dtype=_np.int64)
        valid_idx = _np.asarray(valid_idx, dtype=_np.int64)
        dtrain_sub = xgb.DMatrix(X_train_aug[train_idx], label=y_bin[train_idx])
        dvalid_sub = xgb.DMatrix(X_train_aug[valid_idx], label=y_bin[valid_idx])
    else:
        dtrain_sub = dtrain_full
        dvalid_sub = None

    for i in range(n_models):
        params = dict(base_params)
        params["seed"] = int(seed) + i

        if dvalid_sub is not None:
            bst_sub = xgb.train(
                params,
                dtrain_sub,
                num_boost_round=3000,
                evals=[(dvalid_sub, "valid")],
                early_stopping_rounds=50,
                verbose_eval=False,
            )
            best_iter = int(bst_sub.best_iteration + 1) if bst_sub.best_iteration is not None else 1000
        else:
            best_iter = 1000

        bst_full = xgb.train(params, dtrain_full, num_boost_round=best_iter, verbose_eval=False)

        p_test = bst_full.predict(dpred).astype(_np.float32, copy=False)
        p_test_models[i] = p_test

        if need_calibration:
            p_train = bst_full.predict(dtrain_full).astype(_np.float32, copy=False)
            p_train_models[i] = p_train

    median_test_xgb = _median3(p_test_models[0], p_test_models[1], p_test_models[2])

    # If no chromosome/group column: return blended predictor directly.
    if not need_calibration:
        if logreg_available:
            p_test_lr = _clip_proba(p_test_logreg.astype(_np.float32, copy=False), eps=1e-6)
            # Blend in logit space to preserve calibrated odds interactions.
            w_xgb = 0.7
            w_lr = 0.3
            logit_mix = w_xgb * _safe_logit(median_test_xgb, eps=1e-6) + w_lr * _safe_logit(p_test_lr, eps=1e-6)
            out = _sigmoid(logit_mix)
            out = _clip_proba(out, eps=1e-6)
            return out.astype(_np.float32)
        else:
            median_test = _clip_proba(median_test_xgb, eps=1e-6)
            return median_test.astype(_np.float32)

    # Calibration path
    group_col = int(chrom_col)
    X_train_col = _np.asarray(X_train_c[:, group_col])
    X_pred_col = _np.asarray(X_pred_c[:, group_col])

    train_groups = _np.rint(_np.nan_to_num(X_train_col, nan=0.0, posinf=0.0, neginf=0.0)).astype(_np.int64)
    pred_groups = _np.rint(_np.nan_to_num(X_pred_col, nan=0.0, posinf=0.0, neginf=0.0)).astype(_np.int64)

    median_train_xgb = _median3(p_train_models[0], p_train_models[1], p_train_models[2])

    # Blend XGBoost median and logistic subset ensemble (if available) BEFORE Platt scaling.
    if logreg_available:
        p_train_lr = _clip_proba(p_train_logreg.astype(_np.float64, copy=False), eps=1e-6)
        p_test_lr = _clip_proba(p_test_logreg.astype(_np.float64, copy=False), eps=1e-6)
        w_xgb = 0.7
        w_lr = 0.3
        logit_train = w_xgb * _safe_logit(median_train_xgb.astype(_np.float64, copy=False), eps=1e-6) + w_lr * _safe_logit(p_train_lr, eps=1e-6)
        logit_test = w_xgb * _safe_logit(median_test_xgb.astype(_np.float64, copy=False), eps=1e-6) + w_lr * _safe_logit(p_test_lr, eps=1e-6)
    else:
        logit_train = _safe_logit(median_train_xgb.astype(_np.float64, copy=False), eps=1e-6)
        logit_test = _safe_logit(median_test_xgb.astype(_np.float64, copy=False), eps=1e-6)

    a_global, b_global = _platt_scale_fit(logit_train, y_bin.astype(_np.float64), max_iter=25, tol=1e-6)

    # Fit for groups that appear in predictions to reduce runtime.
    cal_params = {}
    unique_pred_groups = _np.unique(pred_groups)

    for g in unique_pred_groups:
        mask_g = train_groups == g
        if mask_g.sum() < 5 or (~mask_g).sum() < 5:
            continue
        x_fit = logit_train[~mask_g]
        y_fit = y_bin[~mask_g].astype(_np.float64)
        a_g, b_g = _platt_scale_fit(x_fit, y_fit, max_iter=25, tol=1e-6)
        cal_params[int(g)] = (a_g, b_g)

    out = _np.empty_like(logit_test, dtype=_np.float64)
    for g in _np.unique(pred_groups):
        idx = pred_groups == g
        a_g, b_g = cal_params.get(int(g), (a_global, b_global))
        out[idx] = _sigmoid(a_g * logit_test[idx] + b_g)

    out = _clip_proba(out, eps=1e-6)
    return out.astype(_np.float32)
