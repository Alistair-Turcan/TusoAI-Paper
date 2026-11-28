"""TusoSWING supervised trainer for prepared numeric interaction embeddings."""
import numpy as np


def train_xgboost_model_tusoai(train_X: "np.ndarray", train_y: "np.ndarray", params: "SWINGParams"):
    import warnings
    from typing import Any

    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MaxAbsScaler
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.base import clone, BaseEstimator, TransformerMixin
    from sklearn.model_selection import StratifiedKFold
    from sklearn.decomposition import TruncatedSVD

    try:
        from scipy import sparse as sp_sparse  # type: ignore
    except Exception:  # pragma: no cover
        sp_sparse = None  # type: ignore

    try:
        from xgboost import XGBClassifier  # type: ignore
    except Exception:  # pragma: no cover
        XGBClassifier = None  # type: ignore

    if train_X is None or train_y is None:
        raise ValueError("train_X and train_y must be provided")

    train_X_arr = train_X
    if not hasattr(train_X_arr, "shape"):
        train_X_arr = np.asarray(train_X_arr)

    n_samples = int(train_X_arr.shape[0])
    if n_samples < 2:
        raise ValueError("Need at least 2 samples to train a model")

    train_y_arr = np.asarray(train_y)
    classes_original, counts_original = np.unique(train_y_arr, return_counts=True)
    n_classes = int(len(classes_original))
    if n_classes < 2:
        raise ValueError("Need at least 2 classes to train a model")

    classes_sorted = np.sort(classes_original)

    if np.array_equal(classes_sorted, np.arange(n_classes)):
        train_y_enc = train_y_arr.astype(int, copy=False)
        encoded_is_trivial = True
    else:
        train_y_enc = np.searchsorted(classes_sorted, train_y_arr)
        encoded_is_trivial = False

    def _is_sparse_matrix_local(X) -> bool:
        return bool((sp_sparse is not None) and sp_sparse.issparse(X))

    def _choose_calibration_method(n_samples: int, min_class_count: int, n_classes: int) -> str:
        if n_classes == 2:
            return "sigmoid"
        return "sigmoid"

    def _aligned_predict_proba(est: Any, X: Any, n_classes_local: int) -> np.ndarray:
        proba = np.asarray(est.predict_proba(X))
        if proba.ndim == 1:
            proba = proba.reshape(-1, 1)
        if proba.shape[1] == n_classes_local:
            return proba.astype(float, copy=False)
        if proba.shape[1] == 1 and n_classes_local == 2:
            col = proba.reshape(-1)
            return np.column_stack([1.0 - col, col]).astype(float, copy=False)
        est_classes = getattr(est, "classes_", None)
        if est_classes is None:
            raise ValueError("Unexpected probability shape; cannot align probability columns.")
        est_classes = np.asarray(est_classes)
        aligned = np.zeros((proba.shape[0], n_classes_local), dtype=float)
        for col_idx in range(proba.shape[1]):
            c = est_classes[col_idx] if col_idx < est_classes.shape[0] else None
            if c is None:
                continue
            c_int = int(c)
            if 0 <= c_int < n_classes_local:
                aligned[:, c_int] = proba[:, col_idx]
        return aligned

    def _set_tempering_capacity(pipeline: Pipeline, *, n_estimators: int, max_depth: int) -> Pipeline:
        tmp = clone(pipeline)
        est = tmp
        if isinstance(tmp, Pipeline) and hasattr(tmp, "named_steps"):
            est = tmp.named_steps.get("estimator", tmp)

        if XGBClassifier is not None and isinstance(est, XGBClassifier):
            tmp_n = max(30, int(n_estimators * 0.25))
            if max_depth is None:
                tmp.set_params(estimator__n_estimators=tmp_n)
            else:
                tmp_depth = max(2, min(int(max_depth), 5))
                tmp.set_params(estimator__n_estimators=tmp_n, estimator__max_depth=tmp_depth)
            return tmp

        if isinstance(est, HistGradientBoostingClassifier):
            tmp_max_iter = max(30, int(n_estimators * 0.25))
            tmp_depth = None if max_depth is None or max_depth <= 0 else max(2, min(int(max_depth), 5))
            tmp.set_params(estimator__max_iter=tmp_max_iter, estimator__max_depth=tmp_depth)
            return tmp

        if isinstance(est, LogisticRegression):
            cur = est.get_params().get("max_iter", 200)
            tmp_max_iter = int(min(cur, 200))
            tmp.set_params(estimator__max_iter=tmp_max_iter)
            return tmp

        return tmp

    class WeightedRelevanceSVD(BaseEstimator, TransformerMixin):
        def __init__(self, n_components: int, random_state: int = 42):
            self.n_components = int(n_components)
            self.random_state = int(random_state)

        def fit(self, X, y):
            y = np.asarray(y, dtype=int)
            self.n_classes_ = int(np.max(y)) + 1 if y.size else 0

            self.svd_ = TruncatedSVD(
                n_components=self.n_components,
                algorithm="randomized",
                n_iter=5,
                random_state=self.random_state,
            )
            Z = self.svd_.fit_transform(X)

            eps = 1e-9
            overall_mean = Z.mean(axis=0)

            between = np.zeros(Z.shape[1], dtype=float)
            within = np.zeros(Z.shape[1], dtype=float)

            for c in range(self.n_classes_):
                m = (y == c)
                if not np.any(m):
                    continue
                Zc = Z[m]
                nc = float(Zc.shape[0])
                mu_c = Zc.mean(axis=0)
                var_c = Zc.var(axis=0)
                between += nc * (mu_c - overall_mean) ** 2
                within += nc * var_c

            relevance = between / (within + eps)
            relevance = np.nan_to_num(relevance, nan=0.0, posinf=0.0, neginf=0.0)

            scale = np.sqrt(relevance + eps)
            med = float(np.median(scale)) + eps
            scale = scale / med
            scale = np.clip(scale, 0.1, 10.0)

            self.scale_ = scale
            return self

        def transform(self, X):
            Z = self.svd_.transform(X)
            return Z * self.scale_

    def _build_wrapper(est: Any, classes_out: np.ndarray):
        class _Wrapper:
            def __init__(self, inner: Any, classes: np.ndarray):
                self._inner = inner
                self.classes_ = np.asarray(classes)

            def predict_proba(self, X):
                return _aligned_predict_proba(self._inner, X, n_classes_local=len(self.classes_))

            def predict(self, X):
                proba = self.predict_proba(X)
                pred_enc = np.argmax(proba, axis=1)
                return self.classes_[pred_enc.astype(int)]

            def __getattr__(self, item):
                return getattr(self._inner, item)

        return _Wrapper(est, classes_out)

    is_sparse = _is_sparse_matrix_local(train_X_arr)

    n_estimators = int(getattr(params, "n_estimators", 200))
    learning_rate = float(getattr(params, "learning_rate", 1e-2))
    max_depth = int(getattr(params, "max_depth", 4))
    random_state = int(getattr(params, "random_state", 42))

    if encoded_is_trivial:
        counts = counts_original.astype(int)
    else:
        counts = np.array([int(np.sum(train_y_arr == c)) for c in classes_sorted], dtype=int)

    sample_weight_for_base = None
    xgb_scale_pos_weight = None

    if n_classes == 2:
        neg_count = float(min(counts[0], counts[1]))
        pos_count = float(max(counts[0], counts[1]))
        if pos_count > 0:
            xgb_scale_pos_weight = neg_count / pos_count
    else:
        total = float(counts.sum())
        class_weights = {i: (total / (n_classes * cnt)) for i, cnt in enumerate(counts)}
        sample_weight_for_base = np.array([class_weights[int(y)] for y in train_y_enc], dtype=float)

    n_features = int(train_X_arr.shape[1]) if train_X_arr.ndim > 1 else 1
    max_rank = min(n_features - 1, n_samples - 1)
    if max_rank >= 2:
        svd_rank = int(min(60, max_rank))
        svd_rank = max(2, svd_rank)
    else:
        svd_rank = None

    using_xgb = XGBClassifier is not None
    pipeline: Pipeline

    if using_xgb:
        subsample = float(getattr(params, "subsample", 1.0))
        colsample_bytree = float(getattr(params, "colsample_bytree", 1.0))
        min_child_weight = float(getattr(params, "min_child_weight", 1.0))
        gamma = float(getattr(params, "gamma", 0.0))
        reg_lambda = float(getattr(params, "reg_lambda", 1.0))
        reg_alpha = float(getattr(params, "reg_alpha", 0.0))
        n_jobs = int(getattr(params, "n_jobs", -1))

        if learning_rate > 0.30:
            target_lr = 0.20
            n_estimators = int(np.clip(n_estimators * (learning_rate / target_lr), 50, 2000))
            learning_rate = target_lr
        if max_depth > 7:
            max_depth = 7
        if min_child_weight < 2.0:
            min_child_weight = 2.0
        if reg_lambda < 1.5:
            reg_lambda = 1.5
        if gamma < 0.1 and (learning_rate >= 0.2 or max_depth >= 6):
            gamma = 0.1
        if subsample >= 0.999:
            subsample = 0.9
        if colsample_bytree >= 0.999:
            colsample_bytree = 0.9

        common_kwargs = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            gamma=gamma,
            reg_lambda=reg_lambda,
            reg_alpha=reg_alpha,
            tree_method="hist",
            random_state=random_state,
            n_jobs=n_jobs,
        )

        if n_classes <= 2:
            model = XGBClassifier(
                **common_kwargs,
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=xgb_scale_pos_weight if xgb_scale_pos_weight is not None else 1.0,
            )
        else:
            model = XGBClassifier(
                **common_kwargs,
                objective="multi:softprob",
                num_class=n_classes,
                eval_metric="mlogloss",
            )

        if svd_rank is not None:
            proj = WeightedRelevanceSVD(n_components=svd_rank, random_state=random_state)
            pipeline = Pipeline([("svd", proj), ("estimator", model)])
        else:
            pipeline = Pipeline([("estimator", model)])

    else:
        if is_sparse:
            model_solver = "saga"
            model = LogisticRegression(
                max_iter=max(200, n_estimators),
                solver=model_solver,
                penalty="l2",
                C=1.0,
                random_state=random_state,
                multi_class="auto",
                n_jobs=-1 if hasattr(LogisticRegression, "n_jobs") else None,
            )
            steps = []
            if svd_rank is not None:
                steps.append(("svd", WeightedRelevanceSVD(n_components=svd_rank, random_state=random_state)))
            steps.append(("scaler", MaxAbsScaler(copy=False)))
            steps.append(("estimator", model))
            pipeline = Pipeline(steps)
        else:
            max_iter = max(50, n_estimators)
            max_depth_skl = None if max_depth <= 0 else max_depth
            model = HistGradientBoostingClassifier(
                loss="log_loss",
                learning_rate=learning_rate,
                max_iter=max_iter,
                max_depth=max_depth_skl,
                random_state=random_state,
            )
            if svd_rank is not None:
                proj = WeightedRelevanceSVD(n_components=svd_rank, random_state=random_state)
                pipeline = Pipeline([("svd", proj), ("estimator", model)])
            else:
                pipeline = Pipeline([("estimator", model)])

    min_class_count = int(np.min(counts)) if counts.size else 0

    tempered_sample_weight = sample_weight_for_base

    temper_meta = {
        "applied": False,
        "delta": None,
        "delta_quantile": None,
        "w_stats": {},
    }

    if n_samples >= 50 and min_class_count >= 2 and min_class_count is not None:
        if min_class_count >= 200:
            cv_tmp = min(3, n_samples)
        elif min_class_count >= 100:
            cv_tmp = min(3, n_samples)
        elif min_class_count >= 50:
            cv_tmp = min(3, n_samples)
        elif min_class_count >= 20:
            cv_tmp = min(2, n_samples)
        elif min_class_count >= 5:
            cv_tmp = min(2, n_samples)
        else:
            cv_tmp = 1
        cv_tmp = max(int(cv_tmp), 1)

        if cv_tmp >= 2:
            skf = StratifiedKFold(n_splits=cv_tmp, shuffle=True, random_state=random_state)
            oof_proba = np.zeros((n_samples, n_classes), dtype=float)

            w0_fit = sample_weight_for_base
            if w0_fit is None:
                w0_all = np.ones(n_samples, dtype=float)
            else:
                w0_all = np.asarray(w0_fit, dtype=float)

            for train_idx, val_idx in skf.split(np.zeros(n_samples), train_y_enc):
                est_tmp = _set_tempering_capacity(pipeline, n_estimators=n_estimators, max_depth=max_depth)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    if sp_sparse is not None and sp_sparse.issparse(train_X_arr):
                        X_tr = train_X_arr[train_idx]
                        X_va = train_X_arr[val_idx]
                    else:
                        X_tr = np.asarray(train_X_arr)[train_idx]
                        X_va = np.asarray(train_X_arr)[val_idx]

                    y_tr = train_y_enc[train_idx]
                    y_va = train_y_enc[val_idx]

                    if w0_fit is None:
                        est_tmp.fit(X_tr, y_tr)
                    else:
                        est_tmp.fit(X_tr, y_tr, estimator__sample_weight=w0_all[train_idx])

                    oof_proba[val_idx] = _aligned_predict_proba(est_tmp, X_va, n_classes_local=n_classes)

            idx = np.arange(n_samples)
            p_true = oof_proba[idx, train_y_enc.astype(int)]
            p_true = np.clip(p_true, 1e-12, 1.0)

            residual = -np.log(p_true)

            delta_quantile = 0.90 if n_classes == 2 else 0.85
            delta = float(np.quantile(residual, delta_quantile))

            if not np.isfinite(delta) or delta <= 0.0:
                delta = float(np.median(residual) + 1e-6)

            temper_meta["delta_quantile"] = delta_quantile
            temper_meta["delta"] = delta

            eps = 1e-12
            w_resid = np.ones_like(residual, dtype=float)
            mask = residual > delta
            w_resid[mask] = delta / (residual[mask] + eps)
            w_resid = np.clip(w_resid, 0.05, 1.0)

            tempered_sample_weight = w0_all * w_resid
            mean_w = float(np.mean(tempered_sample_weight))
            if mean_w > 0:
                tempered_sample_weight = tempered_sample_weight / mean_w

            temper_meta["applied"] = True
            temper_meta["w_stats"] = {
                "mean": float(np.mean(tempered_sample_weight)),
                "std": float(np.std(tempered_sample_weight)),
                "min": float(np.min(tempered_sample_weight)),
                "max": float(np.max(tempered_sample_weight)),
                "frac_lt_0.2": float(np.mean(tempered_sample_weight < 0.2)),
                "frac_gt_0.9": float(np.mean(tempered_sample_weight > 0.9)),
                "n_mask_resid_gt_delta": int(np.sum(mask)),
            }

    if min_class_count >= 200:
        cv = min(3, n_samples)
    elif min_class_count >= 100:
        cv = min(3, n_samples)
    elif min_class_count >= 50:
        cv = min(3, n_samples)
    elif min_class_count >= 20:
        cv = min(2, n_samples)
    elif min_class_count >= 5:
        cv = min(2, n_samples)
    else:
        cv = 1
    cv = max(int(cv), 1)

    calib_method = _choose_calibration_method(n_samples=n_samples, min_class_count=min_class_count, n_classes=n_classes)

    if cv == 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            if tempered_sample_weight is None:
                pipeline.fit(train_X_arr, train_y_enc)
            else:
                pipeline.fit(train_X_arr, train_y_enc, estimator__sample_weight=tempered_sample_weight)
            wrapper_final = _build_wrapper(pipeline, classes_sorted)
    else:
        cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
        calibrator = CalibratedClassifierCV(estimator=pipeline, method=calib_method, cv=cv_splitter)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            if tempered_sample_weight is None:
                calibrator.fit(train_X_arr, train_y_enc)
            else:
                calibrator.fit(train_X_arr, train_y_enc, estimator__sample_weight=tempered_sample_weight)
            wrapper_final = _build_wrapper(calibrator, classes_sorted)

    wrapper_final._temper_meta = temper_meta  # attach for inspection
    return wrapper_final
