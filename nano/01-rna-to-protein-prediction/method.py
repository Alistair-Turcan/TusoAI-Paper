def fit_predict(train_adata, test_adata):
    import numpy as np
    import pandas as pd
    from scipy.sparse import issparse, vstack, csr_matrix
    from sklearn.decomposition import TruncatedSVD
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    from sklearn.preprocessing import StandardScaler

    # ---- shared genes, preserving train order ----
    genes_inter = train_adata.var_names.intersection(test_adata.var_names, sort=False)
    prot_obj = train_adata.obsm["protein_expression"]
    prot_cols = getattr(
        prot_obj,
        "columns",
        pd.Index([f"protein_{i}" for i in range(np.asarray(prot_obj).shape[1])]),
    )
    test_index = test_adata.obs_names

    n_test = test_adata.n_obs
    n_train = train_adata.n_obs
    n_prot = len(prot_cols)

    if n_test == 0 or n_train == 0 or len(genes_inter) == 0 or n_prot == 0:
        return pd.DataFrame(
            np.zeros((n_test, n_prot), dtype=np.float32),
            index=test_index,
            columns=prot_cols,
        )

    # ---- helper preprocessing ----
    def _as_gene_strings(names):
        return np.asarray([str(x) for x in names], dtype=object)

    def _mito_mask(gene_names):
        g = _as_gene_strings(gene_names)
        gu = np.char.upper(g.astype(str))
        return (
            np.char.startswith(gu, "MT-")
            | np.char.startswith(gu, "MT.")
            | np.char.startswith(gu, "MT_")
        )

    def _raw_summaries_and_size_factor(X, mito_mask):
        if issparse(X):
            Xc = X.tocsr()
            total = np.asarray(Xc.sum(axis=1)).ravel().astype(np.float32)
            det = Xc.getnnz(axis=1).astype(np.float32)
            if mito_mask is not None and np.any(mito_mask):
                sf = np.asarray(Xc[:, ~mito_mask].sum(axis=1)).ravel().astype(np.float32)
                mt = total - sf
            else:
                sf = total.copy()
                mt = np.zeros_like(total, dtype=np.float32)
        else:
            Xd = np.asarray(X, dtype=np.float32)
            total = Xd.sum(axis=1).astype(np.float32)
            det = (Xd > 0).sum(axis=1).astype(np.float32)
            if mito_mask is not None and np.any(mito_mask):
                sf = Xd[:, ~mito_mask].sum(axis=1).astype(np.float32)
                mt = total - sf
            else:
                sf = total.copy()
                mt = np.zeros_like(total, dtype=np.float32)

        sf = np.asarray(sf, dtype=np.float32)
        sf = np.where(np.isfinite(sf) & (sf > 0), sf, total)
        sf = np.where(np.isfinite(sf) & (sf > 0), sf, 1.0).astype(np.float32)
        mt_frac = (mt / np.maximum(total, 1.0)).astype(np.float32)
        mt_frac = np.where(np.isfinite(mt_frac), mt_frac, 0.0).astype(np.float32)
        return sf, total.astype(np.float32), det.astype(np.float32), mt_frac

    def _normalize_log1p_by_size_factor(X, sf, target_sum=1e4):
        sf = np.asarray(sf, dtype=np.float32)
        scale = target_sum / np.maximum(sf, 1.0)
        if issparse(X):
            Xn = X.tocsr(copy=True).astype(np.float32)
            Xn = Xn.multiply(scale[:, None]).tocsr()
            Xn.data = np.log1p(Xn.data)
            return Xn
        Xn = np.asarray(X, dtype=np.float32, copy=True)
        Xn *= scale[:, None]
        np.log1p(Xn, out=Xn)
        return Xn

    def _normalize_sqrt_by_size_factor(X, sf, target_sum=1e4):
        sf = np.asarray(sf, dtype=np.float32)
        scale = target_sum / np.maximum(sf, 1.0)
        if issparse(X):
            Xn = X.tocsr(copy=True).astype(np.float32)
            Xn = Xn.multiply(scale[:, None]).tocsr()
            np.sqrt(Xn.data, out=Xn.data)
            return Xn
        Xn = np.asarray(X, dtype=np.float32, copy=True)
        Xn *= scale[:, None]
        np.sqrt(Xn, out=Xn)
        return Xn

    def _safe_standardize_train_test(x_tr, x_te):
        scaler = StandardScaler(with_mean=True, with_std=True)
        x_tr_s = scaler.fit_transform(np.asarray(x_tr, dtype=np.float32)).astype(np.float32, copy=False)
        x_te_s = scaler.transform(np.asarray(x_te, dtype=np.float32)).astype(np.float32, copy=False)
        np.nan_to_num(x_tr_s, copy=False)
        np.nan_to_num(x_te_s, copy=False)
        return x_tr_s, x_te_s, scaler

    def _fit_pooled_svd_view(Xtr_view, Xte_view, max_comp):
        if issparse(Xtr_view) or issparse(Xte_view):
            Xtr_csr = Xtr_view.tocsr().astype(np.float32) if issparse(Xtr_view) else csr_matrix(np.asarray(Xtr_view, dtype=np.float32))
            Xte_csr = Xte_view.tocsr().astype(np.float32) if issparse(Xte_view) else csr_matrix(np.asarray(Xte_view, dtype=np.float32))
            pooled = vstack([Xtr_csr, Xte_csr], format="csr")
            pooled_is_sparse = True
        else:
            pooled = np.vstack([np.asarray(Xtr_view, dtype=np.float32), np.asarray(Xte_view, dtype=np.float32)])
            pooled_is_sparse = False

        n_total, n_genes = pooled.shape
        n_comp = min(max_comp, n_total - 1, n_genes - 1)

        svd = None
        if n_comp >= 2:
            svd = TruncatedSVD(n_components=n_comp, random_state=0)
            Z = svd.fit_transform(pooled).astype(np.float32, copy=False)
        else:
            Z = pooled.toarray().astype(np.float32, copy=False) if pooled_is_sparse else np.asarray(pooled, dtype=np.float32)

        Ztr = Z[:n_train]
        Zte = Z[n_train:]
        return Ztr, Zte, svd

    def _build_gene_module_membership(components, n_modules):
        # components: (n_components, n_genes)
        if components is None or components.shape[0] < 2:
            return None
        m = int(min(n_modules, components.shape[0]))
        if m < 2:
            return None
        loadings = np.abs(np.asarray(components[:m].T, dtype=np.float32))
        row_norm = np.linalg.norm(loadings, axis=1, keepdims=True)
        loadings = loadings / np.maximum(row_norm, 1e-6)

        labels = np.argmax(loadings, axis=1)
        memb = np.zeros((loadings.shape[0], m), dtype=np.float32)
        memb[np.arange(loadings.shape[0]), labels] = 1.0

        counts = memb.sum(axis=0, keepdims=True)
        if np.any(counts <= 0):
            # deterministic fallback: distribute genes by dominant component rank among active modules
            active = np.where(counts.ravel() > 0)[0]
            if active.size >= 2:
                labels = np.mod(labels, active.size)
                memb[:] = 0.0
                memb[np.arange(loadings.shape[0]), active[labels]] = 1.0
                counts = memb.sum(axis=0, keepdims=True)

        memb /= np.maximum(counts, 1.0)
        return memb.astype(np.float32, copy=False)

    def _module_scores_from_expr(X, memb):
        if memb is None:
            return None
        if issparse(X):
            scores = X.tocsr().astype(np.float32).dot(memb)
        else:
            scores = np.asarray(X, dtype=np.float32).dot(memb)
        scores = np.asarray(scores, dtype=np.float32)
        np.nan_to_num(scores, copy=False)
        return scores

    def _reconstruct_factor_scores(adt_svd, f_scores, n_prot):
        if adt_svd is None:
            return np.zeros((f_scores.shape[0], n_prot), dtype=np.float32)
        recon = adt_svd.inverse_transform(np.asarray(f_scores, dtype=np.float32))
        recon = np.asarray(recon, dtype=np.float32)
        np.nan_to_num(recon, copy=False)
        return recon

    def _covariance_recolor(train_oof, train_true, test_pred, shrink=0.25, eps=1e-4):
        # Conservative whitening/recoloring in protein space, blended toward identity.
        if train_oof.shape[0] < 4 or train_oof.shape[1] < 2:
            return test_pred

        mu_p = train_oof.mean(axis=0, keepdims=True)
        mu_t = train_true.mean(axis=0, keepdims=True)
        Xp = train_oof - mu_p
        Xt = train_true - mu_t

        cp = (Xp.T @ Xp) / float(max(train_oof.shape[0], 1))
        ct = (Xt.T @ Xt) / float(max(train_true.shape[0], 1))

        d = cp.shape[0]
        cp.flat[:: d + 1] += eps
        ct.flat[:: d + 1] += eps

        try:
            eval_p, evec_p = np.linalg.eigh(cp)
            eval_t, evec_t = np.linalg.eigh(ct)
        except Exception:
            return test_pred

        eval_p = np.clip(eval_p, eps, None)
        eval_t = np.clip(eval_t, eps, None)

        invsqrt_p = (evec_p * (1.0 / np.sqrt(eval_p))[None, :]) @ evec_p.T
        sqrt_t = (evec_t * np.sqrt(eval_t)[None, :]) @ evec_t.T
        A = invsqrt_p @ sqrt_t

        # Blend recoloring with identity for stability across panels.
        A = (1.0 - shrink) * np.eye(d, dtype=np.float32) + shrink * A.astype(np.float32, copy=False)

        centered = test_pred - mu_p
        recol = centered @ A + mu_t
        np.nan_to_num(recol, copy=False)
        return recol.astype(np.float32, copy=False)

    # ---- RNA preprocessing on shared genes ----
    tr = train_adata[:, genes_inter]
    te = test_adata[:, genes_inter]

    mito_mask = _mito_mask(genes_inter)

    Xtr_raw = tr.X
    Xte_raw = te.X

    # size factors from non-mito genes if available, else fall back to total library size
    sf_tr, lib_tr, det_tr, mt_frac_tr = _raw_summaries_and_size_factor(Xtr_raw, mito_mask)
    sf_te, lib_te, det_te, mt_frac_te = _raw_summaries_and_size_factor(Xte_raw, mito_mask)

    # Two complementary RNA views:
    # 1) normalized log1p composition view
    Xtr_norm = _normalize_log1p_by_size_factor(Xtr_raw, sf_tr)
    Xte_norm = _normalize_log1p_by_size_factor(Xte_raw, sf_te)
    # 2) raw-count amplitude view with a gentler sqrt transform
    Xtr_rawview = _normalize_sqrt_by_size_factor(Xtr_raw, sf_tr)
    Xte_rawview = _normalize_sqrt_by_size_factor(Xte_raw, sf_te)

    # pooled latent bases (RNA only, unlabeled)
    Ztr_norm, Zte_norm, norm_svd = _fit_pooled_svd_view(Xtr_norm, Xte_norm, max_comp=160)
    Ztr_rawv, Zte_rawv, raw_svd = _fit_pooled_svd_view(Xtr_rawview, Xte_rawview, max_comp=96)

    # data-driven gene-module subnetworks from SVD loadings
    n_modules_norm = int(np.clip(max(4, int(np.sqrt(len(genes_inter)) // 4)), 4, 12))
    n_modules_raw = int(np.clip(max(4, int(np.sqrt(len(genes_inter)) // 5)), 4, 10))

    memb_norm = _build_gene_module_membership(None if norm_svd is None else norm_svd.components_, n_modules_norm)
    memb_raw = _build_gene_module_membership(None if raw_svd is None else raw_svd.components_, n_modules_raw)

    modtr_norm = _module_scores_from_expr(Xtr_norm, memb_norm)
    modte_norm = _module_scores_from_expr(Xte_norm, memb_norm)
    modtr_raw = _module_scores_from_expr(Xtr_rawview, memb_raw)
    modte_raw = _module_scores_from_expr(Xte_rawview, memb_raw)

    # ---- add RNA QC covariates from raw counts ----
    qc_tr = np.column_stack([np.log1p(sf_tr), np.log1p(det_tr), mt_frac_tr]).astype(np.float32)
    qc_te = np.column_stack([np.log1p(sf_te), np.log1p(det_te), mt_frac_te]).astype(np.float32)
    qc_tr, qc_te, _ = _safe_standardize_train_test(qc_tr, qc_te)

    # Standardize latent blocks and append QC + module blocks
    norm_scaler = StandardScaler(with_mean=True, with_std=True)
    Ztr_norm_s = norm_scaler.fit_transform(np.asarray(Ztr_norm, dtype=np.float32)).astype(np.float32, copy=False)
    Zte_norm_s = norm_scaler.transform(np.asarray(Zte_norm, dtype=np.float32)).astype(np.float32, copy=False)
    np.nan_to_num(Ztr_norm_s, copy=False)
    np.nan_to_num(Zte_norm_s, copy=False)

    rawv_scaler = StandardScaler(with_mean=True, with_std=True)
    Ztr_rawv_s = rawv_scaler.fit_transform(np.asarray(Ztr_rawv, dtype=np.float32)).astype(np.float32, copy=False)
    Zte_rawv_s = rawv_scaler.transform(np.asarray(Zte_rawv, dtype=np.float32)).astype(np.float32, copy=False)
    np.nan_to_num(Ztr_rawv_s, copy=False)
    np.nan_to_num(Zte_rawv_s, copy=False)

    feat_blocks_tr = [Ztr_norm_s, Ztr_rawv_s]
    feat_blocks_te = [Zte_norm_s, Zte_rawv_s]

    if modtr_norm is not None and modte_norm is not None:
        mod_norm_scaler = StandardScaler(with_mean=True, with_std=True)
        modtr_norm_s = mod_norm_scaler.fit_transform(np.asarray(modtr_norm, dtype=np.float32)).astype(np.float32, copy=False)
        modte_norm_s = mod_norm_scaler.transform(np.asarray(modte_norm, dtype=np.float32)).astype(np.float32, copy=False)
        np.nan_to_num(modtr_norm_s, copy=False)
        np.nan_to_num(modte_norm_s, copy=False)
        feat_blocks_tr.append(modtr_norm_s)
        feat_blocks_te.append(modte_norm_s)

    if modtr_raw is not None and modte_raw is not None:
        mod_raw_scaler = StandardScaler(with_mean=True, with_std=True)
        modtr_raw_s = mod_raw_scaler.fit_transform(np.asarray(modtr_raw, dtype=np.float32)).astype(np.float32, copy=False)
        modte_raw_s = mod_raw_scaler.transform(np.asarray(modte_raw, dtype=np.float32)).astype(np.float32, copy=False)
        np.nan_to_num(modtr_raw_s, copy=False)
        np.nan_to_num(modte_raw_s, copy=False)
        feat_blocks_tr.append(modtr_raw_s)
        feat_blocks_te.append(modte_raw_s)

    feat_blocks_tr.append(qc_tr)
    feat_blocks_te.append(qc_te)

    Xtr_feat = np.concatenate(feat_blocks_tr, axis=1).astype(np.float32, copy=False)
    Xte_feat = np.concatenate(feat_blocks_te, axis=1).astype(np.float32, copy=False)
    np.nan_to_num(Xtr_feat, copy=False)
    np.nan_to_num(Xte_feat, copy=False)

    # ---- target ADT: log1p + standardize ----
    Y = np.asarray(prot_obj, dtype=np.float32)
    Y = np.maximum(Y, 0.0)
    Y_log = np.log1p(Y).astype(np.float32, copy=False)

    y_scaler = StandardScaler(with_mean=True, with_std=True)
    Yz = y_scaler.fit_transform(Y_log).astype(np.float32, copy=False)
    np.nan_to_num(Yz, copy=False)

    # ---- learn a protein co-expression manifold in standardized ADT space ----
    n_adt_comp = min(32, n_prot - 1, n_train - 1)
    adt_svd = None
    F = None
    Yz_shared = None
    Yz_resid = None
    if n_adt_comp >= 2:
        adt_svd = TruncatedSVD(n_components=n_adt_comp, random_state=0)
        F = adt_svd.fit_transform(Yz).astype(np.float32, copy=False)
        np.nan_to_num(F, copy=False)
        Yz_shared = _reconstruct_factor_scores(adt_svd, F, n_prot)
        Yz_resid = (Yz - Yz_shared).astype(np.float32, copy=False)
        np.nan_to_num(Yz_resid, copy=False)

    # ---- fallback for extremely small training sets ----
    if n_train < 2:
        pred_log = np.repeat(Y_log.mean(axis=0, keepdims=True), n_test, axis=0)
        pred = np.expm1(np.clip(pred_log, -6.0, 12.0))
        np.nan_to_num(pred, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.clip(pred, 0.0, None, out=pred)
        return pd.DataFrame(pred.astype(np.float32, copy=False), index=test_index, columns=prot_cols)

    # ---- deterministic ensemble: shared factor + residual head + direct correction ----
    n_splits = 4 if n_train >= 160 else 3 if n_train >= 60 else 2
    n_splits = min(n_splits, n_train)
    if n_splits < 2:
        n_splits = 2

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=0)

    test_z_acc = np.zeros((n_test, n_prot), dtype=np.float32)
    oof_z = np.zeros((n_train, n_prot), dtype=np.float32)

    # Light, stable regularization defaults for transfer robustness
    alpha_direct = 3.0
    alpha_shared = 1.6
    alpha_resid = 10.0

    for tr_idx, va_idx in kf.split(Xtr_feat):
        X_tr_fold = Xtr_feat[tr_idx]
        X_va_fold = Xtr_feat[va_idx]

        # direct full-target correction
        ridge_direct = Ridge(alpha=alpha_direct, fit_intercept=True)
        ridge_direct.fit(X_tr_fold, Yz[tr_idx])
        pred_va_direct = ridge_direct.predict(X_va_fold).astype(np.float32, copy=False)
        pred_te_direct = ridge_direct.predict(Xte_feat).astype(np.float32, copy=False)

        if adt_svd is not None and F is not None and Yz_resid is not None:
            # shared low-rank protein program
            ridge_shared = Ridge(alpha=alpha_shared, fit_intercept=True)
            ridge_shared.fit(X_tr_fold, F[tr_idx])
            pred_va_shared = _reconstruct_factor_scores(adt_svd, ridge_shared.predict(X_va_fold), n_prot)
            pred_te_shared = _reconstruct_factor_scores(adt_svd, ridge_shared.predict(Xte_feat), n_prot)

            # explicit residual head capturing marker-specific deviations after removing shared structure
            ridge_resid = Ridge(alpha=alpha_resid, fit_intercept=True)
            ridge_resid.fit(X_tr_fold, Yz_resid[tr_idx])
            pred_va_resid = ridge_resid.predict(X_va_fold).astype(np.float32, copy=False)
            pred_te_resid = ridge_resid.predict(Xte_feat).astype(np.float32, copy=False)

            pred_va_decomp = pred_va_shared + 0.35 * pred_va_resid
            pred_te_decomp = pred_te_shared + 0.35 * pred_te_resid

            # re-impose the learned ADT manifold to keep covariance structure stable
            pred_va_decomp = 0.70 * pred_va_decomp + 0.30 * _reconstruct_factor_scores(
                adt_svd, adt_svd.transform(pred_va_decomp), n_prot
            )
            pred_te_decomp = 0.70 * pred_te_decomp + 0.30 * _reconstruct_factor_scores(
                adt_svd, adt_svd.transform(pred_te_decomp), n_prot
            )

            # blend direct and decomposed branches
            pred_va = 0.55 * pred_va_direct + 0.45 * pred_va_decomp
            pred_te = 0.55 * pred_te_direct + 0.45 * pred_te_decomp
        else:
            pred_va = pred_va_direct
            pred_te = pred_te_direct

        np.nan_to_num(pred_va, copy=False)
        np.nan_to_num(pred_te, copy=False)

        oof_z[va_idx] = pred_va.astype(np.float32, copy=False)
        test_z_acc += pred_te.astype(np.float32, copy=False)

    test_z = test_z_acc / float(n_splits)

    # ---- inverse target standardization -> log1p ADT space ----
    oof_log = y_scaler.inverse_transform(oof_z).astype(np.float32, copy=False)
    test_log = y_scaler.inverse_transform(test_z).astype(np.float32, copy=False)

    # ---- per-protein affine calibration from OOF predictions ----
    x_mean = oof_log.mean(axis=0)
    y_mean = Y_log.mean(axis=0)
    x_center = oof_log - x_mean
    y_center = Y_log - y_mean

    var_x = np.mean(x_center * x_center, axis=0) + 1e-6
    cov_xy = np.mean(x_center * y_center, axis=0)
    slope = cov_xy / var_x
    slope = np.where(np.isfinite(slope), slope, 1.0)
    slope = np.clip(0.6 * slope + 0.4, 0.15, 4.5)
    intercept = y_mean - slope * x_mean
    intercept = np.where(np.isfinite(intercept), intercept, 0.0)

    oof_log_cal = oof_log * slope[None, :] + intercept[None, :]
    test_log_cal = test_log * slope[None, :] + intercept[None, :]

    # ---- covariance recoloring in protein space to better match CMD ----
    test_log_cal = _covariance_recolor(
        oof_log_cal.astype(np.float32, copy=False),
        Y_log.astype(np.float32, copy=False),
        test_log_cal.astype(np.float32, copy=False),
        shrink=0.25,
        eps=1e-4,
    )

    # ---- back to raw count space, non-negative and finite ----
    test_log_cal = np.clip(test_log_cal, -6.0, 12.0)
    pred = np.expm1(test_log_cal).astype(np.float32, copy=False)
    np.nan_to_num(pred, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(pred, 0.0, None, out=pred)

    return pd.DataFrame(pred, index=test_index, columns=prot_cols)
