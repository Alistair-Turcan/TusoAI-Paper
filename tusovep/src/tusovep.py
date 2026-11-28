"""TusoVEP: re-score AlphaGenome variant-effect predictions.

For each of the 19 benchmarks, partition all chromosomes into 5 folds, and for
each fold fit a model on the other four and predict the held-out one, so no
variant is scored by a model that saw its chromosome. Three bagging seeds are
averaged.

Two routes:

  gbm      a residual gradient-boosting model on the full feature bank, with
           the blend weight alpha chosen by inner 5-fold cross-validation
           within each outer fold's training chromosomes.

  pearson  for the six benchmarks scored by correlation, a nested search over
           heads (identity, isotonic, ridge, LightGBM, and their pairwise
           blends). The entire search runs inside an inner 5-fold
           chromosome-grouped CV over the training chromosomes of each outer
           fold; the winner is refit on those chromosomes and applied to the
           held-out ones. No held-out row influences the choice.

The prediction is returned as it comes out of the model: it is not compared
with AlphaGenome's own score, and on some benchmarks it is worse.

Usage:  python tusovep.py                     all 19 benchmarks
        BENCHES=name1,name2 python tusovep.py  a subset
        OUT_ROOT=<dir> python tusovep.py       write somewhere else
"""
import os
import sys
import json
import time
import shutil
import platform
from typing import Dict, List

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge

_SRC = os.path.dirname(os.path.abspath(__file__))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
import paths as PATHS

import features as FEAT
import evaluator as EV

OUT_ROOT = os.environ.get("OUT_ROOT", os.path.join(PATHS.OUT_ROOT, "run"))
FEAT_V3 = PATHS.FEATURE_DIR
_TMP = os.path.join(PATHS.OUT_ROOT, "_tmp")
os.makedirs(_TMP, exist_ok=True)

# Pearson-route grids
RIDGE_ALPHA_GRID = [0.01, 0.1, 1.0, 10.0]
BLEND_GRID = np.array([0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2,
                       0.3, 0.5, 0.7, 1.0, 1.25, 1.5, 1.75, 2.0], dtype=np.float32)
LGB_NL_MCS_GRID = [(nl, mcs) for nl in [5, 7, 15, 31, 63, 127]
                   for mcs in [5, 10, 25, 50, 100, 200, 500]]
N_EST_LR_GRID = [(100, 0.05), (150, 0.035), (200, 0.025), (75, 0.075)]
PAIR_WEIGHTS = [0.3, 0.5, 0.7]
RIDGE_FEATS = ["prediction", "phyloP_100w", "phastCons_100w",
               "dbsnp_max_MAF", "dbsnp_log10_MAF", "dbsnp_is_rare",
               "mean_pred_neigh100", "max_pred_neigh100", "min_pred_neigh100",
               "n_neigh100", "pred_minus_neigh100",
               "mean_pred_neigh500", "max_pred_neigh500", "n_neigh500",
               "mean_pred_neigh1000", "max_pred_neigh1000", "n_neigh1000",
               "abs_pred", "sign_pred", "pred_sq"]


def _inner_chunks(train_chroms, k, seed):
    """Inner-fold construction used for alpha selection."""
    rng = np.random.RandomState(seed)
    tc = sorted(train_chroms)
    perm = rng.permutation(len(tc))
    chunks = [[] for _ in range(k)]
    for i, idx in enumerate(perm):
        chunks[i % k].append(tc[idx])
    return [c for c in chunks if c]


# ---------------------------------------------------------------- GBM route
def _gbm_route_one_seed(b, parq_all, folds, seed):
    """Residual gradient-boosting route. Alpha is selected by inner
    cross-validation within the outer fold's training chromosomes."""
    pred_ag_all = parq_all["prediction"].values.astype(np.float64)
    oof_pred = pred_ag_all.astype(np.float32).copy()
    chrom_arr = parq_all["chrom"].astype(str).values
    labeled_mask = parq_all["target"].notna().values

    tw = b.name in FEAT.TISSUE_WEIGHTED_BENCHES
    parq_ext = FEAT._add_variant_pooled_features(parq_all) if tw else parq_all
    parq_ext = FEAT._add_neighbor_features(
        parq_ext, window=FEAT.WINDOW_BP_BY_BENCH.get(b.name, FEAT.WINDOW_BP))
    feat_cols = [c for c in FEAT._base_feature_cols(b.name, tw, parq_ext.columns.tolist())
                 if c in parq_ext.columns]

    y = parq_ext["target"].values.astype(np.float64)
    residual = (y - parq_ext["prediction"].values).astype(np.float32)
    X = parq_ext[feat_cols].astype(np.float32).fillna(-1e9).reset_index(drop=True)

    per_fold_alpha: Dict[int, float] = {}
    for f_idx, val_chroms in enumerate(folds):
        val_mask = np.isin(chrom_arr, val_chroms)
        train_mask = (~np.isin(chrom_arr, val_chroms)) & labeled_mask
        if train_mask.sum() < FEAT.MIN_TRAIN_LABELED_GBM or val_mask.sum() == 0:
            continue
        train_chroms_outer = sorted(set(parq_ext.loc[train_mask, "chrom"].astype(str)))
        alpha_star = FEAT._pick_best_alpha(b, parq_ext, feat_cols, train_chroms_outer, seed)
        per_fold_alpha[f_idx] = alpha_star
        if b.name in FEAT._ET_BENCHES:
            from sklearn.ensemble import ExtraTreesRegressor
            model = ExtraTreesRegressor(**FEAT._et_params(seed, b.name))
        else:
            import xgboost as xgb
            model = xgb.XGBRegressor(**FEAT._xgb_params(seed))
        model.fit(X.loc[train_mask].values, residual[train_mask])
        resid_val = model.predict(X.loc[val_mask].values).astype(np.float32)
        oof_pred[val_mask] = (parq_ext["prediction"].values[val_mask].astype(np.float32)
                              + alpha_star * resid_val).astype(np.float32)
    # the prediction is returned as it comes out of the model
    return oof_pred, per_fold_alpha


# ---------------------------------------------------------- Pearson route
def _build_pearson_X(b, parq_all):
    """The 20-column matrix the Pearson route builds."""
    base_w = FEAT.WINDOW_BP_BY_BENCH.get(b.name, FEAT.WINDOW_BP)
    pn = FEAT._add_neighbor_features(parq_all, window=base_w)
    for w, suf in ((500, "neigh500"), (1000, "neigh1000")):
        tmp = FEAT._add_neighbor_features(parq_all, window=w)
        for col in FEAT.NEIGHBOR_COLS:
            nc = col.replace("neigh100", suf)
            if col in tmp.columns:
                pn[nc] = tmp[col].values
    p = pn["prediction"].astype(np.float32).values
    pn = pn.copy()
    pn["abs_pred"] = np.abs(p).astype(np.float32)
    pn["sign_pred"] = np.sign(p).astype(np.float32)
    pn["pred_sq"] = (p * p).astype(np.float32)
    feats = [c for c in RIDGE_FEATS if c in pn.columns]
    return pn[feats].fillna(0).values.astype(np.float32), feats


def _pearson_nested_one_seed(b, parq_all, folds, seed, log):
    pred_ag_all = parq_all["prediction"].values.astype(np.float64)
    pred_ag = pred_ag_all.astype(np.float32)
    chrom_arr = parq_all["chrom"].astype(str).values
    labeled = parq_all["target"].notna().values
    target_v = parq_all["target"].values.astype(np.float64)
    X, _ = _build_pearson_X(b, parq_all)

    oof_pred = pred_ag.copy()

    for f_idx, val_chroms in enumerate(folds):
        val_mask = np.isin(chrom_arr, val_chroms)
        tr_all = ~np.isin(chrom_arr, val_chroms)
        tr_lab = tr_all & labeled
        if tr_lab.sum() < FEAT.MIN_TRAIN_LABELED_ISO or val_mask.sum() == 0:
            continue

        inner_specs = []
        for ic in _inner_chunks(sorted(set(chrom_arr[tr_all])), FEAT.K_INNER, seed):
            vm = np.isin(chrom_arr, ic) & tr_all
            tm = tr_all & labeled & ~np.isin(chrom_arr, ic)
            if tm.sum() < FEAT.MIN_TRAIN_LABELED_ISO or vm.sum() == 0:
                continue
            inner_specs.append((tm, vm))
        if not inner_specs:
            continue

        got = np.zeros(len(parq_all), dtype=bool)
        for _, vm in inner_specs:
            got |= vm
        smask = got & labeled
        if smask.sum() < 3:
            continue
        # Pearson metrics read only target and prediction.
        sdf = parq_all.loc[smask, ["target", "prediction"]].copy()
        sidx = np.where(smask)[0]

        def score(vec):
            sdf["prediction"] = np.asarray(vec, dtype=np.float32)[sidx]
            try:
                v = float(b.metric_fn(sdf))
            except Exception:
                return -np.inf
            return v if np.isfinite(v) else -np.inf

        def inner_oof(make_model, use_X):
            v = pred_ag.copy()
            for tm, vm in inner_specs:
                m = make_model()
                if use_X:
                    m.fit(X[tm], target_v[tm])
                    v[vm] = m.predict(X[vm]).astype(np.float32)
                else:
                    m.fit(pred_ag_all[tm], target_v[tm])
                    v[vm] = m.predict(pred_ag_all[vm]).astype(np.float32)
            return v

        m_ag = score(pred_ag)
        iso_in = inner_oof(lambda: IsotonicRegression(out_of_bounds="clip"), use_X=False)
        m_iso = score(iso_in)

        best_ridge = (-np.inf, pred_ag, 0.0, None)
        for ra in RIDGE_ALPHA_GRID:
            r_in = inner_oof(lambda ra=ra: Ridge(alpha=ra), use_X=True)
            for w in BLEND_GRID:
                cand = pred_ag + w * (r_in - pred_ag)
                m = score(cand)
                if m > best_ridge[0]:
                    best_ridge = (m, cand.astype(np.float32), float(w), float(ra))

        best_lgb = (-np.inf, pred_ag, 0.0, None)
        for nl, mcs in LGB_NL_MCS_GRID:
            for n_est, lr in N_EST_LR_GRID:
                mk = lambda nl=nl, mcs=mcs, n_est=n_est, lr=lr: lgb.LGBMRegressor(
                    n_estimators=n_est, learning_rate=lr, num_leaves=int(nl),
                    min_child_samples=int(mcs), reg_alpha=0.1, reg_lambda=0.1,
                    bagging_fraction=0.8, feature_fraction=0.8, bagging_freq=1,
                    objective="huber", random_state=seed, verbose=-1, n_jobs=1)
                l_in = inner_oof(mk, use_X=True)
                for w in BLEND_GRID:
                    cand = pred_ag + w * (l_in - pred_ag)
                    m = score(cand)
                    if m > best_lgb[0]:
                        best_lgb = (m, cand.astype(np.float32), float(w),
                                    (int(nl), int(mcs), int(n_est), float(lr)))

        cands = [("ag", m_ag, pred_ag),
                 ("iso", m_iso, iso_in.astype(np.float32)),
                 ("ridge", best_ridge[0], best_ridge[1]),
                 ("lgb", best_lgb[0], best_lgb[1])]
        best_name, best_m = max(((c[0], c[1]) for c in cands), key=lambda kv: kv[1])
        recipe = {"kind": "single", "a": best_name, "b": None, "w": None}
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                for w in PAIR_WEIGHTS:
                    m = score((w * cands[i][2] + (1 - w) * cands[j][2]).astype(np.float32))
                    if m > best_m:
                        best_m = m
                        recipe = {"kind": "pair", "a": cands[i][0], "b": cands[j][0], "w": w}

        # refit the selected recipe on all outer-training rows, apply to held-out fold
        need = {recipe["a"]} | ({recipe["b"]} if recipe["b"] else set())
        full = {"ag": pred_ag}
        if "iso" in need:
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(pred_ag_all[tr_lab], target_v[tr_lab])
            v = pred_ag.copy()
            v[val_mask] = iso.predict(pred_ag_all[val_mask]).astype(np.float32)
            full["iso"] = v
        if "ridge" in need:
            v = pred_ag.copy()
            if best_ridge[3] is not None and best_ridge[2] != 0.0:
                r = Ridge(alpha=best_ridge[3]).fit(X[tr_lab], target_v[tr_lab])
                raw = pred_ag.copy()
                raw[val_mask] = r.predict(X[val_mask]).astype(np.float32)
                v = (pred_ag + best_ridge[2] * (raw - pred_ag)).astype(np.float32)
            full["ridge"] = v
        if "lgb" in need:
            v = pred_ag.copy()
            if best_lgb[3] is not None and best_lgb[2] != 0.0:
                nl, mcs, n_est, lr = best_lgb[3]
                m = lgb.LGBMRegressor(n_estimators=n_est, learning_rate=lr, num_leaves=nl,
                                      min_child_samples=mcs, reg_alpha=0.1, reg_lambda=0.1,
                                      bagging_fraction=0.8, feature_fraction=0.8,
                                      bagging_freq=1, objective="huber",
                                      random_state=seed, verbose=-1, n_jobs=1)
                m.fit(X[tr_lab], target_v[tr_lab])
                raw = pred_ag.copy()
                raw[val_mask] = m.predict(X[val_mask]).astype(np.float32)
                v = (pred_ag + best_lgb[2] * (raw - pred_ag)).astype(np.float32)
            full["lgb"] = v

        out_v = full[recipe["a"]] if recipe["kind"] == "single" else \
            (recipe["w"] * full[recipe["a"]] + (1 - recipe["w"]) * full[recipe["b"]])
        oof_pred[val_mask] = np.asarray(out_v, dtype=np.float32)[val_mask]

        log.append({"seed": seed, "fold": f_idx, "recipe": recipe,
                    "inner_metric": float(best_m),
                    "ridge_alpha": best_ridge[3], "ridge_w": best_ridge[2],
                    "lgb_cfg": list(best_lgb[3]) if best_lgb[3] else None,
                    "lgb_w": best_lgb[2],
                    "n_train_lab": int(tr_lab.sum()), "n_inner_scored": int(smask.sum())})
    return oof_pred


# ---------------------------------------------------------------- driver
def _score(b, parq_all, vec):
    df = parq_all.copy()
    df["prediction"] = np.asarray(vec, dtype=np.float32)
    try:
        return float(b.metric_fn(df))
    except Exception as e:
        print(f"  [score] {b.name} failed: {e}", flush=True)
        return float("nan")


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    with open(PATHS.AG_METRICS_JSON) as f:
        AG_ALL = json.load(f)["ag_recomputed_all"]

    want = os.environ.get("BENCHES", "").strip()
    wanted = {x.strip() for x in want.split(",") if x.strip()} if want else None
    benches = [b for b in EV.BENCHMARKS if wanted is None or b.name in wanted]
    print(f"[tusovep] {len(benches)} benchmarks -> {OUT_ROOT} on {platform.node()}", flush=True)

    t_all = time.time()
    for b in benches:
        ck = os.path.join(OUT_ROOT, f"{b.name}.json")
        if os.path.exists(ck):
            print(f"[tusovep] {b.name} already done, skipping", flush=True)
            continue
        t0 = time.time()
        parq_all = pd.read_parquet(f"{FEAT_V3}/{b.name}.parquet").reset_index(drop=True)
        folds = FEAT._cv_folds_all_chrom(parq_all, k=FEAT.K_OUTER, seed=0)
        is_pearson = b.metric_family in ("pearson", "pearson_abs")
        print(f"[tusovep] {b.name} n={len(parq_all)} "
              f"route={'pearson-nested' if is_pearson else 'gbm'}", flush=True)

        sel_log: List[dict] = []
        seed_oofs, seed_alphas = [], {}
        for s in FEAT.BAG_SEEDS:
            if is_pearson:
                oof = _pearson_nested_one_seed(b, parq_all, folds, s, sel_log)
            else:
                oof, pfa = _gbm_route_one_seed(b, parq_all, folds, s)
                seed_alphas[str(s)] = pfa
            seed_oofs.append(oof)
        bagged = np.stack(seed_oofs, axis=0).astype(np.float32).mean(axis=0).astype(np.float32)

        pred_ag = parq_all["prediction"].values.astype(np.float32)
        m_cand = _score(b, parq_all, bagged)
        m_ag_oof = _score(b, parq_all, pred_ag)
        ag_ref = AG_ALL.get(b.name, float("nan"))

        pdf = parq_all[["chrom", "pos", "ref", "alt", "target"]].copy()
        pdf["prediction_ag"] = pred_ag
        pdf["prediction_tusovep"] = bagged
        for extra in ("PI", "tissue", "gene"):
            if extra in parq_all.columns:
                pdf[extra] = parq_all[extra].values
        tmp = os.path.join(_TMP, f"{b.name}.parquet")
        pdf.to_parquet(tmp, index=False)
        dst = os.path.join(OUT_ROOT, f"pred_{b.name}.parquet")
        if os.path.exists(dst):
            os.remove(dst)
        shutil.copyfile(tmp, dst)
        os.remove(tmp)

        rec = {"benchmark": b.name, "route": "pearson" if is_pearson else "gbm",
               "metric_family": b.metric_family,
               "metric": m_cand,
               "ag_ref": ag_ref, "ag_oof_identity": m_ag_oof,
               "gap": m_cand - ag_ref,
               "n_rows": int(len(parq_all)), "n_labeled": int(parq_all["target"].notna().sum()),
               "alpha_by_seed_by_fold": seed_alphas, "selection_log": sel_log,
               "runtime_s": time.time() - t0}
        tmpj = os.path.join(_TMP, f"{b.name}.json")
        with open(tmpj, "w") as f:
            json.dump(rec, f, indent=2, default=str)
        if os.path.exists(ck):
            os.remove(ck)
        shutil.copyfile(tmpj, ck)
        os.remove(tmpj)
        print(f"  tusovep={m_cand:.5f} alphagenome={ag_ref:.5f} "
              f"gap={m_cand - ag_ref:+.5f} | {time.time() - t0:.1f}s", flush=True)

    print(f"[tusovep] ALL DONE in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
