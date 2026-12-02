from __future__ import annotations
from typing import Optional

import numpy as np
import pandas as pd

from .heads import HEAD_CONFIGS, HeadConfig
from .predictor import head_predict
from . import feature_builder as fb
from .feature_builder import build_features, build_shared_features, DS_TO_PAPER_KEY


def _lazy_bpafm():
    try:
        from perturb_2026.loop.helpers import build_pred_adata_from_matrix
        from perturb_2026.loop.paths import FOLD
    except ImportError as e:
        raise ImportError(
            "predict_regression() shapes its output into a pred-AnnData via "
            "`perturb_2026.loop.helpers.build_pred_adata_from_matrix`. This "
            "module is not distributed with TusoPerturb (see "
            "docs/benchmarks/cellsim.md). If you only need the raw prediction "
            "matrix, call `predict_regression_gene()` instead, which returns "
            "a plain (pert, gene, effect) DataFrame with no perturb_2026 "
            "dependency for its output shaping (it still needs perturb_2026 "
            "for the gpu_stage feature loader upstream)."
        ) from e
    return build_pred_adata_from_matrix, FOLD


def predict_regression(master, dataset: str, seed: int,
                       head: str = 'cellsim',
                       cfg: Optional[HeadConfig] = None):


    if cfg is None:
        cfg = HEAD_CONFIGS[head]

    sd = build_shared_features(dataset)
    Y_delta = head_predict(sd['E_all'], sd['train_indices'], sd['Y_train'], cfg)
    X = sd['mean_baseline'][np.newaxis, :] + Y_delta

    build_pred_adata_from_matrix, FOLD = _lazy_bpafm()
    return build_pred_adata_from_matrix(X, sd['all_perts'], sd['donor_id'], master, fold=FOLD)


def predict_regression_gene(master, dataset: str, seed: int,
                            head: str = 'perturbhd_reg',
                            cfg: Optional[HeadConfig] = None) -> pd.DataFrame:

    if cfg is None:
        cfg = HEAD_CONFIGS[head]

    sd = build_shared_features(dataset)
    Y_delta = head_predict(sd['E_all'], sd['train_indices'], sd['Y_train'], cfg)

    rows = []
    gene_names = sd['gene_names']
    all_perts = sd['all_perts']
    for i, pert in enumerate(all_perts):
        for j, gene in enumerate(gene_names):
            rows.append((pert, gene, float(Y_delta[i, j])))
    return pd.DataFrame(rows, columns=['pert', 'gene', 'effect'])


def predict_hit(master, dataset: str, seed: int,
                cfg: Optional[HeadConfig] = None) -> pd.DataFrame:


    if cfg is None:
        cfg = HEAD_CONFIGS['perturbhd_hit']


    paper_key = DS_TO_PAPER_KEY[dataset]
    df = pd.read_parquet(fb.mean_effect_path(paper_key))
    df = df.drop_duplicates(subset=['pert', 'pheno'], keep=False)
    pivot = df.pivot(index='pert', columns='pheno', values='mean_diff')
    split_col = f'split-{seed}' if seed in [1, 2, 3] else 'split-1'
    condition_to_split = df.drop_duplicates(subset=['pert']).set_index('pert')[split_col]
    pivot['split'] = pd.Series(pivot.index).map(condition_to_split).to_numpy()


    sd = build_shared_features(dataset)
    E_all = sd['E_all']
    all_perts_str = sd['all_perts']
    pert_to_idx = {p: i for i, p in enumerate(all_perts_str)}
    valid_perts = [p for p in pivot.index if p in pert_to_idx]
    idx = np.array([pert_to_idx[p] for p in valid_perts])
    E_valid = E_all[idx]
    pivot = pivot.loc[valid_perts]

    train_mask = (pivot['split'] == 'train').to_numpy()
    Y_all = pivot.drop(columns=['split']).to_numpy()
    pheno_cols = pivot.drop(columns=['split']).columns.tolist()
    split_labels = pivot['split'].to_numpy()

    train_row_idx = np.where(train_mask)[0]
    Y_train_valid = Y_all[train_mask]

    Y_pred = head_predict(E_valid, train_row_idx, Y_train_valid, cfg)

    pred_df = pd.DataFrame(index=valid_perts, columns=pheno_cols, data=Y_pred)
    pred_df = pred_df.reset_index().melt(
        id_vars='index', value_vars=pheno_cols,
        var_name='pheno', value_name='hit_score',
    )
    pred_df = pred_df.rename(columns={'index': 'pert'})
    condition_to_split_dict = dict(zip(valid_perts, split_labels))
    pred_df['split'] = pred_df['pert'].map(condition_to_split_dict)
    pred_df = pred_df[pred_df['split'].isin(['test', 'val'])]
    pred_df = pred_df.drop(columns=['split'])
    return pred_df


def predict_systema(panel_master, seed: int,
                    cfg: Optional[HeadConfig] = None) -> np.ndarray:


    if cfg is None:
        cfg = HEAD_CONFIGS['systema']

    all_perts = list(panel_master.all_perts)
    pert2idx = {p: i for i, p in enumerate(all_perts)}
    tr = np.array([pert2idx[p] for p in panel_master.train_perts])
    te = np.array([pert2idx[p] for p in panel_master.test_perts])

    donor_id = getattr(panel_master, 'donor_id', 'K562')

    E, _, _ = build_features(all_perts, donor_id)
    Y_train_post = np.asarray(panel_master.Y_train_post, dtype=np.float32)


    Y_test = head_predict(E, tr, Y_train_post, cfg, test_idx=te)
    return Y_test
