from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

from .coessentiality import COESS_WIDTH, build_coessentiality_block
from .heads import ANNOT_WIDTH, WIDTH
from .systema_adapter import build_systema_features, resolve_depmap_line

_HERE = Path(__file__).resolve().parent
_PKG_ROOT = _HERE.parent


def _lazy_load_stage():
    try:
        from perturb_2026.loop.gpu_stage_loader import load_stage
    except ImportError as e:
        raise ImportError(
            "tusoperturb.feature_builder.build_shared_features() requires the "
            "`perturb_2026` module for its `gpu_stage_loader.load_stage` "
            "function. This module is not distributed with TusoPerturb and "
            "must be installed separately (it lives in the perturb-2026 "
            "method-development monorepo). See docs/benchmarks/cellsim.md for "
            "what the gpu_stage bake contains and how to reproduce it."
        ) from e
    return load_stage


DS_TO_PAPER_KEY = {
    'replogle22k562':  'replogle_k562_essential_full',
    'replogle22rpe1':  'replogle_rpe1_essential_full',
    'nadig25hepg2':    'nadig_hepg2_essential_full',
    'nadig25jurkat':   'nadig_jurkat_essential_full',
}
DS_TO_DEPMAP_KEY = {
    'replogle22k562':  'K562',
    'replogle22rpe1':  'RPE1',
    'nadig25hepg2':    'HepG2',
    'nadig25jurkat':   'Jurkat',
}


_ENV_MEAN_EFFECT = os.environ.get('TUSOPERTURB_MEAN_EFFECT_DIR')
MEAN_EFFECT_DIR = Path(_ENV_MEAN_EFFECT) if _ENV_MEAN_EFFECT else None


def mean_effect_path(paper_key: str) -> Path:

    if MEAN_EFFECT_DIR is None:
        raise FileNotFoundError(
            "PerturbHD hit prediction needs the AUCell mean-effect tables. "
            "Set TUSOPERTURB_MEAN_EFFECT_DIR to the directory holding "
            f"'{paper_key}-h.all-all.pq' before importing tusoperturb. "
            "See docs/benchmarks/perturbhd_hit.md.")
    return MEAN_EFFECT_DIR / f'{paper_key}-h.all-all.pq'


def build_features(perts: Sequence[str], donor_id: str
                   ) -> Tuple[np.ndarray, Dict[str, Tuple[int, int]], Dict[str, str]]:


    E_annot, offsets, stats = build_systema_features(perts, donor_id)
    if E_annot.shape[1] != ANNOT_WIDTH:
        raise AssertionError(
            f"annotation stack is {E_annot.shape[1]} wide, expected {ANNOT_WIDTH}")

    E_coess, coess_offsets, coess_stats = build_coessentiality_block(perts)
    if E_coess.shape[1] != COESS_WIDTH:
        raise AssertionError(
            f"co-essentiality block is {E_coess.shape[1]} wide, expected {COESS_WIDTH}")

    for name, (lo, hi) in coess_offsets.items():
        offsets[name] = (ANNOT_WIDTH + lo, ANNOT_WIDTH + hi)
    stats.update(coess_stats)

    E = np.concatenate([E_annot, E_coess], axis=1).astype(np.float32)
    if E.shape[1] != WIDTH:
        raise AssertionError(f"feature width {E.shape[1]} != {WIDTH}")
    return E, offsets, stats


def build_shared_features(dataset: str) -> dict:


    load_stage = _lazy_load_stage()
    stage = load_stage(dataset)
    Y_train = stage['Y_train']
    all_perts = stage['all_perts']
    train_perts = stage['train_perts']
    donor_id = stage['donor_id']
    mean_baseline = stage['mean_baseline']
    gene_names = stage['gene_names']


    expected = DS_TO_DEPMAP_KEY[dataset]
    resolved = resolve_depmap_line(donor_id)
    if resolved != expected:
        raise AssertionError(
            f"{dataset}: donor_id {donor_id!r} resolves to DepMap line "
            f"{resolved!r}, expected {expected!r}")

    E_all, _, _ = build_features(all_perts, donor_id)

    all_idx = {p: i for i, p in enumerate(all_perts)}
    train_indices = np.array([all_idx[p] for p in train_perts])

    return {
        'E_all': E_all,
        'Y_train': Y_train,
        'all_perts': all_perts,
        'train_perts': train_perts,
        'train_indices': train_indices,
        'donor_id': donor_id,
        'mean_baseline': mean_baseline,
        'gene_names': gene_names,
    }
