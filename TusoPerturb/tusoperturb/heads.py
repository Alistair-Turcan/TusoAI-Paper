from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Dict, Tuple


FEATURE_BLOCKS: Dict[str, Tuple[int, int]] = {
    'reactome':  (0, 1816),
    'go_bp':     (1816, 7222),
    'hallmark':  (7222, 7272),
    'progeny':   (7272, 7286),
    'collectri': (7286, 8471),
    'string':    (8471, 8599),
    'depmap':    (8599, 8604),
    'coess64':   (8604, 8668),
    'coess32':   (8668, 8700),
}
FEATURE_BLOCK_NAMES = list(FEATURE_BLOCKS.keys())


ANNOT_WIDTH = 8604
EMB_COLS = 96
WIDTH = ANNOT_WIDTH + EMB_COLS

SHARED_SLOTS = ('cellsim', 'scperturb', 'perturbhd_reg', 'systema')
HIT_SLOT = 'perturbhd_hit'


@dataclass(frozen=True)
class HeadConfig:


    scaler: str = 'robust_25_75'
    emb_weight: float = 1.15


    ridge_estimator: str = 'ridge_fixed'
    ridge_fixed_alpha: float = 10.0
    ridge_alphas: Tuple[float, ...] = (3.0, 10.0, 30.0, 100.0)
    y_standardize: bool = True


    knn_K: int = 80
    knn_tau: float = 11.0
    knn_metric: str = 'cosine'
    knn_tie_break: str = 'expand'
    knn_adaptive_bw: str = 'mean'
    knn_feat_weight: str = 'target_corr'
    knn_feat_pow: float = 6.0
    knn_feat_rank: int = 512


    top_p: float = 2.0
    bin_ridge_alphas: Tuple[float, ...] = (20.0, 60.0, 180.0)
    signed_binary: bool = True


    weights: Tuple[float, float, float] = (0.10, 0.85, 0.05)
    y_z_score_arms: bool = False


    target_shape: str = 'residual_pert_mean'
    shrink: float = 1.25

    def __post_init__(self):
        wr, wk, wb = self.weights
        total = wr + wk + wb
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"Blend weights must sum to 1.0, got {total}: ({wr},{wk},{wb})")
        for name, allowed in (('scaler', ('robust_25_75', 'standard', 'none')),
                              ('ridge_estimator', ('ridge_fixed', 'ridgecv')),
                              ('knn_metric', ('cosine', 'euclidean')),
                              ('knn_tie_break', ('none', 'expand')),
                              ('knn_adaptive_bw', ('none', 'mean')),
                              ('knn_feat_weight', ('none', 'target_corr')),
                              ('target_shape', ('raw_delta', 'residual_pert_mean'))):
            v = getattr(self, name)
            if v not in allowed:
                raise ValueError(f"Unknown {name}: {v!r} (allowed: {allowed})")


SHARED_HEAD = HeadConfig(
    scaler='robust_25_75',
    emb_weight=1.15,
    ridge_estimator='ridge_fixed',
    ridge_fixed_alpha=10.0,
    ridge_alphas=(3.0, 10.0, 30.0, 100.0),
    y_standardize=True,
    knn_K=80,
    knn_tau=11.0,
    knn_metric='cosine',
    knn_tie_break='expand',
    knn_adaptive_bw='mean',
    knn_feat_weight='target_corr',
    knn_feat_pow=6.0,
    knn_feat_rank=512,
    top_p=2.0,
    bin_ridge_alphas=(20.0, 60.0, 180.0),
    signed_binary=True,
    weights=(0.10, 0.85, 0.05),
    y_z_score_arms=False,
    target_shape='residual_pert_mean',
    shrink=1.25,
)


HIT_HEAD = HeadConfig(
    scaler='robust_25_75',
    emb_weight=1.0,
    ridge_estimator='ridgecv',
    ridge_fixed_alpha=110.0,
    ridge_alphas=(3.0, 10.0, 30.0, 100.0),
    y_standardize=True,
    knn_K=13,
    knn_tau=11.0,
    knn_metric='cosine',
    knn_tie_break='none',
    knn_adaptive_bw='none',
    knn_feat_weight='none',
    knn_feat_pow=1.0,
    knn_feat_rank=128,
    top_p=2.0,
    bin_ridge_alphas=(20.0, 60.0, 180.0),
    signed_binary=False,
    weights=(0.10, 0.65, 0.25),
    y_z_score_arms=True,
    target_shape='raw_delta',
    shrink=1.0,
)


HEAD_CONFIGS = {
    'cellsim':       SHARED_HEAD,
    'scperturb':     SHARED_HEAD,
    'perturbhd_reg': SHARED_HEAD,
    'systema':       SHARED_HEAD,
    'perturbhd_hit': HIT_HEAD,
}


def head_deviation() -> Dict[str, object]:

    s, h = asdict(SHARED_HEAD), asdict(HIT_HEAD)
    return {k: (list(v) if isinstance(v, tuple) else v)
            for k, v in h.items() if s[k] != v}


def assert_two_head(configs: Dict[str, HeadConfig] = None) -> dict:


    cfgs = HEAD_CONFIGS if configs is None else configs
    out: dict = {}

    missing = sorted(set(SHARED_SLOTS + (HIT_SLOT,)) - set(cfgs))
    if missing:
        out['missing_slots'] = missing
        return out

    ref = asdict(cfgs[SHARED_SLOTS[0]])
    diffs: dict = {}
    for b in SHARED_SLOTS[1:]:
        for k, v in asdict(cfgs[b]).items():
            if ref[k] != v:
                diffs.setdefault(k, {})[SHARED_SLOTS[0]] = ref[k]
                diffs[k][b] = v
    if diffs:
        out['shared_head_not_identical'] = diffs

    if asdict(cfgs[HIT_SLOT]) == ref:
        out['hit_head_not_distinct'] = True

    return out
