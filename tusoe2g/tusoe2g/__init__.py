"""TusoE2G — SNP-to-gene link prediction.

An LLM-engineered extension of pgBoost: 55 predictors (the 32 published pgBoost
features plus 23 engineered features), a 3-seed XGBoost median ensemble blended in
logit space with a 4-subset L2 logistic arm, then leave-one-stratum-out Platt
calibration, trained leave-one-chromosome-out over all 22 autosomes.
"""

from .data import load_features, load_predictors
from .loco import pgBoost_wrapper, percent_rank
from .model import pgBoost_method
from .evaluate import auerc, enrichment_recall

__all__ = [
    "load_features", "load_predictors",
    "pgBoost_method", "pgBoost_wrapper", "percent_rank",
    "enrichment_recall", "auerc",
]
