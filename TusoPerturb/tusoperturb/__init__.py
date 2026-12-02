from .heads import (
    HeadConfig,
    HEAD_CONFIGS,
    SHARED_HEAD,
    HIT_HEAD,
    FEATURE_BLOCKS,
    WIDTH,
    assert_two_head,
    head_deviation,
)
from .predictor import head_predict
from .feature_builder import build_features, build_shared_features
from .api import (
    predict_regression,
    predict_regression_gene,
    predict_hit,
    predict_systema,
)

__all__ = [
    'HeadConfig', 'HEAD_CONFIGS', 'SHARED_HEAD', 'HIT_HEAD',
    'FEATURE_BLOCKS', 'WIDTH', 'assert_two_head', 'head_deviation',
    'head_predict', 'build_features', 'build_shared_features',
    'predict_regression', 'predict_regression_gene',
    'predict_hit', 'predict_systema',
]
__version__ = "3.0.0"

from pathlib import Path
from . import spec


def final_spec() -> dict:
    return spec.load_spec(Path(__file__).resolve().parent / "final_Y02.json")


__all__ += ["spec", "final_spec", "__version__"]
