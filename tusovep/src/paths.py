"""Path resolution for the TusoVEP repository.

Every path is derived from the location of this file, so the repository runs
from wherever you unpack it. Three environment variables override the defaults:

    TUSOVEP_DATA   feature parquets   (default <repo>/data/features)
    TUSOVEP_REF    reference tables   (default <repo>/reference)
    TUSOVEP_OUT    run outputs        (default <repo>/runs)
"""
import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)

FEATURE_DIR = os.environ.get("TUSOVEP_DATA", os.path.join(REPO_ROOT, "data", "features"))
REFERENCE_DIR = os.environ.get("TUSOVEP_REF", os.path.join(REPO_ROOT, "reference"))
OUT_ROOT = os.environ.get("TUSOVEP_OUT", os.path.join(REPO_ROOT, "runs"))

AG_METRICS_JSON = os.path.join(REFERENCE_DIR, "ag_metrics_reference.json")
EXPECTED_RESULTS = os.path.join(REFERENCE_DIR, "expected_results.csv")


def feature_parquet(benchmark: str) -> str:
    return os.path.join(FEATURE_DIR, f"{benchmark}.parquet")
