"""Path resolution for the TusoVEP repository.

Every path is derived from the location of this file, so the repository runs
from wherever you unpack it. Two environment variables override the defaults:

    TUSOVEP_DATA   feature parquets   (default <repo>/data/features)
    TUSOVEP_OUT    run outputs        (default <repo>/runs)
"""
import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SRC_DIR)

FEATURE_DIR = os.environ.get("TUSOVEP_DATA", os.path.join(REPO_ROOT, "data", "features"))
OUT_ROOT = os.environ.get("TUSOVEP_OUT", os.path.join(REPO_ROOT, "runs"))
