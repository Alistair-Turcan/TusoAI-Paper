import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = SRC_DIR

FEATURE_DIR = os.environ.get("TUSOVEP_DATA", os.path.join(REPO_ROOT, "data", "features"))
OUT_ROOT = os.environ.get("TUSOVEP_OUT", os.path.join(REPO_ROOT, "runs"))
