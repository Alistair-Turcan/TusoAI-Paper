"""Final TusoPerturb Y02 configuration and the original model/calibration code."""

from pathlib import Path

__version__ = "3.0.0"

from . import spec  # noqa: F401


def final_spec() -> dict:
    """Load the bundled final Y02 model; no working-directory assumptions."""
    return spec.load_spec(Path(__file__).resolve().parent / "configs" / "final_Y02.json")


__all__ = ["spec", "final_spec", "__version__"]
