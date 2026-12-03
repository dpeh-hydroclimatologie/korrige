"""korrige: statistical interpolation of observations, with or without a background field."""

from importlib import import_module

from . import distances
from .distances import DistanceMatrix
from .methods import Background, Interpolator, LinearInterpolator, NearestNeighbours, OptimalInterpolation, OrdinaryKriging, Prediction
from .sites import GeographicCoordinatesWarning, Sites
from .validation import LooResult, leave_one_out, scores

__all__ = [
    "Background",
    "DistanceMatrix",
    "GeographicCoordinatesWarning",
    "Interpolator",
    "LinearInterpolator",
    "LooResult",
    "NearestNeighbours",
    "OptimalInterpolation",
    "OrdinaryKriging",
    "Prediction",
    "Sites",
    "distances",
    "leave_one_out",
    "scores",
]


def __getattr__(name: str):
    """Loads `korrige.hydro` on first use, so that the core does not import it."""
    if name == "hydro":
        return import_module(".hydro", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
