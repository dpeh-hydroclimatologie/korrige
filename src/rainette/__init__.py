"""rainette: statistical interpolation of observations, with or without a background field."""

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
