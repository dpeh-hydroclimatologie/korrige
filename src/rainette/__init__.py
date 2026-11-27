"""rainette: spatial interpolation of streamflow and of hydrological simulation errors."""

from . import distances
from .distances import DistanceMatrix
from .methods import Background, Interpolator, LinearInterpolator, NearestNeighbours, OptimalInterpolation, OrdinaryKriging, Prediction, TopKriging
from .sites import Sites, discharge_from_log, log_specific_discharge
from .validation import LooResult, leave_one_out, scores

__all__ = [
    "Background",
    "DistanceMatrix",
    "Interpolator",
    "LinearInterpolator",
    "LooResult",
    "NearestNeighbours",
    "OptimalInterpolation",
    "OrdinaryKriging",
    "Prediction",
    "Sites",
    "TopKriging",
    "discharge_from_log",
    "distances",
    "leave_one_out",
    "log_specific_discharge",
    "scores",
]
