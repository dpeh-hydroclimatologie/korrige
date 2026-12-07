"""Common interface of the interpolation methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np

from ..sites import Sites

Field = Literal["value", "departure"]
Solver = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray | None]]


@dataclass
class Prediction:
    """Estimate at the target sites.

    `value` is the estimate, shape (targets, days). `error_var` is the variance of the estimation error of the true value, in the squared unit of the values, or None when the method gives none. `obs_error_var` is the measurement-error variance assumed by the method: the predictive variance of an observation is error_var + obs_error_var.
    """

    value: np.ndarray
    error_var: np.ndarray | None = None
    obs_error_var: float = 0.0


class Interpolator(ABC):
    """Spatial interpolation method.

    `fit(stations)` estimates the parameters of the method (variogram, error correlation) from all stations and days. It keeps only these parameters, not the data. `predict(stations, targets)` estimates the variable at the targets, day by day, with the stations observed that day. The stations, the period and the targets of `predict` may differ from those of `fit`: a method fitted on one period can correct a new background, a new period or new sites.

    The interpolated field depends on `field`. With "value", it interpolates the observations and ignores the background, like the reference methods of Lachance-Cloutier et al. (2017). With "departure", it interpolates the departure obs - background and adds it to the background at the target. On a day without any observed station, the estimate is NaN with "value" and the background with "departure".
    """

    field: Field = "value"
    label: str | None = None

    @property
    def name(self) -> str:
        return self.label or repr(self)

    def fit(self, stations: Sites) -> Interpolator:
        return self

    @abstractmethod
    def predict(self, stations: Sites, targets: Sites) -> Prediction: ...

    def _leave_one_out(self, stations: Sites) -> Prediction | None:
        """Estimate of every station from the others, when the method can compute it without one prediction per station. None otherwise: `korrige.leave_one_out` then removes the stations one by one."""
        return None

    def _station_field(self, stations: Sites) -> np.ndarray:
        if stations.obs is None:
            raise ValueError("Stations must carry observations")
        if self.field == "value":
            return stations.obs
        if self.field == "departure":
            return stations.departures()
        raise ValueError(f"Unknown field: {self.field!r}")


class LinearInterpolator(Interpolator):
    """Method whose estimate is a weighted sum of the stations observed that day.

    The estimate at target e is m_e + sum_i w_ei (f_i - m_i), where f is the interpolated field and m is 0 for "value" and the background for "departure". Subclasses only provide `_solver`, which turns the mask of observed stations into weights and error variances. `predict` and `weights` are written once here.
    """

    obs_error_var_: float = 0.0
    prior_var_: float | None = None

    @abstractmethod
    def _solver(self, stations: Sites, targets: Sites) -> Solver:
        """Returns solve(valid), where valid is the boolean mask of observed stations. solve returns the weights, shape (targets, valid stations), and the error variance of each target, or None."""

    def weights(self, stations: Sites, targets: Sites, valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        """Weight of each station in the estimate of each target, shape (targets, stations), for one set of observed stations (all by default). Stations outside `valid` get a zero weight. Also returns the error variance of each target, or None."""
        valid = np.ones(stations.n, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
        w_valid, variance = self._solver(stations, targets)(valid)
        w = np.zeros((targets.n, stations.n))
        w[:, valid] = w_valid
        return w, variance

    def predict(self, stations: Sites, targets: Sites) -> Prediction:
        field = self._station_field(stations)
        check_same_days(stations, targets)
        estimate, variance = apply_daily(field, targets.n, self._solver(stations, targets))
        return self._prediction(estimate, variance, targets.background)

    def _prediction(self, estimate: np.ndarray, variance: np.ndarray, background: np.ndarray | None) -> Prediction:
        """Turns the interpolated field into a prediction: with "departure", adds the background, and where no station is observed returns the background with the prior variance."""
        if self.field == "departure":
            if background is None:
                raise ValueError("Targets must carry the background to interpolate the departures")
            empty = ~np.isfinite(estimate)
            estimate = np.where(empty, 0.0, estimate) + background
            if self.prior_var_ is not None:
                variance = np.where(empty, self.prior_var_, variance)
        has_variance = np.isfinite(variance).any() or (self.field == "departure" and self.prior_var_ is not None)
        return Prediction(value=estimate, error_var=variance if has_variance else None, obs_error_var=self.obs_error_var_)


def apply_daily(field: np.ndarray, n_targets: int, solve: Solver) -> tuple[np.ndarray, np.ndarray]:
    """Applies a linear interpolation day by day.

    Days that share the same set of observed stations are processed together: the weights are computed once per set.
    """
    n_times = field.shape[1]
    estimate = np.full((n_targets, n_times), np.nan)
    variance = np.full((n_targets, n_times), np.nan)
    valid = np.isfinite(field)
    patterns, inverse = np.unique(valid.T, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    for k, pattern in enumerate(patterns):
        if not pattern.any():
            continue
        days = np.flatnonzero(inverse == k)
        weights, var = solve(pattern)
        estimate[:, days] = weights @ field[np.ix_(pattern, days)]
        if var is not None:
            variance[:, days] = var[:, None]
    return estimate, variance


def nearest_valid(distances: np.ndarray, valid: np.ndarray, k: int | None) -> np.ndarray:
    """Indices, among the valid stations, of the k nearest stations of each target, shape (targets, k). All indices when k is None or exceeds the number of valid stations."""
    d = distances[:, valid]
    n_valid = d.shape[1]
    if k is None or k >= n_valid:
        return np.broadcast_to(np.arange(n_valid), (d.shape[0], n_valid))
    part = np.argpartition(d, k - 1, axis=1)[:, :k]
    order = np.argsort(np.take_along_axis(d, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)


def check_same_days(stations: Sites, targets: Sites) -> None:
    """Stations and targets must cover the same days: same number, and same dates when both carry `time`."""
    if targets.n_times is not None and targets.n_times != stations.n_times:
        raise ValueError(f"Stations have {stations.n_times} days and targets have {targets.n_times}")
    if stations.time is not None and targets.time is not None and not np.array_equal(np.asarray(stations.time), np.asarray(targets.time)):
        raise ValueError("Stations and targets do not have the same dates")


def check_neighbours(n_neighbours: int | None) -> None:
    if n_neighbours is not None and n_neighbours < 1:
        raise ValueError(f"n_neighbours must be at least 1, or None for all observed stations, got {n_neighbours}")


def check_finite(distances: np.ndarray, label: str) -> np.ndarray:
    if not np.all(np.isfinite(distances)):
        raise ValueError(f"{int(np.sum(~np.isfinite(distances)))} non-finite {label} distances: missing coordinates or attributes")
    return distances
