"""Kriging with uncertain data: shared solvers and ordinary kriging (section 2.2 of Lachance-Cloutier et al., 2017)."""

from __future__ import annotations

import logging
from typing import Callable, Literal

import numpy as np
from scipy.linalg import solve as dense_solve
from scipy.optimize import least_squares

from ..distances import Distance, describe, euclidean
from ..sites import Sites
from ..variogram import equal_count_classes, mean_daily_variance, pair_semivariance
from .base import Field, LinearInterpolator, Solver, check_finite, nearest_valid

logger = logging.getLogger(__name__)

Constraint = Literal["simple", "ordinary"]
Block = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def krige(cov_nn: np.ndarray, cov_tn: np.ndarray, noise: float, prior: float, constraint: Constraint) -> tuple[np.ndarray, np.ndarray]:
    """Kriging weights and error variance, covariance form.

    Observations are Y_i = Z_i + e_i with independent errors of variance `noise`. `cov_nn` is the covariance of the true values between stations (diagonal: point variance), `cov_tn` between targets and stations, and `prior` the point variance at a target.

    - "simple": the field has a known zero mean, as the departures in optimal interpolation. (C + noise I) w = c, and the error variance is prior - w·c. Far from the stations, the weights vanish.
    - "ordinary": the mean is unknown and constant within the neighbourhood. The weights sum to 1 through a Lagrange multiplier mu: (C + noise I) w + mu = c. The error variance is prior - w·c - mu.

    Returns the weights, shape (targets, stations), and the error variance, shape (targets,).
    """
    k = cov_nn.shape[0]
    a = cov_nn + noise * np.eye(k)
    if constraint == "simple":
        w = dense_solve(a, cov_tn.T, assume_a="pos").T
        variance = prior - np.sum(w * cov_tn, axis=1)
    elif constraint == "ordinary":
        system = np.ones((k + 1, k + 1))
        system[:k, :k] = a
        system[k, k] = 0.0
        solution = np.linalg.solve(system, np.vstack([cov_tn.T, np.ones((1, cov_tn.shape[0]))]))
        w, mu = solution[:k].T, solution[k]
        variance = prior - np.sum(w * cov_tn, axis=1) - mu
    else:
        raise ValueError(f"Unknown constraint: {constraint!r}")
    return w, np.maximum(variance, 0.0)


def ordinary_kriging_variogram(gamma_nn: np.ndarray, gamma_tn: np.ndarray, noise: float) -> tuple[np.ndarray, np.ndarray]:
    """Ordinary kriging, semivariance form, for unbounded variograms (top-kriging).

    Minimising the variance of sum_i w_i Y_i - Z_0 under sum_i w_i = 1 gives sum_j (gamma_ij - noise delta_ij) w_j + mu = gamma_i0, and an error variance of sum_i w_i gamma_i0 + mu. The article writes (K + O) w = k (equation 7). In semivariance, the data matrix is gamma_ij + O off the diagonal and 0 on it; under sum w = 1, adding O everywhere only shifts mu, so the term that matters is -O on the diagonal. For a bounded variogram, this system and `krige(..., "ordinary")` give the same weights.
    """
    k = gamma_nn.shape[0]
    system = np.ones((k + 1, k + 1))
    system[:k, :k] = gamma_nn - noise * np.eye(k)
    system[k, k] = 0.0
    solution = np.linalg.solve(system, np.vstack([gamma_tn.T, np.ones((1, gamma_tn.shape[0]))]))
    w, mu = solution[:k].T, solution[k]
    return w, np.maximum(np.sum(w * gamma_tn, axis=1) + mu, 0.0)


def local_solver(distances_to: np.ndarray, n_neighbours: int | None, block: Block) -> Solver:
    """Solver for `apply_daily` that keeps, for each target, the n nearest observed stations.

    `block(stations, targets)` receives station indices (into all stations) and target indices, and returns weights (targets, stations) and variances (targets,). Targets that share the same neighbourhood are solved together. With n_neighbours None, every target uses every observed station.
    """
    n_targets = distances_to.shape[0]

    def solve(valid):
        valid_idx = np.flatnonzero(valid)
        if n_neighbours is None or n_neighbours >= valid_idx.size:
            return block(valid_idx, np.arange(n_targets))
        idx = nearest_valid(distances_to, valid, n_neighbours)
        weights = np.zeros((n_targets, valid_idx.size))
        variance = np.empty(n_targets)
        sets, members = np.unique(np.sort(idx, axis=1), axis=0, return_inverse=True)
        members = members.reshape(-1)
        for s, neighbours in enumerate(sets):
            rows = np.flatnonzero(members == s)
            w, v = block(valid_idx[neighbours], rows)
            weights[np.ix_(rows, neighbours)] = w
            variance[rows] = v
        return weights, variance

    return solve


def covariance_solver(cov_oo: np.ndarray, cov_to: np.ndarray, distances_to: np.ndarray, n_neighbours: int | None, noise: float, prior: float, constraint: Constraint, scale: float = 1.0) -> Solver:
    """Local kriging solver in covariance form. Variances are multiplied by `scale` to return them in the squared unit of the values."""

    def block(stations, targets):
        w, v = krige(cov_oo[np.ix_(stations, stations)], cov_to[np.ix_(targets, stations)], noise, prior, constraint)
        return w, scale * v

    return local_solver(distances_to, n_neighbours, block)


def _check_constraint(constraint: Constraint, field: Field) -> None:
    if constraint not in ("simple", "ordinary"):
        raise ValueError(f"Unknown constraint: {constraint!r}")
    if constraint == "simple" and field != "departure":
        raise ValueError("Simple kriging assumes a zero-mean field: use field='departure'")


class OrdinaryKriging(LinearInterpolator):
    """Local kriging with uncertain data (OK in the article).

    The variogram is climatological: a single variogram for all days, fitted on semivariances divided by the variance of each day (equation 10). Station pairs fall into `variogram_classes` distance classes with equal counts, and only pairs closer than `max_distance_fraction` times the largest distance contribute. The model is exponential, gamma(h) = c + a (1 - exp(-h/b)) (equation 12). The system is solved in covariance form, C(h) = a exp(-h/b) between distinct sites and a + c at a site.

    Parameters
    ----------
    n_neighbours : int or None
        Neighbourhood size, 5 in the article. None: all observed stations.
    distance : callable
        Distance between sites, see `rainette.distances`. Centroid distance by default.
    field : "value" or "departure"
        "value" interpolates the observations, as in the article. "departure" interpolates obs - background.
    constraint : "ordinary" or "simple"
        "ordinary" (article) makes the weights sum to 1. "simple" assumes a zero mean and requires field="departure".
    obs_error_var : float
        Measurement-error variance, in the squared unit of the values. The default, 0.01, is that of the article for ln(Q/A) (equation 4).
    variogram : dict or None
        Imposed parameters {"a", "b", "c"}. `fit` then estimates only the daily variance scale.
    """

    def __init__(self, n_neighbours: int | None = 5, distance: Distance = euclidean, field: Field = "value", constraint: Constraint = "ordinary", obs_error_var: float = 0.01, variogram_classes: int = 20, max_distance_fraction: float = 0.5, variogram: dict[str, float] | None = None, label: str | None = None):
        _check_constraint(constraint, field)
        self.n_neighbours = n_neighbours
        self.distance = distance
        self.field = field
        self.constraint = constraint
        self.obs_error_var = obs_error_var
        self.variogram_classes = variogram_classes
        self.max_distance_fraction = max_distance_fraction
        self.variogram = variogram
        self.label = label
        self.variogram_: dict[str, float] | None = None

    def __repr__(self) -> str:
        return f"OrdinaryKriging(n={self.n_neighbours}, {describe(self.distance)}, field={self.field}, {self.constraint})"

    def gamma(self, h: np.ndarray) -> np.ndarray:
        p = self.variogram_
        return p["c"] + p["a"] * (1.0 - np.exp(-np.asarray(h, dtype=float) / p["b"]))

    def fit(self, stations: Sites) -> OrdinaryKriging:
        field = self._station_field(stations)
        # Semivariances are divided by the variance of the day, so the measurement error must be too (equation 9)
        self.field_variance_ = mean_daily_variance(field)
        self.obs_error_var_ = self.obs_error_var
        self.prior_var_ = float(np.nanvar(field))
        if self.variogram:
            self.variogram_ = {k: float(self.variogram[k]) for k in ("a", "b", "c")}
            return self
        gamma_pairs, count = pair_semivariance(field)
        distances = self.distance(stations, stations)
        iu, ju = np.triu_indices(stations.n, k=1)
        h, g, w = distances[iu, ju], gamma_pairs[iu, ju], count[iu, ju]
        keep = np.isfinite(g) & (h <= self.max_distance_fraction * h.max())
        centers, values, _ = equal_count_classes(h[keep], g[keep], self.variogram_classes, weights=w[keep])
        self.experimental_ = (centers, values)
        hmax = centers.max()

        def residuals(p):
            a, b, c = p
            return c + a * (1.0 - np.exp(-centers / b)) - values

        start = [max(values.max() - values.min(), 1e-3), hmax / 3.0, max(values.min(), 0.0)]
        result = least_squares(residuals, start, bounds=([1e-6, 1e-3 * hmax, 0.0], [10.0 * values.max() + 1.0, 100.0 * hmax, values.max() + 1.0]))
        a, b, c = result.x
        self.variogram_ = {"a": float(a), "b": float(b), "c": float(c)}
        logger.info("%s: a = %.3f, b = %.4g, c = %.3f", self.name, a, b, c)
        return self

    def _solver(self, stations: Sites, targets: Sites) -> Solver:
        if self.variogram_ is None:
            raise RuntimeError("Call fit before predict")
        a, b, c = self.variogram_["a"], self.variogram_["b"], self.variogram_["c"]
        d_oo = check_finite(self.distance(stations, stations), "station-station")
        d_to = check_finite(self.distance(targets, stations), "target-station")
        cov_oo = a * np.exp(-d_oo / b)
        np.fill_diagonal(cov_oo, a + c)
        cov_to = a * np.exp(-d_to / b)
        return covariance_solver(cov_oo, cov_to, d_to, self.n_neighbours, self.obs_error_var / self.field_variance_, a + c, self.constraint, scale=self.field_variance_)
