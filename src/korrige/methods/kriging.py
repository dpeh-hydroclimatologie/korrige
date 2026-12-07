"""Kriging with uncertain data: shared solvers and ordinary kriging (section 2.2 of Lachance-Cloutier et al., 2017)."""

from __future__ import annotations

import logging
import warnings
from typing import Callable, Literal

import numpy as np
from scipy.linalg import eigvalsh
from scipy.linalg import solve as dense_solve
from scipy.optimize import least_squares

from ..distances import Distance, describe, euclidean
from ..sites import Sites
from ..variogram import equal_count_classes, mean_daily_variance, pair_semivariance
from .base import Field, LinearInterpolator, Prediction, Solver, check_finite, check_neighbours, nearest_valid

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


def krige_neighbourhoods(cov_nn: np.ndarray, cov_tn: np.ndarray, noise: float, prior: float, constraint: Constraint) -> tuple[np.ndarray, np.ndarray]:
    """Same as `krige` with one system per target: `cov_nn` has shape (targets, k, k) and `cov_tn` (targets, k), for the k neighbours of each target. All systems are solved in one call."""
    n_targets, k = cov_tn.shape
    a = cov_nn + noise * np.eye(k)
    if constraint == "simple":
        w = np.linalg.solve(a, cov_tn[:, :, None])[:, :, 0]
        variance = prior - np.sum(w * cov_tn, axis=1)
    elif constraint == "ordinary":
        system = np.ones((n_targets, k + 1, k + 1))
        system[:, :k, :k] = a
        system[:, k, k] = 0.0
        solution = np.linalg.solve(system, np.concatenate([cov_tn, np.ones((n_targets, 1))], axis=1)[:, :, None])[:, :, 0]
        w, mu = solution[:, :k], solution[:, k]
        variance = prior - np.sum(w * cov_tn, axis=1) - mu
    else:
        raise ValueError(f"Unknown constraint: {constraint!r}")
    return w, np.maximum(variance, 0.0)


def covariance_solver(cov_oo: np.ndarray, cov_to: np.ndarray, distances_to: np.ndarray, n_neighbours: int | None, noise: float, prior: float, constraint: Constraint, scale: float = 1.0) -> Solver:
    """Local kriging solver in covariance form, for `apply_daily`. Each target uses its `n_neighbours` nearest observed stations, or all of them when None. Variances are multiplied by `scale` to return them in the squared unit of the values."""
    n_targets = cov_to.shape[0]

    def solve(valid):
        valid_idx = np.flatnonzero(valid)
        if n_neighbours is None or n_neighbours >= valid_idx.size:
            w, v = krige(cov_oo[np.ix_(valid_idx, valid_idx)], cov_to[:, valid_idx], noise, prior, constraint)
            return w, scale * v
        neighbours = nearest_valid(distances_to, valid, n_neighbours)
        stations = valid_idx[neighbours]
        weights = np.zeros((n_targets, valid_idx.size))
        variance = np.empty(n_targets)
        # A few million matrix entries at a time, to bound memory on large target sets
        step = max(1, int(4e6 // (n_neighbours + 1) ** 2))
        for start in range(0, n_targets, step):
            rows = slice(start, start + step)
            s = stations[rows]
            w, variance[rows] = krige_neighbourhoods(cov_oo[s[:, :, None], s[:, None, :]], np.take_along_axis(cov_to[rows], s, axis=1), noise, prior, constraint)
            np.put_along_axis(weights[rows], neighbours[rows], w, axis=1)
        return weights, scale * variance

    return solve


def covariance_leave_one_out(field: np.ndarray, cov_oo: np.ndarray, noise: float, prior: float, constraint: Constraint, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Kriging estimate of every station from all the others, day by day, and its error variance, without one system per station.

    For the stations observed on a day, with A = C + noise I and B = A^-1 (or the station block of the inverse of the bordered system for the ordinary constraint), the estimate of station k from the others is y_k - (B y)_k / B_kk, and the error variance of its true value is 1 / B_kk - noise (Dubrule, 1983). A station that is not observed that day is estimated from all the observed ones. The result is NaN for the only station observed on a day and on days without any.

    Returns two arrays of shape (stations, days), the variance multiplied by `scale`. They equal what `krige` gives when each station is removed in turn.
    """
    estimate = np.full(field.shape, np.nan)
    variance = np.full(field.shape, np.nan)
    patterns, inverse = np.unique(np.isfinite(field).T, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    for p, pattern in enumerate(patterns):
        seen, unseen = np.flatnonzero(pattern), np.flatnonzero(~pattern)
        if seen.size == 0:
            continue
        days = np.flatnonzero(inverse == p)
        cov = cov_oo[np.ix_(seen, seen)]
        y = field[np.ix_(seen, days)]
        if seen.size > 1:
            a = cov + noise * np.eye(seen.size)
            if constraint == "simple":
                inv = np.linalg.inv(a)
            elif constraint == "ordinary":
                system = np.ones((seen.size + 1, seen.size + 1))
                system[:-1, :-1] = a
                system[-1, -1] = 0.0
                inv = np.linalg.inv(system)[:-1, :-1]
            else:
                raise ValueError(f"Unknown constraint: {constraint!r}")
            diagonal = np.diag(inv)
            estimate[np.ix_(seen, days)] = y - (inv @ y) / diagonal[:, None]
            # 1 / B_kk - noise takes C_kk as the variance at the station; the last term brings it back to `prior`, as in `krige`
            variance[np.ix_(seen, days)] = (scale * np.maximum(1.0 / diagonal - noise + prior - np.diag(cov), 0.0))[:, None]
        if unseen.size:
            w, v = krige(cov, cov_oo[np.ix_(unseen, seen)], noise, prior, constraint)
            estimate[np.ix_(unseen, days)] = w @ y
            variance[np.ix_(unseen, days)] = scale * v[:, None]
    return estimate, variance


def warn_if_not_positive_definite(correlation: np.ndarray, what: str) -> None:
    """Warns when a correlation matrix between stations has a negative eigenvalue: the correlation model is then not valid for these distances, and the weights and error variances cannot be trusted."""
    if correlation.shape[0] < 2:
        return
    lowest = float(eigvalsh(correlation, subset_by_index=[0, 0])[0])
    if lowest < -1e-8:
        warnings.warn(f"{what} is not positive definite for these stations (smallest eigenvalue {lowest:.2g}): weights and error variances are unreliable. The exponential form stays positive definite with Euclidean, bounding-box and numeric Gower distances.", stacklevel=3)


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
        Distance between sites, see `korrige.distances`. Centroid distance by default.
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
        check_neighbours(n_neighbours)
        if obs_error_var < 0:
            raise ValueError(f"obs_error_var must not be negative, got {obs_error_var}")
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

    def _fitted(self) -> dict[str, float]:
        if self.variogram_ is None:
            raise RuntimeError("Call fit before predict")
        return self.variogram_

    def gamma(self, h: np.ndarray) -> np.ndarray:
        p = self._fitted()
        return p["c"] + p["a"] * (1.0 - np.exp(-np.asarray(h, dtype=float) / p["b"]))

    def fit(self, stations: Sites) -> OrdinaryKriging:
        field = self._station_field(stations)
        if stations.n < 2 and not self.variogram:
            raise ValueError("Fitting the variogram needs at least two stations: give variogram instead")
        # The variogram is fitted on semivariances divided by the variance of each day. The solver brings the measurement error to that scale with the mean of the daily variances, so the weights are the same every day
        self.field_variance_ = mean_daily_variance(field)
        self.obs_error_var_ = self.obs_error_var
        self.prior_var_ = float(np.nanvar(field))
        distances = check_finite(self.distance(stations, stations), "station-station")
        if self.variogram:
            self.variogram_ = {k: float(self.variogram[k]) for k in ("a", "b", "c")}
            warn_if_not_positive_definite(np.exp(-distances / self.variogram_["b"]), f"The exponential covariance with the {describe(self.distance)} distance")
            return self
        gamma_pairs, count = pair_semivariance(field)
        iu, ju = np.triu_indices(stations.n, k=1)
        h, g, w = distances[iu, ju], gamma_pairs[iu, ju], count[iu, ju]
        keep = np.isfinite(g) & (h <= self.max_distance_fraction * h.max()) if h.size else np.zeros(0, dtype=bool)
        if not keep.any():
            raise ValueError("No pair of stations observed on the same day: the variogram needs at least two stations with common days")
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
        warn_if_not_positive_definite(np.exp(-distances / b), f"The exponential covariance with the {describe(self.distance)} distance")
        return self

    def _station_covariance(self, stations: Sites) -> np.ndarray:
        p = self._fitted()
        cov = p["a"] * np.exp(-check_finite(self.distance(stations, stations), "station-station") / p["b"])
        np.fill_diagonal(cov, p["a"] + p["c"])
        return cov

    def _solver(self, stations: Sites, targets: Sites) -> Solver:
        cov_oo = self._station_covariance(stations)
        p = self._fitted()
        a, b, c = p["a"], p["b"], p["c"]
        d_to = check_finite(self.distance(targets, stations), "target-station")
        cov_to = a * np.exp(-d_to / b)
        return covariance_solver(cov_oo, cov_to, d_to, self.n_neighbours, self.obs_error_var / self.field_variance_, a + c, self.constraint, scale=self.field_variance_)

    def _leave_one_out(self, stations: Sites) -> Prediction | None:
        if self.n_neighbours is not None:
            return None
        p = self._fitted()
        prior = p["a"] + p["c"]
        estimate, variance = covariance_leave_one_out(self._station_field(stations), self._station_covariance(stations), self.obs_error_var / self.field_variance_, prior, self.constraint, scale=self.field_variance_)
        return self._prediction(estimate, variance, stations.background)
