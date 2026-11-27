"""Kriging with uncertain data: shared solvers, ordinary kriging and top-kriging (sections 2.2 and 2.3 of Lachance-Cloutier et al., 2017)."""

from __future__ import annotations

import logging
from typing import Callable, Literal

import numpy as np
from scipy.linalg import solve as dense_solve
from scipy.optimize import differential_evolution, least_squares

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

    - "simple": the field has a known zero mean, as the model error in optimal interpolation. (C + noise I) w = c, and the error variance is prior - w·c. Far from the stations, the weights vanish.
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
    """Local kriging solver in covariance form. Variances are multiplied by `scale` to return them in ln(Q/A)²."""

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
        "value" interpolates ln(Q/A) as in the article. "departure" interpolates the model error.
    constraint : "ordinary" or "simple"
        "ordinary" (article) makes the weights sum to 1. "simple" assumes a zero mean and requires field="departure".
    obs_error_var : float
        Measurement-error variance in ln(Q/A)², 0.01 in the article (equation 4).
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


def point_variogram(h: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Point variogram gamma_p(h) = a h^b (1 - exp(-(h/c)^d)), the form of Skøien et al. (2006) used in the article (equation 14), without nugget."""
    h = np.asarray(h, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(h > 0, a * h**b * (1.0 - np.exp(-((h / c) ** d))), 0.0)


def square_offsets(n_points: int) -> np.ndarray:
    """Points of an n by n grid in the centred unit square, shape (n², 2)."""
    u = (np.arange(n_points) + 0.5) / n_points - 0.5
    gx, gy = np.meshgrid(u, u)
    return np.column_stack([gx.ravel(), gy.ravel()])


class TopKriging(LinearInterpolator):
    """Top-kriging with uncertain data (TK in the article, Skøien et al., 2006).

    The catchment of a station is the support of the measurement. The semivariance between two catchments regularises the point variogram over their areas (equation 13): gamma_12 = mean of gamma_p over A1 x A2 - (mean over A1 x A1 + mean over A2 x A2) / 2. The point variogram is unbounded, so the system is the ordinary kriging system in semivariance form; there is no simple-kriging variant.

    Each catchment is a square of area A centred on its centroid, discretised into `n_points` x `n_points` points. The article uses such squares to illustrate the regularisation (figure 3b). True catchment outlines would better represent nested catchments.

    Fitting: climatological normalised semivariances of each station pair, grouped by the area classes of the two catchments (`area_classes` classes of equal count, 3 in the article, hence 6 class pairs), then into `distance_classes` equal-count distance classes within each group (10 in the article). The point-variogram parameters minimise the squared error between these values and the regularisation over squares of the mean areas of each class. The article uses SCE-UA; this code uses scipy's differential evolution.

    `distance` only selects the neighbourhood (centroid distance by default).
    """

    def __init__(self, n_neighbours: int | None = 5, field: Field = "value", obs_error_var: float = 0.01, n_points: int = 5, area_classes: int = 3, distance_classes: int = 10, point_variogram: dict[str, float] | None = None, distance: Distance = euclidean, seed: int = 0, label: str | None = None):
        self.n_neighbours = n_neighbours
        self.field = field
        self.obs_error_var = obs_error_var
        self.n_points = n_points
        self.area_classes = area_classes
        self.distance_classes = distance_classes
        self.point_variogram = point_variogram
        self.distance = distance
        self.seed = seed
        self.label = label
        self._offsets = square_offsets(n_points)
        self.point_variogram_: dict[str, float] | None = None

    def __repr__(self) -> str:
        return f"TopKriging(n={self.n_neighbours}, field={self.field})"

    def _within(self, area: np.ndarray, params) -> np.ndarray:
        """Mean of gamma_p between two points of the same square, for each area."""
        lag = np.linalg.norm(self._offsets[:, None] - self._offsets[None], axis=-1).ravel()
        return point_variogram(np.sqrt(np.atleast_1d(area))[:, None] * lag[None, :], *params).mean(axis=1)

    def regularized(self, xy_a: np.ndarray, area_a: np.ndarray, xy_b: np.ndarray, area_b: np.ndarray, params) -> np.ndarray:
        """Regularised semivariance between squares a and b, shape (len(a), len(b))."""
        pts_a = xy_a[:, None, :] + np.sqrt(area_a)[:, None, None] * self._offsets[None]
        pts_b = xy_b[:, None, :] + np.sqrt(area_b)[:, None, None] * self._offsets[None]
        out = np.empty((len(area_a), len(area_b)))
        chunk = max(1, int(2e6 // (len(area_b) * len(self._offsets) ** 2)))
        for start in range(0, len(area_a), chunk):
            block = pts_a[start:start + chunk]
            lag = np.linalg.norm(block[:, None, :, None, :] - pts_b[None, :, None, :, :], axis=-1)
            out[start:start + chunk] = point_variogram(lag, *params).mean(axis=(2, 3))
        return out - 0.5 * (self._within(area_a, params)[:, None] + self._within(area_b, params)[None, :])

    def _params(self):
        p = self.point_variogram_
        return (p["a"], p["b"], p["c"], p["d"])

    def fit(self, stations: Sites) -> TopKriging:
        field = self._station_field(stations)
        self.field_variance_ = mean_daily_variance(field)
        self.obs_error_var_ = self.obs_error_var
        self.prior_var_ = float(np.nanvar(field))
        if self.point_variogram:
            self.point_variogram_ = {k: float(self.point_variogram[k]) for k in ("a", "b", "c", "d")}
            return self
        gamma_pairs, count = pair_semivariance(field)
        distances = euclidean(stations, stations)
        edges = np.quantile(stations.area, np.linspace(0, 1, self.area_classes + 1)[1:-1])
        area_class = np.searchsorted(edges, stations.area, side="right")
        iu, ju = np.triu_indices(stations.n, k=1)
        keep = np.isfinite(gamma_pairs[iu, ju])
        iu, ju = iu[keep], ju[keep]
        small = np.where(stations.area[iu] <= stations.area[ju], iu, ju)
        large = np.where(stations.area[iu] <= stations.area[ju], ju, iu)
        points = []
        for ca in range(self.area_classes):
            for cb in range(ca, self.area_classes):
                group = (area_class[small] == ca) & (area_class[large] == cb)
                if group.sum() < self.distance_classes:
                    continue
                s, l = small[group], large[group]
                h = distances[s, l]
                for chunk in np.array_split(np.argsort(h), self.distance_classes):
                    points.append((h[chunk].mean(), stations.area[s[chunk]].mean(), stations.area[l[chunk]].mean(), np.average(gamma_pairs[s[chunk], l[chunk]], weights=count[s[chunk], l[chunk]]), chunk.size))
        if not points:
            raise ValueError("Too few station pairs to fit the point variogram")
        experimental = np.array(points)
        self.experimental_ = experimental
        h, area_s, area_l, values, n_pairs = experimental.T
        shifted = np.column_stack([h, np.zeros(len(h))])
        hmax = float(distances.max())

        def objective(log_params):
            params = (np.exp(log_params[0]), log_params[1], np.exp(log_params[2]), log_params[3])
            lag = np.linalg.norm(np.sqrt(area_s)[:, None, None, None] * self._offsets[None, :, None, :] - (shifted[:, None, None, :] + np.sqrt(area_l)[:, None, None, None] * self._offsets[None, None, :, :]), axis=-1)
            model = point_variogram(lag, *params).mean(axis=(1, 2)) - 0.5 * (self._within(area_s, params) + self._within(area_l, params))
            return float(np.average((model - values) ** 2, weights=n_pairs))

        bounds = [(np.log(1e-4), np.log(1e2)), (0.0, 1.0), (np.log(1e-2 * hmax), np.log(1e2 * hmax)), (0.1, 2.0)]
        result = differential_evolution(objective, bounds, seed=self.seed, tol=1e-8, maxiter=300, polish=True)
        a, b, c, d = np.exp(result.x[0]), result.x[1], np.exp(result.x[2]), result.x[3]
        self.point_variogram_ = {"a": float(a), "b": float(b), "c": float(c), "d": float(d)}
        self.fit_rmse_ = float(np.sqrt(result.fun))
        logger.info("%s: a = %.4g, b = %.3g, c = %.4g, d = %.3g, rmse %.3g", self.name, a, b, c, d, self.fit_rmse_)
        return self

    def _solver(self, stations: Sites, targets: Sites) -> Solver:
        if self.point_variogram_ is None:
            raise RuntimeError("Call fit before predict")
        params = self._params()
        gamma_oo = self.regularized(stations.coords, stations.area, stations.coords, stations.area, params)
        np.fill_diagonal(gamma_oo, 0.0)
        gamma_to = self.regularized(targets.coords, targets.area, stations.coords, stations.area, params)
        d_to = check_finite(self.distance(targets, stations), "target-station")
        noise = self.obs_error_var / self.field_variance_

        def block(st, tg):
            w, v = ordinary_kriging_variogram(gamma_oo[np.ix_(st, st)], gamma_to[np.ix_(tg, st)], noise)
            return w, self.field_variance_ * v

        return local_solver(d_to, self.n_neighbours, block)
