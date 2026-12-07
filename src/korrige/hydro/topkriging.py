"""Top-kriging (section 2.3 of Lachance-Cloutier et al., 2017; Skøien et al., 2006): kriging of observations supported by catchments."""

from __future__ import annotations

import logging

import numpy as np
from scipy.optimize import differential_evolution

from ..distances import Distance, euclidean
from ..methods.base import Field, LinearInterpolator, Solver, check_finite, check_neighbours
from ..methods.kriging import local_solver, ordinary_kriging_variogram
from ..sites import Sites
from ..variogram import mean_daily_variance, pair_semivariance

logger = logging.getLogger(__name__)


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
        check_neighbours(n_neighbours)
        if obs_error_var < 0:
            raise ValueError(f"obs_error_var must not be negative, got {obs_error_var}")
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
        area = stations.require_area("TopKriging")
        field = self._station_field(stations)
        self.field_variance_ = mean_daily_variance(field)
        self.obs_error_var_ = self.obs_error_var
        self.prior_var_ = float(np.nanvar(field))
        if self.point_variogram:
            self.point_variogram_ = {k: float(self.point_variogram[k]) for k in ("a", "b", "c", "d")}
            return self
        gamma_pairs, count = pair_semivariance(field)
        distances = euclidean(stations, stations)
        edges = np.quantile(area, np.linspace(0, 1, self.area_classes + 1)[1:-1])
        area_class = np.searchsorted(edges, area, side="right")
        iu, ju = np.triu_indices(stations.n, k=1)
        keep = np.isfinite(gamma_pairs[iu, ju])
        iu, ju = iu[keep], ju[keep]
        small = np.where(area[iu] <= area[ju], iu, ju)
        large = np.where(area[iu] <= area[ju], ju, iu)
        points = []
        for ca in range(self.area_classes):
            for cb in range(ca, self.area_classes):
                group = (area_class[small] == ca) & (area_class[large] == cb)
                if group.sum() < self.distance_classes:
                    continue
                s, l = small[group], large[group]
                h = distances[s, l]
                for chunk in np.array_split(np.argsort(h), self.distance_classes):
                    points.append((h[chunk].mean(), area[s[chunk]].mean(), area[l[chunk]].mean(), np.average(gamma_pairs[s[chunk], l[chunk]], weights=count[s[chunk], l[chunk]]), chunk.size))
        if not points:
            raise ValueError("Too few station pairs to fit the point variogram")
        experimental = np.array(points)
        self.experimental_ = experimental
        h, area_s, area_l, values, n_pairs = experimental.T
        shifted = np.column_stack([h, np.zeros(len(h))])
        hmax = float(distances.max())

        # Distances between the points of the two squares of each class: they do not depend on the parameters
        lag = np.linalg.norm(np.sqrt(area_s)[:, None, None, None] * self._offsets[None, :, None, :] - (shifted[:, None, None, :] + np.sqrt(area_l)[:, None, None, None] * self._offsets[None, None, :, :]), axis=-1)

        def objective(log_params):
            params = (np.exp(log_params[0]), log_params[1], np.exp(log_params[2]), log_params[3])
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
        station_area = stations.require_area("TopKriging")
        target_area = targets.require_area("TopKriging")
        params = self._params()
        gamma_oo = self.regularized(stations.coords, station_area, stations.coords, station_area, params)
        np.fill_diagonal(gamma_oo, 0.0)
        gamma_to = self.regularized(targets.coords, target_area, stations.coords, station_area, params)
        d_to = check_finite(self.distance(targets, stations), "target-station")
        noise = self.obs_error_var / self.field_variance_

        def block(st, tg):
            w, v = ordinary_kriging_variogram(gamma_oo[np.ix_(st, st)], gamma_to[np.ix_(tg, st)], noise)
            return w, self.field_variance_ * v

        return local_solver(d_to, self.n_neighbours, block)
