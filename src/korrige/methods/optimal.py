"""Optimal interpolation of the departures from a background (Lachance-Cloutier et al., 2017).

Port of `pyhydroclim.io_next.LachanceCloutierInterpolator`: same estimates and variances for given parameters, and same fitted parameters with `ecf_estimator="daily_centred"`. The distance is any callable of `korrige.distances`; the weight constraint and the neighbourhood are options shared with `OrdinaryKriging`.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np

from ..distances import Distance, describe, euclidean
from ..sites import Sites
from ..variogram import binned_variogram, centred_class_correlation, daily_centred_correlation, minimize_on_grid, quantile_classes
from .base import Field, LinearInterpolator, Prediction, Solver, check_finite, check_neighbours
from .kriging import Constraint, _check_constraint, covariance_leave_one_out, covariance_solver, warn_if_not_positive_definite

logger = logging.getLogger(__name__)

EcfForm = Literal["soar", "exponential"]
EcfEstimator = Literal["variogram", "daily_centred", "centred_model"]


def ecf(h: np.ndarray, r0: float, l: float, form: EcfForm) -> np.ndarray:
    """Error correlation function R(h).

    "soar": R(h) = R0 (1 + h/L) exp(-h/L), equation 17 of the article (ecf_form = 1 in pyhydroclim).
    "exponential": R(h) = R0 exp(-h/L), operational MATLAB code (ecf_form = 2 in pyhydroclim).
    """
    if form == "soar":
        return r0 * (1.0 + h / l) * np.exp(-h / l)
    if form == "exponential":
        return r0 * np.exp(-h / l)
    raise ValueError(f"Unknown ECF form: {form!r}")


class OptimalInterpolation(LinearInterpolator):
    """Optimal (statistical) interpolation, SI, of the departures between observation and background.

    The analysis at site e is z_e = m_e + sum_i w_i (z_i - m_i), where m is the background (equation 15). With the default simple constraint, the weights solve (rho_oo + sigma²_o/sigma²_b I) w = rho_eo (equation 16), with the stations observed that day. The correlation rho derives from R(h), fitted on the empirical variogram or correlation of the departures.

    Parameters
    ----------
    distance : callable
        Distance between sites, see `korrige.distances`. Centroid distance by default (article).
    ecf_form : "soar" or "exponential"
        Form of the correlation function, see `ecf`.
    ratio_var_bg : float
        Fixed ratio sigma²_o / sigma²_b (0.25 in the article).
    variogram_bins : int
        Number of distance classes of the empirical variogram or correlation.
    r0_bounds : tuple
        Bounds of R0.
    l_bounds : tuple or None
        Bounds of L in the unit of the distance. If None, `l_bounds_fraction` times the largest distance of the variogram.
    l_bounds_fraction : tuple
        Relative bounds of L, used when `l_bounds` is None (hmax_mult_range_bounds in pyhydroclim, where the default is (0.1, 0.5)).
    hmax_divider : float
        The largest distance of the variogram is the largest station distance divided by this number.
    normalize_variogram : bool
        If True, rho(h) = R(h)/R0 (equation 18) and the nugget 1 - R0 is dropped. If False, rho = 1 at zero distance and R(h) beyond.
    ecf_params : dict or None
        Imposed R0 and L, for instance {"r0": 0.55, "l": 33.82}. `fit` then fits nothing but sigma²_b.
    ecf_grid : tuple
        Points of the starting grid of the fit, in R0 then in log(L).
    ecf_estimator : "variogram", "daily_centred" or "centred_model"
        How R0 and L are estimated. Unused when `ecf_params` is given.

        - "variogram" (default) pools pairs and days and fits gamma(h) = sigma² (1 - R(h)). An error shared by all stations on a day stays in the variogram: it keeps the correlation high at long distance and lengthens L.
        - "daily_centred" centres the departures on their spatial mean day by day and fits R(h) to the empirical correlation, see `daily_centred_correlation`. Same as "centre_quotidien" in pyhydroclim. The centring removes the shared error, but it also removes part of the correlated error and makes the correlation negative at long distance, which R(h) cannot follow: L is underestimated unless it is much shorter than the extent of the network.
        - "centred_model" uses the same empirical correlation and fits it with what R(h) becomes once centred the same way, see `centred_class_correlation`. It is not biased by the centring nor by a shared error. With a shared error, prefer `constraint="ordinary"`, since the fitted R(h) leaves that error out.

        Both centred estimators need days with at least `variogram_bins` observed stations.
    constraint : "simple" or "ordinary"
        "simple" (article): the departures have zero mean and the correction vanishes far from the stations. "ordinary": the weights sum to 1, the error mean is re-estimated locally.
    n_neighbours : int or None
        Number of nearest observed stations used for each target. None (article): all of them.
    """

    field: Field = "departure"

    def __init__(
        self,
        distance: Distance = euclidean,
        ecf_form: EcfForm = "soar",
        ratio_var_bg: float = 0.25,
        variogram_bins: int = 20,
        r0_bounds: tuple[float, float] = (0.1, 1.0),
        l_bounds: tuple[float, float] | None = None,
        l_bounds_fraction: tuple[float, float] = (0.05, 3.0),
        hmax_divider: float = 2.0,
        normalize_variogram: bool = True,
        ecf_params: dict[str, float] | None = None,
        ecf_grid: tuple[int, int] = (23, 41),
        constraint: Constraint = "simple",
        n_neighbours: int | None = None,
        label: str | None = None,
        ecf_estimator: EcfEstimator = "variogram",
    ):
        _check_constraint(constraint, "departure")
        check_neighbours(n_neighbours)
        if ecf_estimator not in ("variogram", "daily_centred", "centred_model"):
            raise ValueError(f"Unknown ECF estimator: {ecf_estimator!r}")
        if ecf_form not in ("soar", "exponential"):
            raise ValueError(f"Unknown ECF form: {ecf_form!r}")
        if ratio_var_bg < 0:
            raise ValueError(f"ratio_var_bg must not be negative, got {ratio_var_bg}")
        for name, bounds, lowest in (("r0_bounds", r0_bounds, 0.0), ("l_bounds", l_bounds, None), ("l_bounds_fraction", l_bounds_fraction, None)):
            if bounds is not None and not (bounds[0] < bounds[1] and (bounds[0] > 0 if lowest is None else bounds[0] >= lowest)):
                raise ValueError(f"{name} must be two increasing {'positive ' if lowest is None else ''}numbers, got {bounds}")
        self.ecf_estimator = ecf_estimator
        self.distance = distance
        self.ecf_form = ecf_form
        self.ratio_var_bg = ratio_var_bg
        self.variogram_bins = variogram_bins
        self.r0_bounds = r0_bounds
        self.l_bounds = l_bounds
        self.l_bounds_fraction = l_bounds_fraction
        self.hmax_divider = hmax_divider
        self.normalize_variogram = normalize_variogram
        self.ecf_params = ecf_params
        self.ecf_grid = ecf_grid
        self.constraint = constraint
        self.n_neighbours = n_neighbours
        self.label = label
        self.ecf_params_: dict[str, float] | None = None

    def __repr__(self) -> str:
        extra = "" if self.constraint == "simple" and self.n_neighbours is None else f", {self.constraint}, n={self.n_neighbours}"
        if self.ecf_estimator != "variogram":
            extra = f", {self.ecf_estimator}{extra}"
        return f"OptimalInterpolation({describe(self.distance)}, {self.ecf_form}, ratio={self.ratio_var_bg}{extra})"

    def fit(self, stations: Sites) -> OptimalInterpolation:
        """Estimates sigma²_b and the parameters R0 and L.

        `variogram_` holds the class centres and semivariances of the departures. With the centred estimators, `correlogram_` holds the class centres, correlations and weights used for the fit, and `correlogram_fit_` the correlation of each class given by the fitted parameters; both are None otherwise.
        """
        departures = stations.departures()
        if stations.n < 2 and not self.ecf_params:
            raise ValueError("Fitting the correlation function needs at least two stations: give ecf_params instead")
        # The variance of the departures is sigma²_b + sigma²_o = sigma²_b (1 + ratio)
        self.sigma2_innovations_ = float(np.nanvar(departures))
        self.sigma2_b_ = self.sigma2_innovations_ / (1.0 + self.ratio_var_bg)
        self.prior_var_ = self.sigma2_b_
        self.obs_error_var_ = self.sigma2_b_ * self.ratio_var_bg
        distances = check_finite(self.distance(stations, stations), "station-station")
        self.variogram_ = binned_variogram(distances, departures, self.variogram_bins, self.hmax_divider) if stations.n > 1 else None
        self.correlogram_ = self.correlogram_fit_ = None
        if self.ecf_params:
            self.ecf_params_ = {"r0": float(self.ecf_params["r0"]), "l": float(self.ecf_params["l"])}
        elif self.ecf_estimator == "variogram" and self.variogram_ is not None:
            self.ecf_params_ = self._fit_ecf(*self.variogram_, self.sigma2_innovations_)
        else:
            self.correlogram_ = daily_centred_correlation(distances, departures, self.variogram_bins, self.hmax_divider)
            self.ecf_params_, self.correlogram_fit_ = self._fit_correlation(distances, departures, *self.correlogram_)
        logger.info("%s: R0 = %.3f, L = %.4g", self.name, self.ecf_params_["r0"], self.ecf_params_["l"])
        warn_if_not_positive_definite(self.correlation(distances), f"The {self.ecf_form} correlation with the {describe(self.distance)} distance")
        return self

    def _fit_ecf(self, centers: np.ndarray, gamma: np.ndarray, sigma2: float) -> dict[str, float]:
        """Fits R0 and L by least squares between gamma(h) and sigma² (1 - R(h)) at the class centres, sigma² fixed to the variance of the departures."""
        keep = np.isfinite(gamma) & (gamma > 0)
        if not keep.any():
            raise ValueError("Empty empirical variogram: no station pair observed on the same day")

        def objective(params):
            r0, l = params
            return float(np.mean((gamma[keep] - sigma2 * (1.0 - ecf(centers[keep], r0, l, self.ecf_form))) ** 2))

        return minimize_on_grid(objective, self.r0_bounds, self._l_bounds(centers.max()), self.ecf_grid)

    def _fit_correlation(self, distances: np.ndarray, departures: np.ndarray, centers: np.ndarray, correlations: np.ndarray, weights: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
        """Fits R0 and L by weighted least squares between the empirical correlation of each class and the model: R(h) at the class centre for "daily_centred", the centred R(h) for "centred_model". Returns the parameters and the model correlation of each class."""
        keep = np.isfinite(centers) & np.isfinite(correlations) & np.isfinite(weights)
        if not keep.any():
            raise ValueError("Empirical correlation without any usable class: at least two usable days are needed")
        if self.ecf_estimator == "daily_centred":

            def model(r0, l):
                return ecf(centers, r0, l, self.ecf_form)

        else:
            # The model is centred over the stations observed at least once, with the pairs and classes of the empirical correlation
            observed = np.isfinite(departures).any(axis=1)
            iu, ju, bins, _ = quantile_classes(distances, self.variogram_bins, self.hmax_divider)
            both = observed[iu] & observed[ju]
            position = np.cumsum(observed) - 1
            iu, ju, bins = position[iu[both]], position[ju[both]], bins[both]
            between = distances[np.ix_(observed, observed)]

            def model(r0, l):
                correlation = ecf(between, r0, l, self.ecf_form)
                np.fill_diagonal(correlation, 1.0)
                return centred_class_correlation(correlation, iu, ju, bins, self.variogram_bins)

        def objective(params):
            return float(np.sum(weights[keep] * (model(*params)[keep] - correlations[keep]) ** 2))

        params = minimize_on_grid(objective, self.r0_bounds, self._l_bounds(centers[keep].max()), self.ecf_grid)
        return params, model(params["r0"], params["l"])

    def _l_bounds(self, hmax: float) -> tuple[float, float]:
        if self.l_bounds is not None:
            return self.l_bounds
        return hmax * self.l_bounds_fraction[0], hmax * self.l_bounds_fraction[1]

    def correlation(self, h: np.ndarray) -> np.ndarray:
        """Correlation rho of the background errors at distance h. Without normalisation, a zero distance means the same site and gives 1."""
        if self.ecf_params_ is None:
            raise RuntimeError("Call fit before predict")
        r0, l = self.ecf_params_["r0"], self.ecf_params_["l"]
        h = np.asarray(h, dtype=float)
        r = ecf(h, r0, l, self.ecf_form)
        if self.normalize_variogram:
            return r / r0
        return np.where(h == 0.0, 1.0, r)

    def _solver(self, stations: Sites, targets: Sites) -> Solver:
        d_oo = check_finite(self.distance(stations, stations), "station-station")
        d_to = check_finite(self.distance(targets, stations), "target-station")
        return covariance_solver(self.correlation(d_oo), self.correlation(d_to), d_to, self.n_neighbours, self.ratio_var_bg, 1.0, self.constraint, scale=self.sigma2_b_)

    def _leave_one_out(self, stations: Sites) -> Prediction | None:
        if self.n_neighbours is not None:
            return None
        rho = self.correlation(check_finite(self.distance(stations, stations), "station-station"))
        estimate, variance = covariance_leave_one_out(stations.departures(), rho, self.ratio_var_bg, 1.0, self.constraint, scale=self.sigma2_b_)
        return self._prediction(estimate, variance, stations.background)
