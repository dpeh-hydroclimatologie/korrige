"""Optimal interpolation of the departures from a background (Lachance-Cloutier et al., 2017).

Port of `pyhydroclim.io_next.LachanceCloutierInterpolator`, with the same parameters, estimates and variances. The distance is any callable of `rainette.distances`; the weight constraint and the neighbourhood are options shared with `OrdinaryKriging`.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np

from ..distances import Distance, describe, euclidean
from ..sites import Sites
from ..variogram import binned_variogram, minimize_on_grid
from .base import Field, LinearInterpolator, Solver, check_finite
from .kriging import Constraint, _check_constraint, covariance_solver

logger = logging.getLogger(__name__)

EcfForm = Literal["soar", "exponential"]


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

    The analysis at site e is z_e = m_e + sum_i w_i (z_i - m_i), where m is the background (equation 15). With the default simple constraint, the weights solve (rho_oo + sigma²_o/sigma²_b I) w = rho_eo (equation 16), with the stations observed that day. The correlation rho derives from R(h), fitted on the empirical variogram of the departures.

    Parameters
    ----------
    distance : callable
        Distance between sites, see `rainette.distances`. Centroid distance by default (article).
    ecf_form : "soar" or "exponential"
        Form of the correlation function, see `ecf`.
    ratio_var_bg : float
        Fixed ratio sigma²_o / sigma²_b (0.25 in the article).
    variogram_bins : int
        Number of distance classes of the empirical variogram.
    r0_bounds : tuple
        Bounds of R0.
    l_bounds : tuple or None
        Bounds of L in the unit of the distance. If None, `l_bounds_fraction` times the largest distance of the variogram.
    l_bounds_fraction : tuple
        Relative bounds of L, used when `l_bounds` is None (hmax_mult_range_bounds in pyhydroclim).
    hmax_divider : float
        The largest distance of the variogram is the largest station distance divided by this number.
    normalize_variogram : bool
        If True, rho(h) = R(h)/R0 (equation 18) and the nugget 1 - R0 is dropped. If False, rho = 1 at zero distance and R(h) beyond.
    ecf_params : dict or None
        Imposed R0 and L, for instance {"r0": 0.55, "l": 33.82}. `fit` then fits nothing but sigma²_b.
    ecf_grid : tuple
        Points of the starting grid of the fit, in R0 then in log(L).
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
        l_bounds_fraction: tuple[float, float] = (0.1, 0.5),
        hmax_divider: float = 2.0,
        normalize_variogram: bool = True,
        ecf_params: dict[str, float] | None = None,
        ecf_grid: tuple[int, int] = (23, 41),
        constraint: Constraint = "simple",
        n_neighbours: int | None = None,
        label: str | None = None,
    ):
        _check_constraint(constraint, "departure")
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
        return f"OptimalInterpolation({describe(self.distance)}, {self.ecf_form}, ratio={self.ratio_var_bg}{extra})"

    def fit(self, stations: Sites) -> OptimalInterpolation:
        """Estimates sigma²_b, the empirical variogram of the departures and the parameters R0 and L."""
        departures = stations.departures()
        # The variance of the departures is sigma²_b + sigma²_o = sigma²_b (1 + ratio)
        self.sigma2_innovations_ = float(np.nanvar(departures))
        self.sigma2_b_ = self.sigma2_innovations_ / (1.0 + self.ratio_var_bg)
        self.prior_var_ = self.sigma2_b_
        self.obs_error_var_ = self.sigma2_b_ * self.ratio_var_bg
        self.variogram_ = binned_variogram(self.distance(stations, stations), departures, self.variogram_bins, self.hmax_divider)
        if self.ecf_params:
            self.ecf_params_ = {"r0": float(self.ecf_params["r0"]), "l": float(self.ecf_params["l"])}
        else:
            self.ecf_params_ = self._fit_ecf(*self.variogram_, self.sigma2_innovations_)
        logger.info("%s: R0 = %.3f, L = %.4g", self.name, self.ecf_params_["r0"], self.ecf_params_["l"])
        return self

    def _fit_ecf(self, centers: np.ndarray, gamma: np.ndarray, sigma2: float) -> dict[str, float]:
        """Fits R0 and L by least squares between gamma(h) and sigma² (1 - R(h)) at the class centres, sigma² fixed to the variance of the departures."""
        keep = np.isfinite(gamma) & (gamma > 0)
        if not keep.any():
            raise ValueError("Empty empirical variogram: no station pair observed on the same day")

        def objective(params):
            r0, l = params
            return float(np.mean((gamma[keep] - sigma2 * (1.0 - ecf(centers[keep], r0, l, self.ecf_form))) ** 2))

        if self.l_bounds is not None:
            l_bounds = self.l_bounds
        else:
            hmax = centers.max()
            l_bounds = (hmax * self.l_bounds_fraction[0], hmax * self.l_bounds_fraction[1])
        return minimize_on_grid(objective, self.r0_bounds, l_bounds, self.ecf_grid)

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
