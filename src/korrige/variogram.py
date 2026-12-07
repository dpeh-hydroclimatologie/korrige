"""Empirical variograms and the fitting of their parameters."""

from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
from scipy.optimize import minimize


def pair_semivariance(field: np.ndarray, normalize_daily: bool = True, min_days: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Climatological semivariance of each station pair.

    For day t and pair (i, j), gamma = (f_i - f_j)² / 2, divided by the variance among stations that day if `normalize_daily` (equation 10 of the article). The semivariance of a pair is the mean over the days when both stations are observed.

    Returns the (stations, stations) matrix of semivariances, NaN for a pair observed together fewer than `min_days` days, and the matrix of the number of common days.
    """
    f = np.asarray(field, dtype=float)
    valid = np.isfinite(f)
    if normalize_daily:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            daily_var = np.nanvar(f, axis=0, ddof=1)
        usable = np.isfinite(daily_var) & (daily_var > 0) & (valid.sum(axis=0) >= 2)
        f = np.where(usable[None, :], f / np.sqrt(np.where(usable, daily_var, 1.0))[None, :], np.nan)
        valid = np.isfinite(f)
    g = np.where(valid, f, 0.0)
    v = valid.astype(float)
    count = v @ v.T
    squares = (g**2) @ v.T
    sum_sq = squares + squares.T - 2.0 * (g @ g.T)
    with np.errstate(invalid="ignore", divide="ignore"):
        gamma = 0.5 * sum_sq / count
    gamma[count < max(min_days, 1)] = np.nan
    np.fill_diagonal(gamma, 0.0)
    return gamma, count


def mean_daily_variance(field: np.ndarray) -> float:
    """Mean over days of the variance among stations, to bring a normalised semivariance back to field units."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        daily_var = np.nanvar(field, axis=0, ddof=1)
    daily_var = daily_var[np.isfinite(daily_var) & (np.isfinite(field).sum(axis=0) >= 2)]
    if daily_var.size == 0:
        raise ValueError("No pair of stations observed on the same day: the variogram needs at least two stations with common days")
    return float(np.mean(daily_var))


def equal_count_classes(distances: np.ndarray, values: np.ndarray, n_classes: int, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Groups pairs into distance classes holding the same number of pairs. Returns the mean distance, the mean value (weighted by `weights`) and the number of pairs of each class."""
    order = np.argsort(distances)
    groups = np.array_split(order, min(n_classes, len(order)))
    w = np.ones_like(values) if weights is None else weights
    h = np.array([distances[g].mean() for g in groups])
    gamma = np.array([np.average(values[g], weights=w[g]) for g in groups])
    n = np.array([len(g) for g in groups])
    return h, gamma, n


def binned_variogram(distances: np.ndarray, departures: np.ndarray, n_bins: int, hmax_divider: float) -> tuple[np.ndarray, np.ndarray]:
    """Empirical variogram of the departures, classes of equal width.

    For a station pair and a day, gamma is half the squared difference of the two departures. Classes run from 0 to hmax, the largest station distance divided by `hmax_divider`; farther pairs are left out. In each class, gamma is the mean over pairs and days where both departures exist. An empty class gives NaN.

    `LachanceCloutierInterpolator` of pyhydroclim puts the pairs beyond hmax in the last class, which then holds pairs much farther apart than its centre says. The two variograms differ in that class only.
    """
    n = distances.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    pair_d = distances[iu, ju]
    hmax = pair_d.max() / hmax_divider
    edges = np.linspace(0.0, hmax, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    near = pair_d <= hmax
    bins = np.clip(np.digitize(pair_d, edges) - 1, 0, n_bins - 1)[near]
    valid = np.isfinite(departures)
    g = np.where(valid, departures, 0.0)
    v = valid.astype(float)
    count = (v @ v.T)[iu, ju][near]
    squares = (g**2) @ v.T
    sum_sq = (squares + squares.T - 2.0 * (g @ g.T))[iu, ju][near]
    total = np.bincount(bins, weights=0.5 * sum_sq, minlength=n_bins)
    days = np.bincount(bins, weights=count, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        gamma = np.where(days > 0, total / days, np.nan)
    return centers, gamma


def quantile_classes(distances: np.ndarray, n_bins: int, hmax_divider: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pairs of distinct stations closer than the largest station distance divided by `hmax_divider`, in `n_bins` distance classes of equal count. Returns the two station indices of each pair, its class, and the mean distance of each class (NaN for an empty class)."""
    iu, ju = np.triu_indices(distances.shape[0], k=1)
    h = distances[iu, ju]
    keep = h < h.max() / hmax_divider
    iu, ju, h = iu[keep], ju[keep], h[keep]
    edges = np.quantile(h, np.linspace(0.0, 1.0, n_bins + 1))
    bins = np.clip(np.searchsorted(edges, h, side="right") - 1, 0, n_bins - 1)
    centers = np.array([h[bins == b].mean() if np.any(bins == b) else np.nan for b in range(n_bins)])
    return iu, ju, bins, centers


def centred_class_correlation(correlation: np.ndarray, iu: np.ndarray, ju: np.ndarray, bins: np.ndarray, n_bins: int) -> np.ndarray:
    """Class correlations that `daily_centred_correlation` is expected to give for a field of correlation matrix `correlation` (stations x stations, 1 on the diagonal).

    Centring a field on its spatial mean changes its correlation. With H = I - 11'/n, the centred field has covariance H C H, and the expected variance of a day is trace(H C H) / (n - 1). The correlation of a class is the mean of H C H over its pairs, divided by that variance. A component shared by all stations on a day is a multiple of 11' and vanishes in H C H, as it does in the centred data. The expectation assumes that all stations are observed together.
    """
    row = correlation.mean(axis=1)
    centred = correlation - row[:, None] - row[None, :] + correlation.mean()
    centred = centred / (np.trace(centred) / (correlation.shape[0] - 1))
    sums = np.bincount(bins, weights=centred[iu, ju], minlength=n_bins)
    counts = np.bincount(bins, minlength=n_bins)
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def daily_centred_correlation(distances: np.ndarray, departures: np.ndarray, n_bins: int, hmax_divider: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Empirical correlation of the departures centred day by day (`ecf_estimator="centre_quotidien"` of `LachanceCloutierInterpolator`, from the MATLAB code).

    On each day with at least `n_bins` observed stations and a positive variance, the departures are centred on their spatial mean and the product of each pair of distinct stations is divided by the spatial variance of the day. Pairs at least as far as the largest station distance divided by `hmax_divider` are left out. The others fall into `n_bins` classes of equal count, from the distance quantiles. The correlation of a class is the mean over days of the daily mean.

    Returns the mean distance of each class, its correlation, and its weight: the inverse of the variance of the correlation among days, normalised to sum to 1.
    """
    iu, ju, bins, centers = quantile_classes(distances, n_bins, hmax_divider)
    min_stations = max(n_bins, 2)
    daily = []
    for d in departures.T:
        valid = np.isfinite(d)
        if valid.sum() < min_stations:
            continue
        variance = np.nanvar(d, ddof=1)
        if not variance > 0:
            continue
        centred = d - np.nanmean(d)
        pair_ok = valid[iu] & valid[ju]
        product = centred[iu[pair_ok]] * centred[ju[pair_ok]] / variance
        sums = np.bincount(bins[pair_ok], weights=product, minlength=n_bins)
        counts = np.bincount(bins[pair_ok], minlength=n_bins)
        daily.append(np.where(counts > 0, sums / np.maximum(counts, 1), np.nan))
    if not daily:
        raise ValueError(f"No day with at least {min_stations} observed stations to estimate the correlation")
    stacked = np.array(daily)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        correlations = np.nanmean(stacked, axis=0)
        variance = np.nanvar(stacked, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.where(variance > 0, 1.0 / variance, np.nan)
        weights = weights / np.nansum(weights)
    return centers, correlations, weights


def minimize_on_grid(objective: Callable[[tuple[float, float]], float], r0_bounds: tuple[float, float], l_bounds: tuple[float, float], grid: tuple[int, int] = (23, 41)) -> dict[str, float]:
    """Minimises the objective over (r0, l): coarse grid, then L-BFGS-B with l in log.

    r0 lies between 0 and 1 while l is a distance, often orders of magnitude larger. Optimised as is, the finite differences of L-BFGS-B see an almost flat slope along l. In log, both parameters have comparable scales. The grid guarantees a good starting point even when the objective is flat in one direction. If the optimiser fails, the best grid point is kept.
    """
    log_l_bounds = (np.log(l_bounds[0]), np.log(l_bounds[1]))
    grid_r0 = np.linspace(*r0_bounds, grid[0])
    grid_log_l = np.linspace(*log_l_bounds, grid[1])
    values = np.array([[objective((r0, np.exp(ll))) for ll in grid_log_l] for r0 in grid_r0])
    i, j = np.unravel_index(np.nanargmin(values), values.shape)
    best = np.array([grid_r0[i], grid_log_l[j]])
    best_value = values[i, j]
    try:
        result = minimize(lambda p: objective((p[0], np.exp(p[1]))), best, bounds=[r0_bounds, log_l_bounds], method="L-BFGS-B")
        if result.success and result.fun <= best_value:
            best = result.x
        elif not result.success:
            warnings.warn(f"ECF optimisation did not converge ({result.message}): best grid point kept.", stacklevel=2)
    except Exception as exc:
        warnings.warn(f"ECF optimisation failed ({exc}): best grid point kept.", stacklevel=2)
    r0_opt, l_opt = float(best[0]), float(np.exp(best[1]))
    for name, value, (low, high) in (("r0", r0_opt, r0_bounds), ("l", l_opt, l_bounds)):
        if min(value - low, high - value) <= 1e-3 * (high - low):
            warnings.warn(f"ECF parameter {name} = {value:.4g} at the bound [{low:.4g}, {high:.4g}]: the optimum is set by the bound rather than by the data.", stacklevel=2)
    return {"r0": r0_opt, "l": l_opt}
