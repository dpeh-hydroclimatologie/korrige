"""Leave-one-out cross-validation and per-station scores."""

from __future__ import annotations

import copy
import logging
import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from .methods.base import Interpolator
from .sites import Sites

logger = logging.getLogger(__name__)


@dataclass
class LooResult:
    """Cross-validated estimates. Arrays of shape (stations, days), on the scale of the observations."""

    method: str
    ids: np.ndarray
    time: np.ndarray | None
    obs: np.ndarray
    value: np.ndarray
    error_var: np.ndarray | None
    obs_error_var: float
    refit: bool
    seconds: float


def leave_one_out(method: Interpolator, stations: Sites, refit: bool = False) -> LooResult:
    """Removes each station in turn and estimates it from the others, day by day.

    The method passed is not modified: as `cross_val_score` in scikit-learn, the function fits a copy. With `refit=False`, the parameters are fitted once with all stations, as in the article: the validation is then slightly optimistic. With `refit=True`, they are refitted without the removed station, at the cost of one fit per station. Distances built from the stations (Gower ranges, normalisation scales) are not rebuilt.

    The target only receives its background, never its observation. Kriging methods that use all observed stations (`n_neighbours=None`) and are not refitted compute the same estimates in closed form, without one prediction per station.
    """
    started = time.perf_counter()
    if stations.obs is None:
        raise ValueError("Cross-validation requires observations")
    method = copy.deepcopy(method)
    if not refit:
        method.fit(stations)
        prediction = method._leave_one_out(stations)
        if prediction is not None:
            seconds = time.perf_counter() - started
            logger.info("%s: cross-validation in %.1f s", method.name, seconds)
            return LooResult(method.name, stations.ids, stations.time, stations.obs, prediction.value, prediction.error_var, prediction.obs_error_var, refit, seconds)
    n = stations.n
    estimate = np.full_like(stations.obs, np.nan)
    error_var = None
    obs_error_var = 0.0
    for k in range(n):
        others = np.arange(n) != k
        train = stations.subset(others)
        target = stations.subset([k]).drop_observations()
        model = copy.deepcopy(method).fit(train) if refit else method
        prediction = model.predict(train, target)
        estimate[k] = prediction.value[0]
        if prediction.error_var is not None:
            if error_var is None:
                error_var = np.full_like(estimate, np.nan)
            error_var[k] = prediction.error_var[0]
        obs_error_var = prediction.obs_error_var
    seconds = time.perf_counter() - started
    logger.info("%s: cross-validation in %.1f s", method.name, seconds)
    return LooResult(method.name, stations.ids, stations.time, stations.obs, estimate, error_var, obs_error_var, refit, seconds)


def scores(result: LooResult, min_days: int = 365) -> pd.DataFrame:
    """Per-station scores on the values as interpolated, as a pandas DataFrame. A score that cannot be computed is NaN.

    - bias: mean of estimate - observation.
    - rmse and mae: root mean square and mean absolute errors.
    - r: correlation between observation and estimate.
    - coverage_50 and coverage_90: share of observations inside the centred 50 % and 90 % predictive intervals, when the method gives an error variance. The predictive variance of an observation is error_var + obs_error_var.

    A station observed fewer than `min_days` days gets no score. The days used are those where both the observation and the estimate exist.
    """
    rows = []
    if result.error_var is not None:
        with np.errstate(invalid="ignore"):
            standardised = (result.obs - result.value) / np.sqrt(result.error_var + result.obs_error_var)
    for k, station in enumerate(result.ids):
        ok = np.isfinite(result.obs[k]) & np.isfinite(result.value[k])
        row = {"method": result.method, "station": str(station), "n_days": int(ok.sum())}
        if ok.sum() >= min_days:
            obs, estimate = result.obs[k, ok], result.value[k, ok]
            error = estimate - obs
            row.update(bias=float(error.mean()), rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.abs(error).mean()), r=float(np.corrcoef(obs, estimate)[0, 1]))
            if result.error_var is not None:
                zs = standardised[k, ok]
                zs = zs[np.isfinite(zs)]
                row.update(coverage_50=float(np.mean(np.abs(zs) <= norm.ppf(0.75))), coverage_90=float(np.mean(np.abs(zs) <= norm.ppf(0.95))))
        rows.append(row)
    if rows and max(int(ok.sum()) for ok in np.isfinite(result.obs) & np.isfinite(result.value)) < min_days:
        warnings.warn(f"No station has min_days = {min_days} days with both an observation and an estimate: every score is NaN. Lower min_days.", stacklevel=2)
    score_columns = ["bias", "rmse", "mae", "r", "coverage_50", "coverage_90"]
    table = pd.DataFrame(rows, columns=["method", "station", "n_days", *score_columns])
    return table.astype({"n_days": "int64", **{name: "float64" for name in score_columns}})
