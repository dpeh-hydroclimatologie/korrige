"""Leave-one-out cross-validation and per-station scores."""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from .methods.base import Interpolator
from .sites import Sites

logger = logging.getLogger(__name__)


@dataclass
class LooResult:
    """Cross-validated estimates. Arrays of shape (stations, days), in ln(Q/A)."""

    method: str
    ids: np.ndarray
    time: np.ndarray | None
    z_obs: np.ndarray
    z_pred: np.ndarray
    error_var: np.ndarray | None
    obs_error_var: float
    refit: bool
    seconds: float


def leave_one_out(method: Interpolator, stations: Sites, refit: bool = False) -> LooResult:
    """Removes each station in turn and estimates it from the others, day by day.

    With `refit=False`, the parameters are fitted once with all stations, as in the article and in the RQH chain: the validation is then slightly optimistic. With `refit=True`, they are refitted without the removed station, at the cost of one fit per station. Distances built from the stations (Gower ranges, normalisation scales) are not rebuilt.

    The target only receives its simulation, never its observation.
    """
    started = time.perf_counter()
    if not refit:
        method.fit(stations)
    n = stations.n
    z_pred = np.full_like(stations.z_obs, np.nan)
    error_var = None
    obs_error_var = 0.0
    for k in range(n):
        others = np.arange(n) != k
        train = stations.subset(others)
        target = stations.subset([k]).drop_observations()
        model = copy.deepcopy(method).fit(train) if refit else method
        prediction = model.predict(train, target)
        z_pred[k] = prediction.z[0]
        if prediction.error_var is not None:
            if error_var is None:
                error_var = np.full_like(z_pred, np.nan)
            error_var[k] = prediction.error_var[0]
        obs_error_var = prediction.obs_error_var
    seconds = time.perf_counter() - started
    logger.info("%s: cross-validation in %.1f s", method.name, seconds)
    return LooResult(method.name, stations.ids, stations.time, stations.z_obs, z_pred, error_var, obs_error_var, refit, seconds)


def kge_components(obs: np.ndarray, sim: np.ndarray) -> tuple[float, float, float]:
    """Correlation r, ratio of means beta and ratio of coefficients of variation gamma."""
    r = float(np.corrcoef(obs, sim)[0, 1])
    beta = float(sim.mean() / obs.mean())
    gamma = float((sim.std() / sim.mean()) / (obs.std() / obs.mean()))
    return r, beta, gamma


def scores(result: LooResult, min_days: int = 365) -> pd.DataFrame:
    """Per-station scores, on the specific discharge q = exp(z) and on z, as a pandas DataFrame. A score that cannot be computed is NaN.

    - kge_prime: KGE' of Kling et al. (2012), the score of the article (equation 19), on q.
    - kge: KGE of Gupta et al. (2009), on q.
    - r, beta, gamma: components of KGE', on q.
    - nse and nse_log: Nash-Sutcliffe efficiency on q and on z.
    - coverage_50 and coverage_90: share of observations inside the centred 50 % and 90 % predictive intervals, when the method gives an error variance. The predictive variance of an observation is error_var + obs_error_var.

    A station observed fewer than `min_days` days gets no score. The days used are those where both the observation and the estimate exist.
    """
    rows = []
    if result.error_var is not None:
        with np.errstate(invalid="ignore"):
            z_score = (result.z_obs - result.z_pred) / np.sqrt(result.error_var + result.obs_error_var)
    for k, station in enumerate(result.ids):
        ok = np.isfinite(result.z_obs[k]) & np.isfinite(result.z_pred[k])
        row = {"method": result.method, "station": str(station), "n_days": int(ok.sum())}
        if ok.sum() >= min_days:
            zo, zp = result.z_obs[k, ok], result.z_pred[k, ok]
            qo, qp = np.exp(zo), np.exp(zp)
            r, beta, gamma = kge_components(qo, qp)
            row.update(
                kge_prime=1.0 - np.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2),
                kge=1.0 - np.sqrt((r - 1) ** 2 + (qp.std() / qo.std() - 1) ** 2 + (beta - 1) ** 2),
                r=r,
                beta=beta,
                gamma=gamma,
                nse=1.0 - np.sum((qp - qo) ** 2) / np.sum((qo - qo.mean()) ** 2),
                nse_log=1.0 - np.sum((zp - zo) ** 2) / np.sum((zo - zo.mean()) ** 2),
            )
            if result.error_var is not None:
                zs = z_score[k, ok]
                zs = zs[np.isfinite(zs)]
                row.update(coverage_50=float(np.mean(np.abs(zs) <= norm.ppf(0.75))), coverage_90=float(np.mean(np.abs(zs) <= norm.ppf(0.95))))
        rows.append(row)
    score_columns = ["kge_prime", "kge", "r", "beta", "gamma", "nse", "nse_log", "coverage_50", "coverage_90"]
    table = pd.DataFrame(rows, columns=["method", "station", "n_days", *score_columns])
    return table.astype({"n_days": "int64", **{name: "float64" for name in score_columns}})
