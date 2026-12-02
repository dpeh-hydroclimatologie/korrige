"""Hydrological efficiency scores of a cross-validation."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .. import validation
from ..validation import LooResult


def kge_components(obs: np.ndarray, sim: np.ndarray) -> tuple[float, float, float]:
    """Correlation r, ratio of means beta and ratio of coefficients of variation gamma."""
    r = float(np.corrcoef(obs, sim)[0, 1])
    beta = float(sim.mean() / obs.mean())
    gamma = float((sim.std() / sim.mean()) / (obs.std() / obs.mean()))
    return r, beta, gamma


def scores(result: LooResult, inverse: Callable[[np.ndarray], np.ndarray] | None = None, min_days: int = 365) -> pd.DataFrame:
    """Per-station hydrological scores, as a pandas DataFrame. A score that cannot be computed is NaN.

    rainette interpolates the values it receives, on any scale. `inverse` brings them back to discharge before the efficiency scores, for instance `np.exp` when the interpolated values are ln(Q/A). None: the values are discharges already.

    - kge_prime: KGE' of Kling et al. (2012), the score of Lachance-Cloutier et al. (2017, equation 19), on discharge.
    - kge: KGE of Gupta et al. (2009), on discharge.
    - r, beta, gamma: components of KGE', on discharge.
    - nse and nse_transformed: Nash-Sutcliffe efficiency on discharge and on the values as interpolated.
    - coverage_50 and coverage_90: see `rainette.scores`.

    A station observed fewer than `min_days` days gets no score.
    """
    base = validation.scores(result, min_days=min_days)
    rows = []
    for k in range(len(result.ids)):
        ok = np.isfinite(result.obs[k]) & np.isfinite(result.value[k])
        row = {}
        if ok.sum() >= min_days:
            zo, zp = result.obs[k, ok], result.value[k, ok]
            qo, qp = (zo, zp) if inverse is None else (inverse(zo), inverse(zp))
            r, beta, gamma = kge_components(qo, qp)
            row = {
                "kge_prime": 1.0 - np.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2),
                "kge": 1.0 - np.sqrt((r - 1) ** 2 + (qp.std() / qo.std() - 1) ** 2 + (beta - 1) ** 2),
                "r": r,
                "beta": beta,
                "gamma": gamma,
                "nse": 1.0 - np.sum((qp - qo) ** 2) / np.sum((qo - qo.mean()) ** 2),
                "nse_transformed": 1.0 - np.sum((zp - zo) ** 2) / np.sum((zo - zo.mean()) ** 2),
            }
        rows.append(row)
    efficiency = pd.DataFrame(rows, columns=["kge_prime", "kge", "r", "beta", "gamma", "nse", "nse_transformed"]).astype("float64")
    return pd.concat([base[["method", "station", "n_days"]], efficiency, base[["coverage_50", "coverage_90"]]], axis=1)
