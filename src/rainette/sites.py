"""Measurement or estimation sites: gauged stations and river reaches to estimate."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np
import pandas as pd


def log_specific_discharge(discharge: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Log of the specific discharge, z = ln(Q/A) (equations 2 and 3 of Lachance-Cloutier et al., 2017). A zero, negative or missing discharge gives NaN."""
    area = np.asarray(area, dtype=float).reshape(-1, *([1] * (np.ndim(discharge) - 1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.asarray(discharge, dtype=float) / area
        return np.log(np.where(ratio > 0, ratio, np.nan))


def discharge_from_log(z: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Discharge Q = A exp(z)."""
    area = np.asarray(area, dtype=float).reshape(-1, *([1] * (np.ndim(z) - 1)))
    return area * np.exp(z)


@dataclass(frozen=True)
class Sites:
    """A set of sites, stations or reaches.

    `x` and `y` are in km in a conformal projection (EPSG:32198 for Quebec). They locate the catchment centroid, as in the reference article. `z_obs` and `z_bg` have shape (sites, days) and hold ln(Q/A), the observed and simulated discharges divided by the site area. `table` is a pandas DataFrame of metadata and catchment attributes, one row per site in the order of `ids`. Rows are matched by position: the index of the table is dropped. Identifiers must be unique when a `DistanceMatrix` looks sites up.
    """

    ids: np.ndarray
    x: np.ndarray
    y: np.ndarray
    area: np.ndarray
    z_obs: np.ndarray | None = None
    z_bg: np.ndarray | None = None
    time: np.ndarray | None = None
    table: pd.DataFrame | None = field(default=None, compare=False)

    def __post_init__(self):
        n = len(self.ids)
        for name in ("x", "y", "area"):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},), got {value.shape}")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} holds {int(np.sum(~np.isfinite(value)))} non-finite values")
            object.__setattr__(self, name, value)
        if np.any(self.area <= 0):
            raise ValueError("All areas must be positive")
        object.__setattr__(self, "ids", np.asarray(self.ids))
        n_times = None
        for name in ("z_obs", "z_bg"):
            value = getattr(self, name)
            if value is None:
                continue
            value = np.asarray(value, dtype=float)
            if value.ndim != 2 or value.shape[0] != n:
                raise ValueError(f"{name} must have shape ({n}, days), got {value.shape}")
            if n_times is not None and value.shape[1] != n_times:
                raise ValueError("z_obs and z_bg have different numbers of days")
            n_times = value.shape[1]
            object.__setattr__(self, name, value)
        if self.time is not None and n_times is not None and len(self.time) != n_times:
            raise ValueError("time does not match the length of the series")
        if self.table is not None:
            if not isinstance(self.table, pd.DataFrame):
                raise TypeError(f"table must be a pandas DataFrame, got {type(self.table).__name__}")
            if len(self.table) != n:
                raise ValueError(f"table must have {n} rows, got {len(self.table)}")
            object.__setattr__(self, "table", self.table.reset_index(drop=True))

    @classmethod
    def from_discharge(cls, ids, x, y, area, q_obs=None, q_bg=None, time=None, table=None) -> Sites:
        """Builds sites from discharges in m³/s rather than their logarithm."""
        return cls(
            ids=np.asarray(ids),
            x=x,
            y=y,
            area=area,
            z_obs=None if q_obs is None else log_specific_discharge(q_obs, area),
            z_bg=None if q_bg is None else log_specific_discharge(q_bg, area),
            time=time,
            table=table,
        )

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def n_times(self) -> int | None:
        for value in (self.z_obs, self.z_bg):
            if value is not None:
                return value.shape[1]
        return None

    @property
    def coords(self) -> np.ndarray:
        return np.column_stack([self.x, self.y])

    def departures(self) -> np.ndarray:
        """Departure between observation and simulation, ln(Qo/Qs), shape (sites, days)."""
        if self.z_obs is None or self.z_bg is None:
            raise ValueError("Departures require z_obs and z_bg")
        return self.z_obs - self.z_bg

    def subset(self, index: Sequence[int] | np.ndarray) -> Sites:
        index = np.asarray(index)
        if index.dtype == bool:
            index = np.flatnonzero(index)
        return replace(
            self,
            ids=self.ids[index],
            x=self.x[index],
            y=self.y[index],
            area=self.area[index],
            z_obs=None if self.z_obs is None else self.z_obs[index],
            z_bg=None if self.z_bg is None else self.z_bg[index],
            table=None if self.table is None else self.table.iloc[index],
        )

    def drop_observations(self) -> Sites:
        """Same sites without observations, to make sure a method cannot read the value it estimates."""
        return replace(self, z_obs=None)
