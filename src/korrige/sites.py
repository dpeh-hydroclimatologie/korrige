"""Sites: the points where a variable is observed or estimated, for instance gauging stations, weather stations, river reaches or grid cells."""

from __future__ import annotations

import warnings
from dataclasses import InitVar, dataclass, field, replace
from typing import Sequence

import numpy as np
import pandas as pd


class GeographicCoordinatesWarning(UserWarning):
    """The coordinates look like longitudes and latitudes in degrees."""


def looks_geographic(x: np.ndarray, y: np.ndarray) -> bool:
    """True when every point could be a (longitude, latitude) or a (latitude, longitude) pair in degrees. Projected coordinates close to their origin pass the same test, hence a warning rather than an error."""
    x, y = np.abs(np.asarray(x, dtype=float)), np.abs(np.asarray(y, dtype=float))
    if x.size == 0 or not (x.any() or y.any()):
        return False
    return bool((x.max() <= 180 and y.max() <= 90) or (x.max() <= 90 and y.max() <= 180))


@dataclass(frozen=True, eq=False)
class Sites:
    """A set of sites.

    `x` and `y` are projected coordinates, in any length unit. korrige does not project: do it beforehand. A `GeographicCoordinatesWarning` is raised when the coordinates look like degrees; `check_coordinates=False` turns the check off. `obs` and `background` have shape (sites, days) and hold the observed values and a first estimate of the same variable, for instance a model simulation. korrige does not transform values: pass them on the scale to be interpolated. `area` is optional, in the square of the coordinate unit; only the methods and distances that depend on the support of a site need it. `table` is a pandas DataFrame of metadata and attributes, one row per site in the order of `ids`. Rows are matched by position: the index of the table is dropped. Identifiers must be unique. `time` holds the dates of the days; when stations and targets both carry it, `predict` checks that they match.
    """

    ids: np.ndarray
    x: np.ndarray
    y: np.ndarray
    obs: np.ndarray | None = None
    background: np.ndarray | None = None
    time: np.ndarray | None = None
    table: pd.DataFrame | None = field(default=None, compare=False)
    area: np.ndarray | None = None
    check_coordinates: InitVar[bool] = True

    def __post_init__(self, check_coordinates: bool):
        n = len(self.ids)
        for name in ("x", "y", "area"):
            value = getattr(self, name)
            if value is None and name == "area":
                continue
            value = np.asarray(value, dtype=float)
            if value.shape != (n,):
                raise ValueError(f"{name} must have shape ({n},), got {value.shape}")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} holds {int(np.sum(~np.isfinite(value)))} non-finite values")
            object.__setattr__(self, name, value)
        if self.area is not None and np.any(self.area <= 0):
            raise ValueError("All areas must be positive")
        object.__setattr__(self, "ids", np.asarray(self.ids))
        if len(set(self.ids.tolist())) != n:
            raise ValueError("Site identifiers must be unique")
        n_times = None
        for name in ("obs", "background"):
            value = getattr(self, name)
            if value is None:
                continue
            value = np.asarray(value, dtype=float)
            if value.ndim != 2 or value.shape[0] != n:
                raise ValueError(f"{name} must have shape ({n}, days), got {value.shape}")
            if n_times is not None and value.shape[1] != n_times:
                raise ValueError("obs and background have different numbers of days")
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
        if check_coordinates and looks_geographic(self.x, self.y):
            warnings.warn("The coordinates look like longitudes and latitudes in degrees. Distances are computed on a plane: project the coordinates before building Sites. If they are already projected, pass check_coordinates=False.", GeographicCoordinatesWarning, stacklevel=3)

    @property
    def n(self) -> int:
        return len(self.ids)

    @property
    def n_times(self) -> int | None:
        for value in (self.obs, self.background):
            if value is not None:
                return value.shape[1]
        return None

    @property
    def coords(self) -> np.ndarray:
        return np.column_stack([self.x, self.y])

    def require_area(self, user: str) -> np.ndarray:
        """Areas of the sites, for a method or a distance that cannot work without them."""
        if self.area is None:
            raise ValueError(f"{user} requires the site areas: build Sites with area=...")
        return self.area

    def departures(self) -> np.ndarray:
        """Departure between observation and background, obs - background, shape (sites, days)."""
        if self.obs is None or self.background is None:
            raise ValueError("Departures require obs and background")
        return self.obs - self.background

    def subset(self, index: Sequence[int] | np.ndarray) -> Sites:
        index = np.asarray(index)
        if index.dtype == bool:
            index = np.flatnonzero(index)
        return replace(
            self,
            ids=self.ids[index],
            x=self.x[index],
            y=self.y[index],
            area=None if self.area is None else self.area[index],
            obs=None if self.obs is None else self.obs[index],
            background=None if self.background is None else self.background[index],
            table=None if self.table is None else self.table.iloc[index],
            check_coordinates=False,
        )

    def drop_observations(self) -> Sites:
        """Same sites without observations, to make sure a method cannot read the value it estimates."""
        return replace(self, obs=None, check_coordinates=False)
