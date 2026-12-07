"""Distances between sites.

A distance is any callable ``distance(a, b) -> np.ndarray`` that returns the (len(a), len(b)) matrix of distances between two sets of `Sites`. Methods receive it at construction and call it inside `fit` and `predict`. The module provides:

- a plain function: `euclidean`;
- factories that freeze their parameters explicitly: `gower` and `weighted_sum`;
- `DistanceMatrix`, which wraps a precomputed numpy matrix (for instance from scipy, nuee or a river-network distance) and looks it up by site identifier.

Distances hold no learned state: what depends on the stations (attribute ranges, normalisation scales) is computed once by the caller with `gower_ranges` and `median_distance`, then passed to the factory.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .sites import Sites

Distance = Callable[[Sites, Sites], np.ndarray]


def coordinates(sites: Sites, columns: tuple[str, str] | None = None) -> np.ndarray:
    """Coordinates of the sites, shape (sites, 2): x and y, or two columns of the site table."""
    if columns is None:
        return sites.coords
    if sites.table is None:
        raise ValueError(f"Coordinates {columns} require the site table")
    return sites.table[list(columns)].to_numpy(dtype=float, na_value=np.nan)


def euclidean(a: Sites, b: Sites, columns: tuple[str, str] | None = None) -> np.ndarray:
    """Euclidean distance between site coordinates, in their unit (equation 11 of Lachance-Cloutier et al., 2017). `columns` names two table columns holding other projected coordinates, for instance a second location of each site."""
    return cdist(coordinates(a, columns), coordinates(b, columns))


def gower_ranges(table: pd.DataFrame, columns: Sequence[str]) -> dict[str, float | None]:
    """Range of each numeric column, None for a qualitative column (strings, categories, booleans). Constant columns are left out, since they cannot separate two sites."""
    ranges: dict[str, float | None] = {}
    for name in columns:
        series = table[name]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            values = series.to_numpy(dtype=float, na_value=np.nan)
            values = values[np.isfinite(values)]
            spread = float(values.max() - values.min()) if values.size else 0.0
            if spread > 0:
                ranges[name] = spread
        else:
            ranges[name] = None
    if not ranges:
        raise ValueError("No varying attribute for the Gower distance")
    return ranges


def gower(ranges: dict[str, float | None], weights: dict[str, float] | None = None) -> Distance:
    """Gower (1971) distance between site attributes, read from the site tables.

    For a numeric attribute k, the partial dissimilarity is |a_k - b_k| / R_k, where R_k is the range given in `ranges` (see `gower_ranges`). For a qualitative attribute (range None), it is 0 when the categories match and 1 otherwise. The distance is the weighted mean of the partial dissimilarities available for the pair: an attribute missing at either site is left out of that pair. It lies between 0 and 1 for values within the ranges.

    With numeric attributes only, the Gower distance is a weighted Manhattan distance. The exponential correlation exp(-d/L) is then a product of one-dimensional exponential correlations and stays positive definite. The SOAR form (1 + d/L) exp(-d/L) has no such guarantee outside Euclidean space.
    """
    columns = list(ranges)
    w = {name: 1.0 for name in columns} if weights is None else {name: float(weights.get(name, 0.0)) for name in columns}

    def distance(a: Sites, b: Sites) -> np.ndarray:
        if a.table is None or b.table is None:
            raise ValueError("The Gower distance requires the site attribute tables")
        missing = [c for c in columns if c not in a.table.columns or c not in b.table.columns]
        if missing:
            raise KeyError(f"Attributes missing from the site tables: {missing}")
        total = np.zeros((a.n, b.n))
        weight_sum = np.zeros((a.n, b.n))
        for name in columns:
            if ranges[name] is None:
                va, vb = a.table[name].astype(str).to_numpy(), b.table[name].astype(str).to_numpy()
                partial = (va[:, None] != vb[None, :]).astype(float)
                partial[a.table[name].isna().to_numpy()[:, None] | b.table[name].isna().to_numpy()[None, :]] = np.nan
            else:
                va, vb = a.table[name].to_numpy(dtype=float, na_value=np.nan), b.table[name].to_numpy(dtype=float, na_value=np.nan)
                partial = np.abs(va[:, None] - vb[None, :]) / ranges[name]
            ok = np.isfinite(partial)
            total += np.where(ok, w[name] * partial, 0.0)
            weight_sum += np.where(ok, w[name], 0.0)
        with np.errstate(invalid="ignore"):
            return total / weight_sum

    distance.__name__ = f"gower({len(columns)} attributes)"
    return distance


def median_distance(distance: Distance, stations: Sites) -> float:
    """Median distance between two distinct stations, used to put distances of different units on a common scale."""
    d = distance(stations, stations)
    return float(np.nanmedian(d[~np.eye(stations.n, dtype=bool)]))


def weighted_sum(distances: Sequence[Distance], scales: Sequence[float], weights: Sequence[float] | None = None) -> Distance:
    """Sum of distances, each divided by its scale and multiplied by its weight.

    Combines geographic proximity and attribute similarity, for instance ``weighted_sum([euclidean, g], [median_distance(euclidean, stations), median_distance(g, stations)])``. With equal weights and median scales, each component weighs the same for a typical station pair. The result has no unit.
    """
    scale = np.asarray(scales, dtype=float)
    weight = np.ones(len(distances)) if weights is None else np.asarray(weights, dtype=float)
    if not (len(distances) == len(scale) == len(weight)) or not distances:
        raise ValueError("distances, scales and weights must have the same non-zero length")
    if np.any(~np.isfinite(scale) | (scale <= 0)):
        raise ValueError(f"Invalid scales: {scale}")

    def distance(a: Sites, b: Sites) -> np.ndarray:
        total = np.zeros((a.n, b.n))
        for f, s, w in zip(distances, scale, weight, strict=True):
            total += w * f(a, b) / s
        return total

    distance.__name__ = "weighted_sum(" + ", ".join(describe(f) for f in distances) + ")"
    return distance


class DistanceMatrix:
    """Precomputed distances, looked up by site identifier.

    `values[i, j]` is the distance between site `rows[i]` and site `cols[j]`. Called as a distance, it returns the block for the requested sites and raises KeyError when one is missing. For leave-one-out validation, a station-by-station matrix is enough. For a prediction, the rows must also hold the targets.
    """

    def __init__(self, values: np.ndarray, rows: Sequence | np.ndarray, cols: Sequence | np.ndarray | None = None, name: str = "precomputed"):
        self.values = np.asarray(values, dtype=float)
        self.rows = np.asarray(rows)
        self.cols = self.rows if cols is None else np.asarray(cols)
        if self.values.shape != (len(self.rows), len(self.cols)):
            raise ValueError(f"values has shape {self.values.shape}, expected ({len(self.rows)}, {len(self.cols)})")
        self._row_index = {key: i for i, key in enumerate(self.rows.tolist())}
        self._col_index = {key: j for j, key in enumerate(self.cols.tolist())}
        if len(self._row_index) != len(self.rows) or len(self._col_index) != len(self.cols):
            raise ValueError("Site identifiers must be unique")
        self.__name__ = name

    @classmethod
    def from_distance(cls, distance: Distance, a: Sites, b: Sites | None = None) -> DistanceMatrix:
        """Evaluates a distance once and keeps the matrix, for instance to reuse an expensive distance across methods."""
        b = a if b is None else b
        return cls(distance(a, b), a.ids, b.ids, name=describe(distance))

    def _lookup(self, index: dict, ids: np.ndarray, axis: str) -> np.ndarray:
        try:
            return np.array([index[key] for key in ids.tolist()], dtype=int)
        except KeyError as exc:
            raise KeyError(f"Site {exc.args[0]!r} is missing from the {axis} of the distance matrix") from None

    def __call__(self, a: Sites, b: Sites) -> np.ndarray:
        return self.values[np.ix_(self._lookup(self._row_index, a.ids, "rows"), self._lookup(self._col_index, b.ids, "columns"))]


def describe(distance: Distance) -> str:
    """Short name of a distance, for method labels and logs."""
    func = getattr(distance, "func", None)
    if func is not None:
        keywords = ", ".join(f"{k}={v!r}" for k, v in getattr(distance, "keywords", {}).items())
        return f"{describe(func)}({keywords})" if keywords else describe(func)
    return getattr(distance, "__name__", type(distance).__name__)
