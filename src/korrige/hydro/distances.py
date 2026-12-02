"""Distances specific to catchments."""

from __future__ import annotations

import numpy as np

from ..distances import coordinates
from ..sites import Sites

_CORNERS = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]])


def bounding_box(a: Sites, b: Sites, columns: tuple[str, str] | None = None) -> np.ndarray:
    """Bounding-box distance of the operational SRH chain.

    Each catchment is a square of side sqrt(A) centred on its coordinates. The distance is the mean distance between the matching corners of the two squares. Two catchments of equal area are at the distance between their centres. Two catchments of very different areas with the same centre are |sqrt(A1) - sqrt(A2)| / sqrt(2) apart, which lowers the influence of small gauged catchments on large ones.

    Source: preCalcul.m, MATLAB code by Lachance-Cloutier written after the 2017 article. The distance is not described in the article and the original MATLAB code is no longer available.
    """
    area_a, area_b = a.require_area("bounding_box"), b.require_area("bounding_box")
    corners_a = coordinates(a, columns)[:, None, :] + np.sqrt(area_a)[:, None, None] * _CORNERS[None]
    corners_b = coordinates(b, columns)[:, None, :] + np.sqrt(area_b)[:, None, None] * _CORNERS[None]
    diff = corners_a[:, None] - corners_b[None]
    return np.sqrt((diff**2).sum(axis=-1)).mean(axis=-1)


DEFAULT_GOWER_COLUMNS = (
    "log_drainage_area",
    "mean_slope_pct",
    "mean_elevation_m",
    "f_forest",
    "f_agriculture",
    "f_urban",
    "f_wetland",
    "f_water",
    "lake_fraction",
    "f_sand",
    "f_silt",
    "f_clay",
)
