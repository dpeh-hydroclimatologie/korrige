"""Methods without fitted parameters: background only and nearest neighbours."""

from __future__ import annotations

from typing import Literal

import numpy as np

from ..distances import Distance, describe, euclidean
from ..sites import Sites
from .base import Field, LinearInterpolator, Solver, check_finite, nearest_valid


class Background(LinearInterpolator):
    """Background without correction (HM, the hydrological model, in Lachance-Cloutier et al., 2017). Every weight is zero. It is the baseline that measures what the observations add."""

    field: Field = "departure"

    def __init__(self, label: str | None = None):
        self.label = label

    def __repr__(self) -> str:
        return "Background()"

    def _solver(self, stations: Sites, targets: Sites) -> Solver:
        return lambda valid: (np.zeros((targets.n, int(valid.sum()))), None)


class NearestNeighbours(LinearInterpolator):
    """Mean of the n nearest observed stations, day by day.

    With `weighting="uniform"` and n = 3, this is the 3NN method of the article (equation 5), with the distance between catchment centroids. With `weighting="inverse_distance"`, each station weighs 1/d^power, as in Patil and Stieglitz (2012) for power = 1. With n = 1, the method copies the value of the nearest station; on specific discharge, this is the drainage-area ratio method.

    With a Gower distance, the neighbours are the most similar sites rather than the nearest ones, as in regionalisation by physical similarity.
    """

    def __init__(self, n_neighbours: int = 3, distance: Distance = euclidean, weighting: Literal["uniform", "inverse_distance"] = "uniform", power: float = 1.0, field: Field = "value", label: str | None = None):
        if n_neighbours < 1:
            raise ValueError("n_neighbours must be at least 1")
        if weighting not in ("uniform", "inverse_distance"):
            raise ValueError(f"Unknown weighting: {weighting!r}")
        self.n_neighbours = n_neighbours
        self.distance = distance
        self.weighting = weighting
        self.power = power
        self.field = field
        self.label = label

    def __repr__(self) -> str:
        return f"NearestNeighbours(n={self.n_neighbours}, {describe(self.distance)}, {self.weighting}, field={self.field})"

    def _solver(self, stations: Sites, targets: Sites) -> Solver:
        distances = check_finite(self.distance(targets, stations), "target-station")
        rows = np.arange(targets.n)[:, None]

        def solve(valid):
            idx = nearest_valid(distances, valid, self.n_neighbours)
            weights = np.zeros((targets.n, int(valid.sum())))
            if self.weighting == "uniform":
                weights[rows, idx] = 1.0 / idx.shape[1]
            else:
                d = distances[:, valid][rows, idx]
                with np.errstate(divide="ignore"):
                    w = 1.0 / d**self.power
                exact = d == 0
                w = np.where(exact.any(axis=1, keepdims=True), exact.astype(float), w)
                weights[rows, idx] = w / w.sum(axis=1, keepdims=True)
            return weights, None

        return solve
