"""Strategies compared by default.

The first five follow Lachance-Cloutier et al. (2017): HM, 3NN, OK, TK and SI. "SI RQH 2026-11" is the configuration of the operational RQH chain in November 2026. The others interpolate the model error rather than the discharge, or measure proximity by catchment similarity (Gower distance).

The Gower ranges and the scales of the combined distance come from the stations given here, so the strategies are built for one set of stations.
"""

from __future__ import annotations

from functools import partial

from ..distances import euclidean, gower, gower_ranges, median_distance, weighted_sum
from ..methods import Background, Interpolator, NearestNeighbours, OptimalInterpolation, OrdinaryKriging
from ..sites import Sites
from .distances import DEFAULT_GOWER_COLUMNS, bounding_box
from .topkriging import TopKriging

GAUGE_COLUMNS = ("x_gauge", "y_gauge")


def default_methods(stations: Sites, gower_columns: tuple[str, ...] = DEFAULT_GOWER_COLUMNS) -> list[Interpolator]:
    methods: list[Interpolator] = [
        Background(label="HM"),
        NearestNeighbours(3, label="3NN"),
        OrdinaryKriging(5, label="OK"),
        TopKriging(5, label="TK"),
        OptimalInterpolation(label="SI article"),
        OptimalInterpolation(distance=bounding_box, ecf_form="exponential", ratio_var_bg=0.15, variogram_bins=25, r0_bounds=(0.4, 0.95), l_bounds=(20.0, 1000.0), hmax_divider=3.0, label="SI RQH 2026-10"),
    ]
    if stations.table is not None and all(c in stations.table.columns for c in GAUGE_COLUMNS):
        # Production in November 2026: distances between gauges and reach outlets rather than catchment centroids, L at most 120 km
        methods.append(OptimalInterpolation(distance=partial(bounding_box, columns=GAUGE_COLUMNS), ecf_form="exponential", ratio_var_bg=0.15, variogram_bins=25, r0_bounds=(0.4, 0.95), l_bounds=(20.0, 120.0), hmax_divider=3.0, label="SI RQH 2026-11"))
    methods += [
        NearestNeighbours(3, field="departure", label="3NN erreur"),
        NearestNeighbours(5, weighting="inverse_distance", power=2.0, field="departure", label="IDW erreur"),
        OrdinaryKriging(5, field="departure", label="OK erreur"),
        OrdinaryKriging(5, field="departure", constraint="simple", label="OK erreur simple"),
        OptimalInterpolation(constraint="ordinary", n_neighbours=5, label="SI ordinaire local"),
        TopKriging(5, field="departure", label="TK erreur"),
    ]
    if stations.table is not None and all(c in stations.table.columns for c in gower_columns):
        g = gower(gower_ranges(stations.table, gower_columns))
        combined = weighted_sum([euclidean, g], [median_distance(euclidean, stations), median_distance(g, stations)])
        methods += [
            NearestNeighbours(3, distance=g, label="3NN Gower"),
            NearestNeighbours(3, distance=g, field="departure", label="3NN Gower erreur"),
            OptimalInterpolation(distance=g, ecf_form="exponential", label="SI Gower"),
            OptimalInterpolation(distance=combined, ecf_form="exponential", label="SI distance et Gower"),
        ]
    return methods
