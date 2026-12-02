from functools import partial

import numpy as np
import pandas as pd
import pytest

from rainette import DistanceMatrix, OptimalInterpolation, Sites, leave_one_out
from rainette.distances import describe, euclidean, gower, gower_ranges, median_distance, weighted_sum
from rainette.hydro import bounding_box


def sites(x, y, area, table=None, ids=None):
    return Sites(ids=np.arange(len(x)) if ids is None else np.asarray(ids), x=np.asarray(x, float), y=np.asarray(y, float), area=np.asarray(area, float), table=table, check_coordinates=False)


def test_euclidean_is_symmetric_with_zero_diagonal(network):
    d = euclidean(network, network)
    assert np.allclose(d, d.T)
    assert np.allclose(np.diag(d), 0.0)


def test_euclidean_on_other_columns():
    table = pd.DataFrame({"xg": [0.0, 3.0], "yg": [0.0, 4.0]})
    s = sites([0, 100], [0, 0], [1, 1], table)
    assert np.isclose(euclidean(s, s, columns=("xg", "yg"))[0, 1], 5.0)
    assert np.isclose(partial(bounding_box, columns=("xg", "yg"))(s, s)[0, 1], 5.0)


def test_bounding_box_equals_centroid_distance_for_equal_areas():
    s = sites([0, 30, 70], [0, 40, 10], [100, 100, 100])
    assert np.allclose(bounding_box(s, s), euclidean(s, s))


def test_bounding_box_separates_nested_basins():
    s = sites([0, 0], [0, 0], [100, 400])
    assert np.isclose(bounding_box(s, s)[0, 1], (20 - 10) / np.sqrt(2))


def test_gower_numeric_and_categorical():
    table = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": ["x", "x", "y"]})
    s = sites([0, 1, 2], [0, 0, 0], [1, 1, 1], table)
    ranges = gower_ranges(table, ["a", "b"])
    assert ranges == {"a": 2.0, "b": None}
    d = gower(ranges)(s, s)
    assert np.allclose(np.diag(d), 0.0)
    assert np.isclose(d[0, 1], (0.5 + 0.0) / 2)
    assert np.isclose(d[0, 2], (1.0 + 1.0) / 2)


def test_gower_skips_missing_values_and_constant_columns():
    table = pd.DataFrame({"a": [0.0, 1.0, None], "c": [0.0, 1.0, 1.0], "k": [5.0, 5.0, 5.0]})
    s = sites([0, 1, 2], [0, 0, 0], [1, 1, 1], table)
    ranges = gower_ranges(table, ["a", "c", "k"])
    assert "k" not in ranges
    d = gower(ranges)(s, s)
    assert np.isclose(d[0, 2], 1.0)
    assert np.isclose(d[1, 2], 0.0)


def test_gower_with_reference_ranges():
    s = sites([0, 1], [0, 0], [1, 1], pd.DataFrame({"a": [0.0, 1.0]}))
    assert np.isclose(gower({"a": 10.0})(s, s)[0, 1], 0.1)


def test_weighted_sum_with_median_scales_gives_equal_typical_weight(network):
    g = gower(gower_ranges(network.table, ["log_drainage_area", "f_forest"]))
    scales = [median_distance(euclidean, network), median_distance(g, network)]
    combined = weighted_sum([euclidean, g], scales)
    expected = euclidean(network, network) / scales[0] + g(network, network) / scales[1]
    assert np.allclose(combined(network, network), expected)
    assert "gower" in describe(combined)


def test_distance_matrix_looks_up_by_identifier(network):
    full = DistanceMatrix.from_distance(euclidean, network)
    a, b = network.subset([4, 1]), network.subset([0, 2, 3])
    assert np.allclose(full(a, b), euclidean(a, b))
    with pytest.raises(KeyError):
        DistanceMatrix(np.zeros((1, 1)), ["other"])(a, b)
    with pytest.raises(ValueError):
        DistanceMatrix(np.zeros((2, 2)), ["s", "s"])


def test_precomputed_distance_gives_the_same_cross_validation(network):
    direct = leave_one_out(OptimalInterpolation(distance=bounding_box), network)
    precomputed = leave_one_out(OptimalInterpolation(distance=DistanceMatrix.from_distance(bounding_box, network)), network)
    assert np.allclose(direct.value, precomputed.value)


def test_site_table_is_matched_by_position_not_by_index():
    table = pd.DataFrame({"a": [0.0, 1.0, 2.0]}, index=[10, 20, 30])
    s = sites([0, 1, 2], [0, 0, 0], [1, 1, 1], table)
    assert list(s.table.index) == [0, 1, 2]
    kept = s.subset([2, 0])
    assert list(kept.table.index) == [0, 1]
    assert kept.table["a"].tolist() == [2.0, 0.0]
    assert np.isclose(gower({"a": 2.0})(kept, s)[0, 0], 1.0)


def test_gower_treats_booleans_as_qualitative_and_skips_missing_categories():
    table = pd.DataFrame({"flag": [True, False, True], "kind": ["x", None, "x"]})
    s = sites([0, 1, 2], [0, 0, 0], [1, 1, 1], table)
    assert gower_ranges(table, ["flag", "kind"]) == {"flag": None, "kind": None}
    d = gower({"flag": None, "kind": None})(s, s)
    assert np.isclose(d[0, 1], 1.0)
    assert np.isclose(d[0, 2], 0.0)
