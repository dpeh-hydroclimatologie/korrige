from dataclasses import replace

import numpy as np
import pytest

from korrige import Background, NearestNeighbours, OptimalInterpolation, OrdinaryKriging, Sites, leave_one_out, scores
from korrige.distances import euclidean, gower, gower_ranges, median_distance, weighted_sum
from korrige.hydro import TopKriging, bounding_box
from korrige.hydro import scores as hydro_scores
from korrige.methods.kriging import krige, ordinary_kriging_variogram


def split(network, k=0):
    others = np.arange(network.n) != k
    return network.subset(others), network.subset([k]).drop_observations()


def test_ordinary_kriging_of_a_single_station():
    w, v = ordinary_kriging_variogram(np.zeros((1, 1)), np.array([[0.3]]), noise=0.1)
    assert np.allclose(w, 1.0)
    assert np.isclose(v[0], 2 * 0.3 + 0.1)
    w, v = krige(np.array([[1.0]]), np.array([[0.7]]), noise=0.1, prior=1.0, constraint="ordinary")
    assert np.allclose(w, 1.0)
    assert np.isclose(v[0], 2 * (1.0 - 0.7) + 0.1)


def test_covariance_and_semivariance_forms_agree_for_a_bounded_variogram():
    rng = np.random.default_rng(3)
    xy = rng.uniform(0, 100, (8, 2))
    target = rng.uniform(0, 100, (3, 2))
    a, b, c, noise = 1.2, 40.0, 0.2, 0.05
    h_nn = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    h_tn = np.linalg.norm(target[:, None] - xy[None], axis=-1)
    cov_nn = a * np.exp(-h_nn / b)
    np.fill_diagonal(cov_nn, a + c)
    gamma_nn = c + a * (1 - np.exp(-h_nn / b))
    np.fill_diagonal(gamma_nn, 0.0)
    w1, v1 = krige(cov_nn, a * np.exp(-h_tn / b), noise, a + c, "ordinary")
    w2, v2 = ordinary_kriging_variogram(gamma_nn, c + a * (1 - np.exp(-h_tn / b)), noise)
    assert np.allclose(w1, w2) and np.allclose(v1, v2)


def test_simple_kriging_requires_the_model_error():
    with pytest.raises(ValueError):
        OrdinaryKriging(constraint="simple", field="value")


def test_nearest_neighbour_copies_closest_station(network):
    train, target = split(network)
    nearest = np.argmin(np.hypot(train.x - target.x[0], train.y - target.y[0]))
    pred = NearestNeighbours(1).fit(train).predict(train, target)
    ok = np.isfinite(train.obs[nearest])
    assert np.allclose(pred.value[0, ok], train.obs[nearest, ok])


def test_inverse_distance_gives_all_weight_to_coincident_station(network):
    train, _ = split(network)
    target = train.subset([3]).drop_observations()
    pred = NearestNeighbours(3, weighting="inverse_distance").fit(train).predict(train, target)
    ok = np.isfinite(train.obs[3])
    assert np.allclose(pred.value[0, ok], train.obs[3, ok])


@pytest.mark.parametrize("method", [OrdinaryKriging(), OrdinaryKriging(n_neighbours=None), TopKriging(n_points=3), OptimalInterpolation(constraint="ordinary", n_neighbours=5)])
def test_ordinary_weights_reproduce_a_constant_field(network, method):
    method.fit(network)
    w, variance = method.weights(network, network.subset([0, 1, 2]).drop_observations())
    assert np.allclose(w.sum(axis=1), 1.0)
    assert np.all(variance >= 0)


def test_weights_match_the_optimal_interpolation_gain(network):
    method = OptimalInterpolation(ecf_params={"r0": 0.8, "l": 60.0}).fit(network)
    targets = network.subset([0, 1]).drop_observations()
    rho_oo = method.correlation(euclidean(network, network)) + method.ratio_var_bg * np.eye(network.n)
    expected = np.linalg.solve(rho_oo, method.correlation(euclidean(targets, network)).T).T
    w, _ = method.weights(network, targets)
    assert np.allclose(w, expected)


def test_weights_leave_out_unobserved_stations(network):
    method = OrdinaryKriging(n_neighbours=4).fit(network)
    valid = np.ones(network.n, dtype=bool)
    valid[[1, 2]] = False
    w, _ = method.weights(network, network.subset([0]).drop_observations(), valid=valid)
    assert np.all(w[:, [1, 2]] == 0) and (w != 0).sum() <= 4


def test_weights_give_the_prediction(network):
    full = replace(network, obs=np.nan_to_num(network.obs, nan=-4.0))
    targets = network.subset([0, 5]).drop_observations()
    for method in (OptimalInterpolation(), OrdinaryKriging(field="departure"), NearestNeighbours(3), TopKriging(n_points=3, point_variogram={"a": 0.01, "b": 0.5, "c": 100.0, "d": 1.0})):
        method.fit(full)
        w, _ = method.weights(full, targets)
        field = full.departures() if method.field == "departure" else full.obs
        offset = targets.background if method.field == "departure" else 0.0
        assert np.allclose(method.predict(full, targets).value, offset + w @ field), method


def test_departure_field_falls_back_to_background_without_stations(network):
    obs = network.obs.copy()
    obs[:, 0] = np.nan
    train, target = split(replace(network, obs=obs))
    for method in (NearestNeighbours(3, field="departure"), OptimalInterpolation(), OrdinaryKriging(field="departure")):
        pred = method.fit(train).predict(train, target)
        assert np.isclose(pred.value[0, 0], target.background[0, 0])


def test_value_field_is_missing_without_stations(network):
    obs = network.obs.copy()
    obs[:, 0] = np.nan
    train, target = split(replace(network, obs=obs))
    pred = NearestNeighbours(3).fit(train).predict(train, target)
    assert np.isnan(pred.value[0, 0])


def test_optimal_interpolation_trusts_coincident_station_with_small_ratio(network):
    train, _ = split(network)
    target = train.subset([5]).drop_observations()
    pred = OptimalInterpolation(ratio_var_bg=1e-6, ecf_params={"r0": 0.9, "l": 80.0}).fit(train).predict(train, target)
    ok = np.isfinite(train.obs[5])
    assert np.allclose(pred.value[0, ok], train.obs[5, ok], atol=1e-4)


def test_topkriging_regularized_variogram_is_symmetric_and_zero_for_identical_basins(network):
    method = TopKriging(n_points=3, point_variogram={"a": 0.01, "b": 0.5, "c": 100.0, "d": 1.0}).fit(network)
    g = method.regularized(network.coords, network.area, network.coords, network.area, method._params())
    assert np.allclose(g, g.T)
    assert np.allclose(np.diag(g), 0.0, atol=1e-12)


def test_methods_improve_on_background_for_a_correlated_error(network):
    background = hydro_scores(leave_one_out(Background(), network), inverse=np.exp, min_days=30)["nse_transformed"].median()
    for method in (OptimalInterpolation(), OptimalInterpolation(distance=bounding_box, ecf_form="exponential"), OrdinaryKriging(field="departure"), OrdinaryKriging(field="departure", constraint="simple"), NearestNeighbours(3, field="departure")):
        result = hydro_scores(leave_one_out(method, network), inverse=np.exp, min_days=30)
        assert result["nse_transformed"].median() > background, method


def test_gower_and_combined_distances_run_in_optimal_interpolation(network):
    g = gower(gower_ranges(network.table, ["log_drainage_area", "mean_elevation_m", "geology"]))
    combined = weighted_sum([euclidean, g], [median_distance(euclidean, network), median_distance(g, network)])
    for distance in (g, combined):
        result = leave_one_out(OptimalInterpolation(distance=distance, ecf_form="exponential"), network)
        assert np.isfinite(result.value).all()


def test_refit_leave_one_out_runs(network):
    result = leave_one_out(OptimalInterpolation(), network.subset(np.arange(12)), refit=True)
    assert result.refit and np.isfinite(result.value).all()


def test_coverage_is_close_to_nominal_for_a_well_specified_model(network):
    result = scores(leave_one_out(OptimalInterpolation(ecf_form="exponential"), network), min_days=30)
    assert 0.75 < result["coverage_90"].median() < 0.98


def test_predict_on_a_new_period_and_new_sites(network):
    later = slice(75, 150)
    train = replace(network.subset(np.arange(24)), obs=network.obs[:24, :75], background=network.background[:24, :75])
    method = OptimalInterpolation(ecf_form="exponential").fit(train)
    params = dict(method.ecf_params_)
    stations = replace(network.subset(np.arange(24)), obs=network.obs[:24, later], background=network.background[:24, later] + 0.1)
    new_sites = replace(network.subset(np.arange(24, 30)), obs=None, background=network.background[24:, later] + 0.1)
    pred = method.predict(stations, new_sites)
    assert pred.value.shape == (6, 75) and method.ecf_params_ == params


def test_leave_one_out_never_passes_the_target_observation(network):
    class Spy(Background):
        def predict(self, stations: Sites, targets: Sites):
            assert targets.obs is None
            return super().predict(stations, targets)

    leave_one_out(Spy(), network)


def test_daily_centred_correlation_ignores_the_error_shared_by_all_stations(network):
    shift = np.random.default_rng(5).normal(0, 1.0, network.n_times)
    shifted = replace(network, obs=network.obs + shift, check_coordinates=False)
    options = {"ecf_form": "exponential", "variogram_bins": 10, "ecf_estimator": "daily_centred"}
    a, b = OptimalInterpolation(**options).fit(network), OptimalInterpolation(**options).fit(shifted)
    assert np.allclose(a.correlogram_[1], b.correlogram_[1])
    assert np.isclose(a.ecf_params_["l"], b.ecf_params_["l"])
    assert np.isclose(a.correlogram_[2].sum(), 1.0)


def test_daily_centred_correlation_needs_enough_stations_per_day(network):
    with pytest.raises(ValueError, match="at least 25 observed stations"):
        OptimalInterpolation(variogram_bins=25, ecf_estimator="daily_centred").fit(network.subset(np.arange(20)))
    with pytest.raises(ValueError, match="Unknown ECF estimator"):
        OptimalInterpolation(ecf_estimator="centre_quotidien")


def test_imposed_parameters_come_from_a_larger_network(network):
    province = OptimalInterpolation().fit(network)
    region = OptimalInterpolation(ecf_params=province.ecf_params_, ecf_estimator="daily_centred", variogram_bins=25).fit(network.subset(np.arange(8)))
    assert region.ecf_params_ == province.ecf_params_
    assert region.correlogram_ is None
