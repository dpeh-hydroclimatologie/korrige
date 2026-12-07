"""KernelInterpolation, with scikit-learn kernels. Skipped without scikit-learn."""

import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from korrige import KernelInterpolation, OptimalInterpolation, Sites, leave_one_out
from korrige.methods.kernel import _patterns, negative_log_likelihood

kernels = pytest.importorskip("sklearn.gaussian_process.kernels")
C, Matern, WhiteKernel = kernels.ConstantKernel, kernels.Matern, kernels.WhiteKernel


def simulated(n_stations=50, n_days=200, length_scale=60.0, shared_sd=0.0, noise_sd=0.5, missing=0.1, seed=0):
    """Departures of exponential correlation and unit variance, plus measurement noise and an optional error shared by all stations on a day."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, 300, (2, n_stations))
    chol = np.linalg.cholesky(np.exp(-np.hypot(x[:, None] - x, y[:, None] - y) / length_scale) + 1e-10 * np.eye(n_stations))
    background = rng.normal(size=(n_stations, n_days))
    obs = background + chol @ rng.normal(size=(n_stations, n_days)) + shared_sd * rng.normal(size=(1, n_days)) + rng.normal(0, noise_sd, (n_stations, n_days))
    obs[rng.uniform(size=obs.shape) < missing] = np.nan
    obs[0, : n_days // 10] = np.nan
    obs[1:, n_days // 2] = np.nan
    table = pd.DataFrame({"elevation": rng.uniform(0, 500, n_stations)})
    return Sites(ids=np.arange(n_stations), x=x, y=y, obs=obs, background=background, table=table)


def fixed_kernel(variance, length_scale, noise, nu=0.5):
    return C(variance, "fixed") * Matern(length_scale, "fixed", nu=nu) + WhiteKernel(noise, "fixed")


def test_korrige_does_not_import_scikit_learn():
    import subprocess

    code = "import sys, korrige; korrige.KernelInterpolation; print('sklearn' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "False"


@pytest.mark.parametrize(("form", "nu", "factor"), [("exponential", 0.5, 1.0), ("soar", 1.5, np.sqrt(3.0))])
def test_fixed_kernel_equals_optimal_interpolation(form, nu, factor):
    stations = simulated()
    targets = stations.subset(np.arange(10)).drop_observations()
    oi = OptimalInterpolation(ecf_form=form, ratio_var_bg=0.25, ecf_params={"r0": 1.0, "l": 60.0}).fit(stations)
    gp = KernelInterpolation(fixed_kernel(oi.sigma2_b_, 60.0 * factor, 0.25 * oi.sigma2_b_, nu)).fit(stations)
    expected, ours = oi.predict(stations, targets), gp.predict(stations, targets)
    assert np.allclose(ours.value, expected.value) and np.allclose(ours.error_var, expected.error_var)
    assert np.isclose(gp.obs_error_var_, expected.obs_error_var)
    assert np.allclose(leave_one_out(gp, stations).value, leave_one_out(oi, stations).value, equal_nan=True)


def test_likelihood_equals_one_gaussian_density_per_day():
    from scipy.stats import multivariate_normal

    stations = simulated(n_stations=20, n_days=40, missing=0.3)
    departures = stations.departures()
    kernel = C(1.0) * Matern(50.0, nu=0.5) + WhiteKernel(0.3)
    X = np.column_stack([stations.x, stations.y])
    observed = np.isfinite(departures).any(axis=1)
    value, _ = negative_log_likelihood(kernel, X[observed], _patterns(departures[observed]), kernel.theta)
    K = kernel(X)
    expected = 0.0
    for day in departures.T:
        ok = np.isfinite(day)
        if ok.any():
            expected -= multivariate_normal(np.zeros(ok.sum()), K[np.ix_(ok, ok)]).logpdf(day[ok])
    constant = 0.5 * np.isfinite(departures).sum() * np.log(2 * np.pi)
    assert np.isclose(value + constant, expected)


def test_likelihood_gradient_matches_finite_differences():
    stations = simulated(n_stations=25, n_days=30, missing=0.4)
    departures = stations.departures()
    kernel = C(0.2) + C(1.0) * Matern([50.0, 80.0], nu=0.5) + WhiteKernel(0.3)
    X = np.column_stack([stations.x, stations.y])
    observed = np.isfinite(departures).any(axis=1)
    patterns = _patterns(departures[observed])
    theta = kernel.theta
    _, gradient = negative_log_likelihood(kernel, X[observed], patterns, theta)
    step = 1e-6
    numeric = [(negative_log_likelihood(kernel, X[observed], patterns, theta + step * e)[0] - negative_log_likelihood(kernel, X[observed], patterns, theta - step * e)[0]) / (2 * step) for e in np.eye(theta.size)]
    assert np.allclose(gradient, numeric, rtol=1e-5, atol=1e-6)


def test_fit_recovers_the_simulated_parameters_with_a_shared_error():
    stations = simulated(n_stations=60, n_days=300, shared_sd=1.0, missing=0.05)
    kernel = C(0.5) + C(0.5) * Matern(100.0, (1.0, 5000.0), nu=0.5) + WhiteKernel(0.5)
    gp = KernelInterpolation(kernel).fit(stations)
    shared, field, noise = gp.kernel_.k1.k1.constant_value, gp.kernel_.k1.k2, gp.kernel_.k2.noise_level
    assert 0.7 < shared < 1.4
    assert 0.8 < field.k1.constant_value < 1.25 and 45.0 < field.k2.length_scale < 80.0
    assert 0.2 < noise < 0.3
    assert np.isfinite(gp.log_marginal_likelihood_value_)


def test_table_columns_as_inputs_with_one_length_scale_each():
    stations = simulated()
    kernel = C(1.0) * Matern([60.0, 60.0, 100.0], nu=0.5) + WhiteKernel(0.3)
    # Elevation plays no part in the simulated departures: its length scale goes to the upper bound, which leaves it out
    with pytest.warns(UserWarning, match="length_scale"):
        gp = KernelInterpolation(kernel, features=("x", "y", "elevation")).fit(stations)
    assert gp.kernel_.k1.k2.length_scale.shape == (3,)
    assert gp.kernel_.k1.k2.length_scale[2] > 1e4
    targets = replace(stations.subset([3, 4]).drop_observations(), table=pd.DataFrame({"elevation": [10.0, 20.0]}))
    assert np.isfinite(gp.predict(stations, targets).value).all()
    with pytest.raises(KeyError, match="slope"):
        KernelInterpolation(kernel, features=("x", "slope")).fit(stations)


def test_closed_form_leave_one_out_equals_removing_each_station():
    stations = simulated(n_stations=20, n_days=30)
    for constraint in ("simple", "ordinary"):
        gp = KernelInterpolation(C(0.3) + C(1.0) * Matern(60.0, nu=0.5) + WhiteKernel(0.3), constraint=constraint).fit(stations)
        result = leave_one_out(gp, stations)
        for k in (0, 5):
            prediction = gp.predict(stations.subset(np.arange(stations.n) != k), stations.subset([k]).drop_observations())
            assert np.allclose(result.value[k], prediction.value[0], equal_nan=True)
            assert np.allclose(result.error_var[k], prediction.error_var[0], equal_nan=True)


def test_local_neighbourhood_and_ordinary_constraint_run():
    stations = simulated()
    gp = KernelInterpolation(C(1.0) * Matern(60.0, nu=0.5) + WhiteKernel(0.3), constraint="ordinary", n_neighbours=8).fit(stations)
    w, _ = gp.weights(stations, stations.subset([0, 1]).drop_observations())
    assert np.allclose(w.sum(axis=1), 1.0) and ((w != 0).sum(axis=1) <= 8).all()


def test_hyperparameter_at_its_bound_warns_as_in_scikit_learn():
    from sklearn.exceptions import ConvergenceWarning

    stations = simulated(noise_sd=0.0)
    with pytest.warns(ConvergenceWarning, match="noise_level is close to the specified lower bound"):
        KernelInterpolation(C(1.0) * Matern(60.0, nu=0.5) + WhiteKernel(0.3, (0.1, 10.0))).fit(stations)


def test_kernel_must_follow_the_protocol_and_hold_noise():
    with pytest.raises(TypeError, match="scikit-learn kernel protocol"):
        KernelInterpolation(lambda a, b: a @ b.T)
    with pytest.raises(ValueError, match="WhiteKernel"):
        KernelInterpolation(C(1.0) * Matern(60.0, nu=0.5)).fit(simulated(n_stations=10, n_days=20))
    with pytest.raises(ValueError, match="stationary"):
        KernelInterpolation(kernels.DotProduct() + WhiteKernel(0.3)).fit(simulated(n_stations=10, n_days=20))


def test_same_fit_as_scikit_learn_on_complete_days():
    from sklearn.gaussian_process import GaussianProcessRegressor

    stations = simulated(n_stations=30, n_days=15, missing=0.0)
    complete = replace(stations, obs=np.where(np.isfinite(stations.obs), stations.obs, stations.background + 0.1))
    kernel = C(1.0) * Matern(50.0, (1.0, 1e4), nu=0.5) + WhiteKernel(0.3)
    ours = KernelInterpolation(kernel, n_restarts_optimizer=2, random_state=3).fit(complete)
    reference = GaussianProcessRegressor(kernel, alpha=0.0, n_restarts_optimizer=2, random_state=3).fit(np.column_stack([complete.x, complete.y]), complete.departures())
    assert np.allclose(ours.kernel_.theta, reference.kernel_.theta, rtol=1e-4)
    assert np.isclose(ours.log_marginal_likelihood_value_, reference.log_marginal_likelihood_value_, rtol=1e-6)


def test_optimizer_none_or_callable_as_in_scikit_learn():
    stations = simulated(n_stations=20, n_days=30)
    kernel = C(1.0) * Matern(50.0, nu=0.5) + WhiteKernel(0.3)
    assert np.allclose(KernelInterpolation(kernel, optimizer=None).fit(stations).kernel_.theta, kernel.theta)
    calls = []

    def optimizer(obj_func, initial_theta, bounds):
        calls.append(obj_func(initial_theta, eval_gradient=False))
        return initial_theta, calls[-1]

    gp = KernelInterpolation(kernel, optimizer=optimizer).fit(stations)
    assert calls and np.isclose(-gp.log_marginal_likelihood_value_, calls[0])
    with pytest.raises(ValueError, match="Unknown optimizer"):
        KernelInterpolation(kernel, optimizer="adam")
