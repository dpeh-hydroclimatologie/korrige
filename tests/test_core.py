"""The core stays independent of hydrology."""

import subprocess
import sys
import warnings

import numpy as np
import pytest

from korrige import GeographicCoordinatesWarning, OptimalInterpolation, Sites, leave_one_out, scores
from korrige.hydro import TopKriging, bounding_box


def temperature_field(n_stations: int = 60, n_targets: int = 100, n_days: int = 80, seed: int = 0):
    """Synthetic temperatures on a projected plane, with negative values and no area. Returns the stations, the targets and the true values at the targets."""
    rng = np.random.default_rng(seed)
    n = n_stations + n_targets
    xy = rng.uniform(0, 300, (n, 2))
    chol = np.linalg.cholesky(np.exp(-np.linalg.norm(xy[:, None] - xy[None], axis=-1) / 60.0) + 1e-8 * np.eye(n))
    truth = rng.uniform(-25, 25, (1, n_days)) + 2.0 * (chol @ rng.normal(size=(n, n_days)))
    background = truth - 2.0 * (chol @ rng.normal(size=(n, n_days)))
    obs = truth + rng.normal(0, 0.5, truth.shape)
    stations = Sites(ids=np.arange(n_stations), x=xy[:n_stations, 0], y=xy[:n_stations, 1], obs=obs[:n_stations], background=background[:n_stations])
    targets = Sites(ids=np.arange(n_stations, n), x=xy[n_stations:, 0], y=xy[n_stations:, 1], background=background[n_stations:])
    return stations, targets, truth[n_stations:]


def test_core_does_not_import_the_hydrological_layer():
    code = "import sys, korrige; print([m for m in sys.modules if m.startswith('korrige.hydro')])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"


def test_hydrological_layer_loads_on_first_use():
    code = "import korrige as krg; print(krg.hydro.scores.__module__, hasattr(krg, 'missing'))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split() == ["korrige.hydro.scores", "False"]


def test_temperature_without_area_improves_on_the_background():
    stations, targets, truth = temperature_field()
    assert stations.area is None and (stations.obs < 0).any()
    method = OptimalInterpolation(ecf_form="exponential").fit(stations)
    estimate = method.predict(stations, targets).value

    def rmse(values):
        return np.sqrt(np.mean((values - truth) ** 2))

    assert rmse(estimate) < rmse(targets.background)
    table = scores(leave_one_out(method, stations), min_days=30)
    assert np.isfinite(table[["bias", "rmse", "mae", "r", "coverage_90"]].to_numpy()).all()


def test_area_dependent_tools_say_that_the_area_is_missing():
    stations, targets, _ = temperature_field()
    with pytest.raises(ValueError, match="requires the site areas"):
        bounding_box(stations, targets)
    with pytest.raises(ValueError, match="requires the site areas"):
        TopKriging(n_points=2).fit(stations)


@pytest.mark.parametrize("x, y", [([-73.6, -71.2], [45.5, 46.8]), ([45.5, 46.8], [-73.6, -71.2])])
def test_degrees_raise_a_warning(x, y):
    with pytest.warns(GeographicCoordinatesWarning):
        Sites(ids=np.arange(2), x=x, y=y)


@pytest.mark.parametrize("x, y, check", [([-250.0, -190.0], [180.0, 320.0], True), ([0.0, 0.0], [0.0, 0.0], True), ([-73.6, -71.2], [45.5, 46.8], False)])
def test_no_warning_for_projected_dummy_or_unchecked_coordinates(x, y, check):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Sites(ids=np.arange(2), x=x, y=y, check_coordinates=check)


def test_subsets_do_not_warn_again():
    sites = Sites(ids=np.arange(2), x=[10.0, 500.0], y=[10.0, 500.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sites.subset([0]).drop_observations()


def test_identifiers_must_be_unique():
    with pytest.raises(ValueError, match="unique"):
        Sites(ids=["a", "a"], x=[0.0, 500.0], y=[0.0, 900.0])


def test_sites_are_hashable_and_compared_by_identity():
    sites = Sites(ids=np.arange(2), x=[10.0, 500.0], y=[10.0, 500.0])
    assert sites in {sites} and sites != sites.subset([0, 1])


def test_package_exposes_its_version_and_the_hydrological_layer():
    import korrige

    assert korrige.__version__ and "hydro" in dir(korrige)
