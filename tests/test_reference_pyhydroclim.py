"""Equivalence with `pyhydroclim.io_next.LachanceCloutierInterpolator`, when pyhydroclim can be imported.

With the pooled variogram, korrige leaves out the station pairs beyond hmax, which pyhydroclim puts in the last class: the fitted parameters differ, so the test gives korrige those of pyhydroclim and compares the estimates. With the daily centred estimator, the fitted parameters are compared too.
"""

import warnings

import numpy as np
import pytest

from korrige import OptimalInterpolation, leave_one_out
from korrige.distances import euclidean
from korrige.hydro import bounding_box

lc = pytest.importorskip("pyhydroclim.io_next.lachance_cloutier")


@pytest.mark.parametrize("estimator, reference_estimator", [("variogram", "variogramme"), ("daily_centred", "centre_quotidien")])
@pytest.mark.parametrize("form, distance, normalize", [(1, euclidean, True), (2, bounding_box, True), (2, euclidean, False)])
def test_same_parameters_predictions_and_leave_one_out(network, form, distance, normalize, estimator, reference_estimator):
    q_obs = network.area[:, None] * np.exp(network.obs)
    q_bg = network.area[:, None] * np.exp(network.background)
    reference = lc.LachanceCloutierInterpolator(ecf_form=form, projected_coords=True, use_area_based_distance=distance is bounding_box, normalize_variogram=normalize, hmax_divider=3.0, ratio_var_bg=0.15, variogram_bins=10, ecf_estimator=reference_estimator)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference.fit(network.y, network.x, network.area, q_obs, network.y, network.x, network.area, background_discharge=q_bg, background_discharge_obs=q_bg)
        ours = OptimalInterpolation(distance=distance, ecf_form="soar" if form == 1 else "exponential", normalize_variogram=normalize, hmax_divider=3.0, ratio_var_bg=0.15, variogram_bins=10, l_bounds_fraction=(0.1, 0.5), ecf_estimator=estimator, ecf_params=dict(reference.ecf_params_) if estimator == "variogram" else None)
        result = leave_one_out(ours, network)
    assert np.isclose(ours.ecf_params_["r0"], reference.ecf_params_["r0"], rtol=1e-6)
    assert np.isclose(ours.ecf_params_["l"], reference.ecf_params_["l"], rtol=1e-6)
    cv = reference.cross_validate(min_days=10)
    assert np.allclose(result.value, cv["loocv_predictions_log"], equal_nan=True)
    assert np.allclose(result.error_var / ours.sigma2_b_, cv["loocv_variance_normalized"])
    pred, std, _ = reference.predict()
    ours_pred = ours.predict(network, network.drop_observations())
    assert np.allclose(np.log(pred / network.area[:, None]), ours_pred.value)
    assert np.allclose(std, np.sqrt(ours_pred.error_var), rtol=1e-5)
