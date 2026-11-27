"""Equivalence with `pyhydroclim.io_next.LachanceCloutierInterpolator`, when pyhydroclim can be imported."""

import warnings

import numpy as np
import pytest

from rainette import OptimalInterpolation, leave_one_out
from rainette.distances import bounding_box, euclidean
from rainette.sites import discharge_from_log

lc = pytest.importorskip("pyhydroclim.io_next.lachance_cloutier")


@pytest.mark.parametrize("form, distance, normalize", [(1, euclidean, True), (2, bounding_box, True), (2, euclidean, False)])
def test_same_parameters_predictions_and_leave_one_out(network, form, distance, normalize):
    q_obs = discharge_from_log(network.z_obs, network.area)
    q_bg = discharge_from_log(network.z_bg, network.area)
    reference = lc.LachanceCloutierInterpolator(ecf_form=form, projected_coords=True, use_area_based_distance=distance is bounding_box, normalize_variogram=normalize, hmax_divider=3.0, ratio_var_bg=0.15)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference.fit(network.y, network.x, network.area, q_obs, network.y, network.x, network.area, background_discharge=q_bg, background_discharge_obs=q_bg)
        ours = OptimalInterpolation(distance=distance, ecf_form="soar" if form == 1 else "exponential", normalize_variogram=normalize, hmax_divider=3.0, ratio_var_bg=0.15)
        result = leave_one_out(ours, network)
    assert np.isclose(ours.ecf_params_["r0"], reference.ecf_params_["r0"], rtol=1e-6)
    assert np.isclose(ours.ecf_params_["l"], reference.ecf_params_["l"], rtol=1e-6)
    cv = reference.cross_validate(min_days=10)
    assert np.allclose(result.z_pred, cv["loocv_predictions_log"], equal_nan=True)
    assert np.allclose(result.error_var / ours.sigma2_b_, cv["loocv_variance_normalized"])
    pred, std, _ = reference.predict()
    ours_pred = ours.predict(network, network.drop_observations())
    assert np.allclose(np.log(pred / network.area[:, None]), ours_pred.z)
    assert np.allclose(std, np.sqrt(ours_pred.error_var), rtol=1e-5)
