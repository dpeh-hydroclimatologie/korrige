"""Temporary equivalence with `xhydro.optimal_interpolation`, when xhydro can be imported.

The optimal interpolation of xhydro is to be deprecated in favour of korrige: remove this file when xhydro imports korrige. Run it with `pixi run -e xhydro test-xhydro`. It is skipped without xhydro or without its test data, downloaded from hydrologie/xhydro-testdata.

Both packages receive the arrays prepared by `xhydro.optimal_interpolation.optimal_interpolation_fun.retrieve_data`: ln(Q/A) at the stations and at the reaches, and coordinates in degrees. korrige gets the haversine distance of xhydro as its distance. Differences found with xhydro 0.9.1, which the tests work around:

- In operational mode, xhydro writes the last requested percentile into every percentile. The test asks for the median only.
- In cross-validation, xhydro estimates the removed station at the coordinates of the row of the same index in the simulation file, which is another reach. The test gives korrige the same coordinates. It fails once xhydro uses the coordinates of the station: compare with `leave_one_out` then.
- xhydro multiplies the normalised error variance by the variance of the departures of the day, korrige by the variance of all departures. The test compares the normalised variances.
- The correlation function is not fitted the same way, see `test_daily_centred_fit_is_close_to_the_xhydro_fit`.
"""

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from korrige import OptimalInterpolation, Sites

pytest.importorskip("xhydro")
haversine = pytest.importorskip("haversine")
opt = pytest.importorskip("xhydro.optimal_interpolation.optimal_interpolation_fun")
ecf_cc = pytest.importorskip("xhydro.optimal_interpolation.ECF_climate_correction")

PERIOD = slice("2018-11-01", "2019-01-01")
RATIO = 0.15
BINS = 10
HMAX_DIVIDER = 2.0
R0_BOUNDS = [0.95, 1.0]
L_FRACTION_BOUNDS = [0.05, 3.0]
FORMS = [(3, "exponential"), (1, "soar")]


def haversine_km(a: Sites, b: Sites) -> np.ndarray:
    """Great-circle distance of xhydro, with x as longitude and y as latitude in degrees."""
    return haversine.haversine_vector(list(zip(a.y, a.x, strict=True)), list(zip(b.y, b.x, strict=True)), comb=True).T


@pytest.fixture(scope="module")
def data():
    pooch = pytest.importorskip("pooch")
    pd = pytest.importorskip("pandas")
    xr = pytest.importorskip("xarray")
    from xhydro.testing.helpers import deveraux

    try:
        folder = Path(deveraux().fetch("optimal_interpolation/OI_data_corrected.zip", pooch.Unzip())[0]).parent
    except Exception as exc:
        pytest.skip(f"xhydro test data not available: {exc}")
    qobs = xr.open_dataset(folder / "A20_HYDOBS_TEST_corrected.nc").rename({"streamflow": "q"}).sel(time=PERIOD)
    qsim = xr.open_dataset(folder / "A20_HYDREP_TEST_corrected.nc").rename({"streamflow": "q"}).sel(time=PERIOD)
    correspondence = xr.open_dataset(folder / "station_correspondence.nc")
    observed = list(pd.read_csv(folder / "stations_retenues_validation_croisee.csv", dtype=str)["No_station"])
    filtered, full = opt.retrieve_data(qobs=qobs, qsim=qsim, station_correspondence=correspondence, observation_stations=observed)
    stations = Sites(ids=np.array(observed), x=filtered["centroid_lon"].values, y=filtered["centroid_lat"].values, area=filtered["drainage_area"].values, obs=filtered["qobs"].values.T, background=filtered["qsim"].values.T, check_coordinates=False)
    reaches = Sites(ids=np.arange(full.sizes["station"]), x=full["centroid_lon"].values, y=full["centroid_lat"].values, area=full["drainage_area"].values, background=full["qsim"].values.T, check_coordinates=False)
    return {"qobs": qobs, "qsim": qsim, "correspondence": correspondence, "observed": observed, "filtered": filtered, "stations": stations, "reaches": reaches}


def xhydro_fit(data, form: int) -> np.ndarray:
    filtered = data["filtered"]
    _, parameters = ecf_cc.correction(da_qobs=filtered["qobs"], da_qsim=filtered["qsim"], centroid_lon_obs=filtered["centroid_lon"].values, centroid_lat_obs=filtered["centroid_lat"].values, variogram_bins=BINS, form=form, hmax_divider=HMAX_DIVIDER, p1_bnds=R0_BOUNDS, hmax_mult_range_bnds=L_FRACTION_BOUNDS)
    return parameters


def xhydro_run(data, form: int, percentiles: list[float], leave_one_out_cv: bool) -> np.ndarray:
    """Discharge of xhydro, shape (percentiles, sites, days)."""
    result = opt.execute_interpolation(data["qobs"], data["qsim"], data["correspondence"], data["observed"], ratio_var_bg=RATIO, percentiles=percentiles, variogram_bins=BINS, parallelize=False, leave_one_out_cv=leave_one_out_cv, form=form, hmax_divider=HMAX_DIVIDER, p1_bnds=R0_BOUNDS, hmax_mult_range_bnds=L_FRACTION_BOUNDS)
    return result["q"].transpose("percentile", "station_id", "time").values


def korrige_with_xhydro_parameters(data, form: int, ecf_form: str) -> OptimalInterpolation:
    r0, l = xhydro_fit(data, form)
    return OptimalInterpolation(distance=haversine_km, ecf_form=ecf_form, ratio_var_bg=RATIO, ecf_params={"r0": r0, "l": l}).fit(data["stations"])


@pytest.mark.parametrize("form, ecf_form", FORMS)
def test_operational_estimates_match_xhydro(data, form, ecf_form):
    reaches = data["reaches"]
    reference = xhydro_run(data, form, [50.0], leave_one_out_cv=False)[0]
    ours = korrige_with_xhydro_parameters(data, form, ecf_form).predict(data["stations"], reaches)
    assert np.isfinite(reference).all()
    np.testing.assert_allclose(reaches.area[:, None] * np.exp(ours.value), reference, rtol=1e-10)


@pytest.mark.parametrize("form, ecf_form", FORMS)
def test_cross_validation_matches_xhydro_at_the_coordinates_it_uses(data, form, ecf_form):
    stations, reaches = data["stations"], data["reaches"]
    low, median, high = xhydro_run(data, form, [25.0, 50.0, 75.0], leave_one_out_cv=True)
    method = korrige_with_xhydro_parameters(data, form, ecf_form)
    departures = stations.departures()
    value = np.empty_like(stations.obs)
    sd = np.empty_like(stations.obs)
    for k in range(stations.n):
        others = np.arange(stations.n) != k
        misplaced = Sites(ids=[k], x=reaches.x[[k]], y=reaches.y[[k]], background=stations.background[[k]], check_coordinates=False)
        prediction = method.predict(stations.subset(others), misplaced)
        value[k] = prediction.value[0]
        daily_variance = np.array([np.var(day[np.isfinite(day)]) for day in departures[others].T])
        sd[k] = np.sqrt(prediction.error_var[0] / method.sigma2_b_ * daily_variance)
    area = stations.area[:, None]
    np.testing.assert_allclose(area * np.exp(value), median, rtol=1e-10)
    np.testing.assert_allclose(area * np.exp(value + norm.ppf(0.25) * sd), low, rtol=1e-8)
    np.testing.assert_allclose(area * np.exp(value + norm.ppf(0.75) * sd), high, rtol=1e-8)


@pytest.mark.parametrize("form, ecf_form", FORMS)
def test_daily_centred_fit_is_close_to_the_xhydro_fit(data, form, ecf_form):
    """Both fit R(h) to the correlation of the departures centred day by day, but not on the same classes. xhydro builds its distance classes day by day and counts each station paired with itself, at distance zero, in the first class. korrige keeps the same classes for all days and only pairs of distinct stations. The correlation lengths differ by 1 % to 10 % on these data."""
    _, l_reference = xhydro_fit(data, form)
    ours = OptimalInterpolation(distance=haversine_km, ecf_form=ecf_form, ecf_estimator="daily_centred", ratio_var_bg=RATIO, variogram_bins=BINS, hmax_divider=HMAX_DIVIDER, r0_bounds=tuple(R0_BOUNDS), l_bounds=(5.0, 2000.0))
    with pytest.warns(UserWarning, match="ECF parameter r0"):
        ours.fit(data["stations"])
    assert ours.ecf_params_["l"] == pytest.approx(l_reference, rel=0.15)
