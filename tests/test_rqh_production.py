"""Non-regression against the output of the operational RQH chain, run 2026-11, shore Sud, platform LN24HA.

The chain used pyhydroclim.io_next with: bounding-box distance between gauges and reach outlets (no catchment centroids), exponential correlation, ratio 0.15, 25 variogram classes, R0 in [0.4, 0.95], L in [20, 120] km, hmax divider 3. The test is skipped when the run is not on disk.
"""

import glob
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from rainette import OptimalInterpolation
from rainette.distances import bounding_box
from rainette.sites import discharge_from_log

RUN = Path("D:/rqh/rqh_2026-11/run")
REGION_INFO = Path(__file__).resolve().parents[2] / "rqh" / "run" / "kitdata" / "io" / "region_info.csv"
pytestmark = pytest.mark.skipif(not (RUN.exists() and REGION_INFO.exists()), reason="RQH run 2026-11 not available")


def test_reproduces_the_chain_output_on_reaches():
    xr = pytest.importorskip("xarray")
    from rainette.adapters.rqh import load_reaches, load_stations

    reference = xr.open_zarr(glob.glob(str(RUN / "interpolation" / "interpolation_LN24HA_Sud_*.zarr"))[0])
    background = RUN / "postprocess" / "postprocess_LN24HA.zarr"
    stations = load_stations(RUN / "stations" / "stations_concatenees.nc", background, region_info_path=REGION_INFO, shores=["Sud"], min_days=0)
    reaches = load_reaches(background, stations.time, region_info_path=REGION_INFO, reach_index=reference["troncon_idx"].values[::20])
    method = OptimalInterpolation(distance=partial(bounding_box, columns=("x_gauge", "y_gauge")), ecf_form="exponential", ratio_var_bg=0.15, variogram_bins=25, r0_bounds=(0.4, 0.95), l_bounds=(20.0, 120.0), hmax_divider=3.0)
    prediction = method.fit(stations).predict(stations, reaches)
    ours = discharge_from_log(prediction.z, reaches.area)
    chain = reference["discharge"].sel(troncon_idx=reaches.table["reach_index"].to_numpy(), time=stations.time).values
    assert reaches.n == len(reference["troncon_idx"].values[::20])
    np.testing.assert_allclose(ours, chain, rtol=1e-10)
