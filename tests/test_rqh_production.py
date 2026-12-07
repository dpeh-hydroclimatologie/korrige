"""Non-regression against the output of the operational RQH chain, run 2026-11, shore Sud, platform LN24HA, as recomputed on 2026-12-02.

The chain used pyhydroclim.io_next with: bounding-box distance between catchment centroids (centroides_bv.csv), exponential correlation, ratio 0.15. R0 and L are either fitted on the departures centred day by day (25 distance classes, R0 in [0.4, 0.95], L in [20, 120] km, hmax divider 3), or taken from another simulation: the parameter file of the run then says so with the key `repris_de`, and the test gives korrige the same parameters. The test needs two environment variables, KORRIGE_RQH_RUN (folder of the run) and KORRIGE_RQH_KITDATA (folder holding region_info.csv and centroides_bv.csv), and is skipped without them. A run recomputed with another configuration makes it fail.
"""

import glob
import json
import os
from pathlib import Path

import numpy as np
import pytest

from korrige import OptimalInterpolation
from korrige.hydro import bounding_box

RUN = Path(os.environ.get("KORRIGE_RQH_RUN", "missing"))
KITDATA = Path(os.environ.get("KORRIGE_RQH_KITDATA", "missing"))
REGION_INFO = KITDATA / "region_info.csv"
CENTROIDS = KITDATA / "centroides_bv.csv"
pytestmark = pytest.mark.skipif(not (RUN.is_dir() and REGION_INFO.exists() and CENTROIDS.exists()), reason="RQH run 2026-11 not available: set KORRIGE_RQH_RUN and KORRIGE_RQH_KITDATA")


def test_reproduces_the_chain_output_on_reaches():
    xr = pytest.importorskip("xarray")
    from rqh_data import discharge_from_log, load_reaches, load_stations

    reference = xr.open_zarr(glob.glob(str(RUN / "interpolation" / "interpolation_LN24HA_Sud_*.zarr"))[0])
    background = RUN / "postprocess" / "postprocess_LN24HA.zarr"
    stations = load_stations(RUN / "stations" / "stations_concatenees.nc", background, centroids_path=CENTROIDS, region_info_path=REGION_INFO, shores=["Sud"], min_days=0)
    reaches = load_reaches(background, stations.time, centroids_path=CENTROIDS, region_info_path=REGION_INFO, reach_index=reference["troncon_idx"].values[::20])
    written = json.loads((RUN / "interpolation" / "ecf_parameters_LN24HA_Sud.json").read_text(encoding="utf-8"))
    fitted = written["parametres_ecf"]
    method = OptimalInterpolation(distance=bounding_box, ecf_form="exponential", ratio_var_bg=0.15, variogram_bins=25, r0_bounds=(0.4, 0.95), l_bounds=(20.0, 120.0), hmax_divider=3.0, ecf_estimator="daily_centred", ecf_params=fitted if "repris_de" in written else None)
    prediction = method.fit(stations).predict(stations, reaches)
    np.testing.assert_allclose([method.ecf_params_["r0"], method.ecf_params_["l"]], [fitted["r0"], fitted["l"]], rtol=1e-6)
    ours = discharge_from_log(prediction.value, reaches.area)
    chain = reference["discharge"].sel(troncon_idx=reaches.table["reach_index"].to_numpy(), time=stations.time).values
    assert reaches.n == len(reference["troncon_idx"].values[::20])
    np.testing.assert_allclose(ours, chain, rtol=1e-10)
