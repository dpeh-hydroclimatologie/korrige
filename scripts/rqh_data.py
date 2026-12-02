"""Stations, reaches and simulations of an RQH run, as `rainette.Sites`.

The interpolated variable is the log specific discharge, ln(Q/A). The projection and the transform happen here, outside rainette.

The preparation follows `pyhydroclim.rqh.ConfigurableInterpolationPipeline`:

- A discharge above 1e5 m³/s is a fill value and becomes missing.
- An observation below `min_discharge` is missing. A simulation below this threshold is a dry reach and is set to the threshold.
- The simulation of a station's reach is scaled to the station area, Qs x A_station / A_reach, so the simulated log specific discharge is that of the reach.
- Distances use the catchment centroids (centroides_bv.csv) when the reach is listed there, and the gauge or outlet location otherwise. The gauge location is kept in the table columns x_gauge and y_gauge.

The territory of a station is the prefix of its reach, and its shore is the column `rive` of the territory in region_info.csv.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from rainette import Sites

FILL_THRESHOLD = 1e5


def log_specific_discharge(discharge: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Log of the specific discharge, z = ln(Q/A) (equations 2 and 3 of Lachance-Cloutier et al., 2017). A zero, negative or missing discharge gives NaN."""
    area = np.asarray(area, dtype=float).reshape(-1, *([1] * (np.ndim(discharge) - 1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.asarray(discharge, dtype=float) / area
        return np.log(np.where(ratio > 0, ratio, np.nan))


def discharge_from_log(z: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Discharge Q = A exp(z)."""
    area = np.asarray(area, dtype=float).reshape(-1, *([1] * (np.ndim(z) - 1)))
    return area * np.exp(z)


def project_km(lon: np.ndarray, lat: np.ndarray, crs: str = "EPSG:32198") -> tuple[np.ndarray, np.ndarray]:
    """Longitude and latitude in degrees to projected coordinates in km (Quebec Lambert by default)."""
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x) / 1000.0, np.asarray(y) / 1000.0


def _centroid_coordinates(ids: np.ndarray, lon: np.ndarray, lat: np.ndarray, centroids_path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Catchment centroid of each reach when listed, otherwise the given location. Also returns the mask of listed reaches."""
    lon, lat = np.asarray(lon, float).copy(), np.asarray(lat, float).copy()
    if centroids_path is None:
        return lon, lat, np.zeros(len(ids), dtype=bool)
    centroids = pd.read_csv(centroids_path, dtype={"troncon_id": str})
    joined = pd.DataFrame({"troncon_id": [str(t) for t in ids]}).merge(centroids, on="troncon_id", how="left", validate="many_to_one")
    found = joined["lon_bv"].notna().to_numpy()
    lon[found] = joined["lon_bv"].to_numpy(dtype=float)[found]
    lat[found] = joined["lat_bv"].to_numpy(dtype=float)[found]
    return lon, lat, found


def _clean(q_obs: np.ndarray | None, q_bg: np.ndarray | None, min_discharge: float):
    if q_obs is not None:
        q_obs = np.where(np.abs(q_obs) > FILL_THRESHOLD, np.nan, q_obs)
        q_obs = np.where(q_obs < min_discharge, np.nan, q_obs)
    if q_bg is not None:
        q_bg = np.where(np.abs(q_bg) > FILL_THRESHOLD, np.nan, q_bg)
        q_bg = np.where(q_bg < min_discharge, min_discharge, q_bg)
    return q_obs, q_bg


def _shores(regions: list[str], region_info_path) -> list[str | None]:
    table = pd.read_csv(region_info_path)
    lookup = {region: None if pd.isna(shore) else shore for region, shore in zip(table["region_id"].str.upper(), table["rive"])}
    return [lookup.get(r) for r in regions]


def _join_attributes(table: pd.DataFrame, attributes: pd.DataFrame, log_area: np.ndarray) -> pd.DataFrame:
    """Left join of the catchment attributes on reach_id, rows kept in order. `log_area` replaces the log_drainage_area of the attributes."""
    joined = table.merge(attributes, on="reach_id", how="left", suffixes=("", "_attr"), validate="many_to_one")
    joined["log_drainage_area"] = log_area
    return joined


def load_stations(
    stations_path: str | Path,
    background_path: str | Path,
    centroids_path: str | Path | None = None,
    region_info_path: str | Path | None = None,
    shores: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    min_discharge: float = 1e-6,
    min_days: int = 365,
    attributes: pd.DataFrame | None = None,
    crs: str = "EPSG:32198",
) -> Sites:
    """Gauged stations of an RQH run with the simulation of one platform.

    Parameters
    ----------
    stations_path : stations_concatenees.nc (station_id, discharge, drainage_area, troncon_id, lon, lat).
    background_path : postprocess_<platform>.zarr (troncon_id, Dis, drainage_area).
    centroids_path : centroides_bv.csv (troncon_id, lon_bv, lat_bv). None: gauge locations.
    region_info_path : region_info.csv (region_id, rive). Required when `shores` is given.
    shores : shores to keep, for instance ["Nord"]. None: all.
    start, end : period, bounds included.
    min_days : minimum number of days where both observation and simulation exist.
    attributes : pandas DataFrame of catchment attributes keyed by reach_id, joined to the site table. Their log_drainage_area is replaced by the station area.
    """
    import xarray as xr

    obs = xr.open_dataset(stations_path)
    station_reach = np.array([str(t) for t in obs["troncon_id"].values])
    keep = np.array([len(t) > 0 and t.lower() != "nan" for t in station_reach])
    obs = obs.isel(station_id=np.flatnonzero(keep))
    station_reach = station_reach[keep]

    bg = xr.open_zarr(background_path)
    bg_ids = np.array([str(t) for t in bg["troncon_id"].values])
    position = {t: i for i, t in enumerate(bg_ids)}
    found = np.array([t in position for t in station_reach])
    obs = obs.isel(station_id=np.flatnonzero(found))
    station_reach = station_reach[found]
    bg = bg.isel(troncon_idx=[position[t] for t in station_reach])

    obs = obs.sel(time=slice(start, end))
    bg = bg.sel(time=slice(start, end))
    common = np.intersect1d(obs["time"].values, bg["time"].values)
    if common.size == 0:
        raise ValueError("No day common to observations and simulation")
    q_obs, q_bg = _clean(obs["discharge"].sel(time=common).values.astype(float), bg["Dis"].sel(time=common).values.astype(float), min_discharge)
    area_station = obs["drainage_area"].values.astype(float)
    area_reach = bg["drainage_area"].values.astype(float)
    z_obs = log_specific_discharge(q_obs, area_station)
    z_bg = log_specific_discharge(q_bg, area_reach)

    gauge_lon, gauge_lat = obs["lon"].values.astype(float), obs["lat"].values.astype(float)
    table = pd.DataFrame({
        "station_id": [str(s) for s in obs["station_id"].values],
        "reach_id": station_reach,
        "region": [t[:4].upper() for t in station_reach],
        "lon": gauge_lon,
        "lat": gauge_lat,
        "area_station": area_station,
        "area_reach": area_reach,
    })
    obs.close()
    lon, lat, has_centroid = _centroid_coordinates(station_reach, gauge_lon, gauge_lat, centroids_path)
    x, y = project_km(lon, lat, crs)
    x_gauge, y_gauge = project_km(gauge_lon, gauge_lat, crs)
    table = table.assign(has_centroid=has_centroid, x_gauge=x_gauge, y_gauge=y_gauge)

    if region_info_path is not None:
        table["shore"] = _shores(table["region"].tolist(), region_info_path)
    if shores is not None and "shore" not in table.columns:
        raise ValueError("Filtering by shore requires region_info_path")
    selected = table["shore"].isin(shores).to_numpy(copy=True) if shores is not None else np.ones(len(table), dtype=bool)
    selected &= (np.isfinite(z_obs) & np.isfinite(z_bg)).sum(axis=1) >= min_days
    selected &= np.isfinite(x) & np.isfinite(y)

    if attributes is not None:
        # The meandre network ignores inflows from another territory, so the station area replaces the recomputed drainage area
        table = _join_attributes(table, attributes, np.log(area_station))

    index = np.flatnonzero(selected)
    return Sites(ids=table["station_id"].to_numpy(dtype=object)[index], x=x[index], y=y[index], area=area_station[index], obs=z_obs[index], background=z_bg[index], time=common, table=table.iloc[index])


def load_reaches(
    background_path: str | Path,
    time: np.ndarray,
    centroids_path: str | Path | None = None,
    region_info_path: str | Path | None = None,
    shores: list[str] | None = None,
    reach_index: np.ndarray | None = None,
    min_discharge: float = 1e-6,
    attributes: pd.DataFrame | None = None,
    crs: str = "EPSG:32198",
) -> Sites:
    """Reaches of one platform, with their simulation on the days `time`, to be corrected by `predict`.

    Coordinates are the catchment centroids when `centroids_path` is given, otherwise the reach outlets (lon, lat of the zarr). The outlet is also kept in x_gauge and y_gauge, so that a distance on gauges and outlets applies to stations and reaches alike. `reach_index` restricts the reaches to these positions along the zarr dimension troncon_idx.
    """
    import xarray as xr

    bg = xr.open_zarr(background_path)
    if reach_index is None:
        reach_index = np.arange(bg.sizes["troncon_idx"])
    bg = bg.isel(troncon_idx=np.asarray(reach_index))
    ids = np.array([str(t) for t in bg["troncon_id"].values])
    regions = [t[:4].upper() for t in ids]
    selected = np.ones(len(ids), dtype=bool)
    shore_column = None
    if region_info_path is not None:
        shore_column = _shores(regions, region_info_path)
    if shores is not None:
        if shore_column is None:
            raise ValueError("Filtering by shore requires region_info_path")
        selected &= np.array([r in shores for r in shore_column])
    area = bg["drainage_area"].values.astype(float)
    outlet_lon, outlet_lat = bg["lon"].values.astype(float), bg["lat"].values.astype(float)
    selected &= np.isfinite(area) & (area > 0) & np.isfinite(outlet_lon) & np.isfinite(outlet_lat)
    index = np.flatnonzero(selected)
    _, q_bg = _clean(None, bg["Dis"].isel(troncon_idx=index).sel(time=time).values.astype(float), min_discharge)
    lon, lat, has_centroid = _centroid_coordinates(ids[index], outlet_lon[index], outlet_lat[index], centroids_path)
    x, y = project_km(lon, lat, crs)
    x_gauge, y_gauge = project_km(outlet_lon[index], outlet_lat[index], crs)
    table = pd.DataFrame({"reach_id": ids[index], "reach_index": np.asarray(reach_index)[index], "region": [regions[i] for i in index], "has_centroid": has_centroid, "x_gauge": x_gauge, "y_gauge": y_gauge})
    if shore_column is not None:
        table["shore"] = [shore_column[i] for i in index]
    if attributes is not None:
        table = _join_attributes(table, attributes, np.log(area[index]))
    return Sites(ids=ids[index], x=x, y=y, area=area[index], background=log_specific_discharge(q_bg, area[index]), time=np.asarray(time), table=table)
