"""Catchment attributes of each RQH reach, from the meandre database.

meandre attributes describe the local unit of each reach: slope, elevation, land cover and soil texture of the area draining directly into the reach. Similarity between gauged catchments concerns the whole upstream catchment, so this module aggregates each local attribute over the upstream catchment, as an area-weighted mean, following the reach network.

Sources, under the meandre data root (D:/meandre-data by default):

- quebec/<territory>.duckdb: tables `nodes` (node_idx, node_id, lon, lat, topo_order), `edges` (src upstream, dst downstream) and `territorial` (area_km2_local).
- quebec/territorial-raw-QC.parquet: non-normalised local attributes of all territories, rows in node_idx order.
- derives/auxiliaires/depots-sigeom-carto-troncons.parquet: permeability of surface deposits (SIGEOM), keys `region` and `troncon` (= node_id).

The RQH reach identifier is the territory code in upper case followed by node_id on five digits, for instance OUTV00042.

Known limits. The network of each territory is closed: a reach that receives another territory does not aggregate its attributes (about thirty reaches of OUTM, whose recomputed drainage area is then too small). The SIGEOM deposit map does not cover the whole territory: deposit classes are missing for about two reaches out of three.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LOCAL_ATTRIBUTES = (
    "mean_slope_pct",
    "mean_elevation_m",
    "f_forest",
    "f_agriculture",
    "f_urban",
    "f_wetland",
    "f_water",
    "f_sand",
    "f_silt",
    "f_clay",
    "lake_fraction",
)

DEPOSIT_CLASSES = {
    "depot_tres_permeable": "deposit_very_permeable",
    "depot_permeable": "deposit_permeable",
    "depot_moyennement_permeable": "deposit_moderately_permeable",
    "depot_peu_permeable": "deposit_low_permeability",
    "depot_tres_peu_permeable": "deposit_very_low_permeability",
    "depot_roc": "deposit_rock",
}


def upstream_sum(values: np.ndarray, src: np.ndarray, dst: np.ndarray, topo_order: np.ndarray) -> np.ndarray:
    """Sum of `values` over each upstream catchment, the reach included. Reaches are visited from upstream to downstream (increasing topo_order)."""
    downstream = np.full(len(values), -1)
    downstream[src] = dst
    total = np.array(values, dtype=float, copy=True)
    for node in np.argsort(topo_order, kind="stable"):
        target = downstream[node]
        if target >= 0:
            total[target] += total[node]
    return total


def _area_weighted(values: np.ndarray, weight: np.ndarray, src, dst, topo) -> np.ndarray:
    known = np.isfinite(values)
    weighted = upstream_sum(np.where(known, weight * values, 0.0), src, dst, topo)
    covered = upstream_sum(np.where(known, weight, 0.0), src, dst, topo)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(covered > 0, weighted / covered, np.nan)


def _territory(con, raw: pd.DataFrame, deposits: pd.DataFrame | None, region: str) -> pd.DataFrame:
    nodes = con.sql("select node_idx, node_id, lon, lat, topo_order from nodes order by node_idx").df()
    edges = con.sql("select src, dst from edges").df()
    local_area = con.sql("select node_idx, area_km2_local from territorial order by node_idx").df()
    n = len(nodes)
    if not np.array_equal(nodes["node_idx"].to_numpy(), np.arange(n)) or not np.array_equal(local_area["node_idx"].to_numpy(), np.arange(n)):
        raise ValueError(f"{region}: node_idx is not the sequence 0..{n - 1}")
    if len(raw) != n:
        raise ValueError(f"{region}: {len(raw)} attribute rows for {n} reaches")
    src, dst = edges["src"].to_numpy(), edges["dst"].to_numpy()
    if len(np.unique(src)) != len(src):
        raise ValueError(f"{region}: a reach has several downstream reaches")
    topo = nodes["topo_order"].to_numpy()
    area = local_area["area_km2_local"].to_numpy().astype(float)
    if np.any(~np.isfinite(area)) or np.any(area < 0):
        raise ValueError(f"{region}: missing or negative local area")
    basin_area = upstream_sum(area, src, dst, topo)
    out = {
        "reach_id": [f"{region.upper()}{i:05d}" for i in nodes["node_id"].to_numpy()],
        "region": [region.upper()] * n,
        "drainage_area_km2": basin_area,
        "log_drainage_area": np.log(basin_area),
        "strahler_order": raw["strahler_order"].to_numpy().astype(float),
        "dist_to_outlet_km": raw["dist_to_outlet_km"].to_numpy().astype(float),
        "lon_upstream": _area_weighted(nodes["lon"].to_numpy().astype(float), area, src, dst, topo),
        "lat_upstream": _area_weighted(nodes["lat"].to_numpy().astype(float), area, src, dst, topo),
    }
    for name in LOCAL_ATTRIBUTES:
        out[name] = _area_weighted(raw[name].to_numpy().astype(float), area, src, dst, topo)
    if deposits is not None:
        dep = deposits[deposits["region"] == region].sort_values("troncon")
        matched = len(dep) == n and np.array_equal(dep["troncon"].to_numpy(), nodes["node_id"].to_numpy())
        for source, name in DEPOSIT_CLASSES.items():
            if matched:
                cover = np.nan_to_num(dep[f"couv_{source}"].to_numpy().astype(float))
                out[name] = _area_weighted(np.nan_to_num(dep[source].to_numpy().astype(float)), area * cover, src, dst, topo)
            else:
                out[name] = np.full(n, np.nan)
    return pd.DataFrame(out)


def basin_attributes(data_root: str | Path = "D:/meandre-data", regions: list[str] | None = None, deposits: bool = True) -> pd.DataFrame:
    """Upstream catchment attributes of each reach, one row per RQH reach, as a pandas DataFrame."""
    import duckdb

    root = Path(data_root)
    raw_all = pd.read_parquet(root / "quebec" / "territorial-raw-QC.parquet")
    regions = regions or list(dict.fromkeys(raw_all["region"].tolist()))
    deposit_path = root / "derives" / "auxiliaires" / "depots-sigeom-carto-troncons.parquet"
    deposit_table = pd.read_parquet(deposit_path) if deposits and deposit_path.exists() else None
    frames = []
    for region in regions:
        with duckdb.connect(str(root / "quebec" / f"{region}.duckdb"), read_only=True) as con:
            frames.append(_territory(con, raw_all[raw_all["region"] == region], deposit_table, region))
    return pd.concat(frames, ignore_index=True)
