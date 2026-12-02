"""Compare les stratégies d'interpolation en validation croisée par station retirée, sur les stations d'une ronde RQH.

Usage : pixi run compare [--run D:/rqh/rqh_2026-11/run] [--platform LN24HA] [--shores Nord Sud] [--start 2020-01-01] [--end 2026-10-05] [--methods "SI RQH" OK] [--refit]

Écrit dans --output (results/ par défaut), pour chaque rive :

- scores-<plateforme>-<rive>.parquet : scores par station et par méthode.
- loo-<plateforme>-<rive>.npz : estimations ln(Q/A) et variances d'erreur, par méthode.
- parameters-<plateforme>-<rive>.json : paramètres ajustés et durée de chaque méthode.
"""

import argparse
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from rainette import leave_one_out
from rainette.hydro import scores
from rainette.hydro.benchmark import default_methods

from rqh_data import load_stations

RQH_KITDATA = Path(__file__).resolve().parents[2] / "rqh" / "run" / "kitdata" / "io"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--run", default="D:/rqh/rqh_2026-11/run", help="Dossier run d'une ronde RQH")
parser.add_argument("--platform", default="LN24HA")
parser.add_argument("--shores", nargs="+", default=["Nord", "Sud"])
parser.add_argument("--start", default="2020-01-01")
parser.add_argument("--end", default=None)
parser.add_argument("--attributes", default="data/basin-attributes.parquet")
parser.add_argument("--centroids", default=str(RQH_KITDATA / "centroides_bv.csv"))
parser.add_argument("--regions", default=str(RQH_KITDATA / "region_info.csv"))
parser.add_argument("--methods", nargs="*", default=None, help="Libellés des méthodes à garder, toutes par défaut")
parser.add_argument("--refit", action="store_true", help="Réajuster les paramètres sans la station retirée")
parser.add_argument("--min-days", type=int, default=365)
parser.add_argument("--output", default="results")
args = parser.parse_args()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("compare")
output = Path(args.output)
output.mkdir(parents=True, exist_ok=True)
attributes = pd.read_parquet(args.attributes) if Path(args.attributes).exists() else None
if attributes is None:
    log.warning("Table des attributs absente (%s) : les méthodes de Gower seront ignorées", args.attributes)

for shore in args.shores:
    stations = load_stations(
        Path(args.run) / "stations" / "stations_concatenees.nc",
        Path(args.run) / "postprocess" / f"postprocess_{args.platform}.zarr",
        centroids_path=args.centroids,
        region_info_path=args.regions,
        shores=[shore],
        start=args.start,
        end=args.end,
        min_days=args.min_days,
        attributes=attributes,
    )
    log.info("%s : %d stations, %d jours (%s à %s)", shore, stations.n, stations.n_times, str(stations.time[0])[:10], str(stations.time[-1])[:10])
    methods = default_methods(stations)
    if args.methods:
        methods = [m for m in methods if m.name in args.methods]
    tag = f"{args.platform}-{shore}" + ("-refit" if args.refit else "")
    all_scores, arrays, params = [], {}, {}
    for method in methods:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = leave_one_out(method, stations, refit=args.refit)
        # Les valeurs interpolées sont ln(Q/A) : l'exponentielle revient au débit spécifique
        all_scores.append(scores(result, inverse=np.exp, min_days=args.min_days).rename(columns={"nse_transformed": "nse_log"}))
        arrays[f"{method.name}/z_pred"] = result.value.astype(np.float32)
        if result.error_var is not None:
            arrays[f"{method.name}/error_var"] = result.error_var.astype(np.float32)
        fitted = {k: v for k, v in vars(method).items() if k.endswith("_") and isinstance(v, (int, float, dict))}
        params[method.name] = {"method": repr(method), "seconds": round(result.seconds, 1), "obs_error_var": result.obs_error_var, **fitted, "warnings": sorted({str(w.message) for w in caught})}
        log.info("%s %s : KGE' médian %.3f en %.0f s", shore, method.name, all_scores[-1]["kge_prime"].median(), result.seconds)
    table = pd.concat(all_scores, ignore_index=True).assign(shore=shore, platform=args.platform, refit=args.refit)
    table = table.merge(stations.table[["station_id", "reach_id", "region", "area_station"]].rename(columns={"station_id": "station"}), on="station", how="left")
    table.to_parquet(output / f"scores-{tag}.parquet", index=False)
    np.savez_compressed(output / f"loo-{tag}.npz", ids=stations.ids.astype(str), time=stations.time, z_obs=stations.obs.astype(np.float32), z_bg=stations.background.astype(np.float32), **arrays)
    (output / f"parameters-{tag}.json").write_text(json.dumps(params, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    log.info("Écrit : %s", output / f"scores-{tag}.parquet")
