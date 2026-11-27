"""Écrit la table des propriétés du bassin amont de chaque tronçon RQH, à partir de la base de meandre.

Usage : pixi run attributes [--meandre D:/meandre-data] [--output data/basin-attributes.parquet]

Le script vérifie que l'aire drainée recalculée par le réseau concorde avec celle de meandre, pour s'assurer que les lignes d'attributs sont bien appariées aux tronçons.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rainette.adapters.meandre import basin_attributes

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--meandre", default="D:/meandre-data")
parser.add_argument("--output", default="data/basin-attributes.parquet")
args = parser.parse_args()

table = basin_attributes(args.meandre)
raw = pd.read_parquet(Path(args.meandre) / "quebec" / "territorial-raw-QC.parquet")
# Dans territorial-raw-QC, drainage_area_km2 est log1p de l'aire drainée
gap = np.abs(np.log1p(table["drainage_area_km2"].to_numpy()) - raw["drainage_area_km2"].to_numpy())
print(f"{len(table)} tronçons, {table['region'].nunique()} territoires")
print(f"Écart d'aire drainée avec meandre, en log1p : médiane {np.median(gap):.2e}, maximum {gap.max():.2e}")
missing = table.drop(columns=["reach_id", "region"]).isna().sum()
print("Valeurs manquantes par attribut :", {name: int(count) for name, count in missing.items() if count > 0} or "aucune")
Path(args.output).parent.mkdir(parents=True, exist_ok=True)
table.to_parquet(args.output, index=False)
print(f"Écrit : {args.output}")
