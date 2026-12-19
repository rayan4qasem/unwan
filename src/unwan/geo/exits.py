"""Numbered motorway exits ("مخرج 15") as landmarks.

People in Riyadh give directions by ring-road exit number all the time, but Overture has no
exit points: only shops named after one ("STC Exit 15"). This module takes the numbered
``highway=motorway_junction`` nodes from OpenStreetMap, merges the one or two nodes each
direction has into one point per exit, and writes ``data/processed/<city>/exits.parquet``
with the same columns as ``places.parquet``. ``Gazetteer.load`` appends it to the places.

    python -m unwan.geo.exits --city riyadh            # download, then build
    python -m unwan.geo.exits --city riyadh --offline  # rebuild from data/raw/<city>/exits_osm.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import shapely
from shapely import STRtree

from unwan.config import CITIES, processed_dir, raw_dir

log = logging.getLogger(__name__)

OVERPASS = "https://overpass-api.de/api/interpreter"
RAW_NAME = "exits_osm.json"
OUT_NAME = "exits.parquet"
MERGE_M = 2000.0  # nodes with the same number closer than this are one exit
_REF = re.compile(r"\d{1,2}")


def download(city: str, attempts: int = 5) -> Path:
    """Numbered junction nodes inside the city box, as Overpass JSON (ODbL)."""
    w, s, e, n = CITIES[city]["bbox"]
    query = f'[out:json][timeout:120];node["highway"="motorway_junction"]({s},{w},{n},{e});out;'
    out = raw_dir(city) / RAW_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    wait = 10.0
    for k in range(attempts):
        r = httpx.post(OVERPASS, data={"data": query}, timeout=180, headers={"User-Agent": "unwan"})
        if r.status_code == 200 and r.text.lstrip().startswith("{"):
            out.write_text(r.text, encoding="utf-8")
            return out
        log.warning("Overpass busy (HTTP %s), retry %d in %.0f s", r.status_code, k + 1, wait)
        time.sleep(wait)
        wait *= 2
    raise SystemExit("Overpass did not answer; try again later or use --offline")


def merge_nodes(nodes: list[dict[str, Any]], proj: Any) -> list[dict[str, Any]]:
    """One point per exit number and place: the mean of its nodes within ``MERGE_M``."""
    by_ref: dict[str, list[tuple[float, float]]] = {}
    for el in nodes:
        ref = (el.get("tags") or {}).get("ref", "").strip()
        if _REF.fullmatch(ref):
            by_ref.setdefault(ref, []).append((float(el["lon"]), float(el["lat"])))
    exits: list[dict[str, Any]] = []
    for ref, pts in sorted(by_ref.items(), key=lambda kv: int(kv[0])):
        lon, lat = np.array(pts).T
        x, y = proj.to_xy(lon, lat)
        left = list(range(len(pts)))
        k = 0
        while left:
            seed = left[0]
            group = [i for i in left if np.hypot(x[i] - x[seed], y[i] - y[seed]) <= MERGE_M]
            left = [i for i in left if i not in group]
            exits.append(
                {
                    "ref": ref,
                    "k": k,
                    "lon": float(lon[group].mean()),
                    "lat": float(lat[group].mean()),
                }
            )
            k += 1
    return exits


def build(city: str, raw: Path | None = None) -> Path:
    from unwan.geo.gazetteer import Projector

    proj = Projector(CITIES[city]["utm_epsg"])
    nodes = json.loads((raw or raw_dir(city) / RAW_NAME).read_text(encoding="utf-8"))["elements"]
    exits = merge_nodes(nodes, proj)
    d = processed_dir(city)
    districts = pd.read_parquet(d / "districts.parquet")
    dist_xy = list(proj.geom_to_xy(shapely.from_wkb(districts["geometry"].values)))
    tree = STRtree(dist_xy)
    rows = []
    for ex in exits:
        x, y = proj.to_xy(ex["lon"], ex["lat"])
        pt = shapely.points(float(x), float(y))
        inside = tree.query(pt, predicate="within")
        if len(inside):
            did = int(inside[0])
        else:
            near = tree.query_nearest(pt, max_distance=1500)
            did = int(near[0]) if len(near) else -1
        ref = ex["ref"]
        rows.append(
            {
                "place_id": f"osm-exit-{ref}" + (f"-{ex['k']}" if ex["k"] else ""),
                "name_ar": f"مخرج {ref}",
                "name_en": f"Exit {ref}",
                "brand": None,
                "category": "exit",
                "overture_category": None,
                "head_ar": "مخرج",
                "head_en": "exit",
                "lon": ex["lon"],
                "lat": ex["lat"],
                "confidence": 1.0,
                "salience": 0.9,  # an exit number is one of the clearest clues in Riyadh
                "district_id": did,
                "aliases": [f"مخرج {ref}", f"Exit {ref}"],
            }
        )
    out = d / OUT_NAME
    pd.DataFrame(rows).to_parquet(out, index=False)
    log.info(
        "exits: %d points for %d numbers -> %s", len(rows), len({e["ref"] for e in exits}), out
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Numbered motorway exits from OpenStreetMap.")
    p.add_argument("--city", default="riyadh", choices=sorted(CITIES))
    p.add_argument("--offline", action="store_true", help="rebuild from the last download")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.offline:
        download(args.city)
    build(args.city)


if __name__ == "__main__":
    main()
