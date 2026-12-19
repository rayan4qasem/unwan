"""Districts Overture lacks, from OpenStreetMap ("حي الياسمين", "حي النرجس").

Overture names 68 Riyadh neighbourhoods; the city has about 190. OpenStreetMap maps most of the
rest as ``place=neighbourhood|suburb|quarter`` areas. This module downloads them, keeps the ones
whose name is not already an Overture district, and writes
``data/processed/<city>/districts_osm.parquet`` with the columns of ``districts.parquet``.
``Gazetteer.load`` appends it after the Overture districts.

The extra districts are only *named* and used as district clues by the resolver. They do not
take part in the territories, the district of a building or place, ``Gazetteer.district_at`` or
the train/test split, so `make synth` and the synthetic evaluation sets are unchanged.

    python -m unwan.geo.osm_districts --city riyadh            # download, then build
    python -m unwan.geo.osm_districts --city riyadh --offline  # rebuild from the last download

Data © OpenStreetMap contributors, ODbL.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shapely
from rapidfuzz import fuzz
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polygonize, unary_union

from unwan.config import CITIES, processed_dir, raw_dir
from unwan.geo.osm import overpass
from unwan.text.normalize import is_arabic, match_key

log = logging.getLogger(__name__)

RAW_NAME = "districts_osm.json"
OUT_NAME = "districts_osm.parquet"
SOURCES = ("osm", "osm_point")  # geom_source of the appended rows (gazetteer.OSM_DISTRICT_SOURCES)
PLACE_RE = "^(suburb|neighbourhood|quarter)$"
POINT_RADIUS_M = 1000.0  # a district known only as a point: a disc this wide
SAME_NAME = 90.0  # fuzz.ratio at or above which an OSM name is an Overture district already
MIN_AREA_M2 = 50_000.0
MAX_GAP_DEG = 0.003  # about 300 m: wider gaps between boundary pieces are not bridged


def download(city: str) -> Path:
    """Neighbourhood, suburb and quarter features inside the city box, with geometry."""
    w, s, e, n = CITIES[city]["bbox"]
    bb = f"({s},{w},{n},{e})"
    query = (
        "[out:json][timeout:180];("
        f'node["place"~"{PLACE_RE}"]{bb};'
        f'way["place"~"{PLACE_RE}"]{bb};'
        f'relation["place"~"{PLACE_RE}"]{bb};'
        ");out geom;"
    )
    return overpass(query, raw_dir(city) / RAW_NAME)


def _names(tags: dict[str, str]) -> tuple[str | None, str | None]:
    from unwan.geo.gazetteer import _clean_district

    name = tags.get("name")
    ar = tags.get("name:ar") or (name if name and is_arabic(name) else None)
    en = tags.get("name:en") or (name if name and not is_arabic(name) else None)
    return _clean_district(ar, "ar"), _clean_district(en, "en")


def _line(coords: list[dict[str, float]]) -> LineString | None:
    pts = [(c["lon"], c["lat"]) for c in coords]
    return LineString(pts) if len(pts) >= 2 else None


def element_geometry(el: dict[str, Any]) -> Any:
    """A polygon (lon/lat) for a way or multipolygon relation, a point for a node, else None."""
    if el["type"] == "node":
        return Point(el["lon"], el["lat"])
    if el["type"] == "way":
        pts = [(c["lon"], c["lat"]) for c in el.get("geometry", [])]
        return Polygon(pts) if len(pts) >= 4 and pts[0] == pts[-1] else None
    outer = [
        ln
        for m in el.get("members", [])
        if m.get("type") == "way" and m.get("role") in ("outer", "") and m.get("geometry")
        for ln in [_line(m["geometry"])]
        if ln is not None
    ]
    if not outer:
        return None
    polys = list(polygonize(unary_union(outer)))
    if polys:
        return shapely.make_valid(unary_union(polys))
    return _chain_ring(outer)


def _chain_ring(lines: list[LineString], max_gap_deg: float = MAX_GAP_DEG) -> Polygon | None:
    """Join outer ways end to end into one ring, bridging small gaps between them.

    Some Riyadh boundaries are drawn as pieces that do not quite meet (10 to 150 m apart), so
    ``polygonize`` finds no closed ring. Greedily append the piece whose nearer end is closest
    to the current end; give up if any gap, or the closing one, is wider than ``max_gap_deg``.
    """
    left = [list(ln.coords) for ln in lines]
    ring = left.pop(0)
    while left:
        end = np.array(ring[-1])
        gaps = [
            (float(np.hypot(*(np.array(c[0]) - end))), i, False) for i, c in enumerate(left)
        ] + [(float(np.hypot(*(np.array(c[-1]) - end))), i, True) for i, c in enumerate(left)]
        gap, i, rev = min(gaps)
        if gap > max_gap_deg:
            return None
        nxt = left.pop(i)
        ring += nxt[::-1] if rev else nxt
    if np.hypot(*(np.array(ring[0]) - np.array(ring[-1]))) > max_gap_deg or len(ring) < 4:
        return None
    poly = shapely.make_valid(Polygon(ring))
    return poly if poly.geom_type in ("Polygon", "MultiPolygon") and poly.area > 0 else None


def is_known(key: str, known: list[str]) -> bool:
    """Is this folded name an Overture district already, or an umbrella of some ("ام حمام"
    for "ام حمام غربي" and "ام حمام شرقي")?"""
    return any(
        fuzz.ratio(key, k) >= SAME_NAME or (len(key) >= 5 and k.startswith(key + " "))
        for k in known
        if k
    )


def select(elements: list[dict[str, Any]], known: list[str]) -> list[dict[str, Any]]:
    """One record per new district name: areas before points, larger areas first."""
    best: dict[str, dict[str, Any]] = {}
    known_keys = [k for k in known if k]
    for el in elements:
        ar, en = _names(el.get("tags") or {})
        if not ar:
            continue
        key = match_key(ar)
        if not key or is_known(key, known_keys):
            continue
        geom = element_geometry(el)
        if geom is None or geom.is_empty:
            continue
        is_area = geom.geom_type in ("Polygon", "MultiPolygon")
        rank = (1 if is_area else 0, shapely.area(geom) if is_area else 0.0)
        cur = best.get(key)
        if cur is None or rank > cur["rank"]:
            best[key] = {
                "key": key,
                "name_ar": ar,
                "name_en": en,
                "geom": geom,
                "rank": rank,
                "osm": f"{el['type']}/{el['id']}",
            }
    return sorted(best.values(), key=lambda r: r["key"])


def build(city: str, raw: Path | None = None) -> Path:
    from unwan.geo.gazetteer import Projector

    proj = Projector(CITIES[city]["utm_epsg"])
    d = processed_dir(city)
    base = pd.read_parquet(d / "districts.parquet")
    known = [match_key(v) for col in ("name_ar",) for v in base[col].dropna()]
    elements = json.loads((raw or raw_dir(city) / RAW_NAME).read_text(encoding="utf-8"))["elements"]
    city_xy = proj.geom_to_xy(box(*CITIES[city]["bbox"]))
    rows = []
    for r in select(elements, known):
        g = proj.geom_to_xy(r["geom"])
        if g.geom_type == "Point":
            g, source = g.buffer(POINT_RADIUS_M), "osm_point"
        else:
            source = "osm"
        g = shapely.make_valid(g).intersection(city_xy)
        if g.is_empty or g.area < MIN_AREA_M2 or not city_xy.contains(g.point_on_surface()):
            continue
        rows.append({**r, "geom_xy": g, "geom_source": source})
    df = pd.DataFrame(rows)
    c = shapely.point_on_surface(df["geom_xy"].values)
    lon, lat = proj.to_lonlat(shapely.get_x(c), shapely.get_y(c))
    wkb = shapely.to_wkb(proj.geom_to_lonlat(df["geom_xy"].values))
    out_df = pd.DataFrame(
        {
            "district_id": np.arange(len(base), len(base) + len(df)),
            "name_ar": df["name_ar"],
            "name_en": df["name_en"],
            "key": df["key"],
            "lon": lon,
            "lat": lat,
            "area_km2": shapely.area(df["geom_xy"].values) / 1e6,
            "geom_source": df["geom_source"],
            "geometry": wkb,
            "core_geometry": wkb,
            "osm_id": df["osm"],
        }
    )
    out = d / OUT_NAME
    out_df.to_parquet(out, index=False)
    log.info(
        "osm districts: %d new (%d areas, %d points) -> %s",
        len(out_df),
        int((out_df["geom_source"] == "osm").sum()),
        int((out_df["geom_source"] == "osm_point").sum()),
        out,
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Districts Overture lacks, from OpenStreetMap.")
    p.add_argument("--city", default="riyadh", choices=sorted(CITIES))
    p.add_argument("--offline", action="store_true", help="rebuild from the last download")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.offline:
        download(args.city)
    build(args.city)


if __name__ == "__main__":
    main()
