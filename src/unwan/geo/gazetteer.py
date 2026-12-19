"""Build and load the city gazetteer: districts, streets, landmarks, building points.

``build(city)`` turns the raw Overture layers into four tidy tables in
``data/processed/<city>/``. ``Gazetteer.load(city)`` reads them back with projected (metre)
coordinates and spatial indexes, ready for the generator and the resolver.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from pyproj import Transformer
from shapely import STRtree
from shapely.geometry import MultiPoint, Point, box
from shapely.geometry.base import BaseGeometry

from unwan.config import CITIES, ROOT, processed_dir, raw_dir
from unwan.geo.aliases import BRANDS, CATEGORIES, GENERIC_WORDS
from unwan.parse.features import Lexicons
from unwan.text.normalize import is_arabic, match_key

log = logging.getLogger(__name__)

_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z0-9'&.\- ]*[A-Za-z0-9]|[A-Za-z]")
_ARABIC_RUN_RE = re.compile(r"[؀-ۿ][؀-ۿ0-9 ]*[؀-ۿ0-9]|[؀-ۿ]")
_STREET_PREFIX_AR = re.compile(r"^(?:شارع|طريق|ش\.|ط\.)\s*")
_STREET_SUFFIX_EN = re.compile(r"\s*\b(?:street|st\.?|road|rd\.?|avenue|ave\.?)$", re.I)
_DISTRICT_PREFIX_AR = re.compile(r"^(?:حي|ح\.)\s*")
_DISTRICT_SUFFIX_EN = re.compile(r"\s*\b(?:district|distrikt|dist\.?|neighbou?rhood)$", re.I)
_DISTRICT_PREFIX_EN = re.compile(r"^(?:district of|hayy)\s*", re.I)
# Named areas in Overture's neighbourhood layer that are not residential districts.
# geom_source of districts appended from OpenStreetMap (unwan.geo.osm_districts)
OSM_DISTRICT_SOURCES = ("osm", "osm_point")
_NOT_DISTRICT_AR = re.compile(r"^(?:ساحه|ساحة|جامعه|جامعة|ميدان)")
_MAJOR_CLASSES = {"motorway", "trunk", "primary"}
_ROAD_CLASS_RANK = {
    "motorway": 6,
    "trunk": 5,
    "primary": 4,
    "secondary": 3,
    "tertiary": 2,
    "unclassified": 1,
    "residential": 1,
    "living_street": 0,
    "service": 0,
    "unknown": 0,
}
_DRIVABLE = set(_ROAD_CLASS_RANK)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


class Projector:
    """lon/lat <-> metric UTM coordinates for one city."""

    def __init__(self, epsg: int) -> None:
        self.fwd = Transformer.from_crs(4326, epsg, always_xy=True)
        self.inv = Transformer.from_crs(epsg, 4326, always_xy=True)

    def to_xy(self, lon: Any, lat: Any) -> tuple[np.ndarray, np.ndarray]:
        x, y = self.fwd.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
        return np.asarray(x), np.asarray(y)

    def to_lonlat(self, x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
        lon, lat = self.inv.transform(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        return np.asarray(lon), np.asarray(lat)

    def geom_to_xy(self, geoms: Any) -> Any:
        return shapely.transform(
            geoms, lambda c: np.column_stack(self.fwd.transform(c[:, 0], c[:, 1]))
        )

    def geom_to_lonlat(self, geoms: Any) -> Any:
        return shapely.transform(
            geoms, lambda c: np.column_stack(self.inv.transform(c[:, 0], c[:, 1]))
        )


def _names(n: Any) -> tuple[str | None, dict[str, str]]:
    if n is None:
        return None, {}
    common = n.get("common") if isinstance(n, dict) else None
    return n.get("primary"), dict(common or [])


def split_scripts(name: str) -> tuple[str | None, str | None]:
    """Split a mixed name like ``"Apex For Medical Wear ابيكس للملابس"`` into (ar, en)."""
    ar = " ".join(m.group().strip() for m in _ARABIC_RUN_RE.finditer(name)).strip() or None
    en = " ".join(m.group().strip() for m in _LATIN_RE.finditer(name)).strip() or None
    return ar, en


def _clean_district(name: str | None, lang: str) -> str | None:
    if not name:
        return None
    name = name.strip()
    if lang == "ar":
        name = _DISTRICT_PREFIX_AR.sub("", name)
    else:
        name = _DISTRICT_PREFIX_EN.sub("", _DISTRICT_SUFFIX_EN.sub("", name))
    return name.strip() or None


@lru_cache(maxsize=1)
def _brand_index() -> dict[str, str]:
    idx: dict[str, str] = {}
    for key, forms in BRANDS.items():
        for f in forms:
            idx[match_key(f)] = key
    return idx


@lru_cache(maxsize=1)
def _brand_regex() -> re.Pattern[str]:
    forms = sorted((f for f in _brand_index() if len(f) >= 4), key=len, reverse=True)
    return re.compile(r"(^| )(" + "|".join(re.escape(f) for f in forms) + r")( |$)")


def brand_of(*names: str | None) -> str | None:
    idx = _brand_index()
    for n in names:
        if not n:
            continue
        k = match_key(n)
        if k in idx:
            return idx[k]
        # name contains a brand spelling ("هايبر بنده العليا")
        m = _brand_regex().search(k)
        if m:
            return idx[m.group(2)]
    return None


def _canonical_brand_names(key: str) -> tuple[str | None, str | None]:
    forms = BRANDS[key]
    ar = next((f for f in forms if is_arabic(f)), None)
    en = next((f for f in forms if not is_arabic(f)), None)
    return ar, (en.title() if en else None)


# --------------------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------------------


def build_districts(city: str, proj: Projector, source: str = "overture") -> pd.DataFrame:
    """District polygons: Overture outlines grown into territories, or the official ones."""
    city_poly_xy = proj.geom_to_xy(box(*CITIES[city]["bbox"]))
    if source == "official":
        from unwan.geo import official  # build-time only; keeps httpx out of serving

        df = official.load(city)
        df["name_ar"] = [_clean_district(v, "ar") for v in df["name_ar"]]
        df["name_en"] = [_clean_district(v, "en") for v in df["name_en"]]
        df["geom_source"] = "official"
        df = _dedupe_districts(df, proj, city_poly_xy)
        df["core_xy"] = df["geom_xy"]  # they already tile the city: no territories needed
    else:
        df = _overture_districts(city, proj, city_poly_xy)
    c = shapely.point_on_surface(df["geom_xy"].values)
    lon, lat = proj.to_lonlat(shapely.get_x(c), shapely.get_y(c))
    df["district_id"] = np.arange(len(df))
    df["lon"], df["lat"] = lon, lat
    df["area_km2"] = shapely.area(df["core_xy"].values) / 1e6
    df["geometry"] = shapely.to_wkb(proj.geom_to_lonlat(df["geom_xy"].values))
    df["core_geometry"] = shapely.to_wkb(proj.geom_to_lonlat(df["core_xy"].values))
    return df[
        [
            "district_id",
            "name_ar",
            "name_en",
            "key",
            "lon",
            "lat",
            "area_km2",
            "geom_source",
            "geometry",
            "core_geometry",
        ]
    ]


def _dedupe_districts(df: pd.DataFrame, proj: Projector, city_xy: BaseGeometry) -> pd.DataFrame:
    """One record per folded name (earlier rows win), projected, centre inside the city."""
    df = df[df["name_ar"].notna()].copy()
    df["key"] = df["name_ar"].map(match_key)
    df = df.drop_duplicates("key", keep="first").reset_index(drop=True)
    df["geom_xy"] = proj.geom_to_xy(df["geom"].values)
    centers = shapely.point_on_surface(df["geom_xy"].values)
    return df[shapely.contains(city_xy, centers)].reset_index(drop=True)


def _overture_districts(city: str, proj: Projector, city_poly_xy: BaseGeometry) -> pd.DataFrame:
    raw = raw_dir(city)
    rows: list[dict[str, Any]] = []
    for layer in ("division_areas", "divisions"):
        df = pq.read_table(raw / f"{layer}.parquet").to_pandas()
        df = df[df["subtype"].isin(["neighborhood", "microhood"])]
        for _, r in df.iterrows():
            primary, common = _names(r["names"])
            ar = common.get("ar") or (primary if primary and is_arabic(primary) else None)
            en = common.get("en") or (primary if primary and not is_arabic(primary) else None)
            ar, en = _clean_district(ar, "ar"), _clean_district(en, "en")
            if (
                not ar
                or ar.startswith("بلديه")
                or ar.startswith("بلدية")
                or _NOT_DISTRICT_AR.match(ar)
            ):
                continue
            g = shapely.from_wkb(r["geometry"])
            rows.append(
                {
                    "name_ar": ar,
                    "name_en": en,
                    "geom": g,
                    "geom_source": "polygon" if layer == "division_areas" else "point",
                }
            )
    # Prefer polygon records, then keep one record per name.
    df = pd.DataFrame(rows).sort_values(
        "geom_source", key=lambda s: s.map({"polygon": 0, "point": 1})
    )
    df = _dedupe_districts(df, proj, city_poly_xy)
    centers = shapely.point_on_surface(df["geom_xy"].values)

    # Point-only districts get a Voronoi cell, minus the real polygons, capped at 3 km.
    cells = shapely.voronoi_polygons(
        MultiPoint(list(centers)), extend_to=city_poly_xy, ordered=True
    )
    cells = list(shapely.get_parts(cells))
    poly_union = shapely.union_all(df.loc[df.geom_source == "polygon", "geom_xy"].values)
    out_geoms = []
    for i, r in df.iterrows():
        if r["geom_source"] == "polygon":
            out_geoms.append(shapely.make_valid(r["geom_xy"]))
        else:
            cell = cells[i].intersection(city_poly_xy).difference(poly_union)
            cell = cell.intersection(centers[i].buffer(3000))
            out_geoms.append(cell)
    df["geom_xy"] = out_geoms
    df = df[shapely.area(df["geom_xy"].values) > 50_000].reset_index(drop=True)  # drop tiny squares
    df["geom_source"] = df["geom_source"].map({"polygon": "polygon", "point": "voronoi"})
    df["core_xy"] = df["geom_xy"]
    df["geom_xy"] = _territories(list(df["geom_xy"].values), city_poly_xy)
    return df


def _territories(
    cores: list[BaseGeometry], city_xy: BaseGeometry, reach: float = 1500.0, cell: float = 100.0
) -> list[BaseGeometry]:
    """Grow each district outline into the uncovered land nearest to it (up to ``reach`` m).

    Overture's neighbourhood outlines cover only part of the city; people living just outside
    an outline still name the nearest district. A 100 m raster assigns every cell to its nearest
    outline, and the cells of each district are merged back into one polygon.
    """
    x0, y0, x1, y1 = shapely.bounds(city_xy)
    xs = np.arange(x0 + cell / 2, x1, cell)
    ys = np.arange(y0 + cell / 2, y1, cell)
    X, Y = (a.ravel() for a in np.meshgrid(xs, ys))
    tree = STRtree(cores)
    pts = shapely.points(X, Y)
    owner = np.full(len(X), -1)
    pi, di = tree.query_nearest(pts, max_distance=reach)
    owner[pi] = di
    out = []
    h = cell / 2
    for k, core in enumerate(cores):
        sel = owner == k
        boxes = shapely.box(X[sel] - h, Y[sel] - h, X[sel] + h, Y[sel] + h)
        grown = shapely.union_all(np.concatenate([boxes, [core]])) if sel.any() else core
        out.append(shapely.make_valid(grown.simplify(cell / 4)))
    return out


def _assign_district(
    xs: np.ndarray, ys: np.ndarray, districts_xy: list[BaseGeometry]
) -> np.ndarray:
    tree = STRtree(districts_xy)
    pts = shapely.points(xs, ys)
    pairs = tree.query(pts, predicate="within")
    out = np.full(len(xs), -1, dtype=int)
    out[pairs[0]] = pairs[1]
    missing = np.where(out < 0)[0]
    if len(missing):
        nearest = tree.query_nearest(pts[missing], max_distance=1500)
        out[missing[nearest[0]]] = nearest[1]
    return out


def build_places(city: str, proj: Projector, districts_xy: list[BaseGeometry]) -> pd.DataFrame:
    df = pq.read_table(raw_dir(city) / "places.parquet").to_pandas()
    df = df[df["operating_status"].fillna("open") != "permanently_closed"]
    df = df[df["confidence"] >= 0.2]
    rows: list[dict[str, Any]] = []
    for r in df.itertuples(index=False):
        primary, common = _names(r.names)
        if not primary:
            continue
        ar, en = split_scripts(primary)
        ar = common.get("ar") or ar
        en = common.get("en") or en
        brand_name = None
        if r.brand is not None and r.brand.get("names") is not None:
            brand_name = r.brand["names"].get("primary")
        bkey = brand_of(brand_name, ar, en)
        if bkey:
            bar, ben = _canonical_brand_names(bkey)
            ar, en = ar or bar, en or ben
        cat_src = r.basic_category
        if (cat_src not in CATEGORIES) and r.taxonomy is not None:
            hierarchy = r.taxonomy.get("hierarchy")
            for c in reversed([] if hierarchy is None else list(hierarchy)):
                if c in CATEGORIES:
                    cat_src = c
                    break
        cat, head_ar, head_en, weight = CATEGORIES.get(cat_src or "", ("other", "", "", 0.15))
        geom = shapely.from_wkb(r.geometry)
        rows.append(
            {
                "place_id": r.id,
                "name_ar": ar,
                "name_en": en,
                "brand": bkey,
                "category": cat,
                "overture_category": r.basic_category,
                "head_ar": head_ar,
                "head_en": head_en,
                "lon": geom.x,
                "lat": geom.y,
                "confidence": float(r.confidence),
                "salience": float(
                    min(1.0, (0.4 + 0.6 * r.confidence) * weight * (1.4 if bkey else 1.0))
                ),
            }
        )
    out = pd.DataFrame(rows)
    out = out[out["name_ar"].notna() | out["name_en"].notna()].reset_index(drop=True)
    x, y = proj.to_xy(out["lon"], out["lat"])
    out["district_id"] = _assign_district(x, y, districts_xy)
    out["aliases"] = [_place_aliases(r) for r in out.itertuples(index=False)]
    return out


def _str(v: Any) -> str | None:
    return v if isinstance(v, str) and v else None


def _place_aliases(r: Any) -> list[str]:
    name_ar, name_en, brand = _str(r.name_ar), _str(r.name_en), _str(r.brand)
    head_ar, head_en = _str(r.head_ar), _str(r.head_en)
    names: set[str] = {n for n in (name_ar, name_en) if n}
    if brand:
        names.update(BRANDS[brand])
    if head_ar and name_ar and not match_key(name_ar).startswith(match_key(head_ar)):
        names.add(f"{head_ar} {name_ar}")
    if r.category == "mosque" and name_ar:
        base = re.sub(r"^(?:مسجد|جامع)\s*", "", name_ar)
        if base:
            names.update({f"مسجد {base}", f"جامع {base}"})
    if head_en and name_en and head_en not in name_en.lower():
        names.add(f"{name_en} {head_en}")
    clean = {" ".join(n.split()) for n in names}
    return sorted(n for n in clean if n and match_key(n) not in _GENERIC_KEYS)


_GENERIC_KEYS = {match_key(w) for w in GENERIC_WORDS}


def build_streets(city: str, proj: Projector, districts_xy: list[BaseGeometry]) -> pd.DataFrame:
    df = pq.read_table(raw_dir(city) / "segments.parquet").to_pandas()
    df = df[(df["subtype"] == "road") & df["class"].isin(_DRIVABLE)].rename(
        columns={"class": "cls"}
    )
    rows = []
    for r in df.itertuples(index=False):
        primary, common = _names(r.names)
        if not primary:
            continue
        ar = primary if is_arabic(primary) else common.get("ar")
        en = common.get("en") or (primary if not is_arabic(primary) else None)
        if not ar:
            continue
        kind = "طريق" if ar.startswith("طريق") or r.cls in _MAJOR_CLASSES else "شارع"
        ar = _STREET_PREFIX_AR.sub("", ar.strip()).strip()
        en = _STREET_SUFFIX_EN.sub("", en.strip()).strip() if en else None
        if not ar:
            continue
        rows.append({"name_ar": ar, "name_en": en, "kind": kind, "cls": r.cls, "wkb": r.geometry})
    seg = pd.DataFrame(rows)
    geoms = proj.geom_to_xy(shapely.from_wkb(seg["wkb"].values))
    mids = shapely.line_interpolate_point(geoms, 0.5, normalized=True)
    seg["district_id"] = _assign_district(shapely.get_x(mids), shapely.get_y(mids), districts_xy)
    seg["geom_xy"] = geoms
    seg["key"] = seg["name_ar"].map(match_key)
    seg["rank"] = seg["cls"].map(_ROAD_CLASS_RANK).fillna(0)
    out = []
    for (key, did), g in seg.groupby(["key", "district_id"], sort=False):
        merged = shapely.line_merge(shapely.union_all(g["geom_xy"].values))
        best = g.sort_values("rank", ascending=False).iloc[0]
        en_mode = g["name_en"].dropna()
        out.append(
            {
                "name_ar": g["name_ar"].mode().iloc[0],
                "name_en": en_mode.mode().iloc[0] if len(en_mode) else None,
                "key": key,
                "kind": best["kind"],
                "road_class": best["cls"],
                "district_id": int(did),
                "length_m": float(shapely.length(merged)),
                "geometry": shapely.to_wkb(proj.geom_to_lonlat(merged)),
            }
        )
    streets = pd.DataFrame(out)
    streets["is_numbered"] = streets["name_ar"].str.contains(r"^(?:رقم|ممر)?\s*\d+$", regex=True)
    streets = streets[streets["length_m"] > 20].reset_index(drop=True)
    streets.insert(0, "street_id", np.arange(len(streets)))
    return streets


def build_buildings(
    city: str,
    proj: Projector,
    districts_xy: list[BaseGeometry],
    max_points: int = 200_000,
    seed: int = 0,
) -> pd.DataFrame:
    path = raw_dir(city) / "buildings.parquet"
    t = pq.read_table(path, columns=["bbox"]).to_pandas()
    b = pd.json_normalize(t["bbox"])
    lon = ((b["xmin"] + b["xmax"]) / 2).to_numpy()
    lat = ((b["ymin"] + b["ymax"]) / 2).to_numpy()
    rng = np.random.default_rng(seed)
    if len(lon) > max_points:
        idx = rng.choice(len(lon), max_points, replace=False)
        lon, lat = lon[idx], lat[idx]
    x, y = proj.to_xy(lon, lat)
    did = _assign_district(x, y, districts_xy)
    keep = did >= 0
    return pd.DataFrame({"lon": lon[keep], "lat": lat[keep], "district_id": did[keep]})


def build(city: str, districts_source: str = "overture") -> Path:
    proj = Projector(CITIES[city]["utm_epsg"])
    out = processed_dir(city)
    if districts_source == "official" and out.resolve().is_relative_to(
        (ROOT / "data" / "processed").resolve()
    ):
        # The committed gazetteer is ODbL; GPL-2.0 boundaries must stay in a separate local build.
        raise SystemExit("official districts: build into another UNWAN_DATA (make official)")
    out.mkdir(parents=True, exist_ok=True)
    districts = build_districts(city, proj, districts_source)
    districts_xy = list(proj.geom_to_xy(shapely.from_wkb(districts["geometry"].values)))
    log.info("districts: %d", len(districts))
    places = build_places(city, proj, districts_xy)
    log.info("places: %d", len(places))
    streets = build_streets(city, proj, districts_xy)
    log.info("streets: %d", len(streets))
    buildings = build_buildings(city, proj, districts_xy)
    log.info("building points: %d", len(buildings))
    districts.to_parquet(out / "districts.parquet", index=False)
    places.to_parquet(out / "places.parquet", index=False)
    streets.to_parquet(out / "streets.parquet", index=False)
    buildings.to_parquet(out / "buildings.parquet", index=False)
    Lexicons.from_tables(districts, streets, places).save(out / "lexicons.json")
    meta = {
        "city": city,
        "source": json.loads((raw_dir(city) / "SOURCE.json").read_text(encoding="utf-8"))
        if (raw_dir(city) / "SOURCE.json").exists()
        else None,
        "counts": {
            "districts": len(districts),
            "places": len(places),
            "streets": len(streets),
            "building_points": len(buildings),
        },
        "districts_source": districts_source,
        "district_geometry_sources": districts["geom_source"].value_counts().to_dict(),
        "place_categories": places["category"].value_counts().to_dict(),
    }
    (out / "gazetteer.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out


# --------------------------------------------------------------------------------------
# load
# --------------------------------------------------------------------------------------


@dataclass
class Gazetteer:
    """In-memory gazetteer with metric geometries and spatial indexes."""

    city: str
    districts: pd.DataFrame
    places: pd.DataFrame
    streets: pd.DataFrame
    buildings: pd.DataFrame
    proj: Projector
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def load(cls, city: str = "riyadh", directory: Path | None = None) -> Gazetteer:
        d = directory or processed_dir(city)
        proj = Projector(CITIES[city]["utm_epsg"])
        districts = pd.read_parquet(d / "districts.parquet")
        if (
            d / "districts_osm.parquet"
        ).exists():  # districts Overture lacks (unwan.geo.osm_districts)
            districts = pd.concat(
                [districts, pd.read_parquet(d / "districts_osm.parquet")], ignore_index=True
            )
        places = pd.read_parquet(d / "places.parquet")
        if (d / "exits.parquet").exists():  # numbered motorway exits (unwan.geo.exits), appended
            places = pd.concat([places, pd.read_parquet(d / "exits.parquet")], ignore_index=True)
        streets = pd.read_parquet(d / "streets.parquet")
        buildings = pd.read_parquet(d / "buildings.parquet")
        districts["geom_xy"] = proj.geom_to_xy(shapely.from_wkb(districts["geometry"].values))
        streets["geom_xy"] = proj.geom_to_xy(shapely.from_wkb(streets["geometry"].values))
        places["x"], places["y"] = proj.to_xy(places["lon"], places["lat"])
        buildings["x"], buildings["y"] = proj.to_xy(buildings["lon"], buildings["lat"])
        dx, dy = proj.to_xy(districts["lon"], districts["lat"])
        districts["x"], districts["y"] = dx, dy
        places["aliases"] = places["aliases"].map(list)
        return cls(city, districts, places, streets, buildings, proj)

    @cached_property
    def base_district_ids(self) -> np.ndarray:
        """The Overture districts (rows 0..n-1). Districts appended from OpenStreetMap are
        matched by name only: they stay out of the district tree, so the district of a place or
        building, and the synthetic data, are exactly as they were."""
        return np.flatnonzero(~self.districts["geom_source"].isin(OSM_DISTRICT_SOURCES).to_numpy())

    @cached_property
    def district_tree(self) -> STRtree:
        return STRtree(list(self.districts["geom_xy"].values[self.base_district_ids]))

    @cached_property
    def street_tree(self) -> STRtree:
        return STRtree(list(self.streets["geom_xy"].values))

    @cached_property
    def _tree_rows(self) -> np.ndarray:
        """Places in the spatial index. Exits (unwan.geo.exits) are found by name only: leaving
        them out keeps nearby-landmark search, and so `make synth`, exactly as it was."""
        return np.flatnonzero(self.places["category"].to_numpy() != "exit")

    @cached_property
    def place_tree(self) -> STRtree:
        rows = self._tree_rows
        return STRtree(shapely.points(self.places["x"].values[rows], self.places["y"].values[rows]))

    def places_in(self, geom: BaseGeometry) -> np.ndarray:
        """Rows of the places whose points intersect ``geom`` (exits excluded)."""
        return self._tree_rows[self.place_tree.query(geom)]

    def district_at(self, x: float, y: float) -> int:
        hits = self.district_tree.query(Point(x, y), predicate="within")
        if len(hits):
            return int(hits[0])
        nearest = self.district_tree.query_nearest(Point(x, y), max_distance=1500)
        return int(nearest[0]) if len(nearest) else -1

    def places_near(self, x: float, y: float, radius: float) -> np.ndarray:
        hits = self.place_tree.query(Point(x, y).buffer(radius), predicate="contains_properly")
        return self._tree_rows[hits]

    def streets_near(self, x: float, y: float, radius: float) -> np.ndarray:
        return self.street_tree.query(Point(x, y), predicate="dwithin", distance=radius)


def main() -> None:
    p = argparse.ArgumentParser(description="Build the processed gazetteer for a city.")
    p.add_argument("--city", default="riyadh", choices=sorted(CITIES))
    p.add_argument(
        "--districts",
        default="overture",
        choices=["overture", "official"],
        help="official: local GPL-2.0 boundaries from unwan.geo.official (not redistributed)",
    )
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out = build(args.city, args.districts)
    print((out / "gazetteer.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
