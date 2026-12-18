"""Optional district boundaries from the Saudi National Address portal (opt-in, not committed).

The Overture neighbourhood layer covers only part of Riyadh, so by default the gazetteer grows its
outlines into territories (``gazetteer._territories``). The community dataset
``homaily/Saudi-Arabia-Regions-Cities-and-Districts`` has a boundary for every official district,
collected from maps.address.gov.sa. It is **GPL-2.0**, so it is never committed or redistributed
here: ``python -m unwan.geo.official`` downloads the city's districts into ``data/raw/<city>/``
and ``python -m unwan.geo.gazetteer --districts official`` builds a local gazetteer from them.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import httpx
import pandas as pd
import shapely

from unwan.config import CITIES, raw_dir

log = logging.getLogger(__name__)

REPO = "homaily/Saudi-Arabia-Regions-Cities-and-Districts"
COMMIT = "7e322945fa9f6d696a54ba3e9038e0e750e9692d"  # pinned: the data must not move under us
URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/json/districts.json"
LICENSE = "GPL-2.0 (data from maps.address.gov.sa)"


def path(city: str) -> Path:
    return raw_dir(city) / "official_districts.json"


def fetch(city: str) -> Path:
    """Download all districts (~60 MB), keep the city's, write them to :func:`path`."""
    city_id = CITIES[city]["official_city_id"]
    log.info("downloading %s", URL)
    r = httpx.get(URL, timeout=300, follow_redirects=True)
    r.raise_for_status()
    rows = [d for d in r.json() if d["city_id"] == city_id]
    out = path(city)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"url": URL, "license": LICENSE, "city_id": city_id}
    out.write_text(
        json.dumps({"source": meta, "districts": rows}, ensure_ascii=False), encoding="utf-8"
    )
    log.info("wrote %s (%d districts)", out, len(rows))
    return out


def load(city: str) -> pd.DataFrame:
    """``name_ar``, ``name_en`` and the lon/lat polygon of every official district."""
    if not path(city).exists():
        raise FileNotFoundError(f"{path(city)} missing: run python -m unwan.geo.official")
    rows = json.loads(path(city).read_text(encoding="utf-8"))["districts"]
    out = []
    for d in rows:
        geom = shapely.make_valid(
            _polygon([[(lon, lat) for lat, lon in r] for r in d["boundaries"]])
        )
        out.append({"name_ar": d["name_ar"], "name_en": d["name_en"], "geom": geom})
    return pd.DataFrame(out)


def _polygon(rings: list[list[tuple[float, float]]]) -> shapely.Geometry:
    """Rings without roles: one inside a larger ring is a hole (an enclave), else a part."""
    shells: list[tuple[shapely.Polygon, list[list[tuple[float, float]]]]] = []
    for ring in sorted(rings, key=lambda r: -shapely.Polygon(r).area):
        outer = next((s for s in shells if s[0].contains(shapely.Polygon(ring))), None)
        if outer is None:
            shells.append((shapely.Polygon(ring), []))
        else:
            outer[1].append(ring)
    return shapely.MultiPolygon([shapely.Polygon(s.exterior.coords, holes) for s, holes in shells])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--city", default="riyadh", choices=sorted(CITIES))
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fetch(args.city)


if __name__ == "__main__":
    main()
