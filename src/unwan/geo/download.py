"""Download the raw Overture layers needed for one city into ``data/raw/<city>/``."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import httpx
import pyarrow.parquet as pq

from unwan.config import CITIES, raw_dir
from unwan.geo.overture import BBox, latest_release, read_bbox

log = logging.getLogger(__name__)

LAYERS: dict[str, tuple[str, str, list[str]]] = {
    "places": (
        "places",
        "place",
        [
            "id",
            "geometry",
            "bbox",
            "confidence",
            "names",
            "basic_category",
            "taxonomy",
            "brand",
            "operating_status",
        ],
    ),
    "division_areas": (
        "divisions",
        "division_area",
        ["id", "geometry", "bbox", "subtype", "class", "names", "division_id", "admin_level"],
    ),
    "divisions": (
        "divisions",
        "division",
        [
            "id",
            "geometry",
            "bbox",
            "subtype",
            "class",
            "names",
            "parent_division_id",
            "admin_level",
        ],
    ),
    "segments": (
        "transportation",
        "segment",
        ["id", "geometry", "bbox", "subtype", "class", "names", "connectors"],
    ),
    # Building footprints are large; we only keep their bounding boxes, which is enough
    # to sample realistic delivery points (building centers).
    "buildings": ("buildings", "building", ["id", "bbox", "subtype", "class"]),
}


def download(city: str, layers: list[str] | None = None, force: bool = False) -> Path:
    spec = CITIES[city]
    bbox = BBox(*spec["bbox"])
    out = raw_dir(city)
    out.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=180.0, follow_redirects=True) as client:
        release = latest_release(client)
        for name in layers or list(LAYERS):
            path = out / f"{name}.parquet"
            if path.exists() and not force:
                log.info("%s exists, skipping", path)
                continue
            theme, type_, cols = LAYERS[name]
            table = read_bbox(theme, type_, bbox, columns=cols, release=release, client=client)
            pq.write_table(table, path, compression="zstd")
            log.info("wrote %s (%d rows)", path, table.num_rows)
    (out / "SOURCE.json").write_text(
        json.dumps(
            {"source": "Overture Maps Foundation", "release": release, "bbox": spec["bbox"]},
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--city", default="riyadh", choices=sorted(CITIES))
    p.add_argument("--layers", nargs="*", choices=sorted(LAYERS))
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    download(args.city, args.layers, args.force)


if __name__ == "__main__":
    main()
