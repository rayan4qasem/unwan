"""Project-wide paths and city settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TypedDict


class CitySpec(TypedDict):
    name_ar: str
    name_en: str
    bbox: tuple[float, float, float, float]  # xmin, ymin, xmax, ymax (lon/lat)
    utm_epsg: int
    official_city_id: int  # city_id in the optional official district data (geo.official)


CITIES: dict[str, CitySpec] = {
    "riyadh": {
        "name_ar": "الرياض",
        "name_en": "Riyadh",
        "bbox": (46.50, 24.55, 46.95, 24.98),
        "utm_epsg": 32638,  # UTM zone 38N, metres
        "official_city_id": 3,
    },
}

ROOT = Path(os.environ.get("UNWAN_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("UNWAN_DATA", ROOT / "data"))
MODELS = Path(os.environ.get("UNWAN_MODELS", ROOT / "models"))
REPORTS = Path(os.environ.get("UNWAN_REPORTS", ROOT / "reports"))


def raw_dir(city: str) -> Path:
    return DATA / "raw" / city


def processed_dir(city: str) -> Path:
    return DATA / "processed" / city


def gold_dir() -> Path:
    return DATA / "gold"
