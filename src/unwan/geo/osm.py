"""Overpass API downloads (OpenStreetMap data, ODbL), shared by the OSM layers."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

# The main instance resets busy connections; the mirrors serve the same data.
OVERPASS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)


def overpass(query: str, out: Path, rounds: int = 3) -> Path:
    """Run ``query`` on the first instance that answers and save the JSON to ``out``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    wait = 10.0
    for k in range(rounds):
        for url in OVERPASS:
            try:
                r = httpx.post(
                    url, data={"data": query}, timeout=240, headers={"User-Agent": "unwan"}
                )
            except httpx.HTTPError as e:
                log.warning("Overpass %s: %s", url, e)
                continue
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                out.write_text(r.text, encoding="utf-8")
                return out
            log.warning("Overpass %s busy (HTTP %s)", url, r.status_code)
        log.warning("no Overpass instance answered, round %d; retry in %.0f s", k + 1, wait)
        time.sleep(wait)
        wait *= 2
    raise SystemExit("Overpass did not answer; try again later or use --offline")
