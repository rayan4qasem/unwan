"""Geometry of spatial expressions ("behind X", "opposite X", "after X on street Y").

The same definitions are used to *generate* synthetic addresses and to *resolve* them, so
they live in one place. All coordinates are metres in the city's UTM projection.

Definitions (deliberately simple and documented, see docs/design.md):

* ``next_to``  - within 60 m of the landmark.
* ``near``     - within 350 m.
* ``behind``   - 30-220 m away, on the side of the landmark facing away from its frontage
  street (the street nearest to the landmark).
* ``opposite`` - within 160 m and on the other side of the landmark's frontage street.
* ``after`` / ``before`` - on the frontage street, 50-450 m along it from the landmark.
* ``corner``   - within 70 m of the landmark and near an intersection of two streets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points

if TYPE_CHECKING:
    from unwan.geo.gazetteer import Gazetteer

FRONTAGE_RADIUS = 90.0
LIMITS = {
    "next_to": (0.0, 60.0),
    "near": (0.0, 350.0),
    "behind": (30.0, 220.0),
    "opposite": (25.0, 160.0),
    "after": (50.0, 450.0),
    "before": (50.0, 450.0),
    "corner": (0.0, 70.0),
}


@dataclass(frozen=True)
class Frontage:
    street_idx: int
    fx: float  # nearest point on the street to the landmark
    fy: float
    nx: float  # unit normal pointing from the street towards the landmark
    ny: float


def frontage(g: Gazetteer, place_idx: int) -> Frontage | None:
    """The street a landmark faces: the nearest named street within 90 m (cached)."""
    cache = g._cache.setdefault("frontage", {})
    if place_idx not in cache:
        cache[place_idx] = _frontage(g, place_idx)
    return cache[place_idx]


def _frontage(g: Gazetteer, place_idx: int) -> Frontage | None:
    lx, ly = float(g.places.at[place_idx, "x"]), float(g.places.at[place_idx, "y"])
    cand = g.streets_near(lx, ly, FRONTAGE_RADIUS)
    if len(cand) == 0:
        return None
    geoms = g.streets["geom_xy"].values[cand]
    p = Point(lx, ly)
    d = shapely.distance(geoms, p)
    k = int(np.argmin(d))
    sidx = int(cand[k])
    near = nearest_points(geoms[k], p)[0]
    vx, vy = lx - near.x, ly - near.y
    norm = float(np.hypot(vx, vy))
    if norm < 1.0:
        return None
    return Frontage(sidx, near.x, near.y, vx / norm, vy / norm)


def valid_relations(g: Gazetteer, px: float, py: float, place_idx: int) -> dict[str, int | None]:
    """All relations under which point ``(px, py)`` could be described from the landmark.

    Returns ``{relation: street_idx or None}``; the street is the landmark's frontage street,
    used by ``after``/``before``/``opposite`` ("after X on Y").
    """
    lx, ly = float(g.places.at[place_idx, "x"]), float(g.places.at[place_idx, "y"])
    dx, dy = px - lx, py - ly
    d = float(np.hypot(dx, dy))
    out: dict[str, int | None] = {}
    if d <= LIMITS["next_to"][1]:
        out["next_to"] = None
    if d <= LIMITS["near"][1]:
        out["near"] = None
    f = frontage(g, place_idx)
    if f is None or d < 1:
        return out
    side = (dx * f.nx + dy * f.ny) / d  # cos of angle between (P-L) and the outward normal
    street_geom = g.streets["geom_xy"].values[f.street_idx]
    if LIMITS["behind"][0] <= d <= LIMITS["behind"][1] and side > 0.5:
        out["behind"] = None
    if LIMITS["opposite"][0] <= d <= LIMITS["opposite"][1] and LineString(
        [(lx, ly), (px, py)]
    ).intersects(street_geom):
        out["opposite"] = f.street_idx
    if street_geom.distance(Point(px, py)) <= 45 and LIMITS["after"][0] <= d <= LIMITS["after"][1]:
        out["after"] = f.street_idx
        out["before"] = f.street_idx
    if d <= LIMITS["corner"][1] and _near_intersection(g, lx, ly, f.street_idx):
        out["corner"] = f.street_idx
    return out


def _near_intersection(g: Gazetteer, x: float, y: float, street_idx: int) -> bool:
    cand = g.streets_near(x, y, 45.0)
    names = {g.streets.at[int(c), "key"] for c in cand}
    return len(names) >= 2
