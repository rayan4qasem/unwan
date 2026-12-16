"""Location baselines the fusion resolver has to beat (same candidate search, simpler use of it)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from unwan.resolve.fusion import Resolver
from unwan.schema import ParsedAddress


@dataclass
class Point:
    x: float
    y: float


def district_centroid(r: Resolver, parsed: ParsedAddress) -> Point:
    """(a) Centre of the best-matching district; city centre if none."""
    ev = r.gather(parsed)
    for e in ev:
        if e.kind == "district" and e.candidates:
            d = r.g.districts.loc[e.candidates[0][0]]
            return Point(float(d["x"]), float(d["y"]))
    x0, y0, x1, y1 = r.city_xy
    return Point((x0 + x1) / 2, (y0 + y1) / 2)


def best_landmark(r: Resolver, parsed: ParsedAddress) -> Point:
    """(b) Location of the single best landmark match (nearest to the district if one is given),
    then the best street's midpoint, then the district centre."""
    ev = r.gather(parsed)
    dc = district_centroid(r, parsed)
    has_district = any(e.kind == "district" and e.candidates for e in ev)
    for e in ev:
        if e.kind == "landmark" and e.candidates:
            idx = [c[0] for c in e.candidates]
            w = np.array([c[1] for c in e.candidates])
            if has_district:
                d = np.hypot(r.px[idx] - dc.x, r.py[idx] - dc.y)
                w = w * np.exp(-d / 1500.0)
            k = idx[int(np.argmax(w))]
            return Point(float(r.px[k]), float(r.py[k]))
    for e in ev:
        if e.kind == "street" and e.candidates:
            geom = r.g.streets.at[e.candidates[0][0], "geom_xy"]
            p = geom.interpolate(0.5, normalized=True)
            return Point(p.x, p.y)
    return dc
