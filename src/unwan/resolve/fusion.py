"""Spatial evidence fusion: every clue becomes a likelihood surface; multiply, normalise, read off.

    log p(cell | address) = log prior(cell) + sum_clue log( floor + sum_cand w_cand * L_clue(cell | cand) )

* prior: density of building points (people live in buildings);
* district: 1 inside the polygon, decaying outside;
* street: Gaussian in the distance to the street line;
* landmark + relation: relation-specific shapes around each candidate place, using the same
  geometry as the generator (``unwan.geo.relations``);
* pin: Gaussian around the shared location, mixed with a flat term because pins are often off.

Each clue is a *mixture* over its candidate matches (e.g. 30 branches of the same chain), and the
``floor`` keeps one wrong match from vetoing the answer. The posterior is evaluated on a coarse
grid over the region of interest, then on a fine grid around the best modes. Each candidate is
evaluated only in a window around it (``REACH``): beyond that its term is below 1e-8 of the floor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import shapely
from scipy.spatial import cKDTree

from unwan.config import CITIES
from unwan.geo.gazetteer import Gazetteer
from unwan.geo.relations import frontage
from unwan.resolve.match import Matcher
from unwan.schema import ParsedAddress

FLOOR = {"district": 0.03, "street": 0.02, "landmark": 0.03}
# How far (m) a candidate's likelihood is evaluated beyond its geometry: exp(-5000/250),
# exp(-0.5 * (400/40)**2) and the landmark shapes at 2 km are all < 1e-8 of the floor.
REACH = {"district": 5000.0, "street": 400.0, "landmark": 2000.0}


class Grid:
    """A regular grid of cell centres; ``X``/``Y`` are flattened row by row."""

    def __init__(self, box: tuple[float, float, float, float], cell: float) -> None:
        x0, y0, x1, y1 = box
        self.xs = np.arange(x0 + cell / 2, x1, cell)
        self.ys = np.arange(y0 + cell / 2, y1, cell)
        self.shape = (len(self.ys), len(self.xs))
        X, Y = np.meshgrid(self.xs, self.ys)
        self.X, self.Y = X.ravel(), Y.ravel()

    def window(
        self, bounds: tuple[float, float, float, float], pad: float
    ) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray]:
        """Rows/columns within ``pad`` of ``bounds``, and their cell centres (2-D)."""
        r = slice(*np.searchsorted(self.ys, [bounds[1] - pad, bounds[3] + pad], side="right"))
        c = slice(*np.searchsorted(self.xs, [bounds[0] - pad, bounds[2] + pad], side="right"))
        X, Y = np.meshgrid(self.xs[c], self.ys[r])
        return (r, c), X, Y


@dataclass
class Evidence:
    kind: str  # district | street | landmark | pin
    mention: str
    relation: str | None = None
    candidates: list[tuple[int, float, str]] = field(default_factory=list)  # (index, weight, name)

    @property
    def matched(self) -> bool:
        return bool(self.candidates) or self.kind == "pin"


@dataclass
class Mode:
    x: float
    y: float
    lon: float
    lat: float
    mass: float


@dataclass
class Resolution:
    lon: float
    lat: float
    x: float
    y: float
    radius_m: float
    raw_confidence: float
    top_mass: float
    modes: list[Mode]
    evidence: list[Evidence]
    entropy: float
    confidence: float | None = None  # calibrated, filled in by confidence.Calibrator
    grid: dict[str, Any] | None = None  # posterior on the fine grid (for clarification / heatmap)

    def features(self) -> np.ndarray:
        matched = [e for e in self.evidence if e.matched]
        best = [e.candidates[0][1] for e in matched if e.candidates]
        return np.array(
            [
                self.raw_confidence,
                self.top_mass,
                np.log1p(self.radius_m),
                self.entropy,
                len(matched),
                sum(e.kind == "landmark" for e in matched),
                sum(e.kind == "street" for e in matched),
                float(any(e.kind == "district" for e in matched)),
                float(np.mean(best)) if best else 0.0,
                len(self.modes),
                self.modes[1].mass if len(self.modes) > 1 else 0.0,
            ],
            dtype=float,
        )


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _weights(scores: list[float], temperature: float = 4.0) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    w = np.exp((s - s.max()) / temperature)
    return w / w.sum()


class Resolver:
    def __init__(
        self, g: Gazetteer, matcher: Matcher | None = None, fine_cell: float = 15.0
    ) -> None:
        self.g = g
        self.matcher = matcher or Matcher(g)
        self.fine_cell = fine_cell
        self.diffuse_to_mean = True  # report the posterior mean when the peak is arbitrary
        self.mean_ratio = 0.8
        self.px = g.places["x"].to_numpy()
        self.py = g.places["y"].to_numpy()
        self.salience = g.places["salience"].to_numpy()

    @cached_property
    def _building_tree(self) -> cKDTree:
        return cKDTree(np.column_stack([self.g.buildings["x"], self.g.buildings["y"]]))

    @cached_property
    def _district_geoms(self) -> dict[int, Any]:
        """District polygons, prepared (fast point-in-polygon tests)."""
        out = {}
        for i, geom in self.g.districts["geom_xy"].items():
            geom = shapely.from_wkb(shapely.to_wkb(geom))  # a copy: preparing mutates
            shapely.prepare(geom)
            out[int(i)] = geom
        return out

    @cached_property
    def city_xy(self) -> tuple[float, float, float, float]:
        xmin, ymin, xmax, ymax = CITIES[self.g.city]["bbox"]
        (x0, x1), (y0, y1) = self.g.proj.to_xy([xmin, xmax], [ymin, ymax])
        return float(x0), float(y0), float(x1), float(y1)

    # -- evidence -------------------------------------------------------------------------

    def _split_run_together(self, parsed: ParsedAddress) -> ParsedAddress:
        """No district was tagged: look for one glued to the front of a street mention."""
        for i, s in enumerate(parsed.streets):
            split = self.matcher.split_district(s)
            if split is not None:
                district, street = split
                streets = list(parsed.streets)
                if street:
                    streets[i] = street
                else:
                    del streets[i]
                return parsed.model_copy(update={"district": district, "streets": streets})
        return parsed

    def gather(
        self, parsed: ParsedAddress, pin: tuple[float, float] | None = None
    ) -> list[Evidence]:
        ev: list[Evidence] = []
        dist_ids: list[int] = []
        if not parsed.district:
            parsed = self._split_run_together(parsed)
        if parsed.district:
            ms = self.matcher.districts(parsed.district)
            e = Evidence("district", parsed.district)
            if ms:
                w = _weights([m.score for m in ms], 3.0)
                e.candidates = [
                    (m.index, float(wi), m.name) for m, wi in zip(ms, w, strict=True) if wi > 0.05
                ]
                dist_ids = [c[0] for c in e.candidates]
            ev.append(e)
        for s in parsed.streets:
            ms = self.matcher.streets(s, dist_ids)
            e = Evidence("street", s)
            if ms:
                w = _weights([m.score for m in ms], 4.0)
                e.candidates = [
                    (m.index, float(wi), m.name) for m, wi in zip(ms, w, strict=True) if wi > 0.02
                ][:10]
            ev.append(e)
        near = None
        if dist_ids:
            d = self.g.districts.loc[dist_ids[0]]
            near = (float(d["x"]), float(d["y"]), 2500.0 + 1000 * float(np.sqrt(d["area_km2"])))
        for c in parsed.clues:
            ms = self.matcher.places(c.landmark, near_xy=near)
            e = Evidence("landmark", c.landmark, relation=c.relation or "near")
            if ms:
                w = _weights([m.score for m in ms], 4.0) * (
                    0.5 + self.salience[[m.index for m in ms]]
                )
                w = w / w.sum()
                order = np.argsort(-w)
                e.candidates = [
                    (ms[k].index, float(w[k]), ms[k].name) for k in order if w[k] > 0.005
                ][:40]
            ev.append(e)
        if pin is not None:
            x, y = self.g.proj.to_xy([pin[0]], [pin[1]])
            ev.append(
                Evidence("pin", "pin", candidates=[(-1, 1.0, f"{float(x[0])},{float(y[0])}")])
            )
        return ev

    # -- likelihood terms ----------------------------------------------------------------

    def _prior(self, grid: Grid, radius: float) -> np.ndarray:
        # Weak prior: it only has to rule out empty land, not prefer dense blocks. Counts are
        # capped at 3, so the 3 nearest buildings within the radius are enough.
        d, _ = self._building_tree.query(
            np.column_stack([grid.X, grid.Y]), k=3, distance_upper_bound=radius, workers=-1
        )
        counts = np.isfinite(d).sum(axis=1)
        return (0.5 * np.log(0.25 + counts)).reshape(grid.shape)

    def _term(self, e: Evidence, grid: Grid) -> np.ndarray:
        if e.kind == "pin":
            x, y = map(float, e.candidates[0][2].split(","))
            d = np.hypot(grid.X - x, grid.Y - y).reshape(grid.shape)
            return np.log(0.15 + np.exp(-0.5 * (d / 70.0) ** 2))
        L = np.zeros(grid.shape)
        for idx, w, _ in e.candidates:
            if e.kind == "landmark":
                lx, ly = self.px[idx], self.py[idx]
                win, X, Y = grid.window((lx, ly, lx, ly), REACH["landmark"])
                L[win] += w * self._relation(idx, e.relation or "near", X, Y)
                continue
            if e.kind == "district":
                geom = self._district_geoms[idx]
            else:
                geom = self.g.streets.at[idx, "geom_xy"]
            win, X, Y = grid.window(shapely.bounds(geom), REACH[e.kind])
            if e.kind == "district":
                # 1 inside the polygon, decaying with the distance outside it
                d = np.zeros(X.shape)
                out = ~shapely.contains_xy(geom, X, Y)
                d[out] = shapely.distance(geom, shapely.points(X[out], Y[out]))
                L[win] += w * np.exp(-d / 250.0)
            else:
                d = shapely.distance(geom, shapely.points(X, Y))
                L[win] += w * np.exp(-0.5 * (d / 40.0) ** 2)
        return np.log(FLOOR[e.kind] + L)

    def _relation(self, pidx: int, rel: str, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        lx, ly = self.px[pidx], self.py[pidx]
        dx, dy = X - lx, Y - ly
        d = np.hypot(dx, dy)
        if rel == "next_to":
            return np.exp(-0.5 * (d / 45.0) ** 2)
        if rel == "corner":
            return np.exp(-0.5 * (d / 55.0) ** 2)
        near = np.exp(-0.5 * (d / 200.0) ** 2)
        if rel not in ("behind", "opposite", "after", "before"):
            return near
        f = frontage(self.g, pidx)
        if f is None:
            return near
        side = (dx * f.nx + dy * f.ny) / np.maximum(d, 1.0)
        if rel == "behind":
            return _sigmoid((side - 0.3) * 6) * np.exp(-0.5 * ((d - 115) / 80.0) ** 2)
        if rel == "opposite":
            return _sigmoid((-side - 0.1) * 6) * np.exp(-0.5 * ((d - 85) / 60.0) ** 2)
        street = self.g.streets.at[f.street_idx, "geom_xy"]
        ds = shapely.distance(street, shapely.points(X, Y))
        return np.exp(-0.5 * (ds / 35.0) ** 2) * np.exp(-0.5 * ((d - 240) / 140.0) ** 2)

    def log_posterior(self, ev: list[Evidence], grid: Grid, prior_r: float) -> np.ndarray:
        """Unnormalised log posterior over the grid cells, flattened like ``grid.X``."""
        lp = self._prior(grid, prior_r)
        for e in ev:
            if e.matched:
                lp = lp + self._term(e, grid)
        return lp.ravel()

    # -- region of interest ----------------------------------------------------------------

    def _roi(self, ev: list[Evidence]) -> tuple[float, float, float, float]:
        boxes = []
        for e in ev:
            for idx, w, name in e.candidates:
                if e.kind == "district" and w > 0.1:
                    boxes.append(shapely.bounds(self.g.districts.at[idx, "geom_xy"]))
                elif e.kind == "street" and w > 0.05:
                    boxes.append(shapely.bounds(self.g.streets.at[idx, "geom_xy"]))
                elif e.kind == "landmark" and w > 0.01:
                    x, y = self.px[idx], self.py[idx]
                    boxes.append((x, y, x, y))
                elif e.kind == "pin":
                    x, y = map(float, name.split(","))
                    boxes.append((x, y, x, y))
        if not boxes:
            return self.city_xy
        b = np.array(boxes)
        pad = 600.0
        x0, y0 = b[:, 0].min() - pad, b[:, 1].min() - pad
        x1, y1 = b[:, 2].max() + pad, b[:, 3].max() + pad
        cx0, cy0, cx1, cy1 = self.city_xy
        return max(x0, cx0 - 5000), max(y0, cy0 - 5000), min(x1, cx1 + 5000), min(y1, cy1 + 5000)

    # -- main -------------------------------------------------------------------------------

    def resolve(
        self, parsed: ParsedAddress, pin: tuple[float, float] | None = None, keep_grid: bool = False
    ) -> Resolution:
        ev = self.gather(parsed, pin)
        box = self._roi(ev)
        area = (box[2] - box[0]) * (box[3] - box[1])
        coarse = float(np.clip(np.sqrt(area / 40_000), 25.0, 250.0))  # at most ~40k cells
        grid = Grid(box, coarse)
        X, Y = grid.X, grid.Y
        lp = self.log_posterior(ev, grid, prior_r=max(60.0, coarse))
        p = np.exp(lp - lp.max())
        p /= p.sum()
        # Fine grid around the strongest coarse modes.
        modes = self._modes(X, Y, p, sep=max(400.0, 3 * coarse), k=3)
        keep = [m for m in modes if m[2] > 0.05] or modes[:1]
        mx = np.array([m[0] for m in keep])
        my = np.array([m[1] for m in keep])
        pad = max(600.0, 2.5 * coarse)
        fbox = (mx.min() - pad, my.min() - pad, mx.max() + pad, my.max() + pad)
        farea = (fbox[2] - fbox[0]) * (fbox[3] - fbox[1])
        fine = max(self.fine_cell, float(np.sqrt(farea / 60_000)))
        fgrid = Grid(fbox, fine)
        FX, FY = fgrid.X, fgrid.Y
        flp = self.log_posterior(ev, fgrid, prior_r=60.0)
        fp = np.exp(flp - flp.max())
        fp /= fp.sum()
        # How much of the coarse mass the fine window covers (for the top-mode share).
        inside = (fbox[0] <= X) & (fbox[2] >= X) & (fbox[1] <= Y) & (fbox[3] >= Y)
        covered = float(p[inside].sum())
        fmodes = self._modes(FX, FY, fp, sep=250.0, k=3)
        px_, py_ = self.peak(FX, FY, fp)
        radius = self.radius(FX, FY, fp, px_, py_, fine)
        # A diffuse posterior (e.g. only a district is known) has an arbitrary peak: report the
        # point with the smallest expected error instead, judged on the full coarse grid.
        gx, gy = float(np.average(X, weights=p)), float(np.average(Y, weights=p))
        e_mode = float((p * np.hypot(X - px_, Y - py_)).sum())
        e_mean = float((p * np.hypot(X - gx, Y - gy)).sum())
        only_area = not any(e.matched and e.kind in ("street", "landmark", "pin") for e in ev)
        if self.diffuse_to_mean and only_area and e_mean < self.mean_ratio * e_mode:
            px_, py_ = gx, gy
            radius = self.radius(X, Y, p, px_, py_, coarse)
        top_mass = float(fmodes[0][2] * covered)
        entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum() / np.log(len(p)))
        lon, lat = self.g.proj.to_lonlat([px_], [py_])
        out_modes = []
        for mx_, my_, mass in fmodes:
            mlon, mlat = self.g.proj.to_lonlat([mx_], [my_])
            out_modes.append(Mode(mx_, my_, float(mlon[0]), float(mlat[0]), float(mass * covered)))
        raw = top_mass * float(np.exp(-radius / 400.0)) if any(e.matched for e in ev) else 0.0
        res = Resolution(
            float(lon[0]),
            float(lat[0]),
            px_,
            py_,
            radius,
            raw,
            top_mass,
            out_modes,
            ev,
            entropy,
        )
        if keep_grid:
            res.grid = {"x": FX, "y": FY, "p": fp, "shape": fgrid.shape, "cell": fine, "box": fbox}
        return res

    @staticmethod
    def peak(X: np.ndarray, Y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
        """The posterior's best point: its mean within 120 m of the highest cell."""
        i = int(np.argmax(p))
        near = np.hypot(X - X[i], Y - Y[i]) < 120
        return float(np.average(X[near], weights=p[near])), float(
            np.average(Y[near], weights=p[near])
        )

    @staticmethod
    def radius(
        X: np.ndarray, Y: np.ndarray, p: np.ndarray, x: float, y: float, cell: float
    ) -> float:
        """Radius around (x, y) that holds 80% of the posterior mass."""
        dist = np.hypot(X - x, Y - y)
        order = np.argsort(dist)
        cum = np.cumsum(p[order])
        k = min(int(np.searchsorted(cum, 0.8)), len(order) - 1)
        return float(max(dist[order][k], cell))

    @staticmethod
    def _modes(
        X: np.ndarray, Y: np.ndarray, p: np.ndarray, sep: float, k: int
    ) -> list[tuple[float, float, float]]:
        q = p.copy()
        out = []
        for _ in range(k):
            i = int(np.argmax(q))
            if q[i] <= 0:
                break
            near = np.hypot(X - X[i], Y - Y[i]) < sep
            out.append((float(X[i]), float(Y[i]), float(q[near].sum())))
            q[near] = 0
        return out
