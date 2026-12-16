"""Road graph built from Overture transportation segments.

Each segment carries ``connectors`` with an ``at`` position (fraction of the segment's length).
We cut every segment at its connectors, so consecutive connectors become nodes joined by an edge
whose length is the metric length of that piece. Edges are undirected: the downloaded columns do
not include Overture's access/one-way restrictions (a documented limitation).

    python -m unwan.geo.download    # segments.parquet
    python -m unwan.routing.graph   # -> data/processed/riyadh/roads.npz

Travel times use a free-flow speed per road class; ``scenarios.py`` scales them by time of day.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import shapely
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from unwan.config import CITIES, processed_dir, raw_dir
from unwan.geo.gazetteer import Projector

log = logging.getLogger(__name__)

# Free-flow speeds in km/h for a delivery van (urban Riyadh; conservative).
SPEED_KMH: dict[str, float] = {
    "motorway": 90,
    "trunk": 75,
    "primary": 55,
    "secondary": 45,
    "tertiary": 38,
    "unclassified": 30,
    "residential": 25,
    "living_street": 15,
    "service": 15,
    "unknown": 25,
}
CLASSES = list(SPEED_KMH)


@dataclass
class RoadGraph:
    node_x: np.ndarray
    node_y: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    length_m: np.ndarray
    cls: np.ndarray  # index into CLASSES

    @property
    def n_nodes(self) -> int:
        return len(self.node_x)

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            node_x=self.node_x,
            node_y=self.node_y,
            src=self.src,
            dst=self.dst,
            length_m=self.length_m,
            cls=self.cls,
        )

    @classmethod
    def load(cls, city: str = "riyadh", path: Path | None = None) -> RoadGraph:
        z = np.load(path or processed_dir(city) / "roads.npz")
        return cls(z["node_x"], z["node_y"], z["src"], z["dst"], z["length_m"], z["cls"])

    @cached_property
    def tree(self) -> cKDTree:
        return cKDTree(np.column_stack([self.node_x, self.node_y]))

    def snap(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nearest node for each point and the straight-line access distance to it."""
        d, i = self.tree.query(np.column_stack([np.atleast_1d(x), np.atleast_1d(y)]))
        return np.asarray(i), np.asarray(d)

    def edge_seconds(self, class_factor: dict[str, float] | None = None) -> np.ndarray:
        speed = np.array([SPEED_KMH[c] for c in CLASSES]) / 3.6
        if class_factor:
            speed = speed * np.array([class_factor.get(c, 1.0) for c in CLASSES])
        return self.length_m / speed[self.cls]

    def matrix(self, weights: np.ndarray) -> csr_matrix:
        n = self.n_nodes
        m = coo_matrix(
            (np.r_[weights, weights], (np.r_[self.src, self.dst], np.r_[self.dst, self.src])),
            shape=(n, n),
        ).tocsr()
        return m

    def costs(
        self,
        x: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray,
        access_speed: float = 3.0,
        targets: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Shortest-path cost from each point to each point (or to ``targets``), including the
        walk/drive from the point to its nearest node at ``access_speed`` (m per cost unit)."""
        si, sd = self.snap(x, y)
        ti, td = (si, sd) if targets is None else self.snap(*targets)
        dist = dijkstra(self.matrix(weights), directed=False, indices=np.unique(si))
        row = {n: k for k, n in enumerate(np.unique(si))}
        out = dist[[row[i] for i in si]][:, ti]
        return out + sd[:, None] / access_speed + td[None, :] / access_speed

    def pair_costs(
        self,
        a: np.ndarray,
        b: np.ndarray,
        weights: np.ndarray,
        access_speed: float = 1.0,
        chunk: int = 64,
    ) -> np.ndarray:
        """Cost from ``a[k]`` to ``b[k]`` for each k (arrays of shape (n, 2)), in chunks of sources."""
        out = np.zeros(len(a))
        if len(a) == 0:
            return out
        m = self.matrix(weights)
        si, sd = self.snap(a[:, 0], a[:, 1])
        ti, td = self.snap(b[:, 0], b[:, 1])
        for s in range(0, len(a), chunk):
            sl = slice(s, s + chunk)
            dist = dijkstra(m, directed=False, indices=si[sl])
            out[sl] = dist[np.arange(len(dist)), ti[sl]]
        return out + (sd + td) / access_speed


def build(city: str = "riyadh") -> RoadGraph:
    proj = Projector(CITIES[city]["utm_epsg"])
    t = pq.read_table(
        raw_dir(city) / "segments.parquet", columns=["subtype", "class", "geometry", "connectors"]
    )
    keep = [
        i
        for i, (s, c) in enumerate(
            zip(t["subtype"].to_pylist(), t["class"].to_pylist(), strict=True)
        )
        if s == "road" and (c or "unknown") in SPEED_KMH
    ]
    t = t.take(keep)
    geoms = proj.geom_to_xy(shapely.from_wkb(t["geometry"].to_numpy(zero_copy_only=False)))
    classes = [CLASSES.index(c or "unknown") for c in t["class"].to_pylist()]
    node_id: dict[str, int] = {}
    nx: list[float] = []
    ny: list[float] = []
    src: list[int] = []
    dst: list[int] = []
    lens: list[float] = []
    cls: list[int] = []

    def node(cid: str, p: shapely.Point) -> int:
        k = node_id.get(cid)
        if k is None:
            k = node_id[cid] = len(nx)
            nx.append(p.x)
            ny.append(p.y)
        return k

    for g, cons, c in zip(geoms, t["connectors"].to_pylist(), classes, strict=True):
        if not cons or len(cons) < 2:
            continue
        cons = sorted(cons, key=lambda d: d["at"])
        total = g.length
        prev = None
        for d in cons:
            pos = d["at"] * total
            k = node(d["connector_id"], g.interpolate(pos))
            if prev is not None and k != prev[0] and pos - prev[1] > 0.1:
                src.append(prev[0])
                dst.append(k)
                lens.append(pos - prev[1])
                cls.append(c)
            prev = (k, pos)
    rg = RoadGraph(
        np.array(nx),
        np.array(ny),
        np.array(src, dtype=np.int32),
        np.array(dst, dtype=np.int32),
        np.array(lens),
        np.array(cls, dtype=np.int8),
    )
    # keep the largest connected component, so every snapped point is reachable
    _, lab = connected_components(rg.matrix(rg.length_m), directed=False)
    big = int(np.argmax(np.bincount(lab)))
    keep_n = lab == big
    remap = -np.ones(rg.n_nodes, dtype=np.int64)
    remap[keep_n] = np.arange(keep_n.sum())
    ke = keep_n[rg.src]
    out = RoadGraph(
        rg.node_x[keep_n],
        rg.node_y[keep_n],
        remap[rg.src[ke]].astype(np.int32),
        remap[rg.dst[ke]].astype(np.int32),
        rg.length_m[ke],
        rg.cls[ke],
    )
    log.info(
        "road graph: %d nodes, %d edges (%.0f km) in the largest component of %d nodes",
        out.n_nodes,
        len(out.src),
        out.length_m.sum() / 1000,
        rg.n_nodes,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--city", default="riyadh")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    g = build(args.city)
    g.save(processed_dir(args.city) / "roads.npz")


if __name__ == "__main__":
    main()
