from __future__ import annotations

import datetime as dt

import numpy as np

from unwan.routing.graph import RoadGraph
from unwan.routing.scenarios import SCENARIOS, is_ramadan, scenario_for
from unwan.routing.vrp import Stop, replay, solve


def _grid(n: int = 6, step: float = 200.0) -> RoadGraph:
    """An n x n street grid of residential roads."""
    xs, ys = np.meshgrid(np.arange(n) * step, np.arange(n) * step)
    node_x, node_y = xs.ravel(), ys.ravel()
    src, dst = [], []
    for i in range(n):
        for j in range(n):
            k = i * n + j
            if j + 1 < n:
                src.append(k)
                dst.append(k + 1)
            if i + 1 < n:
                src.append(k)
                dst.append(k + n)
    m = len(src)
    return RoadGraph(
        node_x, node_y, np.array(src), np.array(dst), np.full(m, step), np.full(m, 6, dtype=np.int8)
    )


def test_grid_costs_are_manhattan() -> None:
    g = _grid()
    c = g.costs(np.array([0.0, 1000.0]), np.array([0.0, 1000.0]), g.length_m, access_speed=1.0)
    assert c[0, 1] == 2000.0 and c[0, 0] == 0.0
    pc = g.pair_costs(np.array([[0.0, 0.0]]), np.array([[400.0, 200.0]]), g.length_m)
    assert pc[0] == 600.0


def test_ramadan_and_scenarios() -> None:
    assert is_ramadan(dt.date(2026, 3, 1))
    assert not is_ramadan(dt.date(2026, 5, 1))
    assert scenario_for(dt.date(2026, 12, 18)).name == "friday"
    assert scenario_for(dt.date(2026, 7, 15)).name == "summer"
    r = SCENARIOS["ramadan"]
    assert r.is_blocked(18.0) == "iftar" and r.factor(17.0) > r.factor(10.0)


def test_vrptw_respects_windows_and_blocks() -> None:
    g = _grid()
    sc = SCENARIOS["friday"]
    rng = np.random.default_rng(0)
    stops = [Stop(float(x), float(y), (13.0, 17.0)) for x, y in rng.uniform(0, 1000, size=(12, 2))]
    plan = solve(g, (500.0, 500.0), stops, sc, vehicles=2, time_limit_s=2)
    assert not plan.dropped and sum(len(r) for r in plan.routes) == 12
    xs = np.r_[500.0, [s.x for s in stops]]
    ys = np.r_[500.0, [s.y for s in stops]]
    rep = replay(plan, stops, g.costs(xs, ys, g.edge_seconds(), access_speed=5.0), sc)
    assert rep["late_stops"] == 0
