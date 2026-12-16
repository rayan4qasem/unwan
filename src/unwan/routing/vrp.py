"""Delivery routing with time windows (VRPTW) solved by OR-Tools.

The solver sees one travel-time matrix: road-network seconds scaled by the scenario's mean
congestion over the shift (OR-Tools has no native time-dependent travel times). The plan it
returns is then *replayed* hour by hour with ``Scenario.factor`` so that reported arrival times
and lateness reflect the peaks. Blocked periods (iftar, Jumu'ah, heat break) are removed from
every stop's arrival-time domain, so no visit is planned inside them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from unwan.routing.graph import RoadGraph
from unwan.routing.scenarios import Scenario


@dataclass
class Stop:
    x: float
    y: float
    window: tuple[float, float]  # local hours
    service_min: float | None = None
    id: str = ""


@dataclass
class Plan:
    scenario: str
    routes: list[list[int]]  # stop indices (0-based, depot excluded) per vehicle
    dropped: list[int]
    planned_drive_min: float
    replay: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "vehicles_used": sum(bool(r) for r in self.routes),
            "served": sum(len(r) for r in self.routes),
            "dropped": len(self.dropped),
            "planned_drive_min": round(self.planned_drive_min, 1),
            **self.replay,
        }


def sample_windows(
    n: int, sc: Scenario, rng: np.random.Generator, width_h: float = 3.0
) -> list[tuple[float, float]]:
    w = np.array([p for _, _, p in sc.windows], dtype=float)
    out = []
    for k in rng.choice(len(sc.windows), size=n, p=w / w.sum()):
        s, e, _ = sc.windows[k]
        start = float(rng.uniform(s, max(s, e - width_h)))
        out.append((start, min(e, start + width_h)))
    return out


def solve(
    graph: RoadGraph,
    depot: tuple[float, float],
    stops: list[Stop],
    sc: Scenario,
    vehicles: int = 3,
    capacity: int = 40,
    time_limit_s: int = 10,
    seconds: np.ndarray | None = None,
) -> Plan:
    xs = np.array([depot[0]] + [s.x for s in stops])
    ys = np.array([depot[1]] + [s.y for s in stops])
    if seconds is None:
        seconds = graph.costs(xs, ys, graph.edge_seconds(), access_speed=5.0)
    f = sc.mean_factor(*sc.shift)
    tt = np.rint(seconds * f / 60.0).astype(int)  # minutes
    svc = [0] + [round(s.service_min or sc.service_min) for s in stops]
    t0 = int(sc.shift[0] * 60)
    horizon = int(sc.shift[1] * 60) - t0

    mgr = pywrapcp.RoutingIndexManager(len(xs), vehicles, 0)
    rt = pywrapcp.RoutingModel(mgr)

    def transit(i: int, j: int) -> int:
        a, b = mgr.IndexToNode(i), mgr.IndexToNode(j)
        return int(tt[a, b] + svc[a])

    cb = rt.RegisterTransitCallback(transit)
    rt.SetArcCostEvaluatorOfAllVehicles(cb)
    rt.AddDimension(cb, 120, horizon, False, "time")
    time = rt.GetDimensionOrDie("time")
    dem = rt.RegisterUnaryTransitCallback(lambda i: 0 if mgr.IndexToNode(i) == 0 else 1)
    rt.AddDimensionWithVehicleCapacity(dem, 0, [capacity] * vehicles, True, "load")
    for n, s in enumerate(stops, start=1):
        idx = mgr.NodeToIndex(n)
        a = max(0, int(s.window[0] * 60) - t0)
        b = min(horizon, int(s.window[1] * 60) - t0)
        time.CumulVar(idx).SetRange(a, max(a, b))
        for bs, be, _ in sc.blocked:
            lo, hi = int(bs * 60) - t0, int(be * 60) - t0
            if lo < b and hi > a:
                time.CumulVar(idx).RemoveInterval(max(lo, a), min(hi, b))
        rt.AddDisjunction([idx], 10_000)  # dropping a stop is allowed but expensive
    for v in range(vehicles):
        rt.AddVariableMinimizedByFinalizer(time.CumulVar(rt.Start(v)))
        rt.AddVariableMinimizedByFinalizer(time.CumulVar(rt.End(v)))
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.seconds = time_limit_s
    sol = rt.SolveWithParameters(p)
    if sol is None:
        return Plan(sc.name, [[] for _ in range(vehicles)], list(range(len(stops))), 0.0)
    routes, drive = [], 0
    for v in range(vehicles):
        i = rt.Start(v)
        r: list[int] = []
        prev = 0
        while not rt.IsEnd(i):
            n = mgr.IndexToNode(i)
            if n:
                r.append(n - 1)
            drive += tt[prev, n]
            prev = n
            i = sol.Value(rt.NextVar(i))
        drive += tt[prev, 0] if r else 0
        routes.append(r)
    served = {k for r in routes for k in r}
    return Plan(sc.name, routes, [k for k in range(len(stops)) if k not in served], float(drive))


def replay(
    plan: Plan,
    stops: list[Stop],
    seconds: np.ndarray,
    sc: Scenario,
    extra_min: np.ndarray | None = None,
    failed: np.ndarray | None = None,
) -> dict[str, Any]:
    """Drive the plan with hour-by-hour congestion. ``seconds`` is depot+stops travel time at free
    flow; ``extra_min``/``failed`` add per-stop search time and failed attempts (from simulate)."""
    late, waits, drive_min, ends, fails = [], 0.0, 0.0, [], 0
    for r in plan.routes:
        if not r:
            continue
        t = sc.shift[0]
        prev = 0
        for k in r:
            leg = seconds[prev, k + 1] / 60.0 * sc.factor(t)
            drive_min += leg
            t += leg / 60.0
            a, b = stops[k].window
            if t < a:
                waits += (a - t) * 60
                t = a
            if why := sc.is_blocked(t):
                end = next(e for s, e, w in sc.blocked if w == why)
                waits += (end - t) * 60
                t = end
            late.append(max(0.0, (t - b) * 60))
            svc = stops[k].service_min or sc.service_min
            if extra_min is not None:
                svc += float(extra_min[k])
            if failed is not None and failed[k]:
                fails += 1
            t += svc / 60.0
            prev = k + 1
        leg = seconds[prev, 0] / 60.0 * sc.factor(t)
        drive_min += leg
        ends.append(t + leg / 60.0)
    lat = np.array(late) if late else np.zeros(1)
    return {
        "replay_drive_min": round(drive_min, 1),
        "late_stops": int((lat > 0).sum()),
        "mean_late_min": round(float(lat[lat > 0].mean()) if (lat > 0).any() else 0.0, 1),
        "wait_min": round(waits, 1),
        "failed": fails,
        "last_return_h": round(max(ends), 2) if ends else None,
    }
