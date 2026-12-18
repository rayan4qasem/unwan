"""Failed-delivery simulation: where does the driver go, and what happens when it is wrong?

Inputs are the per-address rows written by ``unwan.eval.run_resolver`` (true point, Unwan's point
before/after one clarifying question, baselines). For each delivery strategy the driver drives to
a *believed* point, then:

* believed point within ``FOUND_M`` of the true door -> delivered; walking search time added.
* otherwise the driver phones the customer. With probability ``P_ANSWER`` they answer and talk
  the driver in (``CALL_MIN`` minutes plus the road-network drive from believed to true point);
  if not, the attempt fails after ``WAIT_MIN`` minutes of waiting.

Strategies:

* ``district_centre``  - a geocoder that only understands the district name.
* ``best_landmark``    - go to the best-matching landmark (what a keyword geocoder does).
* ``customer_pin``     - a WhatsApp/map pin with the error model in ``pin_model`` (assumption).
* ``unwan``            - Unwan's point from the text alone.
* ``unwan_ask``        - Unwan, asking one yes/no question (simulated answer) when unsure.
* ``unwan_pin``        - Unwan checks the pin: go to the pin if it falls inside Unwan's radius
                         (or Unwan is unsure), otherwise trust the text.

Every constant is an assumption, stated in the report next to the results. Run:

    python -m unwan.routing.simulate      # after python -m unwan.eval.run_resolver
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from unwan.config import REPORTS
from unwan.routing.graph import RoadGraph
from unwan.routing.scenarios import SCENARIOS, scenario_for
from unwan.routing.vrp import Stop, replay, sample_windows, solve

log = logging.getLogger(__name__)

FOUND_M = 75.0  # driver sees the door / building number without help
P_ANSWER = 0.70  # customer answers the phone and can guide the driver
CALL_MIN = 3.0
WAIT_MIN = 5.0
WALK_M_PER_MIN = 60.0  # search on foot near the believed point
FAILED_COST_SAR = 20.0  # re-delivery cost of one failed attempt (assumption)
DRIVER_SAR_PER_MIN = 0.75  # loaded driver + van cost per minute (assumption)

ASSUMPTIONS = {
    "found_within_m": FOUND_M,
    "p_customer_answers": P_ANSWER,
    "call_min": CALL_MIN,
    "wait_before_giving_up_min": WAIT_MIN,
    "walk_search_m_per_min": WALK_M_PER_MIN,
    "failed_attempt_cost_sar": FAILED_COST_SAR,
    "driver_cost_sar_per_min": DRIVER_SAR_PER_MIN,
    "pin_model": "65% accurate (N(0, 15 m)); 25% stale or dropped elsewhere (150-2000 m off); "
    "10% no pin (falls back to district centre)",
}


def pin_model(true_xy: np.ndarray, district_xy: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(true_xy)
    u = rng.random(n)
    pins = true_xy + rng.normal(0, 15, size=(n, 2))
    stale = (u >= 0.65) & (u < 0.90)
    ang = rng.uniform(0, 2 * np.pi, n)
    r = rng.uniform(150, 2000, n)
    pins[stale] = (
        true_xy[stale] + np.column_stack([np.cos(ang), np.sin(ang)])[stale] * r[stale, None]
    )
    pins[u >= 0.90] = district_xy[u >= 0.90]
    return pins


def strategies(rows: list[dict[str, Any]], rng: np.random.Generator) -> dict[str, np.ndarray]:
    true = np.array([r["true_xy"] for r in rows])
    dist = np.array([r["district_xy"] for r in rows])
    pred = np.array([r["pred_xy"] for r in rows])
    after = np.array([r.get("after_xy", r["pred_xy"]) for r in rows])
    radius = np.array([r["radius"] for r in rows])
    conf = np.array([r["confidence"] for r in rows])
    pins = pin_model(true, dist, rng)
    has_pin = np.linalg.norm(pins - dist, axis=1) > 1e-6
    agree = np.linalg.norm(pins - pred, axis=1) <= np.maximum(radius, 150)
    use_pin = has_pin & (agree | (conf < 0.3))
    return {
        "district_centre": dist,
        "best_landmark": np.array([r["landmark_xy"] for r in rows]),
        "customer_pin": pins,
        "unwan": pred,
        "unwan_ask": after,
        "unwan_pin": np.where(use_pin[:, None], pins, after),
    }


def outcomes(
    graph: RoadGraph, true: np.ndarray, believed: np.ndarray, answered: np.ndarray
) -> dict[str, np.ndarray]:
    """``answered`` is drawn once per address and shared by all strategies (common random numbers),
    so differences between strategies come from where the driver goes, not from the dice."""
    d = np.linalg.norm(believed - true, axis=1)
    found = d <= FOUND_M
    # road distance believed -> true, only where the driver has to move
    move = ~found & answered
    road_m = np.zeros(len(d))
    road_m[move] = graph.pair_costs(believed[move], true[move], graph.length_m)
    drive_min = road_m / (25 / 3.6) / 60  # local streets
    extra = np.where(
        found, d / WALK_M_PER_MIN, np.where(answered, CALL_MIN + drive_min, WAIT_MIN + CALL_MIN)
    )
    failed = ~found & ~answered
    return {
        "error_m": d,
        "found": found,
        "failed": failed,
        "extra_min": extra,
        "extra_km": road_m / 1000,
    }


def summarize(o: dict[str, np.ndarray]) -> dict[str, float]:
    n = len(o["error_m"])
    return {
        "first_attempt_success": round(1 - float(o["failed"].mean()), 3),
        "found_without_call": round(float(o["found"].mean()), 3),
        "failed_per_1000": round(float(o["failed"].mean()) * 1000, 1),
        "extra_min_per_stop": round(float(o["extra_min"].mean()), 2),
        "extra_km_per_stop": round(float(o["extra_km"].mean()), 3),
        "cost_sar_per_1000": round(
            (
                float(o["failed"].sum()) * FAILED_COST_SAR
                + float(o["extra_min"].sum()) * DRIVER_SAR_PER_MIN
            )
            / n
            * 1000,
            0,
        ),
    }


def route_day(
    graph: RoadGraph,
    rows: list[dict[str, Any]],
    outs: dict[str, dict[str, np.ndarray]],
    rng: np.random.Generator,
    n_stops: int = 60,
    vehicles: int = 3,
) -> dict[str, Any]:
    """Plan one van day per scenario on the true points; replay it with each strategy's extra
    search minutes and failures, to show what address quality does to a real schedule."""
    idx = rng.choice(len(rows), size=min(n_stops, len(rows)), replace=False)
    true = np.array([rows[k]["true_xy"] for k in idx])
    depot = (float(np.median(true[:, 0])), float(np.median(true[:, 1])))
    xs = np.r_[depot[0], true[:, 0]]
    ys = np.r_[depot[1], true[:, 1]]
    sec = graph.costs(xs, ys, graph.edge_seconds(), access_speed=5.0)
    out: dict[str, Any] = {}
    for name, sc in SCENARIOS.items():
        wins = sample_windows(len(idx), sc, rng)
        stops = [Stop(float(x), float(y), w) for (x, y), w in zip(true, wins, strict=True)]
        plan = solve(graph, depot, stops, sc, vehicles=vehicles, seconds=sec)
        res: dict[str, Any] = {"plan": plan.summary(), "replay": {}}
        for strat in ("district_centre", "customer_pin", "unwan", "unwan_pin"):
            o = outs[strat]
            res["replay"][strat] = replay(
                plan, stops, sec, sc, extra_min=o["extra_min"][idx], failed=o["failed"][idx]
            )
        out[name] = res
    return out


def to_markdown(res: dict[str, Any]) -> str:
    lines = [
        "| Strategy | First-attempt success | Found without a call | Failed / 1000 | Extra min / stop | Extra km / stop | Cost SAR / 1000 |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, s in res["strategies"].items():
        lines.append(
            f"| {k} | {s['first_attempt_success']:.1%} | {s['found_without_call']:.1%} | {s['failed_per_1000']} | "
            f"{s['extra_min_per_stop']} | {s['extra_km_per_stop']} | {s['cost_sar_per_1000']:.0f} |"
        )
    lines += [
        "",
        "One van day per scenario (VRPTW on the true points, replayed with each strategy's search time and failures):",
        "",
        "| Scenario | Served / dropped | Planned drive (min) | Strategy | Replayed drive (min) | Late stops | Failed | Last return (h) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for sc, r in res["route_day"].items():
        p = r["plan"]
        for strat, rp in r["replay"].items():
            lines.append(
                f"| {sc} | {p['served']} / {p['dropped']} | {p['planned_drive_min']} | {strat} | {rp['replay_drive_min']} | "
                f"{rp['late_stops']} | {rp['failed']} | {rp['last_return_h']} |"
            )
    lines += ["", "Assumptions: " + "; ".join(f"{k} = {v}" for k, v in res["assumptions"].items())]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", default=str(REPORTS / "resolver" / "rows_test.jsonl"))
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rows = [
        json.loads(line)
        for line in Path(args.rows).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng = np.random.default_rng(args.seed)
    graph = RoadGraph.load()
    true = np.array([r["true_xy"] for r in rows])
    answered = rng.random(len(rows)) < P_ANSWER
    outs = {k: outcomes(graph, true, b, answered) for k, b in strategies(rows, rng).items()}
    res = {
        "n_addresses": len(rows),
        "assumptions": ASSUMPTIONS,
        "strategies": {k: summarize(o) for k, o in outs.items()},
        "route_day": route_day(graph, rows, outs, rng),
        "scenario_today": scenario_for(dt.date.today()).name,
    }
    out = REPORTS / "routing"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (out / "results.md").write_text(to_markdown(res), encoding="utf-8")
    print(to_markdown(res))


if __name__ == "__main__":
    main()
