"""Clarifying questions: ask the one yes/no question that removes the most uncertainty.

Candidate questions are generated from the posterior itself:

* "Is it near <landmark>?" for well-known places inside the likely area;
* "Is it on <street>?" for named streets crossing the likely area;
* "Is it in <district>?" when the district match was ambiguous.

Each question has an answer model ``P(yes | cell)``. Its expected information gain is
``H(p) - [P(yes) H(p | yes) + P(no) H(p | no)]`` on the fine posterior grid; the best question
wins. After the customer answers, the posterior is multiplied by the answer likelihood and the
point is read off again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import shapely

from unwan.resolve.fusion import Resolution, Resolver

YES_GIVEN_MATCH = 0.92  # customers answer correctly most of the time
YES_GIVEN_NO_MATCH = 0.06


@dataclass
class Question:
    kind: str  # landmark | street | district
    target: int
    text_ar: str
    text_en: str
    gain: float  # expected information gain in nats
    answer_model: np.ndarray  # P(yes | cell) on the resolution grid

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "text_ar": self.text_ar,
            "text_en": self.text_en,
            "expected_information_gain": round(self.gain, 3),
        }


def _entropy(p: np.ndarray) -> float:
    q = p[p > 1e-12]
    return float(-(q * np.log(q)).sum())


def expected_gain(p: np.ndarray, yes: np.ndarray) -> float:
    py = float((p * yes).sum())
    if py <= 1e-9 or py >= 1 - 1e-9:
        return 0.0
    post_y = p * yes / py
    post_n = p * (1 - yes) / (1 - py)
    return _entropy(p) - (py * _entropy(post_y) + (1 - py) * _entropy(post_n))


def _soft(match: np.ndarray) -> np.ndarray:
    return YES_GIVEN_NO_MATCH + (YES_GIVEN_MATCH - YES_GIVEN_NO_MATCH) * match


class Clarifier:
    def __init__(self, resolver: Resolver, ask_below: float = 0.5) -> None:
        self.r = resolver
        self.ask_below = ask_below

    def should_ask(self, res: Resolution) -> bool:
        conf = res.confidence if res.confidence is not None else res.raw_confidence
        second = res.modes[1].mass if len(res.modes) > 1 else 0.0
        return conf < self.ask_below or second > 0.3 * max(res.top_mass, 1e-9)

    def candidates(self, res: Resolution, max_each: int = 25) -> list[Question]:
        assert res.grid is not None, "resolve(..., keep_grid=True) first"
        X, Y, p = res.grid["x"], res.grid["y"], res.grid["p"]
        g = self.r.g
        hot = p > p.max() * 0.02
        x0, y0, x1, y1 = X[hot].min(), Y[hot].min(), X[hot].max(), Y[hot].max()
        qs: list[Question] = []
        mentioned = {c[0] for e in res.evidence if e.kind == "landmark" for c in e.candidates[:3]}
        area = shapely.box(x0 - 150, y0 - 150, x1 + 150, y1 + 150)
        idx = g.place_tree.query(area)
        idx = [
            int(i)
            for i in idx
            if g.places.at[int(i), "salience"] >= 0.45 and int(i) not in mentioned
        ]
        idx = sorted(idx, key=lambda i: -g.places.at[i, "salience"])[: max_each * 3]
        seen_names: set[str] = set()
        for i in idx:
            name_ar = g.places.at[i, "name_ar"]
            name_en = g.places.at[i, "name_en"]
            label = name_ar if isinstance(name_ar, str) else name_en
            if not isinstance(label, str) or label in seen_names:
                continue
            seen_names.add(label)
            d = np.hypot(X - self.r.px[i], Y - self.r.py[i])
            yes = _soft(np.exp(-0.5 * (d / 200.0) ** 2))
            en = name_en if isinstance(name_en, str) else label
            qs.append(
                Question(
                    "landmark",
                    i,
                    f"هل موقعك قريب من {label}؟",
                    f"Is your place near {en}?",
                    expected_gain(p, yes),
                    yes,
                )
            )
            if len(qs) >= max_each:
                break
        mentioned_streets = {
            c[0] for e in res.evidence if e.kind == "street" for c in e.candidates[:2]
        }
        sidx = g.street_tree.query(area)
        lengths = g.streets["length_m"].to_numpy()
        sidx = sorted(
            (
                int(s)
                for s in sidx
                if int(s) not in mentioned_streets and not g.streets.at[int(s), "is_numbered"]
            ),
            key=lambda s: -lengths[s],
        )[:max_each]
        pts = shapely.points(X, Y)
        for s in sidx:
            d = shapely.distance(g.streets.at[s, "geom_xy"], pts)
            yes = _soft(np.exp(-0.5 * (d / 45.0) ** 2))
            row = g.streets.loc[s]
            en = row["name_en"] if isinstance(row["name_en"], str) else row["name_ar"]
            qs.append(
                Question(
                    "street",
                    s,
                    f"هل البيت على {row['kind']} {row['name_ar']}؟",
                    f"Is it on {en} street?",
                    expected_gain(p, yes),
                    yes,
                )
            )
        for e in res.evidence:
            if e.kind == "district" and len(e.candidates) > 1:
                for did, _, _ in e.candidates:
                    poly = g.districts.at[did, "geom_xy"]
                    yes = _soft(shapely.contains_xy(poly, X, Y).astype(float))
                    name = g.districts.at[did, "name_ar"]
                    en = g.districts.at[did, "name_en"] or name
                    qs.append(
                        Question(
                            "district",
                            did,
                            f"هل أنت في حي {name}؟",
                            f"Are you in {en}?",
                            expected_gain(p, yes),
                            yes,
                        )
                    )
        return sorted(qs, key=lambda q: -q.gain)

    def best_question(self, res: Resolution) -> Question | None:
        qs = self.candidates(res)
        return qs[0] if qs and qs[0].gain > 0.05 else None

    def update(self, res: Resolution, q: Question, answer_yes: bool) -> tuple[float, float, float]:
        """Posterior after the answer; returns the new point (x, y) and its 80% radius."""
        assert res.grid is not None
        X, Y = res.grid["x"], res.grid["y"]
        lik = q.answer_model if answer_yes else 1 - q.answer_model
        p = res.grid["p"] * lik
        p = p / p.sum()
        i = int(p.argmax())
        near = np.hypot(X - X[i], Y - Y[i]) < 120
        x, y = (
            float(np.average(X[near], weights=p[near])),
            float(np.average(Y[near], weights=p[near])),
        )
        d = np.hypot(X - x, Y - y)
        order = np.argsort(d)
        radius = float(d[order][np.searchsorted(np.cumsum(p[order]), 0.8)])
        res.grid["p"] = p
        return x, y, radius

    def simulate_answer(self, q: Question, true_x: float, true_y: float) -> bool:
        """The customer's answer, simulated from the true location (for evaluation)."""
        g = self.r.g
        if q.kind == "landmark":
            return bool(np.hypot(true_x - self.r.px[q.target], true_y - self.r.py[q.target]) < 250)
        if q.kind == "street":
            return bool(
                g.streets.at[q.target, "geom_xy"].distance(shapely.Point(true_x, true_y)) < 60
            )
        return bool(g.districts.at[q.target, "geom_xy"].contains(shapely.Point(true_x, true_y)))
