"""One object that runs the whole pipeline; used by the API, the CLI and the demo.

from unwan.service import Unwan
u = Unwan.load()
out = u.resolve("حي النرجس ورا بنده الثاني يمين")
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

from unwan.confidence.calibrate import Calibrator
from unwan.confidence.clarify import Clarifier, Question
from unwan.config import MODELS
from unwan.geo.gazetteer import Gazetteer
from unwan.parse.base import Parser
from unwan.parse.features import Lexicons
from unwan.parse.structure import to_structure
from unwan.resolve.fusion import Resolution, Resolver
from unwan.schema import ParsedAddress
from unwan.text.normalize import normalize

log = logging.getLogger(__name__)


def load_parser(name: str, lex: Lexicons | None) -> Parser:
    from unwan.parse.rules import RuleParser

    if name == "rules":
        return RuleParser(lex)
    if name == "bilstm_crf" and (MODELS / "bilstm_crf" / "model.pt").exists():
        from unwan.parse.neural import NeuralParser

        return NeuralParser.load(MODELS / "bilstm_crf", lex)
    if name in ("crf", "bilstm_crf") and (MODELS / "crf.pkl").exists():
        from unwan.parse.crf import CRFParser

        return CRFParser.load(MODELS / "crf.pkl", lex)
    if (MODELS / name / "config.json").exists():  # a Hugging Face model, e.g. camelbert
        from unwan.parse.hf_finetune import HFParser

        return HFParser.load(MODELS / name)
    log.warning("no trained parser found in %s; using the rule baseline", MODELS)
    return RuleParser(lex)


@dataclass
class Session:
    """A resolution kept in memory so a clarifying answer can update it."""

    res: Resolution
    question: Question
    created: float = field(default_factory=time.time)


class Unwan:
    def __init__(self, g: Gazetteer, parser: Parser, calibrator: Calibrator | None) -> None:
        self.g = g
        self.parser = parser
        self.resolver = Resolver(g)
        self.calibrator = calibrator
        self.clarifier = Clarifier(self.resolver)
        self.sessions: dict[str, Session] = {}

    @classmethod
    def load(cls, city: str = "riyadh", parser: str = "crf") -> Unwan:
        g = Gazetteer.load(city)
        lex = Lexicons.load(city=city)
        cal_path = MODELS / "calibrator.pkl"
        cal = Calibrator.load(cal_path) if cal_path.exists() else None
        return cls(g, load_parser(parser, lex), cal)

    @cached_property
    def roads(self) -> Any:
        from unwan.routing.graph import RoadGraph

        return RoadGraph.load(self.g.city)

    # -- steps ---------------------------------------------------------------------------------
    def normalize(self, text: str) -> dict[str, Any]:
        n = normalize(text)
        return {"text": n.text}

    def parse(self, text: str) -> dict[str, Any]:
        return self._parse(text)[1]

    def _parse(self, text: str) -> tuple[ParsedAddress, dict[str, Any]]:
        spans = self.parser.spans(text)
        parsed = to_structure(text, spans)
        return parsed, {
            "spans": [
                {"start": s.start, "end": s.end, "label": s.label, "text": s.text_of(text)}
                for s in spans
            ],
            "structured": parsed.model_dump(),
        }

    def resolve(
        self,
        text: str,
        pin: tuple[float, float] | None = None,
        ask: bool = True,
        heatmap: bool = False,
    ) -> dict[str, Any]:
        """``pin`` is (lon, lat) from a map/WhatsApp pin, if the customer sent one."""
        t0 = time.perf_counter()
        parsed, p = self._parse(text)
        pin_xy = None
        if pin is not None:
            x, y = self.g.proj.to_xy([pin[0]], [pin[1]])
            pin_xy = (float(x[0]), float(y[0]))
        res = self.resolver.resolve(parsed, pin=pin_xy, keep_grid=True)
        if self.calibrator is not None:
            res.confidence = float(self.calibrator.predict(res.features()[None])[0])
        out = self._result(res)
        out["parse"] = p
        q = self.clarifier.best_question(res) if ask and self.clarifier.should_ask(res) else None
        if q is not None:
            sid = uuid.uuid4().hex[:12]
            self.sessions[sid] = Session(res, q)
            self._gc()
            out["clarify"] = {"session_id": sid, **q.as_dict()}
        if heatmap:
            out["heatmap"] = self._heatmap(res)
            out["landmarks"] = self._landmarks(res)
        out["ms"] = round(1000 * (time.perf_counter() - t0), 1)
        return out

    def answer(self, session_id: str, yes: bool) -> dict[str, Any]:
        s = self.sessions.pop(session_id)
        x, y, radius = self.clarifier.update(s.res, s.question, yes)
        lon, lat = self.g.proj.to_lonlat([x], [y])
        s.res.x, s.res.y, s.res.radius_m = x, y, radius
        s.res.lon, s.res.lat = float(lon[0]), float(lat[0])
        return self._result(s.res)

    def route(
        self,
        stops: list[dict[str, Any]],
        depot: tuple[float, float],
        scenario: str = "normal",
        vehicles: int = 3,
    ) -> dict[str, Any]:
        """``stops``: [{"lon", "lat", "window": [start_h, end_h]}]; ``depot``: (lon, lat)."""
        from unwan.routing.scenarios import SCENARIOS
        from unwan.routing.vrp import Stop, solve

        sc = SCENARIOS[scenario]
        sx, sy = self.g.proj.to_xy([s["lon"] for s in stops], [s["lat"] for s in stops])
        dx, dy = self.g.proj.to_xy([depot[0]], [depot[1]])
        st = [
            Stop(float(x), float(y), _window(s.get("window"), sc.shift), id=str(s.get("id", k)))
            for k, (x, y, s) in enumerate(zip(sx, sy, stops, strict=True))
        ]
        plan = solve(
            self.roads, (float(dx[0]), float(dy[0])), st, sc, vehicles=vehicles, time_limit_s=5
        )
        return {
            "scenario": scenario,
            "routes": [[st[k].id for k in r] for r in plan.routes],
            "dropped": [st[k].id for k in plan.dropped],
            **plan.summary(),
        }

    # -- helpers -------------------------------------------------------------------------------
    def _result(self, res: Resolution) -> dict[str, Any]:
        conf = res.confidence if res.confidence is not None else res.raw_confidence
        district = self.g.district_at(res.x, res.y)
        return {
            "lon": round(res.lon, 6),
            "lat": round(res.lat, 6),
            "radius_m": round(res.radius_m, 1),
            "confidence": round(float(conf), 3),
            "district": None
            if district < 0
            else {
                "id": int(district),
                "name_ar": _s(self.g.districts.at[district, "name_ar"]),
                "name_en": _s(self.g.districts.at[district, "name_en"]),
            },
            "modes": [
                {"lon": round(m.lon, 6), "lat": round(m.lat, 6), "mass": round(m.mass, 3)}
                for m in res.modes
            ],
            "evidence": [
                {
                    "kind": e.kind,
                    "mention": e.mention,
                    "relation": e.relation,
                    "matches": [
                        {"name": c[2], "weight": round(c[1], 3), **self._where(e.kind, c[0])}
                        for c in e.candidates[:3]
                    ],
                }
                for e in res.evidence
            ],
        }

    def _where(self, kind: str, idx: int) -> dict[str, Any]:
        """Where a matched name is: a place's point, or the id of a street or district."""
        if kind == "landmark":
            row = self.g.places.iloc[idx]
            return {"lon": round(float(row["lon"]), 6), "lat": round(float(row["lat"]), 6)}
        return {f"{kind}_id": int(idx)} if kind in ("street", "district") else {}

    def _landmarks(self, res: Resolution, top: int = 25) -> list[dict[str, Any]]:
        """Every place a landmark mention may refer to (for the map), strongest first."""
        out = [
            {
                "name": c[2],
                "mention": e.mention,
                "weight": round(c[1], 3),
                **self._where(e.kind, c[0]),
            }
            for e in res.evidence
            if e.kind == "landmark"
            for c in e.candidates
        ]
        return sorted(out, key=lambda d: -d["weight"])[:top]

    def _heatmap(self, res: Resolution, top: int = 1500) -> list[dict[str, float]]:
        assert res.grid is not None
        p = res.grid["p"]
        k = np.argsort(p)[::-1][:top]
        lon, lat = self.g.proj.to_lonlat(res.grid["x"][k], res.grid["y"][k])
        return [
            {"lon": float(a), "lat": float(b), "p": float(c)}
            for a, b, c in zip(lon, lat, p[k], strict=True)
        ]

    def _gc(self, max_age_s: float = 900, max_n: int = 1000) -> None:
        now = time.time()
        for sid in [s for s, v in self.sessions.items() if now - v.created > max_age_s]:
            del self.sessions[sid]
        while len(self.sessions) > max_n:
            del self.sessions[next(iter(self.sessions))]


def _s(v: Any) -> str | None:
    return v if isinstance(v, str) else None


def _window(w: Any, default: tuple[float, float]) -> tuple[float, float]:
    return (float(w[0]), float(w[1])) if w else default
