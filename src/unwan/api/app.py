"""Unwan HTTP API.

    uvicorn unwan.api.app:app --port 8000     # or: unwan serve
    curl -s localhost:8000/resolve -H 'content-type: application/json' \\
         -d '{"text": "حي النرجس ورا بنده الثاني يمين"}'
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from unwan import __version__
from unwan.service import Unwan


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # Load models and build the name/geometry indexes before the first request (~3 s).
    engine().resolve("حي العليا قريب بنده", ask=False)
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Unwan",
    version=__version__,
    description="Messy Saudi delivery addresses -> a point, a radius, a confidence and, "
    "when unsure, one clarifying question.",
)


@lru_cache(maxsize=1)
def engine() -> Unwan:
    return Unwan.load()


class TextIn(BaseModel):
    text: str = Field(
        ..., min_length=1, max_length=1000, examples=["حي النرجس ورا بنده الثاني يمين"]
    )


class ResolveIn(TextIn):
    pin: tuple[float, float] | None = Field(None, description="(lon, lat) of a map pin, if any")
    ask: bool = True
    heatmap: bool = False


class AnswerIn(BaseModel):
    session_id: str
    yes: bool


class StopIn(BaseModel):
    id: str | None = None
    lon: float
    lat: float
    window: tuple[float, float] | None = Field(None, description="local hours, e.g. [16, 19]")


class RouteIn(BaseModel):
    depot: tuple[float, float]
    stops: list[StopIn] = Field(..., min_length=1, max_length=200)
    scenario: str = "normal"
    vehicles: int = Field(3, ge=1, le=20)


@app.get("/health")
def health() -> dict[str, Any]:
    e = engine()
    return {
        "status": "ok",
        "version": __version__,
        "parser": e.parser.name,
        "calibrated": e.calibrator is not None,
        "places": len(e.g.places),
        "districts": len(e.g.districts),
    }


@app.post("/normalize")
def normalize(body: TextIn) -> dict[str, Any]:
    return engine().normalize(body.text)


@app.post("/parse")
def parse(body: TextIn) -> dict[str, Any]:
    return engine().parse(body.text)


@app.post("/resolve")
def resolve(body: ResolveIn) -> dict[str, Any]:
    return engine().resolve(body.text, pin=body.pin, ask=body.ask, heatmap=body.heatmap)


@app.post("/clarify")
def clarify(body: AnswerIn) -> dict[str, Any]:
    try:
        return engine().answer(body.session_id, body.yes)
    except KeyError as err:
        raise HTTPException(404, "unknown or expired session_id") from err


@app.post("/route")
def route(body: RouteIn) -> dict[str, Any]:
    from unwan.routing.scenarios import SCENARIOS

    if body.scenario not in SCENARIOS:
        raise HTTPException(422, f"scenario must be one of {sorted(SCENARIOS)}")
    stops = [
        {
            "id": s.id or str(k),
            "lon": s.lon,
            "lat": s.lat,
            **({"window": s.window} if s.window else {}),
        }
        for k, s in enumerate(body.stops)
    ]
    return engine().route(stops, body.depot, body.scenario, body.vehicles)
