"""HTTP API smoke tests (skipped if the gazetteer has not been built)."""

from __future__ import annotations

import pytest

from unwan.config import processed_dir

pytestmark = pytest.mark.integration

if not (processed_dir("riyadh") / "places.parquet").exists():
    pytest.skip("gazetteer not built (make gazetteer)", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from unwan.api.app import app  # noqa: E402

client = TestClient(app)


def test_health_and_normalize() -> None:
    assert client.get("/health").json()["status"] == "ok"
    assert (
        client.post("/normalize", json={"text": "حيّ الْيرموك ١٢"}).json()["text"] == "حي اليرموك 12"
    )


def test_resolve_and_clarify() -> None:
    r = client.post("/resolve", json={"text": "حطين جنب ستاربكس، شقة 4"}).json()
    assert {"lon", "lat", "radius_m", "confidence", "parse"} <= set(r)
    if "clarify" in r:
        upd = client.post("/clarify", json={"session_id": r["clarify"]["session_id"], "yes": True})
        assert upd.status_code == 200
    assert client.post("/clarify", json={"session_id": "missing", "yes": True}).status_code == 404


def test_route() -> None:
    stops = [
        {"lon": 46.68 + 0.01 * i, "lat": 24.74 + 0.005 * i, "window": [20, 23]} for i in range(6)
    ]
    body = {"depot": [46.70, 24.75], "scenario": "ramadan", "vehicles": 2, "stops": stops}
    out = client.post("/route", json=body).json()
    assert sorted(s for r in out["routes"] for s in r) == [str(i) for i in range(6)]
    assert client.post("/route", json={**body, "scenario": "unknown"}).status_code == 422


def test_startup_builds_the_indexes() -> None:
    from unwan.api.app import engine

    engine.cache_clear()  # a fresh engine, as at process start
    with TestClient(app) as c:  # runs the lifespan warm-up
        assert "_place_names" in engine().resolver.matcher.__dict__  # cached_property filled
        assert c.get("/health").status_code == 200
