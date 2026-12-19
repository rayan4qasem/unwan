"""OpenStreetMap districts: polygon assembly and which names count as new."""

from __future__ import annotations

from unwan.geo.osm_districts import element_geometry, is_known, select


def _pts(*xy: tuple[float, float]) -> list[dict[str, float]]:
    return [{"lon": x, "lat": y} for x, y in xy]


SQUARE = [(46.70, 24.70), (46.71, 24.70), (46.71, 24.71), (46.70, 24.71), (46.70, 24.70)]


def test_closed_way_is_a_polygon() -> None:
    g = element_geometry({"type": "way", "id": 1, "geometry": _pts(*SQUARE)})
    assert g is not None and g.geom_type == "Polygon" and g.area > 0


def test_relation_from_two_halves_is_a_polygon() -> None:
    el = {
        "type": "relation",
        "id": 2,
        "members": [
            {"type": "way", "role": "outer", "geometry": _pts(*SQUARE[:3])},
            {"type": "way", "role": "outer", "geometry": _pts(*SQUARE[2:])},
        ],
    }
    g = element_geometry(el)
    assert g is not None and abs(g.area - 0.0001) < 1e-9


def test_relation_with_a_small_gap_is_bridged() -> None:
    # the second piece starts ~50 m from where the first ends, as in some Riyadh boundaries
    el = {
        "type": "relation",
        "id": 3,
        "members": [
            {"type": "way", "role": "outer", "geometry": _pts(*SQUARE[:3])},
            {"type": "way", "role": "outer", "geometry": _pts((46.7105, 24.7100), *SQUARE[3:])},
        ],
    }
    g = element_geometry(el)
    assert g is not None and g.geom_type in ("Polygon", "MultiPolygon") and g.area > 0.00009


def test_relation_with_a_wide_gap_is_not_invented() -> None:
    el = {
        "type": "relation",
        "id": 4,
        "members": [
            {"type": "way", "role": "outer", "geometry": _pts(*SQUARE[:3])},
            {"type": "way", "role": "outer", "geometry": _pts((46.75, 24.75), (46.76, 24.70))},
        ],
    }
    assert element_geometry(el) is None


def test_known_names_and_umbrellas() -> None:
    known = ["ملقا", "ام حمام غربي", "ام حمام شرقي"]
    assert is_known("ملقا", known)
    assert is_known("ام حمام", known)  # covers two Overture districts already
    assert not is_known("ياسمين", known)
    assert not is_known("ام", known)  # not a whole-word umbrella of anything


def test_select_prefers_areas_and_skips_known_names() -> None:
    els = [
        {"type": "node", "id": 5, "lon": 46.705, "lat": 24.705, "tags": {"name": "حي الياسمين"}},
        {"type": "way", "id": 6, "geometry": _pts(*SQUARE), "tags": {"name": "الياسمين"}},
        {"type": "node", "id": 7, "lon": 46.6, "lat": 24.8, "tags": {"name": "الملقا"}},
        {"type": "node", "id": 8, "lon": 46.6, "lat": 24.8, "tags": {"name": "Some Place"}},
    ]
    rows = select(els, ["ملقا"])
    assert [r["key"] for r in rows] == ["ياسمين"]
    assert rows[0]["osm"] == "way/6"
