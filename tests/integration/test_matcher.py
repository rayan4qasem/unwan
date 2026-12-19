"""Landmark matching on the real Riyadh gazetteer: cases found in real Arabic tweets (IDRISI)."""

from __future__ import annotations

import pytest

from unwan.config import processed_dir
from unwan.text.normalize import match_key

pytestmark = pytest.mark.integration

if not (processed_dir("riyadh") / "places.parquet").exists():
    pytest.skip("gazetteer not built (make gazetteer)", allow_module_level=True)


@pytest.fixture(scope="module")
def matcher():  # type: ignore[no-untyped-def]
    from unwan.geo.gazetteer import Gazetteer
    from unwan.resolve.match import Matcher

    return Matcher(Gazetteer.load("riyadh"))


def _first(matcher, mention: str):  # type: ignore[no-untyped-def]
    ms = matcher.places(mention)
    assert ms, mention
    return ms[0], matcher.g.places.iloc[ms[0].index]


@pytest.mark.parametrize("mention", ["مخرج ١٥", "مخرج 15", "Exit 15"])
def test_exit_number_finds_the_exit(matcher, mention: str) -> None:  # type: ignore[no-untyped-def]
    _, row = _first(matcher, mention)
    assert row["category"] == "exit" and row["name_ar"] == "مخرج 15"


def test_exit_numbers_are_not_confused(matcher) -> None:  # type: ignore[no-untyped-def]
    names = [m.name for m in matcher.places("مخرج 15")]
    assert "مخرج 12" not in names


def test_hospital_abbreviation(matcher) -> None:  # type: ignore[no-untyped-def]
    _, row = _first(matcher, "م الحرس")
    assert match_key(str(row["name_ar"])).startswith(match_key("مستشفى الحرس"))


@pytest.mark.parametrize("mention", ["السفارة اليمنية", "سفارة اليمن"])
def test_embassy_name_beats_the_shared_head_word(matcher, mention: str) -> None:  # type: ignore[no-untyped-def]
    _, row = _first(matcher, mention)
    assert "اليمن" in str(row["name_ar"]) and "سفارة" in str(row["name_ar"])


def test_head_word_mention_prefers_that_kind_of_place(matcher) -> None:  # type: ignore[no-untyped-def]
    _, row = _first(matcher, "مستشفى الحبيب")
    assert match_key(str(row["name_ar"])).startswith(match_key("مستشفى"))


@pytest.mark.parametrize(
    "mention,brand",
    [("مطعم البيك", "albaik"), ("صيدلية النهدي", "nahdi"), ("ستاربكس", "starbucks")],
)
def test_chains_still_match(matcher, mention: str, brand: str) -> None:  # type: ignore[no-untyped-def]
    ms = matcher.places(mention)
    top = [m for m in ms if m.score == ms[0].score]  # branches of a chain tie
    assert any(matcher.g.places.iloc[m.index]["brand"] == brand for m in top)


# -- district run together with a street (no comma) ------------------------------------------


@pytest.mark.parametrize(
    "mention,district,street",
    [
        ("أم الحمام سليمان بن بلال", "أم الحمام", "سليمان بن بلال"),
        ("ام الحمام سابق البربري", "ام الحمام", "سابق البربري"),
        ("Al Nakhheel Bani Omar Valley street", "Al Nakhheel", "Bani Omar Valley street"),
        ("الازدددهار", "الازدددهار", None),  # a misspelt district tagged as a street
    ],
)
def test_district_glued_to_a_street_is_split(matcher, mention, district, street) -> None:  # type: ignore[no-untyped-def]
    assert matcher.split_district(mention) == (district, street)


@pytest.mark.parametrize(
    "mention",
    ["سليمان بن بلال", "شارع ام الحمام سليمان بن بلال", "الامير سلطان", "ام"],
)
def test_ordinary_streets_are_not_split(matcher, mention: str) -> None:  # type: ignore[no-untyped-def]
    assert matcher.split_district(mention) is None


def test_real_streets_that_start_with_a_district_name_are_kept(matcher) -> None:  # type: ignore[no-untyped-def]
    # "خليج قابس" starts with the district "خليج", "ريان بن عمار" with "ريان"
    districts = set(matcher._district_names[0])
    starts = [
        k
        for k in matcher._street_names[0]
        if any(" ".join(k.split()[:n]) in districts for n in (1, 2, 3) if len(k.split()) > n)
    ]
    assert len(starts) >= 10
    assert [k for k in starts if matcher.split_district(k) is not None] == []


def test_resolver_recovers_the_district(matcher) -> None:  # type: ignore[no-untyped-def]
    from unwan.resolve.fusion import Resolver
    from unwan.schema import Clue, ParsedAddress

    r = Resolver(matcher.g, matcher)
    parsed = ParsedAddress(
        streets=["ام الحمام سابق البربري"], clues=[Clue(relation="near", landmark="كنتاكي")]
    )
    ev = r.gather(parsed)
    kinds = {e.kind: e for e in ev}
    assert kinds["district"].mention == "ام الحمام" and kinds["district"].candidates
    assert kinds["street"].mention == "سابق البربري"


# -- districts Overture lacks, from OpenStreetMap --------------------------------------------

_needs_osm = pytest.mark.skipif(
    not (processed_dir("riyadh") / "districts_osm.parquet").exists(),
    reason="OSM districts not built (make osm-districts)",
)


@_needs_osm
@pytest.mark.parametrize("mention", ["حي الياسمين", "النرجس", "Al Yasmin", "حي الياسمن"])
def test_osm_district_names_match(matcher, mention: str) -> None:  # type: ignore[no-untyped-def]
    ms = matcher.districts(mention)
    assert ms
    row = matcher.g.districts.loc[ms[0].index]
    assert row["geom_source"] in ("osm", "osm_point")


@_needs_osm
def test_osm_districts_stay_out_of_the_district_tree(matcher) -> None:  # type: ignore[no-untyped-def]
    g = matcher.g
    base = g.base_district_ids
    assert list(base) == list(range(len(base)))  # Overture rows first, ids unchanged
    assert len(g.districts) > len(base)
    # the centre of an OSM district still resolves to an Overture district (or none)
    osm = g.districts.drop(index=base)
    for _, r in osm.head(20).iterrows():
        assert g.district_at(r["x"], r["y"]) in set(base) | {-1}


@_needs_osm
@pytest.mark.parametrize("mention", ["حي المصنوره", "حي الققققدسية", "حي الرادئ"])
def test_short_osm_names_do_not_steal_misspelt_overture_districts(matcher, mention: str) -> None:  # type: ignore[no-untyped-def]
    for m in matcher.districts(mention):
        if matcher.g.districts.at[m.index, "geom_source"] in ("osm", "osm_point"):
            assert m.score >= 85
