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
