"""Real-address tooling: coordinates, privacy masking, labelling markup, survey import.

Every row here is invented; no real response is used in tests.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from unwan.real import (
    from_markup,
    import_survey,
    mask_personal,
    parse_location,
    script_of,
    to_markup,
)
from unwan.schema import Span, read_examples

KINGDOM_CENTRE = (46.674, 24.7113)


@pytest.mark.parametrize(
    "text",
    [
        "24.7113, 46.674",
        "46.674,24.7113",  # lon,lat order
        "٢٤٫٧١١٣، ٤٦٫٦٧٤".replace("٫", "."),  # Arabic-Indic digits, Arabic comma
        "https://www.google.com/maps?q=24.7113,46.674",
        "https://www.google.com/maps/search/24.7113,+46.674?entry=tts",
        "https://www.google.com/maps/@24.7113,46.674,17z",
        # the place marker wins over the viewport centre
        "https://www.google.com/maps/place/X/@24.80,46.80,15z/data=!3m1!4b1!4m6!3m5!3d24.7113!4d46.674",
        "24°42'40.7\"N 46°40'26.4\"E",
    ],
)
def test_parse_location_formats(text: str) -> None:
    lon, lat = parse_location(text) or (0.0, 0.0)
    assert abs(lon - KINGDOM_CENTRE[0]) < 1e-3 and abs(lat - KINGDOM_CENTRE[1]) < 1e-3


@pytest.mark.parametrize(
    "text", ["", "near the mosque", "21.5433, 39.1728", "https://maps.app.goo.gl/abc"]
)
def test_parse_location_refuses_missing_or_outside_riyadh(text: str) -> None:
    assert parse_location(text) is None  # nothing, Jeddah, an unexpanded short link


def test_mask_personal() -> None:
    text, found = mask_personal(
        "حي النرجس اتصل 0551234567 او +966 55 123 4567 او ٠٥٥١٢٣٤٥٦٧، x@y.com عمارة 12 ص ب 12345"
    )
    assert found.count("PHONE") == 3 and found.count("EMAIL") == 1
    assert "<phone>" in text and "<email>" in text
    assert "12345" in text and "عمارة 12" in text  # postcodes and building numbers stay


def test_script_of() -> None:
    assert script_of("حي اليرموك ورا الدريس") == "arabic"
    assert script_of("fe 7ay al yarmook gonb al drees") == "arabizi"
    assert script_of("As Sahafah, 2nd street, villa 12") == "english"


def test_markup_round_trip() -> None:
    text = "حي اليرموك ورا الدريس، اتصل <phone>"
    spans = [
        Span(start=0, end=10, label="DISTRICT"),
        Span(start=11, end=14, label="SPATIAL_REL"),
        Span(start=15, end=21, label="LANDMARK"),
        Span(start=23, end=35, label="INSTRUCTION"),
    ]
    markup = to_markup(text, spans)
    assert markup.startswith("[حي اليرموك](DISTRICT) [ورا](SPATIAL_REL)")
    assert from_markup(markup) == (text, spans)


@pytest.mark.parametrize(
    "bad", ["[حي اليرموك](DISTRCT)", "[ حي اليرموك](DISTRICT)", "[حي [اليرموك](DISTRICT)"]
)
def test_markup_errors(bad: str) -> None:
    with pytest.raises(ValueError):
        from_markup(bad)


class _NoParser:
    def spans(self, text: str) -> list[Span]:
        return []


def _write_csv(path: Path, rows: list[list[str]]) -> None:
    header = [
        "Timestamp",
        "1. أوافق / I agree",
        "2. العنوان / Address",
        "3. الموقع / Location",
        "4. نوع المكان / Kind of place",
        "5. اسم مستعار / Nickname",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def test_import_survey_keeps_labels_on_reimport(tmp_path: Path) -> None:
    yes = "أوافق / I agree"
    rows = [
        ["t1", yes, "حي العليا جنب برج المملكة، اتصل 0551234567", "24.7113, 46.674", "Mall", "A"],
        ["t2", yes, "حي العليا جنب برج المملكة، اتصل 0551234567", "24.7113, 46.674", "Mall", "A"],
        ["t3", "", "no consent given here", "24.7113, 46.674", "Shop", "B"],
        ["t4", yes, "Jeddah corniche", "21.5433, 39.1728", "Park", "C"],
        ["t5", yes, "olaya near kingdom tower", "https://maps.app.goo.gl/abc", "Mall", "C"],
    ]
    csv_path, out = tmp_path / "responses.csv", tmp_path / "private" / "riyadh.jsonl"
    _write_csv(csv_path, rows)
    stats = import_survey(csv_path, out, parser=_NoParser())
    assert stats == {"kept": 1, "rejected": 4, "masked": 1}
    (ex,) = read_examples(out)
    assert "<phone>" in ex.text and "0551234567" not in out.read_text(encoding="utf-8")
    assert ex.meta["person"] and ex.meta["person"] != "a"  # hashed, never stored
    reasons = (tmp_path / "private" / "rejected.csv").read_text(encoding="utf-8")
    assert "duplicate" in reasons and "consent" in reasons and "short links" in reasons

    # label it, add a response, import again: the label survives
    ex.meta["verified"] = True
    ex.spans = [Span(start=0, end=8, label="DISTRICT")]
    out.write_text(ex.model_dump_json() + "\n", encoding="utf-8")
    rows.append(["t6", yes, "حي الملز قريب مكتبة جرير", "24.6600, 46.7300", "Shop", "D"])
    _write_csv(csv_path, rows)
    assert import_survey(csv_path, out, parser=_NoParser())["kept"] == 2
    again = {e.id: e for e in read_examples(out)}
    assert again[ex.id].meta["verified"] and again[ex.id].spans == ex.spans
