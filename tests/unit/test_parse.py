from __future__ import annotations

import random

from hypothesis import given, settings
from hypothesis import strategies as st

from unwan.parse.bio import bio_to_spans, spans_to_bio, tokenize_raw
from unwan.parse.rules import RuleParser
from unwan.parse.structure import canonical_relation, ordinal_value, side_value, to_structure
from unwan.schema import Example, Span
from unwan.synth.noise import add_noise, check_spans


def test_bio_round_trip() -> None:
    text = "حي النرجس، شارع عثمان بن عفان، ورا بنده"
    spans = [
        Span(start=0, end=9, label="DISTRICT"),
        Span(start=11, end=29, label="STREET"),
        Span(start=31, end=34, label="SPATIAL_REL"),
        Span(start=35, end=39, label="LANDMARK"),
    ]
    tk = tokenize_raw(text)
    tags = spans_to_bio(tk, spans)
    assert tags[0] == "B-DISTRICT"
    assert [(s.start, s.end, s.label) for s in bio_to_spans(tk, tags)] == [
        (s.start, s.end, s.label) for s in spans
    ]


def test_relations_and_values() -> None:
    assert canonical_relation("ورا") == "behind"
    assert canonical_relation("مقابل") == "opposite"
    assert canonical_relation("next to") == "next_to"
    assert ordinal_value("الثاني") == 2
    assert side_value("يمين") == "right"


def test_to_structure_groups_clues() -> None:
    text = "ورا بنده الثاني يمين حي الملقا"
    spans = [
        Span(start=0, end=3, label="SPATIAL_REL"),
        Span(start=4, end=8, label="LANDMARK"),
        Span(start=9, end=15, label="ORDINAL"),
        Span(start=16, end=20, label="SIDE"),
        Span(start=21, end=30, label="DISTRICT"),
    ]
    p = to_structure(text, spans)
    assert p.district and "الملقا" in p.district
    assert p.clues and p.clues[0].relation == "behind" and p.clues[0].landmark == "بنده"


def test_rule_parser_finds_district_and_street() -> None:
    labels = {s.label for s in RuleParser(None).spans("حي الملقا شارع انس بن مالك")}
    assert {"DISTRICT", "STREET"} <= labels


def _spans(text: str, parts: list[tuple[str, str]]) -> list[Span]:
    out, pos = [], 0
    for frag, label in parts:
        k = text.index(frag, pos)
        out.append(Span(start=k, end=k + len(frag), label=label))
        pos = k + len(frag)
    return out


_TEXT = "حي الياسمين شارع الثمامة مقابل مسجد الراجحي عمارة 12"
_EX = Example(
    id="n",
    text=_TEXT,
    spans=_spans(
        _TEXT,
        [
            ("حي الياسمين", "DISTRICT"),
            ("شارع الثمامة", "STREET"),
            ("مقابل", "SPATIAL_REL"),
            ("مسجد الراجحي", "LANDMARK"),
            ("عمارة 12", "BUILDING_NO"),
        ],
    ),
    lon=46.6,
    lat=24.8,
    district_id=1,
)


@settings(max_examples=60, deadline=None)
@given(st.integers(min_value=0, max_value=10_000))
def test_noise_keeps_spans_aligned(seed: int) -> None:
    ex = add_noise(_EX, random.Random(seed), strength=2.0)
    check_spans(ex.text, ex.spans)  # raises if a span is out of range or cut
    assert [s.label for s in ex.spans] == [s.label for s in _EX.spans]


def test_hugging_face_parser_loads_by_name(tmp_path, monkeypatch) -> None:
    """A model saved by hf_finetune is usable everywhere a parser name is accepted."""
    import pytest

    pytest.importorskip("transformers")
    from unwan import service
    from unwan.parse.hf_finetune import HFParser, scratch_model, scratch_tokenizer

    sentences = [["حي", "اليرموك", "ورا", "الدريس"], ["near", "Al", "Rajhi", "bank"]] * 20
    tok = scratch_tokenizer(sentences, vocab_size=200)
    HFParser(tok, scratch_model(len(tok))).save(tmp_path / "tiny")
    monkeypatch.setattr(service, "MODELS", tmp_path)
    parser = service.load_parser("tiny", None)
    assert isinstance(parser, HFParser)
    text = "حي اليرموك ورا الدريس"
    for s in parser.spans(text):
        assert 0 <= s.start < s.end <= len(text)
