"""The Claude-based generator and parser, with the API mocked (no network, no key)."""

from __future__ import annotations

from types import SimpleNamespace

from unwan.parse.llm import Entity, LLMParser, Parsed
from unwan.schema import Example, Span
from unwan.synth.llm import align, request_params, validate


def _example() -> Example:
    text = "حي الملقا شارع انس بن مالك خلف بنده"
    spans = [
        Span(start=0, end=9, label="DISTRICT"),
        Span(start=10, end=26, label="STREET"),
        Span(start=27, end=30, label="SPATIAL_REL"),
        Span(start=31, end=35, label="LANDMARK"),
    ]
    return Example(id="t1", text=text, spans=spans, lon=46.6, lat=24.8, district_id=1)


def test_align_in_order_and_rejects_missing() -> None:
    text = "ورا بنده في الملقا"
    spans = align(
        text,
        [
            {"text": "ورا", "label": "SPATIAL_REL"},
            {"text": "بنده", "label": "LANDMARK"},
            {"text": "الملقا", "label": "DISTRICT"},
        ],
    )
    assert spans is not None and [text[s.start : s.end] for s in spans] == ["ورا", "بنده", "الملقا"]
    assert align(text, [{"text": "العثيم", "label": "LANDMARK"}]) is None


def test_validate_keeps_facts() -> None:
    ex = _example()
    good = validate(
        ex,
        "الملقا، ورا بنده على انس بن مالك",
        [
            {"text": "الملقا", "label": "DISTRICT"},
            {"text": "ورا", "label": "SPATIAL_REL"},
            {"text": "بنده", "label": "LANDMARK"},
            {"text": "انس بن مالك", "label": "STREET"},
        ],
    )
    assert good is not None and good.lon == ex.lon and good.meta["layer"] == "llm"
    # landmark swapped for another one -> rejected
    bad = validate(
        ex,
        "الملقا، ورا العثيم على انس بن مالك",
        [
            {"text": "الملقا", "label": "DISTRICT"},
            {"text": "ورا", "label": "SPATIAL_REL"},
            {"text": "العثيم", "label": "LANDMARK"},
            {"text": "انس بن مالك", "label": "STREET"},
        ],
    )
    assert bad is None


def test_request_params_shape() -> None:
    p = request_params(_example(), "najdi")
    assert p["model"].startswith("claude-")
    assert p["output_config"]["format"]["type"] == "json_schema"
    assert p["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "fallbacks" not in p  # the Batches API rejects it


class _FakeMessages:
    def __init__(self, entities: list[tuple[str, str]], stop: str = "end_turn") -> None:
        self.entities, self.stop, self.calls = entities, stop, []

    def parse(self, **kw: object) -> SimpleNamespace:
        self.calls.append(kw)
        out = Parsed(entities=[Entity(text=t, label=lab) for t, lab in self.entities])  # type: ignore[arg-type]
        return SimpleNamespace(stop_reason=self.stop, parsed_output=out)


def test_llm_parser_spans_and_refusal() -> None:
    fake = _FakeMessages([("خلف", "SPATIAL_REL"), ("بنده", "LANDMARK")])
    client = SimpleNamespace(beta=SimpleNamespace(messages=fake))
    p = LLMParser(client=client)
    text = "خلف بنده"
    assert [(text[s.start : s.end], s.label) for s in p.spans(text)] == [
        ("خلف", "SPATIAL_REL"),
        ("بنده", "LANDMARK"),
    ]
    assert fake.calls[0]["fallbacks"] == "default"
    fake.stop = "refusal"
    assert p.spans(text) == []
