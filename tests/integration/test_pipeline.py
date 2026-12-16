"""End-to-end checks on the real Riyadh gazetteer (skipped if it has not been built)."""

from __future__ import annotations

import numpy as np
import pytest

from unwan.config import gold_dir, processed_dir

pytestmark = pytest.mark.integration

if not (processed_dir("riyadh") / "places.parquet").exists():
    pytest.skip("gazetteer not built (make gazetteer)", allow_module_level=True)


@pytest.fixture(scope="module")
def engine():  # type: ignore[no-untyped-def]
    from unwan.service import Unwan

    return Unwan.load(parser="crf")


def test_resolve_returns_a_point_in_riyadh(engine) -> None:  # type: ignore[no-untyped-def]
    out = engine.resolve("حي الملقا شارع انس بن مالك", ask=False)
    assert 46.5 < out["lon"] < 46.95 and 24.55 < out["lat"] < 24.98
    assert out["radius_m"] > 0 and 0 <= out["confidence"] <= 1
    assert any(e["kind"] == "district" and e["matches"] for e in out["evidence"])


def test_gold_parse_resolves_most_challenge_addresses_within_500m(engine) -> None:  # type: ignore[no-untyped-def]
    from unwan.parse.structure import to_structure
    from unwan.schema import read_examples

    exs = list(read_examples(gold_dir() / "challenge.jsonl"))[:20]
    errs = []
    for ex in exs:
        res = engine.resolver.resolve(to_structure(ex.text, ex.spans))
        tx, ty = engine.g.proj.to_xy([ex.lon], [ex.lat])
        errs.append(np.hypot(res.x - tx[0], res.y - ty[0]))
    assert np.mean(np.array(errs) <= 500) >= 0.6


def test_clarify_round_trip(engine) -> None:  # type: ignore[no-untyped-def]
    out = engine.resolve("ورا بنده", ask=True)
    if "clarify" in out:
        upd = engine.answer(out["clarify"]["session_id"], yes=True)
        assert "lon" in upd and upd["radius_m"] > 0


def test_generator_spans_survive_tokenization() -> None:
    from unwan.geo.gazetteer import Gazetteer
    from unwan.parse.bio import bio_to_spans, spans_to_bio, tokenize_raw
    from unwan.synth.generator import Generator

    gen = Generator(Gazetteer.load(), seed=1)
    examples = [e for e in (gen.example(i) for i in range(300)) if e is not None]
    for ex in examples:  # no noise: every generated span must map onto whole tokens
        tk = tokenize_raw(ex.text)
        back = bio_to_spans(tk, spans_to_bio(tk, ex.spans))
        assert {(s.start, s.end, s.label) for s in back} == {
            (s.start, s.end, s.label) for s in ex.spans
        }, ex.text
    assert not any("|" in e.text for e in examples)  # the two-unit marker never leaks
