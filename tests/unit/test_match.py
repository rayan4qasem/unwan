"""Matcher helpers and exit merging, without the gazetteer."""

from __future__ import annotations

from unwan.geo.exits import merge_nodes
from unwan.geo.gazetteer import Projector
from unwan.resolve.match import _core, _kind_factor, _number_factor, _numbers, _variants
from unwan.text.normalize import match_key


def test_numbers_must_agree() -> None:
    q = _numbers("مخرج 15")
    assert _number_factor(q, "مخرج 15") == 1.0
    assert _number_factor(q, "معرض مخرج 15") == 1.0
    assert _number_factor(q, "مخرج 12") == 0.0
    assert 0 < _number_factor(q, "مخرج") < 1.0  # no number at all: weaker, not ruled out
    assert _number_factor(set(), "مخرج 12") == 1.0  # a mention without numbers is unaffected


def test_core_drops_head_words_and_adjective_endings() -> None:
    assert _core(match_key("السفارة اليمنية")) == "يمن"
    assert _core(match_key("سفارة اليمن")) == "يمن"
    assert _core(match_key("مستشفى الحبيب")) == "حبيب"
    assert _core(match_key("مستشفى")) == ""


def test_one_letter_abbreviations_expand() -> None:
    out = _variants("م الحرس", None, abbreviations=True)
    assert match_key("مستشفى الحرس") in out
    assert out[0] == match_key("م الحرس")  # the text as written still comes first
    assert _variants("م الحرس", None) == [match_key("م الحرس")]  # off unless asked
    assert len(_variants("م", None, abbreviations=True)) == 1  # a lone letter is not expanded


def test_kind_factor_prefers_the_same_kind_of_place() -> None:
    heads = {match_key("سفارة")}
    assert _kind_factor(heads, match_key("سفارة الجمهورية اليمنية")) == 1.0
    assert (
        _kind_factor(heads, match_key("مطعم شواطئ اليمن"))
        < _kind_factor(heads, match_key("عسل اليمن"))
        < 1.0
    )


def test_exit_nodes_merge_per_number_and_place() -> None:
    proj = Projector(32638)
    nodes = [
        {"lon": 46.7765, "lat": 24.6848, "tags": {"ref": "15"}},  # both directions of exit 15
        {"lon": 46.7807, "lat": 24.6721, "tags": {"ref": "15"}},
        {"lon": 46.5000, "lat": 24.9000, "tags": {"ref": "15"}},  # another road, far away
        {"lon": 46.7290, "lat": 24.7791, "tags": {"ref": "9"}},
        {"lon": 46.7000, "lat": 24.7000, "tags": {"ref": "Exit"}},  # not a number: dropped
        {"lon": 46.7000, "lat": 24.7000, "tags": {}},
    ]
    out = merge_nodes(nodes, proj)
    assert [(e["ref"], e["k"]) for e in out] == [("9", 0), ("15", 0), ("15", 1)]
    first = out[1]
    assert abs(first["lat"] - (24.6848 + 24.6721) / 2) < 1e-9
