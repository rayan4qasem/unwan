"""Turn labeled spans into a :class:`ParsedAddress` (clues grouped with their relation)."""

from __future__ import annotations

import re

from unwan.schema import Clue, ParsedAddress, Span
from unwan.text.lexicon import ARABIZI_WORDS, ORDINALS, RELATION_BY_FORM
from unwan.text.normalize import normalize

_LEADING_PROCLITIC = re.compile(r"^[وبلف](?=\S{2,})")


def canonical_relation(surface: str) -> str | None:
    s = normalize(surface).text
    s = ARABIZI_WORDS.get(s, s)
    if s in RELATION_BY_FORM:
        return RELATION_BY_FORM[s]
    stripped = _LEADING_PROCLITIC.sub("", s)
    if stripped in RELATION_BY_FORM:
        return RELATION_BY_FORM[stripped]
    for form, rel in sorted(RELATION_BY_FORM.items(), key=lambda kv: -len(kv[0])):
        if form in s:
            return rel
    # dialect forms not in the lexicon
    extra = {
        "ناصيه": "corner",
        "ناصية": "corner",
        "جهه": "near",
        "جهة": "near",
        "حول": "near",
        "لاصق": "next_to",
        "اول": "after",
    }
    for form, rel in extra.items():
        if form in s:
            return rel
    return None


def ordinal_value(surface: str) -> int | None:
    s = normalize(surface).text.replace("ة", "ه")
    if s in ORDINALS:
        return ORDINALS[s]
    m = re.search(r"\d+", s)
    return int(m.group()) if m else None


def side_value(surface: str) -> str | None:
    s = normalize(surface).text
    if any(w in s for w in ("يمين", "right", "yameen", "ymeen")):
        return "right"
    if any(w in s for w in ("يسار", "left", "yasar", "ysar")):
        return "left"
    return None


def to_structure(text: str, spans: list[Span]) -> ParsedAddress:
    out = ParsedAddress()
    pending_rel: str | None = None
    last_rel: str | None = None
    for s in sorted(spans, key=lambda s: s.start):
        frag = text[s.start : s.end].strip()
        if s.label == "CITY":
            out.city = out.city or frag
        elif s.label == "DISTRICT":
            out.district = out.district or frag
        elif s.label == "STREET":
            out.streets.append(frag)
        elif s.label == "SPATIAL_REL":
            pending_rel = canonical_relation(frag)
        elif s.label == "LANDMARK":
            rel = pending_rel if pending_rel is not None else last_rel
            out.clues.append(Clue(relation=rel, landmark=frag))
            last_rel = rel
            pending_rel = None
        elif s.label == "ORDINAL" and out.clues:
            out.clues[-1].ordinal = ordinal_value(frag)
        elif s.label == "SIDE" and out.clues:
            out.clues[-1].side = side_value(frag)
        elif s.label == "BUILDING_NO":
            out.building_no = out.building_no or frag
        elif s.label == "UNIT":
            out.unit = out.unit or frag
        elif s.label == "SHORT_CODE":
            out.short_code = out.short_code or frag
        elif s.label == "POSTCODE":
            out.postcode = out.postcode or frag
        elif s.label == "DESCRIPTOR":
            out.descriptors.append(frag)
        elif s.label == "INSTRUCTION":
            out.instructions.append(frag)
    return out
