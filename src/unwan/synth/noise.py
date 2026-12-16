"""Noise layer (layer C): realistic typing noise that keeps labeled spans aligned.

Each operation edits the text through :func:`edit`, which shifts or stretches spans, so the
labels stay exact. Every applied operation is recorded in ``meta["noise"]`` so evaluation
can be broken down by noise type.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable

from unwan.schema import Example, Span

_AR_WORD = re.compile(r"[ء-ي]{2,}")
_LATIN_WORD = re.compile(r"[A-Za-z]{3,}")
_EASTERN = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
_DIACRITICS = ["َ", "ُ", "ِ", "ّ", "ْ"]
_EMOJI = ["📍", "🙏", "🏠", "👍", "🚗"]


def edit(
    text: str, spans: list[Span], pos: int, delete: int, insert: str
) -> tuple[str, list[Span]]:
    """Replace ``text[pos:pos+delete]`` with ``insert`` and keep spans consistent.

    An insertion exactly at a span's start is treated as *outside* the span (the span moves
    right); an insertion exactly at its end is also outside. Edits strictly inside a span
    stretch or shrink it.
    """
    new = text[:pos] + insert + text[pos + delete :]
    shift = len(insert) - delete
    out: list[Span] = []
    for s in spans:
        start, end = s.start, s.end
        if pos >= end:
            pass
        elif pos + delete <= start and not (delete == 0 and pos > start):
            start, end = start + shift, end + shift
        else:
            end += shift
        if end > start:
            out.append(Span(start=start, end=end, label=s.label))
    return new, out


def _inside_span(spans: list[Span], a: int, b: int) -> bool:
    return any(s.start <= a and b <= s.end for s in spans)


def _boundary_ok(spans: list[Span], pos: int) -> bool:
    return all(pos not in (s.start, s.end) for s in spans)


Op = Callable[[str, list[Span], random.Random], tuple[str, list[Span]]]


def _sub_chars(
    text: str,
    spans: list[Span],
    rng: random.Random,
    pattern: re.Pattern[str],
    mapping: dict[str, list[str]],
    where: str,
) -> tuple[str, list[Span]]:
    for m in pattern.finditer(text):
        i = m.start() if where == "start" else m.end() - 1
        ch = text[i]
        if ch in mapping and rng.random() < 0.5:
            text, spans = edit(text, spans, i, 1, rng.choice(mapping[ch]))
    return text, spans


def alef_variants(text: str, spans: list[Span], rng: random.Random) -> tuple[str, list[Span]]:
    return _sub_chars(text, spans, rng, _AR_WORD, {"ا": ["أ", "إ"]}, "start")


def ya_maqsura(text: str, spans: list[Span], rng: random.Random) -> tuple[str, list[Span]]:
    return _sub_chars(text, spans, rng, _AR_WORD, {"ي": ["ى"], "ى": ["ي"]}, "end")


def ta_marbuta(text: str, spans: list[Span], rng: random.Random) -> tuple[str, list[Span]]:
    return _sub_chars(text, spans, rng, _AR_WORD, {"ة": ["ه"], "ه": ["ة"]}, "end")


def eastern_digits(text: str, spans: list[Span], rng: random.Random) -> tuple[str, list[Span]]:
    return text.translate(_EASTERN), spans


def typo(text: str, spans: list[Span], rng: random.Random) -> tuple[str, list[Span]]:
    words = [
        m
        for m in list(_AR_WORD.finditer(text)) + list(_LATIN_WORD.finditer(text))
        if len(m.group()) >= 4
    ]
    if not words:
        return text, spans
    m = rng.choice(words)
    i = rng.randint(m.start() + 1, m.end() - 2)
    kind = rng.choice(["delete", "double", "swap"])
    if kind == "delete":
        return edit(text, spans, i, 1, "")
    if kind == "double":
        return edit(text, spans, i, 0, text[i])
    return edit(text, spans, i, 2, text[i + 1] + text[i])


def drop_punctuation(text: str, spans: list[Span], rng: random.Random) -> tuple[str, list[Span]]:
    for i in range(len(text) - 1, -1, -1):
        if text[i] in ",،-/" and not _inside_span(spans, i, i + 1):
            text, spans = edit(text, spans, i, 1, "")
    text2 = re.sub(r"  +", " ", text)
    if text2 != text:  # rebuild spans for collapsed spaces
        for m in reversed(list(re.finditer(r"  +", text))):
            text, spans = edit(text, spans, m.start(), len(m.group()), " ")
    return text, spans


def diacritics(text: str, spans: list[Span], rng: random.Random) -> tuple[str, list[Span]]:
    for m in reversed(list(_AR_WORD.finditer(text))):
        if rng.random() < 0.15:
            i = rng.randint(m.start() + 1, m.end() - 1)
            text, spans = edit(text, spans, i, 0, rng.choice(_DIACRITICS))
    return text, spans


def tatweel(text: str, spans: list[Span], rng: random.Random) -> tuple[str, list[Span]]:
    words = [m for m in _AR_WORD.finditer(text) if len(m.group()) >= 3]
    if not words:
        return text, spans
    m = rng.choice(words)
    i = rng.randint(m.start() + 1, m.end() - 1)
    return edit(text, spans, i, 0, "ـ" * rng.randint(1, 3))


def join_proclitic(text: str, spans: list[Span], rng: random.Random) -> tuple[str, list[Span]]:
    """Write "و" glued to a relation word: "خلف" -> "وخلف"."""
    rels = [s for s in spans if s.label == "SPATIAL_REL" and "ء" <= text[s.start] <= "ي"]
    if not rels:
        return text, spans
    s = rng.choice(rels)
    if s.start > 0 and text[s.start - 1] == " ":
        return edit(text, spans, s.start, 0, "و")
    return text, spans


def emoji(text: str, spans: list[Span], rng: random.Random) -> tuple[str, list[Span]]:
    e = rng.choice(_EMOJI)
    if rng.random() < 0.5:
        return edit(text, spans, 0, 0, e + " ")
    return edit(text, spans, len(text), 0, " " + e)


def random_case(text: str, spans: list[Span], rng: random.Random) -> tuple[str, list[Span]]:
    words = list(_LATIN_WORD.finditer(text))
    for m in words:
        if rng.random() < 0.3:
            rep = m.group().upper() if rng.random() < 0.5 else m.group().capitalize()
            text, spans = edit(text, spans, m.start(), len(rep), rep)
    return text, spans


def stretch_letter(text: str, spans: list[Span], rng: random.Random) -> tuple[str, list[Span]]:
    """Chat-style letter stretching: "قريب" -> "قرييييب"."""
    words = [m for m in _AR_WORD.finditer(text) if len(m.group()) >= 4]
    if not words:
        return text, spans
    m = rng.choice(words)
    i = rng.randint(m.start() + 1, m.end() - 2)
    return edit(text, spans, i, 0, text[i] * rng.randint(2, 3))


OPS: dict[str, tuple[Op, float]] = {
    "alef_variants": (alef_variants, 0.35),
    "ya_maqsura": (ya_maqsura, 0.25),
    "ta_marbuta": (ta_marbuta, 0.25),
    "eastern_digits": (eastern_digits, 0.2),
    "typo": (typo, 0.3),
    "drop_punctuation": (drop_punctuation, 0.2),
    "diacritics": (diacritics, 0.05),
    "tatweel": (tatweel, 0.05),
    "join_proclitic": (join_proclitic, 0.2),
    "emoji": (emoji, 0.06),
    "random_case": (random_case, 0.15),
    "stretch_letter": (stretch_letter, 0.04),
}


def add_noise(ex: Example, rng: random.Random, strength: float = 1.0) -> Example:
    text, spans = ex.text, [s.model_copy() for s in ex.spans]
    applied: list[str] = []
    for name, (op, p) in OPS.items():
        if rng.random() < p * strength:
            new_text, new_spans = op(text, spans, rng)
            if new_text != text:
                text, spans = new_text, new_spans
                applied.append(name)
    check_spans(text, spans)
    meta = {**ex.meta, "noise": applied}
    return ex.model_copy(update={"text": text, "spans": spans, "meta": meta})


def check_spans(text: str, spans: list[Span]) -> None:
    for s in spans:
        if not (0 <= s.start < s.end <= len(text)):
            raise ValueError(f"span out of range: {s}")
        frag = text[s.start : s.end]
        if frag != frag.strip():
            raise ValueError(f"span has surrounding whitespace: {frag!r}")
