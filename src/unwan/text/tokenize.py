"""Tokenizer for normalized address text.

Splits on whitespace and punctuation, keeps numbers and Latin words whole, and separates a
one-letter Arabic proclitic (و "and", ب "in/at", ل "to", ف "then") from a following address
word: ``"وجنب"`` -> ``"و" "جنب"``, ``"بشارع"`` -> ``"ب" "شارع"``, and "and" from a word with the
article: ``"والنهدي"`` -> ``"و" "النهدي"``. That way entity spans in the
training data always start and end on token boundaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from unwan.text.lexicon import PROCLITIC_HOSTS

_TOKEN_RE = re.compile(
    r"[ء-يٱ-ۓ]+"  # Arabic letters
    r"|[a-z]+(?:'[a-z]+)?\d*[a-z\d]*"  # Latin words, Arabizi like 7ay / share3 handled below
    r"|\d+[a-z]*"  # numbers, "2nd", "12b"
    r"|[^\s\w]",  # single punctuation mark
    re.IGNORECASE,
)
_ARABIZI_RE = re.compile(r"[a-z]*[2356789][a-z0-9]*[a-z][a-z0-9]*|[a-z]+[2356789][a-z0-9]*", re.I)
_PROCLITICS = ("و", "ب", "ل", "ف")


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int


def tokenize(text: str) -> list[Token]:
    """Tokenize *normalized* text into :class:`Token` objects with character offsets."""
    tokens: list[Token] = []
    pos = 0
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        m = _ARABIZI_RE.match(text, pos)
        m2 = _TOKEN_RE.match(text, pos)
        if m and (not m2 or m.end() >= m2.end()):
            match = m
        elif m2:
            match = m2
        else:  # any other character (emoji, symbols)
            tokens.append(Token(text[pos], pos, pos + 1))
            pos += 1
            continue
        tokens.extend(_split_proclitic(match.group(), match.start()))
        pos = match.end()
    return tokens


def _split_proclitic(word: str, start: int) -> list[Token]:
    if len(word) > 2 and word[0] in _PROCLITICS:
        rest = word[1:]
        # "والنهدي" is "and" + "النهدي": before the article و is almost always "and"
        if rest in PROCLITIC_HOSTS or (word[0] == "و" and rest.startswith("ال") and len(rest) > 4):
            return [Token(word[0], start, start + 1), Token(rest, start + 1, start + len(word))]
        # two proclitics: "وب" + host  (e.g. "وبجانب")
        if len(word) > 3 and word[1] in _PROCLITICS and word[2:] in PROCLITIC_HOSTS:
            return [
                Token(word[0], start, start + 1),
                Token(word[1], start + 1, start + 2),
                Token(word[2:], start + 2, start + len(word)),
            ]
    return [Token(word, start, start + len(word))]
