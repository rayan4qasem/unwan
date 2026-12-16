"""Convert between character spans on the raw text and BIO tags on normalized tokens."""

from __future__ import annotations

from dataclasses import dataclass

from unwan.schema import Example, Span
from unwan.text.normalize import Normalized, normalize
from unwan.text.tokenize import Token, tokenize

_TRIM = {",", ";", "-", "/", "|", ".", ":"}


@dataclass
class Tokenized:
    raw: str
    norm: Normalized
    tokens: list[Token]

    @property
    def words(self) -> list[str]:
        return [t.text for t in self.tokens]

    def raw_span(self, i: int, j: int) -> tuple[int, int]:
        """Raw-text character span covered by tokens ``i..j`` (inclusive)."""
        return self.norm.to_original_span(self.tokens[i].start, self.tokens[j].end)


def tokenize_raw(text: str) -> Tokenized:
    n = normalize(text)
    return Tokenized(text, n, tokenize(n.text))


def spans_to_bio(tk: Tokenized, spans: list[Span]) -> list[str]:
    tags = ["O"] * len(tk.tokens)
    for s in sorted(spans, key=lambda s: s.start):
        first = True
        for i, t in enumerate(tk.tokens):
            a, b = tk.norm.to_original_span(t.start, t.end)
            if a >= s.start and b <= s.end:
                tags[i] = ("B-" if first else "I-") + s.label
                first = False
    return tags


def bio_to_spans(tk: Tokenized, tags: list[str]) -> list[Span]:
    spans: list[Span] = []
    i = 0
    while i < len(tags):
        tag = tags[i]
        if tag == "O":
            i += 1
            continue
        label = tag[2:]
        j = i
        while j + 1 < len(tags) and tags[j + 1] == f"I-{label}":
            j += 1
        # trailing punctuation is never part of an entity
        while j > i and tk.tokens[j].text in _TRIM:
            j -= 1
        a, b = tk.raw_span(i, j)
        spans.append(Span(start=a, end=b, label=label))
        i = j + 1
        while i < len(tags) and tags[i] == f"I-{label}":  # skip dangling I- tags we trimmed
            i += 1
    return spans


def example_to_bio(ex: Example) -> tuple[list[str], list[str]]:
    tk = tokenize_raw(ex.text)
    return tk.words, spans_to_bio(tk, ex.spans)
