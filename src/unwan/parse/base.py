"""Common parser interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from unwan.parse.bio import Tokenized, bio_to_spans, tokenize_raw
from unwan.parse.structure import to_structure
from unwan.schema import ParsedAddress, Span


class Parser(ABC):
    name: str = "parser"

    @abstractmethod
    def tag(self, tk: Tokenized) -> list[str]:
        """Return one BIO tag per token."""

    def tag_batch(self, tks: list[Tokenized]) -> list[list[str]]:
        return [self.tag(tk) for tk in tks]

    def spans(self, text: str) -> list[Span]:
        tk = tokenize_raw(text)
        return bio_to_spans(tk, self.tag(tk)) if tk.tokens else []

    def parse(self, text: str) -> ParsedAddress:
        return to_structure(text, self.spans(text))
