"""Baseline B2: linear-chain CRF over lexical + gazetteer features (sklearn-crfsuite)."""

from __future__ import annotations

import pickle
from pathlib import Path

import sklearn_crfsuite

from unwan.parse.base import Parser
from unwan.parse.bio import Tokenized, example_to_bio, tokenize_raw
from unwan.parse.features import Lexicons, sentence_features
from unwan.schema import Example


class CRFParser(Parser):
    name = "crf"

    def __init__(
        self, lex: Lexicons | None, c1: float = 0.05, c2: float = 0.05, max_iter: int = 150
    ) -> None:
        self.lex = lex
        self.model = sklearn_crfsuite.CRF(
            algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iter, all_possible_transitions=True
        )

    def fit(self, examples: list[Example]) -> CRFParser:
        X, y = [], []
        for ex in examples:
            words, tags = example_to_bio(ex)
            if words:
                X.append(sentence_features(words, self.lex))
                y.append(tags)
        self.model.fit(X, y)
        return self

    def tag(self, tk: Tokenized) -> list[str]:
        if not tk.tokens:
            return []
        return list(self.model.predict_single(sentence_features(tk.words, self.lex)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"model": self.model}, f)

    @classmethod
    def load(cls, path: Path, lex: Lexicons | None) -> CRFParser:
        with path.open("rb") as f:
            data = pickle.load(f)
        p = cls(lex)
        p.model = data["model"]
        return p


__all__ = ["CRFParser", "tokenize_raw"]
