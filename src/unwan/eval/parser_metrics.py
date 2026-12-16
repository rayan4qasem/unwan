"""Entity-level precision / recall / F1 on character spans (exact boundary + label match).

Equivalent to seqeval's strict entity F1, but computed on the raw text so it is independent of
the tokenizer.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from unwan.parse.base import Parser
from unwan.parse.bio import bio_to_spans, tokenize_raw
from unwan.schema import Example, Span


@dataclass
class PRF:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "support": self.tp + self.fn,
        }


@dataclass
class SpanScores:
    micro: PRF = field(default_factory=PRF)
    per_label: dict[str, PRF] = field(default_factory=lambda: defaultdict(PRF))
    groups: dict[str, PRF] = field(default_factory=lambda: defaultdict(PRF))
    exact_match: int = 0
    n: int = 0
    seconds: float = 0.0

    def add(self, gold: list[Span], pred: list[Span], group_keys: Iterable[str] = ()) -> None:
        g = {(s.start, s.end, s.label) for s in gold}
        p = {(s.start, s.end, s.label) for s in pred}
        tp, fp, fn = len(g & p), len(p - g), len(g - p)
        self.micro.tp += tp
        self.micro.fp += fp
        self.micro.fn += fn
        for key in group_keys:
            grp = self.groups[key]
            grp.tp += tp
            grp.fp += fp
            grp.fn += fn
        for lab in {s[2] for s in g | p}:
            pl = self.per_label[lab]
            gl = {s for s in g if s[2] == lab}
            ql = {s for s in p if s[2] == lab}
            pl.tp += len(gl & ql)
            pl.fp += len(ql - gl)
            pl.fn += len(gl - ql)
        self.exact_match += int(g == p)
        self.n += 1

    def summary(self) -> dict[str, Any]:
        return {
            "micro": self.micro.as_dict(),
            "exact_match": round(self.exact_match / self.n, 4) if self.n else 0.0,
            "n": self.n,
            "ms_per_address": round(1000 * self.seconds / self.n, 3) if self.n else 0.0,
            "per_label": {k: v.as_dict() for k, v in sorted(self.per_label.items())},
            "groups": {k: v.as_dict() for k, v in sorted(self.groups.items())},
        }


def default_groups(ex: Example) -> list[str]:
    keys = [f"persona={ex.meta.get('persona', 'n/a')}"]
    noise = ex.meta.get("noise")
    if noise is not None:
        keys.append("noise=none" if not noise else "noise=any")
        keys += [f"noise_op={op}" for op in noise]
    return keys


def evaluate(
    parser: Parser, examples: list[Example], groups: Callable[[Example], list[str]] = default_groups
) -> SpanScores:
    scores = SpanScores()
    tks = [tokenize_raw(ex.text) for ex in examples]
    t0 = time.perf_counter()
    tags = parser.tag_batch(tks)
    scores.seconds = time.perf_counter() - t0
    for ex, tk, tg in zip(examples, tks, tags, strict=True):
        pred = bio_to_spans(tk, tg) if tk.tokens else []
        scores.add(ex.spans, pred, groups(ex))
    return scores
