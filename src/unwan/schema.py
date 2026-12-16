"""Shared data model: labels, spans, labeled examples and the parsed-address structure."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

LABELS: tuple[str, ...] = (
    "CITY",
    "DISTRICT",
    "STREET",
    "LANDMARK",
    "SPATIAL_REL",
    "ORDINAL",
    "SIDE",
    "BUILDING_NO",
    "UNIT",
    "SHORT_CODE",
    "POSTCODE",
    "DESCRIPTOR",
    "INSTRUCTION",
)

BIO_TAGS: tuple[str, ...] = ("O",) + tuple(f"{p}-{lab}" for lab in LABELS for p in ("B", "I"))


class Span(BaseModel):
    start: int
    end: int
    label: str

    def text_of(self, text: str) -> str:
        return text[self.start : self.end]


class ClueTruth(BaseModel):
    """What a clue in a synthetic example really refers to (for evaluation)."""

    relation: str
    place_id: str | None = None
    street_id: int | None = None
    distance_m: float | None = None


class Example(BaseModel):
    id: str
    text: str
    spans: list[Span]
    lon: float | None = None
    lat: float | None = None
    district_id: int | None = None
    street_ids: list[int] = Field(default_factory=list)
    clues: list[ClueTruth] = Field(default_factory=list)
    split: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class Clue(BaseModel):
    relation: str | None = None  # next_to, near, behind, opposite, after, before, corner
    landmark: str
    ordinal: int | None = None
    side: str | None = None


class ParsedAddress(BaseModel):
    city: str | None = None
    district: str | None = None
    streets: list[str] = Field(default_factory=list)
    clues: list[Clue] = Field(default_factory=list)
    building_no: str | None = None
    unit: str | None = None
    short_code: str | None = None
    postcode: str | None = None
    descriptors: list[str] = Field(default_factory=list)
    instructions: list[str] = Field(default_factory=list)


def write_jsonl(path: Path, rows: Iterable[BaseModel]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r.model_dump(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_examples(path: Path) -> Iterator[Example]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Example.model_validate_json(line)
